use std::collections::HashSet;

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};

use crate::{
    api::ApiError,
    clause_type::{self, ClauseTypeStatus, ClauseTyping},
    playbook::{Citation, Playbook, Rule},
    segment::split_clauses,
    state::AppState,
};

#[derive(Debug, Clone, Deserialize)]
pub struct AuditRequest {
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub clauses: Option<Vec<String>>,
    /// One of the playbook languages, or `auto`. `hi-en` must be explicit because
    /// Latin-script Hinglish cannot be separated from English reliably.
    #[serde(default)]
    pub language: Option<String>,
    /// Optional subset of playbook rule ids. Named rules run on every clause
    /// and skip the clause-type step. Omit to let each clause's type choose.
    #[serde(default)]
    pub rules: Option<Vec<String>>,
}

#[derive(Debug, Serialize)]
pub struct AuditResponse {
    pub model: String,
    pub jurisdiction: String,
    pub language: String,
    pub clauses: Vec<ClauseResult>,
    pub redlines: Vec<Redline>,
    pub escalations: Vec<Escalation>,
    pub summary: Summary,
    pub disclaimer: String,
}

#[derive(Debug, Serialize)]
pub struct ClauseResult {
    pub index: usize,
    pub text: String,
    /// `None` when the caller named the rules, because no type was asked for.
    pub clause_type: Option<ClauseTyping>,
    /// The type is uncertain, or a finding needs a lawyer. An uncertain clause
    /// stays flagged even when every rule that ran said `accept`.
    pub requires_review: bool,
    pub findings: Vec<Finding>,
}

#[derive(Debug, Serialize)]
pub struct Finding {
    pub rule_id: String,
    pub title: String,
    pub issue: String,
    pub severity: String,
    pub decision: String,
    pub risk: String,
    pub risk_score: f64,
    pub review: bool,
    pub requires_review: bool,
    pub confidence: f64,
    pub action_probability: f64,
    pub replacement: Option<String>,
    pub citations: Vec<Citation>,
}

#[derive(Debug, Serialize)]
pub struct Redline {
    pub clause_index: usize,
    pub rule_id: String,
    pub title: String,
    pub original: String,
    pub replacement: String,
}

#[derive(Debug, Serialize)]
pub struct Escalation {
    pub clause_index: usize,
    pub rule_id: String,
    pub title: String,
    pub decision: String,
    pub risk: String,
    pub review_probability: f64,
}

#[derive(Debug, Default, Serialize)]
pub struct Summary {
    pub clauses: usize,
    pub findings: usize,
    pub accept: usize,
    pub redline: usize,
    pub escalate: usize,
    /// Findings that need a lawyer.
    pub requires_review: usize,
    /// Clauses that need a lawyer, including those with an uncertain type.
    pub clauses_requiring_review: usize,
    /// Clauses whose type the model could not settle.
    pub uncertain: usize,
    /// Clauses about something the playbook has no rule for.
    pub not_covered: usize,
    /// Model calls the audit made, across both steps.
    pub model_calls: usize,
    pub highest_risk: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditPhase {
    /// Identifying each clause's type.
    #[default]
    Classify,
    /// Running the rules that apply.
    Rules,
}

/// One checkpoint before a model call. `done` counts model calls finished
/// across the whole document and never goes down. `total` is an estimate of one
/// rule per clause while classifying, and exact once the rules start.
#[derive(Debug, Clone, Copy)]
pub struct AuditProgress {
    pub phase: AuditPhase,
    pub clause: usize,
    pub clauses: usize,
    pub rule: usize,
    pub rules: usize,
    pub done: usize,
    pub total: usize,
}

pub fn run(state: &AppState, request: AuditRequest) -> Result<AuditResponse, ApiError> {
    run_with_observer(state, request, &mut |_| true)
}

/// Run the audit and report progress before each model call. The observer
/// returns `false` to cancel; cancellation is checked between model calls
/// because a single forward pass cannot be interrupted.
pub fn run_with_observer(
    state: &AppState,
    request: AuditRequest,
    observer: &mut dyn FnMut(AuditProgress) -> bool,
) -> Result<AuditResponse, ApiError> {
    let clauses = prepare_clauses(state, &request)?;
    let language = resolve_language(state, &request, &clauses)?;
    let named_rules = request
        .rules
        .as_deref()
        .map(|ids| select_rules(&state.playbook, Some(ids)))
        .transpose()?;

    let inference = state.inference.as_ref().ok_or_else(|| {
        ApiError::service_unavailable(
            "The Laya model is not loaded. Set MODEL_DIR to an exported ONNX checkpoint and restart.",
        )
    })?;

    let mut done = 0;
    let plan: Vec<(Option<ClauseTyping>, Vec<&Rule>)> = match named_rules {
        Some(rules) => clauses.iter().map(|_| (None, rules.clone())).collect(),
        None => {
            let mut plan = Vec::with_capacity(clauses.len());
            for (clause_index, clause) in clauses.iter().enumerate() {
                checkpoint(
                    observer,
                    AuditProgress {
                        phase: AuditPhase::Classify,
                        clause: clause_index + 1,
                        clauses: clauses.len(),
                        rule: 0,
                        rules: 0,
                        done,
                        total: estimated_total(clauses.len()),
                    },
                )?;
                let prompt = state
                    .playbook
                    .render_type_prompt(clause, &language)
                    .map_err(|error| ApiError::internal(error.to_string()))?;
                let probabilities = inference
                    .classify(&prompt, &state.type_questions, clause)
                    .map_err(|error| ApiError::internal(error.to_string()))?;
                let typing = clause_type::route(&state.playbook, &probabilities);
                let rules = clause_type::rules_for(&state.playbook, &typing);
                plan.push((Some(typing), rules));
                done += 1;
            }
            plan
        }
    };
    let total = done + plan.iter().map(|(_, rules)| rules.len()).sum::<usize>();

    let mut clause_results = Vec::with_capacity(clauses.len());
    let mut redlines = Vec::new();
    let mut escalations = Vec::new();
    let mut summary = Summary {
        clauses: clauses.len(),
        ..Summary::default()
    };

    for (clause_index, (clause, (typing, rules))) in clauses.iter().zip(plan).enumerate() {
        let mut findings = Vec::with_capacity(rules.len());

        for (rule_index, rule) in rules.iter().enumerate() {
            checkpoint(
                observer,
                AuditProgress {
                    phase: AuditPhase::Rules,
                    clause: clause_index + 1,
                    clauses: clauses.len(),
                    rule: rule_index + 1,
                    rules: rules.len(),
                    done,
                    total,
                },
            )?;

            let prompt = state
                .playbook
                .render_prompt(rule, clause, &language)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            let answer = inference
                .predict(&prompt, &state.questions, clause)
                .map_err(|error| ApiError::internal(error.to_string()))?;

            let decision = answer.decision;
            let risk = answer.risk;
            let requires_review = decision == "escalate" || answer.review;

            let replacement = if decision == "redline" {
                Some(
                    state
                        .playbook
                        .fallback(rule, &language)
                        .map_err(|error| ApiError::internal(error.to_string()))?
                        .to_string(),
                )
            } else {
                None
            };

            summary.findings += 1;
            match decision.as_str() {
                "accept" => summary.accept += 1,
                "redline" => summary.redline += 1,
                "escalate" => summary.escalate += 1,
                _ => {}
            }
            if requires_review {
                summary.requires_review += 1;
            }
            update_highest_risk(state, &risk, &mut summary.highest_risk);

            if decision == "redline" {
                redlines.push(Redline {
                    clause_index: clause_index + 1,
                    rule_id: rule.id.clone(),
                    title: rule.title.clone(),
                    original: clause.clone(),
                    replacement: replacement.clone().unwrap_or_default(),
                });
            }
            if requires_review {
                escalations.push(Escalation {
                    clause_index: clause_index + 1,
                    rule_id: rule.id.clone(),
                    title: rule.title.clone(),
                    decision: decision.clone(),
                    risk: risk.clone(),
                    review_probability: answer.review_probability,
                });
            }

            findings.push(Finding {
                rule_id: rule.id.clone(),
                title: rule.title.clone(),
                issue: rule.issue.clone(),
                severity: rule.severity.clone(),
                decision,
                risk,
                risk_score: answer.risk_score,
                review: answer.review,
                requires_review,
                confidence: answer.confidence,
                action_probability: answer.action_probability,
                replacement,
                citations: rule.citations.clone(),
            });
            done += 1;
        }

        match typing.as_ref().map(|typing| typing.status) {
            Some(ClauseTypeStatus::Uncertain) => summary.uncertain += 1,
            Some(ClauseTypeStatus::NotCovered) => summary.not_covered += 1,
            Some(ClauseTypeStatus::Covered) | None => {}
        }
        let requires_review = typing.as_ref().is_some_and(|typing| typing.requires_review)
            || findings.iter().any(|finding| finding.requires_review);
        if requires_review {
            summary.clauses_requiring_review += 1;
        }
        clause_results.push(ClauseResult {
            index: clause_index + 1,
            text: clause.clone(),
            clause_type: typing,
            requires_review,
            findings,
        });
    }
    summary.model_calls = done;

    Ok(AuditResponse {
        model: inference.model_name().to_string(),
        jurisdiction: state.playbook.jurisdiction.clone(),
        language,
        clauses: clause_results,
        redlines,
        escalations,
        summary,
        disclaimer: state.playbook.disclaimer.clone(),
    })
}

/// Model calls to announce before the types are known: one to classify each
/// clause, and one rule for it.
pub(crate) fn estimated_total(clauses: usize) -> usize {
    clauses * 2
}

fn checkpoint(
    observer: &mut dyn FnMut(AuditProgress) -> bool,
    progress: AuditProgress,
) -> Result<(), ApiError> {
    if observer(progress) {
        Ok(())
    } else {
        Err(ApiError::coded(
            StatusCode::from_u16(499).expect("499 is a valid status code"),
            "cancelled",
            "analysis cancelled",
        ))
    }
}

fn prepare_clauses(state: &AppState, request: &AuditRequest) -> Result<Vec<String>, ApiError> {
    let raw = match (&request.text, &request.clauses) {
        (Some(_), Some(_)) => {
            return Err(ApiError::bad_request(
                "send either 'text' or 'clauses', not both",
            ))
        }
        (None, None) => {
            return Err(ApiError::bad_request(
                "send 'text' or a non-empty 'clauses' array",
            ))
        }
        (Some(text), None) => split_clauses(text),
        (None, Some(clauses)) => clauses
            .iter()
            .map(|clause| clause.trim().to_string())
            .filter(|clause| !clause.is_empty())
            .collect(),
    };

    if raw.is_empty() {
        return Err(ApiError::bad_request("no clauses found in the request"));
    }
    if raw.len() > state.config.max_clauses {
        return Err(ApiError::bad_request(format!(
            "document has {} clauses; the limit is {}",
            raw.len(),
            state.config.max_clauses
        )));
    }
    for (index, clause) in raw.iter().enumerate() {
        let chars = clause.chars().count();
        if chars > state.config.max_clause_chars {
            return Err(ApiError::bad_request(format!(
                "clause {} has {chars} characters; the limit is {}",
                index + 1,
                state.config.max_clause_chars
            )));
        }
    }

    Ok(raw)
}

fn resolve_language(
    state: &AppState,
    request: &AuditRequest,
    clauses: &[String],
) -> Result<String, ApiError> {
    let requested = request.language.as_deref().unwrap_or("auto");
    let language = if requested == "auto" {
        let joined = clauses.join("\n\n");
        detect_language(&joined).to_string()
    } else {
        requested.to_string()
    };

    if state
        .playbook
        .supported_languages
        .iter()
        .any(|supported| supported == &language)
    {
        Ok(language)
    } else {
        Err(ApiError::bad_request(format!(
            "unsupported language '{language}'; use one of {}",
            state.playbook.supported_languages.join(", ")
        )))
    }
}

pub(crate) fn detect_language(text: &str) -> &'static str {
    let mut devanagari = 0usize;
    let mut latin = 0usize;
    for character in text.chars().filter(|character| character.is_alphabetic()) {
        if ('\u{0900}'..='\u{097F}').contains(&character) {
            devanagari += 1;
        } else if character.is_ascii_alphabetic() {
            latin += 1;
        }
    }
    if devanagari > 0 && latin > 0 {
        "hi-en"
    } else if devanagari > 0 {
        "hi"
    } else {
        "en"
    }
}

pub(crate) fn select_rules<'a>(
    playbook: &'a Playbook,
    requested: Option<&[String]>,
) -> Result<Vec<&'a Rule>, ApiError> {
    match requested {
        None => Ok(playbook.rules.iter().collect()),
        Some([]) => Err(ApiError::bad_request("'rules' must not be empty")),
        Some(ids) => {
            let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
            let mut unknown = wanted
                .iter()
                .filter(|id| playbook.rule(id).is_none())
                .copied()
                .collect::<Vec<_>>();
            unknown.sort_unstable();
            if !unknown.is_empty() {
                return Err(ApiError::bad_request(format!(
                    "unknown rule id(s): {}",
                    unknown.join(", ")
                )));
            }
            Ok(playbook
                .rules
                .iter()
                .filter(|rule| wanted.contains(rule.id.as_str()))
                .collect())
        }
    }
}

fn update_highest_risk(state: &AppState, risk: &str, highest: &mut Option<String>) {
    let rank = |level: &str| {
        state
            .playbook
            .output_contract
            .risk
            .levels
            .iter()
            .position(|candidate| candidate == level)
    };
    let incoming = rank(risk);
    let current = highest.as_deref().and_then(rank);
    if incoming.is_some() && (current.is_none() || incoming > current) {
        *highest = Some(risk.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::detect_language;

    #[test]
    fn detects_devanagari_latin_and_mixed_script() {
        assert_eq!(detect_language("यह अनुबंध है।"), "hi");
        assert_eq!(
            detect_language("This agreement is governed by Indian law."),
            "en"
        );
        assert_eq!(detect_language("यह agreement है।"), "hi-en");
    }
}
