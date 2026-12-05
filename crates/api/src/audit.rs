use std::collections::HashSet;

use laya::{Answer, LayaEngine, LayaResult, LongOptions, QuestionSet};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::{
    api::ApiError,
    playbook::{Citation, Playbook, Rule},
    segment::split_clauses,
    state::AppState,
};

const LONG_CLAUSE_CHARS: usize = 2_500;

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
    /// Optional subset of playbook rule ids. Omit to run every rule.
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
    pub requires_review: usize,
    pub highest_risk: Option<String>,
}

pub fn run(state: &AppState, request: AuditRequest) -> Result<AuditResponse, ApiError> {
    let clauses = prepare_clauses(state, &request)?;
    let language = resolve_language(state, &request, &clauses)?;
    let rules = select_rules(&state.playbook, request.rules.as_deref())?;

    let engine = state.engine.as_ref().ok_or_else(|| {
        ApiError::service_unavailable(
            "The Laya model is not loaded. Set MODEL_DIR to an exported ONNX checkpoint and restart.",
        )
    })?;

    let mut model_name = "laya-rl-agent".to_string();
    let mut clause_results = Vec::with_capacity(clauses.len());
    let mut redlines = Vec::new();
    let mut escalations = Vec::new();
    let mut summary = Summary {
        clauses: clauses.len(),
        ..Summary::default()
    };

    for (clause_index, clause) in clauses.iter().enumerate() {
        let mut findings = Vec::with_capacity(rules.len());

        for rule in &rules {
            let prompt = state
                .playbook
                .render_prompt(rule, clause, &language)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            let result = predict(engine, &prompt, &state.questions, clause)?;
            model_name = result.model().to_string();

            let decision_answer = result
                .get("decision")
                .ok_or_else(|| ApiError::internal("model returned no 'decision' answer"))?;
            let decision_choice = decision_answer
                .as_choice()
                .ok_or_else(|| ApiError::internal("'decision' answer is not a choice"))?;
            let decision = if state
                .playbook
                .output_contract
                .decision
                .labels
                .iter()
                .any(|label| label == &decision_choice.choice)
            {
                decision_choice.choice.clone()
            } else {
                warn!(
                    rule = %rule.id,
                    choice = %decision_choice.choice,
                    "model returned an unknown decision label; escalating"
                );
                "escalate".to_string()
            };

            let risk_answer = result
                .get("risk")
                .ok_or_else(|| ApiError::internal("model returned no 'risk' answer"))?;
            let risk_score_answer = risk_answer
                .as_score()
                .ok_or_else(|| ApiError::internal("'risk' answer is not a score"))?;
            let risk_index = risk_score_answer.most_likely_level();
            let risk = state
                .playbook
                .output_contract
                .risk
                .levels
                .get(risk_index)
                .cloned()
                .unwrap_or_else(|| "critical".to_string());

            let review_answer = result
                .get("review")
                .ok_or_else(|| ApiError::internal("model returned no 'review' answer"))?;
            let review_noul = review_answer
                .as_noul()
                .ok_or_else(|| ApiError::internal("'review' answer is not a noul"))?;
            let review = review_noul.value();
            let review_probability = review_noul.probability;
            let requires_review = decision == "escalate" || review;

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
                    review_probability,
                });
            }

            findings.push(Finding {
                rule_id: rule.id.clone(),
                title: rule.title.clone(),
                issue: rule.issue.clone(),
                severity: rule.severity.clone(),
                decision,
                risk,
                risk_score: risk_score_answer.score,
                review,
                requires_review,
                confidence: decision_answer.answer_confidence(),
                action_probability: decision_answer.action().act_probability,
                replacement,
                citations: rule.citations.clone(),
            });
        }

        clause_results.push(ClauseResult {
            index: clause_index + 1,
            text: clause.clone(),
            findings,
        });
    }

    Ok(AuditResponse {
        model: model_name,
        jurisdiction: state.playbook.jurisdiction.clone(),
        language,
        clauses: clause_results,
        redlines,
        escalations,
        summary,
        disclaimer: state.playbook.disclaimer.clone(),
    })
}

fn predict(
    engine: &LayaEngine,
    prompt: &str,
    questions: &QuestionSet,
    clause: &str,
) -> Result<LayaResult, ApiError> {
    let result = if clause.chars().count() > LONG_CLAUSE_CHARS {
        engine.predict_long(prompt, questions, &LongOptions::new())
    } else {
        engine.predict(prompt, questions)
    };
    result.map_err(|error| ApiError::internal(format!("Laya inference failed: {error}")))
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

fn detect_language(text: &str) -> &'static str {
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

fn select_rules<'a>(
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

// Keep the `Answer` import meaningful for downstream maintainers who extend the
// answer handling; the helpers above use typed `as_*` accessors on `LayaResult`.
#[allow(dead_code)]
fn _answer_type_marker(answer: &Answer) -> &'static str {
    match answer {
        Answer::Choice(_) => "choice",
        Answer::Score(_) => "score",
        Answer::Noul(_) => "noul",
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
