use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use laya::{Answer, LayaEngine, LayaResult, LongOptions, Question, QuestionSet};
use thiserror::Error;
use tracing::warn;

use crate::playbook::{OutputContract, CLAUSE_TYPE_ID};

/// Above this the server scans a clause in windows. The on-device path cannot,
/// so it hands such documents back to the server.
pub(crate) const LONG_CLAUSE_CHARS: usize = 2_500;
const FAKE_MODEL_NAME: &str = "fake-inference";

/// One model verdict on one clause under one rule, with the model's own
/// confidence signals intact. Everything a caller needs is here; no backend
/// types leak past this boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelAnswer {
    pub decision: String,
    pub risk: String,
    pub risk_score: f64,
    pub review: bool,
    pub review_probability: f64,
    pub confidence: f64,
    pub action_probability: f64,
}

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("Laya inference failed: {0}")]
    Laya(String),
    #[error("{0}")]
    Answer(String),
}

/// The model-agnostic inference boundary. Anything that can answer the
/// playbook questions for a clause implements it, so the runner never names a
/// checkpoint to run.
pub trait Inference: Send + Sync {
    /// Probability of each clause type, in the order the question lists them.
    fn classify(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError>;

    fn predict(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<ModelAnswer, InferenceError>;

    fn model_name(&self) -> &str;
}

/// Reject a `tokenizer.json` with baked-in truncation or padding.
///
/// Python's `PreTrainedTokenizerFast` mutates the underlying Rust tokenizer
/// when called with `truncation=True, max_length=48` (which upstream `laya`
/// does for option descriptions) and writes that state into `tokenizer.json`
/// on `save_pretrained()`. Python ignores it on later non-truncating calls,
/// but `laya-rust`'s `HfTokenizer` applies it to every prompt and silently
/// chops off contract clauses.
pub(crate) fn validate_tokenizer_file(model_dir: &Path) -> anyhow::Result<()> {
    let path = model_dir.join("tokenizer").join("tokenizer.json");
    if !path.is_file() {
        return Ok(());
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| format!("read tokenizer {}", path.display()))?;
    let spec: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("parse tokenizer {}", path.display()))?;
    if let Some(truncation) = spec.get("truncation").filter(|value| !value.is_null()) {
        anyhow::bail!(
            "{} has truncation enabled ({truncation}); laya-rust applies it to every prompt \
             and silently cuts off contract clauses. Re-export with cgtrain.export or set \
             \"truncation\": null.",
            path.display()
        );
    }
    if let Some(padding) = spec.get("padding").filter(|value| !value.is_null()) {
        anyhow::bail!(
            "{} has padding enabled ({padding}); set \"padding\": null so laya-rust collates \
             sequences cleanly.",
            path.display()
        );
    }
    Ok(())
}

/// The real backend: an exported Laya ONNX engine plus the output contract
/// that names the valid decision labels and risk levels.
pub struct LayaInference {
    engine: Arc<LayaEngine>,
    contract: OutputContract,
    label: String,
}

impl LayaInference {
    pub fn new(
        engine: Arc<LayaEngine>,
        contract: OutputContract,
        label: impl Into<String>,
    ) -> Self {
        Self {
            engine,
            contract,
            label: label.into(),
        }
    }

    fn ask(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<LayaResult, InferenceError> {
        if clause.chars().count() > LONG_CLAUSE_CHARS {
            self.engine
                .predict_long(prompt, questions, &LongOptions::new())
        } else {
            self.engine.predict(prompt, questions)
        }
        .map_err(|error| InferenceError::Laya(error.to_string()))
    }
}

impl Inference for LayaInference {
    fn classify(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError> {
        let result = self.ask(prompt, questions, clause)?;
        type_probabilities(result.get(CLAUSE_TYPE_ID))
    }

    fn predict(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<ModelAnswer, InferenceError> {
        let result = self.ask(prompt, questions, clause)?;
        model_answer(|id| result.get(id), &self.contract)
    }

    fn model_name(&self) -> &str {
        &self.label
    }
}

pub(crate) fn type_probabilities(
    answer: Option<&Answer>,
) -> Result<Vec<(String, f64)>, InferenceError> {
    let choice = answer
        .and_then(Answer::as_choice)
        .ok_or_else(|| InferenceError::Answer("model returned no 'clause_type' answer".into()))?;
    Ok(choice
        .probabilities
        .iter()
        .map(|(label, probability)| (label.clone(), *probability))
        .collect())
}

/// Map one rule's typed answers onto [`ModelAnswer`]. Both inference paths use
/// it, so they cannot read the same answers differently. A decision label
/// outside the playbook contract escalates, because the contract is the only
/// authority on what a label means.
pub(crate) fn model_answer<'a>(
    answer: impl Fn(&str) -> Option<&'a Answer>,
    contract: &OutputContract,
) -> Result<ModelAnswer, InferenceError> {
    let decision_answer = answer("decision")
        .ok_or_else(|| InferenceError::Answer("model returned no 'decision' answer".into()))?;
    let decision_choice = decision_answer
        .as_choice()
        .ok_or_else(|| InferenceError::Answer("'decision' answer is not a choice".into()))?;
    let decision = if contract
        .decision
        .labels
        .iter()
        .any(|label| label == &decision_choice.choice)
    {
        decision_choice.choice.clone()
    } else {
        warn!(
            choice = %decision_choice.choice,
            "model returned an unknown decision label; escalating"
        );
        "escalate".to_string()
    };

    let risk_answer = answer("risk")
        .ok_or_else(|| InferenceError::Answer("model returned no 'risk' answer".into()))?;
    let risk_score_answer = risk_answer
        .as_score()
        .ok_or_else(|| InferenceError::Answer("'risk' answer is not a score".into()))?;
    let risk = contract
        .risk
        .levels
        .get(risk_score_answer.most_likely_level())
        .cloned()
        .unwrap_or_else(|| "critical".to_string());

    let review_answer = answer("review")
        .ok_or_else(|| InferenceError::Answer("model returned no 'review' answer".into()))?;
    let review_noul = review_answer
        .as_noul()
        .ok_or_else(|| InferenceError::Answer("'review' answer is not a noul".into()))?;

    Ok(ModelAnswer {
        decision,
        risk,
        risk_score: risk_score_answer.score,
        review: review_noul.value(),
        review_probability: review_noul.probability,
        confidence: decision_answer.answer_confidence(),
        action_probability: decision_answer.action().act_probability,
    })
}

/// A backend for tests and local smoke runs. It needs no model directory and
/// returns the same answer for the same rule and clause every time, so a test
/// can assert on it.
pub struct FakeInference;

impl FakeInference {
    pub fn new() -> Self {
        Self
    }
}

impl Default for FakeInference {
    fn default() -> Self {
        Self::new()
    }
}

impl Inference for FakeInference {
    fn classify(
        &self,
        _prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError> {
        let labels: Vec<&str> = match questions.get(CLAUSE_TYPE_ID) {
            Some(Question::Choice(choice)) => choice.labels().collect(),
            _ => return Err(InferenceError::Answer("no clause_type question".into())),
        };
        Ok(fake_types(&labels, clause))
    }

    fn predict(
        &self,
        prompt: &str,
        _questions: &QuestionSet,
        clause: &str,
    ) -> Result<ModelAnswer, InferenceError> {
        Ok(fake_answer(rule_id_from_prompt(prompt), clause))
    }

    fn model_name(&self) -> &str {
        FAKE_MODEL_NAME
    }
}

const FAKE_DECISIONS: [&str; 3] = ["accept", "redline", "escalate"];
const FAKE_RISKS: [&str; 4] = ["low", "medium", "high", "critical"];

/// A clause containing this word gets a flat answer, so tests can reach the
/// uncertain state on purpose.
const FAKE_UNCERTAIN: &str = "ambiguous";

/// Keywords for the fake clause-type step. It is a stand-in for tests, not a
/// classifier.
const FAKE_KEYWORDS: [(&str, &[&str]); 8] = [
    ("liability", &["liability", "liable"]),
    ("indemnity", &["indemnif", "indemnity"]),
    ("termination", &["terminate", "termination"]),
    ("payment", &["payment", "invoice"]),
    ("data_protection", &["personal data"]),
    (
        "intellectual_property",
        &["intellectual property", "deliverables"],
    ),
    (
        "dispute_resolution",
        &["arbitration", "jurisdiction", "governed by"],
    ),
    ("work_restraint", &["non-compete", "compete with"]),
];

pub(crate) fn fake_types(labels: &[&str], clause: &str) -> Vec<(String, f64)> {
    let text = clause.to_lowercase();
    let mut hits: Vec<&str> = if text.contains(FAKE_UNCERTAIN) {
        labels.to_vec()
    } else {
        FAKE_KEYWORDS
            .iter()
            .filter(|(_, words)| words.iter().any(|word| text.contains(word)))
            .map(|(id, _)| *id)
            .collect()
    };
    if hits.is_empty() {
        hits.push("other");
    }
    let rest = labels.len().saturating_sub(hits.len());
    let shared = if rest == 0 { 1.0 } else { 0.92 };
    labels
        .iter()
        .map(|label| {
            let probability = if hits.contains(label) {
                shared / hits.len() as f64
            } else {
                (1.0 - shared) / rest as f64
            };
            (label.to_string(), probability)
        })
        .collect()
}

/// The prompt template stamps the rule id on its own line, so the fake backend
/// reads it from the prompt instead of teaching the trait a rule parameter.
fn rule_id_from_prompt(prompt: &str) -> &str {
    prompt
        .lines()
        .find_map(|line| line.strip_prefix("PLAYBOOK RULE: "))
        .unwrap_or("")
        .trim()
}

fn fake_answer(rule_id: &str, clause: &str) -> ModelAnswer {
    let seed = stable_hash(rule_id) ^ stable_hash(clause).rotate_left(7);
    let risk_level = ((seed >> 3) % FAKE_RISKS.len() as u64) as usize;
    let review = (seed >> 17).is_multiple_of(4);

    ModelAnswer {
        decision: FAKE_DECISIONS[(seed % FAKE_DECISIONS.len() as u64) as usize].to_string(),
        risk: FAKE_RISKS[risk_level].to_string(),
        risk_score: risk_level as f64,
        review,
        review_probability: if review { 0.75 } else { 0.25 },
        confidence: (55 + (seed >> 5) % 40) as f64 / 100.0,
        action_probability: (50 + (seed >> 11) % 45) as f64 / 100.0,
    }
}

/// FNV-1a, chosen because it is stable across builds and platforms. `DefaultHasher`
/// is not: its seed and algorithm may change between releases.
fn stable_hash(value: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::{FakeInference, Inference};
    use laya::QuestionSet;
    use std::collections::HashSet;

    fn fake_prompt(rule_id: &str, clause: &str) -> String {
        format!("JURISDICTION: India\nPLAYBOOK RULE: {rule_id}\nCLAUSE (English): {clause}")
    }

    #[test]
    fn fake_backend_is_deterministic() {
        let inference = FakeInference::new();
        let questions = QuestionSet::new();
        let prompt = fake_prompt("liability_cap", "The liability is unlimited.");

        let first = inference.predict(&prompt, &questions, "The liability is unlimited.");
        let second = inference.predict(&prompt, &questions, "The liability is unlimited.");

        assert_eq!(first.unwrap(), second.unwrap());
        assert_eq!(inference.model_name(), "fake-inference");
    }

    #[test]
    fn fake_backend_derives_from_the_clause_not_just_the_rule() {
        let inference = FakeInference::new();
        let questions = QuestionSet::new();
        let prompt = fake_prompt("liability_cap", "The liability is unlimited.");

        let first = inference
            .predict(&prompt, &questions, "The liability is unlimited.")
            .unwrap();
        let second = inference
            .predict(
                &prompt,
                &questions,
                "Either party's liability is capped at the fees paid.",
            )
            .unwrap();

        assert_ne!(first, second);
    }

    #[test]
    fn fake_backend_reaches_every_decision_and_a_review() {
        let inference = FakeInference::new();
        let questions = QuestionSet::new();
        let mut decisions = HashSet::new();
        let mut review_true = false;

        for index in 0..256 {
            let clause = format!("Clause {index}: the liability is unlimited.");
            let prompt = fake_prompt("liability_cap", &clause);
            let answer = inference.predict(&prompt, &questions, &clause).unwrap();
            review_true |= answer.review;
            decisions.insert(answer.decision);
            assert!(
                ["low", "medium", "high", "critical"].contains(&answer.risk.as_str()),
                "unexpected risk {}",
                answer.risk
            );
        }

        for expected in ["accept", "redline", "escalate"] {
            assert!(
                decisions.contains(expected),
                "fake backend never produced '{expected}'; saw {decisions:?}"
            );
        }
        assert!(review_true, "fake backend never produced review=true");
    }

    #[test]
    fn tokenizer_validation_rejects_baked_in_truncation_and_padding() {
        let dir = std::env::temp_dir().join(format!("cg-tok-test-{}", uuid::Uuid::new_v4()));
        let tok_dir = dir.join("tokenizer");
        std::fs::create_dir_all(&tok_dir).expect("mkdir");
        let tok_path = tok_dir.join("tokenizer.json");

        std::fs::write(&tok_path, r#"{"truncation": null, "padding": null}"#).unwrap();
        super::validate_tokenizer_file(&dir).expect("null truncation and padding should pass");

        std::fs::write(
            &tok_path,
            r#"{"truncation": {"max_length": 48}, "padding": null}"#,
        )
        .unwrap();
        let err = super::validate_tokenizer_file(&dir).expect_err("must reject truncation");
        assert!(err.to_string().contains("truncation"), "{err}");

        std::fs::write(
            &tok_path,
            r#"{"truncation": null, "padding": {"strategy": "BatchLongest"}}"#,
        )
        .unwrap();
        let err = super::validate_tokenizer_file(&dir).expect_err("must reject padding");
        assert!(err.to_string().contains("padding"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
