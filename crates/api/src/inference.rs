use std::sync::Arc;

use laya::{LayaEngine, LayaResult, LongOptions, QuestionSet};
use thiserror::Error;
use tracing::warn;

use crate::playbook::OutputContract;

const LONG_CLAUSE_CHARS: usize = 2_500;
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
    fn predict(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<ModelAnswer, InferenceError>;

    fn model_name(&self) -> &str;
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
}

impl Inference for LayaInference {
    fn predict(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<ModelAnswer, InferenceError> {
        let result = if clause.chars().count() > LONG_CLAUSE_CHARS {
            self.engine
                .predict_long(prompt, questions, &LongOptions::new())
        } else {
            self.engine.predict(prompt, questions)
        }
        .map_err(|error| InferenceError::Laya(error.to_string()))?;
        answer_from_result(&result, &self.contract)
    }

    fn model_name(&self) -> &str {
        &self.label
    }
}

/// Map the engine's typed answers onto [`ModelAnswer`]. A decision label
/// outside the playbook contract escalates, because the contract is the only
/// authority on what a label means.
fn answer_from_result(
    result: &LayaResult,
    contract: &OutputContract,
) -> Result<ModelAnswer, InferenceError> {
    let decision_answer = result
        .get("decision")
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

    let risk_answer = result
        .get("risk")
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

    let review_answer = result
        .get("review")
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
}
