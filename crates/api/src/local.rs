//! Server-assisted on-device inference.
//!
//! The browser downloads the fp16 model and runs the forward pass on WebGPU. The
//! server still extracts the document, tokenizes it, builds the exact Laya
//! marker batch, and decodes the logits into the same findings as the server
//! path. That keeps the playbook logic in Rust while moving the heavy matmuls
//! to the visitor's GPU.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    extract::{Multipart, State},
    http::StatusCode,
    Json,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use indexmap::IndexMap;
use laya::{
    ActionInfo, Answer, Calibration, ChoiceAnswer, Collator, HfTokenizer, LayaConfig,
    LayaTokenizer, NoulAnswer, PythonJson, Question, ScoreAnswer, SequenceBuilder, SequenceItem,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    analyze::{AnalyzeDocument, AnalyzeResponse},
    api::ApiError,
    audit::{self, AuditRequest},
    documents::routes::{findings_from_response, group_findings},
    extract::{extract_document, UploadedFile},
    inference::{Inference, InferenceError, ModelAnswer},
    state::AppState,
};

/// A single prepare/complete pair is a transient batch, not a stored document.
const BATCH_TTL: Duration = Duration::from_secs(10 * 60);

/// The browser forwards only logits, so the prepared tensors are the payload.
/// One hundred clauses (2,400 rows) covers a normal commercial contract; a
/// larger document falls back to the server path.
const MAX_ROWS: usize = 2_400;

pub struct LocalInference {
    pub tokenizer: HfTokenizer,
    pub config: LayaConfig,
}

impl LocalInference {
    pub fn load(model_dir: &std::path::Path) -> anyhow::Result<Self> {
        let tokenizer_dir = model_dir.join("tokenizer");
        let tokenizer_path = tokenizer_dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            anyhow::bail!(
                "local inference needs a tokenizer at {}",
                tokenizer_path.display()
            );
        }
        let tokenizer_config = tokenizer_dir.join("tokenizer_config.json");
        let tokenizer = HfTokenizer::from_file_with_config(
            &tokenizer_path,
            tokenizer_config
                .is_file()
                .then_some(tokenizer_config.as_path()),
        )?;
        let config = LayaConfig::load(model_dir.join("rl_agent_config.json"))?;
        Ok(Self { tokenizer, config })
    }
}

struct PreparedBatch {
    created: Instant,
    extracted: crate::extract::Extracted,
    rows: Vec<LocalRow>,
    marker_counts: Vec<usize>,
    marker_count: usize,
    questions_len: usize,
    rule_ids: Vec<String>,
}

#[derive(Clone)]
struct LocalRow {
    question_id: String,
}

/// Transient batches keyed by an unguessable id. The browser collects one
/// result, so a batch is removed on completion and expires otherwise.
#[derive(Default)]
pub struct LocalBatchStore {
    batches: Mutex<HashMap<Uuid, PreparedBatch>>,
}

impl LocalBatchStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn insert(&self, batch: PreparedBatch) -> Uuid {
        self.prune();
        let id = Uuid::new_v4();
        self.lock().insert(id, batch);
        id
    }

    fn take(&self, id: Uuid) -> Option<PreparedBatch> {
        self.prune();
        self.lock().remove(&id)
    }

    fn prune(&self) {
        let now = Instant::now();
        self.lock()
            .retain(|_, batch| now.duration_since(batch.created) < BATCH_TTL);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Uuid, PreparedBatch>> {
        self.batches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[derive(Debug, Serialize)]
pub struct LocalBatch {
    pub count: usize,
    pub sequence_length: usize,
    pub marker_count: usize,
    /// Little-endian i64 bytes, base64 encoded.
    pub input_ids: String,
    pub attention_mask: String,
    pub marker_pos: String,
    /// One byte per marker, 0 or 1.
    pub marker_mask: String,
    pub qtype: String,
    pub marker_counts: Vec<usize>,
}

#[derive(Debug, Serialize)]
pub struct LocalPrepareResponse {
    pub batch_id: Uuid,
    pub document: AnalyzeDocument,
    pub batch: LocalBatch,
}

#[derive(Debug, Deserialize)]
pub struct LocalCompleteRequest {
    pub batch_id: Uuid,
    pub logits: Vec<f32>,
    pub act_logits: Vec<f32>,
}

pub async fn prepare(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Json<LocalPrepareResponse>, ApiError> {
    let (file, fields) = crate::extract::read_multipart(multipart)
        .await?
        .into_parts()?;
    let language = fields.get("language").cloned();
    let rules = parse_rules(fields.get("rules").map(String::as_str))?;
    let task_state = state.clone();
    let pdfium = state.pdfium.clone();
    let response = tokio::task::spawn_blocking(move || {
        prepare_blocking(&task_state, &file, language.as_deref(), rules, pdfium)
    })
    .await
    .map_err(|error| ApiError::internal(format!("local prepare task failed: {error}")))??;
    Ok(Json(response))
}

fn prepare_blocking(
    state: &AppState,
    file: &UploadedFile,
    language: Option<&str>,
    rules: Option<Vec<String>>,
    pdfium: Option<Arc<clauseguard_docs::Pdfium>>,
) -> Result<LocalPrepareResponse, ApiError> {
    let local = state.local.as_ref().ok_or_else(|| {
        ApiError::service_unavailable(
            "On-device inference needs the Laya tokenizer and rl_agent_config.json",
        )
    })?;
    let extracted = extract_document(
        state.config.as_ref(),
        state.playbook.as_ref(),
        &file.filename,
        &file.bytes,
        language,
        pdfium.as_deref(),
    )?;
    let selected_rules = audit::select_rules(&state.playbook, rules.as_deref())?;
    let clauses: Vec<String> = extracted
        .clauses
        .iter()
        .map(|clause| clause.text.clone())
        .collect();

    let mut items = Vec::new();
    let mut rows = Vec::new();
    for clause in &clauses {
        for rule in &selected_rules {
            let prompt = state
                .playbook
                .render_prompt(rule, clause, &extracted.language)
                .map_err(|error| ApiError::internal(error.to_string()))?;
            for (question_id, question) in state.questions.iter() {
                let (ids, markers) = SequenceBuilder::build(
                    &local.tokenizer,
                    &Value::String(prompt.clone()),
                    question,
                    local.config.max_len,
                    local.config.head_max_len,
                    false,
                )
                .map_err(|error| ApiError::internal(error.to_string()))?;
                items.push(SequenceItem::new(
                    ids,
                    markers.clone(),
                    question.question_type(),
                ));
                rows.push(LocalRow {
                    question_id: question_id.to_string(),
                });
            }
        }
    }

    if rows.len() > MAX_ROWS {
        return Err(ApiError::coded(
            StatusCode::PAYLOAD_TOO_LARGE,
            "local_batch_too_large",
            format!(
                "On-device analysis is limited to {MAX_ROWS} model rows; this document needs {}. Use the server path.",
                rows.len()
            ),
        ));
    }

    let batch = Collator::collate(&items, local.tokenizer.special().pad_id)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let rule_ids = selected_rules
        .iter()
        .map(|rule| rule.id.clone())
        .collect::<Vec<_>>();
    let document = AnalyzeDocument {
        kind: extracted.kind,
        sha256: extracted.sha256.clone(),
        language: extracted.language.clone(),
        blocks: extracted.blocks.len(),
        clauses: extracted.clauses.len(),
        model: "Laya fp16 (on-device)".to_string(),
        playbook_version: state.playbook.version,
    };
    let response = LocalPrepareResponse {
        batch_id: Uuid::nil(),
        document,
        batch: LocalBatch {
            count: batch.count,
            sequence_length: batch.sequence_length,
            marker_count: batch.marker_count,
            input_ids: encode_i64(&batch.input_ids),
            attention_mask: encode_i64(&batch.attention_mask),
            marker_pos: encode_i64(&batch.marker_pos),
            marker_mask: encode_bool(&batch.marker_mask),
            qtype: encode_i64(&batch.qtype),
            marker_counts: batch.marker_counts.clone(),
        },
    };
    let prepared = PreparedBatch {
        created: Instant::now(),
        extracted,
        rows,
        marker_counts: batch.marker_counts,
        marker_count: batch.marker_count,
        questions_len: state.questions.len(),
        rule_ids,
    };
    let batch_id = state.local_batches.insert(prepared);
    Ok(LocalPrepareResponse {
        batch_id,
        ..response
    })
}

pub async fn complete(
    State(state): State<AppState>,
    Json(request): Json<LocalCompleteRequest>,
) -> Result<Json<AnalyzeResponse>, ApiError> {
    let prepared = state
        .local_batches
        .take(request.batch_id)
        .ok_or_else(|| ApiError::not_found("on-device batch not found or expired"))?;
    let local = state
        .local
        .as_ref()
        .ok_or_else(|| ApiError::service_unavailable("On-device inference is not configured"))?;
    let response = decode(&state, local, prepared, request)?;
    Ok(Json(response))
}

fn decode(
    state: &AppState,
    local: &LocalInference,
    prepared: PreparedBatch,
    request: LocalCompleteRequest,
) -> Result<AnalyzeResponse, ApiError> {
    let row_count = prepared.rows.len();
    if row_count == 0 {
        return Err(ApiError::bad_request("the prepared batch has no rows"));
    }
    let expected_logits = row_count
        .checked_mul(prepared.marker_count)
        .ok_or_else(|| ApiError::bad_request("invalid batch size"))?;
    if request.logits.len() != expected_logits {
        return Err(ApiError::bad_request(format!(
            "expected {expected_logits} logits, got {}",
            request.logits.len()
        )));
    }
    if !request.act_logits.len().is_multiple_of(row_count) {
        return Err(ApiError::bad_request(
            "act_logits length must divide by the number of rows",
        ));
    }
    let n_act = request.act_logits.len() / row_count;
    if n_act < 2 {
        return Err(ApiError::bad_request("act_logits has too few columns"));
    }

    let mut answers = Vec::with_capacity(row_count);
    for (row_index, row) in prepared.rows.iter().enumerate() {
        let question = state.questions.get(&row.question_id).ok_or_else(|| {
            ApiError::bad_request(format!("unknown question {}", row.question_id))
        })?;
        let k = prepared.marker_counts[row_index];
        let start = row_index * prepared.marker_count;
        let temperature =
            Calibration::resolve_temperature(&local.config, question.question_type(), k);
        let p = Calibration::probabilities(
            &request.logits[start..start + prepared.marker_count],
            k,
            temperature,
        );
        let act_start = row_index * n_act;
        let action = ActionInfo {
            act_probability: Calibration::round4(
                Calibration::softmax(&request.act_logits[act_start..act_start + n_act])[0],
            ),
        };
        answers.push(build_answer(question, &p, action));
    }

    let levels = &state.playbook.output_contract.risk.levels;
    let labels = &state.playbook.output_contract.decision.labels;
    let mut model_answers = Vec::with_capacity(row_count / prepared.questions_len.max(1));
    for (group_index, group) in answers.chunks(prepared.questions_len).enumerate() {
        let base = group_index * prepared.questions_len;
        let mut by_id = HashMap::new();
        for (offset, answer) in group.iter().enumerate() {
            if let Some(row) = prepared.rows.get(base + offset) {
                by_id.insert(row.question_id.as_str(), answer);
            }
        }
        let decision = by_id
            .get("decision")
            .and_then(|answer| answer.as_choice())
            .ok_or_else(|| ApiError::internal("model returned no decision answer"))?;
        let risk = by_id
            .get("risk")
            .and_then(|answer| answer.as_score())
            .ok_or_else(|| ApiError::internal("model returned no risk answer"))?;
        let review = by_id
            .get("review")
            .and_then(|answer| answer.as_noul())
            .ok_or_else(|| ApiError::internal("model returned no review answer"))?;

        let decision = if labels.iter().any(|label| label == &decision.choice) {
            decision.choice.clone()
        } else {
            "escalate".to_string()
        };
        let risk = levels
            .get(risk.most_likely_level())
            .cloned()
            .unwrap_or_else(|| "critical".to_string());
        model_answers.push(ModelAnswer {
            decision,
            risk,
            risk_score: risk_value(&by_id, "risk"),
            review: review.value(),
            review_probability: review.probability,
            confidence: by_id
                .get("decision")
                .map(|answer| answer.answer_confidence())
                .unwrap_or(0.0),
            action_probability: by_id
                .get("decision")
                .map(|answer| answer.action().act_probability)
                .unwrap_or(0.0),
        });
    }

    let inference = PrecomputedInference {
        answers: Mutex::new(model_answers.into_iter().collect()),
        label: "Laya fp16 (on-device)".to_string(),
    };
    let local_state = AppState {
        inference: Some(Arc::new(inference) as Arc<dyn Inference>),
        ..state.clone()
    };
    let request = AuditRequest {
        text: None,
        clauses: Some(
            prepared
                .extracted
                .clauses
                .iter()
                .map(|clause| clause.text.clone())
                .collect(),
        ),
        language: Some(prepared.extracted.language.clone()),
        rules: Some(prepared.rule_ids),
    };
    let response = audit::run(&local_state, request)?;
    let clause_ids = prepared
        .extracted
        .clauses
        .iter()
        .map(|clause| clause.id)
        .collect::<Vec<_>>();
    let document = AnalyzeDocument {
        kind: prepared.extracted.kind,
        sha256: prepared.extracted.sha256,
        language: prepared.extracted.language,
        blocks: prepared.extracted.blocks.len(),
        clauses: prepared.extracted.clauses.len(),
        model: response.model.clone(),
        playbook_version: state.playbook.version,
    };
    let findings = findings_from_response(response, &clause_ids);
    let clauses = group_findings(prepared.extracted.clauses, &findings);
    Ok(AnalyzeResponse { document, clauses })
}

fn risk_value(by_id: &HashMap<&str, &Answer>, id: &str) -> f64 {
    by_id
        .get(id)
        .and_then(|answer| answer.as_score())
        .map(|answer| answer.score)
        .unwrap_or(0.0)
}

/// A single-use inference backend that replays decoded answers in the order the
/// audit asks for them.
struct PrecomputedInference {
    answers: Mutex<VecDeque<ModelAnswer>>,
    label: String,
}

impl Inference for PrecomputedInference {
    fn predict(
        &self,
        _prompt: &str,
        _questions: &laya::QuestionSet,
        _clause: &str,
    ) -> Result<ModelAnswer, InferenceError> {
        self.answers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .ok_or_else(|| InferenceError::Answer("no precomputed answer left".to_string()))
    }

    fn model_name(&self) -> &str {
        &self.label
    }
}

fn parse_rules(raw: Option<&str>) -> Result<Option<Vec<String>>, ApiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    serde_json::from_str(raw).map(Some).map_err(|error| {
        ApiError::bad_request(format!("'rules' must be a JSON array of rule ids: {error}"))
    })
}

fn encode_i64(values: &[i64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    STANDARD.encode(bytes)
}

fn encode_bool(values: &[bool]) -> String {
    STANDARD.encode(
        values
            .iter()
            .map(|value| u8::from(*value))
            .collect::<Vec<_>>(),
    )
}

/// Port of the crate's private `build_answer`; the public constructors and
/// calibration functions are enough to reproduce it exactly.
fn build_answer(question: &Question, p: &[f64], action: ActionInfo) -> Answer {
    let k = p.len();
    let confidence = Calibration::round4(Calibration::confidence_from_probs(p, k));
    let answer_confidence = Calibration::round4(Calibration::answer_confidence(p, k));
    match question {
        Question::Choice(choice) => {
            let labels: Vec<&str> = choice.labels().collect();
            let n = k.min(labels.len());
            let mut probabilities = IndexMap::with_capacity(n);
            for (label, &probability) in labels.iter().zip(p.iter()).take(n) {
                probabilities.insert((*label).to_string(), Calibration::round4(probability));
            }
            let chosen = labels
                .get(Calibration::arg_max(p))
                .copied()
                .unwrap_or_default()
                .to_string();
            Answer::Choice(ChoiceAnswer::new(
                chosen,
                probabilities,
                confidence,
                answer_confidence,
                action,
            ))
        }
        Question::Score(score) => {
            let probabilities = p.iter().copied().map(Calibration::round4).collect();
            let expected = Calibration::round4(Calibration::expected_score(p));
            Answer::Score(ScoreAnswer::new(
                expected,
                score
                    .levels()
                    .iter()
                    .map(|level| Value::String(PythonJson::criterion(level)))
                    .collect(),
                probabilities,
                confidence,
                answer_confidence,
                action,
            ))
        }
        Question::Noul(_) => {
            let p_true = p[1];
            Answer::Noul(NoulAnswer::new(
                Calibration::round4(p_true),
                Calibration::round4(p_true.max(1.0 - p_true)),
                answer_confidence,
                action,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::build_answer;
    use laya::{ActionInfo, Answer, Question};
    use serde_json::Value;

    fn action() -> ActionInfo {
        ActionInfo {
            act_probability: 1.0,
        }
    }

    #[test]
    fn choice_answer_uses_the_highest_probability_label() {
        let question = Question::choice(
            "decision",
            [
                ("accept", Value::Null),
                ("redline", Value::Null),
                ("escalate", Value::Null),
            ],
        )
        .expect("question should build");
        let answer = build_answer(&question, &[0.7, 0.2, 0.1], action());
        let choice = answer.as_choice().expect("choice answer");
        assert_eq!(choice.choice, "accept");
        assert_eq!(choice.probabilities["accept"], 0.7);
        assert_eq!(answer.answer_confidence(), 0.7);
    }

    #[test]
    fn score_answer_keeps_the_expected_level() {
        let question = Question::score(
            "risk",
            ["low", "medium", "high", "critical"].map(|level| Value::String(level.to_string())),
        )
        .expect("question should build");
        let answer = build_answer(&question, &[0.1, 0.2, 0.6, 0.1], action());
        let score = answer.as_score().expect("score answer");
        assert_eq!(score.most_likely_level(), 2);
        assert!((score.score - 1.7).abs() < 1e-9);
    }

    #[test]
    fn noul_answer_reports_the_true_branch() {
        let question = Question::noul("review", Value::Null, Value::Null);
        let answer = build_answer(&question, &[0.25, 0.75], action());
        let noul = answer.as_noul().expect("noul answer");
        assert!(noul.value());
        assert_eq!(noul.probability, 0.75);
    }

    #[test]
    fn choice_answer_is_a_public_answer_variant() {
        let question = Question::choice(
            "decision",
            [
                ("accept", Value::Null),
                ("redline", Value::Null),
                ("escalate", Value::Null),
            ],
        )
        .expect("question should build");
        let answer = build_answer(&question, &[0.7, 0.2, 0.1], action());
        assert!(matches!(answer, Answer::Choice(_)));
        assert_eq!(answer.answer_confidence(), 0.7);
    }
}
