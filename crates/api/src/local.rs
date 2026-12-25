//! Server-assisted on-device inference.
//!
//! The browser downloads the fp16 model and runs the forward pass on WebGPU. The
//! server still extracts the document, tokenizes it, builds the exact Laya
//! marker batch, and decodes the logits into the same findings as the server
//! path. That keeps the playbook logic in Rust while moving the heavy matmuls
//! to the visitor's GPU.
//!
//! An analysis has two model stages. `prepare` returns the clause-type batch,
//! `route` turns its logits into the batch of rules that apply, and `complete`
//! turns those logits into findings. When the caller names the rules there is
//! nothing to classify, so `prepare` returns the rule batch directly.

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
    LayaTokenizer, NoulAnswer, PythonJson, Question, QuestionSet, ScoreAnswer, SequenceBuilder,
    SequenceItem,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    analyze::{AnalyzeDocument, AnalyzeResponse},
    api::ApiError,
    audit::{self, AuditRequest},
    clause_type,
    documents::routes::{findings_from_response, group_findings, types_from_response},
    extract::{extract_document, UploadedFile},
    inference::{
        model_answer, type_probabilities, Inference, InferenceError, ModelAnswer, LONG_CLAUSE_CHARS,
    },
    playbook::Rule,
    state::AppState,
};

/// One prepared stage is a transient batch, not a stored document.
const BATCH_TTL: Duration = Duration::from_secs(10 * 60);

/// The browser forwards only logits, so the prepared tensors are the payload.
/// A stage larger than this falls back to the server path.
const MAX_ROWS: usize = 2_400;

const MODEL_LABEL: &str = "Laya fp16 (on-device)";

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
        crate::inference::validate_tokenizer_file(model_dir)?;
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

/// What the browser is being asked, and what the next request needs.
enum Stage {
    ClauseType,
    Rules {
        /// Type probabilities per clause; `None` when the caller named the rules.
        types: Option<Vec<Vec<(String, f64)>>>,
        named_rules: Option<Vec<String>>,
    },
}

struct PreparedBatch {
    created: Instant,
    extracted: crate::extract::Extracted,
    stage: Stage,
    encoded: Encoded,
}

/// The shape needed to read a stage's logits back.
struct Encoded {
    /// Question id of each row.
    rows: Vec<String>,
    marker_counts: Vec<usize>,
    marker_count: usize,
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

    /// Remove a batch if it is at the stage the caller expects. A batch at the
    /// other stage stays, so a request to the wrong route does not lose it.
    fn take(&self, id: Uuid, wants_types: bool) -> Result<PreparedBatch, ApiError> {
        self.prune();
        let mut batches = self.lock();
        let batch = batches
            .get(&id)
            .ok_or_else(|| ApiError::not_found("on-device batch not found or expired"))?;
        if matches!(batch.stage, Stage::ClauseType) != wants_types {
            return Err(ApiError::conflict(
                "wrong_stage",
                if wants_types {
                    "this batch is past the clause-type stage; send it to /v1/analyze/local/complete"
                } else {
                    "this batch still needs its clause types; send it to /v1/analyze/local/route"
                },
            ));
        }
        batches
            .remove(&id)
            .ok_or_else(|| ApiError::not_found("on-device batch not found or expired"))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalStage {
    /// Send the logits to `/v1/analyze/local/route`.
    ClauseType,
    /// Send the logits to `/v1/analyze/local/complete`.
    Rules,
}

#[derive(Debug, Serialize)]
pub struct LocalPrepareResponse {
    pub batch_id: Uuid,
    pub stage: LocalStage,
    pub document: AnalyzeDocument,
    /// `None` when no rule applies to any clause. Complete it with empty logits.
    pub batch: Option<LocalBatch>,
}

/// The browser's answer to one stage.
#[derive(Debug, Deserialize)]
pub struct LocalLogits {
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
    let local = configured(state)?;
    let extracted = extract_document(
        state.config.as_ref(),
        state.playbook.as_ref(),
        &file.filename,
        &file.bytes,
        language,
        pdfium.as_deref(),
    )?;
    // The server scans a long clause in windows and the browser cannot, so the
    // two paths would answer it differently. Leave those documents to the server.
    if let Some(index) = extracted
        .clauses
        .iter()
        .position(|clause| clause.text.chars().count() > LONG_CLAUSE_CHARS)
    {
        return Err(ApiError::coded(
            StatusCode::PAYLOAD_TOO_LARGE,
            "local_clause_too_long",
            format!(
                "Clause {} is over {LONG_CLAUSE_CHARS} characters, the on-device limit. Use the server path.",
                index + 1
            ),
        ));
    }

    let document = document_summary(state, &extracted);
    match rules {
        Some(ids) => {
            let selected = audit::select_rules(&state.playbook, Some(&ids))?;
            let per_clause = vec![selected; extracted.clauses.len()];
            let stage = Stage::Rules {
                types: None,
                named_rules: Some(ids),
            };
            rules_response(state, local, extracted, document, &per_clause, stage)
        }
        None => {
            let prompts = extracted
                .clauses
                .iter()
                .map(|clause| {
                    state
                        .playbook
                        .render_type_prompt(&clause.text, &extracted.language)
                        .map_err(|error| ApiError::internal(error.to_string()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (batch, encoded) = encode(local, &state.type_questions, &prompts)?;
            Ok(LocalPrepareResponse {
                batch_id: state.local_batches.insert(PreparedBatch {
                    created: Instant::now(),
                    extracted,
                    stage: Stage::ClauseType,
                    encoded,
                }),
                stage: LocalStage::ClauseType,
                document,
                batch,
            })
        }
    }
}

fn document_summary(state: &AppState, extracted: &crate::extract::Extracted) -> AnalyzeDocument {
    AnalyzeDocument {
        kind: extracted.kind,
        sha256: extracted.sha256.clone(),
        language: extracted.language.clone(),
        blocks: extracted.blocks.len(),
        clauses: extracted.clauses.len(),
        model: MODEL_LABEL.to_string(),
        playbook_version: state.playbook.version,
    }
}

/// Encode the rule stage: one prompt per clause and rule, clause by clause.
/// This is the order the audit asks in, which is how the answers are replayed.
fn rules_response(
    state: &AppState,
    local: &LocalInference,
    extracted: crate::extract::Extracted,
    document: AnalyzeDocument,
    rules_per_clause: &[Vec<&Rule>],
    stage: Stage,
) -> Result<LocalPrepareResponse, ApiError> {
    let mut prompts = Vec::new();
    for (clause, rules) in extracted.clauses.iter().zip(rules_per_clause) {
        for rule in rules {
            prompts.push(
                state
                    .playbook
                    .render_prompt(rule, &clause.text, &extracted.language)
                    .map_err(|error| ApiError::internal(error.to_string()))?,
            );
        }
    }
    let (batch, encoded) = encode(local, &state.questions, &prompts)?;
    Ok(LocalPrepareResponse {
        batch_id: state.local_batches.insert(PreparedBatch {
            created: Instant::now(),
            extracted,
            stage,
            encoded,
        }),
        stage: LocalStage::Rules,
        document,
        batch,
    })
}

/// Tokenize every question for every prompt into one batch, prompt by prompt.
fn encode(
    local: &LocalInference,
    questions: &QuestionSet,
    prompts: &[String],
) -> Result<(Option<LocalBatch>, Encoded), ApiError> {
    let row_count = prompts.len() * questions.len();
    if row_count > MAX_ROWS {
        return Err(ApiError::coded(
            StatusCode::PAYLOAD_TOO_LARGE,
            "local_batch_too_large",
            format!(
                "On-device analysis is limited to {MAX_ROWS} model rows; this document needs {row_count}. Use the server path."
            ),
        ));
    }
    if row_count == 0 {
        return Ok((
            None,
            Encoded {
                rows: Vec::new(),
                marker_counts: Vec::new(),
                marker_count: 0,
            },
        ));
    }

    let mut items = Vec::with_capacity(row_count);
    let mut rows = Vec::with_capacity(row_count);
    for prompt in prompts {
        let prompt = Value::String(prompt.clone());
        for (question_id, question) in questions.iter() {
            let (ids, markers) = SequenceBuilder::build(
                &local.tokenizer,
                &prompt,
                question,
                local.config.max_len,
                local.config.head_max_len,
                false,
            )
            .map_err(|error| ApiError::internal(error.to_string()))?;
            items.push(SequenceItem::new(ids, markers, question.question_type()));
            rows.push(question_id.to_string());
        }
    }
    let batch = Collator::collate(&items, local.tokenizer.special().pad_id)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let encoded = Encoded {
        rows,
        marker_counts: batch.marker_counts.clone(),
        marker_count: batch.marker_count,
    };
    Ok((
        Some(LocalBatch {
            count: batch.count,
            sequence_length: batch.sequence_length,
            marker_count: batch.marker_count,
            input_ids: encode_i64(&batch.input_ids),
            attention_mask: encode_i64(&batch.attention_mask),
            marker_pos: encode_i64(&batch.marker_pos),
            marker_mask: encode_bool(&batch.marker_mask),
            qtype: encode_i64(&batch.qtype),
            marker_counts: batch.marker_counts,
        }),
        encoded,
    ))
}

/// `POST /v1/analyze/local/route`: clause-type logits in, rule batch out.
pub async fn route(
    State(state): State<AppState>,
    Json(request): Json<LocalLogits>,
) -> Result<Json<LocalPrepareResponse>, ApiError> {
    let task_state = state.clone();
    let response = tokio::task::spawn_blocking(move || route_blocking(&task_state, &request))
        .await
        .map_err(|error| ApiError::internal(format!("local route task failed: {error}")))??;
    Ok(Json(response))
}

fn route_blocking(
    state: &AppState,
    request: &LocalLogits,
) -> Result<LocalPrepareResponse, ApiError> {
    let local = configured(state)?;
    let prepared = state.local_batches.take(request.batch_id, true)?;
    let types = decode(local, &state.type_questions, &prepared.encoded, request)?
        .iter()
        .map(|answer| type_probabilities(Some(answer)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| ApiError::internal(error.to_string()))?;
    let per_clause: Vec<Vec<&Rule>> = types
        .iter()
        .map(|probabilities| {
            let typing = clause_type::route(&state.playbook, probabilities);
            clause_type::rules_for(&state.playbook, &typing)
        })
        .collect();
    let document = document_summary(state, &prepared.extracted);
    let stage = Stage::Rules {
        types: Some(types),
        named_rules: None,
    };
    rules_response(
        state,
        local,
        prepared.extracted,
        document,
        &per_clause,
        stage,
    )
}

/// `POST /v1/analyze/local/complete`: rule logits in, findings out.
pub async fn complete(
    State(state): State<AppState>,
    Json(request): Json<LocalLogits>,
) -> Result<Json<AnalyzeResponse>, ApiError> {
    let local = configured(&state)?;
    let prepared = state.local_batches.take(request.batch_id, false)?;
    let response = finish(&state, local, prepared, &request)?;
    Ok(Json(response))
}

fn configured(state: &AppState) -> Result<&LocalInference, ApiError> {
    state.local.as_deref().ok_or_else(|| {
        ApiError::service_unavailable(
            "On-device inference needs the Laya tokenizer and rl_agent_config.json",
        )
    })
}

/// Turn a stage's raw logits into one calibrated answer per row.
fn decode(
    local: &LocalInference,
    questions: &QuestionSet,
    encoded: &Encoded,
    request: &LocalLogits,
) -> Result<Vec<Answer>, ApiError> {
    let row_count = encoded.rows.len();
    let expected_logits = row_count
        .checked_mul(encoded.marker_count)
        .ok_or_else(|| ApiError::bad_request("invalid batch size"))?;
    if request.logits.len() != expected_logits {
        return Err(ApiError::bad_request(format!(
            "expected {expected_logits} logits, got {}",
            request.logits.len()
        )));
    }
    if row_count == 0 {
        return Ok(Vec::new());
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
    for (row_index, question_id) in encoded.rows.iter().enumerate() {
        let question = questions
            .get(question_id)
            .ok_or_else(|| ApiError::internal(format!("unknown question {question_id}")))?;
        let start = row_index * encoded.marker_count;
        let act_start = row_index * n_act;
        answers.push(answer_from_logits(
            &local.config,
            question,
            &request.logits[start..start + encoded.marker_count],
            encoded.marker_counts[row_index],
            &request.act_logits[act_start..act_start + n_act],
        ));
    }
    Ok(answers)
}

/// Calibrate one row of raw logits into an answer, as the engine does.
fn answer_from_logits(
    config: &LayaConfig,
    question: &Question,
    logits: &[f32],
    k: usize,
    act_logits: &[f32],
) -> Answer {
    let temperature = Calibration::resolve_temperature(config, question.question_type(), k);
    let p = Calibration::probabilities(logits, k, temperature);
    let action = ActionInfo {
        act_probability: Calibration::round4(Calibration::softmax(act_logits)[0]),
    };
    build_answer(question, &p, action)
}

fn finish(
    state: &AppState,
    local: &LocalInference,
    prepared: PreparedBatch,
    request: &LocalLogits,
) -> Result<AnalyzeResponse, ApiError> {
    let Stage::Rules { types, named_rules } = prepared.stage else {
        return Err(ApiError::internal("the prepared batch has no rule stage"));
    };
    let answers = decode(local, &state.questions, &prepared.encoded, request)?;
    let questions_len = state.questions.len().max(1);

    let model_answers = prepared
        .encoded
        .rows
        .chunks(questions_len)
        .zip(answers.chunks(questions_len))
        .map(|(rows, group)| {
            let by_id: HashMap<&str, &Answer> =
                rows.iter().map(String::as_str).zip(group).collect();
            model_answer(|id| by_id.get(id).copied(), &state.playbook.output_contract)
        })
        .collect::<Result<VecDeque<_>, _>>()
        .map_err(|error| ApiError::internal(error.to_string()))?;

    let inference = PrecomputedInference {
        types: Mutex::new(types.unwrap_or_default().into()),
        answers: Mutex::new(model_answers),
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
        rules: named_rules,
    };
    let response = audit::run(&local_state, request)?;
    let clause_ids = prepared
        .extracted
        .clauses
        .iter()
        .map(|clause| clause.id)
        .collect::<Vec<_>>();
    let document = document_summary(state, &prepared.extracted);
    let types = types_from_response(&response, &clause_ids);
    let findings = findings_from_response(response, &clause_ids);
    let clauses = group_findings(prepared.extracted.clauses, &types, &findings);
    Ok(AnalyzeResponse { document, clauses })
}

/// A single-use inference backend that replays decoded answers in the order the
/// audit asks for them.
struct PrecomputedInference {
    types: Mutex<VecDeque<Vec<(String, f64)>>>,
    answers: Mutex<VecDeque<ModelAnswer>>,
}

fn next<T>(queue: &Mutex<VecDeque<T>>) -> Result<T, InferenceError> {
    queue
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pop_front()
        .ok_or_else(|| InferenceError::Answer("no precomputed answer left".to_string()))
}

impl Inference for PrecomputedInference {
    fn classify(
        &self,
        _prompt: &str,
        _questions: &QuestionSet,
        _clause: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError> {
        next(&self.types)
    }

    fn predict(
        &self,
        _prompt: &str,
        _questions: &QuestionSet,
        _clause: &str,
    ) -> Result<ModelAnswer, InferenceError> {
        next(&self.answers)
    }

    fn model_name(&self) -> &str {
        MODEL_LABEL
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
mod agreement;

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
