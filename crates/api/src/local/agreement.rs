//! The server path and the on-device path must return the same review.
//!
//! Both sides get the same stand-in for the network: a function of the token
//! ids alone. A prompt, question, token, row order or routing decision that
//! differs between the paths therefore changes the answers and fails the test.
//! `training/` holds the same comparison against a real checkpoint.

use std::{collections::HashMap, io::Write, path::PathBuf, sync::Arc, time::Instant};

use axum::{
    body::Body,
    http::{Request, StatusCode},
    Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use http_body_util::BodyExt;
use laya::{
    Answer, HfTokenizer, LayaConfig, LayaTokenizer, Question, QuestionSet, SequenceBuilder,
};
use serde_json::{json, Value};
use tower::ServiceExt;
use zip::write::SimpleFileOptions;

use super::{answer_from_logits, LocalBatchStore, LocalInference};
use crate::{
    build_app,
    config::{Config, InferenceBackend},
    documents::DocumentStore,
    inference::{
        model_answer, type_probabilities, Inference, InferenceError, ModelAnswer, LONG_CLAUSE_CHARS,
    },
    jobs::JobStore,
    playbook::{Playbook, CLAUSE_TYPE_ID},
    state::AppState,
};

const PAYMENT: &str = "Customer shall pay each undisputed invoice within ninety days.";
const MIXED: &str = "Late payment bears interest and the liability of Supplier is unlimited.";
const UNCERTAIN: &str = "The ambiguous arrangement continues as agreed.";
const NOT_COVERED: &str = "This Agreement may be executed in counterparts.";
const INDEMNITY: &str = "Supplier shall indemnify Customer against every claim.";
const SPECIAL: [&str; 5] = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"];

/// The network stand-in. Type rows read the clause back from the tokens and
/// answer by keyword; every other row is a hash of its tokens.
struct Network {
    words: HashMap<u32, String>,
    labels: Vec<String>,
}

impl Network {
    fn forward(&self, ids: &[u32], options: usize) -> (Vec<f32>, [f32; 2]) {
        let seed = ids.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, id| {
            (hash ^ u64::from(*id)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        let noise = |index: usize| ((seed.rotate_left(index as u32 * 11) % 4_001) as f32) / 1_000.0;
        let act = [noise(6), noise(7)];
        if options != self.labels.len() {
            return ((0..options).map(noise).collect(), act);
        }
        let text: Vec<&str> = ids.iter().map(|id| self.words[id].as_str()).collect();
        let text = text.join(" ");
        let clause = text.rsplit("CLAUSE").next().unwrap_or_default();
        let labels: Vec<&str> = self.labels.iter().map(String::as_str).collect();
        let logits = crate::inference::fake_types(&labels, clause)
            .into_iter()
            .map(|(_, probability)| probability.ln() as f32)
            .collect();
        (logits, act)
    }
}

/// The server side: one sequence at a time, as the engine builds them.
struct ServerPath {
    local: Arc<LocalInference>,
    network: Arc<Network>,
}

impl ServerPath {
    fn ask(&self, prompt: &str, questions: &QuestionSet) -> HashMap<String, Answer> {
        questions
            .iter()
            .map(|(id, question)| {
                let (ids, markers) = SequenceBuilder::build(
                    &self.local.tokenizer,
                    &Value::String(prompt.to_string()),
                    question,
                    self.local.config.max_len,
                    self.local.config.head_max_len,
                    false,
                )
                .expect("sequence should build");
                let (logits, act) = self.network.forward(&ids, markers.len());
                let answer =
                    answer_from_logits(&self.local.config, question, &logits, markers.len(), &act);
                (id.to_string(), answer)
            })
            .collect()
    }
}

impl Inference for ServerPath {
    fn classify(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        _clause: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError> {
        type_probabilities(self.ask(prompt, questions).get(CLAUSE_TYPE_ID))
    }

    fn predict(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        _clause: &str,
    ) -> Result<ModelAnswer, InferenceError> {
        let playbook = playbook();
        let answers = self.ask(prompt, questions);
        model_answer(|id| answers.get(id), &playbook.output_contract)
    }

    fn model_name(&self) -> &str {
        "server"
    }
}

fn playbook() -> Playbook {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml");
    let mut playbook = Playbook::load(&path).expect("project playbook should be valid");
    // Retuning the shipped thresholds must not change what these tests mean.
    playbook.clause_types.run_threshold = 0.25;
    playbook.clause_types.min_confidence = 0.6;
    playbook
}

/// A word-level tokenizer over exactly the words these tests can send.
fn tokenizer(playbook: &Playbook, clauses: &[&str]) -> (HfTokenizer, HashMap<u32, String>) {
    let mut text = clauses.join("\n");
    text.push_str(&std::fs::read_to_string(playbook_path()).expect("playbook should read"));
    for clause in clauses {
        for rule in &playbook.rules {
            text.push_str(&playbook.render_prompt(rule, clause, "en").expect("prompt"));
        }
        text.push_str(&playbook.render_type_prompt(clause, "en").expect("prompt"));
    }
    for extra in [
        "choice", "score", "noul", "false", "true", "question", "options",
    ] {
        text.push(' ');
        text.push_str(extra);
    }

    let mut vocab: serde_json::Map<String, Value> = SPECIAL
        .iter()
        .enumerate()
        .map(|(id, word)| (word.to_string(), json!(id)))
        .collect();
    // The same split as the tokenizer's `Whitespace` pre-tokenizer.
    let words = regex::Regex::new(r"\w+|[^\w\s]+").expect("valid pattern");
    for word in words.find_iter(&text) {
        let next = vocab.len();
        vocab
            .entry(word.as_str().to_string())
            .or_insert_with(|| json!(next));
    }
    let by_id = vocab
        .iter()
        .map(|(word, id)| (id.as_u64().expect("id") as u32, word.clone()))
        .collect();
    let added: Vec<Value> = SPECIAL
        .iter()
        .enumerate()
        .map(|(id, word)| {
            json!({ "id": id, "content": word, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true })
        })
        .collect();
    let spec = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null, "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });

    let path = std::env::temp_dir().join(format!("clauseguard-{}.json", uuid::Uuid::new_v4()));
    std::fs::write(&path, spec.to_string()).expect("tokenizer should write");
    let loaded = HfTokenizer::from_file_with_config(&path, None).expect("tokenizer should load");
    std::fs::remove_file(&path).expect("tokenizer should be removed");
    (loaded, by_id)
}

fn playbook_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml")
}

fn app(clauses: &[&str]) -> (Router, Arc<Network>) {
    let playbook = playbook();
    let (tokenizer, words) = tokenizer(&playbook, clauses);
    let type_questions = playbook.build_type_questions().expect("type question");
    let labels = match type_questions.get(CLAUSE_TYPE_ID) {
        Some(Question::Choice(choice)) => choice.labels().map(str::to_string).collect(),
        _ => panic!("the clause type is a choice question"),
    };
    let network = Arc::new(Network { words, labels });
    // Uneven temperatures, so a path that skips calibration is caught.
    let config = LayaConfig::parse(
        r#"{"max_len": 1024, "head_max_len": 512, "temperature": [1.3, 0.8, 1.7]}"#,
    )
    .expect("config should parse");
    let local = Arc::new(LocalInference { tokenizer, config });
    let app = build_app(AppState {
        inference: Some(Arc::new(ServerPath {
            local: local.clone(),
            network: network.clone(),
        })),
        questions: Arc::new(playbook.build_questions().expect("questions")),
        type_questions: Arc::new(type_questions),
        playbook: Arc::new(playbook),
        config: Arc::new(Config {
            bind_addr: "127.0.0.1:0".parse().expect("valid socket address"),
            inference_backend: InferenceBackend::Fake,
            model_dir: PathBuf::from("/nonexistent/model"),
            model_label: "server".to_string(),
            model_checkpoint: "multilingual".to_string(),
            playbook_path: playbook_path(),
            model_required: false,
            device: "cpu".to_string(),
            engine_threads: None,
            max_clauses: 200,
            max_clause_chars: 12_000,
            max_body_bytes: 5 * 1024 * 1024,
            max_upload_bytes: 25 * 1024 * 1024,
            pdfium_library_path: None,
        }),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(JobStore::new()),
        local: Some(local),
        local_batches: Arc::new(LocalBatchStore::new()),
        pdfium: None,
        model_error: None,
        started: Instant::now(),
    });
    (app, network)
}

/// A numbered heading before each clause, so each becomes its own clause.
fn docx(clauses: &[&str]) -> Vec<u8> {
    let paragraphs: String = clauses
        .iter()
        .enumerate()
        .map(|(index, clause)| {
            let number = index + 1;
            [format!("{number}. SECTION"), clause.to_string()]
                .map(|text| format!("<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"))
                .concat()
        })
        .collect();
    let document = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{paragraphs}</w:body></w:document>"#
    );
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    writer
        .start_file("word/document.xml", SimpleFileOptions::default())
        .expect("zip entry");
    writer.write_all(document.as_bytes()).expect("zip data");
    writer.finish().expect("zip").into_inner()
}

async fn send(app: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.clone().oneshot(request).await.expect("an answer");
    let status = response.status();
    let bytes = response.into_body().collect().await.expect("a body");
    let body = serde_json::from_slice(&bytes.to_bytes()).expect("JSON body");
    (status, body)
}

async fn upload(
    app: &Router,
    path: &str,
    clauses: &[&str],
    rules: Option<&str>,
) -> (StatusCode, Value) {
    let mut body =
        b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"c.docx\"\r\n\r\n"
            .to_vec();
    body.extend(docx(clauses));
    for (name, value) in [("language", Some("en")), ("rules", rules)] {
        if let Some(value) = value {
            body.extend(
                format!(
                    "\r\n--b\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
                )
                .bytes(),
            );
        }
    }
    body.extend(b"\r\n--b--\r\n");
    let request = Request::post(path)
        .header("content-type", "multipart/form-data; boundary=b")
        .body(Body::from(body))
        .expect("request");
    send(app, request).await
}

async fn post(app: &Router, path: &str, body: &Value) -> (StatusCode, Value) {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request");
    send(app, request).await
}

fn i64s(value: &Value) -> Vec<i64> {
    STANDARD
        .decode(value.as_str().expect("base64"))
        .expect("base64")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| i64::from_le_bytes(*bytes))
        .collect()
}

/// What the browser worker does with one stage: run the batch, return logits.
fn browser(network: &Network, stage: &Value) -> Value {
    let batch = &stage["batch"];
    let (mut logits, mut act_logits) = (Vec::new(), Vec::new());
    if !batch.is_null() {
        let length = batch["sequence_length"].as_u64().expect("length") as usize;
        let markers = batch["marker_count"].as_u64().expect("markers") as usize;
        let ids = i64s(&batch["input_ids"]);
        let mask = i64s(&batch["attention_mask"]);
        for (row, (ids, mask)) in ids.chunks(length).zip(mask.chunks(length)).enumerate() {
            let ids: Vec<u32> = ids
                .iter()
                .zip(mask)
                .filter(|(_, keep)| **keep == 1)
                .map(|(id, _)| *id as u32)
                .collect();
            let options = batch["marker_counts"][row].as_u64().expect("count") as usize;
            let (mut row_logits, act) = network.forward(&ids, options);
            // Padding markers carry garbage that decoding must ignore.
            row_logits.resize(markers, 99.0);
            logits.extend(row_logits);
            act_logits.extend(act);
        }
    }
    json!({ "batch_id": stage["batch_id"], "logits": logits, "act_logits": act_logits })
}

/// The whole on-device flow. Returns the review and the stages it went through.
async fn on_device(
    app: &Router,
    network: &Network,
    clauses: &[&str],
    rules: Option<&str>,
) -> (Value, Vec<String>) {
    let (status, mut stage) = upload(app, "/v1/analyze/local/prepare", clauses, rules).await;
    assert_eq!(status, StatusCode::OK, "{stage}");
    let mut stages = vec![stage["stage"].as_str().expect("stage").to_string()];
    if stage["stage"] == "clause_type" {
        let answer = browser(network, &stage);
        let (status, next) = post(app, "/v1/analyze/local/route", &answer).await;
        assert_eq!(status, StatusCode::OK, "{next}");
        stages.push(next["stage"].as_str().expect("stage").to_string());
        stage = next;
    }
    let answer = browser(network, &stage);
    let (status, review) = post(app, "/v1/analyze/local/complete", &answer).await;
    assert_eq!(status, StatusCode::OK, "{review}");
    (review, stages)
}

/// Drop what legitimately differs: random ids and the model label.
fn comparable(mut review: Value) -> Value {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                for key in ["model", "id", "clause_id", "document_id", "created_at"] {
                    // A clause type's id is its name, not a random id.
                    let random = map
                        .get(key)
                        .and_then(Value::as_str)
                        .is_some_and(|text| key != "id" || uuid::Uuid::parse_str(text).is_ok());
                    if random {
                        map.remove(key);
                    }
                }
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut review);
    review
}

#[tokio::test]
async fn both_paths_return_the_same_review() {
    let clauses = [PAYMENT, MIXED, UNCERTAIN, NOT_COVERED, INDEMNITY];
    let (app, network) = app(&clauses);
    let (status, server) = upload(&app, "/v1/analyze", &clauses, None).await;
    assert_eq!(status, StatusCode::OK, "{server}");
    let (device, stages) = on_device(&app, &network, &clauses, None).await;

    assert_eq!(stages, ["clause_type", "rules"]);
    assert_eq!(comparable(server.clone()), comparable(device));

    // The comparison means little unless every state is in it.
    let states: Vec<(&str, usize)> = server["clauses"]
        .as_array()
        .expect("clauses")
        .iter()
        .map(|clause| {
            (
                clause["clause_type"]["status"].as_str().expect("status"),
                clause["findings"].as_array().expect("findings").len(),
            )
        })
        .collect();
    assert_eq!(
        states,
        [
            ("covered", 1),
            ("covered", 2),
            ("uncertain", 0),
            ("not_covered", 0),
            ("covered", 1),
        ]
    );
}

#[tokio::test]
async fn both_paths_agree_when_the_caller_names_the_rules() {
    let clauses = [PAYMENT, NOT_COVERED];
    let rules = Some(r#"["termination","payment"]"#);
    let (app, network) = app(&clauses);
    let (_, server) = upload(&app, "/v1/analyze", &clauses, rules).await;
    let (device, stages) = on_device(&app, &network, &clauses, rules).await;
    assert_eq!(stages, ["rules"], "there is nothing to classify");
    assert_eq!(comparable(server.clone()), comparable(device));
    for clause in server["clauses"].as_array().expect("clauses") {
        assert!(clause["clause_type"].is_null());
        assert_eq!(clause["findings"].as_array().expect("findings").len(), 2);
    }
}

#[tokio::test]
async fn a_document_no_rule_applies_to_completes_without_a_rule_batch() {
    let clauses = [NOT_COVERED, UNCERTAIN];
    let (app, network) = app(&clauses);
    let (_, prepared) = upload(&app, "/v1/analyze/local/prepare", &clauses, None).await;
    let (_, routed) = post(
        &app,
        "/v1/analyze/local/route",
        &browser(&network, &prepared),
    )
    .await;
    assert_eq!(routed["stage"], "rules");
    assert!(routed["batch"].is_null());

    let (_, server) = upload(&app, "/v1/analyze", &clauses, None).await;
    let (status, device) = post(
        &app,
        "/v1/analyze/local/complete",
        &browser(&network, &routed),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(comparable(server), comparable(device));
}

#[tokio::test]
async fn a_batch_sent_to_the_wrong_stage_is_kept() {
    let clauses = [PAYMENT];
    let (app, network) = app(&clauses);
    let (_, prepared) = upload(&app, "/v1/analyze/local/prepare", &clauses, None).await;
    let answer = browser(&network, &prepared);

    let (status, body) = post(&app, "/v1/analyze/local/complete", &answer).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"], "wrong_stage", "{body}");
    let (status, _) = post(&app, "/v1/analyze/local/route", &answer).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = post(&app, "/v1/analyze/local/route", &answer).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "a stage is answered once");
}

#[tokio::test]
async fn a_clause_the_browser_would_truncate_goes_to_the_server() {
    let long = "Customer shall pay each invoice. ".repeat(LONG_CLAUSE_CHARS / 30);
    let clauses = [long.as_str()];
    let (app, _) = app(&clauses);
    let (status, body) = upload(&app, "/v1/analyze/local/prepare", &clauses, None).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"], "local_clause_too_long", "{body}");
}

#[test]
fn the_fixture_tokenizer_knows_every_word() {
    let playbook = playbook();
    let (tokenizer, words) = tokenizer(&playbook, &[PAYMENT]);
    let prompt = playbook.render_type_prompt(PAYMENT, "en").expect("prompt");
    let ids = tokenizer.encode(&prompt).expect("ids");
    assert!(ids.iter().all(|id| words[id] != "<unk>"));
}
