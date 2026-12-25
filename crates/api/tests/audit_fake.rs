use std::{path::PathBuf, sync::Arc, time::Instant};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use clauseguard_runner::{
    build_app,
    config::{Config, InferenceBackend},
    documents::DocumentStore,
    inference::{FakeInference, Inference},
    playbook::Playbook,
    state::AppState,
};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

fn playbook_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml")
}

fn config() -> Config {
    Config {
        bind_addr: "127.0.0.1:0".parse().expect("valid socket address"),
        inference_backend: InferenceBackend::Fake,
        model_dir: PathBuf::from("/nonexistent/model"),
        model_label: "fake-inference".to_string(),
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
    }
}

fn state(inference: Option<Arc<dyn Inference>>) -> AppState {
    let playbook = Playbook::load(&playbook_path()).expect("project playbook should be valid");
    let questions = playbook.build_questions().expect("questions should build");
    let type_questions = playbook
        .build_type_questions()
        .expect("type question should build");
    AppState {
        inference,
        playbook: Arc::new(playbook),
        questions: Arc::new(questions),
        type_questions: Arc::new(type_questions),
        config: Arc::new(config()),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(clauseguard_runner::jobs::JobStore::new()),
        local: None,
        local_batches: Arc::new(clauseguard_runner::local::LocalBatchStore::new()),
        pdfium: None,
        model_error: None,
        started: Instant::now(),
    }
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("response body should collect")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("response body should be JSON")
}

#[tokio::test]
async fn audit_returns_a_finding_without_a_model_checkpoint() {
    let app = build_app(state(Some(Arc::new(FakeInference::new()))));
    let request = Request::post("/v1/audit")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "clauses": ["The liability is unlimited."],
                "rules": ["liability_cap"],
            })
            .to_string(),
        ))
        .expect("request should build");

    let response = app
        .oneshot(request)
        .await
        .expect("the router should answer");
    assert_eq!(response.status(), StatusCode::OK);

    let body = json_body(response).await;
    assert_eq!(body["model"], "fake-inference");
    assert_eq!(body["clauses"][0]["text"], "The liability is unlimited.");
    assert_eq!(body["summary"]["clauses"], 1);
    assert_eq!(body["summary"]["findings"], 1);

    let findings = body["clauses"][0]["findings"]
        .as_array()
        .expect("findings should be an array");
    assert_eq!(findings.len(), 1, "expected exactly one finding: {body}");
    assert_eq!(findings[0]["rule_id"], "liability_cap");
    assert_eq!(findings[0]["severity"], "high");
    assert!(
        body["disclaimer"].is_string(),
        "the response contract still carries the disclaimer"
    );
}

#[tokio::test]
async fn ready_reports_the_inference_backend() {
    let app = build_app(state(Some(Arc::new(FakeInference::new()))));
    let response = app
        .clone()
        .oneshot(
            Request::get("/ready")
                .body(Body::empty())
                .expect("request should build"),
        )
        .await
        .expect("the router should answer");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_body(response).await["model_loaded"], true);

    let app = build_app(state(None));
    let response = app
        .oneshot(
            Request::get("/ready")
                .body(Body::empty())
                .expect("request should build"),
        )
        .await
        .expect("the router should answer");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(json_body(response).await["model_loaded"], false);
}
