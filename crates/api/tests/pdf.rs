//! PDF analyze and annotated-export coverage for the stateless API.
//!
//! The tests read `PDFIUM_LIBRARY_PATH` and print a `skip:` line when it is
//! unset, matching the docs-crate test gate.

use std::{path::PathBuf, sync::Arc, time::Instant};

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    Router,
};
use clauseguard_docs::{PdfPageAnnotationType, Pdfium};
use clauseguard_runner::{
    build_app,
    config::{Config, InferenceBackend},
    documents::DocumentStore,
    inference::{FakeInference, Inference},
    playbook::Playbook,
    state::AppState,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const BOUNDARY: &str = "clauseguard-pdf-boundary";
const FIXTURE: &[u8] = include_bytes!("../../docs/tests/fixtures/contract.pdf");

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

fn pdfium() -> Option<Pdfium> {
    let Ok(path) = std::env::var("PDFIUM_LIBRARY_PATH") else {
        println!("skip: PDFIUM_LIBRARY_PATH is not set");
        return None;
    };
    let bindings = Pdfium::bind_to_library(path).expect("PDFIUM_LIBRARY_PATH should bind");
    Some(Pdfium::new(bindings))
}

fn test_app(pdfium: Arc<Pdfium>) -> Router {
    let playbook = Playbook::load(&playbook_path()).expect("project playbook should be valid");
    let questions = playbook.build_questions().expect("questions should build");
    let type_questions = playbook
        .build_type_questions()
        .expect("type question should build");
    let state = AppState {
        inference: Some(Arc::new(FakeInference::new()) as Arc<dyn Inference>),
        playbook: Arc::new(playbook),
        questions: Arc::new(questions),
        type_questions: Arc::new(type_questions),
        config: Arc::new(config()),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(clauseguard_runner::jobs::JobStore::new()),
        local: None,
        local_batches: Arc::new(clauseguard_runner::local::LocalBatchStore::new()),
        pdfium: Some(pdfium),
        model_error: None,
        started: Instant::now(),
    };
    build_app(state)
}

fn multipart_request(filename: &str, bytes: &[u8], fields: &[(&str, &str)]) -> Request<Body> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
             Content-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(b"\r\n");
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());

    Request::post("/v1/analyze")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(body))
        .expect("request should build")
}

fn post(path: &str, filename: &str, bytes: &[u8], fields: &[(&str, &str)]) -> Request<Body> {
    let mut request = multipart_request(filename, bytes, fields);
    *request.uri_mut() = path.parse().expect("path should parse");
    request
}

async fn send(app: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app
        .clone()
        .oneshot(request)
        .await
        .expect("the router should answer");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("response body should collect")
        .to_bytes();
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()))
    };
    (status, body)
}

async fn send_raw(
    app: &Router,
    request: Request<Body>,
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let response = app
        .clone()
        .oneshot(request)
        .await
        .expect("the router should answer");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("response body should collect")
        .to_bytes()
        .to_vec();
    (status, headers, bytes)
}

#[tokio::test]
async fn analyze_pdf_returns_kind_and_clause_page_rects() {
    let Some(pdfium) = pdfium() else {
        return;
    };
    let app = test_app(Arc::new(pdfium));

    let (status, body) = send(&app, multipart_request("contract.pdf", FIXTURE, &[])).await;
    assert_eq!(status, StatusCode::OK, "analyze failed: {body}");
    assert_eq!(body["document"]["kind"], "pdf");
    assert_eq!(body["document"]["blocks"], 4);
    assert_eq!(body["document"]["clauses"], 2);
    assert_eq!(
        body["document"]["sha256"]
            .as_str()
            .expect("sha256 should be a string")
            .len(),
        64
    );

    let clauses = body["clauses"].as_array().expect("clauses array");
    assert_eq!(clauses.len(), 2);
    let rects = clauses[0]["clause"]["pdf"]["rects"]
        .as_array()
        .expect("PDF clauses carry rects");
    assert_eq!(rects.len(), 2);
    assert_eq!(rects[0]["page"], 0);
    assert_eq!(rects[1]["page"], 0);
    let top = rects[0]["top"].as_f64().expect("top should be a number");
    let bottom = rects[0]["bottom"].as_f64().expect("bottom is a number");
    assert!(top > bottom, "rect has positive height");
    assert!(
        rects[0]["left"].as_f64().expect("left") < rects[0]["right"].as_f64().expect("right"),
        "rect has positive width"
    );
    assert!(
        rects[0]["top"].as_f64().expect("top") > rects[1]["top"].as_f64().expect("top"),
        "heading sits above its body"
    );
    for clause in clauses {
        assert!(
            clause["clause"]["pdf"]["rects"]
                .as_array()
                .is_some_and(|rects| !rects.is_empty()),
            "every PDF clause carries at least one rect"
        );
    }
}

#[tokio::test]
async fn export_pdf_writes_a_highlight_annotation() {
    let Some(pdfium) = pdfium() else {
        return;
    };
    let pdfium = Arc::new(pdfium);
    let app = test_app(pdfium.clone());

    let (status, analyzed) = send(&app, multipart_request("contract.pdf", FIXTURE, &[])).await;
    assert_eq!(status, StatusCode::OK, "analyze failed: {analyzed}");
    let rect = analyzed["clauses"][0]["clause"]["pdf"]["rects"][0].clone();
    let annotations = json!([{
        "page": 0,
        "rects": [rect],
        "title": "Liability cap",
        "replacement": "Liability is capped at the fees paid.",
        "rule_id": "liability_cap",
    }])
    .to_string();

    let (status, headers, bytes) = send_raw(
        &app,
        post(
            "/v1/export.pdf",
            "contract.pdf",
            FIXTURE,
            &[("annotations", &annotations)],
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "export failed: {}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/pdf")
    );
    assert!(headers
        .get(header::CONTENT_DISPOSITION)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("contract-annotated.pdf")));

    let document = pdfium
        .load_pdf_from_byte_vec(bytes, None)
        .expect("exported PDF should reopen");
    let page = document.pages().get(0).expect("page 0");
    let annotations = page.annotations();
    assert_eq!(annotations.len(), 1);
    assert_eq!(
        annotations.first().expect("annotation").annotation_type(),
        PdfPageAnnotationType::Highlight
    );
    assert!(
        page.text().expect("text").all().contains("LIABILITY"),
        "the original page content survives the export"
    );
}
