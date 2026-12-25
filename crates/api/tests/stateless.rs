use std::{
    io::{Cursor, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use axum::{
    body::Body,
    http::{header, HeaderMap, Request, StatusCode},
    Router,
};
use clauseguard_docs::{read_docx, DocxLimits};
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
use uuid::Uuid;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

const BOUNDARY: &str = "clauseguard-stateless-boundary";
const UPLOAD_LIMIT: usize = 25 * 1024 * 1024;

fn playbook_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml")
}

fn config(max_upload_bytes: usize) -> Config {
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
        max_upload_bytes,
        pdfium_library_path: None,
    }
}

fn test_app_with_limit(max_upload_bytes: usize) -> Router {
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
        config: Arc::new(config(max_upload_bytes)),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(clauseguard_runner::jobs::JobStore::new()),
        local: None,
        local_batches: Arc::new(clauseguard_runner::local::LocalBatchStore::new()),
        pdfium: None,
        model_error: None,
        started: Instant::now(),
    };
    build_app(state)
}

fn test_app() -> Router {
    test_app_with_limit(UPLOAD_LIMIT)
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

async fn send_raw(app: &Router, request: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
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

fn get(path: &str) -> Request<Body> {
    Request::get(path)
        .body(Body::empty())
        .expect("request should build")
}

fn multipart_request(
    path: &str,
    filename: &str,
    bytes: &[u8],
    fields: &[(&str, &str)],
) -> Request<Body> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
             Content-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document\r\n\r\n"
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

    Request::post(path)
        .header(
            "content-type",
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(body))
        .expect("request should build")
}

fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, data) in entries {
        writer.start_file(*name, options).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn document_xml(body: &str) -> String {
    format!(
        concat!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>"#,
            r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">"#,
            r#"<w:body>{}</w:body></w:document>"#
        ),
        body
    )
}

fn docx(body: &str) -> Vec<u8> {
    let xml = document_xml(body);
    build_zip(&[("word/document.xml", xml.as_bytes())])
}

fn paragraph(text: &str) -> String {
    format!(r#"<w:p><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>"#)
}

fn two_clause_docx() -> Vec<u8> {
    docx(&format!(
        "{}{}{}{}",
        paragraph("1. LIABILITY"),
        paragraph("The aggregate liability is unlimited."),
        paragraph("2. PAYMENT"),
        paragraph("Payment is due in 45 days."),
    ))
}

fn one_clause_docx() -> Vec<u8> {
    docx(&format!(
        "{}{}",
        paragraph("1. LIABILITY"),
        paragraph("The aggregate liability is unlimited."),
    ))
}

fn many_clause_docx(count: usize) -> Vec<u8> {
    let mut body = String::new();
    for index in 0..count {
        body.push_str(&paragraph(&format!("{}. CLAUSE {index}", index + 1)));
        body.push_str(&paragraph(&format!(
            "Clause {index} text that the audit will read in full."
        )));
    }
    docx(&body)
}

fn accepted_text(bytes: &[u8]) -> String {
    let document = read_docx(bytes, &DocxLimits::default()).expect("DOCX should be readable");
    document
        .blocks
        .iter()
        .map(|block| block.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
async fn analyze_returns_clauses_and_findings_without_storing_the_document() {
    let app = test_app();
    let (status, body) = send(
        &app,
        multipart_request("/v1/analyze", "contract.docx", &two_clause_docx(), &[]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "analyze failed: {body}");

    assert_eq!(body["document"]["kind"], "docx");
    assert_eq!(body["document"]["language"], "en");
    assert_eq!(body["document"]["blocks"], 4);
    assert_eq!(body["document"]["clauses"], 2);
    assert_eq!(body["document"]["model"], "fake-inference");
    assert_eq!(body["document"]["playbook_version"], 2);
    assert_eq!(
        body["document"]["sha256"]
            .as_str()
            .expect("sha256 should be a string")
            .len(),
        64
    );

    let clauses = body["clauses"]
        .as_array()
        .expect("clauses should be an array");
    assert_eq!(clauses.len(), 2);
    for (clause, rule) in clauses.iter().zip(["liability_cap", "payment"]) {
        let clause_id = clause["clause"]["id"]
            .as_str()
            .expect("clause id should be a string");
        Uuid::parse_str(clause_id).expect("clause id should be a UUID");
        assert!(
            clause["clause"]["pdf"].is_null(),
            "DOCX clauses carry no PDF anchors"
        );
        let findings = clause["findings"]
            .as_array()
            .expect("findings should be an array");
        assert_eq!(findings.len(), 1, "only the rule for the clause type runs");
        assert_eq!(findings[0]["rule_id"], rule);
        for finding in findings {
            assert_eq!(finding["clause_id"], clause_id);
            assert_eq!(finding["status"], "pending");
            Uuid::parse_str(
                finding["id"]
                    .as_str()
                    .expect("finding id should be a string"),
            )
            .expect("finding id should be a UUID");
        }
    }

    // Every call mints new ids instead of reusing a stored document.
    let (status, again) = send(
        &app,
        multipart_request("/v1/analyze", "contract.docx", &two_clause_docx(), &[]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "second analyze failed: {again}");
    assert_ne!(
        body["clauses"][0]["clause"]["id"], again["clauses"][0]["clause"]["id"],
        "each analyze call should allocate fresh clause ids"
    );

    let (status, list) = send(&app, get("/v1/documents")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        list["documents"]
            .as_array()
            .expect("documents should be an array")
            .len(),
        0,
        "analyze must not write to the document store"
    );
}

#[tokio::test]
async fn analyze_job_returns_a_result_without_holding_the_request_open() {
    let app = test_app();
    let (status, started) = send(
        &app,
        multipart_request("/v1/analyze/jobs", "contract.docx", &two_clause_docx(), &[]),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::ACCEPTED,
        "job start should be accepted: {started}"
    );
    let job_id = started["job_id"]
        .as_str()
        .expect("job_id should be a string");
    Uuid::parse_str(job_id).expect("job_id should be a UUID");

    for _ in 0..200 {
        let request = Request::builder()
            .uri(format!("/v1/analyze/jobs/{job_id}"))
            .body(Body::empty())
            .expect("request should build");
        let (status, job) = send(&app, request).await;
        assert_eq!(status, StatusCode::OK, "job poll failed: {job}");
        match job["status"].as_str().expect("status should be a string") {
            "succeeded" => {
                assert_eq!(job["progress"]["done"], job["progress"]["total"]);
                assert_eq!(
                    job["result"]["clauses"]
                        .as_array()
                        .expect("result clauses should be an array")
                        .len(),
                    2
                );
                assert_eq!(job["result"]["document"]["clauses"], 2);
                assert_eq!(job["result"]["document"]["model"], "fake-inference");
                return;
            }
            "failed" => panic!("analysis job failed: {job}"),
            _ => tokio::time::sleep(std::time::Duration::from_millis(10)).await,
        }
    }
    panic!("analysis job did not finish");
}

#[tokio::test]
async fn two_analyze_jobs_start_without_a_global_slot() {
    let app = test_app();
    let mut job_ids = Vec::new();
    for _ in 0..2 {
        let (status, started) = send(
            &app,
            multipart_request("/v1/analyze/jobs", "contract.docx", &two_clause_docx(), &[]),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::ACCEPTED,
            "a second analysis must not be rejected: {started}"
        );
        job_ids.push(
            started["job_id"]
                .as_str()
                .expect("job_id should be a string")
                .to_string(),
        );
    }

    for job_id in job_ids {
        let mut finished = false;
        for _ in 0..200 {
            let request = Request::builder()
                .uri(format!("/v1/analyze/jobs/{job_id}"))
                .body(Body::empty())
                .expect("request should build");
            let (status, job) = send(&app, request).await;
            assert_eq!(status, StatusCode::OK);
            match job["status"].as_str().expect("status should be a string") {
                "succeeded" => {
                    finished = true;
                    break;
                }
                "failed" => panic!("analysis job failed: {job}"),
                _ => tokio::time::sleep(std::time::Duration::from_millis(10)).await,
            }
        }
        assert!(finished, "job {job_id} did not finish");
    }
}

#[tokio::test]
async fn analyze_job_cancels_and_reports_unknown_ids() {
    let app = test_app();
    let (status, started) = send(
        &app,
        multipart_request("/v1/analyze/jobs", "contract.docx", &two_clause_docx(), &[]),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let job_id = started["job_id"]
        .as_str()
        .expect("job_id should be a string");

    // The fake backend finishes instantly, so cancellation may race completion.
    // Either way the job must remain readable and must not fail.
    let request = Request::builder()
        .method("DELETE")
        .uri(format!("/v1/analyze/jobs/{job_id}"))
        .body(Body::empty())
        .expect("request should build");
    let (status, _) = send(&app, request).await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    let request = Request::builder()
        .uri(format!("/v1/analyze/jobs/{job_id}"))
        .body(Body::empty())
        .expect("request should build");
    let (status, job) = send(&app, request).await;
    assert_eq!(status, StatusCode::OK);
    let state = job["status"].as_str().expect("status should be a string");
    assert!(
        state == "cancelled" || state == "succeeded",
        "unexpected job state after cancel: {state}"
    );

    let missing = Uuid::new_v4();
    let request = Request::builder()
        .uri(format!("/v1/analyze/jobs/{missing}"))
        .body(Body::empty())
        .expect("request should build");
    let (status, body) = send(&app, request).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "unknown job: {body}");
}

#[tokio::test]
async fn analyze_reports_pdf_unavailable_then_rejects_signed_and_oversized_documents() {
    let app = test_app();

    // PDF support needs the native library; test_app wires none.
    let (status, body) = send(
        &app,
        multipart_request("/v1/analyze", "contract.pdf", b"%PDF-1.4 fake", &[]),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "pdf_unavailable");

    let xml = document_xml(&paragraph("1. LIABILITY"));
    let signed = build_zip(&[
        ("word/document.xml", xml.as_bytes()),
        ("_xmlsignatures/sig1.xml", b"<sig/>"),
    ]);
    let (status, body) = send(
        &app,
        multipart_request("/v1/analyze", "signed.docx", &signed, &[]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "signed_document");

    let encrypted = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
    let (status, body) = send(
        &app,
        multipart_request("/v1/analyze", "encrypted.docx", &encrypted, &[]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "encrypted_document");

    let limited = test_app_with_limit(512);
    let oversized = docx(&paragraph(&"x".repeat(4096)));
    let (status, _) = send(
        &limited,
        multipart_request("/v1/analyze", "big.docx", &oversized, &[]),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn analyze_rejects_too_many_and_oversized_clauses() {
    let app = test_app();

    let (status, body) = send(
        &app,
        multipart_request("/v1/analyze", "many.docx", &many_clause_docx(201), &[]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "too_many_clauses");

    let (status, body) = send(
        &app,
        multipart_request(
            "/v1/analyze",
            "long.docx",
            &docx(&paragraph(&"a".repeat(12_001))),
            &[],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "clause_too_long");
}

#[tokio::test]
async fn analyze_honors_rule_subset_and_language_override() {
    let app = test_app();
    let bytes = one_clause_docx();
    let (status, body) = send(
        &app,
        multipart_request(
            "/v1/analyze",
            "contract.docx",
            &bytes,
            &[("rules", r#"["liability_cap"]"#), ("language", "hi")],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "analyze failed: {body}");
    assert_eq!(body["document"]["language"], "hi");
    for clause in body["clauses"]
        .as_array()
        .expect("clauses should be an array")
    {
        let findings = clause["findings"]
            .as_array()
            .expect("findings should be an array");
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0]["rule_id"], "liability_cap");
    }

    let (status, body) = send(
        &app,
        multipart_request(
            "/v1/analyze",
            "contract.docx",
            &two_clause_docx(),
            &[("rules", r#"["no_such_rule"]"#)],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "bad_request");
}

#[tokio::test]
async fn export_applies_analyze_anchors_as_tracked_changes() {
    let app = test_app();
    let original = one_clause_docx();
    let (status, analyzed) = send(
        &app,
        multipart_request(
            "/v1/analyze",
            "contract.docx",
            &original,
            &[("rules", r#"["liability_cap"]"#)],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "analyze failed: {analyzed}");

    let clause = &analyzed["clauses"][0]["clause"];
    let replacement = "Either party's liability is capped at the fees paid.";
    let redlines = json!([{
        "ordinal": clause["ordinal"],
        "heading_anchors": clause["heading_anchors"],
        "body_anchors": clause["body_anchors"],
        "replacement": replacement,
    }])
    .to_string();

    let (status, headers, bytes) = send_raw(
        &app,
        multipart_request(
            "/v1/export.docx",
            "contract.docx",
            &original,
            &[("redlines", &redlines)],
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
        Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    );
    assert!(headers
        .get(header::CONTENT_DISPOSITION)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("contract-redlined.docx")));

    let exported = read_docx(&bytes, &DocxLimits::default()).expect("exported DOCX should parse");
    assert!(exported.has_tracked_changes);
    let text = accepted_text(&bytes);
    assert!(
        text.contains(replacement),
        "accepted view should show the replacement, got: {text}"
    );
}

#[tokio::test]
async fn export_pdf_requires_pdfium_and_valid_annotations() {
    let app = test_app();
    let original = b"%PDF-1.4 fake";

    let annotations = json!([{
        "page": 0,
        "rects": [{"left": 72.0, "bottom": 700.0, "right": 140.0, "top": 708.6}],
        "title": "Liability cap",
        "replacement": "Liability is capped at the fees paid.",
        "rule_id": "liability_cap",
    }])
    .to_string();
    let (status, body) = send(
        &app,
        multipart_request(
            "/v1/export.pdf",
            "contract.pdf",
            original,
            &[("annotations", &annotations)],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "pdf_unavailable");

    for annotations in ["[]", "not json", r#"[{"page":0,"rects":[]}]"#] {
        let (status, body) = send(
            &app,
            multipart_request(
                "/v1/export.pdf",
                "contract.pdf",
                original,
                &[("annotations", annotations)],
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "annotations: {annotations}"
        );
        let expected = if annotations == "[]" {
            "no_annotations"
        } else {
            "invalid_annotations"
        };
        assert_eq!(body["error"], expected, "annotations: {annotations}");
    }

    let (status, body) = send(
        &app,
        multipart_request("/v1/export.pdf", "contract.pdf", original, &[]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_annotations");
}

#[tokio::test]
async fn export_rejects_empty_malformed_and_unmatched_redlines() {
    let app = test_app();
    let original = one_clause_docx();

    for redlines in ["[]", "not json", r#"[{"ordinal":0}]"#] {
        let (status, body) = send(
            &app,
            multipart_request(
                "/v1/export.docx",
                "contract.docx",
                &original,
                &[("redlines", redlines)],
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "redlines: {redlines}");
        let expected = if redlines == "[]" {
            "no_redlines"
        } else {
            "invalid_redlines"
        };
        assert_eq!(body["error"], expected, "redlines: {redlines}");
    }

    let (status, body) = send(
        &app,
        multipart_request("/v1/export.docx", "contract.docx", &original, &[]),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_redlines");

    let redlines = json!([{
        "ordinal": 0,
        "heading_anchors": ["p[0]"],
        "body_anchors": ["p[99]"],
        "replacement": "Either party's liability is capped at the fees paid.",
    }])
    .to_string();
    let (status, body) = send(
        &app,
        multipart_request(
            "/v1/export.docx",
            "contract.docx",
            &original,
            &[("redlines", &redlines)],
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"], "export_conflict");
}
