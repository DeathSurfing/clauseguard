use std::{
    io::{Cursor, Write},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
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

const BOUNDARY: &str = "clauseguard-test-boundary";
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

fn state(inference: Option<Arc<dyn Inference>>, max_upload_bytes: usize) -> AppState {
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
        config: Arc::new(config(max_upload_bytes)),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(clauseguard_runner::jobs::JobStore::new()),
        local: None,
        local_batches: Arc::new(clauseguard_runner::local::LocalBatchStore::new()),
        pdfium: None,
        model_error: None,
        started: Instant::now(),
    }
}

fn test_app(max_upload_bytes: usize) -> Router {
    build_app(state(
        Some(Arc::new(FakeInference::new())),
        max_upload_bytes,
    ))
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

fn delete(path: &str) -> Request<Body> {
    Request::delete(path)
        .body(Body::empty())
        .expect("request should build")
}

fn json_request(method: &str, path: &str, body: Value) -> Request<Body> {
    let builder = match method {
        "POST" => Request::post(path),
        "PATCH" => Request::patch(path),
        other => panic!("unsupported method {other}"),
    };
    builder
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request should build")
}

fn upload_request(filename: &str, bytes: &[u8], language: Option<&str>) -> Request<Body> {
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
    if let Some(language) = language {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());

    Request::post("/v1/documents")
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

async fn upload(app: &Router, bytes: &[u8]) -> String {
    let (status, body) = send(app, upload_request("contract.docx", bytes, None)).await;
    assert_eq!(status, StatusCode::CREATED, "upload failed: {body}");
    body["id"]
        .as_str()
        .expect("document id should be a string")
        .to_string()
}

async fn wait_for_job(app: &Router, job_id: &str) -> Value {
    for _ in 0..1000 {
        let (status, body) = send(app, get(&format!("/v1/jobs/{job_id}"))).await;
        assert_eq!(status, StatusCode::OK);
        if body["status"] == "succeeded" || body["status"] == "failed" {
            return body;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("job {job_id} did not finish");
}

/// Naming every rule makes several rules compete on one clause, which the
/// conflict and export tests need.
const EVERY_RULE: [&str; 8] = [
    "liability_cap",
    "indemnity",
    "termination",
    "payment",
    "data_protection",
    "ip_ownership",
    "dispute_resolution",
    "employment_noncompete",
];

async fn audit_and_read(app: &Router, bytes: &[u8]) -> (String, Vec<Value>) {
    let document_id = upload(app, bytes).await;
    let (status, started) = send(
        app,
        json_request(
            "POST",
            &format!("/v1/documents/{document_id}/audit"),
            json!({ "rules": EVERY_RULE }),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::ACCEPTED,
        "audit start failed: {started}"
    );
    let job_id = started["job_id"]
        .as_str()
        .expect("job_id should be a string")
        .to_string();
    let job = wait_for_job(app, &job_id).await;
    assert_eq!(job["status"], "succeeded", "audit failed: {job}");

    let (status, findings) = send(app, get(&format!("/v1/documents/{document_id}/findings"))).await;
    assert_eq!(status, StatusCode::OK, "findings failed: {findings}");
    (
        document_id,
        findings["clauses"]
            .as_array()
            .expect("clauses should be an array")
            .clone(),
    )
}

fn findings_with_decision(clause: &Value, decision: &str) -> Vec<Value> {
    clause["findings"]
        .as_array()
        .expect("findings should be an array")
        .iter()
        .filter(|finding| finding["decision"] == decision)
        .cloned()
        .collect()
}

fn clause_id(clause: &Value) -> String {
    clause["clause"]["id"]
        .as_str()
        .expect("clause id should be a string")
        .to_string()
}

fn finding_id(finding: &Value) -> String {
    finding["id"]
        .as_str()
        .expect("finding id should be a string")
        .to_string()
}

#[tokio::test]
async fn upload_returns_clause_and_block_counts_with_detected_language() {
    let app = test_app(UPLOAD_LIMIT);
    let (status, body) = send(
        &app,
        upload_request("contract.docx", &two_clause_docx(), None),
    )
    .await;

    assert_eq!(status, StatusCode::CREATED, "upload failed: {body}");
    assert_eq!(body["filename"], "contract.docx");
    assert_eq!(body["status"], "extracted");
    assert_eq!(body["language"], "en");
    assert_eq!(body["blocks"], 4);
    assert_eq!(body["clauses"], 2);
    assert_eq!(
        body["sha256"]
            .as_str()
            .expect("sha256 should be a string")
            .len(),
        64
    );
    assert!(body["id"].is_string(), "id should be a string");
}

#[tokio::test]
async fn upload_rejects_pdf_oversized_and_signed_documents() {
    let app = test_app(UPLOAD_LIMIT);

    let (status, body) = send(&app, upload_request("contract.pdf", b"%PDF-1.4 fake", None)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "unsupported_type");

    let xml = document_xml(&paragraph("1. LIABILITY"));
    let signed = build_zip(&[
        ("word/document.xml", xml.as_bytes()),
        ("_xmlsignatures/sig1.xml", b"<sig/>"),
    ]);
    let (status, body) = send(&app, upload_request("signed.docx", &signed, None)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "signed_document");

    let limited = test_app(512);
    let oversized = docx(&paragraph(&"x".repeat(4096)));
    let (status, _) = send(&limited, upload_request("big.docx", &oversized, None)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn findings_require_a_completed_audit() {
    let app = test_app(UPLOAD_LIMIT);
    let document_id = upload(&app, &two_clause_docx()).await;

    let (status, body) = send(&app, get(&format!("/v1/documents/{document_id}/findings"))).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"], "audit_required");
}

#[tokio::test]
async fn audit_reaches_succeeded_and_findings_group_by_clause() {
    let app = test_app(UPLOAD_LIMIT);
    let document_id = upload(&app, &two_clause_docx()).await;

    let (status, started) = send(
        &app,
        json_request(
            "POST",
            &format!("/v1/documents/{document_id}/audit"),
            json!({}),
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::ACCEPTED,
        "audit start failed: {started}"
    );
    assert_eq!(started["status"], "queued");
    assert_eq!(
        started["total"], 4,
        "one type and about one rule per clause"
    );

    let job_id = started["job_id"]
        .as_str()
        .expect("job_id should be a string")
        .to_string();
    let job = wait_for_job(&app, &job_id).await;
    assert_eq!(job["status"], "succeeded", "audit failed: {job}");
    assert_eq!(job["document_id"], document_id);
    assert_eq!(job["total"], 4);
    assert_eq!(job["done"], 4);
    assert!(job["error"].is_null());

    let (status, findings) =
        send(&app, get(&format!("/v1/documents/{document_id}/findings"))).await;
    assert_eq!(status, StatusCode::OK);
    let clauses = findings["clauses"]
        .as_array()
        .expect("clauses should be an array");
    assert_eq!(clauses.len(), 2);
    for (clause, (clause_type, rule)) in clauses
        .iter()
        .zip([("liability", "liability_cap"), ("payment", "payment")])
    {
        assert_eq!(clause["clause_type"]["id"], clause_type);
        assert_eq!(clause["clause_type"]["status"], "covered");
        let clause_findings = clause["findings"]
            .as_array()
            .expect("findings should be an array");
        assert_eq!(clause_findings.len(), 1);
        assert_eq!(clause_findings[0]["rule_id"], rule);
        for finding in clause_findings {
            assert_eq!(finding["status"], "pending");
            assert_eq!(finding["clause_id"], clause["clause"]["id"]);
        }
    }
}

#[tokio::test]
async fn second_audit_while_one_runs_returns_conflict() {
    let app = test_app(UPLOAD_LIMIT);
    let document_id = upload(&app, &many_clause_docx(60)).await;
    let path = format!("/v1/documents/{document_id}/audit");

    let (status, started) = send(&app, json_request("POST", &path, json!({}))).await;
    assert_eq!(
        status,
        StatusCode::ACCEPTED,
        "audit start failed: {started}"
    );

    let (status, body) = send(&app, json_request("POST", &path, json!({}))).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"], "audit_conflict");

    let job_id = started["job_id"]
        .as_str()
        .expect("job_id should be a string")
        .to_string();
    let job = wait_for_job(&app, &job_id).await;
    assert_eq!(job["status"], "succeeded", "audit failed: {job}");
}

#[tokio::test]
async fn accepting_two_redlines_on_one_clause_returns_conflict() {
    let app = test_app(UPLOAD_LIMIT);
    let (_, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    let redlines = findings_with_decision(&clauses[0], "redline");
    assert!(
        redlines.len() >= 2,
        "expected at least two redlines on the clause, found {}",
        redlines.len()
    );
    let first = finding_id(&redlines[0]);
    let second = finding_id(&redlines[1]);

    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{first}"),
            json!({ "status": "accepted" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "accept failed: {body}");
    assert_eq!(body["status"], "accepted");

    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{second}"),
            json!({ "status": "accepted" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"], "decision_conflict");

    let accepts = findings_with_decision(&clauses[0], "accept");
    assert!(
        !accepts.is_empty(),
        "expected an accept finding to check invalid_decision"
    );
    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{}", finding_id(&accepts[0])),
            json!({ "status": "accepted" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_decision");
}

#[tokio::test]
async fn resolve_accepts_one_redline_and_rejects_the_others() {
    let app = test_app(UPLOAD_LIMIT);
    let (document_id, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    let clause = &clauses[0];
    let redlines = findings_with_decision(clause, "redline");
    assert!(
        redlines.len() >= 2,
        "expected at least two redlines on the clause, found {}",
        redlines.len()
    );
    let accepted = finding_id(&redlines[0]);
    let other = finding_id(&redlines[1]);
    let clause_id = clause_id(clause);

    let (status, body) = send(
        &app,
        json_request(
            "POST",
            &format!("/v1/documents/{document_id}/clauses/{clause_id}/resolve"),
            json!({ "finding_id": accepted }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "resolve failed: {body}");
    assert_eq!(body["accepted"], accepted);
    let rejected = body["rejected"]
        .as_array()
        .expect("rejected should be an array");
    assert!(rejected
        .iter()
        .any(|id| id.as_str() == Some(other.as_str())));

    let (status, findings) =
        send(&app, get(&format!("/v1/documents/{document_id}/findings"))).await;
    assert_eq!(status, StatusCode::OK);
    let clause_findings = findings["clauses"][0]["findings"]
        .as_array()
        .expect("findings should be an array");
    for finding in clause_findings {
        if finding["id"] == accepted {
            assert_eq!(finding["status"], "accepted");
        } else if finding["id"] == other {
            assert_eq!(finding["status"], "rejected");
        }
    }
}

#[tokio::test]
async fn edit_and_reject_decisions_persist() {
    let app = test_app(UPLOAD_LIMIT);
    let (document_id, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    let redlines = findings_with_decision(&clauses[0], "redline");
    let escalations = findings_with_decision(&clauses[0], "escalate");
    assert!(!redlines.is_empty(), "expected a redline finding");
    assert!(!escalations.is_empty(), "expected an escalate finding");

    let redline = finding_id(&redlines[0]);
    let replacement = "Either party's liability is capped at the fees paid.";
    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{redline}"),
            json!({ "status": "edited", "edited_replacement": replacement }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "edit failed: {body}");
    assert_eq!(body["status"], "edited");
    assert_eq!(body["edited_replacement"], replacement);

    let escalation = finding_id(&escalations[0]);
    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{escalation}"),
            json!({ "status": "rejected" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "reject failed: {body}");
    assert_eq!(body["status"], "rejected");

    let (status, findings) =
        send(&app, get(&format!("/v1/documents/{document_id}/findings"))).await;
    assert_eq!(status, StatusCode::OK);
    let stored = findings["clauses"][0]["findings"]
        .as_array()
        .expect("findings should be an array");
    let edited = stored
        .iter()
        .find(|finding| finding["id"] == redline)
        .expect("edited finding should persist");
    assert_eq!(edited["status"], "edited");
    assert_eq!(edited["edited_replacement"], replacement);
    let rejected = stored
        .iter()
        .find(|finding| finding["id"] == escalation)
        .expect("rejected finding should persist");
    assert_eq!(rejected["status"], "rejected");
}

#[tokio::test]
async fn reopening_a_finding_returns_it_to_pending() {
    let app = test_app(UPLOAD_LIMIT);
    let (_, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    let redline = findings_with_decision(&clauses[0], "redline")
        .into_iter()
        .next()
        .expect("expected a redline finding");
    let id = finding_id(&redline);

    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{id}"),
            json!({ "status": "accepted" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "accept failed: {body}");
    assert_eq!(body["status"], "accepted");

    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{id}"),
            json!({ "status": "pending" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "reopen failed: {body}");
    assert_eq!(body["status"], "pending");
    assert!(body["edited_replacement"].is_null());
}

#[tokio::test]
async fn unknown_documents_jobs_and_findings_return_not_found() {
    let app = test_app(UPLOAD_LIMIT);
    let missing = Uuid::new_v4().to_string();

    let (status, body) = send(&app, get(&format!("/v1/documents/{missing}"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "not_found");

    let (status, body) = send(&app, get(&format!("/v1/jobs/{missing}"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "not_found");

    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{missing}"),
            json!({ "status": "rejected" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "not_found");

    let (status, body) = send(
        &app,
        json_request("POST", &format!("/v1/documents/{missing}/audit"), json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "not_found");
}

#[tokio::test]
async fn delete_removes_the_document() {
    let app = test_app(UPLOAD_LIMIT);
    let document_id = upload(&app, &two_clause_docx()).await;

    let (status, _) = send(&app, delete(&format!("/v1/documents/{document_id}"))).await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    let (status, _) = send(&app, get(&format!("/v1/documents/{document_id}"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn summary_exposes_size_and_latest_job() {
    let app = test_app(UPLOAD_LIMIT);
    let document_id = upload(&app, &one_clause_docx()).await;

    let (status, summary) = send(&app, get(&format!("/v1/documents/{document_id}"))).await;
    assert_eq!(status, StatusCode::OK);
    assert!(summary["size_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(summary["latest_job_id"].is_null());
    assert!(summary["latest_job_status"].is_null());

    let (status, started) = send(
        &app,
        json_request(
            "POST",
            &format!("/v1/documents/{document_id}/audit"),
            json!({}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let job_id = started["job_id"]
        .as_str()
        .expect("job_id should be a string")
        .to_string();

    let (status, summary) = send(&app, get(&format!("/v1/documents/{document_id}"))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(summary["latest_job_id"], job_id);
    let latest = summary["latest_job_status"].as_str().unwrap_or_default();
    assert!(
        matches!(latest, "queued" | "running" | "succeeded"),
        "unexpected latest job status {latest}"
    );

    let job = wait_for_job(&app, &job_id).await;
    assert_eq!(job["status"], "succeeded", "audit failed: {job}");

    let (status, summary) = send(&app, get(&format!("/v1/documents/{document_id}"))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(summary["latest_job_status"], "succeeded");
}

#[tokio::test]
async fn export_rejects_unresolved_conflicts() {
    let app = test_app(UPLOAD_LIMIT);
    let (document_id, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    let redlines = findings_with_decision(&clauses[0], "redline");
    assert!(
        redlines.len() >= 2,
        "expected competing redlines, found {}",
        redlines.len()
    );

    let (status, _headers, bytes) = send_raw(
        &app,
        get(&format!("/v1/documents/{document_id}/export.docx")),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let body: Value = serde_json::from_slice(&bytes).expect("error body should be JSON");
    assert_eq!(body["error"], "unresolved_conflicts");
}

#[tokio::test]
async fn export_rejects_when_no_redline_is_accepted() {
    let app = test_app(UPLOAD_LIMIT);
    let (document_id, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    for finding in findings_with_decision(&clauses[0], "redline") {
        let (status, body) = send(
            &app,
            json_request(
                "PATCH",
                &format!("/v1/findings/{}", finding_id(&finding)),
                json!({ "status": "rejected" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "reject failed: {body}");
    }

    let (status, _headers, bytes) = send_raw(
        &app,
        get(&format!("/v1/documents/{document_id}/export.docx")),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let body: Value = serde_json::from_slice(&bytes).expect("error body should be JSON");
    assert_eq!(body["error"], "no_accepted_redlines");
}

#[tokio::test]
async fn export_returns_a_tracked_change_docx() {
    let app = test_app(UPLOAD_LIMIT);
    let (document_id, clauses) = audit_and_read(&app, &one_clause_docx()).await;
    let redlines = findings_with_decision(&clauses[0], "redline");
    let finding = redlines.first().expect("expected a redline finding");
    let replacement = finding["replacement"]
        .as_str()
        .expect("a redline carries a replacement")
        .to_string();

    let (status, body) = send(
        &app,
        json_request(
            "PATCH",
            &format!("/v1/findings/{}", finding_id(finding)),
            json!({ "status": "accepted" }),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "accept failed: {body}");

    let (status, headers, bytes) = send_raw(
        &app,
        get(&format!("/v1/documents/{document_id}/export.docx")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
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

    let exported =
        read_docx(&bytes, &DocxLimits::default()).expect("exported document should be readable");
    let text = exported
        .blocks
        .iter()
        .map(|block| block.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains(replacement.trim()),
        "accepted view should show the replacement, got: {text}"
    );
}
