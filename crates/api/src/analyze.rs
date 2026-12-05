//! Stateless analyze and export.
//!
//! The browser owns the document and the decisions, so both handlers take the
//! DOCX bytes on every call and keep nothing. They reuse the same extraction,
//! segmentation, audit, and export pipeline as the server-mode document routes.

use std::sync::{atomic::Ordering, Arc};

use axum::{
    extract::{Multipart, Path, State},
    http::StatusCode,
    response::Response,
    Json,
};
use chrono::Utc;
use clauseguard_docs::{
    apply_pdf_annotations, apply_redlines, DocxError, PdfAnnotation, PdfAnnotationMeta, PdfError,
    Pdfium, Redline, RevisionMeta,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    api::ApiError,
    audit::{self, AuditProgress, AuditRequest},
    documents::routes::{
        docx_attachment, export_filename, findings_from_response, group_findings, pdf_attachment,
        pdf_export_filename, ClauseFindings,
    },
    extract::{self, extract_document, validate_docx, DocumentKind, UploadedFile},
    jobs::{JobProgress, JobView},
    state::AppState,
};

#[derive(Debug, Serialize)]
pub struct AnalyzeResponse {
    pub document: AnalyzeDocument,
    pub clauses: Vec<ClauseFindings>,
}

#[derive(Debug, Serialize)]
pub struct AnalyzeDocument {
    pub kind: DocumentKind,
    pub sha256: String,
    pub language: String,
    pub blocks: usize,
    pub clauses: usize,
    pub model: String,
    pub playbook_version: u32,
}

/// One redline exactly as the browser sends it back: anchors from the analyze
/// response plus the text the user chose.
#[derive(Debug, Deserialize)]
struct RedlineInput {
    ordinal: usize,
    heading_anchors: Vec<String>,
    body_anchors: Vec<String>,
    replacement: String,
}

/// `POST /v1/analyze`: the synchronous form, kept for tools and tests. The web
/// client starts a job instead so no proxy has to hold the model call open.
pub async fn analyze(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Json<AnalyzeResponse>, ApiError> {
    let (file, language, rules) = read_analyze_request(multipart).await?;
    let task_state = state.clone();
    let pdfium = state.pdfium.clone();
    let response = tokio::task::spawn_blocking(move || {
        analyze_blocking(
            &task_state,
            &file,
            language.as_deref(),
            rules,
            pdfium,
            &mut |_| true,
        )
    })
    .await
    .map_err(|error| ApiError::internal(format!("analyze task failed: {error}")))??;

    Ok(Json(response))
}

/// `POST /v1/analyze/jobs`: begin an analysis and return at once. The browser
/// polls the job with short requests, so a 30s proxy timeout and a 100s CDN
/// timeout cannot abort the model.
pub async fn analyze_start(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<(StatusCode, Json<AnalyzeJob>), ApiError> {
    let (file, language, rules) = read_analyze_request(multipart).await?;
    if state.inference.is_none() {
        return Err(ApiError::service_unavailable(
            "The Laya model is not loaded. Set MODEL_DIR to an exported ONNX checkpoint and restart.",
        ));
    }

    // The ONNX engine runs one analysis at a time. Rejecting a second job is
    // clearer than queueing work that makes both callers wait.
    let permit = state
        .analysis_slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            ApiError::coded(
                StatusCode::TOO_MANY_REQUESTS,
                "analysis_busy",
                "Another analysis is already running. Try again when it finishes.",
            )
        })?;

    let (job_id, cancel) = state.jobs.create();
    let task_state = state.clone();
    let jobs = state.jobs.clone();
    let pdfium = state.pdfium.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut observer = |progress: AuditProgress| {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            jobs.set_progress(job_id, JobProgress::from_audit(progress));
            true
        };
        match analyze_blocking(
            &task_state,
            &file,
            language.as_deref(),
            rules,
            pdfium,
            &mut observer,
        ) {
            Ok(response) => match serde_json::to_value(response) {
                Ok(value) => jobs.succeed(job_id, value),
                Err(error) => jobs.fail(job_id, format!("could not store analysis: {error}")),
            },
            Err(error) if error.is_cancelled() => {}
            Err(error) => jobs.fail(job_id, error.to_string()),
        }
    });

    Ok((StatusCode::ACCEPTED, Json(AnalyzeJob { job_id })))
}

pub async fn analyze_job(
    State(state): State<AppState>,
    Path(job_id): Path<Uuid>,
) -> Result<Json<JobView>, ApiError> {
    state
        .jobs
        .view(job_id)
        .map(Json)
        .ok_or_else(|| ApiError::not_found(format!("analysis job {job_id} not found or expired")))
}

pub async fn analyze_cancel(
    State(state): State<AppState>,
    Path(job_id): Path<Uuid>,
) -> Result<StatusCode, ApiError> {
    state
        .jobs
        .cancel(job_id)
        .map(|()| StatusCode::NO_CONTENT)
        .ok_or_else(|| ApiError::not_found(format!("analysis job {job_id} not found or expired")))
}

async fn read_analyze_request(
    multipart: Multipart,
) -> Result<(UploadedFile, Option<String>, Option<Vec<String>>), ApiError> {
    let (file, fields) = extract::read_multipart(multipart).await?.into_parts()?;
    let language = fields.get("language").cloned();
    let rules = parse_rules(fields.get("rules").map(String::as_str))?;
    Ok((file, language, rules))
}

#[derive(Debug, Serialize)]
pub struct AnalyzeJob {
    pub job_id: Uuid,
}

pub(crate) fn analyze_blocking(
    state: &AppState,
    file: &UploadedFile,
    language: Option<&str>,
    rules: Option<Vec<String>>,
    pdfium: Option<Arc<Pdfium>>,
    observer: &mut dyn FnMut(AuditProgress) -> bool,
) -> Result<AnalyzeResponse, ApiError> {
    let extracted = extract_document(
        state.config.as_ref(),
        state.playbook.as_ref(),
        &file.filename,
        &file.bytes,
        language,
        pdfium.as_deref(),
    )?;

    let request = AuditRequest {
        text: None,
        clauses: Some(
            extracted
                .clauses
                .iter()
                .map(|clause| clause.text.clone())
                .collect(),
        ),
        // Extraction already resolved the language, so the audit must not
        // re-detect it and lose an explicit override.
        language: Some(extracted.language.clone()),
        rules,
    };
    let response = audit::run_with_observer(state, request, observer)?;

    let clause_ids: Vec<Uuid> = extracted.clauses.iter().map(|clause| clause.id).collect();
    let document = AnalyzeDocument {
        kind: extracted.kind,
        sha256: extracted.sha256,
        language: extracted.language,
        blocks: extracted.blocks.len(),
        clauses: extracted.clauses.len(),
        model: response.model.clone(),
        playbook_version: state.playbook.version,
    };
    let findings = findings_from_response(response, &clause_ids);
    let clauses = group_findings(extracted.clauses, &findings);

    Ok(AnalyzeResponse { document, clauses })
}

fn parse_rules(raw: Option<&str>) -> Result<Option<Vec<String>>, ApiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let rules: Vec<String> = serde_json::from_str(raw).map_err(|error| {
        ApiError::bad_request(format!("'rules' must be a JSON array of rule ids: {error}"))
    })?;
    Ok(Some(rules))
}

/// `POST /v1/export.docx`: a multipart DOCX plus a JSON `redlines` array.
pub async fn export_docx(multipart: Multipart) -> Result<Response, ApiError> {
    let (file, fields) = extract::read_multipart(multipart).await?.into_parts()?;
    let redlines = parse_redlines(fields.get("redlines").map(String::as_str))?;

    let filename = export_filename(&file.filename);
    let bytes = file.bytes;
    let document_filename = file.filename;
    let meta = RevisionMeta {
        author: "ClauseGuard".to_string(),
        date: Utc::now().to_rfc3339(),
    };
    let exported = tokio::task::spawn_blocking(move || {
        validate_docx(&document_filename, &bytes)?;
        apply_redlines(&bytes, &redlines, &meta).map_err(map_export_error)
    })
    .await
    .map_err(|error| ApiError::internal(format!("export task failed: {error}")))??;

    docx_attachment(&filename, exported)
}

/// `POST /v1/export.pdf`: a multipart PDF plus a JSON `annotations` array.
///
/// Each annotation becomes a `/Highlight` on the original PDF. The response is
/// the annotated file; the server keeps nothing.
pub async fn export_pdf(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    let (file, fields) = extract::read_multipart(multipart).await?.into_parts()?;
    let annotations = parse_annotations(fields.get("annotations").map(String::as_str))?;
    if state.pdfium.is_none() {
        return Err(ApiError::coded(
            StatusCode::SERVICE_UNAVAILABLE,
            "pdf_unavailable",
            "PDF export needs the native Pdfium library; set PDFIUM_LIBRARY_PATH",
        ));
    }

    let filename = pdf_export_filename(&file.filename);
    let meta = PdfAnnotationMeta {
        author: "ClauseGuard".to_string(),
        date: Utc::now().format("D:%Y%m%d%H%M%SZ").to_string(),
    };
    let bytes = file.bytes;
    let exported = tokio::task::spawn_blocking(move || {
        apply_pdf_annotations(&bytes, &annotations, &meta).map_err(map_pdf_export_error)
    })
    .await
    .map_err(|error| ApiError::internal(format!("export task failed: {error}")))??;

    pdf_attachment(&filename, exported)
}

fn parse_annotations(raw: Option<&str>) -> Result<Vec<PdfAnnotation>, ApiError> {
    let raw = raw.ok_or_else(|| {
        ApiError::invalid(
            "invalid_annotations",
            "multipart field 'annotations' is required",
        )
    })?;
    let annotations: Vec<PdfAnnotation> = serde_json::from_str(raw).map_err(|error| {
        ApiError::invalid(
            "invalid_annotations",
            format!("'annotations' must be a JSON array of annotations: {error}"),
        )
    })?;
    if annotations.is_empty() {
        return Err(ApiError::invalid(
            "no_annotations",
            "at least one annotation is required",
        ));
    }
    if let Some(index) = annotations
        .iter()
        .position(|annotation| annotation.rects.is_empty())
    {
        return Err(ApiError::invalid(
            "invalid_annotations",
            format!("annotation {index} has no rectangles"),
        ));
    }
    Ok(annotations)
}

fn parse_redlines(raw: Option<&str>) -> Result<Vec<Redline>, ApiError> {
    let raw = raw.ok_or_else(|| {
        ApiError::invalid("invalid_redlines", "multipart field 'redlines' is required")
    })?;
    let inputs: Vec<RedlineInput> = serde_json::from_str(raw).map_err(|error| {
        ApiError::invalid(
            "invalid_redlines",
            format!("'redlines' must be a JSON array of redlines: {error}"),
        )
    })?;
    if inputs.is_empty() {
        return Err(ApiError::invalid(
            "no_redlines",
            "at least one redline is required",
        ));
    }
    Ok(inputs
        .into_iter()
        .map(|input| Redline {
            ordinal: input.ordinal,
            heading_anchors: input.heading_anchors,
            body_anchors: input.body_anchors,
            replacement: input.replacement,
        })
        .collect())
}

fn map_export_error(error: DocxError) -> ApiError {
    match &error {
        DocxError::AnchorNotFound { .. } | DocxError::RevisionConflict { .. } => {
            ApiError::conflict("export_conflict", error.to_string())
        }
        _ => ApiError::coded(
            StatusCode::INTERNAL_SERVER_ERROR,
            "export_failed",
            format!("DOCX export failed: {error}"),
        ),
    }
}

fn map_pdf_export_error(error: PdfError) -> ApiError {
    match &error {
        PdfError::Encrypted => ApiError::invalid("encrypted_document", error.to_string()),
        PdfError::Signed => ApiError::invalid("signed_pdf", error.to_string()),
        PdfError::Scanned => ApiError::invalid("scanned_pdf", error.to_string()),
        PdfError::TooManyPages { .. } => ApiError::invalid("too_many_pages", error.to_string()),
        PdfError::Parse { .. } => ApiError::coded(
            StatusCode::INTERNAL_SERVER_ERROR,
            "export_failed",
            format!("PDF export failed: {error}"),
        ),
    }
}
