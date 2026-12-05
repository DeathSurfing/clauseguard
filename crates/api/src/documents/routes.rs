//! HTTP surface for document upload, audit jobs, findings, and decisions.

use axum::{
    extract::{multipart::MultipartError, Multipart, Path, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use chrono::Utc;
use clauseguard_docs::{
    apply_redlines, read_docx, segment_clauses, DocxError, DocxLimits, Redline, RevisionMeta,
    SegmentError,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    api::ApiError,
    audit::{self, AuditRequest, AuditResponse},
    config::Config,
    playbook::Playbook,
    state::AppState,
};

use super::{
    ClauseRecord, DocumentSummary, FindingRecord, FindingStatus, JobRecord, JobStatus, NewDocument,
    ResolveOutcome, StoredDocument,
};

#[derive(Debug, Deserialize, Default)]
pub struct StartAuditRequest {
    #[serde(default)]
    pub rules: Option<Vec<String>>,
    #[serde(default)]
    pub language: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct AuditStarted {
    pub job_id: Uuid,
    pub status: JobStatus,
    pub total: usize,
}

#[derive(Debug, Serialize)]
pub struct DocumentList {
    pub documents: Vec<DocumentSummary>,
}

#[derive(Debug, Serialize)]
pub struct FindingsResponse {
    pub document_id: Uuid,
    pub clauses: Vec<ClauseFindings>,
}

#[derive(Debug, Serialize)]
pub struct ClauseFindings {
    pub clause: ClauseRecord,
    pub findings: Vec<FindingRecord>,
}

#[derive(Debug, Deserialize)]
pub struct DecisionRequest {
    pub status: String,
    #[serde(default)]
    pub edited_replacement: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ResolveRequest {
    pub finding_id: Uuid,
}

/// `POST /v1/documents`: a multipart `file` plus optional `language`.
pub async fn upload(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<DocumentSummary>), ApiError> {
    let mut file: Option<UploadedFile> = None;
    let mut language: Option<String> = None;

    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                let filename = field.file_name().unwrap_or_default().to_string();
                let bytes = field.bytes().await.map_err(multipart_error)?.to_vec();
                file = Some(UploadedFile { filename, bytes });
            }
            "language" => {
                let text = field.text().await.map_err(multipart_error)?;
                let text = text.trim();
                if !text.is_empty() {
                    language = Some(text.to_string());
                }
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let Some(file) = file else {
        return Err(ApiError::bad_request("multipart field 'file' is required"));
    };

    let config = state.config.clone();
    let playbook = state.playbook.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        prepare(
            config.as_ref(),
            playbook.as_ref(),
            &file.filename,
            &file.bytes,
            language.as_deref(),
        )
    })
    .await
    .map_err(|error| ApiError::internal(format!("document extraction failed: {error}")))??;

    let summary = state.documents.insert(prepared).await;
    Ok((StatusCode::CREATED, Json(summary)))
}

pub async fn list(State(state): State<AppState>) -> Json<DocumentList> {
    Json(DocumentList {
        documents: state.documents.list().await,
    })
}

pub async fn get_document(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<DocumentSummary>, ApiError> {
    state
        .documents
        .summary(id)
        .await
        .map(Json)
        .ok_or_else(|| ApiError::not_found(format!("document {id} not found")))
}

pub async fn delete_document(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<StatusCode, ApiError> {
    if state.documents.delete(id).await {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::not_found(format!("document {id} not found")))
    }
}

/// `POST /v1/documents/{id}/audit`: queue one background audit.
pub async fn start_audit(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    Json(request): Json<StartAuditRequest>,
) -> Result<(StatusCode, Json<AuditStarted>), ApiError> {
    let Some(snapshot) = state.documents.snapshot(id).await else {
        return Err(ApiError::not_found(format!("document {id} not found")));
    };
    let rules = audit::select_rules(&state.playbook, request.rules.as_deref())?;
    let total = snapshot.clauses.len() * rules.len();
    let language = audit_language(
        &state.playbook,
        request.language.as_deref(),
        &snapshot.language,
    )?;
    if state.inference.is_none() {
        return Err(ApiError::service_unavailable(
            "The Laya model is not loaded. Set MODEL_DIR to an exported ONNX checkpoint and restart.",
        ));
    }

    let job = state.documents.create_job(id, total).await?;
    let audit_request = AuditRequest {
        text: None,
        clauses: Some(
            snapshot
                .clauses
                .iter()
                .map(|clause| clause.text.clone())
                .collect(),
        ),
        language: Some(language),
        rules: request.rules,
    };
    let clause_ids: Vec<Uuid> = snapshot.clauses.iter().map(|clause| clause.id).collect();
    let job_id = job.id;
    tokio::spawn(run_audit(state.clone(), job_id, clause_ids, audit_request));

    Ok((
        StatusCode::ACCEPTED,
        Json(AuditStarted {
            job_id,
            status: job.status,
            total,
        }),
    ))
}

pub async fn job(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<JobRecord>, ApiError> {
    state
        .documents
        .job(id)
        .await
        .map(Json)
        .ok_or_else(|| ApiError::not_found(format!("job {id} not found")))
}

pub async fn findings(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<FindingsResponse>, ApiError> {
    let Some(snapshot) = state.documents.findings(id).await else {
        return Err(ApiError::not_found(format!("document {id} not found")));
    };
    if !snapshot.audited {
        return Err(ApiError::conflict(
            "audit_required",
            "run an audit for this document before reading findings",
        ));
    }

    let clauses_src = snapshot.clauses;
    let findings_src = snapshot.findings;
    let clauses = clauses_src
        .into_iter()
        .map(|clause| {
            let findings = findings_src
                .iter()
                .filter(|finding| finding.clause_id == clause.id)
                .cloned()
                .collect();
            ClauseFindings { clause, findings }
        })
        .collect();

    Ok(Json(FindingsResponse {
        document_id: id,
        clauses,
    }))
}

/// `GET /v1/documents/{id}/export.docx`: accepted redlines as Word revisions.
pub async fn export_docx(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Response, ApiError> {
    let document = state
        .documents
        .document(id)
        .await
        .ok_or_else(|| ApiError::not_found(format!("document {id} not found")))?;
    let redlines = build_redlines(&document)?;
    let bytes = document.bytes.clone();
    let meta = RevisionMeta {
        author: "ClauseGuard".to_string(),
        date: Utc::now().to_rfc3339(),
    };
    let exported = tokio::task::spawn_blocking(move || apply_redlines(&bytes, &redlines, &meta))
        .await
        .map_err(|error| ApiError::internal(format!("export task failed: {error}")))?
        .map_err(map_export_error)?;

    let filename = export_filename(&document.summary.filename);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&format!("attachment; filename=\"{filename}\""))
            .map_err(|error| ApiError::internal(format!("invalid export filename: {error}")))?,
    );
    Ok((headers, exported).into_response())
}

pub async fn update_finding(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    Json(request): Json<DecisionRequest>,
) -> Result<Json<FindingRecord>, ApiError> {
    let status = FindingStatus::parse(request.status.trim()).ok_or_else(|| {
        ApiError::invalid(
            "invalid_decision",
            format!(
                "unknown status '{}'; use accepted, rejected, edited, or acknowledged",
                request.status
            ),
        )
    })?;
    if status == FindingStatus::Pending {
        return Err(ApiError::invalid(
            "invalid_decision",
            "status must be accepted, rejected, edited, or acknowledged",
        ));
    }
    let finding = state
        .documents
        .decide(id, status, request.edited_replacement)
        .await?;
    Ok(Json(finding))
}

pub async fn resolve(
    State(state): State<AppState>,
    Path((document_id, clause_id)): Path<(Uuid, Uuid)>,
    Json(request): Json<ResolveRequest>,
) -> Result<Json<ResolveOutcome>, ApiError> {
    let outcome = state
        .documents
        .resolve(document_id, clause_id, request.finding_id)
        .await?;
    Ok(Json(outcome))
}

async fn run_audit(state: AppState, job_id: Uuid, clause_ids: Vec<Uuid>, request: AuditRequest) {
    state.documents.begin_job(job_id).await;
    let task_state = state.clone();
    let result = tokio::task::spawn_blocking(move || audit::run(&task_state, request)).await;
    match result {
        Ok(Ok(response)) => {
            let findings = findings_from_response(response, &clause_ids);
            state.documents.complete_job(job_id, findings).await;
        }
        Ok(Err(error)) => state.documents.fail_job(job_id, error.to_string()).await,
        Err(error) => {
            state
                .documents
                .fail_job(job_id, format!("audit task failed: {error}"))
                .await
        }
    }
}

fn findings_from_response(response: AuditResponse, clause_ids: &[Uuid]) -> Vec<FindingRecord> {
    let mut records = Vec::new();
    for clause in response.clauses {
        let Some(clause_id) = clause
            .index
            .checked_sub(1)
            .and_then(|index| clause_ids.get(index))
            .copied()
        else {
            continue;
        };
        for finding in clause.findings {
            records.push(FindingRecord {
                id: Uuid::new_v4(),
                clause_id,
                rule_id: finding.rule_id,
                title: finding.title,
                issue: finding.issue,
                severity: finding.severity,
                decision: finding.decision,
                risk: finding.risk,
                risk_score: finding.risk_score,
                review: finding.review,
                requires_review: finding.requires_review,
                confidence: finding.confidence,
                action_probability: finding.action_probability,
                replacement: finding.replacement,
                edited_replacement: None,
                status: FindingStatus::Pending,
                citations: finding.citations,
            });
        }
    }
    records
}

struct UploadedFile {
    filename: String,
    bytes: Vec<u8>,
}

fn prepare(
    config: &Config,
    playbook: &Playbook,
    filename: &str,
    bytes: &[u8],
    language: Option<&str>,
) -> Result<NewDocument, ApiError> {
    if !filename.to_ascii_lowercase().ends_with(".docx") {
        return Err(ApiError::invalid(
            "unsupported_type",
            format!("only .docx uploads are supported, got '{filename}'"),
        ));
    }

    let document = read_docx(bytes, &DocxLimits::default()).map_err(map_docx_error)?;
    if document.has_signature {
        return Err(ApiError::invalid(
            "signed_document",
            "signed DOCX documents are not supported",
        ));
    }

    let clauses =
        segment_clauses(&document.blocks, config.max_clause_chars).map_err(map_segment_error)?;
    if clauses.len() > config.max_clauses {
        return Err(ApiError::invalid(
            "too_many_clauses",
            format!(
                "document has {} clauses; the limit is {}",
                clauses.len(),
                config.max_clauses
            ),
        ));
    }

    let joined = clauses
        .iter()
        .map(|clause| clause.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let language = resolve_language(playbook, language, &joined)?;

    let clauses = clauses
        .into_iter()
        .map(|clause| ClauseRecord {
            id: Uuid::new_v4(),
            ordinal: clause.ordinal,
            heading_anchors: clause.heading_anchors,
            body_anchors: clause.body_anchors,
            text: clause.text,
        })
        .collect();

    Ok(NewDocument {
        filename: filename.to_string(),
        sha256: document.sha256,
        language,
        bytes: bytes.to_vec(),
        blocks: document.blocks,
        clauses,
    })
}

fn resolve_language(
    playbook: &Playbook,
    requested: Option<&str>,
    text: &str,
) -> Result<String, ApiError> {
    match requested
        .map(str::trim)
        .filter(|value| !value.is_empty() && *value != "auto")
    {
        None => Ok(audit::detect_language(text).to_string()),
        Some(language) => supported_language(playbook, language),
    }
}

fn audit_language(
    playbook: &Playbook,
    requested: Option<&str>,
    stored: &str,
) -> Result<String, ApiError> {
    match requested.map(str::trim) {
        None | Some("") | Some("auto") => Ok(stored.to_string()),
        Some(language) => supported_language(playbook, language),
    }
}

fn supported_language(playbook: &Playbook, language: &str) -> Result<String, ApiError> {
    if playbook
        .supported_languages
        .iter()
        .any(|supported| supported == language)
    {
        Ok(language.to_string())
    } else {
        Err(ApiError::bad_request(format!(
            "unsupported language '{language}'; use one of {}",
            playbook.supported_languages.join(", ")
        )))
    }
}

fn map_docx_error(error: DocxError) -> ApiError {
    let code = match &error {
        DocxError::Encrypted => "encrypted_document",
        DocxError::TooLarge { .. } | DocxError::TooManyEntries { .. } => "too_large",
        _ => "parse_failed",
    };
    ApiError::invalid(code, error.to_string())
}

fn map_segment_error(error: SegmentError) -> ApiError {
    let code = match &error {
        SegmentError::ClauseTooLong { .. } => "clause_too_long",
        SegmentError::EmptyDocument => "no_clauses",
    };
    ApiError::invalid(code, error.to_string())
}

fn multipart_error(error: MultipartError) -> ApiError {
    let status = error.status();
    if status == StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::coded(status, "too_large", error.to_string())
    } else {
        ApiError::bad_request(format!("invalid multipart body: {error}"))
    }
}

fn build_redlines(document: &StoredDocument) -> Result<Vec<Redline>, ApiError> {
    if !document.audited {
        return Err(ApiError::conflict(
            "audit_required",
            "run an audit before exporting",
        ));
    }

    let mut redlines = Vec::new();
    for clause in &document.clauses {
        let candidates: Vec<&FindingRecord> = document
            .findings
            .iter()
            .filter(|finding| {
                finding.clause_id == clause.id
                    && finding.decision == "redline"
                    && finding.status != FindingStatus::Rejected
            })
            .collect();
        if candidates.len() > 1 {
            return Err(ApiError::conflict(
                "unresolved_conflicts",
                format!(
                    "clause {} has {} competing redlines; accept one and reject the others",
                    clause.ordinal + 1,
                    candidates.len()
                ),
            ));
        }
        let Some(finding) = candidates.first() else {
            continue;
        };
        let replacement = match finding.status {
            FindingStatus::Accepted => finding.replacement.clone(),
            FindingStatus::Edited => finding.edited_replacement.clone(),
            _ => None,
        };
        if let Some(replacement) = replacement {
            redlines.push(Redline {
                ordinal: clause.ordinal,
                heading_anchors: clause.heading_anchors.clone(),
                body_anchors: clause.body_anchors.clone(),
                replacement,
            });
        }
    }

    if redlines.is_empty() {
        return Err(ApiError::conflict(
            "no_accepted_redlines",
            "accept at least one redline before exporting",
        ));
    }
    Ok(redlines)
}

fn map_export_error(error: DocxError) -> ApiError {
    match &error {
        DocxError::AnchorNotFound { .. } | DocxError::RevisionConflict { .. } => {
            ApiError::conflict("export_conflict", error.to_string())
        }
        _ => ApiError::internal(format!("DOCX export failed: {error}")),
    }
}

fn export_filename(original: &str) -> String {
    let stem = std::path::Path::new(original)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("contract");
    let sanitized: String = stem
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    let sanitized = sanitized.trim_matches('_');
    let stem = if sanitized.is_empty() {
        "contract"
    } else {
        sanitized
    };
    format!("{stem}-redlined.docx")
}
