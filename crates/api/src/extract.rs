//! Shared DOCX intake for the HTTP handlers.
//!
//! Every route that accepts a DOCX parses its multipart body here and validates
//! the container here, so upload, analyze, and export reject the same inputs
//! with the same error codes. The validation is the system boundary; the rest
//! of the crate trusts what [`extract_docx`] returns.

use std::collections::HashMap;

use axum::{
    extract::{multipart::MultipartError, Multipart},
    http::StatusCode,
};
use clauseguard_docs::{
    read_docx, read_pdf, segment_clauses, sha256_hex, Block, DocxDocument, DocxError, DocxLimits,
    PdfError, PdfLimits, Pdfium, SegmentError,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{api::ApiError, audit, config::Config, documents::ClauseRecord, playbook::Playbook};

/// One uploaded file as it arrived in the multipart body.
pub struct UploadedFile {
    pub filename: String,
    pub bytes: Vec<u8>,
}

/// A parsed multipart body: an optional `file` part plus every text field.
#[derive(Default)]
pub struct MultipartForm {
    pub file: Option<UploadedFile>,
    pub fields: HashMap<String, String>,
}

impl MultipartForm {
    /// Split the form into the required file and the trimmed text fields.
    pub fn into_parts(self) -> Result<(UploadedFile, HashMap<String, String>), ApiError> {
        let file = self
            .file
            .ok_or_else(|| ApiError::bad_request("multipart field 'file' is required"))?;
        Ok((file, self.fields))
    }
}

/// Read every multipart part. Non-UTF-8 text parts are treated as absent, the
/// same way the upload route always ignored unknown fields.
pub async fn read_multipart(mut multipart: Multipart) -> Result<MultipartForm, ApiError> {
    let mut form = MultipartForm::default();
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            let filename = field.file_name().unwrap_or_default().to_string();
            let bytes = field.bytes().await.map_err(multipart_error)?.to_vec();
            form.file = Some(UploadedFile { filename, bytes });
            continue;
        }
        let bytes = field.bytes().await.map_err(multipart_error)?;
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let text = text.trim();
        if !text.is_empty() {
            form.fields.insert(name, text.to_string());
        }
    }
    Ok(form)
}

/// The container format of an upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentKind {
    Docx,
    Pdf,
}

impl DocumentKind {
    /// Detect the kind from the filename extension.
    pub fn from_filename(filename: &str) -> Option<Self> {
        let lower = filename.to_ascii_lowercase();
        if lower.ends_with(".docx") {
            Some(Self::Docx)
        } else if lower.ends_with(".pdf") {
            Some(Self::Pdf)
        } else {
            None
        }
    }
}

/// A validated document split into clauses, ready for audit or storage.
pub struct Extracted {
    pub kind: DocumentKind,
    pub sha256: String,
    pub language: String,
    pub blocks: Vec<Block>,
    pub clauses: Vec<ClauseRecord>,
}

/// Check the extension and open the container, rejecting encrypted and signed
/// files. Callers that only need the bytes to be a valid DOCX use this alone.
pub fn validate_docx(filename: &str, bytes: &[u8]) -> Result<DocxDocument, ApiError> {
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
    Ok(document)
}

/// Validate the DOCX, segment it into new clauses with fresh UUIDs, and resolve
/// the language the audit should run in.
pub fn extract_docx(
    config: &Config,
    playbook: &Playbook,
    filename: &str,
    bytes: &[u8],
    language: Option<&str>,
) -> Result<Extracted, ApiError> {
    let document = validate_docx(filename, bytes)?;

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
            pdf: None,
        })
        .collect();

    Ok(Extracted {
        kind: DocumentKind::Docx,
        sha256: document.sha256,
        language,
        blocks: document.blocks,
        clauses,
    })
}

/// Extract either supported container. PDF needs the native Pdfium bindings;
/// without them the caller gets `503 pdf_unavailable` while DOCX keeps working.
pub fn extract_document(
    config: &Config,
    playbook: &Playbook,
    filename: &str,
    bytes: &[u8],
    language: Option<&str>,
    pdfium: Option<&Pdfium>,
) -> Result<Extracted, ApiError> {
    match DocumentKind::from_filename(filename) {
        Some(DocumentKind::Docx) => extract_docx(config, playbook, filename, bytes, language),
        Some(DocumentKind::Pdf) => match pdfium {
            Some(pdfium) => extract_pdf(config, playbook, bytes, language, pdfium),
            None => Err(ApiError::coded(
                StatusCode::SERVICE_UNAVAILABLE,
                "pdf_unavailable",
                "PDF extraction needs the native Pdfium library; set PDFIUM_LIBRARY_PATH",
            )),
        },
        None => Err(ApiError::invalid(
            "unsupported_type",
            format!("only .docx and .pdf uploads are supported, got '{filename}'"),
        )),
    }
}

fn extract_pdf(
    config: &Config,
    playbook: &Playbook,
    bytes: &[u8],
    language: Option<&str>,
    pdfium: &Pdfium,
) -> Result<Extracted, ApiError> {
    let extracted = read_pdf(bytes, pdfium, &PdfLimits::default()).map_err(map_pdf_error)?;
    if extracted.clauses.len() > config.max_clauses {
        return Err(ApiError::invalid(
            "too_many_clauses",
            format!(
                "document has {} clauses; the limit is {}",
                extracted.clauses.len(),
                config.max_clauses
            ),
        ));
    }

    let joined = extracted
        .clauses
        .iter()
        .map(|clause| clause.clause.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let language = resolve_language(playbook, language, &joined)?;

    let clauses = extracted
        .clauses
        .into_iter()
        .map(|extracted| ClauseRecord {
            id: Uuid::new_v4(),
            ordinal: extracted.clause.ordinal,
            heading_anchors: extracted.clause.heading_anchors,
            body_anchors: extracted.clause.body_anchors,
            text: extracted.clause.text,
            pdf: Some(extracted.anchor),
        })
        .collect();

    Ok(Extracted {
        kind: DocumentKind::Pdf,
        sha256: sha256_hex(bytes),
        language,
        blocks: extracted.blocks,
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

pub(crate) fn supported_language(playbook: &Playbook, language: &str) -> Result<String, ApiError> {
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

fn map_pdf_error(error: PdfError) -> ApiError {
    let code = match &error {
        PdfError::Encrypted => "encrypted_document",
        PdfError::Signed => "signed_pdf",
        PdfError::Scanned => "scanned_pdf",
        PdfError::TooManyPages { .. } => "too_many_pages",
        PdfError::Parse { .. } => "parse_failed",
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
