//! Document upload, background audit jobs, findings, and review decisions.
//!
//! Storage is in-memory and DOCX-only. The modules split the HTTP surface
//! ([`routes`]) from the shared state machine ([`store`]).

pub mod routes;
pub mod store;

use clauseguard_docs::{Block, PdfAnchor};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::playbook::Citation;

pub use store::{DocumentStore, FindingsSnapshot, ResolveOutcome, Snapshot, StoredDocument};

/// Lifecycle of an uploaded document. Extraction is synchronous, so a stored
/// document is always `Extracted`; audit progress lives on the job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocumentStatus {
    Extracted,
}

/// Review state of one finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingStatus {
    Pending,
    Accepted,
    Rejected,
    Edited,
    Acknowledged,
}

impl FindingStatus {
    /// Parse the wire value. Every state is accepted as an update; `Pending`
    /// reopens a finding.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "pending" => Some(Self::Pending),
            "accepted" => Some(Self::Accepted),
            "rejected" => Some(Self::Rejected),
            "edited" => Some(Self::Edited),
            "acknowledged" => Some(Self::Acknowledged),
            _ => None,
        }
    }
}

/// Lifecycle of one audit job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentSummary {
    pub id: Uuid,
    pub filename: String,
    pub sha256: String,
    pub language: String,
    pub status: DocumentStatus,
    pub blocks: usize,
    pub clauses: usize,
    pub size_bytes: u64,
    pub latest_job_id: Option<Uuid>,
    pub latest_job_status: Option<JobStatus>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClauseRecord {
    pub id: Uuid,
    pub ordinal: usize,
    pub heading_anchors: Vec<String>,
    pub body_anchors: Vec<String>,
    pub text: String,
    /// Page rectangles when the clause came from a PDF; `None` for DOCX.
    pub pdf: Option<PdfAnchor>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FindingRecord {
    pub id: Uuid,
    pub clause_id: Uuid,
    pub rule_id: String,
    pub title: String,
    pub issue: String,
    pub severity: String,
    pub decision: String,
    pub risk: String,
    pub risk_score: f64,
    pub review: bool,
    pub requires_review: bool,
    pub confidence: f64,
    pub action_probability: f64,
    pub replacement: Option<String>,
    pub edited_replacement: Option<String>,
    pub status: FindingStatus,
    pub citations: Vec<Citation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    #[serde(rename = "job_id")]
    pub id: Uuid,
    pub document_id: Uuid,
    pub status: JobStatus,
    pub total: usize,
    pub done: usize,
    pub error: Option<String>,
    pub created_at: String,
}

/// A parsed upload ready to enter the store. The store assigns the id and
/// timestamp; everything else comes from extraction.
pub struct NewDocument {
    pub filename: String,
    pub sha256: String,
    pub language: String,
    pub bytes: Vec<u8>,
    pub blocks: Vec<Block>,
    pub clauses: Vec<ClauseRecord>,
}
