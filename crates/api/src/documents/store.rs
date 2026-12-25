//! In-memory store for documents, audit jobs, findings, and decisions.
//!
//! Every method takes the lock, copies what the caller needs, and releases it
//! before returning. No lock is held across an await inside a caller because
//! each method is a complete, self-contained operation.

use std::collections::HashMap;

use chrono::Utc;
use clauseguard_docs::Block;
use serde::Serialize;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::{api::ApiError, clause_type::ClauseTyping};

use super::{
    ClauseRecord, DocumentStatus, DocumentSummary, FindingRecord, FindingStatus, JobRecord,
    JobStatus, NewDocument,
};

#[derive(Default)]
pub struct DocumentStore {
    inner: RwLock<Inner>,
}

#[derive(Default)]
struct Inner {
    documents: HashMap<Uuid, StoredDocument>,
    jobs: HashMap<Uuid, JobRecord>,
    /// Finding id to owning document id, so a decision can find its document
    /// without scanning every document.
    finding_documents: HashMap<Uuid, Uuid>,
    /// Documents with a queued or running job.
    active_jobs: HashMap<Uuid, Uuid>,
}

/// Everything retained for one document. Bytes and blocks are kept for a
/// future DOCX export; nothing in this unit reads them back.
#[derive(Debug, Clone)]
pub struct StoredDocument {
    pub summary: DocumentSummary,
    pub bytes: Vec<u8>,
    pub blocks: Vec<Block>,
    pub clauses: Vec<ClauseRecord>,
    pub findings: Vec<FindingRecord>,
    pub clause_types: HashMap<Uuid, ClauseTyping>,
    pub audited: bool,
}

/// The minimum an audit start needs from a document.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub clauses: Vec<ClauseRecord>,
    pub language: String,
}

/// Clauses and findings for the findings endpoint.
#[derive(Debug, Clone)]
pub struct FindingsSnapshot {
    pub clauses: Vec<ClauseRecord>,
    pub findings: Vec<FindingRecord>,
    pub clause_types: HashMap<Uuid, ClauseTyping>,
    pub audited: bool,
}

/// Result of resolving one redline against the other pending redlines on a
/// clause.
#[derive(Debug, Clone, Serialize)]
pub struct ResolveOutcome {
    pub clause_id: Uuid,
    pub accepted: Uuid,
    pub rejected: Vec<Uuid>,
}

impl DocumentStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn insert(&self, document: NewDocument) -> DocumentSummary {
        let summary = DocumentSummary {
            id: Uuid::new_v4(),
            filename: document.filename,
            sha256: document.sha256,
            language: document.language,
            status: DocumentStatus::Extracted,
            blocks: document.blocks.len(),
            clauses: document.clauses.len(),
            size_bytes: document.bytes.len() as u64,
            latest_job_id: None,
            latest_job_status: None,
            created_at: now(),
        };
        let stored = StoredDocument {
            summary: summary.clone(),
            bytes: document.bytes,
            blocks: document.blocks,
            clauses: document.clauses,
            findings: Vec::new(),
            clause_types: HashMap::new(),
            audited: false,
        };
        self.inner
            .write()
            .await
            .documents
            .insert(summary.id, stored);
        summary
    }

    pub async fn list(&self) -> Vec<DocumentSummary> {
        let inner = self.inner.read().await;
        let mut summaries: Vec<_> = inner
            .documents
            .values()
            .map(|document| document.summary.clone())
            .collect();
        summaries.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        summaries
    }

    pub async fn summary(&self, id: Uuid) -> Option<DocumentSummary> {
        self.inner
            .read()
            .await
            .documents
            .get(&id)
            .map(|document| document.summary.clone())
    }

    /// The stored document, including original bytes. Cloning the bytes is
    /// explicit, so only call this where they are actually wanted.
    pub async fn document(&self, id: Uuid) -> Option<StoredDocument> {
        self.inner.read().await.documents.get(&id).cloned()
    }

    pub async fn snapshot(&self, id: Uuid) -> Option<Snapshot> {
        self.inner
            .read()
            .await
            .documents
            .get(&id)
            .map(|document| Snapshot {
                clauses: document.clauses.clone(),
                language: document.summary.language.clone(),
            })
    }

    pub async fn delete(&self, id: Uuid) -> bool {
        let mut inner = self.inner.write().await;
        let Some(document) = inner.documents.remove(&id) else {
            return false;
        };
        for finding in &document.findings {
            inner.finding_documents.remove(&finding.id);
        }
        inner.jobs.retain(|_, job| job.document_id != id);
        inner.active_jobs.remove(&id);
        true
    }

    pub async fn create_job(&self, document_id: Uuid, total: usize) -> Result<JobRecord, ApiError> {
        let mut inner = self.inner.write().await;
        if !inner.documents.contains_key(&document_id) {
            return Err(ApiError::not_found(format!(
                "document {document_id} not found"
            )));
        }
        if inner.active_jobs.contains_key(&document_id) {
            return Err(ApiError::conflict(
                "audit_conflict",
                "an audit is already active for this document",
            ));
        }
        let job = JobRecord {
            id: Uuid::new_v4(),
            document_id,
            status: JobStatus::Queued,
            total,
            done: 0,
            error: None,
            created_at: now(),
        };
        if let Some(document) = inner.documents.get_mut(&document_id) {
            document.summary.latest_job_id = Some(job.id);
            document.summary.latest_job_status = Some(JobStatus::Queued);
        }
        inner.active_jobs.insert(document_id, job.id);
        inner.jobs.insert(job.id, job.clone());
        Ok(job)
    }

    pub async fn job(&self, id: Uuid) -> Option<JobRecord> {
        self.inner.read().await.jobs.get(&id).cloned()
    }

    pub async fn begin_job(&self, job_id: Uuid) {
        let mut inner = self.inner.write().await;
        let Some(job) = inner.jobs.get_mut(&job_id) else {
            return;
        };
        if job.status == JobStatus::Queued {
            job.status = JobStatus::Running;
        }
        let document_id = job.document_id;
        if let Some(document) = inner.documents.get_mut(&document_id) {
            document.summary.latest_job_id = Some(job_id);
            document.summary.latest_job_status = Some(JobStatus::Running);
        }
    }

    /// Store the results. `steps` replaces the estimated total the job began with.
    pub async fn complete_job(
        &self,
        job_id: Uuid,
        findings: Vec<FindingRecord>,
        clause_types: HashMap<Uuid, ClauseTyping>,
        steps: usize,
    ) {
        let mut inner = self.inner.write().await;
        let Some(document_id) = inner.jobs.get(&job_id).map(|job| job.document_id) else {
            return;
        };
        if !inner.documents.contains_key(&document_id) {
            inner.active_jobs.remove(&document_id);
            return;
        }

        let previous: Vec<Uuid> = inner
            .documents
            .get(&document_id)
            .map(|document| document.findings.iter().map(|finding| finding.id).collect())
            .unwrap_or_default();
        for finding_id in previous {
            inner.finding_documents.remove(&finding_id);
        }
        for finding in &findings {
            inner.finding_documents.insert(finding.id, document_id);
        }
        if let Some(document) = inner.documents.get_mut(&document_id) {
            document.findings = findings;
            document.clause_types = clause_types;
            document.audited = true;
            document.summary.latest_job_id = Some(job_id);
            document.summary.latest_job_status = Some(JobStatus::Succeeded);
        }
        if let Some(job) = inner.jobs.get_mut(&job_id) {
            job.status = JobStatus::Succeeded;
            job.total = steps;
            job.done = steps;
            job.error = None;
        }
        inner.active_jobs.remove(&document_id);
    }

    pub async fn fail_job(&self, job_id: Uuid, message: String) {
        let mut inner = self.inner.write().await;
        let Some(document_id) = inner.jobs.get(&job_id).map(|job| job.document_id) else {
            return;
        };
        if let Some(job) = inner.jobs.get_mut(&job_id) {
            job.status = JobStatus::Failed;
            job.error = Some(message);
        }
        if let Some(document) = inner.documents.get_mut(&document_id) {
            document.summary.latest_job_id = Some(job_id);
            document.summary.latest_job_status = Some(JobStatus::Failed);
        }
        inner.active_jobs.remove(&document_id);
    }

    pub async fn findings(&self, id: Uuid) -> Option<FindingsSnapshot> {
        self.inner
            .read()
            .await
            .documents
            .get(&id)
            .map(|document| FindingsSnapshot {
                clauses: document.clauses.clone(),
                findings: document.findings.clone(),
                clause_types: document.clause_types.clone(),
                audited: document.audited,
            })
    }

    pub async fn decide(
        &self,
        finding_id: Uuid,
        status: FindingStatus,
        edited_replacement: Option<String>,
    ) -> Result<FindingRecord, ApiError> {
        let mut inner = self.inner.write().await;
        let document_id = *inner
            .finding_documents
            .get(&finding_id)
            .ok_or_else(|| ApiError::not_found(format!("finding {finding_id} not found")))?;
        let document = inner
            .documents
            .get_mut(&document_id)
            .ok_or_else(|| ApiError::not_found(format!("finding {finding_id} not found")))?;
        let index = document
            .findings
            .iter()
            .position(|finding| finding.id == finding_id)
            .ok_or_else(|| ApiError::not_found(format!("finding {finding_id} not found")))?;
        apply_decision(document, index, status, edited_replacement)
    }

    pub async fn resolve(
        &self,
        document_id: Uuid,
        clause_id: Uuid,
        finding_id: Uuid,
    ) -> Result<ResolveOutcome, ApiError> {
        let mut inner = self.inner.write().await;
        let document = inner
            .documents
            .get_mut(&document_id)
            .ok_or_else(|| ApiError::not_found(format!("document {document_id} not found")))?;
        if !document.clauses.iter().any(|clause| clause.id == clause_id) {
            return Err(ApiError::not_found(format!("clause {clause_id} not found")));
        }
        let index = document
            .findings
            .iter()
            .position(|finding| finding.id == finding_id && finding.clause_id == clause_id)
            .ok_or_else(|| {
                ApiError::not_found(format!(
                    "finding {finding_id} not found on clause {clause_id}"
                ))
            })?;
        if document.findings[index].decision != "redline"
            || document.findings[index].status != FindingStatus::Pending
        {
            return Err(ApiError::invalid(
                "invalid_decision",
                "resolve accepts a pending redline finding",
            ));
        }
        ensure_no_other_redline(document, clause_id, finding_id)?;

        let mut rejected = Vec::new();
        for finding in document.findings.iter_mut() {
            if finding.clause_id != clause_id
                || finding.id == finding_id
                || finding.decision != "redline"
                || finding.status != FindingStatus::Pending
            {
                continue;
            }
            finding.status = FindingStatus::Rejected;
            finding.edited_replacement = None;
            rejected.push(finding.id);
        }
        document.findings[index].status = FindingStatus::Accepted;
        document.findings[index].edited_replacement = None;

        Ok(ResolveOutcome {
            clause_id,
            accepted: finding_id,
            rejected,
        })
    }
}

fn apply_decision(
    document: &mut StoredDocument,
    index: usize,
    status: FindingStatus,
    edited_replacement: Option<String>,
) -> Result<FindingRecord, ApiError> {
    let finding = &document.findings[index];
    let decision = finding.decision.clone();
    let edited = match status {
        FindingStatus::Accepted => {
            require_redline(&decision, "accepted")?;
            ensure_no_other_redline(document, finding.clause_id, finding.id)?;
            None
        }
        FindingStatus::Edited => {
            require_redline(&decision, "edited")?;
            ensure_no_other_redline(document, finding.clause_id, finding.id)?;
            let replacement = edited_replacement.unwrap_or_default();
            let replacement = replacement.trim();
            if replacement.is_empty() {
                return Err(ApiError::invalid(
                    "invalid_decision",
                    "editing a finding requires a non-empty edited_replacement",
                ));
            }
            Some(replacement.to_string())
        }
        FindingStatus::Rejected => None,
        FindingStatus::Acknowledged => {
            if decision != "escalate" {
                return Err(ApiError::invalid(
                    "invalid_decision",
                    "acknowledged is only legal for escalate findings",
                ));
            }
            None
        }
        FindingStatus::Pending => None,
    };

    let clause_id = document.findings[index].clause_id;
    let finding_id = document.findings[index].id;
    {
        let finding = &mut document.findings[index];
        finding.status = status;
        finding.edited_replacement = edited;
    }
    if matches!(status, FindingStatus::Accepted | FindingStatus::Edited) {
        for other in document.findings.iter_mut() {
            if other.id != finding_id
                && other.clause_id == clause_id
                && other.decision == "redline"
                && other.status == FindingStatus::Pending
            {
                other.status = FindingStatus::Rejected;
                other.edited_replacement = None;
            }
        }
    }
    Ok(document.findings[index].clone())
}

fn require_redline(decision: &str, status: &str) -> Result<(), ApiError> {
    if decision == "redline" {
        Ok(())
    } else {
        Err(ApiError::invalid(
            "invalid_decision",
            format!("{status} is only legal for redline findings"),
        ))
    }
}

fn ensure_no_other_redline(
    document: &StoredDocument,
    clause_id: Uuid,
    finding_id: Uuid,
) -> Result<(), ApiError> {
    let taken = document.findings.iter().any(|other| {
        other.id != finding_id
            && other.clause_id == clause_id
            && matches!(
                other.status,
                FindingStatus::Accepted | FindingStatus::Edited
            )
    });
    if taken {
        Err(ApiError::conflict(
            "decision_conflict",
            "another redline on this clause is already accepted or edited",
        ))
    } else {
        Ok(())
    }
}

fn now() -> String {
    Utc::now().to_rfc3339()
}
