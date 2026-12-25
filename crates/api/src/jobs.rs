//! Transient analysis jobs for the stateless API.
//!
//! The browser still owns the document and the decisions. A job only carries
//! one analysis result until the browser collects it, then expires. Keeping the
//! long model call off the request thread lets a proxy answer every HTTP
//! request quickly, which is what makes analysis survive a 30s proxy timeout
//! and a 100s CDN timeout.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use serde::Serialize;
use uuid::Uuid;

use crate::audit::{AuditPhase, AuditProgress};

/// How long a finished or abandoned job stays readable. The browser polls
/// immediately, so this is only a safety net against leaked memory.
const JOB_TTL: Duration = Duration::from_secs(30 * 60);

/// A running job whose browser stopped polling is cancelled after this long.
/// It frees the model without waiting for the full TTL.
const IDLE_TIMEOUT: Duration = Duration::from_secs(2 * 60);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct JobProgress {
    pub phase: AuditPhase,
    pub clause: usize,
    pub clauses: usize,
    pub rule: usize,
    pub rules: usize,
    pub done: usize,
    pub total: usize,
}

impl JobProgress {
    pub fn from_audit(progress: AuditProgress) -> Self {
        Self {
            phase: progress.phase,
            clause: progress.clause,
            clauses: progress.clauses,
            rule: progress.rule,
            rules: progress.rules,
            done: progress.done,
            total: progress.total,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct JobView {
    pub job_id: Uuid,
    pub status: JobStatus,
    pub progress: JobProgress,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
}

struct Job {
    status: JobStatus,
    progress: JobProgress,
    result: Option<serde_json::Value>,
    error: Option<String>,
    created: Instant,
    last_seen: Instant,
    cancel: Arc<AtomicBool>,
}

/// In-memory job table. One process owns it; the API stays single-instance.
#[derive(Default)]
pub struct JobStore {
    jobs: Mutex<HashMap<Uuid, Job>>,
}

impl JobStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create(&self) -> (Uuid, Arc<AtomicBool>) {
        self.prune();
        let job_id = Uuid::new_v4();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            status: JobStatus::Running,
            progress: JobProgress::default(),
            result: None,
            error: None,
            created: Instant::now(),
            last_seen: Instant::now(),
            cancel: Arc::clone(&cancel),
        };
        self.lock().insert(job_id, job);
        (job_id, cancel)
    }

    pub fn set_progress(&self, job_id: Uuid, progress: JobProgress) {
        if let Some(job) = self.lock().get_mut(&job_id) {
            if job.status == JobStatus::Running {
                job.progress = progress;
            }
        }
    }

    /// Store a successful result. A cancelled job keeps its cancelled status.
    pub fn succeed(&self, job_id: Uuid, result: serde_json::Value) {
        if let Some(job) = self.lock().get_mut(&job_id) {
            if job.status == JobStatus::Running {
                // The last checkpoint comes before the last model call. The total
                // is only an estimate until rules run, and sometimes none do.
                job.progress.done += 1;
                job.progress.total = job.progress.done;
                job.result = Some(result);
                job.status = JobStatus::Succeeded;
            }
        }
    }

    pub fn fail(&self, job_id: Uuid, error: String) {
        if let Some(job) = self.lock().get_mut(&job_id) {
            if job.status == JobStatus::Running {
                job.error = Some(error);
                job.status = JobStatus::Failed;
            }
        }
    }

    /// Mark a job cancelled and signal the worker at its next checkpoint.
    pub fn cancel(&self, job_id: Uuid) -> Option<()> {
        let mut jobs = self.lock();
        let job = jobs.get_mut(&job_id)?;
        job.cancel.store(true, Ordering::Relaxed);
        if job.status == JobStatus::Running {
            job.status = JobStatus::Cancelled;
        }
        Some(())
    }

    pub fn view(&self, job_id: Uuid) -> Option<JobView> {
        self.prune();
        let mut jobs = self.lock();
        let job = jobs.get_mut(&job_id)?;
        job.last_seen = Instant::now();
        Some(JobView {
            job_id,
            status: job.status,
            progress: job.progress,
            result: job.result.clone(),
            error: job.error.clone(),
        })
    }

    /// Drop expired jobs and cancel running ones whose browser stopped polling.
    fn prune(&self) {
        let now = Instant::now();
        let mut jobs = self.lock();
        jobs.retain(|_, job| now.duration_since(job.created) < JOB_TTL);
        for job in jobs.values_mut() {
            if job.status == JobStatus::Running && now.duration_since(job.last_seen) >= IDLE_TIMEOUT
            {
                job.cancel.store(true, Ordering::Relaxed);
                job.status = JobStatus::Cancelled;
            }
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Uuid, Job>> {
        // A panic while holding the lock must not take the whole API down.
        self.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::{JobProgress, JobStore};

    #[test]
    fn a_finished_job_reports_the_calls_it_made() {
        let jobs = JobStore::new();
        let (id, _) = jobs.create();
        // Two clauses were typed and no rule applied to either.
        jobs.set_progress(
            id,
            JobProgress {
                done: 1,
                total: 4,
                ..JobProgress::default()
            },
        );
        jobs.succeed(id, serde_json::Value::Null);
        let progress = jobs.view(id).expect("job").progress;
        assert_eq!((progress.done, progress.total), (2, 2));
    }
}
