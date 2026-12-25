use std::{sync::Arc, time::Instant};

use clauseguard_docs::Pdfium;
use laya::QuestionSet;

use crate::{
    config::Config,
    documents::DocumentStore,
    inference::Inference,
    jobs::JobStore,
    local::{LocalBatchStore, LocalInference},
    playbook::Playbook,
};

#[derive(Clone)]
pub struct AppState {
    pub inference: Option<Arc<dyn Inference>>,
    pub playbook: Arc<Playbook>,
    pub questions: Arc<QuestionSet>,
    /// The single question of the clause-type step.
    pub type_questions: Arc<QuestionSet>,
    pub config: Arc<Config>,
    pub documents: Arc<DocumentStore>,
    /// Long analyses run off the request thread; the browser polls this table.
    pub jobs: Arc<JobStore>,
    /// Tokenizer/config for server-encode, browser-infer analysis.
    pub local: Option<Arc<LocalInference>>,
    /// Transient prepared batches for the browser forward pass.
    pub local_batches: Arc<LocalBatchStore>,
    /// Native Pdfium bindings. `None` keeps DOCX working when the DLL is
    /// missing; PDF routes then answer `503 pdf_unavailable`.
    pub pdfium: Option<Arc<Pdfium>>,
    pub model_error: Option<Arc<String>>,
    pub started: Instant,
}

impl AppState {
    pub fn model_loaded(&self) -> bool {
        self.inference.is_some()
    }
}
