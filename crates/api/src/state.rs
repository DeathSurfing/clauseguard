use std::{sync::Arc, time::Instant};

use laya::{LayaEngine, QuestionSet};

use crate::{config::Config, playbook::Playbook};

#[derive(Clone)]
pub struct AppState {
    pub engine: Option<Arc<LayaEngine>>,
    pub playbook: Arc<Playbook>,
    pub questions: Arc<QuestionSet>,
    pub config: Arc<Config>,
    pub model_error: Option<Arc<String>>,
    pub started: Instant,
}

impl AppState {
    pub fn model_loaded(&self) -> bool {
        self.engine.is_some()
    }
}
