pub mod analyze;
pub mod api;
pub mod audit;
pub mod clause_type;
pub mod config;
pub mod documents;
pub mod extract;
pub mod inference;
pub mod jobs;
pub mod local;
pub mod playbook;
pub mod segment;
pub mod state;

use std::{sync::Arc, time::Instant};

use anyhow::{Context, Result};
use axum::{
    extract::DefaultBodyLimit,
    routing::{get, patch, post},
    Router,
};
use clauseguard_docs::Pdfium;
use laya::{LayaCheckpoint, LayaEngine, LayaExecutionProvider, LayaOptions};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use crate::{
    config::{Config, InferenceBackend},
    documents::DocumentStore,
    inference::{FakeInference, Inference, LayaInference},
    jobs::JobStore,
    local::{LocalBatchStore, LocalInference},
    playbook::Playbook,
    state::AppState,
};

/// Build the HTTP app from fully constructed state. Startup and tests share
/// this factory so a test exercises the routes the binary serves.
pub fn build_app(state: AppState) -> Router {
    let max_body_bytes = state.config.max_body_bytes;
    let max_upload_bytes = state.config.max_upload_bytes;

    // JSON bodies keep the smaller limit; uploads get their own route-scoped
    // limit so a 25 MB DOCX does not widen what a JSON endpoint accepts.
    let json_routes = Router::new()
        .route("/v1/audit", post(api::audit))
        .route(
            "/v1/documents/{id}/audit",
            post(documents::routes::start_audit),
        )
        .route(
            "/v1/documents/{id}/clauses/{clause_id}/resolve",
            post(documents::routes::resolve),
        )
        .route(
            "/v1/findings/{id}",
            patch(documents::routes::update_finding),
        )
        .layer(DefaultBodyLimit::max(max_body_bytes));

    let upload_routes = Router::new().route(
        "/v1/documents",
        post(documents::routes::upload)
            .get(documents::routes::list)
            .layer(DefaultBodyLimit::max(max_upload_bytes)),
    );

    // Stateless calls carry the DOCX or PDF in the body on every request, so
    // they need the upload limit and write nothing to the store.
    let stateless_routes = Router::new()
        .route("/v1/analyze/jobs", post(analyze::analyze_start))
        .route(
            "/v1/analyze/jobs/{job_id}",
            get(analyze::analyze_job).delete(analyze::analyze_cancel),
        )
        .route("/v1/analyze/local/prepare", post(local::prepare))
        .route("/v1/analyze/local/route", post(local::route))
        .route("/v1/analyze/local/complete", post(local::complete))
        .route("/v1/analyze", post(analyze::analyze))
        .route("/v1/export.docx", post(analyze::export_docx))
        .route("/v1/export.pdf", post(analyze::export_pdf))
        .layer(DefaultBodyLimit::max(max_upload_bytes));

    Router::new()
        .route("/health", get(api::health))
        .route("/ready", get(api::ready))
        .route("/v1/rules", get(api::rules))
        .route(
            "/v1/documents/{id}",
            get(documents::routes::get_document).delete(documents::routes::delete_document),
        )
        .route(
            "/v1/documents/{id}/findings",
            get(documents::routes::findings),
        )
        .route("/v1/jobs/{id}", get(documents::routes::job))
        .route(
            "/v1/documents/{id}/export.docx",
            get(documents::routes::export_docx),
        )
        .merge(json_routes)
        .merge(upload_routes)
        .merge(stateless_routes)
        .with_state(state)
}

/// Load configuration and the playbook, wire the configured inference backend,
/// and serve until a shutdown signal arrives.
pub async fn run() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("clauseguard_runner=info,tower_http=info")),
        )
        .init();

    let config = Config::from_env().context("load configuration")?;
    let playbook = Playbook::load(&config.playbook_path).context("load playbook")?;
    let questions = playbook
        .build_questions()
        .context("build typed-decision questions")?;
    let type_questions = playbook
        .build_type_questions()
        .context("build clause-type question")?;

    let (inference, model_error) = match config.inference_backend {
        InferenceBackend::Fake => {
            info!("MODEL_BACKEND=fake: serving deterministic fake inference");
            (
                Some(Arc::new(FakeInference::new()) as Arc<dyn Inference>),
                None,
            )
        }
        InferenceBackend::Laya => match load_engine(&config) {
            Ok(engine) => {
                let inference = LayaInference::new(
                    engine,
                    playbook.output_contract.clone(),
                    config.model_label.clone(),
                );
                (Some(Arc::new(inference) as Arc<dyn Inference>), None)
            }
            Err(error) if config.model_required => {
                return Err(error).context(
                    "the model could not be loaded and MODEL_REQUIRED is true; set \
                     MODEL_REQUIRED=false to start in degraded mode",
                );
            }
            Err(error) => {
                warn!(%error, "starting without a model because MODEL_REQUIRED is false");
                (None, Some(Arc::new(error.to_string())))
            }
        },
    };

    let bind_addr = config.bind_addr;
    let pdfium = load_pdfium(config.pdfium_library_path.as_deref());
    let local = if config.inference_backend == InferenceBackend::Laya {
        match LocalInference::load(&config.model_dir) {
            Ok(local) => {
                info!("on-device encode/decode ready");
                Some(Arc::new(local))
            }
            Err(error) => {
                warn!(%error, "on-device analysis disabled");
                None
            }
        }
    } else {
        None
    };
    let state = AppState {
        inference,
        playbook: Arc::new(playbook),
        questions: Arc::new(questions),
        type_questions: Arc::new(type_questions),
        config: Arc::new(config),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(JobStore::new()),
        local,
        local_batches: Arc::new(LocalBatchStore::new()),
        pdfium,
        model_error,
        started: Instant::now(),
    };
    let app = build_app(state);

    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("bind {bind_addr}"))?;
    info!(%bind_addr, "ClauseGuard model runner listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("serve HTTP")?;
    Ok(())
}

/// Bind the native Pdfium library at startup.
///
/// A missing path or a failed bind only disables PDF support. DOCX routes keep
/// working and PDF analysis answers `503 pdf_unavailable`.
fn load_pdfium(path: Option<&std::path::Path>) -> Option<Arc<Pdfium>> {
    let Some(path) = path else {
        warn!(
            "PDFIUM_LIBRARY_PATH is not set and no vendored pdfium was found; \
             PDF support is disabled"
        );
        return None;
    };
    match Pdfium::bind_to_library(path) {
        Ok(bindings) => {
            info!(library = %path.display(), "pdfium loaded");
            Some(Arc::new(Pdfium::new(bindings)))
        }
        Err(error) => {
            warn!(%error, library = %path.display(), "failed to bind pdfium; PDF support is disabled");
            None
        }
    }
}

fn load_engine(config: &Config) -> Result<Arc<LayaEngine>> {
    if !config.model_dir.is_dir() {
        anyhow::bail!(
            "MODEL_DIR does not point to a directory: {}",
            config.model_dir.display()
        );
    }
    crate::inference::validate_tokenizer_file(&config.model_dir)?;

    let execution_provider = match config.device.as_str() {
        "cuda" | "gpu" => LayaExecutionProvider::Cuda,
        "directml" => LayaExecutionProvider::DirectMl,
        "cpu" => LayaExecutionProvider::Cpu,
        other => {
            anyhow::bail!("DEVICE must be cpu, cuda, or directml; got '{other}'");
        }
    };

    let options = LayaOptions {
        model_directory: Some(config.model_dir.clone()),
        checkpoint: checkpoint_from_config(config)?,
        execution_provider,
        intra_op_threads: config.engine_threads,
        allow_download: false,
        ..LayaOptions::default()
    };

    let engine = LayaEngine::create(options).with_context(|| {
        format!(
            "load ONNX checkpoint from {} (expected model.onnx + model.onnx.data, or \
             encoder.onnx + head.onnx, plus rl_agent_config.json and tokenizer/)",
            config.model_dir.display()
        )
    })?;

    info!(
        model_dir = %config.model_dir.display(),
        checkpoint = %config.model_checkpoint,
        label = %config.model_label,
        "model loaded"
    );
    Ok(Arc::new(engine))
}

fn checkpoint_from_config(config: &Config) -> Result<LayaCheckpoint> {
    match config.model_checkpoint.as_str() {
        "multilingual" => Ok(LayaCheckpoint::Multilingual),
        "english" => Ok(LayaCheckpoint::English),
        "typed-decisions" | "typed_decisions" => Ok(LayaCheckpoint::TypedDecisions),
        other => anyhow::bail!(
            "MODEL_CHECKPOINT must be multilingual, english, or typed-decisions; got '{other}'"
        ),
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            error!(%error, "failed to install Ctrl-C handler");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(error) => error!(%error, "failed to install SIGTERM handler"),
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("shutdown signal received");
}
