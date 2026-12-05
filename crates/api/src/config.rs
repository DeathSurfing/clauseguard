use std::{
    env,
    net::SocketAddr,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use clauseguard_docs::Pdfium;

/// Which inference backend startup should wire into [`AppState`](crate::state::AppState).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceBackend {
    /// The exported Laya ONNX checkpoint, loaded from `MODEL_DIR`.
    Laya,
    /// A deterministic in-process backend for tests and local smoke runs.
    Fake,
}

impl InferenceBackend {
    fn from_env() -> Result<Self> {
        let value = env::var("MODEL_BACKEND").unwrap_or_else(|_| "laya".to_string());
        match value.trim().to_ascii_lowercase().as_str() {
            "laya" => Ok(Self::Laya),
            "fake" => Ok(Self::Fake),
            other => anyhow::bail!("MODEL_BACKEND must be 'laya' or 'fake'; got '{other}'"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: SocketAddr,
    pub inference_backend: InferenceBackend,
    pub model_dir: PathBuf,
    /// Name reported by inference and shown in the client, e.g. "Laya base".
    pub model_label: String,
    /// Laya checkpoint family: multilingual, english, or typed-decisions.
    pub model_checkpoint: String,
    pub playbook_path: PathBuf,
    pub model_required: bool,
    pub device: String,
    pub engine_threads: Option<u32>,
    pub max_clauses: usize,
    pub max_clause_chars: usize,
    pub max_body_bytes: usize,
    pub max_upload_bytes: usize,
    /// Native Pdfium library. `None` disables PDF support and leaves DOCX
    /// working.
    pub pdfium_library_path: Option<PathBuf>,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let bind_addr = env::var("BIND_ADDR")
            .unwrap_or_else(|_| "0.0.0.0:8080".to_string())
            .parse()
            .context("BIND_ADDR must be a socket address such as 0.0.0.0:8080")?;

        let model_dir = PathBuf::from(
            env::var("MODEL_DIR").unwrap_or_else(|_| "/models/clauseguard-laya-indic".into()),
        );
        let playbook_path = PathBuf::from(
            env::var("PLAYBOOK_PATH").unwrap_or_else(|_| "playbooks/indic_legal.yaml".to_string()),
        );

        if !playbook_path.is_file() {
            anyhow::bail!(
                "PLAYBOOK_PATH does not point to a file: {}",
                playbook_path.display()
            );
        }

        Ok(Self {
            bind_addr,
            inference_backend: InferenceBackend::from_env()?,
            model_dir,
            model_label: env::var("MODEL_LABEL").unwrap_or_else(|_| "laya-rl-agent".to_string()),
            model_checkpoint: env::var("MODEL_CHECKPOINT")
                .unwrap_or_else(|_| "multilingual".to_string())
                .trim()
                .to_ascii_lowercase(),
            playbook_path,
            model_required: env_bool("MODEL_REQUIRED", true),
            device: env::var("DEVICE")
                .unwrap_or_else(|_| "cpu".to_string())
                .to_ascii_lowercase(),
            engine_threads: env_u32("ENGINE_THREADS")?,
            max_clauses: env_usize("MAX_CLAUSES", 200)?,
            max_clause_chars: env_usize("MAX_CLAUSE_CHARS", 12_000)?,
            max_body_bytes: env_usize("MAX_BODY_BYTES", 5 * 1024 * 1024)?,
            max_upload_bytes: env_usize("MAX_UPLOAD_BYTES", 25 * 1024 * 1024)?,
            pdfium_library_path: pdfium_library_path(),
        })
    }

    pub fn model_dir_display(&self) -> String {
        display_path(&self.model_dir)
    }
}

/// `PDFIUM_LIBRARY_PATH` when it is set, otherwise the vendored library for
/// this platform when it exists.
fn pdfium_library_path() -> Option<PathBuf> {
    if let Some(path) = env::var_os("PDFIUM_LIBRARY_PATH") {
        return Some(PathBuf::from(path));
    }
    let directory = if cfg!(windows) {
        Path::new("vendor")
            .join("pdfium")
            .join("win-x64")
            .join("bin")
    } else if cfg!(target_os = "macos") {
        Path::new("vendor")
            .join("pdfium")
            .join("mac-x64")
            .join("lib")
    } else {
        Path::new("vendor")
            .join("pdfium")
            .join("linux-x64")
            .join("lib")
    };
    let candidate = Pdfium::pdfium_platform_library_name_at_path(&directory);
    candidate.is_file().then_some(candidate)
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn env_bool(name: &str, default: bool) -> bool {
    match env::var(name) {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => default,
    }
}

fn env_u32(name: &str) -> Result<Option<u32>> {
    match env::var(name) {
        Ok(value) if !value.trim().is_empty() => value
            .parse()
            .with_context(|| format!("{name} must be an unsigned integer"))
            .map(Some),
        _ => Ok(None),
    }
}

fn env_usize(name: &str, default: usize) -> Result<usize> {
    match env::var(name) {
        Ok(value) if !value.trim().is_empty() => value
            .parse()
            .with_context(|| format!("{name} must be an unsigned integer")),
        _ => Ok(default),
    }
}
