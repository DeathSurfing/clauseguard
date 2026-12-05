use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;
use thiserror::Error;

use crate::{
    audit::{AuditRequest, AuditResponse},
    state::AppState,
};

#[derive(Debug, Error)]
pub enum ApiError {
    #[error("{0}")]
    BadRequest(String),
    /// A failure that carries its own status and machine-readable code, used by
    /// the document routes so clients can branch on the code, not the message.
    #[error("{message}")]
    Coded {
        status: StatusCode,
        code: &'static str,
        message: String,
    },
    #[error("{0}")]
    ServiceUnavailable(String),
    #[error("{0}")]
    Internal(String),
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::BadRequest(message.into())
    }

    pub fn coded(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self::Coded {
            status,
            code,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::coded(StatusCode::NOT_FOUND, "not_found", message)
    }

    pub fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self::coded(StatusCode::CONFLICT, code, message)
    }

    pub fn invalid(code: &'static str, message: impl Into<String>) -> Self {
        Self::coded(StatusCode::BAD_REQUEST, code, message)
    }

    pub fn service_unavailable(message: impl Into<String>) -> Self {
        Self::ServiceUnavailable(message.into())
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::Internal(message.into())
    }

    /// A job worker uses this to distinguish a user cancellation from a real
    /// failure; a cancelled job keeps its cancelled status.
    pub fn is_cancelled(&self) -> bool {
        self.code() == "cancelled"
    }

    fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::Coded { status, .. } => *status,
            Self::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Self::BadRequest(_) => "bad_request",
            Self::Coded { code, .. } => code,
            Self::ServiceUnavailable(_) => "model_not_ready",
            Self::Internal(_) => "internal_error",
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        let body = Json(serde_json::json!({
            "error": self.code(),
            "message": self.to_string(),
        }));
        (status, body).into_response()
    }
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub model_loaded: bool,
    pub model_dir: String,
    pub model_error: Option<String>,
    pub playbook_version: u32,
    pub rules: usize,
    pub uptime_seconds: u64,
}

pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(health_body(&state))
}

pub async fn ready(State(state): State<AppState>) -> Response {
    let body = health_body(&state);
    if body.model_loaded {
        (StatusCode::OK, Json(body)).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
    }
}

pub async fn rules(State(state): State<AppState>) -> Json<crate::playbook::Playbook> {
    Json(state.playbook.as_ref().clone())
}

pub async fn audit(
    State(state): State<AppState>,
    Json(request): Json<AuditRequest>,
) -> Result<Json<AuditResponse>, ApiError> {
    let task_state = state.clone();
    let response = tokio::task::spawn_blocking(move || crate::audit::run(&task_state, request))
        .await
        .map_err(|error| ApiError::internal(format!("inference task failed: {error}")))??;
    Ok(Json(response))
}

fn health_body(state: &AppState) -> HealthResponse {
    HealthResponse {
        status: if state.model_loaded() {
            "ok"
        } else {
            "degraded"
        },
        model_loaded: state.model_loaded(),
        model_dir: state.config.model_dir_display(),
        model_error: state.model_error.as_ref().map(|error| error.to_string()),
        playbook_version: state.playbook.version,
        rules: state.playbook.rules.len(),
        uptime_seconds: state.started.elapsed().as_secs(),
    }
}
