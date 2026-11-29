use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize, thiserror::Error)]
#[error("{message}")]
#[serde(rename_all = "camelCase")]
pub struct ServiceError {
    pub code: String,
    pub message: String,
}

pub type Result<T> = std::result::Result<T, ServiceError>;

impl ServiceError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new("invalidRequest", message)
    }
    pub fn setup(message: impl Into<String>) -> Self {
        Self::new("setupRequired", message)
    }
    pub fn source_deletion_pending() -> Self {
        Self::new(
            "sourceDeletionPending",
            "This source ID is reserved. Retry after the deletion publishes",
        )
    }
    pub fn cloud_deletion_pending() -> Self {
        Self::new(
            "cloudDeletionPending",
            "Cloud embeddings are required to publish a pending source deletion. Retry after it publishes",
        )
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new("serviceUnavailable", message)
    }
}

impl IntoResponse for ServiceError {
    fn into_response(self) -> Response {
        let status = match self.code.as_str() {
            "invalidRequest" | "invalidScope" => StatusCode::BAD_REQUEST,
            "unauthorized" => StatusCode::UNAUTHORIZED,
            "notFound" => StatusCode::NOT_FOUND,
            "sessionExpired" => StatusCode::GONE,
            "policyChanged" | "conflict" | "sourceDeletionPending" | "cloudDeletionPending" => {
                StatusCode::CONFLICT
            }
            "busy" => StatusCode::TOO_MANY_REQUESTS,
            "setupRequired" => StatusCode::PRECONDITION_FAILED,
            _ => StatusCode::SERVICE_UNAVAILABLE,
        };
        (status, Json(serde_json::json!({"error": self}))).into_response()
    }
}

impl From<std::io::Error> for ServiceError {
    fn from(error: std::io::Error) -> Self {
        Self::internal(error.to_string())
    }
}
impl From<serde_json::Error> for ServiceError {
    fn from(error: serde_json::Error) -> Self {
        Self::invalid(error.to_string())
    }
}
