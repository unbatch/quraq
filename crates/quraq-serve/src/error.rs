//! Error types and HTTP error response serialization for the Quraq gateway.

use axum::{
    Json,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Serialize;
use thiserror::Error;

/// Unified error type for `quraq-serve`.
#[derive(Debug, Error)]
pub enum ServeError {
    /// Invalid configuration detected during startup or validation.
    #[error("configuration error: {0}")]
    Config(String),

    /// Missing or invalid authentication credentials.
    #[error("missing or invalid bearer token")]
    Unauthorized,

    /// Malformed or invalid client request.
    #[error("bad request: {0}")]
    BadRequest(String),

    /// Request payload or streaming buffer exceeded configured limits.
    #[error("payload exceeds maximum allowed size of {max_bytes} bytes")]
    PayloadTooLarge {
        /// Configured upper limit in bytes.
        max_bytes: usize,
    },

    /// Gateway capacity saturated or required backend unavailable.
    #[error("service unavailable: {0}")]
    ServiceUnavailable(String),

    /// Upstream ASR backend timed out.
    #[error("backend `{backend}` timed out after {timeout_ms} ms")]
    BackendTimeout {
        /// Logical backend identifier.
        backend: String,
        /// Configured timeout duration in milliseconds.
        timeout_ms: u64,
    },

    /// Upstream ASR backend returned a non-success HTTP status.
    #[error("backend `{backend}` returned HTTP {status}: {detail}")]
    BackendHttp {
        /// Logical backend identifier.
        backend: String,
        /// Upstream HTTP status code.
        status: u16,
        /// Sanitized non-PII diagnostic detail.
        detail: String,
    },

    /// Network or transport failure communicating with an upstream ASR backend.
    #[error("backend `{backend}` transport error: {detail}")]
    BackendTransport {
        /// Logical backend identifier.
        backend: String,
        /// Sanitized non-PII diagnostic detail.
        detail: String,
    },

    /// Upstream ASR backend returned an unreadable or invalid JSON payload.
    #[error("backend `{backend}` response decode error: {detail}")]
    BackendDecode {
        /// Logical backend identifier.
        backend: String,
        /// Sanitized non-PII diagnostic detail.
        detail: String,
    },

    /// Unexpected internal gateway failure.
    #[error("internal gateway error: {0}")]
    Internal(String),
}

#[derive(Debug, Serialize)]
struct ErrorEnvelope<'a> {
    error: ErrorBody<'a>,
}

#[derive(Debug, Serialize)]
struct ErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    error_type: &'a str,
    code: &'a str,
}

impl ServeError {
    /// Returns the HTTP status code associated with this error.
    ///
    /// Propagates upstream client-side errors (`400`, `413`, `415`, `422`) directly instead
    /// of collapsing them into `502 Bad Gateway`.
    #[must_use]
    pub const fn status_code(&self) -> StatusCode {
        match self {
            Self::Config(_) | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::PayloadTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            Self::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::BackendTimeout { .. } => StatusCode::GATEWAY_TIMEOUT,
            Self::BackendHttp { status, .. } => match *status {
                400 => StatusCode::BAD_REQUEST,
                413 => StatusCode::PAYLOAD_TOO_LARGE,
                415 => StatusCode::UNSUPPORTED_MEDIA_TYPE,
                422 => StatusCode::UNPROCESSABLE_ENTITY,
                _ => StatusCode::BAD_GATEWAY,
            },
            Self::BackendTransport { .. } | Self::BackendDecode { .. } => StatusCode::BAD_GATEWAY,
        }
    }

    /// Returns whether this error represents a transient or server-side upstream failure
    /// eligible for graceful fallback to the stream draft.
    ///
    /// Upstream `4xx` client/misconfiguration responses (such as `400`, `401`, `403`, `404`,
    /// `413`, `415`, `422`) are **not** eligible and are surfaced directly.
    #[must_use]
    pub const fn is_transient_for_fallback(&self) -> bool {
        match self {
            Self::BackendTimeout { .. }
            | Self::BackendTransport { .. }
            | Self::BackendDecode { .. }
            | Self::ServiceUnavailable(_) => true,
            Self::BackendHttp { status, .. } => *status >= 500 || *status == 408 || *status == 429,
            Self::Config(_)
            | Self::Unauthorized
            | Self::BadRequest(_)
            | Self::PayloadTooLarge { .. }
            | Self::Internal(_) => false,
        }
    }

    /// Returns a stable machine-readable error code for JSON and WebSocket events.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::Config(_) => "configuration_error",
            Self::Unauthorized => "unauthorized",
            Self::BadRequest(_) => "bad_request",
            Self::PayloadTooLarge { .. } => "payload_too_large",
            Self::ServiceUnavailable(_) => "service_unavailable",
            Self::BackendTimeout { .. } => "backend_timeout",
            Self::BackendHttp { .. } => "backend_http_error",
            Self::BackendTransport { .. } => "backend_transport_error",
            Self::BackendDecode { .. } => "backend_decode_error",
            Self::Internal(_) => "internal_error",
        }
    }

    /// Returns the OpenAI-compatible error category string.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::Unauthorized => "authentication_error",
            Self::BadRequest(_) | Self::PayloadTooLarge { .. } => "invalid_request_error",
            Self::BackendHttp { status, .. } if matches!(*status, 400 | 413 | 415 | 422) => {
                "invalid_request_error"
            }
            Self::ServiceUnavailable(_) => "capacity_error",
            Self::BackendTimeout { .. }
            | Self::BackendHttp { .. }
            | Self::BackendTransport { .. }
            | Self::BackendDecode { .. } => "upstream_error",
            Self::Config(_) | Self::Internal(_) => "server_error",
        }
    }
}

impl IntoResponse for ServeError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let message = self.to_string();
        let body = ErrorEnvelope {
            error: ErrorBody {
                message: &message,
                error_type: self.error_type(),
                code: self.error_code(),
            },
        };
        let mut response = (status, Json(body)).into_response();
        if matches!(self, Self::Unauthorized) {
            response
                .headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        response
    }
}
