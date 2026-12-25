//! Zero-GC async OpenAI-compatible HTTP and real-time WebSocket dual-engine
//! cascade Speech-to-Text gateway for Quraq.
//!
//! # Architecture
//!
//! - [`config`]: Parse-don't-validate configuration ([`config::ServeConfig`],
//!   [`config::CascadePolicy`], [`config::RedactedSecret`]).
//! - [`auth`]: Constant-time Bearer token middleware backed by `subtle::ConstantTimeEq`.
//! - [`backend`]: Dyn-compatible `AsrBackend` trait and OpenAI-compatible HTTP client
//!   ([`backend::HttpOpenAiBackend`]).
//! - [`cascade`]: Dual-engine cascade orchestrator (`Quraq-Stream-0.6B` draft +
//!   `Quraq-1.7B` flagship refinement) with confidence, code-switching, and repetition-loop
//!   escalation plus graceful fallback.
//! - [`vad`]: Stateful incremental 16 kHz mono PCM16 energy VAD and 44-byte RIFF/WAVE framing.
//! - [`metrics`]: Lock-free atomic Prometheus metrics registry.
//! - [`router`]: Axum HTTP (`/healthz`, `/readyz`, `/metrics`, `/v1/audio/transcriptions`)
//!   and WebSocket (`/v1/stream`) router with semaphore-bounded session concurrency.

pub mod auth;
pub mod backend;
pub mod cascade;
pub mod config;
pub mod error;
pub mod metrics;
pub mod router;
pub mod vad;

pub use auth::{WS_AUTH_SUBPROTOCOL, WS_BEARER_SUBPROTOCOL_PREFIX};
pub use backend::{
    AsrBackend, BoxFuture, HttpOpenAiBackend, MAX_BACKEND_ERROR_BYTES, MAX_BACKEND_RESPONSE_BYTES,
    TranscriptionRequest, TranscriptionResult, sanitize_filename,
};
pub use cascade::{
    CascadeMode, CascadeRouter, EscalationReason, ReadinessReport, SINGLE_TOKEN_MIN_REPEATS,
    detect_code_switching, detect_repetition_loop,
};
pub use config::{
    CascadePolicy, RedactedSecret, ServeConfig, ServeConfigInput, VadPolicy, validate_cors_origin,
};
pub use error::ServeError;
pub use metrics::{Metrics, MetricsSnapshot, WsSessionGuard};
pub use router::{AppState, build_router};
pub use vad::{StreamingVad, VadConfig, VadEvent, encode_pcm16_wav};
