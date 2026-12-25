//! Axum HTTP and WebSocket router for the Quraq ASR gateway.

use std::collections::VecDeque;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json, Router,
    extract::{
        DefaultBodyLimit, Multipart, Request, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bytes::Bytes;
use serde::{Deserialize, Deserializer, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::auth::{
    WS_AUTH_SUBPROTOCOL, offers_ws_subprotocol, require_bearer_auth, require_metrics_auth,
    require_ws_bearer_auth,
};
use crate::backend::{AsrBackend, TranscriptionRequest, TranscriptionResult, sanitize_filename};
use crate::cascade::{CascadeMode, CascadeRouter};
use crate::config::{HARD_MAX_UPLOAD_BYTES, ServeConfig};
use crate::error::ServeError;
use crate::metrics::{Metrics, WsSessionGuard};
use crate::vad::{CHANNELS, SAMPLE_RATE_HZ, StreamingVad, VadConfig, VadEvent, encode_pcm16_wav};

/// Maximum accepted byte length for the `language` metadata field.
pub const MAX_LANGUAGE_BYTES: usize = 32;

/// Maximum accepted byte length for the `model` metadata field.
pub const MAX_MODEL_BYTES: usize = 256;

/// Maximum accepted byte length for `response_format`, `cascade_mode`, and boolean fields.
pub const MAX_MODE_FORMAT_BYTES: usize = 64;

/// Maximum accepted byte length for the `prompt` metadata field (16 KiB).
pub const MAX_PROMPT_BYTES: usize = 16 * 1024;

/// Maximum accepted byte length for a WebSocket JSON control message (32 KiB).
pub const MAX_WS_CONTROL_BYTES: usize = 32 * 1024;

/// Maximum queued finalized utterances awaiting sequential upstream transcription per WS session.
const MAX_PENDING_WS_FINALS: usize = 8;

const WS_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);
const WS_SEND_TIMEOUT: Duration = Duration::from_secs(5);

/// Shared gateway application state held inside `Arc<AppState>`.
pub struct AppState {
    config: ServeConfig,
    cascade: CascadeRouter,
    metrics: Arc<Metrics>,
    ws_semaphore: Arc<Semaphore>,
    shutdown: CancellationToken,
}

impl AppState {
    /// Creates a new [`AppState`] wiring backends, cascade router, metrics, and WebSocket concurrency semaphore.
    #[must_use]
    pub fn new(
        config: ServeConfig,
        stream_backend: Arc<dyn AsrBackend>,
        flagship_backend: Option<Arc<dyn AsrBackend>>,
        shutdown: CancellationToken,
    ) -> Self {
        let metrics = Arc::new(Metrics::new());
        let ws_semaphore = Arc::new(Semaphore::new(config.max_ws_sessions()));
        let cascade = CascadeRouter::new(
            stream_backend,
            flagship_backend,
            config.cascade().clone(),
            config.graceful_fallback(),
            Arc::clone(&metrics),
        );
        Self {
            config,
            cascade,
            metrics,
            ws_semaphore,
            shutdown,
        }
    }

    /// Returns the validated gateway configuration.
    #[must_use]
    pub const fn config(&self) -> &ServeConfig {
        &self.config
    }

    /// Returns the dual-engine cascade router.
    #[must_use]
    pub const fn cascade(&self) -> &CascadeRouter {
        &self.cascade
    }

    /// Returns the Prometheus metrics registry.
    #[must_use]
    pub const fn metrics(&self) -> &Arc<Metrics> {
        &self.metrics
    }

    /// Returns the semaphore enforcing `max_ws_sessions`.
    #[must_use]
    pub const fn ws_semaphore(&self) -> &Arc<Semaphore> {
        &self.ws_semaphore
    }

    /// Returns the shutdown cancellation token.
    #[must_use]
    pub const fn shutdown(&self) -> &CancellationToken {
        &self.shutdown
    }
}

/// Builds the complete Axum router with opt-in CORS, health probes, metrics,
/// OpenAI-compatible HTTP transcription, and WebSocket streaming endpoints.
pub fn build_router(state: Arc<AppState>) -> Router {
    let max_upload_bytes = state.config().max_upload_bytes();

    let public_routes = Router::new()
        .route("/healthz", get(healthz_handler))
        .route("/readyz", get(readyz_handler));

    let metrics_route = Router::new().route("/metrics", get(metrics_handler)).layer(
        middleware::from_fn_with_state(Arc::clone(&state), require_metrics_auth),
    );

    let transcription_route = Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions_handler))
        .layer(DefaultBodyLimit::max(max_upload_bytes))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_bearer_auth,
        ));

    let stream_route = Router::new()
        .route("/v1/stream", get(stream_ws_handler))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_ws_bearer_auth,
        ));

    public_routes
        .merge(metrics_route)
        .merge(transcription_route)
        .merge(stream_route)
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            cors_middleware,
        ))
        .with_state(state)
}

async fn cors_middleware(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let allowed = state.config().cors_origins();
    if allowed.is_empty() {
        return next.run(request).await;
    }

    let mut origin_iter = request.headers().get_all(header::ORIGIN).iter();
    let matched_origin = match (origin_iter.next(), origin_iter.next()) {
        (Some(single), None) => single
            .to_str()
            .ok()
            .and_then(|origin| allowed.iter().find(|o| o.as_str() == origin))
            .and_then(|origin| HeaderValue::from_str(origin).ok()),
        _ => None,
    };

    if request.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(resp.headers_mut(), matched_origin.as_ref());
        return resp;
    }

    let mut resp = next.run(request).await;
    apply_cors_headers(resp.headers_mut(), matched_origin.as_ref());
    resp
}

fn apply_cors_headers(headers: &mut HeaderMap, matched_origin: Option<&HeaderValue>) {
    headers.append(header::VARY, HeaderValue::from_static("Origin"));
    if let Some(origin) = matched_origin {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("Authorization, Content-Type"),
        );
    }
}

#[derive(Serialize)]
struct HealthResponse<'a> {
    status: &'a str,
}

#[derive(Serialize)]
struct ReadyResponse<'a> {
    status: &'a str,
    stream: bool,
    flagship: Option<bool>,
}

async fn healthz_handler() -> impl IntoResponse {
    (StatusCode::OK, Json(HealthResponse { status: "ok" }))
}

async fn readyz_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let report = state.cascade().readiness().await;
    let (status, label) = if report.ready {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not_ready")
    };
    (
        status,
        Json(ReadyResponse {
            status: label,
            stream: report.stream,
            flagship: report.flagship,
        }),
    )
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Response {
    let body = state.metrics().render_prometheus();
    let mut response = (StatusCode::OK, body).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    response
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ResponseFormat {
    #[default]
    Json,
    Text,
    VerboseJson,
}

impl FromStr for ResponseFormat {
    type Err = ServeError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            _ => Err(ServeError::BadRequest(
                "invalid response_format; expected one of: json, text, verbose_json".to_owned(),
            )),
        }
    }
}

fn parse_strict_bool(field_name: &str, value: &str) -> Result<bool, ServeError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(ServeError::BadRequest(format!(
            "invalid {field_name}; expected boolean (true/false/1/0/yes/no/on/off)"
        ))),
    }
}

#[derive(Serialize)]
struct SimpleTranscriptionResponse {
    text: String,
}

#[derive(Serialize)]
struct VerboseTranscriptionResponse {
    task: &'static str,
    language: Option<String>,
    text: String,
    confidence: Option<f32>,
    engine: String,
    escalated: bool,
    fallback_used: bool,
    duration_ms: u64,
}

struct ParsedTranscriptionForm {
    request: TranscriptionRequest,
    response_format: ResponseFormat,
    cascade_mode: CascadeMode,
}

async fn transcriptions_handler(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> Result<Response, ServeError> {
    let parsed = parse_transcription_multipart(multipart, state.config()).await?;
    // Uploads escalate only when the draft looks unreliable; `always_refine_final` is for
    // finished phrases of a live WebSocket session.
    let result = state
        .cascade()
        .transcribe(parsed.request, parsed.cascade_mode, false)
        .await?;
    Ok(render_transcription_response(
        result,
        parsed.response_format,
    ))
}

#[derive(Default)]
struct FormAccumulator {
    audio_bytes: Option<Bytes>,
    filename: Option<String>,
    content_type: Option<String>,
    model: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    clean_speech: Option<bool>,
    response_format: ResponseFormat,
    cascade_mode: Option<CascadeMode>,
}

async fn parse_transcription_multipart(
    mut multipart: Multipart,
    config: &ServeConfig,
) -> Result<ParsedTranscriptionForm, ServeError> {
    let max_bytes = config.max_upload_bytes();
    let mut acc = FormAccumulator::default();

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| map_multipart_error(&err, max_bytes))?
    {
        let Some(field_name) = field.name().map(ToOwned::to_owned) else {
            continue;
        };
        apply_multipart_field(&mut acc, &field_name, field, max_bytes).await?;
    }

    let Some(audio) = acc.audio_bytes else {
        return Err(ServeError::BadRequest(
            "multipart form must include a `file` field".to_owned(),
        ));
    };
    if audio.is_empty() {
        return Err(ServeError::BadRequest(
            "uploaded audio `file` must not be empty".to_owned(),
        ));
    }

    // OpenAI SDK compatibility: when `cascade_mode` is omitted, infer route from `model`.
    let cascade_mode = acc
        .cascade_mode
        .unwrap_or_else(|| match acc.model.as_deref() {
            Some(m) if m == config.stream_model_name() => CascadeMode::Stream,
            Some(m) if m == config.flagship_model_name() => CascadeMode::Flagship,
            _ => CascadeMode::Auto,
        });

    Ok(ParsedTranscriptionForm {
        request: TranscriptionRequest {
            audio_bytes: audio,
            filename: acc.filename.unwrap_or_else(|| "audio.wav".to_owned()),
            content_type: acc
                .content_type
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            language: acc.language,
            prompt: acc.prompt,
            clean_speech: acc.clean_speech.unwrap_or_else(|| config.clean_speech()),
        },
        response_format: acc.response_format,
        cascade_mode,
    })
}

async fn apply_multipart_field(
    acc: &mut FormAccumulator,
    field_name: &str,
    field: axum::extract::multipart::Field<'_>,
    max_bytes: usize,
) -> Result<(), ServeError> {
    match field_name {
        "file" => {
            let (data, parsed_name, parsed_ct) = read_file_field(field, max_bytes).await?;
            if let Some(name) = parsed_name {
                acc.filename = Some(name);
            }
            if let Some(ct) = parsed_ct {
                acc.content_type = Some(ct);
            }
            acc.audio_bytes = Some(data);
        }
        "model" => {
            let model = read_bounded_text_field(field, max_bytes, "model", MAX_MODEL_BYTES).await?;
            let trimmed = model.trim();
            reject_control_chars("model", trimmed)?;
            if !trimmed.is_empty() {
                acc.model = Some(trimmed.to_owned());
            }
        }
        "language" => {
            let value =
                read_bounded_text_field(field, max_bytes, "language", MAX_LANGUAGE_BYTES).await?;
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                reject_control_chars("language", trimmed)?;
                acc.language = Some(trimmed.to_owned());
            }
        }
        "prompt" => {
            let value =
                read_bounded_text_field(field, max_bytes, "prompt", MAX_PROMPT_BYTES).await?;
            reject_nul_bytes("prompt", &value)?;
            if !value.is_empty() {
                acc.prompt = Some(value);
            }
        }
        "clean_speech" => {
            let value =
                read_bounded_text_field(field, max_bytes, "clean_speech", MAX_MODE_FORMAT_BYTES)
                    .await?;
            acc.clean_speech = Some(parse_strict_bool("clean_speech", &value)?);
        }
        "response_format" => {
            acc.response_format =
                read_bounded_text_field(field, max_bytes, "response_format", MAX_MODE_FORMAT_BYTES)
                    .await?
                    .parse()?;
        }
        "cascade_mode" => {
            acc.cascade_mode = Some(
                read_bounded_text_field(field, max_bytes, "cascade_mode", MAX_MODE_FORMAT_BYTES)
                    .await?
                    .parse()?,
            );
        }
        _ => {
            let _ = field
                .bytes()
                .await
                .map_err(|err| map_multipart_error(&err, max_bytes))?;
        }
    }
    Ok(())
}

async fn read_file_field(
    field: axum::extract::multipart::Field<'_>,
    max_bytes: usize,
) -> Result<(Bytes, Option<String>, Option<String>), ServeError> {
    let filename = field.file_name().map(sanitize_filename);
    let content_type = field
        .content_type()
        .filter(|ct| !ct.trim().is_empty())
        .map(ToOwned::to_owned);
    let data = field
        .bytes()
        .await
        .map_err(|err| map_multipart_error(&err, max_bytes))?;
    if data.len() > max_bytes {
        return Err(ServeError::PayloadTooLarge { max_bytes });
    }
    Ok((data, filename, content_type))
}

async fn read_bounded_text_field(
    field: axum::extract::multipart::Field<'_>,
    max_upload_bytes: usize,
    field_name: &str,
    field_limit: usize,
) -> Result<String, ServeError> {
    let value = field
        .text()
        .await
        .map_err(|err| map_multipart_error(&err, max_upload_bytes))?;
    if value.len() > field_limit {
        return Err(ServeError::BadRequest(format!(
            "{field_name} field exceeds maximum length of {field_limit} bytes"
        )));
    }
    Ok(value)
}

fn reject_control_chars(field_name: &str, value: &str) -> Result<(), ServeError> {
    if value.chars().any(char::is_control) {
        return Err(ServeError::BadRequest(format!(
            "{field_name} field must not contain control characters"
        )));
    }
    Ok(())
}

fn reject_nul_bytes(field_name: &str, value: &str) -> Result<(), ServeError> {
    if value.contains('\0') {
        return Err(ServeError::BadRequest(format!(
            "{field_name} field must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn map_multipart_error(
    err: &axum::extract::multipart::MultipartError,
    max_bytes: usize,
) -> ServeError {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
        ServeError::PayloadTooLarge { max_bytes }
    } else {
        ServeError::BadRequest("invalid multipart payload".to_owned())
    }
}

fn render_transcription_response(result: TranscriptionResult, format: ResponseFormat) -> Response {
    match format {
        ResponseFormat::Json => (
            StatusCode::OK,
            Json(SimpleTranscriptionResponse { text: result.text }),
        )
            .into_response(),
        ResponseFormat::Text => {
            let mut resp = (StatusCode::OK, result.text).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            );
            resp
        }
        ResponseFormat::VerboseJson => (
            StatusCode::OK,
            Json(VerboseTranscriptionResponse {
                task: "transcribe",
                language: result.language,
                text: result.text,
                confidence: result.confidence,
                engine: result.engine,
                escalated: result.escalated,
                fallback_used: result.fallback_used,
                duration_ms: result.duration_ms,
            }),
        )
            .into_response(),
    }
}

/// Three-state JSON patch field distinguishing absent (`Unchanged`), explicit `null` (`Clear`),
/// and a provided value (`Set(T)`).
#[derive(Debug, Default)]
enum FieldPatch<T> {
    #[default]
    Unchanged,
    Clear,
    Set(T),
}

fn deserialize_field_patch<'de, T, D>(deserializer: D) -> Result<FieldPatch<T>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(match Option::<T>::deserialize(deserializer)? {
        Some(value) => FieldPatch::Set(value),
        None => FieldPatch::Clear,
    })
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsClientMessage {
    Config {
        #[serde(default, deserialize_with = "deserialize_field_patch")]
        language: FieldPatch<String>,
        #[serde(default, deserialize_with = "deserialize_field_patch")]
        prompt: FieldPatch<String>,
        #[serde(default)]
        cascade_mode: Option<CascadeMode>,
        #[serde(default)]
        clean_speech: Option<bool>,
    },
    Flush,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsServerEvent {
    Partial {
        text: String,
        language: Option<String>,
        confidence: Option<f32>,
        engine: String,
        duration_ms: u64,
    },
    Final {
        text: String,
        language: Option<String>,
        confidence: Option<f32>,
        engine: String,
        escalated: bool,
        fallback_used: bool,
        forced_endpoint: bool,
        duration_ms: u64,
    },
    Flushed {
        empty: bool,
    },
    Error {
        code: String,
        message: String,
    },
}

#[derive(Clone)]
struct WsSessionConfig {
    language: Option<String>,
    prompt: Option<String>,
    cascade_mode: CascadeMode,
    clean_speech: bool,
}

impl WsSessionConfig {
    const fn new(default_clean_speech: bool) -> Self {
        Self {
            language: None,
            prompt: None,
            cascade_mode: CascadeMode::Auto,
            clean_speech: default_clean_speech,
        }
    }
}

/// Wrapper that aborts a spawned background Tokio task immediately when dropped.
struct AbortOnDrop<T>(JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn await_optional_task<M, T>(
    slot: &mut Option<(M, AbortOnDrop<T>)>,
) -> Result<T, tokio::task::JoinError> {
    match slot {
        Some((_, handle)) => (&mut handle.0).await,
        None => std::future::pending().await,
    }
}

async fn stream_ws_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Result<Response, ServeError> {
    if state.shutdown().is_cancelled() {
        return Err(ServeError::ServiceUnavailable(
            "gateway is shutting down".to_owned(),
        ));
    }

    let permit = state
        .ws_semaphore()
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            state.metrics().inc_errors();
            ServeError::ServiceUnavailable(
                "maximum concurrent WebSocket sessions reached".to_owned(),
            )
        })?;

    let session_guard = state.metrics().track_ws_session();
    let frame_cap = state
        .config()
        .max_ws_buffer_bytes()
        .saturating_mul(2)
        .clamp(64 * 1024, HARD_MAX_UPLOAD_BYTES);

    let ws = if offers_ws_subprotocol(&headers) {
        ws.protocols([WS_AUTH_SUBPROTOCOL])
    } else {
        ws
    };

    Ok(ws
        .max_message_size(frame_cap)
        .max_frame_size(frame_cap)
        .on_upgrade(move |socket| handle_ws_session(socket, state, permit, session_guard)))
}

async fn close_ws_with_timeout(socket: &mut WebSocket) {
    let _ = tokio::time::timeout(WS_CLOSE_TIMEOUT, socket.send(Message::Close(None))).await;
}

async fn handle_ws_session(
    mut socket: WebSocket,
    state: Arc<AppState>,
    _permit: OwnedSemaphorePermit,
    _session_guard: WsSessionGuard,
) {
    let vad_cfg =
        VadConfig::from_policy(state.config().vad(), state.config().max_ws_buffer_bytes());
    let vad = match StreamingVad::new(vad_cfg) {
        Ok(v) => v,
        Err(err) => {
            let _ = send_ws_error(&mut socket, &err).await;
            return;
        }
    };

    let mut runner = WsSessionRunner::new(socket, state, vad);
    runner.run().await;
}

struct WsSessionRunner {
    socket: WebSocket,
    state: Arc<AppState>,
    vad: StreamingVad,
    session_cfg: WsSessionConfig,
    epoch: u64,
    in_flight_partial: Option<(u64, AbortOnDrop<Result<TranscriptionResult, ServeError>>)>,
    pending_partial: Option<(u64, Vec<u8>)>,
    in_flight_final: Option<(bool, AbortOnDrop<Result<TranscriptionResult, ServeError>>)>,
    pending_finals: VecDeque<(Vec<u8>, bool, WsSessionConfig)>,
    pending_flush_ack: bool,
}

impl WsSessionRunner {
    fn new(socket: WebSocket, state: Arc<AppState>, vad: StreamingVad) -> Self {
        let default_clean = state.config().clean_speech();
        Self {
            socket,
            state,
            vad,
            session_cfg: WsSessionConfig::new(default_clean),
            epoch: 0,
            in_flight_partial: None,
            pending_partial: None,
            in_flight_final: None,
            pending_finals: VecDeque::new(),
            pending_flush_ack: false,
        }
    }

    async fn run(&mut self) {
        let shutdown = self.state.shutdown().clone();

        loop {
            tokio::select! {
                () = shutdown.cancelled() => {
                    debug!("closing WebSocket session due to gateway shutdown");
                    self.abort_in_flight();
                    close_ws_with_timeout(&mut self.socket).await;
                    break;
                }
                final_res = await_optional_task(&mut self.in_flight_final) => {
                    if !self.on_final_completed(final_res).await {
                        break;
                    }
                }
                partial_res = await_optional_task(&mut self.in_flight_partial) => {
                    if !self.on_partial_completed(partial_res).await {
                        break;
                    }
                }
                next_msg = self.socket.recv() => {
                    if !self.on_incoming_message(next_msg).await {
                        break;
                    }
                }
            }
        }
        self.abort_in_flight();
    }

    fn abort_in_flight(&mut self) {
        self.in_flight_partial = None;
        self.pending_partial = None;
        self.in_flight_final = None;
        self.pending_finals.clear();
        self.pending_flush_ack = false;
    }

    async fn on_incoming_message(
        &mut self,
        next_msg: Option<Result<Message, axum::Error>>,
    ) -> bool {
        let Some(msg_result) = next_msg else {
            return false;
        };
        let message = match msg_result {
            Ok(m) => m,
            Err(err) => {
                debug!(error = %err, "WebSocket receive error; ending session");
                return false;
            }
        };
        match message {
            Message::Text(text) => self.handle_text(&text).await,
            Message::Binary(data) => self.handle_binary(&data).await,
            Message::Close(_) => false,
            Message::Ping(_) | Message::Pong(_) => true,
        }
    }

    async fn handle_text(&mut self, text: &str) -> bool {
        if text.len() > MAX_WS_CONTROL_BYTES {
            let err = ServeError::BadRequest(format!(
                "WebSocket control message exceeds maximum length of {MAX_WS_CONTROL_BYTES} bytes"
            ));
            return send_ws_error(&mut self.socket, &err).await;
        }

        let Ok(parsed) = serde_json::from_str::<WsClientMessage>(text) else {
            let err = ServeError::BadRequest(
                "invalid WebSocket JSON control message; expected type `config` or `flush`"
                    .to_owned(),
            );
            return send_ws_error(&mut self.socket, &err).await;
        };

        match parsed {
            WsClientMessage::Config {
                language,
                prompt,
                cascade_mode,
                clean_speech,
            } => {
                self.apply_config(language, prompt, cascade_mode, clean_speech)
                    .await
            }
            WsClientMessage::Flush => {
                if let Some(event) = self.vad.flush() {
                    self.enqueue_vad_event(event).await
                } else if self.in_flight_final.is_none() && self.pending_finals.is_empty() {
                    send_ws_event(&mut self.socket, &WsServerEvent::Flushed { empty: true }).await
                } else {
                    self.pending_flush_ack = true;
                    true
                }
            }
        }
    }

    async fn apply_config(
        &mut self,
        language: FieldPatch<String>,
        prompt: FieldPatch<String>,
        cascade_mode: Option<CascadeMode>,
        clean_speech: Option<bool>,
    ) -> bool {
        // Validate all incoming fields into locals first so invalid config is rejected atomically.
        let next_language = match language {
            FieldPatch::Unchanged => self.session_cfg.language.clone(),
            FieldPatch::Clear => None,
            FieldPatch::Set(lang) => {
                let trimmed = lang.trim();
                if trimmed.len() > MAX_LANGUAGE_BYTES {
                    let err = ServeError::BadRequest(format!(
                        "language field exceeds maximum length of {MAX_LANGUAGE_BYTES} bytes"
                    ));
                    return send_ws_error(&mut self.socket, &err).await;
                }
                if trimmed.chars().any(char::is_control) {
                    let err = ServeError::BadRequest(
                        "language must not contain control characters".to_owned(),
                    );
                    return send_ws_error(&mut self.socket, &err).await;
                }
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
        };

        let next_prompt = match prompt {
            FieldPatch::Unchanged => self.session_cfg.prompt.clone(),
            FieldPatch::Clear => None,
            FieldPatch::Set(p) => {
                if p.len() > MAX_PROMPT_BYTES {
                    let err = ServeError::BadRequest(format!(
                        "prompt field exceeds maximum length of {MAX_PROMPT_BYTES} bytes"
                    ));
                    return send_ws_error(&mut self.socket, &err).await;
                }
                if let Err(err) = reject_nul_bytes("prompt", &p) {
                    return send_ws_error(&mut self.socket, &err).await;
                }
                (!p.is_empty()).then_some(p)
            }
        };

        self.session_cfg.language = next_language;
        self.session_cfg.prompt = next_prompt;
        if let Some(mode) = cascade_mode {
            self.session_cfg.cascade_mode = mode;
            if mode == CascadeMode::Flagship {
                self.in_flight_partial = None;
                self.pending_partial = None;
            }
        }
        if let Some(clean) = clean_speech {
            self.session_cfg.clean_speech = clean;
        }
        true
    }

    async fn handle_binary(&mut self, data: &[u8]) -> bool {
        match self.vad.push_pcm(data) {
            Ok(events) => {
                for event in events {
                    if !self.enqueue_vad_event(event).await {
                        return false;
                    }
                }
                true
            }
            Err(err) => {
                self.state.metrics().inc_errors();
                warn!(
                    error_code = err.error_code(),
                    "WebSocket PCM buffer limit exceeded"
                );
                self.abort_in_flight();
                let _ = send_ws_error(&mut self.socket, &err).await;
                close_ws_with_timeout(&mut self.socket).await;
                false
            }
        }
    }

    async fn enqueue_vad_event(&mut self, event: VadEvent) -> bool {
        match event {
            VadEvent::Partial(pcm_bytes) => {
                // Suppress intermediate partials in pure Flagship mode so 1.7B is never spammed.
                if self.session_cfg.cascade_mode == CascadeMode::Flagship {
                    return true;
                }
                let epoch = self.epoch;
                if self.in_flight_partial.is_none() && self.in_flight_final.is_none() {
                    self.spawn_partial(epoch, pcm_bytes).await
                } else {
                    self.pending_partial = Some((epoch, pcm_bytes));
                    true
                }
            }
            VadEvent::Final {
                pcm_bytes,
                forced_endpoint,
            } => {
                // Advance epoch and cancel any in-flight/pending partial so no stale partial
                // can ever be emitted after a Final utterance.
                self.epoch = self.epoch.wrapping_add(1);
                self.in_flight_partial = None;
                self.pending_partial = None;

                let cfg_snapshot = self.session_cfg.clone();
                if self.in_flight_final.is_none() {
                    self.spawn_final(pcm_bytes, forced_endpoint, &cfg_snapshot)
                        .await
                } else if self.pending_finals.len() < MAX_PENDING_WS_FINALS {
                    self.pending_finals
                        .push_back((pcm_bytes, forced_endpoint, cfg_snapshot));
                    true
                } else {
                    self.state.metrics().inc_errors();
                    let err = ServeError::ServiceUnavailable(
                        "WebSocket final utterance queue saturated".to_owned(),
                    );
                    send_ws_error(&mut self.socket, &err).await
                }
            }
        }
    }

    async fn spawn_partial(&mut self, epoch: u64, pcm_bytes: Vec<u8>) -> bool {
        let wav = match encode_pcm16_wav(&pcm_bytes, SAMPLE_RATE_HZ, CHANNELS) {
            Ok(bytes) => bytes,
            Err(err) => return send_ws_error(&mut self.socket, &err).await,
        };
        let req = TranscriptionRequest {
            audio_bytes: wav,
            filename: "stream_partial.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: self.session_cfg.language.clone(),
            prompt: self.session_cfg.prompt.clone(),
            clean_speech: self.session_cfg.clean_speech,
        };
        let state = Arc::clone(&self.state);
        let handle = tokio::spawn(async move {
            state
                .cascade()
                .transcribe(req, CascadeMode::Stream, false)
                .await
        });
        self.in_flight_partial = Some((epoch, AbortOnDrop(handle)));
        true
    }

    async fn spawn_final(
        &mut self,
        pcm_bytes: Vec<u8>,
        forced_endpoint: bool,
        cfg: &WsSessionConfig,
    ) -> bool {
        let wav = match encode_pcm16_wav(&pcm_bytes, SAMPLE_RATE_HZ, CHANNELS) {
            Ok(bytes) => bytes,
            Err(err) => return send_ws_error(&mut self.socket, &err).await,
        };
        let req = TranscriptionRequest {
            audio_bytes: wav,
            filename: "stream_final.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: cfg.language.clone(),
            prompt: cfg.prompt.clone(),
            clean_speech: cfg.clean_speech,
        };
        let mode = cfg.cascade_mode;
        let state = Arc::clone(&self.state);
        let handle = tokio::spawn(async move { state.cascade().transcribe(req, mode, true).await });
        self.in_flight_final = Some((forced_endpoint, AbortOnDrop(handle)));
        true
    }

    async fn on_partial_completed(
        &mut self,
        join_res: Result<Result<TranscriptionResult, ServeError>, tokio::task::JoinError>,
    ) -> bool {
        let Some((p_epoch, _)) = self.in_flight_partial.take() else {
            return true;
        };

        let mut keep_open = true;
        if p_epoch == self.epoch
            && self.in_flight_final.is_none()
            && self.pending_finals.is_empty()
            && let Ok(outcome) = join_res
        {
            match outcome {
                Ok(res) => {
                    let payload = WsServerEvent::Partial {
                        text: res.text,
                        language: res.language,
                        confidence: res.confidence,
                        engine: res.engine,
                        duration_ms: res.duration_ms,
                    };
                    keep_open = send_ws_event(&mut self.socket, &payload).await;
                }
                Err(err) => {
                    keep_open = send_ws_error(&mut self.socket, &err).await;
                }
            }
        }

        if keep_open
            && self.in_flight_final.is_none()
            && self.session_cfg.cascade_mode != CascadeMode::Flagship
            && let Some((next_epoch, next_pcm)) = self.pending_partial.take()
            && next_epoch == self.epoch
        {
            keep_open = self.spawn_partial(next_epoch, next_pcm).await;
        }
        keep_open
    }

    async fn on_final_completed(
        &mut self,
        join_res: Result<Result<TranscriptionResult, ServeError>, tokio::task::JoinError>,
    ) -> bool {
        let Some((forced_endpoint, _)) = self.in_flight_final.take() else {
            return true;
        };

        let mut keep_open = true;
        if let Ok(outcome) = join_res {
            match outcome {
                Ok(res) => {
                    self.state.metrics().inc_ws_utterances();
                    let payload = WsServerEvent::Final {
                        text: res.text,
                        language: res.language,
                        confidence: res.confidence,
                        engine: res.engine,
                        escalated: res.escalated,
                        fallback_used: res.fallback_used,
                        forced_endpoint,
                        duration_ms: res.duration_ms,
                    };
                    keep_open = send_ws_event(&mut self.socket, &payload).await;
                }
                Err(err) => {
                    keep_open = send_ws_error(&mut self.socket, &err).await;
                }
            }
        }

        if keep_open {
            if let Some((next_pcm, next_forced, next_cfg)) = self.pending_finals.pop_front() {
                keep_open = self.spawn_final(next_pcm, next_forced, &next_cfg).await;
            } else {
                if self.pending_flush_ack {
                    self.pending_flush_ack = false;
                    keep_open =
                        send_ws_event(&mut self.socket, &WsServerEvent::Flushed { empty: true })
                            .await;
                }
                if keep_open
                    && self.in_flight_partial.is_none()
                    && self.session_cfg.cascade_mode != CascadeMode::Flagship
                    && let Some((next_epoch, next_pcm)) = self.pending_partial.take()
                    && next_epoch == self.epoch
                {
                    keep_open = self.spawn_partial(next_epoch, next_pcm).await;
                }
            }
        }
        keep_open
    }
}

async fn send_ws_event(socket: &mut WebSocket, event: &WsServerEvent) -> bool {
    let Ok(json) = serde_json::to_string(event) else {
        return false;
    };
    matches!(
        tokio::time::timeout(WS_SEND_TIMEOUT, socket.send(Message::Text(json.into()))).await,
        Ok(Ok(()))
    )
}

async fn send_ws_error(socket: &mut WebSocket, err: &ServeError) -> bool {
    let event = WsServerEvent::Error {
        code: err.error_code().to_owned(),
        message: err.to_string(),
    };
    send_ws_event(socket, &event).await
}
