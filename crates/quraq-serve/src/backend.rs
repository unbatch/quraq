//! Upstream ASR backend trait and OpenAI-compatible HTTP client implementation.

use std::fmt;
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::time::{Duration, Instant};

use bytes::Bytes;
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use crate::config::{RedactedSecret, validate_backend_url};
use crate::error::ServeError;

/// Maximum response body size accepted from an upstream ASR backend (4 MiB).
pub const MAX_BACKEND_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum error response body size read from an upstream ASR backend (4 KiB).
pub const MAX_BACKEND_ERROR_BYTES: usize = 4 * 1024;

/// Maximum sanitized filename byte length forwarded in multipart uploads.
pub const MAX_FILENAME_BYTES: usize = 255;

/// Default idle pool timeout keeping upstream connections fresher than Python bridge 30 s sockets.
const UPSTREAM_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(15);

/// Dyn-compatible boxed future used by [`AsrBackend`] in Rust 2024 without `async-trait`.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Input audio and metadata sent to an [`AsrBackend`].
#[derive(Clone)]
pub struct TranscriptionRequest {
    /// Raw encoded audio payload (WAV, FLAC, MP3, OGG, etc.).
    pub audio_bytes: Bytes,
    /// Filename passed in the multipart upload.
    pub filename: String,
    /// MIME content type of the audio payload.
    pub content_type: String,
    /// Optional ISO-639 language hint (e.g. `"kk"`, `"ru"`, `"en"`).
    pub language: Option<String>,
    /// Optional decoder context prompt / hotword hint.
    pub prompt: Option<String>,
    /// Whether to request filler/stutter speech cleaning on the upstream engine.
    pub clean_speech: bool,
}

impl fmt::Debug for TranscriptionRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscriptionRequest")
            .field("audio_bytes_len", &self.audio_bytes.len())
            .field("filename", &"[REDACTED]")
            .field("content_type", &self.content_type)
            .field("language", &self.language)
            .field("has_prompt", &self.prompt.is_some())
            .field("clean_speech", &self.clean_speech)
            .finish()
    }
}

/// Sanitizes an untrusted filename into a safe basename suitable for multipart forwarding.
///
/// Strips directory components (`/` and `\`), control characters, quotes, and leading dots,
/// truncates on a UTF-8 boundary to [`MAX_FILENAME_BYTES`], and falls back to `"audio.wav"`.
#[must_use]
pub fn sanitize_filename(raw: &str) -> String {
    let basename = raw.rsplit(['/', '\\']).next().unwrap_or_default();
    let cleaned: String = basename
        .chars()
        .filter(|&c| !c.is_control() && c != '"' && c != '\'' && c != '\0')
        .collect();
    let trimmed = cleaned.trim().trim_start_matches('.');
    if trimmed.is_empty() {
        return "audio.wav".to_owned();
    }
    let mut end = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        let next_end = idx + ch.len_utf8();
        if next_end > MAX_FILENAME_BYTES {
            break;
        }
        end = next_end;
    }
    let bounded = trimmed[..end].trim();
    if bounded.is_empty() {
        "audio.wav".to_owned()
    } else {
        bounded.to_owned()
    }
}

/// Output transcription produced by an [`AsrBackend`] or [`crate::cascade::CascadeRouter`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    /// Recognized transcript text.
    pub text: String,
    /// Detected or requested language code, if reported by the backend.
    pub language: Option<String>,
    /// Optional confidence score in `[0.0, 1.0]`.
    pub confidence: Option<f32>,
    /// Name of the engine that produced this transcript.
    pub engine: String,
    /// Whether this result was produced via escalation to the flagship engine.
    pub escalated: bool,
    /// Whether graceful fallback to the stream draft was used after flagship failure.
    #[serde(default)]
    pub fallback_used: bool,
    /// End-to-end processing duration in milliseconds.
    pub duration_ms: u64,
}

/// Abstract asynchronous Speech-to-Text engine backend.
pub trait AsrBackend: Send + Sync {
    /// Returns the logical name/model identifier of this backend.
    fn name(&self) -> &str;

    /// Transcribes the provided audio request asynchronously.
    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> BoxFuture<'_, Result<TranscriptionResult, ServeError>>;

    /// Performs a lightweight liveness/readiness probe against the backend.
    fn health_check(&self) -> BoxFuture<'_, bool>;
}

#[derive(Debug, Deserialize)]
struct OpenAiTranscriptionResponse {
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    confidence: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct UpstreamErrorEnvelope {
    #[serde(default)]
    error: Option<UpstreamErrorBody>,
    #[serde(default)]
    detail: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UpstreamErrorBody {
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    code: Option<String>,
}

/// Returns `true` if the parsed URL targets a loopback address (`127.0.0.0/8`, `::1`, `localhost`).
#[must_use]
fn is_loopback_url(url_str: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(url_str) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    if host.trim_end_matches('.').eq_ignore_ascii_case("localhost") {
        return true;
    }
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    bare.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn sanitize_upstream_detail(raw: &str, max_bytes: usize) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut end = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    let slice = trimmed[..end].trim();
    (!slice.is_empty()).then(|| slice.to_owned())
}

fn parse_upstream_error_detail(body: &[u8], fallback: &str) -> String {
    let Ok(envelope) = serde_json::from_slice::<UpstreamErrorEnvelope>(body) else {
        return fallback.to_owned();
    };
    if let Some(err_body) = envelope.error {
        let code = err_body
            .code
            .as_deref()
            .and_then(|c| sanitize_upstream_detail(c, 64))
            .filter(|c| {
                c.chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
            });
        let msg = err_body
            .message
            .as_deref()
            .and_then(|m| sanitize_upstream_detail(m, 200));
        return match (code, msg) {
            (Some(c), Some(m)) => format!("{c}: {m}"),
            (Some(c), None) => c,
            (None, Some(m)) => m,
            (None, None) => fallback.to_owned(),
        };
    }
    envelope
        .detail
        .as_deref()
        .and_then(|d| sanitize_upstream_detail(d, 200))
        .unwrap_or_else(|| fallback.to_owned())
}

/// OpenAI-compatible HTTP ASR backend client calling `<base_url>/v1/audio/transcriptions`.
pub struct HttpOpenAiBackend {
    client: reqwest::Client,
    base_url: String,
    model_name: String,
    timeout: Duration,
    upstream_api_key: Option<RedactedSecret>,
}

impl fmt::Debug for HttpOpenAiBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpOpenAiBackend")
            .field("base_url", &self.base_url)
            .field("model_name", &self.model_name)
            .field("timeout_ms", &self.timeout.as_millis())
            .field("has_upstream_api_key", &self.upstream_api_key.is_some())
            .finish_non_exhaustive()
    }
}

impl HttpOpenAiBackend {
    /// Constructs a new [`HttpOpenAiBackend`] with strict connection/request timeouts,
    /// HTTP redirects disabled, 15 s idle pool expiry, and `.no_proxy()` on loopback URLs.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if `base_url` is invalid or `timeout` is zero, or
    /// [`ServeError::Internal`] if the underlying HTTP client fails to initialize.
    pub fn new(
        base_url: impl AsRef<str>,
        model_name: impl Into<String>,
        timeout: Duration,
    ) -> Result<Self, ServeError> {
        if timeout.is_zero() {
            return Err(ServeError::Config(
                "backend timeout must be greater than zero".to_owned(),
            ));
        }
        let validated_url = validate_backend_url("backend_url", base_url.as_ref())?;
        let model = model_name.into();
        if model.trim().is_empty() || model.chars().any(char::is_control) {
            return Err(ServeError::Config(
                "backend model_name must be non-empty without control characters".to_owned(),
            ));
        }
        let connect_timeout = timeout.min(Duration::from_secs(10));
        let mut builder = reqwest::Client::builder()
            .timeout(timeout)
            .connect_timeout(connect_timeout)
            .pool_idle_timeout(UPSTREAM_POOL_IDLE_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none());
        if is_loopback_url(&validated_url) {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|err| ServeError::Internal(format!("failed to build HTTP client: {err}")))?;

        Ok(Self {
            client,
            base_url: validated_url,
            model_name: model,
            timeout,
            upstream_api_key: None,
        })
    }

    /// Attaches an optional Bearer token for authenticating against the upstream server.
    #[must_use]
    pub fn with_upstream_api_key(mut self, api_key: Option<RedactedSecret>) -> Self {
        self.upstream_api_key = api_key;
        self
    }

    fn build_request(
        &self,
        req: TranscriptionRequest,
    ) -> Result<reqwest::RequestBuilder, ServeError> {
        let url = format!("{}/v1/audio/transcriptions", self.base_url);
        let audio_len = u64::try_from(req.audio_bytes.len())
            .map_err(|_| ServeError::BadRequest("audio payload length overflow".to_owned()))?;
        let safe_filename = sanitize_filename(&req.filename);

        let part = Part::stream_with_length(req.audio_bytes.clone(), audio_len)
            .file_name(safe_filename.clone());
        let file_part = match part.mime_str(&req.content_type) {
            Ok(p) => p,
            Err(_) => Part::stream_with_length(req.audio_bytes, audio_len).file_name(safe_filename),
        };

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", self.model_name.clone());

        if let Some(language) = req.language {
            form = form.text("language", language);
        }
        if let Some(prompt) = req.prompt {
            form = form.text("prompt", prompt);
        }
        form = form.text(
            "clean_speech",
            if req.clean_speech { "true" } else { "false" },
        );

        let mut builder = self.client.post(url).multipart(form);
        if let Some(secret) = &self.upstream_api_key {
            let token = std::str::from_utf8(secret.as_bytes()).map_err(|_| {
                ServeError::Internal("upstream api key is not valid UTF-8".to_owned())
            })?;
            builder = builder.bearer_auth(token);
        }
        Ok(builder)
    }

    async fn read_bounded_body(
        &self,
        mut response: reqwest::Response,
        max_bytes: usize,
        truncate_on_overflow: bool,
    ) -> Result<Vec<u8>, ServeError> {
        if !truncate_on_overflow
            && response
                .content_length()
                .is_some_and(|n| n > max_bytes as u64)
        {
            return Err(ServeError::BackendDecode {
                backend: self.model_name.clone(),
                detail: format!("upstream response exceeds maximum size of {max_bytes} bytes"),
            });
        }

        let initial_cap = response
            .content_length()
            .and_then(|n| usize::try_from(n).ok())
            .map_or(0, |n| n.min(max_bytes));
        let mut body = Vec::with_capacity(initial_cap);

        while let Some(chunk) = response.chunk().await.map_err(|err| {
            if err.is_timeout() {
                ServeError::BackendTimeout {
                    backend: self.model_name.clone(),
                    timeout_ms: u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX),
                }
            } else {
                ServeError::BackendTransport {
                    backend: self.model_name.clone(),
                    detail: "failed while streaming upstream response body".to_owned(),
                }
            }
        })? {
            if body.len().saturating_add(chunk.len()) > max_bytes {
                if truncate_on_overflow {
                    let rem = max_bytes.saturating_sub(body.len());
                    body.extend_from_slice(&chunk[..rem]);
                    break;
                }
                return Err(ServeError::BackendDecode {
                    backend: self.model_name.clone(),
                    detail: format!("upstream response exceeds maximum size of {max_bytes} bytes"),
                });
            }
            body.extend_from_slice(&chunk);
        }

        Ok(body)
    }

    async fn probe_url(&self, path: &str, probe_timeout: Duration) -> Option<reqwest::StatusCode> {
        let url = format!("{}{path}", self.base_url);
        let mut builder = self.client.get(url).timeout(probe_timeout);
        if let Some(secret) = &self.upstream_api_key
            && let Ok(token) = std::str::from_utf8(secret.as_bytes())
        {
            builder = builder.bearer_auth(token);
        }
        match builder.send().await {
            Ok(resp) => Some(resp.status()),
            Err(err) => {
                debug!(backend = %self.model_name, path, error = %err, "health probe failed");
                None
            }
        }
    }
}

impl AsrBackend for HttpOpenAiBackend {
    fn name(&self) -> &str {
        &self.model_name
    }

    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> BoxFuture<'_, Result<TranscriptionResult, ServeError>> {
        Box::pin(async move {
            let started = Instant::now();
            let audio_len = req.audio_bytes.len();
            let request = self.build_request(req)?;
            let timeout_ms = u64::try_from(self.timeout.as_millis()).unwrap_or(u64::MAX);

            let response = request.send().await.map_err(|err| {
                if err.is_timeout() {
                    warn!(
                        backend = %self.model_name,
                        audio_len,
                        timeout_ms,
                        "upstream ASR backend timed out"
                    );
                    ServeError::BackendTimeout {
                        backend: self.model_name.clone(),
                        timeout_ms,
                    }
                } else {
                    warn!(
                        backend = %self.model_name,
                        audio_len,
                        "upstream ASR backend transport error"
                    );
                    ServeError::BackendTransport {
                        backend: self.model_name.clone(),
                        detail: "request failed before receiving a response".to_owned(),
                    }
                }
            })?;

            let status = response.status();
            let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

            if !status.is_success() {
                let fallback_reason = status.canonical_reason().unwrap_or("upstream error");
                let err_body = self
                    .read_bounded_body(response, MAX_BACKEND_ERROR_BYTES, true)
                    .await
                    .unwrap_or_default();
                let detail = parse_upstream_error_detail(&err_body, fallback_reason);
                warn!(
                    backend = %self.model_name,
                    status = status.as_u16(),
                    duration_ms,
                    audio_len,
                    "upstream ASR backend returned error status"
                );
                return Err(ServeError::BackendHttp {
                    backend: self.model_name.clone(),
                    status: status.as_u16(),
                    detail,
                });
            }

            let body = self
                .read_bounded_body(response, MAX_BACKEND_RESPONSE_BYTES, false)
                .await?;
            let payload: OpenAiTranscriptionResponse =
                serde_json::from_slice(&body).map_err(|_| {
                    warn!(
                        backend = %self.model_name,
                        duration_ms,
                        "upstream ASR backend returned invalid JSON"
                    );
                    ServeError::BackendDecode {
                        backend: self.model_name.clone(),
                        detail: "invalid JSON transcription payload".to_owned(),
                    }
                })?;

            let confidence = payload.confidence.filter(|c| c.is_finite());

            debug!(
                backend = %self.model_name,
                duration_ms,
                audio_len,
                has_language = payload.language.is_some(),
                has_confidence = confidence.is_some(),
                "upstream ASR transcription completed"
            );

            Ok(TranscriptionResult {
                text: payload.text,
                language: payload.language,
                confidence,
                engine: self.model_name.clone(),
                escalated: false,
                fallback_used: false,
                duration_ms,
            })
        })
    }

    fn health_check(&self) -> BoxFuture<'_, bool> {
        Box::pin(async move {
            let probe_timeout = self.timeout.min(Duration::from_secs(5));
            match self.probe_url("/healthz", probe_timeout).await {
                Some(status) if status.is_success() => true,
                Some(status) if status == reqwest::StatusCode::NOT_FOUND => {
                    match self.probe_url("/health", probe_timeout).await {
                        Some(s) if s.is_success() => true,
                        Some(s) if s == reqwest::StatusCode::NOT_FOUND => self
                            .probe_url("/v1/models", probe_timeout)
                            .await
                            .is_some_and(|s2| s2.is_success()),
                        _ => false,
                    }
                }
                _ => false,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_filename_strips_paths_quotes_controls_and_caps_length() {
        assert_eq!(sanitize_filename("../../etc/passwd"), "passwd");
        assert_eq!(
            sanitize_filename("C:\\Users\\alice\\call\"01\r\n.wav"),
            "call01.wav"
        );
        assert_eq!(sanitize_filename("..."), "audio.wav");
        assert_eq!(sanitize_filename(""), "audio.wav");
        let long = "a".repeat(400);
        assert_eq!(sanitize_filename(&long).len(), MAX_FILENAME_BYTES);
    }

    #[test]
    fn transcription_request_debug_redacts_filename_and_prompt() {
        let req = TranscriptionRequest {
            audio_bytes: Bytes::from_static(b"secret-audio"),
            filename: "patient_ivan_1988.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: Some("kk".to_owned()),
            prompt: Some("private hotword".to_owned()),
            clean_speech: true,
        };
        let debug = format!("{req:?}");
        assert!(!debug.contains("patient_ivan_1988"));
        assert!(!debug.contains("private hotword"));
        assert!(!debug.contains("secret-audio"));
        assert!(debug.contains("[REDACTED]"));
        assert!(debug.contains("clean_speech: true"));
    }

    #[test]
    fn loopback_detection_and_error_detail_parsing() {
        assert!(is_loopback_url("http://127.0.0.1:8001"));
        assert!(is_loopback_url("http://localhost:8001"));
        assert!(is_loopback_url("http://localhost.:8001"));
        assert!(is_loopback_url("http://[::1]:8001"));
        assert!(!is_loopback_url("https://asr.example.com"));

        let parsed = parse_upstream_error_detail(
            br#"{"error":{"code":"invalid_audio","message":"unsupported codec"}}"#,
            "Bad Request",
        );
        assert_eq!(parsed, "invalid_audio: unsupported codec");

        let fallback = parse_upstream_error_detail(b"not-json", "Bad Request");
        assert_eq!(fallback, "Bad Request");
    }
}
