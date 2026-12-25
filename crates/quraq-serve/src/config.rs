//! Validated gateway configuration types following parse-don't-validate.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use crate::error::ServeError;
use crate::vad::{DEFAULT_END_SILENCE_MS, DEFAULT_ENERGY_THRESHOLD_RMS, DEFAULT_MIN_SPEECH_MS};

/// Default gateway bind address (`127.0.0.1:8080`).
pub const DEFAULT_BIND_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080);

/// Default fast streaming draft model name.
pub const DEFAULT_STREAM_MODEL: &str = "quraq-stream-0.6b";

/// Default flagship refinement model name.
pub const DEFAULT_FLAGSHIP_MODEL: &str = "quraq-1.7b";

/// Default maximum HTTP upload payload size (25 MiB).
pub const DEFAULT_MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

/// Hard upper cap for HTTP upload payload size (100 MiB).
pub const HARD_MAX_UPLOAD_BYTES: usize = 100 * 1024 * 1024;

/// Default maximum number of concurrent WebSocket streaming sessions.
pub const DEFAULT_MAX_WS_SESSIONS: usize = 64;

/// Default maximum per-utterance WebSocket PCM buffer size (2 MiB).
pub const DEFAULT_MAX_WS_BUFFER_BYTES: usize = 2 * 1024 * 1024;

/// Minimum allowed WebSocket PCM buffer size (`20_480` bytes = `2x` default 320 ms PCM16 chunk).
pub const MIN_WS_BUFFER_BYTES: usize = 20_480;

/// Default upstream backend request timeout in milliseconds (30 seconds).
pub const DEFAULT_BACKEND_TIMEOUT_MS: u64 = 30_000;

/// Default confidence threshold below which the cascade escalates to the flagship engine.
pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.92;

/// A validated secret string that never exposes its contents via `Debug` or `Display`.
#[derive(Clone)]
pub struct RedactedSecret(String);

impl RedactedSecret {
    /// Validates and constructs a [`RedactedSecret`].
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if the secret is empty or contains ASCII control or
    /// whitespace characters.
    pub fn new(raw: impl Into<String>) -> Result<Self, ServeError> {
        let value = raw.into();
        if value.is_empty() {
            return Err(ServeError::Config("api_key must not be empty".to_owned()));
        }
        if value.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(ServeError::Config(
                "api_key must not contain control or whitespace characters".to_owned(),
            ));
        }
        Ok(Self(value))
    }

    /// Returns the raw secret bytes for constant-time verification.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl fmt::Display for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Decision policy governing when the dual-engine cascade escalates from the
/// fast stream draft engine to the flagship refinement engine.
#[derive(Clone, Debug, PartialEq)]
pub struct CascadePolicy {
    /// Draft confidence below this threshold triggers flagship escalation.
    pub confidence_threshold: f32,
    /// Escalate when mixed-script KK/RU/EN code-switching is detected in the draft.
    pub escalate_on_code_switch: bool,
    /// Escalate when a decoder repetition loop is detected in the draft.
    pub escalate_on_repetition_loop: bool,
    /// Always run flagship refinement on finished phrases of a live WebSocket session.
    pub always_refine_final: bool,
}

impl Default for CascadePolicy {
    fn default() -> Self {
        Self {
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD,
            escalate_on_code_switch: true,
            escalate_on_repetition_loop: true,
            always_refine_final: true,
        }
    }
}

impl CascadePolicy {
    /// Validates all policy invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if `confidence_threshold` is not finite or outside `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<(), ServeError> {
        if !self.confidence_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.confidence_threshold)
        {
            return Err(ServeError::Config(
                "cascade.confidence_threshold must be a finite number in [0.0, 1.0]".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Validated Voice Activity Detection policy applied to WebSocket streaming sessions.
#[derive(Clone, Debug, PartialEq)]
pub struct VadPolicy {
    /// Base normalized RMS energy threshold in `(0.0, 1.0]` (default `0.015`).
    pub energy_threshold_rms: f32,
    /// Trailing silence duration in milliseconds to finalize an utterance (default `640`).
    pub end_silence_ms: u32,
    /// Minimum speech duration in milliseconds required before emitting an utterance (default `200`).
    pub min_speech_ms: u32,
    /// Enable gentle adaptive background noise-floor tracking (default `true`).
    pub adaptive_noise_floor: bool,
}

impl Default for VadPolicy {
    fn default() -> Self {
        Self {
            energy_threshold_rms: DEFAULT_ENERGY_THRESHOLD_RMS,
            end_silence_ms: DEFAULT_END_SILENCE_MS,
            min_speech_ms: DEFAULT_MIN_SPEECH_MS,
            adaptive_noise_floor: true,
        }
    }
}

impl VadPolicy {
    /// Validates all VAD policy invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if any threshold or duration is out of range.
    pub fn validate(&self) -> Result<(), ServeError> {
        if !self.energy_threshold_rms.is_finite()
            || self.energy_threshold_rms <= 0.0
            || self.energy_threshold_rms > 1.0
        {
            return Err(ServeError::Config(
                "vad.energy_threshold_rms must be finite in (0.0, 1.0]".to_owned(),
            ));
        }
        if self.end_silence_ms == 0 || self.end_silence_ms > 30_000 {
            return Err(ServeError::Config(
                "vad.end_silence_ms must be in 1..=30000".to_owned(),
            ));
        }
        if self.min_speech_ms > 10_000 {
            return Err(ServeError::Config(
                "vad.min_speech_ms must be in 0..=10000".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Unvalidated configuration input converted into a validated [`ServeConfig`].
#[derive(Clone)]
pub struct ServeConfigInput {
    /// Socket address on which the HTTP/WebSocket gateway listens.
    pub bind_addr: SocketAddr,
    /// Base URL of the fast streaming ASR backend (`http://` or `https://`).
    pub stream_backend_url: String,
    /// Optional base URL of the flagship refinement ASR backend (`http://` or `https://`).
    pub flagship_backend_url: Option<String>,
    /// Model name forwarded to the streaming backend.
    pub stream_model_name: String,
    /// Model name forwarded to the flagship backend.
    pub flagship_model_name: String,
    /// Optional Bearer API key protecting gateway routes.
    pub api_key: Option<String>,
    /// Optional upstream Bearer API key forwarded to the streaming backend.
    pub stream_api_key: Option<String>,
    /// Optional upstream Bearer API key forwarded to the flagship backend.
    pub flagship_api_key: Option<String>,
    /// Whether `/metrics` requires Bearer auth when `api_key` is configured (default `true`).
    pub protect_metrics: bool,
    /// Optional allow-list of CORS origins (`http://` or `https://`, empty = CORS disabled).
    pub cors_origins: Vec<String>,
    /// Global default for `clean_speech` filler/stutter cleaning (default `false`).
    pub clean_speech: bool,
    /// Maximum allowed HTTP upload body size in bytes (capped at 100 MiB).
    pub max_upload_bytes: usize,
    /// Maximum concurrent WebSocket streaming sessions enforced via semaphore.
    pub max_ws_sessions: usize,
    /// Maximum buffered PCM bytes per utterance in WebSocket sessions.
    pub max_ws_buffer_bytes: usize,
    /// Upstream backend request timeout in milliseconds.
    pub backend_timeout_ms: u64,
    /// Dual-engine cascade escalation policy.
    pub cascade: CascadePolicy,
    /// Streaming VAD policy for WebSocket sessions.
    pub vad: VadPolicy,
    /// When `true`, fall back to the stream draft if flagship escalation fails transiently.
    pub graceful_fallback: bool,
}

impl fmt::Debug for ServeConfigInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServeConfigInput")
            .field("bind_addr", &self.bind_addr)
            .field("stream_backend_url", &self.stream_backend_url)
            .field("flagship_backend_url", &self.flagship_backend_url)
            .field("stream_model_name", &self.stream_model_name)
            .field("flagship_model_name", &self.flagship_model_name)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field(
                "stream_api_key",
                &self.stream_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "flagship_api_key",
                &self.flagship_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("protect_metrics", &self.protect_metrics)
            .field("cors_origins", &self.cors_origins)
            .field("clean_speech", &self.clean_speech)
            .field("max_upload_bytes", &self.max_upload_bytes)
            .field("max_ws_sessions", &self.max_ws_sessions)
            .field("max_ws_buffer_bytes", &self.max_ws_buffer_bytes)
            .field("backend_timeout_ms", &self.backend_timeout_ms)
            .field("cascade", &self.cascade)
            .field("vad", &self.vad)
            .field("graceful_fallback", &self.graceful_fallback)
            .finish()
    }
}

impl Default for ServeConfigInput {
    fn default() -> Self {
        Self {
            bind_addr: DEFAULT_BIND_ADDR,
            stream_backend_url: "http://127.0.0.1:8001".to_owned(),
            flagship_backend_url: None,
            stream_model_name: DEFAULT_STREAM_MODEL.to_owned(),
            flagship_model_name: DEFAULT_FLAGSHIP_MODEL.to_owned(),
            api_key: None,
            stream_api_key: None,
            flagship_api_key: None,
            protect_metrics: true,
            cors_origins: Vec::new(),
            clean_speech: false,
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
            max_ws_sessions: DEFAULT_MAX_WS_SESSIONS,
            max_ws_buffer_bytes: DEFAULT_MAX_WS_BUFFER_BYTES,
            backend_timeout_ms: DEFAULT_BACKEND_TIMEOUT_MS,
            cascade: CascadePolicy::default(),
            vad: VadPolicy::default(),
            graceful_fallback: true,
        }
    }
}

/// Validated runtime configuration for `quraq-serve`.
///
/// Instances can only be constructed through [`ServeConfig::from_input`], ensuring
/// all URL, CORS origin, size limit, timeout, secret, VAD, and cascade invariants hold.
#[derive(Clone, Debug)]
pub struct ServeConfig {
    bind_addr: SocketAddr,
    stream_backend_url: String,
    flagship_backend_url: Option<String>,
    stream_model_name: String,
    flagship_model_name: String,
    api_key: Option<RedactedSecret>,
    stream_api_key: Option<RedactedSecret>,
    flagship_api_key: Option<RedactedSecret>,
    protect_metrics: bool,
    cors_origins: Vec<String>,
    clean_speech: bool,
    max_upload_bytes: usize,
    max_ws_sessions: usize,
    max_ws_buffer_bytes: usize,
    backend_timeout_ms: u64,
    cascade: CascadePolicy,
    vad: VadPolicy,
    graceful_fallback: bool,
}

impl ServeConfig {
    /// Validates a [`ServeConfigInput`] and constructs an immutable [`ServeConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if any field violates security or operational invariants.
    pub fn from_input(input: ServeConfigInput) -> Result<Self, ServeError> {
        let stream_backend_url =
            validate_backend_url("stream_backend_url", &input.stream_backend_url)?;
        let flagship_backend_url = match input.flagship_backend_url {
            Some(raw) => Some(validate_backend_url("flagship_backend_url", &raw)?),
            None => None,
        };

        validate_model_name("stream_model_name", &input.stream_model_name)?;
        validate_model_name("flagship_model_name", &input.flagship_model_name)?;

        let api_key = match input.api_key {
            Some(raw) => Some(RedactedSecret::new(raw)?),
            None => None,
        };
        let stream_api_key = match input.stream_api_key {
            Some(raw) => Some(RedactedSecret::new(raw)?),
            None => None,
        };
        let flagship_api_key = match input.flagship_api_key {
            Some(raw) => Some(RedactedSecret::new(raw)?),
            None => None,
        };

        let mut cors_origins = Vec::with_capacity(input.cors_origins.len());
        for raw_origin in &input.cors_origins {
            let validated = validate_cors_origin(raw_origin)?;
            if !cors_origins.contains(&validated) {
                cors_origins.push(validated);
            }
        }

        if input.max_upload_bytes == 0 || input.max_upload_bytes > HARD_MAX_UPLOAD_BYTES {
            return Err(ServeError::Config(format!(
                "max_upload_bytes must be in 1..={HARD_MAX_UPLOAD_BYTES}"
            )));
        }

        if input.max_ws_sessions == 0 {
            return Err(ServeError::Config(
                "max_ws_sessions must be at least 1".to_owned(),
            ));
        }

        if input.max_ws_buffer_bytes < MIN_WS_BUFFER_BYTES
            || input.max_ws_buffer_bytes > HARD_MAX_UPLOAD_BYTES
        {
            return Err(ServeError::Config(format!(
                "max_ws_buffer_bytes must be in {MIN_WS_BUFFER_BYTES}..={HARD_MAX_UPLOAD_BYTES}"
            )));
        }

        if input.backend_timeout_ms == 0 {
            return Err(ServeError::Config(
                "backend_timeout_ms must be at least 1".to_owned(),
            ));
        }

        input.cascade.validate()?;
        input.vad.validate()?;

        Ok(Self {
            bind_addr: input.bind_addr,
            stream_backend_url,
            flagship_backend_url,
            stream_model_name: input.stream_model_name,
            flagship_model_name: input.flagship_model_name,
            api_key,
            stream_api_key,
            flagship_api_key,
            protect_metrics: input.protect_metrics,
            cors_origins,
            clean_speech: input.clean_speech,
            max_upload_bytes: input.max_upload_bytes,
            max_ws_sessions: input.max_ws_sessions,
            max_ws_buffer_bytes: input.max_ws_buffer_bytes,
            backend_timeout_ms: input.backend_timeout_ms,
            cascade: input.cascade,
            vad: input.vad,
            graceful_fallback: input.graceful_fallback,
        })
    }

    /// Returns the configured listen socket address.
    #[must_use]
    pub const fn bind_addr(&self) -> SocketAddr {
        self.bind_addr
    }

    /// Returns the validated streaming backend base URL (without trailing slash).
    #[must_use]
    pub fn stream_backend_url(&self) -> &str {
        &self.stream_backend_url
    }

    /// Returns the validated flagship backend base URL, if configured.
    #[must_use]
    pub fn flagship_backend_url(&self) -> Option<&str> {
        self.flagship_backend_url.as_deref()
    }

    /// Returns the streaming model identifier.
    #[must_use]
    pub fn stream_model_name(&self) -> &str {
        &self.stream_model_name
    }

    /// Returns the flagship model identifier.
    #[must_use]
    pub fn flagship_model_name(&self) -> &str {
        &self.flagship_model_name
    }

    /// Returns the configured redacted Bearer API key, if any.
    #[must_use]
    pub const fn api_key(&self) -> Option<&RedactedSecret> {
        self.api_key.as_ref()
    }

    /// Returns the optional upstream Bearer API key for the streaming backend.
    #[must_use]
    pub const fn stream_api_key(&self) -> Option<&RedactedSecret> {
        self.stream_api_key.as_ref()
    }

    /// Returns the optional upstream Bearer API key for the flagship backend.
    #[must_use]
    pub const fn flagship_api_key(&self) -> Option<&RedactedSecret> {
        self.flagship_api_key.as_ref()
    }

    /// Returns whether `/metrics` requires authentication when an API key is configured.
    #[must_use]
    pub const fn protect_metrics(&self) -> bool {
        self.protect_metrics
    }

    /// Returns the validated CORS origin allow-list (empty means CORS is disabled).
    #[must_use]
    pub fn cors_origins(&self) -> &[String] {
        &self.cors_origins
    }

    /// Returns the global default `clean_speech` flag.
    #[must_use]
    pub const fn clean_speech(&self) -> bool {
        self.clean_speech
    }

    /// Returns the maximum allowed HTTP upload payload size in bytes.
    #[must_use]
    pub const fn max_upload_bytes(&self) -> usize {
        self.max_upload_bytes
    }

    /// Returns the maximum concurrent WebSocket session limit.
    #[must_use]
    pub const fn max_ws_sessions(&self) -> usize {
        self.max_ws_sessions
    }

    /// Returns the maximum buffered PCM bytes per utterance in WebSocket sessions.
    #[must_use]
    pub const fn max_ws_buffer_bytes(&self) -> usize {
        self.max_ws_buffer_bytes
    }

    /// Returns the upstream backend request timeout in milliseconds.
    #[must_use]
    pub const fn backend_timeout_ms(&self) -> u64 {
        self.backend_timeout_ms
    }

    /// Returns the validated dual-engine cascade policy.
    #[must_use]
    pub const fn cascade(&self) -> &CascadePolicy {
        &self.cascade
    }

    /// Returns the validated streaming VAD policy.
    #[must_use]
    pub const fn vad(&self) -> &VadPolicy {
        &self.vad
    }

    /// Returns whether transient flagship failures fall back to the stream draft.
    #[must_use]
    pub const fn graceful_fallback(&self) -> bool {
        self.graceful_fallback
    }
}

/// Validates a single CORS origin string (`scheme://host[:port]`).
///
/// Rejects wildcards (`*`), control characters, whitespace, embedded credentials, non-root
/// paths, queries, and fragments.
///
/// # Errors
///
/// Returns [`ServeError::Config`] if the origin is invalid or insecure.
pub fn validate_cors_origin(raw: &str) -> Result<String, ServeError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ServeError::Config(
            "cors_origins entry must not be empty".to_owned(),
        ));
    }
    if trimmed.contains('*') {
        return Err(ServeError::Config(
            "cors_origins must not contain wildcard `*`".to_owned(),
        ));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) || trimmed.contains('\\') {
        return Err(ServeError::Config(
            "cors_origins entry must not contain control chars, whitespace, or backslashes"
                .to_owned(),
        ));
    }
    let url = reqwest::Url::parse(trimmed)
        .map_err(|_| ServeError::Config("cors_origins entry is not a valid URL".to_owned()))?;
    if !matches!(url.scheme(), "http" | "https") || !url.has_host() {
        return Err(ServeError::Config(
            "cors_origins entry must use http:// or https:// with a valid host".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(ServeError::Config(
            "cors_origins entry must not contain credentials".to_owned(),
        ));
    }
    if url.query().is_some() || url.fragment().is_some() || url.path() != "/" {
        return Err(ServeError::Config(
            "cors_origins entry must be a bare origin without path, query, or fragment".to_owned(),
        ));
    }
    Ok(url.origin().ascii_serialization())
}

/// Validates an HTTP/HTTPS backend base URL with [`reqwest::Url`] and strips trailing slashes.
///
/// Rejects non-HTTP(S) schemes, embedded credentials, query strings, fragments, backslashes,
/// whitespace, control characters, and malformed authorities/ports.
///
/// # Errors
///
/// Returns [`ServeError::Config`] if any URL invariant is violated.
pub fn validate_backend_url(field_name: &str, raw: &str) -> Result<String, ServeError> {
    if raw.is_empty() {
        return Err(ServeError::Config(format!(
            "{field_name} must not be empty"
        )));
    }
    if raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(ServeError::Config(format!(
            "{field_name} must not contain control characters or whitespace"
        )));
    }
    if raw.contains('\\') {
        return Err(ServeError::Config(format!(
            "{field_name} must not contain backslashes"
        )));
    }

    let url = reqwest::Url::parse(raw)
        .map_err(|_| ServeError::Config(format!("{field_name} is not a valid URL")))?;

    if !matches!(url.scheme(), "http" | "https") {
        return Err(ServeError::Config(format!(
            "{field_name} must use http:// or https:// scheme"
        )));
    }
    if !url.has_host() {
        return Err(ServeError::Config(format!(
            "{field_name} must include a valid host"
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(ServeError::Config(format!(
            "{field_name} must not contain embedded credentials"
        )));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(ServeError::Config(format!(
            "{field_name} must not contain query parameters or fragments"
        )));
    }

    Ok(url.as_str().trim_end_matches('/').to_owned())
}

fn validate_model_name(field_name: &str, name: &str) -> Result<(), ServeError> {
    if name.trim().is_empty() {
        return Err(ServeError::Config(format!(
            "{field_name} must not be empty"
        )));
    }
    if name.chars().any(char::is_control) {
        return Err(ServeError::Config(format!(
            "{field_name} must not contain control characters"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacted_secret_never_leaks_value_and_rejects_whitespace() -> Result<(), ServeError> {
        let secret = RedactedSecret::new("super-secret-token-123")?;
        assert_eq!(format!("{secret:?}"), "[REDACTED]");
        assert_eq!(format!("{secret}"), "[REDACTED]");
        assert_eq!(secret.as_bytes(), b"super-secret-token-123");

        assert!(RedactedSecret::new("").is_err());
        assert!(RedactedSecret::new("key with space").is_err());
        assert!(RedactedSecret::new("key\twith\ttab").is_err());
        assert!(RedactedSecret::new("key\nnewline").is_err());
        assert!(RedactedSecret::new(" leading").is_err());
        Ok(())
    }

    #[test]
    fn validate_cors_origin_accepts_bare_origins_and_rejects_wildcards_and_paths()
    -> Result<(), ServeError> {
        assert_eq!(
            validate_cors_origin("https://app.example.com/")?,
            "https://app.example.com"
        );
        assert_eq!(
            validate_cors_origin("http://localhost:3000")?,
            "http://localhost:3000"
        );
        for bad in [
            "",
            "*",
            "https://*.example.com",
            "https://app.example.com/subpath",
            "https://app.example.com?q=1",
            "https://app.example.com#frag",
            "https://user:pass@app.example.com",
            "http://localhost:3000\r\nX-Injected: 1",
            "ftp://example.com",
        ] {
            assert!(
                validate_cors_origin(bad).is_err(),
                "expected origin `{bad}` to be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn validate_backend_url_rejects_malformed_and_injectable_urls() -> Result<(), ServeError> {
        let bad_urls = [
            "",
            "ftp://127.0.0.1:8001",
            "http://127.0.0.1:8001\r\nX-Injected: 1",
            "http://127.0.0.1:8001?foo=bar",
            "http://127.0.0.1:8001?",
            "http://127.0.0.1:8001#frag",
            "http://127.0.0.1:8001#",
            "http://?",
            "http://user:pass@127.0.0.1:8001",
            "http://user@127.0.0.1:8001",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8001\\admin",
            "http://127.0.0.1:8001 path",
        ];
        for bad in bad_urls {
            assert!(
                validate_backend_url("stream_backend_url", bad).is_err(),
                "expected URL `{bad}` to be rejected"
            );
        }

        assert_eq!(
            validate_backend_url("stream_backend_url", "https://asr.example.com/")?,
            "https://asr.example.com"
        );
        assert_eq!(
            validate_backend_url("stream_backend_url", "http://127.0.0.1:8001/prefix/")?,
            "http://127.0.0.1:8001/prefix"
        );
        Ok(())
    }

    #[test]
    fn config_rejects_bad_limits() {
        let mut input = ServeConfigInput {
            max_upload_bytes: HARD_MAX_UPLOAD_BYTES + 1,
            ..ServeConfigInput::default()
        };
        assert!(ServeConfig::from_input(input.clone()).is_err());

        input.max_upload_bytes = DEFAULT_MAX_UPLOAD_BYTES;
        input.max_ws_buffer_bytes = MIN_WS_BUFFER_BYTES - 1;
        assert!(ServeConfig::from_input(input.clone()).is_err());

        input.max_ws_buffer_bytes = DEFAULT_MAX_WS_BUFFER_BYTES;
        input.api_key = Some(String::new());
        assert!(ServeConfig::from_input(input.clone()).is_err());

        input.api_key = Some("valid-key".to_owned());
        input.cascade.confidence_threshold = 1.5;
        assert!(ServeConfig::from_input(input).is_err());
    }

    #[test]
    fn config_and_input_debug_redact_all_api_keys() -> Result<(), ServeError> {
        let input = ServeConfigInput {
            stream_backend_url: "https://asr.example.com/".to_owned(),
            api_key: Some("my-top-secret-key".to_owned()),
            stream_api_key: Some("upstream-stream-secret".to_owned()),
            flagship_api_key: Some("upstream-flagship-secret".to_owned()),
            ..ServeConfigInput::default()
        };
        let input_debug = format!("{input:?}");
        assert!(!input_debug.contains("my-top-secret-key"));
        assert!(!input_debug.contains("upstream-stream-secret"));
        assert!(!input_debug.contains("upstream-flagship-secret"));
        assert!(input_debug.contains("[REDACTED]"));

        let cfg = ServeConfig::from_input(input)?;
        assert_eq!(cfg.stream_backend_url(), "https://asr.example.com");
        let cfg_debug = format!("{cfg:?}");
        assert!(!cfg_debug.contains("my-top-secret-key"));
        assert!(!cfg_debug.contains("upstream-stream-secret"));
        assert!(!cfg_debug.contains("upstream-flagship-secret"));
        assert!(cfg_debug.contains("[REDACTED]"));
        Ok(())
    }
}
