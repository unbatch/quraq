//! CLI binary entrypoint for the Quraq async cascade ASR gateway.

use std::env;
use std::fmt;
use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, ValueEnum};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use quraq_serve::{
    AppState, AsrBackend, CascadePolicy, HttpOpenAiBackend, ServeConfig, ServeConfigInput,
    ServeError, VadPolicy, build_router, config, vad,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum LogFormat {
    Json,
    Pretty,
}

#[derive(Debug, Parser)]
struct CascadeCliFlags {
    /// Confidence threshold below which stream drafts escalate to flagship (env: `QURAQ_CONFIDENCE_THRESHOLD`).
    #[arg(long)]
    confidence_threshold: Option<f32>,

    /// Refine finished WebSocket phrases only when the draft looks unreliable (env: `QURAQ_ALWAYS_REFINE_FINAL=false`).
    #[arg(long)]
    no_always_refine_final: bool,

    /// Disable escalation on mixed-script code-switching (env: `QURAQ_ESCALATE_CODE_SWITCH=false`).
    #[arg(long)]
    no_escalate_code_switch: bool,

    /// Disable escalation on repetition loops (env: `QURAQ_ESCALATE_REPETITION=false`).
    #[arg(long)]
    no_escalate_repetition: bool,
}

#[derive(Debug, Parser)]
struct VadCliFlags {
    /// Base normalized RMS threshold for streaming VAD (env: `QURAQ_VAD_ENERGY_THRESHOLD`).
    #[arg(long)]
    vad_energy_threshold: Option<f32>,

    /// Trailing silence duration in ms before finalizing a WebSocket utterance (env: `QURAQ_VAD_END_SILENCE_MS`).
    #[arg(long)]
    vad_end_silence_ms: Option<u32>,

    /// Minimum speech duration in ms required to emit a WebSocket utterance (env: `QURAQ_VAD_MIN_SPEECH_MS`).
    #[arg(long)]
    vad_min_speech_ms: Option<u32>,

    /// Disable adaptive noise-floor tracking in streaming VAD (env: `QURAQ_VAD_ADAPTIVE_NOISE_FLOOR=false`).
    #[arg(long)]
    no_vad_adaptive_noise_floor: bool,
}

#[derive(Parser)]
#[command(
    name = "quraq-serve",
    version,
    about = "Zero-GC async OpenAI-compatible HTTP and WebSocket dual-engine cascade ASR gateway."
)]
struct Cli {
    /// Listen socket address (env: `QURAQ_BIND`).
    #[arg(long)]
    bind: Option<SocketAddr>,

    /// Fast streaming ASR backend base URL (env: `QURAQ_STREAM_URL`).
    #[arg(long)]
    stream_url: Option<String>,

    /// Optional flagship refinement ASR backend base URL (env: `QURAQ_FLAGSHIP_URL`).
    #[arg(long)]
    flagship_url: Option<String>,

    /// Fast streaming model name (env: `QURAQ_STREAM_MODEL`).
    #[arg(long)]
    stream_model: Option<String>,

    /// Flagship refinement model name (env: `QURAQ_FLAGSHIP_MODEL`).
    #[arg(long)]
    flagship_model: Option<String>,

    /// Optional Bearer API key protecting `/v1/*` and `/metrics` (prefer env: `QURAQ_API_KEY`).
    #[arg(long)]
    api_key: Option<String>,

    /// Optional upstream Bearer API key for the streaming backend (prefer env: `QURAQ_STREAM_API_KEY`).
    #[arg(long)]
    stream_api_key: Option<String>,

    /// Optional upstream Bearer API key for the flagship backend (prefer env: `QURAQ_FLAGSHIP_API_KEY`).
    #[arg(long)]
    flagship_api_key: Option<String>,

    /// Comma-separated allow-list of CORS origins (env: `QURAQ_CORS_ORIGINS`, default empty = disabled).
    #[arg(long)]
    cors_origins: Option<String>,

    /// Enable `clean_speech` filler/stutter cleaning by default (env: `QURAQ_CLEAN_SPEECH`).
    #[arg(long)]
    clean_speech: bool,

    /// Allow unauthenticated access to `/metrics` even when `api_key` is set (env: `QURAQ_PUBLIC_METRICS`).
    #[arg(long)]
    public_metrics: bool,

    /// Maximum HTTP upload body size in bytes, capped at 100 MiB (env: `QURAQ_MAX_UPLOAD_BYTES`).
    #[arg(long)]
    max_upload_bytes: Option<usize>,

    /// Maximum concurrent WebSocket streaming sessions (env: `QURAQ_MAX_WS_SESSIONS`).
    #[arg(long)]
    max_ws_sessions: Option<usize>,

    /// Maximum buffered PCM bytes per utterance on WebSocket (env: `QURAQ_MAX_WS_BUFFER_BYTES`).
    #[arg(long)]
    max_ws_buffer_bytes: Option<usize>,

    /// Upstream backend request timeout in milliseconds (env: `QURAQ_BACKEND_TIMEOUT_MS`).
    #[arg(long)]
    backend_timeout_ms: Option<u64>,

    /// Cascade escalation flags.
    #[command(flatten)]
    cascade: CascadeCliFlags,

    /// Streaming VAD flags.
    #[command(flatten)]
    vad: VadCliFlags,

    /// Fail requests instead of returning stream draft when flagship fails transiently (env: `QURAQ_GRACEFUL_FALLBACK=false`).
    #[arg(long)]
    no_graceful_fallback: bool,

    /// Log output format: `json` or `pretty` (env: `QURAQ_LOG_FORMAT`).
    #[arg(long, value_enum)]
    log_format: Option<LogFormat>,
}

impl fmt::Debug for Cli {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cli")
            .field("bind", &self.bind)
            .field("stream_url", &self.stream_url)
            .field("flagship_url", &self.flagship_url)
            .field("stream_model", &self.stream_model)
            .field("flagship_model", &self.flagship_model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field(
                "stream_api_key",
                &self.stream_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "flagship_api_key",
                &self.flagship_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("cors_origins", &self.cors_origins)
            .field("clean_speech", &self.clean_speech)
            .field("public_metrics", &self.public_metrics)
            .field("max_upload_bytes", &self.max_upload_bytes)
            .field("max_ws_sessions", &self.max_ws_sessions)
            .field("max_ws_buffer_bytes", &self.max_ws_buffer_bytes)
            .field("backend_timeout_ms", &self.backend_timeout_ms)
            .field("cascade", &self.cascade)
            .field("vad", &self.vad)
            .field("no_graceful_fallback", &self.no_graceful_fallback)
            .field("log_format", &self.log_format)
            .finish()
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.trim().is_empty())
}

fn env_parse<T>(key: &str) -> Result<Option<T>, ServeError>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    match env_non_empty(key) {
        Some(raw) => raw
            .trim()
            .parse::<T>()
            .map(Some)
            .map_err(|err| ServeError::Config(format!("invalid env {key}: {err}"))),
        None => Ok(None),
    }
}

fn env_bool(key: &str) -> Result<Option<bool>, ServeError> {
    match env_non_empty(key) {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(Some(true)),
            "0" | "false" | "no" | "off" => Ok(Some(false)),
            _ => Err(ServeError::Config(format!(
                "invalid boolean value for env {key}"
            ))),
        },
        None => Ok(None),
    }
}

fn resolve_log_format(cli: &Cli) -> Result<LogFormat, ServeError> {
    if let Some(fmt) = cli.log_format {
        return Ok(fmt);
    }
    match env_non_empty("QURAQ_LOG_FORMAT") {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(LogFormat::Json),
            "pretty" => Ok(LogFormat::Pretty),
            other => Err(ServeError::Config(format!(
                "invalid QURAQ_LOG_FORMAT `{other}`; expected `json` or `pretty`"
            ))),
        },
        None => Ok(LogFormat::Json),
    }
}

fn parse_cors_origins_csv(raw: Option<String>) -> Vec<String> {
    let Some(csv) = raw else {
        return Vec::new();
    };
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn build_cascade_policy(flags: &CascadeCliFlags) -> Result<CascadePolicy, ServeError> {
    let confidence_threshold = match flags.confidence_threshold {
        Some(v) => v,
        None => {
            env_parse("QURAQ_CONFIDENCE_THRESHOLD")?.unwrap_or(config::DEFAULT_CONFIDENCE_THRESHOLD)
        }
    };
    let always_refine_final = if flags.no_always_refine_final {
        false
    } else {
        env_bool("QURAQ_ALWAYS_REFINE_FINAL")?.unwrap_or(true)
    };
    let escalate_on_code_switch = if flags.no_escalate_code_switch {
        false
    } else {
        env_bool("QURAQ_ESCALATE_CODE_SWITCH")?.unwrap_or(true)
    };
    let escalate_on_repetition_loop = if flags.no_escalate_repetition {
        false
    } else {
        env_bool("QURAQ_ESCALATE_REPETITION")?.unwrap_or(true)
    };
    Ok(CascadePolicy {
        confidence_threshold,
        escalate_on_code_switch,
        escalate_on_repetition_loop,
        always_refine_final,
    })
}

fn build_vad_policy(flags: &VadCliFlags) -> Result<VadPolicy, ServeError> {
    let energy_threshold_rms = match flags.vad_energy_threshold {
        Some(v) => v,
        None => {
            env_parse("QURAQ_VAD_ENERGY_THRESHOLD")?.unwrap_or(vad::DEFAULT_ENERGY_THRESHOLD_RMS)
        }
    };
    let end_silence_ms = match flags.vad_end_silence_ms {
        Some(v) => v,
        None => env_parse("QURAQ_VAD_END_SILENCE_MS")?.unwrap_or(vad::DEFAULT_END_SILENCE_MS),
    };
    let min_speech_ms = match flags.vad_min_speech_ms {
        Some(v) => v,
        None => env_parse("QURAQ_VAD_MIN_SPEECH_MS")?.unwrap_or(vad::DEFAULT_MIN_SPEECH_MS),
    };
    let adaptive_noise_floor = if flags.no_vad_adaptive_noise_floor {
        false
    } else {
        env_bool("QURAQ_VAD_ADAPTIVE_NOISE_FLOOR")?.unwrap_or(true)
    };
    Ok(VadPolicy {
        energy_threshold_rms,
        end_silence_ms,
        min_speech_ms,
        adaptive_noise_floor,
    })
}

fn build_config(cli: &Cli) -> Result<ServeConfig, ServeError> {
    let defaults = ServeConfigInput::default();
    let bind_addr = match cli.bind {
        Some(addr) => addr,
        None => env_parse("QURAQ_BIND")?.unwrap_or(defaults.bind_addr),
    };
    let stream_backend_url = cli
        .stream_url
        .clone()
        .or_else(|| env_non_empty("QURAQ_STREAM_URL"))
        .unwrap_or(defaults.stream_backend_url);
    let flagship_backend_url = cli
        .flagship_url
        .clone()
        .or_else(|| env_non_empty("QURAQ_FLAGSHIP_URL"));
    let stream_model_name = cli
        .stream_model
        .clone()
        .or_else(|| env_non_empty("QURAQ_STREAM_MODEL"))
        .unwrap_or_else(|| config::DEFAULT_STREAM_MODEL.to_owned());
    let flagship_model_name = cli
        .flagship_model
        .clone()
        .or_else(|| env_non_empty("QURAQ_FLAGSHIP_MODEL"))
        .unwrap_or_else(|| config::DEFAULT_FLAGSHIP_MODEL.to_owned());
    let api_key = cli
        .api_key
        .clone()
        .or_else(|| env_non_empty("QURAQ_API_KEY"));
    let stream_api_key = cli
        .stream_api_key
        .clone()
        .or_else(|| env_non_empty("QURAQ_STREAM_API_KEY"));
    let flagship_api_key = cli
        .flagship_api_key
        .clone()
        .or_else(|| env_non_empty("QURAQ_FLAGSHIP_API_KEY"));
    let cors_origins = parse_cors_origins_csv(
        cli.cors_origins
            .clone()
            .or_else(|| env_non_empty("QURAQ_CORS_ORIGINS")),
    );
    let clean_speech = cli.clean_speech || env_bool("QURAQ_CLEAN_SPEECH")?.unwrap_or(false);
    let public_metrics = cli.public_metrics || env_bool("QURAQ_PUBLIC_METRICS")?.unwrap_or(false);
    let max_upload_bytes = match cli.max_upload_bytes {
        Some(v) => v,
        None => env_parse("QURAQ_MAX_UPLOAD_BYTES")?.unwrap_or(defaults.max_upload_bytes),
    };
    let max_ws_sessions = match cli.max_ws_sessions {
        Some(v) => v,
        None => env_parse("QURAQ_MAX_WS_SESSIONS")?.unwrap_or(defaults.max_ws_sessions),
    };
    let max_ws_buffer_bytes = match cli.max_ws_buffer_bytes {
        Some(v) => v,
        None => env_parse("QURAQ_MAX_WS_BUFFER_BYTES")?.unwrap_or(defaults.max_ws_buffer_bytes),
    };
    let backend_timeout_ms = match cli.backend_timeout_ms {
        Some(v) => v,
        None => env_parse("QURAQ_BACKEND_TIMEOUT_MS")?.unwrap_or(defaults.backend_timeout_ms),
    };
    let graceful_fallback = if cli.no_graceful_fallback {
        false
    } else {
        env_bool("QURAQ_GRACEFUL_FALLBACK")?.unwrap_or(true)
    };

    ServeConfig::from_input(ServeConfigInput {
        bind_addr,
        stream_backend_url,
        flagship_backend_url,
        stream_model_name,
        flagship_model_name,
        api_key,
        stream_api_key,
        flagship_api_key,
        protect_metrics: !public_metrics,
        cors_origins,
        clean_speech,
        max_upload_bytes,
        max_ws_sessions,
        max_ws_buffer_bytes,
        backend_timeout_ms,
        cascade: build_cascade_policy(&cli.cascade)?,
        vad: build_vad_policy(&cli.vad)?,
        graceful_fallback,
    })
}

fn init_tracing(format: LogFormat) {
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("quraq_serve=info,axum=info"));
    match format {
        LogFormat::Json => {
            let _ = tracing_subscriber::fmt()
                .with_env_filter(env_filter)
                .json()
                .try_init();
        }
        LogFormat::Pretty => {
            let _ = tracing_subscriber::fmt()
                .with_env_filter(env_filter)
                .pretty()
                .try_init();
        }
    }
}

async fn wait_for_shutdown_signal(token: CancellationToken) {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            warn!(error = %err, "failed to listen for Ctrl+C signal");
            std::future::pending::<()>().await;
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                let _ = sigterm.recv().await;
            }
            Err(err) => {
                warn!(error = %err, "failed to install SIGTERM handler");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => info!("received Ctrl+C; initiating graceful shutdown"),
        () = terminate => info!("received SIGTERM; initiating graceful shutdown"),
    }
    token.cancel();
}

async fn run() -> Result<(), ServeError> {
    let cli = Cli::parse();
    let log_format = resolve_log_format(&cli)?;
    init_tracing(log_format);

    let cfg = build_config(&cli)?;
    let timeout = Duration::from_millis(cfg.backend_timeout_ms());

    let stream_backend: Arc<dyn AsrBackend> = Arc::new(
        HttpOpenAiBackend::new(cfg.stream_backend_url(), cfg.stream_model_name(), timeout)?
            .with_upstream_api_key(cfg.stream_api_key().cloned()),
    );

    let flagship_backend: Option<Arc<dyn AsrBackend>> = match cfg.flagship_backend_url() {
        Some(url) => Some(Arc::new(
            HttpOpenAiBackend::new(url, cfg.flagship_model_name(), timeout)?
                .with_upstream_api_key(cfg.flagship_api_key().cloned()),
        )),
        None => None,
    };

    let bind_addr = cfg.bind_addr();
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(
        cfg,
        stream_backend,
        flagship_backend,
        shutdown.clone(),
    ));
    let app = build_router(Arc::clone(&state));

    let listener = TcpListener::bind(bind_addr).await.map_err(|err| {
        ServeError::Internal(format!("failed to bind TCP listener on {bind_addr}: {err}"))
    })?;

    info!(
        bind_addr = %bind_addr,
        stream_url = state.config().stream_backend_url(),
        has_flagship = state.cascade().has_flagship(),
        auth_enabled = state.config().api_key().is_some(),
        protect_metrics = state.config().protect_metrics(),
        cors_enabled = !state.config().cors_origins().is_empty(),
        clean_speech_default = state.config().clean_speech(),
        max_upload_bytes = state.config().max_upload_bytes(),
        max_ws_sessions = state.config().max_ws_sessions(),
        "quraq-serve gateway listening"
    );

    let signal_token = shutdown.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal(signal_token).await;
    });

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown.cancelled_owned())
        .await
        .map_err(|err| ServeError::Internal(format!("HTTP server error: {err}")))?;

    info!("quraq-serve shutdown complete");
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(error = %err, "quraq-serve terminated with error");
            eprintln!("quraq-serve: {err}");
            ExitCode::FAILURE
        }
    }
}
