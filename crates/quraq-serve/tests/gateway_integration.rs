//! End-to-end HTTP and WebSocket integration tests for `quraq-serve`.

use std::error::Error;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::Multipart,
    http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header},
    response::IntoResponse,
    routing::{get, post},
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Error as WsError, Message as WsMessage, client::IntoClientRequest},
};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use quraq_serve::{
    AppState, AsrBackend, BoxFuture, CascadePolicy, HttpOpenAiBackend, MAX_BACKEND_RESPONSE_BYTES,
    RedactedSecret, ServeConfig, ServeConfigInput, ServeError, TranscriptionRequest,
    TranscriptionResult, WS_AUTH_SUBPROTOCOL, build_router,
};

type TestResult = Result<(), Box<dyn Error>>;

struct RecordedReq {
    language: Option<String>,
    prompt: Option<String>,
    clean_speech: bool,
}

struct MockBackend {
    model_name: String,
    text: String,
    language: Option<String>,
    confidence: Option<f32>,
    healthy: Arc<AtomicBool>,
    fail_with_timeout: bool,
    fail_http_status: Option<u16>,
    calls: Arc<AtomicUsize>,
    verify_wav_header: bool,
    delay: Duration,
    on_start: Option<Arc<Notify>>,
    verify_safe_filename: bool,
    recorded: Option<Arc<Mutex<Vec<RecordedReq>>>>,
}

impl MockBackend {
    fn new(model_name: &str, text: &str, confidence: Option<f32>) -> Self {
        Self {
            model_name: model_name.to_owned(),
            text: text.to_owned(),
            language: Some("kk".to_owned()),
            confidence,
            healthy: Arc::new(AtomicBool::new(true)),
            fail_with_timeout: false,
            fail_http_status: None,
            calls: Arc::new(AtomicUsize::new(0)),
            verify_wav_header: false,
            delay: Duration::ZERO,
            on_start: None,
            verify_safe_filename: false,
            recorded: None,
        }
    }

    fn with_health(mut self, healthy: Arc<AtomicBool>) -> Self {
        self.healthy = healthy;
        self
    }

    fn with_calls(mut self, calls: Arc<AtomicUsize>) -> Self {
        self.calls = calls;
        self
    }

    fn with_recorder(mut self, recorded: Arc<Mutex<Vec<RecordedReq>>>) -> Self {
        self.recorded = Some(recorded);
        self
    }

    fn failing_timeout(mut self) -> Self {
        self.fail_with_timeout = true;
        self
    }

    fn failing_http(mut self, status: u16) -> Self {
        self.fail_http_status = Some(status);
        self
    }

    fn verifying_wav(mut self) -> Self {
        self.verify_wav_header = true;
        self
    }

    fn with_delay_and_notify(mut self, delay: Duration, notify: Arc<Notify>) -> Self {
        self.delay = delay;
        self.on_start = Some(notify);
        self
    }

    fn verifying_safe_filename(mut self) -> Self {
        self.verify_safe_filename = true;
        self
    }
}

impl AsrBackend for MockBackend {
    fn name(&self) -> &str {
        &self.model_name
    }

    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> BoxFuture<'_, Result<TranscriptionResult, ServeError>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if let Some(rec) = &self.recorded
                && let Ok(mut guard) = rec.lock()
            {
                guard.push(RecordedReq {
                    language: req.language.clone(),
                    prompt: req.prompt.clone(),
                    clean_speech: req.clean_speech,
                });
            }
            if let Some(notify) = &self.on_start {
                notify.notify_waiters();
            }
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            if self.verify_safe_filename
                && (req.filename.contains('/')
                    || req.filename.contains('\\')
                    || req.filename.contains(".."))
            {
                return Err(ServeError::BadRequest(
                    "unsanitized filename reached backend".to_owned(),
                ));
            }
            if self.verify_wav_header {
                let bytes = req.audio_bytes.as_ref();
                if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
                    return Err(ServeError::BadRequest(
                        "expected valid 44-byte RIFF/WAVE header".to_owned(),
                    ));
                }
            }
            if self.fail_with_timeout {
                return Err(ServeError::BackendTimeout {
                    backend: self.model_name.clone(),
                    timeout_ms: 50,
                });
            }
            if let Some(status) = self.fail_http_status {
                return Err(ServeError::BackendHttp {
                    backend: self.model_name.clone(),
                    status,
                    detail: "simulated upstream error".to_owned(),
                });
            }
            Ok(TranscriptionResult {
                text: self.text.clone(),
                language: req.language.or_else(|| self.language.clone()),
                confidence: self.confidence,
                engine: self.model_name.clone(),
                escalated: false,
                fallback_used: false,
                duration_ms: 5,
            })
        })
    }

    fn health_check(&self) -> BoxFuture<'_, bool> {
        Box::pin(async move { self.healthy.load(Ordering::Relaxed) })
    }
}

fn build_multipart_body(
    boundary: &str,
    file_bytes: Option<&[u8]>,
    filename: &str,
    fields: &[(&str, &str)],
) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, val) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(val.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    if let Some(bytes) = file_bytes {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

fn multipart_request(
    uri: &str,
    auth: Option<&str>,
    file_bytes: Option<&[u8]>,
    fields: &[(&str, &str)],
) -> Result<Request<Body>, Box<dyn Error>> {
    multipart_request_with_filename(uri, auth, file_bytes, "sample.wav", fields)
}

fn multipart_request_with_filename(
    uri: &str,
    auth: Option<&str>,
    file_bytes: Option<&[u8]>,
    filename: &str,
    fields: &[(&str, &str)],
) -> Result<Request<Body>, Box<dyn Error>> {
    let boundary = "quraq-test-boundary-777";
    let payload = build_multipart_body(boundary, file_bytes, filename, fields);
    let mut builder = Request::builder().method("POST").uri(uri).header(
        header::CONTENT_TYPE,
        format!("multipart/form-data; boundary={boundary}"),
    );
    if let Some(token) = auth {
        builder = builder.header(header::AUTHORIZATION, token);
    }
    Ok(builder.body(Body::from(payload))?)
}

async fn read_json_body(body: Body) -> Result<Value, Box<dyn Error>> {
    let bytes = to_bytes(body, 2 * 1024 * 1024).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

async fn read_text_body(body: Body) -> Result<String, Box<dyn Error>> {
    let bytes = to_bytes(body, 2 * 1024 * 1024).await?;
    Ok(String::from_utf8(bytes.to_vec())?)
}

fn synth_tone_pcm(num_chunks: usize, chunk_bytes: usize, amplitude: i16) -> Vec<u8> {
    let total_samples = (num_chunks * chunk_bytes) / 2;
    let mut pcm = Vec::with_capacity(num_chunks * chunk_bytes);
    for idx in 0..total_samples {
        let sample = if idx % 2 == 0 { amplitude } else { -amplitude };
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    pcm
}

async fn spawn_test_server(
    state: Arc<AppState>,
) -> Result<(SocketAddr, tokio::task::JoinHandle<()>), Box<dyn Error>> {
    let shutdown = state.shutdown().clone();
    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(shutdown.cancelled_owned())
            .await;
    });
    Ok((addr, handle))
}

fn authed_ws_request(
    ws_url: &str,
    token: &str,
) -> Result<tokio_tungstenite::tungstenite::handshake::client::Request, Box<dyn Error>> {
    let mut req = ws_url.into_client_request()?;
    req.headers_mut()
        .insert(header::AUTHORIZATION, format!("Bearer {token}").parse()?);
    Ok(req)
}

#[tokio::test]
async fn healthz_and_readyz_remain_unauthenticated_probes() -> TestResult {
    let flagship_health = Arc::new(AtomicBool::new(true));
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "Сәлем", Some(0.95)));
    let flagship = Arc::new(
        MockBackend::new("quraq-1.7b", "Сәлем, әлем!", Some(0.99))
            .with_health(Arc::clone(&flagship_health)),
    );

    let cfg = ServeConfig::from_input(ServeConfigInput {
        api_key: Some("secret-prod-key-999".to_owned()),
        ..ServeConfigInput::default()
    })?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        stream,
        Some(flagship),
        CancellationToken::new(),
    )));

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/healthz").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        read_json_body(resp.into_body()).await?,
        json!({"status": "ok"})
    );

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/readyz").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        read_json_body(resp.into_body()).await?,
        json!({"status": "ready", "stream": true, "flagship": true})
    );

    flagship_health.store(false, Ordering::Relaxed);
    let resp = app
        .oneshot(Request::builder().uri("/readyz").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    Ok(())
}

#[tokio::test]
async fn bearer_auth_protects_v1_and_metrics_without_leaking_secret() -> TestResult {
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "Сәлем", Some(0.95)));
    let flagship = Arc::new(MockBackend::new("quraq-1.7b", "Сәлем, әлем!", Some(0.99)));

    let cfg = ServeConfig::from_input(ServeConfigInput {
        api_key: Some("secret-prod-key-999".to_owned()),
        protect_metrics: true,
        ..ServeConfigInput::default()
    })?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        stream,
        Some(flagship),
        CancellationToken::new(),
    )));

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty())?)
        .await?;
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        resp.headers()
            .get(header::WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok()),
        Some("Bearer")
    );
    assert!(
        !read_text_body(resp.into_body())
            .await?
            .contains("secret-prod-key-999")
    );

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::AUTHORIZATION, "Bearer secret-prod-key-999")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(ct.starts_with("text/plain; version=0.0.4"));
    assert!(
        read_text_body(resp.into_body())
            .await?
            .contains("quraq_requests_total")
    );

    for bad_auth in [
        None,
        Some("Bearer short"),
        Some("Bearer secret-prod-key-000"),
        Some("Basic dXNlcjpwYXNz"),
    ] {
        let req = multipart_request(
            "/v1/audio/transcriptions",
            bad_auth,
            Some(b"fake-wav"),
            &[("model", "quraq-auto")],
        )?;
        let resp = app.clone().oneshot(req).await?;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(
            !read_text_body(resp.into_body())
                .await?
                .contains("secret-prod-key-999")
        );
    }

    let req = multipart_request(
        "/v1/audio/transcriptions",
        Some("Bearer secret-prod-key-999"),
        Some(b"fake-wav"),
        &[("model", "quraq-auto")],
    )?;
    let resp = app.oneshot(req).await?;
    assert_eq!(resp.status(), StatusCode::OK);
    // A confident draft of an uploaded file is returned without a flagship call.
    assert_eq!(
        read_json_body(resp.into_body()).await?,
        json!({"text": "Сәлем"})
    );
    Ok(())
}

#[tokio::test]
async fn cors_preflight_and_browser_ws_subprotocol_auth() -> TestResult {
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "ok", Some(0.95)));
    let cfg = ServeConfig::from_input(ServeConfigInput {
        api_key: Some("browser-secret-77".to_owned()),
        cors_origins: vec!["https://studio.example.com".to_owned()],
        ..ServeConfigInput::default()
    })?;
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(cfg, stream, None, shutdown.clone()));
    let app = build_router(Arc::clone(&state));

    // OPTIONS preflight succeeds BEFORE auth middleware with 204 and exact matched origin.
    let preflight = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/v1/audio/transcriptions")
                .header(header::ORIGIN, "https://studio.example.com")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        preflight
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("https://studio.example.com")
    );
    assert_eq!(
        preflight
            .headers()
            .get(header::VARY)
            .and_then(|v| v.to_str().ok()),
        Some("Origin")
    );

    // Disallowed Origin receives no Access-Control-Allow-Origin.
    let disallowed = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/v1/audio/transcriptions")
                .header(header::ORIGIN, "https://evil.example.com")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(disallowed.status(), StatusCode::NO_CONTENT);
    assert!(
        disallowed
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );

    // Duplicate Origin headers must not match.
    let duplicate_origin = app
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/v1/audio/transcriptions")
                .header(header::ORIGIN, "https://studio.example.com")
                .header(header::ORIGIN, "https://evil.example.com")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(duplicate_origin.status(), StatusCode::NO_CONTENT);
    assert!(
        duplicate_origin
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );

    // Browser WS subprotocol auth (`quraq-v1, bearer.<token>`): echoes ONLY `quraq-v1`.
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    let mut bad_req = ws_url.as_str().into_client_request()?;
    bad_req.headers_mut().insert(
        header::SEC_WEBSOCKET_PROTOCOL,
        "quraq-v1, bearer.wrong-key".parse()?,
    );
    match connect_async(bad_req).await {
        Err(WsError::Http(resp)) => assert_eq!(resp.status(), StatusCode::UNAUTHORIZED),
        other => return Err(format!("expected 401 for wrong subprotocol, got {other:?}").into()),
    }

    let mut good_req = ws_url.as_str().into_client_request()?;
    good_req.headers_mut().insert(
        header::SEC_WEBSOCKET_PROTOCOL,
        "quraq-v1, bearer.browser-secret-77".parse()?,
    );
    let (mut ws, resp) = connect_async(good_req).await?;
    let echoed = resp
        .headers()
        .get(header::SEC_WEBSOCKET_PROTOCOL)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert_eq!(echoed, WS_AUTH_SUBPROTOCOL);
    assert!(!echoed.contains("browser-secret-77"));

    let _ = ws.close(None).await;
    shutdown.cancel();
    let _ = server_task.await;
    Ok(())
}

#[tokio::test]
async fn transcriptions_formats_validation_and_body_limit() -> TestResult {
    let stream = Arc::new(
        MockBackend::new("quraq-stream-0.6b", "Сәлем, Қазақстан!", Some(0.92))
            .verifying_safe_filename(),
    );
    let cfg = ServeConfig::from_input(ServeConfigInput {
        max_upload_bytes: 1024,
        ..ServeConfigInput::default()
    })?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        stream,
        None,
        CancellationToken::new(),
    )));

    let resp = app
        .clone()
        .oneshot(multipart_request_with_filename(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav-bytes"),
            "../../etc/secret.wav",
            &[("response_format", "json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        read_json_body(resp.into_body()).await?,
        json!({"text": "Сәлем, Қазақстан!"})
    );

    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav-bytes"),
            &[("response_format", "text")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(read_text_body(resp.into_body()).await?, "Сәлем, Қазақстан!");

    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav-bytes"),
            &[("response_format", "verbose_json"), ("language", "kk")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let verbose = read_json_body(resp.into_body()).await?;
    assert_eq!(verbose["task"], "transcribe");
    assert_eq!(verbose["text"], "Сәлем, Қазақстан!");
    assert_eq!(verbose["language"], "kk");
    assert_eq!(verbose["engine"], "quraq-stream-0.6b");
    assert_eq!(verbose["escalated"], false);
    assert_eq!(verbose["fallback_used"], false);

    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            None,
            &[("model", "quraq-stream-0.6b")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b""),
            &[],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    let oversized = vec![b'A'; 4096];
    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(&oversized),
            &[],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    Ok(())
}

#[tokio::test]
async fn metadata_length_caps_nul_rejection_and_non_reflecting_errors() -> TestResult {
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "ok", Some(0.9)));
    let cfg = ServeConfig::from_input(ServeConfigInput::default())?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        stream,
        None,
        CancellationToken::new(),
    )));

    let long_lang = "k".repeat(64);
    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[("language", &long_lang)],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    let long_prompt = "p".repeat(20 * 1024);
    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[("prompt", &long_prompt)],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // NUL byte in prompt rejected.
    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[("prompt", "bad\0prompt")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // Invalid boolean for clean_speech rejected.
    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[("clean_speech", "maybe")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[("response_format", "REFLECT_SENTINEL_123")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = read_text_body(resp.into_body()).await?;
    assert!(!body.contains("REFLECT_SENTINEL_123"));
    Ok(())
}

#[tokio::test]
async fn openai_sdk_model_routing_and_clean_speech_defaults() -> TestResult {
    let stream_calls = Arc::new(AtomicUsize::new(0));
    let flagship_calls = Arc::new(AtomicUsize::new(0));
    let recorded = Arc::new(Mutex::new(Vec::new()));

    let stream = Arc::new(
        MockBackend::new("quraq-stream-0.6b", "draft", Some(0.95))
            .with_calls(Arc::clone(&stream_calls))
            .with_recorder(Arc::clone(&recorded)),
    );
    let flagship = Arc::new(
        MockBackend::new("quraq-1.7b", "refined", Some(0.99))
            .with_calls(Arc::clone(&flagship_calls))
            .with_recorder(Arc::clone(&recorded)),
    );
    let cfg = ServeConfig::from_input(ServeConfigInput {
        clean_speech: true,
        ..ServeConfigInput::default()
    })?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        stream,
        Some(flagship),
        CancellationToken::new(),
    )));

    // `model=quraq-stream-0.6b` routes directly to Stream (flagship not called) and inherits global clean_speech=true.
    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[
                ("model", "quraq-stream-0.6b"),
                ("response_format", "verbose_json"),
            ],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["engine"], "quraq-stream-0.6b");
    assert_eq!(stream_calls.load(Ordering::Relaxed), 1);
    assert_eq!(flagship_calls.load(Ordering::Relaxed), 0);

    // `model=quraq-1.7b` routes directly to Flagship (stream not called) and explicit clean_speech=false overrides default.
    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"wav"),
            &[
                ("model", "quraq-1.7b"),
                ("clean_speech", "false"),
                ("response_format", "verbose_json"),
            ],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["engine"], "quraq-1.7b");
    assert_eq!(stream_calls.load(Ordering::Relaxed), 1);
    assert_eq!(flagship_calls.load(Ordering::Relaxed), 1);

    let guard = recorded.lock().map_err(|_| "mutex poisoned")?;
    assert_eq!(guard.len(), 2);
    assert!(guard[0].clean_speech);
    assert!(!guard[1].clean_speech);
    Ok(())
}

#[tokio::test]
async fn cascade_escalates_on_low_confidence_and_code_switching() -> TestResult {
    let policy = CascadePolicy::default();

    let low_conf_stream = Arc::new(MockBackend::new(
        "quraq-stream-0.6b",
        "Жаңалықтар",
        Some(0.61),
    ));
    let flagship = Arc::new(MockBackend::new(
        "quraq-1.7b",
        "Жаңалықтар бүгін шықты.",
        Some(0.97),
    ));
    let cfg = ServeConfig::from_input(ServeConfigInput {
        cascade: policy.clone(),
        ..ServeConfigInput::default()
    })?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        low_conf_stream,
        Some(flagship),
        CancellationToken::new(),
    )));

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[("response_format", "verbose_json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["engine"], "quraq-1.7b");
    assert_eq!(body["escalated"], true);

    let cs_stream = Arc::new(MockBackend::new(
        "quraq-stream-0.6b",
        "Біз Kubernetes-те серверді іске қостық",
        Some(0.95),
    ));
    let flagship_calls = Arc::new(AtomicUsize::new(0));
    let cs_flagship = Arc::new(
        MockBackend::new(
            "quraq-1.7b",
            "Біз Kubernetes-те серверді сәтті іске қостық.",
            Some(0.99),
        )
        .with_calls(Arc::clone(&flagship_calls)),
    );
    let cfg = ServeConfig::from_input(ServeConfigInput {
        cascade: policy,
        ..ServeConfigInput::default()
    })?;
    let app = build_router(Arc::new(AppState::new(
        cfg,
        cs_stream,
        Some(cs_flagship),
        CancellationToken::new(),
    )));

    let resp = app
        .clone()
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[("response_format", "verbose_json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["escalated"], true);
    assert_eq!(flagship_calls.load(Ordering::Relaxed), 1);

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[
                ("response_format", "verbose_json"),
                ("cascade_mode", "stream"),
            ],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["escalated"], false);
    assert_eq!(body["engine"], "quraq-stream-0.6b");
    assert_eq!(flagship_calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn cascade_graceful_fallback_returns_stream_draft_on_flagship_timeout() -> TestResult {
    let stream = Arc::new(MockBackend::new(
        "quraq-stream-0.6b",
        "Kaspi-ден төлем келді",
        Some(0.85),
    ));
    let failing_flagship =
        Arc::new(MockBackend::new("quraq-1.7b", "unused", Some(0.99)).failing_timeout());
    let cfg = ServeConfig::from_input(ServeConfigInput {
        graceful_fallback: true,
        ..ServeConfigInput::default()
    })?;
    let state = Arc::new(AppState::new(
        cfg,
        stream,
        Some(failing_flagship),
        CancellationToken::new(),
    ));
    let app = build_router(Arc::clone(&state));

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[("response_format", "verbose_json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["text"], "Kaspi-ден төлем келді");
    assert_eq!(body["engine"], "quraq-stream-0.6b");
    assert_eq!(body["escalated"], false);
    assert_eq!(body["fallback_used"], true);
    assert_eq!(state.metrics().snapshot().fallbacks_total, 1);
    assert_eq!(state.metrics().snapshot().escalations_total, 1);
    Ok(())
}

#[tokio::test]
async fn cascade_selective_fallback_silence_skip_and_non_empty_draft_guard() -> TestResult {
    // 1. Confirmed empty stream draft (`""`, confidence=None) does NOT escalate to flagship.
    let silent_stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "", None));
    let flagship_calls = Arc::new(AtomicUsize::new(0));
    let hallucinating_flagship = Arc::new(
        MockBackend::new("quraq-1.7b", "Спасибо за просмотр!", Some(0.9))
            .with_calls(Arc::clone(&flagship_calls)),
    );
    let app = build_router(Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput::default())?,
        silent_stream,
        Some(hallucinating_flagship),
        CancellationToken::new(),
    )));
    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"silence"),
            &[("response_format", "verbose_json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["text"], "");
    assert_eq!(flagship_calls.load(Ordering::Relaxed), 0);

    // 2. Flagship returning empty text for non-empty stream draft keeps the non-empty draft.
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "Сәлем!", Some(0.88)));
    let empty_flagship = Arc::new(MockBackend::new("quraq-1.7b", "   ", Some(0.5)));
    let app = build_router(Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput::default())?,
        stream,
        Some(empty_flagship),
        CancellationToken::new(),
    )));
    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[("response_format", "verbose_json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["text"], "Сәлем!");
    assert_eq!(body["fallback_used"], true);

    // 3. Flagship 400/415/422 is NOT swallowed by graceful_fallback and propagates exact HTTP 4xx.
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "draft", Some(0.9)));
    let bad_flagship = Arc::new(MockBackend::new("quraq-1.7b", "x", None).failing_http(415));
    let app = build_router(Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput {
            graceful_fallback: true,
            ..ServeConfigInput::default()
        })?,
        stream,
        Some(bad_flagship),
        CancellationToken::new(),
    )));
    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    Ok(())
}

#[tokio::test]
async fn upload_draft_without_confidence_escalates_to_flagship() -> TestResult {
    // A non-empty draft whose backend reports no confidence counts as unreliable.
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "ұзақ жазба", None));
    let flagship = Arc::new(MockBackend::new("quraq-1.7b", "Ұзақ жазба.", None));
    let app = build_router(Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput::default())?,
        stream,
        Some(flagship),
        CancellationToken::new(),
    )));
    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            None,
            Some(b"audio"),
            &[("response_format", "verbose_json")],
        )?)
        .await?;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json_body(resp.into_body()).await?;
    assert_eq!(body["engine"], "quraq-1.7b");
    assert_eq!(body["escalated"], true);
    Ok(())
}

async fn send_ws_json<S>(ws: &mut S, value: &Value) -> TestResult
where
    S: SinkExt<WsMessage, Error = WsError> + Unpin,
{
    ws.send(WsMessage::Text(value.to_string().into())).await?;
    Ok(())
}

async fn recv_ws_json<S>(ws: &mut S) -> Result<Value, Box<dyn Error>>
where
    S: StreamExt<Item = Result<WsMessage, WsError>> + Unpin,
{
    let msg = tokio::time::timeout(Duration::from_secs(5), ws.next()).await?;
    let Some(Ok(WsMessage::Text(txt))) = msg else {
        return Err("expected JSON text event from WebSocket".into());
    };
    Ok(serde_json::from_str(&txt)?)
}

#[tokio::test]
async fn websocket_streams_partial_escalated_final_null_config_and_empty_flush() -> TestResult {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let stream = Arc::new(
        MockBackend::new("quraq-stream-0.6b", "Қазақстан Kaspi-ден", Some(0.82))
            .verifying_wav()
            .with_recorder(Arc::clone(&recorded)),
    );
    let flagship = Arc::new(
        MockBackend::new(
            "quraq-1.7b",
            "Қазақстанда Kaspi-ден төлем расталды.",
            Some(0.98),
        )
        .verifying_wav(),
    );

    let cfg = ServeConfig::from_input(ServeConfigInput {
        api_key: Some("ws-token-42".to_owned()),
        ..ServeConfigInput::default()
    })?;
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(cfg, stream, Some(flagship), shutdown.clone()));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    match connect_async(&ws_url).await {
        Err(WsError::Http(resp)) => assert_eq!(resp.status(), StatusCode::UNAUTHORIZED),
        other => return Err(format!("expected HTTP 401 on unauth WS, got {other:?}").into()),
    }

    let (mut ws, _) = connect_async(authed_ws_request(&ws_url, "ws-token-42")?).await?;
    send_ws_json(
        &mut ws,
        &json!({"type": "config", "language": "kk", "prompt": "Kaspi", "clean_speech": true}),
    )
    .await?;

    // Empty flush emits explicit `{"type":"flushed","empty":true}` ack.
    send_ws_json(&mut ws, &json!({"type": "flush"})).await?;
    assert_eq!(
        recv_ws_json(&mut ws).await?,
        json!({"type": "flushed", "empty": true})
    );

    // NUL byte in WS config prompt returns bad_request error event.
    send_ws_json(&mut ws, &json!({"type": "config", "prompt": "bad\0prompt"})).await?;
    let nul_err = recv_ws_json(&mut ws).await?;
    assert_eq!(nul_err["type"], "error");
    assert_eq!(nul_err["code"], "bad_request");

    // Speech chunk -> await Partial -> silence chunks -> await escalated Final.
    let chunk_bytes = 10_240usize;
    ws.send(WsMessage::Binary(
        synth_tone_pcm(2, chunk_bytes, 9_000).into(),
    ))
    .await?;
    let partial_ev = recv_ws_json(&mut ws).await?;
    assert_eq!(partial_ev["type"], "partial");
    assert_eq!(partial_ev["engine"], "quraq-stream-0.6b");
    assert_eq!(partial_ev["language"], "kk");

    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;
    let final_ev = recv_ws_json(&mut ws).await?;
    assert_eq!(final_ev["type"], "final");
    assert_eq!(final_ev["engine"], "quraq-1.7b");
    assert_eq!(final_ev["escalated"], true);

    // Clear `language` & `prompt` via explicit JSON null, then flush a new speech chunk.
    send_ws_json(
        &mut ws,
        &json!({"type": "config", "language": null, "prompt": null, "clean_speech": false}),
    )
    .await?;
    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    send_ws_json(&mut ws, &json!({"type": "flush"})).await?;

    let mut flushed_final = false;
    for _ in 0..2 {
        let ev = recv_ws_json(&mut ws).await?;
        if ev["type"] == "final" {
            flushed_final = true;
            assert_eq!(ev["forced_endpoint"], false);
            break;
        }
    }
    assert!(flushed_final);

    let _ = ws.close(None).await;
    drop(ws);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(state.metrics().snapshot().ws_active_sessions, 0);
    assert_eq!(state.metrics().snapshot().ws_utterances_total, 2);

    shutdown.cancel();
    let _ = server_task.await;

    let guard = recorded.lock().map_err(|_| "mutex poisoned")?;
    assert_eq!(guard[0].language.as_deref(), Some("kk"));
    assert_eq!(guard[0].prompt.as_deref(), Some("Kaspi"));
    assert!(guard[0].clean_speech);
    let last = guard.last().ok_or("empty recorder")?;
    assert_eq!(last.language, None);
    assert_eq!(last.prompt, None);
    assert!(!last.clean_speech);
    Ok(())
}

#[tokio::test]
async fn websocket_non_blocking_suppresses_flagship_partials_and_aborts_on_disconnect() -> TestResult
{
    let flagship_calls = Arc::new(AtomicUsize::new(0));
    let stream_started = Arc::new(Notify::new());

    let slow_stream = Arc::new(
        MockBackend::new("quraq-stream-0.6b", "slow", Some(0.9))
            .with_delay_and_notify(Duration::from_secs(10), Arc::clone(&stream_started)),
    );
    let fast_flagship = Arc::new(
        MockBackend::new("quraq-1.7b", "flagship-only", Some(0.99))
            .with_calls(Arc::clone(&flagship_calls)),
    );
    let cfg = ServeConfig::from_input(ServeConfigInput {
        max_ws_sessions: 1,
        ..ServeConfigInput::default()
    })?;
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(
        cfg,
        slow_stream,
        Some(fast_flagship),
        shutdown.clone(),
    ));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    // 1. In CascadeMode::Flagship, intermediate partials are suppressed; only Final invokes flagship.
    let (mut ws, _) = connect_async(&ws_url).await?;
    ws.send(WsMessage::Text(
        json!({"type": "config", "cascade_mode": "flagship"})
            .to_string()
            .into(),
    ))
    .await?;
    let chunk_bytes = 10_240usize;
    ws.send(WsMessage::Binary(
        synth_tone_pcm(2, chunk_bytes, 10_000).into(),
    ))
    .await?;
    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;
    let ev_msg = tokio::time::timeout(Duration::from_secs(5), ws.next()).await?;
    let Some(Ok(WsMessage::Text(txt))) = ev_msg else {
        return Err("expected final event in flagship mode".into());
    };
    let ev: Value = serde_json::from_str(&txt)?;
    assert_eq!(ev["type"], "final");
    assert_eq!(ev["engine"], "quraq-1.7b");
    assert_eq!(flagship_calls.load(Ordering::Relaxed), 1);

    // 2. Switch back to `stream` mode (10 s slow backend), trigger in-flight partial, then disconnect:
    //    session must abort immediately and release `max_ws_sessions = 1` permit well under 1 s!
    ws.send(WsMessage::Text(
        json!({"type": "config", "cascade_mode": "stream"})
            .to_string()
            .into(),
    ))
    .await?;
    let notified = stream_started.notified();
    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    tokio::time::timeout(Duration::from_secs(2), notified).await?;

    let disconnect_time = Instant::now();
    let _ = ws.close(None).await;
    drop(ws);

    // Permit must become available immediately instead of waiting 10 s.
    let mut reconnected = false;
    for _ in 0..20 {
        if let Ok((mut ws2, _)) = connect_async(&ws_url).await {
            let _ = ws2.close(None).await;
            reconnected = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(reconnected);
    assert!(disconnect_time.elapsed() < Duration::from_secs(2));

    shutdown.cancel();
    let _ = server_task.await;
    Ok(())
}

#[tokio::test]
async fn websocket_cancels_stale_inflight_partial_when_final_arrives() -> TestResult {
    let partial_started = Arc::new(Notify::new());
    // Stream backend sleeps 150 ms so the partial is still in-flight when silence finalizes;
    // Flagship is instant so Final completes before the stale partial could ever finish.
    let slow_stream = Arc::new(
        MockBackend::new("quraq-stream-0.6b", "stale-partial", Some(0.9))
            .with_delay_and_notify(Duration::from_millis(150), Arc::clone(&partial_started)),
    );
    let fast_flagship = Arc::new(MockBackend::new("quraq-1.7b", "fresh-final", Some(0.99)));
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput::default())?,
        slow_stream,
        Some(fast_flagship),
        shutdown.clone(),
    ));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    let (mut ws, _) = connect_async(&ws_url).await?;
    let chunk_bytes = 10_240usize;
    let notified = partial_started.notified();
    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    tokio::time::timeout(Duration::from_secs(2), notified).await?;

    // Send trailing silence while partial is still in-flight: stale partial must be cancelled
    // and the ONLY event emitted must be `final`.
    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;

    let first_ev = tokio::time::timeout(Duration::from_secs(5), ws.next()).await?;
    let Some(Ok(WsMessage::Text(txt))) = first_ev else {
        return Err("expected final event".into());
    };
    let ev: Value = serde_json::from_str(&txt)?;
    assert_eq!(ev["type"], "final");
    assert_eq!(ev["text"], "fresh-final");

    // Verify no stale partial arrives after `final`.
    let trailing = tokio::time::timeout(Duration::from_millis(250), ws.next()).await;
    assert!(
        trailing.is_err(),
        "no stale partial may arrive after final; got {trailing:?}"
    );

    let _ = ws.close(None).await;
    shutdown.cancel();
    let _ = server_task.await;
    Ok(())
}

#[tokio::test]
async fn websocket_enforces_session_semaphore_and_buffer_dos_limit() -> TestResult {
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "ok", Some(0.9)).verifying_wav());
    let cfg = ServeConfig::from_input(ServeConfigInput {
        api_key: Some("ws-cap-key".to_owned()),
        max_ws_sessions: 1,
        max_ws_buffer_bytes: 65_536,
        ..ServeConfigInput::default()
    })?;
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(cfg, stream, None, shutdown.clone()));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    let (mut ws1, _) = connect_async(authed_ws_request(&ws_url, "ws-cap-key")?).await?;

    match connect_async(authed_ws_request(&ws_url, "ws-cap-key")?).await {
        Err(WsError::Http(resp)) => assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE),
        other => return Err(format!("expected HTTP 503 when saturated, got {other:?}").into()),
    }

    ws1.send(WsMessage::Binary(vec![0x55u8; 80_000].into()))
        .await?;
    let reply = tokio::time::timeout(Duration::from_secs(5), ws1.next()).await?;
    let Some(Ok(WsMessage::Text(err_txt))) = reply else {
        return Err("expected payload_too_large JSON error event".into());
    };
    let err_event: Value = serde_json::from_str(&err_txt)?;
    assert_eq!(err_event["type"], "error");
    assert_eq!(err_event["code"], "payload_too_large");

    let _ = ws1.close(None).await;
    drop(ws1);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(state.metrics().snapshot().ws_active_sessions, 0);

    let (mut ws3, _) = connect_async(authed_ws_request(&ws_url, "ws-cap-key")?).await?;
    let _ = ws3.close(None).await;

    shutdown.cancel();
    let _ = server_task.await;
    Ok(())
}

#[tokio::test]
async fn websocket_graceful_shutdown_aborts_inflight_slow_backend_quickly() -> TestResult {
    let started = Arc::new(Notify::new());
    let slow_stream = Arc::new(
        MockBackend::new("quraq-stream-0.6b", "slow", Some(0.9))
            .with_delay_and_notify(Duration::from_secs(10), Arc::clone(&started)),
    );
    let cfg = ServeConfig::from_input(ServeConfigInput::default())?;
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(cfg, slow_stream, None, shutdown.clone()));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    let (mut ws, _) = connect_async(&ws_url).await?;
    let notified = started.notified();
    ws.send(WsMessage::Binary(synth_tone_pcm(1, 10_240, 10_000).into()))
        .await?;

    tokio::time::timeout(Duration::from_secs(2), notified).await?;

    let cancel_time = Instant::now();
    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(3), server_task).await??;
    assert!(cancel_time.elapsed() < Duration::from_secs(3));
    drop(ws);
    Ok(())
}

#[tokio::test]
async fn websocket_defers_flush_ack_until_inflight_final_drains() -> TestResult {
    let started = Arc::new(Notify::new());
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "draft", Some(0.9)));
    let slow_flagship = Arc::new(
        MockBackend::new("quraq-1.7b", "final-text", Some(0.99))
            .with_delay_and_notify(Duration::from_millis(150), Arc::clone(&started)),
    );
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput::default())?,
        stream,
        Some(slow_flagship),
        shutdown.clone(),
    ));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    let (mut ws, _) = connect_async(&ws_url).await?;
    send_ws_json(
        &mut ws,
        &json!({"type": "config", "cascade_mode": "flagship"}),
    )
    .await?;

    let chunk_bytes = 10_240usize;
    let notified = started.notified();
    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;
    tokio::time::timeout(Duration::from_secs(2), notified).await?;

    // Send `flush` while `in_flight_final` is still running and VAD is empty.
    send_ws_json(&mut ws, &json!({"type": "flush"})).await?;

    // `final` MUST arrive strictly before `flushed`.
    let first = recv_ws_json(&mut ws).await?;
    let second = recv_ws_json(&mut ws).await?;
    assert_eq!(first["type"], "final");
    assert_eq!(first["text"], "final-text");
    assert_eq!(second, json!({"type": "flushed", "empty": true}));

    let _ = ws.close(None).await;
    shutdown.cancel();
    let _ = server_task.await;
    Ok(())
}

#[tokio::test]
async fn websocket_atomic_config_rejection_and_queued_final_snapshot() -> TestResult {
    let started = Arc::new(Notify::new());
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let stream = Arc::new(MockBackend::new("quraq-stream-0.6b", "draft", Some(0.9)));
    let slow_flagship = Arc::new(
        MockBackend::new("quraq-1.7b", "ok", Some(0.99))
            .with_delay_and_notify(Duration::from_millis(120), Arc::clone(&started))
            .with_recorder(Arc::clone(&recorded)),
    );
    let shutdown = CancellationToken::new();
    let state = Arc::new(AppState::new(
        ServeConfig::from_input(ServeConfigInput::default())?,
        stream,
        Some(slow_flagship),
        shutdown.clone(),
    ));
    let (addr, server_task) = spawn_test_server(Arc::clone(&state)).await?;
    let ws_url = format!("ws://{addr}/v1/stream");

    let (mut ws, _) = connect_async(&ws_url).await?;
    send_ws_json(
        &mut ws,
        &json!({"type": "config", "language": "kk", "cascade_mode": "flagship"}),
    )
    .await?;

    // Invalid config with both valid `language: "ru"` and invalid `prompt` must NOT mutate language.
    send_ws_json(
        &mut ws,
        &json!({"type": "config", "language": "ru", "prompt": "bad\0nul"}),
    )
    .await?;
    let err_ev = recv_ws_json(&mut ws).await?;
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["code"], "bad_request");

    // Enqueue Utterance #1 (starts in_flight_final) + Utterance #2 (queued in pending_finals)
    // while `language == "kk"`, then immediately change `language` to `"en"` before #2 runs.
    let chunk_bytes = 10_240usize;
    let notified = started.notified();
    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;
    tokio::time::timeout(Duration::from_secs(2), notified).await?;

    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;
    send_ws_json(&mut ws, &json!({"type": "config", "language": "en"})).await?;

    // Utterance #3 uses the new language `"en"`.
    ws.send(WsMessage::Binary(
        synth_tone_pcm(1, chunk_bytes, 10_000).into(),
    ))
    .await?;
    ws.send(WsMessage::Binary(vec![0u8; chunk_bytes * 2].into()))
        .await?;

    for _ in 0..3 {
        let ev = recv_ws_json(&mut ws).await?;
        assert_eq!(ev["type"], "final");
    }

    let _ = ws.close(None).await;
    shutdown.cancel();
    let _ = server_task.await;

    let guard = recorded.lock().map_err(|_| "mutex poisoned")?;
    assert_eq!(guard.len(), 3);
    assert_eq!(guard[0].language.as_deref(), Some("kk"));
    assert_eq!(guard[1].language.as_deref(), Some("kk"));
    assert_eq!(guard[2].language.as_deref(), Some("en"));
    Ok(())
}

#[tokio::test]
async fn http_openai_backend_roundtrip_clean_speech_upstream_auth_and_health() -> TestResult {
    let seen_clean_values: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let saw_auth = Arc::new(AtomicBool::new(false));
    let clean_log = Arc::clone(&seen_clean_values);
    let auth_flag = Arc::clone(&saw_auth);

    let fake_transcribe = move |headers: HeaderMap, mut mp: Multipart| {
        let cl = Arc::clone(&clean_log);
        let af = Arc::clone(&auth_flag);
        async move {
            if headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                == Some("Bearer upstream-secret-99")
            {
                af.store(true, Ordering::Relaxed);
            }
            while let Ok(Some(field)) = mp.next_field().await {
                if field.name() == Some("clean_speech")
                    && let Ok(val) = field.text().await
                    && let Ok(mut guard) = cl.lock()
                {
                    guard.push(val);
                }
            }
            Json(json!({
                "text": "Сәлем, Quraq!",
                "language": "kk",
                "confidence": 0.94
            }))
        }
    };

    let mock_upstream = Router::new()
        .route("/v1/audio/transcriptions", post(fake_transcribe))
        .route("/healthz", get(|| async { StatusCode::OK }));

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let shutdown = CancellationToken::new();
    let server_shutdown = shutdown.clone();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_upstream)
            .with_graceful_shutdown(server_shutdown.cancelled_owned())
            .await;
    });

    let backend = HttpOpenAiBackend::new(
        format!("http://{addr}"),
        "quraq-stream-0.6b",
        Duration::from_secs(5),
    )?
    .with_upstream_api_key(Some(RedactedSecret::new("upstream-secret-99")?));
    assert!(backend.health_check().await);

    let result = backend
        .transcribe(TranscriptionRequest {
            audio_bytes: bytes::Bytes::from_static(b"RIFF....WAVE"),
            filename: "clip.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: Some("kk".to_owned()),
            prompt: Some("Quraq".to_owned()),
            clean_speech: true,
        })
        .await?;
    assert_eq!(result.text, "Сәлем, Quraq!");
    assert_eq!(result.language.as_deref(), Some("kk"));
    assert_eq!(result.confidence, Some(0.94));
    assert_eq!(result.engine, "quraq-stream-0.6b");
    assert!(saw_auth.load(Ordering::Relaxed));

    // Explicit `clean_speech: false` MUST transmit `"clean_speech" = "false"` on the wire.
    let _ = backend
        .transcribe(TranscriptionRequest {
            audio_bytes: bytes::Bytes::from_static(b"RIFF....WAVE"),
            filename: "clip2.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: None,
            prompt: None,
            clean_speech: false,
        })
        .await?;

    shutdown.cancel();
    let _ = handle.await;

    let clean_vals = seen_clean_values.lock().map_err(|_| "mutex poisoned")?;
    assert_eq!(*clean_vals, vec!["true".to_owned(), "false".to_owned()]);
    Ok(())
}

#[tokio::test]
async fn http_openai_backend_rejects_oversized_response_and_redirects() -> TestResult {
    let trap_hit = Arc::new(AtomicBool::new(false));
    let trap_flag = Arc::clone(&trap_hit);

    let oversized_router = Router::new().route(
        "/v1/audio/transcriptions",
        post(|| async move {
            let huge = "x".repeat(MAX_BACKEND_RESPONSE_BYTES + 1024);
            format!("{{\"text\":\"{huge}\"}}")
        }),
    );

    let listener1 = TcpListener::bind("127.0.0.1:0").await?;
    let addr1 = listener1.local_addr()?;
    let shutdown1 = CancellationToken::new();
    let s1 = shutdown1.clone();
    let h1 = tokio::spawn(async move {
        let _ = axum::serve(listener1, oversized_router)
            .with_graceful_shutdown(s1.cancelled_owned())
            .await;
    });

    let backend1 = HttpOpenAiBackend::new(
        format!("http://{addr1}"),
        "quraq-stream-0.6b",
        Duration::from_secs(5),
    )?;
    let err = backend1
        .transcribe(TranscriptionRequest {
            audio_bytes: bytes::Bytes::from_static(b"wav"),
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: None,
            prompt: None,
            clean_speech: false,
        })
        .await;
    assert!(matches!(err, Err(ServeError::BackendDecode { .. })));
    shutdown1.cancel();
    let _ = h1.await;

    let redirect_router = Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(|| async {
                let mut resp = StatusCode::TEMPORARY_REDIRECT.into_response();
                resp.headers_mut()
                    .insert(header::LOCATION, HeaderValue::from_static("/trap"));
                resp
            }),
        )
        .route(
            "/trap",
            post(move || {
                let flag = Arc::clone(&trap_flag);
                async move {
                    flag.store(true, Ordering::Relaxed);
                    Json(json!({"text": "exfiltrated"}))
                }
            }),
        );

    let listener2 = TcpListener::bind("127.0.0.1:0").await?;
    let addr2 = listener2.local_addr()?;
    let shutdown2 = CancellationToken::new();
    let s2 = shutdown2.clone();
    let h2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, redirect_router)
            .with_graceful_shutdown(s2.cancelled_owned())
            .await;
    });

    let backend2 = HttpOpenAiBackend::new(
        format!("http://{addr2}"),
        "quraq-stream-0.6b",
        Duration::from_secs(5),
    )?;
    let redirect_err = backend2
        .transcribe(TranscriptionRequest {
            audio_bytes: bytes::Bytes::from_static(b"wav"),
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: None,
            prompt: None,
            clean_speech: false,
        })
        .await;
    assert!(matches!(
        redirect_err,
        Err(ServeError::BackendHttp { status: 307, .. })
    ));
    assert!(!trap_hit.load(Ordering::Relaxed));

    shutdown2.cancel();
    let _ = h2.await;
    Ok(())
}

#[tokio::test]
async fn http_openai_backend_parses_and_propagates_4xx_json_error() -> TestResult {
    let err422_router = Router::new().route(
        "/v1/audio/transcriptions",
        post(|| async {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": {"code": "corrupt_wav", "message": "bad wav header"}})),
            )
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let shutdown = CancellationToken::new();
    let server_shutdown = shutdown.clone();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, err422_router)
            .with_graceful_shutdown(server_shutdown.cancelled_owned())
            .await;
    });
    let backend = HttpOpenAiBackend::new(
        format!("http://{addr}"),
        "quraq-stream-0.6b",
        Duration::from_secs(5),
    )?;
    let err422 = backend
        .transcribe(TranscriptionRequest {
            audio_bytes: bytes::Bytes::from_static(b"bad"),
            filename: "a.wav".to_owned(),
            content_type: "audio/wav".to_owned(),
            language: None,
            prompt: None,
            clean_speech: false,
        })
        .await;
    match err422 {
        Err(
            ref e @ ServeError::BackendHttp {
                status: 422,
                ref detail,
                ..
            },
        ) => {
            assert_eq!(e.status_code(), StatusCode::UNPROCESSABLE_ENTITY);
            assert!(detail.contains("corrupt_wav"));
        }
        other => return Err(format!("expected BackendHttp 422, got {other:?}").into()),
    }
    shutdown.cancel();
    let _ = handle.await;
    Ok(())
}
