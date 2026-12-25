"""CPU-only unit and loopback integration tests for ``quraq.serve_bridge``."""

from __future__ import annotations

import http.client
import io
import json
import logging
import math
import select
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from quraq.data.manifest import AudioManifestEntry, WordSpan, write_manifest_jsonl
from quraq.serve_bridge import (
    HARD_MAX_UPLOAD_BYTES,
    MAX_DECODED_DURATION_S,
    AudioDecodeError,
    BridgeServerConfig,
    CallableInferenceAdapter,
    InferenceResult,
    MultipartParseError,
    QuraqServeBridgeServer,
    Qwen3ASRInferenceAdapter,
    ResponseTooLargeError,
    StreamInferenceAdapter,
    _extract_model_supported_languages,
    _is_loopback_host,
    _normalize_qwen3_asr_language,
    _read_bounded_http_response,
    _register_qwen3_asr_supported_languages,
    constant_time_token_eq,
    create_bridge_server,
    ctc_greedy_decode_with_confidence,
    decode_audio_bytes,
    decode_wav_pcm16_stdlib,
    encode_multipart_form_data,
    encode_wav_pcm16_stdlib,
    evaluate_cascade_e2e,
    extract_bearer_token,
    format_cascade_comparison_markdown,
    parse_multipart_form_data,
    post_transcription_request,
    sanitize_filename,
    validate_http_url,
)


def _make_sine_wav(
    duration_s: float = 0.25,
    sample_rate_hz: int = 16_000,
    freq_hz: float = 440.0,
) -> bytes:
    n_samples = max(1, int(round(duration_s * sample_rate_hz)))
    samples = [
        0.25 * math.sin(2.0 * math.pi * freq_hz * idx / sample_rate_hz) for idx in range(n_samples)
    ]
    return encode_wav_pcm16_stdlib(samples, sample_rate_hz=sample_rate_hz)


def _send_raw_http_request(
    host: str, port: int, raw_request: bytes
) -> tuple[int, dict[str, str], bytes]:
    """Send raw HTTP/1.1 bytes over a loopback socket and parse status, headers, and body."""
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.settimeout(5.0)
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(65536)
            except TimeoutError:
                break
            if not data:
                break
            chunks.append(data)
            joined = b"".join(chunks)
            header_end = joined.find(b"\r\n\r\n")
            if header_end != -1:
                header_text = joined[:header_end].decode("latin-1")
                cl_val = None
                for line in header_text.split("\r\n")[1:]:
                    if line.lower().startswith("content-length:"):
                        cl_val = int(line.split(":", 1)[1].strip())
                        break
                if cl_val is not None and len(joined) >= header_end + 4 + cl_val:
                    break

    raw = b"".join(chunks)
    header_part, _, body = raw.partition(b"\r\n\r\n")
    lines = header_part.decode("latin-1").split("\r\n")
    status_code = int(lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers, body


# ---------------------------------------------------------------------------
# 1. Security Primitives: Constant-Time Auth, URL Validation & Config Hygiene
# ---------------------------------------------------------------------------


def test_constant_time_token_eq_and_bearer_extraction() -> None:
    assert constant_time_token_eq("top-secret-key", "top-secret-key")
    assert constant_time_token_eq(b"top-secret-key", b"top-secret-key")
    assert not constant_time_token_eq("top-secret-key", "top-secret-keX")
    assert not constant_time_token_eq("top-secret-key", "short")
    assert not constant_time_token_eq("top-secret-key", "")

    assert extract_bearer_token({"Authorization": "Bearer my-token-123"}) == "my-token-123"
    assert extract_bearer_token({"authorization": "bearer my-token-123"}) == "my-token-123"
    assert extract_bearer_token({}) is None
    assert extract_bearer_token({"Authorization": "Basic dXNlcjpwYXNz"}) is None
    assert extract_bearer_token({"Authorization": "Bearer "}) is None
    assert extract_bearer_token({"Authorization": "Bearer tok with space"}) is None
    assert extract_bearer_token({"Authorization": "Bearer tok\r\nEvil: 1"}) is None

    # Duplicate Authorization headers must be rejected via get_all().
    class _DupHeaders(dict[str, str]):
        def get_all(self, key: str) -> list[str]:
            if key.lower() == "authorization":
                return ["Bearer tok1", "Bearer tok2"]
            return []

    assert extract_bearer_token(_DupHeaders()) is None


def test_validate_http_url_accepts_clean_and_rejects_injectable() -> None:
    assert validate_http_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"
    assert validate_http_url("https://asr.example.com/prefix/") == "https://asr.example.com/prefix"
    assert validate_http_url("http://[::1]:9000") == "http://[::1]:9000"

    bad_urls = [
        "",
        "ftp://127.0.0.1:8080",
        "file:///etc/passwd",
        "http://127.0.0.1:8080\r\nX-Injected: 1",
        "http://127.0.0.1:8080/path with space",
        "http://127.0.0.1:8080\\admin",
        "http://user:pass@127.0.0.1:8080",
        "http://user@127.0.0.1:8080",
        "http://127.0.0.1:8080?foo=bar",
        "http://127.0.0.1:8080?",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:8080#",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://",
        "http://:8080",
    ]
    for bad in bad_urls:
        with pytest.raises(ValueError):
            validate_http_url(bad, field_name="gateway_url")


def test_config_validation_and_secret_redaction() -> None:
    secret = "quraq-super-secret-bearer-token-99"
    cfg = BridgeServerConfig(api_key=secret, max_upload_bytes=1024)
    assert secret not in repr(cfg)
    assert "[REDACTED]" in repr(cfg)

    with pytest.raises(ValueError):
        BridgeServerConfig(max_upload_bytes=0)
    with pytest.raises(ValueError):
        BridgeServerConfig(max_upload_bytes=HARD_MAX_UPLOAD_BYTES + 1)
    with pytest.raises(ValueError):
        BridgeServerConfig(api_key="")
    with pytest.raises(ValueError):
        BridgeServerConfig(api_key="has space")
    with pytest.raises(ValueError):
        BridgeServerConfig(api_key="has\nnewline")

    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename('C:\\Users\\alice\\clip"01\r\n.wav') == "clip01.wav"
    assert sanitize_filename("...") == "audio.wav"


# ---------------------------------------------------------------------------
# 2. Multipart Parser & Stdlib PCM16 WAV Decoder
# ---------------------------------------------------------------------------


def test_multipart_roundtrip_and_malformed_rejection() -> None:
    wav_bytes = _make_sine_wav(0.1)
    ct, body = encode_multipart_form_data(
        {"model": "quraq-stream-0.6b", "language": "kk", "response_format": "json"},
        file_field="file",
        file_bytes=wav_bytes,
        filename="sample.wav",
    )
    parts = parse_multipart_form_data(ct, body)
    by_name = {p.name: p for p in parts}
    assert by_name["model"].value == b"quraq-stream-0.6b"
    assert by_name["language"].value == b"kk"
    assert by_name["file"].value == wav_bytes
    assert by_name["file"].filename == "sample.wav"

    # Quoted boundary parameter is accepted.
    quoted_ct = ct.replace("boundary=", 'boundary="') + '"'
    assert len(parse_multipart_form_data(quoted_ct, body)) == 4

    with pytest.raises(MultipartParseError):
        parse_multipart_form_data("application/json", body)
    with pytest.raises(MultipartParseError):
        parse_multipart_form_data("multipart/form-data", body)
    with pytest.raises(MultipartParseError):
        parse_multipart_form_data(ct, b"garbage-no-boundary")
    with pytest.raises(MultipartParseError):
        parse_multipart_form_data(ct, body[:-10])  # truncated closing boundary
    with pytest.raises(MultipartParseError):
        parse_multipart_form_data(ct, body, max_parts=2)


def test_stdlib_wav_pcm16_decode_stereo_resample_and_amplification_guard() -> None:
    # Mono 16 kHz roundtrip through stdlib wave fallback (allow_soundfile=False).
    wav_bytes = _make_sine_wav(duration_s=0.1, sample_rate_hz=16_000)
    waveform, sr = decode_audio_bytes(wav_bytes, target_sr=16_000, allow_soundfile=False)
    assert sr == 16_000
    assert len(waveform) == 1_600
    assert all(-1.0 <= float(x) <= 1.0 for x in waveform)

    # Stereo 8 kHz WAV -> downmixed to mono and resampled to 16 kHz.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(8_000)
        # 80 stereo frames (10 ms at 8 kHz) -> ~160 mono samples at 16 kHz.
        frames = b"\x00\x20\x00\xe0" * 80  # +8192 and -8192 average to 0
        wf.writeframes(frames)
    stereo_wav, out_sr = decode_wav_pcm16_stdlib(buf.getvalue(), target_sr=16_000)
    assert out_sr == 16_000
    assert len(stereo_wav) == 160
    assert all(abs(float(x)) < 1e-4 for x in stereo_wav)

    # Crafted WAV header claiming huge data chunk size must not OOM.
    crafted = bytearray(wav_bytes)
    crafted[40:44] = (2_000_000_000).to_bytes(4, "little")
    bounded_wav, _ = decode_wav_pcm16_stdlib(bytes(crafted), target_sr=16_000)
    assert len(bounded_wav) == 1_600

    with pytest.raises(AudioDecodeError):
        decode_audio_bytes(b"not-valid-audio", allow_soundfile=False)
    with pytest.raises(AudioDecodeError):
        decode_audio_bytes(b"", allow_soundfile=False)


# ---------------------------------------------------------------------------
# 3. Genuine CTC Mean Token Confidence & Engine Adapters
# ---------------------------------------------------------------------------


def test_ctc_greedy_decode_with_confidence_exact_probs_and_edge_cases() -> None:
    vocab = {0: "a", 1: "b", 2: "<blk>"}

    def decode_fn(ids: list[int]) -> str:
        return "".join(vocab[i] for i in ids)

    # Frame 0: token 0 confident (~0.98), Frame 1: token 0 repeated (~0.88),
    # Frame 2: blank (2), Frame 3: token 0 again (preserved because separated by blank!),
    # Frame 4: token 1 uncertain (~0.50).
    logits = [
        [
            [4.0, 0.0, 0.0],  # p0 = e^4 / (e^4 + 2)
            [2.0, 0.0, 0.0],  # p0 = e^2 / (e^2 + 2)
            [0.0, 0.0, 5.0],  # blank
            [3.0, 0.0, 0.0],  # p0 = e^3 / (e^3 + 2)
            [0.0, 0.5, 0.0],  # p1 = e^0.5 / (e^0.5 + 2)
        ]
    ]
    decoded = ctc_greedy_decode_with_confidence(logits, [5], blank_id=2, decode_fn=decode_fn)
    assert len(decoded) == 1
    text, conf = decoded[0]
    assert text == "aab"
    assert conf is not None

    p_f0 = math.exp(4.0) / (math.exp(4.0) + 2.0)
    p_f1 = math.exp(2.0) / (math.exp(2.0) + 2.0)
    p_f3 = math.exp(3.0) / (math.exp(3.0) + 2.0)
    p_f4 = math.exp(0.5) / (math.exp(0.5) + 2.0)
    expected_conf = ((p_f0 + p_f1) / 2.0 + p_f3 + p_f4) / 3.0
    assert conf == pytest.approx(expected_conf, abs=1e-6)

    # All-blank utterance produces empty text and confidence=None.
    blank_only = [[[0.0, 0.0, 5.0], [0.0, 0.0, 4.0]]]
    blank_res = ctc_greedy_decode_with_confidence(blank_only, [2], blank_id=2, decode_fn=decode_fn)
    assert blank_res == [("", None)]

    # Non-finite logits sanitize confidence to None instead of propagating NaN.
    nan_logits = [[[float("nan"), 0.0, 0.0], [3.0, 0.0, 0.0]]]
    _, nan_conf = ctc_greedy_decode_with_confidence(
        nan_logits, [2], blank_id=2, decode_fn=decode_fn
    )[0]
    assert nan_conf is None


def test_stream_and_qwen3_adapters_with_injected_cpu_runtimes() -> None:
    class _FakeStreamConfig:
        blank_id = 2
        sample_rate_hz = 16_000

    class _FakeStreamRuntime:
        config = _FakeStreamConfig()

        def forward_logits(self, features: Any, attention_mask: Any = None) -> tuple[Any, Any]:
            del features, attention_mask
            return ([[[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]]], [3])

        def decode_ids(self, ids: list[int]) -> str:
            return " ".join("Сәлем" if i == 0 else "әлем" for i in ids)

    stream_adapter = StreamInferenceAdapter(
        "quraq-stream-0.6b",
        device="cpu",
        runtime=_FakeStreamRuntime(),
    )
    res = stream_adapter.transcribe([0.1] * 640, 16_000, language="kk")
    assert res.text == "Сәлем әлем"
    assert res.language == "Kazakh"
    assert res.confidence is not None
    assert 0.95 < res.confidence <= 1.0

    class _FakeQwenItem:
        text = "Біз Kubernetes-те deploy жасадық."
        language = "kk"
        confidence = 0.97

    class _FakeQwenModel:
        def transcribe(
            self,
            *,
            audio: Any,
            context: str,
            language: str | None,
        ) -> list[Any]:
            assert len(audio) == 1
            assert context == "Kubernetes"
            assert language == "Kazakh"
            return [_FakeQwenItem()]

    qwen_adapter = Qwen3ASRInferenceAdapter(
        "quraq-1.7b",
        device="cpu",
        model=_FakeQwenModel(),
    )
    q_res = qwen_adapter.transcribe([0.05] * 160, 16_000, language="kk", prompt="Kubernetes")
    assert q_res.text == "Біз Kubernetes-те deploy жасадық."
    assert q_res.language == "kk"
    assert q_res.confidence == pytest.approx(0.97)


# ---------------------------------------------------------------------------
# 4. Live Loopback ThreadingHTTPServer Tests
# ---------------------------------------------------------------------------


def test_bridge_server_healthz_and_multipart_transcription() -> None:
    def fake_transcribe(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        assert sr == 16_000
        assert len(waveform) > 0
        return InferenceResult(
            text=f"Сәлем {prompt or 'әлем'}",
            language=language or "kk",
            confidence=0.9125,
            words=({"word": "Сәлем", "start": 0.0, "end": 0.1},),
        )

    engine = CallableInferenceAdapter(
        fake_transcribe,
        backend_name="stream",
        model_name="quraq-stream-0.6b",
    )
    server = create_bridge_server(
        backend="stream",
        model_id="quraq-stream-0.6b",
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        engine=engine,
    )

    with server:
        assert server.is_running
        assert server.port > 0

        # GET /healthz
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        health_body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == HTTPStatus.OK
        assert resp.getheader("Cache-Control") == "no-store"
        assert resp.getheader("X-Content-Type-Options") == "nosniff"
        assert health_body == {
            "status": "ok",
            "model": "quraq-stream-0.6b",
            "backend": "stream",
        }
        conn.close()

        # POST /v1/audio/transcriptions (default JSON)
        wav_bytes = _make_sine_wav(0.15)
        ct, body = encode_multipart_form_data(
            {"model": "quraq-stream-0.6b", "language": "kk", "prompt": "Quraq"},
            file_field="file",
            file_bytes=wav_bytes,
            filename="utt.wav",
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": ct, "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        assert resp.status == HTTPStatus.OK
        assert payload["text"] == "Сәлем Quraq"
        assert payload["language"] == "kk"
        assert payload["confidence"] == pytest.approx(0.9125)
        assert isinstance(payload["duration_ms"], (int, float))
        assert payload["duration_ms"] >= 0.0
        assert payload["words"] == [{"word": "Сәлем", "start": 0.0, "end": 0.1}]
        conn.close()

        # POST with response_format=text
        ct_txt, body_txt = encode_multipart_form_data(
            {"response_format": "text"},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_txt,
            headers={"Content-Type": ct_txt, "Content-Length": str(len(body_txt))},
        )
        resp = conn.getresponse()
        assert resp.status == HTTPStatus.OK
        assert resp.read().decode("utf-8") == "Сәлем әлем"
        conn.close()

    assert not server.is_running
    # Idempotent stop()
    server.stop()


def test_bridge_server_content_length_and_malformed_multipart_hardening() -> None:
    called = False

    def should_not_run(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        nonlocal called
        del waveform, sr, language, prompt
        called = True
        return InferenceResult(text="should not run")

    engine = CallableInferenceAdapter(should_not_run, backend_name="stream", model_name="test")
    cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        max_upload_bytes=1024,
        allow_soundfile=False,
    )
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        # 1. Missing Content-Length -> 411
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: multipart/form-data; boundary=abc\r\n"
                b"\r\n"
            ),
        )
        assert status == HTTPStatus.LENGTH_REQUIRED

        # 2. Negative Content-Length -> 411
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: -5\r\n"
                b"Content-Type: multipart/form-data; boundary=abc\r\n"
                b"\r\n"
            ),
        )
        assert status == HTTPStatus.LENGTH_REQUIRED

        # 3. Non-integer Content-Length -> 411
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: notanint\r\n"
                b"Content-Type: multipart/form-data; boundary=abc\r\n"
                b"\r\n"
            ),
        )
        assert status == HTTPStatus.LENGTH_REQUIRED

        # 4. Duplicate Content-Length -> 400
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 10\r\n"
                b"Content-Length: 10\r\n"
                b"Content-Type: multipart/form-data; boundary=abc\r\n"
                b"\r\n"
            ),
        )
        assert status == HTTPStatus.BAD_REQUEST

        # 5. Oversized Content-Length -> 413 IMMEDIATELY without sending body bytes!
        status, _, body_413 = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 9999999\r\n"
                b"Content-Type: multipart/form-data; boundary=abc\r\n"
                b"\r\n"
            ),
        )
        assert status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
        assert json.loads(body_413.decode("utf-8"))["error"]["code"] == "payload_too_large"

        # 6. Malformed multipart body -> 400
        bad_mp = b"definitely-not-a-multipart-body"
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                + f"Content-Length: {len(bad_mp)}\r\n".encode("ascii")
                + b"Content-Type: multipart/form-data; boundary=abc\r\n\r\n"
                + bad_mp
            ),
        )
        assert status == HTTPStatus.BAD_REQUEST

        # 7. Corrupt audio payload inside valid multipart -> 400
        ct_bad, body_bad = encode_multipart_form_data(
            {},
            file_field="file",
            file_bytes=b"not-a-wav-file",
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_bad,
            headers={"Content-Type": ct_bad, "Content-Length": str(len(body_bad))},
        )
        resp = conn.getresponse()
        assert resp.status == HTTPStatus.BAD_REQUEST
        conn.close()

    assert not called


def test_bridge_server_bearer_auth_and_zero_pii_logging(caplog: pytest.LogCaptureFixture) -> None:
    api_key = "quraq-secret-auth-token-2026"
    secret_transcript = "ИИН 990101300123 құпия транскрипт"
    secret_filename = "patient_almas_iin_990101300123.wav"
    secret_prompt = "ҚұпияКлиентАты"

    def mock_infer(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del waveform, sr, language, prompt
        return InferenceResult(
            text=secret_transcript,
            language="kk",
            confidence=float("nan"),  # Must sanitize to null in strict RFC 8259 JSON!
        )

    engine = CallableInferenceAdapter(mock_infer, backend_name="qwen3_asr", model_name="quraq-1.7b")
    cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        api_key=api_key,
        allow_soundfile=False,
    )

    wav_bytes = _make_sine_wav(0.1)
    ct, body = encode_multipart_form_data(
        {"language": "kk", "prompt": secret_prompt},
        file_field="file",
        file_bytes=wav_bytes,
        filename=secret_filename,
    )

    with (
        caplog.at_level(logging.DEBUG, logger="quraq.serve_bridge"),
        QuraqServeBridgeServer(engine, config=cfg) as server,
    ):
        # Missing auth -> 401
        status, headers, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                + f"Content-Type: {ct}\r\n".encode("ascii")
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            ),
        )
        assert status == HTTPStatus.UNAUTHORIZED
        assert headers.get("www-authenticate") == "Bearer"

        # Wrong token -> 401
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer wrong-token-000\r\n"
                + f"Content-Type: {ct}\r\n".encode("ascii")
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            ),
        )
        assert status == HTTPStatus.UNAUTHORIZED

        # Duplicate Authorization headers (smuggling attempt) -> 401
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                + f"Authorization: Bearer {api_key}\r\n".encode("ascii")
                + b"Authorization: Bearer extra-header\r\n"
                + f"Content-Type: {ct}\r\n".encode("ascii")
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            ),
        )
        assert status == HTTPStatus.UNAUTHORIZED

        # Unmatched path with PII must not be logged raw.
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request("GET", "/secret-pii-path-990101300123")
        resp_404 = conn.getresponse()
        assert resp_404.status == HTTPStatus.NOT_FOUND
        resp_404.read()
        conn.close()

        # Valid Bearer token -> 200 with strict RFC 8259 JSON (NaN -> null).
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": ct,
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw_json = resp.read().decode("utf-8")
        assert resp.status == HTTPStatus.OK
        assert "NaN" not in raw_json
        parsed = json.loads(raw_json)
        assert parsed["text"] == secret_transcript
        assert parsed["confidence"] is None
        conn.close()

    all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert api_key not in all_logs
    assert secret_transcript not in all_logs
    assert secret_filename not in all_logs
    assert secret_prompt not in all_logs
    assert "990101300123" not in all_logs


def test_bridge_server_serializes_concurrent_inference_with_lock() -> None:
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def slow_engine(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        nonlocal active, max_active
        del waveform, sr, language, prompt
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with counter_lock:
            active -= 1
        return InferenceResult(text="ok", confidence=0.9)

    engine = CallableInferenceAdapter(slow_engine, backend_name="stream", model_name="lock-test")
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    wav_bytes = _make_sine_wav(0.05)

    with QuraqServeBridgeServer(engine, config=cfg) as server:

        def _call(_idx: int) -> str:
            res = post_transcription_request(
                server.base_url,
                wav_bytes,
                response_format="json",
            )
            return res.text

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_call, range(6)))

    assert results == ["ok"] * 6
    assert max_active == 1


# ---------------------------------------------------------------------------
# 5. End-to-End Dual-Engine Cascade Evaluator & Markdown Comparison Report
# ---------------------------------------------------------------------------


class _MockCascadeGatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        addr: tuple[str, int],
        *,
        expected_api_key: str | None = None,
        oversized_response: bool = False,
        oversized_chunked_no_cl: bool = False,
        redirect_to: str | None = None,
    ) -> None:
        self.expected_api_key = expected_api_key
        self.oversized_response = oversized_response
        self.oversized_chunked_no_cl = oversized_chunked_no_cl
        self.redirect_to = redirect_to
        self.call_idx = 0
        self.call_lock = threading.Lock()
        super().__init__(addr, _MockCascadeGatewayHandler)


class _MockCascadeGatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_POST(self) -> None:  # noqa: N802
        gw = self.server
        assert isinstance(gw, _MockCascadeGatewayServer)

        if gw.redirect_to is not None:
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", gw.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if gw.expected_api_key is not None:
            tok = extract_bearer_token(self.headers)
            if tok is None or not constant_time_token_eq(gw.expected_api_key, tok):
                body = b'{"error":"unauthorized"}'
                self.send_response(HTTPStatus.UNAUTHORIZED)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

        cl = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(cl)
        parts = parse_multipart_form_data(self.headers.get("Content-Type", ""), raw_body)
        by_name = {
            p.name: p.value.decode("utf-8", errors="ignore") for p in parts if p.name != "file"
        }
        mode = by_name.get("cascade_mode", "auto")

        if gw.oversized_response:
            big = b'{"text":"' + (b"x" * 2048) + b'"}'
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            if not gw.oversized_chunked_no_cl:
                self.send_header("Content-Length", str(len(big)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(big)
            self.close_connection = True
            return

        with gw.call_lock:
            idx = gw.call_idx
            gw.call_idx += 1

        # Deterministic per-mode transcripts, escalation, fallback, and latency_ms across 4 samples.
        scenarios: dict[str, list[dict[str, Any]]] = {
            "stream": [
                {
                    "text": "Сәлем әлем",
                    "engine": "quraq-stream-0.6b",
                    "escalated": False,
                    "fallback_used": False,
                    "duration_ms": 10.0,
                },
                {
                    "text": "Біз кубернетес іске қостық",  # 1 word sub vs Kubernetes-те
                    "engine": "quraq-stream-0.6b",
                    "escalated": False,
                    "fallback_used": False,
                    "duration_ms": 20.0,
                },
                {
                    "text": "Привет мир",
                    "engine": "quraq-stream-0.6b",
                    "escalated": False,
                    "fallback_used": False,
                    "duration_ms": 30.0,
                },
                {
                    "text": "Төлем каспи түсті",  # 1 word sub vs Kaspi-ден
                    "engine": "quraq-stream-0.6b",
                    "escalated": False,
                    "fallback_used": False,
                    "duration_ms": 40.0,
                },
            ],
            "auto": [
                {
                    "text": "Сәлем, әлем!",
                    "engine": "quraq-stream-0.6b",
                    "escalated": False,
                    "fallback_used": False,
                    "duration_ms": 10.0,
                },
                {
                    "text": "Біз Kubernetes-те іске қостық.",
                    "engine": "quraq-1.7b",
                    "escalated": True,
                    "fallback_used": False,
                    "duration_ms": 100.0,
                },
                {
                    "text": "Привет, мир!",
                    "engine": "quraq-stream-0.6b",
                    "escalated": False,
                    "fallback_used": True,
                    "duration_ms": 50.0,
                },
                {
                    "text": "Төлем Kaspi-ден түсті.",
                    "engine": "quraq-1.7b",
                    "escalated": True,
                    "fallback_used": False,
                    "duration_ms": 200.0,
                },
            ],
            "flagship": [
                {
                    "text": "Сәлем, әлем!",
                    "engine": "quraq-1.7b",
                    "escalated": True,
                    "fallback_used": False,
                    "duration_ms": 120.0,
                },
                {
                    "text": "Біз Kubernetes-те іске қостық.",
                    "engine": "quraq-1.7b",
                    "escalated": True,
                    "fallback_used": False,
                    "duration_ms": 150.0,
                },
                {
                    "text": "Привет, мир!",
                    "engine": "quraq-1.7b",
                    "escalated": True,
                    "fallback_used": False,
                    "duration_ms": 130.0,
                },
                {
                    "text": "Төлем Kaspi-ден түсті.",
                    "engine": "quraq-1.7b",
                    "escalated": True,
                    "fallback_used": False,
                    "duration_ms": 180.0,
                },
            ],
        }
        chosen = scenarios[mode][idx % 4]
        out = json.dumps(
            {
                "task": "transcribe",
                "language": "kk",
                "confidence": 0.92,
                **chosen,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def _create_sample_manifest(tmp_path: Path) -> Path:
    wav_data = _make_sine_wav(duration_s=1.0, sample_rate_hz=16_000)
    entries: list[AudioManifestEntry] = []
    texts = [
        ("utt-1", "Сәлем, әлем!", ()),
        (
            "utt-2",
            "Біз Kubernetes-те іске қостық.",
            (
                WordSpan(text="Біз", start=0.0, end=0.2, lang="kk", cs_active=True),
                WordSpan(
                    text="Kubernetes-те",
                    start=0.2,
                    end=0.6,
                    lang="en",
                    cs_active=True,
                    morph_type="en_root_kk_sfx",
                ),
                WordSpan(text="іске", start=0.6, end=0.8, lang="kk", cs_active=True),
                WordSpan(text="қостық.", start=0.8, end=1.0, lang="kk", cs_active=True),
            ),
        ),
        ("utt-3", "Привет, мир!", ()),
        ("utt-4", "Төлем Kaspi-ден түсті.", ()),
    ]
    for utt_id, text, words in texts:
        wav_path = tmp_path / f"{utt_id}.wav"
        wav_path.write_bytes(wav_data)
        entries.append(
            AudioManifestEntry(
                id=utt_id,
                audio_path=str(wav_path),
                duration_s=1.0,
                sample_rate_hz=16_000,
                text=text,
                split="test",
                language="kk",
                words=words,
            )
        )
    manifest_path = tmp_path / "eval_manifest.jsonl"
    write_manifest_jsonl(entries, manifest_path, allowed_root=tmp_path)
    return manifest_path


def test_evaluate_cascade_e2e_metrics_telemetry_and_markdown_table(tmp_path: Path) -> None:
    manifest_path = _create_sample_manifest(tmp_path)
    api_key = "cascade-bench-key-42"

    gw = _MockCascadeGatewayServer(("127.0.0.1", 0), expected_api_key=api_key)
    thread = threading.Thread(target=gw.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    gateway_url = f"http://{gw.server_address[0]}:{gw.server_address[1]}"

    try:
        reports: dict[str, dict[str, Any]] = {}
        for label, mode in (
            ("stream", "stream"),
            ("cascade (auto)", "auto"),
            ("flagship", "flagship"),
        ):
            gw.call_idx = 0
            reports[label] = evaluate_cascade_e2e(
                manifest_path,
                gateway_url=gateway_url,
                cascade_mode=mode,  # type: ignore[arg-type]
                api_key=api_key,
                audio_root=tmp_path,
            )
    finally:
        gw.shutdown()
        gw.server_close()
        thread.join(timeout=5.0)

    # Verify cascade (auto) exact metrics and telemetry:
    auto_rep = reports["cascade (auto)"]
    assert auto_rep["total_samples"] == 4
    assert auto_rep["error_count"] == 0
    assert auto_rep["strict"]["wer"] == pytest.approx(0.0)
    assert auto_rep["script_agnostic"]["wer"] == pytest.approx(0.0)
    assert auto_rep["strict"]["cer"] == pytest.approx(0.0)
    assert auto_rep["pc_f1"]["combined_f1"] == pytest.approx(1.0)
    assert auto_rep["escalated_count"] == 2
    assert auto_rep["escalation_rate"] == pytest.approx(0.5)
    assert auto_rep["fallback_count"] == 1
    assert auto_rep["engine_counts"] == {"quraq-1.7b": 2, "quraq-stream-0.6b": 2}
    # Latencies: [10, 50, 100, 200] -> mean = 90.0, p95 = 100 + 0.85*(200-100) = 185.0
    assert auto_rep["mean_latency_ms"] == pytest.approx(90.0)
    assert auto_rep["p95_latency_ms"] == pytest.approx(185.0)
    assert auto_rep["rtfx"] > 0.0

    # Verify stream mode has non-zero WER (2/11 ref words substituted) & 0% escalation:
    stream_rep = reports["stream"]
    assert stream_rep["escalated_count"] == 0
    assert stream_rep["escalation_rate"] == pytest.approx(0.0)
    assert stream_rep["strict"]["wer"] == pytest.approx(2.0 / 11.0, abs=1e-6)
    assert stream_rep["strict"]["cer"] > 0.0
    assert stream_rep["mean_latency_ms"] == pytest.approx(25.0)

    # Verify flagship mode has 100% escalation and 0% WER:
    flag_rep = reports["flagship"]
    assert flag_rep["escalated_count"] == 4
    assert flag_rep["escalation_rate"] == pytest.approx(1.0)
    assert flag_rep["strict"]["wer"] == pytest.approx(0.0)

    # Verify Markdown side-by-side comparison table:
    md = format_cascade_comparison_markdown(reports)
    assert "| Mode | WER (Strict) | WER (SA) | CER | P&C F1 |" in md
    assert "Escalation %" in md
    assert "Mean Latency (ms)" in md
    assert "P95 Latency (ms)" in md
    assert "RTFx" in md
    assert "| **stream** |" in md
    assert "| **cascade (auto)** |" in md
    assert "| **flagship** |" in md
    assert "50.00%" in md
    assert "185.00" in md

    # Pipe/newline characters in labels are escaped cleanly.
    escaped_md = format_cascade_comparison_markdown({"bad|mode\nline": auto_rep})
    assert "bad\\|mode line" in escaped_md


def test_evaluate_cascade_e2e_response_cap_redirects_and_url_validation(tmp_path: Path) -> None:
    manifest_path = _create_sample_manifest(tmp_path)

    # Invalid URL rejected before any I/O.
    with pytest.raises(ValueError):
        evaluate_cascade_e2e(
            manifest_path,
            gateway_url="http://user:pass@127.0.0.1:8080",
            audio_root=tmp_path,
        )
    with pytest.raises(ValueError):
        evaluate_cascade_e2e(
            manifest_path,
            gateway_url="http://127.0.0.1:8080\r\nX-Inject: 1",
            audio_root=tmp_path,
        )

    # 1. Oversized response with Content-Length header rejected at max_response_bytes cap.
    gw_big = _MockCascadeGatewayServer(("127.0.0.1", 0), oversized_response=True)
    t_big = threading.Thread(
        target=gw_big.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    t_big.start()
    big_url = f"http://{gw_big.server_address[0]}:{gw_big.server_address[1]}"
    try:
        with pytest.raises(ResponseTooLargeError):
            evaluate_cascade_e2e(
                manifest_path,
                gateway_url=big_url,
                audio_root=tmp_path,
                max_response_bytes=256,
                max_samples=1,
                fail_fast=True,
            )

        # With fail_fast=False, errors are counted cleanly without crashing.
        rep = evaluate_cascade_e2e(
            manifest_path,
            gateway_url=big_url,
            audio_root=tmp_path,
            max_response_bytes=256,
            max_samples=2,
            fail_fast=False,
        )
        assert rep["total_samples"] == 2
        assert rep["error_count"] == 2
        assert rep["strict"]["wer"] == pytest.approx(1.0)
    finally:
        gw_big.shutdown()
        gw_big.server_close()
        t_big.join(timeout=5.0)

    # 2. Oversized streaming response WITHOUT Content-Length also bounded by chunk reader.
    gw_stream_big = _MockCascadeGatewayServer(
        ("127.0.0.1", 0),
        oversized_response=True,
        oversized_chunked_no_cl=True,
    )
    t_sbig = threading.Thread(
        target=gw_stream_big.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    t_sbig.start()
    sbig_url = f"http://{gw_stream_big.server_address[0]}:{gw_stream_big.server_address[1]}"
    try:
        with pytest.raises(ResponseTooLargeError):
            post_transcription_request(
                sbig_url,
                _make_sine_wav(0.05),
                max_response_bytes=256,
            )
    finally:
        gw_stream_big.shutdown()
        gw_stream_big.server_close()
        t_sbig.join(timeout=5.0)

    # 3. HTTP redirects are strictly blocked (SSRF / Bearer token leak prevention).
    gw_redir = _MockCascadeGatewayServer(
        ("127.0.0.1", 0),
        redirect_to="http://127.0.0.1:1/exfiltrate",
    )
    t_redir = threading.Thread(
        target=gw_redir.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    t_redir.start()
    redir_url = f"http://{gw_redir.server_address[0]}:{gw_redir.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            post_transcription_request(
                redir_url,
                _make_sine_wav(0.05),
                api_key="do-not-redirect-key",
            )
        assert exc_info.value.code == HTTPStatus.FOUND
    finally:
        gw_redir.shutdown()
        gw_redir.server_close()
        t_redir.join(timeout=5.0)


def test_evaluate_cascade_e2e_nonzero_audio_offset_slicing(tmp_path: Path) -> None:
    wav_path = tmp_path / "long_call.wav"
    wav_path.write_bytes(_make_sine_wav(duration_s=1.0, sample_rate_hz=16_000))

    entry = AudioManifestEntry(
        id="seg-1",
        audio_path=str(wav_path),
        audio_offset_s=0.25,
        duration_s=0.5,
        sample_rate_hz=16_000,
        text="Сәлем",
        split="test",
    )
    manifest_path = tmp_path / "sliced.jsonl"
    write_manifest_jsonl([entry], manifest_path, allowed_root=tmp_path)

    received_lengths: list[int] = []

    def inspect_wav(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del sr, language, prompt
        received_lengths.append(len(waveform))
        return InferenceResult(text="Сәлем", language="kk", confidence=0.95)

    engine = CallableInferenceAdapter(inspect_wav, backend_name="stream", model_name="slice-test")
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        rep = evaluate_cascade_e2e(
            manifest_path,
            gateway_url=server.base_url,
            cascade_mode="stream",
            audio_root=tmp_path,
        )

    assert rep["total_samples"] == 1
    assert rep["error_count"] == 0
    assert rep["strict"]["wer"] == pytest.approx(0.0)
    assert received_lengths == [8_000]  # 0.5s at 16 kHz


def test_stream_adapter_over_http_returns_genuine_ctc_confidence_and_method_guards() -> None:
    class _Cfg:
        blank_id = 2
        sample_rate_hz = 16_000

    class _FakeRuntime:
        config = _Cfg()

        def forward_logits(self, features: Any, attention_mask: Any = None) -> tuple[Any, Any]:
            del features, attention_mask
            # High-confidence emission of token 0 followed by blank then token 1.
            return ([[[3.5, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, 2.5, 0.0]]], [3])

        def decode_ids(self, ids: list[int]) -> str:
            return " ".join("Қазақстан" if i == 0 else "алға" for i in ids)

    adapter = StreamInferenceAdapter(
        "quraq-stream-0.6b",
        device="cpu",
        runtime=_FakeRuntime(),
    )
    server = create_bridge_server(
        backend="stream",
        model_id="quraq-stream-0.6b",
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        engine=adapter,
    )
    with server:
        # GET on /v1/audio/transcriptions -> 405 Method Not Allowed
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request("GET", "/v1/audio/transcriptions")
        resp_405 = conn.getresponse()
        assert resp_405.status == HTTPStatus.METHOD_NOT_ALLOWED
        assert resp_405.getheader("Allow") == "POST"
        resp_405.read()
        conn.close()

        # Invalid response_format -> 400 Bad Request
        wav_bytes = _make_sine_wav(0.1)
        ct_bad, body_bad = encode_multipart_form_data(
            {"response_format": "xml"},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_bad,
            headers={"Content-Type": ct_bad, "Content-Length": str(len(body_bad))},
        )
        resp_400 = conn.getresponse()
        assert resp_400.status == HTTPStatus.BAD_REQUEST
        resp_400.read()
        conn.close()

        # Valid POST -> genuine CTC confidence computed from softmax posteriors.
        res = post_transcription_request(
            server.base_url,
            wav_bytes,
            language="kk",
            response_format="verbose_json",
        )
        assert res.text == "Қазақстан алға"
        assert res.language == "Kazakh"
        p0 = math.exp(3.5) / (math.exp(3.5) + 2.0)
        p1 = math.exp(2.5) / (math.exp(2.5) + 2.0)
        assert res.confidence == pytest.approx((p0 + p1) / 2.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 6. Security and wire-protocol regression tests
# ---------------------------------------------------------------------------


def test_high1_resampling_and_duration_amplification_blocked() -> None:
    # 1. Crafted 1 Hz WAV would amplify 100 samples to 1.6M samples at 16 kHz -> rejected.
    crafted_1hz = encode_wav_pcm16_stdlib([0.1] * 100, sample_rate_hz=1)
    with pytest.raises(AudioDecodeError):
        decode_wav_pcm16_stdlib(crafted_1hz, target_sr=16_000)

    # 2. Real over-duration WAV (> MAX_DECODED_DURATION_S = 600s) at 4 kHz (~4.8 MB).
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(4_000)
        wf.writeframes(b"\x00\x00" * (4_000 * int(MAX_DECODED_DURATION_S + 1)))
    over_duration_wav = buf.getvalue()
    with pytest.raises(AudioDecodeError):
        decode_wav_pcm16_stdlib(over_duration_wav, target_sr=16_000)
    with pytest.raises(AudioDecodeError):
        decode_audio_bytes(over_duration_wav, target_sr=16_000, allow_soundfile=False)

    # 3. Over-cap sample_rate_hz rejected in encoder and decoder.
    with pytest.raises(ValueError):
        encode_wav_pcm16_stdlib([0.0] * 10, sample_rate_hz=500_000)
    with pytest.raises(ValueError):
        decode_wav_pcm16_stdlib(_make_sine_wav(0.05), target_sr=500_000)

    # 4. Live HTTP server rejects crafted 1 Hz WAV with 400 Bad Request (never 500 or OOM).
    engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text="never"),
        backend_name="stream",
        model_name="amp-guard",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        ct, body = encode_multipart_form_data(
            {},
            file_field="file",
            file_bytes=crafted_1hz,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": ct, "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        assert resp.status == HTTPStatus.BAD_REQUEST
        payload = json.loads(resp.read().decode("utf-8"))
        assert payload["error"]["code"] == "invalid_audio"
        conn.close()


def test_high1_soundfile_path_bounds_decompression_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the lazy soundfile path uses bounded SoundFile.read(frames=max_native_frames + 1)."""
    import importlib as _importlib

    read_limits: list[int] = []

    class _FakeArray:
        def __init__(self, n: int) -> None:
            self.shape = (n,)
            self.ndim = 1
            self.size = n

    class _FakeNumpy:
        float32 = "float32"

        @staticmethod
        def asarray(val: Any, dtype: Any = None) -> Any:
            del dtype
            return val

    class _FakeSoundFile:
        def __init__(self, bio: Any, mode: str = "r") -> None:
            del bio, mode
            self.samplerate = 16_000
            self.channels = 1

        def __enter__(self) -> _FakeSoundFile:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def read(self, frames: int = -1, dtype: str = "float32", always_2d: bool = False) -> Any:
            del dtype, always_2d
            read_limits.append(frames)
            # Simulate a compressed stream whose decoded length exceeds max_native_frames.
            return _FakeArray(frames)

    class _FakeSoundFileModule:
        SoundFile = _FakeSoundFile

    real_import = _importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        if name == "soundfile":
            return _FakeSoundFileModule
        if name == "numpy":
            return _FakeNumpy
        return real_import(name, package)

    monkeypatch.setattr("quraq.serve_bridge.importlib.import_module", _patched_import)

    with pytest.raises(AudioDecodeError, match="maximum allowed duration"):
        decode_audio_bytes(b"fake-compressed-ogg", target_sr=16_000, max_duration_s=2.0)

    # Must request exactly max_native_frames + 1 (never unbounded read(-1)).
    assert read_limits == [32_001]


def test_high2_slowloris_body_timeout_and_duplicate_content_type() -> None:
    engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text="never"),
        backend_name="stream",
        model_name="slowloris-guard",
    )
    cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        request_timeout_s=0.25,
        allow_soundfile=False,
    )
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        # 1. Duplicate Content-Type headers -> 400 Bad Request.
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: multipart/form-data; boundary=aaa\r\n"
                b"Content-Type: multipart/form-data; boundary=bbb\r\n"
                b"Content-Length: 10\r\n\r\n"
                b"0123456789"
            ),
        )
        assert status == HTTPStatus.BAD_REQUEST

        # 2. Missing Content-Type header -> 400 Bad Request.
        status, _, _ = _send_raw_http_request(
            server.host,
            server.port,
            (
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 10\r\n\r\n"
                b"0123456789"
            ),
        )
        assert status == HTTPStatus.BAD_REQUEST

        # 3. Slow-drip Slowloris attack: send 1 byte every 0.06s over 0.25s total deadline -> 408.
        t_start = time.monotonic()
        with socket.create_connection((server.host, server.port), timeout=5.0) as sock:
            sock.settimeout(3.0)
            sock.sendall(
                b"POST /v1/audio/transcriptions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: multipart/form-data; boundary=slow\r\n"
                b"Content-Length: 500\r\n\r\n"
            )
            for _ in range(15):
                readable, _, _ = select.select([sock], [], [], 0.06)
                if readable:
                    break
                try:
                    sock.sendall(b"x")
                except OSError:
                    break

            raw_chunks: list[bytes] = []
            while True:
                try:
                    chunk = sock.recv(4096)
                except (TimeoutError, OSError):
                    break
                if not chunk:
                    break
                raw_chunks.append(chunk)

        elapsed_s = time.monotonic() - t_start
        raw_resp = b"".join(raw_chunks)
        assert raw_resp.startswith(b"HTTP/1.1 408 ")
        assert elapsed_s < 2.0
        _, _, body_408 = raw_resp.partition(b"\r\n\r\n")
        assert json.loads(body_408.decode("utf-8"))["error"]["code"] == "request_timeout"


def test_high3_multipart_boundary_collision_whitespace_and_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_bytes = _make_sine_wav(0.05)

    # 1. Explicit boundary colliding with prompt field value -> ValueError.
    with pytest.raises(ValueError, match="collides"):
        encode_multipart_form_data(
            {"prompt": "hello --my-boundary world"},
            file_bytes=wav_bytes,
            boundary="my-boundary",
        )

    # 2. Explicit boundary colliding with file_bytes -> ValueError.
    with pytest.raises(ValueError, match="collides"):
        encode_multipart_form_data(
            {},
            file_bytes=b"prefix-my-boundary-suffix",
            boundary="my-boundary",
        )

    # 3. Auto-generated boundary retries when first candidate collides with prompt.
    tokens = iter(["0000" * 8, "1111" * 8])
    monkeypatch.setattr("quraq.serve_bridge.secrets.token_hex", lambda _n: next(tokens))
    ct, body = encode_multipart_form_data(
        {"prompt": f"contains quraq-{'0000' * 8} inside"},
        file_bytes=wav_bytes,
    )
    assert f"quraq-{'1111' * 8}" in ct
    parsed = parse_multipart_form_data(ct, body)
    assert any(p.name == "prompt" and "quraq-" in p.value.decode("utf-8") for p in parsed)

    # 4. Non-token RFC 2046 boundary is automatically quoted and roundtrips cleanly.
    ct_quoted, body_quoted = encode_multipart_form_data(
        {"language": "kk"},
        file_bytes=wav_bytes,
        boundary="my (boundary)",
    )
    assert ct_quoted == 'multipart/form-data; boundary="my (boundary)"'
    assert len(parse_multipart_form_data(ct_quoted, body_quoted)) == 2

    # 5. Trailing space / whitespace-only boundaries rejected in both encoder & parser.
    for bad_boundary in ("abc ", "   ", ""):
        with pytest.raises(ValueError):
            encode_multipart_form_data({}, file_bytes=wav_bytes, boundary=bad_boundary)
        with pytest.raises(MultipartParseError):
            parse_multipart_form_data(
                f'multipart/form-data; boundary="{bad_boundary}"',
                body,
            )

    # 6. Duplicate boundary= parameters rejected in parser.
    with pytest.raises(MultipartParseError, match="duplicate"):
        parse_multipart_form_data(
            "multipart/form-data; boundary=aaa; boundary=bbb",
            body,
        )


def test_med4_post_transcription_request_response_format_text() -> None:
    seen_accept: list[str] = []

    def mock_infer(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del waveform, sr, language, prompt
        return InferenceResult(text="Сәлем, plain text!", language="kk", confidence=0.95)

    engine = CallableInferenceAdapter(mock_infer, backend_name="stream", model_name="text-fmt")
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        # Also verify via post_transcription_request directly with response_format="text".
        res = post_transcription_request(
            server.base_url,
            _make_sine_wav(0.05),
            response_format="text",
        )
        assert res.text == "Сәлем, plain text!"
        assert res.language is None
        assert res.confidence is None
        assert res.engine == "unknown"
        assert res.escalated is False
        assert res.fallback_used is False
        assert res.duration_ms == pytest.approx(res.client_latency_ms)
        assert res.duration_ms >= 0.0

    # Verify Accept header is text/plain when response_format="text".
    class _AcceptCaptureHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:  # noqa: N802
            seen_accept.append(self.headers.get("Accept", ""))
            cl = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(cl)
            out = "Қазақша мәтін".encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptCaptureHandler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        res2 = post_transcription_request(
            f"http://{srv.server_address[0]}:{srv.server_address[1]}",
            _make_sine_wav(0.05),
            response_format="text",
        )
        assert res2.text == "Қазақша мәтін"
        assert seen_accept == ["text/plain"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5.0)


def test_med5_ctc_strict_bool_shape_and_unicode_content_length() -> None:
    def dec(ids: list[int]) -> str:
        return ",".join(str(i) for i in ids)

    valid_logits = [[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]]

    # Bool lengths rejected strictly with ValueError.
    with pytest.raises(ValueError):
        ctc_greedy_decode_with_confidence(valid_logits, True, blank_id=2, decode_fn=dec)
    with pytest.raises(ValueError):
        ctc_greedy_decode_with_confidence(valid_logits, [True], blank_id=2, decode_fn=dec)
    with pytest.raises(ValueError):
        ctc_greedy_decode_with_confidence(valid_logits, [-1], blank_id=2, decode_fn=dec)

    # 1D and 4D logits raise ValueError (never raw TypeError).
    with pytest.raises(ValueError):
        ctc_greedy_decode_with_confidence([1.0, 2.0, 3.0], [1], blank_id=2, decode_fn=dec)
    with pytest.raises(ValueError):
        ctc_greedy_decode_with_confidence([[[[1.0, 2.0]]]], [1], blank_id=2, decode_fn=dec)
    with pytest.raises(ValueError):
        ctc_greedy_decode_with_confidence([[[True, 0.0, 0.0]]], [1], blank_id=2, decode_fn=dec)

    # Unicode superscript "²" in Content-Length must not crash int() in _read_bounded_http_response.
    class _FakeUnicodeClResp:
        headers = {"Content-Length": "²"}

        def __init__(self, payload: bytes) -> None:
            self._bio = io.BytesIO(payload)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

    body = _read_bounded_http_response(_FakeUnicodeClResp(b'{"text":"ok"}'), 256)
    assert body == b'{"text":"ok"}'


def test_low_loopback_detection_fail_fast_validation_and_zero_offset_clipping(
    tmp_path: Path,
) -> None:
    assert _is_loopback_host("127.0.0.1")
    assert _is_loopback_host("127.0.0.2")
    assert _is_loopback_host("localhost")
    assert _is_loopback_host("::1")
    assert not _is_loopback_host("10.0.0.1")
    assert not _is_loopback_host("asr.example.com")

    # Non-bool fail_fast rejected cleanly.
    manifest_path = _create_sample_manifest(tmp_path)
    with pytest.raises(ValueError, match="fail_fast"):
        evaluate_cascade_e2e(
            manifest_path,
            gateway_url="http://127.0.0.1:8080",
            audio_root=tmp_path,
            fail_fast="yes",  # type: ignore[arg-type]
        )

    # audio_offset_s == 0.0 with shorter entry.duration_s slices leading segment accurately.
    wav_path = tmp_path / "full_1s.wav"
    wav_path.write_bytes(_make_sine_wav(duration_s=1.0, sample_rate_hz=16_000))
    entry = AudioManifestEntry(
        id="lead-clip",
        audio_path=str(wav_path),
        audio_offset_s=0.0,
        duration_s=0.4,
        sample_rate_hz=16_000,
        text="Сәлем",
        split="test",
    )
    clip_manifest = tmp_path / "lead_clip.jsonl"
    write_manifest_jsonl([entry], clip_manifest, allowed_root=tmp_path)

    received_lengths: list[int] = []

    def inspect_wav(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del sr, language, prompt
        received_lengths.append(len(waveform))
        return InferenceResult(text="Сәлем", language="kk", confidence=0.95)

    engine = CallableInferenceAdapter(inspect_wav, backend_name="stream", model_name="clip-test")
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        rep = evaluate_cascade_e2e(
            clip_manifest,
            gateway_url=server.base_url,
            cascade_mode="stream",
            audio_root=tmp_path,
        )

    assert rep["error_count"] == 0
    assert received_lengths == [6_400]  # 0.4s at 16 kHz


# ---------------------------------------------------------------------------
# 7. Persistent Single-Worker Inference Thread Regression Tests (CUDA Affinity)
# ---------------------------------------------------------------------------


def test_bridge_server_runs_inference_on_single_persistent_worker_thread() -> None:
    worker_idents: list[int] = []
    worker_names: list[str] = []

    def record_thread_engine(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del waveform, sr, language, prompt
        worker_idents.append(threading.get_ident())
        worker_names.append(threading.current_thread().name)
        return InferenceResult(text="ok", language="kk", confidence=0.95)

    engine = CallableInferenceAdapter(
        record_thread_engine,
        backend_name="stream",
        model_name="cuda-affinity-test",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    wav_bytes = _make_sine_wav(0.05)
    main_ident = threading.get_ident()

    with QuraqServeBridgeServer(engine, config=cfg) as server:
        for _ in range(5):
            # Each post_transcription_request opens a fresh HTTP connection (new handler thread).
            res = post_transcription_request(
                server.base_url,
                wav_bytes,
                response_format="json",
            )
            assert res.text == "ok"

    assert len(worker_idents) == 5
    assert len(set(worker_idents)) == 1
    assert worker_idents[0] != main_ident
    assert all(name.startswith("quraq-bridge-infer") for name in worker_names)


def test_bridge_server_healthz_responsive_during_slow_inference() -> None:
    infer_started = threading.Event()
    release_infer = threading.Event()

    def blocking_engine(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del waveform, sr, language, prompt
        infer_started.set()
        release_infer.wait(timeout=5.0)
        return InferenceResult(text="done", language="kk", confidence=0.99)

    engine = CallableInferenceAdapter(
        blocking_engine,
        backend_name="qwen3_asr",
        model_name="quraq-1.7b",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    wav_bytes = _make_sine_wav(0.05)

    with QuraqServeBridgeServer(engine, config=cfg) as server:
        post_result: list[str] = []
        post_error: list[BaseException] = []

        def _run_post() -> None:
            try:
                res = post_transcription_request(
                    server.base_url,
                    wav_bytes,
                    response_format="json",
                )
                post_result.append(res.text)
            except BaseException as exc:  # noqa: BLE001
                post_error.append(exc)

        bg = threading.Thread(target=_run_post, daemon=True)
        bg.start()
        assert infer_started.wait(timeout=5.0)

        try:
            t0 = time.perf_counter()
            conn = http.client.HTTPConnection(server.host, server.port, timeout=2.0)
            conn.request("GET", "/healthz")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            health_elapsed_s = time.perf_counter() - t0
            conn.close()

            assert resp.status == HTTPStatus.OK
            assert body == {"status": "ok", "model": "quraq-1.7b", "backend": "qwen3_asr"}
            assert health_elapsed_s < 0.5
        finally:
            release_infer.set()
            bg.join(timeout=5.0)

        assert not post_error
        assert post_result == ["done"]


def test_bridge_server_restart_lifecycle_no_leaked_worker_threads() -> None:
    def _live_infer_thread_idents() -> set[int]:
        return {
            t.ident
            for t in threading.enumerate()
            if t.ident is not None and t.name.startswith("quraq-bridge-infer") and t.is_alive()
        }

    baseline_idents = _live_infer_thread_idents()
    seen_idents: list[int] = []

    def tracking_engine(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        del waveform, sr, language, prompt
        seen_idents.append(threading.get_ident())
        return InferenceResult(text="restarted", language="kk", confidence=0.92)

    engine = CallableInferenceAdapter(
        tracking_engine,
        backend_name="stream",
        model_name="restart-test",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    server = QuraqServeBridgeServer(engine, config=cfg)
    wav_bytes = _make_sine_wav(0.05)

    # Cycle 1
    server.start()
    try:
        res1 = post_transcription_request(server.base_url, wav_bytes, response_format="json")
        assert res1.text == "restarted"
    finally:
        server.stop()
    assert len(seen_idents) == 1
    assert seen_idents[0] not in _live_infer_thread_idents()

    # Cycle 2 (clean restart)
    server.start()
    try:
        res2 = post_transcription_request(server.base_url, wav_bytes, response_format="json")
        assert res2.text == "restarted"
    finally:
        server.stop()
    assert len(seen_idents) == 2
    assert seen_idents[1] not in _live_infer_thread_idents()
    assert _live_infer_thread_idents() == baseline_idents


def test_bridge_server_shutting_down_executor_returns_503() -> None:
    engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text="never"),
        backend_name="stream",
        model_name="shutdown-race-test",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    wav_bytes = _make_sine_wav(0.05)

    with QuraqServeBridgeServer(engine, config=cfg) as server:
        # Simulate a late request arriving right as the inference executor is shutting down.
        assert server._inference_executor is not None
        server._inference_executor.shutdown(wait=True)

        ct, body = encode_multipart_form_data(
            {},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": ct, "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        conn.close()

        assert resp.status == HTTPStatus.SERVICE_UNAVAILABLE
        assert payload["error"]["code"] == "service_unavailable"


# ---------------------------------------------------------------------------
# 8. Qwen3-ASR Language Normalization & Kazakh Registration Regression Tests
# ---------------------------------------------------------------------------


def test_normalize_qwen3_asr_language_iso_aliases_and_auto() -> None:
    assert _normalize_qwen3_asr_language(None) is None
    assert _normalize_qwen3_asr_language("") is None
    assert _normalize_qwen3_asr_language("   ") is None
    assert _normalize_qwen3_asr_language("auto") is None
    assert _normalize_qwen3_asr_language("AUTO") is None

    for kk_alias in ("kk", "KK", "kaz", "kazakh", "Kazakh", "қазақша", "Қазақша", "казахский"):
        assert _normalize_qwen3_asr_language(kk_alias) == "Kazakh"
    for ru_alias in ("ru", "RU", "rus", "russian", "Russian", "русский"):
        assert _normalize_qwen3_asr_language(ru_alias) == "Russian"
    for en_alias in ("en", "EN", "eng", "english", "English", "английский"):
        assert _normalize_qwen3_asr_language(en_alias) == "English"

    assert _normalize_qwen3_asr_language("turkish") == "Turkish"
    assert _normalize_qwen3_asr_language(" Cantonese ") == "Cantonese"


def test_qwen3_adapter_load_registers_checkpoint_kazakh_in_supported_languages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib as _importlib

    fake_utils_mod = types.ModuleType("qwen_asr.inference.utils")
    fake_utils_mod.SUPPORTED_LANGUAGES = ["Chinese", "English", "Russian"]  # type: ignore[attr-defined]

    fake_qwen3_mod = types.ModuleType("qwen_asr.inference.qwen3_asr")
    fake_qwen3_mod.SUPPORTED_LANGUAGES = ["Chinese", "English", "Russian"]  # type: ignore[attr-defined]

    class _InnerConfig:
        support_languages = ["Kazakh", "Russian", "English"]

    class _InnerModel:
        config = _InnerConfig()

    class _LoadedQwen3Model:
        model = _InnerModel()

        def transcribe(
            self,
            *,
            audio: Any,
            context: str,
            language: str | None,
        ) -> list[Any]:
            del audio, context
            # Mimic upstream qwen_asr.inference.utils.validate_language check.
            if language is not None and language not in fake_utils_mod.SUPPORTED_LANGUAGES:  # type: ignore[attr-defined]
                raise ValueError(
                    f"Unsupported language: {language}. "
                    f"Supported: {fake_utils_mod.SUPPORTED_LANGUAGES}"  # type: ignore[attr-defined]
                )

            class _Item:
                text = "Сәлем, Қазақстан!"
                confidence = 0.96

            item = _Item()
            item.language = language or "Kazakh"  # type: ignore[attr-defined]
            return [item]

    class _FakeQwen3ASRModelCls:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _LoadedQwen3Model:
            del model_id, kwargs
            return _LoadedQwen3Model()

    fake_qwen_asr_pkg = types.ModuleType("qwen_asr")
    fake_qwen_asr_pkg.Qwen3ASRModel = _FakeQwen3ASRModelCls  # type: ignore[attr-defined]

    class _FakeTorch:
        float32 = "float32"
        bfloat16 = "bfloat16"

        @staticmethod
        def inference_mode() -> Any:
            import contextlib

            return contextlib.nullcontext()

    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", fake_utils_mod)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.qwen3_asr", fake_qwen3_mod)

    real_import = _importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        if name == "torch":
            return _FakeTorch
        if name == "qwen_asr":
            return fake_qwen_asr_pkg
        if name == "qwen_asr.inference.utils":
            return fake_utils_mod
        if name == "qwen_asr.inference.qwen3_asr":
            return fake_qwen3_mod
        return real_import(name, package)

    monkeypatch.setattr("quraq.serve_bridge.importlib.import_module", _patched_import)

    adapter = Qwen3ASRInferenceAdapter("quraq-1.7b-kazakh", device="cpu")
    adapter.load()

    assert "Kazakh" in fake_utils_mod.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]
    assert "Kazakh" in fake_qwen3_mod.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]

    res_kk = adapter.transcribe([0.05] * 160, 16_000, language="kk")
    assert res_kk.text == "Сәлем, Қазақстан!"
    assert res_kk.language == "Kazakh"

    res_kazakh = adapter.transcribe([0.05] * 160, 16_000, language="Kazakh")
    assert res_kazakh.text == "Сәлем, Қазақстан!"
    assert res_kazakh.language == "Kazakh"


def test_qwen3_adapter_retries_auto_lid_on_unsupported_language_without_http_500() -> None:
    seen_languages: list[str | None] = []

    class _StrictMockModel:
        def transcribe(
            self,
            *,
            audio: Any,
            context: str,
            language: str | None,
        ) -> list[Any]:
            del audio, context
            seen_languages.append(language)
            if language is not None and language not in ("Kazakh", "Russian", "English"):
                raise ValueError(
                    f"Unsupported language: {language}. Supported: ['Kazakh', 'Russian', 'English']"
                )

            class _Item:
                text = "Автоматты тіл анықтау"
                language = "Kazakh"
                confidence = 0.91

            return [_Item()]

    adapter = Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", model=_StrictMockModel())
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    wav_bytes = _make_sine_wav(0.05)

    with QuraqServeBridgeServer(adapter, config=cfg) as server:
        # 1. OpenAI ISO code "kk" normalizes to "Kazakh" and succeeds directly.
        res_kk = post_transcription_request(
            server.base_url,
            wav_bytes,
            language="kk",
            response_format="json",
        )
        assert res_kk.text == "Автоматты тіл анықтау"

        # 2. Unknown language triggers graceful single retry with language=None (HTTP 200, not 500).
        res_unknown = post_transcription_request(
            server.base_url,
            wav_bytes,
            language="Klingon",
            response_format="json",
        )
        assert res_unknown.text == "Автоматты тіл анықтау"

    assert seen_languages == ["Kazakh", "Klingon", None]


def test_qwen3_supported_languages_tuple_rebind_across_submodules_and_missing_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Immutable tuple & frozenset across dynamically discovered qwen_asr.* submodules.
    extra_mod_a = types.ModuleType("qwen_asr.inference.custom_a")
    extra_mod_a.SUPPORTED_LANGUAGES = ("Chinese", "English", "Russian")  # type: ignore[attr-defined]
    extra_mod_b = types.ModuleType("qwen_asr.inference.custom_b")
    extra_mod_b.SUPPORTED_LANGUAGES = frozenset({"Chinese", "English"})  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "qwen_asr.inference.custom_a", extra_mod_a)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.custom_b", extra_mod_b)

    class _Cfg:
        support_languages = ["Kazakh", "Russian"]

    class _ModelWithCfg:
        config = _Cfg()

    Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", model=_ModelWithCfg())
    assert "Kazakh" in extra_mod_a.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]
    assert "Kazakh" in extra_mod_b.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]

    # 2. When no qwen_asr allowlist exists, a warning is logged instead of silent suppression.
    monkeypatch.delitem(sys.modules, "qwen_asr.inference.custom_a", raising=False)
    monkeypatch.delitem(sys.modules, "qwen_asr.inference.custom_b", raising=False)
    with caplog.at_level(logging.WARNING, logger="quraq.eval._qwen3_lang"):
        Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", model=_ModelWithCfg())
    assert any(
        "qwen3_asr_supported_languages_not_found" in rec.getMessage() for rec in caplog.records
    )


def test_qwen3_language_validation_eager_default_non_lang_error_and_precheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (d) Control-char and non-str rejection in _normalize_qwen3_asr_language.
    for bad_lang in (123, True, ["kk"], "kk\r\nX-Inject: 1", "Kazakh\x00", "\t"):
        with pytest.raises(ValueError):
            _normalize_qwen3_asr_language(bad_lang)  # type: ignore[arg-type]

    # (d) set / frozenset extraction (deterministic sorted order) & ignoring str/bytes/dict.
    class _SetCfg:
        support_languages = frozenset({"Russian", "Kazakh", "English"})

    class _SetModel:
        config = _SetCfg()

        @staticmethod
        def get_supported_languages() -> Any:
            return {"Uzbek", "Kazakh"}

    assert _extract_model_supported_languages(_SetModel()) == [
        "English",
        "Kazakh",
        "Russian",
        "Uzbek",
    ]

    class _IgnoredTypesModel:
        class _BadCfg:
            support_languages = "Kazakh"  # str must not be iterated char-by-char

        config = _BadCfg()

        @staticmethod
        def get_supported_languages() -> Any:
            return {"Kazakh": True}  # Mapping must be ignored

    assert _extract_model_supported_languages(_IgnoredTypesModel()) == []

    # set / frozenset registration into qwen_asr modules.
    mod_set = types.ModuleType("qwen_asr.inference.set_mod")
    mod_set.SUPPORTED_LANGUAGES = {"English"}  # type: ignore[attr-defined]
    mod_fset = types.ModuleType("qwen_asr.inference.fset_mod")
    mod_fset.SUPPORTED_LANGUAGES = frozenset({"Russian"})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.set_mod", mod_set)
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.fset_mod", mod_fset)
    updated = _register_qwen3_asr_supported_languages(["Kazakh"])
    assert updated >= 2
    assert "Kazakh" in mod_set.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]
    assert "Kazakh" in mod_fset.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]

    # (b) Eager validation & normalization of default_language in __init__.
    with pytest.raises(ValueError):
        Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", default_language="kk\n")
    with pytest.raises(ValueError):
        Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", default_language=42)  # type: ignore[arg-type]

    default_seen: list[str | None] = []

    class _DefaultLangModel:
        def transcribe(
            self,
            *,
            audio: Any,
            context: str,
            language: str | None,
        ) -> list[Any]:
            del audio, context
            default_seen.append(language)

            class _Item:
                text = "Сәлем"
                language = "Kazakh"
                confidence = 0.95

            return [_Item()]

    default_adapter = Qwen3ASRInferenceAdapter(
        "quraq-1.7b",
        device="cpu",
        default_language="kk",
        model=_DefaultLangModel(),
    )
    assert default_adapter._default_language == "Kazakh"
    default_adapter.transcribe([0.05] * 160, 16_000)
    assert default_seen == ["Kazakh"]

    # (c) Pre-check fallback when model declares support_languages -> single call with None.
    precheck_seen: list[str | None] = []

    class _DeclaredLangModel:
        class _Cfg:
            support_languages = ["Kazakh", "Russian", "English"]

        config = _Cfg()

        def transcribe(
            self,
            *,
            audio: Any,
            context: str,
            language: str | None,
        ) -> list[Any]:
            del audio, context
            precheck_seen.append(language)

            class _Item:
                text = "Precheck auto-LID"
                language = "Kazakh"
                confidence = 0.9

            return [_Item()]

    precheck_adapter = Qwen3ASRInferenceAdapter(
        "quraq-1.7b",
        device="cpu",
        model=_DeclaredLangModel(),
    )
    res_pre = precheck_adapter.transcribe([0.05] * 160, 16_000, language="Klingon")
    assert res_pre.text == "Precheck auto-LID"
    assert precheck_seen == [None]  # Single call directly with None (no wasted failing attempt)

    # (a) Legitimate non-language ValueError must NOT be retried or swallowed (propagates & -> 500).
    corrupt_calls = 0

    class _CorruptAudioModel:
        def transcribe(
            self,
            *,
            audio: Any,
            context: str,
            language: str | None,
        ) -> list[Any]:
            nonlocal corrupt_calls
            del audio, context, language
            corrupt_calls += 1
            raise ValueError("corrupt audio shape")

    corrupt_adapter = Qwen3ASRInferenceAdapter(
        "quraq-1.7b",
        device="cpu",
        model=_CorruptAudioModel(),
    )
    with pytest.raises(ValueError, match="corrupt audio shape"):
        corrupt_adapter.transcribe([0.05] * 160, 16_000, language="kk")
    assert corrupt_calls == 1

    # Also verify over live HTTP server -> HTTP 500 inference_error, still called once.
    corrupt_calls = 0
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    with QuraqServeBridgeServer(corrupt_adapter, config=cfg) as server:
        ct, body = encode_multipart_form_data(
            {"language": "kk"},
            file_field="file",
            file_bytes=_make_sine_wav(0.05),
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": ct, "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == HTTPStatus.INTERNAL_SERVER_ERROR
        assert payload["error"]["code"] == "inference_error"
    assert corrupt_calls == 1


# ---------------------------------------------------------------------------
# 9. Hardening regression tests (BCP-47, clean_speech, Queue/Timeout, Stream Guards)
# ---------------------------------------------------------------------------


def test_bcp47_locales_codeswitch_auto_lid_and_stock_model_kazakh_preservation() -> None:
    # BCP-47 region locales map to canonical Qwen3-ASR names.
    for kk_tag in ("kk-KZ", "kk_KZ", "KK-kz"):
        assert _normalize_qwen3_asr_language(kk_tag) == "Kazakh"
    for ru_tag in ("ru-RU", "ru_RU"):
        assert _normalize_qwen3_asr_language(ru_tag) == "Russian"
    for en_tag in ("en-US", "en-GB", "en_US", "en_GB"):
        assert _normalize_qwen3_asr_language(en_tag) == "English"

    # Code-switching & multilingual tags map cleanly to None (auto-LID), never mangled.
    for auto_tag in (
        "kk-ru",
        "kk-en",
        "ru-en",
        "kk-ru-en",
        "cs",
        "mixed",
        "multilingual",
        "auto",
    ):
        assert _normalize_qwen3_asr_language(auto_tag) is None

    # Fine-tuned checkpoint without config.support_languages (only stock get_supported_languages):
    # must NOT exclude "Kazakh"!
    class _StockOnlyModel:
        @staticmethod
        def get_supported_languages() -> list[str]:
            return ["Chinese", "English", "Russian"]

    extracted = _extract_model_supported_languages(_StockOnlyModel())
    assert "Kazakh" in extracted
    assert "Russian" in extracted
    assert "English" in extracted


def test_stream_adapter_short_silence_padding_language_norm_and_long_chunking() -> None:
    received_lens: list[int] = []
    chunked_called_lens: list[int] = []

    class _Cfg:
        blank_id = 2
        sample_rate_hz = 16_000

    class _FakeStreamRuntime:
        config = _Cfg()

        def forward_logits(self, features: Any, attention_mask: Any = None) -> tuple[Any, Any]:
            del attention_mask
            received_lens.append(len(features))
            return ([[[5.0, 0.0, 0.0]]], [1])

        def decode_ids(self, ids: list[int]) -> str:
            return "Сәлем" if ids else ""

        def transcribe_streaming_chunked(self, waveform: Any) -> tuple[str, dict[str, float]]:
            chunked_called_lens.append(len(waveform))
            return ("Ұзақ жазба", {"num_chunks": 23.0})

    adapter = StreamInferenceAdapter(
        "quraq-stream-0.6b", device="cpu", runtime=_FakeStreamRuntime()
    )

    # 1. Short silent clip (<640 samples, peak <1e-6) -> "" without calling forward_logits.
    res_sil = adapter.transcribe([0.0] * 160, 16_000, language="auto")
    assert res_sil.text == ""
    assert res_sil.language is None
    assert res_sil.confidence is None
    assert received_lens == []

    # 2. Short non-silent clip (<640 samples) -> padded to 640 samples + BCP-47 language normalized.
    res_short = adapter.transcribe([0.2] * 160, 16_000, language="kk-KZ")
    assert res_short.text == "Сәлем"
    assert res_short.language == "Kazakh"
    assert received_lens == [640]

    # 3. Code-switching language tag normalizes to None on stream adapter too.
    res_cs = adapter.transcribe([0.2] * 640, 16_000, language="kk-ru")
    assert res_cs.language is None

    # 4. Long clip (>45s) delegates to runtime.transcribe_streaming_chunked instead of O(T^2).
    long_wav = [0.05] * (46 * 16_000)
    res_long = adapter.transcribe(long_wav, 16_000, language="kk")
    assert res_long.text == "Ұзақ жазба"
    assert res_long.language == "Kazakh"
    assert chunked_called_lens == [46 * 16_000]
    assert len(received_lens) == 2  # forward_logits NOT called for 46s audio


def test_clean_speech_end_to_end_multipart_default_override_and_validation(tmp_path: Path) -> None:
    raw_disfluent = "э-э сәлем сәлем әлем!!"
    engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text=raw_disfluent, language="kk", confidence=0.95),
        backend_name="stream",
        model_name="clean-speech-test",
    )
    wav_bytes = _make_sine_wav(0.1)

    # 1. Default off, enabled per request via clean_speech=True.
    server = create_bridge_server(
        backend="stream",
        model_id="clean-speech-test",
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        default_clean_speech=False,
        engine=engine,
    )
    with server:
        raw_res = post_transcription_request(server.base_url, wav_bytes, response_format="json")
        assert raw_res.text == raw_disfluent

        cleaned_res = post_transcription_request(
            server.base_url,
            wav_bytes,
            response_format="json",
            clean_speech=True,
        )
        assert cleaned_res.text == "Сәлем әлем!"

        # Invalid clean_speech field value -> 400 Bad Request.
        ct_bad, body_bad = encode_multipart_form_data(
            {"clean_speech": "maybe"},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_bad,
            headers={"Content-Type": ct_bad, "Content-Length": str(len(body_bad))},
        )
        resp = conn.getresponse()
        assert resp.status == HTTPStatus.BAD_REQUEST
        resp.read()
        conn.close()

    # 2. default_clean_speech=True cleans by default and can be disabled with clean_speech="false".
    server_default_on = create_bridge_server(
        backend="stream",
        model_id="clean-speech-test",
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        default_clean_speech=True,
        engine=engine,
    )
    with server_default_on:
        res_on = post_transcription_request(
            server_default_on.base_url,
            wav_bytes,
            response_format="json",
        )
        assert res_on.text == "Сәлем әлем!"

        ct_off, body_off = encode_multipart_form_data(
            {"clean_speech": "false"},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(
            server_default_on.host, server_default_on.port, timeout=5.0
        )
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_off,
            headers={"Content-Type": ct_off, "Content-Length": str(len(body_off))},
        )
        resp = conn.getresponse()
        assert resp.status == HTTPStatus.OK
        assert json.loads(resp.read().decode("utf-8"))["text"] == raw_disfluent
        conn.close()

    # 3. evaluate_cascade_e2e forwards clean_speech=True cleanly.
    wav_path = tmp_path / "cs_utt.wav"
    wav_path.write_bytes(wav_bytes)
    entry = AudioManifestEntry(
        id="cs-1",
        audio_path=str(wav_path),
        duration_s=0.1,
        sample_rate_hz=16_000,
        text="Сәлем әлем!",
        split="test",
    )
    manifest_path = tmp_path / "cs_manifest.jsonl"
    write_manifest_jsonl([entry], manifest_path, allowed_root=tmp_path)
    with server:
        rep = evaluate_cascade_e2e(
            manifest_path,
            gateway_url=server.base_url,
            cascade_mode="stream",
            audio_root=tmp_path,
            clean_speech=True,
        )
        assert rep["strict"]["wer"] == pytest.approx(0.0)


def test_preload_healthz_readiness_bounded_queue_and_inference_timeout() -> None:
    load_thread_idents: list[int] = []
    infer_thread_idents: list[int] = []
    started = threading.Event()
    release = threading.Event()

    class _PreloadableEngine:
        @property
        def backend_name(self) -> str:
            return "stream"

        @property
        def model_name(self) -> str:
            return "preload-test"

        def load(self) -> None:
            load_thread_idents.append(threading.get_ident())

        def transcribe(
            self,
            waveform: Any,
            sample_rate_hz: int,
            *,
            language: str | None = None,
            prompt: str | None = None,
        ) -> InferenceResult:
            del waveform, sample_rate_hz, language, prompt
            infer_thread_idents.append(threading.get_ident())
            started.set()
            release.wait(timeout=5.0)
            return InferenceResult(text="ok", confidence=0.95)

    engine = _PreloadableEngine()
    cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        preload=True,
        max_pending_requests=1,
        request_timeout_s=2.0,
    )
    wav_bytes = _make_sine_wav(0.05)

    with QuraqServeBridgeServer(engine, config=cfg) as server:
        assert server.is_ready
        assert len(load_thread_idents) == 1
        assert load_thread_idents[0] != threading.get_ident()

        # When ready flag is cleared (e.g. during shutdown), /healthz returns 503 not_ready.
        server._ready.clear()
        conn = http.client.HTTPConnection(server.host, server.port, timeout=2.0)
        conn.request("GET", "/healthz")
        resp_503 = conn.getresponse()
        body_503 = json.loads(resp_503.read().decode("utf-8"))
        conn.close()
        assert resp_503.status == HTTPStatus.SERVICE_UNAVAILABLE
        assert body_503["status"] == "not_ready"
        server._ready.set()

        # Occupy the single pending slot with a blocking request -> 2nd gets 503 server_busy.
        first_out: list[str] = []

        def _first_call() -> None:
            r = post_transcription_request(server.base_url, wav_bytes, response_format="json")
            first_out.append(r.text)

        t1 = threading.Thread(target=_first_call, daemon=True)
        t1.start()
        assert started.wait(timeout=3.0)

        try:
            ct, body = encode_multipart_form_data({}, file_field="file", file_bytes=wav_bytes)
            conn2 = http.client.HTTPConnection(server.host, server.port, timeout=2.0)
            conn2.request(
                "POST",
                "/v1/audio/transcriptions",
                body=body,
                headers={"Content-Type": ct, "Content-Length": str(len(body))},
            )
            resp_busy = conn2.getresponse()
            busy_payload = json.loads(resp_busy.read().decode("utf-8"))
            conn2.close()
            assert resp_busy.status == HTTPStatus.SERVICE_UNAVAILABLE
            assert busy_payload["error"]["code"] == "server_busy"
        finally:
            release.set()
            t1.join(timeout=5.0)

        assert first_out == ["ok"]
        # load() and transcribe() ran on the EXACT same persistent worker thread!
        assert infer_thread_idents == load_thread_idents

    # Inference timeout -> 504 gateway_timeout (code="inference_timeout").
    slow_release = threading.Event()
    slow_engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: (
            slow_release.wait(timeout=2.0),
            InferenceResult(text="late"),
        )[1],
        backend_name="stream",
        model_name="timeout-test",
    )
    timeout_cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        request_timeout_s=0.15,
    )
    with QuraqServeBridgeServer(slow_engine, config=timeout_cfg) as server_to:
        try:
            ct, body = encode_multipart_form_data({}, file_field="file", file_bytes=wav_bytes)
            conn_to = http.client.HTTPConnection(server_to.host, server_to.port, timeout=5.0)
            conn_to.request(
                "POST",
                "/v1/audio/transcriptions",
                body=body,
                headers={"Content-Type": ct, "Content-Length": str(len(body))},
            )
            resp_504 = conn_to.getresponse()
            payload_504 = json.loads(resp_504.read().decode("utf-8"))
            conn_to.close()
            assert resp_504.status == HTTPStatus.GATEWAY_TIMEOUT
            assert payload_504["error"]["code"] == "inference_timeout"
        finally:
            slow_release.set()


def test_decode_audio_bytes_prime_resample_ratio_skips_resample_poly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib as _importlib

    poly_called = False
    fft_called = False

    class _FakeArray:
        def __init__(self, vals: list[float]) -> None:
            self._vals = vals
            self.shape = (len(vals),)
            self.ndim = 1
            self.size = len(vals)

        def __len__(self) -> int:
            return len(self._vals)

        def tolist(self) -> list[float]:
            return list(self._vals)

    class _FakeNp:
        float32 = "float32"

        @staticmethod
        def asarray(val: Any, dtype: Any = None) -> _FakeArray:
            del dtype
            return val if isinstance(val, _FakeArray) else _FakeArray(list(val))

        @staticmethod
        def all(val: Any) -> bool:
            del val
            return True

        @staticmethod
        def isfinite(val: Any) -> Any:
            return val

        @staticmethod
        def max(val: Any) -> float:
            del val
            return 0.5

        @staticmethod
        def abs(val: Any) -> Any:
            return val

        @staticmethod
        def ascontiguousarray(val: Any, dtype: Any = None) -> Any:
            del dtype
            return val

    class _FakeSF:
        class SoundFile:
            def __init__(self, bio: Any, mode: str = "r") -> None:
                del bio, mode
                self.samplerate = 44_101  # prime-ratio vs 16_000 -> up=16000, down=44101 (>512)
                self.channels = 1

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: object) -> None:
                del args

            def read(
                self, frames: int = -1, dtype: str = "float32", always_2d: bool = False
            ) -> Any:
                del frames, dtype, always_2d
                return _FakeArray([0.1] * 441)

    class _FakeScipySignal:
        @staticmethod
        def resample_poly(wav: Any, up: int, down: int) -> Any:
            nonlocal poly_called
            del wav, up, down
            poly_called = True
            raise AssertionError("resample_poly must NOT be called when up/down > 512")

        @staticmethod
        def resample(wav: Any, num: int) -> Any:
            nonlocal fft_called
            del wav
            fft_called = True
            return _FakeArray([0.1] * num)

    real_import = _importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        if name == "soundfile":
            return _FakeSF
        if name == "numpy":
            return _FakeNp
        if name == "scipy.signal":
            return _FakeScipySignal
        return real_import(name, package)

    monkeypatch.setattr("quraq.serve_bridge.importlib.import_module", _patched_import)

    wav_out, sr_out = decode_audio_bytes(b"fake-44101hz", target_sr=16_000, allow_soundfile=True)
    assert sr_out == 16_000
    assert len(wav_out) == round(441 * 16_000 / 44_101)
    assert not poly_called
    assert fft_called


def test_evaluate_cascade_e2e_missing_audio_file_counts_as_error_when_not_fail_fast(
    tmp_path: Path,
) -> None:
    good_wav = tmp_path / "good.wav"
    good_wav.write_bytes(_make_sine_wav(0.1))
    missing_wav = tmp_path / "does_not_exist.wav"

    entries = [
        AudioManifestEntry(
            id="ok-1",
            audio_path=str(good_wav),
            duration_s=0.1,
            sample_rate_hz=16_000,
            text="Сәлем",
            split="test",
        ),
        AudioManifestEntry(
            id="missing-2",
            audio_path=str(missing_wav),
            duration_s=0.1,
            sample_rate_hz=16_000,
            text="Әлем",
            split="test",
        ),
    ]
    manifest_path = tmp_path / "partial_missing.jsonl"
    write_manifest_jsonl(entries, manifest_path, allowed_root=tmp_path)

    engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text="Сәлем", language="kk", confidence=0.95),
        backend_name="stream",
        model_name="missing-file-test",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)
    with QuraqServeBridgeServer(engine, config=cfg) as server:
        rep = evaluate_cascade_e2e(
            manifest_path,
            gateway_url=server.base_url,
            cascade_mode="stream",
            audio_root=tmp_path,
            fail_fast=False,
        )
        assert rep["total_samples"] == 2
        assert rep["error_count"] == 1
        assert rep["strict"]["wer"] == pytest.approx(0.5)

        with pytest.raises(FileNotFoundError):
            evaluate_cascade_e2e(
                manifest_path,
                gateway_url=server.base_url,
                cascade_mode="stream",
                audio_root=tmp_path,
                fail_fast=True,
            )


# ---------------------------------------------------------------------------
# 10. Regression tests (NaN, Semaphore Race, Clean Speech, Preload Failure)
# ---------------------------------------------------------------------------


def test_stream_adapter_rejects_nan_regardless_of_position() -> None:
    forward_calls = 0

    class _Cfg:
        blank_id = 2
        sample_rate_hz = 16_000

    class _CountingRuntime:
        config = _Cfg()

        def forward_logits(self, features: Any, attention_mask: Any = None) -> tuple[Any, Any]:
            nonlocal forward_calls
            del features, attention_mask
            forward_calls += 1
            return ([[[5.0, 0.0, 0.0]]], [1])

        def decode_ids(self, ids: list[int]) -> str:
            return "Сәлем" if ids else ""

    adapter = StreamInferenceAdapter("quraq-stream-0.6b", device="cpu", runtime=_CountingRuntime())

    # Both [0.2, NaN] and [NaN, 0.2] must be caught and return "" without invoking forward_logits.
    res1 = adapter.transcribe([0.2, float("nan")], 16_000, language="kk")
    res2 = adapter.transcribe([float("nan"), 0.2], 16_000, language="kk")
    assert res1 == InferenceResult(text="", language="Kazakh", confidence=None, words=())
    assert res2 == InferenceResult(text="", language="Kazakh", confidence=None, words=())
    assert forward_calls == 0


def test_semaphore_back_to_back_max_pending_1_and_post_504_recovery() -> None:
    wav_bytes = _make_sine_wav(0.05)

    # 1. Sequential back-to-back requests with max_pending_requests=1 must never get spurious 503.
    fast_engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text="fast", language="kk", confidence=0.95),
        backend_name="stream",
        model_name="seq-test",
    )
    seq_cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        max_pending_requests=1,
    )
    with QuraqServeBridgeServer(fast_engine, config=seq_cfg) as server:
        for _ in range(15):
            res = post_transcription_request(server.base_url, wav_bytes, response_format="json")
            assert res.text == "fast"

    # 2. After a 504 timeout on max_pending_requests=1, once the worker completes, slot recovers.
    call_count = 0
    release_first = threading.Event()
    first_done = threading.Event()

    def flaky_slow_engine(
        waveform: Any,
        sr: int,
        language: str | None,
        prompt: str | None,
    ) -> InferenceResult:
        nonlocal call_count
        del waveform, sr, language, prompt
        call_count += 1
        if call_count == 1:
            release_first.wait(timeout=3.0)
            first_done.set()
            return InferenceResult(text="first-late")
        return InferenceResult(text="recovered", confidence=0.99)

    rec_engine = CallableInferenceAdapter(
        flaky_slow_engine,
        backend_name="stream",
        model_name="recover-504",
    )
    rec_cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        max_pending_requests=1,
        request_timeout_s=0.15,
    )
    with QuraqServeBridgeServer(rec_engine, config=rec_cfg) as server_rec:
        ct, body = encode_multipart_form_data({}, file_field="file", file_bytes=wav_bytes)
        conn = http.client.HTTPConnection(server_rec.host, server_rec.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": ct, "Content-Length": str(len(body))},
        )
        resp_504 = conn.getresponse()
        assert resp_504.status == HTTPStatus.GATEWAY_TIMEOUT
        resp_504.read()
        conn.close()

        # Release the stalled worker and wait briefly for its done callback to free the slot.
        release_first.set()
        assert first_done.wait(timeout=3.0)
        time.sleep(0.05)

        res_after = post_transcription_request(
            server_rec.base_url,
            wav_bytes,
            response_format="json",
            timeout_s=5.0,
        )
        assert res_after.text == "recovered"


def test_clean_speech_control_chars_oversized_and_long_output_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    wav_bytes = _make_sine_wav(0.05)
    huge_text = "а" * 200_050  # exceeds CleanSpeechConfig.max_input_chars (200_000)

    engine = CallableInferenceAdapter(
        lambda w, sr, lang, p: InferenceResult(text=huge_text, language="kk", confidence=0.9),
        backend_name="stream",
        model_name="cs-hardening",
    )
    cfg = BridgeServerConfig(host="127.0.0.1", port=0, allow_soundfile=False)

    with (
        caplog.at_level(logging.WARNING, logger="quraq.serve_bridge"),
        QuraqServeBridgeServer(engine, config=cfg) as server,
    ):
        # 1. Control chars in clean_speech field ("\r\ntrue\r\n") -> 400 Bad Request.
        ct_ctrl, body_ctrl = encode_multipart_form_data(
            {"clean_speech": "\r\ntrue\r\n"},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_ctrl,
            headers={"Content-Type": ct_ctrl, "Content-Length": str(len(body_ctrl))},
        )
        resp_ctrl = conn.getresponse()
        assert resp_ctrl.status == HTTPStatus.BAD_REQUEST
        resp_ctrl.read()
        conn.close()

        # 2. Control chars in response_format field ("\r\njson\r\n") -> 400 Bad Request.
        ct_fmt, body_fmt = encode_multipart_form_data(
            {"response_format": "\r\njson\r\n"},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_fmt,
            headers={"Content-Type": ct_fmt, "Content-Length": str(len(body_fmt))},
        )
        resp_fmt = conn.getresponse()
        assert resp_fmt.status == HTTPStatus.BAD_REQUEST
        resp_fmt.read()
        conn.close()

        # 3. Oversized clean_speech field (> 64 bytes) -> 400 Bad Request.
        ct_big, body_big = encode_multipart_form_data(
            {"clean_speech": "true" + (" " * 80)},
            file_field="file",
            file_bytes=wav_bytes,
        )
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5.0)
        conn.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body_big,
            headers={"Content-Type": ct_big, "Content-Length": str(len(body_big))},
        )
        resp_big = conn.getresponse()
        assert resp_big.status == HTTPStatus.BAD_REQUEST
        resp_big.read()
        conn.close()

        # 4. >200_000-char model output with clean_speech=true -> HTTP 200 raw fallback + warning.
        res_huge = post_transcription_request(
            server.base_url,
            wav_bytes,
            response_format="json",
            clean_speech=True,
        )
        assert res_huge.text == huge_text

    assert any(
        "clean_speech_skipped error_type=ValueError" in r.getMessage() for r in caplog.records
    )


def test_preload_failure_leaves_server_not_ready_and_zero_leaked_threads() -> None:
    def _live_infer_threads() -> set[int]:
        return {
            t.ident
            for t in threading.enumerate()
            if t.ident is not None and t.name.startswith("quraq-bridge-infer") and t.is_alive()
        }

    baseline = _live_infer_threads()

    class _FailingPreloadEngine:
        @property
        def backend_name(self) -> str:
            return "qwen3_asr"

        @property
        def model_name(self) -> str:
            return "broken-preload"

        def load(self) -> None:
            raise RuntimeError("CUDA OOM during preload")

        def transcribe(
            self,
            waveform: Any,
            sample_rate_hz: int,
            *,
            language: str | None = None,
            prompt: str | None = None,
        ) -> InferenceResult:
            del waveform, sample_rate_hz, language, prompt
            return InferenceResult(text="never")

    cfg = BridgeServerConfig(host="127.0.0.1", port=0, preload=True, allow_soundfile=False)
    server = QuraqServeBridgeServer(_FailingPreloadEngine(), config=cfg)

    with pytest.raises(RuntimeError, match="CUDA OOM during preload"):
        server.start()

    assert not server.is_ready
    assert not server.is_running
    assert _live_infer_threads() == baseline


def test_preload_and_warmup_run_on_same_persistent_worker_before_ready() -> None:
    with pytest.raises(ValueError, match="warmup must be a bool"):
        BridgeServerConfig(warmup="yes")  # type: ignore[arg-type]

    events: list[tuple[str, int, str, bool]] = []
    warmup_lengths: list[int] = []
    warmup_peaks: list[float] = []
    server_holder: list[QuraqServeBridgeServer] = []

    class _WarmupTrackingEngine:
        @property
        def backend_name(self) -> str:
            return "qwen3_asr"

        @property
        def model_name(self) -> str:
            return "quraq-1.7b-warmup"

        def load(self) -> None:
            is_ready_now = server_holder[0].is_ready if server_holder else False
            events.append(
                ("load", threading.get_ident(), threading.current_thread().name, is_ready_now)
            )

        def transcribe(
            self,
            waveform: Any,
            sample_rate_hz: int,
            *,
            language: str | None = None,
            prompt: str | None = None,
        ) -> InferenceResult:
            del language, prompt
            is_ready_now = server_holder[0].is_ready if server_holder else False
            events.append(
                ("transcribe", threading.get_ident(), threading.current_thread().name, is_ready_now)
            )
            if not is_ready_now:
                assert sample_rate_hz == 16_000
                vals = waveform.tolist() if hasattr(waveform, "tolist") else list(waveform)
                warmup_lengths.append(len(vals))
                warmup_peaks.append(max(abs(float(x)) for x in vals))
            return InferenceResult(text="warmed", language="Kazakh", confidence=0.98)

    cfg = BridgeServerConfig(
        host="127.0.0.1",
        port=0,
        allow_soundfile=False,
        preload=True,
        warmup=True,
    )
    server = QuraqServeBridgeServer(_WarmupTrackingEngine(), config=cfg)
    server_holder.append(server)

    with server:
        assert server.is_ready
        # load() and warmup transcribe() both ran BEFORE server.is_ready became True.
        assert len(events) == 2
        assert events[0][0] == "load"
        assert events[1][0] == "transcribe"
        assert events[0][3] is False
        assert events[1][3] is False
        assert events[0][1] == events[1][1]
        assert events[0][1] != threading.get_ident()
        assert events[0][2].startswith("quraq-bridge-infer")
        assert warmup_lengths == [8_000]
        assert 0.005 < warmup_peaks[0] <= 0.011

        # First real HTTP request runs on the exact same warm persistent worker thread.
        res = post_transcription_request(
            server.base_url,
            _make_sine_wav(0.05),
            response_format="json",
        )
        assert res.text == "warmed"
        assert len(events) == 3
        assert events[2][0] == "transcribe"
        assert events[2][1] == events[0][1]
        assert events[2][3] is True


def test_full_duration_silence_and_non_finite_short_circuit_both_adapters() -> None:
    stream_calls = 0
    qwen_calls = 0

    class _Cfg:
        blank_id = 2
        sample_rate_hz = 16_000

    class _SpyStreamRuntime:
        config = _Cfg()

        def forward_logits(self, features: Any, attention_mask: Any = None) -> tuple[Any, Any]:
            nonlocal stream_calls
            del features, attention_mask
            stream_calls += 1
            return ([[[5.0, 0.0, 0.0]]], [1])

        def decode_ids(self, ids: list[int]) -> str:
            return "." if ids else ""

    class _SpyQwenModel:
        def transcribe(self, **kwargs: Any) -> list[Any]:
            nonlocal qwen_calls
            del kwargs
            qwen_calls += 1

            class _Item:
                text = "Сізге де."
                language = "Kazakh"
                confidence = 0.8

            return [_Item()]

    stream_adapter = StreamInferenceAdapter(
        "quraq-stream-0.6b",
        device="cpu",
        runtime=_SpyStreamRuntime(),
    )
    qwen_adapter = Qwen3ASRInferenceAdapter(
        "quraq-1.7b",
        device="cpu",
        model=_SpyQwenModel(),
    )

    # 1.0 s (16_000 samples) pure digital silence must return "" cleanly on BOTH adapters.
    silence_1s = [0.0] * 16_000
    s_res = stream_adapter.transcribe(silence_1s, 16_000, language="kk")
    q_res = qwen_adapter.transcribe(silence_1s, 16_000, language="kk")
    assert s_res == InferenceResult(text="", language="Kazakh", confidence=None, words=())
    assert q_res == InferenceResult(text="", language="Kazakh", confidence=None, words=())

    # 1.0 s waveforms containing NaN or Inf must also return "" cleanly on BOTH adapters.
    nan_1s = [0.05] * 16_000
    nan_1s[12_345] = float("nan")
    inf_1s = [0.05] * 16_000
    inf_1s[7_777] = float("inf")

    for bad_wav in (nan_1s, inf_1s):
        assert stream_adapter.transcribe(bad_wav, 16_000, language="kk") == InferenceResult(
            text="", language="Kazakh", confidence=None, words=()
        )
        assert qwen_adapter.transcribe(bad_wav, 16_000, language="kk") == InferenceResult(
            text="", language="Kazakh", confidence=None, words=()
        )

    assert stream_calls == 0
    assert qwen_calls == 0


def test_stream_adapter_and_backend_pass_hub_repo_id_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quraq.eval.gpu_eval import QuraqStreamBackend

    seen: list[object] = []
    fake_runtime = types.SimpleNamespace(
        from_pretrained=lambda model_id, **_kw: seen.append(model_id) or object()
    )
    modules = {
        "torch": types.SimpleNamespace(float32="float32", bfloat16="bfloat16"),
        "quraq.training.stream_trainer": types.SimpleNamespace(
            QuraqStreamModelRuntime=fake_runtime
        ),
    }
    monkeypatch.setattr("importlib.import_module", lambda name: modules[name])

    StreamInferenceAdapter("unbatch/quraq-stream-0.6b", device="cpu").load()
    QuraqStreamBackend("unbatch/quraq-stream-0.6b", device="cpu").load()
    assert seen == ["unbatch/quraq-stream-0.6b"] * 2
