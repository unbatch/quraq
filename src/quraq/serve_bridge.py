"""OpenAI-compatible HTTP ASR backend shim and end-to-end dual-engine cascade evaluator.

Provides a zero-extra-dependency (Python stdlib ``http.server`` / ``ThreadingHTTPServer`` +
strict RFC 7578 multipart parser + ``urllib.request``) serving bridge for ``quraq-serve``
supporting both ``Quraq-Stream-0.6B`` (``backend="stream"``) and ``Quraq-1.7B``
(``backend="qwen3_asr"``), plus an end-to-end Dual-Engine Cascade benchmark evaluator
and Markdown comparison reporter.

Heavy ML and audio libraries (``torch``, ``soundfile``, ``numpy``, ``scipy``, ``librosa``,
``qwen_asr``) are strictly lazy-imported so all security, HTTP, WAV decoding, CTC
confidence, and cascade evaluation paths run cleanly on CPU without a GPU stack.
"""

from __future__ import annotations

import argparse
import array
import contextlib
import hashlib
import hmac
import importlib
import io
import ipaddress
import itertools
import json
import logging
import math
import re
import secrets
import signal
import stat
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Protocol, cast, runtime_checkable

from quraq.data.manifest import (
    AudioManifestEntry,
    read_manifest_jsonl,
    validate_safe_audio_path,
)
from quraq.eval._qwen3_lang import (
    _extract_model_supported_languages,
    _normalize_qwen3_asr_language,
    _register_qwen3_asr_supported_languages,
)
from quraq.eval.metrics import EvalSample, EvalWord, LangTag, evaluate_samples
from quraq.eval.runner import report_to_dict
from quraq.orthography.clean_speech import clean_speech
from quraq.speech_segmentation import (
    SpeechSegmenter,
    require_speech_detector,
    resample_waveform,
)

logger = logging.getLogger(__name__)

BridgeBackendName = Literal["stream", "qwen3_asr"]
CascadeModeName = Literal["auto", "stream", "flagship"]

TARGET_SAMPLE_RATE_HZ: int = 16_000
DEFAULT_MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MiB
HARD_MAX_UPLOAD_BYTES: int = 100 * 1024 * 1024  # 100 MiB
MAX_RESPONSE_BYTES: int = 4 * 1024 * 1024  # 4 MiB (matches quraq-serve)
MAX_LANGUAGE_BYTES: int = 32
MAX_MODEL_BYTES: int = 256
MAX_MODE_FORMAT_BYTES: int = 64
MAX_PROMPT_BYTES: int = 16 * 1024
MAX_FILENAME_BYTES: int = 255
MAX_MULTIPART_PARTS: int = 32
MAX_MULTIPART_HEADER_BYTES: int = 16 * 1024
DEFAULT_REQUEST_TIMEOUT_S: float = 30.0
DEFAULT_MAX_PENDING_REQUESTS: int = 8
_READ_CHUNK_BYTES: int = 64 * 1024
_MAX_WAV_CHANNELS: int = 8
_MIN_WAV_SAMPLE_RATE_HZ: int = 4_000
_MAX_WAV_SAMPLE_RATE_HZ: int = 384_000
_MAX_RESAMPLE_POLY_FACTOR: int = 512
_STREAM_MIN_SAMPLES: int = 640
_STREAM_SILENCE_PEAK: float = 1e-6
_STREAM_PIECE_BATCH: int = 8
_QWEN_PIECE_BATCH: int = 8
MAX_DECODED_DURATION_S: float = 600.0

VALID_BACKENDS: frozenset[str] = frozenset({"stream", "qwen3_asr"})
VALID_CASCADE_MODES: frozenset[str] = frozenset({"auto", "stream", "flagship"})
VALID_RESPONSE_FORMATS: frozenset[str] = frozenset({"json", "text", "verbose_json"})
_BOOL_TRUE_VALUES: frozenset[str] = frozenset({"true", "1", "yes", "on"})
_BOOL_FALSE_VALUES: frozenset[str] = frozenset({"false", "0", "no", "off"})
_VALID_LANG_TAGS: frozenset[str] = frozenset({"kk", "ru", "en", "other", "none"})
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]+$")
_DISPOSITION_PARAM_RE = re.compile(r';\s*([A-Za-z0-9_.*-]+)\s*=\s*(?:"([^"]*)"|([^;\s]+))')
_BOUNDARY_ALLOWED_RE = re.compile(r"^[A-Za-z0-9'()+_,\-./:=? ]{1,70}$")
_BOUNDARY_TOKEN_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+\-.^_`|~]{1,70}$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ServeBridgeError(Exception):
    """Base error raised by ``quraq.serve_bridge``."""


class AudioDecodeError(ServeBridgeError, ValueError):
    """Raised when uploaded audio bytes cannot be decoded safely."""


class MultipartParseError(ServeBridgeError, ValueError):
    """Raised when a ``multipart/form-data`` HTTP request payload is malformed."""


class ResponseTooLargeError(ServeBridgeError, ValueError):
    """Raised when a gateway HTTP response exceeds ``max_response_bytes``."""


# ---------------------------------------------------------------------------
# Validation, Security & Constant-Time Auth Helpers
# ---------------------------------------------------------------------------


def _require_strict_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return result


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _validate_api_key(api_key: str) -> str:
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("api_key must be a non-empty string")
    if any(_has_control_chars(ch) or ch.isspace() for ch in api_key):
        raise ValueError("api_key must not contain control or whitespace characters")
    return api_key


def _validate_model_name(name: str, *, field_name: str = "model_name") -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    if _has_control_chars(name):
        raise ValueError(f"{field_name} must not contain control characters")
    return name.strip()


def constant_time_token_eq(expected: str | bytes, provided: str | bytes) -> bool:
    """Compare two secrets in constant time over fixed-length SHA-256 digests."""
    expected_bytes = expected.encode("utf-8") if isinstance(expected, str) else expected
    provided_bytes = provided.encode("utf-8") if isinstance(provided, str) else provided
    expected_digest = hashlib.sha256(expected_bytes).digest()
    provided_digest = hashlib.sha256(provided_bytes).digest()
    return hmac.compare_digest(expected_digest, provided_digest)


def extract_bearer_token(headers: Mapping[str, Any] | Message) -> str | None:
    """Extract a single ``Authorization: Bearer <token>`` value from HTTP headers.

    Rejects missing headers, duplicate ``Authorization`` headers (header-smuggling
    defense), non-Bearer schemes, empty tokens, and tokens containing whitespace
    or ASCII control characters.
    """
    if isinstance(headers, Message):
        raw_values = headers.get_all("Authorization")
        if not raw_values or len(raw_values) != 1:
            return None
        header_val: Any = raw_values[0]
    else:
        get_all = getattr(headers, "get_all", None)
        if callable(get_all):
            raw_list = get_all("Authorization")
            if not raw_list or len(raw_list) != 1:
                return None
            header_val = raw_list[0]
        else:
            found: list[Any] = [
                val for key, val in headers.items() if key.lower() == "authorization"
            ]
            if len(found) != 1:
                return None
            header_val = found[0]

    if not isinstance(header_val, str):
        return None
    if _has_control_chars(header_val):
        return None

    scheme, sep, rest = header_val.partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None

    token = rest.strip()
    if not token or any(ch.isspace() or _has_control_chars(ch) for ch in token):
        return None
    return token


def validate_http_url(url: str, *, field_name: str = "url") -> str:
    """Strictly validate an ``http://`` or ``https://`` base URL and strip trailing slashes.

    Rejects non-HTTP(S) schemes, control characters/CRLF, whitespace, backslashes,
    embedded userinfo credentials, query parameters, fragments, and invalid hosts/ports.
    """
    if not isinstance(url, str) or not url:
        raise ValueError(f"{field_name} must be a non-empty URL string")
    if any(_has_control_chars(ch) or ch.isspace() for ch in url):
        raise ValueError(f"{field_name} must not contain control characters or whitespace")
    if "\\" in url:
        raise ValueError(f"{field_name} must not contain backslashes")
    if "?" in url or "#" in url:
        raise ValueError(f"{field_name} must not contain query parameters or fragments")

    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"{field_name} must use http:// or https:// scheme")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{field_name} must include a valid host")
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not contain embedded credentials")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{field_name} contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{field_name} port must be in 1..=65535")

    return url.rstrip("/")


def sanitize_filename(raw: str) -> str:
    """Sanitize an untrusted filename into a safe basename suitable for multipart uploads."""
    if not isinstance(raw, str):
        return "audio.wav"
    basename = raw.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = "".join(
        ch for ch in basename if not _has_control_chars(ch) and ch not in ('"', "'", "\x00")
    )
    trimmed = cleaned.strip().lstrip(".")
    if not trimmed:
        return "audio.wav"

    encoded = trimmed.encode("utf-8")
    if len(encoded) > MAX_FILENAME_BYTES:
        trimmed = encoded[:MAX_FILENAME_BYTES].decode("utf-8", errors="ignore").strip()
    return trimmed or "audio.wav"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant is forbidden: {token}")


def _strict_json_loads(raw_bytes: bytes) -> Any:
    return json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)


def _strict_json_dumps_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sanitize_confidence(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return max(0.0, min(1.0, val))


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    return value


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile matching ``quraq.training.stream_trainer``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (q / 100.0) * float(len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, int(math.ceil(pos)))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - float(lo)
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


# ---------------------------------------------------------------------------
# Strict RFC 7578 Multipart/Form-Data Parser & Encoder
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MultipartField:
    """Single parsed field from an RFC 7578 ``multipart/form-data`` request."""

    name: str
    value: bytes
    filename: str | None = None
    content_type: str | None = None


def _is_valid_rfc2046_boundary(boundary: str) -> bool:
    """Validate an RFC 2046 §5.1.1 boundary string (no trailing space, non-whitespace)."""
    if not boundary or not boundary.strip() or boundary.endswith(" "):
        return False
    return bool(_BOUNDARY_ALLOWED_RE.match(boundary))


def _extract_multipart_boundary(content_type: str) -> bytes:
    if not isinstance(content_type, str) or not content_type.strip():
        raise MultipartParseError("missing Content-Type header")
    if _has_control_chars(content_type):
        raise MultipartParseError("Content-Type header contains control characters")

    segments = content_type.split(";")
    media_type = segments[0].strip().lower()
    if media_type != "multipart/form-data":
        raise MultipartParseError("Content-Type must be multipart/form-data")

    boundary_str: str | None = None
    for param in segments[1:]:
        stripped = param.strip()
        if not stripped:
            continue
        key, sep, val = stripped.partition("=")
        if not sep:
            continue
        if key.strip().lower() == "boundary":
            if boundary_str is not None:
                raise MultipartParseError("duplicate multipart boundary parameter")
            raw_val = val.strip()
            if len(raw_val) >= 2 and raw_val[0] == '"' and raw_val[-1] == '"':
                raw_val = raw_val[1:-1]
            boundary_str = raw_val

    if boundary_str is None or not _is_valid_rfc2046_boundary(boundary_str):
        raise MultipartParseError("missing or invalid multipart boundary")
    return boundary_str.encode("ascii")


def _parse_part_headers(header_bytes: bytes) -> tuple[str, str | None, str | None]:
    try:
        header_text = header_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        try:
            header_text = header_bytes.decode("latin-1")
        except Exception as exc:  # pragma: no cover - latin-1 never fails
            raise MultipartParseError("invalid multipart part headers") from exc

    content_disposition: str | None = None
    part_content_type: str | None = None

    for raw_line in header_text.split("\r\n"):
        if not raw_line:
            continue
        name, sep, val = raw_line.partition(":")
        if not sep:
            raise MultipartParseError("malformed multipart part header line")
        lname = name.strip().lower()
        lval = val.strip()
        if lname == "content-disposition":
            content_disposition = lval
        elif lname == "content-type":
            part_content_type = lval or None

    if content_disposition is None:
        raise MultipartParseError("multipart part missing Content-Disposition header")

    disp_type = content_disposition.split(";", 1)[0].strip().lower()
    if disp_type != "form-data":
        raise MultipartParseError("multipart part Content-Disposition must be form-data")

    field_name: str | None = None
    filename: str | None = None
    for match in _DISPOSITION_PARAM_RE.finditer(content_disposition):
        param_key = match.group(1).lower()
        param_val = match.group(2) if match.group(2) is not None else match.group(3)
        if param_key == "name":
            field_name = param_val
        elif param_key == "filename":
            filename = param_val

    if not field_name:
        raise MultipartParseError("multipart part missing field name")
    return field_name, filename, part_content_type


def parse_multipart_form_data(
    content_type: str,
    body: bytes,
    *,
    max_parts: int = MAX_MULTIPART_PARTS,
    max_header_bytes: int = MAX_MULTIPART_HEADER_BYTES,
) -> list[MultipartField]:
    """Parse an RFC 7578 ``multipart/form-data`` payload strictly without corrupting bytes."""
    _require_strict_int(max_parts, "max_parts", min_value=1)
    _require_strict_int(max_header_bytes, "max_header_bytes", min_value=64)

    boundary = _extract_multipart_boundary(content_type)
    delimiter = b"--" + boundary
    close_delimiter = delimiter + b"--"

    if not body:
        raise MultipartParseError("empty multipart body")

    # Locate initial boundary at start of body or immediately after a preamble CRLF.
    if body.startswith(delimiter):
        cursor = len(delimiter)
    else:
        marker = b"\r\n" + delimiter
        pos = body.find(marker)
        if pos == -1:
            raise MultipartParseError("opening multipart boundary not found")
        cursor = pos + len(marker)

    fields: list[MultipartField] = []
    next_marker = b"\r\n" + delimiter
    closed = False

    while True:
        if body[cursor : cursor + 2] == b"--":
            closed = True
            break
        if body[cursor : cursor + 2] != b"\r\n":
            raise MultipartParseError("expected CRLF after multipart boundary")
        cursor += 2

        if len(fields) >= max_parts:
            raise MultipartParseError(f"multipart payload exceeds max_parts={max_parts}")

        next_pos = body.find(next_marker, cursor)
        if next_pos == -1:
            raise MultipartParseError("missing closing multipart boundary")

        part_raw = body[cursor:next_pos]
        header_end = part_raw.find(b"\r\n\r\n")
        if header_end == -1:
            raise MultipartParseError("multipart part missing header terminator")
        if header_end > max_header_bytes:
            raise MultipartParseError("multipart part headers exceed limit")

        header_bytes = part_raw[:header_end]
        payload_bytes = part_raw[header_end + 4 :]

        field_name, filename, part_ct = _parse_part_headers(header_bytes)
        fields.append(
            MultipartField(
                name=field_name,
                value=payload_bytes,
                filename=filename,
                content_type=part_ct,
            )
        )
        cursor = next_pos + len(next_marker)

    if not closed and close_delimiter not in body:
        raise MultipartParseError("unterminated multipart body")
    return fields


def encode_multipart_form_data(
    fields: Mapping[str, str],
    *,
    file_field: str = "file",
    file_bytes: bytes,
    filename: str = "audio.wav",
    file_content_type: str = "audio/wav",
    boundary: str | None = None,
) -> tuple[str, bytes]:
    """Encode text fields and one binary audio file as RFC 7578 ``multipart/form-data``."""
    safe_filename = sanitize_filename(filename)
    if _has_control_chars(file_field) or not file_field or '"' in file_field:
        raise ValueError("file_field must be a valid field name")
    if _has_control_chars(file_content_type) or not file_content_type:
        raise ValueError("file_content_type must be a valid MIME type")

    encoded_fields: list[tuple[str, bytes]] = []
    for key, val in fields.items():
        if not key or _has_control_chars(key) or '"' in key:
            raise ValueError(f"invalid multipart field name: {key!r}")
        encoded_fields.append((key, val.encode("utf-8")))

    def _collides(candidate: bytes) -> bool:
        if candidate in file_bytes:
            return True
        return any(candidate in val_bytes for _, val_bytes in encoded_fields)

    chosen_boundary = boundary
    if chosen_boundary is None:
        for _ in range(32):
            candidate = f"quraq-{secrets.token_hex(16)}"
            if not _collides(candidate.encode("ascii")):
                chosen_boundary = candidate
                break
        if chosen_boundary is None:  # pragma: no cover - astronomically unlikely
            candidate = f"quraq-{secrets.token_hex(24)}"
            if _collides(candidate.encode("ascii")):
                raise ValueError("unable to generate collision-free multipart boundary")
            chosen_boundary = candidate
    else:
        if not _is_valid_rfc2046_boundary(chosen_boundary):
            raise ValueError("boundary contains invalid characters or trailing whitespace")
        if _collides(chosen_boundary.encode("ascii")):
            raise ValueError("explicit multipart boundary collides with payload content")

    b_boundary = chosen_boundary.encode("ascii")
    chunks: list[bytes] = []

    for key, val_bytes in encoded_fields:
        chunks.append(b"--" + b_boundary + b"\r\n")
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(val_bytes)
        chunks.append(b"\r\n")

    chunks.append(b"--" + b_boundary + b"\r\n")
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{safe_filename}"\r\n'
            f"Content-Type: {file_content_type}\r\n\r\n"
        ).encode()
    )
    chunks.append(file_bytes)
    chunks.append(b"\r\n--" + b_boundary + b"--\r\n")

    if _BOUNDARY_TOKEN_RE.match(chosen_boundary):
        content_type = f"multipart/form-data; boundary={chosen_boundary}"
    else:
        content_type = f'multipart/form-data; boundary="{chosen_boundary}"'
    return content_type, b"".join(chunks)


# ---------------------------------------------------------------------------
# Audio Decoding & Stdlib PCM16 WAV Fallback
# ---------------------------------------------------------------------------


def _resample_linear_list(samples: Sequence[float], orig_sr: int, target_sr: int) -> list[float]:
    if orig_sr == target_sr or len(samples) <= 1:
        return [float(x) for x in samples]
    target_len = max(1, round(len(samples) * (target_sr / orig_sr)))
    if target_len == 1:
        return [float(samples[0])]
    last_src = len(samples) - 1
    scale = last_src / float(target_len - 1)
    out: list[float] = []
    for idx in range(target_len):
        pos = idx * scale
        lo = int(math.floor(pos))
        hi = min(last_src, lo + 1)
        frac = pos - lo
        val = float(samples[lo]) * (1.0 - frac) + float(samples[hi]) * frac
        out.append(val)
    return out


def encode_wav_pcm16_stdlib(
    samples: Sequence[float],
    sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
) -> bytes:
    """Encode mono float samples in ``[-1.0, 1.0]`` into a 16-bit PCM WAV byte buffer."""
    sr = _require_strict_int(
        sample_rate_hz,
        "sample_rate_hz",
        min_value=1,
        max_value=_MAX_WAV_SAMPLE_RATE_HZ,
    )
    pcm = array.array("h")
    for raw in samples:
        val = float(raw)
        if not math.isfinite(val):
            val = 0.0
        clamped = max(-1.0, min(1.0, val))
        scaled = round(clamped * 32767.0)
        pcm.append(max(-32768, min(32767, scaled)))
    if sys.byteorder == "big":  # pragma: no cover - little-endian x86_64/arm64 hosts
        pcm.byteswap()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def decode_wav_pcm16_stdlib(
    audio_bytes: bytes,
    *,
    target_sr: int = TARGET_SAMPLE_RATE_HZ,
    max_duration_s: float = MAX_DECODED_DURATION_S,
) -> tuple[Any, int]:
    """Decode a 16-bit signed PCM WAV payload using only the Python standard library.

    Guards against crafted WAV headers claiming huge frame counts or extreme
    resampling ratios (amplification DoS), downmixes multi-channel PCM to mono,
    resamples linearly to ``target_sr``, and returns a 1-D ``numpy.float32`` array
    when ``numpy`` is installed or ``list[float]`` otherwise.
    """
    sr_out = _require_strict_int(
        target_sr,
        "target_sr",
        min_value=1,
        max_value=_MAX_WAV_SAMPLE_RATE_HZ,
    )
    max_dur = _require_positive_finite_float(max_duration_s, "max_duration_s")
    if max_dur > MAX_DECODED_DURATION_S:
        raise ValueError(f"max_duration_s must be <= {MAX_DECODED_DURATION_S}, got {max_dur}")
    if not audio_bytes:
        raise AudioDecodeError("audio payload is empty")

    max_decoded_samples = round(max_dur * sr_out)

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            comptype = wf.getcomptype()
            if comptype != "NONE":
                raise AudioDecodeError("compressed WAV payloads are not supported by stdlib wave")
            if sampwidth != 2:
                raise AudioDecodeError(f"unsupported WAV sample width {sampwidth}; expected 16-bit")
            if not (1 <= nchannels <= _MAX_WAV_CHANNELS):
                raise AudioDecodeError(f"unsupported WAV channel count: {nchannels}")
            if not (_MIN_WAV_SAMPLE_RATE_HZ <= framerate <= _MAX_WAV_SAMPLE_RATE_HZ):
                raise AudioDecodeError(f"unsupported WAV sample rate: {framerate}")

            frame_bytes = nchannels * sampwidth
            # Cap read frames by actual buffer size so a crafted header cannot trigger OOM.
            max_possible_frames = len(audio_bytes) // frame_bytes
            nframes = min(wf.getnframes(), max_possible_frames)
            if round(nframes * (sr_out / framerate)) > max_decoded_samples:
                raise AudioDecodeError("WAV audio exceeds maximum allowed decoded duration")
            raw_frames = wf.readframes(nframes)
    except AudioDecodeError:
        raise
    except (wave.Error, EOFError, OSError, ValueError) as exc:
        raise AudioDecodeError("failed to decode 16-bit PCM WAV payload") from exc

    usable_len = len(raw_frames) - (len(raw_frames) % (nchannels * 2))
    if usable_len <= 0:
        raise AudioDecodeError("WAV payload contains no audio frames")

    actual_frames = usable_len // (nchannels * 2)
    if round(actual_frames * (sr_out / framerate)) > max_decoded_samples:
        raise AudioDecodeError("WAV audio exceeds maximum allowed decoded duration")

    pcm = array.array("h")
    pcm.frombytes(raw_frames[:usable_len])
    if sys.byteorder == "big":  # pragma: no cover
        pcm.byteswap()

    inv_scale = 1.0 / 32768.0
    if nchannels == 1:
        mono: list[float] = [sample * inv_scale for sample in pcm]
    else:
        inv_ch = inv_scale / float(nchannels)
        mono = [sum(pcm[idx : idx + nchannels]) * inv_ch for idx in range(0, len(pcm), nchannels)]

    if framerate != sr_out:
        try:
            importlib.import_module("scipy.signal")
        except ImportError:
            # Only without scipy, which the ``serve`` and ``stream`` extras install.
            mono = _resample_linear_list(mono, framerate, sr_out)
        else:
            mono = [float(x) for x in resample_waveform(mono, framerate, sr_out).tolist()]

    peak = max((abs(x) for x in mono), default=0.0)
    if peak > 1.0:
        mono = [x / peak for x in mono]

    try:
        np_mod = importlib.import_module("numpy")
        return np_mod.asarray(mono, dtype=np_mod.float32), sr_out
    except ImportError:
        return mono, sr_out


def decode_audio_bytes(
    audio_bytes: bytes,
    *,
    target_sr: int = TARGET_SAMPLE_RATE_HZ,
    allow_soundfile: bool = True,
    max_duration_s: float = MAX_DECODED_DURATION_S,
) -> tuple[Any, int]:
    """Decode encoded audio bytes via lazy ``soundfile`` with stdlib PCM16 ``wave`` fallback."""
    sr_out = _require_strict_int(
        target_sr,
        "target_sr",
        min_value=1,
        max_value=_MAX_WAV_SAMPLE_RATE_HZ,
    )
    max_dur = _require_positive_finite_float(max_duration_s, "max_duration_s")
    if max_dur > MAX_DECODED_DURATION_S:
        raise ValueError(f"max_duration_s must be <= {MAX_DECODED_DURATION_S}, got {max_dur}")
    if not audio_bytes:
        raise AudioDecodeError("audio payload is empty")

    max_decoded_samples = round(max_dur * sr_out)

    if allow_soundfile:
        sf_mod: Any = None
        np_mod: Any = None
        with contextlib.suppress(ImportError):
            sf_mod = importlib.import_module("soundfile")
            np_mod = importlib.import_module("numpy")

        if sf_mod is not None and np_mod is not None:
            try:
                with sf_mod.SoundFile(io.BytesIO(audio_bytes), mode="r") as snd:
                    native_sr = int(snd.samplerate)
                    channels = int(snd.channels)
                    if not (_MIN_WAV_SAMPLE_RATE_HZ <= native_sr <= _MAX_WAV_SAMPLE_RATE_HZ):
                        raise AudioDecodeError(f"unsupported audio sample rate: {native_sr}")
                    if not (1 <= channels <= _MAX_WAV_CHANNELS):
                        raise AudioDecodeError(f"unsupported audio channel count: {channels}")
                    max_native_frames = round(max_dur * native_sr)
                    wav = snd.read(
                        frames=max_native_frames + 1,
                        dtype="float32",
                        always_2d=False,
                    )

                wav = np_mod.asarray(wav, dtype=np_mod.float32)
                num_frames = int(wav.shape[0]) if wav.ndim >= 1 else 0
                if num_frames == 0:
                    raise AudioDecodeError("decoded audio has zero samples")
                if (
                    num_frames > max_native_frames
                    or round(num_frames * (sr_out / native_sr)) > max_decoded_samples
                ):
                    raise AudioDecodeError("decoded audio exceeds maximum allowed duration")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1, dtype=np_mod.float32)
                if not bool(np_mod.all(np_mod.isfinite(wav))):
                    wav = np_mod.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

                if native_sr != sr_out:
                    # Without scipy the import fails and the stdlib decoder below takes over.
                    scipy_signal = importlib.import_module("scipy.signal")
                    gcd = math.gcd(native_sr, sr_out)
                    up = sr_out // gcd
                    down = native_sr // gcd
                    if up <= _MAX_RESAMPLE_POLY_FACTOR and down <= _MAX_RESAMPLE_POLY_FACTOR:
                        resampled = scipy_signal.resample_poly(wav, up, down)
                    else:
                        target_len = max(1, round(len(wav) * sr_out / native_sr))
                        resampled = scipy_signal.resample(wav, target_len)
                    wav = np_mod.asarray(resampled, dtype=np_mod.float32)
                    if not bool(np_mod.all(np_mod.isfinite(wav))):
                        wav = np_mod.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

                peak = float(np_mod.max(np_mod.abs(wav)))
                if peak > 1.0:
                    wav = wav / peak
                return np_mod.ascontiguousarray(wav, dtype=np_mod.float32), sr_out
            except AudioDecodeError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to stdlib PCM16 WAV decoder
                logger.debug(
                    "soundfile_decode_fallback error_type=%s",
                    type(exc).__name__,
                )

    return decode_wav_pcm16_stdlib(audio_bytes, target_sr=sr_out, max_duration_s=max_dur)


# ---------------------------------------------------------------------------
# Genuine CTC Mean Token Confidence Decoding
# ---------------------------------------------------------------------------


def _collapse_ctc_with_confidence(
    frame_ids: Sequence[int],
    frame_probs: Sequence[float],
    blank_id: int,
    decode_fn: Callable[[list[int]], str],
) -> tuple[str, float | None, int]:
    token_ids: list[int] = []
    token_confs: list[float] = []
    prev_id = blank_id
    span_probs: list[float] = []
    all_finite = True

    def _flush_span() -> None:
        if span_probs:
            token_confs.append(sum(span_probs) / float(len(span_probs)))
            span_probs.clear()

    for pred_id, prob in zip(frame_ids, frame_probs, strict=True):
        if not math.isfinite(prob):
            all_finite = False
        if pred_id == blank_id:
            _flush_span()
            prev_id = blank_id
            continue
        if pred_id == prev_id:
            span_probs.append(prob)
        else:
            _flush_span()
            token_ids.append(pred_id)
            span_probs.append(prob)
            prev_id = pred_id
    _flush_span()

    if not token_ids:
        return "", None, 0

    text = str(decode_fn(token_ids)).strip()
    if not all_finite or not token_confs:
        return text, None, len(token_ids)

    mean_conf = sum(token_confs) / float(len(token_confs))
    return text, _sanitize_confidence(mean_conf), len(token_ids)


def _extract_lengths_list(lengths: Any, batch_size: int, max_time: int) -> list[int]:
    if lengths is None:
        return [max_time] * batch_size
    if isinstance(lengths, bool):
        raise ValueError("lengths must be an int or sequence of ints, got bool")
    if hasattr(lengths, "detach"):
        raw: Any = lengths.detach().cpu().tolist()
    elif hasattr(lengths, "tolist"):
        raw = lengths.tolist()
    elif isinstance(lengths, int):
        raw = [lengths]
    elif isinstance(lengths, Sequence) and not isinstance(lengths, (str, bytes, bytearray)):
        raw = list(lengths)
    else:
        raise ValueError(
            f"lengths must be an int or sequence of ints, got {type(lengths).__name__}"
        )

    if isinstance(raw, bool):
        raise ValueError("lengths must be an int or sequence of ints, got bool")
    if isinstance(raw, int):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("lengths must be a 1D sequence of ints")
    if len(raw) != batch_size:
        raise ValueError(f"lengths has {len(raw)} entries, expected {batch_size}")
    return [min(max_time, _require_strict_int(item, "lengths[]", min_value=0)) for item in raw]


def _is_non_str_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pure_python_softmax_argmax(row: Sequence[Any]) -> tuple[int, float]:
    if not _is_non_str_sequence(row) or not row:
        raise ValueError("CTC logit frame must be a non-empty 1D sequence of numbers")
    vals: list[float] = []
    for item in row:
        if not _is_real_number(item):
            raise ValueError(f"CTC logit elements must be real numbers, got {type(item).__name__}")
        vals.append(float(item))
    if not all(math.isfinite(x) for x in vals):
        best_idx = 0
        best_val = -math.inf
        for idx, v in enumerate(vals):
            if math.isfinite(v) and v > best_val:
                best_val = v
                best_idx = idx
        return best_idx, math.nan

    max_v = max(vals)
    best_idx = vals.index(max_v)
    exps = [math.exp(v - max_v) for v in vals]
    denom = sum(exps)
    if not math.isfinite(denom) or denom <= 0.0:
        return best_idx, math.nan
    return best_idx, exps[best_idx] / denom


def ctc_greedy_decode_with_confidence(
    logits: Any,
    lengths: Any,
    blank_id: int,
    decode_fn: Callable[[list[int]], str],
) -> list[tuple[str, float | None]]:
    """Greedy CTC decode with genuine mean emitted-token softmax confidence.

    See ``_ctc_greedy_decode_counted`` for the algorithm; this wrapper drops the token counts.
    """
    return [
        (text, conf)
        for text, conf, _count in _ctc_greedy_decode_counted(logits, lengths, blank_id, decode_fn)
    ]


def _ctc_greedy_decode_counted(
    logits: Any,
    lengths: Any,
    blank_id: int,
    decode_fn: Callable[[list[int]], str],
) -> list[tuple[str, float | None, int]]:
    """Greedy CTC decode returning ``(text, confidence, emitted_token_count)`` per row.

    Supports both PyTorch tensors (vectorized FP32 ``torch.softmax``) and pure
    Python / NumPy nested sequences of shape ``(B, T, V)`` or ``(T, V)``.
    Each emitted collapsed token's confidence is the mean frame posterior across
    its contiguous repeat span; utterance confidence is the arithmetic mean across
    all emitted non-blank tokens (or ``None`` when no non-blank tokens are emitted).
    """
    blank = _require_strict_int(blank_id, "blank_id", min_value=0)
    if not callable(decode_fn):
        raise ValueError("decode_fn must be callable")

    # Fast vectorized PyTorch path when logits is a torch.Tensor.
    if hasattr(logits, "detach") and hasattr(logits, "dim") and hasattr(logits, "float"):
        t_mod = importlib.import_module("torch")
        tensor = logits.detach().float()
        if int(tensor.dim()) == 2:
            tensor = tensor.unsqueeze(0)
        if int(tensor.dim()) != 3:
            raise ValueError(f"logits must have 2 or 3 dimensions, got {int(tensor.dim())}")
        batch_size = int(tensor.shape[0])
        max_time = int(tensor.shape[1])
        valid_lens = _extract_lengths_list(lengths, batch_size, max_time)

        probs = t_mod.softmax(tensor, dim=-1)
        max_probs, pred_ids = probs.max(dim=-1)
        # Mark any non-finite frame logits as NaN so confidence is sanitized to None.
        finite_frames = t_mod.isfinite(tensor).all(dim=-1)
        max_probs = t_mod.where(
            finite_frames,
            max_probs,
            t_mod.full_like(max_probs, float("nan")),
        )

        ids_rows = pred_ids.cpu().tolist()
        prob_rows = max_probs.cpu().tolist()
        results: list[tuple[str, float | None, int]] = []
        for row_ids, row_probs, valid_t in zip(ids_rows, prob_rows, valid_lens, strict=True):
            results.append(
                _collapse_ctc_with_confidence(
                    row_ids[:valid_t],
                    row_probs[:valid_t],
                    blank,
                    decode_fn,
                )
            )
        return results

    # Pure Python / NumPy fallback path.
    raw_data = logits.tolist() if hasattr(logits, "tolist") else logits
    if not _is_non_str_sequence(raw_data):
        raise ValueError("logits must be a 2D or 3D sequence of numbers")
    if not raw_data:
        return []
    first = raw_data[0]
    if not _is_non_str_sequence(first):
        raise ValueError("logits must have 2 or 3 dimensions, got 1")

    if first and not _is_non_str_sequence(first[0]):
        batch_data: Sequence[Any] = [raw_data]
    else:
        batch_data = raw_data

    for seq in batch_data:
        if not _is_non_str_sequence(seq):
            raise ValueError("logits must have consistent 2D or 3D shape")
        for frame in seq:
            if not _is_non_str_sequence(frame):
                raise ValueError("logits must have 2 or 3 dimensions")
            if frame and _is_non_str_sequence(frame[0]):
                raise ValueError("logits must have 2 or 3 dimensions, got >=4")

    batch_size = len(batch_data)
    max_time = max((len(seq) for seq in batch_data), default=0)
    valid_lens = _extract_lengths_list(lengths, batch_size, max_time)

    results = []
    for seq, valid_t in zip(batch_data, valid_lens, strict=True):
        frame_ids: list[int] = []
        frame_probs: list[float] = []
        limit = min(valid_t, len(seq))
        for t_idx in range(limit):
            pred_id, prob = _pure_python_softmax_argmax(seq[t_idx])
            frame_ids.append(pred_id)
            frame_probs.append(prob)
        results.append(_collapse_ctc_with_confidence(frame_ids, frame_probs, blank, decode_fn))
    return results


# ---------------------------------------------------------------------------
# Inference Engine Adapters (Stream 0.6B & Qwen3-ASR 1.7B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Normalized transcription output produced by a bridge inference engine."""

    text: str
    language: str | None = None
    confidence: float | None = None
    words: tuple[dict[str, Any], ...] = ()


@runtime_checkable
class ServeInferenceEngine(Protocol):
    """Protocol implemented by pluggable ASR engines hosted by ``QuraqServeBridgeServer``."""

    @property
    def backend_name(self) -> str:
        """Backend identifier (e.g. ``'stream'`` or ``'qwen3_asr'``)."""
        ...

    @property
    def model_name(self) -> str:
        """Model identifier exposed on ``/healthz``."""
        ...

    def transcribe(
        self,
        waveform: Any,
        sample_rate_hz: int,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> InferenceResult:
        """Transcribe a single decoded mono float waveform."""
        ...


def _is_silent_or_non_finite_waveform(
    waveform: Any,
    *,
    peak_threshold: float = _STREAM_SILENCE_PEAK,
) -> bool:
    """Return True if ``waveform`` is empty, contains NaN/Inf, or has peak < ``peak_threshold``."""
    if hasattr(waveform, "size") and hasattr(waveform, "ndim"):
        np_mod: Any = None
        with contextlib.suppress(ImportError):
            np_mod = importlib.import_module("numpy")
        if np_mod is not None:
            arr = np_mod.asarray(waveform, dtype=np_mod.float32)
            if int(arr.size) == 0:
                return True
            if not bool(np_mod.all(np_mod.isfinite(arr))):
                return True
            return float(np_mod.max(np_mod.abs(arr))) < peak_threshold

    tolist_fn = getattr(waveform, "tolist", None)
    raw_items = list(tolist_fn()) if callable(tolist_fn) else list(waveform)
    if not raw_items:
        return True
    peak = 0.0
    for item in raw_items:
        val = float(item)
        if not math.isfinite(val):
            return True
        abs_val = abs(val)
        if abs_val > peak:
            peak = abs_val
    return peak < peak_threshold


def _join_piece_results(
    items: Sequence[tuple[str, float | None, int]],
) -> tuple[str, float | None]:
    """Join per-piece ``(text, confidence, weight)`` into one text and token-weighted confidence."""
    if len(items) == 1:
        return items[0][0], items[0][1]
    text = " ".join(piece_text for piece_text, _conf, _weight in items if piece_text)
    weighted = [(conf, max(1, weight)) for _text, conf, weight in items if conf is not None]
    if not weighted:
        return text, None
    total = sum(weight for _conf, weight in weighted)
    return text, _sanitize_confidence(sum(conf * weight for conf, weight in weighted) / total)


def _disable_cudnn_attention(torch_mod: Any) -> None:
    """Turn off cuDNN attention: it builds a new plan for every new key/value length.

    Measured: 12x faster calls on audio of varying length (Stream), and no slow first calls (1.7B).
    The switch is global: it applies to every model in the process.
    """
    backends_cuda = getattr(getattr(torch_mod, "backends", None), "cuda", None)
    disable = getattr(backends_cuda, "enable_cudnn_sdp", None)
    if callable(disable):
        disable(False)


class StreamInferenceAdapter:
    """Lazy-loading ``Quraq-Stream-0.6B`` CTC adapter with genuine mean token confidence."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        runtime: Any | None = None,
        segmenter: SpeechSegmenter | None = None,
    ) -> None:
        self._model_id = _validate_model_name(model_id, field_name="model_id")
        self._device = _validate_model_name(device, field_name="device")
        self._runtime: Any = runtime
        self._torch: Any = None
        self._segmenter = segmenter

    @property
    def backend_name(self) -> str:
        return "stream"

    @property
    def model_name(self) -> str:
        return self._model_id

    def _get_segmenter(self) -> SpeechSegmenter:
        if self._segmenter is None:
            self._segmenter = SpeechSegmenter.for_stream()
        return self._segmenter

    def load(self) -> None:
        """Lazily load the speech detector and ``QuraqStreamModelRuntime`` onto the device."""
        self._get_segmenter().load()
        if self._runtime is not None:
            return
        torch_mod = importlib.import_module("torch")
        stream_mod = importlib.import_module("quraq.training.stream_trainer")
        _disable_cudnn_attention(torch_mod)
        is_cuda = self._device.startswith("cuda")
        if is_cuda:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and bool(cuda.is_available()):
                cuda.set_device(torch_mod.device(self._device))
        dtype = torch_mod.bfloat16 if is_cuda else torch_mod.float32
        self._runtime = stream_mod.QuraqStreamModelRuntime.from_pretrained(
            self._model_id,
            device=self._device,
            dtype=dtype,
        )
        self._torch = torch_mod

    def transcribe(
        self,
        waveform: Any,
        sample_rate_hz: int,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> InferenceResult:
        del prompt  # CTC stream encoder does not consume text prompts.
        self.load()
        runtime = self._runtime
        sr = _require_strict_int(sample_rate_hz, "sample_rate_hz", min_value=1)
        norm_lang = _normalize_qwen3_asr_language(language)

        target_sr = int(getattr(getattr(runtime, "config", None), "sample_rate_hz", sr))
        prepared = waveform
        if sr != target_sr:
            prepared = resample_waveform(prepared, sr, target_sr)
            sr = target_sr

        if _is_silent_or_non_finite_waveform(prepared):
            return InferenceResult(text="", language=norm_lang, confidence=None, words=())

        split = self._get_segmenter().split(prepared, sr)
        if not split.has_speech:
            return InferenceResult(text="", language=norm_lang, confidence=None, words=())
        n_samples = len(prepared)
        pieces = [prepared if (a, b) == (0, n_samples) else prepared[a:b] for a, b in split.pieces]

        decoded = self._decode_in_eval_mode(pieces, sr)

        text, confidence = _join_piece_results(decoded) if decoded else ("", None)
        return InferenceResult(
            text=text,
            language=norm_lang,
            confidence=confidence,
            words=(),
        )

    def warm_up(self) -> None:
        """Load everything and decode one tone through the model (skipping the speech gate)."""
        self.load()
        sr = int(getattr(getattr(self._runtime, "config", None), "sample_rate_hz", 16_000))
        self._decode_in_eval_mode([_build_warmup_waveform(sr, duration_s=1.0, amplitude=0.2)], sr)

    def _decode_in_eval_mode(
        self, pieces: Sequence[Any], sr: int
    ) -> list[tuple[str, float | None, int]]:
        runtime = self._runtime
        module = getattr(runtime, "module", None)
        was_training = bool(getattr(module, "training", False))
        if module is not None and hasattr(module, "eval"):
            module.eval()

        ctx: Any = contextlib.nullcontext()
        if self._torch is not None and hasattr(self._torch, "inference_mode"):
            ctx = self._torch.inference_mode()
        elif hasattr(runtime, "_torch") and hasattr(runtime._torch, "inference_mode"):
            ctx = runtime._torch.inference_mode()

        try:
            with ctx:
                return self._decode_pieces(runtime, pieces, sr)
        finally:
            if module is not None and hasattr(module, "train"):
                module.train(was_training)

    @staticmethod
    def _decode_pieces(
        runtime: Any, pieces: Sequence[Any], sr: int
    ) -> list[tuple[str, float | None, int]]:
        """Decode pieces with the normal single-pass path, in batches where the runtime allows."""
        extract_fn = getattr(runtime, "_extract_features_pt", None)
        batch = _STREAM_PIECE_BATCH if callable(extract_fn) else 1
        decoded: list[tuple[str, float | None, int]] = []
        for start in range(0, len(pieces), batch):
            group = list(pieces[start : start + batch])
            if callable(extract_fn):
                input_features, attn_mask = extract_fn(group, sample_rate=sr)
            else:
                input_features, attn_mask = group[0], None
            logits, output_lengths = runtime.forward_logits(
                input_features,
                attention_mask=attn_mask,
            )
            decoded.extend(
                _ctc_greedy_decode_counted(
                    logits,
                    output_lengths,
                    int(runtime.config.blank_id),
                    runtime.decode_ids,
                )
            )
        return decoded


class Qwen3ASRInferenceAdapter:
    """Lazy-loading ``Quraq-1.7B`` (``qwen_asr.Qwen3ASRModel``) flagship adapter."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        max_new_tokens: int = 512,
        default_language: str | None = None,
        default_context: str = "",
        model: Any | None = None,
        segmenter: SpeechSegmenter | None = None,
    ) -> None:
        self._model_id = _validate_model_name(model_id, field_name="model_id")
        self._device = _validate_model_name(device, field_name="device")
        self._max_new_tokens = _require_strict_int(max_new_tokens, "max_new_tokens", min_value=1)
        self._default_language = _normalize_qwen3_asr_language(default_language)
        self._default_context = default_context
        self._model: Any = model
        self._segmenter = segmenter
        self._torch: Any = None
        self._supported_languages: frozenset[str] | None = None
        self._languages_registered: bool = False
        if self._model is not None:
            self._sync_supported_languages()

    @property
    def backend_name(self) -> str:
        return "qwen3_asr"

    @property
    def model_name(self) -> str:
        return self._model_id

    def _sync_supported_languages(self, *, ensure_kazakh: bool = False) -> None:
        if self._model is None or self._languages_registered:
            return
        langs = _extract_model_supported_languages(self._model)
        if langs:
            _register_qwen3_asr_supported_languages(langs)
            self._supported_languages = frozenset(lang.lower() for lang in langs)
        elif ensure_kazakh:
            _register_qwen3_asr_supported_languages(["Kazakh"])
        self._languages_registered = True

    def _get_segmenter(self) -> SpeechSegmenter:
        if self._segmenter is None:
            self._segmenter = SpeechSegmenter.for_flagship()
        return self._segmenter

    def load(self) -> None:
        """Lazily load the speech detector and ``Qwen3ASRModel`` onto the configured device."""
        self._get_segmenter().load()
        if self._model is not None:
            self._sync_supported_languages()
            return
        torch_mod = importlib.import_module("torch")
        _disable_cudnn_attention(torch_mod)
        qwen_asr = importlib.import_module("qwen_asr")
        model_cls = qwen_asr.Qwen3ASRModel

        is_cuda = self._device.startswith("cuda")
        if is_cuda:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and bool(cuda.is_available()):
                cuda.set_device(torch_mod.device(self._device))
        dtype = torch_mod.bfloat16 if is_cuda else torch_mod.float32

        common_kwargs: dict[str, Any] = {
            "max_inference_batch_size": _QWEN_PIECE_BATCH,
            "max_new_tokens": self._max_new_tokens,
        }
        if is_cuda:
            common_kwargs["device_map"] = {"": self._device}

        try:
            model = model_cls.from_pretrained(self._model_id, dtype=dtype, **common_kwargs)
        except TypeError:
            model = model_cls.from_pretrained(self._model_id, torch_dtype=dtype, **common_kwargs)

        self._torch = torch_mod
        self._model = model
        self._sync_supported_languages(ensure_kazakh=True)

    def warm_up(self) -> None:
        """Load everything and decode one tone through the model (skipping the speech gate)."""
        self.load()
        ctx: Any = (
            self._torch.inference_mode()
            if self._torch is not None and hasattr(self._torch, "inference_mode")
            else contextlib.nullcontext()
        )
        with ctx:
            self._model.transcribe(
                audio=[(_build_warmup_waveform(16_000, duration_s=1.0, amplitude=0.2), 16_000)],
                context=self._default_context,
                language=None,
            )

    def transcribe(
        self,
        waveform: Any,
        sample_rate_hz: int,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> InferenceResult:
        self.load()
        sr = _require_strict_int(sample_rate_hz, "sample_rate_hz", min_value=1)
        raw_lang = language if language is not None else self._default_language
        eff_lang = _normalize_qwen3_asr_language(raw_lang)
        eff_ctx = prompt if prompt is not None else self._default_context

        if (
            eff_lang is not None
            and self._supported_languages is not None
            and eff_lang.lower() not in self._supported_languages
        ):
            logger.warning(
                "qwen3_asr_unsupported_language_fallback_auto_lid backend=%s",
                self.backend_name,
            )
            eff_lang = None

        if _is_silent_or_non_finite_waveform(waveform):
            return InferenceResult(text="", language=eff_lang, confidence=None, words=())

        split = self._get_segmenter().split(waveform, sr)
        if not split.has_speech:
            return InferenceResult(text="", language=eff_lang, confidence=None, words=())
        n_samples = len(waveform)
        audio = [
            ((waveform if (a, b) == (0, n_samples) else waveform[a:b]), sr) for a, b in split.pieces
        ]

        ctx: Any = (
            self._torch.inference_mode()
            if self._torch is not None and hasattr(self._torch, "inference_mode")
            else contextlib.nullcontext()
        )
        with ctx:
            try:
                results = self._model.transcribe(audio=audio, context=eff_ctx, language=eff_lang)
            except ValueError as exc:
                if eff_lang is not None and "unsupported language" in str(exc).lower():
                    logger.warning(
                        "qwen3_asr_language_rejected_retry_auto_lid backend=%s",
                        self.backend_name,
                    )
                    eff_lang = None
                    results = self._model.transcribe(audio=audio, context=eff_ctx, language=None)
                else:
                    raise

        if not results:
            return InferenceResult(text="", language=eff_lang, confidence=None, words=())

        items: list[tuple[str, float | None, int]] = []
        langs: Counter[str] = Counter()
        for item in results:
            piece_text = str(getattr(item, "text", "") or "").strip()
            weight = len(piece_text.split())
            items.append(
                (piece_text, _sanitize_confidence(getattr(item, "confidence", None)), weight)
            )
            piece_lang = getattr(item, "language", None)
            if piece_lang and str(piece_lang).strip():
                langs[str(piece_lang).strip()] += max(1, weight)
        text, confidence = _join_piece_results(items)
        pred_lang = langs.most_common(1)[0][0] if langs else eff_lang
        return InferenceResult(
            text=text,
            language=pred_lang or None,
            confidence=confidence,
            words=(),
        )


class CallableInferenceAdapter:
    """Lightweight callable engine adapter for tests and custom Python ASR backends."""

    def __init__(
        self,
        fn: Callable[[Any, int, str | None, str | None], InferenceResult],
        *,
        backend_name: BridgeBackendName = "stream",
        model_name: str = "quraq-mock",
    ) -> None:
        if backend_name not in VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend {backend_name!r}; expected one of {sorted(VALID_BACKENDS)}"
            )
        if not callable(fn):
            raise ValueError("fn must be callable")
        self._fn = fn
        self._backend_name = backend_name
        self._model_name = _validate_model_name(model_name, field_name="model_name")

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def transcribe(
        self,
        waveform: Any,
        sample_rate_hz: int,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> InferenceResult:
        return self._fn(waveform, sample_rate_hz, language, prompt)


# ---------------------------------------------------------------------------
# OpenAI-Compatible ThreadingHTTPServer Bridge
# ---------------------------------------------------------------------------


def _build_warmup_waveform(
    sample_rate_hz: int,
    *,
    duration_s: float = 0.5,
    amplitude: float = 0.01,
) -> Any:
    """Build a short non-silent low-amplitude sine waveform for CUDA/STFT/SDPA warmup."""
    n_samples = max(_STREAM_MIN_SAMPLES, round(sample_rate_hz * duration_s))
    samples = [
        amplitude * math.sin(2.0 * math.pi * 440.0 * idx / sample_rate_hz)
        for idx in range(n_samples)
    ]
    try:
        np_mod = importlib.import_module("numpy")
        return np_mod.asarray(samples, dtype=np_mod.float32)
    except ImportError:
        return samples


@dataclass(frozen=True, slots=True)
class BridgeServerConfig:
    """Validated runtime configuration for ``QuraqServeBridgeServer``."""

    host: str = "127.0.0.1"
    port: int = 0
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    api_key: str | None = None
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    target_sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ
    allow_soundfile: bool = True
    default_clean_speech: bool = False
    preload: bool = False
    warmup: bool = False
    max_pending_requests: int = DEFAULT_MAX_PENDING_REQUESTS

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty string")
        if _has_control_chars(self.host):
            raise ValueError("host must not contain control characters")
        _require_strict_int(self.port, "port", min_value=0, max_value=65535)
        _require_strict_int(
            self.max_upload_bytes,
            "max_upload_bytes",
            min_value=1,
            max_value=HARD_MAX_UPLOAD_BYTES,
        )
        if self.api_key is not None:
            _validate_api_key(self.api_key)
        _require_positive_finite_float(self.request_timeout_s, "request_timeout_s")
        _require_strict_int(
            self.target_sample_rate_hz,
            "target_sample_rate_hz",
            min_value=1,
            max_value=_MAX_WAV_SAMPLE_RATE_HZ,
        )
        if not isinstance(self.allow_soundfile, bool):
            raise ValueError("allow_soundfile must be a bool")
        if not isinstance(self.default_clean_speech, bool):
            raise ValueError("default_clean_speech must be a bool")
        if not isinstance(self.preload, bool):
            raise ValueError("preload must be a bool")
        if not isinstance(self.warmup, bool):
            raise ValueError("warmup must be a bool")
        _require_strict_int(self.max_pending_requests, "max_pending_requests", min_value=1)

    def __repr__(self) -> str:
        redacted_key = "'[REDACTED]'" if self.api_key is not None else "None"
        return (
            f"BridgeServerConfig(host={self.host!r}, port={self.port!r}, "
            f"max_upload_bytes={self.max_upload_bytes!r}, api_key={redacted_key}, "
            f"request_timeout_s={self.request_timeout_s!r}, "
            f"target_sample_rate_hz={self.target_sample_rate_hz!r}, "
            f"allow_soundfile={self.allow_soundfile!r}, "
            f"default_clean_speech={self.default_clean_speech!r}, "
            f"preload={self.preload!r}, "
            f"warmup={self.warmup!r}, "
            f"max_pending_requests={self.max_pending_requests!r})"
        )


class _BridgeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        config: BridgeServerConfig,
        engine: ServeInferenceEngine,
        inference_executor: ThreadPoolExecutor,
        ready_event: threading.Event,
        pending_semaphore: threading.BoundedSemaphore,
    ) -> None:
        self.bridge_config = config
        self.bridge_engine = engine
        self.inference_executor = inference_executor
        self.ready_event = ready_event
        self.pending_semaphore = pending_semaphore
        super().__init__(server_address, handler_cls)


class _BridgeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "QuraqServeBridge/1.0"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        bridge_server = cast(_BridgeHTTPServer, self.server)
        with contextlib.suppress(OSError):
            self.connection.settimeout(bridge_server.bridge_config.request_timeout_s)

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress BaseHTTPRequestHandler's default stderr logging of raw paths/request lines
        # to guarantee zero PII/secret leakage in logs.
        del format, args

    def _safe_route_label(self) -> str:
        if self.path == "/healthz":
            return "/healthz"
        if self.path == "/v1/audio/transcriptions":
            return "/v1/audio/transcriptions"
        return "<unmatched>"

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        extra_headers: Mapping[str, str] | None = None,
        close_connection: bool = False,
        duration_ms: float | None = None,
        upload_bytes: int | None = None,
    ) -> None:
        if close_connection:
            self.close_connection = True

        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if close_connection:
                self.send_header("Connection", "close")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            logger.debug("http_client_disconnected route=%s", self._safe_route_label())
            return

        logger.debug(
            "http_request method=%s route=%s status=%d upload_bytes=%s duration_ms=%s",
            self.command,
            self._safe_route_label(),
            status,
            upload_bytes if upload_bytes is not None else "-",
            f"{duration_ms:.2f}" if duration_ms is not None else "-",
        )

    def _send_json(
        self,
        status: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
        close_connection: bool = False,
        duration_ms: float | None = None,
        upload_bytes: int | None = None,
    ) -> None:
        body = _strict_json_dumps_bytes(payload)
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            body,
            extra_headers=extra_headers,
            close_connection=close_connection,
            duration_ms=duration_ms,
            upload_bytes=upload_bytes,
        )

    def _send_error_json(
        self,
        status: int,
        code: str,
        message: str,
        *,
        extra_headers: Mapping[str, str] | None = None,
        close_connection: bool = True,
    ) -> None:
        self._send_json(
            status,
            {"error": {"code": code, "message": message}},
            extra_headers=extra_headers,
            close_connection=close_connection,
        )

    def _check_bearer_auth(self, config: BridgeServerConfig) -> bool:
        if config.api_key is None:
            return True
        provided = extract_bearer_token(self.headers)
        if provided is None or not constant_time_token_eq(config.api_key, provided):
            self._send_error_json(
                HTTPStatus.UNAUTHORIZED,
                "unauthorized",
                "missing or invalid bearer token",
                extra_headers={"WWW-Authenticate": "Bearer"},
                close_connection=True,
            )
            return False
        return True

    def _parse_and_validate_content_length(self, max_upload_bytes: int) -> int | None:
        transfer_encodings = self.headers.get_all("Transfer-Encoding")
        content_lengths = self.headers.get_all("Content-Length")

        if transfer_encodings and content_lengths:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "conflicting Transfer-Encoding and Content-Length headers",
                close_connection=True,
            )
            return None

        if not content_lengths:
            self._send_error_json(
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
                "valid Content-Length header is required",
                close_connection=True,
            )
            return None

        if len(content_lengths) > 1:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "duplicate Content-Length headers are forbidden",
                close_connection=True,
            )
            return None

        raw_cl = content_lengths[0].strip()
        if not raw_cl or not _CONTENT_LENGTH_RE.match(raw_cl):
            self._send_error_json(
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
                "Content-Length must be a non-negative integer",
                close_connection=True,
            )
            return None

        content_length = int(raw_cl)
        if content_length > max_upload_bytes:
            self._send_error_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
                f"request body exceeds maximum allowed size of {max_upload_bytes} bytes",
                close_connection=True,
            )
            return None

        return content_length

    def _read_exact_body(self, content_length: int, timeout_s: float) -> bytes | None:
        if content_length == 0:
            return b""
        buf = bytearray()
        remaining = content_length
        deadline = time.monotonic() + timeout_s
        orig_timeout: float | None = None
        with contextlib.suppress(OSError):
            orig_timeout = self.connection.gettimeout()

        read_fn = getattr(self.rfile, "read1", self.rfile.read)
        timed_out = False
        incomplete = False
        try:
            while remaining > 0:
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0.0:
                    timed_out = True
                    break
                with contextlib.suppress(OSError):
                    self.connection.settimeout(remaining_s)
                try:
                    chunk = read_fn(min(_READ_CHUNK_BYTES, remaining))
                except TimeoutError:
                    timed_out = True
                    break
                if not chunk:
                    incomplete = True
                    break
                buf.extend(chunk)
                remaining -= len(chunk)
        finally:
            with contextlib.suppress(OSError):
                self.connection.settimeout(orig_timeout)

        if timed_out:
            self._send_error_json(
                HTTPStatus.REQUEST_TIMEOUT,
                "request_timeout",
                "request body read timed out",
                close_connection=True,
            )
            return None
        if incomplete:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "incomplete request body",
                close_connection=True,
            )
            return None
        return bytes(buf)

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        bridge_server = cast(_BridgeHTTPServer, self.server)
        if self.path == "/healthz":
            engine = bridge_server.bridge_engine
            if not bridge_server.ready_event.is_set():
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "status": "not_ready",
                        "model": engine.model_name,
                        "backend": engine.backend_name,
                    },
                    close_connection=True,
                )
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": engine.model_name,
                    "backend": engine.backend_name,
                },
            )
            return
        if self.path == "/v1/audio/transcriptions":
            self._send_error_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                "method_not_allowed",
                "method not allowed",
                extra_headers={"Allow": "POST"},
                close_connection=False,
            )
            return
        self._send_error_json(
            HTTPStatus.NOT_FOUND,
            "not_found",
            "endpoint not found",
            close_connection=False,
        )

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        bridge_server = cast(_BridgeHTTPServer, self.server)
        config = bridge_server.bridge_config
        engine = bridge_server.bridge_engine

        if self.path != "/v1/audio/transcriptions":
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "endpoint not found",
                close_connection=True,
            )
            return

        # 1. Authenticate BEFORE reading any request body bytes.
        if not self._check_bearer_auth(config):
            return

        # 2. Enforce strict Content-Length and max_upload_bytes BEFORE reading body.
        content_length = self._parse_and_validate_content_length(config.max_upload_bytes)
        if content_length is None:
            return

        # 3. Validate single Content-Type header BEFORE reading body.
        content_types = self.headers.get_all("Content-Type") or []
        if len(content_types) != 1:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "missing or duplicate Content-Type header",
                close_connection=True,
            )
            return
        content_type = content_types[0]
        try:
            _extract_multipart_boundary(content_type)
        except MultipartParseError:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "invalid multipart/form-data Content-Type header",
                close_connection=True,
            )
            return

        body = self._read_exact_body(content_length, config.request_timeout_s)
        if body is None:
            return

        try:
            parts = parse_multipart_form_data(content_type, body)
        except MultipartParseError:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "invalid multipart/form-data payload",
                close_connection=False,
            )
            return

        audio_bytes: bytes | None = None
        language: str | None = None
        prompt: str | None = None
        response_format: str = "json"
        req_clean_speech: bool | None = None

        for part in parts:
            if part.name == "file":
                audio_bytes = part.value
            elif part.name == "model":
                if len(part.value) > MAX_MODEL_BYTES:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "model field exceeds maximum length",
                        close_connection=False,
                    )
                    return
                try:
                    model_val = part.value.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "model field must be valid UTF-8",
                        close_connection=False,
                    )
                    return
                if _has_control_chars(model_val):
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "model field must not contain control characters",
                        close_connection=False,
                    )
                    return
            elif part.name == "language":
                if len(part.value) > MAX_LANGUAGE_BYTES:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "language field exceeds maximum length",
                        close_connection=False,
                    )
                    return
                try:
                    raw_lang = part.value.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "language field must be valid UTF-8",
                        close_connection=False,
                    )
                    return
                if _has_control_chars(raw_lang):
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "language field must not contain control characters",
                        close_connection=False,
                    )
                    return
                language = raw_lang.strip() or None
            elif part.name == "prompt":
                if len(part.value) > MAX_PROMPT_BYTES:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "prompt field exceeds maximum length",
                        close_connection=False,
                    )
                    return
                try:
                    prompt_val = part.value.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "prompt field must be valid UTF-8",
                        close_connection=False,
                    )
                    return
                if "\x00" in prompt_val:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "prompt field must not contain null bytes",
                        close_connection=False,
                    )
                    return
                prompt = prompt_val or None
            elif part.name == "response_format":
                if len(part.value) > MAX_MODE_FORMAT_BYTES:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "response_format field exceeds maximum length",
                        close_connection=False,
                    )
                    return
                try:
                    raw_fmt = part.value.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "response_format field must be valid UTF-8",
                        close_connection=False,
                    )
                    return
                if _has_control_chars(raw_fmt):
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "response_format field must not contain control characters",
                        close_connection=False,
                    )
                    return
                fmt_val = raw_fmt.strip().lower()
                if fmt_val not in VALID_RESPONSE_FORMATS:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "invalid response_format; expected one of: json, text, verbose_json",
                        close_connection=False,
                    )
                    return
                response_format = fmt_val
            elif part.name == "clean_speech":
                if len(part.value) > MAX_MODE_FORMAT_BYTES:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "clean_speech field exceeds maximum length",
                        close_connection=False,
                    )
                    return
                try:
                    raw_cs = part.value.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "clean_speech field must be valid UTF-8",
                        close_connection=False,
                    )
                    return
                if _has_control_chars(raw_cs):
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "clean_speech field must not contain control characters",
                        close_connection=False,
                    )
                    return
                cs_val = raw_cs.strip().lower()
                if cs_val in _BOOL_TRUE_VALUES:
                    req_clean_speech = True
                elif cs_val in _BOOL_FALSE_VALUES:
                    req_clean_speech = False
                else:
                    self._send_error_json(
                        HTTPStatus.BAD_REQUEST,
                        "bad_request",
                        "invalid clean_speech value; expected boolean (true/false)",
                        close_connection=False,
                    )
                    return

        if audio_bytes is None or len(audio_bytes) == 0:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "bad_request",
                "multipart form must include a non-empty file field",
                close_connection=False,
            )
            return

        t_start = time.perf_counter()
        try:
            waveform, sample_rate = decode_audio_bytes(
                audio_bytes,
                target_sr=config.target_sample_rate_hz,
                allow_soundfile=config.allow_soundfile,
            )
        except AudioDecodeError:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "invalid_audio",
                "failed to decode uploaded audio payload",
                close_connection=False,
            )
            return

        if not bridge_server.pending_semaphore.acquire(blocking=False):
            logger.warning(
                "inference_rejected_busy backend=%s upload_bytes=%d",
                engine.backend_name,
                len(audio_bytes),
            )
            self._send_error_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "server_busy",
                "server busy; maximum pending requests reached",
                close_connection=True,
            )
            return

        release_lock = threading.Lock()
        released = False

        def _release_slot() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            bridge_server.pending_semaphore.release()

        try:
            future = bridge_server.inference_executor.submit(
                engine.transcribe,
                waveform,
                sample_rate,
                language=language,
                prompt=prompt,
            )
        except RuntimeError:
            _release_slot()
            logger.warning(
                "inference_rejected_shutting_down backend=%s upload_bytes=%d",
                engine.backend_name,
                len(audio_bytes),
            )
            self._send_error_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "service_unavailable",
                "transcription server is shutting down",
                close_connection=True,
            )
            return
        except BaseException:
            _release_slot()
            raise

        future.add_done_callback(lambda _fut: _release_slot())

        try:
            result = future.result(timeout=config.request_timeout_s)
        except TimeoutError:
            future.cancel()
            logger.warning(
                "inference_timed_out backend=%s timeout_s=%.2f upload_bytes=%d",
                engine.backend_name,
                config.request_timeout_s,
                len(audio_bytes),
            )
            self._send_error_json(
                HTTPStatus.GATEWAY_TIMEOUT,
                "inference_timeout",
                "transcription backend timed out",
                close_connection=True,
            )
            return
        except Exception as exc:  # noqa: BLE001 - isolate model failures without leaking PII
            _release_slot()
            logger.warning(
                "inference_failed backend=%s error_type=%s upload_bytes=%d",
                engine.backend_name,
                type(exc).__name__,
                len(audio_bytes),
            )
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "inference_error",
                "transcription backend failed",
                close_connection=False,
            )
            return

        _release_slot()

        duration_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        if not math.isfinite(duration_ms) or duration_ms < 0.0:
            duration_ms = 0.0

        text = str(result.text)
        use_clean_speech = (
            req_clean_speech if req_clean_speech is not None else config.default_clean_speech
        )
        if use_clean_speech:
            try:
                text = clean_speech(text)
            except ValueError:
                logger.warning("clean_speech_skipped error_type=ValueError text_len=%d", len(text))
        if response_format == "text":
            self._send_bytes(
                HTTPStatus.OK,
                "text/plain; charset=utf-8",
                text.encode("utf-8"),
                duration_ms=duration_ms,
                upload_bytes=len(audio_bytes),
            )
            return

        confidence = _sanitize_confidence(result.confidence)
        words_out = [_sanitize_json_value(dict(w)) for w in result.words]
        payload: dict[str, Any] = {
            "text": text,
            "language": result.language,
            "confidence": confidence,
            "duration_ms": duration_ms,
            "words": words_out,
        }
        if response_format == "verbose_json":
            payload["task"] = "transcribe"

        self._send_json(
            HTTPStatus.OK,
            payload,
            duration_ms=duration_ms,
            upload_bytes=len(audio_bytes),
        )


class QuraqServeBridgeServer:
    """Thread-safe OpenAI-compatible HTTP ASR backend server for ``quraq-serve``."""

    def __init__(
        self,
        engine: ServeInferenceEngine,
        *,
        config: BridgeServerConfig | None = None,
    ) -> None:
        self._engine = engine
        self._config = config if config is not None else BridgeServerConfig()
        self._lifecycle_lock = threading.Lock()
        self._ready = threading.Event()
        self._inference_executor: ThreadPoolExecutor | None = None
        self._httpd: _BridgeHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_ready(self) -> bool:
        """Return True while the server is ready to serve requests."""
        return self._ready.is_set()

    @property
    def config(self) -> BridgeServerConfig:
        """Validated server configuration."""
        return self._config

    @property
    def engine(self) -> ServeInferenceEngine:
        """Hosted ASR inference engine."""
        return self._engine

    @property
    def is_running(self) -> bool:
        """Return True while the background HTTP server thread is active."""
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    @property
    def host(self) -> str:
        """Bound host address."""
        if self._httpd is not None:
            return str(self._httpd.server_address[0])
        return self._config.host

    @property
    def port(self) -> int:
        """Bound TCP port (resolved ephemeral port once started)."""
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self._config.port

    @property
    def base_url(self) -> str:
        """Base HTTP URL for this running server (without trailing slash)."""
        bound_host = self.host
        if ":" in bound_host and not bound_host.startswith("["):
            return f"http://[{bound_host}]:{self.port}"
        return f"http://{bound_host}:{self.port}"

    def start(self) -> QuraqServeBridgeServer:
        """Bind the TCP socket and start serving requests in a background daemon thread."""
        with self._lifecycle_lock:
            if self._httpd is not None:
                return self
            self._ready.clear()
            inference_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="quraq-bridge-infer",
            )
            pending_semaphore = threading.BoundedSemaphore(self._config.max_pending_requests)
            httpd: _BridgeHTTPServer | None = None
            try:
                if self._config.preload:
                    load_fn = getattr(self._engine, "load", None)
                    if callable(load_fn):
                        inference_executor.submit(load_fn).result()
                    if self._config.warmup:
                        warm_up_fn = getattr(self._engine, "warm_up", None)
                        if callable(warm_up_fn):
                            inference_executor.submit(warm_up_fn).result()
                        else:
                            warmup_wav = _build_warmup_waveform(self._config.target_sample_rate_hz)
                            inference_executor.submit(
                                self._engine.transcribe,
                                warmup_wav,
                                self._config.target_sample_rate_hz,
                                language=None,
                                prompt=None,
                            ).result()
                httpd = _BridgeHTTPServer(
                    (self._config.host, self._config.port),
                    _BridgeRequestHandler,
                    config=self._config,
                    engine=self._engine,
                    inference_executor=inference_executor,
                    ready_event=self._ready,
                    pending_semaphore=pending_semaphore,
                )
                self._ready.set()
                thread = threading.Thread(
                    target=httpd.serve_forever,
                    kwargs={"poll_interval": 0.1},
                    name=f"quraq-serve-bridge-{self._engine.backend_name}",
                    daemon=True,
                )
                thread.start()
            except BaseException:
                self._ready.clear()
                if httpd is not None:
                    with contextlib.suppress(Exception):
                        httpd.server_close()
                inference_executor.shutdown(wait=True, cancel_futures=True)
                raise
            self._inference_executor = inference_executor
            self._httpd = httpd
            self._thread = thread
            logger.info(
                "serve_bridge_started backend=%s host=%s port=%d max_upload_bytes=%d auth=%s",
                self._engine.backend_name,
                httpd.server_address[0],
                httpd.server_address[1],
                self._config.max_upload_bytes,
                self._config.api_key is not None,
            )
            return self

    def stop(self) -> None:
        """Gracefully shut down the HTTP server and join its worker threads (idempotent)."""
        with self._lifecycle_lock:
            self._ready.clear()
            httpd = self._httpd
            thread = self._thread
            inference_executor = self._inference_executor
            self._httpd = None
            self._thread = None
            self._inference_executor = None

        if httpd is not None:
            with contextlib.suppress(Exception):
                httpd.shutdown()
            with contextlib.suppress(Exception):
                httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        if inference_executor is not None:
            with contextlib.suppress(Exception):
                inference_executor.shutdown(wait=True)

    def __enter__(self) -> QuraqServeBridgeServer:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.stop()


def create_bridge_server(
    *,
    backend: BridgeBackendName = "stream",
    model_id: str,
    host: str = "127.0.0.1",
    port: int = 0,
    device: str = "cuda:0",
    api_key: str | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    language: str | None = None,
    prompt: str = "",
    max_new_tokens: int = 512,
    allow_soundfile: bool = True,
    default_clean_speech: bool = False,
    preload: bool = False,
    warmup: bool = False,
    max_pending_requests: int = DEFAULT_MAX_PENDING_REQUESTS,
    engine: ServeInferenceEngine | None = None,
) -> QuraqServeBridgeServer:
    """Construct a configured ``QuraqServeBridgeServer`` for ``stream`` or ``qwen3_asr``."""
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {sorted(VALID_BACKENDS)}"
        )

    config = BridgeServerConfig(
        host=host,
        port=port,
        max_upload_bytes=max_upload_bytes,
        api_key=api_key,
        request_timeout_s=request_timeout_s,
        allow_soundfile=allow_soundfile,
        default_clean_speech=default_clean_speech,
        preload=preload,
        warmup=warmup,
        max_pending_requests=max_pending_requests,
    )

    resolved_engine: ServeInferenceEngine
    if engine is not None:
        resolved_engine = engine
    elif backend == "stream":
        require_speech_detector()
        resolved_engine = StreamInferenceAdapter(model_id=model_id, device=device)
    else:
        require_speech_detector()
        resolved_engine = Qwen3ASRInferenceAdapter(
            model_id=model_id,
            device=device,
            max_new_tokens=max_new_tokens,
            default_language=language,
            default_context=prompt,
        )

    return QuraqServeBridgeServer(resolved_engine, config=config)


# ---------------------------------------------------------------------------
# End-to-End Dual-Engine Cascade Evaluator & Markdown Reporter
# ---------------------------------------------------------------------------


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block all HTTP redirects to prevent SSRF and audio/Bearer exfiltration."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        del newurl
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirects are disabled ({msg})",
            headers,
            fp,
        )


def _is_loopback_host(host: str) -> bool:
    lowered = host.strip().lower()
    if not lowered:
        return False
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _build_http_opener(target_url: str) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlsplit(target_url)
    handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
    if _is_loopback_host(parsed.hostname or ""):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


@dataclass(frozen=True, slots=True)
class CascadeResponse:
    """Parsed response from ``POST <gateway_url>/v1/audio/transcriptions``."""

    text: str
    language: str | None
    confidence: float | None
    engine: str
    escalated: bool
    fallback_used: bool
    duration_ms: float
    client_latency_ms: float


def _read_bounded_http_response(resp: Any, max_response_bytes: int) -> bytes:
    raw_cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
    if isinstance(raw_cl, str):
        cl_stripped = raw_cl.strip()
        if _CONTENT_LENGTH_RE.match(cl_stripped) and int(cl_stripped) > max_response_bytes:
            raise ResponseTooLargeError(
                f"gateway response Content-Length exceeds limit of {max_response_bytes} bytes"
            )

    buf = bytearray()
    while True:
        remaining = max_response_bytes - len(buf)
        chunk = resp.read(min(_READ_CHUNK_BYTES, remaining + 1))
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_response_bytes:
            raise ResponseTooLargeError(
                f"gateway response body exceeds limit of {max_response_bytes} bytes"
            )
    return bytes(buf)


def post_transcription_request(
    gateway_url: str,
    audio_bytes: bytes,
    *,
    filename: str = "audio.wav",
    content_type: str = "audio/wav",
    cascade_mode: CascadeModeName = "auto",
    language: str | None = None,
    prompt: str | None = None,
    response_format: str = "verbose_json",
    clean_speech: bool = False,
    api_key: str | None = None,
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> CascadeResponse:
    """Send a single multipart transcription request to ``quraq-serve`` with strict bounds."""
    base_url = validate_http_url(gateway_url, field_name="gateway_url")
    if cascade_mode not in VALID_CASCADE_MODES:
        raise ValueError(
            f"Invalid cascade_mode {cascade_mode!r}; expected one of {sorted(VALID_CASCADE_MODES)}"
        )
    if response_format not in VALID_RESPONSE_FORMATS:
        raise ValueError(
            f"Invalid response_format {response_format!r}; "
            f"expected one of {sorted(VALID_RESPONSE_FORMATS)}"
        )
    if not isinstance(clean_speech, bool):
        raise ValueError(f"clean_speech must be a bool, got {type(clean_speech).__name__}")
    if not audio_bytes:
        raise ValueError("audio_bytes must not be empty")
    timeout = _require_positive_finite_float(timeout_s, "timeout_s")
    max_resp = _require_strict_int(
        max_response_bytes,
        "max_response_bytes",
        min_value=1,
        max_value=MAX_RESPONSE_BYTES,
    )
    if api_key is not None:
        _validate_api_key(api_key)

    fields: dict[str, str] = {
        "cascade_mode": cascade_mode,
        "response_format": response_format,
    }
    if clean_speech:
        fields["clean_speech"] = "true"
    if language is not None and language.strip():
        lang_clean = language.strip()
        if _has_control_chars(lang_clean) or len(lang_clean.encode("utf-8")) > MAX_LANGUAGE_BYTES:
            raise ValueError("language hint is invalid or exceeds maximum length")
        fields["language"] = lang_clean
    if prompt is not None and prompt:
        if "\x00" in prompt or len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise ValueError("prompt hint is invalid or exceeds maximum length")
        fields["prompt"] = prompt

    mp_content_type, mp_body = encode_multipart_form_data(
        fields,
        file_field="file",
        file_bytes=audio_bytes,
        filename=filename,
        file_content_type=content_type,
    )

    endpoint = f"{base_url}/v1/audio/transcriptions"
    accept_header = "text/plain" if response_format == "text" else "application/json"
    headers: dict[str, str] = {
        "Content-Type": mp_content_type,
        "Content-Length": str(len(mp_body)),
        "Accept": accept_header,
    }
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(  # noqa: S310 - scheme validated via validate_http_url
        endpoint,
        data=mp_body,
        headers=headers,
        method="POST",
    )
    opener = _build_http_opener(endpoint)

    t0 = time.perf_counter()
    with opener.open(request, timeout=timeout) as resp:  # noqa: S310 - scheme validated above
        raw_body = _read_bounded_http_response(resp, max_resp)
    client_latency_ms = (time.perf_counter() - t0) * 1000.0

    if response_format == "text":
        try:
            text_body = raw_body.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ServeBridgeError("gateway returned invalid UTF-8 text response") from exc
        return CascadeResponse(
            text=text_body,
            language=None,
            confidence=None,
            engine="unknown",
            escalated=False,
            fallback_used=False,
            duration_ms=client_latency_ms,
            client_latency_ms=client_latency_ms,
        )

    try:
        payload = _strict_json_loads(raw_body)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ServeBridgeError("gateway returned invalid JSON response") from exc

    if not isinstance(payload, dict):
        raise ServeBridgeError("gateway JSON response must be an object")

    text_raw = payload.get("text")
    if not isinstance(text_raw, str):
        raise ServeBridgeError("gateway JSON response missing string 'text' field")

    lang_raw = payload.get("language")
    lang_out = lang_raw.strip() if isinstance(lang_raw, str) and lang_raw.strip() else None

    engine_raw = payload.get("engine")
    engine_out = (
        engine_raw.strip() if isinstance(engine_raw, str) and engine_raw.strip() else "unknown"
    )

    escalated_raw = payload.get("escalated", False)
    if not isinstance(escalated_raw, bool):
        raise ServeBridgeError("gateway JSON response 'escalated' must be a boolean")

    fallback_raw = payload.get("fallback_used", False)
    if not isinstance(fallback_raw, bool):
        raise ServeBridgeError("gateway JSON response 'fallback_used' must be a boolean")

    dur_raw = payload.get("duration_ms")
    if (
        isinstance(dur_raw, (int, float))
        and not isinstance(dur_raw, bool)
        and math.isfinite(float(dur_raw))
        and float(dur_raw) >= 0.0
    ):
        duration_ms = float(dur_raw)
    else:
        duration_ms = client_latency_ms

    return CascadeResponse(
        text=text_raw,
        language=lang_out,
        confidence=_sanitize_confidence(payload.get("confidence")),
        engine=engine_out,
        escalated=escalated_raw,
        fallback_used=fallback_raw,
        duration_ms=duration_ms,
        client_latency_ms=client_latency_ms,
    )


def _guess_audio_content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    mapping = {
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".opus": "audio/opus",
        ".m4a": "audio/mp4",
    }
    return mapping.get(suffix, "application/octet-stream")


def _load_manifest_entry_audio_bytes(
    entry: AudioManifestEntry,
    *,
    allowed_root: Path,
    max_upload_bytes: int,
) -> tuple[bytes, str, str]:
    safe_path = validate_safe_audio_path(entry.audio_path, allowed_root=allowed_root)
    st = safe_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Audio path must be a regular file: {safe_path}")
    if st.st_size == 0:
        raise ValueError(f"Audio file is empty: {safe_path}")
    if st.st_size > max_upload_bytes:
        raise ValueError(
            f"Audio file size ({st.st_size} bytes) exceeds max_upload_bytes={max_upload_bytes}"
        )

    raw_bytes = safe_path.read_bytes()
    content_type = _guess_audio_content_type(safe_path)
    filename = sanitize_filename(safe_path.name)

    if entry.audio_offset_s == 0.0:
        # Avoid re-encoding full-file utterances when audio_offset_s == 0.0, but still
        # slice leading sub-clips when the underlying audio is measurably longer than
        # entry.duration_s (within the 50 ms manifest timestamp tolerance).
        try:
            waveform, sr = decode_audio_bytes(raw_bytes, target_sr=entry.sample_rate_hz)
        except AudioDecodeError:
            return raw_bytes, filename, content_type
        samples = waveform.tolist() if hasattr(waveform, "tolist") else list(waveform)
        actual_duration_s = len(samples) / float(sr)
        if actual_duration_s <= entry.duration_s + 0.05:
            return raw_bytes, filename, content_type
        end_idx = min(len(samples), max(1, round(entry.duration_s * sr)))
        sliced_wav = encode_wav_pcm16_stdlib(samples[:end_idx], sample_rate_hz=sr)
        if len(sliced_wav) > max_upload_bytes:
            raise ValueError(
                f"Sliced WAV size ({len(sliced_wav)} bytes) exceeds "
                f"max_upload_bytes={max_upload_bytes}"
            )
        return sliced_wav, f"{safe_path.stem}.wav", "audio/wav"

    # Slice non-zero offset audio segments and re-encode as PCM16 WAV.
    waveform, sr = decode_audio_bytes(raw_bytes, target_sr=entry.sample_rate_hz)
    samples = waveform.tolist() if hasattr(waveform, "tolist") else list(waveform)
    start_idx = round(entry.audio_offset_s * sr)
    end_idx = min(len(samples), start_idx + max(1, round(entry.duration_s * sr)))
    if start_idx < 0 or start_idx >= len(samples) or end_idx <= start_idx:
        raise ValueError(f"audio_offset_s={entry.audio_offset_s} out of bounds for {safe_path}")
    sliced_wav = encode_wav_pcm16_stdlib(samples[start_idx:end_idx], sample_rate_hz=sr)
    if len(sliced_wav) > max_upload_bytes:
        raise ValueError(
            f"Sliced WAV size ({len(sliced_wav)} bytes) exceeds max_upload_bytes={max_upload_bytes}"
        )
    return sliced_wav, f"{safe_path.stem}.wav", "audio/wav"


def _entry_to_eval_sample(entry: AudioManifestEntry, hyp_text: str) -> EvalSample:
    eval_words: list[EvalWord] = []
    for span in entry.words:
        raw_lang = span.lang.strip().lower() if isinstance(span.lang, str) else "none"
        lang_tag: LangTag = cast(LangTag, raw_lang if raw_lang in _VALID_LANG_TAGS else "none")
        cs_active = False if lang_tag in ("none", "other") else bool(span.cs_active)
        eval_words.append(
            EvalWord(
                text=span.text,
                lang=lang_tag,
                cs_active=cs_active,
                morph_type=span.morph_type,
            )
        )
    first_speaker = entry.speakers[0].strip() if entry.speakers else ""
    return EvalSample(
        sample_id=entry.id,
        ref_text=entry.text,
        hyp_text=hyp_text,
        words=eval_words,
        speaker_id=first_speaker or None,
    )


def evaluate_cascade_e2e(
    manifest_path: Path | str,
    *,
    gateway_url: str,
    cascade_mode: CascadeModeName = "auto",
    api_key: str | None = None,
    audio_root: Path | str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    clean_speech: bool = False,
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_samples: int | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Evaluate a live ``quraq-serve`` HTTP gateway across an ``AudioManifestEntry`` JSONL.

    Sends each utterance to ``POST <gateway_url>/v1/audio/transcriptions`` with
    ``cascade_mode`` and ``response_format="verbose_json"``, computes full Quraq
    dual-mode metrics (Strict WER, Script-Agnostic WER, CER, MS-WER, SP-WER, IW-WER,
    Script Accuracy, P&C F1), and aggregates cascade telemetry (escalation rate,
    fallbacks, mean/p95 latency, RTFx, engine distribution, and errors).
    """
    validated_url = validate_http_url(gateway_url, field_name="gateway_url")
    if cascade_mode not in VALID_CASCADE_MODES:
        raise ValueError(
            f"Invalid cascade_mode {cascade_mode!r}; expected one of {sorted(VALID_CASCADE_MODES)}"
        )
    if not isinstance(clean_speech, bool):
        raise ValueError(f"clean_speech must be a bool, got {type(clean_speech).__name__}")
    if api_key is not None:
        _validate_api_key(api_key)
    timeout = _require_positive_finite_float(timeout_s, "timeout_s")
    max_resp = _require_strict_int(
        max_response_bytes,
        "max_response_bytes",
        min_value=1,
        max_value=MAX_RESPONSE_BYTES,
    )
    max_upload = _require_strict_int(
        max_upload_bytes,
        "max_upload_bytes",
        min_value=1,
        max_value=HARD_MAX_UPLOAD_BYTES,
    )
    if max_samples is not None:
        _require_strict_int(max_samples, "max_samples", min_value=1)
    if not isinstance(fail_fast, bool):
        raise ValueError(f"fail_fast must be a bool, got {type(fail_fast).__name__}")

    manifest_file = Path(manifest_path)
    st = manifest_file.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Manifest path must be a regular file: {manifest_file}")

    resolved_root = (
        Path(audio_root).resolve() if audio_root is not None else manifest_file.parent.resolve()
    )
    entry_iter = read_manifest_jsonl(manifest_file, allowed_root=resolved_root)
    entries = (
        list(itertools.islice(entry_iter, max_samples))
        if max_samples is not None
        else list(entry_iter)
    )
    if not entries:
        raise ValueError(f"Manifest {manifest_file} contains no entries to evaluate")

    eval_samples: list[EvalSample] = []
    engine_counts: Counter[str] = Counter()
    latencies_ms: list[float] = []
    client_latencies_ms: list[float] = []
    escalated_count = 0
    fallback_count = 0
    error_count = 0
    total_audio_s = 0.0

    t_wall_start = time.perf_counter()
    for idx, entry in enumerate(entries):
        total_audio_s += float(entry.duration_s)
        req_lang = language if language is not None else entry.language

        try:
            audio_bytes, filename, content_type = _load_manifest_entry_audio_bytes(
                entry,
                allowed_root=resolved_root,
                max_upload_bytes=max_upload,
            )
            resp = post_transcription_request(
                validated_url,
                audio_bytes,
                filename=filename,
                content_type=content_type,
                cascade_mode=cascade_mode,
                language=req_lang,
                prompt=prompt,
                response_format="verbose_json",
                clean_speech=clean_speech,
                api_key=api_key,
                timeout_s=timeout,
                max_response_bytes=max_resp,
            )
        except Exception as exc:  # noqa: BLE001 - capture per-utterance I/O and transport failures
            if fail_fast:
                raise
            error_count += 1
            logger.warning(
                "cascade_eval_request_failed index=%d mode=%s error_type=%s",
                idx,
                cascade_mode,
                type(exc).__name__,
            )
            eval_samples.append(_entry_to_eval_sample(entry, ""))
            continue

        if resp.escalated:
            escalated_count += 1
        if resp.fallback_used:
            fallback_count += 1
        engine_counts[resp.engine] += 1
        latencies_ms.append(resp.duration_ms)
        client_latencies_ms.append(resp.client_latency_ms)
        eval_samples.append(_entry_to_eval_sample(entry, resp.text))

    wall_time_s = max(0.0, time.perf_counter() - t_wall_start)
    eval_report = evaluate_samples(eval_samples)
    report: dict[str, Any] = report_to_dict(eval_report)

    total_samples = len(entries)
    escalation_rate = (escalated_count / float(total_samples)) if total_samples > 0 else 0.0
    mean_latency_ms = (sum(latencies_ms) / float(len(latencies_ms))) if latencies_ms else 0.0
    p95_latency_ms = _percentile(latencies_ms, 95.0)
    client_mean_latency_ms = (
        (sum(client_latencies_ms) / float(len(client_latencies_ms))) if client_latencies_ms else 0.0
    )
    client_p95_latency_ms = _percentile(client_latencies_ms, 95.0)
    rtfx = (total_audio_s / wall_time_s) if wall_time_s > 0.0 else 0.0

    report.update(
        {
            "gateway_url": validated_url,
            "cascade_mode": cascade_mode,
            "manifest_path": str(manifest_file),
            "total_samples": total_samples,
            "escalated_count": escalated_count,
            "escalation_rate": escalation_rate,
            "fallback_count": fallback_count,
            "mean_latency_ms": mean_latency_ms,
            "p95_latency_ms": p95_latency_ms,
            "client_mean_latency_ms": client_mean_latency_ms,
            "client_p95_latency_ms": client_p95_latency_ms,
            "total_audio_s": total_audio_s,
            "wall_time_s": wall_time_s,
            "rtfx": rtfx,
            "engine_counts": dict(sorted(engine_counts.items())),
            "error_count": error_count,
        }
    )
    return report


def _escape_md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _fmt_pct(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    fval = float(value)
    if not math.isfinite(fval):
        return "N/A"
    return f"{fval * 100.0:.2f}%"


def _fmt_float(value: object, suffix: str = "") -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    fval = float(value)
    if not math.isfinite(fval):
        return "N/A"
    return f"{fval:.2f}{suffix}"


def _extract_nested_metric(
    report: Mapping[str, Any],
    section: str,
    key: str,
    fallback_key: str | None = None,
) -> object:
    sub = report.get(section)
    if isinstance(sub, Mapping) and key in sub:
        return sub[key]
    if fallback_key is not None and fallback_key in report:
        return report[fallback_key]
    return report.get(key)


def format_cascade_comparison_markdown(reports: Mapping[str, Mapping[str, Any]]) -> str:
    """Render a side-by-side Markdown comparison table for cascade benchmark modes.

    Compares modes such as ``stream``, ``cascade (auto)``, and ``flagship`` across
    Strict WER, Script-Agnostic WER, CER, P&C F1, Escalation %, Mean Latency (ms),
    P95 Latency (ms), and RTFx.
    """
    lines = [
        (
            "| Mode | WER (Strict) | WER (SA) | CER | P&C F1 | "
            "Escalation % | Mean Latency (ms) | P95 Latency (ms) | RTFx |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode_label, report in reports.items():
        safe_label = _escape_md_cell(str(mode_label))
        strict_wer = _extract_nested_metric(report, "strict", "wer", "wer")
        sa_wer = _extract_nested_metric(report, "script_agnostic", "wer", "sa_wer")
        strict_cer = _extract_nested_metric(report, "strict", "cer", "cer")
        pc_f1 = _extract_nested_metric(report, "pc_f1", "combined_f1", "pc_f1")
        esc_rate = report.get("escalation_rate")
        mean_ms = report.get("mean_latency_ms")
        p95_ms = report.get("p95_latency_ms")
        rtfx = report.get("rtfx")
        lines.append(
            f"| **{safe_label}** "
            f"| {_fmt_pct(strict_wer)} "
            f"| {_fmt_pct(sa_wer)} "
            f"| {_fmt_pct(strict_cer)} "
            f"| {_fmt_pct(pc_f1)} "
            f"| {_fmt_pct(esc_rate)} "
            f"| {_fmt_float(mean_ms)} "
            f"| {_fmt_float(p95_ms)} "
            f"| {_fmt_float(rtfx, 'x')} |"
        )
    return "\n".join(lines)


def _cli_main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI entrypoint
    parser = argparse.ArgumentParser(
        prog="python -m quraq.serve_bridge",
        description="Run an OpenAI-compatible HTTP ASR backend shim for quraq-serve.",
    )
    parser.add_argument("--backend", choices=sorted(VALID_BACKENDS), default="stream")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-upload-bytes", type=int, default=DEFAULT_MAX_UPLOAD_BYTES)
    parser.add_argument("--max-pending-requests", type=int, default=DEFAULT_MAX_PENDING_REQUESTS)
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=120.0,
        help="Per-request body-read and inference timeout in seconds (default: 120.0).",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument(
        "--clean-speech",
        action="store_true",
        help="Enable Clean Speech disfluency/stutter cleaning by default.",
    )
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Defer model loading until the first transcription request instead of preloading.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip synthetic warmup inference pass during preload before accepting traffic.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    stop_event = threading.Event()
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)

    preload_enabled = not bool(args.no_preload)
    server = create_bridge_server(
        backend=cast(BridgeBackendName, args.backend),
        model_id=args.model_id,
        host=args.host,
        port=args.port,
        device=args.device,
        api_key=args.api_key,
        max_upload_bytes=args.max_upload_bytes,
        request_timeout_s=args.request_timeout_s,
        max_pending_requests=args.max_pending_requests,
        language=args.language,
        default_clean_speech=bool(args.clean_speech),
        preload=preload_enabled,
        warmup=preload_enabled and not bool(args.no_warmup),
    )
    with server:
        try:
            while server.is_running and not stop_event.is_set():
                stop_event.wait(timeout=0.5)
        except KeyboardInterrupt:
            pass
    return 0


__all__ = [
    "DEFAULT_MAX_PENDING_REQUESTS",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "DEFAULT_REQUEST_TIMEOUT_S",
    "HARD_MAX_UPLOAD_BYTES",
    "MAX_DECODED_DURATION_S",
    "MAX_FILENAME_BYTES",
    "MAX_LANGUAGE_BYTES",
    "MAX_MODE_FORMAT_BYTES",
    "MAX_MODEL_BYTES",
    "MAX_MULTIPART_HEADER_BYTES",
    "MAX_MULTIPART_PARTS",
    "MAX_PROMPT_BYTES",
    "MAX_RESPONSE_BYTES",
    "TARGET_SAMPLE_RATE_HZ",
    "VALID_BACKENDS",
    "VALID_CASCADE_MODES",
    "VALID_RESPONSE_FORMATS",
    "AudioDecodeError",
    "BridgeBackendName",
    "BridgeServerConfig",
    "CallableInferenceAdapter",
    "CascadeModeName",
    "CascadeResponse",
    "InferenceResult",
    "MultipartField",
    "MultipartParseError",
    "QuraqServeBridgeServer",
    "Qwen3ASRInferenceAdapter",
    "ResponseTooLargeError",
    "ServeBridgeError",
    "ServeInferenceEngine",
    "StreamInferenceAdapter",
    "constant_time_token_eq",
    "create_bridge_server",
    "ctc_greedy_decode_with_confidence",
    "decode_audio_bytes",
    "decode_wav_pcm16_stdlib",
    "encode_multipart_form_data",
    "encode_wav_pcm16_stdlib",
    "evaluate_cascade_e2e",
    "extract_bearer_token",
    "format_cascade_comparison_markdown",
    "parse_multipart_form_data",
    "post_transcription_request",
    "sanitize_filename",
    "validate_http_url",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli_main())
