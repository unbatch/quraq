"""Real phone-call evaluation, stereo splitting, energy VAD, and side-by-side comparison.

Provides zero-dependency pure-Python WAV loading/resampling/splitting (with lazy
optional ``numpy``, ``soundfile``, ``scipy.signal``, and ``librosa`` acceleration),
adaptive noise-floor-aware energy VAD segmentation, ``O(N)`` repetition-loop
detection for autoregressive ASR hallucinations, and side-by-side multi-model
call comparison reports (atomic RFC 8259 JSON + Markdown).

All heavy audio/ML packages are imported lazily inside runtime functions so
importing this module requires only the Python standard library and core Quraq
modules.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import importlib
import json
import math
import os
import re
import stat
import struct
import sys
import tempfile
import time
import unicodedata
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quraq.data.manifest import validate_safe_audio_path
from quraq.eval.alignment import DEFAULT_MAX_DP_CELLS, DEFAULT_MAX_TOKENS
from quraq.eval.gpu_eval import AudioSegmentSpec
from quraq.eval.metrics import (
    PC_PUNCT_MARKS,
    EvalSample,
    compute_pc_f1,
    compute_script_accuracy,
    evaluate_samples,
)
from quraq.eval.runner import report_to_dict
from quraq.orthography.normalizer import normalize_for_eval, split_morpheme_tokens
from quraq.orthography.pronunciation_map import MAP_VERSION

ALLOWED_CALL_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus")
VALID_CHANNELS: frozenset[str] = frozenset({"mono", "left_ch0", "right_ch1"})

ABSOLUTE_NOISE_FLOOR_DBFS: float = -55.0
NOISE_SNR_MARGIN_DB: float = 10.0
NOISE_CANDIDATE_MARGIN_DB: float = 6.0
NOISE_FLOOR_PERCENTILE: float = 0.15
SPEECH_REF_PERCENTILE: float = 0.75
MAX_ALLOWED_SEGMENT_S: float = 28.0
FORCED_SPLIT_MIN_FRAC: float = 0.65
SINGLE_TOKEN_MIN_REPEATS: int = 6
MAX_LOOP_NGRAM: int = 64

_EPS_RMS: float = 1e-12
_MAX_RESAMPLE_POLY_FACTOR: int = 512
_MAX_EXACT_LINEAR_DP_CELLS: int = 100_000_000
_CHUNK_FALLBACK_SIZE: int = 2_000
_FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400
_TOKEN_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*", flags=re.UNICODE)
_SAFE_ID_RE = re.compile(r"[^\w.-]+", flags=re.UNICODE)
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _validate_non_negative_float(value: float, name: str) -> float:
    num = _validate_finite_float(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {value!r}")
    return num


def _validate_positive_float(value: float, name: str) -> float:
    num = _validate_finite_float(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value!r}")
    return num


def _finite_or_zero(value: float) -> float:
    return float(value) if math.isfinite(value) else 0.0


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a POSIX symlink, Windows junction, or reparse point."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction) and bool(isjunction(path)):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _escape_md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _escape_md_inline(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("`", "'")


def _fmt_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt_metric(value: float | None, suffix: str = "") -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    return f"{value:.2f}{suffix}"


def _fmt_mmss(seconds: float) -> str:
    total_s = max(0, round(_finite_or_zero(seconds)))
    mins, secs = divmod(total_s, 60)
    return f"{mins:02d}:{secs:02d}"


def _sanitize_call_id(raw: str) -> str:
    """Build a filesystem-safe, Unicode-preserving, collision-resistant call identifier."""
    normalized = unicodedata.normalize("NFC", raw.strip())
    cleaned = _SAFE_ID_RE.sub("_", normalized)
    cleaned = _MULTI_DOT_RE.sub("_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "call"
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"call_{cleaned}"

    if cleaned != normalized or len(cleaned) > 120:
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
        return f"{cleaned[:111]}_{digest}"
    return cleaned


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``target_path``, refusing symlink/junction targets."""
    if _is_symlink_or_junction(target_path):
        raise ValueError(f"Refusing to overwrite symlink/junction target: {target_path}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(content)
            tmp_fh.flush()
        if _is_symlink_or_junction(target_path):
            raise ValueError(f"Refusing to overwrite symlink/junction target: {target_path}")
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def _try_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


@dataclass(frozen=True, slots=True)
class CallSegment:
    """Single VAD-segmented mono utterance extracted from a phone-call recording."""

    call_id: str
    segment_index: int
    channel: str
    start_s: float
    end_s: float
    duration_s: float
    audio_path: str
    sample_rate_hz: int
    samples: Any = None


@dataclass(frozen=True, slots=True)
class VADConfig:
    """Validated parameters for adaptive energy-based phone-call VAD segmentation."""

    target_sr: int = 16000
    frame_ms: float = 30.0
    energy_threshold_db: float = -38.0
    min_speech_s: float = 0.4
    min_silence_s: float = 0.45
    max_segment_s: float = 25.0
    pad_ms: float = 150.0

    def __post_init__(self) -> None:
        _validate_positive_int(self.target_sr, "target_sr")
        frame_ms = _validate_positive_float(self.frame_ms, "frame_ms")
        if frame_ms > 500.0:
            raise ValueError(f"frame_ms must be <= 500.0, got {self.frame_ms!r}")

        thr_db = _validate_finite_float(self.energy_threshold_db, "energy_threshold_db")
        if thr_db < -120.0 or thr_db > 0.0:
            raise ValueError(
                f"energy_threshold_db must be in [-120.0, 0.0], got {self.energy_threshold_db!r}"
            )

        min_speech = _validate_positive_float(self.min_speech_s, "min_speech_s")
        _validate_non_negative_float(self.min_silence_s, "min_silence_s")
        max_seg = _validate_positive_float(self.max_segment_s, "max_segment_s")
        if max_seg > MAX_ALLOWED_SEGMENT_S:
            raise ValueError(
                f"max_segment_s must be <= {MAX_ALLOWED_SEGMENT_S}, got {self.max_segment_s!r}"
            )
        if min_speech >= max_seg:
            raise ValueError(f"min_speech_s ({min_speech}) must be < max_segment_s ({max_seg})")
        if (frame_ms / 1000.0) >= max_seg:
            raise ValueError(
                f"frame_ms ({frame_ms} ms) must be strictly less than max_segment_s ({max_seg} s)"
            )

        pad_ms = _validate_non_negative_float(self.pad_ms, "pad_ms")
        if pad_ms > 5000.0:
            raise ValueError(f"pad_ms must be <= 5000.0, got {self.pad_ms!r}")


@dataclass(frozen=True, slots=True)
class CallModelSpec:
    """Named ASR backend specification for side-by-side phone-call comparison."""

    name: str
    backend: Any

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("CallModelSpec.name must be a non-empty string")
        cleaned_name = self.name.strip()
        object.__setattr__(self, "name", cleaned_name)
        transcribe = getattr(self.backend, "transcribe_batch", None)
        if not callable(transcribe):
            raise ValueError(
                f"CallModelSpec.backend for {cleaned_name!r} must implement transcribe_batch()"
            )


def _normalize_extensions(allowed_extensions: Sequence[str]) -> frozenset[str]:
    if not allowed_extensions:
        raise ValueError("allowed_extensions must not be empty")
    normalized: set[str] = set()
    for ext in allowed_extensions:
        if not isinstance(ext, str) or not ext.strip():
            raise ValueError(f"Invalid audio extension: {ext!r}")
        cleaned = ext.strip().lower()
        if not cleaned.startswith(".") or len(cleaned) < 2:
            raise ValueError(f"Audio extension must start with '.', got {ext!r}")
        normalized.add(cleaned)
    return frozenset(normalized)


def discover_call_files(
    input_path: Path,
    *,
    allowed_extensions: Sequence[str] = ALLOWED_CALL_EXTENSIONS,
) -> list[Path]:
    """Discover call audio files safely from a single file or directory.

    Rejects traversal components, UNC/drive-relative paths, NTFS Alternate Data
    Streams, control characters, symlinks/junctions, and any resolved path
    escaping its root directory. Returns deterministically sorted resolved
    ``Path`` objects.
    """
    ext_set = _normalize_extensions(allowed_extensions)
    raw_path = validate_safe_audio_path(str(input_path))

    if _is_symlink_or_junction(raw_path):
        raise ValueError(f"Refusing symlink or junction input path: {raw_path}")

    try:
        st = os.lstat(raw_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Call input path does not exist: {raw_path}") from None

    if stat.S_ISREG(st.st_mode):
        if raw_path.suffix.lower() not in ext_set:
            raise ValueError(
                f"Unsupported call audio extension {raw_path.suffix!r} for {raw_path}; "
                f"expected one of {sorted(ext_set)}"
            )
        root = raw_path.parent.resolve()
        resolved = validate_safe_audio_path(str(raw_path), allowed_root=root)
        return [resolved]

    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Call input path must be a regular file or directory: {raw_path}")

    root = raw_path.resolve()
    discovered: list[Path] = []
    stack: list[Path] = [root]

    while stack:
        current_dir = stack.pop()
        with os.scandir(current_dir) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                entry_path = Path(entry.path)
                if _is_symlink_or_junction(entry_path):
                    raise ValueError(
                        f"Refusing symlink or junction inside call directory: {entry_path}"
                    )
                entry_st = os.lstat(entry_path)
                entry_resolved = validate_safe_audio_path(str(entry_path), allowed_root=root)
                if stat.S_ISDIR(entry_st.st_mode):
                    stack.append(entry_resolved)
                elif stat.S_ISREG(entry_st.st_mode) and entry_path.suffix.lower() in ext_set:
                    discovered.append(entry_resolved)

    discovered.sort(key=lambda p: p.relative_to(root).as_posix())
    return discovered


def _sanitize_and_clip_1d(raw: Any, *, np_mod: Any | None) -> Any:
    """Validate 1-D waveform, replace non-finite samples with 0.0, and clip to [-1.0, 1.0]."""
    if np_mod is not None:
        try:
            arr = np_mod.asarray(raw, dtype=np_mod.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("samples_1d must contain numeric values") from exc
        if int(arr.ndim) != 1:
            raise ValueError(f"samples_1d must be 1-D, got ndim={arr.ndim}")
        if arr.size == 0:
            return arr
        if not bool(np_mod.all(np_mod.isfinite(arr))):
            arr = np_mod.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np_mod.clip(arr, -1.0, 1.0)
        return np_mod.ascontiguousarray(arr, dtype=np_mod.float32)

    if isinstance(raw, (str, bytes, bytearray)):
        raise ValueError("samples_1d must be a numeric 1-D sequence, not str/bytes")

    out: list[float] = []
    for item in raw:
        if isinstance(item, (list, tuple, dict, set, bool)):
            raise ValueError("samples_1d must be a 1-D sequence of real numbers")
        try:
            val = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError("samples_1d must contain numeric values") from exc
        if not math.isfinite(val):
            out.append(0.0)
        elif val > 1.0:
            out.append(1.0)
        elif val < -1.0:
            out.append(-1.0)
        else:
            out.append(val)
    return out


def _resample_1d(samples: Any, orig_sr: int, target_sr: int, *, np_mod: Any | None) -> Any:
    """Resample a sanitized 1-D waveform from ``orig_sr`` to ``target_sr`` Hz."""
    _validate_positive_int(orig_sr, "orig_sr")
    _validate_positive_int(target_sr, "target_sr")
    if orig_sr == target_sr or len(samples) == 0:
        return samples

    if np_mod is not None:
        arr = _sanitize_and_clip_1d(samples, np_mod=np_mod)
        scipy_signal = _try_import("scipy.signal")
        if scipy_signal is not None:
            gcd = math.gcd(orig_sr, target_sr)
            up = target_sr // gcd
            down = orig_sr // gcd
            if up <= _MAX_RESAMPLE_POLY_FACTOR and down <= _MAX_RESAMPLE_POLY_FACTOR:
                resampled = scipy_signal.resample_poly(arr, up, down)
                return _sanitize_and_clip_1d(resampled, np_mod=np_mod)
            new_len_fft = max(1, round(len(arr) * target_sr / orig_sr))
            fft_resample = getattr(scipy_signal, "resample", None)
            if callable(fft_resample):
                resampled = fft_resample(arr, new_len_fft)
                return _sanitize_and_clip_1d(resampled, np_mod=np_mod)

        librosa = _try_import("librosa")
        if librosa is not None:
            resampled = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr)
            return _sanitize_and_clip_1d(resampled, np_mod=np_mod)

        new_len = max(1, round(len(arr) * target_sr / orig_sr))
        if len(arr) == 1:
            return np_mod.full(new_len, float(arr[0]), dtype=np_mod.float32)
        src_x = np_mod.linspace(0.0, float(len(arr) - 1), num=len(arr))
        dst_x = np_mod.linspace(0.0, float(len(arr) - 1), num=new_len)
        resampled = np_mod.interp(dst_x, src_x, arr)
        return _sanitize_and_clip_1d(resampled, np_mod=np_mod)

    n_in = len(samples)
    new_len = max(1, round(n_in * target_sr / orig_sr))
    if n_in == 1:
        return [float(samples[0])] * new_len

    ratio = (n_in - 1) / (new_len - 1) if new_len > 1 else 0.0
    out: list[float] = []
    for i in range(new_len):
        pos = i * ratio
        idx0 = int(pos)
        idx1 = min(n_in - 1, idx0 + 1)
        frac = pos - idx0
        val = float(samples[idx0]) * (1.0 - frac) + float(samples[idx1]) * frac
        out.append(_finite_or_zero(val))
    return out


def _decode_pcm_bytes_stdlib(
    raw_bytes: bytes,
    n_channels: int,
    sampwidth: int,
) -> list[list[float]]:
    """Decode uncompressed PCM WAV bytes into per-channel float lists in [-1.0, 1.0]."""
    channels: list[list[float]] = [[] for _ in range(n_channels)]
    if not raw_bytes:
        return channels

    frame_bytes = n_channels * sampwidth
    n_frames = len(raw_bytes) // frame_bytes
    if n_frames == 0:
        return channels
    usable = raw_bytes[: n_frames * frame_bytes]

    if sampwidth == 1:
        scale = 1.0 / 128.0
        for ch in range(n_channels):
            channels[ch] = [(b - 128) * scale for b in usable[ch::n_channels]]
        return channels

    if sampwidth == 2:
        vals = array.array("h")
        vals.frombytes(usable)
        if sys.byteorder != "little":
            vals.byteswap()
        scale = 1.0 / 32768.0
        for ch in range(n_channels):
            channels[ch] = [v * scale for v in vals[ch::n_channels]]
        return channels

    if sampwidth == 3:
        scale = 1.0 / 8388608.0
        mv = memoryview(usable)
        for frame_idx in range(n_frames):
            base = frame_idx * frame_bytes
            for ch in range(n_channels):
                off = base + ch * 3
                b0, b1, b2 = mv[off], mv[off + 1], mv[off + 2]
                signed = b0 | (b1 << 8) | (b2 << 16)
                if signed & 0x800000:
                    signed -= 0x1000000
                channels[ch].append(signed * scale)
        return channels

    if sampwidth == 4:
        scale = 1.0 / 2147483648.0
        vals_i = struct.unpack(f"<{n_frames * n_channels}i", usable)
        for ch in range(n_channels):
            channels[ch] = [v * scale for v in vals_i[ch::n_channels]]
        return channels

    raise ValueError(f"Unsupported PCM WAV sample width: {sampwidth} bytes")


def _read_wav_stdlib(path: Path, *, np_mod: Any | None) -> tuple[list[Any], int]:
    """Read PCM WAV channels via Python stdlib ``wave`` module."""
    with wave.open(str(path), "rb") as wf:
        n_channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        orig_sr = int(wf.getframerate())
        n_frames = int(wf.getnframes())
        if n_channels <= 0 or orig_sr <= 0:
            raise ValueError(f"Invalid WAV header in {path}")
        raw_bytes = wf.readframes(n_frames) if n_frames > 0 else b""

    if np_mod is not None and sampwidth in (1, 2, 4):
        frame_bytes = n_channels * sampwidth
        actual_frames = len(raw_bytes) // frame_bytes
        if actual_frames == 0:
            empty = np_mod.empty((0,), dtype=np_mod.float32)
            return [empty for _ in range(n_channels)], orig_sr
        usable = raw_bytes[: actual_frames * frame_bytes]
        if sampwidth == 1:
            arr = (np_mod.frombuffer(usable, dtype=np_mod.uint8).astype(np_mod.float32) - 128.0) / (
                128.0
            )
        elif sampwidth == 2:
            arr = np_mod.frombuffer(usable, dtype="<i2").astype(np_mod.float32) / 32768.0
        else:
            arr = np_mod.frombuffer(usable, dtype="<i4").astype(np_mod.float32) / 2147483648.0
        arr2d = arr.reshape((actual_frames, n_channels))
        return [np_mod.ascontiguousarray(arr2d[:, ch]) for ch in range(n_channels)], orig_sr

    channels_py = _decode_pcm_bytes_stdlib(raw_bytes, n_channels, sampwidth)
    if np_mod is not None:
        return [np_mod.asarray(ch, dtype=np_mod.float32) for ch in channels_py], orig_sr
    return channels_py, orig_sr


def _downmix_channels(channels: Sequence[Any], *, np_mod: Any | None) -> Any:
    if len(channels) == 1:
        return channels[0]
    if np_mod is not None:
        min_len = min(len(ch) for ch in channels)
        if min_len == 0:
            return np_mod.empty((0,), dtype=np_mod.float32)
        stacked = np_mod.stack([ch[:min_len] for ch in channels], axis=0)
        return np_mod.mean(stacked, axis=0, dtype=np_mod.float32)
    n_ch = len(channels)
    n_samples = min(len(ch) for ch in channels)
    return [sum(float(ch[i]) for ch in channels) / n_ch for i in range(n_samples)]


def _read_audio_channels(
    audio_path: Path,
    *,
    target_sr: int,
    split_stereo: bool,
) -> list[tuple[str, Any, int]]:
    """Safely read audio file into mono or split stereo ``(channel, samples, sr)`` tuples."""
    if _is_symlink_or_junction(audio_path):
        raise ValueError(f"Refusing symlink or junction audio file: {audio_path}")
    st = os.lstat(audio_path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Audio path must be a regular file: {audio_path}")

    np_mod = _try_import("numpy")
    channels: list[Any] | None = None
    orig_sr = target_sr
    last_err: Exception | None = None

    sf = _try_import("soundfile")
    if sf is not None and np_mod is not None:
        try:
            data, sr_raw = sf.read(str(audio_path), dtype="float32", always_2d=True)
            orig_sr = int(sr_raw)
            if orig_sr <= 0:
                raise ValueError(f"Invalid audio sample rate {orig_sr} in {audio_path}")
            channels = [np_mod.ascontiguousarray(data[:, ch]) for ch in range(data.shape[1])]
        except Exception as exc:  # noqa: BLE001 - fall back to stdlib wave / librosa
            last_err = exc
            channels = None

    if channels is None and audio_path.suffix.lower() == ".wav":
        try:
            channels, orig_sr = _read_wav_stdlib(audio_path, np_mod=np_mod)
        except Exception as exc:  # noqa: BLE001 - fall back to librosa for non-PCM WAVs
            last_err = exc
            channels = None

    if channels is None:
        librosa = _try_import("librosa")
        if librosa is not None and np_mod is not None:
            try:
                loaded, sr_raw = librosa.load(
                    str(audio_path),
                    sr=target_sr,
                    mono=not split_stereo,
                    dtype=np_mod.float32,
                )
                orig_sr = int(sr_raw)
                if orig_sr <= 0:
                    raise ValueError(f"Invalid audio sample rate {orig_sr} in {audio_path}")
                arr = np_mod.asarray(loaded, dtype=np_mod.float32)
                if arr.ndim == 1:
                    channels = [arr]
                elif arr.ndim == 2:
                    channels = [np_mod.ascontiguousarray(arr[ch, :]) for ch in range(arr.shape[0])]
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                channels = None

    if channels is None:
        raise RuntimeError(
            f"Unable to read audio file {audio_path}; install 'soundfile' or 'librosa' "
            "for non-PCM formats."
        ) from last_err

    if not channels:
        return []

    if split_stereo and len(channels) == 2:
        raw_pairs = [("left_ch0", channels[0]), ("right_ch1", channels[1])]
    else:
        raw_pairs = [("mono", _downmix_channels(channels, np_mod=np_mod))]

    result: list[tuple[str, Any, int]] = []
    for ch_name, ch_samples in raw_pairs:
        clean = _sanitize_and_clip_1d(ch_samples, np_mod=np_mod)
        if orig_sr != target_sr:
            clean = _resample_1d(clean, orig_sr, target_sr, np_mod=np_mod)
        result.append((ch_name, clean, target_sr))
    return result


def _atomic_write_wav_pcm16(target_path: Path, samples: Any, sample_rate: int) -> None:
    """Atomically write a mono 16-bit PCM WAV using only the Python standard library."""
    if _is_symlink_or_junction(target_path):
        raise ValueError(f"Refusing to overwrite symlink/junction target: {target_path}")
    _validate_positive_int(sample_rate, "sample_rate")

    np_mod = _try_import("numpy")
    if np_mod is not None:
        arr = _sanitize_and_clip_1d(samples, np_mod=np_mod)
        pcm = (arr * 32767.0).round().astype("<i2")
        pcm_bytes = pcm.tobytes()
    else:
        clean = _sanitize_and_clip_1d(samples, np_mod=None)
        pcm_arr = array.array("h", (round(x * 32767.0) for x in clean))
        if sys.byteorder != "little":
            pcm_arr.byteswap()
        pcm_bytes = pcm_arr.tobytes()

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            with wave.open(tmp_fh, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)
            tmp_fh.flush()
        if _is_symlink_or_junction(target_path):
            raise ValueError(f"Refusing to overwrite symlink/junction target: {target_path}")
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def _compute_frame_rms_db(samples: Any, frame_len: int, *, np_mod: Any | None) -> list[float]:
    """Compute per-frame RMS levels in dBFS for a sanitized 1-D waveform."""
    n_samples = len(samples)
    if n_samples == 0:
        return []

    if np_mod is not None:
        n_full = n_samples // frame_len
        dbs: list[float] = []
        if n_full > 0:
            blocks = samples[: n_full * frame_len].reshape((n_full, frame_len))
            mean_sq = np_mod.mean(blocks.astype(np_mod.float64) ** 2, axis=1)
            rms = np_mod.sqrt(mean_sq)
            rms_db = 20.0 * np_mod.log10(np_mod.maximum(rms, _EPS_RMS))
            dbs.extend(float(v) for v in rms_db.tolist())
        rem_start = n_full * frame_len
        if rem_start < n_samples:
            tail = samples[rem_start:].astype(np_mod.float64)
            tail_rms = float(np_mod.sqrt(np_mod.mean(tail**2)))
            dbs.append(20.0 * math.log10(max(tail_rms, _EPS_RMS)))
        return dbs

    dbs = []
    for start in range(0, n_samples, frame_len):
        chunk = samples[start : min(start + frame_len, n_samples)]
        sq_sum = 0.0
        for x in chunk:
            sq_sum += x * x
        rms_val = math.sqrt(sq_sum / len(chunk))
        dbs.append(20.0 * math.log10(max(rms_val, _EPS_RMS)))
    return dbs


def _compute_adaptive_vad_threshold(
    frame_dbs: Sequence[float],
    energy_threshold_db: float,
) -> float | None:
    """Compute an SNR-aware, click-robust VAD threshold in dBFS.

    - Estimates the channel background floor from the 15th percentile of frame RMS
      whenever that floor lies in the quiet hiss band (``<= -45 dBFS``) or when at
      least 25% of frames sit ``>= 10 dB`` louder (room/line noise with pauses),
      staying immune to brief loud clicks/beeps.
    - Enforces a ``+10 dB`` SNR margin over the estimated noise floor so steady
      phone hiss (e.g. ``-50 dBFS``) yields zero segments.
    - Estimates the speech reference level from the 75th percentile of active frames
      above ``max(-55 dBFS, noise_floor_db + 6 dB)`` so brief ``0 dBFS`` clicks never
      suppress quieter sparse speech (e.g. ``-40 dBFS``).
    """
    if not frame_dbs:
        return None

    sorted_all = sorted(frame_dbs)
    n_all = len(sorted_all)
    p15_idx = min(n_all - 1, math.floor(NOISE_FLOOR_PERCENTILE * (n_all - 1)))
    p75_idx = min(n_all - 1, math.floor(SPEECH_REF_PERCENTILE * (n_all - 1)))
    bg_p15_db = sorted_all[p15_idx]
    bg_p75_db = sorted_all[p75_idx]

    if (
        bg_p15_db <= ABSOLUTE_NOISE_FLOOR_DBFS + NOISE_SNR_MARGIN_DB
        or (bg_p75_db - bg_p15_db) >= NOISE_SNR_MARGIN_DB
    ):
        est_noise_floor_db = max(ABSOLUTE_NOISE_FLOOR_DBFS, bg_p15_db)
        noise_gate_db = est_noise_floor_db + NOISE_SNR_MARGIN_DB
    else:
        est_noise_floor_db = ABSOLUTE_NOISE_FLOOR_DBFS
        noise_gate_db = ABSOLUTE_NOISE_FLOOR_DBFS

    candidate_floor_db = max(
        ABSOLUTE_NOISE_FLOOR_DBFS,
        est_noise_floor_db + NOISE_CANDIDATE_MARGIN_DB,
    )
    active_dbs = sorted(db for db in frame_dbs if db > candidate_floor_db)
    if not active_dbs:
        return None

    ref_idx = min(len(active_dbs) - 1, math.floor(SPEECH_REF_PERCENTILE * (len(active_dbs) - 1)))
    ref_db = active_dbs[ref_idx]
    return max(noise_gate_db, ref_db + energy_threshold_db)


def segment_call_waveform(
    samples_1d: Any,
    sample_rate: int,
    *,
    call_id: str,
    channel: str = "mono",
    audio_path: str = "",
    config: VADConfig | None = None,
) -> list[CallSegment]:
    """Split a mono phone-call waveform into ``<= max_segment_s`` speech segments via energy VAD.

    - Estimates the dynamic noise floor from the 15th percentile of frame RMS with a
      ``+10 dB`` SNR margin (rejecting steady phone hiss such as ``-50 dBFS``) and
      computes the speech reference from the 75th percentile of active frames (resisting
      brief loud clicks/beeps while detecting sparse quiet speech).
    - Speech stretches longer than ``max_segment_s`` are split at the lowest-energy frame
      inside ``[0.65 * max_segment_s, max_segment_s]``.
    - Very short standalone clips (``< min_speech_s``) are preserved when they contain
      speech above threshold; short bursts inside longer recordings are dropped.
    """
    _validate_positive_int(sample_rate, "sample_rate")
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("call_id must be a non-empty string")
    if channel not in VALID_CHANNELS:
        raise ValueError(f"channel must be one of {sorted(VALID_CHANNELS)}, got {channel!r}")

    cfg = config or VADConfig()
    np_mod = _try_import("numpy")
    wav = _sanitize_and_clip_1d(samples_1d, np_mod=np_mod)
    n_samples = len(wav)
    if n_samples == 0:
        return []

    frame_len = max(1, round(sample_rate * cfg.frame_ms / 1000.0))
    frame_dbs = _compute_frame_rms_db(wav, frame_len, np_mod=np_mod)

    threshold_db = _compute_adaptive_vad_threshold(frame_dbs, cfg.energy_threshold_db)
    if threshold_db is None:
        return []

    is_speech = [db > threshold_db for db in frame_dbs]
    if not any(is_speech):
        return []

    total_duration_s = n_samples / sample_rate
    if total_duration_s < cfg.min_speech_s:
        return [
            CallSegment(
                call_id=call_id.strip(),
                segment_index=0,
                channel=channel,
                start_s=0.0,
                end_s=round(total_duration_s, 6),
                duration_s=round(total_duration_s, 6),
                audio_path=audio_path,
                sample_rate_hz=sample_rate,
                samples=wav,
            )
        ]

    # Collect contiguous speech runs in frame coordinates [start_frame, end_frame_excl).
    raw_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx, active in enumerate(is_speech):
        if active and run_start is None:
            run_start = idx
        elif not active and run_start is not None:
            raw_runs.append((run_start, idx))
            run_start = None
    if run_start is not None:
        raw_runs.append((run_start, len(is_speech)))

    # Merge runs separated by silence gaps shorter than min_silence_s.
    merged_runs: list[tuple[int, int]] = [raw_runs[0]]
    for start_f, end_f in raw_runs[1:]:
        prev_start, prev_end = merged_runs[-1]
        gap_s = (start_f - prev_end) * frame_len / sample_rate
        if gap_s < cfg.min_silence_s:
            merged_runs[-1] = (prev_start, end_f)
        else:
            merged_runs.append((start_f, end_f))

    # Drop short noise bursts below min_speech_s.
    speech_runs = [
        (s_f, e_f)
        for s_f, e_f in merged_runs
        if (min(e_f * frame_len, n_samples) - s_f * frame_len) / sample_rate >= cfg.min_speech_s
    ]
    if not speech_runs:
        return []

    # Force-split runs exceeding max_segment_s at lowest-energy dip in [0.65 * max, max].
    max_samples = max(1, math.floor(cfg.max_segment_s * sample_rate))
    max_frames = max(1, max_samples // frame_len)
    win_lo_frames = max(
        1,
        math.floor(FORCED_SPLIT_MIN_FRAC * cfg.max_segment_s * sample_rate / frame_len),
    )

    sample_spans: list[tuple[int, int]] = []
    for s_f, e_f in speech_runs:
        cur_f = s_f
        run_end_samp = min(e_f * frame_len, n_samples)
        while run_end_samp - cur_f * frame_len > max_samples:
            max_end_frame = min(e_f - 1, cur_f + max_frames)
            search_start = cur_f + win_lo_frames
            if search_start <= max_end_frame:
                split_f = min(
                    range(search_start, max_end_frame + 1),
                    key=lambda f: (frame_dbs[f], f),
                )
            elif max_end_frame > cur_f:
                split_f = max_end_frame
            else:
                split_f = cur_f + 1
            split_samp = min(split_f * frame_len, cur_f * frame_len + max_samples, run_end_samp)
            if split_samp <= cur_f * frame_len:
                split_samp = min(cur_f * frame_len + max_samples, run_end_samp)
            sample_spans.append((cur_f * frame_len, split_samp))
            cur_f = (
                split_f if split_f * frame_len == split_samp else math.ceil(split_samp / frame_len)
            )
            if cur_f * frame_len >= run_end_samp:
                break
        if cur_f * frame_len < run_end_samp:
            sample_spans.append((cur_f * frame_len, run_end_samp))

    # Apply non-overlapping boundary padding without exceeding max_segment_s.
    pad_samples = round(sample_rate * cfg.pad_ms / 1000.0)
    padded_spans: list[tuple[int, int]] = []
    n_spans = len(sample_spans)
    for idx, (raw_s, raw_e) in enumerate(sample_spans):
        left_limit = 0 if idx == 0 else (sample_spans[idx - 1][1] + raw_s) // 2
        right_limit = n_samples if idx == n_spans - 1 else (raw_e + sample_spans[idx + 1][0]) // 2
        raw_len = raw_e - raw_s
        pad_budget = max(0, max_samples - raw_len)
        left_pad = min(pad_samples, raw_s - left_limit, pad_budget // 2)
        right_pad = min(pad_samples, right_limit - raw_e, pad_budget - left_pad)
        extra_left = min(
            pad_samples - left_pad, raw_s - left_limit - left_pad, pad_budget - left_pad - right_pad
        )
        left_pad += max(0, extra_left)
        padded_s = max(left_limit, raw_s - max(0, left_pad))
        padded_e = min(right_limit, raw_e + max(0, right_pad))
        if padded_e > padded_s:
            padded_spans.append((padded_s, padded_e))

    segments: list[CallSegment] = []
    clean_call_id = call_id.strip()
    for seg_idx, (s_samp, e_samp) in enumerate(padded_spans):
        start_s = round(s_samp / sample_rate, 6)
        end_s = round(e_samp / sample_rate, 6)
        duration_s = round((e_samp - s_samp) / sample_rate, 6)
        seg_samples = wav[s_samp:e_samp]
        segments.append(
            CallSegment(
                call_id=clean_call_id,
                segment_index=seg_idx,
                channel=channel,
                start_s=start_s,
                end_s=end_s,
                duration_s=duration_s,
                audio_path=audio_path,
                sample_rate_hz=sample_rate,
                samples=seg_samples,
            )
        )
    return segments


def _allocate_call_id(raw_stem: str, used_ids: set[str]) -> str:
    base = _sanitize_call_id(raw_stem)
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _prepare_call_segments_into_dir(
    call_files: Sequence[Path],
    seg_dir: Path,
    *,
    split_stereo: bool,
    vad_config: VADConfig,
) -> list[CallSegment]:
    if _is_symlink_or_junction(seg_dir):
        raise ValueError(f"Refusing symlink/junction segments directory: {seg_dir}")
    if seg_dir.exists() and not seg_dir.is_dir():
        raise ValueError(f"segments directory exists and is not a directory: {seg_dir}")
    seg_dir.mkdir(parents=True, exist_ok=True)
    if _is_symlink_or_junction(seg_dir):
        raise ValueError(f"Refusing symlink/junction segments directory: {seg_dir}")
    seg_dir_resolved = seg_dir.resolve()

    all_segments: list[CallSegment] = []
    used_ids: set[str] = set()

    for raw_file in call_files:
        call_path = validate_safe_audio_path(str(raw_file))
        call_id = _allocate_call_id(call_path.stem, used_ids)
        channel_tracks = _read_audio_channels(
            call_path,
            target_sr=vad_config.target_sr,
            split_stereo=split_stereo,
        )
        for ch_name, ch_samples, sr in channel_tracks:
            segs = segment_call_waveform(
                ch_samples,
                sr,
                call_id=call_id,
                channel=ch_name,
                audio_path="",
                config=vad_config,
            )
            for seg in segs:
                staged_name = f"{call_id}_{ch_name}_{seg.segment_index:04d}.wav"
                staged_path = (seg_dir_resolved / staged_name).resolve()
                if not staged_path.is_relative_to(seg_dir_resolved):
                    raise ValueError(f"Staged segment path escapes segment dir: {staged_name}")
                _atomic_write_wav_pcm16(staged_path, seg.samples, sr)
                all_segments.append(
                    CallSegment(
                        call_id=seg.call_id,
                        segment_index=seg.segment_index,
                        channel=seg.channel,
                        start_s=seg.start_s,
                        end_s=seg.end_s,
                        duration_s=seg.duration_s,
                        audio_path=str(staged_path),
                        sample_rate_hz=seg.sample_rate_hz,
                        samples=None,
                    )
                )

    all_segments.sort(key=lambda s: (s.call_id, s.start_s, s.channel, s.segment_index))
    return all_segments


def prepare_call_segments(
    call_files: Sequence[Path],
    work_dir: Path,
    *,
    split_stereo: bool = True,
    vad_config: VADConfig | None = None,
) -> list[CallSegment]:
    """Load calls, split stereo channels, run VAD, and write staged 16 kHz mono WAVs.

    Staged WAVs are written into ``work_dir / "segments"``.
    """
    cfg = vad_config or VADConfig()
    out_root = Path(work_dir)
    if _is_symlink_or_junction(out_root):
        raise ValueError(f"Refusing symlink/junction work_dir: {out_root}")
    if out_root.exists() and not out_root.is_dir():
        raise ValueError(f"work_dir exists and is not a directory: {out_root}")

    return _prepare_call_segments_into_dir(
        call_files,
        out_root / "segments",
        split_stereo=split_stereo,
        vad_config=cfg,
    )


def _has_consecutive_ngram_repeat(
    tokens: Sequence[str],
    n: int,
    min_repeats: int,
    *,
    require_distinct: bool,
) -> bool:
    """Return True iff an ``n``-gram repeats ``min_repeats`` consecutive times in ``O(N)``."""
    span_len = min_repeats * n
    if len(tokens) < span_len:
        return False
    needed_matches = (min_repeats - 1) * n
    run = 0
    last_diff_idx = -1
    for idx in range(1, len(tokens)):
        if tokens[idx] != tokens[idx - 1]:
            last_diff_idx = idx
        if idx >= n:
            if tokens[idx] == tokens[idx - n]:
                run += 1
                if run >= needed_matches:
                    if not require_distinct:
                        return True
                    start = idx - span_len + 1
                    if last_diff_idx > start:
                        return True
            else:
                run = 0
    return False


def detect_repetition_loop(
    text: str,
    *,
    min_ngram: int = 2,
    max_ngram: int = 6,
    min_repeats: int = 4,
) -> bool:
    """Detect autoregressive ASR repetition loops in KK/RU/EN transcripts in ``O(N)`` time.

    - Applies NFC Unicode normalization and casefolding before tokenization.
    - Preserves hyphenated Canon B hybrid tokens (e.g. ``Kubernetes-те``) as single words.
    - Catches repeated multi-word phrases (``n`` in ``[min_ngram, max_ngram]`` repeated
      ``>= min_repeats`` consecutive times with at least two distinct tokens so degenerate
      single-token runs cannot bypass the single-token threshold) and single-token stutter
      loops (``>= max(6, min_repeats)`` consecutive identical words, or ``>= min_repeats``
      when ``min_ngram == 1``).
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    _validate_positive_int(min_ngram, "min_ngram")
    _validate_positive_int(max_ngram, "max_ngram")
    _validate_positive_int(min_repeats, "min_repeats")
    if max_ngram < min_ngram:
        raise ValueError(f"max_ngram ({max_ngram}) must be >= min_ngram ({min_ngram})")
    if max_ngram > MAX_LOOP_NGRAM:
        raise ValueError(f"max_ngram must be <= {MAX_LOOP_NGRAM}, got {max_ngram!r}")
    if min_repeats < 2:
        raise ValueError(f"min_repeats must be >= 2, got {min_repeats!r}")

    if not text.strip():
        return False

    normalized = unicodedata.normalize("NFC", text.casefold())
    tokens = _TOKEN_RE.findall(normalized)
    if not tokens:
        return False

    single_threshold = min_repeats if min_ngram == 1 else max(SINGLE_TOKEN_MIN_REPEATS, min_repeats)
    if _has_consecutive_ngram_repeat(tokens, 1, single_threshold, require_distinct=False):
        return True

    start_n = max(2, min_ngram)
    for n in range(start_n, max_ngram + 1):
        if _has_consecutive_ngram_repeat(tokens, n, min_repeats, require_distinct=True):
            return True
    return False


def _levenshtein_distance_linear(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute exact Levenshtein distance in ``O(min(len(ref), len(hyp)))`` memory."""
    lo = 0
    m = len(ref)
    n = len(hyp)
    while lo < m and lo < n and ref[lo] == hyp[lo]:
        lo += 1
    while m > lo and n > lo and ref[m - 1] == hyp[n - 1]:
        m -= 1
        n -= 1

    r = ref[lo:m]
    h = hyp[lo:n]
    lr = len(r)
    lh = len(h)
    if lr == 0:
        return lh
    if lh == 0:
        return lr

    if lr < lh:
        r, h = h, r
        lr, lh = lh, lr

    prev = list(range(lh + 1))
    for i, r_tok in enumerate(r, start=1):
        curr = [i] + [0] * lh
        for j, h_tok in enumerate(h, start=1):
            cost = 0 if r_tok == h_tok else 1
            sub = prev[j - 1] + cost
            delete = prev[j] + 1
            insert = curr[j - 1] + 1
            best = sub if sub < delete else delete
            curr[j] = best if best < insert else insert
        prev = curr
    return prev[lh]


def _edit_distance_safe(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, bool]:
    """Compute edit distance safely for arbitrarily long calls.

    Uses exact two-row linear-space Levenshtein whenever the trimmed DP area fits
    within ``_MAX_EXACT_LINEAR_DP_CELLS``; otherwise falls back to proportional
    chunked linear-space Levenshtein. Returns ``(distance, used_chunked_fallback)``.
    """
    lo = 0
    m = len(ref)
    n = len(hyp)
    while lo < m and lo < n and ref[lo] == hyp[lo]:
        lo += 1
    while m > lo and n > lo and ref[m - 1] == hyp[n - 1]:
        m -= 1
        n -= 1

    r = ref[lo:m]
    h = hyp[lo:n]
    lr = len(r)
    lh = len(h)
    if lr == 0:
        return lh, False
    if lh == 0:
        return lr, False
    if lr * lh <= _MAX_EXACT_LINEAR_DP_CELLS:
        return _levenshtein_distance_linear(r, h), False

    n_chunks = max(1, math.ceil(max(lr, lh) / _CHUNK_FALLBACK_SIZE))
    total = 0
    for c_idx in range(n_chunks):
        r0 = (c_idx * lr) // n_chunks
        r1 = ((c_idx + 1) * lr) // n_chunks
        h0 = (c_idx * lh) // n_chunks
        h1 = ((c_idx + 1) * lh) // n_chunks
        total += _levenshtein_distance_linear(r[r0:r1], h[h0:h1])
    return total, True


def _safe_rate(errors: int, total: int, extra_hyp: int = 0) -> float:
    if total == 0:
        return 0.0 if (errors == 0 and extra_hyp == 0) else 1.0
    return errors / total


def _eval_mode_linear(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool,
) -> tuple[dict[str, Any], bool]:
    wer_err = wer_ref = wer_hyp = 0
    cer_err = cer_ref = cer_hyp = 0
    ms_err = ms_ref = ms_hyp = 0
    used_chunked = False

    for sample in samples:
        ref_toks = normalize_for_eval(sample.ref_text, script_agnostic=script_agnostic)
        hyp_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
        d_w, c_w = _edit_distance_safe(ref_toks, hyp_toks)
        wer_err += d_w
        wer_ref += len(ref_toks)
        wer_hyp += len(hyp_toks)
        used_chunked = used_chunked or c_w

        ref_chars = list(" ".join(ref_toks))
        hyp_chars = list(" ".join(hyp_toks))
        d_c, c_c = _edit_distance_safe(ref_chars, hyp_chars)
        cer_err += d_c
        cer_ref += len(ref_chars)
        cer_hyp += len(hyp_chars)
        used_chunked = used_chunked or c_c

        ms_ref_toks = split_morpheme_tokens(sample.ref_text, script_agnostic=script_agnostic)
        ms_hyp_toks = split_morpheme_tokens(sample.hyp_text, script_agnostic=script_agnostic)
        d_m, c_m = _edit_distance_safe(ms_ref_toks, ms_hyp_toks)
        ms_err += d_m
        ms_ref += len(ms_ref_toks)
        ms_hyp += len(ms_hyp_toks)
        used_chunked = used_chunked or c_m

    mode_dict: dict[str, Any] = {
        "wer": _safe_rate(wer_err, wer_ref, extra_hyp=wer_hyp),
        "cer": _safe_rate(cer_err, cer_ref, extra_hyp=cer_hyp),
        "ms_wer": _safe_rate(ms_err, ms_ref, extra_hyp=ms_hyp),
        "sp_wer_w0": None,
        "sp_wer_w1": None,
        "iw_wer": None,
        "iw_cer": None,
        "wer_kk": None,
        "wer_ru": None,
        "wer_en": None,
        "ref_words": wer_ref,
        "ref_chars": cer_ref,
        "ms_ref_tokens": ms_ref,
        "switch_points": 0,
        "sp_w0_ref_words": 0,
        "sp_w1_ref_words": 0,
        "iw_ref_words": 0,
        "lang_counts": {"kk": 0, "ru": 0, "en": 0},
    }
    return mode_dict, used_chunked


def _fits_standard_eval(samples: Sequence[EvalSample]) -> tuple[bool, bool]:
    """Return ``(all_fit_with_chars, words_fit)`` relative to full DP limits."""
    all_fit = True
    words_fit = True
    for sample in samples:
        for script_agnostic in (False, True):
            r_toks = normalize_for_eval(sample.ref_text, script_agnostic=script_agnostic)
            h_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
            if (
                len(r_toks) > DEFAULT_MAX_TOKENS
                or len(h_toks) > DEFAULT_MAX_TOKENS
                or len(r_toks) * len(h_toks) > DEFAULT_MAX_DP_CELLS
            ):
                words_fit = False
                all_fit = False
            r_ch = len(" ".join(r_toks))
            h_ch = len(" ".join(h_toks))
            if (
                r_ch > DEFAULT_MAX_TOKENS
                or h_ch > DEFAULT_MAX_TOKENS
                or r_ch * h_ch > DEFAULT_MAX_DP_CELLS
            ):
                all_fit = False
            r_ms = split_morpheme_tokens(sample.ref_text, script_agnostic=script_agnostic)
            h_ms = split_morpheme_tokens(sample.hyp_text, script_agnostic=script_agnostic)
            if (
                len(r_ms) > DEFAULT_MAX_TOKENS
                or len(h_ms) > DEFAULT_MAX_TOKENS
                or len(r_ms) * len(h_ms) > DEFAULT_MAX_DP_CELLS
            ):
                all_fit = False
    return all_fit, words_fit


def _evaluate_call_samples(samples: Sequence[EvalSample]) -> dict[str, Any]:
    """Evaluate call-level transcripts safely, falling back to linear-space DP on long calls."""
    all_fit, words_fit = _fits_standard_eval(samples)
    if all_fit:
        try:
            return report_to_dict(evaluate_samples(samples))
        except ValueError:
            words_fit = False

    strict_dict, chunked_s = _eval_mode_linear(samples, script_agnostic=False)
    sa_dict, chunked_sa = _eval_mode_linear(samples, script_agnostic=True)

    script_acc: float | None = None
    sa_correct = 0
    sa_total = 0
    pc_dict: dict[str, Any] = {
        "punctuation_micro_f1": None,
        "punctuation_macro_f1": None,
        "capitalization_f1": None,
        "combined_f1": None,
        "per_punct_f1": dict.fromkeys(PC_PUNCT_MARKS, None),
    }

    if words_fit:
        with contextlib.suppress(ValueError):
            script_acc, sa_correct, sa_total = compute_script_accuracy(samples)
        with contextlib.suppress(ValueError):
            pc = compute_pc_f1(samples)
            pc_dict = {
                "punctuation_micro_f1": pc.punctuation_micro_f1,
                "punctuation_macro_f1": pc.punctuation_macro_f1,
                "capitalization_f1": pc.capitalization_f1,
                "combined_f1": pc.combined_f1,
                "per_punct_f1": dict(pc.per_punct_f1),
            }

    return {
        "strict": strict_dict,
        "script_agnostic": sa_dict,
        "script_accuracy": script_acc,
        "script_accuracy_correct": sa_correct,
        "script_accuracy_total": sa_total,
        "pc_f1": pc_dict,
        "num_samples": len(samples),
        "pronunciation_map_version": MAP_VERSION,
        "alignment_mode": "chunked_linear" if (chunked_s or chunked_sa) else "linear_space",
    }


def _resolve_references(
    ordered_calls: Sequence[tuple[str, Path]],
    references: Mapping[str, str] | None,
) -> dict[str, str]:
    """Validate and resolve reference transcripts by ``call_id``, stem, or filename."""
    if references is None:
        return {}

    candidates_by_call: list[tuple[str, set[str]]] = []
    for cid, safe_path in ordered_calls:
        stem = safe_path.stem
        name = safe_path.name
        keys = {
            cid,
            stem,
            name,
            unicodedata.normalize("NFC", stem),
            unicodedata.normalize("NFC", name),
        }
        candidates_by_call.append((cid, keys))

    ref_map: dict[str, str] = {}
    matched_key_by_cid: dict[str, str] = {}
    unmatched: list[str] = []

    for ref_key, ref_val in references.items():
        if not isinstance(ref_key, str) or not ref_key.strip():
            raise ValueError(f"Reference key must be a non-empty string, got {ref_key!r}")
        if not isinstance(ref_val, str):
            raise ValueError(
                f"Reference transcript for {ref_key!r} must be a string, "
                f"got {type(ref_val).__name__}"
            )
        norm_key = unicodedata.normalize("NFC", ref_key)
        hits = [cid for cid, keys in candidates_by_call if ref_key in keys or norm_key in keys]
        if not hits:
            unmatched.append(ref_key)
            continue
        if len(hits) > 1:
            raise ValueError(f"Ambiguous reference key {ref_key!r} matches multiple calls: {hits}")
        cid = hits[0]
        if cid in ref_map:
            raise ValueError(
                f"Ambiguous references: multiple keys match call {cid!r}: "
                f"{matched_key_by_cid[cid]!r} and {ref_key!r}"
            )
        ref_map[cid] = ref_val
        matched_key_by_cid[cid] = ref_key

    if unmatched:
        raise ValueError(f"Unmatched reference key(s) not found in call_files: {sorted(unmatched)}")
    return ref_map


def _build_audio_segment_specs(segments: Sequence[CallSegment]) -> list[AudioSegmentSpec]:
    return [
        AudioSegmentSpec(
            sample_id=f"{seg.call_id}:{seg.channel}:{seg.segment_index:04d}",
            audio_path=Path(seg.audio_path),
            offset_s=0.0,
            duration_s=seg.duration_s,
            sample_rate_hz=seg.sample_rate_hz,
            ref_text="",
            speaker_id=seg.channel,
            dataset="call_eval",
            words=(),
        )
        for seg in segments
    ]


def _render_call_comparison_markdown(payload: Mapping[str, Any]) -> str:
    models: list[dict[str, Any]] = payload["models"]
    calls: list[dict[str, Any]] = payload["calls"]
    has_refs: bool = bool(payload["has_references"])

    lines: list[str] = [
        "# Quraq Call Evaluation & Model Comparison",
        "",
        (
            f"- **Calls:** {payload['num_calls']} | "
            f"**Segments:** {payload['num_segments']} | "
            f"**Total audio:** `{_fmt_metric(payload['total_audio_s'], 's')}` | "
            f"**Stereo split:** `{payload['split_stereo']}` | "
            f"**Max segment:** `{payload['vad_config']['max_segment_s']}s`"
        ),
        "",
        "## Summary",
        "",
    ]

    if has_refs:
        lines.append(
            "| Model | WER (Strict) | WER (SA) | CER (Strict) | CER (SA) | P&C F1 | "
            "Empty | Loops | Wall Time | RTFx |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            metrics = m["metrics"]
            wer_s = metrics["strict"]["wer"] if metrics else None
            wer_sa = metrics["script_agnostic"]["wer"] if metrics else None
            cer_s = metrics["strict"]["cer"] if metrics else None
            cer_sa = metrics["script_agnostic"]["cer"] if metrics else None
            pc_f1 = metrics["pc_f1"]["combined_f1"] if metrics else None
            lines.append(
                f"| **{_escape_md_cell(m['name'])}** "
                f"| {_fmt_pct(wer_s)} "
                f"| {_fmt_pct(wer_sa)} "
                f"| {_fmt_pct(cer_s)} "
                f"| {_fmt_pct(cer_sa)} "
                f"| {_fmt_pct(pc_f1)} "
                f"| {m['empty_segments']} "
                f"| {m['repetition_loops']} "
                f"| {_fmt_metric(m['wall_time_s'], 's')} "
                f"| {_fmt_metric(m['rtfx'], 'x')} |"
            )
    else:
        lines.append("| Model | Segments | Empty | Loops | Words | Wall Time | RTFx |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in models:
            lines.append(
                f"| **{_escape_md_cell(m['name'])}** "
                f"| {m['num_segments']} "
                f"| {m['empty_segments']} "
                f"| {m['repetition_loops']} "
                f"| {m['total_words']} "
                f"| {_fmt_metric(m['wall_time_s'], 's')} "
                f"| {_fmt_metric(m['rtfx'], 'x')} |"
            )

    lines.extend(["", "## Dialogue Transcripts", ""])
    model_names = [m["name"] for m in models]

    for call in calls:
        safe_call = _escape_md_inline(call["call_id"])
        lines.append(f"### Call: `{safe_call}`")
        lines.append("")
        lines.append(
            f"- **Duration:** `{_fmt_metric(call['duration_s'], 's')}` | "
            f"**Segments:** {call['num_segments']} | "
            f"**Channels:** {', '.join(call['channels']) or 'none'}"
        )
        if call.get("reference") is not None:
            ref_escaped = _escape_md_cell(str(call["reference"]))
            lines.append(f"- **Reference:** {ref_escaped}")
        lines.append("")

        turns: list[dict[str, Any]] = call["segments"]
        if not turns:
            lines.append("*No speech segments detected.*")
            lines.append("")
            continue

        header_models = " | ".join(_escape_md_cell(name) for name in model_names)
        sep_models = " | ".join("---" for _ in model_names)
        lines.append(f"| Time | Channel | {header_models} |")
        lines.append(f"|---|---|{sep_models}|")
        for turn in turns:
            ts = f"[{_fmt_mmss(turn['start_s'])}–{_fmt_mmss(turn['end_s'])}]"
            ch = f"[{_escape_md_cell(turn['channel'])}]"
            preds = turn["predictions"]
            cells: list[str] = []
            for name in model_names:
                p = preds[name]
                txt = str(p["text"]).strip()
                cell = "*(empty)*" if not txt else _escape_md_cell(txt)
                if p["is_loop"]:
                    cell = f"{cell} `[LOOP]`"
                cells.append(cell)
            lines.append(f"| {ts} | {ch} | {' | '.join(cells)} |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _validate_backend_audio_roots(
    models: Sequence[CallModelSpec],
    seg_dir: Path,
) -> None:
    """Fail fast before VAD if a backend configures an ``_audio_root`` outside ``seg_dir``."""
    seg_dir_resolved = seg_dir.resolve()
    for spec in models:
        backend_root = getattr(spec.backend, "_audio_root", None)
        if backend_root is None:
            continue
        resolved_root = Path(backend_root).resolve()
        if not seg_dir_resolved.is_relative_to(resolved_root):
            raise ValueError(
                f"Model {spec.name!r} backend audio_root ({resolved_root}) does not contain "
                f"staged segments directory ({seg_dir_resolved}); configure audio_root to "
                "output_dir (or a parent) or None."
            )


def compare_models_on_calls(
    call_files: Sequence[Path],
    models: Sequence[CallModelSpec],
    output_dir: Path,
    *,
    references: Mapping[str, str] | None = None,
    split_stereo: bool = True,
    vad_config: VADConfig | None = None,
) -> dict[str, Any]:
    """Run multiple ASR models on the exact same staged call VAD segments and report results.

    Staged 16 kHz mono PCM16 WAV segments are written once directly under
    ``output_dir / "_segments"``. Backends configured with an ``audio_root`` must
    allow ``output_dir`` (or a parent directory), or leave ``audio_root=None``.

    Writes ``call_comparison.json`` (strict RFC 8259) and
    ``call_comparison_report.md`` atomically inside ``output_dir`` without
    recording raw external filesystem paths outside ``output_dir``.
    """
    if not call_files:
        raise ValueError("call_files must not be empty")
    if not models:
        raise ValueError("models must not be empty")

    seen_names: set[str] = set()
    for spec in models:
        if spec.name in seen_names:
            raise ValueError(f"Duplicate model name in models: {spec.name!r}")
        seen_names.add(spec.name)

    cfg = vad_config or VADConfig()
    out_dir = Path(output_dir)
    if _is_symlink_or_junction(out_dir):
        raise ValueError(f"Refusing symlink/junction output_dir: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {out_dir}")

    report_json_path = out_dir / "call_comparison.json"
    report_md_path = out_dir / "call_comparison_report.md"
    seg_dir = out_dir / "_segments"
    for target in (report_json_path, report_md_path, seg_dir):
        if _is_symlink_or_junction(target):
            raise ValueError(f"Refusing symlink/junction target inside output_dir: {target}")

    # Fail fast on incompatible backend audio_root and invalid/ambiguous references before VAD.
    _validate_backend_audio_roots(models, seg_dir)

    used_ids: set[str] = set()
    ordered_calls: list[tuple[str, Path]] = []
    for raw_file in call_files:
        safe_file = validate_safe_audio_path(str(raw_file))
        ordered_calls.append((_allocate_call_id(safe_file.stem, used_ids), safe_file))
    ordered_call_ids = [cid for cid, _ in ordered_calls]
    ref_map = _resolve_references(ordered_calls, references)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()

    segments = _prepare_call_segments_into_dir(
        call_files,
        seg_dir,
        split_stereo=split_stereo,
        vad_config=cfg,
    )
    audio_specs = _build_audio_segment_specs(segments)
    total_audio_s = _finite_or_zero(sum(seg.duration_s for seg in segments))

    segs_by_call: dict[str, list[tuple[int, CallSegment]]] = {cid: [] for cid in ordered_call_ids}
    for global_idx, seg in enumerate(segments):
        segs_by_call.setdefault(seg.call_id, []).append((global_idx, seg))

    model_summaries: list[dict[str, Any]] = []
    preds_by_model: dict[str, list[tuple[str, str, bool]]] = {}

    for spec in models:
        load_fn = getattr(spec.backend, "load", None)
        unload_fn = getattr(spec.backend, "unload", None)
        try:
            if audio_specs:
                if callable(load_fn):
                    load_fn()
                t0 = time.perf_counter()
                raw_outputs = spec.backend.transcribe_batch(list(audio_specs))
                wall_time_s = max(0.0, time.perf_counter() - t0)
            else:
                raw_outputs = []
                wall_time_s = 0.0
        finally:
            if callable(unload_fn):
                unload_fn()

        if len(raw_outputs) != len(audio_specs):
            raise RuntimeError(
                f"Model {spec.name!r} returned {len(raw_outputs)} predictions "
                f"for {len(audio_specs)} segments."
            )

        empty_count = 0
        loop_count = 0
        total_words = 0
        total_chars = 0
        parsed_preds: list[tuple[str, str, bool]] = []

        for hyp_raw, lang_raw in raw_outputs:
            text = str(hyp_raw or "").strip()
            lang = str(lang_raw or "").strip()
            if not text:
                empty_count += 1
                is_loop = False
            else:
                is_loop = detect_repetition_loop(text)
                if is_loop:
                    loop_count += 1
                total_words += len(text.split())
                total_chars += len(text)
            parsed_preds.append((text, lang, is_loop))

        preds_by_model[spec.name] = parsed_preds
        rtfx = _finite_or_zero(total_audio_s / wall_time_s) if wall_time_s > 0.0 else 0.0

        metrics_dict: dict[str, Any] | None = None
        if ref_map:
            eval_samples: list[EvalSample] = []
            for cid in ordered_call_ids:
                if cid not in ref_map:
                    continue
                call_turns = segs_by_call.get(cid, [])
                hyp_parts = [parsed_preds[g_idx][0] for g_idx, _ in call_turns]
                hyp_concat = " ".join(part for part in hyp_parts if part)
                eval_samples.append(
                    EvalSample(
                        sample_id=cid,
                        ref_text=ref_map[cid],
                        hyp_text=hyp_concat,
                    )
                )
            metrics_dict = _evaluate_call_samples(eval_samples)

        model_summaries.append(
            {
                "name": spec.name,
                "num_segments": len(segments),
                "empty_segments": empty_count,
                "repetition_loops": loop_count,
                "total_words": total_words,
                "total_chars": total_chars,
                "wall_time_s": round(_finite_or_zero(wall_time_s), 6),
                "rtfx": round(rtfx, 4),
                "metrics": metrics_dict,
            }
        )

    per_call_entries: list[dict[str, Any]] = []
    for cid in ordered_call_ids:
        call_turns = segs_by_call.get(cid, [])
        channels_seen = sorted({seg.channel for _, seg in call_turns})
        call_duration_s = _finite_or_zero(sum(seg.duration_s for _, seg in call_turns))
        serialized_turns: list[dict[str, Any]] = []
        for g_idx, seg in call_turns:
            rel_seg_path = Path(seg.audio_path).resolve().relative_to(out_dir_resolved).as_posix()
            turn_preds: dict[str, dict[str, Any]] = {}
            for spec in models:
                text, lang, is_loop = preds_by_model[spec.name][g_idx]
                turn_preds[spec.name] = {
                    "text": text,
                    "language": lang,
                    "is_loop": is_loop,
                }
            serialized_turns.append(
                {
                    "segment_index": seg.segment_index,
                    "channel": seg.channel,
                    "start_s": seg.start_s,
                    "end_s": seg.end_s,
                    "duration_s": seg.duration_s,
                    "segment_path": rel_seg_path,
                    "predictions": turn_preds,
                }
            )
        call_entry: dict[str, Any] = {
            "call_id": cid,
            "num_segments": len(call_turns),
            "duration_s": round(call_duration_s, 4),
            "channels": channels_seen,
            "segments": serialized_turns,
        }
        if cid in ref_map:
            call_entry["reference"] = ref_map[cid]
        per_call_entries.append(call_entry)

    payload: dict[str, Any] = {
        "num_calls": len(ordered_call_ids),
        "num_segments": len(segments),
        "total_audio_s": round(total_audio_s, 4),
        "split_stereo": split_stereo,
        "vad_config": {
            "target_sr": cfg.target_sr,
            "frame_ms": cfg.frame_ms,
            "energy_threshold_db": cfg.energy_threshold_db,
            "min_speech_s": cfg.min_speech_s,
            "min_silence_s": cfg.min_silence_s,
            "max_segment_s": cfg.max_segment_s,
            "pad_ms": cfg.pad_ms,
        },
        "has_references": bool(ref_map),
        "models": model_summaries,
        "calls": per_call_entries,
        "report_json_path": report_json_path.name,
        "report_md_path": report_md_path.name,
    }

    _atomic_write_text(
        report_json_path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write_text(
        report_md_path,
        _render_call_comparison_markdown(payload),
    )
    return payload


__all__ = [
    "ABSOLUTE_NOISE_FLOOR_DBFS",
    "ALLOWED_CALL_EXTENSIONS",
    "MAX_ALLOWED_SEGMENT_S",
    "MAX_LOOP_NGRAM",
    "NOISE_SNR_MARGIN_DB",
    "VALID_CHANNELS",
    "CallModelSpec",
    "CallSegment",
    "VADConfig",
    "compare_models_on_calls",
    "detect_repetition_loop",
    "discover_call_files",
    "prepare_call_segments",
    "segment_call_waveform",
]
