"""Multi-GPU ASR benchmark evaluation runner for Quraq.

Provides lazy-loaded inference backends (Qwen3-ASR, Whisper, Quraq-SALM, and
Quraq-Stream), duration-balanced LPT sharding across CUDA devices, fail-fast
speaker-disjoint enforcement, safe audio slicing, atomic JSONL/JSON/Markdown
reporting, and multi-suite leaderboards.

Heavy ML/audio dependencies (``torch``, ``transformers``, ``qwen_asr``, ``numpy``,
``soundfile``, ``scipy``, ``librosa``) are imported lazily inside runtime methods
so that importing this module requires only the Python standard library and core
Quraq modules.
"""

from __future__ import annotations

import contextlib
import gc
import heapq
import importlib
import itertools
import json
import logging
import math
import multiprocessing
import os
import queue
import re
import stat
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from quraq.eval.metrics import (
    EvalReport,
    EvalSample,
    EvalWord,
    LangTag,
    evaluate_samples,
)
from quraq.eval.runner import (
    check_speaker_disjoint,
    format_markdown_report,
    report_to_dict,
)

logger = logging.getLogger(__name__)

BackendName = Literal["qwen3_asr", "whisper", "salm", "stream"]

TARGET_SAMPLE_RATE_HZ: int = 16_000
WHISPER_CHUNK_LIMIT_S: float = 30.0
_MAX_RESAMPLE_POLY_FACTOR: int = 512
_WHISPER_DEFAULT_MAX_TARGET_POSITIONS: int = 448
_WHISPER_PROMPT_HEADROOM: int = 8

_VALID_LANG_TAGS: frozenset[str] = frozenset({"kk", "ru", "en", "other", "none"})
_VALID_BACKENDS: frozenset[str] = frozenset({"qwen3_asr", "whisper", "salm", "stream"})
_WHISPER_SPECIAL_TOKEN_RE = re.compile(r"<\|([a-z]{2,3})\|>")
_WHISPER_NON_LANG_TOKENS: frozenset[str] = frozenset({"sot", "eot", "nos", "not"})


class _AudioOffsetOutOfRangeError(ValueError):
    """Raised when requested audio offset lies past the known end of a file."""


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _validate_non_negative_float(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {value!r}")


def _validate_positive_float(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {value!r}")


def _finite_or_zero(value: float) -> float:
    return float(value) if math.isfinite(value) else 0.0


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


def _configure_cuda_device(torch_mod: Any, device: str) -> None:
    """Bind the active CUDA device for the current process before model loading."""
    if not device.startswith("cuda"):
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and bool(cuda.is_available()):
        cuda.set_device(torch_mod.device(device))


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``target_path``, refusing symlinks."""
    if target_path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink target: {target_path}")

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
        if target_path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink target: {target_path}")
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


@dataclass(frozen=True, slots=True)
class AudioSegmentSpec:
    """Validated audio segment specification ready for ASR inference."""

    sample_id: str
    audio_path: Path
    offset_s: float
    duration_s: float
    sample_rate_hz: int
    ref_text: str
    speaker_id: str | None
    dataset: str | None
    words: tuple[EvalWord, ...]


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """Single ASR prediction paired with reference transcript and metadata."""

    sample_id: str
    ref_text: str
    hyp_text: str
    duration_s: float
    pred_language: str
    speaker_id: str | None
    dataset: str | None
    words: tuple[EvalWord, ...]

    def to_eval_sample(self) -> EvalSample:
        """Convert this prediction record to an ``EvalSample`` for scoring."""
        return EvalSample(
            sample_id=self.sample_id,
            ref_text=self.ref_text,
            hyp_text=self.hyp_text,
            words=list(self.words),
            speaker_id=self.speaker_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict compatible with ``quraq.eval.runner.load_eval_jsonl``."""
        out: dict[str, Any] = {
            "sample_id": self.sample_id,
            "ref_text": self.ref_text,
            "hyp_text": self.hyp_text,
            "duration_s": _finite_or_zero(self.duration_s),
            "pred_language": self.pred_language,
        }
        if self.speaker_id is not None:
            out["speaker_id"] = self.speaker_id
        if self.dataset is not None:
            out["dataset"] = self.dataset
        if self.words:
            out["words"] = [
                {
                    "text": w.text,
                    "lang": w.lang,
                    "cs_active": w.cs_active,
                    "morph_type": w.morph_type,
                }
                for w in self.words
            ]
        return out


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """End-to-end ASR benchmark result combining accuracy metrics and throughput."""

    model_id: str
    backend: str
    manifest_path: str
    num_samples: int
    total_audio_s: float
    wall_time_s: float
    rtfx: float
    num_devices: int
    eval_report: EvalReport
    predictions_path: str | None
    report_json_path: str | None
    report_md_path: str | None


@runtime_checkable
class ASRBackend(Protocol):
    """Protocol implemented by all Quraq GPU/CPU ASR inference backends."""

    @property
    def model_id(self) -> str:
        """Model identifier or local checkpoint path."""
        ...

    @property
    def backend_name(self) -> str:
        """Short backend identifier (e.g. ``'qwen3_asr'`` or ``'whisper'``)."""
        ...

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        """Transcribe a batch of audio segments, returning ``(hyp_text, pred_language)`` pairs."""
        ...


def _release_cuda_cache(torch_mod: Any) -> None:
    """Trigger garbage collection and clear PyTorch CUDA allocator cache when available."""
    gc.collect()
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and bool(cuda.is_available()):
        empty_cache = getattr(cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()


def _resample_waveform(wav: Any, orig_sr: int, target_sr: int) -> Any:
    """Resample a 1-D float32 waveform using bounded anti-aliased resampling."""
    if orig_sr == target_sr:
        return wav

    np = importlib.import_module("numpy")

    try:
        scipy_signal = importlib.import_module("scipy.signal")
    except ImportError:
        scipy_signal = None

    if scipy_signal is not None:
        gcd = math.gcd(orig_sr, target_sr)
        up = target_sr // gcd
        down = orig_sr // gcd
        if up <= _MAX_RESAMPLE_POLY_FACTOR and down <= _MAX_RESAMPLE_POLY_FACTOR:
            resampled = scipy_signal.resample_poly(wav, up, down)
            return np.asarray(resampled, dtype=np.float32)
        target_len = max(1, round(len(wav) * target_sr / orig_sr))
        fft_resample = getattr(scipy_signal, "resample", None)
        if callable(fft_resample) and len(wav) > 0:
            resampled = fft_resample(wav, target_len)
            return np.asarray(resampled, dtype=np.float32)

    try:
        librosa = importlib.import_module("librosa")
    except ImportError:
        librosa = None

    if librosa is not None:
        resampled = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)
        return np.asarray(resampled, dtype=np.float32)

    # Pure-numpy linear fallback when scipy/librosa are absent or prime ratio exceeds 512.
    n_in = len(wav)
    target_len = max(1, round(n_in * target_sr / orig_sr))
    if n_in <= 1:
        return np.asarray([float(wav[0])] * target_len if n_in == 1 else [], dtype=np.float32)
    if hasattr(np, "interp") and hasattr(np, "linspace"):
        src_x = np.linspace(0.0, float(n_in - 1), num=n_in)
        dst_x = np.linspace(0.0, float(n_in - 1), num=target_len)
        return np.asarray(np.interp(dst_x, src_x, wav), dtype=np.float32)
    ratio = (n_in - 1) / (target_len - 1) if target_len > 1 else 0.0
    out_vals = []
    for i in range(target_len):
        pos = i * ratio
        lo = int(pos)
        hi = min(n_in - 1, lo + 1)
        frac = pos - lo
        out_vals.append(float(wav[lo]) * (1.0 - frac) + float(wav[hi]) * frac)
    return np.asarray(out_vals, dtype=np.float32)


def load_audio_segment(
    audio_path: Path | str,
    *,
    offset_s: float = 0.0,
    duration_s: float | None = None,
    target_sr: int = TARGET_SAMPLE_RATE_HZ,
    allowed_root: Path | None = None,
) -> tuple[Any, int]:
    """Safely load and slice an audio segment as mono float32 at ``target_sr`` Hz.

    Validates ``audio_path`` against path traversal and ``allowed_root`` escapes,
    verifies that the target is a regular file, seeks directly to ``offset_s``
    via ``soundfile.SoundFile`` when available (falling back to ``librosa``),
    downmixes to mono, sanitizes non-finite values before and after anti-aliased
    resampling to ``target_sr``, and peak-normalizes only when absolute amplitude
    exceeds ``1.0``.

    Returns:
        Tuple ``(waveform_float32_1d, target_sr)``.
    """
    _validate_non_negative_float(offset_s, "offset_s")
    if duration_s is not None:
        _validate_positive_float(duration_s, "duration_s")
    _validate_positive_int(target_sr, "target_sr")

    resolved_path = validate_safe_audio_path(str(audio_path), allowed_root=allowed_root)
    st = resolved_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Audio path must be a regular file: {resolved_path}")

    try:
        np = importlib.import_module("numpy")
    except ImportError as exc:
        raise RuntimeError("Audio loading requires 'numpy'.") from exc

    wav: Any = None
    native_sr: int = target_sr
    soundfile_err: Exception | None = None

    try:
        sf = importlib.import_module("soundfile")
    except ImportError as exc:
        sf = None
        soundfile_err = exc

    if sf is not None:
        try:
            with sf.SoundFile(str(resolved_path), mode="r") as snd:
                native_sr = int(snd.samplerate)
                if native_sr <= 0:
                    raise RuntimeError(f"Invalid audio sample rate {native_sr} in {resolved_path}")
                total_frames = int(len(snd))
                start_frame = round(offset_s * native_sr)
                if total_frames > 0 and start_frame >= total_frames:
                    raise _AudioOffsetOutOfRangeError(
                        f"offset_s={offset_s} (frame {start_frame}) is beyond audio length "
                        f"({total_frames} frames at {native_sr} Hz) for {resolved_path}"
                    )
                if start_frame > 0:
                    snd.seek(start_frame)
                if duration_s is not None:
                    frames_to_read = max(1, round(duration_s * native_sr))
                    wav = snd.read(frames=frames_to_read, dtype="float32", always_2d=False)
                else:
                    wav = snd.read(dtype="float32", always_2d=False)
        except _AudioOffsetOutOfRangeError:
            raise
        except Exception as exc:  # noqa: BLE001 - codec/stream fallback to librosa
            soundfile_err = exc
            wav = None

    if wav is None:
        try:
            librosa = importlib.import_module("librosa")
        except ImportError as exc:
            raise RuntimeError("Audio loading requires 'soundfile' or 'librosa'.") from (
                soundfile_err or exc
            )
        wav, loaded_sr = librosa.load(
            str(resolved_path),
            sr=target_sr,
            mono=True,
            offset=offset_s,
            duration=duration_s,
            dtype=np.float32,
        )
        native_sr = int(loaded_sr)

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1, dtype=np.float32)

    if wav.size == 0:
        raise ValueError(f"Loaded empty audio slice from {resolved_path}")

    # Sanitize non-finite samples BEFORE resampling so NaN/Inf cannot poison FIR filters.
    if not bool(np.all(np.isfinite(wav))):
        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

    if native_sr != target_sr:
        wav = _resample_waveform(wav, native_sr, target_sr)
        if not bool(np.all(np.isfinite(wav))):
            wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

    peak = float(np.max(np.abs(wav)))
    if peak > 1.0:
        wav = wav / peak

    wav = np.ascontiguousarray(wav, dtype=np.float32)
    return wav, target_sr


def _sanitize_lang_tag(raw_lang: str | None) -> LangTag:
    if raw_lang is None:
        return "none"
    cleaned = raw_lang.strip().lower()
    if cleaned in _VALID_LANG_TAGS:
        return cast(LangTag, cleaned)
    return "none"


def manifest_entries_to_eval_segments(
    entries: Sequence[AudioManifestEntry],
    *,
    allowed_root: Path | None = None,
) -> list[AudioSegmentSpec]:
    """Convert validated ``AudioManifestEntry`` objects into ``AudioSegmentSpec`` items.

    - Enforces ``validate_safe_audio_path`` (including ``allowed_root`` containment).
    - Sanitizes ``WordSpan.lang`` to valid ``LangTag`` values (defaulting unknown/missing
      tags to ``"none"``) and forces ``cs_active=False`` whenever ``lang`` is ``"none"``
      or ``"other"`` so downstream evaluation and JSONL reloading never fail on noisy
      annotations.
    """
    segments: list[AudioSegmentSpec] = []
    for entry in entries:
        safe_path = validate_safe_audio_path(entry.audio_path, allowed_root=allowed_root)
        eval_words: list[EvalWord] = []
        for span in entry.words:
            lang_tag = _sanitize_lang_tag(span.lang)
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
        speaker_id = first_speaker or None
        segments.append(
            AudioSegmentSpec(
                sample_id=entry.id,
                audio_path=safe_path,
                offset_s=float(entry.audio_offset_s),
                duration_s=float(entry.duration_s),
                sample_rate_hz=entry.sample_rate_hz,
                ref_text=entry.text,
                speaker_id=speaker_id,
                dataset=entry.dataset,
                words=tuple(eval_words),
            )
        )
    return segments


def shard_segments_balanced(
    segments: Sequence[AudioSegmentSpec],
    num_shards: int,
) -> list[list[tuple[int, AudioSegmentSpec]]]:
    """Distribute segments across ``num_shards`` using Longest Processing Time (LPT) scheduling.

    Sorts segments deterministically by ``(-duration_s, original_index)`` and greedily
    assigns each segment to the shard with the smallest accumulated duration (tie-breaking
    by lowest shard index). Each shard entry preserves ``(original_index, segment)`` so
    merged predictions always restore exact original manifest order.

    Returns:
        List of length ``num_shards``, where each element is a list of
        ``(original_index, AudioSegmentSpec)`` pairs. When ``num_shards > len(segments)``,
        trailing shards are empty lists.
    """
    _validate_positive_int(num_shards, "num_shards")

    shards: list[list[tuple[int, AudioSegmentSpec]]] = [[] for _ in range(num_shards)]
    if not segments:
        return shards

    indexed = sorted(
        enumerate(segments),
        key=lambda item: (-item[1].duration_s, item[0]),
    )
    heap: list[tuple[float, int]] = [(0.0, shard_idx) for shard_idx in range(num_shards)]
    heapq.heapify(heap)

    for orig_idx, seg in indexed:
        acc_duration, shard_idx = heapq.heappop(heap)
        shards[shard_idx].append((orig_idx, seg))
        heapq.heappush(heap, (acc_duration + seg.duration_s, shard_idx))

    return shards


def detect_devices() -> list[str]:
    """Auto-detect available CUDA devices, falling back to ``['cpu']``."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return ["cpu"]

    cuda = getattr(torch, "cuda", None)
    if cuda is not None and bool(cuda.is_available()):
        count = int(cuda.device_count())
        if count > 0:
            return [f"cuda:{idx}" for idx in range(count)]
    return ["cpu"]


class Qwen3ASRBackend:
    """Lazy-loading inference backend for ``qwen_asr.Qwen3ASRModel``."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        batch_size: int = 16,
        max_new_tokens: int = 512,
        language: str | None = None,
        context: str = "",
        audio_root: Path | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        _validate_positive_int(batch_size, "batch_size")
        _validate_positive_int(max_new_tokens, "max_new_tokens")

        self._model_id = model_id.strip()
        self._device = device.strip()
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens
        self._language = _normalize_qwen3_asr_language(language)
        self._context = context
        self._audio_root = audio_root
        self._model: Any = None
        self._torch: Any = None
        self._supported_languages: frozenset[str] | None = None

    @property
    def model_id(self) -> str:
        """Model identifier or checkpoint path."""
        return self._model_id

    @property
    def backend_name(self) -> str:
        """Backend identifier string."""
        return "qwen3_asr"

    def load(self) -> None:
        """Lazily load ``Qwen3ASRModel`` onto the configured device."""
        if self._model is not None:
            return

        torch = importlib.import_module("torch")
        qwen_asr = importlib.import_module("qwen_asr")
        model_cls = qwen_asr.Qwen3ASRModel

        is_cuda = self._device.startswith("cuda")
        _configure_cuda_device(torch, self._device)
        dtype = torch.bfloat16 if is_cuda else torch.float32

        common_kwargs: dict[str, Any] = {
            "max_inference_batch_size": self._batch_size,
            "max_new_tokens": self._max_new_tokens,
        }
        if is_cuda:
            common_kwargs["device_map"] = {"": self._device}

        try:
            model = model_cls.from_pretrained(
                self._model_id,
                dtype=dtype,
                **common_kwargs,
            )
        except TypeError:
            model = model_cls.from_pretrained(
                self._model_id,
                torch_dtype=dtype,
                **common_kwargs,
            )

        self._torch = torch
        self._model = model
        langs = _extract_model_supported_languages(model)
        _register_qwen3_asr_supported_languages(langs or ["Kazakh"])
        self._supported_languages = frozenset(lang.lower() for lang in langs) if langs else None

    def unload(self) -> None:
        """Release model references and free cached CUDA VRAM."""
        torch_mod = self._torch
        self._model = None
        self._supported_languages = None
        self._torch = None
        _release_cuda_cache(torch_mod)

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        """Transcribe ``segments`` via ``Qwen3ASRModel.transcribe``."""
        if not segments:
            return []

        self.load()
        eff_lang = self._language
        if (
            eff_lang is not None
            and self._supported_languages is not None
            and eff_lang.lower() not in self._supported_languages
        ):
            logger.warning("qwen3_asr_backend_unsupported_language_fallback_auto_lid")
            eff_lang = None

        outputs: list[tuple[str, str]] = []
        for start in range(0, len(segments), self._batch_size):
            chunk = segments[start : start + self._batch_size]
            audio_inputs = [
                load_audio_segment(
                    seg.audio_path,
                    offset_s=seg.offset_s,
                    duration_s=seg.duration_s,
                    target_sr=TARGET_SAMPLE_RATE_HZ,
                    allowed_root=self._audio_root,
                )
                for seg in chunk
            ]
            with self._torch.inference_mode():
                try:
                    results = self._model.transcribe(
                        audio=audio_inputs,
                        context=self._context,
                        language=eff_lang,
                    )
                except ValueError as exc:
                    if eff_lang is not None and "unsupported language" in str(exc).lower():
                        logger.warning("qwen3_asr_backend_language_rejected_retry_auto_lid")
                        eff_lang = None
                        results = self._model.transcribe(
                            audio=audio_inputs,
                            context=self._context,
                            language=None,
                        )
                    else:
                        raise
            if len(results) != len(chunk):
                raise RuntimeError(
                    f"Qwen3ASRModel returned {len(results)} results for batch of {len(chunk)}."
                )
            for item in results:
                text_val = getattr(item, "text", "")
                lang_val = getattr(item, "language", "")
                outputs.append((str(text_val or "").strip(), str(lang_val or "").strip()))
        return outputs


class WhisperBackend:
    """Lazy-loading inference backend for HuggingFace Whisper ``SpeechSeq2Seq`` models."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        batch_size: int = 16,
        max_new_tokens: int = 440,
        language: str | None = None,
        audio_root: Path | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        _validate_positive_int(batch_size, "batch_size")
        _validate_positive_int(max_new_tokens, "max_new_tokens")

        self._model_id = model_id.strip()
        self._device = device.strip()
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens
        self._language = language
        self._audio_root = audio_root
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._dtype: Any = None
        self._max_target_positions: int = _WHISPER_DEFAULT_MAX_TARGET_POSITIONS
        self._effective_max_new_tokens: int = max_new_tokens

    @property
    def model_id(self) -> str:
        """Model identifier or checkpoint path."""
        return self._model_id

    @property
    def backend_name(self) -> str:
        """Backend identifier string."""
        return "whisper"

    def load(self) -> None:
        """Lazily load Whisper model and processor onto the configured device."""
        if self._model is not None:
            return

        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")

        is_cuda = self._device.startswith("cuda")
        _configure_cuda_device(torch, self._device)
        dtype = torch.bfloat16 if is_cuda else torch.float32

        try:
            model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
                self._model_id,
                dtype=dtype,
            )
        except TypeError:
            model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
                self._model_id,
                torch_dtype=dtype,
            )

        model = model.to(self._device)
        model.eval()

        # Clear stale forced_decoder_ids so language/task generate kwargs take effect cleanly.
        model_config = getattr(model, "config", None)
        if model_config is not None:
            model_config.forced_decoder_ids = None
        gen_config = getattr(model, "generation_config", None)
        if gen_config is not None:
            gen_config.forced_decoder_ids = None

        processor = transformers.AutoProcessor.from_pretrained(self._model_id)

        max_target_pos = int(
            getattr(
                model_config,
                "max_target_positions",
                _WHISPER_DEFAULT_MAX_TARGET_POSITIONS,
            )
        )
        safe_limit = max(1, max_target_pos - _WHISPER_PROMPT_HEADROOM)
        if self._max_new_tokens > safe_limit:
            logger.warning(
                "Clamping Whisper max_new_tokens from %d to %d (max_target_positions=%d).",
                self._max_new_tokens,
                safe_limit,
                max_target_pos,
            )
            self._effective_max_new_tokens = safe_limit
        else:
            self._effective_max_new_tokens = self._max_new_tokens

        self._max_target_positions = max_target_pos
        self._torch = torch
        self._dtype = dtype
        self._model = model
        self._processor = processor

    def unload(self) -> None:
        """Release Whisper model/processor references and free cached CUDA VRAM."""
        torch_mod = self._torch
        self._model = None
        self._processor = None
        self._dtype = None
        self._torch = None
        _release_cuda_cache(torch_mod)

    def _extract_predicted_languages(self, generated_ids: Any, batch_len: int) -> list[str]:
        if self._language is not None:
            return [self._language] * batch_len
        try:
            prefix_tokens = self._processor.batch_decode(
                generated_ids[:, :4],
                skip_special_tokens=False,
            )
        except Exception:  # noqa: BLE001 - language metadata is best-effort
            return [""] * batch_len

        langs: list[str] = []
        for prefix in prefix_tokens:
            found = ""
            for match in _WHISPER_SPECIAL_TOKEN_RE.finditer(str(prefix)):
                code = match.group(1)
                if code not in _WHISPER_NON_LANG_TOKENS:
                    found = code
                    break
            langs.append(found)
        return langs

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        """Transcribe ``segments`` via Whisper ``generate`` + ``batch_decode``."""
        if not segments:
            return []

        self.load()
        outputs: list[tuple[str, str]] = []
        max_chunk_samples = int(WHISPER_CHUNK_LIMIT_S * TARGET_SAMPLE_RATE_HZ)

        for start in range(0, len(segments), self._batch_size):
            chunk = segments[start : start + self._batch_size]
            audio_arrays: list[Any] = []
            for seg in chunk:
                wav, _ = load_audio_segment(
                    seg.audio_path,
                    offset_s=seg.offset_s,
                    duration_s=seg.duration_s,
                    target_sr=TARGET_SAMPLE_RATE_HZ,
                    allowed_root=self._audio_root,
                )
                audio_arrays.append(wav)

            is_long_form = any(len(wav) > max_chunk_samples for wav in audio_arrays)
            if is_long_form:
                logger.warning(
                    "Whisper batch contains waveform > %.1fs; using long-form decoding "
                    "(padding='longest', truncation=False, return_timestamps=True).",
                    WHISPER_CHUNK_LIMIT_S,
                )
                inputs = self._processor(
                    audio_arrays,
                    sampling_rate=TARGET_SAMPLE_RATE_HZ,
                    return_tensors="pt",
                    padding="longest",
                    truncation=False,
                    return_attention_mask=True,
                )
                long_form_limit = max(
                    1,
                    self._max_target_positions // 2 - _WHISPER_PROMPT_HEADROOM,
                )
                effective_tokens = min(self._effective_max_new_tokens, long_form_limit)
            else:
                inputs = self._processor(
                    audio_arrays,
                    sampling_rate=TARGET_SAMPLE_RATE_HZ,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    return_attention_mask=True,
                )
                effective_tokens = self._effective_max_new_tokens

            input_features = inputs.input_features.to(device=self._device, dtype=self._dtype)

            generate_kwargs: dict[str, Any] = {
                "task": "transcribe",
                "max_new_tokens": effective_tokens,
            }
            if self._language is not None:
                generate_kwargs["language"] = self._language
            if is_long_form:
                generate_kwargs["return_timestamps"] = True

            attn_mask = (
                inputs.get("attention_mask")
                if hasattr(inputs, "get")
                else getattr(inputs, "attention_mask", None)
            )
            if attn_mask is not None:
                generate_kwargs["attention_mask"] = attn_mask.to(device=self._device)

            with self._torch.inference_mode():
                generated_ids = self._model.generate(input_features, **generate_kwargs)

            texts = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
            if len(texts) != len(chunk):
                raise RuntimeError(
                    f"Whisper returned {len(texts)} transcripts for batch of {len(chunk)}."
                )
            pred_langs = self._extract_predicted_languages(generated_ids, len(chunk))
            for text_val, lang_val in zip(texts, pred_langs, strict=True):
                outputs.append((str(text_val or "").strip(), lang_val))
        return outputs


class QuraqSALMBackend:
    """Lazy-loading inference backend for ``Quraq-SALM`` (Whisper + Qwen3.5) checkpoints."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        batch_size: int = 8,
        max_new_tokens: int = 256,
        context: str = "",
        audio_root: Path | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        _validate_positive_int(batch_size, "batch_size")
        _validate_positive_int(max_new_tokens, "max_new_tokens")

        self._model_id = model_id.strip()
        self._device = device.strip()
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens
        self._context = context
        self._audio_root = audio_root
        self._runtime: Any = None
        self._torch: Any = None

    @property
    def model_id(self) -> str:
        """Model checkpoint directory."""
        return self._model_id

    @property
    def backend_name(self) -> str:
        """Backend identifier string."""
        return "salm"

    def load(self) -> None:
        """Lazily load a ``QuraqSALMRuntime`` checkpoint onto the configured device."""
        if self._runtime is not None:
            return
        torch = importlib.import_module("torch")
        salm_mod = importlib.import_module("quraq.training.salm_model")
        is_cuda = self._device.startswith("cuda")
        _configure_cuda_device(torch, self._device)
        dtype = torch.bfloat16 if is_cuda else torch.float32
        self._runtime = salm_mod.QuraqSALMRuntime.from_pretrained(
            self._model_id,
            device=self._device,
            dtype=dtype,
            is_trainable=False,
        )
        self._runtime.eval()
        self._torch = torch

    def unload(self) -> None:
        """Release SALM runtime references and free cached CUDA VRAM."""
        torch_mod = self._torch
        self._runtime = None
        self._torch = None
        _release_cuda_cache(torch_mod)

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        """Transcribe ``segments`` via ``QuraqSALMRuntime.generate_batch``."""
        if not segments:
            return []
        self.load()
        outputs: list[tuple[str, str]] = []
        for start in range(0, len(segments), self._batch_size):
            chunk = segments[start : start + self._batch_size]
            waveforms = [
                load_audio_segment(
                    seg.audio_path,
                    offset_s=seg.offset_s,
                    duration_s=seg.duration_s,
                    target_sr=TARGET_SAMPLE_RATE_HZ,
                    allowed_root=self._audio_root,
                )[0]
                for seg in chunk
            ]
            with self._torch.inference_mode():
                texts = self._runtime.generate_batch(
                    waveforms,
                    sample_rate=TARGET_SAMPLE_RATE_HZ,
                    max_new_tokens=self._max_new_tokens,
                    context=self._context,
                )
            if len(texts) != len(chunk):
                raise RuntimeError(
                    f"QuraqSALMRuntime returned {len(texts)} transcripts for batch of {len(chunk)}."
                )
            for text_val in texts:
                outputs.append((str(text_val or "").strip(), ""))
        return outputs


class QuraqStreamBackend:
    """Lazy-loading inference backend for ``Quraq-Stream-0.6B`` (Parakeet CTC) checkpoints."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        batch_size: int = 16,
        audio_root: Path | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        _validate_positive_int(batch_size, "batch_size")

        self._model_id = model_id.strip()
        self._device = device.strip()
        self._batch_size = batch_size
        self._audio_root = audio_root
        self._runtime: Any = None
        self._torch: Any = None

    @property
    def model_id(self) -> str:
        """Model checkpoint directory."""
        return self._model_id

    @property
    def backend_name(self) -> str:
        """Backend identifier string."""
        return "stream"

    def load(self) -> None:
        """Lazily load a ``QuraqStreamModelRuntime`` checkpoint onto the configured device."""
        if self._runtime is not None:
            return
        torch = importlib.import_module("torch")
        stream_mod = importlib.import_module("quraq.training.stream_trainer")
        is_cuda = self._device.startswith("cuda")
        _configure_cuda_device(torch, self._device)
        dtype = torch.bfloat16 if is_cuda else torch.float32
        self._runtime = stream_mod.QuraqStreamModelRuntime.from_pretrained(
            self._model_id,
            device=self._device,
            dtype=dtype,
        )
        self._torch = torch

    def unload(self) -> None:
        """Release Quraq-Stream runtime references and free cached CUDA VRAM."""
        torch_mod = self._torch
        self._runtime = None
        self._torch = None
        _release_cuda_cache(torch_mod)

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        """Transcribe ``segments`` via ``QuraqStreamModelRuntime.transcribe_batch``."""
        if not segments:
            return []
        self.load()
        outputs: list[tuple[str, str]] = []
        for start in range(0, len(segments), self._batch_size):
            chunk = segments[start : start + self._batch_size]
            waveforms = [
                load_audio_segment(
                    seg.audio_path,
                    offset_s=seg.offset_s,
                    duration_s=seg.duration_s,
                    target_sr=TARGET_SAMPLE_RATE_HZ,
                    allowed_root=self._audio_root,
                )[0]
                for seg in chunk
            ]
            with self._torch.inference_mode():
                texts = self._runtime.transcribe_batch(
                    waveforms,
                    sample_rate=TARGET_SAMPLE_RATE_HZ,
                )
            if len(texts) != len(chunk):
                raise RuntimeError(
                    f"QuraqStreamModelRuntime returned {len(texts)} transcripts "
                    f"for batch of {len(chunk)}."
                )
            for text_val in texts:
                outputs.append((str(text_val or "").strip(), ""))
        return outputs


def _create_builtin_backend(
    backend: BackendName,
    *,
    model_id: str,
    device: str,
    batch_size: int,
    max_new_tokens: int,
    language: str | None,
    context: str,
    audio_root: Path,
) -> Qwen3ASRBackend | WhisperBackend | QuraqSALMBackend | QuraqStreamBackend:
    if backend == "qwen3_asr":
        return Qwen3ASRBackend(
            model_id=model_id,
            device=device,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            language=language,
            context=context,
            audio_root=audio_root,
        )
    if backend == "whisper":
        return WhisperBackend(
            model_id=model_id,
            device=device,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            language=language,
            audio_root=audio_root,
        )
    if backend == "salm":
        return QuraqSALMBackend(
            model_id=model_id,
            device=device,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            context=context,
            audio_root=audio_root,
        )
    if backend == "stream":
        return QuraqStreamBackend(
            model_id=model_id,
            device=device,
            batch_size=batch_size,
            audio_root=audio_root,
        )
    raise ValueError(f"Unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}")


def _run_shard_with_backend(
    asr_backend: ASRBackend,
    shard: Sequence[tuple[int, AudioSegmentSpec]],
    *,
    batch_size: int,
) -> tuple[list[tuple[int, str, str]], float]:
    """Run batched inference over a single shard and return ``(predictions, wall_time_s)``."""
    results: list[tuple[int, str, str]] = []
    t_start = time.perf_counter()
    for start in range(0, len(shard), batch_size):
        batch = shard[start : start + batch_size]
        batch_specs = [seg for _, seg in batch]
        batch_preds = asr_backend.transcribe_batch(batch_specs)
        if len(batch_preds) != len(batch_specs):
            raise RuntimeError(
                f"Backend {asr_backend.backend_name!r} returned {len(batch_preds)} predictions "
                f"for batch of size {len(batch_specs)}."
            )
        for (orig_idx, _), (hyp_text, pred_lang) in zip(batch, batch_preds, strict=True):
            results.append((orig_idx, str(hyp_text), str(pred_lang)))
    wall_time_s = time.perf_counter() - t_start
    return results, wall_time_s


@dataclass(frozen=True, slots=True)
class _WorkerTask:
    """Picklable payload for spawned multi-GPU worker processes."""

    worker_idx: int
    device: str
    backend: BackendName
    model_id: str
    batch_size: int
    max_new_tokens: int
    language: str | None
    context: str
    audio_root: Path
    shard: tuple[tuple[int, AudioSegmentSpec], ...]


def _gpu_worker_main(task: _WorkerTask, result_queue: Any) -> None:
    """Module-level worker entrypoint for ``multiprocessing`` spawn contexts."""
    try:
        asr_backend = _create_builtin_backend(
            task.backend,
            model_id=task.model_id,
            device=task.device,
            batch_size=task.batch_size,
            max_new_tokens=task.max_new_tokens,
            language=task.language,
            context=task.context,
            audio_root=task.audio_root,
        )
        asr_backend.load()
        preds, wall_s = _run_shard_with_backend(
            asr_backend,
            task.shard,
            batch_size=task.batch_size,
        )
        result_queue.put(("ok", task.worker_idx, preds, wall_s))
    except Exception as exc:  # noqa: BLE001 - propagate worker failure to parent
        result_queue.put(
            (
                "error",
                task.worker_idx,
                task.device,
                type(exc).__name__,
                str(exc),
                traceback.format_exc(),
            )
        )


def _terminate_processes(processes: Sequence[Any]) -> None:
    """Terminate live worker processes, escalating to ``kill()`` if still alive."""
    for proc in processes:
        if proc.is_alive():
            proc.terminate()
    for proc in processes:
        proc.join(timeout=5.0)
    for proc in processes:
        if proc.is_alive():
            kill_fn = getattr(proc, "kill", None)
            if callable(kill_fn):
                kill_fn()
    for proc in processes:
        if proc.is_alive():
            proc.join(timeout=5.0)


def _run_multi_gpu_spawn(
    *,
    active_devices: Sequence[str],
    active_shards: Sequence[list[tuple[int, AudioSegmentSpec]]],
    backend: BackendName,
    model_id: str,
    batch_size: int,
    max_new_tokens: int,
    language: str | None,
    context: str,
    audio_root: Path,
) -> tuple[list[tuple[int, str, str]], float]:
    """Spawn one process per GPU device and collect all shard predictions."""
    ctx = multiprocessing.get_context("spawn")
    result_queue: Any = ctx.Queue()
    processes: list[Any] = []
    aborted = False

    try:
        for worker_idx, (device, shard) in enumerate(
            zip(active_devices, active_shards, strict=True)
        ):
            task = _WorkerTask(
                worker_idx=worker_idx,
                device=device,
                backend=backend,
                model_id=model_id,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                language=language,
                context=context,
                audio_root=audio_root,
                shard=tuple(shard),
            )
            proc = ctx.Process(target=_gpu_worker_main, args=(task, result_queue))
            proc.start()
            processes.append(proc)

        received: dict[int, tuple[list[tuple[int, str, str]], float]] = {}
        while len(received) < len(processes):
            try:
                msg = result_queue.get(timeout=0.25)
            except queue.Empty:
                for idx, proc in enumerate(processes):
                    if idx not in received and not proc.is_alive():
                        # Bounded wait allows a finishing worker's queue feeder thread to flush.
                        try:
                            msg = result_queue.get(timeout=1.0)
                        except queue.Empty:
                            raise RuntimeError(
                                f"GPU worker {idx} ({active_devices[idx]}) exited unexpectedly "
                                f"with exit code {proc.exitcode}."
                            ) from None
                        break
                else:
                    continue

            status = msg[0]
            if status == "error":
                _, worker_idx, device, err_type, err_msg, tb_str = msg
                raise RuntimeError(
                    f"GPU worker {worker_idx} ({device}) failed with {err_type}: {err_msg}\n"
                    f"{tb_str}"
                )
            _, worker_idx, preds, worker_wall_s = msg
            received[int(worker_idx)] = (preds, float(worker_wall_s))

        for proc in processes:
            proc.join()
    except BaseException:
        aborted = True
        _terminate_processes(processes)
        raise
    finally:
        if aborted:
            cancel_fn = getattr(result_queue, "cancel_join_thread", None)
            if callable(cancel_fn):
                cancel_fn()
            result_queue.close()
        else:
            result_queue.close()
            result_queue.join_thread()

    merged: list[tuple[int, str, str]] = []
    max_wall_s = 0.0
    for worker_idx in range(len(processes)):
        preds, worker_wall_s = received[worker_idx]
        merged.extend(preds)
        max_wall_s = max(max_wall_s, _finite_or_zero(worker_wall_s))

    return merged, max_wall_s


def _check_manifest_speaker_leakage(
    train_speakers: set[str],
    entries: Sequence[AudioManifestEntry],
) -> None:
    """Enforce speaker disjointness across utterance and word-level speakers before inference."""
    probe_samples: list[EvalSample] = []
    for entry in entries:
        entry_speakers: set[str] = set()
        for spk in entry.speakers:
            entry_speakers.add(spk)
        for word in entry.words:
            if word.speaker is not None:
                entry_speakers.add(word.speaker)
        for spk in sorted(entry_speakers):
            probe_samples.append(
                EvalSample(
                    sample_id=entry.id,
                    ref_text="",
                    hyp_text="",
                    speaker_id=spk,
                )
            )
    overlap = check_speaker_disjoint(train_speakers, probe_samples)
    if overlap:
        leaked = ", ".join(sorted(overlap))
        raise ValueError(
            f"Speaker leakage detected between train and eval ({len(overlap)} speakers): {leaked}"
        )


def _format_benchmark_markdown(
    eval_report: EvalReport,
    *,
    title: str,
    model_id: str,
    backend: str,
    manifest_path: str,
    total_audio_s: float,
    wall_time_s: float,
    rtfx: float,
    devices: Sequence[str],
) -> str:
    base_md = format_markdown_report(eval_report, title=title)
    safe_model = _escape_md_inline(model_id)
    safe_backend = _escape_md_inline(backend)
    safe_manifest = _escape_md_inline(manifest_path)
    safe_devices = _escape_md_inline(", ".join(devices))

    meta_lines = [
        "",
        "### Benchmark Metadata",
        "",
        f"- **Model:** `{safe_model}` (`{safe_backend}`)",
        f"- **Manifest:** `{safe_manifest}`",
        f"- **Devices ({len(devices)}):** `{safe_devices}`",
        (
            f"- **Audio Duration:** `{_fmt_metric(total_audio_s, 's')}` | "
            f"**Wall Time:** `{_fmt_metric(wall_time_s, 's')}` | "
            f"**RTFx:** `{_fmt_metric(rtfx, 'x')}`"
        ),
    ]
    return base_md + "\n" + "\n".join(meta_lines) + "\n"


def evaluate_manifest_multi_gpu(
    manifest_path: Path | str,
    *,
    backend: BackendName = "qwen3_asr",
    model_id: str,
    output_dir: Path | str,
    devices: Sequence[str] | None = None,
    batch_size: int = 16,
    max_new_tokens: int = 512,
    language: str | None = None,
    context: str = "",
    audio_root: Path | str | None = None,
    train_speakers: set[str] | None = None,
    fail_on_speaker_leak: bool = True,
    max_samples: int | None = None,
    title: str | None = None,
    backend_factory: Callable[[str], ASRBackend] | None = None,
) -> BenchmarkSummary:
    """Evaluate an ASR model on a Quraq JSONL manifest across one or more GPUs.

    Enforces speaker-disjoint validation before any model loading or inference,
    shards segments across devices via duration-balanced LPT scheduling, preserves
    exact original manifest ordering, computes full Strict + Script-Agnostic
    Quraq metrics, and atomically writes ``predictions.jsonl``, ``report.json``,
    and ``report.md`` into ``output_dir``.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
        )
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(max_new_tokens, "max_new_tokens")
    if max_samples is not None:
        _validate_positive_int(max_samples, "max_samples")

    resolved_devices: list[str]
    if devices is not None:
        if len(devices) == 0:
            raise ValueError("devices must not be empty when explicitly specified")
        resolved_devices = []
        for idx, dev in enumerate(devices):
            if not isinstance(dev, str) or not dev.strip():
                raise ValueError(f"devices[{idx}] must be a non-empty string, got {dev!r}")
            resolved_devices.append(dev.strip())
    else:
        resolved_devices = detect_devices()

    manifest_file = Path(manifest_path)
    manifest_st = manifest_file.stat()
    if not stat.S_ISREG(manifest_st.st_mode):
        raise ValueError(f"Manifest path must be a regular file: {manifest_file}")

    resolved_audio_root = (
        Path(audio_root).resolve() if audio_root is not None else manifest_file.parent.resolve()
    )
    entry_iter = read_manifest_jsonl(manifest_file, allowed_root=resolved_audio_root)
    entries = (
        list(itertools.islice(entry_iter, max_samples))
        if max_samples is not None
        else list(entry_iter)
    )
    if not entries:
        raise ValueError(f"Manifest {manifest_file} contains no entries to evaluate.")

    if train_speakers is not None and fail_on_speaker_leak:
        _check_manifest_speaker_leakage(train_speakers, entries)

    out_dir = Path(output_dir)
    if out_dir.is_symlink():
        raise ValueError(f"Refusing to write to symlinked output directory: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {out_dir}")
    if out_dir.exists():
        for fname in ("predictions.jsonl", "report.json", "report.md"):
            if (out_dir / fname).is_symlink():
                raise ValueError(f"Refusing to overwrite symlink target: {out_dir / fname}")

    segments = manifest_entries_to_eval_segments(entries, allowed_root=resolved_audio_root)
    shards = shard_segments_balanced(segments, num_shards=len(resolved_devices))

    active_devices: list[str] = []
    active_shards: list[list[tuple[int, AudioSegmentSpec]]] = []
    for dev, shard in zip(resolved_devices, shards, strict=True):
        if shard:
            active_devices.append(dev)
            active_shards.append(shard)

    if backend_factory is None and len(active_devices) > 1:
        raw_predictions, wall_time_s = _run_multi_gpu_spawn(
            active_devices=active_devices,
            active_shards=active_shards,
            backend=backend,
            model_id=model_id.strip(),
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            language=language,
            context=context,
            audio_root=resolved_audio_root,
        )
    else:
        raw_predictions = []
        wall_time_s = 0.0
        for dev, shard in zip(active_devices, active_shards, strict=True):
            if backend_factory is not None:
                asr_backend = backend_factory(dev)
            else:
                builtin = _create_builtin_backend(
                    backend,
                    model_id=model_id.strip(),
                    device=dev,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    language=language,
                    context=context,
                    audio_root=resolved_audio_root,
                )
                builtin.load()
                asr_backend = builtin
            shard_preds, shard_wall_s = _run_shard_with_backend(
                asr_backend,
                shard,
                batch_size=batch_size,
            )
            raw_predictions.extend(shard_preds)
            wall_time_s += shard_wall_s

    ordered_preds: list[tuple[str, str] | None] = [None] * len(segments)
    for orig_idx, hyp_text, pred_lang in raw_predictions:
        if orig_idx < 0 or orig_idx >= len(segments):
            raise RuntimeError(f"Out-of-range prediction index {orig_idx}")
        if ordered_preds[orig_idx] is not None:
            raise RuntimeError(f"Duplicate prediction received for sample index {orig_idx}")
        ordered_preds[orig_idx] = (hyp_text, pred_lang)

    records: list[PredictionRecord] = []
    eval_samples: list[EvalSample] = []
    for seg, pred in zip(segments, ordered_preds, strict=True):
        if pred is None:
            raise RuntimeError(f"Missing prediction for sample {seg.sample_id!r}")
        hyp_text, pred_lang = pred
        rec = PredictionRecord(
            sample_id=seg.sample_id,
            ref_text=seg.ref_text,
            hyp_text=hyp_text,
            duration_s=seg.duration_s,
            pred_language=pred_lang,
            speaker_id=seg.speaker_id,
            dataset=seg.dataset,
            words=seg.words,
        )
        records.append(rec)
        eval_samples.append(rec.to_eval_sample())

    eval_report = evaluate_samples(eval_samples)
    total_audio_s = _finite_or_zero(sum(seg.duration_s for seg in segments))
    wall_time_s = _finite_or_zero(wall_time_s)
    rtfx = _finite_or_zero(total_audio_s / wall_time_s) if wall_time_s > 0.0 else 0.0

    if out_dir.is_symlink():
        raise ValueError(f"Refusing to write to symlinked output directory: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.is_symlink():
        raise ValueError(f"Refusing to write to symlinked output directory: {out_dir}")

    predictions_path = out_dir / "predictions.jsonl"
    predictions_text = "".join(
        json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False) + "\n" for rec in records
    )
    _atomic_write_text(predictions_path, predictions_text)

    report_json_path = out_dir / "report.json"
    report_payload = report_to_dict(eval_report)
    report_payload["benchmark"] = {
        "model_id": model_id.strip(),
        "backend": backend,
        "manifest_path": str(manifest_file),
        "num_samples": len(segments),
        "total_audio_s": round(total_audio_s, 4),
        "wall_time_s": round(wall_time_s, 6),
        "rtfx": round(rtfx, 4),
        "num_devices": len(active_devices),
        "devices": list(active_devices),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "language": language,
    }
    _atomic_write_text(
        report_json_path,
        json.dumps(report_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )

    report_title = title or f"Quraq Benchmark — {model_id.strip()} ({manifest_file.stem})"
    report_md_path = out_dir / "report.md"
    report_md = _format_benchmark_markdown(
        eval_report,
        title=report_title,
        model_id=model_id.strip(),
        backend=backend,
        manifest_path=str(manifest_file),
        total_audio_s=total_audio_s,
        wall_time_s=wall_time_s,
        rtfx=rtfx,
        devices=active_devices,
    )
    _atomic_write_text(report_md_path, report_md)

    return BenchmarkSummary(
        model_id=model_id.strip(),
        backend=backend,
        manifest_path=str(manifest_file),
        num_samples=len(segments),
        total_audio_s=total_audio_s,
        wall_time_s=wall_time_s,
        rtfx=rtfx,
        num_devices=len(active_devices),
        eval_report=eval_report,
        predictions_path=str(predictions_path),
        report_json_path=str(report_json_path),
        report_md_path=str(report_md_path),
    )


def format_benchmark_leaderboard(summaries: Sequence[BenchmarkSummary]) -> str:
    """Render a multi-suite Markdown benchmark leaderboard table."""
    lines = [
        (
            "| Model | Backend | Suite | Samples | WER (Strict) | WER (SA) | "
            "MS-WER | SP-WER (±1) | IW-WER (Strict) | Script Acc | P&C F1 | RTFx |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        report = summary.eval_report
        suite_raw = Path(summary.manifest_path).stem or summary.manifest_path
        safe_model = _escape_md_cell(summary.model_id)
        safe_backend = _escape_md_cell(summary.backend)
        safe_suite = _escape_md_cell(suite_raw)
        lines.append(
            f"| **{safe_model}** "
            f"| {safe_backend} "
            f"| {safe_suite} "
            f"| {summary.num_samples} "
            f"| {_fmt_pct(report.strict.wer)} "
            f"| {_fmt_pct(report.script_agnostic.wer)} "
            f"| {_fmt_pct(report.strict.ms_wer)} "
            f"| {_fmt_pct(report.strict.sp_wer_w1)} "
            f"| {_fmt_pct(report.strict.iw_wer)} "
            f"| {_fmt_pct(report.script_accuracy)} "
            f"| {_fmt_pct(report.pc_f1.combined_f1)} "
            f"| {_fmt_metric(summary.rtfx, 'x')} |"
        )
    return "\n".join(lines)


__all__ = [
    "ASRBackend",
    "AudioSegmentSpec",
    "BackendName",
    "BenchmarkSummary",
    "PredictionRecord",
    "QuraqSALMBackend",
    "QuraqStreamBackend",
    "Qwen3ASRBackend",
    "TARGET_SAMPLE_RATE_HZ",
    "WHISPER_CHUNK_LIMIT_S",
    "WhisperBackend",
    "detect_devices",
    "evaluate_manifest_multi_gpu",
    "format_benchmark_leaderboard",
    "load_audio_segment",
    "manifest_entries_to_eval_segments",
    "shard_segments_balanced",
]
