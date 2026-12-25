"""Clean-Room Code-Switching Splice Engine & Hybrid TTS Pipeline for Quraq.

Implements three composable, Clean-Room-gated synthesis primitives:

1. **Clause-Boundary Splice Engine** (``SpliceSynthConfig``, ``SpliceSynthSummary``,
   ``synthesize_clean_room_splices``):
   - Enforces fail-closed Clean-Room licensing via ``quraq.data.license_gate`` before touching
     any audio file (strictly rejecting ``InflexionLab/Aralas`` and any RED/non-commercial,
     eval-only, or unapproved datasets).
   - Generates bidirectional CS splices (``kk+ru``, ``ru+kk``, ``kk+en``, ``en+kk``,
     ``ru+en``, ``en+ru``) paired with mandatory ``>= 1:1`` monolingual negative controls
     (``kk+kk``, ``ru+ru``, ``en+en``) rendered through the exact same RMS normalization,
     raised-cosine fade, pause insertion, and additive noise-floor pipeline so acoustic seams
     cannot act as code-switching shortcuts.
   - Emits monotonic ``WordSpan`` annotations with exact ``kk``/``ru``/``en`` tags and
     ``cs_active=True`` so subword-normalized CS boundary loss activates on every switch.
   - Uses vectorized ``numpy``/``soundfile`` when available and falls back transparently to
     pure-stdlib PCM16 WAV processing so unit tests run with zero ML/audio dependencies.

2. **Dual-Text Intra-Word Hybrid CS Generator** (``HybridUtterance``,
   ``generate_hybrid_cs_utterances``):
   - Deterministically generates natural Kazakh-matrix + RU/EN intra-word hybrid and
     intra-sentential code-switching utterances (up to 50,000+ unique sentences).
   - Pairs Canon B Mixed-Script ``asr_text`` (``normalize_text(..., mode="mixed")``) with
     spoken Cyrillic ``tts_text`` (``tts_pronunciation_frontend(asr_text)``) and aligned
     word-level ``WordSpan`` morphology tags (``en_root_kk_sfx``, ``ru_root_kk_sfx``,
     ``en_pure``, ``ru_pure``, ``kk_pure``).

3. **Pluggable TTS Hybrid CS Synthesis Pipeline** (``TTSSynthesizer``,
   ``Qwen3TTSBackend``, ``TTSSynthSummary``, ``synthesize_tts_hybrid_cs``):
   - Validates reference speaker donor manifests against the Clean-Room gate first.
   - Feeds phonetized Cyrillic ``tts_text`` into any ``TTSSynthesizer`` backend (including
     lazy-loaded ``Qwen3TTSBackend``), resamples to 16 kHz mono PCM16 WAV, optionally filters
     via script-agnostic roundtrip CER, and stores Canon B Mixed-Script ``asr_text`` as the
     training transcript.

All heavy audio/ML libraries (``numpy``, ``soundfile``, ``scipy``, ``torch``, ``qwen_tts``)
are strictly lazy-imported via ``importlib.import_module`` inside runtime functions.
"""

from __future__ import annotations

import array
import hashlib
import importlib
import json
import logging
import math
import operator
import os
import random
import re
import tempfile
import wave
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Protocol, SupportsIndex, TypeGuard, runtime_checkable

from quraq.data.license_gate import (
    DatasetLicenseInfo,
    LicenseTier,
    PolicyMode,
    lookup_dataset_license,
)
from quraq.data.manifest import (
    DEFAULT_SAMPLE_RATE_HZ,
    AudioManifestEntry,
    WordSpan,
    read_manifest_jsonl,
    validate_safe_audio_path,
    write_manifest_jsonl,
)
from quraq.eval.metrics import EvalSample, compute_cer
from quraq.orthography.normalizer import normalize_text
from quraq.orthography.pronunciation_map import tts_pronunciation_frontend

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE_HZ: int = DEFAULT_SAMPLE_RATE_HZ
DEFAULT_SPLICE_DATASET_ID: str = "quraq/mfa_splice_cs_tier1"
DEFAULT_TTS_DATASET_ID: str = "quraq/synth_tts_cs_tier1"
DEFAULT_LONG_STITCH_DATASET_ID: str = "quraq/long_form_stitch_tier2"
DEFAULT_QWEN3_TTS_MODEL: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

SUPPORTED_SPLICE_LANGS: frozenset[str] = frozenset({"kk", "ru", "en"})
DEFAULT_PAIR_WEIGHTS: tuple[tuple[str, str, float], ...] = (
    ("kk", "ru", 0.30),
    ("ru", "kk", 0.30),
    ("kk", "en", 0.15),
    ("en", "kk", 0.15),
    ("ru", "en", 0.05),
    ("en", "ru", 0.05),
)

_LANG_ALIAS_MAP: dict[str, str] = {
    "kk": "kk",
    "kaz": "kk",
    "kazakh": "kk",
    "kk_kz": "kk",
    "ru": "ru",
    "rus": "ru",
    "russian": "ru",
    "ru_ru": "ru",
    "en": "en",
    "eng": "en",
    "english": "en",
    "en_us": "en",
    "en_gb": "en",
}

_QWEN3_TTS_LANG_MAP: dict[str, str] = {
    "ru": "Russian",
    "russian": "Russian",
    "en": "English",
    "english": "English",
    "kk": "Auto",
    "kazakh": "Auto",
    "cs": "Auto",
    "auto": "Auto",
}

_DATASET_URL_PREFIXES: tuple[str, ...] = (
    "https://huggingface.co/datasets/",
    "http://huggingface.co/datasets/",
    "https://www.huggingface.co/datasets/",
    "http://www.huggingface.co/datasets/",
    "huggingface.co/datasets/",
    "www.huggingface.co/datasets/",
    "hf://datasets/",
    "https://huggingface.co/",
    "http://huggingface.co/",
    "https://www.huggingface.co/",
    "http://www.huggingface.co/",
    "huggingface.co/",
    "www.huggingface.co/",
    "hf://",
)

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]+")
_PUNCT_STRIP_RE = re.compile(r"^[^\w\u0400-\u04FF]+|[^\w\u0400-\u04FF]+$")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_MAX_AUDIO_CACHE_ENTRIES: int = 128
_WEIGHT_SUM_TOLERANCE: float = 1e-4
_ALLOWED_TORCH_DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32"})


class CleanRoomGateError(ValueError):
    """Raised when an input manifest violates Quraq's Clean-Room license policy."""


# ---------------------------------------------------------------------------
# Strict Validation & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_strict_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def _require_sample_rate(value: object, name: str = "sample_rate_hz") -> int:
    """Strictly validate an integer sample rate (rejects bool, float, and non-positive values)."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise ValueError(
            f"{name} must be a positive integer, got {type(value).__name__} ({value!r})."
        )
    sr = operator.index(value)
    if sr < 1:
        raise ValueError(f"{name} must be >= 1, got {sr}.")
    return int(sr)


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    result = float(value)
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {result}.")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None:
        if strict_max and result >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {result}.")
        if not strict_max and result > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    if "\x00" in value or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{name} must not contain control characters.")
    return value.strip()


def _coerce_policy_mode(policy_mode: PolicyMode | str) -> PolicyMode:
    if isinstance(policy_mode, PolicyMode):
        return policy_mode
    if isinstance(policy_mode, str):
        try:
            return PolicyMode(policy_mode.strip().lower())
        except ValueError as exc:
            valid = ", ".join(m.value for m in PolicyMode)
            raise ValueError(
                f"Unsupported policy_mode {policy_mode!r}; expected one of: {valid}."
            ) from exc
    raise ValueError(
        f"policy_mode must be a PolicyMode or string, got {type(policy_mode).__name__}."
    )


def _normalize_dataset_key(dataset_id: str) -> str:
    key = dataset_id.replace("\\", "/").strip().lower()
    key = re.split(r"[?#]", key, maxsplit=1)[0]
    key = re.sub(r"\s*/\s*", "/", key)
    key = re.sub(r"^(https?|hf):/+", r"\1://", key)
    scheme_match = re.match(r"^(https?|hf)://", key)
    if scheme_match:
        scheme = scheme_match.group(0)
        key = scheme + re.sub(r"/+", "/", key[len(scheme) :])
    else:
        key = re.sub(r"/+", "/", key)

    matched_prefix = False
    for prefix in _DATASET_URL_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            matched_prefix = True
            break
    if not matched_prefix:
        key = re.sub(r"^(https?|hf)://", "", key)

    key = re.split(r"/(?:tree|blob|resolve|raw)(?:/|$)", key, maxsplit=1)[0]
    key = re.split(r"[@:]", key, maxsplit=1)[0]
    key = key.strip("/ ")
    if key.endswith(".git"):
        key = key[:-4]
    key = re.sub(r"\s*/\s*", "/", key)
    key = re.sub(r"/+", "/", key)
    return key.strip("/ ")


def validate_clean_room_entries(
    entries: Sequence[AudioManifestEntry],
    *,
    policy_mode: PolicyMode | str = PolicyMode.COMMERCIAL_CLEAN,
) -> None:
    """Enforce Quraq's fail-closed Clean-Room license gate over manifest entries.

    Must be called BEFORE reading any source audio files. Strictly rejects
    ``InflexionLab/Aralas`` (and any spoofed/URL-wrapped form), RED/non-commercial
    datasets, eval-only datasets, unknown datasets, and policy-disallowed
    ShareAlike/YELLOW datasets.
    """
    mode = _coerce_policy_mode(policy_mode)
    violations: list[str] = []
    entries_by_dataset: dict[str, list[AudioManifestEntry]] = defaultdict(list)

    for entry in entries:
        if entry.dataset is None or not entry.dataset.strip():
            violations.append(
                f"[MISSING_DATASET] Entry {entry.id!r} lacks 'dataset' provenance (fail-closed)."
            )
            continue
        entries_by_dataset[entry.dataset.strip()].append(entry)

    for dataset_id, ds_entries in entries_by_dataset.items():
        info: DatasetLicenseInfo | None = lookup_dataset_license(dataset_id)
        if info is None:
            norm_id = _normalize_dataset_key(dataset_id)
            parts = [p for p in norm_id.split("/") if p]
            spoof_match: DatasetLicenseInfo | None = None
            for part in parts:
                part_info = lookup_dataset_license(part)
                if part_info is not None and (
                    part_info.dataset_id == "InflexionLab/Aralas"
                    or part_info.tier is LicenseTier.RED
                    or part_info.is_non_commercial
                ):
                    spoof_match = part_info
                    break
            if spoof_match is not None:
                violations.append(
                    f"[BLOCKED_DATASET_SPOOF] Dataset {dataset_id!r} matches blocked registry "
                    f"entry {spoof_match.dataset_id!r}."
                )
            else:
                violations.append(
                    f"[UNKNOWN_DATASET] Dataset {dataset_id!r} is not in DATASET_REGISTRY "
                    "(fail-closed Clean-Room policy)."
                )
            continue

        canonical = info.dataset_id
        if canonical == "InflexionLab/Aralas":
            violations.append(
                "[ARALAS_BLOCKED] Dataset 'InflexionLab/Aralas' is strictly forbidden in "
                "Clean-Room synthesis pipelines."
            )
            continue

        if info.tier is LicenseTier.RED or info.is_non_commercial:
            violations.append(
                f"[RED_DATASET_BLOCKED] Dataset {canonical!r} ({info.license_spdx}) is "
                "RED / non-commercial and strictly blocked."
            )
            continue

        if info.is_eval_only:
            violations.append(
                f"[EVAL_ONLY_DATASET_BLOCKED] Dataset {canonical!r} is eval-only and must "
                "not be used to synthesize training data."
            )
            continue

        if info.is_share_alike:
            if mode is not PolicyMode.OPEN_SA:
                violations.append(
                    f"[SHARE_ALIKE_BLOCKED] ShareAlike dataset {canonical!r} "
                    f"({info.license_spdx}) is blocked in policy_mode={mode.value!r}."
                )
            continue

        if info.tier is LicenseTier.YELLOW or info.requires_legal_signoff:
            violations.append(
                f"[YELLOW_DATASET_BLOCKED] YELLOW dataset {canonical!r} ({info.license_spdx}) "
                "requires legal sign-off and is blocked by the Clean-Room synthesis gate."
            )
            continue

        if (
            mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED)
            and not info.commercial_allowed
        ):
            violations.append(
                f"[COMMERCIAL_NOT_ALLOWED] Dataset {canonical!r} ({info.license_spdx}) is "
                f"not commercially permitted in policy_mode={mode.value!r}."
            )
            continue

        if info.requires_shard_filter is not None and mode is not PolicyMode.OPEN_SA:
            req_filter = info.requires_shard_filter
            for entry in ds_entries:
                meta = entry.metadata if isinstance(entry.metadata, Mapping) else {}
                sf_val = str(meta.get("shard_filter", "")).strip().lower()
                subset_val = str(meta.get("subset", "")).strip().lower()
                cc_by_flag = meta.get("cc_by_only") is True
                cc_by_ok = req_filter == "cc_by_only" and (
                    cc_by_flag or subset_val == "clean_cc_by"
                )
                if sf_val != req_filter and not cc_by_ok:
                    violations.append(
                        f"[REQUIRED_SHARD_FILTER_MISSING] Entry {entry.id!r} from {canonical!r} "
                        f"requires metadata shard_filter={req_filter!r} "
                        "(or cc_by_only=True / subset='clean_cc_by')."
                    )

    if violations:
        raise CleanRoomGateError(
            f"Clean-Room license gate rejected input manifest (policy_mode={mode.value!r}): "
            + "; ".join(violations)
        )


def _strip_surrogates(text: str) -> str:
    return _SURROGATE_RE.sub("", text)


def _reject_symlink_path(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked {label}: {path}")
    is_junction = getattr(os.path, "isjunction", None)
    if callable(is_junction) and is_junction(str(path)):
        raise ValueError(f"Refusing to operate on junction {label}: {path}")


def _validate_safe_output_dir(
    output_dir: Path | str,
    *,
    expected_files: Sequence[str] = (),
) -> Path:
    """Validate that ``output_dir``, ``wavs/``, and target files are not symlinks."""
    raw = Path(output_dir)
    _reject_symlink_path(raw, "output_dir")
    if raw.exists() and not raw.is_dir():
        raise ValueError(f"Output directory path exists and is not a directory: {raw}")
    out_root = raw.resolve()

    wavs_dir = out_root / "wavs"
    _reject_symlink_path(wavs_dir, "output wavs directory")
    if wavs_dir.exists() and not wavs_dir.is_dir():
        raise ValueError(f"Output wavs path exists and is not a directory: {wavs_dir}")

    for filename in expected_files:
        target = out_root / filename
        _reject_symlink_path(target, f"output file {filename!r}")
        if target.exists() and target.is_dir():
            raise ValueError(f"Output target path is a directory: {target}")

    return out_root


def _sanitize_clip_path(raw_id: str, out_root: Path) -> tuple[str, Path]:
    """Return ``(relative_posix_wav_path, resolved_dest_path)`` inside ``out_root``."""
    clean_raw = _strip_surrogates(raw_id)
    digest = hashlib.sha256(clean_raw.encode("utf-8", errors="replace")).hexdigest()
    bucket = digest[:2]
    short_hash = digest[:12]

    cleaned = _SAFE_STEM_RE.sub("_", clean_raw).replace("..", "_")
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "clip"
    if len(cleaned) > 64:
        cleaned = cleaned[:64].rstrip("._-") or "clip"

    rel_path = f"wavs/{bucket}/{cleaned}_{short_hash}.wav"
    wavs_dir = out_root / "wavs"
    bucket_dir = wavs_dir / bucket
    raw_dest = bucket_dir / f"{cleaned}_{short_hash}.wav"
    _reject_symlink_path(wavs_dir, "wavs directory")
    _reject_symlink_path(bucket_dir, "wavs shard directory")
    _reject_symlink_path(raw_dest, "WAV target path")
    dest = validate_safe_audio_path(rel_path, allowed_root=out_root)
    _reject_symlink_path(dest, "WAV target path")
    return rel_path, dest


def _atomic_write_text(path: Path, content: str) -> None:
    _reject_symlink_path(path, "target file")
    _reject_symlink_path(path.parent, "target parent directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        _reject_symlink_path(path, "target file")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    _atomic_write_text(path, serialized + "\n")


def _atomic_write_manifest(
    entries: Sequence[AudioManifestEntry],
    path: Path,
    *,
    allowed_root: Path,
) -> int:
    _reject_symlink_path(path, "manifest target file")
    _reject_symlink_path(path.parent, "manifest parent directory")
    # Enforce strict RFC 8259 JSON (reject NaN/Infinity in metadata or any field).
    for entry in entries:
        try:
            json.dumps(entry.to_dict(), ensure_ascii=False, sort_keys=True, allow_nan=False)
        except ValueError as exc:
            raise ValueError(
                f"Manifest entry {entry.id!r} contains non-RFC-8259 JSON value (NaN/Infinity)."
            ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        count = write_manifest_jsonl(entries, tmp_path, allowed_root=allowed_root)
        _reject_symlink_path(path, "manifest target file")
        os.replace(tmp_path, path)
        return count
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Lazy Audio I/O & Processing (Vectorized numpy/soundfile + Pure-Stdlib Fallback)
# ---------------------------------------------------------------------------


def _try_import_numpy() -> Any | None:
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _try_import_soundfile() -> Any | None:
    try:
        return importlib.import_module("soundfile")
    except ImportError:
        return None


def _ensure_all_finite(samples: Any, *, np_mod: Any | None = None) -> None:
    """Raise ``ValueError`` if ``samples`` contains any ``NaN`` or ``Inf`` element."""
    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None:
        arr = np.asarray(samples, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Audio waveform contains non-finite (NaN or Inf) samples.")
        return
    for val in samples:
        if not math.isfinite(float(val)):
            raise ValueError("Audio waveform contains non-finite (NaN or Inf) samples.")


def _sanitize_float_value(val: float) -> float:
    if math.isnan(val):
        return 0.0
    if math.isinf(val):
        return 1.0 if val > 0.0 else -1.0
    return val


def _to_mono_float_sequence(
    samples: Any,
    *,
    np_mod: Any | None = None,
    allow_non_finite: bool = False,
) -> Any:
    """Convert a 1D/2D audio array/tensor/sequence into 1D mono float32 array or list[float].

    Rejects ``None`` and 0-D scalars. When ``allow_non_finite=False`` (default), rejects any
    ``NaN`` or ``Inf`` sample with ``ValueError``; when ``allow_non_finite=True`` (for sanitizing
    noisy donor files), clamps non-finite values via ``nan_to_num`` BEFORE stereo downmix.
    """
    if samples is None:
        raise ValueError("Audio samples must not be None.")
    if isinstance(samples, (bool, int, float, complex, str, bytes, bytearray)):
        raise ValueError(
            f"Audio samples must be a 1D or 2D sequence/array, got {type(samples).__name__}."
        )

    if hasattr(samples, "detach"):
        samples = samples.detach()
    if hasattr(samples, "cpu"):
        samples = samples.cpu()
    if hasattr(samples, "numpy"):
        samples = samples.numpy()

    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 0 or arr.ndim > 2:
            raise ValueError(f"Audio samples must be 1D or 2D, got {arr.ndim}D.")
        if arr.size == 0:
            return arr.reshape(-1)
        if allow_non_finite:
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                np.float32, copy=False
            )
        elif not bool(np.all(np.isfinite(arr))):
            raise ValueError("Audio waveform contains non-finite (NaN or Inf) samples.")
        if arr.ndim == 2:
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0, dtype=np.float32)
            else:
                arr = arr.mean(axis=1, dtype=np.float32)
        else:
            arr = arr.reshape(-1)
        if allow_non_finite:
            return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                np.float32, copy=False
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Audio waveform contains non-finite (NaN or Inf) samples.")
        return arr

    if getattr(samples, "ndim", None) == 0:
        raise ValueError("Audio samples must be 1D or 2D, got 0D scalar.")
    raw_obj = samples.tolist() if hasattr(samples, "tolist") else samples
    if not isinstance(raw_obj, (list, tuple)) and not hasattr(raw_obj, "__iter__"):
        raise ValueError(
            f"Audio samples must be a 1D or 2D sequence, got {type(raw_obj).__name__}."
        )
    raw_list = list(raw_obj)
    if not raw_list:
        return []

    if isinstance(raw_list[0], (list, tuple)):
        rows = len(raw_list)
        cols = len(raw_list[0])
        if cols == 0:
            return []
        if isinstance(raw_list[0][0], (list, tuple)):
            raise ValueError("Audio samples must be 1D or 2D, got >=3D sequence.")
        clean_2d: list[list[float]] = []
        for row in raw_list:
            clean_row: list[float] = []
            for v in row:
                fv = float(v)
                if not math.isfinite(fv):
                    if not allow_non_finite:
                        raise ValueError("Audio waveform contains non-finite (NaN or Inf) samples.")
                    fv = _sanitize_float_value(fv)
                clean_row.append(fv)
            clean_2d.append(clean_row)
        if rows <= 8 and cols > rows:
            return [sum(clean_2d[ch][i] for ch in range(rows)) / float(rows) for i in range(cols)]
        return [sum(frame) / float(max(1, len(frame))) for frame in clean_2d]

    out_1d: list[float] = []
    for v in raw_list:
        fv = float(v)
        if not math.isfinite(fv):
            if not allow_non_finite:
                raise ValueError("Audio waveform contains non-finite (NaN or Inf) samples.")
            fv = _sanitize_float_value(fv)
        out_1d.append(fv)
    return out_1d


def _resample_mono_audio(
    samples: Any,
    orig_sr: int,
    target_sr: int,
    *,
    np_mod: Any | None = None,
    sanitize_non_finite: bool = False,
) -> Any:
    """Resample 1D mono float audio to ``target_sr`` (numpy/scipy fast path + stdlib fallback)."""
    orig_sr_i = _require_sample_rate(orig_sr, "orig_sr")
    target_sr_i = _require_sample_rate(target_sr, "target_sr")
    if orig_sr_i == target_sr_i or len(samples) == 0:
        return samples

    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if sanitize_non_finite:
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                np.float32, copy=False
            )
        try:
            scipy_signal: Any = importlib.import_module("scipy.signal")
            gcd = math.gcd(orig_sr_i, target_sr_i)
            resampled = scipy_signal.resample_poly(arr, target_sr_i // gcd, orig_sr_i // gcd)
            out_arr = np.asarray(resampled, dtype=np.float32).reshape(-1)
            if sanitize_non_finite:
                out_arr = np.nan_to_num(out_arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                    np.float32, copy=False
                )
            return out_arr
        except ImportError:
            pass

        n_out = max(1, round(len(arr) * target_sr_i / orig_sr_i))
        old_pos = np.linspace(0.0, float(len(arr) - 1), num=len(arr), dtype=np.float64)
        new_pos = np.linspace(0.0, float(len(arr) - 1), num=n_out, dtype=np.float64)
        out_interp = np.asarray(np.interp(new_pos, old_pos, arr), dtype=np.float32)
        if sanitize_non_finite:
            out_interp = np.nan_to_num(out_interp, nan=0.0, posinf=1.0, neginf=-1.0).astype(
                np.float32, copy=False
            )
        return out_interp

    sample_list = list(samples)
    n_in = len(sample_list)
    n_out = max(1, round(n_in * target_sr_i / orig_sr_i))
    if n_in == 1:
        val0 = float(sample_list[0])
        if sanitize_non_finite:
            val0 = _sanitize_float_value(val0)
        return [val0] * n_out
    scale = (n_in - 1) / float(max(1, n_out - 1))
    out: list[float] = []
    for idx in range(n_out):
        pos = idx * scale
        lo = int(pos)
        hi = min(lo + 1, n_in - 1)
        frac = pos - lo
        v_lo = float(sample_list[lo])
        v_hi = float(sample_list[hi])
        if sanitize_non_finite:
            v_lo = _sanitize_float_value(v_lo)
            v_hi = _sanitize_float_value(v_hi)
        out.append(v_lo * (1.0 - frac) + v_hi * frac)
    return out


def _read_wav_stdlib(
    path: Path,
    *,
    offset_s: float = 0.0,
    duration_s: float | None = None,
    np_mod: Any | None = None,
) -> tuple[Any, int] | None:
    """Decode PCM8/PCM16 RIFF/WAVE file using stdlib ``wave`` with direct frame seeking."""
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return None
        with wave.open(str(path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            total_frames = wf.getnframes()
            if n_channels <= 0 or framerate <= 0 or sampwidth not in (1, 2):
                return None
            start_frame = max(0, min(total_frames, int(round(offset_s * framerate))))
            if start_frame > 0:
                wf.setpos(start_frame)
            remaining = max(0, total_frames - start_frame)
            if duration_s is not None:
                want_frames = max(0, min(remaining, int(round(duration_s * framerate))))
            else:
                want_frames = remaining
            frames = wf.readframes(want_frames) if want_frames > 0 else b""
    except (OSError, wave.Error, EOFError, ValueError):
        return None

    frame_stride = n_channels * sampwidth
    if not frames or len(frames) % frame_stride != 0:
        return None

    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None:
        if sampwidth == 2:
            pcm_arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        else:
            pcm_arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_channels > 1:
            pcm_arr = pcm_arr.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)
        return pcm_arr, framerate

    if sampwidth == 2:
        pcm = array.array("h")
        pcm.frombytes(frames)
        if array.array("h", [1]).tobytes() != b"\x01\x00":
            pcm.byteswap()
        if n_channels == 1:
            return [val / 32768.0 for val in pcm], framerate
        mono: list[float] = []
        inv = 1.0 / (32768.0 * n_channels)
        for i in range(0, len(pcm) - n_channels + 1, n_channels):
            mono.append(sum(pcm[i + ch] for ch in range(n_channels)) * inv)
        return mono, framerate

    if n_channels == 1:
        return [(b - 128) / 128.0 for b in frames], framerate
    mono_u8: list[float] = []
    inv_u8 = 1.0 / (128.0 * n_channels)
    for i in range(0, len(frames) - n_channels + 1, n_channels):
        mono_u8.append(sum(frames[i + ch] - 128 for ch in range(n_channels)) * inv_u8)
    return mono_u8, framerate


def _probe_audio_duration_s(path: Path) -> float | None:
    """Return total duration in seconds of an audio file via header-only read, or ``None``."""
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                if sr > 0:
                    return wf.getnframes() / float(sr)
    except (OSError, wave.Error, EOFError, ValueError):
        pass

    sf_mod = _try_import_soundfile()
    if sf_mod is not None and hasattr(sf_mod, "info"):
        try:
            info = sf_mod.info(str(path))
            if info.samplerate > 0:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            return None
    return None


def _read_audio_mono_16k(
    path: Path,
    *,
    offset_s: float = 0.0,
    duration_s: float | None = None,
    target_sr: int = TARGET_SAMPLE_RATE_HZ,
) -> Any:
    """Load an audio slice as 16 kHz mono float samples with direct seek & NaN/Inf sanitization."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    off_s = _require_finite_float(offset_s, "offset_s", min_value=0.0)
    dur_s = (
        _require_finite_float(duration_s, "duration_s", min_value=0.0, strict_min=True)
        if duration_s is not None
        else None
    )

    np_mod = _try_import_numpy()
    sf_mod = _try_import_soundfile()

    samples: Any
    orig_sr: int
    if sf_mod is not None and hasattr(sf_mod, "SoundFile"):
        with sf_mod.SoundFile(str(path), "r") as sf_fh:
            orig_sr = _require_sample_rate(sf_fh.samplerate, "sample_rate_hz")
            total_frames = int(len(sf_fh))
            start_frame = max(0, min(total_frames, int(round(off_s * orig_sr))))
            if start_frame > 0:
                sf_fh.seek(start_frame)
            if dur_s is not None:
                want_frames = max(0, min(total_frames - start_frame, int(round(dur_s * orig_sr))))
                data = sf_fh.read(frames=want_frames, dtype="float32", always_2d=True)
            else:
                data = sf_fh.read(dtype="float32", always_2d=True)
        samples = _to_mono_float_sequence(data, np_mod=np_mod, allow_non_finite=True)
    elif sf_mod is not None:
        data, sr = sf_mod.read(str(path), dtype="float32", always_2d=True)
        orig_sr = _require_sample_rate(sr, "sample_rate_hz")
        samples = _to_mono_float_sequence(data, np_mod=np_mod, allow_non_finite=True)
        total_len = len(samples)
        start_idx = max(0, min(total_len, int(round(off_s * orig_sr))))
        if dur_s is not None:
            end_idx = max(start_idx, min(total_len, int(round((off_s + dur_s) * orig_sr))))
            samples = samples[start_idx:end_idx]
        elif start_idx > 0:
            samples = samples[start_idx:]
    else:
        decoded = _read_wav_stdlib(path, offset_s=off_s, duration_s=dur_s, np_mod=np_mod)
        if decoded is None:
            raise RuntimeError(
                f"Cannot decode non-PCM16 audio file {path} without 'soundfile' installed."
            )
        samples, orig_sr = decoded

    if len(samples) == 0:
        raise ValueError(f"Decoded audio segment from {path} has 0 samples.")

    if orig_sr != target_sr:
        samples = _resample_mono_audio(
            samples,
            orig_sr,
            target_sr,
            np_mod=np_mod,
            sanitize_non_finite=True,
        )

    if len(samples) == 0:
        raise ValueError(f"Resampled audio segment from {path} is empty.")
    return samples


def _write_pcm16_wav_atomic(
    samples: Any,
    dest_path: Path,
    *,
    sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
) -> float:
    """Atomically write 1D mono float samples in ``[-1, 1]`` to 16 kHz mono PCM16 WAV."""
    _reject_symlink_path(dest_path, "WAV target file")
    _reject_symlink_path(dest_path.parent, "WAV parent directory")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    np_mod = _try_import_numpy()
    sf_mod = _try_import_soundfile()

    mono = _to_mono_float_sequence(samples, np_mod=np_mod, allow_non_finite=False)
    n_samples = len(mono)
    if n_samples == 0:
        raise ValueError("Cannot write empty audio waveform.")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.",
        suffix=".tmp.wav",
        dir=str(dest_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if sf_mod is not None and np_mod is not None:
            clipped = np_mod.clip(mono, -0.99, 0.99).astype(np_mod.float32, copy=False)
            sf_mod.write(str(tmp_path), clipped, sample_rate_hz, subtype="PCM_16", format="WAV")
        elif np_mod is not None:
            clipped = np_mod.clip(mono, -0.99, 0.99)
            pcm_bytes = np_mod.rint(clipped * 32767.0).astype("<i2").tobytes()
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate_hz)
                wf.writeframes(pcm_bytes)
        else:
            pcm = array.array("h")
            for val in mono:
                clamped = max(-0.99, min(0.99, float(val)))
                pcm.append(int(round(clamped * 32767.0)))
            if array.array("h", [1]).tobytes() != b"\x01\x00":
                pcm.byteswap()
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate_hz)
                wf.writeframes(pcm.tobytes())
        _reject_symlink_path(dest_path, "WAV target file")
        os.replace(tmp_path, dest_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return round(n_samples / float(sample_rate_hz), 6)


# ---------------------------------------------------------------------------
# Part 1: Clean-Room Clause-Boundary Splice Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpliceSynthConfig:
    """Strictly validated configuration for Clean-Room clause-boundary CS splicing."""

    target_cs_hours: float = 25.0
    monolingual_control_ratio: float = 1.0
    min_donor_duration_s: float = 2.0
    max_donor_duration_s: float = 11.0
    max_combined_duration_s: float = 26.0
    fade_ms: float = 15.0
    pause_range_s: tuple[float, float] = (0.06, 0.22)
    noise_std_range: tuple[float, float] = (0.0005, 0.0025)
    target_rms: float = 0.08
    seed: int = 42
    dataset_id: str = DEFAULT_SPLICE_DATASET_ID
    pair_weights: tuple[tuple[str, str, float], ...] = DEFAULT_PAIR_WEIGHTS

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforce anti-shortcut, duration, acoustic, and pair-weight invariants."""
        _require_finite_float(
            self.target_cs_hours, "target_cs_hours", min_value=0.0, strict_min=True
        )
        _require_finite_float(
            self.monolingual_control_ratio,
            "monolingual_control_ratio",
            min_value=1.0,
        )
        min_dur = _require_finite_float(
            self.min_donor_duration_s, "min_donor_duration_s", min_value=0.0, strict_min=True
        )
        max_dur = _require_finite_float(
            self.max_donor_duration_s, "max_donor_duration_s", min_value=min_dur
        )
        max_comb = _require_finite_float(
            self.max_combined_duration_s, "max_combined_duration_s", min_value=0.0, strict_min=True
        )
        fade = _require_finite_float(self.fade_ms, "fade_ms", min_value=0.0)
        if fade >= min_dur * 500.0:
            raise ValueError(
                f"fade_ms ({fade}) must be < min_donor_duration_s * 500 ({min_dur * 500.0})."
            )

        if not isinstance(self.pause_range_s, tuple) or len(self.pause_range_s) != 2:
            raise ValueError("pause_range_s must be a 2-tuple (min_s, max_s).")
        p_lo = _require_finite_float(self.pause_range_s[0], "pause_range_s[0]", min_value=0.0)
        _require_finite_float(self.pause_range_s[1], "pause_range_s[1]", min_value=p_lo)

        if max_comb < 2.0 * min_dur + p_lo:
            raise ValueError(
                f"max_combined_duration_s ({max_comb}) must be >= "
                f"2 * min_donor_duration_s + pause_range_s[0] ({2.0 * min_dur + p_lo})."
            )
        if max_dur < min_dur:
            raise ValueError("max_donor_duration_s must be >= min_donor_duration_s.")

        if not isinstance(self.noise_std_range, tuple) or len(self.noise_std_range) != 2:
            raise ValueError("noise_std_range must be a 2-tuple (min_std, max_std).")
        n_lo = _require_finite_float(self.noise_std_range[0], "noise_std_range[0]", min_value=0.0)
        _require_finite_float(
            self.noise_std_range[1],
            "noise_std_range[1]",
            min_value=n_lo,
            max_value=1.0,
            strict_max=True,
        )
        _require_finite_float(
            self.target_rms,
            "target_rms",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_strict_int(self.seed, "seed")
        _require_non_empty_str(self.dataset_id, "dataset_id")

        if not isinstance(self.pair_weights, tuple) or len(self.pair_weights) == 0:
            raise ValueError("pair_weights must be a non-empty tuple of (lang_a, lang_b, weight).")
        normalized_pairs: list[tuple[str, str, float]] = []
        seen_pairs: set[tuple[str, str]] = set()
        total_weight = 0.0
        for idx, item in enumerate(self.pair_weights):
            if not isinstance(item, tuple) or len(item) != 3:
                raise ValueError(
                    f"pair_weights[{idx}] must be a 3-tuple (lang_a, lang_b, weight), got {item!r}."
                )
            raw_a, raw_b, raw_w = item
            la = _require_non_empty_str(raw_a, f"pair_weights[{idx}][0]").lower()
            lb = _require_non_empty_str(raw_b, f"pair_weights[{idx}][1]").lower()
            if la not in SUPPORTED_SPLICE_LANGS or lb not in SUPPORTED_SPLICE_LANGS:
                raise ValueError(
                    f"pair_weights[{idx}] languages ({la!r}, {lb!r}) must be in "
                    f"{sorted(SUPPORTED_SPLICE_LANGS)}."
                )
            if la == lb:
                raise ValueError(
                    f"pair_weights[{idx}] requires two distinct languages, got ({la!r}, {lb!r})."
                )
            if (la, lb) in seen_pairs:
                raise ValueError(f"Duplicate pair ({la!r}, {lb!r}) in pair_weights.")
            w = _require_finite_float(
                raw_w, f"pair_weights[{idx}][2]", min_value=0.0, strict_min=True
            )
            seen_pairs.add((la, lb))
            normalized_pairs.append((la, lb, w))
            total_weight += w

        if abs(total_weight - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(
                f"pair_weights must sum to 1.0 (+/- {_WEIGHT_SUM_TOLERANCE}), "
                f"got {total_weight:.6f}."
            )
        object.__setattr__(self, "pair_weights", tuple(normalized_pairs))


@dataclass(frozen=True, slots=True)
class SpliceSynthSummary:
    """Structured accounting returned by ``synthesize_clean_room_splices``."""

    output_dir: str
    manifest_path: str
    summary_path: str
    dataset_id: str
    policy_mode: str
    seed: int
    cs_clips: int
    mono_control_clips: int
    total_clips: int
    cs_duration_s: float
    mono_control_duration_s: float
    total_duration_s: float
    mono_to_cs_clip_ratio: float
    mono_to_cs_duration_ratio: float
    pair_clip_counts: dict[str, int]
    pair_duration_s: dict[str, float]
    donor_counts_by_lang: dict[str, int]
    skipped_donors: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_donor_language(raw_lang: str | None) -> str | None:
    if raw_lang is None:
        return None
    return _LANG_ALIAS_MAP.get(raw_lang.strip().lower())


def _render_spliced_waveform(
    samples_a: Any,
    samples_b: Any,
    *,
    sample_rate_hz: int,
    target_rms: float,
    fade_ms: float,
    pause_s: float,
    noise_std: float,
    noise_seed: int,
) -> tuple[Any, float, float, float]:
    """Render two donor segments through the shared RMS/fade/pause/noise pipeline.

    Returns ``(combined_samples, dur_a_s, actual_pause_s, actual_total_s)``.
    Both CS splices and monolingual controls MUST pass through this exact function.
    """
    np_mod = _try_import_numpy()
    pause_samples = max(0, int(round(pause_s * sample_rate_hz)))
    fade_samples_cfg = max(0, int(round(fade_ms * sample_rate_hz / 1000.0)))

    if np_mod is not None:
        arr_a = np_mod.asarray(samples_a, dtype=np_mod.float32).reshape(-1).copy()
        arr_b = np_mod.asarray(samples_b, dtype=np_mod.float32).reshape(-1).copy()

        for seg in (arr_a, arr_b):
            rms = float(np_mod.sqrt(np_mod.mean(seg * seg))) if seg.size > 0 else 0.0
            if rms > 1e-6:
                seg *= target_rms / rms
            f_len = min(fade_samples_cfg, seg.size // 2)
            if f_len > 0:
                ramp = 0.5 * (
                    1.0 - np_mod.cos(np_mod.linspace(0.0, math.pi, f_len, dtype=np_mod.float32))
                )
                seg[:f_len] *= ramp
                seg[-f_len:] *= ramp[::-1]

        parts = [arr_a]
        if pause_samples > 0:
            parts.append(np_mod.zeros(pause_samples, dtype=np_mod.float32))
        parts.append(arr_b)
        combined = np_mod.concatenate(parts)

        if noise_std > 0.0:
            np_rng = np_mod.random.default_rng(noise_seed)
            noise = np_rng.normal(0.0, noise_std, size=combined.size).astype(np_mod.float32)
            combined = combined + noise

        combined = np_mod.clip(combined, -0.99, 0.99)
        dur_a_s = arr_a.size / float(sample_rate_hz)
        actual_pause_s = pause_samples / float(sample_rate_hz)
        actual_total_s = combined.size / float(sample_rate_hz)
        return combined, dur_a_s, actual_pause_s, actual_total_s

    # Pure-stdlib fallback (zero numpy/soundfile required).
    def _prep_stdlib(seq: Sequence[float]) -> list[float]:
        out = [float(x) for x in seq]
        n = len(out)
        if n == 0:
            return out
        mean_sq = sum(x * x for x in out) / float(n)
        rms = math.sqrt(mean_sq)
        if rms > 1e-6:
            scale = target_rms / rms
            out = [x * scale for x in out]
        f_len = min(fade_samples_cfg, n // 2)
        if f_len > 0:
            denom = float(max(1, f_len - 1))
            for idx in range(f_len):
                gain = 0.5 * (1.0 - math.cos(math.pi * idx / denom))
                out[idx] *= gain
                out[n - 1 - idx] *= gain
        return out

    seg_a = _prep_stdlib(samples_a)
    seg_b = _prep_stdlib(samples_b)
    combined_list: list[float] = seg_a + ([0.0] * pause_samples) + seg_b

    if noise_std > 0.0:
        py_rng = random.Random(noise_seed)  # noqa: S311
        combined_list = [
            max(-0.99, min(0.99, val + py_rng.gauss(0.0, noise_std))) for val in combined_list
        ]
    else:
        combined_list = [max(-0.99, min(0.99, val)) for val in combined_list]

    dur_a_s = len(seg_a) / float(sample_rate_hz)
    actual_pause_s = pause_samples / float(sample_rate_hz)
    actual_total_s = len(combined_list) / float(sample_rate_hz)
    return combined_list, dur_a_s, actual_pause_s, actual_total_s


def _normalize_align_token(token: str) -> str:
    return _PUNCT_STRIP_RE.sub("", token.strip()).lower()


def _build_segment_word_spans(
    donor: AudioManifestEntry,
    *,
    lang: str,
    offset_s: float,
    seg_dur_s: float,
    max_total_s: float,
    min_start_s: float,
) -> list[WordSpan]:
    """Build monotonic ``WordSpan``s for a donor segment inside ``[min_start_s, max_total_s]``."""
    tokens = donor.text.strip().split()
    if not tokens:
        return []

    seg_lo = max(min_start_s, min(offset_s, max_total_s))
    seg_hi = max(seg_lo, min(offset_s + seg_dur_s, max_total_s))
    morph_type = f"{lang}_pure"

    # Reuse donor MFA timestamps when they align 1-to-1 with whitespace tokens.
    donor_word_spans = [w for w in donor.words if w.token_type == "word"]  # noqa: S105
    aligned_source: list[WordSpan] | None = None
    if len(donor_word_spans) == len(tokens) and all(
        (not _normalize_align_token(tok))
        or (not _normalize_align_token(w.text))
        or _normalize_align_token(tok) == _normalize_align_token(w.text)
        for tok, w in zip(tokens, donor_word_spans, strict=True)
    ):
        aligned_source = donor_word_spans

    spans: list[WordSpan] = []
    cursor = seg_lo
    if aligned_source is not None and donor.duration_s > 0.0:
        scale = seg_dur_s / float(donor.duration_s)
        for tok, src_w in zip(tokens, aligned_source, strict=True):
            raw_start = offset_s + src_w.start * scale
            raw_end = offset_s + src_w.end * scale
            w_start = round(max(cursor, min(raw_start, seg_hi)), 6)
            w_end = round(max(w_start, min(raw_end, seg_hi)), 6)
            w_start = min(w_start, max_total_s)
            w_end = min(max(w_start, w_end), max_total_s)
            spans.append(
                WordSpan(
                    text=tok,
                    start=w_start,
                    end=w_end,
                    lang=lang,
                    cs_active=True,
                    morph_type=morph_type,
                    speaker=donor.speakers[0] if donor.speakers else None,
                    token_type="word",  # noqa: S106
                )
            )
            cursor = w_end
        return spans

    # Proportional duration allocation across tokens when source has no aligned MFA spans.
    char_weights = [max(1, len(tok)) for tok in tokens]
    total_chars = float(sum(char_weights))
    span_budget = max(0.0, seg_hi - seg_lo)
    elapsed_chars = 0.0
    for idx, (tok, ch_w) in enumerate(zip(tokens, char_weights, strict=True)):
        w_start = round(
            max(cursor, min(seg_lo + span_budget * (elapsed_chars / total_chars), seg_hi)), 6
        )
        elapsed_chars += float(ch_w)
        if idx == len(tokens) - 1:
            w_end = round(max(w_start, seg_hi), 6)
        else:
            w_end = round(
                max(w_start, min(seg_lo + span_budget * (elapsed_chars / total_chars), seg_hi)), 6
            )
        w_start = min(w_start, max_total_s)
        w_end = min(max(w_start, w_end), max_total_s)
        spans.append(
            WordSpan(
                text=tok,
                start=w_start,
                end=w_end,
                lang=lang,
                cs_active=True,
                morph_type=morph_type,
                speaker=donor.speakers[0] if donor.speakers else None,
                token_type="word",  # noqa: S106
            )
        )
        cursor = w_end
    return spans


def _pick_donor_pair_with_pause(
    pool_a: Sequence[AudioManifestEntry],
    pool_b: Sequence[AudioManifestEntry],
    *,
    rng: random.Random,
    max_combined_duration_s: float,
    pause_range_s: tuple[float, float],
    require_distinct: bool,
    used_pairs: set[tuple[str, str]],
) -> tuple[AudioManifestEntry, AudioManifestEntry, float]:
    """Deterministically sample a duration-valid donor pair and clamped pause duration."""
    p_lo, p_hi = pause_range_s

    def _sample_clamped_pause(da: AudioManifestEntry, db: AudioManifestEntry) -> float:
        max_allowed = min(p_hi, max(p_lo, max_combined_duration_s - da.duration_s - db.duration_s))
        return rng.uniform(p_lo, max_allowed)

    best_fallback: tuple[AudioManifestEntry, AudioManifestEntry] | None = None
    for _ in range(64):
        da = pool_a[rng.randrange(len(pool_a))]
        db = pool_b[rng.randrange(len(pool_b))]
        if require_distinct and da.id == db.id:
            continue
        if da.duration_s + p_lo + db.duration_s > max_combined_duration_s:
            continue
        if (da.id, db.id) not in used_pairs:
            return da, db, _sample_clamped_pause(da, db)
        if best_fallback is None:
            best_fallback = (da, db)

    if best_fallback is not None:
        da, db = best_fallback
        return da, db, _sample_clamped_pause(da, db)

    # Deterministic scan for any duration-compatible pair.
    for da in pool_a:
        for db in pool_b:
            if require_distinct and da.id == db.id:
                continue
            if da.duration_s + p_lo + db.duration_s <= max_combined_duration_s:
                return da, db, _sample_clamped_pause(da, db)

    raise ValueError(
        "Unable to find any donor pair satisfying max_combined_duration_s="
        f"{max_combined_duration_s}."
    )


def _has_feasible_mono_pair(
    pool: Sequence[AudioManifestEntry],
    *,
    min_pause_s: float,
    max_combined_duration_s: float,
) -> bool:
    if len(pool) < 2:
        return False
    two_shortest = sorted(e.duration_s for e in pool)[:2]
    return two_shortest[0] + two_shortest[1] + min_pause_s <= max_combined_duration_s


def synthesize_clean_room_splices(
    source_manifest: Path | str,
    output_dir: Path | str,
    *,
    audio_root: Path | str | None = None,
    config: SpliceSynthConfig | None = None,
    policy_mode: PolicyMode = PolicyMode.COMMERCIAL_CLEAN,
) -> SpliceSynthSummary:
    """Synthesize Clean-Room clause-boundary CS splices with ``>= 1:1`` monolingual controls.

    Args:
        source_manifest: Path to a Clean-Room JSONL manifest containing ``kk``, ``ru``, ``en``
            utterances.
        output_dir: Directory where sharded WAVs, ``splices_train.jsonl``, and
            ``splice_summary.json`` are written atomically.
        audio_root: Optional root directory for resolving relative ``audio_path`` entries in
            ``source_manifest`` (defaults to ``Path(source_manifest).parent``).
        config: Optional ``SpliceSynthConfig`` (uses defaults if omitted).
        policy_mode: Clean-Room license policy mode (default ``PolicyMode.COMMERCIAL_CLEAN``).

    Returns:
        ``SpliceSynthSummary`` describing all emitted CS splices and monolingual controls.
    """
    cfg = config or SpliceSynthConfig()
    mode = _coerce_policy_mode(policy_mode)

    src_manifest_raw = Path(source_manifest)
    _reject_symlink_path(src_manifest_raw, "source_manifest")
    if audio_root is not None:
        _reject_symlink_path(Path(audio_root), "audio_root")

    manifest_path = src_manifest_raw.resolve()
    resolved_audio_root = (
        Path(audio_root).resolve() if audio_root is not None else manifest_path.parent.resolve()
    )
    out_root = _validate_safe_output_dir(
        output_dir,
        expected_files=("splices_train.jsonl", "splice_summary.json"),
    )

    # Step 1: Stream-read manifest metadata (no audio files opened yet).
    entries = list(read_manifest_jsonl(manifest_path, allowed_root=resolved_audio_root))
    if not entries:
        raise ValueError(f"Source manifest {manifest_path} contains no entries.")

    # Step 2: Enforce Clean-Room license gate BEFORE touching any audio files!
    validate_clean_room_entries(entries, policy_mode=mode)

    # Step 2b: Reject duplicate donor entry IDs upfront (prevents audio cache collisions).
    seen_donor_ids: set[str] = set()
    for entry in entries:
        if entry.id in seen_donor_ids:
            raise ValueError(
                f"Duplicate donor entry id in source manifest {manifest_path}: {entry.id!r}."
            )
        seen_donor_ids.add(entry.id)

    # Step 3: Filter eligible donors by language and duration bounds.
    donors_by_lang: dict[str, list[AudioManifestEntry]] = defaultdict(list)
    skipped_donors = 0
    for entry in entries:
        lang = _normalize_donor_language(entry.language)
        if lang not in SUPPORTED_SPLICE_LANGS:
            skipped_donors += 1
            continue
        if not (cfg.min_donor_duration_s <= entry.duration_s <= cfg.max_donor_duration_s):
            skipped_donors += 1
            continue
        if not entry.text.strip():
            skipped_donors += 1
            continue
        donors_by_lang[lang].append(entry)

    # Sort pools deterministically by entry.id before RNG shuffling.
    rng = random.Random(cfg.seed)  # noqa: S311
    for lang in sorted(donors_by_lang.keys()):
        donors_by_lang[lang].sort(key=lambda e: e.id)
        rng.shuffle(donors_by_lang[lang])

    # Determine mono-feasible languages (>= 2 donors fitting max_combined_duration_s)
    # and active CS pairs where BOTH languages are mono-feasible AND cross-feasible.
    p_lo = cfg.pause_range_s[0]
    mono_feasible_langs: set[str] = {
        lang
        for lang, pool in donors_by_lang.items()
        if _has_feasible_mono_pair(
            pool, min_pause_s=p_lo, max_combined_duration_s=cfg.max_combined_duration_s
        )
    }
    min_dur_by_lang: dict[str, float] = {
        lang: min(e.duration_s for e in donors_by_lang[lang]) for lang in mono_feasible_langs
    }

    active_pairs: list[tuple[str, str, float]] = []
    for la, lb, weight in cfg.pair_weights:
        if (
            la in mono_feasible_langs
            and lb in mono_feasible_langs
            and min_dur_by_lang[la] + min_dur_by_lang[lb] + p_lo <= cfg.max_combined_duration_s
        ):
            active_pairs.append((la, lb, weight))

    if not active_pairs:
        raise ValueError(
            "No eligible cross-lingual donor pairs found (each active language requires at least "
            "2 donors within [min_donor_duration_s, max_donor_duration_s] whose pair duration "
            f"+ pause fits max_combined_duration_s={cfg.max_combined_duration_s} to satisfy "
            ">= 1:1 distinct-donor monolingual controls)."
        )

    weight_total = sum(w for _, _, w in active_pairs)
    renorm_pairs = [(la, lb, w / weight_total) for la, lb, w in active_pairs]

    # Bounded LRU cache for decoded donor waveforms.
    audio_cache: OrderedDict[str, Any] = OrderedDict()

    def _load_donor_audio(entry: AudioManifestEntry) -> Any:
        cached = audio_cache.get(entry.id)
        if cached is not None:
            audio_cache.move_to_end(entry.id)
            return cached
        resolved_wav = validate_safe_audio_path(entry.audio_path, allowed_root=resolved_audio_root)
        wav = _read_audio_mono_16k(
            resolved_wav,
            offset_s=entry.audio_offset_s,
            duration_s=entry.duration_s,
            target_sr=TARGET_SAMPLE_RATE_HZ,
        )
        audio_cache[entry.id] = wav
        if len(audio_cache) > _MAX_AUDIO_CACHE_ENTRIES:
            audio_cache.popitem(last=False)
        return wav

    out_root.mkdir(parents=True, exist_ok=True)
    emitted_entries: list[AudioManifestEntry] = []
    pair_clip_counts: dict[str, int] = defaultdict(int)
    pair_duration_s: dict[str, float] = defaultdict(float)
    used_pairs: set[tuple[str, str]] = set()

    def _emit_splice(
        *,
        kind: Literal["cs_splice", "mono_control"],
        clip_idx: int,
        lang_a: str,
        lang_b: str,
        donor_a: AudioManifestEntry,
        donor_b: AudioManifestEntry,
        pause_s: float,
    ) -> float:
        wav_a = _load_donor_audio(donor_a)
        wav_b = _load_donor_audio(donor_b)
        noise_std = rng.uniform(cfg.noise_std_range[0], cfg.noise_std_range[1])
        noise_seed = rng.randrange(0, 2**31)

        combined, dur_a_s, actual_pause_s, _ = _render_spliced_waveform(
            wav_a,
            wav_b,
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            target_rms=cfg.target_rms,
            fade_ms=cfg.fade_ms,
            pause_s=pause_s,
            noise_std=noise_std,
            noise_seed=noise_seed,
        )

        prefix = "cs" if kind == "cs_splice" else "mono"
        clip_id = (
            f"splice_{prefix}_{lang_a}_{lang_b}_{clip_idx:06d}"
            if kind == "cs_splice"
            else f"splice_{prefix}_{lang_a}_{clip_idx:06d}"
        )
        rel_wav_path, dest_wav_path = _sanitize_clip_path(clip_id, out_root)
        actual_duration_s = _write_pcm16_wav_atomic(
            combined,
            dest_wav_path,
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
        )

        dur_b_s = max(0.0, actual_duration_s - dur_a_s - actual_pause_s)
        spans_a = _build_segment_word_spans(
            donor_a,
            lang=lang_a,
            offset_s=0.0,
            seg_dur_s=dur_a_s,
            max_total_s=actual_duration_s,
            min_start_s=0.0,
        )
        min_b_start = spans_a[-1].end if spans_a else 0.0
        spans_b = _build_segment_word_spans(
            donor_b,
            lang=lang_b,
            offset_s=dur_a_s + actual_pause_s,
            seg_dur_s=dur_b_s,
            max_total_s=actual_duration_s,
            min_start_s=min_b_start,
        )
        words = tuple(spans_a + spans_b)
        combined_text = f"{donor_a.text.strip()} {donor_b.text.strip()}"
        speakers = tuple(dict.fromkeys((*donor_a.speakers, *donor_b.speakers)))
        pair_label = f"{lang_a}+{lang_b}"

        entry = AudioManifestEntry(
            id=clip_id,
            audio_path=rel_wav_path,
            duration_s=actual_duration_s,
            text=combined_text,
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            split="train",
            dataset=cfg.dataset_id,
            language="cs" if kind == "cs_splice" else lang_a,
            speakers=speakers,
            words=words,
            metadata={
                "splice_kind": kind,
                "pair": pair_label,
                "lang_a": lang_a,
                "lang_b": lang_b,
                "donor_a_id": donor_a.id,
                "donor_b_id": donor_b.id,
                "donor_a_dataset": donor_a.dataset,
                "donor_b_dataset": donor_b.dataset,
                "pause_s": round(actual_pause_s, 6),
                "fade_ms": cfg.fade_ms,
                "noise_std": round(noise_std, 6),
                "target_rms": cfg.target_rms,
                "cs_scope": "inter_or_intra_sentential",
            },
        )
        emitted_entries.append(entry)
        pair_clip_counts[pair_label] += 1
        pair_duration_s[pair_label] += actual_duration_s
        used_pairs.add((donor_a.id, donor_b.id))
        return actual_duration_s

    # Step 4: Synthesize CS splices according to pair_weights.
    target_cs_s = cfg.target_cs_hours * 3600.0
    cs_clips = 0
    cs_duration_s = 0.0
    lang_usage: dict[str, int] = defaultdict(int)

    for la, lb, norm_w in renorm_pairs:
        pair_target_s = target_cs_s * norm_w
        pair_acc_s = 0.0
        pool_a = donors_by_lang[la]
        pool_b = donors_by_lang[lb]
        while pair_acc_s < pair_target_s or pair_clip_counts[f"{la}+{lb}"] == 0:
            da, db, pause_s = _pick_donor_pair_with_pause(
                pool_a,
                pool_b,
                rng=rng,
                max_combined_duration_s=cfg.max_combined_duration_s,
                pause_range_s=cfg.pause_range_s,
                require_distinct=False,
                used_pairs=used_pairs,
            )
            dur_s = _emit_splice(
                kind="cs_splice",
                clip_idx=cs_clips,
                lang_a=la,
                lang_b=lb,
                donor_a=da,
                donor_b=db,
                pause_s=pause_s,
            )
            cs_clips += 1
            cs_duration_s += dur_s
            pair_acc_s += dur_s
            lang_usage[la] += 1
            lang_usage[lb] += 1

    # Step 5: Synthesize >= 1:1 monolingual negative controls through the EXACT same pipeline.
    active_cs_langs = sorted(lang_usage.keys())
    ratio_frac = Fraction(str(cfg.monolingual_control_ratio))
    required_mono_clips = max(math.ceil(cs_clips * ratio_frac), len(active_cs_langs))
    required_mono_duration_s = cs_duration_s * cfg.monolingual_control_ratio

    mono_clips = 0
    mono_duration_s = 0.0
    total_lang_mentions = float(sum(lang_usage.values()))

    # Guarantee per-language coverage first proportional to CS language participation.
    for lang in active_cs_langs:
        lang_share = lang_usage[lang] / total_lang_mentions
        lang_target_clips = max(1, round(required_mono_clips * lang_share))
        lang_target_dur = required_mono_duration_s * lang_share
        lang_acc_dur = 0.0
        lang_acc_clips = 0
        pool = donors_by_lang[lang]
        while lang_acc_clips < lang_target_clips or lang_acc_dur < lang_target_dur:
            da, db, pause_s = _pick_donor_pair_with_pause(
                pool,
                pool,
                rng=rng,
                max_combined_duration_s=cfg.max_combined_duration_s,
                pause_range_s=cfg.pause_range_s,
                require_distinct=True,
                used_pairs=used_pairs,
            )
            dur_s = _emit_splice(
                kind="mono_control",
                clip_idx=mono_clips,
                lang_a=lang,
                lang_b=lang,
                donor_a=da,
                donor_b=db,
                pause_s=pause_s,
            )
            mono_clips += 1
            mono_duration_s += dur_s
            lang_acc_clips += 1
            lang_acc_dur += dur_s

    # Top up round-robin if rounding left clip count or duration below required threshold.
    rr_idx = 0
    while mono_clips < required_mono_clips or mono_duration_s < required_mono_duration_s:
        lang = active_cs_langs[rr_idx % len(active_cs_langs)]
        rr_idx += 1
        pool = donors_by_lang[lang]
        da, db, pause_s = _pick_donor_pair_with_pause(
            pool,
            pool,
            rng=rng,
            max_combined_duration_s=cfg.max_combined_duration_s,
            pause_range_s=cfg.pause_range_s,
            require_distinct=True,
            used_pairs=used_pairs,
        )
        dur_s = _emit_splice(
            kind="mono_control",
            clip_idx=mono_clips,
            lang_a=lang,
            lang_b=lang,
            donor_a=da,
            donor_b=db,
            pause_s=pause_s,
        )
        mono_clips += 1
        mono_duration_s += dur_s

    # Step 6: Atomically write manifest JSONL and strict RFC 8259 summary JSON.
    out_manifest_path = out_root / "splices_train.jsonl"
    out_summary_path = out_root / "splice_summary.json"
    _atomic_write_manifest(emitted_entries, out_manifest_path, allowed_root=out_root)

    total_clips = cs_clips + mono_clips
    total_duration_s = round(cs_duration_s + mono_duration_s, 6)
    summary = SpliceSynthSummary(
        output_dir=str(out_root),
        manifest_path=str(out_manifest_path),
        summary_path=str(out_summary_path),
        dataset_id=cfg.dataset_id,
        policy_mode=mode.value,
        seed=cfg.seed,
        cs_clips=cs_clips,
        mono_control_clips=mono_clips,
        total_clips=total_clips,
        cs_duration_s=round(cs_duration_s, 6),
        mono_control_duration_s=round(mono_duration_s, 6),
        total_duration_s=total_duration_s,
        mono_to_cs_clip_ratio=round(mono_clips / float(cs_clips), 6),
        mono_to_cs_duration_ratio=round(mono_duration_s / float(cs_duration_s), 6),
        pair_clip_counts=dict(sorted(pair_clip_counts.items())),
        pair_duration_s={k: round(v, 6) for k, v in sorted(pair_duration_s.items())},
        donor_counts_by_lang={k: len(v) for k, v in sorted(donors_by_lang.items())},
        skipped_donors=skipped_donors,
    )
    _atomic_write_json(out_summary_path, summary.to_dict())
    return summary


# ---------------------------------------------------------------------------
# Part 2: Dual-Text Intra-Word Hybrid CS Utterance Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HybridUtterance:
    """Dual-text intra-word hybrid code-switching utterance (Canon B ASR + spoken TTS)."""

    utterance_id: str
    asr_text: str
    tts_text: str
    words: tuple[WordSpan, ...]
    language: str = "cs"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.utterance_id, "utterance_id")
        _require_non_empty_str(self.asr_text, "asr_text")
        _require_non_empty_str(self.tts_text, "tts_text")
        _require_non_empty_str(self.language, "language")

    def to_dict(self) -> dict[str, Any]:
        return {
            "utterance_id": self.utterance_id,
            "asr_text": self.asr_text,
            "tts_text": self.tts_text,
            "words": [w.to_dict() for w in self.words],
            "language": self.language,
        }


# Typed token piece: (surface_text, lang, morph_type)
_TokenSpec = tuple[str, str, str]
_ClauseSpec = tuple[_TokenSpec, ...]

_SHOWCASE_CLAUSES: tuple[_ClauseSpec, ...] = (
    (
        ("Kubernetes-те", "en", "en_root_kk_sfx"),
        ("pod", "en", "en_pure"),
        ("құлап", "kk", "kk_pure"),
        ("қалды", "kk", "kk_pure"),
    ),
    (
        ("TikTok-та", "en", "en_root_kk_sfx"),
        ("жаңа", "kk", "kk_pure"),
        ("видео", "ru", "ru_pure"),
        ("көрдім", "kk", "kk_pure"),
    ),
    (
        ("API-дан", "en", "en_root_kk_sfx"),
        ("timeout", "en", "en_pure"),
        ("келіп", "kk", "kk_pure"),
        ("тұр", "kk", "kk_pure"),
    ),
    (
        ("Docker-де", "en", "en_root_kk_sfx"),
        ("контейнерді", "ru", "ru_root_kk_sfx"),
        ("іске", "kk", "kk_pure"),
        ("қостық", "kk", "kk_pure"),
    ),
    (
        ("Python-да", "en", "en_root_kk_sfx"),
        ("скрипт", "ru", "ru_pure"),
        ("жазып", "kk", "kk_pure"),
        ("шықтық", "kk", "kk_pure"),
    ),
    (
        ("GitHub-тан", "en", "en_root_kk_sfx"),
        ("соңғы", "kk", "kk_pure"),
        ("кодты", "ru", "ru_root_kk_sfx"),
        ("жүктедік", "kk", "kk_pure"),
    ),
    (
        ("бүгін", "kk", "kk_pure"),
        ("кешке", "kk", "kk_pure"),
        ("deploy", "en", "en_pure"),
        ("жасаймыз", "kk", "kk_pure"),
    ),
    (
        ("Pull", "en", "en_pure"),
        ("Request", "en", "en_pure"),
        ("жібердім", "kk", "kk_pure"),
    ),
    (
        ("deadline-ға", "en", "en_root_kk_sfx"),
        ("үлгермедік", "kk", "kk_pure"),
    ),
    (
        ("серверді", "ru", "ru_root_kk_sfx"),
        ("restart", "en", "en_pure"),
        ("жаса", "kk", "kk_pure"),
    ),
    (
        ("проблеманы", "ru", "ru_root_kk_sfx"),
        ("тез", "kk", "kk_pure"),
        ("шештік", "kk", "kk_pure"),
    ),
    (
        ("договорға", "ru", "ru_root_kk_sfx"),
        ("қол", "kk", "kk_pure"),
        ("қойдық", "kk", "kk_pure"),
    ),
    (
        ("WhatsApp-қа", "en", "en_root_kk_sfx"),
        ("құжатты", "kk", "kk_pure"),
        ("жіберші", "kk", "kk_pure"),
    ),
    (
        ("YouTube-та", "en", "en_root_kk_sfx"),
        ("қызықты", "kk", "kk_pure"),
        ("дәріс", "kk", "kk_pure"),
        ("көрдім", "kk", "kk_pure"),
    ),
    (
        ("Excel-де", "en", "en_root_kk_sfx"),
        ("барлық", "kk", "kk_pure"),
        ("сандарды", "kk", "kk_pure"),
        ("есептедік", "kk", "kk_pure"),
    ),
    (
        ("Zoom-да", "en", "en_root_kk_sfx"),
        ("meeting", "en", "en_pure"),
        ("басталды", "kk", "kk_pure"),
    ),
    (
        ("database-тен", "en", "en_root_kk_sfx"),
        ("қажетті", "kk", "kk_pure"),
        ("тізімді", "kk", "kk_pure"),
        ("алдық", "kk", "kk_pure"),
    ),
    (
        ("frontend-ті", "en", "en_root_kk_sfx"),
        ("толық", "kk", "kk_pure"),
        ("жаңарттық", "kk", "kk_pure"),
    ),
    (
        ("осы", "kk", "kk_pure"),
        ("sprint-те", "en", "en_root_kk_sfx"),
        ("негізгі", "kk", "kk_pure"),
        ("міндеттерді", "kk", "kk_pure"),
        ("бітірдік", "kk", "kk_pure"),
    ),
    (
        ("жаңа", "kk", "kk_pure"),
        ("release", "en", "en_pure"),
        ("шығардық", "kk", "kk_pure"),
    ),
    (
        ("AI-мен", "en", "en_root_kk_sfx"),
        ("күнделікті", "kk", "kk_pure"),
        ("жұмыс", "kk", "kk_pure"),
        ("істейміз", "kk", "kk_pure"),
    ),
    (
        ("командаға", "ru", "ru_root_kk_sfx"),
        ("тәжірибелі", "kk", "kk_pure"),
        ("IT-маман", "en", "en_root_kk_sfx"),
        ("керек", "kk", "kk_pure"),
    ),
    # Banking & Fintech KZ intra-word hybrid CS showcases
    (
        ("Kaspi-ден", "en", "en_root_kk_sfx"),
        ("Kaspi-ге", "en", "en_root_kk_sfx"),
        ("переводты", "ru", "ru_root_kk_sfx"),
        ("жылдам", "kk", "kk_pure"),
        ("жібердім", "kk", "kk_pure"),
    ),
    (
        ("картаны", "ru", "ru_root_kk_sfx"),
        ("бұғаттап,", "kk", "kk_pure"),
        ("картадан", "ru", "ru_root_kk_sfx"),
        ("балансты", "ru", "ru_root_kk_sfx"),
        ("тексердік", "kk", "kk_pure"),
    ),
    (
        ("счёттан", "ru", "ru_root_kk_sfx"),
        ("екінші", "kk", "kk_pure"),
        ("счётқа", "ru", "ru_root_kk_sfx"),
        ("переводтар", "ru", "ru_root_kk_sfx"),
        ("түсті", "kk", "kk_pure"),
    ),
    (
        ("кредитті", "ru", "ru_root_kk_sfx"),
        ("жауып,", "kk", "kk_pure"),
        ("жаңа", "kk", "kk_pure"),
        ("кредитке", "ru", "ru_root_kk_sfx"),
        ("өтініш", "kk", "kk_pure"),
        ("бердік", "kk", "kk_pure"),
    ),
    (
        ("депозитті", "ru", "ru_root_kk_sfx"),
        ("толтырып,", "kk", "kk_pure"),
        ("терминалда", "ru", "ru_root_kk_sfx"),
        ("чекті", "ru", "ru_root_kk_sfx"),
        ("алдық", "kk", "kk_pure"),
    ),
    (
        ("тарифті", "ru", "ru_root_kk_sfx"),
        ("ауыстырып,", "kk", "kk_pure"),
        ("лимитті", "ru", "ru_root_kk_sfx"),
        ("көтердік", "kk", "kk_pure"),
    ),
    (
        ("QR-мен", "en", "en_root_kk_sfx"),
        ("төлеп,", "kk", "kk_pure"),
        ("кешбэк-ті", "en", "en_root_kk_sfx"),
        ("алдық", "kk", "kk_pure"),
    ),
    (
        ("IBAN-ды", "en", "en_root_kk_sfx"),
        ("дұрыс", "kk", "kk_pure"),
        ("енгізіп", "kk", "kk_pure"),
        ("жіберіңіз", "kk", "kk_pure"),
    ),
    # E-Gov & Legal / Call-Center KZ intra-word hybrid CS showcases
    (
        ("ИИН-ді,", "ru", "ru_root_kk_sfx"),
        ("ЭЦП-мен", "ru", "ru_root_kk_sfx"),
        ("eGov-та", "en", "en_root_kk_sfx"),
        ("растадық", "kk", "kk_pure"),
    ),
    (
        ("ЦОН-да", "ru", "ru_root_kk_sfx"),
        ("справканы", "ru", "ru_root_kk_sfx"),
        ("он", "kk", "kk_pure"),
        ("минутта", "ru", "ru_root_kk_sfx"),
        ("алдым", "kk", "kk_pure"),
    ),
    (
        ("договорды", "ru", "ru_root_kk_sfx"),
        ("оқып,", "kk", "kk_pure"),
        ("заявканы", "ru", "ru_root_kk_sfx"),
        ("тіркедік", "kk", "kk_pure"),
    ),
    (
        ("номерді", "ru", "ru_root_kk_sfx"),
        ("айтып,", "kk", "kk_pure"),
        ("операторға", "ru", "ru_root_kk_sfx"),
        ("қосылдым", "kk", "kk_pure"),
    ),
    (
        ("поддержкаға", "ru", "ru_root_kk_sfx"),
        ("логинді,", "ru", "ru_root_kk_sfx"),
        ("парольді", "ru", "ru_root_kk_sfx"),
        ("сұрадық", "kk", "kk_pure"),
    ),
    (
        ("SMS-пен", "en", "en_root_kk_sfx"),
        ("кодты", "ru", "ru_root_kk_sfx"),
        ("алып,", "kk", "kk_pure"),
        ("подписканы", "ru", "ru_root_kk_sfx"),
        ("өшірдік", "kk", "kk_pure"),
    ),
)

_TIME_OPENERS: tuple[_ClauseSpec, ...] = (
    (("Бүгін", "kk", "kk_pure"),),
    (("Кеше", "kk", "kk_pure"),),
    (("Ертең", "kk", "kk_pure"),),
    (("Қазір", "kk", "kk_pure"),),
    (("Таңертең", "kk", "kk_pure"),),
    (("Кешке", "kk", "kk_pure"),),
    (("Жаңа", "kk", "kk_pure"), ("ғана", "kk", "kk_pure")),
    (("Түстен", "kk", "kk_pure"), ("кейін", "kk", "kk_pure")),
    (("Осы", "kk", "kk_pure"), ("аптада", "kk", "kk_pure")),
    (("Келесі", "kk", "kk_pure"), ("аптада", "kk", "kk_pure")),
    (("Өткен", "kk", "kk_pure"), ("айда", "kk", "kk_pure")),
    (("Түскі", "kk", "kk_pure"), ("үзілісте", "kk", "kk_pure")),
    (("Жұмыстан", "kk", "kk_pure"), ("кейін", "kk", "kk_pure")),
    (("Сағат", "kk", "kk_pure"), ("онда", "kk", "kk_pure")),
    (("Сағат", "kk", "kk_pure"), ("үште", "kk", "kk_pure")),
    (("Короче,", "ru", "ru_pure"),),
    (("Вообще,", "ru", "ru_pure"),),
    (("Срочно", "ru", "ru_pure"),),
    (("Точно", "ru", "ru_pure"),),
    (("Давай", "ru", "ru_pure"), ("бүгін", "kk", "kk_pure")),
    (("Ладно,", "ru", "ru_pure"), ("қазір", "kk", "kk_pure")),
    (("Кстати,", "ru", "ru_pure"), ("кеше", "kk", "kk_pure")),
    (("Значит,", "ru", "ru_pure"), ("ертең", "kk", "kk_pure")),
    (("Әзірге", "kk", "kk_pure"),),
)

_ACTORS: tuple[_ClauseSpec, ...] = (
    (("біз", "kk", "kk_pure"),),
    (("мен", "kk", "kk_pure"),),
    (("команда", "ru", "ru_pure"),),
    (("әріптестер", "kk", "kk_pure"),),
    (("инженерлер", "ru", "ru_root_kk_sfx"),),
    (("менеджер", "ru", "ru_pure"),),
    (("директор", "ru", "ru_pure"),),
    (("разработчиктер", "ru", "ru_root_kk_sfx"),),
    (("аналитиктер", "ru", "ru_root_kk_sfx"),),
    (("IT-маман", "en", "en_root_kk_sfx"),),
    (("devops", "en", "en_pure"), ("маманы", "kk", "kk_pure")),
    (("QA", "en", "en_pure"), ("инженері", "ru", "ru_root_kk_sfx")),
    (("дизайнер", "ru", "ru_pure"),),
    (("клиент", "ru", "ru_pure"),),
    (("бөлім", "kk", "kk_pure"), ("басшысы", "kk", "kk_pure")),
    (("біздің", "kk", "kk_pure"), ("топ", "kk", "kk_pure")),
    (("жаңа", "kk", "kk_pure"), ("қызметкер", "kk", "kk_pure")),
    (("стажер", "ru", "ru_pure"),),
)

# Family 1: DevOps / Infra / Coding EN-KK hybrids + objects + predicates
_INFRA_HYBRIDS: tuple[_TokenSpec, ...] = (
    ("Kubernetes-те", "en", "en_root_kk_sfx"),
    ("Docker-де", "en", "en_root_kk_sfx"),
    ("Python-да", "en", "en_root_kk_sfx"),
    ("GitHub-тан", "en", "en_root_kk_sfx"),
    ("GitLab-та", "en", "en_root_kk_sfx"),
    ("API-дан", "en", "en_root_kk_sfx"),
    ("API-ға", "en", "en_root_kk_sfx"),
    ("database-тен", "en", "en_root_kk_sfx"),
    ("database-те", "en", "en_root_kk_sfx"),
    ("Linux-та", "en", "en_root_kk_sfx"),
    ("PostgreSQL-ден", "en", "en_root_kk_sfx"),
    ("AWS-те", "en", "en_root_kk_sfx"),
    ("CI-да", "en", "en_root_kk_sfx"),
    ("pipeline-да", "en", "en_root_kk_sfx"),
    ("cluster-де", "en", "en_root_kk_sfx"),
    ("backend-те", "en", "en_root_kk_sfx"),
    ("frontend-ті", "en", "en_root_kk_sfx"),
    ("endpoint-тен", "en", "en_root_kk_sfx"),
    ("webhook-тан", "en", "en_root_kk_sfx"),
    ("TypeScript-те", "en", "en_root_kk_sfx"),
    ("JavaScript-те", "en", "en_root_kk_sfx"),
    ("SQL-мен", "en", "en_root_kk_sfx"),
    ("JSON-нан", "en", "en_root_kk_sfx"),
    ("GPU-де", "en", "en_root_kk_sfx"),
    ("CLI-мен", "en", "en_root_kk_sfx"),
)

_INFRA_OBJECTS: tuple[_ClauseSpec, ...] = (
    (("pod", "en", "en_pure"), ("қатесін", "kk", "kk_pure")),
    (("timeout", "en", "en_pure"), ("мәселесін", "kk", "kk_pure")),
    (("контейнерді", "ru", "ru_root_kk_sfx"),),
    (("серверді", "ru", "ru_root_kk_sfx"),),
    (("скриптті", "ru", "ru_root_kk_sfx"),),
    (("жаңа", "kk", "kk_pure"), ("сервисті", "ru", "ru_root_kk_sfx")),
    (("логтарды", "ru", "ru_root_kk_sfx"),),
    (("кодты", "ru", "ru_root_kk_sfx"),),
    (("проблеманы", "ru", "ru_root_kk_sfx"),),
    (("кэшті", "ru", "ru_root_kk_sfx"),),
    (("деректерді", "kk", "kk_pure"),),
    (("модельді", "ru", "ru_root_kk_sfx"),),
    (("индексті", "ru", "ru_root_kk_sfx"),),
    (("миграцияны", "ru", "ru_root_kk_sfx"),),
    (("тесттерді", "ru", "ru_root_kk_sfx"),),
    (("параметрлерді", "ru", "ru_root_kk_sfx"),),
)

_INFRA_VERBS: tuple[_ClauseSpec, ...] = (
    (("тексердік", "kk", "kk_pure"),),
    (("жаңарттық", "kk", "kk_pure"),),
    (("жөндедік", "kk", "kk_pure"),),
    (("іске", "kk", "kk_pure"), ("қостық", "kk", "kk_pure")),
    (("deploy", "en", "en_pure"), ("жасадық", "kk", "kk_pure")),
    (("restart", "en", "en_pure"), ("жасадық", "kk", "kk_pure")),
    (("debug", "en", "en_pure"), ("жасап", "kk", "kk_pure"), ("шықтық", "kk", "kk_pure")),
    (("refactor", "en", "en_pure"), ("жасауымыз", "kk", "kk_pure"), ("керек", "kk", "kk_pure")),
    (
        ("rollback", "en", "en_pure"),
        ("жасауға", "kk", "kk_pure"),
        ("тура", "kk", "kk_pure"),
        ("келді", "kk", "kk_pure"),
    ),
    (("оңтайландырдық", "kk", "kk_pure"),),
    (("жүктеп", "kk", "kk_pure"), ("алдық", "kk", "kk_pure")),
    (("қайта", "kk", "kk_pure"), ("баптадық", "kk", "kk_pure")),
    (("толық", "kk", "kk_pure"), ("шештік", "kk", "kk_pure")),
    (("мониторингке", "ru", "ru_root_kk_sfx"), ("қостық", "kk", "kk_pure")),
)

# Family 2: Agile / Product / Software delivery
_AGILE_ITEMS: tuple[_ClauseSpec, ...] = (
    (("Pull", "en", "en_pure"), ("Request", "en", "en_pure")),
    (("Code", "en", "en_pure"), ("Review", "en", "en_pure")),
    (("жаңа", "kk", "kk_pure"), ("release", "en", "en_pure")),
    (("шұғыл", "kk", "kk_pure"), ("hotfix", "en", "en_pure")),
    (("соңғы", "kk", "kk_pure"), ("commit", "en", "en_pure")),
    (("келесі", "kk", "kk_pure"), ("sprint-те", "en", "en_root_kk_sfx")),
    (("осы", "kk", "kk_pure"), ("sprint-те", "en", "en_root_kk_sfx")),
    (("deadline-ға", "en", "en_root_kk_sfx"),),
    (("backlog-тан", "en", "en_root_kk_sfx"), ("тапсырма", "kk", "kk_pure")),
    (("roadmap-ті", "en", "en_root_kk_sfx"),),
    (("benchmark", "en", "en_pure"), ("нәтижесін", "kk", "kk_pure")),
    (("dashboard-та", "en", "en_root_kk_sfx"), ("есеп", "kk", "kk_pure")),
    (("MVP", "en", "en_pure"), ("нұсқасын", "kk", "kk_pure")),
    (("branch-ты", "en", "en_root_kk_sfx"),),
    (("merge", "en", "en_pure"), ("сұранысын", "kk", "kk_pure")),
    (("feedback", "en", "en_pure"), ("пікірлерін", "kk", "kk_pure")),
)

_AGILE_ACTIONS: tuple[_ClauseSpec, ...] = (
    (("жібердім", "kk", "kk_pure"),),
    (("дайындап", "kk", "kk_pure"), ("қойдық", "kk", "kk_pure")),
    (("шығардық", "kk", "kk_pure"),),
    (("аяқтап", "kk", "kk_pure"), ("бітірдік", "kk", "kk_pure")),
    (("үлгермедік", "kk", "kk_pure"),),
    (("келісіп", "kk", "kk_pure"), ("алдық", "kk", "kk_pure")),
    (("талқылап", "kk", "kk_pure"), ("шықтық", "kk", "kk_pure")),
    (("deploy", "en", "en_pure"), ("жасаймыз", "kk", "kk_pure")),
    (("қайта", "kk", "kk_pure"), ("қарау", "kk", "kk_pure"), ("керек", "kk", "kk_pure")),
    (("бекіттік", "kk", "kk_pure"),),
    (("тексеріп", "kk", "kk_pure"), ("жібердік", "kk", "kk_pure")),
    (("жаңартып", "kk", "kk_pure"), ("қойдым", "kk", "kk_pure")),
)

# Family 3: Business / Office / RU-root + KK-suffix + Tool EN-KK hybrids
_BUSINESS_RU_KK: tuple[_ClauseSpec, ...] = (
    (("проблеманы", "ru", "ru_root_kk_sfx"), ("шештік", "kk", "kk_pure")),
    (("договорға", "ru", "ru_root_kk_sfx"), ("қол", "kk", "kk_pure"), ("қойдық", "kk", "kk_pure")),
    (("документтерді", "ru", "ru_root_kk_sfx"), ("жинадық", "kk", "kk_pure")),
    (("бюджетті", "ru", "ru_root_kk_sfx"), ("бекіттік", "kk", "kk_pure")),
    (("отчетты", "ru", "ru_root_kk_sfx"), ("дайындадық", "kk", "kk_pure")),
    (("клиентпен", "ru", "ru_root_kk_sfx"), ("сөйлестік", "kk", "kk_pure")),
    (("заявканы", "ru", "ru_root_kk_sfx"), ("қабылдадық", "kk", "kk_pure")),
    (("контрактты", "ru", "ru_root_kk_sfx"), ("тексердік", "kk", "kk_pure")),
    (
        ("офисте", "ru", "ru_root_kk_sfx"),
        ("жиналыс", "kk", "kk_pure"),
        ("өткіздік", "kk", "kk_pure"),
    ),
    (("менеджермен", "ru", "ru_root_kk_sfx"), ("кеңестік", "kk", "kk_pure")),
    (("проектті", "ru", "ru_root_kk_sfx"), ("тапсырдық", "kk", "kk_pure")),
    (("тарифті", "ru", "ru_root_kk_sfx"), ("ауыстырдық", "kk", "kk_pure")),
    (("балансты", "ru", "ru_root_kk_sfx"), ("тексердік", "kk", "kk_pure")),
    (("комиссияны", "ru", "ru_root_kk_sfx"), ("есептедік", "kk", "kk_pure")),
    (("ситуацияны", "ru", "ru_root_kk_sfx"), ("талдадық", "kk", "kk_pure")),
)

_WORKPLACE_TOOLS: tuple[_ClauseSpec, ...] = (
    (("Excel-де", "en", "en_root_kk_sfx"), ("есептедік", "kk", "kk_pure")),
    (("WhatsApp-қа", "en", "en_root_kk_sfx"), ("жіберші", "kk", "kk_pure")),
    (
        ("Zoom-да", "en", "en_root_kk_sfx"),
        ("meeting", "en", "en_pure"),
        ("басталды", "kk", "kk_pure"),
    ),
    (
        ("Slack-те", "en", "en_root_kk_sfx"),
        ("хабарлама", "kk", "kk_pure"),
        ("қалдырдым", "kk", "kk_pure"),
    ),
    (
        ("Jira-да", "en", "en_root_kk_sfx"),
        ("статусын", "ru", "ru_root_kk_sfx"),
        ("ауыстырдық", "kk", "kk_pure"),
    ),
    (
        ("Notion-да", "en", "en_root_kk_sfx"),
        ("жазба", "kk", "kk_pure"),
        ("қостық", "kk", "kk_pure"),
    ),
    (
        ("Figma-да", "en", "en_root_kk_sfx"),
        ("макетті", "ru", "ru_root_kk_sfx"),
        ("көрдік", "kk", "kk_pure"),
    ),
    (
        ("Telegram-нан", "en", "en_root_kk_sfx"),
        ("файл", "ru", "ru_pure"),
        ("келді", "kk", "kk_pure"),
    ),
    (
        ("AI-мен", "en", "en_root_kk_sfx"),
        ("мәтінді", "kk", "kk_pure"),
        ("өңдедік", "kk", "kk_pure"),
    ),
    (
        ("ChatGPT-мен", "en", "en_root_kk_sfx"),
        ("жоспар", "kk", "kk_pure"),
        ("құрдық", "kk", "kk_pure"),
    ),
    (
        ("VPN-мен", "en", "en_root_kk_sfx"),
        ("желіге", "kk", "kk_pure"),
        ("қосылдық", "kk", "kk_pure"),
    ),
    (("SLA", "en", "en_pure"), ("талаптарын", "kk", "kk_pure"), ("орындадық", "kk", "kk_pure")),
    (("KPI", "en", "en_pure"), ("көрсеткішін", "kk", "kk_pure"), ("көтердік", "kk", "kk_pure")),
    (
        ("compliance", "en", "en_pure"),
        ("тексерісінен", "kk", "kk_pure"),
        ("өттік", "kk", "kk_pure"),
    ),
    (
        ("onboarding", "en", "en_pure"),
        ("процесін", "ru", "ru_root_kk_sfx"),
        ("жеңілдеттік", "kk", "kk_pure"),
    ),
)

# Family 4: Social media / everyday digital CS
_SOCIAL_HYBRIDS: tuple[_TokenSpec, ...] = (
    ("TikTok-та", "en", "en_root_kk_sfx"),
    ("YouTube-та", "en", "en_root_kk_sfx"),
    ("Instagram-да", "en", "en_root_kk_sfx"),
    ("WhatsApp-қа", "en", "en_root_kk_sfx"),
    ("WhatsApp-та", "en", "en_root_kk_sfx"),
    ("Telegram-да", "en", "en_root_kk_sfx"),
    ("Threads-те", "en", "en_root_kk_sfx"),
    ("LinkedIn-де", "en", "en_root_kk_sfx"),
    ("Facebook-та", "en", "en_root_kk_sfx"),
    ("Android-те", "en", "en_root_kk_sfx"),
    ("iOS-та", "en", "en_root_kk_sfx"),
)

_SOCIAL_TOPICS: tuple[_ClauseSpec, ...] = (
    (("жаңа", "kk", "kk_pure"), ("видео", "ru", "ru_pure")),
    (("қызықты", "kk", "kk_pure"), ("podcast", "en", "en_pure")),
    (("пайдалы", "kk", "kk_pure"), ("content", "en", "en_pure")),
    (("соңғы", "kk", "kk_pure"), ("stories", "en", "en_pure")),
    (("жаңа", "kk", "kk_pure"), ("trend", "en", "en_pure")),
    (("тікелей", "kk", "kk_pure"), ("stream", "en", "en_pure")),
    (("қысқа", "kk", "kk_pure"), ("сұхбат", "kk", "kk_pure")),
    (("жаңа", "kk", "kk_pure"), ("update", "en", "en_pure")),
    (("маркетинг", "ru", "ru_pure"), ("жарнамасын", "kk", "kk_pure")),
    (("стартап", "ru", "ru_pure"), ("туралы", "kk", "kk_pure"), ("жазба", "kk", "kk_pure")),
    (("fintech", "en", "en_pure"), ("жаңалықтарын", "kk", "kk_pure")),
    (("cashback", "en", "en_pure"), ("шарттарын", "kk", "kk_pure")),
    (("блогердің", "ru", "ru_root_kk_sfx"), ("постын", "ru", "ru_root_kk_sfx")),
    (("IT-маман", "en", "en_root_kk_sfx"), ("кеңесін", "kk", "kk_pure")),
)

_SOCIAL_VERBS: tuple[_ClauseSpec, ...] = (
    (("көрдім", "kk", "kk_pure"),),
    (("бөлістім", "kk", "kk_pure"),),
    (("жарияладық", "kk", "kk_pure"),),
    (("оқып", "kk", "kk_pure"), ("шықтым", "kk", "kk_pure")),
    (("жіберші", "kk", "kk_pure"),),
    (("сақтап", "kk", "kk_pure"), ("қойдым", "kk", "kk_pure")),
    (("талқыладық", "kk", "kk_pure"),),
    (("қарап", "kk", "kk_pure"), ("отырмыз", "kk", "kk_pure")),
    (("тауып", "kk", "kk_pure"), ("алдым", "kk", "kk_pure")),
    (("ұсындым", "kk", "kk_pure"),),
)

_CONNECTORS: tuple[_ClauseSpec, ...] = (
    (("және", "kk", "kk_pure"),),
    (("сосын", "kk", "kk_pure"),),
    (("бірақ", "kk", "kk_pure"),),
    (("себебі", "kk", "kk_pure"),),
    (("сондықтан", "kk", "kk_pure"),),
    (("ал", "kk", "kk_pure"), ("кейін", "kk", "kk_pure")),
    (("енді", "kk", "kk_pure"),),
    (("одан", "kk", "kk_pure"), ("кейін", "kk", "kk_pure")),
)

_FOLLOWUP_TAILS: tuple[_ClauseSpec, ...] = (
    (("бәрі", "kk", "kk_pure"), ("дұрыс", "kk", "kk_pure"), ("істеді", "kk", "kk_pure")),
    (("уақыт", "kk", "kk_pure"), ("үнемдедік", "kk", "kk_pure")),
    (("нәтиже", "kk", "kk_pure"), ("жақсы", "kk", "kk_pure"), ("болды", "kk", "kk_pure")),
    (("клиент", "ru", "ru_pure"), ("риза", "kk", "kk_pure"), ("болды", "kk", "kk_pure")),
    (("қателік", "kk", "kk_pure"), ("қайталанбады", "kk", "kk_pure")),
    (("support", "en", "en_pure"), ("бөліміне", "kk", "kk_pure"), ("хабарладық", "kk", "kk_pure")),
    (("команда", "ru", "ru_pure"), ("қолдады", "kk", "kk_pure")),
    (("жұмыс", "kk", "kk_pure"), ("жылдамдады", "kk", "kk_pure")),
    (("ешқандай", "kk", "kk_pure"), ("кідіріс", "kk", "kk_pure"), ("болмады", "kk", "kk_pure")),
    (("тексеріс", "kk", "kk_pure"), ("сәтті", "kk", "kk_pure"), ("өтті", "kk", "kk_pure")),
    (("сапасы", "kk", "kk_pure"), ("жоғары", "kk", "kk_pure"), ("болды", "kk", "kk_pure")),
    (("келесі", "kk", "kk_pure"), ("кезеңге", "kk", "kk_pure"), ("өттік", "kk", "kk_pure")),
)

# Family 5: Banking & Fintech KZ intra-word hybrids
_BANKING_HYBRIDS: tuple[_TokenSpec, ...] = (
    ("Kaspi-ден", "en", "en_root_kk_sfx"),
    ("Kaspi-ге", "en", "en_root_kk_sfx"),
    ("QR-мен", "en", "en_root_kk_sfx"),
    ("IBAN-ды", "en", "en_root_kk_sfx"),
    ("cashback-ті", "en", "en_root_kk_sfx"),
    ("картаны", "ru", "ru_root_kk_sfx"),
    ("картадан", "ru", "ru_root_kk_sfx"),
    ("счёттан", "ru", "ru_root_kk_sfx"),
    ("счётқа", "ru", "ru_root_kk_sfx"),
    ("терминалда", "ru", "ru_root_kk_sfx"),
)

_BANKING_OBJECTS: tuple[_ClauseSpec, ...] = (
    (("балансты", "ru", "ru_root_kk_sfx"),),
    (("переводты", "ru", "ru_root_kk_sfx"),),
    (("переводтар", "ru", "ru_root_kk_sfx"), ("тізімін", "kk", "kk_pure")),
    (("кредитті", "ru", "ru_root_kk_sfx"),),
    (("кредитке", "ru", "ru_root_kk_sfx"), ("өтінімді", "kk", "kk_pure")),
    (("депозитті", "ru", "ru_root_kk_sfx"),),
    (("чекті", "ru", "ru_root_kk_sfx"),),
    (("тарифті", "ru", "ru_root_kk_sfx"),),
    (("лимитті", "ru", "ru_root_kk_sfx"),),
    (("cashback-ті", "en", "en_root_kk_sfx"),),
    (("IBAN-ды", "en", "en_root_kk_sfx"),),
    (("картаны", "ru", "ru_root_kk_sfx"),),
)

_BANKING_VERBS: tuple[_ClauseSpec, ...] = (
    (("тексердік", "kk", "kk_pure"),),
    (("растадық", "kk", "kk_pure"),),
    (("жібердім", "kk", "kk_pure"),),
    (("ауыстырдық", "kk", "kk_pure"),),
    (("көтердік", "kk", "kk_pure"),),
    (("толтырдық", "kk", "kk_pure"),),
    (("төледік", "kk", "kk_pure"),),
    (("алдық", "kk", "kk_pure"),),
    (("жауып", "kk", "kk_pure"), ("тастадық", "kk", "kk_pure")),
    (("сақтап", "kk", "kk_pure"), ("қойдық", "kk", "kk_pure")),
    (("қайта", "kk", "kk_pure"), ("есептедік", "kk", "kk_pure")),
    (("толық", "kk", "kk_pure"), ("жаңарттық", "kk", "kk_pure")),
)

# Family 6: E-Gov, Legal & Call-Center KZ intra-word hybrids
_EGOV_HYBRIDS: tuple[_TokenSpec, ...] = (
    ("ИИН-ді", "ru", "ru_root_kk_sfx"),
    ("ЭЦП-мен", "ru", "ru_root_kk_sfx"),
    ("eGov-та", "en", "en_root_kk_sfx"),
    ("ЦОН-да", "ru", "ru_root_kk_sfx"),
    ("SMS-пен", "en", "en_root_kk_sfx"),
    ("операторға", "ru", "ru_root_kk_sfx"),
    ("поддержкаға", "ru", "ru_root_kk_sfx"),
)

_EGOV_OBJECTS: tuple[_ClauseSpec, ...] = (
    (("договорды", "ru", "ru_root_kk_sfx"),),
    (("заявканы", "ru", "ru_root_kk_sfx"),),
    (("справканы", "ru", "ru_root_kk_sfx"),),
    (("номерді", "ru", "ru_root_kk_sfx"),),
    (("логинді", "ru", "ru_root_kk_sfx"),),
    (("парольді", "ru", "ru_root_kk_sfx"),),
    (("кодты", "ru", "ru_root_kk_sfx"),),
    (("подписканы", "ru", "ru_root_kk_sfx"),),
    (("ИИН-ді", "ru", "ru_root_kk_sfx"),),
    (("өтініш", "kk", "kk_pure"), ("парағын", "kk", "kk_pure")),
)

_EGOV_VERBS: tuple[_ClauseSpec, ...] = (
    (("тіркедік", "kk", "kk_pure"),),
    (("растадық", "kk", "kk_pure"),),
    (("жібердім", "kk", "kk_pure"),),
    (("алдық", "kk", "kk_pure"),),
    (("өшірдік", "kk", "kk_pure"),),
    (("тексердік", "kk", "kk_pure"),),
    (("қалпына", "kk", "kk_pure"), ("келтірдік", "kk", "kk_pure")),
    (("айтып", "kk", "kk_pure"), ("бердім", "kk", "kk_pure")),
    (("жаңартып", "kk", "kk_pure"), ("алдық", "kk", "kk_pure")),
    (("қосып", "kk", "kk_pure"), ("қойдық", "kk", "kk_pure")),
)

# KZ banking/e-gov stem overrides applied before tts_pronunciation_frontend so TTS
# pronounces Kazakhstan-specific acronyms naturally with zero Latin or hyphens.
_HYBRID_TTS_STEM_OVERRIDES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?<![A-Za-z0-9\u0400-\u04FF])QR(?![A-Za-z0-9\u0400-\u04FF])", re.IGNORECASE),
        "кюар",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9\u0400-\u04FF])IBAN(?![A-Za-z0-9\u0400-\u04FF])", re.IGNORECASE),
        "айбан",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9\u0400-\u04FF])eGov(?![A-Za-z0-9\u0400-\u04FF])", re.IGNORECASE),
        "егоф",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9\u0400-\u04FF])ЭЦП(?![A-Za-z0-9\u0400-\u04FF])", re.IGNORECASE),
        "эцэпэ",
    ),
)
_CYR_HYPHEN_AFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9\u0400-\u04FF])([\u0400-\u04FF]+)"
    r"[\-\u2010\u2011\u2012\u2013\u2014]([\u0400-\u04FF]+)"
    r"(?![A-Za-z0-9\u0400-\u04FF])"
)
_CYR_ACRONYM_RE = re.compile(r"(?<![\u0400-\u04FF])[А-ЯЁӘҒҚҢӨҰҮҺІ]{2,}(?![\u0400-\u04FF])")


def _render_hybrid_tts_text(asr_text: str) -> str:
    """Convert Canon B mixed-script ``asr_text`` to hyphen-free spoken Cyrillic for TTS."""
    prepared = asr_text
    for pattern, replacement in _HYBRID_TTS_STEM_OVERRIDES:
        prepared = pattern.sub(replacement, prepared)
    spoken = tts_pronunciation_frontend(prepared)
    spoken = _CYR_HYPHEN_AFFIX_RE.sub(lambda m: f"{m.group(1).lower()}{m.group(2).lower()}", spoken)
    spoken = _CYR_ACRONYM_RE.sub(lambda m: m.group(0).lower(), spoken)
    return spoken


def _classify_fallback_word(token: str) -> tuple[str, str]:
    """Classify a single normalized token when tag alignment needs a fallback."""
    has_lat = bool(_LATIN_RE.search(token))
    has_cyr = bool(_CYRILLIC_RE.search(token))
    if has_lat and has_cyr:
        return ("en", "en_root_kk_sfx")
    if has_lat:
        return ("en", "en_pure")
    return ("kk", "kk_pure")


def _assemble_hybrid_utterance(
    utterance_id: str,
    token_specs: Sequence[_TokenSpec],
) -> HybridUtterance:
    """Normalize ``token_specs`` into a dual-text Canon B ``HybridUtterance``."""
    raw_words: list[str] = []
    expanded_specs: list[_TokenSpec] = []
    for surface, lang, morph_type in token_specs:
        for piece in surface.strip().split():
            if piece:
                raw_words.append(piece)
                expanded_specs.append((piece, lang, morph_type))

    if raw_words:
        first_tok = raw_words[0]
        if first_tok and first_tok[0].islower() and not _LATIN_RE.match(first_tok[0]):
            raw_words[0] = first_tok[0].upper() + first_tok[1:]

    raw_sentence = " ".join(raw_words)
    asr_text = normalize_text(
        raw_sentence, mode="mixed", preserve_case=True, preserve_punctuation=True
    )
    tts_text = _render_hybrid_tts_text(asr_text)

    asr_tokens = asr_text.split()
    word_spans: list[WordSpan] = []
    if len(asr_tokens) == len(expanded_specs):
        for asr_tok, (_, lang, morph_type) in zip(asr_tokens, expanded_specs, strict=True):
            word_spans.append(
                WordSpan(
                    text=asr_tok,
                    start=0.0,
                    end=0.0,
                    lang=lang,
                    cs_active=True,
                    morph_type=morph_type,
                    token_type="word",  # noqa: S106
                )
            )
    else:
        for asr_tok in asr_tokens:
            lang, morph_type = _classify_fallback_word(asr_tok)
            word_spans.append(
                WordSpan(
                    text=asr_tok,
                    start=0.0,
                    end=0.0,
                    lang=lang,
                    cs_active=True,
                    morph_type=morph_type,
                    token_type="word",  # noqa: S106
                )
            )

    return HybridUtterance(
        utterance_id=utterance_id,
        asr_text=asr_text,
        tts_text=tts_text,
        words=tuple(word_spans),
        language="cs",
    )


def _sample_clause_tokens(rng: random.Random, family: int) -> list[_TokenSpec]:
    """Sample a single grammatical Kazakh-matrix CS sentence from ``family``."""
    opener = _TIME_OPENERS[rng.randrange(len(_TIME_OPENERS))]
    actor = _ACTORS[rng.randrange(len(_ACTORS))]

    if family == 0:
        # DevOps / Cloud / Coding EN-KK hybrid + optional followup
        hybrid = (_INFRA_HYBRIDS[rng.randrange(len(_INFRA_HYBRIDS))],)
        obj = _INFRA_OBJECTS[rng.randrange(len(_INFRA_OBJECTS))]
        verb = _INFRA_VERBS[rng.randrange(len(_INFRA_VERBS))]
        tokens = [*opener, *actor, *hybrid, *obj, *verb]
        if rng.random() < 0.45:
            conn = _CONNECTORS[rng.randrange(len(_CONNECTORS))]
            tail = _FOLLOWUP_TAILS[rng.randrange(len(_FOLLOWUP_TAILS))]
            tokens.extend([*conn, *tail])
        return tokens

    if family == 1:
        # Agile / Delivery + optional workplace tool clause
        item = _AGILE_ITEMS[rng.randrange(len(_AGILE_ITEMS))]
        action = _AGILE_ACTIONS[rng.randrange(len(_AGILE_ACTIONS))]
        tokens = [*opener, *actor, *item, *action]
        if rng.random() < 0.55:
            conn = _CONNECTORS[rng.randrange(len(_CONNECTORS))]
            tool = _WORKPLACE_TOOLS[rng.randrange(len(_WORKPLACE_TOOLS))]
            tokens.extend([*conn, *tool])
        return tokens

    if family == 2:
        # Business RU-root+KK-suffix + connector + EN-KK tool hybrid
        biz = _BUSINESS_RU_KK[rng.randrange(len(_BUSINESS_RU_KK))]
        conn_idx = rng.randrange(len(_CONNECTORS))
        conn = _CONNECTORS[conn_idx]
        tool = _WORKPLACE_TOOLS[rng.randrange(len(_WORKPLACE_TOOLS))]
        tokens = [*opener, *actor, *biz, *conn, *tool]
        if rng.random() < 0.35:
            conn2_idx = (conn_idx + 1 + rng.randrange(len(_CONNECTORS) - 1)) % len(_CONNECTORS)
            conn2 = _CONNECTORS[conn2_idx]
            tail = _FOLLOWUP_TAILS[rng.randrange(len(_FOLLOWUP_TAILS))]
            tokens.extend([*conn2, *tail])
        return tokens

    if family == 3:
        # Social media / Digital EN-KK hybrid + optional followup
        social = (_SOCIAL_HYBRIDS[rng.randrange(len(_SOCIAL_HYBRIDS))],)
        topic = _SOCIAL_TOPICS[rng.randrange(len(_SOCIAL_TOPICS))]
        verb = _SOCIAL_VERBS[rng.randrange(len(_SOCIAL_VERBS))]
        tokens = [*opener, *actor, *social, *topic, *verb]
        if rng.random() < 0.45:
            conn = _CONNECTORS[rng.randrange(len(_CONNECTORS))]
            tail = _FOLLOWUP_TAILS[rng.randrange(len(_FOLLOWUP_TAILS))]
            tokens.extend([*conn, *tail])
        return tokens

    if family == 5:
        # Banking & Fintech KZ intra-word hybrids + optional followup
        bank_h = (_BANKING_HYBRIDS[rng.randrange(len(_BANKING_HYBRIDS))],)
        obj = _BANKING_OBJECTS[rng.randrange(len(_BANKING_OBJECTS))]
        verb = _BANKING_VERBS[rng.randrange(len(_BANKING_VERBS))]
        tokens = [*opener, *actor, *bank_h, *obj, *verb]
        if rng.random() < 0.45:
            conn = _CONNECTORS[rng.randrange(len(_CONNECTORS))]
            tail = _FOLLOWUP_TAILS[rng.randrange(len(_FOLLOWUP_TAILS))]
            tokens.extend([*conn, *tail])
        return tokens

    if family == 6:
        # E-Gov, Legal & Call-Center KZ intra-word hybrids + optional followup
        egov_h = (_EGOV_HYBRIDS[rng.randrange(len(_EGOV_HYBRIDS))],)
        obj = _EGOV_OBJECTS[rng.randrange(len(_EGOV_OBJECTS))]
        verb = _EGOV_VERBS[rng.randrange(len(_EGOV_VERBS))]
        tokens = [*opener, *actor, *egov_h, *obj, *verb]
        if rng.random() < 0.45:
            conn = _CONNECTORS[rng.randrange(len(_CONNECTORS))]
            tail = _FOLLOWUP_TAILS[rng.randrange(len(_FOLLOWUP_TAILS))]
            tokens.extend([*conn, *tail])
        return tokens

    # family == 4: Compound Showcase + Workplace/Infra second clause (high richness)
    showcase = _SHOWCASE_CLAUSES[rng.randrange(len(_SHOWCASE_CLAUSES))]
    conn_idx = rng.randrange(len(_CONNECTORS))
    conn = _CONNECTORS[conn_idx]
    second = (
        _WORKPLACE_TOOLS[rng.randrange(len(_WORKPLACE_TOOLS))]
        if rng.random() < 0.5
        else _BUSINESS_RU_KK[rng.randrange(len(_BUSINESS_RU_KK))]
    )
    if rng.random() < 0.5:
        return [*opener, *actor, *showcase, *conn, *second]
    conn2_idx = (conn_idx + 1 + rng.randrange(len(_CONNECTORS) - 1)) % len(_CONNECTORS)
    conn2 = _CONNECTORS[conn2_idx]
    tail = _FOLLOWUP_TAILS[rng.randrange(len(_FOLLOWUP_TAILS))]
    return [*opener, *showcase, *conn, *second, *conn2, *tail]


MAX_HYBRID_CS_UTTERANCES: int = (
    len(_SHOWCASE_CLAUSES)
    + (
        len(_TIME_OPENERS)
        * len(_ACTORS)
        * len(_INFRA_HYBRIDS)
        * len(_INFRA_OBJECTS)
        * len(_INFRA_VERBS)
        * (1 + len(_CONNECTORS) * len(_FOLLOWUP_TAILS))
    )
    + (
        len(_TIME_OPENERS)
        * len(_ACTORS)
        * len(_AGILE_ITEMS)
        * len(_AGILE_ACTIONS)
        * (1 + len(_CONNECTORS) * len(_WORKPLACE_TOOLS))
    )
    + (
        len(_TIME_OPENERS)
        * len(_ACTORS)
        * len(_BUSINESS_RU_KK)
        * len(_CONNECTORS)
        * len(_WORKPLACE_TOOLS)
        * (1 + max(1, len(_CONNECTORS) - 1) * len(_FOLLOWUP_TAILS))
    )
    + (
        len(_TIME_OPENERS)
        * len(_ACTORS)
        * len(_SOCIAL_HYBRIDS)
        * len(_SOCIAL_TOPICS)
        * len(_SOCIAL_VERBS)
        * (1 + len(_CONNECTORS) * len(_FOLLOWUP_TAILS))
    )
    + (
        len(_TIME_OPENERS)
        * len(_SHOWCASE_CLAUSES)
        * len(_CONNECTORS)
        * (len(_WORKPLACE_TOOLS) + len(_BUSINESS_RU_KK))
        * (len(_ACTORS) + max(1, len(_CONNECTORS) - 1) * len(_FOLLOWUP_TAILS))
    )
    + (
        len(_TIME_OPENERS)
        * len(_ACTORS)
        * len(_BANKING_HYBRIDS)
        * len(_BANKING_OBJECTS)
        * len(_BANKING_VERBS)
        * (1 + len(_CONNECTORS) * len(_FOLLOWUP_TAILS))
    )
    + (
        len(_TIME_OPENERS)
        * len(_ACTORS)
        * len(_EGOV_HYBRIDS)
        * len(_EGOV_OBJECTS)
        * len(_EGOV_VERBS)
        * (1 + len(_CONNECTORS) * len(_FOLLOWUP_TAILS))
    )
)


def generate_hybrid_cs_utterances(
    count: int,
    *,
    seed: int = 42,
) -> list[HybridUtterance]:
    """Deterministically generate ``count`` unique dual-text hybrid CS utterances.

    Every emitted ``HybridUtterance`` contains:
    - Canon B Mixed-Script ``asr_text`` (via ``normalize_text(..., mode="mixed")``)
    - Pure spoken Cyrillic ``tts_text`` (via ``tts_pronunciation_frontend(asr_text)``)
    - Aligned ``WordSpan`` morphology annotations (``en_root_kk_sfx``, ``ru_root_kk_sfx``,
      ``en_pure``, ``ru_pure``, ``kk_pure``)

    Supports generating from 1 up to 50,000+ strictly unique utterances with zero duplicates.
    """
    n_target = _require_strict_int(count, "count", min_value=1)
    if n_target > MAX_HYBRID_CS_UTTERANCES:
        raise ValueError(
            f"Requested count={n_target} exceeds combinatorial capacity "
            f"MAX_HYBRID_CS_UTTERANCES={MAX_HYBRID_CS_UTTERANCES}."
        )
    rng_seed = _require_strict_int(seed, "seed")
    rng = random.Random(rng_seed)  # noqa: S311

    results: list[HybridUtterance] = []
    seen_keys: set[str] = set()

    # Seed with shuffled canonical showcase clauses first so small counts cover key hybrids.
    showcase_indices = list(range(len(_SHOWCASE_CLAUSES)))
    rng.shuffle(showcase_indices)
    for sc_idx in showcase_indices:
        if len(results) >= n_target:
            break
        utt = _assemble_hybrid_utterance(
            f"hybrid_cs_{len(results):06d}",
            _SHOWCASE_CLAUSES[sc_idx],
        )
        dedup_key = utt.asr_text.lower()
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            results.append(utt)

    max_attempts = max(n_target * 20, 5_000)
    attempts = 0
    while len(results) < n_target and attempts < max_attempts:
        family = attempts % 7
        attempts += 1
        token_specs = _sample_clause_tokens(rng, family)
        utt = _assemble_hybrid_utterance(f"hybrid_cs_{len(results):06d}", token_specs)
        dedup_key = utt.asr_text.lower()
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        results.append(utt)

    if len(results) < n_target:
        raise RuntimeError(
            f"Unable to generate {n_target} unique hybrid CS utterances "
            f"(produced {len(results)} after {attempts} attempts)."
        )
    return results


# ---------------------------------------------------------------------------
# Part 3: Pluggable TTS Hybrid CS Synthesis Pipeline
# ---------------------------------------------------------------------------


@runtime_checkable
class TTSSynthesizer(Protocol):
    """Protocol for pluggable voice-cloning TTS backends."""

    def synthesize(
        self,
        tts_text: str,
        ref_audio_path: Path,
        ref_text: str,
        language: str,
    ) -> tuple[Any, int]: ...


class Qwen3TTSBackend:
    """Lazy-loaded Qwen3-TTS voice-cloning backend (Apache-2.0, 24 kHz -> 16 kHz mono).

    Supports both Hugging Face Hub IDs (``Qwen/Qwen3-TTS-12Hz-1.7B-Base``) and local
    model directories (e.g. ``/path/to/qwen3-tts``). Imports ``torch``
    and ``qwen_tts`` lazily via ``importlib.import_module`` only on first synthesis call.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_QWEN3_TTS_MODEL,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        target_sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
    ) -> None:
        self.model_path: str = _require_non_empty_str(str(model_path), "model_path")
        self.device: str = _require_non_empty_str(device, "device")
        dtype_clean = _require_non_empty_str(dtype, "dtype")
        if dtype_clean not in _ALLOWED_TORCH_DTYPES:
            allowed = ", ".join(sorted(_ALLOWED_TORCH_DTYPES))
            raise ValueError(
                f"Unsupported dtype {dtype_clean!r} for Qwen3TTSBackend; "
                f"expected one of {{{allowed}}}."
            )
        self.dtype: str = dtype_clean
        self.attn_implementation: str | None = (
            _require_non_empty_str(attn_implementation, "attn_implementation")
            if attn_implementation is not None
            else None
        )
        self.target_sample_rate_hz: int = _require_strict_int(
            target_sample_rate_hz, "target_sample_rate_hz", min_value=8_000
        )
        self._model: Any | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            torch_mod: Any = importlib.import_module("torch")
            qwen_tts_mod: Any = importlib.import_module("qwen_tts")
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependencies 'torch' and 'qwen_tts' are required for Qwen3TTSBackend. "
                "Install with: pip install torch qwen-tts"
            ) from exc

        torch_dtype = getattr(torch_mod, self.dtype, None)
        if torch_dtype is None:
            raise ValueError(f"Unsupported torch dtype for Qwen3TTSBackend: {self.dtype!r}.")

        load_kwargs: dict[str, Any] = {
            "device_map": self.device,
            "dtype": torch_dtype,
        }
        if self.attn_implementation is not None:
            load_kwargs["attn_implementation"] = self.attn_implementation

        try:
            self._model = qwen_tts_mod.Qwen3TTSModel.from_pretrained(self.model_path, **load_kwargs)
        except TypeError:
            fallback_kwargs = dict(load_kwargs)
            fallback_kwargs.pop("dtype", None)
            fallback_kwargs["torch_dtype"] = torch_dtype
            self._model = qwen_tts_mod.Qwen3TTSModel.from_pretrained(
                self.model_path, **fallback_kwargs
            )
        return self._model

    def synthesize(
        self,
        tts_text: str,
        ref_audio_path: Path,
        ref_text: str,
        language: str,
    ) -> tuple[Any, int]:
        """Generate voice-cloned mono audio resampled to ``target_sample_rate_hz``."""
        clean_text = _require_non_empty_str(tts_text, "tts_text")
        model = self._ensure_loaded()
        resolved_lang = _QWEN3_TTS_LANG_MAP.get(language.strip().lower(), "Auto")

        wavs, sr = model.generate_voice_clone(
            text=clean_text,
            language=resolved_lang,
            ref_audio=str(ref_audio_path),
            ref_text=ref_text,
        )
        raw_audio = wavs[0] if isinstance(wavs, (list, tuple)) and len(wavs) > 0 else wavs

        orig_sr = _require_sample_rate(sr, "sample_rate_hz")
        np_mod = _try_import_numpy()
        mono = _to_mono_float_sequence(raw_audio, np_mod=np_mod, allow_non_finite=False)
        if len(mono) == 0:
            raise ValueError("Qwen3TTSBackend generated an empty audio waveform.")
        if orig_sr != self.target_sample_rate_hz:
            mono = _resample_mono_audio(
                mono,
                orig_sr,
                self.target_sample_rate_hz,
                np_mod=np_mod,
                sanitize_non_finite=False,
            )
            _ensure_all_finite(mono, np_mod=np_mod)
            return mono, self.target_sample_rate_hz
        return mono, orig_sr


@dataclass(frozen=True, slots=True)
class TTSSynthSummary:
    """Structured accounting returned by ``synthesize_tts_hybrid_cs``."""

    output_dir: str
    manifest_path: str
    summary_path: str
    dataset_id: str
    policy_mode: str
    seed: int
    total_requested: int
    kept_clips: int
    dropped_cer: int
    dropped_synth_error: int
    total_duration_s: float
    mean_roundtrip_cer: float | None
    max_roundtrip_cer: float
    ref_donors_available: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _distribute_word_spans_over_duration(
    words: Sequence[WordSpan],
    *,
    duration_s: float,
    speaker: str | None = None,
) -> tuple[WordSpan, ...]:
    """Project placeholder ``WordSpan`` tags onto monotonic ``[0.0, duration_s]`` spans."""
    if not words:
        return ()
    weights = [max(1, len(w.text)) for w in words]
    total_w = float(sum(weights))
    elapsed = 0.0
    cursor = 0.0
    out: list[WordSpan] = []
    for idx, (word, wt) in enumerate(zip(words, weights, strict=True)):
        w_start = round(max(cursor, min(duration_s * (elapsed / total_w), duration_s)), 6)
        elapsed += float(wt)
        if idx == len(words) - 1:
            w_end = round(max(w_start, duration_s), 6)
        else:
            w_end = round(max(w_start, min(duration_s * (elapsed / total_w), duration_s)), 6)
        w_start = min(w_start, duration_s)
        w_end = min(max(w_start, w_end), duration_s)
        out.append(
            WordSpan(
                text=word.text,
                start=w_start,
                end=w_end,
                lang=word.lang,
                cs_active=word.cs_active,
                morph_type=word.morph_type,
                speaker=speaker or word.speaker,
                token_type=word.token_type,
            )
        )
        cursor = w_end
    return tuple(out)


def _compute_script_agnostic_roundtrip_cer(
    utterance_id: str,
    ref_asr_text: str,
    hyp_text: str,
) -> float:
    """Compute script-agnostic Cyrillic CER between reference ASR target and roundtrip ASR."""
    ref_cyr = normalize_text(
        ref_asr_text,
        mode="cyrillic",
        preserve_punctuation=False,
        preserve_case=False,
    )
    if not ref_cyr.strip():
        return 1.0
    hyp_cyr = normalize_text(
        hyp_text,
        mode="cyrillic",
        preserve_punctuation=False,
        preserve_case=False,
    )
    return compute_cer(
        [EvalSample(sample_id=utterance_id, ref_text=ref_cyr, hyp_text=hyp_cyr)],
        script_agnostic=True,
    )


def _needs_ref_audio_slice(ref_path: Path, ref_donor: AudioManifestEntry) -> bool:
    """Return True if ``ref_donor`` represents a sub-segment of ``ref_path``."""
    if ref_donor.audio_offset_s > 0.0:
        return True
    file_dur = _probe_audio_duration_s(ref_path)
    return file_dur is not None and file_dur > ref_donor.duration_s + 0.05


def synthesize_tts_hybrid_cs(
    utterances: Sequence[HybridUtterance],
    ref_manifest: Path | str,
    output_dir: Path | str,
    *,
    synthesizer: TTSSynthesizer,
    audio_root: Path | str | None = None,
    roundtrip_asr_fn: Callable[[Path], str] | None = None,
    max_roundtrip_cer: float = 0.20,
    dataset_id: str = DEFAULT_TTS_DATASET_ID,
    seed: int = 42,
    policy_mode: PolicyMode = PolicyMode.COMMERCIAL_CLEAN,
) -> TTSSynthSummary:
    """Synthesize voice-cloned hybrid CS utterances using dual-text ASR/TTS targets.

    - Enforces the Clean-Room license gate on ``ref_manifest`` BEFORE touching any audio or
      invoking ``synthesizer`` (zero Aralas / RED voice donors).
    - Feeds ``utt.tts_text`` (spoken Cyrillic) to ``synthesizer`` (materializing a cleaned
      temporary reference slice whenever ``ref_donor`` is a sub-segment of a longer file).
    - Optionally filters clips via ``roundtrip_asr_fn`` using script-agnostic Cyrillic CER
      ``<= max_roundtrip_cer`` (deleting rejected WAVs).
    - Stores **Canon B Mixed-Script ``utt.asr_text``** as the ASR training target in
      ``tts_cs_train.jsonl`` and writes ``tts_synth_summary.json`` atomically.
    """
    max_cer = _require_finite_float(
        max_roundtrip_cer, "max_roundtrip_cer", min_value=0.0, max_value=1.0
    )
    ds_id = _require_non_empty_str(dataset_id, "dataset_id")
    rng_seed = _require_strict_int(seed, "seed")
    mode = _coerce_policy_mode(policy_mode)

    ref_manifest_path = Path(ref_manifest).resolve()
    resolved_audio_root = (
        Path(audio_root).resolve() if audio_root is not None else ref_manifest_path.parent.resolve()
    )
    out_root = _validate_safe_output_dir(
        output_dir,
        expected_files=("tts_cs_train.jsonl", "tts_synth_summary.json"),
    )

    # Validate unique utterance_ids upfront to prevent WAV filename collisions/deletions.
    seen_utt_ids: set[str] = set()
    for utt in utterances:
        if utt.utterance_id in seen_utt_ids:
            raise ValueError(f"Duplicate utterance_id in utterances: {utt.utterance_id!r}.")
        seen_utt_ids.add(utt.utterance_id)

    # Step 1: Load ref_manifest and enforce Clean-Room gate BEFORE touching audio or TTS.
    ref_entries = list(read_manifest_jsonl(ref_manifest_path, allowed_root=resolved_audio_root))
    if not ref_entries:
        raise ValueError(f"Reference manifest {ref_manifest_path} contains no entries.")
    validate_clean_room_entries(ref_entries, policy_mode=mode)

    # Prefer natural 2-12s voice-cloning reference clips; fall back to all valid refs.
    preferred_refs = [e for e in ref_entries if 2.0 <= e.duration_s <= 12.0 and e.text.strip()]
    donor_pool = preferred_refs if preferred_refs else [e for e in ref_entries if e.text.strip()]
    if not donor_pool:
        raise ValueError(f"Reference manifest {ref_manifest_path} has no usable voice donors.")

    donor_pool.sort(key=lambda e: e.id)
    rng = random.Random(rng_seed)  # noqa: S311
    rng.shuffle(donor_pool)

    out_root.mkdir(parents=True, exist_ok=True)
    emitted_entries: list[AudioManifestEntry] = []
    dropped_cer = 0
    dropped_synth_error = 0
    total_duration_s = 0.0
    cer_scores: list[float] = []

    np_mod = _try_import_numpy()

    for idx, utt in enumerate(utterances):
        ref_donor = donor_pool[idx % len(donor_pool)]
        ref_audio_path = validate_safe_audio_path(
            ref_donor.audio_path, allowed_root=resolved_audio_root
        )

        tmp_ref_path: Path | None = None
        try:
            synth_ref_path = ref_audio_path
            if _needs_ref_audio_slice(ref_audio_path, ref_donor):
                ref_slice = _read_audio_mono_16k(
                    ref_audio_path,
                    offset_s=ref_donor.audio_offset_s,
                    duration_s=ref_donor.duration_s,
                    target_sr=TARGET_SAMPLE_RATE_HZ,
                )
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".ref_slice_",
                    suffix=".wav",
                    dir=str(out_root),
                )
                os.close(fd)
                tmp_ref_path = Path(tmp_name)
                _write_pcm16_wav_atomic(
                    ref_slice, tmp_ref_path, sample_rate_hz=TARGET_SAMPLE_RATE_HZ
                )
                synth_ref_path = tmp_ref_path

            raw_samples, raw_sr = synthesizer.synthesize(
                utt.tts_text,
                synth_ref_path,
                ref_donor.text,
                utt.language,
            )
            sr_int = _require_sample_rate(raw_sr, "sample_rate_hz")
            mono = _to_mono_float_sequence(raw_samples, np_mod=np_mod, allow_non_finite=False)
            if len(mono) == 0:
                dropped_synth_error += 1
                continue
            if sr_int != TARGET_SAMPLE_RATE_HZ:
                mono = _resample_mono_audio(
                    mono,
                    sr_int,
                    TARGET_SAMPLE_RATE_HZ,
                    np_mod=np_mod,
                    sanitize_non_finite=False,
                )
                _ensure_all_finite(mono, np_mod=np_mod)
        except Exception as exc:
            logger.warning("TTS synthesis failed for %s: %s", utt.utterance_id, exc)
            dropped_synth_error += 1
            continue
        finally:
            if tmp_ref_path is not None:
                tmp_ref_path.unlink(missing_ok=True)

        rel_wav_path, dest_wav_path = _sanitize_clip_path(utt.utterance_id, out_root)
        try:
            actual_duration_s = _write_pcm16_wav_atomic(
                mono,
                dest_wav_path,
                sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            )
        except Exception as exc:
            logger.warning("WAV write failed for %s: %s", utt.utterance_id, exc)
            dest_wav_path.unlink(missing_ok=True)
            dropped_synth_error += 1
            continue

        roundtrip_cer: float | None = None
        if roundtrip_asr_fn is not None:
            try:
                hyp_text = roundtrip_asr_fn(dest_wav_path)
                roundtrip_cer = _compute_script_agnostic_roundtrip_cer(
                    utt.utterance_id,
                    utt.asr_text,
                    hyp_text,
                )
            except Exception as exc:
                logger.warning("Roundtrip ASR failed for %s: %s", utt.utterance_id, exc)
                dest_wav_path.unlink(missing_ok=True)
                dropped_cer += 1
                continue

            if not math.isfinite(roundtrip_cer) or roundtrip_cer > max_cer:
                dest_wav_path.unlink(missing_ok=True)
                dropped_cer += 1
                continue
            cer_scores.append(roundtrip_cer)

        speaker_tag = ref_donor.speakers[0] if ref_donor.speakers else None
        timed_words = _distribute_word_spans_over_duration(
            utt.words,
            duration_s=actual_duration_s,
            speaker=speaker_tag,
        )

        meta: dict[str, Any] = {
            "synth_kind": "tts_hybrid_cs",
            "tts_text": utt.tts_text,
            "ref_donor_id": ref_donor.id,
            "ref_donor_dataset": ref_donor.dataset,
            "cs_scope": "intra_word_and_intra_sentential",
        }
        if roundtrip_cer is not None:
            meta["roundtrip_cer"] = round(roundtrip_cer, 6)

        entry = AudioManifestEntry(
            id=utt.utterance_id,
            audio_path=rel_wav_path,
            duration_s=actual_duration_s,
            text=utt.asr_text,
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            split="train",
            dataset=ds_id,
            language=utt.language,
            speakers=ref_donor.speakers,
            words=timed_words,
            metadata=meta,
        )
        emitted_entries.append(entry)
        total_duration_s += actual_duration_s

    out_manifest_path = out_root / "tts_cs_train.jsonl"
    out_summary_path = out_root / "tts_synth_summary.json"
    _atomic_write_manifest(emitted_entries, out_manifest_path, allowed_root=out_root)

    mean_cer = round(sum(cer_scores) / float(len(cer_scores)), 6) if cer_scores else None
    summary = TTSSynthSummary(
        output_dir=str(out_root),
        manifest_path=str(out_manifest_path),
        summary_path=str(out_summary_path),
        dataset_id=ds_id,
        policy_mode=mode.value,
        seed=rng_seed,
        total_requested=len(utterances),
        kept_clips=len(emitted_entries),
        dropped_cer=dropped_cer,
        dropped_synth_error=dropped_synth_error,
        total_duration_s=round(total_duration_s, 6),
        mean_roundtrip_cer=mean_cer,
        max_roundtrip_cer=max_cer,
        ref_donors_available=len(donor_pool),
    )
    _atomic_write_json(out_summary_path, summary.to_dict())
    return summary


# ---------------------------------------------------------------------------
# Part 4: Clean-Room Long-Form Utterance Stitcher (12-26 s Domain Bridge)
# ---------------------------------------------------------------------------

_UNKNOWN_SPEAKER_BUCKET: str = "__unknown_speaker__"


@dataclass(frozen=True, slots=True)
class LongStitchConfig:
    """Strictly validated configuration for stitching short Clean-Room utterances."""

    target_hours: float = 40.0
    min_target_s: float = 12.0
    max_target_s: float = 26.0
    pause_ms_min: int = 250
    pause_ms_max: int = 750
    same_speaker_only: bool = True
    allow_unknown_speaker_fallback: bool = False
    policy_mode: PolicyMode = PolicyMode.COMMERCIAL_CLEAN
    seed: int = 42
    min_donor_duration_s: float = 2.0
    max_donor_duration_s: float = 10.0
    min_utterances_per_stitch: int = 2
    max_utterances_per_stitch: int = 5
    fade_ms: float = 15.0
    noise_std_range: tuple[float, float] = (0.0005, 0.0020)
    target_rms: float = 0.08
    dataset_id: str = DEFAULT_LONG_STITCH_DATASET_ID

    def __post_init__(self) -> None:
        coerced_mode = _coerce_policy_mode(self.policy_mode)
        object.__setattr__(self, "policy_mode", coerced_mode)
        self.validate()

    def validate(self) -> None:
        """Enforce duration, pause, speaker-grouping, acoustic, and policy invariants."""
        _require_finite_float(self.target_hours, "target_hours", min_value=0.0, strict_min=True)
        min_t = _require_finite_float(
            self.min_target_s, "min_target_s", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.max_target_s, "max_target_s", min_value=min_t)
        p_min = _require_strict_int(self.pause_ms_min, "pause_ms_min", min_value=0)
        _require_strict_int(self.pause_ms_max, "pause_ms_max", min_value=p_min)
        if not isinstance(self.same_speaker_only, bool):
            raise ValueError(
                f"same_speaker_only must be a boolean, got {type(self.same_speaker_only).__name__}."
            )
        if not isinstance(self.allow_unknown_speaker_fallback, bool):
            raise ValueError(
                "allow_unknown_speaker_fallback must be a boolean, "
                f"got {type(self.allow_unknown_speaker_fallback).__name__}."
            )
        _coerce_policy_mode(self.policy_mode)
        _require_strict_int(self.seed, "seed")
        min_d = _require_finite_float(
            self.min_donor_duration_s, "min_donor_duration_s", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.max_donor_duration_s, "max_donor_duration_s", min_value=min_d)
        min_u = _require_strict_int(
            self.min_utterances_per_stitch, "min_utterances_per_stitch", min_value=2
        )
        _require_strict_int(
            self.max_utterances_per_stitch, "max_utterances_per_stitch", min_value=min_u
        )
        fade = _require_finite_float(self.fade_ms, "fade_ms", min_value=0.0)
        if fade >= min_d * 500.0:
            raise ValueError(
                f"fade_ms ({fade}) must be < min_donor_duration_s * 500 ({min_d * 500.0})."
            )
        if not isinstance(self.noise_std_range, tuple) or len(self.noise_std_range) != 2:
            raise ValueError("noise_std_range must be a 2-tuple (min_std, max_std).")
        n_lo = _require_finite_float(self.noise_std_range[0], "noise_std_range[0]", min_value=0.0)
        _require_finite_float(
            self.noise_std_range[1],
            "noise_std_range[1]",
            min_value=n_lo,
            max_value=1.0,
            strict_max=True,
        )
        _require_finite_float(
            self.target_rms,
            "target_rms",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_non_empty_str(self.dataset_id, "dataset_id")


@dataclass(frozen=True, slots=True)
class LongStitchSummary:
    """Structured accounting returned by ``stitch_long_form_utterances``."""

    output_dir: str
    manifest_path: str
    summary_path: str
    dataset_id: str
    policy_mode: str
    seed: int
    same_speaker_only: bool
    stitched_clips: int
    total_duration_s: float
    mean_duration_s: float
    groups_available: int
    skipped_donors: int
    mean_utterances_per_stitch: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _render_multi_segment_waveform(
    segments: Sequence[Any],
    pauses_s: Sequence[float],
    *,
    sample_rate_hz: int,
    target_rms: float,
    fade_ms: float,
    noise_std: float,
    noise_seed: int,
) -> tuple[Any, list[float], list[float], float]:
    """Concatenate 2+ donor waveforms via RMS matching, raised-cosine fades, pauses & noise."""
    if len(segments) < 2 or len(pauses_s) != len(segments) - 1:
        raise ValueError("Expected N >= 2 segments and N - 1 pause durations.")

    np_mod = _try_import_numpy()
    fade_samples_cfg = max(0, int(round(fade_ms * sample_rate_hz / 1000.0)))
    pause_sample_counts = [max(0, int(round(p * sample_rate_hz))) for p in pauses_s]

    if np_mod is not None:
        parts: list[Any] = []
        seg_durs_s: list[float] = []
        actual_pauses_s: list[float] = []

        for idx, raw_seg in enumerate(segments):
            arr = np_mod.asarray(raw_seg, dtype=np_mod.float32).reshape(-1).copy()
            rms = float(np_mod.sqrt(np_mod.mean(arr * arr))) if arr.size > 0 else 0.0
            if rms > 1e-6:
                arr *= target_rms / rms
            f_len = min(fade_samples_cfg, arr.size // 2)
            if f_len > 0:
                ramp = 0.5 * (
                    1.0 - np_mod.cos(np_mod.linspace(0.0, math.pi, f_len, dtype=np_mod.float32))
                )
                arr[:f_len] *= ramp
                arr[-f_len:] *= ramp[::-1]
            parts.append(arr)
            seg_durs_s.append(arr.size / float(sample_rate_hz))
            if idx < len(pause_sample_counts):
                p_cnt = pause_sample_counts[idx]
                if p_cnt > 0:
                    parts.append(np_mod.zeros(p_cnt, dtype=np_mod.float32))
                actual_pauses_s.append(p_cnt / float(sample_rate_hz))

        combined = np_mod.concatenate(parts)
        if noise_std > 0.0:
            np_rng = np_mod.random.default_rng(noise_seed)
            combined = combined + np_rng.normal(0.0, noise_std, size=combined.size).astype(
                np_mod.float32
            )
        combined = np_mod.clip(combined, -0.99, 0.99)
        return combined, seg_durs_s, actual_pauses_s, combined.size / float(sample_rate_hz)

    def _prep_stdlib(seq: Sequence[float]) -> list[float]:
        out = [float(x) for x in seq]
        n = len(out)
        if n == 0:
            return out
        rms = math.sqrt(sum(x * x for x in out) / float(n))
        if rms > 1e-6:
            scale = target_rms / rms
            out = [x * scale for x in out]
        f_len = min(fade_samples_cfg, n // 2)
        if f_len > 0:
            denom = float(max(1, f_len - 1))
            for idx in range(f_len):
                gain = 0.5 * (1.0 - math.cos(math.pi * idx / denom))
                out[idx] *= gain
                out[n - 1 - idx] *= gain
        return out

    combined_list: list[float] = []
    seg_durs_s = []
    actual_pauses_s = []
    for idx, raw_seg in enumerate(segments):
        seg = _prep_stdlib(raw_seg)
        combined_list.extend(seg)
        seg_durs_s.append(len(seg) / float(sample_rate_hz))
        if idx < len(pause_sample_counts):
            p_cnt = pause_sample_counts[idx]
            if p_cnt > 0:
                combined_list.extend([0.0] * p_cnt)
            actual_pauses_s.append(p_cnt / float(sample_rate_hz))

    if noise_std > 0.0:
        py_rng = random.Random(noise_seed)  # noqa: S311
        combined_list = [
            max(-0.99, min(0.99, v + py_rng.gauss(0.0, noise_std))) for v in combined_list
        ]
    else:
        combined_list = [max(-0.99, min(0.99, v)) for v in combined_list]
    return combined_list, seg_durs_s, actual_pauses_s, len(combined_list) / float(sample_rate_hz)


def _group_can_reach_target(
    pool: Sequence[AudioManifestEntry],
    cfg: LongStitchConfig,
) -> bool:
    if len(pool) < cfg.min_utterances_per_stitch:
        return False
    p_lo = cfg.pause_ms_min / 1000.0
    p_hi = cfg.pause_ms_max / 1000.0
    durs = sorted(e.duration_s for e in pool)
    min_possible = sum(durs[: cfg.min_utterances_per_stitch]) + (
        (cfg.min_utterances_per_stitch - 1) * p_lo
    )
    if min_possible > cfg.max_target_s:
        return False
    max_k = min(cfg.max_utterances_per_stitch, len(durs))
    max_possible = sum(durs[-max_k:]) + ((max_k - 1) * p_hi)
    return max_possible >= cfg.min_target_s


def _pick_stitch_sequence(
    pool: Sequence[AudioManifestEntry],
    cfg: LongStitchConfig,
    rng: random.Random,
    *,
    seen_sequences: set[tuple[str, ...]] | None = None,
) -> tuple[list[AudioManifestEntry], list[float]] | None:
    """Select 2-5 distinct utterances and pauses hitting ``[min_target_s, max_target_s]``."""
    p_lo = cfg.pause_ms_min / 1000.0
    p_hi = cfg.pause_ms_max / 1000.0
    max_k = min(cfg.max_utterances_per_stitch, len(pool))
    seen = seen_sequences if seen_sequences is not None else set()

    for attempt in range(64):
        candidates = list(pool)
        if attempt < 48:
            rng.shuffle(candidates)
        else:
            candidates.sort(key=lambda e: e.duration_s, reverse=(attempt % 2 == 0))
            if attempt >= 52:
                rng.shuffle(candidates[: max(2, len(candidates) // 2)])

        chosen: list[AudioManifestEntry] = []
        pauses: list[float] = []
        total_s = 0.0

        for cand in candidates:
            if len(chosen) >= max_k:
                break
            if not chosen:
                if cand.duration_s <= cfg.max_target_s:
                    chosen.append(cand)
                    total_s = cand.duration_s
                continue

            max_pause_fit = cfg.max_target_s - total_s - cand.duration_s
            if max_pause_fit < p_lo:
                continue
            safe_hi = max_pause_fit - 0.001 if max_pause_fit - 0.001 >= p_lo else max_pause_fit
            hi = min(p_hi, safe_hi)
            pause_s = rng.uniform(p_lo, hi)
            chosen.append(cand)
            pauses.append(pause_s)
            total_s += pause_s + cand.duration_s

            if (
                len(chosen) >= cfg.min_utterances_per_stitch
                and cfg.min_target_s <= total_s <= cfg.max_target_s
                and (len(chosen) >= max_k or rng.random() < 0.65)
            ):
                seq_key = tuple(d.id for d in chosen)
                if seq_key not in seen:
                    return chosen, pauses

        if (
            len(chosen) >= cfg.min_utterances_per_stitch
            and cfg.min_target_s <= total_s <= cfg.max_target_s
        ):
            seq_key = tuple(d.id for d in chosen)
            if seq_key not in seen:
                return chosen, pauses
    return None


def _join_punctuated_texts(texts: Sequence[str]) -> str:
    """Join punctuated utterance transcripts preserving exact marks and single spacing."""
    parts = [t.strip() for t in texts if t.strip()]
    return " ".join(parts)


def stitch_long_form_utterances(
    source_manifest: Path | str,
    output_dir: Path | str,
    *,
    audio_root: Path | str | None = None,
    config: LongStitchConfig | None = None,
) -> LongStitchSummary:
    """Stitch short Clean-Room utterances (2-10 s) into natural 12-26 s punctuated clips.

    Enforces ``validate_clean_room_entries`` fail-closed BEFORE reading any audio file.
    Groups eligible utterances by ``(dataset, language, speaker_id)`` when
    ``same_speaker_only=True`` (falling back gracefully to a shared bucket when
    ``speaker_id`` is missing), renders 2-5 utterances through RMS matching, raised-cosine
    fades, realistic pauses, and subtle room noise, and writes ``long_stitch_train.jsonl``
    plus ``long_stitch_summary.json`` atomically.
    """
    cfg = config or LongStitchConfig()
    mode = _coerce_policy_mode(cfg.policy_mode)

    src_manifest_raw = Path(source_manifest)
    _reject_symlink_path(src_manifest_raw, "source_manifest")
    if audio_root is not None:
        _reject_symlink_path(Path(audio_root), "audio_root")

    manifest_path = src_manifest_raw.resolve()
    resolved_audio_root = (
        Path(audio_root).resolve() if audio_root is not None else manifest_path.parent.resolve()
    )
    out_root = _validate_safe_output_dir(
        output_dir,
        expected_files=("long_stitch_train.jsonl", "long_stitch_summary.json"),
    )

    # Step 1: Stream-read manifest metadata (no audio files opened yet).
    entries = list(read_manifest_jsonl(manifest_path, allowed_root=resolved_audio_root))
    if not entries:
        raise ValueError(f"Source manifest {manifest_path} contains no entries.")

    # Step 2: Fail-closed Clean-Room gate BEFORE touching any audio file!
    validate_clean_room_entries(entries, policy_mode=mode)

    seen_donor_ids: set[str] = set()
    for entry in entries:
        if entry.id in seen_donor_ids:
            raise ValueError(
                f"Duplicate donor entry id in source manifest {manifest_path}: {entry.id!r}."
            )
        seen_donor_ids.add(entry.id)

    # Step 3: Filter short Clean-Room utterances & group by (dataset, language, speaker_id).
    groups: dict[tuple[str, str, str], list[AudioManifestEntry]] = defaultdict(list)
    skipped_donors = 0
    for entry in entries:
        if not (cfg.min_donor_duration_s <= entry.duration_s <= cfg.max_donor_duration_s):
            skipped_donors += 1
            continue
        if not entry.text.strip():
            skipped_donors += 1
            continue
        ds_key = (entry.dataset or "").strip()
        lang_key = _normalize_donor_language(entry.language) or (
            entry.language.strip().lower() if entry.language else "unknown"
        )
        unique_entry_speakers = tuple(dict.fromkeys(s.strip() for s in entry.speakers if s.strip()))
        if cfg.same_speaker_only:
            if len(unique_entry_speakers) == 1:
                spk_key = unique_entry_speakers[0]
            elif len(unique_entry_speakers) == 0 and cfg.allow_unknown_speaker_fallback:
                spk_key = _UNKNOWN_SPEAKER_BUCKET
            else:
                skipped_donors += 1
                continue
        else:
            spk_key = "__any_speaker__"
        groups[(ds_key, lang_key, spk_key)].append(entry)

    rng = random.Random(cfg.seed)  # noqa: S311
    active_group_keys: list[tuple[str, str, str]] = []
    for gkey in sorted(groups.keys()):
        pool = groups[gkey]
        pool.sort(key=lambda e: e.id)
        if _group_can_reach_target(pool, cfg):
            rng.shuffle(pool)
            active_group_keys.append(gkey)

    if not active_group_keys:
        raise ValueError(
            "No eligible speaker/language groups can produce stitched utterances in "
            f"[{cfg.min_target_s}, {cfg.max_target_s}] s from donors in "
            f"[{cfg.min_donor_duration_s}, {cfg.max_donor_duration_s}] s."
        )

    audio_cache: OrderedDict[str, Any] = OrderedDict()

    def _load_donor_audio(entry: AudioManifestEntry) -> Any:
        cached = audio_cache.get(entry.id)
        if cached is not None:
            audio_cache.move_to_end(entry.id)
            return cached
        resolved_wav = validate_safe_audio_path(entry.audio_path, allowed_root=resolved_audio_root)
        wav = _read_audio_mono_16k(
            resolved_wav,
            offset_s=entry.audio_offset_s,
            duration_s=entry.duration_s,
            target_sr=TARGET_SAMPLE_RATE_HZ,
        )
        audio_cache[entry.id] = wav
        if len(audio_cache) > _MAX_AUDIO_CACHE_ENTRIES:
            audio_cache.popitem(last=False)
        return wav

    out_root.mkdir(parents=True, exist_ok=True)
    emitted_entries: list[AudioManifestEntry] = []
    target_total_s = cfg.target_hours * 3600.0
    total_duration_s = 0.0
    total_utts_stitched = 0
    dead_groups: set[tuple[str, str, str]] = set()
    seen_sequences_by_group: dict[tuple[str, str, str], set[tuple[str, ...]]] = defaultdict(set)
    bound_misses_by_group: dict[tuple[str, str, str], int] = defaultdict(int)
    rr_idx = 0

    while total_duration_s < target_total_s and len(dead_groups) < len(active_group_keys):
        gkey = active_group_keys[rr_idx % len(active_group_keys)]
        rr_idx += 1
        if gkey in dead_groups:
            continue

        seen_group_seqs = seen_sequences_by_group[gkey]
        selection = _pick_stitch_sequence(
            groups[gkey],
            cfg,
            rng,
            seen_sequences=seen_group_seqs,
        )
        if selection is None:
            dead_groups.add(gkey)
            continue

        chosen_donors, pauses_s = selection
        seq_key = tuple(d.id for d in chosen_donors)
        wavs = [_load_donor_audio(d) for d in chosen_donors]
        noise_std = rng.uniform(cfg.noise_std_range[0], cfg.noise_std_range[1])
        noise_seed = rng.randrange(0, 2**31)

        combined, seg_durs_s, actual_pauses_s, est_total_s = _render_multi_segment_waveform(
            wavs,
            pauses_s,
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            target_rms=cfg.target_rms,
            fade_ms=cfg.fade_ms,
            noise_std=noise_std,
            noise_seed=noise_seed,
        )
        rendered_duration_s = round(est_total_s, 6)
        if not (cfg.min_target_s <= rendered_duration_s <= cfg.max_target_s):
            bound_misses_by_group[gkey] += 1
            if bound_misses_by_group[gkey] >= 16:
                dead_groups.add(gkey)
            continue

        seen_group_seqs.add(seq_key)
        bound_misses_by_group[gkey] = 0

        clip_id = f"long_stitch_{len(emitted_entries):06d}"
        rel_wav_path, dest_wav_path = _sanitize_clip_path(clip_id, out_root)
        actual_duration_s = _write_pcm16_wav_atomic(
            combined,
            dest_wav_path,
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
        )

        _, lang_key, spk_key = gkey
        all_spans: list[WordSpan] = []
        cursor_offset_s = 0.0
        min_start_s = 0.0
        for seg_idx, (donor, seg_dur_s) in enumerate(zip(chosen_donors, seg_durs_s, strict=True)):
            seg_lang = _normalize_donor_language(donor.language) or lang_key
            spans = _build_segment_word_spans(
                donor,
                lang=seg_lang,
                offset_s=cursor_offset_s,
                seg_dur_s=seg_dur_s,
                max_total_s=actual_duration_s,
                min_start_s=min_start_s,
            )
            all_spans.extend(spans)
            if spans:
                min_start_s = spans[-1].end
            cursor_offset_s += seg_dur_s
            if seg_idx < len(actual_pauses_s):
                cursor_offset_s += actual_pauses_s[seg_idx]

        joined_text = _join_punctuated_texts([d.text for d in chosen_donors])
        unique_speakers = tuple(dict.fromkeys(spk for d in chosen_donors for spk in d.speakers))

        emitted_entries.append(
            AudioManifestEntry(
                id=clip_id,
                audio_path=rel_wav_path,
                duration_s=actual_duration_s,
                text=joined_text,
                sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
                split="train",
                dataset=cfg.dataset_id,
                language=lang_key,
                speakers=unique_speakers,
                words=tuple(all_spans),
                metadata={
                    "synth_kind": "long_form_stitch",
                    "num_utterances": len(chosen_donors),
                    "donor_ids": [d.id for d in chosen_donors],
                    "donor_datasets": [d.dataset for d in chosen_donors],
                    "pauses_s": [round(p, 6) for p in actual_pauses_s],
                    "fade_ms": cfg.fade_ms,
                    "noise_std": round(noise_std, 6),
                    "target_rms": cfg.target_rms,
                    "same_speaker_only": cfg.same_speaker_only,
                    "same_speaker_verified": spk_key
                    not in (_UNKNOWN_SPEAKER_BUCKET, "__any_speaker__"),
                    "group_speaker": spk_key,
                },
            )
        )
        total_duration_s += actual_duration_s
        total_utts_stitched += len(chosen_donors)

    if not emitted_entries:
        raise ValueError(
            "Unable to emit any long-form stitched utterances inside "
            f"[{cfg.min_target_s}, {cfg.max_target_s}] s."
        )

    out_manifest_path = out_root / "long_stitch_train.jsonl"
    out_summary_path = out_root / "long_stitch_summary.json"
    _atomic_write_manifest(emitted_entries, out_manifest_path, allowed_root=out_root)

    stitched_count = len(emitted_entries)
    summary = LongStitchSummary(
        output_dir=str(out_root),
        manifest_path=str(out_manifest_path),
        summary_path=str(out_summary_path),
        dataset_id=cfg.dataset_id,
        policy_mode=mode.value,
        seed=cfg.seed,
        same_speaker_only=cfg.same_speaker_only,
        stitched_clips=stitched_count,
        total_duration_s=round(total_duration_s, 6),
        mean_duration_s=round(total_duration_s / float(stitched_count), 6),
        groups_available=len(active_group_keys),
        skipped_donors=skipped_donors,
        mean_utterances_per_stitch=round(total_utts_stitched / float(stitched_count), 6),
    )
    _atomic_write_json(out_summary_path, summary.to_dict())
    return summary


__all__ = [
    "DEFAULT_LONG_STITCH_DATASET_ID",
    "DEFAULT_PAIR_WEIGHTS",
    "DEFAULT_QWEN3_TTS_MODEL",
    "DEFAULT_SPLICE_DATASET_ID",
    "DEFAULT_TTS_DATASET_ID",
    "MAX_HYBRID_CS_UTTERANCES",
    "SUPPORTED_SPLICE_LANGS",
    "TARGET_SAMPLE_RATE_HZ",
    "CleanRoomGateError",
    "HybridUtterance",
    "LongStitchConfig",
    "LongStitchSummary",
    "Qwen3TTSBackend",
    "SpliceSynthConfig",
    "SpliceSynthSummary",
    "TTSSynthSummary",
    "TTSSynthesizer",
    "generate_hybrid_cs_utterances",
    "stitch_long_form_utterances",
    "synthesize_clean_room_splices",
    "synthesize_tts_hybrid_cs",
    "validate_clean_room_entries",
]
