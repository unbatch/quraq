"""Hugging Face dataset ingestion for Quraq Clean-Room training and evaluation manifests.

Supports:
- Clean evaluation suite ingestion (``Tim2190/kazakh-codeswitch-asr``, ``google/fleurs``)
- Strictly segregated R&D-only ``InflexionLab/Aralas`` audit + speaker-disjoint eval ingest
  with metadata-only ``train``/``dev`` auditing, streamed ``test`` processing, and
  ``<= 28.0s`` re-segmentation
- Clean-Room Tier-1 training corpus ingestion gated fail-closed by ``quraq.data.license_gate``

All heavy audio/dataset dependencies (``datasets``, ``numpy``, ``soundfile``, ``librosa``,
``scipy``) are lazily imported only inside runtime helpers so this module imports cleanly in
minimal environments with only the Python standard library and PyYAML.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import importlib
import io
import json
import logging
import math
import os
import random
import re
import tempfile
import urllib.parse
import wave
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, TypeGuard

import yaml

from quraq.data.aralas_audit import audit_aralas_corpus, build_speaker_disjoint_eval_ids
from quraq.data.license_gate import (
    PolicyMode,
    load_and_validate_mix_yaml,
    lookup_dataset_license,
    validate_data_mix_config,
)
from quraq.data.manifest import (
    DEFAULT_SAMPLE_RATE_HZ,
    AudioManifestEntry,
    ManifestValidationError,
    WordSpan,
    read_manifest_jsonl,
    validate_safe_audio_path,
    write_manifest_jsonl,
)
from quraq.data.segmenter import SegmentationError, SegmenterConfig, resegment_entry_with_report
from quraq.orthography.normalizer import normalize_text

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE_HZ: int = DEFAULT_SAMPLE_RATE_HZ
DEFAULT_MAX_SEGMENT_DURATION_S: float = 28.0
MAX_HF_AUDIO_BYTES: int = 128 * 1024 * 1024  # 128 MiB bounded read cap for hf:// URIs

TIM2190_REPO_ID: str = "Tim2190/kazakh-codeswitch-asr"
FLEURS_REPO_ID: str = "google/fleurs"
ARALAS_REPO_ID: str = "InflexionLab/Aralas"
SOVA_RUDEVICES_REPO_ID: str = "bond005/sova_rudevices"
KAZAKH_STT_REPO_ID: str = "farabi-lab/kazakh-stt"
OPEN_STT_CALLS_REPO_ID: str = "Joarnixon/open-stt-calls"

FLEURS_LANG_MAP: dict[str, str] = {
    "kk_kz": "kk",
    "ru_ru": "ru",
    "en_us": "en",
}

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]+")
_FLEURS_CONFIG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_SAFE_EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
_SOURCE_SCHEME_RE = re.compile(r"^(?:https?|hf)://", re.IGNORECASE)
_VALID_QUALIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_SUBSET_QUALIFIER_ALIASES: dict[str, dict[str, str]] = {
    "espnet/yodas-granary": {
        "ru": "ru",
        "russian": "ru",
        "en": "en",
        "english": "en",
    },
}
_DEFAULT_SUBSET_QUALIFIER: dict[str, str] = {
    "espnet/yodas-granary": "ru",
}
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_AUDIO_DECODE_ERRORS = (OSError, ValueError, RuntimeError, wave.Error, EOFError)


@dataclass(frozen=True, slots=True)
class CleanTrainSourceSpec:
    """Schema and split specification for a Clean-Room Tier-1 HF training corpus."""

    repo_id: str
    slug: str
    hf_config: str | None
    train_splits: tuple[str, ...]
    val_splits: tuple[str, ...]
    language: str
    speaker_field: str | None = None
    id_field: str | None = None
    words_field: str | None = None
    metadata_fields: tuple[str, ...] = ()
    group_split_field: str | None = None
    video_id_field: str | None = None
    text_columns: tuple[str, ...] = ("text",)


CLEAN_TRAIN_SPECS: dict[str, CleanTrainSourceSpec] = {
    "govnejri/kazakh_speech_mfa_punctuation": CleanTrainSourceSpec(
        repo_id="govnejri/kazakh_speech_mfa_punctuation",
        slug="kazakh_speech_mfa_punctuation",
        hf_config="default",
        train_splits=("train",),
        val_splits=(),
        language="kk",
        speaker_field=None,
        id_field=None,
        words_field="words",
        metadata_fields=("lang", "duration"),
    ),
    "espnet/yodas-granary:ru": CleanTrainSourceSpec(
        repo_id="espnet/yodas-granary",
        slug="yodas_granary_ru",
        hf_config="Russian",
        train_splits=("asr_only",),
        val_splits=(),
        language="ru",
        speaker_field=None,
        id_field="utt_id",
        words_field=None,
        metadata_fields=(
            "lang",
            "task",
            "duration",
            "original_audio_id",
            "original_audio_offset",
        ),
        group_split_field="original_audio_id",
        video_id_field="original_audio_id",
    ),
    "espnet/yodas-granary:en": CleanTrainSourceSpec(
        repo_id="espnet/yodas-granary",
        slug="yodas_granary_en",
        hf_config="English",
        train_splits=("asr_only",),
        val_splits=(),
        language="en",
        speaker_field=None,
        id_field="utt_id",
        words_field=None,
        metadata_fields=(
            "lang",
            "task",
            "duration",
            "original_audio_id",
            "original_audio_offset",
        ),
        group_split_field="original_audio_id",
        video_id_field="original_audio_id",
    ),
    "Vikhrmodels/ToneBooks": CleanTrainSourceSpec(
        repo_id="Vikhrmodels/ToneBooks",
        slug="tonebooks",
        hf_config="default",
        train_splits=("train",),
        val_splits=("validation",),
        language="ru",
        speaker_field="voice_name",
        id_field=None,
        words_field=None,
        metadata_fields=("text_description", "voice_name"),
    ),
    "edinburghcstr/ami": CleanTrainSourceSpec(
        repo_id="edinburghcstr/ami",
        slug="ami",
        hf_config="ihm",
        train_splits=("train",),
        val_splits=("validation",),
        language="en",
        speaker_field="speaker_id",
        id_field="audio_id",
        words_field=None,
        metadata_fields=("meeting_id", "audio_id"),
    ),
    "openslr/librispeech_asr": CleanTrainSourceSpec(
        repo_id="openslr/librispeech_asr",
        slug="librispeech_asr",
        hf_config="clean",
        train_splits=("train.100", "train.360"),
        val_splits=("validation",),
        language="en",
        speaker_field="speaker_id",
        id_field="id",
        words_field=None,
        metadata_fields=("chapter_id",),
    ),
    "bond005/sova_rudevices": CleanTrainSourceSpec(
        repo_id=SOVA_RUDEVICES_REPO_ID,
        slug="sova_rudevices",
        hf_config=None,
        train_splits=("train",),
        val_splits=("validation",),
        language="ru",
        speaker_field=None,
        id_field=None,
        words_field=None,
        metadata_fields=(),
        text_columns=("transcription", "text"),
    ),
    "farabi-lab/kazakh-stt": CleanTrainSourceSpec(
        repo_id=KAZAKH_STT_REPO_ID,
        slug="kazakh_stt",
        hf_config=None,
        train_splits=("train",),
        val_splits=("validation",),
        language="kk",
        speaker_field=None,
        id_field=None,
        words_field=None,
        metadata_fields=(),
        text_columns=("text", "sentence", "transcription"),
    ),
}


@dataclass(frozen=True, slots=True)
class WrittenAudio:
    """Metadata returned after writing a normalized 16 kHz mono PCM16 WAV file."""

    path: Path
    duration_s: float
    sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ


class DatasetLoader(Protocol):
    """Protocol for streaming rows from a Hugging Face dataset split."""

    def __call__(
        self,
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]: ...


class AudioWriter(Protocol):
    """Protocol for decoding an audio payload and writing 16 kHz mono PCM16 WAV."""

    def __call__(
        self,
        audio_payload: Any,
        dest_path: Path,
        *,
        target_sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
    ) -> WrittenAudio: ...


@dataclass(frozen=True, slots=True)
class SplitIngestStats:
    """Per-split ingestion accounting for an evaluation dataset."""

    dataset: str
    config: str | None
    split: str
    manifest_path: str
    total_rows_seen: int
    kept_entries: int
    dropped_empty_text: int
    dropped_duration: int
    dropped_audio_error: int
    total_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AralasEvalSummary:
    """Summary of segregated R&D-only Aralas audit and speaker-disjoint test preparation."""

    output_dir: str
    audit_report_path: str
    train_speakers_path: str
    disjoint_manifest_path: str
    seg28_manifest_path: str
    total_records_audited: int
    train_dev_speaker_count: int
    test_total_records: int
    test_disjoint_records: int
    test_dropped_leaked_records: int
    test_dropped_audio_error: int
    test_dropped_empty_text: int
    seg28_records: int
    resegment_skipped_records: int
    algebra_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvalSuiteSummary:
    """Summary returned by ``prepare_eval_suite``."""

    output_dir: str
    summary_path: str
    include_rd_only_aralas: bool
    clean_manifests: dict[str, str]
    split_stats: tuple[SplitIngestStats, ...]
    aralas: AralasEvalSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "summary_path": self.summary_path,
            "include_rd_only_aralas": self.include_rd_only_aralas,
            "clean_manifests": dict(self.clean_manifests),
            "split_stats": [s.to_dict() for s in self.split_stats],
            "aralas": self.aralas.to_dict() if self.aralas is not None else None,
        }


@dataclass(frozen=True, slots=True)
class TelephonyEvalSuiteSummary:
    """Summary returned by ``prepare_telephony_eval_suite``."""

    output_dir: str
    summary_path: str
    include_rd_only_calls: bool
    clean_manifests: dict[str, str]
    rd_only_manifests: dict[str, str]
    split_stats: tuple[SplitIngestStats, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "summary_path": self.summary_path,
            "include_rd_only_calls": self.include_rd_only_calls,
            "clean_manifests": dict(self.clean_manifests),
            "rd_only_manifests": dict(self.rd_only_manifests),
            "split_stats": [s.to_dict() for s in self.split_stats],
        }


@dataclass(frozen=True, slots=True)
class SourceTrainStats:
    """Per-source accounting for Clean-Room training corpus preparation."""

    dataset: str
    slug: str
    language: str
    train_manifest_path: str
    val_manifest_path: str
    total_rows_seen: int
    train_entries: int
    val_entries: int
    train_duration_s: float
    val_duration_s: float
    dropped_empty_text: int
    dropped_duration: int
    dropped_audio_error: int
    capped_early: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainCorpusSummary:
    """Summary returned by ``prepare_clean_train_corpus``."""

    output_dir: str
    mix_config_path: str
    policy_mode: str
    train_manifest_path: str
    val_manifest_path: str
    train_speakers_path: str
    summary_path: str
    total_train_entries: int
    total_val_entries: int
    total_train_duration_s: float
    total_val_duration_s: float
    unique_train_speakers: int
    sources: tuple[SourceTrainStats, ...]
    skipped_sources: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "mix_config_path": self.mix_config_path,
            "policy_mode": self.policy_mode,
            "train_manifest_path": self.train_manifest_path,
            "val_manifest_path": self.val_manifest_path,
            "train_speakers_path": self.train_speakers_path,
            "summary_path": self.summary_path,
            "total_train_entries": self.total_train_entries,
            "total_val_entries": self.total_val_entries,
            "total_train_duration_s": self.total_train_duration_s,
            "total_val_duration_s": self.total_val_duration_s,
            "unique_train_speakers": self.unique_train_speakers,
            "sources": [s.to_dict() for s in self.sources],
            "skipped_sources": list(self.skipped_sources),
        }


# ---------------------------------------------------------------------------
# Path Safety, Atomic I/O & Identifier Helpers
# ---------------------------------------------------------------------------


def _first_non_none(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    """Return the first value in ``mapping`` for ``keys`` that is not ``None``."""
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return default


def _strip_surrogates(text: str) -> str:
    return _SURROGATE_RE.sub("", text)


def sanitize_filename_stem(raw_id: str, *, fallback_prefix: str = "clip") -> tuple[str, str]:
    """Return ``(shard_bucket_00_ff, safe_stem_with_hash)`` safe on POSIX and Windows."""
    clean_raw = _strip_surrogates(raw_id)
    digest = hashlib.sha256(clean_raw.encode("utf-8", errors="replace")).hexdigest()
    bucket = digest[:2]
    short_hash = digest[:12]

    cleaned = _SAFE_STEM_RE.sub("_", clean_raw)
    cleaned = cleaned.replace("..", "_")
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._-")
    if not cleaned:
        cleaned = fallback_prefix
    if len(cleaned) > 64:
        cleaned = cleaned[:64].rstrip("._-") or fallback_prefix
    return bucket, f"{cleaned}_{short_hash}"


def _sanitize_subdir(subdir: str) -> str:
    cleaned = _SAFE_STEM_RE.sub("_", _strip_surrogates(subdir))
    cleaned = cleaned.replace("..", "_")
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._-")
    if len(cleaned) > 64:
        cleaned = cleaned[:64].rstrip("._-")
    if not cleaned:
        return "audio"
    base_upper = cleaned.split(".", 1)[0].upper()
    if base_upper in _WINDOWS_RESERVED_NAMES:
        cleaned = f"d_{cleaned}"
    return cleaned


def _sanitize_entry_id(raw_value: Any, *, fallback: str) -> str:
    """Produce a valid UTF-8 manifest entry ID free of surrogates and control chars."""
    if raw_value is None:
        return fallback
    text = _CONTROL_CHAR_RE.sub("_", _strip_surrogates(str(raw_value))).strip()
    return text if text else fallback


def _dedupe_entry_id(base_id: str, seen: set[str], idx: int) -> str:
    """Ensure ``base_id`` is unique within ``seen`` using a collision-safe ``while`` loop."""
    candidate = base_id
    suffix = idx
    while candidate in seen:
        candidate = f"{base_id}_{suffix}"
        suffix += 1
    seen.add(candidate)
    return candidate


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = _CONTROL_CHAR_RE.sub(" ", _strip_surrogates(str(value))).strip()
    return cleaned if cleaned else None


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clamp_positive_duration(raw_dur: Any, *, default: float = 0.001) -> float:
    if _is_finite_number(raw_dur) and float(raw_dur) > 0.0:
        return max(1e-6, round(float(raw_dur), 6))
    return default


def _build_safe_wav_paths(
    raw_id: str,
    *,
    manifest_dir: Path,
    allowed_root: Path,
    subdir: str | None = None,
    fallback_prefix: str = "clip",
) -> tuple[str, Path]:
    """Build a sharded relative WAV path and verify it stays strictly inside ``allowed_root``."""
    bucket, safe_stem = sanitize_filename_stem(raw_id, fallback_prefix=fallback_prefix)
    if subdir is not None:
        safe_subdir = _sanitize_subdir(subdir)
        rel_audio_path = f"wavs/{safe_subdir}/{bucket}/{safe_stem}.wav"
    else:
        rel_audio_path = f"wavs/{bucket}/{safe_stem}.wav"

    dest_in_manifest = validate_safe_audio_path(rel_audio_path, allowed_root=manifest_dir)
    validate_safe_audio_path(str(dest_in_manifest), allowed_root=allowed_root)
    return rel_audio_path, dest_in_manifest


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
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _strip_surrogates(value)
    if isinstance(value, Mapping):
        return {_strip_surrogates(str(k)): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    sanitized = _sanitize_json_value(payload)
    serialized = (
        json.dumps(sanitized, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    _atomic_write_text(path, serialized)


def _deterministic_val_split(key: str, val_ratio: float) -> bool:
    if val_ratio <= 0.0:
        return False
    digest = hashlib.sha256(key.encode("utf-8", errors="replace")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return fraction < val_ratio


# ---------------------------------------------------------------------------
# Lazy HF Dataset Loader (Streaming + Parquet Pushdown + datasets>=4.0 Fallback)
# ---------------------------------------------------------------------------


def _call_load_dataset_optional_columns(
    load_dataset_fn: Any,
    repo_id: str,
    config: str | None,
    *,
    kwargs: dict[str, Any],
) -> Any:
    try:
        if config is not None:
            return load_dataset_fn(repo_id, config, **kwargs)
        return load_dataset_fn(repo_id, **kwargs)
    except (TypeError, ValueError) as exc:
        if "columns" in kwargs and "columns" in str(exc).lower():
            retry_kwargs = {k: v for k, v in kwargs.items() if k != "columns"}
            if config is not None:
                return load_dataset_fn(repo_id, config, **retry_kwargs)
            return load_dataset_fn(repo_id, **retry_kwargs)
        raise


def _load_parquet_branch(
    load_dataset_fn: Any,
    repo_id: str,
    config: str | None,
    *,
    kwargs: dict[str, Any],
) -> Any:
    """Load from HF auto-converted ``refs/convert/parquet`` branch (handling ``data_dir``)."""
    parquet_kwargs = dict(kwargs)
    parquet_kwargs["revision"] = "refs/convert/parquet"
    try:
        return _call_load_dataset_optional_columns(
            load_dataset_fn,
            repo_id,
            config,
            kwargs=parquet_kwargs,
        )
    except ValueError as exc:
        msg = str(exc).lower()
        if config is not None and ("builderconfig" in msg or "not found" in msg):
            dir_kwargs = dict(parquet_kwargs)
            dir_kwargs["data_dir"] = config
            return _call_load_dataset_optional_columns(
                load_dataset_fn,
                repo_id,
                None,
                kwargs=dir_kwargs,
            )
        raise


def _load_hf_dataset_with_parquet_fallback(
    load_dataset_fn: Any,
    repo_id: str,
    config: str | None,
    split: str,
    *,
    streaming: bool = True,
    columns: Sequence[str] | None = None,
) -> Any:
    """Call ``datasets.load_dataset`` with streaming, column pushdown, and parquet fallback."""
    kwargs: dict[str, Any] = {"split": split, "streaming": streaming}
    if columns is not None:
        kwargs["columns"] = list(columns)

    try:
        return _call_load_dataset_optional_columns(load_dataset_fn, repo_id, config, kwargs=kwargs)
    except (RuntimeError, ValueError) as exc:
        msg = str(exc).lower()
        if "script" in msg or "trust_remote_code" in msg:
            return _load_parquet_branch(load_dataset_fn, repo_id, config, kwargs=kwargs)
        raise


def _dataset_column_names(ds: Any) -> list[str] | None:
    col_names = getattr(ds, "column_names", None)
    if isinstance(col_names, Sequence) and not isinstance(col_names, (str, bytes)):
        return [str(c) for c in col_names]
    features = getattr(ds, "features", None)
    if isinstance(features, Mapping):
        return [str(c) for c in features]
    return None


def _inspect_non_audio_columns(
    datasets_mod: Any,
    repo_id: str,
    config: str | None,
) -> list[str] | None:
    """Inspect remote dataset schema so metadata-only loads can project out ``audio``."""
    get_info = getattr(datasets_mod, "get_dataset_config_info", None)
    if not callable(get_info):
        return None
    try:
        info = get_info(repo_id, config) if config is not None else get_info(repo_id)
    except Exception:
        return None
    features = getattr(info, "features", None)
    if not isinstance(features, Mapping) or "audio" not in features:
        return None
    projected = [str(col) for col in features if str(col) != "audio"]
    return projected if projected else None


def _configure_dataset_audio_handling(
    ds: Any,
    audio_feature: Any,
    *,
    include_audio: bool,
    value_feature: Any | None = None,
    prefer_raw_audio_struct: bool = False,
) -> Any:
    """Ensure ``datasets`` never eagerly decodes audio via ``torchcodec`` on streaming splits."""
    cols = _dataset_column_names(ds)
    has_or_unknown_audio = cols is None or "audio" in cols

    if not include_audio:
        if has_or_unknown_audio:
            decode_disabled = False
            if callable(getattr(ds, "decode", None)):
                try:
                    ds = ds.decode(False)
                    decode_disabled = True
                except (AttributeError, TypeError, ValueError, NotImplementedError):
                    decode_disabled = False
            if not decode_disabled and callable(getattr(ds, "cast_column", None)):
                with contextlib.suppress(
                    KeyError, ValueError, AttributeError, TypeError, NotImplementedError
                ):
                    ds = ds.cast_column("audio", audio_feature(decode=False))
            if callable(getattr(ds, "remove_columns", None)):
                with contextlib.suppress(KeyError, ValueError):
                    ds = ds.remove_columns(["audio"])
        return ds

    if has_or_unknown_audio:
        cast_applied = False
        if callable(getattr(ds, "cast_column", None)):
            if prefer_raw_audio_struct and value_feature is not None:
                raw_struct = {
                    "bytes": value_feature("binary"),
                    "path": value_feature("string"),
                }
                try:
                    ds = ds.cast_column("audio", raw_struct)
                    cast_applied = True
                except (KeyError, ValueError, AttributeError, TypeError, NotImplementedError):
                    cast_applied = False
            if not cast_applied:
                try:
                    ds = ds.cast_column("audio", audio_feature(decode=False))
                    cast_applied = True
                except (KeyError, ValueError):
                    if cols is not None and "audio" in cols:
                        raise
                except (AttributeError, TypeError, NotImplementedError):
                    cast_applied = False
        if not cast_applied and callable(getattr(ds, "decode", None)):
            with contextlib.suppress(AttributeError, TypeError, ValueError, NotImplementedError):
                ds = ds.decode(False)
    return ds


def _apply_max_rows(ds: Any, max_rows: int | None) -> Any:
    if max_rows is not None and max_rows >= 0:
        if callable(getattr(ds, "take", None)):
            return ds.take(max_rows)
        if callable(getattr(ds, "select", None)) and hasattr(ds, "__len__"):
            return ds.select(range(min(max_rows, len(ds))))
    return ds


def _close_iterator(iterator: Any) -> None:
    """Best-effort close of streaming generators/iterators (PyArrow / fsspec hygiene)."""
    close_fn = getattr(iterator, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()


def default_hf_dataset_loader(
    repo_id: str,
    config: str | None,
    split: str,
    *,
    include_audio: bool = True,
    max_rows: int | None = None,
    streaming: bool = True,
) -> Generator[Mapping[str, Any], None, None]:
    """Stream rows from a Hugging Face dataset split with ``Audio(decode=False)`` or pushdown."""
    try:
        datasets_mod: Any = importlib.import_module("datasets")
        audio_feature = datasets_mod.Audio
        load_dataset = datasets_mod.load_dataset
        value_feature = getattr(datasets_mod, "Value", None)
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'datasets' is required to fetch Hugging Face datasets. "
            "Install with: pip install 'quraq[train]'"
        ) from exc

    projected_cols = (
        _inspect_non_audio_columns(datasets_mod, repo_id, config) if not include_audio else None
    )
    ds = _load_hf_dataset_with_parquet_fallback(
        load_dataset,
        repo_id,
        config,
        split,
        streaming=streaming,
        columns=projected_cols,
    )
    ds = _configure_dataset_audio_handling(
        ds,
        audio_feature,
        include_audio=include_audio,
        value_feature=value_feature,
        prefer_raw_audio_struct=include_audio and value_feature is not None,
    )
    ds = _apply_max_rows(ds, max_rows)

    def _iterate(dataset_obj: Any) -> Generator[Mapping[str, Any], None, None]:
        yielded = 0
        ds_iter = iter(dataset_obj)
        try:
            for row in ds_iter:
                if max_rows is not None and yielded >= max_rows:
                    break
                if isinstance(row, Mapping):
                    yield row
                    yielded += 1
        finally:
            _close_iterator(ds_iter)

    iterator = _iterate(ds)
    parquet_iterator: Generator[Mapping[str, Any], None, None] | None = None
    try:
        try:
            first_row = next(iterator)
        except StopIteration:
            return
        except (ImportError, AttributeError) as exc:
            err_text = str(exc).lower()
            needs_parquet_audio_reload = include_audio and (
                "torchcodec" in err_text or "'str' object has no attribute 'get'" in err_text
            )
            if not needs_parquet_audio_reload:
                raise
            _close_iterator(iterator)
            parquet_kwargs: dict[str, Any] = {"split": split, "streaming": streaming}
            ds_parquet = _load_parquet_branch(load_dataset, repo_id, config, kwargs=parquet_kwargs)
            ds_parquet = _configure_dataset_audio_handling(
                ds_parquet,
                audio_feature,
                include_audio=True,
                value_feature=value_feature,
                prefer_raw_audio_struct=value_feature is not None,
            )
            ds_parquet = _apply_max_rows(ds_parquet, max_rows)
            parquet_iterator = _iterate(ds_parquet)
            yield from parquet_iterator
            return

        yield first_row
        yield from iterator
    finally:
        _close_iterator(iterator)
        if parquet_iterator is not None:
            _close_iterator(parquet_iterator)


# ---------------------------------------------------------------------------
# Vectorized Audio Decoding, Mono/Resampling, and Atomic PCM16 WAV Writing
# ---------------------------------------------------------------------------


def _try_import_numpy() -> Any | None:
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _safe_audio_ext_hint(path_hint: Path | str | None) -> str:
    if path_hint is None:
        return ".audio"
    suffix = Path(str(path_hint)).suffix.lower()
    if _SAFE_EXT_RE.match(suffix):
        return suffix
    return ".audio"


_MAX_RESAMPLE_POLY_FACTOR: int = 512


def _resample_audio(
    samples: Any,
    orig_sr: int,
    target_sr: int,
    *,
    np_mod: Any | None = None,
) -> Any:
    """Resample mono float audio to ``target_sr`` (vectorized numpy or stdlib fallback)."""
    if not isinstance(orig_sr, int) or isinstance(orig_sr, bool) or orig_sr <= 0:
        raise ValueError(f"Source sample rate must be a positive integer, got {orig_sr!r}.")
    if orig_sr == target_sr or len(samples) == 0:
        return samples

    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        gcd = math.gcd(orig_sr, target_sr)
        up = target_sr // gcd
        down = orig_sr // gcd
        if up <= _MAX_RESAMPLE_POLY_FACTOR and down <= _MAX_RESAMPLE_POLY_FACTOR:
            try:
                scipy_signal: Any = importlib.import_module("scipy.signal")

                resampled = scipy_signal.resample_poly(arr, up, down)
                return np.asarray(resampled, dtype=np.float32).reshape(-1)
            except ImportError:
                pass

        try:
            librosa: Any = importlib.import_module("librosa")

            resampled = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr)
            return np.asarray(resampled, dtype=np.float32).reshape(-1)
        except ImportError:
            pass

        n_out = max(1, round(len(arr) * target_sr / orig_sr))
        old_pos = np.linspace(0.0, float(len(arr) - 1), num=len(arr), dtype=np.float64)
        new_pos = np.linspace(0.0, float(len(arr) - 1), num=n_out, dtype=np.float64)
        return np.asarray(np.interp(new_pos, old_pos, arr), dtype=np.float32)

    # Pure-Python linear interpolation fallback for minimal environments without numpy.
    sample_list = list(samples)
    n_in = len(sample_list)
    n_out = max(1, round(n_in * target_sr / orig_sr))
    if n_in == 1:
        return [float(sample_list[0])] * n_out
    scale = (n_in - 1) / max(1, n_out - 1)
    out: list[float] = []
    for idx in range(n_out):
        pos = idx * scale
        lo = int(pos)
        hi = min(lo + 1, n_in - 1)
        frac = pos - lo
        out.append(float(sample_list[lo]) * (1.0 - frac) + float(sample_list[hi]) * frac)
    return out


def _try_decode_wav_bytes_stdlib(
    raw_bytes: bytes,
    *,
    np_mod: Any | None = None,
) -> tuple[Any, int] | None:
    """Decode standard 8-bit or 16-bit PCM RIFF/WAVE bytes safely (handles truncated WAVs)."""
    if len(raw_bytes) < 12 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if n_channels <= 0 or framerate <= 0 or sampwidth not in (1, 2):
                return None
            frames = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError, ValueError):
        return None

    frame_stride = n_channels * sampwidth
    if not frames or len(frames) % frame_stride != 0:
        return None

    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None:
        try:
            if sampwidth == 2:
                pcm_arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            else:
                pcm_arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if n_channels > 1:
                pcm_arr = pcm_arr.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)
            return pcm_arr, framerate
        except ValueError:
            return None

    try:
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
                total = 0
                for ch in range(n_channels):
                    total += pcm[i + ch]
                mono.append(total * inv)
            return mono, framerate

        if n_channels == 1:
            return [(b - 128) / 128.0 for b in frames], framerate
        mono_u8: list[float] = []
        inv_u8 = 1.0 / (128.0 * n_channels)
        for i in range(0, len(frames) - n_channels + 1, n_channels):
            total_u8 = 0
            for ch in range(n_channels):
                total_u8 += frames[i + ch] - 128
            mono_u8.append(total_u8 * inv_u8)
        return mono_u8, framerate
    except (ValueError, EOFError, OSError):
        return None


def _decode_with_optional_libs(
    *,
    raw_bytes: bytes | None = None,
    file_path: Path | None = None,
    ext_hint: str = ".audio",
) -> tuple[Any, int]:
    """Decode compressed/exotic audio via ``soundfile`` with Windows-safe ``librosa`` fallback."""
    sf_exc: Exception | None = None
    try:
        sf: Any = importlib.import_module("soundfile")

        source: Any = str(file_path) if file_path is not None else io.BytesIO(raw_bytes or b"")
        data, sr = sf.read(source, dtype="float32", always_2d=True)
        mono_arr = data.mean(axis=1, dtype="float32")
        return mono_arr, int(sr)
    except Exception as exc:
        sf_exc = exc

    try:
        librosa: Any = importlib.import_module("librosa")
    except ImportError as exc:
        raise RuntimeError(
            "Unable to decode non-PCM16 audio payload: install 'soundfile' (and optionally "
            "'librosa' for MP3/Opus/M4A). Underlying soundfile error: "
            f"{sf_exc}"
        ) from exc

    if file_path is not None:
        try:
            data, sr = librosa.load(str(file_path), sr=None, mono=True)
            return data, int(sr)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to decode audio file {file_path} with both soundfile ({sf_exc}) "
                f"and librosa ({exc})."
            ) from exc

    # Write raw bytes to a closed temporary file with extension hint for audioread/ffmpeg safety.
    tmp_path: Path | None = None
    try:
        safe_suffix = ext_hint if _SAFE_EXT_RE.match(ext_hint) else ".audio"
        with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(raw_bytes or b"")
        data, sr = librosa.load(str(tmp_path), sr=None, mono=True)
        return data, int(sr)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to decode audio bytes with both soundfile ({sf_exc}) and librosa ({exc})."
        ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _has_forbidden_uri_chars(text: str) -> bool:
    return (
        "\\" in text
        or "?" in text
        or "#" in text
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)
    )


def _read_hf_uri_bytes(uri: str, *, max_bytes: int = MAX_HF_AUDIO_BYTES) -> bytes:
    """Read raw audio bytes from an ``hf://datasets/`` Hub URI with strict traversal & size caps."""
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}.")
    if (
        not isinstance(uri, str)
        or uri != uri.strip()
        or not uri.startswith("hf://datasets/")
        or _has_forbidden_uri_chars(uri)
    ):
        raise ValueError(f"Unsafe or unsupported HF URI: {uri!r}")

    decoded = uri
    for _ in range(4):
        next_decoded = urllib.parse.unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    else:
        if urllib.parse.unquote(decoded) != decoded:
            raise ValueError(f"Excessive percent-encoding in HF URI: {uri!r}")

    if not decoded.startswith("hf://datasets/") or _has_forbidden_uri_chars(decoded):
        raise ValueError(f"Unsafe or unsupported HF URI: {uri!r}")

    rel_path = decoded[len("hf://datasets/") :]
    segments = rel_path.split("/")
    if len(segments) < 2 or any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(f"Unsafe or unsupported HF URI: {uri!r}")

    try:
        hf_hub: Any = importlib.import_module("huggingface_hub")
        fs = hf_hub.HfFileSystem()
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'huggingface_hub' is required to stream hf:// audio URIs."
        ) from exc
    with fs.open(uri, "rb") as fh:
        data = fh.read(max_bytes + 1)
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
        raise ValueError(f"Empty audio payload returned from HF URI: {uri!r}")
    if len(data) > max_bytes:
        raise ValueError(
            f"Audio payload from HF URI {uri!r} exceeds maximum allowed size ({max_bytes} bytes)."
        )
    return bytes(data)


def _extract_mono_samples_and_sr(
    audio_payload: Any,
    *,
    np_mod: Any | None = None,
) -> tuple[Any, int]:
    """Extract mono float samples and positive sample rate from any supported HF audio payload."""
    np = np_mod if np_mod is not None else _try_import_numpy()

    if isinstance(audio_payload, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(audio_payload)
        decoded = _try_decode_wav_bytes_stdlib(raw_bytes, np_mod=np)
        if decoded is not None:
            return decoded
        return _decode_with_optional_libs(raw_bytes=raw_bytes, ext_hint=".audio")

    if isinstance(audio_payload, str) and audio_payload.startswith("hf://"):
        raw_bytes = _read_hf_uri_bytes(audio_payload)
        decoded = _try_decode_wav_bytes_stdlib(raw_bytes, np_mod=np)
        if decoded is not None:
            return decoded
        return _decode_with_optional_libs(
            raw_bytes=raw_bytes,
            ext_hint=_safe_audio_ext_hint(audio_payload),
        )

    if isinstance(audio_payload, (Path, str)):
        audio_file = Path(audio_payload)
        if not audio_file.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")
        with audio_file.open("rb") as fh:
            header = fh.read(12)
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            raw_bytes = audio_file.read_bytes()
            decoded = _try_decode_wav_bytes_stdlib(raw_bytes, np_mod=np)
            if decoded is not None:
                return decoded
        return _decode_with_optional_libs(
            file_path=audio_file,
            ext_hint=_safe_audio_ext_hint(audio_file),
        )

    if isinstance(audio_payload, Mapping):
        path_hint = audio_payload.get("path")
        raw_bytes_obj = audio_payload.get("bytes")
        if isinstance(raw_bytes_obj, (bytes, bytearray, memoryview)) and len(raw_bytes_obj) > 0:
            raw_bytes = bytes(raw_bytes_obj)
            decoded = _try_decode_wav_bytes_stdlib(raw_bytes, np_mod=np)
            if decoded is not None:
                return decoded
            return _decode_with_optional_libs(
                raw_bytes=raw_bytes,
                ext_hint=_safe_audio_ext_hint(path_hint),
            )

        if "array" in audio_payload and audio_payload["array"] is not None:
            sr_raw = audio_payload.get("sampling_rate")
            if not isinstance(sr_raw, int) or isinstance(sr_raw, bool) or sr_raw <= 0:
                raise ValueError(
                    f"Decoded audio dict requires positive integer 'sampling_rate', got {sr_raw!r}."
                )
            arr_obj = audio_payload["array"]
            if np is not None:
                arr = np.asarray(arr_obj, dtype=np.float32)
                if arr.size == 0:
                    return arr.reshape(-1), sr_raw
                if arr.ndim == 2:
                    if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                        arr = arr.mean(axis=0, dtype=np.float32)
                    else:
                        arr = arr.mean(axis=1, dtype=np.float32)
                else:
                    arr = arr.reshape(-1)
                return arr, sr_raw

            raw_list = arr_obj.tolist() if hasattr(arr_obj, "tolist") else list(arr_obj)
            if not raw_list:
                return [], sr_raw
            if isinstance(raw_list[0], (list, tuple)):
                rows = len(raw_list)
                cols = len(raw_list[0])
                if rows <= 8 and cols > rows:
                    mono = [
                        sum(float(raw_list[ch][i]) for ch in range(rows)) / rows
                        for i in range(cols)
                    ]
                else:
                    mono = [sum(float(v) for v in frame) / max(1, len(frame)) for frame in raw_list]
                return mono, sr_raw
            return [float(x) for x in raw_list], sr_raw

        if isinstance(path_hint, str) and path_hint.startswith("hf://"):
            return _extract_mono_samples_and_sr(path_hint, np_mod=np)
        if isinstance(path_hint, (Path, str)) and str(path_hint).strip():
            return _extract_mono_samples_and_sr(Path(path_hint), np_mod=np)

    raise ValueError(f"Unsupported audio payload type: {type(audio_payload).__name__}")


def _encode_pcm16_bytes(samples: Any, *, np_mod: Any | None = None) -> bytes:
    """Peak-safe clip float samples to ``[-1.0, 1.0]`` and encode as little-endian PCM16."""
    np = np_mod if np_mod is not None else _try_import_numpy()
    if np is not None and isinstance(samples, np.ndarray):
        finite = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        clipped = np.clip(finite, -1.0, 1.0)
        pcm_i16 = np.rint(clipped * 32767.0).astype("<i2")
        return bytes(pcm_i16.tobytes())

    pcm = array.array("h")
    for val in samples:
        fval = float(val)
        if not math.isfinite(fval):
            clamped = 0.0
        elif fval > 1.0:
            clamped = 1.0
        elif fval < -1.0:
            clamped = -1.0
        else:
            clamped = fval
        pcm.append(int(round(clamped * 32767.0)))
    if array.array("h", [1]).tobytes() != b"\x01\x00":
        pcm.byteswap()
    return pcm.tobytes()


def write_pcm16_wav(
    audio_payload: Any,
    dest_path: Path,
    *,
    target_sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
) -> WrittenAudio:
    """Decode any supported audio payload and atomically write a 16 kHz mono PCM16 WAV file."""
    if (
        not isinstance(target_sample_rate_hz, int)
        or isinstance(target_sample_rate_hz, bool)
        or target_sample_rate_hz <= 0
    ):
        raise ValueError(
            f"target_sample_rate_hz must be a positive integer, got {target_sample_rate_hz!r}."
        )

    np = _try_import_numpy()
    samples, orig_sr = _extract_mono_samples_and_sr(audio_payload, np_mod=np)
    if not isinstance(orig_sr, int) or isinstance(orig_sr, bool) or orig_sr <= 0:
        raise ValueError(f"Decoded audio has invalid sample rate: {orig_sr!r}.")
    if len(samples) == 0:
        raise ValueError("Decoded audio contains 0 samples.")

    if orig_sr != target_sample_rate_hz:
        samples = _resample_audio(
            samples,
            orig_sr=orig_sr,
            target_sr=target_sample_rate_hz,
            np_mod=np,
        )
        if len(samples) == 0:
            raise ValueError("Resampled audio contains 0 samples.")

    pcm_bytes = _encode_pcm16_bytes(samples, np_mod=np)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
        dir=str(dest_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(target_sample_rate_hz)
            wf.writeframes(pcm_bytes)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    duration_s = max(1e-6, round(len(samples) / float(target_sample_rate_hz), 6))
    return WrittenAudio(
        path=dest_path,
        duration_s=duration_s,
        sample_rate_hz=target_sample_rate_hz,
    )


# ---------------------------------------------------------------------------
# Word-Span & Aralas Sanitization Helpers
# ---------------------------------------------------------------------------


def sanitize_word_spans(
    raw_words: Any,
    *,
    duration_s: float,
) -> tuple[WordSpan, ...]:
    """Sanitize noisy HF/Aralas word alignments into strictly valid, monotonic ``WordSpan`` items.

    Filters spacing and empty tokens, clamps timestamps to ``[0.0, duration_s]``, and repairs
    minor non-monotonicity or overlaps while preserving ``lang``, ``cs_active``, ``morph_type``,
    ``speaker``, ``parent_start``, and ``parent_end``.
    """
    if not isinstance(raw_words, (list, tuple)) or duration_s <= 0.0:
        return ()

    sanitized: list[WordSpan] = []
    cursor_s = 0.0

    for item in raw_words:
        if not isinstance(item, Mapping):
            continue

        raw_tt = _first_non_none(item, "token_type", "type", default="word")
        token_type_clean = _clean_optional_str(raw_tt) or "word"  # noqa: S105
        if token_type_clean.lower() in ("spacing", "space"):
            continue

        raw_text = _first_non_none(item, "text", "word")
        text_clean = _clean_optional_str(raw_text)
        if text_clean is None:
            continue

        start_raw = item.get("start")
        end_raw = item.get("end")
        if not _is_finite_number(start_raw) or not _is_finite_number(end_raw):
            continue

        w_start = min(max(float(start_raw), 0.0), duration_s)
        w_end = min(max(float(end_raw), 0.0), duration_s)

        if w_start < cursor_s:
            w_start = cursor_s
        if w_start > duration_s:
            w_start = duration_s
        if w_end < w_start:
            w_end = w_start
        if w_end > duration_s:
            w_end = duration_s

        p_start_raw = item.get("parent_start")
        p_end_raw = item.get("parent_end")
        p_start: float | None = (
            round(float(p_start_raw), 6)
            if _is_finite_number(p_start_raw) and float(p_start_raw) >= 0.0
            else None
        )
        p_end: float | None = (
            round(float(p_end_raw), 6)
            if _is_finite_number(p_end_raw) and float(p_end_raw) >= 0.0
            else None
        )
        if p_start is not None and p_end is not None and p_start > p_end:
            p_end = p_start

        speaker_raw = _first_non_none(item, "speaker", "speaker_id")
        cs_active_raw = item.get("cs_active", False)
        cs_active = bool(cs_active_raw) if isinstance(cs_active_raw, (bool, int)) else False

        sanitized.append(
            WordSpan(
                text=text_clean,
                start=round(w_start, 6),
                end=round(w_end, 6),
                lang=_clean_optional_str(item.get("lang")),
                cs_active=cs_active,
                morph_type=_clean_optional_str(item.get("morph_type")),
                speaker=_clean_optional_str(speaker_raw),
                token_type=token_type_clean,
                parent_start=p_start,
                parent_end=p_end,
            )
        )
        cursor_s = round(w_end, 6)

    return tuple(sanitized)


def _clamp_speech_bounds(
    raw_start: Any,
    raw_end: Any,
    *,
    duration_s: float,
) -> tuple[float | None, float | None]:
    s_start = (
        round(min(max(float(raw_start), 0.0), duration_s), 6)
        if _is_finite_number(raw_start)
        else None
    )
    s_end = (
        round(min(max(float(raw_end), 0.0), duration_s), 6) if _is_finite_number(raw_end) else None
    )
    if s_start is not None and s_end is not None and s_start > s_end:
        s_end = s_start
    return s_start, s_end


def _clean_parent_bounds(raw_start: Any, raw_end: Any) -> tuple[float | None, float | None]:
    p_start = (
        round(float(raw_start), 6)
        if _is_finite_number(raw_start) and float(raw_start) >= 0.0
        else None
    )
    p_end = (
        round(float(raw_end), 6) if _is_finite_number(raw_end) and float(raw_end) >= 0.0 else None
    )
    if p_start is not None and p_end is not None and p_start > p_end:
        p_end = p_start
    return p_start, p_end


def _extract_aralas_speakers(
    row: Mapping[str, Any],
    words: Sequence[WordSpan],
) -> tuple[str, ...]:
    speakers_raw = row.get("speakers")
    out: list[str] = []
    if isinstance(speakers_raw, (list, tuple)):
        for spk in speakers_raw:
            cleaned = _clean_optional_str(spk)
            if cleaned is not None:
                out.append(cleaned)
    if not out:
        for word in words:
            if word.speaker is not None:
                out.append(word.speaker)
    return tuple(dict.fromkeys(out))


def _extract_aralas_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    meta_keys = (
        "chunk_id",
        "cs_languages",
        "cs_types",
        "dominant_lang",
        "n_words",
        "n_kk",
        "n_ru",
        "n_en",
        "n_other",
        "n_switches",
        "cmi",
        "n_speakers",
        "url",
        "title",
    )
    meta: dict[str, Any] = {}
    for key in meta_keys:
        val = row.get(key)
        if val is not None:
            meta[key] = _sanitize_json_value(val)
    return meta


def _build_aralas_entry(
    row: Mapping[str, Any],
    *,
    entry_id: str,
    split: str,
    audio_path: str,
    duration_s: float,
    sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
    allow_empty_text_placeholder: bool = False,
) -> AudioManifestEntry | None:
    safe_dur = max(1e-6, round(duration_s, 6))
    words = sanitize_word_spans(row.get("words"), duration_s=safe_dur)
    text = _clean_optional_str(row.get("text"))
    if text is None and words:
        text = " ".join(w.text for w in words)
    if text is None:
        if allow_empty_text_placeholder:
            text = "[empty]"
        else:
            return None

    speakers = _extract_aralas_speakers(row, words)
    speech_start_s, speech_end_s = _clamp_speech_bounds(
        _first_non_none(row, "speech_start", "speech_start_s"),
        _first_non_none(row, "speech_end", "speech_end_s"),
        duration_s=safe_dur,
    )
    parent_start_s, parent_end_s = _clean_parent_bounds(
        _first_non_none(row, "parent_start", "parent_start_s"),
        _first_non_none(row, "parent_end", "parent_end_s"),
    )
    video_id = _clean_optional_str(row.get("video_id"))
    channel = _clean_optional_str(row.get("channel"))

    return AudioManifestEntry(
        id=entry_id,
        audio_path=audio_path,
        duration_s=safe_dur,
        text=text,
        sample_rate_hz=sample_rate_hz,
        split=split,
        dataset=ARALAS_REPO_ID,
        language="cs",
        speakers=speakers,
        words=words,
        speech_start_s=speech_start_s,
        speech_end_s=speech_end_s,
        parent_id=video_id,
        parent_start_s=parent_start_s,
        parent_end_s=parent_end_s,
        video_id=video_id,
        channel=channel,
        metadata=_extract_aralas_metadata(row),
    )


def _ingest_rd_only_aralas(
    output_dir: Path,
    *,
    max_samples_per_split: int | None,
    max_segment_duration_s: float,
    loader: DatasetLoader,
    writer: AudioWriter,
) -> AralasEvalSummary:
    """Ingest Aralas strictly into ``rd_only/aralas`` with complete train/dev metadata audit."""
    aralas_dir = output_dir / "rd_only" / "aralas"
    aralas_dir.mkdir(parents=True, exist_ok=True)

    all_entries: list[AudioManifestEntry] = []
    train_dev_speakers: set[str] = set()

    # 1. ALWAYS audit 100% of train & dev metadata-only (NEVER truncate under max_samples_per_split)
    # so cross-split speaker-disjointness is mathematically complete.
    for meta_split in ("train", "dev"):
        seen_ids: set[str] = set()
        rows = loader(
            ARALAS_REPO_ID,
            "default",
            meta_split,
            include_audio=False,
            max_rows=None,
        )
        for idx, row in enumerate(rows):
            raw_id = _first_non_none(row, "id", default=f"aralas_{meta_split}_{idx}")
            base_id = _sanitize_entry_id(raw_id, fallback=f"aralas_{meta_split}_{idx}")
            entry_id = _dedupe_entry_id(base_id, seen_ids, idx)

            dur_s = _clamp_positive_duration(_first_non_none(row, "duration", "duration_s"))
            _, safe_stem = sanitize_filename_stem(
                entry_id,
                fallback_prefix=f"aralas_{meta_split}",
            )
            placeholder_path = f"metadata_only/{meta_split}/{safe_stem}.wav"
            try:
                entry = _build_aralas_entry(
                    row,
                    entry_id=entry_id,
                    split=meta_split,
                    audio_path=placeholder_path,
                    duration_s=dur_s,
                    allow_empty_text_placeholder=True,
                )
            except ManifestValidationError:
                continue
            if entry is not None:
                all_entries.append(entry)
                train_dev_speakers.update(entry.speakers)

    # 2. Stream test split one-by-one without buffering row["audio"] in RAM.
    disjoint_entries: list[AudioManifestEntry] = []
    seen_test_ids: set[str] = set()
    test_total = 0
    test_dropped_leaked = 0
    test_dropped_audio_error = 0
    test_dropped_empty_text = 0

    test_rows = loader(
        ARALAS_REPO_ID,
        "default",
        "test",
        include_audio=True,
        max_rows=None,
    )
    for idx, row in enumerate(test_rows):
        if max_samples_per_split is not None and len(disjoint_entries) >= max_samples_per_split:
            break

        test_total += 1
        raw_id = _first_non_none(row, "id", default=f"aralas_test_{idx}")
        base_id = _sanitize_entry_id(raw_id, fallback=f"aralas_test_{idx}")
        entry_id = _dedupe_entry_id(base_id, seen_test_ids, idx)

        dur_s = _clamp_positive_duration(_first_non_none(row, "duration", "duration_s"))
        rel_wav, dest_wav = _build_safe_wav_paths(
            entry_id,
            manifest_dir=aralas_dir,
            allowed_root=output_dir,
            subdir=None,
            fallback_prefix="aralas_test",
        )
        try:
            audit_entry = _build_aralas_entry(
                row,
                entry_id=entry_id,
                split="test",
                audio_path=rel_wav,
                duration_s=dur_s,
                allow_empty_text_placeholder=True,
            )
        except ManifestValidationError:
            test_dropped_empty_text += 1
            continue
        if audit_entry is None:
            test_dropped_empty_text += 1
            continue

        all_entries.append(audit_entry)

        # Immediately filter speaker leakage against complete train+dev speaker set.
        if set(audit_entry.speakers) & train_dev_speakers:
            test_dropped_leaked += 1
            continue

        audio_payload = row.get("audio")
        if audio_payload is None:
            test_dropped_audio_error += 1
            continue

        try:
            written = writer(
                audio_payload,
                dest_wav,
                target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            )
        except _AUDIO_DECODE_ERRORS:
            dest_wav.unlink(missing_ok=True)
            test_dropped_audio_error += 1
            continue

        try:
            final_entry = _build_aralas_entry(
                row,
                entry_id=entry_id,
                split="test",
                audio_path=rel_wav,
                duration_s=written.duration_s,
                sample_rate_hz=written.sample_rate_hz,
                allow_empty_text_placeholder=False,
            )
        except ManifestValidationError:
            dest_wav.unlink(missing_ok=True)
            test_dropped_empty_text += 1
            continue

        if final_entry is None:
            dest_wav.unlink(missing_ok=True)
            test_dropped_empty_text += 1
            continue

        disjoint_entries.append(final_entry)

    # 3. Run full corpus audit & verify disjointness against aralas_audit helpers.
    audit_report = audit_aralas_corpus(all_entries)
    algebra_ok = audit_report.speaker_overlap.verify_algebra()
    audit_payload = asdict(audit_report)
    audit_payload["algebra_verified"] = algebra_ok
    audit_report_path = aralas_dir / "audit_report.json"
    _atomic_write_json(audit_report_path, audit_payload)

    sorted_train_dev_speakers = sorted(train_dev_speakers)
    train_speakers_path = aralas_dir / "train_speakers.txt"
    speakers_content = (
        "\n".join(sorted_train_dev_speakers) + "\n" if sorted_train_dev_speakers else ""
    )
    _atomic_write_text(train_speakers_path, speakers_content)

    sel_vs_train = build_speaker_disjoint_eval_ids(
        all_entries,
        train_split="train",
        eval_splits=("dev", "test"),
    )
    sel_vs_dev = build_speaker_disjoint_eval_ids(
        all_entries,
        train_split="dev",
        eval_splits=("test",),
    )
    verified_disjoint_ids = set(sel_vs_train.kept_ids_by_split.get("test", ())) & set(
        sel_vs_dev.kept_ids_by_split.get("test", ())
    )
    for entry in disjoint_entries:
        if entry.id not in verified_disjoint_ids:
            raise RuntimeError(
                f"Internal speaker-disjoint invariant violated for Aralas entry {entry.id!r}."
            )

    disjoint_manifest_path = aralas_dir / "aralas_test_disjoint.jsonl"
    write_manifest_jsonl(disjoint_entries, disjoint_manifest_path, allowed_root=aralas_dir)

    # 4. Re-segment disjoint test entries to <= max_segment_duration_s preserving audio_offset_s.
    seg_cfg = SegmenterConfig(
        max_duration_s=max_segment_duration_s,
        min_duration_s=min(2.0, max_segment_duration_s * 0.25),
        tier3_min_split_s=min(20.0, max_segment_duration_s * 0.75),
    )
    seg28_entries: list[AudioManifestEntry] = []
    resegment_skipped = 0
    for entry in disjoint_entries:
        try:
            res = resegment_entry_with_report(entry, config=seg_cfg)
        except SegmentationError:
            resegment_skipped += 1
            continue
        seg28_entries.extend(res.segments)

    seg28_manifest_path = aralas_dir / "aralas_test_disjoint_seg28.jsonl"
    write_manifest_jsonl(seg28_entries, seg28_manifest_path, allowed_root=aralas_dir)

    return AralasEvalSummary(
        output_dir=str(aralas_dir),
        audit_report_path=str(audit_report_path),
        train_speakers_path=str(train_speakers_path),
        disjoint_manifest_path=str(disjoint_manifest_path),
        seg28_manifest_path=str(seg28_manifest_path),
        total_records_audited=audit_report.total_records,
        train_dev_speaker_count=len(sorted_train_dev_speakers),
        test_total_records=test_total,
        test_disjoint_records=len(disjoint_entries),
        test_dropped_leaked_records=test_dropped_leaked,
        test_dropped_audio_error=test_dropped_audio_error,
        test_dropped_empty_text=test_dropped_empty_text,
        seg28_records=len(seg28_entries),
        resegment_skipped_records=resegment_skipped,
        algebra_verified=algebra_ok,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint 1: prepare_eval_suite
# ---------------------------------------------------------------------------


def _validate_fleurs_configs(
    fleurs_configs: Sequence[str],
) -> list[tuple[str, str, str]]:
    """Validate FLEURS config identifiers against traversal and filename collisions."""
    if isinstance(fleurs_configs, (str, bytes)):
        raise ValueError(
            "fleurs_configs must be a sequence of config strings, not a bare string or bytes."
        )

    cleaned_cfgs: list[tuple[str, str]] = []
    seen_cfgs: set[str] = set()
    lang_counts: dict[str, int] = {}

    for raw_cfg in fleurs_configs:
        if not isinstance(raw_cfg, str):
            raise ValueError(f"FLEURS config must be a string, got {type(raw_cfg).__name__}.")
        cfg_clean = raw_cfg.strip()
        if not _FLEURS_CONFIG_RE.match(cfg_clean):
            raise ValueError(
                f"Invalid FLEURS config name {raw_cfg!r}; "
                "expected [A-Za-z0-9][A-Za-z0-9_-]{0,31}."
            )
        cfg_lower = cfg_clean.lower()
        if cfg_lower in seen_cfgs:
            raise ValueError(f"Duplicate FLEURS config {cfg_clean!r} in fleurs_configs.")
        seen_cfgs.add(cfg_lower)

        lang = FLEURS_LANG_MAP.get(cfg_clean, cfg_clean.split("_", 1)[0].lower())
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
        cleaned_cfgs.append((cfg_clean, lang))

    plan: list[tuple[str, str, str]] = []
    for cfg_clean, lang in cleaned_cfgs:
        fleurs_key = f"fleurs_{cfg_clean.lower()}" if lang_counts[lang] > 1 else f"fleurs_{lang}"
        plan.append((cfg_clean, lang, fleurs_key))
    return plan


def prepare_eval_suite(
    output_dir: Path | str,
    *,
    include_rd_only_aralas: bool = False,
    fleurs_configs: Sequence[str] = ("kk_kz", "ru_ru", "en_us"),
    max_samples_per_split: int | None = None,
    max_segment_duration_s: float = DEFAULT_MAX_SEGMENT_DURATION_S,
    dataset_loader: DatasetLoader | None = None,
    audio_writer: AudioWriter | None = None,
) -> EvalSuiteSummary:
    """Ingest clean evaluation benchmarks and optional segregated R&D-only Aralas eval manifests.

    Clean manifests are written under ``output_dir/clean/`` with self-contained relative
    ``audio_path`` entries (``wavs/<subset>/<bucket>/<safe_id>.wav``). When
    ``include_rd_only_aralas=True``, Aralas outputs are written strictly into
    ``output_dir/rd_only/aralas/`` and never mixed with ``clean/``.
    """
    if max_samples_per_split is not None and (
        not isinstance(max_samples_per_split, int)
        or isinstance(max_samples_per_split, bool)
        or max_samples_per_split <= 0
    ):
        raise ValueError("max_samples_per_split must be a positive integer or None.")
    if not _is_finite_number(max_segment_duration_s) or max_segment_duration_s <= 0.0:
        raise ValueError("max_segment_duration_s must be a finite number > 0.")

    fleurs_plan = _validate_fleurs_configs(fleurs_configs)

    out_root = Path(output_dir).resolve()
    clean_dir = out_root / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_dir_resolved = clean_dir.resolve()

    for _, _, fleurs_key in fleurs_plan:
        candidate = (clean_dir_resolved / f"{fleurs_key}.jsonl").resolve()
        if not candidate.is_relative_to(clean_dir_resolved):
            raise ValueError(f"FLEURS manifest path {str(candidate)!r} escapes clean output dir.")

    loader = dataset_loader if dataset_loader is not None else default_hf_dataset_loader
    writer = audio_writer if audio_writer is not None else write_pcm16_wav

    clean_manifests: dict[str, str] = {}
    split_stats: list[SplitIngestStats] = []

    # 1. Tim2190/kazakh-codeswitch-asr (config="default", split="train" -> eval split="test").
    tim_entries: list[AudioManifestEntry] = []
    tim_seen = 0
    tim_empty = 0
    tim_audio_err = 0
    tim_dur_s = 0.0
    tim_seen_ids: set[str] = set()

    for idx, row in enumerate(
        loader(
            TIM2190_REPO_ID,
            "default",
            "train",
            include_audio=True,
            max_rows=max_samples_per_split,
        )
    ):
        if max_samples_per_split is not None and idx >= max_samples_per_split:
            break
        tim_seen += 1
        text = _clean_optional_str(row.get("transcript_verbatim")) or _clean_optional_str(
            row.get("transcript_normalized_written")
        )
        if text is None:
            tim_empty += 1
            continue

        raw_id = _first_non_none(row, "id", "audio_id", default=f"tim2190_{idx}")
        base_id = _sanitize_entry_id(raw_id, fallback=f"tim2190_{idx}")
        entry_id = _dedupe_entry_id(base_id, tim_seen_ids, idx)

        rel_wav, dest_wav = _build_safe_wav_paths(
            entry_id,
            manifest_dir=clean_dir,
            allowed_root=out_root,
            subdir="tim2190_cs",
            fallback_prefix="tim2190",
        )
        try:
            written = writer(
                row.get("audio"),
                dest_wav,
                target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            )
        except _AUDIO_DECODE_ERRORS:
            dest_wav.unlink(missing_ok=True)
            tim_audio_err += 1
            continue

        meta: dict[str, Any] = {"source_split": "train"}
        norm_written = _clean_optional_str(row.get("transcript_normalized_written"))
        if norm_written is not None:
            meta["transcript_normalized_written"] = norm_written
        for flag_key in (
            "has_contraction",
            "has_dialect_slang",
            "has_barbarisms",
            "has_propers",
        ):
            if flag_key in row and row[flag_key] is not None:
                meta[flag_key] = bool(row[flag_key])
        for str_key in ("audio_id", "audio_source_link"):
            str_val = _clean_optional_str(row.get(str_key))
            if str_val is not None:
                meta[str_key] = str_val

        try:
            entry = AudioManifestEntry(
                id=entry_id,
                audio_path=rel_wav,
                duration_s=written.duration_s,
                text=text,
                sample_rate_hz=written.sample_rate_hz,
                split="test",
                dataset=TIM2190_REPO_ID,
                language="cs",
                metadata=meta,
            )
        except ManifestValidationError:
            dest_wav.unlink(missing_ok=True)
            tim_empty += 1
            continue

        tim_entries.append(entry)
        tim_dur_s += written.duration_s

    tim_manifest_path = clean_dir / "tim2190_cs.jsonl"
    write_manifest_jsonl(tim_entries, tim_manifest_path, allowed_root=clean_dir)
    clean_manifests["tim2190_cs"] = str(tim_manifest_path)
    split_stats.append(
        SplitIngestStats(
            dataset=TIM2190_REPO_ID,
            config="default",
            split="test",
            manifest_path=str(tim_manifest_path),
            total_rows_seen=tim_seen,
            kept_entries=len(tim_entries),
            dropped_empty_text=tim_empty,
            dropped_duration=0,
            dropped_audio_error=tim_audio_err,
            total_duration_s=round(tim_dur_s, 4),
        )
    )

    # 2. google/fleurs (configs kk_kz, ru_ru, en_us; split="test").
    for cfg_clean, lang, fleurs_key in fleurs_plan:
        fleurs_entries: list[AudioManifestEntry] = []
        f_seen = 0
        f_empty = 0
        f_audio_err = 0
        f_dur_s = 0.0
        f_seen_ids: set[str] = set()

        for idx, row in enumerate(
            loader(
                FLEURS_REPO_ID,
                cfg_clean,
                "test",
                include_audio=True,
                max_rows=max_samples_per_split,
            )
        ):
            if max_samples_per_split is not None and idx >= max_samples_per_split:
                break
            f_seen += 1
            text = _clean_optional_str(row.get("raw_transcription")) or _clean_optional_str(
                row.get("transcription")
            )
            if text is None:
                f_empty += 1
                continue

            raw_id = _first_non_none(row, "id", default=f"{idx}")
            base_id = _sanitize_entry_id(
                f"{fleurs_key}_{raw_id}",
                fallback=f"{fleurs_key}_{idx}",
            )
            entry_id = _dedupe_entry_id(base_id, f_seen_ids, idx)

            rel_wav, dest_wav = _build_safe_wav_paths(
                entry_id,
                manifest_dir=clean_dir,
                allowed_root=out_root,
                subdir=fleurs_key,
                fallback_prefix=fleurs_key,
            )
            try:
                written = writer(
                    row.get("audio"),
                    dest_wav,
                    target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
                )
            except _AUDIO_DECODE_ERRORS:
                dest_wav.unlink(missing_ok=True)
                f_audio_err += 1
                continue

            meta = {"fleurs_config": cfg_clean}
            trans_norm = _clean_optional_str(row.get("transcription"))
            if trans_norm is not None:
                meta["transcription"] = trans_norm
            for opt_key in ("gender", "lang_id", "lang_group_id", "num_samples"):
                if opt_key in row and row[opt_key] is not None:
                    meta[opt_key] = _sanitize_json_value(row[opt_key])

            try:
                entry = AudioManifestEntry(
                    id=entry_id,
                    audio_path=rel_wav,
                    duration_s=written.duration_s,
                    text=text,
                    sample_rate_hz=written.sample_rate_hz,
                    split="test",
                    dataset=FLEURS_REPO_ID,
                    language=lang,
                    metadata=meta,
                )
            except ManifestValidationError:
                dest_wav.unlink(missing_ok=True)
                f_empty += 1
                continue

            fleurs_entries.append(entry)
            f_dur_s += written.duration_s

        fleurs_manifest_path = (clean_dir_resolved / f"{fleurs_key}.jsonl").resolve()
        if not fleurs_manifest_path.is_relative_to(clean_dir_resolved):
            raise ValueError(
                f"FLEURS manifest path {str(fleurs_manifest_path)!r} escapes clean output dir."
            )
        write_manifest_jsonl(fleurs_entries, fleurs_manifest_path, allowed_root=clean_dir)
        clean_manifests[fleurs_key] = str(fleurs_manifest_path)
        split_stats.append(
            SplitIngestStats(
                dataset=FLEURS_REPO_ID,
                config=cfg_clean,
                split="test",
                manifest_path=str(fleurs_manifest_path),
                total_rows_seen=f_seen,
                kept_entries=len(fleurs_entries),
                dropped_empty_text=f_empty,
                dropped_duration=0,
                dropped_audio_error=f_audio_err,
                total_duration_s=round(f_dur_s, 4),
            )
        )

    # 3. Optional strictly segregated R&D-only Aralas audit + speaker-disjoint eval ingest.
    aralas_summary: AralasEvalSummary | None = None
    if include_rd_only_aralas:
        aralas_summary = _ingest_rd_only_aralas(
            out_root,
            max_samples_per_split=max_samples_per_split,
            max_segment_duration_s=max_segment_duration_s,
            loader=loader,
            writer=writer,
        )

    summary_path = out_root / "eval_suite_summary.json"
    summary = EvalSuiteSummary(
        output_dir=str(out_root),
        summary_path=str(summary_path),
        include_rd_only_aralas=include_rd_only_aralas,
        clean_manifests=clean_manifests,
        split_stats=tuple(split_stats),
        aralas=aralas_summary,
    )
    _atomic_write_json(summary_path, summary.to_dict())
    return summary


# ---------------------------------------------------------------------------
# Public Entrypoint 2: prepare_clean_train_corpus
# ---------------------------------------------------------------------------


def _split_source_qualifier(source_id: str) -> tuple[str, str | None]:
    """Split and strictly validate an optional trailing ``:<qualifier>`` from a source ID."""
    if (
        any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in source_id)
        or "\\" in source_id
        or "?" in source_id
        or "#" in source_id
        or ".." in source_id
    ):
        raise ValueError(f"Unsafe or malformed training source ID: {source_id!r}")

    stripped = source_id.strip()
    if not stripped:
        raise ValueError("Training source ID must be a non-empty string.")

    scheme_match = _SOURCE_SCHEME_RE.match(stripped)
    prefix = scheme_match.group(0) if scheme_match is not None else ""
    rest = stripped[len(prefix) :]

    if ":" not in rest:
        if not rest.strip():
            raise ValueError(f"Unsafe or malformed training source ID: {source_id!r}")
        return stripped, None

    if rest.count(":") > 1:
        raise ValueError(f"Malformed training source ID with multiple qualifiers: {source_id!r}")

    rest_base, raw_qual = rest.split(":", 1)
    base_clean = rest_base.strip()
    if not base_clean:
        raise ValueError(f"Training source ID missing dataset base before ':': {source_id!r}")
    if not _VALID_QUALIFIER_RE.match(raw_qual):
        raise ValueError(
            f"Invalid source qualifier {raw_qual!r} in {source_id!r}; "
            "expected [A-Za-z0-9][A-Za-z0-9_-]{0,31}."
        )
    return f"{prefix}{base_clean}", raw_qual


def _normalize_subset_qualifier(canonical_repo_id: str, raw_qualifier: str | None) -> str | None:
    if raw_qualifier is None:
        return None
    cleaned = raw_qualifier.strip().lower()
    if not cleaned:
        return None
    alias_map = _SUBSET_QUALIFIER_ALIASES.get(canonical_repo_id)
    if alias_map is not None:
        return alias_map.get(cleaned, cleaned)
    return cleaned


def _validate_clean_train_source(source_id: str) -> str:
    """Enforce ``PolicyMode.COMMERCIAL_CLEAN`` on a single training dataset via license_gate."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Training source ID must be a non-empty string.")
    base_id, raw_qual = _split_source_qualifier(source_id)
    if not base_id:
        raise ValueError("Training source ID must be a non-empty string.")
    report = validate_data_mix_config(
        {
            "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
            "datasets": [{"id": base_id, "weight": 1.0, "role": "train"}],
        }
    )
    if not report.passed:
        codes = ", ".join(v.code for v in report.violations)
        details = "; ".join(v.message for v in report.violations)
        raise ValueError(
            f"Source {source_id!r} blocked by Clean-Room License Gate ({codes}): {details}"
        )
    info = lookup_dataset_license(base_id)
    if info is None:
        raise ValueError(
            f"Source {source_id!r} could not be resolved in DATASET_REGISTRY (fail-closed)."
        )
    norm_qual = _normalize_subset_qualifier(info.dataset_id, raw_qual)
    if norm_qual is not None:
        return f"{info.dataset_id}:{norm_qual}"
    return info.dataset_id


def _resolve_mix_item_source_id(item: Mapping[str, Any]) -> str | None:
    """Map a mix YAML dataset item to a canonical (optionally subset-qualified) source ID."""
    ds_id = _first_non_none(item, "id", "name")
    if not isinstance(ds_id, str) or not ds_id.strip():
        return None
    base_id, inline_qual = _split_source_qualifier(ds_id)
    info = lookup_dataset_license(base_id)
    canon = info.dataset_id if info is not None else base_id

    if canon in _SUBSET_QUALIFIER_ALIASES:
        raw_qual = (
            inline_qual
            or _clean_optional_str(item.get("subset"))
            or _clean_optional_str(item.get("lang"))
        )
        norm_qual = _normalize_subset_qualifier(canon, raw_qual)
        if norm_qual is not None:
            return f"{canon}:{norm_qual}"
        return canon

    if inline_qual is not None:
        return f"{canon}:{inline_qual.lower()}"
    return canon


def _extract_mix_train_role_ids(mix_yaml_path: Path) -> list[str]:
    """Extract canonical dataset IDs authorized with ``role == 'train'`` in a validated mix YAML."""
    with mix_yaml_path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Mix YAML at {mix_yaml_path} must deserialize to a mapping.")

    canonical_ids: list[str] = []
    datasets_raw = loaded.get("datasets")
    if isinstance(datasets_raw, list):
        for item in datasets_raw:
            if not isinstance(item, Mapping):
                continue
            role = str(item.get("role", "train")).strip().lower()
            if role != "train":
                continue
            resolved_id = _resolve_mix_item_source_id(item)
            if resolved_id is not None and resolved_id not in canonical_ids:
                canonical_ids.append(resolved_id)
    elif isinstance(loaded.get("sources"), Mapping) and isinstance(
        loaded.get("sampling_weights"), Mapping
    ):
        sources_map = loaded["sources"]
        weights_map = loaded["sampling_weights"]
        group_to_weight = {
            "kk": "kk",
            "ru": "ru",
            "en": "en",
            "cs_real_rd_only": "cs_real_aralas",
            "cs_real": "cs_real_aralas",
        }
        for src_key, weight_key in group_to_weight.items():
            grp = sources_map.get(src_key)
            gw = weights_map.get(weight_key, 0.0)
            if isinstance(grp, list) and _is_finite_number(gw) and float(gw) > 0.0:
                for item in grp:
                    if not isinstance(item, Mapping):
                        continue
                    role = str(item.get("role", "train")).strip().lower()
                    if role != "train":
                        continue
                    resolved_id = _resolve_mix_item_source_id(item)
                    if resolved_id is not None and resolved_id not in canonical_ids:
                        canonical_ids.append(resolved_id)

    return canonical_ids


def _resolve_clean_train_sources(
    authorized_train_ids: Sequence[str],
    sources: Sequence[str] | None,
) -> tuple[list[CleanTrainSourceSpec], tuple[str, ...]]:
    """Validate and resolve Clean-Room training sources before any loader is invoked."""
    if sources is not None and isinstance(sources, (str, bytes)):
        raise ValueError("sources must be a sequence of dataset IDs, not a bare string or bytes.")

    authorized_set = set(authorized_train_ids)
    selected_canonical: list[str] = []
    skipped_sources: list[str] = []

    if sources is None:
        for ds_id in authorized_train_ids:
            spec_key: str | None = None
            if ds_id in CLEAN_TRAIN_SPECS:
                spec_key = ds_id
            elif ds_id in _DEFAULT_SUBSET_QUALIFIER:
                candidate = f"{ds_id}:{_DEFAULT_SUBSET_QUALIFIER[ds_id]}"
                if candidate in CLEAN_TRAIN_SPECS:
                    spec_key = candidate

            if spec_key is not None:
                canonical = _validate_clean_train_source(spec_key)
                if canonical not in selected_canonical:
                    selected_canonical.append(canonical)
            else:
                skipped_sources.append(ds_id)
                logger.warning(
                    "Skipping train-role mix source %r: no Hugging Face ingest adapter registered.",
                    ds_id,
                )
        if not selected_canonical:
            supported = ", ".join(sorted(CLEAN_TRAIN_SPECS))
            raise ValueError(
                f"Mix config does not contain any supported Clean-Room HF training sources "
                f"({supported})."
            )
    else:
        if len(sources) == 0:
            raise ValueError("sources must be non-empty when explicitly specified.")
        for raw_src in sources:
            canonical = _validate_clean_train_source(raw_src)

            # Bare subsetted repo ID (e.g. "espnet/yodas-granary"): resolve via subset(s)
            # declared in mix_config_path, defaulting to Russian when unqualified in mix.
            if canonical not in CLEAN_TRAIN_SPECS and canonical in _DEFAULT_SUBSET_QUALIFIER:
                prefix = f"{canonical}:"
                matched_authorized = [aid for aid in authorized_train_ids if aid.startswith(prefix)]
                matched_supported = [aid for aid in matched_authorized if aid in CLEAN_TRAIN_SPECS]
                if matched_supported:
                    for aid in matched_supported:
                        if aid not in selected_canonical:
                            selected_canonical.append(aid)
                    continue
                if canonical in authorized_set:
                    default_key = f"{canonical}:{_DEFAULT_SUBSET_QUALIFIER[canonical]}"
                    if default_key not in selected_canonical:
                        selected_canonical.append(default_key)
                    continue
                if matched_authorized:
                    supported = ", ".join(sorted(CLEAN_TRAIN_SPECS))
                    raise ValueError(
                        f"Source {matched_authorized[0]!r} passed license gate but has no HF "
                        f"ingest adapter; supported sources: {supported}."
                    )
                raise ValueError(
                    f"Source {canonical!r} is not authorized as a role='train' dataset in the "
                    "validated mix configuration (fail-closed)."
                )

            base_canon, qual = _split_source_qualifier(canonical)
            is_authorized = canonical in authorized_set or (
                qual is not None and base_canon in authorized_set
            )
            if not is_authorized:
                raise ValueError(
                    f"Source {canonical!r} is not authorized as a role='train' dataset in the "
                    "validated mix configuration (fail-closed)."
                )
            if canonical not in CLEAN_TRAIN_SPECS:
                supported = ", ".join(sorted(CLEAN_TRAIN_SPECS))
                raise ValueError(
                    f"Source {canonical!r} passed license gate but has no HF ingest adapter; "
                    f"supported sources: {supported}."
                )
            if canonical not in selected_canonical:
                selected_canonical.append(canonical)

    return [CLEAN_TRAIN_SPECS[cid] for cid in selected_canonical], tuple(skipped_sources)


def prepare_clean_train_corpus(
    output_dir: Path | str,
    mix_config_path: Path | str,
    *,
    sources: Sequence[str] | None = None,
    max_hours_per_source: float | None = None,
    max_samples_per_source: int | None = None,
    max_val_hours_per_source: float | None = None,
    max_val_samples_per_source: int | None = None,
    min_duration_s: float = 0.5,
    max_duration_s: float = 28.0,
    val_ratio: float = 0.01,
    normalize_canon_b: bool = True,
    dataset_loader: DatasetLoader | None = None,
    audio_writer: AudioWriter | None = None,
) -> TrainCorpusSummary:
    """Ingest Clean-Room Tier-1 HF training corpora with fail-closed license gating.

    Validates ``mix_config_path`` via ``load_and_validate_mix_yaml`` and validates every
    selected source against ``PolicyMode.COMMERCIAL_CLEAN`` AND ``role == 'train'``
    membership in ``mix_config_path`` BEFORE invoking ``dataset_loader``.
    """
    if not _is_finite_number(min_duration_s) or min_duration_s <= 0.0:
        raise ValueError("min_duration_s must be a finite number > 0.")
    if not _is_finite_number(max_duration_s) or max_duration_s < min_duration_s:
        raise ValueError("max_duration_s must be finite and >= min_duration_s.")
    if not _is_finite_number(val_ratio) or val_ratio < 0.0 or val_ratio >= 1.0:
        raise ValueError("val_ratio must be in [0.0, 1.0).")
    if max_hours_per_source is not None and (
        not _is_finite_number(max_hours_per_source) or max_hours_per_source <= 0.0
    ):
        raise ValueError("max_hours_per_source must be a finite number > 0 or None.")
    if max_samples_per_source is not None and (
        not isinstance(max_samples_per_source, int)
        or isinstance(max_samples_per_source, bool)
        or max_samples_per_source <= 0
    ):
        raise ValueError("max_samples_per_source must be a positive integer or None.")
    if max_val_hours_per_source is not None and (
        not _is_finite_number(max_val_hours_per_source) or max_val_hours_per_source <= 0.0
    ):
        raise ValueError("max_val_hours_per_source must be a finite number > 0 or None.")
    if max_val_samples_per_source is not None and (
        not isinstance(max_val_samples_per_source, int)
        or isinstance(max_val_samples_per_source, bool)
        or max_val_samples_per_source <= 0
    ):
        raise ValueError("max_val_samples_per_source must be a positive integer or None.")

    # 1. Fail-closed mix YAML license gate BEFORE creating directories or loading any dataset.
    resolved_mix_path = Path(mix_config_path).resolve()
    mix_report = load_and_validate_mix_yaml(resolved_mix_path)
    if not mix_report.passed:
        codes = ", ".join(v.code for v in mix_report.violations)
        details = "; ".join(v.message for v in mix_report.violations)
        raise ValueError(f"Mix config {resolved_mix_path} failed license gate ({codes}): {details}")
    if mix_report.policy_mode is not PolicyMode.COMMERCIAL_CLEAN:
        raise ValueError(
            f"prepare_clean_train_corpus requires policy_mode='commercial_clean', "
            f"got {mix_report.policy_mode.value!r}."
        )
    if not mix_report.checked_datasets:
        raise ValueError(f"Mix config {resolved_mix_path} has no checked datasets.")

    # 2. Authorize ONLY role=='train' entries from mix YAML & validate COMMERCIAL_CLEAN.
    authorized_train_ids = _extract_mix_train_role_ids(resolved_mix_path)
    specs, skipped_sources = _resolve_clean_train_sources(authorized_train_ids, sources)

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    loader = dataset_loader if dataset_loader is not None else default_hf_dataset_loader
    writer = audio_writer if audio_writer is not None else write_pcm16_wav
    max_train_seconds = max_hours_per_source * 3600.0 if max_hours_per_source is not None else None
    max_val_seconds = (
        max_val_hours_per_source * 3600.0 if max_val_hours_per_source is not None else None
    )

    all_train_entries: list[AudioManifestEntry] = []
    all_val_entries: list[AudioManifestEntry] = []
    train_speakers: set[str] = set()
    source_stats: list[SourceTrainStats] = []

    for spec in specs:
        src_train: list[AudioManifestEntry] = []
        src_val: list[AudioManifestEntry] = []
        rows_seen = 0
        dropped_empty = 0
        dropped_dur = 0
        dropped_audio = 0
        kept_train_s = 0.0
        kept_val_s = 0.0
        capped_early = False
        seen_ids: set[str] = set()

        def _train_budget_reached(
            cur_s: float,
            cur_n: int,
        ) -> bool:
            return (max_train_seconds is not None and cur_s >= max_train_seconds) or (
                max_samples_per_source is not None and cur_n >= max_samples_per_source
            )

        def _val_budget_reached(
            cur_s: float,
            cur_n: int,
        ) -> bool:
            return (max_val_seconds is not None and cur_s >= max_val_seconds) or (
                max_val_samples_per_source is not None and cur_n >= max_val_samples_per_source
            )

        split_plan: list[tuple[str, str | None]] = [
            (sp, "train" if spec.val_splits else None) for sp in spec.train_splits
        ] + [(sp, "val") for sp in spec.val_splits]

        for hf_split, fixed_target_split in split_plan:
            # Cap train splits against the train budget WITHOUT starving native val splits.
            if fixed_target_split == "val":
                if _val_budget_reached(kept_val_s, len(src_val)):
                    continue
            elif _train_budget_reached(kept_train_s, len(src_train)):
                capped_early = True
                continue

            rows_iter = iter(
                loader(
                    spec.repo_id,
                    spec.hf_config,
                    hf_split,
                    include_audio=True,
                    max_rows=None,
                )
            )
            try:
                for idx, row in enumerate(rows_iter):
                    if fixed_target_split == "val":
                        if _val_budget_reached(kept_val_s, len(src_val)):
                            break
                    elif _train_budget_reached(kept_train_s, len(src_train)):
                        capped_early = True
                        break

                    rows_seen += 1
                    raw_text = _extract_text_from_columns(row, spec.text_columns)
                    if raw_text is None:
                        dropped_empty += 1
                        continue

                    text = normalize_text(raw_text, mode="mixed") if normalize_canon_b else raw_text
                    if not text.strip():
                        dropped_empty += 1
                        continue

                    raw_id = (
                        row.get(spec.id_field)
                        if spec.id_field is not None and row.get(spec.id_field) is not None
                        else f"{spec.slug}_{hf_split}_{idx}"
                    )
                    base_id = _sanitize_entry_id(raw_id, fallback=f"{spec.slug}_{hf_split}_{idx}")
                    entry_id = _dedupe_entry_id(base_id, seen_ids, rows_seen)

                    if fixed_target_split is not None:
                        target_split = fixed_target_split
                    else:
                        split_group_id = (
                            _clean_optional_str(row.get(spec.group_split_field))
                            if spec.group_split_field is not None
                            else None
                        )
                        if split_group_id is None:
                            split_group_id = _clean_optional_str(row.get("original_audio_id"))
                        split_hash_key = (
                            f"{spec.repo_id}:{split_group_id}"
                            if split_group_id is not None
                            else f"{spec.repo_id}:{entry_id}"
                        )
                        is_val = _deterministic_val_split(split_hash_key, val_ratio)
                        target_split = "val" if is_val else "train"
                        if target_split == "val" and _val_budget_reached(kept_val_s, len(src_val)):
                            continue

                    rel_wav, dest_wav = _build_safe_wav_paths(
                        entry_id,
                        manifest_dir=out_root,
                        allowed_root=out_root,
                        subdir=spec.slug,
                        fallback_prefix=spec.slug,
                    )
                    try:
                        written = writer(
                            row.get("audio"),
                            dest_wav,
                            target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
                        )
                    except _AUDIO_DECODE_ERRORS:
                        dest_wav.unlink(missing_ok=True)
                        dropped_audio += 1
                        continue

                    if written.duration_s < min_duration_s or written.duration_s > max_duration_s:
                        dest_wav.unlink(missing_ok=True)
                        dropped_dur += 1
                        continue

                    speakers: tuple[str, ...] = ()
                    if spec.speaker_field is not None:
                        spk_val = _clean_optional_str(row.get(spec.speaker_field))
                        if spk_val is not None:
                            speakers = (spk_val,)

                    words: tuple[WordSpan, ...] = ()
                    if spec.words_field is not None and row.get(spec.words_field) is not None:
                        words = sanitize_word_spans(
                            row.get(spec.words_field),
                            duration_s=written.duration_s,
                        )

                    video_id = (
                        _clean_optional_str(row.get(spec.video_id_field))
                        if spec.video_id_field is not None
                        else None
                    )

                    meta: dict[str, Any] = {"source_split": hf_split}
                    for mkey in spec.metadata_fields:
                        mval = row.get(mkey)
                        if mval is not None:
                            if isinstance(mval, str):
                                cleaned_mval = _clean_optional_str(mval)
                                if cleaned_mval is not None:
                                    meta[mkey] = cleaned_mval
                            else:
                                meta[mkey] = _sanitize_json_value(mval)

                    try:
                        entry = AudioManifestEntry(
                            id=entry_id,
                            audio_path=rel_wav,
                            duration_s=written.duration_s,
                            text=text,
                            sample_rate_hz=written.sample_rate_hz,
                            split=target_split,
                            dataset=spec.repo_id,
                            language=spec.language,
                            speakers=speakers,
                            words=words,
                            video_id=video_id,
                            audio_offset_s=0.0,
                            metadata=meta,
                        )
                    except ManifestValidationError:
                        dest_wav.unlink(missing_ok=True)
                        dropped_empty += 1
                        continue

                    if target_split == "val":
                        src_val.append(entry)
                        kept_val_s += written.duration_s
                    else:
                        src_train.append(entry)
                        kept_train_s += written.duration_s
                        train_speakers.update(speakers)
            finally:
                _close_iterator(rows_iter)

        src_train_path = out_root / f"{spec.slug}_train.jsonl"
        src_val_path = out_root / f"{spec.slug}_val.jsonl"
        write_manifest_jsonl(src_train, src_train_path, allowed_root=out_root)
        write_manifest_jsonl(src_val, src_val_path, allowed_root=out_root)

        all_train_entries.extend(src_train)
        all_val_entries.extend(src_val)
        source_stats.append(
            SourceTrainStats(
                dataset=spec.repo_id,
                slug=spec.slug,
                language=spec.language,
                train_manifest_path=str(src_train_path),
                val_manifest_path=str(src_val_path),
                total_rows_seen=rows_seen,
                train_entries=len(src_train),
                val_entries=len(src_val),
                train_duration_s=round(kept_train_s, 4),
                val_duration_s=round(kept_val_s, 4),
                dropped_empty_text=dropped_empty,
                dropped_duration=dropped_dur,
                dropped_audio_error=dropped_audio,
                capped_early=capped_early,
            )
        )

    train_manifest_path = out_root / "train.jsonl"
    val_manifest_path = out_root / "val.jsonl"
    write_manifest_jsonl(all_train_entries, train_manifest_path, allowed_root=out_root)
    write_manifest_jsonl(all_val_entries, val_manifest_path, allowed_root=out_root)

    sorted_speakers = sorted(train_speakers)
    train_speakers_path = out_root / "train_speakers.txt"
    _atomic_write_text(
        train_speakers_path,
        "\n".join(sorted_speakers) + "\n" if sorted_speakers else "",
    )

    summary_path = out_root / "train_corpus_summary.json"
    summary = TrainCorpusSummary(
        output_dir=str(out_root),
        mix_config_path=str(resolved_mix_path),
        policy_mode=mix_report.policy_mode.value,
        train_manifest_path=str(train_manifest_path),
        val_manifest_path=str(val_manifest_path),
        train_speakers_path=str(train_speakers_path),
        summary_path=str(summary_path),
        total_train_entries=len(all_train_entries),
        total_val_entries=len(all_val_entries),
        total_train_duration_s=round(sum(s.train_duration_s for s in source_stats), 4),
        total_val_duration_s=round(sum(s.val_duration_s for s in source_stats), 4),
        unique_train_speakers=len(sorted_speakers),
        sources=tuple(source_stats),
        skipped_sources=skipped_sources,
    )
    _atomic_write_json(summary_path, summary.to_dict())
    return summary


# ---------------------------------------------------------------------------
# Public Entrypoints 3 & 4: Telephony Eval Suite & Degraded Eval Manifests
# ---------------------------------------------------------------------------


def _is_symlink_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    return bool(is_junction(str(path))) if callable(is_junction) else False


def _reject_symlink_path(path: Path, label: str) -> None:
    if _is_symlink_or_junction(path):
        raise ValueError(f"Refusing to operate on symlinked/junction {label}: {path}")


def _reject_symlink_ancestors(
    path: Path,
    label: str,
    *,
    stop_at: Path | None = None,
) -> None:
    """Reject symlinks/junctions on ``path`` and its ancestor directories up to ``stop_at``."""
    stop_resolved: Path | None = None
    if stop_at is not None:
        with contextlib.suppress(OSError, ValueError):
            stop_resolved = stop_at.resolve()
    cur = path
    while True:
        _reject_symlink_path(cur, label)
        if stop_resolved is not None:
            with contextlib.suppress(OSError, ValueError):
                if cur.resolve() == stop_resolved:
                    break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _extract_text_from_columns(
    row: Mapping[str, Any],
    columns: Sequence[str],
) -> str | None:
    for col in columns:
        cleaned = _clean_optional_str(row.get(col))
        if cleaned is not None:
            return cleaned
    return None


def _require_finite_waveform_1d(samples: Any, *, np_mod: Any | None = None) -> Any:
    """Validate a degraded waveform is 1D/mono, non-empty, and strictly finite."""
    if samples is None or isinstance(samples, (bool, int, float, complex, str, bytes, bytearray)):
        raise ValueError(
            f"degrade_fn must return a 1D audio sequence/array, got {type(samples).__name__}."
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
            raise ValueError(f"degrade_fn waveform must be 1D or 2D, got {arr.ndim}D.")
        if arr.size == 0:
            raise ValueError("degrade_fn returned an empty waveform.")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("degrade_fn returned non-finite (NaN or Inf) samples.")
        if arr.ndim == 2:
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0, dtype=np.float32)
            else:
                arr = arr.mean(axis=1, dtype=np.float32)
        else:
            arr = arr.reshape(-1)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("degrade_fn returned non-finite (NaN or Inf) samples.")
        return arr

    if getattr(samples, "ndim", None) == 0:
        raise ValueError("degrade_fn waveform must be 1D or 2D, got 0D scalar.")
    raw_obj = samples.tolist() if hasattr(samples, "tolist") else list(samples)
    if not raw_obj:
        raise ValueError("degrade_fn returned an empty waveform.")
    if isinstance(raw_obj[0], (list, tuple)):
        rows = len(raw_obj)
        cols = len(raw_obj[0])
        if cols == 0:
            raise ValueError("degrade_fn returned an empty waveform.")
        if isinstance(raw_obj[0][0], (list, tuple)):
            raise ValueError("degrade_fn waveform must be 1D or 2D, got >=3D sequence.")
        if rows <= 8 and cols > rows:
            out_2d = [
                sum(float(raw_obj[ch][i]) for ch in range(rows)) / float(rows) for i in range(cols)
            ]
        else:
            out_2d = [sum(float(v) for v in frame) / float(max(1, len(frame))) for frame in raw_obj]
        for val in out_2d:
            if not math.isfinite(val):
                raise ValueError("degrade_fn returned non-finite (NaN or Inf) samples.")
        return out_2d

    out_1d = [float(v) for v in raw_obj]
    for val in out_1d:
        if not math.isfinite(val):
            raise ValueError("degrade_fn returned non-finite (NaN or Inf) samples.")
    return out_1d


def _clamp_word_spans_to_duration(
    words: Sequence[WordSpan],
    duration_s: float,
) -> tuple[WordSpan, ...]:
    """Preserve exact word text/tags while clamping bounds if degradation trims 1-2 samples."""
    if not words:
        return ()
    out: list[WordSpan] = []
    cursor = 0.0
    for w in words:
        w_start = round(min(max(w.start, cursor), duration_s), 6)
        w_end = round(min(max(w.end, w_start), duration_s), 6)
        out.append(
            WordSpan(
                text=w.text,
                start=w_start,
                end=w_end,
                lang=w.lang,
                cs_active=w.cs_active,
                morph_type=w.morph_type,
                speaker=w.speaker,
                token_type=w.token_type,
                parent_start=w.parent_start,
                parent_end=w.parent_end,
            )
        )
        cursor = w_end
    return tuple(out)


def _atomic_write_manifest_jsonl(
    entries: Sequence[AudioManifestEntry],
    path: Path,
    *,
    allowed_root: Path,
) -> int:
    _reject_symlink_path(path, "output manifest")
    _reject_symlink_path(path.parent, "output manifest directory")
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
        _reject_symlink_path(path, "output manifest")
        os.replace(tmp_path, path)
        return count
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _check_safe_dest_wav_symlinks(manifest_dir: Path, rel_wav: str) -> None:
    cur = manifest_dir
    for part in Path(rel_wav).parts:
        cur = cur / part
        _reject_symlink_path(cur, f"output audio path {rel_wav!r}")


def prepare_telephony_eval_suite(
    output_dir: Path | str,
    *,
    include_rd_only_calls: bool = False,
    max_samples: int = 500,
    min_duration_s: float = 1.0,
    max_duration_s: float = 28.0,
    seed: int = 42,
    dataset_loader: DatasetLoader | None = None,
    audio_writer: AudioWriter | None = None,
) -> TelephonyEvalSuiteSummary:
    """Ingest clean noisy-device eval and optional segregated R&D-only phone-call eval.

    - Clean eval: ``bond005/sova_rudevices`` (``split='test'``, CC-BY-4.0) written to
      ``output_dir/clean/sova_rudevices_test.jsonl``.
    - Segregated R&D-only eval (only when ``include_rd_only_calls=True``):
      ``Joarnixon/open-stt-calls`` (``split='train'``, RED / ``eval_only``) deterministically
      sampled via bounded reservoir sampling (``1.0s <= dur <= 28.0s``, non-empty text) and
      written strictly under ``output_dir/rd_only/open_stt_calls/open_stt_calls_eval.jsonl``.
    """
    if not isinstance(include_rd_only_calls, bool):
        raise ValueError("include_rd_only_calls must be a boolean.")
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
        raise ValueError("max_samples must be a positive integer.")
    if not _is_finite_number(min_duration_s) or float(min_duration_s) <= 0.0:
        raise ValueError("min_duration_s must be a finite number > 0.")
    if not _is_finite_number(max_duration_s) or float(max_duration_s) < float(min_duration_s):
        raise ValueError("max_duration_s must be finite and >= min_duration_s.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    raw_out = Path(output_dir)
    _reject_symlink_path(raw_out, "output_dir")
    out_root = raw_out.resolve()
    clean_dir = out_root / "clean"
    _reject_symlink_path(clean_dir, "clean output directory")
    clean_dir.mkdir(parents=True, exist_ok=True)

    loader = dataset_loader if dataset_loader is not None else default_hf_dataset_loader
    writer = audio_writer if audio_writer is not None else write_pcm16_wav

    clean_manifests: dict[str, str] = {}
    rd_only_manifests: dict[str, str] = {}
    split_stats: list[SplitIngestStats] = []

    min_dur = float(min_duration_s)
    max_dur = float(max_duration_s)

    # 1. Clean commercial noisy-device Russian eval: bond005/sova_rudevices (split="test").
    sova_entries: list[AudioManifestEntry] = []
    sova_seen = 0
    sova_empty = 0
    sova_dur_drop = 0
    sova_audio_err = 0
    sova_total_dur = 0.0
    sova_seen_ids: set[str] = set()

    sova_iter = iter(
        loader(
            SOVA_RUDEVICES_REPO_ID,
            None,
            "test",
            include_audio=True,
            max_rows=None,
        )
    )
    try:
        for idx, row in enumerate(sova_iter):
            if len(sova_entries) >= max_samples:
                break
            sova_seen += 1
            text = _extract_text_from_columns(row, ("transcription", "text"))
            if text is None:
                sova_empty += 1
                continue

            raw_id = _first_non_none(row, "id", "path", default=f"sova_test_{idx}")
            base_id = _sanitize_entry_id(raw_id, fallback=f"sova_test_{idx}")
            entry_id = _dedupe_entry_id(base_id, sova_seen_ids, idx)

            rel_wav, dest_wav = _build_safe_wav_paths(
                entry_id,
                manifest_dir=clean_dir,
                allowed_root=out_root,
                subdir="sova_rudevices_test",
                fallback_prefix="sova_test",
            )
            _check_safe_dest_wav_symlinks(clean_dir, rel_wav)

            try:
                written = writer(
                    row.get("audio"),
                    dest_wav,
                    target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
                )
            except _AUDIO_DECODE_ERRORS:
                dest_wav.unlink(missing_ok=True)
                sova_audio_err += 1
                continue

            if written.duration_s < min_dur or written.duration_s > max_dur:
                dest_wav.unlink(missing_ok=True)
                sova_dur_drop += 1
                continue

            try:
                entry = AudioManifestEntry(
                    id=entry_id,
                    audio_path=rel_wav,
                    duration_s=written.duration_s,
                    text=text,
                    sample_rate_hz=written.sample_rate_hz,
                    split="test",
                    dataset=SOVA_RUDEVICES_REPO_ID,
                    language="ru",
                    metadata={"source_split": "test", "domain": "noisy_device"},
                )
            except ManifestValidationError:
                dest_wav.unlink(missing_ok=True)
                sova_empty += 1
                continue

            sova_entries.append(entry)
            sova_total_dur += written.duration_s
    finally:
        _close_iterator(sova_iter)

    sova_manifest_path = clean_dir / "sova_rudevices_test.jsonl"
    _atomic_write_manifest_jsonl(sova_entries, sova_manifest_path, allowed_root=clean_dir)
    clean_manifests["sova_rudevices_test"] = str(sova_manifest_path)
    split_stats.append(
        SplitIngestStats(
            dataset=SOVA_RUDEVICES_REPO_ID,
            config=None,
            split="test",
            manifest_path=str(sova_manifest_path),
            total_rows_seen=sova_seen,
            kept_entries=len(sova_entries),
            dropped_empty_text=sova_empty,
            dropped_duration=sova_dur_drop,
            dropped_audio_error=sova_audio_err,
            total_duration_s=round(sova_total_dur, 4),
        )
    )

    # 2. Optional strictly segregated R&D-only real phone-call eval: Joarnixon/open-stt-calls.
    if include_rd_only_calls:
        rd_root = out_root / "rd_only"
        rd_calls_dir = rd_root / "open_stt_calls"
        _reject_symlink_path(rd_root, "rd_only directory")
        _reject_symlink_path(rd_calls_dir, "rd_only open_stt_calls directory")
        rd_calls_dir.mkdir(parents=True, exist_ok=True)

        rng = random.Random(seed)  # noqa: S311
        reservoir: list[tuple[AudioManifestEntry, Path]] = []
        calls_seen = 0
        calls_candidates = 0
        calls_empty = 0
        calls_dur_drop = 0
        calls_audio_err = 0
        calls_seen_ids: set[str] = set()

        calls_iter = iter(
            loader(
                OPEN_STT_CALLS_REPO_ID,
                None,
                "train",
                include_audio=True,
                max_rows=None,
            )
        )
        try:
            for idx, row in enumerate(calls_iter):
                calls_seen += 1
                text = _extract_text_from_columns(row, ("sentence", "text", "transcription"))
                if text is None:
                    calls_empty += 1
                    continue

                raw_dur_meta = _first_non_none(row, "duration", "duration_s")
                if _is_finite_number(raw_dur_meta):
                    meta_dur = float(raw_dur_meta)
                    if meta_dur < min_dur or meta_dur > max_dur:
                        calls_dur_drop += 1
                        continue

                audio_payload = row.get("audio")
                audio_is_empty_mapping = (
                    isinstance(audio_payload, Mapping)
                    and audio_payload.get("bytes") is None
                    and audio_payload.get("array") is None
                    and not audio_payload.get("path")
                )
                if audio_payload is None or audio_is_empty_mapping:
                    if row.get("array") is not None:
                        audio_payload = {
                            "array": row.get("array"),
                            "sampling_rate": TARGET_SAMPLE_RATE_HZ,
                        }
                    else:
                        calls_audio_err += 1
                        continue

                raw_id = _first_non_none(row, "id", "path", default=f"open_stt_calls_{idx}")
                base_id = _sanitize_entry_id(raw_id, fallback=f"open_stt_calls_{idx}")
                entry_id = _dedupe_entry_id(base_id, calls_seen_ids, idx)

                rel_wav, dest_wav = _build_safe_wav_paths(
                    entry_id,
                    manifest_dir=rd_calls_dir,
                    allowed_root=out_root,
                    subdir="open_stt_calls_eval",
                    fallback_prefix="open_stt_calls",
                )
                _check_safe_dest_wav_symlinks(rd_calls_dir, rel_wav)

                try:
                    written = writer(
                        audio_payload,
                        dest_wav,
                        target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
                    )
                except _AUDIO_DECODE_ERRORS:
                    dest_wav.unlink(missing_ok=True)
                    calls_audio_err += 1
                    continue

                if written.duration_s < min_dur or written.duration_s > max_dur:
                    dest_wav.unlink(missing_ok=True)
                    calls_dur_drop += 1
                    continue

                meta: dict[str, Any] = {
                    "source_split": "train",
                    "rd_only": True,
                    "domain": "telephony_calls",
                }
                src_path = _clean_optional_str(row.get("path"))
                if src_path is not None:
                    meta["source_path"] = src_path

                try:
                    entry = AudioManifestEntry(
                        id=entry_id,
                        audio_path=rel_wav,
                        duration_s=written.duration_s,
                        text=text,
                        sample_rate_hz=written.sample_rate_hz,
                        split="test",
                        dataset=OPEN_STT_CALLS_REPO_ID,
                        language="ru",
                        metadata=meta,
                    )
                except ManifestValidationError:
                    dest_wav.unlink(missing_ok=True)
                    calls_empty += 1
                    continue

                # Exact Algorithm R uniform reservoir sampling strictly over validated entries.
                calls_candidates += 1
                if len(reservoir) < max_samples:
                    reservoir.append((entry, dest_wav))
                else:
                    slot = rng.randrange(calls_candidates)
                    if slot < max_samples:
                        _, old_wav = reservoir[slot]
                        old_wav.unlink(missing_ok=True)
                        reservoir[slot] = (entry, dest_wav)
                    else:
                        dest_wav.unlink(missing_ok=True)
        finally:
            _close_iterator(calls_iter)

        reservoir.sort(key=lambda pair: pair[0].id)
        calls_entries = [pair[0] for pair in reservoir]
        calls_total_dur = sum(e.duration_s for e in calls_entries)

        calls_manifest_path = rd_calls_dir / "open_stt_calls_eval.jsonl"
        _atomic_write_manifest_jsonl(calls_entries, calls_manifest_path, allowed_root=rd_calls_dir)
        rd_only_manifests["open_stt_calls_eval"] = str(calls_manifest_path)
        split_stats.append(
            SplitIngestStats(
                dataset=OPEN_STT_CALLS_REPO_ID,
                config=None,
                split="test",
                manifest_path=str(calls_manifest_path),
                total_rows_seen=calls_seen,
                kept_entries=len(calls_entries),
                dropped_empty_text=calls_empty,
                dropped_duration=calls_dur_drop,
                dropped_audio_error=calls_audio_err,
                total_duration_s=round(calls_total_dur, 4),
            )
        )

    summary_path = out_root / "telephony_eval_suite_summary.json"
    summary = TelephonyEvalSuiteSummary(
        output_dir=str(out_root),
        summary_path=str(summary_path),
        include_rd_only_calls=include_rd_only_calls,
        clean_manifests=clean_manifests,
        rd_only_manifests=rd_only_manifests,
        split_stats=tuple(split_stats),
    )
    _atomic_write_json(summary_path, summary.to_dict())
    return summary


def build_degraded_telephony_manifest(
    source_manifest: Path,
    output_manifest: Path,
    *,
    audio_root: Path | None = None,
    degrade_fn: Callable[[Any, int], Any],
    dataset_tag: str = "quraq/telephony_8k_eval",
) -> dict[str, Any]:
    """Create a telephony-degraded copy of an eval manifest for apples-to-apples benchmarking.

    Reads ``source_manifest``, applies ``degrade_fn(samples_16k, 16000)`` to every waveform,
    writes degraded 16 kHz mono PCM16 WAVs under ``output_manifest.parent / "wavs" / ...``,
    and atomically writes ``output_manifest`` preserving exact ``id``, ``text``, ``speakers``,
    ``words``, and ``language``.
    """
    if not callable(degrade_fn):
        raise ValueError("degrade_fn must be callable.")
    clean_tag = _clean_optional_str(dataset_tag)
    if clean_tag is None:
        raise ValueError("dataset_tag must be a non-empty string.")

    src_manifest_raw = Path(source_manifest)
    out_manifest_raw = Path(output_manifest)
    _reject_symlink_ancestors(src_manifest_raw, "source_manifest")
    _reject_symlink_ancestors(out_manifest_raw, "output_manifest")
    if audio_root is not None:
        _reject_symlink_ancestors(Path(audio_root), "audio_root")

    src_manifest_path = src_manifest_raw.resolve()
    out_manifest_path = out_manifest_raw.resolve()
    out_dir = out_manifest_path.parent
    resolved_audio_root = (
        Path(audio_root).resolve() if audio_root is not None else src_manifest_path.parent
    )

    if out_manifest_path.exists() and out_manifest_path.is_dir():
        raise ValueError(f"output_manifest points to a directory: {out_manifest_path}")
    wavs_dir = out_dir / "wavs"
    _reject_symlink_path(wavs_dir, "output wavs directory")

    entries = list(read_manifest_jsonl(src_manifest_path, allowed_root=resolved_audio_root))
    out_dir.mkdir(parents=True, exist_ok=True)
    subdir = _sanitize_subdir(out_manifest_path.stem)
    np_mod = _try_import_numpy()

    degraded_entries: list[AudioManifestEntry] = []
    total_duration_s = 0.0
    seen_ids: set[str] = set()

    for idx, entry in enumerate(entries):
        if entry.id in seen_ids:
            raise ValueError(
                f"Duplicate entry id {entry.id!r} in source_manifest {src_manifest_path}."
            )
        seen_ids.add(entry.id)

        raw_src_path = Path(entry.audio_path)
        if raw_src_path.is_absolute():
            _reject_symlink_ancestors(
                raw_src_path,
                f"source audio path for entry {entry.id!r}",
                stop_at=resolved_audio_root,
            )
        else:
            _check_safe_dest_wav_symlinks(resolved_audio_root, entry.audio_path)
        src_wav_path = validate_safe_audio_path(
            entry.audio_path,
            allowed_root=resolved_audio_root,
        )

        samples, orig_sr = _extract_mono_samples_and_sr(src_wav_path, np_mod=np_mod)
        if entry.audio_offset_s > 0.0 or len(samples) > int(
            round((entry.duration_s + 0.05) * orig_sr)
        ):
            total_len = len(samples)
            start_idx = max(0, min(total_len, int(round(entry.audio_offset_s * orig_sr))))
            end_idx = max(
                start_idx,
                min(total_len, int(round((entry.audio_offset_s + entry.duration_s) * orig_sr))),
            )
            samples = samples[start_idx:end_idx]
            if len(samples) == 0:
                raise ValueError(
                    f"Sliced audio segment for entry {entry.id!r} in {src_wav_path} is empty."
                )

        if orig_sr != TARGET_SAMPLE_RATE_HZ:
            samples = _resample_audio(
                samples,
                orig_sr=orig_sr,
                target_sr=TARGET_SAMPLE_RATE_HZ,
                np_mod=np_mod,
            )

        degraded_raw = degrade_fn(samples, TARGET_SAMPLE_RATE_HZ)
        degraded_1d = _require_finite_waveform_1d(degraded_raw, np_mod=np_mod)

        rel_wav, dest_wav = _build_safe_wav_paths(
            f"{entry.id}_{idx}" if len(entry.id) == 0 else entry.id,
            manifest_dir=out_dir,
            allowed_root=out_dir,
            subdir=subdir,
            fallback_prefix="telephony",
        )
        _check_safe_dest_wav_symlinks(out_dir, rel_wav)

        written = write_pcm16_wav(
            {"array": degraded_1d, "sampling_rate": TARGET_SAMPLE_RATE_HZ},
            dest_wav,
            target_sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
        )

        clamped_words = _clamp_word_spans_to_duration(entry.words, written.duration_s)
        speech_start = (
            round(min(entry.speech_start_s, written.duration_s), 6)
            if entry.speech_start_s is not None
            else None
        )
        speech_end = (
            round(min(max(entry.speech_end_s, speech_start or 0.0), written.duration_s), 6)
            if entry.speech_end_s is not None
            else None
        )

        meta = dict(entry.metadata)
        meta["degraded_telephony"] = True
        meta["degraded_dataset_tag"] = clean_tag
        meta["source_manifest"] = src_manifest_path.name
        if entry.dataset is not None:
            meta["source_dataset"] = entry.dataset

        degraded_entries.append(
            AudioManifestEntry(
                id=entry.id,
                audio_path=rel_wav,
                duration_s=written.duration_s,
                text=entry.text,
                sample_rate_hz=written.sample_rate_hz,
                split=entry.split,
                dataset=entry.dataset,
                language=entry.language,
                speakers=entry.speakers,
                words=clamped_words,
                speech_start_s=speech_start,
                speech_end_s=speech_end,
                parent_id=entry.parent_id,
                parent_start_s=entry.parent_start_s,
                parent_end_s=entry.parent_end_s,
                video_id=entry.video_id,
                channel=entry.channel,
                audio_offset_s=0.0,
                metadata=meta,
            )
        )
        total_duration_s += written.duration_s

    _atomic_write_manifest_jsonl(degraded_entries, out_manifest_path, allowed_root=out_dir)
    return {
        "source_manifest": str(src_manifest_path),
        "output_manifest": str(out_manifest_path),
        "dataset_tag": clean_tag,
        "total_entries": len(entries),
        "written_entries": len(degraded_entries),
        "total_duration_s": round(total_duration_s, 4),
    }


__all__ = [
    "ARALAS_REPO_ID",
    "CLEAN_TRAIN_SPECS",
    "DEFAULT_MAX_SEGMENT_DURATION_S",
    "FLEURS_LANG_MAP",
    "FLEURS_REPO_ID",
    "KAZAKH_STT_REPO_ID",
    "MAX_HF_AUDIO_BYTES",
    "OPEN_STT_CALLS_REPO_ID",
    "SOVA_RUDEVICES_REPO_ID",
    "TARGET_SAMPLE_RATE_HZ",
    "TIM2190_REPO_ID",
    "AralasEvalSummary",
    "AudioWriter",
    "CleanTrainSourceSpec",
    "DatasetLoader",
    "EvalSuiteSummary",
    "SourceTrainStats",
    "SplitIngestStats",
    "TelephonyEvalSuiteSummary",
    "TrainCorpusSummary",
    "WrittenAudio",
    "build_degraded_telephony_manifest",
    "default_hf_dataset_loader",
    "prepare_clean_train_corpus",
    "prepare_eval_suite",
    "prepare_telephony_eval_suite",
    "sanitize_filename_stem",
    "sanitize_word_spans",
    "write_pcm16_wav",
]
