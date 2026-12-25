"""Multi-GPU DDP fine-tuning trainer for Qwen3-ASR (Speech-LLM) with CS-weighted loss.

This module keeps all heavy GPU/ML dependencies (``torch``, ``transformers``,
``qwen_asr``, ``peft``, ``numpy``, ``soundfile``, ``safetensors``) strictly
lazy-imported so pure-Python helpers, config validation, Clean-Room license gates,
duration bucketing, and unit tests run without a GPU stack installed.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from quraq.data.augment import (
    AudioAugmentConfig,
    SpecAugmentConfig,
    apply_spec_augment,
    augment_waveform,
)
from quraq.data.license_gate import (
    LicenseAuditReport,
    LicenseTier,
    PolicyMode,
    load_and_validate_mix_yaml,
    lookup_dataset_license,
    validate_base_model,
)
from quraq.data.manifest import (
    AudioManifestEntry,
    WordSpan,
    read_manifest_jsonl,
    validate_safe_audio_path,
)
from quraq.training.losses import (
    IGNORE_INDEX,
    INTRA_WORD_MORPH_TYPES,
    compute_subword_normalized_cs_weights,
)

LOGGER = logging.getLogger(__name__)

AttnImplementation = Literal["sdpa", "flash_attention_2", "eager"]
AugmentPreset = Literal["default", "robust_telephony"]
SplitRole = Literal["train", "eval"]
_VALID_ATTN_IMPLEMENTATIONS: frozenset[str] = frozenset({"sdpa", "flash_attention_2", "eager"})
_VALID_AUGMENT_PRESETS: frozenset[str] = frozenset({"default", "robust_telephony"})
_VALID_SPLIT_ROLES: frozenset[str] = frozenset({"train", "eval"})
_DEFAULT_EOS_TOKEN: str = "<|im_end|>"  # noqa: S105
_AUDIO_PAD_TOKEN: str = "<|audio_pad|>"  # noqa: S105
_TARGET_SAMPLE_RATE_HZ: int = 16_000
_MIN_AUDIO_SAMPLES: int = 160  # 10 ms at 16 kHz
_MAX_QWEN3_AUDIO_DURATION_S: float = 30.0

_CANONICAL_LANGUAGE_MAP: dict[str, str] = {
    "kk": "Kazakh",
    "kaz": "Kazakh",
    "kazakh": "Kazakh",
    "ru": "Russian",
    "rus": "Russian",
    "russian": "Russian",
    "en": "English",
    "eng": "English",
    "english": "English",
}
_CS_LANGUAGE_ALIASES: frozenset[str] = frozenset(
    {"cs", "code_switch", "code-switch", "codeswitch", "mixed"}
)
_CS_VALID_WORD_LANGS: frozenset[str] = frozenset({"kk", "ru", "en"})
_PUNCT_STRIP_RE = re.compile(r"^[^\w\u0400-\u04FF]+|[^\w\u0400-\u04FF]+$")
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


class TrainingGateError(ValueError):
    """Raised when base model, data mix, or manifest entries fail Clean-Room gates."""


def _lazy_import(module_name: str) -> Any:
    """Import an optional runtime dependency lazily without top-level coupling."""
    return importlib.import_module(module_name)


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


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {result}.")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {type(value).__name__}.")
    return value


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    if "\x00" in value or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{name} must not contain control characters.")
    return value


def _has_latin_letter(token: str) -> bool:
    return any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in token)


def _has_cyrillic_letter(token: str) -> bool:
    return any("\u0400" <= ch <= "\u04ff" for ch in token)


def _classify_token_script(token: str) -> Literal["latin", "cyrillic", "mixed", "other"]:
    has_lat = _has_latin_letter(token)
    has_cyr = _has_cyrillic_letter(token)
    if has_lat and has_cyr:
        return "mixed"
    if has_lat:
        return "latin"
    if has_cyr:
        return "cyrillic"
    return "other"


def _trailing_letter_script(token: str) -> Literal["latin", "cyrillic"] | None:
    for ch in reversed(token):
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            return "latin"
        if "\u0400" <= ch <= "\u04ff":
            return "cyrillic"
    return None


def _normalize_align_token(token: str) -> str:
    return _PUNCT_STRIP_RE.sub("", token.strip()).lower()


def _normalize_dataset_key(dataset_id: str) -> str:
    """Normalize a dataset identifier identically to ``license_gate._normalize_key``.

    Strips Hugging Face URL/scheme prefixes, browser subpaths, revision/split
    qualifiers, and trailing ``.git`` so URL-wrapped identifiers never collapse
    to a bare URL scheme when split on ``[@:]``.
    """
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


def compute_qwen3_audio_token_length(mel_frames: int) -> int:
    """Compute expanded ``<|audio_pad|>`` token count for Qwen3-ASR AuT encoder.

    Pure-Python exact mirror of ``_get_feat_extract_output_lengths`` from
    ``processing_qwen3_asr.py``:
        ``rem = n % 100``
        ``feat = (rem - 1) // 2 + 1``
        ``out = ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (n // 100) * 13``
    """
    n = _require_strict_int(mel_frames, "mel_frames", min_value=0)
    if n == 0:
        return 0
    rem = n % 100
    feat = (rem - 1) // 2 + 1
    out = ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (n // 100) * 13
    return int(out)


@dataclass(frozen=True, slots=True)
class Qwen3ASRFeatureLength:
    """Exact pure-Python representation of Qwen3-ASR audio feature -> token length."""

    mel_frames: int
    audio_tokens: int

    @classmethod
    def compute(cls, mel_frames: int) -> int:
        """Return expanded ``<|audio_pad|>`` token count for ``mel_frames``."""
        return compute_qwen3_audio_token_length(mel_frames)

    @classmethod
    def from_mel_frames(cls, mel_frames: int) -> Qwen3ASRFeatureLength:
        """Construct a validated ``Qwen3ASRFeatureLength`` from mel frame count."""
        n = _require_strict_int(mel_frames, "mel_frames", min_value=0)
        return cls(mel_frames=n, audio_tokens=compute_qwen3_audio_token_length(n))


@dataclass(frozen=True, slots=True)
class Qwen3ASRRunConfig:
    """Typed, strictly validated run configuration for Qwen3-ASR multi-GPU DDP training."""

    train_manifest: Path
    output_dir: Path
    val_manifest: Path | None = None
    base_model: str = "Qwen/Qwen3-ASR-1.7B"
    resume_from: Path | None = None
    data_mix_config: Path | None = None
    policy_mode: PolicyMode = PolicyMode.COMMERCIAL_CLEAN
    require_non_sanctioned: bool = True
    audio_root: Path | None = None
    val_audio_root: Path | None = None
    max_epochs: int = 3
    max_steps: int | None = None
    max_batch_duration_s: float = 120.0
    max_batch_size: int = 16
    grad_accum_steps: int = 2
    learning_rate: float = 1.5e-4
    audio_tower_lr_scale: float = 0.25
    weight_decay: float = 0.01
    warmup_steps: int = 200
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0
    freeze_audio_tower: bool = False
    gradient_checkpointing: bool = True
    attn_implementation: AttnImplementation = "sdpa"
    audio_attn_implementation: AttnImplementation = "eager"
    switch_boundary_lambda: float = 2.0
    intra_word_hybrid_lambda: float = 3.0
    cs_language_tag: str = "Kazakh"
    speed_perturb_factors: tuple[float, ...] = (0.9, 1.0, 1.1)
    speed_perturb_prob: float = 0.0
    telephony_bandlimit_prob: float = 0.0
    augment_prob: float = 0.0
    spec_augment_prob: float = 0.0
    log_every_steps: int = 10
    eval_every_steps: int = 250
    save_every_steps: int = 500
    max_audio_duration_s: float = 28.0
    min_audio_duration_s: float = 0.5
    num_workers: int = 4
    seed: int = 42
    context_prompt: str = ""
    use_lora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 128
    augment_preset: AugmentPreset = "default"

    def __post_init__(self) -> None:
        self.validate()

    @property
    def resolved_audio_root(self) -> Path:
        """Directory root enforcing safe audio path resolution for training manifests."""
        return self.audio_root if self.audio_root is not None else self.train_manifest.parent

    @property
    def resolved_val_audio_root(self) -> Path | None:
        """Directory root enforcing safe audio path resolution for validation manifests."""
        if self.val_audio_root is not None:
            return self.val_audio_root
        if self.val_manifest is not None:
            return self.val_manifest.parent
        return None

    def validate(self) -> None:
        """Strictly validate all numeric bounds, paths, and policy settings."""
        if not isinstance(self.train_manifest, Path) or not str(self.train_manifest).strip():
            raise ValueError("train_manifest must be a non-empty Path.")
        if not isinstance(self.output_dir, Path) or not str(self.output_dir).strip():
            raise ValueError("output_dir must be a non-empty Path.")
        for opt_name, opt_path in (
            ("val_manifest", self.val_manifest),
            ("data_mix_config", self.data_mix_config),
            ("audio_root", self.audio_root),
            ("val_audio_root", self.val_audio_root),
        ):
            if opt_path is not None and (
                not isinstance(opt_path, Path) or not str(opt_path).strip()
            ):
                raise ValueError(f"{opt_name} must be a non-empty Path or None.")

        if self.resume_from is not None:
            if not isinstance(self.resume_from, Path):
                raise ValueError("resume_from must be a non-empty Path or None.")
            resume_str = str(self.resume_from)
            if not resume_str.strip() or self.resume_from == Path("."):
                raise ValueError("resume_from must be a non-empty checkpoint directory Path.")
            if resume_str != resume_str.strip():
                raise ValueError("resume_from must not have leading or trailing whitespace.")
            if "\x00" in resume_str or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in resume_str):
                raise ValueError("resume_from must not contain control characters.")
            if ".." in PurePosixPath(resume_str).parts or ".." in PureWindowsPath(resume_str).parts:
                raise ValueError("resume_from must not contain '..' path traversal components.")

        _require_non_empty_str(self.base_model, "base_model")
        if not isinstance(self.policy_mode, PolicyMode):
            raise ValueError(
                f"policy_mode must be a PolicyMode enum member, got {self.policy_mode!r}."
            )

        _require_bool(self.require_non_sanctioned, "require_non_sanctioned")
        _require_bool(self.freeze_audio_tower, "freeze_audio_tower")
        _require_bool(self.gradient_checkpointing, "gradient_checkpointing")
        _require_bool(self.use_lora, "use_lora")

        _require_strict_int(self.max_epochs, "max_epochs", min_value=1)
        if self.max_steps is not None:
            _require_strict_int(self.max_steps, "max_steps", min_value=1)
        _require_finite_float(
            self.max_batch_duration_s, "max_batch_duration_s", min_value=0.0, strict_min=True
        )
        _require_strict_int(self.max_batch_size, "max_batch_size", min_value=1)
        _require_strict_int(self.grad_accum_steps, "grad_accum_steps", min_value=1)

        _require_finite_float(self.learning_rate, "learning_rate", min_value=0.0, strict_min=True)
        _require_finite_float(self.audio_tower_lr_scale, "audio_tower_lr_scale", min_value=0.0)
        _require_finite_float(self.weight_decay, "weight_decay", min_value=0.0)
        _require_strict_int(self.warmup_steps, "warmup_steps", min_value=0)
        _require_finite_float(self.min_lr_ratio, "min_lr_ratio", min_value=0.0, max_value=1.0)
        _require_finite_float(self.max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True)

        if self.attn_implementation not in _VALID_ATTN_IMPLEMENTATIONS:
            allowed = ", ".join(sorted(_VALID_ATTN_IMPLEMENTATIONS))
            raise ValueError(
                f"attn_implementation must be one of {{{allowed}}}, "
                f"got {self.attn_implementation!r}."
            )
        if self.audio_attn_implementation not in _VALID_ATTN_IMPLEMENTATIONS:
            allowed = ", ".join(sorted(_VALID_ATTN_IMPLEMENTATIONS))
            raise ValueError(
                f"audio_attn_implementation must be one of {{{allowed}}}, "
                f"got {self.audio_attn_implementation!r}."
            )

        _require_finite_float(self.switch_boundary_lambda, "switch_boundary_lambda", min_value=1.0)
        _require_finite_float(
            self.intra_word_hybrid_lambda, "intra_word_hybrid_lambda", min_value=1.0
        )
        _require_non_empty_str(self.cs_language_tag, "cs_language_tag")

        if (
            not isinstance(self.speed_perturb_factors, tuple)
            or len(self.speed_perturb_factors) == 0
        ):
            raise ValueError("speed_perturb_factors must be a non-empty tuple of positive floats.")
        for idx, factor in enumerate(self.speed_perturb_factors):
            _require_finite_float(
                factor,
                f"speed_perturb_factors[{idx}]",
                min_value=0.0,
                strict_min=True,
            )

        _require_finite_float(
            self.speed_perturb_prob, "speed_perturb_prob", min_value=0.0, max_value=1.0
        )
        _require_finite_float(
            self.telephony_bandlimit_prob,
            "telephony_bandlimit_prob",
            min_value=0.0,
            max_value=1.0,
        )
        _require_finite_float(
            self.augment_prob,
            "augment_prob",
            min_value=0.0,
            max_value=1.0,
        )
        _require_finite_float(
            self.spec_augment_prob,
            "spec_augment_prob",
            min_value=0.0,
            max_value=1.0,
        )

        _require_strict_int(self.log_every_steps, "log_every_steps", min_value=1)
        _require_strict_int(self.eval_every_steps, "eval_every_steps", min_value=1)
        _require_strict_int(self.save_every_steps, "save_every_steps", min_value=1)

        min_dur = _require_finite_float(
            self.min_audio_duration_s, "min_audio_duration_s", min_value=0.0
        )
        max_dur = _require_finite_float(
            self.max_audio_duration_s, "max_audio_duration_s", min_value=0.0, strict_min=True
        )
        if min_dur >= max_dur:
            raise ValueError(
                f"min_audio_duration_s ({min_dur}) must be < max_audio_duration_s ({max_dur})."
            )

        _require_strict_int(self.num_workers, "num_workers", min_value=0)
        _require_strict_int(self.seed, "seed")
        if not isinstance(self.context_prompt, str):
            raise ValueError(
                f"context_prompt must be a string, got {type(self.context_prompt).__name__}."
            )
        _require_strict_int(self.lora_rank, "lora_rank", min_value=1)
        _require_strict_int(self.lora_alpha, "lora_alpha", min_value=1)
        if not isinstance(self.augment_preset, str) or (
            self.augment_preset not in _VALID_AUGMENT_PRESETS
        ):
            allowed = ", ".join(sorted(_VALID_AUGMENT_PRESETS))
            raise ValueError(
                f"augment_preset must be one of {{{allowed}}}, got {self.augment_preset!r}."
            )


@dataclass(frozen=True, slots=True)
class TrainingRunResult:
    """Structured summary returned by ``run_qwen3_asr_training``."""

    output_dir: Path
    final_checkpoint_dir: Path
    best_checkpoint_dir: Path | None
    global_steps: int
    epochs_completed: int
    train_samples: int
    val_samples: int
    final_train_loss: float | None
    best_val_loss: float | None
    world_size: int
    metrics_path: Path
    skipped_steps: int = 0


def resolve_qwen_language_name(
    lang_code: str | None,
    *,
    cs_language_tag: str = "Kazakh",
) -> str:
    """Map Quraq ISO/CS language tags to canonical Qwen3-ASR language names."""
    canonical_cs = _require_non_empty_str(cs_language_tag, "cs_language_tag").strip()
    if lang_code is None:
        return canonical_cs
    cleaned = lang_code.strip()
    if not cleaned:
        return canonical_cs
    lowered = cleaned.lower()
    if lowered in _CS_LANGUAGE_ALIASES:
        return canonical_cs
    mapped = _CANONICAL_LANGUAGE_MAP.get(lowered)
    if mapped is not None:
        return mapped
    if any(ch.isupper() for ch in cleaned):
        return cleaned
    return cleaned.capitalize()


def format_qwen3_asr_target(
    transcript: str,
    language_name: str,
    *,
    eos_token: str = _DEFAULT_EOS_TOKEN,
) -> str:
    """Format the canonical Qwen3-ASR assistant target string."""
    lang_clean = _require_non_empty_str(language_name, "language_name").strip()
    if not isinstance(eos_token, str) or not eos_token:
        raise ValueError("eos_token must be a non-empty string.")
    if not isinstance(transcript, str):
        raise ValueError(f"transcript must be a string, got {type(transcript).__name__}.")
    return f"language {lang_clean}<asr_text>{transcript.strip()}{eos_token}"


def _align_word_spans(
    tokens: Sequence[str],
    words: Sequence[WordSpan],
) -> list[WordSpan] | None:
    """Align manifest ``WordSpan`` annotations to whitespace tokens if compatible."""
    if not words:
        return None
    candidates: list[list[WordSpan]] = []
    if len(words) == len(tokens):
        candidates.append(list(words))
    word_only = [w for w in words if w.token_type == "word"]  # noqa: S105
    if len(word_only) == len(tokens) and len(word_only) != len(words):
        candidates.append(word_only)

    for cand in candidates:
        matched = True
        for tok, span in zip(tokens, cand, strict=True):
            norm_tok = _normalize_align_token(tok)
            norm_span = _normalize_align_token(span.text)
            if norm_tok and norm_span and norm_tok != norm_span:
                matched = False
                break
        if matched:
            return cand
    return None


def detect_cs_word_flags(
    text: str,
    words: Sequence[WordSpan] = (),
) -> tuple[list[str], list[bool], list[bool]]:
    """Detect code-switching boundaries and intra-word hybrids per whitespace token.

    When aligned ``WordSpan`` annotations are available, ``WordSpan.lang`` transitions
    across ``{kk, ru, en}`` and ``WordSpan.morph_type in INTRA_WORD_MORPH_TYPES`` take
    precedence (capturing Cyrillic-Cyrillic KK<->RU switches and hybrids). Otherwise,
    falls back deterministically to script-level Latin/Cyrillic analysis.
    """
    tokens = text.split()
    if not tokens:
        return ([], [], [])

    aligned = _align_word_spans(tokens, words)
    is_switch: list[bool] = [False] * len(tokens)
    is_hybrid: list[bool] = [False] * len(tokens)

    if aligned is not None:
        prev_lang: str | None = None
        for idx, (tok, span) in enumerate(zip(tokens, aligned, strict=True)):
            morph = (span.morph_type or "").strip().lower()
            if morph in INTRA_WORD_MORPH_TYPES or _classify_token_script(tok) == "mixed":
                is_hybrid[idx] = True

            lang = span.lang.strip().lower() if span.lang is not None else None
            if lang in _CS_VALID_WORD_LANGS:
                if prev_lang is not None and lang != prev_lang:
                    is_switch[idx] = True
                prev_lang = lang
        return (tokens, is_switch, is_hybrid)

    prev_script: Literal["latin", "cyrillic"] | None = None
    for idx, tok in enumerate(tokens):
        script = _classify_token_script(tok)
        if script == "mixed":
            is_hybrid[idx] = True
            trailing = _trailing_letter_script(tok)
            if trailing is not None:
                prev_script = trailing
        elif script in ("latin", "cyrillic"):
            if prev_script is not None and script != prev_script:
                is_switch[idx] = True
            prev_script = script

    return (tokens, is_switch, is_hybrid)


def build_subword_token_weights(
    transcript: str,
    encode_fn: Callable[[str], list[int]],
    *,
    words: Sequence[WordSpan] = (),
    switch_lambda: float = 2.0,
    intra_word_lambda: float = 3.0,
) -> tuple[list[int], list[float]]:
    """Encode ``transcript`` word-by-word and compute subword-normalized CS weights.

    Preserves leading whitespace on non-initial words (matching BPE ``Ġ`` word starts)
    and delegates weight computation to ``compute_subword_normalized_cs_weights`` so the
    sum of token weights across all ``k_i`` subwords of word ``i`` equals ``w_i``.
    """
    tokens, is_switch, is_hybrid = detect_cs_word_flags(transcript, words=words)
    if not tokens:
        return ([], [])

    token_ids: list[int] = []
    subwords_per_word: list[int] = []
    for idx, tok in enumerate(tokens):
        piece = tok if idx == 0 else f" {tok}"
        piece_ids = list(encode_fn(piece))
        if not piece_ids:
            raise ValueError(f"encode_fn produced 0 tokens for word {idx} ({piece!r}).")
        token_ids.extend(piece_ids)
        subwords_per_word.append(len(piece_ids))

    weights = compute_subword_normalized_cs_weights(
        is_switch,
        is_hybrid,
        subwords_per_word,
        switch_lambda=switch_lambda,
        intra_word_lambda=intra_word_lambda,
    )
    return (token_ids, weights)


def compute_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate with edge-case guards."""
    step_val = _require_strict_int(step, "step", min_value=0)
    total_val = _require_strict_int(total_steps, "total_steps", min_value=1)
    warmup_val = _require_strict_int(warmup_steps, "warmup_steps", min_value=0)
    lr = _require_finite_float(base_lr, "base_lr", min_value=0.0, strict_min=True)
    min_ratio = _require_finite_float(min_lr_ratio, "min_lr_ratio", min_value=0.0, max_value=1.0)

    min_lr = lr * min_ratio
    if total_val <= 1:
        return lr
    if step_val >= total_val:
        return min_lr
    if warmup_val > 0 and step_val < warmup_val:
        return lr * (float(step_val) / float(warmup_val))

    decay_steps = max(1, total_val - warmup_val)
    progress = min(1.0, max(0.0, float(step_val - warmup_val) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


class DurationBucketBatchSampler:
    """Deterministic duration-bucketed micro-batch sampler with DDP rank sharding.

    Guarantees identical batch counts across all DDP ranks (``drop_last=True`` when
    ``world_size > 1``) so NCCL collectives never deadlock on uneven epoch tails.
    """

    def __init__(
        self,
        durations: Sequence[float],
        max_batch_duration_s: float,
        max_batch_size: int = 16,
        *,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool | None = None,
        shuffle: bool = True,
    ) -> None:
        self._max_batch_duration_s = _require_finite_float(
            max_batch_duration_s, "max_batch_duration_s", min_value=0.0, strict_min=True
        )
        self._max_batch_size = _require_strict_int(max_batch_size, "max_batch_size", min_value=1)
        self._seed = _require_strict_int(seed, "seed")
        self._world_size = _require_strict_int(world_size, "world_size", min_value=1)
        self._rank = _require_strict_int(rank, "rank", min_value=0, max_value=self._world_size - 1)
        self._shuffle = _require_bool(shuffle, "shuffle")

        if drop_last is None:
            self._drop_last = self._world_size > 1
        else:
            self._drop_last = _require_bool(drop_last, "drop_last")
            if self._world_size > 1 and not self._drop_last:
                raise ValueError(
                    "drop_last=True is required when world_size > 1 to prevent DDP deadlocks."
                )

        self._durations: tuple[float, ...] = tuple(
            _require_finite_float(d, f"durations[{idx}]", min_value=0.0, strict_min=True)
            for idx, d in enumerate(durations)
        )
        self._epoch: int = 0
        self._cached_batches: list[list[int]] = self._build_rank_batches(self._epoch)

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_epoch(self, epoch: int) -> None:
        """Set epoch index and deterministically rebuild rank-sharded batches."""
        self._epoch = _require_strict_int(epoch, "epoch", min_value=0)
        self._cached_batches = self._build_rank_batches(self._epoch)

    def _build_global_batches(self, epoch: int) -> list[list[int]]:
        n_samples = len(self._durations)
        if n_samples == 0:
            return []

        sorted_indices = sorted(
            range(n_samples),
            key=lambda idx: (self._durations[idx], idx),
        )
        rng = random.Random(self._seed + epoch)  # noqa: S311

        if self._shuffle:
            # Shuffle within duration-local mega-buckets so pairing varies across epochs
            # while keeping intra-batch padding waste minimal.
            bucket_span = max(self._max_batch_size * 4, 1)
            reordered: list[int] = []
            for start in range(0, n_samples, bucket_span):
                chunk = sorted_indices[start : start + bucket_span]
                rng.shuffle(chunk)
                reordered.extend(chunk)
            ordered_indices = reordered
        else:
            ordered_indices = sorted_indices

        batches: list[list[int]] = []
        current_batch: list[int] = []
        current_max_dur = 0.0

        for idx in ordered_indices:
            dur = self._durations[idx]
            if not current_batch:
                current_batch = [idx]
                current_max_dur = dur
                continue

            candidate_max = max(current_max_dur, dur)
            candidate_padded_dur = candidate_max * float(len(current_batch) + 1)
            if (
                len(current_batch) < self._max_batch_size
                and candidate_padded_dur <= self._max_batch_duration_s + 1e-9
            ):
                current_batch.append(idx)
                current_max_dur = candidate_max
            else:
                batches.append(current_batch)
                current_batch = [idx]
                current_max_dur = dur

        if current_batch:
            batches.append(current_batch)

        if self._shuffle:
            rng.shuffle(batches)

        return batches

    def _build_rank_batches(self, epoch: int) -> list[list[int]]:
        batches = self._build_global_batches(epoch)
        if self._world_size == 1:
            return batches
        usable = (len(batches) // self._world_size) * self._world_size
        trimmed = batches[:usable]
        return trimmed[self._rank :: self._world_size]

    def __len__(self) -> int:
        return len(self._cached_batches)

    def __iter__(self) -> Iterator[list[int]]:
        for batch in self._cached_batches:
            yield list(batch)


def validate_manifest_license_gates(
    entries: Sequence[AudioManifestEntry],
    *,
    policy_mode: PolicyMode,
    allow_rd_only_aralas: bool = False,
    allow_share_alike: bool = False,
    allow_non_commercial_rd: bool = False,
    approved_yellow_datasets: Collection[str] = (),
    allowed_declared_datasets: Collection[str] = (),
    split_role: SplitRole = "train",
) -> None:
    """Enforce Clean-Room license policy across actual manifest entries.

    Audits every distinct non-empty ``entry.dataset`` against
    ``quraq.data.license_gate`` so blocked, non-commercial, ShareAlike, unapproved
    YELLOW, eval-only (in ``train``), spoofed, or undeclared datasets cannot bypass
    config-level gates inside JSONL manifests.
    """
    if not isinstance(policy_mode, PolicyMode):
        raise ValueError(f"policy_mode must be a PolicyMode enum member, got {policy_mode!r}.")
    if split_role not in _VALID_SPLIT_ROLES:
        raise ValueError(f"split_role must be 'train' or 'eval', got {split_role!r}.")
    _require_bool(allow_rd_only_aralas, "allow_rd_only_aralas")
    _require_bool(allow_share_alike, "allow_share_alike")
    _require_bool(allow_non_commercial_rd, "allow_non_commercial_rd")

    approved_yellow_norm: set[str] = set()
    for item in approved_yellow_datasets:
        norm = _normalize_dataset_key(item)
        if norm:
            approved_yellow_norm.add(norm)
            resolved = lookup_dataset_license(item)
            if resolved is not None:
                approved_yellow_norm.add(_normalize_dataset_key(resolved.dataset_id))

    allowed_declared_norm: set[str] = {
        _normalize_dataset_key(item)
        for item in allowed_declared_datasets
        if isinstance(item, str) and item.strip()
    }

    seen_datasets: dict[str, None] = {}
    for entry in entries:
        if entry.dataset is not None and entry.dataset.strip():
            seen_datasets[entry.dataset.strip()] = None

    violations: list[str] = []
    for dataset_id in seen_datasets:
        info = lookup_dataset_license(dataset_id)
        if info is None:
            norm_id = _normalize_dataset_key(dataset_id)
            parts = [p for p in norm_id.split("/") if p]
            spoof_match = None
            for part in parts:
                part_info = lookup_dataset_license(part)
                if part_info is not None and (
                    part_info.tier is LicenseTier.RED or part_info.is_non_commercial
                ):
                    spoof_match = part_info
                    break
            if spoof_match is not None:
                violations.append(
                    f"[DECLARED_LICENSE_SPOOF_BLOCKED] Manifest dataset {dataset_id!r} matches "
                    f"blocked registry entry {spoof_match.dataset_id!r}."
                )
                continue
            if norm_id not in allowed_declared_norm:
                violations.append(
                    f"[UNKNOWN_DATASET] Manifest dataset {dataset_id!r} is not in "
                    "DATASET_REGISTRY and not declared in allowed_declared_datasets "
                    "(fail-closed)."
                )
            continue

        canonical_id = info.dataset_id
        if info.is_eval_only and split_role == "train":
            violations.append(
                f"[EVAL_ONLY_DATASET_IN_TRAIN] Dataset {canonical_id!r} is designated "
                "eval-only and must not appear in training manifests."
            )

        if canonical_id == "InflexionLab/Aralas":
            if not (policy_mode is PolicyMode.RD_ONLY and allow_rd_only_aralas):
                violations.append(
                    f"[ARALAS_COMMERCIAL_BLOCKED] Dataset {canonical_id!r} is blocked in "
                    f"policy_mode={policy_mode.value!r} (allowed only in policy_mode='rd_only' "
                    "with allow_rd_only_aralas=True)."
                )
            continue

        if info.tier is LicenseTier.RED or info.is_non_commercial:
            if not (policy_mode is PolicyMode.RD_ONLY and allow_non_commercial_rd):
                violations.append(
                    f"[RED_DATASET_BLOCKED] Dataset {canonical_id!r} ({info.license_spdx}) "
                    f"is RED/non-commercial and blocked in policy_mode={policy_mode.value!r}."
                )
            continue

        if info.is_share_alike:
            if policy_mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED):
                violations.append(
                    f"[SHARE_ALIKE_BLOCKED] ShareAlike dataset {canonical_id!r} "
                    f"({info.license_spdx}) is blocked in policy_mode={policy_mode.value!r}."
                )
            elif not allow_share_alike:
                violations.append(
                    f"[SHARE_ALIKE_OPT_IN_REQUIRED] ShareAlike dataset {canonical_id!r} "
                    f"({info.license_spdx}) requires allow_share_alike=True."
                )
            continue

        if info.tier is LicenseTier.YELLOW or info.requires_legal_signoff:
            is_approved = (
                _normalize_dataset_key(canonical_id) in approved_yellow_norm
                or _normalize_dataset_key(dataset_id) in approved_yellow_norm
            )
            if not is_approved:
                violations.append(
                    f"[YELLOW_LEGAL_REVIEW_REQUIRED] YELLOW dataset {canonical_id!r} "
                    f"({info.license_spdx}) requires explicit approval in "
                    "approved_yellow_datasets."
                )
            continue

        if (
            policy_mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED)
            and not info.commercial_allowed
        ):
            violations.append(
                f"[COMMERCIAL_NOT_ALLOWED] Dataset {canonical_id!r} ({info.license_spdx}) "
                f"is not permitted in policy_mode={policy_mode.value!r}."
            )

    if violations:
        joined = "; ".join(violations)
        raise TrainingGateError(
            f"Manifest failed Clean-Room license gate (split_role={split_role!r}, "
            f"policy_mode={policy_mode.value!r}): {joined}"
        )


def _validate_training_gates_with_report(
    cfg: Qwen3ASRRunConfig,
) -> LicenseAuditReport | None:
    cfg.validate()

    model_report = validate_base_model(
        cfg.base_model,
        policy_mode=cfg.policy_mode,
        require_non_sanctioned=cfg.require_non_sanctioned,
    )
    if not model_report.passed:
        reasons = "; ".join(f"[{v.code}] {v.message}" for v in model_report.violations)
        raise TrainingGateError(
            f"Base model {cfg.base_model!r} failed license/sanctions gate "
            f"(policy_mode={cfg.policy_mode.value!r}, "
            f"require_non_sanctioned={cfg.require_non_sanctioned}): {reasons}"
        )

    if cfg.data_mix_config is None:
        return None

    mix_report = load_and_validate_mix_yaml(cfg.data_mix_config)
    if not mix_report.passed:
        reasons = "; ".join(f"[{v.code}] {v.message}" for v in mix_report.violations)
        raise TrainingGateError(
            f"Data mix config '{cfg.data_mix_config}' failed Clean-Room license gate: {reasons}"
        )
    if mix_report.policy_mode is not cfg.policy_mode:
        raise TrainingGateError(
            f"Data mix config '{cfg.data_mix_config}' declares "
            f"policy_mode={mix_report.policy_mode.value!r}, which does not match "
            f"run policy_mode={cfg.policy_mode.value!r}."
        )
    if cfg.require_non_sanctioned and any(
        w.code == "SANCTIONS_VENDOR_RISK_ACCEPTED" for w in mix_report.warnings
    ):
        raise TrainingGateError(
            f"Data mix config '{cfg.data_mix_config}' accepted a sanctioned vendor "
            f"model while run require_non_sanctioned=True."
        )
    return mix_report


def validate_training_gates(cfg: Qwen3ASRRunConfig) -> None:
    """Enforce Clean-Room license & non-sanctioned vendor gates prior to training.

    Raises:
        TrainingGateError: If the base model or optional data mix fails policy checks.
        FileNotFoundError: If ``cfg.data_mix_config`` does not exist.
    """
    _validate_training_gates_with_report(cfg)


# ---------------------------------------------------------------------------
# Lazy-Imported Runtime Audio, Dataset, Loss, and multi-GPU DDP Engine
# ---------------------------------------------------------------------------


def _resample_waveform_linear(waveform: Any, src_sr: int, dst_sr: int, np_mod: Any) -> Any:
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got src_sr={src_sr}, dst_sr={dst_sr}.")
    if src_sr == dst_sr or len(waveform) == 0:
        return waveform.astype(np_mod.float32, copy=False)
    dst_len = max(1, int(round(len(waveform) * (float(dst_sr) / float(src_sr)))))
    if len(waveform) == 1:
        return np_mod.full(dst_len, float(waveform[0]), dtype=np_mod.float32)
    src_positions = np_mod.linspace(0.0, float(len(waveform) - 1), num=len(waveform))
    dst_positions = np_mod.linspace(0.0, float(len(waveform) - 1), num=dst_len)
    return np_mod.interp(dst_positions, src_positions, waveform).astype(np_mod.float32)


def _apply_waveform_augmentations(
    waveform: Any,
    cfg: Qwen3ASRRunConfig,
    rng: random.Random,
    np_mod: Any,
) -> Any:
    out = waveform
    max_dur_s = max(
        _MIN_AUDIO_SAMPLES / float(_TARGET_SAMPLE_RATE_HZ),
        min(_MAX_QWEN3_AUDIO_DURATION_S, cfg.max_audio_duration_s),
    )
    max_samples = int(round(max_dur_s * _TARGET_SAMPLE_RATE_HZ))

    if cfg.augment_prob > 0.0:
        if cfg.augment_preset == "robust_telephony":
            aug_cfg = replace(
                AudioAugmentConfig.training_robust_preset(prob=cfg.augment_prob),
                max_output_duration_s=max_dur_s,
            )
        else:
            aug_cfg = AudioAugmentConfig(
                prob=cfg.augment_prob,
                max_output_duration_s=max_dur_s,
            )
        out = augment_waveform(out, _TARGET_SAMPLE_RATE_HZ, aug_cfg, rng=rng)
        if len(out) < _MIN_AUDIO_SAMPLES:
            out = np_mod.pad(out, (0, _MIN_AUDIO_SAMPLES - len(out)), mode="constant")
        return out

    if cfg.speed_perturb_prob > 0.0 and rng.random() < cfg.speed_perturb_prob and len(out) > 1:
        valid_factors = [
            f
            for f in cfg.speed_perturb_factors
            if max(_MIN_AUDIO_SAMPLES, int(round(len(out) / f))) <= max_samples
        ]
        if valid_factors:
            factor = rng.choice(valid_factors)
            if abs(factor - 1.0) > 1e-6:
                new_len = max(_MIN_AUDIO_SAMPLES, int(round(len(out) / factor)))
                src_x = np_mod.linspace(0.0, float(len(out) - 1), num=len(out))
                dst_x = np_mod.linspace(0.0, float(len(out) - 1), num=new_len)
                out = np_mod.interp(dst_x, src_x, out).astype(np_mod.float32)

    if cfg.telephony_bandlimit_prob > 0.0 and rng.random() < cfg.telephony_bandlimit_prob:
        # 16 kHz -> 8 kHz -> 16 kHz bandlimit simulation preserving exact sample length.
        orig_len = len(out)
        down = _resample_waveform_linear(out, _TARGET_SAMPLE_RATE_HZ, 8_000, np_mod)
        out = _resample_waveform_linear(down, 8_000, _TARGET_SAMPLE_RATE_HZ, np_mod)
        if len(out) > orig_len:
            out = out[:orig_len]
        elif len(out) < orig_len:
            out = np_mod.pad(out, (0, orig_len - len(out)), mode="constant")

    if len(out) < _MIN_AUDIO_SAMPLES:
        out = np_mod.pad(out, (0, _MIN_AUDIO_SAMPLES - len(out)), mode="constant")
    return out


def _load_audio_segment(
    entry: AudioManifestEntry,
    *,
    audio_root: Path,
    np_mod: Any,
    sf_mod: Any,
    target_sr: int = _TARGET_SAMPLE_RATE_HZ,
) -> Any:
    resolved = validate_safe_audio_path(entry.audio_path, allowed_root=audio_root)
    with sf_mod.SoundFile(str(resolved), mode="r") as sf_handle:
        file_sr = int(sf_handle.samplerate)
        if file_sr <= 0:
            raise ValueError(f"Invalid audio sample rate {file_sr} in {resolved}.")
        total_frames = int(len(sf_handle))
        start_frame = min(total_frames, max(0, int(round(entry.audio_offset_s * file_sr))))
        n_frames = max(1, int(round(entry.duration_s * file_sr)))
        sf_handle.seek(start_frame)
        data = sf_handle.read(frames=n_frames, dtype="float32", always_2d=True)

    if data.shape[0] == 0:
        return np_mod.zeros(_MIN_AUDIO_SAMPLES, dtype=np_mod.float32)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    mono = np_mod.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    mono = _resample_waveform_linear(mono, file_sr, target_sr, np_mod)
    if len(mono) < _MIN_AUDIO_SAMPLES:
        mono = np_mod.pad(mono, (0, _MIN_AUDIO_SAMPLES - len(mono)), mode="constant")
    return mono.astype(np_mod.float32, copy=False)


class _ManifestEntryDataset:
    """Thin indexable dataset wrapper over validated ``AudioManifestEntry`` objects."""

    def __init__(self, entries: Sequence[AudioManifestEntry]) -> None:
        self._entries = list(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, idx: int) -> AudioManifestEntry:
        return self._entries[idx]


class _Qwen3ASRCollator:
    """Right-padded Qwen3-ASR collator with exact token/label/weight alignment."""

    def __init__(
        self,
        *,
        processor: Any,
        cfg: Qwen3ASRRunConfig,
        audio_root: Path,
        is_train: bool,
        seed: int,
        split_role: SplitRole | None = None,
    ) -> None:
        if split_role is not None:
            if split_role not in _VALID_SPLIT_ROLES:
                raise ValueError(f"split_role must be 'train' or 'eval', got {split_role!r}.")
            if (split_role == "train") != is_train:
                raise ValueError(f"split_role={split_role!r} contradicts is_train={is_train!r}.")
            resolved_role: SplitRole = split_role
        else:
            resolved_role = "train" if is_train else "eval"

        self._processor = processor
        self._tokenizer = processor.tokenizer
        self._cfg = cfg
        self._audio_root = audio_root
        self._is_train = is_train
        self._split_role: SplitRole = resolved_role
        self._base_seed = seed
        self._rng = random.Random(seed)  # noqa: S311
        self._worker_rng_pid: int | None = None
        self._worker_rng_id: int | None = None

        messages = [
            {"role": "system", "content": cfg.context_prompt},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        self._prefix_text: str = str(
            processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        )
        self._eos_token: str = str(
            getattr(self._tokenizer, "eos_token", None) or _DEFAULT_EOS_TOKEN
        )
        self._prefix_base_ids: list[int] = list(
            self._tokenizer.encode(self._prefix_text, add_special_tokens=False)
        )
        audio_pad_id = self._tokenizer.convert_tokens_to_ids(_AUDIO_PAD_TOKEN)
        if not isinstance(audio_pad_id, int) or audio_pad_id < 0:
            raise ValueError(f"Tokenizer is missing required special token {_AUDIO_PAD_TOKEN!r}.")
        self._audio_pad_id: int = audio_pad_id

        self._eos_ids: list[int] = list(
            self._tokenizer.encode(self._eos_token, add_special_tokens=False)
        )
        if not self._eos_ids:
            raise ValueError(f"EOS token {self._eos_token!r} encoded to 0 tokens.")

        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self._tokenizer, "eos_token_id", None)
        if not isinstance(pad_id, int):
            pad_id = self._eos_ids[0]
        self._pad_token_id: int = pad_id

    def _ensure_worker_rng(self) -> None:
        data_mod = _lazy_import("torch.utils.data")
        worker_info = data_mod.get_worker_info()
        worker_id = int(worker_info.id) if worker_info is not None else -1
        cur_pid = os.getpid()
        if self._worker_rng_id != worker_id or self._worker_rng_pid != cur_pid:
            if worker_info is not None:
                worker_seed = (
                    int(worker_info.seed) + self._base_seed * 1_000_003 + worker_id * 97
                ) % (2**32)
            else:
                worker_seed = self._base_seed % (2**32)
            self._rng = random.Random(worker_seed)  # noqa: S311
            self._worker_rng_id = worker_id
            self._worker_rng_pid = cur_pid

    def _encode_no_special(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def _expand_prefix_ids(self, audio_tokens: int) -> list[int]:
        expanded: list[int] = []
        for tok_id in self._prefix_base_ids:
            if tok_id == self._audio_pad_id:
                expanded.extend([self._audio_pad_id] * audio_tokens)
            else:
                expanded.append(tok_id)
        return expanded

    def __call__(self, entries: Sequence[AudioManifestEntry]) -> dict[str, Any]:
        if not entries:
            raise ValueError("Cannot collate an empty batch of AudioManifestEntry.")

        torch_mod = _lazy_import("torch")
        np_mod = _lazy_import("numpy")
        sf_mod = _lazy_import("soundfile")
        self._ensure_worker_rng()

        waveforms: list[Any] = []
        for entry in entries:
            wav = _load_audio_segment(
                entry,
                audio_root=self._audio_root,
                np_mod=np_mod,
                sf_mod=sf_mod,
            )
            if self._split_role == "train":
                sample_rng = random.Random(self._rng.randrange(0, 2**32))  # noqa: S311
                wav = _apply_waveform_augmentations(wav, self._cfg, sample_rng, np_mod)
            waveforms.append(wav)

        feat_batch = self._processor.feature_extractor(
            waveforms,
            sampling_rate=_TARGET_SAMPLE_RATE_HZ,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = feat_batch["input_features"]
        feature_attention_mask = feat_batch["attention_mask"]
        valid_mel_lengths = [
            int(feature_attention_mask[b_idx].sum().item()) for b_idx in range(len(entries))
        ]
        if self._split_role == "train" and self._cfg.spec_augment_prob > 0.0:
            spec_cfg = SpecAugmentConfig(prob=self._cfg.spec_augment_prob)
            spec_rng = random.Random(self._rng.randrange(0, 2**32))  # noqa: S311
            input_features = apply_spec_augment(
                input_features,
                spec_cfg,
                rng=spec_rng,
                mask_value=0.0,
                valid_lengths=valid_mel_lengths,
            )

        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        batch_weights: list[list[float]] = []

        for b_idx, entry in enumerate(entries):
            mel_frames = valid_mel_lengths[b_idx]
            audio_tokens = compute_qwen3_audio_token_length(mel_frames)
            expanded_prefix_ids = self._expand_prefix_ids(audio_tokens)

            lang_name = resolve_qwen_language_name(
                entry.language, cs_language_tag=self._cfg.cs_language_tag
            )
            header_ids = self._encode_no_special(f"language {lang_name}<asr_text>")
            transcript_ids, cs_weights = build_subword_token_weights(
                entry.text.strip(),
                self._encode_no_special,
                words=entry.words,
                switch_lambda=self._cfg.switch_boundary_lambda,
                intra_word_lambda=self._cfg.intra_word_hybrid_lambda,
            )
            eos_ids = self._eos_ids

            sample_ids = expanded_prefix_ids + header_ids + transcript_ids + eos_ids
            sample_labels = (
                [IGNORE_INDEX] * len(expanded_prefix_ids) + header_ids + transcript_ids + eos_ids
            )
            sample_weights = (
                [0.0] * len(expanded_prefix_ids)
                + [1.0] * len(header_ids)
                + cs_weights
                + [1.0] * len(eos_ids)
            )
            batch_ids.append(sample_ids)
            batch_labels.append(sample_labels)
            batch_weights.append(sample_weights)

        max_len = max(len(seq) for seq in batch_ids)
        padded_ids: list[list[int]] = []
        padded_mask: list[list[int]] = []
        padded_labels: list[list[int]] = []
        padded_weights: list[list[float]] = []

        for s_ids, s_labels, s_weights in zip(batch_ids, batch_labels, batch_weights, strict=True):
            pad_len = max_len - len(s_ids)
            padded_ids.append(s_ids + [self._pad_token_id] * pad_len)
            padded_mask.append([1] * len(s_ids) + [0] * pad_len)
            padded_labels.append(s_labels + [IGNORE_INDEX] * pad_len)
            padded_weights.append(s_weights + [0.0] * pad_len)

        return {
            "input_ids": torch_mod.tensor(padded_ids, dtype=torch_mod.long),
            "attention_mask": torch_mod.tensor(padded_mask, dtype=torch_mod.long),
            "input_features": input_features,
            "feature_attention_mask": feature_attention_mask,
            "labels": torch_mod.tensor(padded_labels, dtype=torch_mod.long),
            "token_weights": torch_mod.tensor(padded_weights, dtype=torch_mod.float32),
        }


def _compute_weighted_ce_loss(
    logits: Any,
    labels: Any,
    token_weights: Any,
    *,
    f_module: Any,
) -> tuple[Any, Any]:
    """Compute FP32 subword-normalized CS-weighted causal LM cross-entropy loss."""
    vocab_size = int(logits.shape[-1])
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_weights = token_weights[:, 1:]

    per_tok_loss = f_module.cross_entropy(
        shift_logits.float().reshape(-1, vocab_size),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view_as(shift_labels)

    valid = (shift_labels != IGNORE_INDEX).to(dtype=per_tok_loss.dtype)
    eff_weights = shift_weights.to(dtype=per_tok_loss.dtype) * valid
    denom = eff_weights.sum()
    loss = (per_tok_loss * eff_weights).sum() / denom.clamp(min=1e-6)
    return loss, denom


def _build_optimizer_param_groups(
    thinker: Any,
    cfg: Qwen3ASRRunConfig,
) -> list[dict[str, Any]]:
    audio_decay: list[Any] = []
    audio_no_decay: list[Any] = []
    llm_decay: list[Any] = []
    llm_no_decay: list[Any] = []

    for name, param in thinker.named_parameters():
        if not param.requires_grad:
            continue
        is_audio = name.startswith("audio_tower.")
        is_no_decay = param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower()
        if is_audio:
            (audio_no_decay if is_no_decay else audio_decay).append(param)
        else:
            (llm_no_decay if is_no_decay else llm_decay).append(param)

    groups: list[dict[str, Any]] = []
    audio_lr = cfg.learning_rate * cfg.audio_tower_lr_scale
    if audio_decay:
        groups.append(
            {
                "params": audio_decay,
                "lr": audio_lr,
                "weight_decay": cfg.weight_decay,
                "lr_scale": cfg.audio_tower_lr_scale,
            }
        )
    if audio_no_decay:
        groups.append(
            {
                "params": audio_no_decay,
                "lr": audio_lr,
                "weight_decay": 0.0,
                "lr_scale": cfg.audio_tower_lr_scale,
            }
        )
    if llm_decay:
        groups.append(
            {
                "params": llm_decay,
                "lr": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "lr_scale": 1.0,
            }
        )
    if llm_no_decay:
        groups.append(
            {
                "params": llm_no_decay,
                "lr": cfg.learning_rate,
                "weight_decay": 0.0,
                "lr_scale": 1.0,
            }
        )
    if not groups:
        raise ValueError("No trainable parameters found in Qwen3-ASR thinker model.")
    return groups


_FULL_CHECKPOINT_WEIGHT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


def _validate_resume_checkpoint_dir(resume_from: Path) -> Path:
    """Validate a local full-weights checkpoint directory prior to DDP/model loading.

    Rejects symlinks, missing/non-directory paths, LoRA-only adapter directories,
    and directories missing ``config.json`` or full model weight files.
    """
    if resume_from.is_symlink():
        raise ValueError(f"Resume checkpoint path must not be a symlink: {resume_from}")
    if not resume_from.is_dir():
        raise FileNotFoundError(f"Resume checkpoint directory not found: {resume_from}")

    resolved = resume_from.resolve(strict=True)
    has_full_weights = (
        any((resolved / name).is_file() for name in _FULL_CHECKPOINT_WEIGHT_FILES)
        or any(p.is_file() for p in resolved.glob("model-*.safetensors"))
        or any(p.is_file() for p in resolved.glob("pytorch_model-*.bin"))
    )
    has_lora_markers = (resolved / "lora_adapter").is_dir() or (
        resolved / "adapter_config.json"
    ).is_file()
    if has_lora_markers and not has_full_weights:
        raise ValueError(
            f"Resume checkpoint directory '{resolved}' appears to be a LoRA-only adapter "
            "checkpoint without full model weights. Merge the adapter into full weights "
            "before resuming with resume_from."
        )
    if not (resolved / "config.json").is_file():
        raise ValueError(
            f"Resume checkpoint directory '{resolved}' is missing required 'config.json'."
        )
    if not has_full_weights:
        raise ValueError(
            f"Resume checkpoint directory '{resolved}' is missing full model weights "
            "(expected model.safetensors, model.safetensors.index.json, pytorch_model.bin, "
            "pytorch_model.bin.index.json, or sharded model-*.safetensors / pytorch_model-*.bin)."
        )
    return resolved


def _has_processor_files(ckpt_dir: Path) -> bool:
    """Return True if ``ckpt_dir`` contains audio preprocessor and tokenizer files."""
    has_preprocessor = (ckpt_dir / "preprocessor_config.json").is_file()
    has_tokenizer = (ckpt_dir / "tokenizer_config.json").is_file() or (
        ckpt_dir / "tokenizer.json"
    ).is_file()
    return has_preprocessor and has_tokenizer


def _configure_audio_tower_attention(
    thinker: Any,
    attn_impl: AttnImplementation,
) -> int:
    """Override ``_attn_implementation`` on ``thinker.audio_tower`` and its submodules.

    Keeping ``audio_tower`` on ``"eager"`` while leaving the LLM decoder on ``"sdpa"``
    avoids BF16 SDPA NaN gradients in Qwen3-ASR audio self-attention layers without
    slowing down the language model tower. Refuses to mutate configs aliased with
    ``thinker.config``, ``thinker.config.text_config``, or ``thinker.model.config``.
    Returns the number of distinct config objects updated.
    """
    if attn_impl not in _VALID_ATTN_IMPLEMENTATIONS:
        allowed = ", ".join(sorted(_VALID_ATTN_IMPLEMENTATIONS))
        raise ValueError(
            f"audio_attn_implementation must be one of {{{allowed}}}, got {attn_impl!r}."
        )

    audio_tower = getattr(thinker, "audio_tower", None)
    if audio_tower is None:
        return 0

    thinker_cfg = getattr(thinker, "config", None)
    text_cfg = getattr(thinker_cfg, "text_config", None) if thinker_cfg is not None else None
    llm_model = getattr(thinker, "model", None)
    llm_cfg = getattr(llm_model, "config", None) if llm_model is not None else None
    protected_ids: set[int] = {
        id(cfg_obj) for cfg_obj in (thinker_cfg, text_cfg, llm_cfg) if cfg_obj is not None
    }

    seen_ids: set[int] = set()
    updated = 0

    root_cfg = getattr(audio_tower, "config", None)
    if root_cfg is not None:
        if id(root_cfg) in protected_ids:
            raise RuntimeError(
                "Refusing to override audio_tower attention: thinker.audio_tower.config "
                "aliases a protected thinker/LLM config object."
            )
        root_cfg._attn_implementation = attn_impl
        seen_ids.add(id(root_cfg))
        updated += 1

    modules_fn = getattr(audio_tower, "modules", None)
    if callable(modules_fn):
        for module in modules_fn():
            sub_cfg = getattr(module, "config", None)
            if (
                sub_cfg is not None
                and id(sub_cfg) not in seen_ids
                and id(sub_cfg) not in protected_ids
                and hasattr(sub_cfg, "_attn_implementation")
            ):
                sub_cfg._attn_implementation = attn_impl
                seen_ids.add(id(sub_cfg))
                updated += 1

    return updated


def _clip_grad_norm_safe(
    trainable_params: Sequence[Any],
    max_grad_norm: float,
    *,
    torch_mod: Any,
) -> float:
    """Clip gradient norms with ``error_if_nonfinite=True`` to avoid NaN poisoning."""
    try:
        norm_val = torch_mod.nn.utils.clip_grad_norm_(
            trainable_params,
            max_grad_norm,
            error_if_nonfinite=True,
        )
    except RuntimeError as exc:
        if "non-finite" in str(exc).lower():
            return float("nan")
        raise
    return float(norm_val.item()) if hasattr(norm_val, "item") else float(norm_val)


def _diagnose_non_finite_grads(thinker: Any, torch_mod: Any) -> str:
    """Summarize local non-finite gradients by tower (``audio_tower`` vs ``llm``).

    Never raises on unusual ``.grad`` objects (meta, empty, sparse, or non-tensor)
    so rank-0 diagnostics cannot crash and deadlock other DDP ranks.
    """
    audio_bad = 0
    llm_bad = 0
    uninspectable = 0
    first_bad_name: str | None = None
    seen_param_ids: set[int] = set()

    for name, param in thinker.named_parameters():
        param_id = id(param)
        if param_id in seen_param_ids:
            continue
        seen_param_ids.add(param_id)

        grad = getattr(param, "grad", None)
        if grad is None or getattr(grad, "is_meta", False):
            continue

        try:
            grad_numel = getattr(grad, "numel", None)
            if callable(grad_numel) and int(grad_numel()) == 0:
                continue

            values = grad.coalesce().values() if getattr(grad, "is_sparse", False) else grad
            values_numel = getattr(values, "numel", None)
            if callable(values_numel) and int(values_numel()) == 0:
                continue

            is_finite = bool(torch_mod.isfinite(values).all().item())
        except (TypeError, RuntimeError, AttributeError):
            uninspectable += 1
            continue

        if not is_finite:
            if first_bad_name is None:
                first_bad_name = name
            if name.startswith("audio_tower."):
                audio_bad += 1
            else:
                llm_bad += 1

    if audio_bad == 0 and llm_bad == 0:
        if uninspectable > 0:
            return (
                f"local_non_finite_grads=none(remote_rank_or_loss), uninspectable={uninspectable}"
            )
        return "local_non_finite_grads=none(remote_rank_or_loss)"

    summary = f"audio_tower_bad={audio_bad}, llm_bad={llm_bad}, first_bad={first_bad_name}"
    if uninspectable > 0:
        summary += f", uninspectable={uninspectable}"
    return summary


def _ensure_kazakh_supported_language(model: Any) -> None:
    support_langs = getattr(model.config, "support_languages", None)
    if support_langs is None:
        model.config.support_languages = ["Kazakh"]
    elif "Kazakh" not in support_langs:
        model.config.support_languages = [*list(support_langs), "Kazakh"]


def _iter_cache_configs(model: Any) -> list[Any]:
    configs: list[Any] = []
    seen_ids: set[int] = set()
    thinker = getattr(model, "thinker", None)
    thinker_cfg = getattr(thinker, "config", None) if thinker is not None else None
    text_cfg = getattr(thinker_cfg, "text_config", None) if thinker_cfg is not None else None
    for cfg_obj in (getattr(model, "config", None), thinker_cfg, text_cfg):
        if cfg_obj is not None and hasattr(cfg_obj, "use_cache") and id(cfg_obj) not in seen_ids:
            configs.append(cfg_obj)
            seen_ids.add(id(cfg_obj))
    return configs


def _sanitize_generation_configs(model: Any) -> None:
    """Clear invalid sampling-only fields (e.g. temperature with do_sample=False) before saving."""
    for owner in (model, getattr(model, "thinker", None)):
        if owner is None:
            continue
        gc = getattr(owner, "generation_config", None)
        if gc is not None and not getattr(gc, "do_sample", False):
            for sampling_attr in ("temperature", "top_p", "top_k"):
                if getattr(gc, sampling_attr, None) is not None:
                    setattr(gc, sampling_attr, None)


def _promote_trainable_params_to_fp32(module: Any, *, torch_mod: Any) -> int:
    """Promote trainable parameters to FP32 master weights to prevent BF16 AdamW underflow."""
    fp32 = getattr(torch_mod, "float32", None)
    if fp32 is None or not hasattr(module, "parameters"):
        return 0
    promoted = 0
    for param in module.parameters():
        if not getattr(param, "requires_grad", False):
            continue
        p_dtype = getattr(param, "dtype", None)
        if p_dtype == fp32:
            continue
        if hasattr(param, "data") and hasattr(param.data, "to"):
            if hasattr(param.data, "is_floating_point") and not param.data.is_floating_point():
                continue
            param.data = param.data.to(dtype=fp32)
            promoted += 1
        elif hasattr(param, "to"):
            if hasattr(param, "is_floating_point") and not param.is_floating_point():
                continue
            cast_p = param.to(dtype=fp32)
            if hasattr(param, "dtype"):
                param.dtype = getattr(cast_p, "dtype", fp32)
            promoted += 1
    return promoted


def _save_pretrained_accepts_state_dict(save_fn: Any) -> bool:
    """Return True if ``save_fn`` accepts a ``state_dict`` keyword argument."""
    try:
        params = inspect.signature(save_fn).parameters
    except (TypeError, ValueError):
        return False
    return "state_dict" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _tensor_to_cpu_dtype(tensor: Any, save_dtype: Any) -> Any:
    """Detach and convert a tensor onto CPU in ``save_dtype`` (if floating point)."""
    det = tensor.detach() if hasattr(tensor, "detach") else tensor
    is_fp = (not hasattr(det, "is_floating_point")) or bool(det.is_floating_point())
    if is_fp and save_dtype is not None and hasattr(det, "to"):
        try:
            converted = det.to(device="cpu", dtype=save_dtype)
        except TypeError:
            cpu_t = det.cpu() if hasattr(det, "cpu") else det
            converted = cpu_t.to(dtype=save_dtype)
    elif hasattr(det, "cpu"):
        converted = det.cpu()
    else:
        converted = det
    return converted.contiguous() if hasattr(converted, "contiguous") else converted


def _build_compact_cpu_state_dict(target: Any, save_dtype: Any) -> dict[str, Any]:
    """Build a CPU ``save_dtype`` state_dict without mutating live GPU/DDP parameters.

    Uses ``data_ptr()`` + shape/stride/dtype memoization so tied weights (such as
    ``embed_tokens`` and ``lm_head``) preserve exact shared tensor identity.
    """
    raw_state = target.state_dict()
    compact: dict[str, Any] = {}
    memo: dict[tuple[Any, ...], Any] = {}

    for key, val in raw_state.items():
        data_ptr_fn = getattr(val, "data_ptr", None)
        if callable(data_ptr_fn):
            stride_fn = getattr(val, "stride", None)
            stride_key = tuple(stride_fn()) if callable(stride_fn) else ()
            shape_attr = getattr(val, "shape", ())
            shape_key = tuple(shape_attr) if isinstance(shape_attr, (tuple, list)) else ()
            memo_key: tuple[Any, ...] = (
                "ptr",
                int(data_ptr_fn()),
                shape_key,
                stride_key,
                getattr(val, "dtype", None),
            )
        else:
            memo_key = ("id", id(val))

        cached = memo.get(memo_key)
        if cached is not None:
            compact[key] = cached
            continue
        converted = _tensor_to_cpu_dtype(val, save_dtype)
        memo[memo_key] = converted
        compact[key] = converted

    return compact


def _save_qwen3_asr_checkpoint(
    model: Any,
    processor: Any,
    ckpt_dir: Path,
    *,
    use_lora: bool,
    save_dtype: Any | None = None,
) -> None:
    """Save outer ``Qwen3ASRForConditionalGeneration`` preserving ``thinker.*`` keys.

    Temporarily restores ``use_cache=True`` on model/thinker/text configs so exported
    checkpoints default to fast KV-cached inference. When ``save_dtype`` is provided
    (e.g. ``torch.bfloat16``), prefers passing a CPU ``state_dict`` directly to
    ``save_pretrained(..., state_dict=...)`` (zero live GPU/DDP parameter mutation and
    zero GPU VRAM spike), falling back to a ``try/finally`` ``param.data`` swap only
    when ``save_pretrained`` does not accept ``state_dict``.
    When ``use_lora=True``, persists ``model.config``, ``lora_adapter/``, ``processor``,
    and trainable ``audio_tower`` weights in ``audio_tower.safetensors``.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _ensure_kazakh_supported_language(model)
    _sanitize_generation_configs(model)

    cache_configs = _iter_cache_configs(model)
    prev_cache_values = [(cfg_obj, cfg_obj.use_cache) for cfg_obj in cache_configs]
    saved_param_backups: list[tuple[Any, Any]] = []
    try:
        for cfg_obj in cache_configs:
            cfg_obj.use_cache = True

        lora_save_mode = bool(use_lora and hasattr(model.thinker.model, "save_pretrained"))
        save_target = model.thinker.model if lora_save_mode else model
        can_pass_state_dict = (
            save_dtype is not None
            and hasattr(save_target, "state_dict")
            and _save_pretrained_accepts_state_dict(save_target.save_pretrained)
        )

        compact_sd: dict[str, Any] | None = None
        if can_pass_state_dict:
            compact_sd = _build_compact_cpu_state_dict(save_target, save_dtype)
        elif save_dtype is not None and hasattr(save_target, "parameters"):
            for param in save_target.parameters():
                if not hasattr(param, "data") or not hasattr(param.data, "to"):
                    continue
                if hasattr(param.data, "is_floating_point") and not param.data.is_floating_point():
                    continue
                if getattr(param.data, "dtype", None) != save_dtype:
                    orig_data = param.data
                    saved_param_backups.append((param, orig_data))
                    param.data = orig_data.to(dtype=save_dtype)

        if lora_save_mode:
            model.config.save_pretrained(str(ckpt_dir))
            adapter_dir = ckpt_dir / "lora_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            if compact_sd is not None:
                model.thinker.model.save_pretrained(
                    str(adapter_dir),
                    safe_serialization=True,
                    state_dict=compact_sd,
                )
            else:
                model.thinker.model.save_pretrained(str(adapter_dir), safe_serialization=True)

            audio_tower = getattr(model.thinker, "audio_tower", None)
            if audio_tower is not None and any(p.requires_grad for p in audio_tower.parameters()):
                safetensors_torch = _lazy_import("safetensors.torch")
                audio_state = _build_compact_cpu_state_dict(audio_tower, save_dtype)
                safetensors_torch.save_file(audio_state, str(ckpt_dir / "audio_tower.safetensors"))
        else:
            if compact_sd is not None:
                model.save_pretrained(
                    str(ckpt_dir),
                    safe_serialization=True,
                    state_dict=compact_sd,
                )
            else:
                model.save_pretrained(str(ckpt_dir), safe_serialization=True)
        processor.save_pretrained(str(ckpt_dir))
    finally:
        for param, orig_data in saved_param_backups:
            param.data = orig_data
        for cfg_obj, prev_val in prev_cache_values:
            cfg_obj.use_cache = prev_val


def _append_metrics_jsonl(metrics_path: Path, record: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False))
        fh.write("\n")


def _evaluate_validation_loss(
    *,
    ddp_thinker: Any,
    val_loader: Any,
    device: Any,
    model_dtype: Any,
    world_size: int,
    torch_mod: Any,
    dist_mod: Any,
    f_module: Any,
) -> float | None:
    ddp_thinker.eval()
    total_weighted_loss = torch_mod.zeros(1, device=device, dtype=torch_mod.float64)
    total_weight = torch_mod.zeros(1, device=device, dtype=torch_mod.float64)

    amp_ctx = (
        torch_mod.amp.autocast("cuda", dtype=torch_mod.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    with torch_mod.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            input_features = batch["input_features"].to(
                device=device, dtype=model_dtype, non_blocking=True
            )
            feature_attention_mask = batch["feature_attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            token_weights = batch["token_weights"].to(device, non_blocking=True)

            with amp_ctx:
                outputs = ddp_thinker(
                    input_ids=input_ids,
                    input_features=input_features,
                    attention_mask=attention_mask,
                    feature_attention_mask=feature_attention_mask,
                    labels=None,
                    use_cache=False,
                )
                loss, denom = _compute_weighted_ce_loss(
                    outputs.logits, labels, token_weights, f_module=f_module
                )
            total_weighted_loss += loss.detach().double() * denom.detach().double()
            total_weight += denom.detach().double()

    if world_size > 1:
        dist_mod.all_reduce(total_weighted_loss, op=dist_mod.ReduceOp.SUM)
        dist_mod.all_reduce(total_weight, op=dist_mod.ReduceOp.SUM)

    ddp_thinker.train()
    weight_val = float(total_weight.item())
    if not math.isfinite(weight_val) or weight_val <= 0.0:
        return None
    loss_sum_val = float(total_weighted_loss.item())
    if not math.isfinite(loss_sum_val):
        return None
    val_loss = float(loss_sum_val / weight_val)
    if not math.isfinite(val_loss):
        return None
    return val_loss


def run_qwen3_asr_training(cfg: Qwen3ASRRunConfig) -> TrainingRunResult:
    """Run full single-GPU or multi-GPU DDP Qwen3-ASR fine-tuning.

    Enforces Clean-Room base-model, data-mix, and manifest-entry license gates BEFORE
    touching GPUs, initializing DDP, or downloading model weights; wraps ``model.thinker``
    in DDP; computes FP32 subword-normalized CS-weighted CE loss; and saves outer
    checkpoints via ``model.save_pretrained(..., safe_serialization=True)``.
    """
    mix_report = _validate_training_gates_with_report(cfg)

    resolved_resume: Path | None = (
        _validate_resume_checkpoint_dir(cfg.resume_from) if cfg.resume_from is not None else None
    )

    if not cfg.train_manifest.is_file():
        raise FileNotFoundError(f"Training manifest not found: {cfg.train_manifest}")
    if cfg.val_manifest is not None and not cfg.val_manifest.is_file():
        raise FileNotFoundError(f"Validation manifest not found: {cfg.val_manifest}")

    train_entries = [
        entry
        for entry in read_manifest_jsonl(cfg.train_manifest, allowed_root=cfg.resolved_audio_root)
        if cfg.min_audio_duration_s <= entry.duration_s <= cfg.max_audio_duration_s
    ]
    if not train_entries:
        raise ValueError(
            f"No training entries in {cfg.train_manifest} within duration range "
            f"[{cfg.min_audio_duration_s}, {cfg.max_audio_duration_s}]s."
        )

    val_entries: list[AudioManifestEntry] = []
    if cfg.val_manifest is not None:
        val_entries = [
            entry
            for entry in read_manifest_jsonl(
                cfg.val_manifest, allowed_root=cfg.resolved_val_audio_root
            )
            if cfg.min_audio_duration_s <= entry.duration_s <= cfg.max_audio_duration_s
        ]

    allowed_declared = mix_report.checked_datasets if mix_report is not None else ()
    mix_warnings = mix_report.warnings if mix_report is not None else ()
    allow_rd_only_aralas = any(w.code == "ARALAS_RD_ONLY_ACTIVE" for w in mix_warnings)
    allow_non_commercial_rd = any(w.code == "RED_DATASET_RD_ONLY" for w in mix_warnings)
    allow_share_alike = any(w.code == "SHARE_ALIKE_ALLOWED_OPEN_SA" for w in mix_warnings)
    approved_yellow = tuple(w.subject for w in mix_warnings if w.code == "YELLOW_LEGAL_APPROVED")

    validate_manifest_license_gates(
        train_entries,
        policy_mode=cfg.policy_mode,
        allow_rd_only_aralas=allow_rd_only_aralas,
        allow_share_alike=allow_share_alike,
        allow_non_commercial_rd=allow_non_commercial_rd,
        approved_yellow_datasets=approved_yellow,
        allowed_declared_datasets=allowed_declared,
        split_role="train",
    )
    if val_entries:
        validate_manifest_license_gates(
            val_entries,
            policy_mode=cfg.policy_mode,
            allow_rd_only_aralas=allow_rd_only_aralas,
            allow_share_alike=allow_share_alike,
            allow_non_commercial_rd=allow_non_commercial_rd,
            approved_yellow_datasets=approved_yellow,
            allowed_declared_datasets=allowed_declared,
            split_role="eval",
        )

    # Prevent Rust HuggingFace tokenizer thread-pool fork deadlocks in DataLoader workers.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    torch_mod = _lazy_import("torch")
    dist_mod = _lazy_import("torch.distributed")
    f_module = _lazy_import("torch.nn.functional")
    data_mod = _lazy_import("torch.utils.data")
    np_mod = _lazy_import("numpy")
    transformers_mod = _lazy_import("transformers")
    _lazy_import("qwen_asr")

    random.seed(cfg.seed + rank)
    np_mod.random.seed(cfg.seed + rank)
    torch_mod.manual_seed(cfg.seed + rank)

    use_cuda = bool(torch_mod.cuda.is_available())
    if use_cuda:
        torch_mod.cuda.set_device(local_rank)
        torch_mod.cuda.manual_seed_all(cfg.seed + rank)
        device = torch_mod.device(f"cuda:{local_rank}")
    else:
        device = torch_mod.device("cpu")

    initialized_pg = False
    if world_size > 1 and not dist_mod.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist_mod.init_process_group(backend=backend)
        initialized_pg = True

    try:
        if resolved_resume is not None:
            load_source = str(resolved_resume)
            model_load_kwargs: dict[str, Any] = {
                "attn_implementation": cfg.attn_implementation,
                "local_files_only": True,
            }
            if is_main:
                LOGGER.info(
                    "Resuming Qwen3-ASR weights from %s "
                    "(base_model=%s, llm_attn=%s, audio_attn=%s).",
                    load_source,
                    cfg.base_model,
                    cfg.attn_implementation,
                    cfg.audio_attn_implementation,
                )
            if _has_processor_files(resolved_resume):
                processor = transformers_mod.AutoProcessor.from_pretrained(
                    load_source,
                    local_files_only=True,
                )
            else:
                if is_main:
                    LOGGER.warning(
                        "Resume checkpoint '%s' is missing processor/tokenizer files; "
                        "falling back to AutoProcessor from base_model=%r.",
                        load_source,
                        cfg.base_model,
                    )
                processor = transformers_mod.AutoProcessor.from_pretrained(cfg.base_model)
        else:
            load_source = cfg.base_model
            model_load_kwargs = {
                "attn_implementation": cfg.attn_implementation,
            }
            if is_main:
                LOGGER.info(
                    "Loading Qwen3-ASR weights from %s (llm_attn=%s, audio_attn=%s).",
                    load_source,
                    cfg.attn_implementation,
                    cfg.audio_attn_implementation,
                )
            processor = transformers_mod.AutoProcessor.from_pretrained(cfg.base_model)

        if getattr(processor.tokenizer, "pad_token_id", None) is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.padding_side = "right"

        model_dtype = torch_mod.bfloat16 if use_cuda else torch_mod.float32
        try:
            model = transformers_mod.AutoModel.from_pretrained(
                load_source,
                dtype=model_dtype,
                **model_load_kwargs,
            )
        except TypeError:
            model = transformers_mod.AutoModel.from_pretrained(
                load_source,
                torch_dtype=model_dtype,
                **model_load_kwargs,
            )
        _ensure_kazakh_supported_language(model)

        thinker = model.thinker
        updated_audio_attn = _configure_audio_tower_attention(
            thinker, cfg.audio_attn_implementation
        )
        if is_main:
            if updated_audio_attn == 0 and cfg.audio_attn_implementation != cfg.attn_implementation:
                LOGGER.warning(
                    "Requested audio_attn_implementation=%r (differs from attn_implementation=%r), "
                    "but 0 audio_tower config objects were updated; audio_tower may still use %r.",
                    cfg.audio_attn_implementation,
                    cfg.attn_implementation,
                    cfg.attn_implementation,
                )
            else:
                LOGGER.info(
                    "Configured audio_tower attention=%s (%d config object(s) updated; "
                    "LLM decoder keeps %s).",
                    cfg.audio_attn_implementation,
                    updated_audio_attn,
                    cfg.attn_implementation,
                )
        for cfg_obj in _iter_cache_configs(model):
            cfg_obj.use_cache = False

        if cfg.freeze_audio_tower:
            for param in thinker.audio_tower.parameters():
                param.requires_grad = False

        if cfg.use_lora:
            peft_mod = _lazy_import("peft")
            lora_cfg = peft_mod.LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            )
            thinker.model = peft_mod.get_peft_model(thinker.model, lora_cfg)

        if cfg.gradient_checkpointing:
            if cfg.use_lora and hasattr(thinker, "enable_input_require_grads"):
                thinker.enable_input_require_grads()
            if hasattr(thinker, "gradient_checkpointing_enable"):
                thinker.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        # Keep trainable parameters in FP32 master weights (matching salm_trainer &
        # stream_trainer) to prevent BF16 AdamW update underflow while forward/backward
        # runs under CUDA BF16 autocast.
        promoted_fp32_count = _promote_trainable_params_to_fp32(thinker, torch_mod=torch_mod)
        if is_main and promoted_fp32_count > 0:
            LOGGER.info(
                "Promoted %d trainable parameter tensor(s) to FP32 master weights.",
                promoted_fp32_count,
            )

        model.to(device)
        ckpt_save_dtype = getattr(torch_mod, "bfloat16", None) if use_cuda else None

        if world_size > 1:
            ddp_thinker: Any = torch_mod.nn.parallel.DistributedDataParallel(
                thinker,
                device_ids=[local_rank] if use_cuda else None,
                output_device=local_rank if use_cuda else None,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )
        else:
            ddp_thinker = thinker

        train_sampler = DurationBucketBatchSampler(
            durations=[e.duration_s for e in train_entries],
            max_batch_duration_s=cfg.max_batch_duration_s,
            max_batch_size=cfg.max_batch_size,
            seed=cfg.seed,
            rank=rank,
            world_size=world_size,
            drop_last=world_size > 1,
            shuffle=True,
        )
        if len(train_sampler) == 0:
            raise ValueError(
                f"Train sampler yielded 0 batches per rank (samples={len(train_entries)}, "
                f"world_size={world_size})."
            )

        train_collator = _Qwen3ASRCollator(
            processor=processor,
            cfg=cfg,
            audio_root=cfg.resolved_audio_root,
            is_train=True,
            split_role="train",
            seed=cfg.seed + rank,
        )
        loader_mp_ctx = "spawn" if cfg.num_workers > 0 else None
        train_loader = data_mod.DataLoader(
            _ManifestEntryDataset(train_entries),
            batch_sampler=train_sampler,
            num_workers=cfg.num_workers,
            collate_fn=train_collator,
            pin_memory=use_cuda,
            persistent_workers=cfg.num_workers > 0,
            multiprocessing_context=loader_mp_ctx,
        )

        val_loader: Any = None
        if val_entries and cfg.resolved_val_audio_root is not None:
            val_sampler = DurationBucketBatchSampler(
                durations=[e.duration_s for e in val_entries],
                max_batch_duration_s=cfg.max_batch_duration_s,
                max_batch_size=cfg.max_batch_size,
                seed=cfg.seed,
                rank=rank,
                world_size=world_size,
                drop_last=world_size > 1,
                shuffle=False,
            )
            if len(val_sampler) > 0:
                val_collator = _Qwen3ASRCollator(
                    processor=processor,
                    cfg=cfg,
                    audio_root=cfg.resolved_val_audio_root,
                    is_train=False,
                    split_role="eval",
                    seed=cfg.seed,
                )
                val_loader = data_mod.DataLoader(
                    _ManifestEntryDataset(val_entries),
                    batch_sampler=val_sampler,
                    num_workers=cfg.num_workers,
                    collate_fn=val_collator,
                    pin_memory=use_cuda,
                    multiprocessing_context=loader_mp_ctx,
                )

        param_groups = _build_optimizer_param_groups(thinker, cfg)
        trainable_params = [p for group in param_groups for p in group["params"]]
        optimizer = torch_mod.optim.AdamW(
            param_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_cuda,
        )

        steps_per_epoch = math.ceil(len(train_sampler) / cfg.grad_accum_steps)
        total_opt_steps = steps_per_epoch * cfg.max_epochs
        if cfg.max_steps is not None:
            total_opt_steps = min(total_opt_steps, cfg.max_steps)

        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = cfg.output_dir / "train_metrics.jsonl"
        best_ckpt_dir: Path | None = None
        best_val_loss: float | None = None
        final_train_loss: float | None = None
        global_step = 0
        skipped_steps = 0
        epochs_completed = 0

        amp_ctx_factory = (
            (lambda: torch_mod.amp.autocast("cuda", dtype=torch_mod.bfloat16))
            if use_cuda
            else contextlib.nullcontext
        )

        ddp_thinker.train()
        optimizer.zero_grad(set_to_none=True)

        stop_training = False
        for epoch in range(cfg.max_epochs):
            if stop_training:
                break
            train_sampler.set_epoch(epoch)
            num_microbatches = len(train_sampler)
            accum_loss_sum = 0.0
            accum_count = 0
            step_start_t = time.monotonic()

            for micro_idx, batch in enumerate(train_loader):
                remaining_in_epoch = num_microbatches - (
                    (micro_idx // cfg.grad_accum_steps) * cfg.grad_accum_steps
                )
                window_size = min(cfg.grad_accum_steps, remaining_in_epoch)
                is_sync_step = (micro_idx + 1) % cfg.grad_accum_steps == 0 or (
                    micro_idx + 1
                ) == num_microbatches

                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                input_features = batch["input_features"].to(
                    device=device, dtype=model_dtype, non_blocking=True
                )
                feature_attention_mask = batch["feature_attention_mask"].to(
                    device, non_blocking=True
                )
                labels = batch["labels"].to(device, non_blocking=True)
                token_weights = batch["token_weights"].to(device, non_blocking=True)

                sync_ctx = (
                    ddp_thinker.no_sync()
                    if (world_size > 1 and not is_sync_step)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with amp_ctx_factory():
                        outputs = ddp_thinker(
                            input_ids=input_ids,
                            input_features=input_features,
                            attention_mask=attention_mask,
                            feature_attention_mask=feature_attention_mask,
                            labels=None,
                            use_cache=False,
                        )
                        loss, _ = _compute_weighted_ce_loss(
                            outputs.logits, labels, token_weights, f_module=f_module
                        )
                    scaled_loss = loss / float(window_size)
                    scaled_loss.backward()

                accum_loss_sum += float(loss.detach().item())
                accum_count += 1

                if not is_sync_step:
                    continue

                mean_micro_loss = accum_loss_sum / float(max(1, accum_count))
                accum_loss_sum = 0.0
                accum_count = 0

                grad_norm = _clip_grad_norm_safe(
                    trainable_params,
                    cfg.max_grad_norm,
                    torch_mod=torch_mod,
                )
                local_non_finite = (
                    0 if (math.isfinite(grad_norm) and math.isfinite(mean_micro_loss)) else 1
                )
                if world_size > 1:
                    nf_tensor = torch_mod.tensor(
                        [local_non_finite], device=device, dtype=torch_mod.int64
                    )
                    dist_mod.all_reduce(nf_tensor, op=dist_mod.ReduceOp.SUM)
                    any_non_finite = int(nf_tensor.item()) > 0
                else:
                    any_non_finite = local_non_finite > 0

                if any_non_finite:
                    skipped_steps += 1
                    if is_main:
                        grad_diag = _diagnose_non_finite_grads(thinker, torch_mod)
                        LOGGER.warning(
                            "Skipping optimizer step at global_step=%d (skipped_steps=%d) due to "
                            "non-finite loss/grad_norm (local_loss=%r, local_grad_norm=%r, %s).",
                            global_step,
                            skipped_steps,
                            mean_micro_loss,
                            grad_norm,
                            grad_diag,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    step_start_t = time.monotonic()
                    continue

                lr_step = global_step + 1 if cfg.warmup_steps > 0 else global_step
                step_lr = compute_cosine_lr(
                    step=lr_step,
                    total_steps=total_opt_steps,
                    warmup_steps=cfg.warmup_steps,
                    base_lr=cfg.learning_rate,
                    min_lr_ratio=cfg.min_lr_ratio,
                )
                for group in optimizer.param_groups:
                    group["lr"] = step_lr * float(group["lr_scale"])

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if world_size > 1:
                    loss_tensor = torch_mod.tensor(
                        [mean_micro_loss], device=device, dtype=torch_mod.float64
                    )
                    dist_mod.all_reduce(loss_tensor, op=dist_mod.ReduceOp.SUM)
                    mean_micro_loss = float(loss_tensor.item() / float(world_size))

                loss_is_finite = math.isfinite(mean_micro_loss)
                if loss_is_finite:
                    final_train_loss = mean_micro_loss
                elif is_main:
                    LOGGER.warning(
                        "Non-finite mean_micro_loss=%r after all_reduce at step=%d; "
                        "skipping metric write and final_train_loss update.",
                        mean_micro_loss,
                        global_step,
                    )
                step_elapsed = time.monotonic() - step_start_t
                step_start_t = time.monotonic()

                if (
                    is_main
                    and loss_is_finite
                    and (
                        global_step == 1
                        or global_step % cfg.log_every_steps == 0
                        or global_step == total_opt_steps
                    )
                ):
                    _append_metrics_jsonl(
                        metrics_path,
                        {
                            "event": "train_step",
                            "step": global_step,
                            "epoch": epoch + 1,
                            "train_loss": round(mean_micro_loss, 6),
                            "lr": step_lr,
                            "grad_norm": round(grad_norm, 6),
                            "step_time_s": round(step_elapsed, 4),
                        },
                    )
                    LOGGER.info(
                        "step=%d/%d epoch=%d train_loss=%.4f lr=%.2e grad_norm=%.2f",
                        global_step,
                        total_opt_steps,
                        epoch + 1,
                        mean_micro_loss,
                        step_lr,
                        grad_norm,
                    )

                if val_loader is not None and global_step % cfg.eval_every_steps == 0:
                    val_loss = _evaluate_validation_loss(
                        ddp_thinker=ddp_thinker,
                        val_loader=val_loader,
                        device=device,
                        model_dtype=model_dtype,
                        world_size=world_size,
                        torch_mod=torch_mod,
                        dist_mod=dist_mod,
                        f_module=f_module,
                    )
                    if is_main and val_loss is not None:
                        if not math.isfinite(val_loss):
                            LOGGER.warning(
                                "Skipping non-finite val_loss=%r at step=%d.",
                                val_loss,
                                global_step,
                            )
                        else:
                            is_best = best_val_loss is None or val_loss < best_val_loss
                            _append_metrics_jsonl(
                                metrics_path,
                                {
                                    "event": "eval",
                                    "step": global_step,
                                    "epoch": epoch + 1,
                                    "val_loss": round(val_loss, 6),
                                    "is_best": is_best,
                                },
                            )
                            if is_best:
                                best_val_loss = val_loss
                                best_ckpt_dir = cfg.output_dir / "best"
                                _save_qwen3_asr_checkpoint(
                                    model,
                                    processor,
                                    best_ckpt_dir,
                                    use_lora=cfg.use_lora,
                                    save_dtype=ckpt_save_dtype,
                                )
                    if world_size > 1:
                        dist_mod.barrier()

                if global_step % cfg.save_every_steps == 0:
                    if is_main:
                        _save_qwen3_asr_checkpoint(
                            model,
                            processor,
                            cfg.output_dir / f"checkpoint-{global_step}",
                            use_lora=cfg.use_lora,
                            save_dtype=ckpt_save_dtype,
                        )
                    if world_size > 1:
                        dist_mod.barrier()

                if cfg.max_steps is not None and global_step >= cfg.max_steps:
                    stop_training = True
                    if micro_idx + 1 == num_microbatches:
                        epochs_completed = epoch + 1
                    break

            if not stop_training:
                epochs_completed = epoch + 1

        final_ckpt_dir = cfg.output_dir / "final"
        if is_main:
            _save_qwen3_asr_checkpoint(
                model,
                processor,
                final_ckpt_dir,
                use_lora=cfg.use_lora,
                save_dtype=ckpt_save_dtype,
            )
            _append_metrics_jsonl(
                metrics_path,
                {
                    "event": "run_complete",
                    "base_model": cfg.base_model,
                    "augment_preset": cfg.augment_preset,
                    "resumed_from": (str(resolved_resume) if resolved_resume is not None else None),
                    "global_steps": global_step,
                    "skipped_steps": skipped_steps,
                    "epochs_completed": epochs_completed,
                    "final_train_loss": (
                        round(final_train_loss, 6) if final_train_loss is not None else None
                    ),
                    "best_val_loss": (
                        round(best_val_loss, 6) if best_val_loss is not None else None
                    ),
                },
            )
        if world_size > 1:
            dist_mod.barrier()

        return TrainingRunResult(
            output_dir=cfg.output_dir,
            final_checkpoint_dir=final_ckpt_dir,
            best_checkpoint_dir=best_ckpt_dir,
            global_steps=global_step,
            epochs_completed=epochs_completed,
            train_samples=len(train_entries),
            val_samples=len(val_entries),
            final_train_loss=final_train_loss,
            best_val_loss=best_val_loss,
            world_size=world_size,
            metrics_path=metrics_path,
            skipped_steps=skipped_steps,
        )
    finally:
        if initialized_pg and dist_mod.is_initialized():
            dist_mod.destroy_process_group()


__all__ = [
    "AttnImplementation",
    "AugmentPreset",
    "DurationBucketBatchSampler",
    "Qwen3ASRFeatureLength",
    "Qwen3ASRRunConfig",
    "SplitRole",
    "TrainingGateError",
    "TrainingRunResult",
    "build_subword_token_weights",
    "compute_cosine_lr",
    "compute_qwen3_audio_token_length",
    "detect_cs_word_flags",
    "format_qwen3_asr_target",
    "resolve_qwen_language_name",
    "run_qwen3_asr_training",
    "validate_manifest_license_gates",
    "validate_training_gates",
]
