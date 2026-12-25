"""Typed training recipe configuration and architectural safety validators for Quraq."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import yaml

ArchitectureKind = Literal["speech_llm", "tdt", "rnnt", "ctc", "aed"]
EncoderKind = Literal[
    "fastconformer",
    "whisper",
    "aut",
    "causal_conformer",
    "zipformer",
    "zapformer",
]
ConvNormType = Literal["batch_norm", "layer_norm", "group_norm"]
TokenizerKind = Literal["sentencepiece_unigram", "sentencepiece_bpe", "hf_bpe"]
OrthographyCanon = Literal["canon_a_cyrillic", "canon_b_mixed_script", "canon_c_dual_mode"]
DataLoaderFormat = Literal["lhotse_shar", "webdataset", "parquet"]
GpuModel = Literal["H200_SXM", "H200_NVL"]
PrecisionKind = Literal["bf16", "fp8", "fp16"]
PrimaryLossKind = Literal["cross_entropy", "tdt", "rnnt", "ctc"]
ChunkedCEBackend = Literal["none", "liger_kernel", "cut_cross_entropy"]

KAZAKH_SPECIFIC_CYRILLIC: tuple[str, ...] = (
    "ә",
    "ғ",
    "қ",
    "ң",
    "ө",
    "ұ",
    "ү",
    "һ",
    "і",
)

SANCTIONED_REPO_PATTERNS: tuple[str, ...] = (
    "ai-sage/gigaam",
    "gigaam",
    "ai-sage/",
    "sberdevices/",
    "salutedevices/",
    "salute-developers/",
    "sberbank-ai/",
)

# Canonical model IDs aligned with quraq.data.license_gate.MODEL_LICENSE_REGISTRY
# (for Voxtral, release tag -2602 corresponds to mistralai/Voxtral-Mini-4B-Realtime).
RECOMMENDED_NON_SANCTIONED_MODELS: tuple[str, ...] = (
    "nvidia/parakeet-tdt-0.6b-v3",
    "openai/whisper-large-v3-turbo",
    "Qwen/Qwen3-ASR-1.7B",
    "mistralai/Voxtral-Mini-4B-Realtime",
)

SAFE_RECIPE_NAME_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

MIN_OUTPUT_TOKEN_RATE_HZ: float = 10.0
LARGE_VOCAB_CHUNKED_CE_THRESHOLD: int = 200_000
WHISPER_MAX_AUDIO_DURATION_S: float = 30.0

_VALID_ARCHITECTURES: frozenset[str] = frozenset({"speech_llm", "tdt", "rnnt", "ctc", "aed"})
_VALID_ENCODERS: frozenset[str] = frozenset(
    {"fastconformer", "whisper", "aut", "causal_conformer", "zipformer", "zapformer"}
)
_VALID_CONV_NORMS: frozenset[str] = frozenset({"batch_norm", "layer_norm", "group_norm"})
_VALID_TOKENIZERS: frozenset[str] = frozenset(
    {"sentencepiece_unigram", "sentencepiece_bpe", "hf_bpe"}
)
_VALID_ORTHOGRAPHY: frozenset[str] = frozenset(
    {"canon_a_cyrillic", "canon_b_mixed_script", "canon_c_dual_mode"}
)
_VALID_DATALOADER_FORMATS: frozenset[str] = frozenset({"lhotse_shar", "webdataset", "parquet"})
_VALID_GPU_MODELS: frozenset[str] = frozenset({"H200_SXM", "H200_NVL"})
_VALID_PRECISIONS: frozenset[str] = frozenset({"bf16", "fp8", "fp16"})
_VALID_PRIMARY_LOSSES: frozenset[str] = frozenset({"cross_entropy", "tdt", "rnnt", "ctc"})
_VALID_CHUNKED_CE_BACKENDS: frozenset[str] = frozenset(
    {"none", "liger_kernel", "cut_cross_entropy"}
)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


@dataclass(slots=True)
class AudioEncoderConfig:
    """Acoustic encoder configuration."""

    pretrained_repo: str
    encoder_type: EncoderKind
    license: str
    num_params_b: float
    frame_rate_hz: float
    projector_downsample_factor: int = 1
    conv_norm_type: ConvNormType = "layer_norm"
    streaming_mode: bool = False
    lookahead_ms: int = 0
    freeze_during_warmup: bool = False
    enable_frame_lid_head: bool = False
    enable_aux_ctc_head: bool = False

    @property
    def output_token_rate_hz(self) -> float:
        """Effective acoustic token rate after temporal downsampling projector."""
        if not _is_strict_int(self.projector_downsample_factor) or (
            self.projector_downsample_factor <= 0
        ):
            return 0.0
        if not _is_finite_number(self.frame_rate_hz):
            return float("nan")
        return float(self.frame_rate_hz) / float(self.projector_downsample_factor)


@dataclass(slots=True)
class LlmBackboneConfig:
    """LLM decoder backbone configuration for Speech-LLM architectures."""

    pretrained_repo: str
    license: str
    num_params_b: float
    vocab_size: int
    hidden_size: int = 2560
    has_vision_encoder: bool = False
    strip_vision_encoder: bool = True
    use_lora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 128
    prompt_hotwords_enabled: bool = True


@dataclass(slots=True)
class TokenizerConfig:
    """Multilingual KK/RU/EN tokenizer and orthography specification."""

    tokenizer_type: TokenizerKind
    vocab_size: int
    kazakh_cyrillic_chars: tuple[str, ...] = KAZAKH_SPECIFIC_CYRILLIC
    include_latin_alphabet: bool = True
    bpe_dropout: float = 0.0
    byte_fallback: bool = True
    orthography_canon: OrthographyCanon = "canon_b_mixed_script"


@dataclass(slots=True)
class DataLoaderConfig:
    """Zero-starvation audio dataloader configuration (Lhotse Shar + bucketing)."""

    format: DataLoaderFormat = "lhotse_shar"
    data_mix_config: str = "configs/data_mix_tier1_clean.yaml"
    use_duration_bucketing: bool = True
    batch_duration_s: float = 720.0
    quadratic_duration_s: float = 25.0
    num_buckets: int = 40
    max_audio_duration_s: float = 28.0
    min_audio_duration_s: float = 0.5
    sample_rate_hz: int = 16_000
    num_workers_per_gpu: int = 8
    gpu_mel_extraction: bool = True
    cache_pcm16_in_ram: bool = False


@dataclass(slots=True)
class ClusterConfig:
    """Single-server GPU and distributed training configuration."""

    gpus_per_node: int = 8
    gpu_model: GpuModel = "H200_SXM"
    precision: PrecisionKind = "bf16"
    grad_accum_steps: int = 1


@dataclass(slots=True)
class LossConfig:
    """Code-switching loss, chunked-CE, and multi-task auxiliary head settings."""

    primary_loss: PrimaryLossKind = "cross_entropy"
    use_chunked_cross_entropy: bool = False
    chunked_ce_backend: ChunkedCEBackend = "none"
    per_token_cs_weighting: bool = False
    subword_normalized_cs_weights: bool = True
    switch_boundary_lambda: float = 2.0
    intra_word_hybrid_lambda: float = 3.0
    utterance_cmi_weighting: bool = False
    max_utterance_cmi_weight: float = 3.0
    aux_ctc_weight: float = 0.0
    aux_frame_lid_weight: float = 0.0
    frame_lid_boundary_jitter_frames: int = 1


@dataclass(slots=True)
class TrainingRecipeConfig:
    """Complete training recipe configuration for Quraq models."""

    name: str
    architecture: ArchitectureKind
    encoder: AudioEncoderConfig
    tokenizer: TokenizerConfig
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    llm: LlmBackboneConfig | None = None
    description: str = ""
    require_non_sanctioned: bool = True
    audio_only_stt: bool = True
    base_model_repo: str | None = None
    learning_rate: float = 1e-4
    warmup_steps: int = 500
    max_epochs: int = 5
    seed: int = 42

    @property
    def total_params_b(self) -> float:
        """Total parameter count in billions (encoder + optional LLM backbone)."""
        llm_params = self.llm.num_params_b if self.llm is not None else 0.0
        return self.encoder.num_params_b + llm_params


def _is_sanctioned_repo(repo: str | None) -> bool:
    if repo is None:
        return False
    normalized = re.sub(r"\s+", "", repo.replace("\\", "/")).lower()
    return any(pattern in normalized for pattern in SANCTIONED_REPO_PATTERNS)


def _check_positive_finite(
    errors: list[str],
    value: object,
    field_name: str,
    tag: str = "bounds-guard",
) -> bool:
    if not _is_finite_number(value) or float(cast(int | float, value)) <= 0.0:
        errors.append(f"[{tag}] {field_name} must be finite and > 0, got {value!r}.")
        return False
    return True


def _check_non_negative_finite(
    errors: list[str],
    value: object,
    field_name: str,
    tag: str = "bounds-guard",
) -> bool:
    if not _is_finite_number(value) or float(cast(int | float, value)) < 0.0:
        errors.append(f"[{tag}] {field_name} must be finite and >= 0, got {value!r}.")
        return False
    return True


def _check_int_min(
    errors: list[str],
    value: object,
    field_name: str,
    min_value: int,
    tag: str = "bounds-guard",
) -> bool:
    if not _is_strict_int(value) or cast(int, value) < min_value:
        errors.append(f"[{tag}] {field_name} must be an integer >= {min_value}, got {value!r}.")
        return False
    return True


def validate_training_config(cfg: TrainingRecipeConfig) -> list[str]:
    """Validate a training recipe against Quraq architectural and systems invariants.

    Returns a list of human-readable error strings (empty when valid).
    """
    errors: list[str] = []

    # 0. Safe recipe name (prevents path traversal, shell injection, Markdown breaking).
    if (
        not isinstance(cfg.name, str)
        or not SAFE_RECIPE_NAME_RE.fullmatch(cfg.name)
        or ".." in cfg.name
    ):
        errors.append(
            f"[name-guard] name={cfg.name!r} must match {SAFE_RECIPE_NAME_RE.pattern!r} "
            f"and must not contain '..'."
        )

    # Architecture-backbone consistency.
    if cfg.architecture == "speech_llm" and cfg.llm is None:
        errors.append(
            "[architecture-guard] architecture='speech_llm' requires a non-null llm configuration."
        )

    # Top-level training hyperparameter bounds.
    _check_positive_finite(errors, cfg.learning_rate, "learning_rate")
    _check_int_min(errors, cfg.warmup_steps, "warmup_steps", 0)
    _check_int_min(errors, cfg.max_epochs, "max_epochs", 1)
    if not _is_strict_int(cfg.seed):
        errors.append(f"[bounds-guard] seed must be an integer, got {cfg.seed!r}.")

    # Encoder numeric bounds.
    _check_positive_finite(errors, cfg.encoder.num_params_b, "encoder.num_params_b")
    _check_int_min(errors, cfg.encoder.lookahead_ms, "encoder.lookahead_ms", 0)

    # Tokenizer numeric bounds.
    _check_int_min(errors, cfg.tokenizer.vocab_size, "tokenizer.vocab_size", 1)
    if not _is_finite_number(cfg.tokenizer.bpe_dropout) or not (
        0.0 <= float(cfg.tokenizer.bpe_dropout) < 1.0
    ):
        errors.append(
            "[bounds-guard] tokenizer.bpe_dropout must be finite and in [0.0, 1.0), "
            f"got {cfg.tokenizer.bpe_dropout!r}."
        )

    # Cluster numeric bounds.
    _check_int_min(errors, cfg.cluster.gpus_per_node, "cluster.gpus_per_node", 1)
    _check_int_min(errors, cfg.cluster.grad_accum_steps, "cluster.grad_accum_steps", 1)

    # 1. Non-sanctioned stack check (default require_non_sanctioned=True).
    if cfg.require_non_sanctioned:
        repos_to_check: list[tuple[str, str | None]] = [
            ("base_model_repo", cfg.base_model_repo),
            ("encoder.pretrained_repo", cfg.encoder.pretrained_repo),
        ]
        if cfg.llm is not None:
            repos_to_check.append(("llm.pretrained_repo", cfg.llm.pretrained_repo))
        recommended = ", ".join(RECOMMENDED_NON_SANCTIONED_MODELS)
        for field_name, repo in repos_to_check:
            if _is_sanctioned_repo(repo):
                errors.append(
                    f"[non-sanctioned-guard] {field_name}='{repo}' references a sanctioned "
                    f"vendor stack (Sber/SaluteDevices) while require_non_sanctioned=True. "
                    f"Use a non-sanctioned base such as: {recommended}."
                )

    # 2. Frame-rate & downsampling guard (>= 10.0 Hz required for short Kazakh suffixes).
    frame_rate_ok = _check_positive_finite(
        errors, cfg.encoder.frame_rate_hz, "encoder.frame_rate_hz", tag="frame-rate-guard"
    )
    downsample_ok = _check_int_min(
        errors,
        cfg.encoder.projector_downsample_factor,
        "encoder.projector_downsample_factor",
        1,
        tag="frame-rate-guard",
    )
    if frame_rate_ok and downsample_ok:
        token_rate_hz = cfg.encoder.output_token_rate_hz
        if not math.isfinite(token_rate_hz) or token_rate_hz < MIN_OUTPUT_TOKEN_RATE_HZ:
            errors.append(
                f"[frame-rate-guard] Effective output_token_rate_hz={token_rate_hz:.2f} Hz "
                f"({cfg.encoder.frame_rate_hz} Hz / {cfg.encoder.projector_downsample_factor}x) "
                f"is below {MIN_OUTPUT_TOKEN_RATE_HZ:.1f} Hz and smears short Kazakh "
                f"agglutinative suffixes (-да/-қа/-ны)."
            )

    # 3. Chunked-CE backend consistency + 264k vocab memory guard + vision-encoder stripping.
    if cfg.loss.use_chunked_cross_entropy and cfg.loss.chunked_ce_backend == "none":
        errors.append(
            "[vocab-memory-guard] loss.use_chunked_cross_entropy=True requires "
            "loss.chunked_ce_backend to be 'liger_kernel' or 'cut_cross_entropy'."
        )

    if cfg.llm is not None:
        _check_positive_finite(errors, cfg.llm.num_params_b, "llm.num_params_b")
        vocab_ok = _check_int_min(errors, cfg.llm.vocab_size, "llm.vocab_size", 1)
        _check_int_min(errors, cfg.llm.hidden_size, "llm.hidden_size", 1)
        _check_int_min(errors, cfg.llm.lora_rank, "llm.lora_rank", 1)
        _check_int_min(errors, cfg.llm.lora_alpha, "llm.lora_alpha", 1)

        if vocab_ok and cfg.llm.vocab_size >= LARGE_VOCAB_CHUNKED_CE_THRESHOLD:
            if not cfg.loss.use_chunked_cross_entropy:
                errors.append(
                    f"[vocab-memory-guard] llm.vocab_size={cfg.llm.vocab_size} >= "
                    f"{LARGE_VOCAB_CHUNKED_CE_THRESHOLD} requires "
                    f"loss.use_chunked_cross_entropy=True (LigerKernel or Cut Cross-Entropy) "
                    f"to prevent logits activation OOM."
                )
            if cfg.audio_only_stt and not cfg.llm.strip_vision_encoder:
                errors.append(
                    f"[vision-strip-guard] llm.vocab_size={cfg.llm.vocab_size} with "
                    f"audio_only_stt=True requires llm.strip_vision_encoder=True to drop "
                    f"unused vision weights (~0.33B)."
                )
        elif cfg.llm.has_vision_encoder and cfg.audio_only_stt and not cfg.llm.strip_vision_encoder:
            errors.append(
                "[vision-strip-guard] llm.has_vision_encoder=True with audio_only_stt=True "
                "requires llm.strip_vision_encoder=True."
            )

    # 4. BatchNorm1d divergence guard for streaming mode.
    if cfg.encoder.streaming_mode and cfg.encoder.conv_norm_type == "batch_norm":
        errors.append(
            "[batchnorm-guard] encoder.conv_norm_type='batch_norm' is forbidden under "
            "cache-aware streaming because running_mean/running_var diverge; use "
            "'layer_norm' or 'group_norm'."
        )

    # 6. Loss-head compatibility & numeric bounds guard.
    if cfg.architecture in ("tdt", "rnnt", "ctc") and cfg.loss.per_token_cs_weighting:
        errors.append(
            f"[loss-head-guard] architecture='{cfg.architecture}' cannot use "
            f"loss.per_token_cs_weighting=True because lattice losses do not support naive "
            f"per-token weights; set per_token_cs_weighting=False and "
            f"utterance_cmi_weighting=True instead."
        )
    if (
        not _is_finite_number(cfg.loss.switch_boundary_lambda)
        or float(cfg.loss.switch_boundary_lambda) < 1.0
    ):
        errors.append(
            "[loss-guard] loss.switch_boundary_lambda must be finite and >= 1.0, "
            f"got {cfg.loss.switch_boundary_lambda!r}."
        )
    if (
        not _is_finite_number(cfg.loss.intra_word_hybrid_lambda)
        or float(cfg.loss.intra_word_hybrid_lambda) < 1.0
    ):
        errors.append(
            "[loss-guard] loss.intra_word_hybrid_lambda must be finite and >= 1.0, "
            f"got {cfg.loss.intra_word_hybrid_lambda!r}."
        )
    if (
        not _is_finite_number(cfg.loss.max_utterance_cmi_weight)
        or float(cfg.loss.max_utterance_cmi_weight) < 1.0
    ):
        errors.append(
            "[loss-guard] loss.max_utterance_cmi_weight must be finite and >= 1.0, "
            f"got {cfg.loss.max_utterance_cmi_weight!r}."
        )
    _check_non_negative_finite(
        errors, cfg.loss.aux_ctc_weight, "loss.aux_ctc_weight", tag="loss-guard"
    )
    _check_non_negative_finite(
        errors, cfg.loss.aux_frame_lid_weight, "loss.aux_frame_lid_weight", tag="loss-guard"
    )
    _check_int_min(
        errors,
        cfg.loss.frame_lid_boundary_jitter_frames,
        "loss.frame_lid_boundary_jitter_frames",
        0,
        tag="loss-guard",
    )

    # 7. Duration bucketing, duration bounds & Whisper 30s truncation guard.
    if not cfg.dataloader.use_duration_bucketing:
        errors.append(
            "[bucketing-guard] dataloader.use_duration_bucketing=True is required to prevent "
            "up to 87.1% padding waste on long-tail audio windows."
        )
    _check_positive_finite(
        errors,
        cfg.dataloader.batch_duration_s,
        "dataloader.batch_duration_s",
        tag="bucketing-guard",
    )
    _check_non_negative_finite(
        errors,
        cfg.dataloader.quadratic_duration_s,
        "dataloader.quadratic_duration_s",
        tag="bucketing-guard",
    )
    _check_int_min(
        errors, cfg.dataloader.num_buckets, "dataloader.num_buckets", 1, tag="bucketing-guard"
    )
    _check_int_min(
        errors, cfg.dataloader.sample_rate_hz, "dataloader.sample_rate_hz", 1, tag="bucketing-guard"
    )
    _check_int_min(
        errors,
        cfg.dataloader.num_workers_per_gpu,
        "dataloader.num_workers_per_gpu",
        0,
        tag="bucketing-guard",
    )
    max_dur_ok = _check_positive_finite(
        errors,
        cfg.dataloader.max_audio_duration_s,
        "dataloader.max_audio_duration_s",
        tag="bucketing-guard",
    )
    min_dur_ok = _check_non_negative_finite(
        errors,
        cfg.dataloader.min_audio_duration_s,
        "dataloader.min_audio_duration_s",
        tag="bucketing-guard",
    )
    if (
        max_dur_ok
        and min_dur_ok
        and (cfg.dataloader.min_audio_duration_s >= cfg.dataloader.max_audio_duration_s)
    ):
        errors.append(
            "[bucketing-guard] dataloader.min_audio_duration_s must be < "
            f"dataloader.max_audio_duration_s, got {cfg.dataloader.min_audio_duration_s} >= "
            f"{cfg.dataloader.max_audio_duration_s}."
        )

    is_whisper_encoder = (
        cfg.encoder.encoder_type == "whisper" or "whisper" in cfg.encoder.pretrained_repo.lower()
    )
    if (
        is_whisper_encoder
        and max_dur_ok
        and cfg.dataloader.max_audio_duration_s > WHISPER_MAX_AUDIO_DURATION_S
    ):
        errors.append(
            f"[whisper-duration-guard] Whisper encoder requires "
            f"dataloader.max_audio_duration_s <= {WHISPER_MAX_AUDIO_DURATION_S:.1f}s to prevent "
            f"30s truncation, got {cfg.dataloader.max_audio_duration_s:.1f}s."
        )

    # 8. Kazakh Cyrillic alphabet coverage check (all 9 Kazakh-specific letters).
    covered_chars = {ch.lower() for ch in cfg.tokenizer.kazakh_cyrillic_chars}
    missing_kz = [ch for ch in KAZAKH_SPECIFIC_CYRILLIC if ch not in covered_chars]
    if missing_kz:
        errors.append(
            f"[kazakh-alphabet-guard] tokenizer.kazakh_cyrillic_chars is missing required "
            f"Kazakh Cyrillic letters: {', '.join(missing_kz)}."
        )

    return errors


def assert_valid_config(cfg: TrainingRecipeConfig) -> None:
    """Raise ValueError if any architectural or systems validation check fails."""
    errors = validate_training_config(cfg)
    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Invalid Quraq training config '{cfg.name}':\n  - {joined}")


def _req_mapping(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = data.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected mapping for '{key}', got {type(value).__name__}.")
    return cast(Mapping[str, object], value)


def _opt_mapping(data: Mapping[str, object], key: str) -> Mapping[str, object] | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected mapping or null for '{key}', got {type(value).__name__}.")
    return cast(Mapping[str, object], value)


def _req_str(data: Mapping[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty, non-whitespace string for '{key}'.")
    return value


def _opt_str(data: Mapping[str, object], key: str, default: str | None = None) -> str | None:
    value = data.get(key, default)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Expected string or null for '{key}', got {type(value).__name__}.")
    return value


def _req_int(data: Mapping[str, object], key: str, default: int | None = None) -> int:
    value = data.get(key, default)
    if not _is_strict_int(value):
        raise ValueError(f"Expected integer for '{key}', got {type(value).__name__}.")
    return cast(int, value)


def _req_float(data: Mapping[str, object], key: str, default: float | None = None) -> float:
    value = data.get(key, default)
    if not _is_finite_number(value):
        raise ValueError(f"Expected finite float for '{key}', got {value!r}.")
    return float(cast(int | float, value))


def _req_bool(data: Mapping[str, object], key: str, default: bool | None = None) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"Expected boolean for '{key}', got {type(value).__name__}.")
    return value


def _req_literal(
    data: Mapping[str, object],
    key: str,
    allowed: frozenset[str],
    default: str | None = None,
) -> str:
    raw = data.get(key, default)
    if not isinstance(raw, str) or raw not in allowed:
        opts = ", ".join(sorted(allowed))
        raise ValueError(f"Invalid value for '{key}': {raw!r}. Allowed: {opts}.")
    return raw


def _req_str_tuple(
    data: Mapping[str, object],
    key: str,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    raw = data.get(key)
    if raw is None:
        return default
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        raise ValueError(f"Expected sequence of strings for '{key}'.")
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"Expected string element in '{key}', got {type(item).__name__}.")
        result.append(item)
    return tuple(result)


def parse_training_config(raw: Mapping[str, object]) -> TrainingRecipeConfig:
    """Parse a raw dictionary (e.g., from YAML) into a typed TrainingRecipeConfig."""
    enc_raw = _req_mapping(raw, "encoder")
    encoder = AudioEncoderConfig(
        pretrained_repo=_req_str(enc_raw, "pretrained_repo"),
        encoder_type=cast(
            EncoderKind,
            _req_literal(enc_raw, "encoder_type", _VALID_ENCODERS),
        ),
        license=_req_str(enc_raw, "license"),
        num_params_b=_req_float(enc_raw, "num_params_b"),
        frame_rate_hz=_req_float(enc_raw, "frame_rate_hz"),
        projector_downsample_factor=_req_int(enc_raw, "projector_downsample_factor", 1),
        conv_norm_type=cast(
            ConvNormType,
            _req_literal(enc_raw, "conv_norm_type", _VALID_CONV_NORMS, "layer_norm"),
        ),
        streaming_mode=_req_bool(enc_raw, "streaming_mode", False),
        lookahead_ms=_req_int(enc_raw, "lookahead_ms", 0),
        freeze_during_warmup=_req_bool(enc_raw, "freeze_during_warmup", False),
        enable_frame_lid_head=_req_bool(enc_raw, "enable_frame_lid_head", False),
        enable_aux_ctc_head=_req_bool(enc_raw, "enable_aux_ctc_head", False),
    )

    llm_raw = _opt_mapping(raw, "llm")
    llm: LlmBackboneConfig | None = None
    if llm_raw is not None:
        llm = LlmBackboneConfig(
            pretrained_repo=_req_str(llm_raw, "pretrained_repo"),
            license=_req_str(llm_raw, "license"),
            num_params_b=_req_float(llm_raw, "num_params_b"),
            vocab_size=_req_int(llm_raw, "vocab_size"),
            hidden_size=_req_int(llm_raw, "hidden_size", 2560),
            has_vision_encoder=_req_bool(llm_raw, "has_vision_encoder", False),
            strip_vision_encoder=_req_bool(llm_raw, "strip_vision_encoder", True),
            use_lora=_req_bool(llm_raw, "use_lora", False),
            lora_rank=_req_int(llm_raw, "lora_rank", 64),
            lora_alpha=_req_int(llm_raw, "lora_alpha", 128),
            prompt_hotwords_enabled=_req_bool(llm_raw, "prompt_hotwords_enabled", True),
        )

    tok_raw = _req_mapping(raw, "tokenizer")
    tokenizer = TokenizerConfig(
        tokenizer_type=cast(
            TokenizerKind,
            _req_literal(tok_raw, "tokenizer_type", _VALID_TOKENIZERS),
        ),
        vocab_size=_req_int(tok_raw, "vocab_size"),
        kazakh_cyrillic_chars=_req_str_tuple(
            tok_raw, "kazakh_cyrillic_chars", KAZAKH_SPECIFIC_CYRILLIC
        ),
        include_latin_alphabet=_req_bool(tok_raw, "include_latin_alphabet", True),
        bpe_dropout=_req_float(tok_raw, "bpe_dropout", 0.0),
        byte_fallback=_req_bool(tok_raw, "byte_fallback", True),
        orthography_canon=cast(
            OrthographyCanon,
            _req_literal(
                tok_raw,
                "orthography_canon",
                _VALID_ORTHOGRAPHY,
                "canon_b_mixed_script",
            ),
        ),
    )

    dl_raw = _opt_mapping(raw, "dataloader") or {}
    dataloader = DataLoaderConfig(
        format=cast(
            DataLoaderFormat,
            _req_literal(dl_raw, "format", _VALID_DATALOADER_FORMATS, "lhotse_shar"),
        ),
        data_mix_config=_opt_str(dl_raw, "data_mix_config", "configs/data_mix_tier1_clean.yaml")
        or "configs/data_mix_tier1_clean.yaml",
        use_duration_bucketing=_req_bool(dl_raw, "use_duration_bucketing", True),
        batch_duration_s=_req_float(dl_raw, "batch_duration_s", 720.0),
        quadratic_duration_s=_req_float(dl_raw, "quadratic_duration_s", 25.0),
        num_buckets=_req_int(dl_raw, "num_buckets", 40),
        max_audio_duration_s=_req_float(dl_raw, "max_audio_duration_s", 28.0),
        min_audio_duration_s=_req_float(dl_raw, "min_audio_duration_s", 0.5),
        sample_rate_hz=_req_int(dl_raw, "sample_rate_hz", 16_000),
        num_workers_per_gpu=_req_int(dl_raw, "num_workers_per_gpu", 8),
        gpu_mel_extraction=_req_bool(dl_raw, "gpu_mel_extraction", True),
        cache_pcm16_in_ram=_req_bool(dl_raw, "cache_pcm16_in_ram", False),
    )

    cl_raw = _opt_mapping(raw, "cluster") or {}
    cluster = ClusterConfig(
        gpus_per_node=_req_int(cl_raw, "gpus_per_node", 8),
        gpu_model=cast(
            GpuModel,
            _req_literal(cl_raw, "gpu_model", _VALID_GPU_MODELS, "H200_SXM"),
        ),
        precision=cast(
            PrecisionKind,
            _req_literal(cl_raw, "precision", _VALID_PRECISIONS, "bf16"),
        ),
        grad_accum_steps=_req_int(cl_raw, "grad_accum_steps", 1),
    )

    loss_raw = _opt_mapping(raw, "loss") or {}
    loss = LossConfig(
        primary_loss=cast(
            PrimaryLossKind,
            _req_literal(loss_raw, "primary_loss", _VALID_PRIMARY_LOSSES, "cross_entropy"),
        ),
        use_chunked_cross_entropy=_req_bool(loss_raw, "use_chunked_cross_entropy", False),
        chunked_ce_backend=cast(
            ChunkedCEBackend,
            _req_literal(loss_raw, "chunked_ce_backend", _VALID_CHUNKED_CE_BACKENDS, "none"),
        ),
        per_token_cs_weighting=_req_bool(loss_raw, "per_token_cs_weighting", False),
        subword_normalized_cs_weights=_req_bool(loss_raw, "subword_normalized_cs_weights", True),
        switch_boundary_lambda=_req_float(loss_raw, "switch_boundary_lambda", 2.0),
        intra_word_hybrid_lambda=_req_float(loss_raw, "intra_word_hybrid_lambda", 3.0),
        utterance_cmi_weighting=_req_bool(loss_raw, "utterance_cmi_weighting", False),
        max_utterance_cmi_weight=_req_float(loss_raw, "max_utterance_cmi_weight", 3.0),
        aux_ctc_weight=_req_float(loss_raw, "aux_ctc_weight", 0.0),
        aux_frame_lid_weight=_req_float(loss_raw, "aux_frame_lid_weight", 0.0),
        frame_lid_boundary_jitter_frames=_req_int(loss_raw, "frame_lid_boundary_jitter_frames", 1),
    )

    return TrainingRecipeConfig(
        name=_req_str(raw, "name"),
        architecture=cast(
            ArchitectureKind,
            _req_literal(raw, "architecture", _VALID_ARCHITECTURES),
        ),
        description=_opt_str(raw, "description", "") or "",
        require_non_sanctioned=_req_bool(raw, "require_non_sanctioned", True),
        audio_only_stt=_req_bool(raw, "audio_only_stt", True),
        base_model_repo=_opt_str(raw, "base_model_repo", None),
        encoder=encoder,
        llm=llm,
        tokenizer=tokenizer,
        dataloader=dataloader,
        cluster=cluster,
        loss=loss,
        learning_rate=_req_float(raw, "learning_rate", 1e-4),
        warmup_steps=_req_int(raw, "warmup_steps", 500),
        max_epochs=_req_int(raw, "max_epochs", 5),
        seed=_req_int(raw, "seed", 42),
    )


def load_training_config(path: str | Path) -> TrainingRecipeConfig:
    """Load and parse a Quraq YAML training recipe file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        loaded: object = yaml.safe_load(handle)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Expected top-level YAML mapping in '{cfg_path}'.")
    return parse_training_config(cast(Mapping[str, object], loaded))
