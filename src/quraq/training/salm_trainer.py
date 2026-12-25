"""Multi-GPU BF16 DDP trainer for Quraq Speech-Aware Language Model (SALM).

Supports two-stage Speech-LLM training:
  1. ``projector_warmup``: freezes Whisper encoder and Qwen3.5 LLM backbone,
     training only the 4x Conv1d + MLP audio projector.
  2. ``joint_finetune``: jointly trains projector + LLM (LoRA or full) and
     optionally unfreezes the audio encoder at a lower ``encoder_lr``.

All heavy ML/GPU dependencies (``torch``, ``transformers``, ``peft``, ``numpy``,
``soundfile``, ``safetensors``) are strictly lazy-imported so config validation,
Clean-Room license gates, dataset helpers, and unit tests run without a GPU stack.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import math
import os
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from quraq.data.license_gate import (
    LicenseAuditReport,
    PolicyMode,
    load_and_validate_mix_yaml,
    validate_base_model,
)
from quraq.data.manifest import (
    AudioManifestEntry,
    read_manifest_jsonl,
    validate_safe_audio_path,
)
from quraq.training.losses import IGNORE_INDEX
from quraq.training.qwen3_asr_trainer import (
    AttnImplementation,
    TrainingGateError,
    _clip_grad_norm_safe,
    _resample_waveform_linear,
    build_subword_token_weights,
    compute_cosine_lr,
    validate_manifest_license_gates,
)
from quraq.training.salm_model import (
    DEFAULT_SALM_PROMPT_TEMPLATE,
    TARGET_SAMPLE_RATE_HZ,
    QuraqSALMConfig,
    QuraqSALMRuntime,
    compute_whisper_encoder_frames,
)

LOGGER = logging.getLogger(__name__)

SALMStage = Literal["projector_warmup", "joint_finetune"]
_VALID_STAGES: frozenset[str] = frozenset({"projector_warmup", "joint_finetune"})
_VALID_ATTN_IMPLEMENTATIONS: frozenset[str] = frozenset({"sdpa", "flash_attention_2", "eager"})
_MIN_AUDIO_SAMPLES: int = 160  # 10 ms at 16 kHz
_MAX_WHISPER_AUDIO_S: float = 30.0
_DEFAULT_EOS_TOKEN: str = "<|im_end|>"  # noqa: S105
_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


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
    strict_max: bool = False,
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
    if max_value is not None:
        if strict_max and result >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {result}.")
        if not strict_max and result > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {type(value).__name__}.")
    return value


def _require_non_empty_str(
    value: object,
    name: str,
    *,
    allow_newlines: bool = False,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL bytes.")
    for ch in value:
        code = ord(ch)
        if allow_newlines and ch in ("\n", "\r", "\t"):
            continue
        if code < 0x20 or code == 0x7F:
            raise ValueError(f"{name} must not contain control characters.")
    return value


@dataclass(frozen=True, slots=True)
class SALMTrainConfig:
    """Typed, strictly validated run configuration for multi-GPU BF16 DDP SALM training."""

    train_manifest: Path
    output_dir: Path
    val_manifest: Path | None = None
    data_mix_config: Path | None = None
    audio_root: Path | None = None
    val_audio_root: Path | None = None
    encoder_repo: str = "openai/whisper-large-v3-turbo"
    llm_repo: str = "issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer"
    resume_from: Path | None = None
    stage: SALMStage = "joint_finetune"
    freeze_encoder: bool = False
    epochs: int = 3
    max_steps: int | None = None
    batch_size: int = 8
    grad_accum_steps: int = 4
    learning_rate: float = 1e-4
    encoder_lr: float = 2e-5
    projector_lr: float = 5e-4
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    min_audio_s: float = 0.5
    max_audio_s: float = 28.0
    max_text_tokens: int = 256
    use_lora: bool = True
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    encoder_dim: int = 1280
    llm_hidden_size: int = 2560
    projector_hidden_dim: int = 2048
    downsample_factor: int = 4
    chunked_ce_chunk_size: int = 1024
    strip_vision_encoder: bool = True
    gradient_checkpointing: bool = True
    attn_implementation: AttnImplementation = "sdpa"
    cs_switch_lambda: float = 2.0
    cs_intra_word_lambda: float = 3.0
    prompt_template: str = DEFAULT_SALM_PROMPT_TEMPLATE
    num_workers: int = 4
    eval_every_steps: int = 250
    save_every_steps: int = 500
    log_every_steps: int = 10
    seed: int = 42
    policy_mode: PolicyMode = PolicyMode.COMMERCIAL_CLEAN
    require_non_sanctioned: bool = True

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

    def to_salm_config(self) -> QuraqSALMConfig:
        """Construct the matching ``QuraqSALMConfig`` model architecture spec."""
        return QuraqSALMConfig(
            encoder_repo=self.encoder_repo,
            llm_repo=self.llm_repo,
            encoder_dim=self.encoder_dim,
            llm_hidden_size=self.llm_hidden_size,
            projector_hidden_dim=self.projector_hidden_dim,
            downsample_factor=self.downsample_factor,
            chunked_ce_chunk_size=self.chunked_ce_chunk_size,
            strip_vision_encoder=self.strip_vision_encoder,
            use_lora=self.use_lora,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            prompt_template=self.prompt_template,
        )

    def validate(self) -> None:
        """Strictly validate all paths, hyperparameters, stage, and compliance flags."""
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

        _require_non_empty_str(self.encoder_repo, "encoder_repo")
        _require_non_empty_str(self.llm_repo, "llm_repo")
        _require_non_empty_str(self.prompt_template, "prompt_template", allow_newlines=True)

        if self.stage not in _VALID_STAGES:
            allowed = ", ".join(sorted(_VALID_STAGES))
            raise ValueError(f"stage must be one of {{{allowed}}}, got {self.stage!r}.")
        if self.attn_implementation not in _VALID_ATTN_IMPLEMENTATIONS:
            allowed = ", ".join(sorted(_VALID_ATTN_IMPLEMENTATIONS))
            raise ValueError(
                f"attn_implementation must be one of {{{allowed}}}, "
                f"got {self.attn_implementation!r}."
            )
        if not isinstance(self.policy_mode, PolicyMode):
            raise ValueError(
                f"policy_mode must be a PolicyMode enum member, got {self.policy_mode!r}."
            )

        _require_bool(self.require_non_sanctioned, "require_non_sanctioned")
        _require_bool(self.freeze_encoder, "freeze_encoder")
        _require_bool(self.use_lora, "use_lora")
        _require_bool(self.strip_vision_encoder, "strip_vision_encoder")
        _require_bool(self.gradient_checkpointing, "gradient_checkpointing")

        _require_strict_int(self.epochs, "epochs", min_value=1)
        if self.max_steps is not None:
            _require_strict_int(self.max_steps, "max_steps", min_value=1)
        _require_strict_int(self.batch_size, "batch_size", min_value=1)
        _require_strict_int(self.grad_accum_steps, "grad_accum_steps", min_value=1)

        _require_finite_float(self.learning_rate, "learning_rate", min_value=0.0, strict_min=True)
        _require_finite_float(self.encoder_lr, "encoder_lr", min_value=0.0)
        _require_finite_float(self.projector_lr, "projector_lr", min_value=0.0, strict_min=True)
        _require_finite_float(self.warmup_ratio, "warmup_ratio", min_value=0.0, max_value=1.0)
        _require_finite_float(self.min_lr_ratio, "min_lr_ratio", min_value=0.0, max_value=1.0)
        _require_finite_float(self.weight_decay, "weight_decay", min_value=0.0)
        _require_finite_float(self.max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True)

        min_s = _require_finite_float(self.min_audio_s, "min_audio_s", min_value=0.0)
        max_s = _require_finite_float(
            self.max_audio_s, "max_audio_s", min_value=0.0, strict_min=True
        )
        if min_s >= max_s:
            raise ValueError(f"min_audio_s ({min_s}) must be < max_audio_s ({max_s}).")
        if "whisper" in self.encoder_repo.lower() and max_s > _MAX_WHISPER_AUDIO_S:
            raise ValueError(
                f"max_audio_s ({max_s}) exceeds Whisper 30.0s window for "
                f"encoder_repo={self.encoder_repo!r}."
            )

        _require_strict_int(self.max_text_tokens, "max_text_tokens", min_value=1)
        _require_strict_int(self.lora_rank, "lora_rank", min_value=1)
        _require_strict_int(self.lora_alpha, "lora_alpha", min_value=1)
        _require_finite_float(
            self.lora_dropout, "lora_dropout", min_value=0.0, max_value=1.0, strict_max=True
        )

        _require_strict_int(self.encoder_dim, "encoder_dim", min_value=1)
        _require_strict_int(self.llm_hidden_size, "llm_hidden_size", min_value=1)
        _require_strict_int(self.projector_hidden_dim, "projector_hidden_dim", min_value=1)
        df = _require_strict_int(self.downsample_factor, "downsample_factor", min_value=1)
        if (df & (df - 1)) != 0:
            raise ValueError(f"downsample_factor must be a power of 2, got {df}.")
        _require_strict_int(self.chunked_ce_chunk_size, "chunked_ce_chunk_size", min_value=1)

        _require_finite_float(self.cs_switch_lambda, "cs_switch_lambda", min_value=1.0)
        _require_finite_float(self.cs_intra_word_lambda, "cs_intra_word_lambda", min_value=1.0)

        _require_strict_int(self.num_workers, "num_workers", min_value=0)
        _require_strict_int(self.eval_every_steps, "eval_every_steps", min_value=1)
        _require_strict_int(self.save_every_steps, "save_every_steps", min_value=1)
        _require_strict_int(self.log_every_steps, "log_every_steps", min_value=1)
        _require_strict_int(self.seed, "seed")


@dataclass(frozen=True, slots=True)
class SALMTrainingResult:
    """Structured summary returned by ``run_salm_training``."""

    output_dir: Path
    final_checkpoint_dir: Path
    best_checkpoint_dir: Path | None
    stage: SALMStage
    global_steps: int
    epochs_completed: int
    train_samples: int
    val_samples: int
    final_train_loss: float | None
    best_val_loss: float | None
    world_size: int
    metrics_path: Path
    skipped_steps: int = 0


def _validate_salm_training_gates_with_report(
    cfg: SALMTrainConfig,
) -> LicenseAuditReport | None:
    cfg.validate()

    for field_name, model_id in (
        ("encoder_repo", cfg.encoder_repo),
        ("llm_repo", cfg.llm_repo),
    ):
        report = validate_base_model(
            model_id,
            policy_mode=cfg.policy_mode,
            require_non_sanctioned=cfg.require_non_sanctioned,
        )
        if not report.passed:
            reasons = "; ".join(f"[{v.code}] {v.message}" for v in report.violations)
            raise TrainingGateError(
                f"SALM {field_name}={model_id!r} failed license/sanctions gate "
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
            "model while run require_non_sanctioned=True."
        )
    return mix_report


def validate_salm_training_gates(cfg: SALMTrainConfig) -> None:
    """Enforce Clean-Room model & data-mix license gates prior to SALM training."""
    _validate_salm_training_gates_with_report(cfg)


def _validate_salm_resume_dir(resume_from: Path) -> Path:
    if resume_from.is_symlink():
        raise ValueError(f"SALM resume checkpoint must not be a symlink: {resume_from}")
    if not resume_from.is_dir():
        raise FileNotFoundError(f"SALM resume checkpoint directory not found: {resume_from}")
    resolved = resume_from.resolve(strict=True)
    if not (resolved / "quraq_salm_config.json").is_file():
        raise ValueError(
            f"SALM resume checkpoint '{resolved}' is missing 'quraq_salm_config.json'."
        )
    if not (resolved / "projector.safetensors").is_file():
        raise ValueError(f"SALM resume checkpoint '{resolved}' is missing 'projector.safetensors'.")
    return resolved


def _load_salm_audio_segment(
    entry: AudioManifestEntry,
    *,
    audio_root: Path,
    sample_rate: int = TARGET_SAMPLE_RATE_HZ,
    np_mod: Any,
    sf_mod: Any,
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
    mono = _resample_waveform_linear(mono, file_sr, sample_rate, np_mod)
    if len(mono) < _MIN_AUDIO_SAMPLES:
        mono = np_mod.pad(mono, (0, _MIN_AUDIO_SAMPLES - len(mono)), mode="constant")
    return mono.astype(np_mod.float32, copy=False)


class SALMDataset:
    """Spawn-safe manifest dataset yielding 16 kHz waveforms with optional ``augment_fn`` hook."""

    def __init__(
        self,
        entries: Sequence[AudioManifestEntry],
        *,
        audio_root: Path,
        sample_rate: int = TARGET_SAMPLE_RATE_HZ,
        max_audio_s: float = 28.0,
        augment_fn: Callable[[Any, int], Any] | None = None,
    ) -> None:
        self._entries = list(entries)
        self._audio_root = audio_root
        self._sample_rate = _require_strict_int(sample_rate, "sample_rate", min_value=1)
        self._max_audio_samples = int(round(max_audio_s * float(self._sample_rate)))
        self._augment_fn = augment_fn

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self._entries[idx]
        np_mod = _lazy_import("numpy")
        sf_mod = _lazy_import("soundfile")
        wav = _load_salm_audio_segment(
            entry,
            audio_root=self._audio_root,
            sample_rate=self._sample_rate,
            np_mod=np_mod,
            sf_mod=sf_mod,
        )
        if self._augment_fn is not None:
            wav = self._augment_fn(wav, self._sample_rate)
            wav = np_mod.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
            wav = wav.astype(np_mod.float32, copy=False)
        if len(wav) > self._max_audio_samples:
            wav = wav[: self._max_audio_samples]
        if len(wav) < _MIN_AUDIO_SAMPLES:
            wav = np_mod.pad(wav, (0, _MIN_AUDIO_SAMPLES - len(wav)), mode="constant")
        return {
            "entry": entry,
            "waveform": wav,
            "sample_rate": self._sample_rate,
        }


class SALMCollator:
    """Spawn-safe collator producing Whisper mel features, audio frame lengths, and CS targets."""

    def __init__(
        self,
        *,
        feature_extractor: Any,
        tokenizer: Any,
        cfg: SALMTrainConfig,
    ) -> None:
        self._feature_extractor = feature_extractor
        self._tokenizer = tokenizer
        self._cfg = cfg

        self._prompt_ids: list[int] = list(
            tokenizer.encode(cfg.prompt_template, add_special_tokens=False)
        )
        if not self._prompt_ids:
            raise ValueError("SALM prompt_template encoded to 0 tokens.")

        eos_token = str(getattr(tokenizer, "eos_token", None) or _DEFAULT_EOS_TOKEN)
        eos_ids = list(tokenizer.encode(eos_token, add_special_tokens=False))
        if not eos_ids:
            eos_id_attr = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos_id_attr, int) and eos_id_attr >= 0:
                eos_ids = [eos_id_attr]
            else:
                raise ValueError(f"EOS token {eos_token!r} encoded to 0 tokens.")
        self._eos_ids: list[int] = eos_ids

    def _encode_no_special(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def __call__(self, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            raise ValueError("Cannot collate an empty batch of SALM samples.")

        torch_mod = _lazy_import("torch")

        waveforms = [item["waveform"] for item in items]
        audio_lengths = [
            compute_whisper_encoder_frames(
                len(item["waveform"]),
                sample_rate=int(item.get("sample_rate", TARGET_SAMPLE_RATE_HZ)),
            )
            for item in items
        ]

        feat_out = self._feature_extractor(
            waveforms,
            sampling_rate=TARGET_SAMPLE_RATE_HZ,
            return_tensors="pt",
        )
        input_features = (
            feat_out["input_features"] if isinstance(feat_out, dict) else feat_out.input_features
        )

        batch_target_ids: list[list[int]] = []
        batch_target_weights: list[list[float]] = []
        max_body_tokens = max(0, self._cfg.max_text_tokens - len(self._eos_ids))

        for item in items:
            entry: AudioManifestEntry = item["entry"]
            tok_ids, cs_weights = build_subword_token_weights(
                entry.text.strip(),
                self._encode_no_special,
                words=entry.words,
                switch_lambda=self._cfg.cs_switch_lambda,
                intra_word_lambda=self._cfg.cs_intra_word_lambda,
            )
            if len(tok_ids) > max_body_tokens:
                tok_ids = tok_ids[:max_body_tokens]
                cs_weights = cs_weights[:max_body_tokens]

            sample_ids = tok_ids + self._eos_ids
            sample_weights = cs_weights + [1.0] * len(self._eos_ids)
            batch_target_ids.append(sample_ids)
            batch_target_weights.append(sample_weights)

        max_tgt_len = max(len(seq) for seq in batch_target_ids)
        padded_target_ids: list[list[int]] = []
        padded_target_weights: list[list[float]] = []
        for s_ids, s_w in zip(batch_target_ids, batch_target_weights, strict=True):
            pad_len = max_tgt_len - len(s_ids)
            padded_target_ids.append(s_ids + [IGNORE_INDEX] * pad_len)
            padded_target_weights.append(s_w + [0.0] * pad_len)

        return {
            "input_features": input_features,
            "audio_lengths": torch_mod.tensor(audio_lengths, dtype=torch_mod.long),
            "prompt_ids": torch_mod.tensor(self._prompt_ids, dtype=torch_mod.long),
            "target_ids": torch_mod.tensor(padded_target_ids, dtype=torch_mod.long),
            "target_weights": torch_mod.tensor(padded_target_weights, dtype=torch_mod.float32),
        }


def _validate_resume_arch_compatibility(
    loaded_cfg: QuraqSALMConfig,
    run_cfg: SALMTrainConfig,
) -> QuraqSALMConfig:
    """Validate immutable architecture fields match on resume and merge mutable run settings."""
    mismatches: list[str] = []
    for field_name in (
        "encoder_dim",
        "llm_hidden_size",
        "projector_hidden_dim",
        "downsample_factor",
    ):
        loaded_val = getattr(loaded_cfg, field_name)
        run_val = getattr(run_cfg, field_name)
        if loaded_val != run_val:
            mismatches.append(f"{field_name}: checkpoint={loaded_val!r} != config={run_val!r}")
    if mismatches:
        joined = "; ".join(mismatches)
        raise ValueError(
            f"Resume checkpoint architecture does not match SALMTrainConfig ({joined})."
        )
    return QuraqSALMConfig(
        encoder_repo=loaded_cfg.encoder_repo,
        llm_repo=loaded_cfg.llm_repo,
        encoder_dim=loaded_cfg.encoder_dim,
        llm_hidden_size=loaded_cfg.llm_hidden_size,
        projector_hidden_dim=loaded_cfg.projector_hidden_dim,
        downsample_factor=loaded_cfg.downsample_factor,
        chunked_ce_chunk_size=run_cfg.chunked_ce_chunk_size,
        strip_vision_encoder=loaded_cfg.strip_vision_encoder,
        use_lora=run_cfg.use_lora,
        lora_rank=run_cfg.lora_rank,
        lora_alpha=run_cfg.lora_alpha,
        lora_dropout=run_cfg.lora_dropout,
        prompt_template=run_cfg.prompt_template,
    )


def configure_salm_trainable_params(
    runtime: QuraqSALMRuntime,
    cfg: SALMTrainConfig,
) -> dict[str, int]:
    """Apply stage-specific parameter freezing rules and return trainable counts per tower.

    - ``projector_warmup``: freezes ``encoder`` and ``llm``; trains only ``projector``.
    - ``joint_finetune``: trains ``projector`` + ``llm`` (strictly LoRA adapter params
      when ``cfg.use_lora=True``, otherwise full LLM) + ``encoder`` unless
      ``cfg.freeze_encoder=True`` or ``cfg.encoder_lr == 0.0``. Whisper positional
      embeddings (``embed_positions``) are always kept permanently frozen.
    """
    for param in runtime.projector.parameters():
        param.requires_grad = True

    if cfg.stage == "projector_warmup":
        for param in runtime.encoder.parameters():
            param.requires_grad = False
        for param in runtime.llm.parameters():
            param.requires_grad = False
    else:
        train_encoder = (not cfg.freeze_encoder) and (cfg.encoder_lr > 0.0)
        for name, param in runtime.encoder.named_parameters():
            if "embed_positions" in name:
                param.requires_grad = False
            else:
                param.requires_grad = train_encoder

        if cfg.use_lora:
            for name, param in runtime.llm.named_parameters():
                param.requires_grad = "lora_" in name
        else:
            if hasattr(runtime.llm, "peft_config"):
                raise ValueError(
                    "Cannot run joint_finetune with use_lora=False on a PEFT/LoRA LLM; "
                    "merge the adapter into full weights first or set use_lora=True."
                )
            for param in runtime.llm.parameters():
                param.requires_grad = True

    def _count_trainable(module: Any) -> int:
        total = 0
        for param in module.parameters():
            if getattr(param, "requires_grad", False):
                numel_fn = getattr(param, "numel", None)
                total += int(numel_fn()) if callable(numel_fn) else 1
        return total

    counts = {
        "encoder": _count_trainable(runtime.encoder),
        "projector": _count_trainable(runtime.projector),
        "llm": _count_trainable(runtime.llm),
    }
    if cfg.stage == "joint_finetune" and cfg.use_lora and counts["llm"] == 0:
        raise ValueError(
            "joint_finetune with use_lora=True resulted in 0 trainable LoRA parameters "
            "in runtime.llm; verify LoRA adapters were attached with is_trainable=True."
        )
    return counts


def cast_trainable_params_to_fp32(
    runtime: QuraqSALMRuntime,
    torch_mod: Any,
) -> int:
    """Promote all ``requires_grad=True`` parameters to FP32 master weights under CUDA AMP.

    Keeps frozen parameters (e.g. the 4.25B base LLM and frozen Whisper encoder) in
    BF16 while giving trainable parameters (projector, LoRA adapters, unfrozen encoder
    layers) full FP32 master precision to prevent BF16 AdamW update underflow.
    """
    promoted = 0
    seen_ids: set[int] = set()
    for param in runtime.parameters():
        param_id = id(param)
        if param_id in seen_ids:
            continue
        seen_ids.add(param_id)
        if not getattr(param, "requires_grad", False):
            continue
        if getattr(param, "dtype", None) == torch_mod.float32:
            continue
        param_data = getattr(param, "data", None)
        if param_data is not None and hasattr(param_data, "to"):
            param.data = param_data.to(dtype=torch_mod.float32)
        else:
            param.dtype = torch_mod.float32
        promoted += 1
    return promoted


def build_salm_optimizer_param_groups(
    runtime: QuraqSALMRuntime,
    cfg: SALMTrainConfig,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with per-tower LRs and weight-decay exclusions."""
    base_lr = cfg.projector_lr if cfg.stage == "projector_warmup" else cfg.learning_rate

    tower_specs: tuple[tuple[str, Any, float], ...] = (
        ("encoder", runtime.encoder, cfg.encoder_lr),
        ("projector", runtime.projector, cfg.projector_lr),
        ("llm", runtime.llm, cfg.learning_rate),
    )

    groups: list[dict[str, Any]] = []
    for tower_name, module, tower_lr in tower_specs:
        decay_params: list[Any] = []
        no_decay_params: list[Any] = []
        for name, param in module.named_parameters():
            if not getattr(param, "requires_grad", False):
                continue
            ndim = getattr(param, "ndim", 2)
            is_no_decay = ndim < 2 or name.endswith(".bias") or "norm" in name.lower()
            if is_no_decay:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        lr_scale = float(tower_lr) / float(base_lr)
        if decay_params:
            groups.append(
                {
                    "name": f"{tower_name}_decay",
                    "params": decay_params,
                    "lr": float(tower_lr),
                    "weight_decay": cfg.weight_decay,
                    "lr_scale": lr_scale,
                }
            )
        if no_decay_params:
            groups.append(
                {
                    "name": f"{tower_name}_no_decay",
                    "params": no_decay_params,
                    "lr": float(tower_lr),
                    "weight_decay": 0.0,
                    "lr_scale": lr_scale,
                }
            )

    if not groups:
        raise ValueError(
            f"No trainable parameters found in QuraqSALMRuntime for stage={cfg.stage!r}."
        )
    return groups


def _append_metrics_jsonl(metrics_path: Path, record: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
        fh.write("\n")


def _evaluate_salm_validation_loss(
    *,
    ddp_model: Any,
    val_loader: Any,
    device: Any,
    model_dtype: Any,
    world_size: int,
    torch_mod: Any,
    dist_mod: Any,
) -> float | None:
    ddp_model.eval()
    weighted_loss_sum = torch_mod.zeros(1, device=device, dtype=torch_mod.float64)
    total_weight = torch_mod.zeros(1, device=device, dtype=torch_mod.float64)

    amp_ctx = (
        torch_mod.amp.autocast("cuda", dtype=torch_mod.bfloat16)
        if getattr(device, "type", "cpu") == "cuda"
        else contextlib.nullcontext()
    )

    with torch_mod.no_grad():
        for batch in val_loader:
            input_features = batch["input_features"].to(
                device=device, dtype=model_dtype, non_blocking=True
            )
            audio_lengths = batch["audio_lengths"].to(device, non_blocking=True)
            prompt_ids = batch["prompt_ids"].to(device, non_blocking=True)
            target_ids = batch["target_ids"].to(device, non_blocking=True)
            target_weights = batch["target_weights"].to(device, non_blocking=True)

            with amp_ctx:
                loss = ddp_model(
                    input_features=input_features,
                    audio_lengths=audio_lengths,
                    prompt_ids=prompt_ids,
                    target_ids=target_ids,
                    target_weights=target_weights,
                )
            loss_val = float(loss.detach().item())
            if math.isfinite(loss_val):
                valid_mask = (target_ids != IGNORE_INDEX).float()
                batch_weight = float((valid_mask * target_weights.float()).sum().detach().item())
                if batch_weight <= 0.0:
                    batch_weight = float(int(target_ids.shape[0]))
                weighted_loss_sum = weighted_loss_sum + (loss_val * batch_weight)
                total_weight = total_weight + batch_weight

    if world_size > 1:
        dist_mod.all_reduce(weighted_loss_sum, op=dist_mod.ReduceOp.SUM)
        dist_mod.all_reduce(total_weight, op=dist_mod.ReduceOp.SUM)

    ddp_model.train()
    denom = float(total_weight.item())
    if denom <= 0.0:
        return None
    return float(weighted_loss_sum.item() / denom)


def run_salm_training(
    cfg: SALMTrainConfig,
    *,
    augment_fn: Callable[[Any, int], Any] | None = None,
) -> SALMTrainingResult:
    """Run single-GPU or multi-GPU BF16 DDP training for Quraq SALM.

    Enforces Clean-Room base-model, data-mix, and manifest-entry license gates BEFORE
    initializing GPUs, DDP process groups, or loading model weights. Supports
    ``projector_warmup`` and ``joint_finetune`` stages, optional ``augment_fn``
    waveform augmentation hook, finite grad-norm checking with ``error_if_nonfinite=True``,
    ``train_metrics.jsonl`` logging, and atomic ``best/`` and ``final/`` checkpoint saves.
    """
    mix_report = _validate_salm_training_gates_with_report(cfg)

    resolved_resume: Path | None = (
        _validate_salm_resume_dir(cfg.resume_from) if cfg.resume_from is not None else None
    )

    if not cfg.train_manifest.is_file():
        raise FileNotFoundError(f"Training manifest not found: {cfg.train_manifest}")
    if cfg.val_manifest is not None and not cfg.val_manifest.is_file():
        raise FileNotFoundError(f"Validation manifest not found: {cfg.val_manifest}")

    train_entries = [
        entry
        for entry in read_manifest_jsonl(cfg.train_manifest, allowed_root=cfg.resolved_audio_root)
        if cfg.min_audio_s <= entry.duration_s <= cfg.max_audio_s
    ]
    if not train_entries:
        raise ValueError(
            f"No training entries in {cfg.train_manifest} within duration range "
            f"[{cfg.min_audio_s}, {cfg.max_audio_s}]s."
        )

    val_entries: list[AudioManifestEntry] = []
    if cfg.val_manifest is not None:
        val_entries = [
            entry
            for entry in read_manifest_jsonl(
                cfg.val_manifest, allowed_root=cfg.resolved_val_audio_root
            )
            if cfg.min_audio_s <= entry.duration_s <= cfg.max_audio_s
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

    # Prevent Rust HF tokenizer thread-pool fork deadlocks in DataLoader workers.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    torch_mod = _lazy_import("torch")
    dist_mod = _lazy_import("torch.distributed")
    data_mod = _lazy_import("torch.utils.data")
    np_mod = _lazy_import("numpy")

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
        model_dtype = torch_mod.bfloat16 if use_cuda else torch_mod.float32
        if resolved_resume is not None:
            if is_main:
                LOGGER.info(
                    "Resuming Quraq SALM from %s (stage=%s).",
                    resolved_resume,
                    cfg.stage,
                )
            runtime = QuraqSALMRuntime.from_pretrained(
                resolved_resume,
                device=device,
                dtype=model_dtype,
                attn_implementation=cfg.attn_implementation,
                is_trainable=(cfg.stage == "joint_finetune" and cfg.use_lora),
            )
            if (
                hasattr(runtime.llm, "peft_config")
                and cfg.stage == "joint_finetune"
                and not cfg.use_lora
            ):
                raise ValueError(
                    "Cannot resume a LoRA PEFT checkpoint in joint_finetune with use_lora=False; "
                    "merge the adapter into full weights first or set use_lora=True."
                )
            # Validate immutable architectural dimensions before updating mutable run settings.
            runtime.config = _validate_resume_arch_compatibility(runtime.config, cfg)
        else:
            if is_main:
                LOGGER.info(
                    "Initializing Quraq SALM (encoder=%s, llm=%s, stage=%s).",
                    cfg.encoder_repo,
                    cfg.llm_repo,
                    cfg.stage,
                )
            runtime = QuraqSALMRuntime.from_config(
                cfg.to_salm_config(),
                device=device,
                dtype=model_dtype,
                attn_implementation=cfg.attn_implementation,
            )

        # Disable KV cache on LLM during training.
        llm_cfg = getattr(runtime.llm, "config", None)
        if llm_cfg is not None and hasattr(llm_cfg, "use_cache"):
            llm_cfg.use_cache = False

        # Apply LoRA in joint_finetune if requested and not already attached.
        if (
            cfg.stage == "joint_finetune"
            and cfg.use_lora
            and not hasattr(runtime.llm, "peft_config")
        ):
            peft_mod = _lazy_import("peft")
            task_type_enum = getattr(peft_mod, "TaskType", None)
            causal_lm_task = (
                getattr(task_type_enum, "CAUSAL_LM", "CAUSAL_LM")
                if task_type_enum is not None
                else "CAUSAL_LM"
            )
            lora_cfg = peft_mod.LoraConfig(
                task_type=causal_lm_task,
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                bias="none",
                target_modules=list(_LORA_TARGET_MODULES),
            )
            runtime.llm = peft_mod.get_peft_model(runtime.llm, lora_cfg)
            runtime._nn_wrapper = None

        if cfg.gradient_checkpointing:
            if hasattr(runtime.llm, "enable_input_require_grads"):
                runtime.llm.enable_input_require_grads()
            if hasattr(runtime.llm, "gradient_checkpointing_enable"):
                runtime.llm.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        trainable_counts = configure_salm_trainable_params(runtime, cfg)
        if is_main:
            LOGGER.info(
                "SALM trainable parameters (stage=%s): encoder=%d projector=%d llm=%d",
                cfg.stage,
                trainable_counts["encoder"],
                trainable_counts["projector"],
                trainable_counts["llm"],
            )

        runtime.to(device=device, dtype=model_dtype)
        if use_cuda:
            promoted_fp32 = cast_trainable_params_to_fp32(runtime, torch_mod)
            if is_main:
                LOGGER.info(
                    "Promoted %d trainable parameter tensor(s) to FP32 master weights "
                    "(frozen base towers remain %s).",
                    promoted_fp32,
                    model_dtype,
                )
        salm_module = runtime.as_nn_module()
        if world_size > 1:
            ddp_model: Any = torch_mod.nn.parallel.DistributedDataParallel(
                salm_module,
                device_ids=[local_rank] if use_cuda else None,
                output_device=local_rank if use_cuda else None,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )
        else:
            ddp_model = salm_module

        train_dataset = SALMDataset(
            train_entries,
            audio_root=cfg.resolved_audio_root,
            max_audio_s=cfg.max_audio_s,
            augment_fn=augment_fn,
        )
        train_sampler: Any = (
            data_mod.distributed.DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=cfg.seed,
                drop_last=True,
            )
            if world_size > 1
            else None
        )
        collator = SALMCollator(
            feature_extractor=runtime.feature_extractor,
            tokenizer=runtime.tokenizer,
            cfg=cfg,
        )
        loader_mp_ctx = "spawn" if cfg.num_workers > 0 else None
        train_loader = data_mod.DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            drop_last=(world_size > 1),
            num_workers=cfg.num_workers,
            collate_fn=collator,
            pin_memory=use_cuda,
            persistent_workers=cfg.num_workers > 0,
            multiprocessing_context=loader_mp_ctx,
        )
        if len(train_loader) == 0:
            raise ValueError(
                f"Train DataLoader yielded 0 batches per rank (samples={len(train_entries)}, "
                f"batch_size={cfg.batch_size}, world_size={world_size})."
            )

        val_loader: Any = None
        if val_entries and cfg.resolved_val_audio_root is not None:
            val_dataset = SALMDataset(
                val_entries,
                audio_root=cfg.resolved_val_audio_root,
                max_audio_s=cfg.max_audio_s,
                augment_fn=None,
            )
            val_sampler: Any = (
                data_mod.distributed.DistributedSampler(
                    val_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=False,
                    drop_last=False,
                )
                if world_size > 1
                else None
            )
            val_loader = data_mod.DataLoader(
                val_dataset,
                batch_size=cfg.batch_size,
                sampler=val_sampler,
                shuffle=False,
                drop_last=False,
                num_workers=cfg.num_workers,
                collate_fn=collator,
                pin_memory=use_cuda,
                multiprocessing_context=loader_mp_ctx,
            )

        param_groups = build_salm_optimizer_param_groups(runtime, cfg)
        trainable_params = [p for group in param_groups for p in group["params"]]
        optimizer = torch_mod.optim.AdamW(
            param_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_cuda,
        )

        steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
        total_opt_steps = max(1, steps_per_epoch * cfg.epochs)
        if cfg.max_steps is not None:
            total_opt_steps = min(total_opt_steps, cfg.max_steps)
        warmup_steps = int(round(total_opt_steps * cfg.warmup_ratio))
        base_lr = cfg.projector_lr if cfg.stage == "projector_warmup" else cfg.learning_rate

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

        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)

        stop_training = False
        for epoch in range(cfg.epochs):
            if stop_training:
                break
            if train_sampler is not None and hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch)
            num_microbatches = len(train_loader)
            accum_loss_sum = 0.0
            accum_count = 0
            step_start_t = time.monotonic()

            for micro_idx, batch in enumerate(train_loader):
                remaining = num_microbatches - (
                    (micro_idx // cfg.grad_accum_steps) * cfg.grad_accum_steps
                )
                window_size = min(cfg.grad_accum_steps, remaining)
                is_sync_step = (micro_idx + 1) % cfg.grad_accum_steps == 0 or (
                    micro_idx + 1
                ) == num_microbatches

                input_features = batch["input_features"].to(
                    device=device, dtype=model_dtype, non_blocking=True
                )
                audio_lengths = batch["audio_lengths"].to(device, non_blocking=True)
                prompt_ids = batch["prompt_ids"].to(device, non_blocking=True)
                target_ids = batch["target_ids"].to(device, non_blocking=True)
                target_weights = batch["target_weights"].to(device, non_blocking=True)

                sync_ctx = (
                    ddp_model.no_sync()
                    if (world_size > 1 and not is_sync_step)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with amp_ctx_factory():
                        loss = ddp_model(
                            input_features=input_features,
                            audio_lengths=audio_lengths,
                            prompt_ids=prompt_ids,
                            target_ids=target_ids,
                            target_weights=target_weights,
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
                        LOGGER.warning(
                            "Skipping SALM optimizer step at global_step=%d (skipped_steps=%d) "
                            "due to non-finite loss/grad_norm (loss=%r, grad_norm=%r).",
                            global_step,
                            skipped_steps,
                            mean_micro_loss,
                            grad_norm,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    step_start_t = time.monotonic()
                    continue

                lr_step = global_step + 1 if warmup_steps > 0 else global_step
                step_lr = compute_cosine_lr(
                    step=lr_step,
                    total_steps=total_opt_steps,
                    warmup_steps=warmup_steps,
                    base_lr=base_lr,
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

                final_train_loss = mean_micro_loss
                step_elapsed = time.monotonic() - step_start_t
                step_start_t = time.monotonic()

                if is_main and (
                    global_step == 1
                    or global_step % cfg.log_every_steps == 0
                    or global_step == total_opt_steps
                ):
                    _append_metrics_jsonl(
                        metrics_path,
                        {
                            "event": "train_step",
                            "stage": cfg.stage,
                            "step": global_step,
                            "epoch": epoch + 1,
                            "train_loss": round(mean_micro_loss, 6),
                            "lr": step_lr,
                            "grad_norm": round(grad_norm, 6),
                            "step_time_s": round(step_elapsed, 4),
                        },
                    )
                    LOGGER.info(
                        "stage=%s step=%d/%d epoch=%d train_loss=%.4f lr=%.2e grad_norm=%.2f",
                        cfg.stage,
                        global_step,
                        total_opt_steps,
                        epoch + 1,
                        mean_micro_loss,
                        step_lr,
                        grad_norm,
                    )

                if val_loader is not None and global_step % cfg.eval_every_steps == 0:
                    val_loss = _evaluate_salm_validation_loss(
                        ddp_model=ddp_model,
                        val_loader=val_loader,
                        device=device,
                        model_dtype=model_dtype,
                        world_size=world_size,
                        torch_mod=torch_mod,
                        dist_mod=dist_mod,
                    )
                    if is_main and val_loss is not None:
                        is_best = best_val_loss is None or val_loss < best_val_loss
                        _append_metrics_jsonl(
                            metrics_path,
                            {
                                "event": "eval",
                                "stage": cfg.stage,
                                "step": global_step,
                                "epoch": epoch + 1,
                                "val_loss": round(val_loss, 6),
                                "is_best": is_best,
                            },
                        )
                        if is_best:
                            best_val_loss = val_loss
                            best_ckpt_dir = cfg.output_dir / "best"
                            runtime.save_pretrained(best_ckpt_dir)
                    if world_size > 1:
                        dist_mod.barrier()

                if global_step % cfg.save_every_steps == 0:
                    if is_main:
                        runtime.save_pretrained(cfg.output_dir / f"checkpoint-{global_step}")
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
            runtime.save_pretrained(final_ckpt_dir)
            _append_metrics_jsonl(
                metrics_path,
                {
                    "event": "run_complete",
                    "stage": cfg.stage,
                    "encoder_repo": cfg.encoder_repo,
                    "llm_repo": cfg.llm_repo,
                    "resumed_from": str(resolved_resume) if resolved_resume is not None else None,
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

        return SALMTrainingResult(
            output_dir=cfg.output_dir,
            final_checkpoint_dir=final_ckpt_dir,
            best_checkpoint_dir=best_ckpt_dir,
            stage=cfg.stage,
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
    "SALMCollator",
    "SALMDataset",
    "SALMStage",
    "SALMTrainConfig",
    "SALMTrainingResult",
    "build_salm_optimizer_param_groups",
    "cast_trainable_params_to_fp32",
    "configure_salm_trainable_params",
    "run_salm_training",
    "validate_salm_training_gates",
]
