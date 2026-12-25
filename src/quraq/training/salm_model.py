"""Production PyTorch Speech-Aware Language Model (SALM) for Quraq.

Pairs an MIT Whisper audio encoder (50 Hz, decoder discarded) with a strided
Conv1d + MLP 4x temporal projector (50 Hz -> 12.5 Hz) and a text-only Qwen3.5
Kazakh-optimized CausalLM backbone (~4.25B text params, unused ~0.33B vision
tower stripped) trained via memory-safe float32 chunked Cross-Entropy over the
264,192-token vocabulary.

All heavy ML/GPU dependencies (``torch``, ``transformers``, ``peft``,
``safetensors``, ``numpy``) are strictly lazy-imported inside runtime functions
and methods so importing this module requires only the Python standard library
and core ``quraq``.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import json
import logging
import math
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from quraq.training.losses import IGNORE_INDEX

LOGGER = logging.getLogger(__name__)

WHISPER_ENCODER_FRAME_RATE_HZ: float = 50.0
WHISPER_MAX_ENCODER_FRAMES: int = 1500
TARGET_SAMPLE_RATE_HZ: int = 16_000
DEFAULT_SALM_PROMPT_TEMPLATE: str = (
    "<|im_start|>user\n"
    "Transcribe speech faithfully in Kazakh, Russian, and English:<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n"
)
_CONFIG_FILENAME: str = "quraq_salm_config.json"
_PROJECTOR_FILENAME: str = "projector.safetensors"
_ENCODER_WEIGHTS_FILENAME: str = "encoder.safetensors"
_HF_REPO_ID_RE: re.Pattern[str] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
)


def _is_valid_hf_repo_id(raw: str) -> bool:
    """Return True if ``raw`` is a safe Hugging Face Hub ``owner/repo`` identifier."""
    if not isinstance(raw, str) or raw != raw.strip():
        return False
    if "\\" in raw or ".." in raw or "://" in raw:
        return False
    if "\x00" in raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return False
    if not _HF_REPO_ID_RE.fullmatch(raw):
        return False
    owner, repo = raw.split("/", 1)
    for part in (owner, repo):
        if part.endswith((".", "-")) or part.lower().endswith(".git"):
            return False
    return True


def _resolve_salm_checkpoint_or_hub_dir(checkpoint_dir: str | Path) -> Path:
    """Resolve a local SALM checkpoint directory or download a HF Hub ``owner/repo``."""
    ckpt_path = Path(checkpoint_dir)
    if ckpt_path.is_symlink():
        raise ValueError(f"SALM checkpoint path must not be a symlink: {ckpt_path}")
    if ckpt_path.is_dir():
        return ckpt_path

    if isinstance(checkpoint_dir, str) and _is_valid_hf_repo_id(checkpoint_dir):
        try:
            hf_hub = _lazy_import("huggingface_hub")
            local_dir = Path(hf_hub.snapshot_download(repo_id=checkpoint_dir))
        except Exception as exc:  # noqa: BLE001
            raise FileNotFoundError(
                f"SALM checkpoint directory not found locally and Hugging Face Hub download "
                f"for {checkpoint_dir!r} failed: {exc}"
            ) from exc
        if local_dir.is_symlink():
            raise ValueError(f"Downloaded SALM checkpoint path must not be a symlink: {local_dir}")
        if not local_dir.is_dir():
            raise FileNotFoundError(
                f"Hugging Face Hub snapshot for {checkpoint_dir!r} did not yield a directory: "
                f"{local_dir}"
            )
        return local_dir

    raise FileNotFoundError(f"SALM checkpoint directory not found: {ckpt_path}")


_NON_TEXT_KEY_PREFIXES: tuple[str, ...] = (
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
    "model.vision_model.",
    "vision_model.",
    "vision_proj.",
    "multi_modal_projector.",
    "mtp.",
    "model.mtp.",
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


def _validate_power_of_two(value: int, name: str) -> int:
    val = _require_strict_int(value, name, min_value=1)
    if (val & (val - 1)) != 0:
        raise ValueError(f"{name} must be a power of 2 (e.g. 1, 2, 4, 8), got {val}.")
    return val


@dataclass(frozen=True, slots=True)
class QuraqSALMConfig:
    """Typed, JSON-serializable architecture configuration for ``QuraqSALMRuntime``."""

    encoder_repo: str = "openai/whisper-large-v3-turbo"
    llm_repo: str = "issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer"
    encoder_dim: int = 1280
    llm_hidden_size: int = 2560
    projector_hidden_dim: int = 2048
    downsample_factor: int = 4
    chunked_ce_chunk_size: int = 1024
    strip_vision_encoder: bool = True
    use_lora: bool = True
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    prompt_template: str = DEFAULT_SALM_PROMPT_TEMPLATE

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate all dimensions, LoRA settings, and repo identifiers."""
        _require_non_empty_str(self.encoder_repo, "encoder_repo")
        _require_non_empty_str(self.llm_repo, "llm_repo")
        _require_strict_int(self.encoder_dim, "encoder_dim", min_value=1)
        _require_strict_int(self.llm_hidden_size, "llm_hidden_size", min_value=1)
        _require_strict_int(self.projector_hidden_dim, "projector_hidden_dim", min_value=1)
        _validate_power_of_two(self.downsample_factor, "downsample_factor")
        _require_strict_int(self.chunked_ce_chunk_size, "chunked_ce_chunk_size", min_value=1)
        _require_bool(self.strip_vision_encoder, "strip_vision_encoder")
        _require_bool(self.use_lora, "use_lora")
        _require_strict_int(self.lora_rank, "lora_rank", min_value=1)
        _require_strict_int(self.lora_alpha, "lora_alpha", min_value=1)
        _require_finite_float(
            self.lora_dropout,
            "lora_dropout",
            min_value=0.0,
            max_value=1.0,
            strict_max=True,
        )
        _require_non_empty_str(self.prompt_template, "prompt_template", allow_newlines=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "encoder_repo": self.encoder_repo,
            "llm_repo": self.llm_repo,
            "encoder_dim": self.encoder_dim,
            "llm_hidden_size": self.llm_hidden_size,
            "projector_hidden_dim": self.projector_hidden_dim,
            "downsample_factor": self.downsample_factor,
            "chunked_ce_chunk_size": self.chunked_ce_chunk_size,
            "strip_vision_encoder": self.strip_vision_encoder,
            "use_lora": self.use_lora,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "prompt_template": self.prompt_template,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuraqSALMConfig:
        """Deserialize and validate ``QuraqSALMConfig`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected a mapping for QuraqSALMConfig, got {type(data).__name__}.")
        defaults = cls()
        return cls(
            encoder_repo=data.get("encoder_repo", defaults.encoder_repo),
            llm_repo=data.get("llm_repo", defaults.llm_repo),
            encoder_dim=data.get("encoder_dim", defaults.encoder_dim),
            llm_hidden_size=data.get("llm_hidden_size", defaults.llm_hidden_size),
            projector_hidden_dim=data.get("projector_hidden_dim", defaults.projector_hidden_dim),
            downsample_factor=data.get("downsample_factor", defaults.downsample_factor),
            chunked_ce_chunk_size=data.get("chunked_ce_chunk_size", defaults.chunked_ce_chunk_size),
            strip_vision_encoder=data.get("strip_vision_encoder", defaults.strip_vision_encoder),
            use_lora=data.get("use_lora", defaults.use_lora),
            lora_rank=data.get("lora_rank", defaults.lora_rank),
            lora_alpha=data.get("lora_alpha", defaults.lora_alpha),
            lora_dropout=data.get("lora_dropout", defaults.lora_dropout),
            prompt_template=data.get("prompt_template", defaults.prompt_template),
        )


def compute_whisper_encoder_frames(
    num_samples: int,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE_HZ,
    frame_rate_hz: float = WHISPER_ENCODER_FRAME_RATE_HZ,
    max_frames: int = WHISPER_MAX_ENCODER_FRAMES,
) -> int:
    """Compute Whisper encoder frame count ``ceil(audio_s * 50)`` clamped to ``[1, 1500]``."""
    n_samples = _require_strict_int(num_samples, "num_samples", min_value=0)
    sr = _require_strict_int(sample_rate, "sample_rate", min_value=1)
    rate = _require_finite_float(frame_rate_hz, "frame_rate_hz", min_value=0.0, strict_min=True)
    cap = _require_strict_int(max_frames, "max_frames", min_value=1)
    if n_samples == 0:
        return 1
    audio_s = float(n_samples) / float(sr)
    frames = int(math.ceil(audio_s * rate))
    return max(1, min(cap, frames))


def compute_projected_length(
    encoder_lengths: Any,
    downsample_factor: int = 4,
) -> Any:
    """Compute exact output length after ``log2(downsample_factor)`` Conv1d(k=3,s=2,p=1) steps.

    Supports a single ``int``, a ``Sequence[int]``, or a PyTorch ``Tensor``.
    Each ``Conv1d(kernel_size=3, stride=2, padding=1)`` maps positive length ``L`` to
    ``(L - 1) // 2 + 1`` (and ``0`` to ``0``).
    """
    df = _validate_power_of_two(downsample_factor, "downsample_factor")
    num_stages = int(round(math.log2(df)))

    if isinstance(encoder_lengths, bool):
        raise ValueError("encoder_lengths must be an integer, sequence of ints, or tensor.")
    if isinstance(encoder_lengths, int):
        length = _require_strict_int(encoder_lengths, "encoder_lengths", min_value=0)
        for _ in range(num_stages):
            length = 0 if length == 0 else ((length - 1) // 2 + 1)
        return length

    if isinstance(encoder_lengths, Sequence) and not isinstance(encoder_lengths, (str, bytes)):
        return [compute_projected_length(item, downsample_factor=df) for item in encoder_lengths]

    # Tensor path (duck-typed for PyTorch Tensor or test double).
    if hasattr(encoder_lengths, "shape"):
        torch_mod = _lazy_import("torch")
        out = encoder_lengths
        for _ in range(num_stages):
            zeros = torch_mod.zeros_like(out)
            out = torch_mod.where(out > 0, (out - 1) // 2 + 1, zeros)
        return out

    raise ValueError(
        "encoder_lengths must be an int, a sequence of ints, or a tensor, "
        f"got {type(encoder_lengths).__name__}."
    )


def _resolve_device_type(tensor: Any) -> str:
    dev = getattr(tensor, "device", None)
    if dev is None:
        return "cpu"
    dev_type = getattr(dev, "type", None)
    if isinstance(dev_type, str) and dev_type:
        return dev_type
    return str(dev).split(":", 1)[0] or "cpu"


def compute_chunked_cs_cross_entropy(
    hidden_states: Any,
    lm_head_weight: Any,
    lm_head_bias: Any | None,
    labels: Any,
    token_weights: Any | None = None,
    chunk_size: int = 1024,
    ignore_index: int = IGNORE_INDEX,
) -> Any:
    """Compute exact float32 shifted next-token cross-entropy in token chunks.

    Avoids materializing the full ``(B, T, V)`` logits tensor AND avoids copying
    ``lm_head_weight`` (~2.7 GB in FP32 for V=264,192): projects each small chunk
    ``(chunk_size, H)`` in native weight dtype (BF16 Tensor Cores on GPU, FP32 on
    CPU), disables AMP autocast, casts only the small ``(chunk_size, V)`` logits
    chunk to FP32, and computes exact weighted cross-entropy in strict FP32.
    """
    chunk_sz = _require_strict_int(chunk_size, "chunk_size", min_value=1)
    ign_idx = _require_strict_int(ignore_index, "ignore_index")

    torch_mod = _lazy_import("torch")
    f_mod = _lazy_import("torch.nn.functional")

    if len(hidden_states.shape) != 3:
        raise ValueError(
            f"hidden_states must be 3D (B, T, H), got shape {tuple(hidden_states.shape)}."
        )
    if len(labels.shape) != 2:
        raise ValueError(f"labels must be 2D (B, T), got shape {tuple(labels.shape)}.")

    batch_size, seq_len, hidden_dim = (
        int(hidden_states.shape[0]),
        int(hidden_states.shape[1]),
        int(hidden_states.shape[2]),
    )
    if int(labels.shape[0]) != batch_size or int(labels.shape[1]) != seq_len:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} does not match hidden_states "
            f"prefix {(batch_size, seq_len)}."
        )
    if token_weights is not None and (
        len(token_weights.shape) != 2
        or int(token_weights.shape[0]) != batch_size
        or int(token_weights.shape[1]) != seq_len
    ):
        raise ValueError(
            f"token_weights shape {tuple(token_weights.shape)} does not match "
            f"labels shape {tuple(labels.shape)}."
        )

    def _zero_loss() -> Any:
        zero = hidden_states.float().sum() * 0.0 + lm_head_weight.float().sum() * 0.0
        if lm_head_bias is not None:
            zero = zero + lm_head_bias.float().sum() * 0.0
        return zero

    if seq_len < 2 or batch_size == 0:
        return _zero_loss()

    shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_dim)
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != ign_idx

    valid_hidden = shift_hidden[valid_mask]
    valid_labels = shift_labels[valid_mask]
    valid_weights = (
        token_weights[:, 1:].reshape(-1).float()[valid_mask] if token_weights is not None else None
    )

    num_valid = int(valid_labels.shape[0])
    if num_valid == 0:
        return _zero_loss()

    # Use gradient checkpointing per chunk when multiple chunks require gradients so
    # peak logits memory stays bounded by O(chunk_size * vocab_size).
    use_ckpt = False
    ckpt_fn: Any = None
    if num_valid > chunk_sz:
        is_grad_enabled_fn = getattr(torch_mod, "is_grad_enabled", None)
        grad_enabled = bool(is_grad_enabled_fn()) if callable(is_grad_enabled_fn) else False
        needs_grad = bool(
            getattr(valid_hidden, "requires_grad", False)
            or getattr(lm_head_weight, "requires_grad", False)
            or (lm_head_bias is not None and getattr(lm_head_bias, "requires_grad", False))
        )
        if grad_enabled and needs_grad:
            with contextlib.suppress(ImportError, AttributeError):
                ckpt_mod = _lazy_import("torch.utils.checkpoint")
                ckpt_fn = getattr(ckpt_mod, "checkpoint", None)
                use_ckpt = callable(ckpt_fn)

    amp_mod = getattr(torch_mod, "amp", None)
    autocast_fn = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
    device_type = _resolve_device_type(valid_hidden)

    def _chunk_weighted_ce(h_c: Any, w_m: Any, b_m: Any, y_c: Any, tw_c: Any) -> Any:
        # Keep matmul in native weight dtype (0 GB weight copy; BF16 Tensor Cores on GPU).
        w_dtype = getattr(w_m, "dtype", None)
        h_mat = (
            h_c.to(dtype=w_dtype)
            if (w_dtype is not None and getattr(h_c, "dtype", None) != w_dtype)
            else h_c
        )
        b_mat = (
            b_m.to(dtype=w_dtype)
            if (b_m is not None and w_dtype is not None and getattr(b_m, "dtype", None) != w_dtype)
            else b_m
        )
        logits_c = f_mod.linear(h_mat, w_m, b_mat)

        # Disable AMP autocast so softmax / log-sum-exp / cross-entropy execute in strict FP32.
        fp32_ctx = (
            autocast_fn(device_type, enabled=False)
            if callable(autocast_fn)
            else contextlib.nullcontext()
        )
        with fp32_ctx:
            logits_f32 = logits_c.float()
            ce_c = f_mod.cross_entropy(logits_f32, y_c, reduction="none")
            if tw_c is not None:
                return (ce_c * tw_c.float()).sum()
            return ce_c.sum()

    total_weighted_loss: Any = None
    total_weight: Any = None

    for start in range(0, num_valid, chunk_sz):
        end = min(start + chunk_sz, num_valid)
        h_chunk = valid_hidden[start:end]
        y_chunk = valid_labels[start:end]
        tw_chunk = valid_weights[start:end] if valid_weights is not None else None

        if use_ckpt and ckpt_fn is not None:
            if lm_head_bias is not None and tw_chunk is not None:
                chunk_sum = ckpt_fn(
                    lambda h, w, b, tw, y=y_chunk: _chunk_weighted_ce(h, w, b, y, tw),
                    h_chunk,
                    lm_head_weight,
                    lm_head_bias,
                    tw_chunk,
                    use_reentrant=False,
                )
            elif lm_head_bias is not None:
                chunk_sum = ckpt_fn(
                    lambda h, w, b, y=y_chunk: _chunk_weighted_ce(h, w, b, y, None),
                    h_chunk,
                    lm_head_weight,
                    lm_head_bias,
                    use_reentrant=False,
                )
            elif tw_chunk is not None:
                chunk_sum = ckpt_fn(
                    lambda h, w, tw, y=y_chunk: _chunk_weighted_ce(h, w, None, y, tw),
                    h_chunk,
                    lm_head_weight,
                    tw_chunk,
                    use_reentrant=False,
                )
            else:
                chunk_sum = ckpt_fn(
                    lambda h, w, y=y_chunk: _chunk_weighted_ce(h, w, None, y, None),
                    h_chunk,
                    lm_head_weight,
                    use_reentrant=False,
                )
        else:
            chunk_sum = _chunk_weighted_ce(h_chunk, lm_head_weight, lm_head_bias, y_chunk, tw_chunk)

        chunk_w = (
            tw_chunk.sum()
            if tw_chunk is not None
            else torch_mod.tensor(
                float(end - start),
                device=getattr(chunk_sum, "device", None),
                dtype=torch_mod.float32,
            )
        )
        total_weighted_loss = (
            chunk_sum if total_weighted_loss is None else (total_weighted_loss + chunk_sum)
        )
        total_weight = chunk_w if total_weight is None else (total_weight + chunk_w)

    if total_weighted_loss is None or total_weight is None:
        return _zero_loss()

    weight_scalar = float(total_weight.detach().item())
    if weight_scalar <= 0.0:
        return _zero_loss()

    return total_weighted_loss / total_weight


def build_audio_projector(
    encoder_dim: int = 1280,
    projector_hidden_dim: int = 2048,
    llm_hidden_size: int = 2560,
    downsample_factor: int = 4,
) -> Any:
    """Build a strided Conv1d + 2-layer GELU MLP audio projector ``nn.Module``.

    Architecture (for ``downsample_factor=4``, i.e. 50 Hz -> 12.5 Hz):
        ``Conv1d(encoder_dim, encoder_dim, k=3, s=2, p=1)`` -> ``GELU`` ->
        ``Conv1d(encoder_dim, encoder_dim, k=3, s=2, p=1)`` -> ``GELU`` ->
        ``LayerNorm(encoder_dim)`` -> ``Linear(encoder_dim, projector_hidden_dim)`` ->
        ``GELU`` -> ``Linear(projector_hidden_dim, llm_hidden_size)`` ->
        ``LayerNorm(llm_hidden_size)``

    When ``encoder_lengths`` is supplied to ``forward(...)``, padded tail frames are
    zero-masked BEFORE and AFTER every ``Conv1d + GELU`` stage using exact intermediate
    lengths ``(L - 1) // 2 + 1`` so non-zero Conv1d biases never leak across batch
    padding boundaries.
    """
    enc_dim = _require_strict_int(encoder_dim, "encoder_dim", min_value=1)
    hidden_dim = _require_strict_int(projector_hidden_dim, "projector_hidden_dim", min_value=1)
    out_dim = _require_strict_int(llm_hidden_size, "llm_hidden_size", min_value=1)
    df = _validate_power_of_two(downsample_factor, "downsample_factor")
    num_conv_stages = int(round(math.log2(df)))

    nn_mod = _lazy_import("torch.nn")

    def _mask_bct(x_bct: Any, lengths: Sequence[int]) -> Any:
        t_cur = int(x_bct.shape[2])
        if min(lengths) >= t_cur:
            return x_bct
        torch_mod = _lazy_import("torch")
        mask_rows = [[1.0] * min(ln, t_cur) + [0.0] * max(0, t_cur - ln) for ln in lengths]
        # Shape (B, 1, T) via transpose of (B, T, 1) for universal broadcast compatibility.
        mask_bt1 = torch_mod.tensor(
            mask_rows,
            device=getattr(x_bct, "device", None),
            dtype=getattr(x_bct, "dtype", torch_mod.float32),
        ).unsqueeze(-1)
        return (x_bct.transpose(1, 2) * mask_bt1).transpose(1, 2)

    class AudioProjector(nn_mod.Module):
        """Temporal downsampling Conv1d + MLP adapter from audio encoder to LLM space."""

        def __init__(self) -> None:
            super().__init__()
            self.encoder_dim = enc_dim
            self.projector_hidden_dim = hidden_dim
            self.llm_hidden_size = out_dim
            self.downsample_factor = df

            conv_blocks: list[Any] = []
            for _ in range(num_conv_stages):
                conv_blocks.append(
                    nn_mod.Conv1d(enc_dim, enc_dim, kernel_size=3, stride=2, padding=1)
                )
                conv_blocks.append(nn_mod.GELU())
            self.conv_layers = nn_mod.Sequential(*conv_blocks)
            self.pre_norm = nn_mod.LayerNorm(enc_dim)
            self.fc1 = nn_mod.Linear(enc_dim, hidden_dim)
            self.act = nn_mod.GELU()
            self.fc2 = nn_mod.Linear(hidden_dim, out_dim)
            self.post_norm = nn_mod.LayerNorm(out_dim)

        def compute_output_length(self, encoder_lengths: Any) -> Any:
            return compute_projected_length(
                encoder_lengths, downsample_factor=self.downsample_factor
            )

        def forward(
            self,
            encoder_hidden_states: Any,
            encoder_lengths: Any | None = None,
        ) -> Any:
            x = encoder_hidden_states
            if num_conv_stages > 0:
                x = x.transpose(1, 2)
                if encoder_lengths is not None:
                    t_in = int(x.shape[2])
                    cur_lens = [max(0, min(t_in, ln)) for ln in _to_int_list(encoder_lengths)]
                    x = _mask_bct(x, cur_lens)
                    layers_seq = list(self.conv_layers)
                    for stage_idx in range(num_conv_stages):
                        conv_layer = layers_seq[stage_idx * 2]
                        act_layer = layers_seq[stage_idx * 2 + 1]
                        x = act_layer(conv_layer(x))
                        cur_lens = [0 if ln == 0 else ((ln - 1) // 2 + 1) for ln in cur_lens]
                        x = _mask_bct(x, cur_lens)
                else:
                    x = self.conv_layers(x)
                x = x.transpose(1, 2)
            x = self.pre_norm(x)
            x = self.fc1(x)
            x = self.act(x)
            x = self.fc2(x)
            return self.post_norm(x)

    return AudioProjector()


def _is_ignored_non_text_key(key: str) -> bool:
    return any(key.startswith(prefix) for prefix in _NON_TEXT_KEY_PREFIXES)


def _remap_language_model_state_dict(
    state_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Strip vision/MTP weights and remap multimodal language-model prefixes to ``model.*``."""
    remapped: dict[str, Any] = {}
    for key, tensor in state_dict.items():
        if _is_ignored_non_text_key(key):
            continue
        if key.startswith("model.language_model.lm_head."):
            new_key = "lm_head." + key[len("model.language_model.lm_head.") :]
        elif key.startswith("model.language_model.model."):
            new_key = "model." + key[len("model.language_model.model.") :]
        elif key.startswith("model.language_model."):
            new_key = "model." + key[len("model.language_model.") :]
        elif key.startswith("language_model.lm_head."):
            new_key = "lm_head." + key[len("language_model.lm_head.") :]
        elif key.startswith("language_model.model."):
            new_key = "model." + key[len("language_model.model.") :]
        elif key.startswith("language_model."):
            new_key = "model." + key[len("language_model.") :]
        else:
            new_key = key
        remapped[new_key] = tensor
    return remapped


def _resolve_safe_shard_path(
    shard_dir: Path,
    shard_name: str,
    *,
    allow_hf_cache_symlinks: bool = False,
) -> Path:
    """Validate safetensors shard path stays within ``shard_dir`` (or HF cache ``blobs/``)."""
    if not isinstance(shard_name, str) or not shard_name.strip():
        raise ValueError(f"Invalid empty safetensors shard name: {shard_name!r}.")
    if "\x00" in shard_name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in shard_name):
        raise ValueError(f"Shard name contains control characters: {shard_name!r}.")
    if (
        Path(shard_name).is_absolute()
        or shard_name.startswith(("/", "\\"))
        or bool(PureWindowsPath(shard_name).drive)
    ):
        raise ValueError(
            f"Shard name must be a relative path without drive prefix, got: {shard_name!r}."
        )
    if ".." in PurePosixPath(shard_name).parts or ".." in PureWindowsPath(shard_name).parts:
        raise ValueError(f"Shard name must not contain '..' path traversal: {shard_name!r}.")

    root_resolved = shard_dir.resolve(strict=True)
    candidate = shard_dir / shard_name

    if candidate.is_symlink():
        if not allow_hf_cache_symlinks:
            raise ValueError(f"Refusing to open symlinked shard file: {candidate}")
        resolved = candidate.resolve(strict=True)
        in_snapshot = resolved.is_relative_to(root_resolved)
        in_hf_blobs = False
        if root_resolved.parent.name == "snapshots":
            blobs_dir = root_resolved.parent.parent / "blobs"
            if blobs_dir.is_dir() and not blobs_dir.is_symlink():
                in_hf_blobs = resolved.is_relative_to(blobs_dir.resolve(strict=True))
        if not (in_snapshot or in_hf_blobs):
            raise ValueError(
                f"Symlinked HF cache shard '{shard_name}' escapes snapshot/blobs roots: {resolved}."
            )
        return resolved

    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Shard path '{shard_name}' escapes checkpoint directory '{shard_dir}'.")
    return resolved


def _load_remapped_text_weights_from_safetensors(
    repo_or_dir: str,
    *,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Read only non-vision/non-MTP text weights from local or HF-cached safetensors shards."""
    st_mod = _lazy_import("safetensors")
    repo_path = Path(repo_or_dir)
    from_hf_cache = not repo_path.is_dir()

    if not from_hf_cache:
        shard_dir = repo_path
    else:
        hf_hub = _lazy_import("huggingface_hub")
        shard_dir = Path(
            hf_hub.snapshot_download(
                repo_id=repo_or_dir,
                allow_patterns=["*.safetensors", "*.safetensors.index.json"],
                local_files_only=local_files_only,
            )
        )

    index_file = shard_dir / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map: Mapping[str, str] = index_data.get("weight_map", {})
        shard_to_keys: dict[str, list[str]] = {}
        for key, shard_name in weight_map.items():
            if _is_ignored_non_text_key(key):
                continue
            shard_to_keys.setdefault(shard_name, []).append(key)
        raw_state: dict[str, Any] = {}
        for shard_name, keys in shard_to_keys.items():
            safe_shard = _resolve_safe_shard_path(
                shard_dir,
                shard_name,
                allow_hf_cache_symlinks=from_hf_cache,
            )
            with st_mod.safe_open(str(safe_shard), framework="pt", device="cpu") as fh:
                for key in keys:
                    raw_state[key] = fh.get_tensor(key)
        return _remap_language_model_state_dict(raw_state)

    single_file = shard_dir / "model.safetensors"
    if single_file.is_file() or single_file.is_symlink():
        safe_single = _resolve_safe_shard_path(
            shard_dir,
            "model.safetensors",
            allow_hf_cache_symlinks=from_hf_cache,
        )
        raw_state = {}
        with st_mod.safe_open(str(safe_single), framework="pt", device="cpu") as fh:
            for key in list(fh.keys()):
                if _is_ignored_non_text_key(key):
                    continue
                raw_state[key] = fh.get_tensor(key)
        return _remap_language_model_state_dict(raw_state)

    raise FileNotFoundError(
        f"No safetensors weights found in '{shard_dir}' for text-only weight remapping."
    )


def _from_pretrained_with_dtype(
    loader_cls: Any,
    source: str,
    *,
    dtype: Any = None,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    kwargs: dict[str, Any] = dict(extra_kwargs or {})
    if dtype is None:
        return loader_cls.from_pretrained(source, **kwargs)
    try:
        return loader_cls.from_pretrained(source, dtype=dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return loader_cls.from_pretrained(source, torch_dtype=dtype, **kwargs)


def _is_multimodal_qwen35_config(cfg: Any) -> bool:
    model_type = str(getattr(cfg, "model_type", "")).lower()
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or ())]
    if model_type == "qwen3_5":
        return True
    if "Qwen3_5ForConditionalGeneration" in archs:
        return True
    return hasattr(cfg, "text_config") and getattr(cfg, "text_config", None) is not None


def _verify_text_llm_loading(
    model: Any,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    *,
    tie_word_embeddings: bool,
    source: str,
) -> None:
    """Re-tie ``lm_head.weight`` when configured and fail closed on missing/unexpected keys."""
    remaining_missing = list(missing_keys)
    unexpected_non_ignored = [k for k in unexpected_keys if not _is_ignored_non_text_key(k)]

    if (
        tie_word_embeddings
        and "lm_head.weight" in remaining_missing
        and "model.embed_tokens.weight" not in remaining_missing
    ):
        tie_fn = getattr(model, "tie_weights", None)
        if callable(tie_fn):
            tie_fn()
        remaining_missing = [k for k in remaining_missing if k != "lm_head.weight"]

    if remaining_missing or unexpected_non_ignored:
        raise RuntimeError(
            f"Text-only LLM load from '{source}' failed strict weight verification: "
            f"missing_keys={remaining_missing[:10]}, "
            f"unexpected_keys={unexpected_non_ignored[:10]}."
        )


def _load_text_only_llm(
    llm_repo: str,
    *,
    strip_vision_encoder: bool = True,
    dtype: Any = None,
    attn_implementation: str | None = None,
    local_files_only: bool = False,
) -> Any:
    """Load a CausalLM backbone, stripping unused Qwen3.5 vision/MTP weights when present.

    Supports both:
      1. Native ``Qwen3_5ForCausalLM`` / ``Qwen3_5TextConfig`` in ``transformers>=5.27``
         (propagating top-level ``tie_word_embeddings``, remapping
         ``model.language_model.*`` / ``language_model.*`` when needed, re-tying
         ``lm_head.weight``, and failing closed on missing or non-ignored unexpected keys).
      2. Generic ``AutoModelForCausalLM.from_pretrained(...)`` for standard CausalLMs
         and test stubs.
    """
    transformers_mod = _lazy_import("transformers")
    common_kwargs: dict[str, Any] = {}
    if attn_implementation is not None:
        common_kwargs["attn_implementation"] = attn_implementation
    if local_files_only:
        common_kwargs["local_files_only"] = True

    cfg: Any = None
    auto_config_cls = getattr(transformers_mod, "AutoConfig", None)
    if auto_config_cls is not None:
        cfg_kwargs = {"local_files_only": True} if local_files_only else {}
        cfg = auto_config_cls.from_pretrained(llm_repo, **cfg_kwargs)

    if strip_vision_encoder and cfg is not None and _is_multimodal_qwen35_config(cfg):
        top_tie = getattr(cfg, "tie_word_embeddings", None)
        text_config = getattr(cfg, "text_config", None)
        qwen35_text_cfg_cls = getattr(transformers_mod, "Qwen3_5TextConfig", None)
        if isinstance(text_config, Mapping):
            text_cfg_dict = dict(text_config)
            if top_tie is not None and "tie_word_embeddings" not in text_cfg_dict:
                text_cfg_dict["tie_word_embeddings"] = bool(top_tie)
            if qwen35_text_cfg_cls is not None:
                text_config = qwen35_text_cfg_cls(**text_cfg_dict)
        elif text_config is not None and top_tie is not None:
            cur_tie = getattr(text_config, "tie_word_embeddings", None)
            if cur_tie is None or (bool(top_tie) and not bool(cur_tie)):
                text_config.tie_word_embeddings = bool(top_tie)

        tie_enabled = bool(
            getattr(text_config, "tie_word_embeddings", False)
            if text_config is not None
            else (top_tie if top_tie is not None else False)
        )

        qwen35_causal_cls = getattr(transformers_mod, "Qwen3_5ForCausalLM", None)
        if qwen35_causal_cls is not None:
            qwen_kwargs = dict(common_kwargs)
            if text_config is not None:
                qwen_kwargs["config"] = text_config

            loaded = _from_pretrained_with_dtype(
                qwen35_causal_cls,
                llm_repo,
                dtype=dtype,
                extra_kwargs={**qwen_kwargs, "output_loading_info": True},
            )
            if not (isinstance(loaded, tuple) and len(loaded) == 2):
                raise RuntimeError(
                    f"Qwen3_5ForCausalLM.from_pretrained('{llm_repo}', output_loading_info=True) "
                    "did not return (model, loading_info); refusing unverified weight load."
                )

            model, loading_info = loaded
            missing = list(loading_info.get("missing_keys", ()))
            unexpected = list(loading_info.get("unexpected_keys", ()))
            needs_remap = any(k.startswith("model.") for k in missing) and any(
                k.startswith(("model.language_model.", "language_model.")) for k in unexpected
            )
            if needs_remap:
                LOGGER.info(
                    "Remapping text-only weights (model.language_model.* -> model.*) "
                    "from %s and discarding vision/MTP weights.",
                    llm_repo,
                )
                remapped = _load_remapped_text_weights_from_safetensors(
                    llm_repo, local_files_only=local_files_only
                )
                incompatible = model.load_state_dict(remapped, strict=False)
                inc_missing = list(getattr(incompatible, "missing_keys", ()))
                inc_unexpected = list(getattr(incompatible, "unexpected_keys", ()))
                _verify_text_llm_loading(
                    model,
                    inc_missing,
                    inc_unexpected,
                    tie_word_embeddings=tie_enabled,
                    source=llm_repo,
                )
                if dtype is not None and hasattr(model, "to"):
                    model.to(dtype=dtype)
                return model

            _verify_text_llm_loading(
                model,
                missing,
                unexpected,
                tie_word_embeddings=tie_enabled,
                source=llm_repo,
            )
            return model

        # Fallback when Qwen3_5ForCausalLM is unavailable: try AutoModelForCausalLM,
        # stripping any residual vision attributes.
        model = _from_pretrained_with_dtype(
            transformers_mod.AutoModelForCausalLM,
            llm_repo,
            dtype=dtype,
            extra_kwargs=common_kwargs,
        )
        for vision_attr in ("visual", "vision_tower", "vision_model"):
            if hasattr(model, vision_attr):
                delattr(model, vision_attr)
        gc.collect()
        return model

    return _from_pretrained_with_dtype(
        transformers_mod.AutoModelForCausalLM,
        llm_repo,
        dtype=dtype,
        extra_kwargs=common_kwargs,
    )


def _is_standalone_whisper_encoder_dir(encoder_repo: str) -> bool:
    repo_path = Path(encoder_repo)
    cfg_file = repo_path / "config.json"
    if not (repo_path.is_dir() and cfg_file.is_file()):
        return False
    try:
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    archs = raw.get("architectures") or []
    return isinstance(archs, list) and "WhisperEncoder" in archs


def _resolve_whisper_encoder_cls(transformers_mod: Any) -> Any:
    try:
        whisper_mod = _lazy_import("transformers.models.whisper.modeling_whisper")
        cls = getattr(whisper_mod, "WhisperEncoder", None)
        if cls is not None:
            return cls
    except ImportError:
        pass
    cls = getattr(transformers_mod, "WhisperEncoder", None)
    if cls is None:
        raise ImportError(
            "Unable to import WhisperEncoder from transformers.models.whisper.modeling_whisper."
        )
    return cls


def _load_audio_encoder(
    encoder_repo: str,
    *,
    dtype: Any = None,
    local_files_only: bool = False,
) -> Any:
    """Load Whisper audio encoder only and immediately discard any Whisper decoder.

    When ``encoder_repo`` is a local directory saved directly by
    ``WhisperEncoder.save_pretrained(...)`` (``architectures`` contains
    ``"WhisperEncoder"`` with unprefixed keys), loads via ``WhisperEncoder.from_pretrained``
    and fails closed on any missing keys. When loading a full ``WhisperModel``, verifies
    no ``encoder.*`` keys are missing before extracting ``get_encoder()`` and discarding
    the decoder.
    """
    transformers_mod = _lazy_import("transformers")
    kwargs: dict[str, Any] = {"local_files_only": True} if local_files_only else {}

    if _is_standalone_whisper_encoder_dir(encoder_repo):
        whisper_enc_cls = _resolve_whisper_encoder_cls(transformers_mod)
        loaded = _from_pretrained_with_dtype(
            whisper_enc_cls,
            encoder_repo,
            dtype=dtype,
            extra_kwargs={**kwargs, "output_loading_info": True},
        )
        if isinstance(loaded, tuple) and len(loaded) == 2:
            encoder, loading_info = loaded
            missing = list(loading_info.get("missing_keys", ()))
            if missing:
                raise RuntimeError(
                    f"WhisperEncoder checkpoint '{encoder_repo}' has missing keys: {missing[:10]}."
                )
            return encoder
        return loaded

    whisper_cls = getattr(transformers_mod, "WhisperModel", None)
    if whisper_cls is not None and (
        "whisper" in encoder_repo.lower()
        or (Path(encoder_repo).is_dir() and (Path(encoder_repo) / "config.json").is_file())
    ):
        try:
            loaded_full = _from_pretrained_with_dtype(
                whisper_cls,
                encoder_repo,
                dtype=dtype,
                extra_kwargs={**kwargs, "output_loading_info": True},
            )
        except TypeError as exc:
            if "output_loading_info" not in str(exc):
                raise
            loaded_full = _from_pretrained_with_dtype(
                whisper_cls, encoder_repo, dtype=dtype, extra_kwargs=kwargs
            )
        if isinstance(loaded_full, tuple) and len(loaded_full) == 2:
            full_model, loading_info = loaded_full
            enc_missing = [
                k
                for k in loading_info.get("missing_keys", ())
                if k.startswith(("encoder.", "model.encoder."))
            ]
            if enc_missing:
                raise RuntimeError(
                    f"WhisperModel checkpoint '{encoder_repo}' has missing encoder keys: "
                    f"{enc_missing[:10]}."
                )
        else:
            full_model = loaded_full
    else:
        full_model = _from_pretrained_with_dtype(
            transformers_mod.AutoModel, encoder_repo, dtype=dtype, extra_kwargs=kwargs
        )

    if hasattr(full_model, "get_encoder"):
        encoder = full_model.get_encoder()
    elif hasattr(full_model, "encoder"):
        encoder = full_model.encoder
    else:
        encoder = full_model

    # Drop the full model (including the Whisper decoder) so only the ~0.64B encoder stays alive.
    if encoder is not full_model:
        del full_model
        gc.collect()
    return encoder


def _inject_prompt_context(prompt_template: str, context: str) -> str:
    """Optionally inject domain/hotword context into the SALM prompt template."""
    cleaned = context.strip()
    if not cleaned:
        return prompt_template
    end_marker = "<|im_end|>"  # noqa: S105
    if end_marker in prompt_template:
        return prompt_template.replace(
            end_marker,
            f"\nContext: {cleaned}{end_marker}",
            1,
        )
    return f"Context: {cleaned}\n{prompt_template}"


def _resample_waveform_1d(waveform: Any, src_sr: int, dst_sr: int) -> Any:
    """Linearly resample a 1D waveform sequence/array to ``dst_sr``."""
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got src_sr={src_sr}, dst_sr={dst_sr}.")
    n = len(waveform)
    if src_sr == dst_sr or n == 0:
        return waveform
    dst_len = max(1, int(round(n * (float(dst_sr) / float(src_sr)))))
    try:
        np_mod = _lazy_import("numpy")
        arr = np_mod.asarray(waveform, dtype=np_mod.float32)
        if len(arr) == 1:
            return np_mod.full(dst_len, float(arr[0]), dtype=np_mod.float32)
        src_x = np_mod.linspace(0.0, float(len(arr) - 1), num=len(arr))
        dst_x = np_mod.linspace(0.0, float(len(arr) - 1), num=dst_len)
        return np_mod.interp(dst_x, src_x, arr).astype(np_mod.float32)
    except ImportError:
        if n == 1:
            return [float(waveform[0])] * dst_len
        scale = float(n - 1) / float(max(1, dst_len - 1))
        out: list[float] = []
        for idx in range(dst_len):
            pos = idx * scale
            lo = int(math.floor(pos))
            hi = min(n - 1, lo + 1)
            frac = pos - lo
            out.append(float(waveform[lo]) * (1.0 - frac) + float(waveform[hi]) * frac)
        return out


def _atomic_swap_directory(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace ``target_dir`` with ``staging_dir`` across POSIX & Windows."""
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            backup_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{target_dir.name}.bak-",
                    dir=str(target_dir.parent),
                )
            )
            # Remove the empty placeholder so rename succeeds on Windows & POSIX.
            backup_dir.rmdir()
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            with contextlib.suppress(OSError):
                backup_dir.rename(target_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _extract_hidden_state(model_output: Any) -> Any:
    if hasattr(model_output, "last_hidden_state"):
        return model_output.last_hidden_state
    if isinstance(model_output, (tuple, list)) and len(model_output) > 0:
        return model_output[0]
    return model_output


def _to_int_list(values: Any) -> list[int]:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    raw = values.tolist() if hasattr(values, "tolist") else list(values)
    return [int(v) for v in raw]


def _effective_unpadded_length(row_ids: Sequence[int], ignore_index: int) -> int:
    """Return length up to and including the last non-ignored position (strips trailing pads)."""
    last_valid = -1
    for idx, tok_id in enumerate(row_ids):
        if int(tok_id) != ignore_index:
            last_valid = idx
    return last_valid + 1


class QuraqSALMRuntime:
    """Runtime container for Quraq SALM (audio encoder + 4x projector + text-only LLM).

    Provides memory-safe training loss computation via ``forward_loss`` (using
    ``compute_chunked_cs_cross_entropy`` without materializing full 264k logits),
    left-padded batched inference via ``generate_batch``, DDP-compatible ``nn.Module``
    wrapping via ``as_nn_module``, and atomic ``save_pretrained`` / ``from_pretrained``.
    """

    def __init__(
        self,
        *,
        encoder: Any,
        projector: Any,
        llm: Any,
        tokenizer: Any,
        feature_extractor: Any,
        config: QuraqSALMConfig,
    ) -> None:
        config.validate()
        self.encoder = encoder
        self.projector = projector
        self.llm = llm
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.config = config
        self._nn_wrapper: Any = None

    @classmethod
    def from_config(
        cls,
        config: QuraqSALMConfig,
        *,
        device: str | Any = "cpu",
        dtype: Any = None,
        attn_implementation: str | None = None,
        local_files_only: bool = False,
    ) -> QuraqSALMRuntime:
        """Instantiate a fresh ``QuraqSALMRuntime`` from pretrained encoder + LLM repos."""
        config.validate()
        transformers_mod = _lazy_import("transformers")
        tok_kwargs = {"local_files_only": True} if local_files_only else {}

        tokenizer = transformers_mod.AutoTokenizer.from_pretrained(config.llm_repo, **tok_kwargs)
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(
            tokenizer, "eos_token", None
        ):
            tokenizer.pad_token = tokenizer.eos_token

        feat_cls = getattr(
            transformers_mod,
            "WhisperFeatureExtractor",
            getattr(transformers_mod, "AutoFeatureExtractor", None),
        )
        if feat_cls is None:
            raise ImportError("transformers does not expose WhisperFeatureExtractor.")
        feature_extractor = feat_cls.from_pretrained(config.encoder_repo, **tok_kwargs)

        encoder = _load_audio_encoder(
            config.encoder_repo, dtype=dtype, local_files_only=local_files_only
        )
        llm = _load_text_only_llm(
            config.llm_repo,
            strip_vision_encoder=config.strip_vision_encoder,
            dtype=dtype,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only,
        )
        projector = build_audio_projector(
            encoder_dim=config.encoder_dim,
            projector_hidden_dim=config.projector_hidden_dim,
            llm_hidden_size=config.llm_hidden_size,
            downsample_factor=config.downsample_factor,
        )

        runtime = cls(
            encoder=encoder,
            projector=projector,
            llm=llm,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            config=config,
        )
        runtime.to(device=device, dtype=dtype)
        return runtime

    def _get_base_causal_lm(self) -> Any:
        get_base = getattr(self.llm, "get_base_model", None)
        if callable(get_base):
            return get_base()
        return self.llm

    def _get_lm_backbone(self) -> Any | None:
        base_lm = self._get_base_causal_lm()
        for attr in ("model", "transformer", "decoder"):
            candidate = getattr(base_lm, attr, None)
            if candidate is not None and callable(candidate):
                return candidate
        return None

    def _get_input_embeddings(self) -> Any:
        for owner in (self.llm, self._get_base_causal_lm()):
            getter = getattr(owner, "get_input_embeddings", None)
            if callable(getter):
                emb = getter()
                if emb is not None:
                    return emb
        backbone = self._get_lm_backbone()
        if backbone is not None and hasattr(backbone, "embed_tokens"):
            return backbone.embed_tokens
        raise AttributeError("LLM backbone does not expose input embeddings.")

    def _get_lm_head(self) -> Any:
        for owner in (self.llm, self._get_base_causal_lm()):
            getter = getattr(owner, "get_output_embeddings", None)
            if callable(getter):
                head = getter()
                if head is not None:
                    return head
            head = getattr(owner, "lm_head", None)
            if head is not None:
                return head
        raise AttributeError("LLM backbone does not expose lm_head / output embeddings.")

    def _safe_pad_token_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if isinstance(pad_id, int) and pad_id >= 0:
            return pad_id
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int) and eos_id >= 0:
            return eos_id
        return 0

    def _infer_module_device_and_dtype(self, module: Any) -> tuple[Any, Any]:
        params_fn = getattr(module, "parameters", None)
        if callable(params_fn):
            for param in params_fn():
                return getattr(param, "device", None), getattr(param, "dtype", None)
        return None, None

    def to(self, device: Any = None, dtype: Any = None) -> QuraqSALMRuntime:
        """Move encoder, projector, and LLM to ``device`` and optional ``dtype``."""
        for sub in (self.encoder, self.projector, self.llm):
            to_fn = getattr(sub, "to", None)
            if not callable(to_fn):
                continue
            if device is not None and dtype is not None:
                to_fn(device=device, dtype=dtype)
            elif device is not None:
                to_fn(device)
            elif dtype is not None:
                to_fn(dtype=dtype)
        return self

    def train(self, mode: bool = True) -> QuraqSALMRuntime:
        for sub in (self.encoder, self.projector, self.llm):
            train_fn = getattr(sub, "train", None)
            if callable(train_fn):
                train_fn(mode)
        return self

    def eval(self) -> QuraqSALMRuntime:
        return self.train(False)

    def named_parameters(self) -> list[tuple[str, Any]]:
        """Yield prefixed ``(name, param)`` across encoder, projector, and llm."""
        params: list[tuple[str, Any]] = []
        for prefix, sub in (
            ("encoder", self.encoder),
            ("projector", self.projector),
            ("llm", self.llm),
        ):
            named_fn = getattr(sub, "named_parameters", None)
            if callable(named_fn):
                for name, param in named_fn():
                    params.append((f"{prefix}.{name}", param))
        return params

    def parameters(self) -> list[Any]:
        return [param for _, param in self.named_parameters()]

    def as_nn_module(self) -> Any:
        """Return a DDP-compatible ``nn.Module`` wrapping encoder, projector, and LLM."""
        if self._nn_wrapper is not None:
            return self._nn_wrapper

        nn_mod = _lazy_import("torch.nn")
        runtime_ref = self

        class _QuraqSALMModule(nn_mod.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = runtime_ref.encoder
                self.projector = runtime_ref.projector
                self.llm = runtime_ref.llm

            def forward(
                self,
                input_features: Any,
                audio_lengths: Any,
                prompt_ids: Any,
                target_ids: Any,
                target_weights: Any | None = None,
            ) -> Any:
                return runtime_ref.forward_loss(
                    input_features=input_features,
                    audio_lengths=audio_lengths,
                    prompt_ids=prompt_ids,
                    target_ids=target_ids,
                    target_weights=target_weights,
                )

        self._nn_wrapper = _QuraqSALMModule()
        return self._nn_wrapper

    def _encode_and_project_audio(
        self,
        input_features: Any,
        audio_lengths: Any,
    ) -> tuple[Any, list[int]]:
        """Run audio encoder, trim padded 30s tail frames, and project with per-stage masking."""
        torch_mod = _lazy_import("torch")

        _, enc_dtype = self._infer_module_device_and_dtype(self.encoder)
        if (
            enc_dtype is not None
            and hasattr(input_features, "to")
            and getattr(input_features, "dtype", None) != enc_dtype
        ):
            input_features = input_features.to(dtype=enc_dtype)

        enc_out = self.encoder(input_features)
        enc_hidden = _extract_hidden_state(enc_out)
        batch_size = int(enc_hidden.shape[0])
        enc_seq_len = int(enc_hidden.shape[1])

        raw_lens = _to_int_list(audio_lengths)
        if len(raw_lens) != batch_size:
            raise ValueError(
                f"audio_lengths length ({len(raw_lens)}) does not match batch size ({batch_size})."
            )
        clamped_lens = [max(1, min(enc_seq_len, ln)) for ln in raw_lens]
        max_enc_frames = max(clamped_lens)

        # Trim Whisper's 30s padded 1500 frames down to actual batch max BEFORE projection.
        if max_enc_frames < enc_seq_len:
            enc_hidden = enc_hidden[:, :max_enc_frames, :]

        # Zero-mask individual shorter samples beyond their actual frame count before Conv1d.
        if min(clamped_lens) < max_enc_frames:
            mask_rows = [[1.0] * ln + [0.0] * (max_enc_frames - ln) for ln in clamped_lens]
            enc_mask = torch_mod.tensor(
                mask_rows,
                device=getattr(enc_hidden, "device", None),
                dtype=getattr(enc_hidden, "dtype", torch_mod.float32),
            ).unsqueeze(-1)
            enc_hidden = enc_hidden * enc_mask

        _, proj_dtype = self._infer_module_device_and_dtype(self.projector)
        if proj_dtype is not None and getattr(enc_hidden, "dtype", None) != proj_dtype:
            enc_hidden = enc_hidden.to(dtype=proj_dtype)

        try:
            audio_embeds = self.projector(enc_hidden, encoder_lengths=clamped_lens)
        except TypeError as exc:
            if "encoder_lengths" not in str(exc):
                raise
            audio_embeds = self.projector(enc_hidden)

        proj_max_len = int(audio_embeds.shape[1])
        proj_lens = [
            min(
                proj_max_len,
                int(compute_projected_length(ln, downsample_factor=self.config.downsample_factor)),
            )
            for ln in clamped_lens
        ]
        return audio_embeds, proj_lens

    def forward_loss(
        self,
        input_features: Any,
        audio_lengths: Any,
        prompt_ids: Any,
        target_ids: Any,
        target_weights: Any | None = None,
    ) -> Any:
        """Compute chunked CS-weighted causal LM loss for a multimodal audio+text batch.

        1. Encodes ``input_features`` through ``self.encoder`` and trims padded Whisper
           30s frames down to ``max(audio_lengths)`` before applying ``self.projector``
           (with per-Conv1d-stage tail masking).
        2. Contiguously packs ``[audio_embeds_i, prompt_embeds_i, target_embeds_i]`` per
           sample and right-pads the batch, masking audio + prompt + pad tokens with
           ``IGNORE_INDEX`` (``-100``).
        3. Runs the LLM transformer backbone WITHOUT calling ``lm_head`` on the full
           sequence and passes final hidden states to ``compute_chunked_cs_cross_entropy``.
        """
        torch_mod = _lazy_import("torch")

        audio_embeds, proj_lens = self._encode_and_project_audio(input_features, audio_lengths)
        batch_size = int(audio_embeds.shape[0])
        hidden_dim = int(audio_embeds.shape[2])
        device = getattr(audio_embeds, "device", None)

        embed_tokens = self._get_input_embeddings()
        pad_id = self._safe_pad_token_id()

        # Normalize prompt_ids to 2D (B, T_prm).
        if len(prompt_ids.shape) == 1:
            prompt_ids_2d = prompt_ids.unsqueeze(0).expand(batch_size, -1)
        elif len(prompt_ids.shape) == 2:
            if int(prompt_ids.shape[0]) != batch_size:
                raise ValueError(
                    f"prompt_ids batch size ({int(prompt_ids.shape[0])}) != {batch_size}."
                )
            prompt_ids_2d = prompt_ids
        else:
            raise ValueError(f"prompt_ids must be 1D or 2D, got shape {tuple(prompt_ids.shape)}.")

        if len(target_ids.shape) != 2 or int(target_ids.shape[0]) != batch_size:
            raise ValueError(
                f"target_ids must have shape ({batch_size}, T_tgt), got {tuple(target_ids.shape)}."
            )
        if target_weights is not None and tuple(target_weights.shape) != tuple(target_ids.shape):
            raise ValueError(
                f"target_weights shape {tuple(target_weights.shape)} must match "
                f"target_ids shape {tuple(target_ids.shape)}."
            )

        # Replace IGNORE_INDEX with safe pad_id prior to nn.Embedding lookup.
        safe_prompt_ids = torch_mod.where(
            prompt_ids_2d != IGNORE_INDEX,
            prompt_ids_2d,
            torch_mod.full_like(prompt_ids_2d, pad_id),
        )
        safe_target_ids = torch_mod.where(
            target_ids != IGNORE_INDEX,
            target_ids,
            torch_mod.full_like(target_ids, pad_id),
        )

        prompt_embeds = embed_tokens(safe_prompt_ids)
        target_embeds = embed_tokens(safe_target_ids)
        emb_dtype = getattr(prompt_embeds, "dtype", getattr(audio_embeds, "dtype", None))
        if emb_dtype is not None and getattr(audio_embeds, "dtype", None) != emb_dtype:
            audio_embeds = audio_embeds.to(dtype=emb_dtype)
        if emb_dtype is not None and getattr(target_embeds, "dtype", None) != emb_dtype:
            target_embeds = target_embeds.to(dtype=emb_dtype)

        prompt_rows = [_to_int_list(prompt_ids_2d[i]) for i in range(batch_size)]
        target_rows = [_to_int_list(target_ids[i]) for i in range(batch_size)]
        weight_rows: list[list[float]] | None = None
        if target_weights is not None:
            raw_w = target_weights.detach().cpu().tolist()
            weight_rows = [[float(x) for x in row] for row in raw_w]

        sample_embeds: list[Any] = []
        sample_labels: list[list[int]] = []
        sample_weights: list[list[float]] | None = [] if target_weights is not None else None
        sample_lengths: list[int] = []

        for idx in range(batch_size):
            aud_len = proj_lens[idx]
            prm_len = _effective_unpadded_length(prompt_rows[idx], IGNORE_INDEX)
            tgt_len = _effective_unpadded_length(target_rows[idx], IGNORE_INDEX)

            parts: list[Any] = [audio_embeds[idx, :aud_len, :]]
            if prm_len > 0:
                parts.append(prompt_embeds[idx, :prm_len, :])
            if tgt_len > 0:
                parts.append(target_embeds[idx, :tgt_len, :])
            seq_emb = torch_mod.cat(parts, dim=0)
            sample_embeds.append(seq_emb)

            prefix_len = aud_len + prm_len
            seq_lbl = [IGNORE_INDEX] * prefix_len + target_rows[idx][:tgt_len]
            sample_labels.append(seq_lbl)
            sample_lengths.append(prefix_len + tgt_len)

            if sample_weights is not None and weight_rows is not None:
                sample_weights.append([0.0] * prefix_len + weight_rows[idx][:tgt_len])

        max_total_len = max(sample_lengths) if sample_lengths else 1
        padded_embeds: list[Any] = []
        padded_mask: list[list[int]] = []
        padded_labels: list[list[int]] = []
        padded_weights: list[list[float]] | None = [] if sample_weights is not None else None

        for idx in range(batch_size):
            cur_len = sample_lengths[idx]
            pad_len = max_total_len - cur_len
            if pad_len > 0:
                pad_zeros = torch_mod.zeros((pad_len, hidden_dim), device=device, dtype=emb_dtype)
                padded_embeds.append(torch_mod.cat([sample_embeds[idx], pad_zeros], dim=0))
            else:
                padded_embeds.append(sample_embeds[idx])

            padded_mask.append([1] * cur_len + [0] * pad_len)
            padded_labels.append(sample_labels[idx] + [IGNORE_INDEX] * pad_len)
            if padded_weights is not None and sample_weights is not None:
                padded_weights.append(sample_weights[idx] + [0.0] * pad_len)

        inputs_embeds = torch_mod.stack(padded_embeds, dim=0)
        attention_mask = torch_mod.tensor(padded_mask, device=device, dtype=torch_mod.long)
        labels_tensor = torch_mod.tensor(padded_labels, device=device, dtype=torch_mod.long)
        weights_tensor = (
            torch_mod.tensor(padded_weights, device=device, dtype=torch_mod.float32)
            if padded_weights is not None
            else None
        )

        # Run LLM transformer backbone directly (never materializing full V=264,192 logits).
        backbone = self._get_lm_backbone()
        if backbone is not None:
            backbone_out = backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
            hidden_states = _extract_hidden_state(backbone_out)
        else:
            llm_out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
            )
            hidden_states = llm_out.hidden_states[-1]

        lm_head = self._get_lm_head()
        lm_head_weight = lm_head.weight
        lm_head_bias = getattr(lm_head, "bias", None)

        return compute_chunked_cs_cross_entropy(
            hidden_states=hidden_states,
            lm_head_weight=lm_head_weight,
            lm_head_bias=lm_head_bias,
            labels=labels_tensor,
            token_weights=weights_tensor,
            chunk_size=self.config.chunked_ce_chunk_size,
            ignore_index=IGNORE_INDEX,
        )

    def _generate_batch_windows(
        self,
        wavs: list[Any],
        *,
        max_new_tokens: int,
        context: str,
        torch_mod: Any,
    ) -> list[str]:
        audio_lengths = [
            compute_whisper_encoder_frames(len(wav), sample_rate=TARGET_SAMPLE_RATE_HZ)
            for wav in wavs
        ]

        feat_out = self.feature_extractor(
            wavs,
            sampling_rate=TARGET_SAMPLE_RATE_HZ,
            return_tensors="pt",
        )
        input_features = (
            feat_out["input_features"] if isinstance(feat_out, Mapping) else feat_out.input_features
        )

        enc_device, enc_dtype = self._infer_module_device_and_dtype(self.encoder)
        if hasattr(input_features, "to"):
            to_kwargs: dict[str, Any] = {}
            if enc_device is not None:
                to_kwargs["device"] = enc_device
            if enc_dtype is not None:
                to_kwargs["dtype"] = enc_dtype
            if to_kwargs:
                input_features = input_features.to(**to_kwargs)

        prompt_text = _inject_prompt_context(self.config.prompt_template, context)
        prompt_token_ids = list(self.tokenizer.encode(prompt_text, add_special_tokens=False))
        if not prompt_token_ids:
            raise ValueError("Prompt template encoded to 0 tokens.")

        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            audio_embeds, proj_lens = self._encode_and_project_audio(input_features, audio_lengths)
            batch_size = int(audio_embeds.shape[0])
            hidden_dim = int(audio_embeds.shape[2])
            device = getattr(audio_embeds, "device", None)

            embed_tokens = self._get_input_embeddings()
            prompt_tensor = torch_mod.tensor(
                [prompt_token_ids], device=device, dtype=torch_mod.long
            )
            prompt_embeds = embed_tokens(prompt_tensor)[0]  # (T_prm, H)
            emb_dtype = getattr(prompt_embeds, "dtype", getattr(audio_embeds, "dtype", None))
            if emb_dtype is not None and getattr(audio_embeds, "dtype", None) != emb_dtype:
                audio_embeds = audio_embeds.to(dtype=emb_dtype)

            # Left-pad [audio_embeds_i, prompt_embeds] so every sample's final position is
            # the generation boundary (<|im_start|>assistant\n) for autoregressive decoding.
            prefix_seqs: list[Any] = []
            prefix_lens: list[int] = []
            for idx in range(batch_size):
                aud_len = proj_lens[idx]
                seq = torch_mod.cat([audio_embeds[idx, :aud_len, :], prompt_embeds], dim=0)
                prefix_seqs.append(seq)
                prefix_lens.append(aud_len + len(prompt_token_ids))

            max_prefix_len = max(prefix_lens)
            left_padded_embeds: list[Any] = []
            left_padded_mask: list[list[int]] = []
            for idx in range(batch_size):
                cur_len = prefix_lens[idx]
                pad_left = max_prefix_len - cur_len
                if pad_left > 0:
                    pad_zeros = torch_mod.zeros(
                        (pad_left, hidden_dim), device=device, dtype=emb_dtype
                    )
                    left_padded_embeds.append(torch_mod.cat([pad_zeros, prefix_seqs[idx]], dim=0))
                else:
                    left_padded_embeds.append(prefix_seqs[idx])
                left_padded_mask.append([0] * pad_left + [1] * cur_len)

            inputs_embeds = torch_mod.stack(left_padded_embeds, dim=0)
            attention_mask = torch_mod.tensor(left_padded_mask, device=device, dtype=torch_mod.long)

            gen_kwargs: dict[str, Any] = {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
            }
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = eos_id
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id

            generated_ids = self.llm.generate(**gen_kwargs)

        if hasattr(generated_ids, "detach"):
            generated_ids = generated_ids.detach()
        if hasattr(generated_ids, "cpu"):
            generated_ids = generated_ids.cpu()
        rows = generated_ids.tolist() if hasattr(generated_ids, "tolist") else list(generated_ids)

        decoded: list[str] = []
        eos_int = eos_id if isinstance(eos_id, int) else None
        for row in rows:
            tok_seq = [int(t) for t in row]
            if eos_int is not None and eos_int in tok_seq:
                tok_seq = tok_seq[: tok_seq.index(eos_int)]
            text = str(self.tokenizer.decode(tok_seq, skip_special_tokens=True)).strip()
            decoded.append(text)
        return decoded

    def generate_batch(
        self,
        waveforms_16k: Sequence[Any],
        sample_rate: int = TARGET_SAMPLE_RATE_HZ,
        max_new_tokens: int = 256,
        context: str = "",
    ) -> list[str]:
        """Run left-padded batched greedy transcription on 16 kHz mono waveforms.

        Waveforms exceeding Whisper's 30 s single-window limit (``480,000`` samples at
        16 kHz) are automatically chunked into ``<= 28 s`` windows (``448,000`` samples)
        with a warning and joined in order rather than silently truncated.
        """
        sr = _require_strict_int(sample_rate, "sample_rate", min_value=1)
        max_new = _require_strict_int(max_new_tokens, "max_new_tokens", min_value=1)
        if not isinstance(context, str):
            raise ValueError(f"context must be a string, got {type(context).__name__}.")
        if len(waveforms_16k) == 0:
            return []

        torch_mod = _lazy_import("torch")

        wavs: list[Any] = [
            _resample_waveform_1d(wav, sr, TARGET_SAMPLE_RATE_HZ) for wav in waveforms_16k
        ]
        max_single_samples = 30 * TARGET_SAMPLE_RATE_HZ
        chunk_window_samples = 28 * TARGET_SAMPLE_RATE_HZ

        if not any(len(wav) > max_single_samples for wav in wavs):
            return self._generate_batch_windows(
                wavs,
                max_new_tokens=max_new,
                context=context,
                torch_mod=torch_mod,
            )

        long_count = sum(1 for wav in wavs if len(wav) > max_single_samples)
        LOGGER.warning(
            "QuraqSALMRuntime.generate_batch received %d waveform(s) exceeding 30s "
            "(%d samples at %d Hz); chunking into <=28s windows to prevent Whisper truncation.",
            long_count,
            max_single_samples,
            TARGET_SAMPLE_RATE_HZ,
        )

        flat_windows: list[Any] = []
        utt_window_slices: list[tuple[int, int]] = []
        for wav in wavs:
            start_idx = len(flat_windows)
            n_samples = len(wav)
            if n_samples <= max_single_samples:
                flat_windows.append(wav)
            else:
                pos = 0
                while pos < n_samples:
                    if n_samples - pos <= max_single_samples:
                        flat_windows.append(wav[pos:])
                        break
                    flat_windows.append(wav[pos : pos + chunk_window_samples])
                    pos += chunk_window_samples
            utt_window_slices.append((start_idx, len(flat_windows)))

        # Bound window micro-batch size to max(1, len(wavs)) to prevent KV-cache OOM.
        max_win_batch = max(1, len(wavs))
        window_texts: list[str] = []
        for batch_start in range(0, len(flat_windows), max_win_batch):
            win_batch = flat_windows[batch_start : batch_start + max_win_batch]
            window_texts.extend(
                self._generate_batch_windows(
                    win_batch,
                    max_new_tokens=max_new,
                    context=context,
                    torch_mod=torch_mod,
                )
            )
        return [
            " ".join(part for part in window_texts[s:e] if part).strip()
            for s, e in utt_window_slices
        ]

    def save_pretrained(
        self,
        output_dir: str | Path,
        *,
        save_encoder: bool | None = None,
        save_llm: bool | None = None,
    ) -> Path:
        """Atomically save SALM config, projector, tokenizer, feature extractor, LLM & encoder.

        Frozen sub-towers (encoder or non-LoRA frozen LLM, e.g. during
        ``projector_warmup``) are omitted by default and referenced via
        ``quraq_salm_config.json`` unless explicitly requested with
        ``save_encoder=True`` / ``save_llm=True``.
        """
        target_dir = Path(output_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(prefix=f".{target_dir.name}.tmp-", dir=str(target_dir.parent))
        )

        st_torch = _lazy_import("safetensors.torch")
        encoder_unfrozen = (
            bool(save_encoder)
            if save_encoder is not None
            else any(
                bool(getattr(p, "requires_grad", False))
                for p in (self.encoder.parameters() if hasattr(self.encoder, "parameters") else ())
            )
        )
        llm_is_lora = hasattr(self.llm, "peft_config")
        llm_trainable = any(
            bool(getattr(p, "requires_grad", False))
            for p in (self.llm.parameters() if hasattr(self.llm, "parameters") else ())
        )
        should_save_llm = bool(save_llm) if save_llm is not None else (llm_is_lora or llm_trainable)

        try:
            # 1. Config + checkpoint metadata.
            payload = self.config.to_dict()
            payload["checkpoint_meta"] = {
                "format_version": 1,
                "encoder_saved": encoder_unfrozen,
                "llm_is_lora": llm_is_lora,
                "llm_saved": should_save_llm,
            }
            (staging_dir / _CONFIG_FILENAME).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            # 2. Projector weights (always saved).
            proj_state = {
                k: v.detach().cpu().contiguous() for k, v in self.projector.state_dict().items()
            }
            st_torch.save_file(proj_state, str(staging_dir / _PROJECTOR_FILENAME))

            # 3. Tokenizer & feature extractor (isolated subdirs prevent config collisions).
            if self.tokenizer is not None and hasattr(self.tokenizer, "save_pretrained"):
                tok_dir = staging_dir / "tokenizer"
                tok_dir.mkdir(parents=True, exist_ok=True)
                self.tokenizer.save_pretrained(str(tok_dir))

            if self.feature_extractor is not None and hasattr(
                self.feature_extractor, "save_pretrained"
            ):
                feat_dir = staging_dir / "feature_extractor"
                feat_dir.mkdir(parents=True, exist_ok=True)
                self.feature_extractor.save_pretrained(str(feat_dir))

            # 4. LLM adapter or full weights (skipped when frozen unless save_llm=True).
            if should_save_llm:
                llm_dir = staging_dir / "llm"
                llm_dir.mkdir(parents=True, exist_ok=True)
                llm_cfg = getattr(self.llm, "config", None)
                prev_use_cache = getattr(llm_cfg, "use_cache", None)
                try:
                    if llm_cfg is not None and hasattr(llm_cfg, "use_cache"):
                        llm_cfg.use_cache = True
                    if hasattr(self.llm, "save_pretrained"):
                        try:
                            self.llm.save_pretrained(str(llm_dir), safe_serialization=True)
                        except TypeError:
                            self.llm.save_pretrained(str(llm_dir))
                    else:
                        llm_state = {
                            k: v.detach().cpu().contiguous()
                            for k, v in self.llm.state_dict().items()
                        }
                        st_torch.save_file(llm_state, str(llm_dir / "model.safetensors"))
                finally:
                    if llm_cfg is not None and prev_use_cache is not None:
                        llm_cfg.use_cache = prev_use_cache

            # 5. Encoder weights (saved only when unfrozen; frozen encoders stay config-referenced).
            if encoder_unfrozen:
                enc_dir = staging_dir / "encoder"
                enc_dir.mkdir(parents=True, exist_ok=True)
                if hasattr(self.encoder, "save_pretrained"):
                    try:
                        self.encoder.save_pretrained(str(enc_dir), safe_serialization=True)
                    except TypeError:
                        self.encoder.save_pretrained(str(enc_dir))
                else:
                    enc_state = {
                        k: v.detach().cpu().contiguous()
                        for k, v in self.encoder.state_dict().items()
                    }
                    st_torch.save_file(enc_state, str(enc_dir / _ENCODER_WEIGHTS_FILENAME))

            _atomic_swap_directory(staging_dir, target_dir)
            return target_dir
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        device: str | Any = "cpu",
        dtype: Any = None,
        *,
        attn_implementation: str | None = None,
        is_trainable: bool = False,
    ) -> QuraqSALMRuntime:
        """Load a saved ``QuraqSALMRuntime`` checkpoint from a local dir or HF Hub ``owner/repo``.

        Pass ``is_trainable=True`` when resuming a LoRA checkpoint for further
        fine-tuning so PEFT attaches trainable adapter parameters instead of
        defaulting to frozen inference mode.
        """
        ckpt_path = _resolve_salm_checkpoint_or_hub_dir(checkpoint_dir)

        cfg_path = ckpt_path / _CONFIG_FILENAME
        proj_path = ckpt_path / _PROJECTOR_FILENAME
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing required SALM config file: {cfg_path}")
        if not proj_path.is_file():
            raise FileNotFoundError(f"Missing required SALM projector weights: {proj_path}")

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        config = QuraqSALMConfig.from_dict(raw_cfg)
        meta = raw_cfg.get("checkpoint_meta", {}) if isinstance(raw_cfg, Mapping) else {}

        transformers_mod = _lazy_import("transformers")
        st_torch = _lazy_import("safetensors.torch")

        # 1. Projector.
        projector = build_audio_projector(
            encoder_dim=config.encoder_dim,
            projector_hidden_dim=config.projector_hidden_dim,
            llm_hidden_size=config.llm_hidden_size,
            downsample_factor=config.downsample_factor,
        )
        proj_state = st_torch.load_file(str(proj_path))
        projector.load_state_dict(proj_state, strict=True)

        # 2. Tokenizer.
        tok_dir = ckpt_path / "tokenizer"
        if tok_dir.is_dir():
            tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
                str(tok_dir), local_files_only=True
            )
        elif (ckpt_path / "tokenizer_config.json").is_file() or (
            ckpt_path / "tokenizer.json"
        ).is_file():
            tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
                str(ckpt_path), local_files_only=True
            )
        else:
            tokenizer = transformers_mod.AutoTokenizer.from_pretrained(config.llm_repo)
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(
            tokenizer, "eos_token", None
        ):
            tokenizer.pad_token = tokenizer.eos_token

        # 3. Feature extractor.
        feat_cls = getattr(
            transformers_mod,
            "WhisperFeatureExtractor",
            getattr(transformers_mod, "AutoFeatureExtractor", None),
        )
        if feat_cls is None:
            raise ImportError("transformers does not expose WhisperFeatureExtractor.")
        feat_dir = ckpt_path / "feature_extractor"
        if feat_dir.is_dir():
            feature_extractor = feat_cls.from_pretrained(str(feat_dir), local_files_only=True)
        elif (ckpt_path / "preprocessor_config.json").is_file():
            feature_extractor = feat_cls.from_pretrained(str(ckpt_path), local_files_only=True)
        else:
            feature_extractor = feat_cls.from_pretrained(config.encoder_repo)

        # 4. Audio encoder (saved unfrozen weights or config repo reference).
        enc_dir = ckpt_path / "encoder"
        if enc_dir.is_dir() and (enc_dir / "config.json").is_file():
            encoder = _load_audio_encoder(str(enc_dir), dtype=dtype, local_files_only=True)
        elif enc_dir.is_dir() and (enc_dir / _ENCODER_WEIGHTS_FILENAME).is_file():
            encoder = _load_audio_encoder(config.encoder_repo, dtype=dtype)
            enc_state = st_torch.load_file(str(enc_dir / _ENCODER_WEIGHTS_FILENAME))
            encoder.load_state_dict(enc_state, strict=True)
        else:
            encoder = _load_audio_encoder(config.encoder_repo, dtype=dtype)

        # 5. LLM (LoRA adapter or full local weights or base repo fallback).
        llm_dir = ckpt_path / "llm"
        is_lora_ckpt = (llm_dir / "adapter_config.json").is_file() or bool(
            meta.get("llm_is_lora", False) and llm_dir.is_dir()
        )
        if is_lora_ckpt:
            peft_mod = _lazy_import("peft")
            base_llm = _load_text_only_llm(
                config.llm_repo,
                strip_vision_encoder=config.strip_vision_encoder,
                dtype=dtype,
                attn_implementation=attn_implementation,
            )
            llm = peft_mod.PeftModel.from_pretrained(
                base_llm,
                str(llm_dir),
                is_trainable=bool(is_trainable),
            )
        elif llm_dir.is_dir() and (llm_dir / "config.json").is_file():
            llm = _load_text_only_llm(
                str(llm_dir),
                strip_vision_encoder=config.strip_vision_encoder,
                dtype=dtype,
                attn_implementation=attn_implementation,
                local_files_only=True,
            )
        elif llm_dir.is_dir() and (llm_dir / "model.safetensors").is_file():
            llm = _load_text_only_llm(
                config.llm_repo,
                strip_vision_encoder=config.strip_vision_encoder,
                dtype=dtype,
                attn_implementation=attn_implementation,
            )
            llm_state = st_torch.load_file(str(llm_dir / "model.safetensors"))
            llm.load_state_dict(llm_state, strict=True)
        else:
            llm = _load_text_only_llm(
                config.llm_repo,
                strip_vision_encoder=config.strip_vision_encoder,
                dtype=dtype,
                attn_implementation=attn_implementation,
            )

        runtime = cls(
            encoder=encoder,
            projector=projector,
            llm=llm,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            config=config,
        )
        runtime.to(device=device, dtype=dtype)
        return runtime


__all__ = [
    "DEFAULT_SALM_PROMPT_TEMPLATE",
    "QuraqSALMConfig",
    "QuraqSALMRuntime",
    "TARGET_SAMPLE_RATE_HZ",
    "WHISPER_ENCODER_FRAME_RATE_HZ",
    "WHISPER_MAX_ENCODER_FRAMES",
    "build_audio_projector",
    "compute_chunked_cs_cross_entropy",
    "compute_projected_length",
    "compute_whisper_encoder_frames",
]
