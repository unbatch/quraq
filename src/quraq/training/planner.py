"""Single-server launch planner: static VRAM estimate and launch plan generator."""

from __future__ import annotations

import math
import re
import shlex

from quraq.training.config import TrainingRecipeConfig, assert_valid_config

H200_VRAM_GB: float = 141.0
BF16_BYTES_PER_PARAM: float = 2.0
ADAMW_FP32_BYTES_PER_PARAM: float = 12.0

_CONTROL_CHARS_RE: re.Pattern[str] = re.compile(r"[\x00-\x1f\x7f]")


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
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


def _sanitize_md_inline(value: str) -> str:
    """Strip ASCII control characters and neutralize inline backticks for Markdown."""
    return _CONTROL_CHARS_RE.sub(" ", value).replace("`", "'")


def estimate_ddp_static_vram_gb(
    num_params_b: float,
    lora_only: bool = False,
    *,
    lora_trainable_fraction: float = 0.05,
) -> float:
    """Estimate static per-GPU VRAM (SI GB) for BF16 weights + grads + FP32 AdamW under DDP.

    Every GPU holds a full replica:
        static_gb = 2*P + (2 + 12) * P_trainable

    For an 8.6B Speech-LLM (full FT): ``16 * 8.6 = 137.6 GB/GPU``.
    """
    params_b = _require_finite_float(num_params_b, "num_params_b", min_value=0.0, strict_min=True)
    if not isinstance(lora_only, bool):
        raise ValueError(f"lora_only must be a boolean, got {type(lora_only).__name__}.")
    lora_frac = _require_finite_float(
        lora_trainable_fraction,
        "lora_trainable_fraction",
        min_value=0.0,
        max_value=1.0,
        strict_min=True,
    )

    weights_gb = BF16_BYTES_PER_PARAM * params_b
    trainable_b = params_b * lora_frac if lora_only else params_b
    state_gb = (BF16_BYTES_PER_PARAM + ADAMW_FP32_BYTES_PER_PARAM) * trainable_b
    return weights_gb + state_gb


def generate_launch_plan(cfg: TrainingRecipeConfig) -> str:
    """Validate config and render a Markdown + shell launch plan for one GPU server."""
    assert_valid_config(cfg)

    total_params = cfg.total_params_b
    lora_only = cfg.llm.use_lora if cfg.llm is not None else False
    static_vram_gb = estimate_ddp_static_vram_gb(total_params, lora_only=lora_only)
    free_vram_gb = max(0.0, H200_VRAM_GB - static_vram_gb)

    safe_name = _sanitize_md_inline(cfg.name)
    safe_encoder_repo = _sanitize_md_inline(cfg.encoder.pretrained_repo)
    safe_mix_path = _sanitize_md_inline(cfg.dataloader.data_mix_config)

    if cfg.llm is not None:
        safe_llm_repo = _sanitize_md_inline(cfg.llm.pretrained_repo)
        llm_summary = (
            f"`{safe_llm_repo}` ({cfg.llm.num_params_b:.2f}B, "
            f"vocab={cfg.llm.vocab_size:,}, strip_vision={cfg.llm.strip_vision_encoder}, "
            f"chunked_ce={cfg.loss.use_chunked_cross_entropy}/{cfg.loss.chunked_ce_backend})"
        )
    else:
        llm_summary = "None (transducer / acoustic-only head)"

    nproc_arg = shlex.quote(str(cfg.cluster.gpus_per_node))
    mix_arg = shlex.quote(safe_mix_path)
    out_arg = shlex.quote(f"checkpoints/{safe_name}")
    grad_accum_arg = shlex.quote(str(cfg.cluster.grad_accum_steps))

    if cfg.architecture in ("ctc", "tdt", "rnnt"):
        train_subcommand = "run-stream"
    elif cfg.architecture == "speech_llm":
        base_hint = (cfg.base_model_repo or cfg.encoder.pretrained_repo).lower()
        if "qwen3-asr" in base_hint or cfg.encoder.encoder_type == "aut":
            train_subcommand = "run-qwen3-asr"
        else:
            train_subcommand = "run-salm"
    else:
        train_subcommand = "run-qwen3-asr"

    launcher_cmd = (
        f"torchrun --standalone --nproc_per_node={nproc_arg} \\\n"
        f"  -m quraq.cli train {train_subcommand} \\\n"
        f"  --train-manifest <TRAIN_MANIFEST_JSONL> \\\n"
        f"  --output {out_arg} \\\n"
        f"  --data-mix-config {mix_arg} \\\n"
        f"  --grad-accum {grad_accum_arg}"
    )

    lines: list[str] = [
        f"# Quraq Launch Plan: `{safe_name}`",
        "",
        "## 1. Recipe Summary",
        f"- **Architecture:** `{cfg.architecture}` ({total_params:.2f}B total params)",
        (
            f"- **Audio Encoder:** `{safe_encoder_repo}` "
            f"(`{cfg.encoder.encoder_type}`, {cfg.encoder.frame_rate_hz:.1f} Hz / "
            f"{cfg.encoder.projector_downsample_factor}x -> "
            f"**{cfg.encoder.output_token_rate_hz:.2f} tok/s**, "
            f"norm=`{cfg.encoder.conv_norm_type}`, streaming={cfg.encoder.streaming_mode})"
        ),
        f"- **LLM Backbone:** {llm_summary}",
        (
            f"- **Tokenizer & Orthography:** `{cfg.tokenizer.tokenizer_type}` "
            f"(vocab={cfg.tokenizer.vocab_size:,}, bpe_dropout={cfg.tokenizer.bpe_dropout}, "
            f"canon=`{cfg.tokenizer.orthography_canon}`)"
        ),
        (
            f"- **Hardware:** 1 server, {cfg.cluster.gpus_per_node}x `{cfg.cluster.gpu_model}` | "
            f"precision=`{cfg.cluster.precision}`"
        ),
        (
            f"- **Static VRAM Estimate (replicated DDP):** `{static_vram_gb:.2f} GB/GPU` "
            f"(~`{free_vram_gb:.1f} GB` activation headroom on 141 GB H200 HBM3e)"
        ),
        "",
        "## 2. Hardware Checklist",
        "```bash",
        "nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv",
        "nvidia-smi topo -m",
        "all_reduce_perf -b 8M -e 4G -f 2 -g 8",
        "fio --name=seqread --rw=read --bs=1M --iodepth=32 --size=16G --numjobs=4 --direct=1 "
        "--directory=/mnt/nvme",
        "```",
        "",
        "## 3. Zero-Starvation Data Pipeline (Lhotse Shar)",
        f"- **Data Mix:** `{safe_mix_path}`",
        (
            f"- **DynamicBucketingSampler:** `batch_duration_s={cfg.dataloader.batch_duration_s}`, "
            f"`quadratic_duration_s={cfg.dataloader.quadratic_duration_s}`, "
            f"`num_buckets={cfg.dataloader.num_buckets}`, "
            f"`max_audio_duration_s={cfg.dataloader.max_audio_duration_s}`"
        ),
        (
            f"- **I/O Workers:** `{cfg.dataloader.num_workers_per_gpu}` workers/GPU "
            f"(total {cfg.dataloader.num_workers_per_gpu * cfg.cluster.gpus_per_node}/node), "
            f"`gpu_mel_extraction={cfg.dataloader.gpu_mel_extraction}`, "
            f"`cache_pcm16_in_ram={cfg.dataloader.cache_pcm16_in_ram}`"
        ),
        "",
        "## 4. Launch Command",
        "```bash",
        "export OMP_NUM_THREADS=8",
        "export NCCL_DEBUG=WARN",
        launcher_cmd,
        "```",
    ]
    return "\n".join(lines) + "\n"
