"""Production PyTorch ``Quraq-Stream-0.6B`` Trilingual Streaming CTC Trainer & Inference Engine.

Built natively on ``transformers`` (``ParakeetEncoder`` / ``ParakeetForTDT`` from
``nvidia/parakeet-tdt-0.6b-v3``, CC-BY-4.0, 0.6B FastConformer @ 12.5 Hz) with zero
NeMo dependency. All heavy ML/audio dependencies (``torch``, ``transformers``,
``sentencepiece``, ``soundfile``, ``numpy``, ``safetensors``) are strictly lazy-imported
inside runtime functions so config validation, Clean-Room license gates, CMI weighting,
greedy CTC decoding, and unit tests run cleanly without a GPU stack installed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import inspect
import json
import logging
import math
import os
import random
import re
import shutil
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from quraq.data.augment import AudioAugmentConfig, augment_waveform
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
from quraq.training.losses import compute_utterance_cmi_weight
from quraq.training.qwen3_asr_trainer import (
    TrainingGateError,
    compute_cosine_lr,
    detect_cs_word_flags,
    validate_manifest_license_gates,
)

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Trilingual Alphabet & Constants
# ---------------------------------------------------------------------------

KAZAKH_CYRILLIC_CHARS: tuple[str, ...] = (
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

KAZAKH_CYRILLIC_UPPER_CHARS: tuple[str, ...] = (
    "Ә",
    "Ғ",
    "Қ",
    "Ң",
    "Ө",
    "Ұ",
    "Ү",
    "Һ",
    "І",
)

_RUSSIAN_CYRILLIC_LOWER: str = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
_RUSSIAN_CYRILLIC_UPPER: str = _RUSSIAN_CYRILLIC_LOWER.upper()
_LATIN_LOWER: str = "abcdefghijklmnopqrstuvwxyz"
_LATIN_UPPER: str = _LATIN_LOWER.upper()
_DIGITS: str = "0123456789"
_CANON_B_PUNCT: str = "-'.,?!:;"

TRILINGUAL_REQUIRED_CHARS: str = "".join(
    dict.fromkeys(
        "".join(KAZAKH_CYRILLIC_CHARS)
        + "".join(KAZAKH_CYRILLIC_UPPER_CHARS)
        + _RUSSIAN_CYRILLIC_LOWER
        + _RUSSIAN_CYRILLIC_UPPER
        + _LATIN_LOWER
        + _LATIN_UPPER
        + _DIGITS
        + _CANON_B_PUNCT
    )
)

_VALID_SPM_MODEL_TYPES: frozenset[str] = frozenset({"unigram", "bpe"})
StreamAugmentPreset = Literal["none", "mild", "robust_telephony"]
_VALID_STREAM_AUGMENT_PRESETS: frozenset[str] = frozenset({"none", "mild", "robust_telephony"})
MIN_SPM_VOCAB_SIZE_BYTE_FALLBACK: int = 3 + 256 + len(TRILINGUAL_REQUIRED_CHARS)
_CS_LANGUAGE_ALIASES: frozenset[str] = frozenset(
    {"cs", "code_switch", "code-switch", "codeswitch", "mixed"}
)
_CS_VALID_WORD_LANGS: frozenset[str] = frozenset({"kk", "ru", "en"})
_MIN_AUDIO_SAMPLES: int = 640  # 40 ms at 16 kHz (> n_fft=512 reflect STFT & >= 4 mel frames)
_HF_REPO_ID_RE: re.Pattern[str] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
)
_STREAM_CONFIG_FILENAME: str = "quraq_stream_config.json"
_ENCODER_CONFIG_FILENAME: str = "encoder_config.json"
_MODEL_WEIGHTS_FILENAME: str = "model.safetensors"
_SPM_MODEL_FILENAME: str = "spm.model"
_VOCAB_JSON_FILENAME: str = "quraq_stream_vocab.json"
_DEFAULT_BASE_MODEL_REPO: str = "nvidia/parakeet-tdt-0.6b-v3"


# ---------------------------------------------------------------------------
# Lazy Import & Strict Validation Primitives
# ---------------------------------------------------------------------------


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


def _validate_safe_dir_path(path: Path, name: str) -> None:
    if not isinstance(path, Path):
        raise ValueError(f"{name} must be a Path, got {type(path).__name__}.")
    raw = str(path)
    if not raw.strip() or path == Path("."):
        raise ValueError(f"{name} must be a non-empty directory Path.")
    if raw != raw.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace.")
    if "\x00" in raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError(f"{name} must not contain control characters.")
    if ".." in PurePosixPath(raw).parts or ".." in PureWindowsPath(raw).parts:
        raise ValueError(f"{name} must not contain '..' path traversal components.")


# ---------------------------------------------------------------------------
# 1. Trilingual SentencePiece Tokenizer Trainer (KK / RU / EN + Canon B)
# ---------------------------------------------------------------------------


def train_trilingual_spm_tokenizer(
    texts: Sequence[str],
    output_dir: Path,
    vocab_size: int = 4096,
    model_type: str = "unigram",
    character_coverage: float = 0.9999,
) -> Path:
    """Train and verify a trilingual KK/RU/EN SentencePiece tokenizer for CTC.

    Guarantees full lossless coverage of all 9 Kazakh-specific Cyrillic letters
    (lowercase & uppercase), Russian Cyrillic, Latin alphabet, and Canon B
    hyphen/punctuation via ``required_chars`` and ``byte_fallback=True``.

    Saves ``spm.model``, ``spm.vocab``, and ``quraq_stream_vocab.json`` (with
    explicit ``blank_id = vocab_size``) inside ``output_dir`` and returns the
    path to ``spm.model``.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise ValueError("texts must be a sequence of strings.")
    if not isinstance(output_dir, Path):
        output_dir = Path(output_dir)

    vocab_sz = _require_strict_int(
        vocab_size,
        "vocab_size",
        min_value=MIN_SPM_VOCAB_SIZE_BYTE_FALLBACK,
    )
    if not isinstance(model_type, str) or model_type not in _VALID_SPM_MODEL_TYPES:
        allowed = ", ".join(sorted(_VALID_SPM_MODEL_TYPES))
        raise ValueError(f"model_type must be one of {{{allowed}}}, got {model_type!r}.")
    cov = _require_finite_float(
        character_coverage, "character_coverage", min_value=0.0, max_value=1.0, strict_min=True
    )

    cleaned_lines: list[str] = []
    for idx, line in enumerate(texts):
        if not isinstance(line, str):
            raise ValueError(f"texts[{idx}] must be a string, got {type(line).__name__}.")
        stripped = " ".join(line.strip().split())
        if stripped:
            cleaned_lines.append(stripped)
    if not cleaned_lines:
        raise ValueError("texts must contain at least one non-empty string.")

    spm_mod = _lazy_import("sentencepiece")
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = output_dir / f".spm_corpus_{os.getpid()}_{uuid.uuid4().hex[:8]}.txt"
    model_prefix = output_dir / "spm"
    model_path = output_dir / _SPM_MODEL_FILENAME

    try:
        with corpus_path.open("w", encoding="utf-8", newline="\n") as fh:
            for line in cleaned_lines:
                fh.write(line)
                fh.write("\n")
            # Ensure every required trilingual character appears in the corpus seed.
            fh.write(" ".join(TRILINGUAL_REQUIRED_CHARS))
            fh.write("\n")

        spm_mod.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(model_prefix),
            vocab_size=vocab_sz,
            model_type=model_type,
            character_coverage=cov,
            byte_fallback=True,
            hard_vocab_limit=False,
            required_chars=TRILINGUAL_REQUIRED_CHARS,
            normalization_rule_name="identity",
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
        )
    finally:
        with contextlib.suppress(OSError):
            corpus_path.unlink(missing_ok=True)

    sp = spm_mod.SentencePieceProcessor()
    if hasattr(sp, "load"):
        sp.load(str(model_path))
    else:
        sp = spm_mod.SentencePieceProcessor(model_file=str(model_path))

    actual_vocab_size = int(sp.get_piece_size())
    unk_id = int(sp.unk_id()) if hasattr(sp, "unk_id") else 0

    # Strict post-training verification: every Kazakh Cyrillic character must encode
    # to valid non-UNK IDs and decode back losslessly.
    for ch in (*KAZAKH_CYRILLIC_CHARS, *KAZAKH_CYRILLIC_UPPER_CHARS):
        encoded = list(sp.encode(ch, out_type=int))
        if not encoded:
            raise ValueError(f"Kazakh Cyrillic character {ch!r} encoded to 0 tokens.")
        if any(tok_id == unk_id or tok_id < 0 or tok_id >= actual_vocab_size for tok_id in encoded):
            raise ValueError(
                f"Kazakh Cyrillic character {ch!r} produced invalid/UNK token IDs {encoded} "
                f"(unk_id={unk_id}, vocab_size={actual_vocab_size})."
            )
        decoded = str(sp.decode(encoded))
        if decoded != ch:
            raise ValueError(
                f"Kazakh Cyrillic character {ch!r} failed lossless roundtrip: "
                f"encoded={encoded}, decoded={decoded!r}."
            )

    id_to_piece: dict[str, str] = {
        str(idx): str(sp.id_to_piece(idx)) for idx in range(actual_vocab_size)
    }
    blank_id = actual_vocab_size
    id_to_piece[str(blank_id)] = "<blk>"

    vocab_payload: dict[str, Any] = {
        "vocab_size": actual_vocab_size,
        "requested_vocab_size": vocab_sz,
        "blank_id": blank_id,
        "unk_id": unk_id,
        "model_type": model_type,
        "character_coverage": cov,
        "kazakh_cyrillic_chars": list(KAZAKH_CYRILLIC_CHARS),
        "kazakh_cyrillic_upper_chars": list(KAZAKH_CYRILLIC_UPPER_CHARS),
        "kazakh_cyrillic_verified": True,
        "id_to_piece": id_to_piece,
    }
    vocab_json_path = output_dir / _VOCAB_JSON_FILENAME
    vocab_json_path.write_text(
        json.dumps(vocab_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model_path


# ---------------------------------------------------------------------------
# 2. ChannelLayerNorm1d + BatchNorm1d -> LayerNorm Converter
# ---------------------------------------------------------------------------

_CHANNEL_LN_CLASS_CACHE: dict[int, type[Any]] = {}


def _get_channel_layer_norm_impl(torch_mod: Any) -> type[Any]:
    """Lazily construct and cache a real ``nn.Module`` subclass for ``ChannelLayerNorm1d``."""
    nn_module_cls = torch_mod.nn.Module
    cache_key = id(nn_module_cls)
    cached = _CHANNEL_LN_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    class _ChannelLayerNorm1d(nn_module_cls):  # type: ignore[misc,valid-type]
        """Channel-first ``LayerNorm`` drop-in replacement for Conformer ``BatchNorm1d``."""

        _is_quraq_channel_layer_norm_1d: bool = True

        def __init__(
            self,
            num_channels: int,
            eps: float = 1e-5,
            elementwise_affine: bool = True,
        ) -> None:
            super().__init__()
            channels = _require_strict_int(num_channels, "num_channels", min_value=1)
            eps_val = _require_finite_float(eps, "eps", min_value=0.0, strict_min=True)
            affine_val = _require_bool(elementwise_affine, "elementwise_affine")
            self.num_channels: int = channels
            self.eps: float = eps_val
            self.elementwise_affine: bool = affine_val
            self.norm = torch_mod.nn.LayerNorm(
                channels,
                eps=eps_val,
                elementwise_affine=affine_val,
            )

        @property
        def weight(self) -> Any:
            return self.norm.weight

        @property
        def bias(self) -> Any:
            return self.norm.bias

        def forward(self, x: Any) -> Any:
            # Input layout: (B, C, T) -> transpose -> (B, T, C) -> LayerNorm -> (B, C, T)
            return self.norm(x.transpose(1, 2)).transpose(1, 2)

        def extra_repr(self) -> str:
            return (
                f"{self.num_channels}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
            )

    _ChannelLayerNorm1d.__name__ = "ChannelLayerNorm1d"
    _ChannelLayerNorm1d.__qualname__ = "ChannelLayerNorm1d"
    _CHANNEL_LN_CLASS_CACHE[cache_key] = _ChannelLayerNorm1d
    return _ChannelLayerNorm1d


class _ChannelLayerNorm1dMeta(type):
    """Metaclass exposing ``ChannelLayerNorm1d`` without importing ``torch`` at module import."""

    def __call__(
        cls,
        num_channels: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        *,
        torch_mod: Any | None = None,
    ) -> Any:
        t_mod = torch_mod if torch_mod is not None else _lazy_import("torch")
        impl_cls = _get_channel_layer_norm_impl(t_mod)
        return impl_cls(num_channels, eps=eps, elementwise_affine=elementwise_affine)

    def __instancecheck__(cls, instance: object) -> bool:
        return bool(getattr(type(instance), "_is_quraq_channel_layer_norm_1d", False))

    def __subclasscheck__(cls, subclass: type) -> bool:
        return bool(getattr(subclass, "_is_quraq_channel_layer_norm_1d", False))


class ChannelLayerNorm1d(metaclass=_ChannelLayerNorm1dMeta):
    """Lazy-built channel-first ``nn.Module`` LayerNorm replacing Conformer ``BatchNorm1d``.

    Calling ``ChannelLayerNorm1d(C, eps=1e-5, elementwise_affine=True)`` returns an
    instance of a genuine ``torch.nn.Module`` subclass that applies
    ``x.transpose(1, 2) -> LayerNorm(C) -> transpose(1, 2)`` and satisfies both
    ``isinstance(layer, ChannelLayerNorm1d)`` and ``isinstance(layer, torch.nn.Module)``.
    """


def _copy_bn_affine_to_ln(bn: Any, ln: Any, torch_mod: Any) -> None:
    """Copy BatchNorm1d affine ``weight``/``bias`` and device/dtype into ``ChannelLayerNorm1d``."""
    bn_weight = getattr(bn, "weight", None)
    bn_bias = getattr(bn, "bias", None)
    ref_tensor = bn_weight if bn_weight is not None else getattr(bn, "running_mean", None)

    if ref_tensor is not None and hasattr(ln, "to"):
        to_kwargs: dict[str, Any] = {}
        dev = getattr(ref_tensor, "device", None)
        dt = getattr(ref_tensor, "dtype", None)
        if dev is not None:
            to_kwargs["device"] = dev
        if dt is not None:
            to_kwargs["dtype"] = dt
        if to_kwargs:
            ln.to(**to_kwargs)

    no_grad_ctx = torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
    with no_grad_ctx:
        ln_weight = getattr(ln.norm, "weight", None)
        if (
            bn_weight is not None
            and ln_weight is not None
            and getattr(bn_weight, "shape", None) == getattr(ln_weight, "shape", None)
        ):
            src_w = bn_weight.detach() if hasattr(bn_weight, "detach") else bn_weight
            ln_weight.copy_(src_w)
            if hasattr(bn_weight, "requires_grad") and hasattr(ln_weight, "requires_grad_"):
                ln_weight.requires_grad_(bool(bn_weight.requires_grad))

        ln_bias = getattr(ln.norm, "bias", None)
        if (
            bn_bias is not None
            and ln_bias is not None
            and getattr(bn_bias, "shape", None) == getattr(ln_bias, "shape", None)
        ):
            src_b = bn_bias.detach() if hasattr(bn_bias, "detach") else bn_bias
            ln_bias.copy_(src_b)
            if hasattr(bn_bias, "requires_grad") and hasattr(ln_bias, "requires_grad_"):
                ln_bias.requires_grad_(bool(bn_bias.requires_grad))


def convert_conv_bn_to_layer_norm(module: Any, *, torch_mod: Any | None = None) -> int:
    """Recursively replace every ``nn.BatchNorm1d`` inside ``module`` with ``ChannelLayerNorm1d``.

    Preserves learned affine ``weight`` and ``bias`` parameters whenever shapes match,
    eliminating BatchNorm running-statistics drift under cache-aware streaming.
    Returns the exact count of replaced ``BatchNorm1d`` layers.
    """
    t_mod = torch_mod if torch_mod is not None else _lazy_import("torch")
    bn1d_cls = t_mod.nn.BatchNorm1d
    module_dict_cls = getattr(t_mod.nn, "ModuleDict", None)
    replaced = 0

    for child_name, child in list(module.named_children()):
        if isinstance(child, bn1d_cls):
            num_features = int(child.num_features)
            eps = float(getattr(child, "eps", 1e-5))
            affine = bool(getattr(child, "affine", True))
            replacement = ChannelLayerNorm1d(
                num_features,
                eps=eps,
                elementwise_affine=affine,
                torch_mod=t_mod,
            )
            _copy_bn_affine_to_ln(child, replacement, t_mod)
            if module_dict_cls is not None and isinstance(module, module_dict_cls):
                module[child_name] = replacement
            else:
                setattr(module, child_name, replacement)
            replaced += 1
        else:
            replaced += convert_conv_bn_to_layer_norm(child, torch_mod=t_mod)

    return replaced


# ---------------------------------------------------------------------------
# 3. QuraqStreamConfig & Utterance CMI Weighting
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QuraqStreamConfig:
    """JSON-serializable architecture & streaming configuration for ``Quraq-Stream-0.6B``."""

    base_model_repo: str = _DEFAULT_BASE_MODEL_REPO
    vocab_size: int = 4096
    blank_id: int = 4096
    convert_bn_to_ln: bool = True
    chunk_duration_s: float = 0.32
    left_context_s: float = 2.0
    right_context_s: float = 0.16
    sample_rate_hz: int = 16000
    encoder_dim: int | None = None
    encoder_frame_rate_hz: float = 12.5
    format_version: int = 1

    def __post_init__(self) -> None:
        self.validate()

    @property
    def num_ctc_classes(self) -> int:
        """Total output logits dimension of the CTC projection head."""
        if self.blank_id == self.vocab_size:
            return self.vocab_size + 1
        return max(self.vocab_size, self.blank_id + 1)

    def validate(self) -> None:
        """Strictly validate all fields and bounds."""
        _require_non_empty_str(self.base_model_repo, "base_model_repo")
        vocab_sz = _require_strict_int(self.vocab_size, "vocab_size", min_value=1)
        _require_strict_int(self.blank_id, "blank_id", min_value=0, max_value=vocab_sz)
        _require_bool(self.convert_bn_to_ln, "convert_bn_to_ln")
        _require_finite_float(
            self.chunk_duration_s, "chunk_duration_s", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.left_context_s, "left_context_s", min_value=0.0)
        _require_finite_float(self.right_context_s, "right_context_s", min_value=0.0)
        _require_strict_int(self.sample_rate_hz, "sample_rate_hz", min_value=1)
        if self.encoder_dim is not None:
            _require_strict_int(self.encoder_dim, "encoder_dim", min_value=1)
        _require_finite_float(
            self.encoder_frame_rate_hz, "encoder_frame_rate_hz", min_value=0.0, strict_min=True
        )
        _require_strict_int(self.format_version, "format_version", min_value=1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "base_model_repo": self.base_model_repo,
            "vocab_size": self.vocab_size,
            "blank_id": self.blank_id,
            "convert_bn_to_ln": self.convert_bn_to_ln,
            "chunk_duration_s": float(self.chunk_duration_s),
            "left_context_s": float(self.left_context_s),
            "right_context_s": float(self.right_context_s),
            "sample_rate_hz": self.sample_rate_hz,
            "encoder_dim": self.encoder_dim,
            "encoder_frame_rate_hz": float(self.encoder_frame_rate_hz),
            "format_version": self.format_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuraqStreamConfig:
        """Deserialize and validate a ``QuraqStreamConfig`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(
                f"QuraqStreamConfig payload must be a mapping, got {type(data).__name__}."
            )
        return cls(
            base_model_repo=data.get("base_model_repo", _DEFAULT_BASE_MODEL_REPO),
            vocab_size=data.get("vocab_size", 4096),
            blank_id=data.get("blank_id", data.get("vocab_size", 4096)),
            convert_bn_to_ln=data.get("convert_bn_to_ln", True),
            chunk_duration_s=data.get("chunk_duration_s", 0.32),
            left_context_s=data.get("left_context_s", 2.0),
            right_context_s=data.get("right_context_s", 0.16),
            sample_rate_hz=data.get("sample_rate_hz", 16000),
            encoder_dim=data.get("encoder_dim"),
            encoder_frame_rate_hz=data.get("encoder_frame_rate_hz", 12.5),
            format_version=data.get("format_version", 1),
        )


def compute_entry_cmi_weight(
    entry: AudioManifestEntry | Any,
    *,
    max_utterance_cmi_weight: float = 3.0,
) -> float:
    """Compute bounded utterance-level CTC CMI weight in ``[1.0, max_utterance_cmi_weight]``.

    Reads explicit ``entry.cmi`` / ``entry.metadata['cmi']`` and ``entry.cs_active`` /
    ``entry.metadata['cs_active']`` when present, and also inspects word-level language
    spans and script transitions via ``detect_cs_word_flags`` so code-switching
    utterances are smoothly upweighted without unstable per-token lattice hacks.
    """
    max_w = _require_finite_float(
        max_utterance_cmi_weight, "max_utterance_cmi_weight", min_value=1.0
    )

    text = str(getattr(entry, "text", "") or "")
    words = tuple(getattr(entry, "words", ()) or ())
    metadata_raw = getattr(entry, "metadata", None)
    metadata: Mapping[str, Any] = metadata_raw if isinstance(metadata_raw, Mapping) else {}

    tokens, is_switch, is_hybrid = detect_cs_word_flags(text, words=words)
    n_switches = sum(1 for flag in is_switch if flag)
    has_intra_word = any(is_hybrid)

    raw_meta_switches = getattr(entry, "n_switches", metadata.get("n_switches"))
    if (
        raw_meta_switches is not None
        and not isinstance(raw_meta_switches, bool)
        and isinstance(raw_meta_switches, int)
        and raw_meta_switches > 0
    ):
        n_switches = max(n_switches, raw_meta_switches)

    raw_meta_hybrid = getattr(entry, "has_intra_word", metadata.get("has_intra_word"))
    if isinstance(raw_meta_hybrid, bool) and raw_meta_hybrid:
        has_intra_word = True

    raw_cmi = getattr(entry, "cmi", None)
    if raw_cmi is None:
        raw_cmi = metadata.get("cmi")

    cmi_val: float | None = None
    if raw_cmi is not None:
        cmi_num = _require_finite_float(raw_cmi, "entry.cmi")
        cmi_val = min(100.0, max(0.0, cmi_num))
    else:
        lang_counts: Counter[str] = Counter()
        for span in words:
            lang = (getattr(span, "lang", None) or "").strip().lower()
            if lang in _CS_VALID_WORD_LANGS:
                lang_counts[lang] += 1
        total_lang_words = sum(lang_counts.values())
        if total_lang_words >= 2 and len(lang_counts) >= 2:
            cmi_val = 100.0 * (1.0 - float(max(lang_counts.values())) / float(total_lang_words))
        elif tokens:
            lat_count = 0
            cyr_count = 0
            for tok in tokens:
                has_lat = any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in tok)
                has_cyr = any("\u0400" <= ch <= "\u04ff" for ch in tok)
                if has_lat and not has_cyr:
                    lat_count += 1
                elif has_cyr and not has_lat:
                    cyr_count += 1
            script_total = lat_count + cyr_count
            if script_total >= 2 and lat_count > 0 and cyr_count > 0:
                cmi_val = 100.0 * (1.0 - float(max(lat_count, cyr_count)) / float(script_total))

    if cmi_val is None:
        cs_active_attr = getattr(entry, "cs_active", None)
        if cs_active_attr is None:
            cs_active_attr = metadata.get("cs_active")
        lang_tag = (getattr(entry, "language", None) or "").strip().lower()
        is_cs_active = (
            (isinstance(cs_active_attr, bool) and cs_active_attr)
            or lang_tag in _CS_LANGUAGE_ALIASES
            or any(bool(getattr(w, "cs_active", False)) for w in words)
        )
        cmi_val = 25.0 if is_cs_active else 0.0

    return compute_utterance_cmi_weight(
        cmi=cmi_val,
        n_switches=n_switches,
        has_intra_word=has_intra_word,
        max_weight=max_w,
    )


# ---------------------------------------------------------------------------
# 4. CTC Greedy Decoding & SpecAugment
# ---------------------------------------------------------------------------


def _extract_argmax_sequences(logits: Any, lengths: Any) -> list[list[int]]:
    """Extract per-utterance argmax token ID sequences from tensors, arrays, or Python lists."""
    if hasattr(lengths, "detach"):
        len_list = [int(x) for x in lengths.detach().cpu().tolist()]
    elif hasattr(lengths, "tolist"):
        len_list = [int(x) for x in lengths.tolist()]
    else:
        len_list = [int(x) for x in lengths]

    if hasattr(logits, "argmax"):
        if hasattr(logits, "ndim") and int(logits.ndim) != 3:
            raise ValueError(f"logits must be 3D (B, T, V), got ndim={logits.ndim}.")
        is_torch_tensor = "torch" in type(logits).__module__
        pred_ids = logits.argmax(dim=-1) if is_torch_tensor else logits.argmax(-1)
        if hasattr(pred_ids, "detach"):
            raw_rows = pred_ids.detach().cpu().tolist()
        elif hasattr(pred_ids, "tolist"):
            raw_rows = pred_ids.tolist()
        else:
            raw_rows = list(pred_ids)
    else:
        if not isinstance(logits, Sequence):
            raise ValueError(f"logits must be a 3D tensor/sequence, got {type(logits).__name__}.")
        raw_rows = []
        for b_idx, seq in enumerate(logits):
            if not isinstance(seq, Sequence):
                raise ValueError(f"logits[{b_idx}] must be a 2D sequence (T, V).")
            row_ids: list[int] = []
            for t_idx, frame in enumerate(seq):
                if not isinstance(frame, Sequence) or len(frame) == 0:
                    raise ValueError(f"logits[{b_idx}][{t_idx}] must be a non-empty 1D sequence.")
                best_idx = 0
                best_val = float(frame[0])
                for v_idx in range(1, len(frame)):
                    v_val = float(frame[v_idx])
                    if v_val > best_val:
                        best_val = v_val
                        best_idx = v_idx
                row_ids.append(best_idx)
            raw_rows.append(row_ids)

    if len(raw_rows) != len(len_list):
        raise ValueError(
            f"Batch size mismatch between logits ({len(raw_rows)}) and lengths ({len(len_list)})."
        )

    trimmed: list[list[int]] = []
    for idx, (row, valid_len) in enumerate(zip(raw_rows, len_list, strict=True)):
        if valid_len < 0:
            raise ValueError(f"lengths[{idx}] must be >= 0, got {valid_len}.")
        clamped = min(len(row), valid_len)
        trimmed.append([int(tok) for tok in row[:clamped]])
    return trimmed


def _ctc_collapse_frame_ids(frame_ids: Sequence[int], blank_id: int) -> list[int]:
    """Collapse consecutive duplicate CTC frame IDs and remove blanks."""
    collapsed: list[int] = []
    prev_id: int | None = None
    for tok_id in frame_ids:
        tok = int(tok_id)
        if tok != prev_id:
            if tok != blank_id:
                collapsed.append(tok)
            prev_id = tok
    return collapsed


def ctc_greedy_decode(
    logits: Any,
    lengths: Any,
    blank_id: int,
    spm_decode_fn: Callable[[list[int]], str],
) -> list[str]:
    """Greedy CTC decoder: argmax -> collapse consecutive repeats -> drop blanks -> decode.

    Preserves doubled tokens separated by a blank (``[A, blank, A] -> [A, A]``) while
    collapsing repeated emissions (``[A, A, A] -> [A]``).
    """
    blank = _require_strict_int(blank_id, "blank_id", min_value=0)
    if not callable(spm_decode_fn):
        raise ValueError("spm_decode_fn must be callable.")

    argmax_rows = _extract_argmax_sequences(logits, lengths)
    transcripts: list[str] = []
    for row in argmax_rows:
        token_ids = _ctc_collapse_frame_ids(row, blank)
        if not token_ids:
            transcripts.append("")
        else:
            transcripts.append(str(spm_decode_fn(token_ids)))
    return transcripts


def apply_spec_augment(
    input_features: Any,
    *,
    attention_mask: Any | None = None,
    freq_mask_param: int = 27,
    num_freq_masks: int = 2,
    time_mask_param: int = 40,
    num_time_masks: int = 2,
    rng: random.Random | None = None,
) -> Any:
    """Apply copy-safe SpecAugment frequency and time masking to ``(B, T, F)`` mel tensors.

    When ``attention_mask`` is supplied, per-utterance valid frame lengths ``valid_t``
    bound each time mask to ``min(time_mask_param, max(1, valid_t // 5))`` with start
    indices strictly inside ``[0, valid_t - width]`` so short clips in mixed batches
    are never wiped out.
    """
    f_param = _require_strict_int(freq_mask_param, "freq_mask_param", min_value=0)
    n_f = _require_strict_int(num_freq_masks, "num_freq_masks", min_value=0)
    t_param = _require_strict_int(time_mask_param, "time_mask_param", min_value=0)
    n_t = _require_strict_int(num_time_masks, "num_time_masks", min_value=0)
    if (f_param == 0 or n_f == 0) and (t_param == 0 or n_t == 0):
        return input_features

    gen = rng if rng is not None else random.Random()  # noqa: S311
    augmented = input_features.clone() if hasattr(input_features, "clone") else input_features
    batch_size, time_steps, freq_bins = (
        int(augmented.shape[0]),
        int(augmented.shape[1]),
        int(augmented.shape[2]),
    )
    max_f_mask = min(f_param, freq_bins)

    valid_lengths: list[int]
    if attention_mask is not None:
        if hasattr(attention_mask, "detach"):
            mask_rows = attention_mask.detach().cpu().tolist()
        elif hasattr(attention_mask, "tolist"):
            mask_rows = attention_mask.tolist()
        else:
            mask_rows = list(attention_mask)
        if len(mask_rows) != batch_size:
            raise ValueError(
                f"attention_mask batch size ({len(mask_rows)}) != "
                f"input_features batch size ({batch_size})."
            )
        valid_lengths = [
            max(0, min(time_steps, int(sum(int(v) > 0 for v in row)))) for row in mask_rows
        ]
    else:
        valid_lengths = [time_steps] * batch_size

    for b in range(batch_size):
        valid_t = valid_lengths[b]
        if max_f_mask > 0 and n_f > 0 and valid_t > 0:
            for _ in range(n_f):
                width = gen.randint(0, max_f_mask)
                if width > 0 and width <= freq_bins:
                    start = gen.randint(0, freq_bins - width)
                    augmented[b, :valid_t, start : start + width] = 0.0
        max_t_mask = min(t_param, max(1, valid_t // 5)) if valid_t > 1 else 0
        if max_t_mask > 0 and n_t > 0:
            for _ in range(n_t):
                width = gen.randint(0, max_t_mask)
                if width > 0 and width <= valid_t:
                    start = gen.randint(0, valid_t - width)
                    augmented[b, start : start + width, :] = 0.0
    return augmented


# ---------------------------------------------------------------------------
# 5. Composite PyTorch CTC Module & QuraqStreamModelRuntime
# ---------------------------------------------------------------------------

_CTC_MODULE_CLASS_CACHE: dict[int, type[Any]] = {}


def _get_stream_ctc_module_cls(torch_mod: Any) -> type[Any]:
    """Lazily build composite ``nn.Module`` (``encoder`` + ``ctc_norm`` + ``ctc_head``)."""
    nn_module_cls = torch_mod.nn.Module
    cache_key = id(nn_module_cls)
    cached = _CTC_MODULE_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    class _QuraqStreamCTCModule(nn_module_cls):  # type: ignore[misc,valid-type]
        """Composite ``ParakeetEncoder`` + final ``LayerNorm`` + linear CTC projection head."""

        def __init__(self, encoder: Any, ctc_norm: Any, ctc_head: Any) -> None:
            super().__init__()
            self.encoder = encoder
            self.ctc_norm = ctc_norm
            self.ctc_head = ctc_head
            self._enc_accepts_attn_mask = False
            self._enc_accepts_out_attn_mask = False
            fwd = getattr(encoder, "forward", None)
            if callable(fwd):
                try:
                    sig_params = inspect.signature(fwd).parameters
                    has_var_kw = any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                    )
                    self._enc_accepts_attn_mask = has_var_kw or ("attention_mask" in sig_params)
                    self._enc_accepts_out_attn_mask = has_var_kw or (
                        "output_attention_mask" in sig_params
                    )
                except (ValueError, TypeError):
                    self._enc_accepts_attn_mask = False
                    self._enc_accepts_out_attn_mask = False

        def _run_encoder(self, input_features: Any, attention_mask: Any | None) -> Any:
            kwargs: dict[str, Any] = {}
            if attention_mask is not None and self._enc_accepts_attn_mask:
                kwargs["attention_mask"] = attention_mask
            if self._enc_accepts_out_attn_mask:
                kwargs["output_attention_mask"] = True
            return self.encoder(input_features, **kwargs)

        def forward(
            self,
            input_features: Any,
            attention_mask: Any | None = None,
            *,
            freeze_encoder: bool = False,
        ) -> tuple[Any, Any]:
            if freeze_encoder:
                with torch_mod.no_grad():
                    enc_out = self._run_encoder(input_features, attention_mask)
            else:
                enc_out = self._run_encoder(input_features, attention_mask)

            out_mask: Any = None
            if hasattr(enc_out, "last_hidden_state"):
                hidden_states = enc_out.last_hidden_state
                out_mask = getattr(enc_out, "attention_mask", None)
            elif isinstance(enc_out, tuple):
                hidden_states = enc_out[0]
                if len(enc_out) >= 2:
                    out_mask = enc_out[1]
            else:
                hidden_states = enc_out

            if freeze_encoder and hasattr(hidden_states, "detach"):
                hidden_states = hidden_states.detach()

            logits = self.ctc_head(self.ctc_norm(hidden_states))

            # Pure tensor shape arithmetic avoids baking constant lengths (e.g. max=25)
            # into TorchScript/ONNX graphs during torch.onnx.export(..., dynamo=False).
            enc_len_dim = (
                hidden_states.size(1) if hasattr(hidden_states, "size") else hidden_states.shape[1]
            )
            enc_len_t = (
                torch_mod.ones((), dtype=torch_mod.long, device=hidden_states.device) * enc_len_dim
            )
            if out_mask is not None:
                output_lengths = out_mask.to(dtype=torch_mod.long).sum(dim=-1)
            elif attention_mask is not None:
                feat_lengths = attention_mask.to(dtype=torch_mod.long).sum(dim=-1)
                sub_fn = getattr(self.encoder, "_get_subsampling_output_length", None) or getattr(
                    self.encoder, "_get_feat_extract_output_lengths", None
                )
                if callable(sub_fn):
                    output_lengths = sub_fn(feat_lengths).to(dtype=torch_mod.long)
                else:
                    in_t_dim = (
                        input_features.size(1)
                        if hasattr(input_features, "size")
                        else input_features.shape[1]
                    )
                    in_t_t = (
                        torch_mod.ones((), dtype=torch_mod.long, device=feat_lengths.device)
                        * in_t_dim
                    ).clamp(min=1)
                    feat_pos = feat_lengths.clamp(min=0)
                    numer = feat_pos * enc_len_t + in_t_t - 1
                    if hasattr(torch_mod, "div"):
                        output_lengths = torch_mod.div(numer, in_t_t, rounding_mode="floor")
                    else:
                        output_lengths = numer // in_t_t
            else:
                batch_dim = (
                    hidden_states.size(0)
                    if hasattr(hidden_states, "size")
                    else hidden_states.shape[0]
                )
                output_lengths = (
                    torch_mod.ones(
                        (batch_dim,),
                        dtype=torch_mod.long,
                        device=hidden_states.device,
                    )
                    * enc_len_t
                )
            clamped_min = output_lengths.clamp(min=0)
            output_lengths = torch_mod.minimum(clamped_min, enc_len_t)
            return logits, output_lengths

    _QuraqStreamCTCModule.__name__ = "QuraqStreamCTCModule"
    _QuraqStreamCTCModule.__qualname__ = "QuraqStreamCTCModule"
    _CTC_MODULE_CLASS_CACHE[cache_key] = _QuraqStreamCTCModule
    return _QuraqStreamCTCModule


def _infer_encoder_dim(encoder: Any, config: QuraqStreamConfig) -> int:
    if config.encoder_dim is not None:
        return config.encoder_dim
    enc_cfg = getattr(encoder, "config", None)
    for owner in (enc_cfg, encoder):
        if owner is None:
            continue
        for attr in ("hidden_size", "d_model", "output_dim", "feat_out"):
            val = getattr(owner, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    raise ValueError(
        "Unable to infer encoder hidden dimension; pass QuraqStreamConfig(encoder_dim=...) "
        "or attach an encoder.config with hidden_size / d_model."
    )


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


def _percentile(values: Sequence[float], q: float) -> float:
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


def _atomic_dir_commit(staging_dir: Path, target_dir: Path) -> None:
    """Atomically swap ``staging_dir`` into ``target_dir`` across POSIX and Windows."""
    backup_dir: Path | None = None
    if target_dir.exists():
        suffix = f".{target_dir.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        backup_dir = target_dir.parent / suffix
        target_dir.rename(backup_dir)
    try:
        staging_dir.rename(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            with contextlib.suppress(OSError):
                backup_dir.rename(target_dir)
        raise
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _load_parakeet_encoder_from_hf(
    repo_id: str,
    *,
    transformers_mod: Any,
    local_files_only: bool = False,
) -> Any:
    """Load pretrained ``ParakeetEncoder`` via TDT, CTC, or direct encoder classes."""
    load_kwargs: dict[str, Any] = {}
    if local_files_only:
        load_kwargs["local_files_only"] = True

    errors: list[str] = []
    for cls_name, attr_name in (
        ("ParakeetForTDT", "encoder"),
        ("ParakeetForCTC", "encoder"),
        ("ParakeetEncoder", None),
    ):
        cls_obj = getattr(transformers_mod, cls_name, None)
        if cls_obj is None:
            continue
        try:
            loaded = cls_obj.from_pretrained(repo_id, **load_kwargs)
            return getattr(loaded, attr_name) if attr_name is not None else loaded
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{cls_name}: {exc}")

    detail = "; ".join(errors) if errors else "no Parakeet classes found in transformers"
    raise RuntimeError(f"Failed to load pretrained ParakeetEncoder from {repo_id!r} ({detail}).")


def _get_tokenizer_vocab_size(tokenizer: Any) -> int | None:
    """Inspect piece/vocab size from a SentencePieceProcessor or compatible tokenizer."""
    if tokenizer is None:
        return None
    get_size = getattr(tokenizer, "get_piece_size", None)
    if callable(get_size):
        size_val = get_size()
        if isinstance(size_val, int) and not isinstance(size_val, bool):
            return size_val
    vocab_attr = getattr(tokenizer, "vocab_size", None)
    if isinstance(vocab_attr, int) and not isinstance(vocab_attr, bool):
        return vocab_attr
    return None


def _load_spm_processor(spm_path: Path) -> Any:
    spm_mod = _lazy_import("sentencepiece")
    proc = spm_mod.SentencePieceProcessor()
    if hasattr(proc, "load"):
        proc.load(str(spm_path))
    else:
        proc = spm_mod.SentencePieceProcessor(model_file=str(spm_path))
    return proc


def _inspect_spm_piece_size(spm_path: Path) -> int:
    proc = _load_spm_processor(spm_path)
    piece_size = _get_tokenizer_vocab_size(proc)
    if piece_size is None or piece_size < 1:
        raise ValueError(f"Unable to determine SentencePiece vocab size from {spm_path}.")
    return piece_size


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


def _resolve_stream_checkpoint_or_hub_dir(checkpoint_dir: Path | str) -> Path:
    """Resolve a local checkpoint directory or download a Hugging Face Hub ``owner/repo``."""
    ckpt_path = Path(checkpoint_dir)
    if ckpt_path.is_symlink():
        raise ValueError(f"Checkpoint path must not be a symlink: {ckpt_path}")
    if ckpt_path.is_dir():
        return ckpt_path

    if isinstance(checkpoint_dir, str) and _is_valid_hf_repo_id(checkpoint_dir):
        try:
            hf_hub = _lazy_import("huggingface_hub")
            local_dir = Path(
                hf_hub.snapshot_download(repo_id=checkpoint_dir, ignore_patterns=["onnx/*"])
            )
        except Exception as exc:  # noqa: BLE001
            raise FileNotFoundError(
                f"Checkpoint directory not found locally and Hugging Face Hub download "
                f"for {checkpoint_dir!r} failed: {exc}"
            ) from exc
        if local_dir.is_symlink():
            raise ValueError(f"Downloaded checkpoint path must not be a symlink: {local_dir}")
        if not local_dir.is_dir():
            raise FileNotFoundError(
                f"Hugging Face Hub snapshot for {checkpoint_dir!r} did not yield a directory: "
                f"{local_dir}"
            )
        return local_dir

    raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")


def _infer_module_dtype(module: Any, default_dtype: Any) -> Any:
    params_fn = getattr(module, "parameters", None)
    if callable(params_fn):
        first_param = next(iter(params_fn()), None)
        if first_param is not None:
            param_dtype = getattr(first_param, "dtype", None)
            if param_dtype is not None:
                return param_dtype
    return default_dtype


class QuraqStreamModelRuntime:
    """Runtime wrapper for ``Quraq-Stream-0.6B`` (ParakeetEncoder + LayerNorm + CTC head).

    Supports FP32 CMI-weighted CTC loss, greedy decoding, batch inference,
    chunked streaming inference with latency telemetry, and ``safetensors``
    checkpoint roundtrip serialization.
    """

    def __init__(
        self,
        *,
        config: QuraqStreamConfig,
        encoder: Any,
        ctc_norm: Any | None = None,
        ctc_head: Any | None = None,
        feature_extractor: Any | None = None,
        tokenizer: Any | None = None,
        spm_model_path: Path | None = None,
        device: str | Any = "cpu",
        dtype: Any | None = None,
        torch_mod: Any | None = None,
    ) -> None:
        t_mod = torch_mod if torch_mod is not None else _lazy_import("torch")
        self._torch = t_mod

        actual_vocab = _get_tokenizer_vocab_size(tokenizer)
        if actual_vocab is not None:
            if actual_vocab != config.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab size ({actual_vocab}) does not match "
                    f"config.vocab_size ({config.vocab_size})."
                )
            if config.blank_id != actual_vocab:
                raise ValueError(
                    f"config.blank_id ({config.blank_id}) must equal tokenizer vocab size "
                    f"({actual_vocab}) for CTC head alignment."
                )

        self.replaced_bn_count: int = (
            convert_conv_bn_to_layer_norm(encoder, torch_mod=t_mod)
            if config.convert_bn_to_ln
            else 0
        )

        encoder_dim = _infer_encoder_dim(encoder, config)
        self.config: QuraqStreamConfig = dataclasses.replace(config, encoder_dim=encoder_dim)

        norm = ctc_norm if ctc_norm is not None else t_mod.nn.LayerNorm(encoder_dim)
        head = (
            ctc_head
            if ctc_head is not None
            else t_mod.nn.Linear(encoder_dim, self.config.num_ctc_classes)
        )
        module_cls = _get_stream_ctc_module_cls(t_mod)
        self.module: Any = module_cls(encoder=encoder, ctc_norm=norm, ctc_head=head)
        self.encoder: Any = self.module.encoder
        self.ctc_norm: Any = self.module.ctc_norm
        self.ctc_head: Any = self.module.ctc_head
        self.feature_extractor: Any | None = feature_extractor
        self.tokenizer: Any | None = tokenizer
        self.spm_model_path: Path | None = spm_model_path

        self.device: Any = t_mod.device(device) if isinstance(device, str) else device
        inferred_dtype = _infer_module_dtype(encoder, t_mod.float32)
        self.dtype: Any = dtype if dtype is not None else inferred_dtype

        self.module.to(device=self.device, dtype=self.dtype)

    @classmethod
    def from_base_model(
        cls,
        config: QuraqStreamConfig,
        *,
        spm_model_path: Path | None = None,
        device: str | Any = "cpu",
        dtype: Any | None = None,
        local_files_only: bool = False,
    ) -> QuraqStreamModelRuntime:
        """Initialize ``QuraqStreamModelRuntime`` from pretrained Parakeet checkpoint."""
        transformers_mod = _lazy_import("transformers")
        encoder = _load_parakeet_encoder_from_hf(
            config.base_model_repo,
            transformers_mod=transformers_mod,
            local_files_only=local_files_only,
        )

        fe_kwargs: dict[str, Any] = {"local_files_only": True} if local_files_only else {}
        fe_cls = (
            getattr(transformers_mod, "ParakeetFeatureExtractor", None)
            or transformers_mod.AutoFeatureExtractor
        )
        feature_extractor = fe_cls.from_pretrained(config.base_model_repo, **fe_kwargs)

        tokenizer: Any = None
        if spm_model_path is not None:
            spm_mod = _lazy_import("sentencepiece")
            tokenizer = spm_mod.SentencePieceProcessor()
            if hasattr(tokenizer, "load"):
                tokenizer.load(str(spm_model_path))
            else:
                tokenizer = spm_mod.SentencePieceProcessor(model_file=str(spm_model_path))

        return cls(
            config=config,
            encoder=encoder,
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
            spm_model_path=spm_model_path,
            device=device,
            dtype=dtype,
        )

    def encode_text(self, text: str) -> list[int]:
        """Encode ``text`` into SentencePiece token IDs."""
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer attached to QuraqStreamModelRuntime.")
        if hasattr(self.tokenizer, "encode"):
            try:
                return [int(i) for i in self.tokenizer.encode(text, out_type=int)]
            except TypeError:
                return [int(i) for i in self.tokenizer.encode(text)]
        raise RuntimeError("Attached tokenizer does not implement encode().")

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        """Decode SentencePiece token IDs into a string."""
        if not token_ids:
            return ""
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer attached to QuraqStreamModelRuntime.")
        id_list = [int(i) for i in token_ids]
        if hasattr(self.tokenizer, "decode"):
            return str(self.tokenizer.decode(id_list))
        if hasattr(self.tokenizer, "decode_ids"):
            return str(self.tokenizer.decode_ids(id_list))
        raise RuntimeError("Attached tokenizer does not implement decode().")

    def forward_logits(
        self,
        input_features: Any,
        attention_mask: Any | None = None,
        *,
        freeze_encoder: bool = False,
    ) -> tuple[Any, Any]:
        """Run encoder + CTC projection head, returning ``(logits, output_lengths)``."""
        return self.module(
            input_features,
            attention_mask=attention_mask,
            freeze_encoder=freeze_encoder,
        )

    def compute_ctc_loss(
        self,
        logits: Any,
        input_lengths: Any,
        targets: Any,
        target_lengths: Any,
        *,
        utterance_weights: Any | None = None,
    ) -> Any:
        """Compute exact float32 CTC loss with optional bounded utterance-level CMI weighting."""
        t_mod = self._torch
        f_mod = t_mod.nn.functional

        log_probs = f_mod.log_softmax(logits.float(), dim=-1).transpose(0, 1).contiguous()
        lp_device = log_probs.device
        ctc_fn = t_mod.nn.CTCLoss(
            blank=self.config.blank_id,
            zero_infinity=True,
            reduction="none",
        )
        per_utt = ctc_fn(
            log_probs,
            targets.to(device=lp_device, dtype=t_mod.long),
            input_lengths.to(device=lp_device, dtype=t_mod.long),
            target_lengths.to(device=lp_device, dtype=t_mod.long),
        )
        denom_lens = target_lengths.to(device=per_utt.device, dtype=t_mod.float32).clamp(min=1.0)
        norm_per_utt = per_utt / denom_lens

        if utterance_weights is not None:
            weights = utterance_weights.to(device=per_utt.device, dtype=t_mod.float32).clamp(
                min=0.0
            )
            return (norm_per_utt * weights).sum() / weights.sum().clamp(min=1e-6)
        return norm_per_utt.mean()

    def _extract_features_pt(
        self,
        waveforms: Sequence[Any],
        *,
        sample_rate: int,
    ) -> tuple[Any, Any | None]:
        if self.feature_extractor is None:
            raise RuntimeError("No feature_extractor attached to QuraqStreamModelRuntime.")
        padded_waveforms: list[Any] = []
        np_mod: Any | None = None
        for wav in waveforms:
            if isinstance(wav, (list, tuple)):
                wav_len = len(wav)
                if wav_len < _MIN_AUDIO_SAMPLES:
                    pad_n = _MIN_AUDIO_SAMPLES - wav_len
                    padded_waveforms.append([float(x) for x in wav] + [0.0] * pad_n)
                else:
                    padded_waveforms.append(wav)
            else:
                if np_mod is None:
                    np_mod = _lazy_import("numpy")
                arr = np_mod.asarray(wav, dtype=np_mod.float32).reshape(-1)
                arr_size = int(getattr(arr, "size", len(arr)))
                if arr_size < _MIN_AUDIO_SAMPLES:
                    padded_waveforms.append(
                        np_mod.pad(arr, (0, _MIN_AUDIO_SAMPLES - arr_size), mode="constant")
                    )
                else:
                    padded_waveforms.append(arr)
        batch = self.feature_extractor(
            padded_waveforms,
            sampling_rate=sample_rate,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = batch["input_features"].to(device=self.device, dtype=self.dtype)
        attn_mask = batch.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device=self.device)
        return input_features, attn_mask

    def transcribe_batch(
        self,
        waveforms_16k: Sequence[Any],
        sample_rate: int = 16000,
    ) -> list[str]:
        """Batch-transcribe a sequence of 1D waveforms using greedy CTC decoding."""
        sr = _require_strict_int(sample_rate, "sample_rate", min_value=1)
        if not waveforms_16k:
            return []

        prepared: list[Any] = list(waveforms_16k)
        if sr != self.config.sample_rate_hz:
            np_mod = _lazy_import("numpy")
            prepared = [
                _resample_waveform_linear(
                    np_mod.asarray(wav, dtype=np_mod.float32),
                    sr,
                    self.config.sample_rate_hz,
                    np_mod,
                )
                for wav in prepared
            ]
            sr = self.config.sample_rate_hz

        was_training = bool(getattr(self.module, "training", False))
        self.module.eval()
        try:
            with self._torch.no_grad():
                input_features, attn_mask = self._extract_features_pt(prepared, sample_rate=sr)
                logits, output_lengths = self.forward_logits(
                    input_features, attention_mask=attn_mask
                )
                return ctc_greedy_decode(
                    logits,
                    output_lengths,
                    self.config.blank_id,
                    self.decode_ids,
                )
        finally:
            self.module.train(was_training)

    def transcribe_streaming_chunked(
        self,
        waveform_16k: Any,
        chunk_s: float | None = None,
        left_context_s: float | None = None,
        right_context_s: float | None = None,
    ) -> tuple[str, dict[str, float]]:
        """Transcribe a single 16 kHz waveform in fixed-step chunks with left/right context.

        Returns ``(transcript, latency_stats)`` where ``latency_stats`` includes
        ``mean_chunk_ms``, ``p95_chunk_ms``, ``rtfx``, ``num_chunks``,
        ``audio_duration_s``, and ``total_compute_ms``.
        """
        eff_chunk_s = _require_finite_float(
            self.config.chunk_duration_s if chunk_s is None else chunk_s,
            "chunk_s",
            min_value=0.0,
            strict_min=True,
        )
        eff_left_s = _require_finite_float(
            self.config.left_context_s if left_context_s is None else left_context_s,
            "left_context_s",
            min_value=0.0,
        )
        eff_right_s = _require_finite_float(
            self.config.right_context_s if right_context_s is None else right_context_s,
            "right_context_s",
            min_value=0.0,
        )

        sr = self.config.sample_rate_hz
        total_samples = len(waveform_16k)
        if total_samples == 0:
            return (
                "",
                {
                    "num_chunks": 0.0,
                    "audio_duration_s": 0.0,
                    "total_compute_ms": 0.0,
                    "mean_chunk_ms": 0.0,
                    "p95_chunk_ms": 0.0,
                    "rtfx": 0.0,
                },
            )

        chunk_samples = max(1, int(round(eff_chunk_s * sr)))
        left_samples = int(round(eff_left_s * sr))
        right_samples = int(round(eff_right_s * sr))
        frame_rate = self.config.encoder_frame_rate_hz

        emitted_frame_ids: list[int] = []
        emitted_global_end = 0
        chunk_latencies_ms: list[float] = []

        was_training = bool(getattr(self.module, "training", False))
        self.module.eval()
        try:
            with self._torch.no_grad():
                for pos in range(0, total_samples, chunk_samples):
                    end = min(total_samples, pos + chunk_samples)
                    win_start = max(0, pos - left_samples)
                    win_end = min(total_samples, end + right_samples)
                    window_wav = waveform_16k[win_start:win_end]

                    t0 = time.perf_counter()
                    input_features, attn_mask = self._extract_features_pt(
                        [window_wav], sample_rate=sr
                    )
                    logits, output_lengths = self.forward_logits(
                        input_features, attention_mask=attn_mask
                    )
                    if self.device.type == "cuda" and hasattr(self._torch.cuda, "synchronize"):
                        self._torch.cuda.synchronize(self.device)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    chunk_latencies_ms.append(elapsed_ms)

                    out_rows = _extract_argmax_sequences(logits, output_lengths)
                    win_ids = out_rows[0]
                    out_len = len(win_ids)
                    if out_len > 0:
                        win_start_f = int(round(float(win_start) * frame_rate / float(sr)))
                        g_end = (
                            win_start_f + out_len
                            if end == total_samples
                            else int(round(float(end) * frame_rate / float(sr)))
                        )
                        local_start = max(0, emitted_global_end - win_start_f)
                        local_end = min(out_len, g_end - win_start_f)
                        if local_end > local_start:
                            emitted_frame_ids.extend(win_ids[local_start:local_end])
                            emitted_global_end = max(emitted_global_end, win_start_f + local_end)
        finally:
            self.module.train(was_training)

        collapsed = _ctc_collapse_frame_ids(emitted_frame_ids, self.config.blank_id)
        transcript = "" if not collapsed else self.decode_ids(collapsed)

        audio_duration_s = float(total_samples) / float(sr)
        total_compute_ms = float(sum(chunk_latencies_ms))
        mean_chunk_ms = total_compute_ms / float(len(chunk_latencies_ms))
        p95_chunk_ms = _percentile(chunk_latencies_ms, 95.0)
        rtfx = audio_duration_s / max(total_compute_ms / 1000.0, 1e-9)

        stats: dict[str, float] = {
            "num_chunks": float(len(chunk_latencies_ms)),
            "audio_duration_s": audio_duration_s,
            "total_compute_ms": total_compute_ms,
            "mean_chunk_ms": mean_chunk_ms,
            "p95_chunk_ms": p95_chunk_ms,
            "rtfx": rtfx,
        }
        return transcript, stats

    def save_pretrained(
        self,
        output_dir: Path | str,
        *,
        atomic: bool = True,
    ) -> Path:
        """Persist weights (``safetensors``), JSON config, SPM model, and feature extractor."""
        target_dir = Path(output_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        safetensors_torch = _lazy_import("safetensors.torch")

        staging_dir = (
            target_dir.parent / f".{target_dir.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            if atomic
            else target_dir
        )
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. QuraqStreamConfig JSON
            (staging_dir / _STREAM_CONFIG_FILENAME).write_text(
                json.dumps(self.config.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )

            # 2. Model weights in safetensors
            state_dict = {
                k: v.detach().cpu().contiguous() for k, v in self.module.state_dict().items()
            }
            safetensors_torch.save_file(state_dict, str(staging_dir / _MODEL_WEIGHTS_FILENAME))

            # 3. Encoder config JSON (enables offline reconstruction without HF hub)
            enc_cfg = getattr(self.encoder, "config", None)
            if enc_cfg is not None:
                if hasattr(enc_cfg, "to_dict"):
                    enc_payload = enc_cfg.to_dict()
                    (staging_dir / _ENCODER_CONFIG_FILENAME).write_text(
                        json.dumps(enc_payload, ensure_ascii=False, indent=2, sort_keys=True)
                        + "\n",
                        encoding="utf-8",
                    )
                elif isinstance(enc_cfg, Mapping):
                    (staging_dir / _ENCODER_CONFIG_FILENAME).write_text(
                        json.dumps(dict(enc_cfg), ensure_ascii=False, indent=2, sort_keys=True)
                        + "\n",
                        encoding="utf-8",
                    )

            # 4. Feature extractor config
            if self.feature_extractor is not None:
                if hasattr(self.feature_extractor, "save_pretrained"):
                    self.feature_extractor.save_pretrained(str(staging_dir))
                elif hasattr(self.feature_extractor, "to_dict"):
                    (staging_dir / "preprocessor_config.json").write_text(
                        json.dumps(
                            self.feature_extractor.to_dict(),
                            ensure_ascii=False,
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )

            # 5. SentencePiece model artifact
            spm_dst = staging_dir / _SPM_MODEL_FILENAME
            if self.spm_model_path is not None and self.spm_model_path.is_file():
                if self.spm_model_path.resolve() != spm_dst.resolve():
                    shutil.copy2(self.spm_model_path, spm_dst)
            elif self.tokenizer is not None and hasattr(self.tokenizer, "serialized_model_proto"):
                proto = self.tokenizer.serialized_model_proto()
                if isinstance(proto, (bytes, bytearray)) and proto:
                    spm_dst.write_bytes(bytes(proto))

            if atomic:
                _atomic_dir_commit(staging_dir, target_dir)
        except Exception:
            if atomic and staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        return target_dir

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: Path | str,
        *,
        device: str | Any = "cpu",
        dtype: Any | None = None,
        encoder_factory: Callable[[dict[str, Any]], Any] | None = None,
        feature_extractor_factory: Callable[[Path], Any] | None = None,
        tokenizer_factory: Callable[[Path], Any] | None = None,
        torch_mod: Any | None = None,
    ) -> QuraqStreamModelRuntime:
        """Load a saved ``Quraq-Stream`` checkpoint from a local dir or HF Hub ``owner/repo``."""
        ckpt_path = _resolve_stream_checkpoint_or_hub_dir(checkpoint_dir)

        cfg_path = ckpt_path / _STREAM_CONFIG_FILENAME
        weights_path = ckpt_path / _MODEL_WEIGHTS_FILENAME
        if not cfg_path.is_file():
            raise ValueError(f"Checkpoint '{ckpt_path}' is missing '{_STREAM_CONFIG_FILENAME}'.")
        if not weights_path.is_file():
            raise ValueError(f"Checkpoint '{ckpt_path}' is missing '{_MODEL_WEIGHTS_FILENAME}'.")

        stream_cfg = QuraqStreamConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        enc_cfg_path = ckpt_path / _ENCODER_CONFIG_FILENAME
        enc_cfg_dict: dict[str, Any] = (
            json.loads(enc_cfg_path.read_text(encoding="utf-8")) if enc_cfg_path.is_file() else {}
        )

        if encoder_factory is not None:
            encoder = encoder_factory(enc_cfg_dict)
        else:
            transformers_mod = _lazy_import("transformers")
            if enc_cfg_dict and hasattr(transformers_mod, "ParakeetEncoderConfig"):
                enc_cfg_obj = transformers_mod.ParakeetEncoderConfig.from_dict(enc_cfg_dict)
                encoder = transformers_mod.ParakeetEncoder(enc_cfg_obj)
            else:
                encoder = _load_parakeet_encoder_from_hf(
                    stream_cfg.base_model_repo,
                    transformers_mod=transformers_mod,
                    local_files_only=False,
                )

        feature_extractor: Any = None
        if feature_extractor_factory is not None:
            feature_extractor = feature_extractor_factory(ckpt_path)
        elif (ckpt_path / "preprocessor_config.json").is_file():
            transformers_mod = _lazy_import("transformers")
            fe_cls = (
                getattr(transformers_mod, "ParakeetFeatureExtractor", None)
                or transformers_mod.AutoFeatureExtractor
            )
            feature_extractor = fe_cls.from_pretrained(str(ckpt_path), local_files_only=True)

        spm_path = ckpt_path / _SPM_MODEL_FILENAME
        tokenizer: Any = None
        if tokenizer_factory is not None:
            tokenizer = tokenizer_factory(ckpt_path)
        elif spm_path.is_file():
            spm_mod = _lazy_import("sentencepiece")
            tokenizer = spm_mod.SentencePieceProcessor()
            if hasattr(tokenizer, "load"):
                tokenizer.load(str(spm_path))
            else:
                tokenizer = spm_mod.SentencePieceProcessor(model_file=str(spm_path))

        runtime = cls(
            config=stream_cfg,
            encoder=encoder,
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
            spm_model_path=spm_path if spm_path.is_file() else None,
            device="cpu",
            dtype=None,
            torch_mod=torch_mod,
        )

        safetensors_torch = _lazy_import("safetensors.torch")
        state_dict = safetensors_torch.load_file(str(weights_path), device="cpu")
        runtime.module.load_state_dict(state_dict, strict=True)

        t_mod = runtime._torch
        runtime.device = t_mod.device(device) if isinstance(device, str) else device
        runtime.dtype = dtype if dtype is not None else t_mod.float32
        to_kwargs: dict[str, Any] = {"device": runtime.device}
        if dtype is not None:
            to_kwargs["dtype"] = runtime.dtype
        runtime.module.to(**to_kwargs)
        return runtime


# ---------------------------------------------------------------------------
# 6. StreamTrainConfig, Clean-Room Gates & multi-GPU DDP Training Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StreamTrainConfig:
    """Strictly validated training configuration for ``Quraq-Stream-0.6B`` CTC."""

    train_manifest: Path
    output_dir: Path
    val_manifest: Path | None = None
    base_model_repo: str = _DEFAULT_BASE_MODEL_REPO
    spm_model_path: Path | None = None
    resume_from: Path | None = None
    data_mix_config: Path | None = None
    policy_mode: PolicyMode = PolicyMode.COMMERCIAL_CLEAN
    require_non_sanctioned: bool = True
    audio_root: Path | None = None
    val_audio_root: Path | None = None
    vocab_size: int = 4096
    convert_bn_to_ln: bool = True
    chunk_duration_s: float = 0.32
    left_context_s: float = 2.0
    right_context_s: float = 0.16
    sample_rate_hz: int = 16000
    max_epochs: int = 10
    max_steps: int | None = None
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 3e-4
    ctc_head_lr_scale: float = 5.0
    weight_decay: float = 0.01
    warmup_steps: int = 500
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0
    freeze_encoder_steps: int = 0
    utterance_cmi_weighting: bool = True
    max_utterance_cmi_weight: float = 3.0
    spec_augment: bool = True
    freq_mask_param: int = 27
    num_freq_masks: int = 2
    time_mask_param: int = 40
    num_time_masks: int = 2
    augment_preset: StreamAugmentPreset = "none"
    augment_prob: float = 0.0
    min_audio_duration_s: float = 0.5
    max_audio_duration_s: float = 28.0
    log_every_steps: int = 10
    eval_every_steps: int = 250
    save_every_steps: int = 500
    num_workers: int = 4
    seed: int = 42

    def __post_init__(self) -> None:
        self.validate()

    @property
    def resolved_audio_root(self) -> Path:
        return self.audio_root if self.audio_root is not None else self.train_manifest.parent

    @property
    def resolved_val_audio_root(self) -> Path | None:
        if self.val_audio_root is not None:
            return self.val_audio_root
        if self.val_manifest is not None:
            return self.val_manifest.parent
        return None

    def to_stream_config(self) -> QuraqStreamConfig:
        """Build the corresponding ``QuraqStreamConfig``."""
        return QuraqStreamConfig(
            base_model_repo=self.base_model_repo,
            vocab_size=self.vocab_size,
            blank_id=self.vocab_size,
            convert_bn_to_ln=self.convert_bn_to_ln,
            chunk_duration_s=self.chunk_duration_s,
            left_context_s=self.left_context_s,
            right_context_s=self.right_context_s,
            sample_rate_hz=self.sample_rate_hz,
        )

    def validate(self) -> None:
        """Strictly validate all numeric bounds, paths, and policy flags."""
        if not isinstance(self.train_manifest, Path) or not str(self.train_manifest).strip():
            raise ValueError("train_manifest must be a non-empty Path.")
        if not isinstance(self.output_dir, Path) or not str(self.output_dir).strip():
            raise ValueError("output_dir must be a non-empty Path.")
        for opt_name, opt_path in (
            ("val_manifest", self.val_manifest),
            ("spm_model_path", self.spm_model_path),
            ("data_mix_config", self.data_mix_config),
            ("audio_root", self.audio_root),
            ("val_audio_root", self.val_audio_root),
        ):
            if opt_path is not None and (
                not isinstance(opt_path, Path) or not str(opt_path).strip()
            ):
                raise ValueError(f"{opt_name} must be a non-empty Path or None.")

        if self.resume_from is not None:
            _validate_safe_dir_path(self.resume_from, "resume_from")

        _require_non_empty_str(self.base_model_repo, "base_model_repo")
        if not isinstance(self.policy_mode, PolicyMode):
            raise ValueError(
                f"policy_mode must be a PolicyMode enum member, got {self.policy_mode!r}."
            )
        _require_bool(self.require_non_sanctioned, "require_non_sanctioned")
        _require_bool(self.convert_bn_to_ln, "convert_bn_to_ln")
        _require_bool(self.utterance_cmi_weighting, "utterance_cmi_weighting")
        _require_bool(self.spec_augment, "spec_augment")

        _require_strict_int(self.vocab_size, "vocab_size", min_value=32)
        _require_finite_float(
            self.chunk_duration_s, "chunk_duration_s", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.left_context_s, "left_context_s", min_value=0.0)
        _require_finite_float(self.right_context_s, "right_context_s", min_value=0.0)
        _require_strict_int(self.sample_rate_hz, "sample_rate_hz", min_value=1)

        _require_strict_int(self.max_epochs, "max_epochs", min_value=1)
        if self.max_steps is not None:
            _require_strict_int(self.max_steps, "max_steps", min_value=1)
        _require_strict_int(self.batch_size, "batch_size", min_value=1)
        _require_strict_int(self.grad_accum_steps, "grad_accum_steps", min_value=1)

        _require_finite_float(self.learning_rate, "learning_rate", min_value=0.0, strict_min=True)
        _require_finite_float(
            self.ctc_head_lr_scale, "ctc_head_lr_scale", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.weight_decay, "weight_decay", min_value=0.0)
        _require_strict_int(self.warmup_steps, "warmup_steps", min_value=0)
        _require_finite_float(self.min_lr_ratio, "min_lr_ratio", min_value=0.0, max_value=1.0)
        _require_finite_float(self.max_grad_norm, "max_grad_norm", min_value=0.0, strict_min=True)
        _require_strict_int(self.freeze_encoder_steps, "freeze_encoder_steps", min_value=0)
        _require_finite_float(
            self.max_utterance_cmi_weight, "max_utterance_cmi_weight", min_value=1.0
        )

        _require_strict_int(self.freq_mask_param, "freq_mask_param", min_value=0)
        _require_strict_int(self.num_freq_masks, "num_freq_masks", min_value=0)
        _require_strict_int(self.time_mask_param, "time_mask_param", min_value=0)
        _require_strict_int(self.num_time_masks, "num_time_masks", min_value=0)

        _validate_stream_augment_preset(self.augment_preset)
        _require_finite_float(self.augment_prob, "augment_prob", min_value=0.0, max_value=1.0)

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

        _require_strict_int(self.log_every_steps, "log_every_steps", min_value=1)
        _require_strict_int(self.eval_every_steps, "eval_every_steps", min_value=1)
        _require_strict_int(self.save_every_steps, "save_every_steps", min_value=1)
        _require_strict_int(self.num_workers, "num_workers", min_value=0)
        _require_strict_int(self.seed, "seed")


def _check_base_model_gate(
    model_repo: str,
    *,
    policy_mode: PolicyMode,
    require_non_sanctioned: bool,
    subject_label: str = "Base model",
) -> None:
    model_report = validate_base_model(
        model_repo,
        policy_mode=policy_mode,
        require_non_sanctioned=require_non_sanctioned,
    )
    if not model_report.passed:
        reasons = "; ".join(f"[{v.code}] {v.message}" for v in model_report.violations)
        raise TrainingGateError(
            f"{subject_label} {model_repo!r} failed license/sanctions gate "
            f"(policy_mode={policy_mode.value!r}, "
            f"require_non_sanctioned={require_non_sanctioned}): {reasons}"
        )


def _validate_stream_resume_dir(resume_from: Path) -> tuple[Path, QuraqStreamConfig]:
    if resume_from.is_symlink():
        raise ValueError(f"Resume checkpoint path must not be a symlink: {resume_from}")
    if not resume_from.is_dir():
        raise FileNotFoundError(f"Resume checkpoint directory not found: {resume_from}")
    resolved = resume_from.resolve(strict=True)
    cfg_path = resolved / _STREAM_CONFIG_FILENAME
    if not cfg_path.is_file():
        raise ValueError(
            f"Resume checkpoint directory '{resolved}' is missing '{_STREAM_CONFIG_FILENAME}'."
        )
    if not (resolved / _MODEL_WEIGHTS_FILENAME).is_file():
        raise ValueError(
            f"Resume checkpoint directory '{resolved}' is missing '{_MODEL_WEIGHTS_FILENAME}'."
        )
    resume_cfg = QuraqStreamConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    return resolved, resume_cfg


def validate_stream_training_gates(config: StreamTrainConfig) -> LicenseAuditReport | None:
    """Enforce Clean-Room base-model, resume checkpoint, and optional data-mix gates."""
    config.validate()

    _check_base_model_gate(
        config.base_model_repo,
        policy_mode=config.policy_mode,
        require_non_sanctioned=config.require_non_sanctioned,
        subject_label="Base model",
    )

    if config.resume_from is not None:
        if config.resume_from.is_symlink():
            raise ValueError(f"Resume checkpoint path must not be a symlink: {config.resume_from}")
        cfg_file = config.resume_from / _STREAM_CONFIG_FILENAME
        if config.resume_from.is_dir() and cfg_file.is_file():
            resume_cfg = QuraqStreamConfig.from_dict(
                json.loads(cfg_file.read_text(encoding="utf-8"))
            )
            _check_base_model_gate(
                resume_cfg.base_model_repo,
                policy_mode=config.policy_mode,
                require_non_sanctioned=config.require_non_sanctioned,
                subject_label="Resume checkpoint base model",
            )

    if config.data_mix_config is None:
        return None

    mix_report = load_and_validate_mix_yaml(config.data_mix_config)
    if not mix_report.passed:
        reasons = "; ".join(f"[{v.code}] {v.message}" for v in mix_report.violations)
        raise TrainingGateError(
            f"Data mix config '{config.data_mix_config}' failed Clean-Room license gate: {reasons}"
        )
    if mix_report.policy_mode is not config.policy_mode:
        raise TrainingGateError(
            f"Data mix config '{config.data_mix_config}' declares "
            f"policy_mode={mix_report.policy_mode.value!r}, which does not match "
            f"run policy_mode={config.policy_mode.value!r}."
        )
    if config.require_non_sanctioned and any(
        w.code == "SANCTIONS_VENDOR_RISK_ACCEPTED" for w in mix_report.warnings
    ):
        raise TrainingGateError(
            f"Data mix config '{config.data_mix_config}' accepted a sanctioned vendor "
            f"model while run require_non_sanctioned=True."
        )
    return mix_report


def _load_audio_segment(
    entry: AudioManifestEntry,
    *,
    audio_root: Path,
    np_mod: Any,
    sf_mod: Any,
    target_sr: int,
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


class _StreamManifestDataset:
    def __init__(self, entries: Sequence[AudioManifestEntry]) -> None:
        self._entries = list(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, idx: int) -> AudioManifestEntry:
        return self._entries[idx]


def _validate_stream_augment_preset(preset: object) -> StreamAugmentPreset:
    if not isinstance(preset, str):
        raise ValueError(f"augment_preset must be a string, got {type(preset).__name__}.")
    if "\x00" in preset or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in preset):
        raise ValueError("augment_preset must not contain control characters.")
    if preset == "none":
        return "none"
    if preset == "mild":
        return "mild"
    if preset == "robust_telephony":
        return "robust_telephony"
    allowed = ", ".join(sorted(_VALID_STREAM_AUGMENT_PRESETS))
    raise ValueError(f"augment_preset must be one of {{{allowed}}}, got {preset!r}.")


def _resolve_stream_augment_config(
    preset: StreamAugmentPreset,
    prob: float,
    *,
    max_output_duration_s: float = 30.0,
) -> AudioAugmentConfig | None:
    """Resolve streaming waveform augmentation preset into ``AudioAugmentConfig`` or ``None``."""
    valid_preset = _validate_stream_augment_preset(preset)
    valid_prob = _require_finite_float(prob, "augment_prob", min_value=0.0, max_value=1.0)
    max_dur = _require_finite_float(
        max_output_duration_s, "max_output_duration_s", min_value=0.0, strict_min=True
    )
    if valid_preset == "none" or valid_prob <= 0.0:
        return None
    if valid_preset == "robust_telephony":
        return dataclasses.replace(
            AudioAugmentConfig.training_robust_preset(prob=valid_prob),
            max_output_duration_s=max_dur,
        )
    return AudioAugmentConfig(
        prob=valid_prob,
        speed_prob=0.35,
        speed_min=0.92,
        speed_max=1.08,
        noise_prob=0.40,
        snr_db_min=12.0,
        snr_db_max=28.0,
        bandpass_prob=0.10,
        reverb_prob=0.15,
        gain_prob=0.35,
        gain_db_min=-4.0,
        gain_db_max=4.0,
        time_drop_prob=0.10,
        telephony_codec_prob=0.0,
        speakerphone_echo_prob=0.0,
        voip_plc_prob=0.0,
        max_output_duration_s=max_dur,
    )


class _StreamWaveformAugmenter:
    """Top-level picklable waveform augmenter safe under ``spawn`` DataLoader workers.

    Lazily initializes a per-worker deterministic ``random.Random`` generator
    seeded from ``seed`` and the PyTorch worker identity so ``num_workers > 0``
    produces reproducible, decorrelated telephony robustness augmentations.
    """

    def __init__(
        self,
        preset: StreamAugmentPreset = "none",
        prob: float = 0.0,
        seed: int = 42,
        *,
        max_output_duration_s: float = 30.0,
    ) -> None:
        self.preset: StreamAugmentPreset = _validate_stream_augment_preset(preset)
        self.prob: float = _require_finite_float(prob, "prob", min_value=0.0, max_value=1.0)
        self.seed: int = _require_strict_int(seed, "seed")
        self.max_output_duration_s: float = _require_finite_float(
            max_output_duration_s, "max_output_duration_s", min_value=0.0, strict_min=True
        )
        self._augment_config: AudioAugmentConfig | None = _resolve_stream_augment_config(
            self.preset,
            self.prob,
            max_output_duration_s=self.max_output_duration_s,
        )
        self._rng: random.Random | None = None
        self._worker_rng_pid: int | None = None
        self._worker_rng_id: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_rng"] = None
        state["_worker_rng_pid"] = None
        state["_worker_rng_id"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._rng = None
        self._worker_rng_pid = None
        self._worker_rng_id = None

    def _ensure_worker_rng(self) -> random.Random:
        worker_info: Any = None
        try:
            data_mod = _lazy_import("torch.utils.data")
            get_worker_info = getattr(data_mod, "get_worker_info", None)
            if callable(get_worker_info):
                worker_info = get_worker_info()
        except ImportError:
            worker_info = None

        worker_id = int(worker_info.id) if worker_info is not None else -1
        cur_pid = os.getpid()
        if self._rng is None or self._worker_rng_id != worker_id or self._worker_rng_pid != cur_pid:
            if worker_info is not None:
                worker_seed = int(getattr(worker_info, "seed", 0))
                eff_seed = (worker_seed + self.seed * 1_000_003 + worker_id * 97) % (2**32)
            else:
                eff_seed = self.seed % (2**32)
            self._rng = random.Random(eff_seed)  # noqa: S311
            self._worker_rng_id = worker_id
            self._worker_rng_pid = cur_pid
        return self._rng

    def __call__(self, waveform: Any, sample_rate: int) -> Any:
        if self._augment_config is None:
            return waveform
        rng = self._ensure_worker_rng()
        sample_rng = random.Random(rng.randrange(0, 2**32))  # noqa: S311
        return augment_waveform(waveform, sample_rate, self._augment_config, rng=sample_rng)


class _StreamCTCCollator:
    """Picklable collator turning manifest entries into Parakeet mel features + CTC targets.

    Safe under ``multiprocessing_context="spawn"`` (``num_workers > 0``): stores only
    picklable ``spm_model_path`` / ``spm_model_bytes`` (never capturing a SWIG
    ``SentencePieceProcessor`` or ``QuraqStreamModelRuntime``) and lazily initializes the
    SentencePiece processor inside each worker process.
    """

    def __init__(
        self,
        *,
        feature_extractor: Any,
        audio_root: Path,
        sample_rate_hz: int,
        is_train: bool,
        utterance_cmi_weighting: bool,
        max_utterance_cmi_weight: float,
        spm_model_path: Path | None = None,
        spm_model_bytes: bytes | None = None,
        encode_fn: Callable[[str], list[int]] | None = None,
        augment_fn: Callable[[Any, int], Any] | None = None,
    ) -> None:
        if spm_model_path is None and spm_model_bytes is None and encode_fn is None:
            raise ValueError(
                "_StreamCTCCollator requires spm_model_path, spm_model_bytes, or encode_fn."
            )
        self._feature_extractor = feature_extractor
        self._spm_model_path = spm_model_path
        self._spm_model_bytes = spm_model_bytes
        self._encode_fn = encode_fn
        self._sp_processor: Any | None = None
        self._audio_root = audio_root
        self._sample_rate_hz = sample_rate_hz
        self._is_train = is_train
        self._utterance_cmi_weighting = utterance_cmi_weighting
        self._max_utterance_cmi_weight = max_utterance_cmi_weight
        self._augment_fn = augment_fn

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_sp_processor"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._sp_processor = None

    def _encode_text(self, text: str) -> list[int]:
        if self._encode_fn is not None:
            return [int(i) for i in self._encode_fn(text)]
        if self._sp_processor is None:
            spm_mod = _lazy_import("sentencepiece")
            proc = spm_mod.SentencePieceProcessor()
            if self._spm_model_path is not None:
                if hasattr(proc, "load"):
                    proc.load(str(self._spm_model_path))
                else:
                    proc = spm_mod.SentencePieceProcessor(model_file=str(self._spm_model_path))
            elif self._spm_model_bytes is not None:
                if hasattr(proc, "load_from_serialized_proto"):
                    proc.load_from_serialized_proto(self._spm_model_bytes)
                else:
                    proc = spm_mod.SentencePieceProcessor(model_proto=self._spm_model_bytes)
            self._sp_processor = proc
        try:
            return [int(i) for i in self._sp_processor.encode(text, out_type=int)]
        except TypeError:
            return [int(i) for i in self._sp_processor.encode(text)]

    def __call__(self, entries: Sequence[AudioManifestEntry]) -> dict[str, Any]:
        if not entries:
            raise ValueError("Cannot collate an empty batch of AudioManifestEntry.")

        torch_mod = _lazy_import("torch")
        np_mod = _lazy_import("numpy")
        sf_mod = _lazy_import("soundfile")

        waveforms: list[Any] = []
        flat_targets: list[int] = []
        target_lengths: list[int] = []
        utt_weights: list[float] = []

        for entry in entries:
            wav = _load_audio_segment(
                entry,
                audio_root=self._audio_root,
                np_mod=np_mod,
                sf_mod=sf_mod,
                target_sr=self._sample_rate_hz,
            )
            if self._is_train and self._augment_fn is not None:
                wav = self._augment_fn(wav, self._sample_rate_hz)
            waveforms.append(wav)

            tok_ids = self._encode_text(entry.text.strip())
            if not tok_ids:
                raise ValueError(f"Tokenizer produced 0 target tokens for entry {entry.id!r}.")
            flat_targets.extend(tok_ids)
            target_lengths.append(len(tok_ids))

            if self._utterance_cmi_weighting:
                utt_weights.append(
                    compute_entry_cmi_weight(
                        entry,
                        max_utterance_cmi_weight=self._max_utterance_cmi_weight,
                    )
                )
            else:
                utt_weights.append(1.0)

        feat_batch = self._feature_extractor(
            waveforms,
            sampling_rate=self._sample_rate_hz,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_features": feat_batch["input_features"],
            "attention_mask": feat_batch.get("attention_mask"),
            "targets": torch_mod.tensor(flat_targets, dtype=torch_mod.long),
            "target_lengths": torch_mod.tensor(target_lengths, dtype=torch_mod.long),
            "utterance_weights": torch_mod.tensor(utt_weights, dtype=torch_mod.float32),
        }


def _build_stream_optimizer_param_groups(
    module: Any,
    config: StreamTrainConfig,
) -> list[dict[str, Any]]:
    enc_decay: list[Any] = []
    enc_no_decay: list[Any] = []
    head_decay: list[Any] = []
    head_no_decay: list[Any] = []

    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith(("ctc_head.", "ctc_norm."))
        is_no_decay = param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower()
        if is_head:
            (head_no_decay if is_no_decay else head_decay).append(param)
        else:
            (enc_no_decay if is_no_decay else enc_decay).append(param)

    groups: list[dict[str, Any]] = []
    if enc_decay:
        groups.append(
            {
                "params": enc_decay,
                "lr": config.learning_rate,
                "weight_decay": config.weight_decay,
                "lr_scale": 1.0,
                "is_encoder": True,
            }
        )
    if enc_no_decay:
        groups.append(
            {
                "params": enc_no_decay,
                "lr": config.learning_rate,
                "weight_decay": 0.0,
                "lr_scale": 1.0,
                "is_encoder": True,
            }
        )
    head_lr = config.learning_rate * config.ctc_head_lr_scale
    if head_decay:
        groups.append(
            {
                "params": head_decay,
                "lr": head_lr,
                "weight_decay": config.weight_decay,
                "lr_scale": config.ctc_head_lr_scale,
                "is_encoder": False,
            }
        )
    if head_no_decay:
        groups.append(
            {
                "params": head_no_decay,
                "lr": head_lr,
                "weight_decay": 0.0,
                "lr_scale": config.ctc_head_lr_scale,
                "is_encoder": False,
            }
        )
    if not groups:
        raise ValueError("No trainable parameters found in Quraq-Stream CTC model.")
    return groups


def _clip_grad_norm_safe(
    trainable_params: Sequence[Any],
    max_grad_norm: float,
    *,
    torch_mod: Any,
) -> float:
    """Clip gradient norms with ``error_if_nonfinite=True`` to prevent NaN weight poisoning."""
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


def _append_metrics_jsonl(metrics_path: Path, record: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
        fh.write("\n")


def _evaluate_stream_val_loss(
    *,
    ddp_module: Any,
    runtime: QuraqStreamModelRuntime,
    val_loader: Any,
    device: Any,
    model_dtype: Any,
    world_size: int,
    torch_mod: Any,
    dist_mod: Any,
) -> float | None:
    ddp_module.eval()
    total_loss = torch_mod.zeros(1, device=device, dtype=torch_mod.float64)
    total_weight = torch_mod.zeros(1, device=device, dtype=torch_mod.float64)

    amp_ctx = (
        torch_mod.amp.autocast("cuda", dtype=torch_mod.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    with torch_mod.no_grad():
        for batch in val_loader:
            input_features = batch["input_features"].to(
                device=device, dtype=model_dtype, non_blocking=True
            )
            attn_mask = batch["attention_mask"]
            if attn_mask is not None:
                attn_mask = attn_mask.to(device=device, non_blocking=True)
            targets = batch["targets"].to(device=device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device=device, non_blocking=True)
            utt_weights = batch["utterance_weights"].to(device=device, non_blocking=True)

            with amp_ctx:
                logits, output_lengths = ddp_module(input_features, attention_mask=attn_mask)
            loss = runtime.compute_ctc_loss(
                logits,
                output_lengths,
                targets,
                target_lengths,
                utterance_weights=utt_weights,
            )
            batch_w = utt_weights.detach().double().sum()
            total_loss += loss.detach().double() * batch_w
            total_weight += batch_w

    if world_size > 1:
        dist_mod.all_reduce(total_loss, op=dist_mod.ReduceOp.SUM)
        dist_mod.all_reduce(total_weight, op=dist_mod.ReduceOp.SUM)

    ddp_module.train()
    w_val = float(total_weight.item())
    if w_val <= 0.0:
        return None
    val = float(total_loss.item() / w_val)
    return val if math.isfinite(val) else None


def train_quraq_stream(
    config: StreamTrainConfig,
    augment_fn: Callable[[Any, int], Any] | None = None,
) -> dict[str, Any]:
    """Train ``Quraq-Stream-0.6B`` (FastConformer + LayerNorm + Trilingual CTC).

    Enforces Clean-Room license gates (rejecting ``InflexionLab/Aralas``, RED/eval-only
    datasets, and sanctioned models) BEFORE touching GPUs or initializing DDP. Supports
    single-GPU and ``torchrun`` multi-GPU BF16 DDP training with ``DistributedSampler``,
    ``spawn`` DataLoader workers, optional encoder freeze warmup, SpecAugment, cosine LR,
    finite gradient clipping, JSONL telemetry, and atomic ``best/`` + ``final/`` saves.
    """
    mix_report = validate_stream_training_gates(config)

    resolved_resume: Path | None = None
    if config.resume_from is not None:
        resolved_resume, resume_stream_cfg = _validate_stream_resume_dir(config.resume_from)
        _check_base_model_gate(
            resume_stream_cfg.base_model_repo,
            policy_mode=config.policy_mode,
            require_non_sanctioned=config.require_non_sanctioned,
            subject_label="Resume checkpoint base model",
        )

    if not config.train_manifest.is_file():
        raise FileNotFoundError(f"Training manifest not found: {config.train_manifest}")
    if config.val_manifest is not None and not config.val_manifest.is_file():
        raise FileNotFoundError(f"Validation manifest not found: {config.val_manifest}")

    train_entries = [
        entry
        for entry in read_manifest_jsonl(
            config.train_manifest, allowed_root=config.resolved_audio_root
        )
        if config.min_audio_duration_s <= entry.duration_s <= config.max_audio_duration_s
    ]
    if not train_entries:
        raise ValueError(
            f"No training entries in {config.train_manifest} within duration range "
            f"[{config.min_audio_duration_s}, {config.max_audio_duration_s}]s."
        )

    val_entries: list[AudioManifestEntry] = []
    if config.val_manifest is not None:
        val_entries = [
            entry
            for entry in read_manifest_jsonl(
                config.val_manifest, allowed_root=config.resolved_val_audio_root
            )
            if config.min_audio_duration_s <= entry.duration_s <= config.max_audio_duration_s
        ]

    allowed_declared = mix_report.checked_datasets if mix_report is not None else ()
    mix_warnings = mix_report.warnings if mix_report is not None else ()
    allow_rd_only_aralas = any(w.code == "ARALAS_RD_ONLY_ACTIVE" for w in mix_warnings)
    allow_non_commercial_rd = any(w.code == "RED_DATASET_RD_ONLY" for w in mix_warnings)
    allow_share_alike = any(w.code == "SHARE_ALIKE_ALLOWED_OPEN_SA" for w in mix_warnings)
    approved_yellow = tuple(w.subject for w in mix_warnings if w.code == "YELLOW_LEGAL_APPROVED")

    validate_manifest_license_gates(
        train_entries,
        policy_mode=config.policy_mode,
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
            policy_mode=config.policy_mode,
            allow_rd_only_aralas=allow_rd_only_aralas,
            allow_share_alike=allow_share_alike,
            allow_non_commercial_rd=allow_non_commercial_rd,
            approved_yellow_datasets=approved_yellow,
            allowed_declared_datasets=allowed_declared,
            split_role="eval",
        )

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    torch_mod = _lazy_import("torch")
    dist_mod = _lazy_import("torch.distributed")
    data_mod = _lazy_import("torch.utils.data")
    dist_data_mod = _lazy_import("torch.utils.data.distributed")
    np_mod = _lazy_import("numpy")

    random.seed(config.seed + rank)
    np_mod.random.seed(config.seed + rank)
    torch_mod.manual_seed(config.seed + rank)

    use_cuda = bool(torch_mod.cuda.is_available())
    if use_cuda:
        torch_mod.cuda.set_device(local_rank)
        torch_mod.cuda.manual_seed_all(config.seed + rank)
        device = torch_mod.device(f"cuda:{local_rank}")
    else:
        device = torch_mod.device("cpu")

    initialized_pg = False
    if world_size > 1 and not dist_mod.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist_mod.init_process_group(backend=backend)
        initialized_pg = True

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        # Keep FP32 master weights for AdamW precision (avoiding BF16 update underflow)
        # while forward passes run in BF16 Tensor Cores via CUDA AMP autocast.
        model_dtype = torch_mod.float32

        if resolved_resume is not None:
            if is_main:
                LOGGER.info("Resuming Quraq-Stream checkpoint from %s.", resolved_resume)
            runtime = QuraqStreamModelRuntime.from_pretrained(
                resolved_resume,
                device=device,
                dtype=model_dtype,
            )
            candidate_spm = runtime.spm_model_path or (resolved_resume / _SPM_MODEL_FILENAME)
            if candidate_spm.is_file():
                spm_path = candidate_spm
            elif config.spm_model_path is not None and config.spm_model_path.is_file():
                spm_path = config.spm_model_path
                if runtime.tokenizer is None:
                    fallback_tok = _load_spm_processor(spm_path)
                    tok_vocab = _get_tokenizer_vocab_size(fallback_tok)
                    if tok_vocab is not None and tok_vocab != runtime.config.vocab_size:
                        raise ValueError(
                            f"Fallback spm_model_path vocab size ({tok_vocab}) does not match "
                            f"checkpoint vocab_size ({runtime.config.vocab_size})."
                        )
                    runtime.tokenizer = fallback_tok
                runtime.spm_model_path = spm_path
            else:
                raise FileNotFoundError(
                    f"Resume checkpoint '{resolved_resume}' lacks '{_SPM_MODEL_FILENAME}' and "
                    "no valid fallback spm_model_path was provided."
                )
        else:
            auto_trained_spm = False
            if config.spm_model_path is not None:
                if not config.spm_model_path.is_file():
                    raise FileNotFoundError(
                        f"SentencePiece model file not found: {config.spm_model_path}"
                    )
                spm_path = config.spm_model_path
            else:
                auto_trained_spm = True
                tok_dir = config.output_dir / "tokenizer"
                spm_path = tok_dir / _SPM_MODEL_FILENAME
                if is_main:
                    train_trilingual_spm_tokenizer(
                        [e.text for e in train_entries],
                        output_dir=tok_dir,
                        vocab_size=config.vocab_size,
                    )
                if world_size > 1:
                    dist_mod.barrier()

            actual_piece_size = _inspect_spm_piece_size(spm_path)
            if auto_trained_spm:
                stream_cfg = dataclasses.replace(
                    config.to_stream_config(),
                    vocab_size=actual_piece_size,
                    blank_id=actual_piece_size,
                )
            else:
                if actual_piece_size != config.vocab_size:
                    raise ValueError(
                        f"Provided spm_model_path '{spm_path}' has vocab_size={actual_piece_size}, "
                        f"which does not match config.vocab_size={config.vocab_size}."
                    )
                stream_cfg = config.to_stream_config()

            runtime = QuraqStreamModelRuntime.from_base_model(
                stream_cfg,
                spm_model_path=spm_path,
                device=device,
                dtype=model_dtype,
            )
            if is_main:
                LOGGER.info(
                    "Loaded Quraq-Stream base=%s (replaced %d BatchNorm1d -> ChannelLayerNorm1d).",
                    config.base_model_repo,
                    runtime.replaced_bn_count,
                )

        if world_size > 1:
            ddp_module: Any = torch_mod.nn.parallel.DistributedDataParallel(
                runtime.module,
                device_ids=[local_rank] if use_cuda else None,
                output_device=local_rank if use_cuda else None,
                # ParakeetEncoder uses stochastic layerdrop during training and may also
                # freeze encoder weights for initial warmup steps, so DDP must track
                # per-iteration unused parameters across ranks.
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
            )
        else:
            ddp_module = runtime.module

        collator_spm_path: Path | None = spm_path if spm_path.is_file() else None
        collator_spm_bytes: bytes | None = None
        collator_encode_fn: Callable[[str], list[int]] | None = None
        if collator_spm_path is None:
            proto_fn = getattr(runtime.tokenizer, "serialized_model_proto", None)
            if callable(proto_fn):
                proto = proto_fn()
                if isinstance(proto, (bytes, bytearray)) and proto:
                    collator_spm_bytes = bytes(proto)
            if collator_spm_bytes is None:
                if config.num_workers > 0:
                    raise ValueError(
                        "num_workers > 0 requires an on-disk spm_model_path or "
                        "serialized_model_proto() for spawn worker pickling."
                    )
                collator_encode_fn = runtime.encode_text

        train_ds = _StreamManifestDataset(train_entries)
        train_sampler: Any = (
            dist_data_mod.DistributedSampler(
                train_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=config.seed,
                drop_last=True,
            )
            if world_size > 1
            else None
        )
        resolved_augment_fn: Callable[[Any, int], Any] | None = augment_fn
        if (
            resolved_augment_fn is None
            and config.augment_preset != "none"
            and config.augment_prob > 0.0
        ):
            max_aug_dur_s = max(
                _MIN_AUDIO_SAMPLES / float(config.sample_rate_hz),
                config.max_audio_duration_s,
            )
            resolved_augment_fn = _StreamWaveformAugmenter(
                preset=config.augment_preset,
                prob=config.augment_prob,
                seed=config.seed + rank * 1009,
                max_output_duration_s=max_aug_dur_s,
            )

        train_collator = _StreamCTCCollator(
            feature_extractor=runtime.feature_extractor,
            spm_model_path=collator_spm_path,
            spm_model_bytes=collator_spm_bytes,
            encode_fn=collator_encode_fn,
            audio_root=config.resolved_audio_root,
            sample_rate_hz=config.sample_rate_hz,
            is_train=True,
            utterance_cmi_weighting=config.utterance_cmi_weighting,
            max_utterance_cmi_weight=config.max_utterance_cmi_weight,
            augment_fn=resolved_augment_fn,
        )
        loader_mp_ctx = "spawn" if config.num_workers > 0 else None
        train_loader = data_mod.DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=config.num_workers,
            collate_fn=train_collator,
            pin_memory=use_cuda,
            drop_last=(world_size > 1),
            persistent_workers=config.num_workers > 0,
            multiprocessing_context=loader_mp_ctx,
        )
        if len(train_loader) == 0:
            raise ValueError(
                f"Train DataLoader yielded 0 batches per rank (samples={len(train_entries)}, "
                f"batch_size={config.batch_size}, world_size={world_size})."
            )

        val_loader: Any = None
        if val_entries and config.resolved_val_audio_root is not None:
            val_ds = _StreamManifestDataset(val_entries)
            val_sampler: Any = (
                dist_data_mod.DistributedSampler(
                    val_ds,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=False,
                    drop_last=True,
                )
                if world_size > 1
                else None
            )
            val_collator = _StreamCTCCollator(
                feature_extractor=runtime.feature_extractor,
                spm_model_path=collator_spm_path,
                spm_model_bytes=collator_spm_bytes,
                encode_fn=collator_encode_fn,
                audio_root=config.resolved_val_audio_root,
                sample_rate_hz=config.sample_rate_hz,
                is_train=False,
                utterance_cmi_weighting=config.utterance_cmi_weighting,
                max_utterance_cmi_weight=config.max_utterance_cmi_weight,
                augment_fn=None,
            )
            candidate_val_loader = data_mod.DataLoader(
                val_ds,
                batch_size=config.batch_size,
                shuffle=False,
                sampler=val_sampler,
                num_workers=config.num_workers,
                collate_fn=val_collator,
                pin_memory=use_cuda,
                drop_last=(world_size > 1),
                multiprocessing_context=loader_mp_ctx,
            )
            if len(candidate_val_loader) > 0:
                val_loader = candidate_val_loader

        param_groups = _build_stream_optimizer_param_groups(runtime.module, config)
        trainable_params = [p for group in param_groups for p in group["params"]]
        optimizer = torch_mod.optim.AdamW(
            param_groups,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=use_cuda,
        )

        steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum_steps)
        total_opt_steps = steps_per_epoch * config.max_epochs
        if config.max_steps is not None:
            total_opt_steps = min(total_opt_steps, config.max_steps)

        metrics_path = config.output_dir / "train_metrics.jsonl"
        best_ckpt_dir: Path | None = None
        best_val_loss: float | None = None
        final_train_loss: float | None = None
        global_step = 0
        skipped_steps = 0
        epochs_completed = 0
        spec_rng = random.Random(config.seed + rank * 997)  # noqa: S311

        amp_ctx_factory = (
            (lambda: torch_mod.amp.autocast("cuda", dtype=torch_mod.bfloat16))
            if use_cuda
            else contextlib.nullcontext
        )

        ddp_module.train()
        optimizer.zero_grad(set_to_none=True)

        stop_training = False
        for epoch in range(config.max_epochs):
            if stop_training:
                break
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            num_microbatches = len(train_loader)
            accum_loss_sum = 0.0
            accum_count = 0
            step_start_t = time.monotonic()

            for micro_idx, batch in enumerate(train_loader):
                remaining_in_epoch = num_microbatches - (
                    (micro_idx // config.grad_accum_steps) * config.grad_accum_steps
                )
                window_size = min(config.grad_accum_steps, remaining_in_epoch)
                is_sync_step = (micro_idx + 1) % config.grad_accum_steps == 0 or (
                    micro_idx + 1
                ) == num_microbatches

                freeze_encoder = global_step < config.freeze_encoder_steps
                runtime.encoder.train(not freeze_encoder)

                input_features = batch["input_features"].to(
                    device=device, dtype=model_dtype, non_blocking=True
                )
                attn_mask = batch["attention_mask"]
                if attn_mask is not None:
                    attn_mask = attn_mask.to(device=device, non_blocking=True)
                if config.spec_augment:
                    input_features = apply_spec_augment(
                        input_features,
                        attention_mask=attn_mask,
                        freq_mask_param=config.freq_mask_param,
                        num_freq_masks=config.num_freq_masks,
                        time_mask_param=config.time_mask_param,
                        num_time_masks=config.num_time_masks,
                        rng=spec_rng,
                    )
                targets = batch["targets"].to(device=device, non_blocking=True)
                target_lengths = batch["target_lengths"].to(device=device, non_blocking=True)
                utt_weights = batch["utterance_weights"].to(device=device, non_blocking=True)

                sync_ctx = (
                    ddp_module.no_sync()
                    if (world_size > 1 and not is_sync_step)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with amp_ctx_factory():
                        logits, output_lengths = ddp_module(
                            input_features,
                            attention_mask=attn_mask,
                            freeze_encoder=freeze_encoder,
                        )
                    loss = runtime.compute_ctc_loss(
                        logits,
                        output_lengths,
                        targets,
                        target_lengths,
                        utterance_weights=utt_weights,
                    )
                    (loss / float(window_size)).backward()

                accum_loss_sum += float(loss.detach().item())
                accum_count += 1
                if not is_sync_step:
                    continue

                if freeze_encoder:
                    # DDP find_unused_parameters=True may materialize zero-tensor grads on
                    # frozen encoder params; clearing .grad = None guarantees AdamW skips
                    # weight decay and step-counter updates on all frozen encoder weights.
                    for enc_param in runtime.encoder.parameters():
                        enc_param.grad = None

                mean_micro_loss = accum_loss_sum / float(max(1, accum_count))
                accum_loss_sum = 0.0
                accum_count = 0

                grad_norm = _clip_grad_norm_safe(
                    trainable_params,
                    config.max_grad_norm,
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
                            "Skipping Quraq-Stream step at global_step=%d (skipped=%d) due to "
                            "non-finite loss/grad_norm (loss=%r, grad_norm=%r).",
                            global_step,
                            skipped_steps,
                            mean_micro_loss,
                            grad_norm,
                        )
                    optimizer.zero_grad(set_to_none=True)
                    step_start_t = time.monotonic()
                    continue

                lr_step = global_step + 1 if config.warmup_steps > 0 else global_step
                step_lr = compute_cosine_lr(
                    step=lr_step,
                    total_steps=total_opt_steps,
                    warmup_steps=config.warmup_steps,
                    base_lr=config.learning_rate,
                    min_lr_ratio=config.min_lr_ratio,
                )
                for group in optimizer.param_groups:
                    if freeze_encoder and group.get("is_encoder", False):
                        group["lr"] = 0.0
                    else:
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
                    or global_step % config.log_every_steps == 0
                    or global_step == total_opt_steps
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
                            "encoder_frozen": freeze_encoder,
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

                if val_loader is not None and global_step % config.eval_every_steps == 0:
                    val_loss = _evaluate_stream_val_loss(
                        ddp_module=ddp_module,
                        runtime=runtime,
                        val_loader=val_loader,
                        device=device,
                        model_dtype=model_dtype,
                        world_size=world_size,
                        torch_mod=torch_mod,
                        dist_mod=dist_mod,
                    )
                    if is_main and val_loss is not None and math.isfinite(val_loss):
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
                            best_ckpt_dir = config.output_dir / "best"
                            runtime.save_pretrained(best_ckpt_dir, atomic=True)
                    elif is_main and val_loss is not None:
                        LOGGER.warning(
                            "Ignoring non-finite val_loss=%r at step=%d; best ckpt unchanged.",
                            val_loss,
                            global_step,
                        )
                    if world_size > 1:
                        dist_mod.barrier()

                if global_step % config.save_every_steps == 0:
                    if is_main:
                        runtime.save_pretrained(
                            config.output_dir / f"checkpoint-{global_step}",
                            atomic=True,
                        )
                    if world_size > 1:
                        dist_mod.barrier()

                if config.max_steps is not None and global_step >= config.max_steps:
                    stop_training = True
                    if micro_idx + 1 == num_microbatches:
                        epochs_completed = epoch + 1
                    break

            if not stop_training:
                epochs_completed = epoch + 1

        final_ckpt_dir = config.output_dir / "final"
        if is_main:
            runtime.save_pretrained(final_ckpt_dir, atomic=True)
            _append_metrics_jsonl(
                metrics_path,
                {
                    "event": "run_complete",
                    "base_model_repo": runtime.config.base_model_repo,
                    "resumed_from": str(resolved_resume) if resolved_resume is not None else None,
                    "augment_preset": config.augment_preset,
                    "augment_prob": config.augment_prob,
                    "global_steps": global_step,
                    "skipped_steps": skipped_steps,
                    "epochs_completed": epochs_completed,
                    "replaced_bn_count": runtime.replaced_bn_count,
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

        return {
            "output_dir": str(config.output_dir),
            "final_checkpoint_dir": str(final_ckpt_dir),
            "best_checkpoint_dir": str(best_ckpt_dir) if best_ckpt_dir is not None else None,
            "spm_model_path": str(spm_path),
            "metrics_path": str(metrics_path),
            "global_steps": global_step,
            "skipped_steps": skipped_steps,
            "epochs_completed": epochs_completed,
            "train_samples": len(train_entries),
            "val_samples": len(val_entries),
            "final_train_loss": final_train_loss,
            "best_val_loss": best_val_loss,
            "world_size": world_size,
            "replaced_bn_count": runtime.replaced_bn_count,
            "augment_preset": config.augment_preset,
            "augment_prob": config.augment_prob,
        }
    finally:
        if initialized_pg and dist_mod.is_initialized():
            dist_mod.destroy_process_group()


__all__ = [
    "KAZAKH_CYRILLIC_CHARS",
    "KAZAKH_CYRILLIC_UPPER_CHARS",
    "MIN_SPM_VOCAB_SIZE_BYTE_FALLBACK",
    "TRILINGUAL_REQUIRED_CHARS",
    "ChannelLayerNorm1d",
    "QuraqStreamConfig",
    "QuraqStreamModelRuntime",
    "StreamAugmentPreset",
    "StreamTrainConfig",
    "apply_spec_augment",
    "compute_entry_cmi_weight",
    "convert_conv_bn_to_layer_norm",
    "ctc_greedy_decode",
    "train_quraq_stream",
    "train_trilingual_spm_tokenizer",
    "validate_stream_training_gates",
]
