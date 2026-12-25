"""Production ONNX exporter for ``Quraq-Stream-0.6B`` checkpoints.

All heavy ML/runtime dependencies (``torch``, ``numpy``, ``onnxruntime``) are lazily
imported and injectable via factory arguments so configuration validation, security
guards, parity verification, INT8 quantization plumbing, and atomic manifest writing
are 100% testable on CPU-only environments without optional ML wheels installed.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from quraq.training.stream_trainer import QuraqStreamConfig, QuraqStreamModelRuntime

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ONNX_MODEL_FILENAME: str = "quraq_stream_encoder_ctc.onnx"
ONNX_DATA_FILENAME: str = f"{ONNX_MODEL_FILENAME}.data"
ONNX_INT8_MODEL_FILENAME: str = "quraq_stream_encoder_ctc.int8.onnx"
ONNX_MANIFEST_FILENAME: str = "onnx_export_manifest.json"
STREAM_CONFIG_FILENAME: str = "quraq_stream_config.json"
SPM_MODEL_FILENAME: str = "spm.model"
PREPROCESSOR_CONFIG_FILENAME: str = "preprocessor_config.json"

MIN_OPSET_VERSION: int = 14
MAX_OPSET_VERSION: int = 21
MIN_DUMMY_FRAMES: int = 16
MAX_DUMMY_FRAMES: int = 4000
MIN_MEL_BINS: int = 16
MAX_MEL_BINS: int = 512
EXTERNAL_DATA_THRESHOLD_BYTES: int = int(1.8 * 1024 * 1024 * 1024)  # 1.8 GiB
_PARITY_DYNAMIC_FRAME_DELTA: int = 160

ONNX_INPUT_NAMES: tuple[str, str] = ("input_features", "attention_mask")
ONNX_OUTPUT_NAMES: tuple[str, str] = ("logits", "output_lengths")
ONNX_DYNAMIC_AXES: dict[str, dict[int, str]] = {
    "input_features": {0: "batch", 1: "time"},
    "attention_mask": {0: "batch", 1: "time"},
    "logits": {0: "batch", 1: "out_time"},
    "output_lengths": {0: "batch"},
}

_HASH_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB
_SHA256_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_WRAPPER_CLASS_CACHE: dict[int, type[Any]] = {}


# ---------------------------------------------------------------------------
# Lazy Imports & Strict Validation Helpers
# ---------------------------------------------------------------------------


def _lazy_import(module_name: str) -> Any:
    return importlib.import_module(module_name)


def _try_lazy_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _has_control_chars(value: str) -> bool:
    return "\x00" in value or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _has_traversal_components(raw_path: str) -> bool:
    return ".." in PurePosixPath(raw_path).parts or ".." in PureWindowsPath(raw_path).parts


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a symlink or a Windows NTFS junction/reparse point."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction):
        with contextlib.suppress(OSError):
            if bool(isjunction(path)):
                return True
    try:
        lst = os.lstat(path)
    except OSError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    file_attrs = getattr(lst, "st_file_attributes", 0)
    return bool(reparse_flag and (file_attrs & reparse_flag))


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


def _has_unsafe_colon_or_drive_relative(raw_path: str) -> bool:
    """Reject Windows drive-relative paths (``C:dir``) and NTFS ADS colons (``dir:stream``)."""
    if (
        len(raw_path) >= 2
        and raw_path[0].isascii()
        and raw_path[0].isalpha()
        and raw_path[1] == ":"
    ):
        if len(raw_path) == 2 or raw_path[2] not in ("/", "\\"):
            return True
        return ":" in raw_path[2:]
    return ":" in raw_path


def _validate_safe_dir_path(value: object, name: str) -> Path:
    if not isinstance(value, Path):
        raise ValueError(f"{name} must be a pathlib.Path, got {type(value).__name__}.")
    raw = str(value)
    if not raw.strip() or value == Path("."):
        raise ValueError(f"{name} must be a non-empty directory Path.")
    if raw != raw.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace.")
    if _has_control_chars(raw):
        raise ValueError(f"{name} must not contain control characters.")
    if _has_traversal_components(raw):
        raise ValueError(f"{name} must not contain '..' path traversal components.")
    if _has_unsafe_colon_or_drive_relative(raw):
        raise ValueError(
            f"{name} must not be a drive-relative path or contain NTFS ADS colons: {value}"
        )
    if _is_symlink_or_junction(value):
        raise ValueError(f"{name} must not be a symlink or junction: {value}")
    return value


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Config & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OnnxExportConfig:
    """Strictly validated configuration for exporting ``Quraq-Stream-0.6B`` to ONNX."""

    checkpoint_dir: Path
    output_dir: Path
    opset_version: int = 17
    quantize_int8: bool = False
    verify_parity: bool = True
    max_parity_abs_diff: float = 1e-2
    dummy_num_frames: int = 200
    num_mel_bins: int = 128

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate all fields, numeric bounds, and path-safety invariants."""
        _validate_safe_dir_path(self.checkpoint_dir, "checkpoint_dir")
        _validate_safe_dir_path(self.output_dir, "output_dir")
        _require_strict_int(
            self.opset_version,
            "opset_version",
            min_value=MIN_OPSET_VERSION,
            max_value=MAX_OPSET_VERSION,
        )
        _require_bool(self.quantize_int8, "quantize_int8")
        _require_bool(self.verify_parity, "verify_parity")
        _require_finite_float(
            self.max_parity_abs_diff,
            "max_parity_abs_diff",
            min_value=0.0,
            strict_min=True,
        )
        _require_strict_int(
            self.dummy_num_frames,
            "dummy_num_frames",
            min_value=MIN_DUMMY_FRAMES,
            max_value=MAX_DUMMY_FRAMES,
        )
        _require_strict_int(
            self.num_mel_bins,
            "num_mel_bins",
            min_value=MIN_MEL_BINS,
            max_value=MAX_MEL_BINS,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "checkpoint_dir": str(self.checkpoint_dir),
            "output_dir": str(self.output_dir),
            "opset_version": self.opset_version,
            "quantize_int8": self.quantize_int8,
            "verify_parity": self.verify_parity,
            "max_parity_abs_diff": float(self.max_parity_abs_diff),
            "dummy_num_frames": self.dummy_num_frames,
            "num_mel_bins": self.num_mel_bins,
        }


@dataclass(frozen=True, slots=True)
class OnnxExportResult:
    """Result metadata and checksum summary from an ONNX export run."""

    onnx_path: str
    int8_onnx_path: str | None
    manifest_path: str
    spm_model_path: str
    stream_config_path: str
    opset_version: int
    onnx_bytes: int
    int8_bytes: int | None
    parity_verified: bool
    max_abs_diff: float | None
    mean_abs_diff: float | None
    sha256: str

    def __post_init__(self) -> None:
        for field_name in ("onnx_path", "manifest_path", "spm_model_path", "stream_config_path"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")
        if self.int8_onnx_path is not None and (
            not isinstance(self.int8_onnx_path, str) or not self.int8_onnx_path.strip()
        ):
            raise ValueError("int8_onnx_path must be a non-empty string or None.")
        _require_strict_int(
            self.opset_version,
            "opset_version",
            min_value=MIN_OPSET_VERSION,
            max_value=MAX_OPSET_VERSION,
        )
        _require_strict_int(self.onnx_bytes, "onnx_bytes", min_value=1)
        if self.int8_bytes is not None:
            _require_strict_int(self.int8_bytes, "int8_bytes", min_value=1)
        _require_bool(self.parity_verified, "parity_verified")
        if self.max_abs_diff is not None:
            max_d = _require_finite_float(self.max_abs_diff, "max_abs_diff", min_value=0.0)
            object.__setattr__(self, "max_abs_diff", max_d)
        if self.mean_abs_diff is not None:
            mean_d = _require_finite_float(self.mean_abs_diff, "mean_abs_diff", min_value=0.0)
            object.__setattr__(self, "mean_abs_diff", mean_d)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError(f"sha256 must be a 64-char lowercase hex digest, got {self.sha256!r}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to a JSON-compatible dictionary."""
        return {
            "onnx_path": self.onnx_path,
            "int8_onnx_path": self.int8_onnx_path,
            "manifest_path": self.manifest_path,
            "spm_model_path": self.spm_model_path,
            "stream_config_path": self.stream_config_path,
            "opset_version": self.opset_version,
            "onnx_bytes": self.onnx_bytes,
            "int8_bytes": self.int8_bytes,
            "parity_verified": self.parity_verified,
            "max_abs_diff": self.max_abs_diff,
            "mean_abs_diff": self.mean_abs_diff,
            "sha256": self.sha256,
        }


# ---------------------------------------------------------------------------
# Lazy Torch ONNX Wrapper
# ---------------------------------------------------------------------------


class _PureStreamOnnxWrapper:
    """Lightweight fallback wrapper when exporting via injected mocks without PyTorch."""

    _is_quraq_stream_onnx_wrapper: bool = True

    def __init__(self, stream_module: Any) -> None:
        self.stream_module = stream_module

    def eval(self) -> _PureStreamOnnxWrapper:
        eval_fn = getattr(self.stream_module, "eval", None)
        if callable(eval_fn):
            eval_fn()
        return self

    def forward(self, input_features: Any, attention_mask: Any) -> tuple[Any, Any]:
        logits, output_lengths = self.stream_module(
            input_features,
            attention_mask=attention_mask,
        )
        return logits, output_lengths

    def __call__(self, input_features: Any, attention_mask: Any) -> tuple[Any, Any]:
        return self.forward(input_features, attention_mask)


def _get_torch_onnx_wrapper_cls(torch_mod: Any) -> type[Any]:
    """Lazily construct and cache a real ``torch.nn.Module`` wrapper for ONNX tracing."""
    nn_module_cls = torch_mod.nn.Module
    cache_key = id(nn_module_cls)
    cached = _WRAPPER_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    class _TorchStreamOnnxWrapper(nn_module_cls):  # type: ignore[misc,valid-type]
        """ONNX-traceable wrapper: ``(input_features, attention_mask) -> (logits, lengths)``."""

        _is_quraq_stream_onnx_wrapper: bool = True

        def __init__(self, stream_module: Any) -> None:
            super().__init__()
            self.stream_module = stream_module

        def forward(self, input_features: Any, attention_mask: Any) -> tuple[Any, Any]:
            logits, output_lengths = self.stream_module(
                input_features,
                attention_mask=attention_mask,
            )
            return logits, output_lengths

    _TorchStreamOnnxWrapper.__name__ = "_StreamOnnxWrapper"
    _TorchStreamOnnxWrapper.__qualname__ = "_StreamOnnxWrapper"
    _WRAPPER_CLASS_CACHE[cache_key] = _TorchStreamOnnxWrapper
    return _TorchStreamOnnxWrapper


class _StreamOnnxWrapperMeta(type):
    """Metaclass exposing ``_StreamOnnxWrapper`` without importing ``torch`` at top level."""

    def __call__(
        cls,
        stream_module: Any,
        *,
        torch_mod: Any | None = None,
        allow_pure_fallback: bool = False,
    ) -> Any:
        t_mod = torch_mod if torch_mod is not None else _try_lazy_import("torch")
        if t_mod is not None and hasattr(t_mod, "nn") and hasattr(t_mod.nn, "Module"):
            wrapper_cls = _get_torch_onnx_wrapper_cls(t_mod)
            return wrapper_cls(stream_module)
        if allow_pure_fallback:
            return _PureStreamOnnxWrapper(stream_module)
        t_mod = _lazy_import("torch")
        wrapper_cls = _get_torch_onnx_wrapper_cls(t_mod)
        return wrapper_cls(stream_module)

    def __instancecheck__(cls, instance: object) -> bool:
        return bool(getattr(type(instance), "_is_quraq_stream_onnx_wrapper", False))

    def __subclasscheck__(cls, subclass: type) -> bool:
        return bool(getattr(subclass, "_is_quraq_stream_onnx_wrapper", False))


class _StreamOnnxWrapper(metaclass=_StreamOnnxWrapperMeta):
    """Lazy-built ``torch.nn.Module`` wrapper exporting ``(input_features, attention_mask)``."""


def _build_stream_onnx_wrapper(
    stream_module: Any,
    *,
    torch_mod: Any | None = None,
) -> Any:
    """Wrap ``runtime.module`` in a ``torch.nn.Module`` subclass (or pure fallback for mocks)."""
    return _StreamOnnxWrapper(
        stream_module,
        torch_mod=torch_mod,
        allow_pure_fallback=True,
    )


# ---------------------------------------------------------------------------
# Dummy Inputs & Parity Verification Helpers
# ---------------------------------------------------------------------------


def _make_dummy_inputs(
    num_frames: int,
    num_mel_bins: int,
    *,
    torch_mod: Any | None,
    np_mod: Any | None,
) -> tuple[Any, Any, Any, Any]:
    """Create deterministic ``(1, T, M)`` features and ``(1, T)`` mask for PyTorch & ORT."""
    # Deterministic small non-zero sinusoid ensures numerical parity checks are meaningful.
    if np_mod is not None:
        total = num_frames * num_mel_bins
        grid = np_mod.arange(total, dtype=np_mod.float32)
        np_features = (np_mod.sin(grid * np_mod.float32(0.013)) * np_mod.float32(0.25)).reshape(
            1, num_frames, num_mel_bins
        )
        np_mask = np_mod.ones((1, num_frames), dtype=np_mod.int64)
        if torch_mod is not None:
            pt_features = torch_mod.from_numpy(np_features.copy())
            pt_mask = torch_mod.from_numpy(np_mask.copy())
        else:
            pt_features = np_features
            pt_mask = np_mask
        return pt_features, pt_mask, np_features, np_mask

    raw_features: list[list[list[float]]] = [
        [
            [0.25 * math.sin(float(t * num_mel_bins + m) * 0.013) for m in range(num_mel_bins)]
            for t in range(num_frames)
        ]
    ]
    raw_mask: list[list[int]] = [[1 for _ in range(num_frames)]]

    if torch_mod is not None:
        pt_features = torch_mod.tensor(raw_features, dtype=torch_mod.float32)
        pt_mask = torch_mod.tensor(raw_mask, dtype=torch_mod.long)
    else:
        pt_features = raw_features
        pt_mask = raw_mask
    return pt_features, pt_mask, raw_features, raw_mask


def _to_python_nested(obj: Any) -> Any:
    if hasattr(obj, "detach"):
        return obj.detach().cpu().tolist()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def _infer_nested_shape(data: Any) -> tuple[int, ...]:
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return (0,)
        first_sub = _infer_nested_shape(data[0])
        for elem in data[1:]:
            if _infer_nested_shape(elem) != first_sub:
                raise ValueError("Ragged tensor output encountered during ONNX parity check.")
        return (len(data), *first_sub)
    return ()


def _flatten_finite_floats(data: Any, label: str) -> list[float]:
    out: list[float] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for child in node:
                _walk(child)
            return
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            raise ValueError(f"{label} contains non-numeric element {type(node).__name__}.")
        val = float(node)
        if not math.isfinite(val):
            raise ValueError(f"{label} contains non-finite value {node!r}.")
        out.append(val)

    _walk(data)
    return out


def _flatten_strict_ints(data: Any, label: str) -> list[int]:
    out: list[int] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for child in node:
                _walk(child)
            return
        if isinstance(node, bool) or not isinstance(node, int):
            raise ValueError(f"{label} contains non-integer element {type(node).__name__}.")
        out.append(node)

    _walk(data)
    return out


def _verify_logits_and_lengths_parity(
    pt_logits: Any,
    pt_lengths: Any,
    ort_logits: Any,
    ort_lengths: Any,
    *,
    max_parity_abs_diff: float,
    np_mod: Any | None,
) -> tuple[float, float]:
    """Compare PyTorch vs ONNX Runtime outputs strictly, returning ``(max_diff, mean_diff)``."""
    # Strictly validate output_lengths as exact integers (rejecting bool/float truncation)
    # across both NumPy and pure-Python codepaths.
    pt_len_nested = _to_python_nested(pt_lengths)
    ort_len_nested = _to_python_nested(ort_lengths)
    pt_len_shape = _infer_nested_shape(pt_len_nested)
    ort_len_shape = _infer_nested_shape(ort_len_nested)
    if pt_len_shape != ort_len_shape:
        raise ValueError(
            f"ONNX output_lengths shape {ort_len_shape} does not match "
            f"PyTorch shape {pt_len_shape}."
        )
    pt_lens = _flatten_strict_ints(pt_len_nested, "PyTorch output_lengths")
    ort_lens = _flatten_strict_ints(ort_len_nested, "ONNX output_lengths")
    if pt_lens != ort_lens:
        raise ValueError(f"ONNX output_lengths {ort_lens} do not match PyTorch {pt_lens}.")

    if np_mod is not None:
        if hasattr(pt_logits, "detach"):
            pt_cpu = pt_logits.detach().cpu()
            if hasattr(pt_cpu, "float"):
                pt_cpu = pt_cpu.float()
            pt_raw = pt_cpu.numpy()
        else:
            pt_raw = pt_logits
        pt_l_arr = np_mod.asarray(pt_raw, dtype=np_mod.float64)
        ort_l_arr = np_mod.asarray(ort_logits, dtype=np_mod.float64)
        if pt_l_arr.shape != ort_l_arr.shape:
            raise ValueError(
                f"ONNX logits shape {ort_l_arr.shape} does not match PyTorch shape "
                f"{pt_l_arr.shape}."
            )
        if pt_l_arr.size == 0:
            raise ValueError("ONNX parity check received empty logits tensor.")
        if not bool(np_mod.all(np_mod.isfinite(pt_l_arr))):
            raise ValueError("PyTorch reference logits contain non-finite (NaN/Inf) values.")
        if not bool(np_mod.all(np_mod.isfinite(ort_l_arr))):
            raise ValueError("ONNX Runtime logits contain non-finite (NaN/Inf) values.")

        diff = np_mod.abs(pt_l_arr - ort_l_arr)
        max_abs_diff = float(diff.max())
        mean_abs_diff = float(diff.mean())
    else:
        pt_l_nested = _to_python_nested(pt_logits)
        ort_l_nested = _to_python_nested(ort_logits)
        pt_shape = _infer_nested_shape(pt_l_nested)
        ort_shape = _infer_nested_shape(ort_l_nested)
        if pt_shape != ort_shape:
            raise ValueError(
                f"ONNX logits shape {ort_shape} does not match PyTorch shape {pt_shape}."
            )
        pt_flat = _flatten_finite_floats(pt_l_nested, "PyTorch logits")
        ort_flat = _flatten_finite_floats(ort_l_nested, "ONNX logits")
        if not pt_flat:
            raise ValueError("ONNX parity check received empty logits tensor.")

        diffs = [abs(a - b) for a, b in zip(pt_flat, ort_flat, strict=True)]
        max_abs_diff = max(diffs)
        mean_abs_diff = math.fsum(diffs) / float(len(diffs))

    if max_abs_diff > max_parity_abs_diff:
        raise ValueError(
            f"ONNX numerical parity check failed: max_abs_diff={max_abs_diff:.6g} "
            f"exceeds max_parity_abs_diff={max_parity_abs_diff:.6g} "
            f"(mean_abs_diff={mean_abs_diff:.6g})."
        )
    return max_abs_diff, mean_abs_diff


# ---------------------------------------------------------------------------
# Checkpoint Inspection & Atomic Artifact Commit
# ---------------------------------------------------------------------------


def _require_regular_checkpoint_file(checkpoint_dir: Path, filename: str) -> Path:
    candidate = checkpoint_dir / filename
    if _is_symlink_or_junction(candidate):
        raise ValueError(f"Checkpoint artifact must not be a symlink or junction: {candidate}")
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Checkpoint '{checkpoint_dir}' is missing required artifact '{filename}'."
        )
    resolved_root = checkpoint_dir.resolve(strict=True)
    resolved_file = candidate.resolve(strict=True)
    if not resolved_file.is_relative_to(resolved_root):
        raise ValueError(f"Checkpoint artifact '{candidate}' escapes checkpoint_dir.")
    return candidate


def _copy_if_present_regular(checkpoint_dir: Path, filename: str, dst_dir: Path) -> Path | None:
    candidate = checkpoint_dir / filename
    if _is_symlink_or_junction(candidate):
        raise ValueError(f"Checkpoint artifact must not be a symlink or junction: {candidate}")
    if not candidate.exists():
        return None
    if not candidate.is_file():
        raise ValueError(f"Expected regular file for '{candidate}'.")
    resolved_root = checkpoint_dir.resolve(strict=True)
    resolved_file = candidate.resolve(strict=True)
    if not resolved_file.is_relative_to(resolved_root):
        raise ValueError(f"Checkpoint artifact '{candidate}' escapes checkpoint_dir.")
    dst = dst_dir / filename
    shutil.copy2(candidate, dst)
    return dst


def _collect_extra_staged_files(
    staging_dir: Path,
    known_filenames: frozenset[str],
) -> list[str]:
    """Discover extra regular files (e.g. external ONNX ``*.data`` weights) in ``staging_dir``."""
    extra_files: list[str] = []
    for entry in sorted(staging_dir.iterdir(), key=lambda p: p.name):
        if _is_symlink_or_junction(entry):
            raise RuntimeError(f"Export staging directory contains unexpected symlink: {entry}")
        if entry.is_dir():
            raise RuntimeError(
                f"Export staging directory contains unexpected subdirectory: {entry}"
            )
        if not entry.is_file():
            raise RuntimeError(f"Export staging directory contains non-regular artifact: {entry}")
        if entry.name not in known_filenames:
            extra_files.append(entry.name)
    return extra_files


def _merge_external_tensors(staged_onnx: Path, *, known_filenames: frozenset[str]) -> None:
    """Merge the per-tensor files of a >2 GiB TorchScript export into one ``.onnx.data`` file."""
    staging_dir = staged_onnx.parent
    tensor_files = _collect_extra_staged_files(staging_dir, known_filenames)
    if not tensor_files:
        return
    onnx_mod = _lazy_import("onnx")
    model = onnx_mod.load(str(staged_onnx))
    for name in tensor_files:
        (staging_dir / name).unlink()
    onnx_mod.save_model(
        model,
        str(staged_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=ONNX_DATA_FILENAME,
    )


def _commit_staged_files_atomically(
    staging_dir: Path,
    output_dir: Path,
    filenames_in_order: Sequence[str],
) -> None:
    """Commit staged files into ``output_dir`` atomically (manifest committed last)."""
    if _is_symlink_or_junction(output_dir):
        raise ValueError(f"output_dir must not be a symlink or junction: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {output_dir}")

    # Pre-validate ALL destinations before moving any file to prevent partial overwrite corruption.
    if output_dir.exists():
        for name in filenames_in_order:
            dst = output_dir / name
            if _is_symlink_or_junction(dst):
                raise ValueError(f"Refusing to overwrite symlink or junction destination: {dst}")
            if dst.exists() and dst.is_dir():
                raise ValueError(f"Refusing to overwrite directory destination: {dst}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in filenames_in_order:
        src = staging_dir / name
        dst = output_dir / name
        if _is_symlink_or_junction(dst):
            raise ValueError(f"Refusing to overwrite symlink or junction destination: {dst}")
        if dst.exists() and dst.is_dir():
            raise ValueError(f"Refusing to overwrite directory destination: {dst}")
        os.replace(src, dst)


# ---------------------------------------------------------------------------
# Main Production ONNX Exporter
# ---------------------------------------------------------------------------


def export_quraq_stream_onnx(
    config: OnnxExportConfig,
    *,
    runtime_loader: Callable[[Path], Any] | None = None,
    onnx_exporter: Callable[..., Any] | None = None,
    ort_session_factory: Callable[[Path], Any] | None = None,
    quantizer: Callable[[Path, Path], Any] | None = None,
) -> OnnxExportResult:
    """Export a ``Quraq-Stream-0.6B`` checkpoint to ONNX with parity check and atomic manifest.

    Stages all artifacts (``quraq_stream_encoder_ctc.onnx``, optional dynamic INT8
    ``quraq_stream_encoder_ctc.int8.onnx``, ``spm.model``, ``quraq_stream_config.json``,
    optional ``preprocessor_config.json``, and ``onnx_export_manifest.json``) in a
    temporary directory, verifies numerical parity against PyTorch via ONNX Runtime
    when ``config.verify_parity=True``, computes SHA-256 digests, and atomically
    commits all artifacts into ``config.output_dir`` (with the manifest committed last).

    Args:
        config: Validated :class:`OnnxExportConfig`.
        runtime_loader: Optional factory ``(checkpoint_dir) -> runtime`` overriding
            ``QuraqStreamModelRuntime.from_pretrained``.
        onnx_exporter: Optional exporter callable overriding ``torch.onnx.export``.
        ort_session_factory: Optional factory ``(onnx_path) -> session`` overriding
            ``onnxruntime.InferenceSession``.
        quantizer: Optional callable ``(fp32_onnx_path, int8_onnx_path) -> None``
            overriding ``onnxruntime.quantization.quantize_dynamic``.

    Returns:
        :class:`OnnxExportResult` describing exported paths, sizes, parity stats, and SHA-256.
    """
    if not isinstance(config, OnnxExportConfig):
        raise ValueError(f"config must be an OnnxExportConfig, got {type(config).__name__}.")
    config.validate()

    ckpt_dir = config.checkpoint_dir
    out_dir = config.output_dir

    if _is_symlink_or_junction(ckpt_dir):
        raise ValueError(f"checkpoint_dir must not be a symlink or junction: {ckpt_dir}")
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"checkpoint_dir not found: {ckpt_dir}")
    if not ckpt_dir.is_dir():
        raise ValueError(f"checkpoint_dir must be a directory: {ckpt_dir}")

    if _is_symlink_or_junction(out_dir):
        raise ValueError(f"output_dir must not be a symlink or junction: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"output_dir exists and is not a directory: {out_dir}")
    if out_dir.exists() and ckpt_dir.resolve(strict=True) == out_dir.resolve(strict=True):
        raise ValueError("output_dir must not be the same directory as checkpoint_dir.")

    # Verify required checkpoint metadata and tokenizer exist cleanly inside checkpoint_dir.
    src_stream_cfg = _require_regular_checkpoint_file(ckpt_dir, STREAM_CONFIG_FILENAME)
    src_spm_model = _require_regular_checkpoint_file(ckpt_dir, SPM_MODEL_FILENAME)

    raw_cfg_obj = json.loads(
        src_stream_cfg.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    stream_cfg = QuraqStreamConfig.from_dict(raw_cfg_obj)

    # Load runtime (CPU FP32 mode for deterministic ONNX tracing even on BF16/FP16 checkpoints).
    torch_mod: Any | None = None
    if runtime_loader is not None:
        runtime = runtime_loader(ckpt_dir)
    else:
        torch_mod = _lazy_import("torch")
        runtime = QuraqStreamModelRuntime.from_pretrained(
            ckpt_dir,
            device="cpu",
            dtype=torch_mod.float32,
        )

    stream_module = getattr(runtime, "module", None)
    if stream_module is None:
        raise ValueError("Loaded runtime does not expose a '.module' attribute.")

    if torch_mod is None:
        torch_mod = getattr(runtime, "_torch", None)
    if torch_mod is None:
        torch_mod = _lazy_import("torch") if onnx_exporter is None else _try_lazy_import("torch")
    np_mod: Any | None = _try_lazy_import("numpy")

    was_training = bool(getattr(stream_module, "training", False))
    staging_dir: Path | None = None

    try:
        eval_fn = getattr(stream_module, "eval", None)
        if callable(eval_fn):
            eval_fn()

        wrapper = _build_stream_onnx_wrapper(stream_module, torch_mod=torch_mod)
        if hasattr(wrapper, "eval") and callable(wrapper.eval):
            wrapper.eval()

        out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{out_dir.name}.onnx_staging.",
                dir=str(out_dir.parent),
            )
        )

        # 1. Stage companion checkpoint files.
        staged_cfg = staging_dir / STREAM_CONFIG_FILENAME
        staged_spm = staging_dir / SPM_MODEL_FILENAME
        shutil.copy2(src_stream_cfg, staged_cfg)
        shutil.copy2(src_spm_model, staged_spm)
        staged_preproc = _copy_if_present_regular(
            ckpt_dir, PREPROCESSOR_CONFIG_FILENAME, staging_dir
        )

        # 2. Construct deterministic dummy inputs for tracing and parity verification.
        pt_features, pt_mask, ort_features, ort_mask = _make_dummy_inputs(
            config.dummy_num_frames,
            config.num_mel_bins,
            torch_mod=torch_mod,
            np_mod=np_mod,
        )

        # 3. Export FP32 ONNX graph into staging directory.
        staged_onnx = staging_dir / ONNX_MODEL_FILENAME
        no_grad_ctx = (
            torch_mod.no_grad()
            if (torch_mod is not None and hasattr(torch_mod, "no_grad"))
            else contextlib.nullcontext()
        )
        with no_grad_ctx:
            if onnx_exporter is not None:
                onnx_exporter(
                    wrapper,
                    (pt_features, pt_mask),
                    staged_onnx,
                    opset_version=config.opset_version,
                    input_names=ONNX_INPUT_NAMES,
                    output_names=ONNX_OUTPUT_NAMES,
                    dynamic_axes=ONNX_DYNAMIC_AXES,
                )
            else:
                if torch_mod is None:
                    raise RuntimeError(
                        "PyTorch ('torch') is required when onnx_exporter is not provided."
                    )
                export_kwargs: dict[str, Any] = {
                    "export_params": True,
                    "opset_version": config.opset_version,
                    "do_constant_folding": True,
                    "input_names": list(ONNX_INPUT_NAMES),
                    "output_names": list(ONNX_OUTPUT_NAMES),
                    "dynamic_axes": ONNX_DYNAMIC_AXES,
                }
                try:
                    export_params = inspect.signature(torch_mod.onnx.export).parameters
                    if "dynamo" in export_params:
                        export_kwargs["dynamo"] = False
                except (TypeError, ValueError):
                    pass
                torch_mod.onnx.export(
                    wrapper,
                    (pt_features, pt_mask),
                    str(staged_onnx),
                    **export_kwargs,
                )
                _merge_external_tensors(
                    staged_onnx,
                    known_filenames=frozenset(
                        {
                            ONNX_MODEL_FILENAME,
                            SPM_MODEL_FILENAME,
                            STREAM_CONFIG_FILENAME,
                            PREPROCESSOR_CONFIG_FILENAME,
                        }
                    ),
                )

        if _is_symlink_or_junction(staged_onnx) or not staged_onnx.is_file():
            raise RuntimeError(
                f"ONNX exporter did not produce a valid regular file at {staged_onnx}."
            )
        onnx_bytes = int(staged_onnx.stat().st_size)
        if onnx_bytes <= 0:
            raise RuntimeError(f"Exported ONNX file is empty: {staged_onnx}")

        # 4. Two-pass dynamic-axis numerical parity verification against PyTorch via ORT.
        # Pass 1 verifies at config.dummy_num_frames; Pass 2 verifies at a strictly different
        # time length (e.g. dummy_num_frames + 160) so constant-baked length clamps fail fast.
        parity_verified = False
        max_abs_diff: float | None = None
        mean_abs_diff: float | None = None
        parity_checked_frame_lengths: list[int] = []
        if config.verify_parity:
            if ort_session_factory is not None:
                ort_session = ort_session_factory(staged_onnx)
            else:
                ort_mod = _lazy_import("onnxruntime")
                ort_session = ort_mod.InferenceSession(
                    str(staged_onnx),
                    providers=["CPUExecutionProvider"],
                )

            alt_num_frames = (
                config.dummy_num_frames + _PARITY_DYNAMIC_FRAME_DELTA
                if config.dummy_num_frames + _PARITY_DYNAMIC_FRAME_DELTA <= MAX_DUMMY_FRAMES
                else max(MIN_DUMMY_FRAMES, config.dummy_num_frames - _PARITY_DYNAMIC_FRAME_DELTA)
            )
            if alt_num_frames == config.dummy_num_frames:
                alt_num_frames = (
                    config.dummy_num_frames + 16
                    if config.dummy_num_frames + 16 <= MAX_DUMMY_FRAMES
                    else config.dummy_num_frames - 16
                )

            parity_passes: list[tuple[int, Any, Any, Any, Any]] = [
                (config.dummy_num_frames, pt_features, pt_mask, ort_features, ort_mask),
            ]
            alt_pt_f, alt_pt_m, alt_ort_f, alt_ort_m = _make_dummy_inputs(
                alt_num_frames,
                config.num_mel_bins,
                torch_mod=torch_mod,
                np_mod=np_mod,
            )
            parity_passes.append((alt_num_frames, alt_pt_f, alt_pt_m, alt_ort_f, alt_ort_m))

            pass_max_diffs: list[float] = []
            pass_mean_diffs: list[float] = []
            for pass_frames, p_pt_f, p_pt_m, p_ort_f, p_ort_m in parity_passes:
                with no_grad_ctx:
                    pt_logits, pt_lengths = wrapper(p_pt_f, p_pt_m)

                ort_outputs = ort_session.run(
                    list(ONNX_OUTPUT_NAMES),
                    {
                        ONNX_INPUT_NAMES[0]: p_ort_f,
                        ONNX_INPUT_NAMES[1]: p_ort_m,
                    },
                )
                if not isinstance(ort_outputs, (list, tuple)) or len(ort_outputs) < 2:
                    raise ValueError(
                        "ONNX Runtime session must return at least 2 outputs "
                        "(logits, output_lengths)."
                    )
                p_max, p_mean = _verify_logits_and_lengths_parity(
                    pt_logits,
                    pt_lengths,
                    ort_outputs[0],
                    ort_outputs[1],
                    max_parity_abs_diff=config.max_parity_abs_diff,
                    np_mod=np_mod,
                )
                pass_max_diffs.append(p_max)
                pass_mean_diffs.append(p_mean)
                parity_checked_frame_lengths.append(pass_frames)

            max_abs_diff = max(pass_max_diffs)
            mean_abs_diff = math.fsum(pass_mean_diffs) / float(len(pass_mean_diffs))
            parity_verified = True

        # 5. Optional dynamic INT8 quantization (with external data support for > 1.8 GiB models).
        staged_int8: Path | None = None
        int8_bytes: int | None = None
        int8_sha256: str | None = None
        if config.quantize_int8:
            staged_int8 = staging_dir / ONNX_INT8_MODEL_FILENAME
            pre_quant_known: set[str] = {
                ONNX_MODEL_FILENAME,
                SPM_MODEL_FILENAME,
                STREAM_CONFIG_FILENAME,
            }
            if staged_preproc is not None:
                pre_quant_known.add(PREPROCESSOR_CONFIG_FILENAME)
            pre_quant_extra = _collect_extra_staged_files(staging_dir, frozenset(pre_quant_known))
            total_fp32_bytes = onnx_bytes + sum(
                int((staging_dir / extra_name).stat().st_size) for extra_name in pre_quant_extra
            )
            needs_external_data = bool(pre_quant_extra) or (
                total_fp32_bytes >= EXTERNAL_DATA_THRESHOLD_BYTES
            )

            if quantizer is not None:
                quantizer(staged_onnx, staged_int8)
            else:
                ort_quant = _lazy_import("onnxruntime.quantization")
                quant_kwargs: dict[str, Any] = {
                    "model_input": str(staged_onnx),
                    "model_output": str(staged_int8),
                    "weight_type": ort_quant.QuantType.QInt8,
                }
                if needs_external_data:
                    try:
                        q_params = inspect.signature(ort_quant.quantize_dynamic).parameters
                        if "use_external_data_format" in q_params or any(
                            p.kind is inspect.Parameter.VAR_KEYWORD for p in q_params.values()
                        ):
                            quant_kwargs["use_external_data_format"] = True
                    except (TypeError, ValueError):
                        quant_kwargs["use_external_data_format"] = True
                try:
                    ort_quant.quantize_dynamic(**quant_kwargs)
                except TypeError:
                    if "use_external_data_format" in quant_kwargs:
                        quant_kwargs.pop("use_external_data_format")
                        ort_quant.quantize_dynamic(**quant_kwargs)
                    else:
                        raise
            if _is_symlink_or_junction(staged_int8) or not staged_int8.is_file():
                raise RuntimeError(
                    f"INT8 quantizer did not produce a valid regular file at {staged_int8}."
                )
            int8_bytes = int(staged_int8.stat().st_size)
            if int8_bytes <= 0:
                raise RuntimeError(f"Quantized INT8 ONNX file is empty: {staged_int8}")
            int8_sha256 = _sha256_file(staged_int8)

        # 6. Compute SHA-256 digests (including any external *.data weight files) & write manifest.
        onnx_sha256 = _sha256_file(staged_onnx)
        checksums: dict[str, str] = {
            ONNX_MODEL_FILENAME: onnx_sha256,
            SPM_MODEL_FILENAME: _sha256_file(staged_spm),
            STREAM_CONFIG_FILENAME: _sha256_file(staged_cfg),
        }
        files_to_commit: list[str] = [
            ONNX_MODEL_FILENAME,
            SPM_MODEL_FILENAME,
            STREAM_CONFIG_FILENAME,
        ]
        if staged_preproc is not None:
            checksums[PREPROCESSOR_CONFIG_FILENAME] = _sha256_file(staged_preproc)
            files_to_commit.append(PREPROCESSOR_CONFIG_FILENAME)
        if staged_int8 is not None and int8_sha256 is not None:
            checksums[ONNX_INT8_MODEL_FILENAME] = int8_sha256
            files_to_commit.append(ONNX_INT8_MODEL_FILENAME)

        # Preserve external ONNX tensor data files (e.g. >2 GiB FP32 *.onnx.data shards).
        external_data_files = _collect_extra_staged_files(staging_dir, frozenset(files_to_commit))
        for extra_name in external_data_files:
            checksums[extra_name] = _sha256_file(staging_dir / extra_name)
            files_to_commit.append(extra_name)

        final_onnx_path = out_dir / ONNX_MODEL_FILENAME
        final_int8_path = (out_dir / ONNX_INT8_MODEL_FILENAME) if staged_int8 is not None else None
        final_manifest_path = out_dir / ONNX_MANIFEST_FILENAME
        final_spm_path = out_dir / SPM_MODEL_FILENAME
        final_cfg_path = out_dir / STREAM_CONFIG_FILENAME

        result = OnnxExportResult(
            onnx_path=str(final_onnx_path),
            int8_onnx_path=str(final_int8_path) if final_int8_path is not None else None,
            manifest_path=str(final_manifest_path),
            spm_model_path=str(final_spm_path),
            stream_config_path=str(final_cfg_path),
            opset_version=config.opset_version,
            onnx_bytes=onnx_bytes,
            int8_bytes=int8_bytes,
            parity_verified=parity_verified,
            max_abs_diff=max_abs_diff,
            mean_abs_diff=mean_abs_diff,
            sha256=onnx_sha256,
        )
        # The manifest ships with the model, so it names files instead of local paths.
        manifest_result = {
            key: Path(value).name if key.endswith("_path") and value is not None else value
            for key, value in result.to_dict().items()
        }

        manifest_payload: dict[str, Any] = {
            "format_version": 1,
            "model_family": "quraq-stream-ctc",
            "opset_version": config.opset_version,
            "input_names": list(ONNX_INPUT_NAMES),
            "output_names": list(ONNX_OUTPUT_NAMES),
            "dynamic_axes": {
                tensor_name: {str(axis): axis_name for axis, axis_name in axes.items()}
                for tensor_name, axes in ONNX_DYNAMIC_AXES.items()
            },
            "dummy_input_shape": {
                "input_features": [1, config.dummy_num_frames, config.num_mel_bins],
                "attention_mask": [1, config.dummy_num_frames],
            },
            "parity_checked_frame_lengths": parity_checked_frame_lengths,
            "external_data_files": external_data_files,
            "stream_config": stream_cfg.to_dict(),
            "export_result": manifest_result,
            "sha256_checksums": checksums,
        }
        staged_manifest = staging_dir / ONNX_MANIFEST_FILENAME
        staged_manifest.write_text(
            json.dumps(
                manifest_payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        # Commit manifest last so its presence guarantees all referenced artifacts exist.
        files_to_commit.append(ONNX_MANIFEST_FILENAME)

        # 7. Atomically move staged files into output_dir.
        _commit_staged_files_atomically(staging_dir, out_dir, files_to_commit)
        return result
    finally:
        train_fn = getattr(stream_module, "train", None)
        if callable(train_fn):
            train_fn(was_training)
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)


__all__ = [
    "EXTERNAL_DATA_THRESHOLD_BYTES",
    "MAX_DUMMY_FRAMES",
    "MAX_MEL_BINS",
    "MAX_OPSET_VERSION",
    "MIN_DUMMY_FRAMES",
    "MIN_MEL_BINS",
    "MIN_OPSET_VERSION",
    "ONNX_DYNAMIC_AXES",
    "ONNX_INPUT_NAMES",
    "ONNX_INT8_MODEL_FILENAME",
    "ONNX_MANIFEST_FILENAME",
    "ONNX_MODEL_FILENAME",
    "ONNX_OUTPUT_NAMES",
    "OnnxExportConfig",
    "OnnxExportResult",
    "export_quraq_stream_onnx",
]
