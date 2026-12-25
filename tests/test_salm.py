"""Unit and regression tests for Quraq SALM model and multi-GPU DDP trainer.

All core tests run in pure Python without requiring a GPU or optional ``[train]``
dependencies (using a deterministic reverse-mode autograd tensor double so exact
chunked CE equivalence, Conv1d downsampling, gradient flow, checkpoint roundtrips,
and trainer orchestration are verified on CPU in <2s). When ``torch`` is installed,
additional real-PyTorch tests verify exact numerical equivalence against native
``torch.nn.functional.cross_entropy`` and ``nn.Module`` autograd.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import subprocess
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from quraq.data.license_gate import PolicyMode
from quraq.data.manifest import AudioManifestEntry, WordSpan, write_manifest_jsonl
from quraq.training import salm_model as model_mod
from quraq.training import salm_trainer as trainer_mod
from quraq.training.losses import IGNORE_INDEX
from quraq.training.qwen3_asr_trainer import TrainingGateError
from quraq.training.salm_model import (
    DEFAULT_SALM_PROMPT_TEMPLATE,
    QuraqSALMConfig,
    QuraqSALMRuntime,
    _inject_prompt_context,
    _load_audio_encoder,
    _load_remapped_text_weights_from_safetensors,
    _load_text_only_llm,
    _remap_language_model_state_dict,
    _resolve_safe_shard_path,
    build_audio_projector,
    compute_chunked_cs_cross_entropy,
    compute_projected_length,
    compute_whisper_encoder_frames,
)
from quraq.training.salm_trainer import (
    SALMCollator,
    SALMDataset,
    SALMTrainConfig,
    SALMTrainingResult,
    _evaluate_salm_validation_loss,
    _validate_resume_arch_compatibility,
    build_salm_optimizer_param_groups,
    cast_trainable_params_to_fp32,
    configure_salm_trainable_params,
    run_salm_training,
    validate_salm_training_gates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_clean.yaml"
_HAS_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# Compact Pure-Python Reverse-Mode Autograd Tensor & NN Double
# ---------------------------------------------------------------------------


def _infer_shape(data: Any) -> tuple[int, ...]:
    if isinstance(data, list):
        if not data:
            return (0,)
        return (len(data), *_infer_shape(data[0]))
    return ()


def _flatten(data: Any) -> list[Any]:
    if isinstance(data, list):
        out: list[Any] = []
        for item in data:
            out.extend(_flatten(item))
        return out
    return [data]


def _unflatten(flat: Sequence[Any], shape: tuple[int, ...]) -> Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = math.prod(shape[1:])
    return [_unflatten(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _deep_copy_nested(data: Any) -> Any:
    if isinstance(data, list):
        return [_deep_copy_nested(x) for x in data]
    return data


def _zeros_nested(shape: tuple[int, ...], fill: Any = 0.0) -> Any:
    if not shape:
        return fill
    return [_zeros_nested(shape[1:], fill) for _ in range(shape[0])]


def _add_nested_inplace(acc: list[Any], inc: list[Any]) -> None:
    for idx in range(len(acc)):
        if isinstance(acc[idx], list):
            _add_nested_inplace(acc[idx], inc[idx])
        else:
            acc[idx] += inc[idx]


class _Tensor:
    """Minimal float/int N-D tensor with exact reverse-mode autograd for CPU unit tests."""

    def __init__(
        self,
        data: Any,
        *,
        dtype: str = "float32",
        device: str = "cpu",
        requires_grad: bool = False,
        _parents: tuple[_Tensor, ...] = (),
        _backward_fn: Callable[[Any], None] | None = None,
    ) -> None:
        if isinstance(data, _Tensor):
            data = _deep_copy_nested(data.data)
        self.data: Any = data
        self.dtype: str = dtype
        self.device: str = device
        self.requires_grad: bool = requires_grad
        self.grad: _Tensor | None = None
        self._parents: tuple[_Tensor, ...] = _parents
        self._backward_fn = _backward_fn

    @property
    def shape(self) -> tuple[int, ...]:
        return _infer_shape(self.data)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def _accumulate_grad(self, grad_data: Any) -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = _Tensor(_deep_copy_nested(grad_data), dtype="float32", device=self.device)
        elif isinstance(self.grad.data, list):
            _add_nested_inplace(self.grad.data, grad_data)
        else:
            self.grad.data += grad_data

    def backward(self) -> None:
        topo: list[_Tensor] = []
        visited: set[int] = set()

        def _build(node: _Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._parents:
                _build(parent)
            topo.append(node)

        _build(self)
        self.grad = _Tensor(
            _zeros_nested(self.shape, 1.0) if self.shape else 1.0,
            dtype="float32",
            device=self.device,
        )
        for node in reversed(topo):
            if node._backward_fn is not None and node.grad is not None:
                node._backward_fn(node.grad.data)

    def detach(self) -> _Tensor:
        return _Tensor(_deep_copy_nested(self.data), dtype=self.dtype, device=self.device)

    def cpu(self) -> _Tensor:
        return self

    def contiguous(self) -> _Tensor:
        return self

    def to(
        self,
        device: Any = None,
        dtype: Any = None,
        non_blocking: bool = False,
    ) -> _Tensor:
        del non_blocking
        target_dev = str(device) if device is not None else self.device
        target_dtype = str(dtype) if dtype is not None else self.dtype
        out = _Tensor(
            _deep_copy_nested(self.data),
            dtype=target_dtype,
            device=target_dev,
            requires_grad=self.requires_grad,
            _parents=(self,) if self.requires_grad else (),
            _backward_fn=(lambda g: self._accumulate_grad(g)) if self.requires_grad else None,
        )
        return out

    def float(self) -> _Tensor:
        flat = [float(x) for x in _flatten(self.data)]
        data = _unflatten(flat, self.shape) if self.shape else flat[0]
        return _Tensor(
            data,
            dtype="float32",
            device=self.device,
            requires_grad=self.requires_grad,
            _parents=(self,) if self.requires_grad else (),
            _backward_fn=(lambda g: self._accumulate_grad(g)) if self.requires_grad else None,
        )

    def item(self) -> int | float:
        flat = _flatten(self.data)
        if len(flat) != 1:
            raise ValueError(f"item() requires 1 element, got {len(flat)}")
        return flat[0]

    def tolist(self) -> Any:
        return _deep_copy_nested(self.data)

    def reshape(self, *shape: int) -> _Tensor:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        flat = _flatten(self.data)
        total = len(flat)
        neg_idx = [i for i, d in enumerate(shape) if d == -1]
        resolved = list(shape)
        if neg_idx:
            known = math.prod(d for d in shape if d != -1)
            resolved[neg_idx[0]] = total // max(1, known)
        res_shape = tuple(resolved)
        out_data = _unflatten(flat, res_shape)
        orig_shape = self.shape

        def _bw(g: Any) -> None:
            self._accumulate_grad(_unflatten(_flatten(g), orig_shape))

        return _Tensor(
            out_data,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            _parents=(self,) if self.requires_grad else (),
            _backward_fn=_bw if self.requires_grad else None,
        )

    def unsqueeze(self, dim: int) -> _Tensor:
        if dim < 0:
            dim = self.ndim + 1 + dim
        if dim == 0:
            data = [_deep_copy_nested(self.data)]
        elif dim == self.ndim:

            def _wrap_leaf(x: Any) -> Any:
                return [_wrap_leaf(v) for v in x] if isinstance(x, list) else [x]

            data = _wrap_leaf(self.data)
        else:
            raise NotImplementedError(f"unsqueeze dim={dim}")
        orig_shape = self.shape
        return _Tensor(
            data,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            _parents=(self,) if self.requires_grad else (),
            _backward_fn=(lambda g: self._accumulate_grad(_unflatten(_flatten(g), orig_shape)))
            if self.requires_grad
            else None,
        )

    def expand(self, *sizes: int) -> _Tensor:
        if len(sizes) == 2 and self.ndim == 2 and self.shape[0] == 1:
            b = sizes[0]
            return _Tensor(
                [_deep_copy_nested(self.data[0]) for _ in range(b)],
                dtype=self.dtype,
                device=self.device,
            )
        raise NotImplementedError(f"expand({sizes}) on shape {self.shape}")

    def transpose(self, dim0: int, dim1: int) -> _Tensor:
        if (dim0, dim1) in ((1, 2), (2, 1)) and self.ndim == 3:
            b, d1, d2 = self.shape
            out = [[[self.data[bi][i][j] for i in range(d1)] for j in range(d2)] for bi in range(b)]

            def _bw(g: Any) -> None:
                gx = [[[g[bi][j][i] for j in range(d2)] for i in range(d1)] for bi in range(b)]
                self._accumulate_grad(gx)

            return _Tensor(
                out,
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                _parents=(self,) if self.requires_grad else (),
                _backward_fn=_bw if self.requires_grad else None,
            )
        raise NotImplementedError(f"transpose({dim0}, {dim1}) on shape {self.shape}")

    def sum(self) -> _Tensor:
        total = float(sum(_flatten(self.data)))
        orig_shape = self.shape

        def _bw(g: Any) -> None:
            self._accumulate_grad(_zeros_nested(orig_shape, float(g)))

        return _Tensor(
            total,
            dtype="float32",
            device=self.device,
            requires_grad=self.requires_grad,
            _parents=(self,) if self.requires_grad else (),
            _backward_fn=_bw if self.requires_grad else None,
        )

    def __ne__(self, other: Any) -> _Tensor:  # type: ignore[override]
        flat = [bool(x != other) for x in _flatten(self.data)]
        return _Tensor(_unflatten(flat, self.shape), dtype="bool", device=self.device)

    def __gt__(self, other: Any) -> _Tensor:
        flat = [bool(x > other) for x in _flatten(self.data)]
        return _Tensor(_unflatten(flat, self.shape), dtype="bool", device=self.device)

    def __sub__(self, other: Any) -> _Tensor:
        if isinstance(other, (int, float)):
            flat = [x - other for x in _flatten(self.data)]
            return _Tensor(_unflatten(flat, self.shape), dtype=self.dtype, device=self.device)
        raise NotImplementedError

    def __floordiv__(self, other: int) -> _Tensor:
        flat = [int(x) // int(other) for x in _flatten(self.data)]
        return _Tensor(_unflatten(flat, self.shape), dtype=self.dtype, device=self.device)

    def __add__(self, other: Any) -> _Tensor:
        if isinstance(other, (int, float)):
            if not self.shape:
                res = self.data + other
            else:
                res = _unflatten([x + other for x in _flatten(self.data)], self.shape)
            return _Tensor(
                res,
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                _parents=(self,) if self.requires_grad else (),
                _backward_fn=(lambda g: self._accumulate_grad(g)) if self.requires_grad else None,
            )
        if isinstance(other, _Tensor):
            if not self.shape and not other.shape:
                res = self.data + other.data
            else:
                res = _unflatten(
                    [a + b for a, b in zip(_flatten(self.data), _flatten(other.data), strict=True)],
                    self.shape,
                )
            req = self.requires_grad or other.requires_grad

            def _bw(g: Any) -> None:
                if self.requires_grad:
                    self._accumulate_grad(g)
                if other.requires_grad:
                    other._accumulate_grad(g)

            return _Tensor(
                res,
                dtype=self.dtype,
                device=self.device,
                requires_grad=req,
                _parents=(self, other) if req else (),
                _backward_fn=_bw if req else None,
            )
        return NotImplemented

    def __mul__(self, other: Any) -> _Tensor:
        if isinstance(other, (int, float)):
            scalar = float(other)
            if not self.shape:
                res: Any = self.data * scalar
            else:
                res = _unflatten([x * scalar for x in _flatten(self.data)], self.shape)

            def _bw_s(g: Any) -> None:
                if not self.shape:
                    self._accumulate_grad(g * scalar)
                else:
                    self._accumulate_grad(_unflatten([x * scalar for x in _flatten(g)], self.shape))

            return _Tensor(
                res,
                dtype="float32",
                device=self.device,
                requires_grad=self.requires_grad,
                _parents=(self,) if self.requires_grad else (),
                _backward_fn=_bw_s if self.requires_grad else None,
            )
        if isinstance(other, _Tensor):
            # Support same-shape or (B, T, D) * (B, T, 1) broadcast.
            if self.shape == other.shape:
                s_flat = _flatten(self.data)
                o_flat = _flatten(other.data)
                res = _unflatten([a * b for a, b in zip(s_flat, o_flat, strict=True)], self.shape)
                req = self.requires_grad or other.requires_grad

                def _bw(g: Any) -> None:
                    g_flat = _flatten(g)
                    if self.requires_grad:
                        self._accumulate_grad(
                            _unflatten(
                                [gv * ov for gv, ov in zip(g_flat, o_flat, strict=True)], self.shape
                            )
                        )
                    if other.requires_grad:
                        other._accumulate_grad(
                            _unflatten(
                                [gv * sv for gv, sv in zip(g_flat, s_flat, strict=True)],
                                other.shape,
                            )
                        )

                return _Tensor(
                    res,
                    dtype="float32",
                    device=self.device,
                    requires_grad=req,
                    _parents=(self, other) if req else (),
                    _backward_fn=_bw if req else None,
                )
            if self.ndim == 3 and other.ndim == 3 and other.shape[2] == 1:
                b, t, d = self.shape
                out = [
                    [
                        [self.data[bi][ti][di] * other.data[bi][ti][0] for di in range(d)]
                        for ti in range(t)
                    ]
                    for bi in range(b)
                ]
                req = self.requires_grad or other.requires_grad

                def _bw_bc(g: Any) -> None:
                    if self.requires_grad:
                        gx = [
                            [
                                [g[bi][ti][di] * other.data[bi][ti][0] for di in range(d)]
                                for ti in range(t)
                            ]
                            for bi in range(b)
                        ]
                        self._accumulate_grad(gx)

                return _Tensor(
                    out,
                    dtype="float32",
                    device=self.device,
                    requires_grad=req,
                    _parents=(self, other) if req else (),
                    _backward_fn=_bw_bc if req else None,
                )
        return NotImplemented

    def __truediv__(self, other: Any) -> _Tensor:
        if isinstance(other, (int, float)):
            return self * (1.0 / float(other))
        if isinstance(other, _Tensor) and not self.shape and not other.shape:
            denom = float(other.data)
            val = float(self.data) / denom
            req = self.requires_grad or other.requires_grad

            def _bw(g: Any) -> None:
                if self.requires_grad:
                    self._accumulate_grad(float(g) / denom)
                if other.requires_grad:
                    other._accumulate_grad(-float(g) * float(self.data) / (denom * denom))

            return _Tensor(
                val,
                dtype="float32",
                device=self.device,
                requires_grad=req,
                _parents=(self, other) if req else (),
                _backward_fn=_bw if req else None,
            )
        return NotImplemented

    def __getitem__(self, idx: Any) -> _Tensor:
        # Boolean mask indexing on 1D or 2D tensor: tensor[mask]
        if isinstance(idx, _Tensor) and idx.dtype == "bool":
            mask_flags = _flatten(idx.data)
            selected_indices = [i for i, flag in enumerate(mask_flags) if flag]
            selected = [self.data[i] for i in selected_indices]
            orig_shape = self.shape

            def _bw_mask(g: Any) -> None:
                gx = _zeros_nested(orig_shape, 0.0)
                for out_pos, src_pos in enumerate(selected_indices):
                    gx[src_pos] = _deep_copy_nested(g[out_pos])
                self._accumulate_grad(gx)

            return _Tensor(
                selected,
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                _parents=(self,) if self.requires_grad else (),
                _backward_fn=_bw_mask if self.requires_grad else None,
            )

        if isinstance(idx, int):
            orig_shape = self.shape

            def _bw_int(g: Any) -> None:
                gx = _zeros_nested(orig_shape, 0.0)
                gx[idx] = _deep_copy_nested(g)
                self._accumulate_grad(gx)

            return _Tensor(
                _deep_copy_nested(self.data[idx]),
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                _parents=(self,) if self.requires_grad else (),
                _backward_fn=_bw_int if self.requires_grad else None,
            )

        if isinstance(idx, slice):
            indices = range(*idx.indices(len(self.data)))
            orig_shape = self.shape

            def _bw_slice(g: Any) -> None:
                gx = _zeros_nested(orig_shape, 0.0)
                for out_i, src_i in enumerate(indices):
                    gx[src_i] = _deep_copy_nested(g[out_i])
                self._accumulate_grad(gx)

            return _Tensor(
                _deep_copy_nested(self.data[idx]),
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                _parents=(self,) if self.requires_grad else (),
                _backward_fn=_bw_slice if self.requires_grad else None,
            )

        if isinstance(idx, tuple):
            # Support 2D/3D slicing like [:, :-1, :], [:, 1:], [i, :n, :], [:, :k, :]
            if self.ndim == 2 and len(idx) == 2:
                r_idx, c_idx = idx
                r_list = (
                    [r_idx]
                    if isinstance(r_idx, int)
                    else list(range(*r_idx.indices(self.shape[0])))
                )
                c_list = (
                    [c_idx]
                    if isinstance(c_idx, int)
                    else list(range(*c_idx.indices(self.shape[1])))
                )
                if isinstance(r_idx, int) and isinstance(c_idx, int):
                    out_d: Any = self.data[r_idx][c_idx]
                elif isinstance(r_idx, int):
                    out_d = [self.data[r_idx][c] for c in c_list]
                elif isinstance(c_idx, int):
                    out_d = [self.data[r][c_idx] for r in r_list]
                else:
                    out_d = [[self.data[r][c] for c in c_list] for r in r_list]
                orig_shape = self.shape

                def _bw_2d(g: Any) -> None:
                    gx = _zeros_nested(orig_shape, 0.0)
                    if isinstance(r_idx, slice) and isinstance(c_idx, slice):
                        for oi, ri in enumerate(r_list):
                            for oj, cj in enumerate(c_list):
                                gx[ri][cj] = g[oi][oj]
                    elif isinstance(r_idx, int) and isinstance(c_idx, slice):
                        for oj, cj in enumerate(c_list):
                            gx[r_idx][cj] = g[oj]
                    self._accumulate_grad(gx)

                return _Tensor(
                    out_d,
                    dtype=self.dtype,
                    device=self.device,
                    requires_grad=self.requires_grad,
                    _parents=(self,) if self.requires_grad else (),
                    _backward_fn=_bw_2d if self.requires_grad else None,
                )

            if self.ndim == 3 and len(idx) == 3:
                b_idx, t_idx, d_idx = idx
                b_list = (
                    [b_idx]
                    if isinstance(b_idx, int)
                    else list(range(*b_idx.indices(self.shape[0])))
                )
                t_list = (
                    [t_idx]
                    if isinstance(t_idx, int)
                    else list(range(*t_idx.indices(self.shape[1])))
                )
                d_list = (
                    [d_idx]
                    if isinstance(d_idx, int)
                    else list(range(*d_idx.indices(self.shape[2])))
                )
                if isinstance(b_idx, int) and isinstance(t_idx, slice) and isinstance(d_idx, slice):
                    out_3d = [[self.data[b_idx][ti][di] for di in d_list] for ti in t_list]
                    orig_shape = self.shape

                    def _bw_3d_b(g: Any) -> None:
                        gx = _zeros_nested(orig_shape, 0.0)
                        for ot, ti in enumerate(t_list):
                            for od, di in enumerate(d_list):
                                gx[b_idx][ti][di] = g[ot][od]
                        self._accumulate_grad(gx)

                    return _Tensor(
                        out_3d,
                        dtype=self.dtype,
                        device=self.device,
                        requires_grad=self.requires_grad,
                        _parents=(self,) if self.requires_grad else (),
                        _backward_fn=_bw_3d_b if self.requires_grad else None,
                    )
                if (
                    isinstance(b_idx, slice)
                    and isinstance(t_idx, slice)
                    and isinstance(d_idx, slice)
                ):
                    out_3d = [
                        [[self.data[bi][ti][di] for di in d_list] for ti in t_list] for bi in b_list
                    ]
                    orig_shape = self.shape

                    def _bw_3d_s(g: Any) -> None:
                        gx = _zeros_nested(orig_shape, 0.0)
                        for ob, bi in enumerate(b_list):
                            for ot, ti in enumerate(t_list):
                                for od, di in enumerate(d_list):
                                    gx[bi][ti][di] = g[ob][ot][od]
                        self._accumulate_grad(gx)

                    return _Tensor(
                        out_3d,
                        dtype=self.dtype,
                        device=self.device,
                        requires_grad=self.requires_grad,
                        _parents=(self,) if self.requires_grad else (),
                        _backward_fn=_bw_3d_s if self.requires_grad else None,
                    )

        raise NotImplementedError(f"Unsupported indexing {idx!r} on shape {self.shape}")


class _FakeF:
    """Exact pure-Python implementations of ``F.linear`` and ``F.cross_entropy``."""

    def __init__(self) -> None:
        self.linear_call_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.linear_weight_dtypes: list[str] = []
        self.ce_logits_dtypes: list[str] = []

    def linear(
        self,
        inp: _Tensor,
        weight: _Tensor,
        bias: _Tensor | None = None,
    ) -> _Tensor:
        self.linear_call_shapes.append((inp.shape, weight.shape))
        self.linear_weight_dtypes.append(weight.dtype)
        out_features, in_features = weight.shape
        orig_shape = inp.shape
        rows = inp.reshape(-1, in_features).data
        w_data = weight.data
        b_data = bias.data if bias is not None else None

        out_rows: list[list[float]] = []
        for row in rows:
            out_row: list[float] = []
            for o in range(out_features):
                acc = sum(row[k] * w_data[o][k] for k in range(in_features))
                if b_data is not None:
                    acc += b_data[o]
                out_row.append(acc)
            out_rows.append(out_row)

        out_shape = (*orig_shape[:-1], out_features)
        out_data = _unflatten(_flatten(out_rows), out_shape)
        req = inp.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)

        def _bw(g: Any) -> None:
            g_rows = _unflatten(_flatten(g), (len(rows), out_features))
            if inp.requires_grad:
                gx_rows = [
                    [
                        sum(g_rows[r][o] * w_data[o][k] for o in range(out_features))
                        for k in range(in_features)
                    ]
                    for r in range(len(rows))
                ]
                inp._accumulate_grad(_unflatten(_flatten(gx_rows), orig_shape))
            if weight.requires_grad:
                gw = [
                    [
                        sum(g_rows[r][o] * rows[r][k] for r in range(len(rows)))
                        for k in range(in_features)
                    ]
                    for o in range(out_features)
                ]
                weight._accumulate_grad(gw)
            if bias is not None and bias.requires_grad:
                gb = [sum(g_rows[r][o] for r in range(len(rows))) for o in range(out_features)]
                bias._accumulate_grad(gb)

        parents: tuple[_Tensor, ...] = (inp, weight, bias) if bias is not None else (inp, weight)
        return _Tensor(
            out_data,
            dtype=weight.dtype,
            device=inp.device,
            requires_grad=req,
            _parents=parents if req else (),
            _backward_fn=_bw if req else None,
        )

    def cross_entropy(
        self,
        logits: _Tensor,
        targets: _Tensor,
        *,
        ignore_index: int = IGNORE_INDEX,
        reduction: str = "mean",
    ) -> _Tensor:
        self.ce_logits_dtypes.append(logits.dtype)
        n_rows, vocab = logits.shape
        tgt_list = [int(t) for t in _flatten(targets.data)]
        probs_all: list[list[float]] = []
        losses: list[float] = []

        for r in range(n_rows):
            row = logits.data[r]
            max_v = max(row)
            exps = [math.exp(x - max_v) for x in row]
            denom = sum(exps)
            probs = [e / denom for e in exps]
            probs_all.append(probs)
            y = tgt_list[r]
            if y == ignore_index:
                losses.append(0.0)
            else:
                losses.append(-math.log(max(probs[y], 1e-30)))

        if reduction == "none":

            def _bw_none(g: Any) -> None:
                if not logits.requires_grad:
                    return
                gx: list[list[float]] = []
                for r in range(n_rows):
                    y = tgt_list[r]
                    if y == ignore_index:
                        gx.append([0.0] * vocab)
                    else:
                        gr = float(g[r])
                        gx.append(
                            [
                                gr * (probs_all[r][v] - (1.0 if v == y else 0.0))
                                for v in range(vocab)
                            ]
                        )
                logits._accumulate_grad(gx)

            return _Tensor(
                losses,
                dtype="float32",
                device=logits.device,
                requires_grad=logits.requires_grad,
                _parents=(logits,) if logits.requires_grad else (),
                _backward_fn=_bw_none if logits.requires_grad else None,
            )

        valid_cnt = sum(1 for y in tgt_list if y != ignore_index)
        mean_val = sum(losses) / float(max(1, valid_cnt))
        return _Tensor(mean_val, dtype="float32", device=logits.device)


class _Module:
    """Minimal ``nn.Module`` double tracking parameters, submodules, and state_dict."""

    def __init__(self) -> None:
        self._training: bool = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def train(self, mode: bool = True) -> _Module:
        self._training = mode
        for val in self.__dict__.values():
            if isinstance(val, _Module):
                val.train(mode)
        return self

    def eval(self) -> _Module:
        return self.train(False)

    def named_parameters(self, prefix: str = "") -> list[tuple[str, _Tensor]]:
        out: list[tuple[str, _Tensor]] = []
        for k, val in self.__dict__.items():
            if k.startswith("_"):
                continue
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(val, _Tensor):
                out.append((full, val))
            elif isinstance(val, _Module):
                out.extend(val.named_parameters(prefix=full))
            elif isinstance(val, list):
                for idx, item in enumerate(val):
                    if isinstance(item, _Module):
                        out.extend(item.named_parameters(prefix=f"{full}.{idx}"))
        return out

    def parameters(self) -> list[_Tensor]:
        return [p for _, p in self.named_parameters()]

    def state_dict(self) -> dict[str, _Tensor]:
        return {name: param.detach() for name, param in self.named_parameters()}

    def load_state_dict(self, state: dict[str, _Tensor], strict: bool = True) -> None:
        own = dict(self.named_parameters())
        if strict and set(state.keys()) != set(own.keys()):
            raise RuntimeError(f"State dict key mismatch: {set(state.keys())} vs {set(own.keys())}")
        for name, param in own.items():
            if name in state:
                param.data = _deep_copy_nested(state[name].data)

    def to(self, device: Any = None, dtype: Any = None) -> _Module:
        for param in self.parameters():
            if device is not None:
                param.device = str(device)
            if dtype is not None:
                param.dtype = str(dtype)
        return self


def _init_weights(shape: tuple[int, ...], seed_val: int) -> _Tensor:
    rng = random.Random(seed_val)  # noqa: S311
    flat = [rng.uniform(-0.2, 0.2) for _ in range(math.prod(shape))]
    return _Tensor(_unflatten(flat, shape), dtype="float32", requires_grad=True)


class _Linear(_Module):
    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, seed: int = 1
    ) -> None:
        super().__init__()
        self.weight = _init_weights((out_features, in_features), seed_val=seed + in_features * 7)
        self.bias: _Tensor | None = (
            _Tensor([0.0] * out_features, dtype="float32", requires_grad=True) if bias else None
        )
        self._f = _FakeF()

    def forward(self, x: _Tensor) -> _Tensor:
        return self._f.linear(x, self.weight, self.bias)


class _Conv1d(_Module):
    """Exact 1D convolution with padding and stride supporting reverse-mode autograd."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = _init_weights(
            (out_channels, in_channels, kernel_size),
            seed_val=13 + in_channels * 3 + out_channels,
        )
        self.bias = _Tensor([0.0] * out_channels, dtype="float32", requires_grad=True)

    def forward(self, x: _Tensor) -> _Tensor:
        b, c_in, l_in = x.shape
        l_out = (l_in + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = _zeros_nested((b, self.out_channels, l_out), 0.0)
        for bi in range(b):
            for co in range(self.out_channels):
                b_val = self.bias.data[co]
                for t_out in range(l_out):
                    acc = b_val
                    t_base = t_out * self.stride - self.padding
                    for ci in range(c_in):
                        for k in range(self.kernel_size):
                            t_in = t_base + k
                            if 0 <= t_in < l_in:
                                acc += x.data[bi][ci][t_in] * self.weight.data[co][ci][k]
                    out[bi][co][t_out] = acc

        req = x.requires_grad or self.weight.requires_grad or self.bias.requires_grad

        def _bw(g: Any) -> None:
            if x.requires_grad:
                gx = _zeros_nested((b, c_in, l_in), 0.0)
                for bi in range(b):
                    for co in range(self.out_channels):
                        for t_out in range(l_out):
                            gv = g[bi][co][t_out]
                            t_base = t_out * self.stride - self.padding
                            for ci in range(c_in):
                                for k in range(self.kernel_size):
                                    t_in = t_base + k
                                    if 0 <= t_in < l_in:
                                        gx[bi][ci][t_in] += gv * self.weight.data[co][ci][k]
                x._accumulate_grad(gx)
            if self.weight.requires_grad:
                gw = _zeros_nested((self.out_channels, c_in, self.kernel_size), 0.0)
                for bi in range(b):
                    for co in range(self.out_channels):
                        for t_out in range(l_out):
                            gv = g[bi][co][t_out]
                            t_base = t_out * self.stride - self.padding
                            for ci in range(c_in):
                                for k in range(self.kernel_size):
                                    t_in = t_base + k
                                    if 0 <= t_in < l_in:
                                        gw[co][ci][k] += gv * x.data[bi][ci][t_in]
                self.weight._accumulate_grad(gw)
            if self.bias.requires_grad:
                gb = [
                    sum(g[bi][co][t_out] for bi in range(b) for t_out in range(l_out))
                    for co in range(self.out_channels)
                ]
                self.bias._accumulate_grad(gb)

        return _Tensor(
            out,
            dtype="float32",
            device=x.device,
            requires_grad=req,
            _parents=(x, self.weight, self.bias) if req else (),
            _backward_fn=_bw if req else None,
        )


class _GELU(_Module):
    def forward(self, x: _Tensor) -> _Tensor:
        s2 = math.sqrt(2.0)
        x_flat = _flatten(x.data)
        out_flat = [0.5 * v * (1.0 + math.erf(v / s2)) for v in x_flat]

        def _bw(g: Any) -> None:
            g_flat = _flatten(g)
            gx_flat: list[float] = []
            inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
            for gv, v in zip(g_flat, x_flat, strict=True):
                cdf = 0.5 * (1.0 + math.erf(v / s2))
                pdf = math.exp(-0.5 * v * v) * inv_sqrt_2pi
                gx_flat.append(gv * (cdf + v * pdf))
            x._accumulate_grad(_unflatten(gx_flat, x.shape))

        return _Tensor(
            _unflatten(out_flat, x.shape),
            dtype="float32",
            device=x.device,
            requires_grad=x.requires_grad,
            _parents=(x,) if x.requires_grad else (),
            _backward_fn=_bw if x.requires_grad else None,
        )


class _LayerNorm(_Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = normalized_shape
        self.eps = eps
        self.weight = _Tensor([1.0] * normalized_shape, dtype="float32", requires_grad=True)
        self.bias = _Tensor([0.0] * normalized_shape, dtype="float32", requires_grad=True)

    def forward(self, x: _Tensor) -> _Tensor:
        orig_shape = x.shape
        rows = x.reshape(-1, self.dim).data
        w = self.weight.data
        b = self.bias.data
        out_rows: list[list[float]] = []
        norm_rows: list[list[float]] = []
        inv_stds: list[float] = []
        for row in rows:
            mean = sum(row) / float(self.dim)
            var = sum((v - mean) ** 2 for v in row) / float(self.dim)
            inv_std = 1.0 / math.sqrt(var + self.eps)
            inv_stds.append(inv_std)
            n_row = [(v - mean) * inv_std for v in row]
            norm_rows.append(n_row)
            out_rows.append([n_row[j] * w[j] + b[j] for j in range(self.dim)])

        req = x.requires_grad or self.weight.requires_grad or self.bias.requires_grad

        def _bw(g: Any) -> None:
            g_rows = _unflatten(_flatten(g), (len(rows), self.dim))
            if self.weight.requires_grad:
                gw = [
                    sum(g_rows[r][j] * norm_rows[r][j] for r in range(len(rows)))
                    for j in range(self.dim)
                ]
                self.weight._accumulate_grad(gw)
            if self.bias.requires_grad:
                gb = [sum(g_rows[r][j] for r in range(len(rows))) for j in range(self.dim)]
                self.bias._accumulate_grad(gb)
            if x.requires_grad:
                gx_rows: list[list[float]] = []
                n = float(self.dim)
                for r in range(len(rows)):
                    dxhat = [g_rows[r][j] * w[j] for j in range(self.dim)]
                    sum_dxhat = sum(dxhat)
                    sum_dxhat_xhat = sum(dxhat[j] * norm_rows[r][j] for j in range(self.dim))
                    inv_s = inv_stds[r]
                    gx_rows.append(
                        [
                            (inv_s / n)
                            * (n * dxhat[j] - sum_dxhat - norm_rows[r][j] * sum_dxhat_xhat)
                            for j in range(self.dim)
                        ]
                    )
                x._accumulate_grad(_unflatten(_flatten(gx_rows), orig_shape))

        return _Tensor(
            _unflatten(_flatten(out_rows), orig_shape),
            dtype="float32",
            device=x.device,
            requires_grad=req,
            _parents=(x, self.weight, self.bias) if req else (),
            _backward_fn=_bw if req else None,
        )


class _Sequential(_Module):
    def __init__(self, *layers: _Module) -> None:
        super().__init__()
        self.layers = list(layers)

    def __iter__(self) -> Any:
        return iter(self.layers)

    def forward(self, x: _Tensor) -> _Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _Embedding(_Module):
    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.weight = _init_weights((num_embeddings, embedding_dim), seed_val=99)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, indices: _Tensor) -> _Tensor:
        flat_ids = [int(i) for i in _flatten(indices.data)]
        for tok_id in flat_ids:
            if tok_id < 0 or tok_id >= self.num_embeddings:
                raise IndexError(
                    f"Embedding index {tok_id} out of range [0, {self.num_embeddings})"
                )
        rows = [list(self.weight.data[i]) for i in flat_ids]
        out_shape = (*indices.shape, self.embedding_dim)

        def _bw(g: Any) -> None:
            if not self.weight.requires_grad:
                return
            gw = _zeros_nested((self.num_embeddings, self.embedding_dim), 0.0)
            g_rows = _unflatten(_flatten(g), (len(flat_ids), self.embedding_dim))
            for idx_pos, tok_id in enumerate(flat_ids):
                for d in range(self.embedding_dim):
                    gw[tok_id][d] += g_rows[idx_pos][d]
            self.weight._accumulate_grad(gw)

        return _Tensor(
            _unflatten(_flatten(rows), out_shape),
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=self.weight.requires_grad,
            _parents=(self.weight,) if self.weight.requires_grad else (),
            _backward_fn=_bw if self.weight.requires_grad else None,
        )


def _make_fake_torch_bundle() -> tuple[dict[str, Any], _FakeF]:
    fake_f = _FakeF()

    def _tensor(data: Any, device: Any = "cpu", dtype: str = "float32") -> _Tensor:
        return _Tensor(_deep_copy_nested(data), dtype=dtype, device=str(device or "cpu"))

    def _zeros(shape: Any, device: Any = "cpu", dtype: str = "float32") -> _Tensor:
        sh = (shape,) if isinstance(shape, int) else tuple(shape)
        return _Tensor(_zeros_nested(sh, 0.0), dtype=dtype, device=str(device or "cpu"))

    def _zeros_like(t: _Tensor) -> _Tensor:
        fill: Any = 0 if t.dtype in ("long", "int64") else 0.0
        return _Tensor(_zeros_nested(t.shape, fill), dtype=t.dtype, device=t.device)

    def _full_like(t: _Tensor, fill_value: Any) -> _Tensor:
        return _Tensor(_zeros_nested(t.shape, fill_value), dtype=t.dtype, device=t.device)

    def _where(cond: _Tensor, x: _Tensor, y: _Tensor) -> _Tensor:
        c_flat = _flatten(cond.data)
        x_flat = _flatten(x.data)
        y_flat = _flatten(y.data)
        out = [xv if cv else yv for cv, xv, yv in zip(c_flat, x_flat, y_flat, strict=True)]
        return _Tensor(_unflatten(out, x.shape), dtype=x.dtype, device=x.device)

    def _cat(tensors: Sequence[_Tensor], dim: int = 0) -> _Tensor:
        if dim != 0:
            raise NotImplementedError("cat only implemented for dim=0 in test double")
        dtypes = {t.dtype for t in tensors}
        if len(dtypes) > 1:
            raise RuntimeError(f"torch.cat dtype mismatch: {sorted(dtypes)}")
        out_data: list[Any] = []
        lengths: list[int] = []
        for t in tensors:
            out_data.extend(_deep_copy_nested(t.data))
            lengths.append(len(t.data))
        req = any(t.requires_grad for t in tensors)

        def _bw(g: Any) -> None:
            offset = 0
            for t, ln in zip(tensors, lengths, strict=True):
                if t.requires_grad:
                    t._accumulate_grad(_deep_copy_nested(g[offset : offset + ln]))
                offset += ln

        return _Tensor(
            out_data,
            dtype=tensors[0].dtype,
            device=tensors[0].device,
            requires_grad=req,
            _parents=tuple(tensors) if req else (),
            _backward_fn=_bw if req else None,
        )

    def _stack(tensors: Sequence[_Tensor], dim: int = 0) -> _Tensor:
        if dim != 0:
            raise NotImplementedError("stack only implemented for dim=0 in test double")
        out_data = [_deep_copy_nested(t.data) for t in tensors]
        req = any(t.requires_grad for t in tensors)

        def _bw(g: Any) -> None:
            for idx, t in enumerate(tensors):
                if t.requires_grad:
                    t._accumulate_grad(_deep_copy_nested(g[idx]))

        return _Tensor(
            out_data,
            dtype=tensors[0].dtype,
            device=tensors[0].device,
            requires_grad=req,
            _parents=tuple(tensors) if req else (),
            _backward_fn=_bw if req else None,
        )

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    fake_nn = types.SimpleNamespace(
        Module=_Module,
        Conv1d=_Conv1d,
        Linear=_Linear,
        LayerNorm=_LayerNorm,
        GELU=_GELU,
        Sequential=_Sequential,
        Embedding=_Embedding,
        functional=fake_f,
        utils=types.SimpleNamespace(),
    )

    fake_torch = types.SimpleNamespace(
        float32="float32",
        float64="float64",
        bfloat16="bfloat16",
        long="long",
        int64="int64",
        tensor=_tensor,
        zeros=_zeros,
        zeros_like=_zeros_like,
        full_like=_full_like,
        where=_where,
        cat=_cat,
        stack=_stack,
        no_grad=lambda: _NoGrad(),
        is_grad_enabled=lambda: True,
        manual_seed=lambda _s: None,
        device=lambda d: types.SimpleNamespace(type=str(d).split(":")[0]),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        nn=fake_nn,
    )

    def _save_file(state: dict[str, _Tensor], path: str) -> None:
        serialized = {k: {"data": v.tolist(), "dtype": v.dtype} for k, v in state.items()}
        Path(path).write_text(json.dumps(serialized), encoding="utf-8")

    def _load_file(path: str) -> dict[str, _Tensor]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: _Tensor(v["data"], dtype=v.get("dtype", "float32")) for k, v in raw.items()}

    fake_st_torch = types.SimpleNamespace(save_file=_save_file, load_file=_load_file)

    mods = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_f,
        "safetensors.torch": fake_st_torch,
    }
    return mods, fake_f


def _make_lazy_loader(mods: dict[str, Any]) -> Callable[[str], Any]:
    def _loader(name: str) -> Any:
        if name in mods:
            return mods[name]
        raise ImportError(f"Mock module not installed: {name}")

    return _loader


class _TinyEncoder(_Module):
    """Synthetic Whisper-like encoder emitting fixed 30s padded ``(B, enc_len, enc_dim)``."""

    def __init__(self, enc_dim: int = 8, enc_len: int = 1500) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self.enc_len = enc_len
        self.proj = _Linear(1, enc_dim, seed=5)

    def forward(self, input_features: _Tensor) -> Any:
        b = input_features.shape[0]
        # Produce deterministic (B, enc_len, enc_dim) with non-zero values even on tail frames
        # so tests can verify that trimming & zero-masking happen BEFORE the projector.
        out = [
            [
                [0.1 * ((bi + 1) + (ti % 7) * 0.1 + di * 0.05) for di in range(self.enc_dim)]
                for ti in range(self.enc_len)
            ]
            for bi in range(b)
        ]
        # Connect to self.proj.weight so requires_grad tracks encoder trainability.
        scale = self.proj.weight.sum() * 0.0 + 1.0
        hidden = (
            _Tensor(out, dtype="float32", requires_grad=self.proj.weight.requires_grad)
            * scale.item()
        )
        return types.SimpleNamespace(last_hidden_state=hidden)


class _TinyBackbone(_Module):
    """Tiny causal sequence mixer + linear projection simulating a CausalLM transformer."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_proj = _Linear(hidden_size, hidden_size, seed=21)
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        *,
        inputs_embeds: _Tensor,
        attention_mask: _Tensor,
        use_cache: bool = False,
    ) -> Any:
        self.calls.append(
            {
                "inputs_embeds_shape": inputs_embeds.shape,
                "attention_mask": attention_mask.tolist(),
                "use_cache": use_cache,
            }
        )
        # Causal prefix mean (causal self-attention proxy) so target positions attend to
        # audio and prompt embeddings, enabling real gradient flow back to the projector.
        b, seq_len, h_dim = inputs_embeds.shape
        mixed = _zeros_nested((b, seq_len, h_dim), 0.0)
        for bi in range(b):
            running = [0.0] * h_dim
            for ti in range(seq_len):
                for di in range(h_dim):
                    running[di] += inputs_embeds.data[bi][ti][di]
                    mixed[bi][ti][di] = running[di] / float(ti + 1)

        def _bw_causal(g: Any) -> None:
            if not inputs_embeds.requires_grad:
                return
            gx = _zeros_nested((b, seq_len, h_dim), 0.0)
            for bi in range(b):
                for ti in range(seq_len):
                    scale = 1.0 / float(ti + 1)
                    for si in range(ti + 1):
                        for di in range(h_dim):
                            gx[bi][si][di] += g[bi][ti][di] * scale
            inputs_embeds._accumulate_grad(gx)

        causal_t = _Tensor(
            mixed,
            dtype="float32",
            device=inputs_embeds.device,
            requires_grad=inputs_embeds.requires_grad,
            _parents=(inputs_embeds,) if inputs_embeds.requires_grad else (),
            _backward_fn=_bw_causal if inputs_embeds.requires_grad else None,
        )
        return types.SimpleNamespace(last_hidden_state=self.hidden_proj(causal_t))


class _TinyCausalLM(_Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 12) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.config = types.SimpleNamespace(use_cache=True)
        self.embed_tokens = _Embedding(vocab_size, hidden_size)
        self.model = _TinyBackbone(hidden_size)
        self.lm_head = _Linear(hidden_size, vocab_size, bias=True, seed=31)
        self.full_forward_called = False
        self.generate_calls: list[dict[str, Any]] = []

    def get_input_embeddings(self) -> _Embedding:
        return self.embed_tokens

    def get_output_embeddings(self) -> _Linear:
        return self.lm_head

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self.full_forward_called = True
        raise AssertionError("forward_loss must NOT call full llm.forward() / full lm_head!")

    def generate(self, **kwargs: Any) -> _Tensor:
        self.generate_calls.append(kwargs)
        b = kwargs["inputs_embeds"].shape[0]
        # Return deterministic newly generated token IDs terminated by EOS=2.
        rows = [[5, 6, 2, 0] if i % 2 == 0 else [7, 8, 9, 2] for i in range(b)]
        return _Tensor(rows, dtype="long")

    def save_pretrained(self, out_dir: str, safe_serialization: bool = True) -> None:
        del safe_serialization
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text(
            json.dumps({"model_type": "tiny_causal", "hidden_size": self.hidden_size}),
            encoding="utf-8",
        )


class _TinyTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab = {
            5: "Сәлем",
            6: "әлем",
            7: "Hello",
            8: "қазақ",
            9: "тілі",
        }
        self.encoded_prompts: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        self.encoded_prompts.append(text)
        if text == self.eos_token:
            return [self.eos_token_id]
        words = text.strip().split()
        if not words:
            return [3]
        return [3 + (abs(hash(w)) % 20) for w in words]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 2):
                continue
            parts.append(self._vocab.get(int(tid), f"tok{tid}"))
        return " ".join(parts)

    def save_pretrained(self, out_dir: str) -> None:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text("{}", encoding="utf-8")


class _TinyFeatureExtractor:
    def __call__(
        self,
        waveforms: Sequence[Any],
        *,
        sampling_rate: int = 16_000,
        return_tensors: str = "pt",
    ) -> dict[str, _Tensor]:
        del sampling_rate, return_tensors
        b = len(waveforms)
        # Emit dummy (B, 4, 10) mel tensor.
        return {"input_features": _Tensor(_zeros_nested((b, 4, 10), 0.5), dtype="float32")}

    def save_pretrained(self, out_dir: str) -> None:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "preprocessor_config.json").write_text("{}", encoding="utf-8")


def _make_entry(
    entry_id: str = "utt-1",
    *,
    audio_path: str = "clip.wav",
    duration_s: float = 2.0,
    text: str = "Сәлем әлем",
    language: str | None = "kk",
    dataset: str | None = "issai/Kazakh_Speech_Corpus_2",
    words: tuple[WordSpan, ...] = (),
) -> AudioManifestEntry:
    return AudioManifestEntry(
        id=entry_id,
        audio_path=audio_path,
        duration_s=duration_s,
        text=text,
        language=language,
        dataset=dataset,
        words=words,
    )


# ---------------------------------------------------------------------------
# 1. Zero Heavy Top-Level Imports
# ---------------------------------------------------------------------------


class TestZeroHeavyImports:
    def test_salm_modules_have_no_heavy_top_level_imports(self) -> None:
        heavy = ("torch", "transformers", "peft", "safetensors", "numpy", "soundfile")
        code = (
            "import sys, quraq.training.salm_model, quraq.training.salm_trainer; "
            f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
            "assert not loaded, f'Heavy ML deps loaded at import time: {loaded}'"
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. QuraqSALMConfig & Length Math
# ---------------------------------------------------------------------------


class TestSALMConfigAndLengths:
    def test_config_defaults_and_json_roundtrip(self) -> None:
        cfg = QuraqSALMConfig()
        assert cfg.encoder_repo == "openai/whisper-large-v3-turbo"
        assert cfg.llm_repo == "issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer"
        assert cfg.encoder_dim == 1280
        assert cfg.llm_hidden_size == 2560
        assert cfg.projector_hidden_dim == 2048
        assert cfg.downsample_factor == 4
        assert cfg.chunked_ce_chunk_size == 1024
        assert cfg.strip_vision_encoder is True
        assert cfg.use_lora is True
        assert cfg.lora_rank == 64
        assert cfg.lora_alpha == 128
        assert cfg.lora_dropout == pytest.approx(0.05)
        assert cfg.prompt_template == DEFAULT_SALM_PROMPT_TEMPLATE

        payload = cfg.to_dict()
        payload["checkpoint_meta"] = {"format_version": 1, "encoder_saved": False}
        restored = QuraqSALMConfig.from_dict(json.loads(json.dumps(payload)))
        assert restored == cfg

    @pytest.mark.parametrize(
        ("field_name", "bad_val"),
        [
            ("encoder_repo", "   "),
            ("llm_repo", "bad\x00repo"),
            ("encoder_dim", 0),
            ("llm_hidden_size", -4),
            ("projector_hidden_dim", True),
            ("downsample_factor", 3),
            ("downsample_factor", 0),
            ("chunked_ce_chunk_size", 0),
            ("lora_rank", 0),
            ("lora_alpha", -1),
            ("lora_dropout", 1.0),
            ("lora_dropout", -0.1),
            ("prompt_template", ""),
        ],
    )
    def test_config_validation_rejects_invalid_values(self, field_name: str, bad_val: Any) -> None:
        with pytest.raises(ValueError):
            QuraqSALMConfig(**{field_name: bad_val})

    @pytest.mark.parametrize(
        ("enc_len", "df", "expected"),
        [
            (0, 4, 0),
            (1, 4, 1),
            (2, 4, 1),
            (3, 4, 1),
            (4, 4, 1),
            (5, 4, 2),
            (100, 4, 25),
            (101, 4, 26),
            (1500, 4, 375),
            (1500, 2, 750),
            (1500, 1, 1500),
            (1500, 8, 188),
        ],
    )
    def test_compute_projected_length_exact_conv_math(
        self, enc_len: int, df: int, expected: int
    ) -> None:
        assert compute_projected_length(enc_len, downsample_factor=df) == expected

    def test_compute_projected_length_sequence_and_tensor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        assert compute_projected_length([0, 1, 100, 101, 1500], downsample_factor=4) == [
            0,
            1,
            25,
            26,
            375,
        ]
        t_lens = mods["torch"].tensor([0, 1, 100, 101, 1500], dtype="long")
        out = compute_projected_length(t_lens, downsample_factor=4)
        assert out.tolist() == [0, 1, 25, 26, 375]

    def test_compute_whisper_encoder_frames(self) -> None:
        assert compute_whisper_encoder_frames(0) == 1
        assert compute_whisper_encoder_frames(16_000) == 50  # 1.0s
        assert compute_whisper_encoder_frames(40_000) == 125  # 2.5s
        assert compute_whisper_encoder_frames(16_001) == 51  # ceil
        assert compute_whisper_encoder_frames(16_000 * 35) == 1500  # clamped at 30s


# ---------------------------------------------------------------------------
# 3. Chunked CS Cross-Entropy Exact Numerical Equivalence
# ---------------------------------------------------------------------------


class TestChunkedCSCrossEntropy:
    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 1024])
    @pytest.mark.parametrize("use_bias", [True, False])
    def test_exact_equivalence_vs_full_cross_entropy_with_ignore_and_cs_weights(
        self,
        monkeypatch: pytest.MonkeyPatch,
        chunk_size: int,
        use_bias: bool,
    ) -> None:
        mods, fake_f = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        rng = random.Random(123)  # noqa: S311
        bsz, seq_len, hidden, vocab = 2, 7, 6, 17
        h_data = [
            [[rng.uniform(-1.0, 1.0) for _ in range(hidden)] for _ in range(seq_len)]
            for _ in range(bsz)
        ]
        w_data = [[rng.uniform(-0.5, 0.5) for _ in range(hidden)] for _ in range(vocab)]
        b_data = [rng.uniform(-0.2, 0.2) for _ in range(vocab)]

        # Prompt positions masked with -100, target tokens carry CS weights 1.0 / 2.0 / 3.0.
        labels_data = [
            [-100, -100, -100, 3, 11, 2, -100],
            [-100, -100, 4, 0, 15, 9, 2],
        ]
        weights_data = [
            [0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 3.0, 1.5, 2.0, 1.0],
        ]

        h_chunked = _Tensor(_deep_copy_nested(h_data), requires_grad=True)
        w_chunked = _Tensor(_deep_copy_nested(w_data), requires_grad=True)
        b_chunked = _Tensor(_deep_copy_nested(b_data), requires_grad=True) if use_bias else None
        labels_t = _Tensor(labels_data, dtype="long")
        weights_t = _Tensor(weights_data, dtype="float32")

        fake_f.linear_call_shapes.clear()
        chunked_loss = compute_chunked_cs_cross_entropy(
            hidden_states=h_chunked,
            lm_head_weight=w_chunked,
            lm_head_bias=b_chunked,
            labels=labels_t,
            token_weights=weights_t,
            chunk_size=chunk_size,
            ignore_index=IGNORE_INDEX,
        )
        # Verify full (B * (T-1) = 12, V) logits were NEVER materialized:
        # only valid tokens (8 total) are passed in chunks <= chunk_size!
        assert fake_f.linear_call_shapes
        total_rows_projected = 0
        for inp_shape, _ in fake_f.linear_call_shapes:
            assert inp_shape[0] <= chunk_size
            total_rows_projected += inp_shape[0]
        assert total_rows_projected == 8  # 3 valid in row 0 + 5 valid in row 1

        # Exact reference via full F.linear + F.cross_entropy over shifted positions.
        h_ref = _Tensor(_deep_copy_nested(h_data), requires_grad=True)
        w_ref = _Tensor(_deep_copy_nested(w_data), requires_grad=True)
        b_ref = _Tensor(_deep_copy_nested(b_data), requires_grad=True) if use_bias else None
        full_logits = fake_f.linear(h_ref[:, :-1, :].float(), w_ref.float(), b_ref)
        per_tok = fake_f.cross_entropy(
            full_logits.reshape(-1, vocab),
            labels_t[:, 1:].reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        )
        shift_w = _flatten(weights_t[:, 1:].data)
        shift_y = _flatten(labels_t[:, 1:].data)
        eff_w = [wv if yv != IGNORE_INDEX else 0.0 for wv, yv in zip(shift_w, shift_y, strict=True)]
        ref_val = sum(lv * wv for lv, wv in zip(per_tok.tolist(), eff_w, strict=True)) / sum(eff_w)

        assert abs(chunked_loss.item() - ref_val) < 1e-4

        # Verify gradients flow cleanly to hidden_states and lm_head_weight.
        chunked_loss.backward()
        assert h_chunked.grad is not None
        assert w_chunked.grad is not None
        assert any(abs(x) > 1e-6 for x in _flatten(h_chunked.grad.data))
        assert any(abs(x) > 1e-6 for x in _flatten(w_chunked.grad.data))

    def test_all_ignored_returns_differentiable_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mods, fake_f = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        h = _Tensor(_zeros_nested((2, 4, 5), 0.3), requires_grad=True)
        w = _Tensor(_zeros_nested((10, 5), 0.2), requires_grad=True)
        labels = _Tensor([[-100] * 4, [-100] * 4], dtype="long")

        loss = compute_chunked_cs_cross_entropy(h, w, None, labels, chunk_size=2)
        assert loss.item() == pytest.approx(0.0)
        assert loss.requires_grad is True
        assert fake_f.linear_call_shapes == []
        loss.backward()
        assert h.grad is not None
        assert w.grad is not None

    def test_chunked_ce_invokes_gradient_checkpointing_when_multi_chunk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        ckpt_calls: list[bool] = []

        def _fake_checkpoint(fn: Callable[..., Any], *args: Any, use_reentrant: bool = True) -> Any:
            ckpt_calls.append(use_reentrant)
            return fn(*args)

        mods["torch.utils.checkpoint"] = types.SimpleNamespace(checkpoint=_fake_checkpoint)
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        h = _Tensor(_zeros_nested((2, 5, 4), 0.2), requires_grad=True)
        w = _Tensor(_zeros_nested((8, 4), 0.1), requires_grad=True)
        b = _Tensor([0.0] * 8, requires_grad=True)
        labels = _Tensor([[-100, 1, 2, 3, 4], [-100, 5, 6, 7, 0]], dtype="long")
        weights = _Tensor([[0.0, 1.0, 2.0, 1.0, 1.0], [0.0, 1.0, 3.0, 1.0, 1.0]], dtype="float32")

        loss = compute_chunked_cs_cross_entropy(
            h, w, b, labels, token_weights=weights, chunk_size=3
        )
        assert ckpt_calls == [False, False, False]  # 8 valid tokens / chunk_size=3 -> 3 chunks
        assert math.isfinite(loss.item()) and loss.item() > 0.0
        loss.backward()
        assert h.grad is not None and w.grad is not None and b.grad is not None


# ---------------------------------------------------------------------------
# 4. AudioProjector Shape & 4x Downsampling
# ---------------------------------------------------------------------------


class TestAudioProjector:
    @pytest.mark.parametrize("enc_len", [1, 4, 5, 16, 17, 25])
    def test_projector_output_shape_matches_compute_projected_length(
        self, monkeypatch: pytest.MonkeyPatch, enc_len: int
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        proj = build_audio_projector(
            encoder_dim=6,
            projector_hidden_dim=10,
            llm_hidden_size=12,
            downsample_factor=4,
        )
        # Verify exact layer architecture: 2x (Conv1d + GELU) + LayerNorm + MLP + LayerNorm.
        assert len(proj.conv_layers.layers) == 4
        assert isinstance(proj.conv_layers.layers[0], _Conv1d)
        assert isinstance(proj.conv_layers.layers[1], _GELU)
        assert isinstance(proj.conv_layers.layers[2], _Conv1d)
        assert isinstance(proj.conv_layers.layers[3], _GELU)
        assert isinstance(proj.pre_norm, _LayerNorm)
        assert isinstance(proj.fc1, _Linear)
        assert isinstance(proj.act, _GELU)
        assert isinstance(proj.fc2, _Linear)
        assert isinstance(proj.post_norm, _LayerNorm)

        x = _Tensor(_zeros_nested((2, enc_len, 6), 0.25), requires_grad=True)
        y = proj(x)
        expected_len = compute_projected_length(enc_len, downsample_factor=4)
        assert y.shape == (2, expected_len, 12)
        assert proj.compute_output_length(enc_len) == expected_len


# ---------------------------------------------------------------------------
# 5. QuraqSALMRuntime: forward_loss, save/load, generate_batch, model loaders
# ---------------------------------------------------------------------------


class TestQuraqSALMRuntime:
    def _build_tiny_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        enc_len: int = 1500,
    ) -> tuple[QuraqSALMRuntime, dict[str, Any], _FakeF, list[tuple[int, ...]]]:
        mods, fake_f = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        cfg = QuraqSALMConfig(
            encoder_dim=6,
            projector_hidden_dim=10,
            llm_hidden_size=12,
            downsample_factor=4,
            chunked_ce_chunk_size=3,
        )
        encoder = _TinyEncoder(enc_dim=6, enc_len=enc_len)
        raw_proj = build_audio_projector(
            encoder_dim=6,
            projector_hidden_dim=10,
            llm_hidden_size=12,
            downsample_factor=4,
        )
        seen_proj_inputs: list[tuple[int, ...]] = []
        orig_forward = raw_proj.forward

        def _wrapped_proj_forward(x: _Tensor, encoder_lengths: Any | None = None) -> _Tensor:
            seen_proj_inputs.append(x.shape)
            return orig_forward(x, encoder_lengths=encoder_lengths)

        raw_proj.forward = _wrapped_proj_forward
        llm = _TinyCausalLM(vocab_size=32, hidden_size=12)
        runtime = QuraqSALMRuntime(
            encoder=encoder,
            projector=raw_proj,
            llm=llm,
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=cfg,
        )
        return runtime, mods, fake_f, seen_proj_inputs

    def test_forward_loss_trims_whisper_1500_masks_prompt_and_propagates_grads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime, mods, fake_f, seen_proj_inputs = self._build_tiny_runtime(
            monkeypatch, enc_len=1500
        )

        # Whisper outputs 1500 frames, but actual batch clips are 8 and 16 frames!
        input_features = mods["torch"].zeros((2, 4, 10))
        audio_lengths = mods["torch"].tensor([8, 16], dtype="long")
        prompt_ids = mods["torch"].tensor([10, 11, 12], dtype="long")  # 1D shared prompt
        target_ids = mods["torch"].tensor([[5, 6, 2, -100], [7, 8, 9, 2]], dtype="long")
        target_weights = mods["torch"].tensor(
            [[1.0, 2.0, 1.0, 0.0], [1.0, 3.0, 1.5, 1.0]], dtype="float32"
        )

        loss = runtime.forward_loss(
            input_features=input_features,
            audio_lengths=audio_lengths,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            target_weights=target_weights,
        )

        # 1. Whisper 1500 frames MUST be trimmed to max(audio_lengths)=16 BEFORE projection!
        assert seen_proj_inputs == [(2, 16, 6)]

        # 2. LLM full forward / full lm_head MUST NOT have been called; backbone was called.
        assert runtime.llm.full_forward_called is False
        assert len(runtime.llm.model.calls) == 1
        bb_call = runtime.llm.model.calls[0]
        # Sample 0: proj(8)=2 + prompt(3) + target(3) = 8;
        # Sample 1: proj(16)=4 + prompt(3) + target(4) = 11
        assert bb_call["inputs_embeds_shape"] == (2, 11, 12)
        assert bb_call["attention_mask"] == [
            [1] * 8 + [0] * 3,
            [1] * 11,
        ]
        assert bb_call["use_cache"] is False

        # 3. Only valid target tokens (3 + 4 = 7) hit chunked F.linear (chunk_size=3 -> 3+3+1).
        chunk_rows = [shape[0] for shape, _ in fake_f.linear_call_shapes]
        assert chunk_rows == [3, 3, 1]

        # 4. Finite positive loss and real gradient flow to BOTH projector and LLM!
        assert math.isfinite(loss.item()) and loss.item() > 0.0
        loss.backward()
        proj_grads = [p.grad for p in runtime.projector.parameters() if p.grad is not None]
        llm_grads = [p.grad for p in runtime.llm.parameters() if p.grad is not None]
        assert len(proj_grads) > 0
        assert len(llm_grads) > 0
        assert any(abs(v) > 1e-7 for g in proj_grads for v in _flatten(g.data))
        assert any(abs(v) > 1e-7 for g in llm_grads for v in _flatten(g.data))

    def test_audio_zero_masking_before_conv_is_batch_invariant(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime, mods, _, _ = self._build_tiny_runtime(monkeypatch, enc_len=40)

        # Standalone 8-frame sample vs same 8-frame sample batched with a 20-frame sample.
        aud_single, lens_single = runtime._encode_and_project_audio(
            mods["torch"].zeros((1, 4, 10)),
            mods["torch"].tensor([8], dtype="long"),
        )
        aud_batched, lens_batched = runtime._encode_and_project_audio(
            mods["torch"].zeros((2, 4, 10)),
            mods["torch"].tensor([8, 20], dtype="long"),
        )
        assert lens_single == [2]
        assert lens_batched == [2, 5]
        # Sample 0's first 2 projected tokens must match closely (zero-masked tail frames).
        single_vals = _flatten(aud_single[0, :2, :].data)
        batched_vals = _flatten(aud_batched[0, :2, :].data)
        for a, b in zip(single_vals, batched_vals, strict=True):
            assert abs(a - b) < 1e-6

    def test_save_and_from_pretrained_roundtrip_and_encoder_freeze_behavior(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime, mods, _, _ = self._build_tiny_runtime(monkeypatch, enc_len=20)

        # Case 1: Frozen encoder -> encoder/ subdir is NOT saved (config-referenced).
        for p in runtime.encoder.parameters():
            p.requires_grad = False
        ckpt_frozen = tmp_path / "ckpt_frozen"
        runtime.save_pretrained(ckpt_frozen)
        assert (ckpt_frozen / "quraq_salm_config.json").is_file()
        assert (ckpt_frozen / "projector.safetensors").is_file()
        assert (ckpt_frozen / "tokenizer" / "tokenizer_config.json").is_file()
        assert (ckpt_frozen / "feature_extractor" / "preprocessor_config.json").is_file()
        assert (ckpt_frozen / "llm" / "config.json").is_file()
        assert not (ckpt_frozen / "encoder").exists()
        # No leftover atomic staging or backup dirs.
        assert not list(tmp_path.glob(".*.tmp-*"))
        assert not list(tmp_path.glob(".*.bak-*"))

        # Case 2: Unfrozen encoder -> encoder/ subdir IS saved, and atomic overwrite works.
        for p in runtime.encoder.parameters():
            p.requires_grad = True
        ckpt_unfrozen = tmp_path / "ckpt_roundtrip"
        runtime.save_pretrained(ckpt_unfrozen)
        assert (ckpt_unfrozen / "encoder" / "encoder.safetensors").is_file()
        # Atomic overwrite of existing directory succeeds cleanly.
        runtime.save_pretrained(ckpt_unfrozen)
        assert not list(tmp_path.glob(".*.bak-*"))

        # Roundtrip via from_pretrained: mock transformers loaders to return tiny stubs.
        fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyTokenizer()
            ),
            WhisperFeatureExtractor=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyFeatureExtractor()
            ),
            WhisperModel=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                    get_encoder=lambda: _TinyEncoder(enc_dim=6, enc_len=20)
                )
            ),
            AutoConfig=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                    model_type="tiny_causal", architectures=["TinyCausalLM"]
                )
            ),
            AutoModelForCausalLM=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyCausalLM(vocab_size=32, hidden_size=12)
            ),
        )
        mods["transformers"] = fake_transformers

        loaded = QuraqSALMRuntime.from_pretrained(ckpt_unfrozen, device="cpu")
        assert loaded.config == runtime.config

        # Verify projector weights were restored identically!
        orig_state = runtime.projector.state_dict()
        loaded_state = loaded.projector.state_dict()
        assert set(orig_state.keys()) == set(loaded_state.keys())
        for key in orig_state:
            orig_flat = _flatten(orig_state[key].data)
            load_flat = _flatten(loaded_state[key].data)
            for a, b in zip(orig_flat, load_flat, strict=True):
                assert abs(a - b) < 1e-6

    def test_generate_batch_left_padding_context_and_decoding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime, _, _, _ = self._build_tiny_runtime(monkeypatch, enc_len=200)

        # Empty input returns empty list.
        assert runtime.generate_batch([]) == []

        # Clip 0: 0.16s -> 8 frames -> proj 2 tokens.
        # Clip 1: 0.32s -> 16 frames -> proj 4 tokens.
        wav_short = [0.0] * int(16_000 * 0.16)
        wav_long = [0.0] * int(16_000 * 0.32)

        texts = runtime.generate_batch(
            [wav_short, wav_long],
            sample_rate=16_000,
            max_new_tokens=16,
            context="Алматы, ҚҚС",
        )
        assert texts == ["Сәлем әлем", "Hello қазақ тілі"]

        # Context was injected into prompt before <|im_end|>.
        assert any("Context: Алматы, ҚҚС<|im_end|>" in p for p in runtime.tokenizer.encoded_prompts)

        # Left-padding check: shorter sample MUST have 2 leading 0s in attention_mask.
        assert len(runtime.llm.generate_calls) == 1
        gen_call = runtime.llm.generate_calls[0]
        assert gen_call["do_sample"] is False
        assert gen_call["use_cache"] is True
        assert gen_call["max_new_tokens"] == 16
        mask = gen_call["attention_mask"].tolist()
        assert len(mask[0]) == len(mask[1])
        assert mask[0][:2] == [0, 0]
        assert all(v == 1 for v in mask[0][2:])
        assert all(v == 1 for v in mask[1])

    def test_qwen35_vision_stripping_and_whisper_encoder_extraction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. State dict remapping strips vision keys and remaps model.language_model.* -> model.*.
        raw_sd = {
            "model.visual.blocks.0.weight": "drop_me",
            "visual.merger.weight": "drop_me_2",
            "model.vision_tower.weight": "drop_me_3",
            "model.language_model.embed_tokens.weight": "keep_emb",
            "model.language_model.layers.0.self_attn.q_proj.weight": "keep_q",
            "lm_head.weight": "keep_head",
        }
        remapped = _remap_language_model_state_dict(raw_sd)
        assert remapped == {
            "model.embed_tokens.weight": "keep_emb",
            "model.layers.0.self_attn.q_proj.weight": "keep_q",
            "lm_head.weight": "keep_head",
        }

        # 2. _load_text_only_llm uses Qwen3_5ForCausalLM + text_config for qwen3_5 checkpoint.
        qwen_calls: list[tuple[str, dict[str, Any]]] = []
        auto_calls: list[tuple[str, dict[str, Any]]] = []

        class _FakeQwen35TextConfig:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        class _FakeQwen35ForCausalLM:
            @staticmethod
            def from_pretrained(repo: str, **kw: Any) -> Any:
                qwen_calls.append((repo, kw))
                return (
                    "qwen35_text_model",
                    {"missing_keys": [], "unexpected_keys": ["model.visual.w"]},
                )

        class _FakeAutoModelForCausalLM:
            @staticmethod
            def from_pretrained(repo: str, **kw: Any) -> Any:
                auto_calls.append((repo, kw))
                return "generic_causal_lm"

        class _FakeWhisperModel:
            @staticmethod
            def from_pretrained(repo: str, **kw: Any) -> Any:
                del repo, kw
                return types.SimpleNamespace(
                    decoder="discarded_decoder",
                    get_encoder=lambda: "whisper_encoder_only",
                )

        def _fake_auto_config(repo: str, **kw: Any) -> Any:
            del kw
            if "Qwen3.5" in repo:
                return types.SimpleNamespace(
                    model_type="qwen3_5",
                    architectures=["Qwen3_5ForConditionalGeneration"],
                    text_config={
                        "model_type": "qwen3_5_text",
                        "vocab_size": 264192,
                        "hidden_size": 2560,
                    },
                )
            return types.SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])

        fake_transformers = types.SimpleNamespace(
            AutoConfig=types.SimpleNamespace(from_pretrained=_fake_auto_config),
            Qwen3_5TextConfig=_FakeQwen35TextConfig,
            Qwen3_5ForCausalLM=_FakeQwen35ForCausalLM,
            AutoModelForCausalLM=_FakeAutoModelForCausalLM,
            WhisperModel=_FakeWhisperModel,
        )
        monkeypatch.setattr(model_mod, "_lazy_import", lambda _name: fake_transformers)

        loaded_qwen = _load_text_only_llm("issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer")
        assert loaded_qwen == "qwen35_text_model"
        assert len(qwen_calls) == 1
        assert isinstance(qwen_calls[0][1]["config"], _FakeQwen35TextConfig)
        assert auto_calls == []

        loaded_generic = _load_text_only_llm("some/standard-causal-lm")
        assert loaded_generic == "generic_causal_lm"
        assert len(auto_calls) == 1

        # 3. _load_audio_encoder extracts only Whisper encoder (discards decoder).
        enc = _load_audio_encoder("openai/whisper-large-v3-turbo")
        assert enc == "whisper_encoder_only"

    def test_qwen35_unremapped_safetensors_fallback_loads_only_text_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Simulate a local Qwen3.5 checkpoint where Qwen3_5ForCausalLM reports unremapped keys.
        ckpt_dir = tmp_path / "qwen35_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "model.safetensors").write_bytes(b"placeholder")

        loaded_state_dicts: list[dict[str, Any]] = []

        class _FakeModel:
            def load_state_dict(self, sd: dict[str, Any], strict: bool = True) -> None:
                assert strict is False
                loaded_state_dicts.append(sd)

        class _FakeSafeOpen:
            def __init__(self, path: str, **_kw: Any) -> None:
                assert path.endswith("model.safetensors")
                self._tensors = {
                    "model.visual.blocks.0.weight": "vision_weight",
                    "model.language_model.embed_tokens.weight": "emb_weight",
                    "lm_head.weight": "head_weight",
                }

            def __enter__(self) -> _FakeSafeOpen:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def keys(self) -> list[str]:
                return list(self._tensors.keys())

            def get_tensor(self, key: str) -> Any:
                return self._tensors[key]

        fake_transformers = types.SimpleNamespace(
            AutoConfig=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                    model_type="qwen3_5",
                    architectures=["Qwen3_5ForConditionalGeneration"],
                    text_config={"model_type": "qwen3_5_text"},
                )
            ),
            Qwen3_5TextConfig=lambda **kw: types.SimpleNamespace(**kw),
            Qwen3_5ForCausalLM=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: (
                    _FakeModel(),
                    {
                        "missing_keys": ["model.embed_tokens.weight"],
                        "unexpected_keys": [
                            "model.language_model.embed_tokens.weight",
                            "model.visual.blocks.0.weight",
                        ],
                    },
                )
            ),
        )
        fake_st = types.SimpleNamespace(safe_open=_FakeSafeOpen)
        fake_mods = {"transformers": fake_transformers, "safetensors": fake_st}
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(fake_mods))

        _load_text_only_llm(str(ckpt_dir))
        assert loaded_state_dicts == [
            {
                "model.embed_tokens.weight": "emb_weight",
                "lm_head.weight": "head_weight",
            }
        ]


# ---------------------------------------------------------------------------
# 6. SALMTrainConfig, Clean-Room License Gates, Dataset/Collator & Stage Logic
# ---------------------------------------------------------------------------


class TestSALMTrainerConfigAndGates:
    def _make_cfg(self, tmp_path: Path, **overrides: Any) -> SALMTrainConfig:
        defaults: dict[str, Any] = {
            "train_manifest": tmp_path / "train.jsonl",
            "output_dir": tmp_path / "out",
        }
        defaults.update(overrides)
        return SALMTrainConfig(**defaults)

    def test_valid_defaults_and_to_salm_config(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        assert cfg.stage == "joint_finetune"
        assert cfg.max_audio_s == 28.0
        assert cfg.max_text_tokens == 256
        assert cfg.policy_mode is PolicyMode.COMMERCIAL_CLEAN
        assert cfg.require_non_sanctioned is True

        salm_cfg = cfg.to_salm_config()
        assert salm_cfg.encoder_repo == cfg.encoder_repo
        assert salm_cfg.llm_repo == cfg.llm_repo
        assert salm_cfg.chunked_ce_chunk_size == cfg.chunked_ce_chunk_size

    @pytest.mark.parametrize(
        ("field_name", "bad_val"),
        [
            ("stage", "invalid_stage"),
            ("epochs", 0),
            ("batch_size", 0),
            ("grad_accum_steps", 0),
            ("learning_rate", 0.0),
            ("encoder_lr", -1e-5),
            ("projector_lr", float("nan")),
            ("warmup_ratio", 1.5),
            ("max_audio_s", 31.0),  # exceeds Whisper 30s limit
            ("min_audio_s", 29.0),  # >= max_audio_s (28.0)
            ("max_text_tokens", 0),
            ("chunked_ce_chunk_size", 0),
            ("cs_switch_lambda", 0.5),
            ("cs_intra_word_lambda", 0.9),
            ("resume_from", Path("../escape")),
            ("num_workers", -1),
        ],
    )
    def test_config_validation_rejects_invalid_fields(
        self, tmp_path: Path, field_name: str, bad_val: Any
    ) -> None:
        with pytest.raises(ValueError):
            self._make_cfg(tmp_path, **{field_name: bad_val})

    def test_clean_room_gate_passes_default_non_sanctioned_stack(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path, data_mix_config=CLEAN_MIX_YAML)
        validate_salm_training_gates(cfg)

    def test_clean_room_gate_rejects_sanctioned_encoder_and_nc_models(self, tmp_path: Path) -> None:
        cfg_sanctioned = self._make_cfg(
            tmp_path,
            encoder_repo="ai-sage/GigaAM-Multilingual-v2",
            require_non_sanctioned=True,
        )
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            validate_salm_training_gates(cfg_sanctioned)

        cfg_nc = self._make_cfg(
            tmp_path,
            llm_repo="ai4kazakh/qwen3-asr",
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        with pytest.raises(TrainingGateError):
            validate_salm_training_gates(cfg_nc)

    @pytest.mark.parametrize(
        ("blocked_dataset", "expected_code"),
        [
            ("InflexionLab/Aralas", "ARALAS_COMMERCIAL_BLOCKED"),
            ("baisalovar/Tynda-Synth-kk-ru", "RED_DATASET_BLOCKED"),
            ("FLEURS", "EVAL_ONLY_DATASET_IN_TRAIN"),
        ],
    )
    def test_run_salm_training_rejects_blocked_datasets_before_gpu_init(
        self,
        tmp_path: Path,
        blocked_dataset: str,
        expected_code: str,
    ) -> None:
        wav = tmp_path / "clip.wav"
        wav.write_bytes(b"RIFF")
        manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [_make_entry(audio_path="clip.wav", dataset=blocked_dataset)],
            manifest,
        )
        cfg = self._make_cfg(tmp_path, train_manifest=manifest)
        with pytest.raises(TrainingGateError, match=expected_code):
            run_salm_training(cfg)

    def test_stage_freezing_and_optimizer_param_groups(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        proj = build_audio_projector(6, 10, 12, 4)
        enc = _TinyEncoder(6, 20)
        llm = _TinyCausalLM(32, 12)
        runtime = QuraqSALMRuntime(
            encoder=enc,
            projector=proj,
            llm=llm,
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12),
        )

        # Stage 1: projector_warmup freezes encoder & llm, trains ONLY projector!
        cfg_warm = self._make_cfg(tmp_path, stage="projector_warmup", projector_lr=5e-4)
        counts_warm = configure_salm_trainable_params(runtime, cfg_warm)
        assert counts_warm["encoder"] == 0
        assert counts_warm["llm"] == 0
        assert counts_warm["projector"] > 0
        groups_warm = build_salm_optimizer_param_groups(runtime, cfg_warm)
        assert all(g["name"].startswith("projector_") for g in groups_warm)
        assert all(g["lr"] == pytest.approx(5e-4) for g in groups_warm)

        # Stage 2: joint_finetune trains projector + llm + encoder with distinct LRs.
        cfg_joint = self._make_cfg(
            tmp_path,
            stage="joint_finetune",
            use_lora=False,
            freeze_encoder=False,
            encoder_lr=2e-5,
            learning_rate=1e-4,
            projector_lr=5e-4,
        )
        counts_joint = configure_salm_trainable_params(runtime, cfg_joint)
        assert counts_joint["encoder"] > 0
        assert counts_joint["projector"] > 0
        assert counts_joint["llm"] > 0
        groups_joint = build_salm_optimizer_param_groups(runtime, cfg_joint)
        lr_by_tower = {g["name"].split("_")[0]: g["lr"] for g in groups_joint}
        assert lr_by_tower["encoder"] == pytest.approx(2e-5)
        assert lr_by_tower["llm"] == pytest.approx(1e-4)
        assert lr_by_tower["projector"] == pytest.approx(5e-4)

        # Stage 2 with freeze_encoder=True keeps encoder frozen.
        cfg_frozen_enc = self._make_cfg(
            tmp_path, stage="joint_finetune", use_lora=False, freeze_encoder=True
        )
        counts_fe = configure_salm_trainable_params(runtime, cfg_frozen_enc)
        assert counts_fe["encoder"] == 0
        assert counts_fe["projector"] > 0
        assert counts_fe["llm"] > 0

    def test_salm_dataset_augment_fn_hook_and_collator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()

        class _Arr:
            def __init__(self, vals: list[float]) -> None:
                self._vals = vals
                self.shape = (len(vals),)

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                return _Arr(self._vals[idx]) if isinstance(idx, slice) else self._vals[idx]

            def astype(self, _dt: Any, copy: bool = False) -> _Arr:
                del copy
                return _Arr(list(self._vals))

        class _Arr2D:
            def __init__(self, rows: list[list[float]]) -> None:
                self._rows = rows
                self.shape = (len(rows), len(rows[0]))

            def __getitem__(self, idx: Any) -> _Arr:
                if isinstance(idx, tuple) and idx[1] == 0:
                    return _Arr([r[0] for r in self._rows])
                raise NotImplementedError

        class _FakeSFHandle:
            samplerate = 16_000

            def __enter__(self) -> _FakeSFHandle:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def __len__(self) -> int:
                return 16_000

            def seek(self, _frame: int) -> None:
                return None

            def read(self, frames: int, dtype: str = "float32", always_2d: bool = True) -> _Arr2D:
                del dtype, always_2d
                return _Arr2D([[0.25] for _ in range(min(frames, 16_000))])

        fake_np = types.SimpleNamespace(
            float32=float,
            zeros=lambda n, dtype=float: _Arr([0.0] * n),
            nan_to_num=lambda a, **kw: a,
            pad=lambda a, pw, mode="constant": _Arr([0.0] * pw[0] + a._vals + [0.0] * pw[1]),
        )
        fake_sf = types.SimpleNamespace(SoundFile=lambda *_a, **_kw: _FakeSFHandle())
        mods["numpy"] = fake_np
        mods["soundfile"] = fake_sf
        monkeypatch.setattr(trainer_mod, "_lazy_import", _make_lazy_loader(mods))

        wav_path = tmp_path / "clip.wav"
        wav_path.write_bytes(b"RIFF")
        entry = _make_entry(
            audio_path="clip.wav",
            duration_s=1.0,
            text="Сәлем hello world",
            words=(
                WordSpan(text="Сәлем", start=0.0, end=0.3, lang="kk"),
                WordSpan(text="hello", start=0.3, end=0.6, lang="en"),
                WordSpan(text="world", start=0.6, end=1.0, lang="en"),
            ),
        )

        augment_calls: list[tuple[int, int]] = []

        def _aug(wav: Any, sr: int) -> Any:
            augment_calls.append((len(wav), sr))
            return _Arr([x * 2.0 for x in wav._vals])

        ds = SALMDataset([entry], audio_root=tmp_path, augment_fn=_aug)
        item = ds[0]
        assert augment_calls == [(16_000, 16_000)]
        assert item["waveform"]._vals[0] == pytest.approx(0.5)

        cfg = self._make_cfg(tmp_path, max_text_tokens=8, cs_switch_lambda=2.0)
        collator = SALMCollator(
            feature_extractor=_TinyFeatureExtractor(),
            tokenizer=_TinyTokenizer(),
            cfg=cfg,
        )
        batch = collator([item])
        assert batch["audio_lengths"].tolist() == [50]
        assert len(batch["prompt_ids"].tolist()) > 0
        # Target has 3 words + 1 EOS = 4 tokens, with switch weight 2.0 on word 1 ("hello").
        assert batch["target_ids"].shape == (1, 4)
        assert batch["target_weights"].tolist()[0] == pytest.approx([1.0, 2.0, 1.0, 1.0])

    def test_run_salm_training_loop_metrics_nonfinite_skip_and_checkpoints(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        wav_path = tmp_path / "clip.wav"
        wav_path.write_bytes(b"RIFF")
        train_manifest = tmp_path / "train.jsonl"
        val_manifest = tmp_path / "val.jsonl"
        entries = [
            _make_entry(f"u{i}", audio_path="clip.wav", duration_s=1.0, text="Сәлем әлем")
            for i in range(4)
        ]
        write_manifest_jsonl(entries, train_manifest)
        write_manifest_jsonl(entries[:2], val_manifest)

        runtime = QuraqSALMRuntime(
            encoder=_TinyEncoder(6, 20),
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(
                encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12, chunked_ce_chunk_size=4
            ),
        )

        # Fake optimizer & DataLoader + clip_grad_norm_ returning NaN on call 1, finite on calls 2+.
        clip_call = {"n": 0}
        opt_steps = {"n": 0}
        loader_kwargs_seen: list[dict[str, Any]] = []

        def _fake_clip(_params: Any, _max_norm: float, *, error_if_nonfinite: bool = False) -> Any:
            assert error_if_nonfinite is True
            clip_call["n"] += 1
            if clip_call["n"] == 1:
                raise RuntimeError("The total norm of order 2.0 is non-finite")
            return _Tensor(0.5)

        class _FakeAdamW:
            def __init__(self, param_groups: list[dict[str, Any]], **_kw: Any) -> None:
                self.param_groups = param_groups

            def zero_grad(self, set_to_none: bool = True) -> None:
                del set_to_none

            def step(self) -> None:
                opt_steps["n"] += 1

        class _FakeDataLoader:
            def __init__(self, dataset: Any, batch_size: int = 1, **kw: Any) -> None:
                self._dataset = dataset
                self._batch_size = batch_size
                loader_kwargs_seen.append(kw)
                self._num_batches = max(1, math.ceil(len(dataset) / batch_size))

            def __len__(self) -> int:
                return self._num_batches

            def __iter__(self) -> Any:
                for _ in range(self._num_batches):
                    yield {
                        "input_features": mods["torch"].zeros((2, 4, 10)),
                        "audio_lengths": mods["torch"].tensor([8, 12], dtype="long"),
                        "prompt_ids": mods["torch"].tensor([10, 11], dtype="long"),
                        "target_ids": mods["torch"].tensor([[5, 6, 2], [7, 8, 2]], dtype="long"),
                        "target_weights": mods["torch"].tensor(
                            [[1.0, 2.0, 1.0], [1.0, 1.0, 1.0]], dtype="float32"
                        ),
                    }

        mods["torch"].nn.utils.clip_grad_norm_ = _fake_clip
        mods["torch"].optim = types.SimpleNamespace(AdamW=_FakeAdamW)
        mods["torch.distributed"] = types.SimpleNamespace(
            is_initialized=lambda: False,
            barrier=lambda: None,
        )
        mods["torch.utils.data"] = types.SimpleNamespace(
            DataLoader=_FakeDataLoader,
            distributed=types.SimpleNamespace(DistributedSampler=object),
        )
        mods["numpy"] = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None))

        monkeypatch.setattr(trainer_mod, "_lazy_import", _make_lazy_loader(mods))
        monkeypatch.setattr(
            QuraqSALMRuntime,
            "from_config",
            classmethod(lambda cls, *_a, **_kw: runtime),
        )
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        cfg = self._make_cfg(
            tmp_path,
            train_manifest=train_manifest,
            val_manifest=val_manifest,
            stage="projector_warmup",
            epochs=2,
            batch_size=2,
            grad_accum_steps=1,
            eval_every_steps=1,
            save_every_steps=10,
            log_every_steps=1,
            num_workers=2,
            gradient_checkpointing=False,
        )

        result = run_salm_training(cfg)
        assert isinstance(result, SALMTrainingResult)
        # 2 epochs * 2 batches = 4 steps total, 1 skipped due to non-finite grad norm -> 3 steps!
        assert result.skipped_steps == 1
        assert result.global_steps == 3
        assert opt_steps["n"] == 3
        assert result.best_checkpoint_dir == cfg.output_dir / "best"
        assert (cfg.output_dir / "best" / "projector.safetensors").is_file()
        assert (cfg.output_dir / "final" / "projector.safetensors").is_file()
        assert result.metrics_path.is_file()

        # Verify spawn multiprocessing_context was configured when num_workers > 0.
        assert loader_kwargs_seen[0]["multiprocessing_context"] == "spawn"

        # Verify train_metrics.jsonl records train_step, eval, and run_complete.
        events = [
            json.loads(line)["event"]
            for line in result.metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert "train_step" in events
        assert "eval" in events
        assert events[-1] == "run_complete"

    def test_run_salm_training_ddp_world_size_2_orchestration(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        wav_path = tmp_path / "clip.wav"
        wav_path.write_bytes(b"RIFF")
        train_manifest = tmp_path / "train.jsonl"
        entries = [
            _make_entry(f"u{i}", audio_path="clip.wav", duration_s=1.0, text="Сәлем әлем")
            for i in range(4)
        ]
        write_manifest_jsonl(entries, train_manifest)

        runtime = QuraqSALMRuntime(
            encoder=_TinyEncoder(6, 20),
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(
                encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12, chunked_ce_chunk_size=4
            ),
        )

        ddp_events: list[str] = []
        pg_state = {"initialized": False}

        class _NoSyncCtx:
            def __enter__(self) -> None:
                ddp_events.append("no_sync_enter")

            def __exit__(self, *args: Any) -> None:
                ddp_events.append("no_sync_exit")

        class _FakeDDP:
            def __init__(self, module: Any, **kw: Any) -> None:
                self.module = module
                ddp_events.append(f"ddp_init:unused={kw.get('find_unused_parameters')}")

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self.module(*args, **kwargs)

            def train(self, mode: bool = True) -> None:
                self.module.train(mode)

            def eval(self) -> None:
                self.module.eval()

            def no_sync(self) -> _NoSyncCtx:
                return _NoSyncCtx()

        class _FakeDistSampler:
            def __init__(self, dataset: Any, **kw: Any) -> None:
                self.dataset = dataset
                ddp_events.append(
                    f"sampler:replicas={kw['num_replicas']},rank={kw['rank']},drop={kw['drop_last']}"
                )

            def set_epoch(self, epoch: int) -> None:
                ddp_events.append(f"set_epoch:{epoch}")

        class _FakeAdamW:
            def __init__(self, param_groups: list[dict[str, Any]], **_kw: Any) -> None:
                self.param_groups = param_groups

            def zero_grad(self, set_to_none: bool = True) -> None:
                del set_to_none

            def step(self) -> None:
                ddp_events.append("opt_step")

        class _FakeDataLoader:
            def __init__(self, dataset: Any, **kw: Any) -> None:
                del dataset, kw

            def __len__(self) -> int:
                return 2

            def __iter__(self) -> Any:
                for _ in range(2):
                    yield {
                        "input_features": mods["torch"].zeros((1, 4, 10)),
                        "audio_lengths": mods["torch"].tensor([8], dtype="long"),
                        "prompt_ids": mods["torch"].tensor([10, 11], dtype="long"),
                        "target_ids": mods["torch"].tensor([[5, 6, 2]], dtype="long"),
                        "target_weights": mods["torch"].tensor([[1.0, 2.0, 1.0]], dtype="float32"),
                    }

        def _init_pg(backend: str) -> None:
            pg_state["initialized"] = True
            ddp_events.append(f"init_pg:{backend}")

        def _destroy_pg() -> None:
            pg_state["initialized"] = False
            ddp_events.append("destroy_pg")

        def _all_reduce(tensor: Any, op: Any = None) -> None:
            del tensor, op
            ddp_events.append("all_reduce")

        mods["torch"].nn.parallel = types.SimpleNamespace(DistributedDataParallel=_FakeDDP)
        mods["torch"].nn.utils.clip_grad_norm_ = lambda *_a, **_kw: _Tensor(0.25)
        mods["torch"].optim = types.SimpleNamespace(AdamW=_FakeAdamW)
        mods["torch.distributed"] = types.SimpleNamespace(
            is_initialized=lambda: pg_state["initialized"],
            init_process_group=_init_pg,
            destroy_process_group=_destroy_pg,
            all_reduce=_all_reduce,
            barrier=lambda: ddp_events.append("barrier"),
            ReduceOp=types.SimpleNamespace(SUM="SUM"),
        )
        mods["torch.utils.data"] = types.SimpleNamespace(
            DataLoader=_FakeDataLoader,
            distributed=types.SimpleNamespace(DistributedSampler=_FakeDistSampler),
        )
        mods["numpy"] = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None))

        monkeypatch.setattr(trainer_mod, "_lazy_import", _make_lazy_loader(mods))
        monkeypatch.setattr(
            QuraqSALMRuntime,
            "from_config",
            classmethod(lambda cls, *_a, **_kw: runtime),
        )
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "2")

        cfg = self._make_cfg(
            tmp_path,
            train_manifest=train_manifest,
            stage="projector_warmup",
            epochs=1,
            batch_size=1,
            grad_accum_steps=2,
            num_workers=0,
            gradient_checkpointing=False,
        )
        res = run_salm_training(cfg)
        assert res.world_size == 2
        assert res.global_steps == 1
        assert "init_pg:gloo" in ddp_events
        assert "ddp_init:unused=False" in ddp_events
        assert "sampler:replicas=2,rank=0,drop=True" in ddp_events
        assert "no_sync_enter" in ddp_events
        assert "no_sync_exit" in ddp_events
        assert "all_reduce" in ddp_events
        assert "barrier" in ddp_events
        assert ddp_events[-1] == "destroy_pg"


# ---------------------------------------------------------------------------
# 7. Dedicated regression tests
# ---------------------------------------------------------------------------


class TestSalmRegressions:
    def _make_cfg(self, tmp_path: Path, **overrides: Any) -> SALMTrainConfig:
        defaults: dict[str, Any] = {
            "train_manifest": tmp_path / "train.jsonl",
            "output_dir": tmp_path / "out",
        }
        defaults.update(overrides)
        return SALMTrainConfig(**defaults)

    def test_critical_1_whisper_encoder_save_reload_roundtrip_and_missing_keys_fail_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        class _FakeWhisperEncoder(_Module):
            def __init__(self, fill_val: float = 0.75) -> None:
                super().__init__()
                self.conv1_weight = _Tensor([[fill_val, fill_val * 2.0]], requires_grad=True)
                self.layer0_weight = _Tensor([[fill_val * 3.0]], requires_grad=True)

            def save_pretrained(self, out_dir: str, safe_serialization: bool = True) -> None:
                del safe_serialization
                p = Path(out_dir)
                p.mkdir(parents=True, exist_ok=True)
                (p / "config.json").write_text(
                    json.dumps({"model_type": "whisper", "architectures": ["WhisperEncoder"]}),
                    encoding="utf-8",
                )
                # Write unprefixed WhisperEncoder keys (matching HF WhisperEncoder).
                mods["safetensors.torch"].save_file(
                    {
                        "conv1.weight": self.conv1_weight,
                        "layers.0.weight": self.layer0_weight,
                    },
                    str(p / "model.safetensors"),
                )

        enc_orig = _FakeWhisperEncoder(fill_val=0.42)
        runtime = QuraqSALMRuntime(
            encoder=enc_orig,
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12),
        )
        ckpt_dir = tmp_path / "salm_whisper_enc"
        runtime.save_pretrained(ckpt_dir)
        assert (ckpt_dir / "encoder" / "config.json").is_file()

        whisper_model_called = False
        whisper_enc_calls: list[str] = []

        class _FakeWhisperEncoderLoader:
            @staticmethod
            def from_pretrained(src: str, **kw: Any) -> Any:
                whisper_enc_calls.append(src)
                assert kw.get("output_loading_info") is True
                loaded_sd = mods["safetensors.torch"].load_file(
                    str(Path(src) / "model.safetensors")
                )
                rebuilt = _FakeWhisperEncoder(fill_val=0.0)
                rebuilt.conv1_weight.data = loaded_sd["conv1.weight"].data
                rebuilt.layer0_weight.data = loaded_sd["layers.0.weight"].data
                return rebuilt, {"missing_keys": [], "unexpected_keys": []}

        class _ForbiddenWhisperModelLoader:
            @staticmethod
            def from_pretrained(src: str, **kw: Any) -> Any:
                nonlocal whisper_model_called
                del src, kw
                whisper_model_called = True
                raise AssertionError(
                    "WhisperModel.from_pretrained must NOT be used for WhisperEncoder dir!"
                )

        mods["transformers.models.whisper.modeling_whisper"] = types.SimpleNamespace(
            WhisperEncoder=_FakeWhisperEncoderLoader
        )
        mods["transformers"] = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyTokenizer()
            ),
            WhisperFeatureExtractor=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyFeatureExtractor()
            ),
            WhisperModel=_ForbiddenWhisperModelLoader,
            AutoConfig=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                    model_type="tiny_causal", architectures=["TinyCausalLM"]
                )
            ),
            AutoModelForCausalLM=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyCausalLM(vocab_size=32, hidden_size=12)
            ),
        )

        loaded = QuraqSALMRuntime.from_pretrained(ckpt_dir, device="cpu")
        assert whisper_model_called is False
        assert whisper_enc_calls == [str(ckpt_dir / "encoder")]
        assert loaded.encoder.conv1_weight.tolist()[0] == pytest.approx([0.42, 0.84])
        assert loaded.encoder.layer0_weight.tolist()[0] == pytest.approx([1.26])

        # Fail closed if WhisperEncoder reports missing_keys.
        mods["transformers.models.whisper.modeling_whisper"] = types.SimpleNamespace(
            WhisperEncoder=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: (
                    _FakeWhisperEncoder(0.0),
                    {"missing_keys": ["layers.0.weight"], "unexpected_keys": []},
                )
            )
        )
        with pytest.raises(RuntimeError, match="missing keys"):
            _load_audio_encoder(str(ckpt_dir / "encoder"), local_files_only=True)

        # Fail closed if full WhisperModel reports missing encoder.* keys.
        mods["transformers"].WhisperModel = types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: (
                types.SimpleNamespace(get_encoder=lambda: "bad"),
                {"missing_keys": ["encoder.conv1.weight"], "unexpected_keys": []},
            )
        )
        with pytest.raises(RuntimeError, match="missing encoder keys"):
            _load_audio_encoder("openai/whisper-large-v3-turbo")

    def test_critical_2_qwen35_remap_variants_tied_lm_head_mtp_and_strict_verification(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. All 6 prefix remap variants + mtp.* / visual.* dropped.
        raw_sd = {
            "model.visual.blocks.0.weight": "drop",
            "mtp.layers.0.weight": "drop",
            "model.mtp.norm.weight": "drop",
            "model.language_model.lm_head.weight": "h1",
            "model.language_model.model.layers.0.weight": "l0",
            "model.language_model.embed_tokens.weight": "emb",
            "language_model.lm_head.bias": "hb",
            "language_model.model.layers.1.weight": "l1",
            "language_model.norm.weight": "norm",
        }
        assert _remap_language_model_state_dict(raw_sd) == {
            "lm_head.weight": "h1",
            "model.layers.0.weight": "l0",
            "model.embed_tokens.weight": "emb",
            "lm_head.bias": "hb",
            "model.layers.1.weight": "l1",
            "model.norm.weight": "norm",
        }

        # 2. Tied lm_head.weight absent in safetensors -> tie_weights() called, succeeds!
        ckpt_dir = tmp_path / "qwen35_tied"
        ckpt_dir.mkdir()
        (ckpt_dir / "model.safetensors").write_bytes(b"stub")

        class _FakeTiedModel:
            def __init__(
                self,
                *,
                inc_missing: list[str],
                inc_unexpected: list[str],
            ) -> None:
                self.tied_called = False
                self._inc_missing = inc_missing
                self._inc_unexpected = inc_unexpected

            def load_state_dict(self, sd: dict[str, Any], strict: bool = True) -> Any:
                assert strict is False
                assert "model.embed_tokens.weight" in sd
                assert "mtp.layers.0.weight" not in sd
                return types.SimpleNamespace(
                    missing_keys=list(self._inc_missing),
                    unexpected_keys=list(self._inc_unexpected),
                )

            def tie_weights(self) -> None:
                self.tied_called = True

        class _FakeSafeOpen:
            def __init__(self, _path: str, **_kw: Any) -> None:
                self._tensors = {
                    "model.visual.blocks.0.weight": "v",
                    "mtp.layers.0.weight": "mtp",
                    "language_model.embed_tokens.weight": "emb",
                }

            def __enter__(self) -> _FakeSafeOpen:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def keys(self) -> list[str]:
                return list(self._tensors.keys())

            def get_tensor(self, key: str) -> Any:
                return self._tensors[key]

        captured_text_cfgs: list[Any] = []

        class _FakeTextConfig:
            def __init__(self, **kw: Any) -> None:
                for k, v in kw.items():
                    setattr(self, k, v)
                captured_text_cfgs.append(self)

        tied_model = _FakeTiedModel(inc_missing=["lm_head.weight"], inc_unexpected=[])
        fake_mods = {
            "transformers": types.SimpleNamespace(
                AutoConfig=types.SimpleNamespace(
                    from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                        model_type="qwen3_5",
                        architectures=["Qwen3_5ForConditionalGeneration"],
                        tie_word_embeddings=True,
                        text_config={"model_type": "qwen3_5_text"},
                    )
                ),
                Qwen3_5TextConfig=_FakeTextConfig,
                Qwen3_5ForCausalLM=types.SimpleNamespace(
                    from_pretrained=lambda *_a, **_kw: (
                        tied_model,
                        {
                            "missing_keys": ["model.embed_tokens.weight", "lm_head.weight"],
                            "unexpected_keys": [
                                "language_model.embed_tokens.weight",
                                "mtp.layers.0.weight",
                                "model.visual.blocks.0.weight",
                            ],
                        },
                    )
                ),
            ),
            "safetensors": types.SimpleNamespace(safe_open=_FakeSafeOpen),
        }
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(fake_mods))

        res = _load_text_only_llm(str(ckpt_dir))
        assert res is tied_model
        assert tied_model.tied_called is True
        assert captured_text_cfgs[0].tie_word_embeddings is True

        # 3. Missing non-tied key in remap path -> RuntimeError!
        broken_remap_model = _FakeTiedModel(
            inc_missing=["model.layers.0.weight"], inc_unexpected=[]
        )
        fake_mods["transformers"].Qwen3_5ForCausalLM = types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: (
                broken_remap_model,
                {
                    "missing_keys": ["model.layers.0.weight"],
                    "unexpected_keys": ["model.language_model.layers.0.weight"],
                },
            )
        )
        with pytest.raises(RuntimeError, match="strict weight verification"):
            _load_text_only_llm(str(ckpt_dir))

        # 4. Missing or non-ignored unexpected key in direct path -> RuntimeError!
        fake_mods["transformers"].Qwen3_5ForCausalLM = types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: (
                _FakeTiedModel(inc_missing=[], inc_unexpected=[]),
                {"missing_keys": ["model.layers.3.weight"], "unexpected_keys": ["mtp.head.w"]},
            )
        )
        with pytest.raises(RuntimeError, match="strict weight verification"):
            _load_text_only_llm(str(ckpt_dir))

        fake_mods["transformers"].Qwen3_5ForCausalLM = types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: (
                _FakeTiedModel(inc_missing=[], inc_unexpected=[]),
                {"missing_keys": [], "unexpected_keys": ["unexpected.stray.weight"]},
            )
        )
        with pytest.raises(RuntimeError, match="strict weight verification"):
            _load_text_only_llm(str(ckpt_dir))

    def test_critical_3_lora_resume_is_trainable_and_rejects_use_lora_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        # 1. Verify from_pretrained forwards is_trainable to PeftModel.from_pretrained.
        ckpt_dir = tmp_path / "lora_ckpt"
        (ckpt_dir / "llm").mkdir(parents=True)
        (ckpt_dir / "quraq_salm_config.json").write_text(
            json.dumps(
                {
                    **QuraqSALMConfig(
                        encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12
                    ).to_dict(),
                    "checkpoint_meta": {
                        "format_version": 1,
                        "encoder_saved": False,
                        "llm_is_lora": True,
                        "llm_saved": True,
                    },
                }
            ),
            encoding="utf-8",
        )
        (ckpt_dir / "llm" / "adapter_config.json").write_text("{}", encoding="utf-8")
        proj = build_audio_projector(6, 10, 12, 4)
        mods["safetensors.torch"].save_file(
            proj.state_dict(), str(ckpt_dir / "projector.safetensors")
        )

        peft_calls: list[dict[str, Any]] = []

        class _FakePeftLLM(_Module):
            peft_config = {"default": {}}

            def __init__(self, *, has_lora_params: bool = True) -> None:
                super().__init__()
                self.base_weight = _Tensor([[1.0]], requires_grad=True)
                if has_lora_params:
                    self.lora_A_weight = _Tensor([[0.1]], requires_grad=False)
                    self.lora_B_weight = _Tensor([[0.2]], requires_grad=False)

        mods["peft"] = types.SimpleNamespace(
            PeftModel=types.SimpleNamespace(
                from_pretrained=lambda base, path, **kw: (
                    peft_calls.append({"path": path, **kw}) or _FakePeftLLM()
                )
            )
        )
        mods["transformers"] = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyTokenizer()
            ),
            WhisperFeatureExtractor=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyFeatureExtractor()
            ),
            WhisperModel=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                    get_encoder=lambda: _TinyEncoder(6, 20)
                )
            ),
            AutoConfig=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: types.SimpleNamespace(
                    model_type="tiny_causal", architectures=["TinyCausalLM"]
                )
            ),
            AutoModelForCausalLM=types.SimpleNamespace(
                from_pretrained=lambda *_a, **_kw: _TinyCausalLM(32, 12)
            ),
        )

        loaded_rt = QuraqSALMRuntime.from_pretrained(ckpt_dir, device="cpu", is_trainable=True)
        assert peft_calls == [{"path": str(ckpt_dir / "llm"), "is_trainable": True}]

        # 2. configure_salm_trainable_params enables lora_* and freezes base LLM weights.
        cfg_lora = self._make_cfg(tmp_path, stage="joint_finetune", use_lora=True)
        counts = configure_salm_trainable_params(loaded_rt, cfg_lora)
        assert counts["llm"] == 2
        assert loaded_rt.llm.base_weight.requires_grad is False
        assert loaded_rt.llm.lora_A_weight.requires_grad is True
        assert loaded_rt.llm.lora_B_weight.requires_grad is True

        # 3. use_lora=True with 0 lora_* params raises ValueError (fail-closed).
        loaded_rt.llm = _FakePeftLLM(has_lora_params=False)
        with pytest.raises(ValueError, match="0 trainable LoRA parameters"):
            configure_salm_trainable_params(loaded_rt, cfg_lora)

        # 4. PEFT checkpoint with use_lora=False in joint_finetune raises ValueError.
        loaded_rt.llm = _FakePeftLLM(has_lora_params=True)
        cfg_full = self._make_cfg(tmp_path, stage="joint_finetune", use_lora=False)
        with pytest.raises(ValueError, match="use_lora=False on a PEFT/LoRA LLM"):
            configure_salm_trainable_params(loaded_rt, cfg_full)

    def test_high_1_chunked_ce_zero_copy_bf16_matmul_and_fp32_ce_under_autocast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, fake_f = _make_fake_torch_bundle()
        autocast_calls: list[tuple[str, bool]] = []

        class _FakeAutocast:
            def __init__(self, device_type: str, enabled: bool = True) -> None:
                self._rec = (device_type, enabled)

            def __enter__(self) -> None:
                autocast_calls.append(self._rec)

            def __exit__(self, *args: Any) -> None:
                return None

        mods["torch"].amp = types.SimpleNamespace(autocast=_FakeAutocast)
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        h = _Tensor(
            _zeros_nested((2, 4, 4), 0.3), dtype="bfloat16", device="cuda:0", requires_grad=True
        )
        w = _Tensor(
            _zeros_nested((8, 4), 0.2), dtype="bfloat16", device="cuda:0", requires_grad=True
        )
        b = _Tensor([0.1] * 8, dtype="bfloat16", device="cuda:0", requires_grad=True)
        labels = _Tensor([[-100, 1, 2, 3], [-100, 4, 5, 6]], dtype="long", device="cuda:0")

        loss = compute_chunked_cs_cross_entropy(h, w, b, labels, chunk_size=3)
        assert math.isfinite(loss.item())
        # Matmul kept lm_head_weight in native bfloat16 (0 GB FP32 weight copy)!
        assert fake_f.linear_weight_dtypes == ["bfloat16", "bfloat16"]
        # AMP autocast disabled on "cuda" right before strict float32 cross_entropy!
        assert autocast_calls == [("cuda", False), ("cuda", False)]
        assert fake_f.ce_logits_dtypes == ["float32", "float32"]

    def test_medium_1_lora_config_passes_causal_lm_task_type(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        wav = tmp_path / "clip.wav"
        wav.write_bytes(b"RIFF")
        manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [_make_entry("u1", audio_path="clip.wav", duration_s=1.0)],
            manifest,
        )

        lora_cfg_kwargs: list[dict[str, Any]] = []

        class _PeftWrapped(_Module):
            peft_config = {"default": {}}

            def __init__(self) -> None:
                super().__init__()
                self.lora_A = _Tensor([[0.1]], requires_grad=True)

        class _StopAfterPeft(RuntimeError):
            pass

        def _fake_lora_config(**kw: Any) -> Any:
            lora_cfg_kwargs.append(kw)
            return kw

        def _fake_get_peft_model(_llm: Any, _cfg: Any) -> Any:
            raise _StopAfterPeft("verified LoraConfig")

        mods["peft"] = types.SimpleNamespace(
            TaskType=types.SimpleNamespace(CAUSAL_LM="TASK_CAUSAL_LM"),
            LoraConfig=_fake_lora_config,
            get_peft_model=_fake_get_peft_model,
        )
        mods["torch.distributed"] = types.SimpleNamespace(is_initialized=lambda: False)
        mods["torch.utils.data"] = types.SimpleNamespace()
        mods["numpy"] = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None))
        monkeypatch.setattr(trainer_mod, "_lazy_import", _make_lazy_loader(mods))

        dummy_rt = QuraqSALMRuntime(
            encoder=_TinyEncoder(6, 20),
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12),
        )
        monkeypatch.setattr(
            QuraqSALMRuntime, "from_config", classmethod(lambda cls, *_a, **_kw: dummy_rt)
        )
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        cfg = self._make_cfg(
            tmp_path,
            train_manifest=manifest,
            stage="joint_finetune",
            use_lora=True,
            gradient_checkpointing=False,
        )
        with pytest.raises(_StopAfterPeft):
            run_salm_training(cfg)

        assert len(lora_cfg_kwargs) == 1
        assert lora_cfg_kwargs[0]["task_type"] == "TASK_CAUSAL_LM"

    def test_medium_2_validate_resume_arch_compatibility(self, tmp_path: Path) -> None:
        loaded = QuraqSALMConfig(
            encoder_dim=1280,
            llm_hidden_size=2560,
            projector_hidden_dim=2048,
            downsample_factor=4,
            chunked_ce_chunk_size=512,
        )
        # Matching immutable arch merges mutable settings cleanly.
        cfg_ok = self._make_cfg(
            tmp_path,
            encoder_dim=1280,
            llm_hidden_size=2560,
            projector_hidden_dim=2048,
            downsample_factor=4,
            chunked_ce_chunk_size=1024,
            prompt_template="Custom prompt\n",
        )
        merged = _validate_resume_arch_compatibility(loaded, cfg_ok)
        assert merged.chunked_ce_chunk_size == 1024
        assert merged.prompt_template == "Custom prompt\n"

        # Mismatched immutable field raises ValueError.
        cfg_bad = self._make_cfg(tmp_path, encoder_dim=768, downsample_factor=2)
        with pytest.raises(ValueError, match="encoder_dim"):
            _validate_resume_arch_compatibility(loaded, cfg_bad)

    def test_medium_3_whisper_embed_positions_stays_permanently_frozen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        class _EncWithPos(_Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_positions_weight = _Tensor([[1.0, 2.0]], requires_grad=True)
                self.layer0_weight = _Tensor([[3.0, 4.0]], requires_grad=False)

            def named_parameters(self, prefix: str = "") -> list[tuple[str, _Tensor]]:
                del prefix
                return [
                    ("embed_positions.weight", self.embed_positions_weight),
                    ("layers.0.self_attn.q_proj.weight", self.layer0_weight),
                ]

        enc = _EncWithPos()
        rt = QuraqSALMRuntime(
            encoder=enc,
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12),
        )
        cfg = self._make_cfg(
            tmp_path,
            stage="joint_finetune",
            use_lora=False,
            freeze_encoder=False,
            encoder_lr=2e-5,
        )
        counts = configure_salm_trainable_params(rt, cfg)
        assert enc.embed_positions_weight.requires_grad is False
        assert enc.layer0_weight.requires_grad is True
        assert counts["encoder"] == 2

    def test_medium_4_save_pretrained_skips_frozen_llm_unless_explicit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        rt = QuraqSALMRuntime(
            encoder=_TinyEncoder(6, 20),
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12),
        )
        # Freeze encoder & LLM (simulating projector_warmup).
        for p in rt.encoder.parameters():
            p.requires_grad = False
        for p in rt.llm.parameters():
            p.requires_grad = False

        ckpt_skip = tmp_path / "warmup_ckpt"
        rt.save_pretrained(ckpt_skip)
        meta = json.loads((ckpt_skip / "quraq_salm_config.json").read_text(encoding="utf-8"))[
            "checkpoint_meta"
        ]
        assert meta["llm_saved"] is False
        assert not (ckpt_skip / "llm").exists()

        # Explicit save_llm=True overrides and writes llm/.
        ckpt_force = tmp_path / "warmup_force_llm"
        rt.save_pretrained(ckpt_force, save_llm=True)
        meta_force = json.loads(
            (ckpt_force / "quraq_salm_config.json").read_text(encoding="utf-8")
        )["checkpoint_meta"]
        assert meta_force["llm_saved"] is True
        assert (ckpt_force / "llm" / "config.json").is_file()

    @pytest.mark.parametrize(
        "bad_shard",
        [
            "../escape.safetensors",
            "/etc/passwd",
            "sub/../../escape.safetensors",
            "bad\x00.st",
            "C:foo.safetensors",
            "D:sub/model.safetensors",
        ],
    )
    def test_medium_5_safetensors_index_rejects_shard_path_traversal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_shard: str
    ) -> None:
        ckpt_dir = tmp_path / "malicious_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.embed_tokens.weight": bad_shard}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            model_mod,
            "_lazy_import",
            _make_lazy_loader({"safetensors": types.SimpleNamespace()}),
        )
        with pytest.raises(ValueError):
            _load_remapped_text_weights_from_safetensors(str(ckpt_dir))

    def test_hf_cache_blobs_symlinks_allowed_and_escapes_blocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Build canonical Hugging Face Hub cache directory layout:
        #   models--test/blobs/<sha256>
        #   models--test/snapshots/<rev>/model-00001.safetensors -> ../../blobs/<sha256>
        repo_cache = tmp_path / "models--test"
        blobs_dir = repo_cache / "blobs"
        snap_dir = repo_cache / "snapshots" / "abc123"
        blobs_dir.mkdir(parents=True)
        snap_dir.mkdir(parents=True)

        blob_file = blobs_dir / "deadbeef"
        blob_file.write_bytes(b"blob-weights")
        outside_file = tmp_path / "secret.safetensors"
        outside_file.write_bytes(b"outside")

        shard_path = snap_dir / "model-00001.safetensors"
        escape_path = snap_dir / "escape.safetensors"

        # Use real OS symlinks when supported, or deterministic Path monkeypatch on Windows
        # hosts without Developer Mode symlink privilege.
        used_real_symlinks = False
        try:
            shard_path.symlink_to(blob_file)
            escape_path.symlink_to(outside_file)
            used_real_symlinks = True
        except OSError:
            shard_path.write_bytes(b"placeholder")
            escape_path.write_bytes(b"placeholder")

        if not used_real_symlinks:
            orig_is_symlink = Path.is_symlink
            orig_resolve = Path.resolve
            fake_links = {
                shard_path: blob_file.resolve(strict=True),
                escape_path: outside_file.resolve(strict=True),
            }
            monkeypatch.setattr(
                Path,
                "is_symlink",
                lambda p: True if p in fake_links else orig_is_symlink(p),
            )
            monkeypatch.setattr(
                Path,
                "resolve",
                lambda p, strict=False: (
                    fake_links[p] if p in fake_links else orig_resolve(p, strict=strict)
                ),
            )

        # 1. Local directory load (allow_hf_cache_symlinks=False) MUST reject symlinks.
        with pytest.raises(ValueError, match="Refusing to open symlinked shard file"):
            _resolve_safe_shard_path(
                snap_dir, "model-00001.safetensors", allow_hf_cache_symlinks=False
            )

        # 2. Valid HF cache symlink into ../../blobs/<sha> MUST succeed when loaded via HF Hub.
        resolved_ok = _resolve_safe_shard_path(
            snap_dir, "model-00001.safetensors", allow_hf_cache_symlinks=True
        )
        assert resolved_ok == blob_file.resolve(strict=True)

        # 3. Malicious symlink escaping blobs/ MUST raise ValueError even for HF cache loads.
        with pytest.raises(ValueError, match="escapes snapshot/blobs roots"):
            _resolve_safe_shard_path(snap_dir, "escape.safetensors", allow_hf_cache_symlinks=True)

        # 4. End-to-end _load_remapped_text_weights_from_safetensors via snapshot_download succeeds!
        (snap_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                        "model.visual.blocks.0.weight": "model-00001.safetensors",
                    }
                }
            ),
            encoding="utf-8",
        )
        opened_paths: list[str] = []

        class _FakeSafeOpen:
            def __init__(self, path: str, **_kw: Any) -> None:
                opened_paths.append(path)

            def __enter__(self) -> _FakeSafeOpen:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def get_tensor(self, key: str) -> str:
                return f"tensor:{key}"

        fake_mods = {
            "safetensors": types.SimpleNamespace(safe_open=_FakeSafeOpen),
            "huggingface_hub": types.SimpleNamespace(snapshot_download=lambda **_kw: str(snap_dir)),
        }
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(fake_mods))

        remapped = _load_remapped_text_weights_from_safetensors("issai/mock-qwen35-hf-repo")
        assert remapped == {
            "model.embed_tokens.weight": "tensor:model.language_model.embed_tokens.weight"
        }
        assert opened_paths == [str(blob_file.resolve(strict=True))]

    def test_medium_6_audio_projector_per_stage_zero_mask_with_nonzero_conv_bias_ln6(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        proj = build_audio_projector(
            encoder_dim=4, projector_hidden_dim=6, llm_hidden_size=8, downsample_factor=4
        )
        # Set non-zero Conv1d biases on BOTH stages (exposes stage-1 tail leakage if unmasked!).
        for layer in proj.conv_layers.layers:
            if isinstance(layer, _Conv1d):
                layer.bias.data = [0.35] * len(layer.bias.data)

        # ln = 6 (6 % 4 == 2): stage 1 valid len = 3, stage 2 valid len = 2.
        # Compare standalone (1, 6, 4) vs batched [(6, 4) zero-padded to 10, (10, 4)].
        rng = random.Random(77)  # noqa: S311
        seq6 = [[rng.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(6)]
        seq10 = [[rng.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(10)]

        x_single = _Tensor([seq6], dtype="float32")
        x_batched = _Tensor([seq6 + [[0.0] * 4 for _ in range(4)], seq10], dtype="float32")

        y_single = proj(x_single, encoder_lengths=[6])
        y_batched = proj(x_batched, encoder_lengths=[6, 10])

        assert y_single.shape == (1, 2, 8)
        assert y_batched.shape == (2, 3, 8)
        for a, b in zip(
            _flatten(y_single[0, :2, :].data),
            _flatten(y_batched[0, :2, :].data),
            strict=True,
        ):
            assert abs(a - b) < 1e-6

    def test_low_1_validation_loss_weighted_by_valid_token_weights(self) -> None:
        mods, _ = _make_fake_torch_bundle()
        fake_torch = mods["torch"]

        # Batch 1: valid weight sum = 2.0, loss = 1.0
        # Batch 2: valid weight sum = 6.0, loss = 3.0
        # Weighted mean = (1.0*2.0 + 3.0*6.0) / (2.0 + 6.0) = 20.0 / 8.0 = 2.5 (NOT 2.0!)
        val_batches = [
            {
                "input_features": fake_torch.zeros((1, 4, 4)),
                "audio_lengths": fake_torch.tensor([4], dtype="long"),
                "prompt_ids": fake_torch.tensor([1], dtype="long"),
                "target_ids": fake_torch.tensor([[5, 6, -100]], dtype="long"),
                "target_weights": fake_torch.tensor([[1.0, 1.0, 0.0]], dtype="float32"),
            },
            {
                "input_features": fake_torch.zeros((1, 4, 4)),
                "audio_lengths": fake_torch.tensor([4], dtype="long"),
                "prompt_ids": fake_torch.tensor([1], dtype="long"),
                "target_ids": fake_torch.tensor([[5, 6, 7]], dtype="long"),
                "target_weights": fake_torch.tensor([[2.0, 2.0, 2.0]], dtype="float32"),
            },
        ]
        losses = iter([_Tensor(1.0), _Tensor(3.0)])

        class _DummyModel:
            def eval(self) -> None:
                return None

            def train(self) -> None:
                return None

            def __call__(self, **_kw: Any) -> _Tensor:
                return next(losses)

        val_loss = _evaluate_salm_validation_loss(
            ddp_model=_DummyModel(),
            val_loader=val_batches,
            device=types.SimpleNamespace(type="cpu"),
            model_dtype="float32",
            world_size=1,
            torch_mod=fake_torch,
            dist_mod=types.SimpleNamespace(),
        )
        assert val_loss == pytest.approx(2.5)

    def test_cuda_smoke_default_prompt_disables_qwen35_thinking_mode(self) -> None:
        expected = (
            "<|im_start|>user\n"
            "Transcribe speech faithfully in Kazakh, Russian, and English:<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n"
        )
        assert expected == DEFAULT_SALM_PROMPT_TEMPLATE
        assert QuraqSALMConfig().prompt_template == expected
        with_ctx = _inject_prompt_context(DEFAULT_SALM_PROMPT_TEMPLATE, "Астана, ЖШС")
        assert "Context: Астана, ЖШС<|im_end|>" in with_ctx
        assert with_ctx.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")

    def test_cuda_smoke_cast_trainable_params_to_fp32_keeps_frozen_base_bf16(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))
        fake_torch = mods["torch"]

        class _FakeLoRALLM(_Module):
            peft_config = {"default": {}}

            def __init__(self) -> None:
                super().__init__()
                self.base_weight = _Tensor([[1.0]], dtype="bfloat16", requires_grad=False)
                self.lora_A_weight = _Tensor([[0.1]], dtype="bfloat16", requires_grad=True)
                self.lora_B_weight = _Tensor([[0.2]], dtype="bfloat16", requires_grad=True)

        enc = _TinyEncoder(6, 20)
        proj = build_audio_projector(6, 10, 12, 4)
        llm = _FakeLoRALLM()
        runtime = QuraqSALMRuntime(
            encoder=enc,
            projector=proj,
            llm=llm,
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12),
        )

        # Configure joint_finetune with frozen encoder + LoRA LLM, then move all to bfloat16.
        cfg = self._make_cfg(
            tmp_path,
            stage="joint_finetune",
            use_lora=True,
            freeze_encoder=True,
        )
        configure_salm_trainable_params(runtime, cfg)
        runtime.to(device="cuda:0", dtype=fake_torch.bfloat16)

        promoted = cast_trainable_params_to_fp32(runtime, fake_torch)
        # All projector params + 2 LoRA params promoted to float32.
        assert promoted == len(proj.parameters()) + 2
        assert all(p.dtype == "bfloat16" for p in enc.parameters())
        assert llm.base_weight.dtype == "bfloat16"
        assert llm.lora_A_weight.dtype == "float32"
        assert llm.lora_B_weight.dtype == "float32"
        assert all(p.dtype == "float32" for p in proj.parameters())

    def test_cuda_smoke_forward_loss_aligns_fp32_audio_embeds_to_bf16_prompt_before_cat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        enc = _TinyEncoder(6, 20)
        proj = build_audio_projector(6, 10, 12, 4)
        llm = _TinyCausalLM(vocab_size=32, hidden_size=12)
        runtime = QuraqSALMRuntime(
            encoder=enc,
            projector=proj,
            llm=llm,
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(
                encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12, chunked_ce_chunk_size=4
            ),
        )

        # Frozen BF16 encoder & frozen BF16 base LLM, trainable FP32 projector!
        for p in enc.parameters():
            p.requires_grad = False
        for p in llm.parameters():
            p.requires_grad = False
        runtime.to(device="cuda:0", dtype="bfloat16")
        cast_trainable_params_to_fp32(runtime, mods["torch"])
        assert llm.embed_tokens.weight.dtype == "bfloat16"
        assert all(p.dtype == "float32" for p in proj.parameters())

        # Record inputs_embeds dtype arriving at LLM backbone.
        seen_bb_dtypes: list[str] = []
        orig_bb_forward = llm.model.forward

        def _track_bb_forward(*, inputs_embeds: _Tensor, **kw: Any) -> Any:
            seen_bb_dtypes.append(inputs_embeds.dtype)
            return orig_bb_forward(inputs_embeds=inputs_embeds, **kw)

        llm.model.forward = _track_bb_forward

        # _FakeTorch._cat asserts identical dtypes across audio, prompt, and target embeds!
        loss = runtime.forward_loss(
            input_features=_Tensor(_zeros_nested((2, 4, 10), 0.5), dtype="bfloat16"),
            audio_lengths=_Tensor([8, 12], dtype="long"),
            prompt_ids=_Tensor([10, 11], dtype="long"),
            target_ids=_Tensor([[5, 6, 2], [7, 8, 2]], dtype="long"),
            target_weights=_Tensor([[1.0, 2.0, 1.0], [1.0, 1.0, 1.0]], dtype="float32"),
        )
        assert math.isfinite(loss.item()) and loss.item() > 0.0
        assert seen_bb_dtypes == ["bfloat16"]

    def test_cuda_smoke_run_salm_training_cuda_promotes_only_trainable_to_fp32(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mods, _ = _make_fake_torch_bundle()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader(mods))

        wav = tmp_path / "clip.wav"
        wav.write_bytes(b"RIFF")
        manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [_make_entry("u1", audio_path="clip.wav", duration_s=1.0)],
            manifest,
        )

        runtime = QuraqSALMRuntime(
            encoder=_TinyEncoder(6, 20),
            projector=build_audio_projector(6, 10, 12, 4),
            llm=_TinyCausalLM(32, 12),
            tokenizer=_TinyTokenizer(),
            feature_extractor=_TinyFeatureExtractor(),
            config=QuraqSALMConfig(
                encoder_dim=6, projector_hidden_dim=10, llm_hidden_size=12, chunked_ce_chunk_size=4
            ),
        )

        class _FakeAutocast:
            def __init__(self, device_type: str, dtype: Any = None, enabled: bool = True) -> None:
                del device_type, dtype, enabled

            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: Any) -> None:
                return None

        captured_opt_dtypes: list[str] = []

        class _FakeAdamW:
            def __init__(self, param_groups: list[dict[str, Any]], **_kw: Any) -> None:
                self.param_groups = param_groups
                for g in param_groups:
                    for p in g["params"]:
                        captured_opt_dtypes.append(p.dtype)

            def zero_grad(self, set_to_none: bool = True) -> None:
                del set_to_none

            def step(self) -> None:
                return None

        class _FakeDataLoader:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                pass

            def __len__(self) -> int:
                return 1

            def __iter__(self) -> Any:
                yield {
                    "input_features": _Tensor(_zeros_nested((1, 4, 10), 0.5), dtype="float32"),
                    "audio_lengths": _Tensor([8], dtype="long"),
                    "prompt_ids": _Tensor([10, 11], dtype="long"),
                    "target_ids": _Tensor([[5, 6, 2]], dtype="long"),
                    "target_weights": _Tensor([[1.0, 2.0, 1.0]], dtype="float32"),
                }

        mods["torch"].cuda = types.SimpleNamespace(
            is_available=lambda: True,
            set_device=lambda _r: None,
            manual_seed_all=lambda _s: None,
        )
        mods["torch"].amp = types.SimpleNamespace(autocast=_FakeAutocast)
        mods["torch"].nn.utils.clip_grad_norm_ = lambda *_a, **_kw: _Tensor(0.25)
        mods["torch"].optim = types.SimpleNamespace(AdamW=_FakeAdamW)
        mods["torch.distributed"] = types.SimpleNamespace(is_initialized=lambda: False)
        mods["torch.utils.data"] = types.SimpleNamespace(
            DataLoader=_FakeDataLoader,
            distributed=types.SimpleNamespace(DistributedSampler=object),
        )
        mods["numpy"] = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None))

        monkeypatch.setattr(trainer_mod, "_lazy_import", _make_lazy_loader(mods))
        monkeypatch.setattr(
            QuraqSALMRuntime, "from_config", classmethod(lambda cls, *_a, **_kw: runtime)
        )
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        cfg = self._make_cfg(
            tmp_path,
            train_manifest=manifest,
            stage="projector_warmup",
            epochs=1,
            batch_size=1,
            grad_accum_steps=1,
            num_workers=0,
            gradient_checkpointing=False,
        )
        res = run_salm_training(cfg)
        assert res.global_steps == 1
        # All trainable projector params in AdamW are FP32 master weights!
        assert captured_opt_dtypes and all(dt == "float32" for dt in captured_opt_dtypes)
        # Frozen encoder and frozen 4.25B LLM base remain BF16!
        assert all(p.dtype == "bfloat16" for p in runtime.encoder.parameters())
        assert all(p.dtype == "bfloat16" for p in runtime.llm.parameters())
        assert all(p.dtype == "float32" for p in runtime.projector.parameters())


# ---------------------------------------------------------------------------
# 8. Real PyTorch Verification Suite (runs automatically when torch is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TORCH, reason="optional torch dependency not installed")
class TestRealPyTorchSALM:
    @pytest.mark.parametrize(("dtype_name", "atol"), [("float32", 1e-4), ("bfloat16", 1e-2)])
    def test_real_torch_chunked_ce_matches_f_cross_entropy(
        self, dtype_name: str, atol: float
    ) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(0)
        dt = getattr(torch, dtype_name)
        bsz, seq_len, hidden, vocab = 2, 12, 16, 128
        h = torch.randn(bsz, seq_len, hidden, dtype=dt, requires_grad=True)
        w = torch.randn(vocab, hidden, dtype=dt, requires_grad=True)
        b = torch.randn(vocab, dtype=dt, requires_grad=True)
        labels = torch.randint(0, vocab, (bsz, seq_len))
        labels[:, :4] = IGNORE_INDEX
        weights = torch.rand(bsz, seq_len) + 0.5
        weights[:, :4] = 0.0

        chunked = compute_chunked_cs_cross_entropy(
            h, w, b, labels, token_weights=weights, chunk_size=5, ignore_index=IGNORE_INDEX
        )

        # Reference full F.linear in native dtype -> FP32 F.cross_entropy.
        logits = F.linear(h[:, :-1, :], w, b).float()
        shift_labels = labels[:, 1:]
        shift_weights = weights[:, 1:].float()
        per_tok = F.cross_entropy(
            logits.reshape(-1, vocab),
            shift_labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view_as(shift_labels)
        valid = (shift_labels != IGNORE_INDEX).float()
        eff_w = shift_weights * valid
        ref = (per_tok * eff_w).sum() / eff_w.sum()

        assert torch.allclose(chunked, ref, atol=atol)
        chunked.backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert w.grad is not None and torch.isfinite(w.grad).all()


class TestSalmProductionHardening:
    def test_generate_batch_chunks_waveforms_over_30s_into_28s_windows(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen_window_lengths: list[int] = []
        fake_torch = types.SimpleNamespace()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader({"torch": fake_torch}))

        runtime = QuraqSALMRuntime.__new__(QuraqSALMRuntime)
        runtime.config = QuraqSALMConfig()

        def _fake_generate_windows(
            wavs: list[Any],
            *,
            max_new_tokens: int,
            context: str,
            torch_mod: Any,
        ) -> list[str]:
            del max_new_tokens, context, torch_mod
            base_idx = len(seen_window_lengths)
            seen_window_lengths.extend(len(w) for w in wavs)
            return [f"win_{base_idx + offset}" for offset in range(len(wavs))]

        monkeypatch.setattr(runtime, "_generate_batch_windows", _fake_generate_windows)

        short_10s = [0.0] * (10 * 16_000)
        long_65s = [0.0] * (65 * 16_000)  # 28s + 28s + 9s = 3 windows

        with caplog.at_level("WARNING"):
            out = runtime.generate_batch([short_10s, long_65s], sample_rate=16_000)

        assert out == ["win_0", "win_1 win_2 win_3"]
        assert seen_window_lengths == [10 * 16_000, 28 * 16_000, 28 * 16_000, 9 * 16_000]
        assert any("exceeding 30s" in rec.message for rec in caplog.records)

    def test_generate_batch_merges_56s_plus_1_sample_bounds_window_batches_and_preserves_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_torch = types.SimpleNamespace()
        monkeypatch.setattr(model_mod, "_lazy_import", _make_lazy_loader({"torch": fake_torch}))

        runtime = QuraqSALMRuntime.__new__(QuraqSALMRuntime)
        runtime.config = QuraqSALMConfig()

        batch_sizes_seen: list[int] = []
        win_lengths_seen: list[int] = []
        counter = {"idx": 0}

        def _fake_generate_windows(
            wavs: list[Any],
            *,
            max_new_tokens: int,
            context: str,
            torch_mod: Any,
        ) -> list[str]:
            del max_new_tokens, context, torch_mod
            batch_sizes_seen.append(len(wavs))
            out_batch: list[str] = []
            for w in wavs:
                win_lengths_seen.append(len(w))
                out_batch.append(f"t{counter['idx']}")
                counter["idx"] += 1
            return out_batch

        monkeypatch.setattr(runtime, "_generate_batch_windows", _fake_generate_windows)

        # 1) 56s + 1 sample (896_001 samples) -> 2 windows [28s, 28s + 1], zero 1-sample tail!
        wav_56s_plus_1 = [0.0] * (56 * 16_000 + 1)
        out_single = runtime.generate_batch([wav_56s_plus_1], sample_rate=16_000)
        assert out_single == ["t0 t1"]
        assert win_lengths_seen == [28 * 16_000, 28 * 16_000 + 1]
        assert all(wlen <= 30 * 16_000 for wlen in win_lengths_seen)
        assert sum(win_lengths_seen) == len(wav_56s_plus_1)
        # Micro-batch size bounded to len(wavs) == 1.
        assert batch_sizes_seen == [1, 1]

        # 2) Mixed [short_10s, long_90s (28+28+28+6 = 4 windows), short_5s]:
        # 6 total windows across 3 input waveforms -> micro-batches bounded to <= 3!
        batch_sizes_seen.clear()
        win_lengths_seen.clear()
        counter["idx"] = 0
        mixed = [
            [0.0] * (10 * 16_000),
            [0.0] * (90 * 16_000),
            [0.0] * (5 * 16_000),
        ]
        out_mixed = runtime.generate_batch(mixed, sample_rate=16_000)
        assert out_mixed == ["t0", "t1 t2 t3 t4", "t5"]
        assert all(bsz <= len(mixed) for bsz in batch_sizes_seen)
        assert batch_sizes_seen == [3, 3]
        assert win_lengths_seen == [
            10 * 16_000,
            28 * 16_000,
            28 * 16_000,
            28 * 16_000,
            6 * 16_000,
            5 * 16_000,
        ]

    def test_salm_from_pretrained_resolves_hf_hub_repo_id_and_rejects_unsafe_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        snapshot_dir = tmp_path / "salm_snapshot"
        snapshot_dir.mkdir()
        hub_calls: list[str] = []

        def _fake_snapshot_download(*, repo_id: str) -> str:
            hub_calls.append(repo_id)
            return str(snapshot_dir)

        fake_hf = types.SimpleNamespace(snapshot_download=_fake_snapshot_download)
        monkeypatch.setattr(
            model_mod, "_lazy_import", _make_lazy_loader({"huggingface_hub": fake_hf})
        )

        # Resolves valid Hub repo ID -> hits missing quraq_salm_config.json inside snapshot.
        with pytest.raises(FileNotFoundError, match="quraq_salm_config.json"):
            QuraqSALMRuntime.from_pretrained("unbatch/Quraq-SALM-4B")
        assert hub_calls == ["unbatch/Quraq-SALM-4B"]

        # Unsafe strings must NEVER hit Hub snapshot_download.
        hub_calls.clear()
        for bad_id in (
            "../escape/repo",
            "/missing/abs/dir",
            "https://example.com/owner/repo",
            "owner\\repo",
            "owner/repo.git",
        ):
            with pytest.raises(FileNotFoundError, match="SALM checkpoint directory not found"):
                QuraqSALMRuntime.from_pretrained(bad_id)
        assert hub_calls == []
