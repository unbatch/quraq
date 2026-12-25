"""Unit and integration tests for Quraq-Stream-0.6B CTC trainer & inference engine."""

from __future__ import annotations

import contextlib
import json
import math
import pickle
import random
import subprocess
import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from quraq.data.license_gate import PolicyMode
from quraq.data.manifest import (
    AudioManifestEntry,
    ManifestValidationError,
    WordSpan,
    write_manifest_jsonl,
)
from quraq.training import stream_trainer as st
from quraq.training.qwen3_asr_trainer import TrainingGateError
from quraq.training.stream_trainer import (
    KAZAKH_CYRILLIC_CHARS,
    KAZAKH_CYRILLIC_UPPER_CHARS,
    MIN_SPM_VOCAB_SIZE_BYTE_FALLBACK,
    TRILINGUAL_REQUIRED_CHARS,
    ChannelLayerNorm1d,
    QuraqStreamConfig,
    QuraqStreamModelRuntime,
    StreamTrainConfig,
    _StreamCTCCollator,
    _StreamWaveformAugmenter,
    apply_spec_augment,
    compute_entry_cmi_weight,
    convert_conv_bn_to_layer_norm,
    ctc_greedy_decode,
    train_quraq_stream,
    train_trilingual_spm_tokenizer,
    validate_stream_training_gates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_clean.yaml"
RD_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_rd.yaml"

try:
    import torch as _REAL_TORCH  # type: ignore[import-not-found]
except ImportError:
    _REAL_TORCH = None

try:
    import sentencepiece as _REAL_SPM  # type: ignore[import-not-found]
except ImportError:
    _REAL_SPM = None


# ---------------------------------------------------------------------------
# Pure-Python Mini PyTorch / Safetensors / SentencePiece Fakes
# (Runs full architecture, autograd-flow, CTC, checkpoint & loop tests in <1s
# without GPU, network, or optional heavy ML wheels installed.)
# ---------------------------------------------------------------------------


def _infer_shape(data: Any) -> tuple[int, ...]:
    if isinstance(data, list):
        if not data:
            return (0,)
        return (len(data), *_infer_shape(data[0]))
    return ()


def _deep_copy_nested(data: Any) -> Any:
    if isinstance(data, list):
        return [_deep_copy_nested(x) for x in data]
    return data


def _map_nested(data: Any, fn: Any) -> Any:
    if isinstance(data, list):
        return [_map_nested(x, fn) for x in data]
    return fn(data)


def _binop_nested(a: Any, b: Any, fn: Any) -> Any:
    if isinstance(a, list) and isinstance(b, list):
        return [_binop_nested(x, y, fn) for x, y in zip(a, b, strict=True)]
    if isinstance(a, list):
        return [_binop_nested(x, b, fn) for x in a]
    if isinstance(b, list):
        return [_binop_nested(a, y, fn) for y in b]
    return fn(a, b)


def _flatten_nested(data: Any) -> list[float]:
    if isinstance(data, list):
        out: list[float] = []
        for x in data:
            out.extend(_flatten_nested(x))
        return out
    return [float(data)]


class _MiniDevice:
    def __init__(self, spec: str = "cpu") -> None:
        self.spec = spec
        self.type = spec.split(":", 1)[0]

    def __str__(self) -> str:
        return self.spec


class _MiniTensor:
    """Lightweight CPU tensor fake supporting 1D-3D ops and backward propagation tracking."""

    def __init__(
        self,
        data: Any,
        *,
        dtype: str = "float32",
        device: _MiniDevice | None = None,
        requires_grad: bool = False,
        parents: tuple[_MiniTensor, ...] = (),
        is_contiguous: bool = True,
    ) -> None:
        self.data = _deep_copy_nested(data)
        self.dtype = dtype
        self.device = device or _MiniDevice("cpu")
        self.requires_grad = requires_grad
        self.grad: _MiniTensor | None = None
        self._parents: tuple[_MiniTensor, ...] = parents
        self._is_contiguous = is_contiguous

    @property
    def shape(self) -> tuple[int, ...]:
        return _infer_shape(self.data)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __len__(self) -> int:
        return len(self.data) if isinstance(self.data, list) else 1

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple):
            cur = self.data
            for part in idx:
                cur = cur[part]
            return cur
        return self.data[idx]

    def __setitem__(self, idx: Any, value: Any) -> None:
        if isinstance(idx, tuple) and len(idx) == 3:
            b_idx, t_slice, f_slice = idx
            b_range = [b_idx] if isinstance(b_idx, int) else range(*b_idx.indices(len(self.data)))
            for b in b_range:
                t_len = len(self.data[b])
                t_range = [t_slice] if isinstance(t_slice, int) else range(*t_slice.indices(t_len))
                for t in t_range:
                    f_len = len(self.data[b][t])
                    f_range = (
                        [f_slice] if isinstance(f_slice, int) else range(*f_slice.indices(f_len))
                    )
                    for f in f_range:
                        self.data[b][t][f] = float(value)
            return
        self.data[idx] = value

    def clone(self) -> _MiniTensor:
        return _MiniTensor(
            self.data,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
        )

    def detach(self) -> _MiniTensor:
        return _MiniTensor(self.data, dtype=self.dtype, device=self.device, requires_grad=False)

    def cpu(self) -> _MiniTensor:
        return _MiniTensor(
            self.data,
            dtype=self.dtype,
            device=_MiniDevice("cpu"),
            requires_grad=self.requires_grad,
        )

    def contiguous(self) -> _MiniTensor:
        return _MiniTensor(
            self.data,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
            is_contiguous=True,
        )

    def is_contiguous(self) -> bool:
        return self._is_contiguous

    def float(self) -> _MiniTensor:
        return _MiniTensor(
            _map_nested(self.data, float),
            dtype="float32",
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
        )

    def double(self) -> _MiniTensor:
        return _MiniTensor(
            _map_nested(self.data, float),
            dtype="float64",
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
        )

    def to(
        self,
        device: Any = None,
        dtype: str | None = None,
        non_blocking: bool = False,
    ) -> _MiniTensor:
        del non_blocking
        target_dev = (
            _MiniDevice(device)
            if isinstance(device, str)
            else (device if device is not None else self.device)
        )
        target_dtype = dtype or self.dtype
        conv = int if target_dtype in ("long", "int64") else float
        return _MiniTensor(
            _map_nested(self.data, conv),
            dtype=target_dtype,
            device=target_dev,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
        )

    def requires_grad_(self, flag: bool = True) -> _MiniTensor:
        self.requires_grad = bool(flag)
        return self

    def copy_(self, other: _MiniTensor) -> _MiniTensor:
        self.data = _deep_copy_nested(other.data)
        return self

    def transpose(self, dim0: int, dim1: int) -> _MiniTensor:
        nd = self.ndim
        d0 = dim0 if dim0 >= 0 else nd + dim0
        d1 = dim1 if dim1 >= 0 else nd + dim1
        if d0 > d1:
            d0, d1 = d1, d0
        if nd == 3 and (d0, d1) == (1, 2):
            out = [
                [[self.data[b][i][j] for i in range(self.shape[1])] for j in range(self.shape[2])]
                for b in range(self.shape[0])
            ]
        elif nd == 3 and (d0, d1) == (0, 1):
            out = [[self.data[b][t] for b in range(self.shape[0])] for t in range(self.shape[1])]
        else:
            raise NotImplementedError(f"Unsupported transpose ({d0}, {d1}) for shape {self.shape}")
        return _MiniTensor(
            out,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
            is_contiguous=False,
        )

    def sum(self, dim: int | None = None) -> _MiniTensor:
        if dim is None:
            total = sum(_flatten_nested(self.data))
            return _MiniTensor(
                total,
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                parents=(self,) if self.requires_grad else (),
            )
        if self.ndim == 2 and dim in (-1, 1):
            return _MiniTensor(
                [sum(row) for row in self.data],
                dtype=self.dtype,
                device=self.device,
                requires_grad=self.requires_grad,
                parents=(self,) if self.requires_grad else (),
            )
        raise NotImplementedError(f"sum(dim={dim}) unsupported for shape {self.shape}")

    def mean(self) -> _MiniTensor:
        flat = _flatten_nested(self.data)
        val = sum(flat) / float(max(1, len(flat)))
        return _MiniTensor(
            val,
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
        )

    def clamp(self, *, min: float | None = None, max: float | None = None) -> _MiniTensor:
        is_int_dtype = self.dtype in ("long", "int64")

        def _cl(x: float) -> int | float:
            v = float(x)
            if min is not None and v < min:
                v = float(min)
            if max is not None and v > max:
                v = float(max)
            return int(v) if is_int_dtype else v

        return _MiniTensor(
            _map_nested(self.data, _cl),
            dtype=self.dtype,
            device=self.device,
            requires_grad=self.requires_grad,
            parents=(self,) if self.requires_grad else (),
        )

    def argmax(self, dim: int = -1) -> _MiniTensor:
        if self.ndim != 3 or dim not in (-1, 2):
            raise ValueError(f"argmax expects 3D dim=-1, got shape {self.shape}, dim={dim}")
        out = [
            [max(range(len(frame)), key=lambda i: frame[i]) for frame in seq] for seq in self.data
        ]
        return _MiniTensor(out, dtype="long", device=self.device)

    def item(self) -> int | float:
        if isinstance(self.data, list):
            if len(self.data) == 1:
                return self.data[0]
            raise ValueError("item() requires single-element tensor")
        return self.data

    def tolist(self) -> Any:
        return _deep_copy_nested(self.data)

    def _combine(self, other: Any, fn: Any) -> _MiniTensor:
        other_data = other.data if isinstance(other, _MiniTensor) else other
        parents: list[_MiniTensor] = []
        if self.requires_grad:
            parents.append(self)
        if isinstance(other, _MiniTensor) and other.requires_grad:
            parents.append(other)
        return _MiniTensor(
            _binop_nested(self.data, other_data, fn),
            dtype=self.dtype,
            device=self.device,
            requires_grad=bool(parents),
            parents=tuple(parents),
        )

    def __add__(self, other: Any) -> _MiniTensor:
        return self._combine(other, lambda a, b: a + b)

    def __sub__(self, other: Any) -> _MiniTensor:
        return self._combine(other, lambda a, b: a - b)

    def __iadd__(self, other: Any) -> _MiniTensor:
        other_data = other.data if isinstance(other, _MiniTensor) else other
        self.data = _binop_nested(self.data, other_data, lambda a, b: a + b)
        return self

    def __mul__(self, other: Any) -> _MiniTensor:
        return self._combine(other, lambda a, b: a * b)

    def __truediv__(self, other: Any) -> _MiniTensor:
        return self._combine(other, lambda a, b: a / b)

    def __floordiv__(self, other: Any) -> _MiniTensor:
        return self._combine(other, lambda a, b: int(a) // int(b))

    def backward(self) -> None:
        visited: set[int] = set()
        stack: list[_MiniTensor] = [self]
        while stack:
            node = stack.pop()
            if id(node) in visited:
                continue
            visited.add(id(node))
            if node.requires_grad and not node._parents:
                grad_ones = _map_nested(node.data, lambda _: 0.1)
                if node.grad is None:
                    node.grad = _MiniTensor(grad_ones, dtype=node.dtype, device=node.device)
                else:
                    node.grad = node.grad + _MiniTensor(grad_ones, dtype=node.dtype)
            for parent in node._parents:
                stack.append(parent)


class _MiniParameter(_MiniTensor):
    def __init__(self, data: Any, *, requires_grad: bool = True, dtype: str = "float32") -> None:
        super().__init__(data, dtype=dtype, requires_grad=requires_grad)


class _MiniModule:
    def __init__(self) -> None:
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, _MiniModule):
            self._modules[name] = value
            self._parameters.pop(name, None)
        elif isinstance(value, _MiniParameter):
            self._parameters[name] = value
            self._modules.pop(name, None)
        else:
            if name in self._modules:
                self._modules.pop(name, None)
            if name in self._parameters:
                self._parameters.pop(name, None)
        object.__setattr__(self, name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def named_children(self) -> Iterator[tuple[str, _MiniModule]]:
        yield from self._modules.items()

    def modules(self) -> Iterator[_MiniModule]:
        yield self
        for child in self._modules.values():
            yield from child.modules()

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, _MiniParameter]]:
        for name, param in self._parameters.items():
            full = f"{prefix}.{name}" if prefix else name
            yield full, param
        for child_name, child in self._modules.items():
            sub_prefix = f"{prefix}.{child_name}" if prefix else child_name
            yield from child.named_parameters(sub_prefix)

    def parameters(self) -> Iterator[_MiniParameter]:
        for _, p in self.named_parameters():
            yield p

    def state_dict(self) -> dict[str, _MiniTensor]:
        return {name: param.detach().clone() for name, param in self.named_parameters()}

    def load_state_dict(self, state_dict: dict[str, _MiniTensor], strict: bool = True) -> None:
        params = dict(self.named_parameters())
        missing = set(params.keys()) - set(state_dict.keys())
        unexpected = set(state_dict.keys()) - set(params.keys())
        if strict and (missing or unexpected):
            raise RuntimeError(f"state_dict mismatch: missing={missing}, unexpected={unexpected}")
        for name, param in params.items():
            if name in state_dict:
                param.copy_(state_dict[name])

    def train(self, mode: bool = True) -> _MiniModule:
        object.__setattr__(self, "training", bool(mode))
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> _MiniModule:
        return self.train(False)

    def to(self, device: Any = None, dtype: str | None = None) -> _MiniModule:
        for param in self._parameters.values():
            if device is not None:
                param.device = _MiniDevice(device) if isinstance(device, str) else device
            if dtype is not None:
                param.dtype = dtype
        for child in self._modules.values():
            child.to(device=device, dtype=dtype)
        return self


class _MiniSequential(_MiniModule):
    def __init__(self, *layers: _MiniModule) -> None:
        super().__init__()
        for idx, layer in enumerate(layers):
            setattr(self, str(idx), layer)

    def forward(self, x: _MiniTensor) -> _MiniTensor:
        out = x
        for _, child in self.named_children():
            out = child(out)
        return out


class _MiniModuleList(_MiniModule):
    def __init__(self, layers: Sequence[_MiniModule]) -> None:
        super().__init__()
        for idx, layer in enumerate(layers):
            setattr(self, str(idx), layer)

    def __iter__(self) -> Iterator[_MiniModule]:
        for _, child in self.named_children():
            yield child


class _MiniBatchNorm1d(_MiniModule):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.running_mean = _MiniTensor([0.0] * num_features)
        self.running_var = _MiniTensor([1.0] * num_features)
        if affine:
            self.weight: _MiniParameter | None = _MiniParameter([1.0] * num_features)
            self.bias: _MiniParameter | None = _MiniParameter([0.0] * num_features)
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: _MiniTensor) -> _MiniTensor:
        return x


class _MiniLayerNorm(_MiniModule):
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.normalized_shape = (normalized_shape,)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight: _MiniParameter | None = _MiniParameter([1.0] * normalized_shape)
            self.bias: _MiniParameter | None = _MiniParameter([0.0] * normalized_shape)
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: _MiniTensor) -> _MiniTensor:
        c = self.normalized_shape[0]
        w = self.weight.data if self.weight is not None else [1.0] * c
        b = self.bias.data if self.bias is not None else [0.0] * c
        out: list[list[list[float]]] = []
        for batch in x.data:
            seq_out: list[list[float]] = []
            for vec in batch:
                mean = sum(vec) / float(c)
                var = sum((v - mean) ** 2 for v in vec) / float(c)
                inv_std = 1.0 / math.sqrt(var + self.eps)
                seq_out.append([((vec[i] - mean) * inv_std) * w[i] + b[i] for i in range(c)])
            out.append(seq_out)
        parents: list[_MiniTensor] = []
        if x.requires_grad:
            parents.append(x)
        if self.weight is not None and self.weight.requires_grad:
            parents.append(self.weight)
        if self.bias is not None and self.bias.requires_grad:
            parents.append(self.bias)
        return _MiniTensor(
            out,
            dtype=x.dtype,
            device=x.device,
            requires_grad=bool(parents),
            parents=tuple(parents),
        )


class _MiniLinear(_MiniModule):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = _MiniParameter(
            [[0.05 * ((o + i) % 5 - 2) for i in range(in_features)] for o in range(out_features)]
        )
        self.bias = _MiniParameter([0.01 * (o % 3) for o in range(out_features)])

    def forward(self, x: _MiniTensor) -> _MiniTensor:
        # x: (B, T, D_in) -> (B, T, D_out)
        out: list[list[list[float]]] = []
        for batch in x.data:
            seq_out: list[list[float]] = []
            for vec in batch:
                row = [
                    sum(vec[i] * self.weight.data[o][i] for i in range(self.in_features))
                    + self.bias.data[o]
                    for o in range(self.out_features)
                ]
                seq_out.append(row)
            out.append(seq_out)
        parents: list[_MiniTensor] = []
        if x.requires_grad:
            parents.append(x)
        if self.weight.requires_grad:
            parents.append(self.weight)
        if self.bias.requires_grad:
            parents.append(self.bias)
        return _MiniTensor(
            out,
            dtype=x.dtype,
            device=x.device,
            requires_grad=bool(parents),
            parents=tuple(parents),
        )


def _mini_log_softmax(x: _MiniTensor, dim: int = -1) -> _MiniTensor:
    assert dim in (-1, 2)
    out: list[list[list[float]]] = []
    for batch in x.data:
        seq_out: list[list[float]] = []
        for vec in batch:
            m = max(vec)
            lse = m + math.log(sum(math.exp(v - m) for v in vec))
            seq_out.append([v - lse for v in vec])
        out.append(seq_out)
    return _MiniTensor(
        out,
        dtype=x.dtype,
        device=x.device,
        requires_grad=x.requires_grad,
        parents=(x,) if x.requires_grad else (),
    )


class _MiniCTCLoss:
    last_init_kwargs: dict[str, Any] = {}
    last_log_probs_dtype: str | None = None
    last_log_probs_contiguous: bool = False
    last_devices: tuple[str, str, str, str] = ("", "", "", "")

    def __init__(
        self,
        blank: int = 0,
        reduction: str = "mean",
        zero_infinity: bool = False,
    ) -> None:
        self.blank = blank
        self.reduction = reduction
        self.zero_infinity = zero_infinity
        _MiniCTCLoss.last_init_kwargs = {
            "blank": blank,
            "reduction": reduction,
            "zero_infinity": zero_infinity,
        }

    def __call__(
        self,
        log_probs: _MiniTensor,
        targets: _MiniTensor,
        input_lengths: _MiniTensor,
        target_lengths: _MiniTensor,
    ) -> _MiniTensor:
        _MiniCTCLoss.last_log_probs_dtype = log_probs.dtype
        _MiniCTCLoss.last_log_probs_contiguous = log_probs.is_contiguous()
        _MiniCTCLoss.last_devices = (
            str(log_probs.device),
            str(targets.device),
            str(input_lengths.device),
            str(target_lengths.device),
        )
        # log_probs: (T, B, V)
        t_max, b_size, _ = log_probs.shape
        t_lens = target_lengths.tolist()
        i_lens = input_lengths.tolist()
        flat_t = targets.tolist()
        losses: list[float] = []
        cursor = 0
        for b in range(b_size):
            tl = int(t_lens[b])
            il = min(t_max, int(i_lens[b]))
            utt_targets = flat_t[cursor : cursor + tl]
            cursor += tl
            if self.zero_infinity and (tl == 0 or il < tl):
                losses.append(0.0)
                continue
            # Smooth differentiable surrogate NLL summing -log_prob of aligned target indices.
            acc = 0.0
            for idx, tok in enumerate(utt_targets):
                frame = min(il - 1, idx)
                acc += -float(log_probs.data[frame][b][int(tok)])
            losses.append(acc)
        return _MiniTensor(
            losses,
            dtype="float32",
            device=log_probs.device,
            requires_grad=log_probs.requires_grad,
            parents=(log_probs,) if log_probs.requires_grad else (),
        )


def _mini_clip_grad_norm(
    params: Sequence[_MiniParameter],
    max_norm: float,
    *,
    error_if_nonfinite: bool = False,
) -> _MiniTensor:
    total_sq = 0.0
    for p in params:
        if p.grad is not None:
            for v in _flatten_nested(p.grad.data):
                if not math.isfinite(v):
                    if error_if_nonfinite:
                        raise RuntimeError("Total gradient norm is non-finite.")
                    return _MiniTensor(float("nan"))
                total_sq += v * v
    norm = math.sqrt(total_sq)
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale
    return _MiniTensor(norm)


class _MiniAdamW:
    def __init__(self, param_groups: list[dict[str, Any]], **_kwargs: Any) -> None:
        self.param_groups = param_groups
        self.step_count = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None if set_to_none else _MiniTensor(_map_nested(p.data, lambda _: 0.0))

    def step(self) -> None:
        self.step_count += 1
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            for p in group["params"]:
                if p.grad is not None:
                    # Faithful decoupled AdamW: even zero grads trigger weight decay if lr > 0.
                    p.data = _binop_nested(
                        p.data,
                        p.grad.data,
                        lambda w, g, step_lr=lr, decay=wd: (
                            w * (1.0 - step_lr * decay) - step_lr * g
                        ),
                    )


def _make_mini_torch() -> Any:
    @contextlib.contextmanager
    def _no_grad() -> Iterator[None]:
        yield

    nn_ns = types.SimpleNamespace(
        Module=_MiniModule,
        Sequential=_MiniSequential,
        ModuleList=_MiniModuleList,
        BatchNorm1d=_MiniBatchNorm1d,
        LayerNorm=_MiniLayerNorm,
        Linear=_MiniLinear,
        CTCLoss=_MiniCTCLoss,
        functional=types.SimpleNamespace(log_softmax=_mini_log_softmax),
        utils=types.SimpleNamespace(clip_grad_norm_=_mini_clip_grad_norm),
        parallel=types.SimpleNamespace(),
    )

    def _zeros(n: int, device: Any = None, dtype: str = "float32") -> _MiniTensor:
        return _MiniTensor([0.0] * n, dtype=dtype, device=device)

    def _full(
        shape: tuple[int, ...],
        fill_value: int | float,
        dtype: str = "long",
        device: Any = None,
    ) -> _MiniTensor:
        if len(shape) == 0:
            return _MiniTensor(fill_value, dtype=dtype, device=device)
        return _MiniTensor([fill_value] * shape[0], dtype=dtype, device=device)

    def _ones(
        shape: tuple[int, ...],
        dtype: str = "float32",
        device: Any = None,
    ) -> _MiniTensor:
        one: int | float = 1 if dtype in ("long", "int64") else 1.0
        if len(shape) == 0:
            return _MiniTensor(one, dtype=dtype, device=device)
        return _MiniTensor([one] * shape[0], dtype=dtype, device=device)

    def _minimum(a: _MiniTensor, b: _MiniTensor | int | float) -> _MiniTensor:
        return a._combine(b, lambda x, y: x if x <= y else y)

    def _div(
        a: _MiniTensor,
        b: _MiniTensor | int | float,
        *,
        rounding_mode: str | None = None,
    ) -> _MiniTensor:
        if rounding_mode == "floor":
            return a._combine(b, lambda x, y: int(x) // int(y))
        return a._combine(b, lambda x, y: x / y)

    def _tensor(
        data: Any,
        dtype: str = "float32",
        device: Any = None,
        requires_grad: bool = False,
    ) -> _MiniTensor:
        return _MiniTensor(data, dtype=dtype, device=device, requires_grad=requires_grad)

    return types.SimpleNamespace(
        nn=nn_ns,
        optim=types.SimpleNamespace(AdamW=_MiniAdamW),
        cuda=types.SimpleNamespace(is_available=lambda: False),
        amp=types.SimpleNamespace(autocast=lambda *_a, **_kw: contextlib.nullcontext()),
        device=lambda s: _MiniDevice(s) if isinstance(s, str) else s,
        no_grad=_no_grad,
        zeros=_zeros,
        ones=_ones,
        full=_full,
        minimum=_minimum,
        div=_div,
        tensor=_tensor,
        manual_seed=lambda _s: None,
        float32="float32",
        float64="float64",
        bfloat16="bfloat16",
        long="long",
        int64="int64",
    )


def _make_mini_safetensors() -> Any:
    def save_file(state: dict[str, _MiniTensor], path: str) -> None:
        payload = {k: {"data": v.tolist(), "dtype": v.dtype} for k, v in state.items()}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    def load_file(path: str, device: str = "cpu") -> dict[str, _MiniTensor]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {
            k: _MiniTensor(v["data"], dtype=v["dtype"], device=_MiniDevice(device))
            for k, v in raw.items()
        }

    return types.SimpleNamespace(save_file=save_file, load_file=load_file)


class _TinyConformerEncoder(_MiniModule):
    """Synthetic Conformer-like encoder containing nested BatchNorm1d layers."""

    def __init__(self, d_model: int = 8, num_blocks: int = 2) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            hidden_size=d_model,
            num_blocks=num_blocks,
            to_dict=lambda: {"hidden_size": d_model, "num_blocks": num_blocks},
        )
        self.in_proj = _MiniLinear(d_model, d_model)
        blocks: list[_MiniModule] = []
        for idx in range(num_blocks):
            bn = _MiniBatchNorm1d(d_model, eps=1e-4, affine=True)
            assert bn.weight is not None and bn.bias is not None
            bn.weight.data = [1.5 + 0.1 * c + idx for c in range(d_model)]
            bn.bias.data = [-0.25 * c - 0.1 * idx for c in range(d_model)]
            blocks.append(_MiniSequential(bn))
        self.blocks = _MiniModuleList(blocks)
        self.final_bn = _MiniBatchNorm1d(d_model, eps=1e-5, affine=False)

    def forward(
        self,
        input_features: _MiniTensor,
        attention_mask: _MiniTensor | None = None,
        output_attention_mask: bool = True,
    ) -> Any:
        # input_features: (B, T, D)
        h = self.in_proj(input_features)
        h_ct = h.transpose(1, 2)  # (B, D, T)
        for blk in self.blocks:
            h_ct = blk(h_ct)
        h_ct = self.final_bn(h_ct)
        out = h_ct.transpose(1, 2)  # (B, T, D)
        if output_attention_mask:
            return types.SimpleNamespace(last_hidden_state=out, attention_mask=attention_mask)
        return out


class _CharMockTokenizer:
    """Deterministic trilingual char-level tokenizer covering all 9 Kazakh Cyrillic letters."""

    def __init__(self) -> None:
        chars = [
            "<unk>",
            " ",
            *KAZAKH_CYRILLIC_CHARS,
            *KAZAKH_CYRILLIC_UPPER_CHARS,
            *"абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            *"АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
            *"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
            *"-.,?!0123456789",
        ]
        self._id_to_ch: list[str] = list(dict.fromkeys(chars))
        self._ch_to_id: dict[str, int] = {ch: idx for idx, ch in enumerate(self._id_to_ch)}

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_ch)

    def encode(self, text: str, out_type: Any = int) -> list[int]:
        del out_type
        return [self._ch_to_id.get(ch, 0) for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._id_to_ch[i] for i in ids if 0 < int(i) < len(self._id_to_ch))

    def serialized_model_proto(self) -> bytes:
        return b"mock-spm-proto-v1"


class _TinyFeatureExtractor:
    """Converts 1D waveforms into fixed-stride (B, T_mel, D) _MiniTensors."""

    def __init__(self, d_model: int = 8, stride_samples: int = 1600) -> None:
        self.d_model = d_model
        self.stride_samples = stride_samples

    def to_dict(self) -> dict[str, Any]:
        return {"d_model": self.d_model, "stride_samples": self.stride_samples}

    def __call__(
        self,
        waveforms: Sequence[Any],
        sampling_rate: int = 16000,
        padding: bool = True,
        return_attention_mask: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        del sampling_rate, padding, return_tensors
        seqs: list[list[list[float]]] = []
        lens: list[int] = []
        for wav in waveforms:
            n_frames = max(2, math.ceil(len(wav) / float(self.stride_samples)))
            lens.append(n_frames)
            frames: list[list[float]] = []
            for t in range(n_frames):
                base = float(wav[min(len(wav) - 1, t * self.stride_samples)]) if len(wav) else 0.0
                frames.append([base + 0.05 * (d + 1) + 0.01 * t for d in range(self.d_model)])
            seqs.append(frames)
        max_t = max(lens)
        masks: list[list[int]] = []
        for seq in seqs:
            pad_t = max_t - len(seq)
            masks.append([1] * len(seq) + [0] * pad_t)
            if pad_t > 0:
                seq.extend([[0.0] * self.d_model for _ in range(pad_t)])
        out: dict[str, Any] = {"input_features": _MiniTensor(seqs, dtype="float32")}
        if return_attention_mask:
            out["attention_mask"] = _MiniTensor(masks, dtype="long")
        return out


# ---------------------------------------------------------------------------
# 1. Zero Heavy Top-Level Imports
# ---------------------------------------------------------------------------


class TestZeroHeavyImports:
    def test_import_stream_trainer_loads_no_heavy_deps(self) -> None:
        heavy = ("torch", "transformers", "sentencepiece", "soundfile", "numpy", "safetensors")
        code = (
            "import sys, quraq.training.stream_trainer; "
            f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
            "assert not loaded, f'Heavy deps loaded at import: {loaded}'"
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. BatchNorm1d -> ChannelLayerNorm1d Conversion
# ---------------------------------------------------------------------------


class TestConvertConvBnToLayerNorm:
    def test_replaces_all_bn1d_preserves_affine_and_forward_gradients(self) -> None:
        mini_torch = _make_mini_torch()
        enc = _TinyConformerEncoder(d_model=6, num_blocks=2)

        orig_bn0 = getattr(enc.blocks, "0")
        orig_w0 = list(getattr(orig_bn0, "0").weight.data)
        orig_b0 = list(getattr(orig_bn0, "0").bias.data)

        replaced = convert_conv_bn_to_layer_norm(enc, torch_mod=mini_torch)
        assert replaced == 3  # 2 affine block BNs + 1 non-affine final_bn

        # Verify zero BatchNorm1d remain anywhere in module hierarchy.
        remaining_bn = [m for m in enc.modules() if isinstance(m, _MiniBatchNorm1d)]
        assert remaining_bn == []

        # Second call is strictly idempotent.
        assert convert_conv_bn_to_layer_norm(enc, torch_mod=mini_torch) == 0

        # Check replaced layer type, instanceof, and preserved learned weight/bias.
        ln0 = getattr(getattr(enc.blocks, "0"), "0")
        assert isinstance(ln0, ChannelLayerNorm1d)
        assert isinstance(ln0, _MiniModule)
        assert ln0.weight.data == pytest.approx(orig_w0)
        assert ln0.bias.data == pytest.approx(orig_b0)

        # Non-affine BN converted cleanly without affine params.
        assert isinstance(enc.final_bn, ChannelLayerNorm1d)
        assert enc.final_bn.weight is None
        assert enc.final_bn.bias is None

        # Forward (B, C, T) shape and backward gradient flow.
        x_ct = _MiniTensor(
            [[[float(b + c + t) for t in range(5)] for c in range(6)] for b in range(2)],
            requires_grad=True,
        )
        y_ct = ln0(x_ct)
        assert y_ct.shape == (2, 6, 5)
        y_ct.sum().backward()
        assert x_ct.grad is not None
        assert ln0.weight.grad is not None
        assert ln0.bias.grad is not None

    @pytest.mark.skipif(_REAL_TORCH is None, reason="PyTorch not installed in local dev venv")
    def test_real_torch_bn1d_conversion_and_autograd(self) -> None:
        assert _REAL_TORCH is not None
        nn = _REAL_TORCH.nn

        class _ConformerBlock(nn.Module):
            def __init__(self, c: int) -> None:
                super().__init__()
                self.conv_block = nn.Sequential(
                    nn.Conv1d(c, c, kernel_size=3, padding=1),
                    nn.BatchNorm1d(c),
                    nn.SiLU(),
                )
                self.tail_bn = nn.BatchNorm1d(c, affine=False)

            def forward(self, x: Any) -> Any:
                return self.tail_bn(self.conv_block(x))

        model = _ConformerBlock(8)
        with _REAL_TORCH.no_grad():
            model.conv_block[1].weight.fill_(2.5)
            model.conv_block[1].bias.fill_(-0.75)

        count = convert_conv_bn_to_layer_norm(model)
        assert count == 2
        assert not any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
        assert isinstance(model.conv_block[1], ChannelLayerNorm1d)
        assert isinstance(model.conv_block[1], nn.Module)
        assert _REAL_TORCH.allclose(model.conv_block[1].weight, _REAL_TORCH.full((8,), 2.5))
        assert _REAL_TORCH.allclose(model.conv_block[1].bias, _REAL_TORCH.full((8,), -0.75))

        x = _REAL_TORCH.randn(2, 8, 12, requires_grad=True)
        out = model(x)
        assert out.shape == (2, 8, 12)
        out.sum().backward()
        assert x.grad is not None
        assert model.conv_block[1].weight.grad is not None


# ---------------------------------------------------------------------------
# 3. CTC Greedy Decode (Repeats, Blanks, Kazakh Cyrillic Roundtrip)
# ---------------------------------------------------------------------------


class TestCTCGreedyDecode:
    def _logits_from_ids(self, seqs: list[list[int]], num_classes: int) -> list[list[list[float]]]:
        max_t = max((len(s) for s in seqs), default=0)
        batch: list[list[list[float]]] = []
        for s in seqs:
            frames: list[list[float]] = []
            for t in range(max_t):
                row = [-5.0] * num_classes
                tok = s[t] if t < len(s) else num_classes - 1
                row[tok] = 10.0
                frames.append(row)
            batch.append(frames)
        return batch

    def test_repeat_collapse_blank_removal_and_doubled_tokens(self) -> None:
        tok = _CharMockTokenizer()
        blank = tok.vocab_size
        # "қалла" has doubled 'л': [қ, қ, а, л, л, blank, л, а, blank]
        ids_q = tok.encode("қ")[0]
        ids_a = tok.encode("а")[0]
        ids_l = tok.encode("л")[0]
        frame_seq = [blank, ids_q, ids_q, ids_a, ids_l, ids_l, blank, ids_l, ids_a, blank]

        logits = self._logits_from_ids([frame_seq], num_classes=blank + 1)
        out = ctc_greedy_decode(logits, [len(frame_seq)], blank, tok.decode)
        assert out == ["қалла"]

    def test_kazakh_all_9_cyrillic_letters_and_code_switch_roundtrip(self) -> None:
        tok = _CharMockTokenizer()
        blank = tok.vocab_size
        sample = "".join(KAZAKH_CYRILLIC_CHARS) + " " + "".join(KAZAKH_CYRILLIC_UPPER_CHARS)
        cs_text = "Біз Kubernetes-те әғқңөұүһі deploy!"

        def _expand_with_repeats_and_blanks(text: str) -> list[int]:
            out: list[int] = [blank]
            for tid in tok.encode(text):
                out.extend([tid, tid, blank])
            return out

        s1 = _expand_with_repeats_and_blanks(sample)
        s2 = _expand_with_repeats_and_blanks(cs_text)
        logits = self._logits_from_ids([s1, s2], num_classes=blank + 1)
        decoded = ctc_greedy_decode(logits, [len(s1), len(s2)], blank, tok.decode)
        assert decoded == [sample, cs_text]

    def test_empty_and_all_blank_inputs_and_validation(self) -> None:
        tok = _CharMockTokenizer()
        blank = tok.vocab_size
        assert ctc_greedy_decode([], [], blank, tok.decode) == []

        all_blanks = self._logits_from_ids([[blank, blank, blank]], num_classes=blank + 1)
        assert ctc_greedy_decode(all_blanks, [3], blank, tok.decode) == [""]
        assert ctc_greedy_decode(all_blanks, [0], blank, tok.decode) == [""]

        with pytest.raises(ValueError, match="Batch size mismatch"):
            ctc_greedy_decode(all_blanks, [3, 3], blank, tok.decode)
        with pytest.raises(ValueError, match="must be >= 0"):
            ctc_greedy_decode(all_blanks, [-1], blank, tok.decode)


# ---------------------------------------------------------------------------
# 4. Utterance CMI Weighting
# ---------------------------------------------------------------------------


class TestUtteranceCMIWeighting:
    def test_monolingual_vs_cmi_vs_cs_active_and_clamping(self) -> None:
        mono = AudioManifestEntry(
            id="m1",
            audio_path="a.wav",
            duration_s=2.0,
            text="Бүгін ауа райы тамаша",
            language="kk",
        )
        assert compute_entry_cmi_weight(mono, max_utterance_cmi_weight=3.0) == pytest.approx(1.0)

        cs_active_entry = AudioManifestEntry(
            id="cs1",
            audio_path="b.wav",
            duration_s=2.0,
            text="Бүгін ауа райы тамаша",
            language="kk",
            metadata={"cs_active": True},
        )
        w_active = compute_entry_cmi_weight(cs_active_entry, max_utterance_cmi_weight=3.0)
        assert 1.0 < w_active <= 3.0

        cmi_low = AudioManifestEntry(
            id="cmi1",
            audio_path="c.wav",
            duration_s=2.0,
            text="Сәлем",
            metadata={"cmi": 15.0},
        )
        cmi_high = AudioManifestEntry(
            id="cmi2",
            audio_path="d.wav",
            duration_s=2.0,
            text="Біз Kubernetes-те API-дан deploy жасаймыз",
            metadata={"cmi": 50.0},
        )
        w_low = compute_entry_cmi_weight(cmi_low, max_utterance_cmi_weight=3.0)
        w_high = compute_entry_cmi_weight(cmi_high, max_utterance_cmi_weight=3.0)
        assert 1.0 < w_low < w_high <= 3.0

        # Tight cap strictly clamps high-CMI hybrid utterances.
        w_clamped = compute_entry_cmi_weight(cmi_high, max_utterance_cmi_weight=1.5)
        assert w_clamped == pytest.approx(1.5)

        # Direct attribute `entry.cmi` / `entry.cs_active` supported too.
        attr_obj = types.SimpleNamespace(text="Сәлем", words=(), cmi=40.0, cs_active=True)
        w_attr = compute_entry_cmi_weight(attr_obj, max_utterance_cmi_weight=2.5)
        assert 1.5 < w_attr <= 2.5

        with pytest.raises(ValueError, match="max_utterance_cmi_weight"):
            compute_entry_cmi_weight(mono, max_utterance_cmi_weight=0.5)


# ---------------------------------------------------------------------------
# 5. QuraqStreamConfig & QuraqStreamModelRuntime (Loss, Save/Load, Streaming)
# ---------------------------------------------------------------------------


class TestQuraqStreamConfigAndRuntime:
    def test_config_roundtrip_and_validation(self) -> None:
        cfg = QuraqStreamConfig()
        assert cfg.base_model_repo == "nvidia/parakeet-tdt-0.6b-v3"
        assert cfg.vocab_size == 4096
        assert cfg.blank_id == 4096
        assert cfg.num_ctc_classes == 4097
        assert cfg.convert_bn_to_ln is True
        assert cfg.chunk_duration_s == pytest.approx(0.32)

        restored = QuraqStreamConfig.from_dict(cfg.to_dict())
        assert restored == cfg

        with pytest.raises(ValueError):
            QuraqStreamConfig(vocab_size=0)
        with pytest.raises(ValueError):
            QuraqStreamConfig(vocab_size=100, blank_id=101)
        with pytest.raises(ValueError):
            QuraqStreamConfig(chunk_duration_s=0.0)
        with pytest.raises(ValueError):
            QuraqStreamConfig(left_context_s=-0.1)

    def test_ctc_loss_float32_cmi_weighting_and_grad_flow(self) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()
        cfg = QuraqStreamConfig(vocab_size=tok.vocab_size, blank_id=tok.vocab_size, encoder_dim=8)
        enc = _TinyConformerEncoder(d_model=8, num_blocks=1)
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=enc,
            feature_extractor=_TinyFeatureExtractor(d_model=8),
            tokenizer=tok,
            torch_mod=mini_torch,
        )
        assert runtime.replaced_bn_count == 2  # 1 block BN + 1 final BN

        # Pass BF16 features to verify CTC loss casts logits strictly to float32.
        feats = _MiniTensor(
            [[[0.1 * (t + d) for d in range(8)] for t in range(10)] for _ in range(2)],
            dtype="bfloat16",
            requires_grad=True,
        )
        attn = _MiniTensor([[1] * 10, [1] * 8 + [0] * 2], dtype="long")
        logits, out_lens = runtime.forward_logits(feats, attention_mask=attn)
        assert logits.shape == (2, 10, tok.vocab_size + 1)
        assert out_lens.tolist() == [10, 8]

        t1 = tok.encode("Сәлем")
        t2 = tok.encode("әлем")
        targets = _MiniTensor(t1 + t2, dtype="long")
        target_lens = _MiniTensor([len(t1), len(t2)], dtype="long")
        weights = _MiniTensor([1.0, 2.5], dtype="float32")

        loss = runtime.compute_ctc_loss(
            logits,
            out_lens,
            targets,
            target_lens,
            utterance_weights=weights,
        )
        assert _MiniCTCLoss.last_init_kwargs == {
            "blank": tok.vocab_size,
            "reduction": "none",
            "zero_infinity": True,
        }
        assert _MiniCTCLoss.last_log_probs_dtype == "float32"
        assert math.isfinite(float(loss.item()))
        assert float(loss.item()) > 0.0

        loss.backward()
        assert runtime.ctc_head.weight.grad is not None
        assert runtime.encoder.in_proj.weight.grad is not None

    def test_save_and_from_pretrained_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()
        fe = _TinyFeatureExtractor(d_model=8)
        monkeypatch.setattr(
            st, "_lazy_import", lambda name: mini_st if name == "safetensors.torch" else mini_torch
        )

        cfg = QuraqStreamConfig(vocab_size=tok.vocab_size, blank_id=tok.vocab_size, encoder_dim=8)
        enc = _TinyConformerEncoder(d_model=8, num_blocks=2)
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=enc,
            feature_extractor=fe,
            tokenizer=tok,
            torch_mod=mini_torch,
        )

        # Mutate a weight so we verify exact weight preservation after reload.
        runtime.ctc_head.bias.data[0] = 0.777
        ckpt_dir = tmp_path / "stream_ckpt"
        saved_path = runtime.save_pretrained(ckpt_dir, atomic=True)
        assert saved_path == ckpt_dir
        assert (ckpt_dir / "quraq_stream_config.json").is_file()
        assert (ckpt_dir / "model.safetensors").is_file()
        assert (ckpt_dir / "encoder_config.json").is_file()
        assert (ckpt_dir / "preprocessor_config.json").is_file()
        assert (ckpt_dir / "spm.model").read_bytes() == b"mock-spm-proto-v1"

        reloaded = QuraqStreamModelRuntime.from_pretrained(
            ckpt_dir,
            device="cpu",
            encoder_factory=lambda c: _TinyConformerEncoder(
                d_model=c["hidden_size"], num_blocks=c["num_blocks"]
            ),
            feature_extractor_factory=lambda _p: _TinyFeatureExtractor(d_model=8),
            tokenizer_factory=lambda _p: tok,
            torch_mod=mini_torch,
        )
        assert reloaded.config == runtime.config
        assert reloaded.ctc_head.bias.data[0] == pytest.approx(0.777)

        sample_feats = _MiniTensor([[[0.2 * d for d in range(8)] for _ in range(4)]])
        logits_before, _ = runtime.forward_logits(sample_feats)
        logits_after, _ = reloaded.forward_logits(sample_feats)
        assert logits_before.shape == logits_after.shape
        assert _flatten_nested(logits_before.tolist()) == pytest.approx(
            _flatten_nested(logits_after.tolist())
        )

    def test_transcribe_batch_and_streaming_chunked_stats(self) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()
        cfg = QuraqStreamConfig(
            vocab_size=tok.vocab_size,
            blank_id=tok.vocab_size,
            encoder_dim=8,
            chunk_duration_s=0.32,
            left_context_s=0.64,
            right_context_s=0.16,
            sample_rate_hz=16000,
        )
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
            feature_extractor=_TinyFeatureExtractor(d_model=8, stride_samples=1280),
            tokenizer=tok,
            torch_mod=mini_torch,
        )

        # Force CTC head bias to emit Kazakh letter 'қ' deterministically.
        q_id = tok.encode("қ")[0]
        runtime.ctc_head.weight.data = [[0.0] * 8 for _ in range(cfg.num_ctc_classes)]
        runtime.ctc_head.bias.data = [-10.0] * cfg.num_ctc_classes
        runtime.ctc_head.bias.data[q_id] = 10.0

        # 1.28 s waveform -> 4 chunks of 0.32 s.
        wav = [0.1 * math.sin(i * 0.01) for i in range(int(1.28 * 16000))]
        batch_out = runtime.transcribe_batch([wav], sample_rate=16000)
        assert batch_out == ["қ"]

        transcript, stats = runtime.transcribe_streaming_chunked(
            wav, chunk_s=0.32, left_context_s=0.64, right_context_s=0.16
        )
        assert transcript == "қ"
        assert stats["num_chunks"] == pytest.approx(4.0)
        assert stats["audio_duration_s"] == pytest.approx(1.28)
        assert stats["mean_chunk_ms"] >= 0.0
        assert stats["p95_chunk_ms"] >= stats["mean_chunk_ms"] * 0.5
        assert stats["rtfx"] > 0.0

        # Empty waveform returns empty transcript and zeroed stats.
        empty_text, empty_stats = runtime.transcribe_streaming_chunked([])
        assert empty_text == ""
        assert empty_stats["num_chunks"] == 0.0
        assert empty_stats["rtfx"] == 0.0

    def test_spec_augment_masks_copy_without_mutating_input(self) -> None:
        feats = _MiniTensor([[[1.0 for _ in range(16)] for _ in range(25)]])
        aug = apply_spec_augment(
            feats,
            freq_mask_param=4,
            num_freq_masks=2,
            time_mask_param=4,
            num_time_masks=2,
            rng=random.Random(123),  # noqa: S311
        )
        # Original tensor untouched.
        assert all(v == 1.0 for v in _flatten_nested(feats.data))
        # Augmented tensor has masked zero elements.
        assert any(v == 0.0 for v in _flatten_nested(aug.data))


# ---------------------------------------------------------------------------
# 6. Trilingual SentencePiece Tokenizer Trainer (Kazakh 9-Letter Guarantee)
# ---------------------------------------------------------------------------


class TestTrilingualSPMTokenizer:
    def test_train_trilingual_spm_mock_verifies_all_kazakh_letters_and_vocab_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_kwargs: dict[str, Any] = {}

        class _MockSPMTrainer:
            @staticmethod
            def train(**kwargs: Any) -> None:
                captured_kwargs.update(kwargs)
                prefix = Path(kwargs["model_prefix"])
                prefix.with_suffix(".model").write_bytes(b"fake-spm")
                prefix.with_suffix(".vocab").write_text("<unk>\t0\n", encoding="utf-8")

        class _MockSPMProcessor:
            def __init__(self, model_file: str | None = None) -> None:
                self._pieces = [
                    "<unk>",
                    "<s>",
                    "</s>",
                    *list(TRILINGUAL_REQUIRED_CHARS),
                ]
                self._map = {p: idx for idx, p in enumerate(self._pieces)}
                if model_file is not None:
                    self.load(model_file)

            def load(self, path: str) -> None:
                assert Path(path).is_file()

            def get_piece_size(self) -> int:
                return len(self._pieces)

            def unk_id(self) -> int:
                return 0

            def id_to_piece(self, idx: int) -> str:
                return self._pieces[idx]

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                del out_type
                return [self._map.get(ch, 0) for ch in text]

            def decode(self, ids: Sequence[int]) -> str:
                return "".join(self._pieces[i] for i in ids)

        fake_spm = types.SimpleNamespace(
            SentencePieceTrainer=_MockSPMTrainer,
            SentencePieceProcessor=_MockSPMProcessor,
        )
        monkeypatch.setattr(
            st, "_lazy_import", lambda name: fake_spm if name == "sentencepiece" else None
        )

        out_dir = tmp_path / "tok"
        model_path = train_trilingual_spm_tokenizer(
            ["Сәлем әлем!", "Біз Kubernetes-те deploy жасаймыз", "Привет мир"],
            output_dir=out_dir,
            vocab_size=512,
            model_type="unigram",
        )
        assert model_path == out_dir / "spm.model"
        assert model_path.is_file()
        assert (out_dir / "spm.vocab").is_file()
        assert captured_kwargs["byte_fallback"] is True
        assert captured_kwargs["hard_vocab_limit"] is False
        for ch in (*KAZAKH_CYRILLIC_CHARS, *KAZAKH_CYRILLIC_UPPER_CHARS):
            assert ch in captured_kwargs["required_chars"]

        vocab_json = json.loads((out_dir / "quraq_stream_vocab.json").read_text(encoding="utf-8"))
        assert vocab_json["kazakh_cyrillic_verified"] is True
        assert vocab_json["blank_id"] == vocab_json["vocab_size"]
        assert vocab_json["id_to_piece"][str(vocab_json["blank_id"])] == "<blk>"

    def test_train_trilingual_spm_enforces_byte_fallback_vocab_floor(self, tmp_path: Path) -> None:
        expected_min = 3 + 256 + len(TRILINGUAL_REQUIRED_CHARS)
        assert expected_min == MIN_SPM_VOCAB_SIZE_BYTE_FALLBACK
        with pytest.raises(ValueError, match="vocab_size must be >="):
            train_trilingual_spm_tokenizer(
                ["Сәлем"],
                output_dir=tmp_path / "too_small",
                vocab_size=MIN_SPM_VOCAB_SIZE_BYTE_FALLBACK - 1,
            )

    def test_train_trilingual_spm_fails_closed_if_kazakh_letter_maps_to_unk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _BrokenTrainer:
            @staticmethod
            def train(**kwargs: Any) -> None:
                Path(kwargs["model_prefix"]).with_suffix(".model").write_bytes(b"broken")

        class _BrokenProcessor:
            def __init__(self, *, map_unk: bool) -> None:
                self._map_unk = map_unk

            def load(self, _path: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return 64

            def unk_id(self) -> int:
                return 0

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                del out_type
                if self._map_unk and text == "ә":
                    return [0]
                return [5]

            def decode(self, _ids: Sequence[int]) -> str:
                return "?"

        fake_spm_unk = types.SimpleNamespace(
            SentencePieceTrainer=_BrokenTrainer,
            SentencePieceProcessor=lambda: _BrokenProcessor(map_unk=True),
        )
        monkeypatch.setattr(st, "_lazy_import", lambda _n: fake_spm_unk)
        with pytest.raises(ValueError, match="invalid/UNK token IDs"):
            train_trilingual_spm_tokenizer(
                ["Сәлем"], output_dir=tmp_path / "bad_unk", vocab_size=512
            )

        fake_spm_decode = types.SimpleNamespace(
            SentencePieceTrainer=_BrokenTrainer,
            SentencePieceProcessor=lambda: _BrokenProcessor(map_unk=False),
        )
        monkeypatch.setattr(st, "_lazy_import", lambda _n: fake_spm_decode)
        with pytest.raises(ValueError, match="failed lossless roundtrip"):
            train_trilingual_spm_tokenizer(
                ["Сәлем"], output_dir=tmp_path / "bad_decode", vocab_size=512
            )

    @pytest.mark.skipif(_REAL_SPM is None, reason="sentencepiece not installed in local dev venv")
    def test_real_sentencepiece_preserves_all_9_kazakh_cyrillic_letters(
        self, tmp_path: Path
    ) -> None:
        assert _REAL_SPM is not None
        corpus = [
            "Сәлем, әлем! Ғарыш, қазақ, ң, өмір, ұлт, үміт, һ, іс.",
            "ӘҒҚҢӨҰҮҺІ Бүгін біз Kubernetes-те API-дан deploy жасаймыз.",
            "Привет мир, сегодня тестируем streaming ASR pipeline 2026.",
        ] * 25
        out_dir = tmp_path / "real_spm"
        model_path = train_trilingual_spm_tokenizer(
            corpus, output_dir=out_dir, vocab_size=512, model_type="unigram"
        )
        sp = _REAL_SPM.SentencePieceProcessor(model_file=str(model_path))
        for ch in (*KAZAKH_CYRILLIC_CHARS, *KAZAKH_CYRILLIC_UPPER_CHARS):
            ids = sp.encode(ch, out_type=int)
            assert ids and sp.unk_id() not in ids
            assert sp.decode(ids) == ch


# ---------------------------------------------------------------------------
# 7. StreamTrainConfig Validation, Clean-Room Gates & Training Loop Smoke Test
# ---------------------------------------------------------------------------


class TestStreamTrainConfigAndGates:
    def _make_cfg(self, tmp_path: Path, **overrides: Any) -> StreamTrainConfig:
        kwargs: dict[str, Any] = {
            "train_manifest": tmp_path / "train.jsonl",
            "output_dir": tmp_path / "out",
        }
        kwargs.update(overrides)
        return StreamTrainConfig(**kwargs)

    def test_valid_defaults_and_gates_accept_parakeet_and_clean_mix(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(
            tmp_path,
            base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
            data_mix_config=CLEAN_MIX_YAML,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        assert cfg.vocab_size == 4096
        assert cfg.convert_bn_to_ln is True
        report = validate_stream_training_gates(cfg)
        assert report is not None and report.passed is True

    @pytest.mark.parametrize(
        "field_name,bad_value",
        [
            ("vocab_size", 10),
            ("vocab_size", True),
            ("batch_size", 0),
            ("max_epochs", 0),
            ("max_steps", 0),
            ("grad_accum_steps", 0),
            ("learning_rate", 0.0),
            ("learning_rate", float("nan")),
            ("ctc_head_lr_scale", -1.0),
            ("weight_decay", -0.1),
            ("min_lr_ratio", 1.5),
            ("max_grad_norm", 0.0),
            ("freeze_encoder_steps", -1),
            ("max_utterance_cmi_weight", 0.9),
            ("chunk_duration_s", -0.1),
            ("num_workers", -1),
            ("resume_from", Path("../escape")),
            ("resume_from", Path("ckpt\x00bad")),
            ("policy_mode", "commercial_clean"),
        ],
    )
    def test_invalid_config_fields_rejected(
        self, tmp_path: Path, field_name: str, bad_value: Any
    ) -> None:
        with pytest.raises(ValueError):
            self._make_cfg(tmp_path, **{field_name: bad_value})

    def test_min_duration_ge_max_duration_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="min_audio_duration_s"):
            self._make_cfg(tmp_path, min_audio_duration_s=5.0, max_audio_duration_s=5.0)

    def test_clean_room_gate_rejects_sanctioned_model_and_aralas_manifest(
        self, tmp_path: Path
    ) -> None:
        # 1. Sanctioned base model blocked
        sanctioned_cfg = self._make_cfg(
            tmp_path,
            base_model_repo="ai-sage/GigaAM-Multilingual-v2",
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            require_non_sanctioned=True,
        )
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            train_quraq_stream(sanctioned_cfg)

        # 2. Non-commercial RD mix blocked under commercial_clean
        rd_cfg = self._make_cfg(
            tmp_path,
            base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
            data_mix_config=RD_MIX_YAML,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        with pytest.raises(TrainingGateError, match="does not match run policy_mode"):
            train_quraq_stream(rd_cfg)

        # 3. Manifest containing InflexionLab/Aralas rejected BEFORE touching GPU/DDP
        manifest_path = tmp_path / "aralas_train.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="bad-1",
                    audio_path="clip.wav",
                    duration_s=2.0,
                    text="Сәлем",
                    dataset="InflexionLab/Aralas",
                )
            ],
            manifest_path,
        )
        aralas_cfg = self._make_cfg(
            tmp_path,
            train_manifest=manifest_path,
            base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        with pytest.raises(TrainingGateError, match="ARALAS_COMMERCIAL_BLOCKED"):
            train_quraq_stream(aralas_cfg)

        # 4. Eval-only dataset (FLEURS) rejected in train manifest
        fleurs_manifest = tmp_path / "fleurs_train.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="eval-1",
                    audio_path="clip.wav",
                    duration_s=2.0,
                    text="Сәлем",
                    dataset="FLEURS",
                )
            ],
            fleurs_manifest,
        )
        fleurs_cfg = self._make_cfg(
            tmp_path,
            train_manifest=fleurs_manifest,
            base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        with pytest.raises(TrainingGateError, match="EVAL_ONLY_DATASET_IN_TRAIN"):
            train_quraq_stream(fleurs_cfg)

    def test_train_quraq_stream_end_to_end_freeze_warmup_augment_eval_and_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()

        # Prepare synthetic manifests + dummy wav files + spm file.
        audio_dir = tmp_path / "audio"
        audio_dir.mkdir()
        for name in ("u1.wav", "u2.wav", "v1.wav"):
            (audio_dir / name).write_bytes(b"RIFF")
        spm_file = tmp_path / "spm.model"
        spm_file.write_bytes(b"mock-spm-proto-v1")

        train_manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                    words=(WordSpan(text="Сәлем", start=0.0, end=0.9, lang="kk"),),
                ),
                AudioManifestEntry(
                    id="u2",
                    audio_path="u2.wav",
                    duration_s=1.2,
                    text="API-дан",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                    metadata={"cmi": 45.0, "cs_active": True},
                ),
            ],
            train_manifest,
        )
        val_manifest = tmp_path / "val.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="v1",
                    audio_path="v1.wav",
                    duration_s=1.0,
                    text="әлем",
                    dataset="FLEURS",
                )
            ],
            val_manifest,
        )

        # Lightweight fakes for numpy, soundfile, DataLoader, distributed, transformers, spm.
        class _MiniArray:
            def __init__(self, vals: list[Any]) -> None:
                self._vals = vals

            @property
            def shape(self) -> tuple[int, ...]:
                if self._vals and isinstance(self._vals[0], list):
                    return (len(self._vals), len(self._vals[0]))
                return (len(self._vals),)

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                if isinstance(idx, tuple):
                    return _MiniArray([row[idx[1]] for row in self._vals])
                return self._vals[idx]

            def mean(self, axis: int = 1) -> _MiniArray:
                del axis
                return _MiniArray([sum(r) / len(r) for r in self._vals])

            def astype(self, _dt: Any, copy: bool = False) -> _MiniArray:
                del copy
                return self

        fake_np = types.SimpleNamespace(
            float32=float,
            random=types.SimpleNamespace(seed=lambda _s: None),
            zeros=lambda n, dtype=float: _MiniArray([0.0] * n),
            nan_to_num=lambda a, **_kw: a,
            pad=lambda a, pw, mode="constant": _MiniArray(a._vals + [0.0] * pw[1]),
        )

        class _FakeSoundFile:
            def __init__(self, _path: str, mode: str = "r") -> None:
                del mode
                self.samplerate = 16000

            def __enter__(self) -> _FakeSoundFile:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def __len__(self) -> int:
                return 16000

            def seek(self, _pos: int) -> None:
                pass

            def read(self, frames: int = 16000, **_kw: Any) -> _MiniArray:
                return _MiniArray([[0.05] for _ in range(min(frames, 16000))])

        class _FakeDataLoader:
            def __init__(
                self, dataset: Any, batch_size: int = 1, collate_fn: Any = None, **_kw: Any
            ) -> None:
                self._items = [dataset[i] for i in range(len(dataset))]
                self._bs = batch_size
                self._collate = collate_fn

            def __len__(self) -> int:
                return math.ceil(len(self._items) / self._bs)

            def __iter__(self) -> Iterator[Any]:
                for i in range(0, len(self._items), self._bs):
                    yield self._collate(self._items[i : i + self._bs])

        class _FakeSPMProc:
            def load(self, _path: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return tok.vocab_size

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                return tok.encode(text, out_type=out_type)

            def decode(self, ids: Sequence[int]) -> str:
                return tok.decode(ids)

        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
            "torch.utils.data": types.SimpleNamespace(DataLoader=_FakeDataLoader),
            "torch.utils.data.distributed": types.SimpleNamespace(),
            "numpy": fake_np,
            "soundfile": types.SimpleNamespace(SoundFile=_FakeSoundFile),
            "safetensors.torch": mini_st,
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_FakeSPMProc),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        # Patch from_base_model / from_pretrained to construct tiny encoder cleanly.
        orig_from_pretrained = QuraqStreamModelRuntime.from_pretrained

        def _fake_from_base(
            cls: type[QuraqStreamModelRuntime],
            stream_cfg: QuraqStreamConfig,
            *,
            spm_model_path: Path | None = None,
            device: Any = "cpu",
            dtype: Any = None,
            local_files_only: bool = False,
        ) -> QuraqStreamModelRuntime:
            del local_files_only
            return cls(
                config=stream_cfg,
                encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                feature_extractor=_TinyFeatureExtractor(d_model=8, stride_samples=1600),
                tokenizer=tok,
                spm_model_path=spm_model_path,
                device=device,
                dtype=dtype,
                torch_mod=mini_torch,
            )

        def _fake_from_pretrained(
            cls: type[QuraqStreamModelRuntime],
            ckpt_dir: Path | str,
            *,
            device: Any = "cpu",
            dtype: Any = None,
            **_kw: Any,
        ) -> QuraqStreamModelRuntime:
            return orig_from_pretrained(
                ckpt_dir,
                device=device,
                dtype=dtype,
                encoder_factory=lambda c: _TinyConformerEncoder(
                    d_model=c["hidden_size"], num_blocks=c["num_blocks"]
                ),
                feature_extractor_factory=lambda _p: _TinyFeatureExtractor(
                    d_model=8, stride_samples=1600
                ),
                tokenizer_factory=lambda _p: tok,
                torch_mod=mini_torch,
            )

        monkeypatch.setattr(
            QuraqStreamModelRuntime, "from_base_model", classmethod(_fake_from_base)
        )
        monkeypatch.setattr(
            QuraqStreamModelRuntime, "from_pretrained", classmethod(_fake_from_pretrained)
        )

        augment_calls = 0

        def _augment(wav: Any, sr: int) -> Any:
            nonlocal augment_calls
            assert sr == 16000
            augment_calls += 1
            return wav

        out_dir = tmp_path / "run1"
        cfg = StreamTrainConfig(
            train_manifest=train_manifest,
            val_manifest=val_manifest,
            output_dir=out_dir,
            audio_root=audio_dir,
            val_audio_root=audio_dir,
            spm_model_path=spm_file,
            vocab_size=tok.vocab_size,
            max_epochs=2,
            batch_size=2,
            freeze_encoder_steps=1,
            warmup_steps=1,
            log_every_steps=1,
            eval_every_steps=1,
            save_every_steps=2,
            num_workers=0,
        )
        summary = train_quraq_stream(cfg, augment_fn=_augment)
        assert summary["global_steps"] == 2
        assert summary["epochs_completed"] == 2
        assert summary["replaced_bn_count"] == 2
        assert summary["best_checkpoint_dir"] == str(out_dir / "best")
        assert (out_dir / "best" / "model.safetensors").is_file()
        assert (out_dir / "final" / "model.safetensors").is_file()
        assert augment_calls == 4  # 2 samples * 2 epochs

        metric_rows = [
            json.loads(line)
            for line in (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        step_events = [r for r in metric_rows if r["event"] == "train_step"]
        assert step_events[0]["encoder_frozen"] is True
        assert step_events[1]["encoder_frozen"] is False
        assert any(r["event"] == "eval" for r in metric_rows)
        assert metric_rows[-1]["event"] == "run_complete"

        # Continual training via resume_from loads saved checkpoint cleanly.
        out_dir2 = tmp_path / "run2"
        resume_cfg = StreamTrainConfig(
            train_manifest=train_manifest,
            output_dir=out_dir2,
            audio_root=audio_dir,
            resume_from=out_dir / "final",
            vocab_size=tok.vocab_size,
            max_epochs=1,
            batch_size=2,
            num_workers=0,
        )
        summary2 = train_quraq_stream(resume_cfg)
        assert summary2["global_steps"] == 1
        assert (out_dir2 / "final" / "model.safetensors").is_file()


# ---------------------------------------------------------------------------
# 8. Dedicated regression tests
# ---------------------------------------------------------------------------


class _UnpicklableSWIGProc:
    """Simulates a non-picklable SWIG SentencePieceProcessor inside a DataLoader worker."""

    def __init__(self, tok: _CharMockTokenizer) -> None:
        self._tok = tok

    def __reduce__(self) -> Any:
        raise TypeError("cannot pickle SWIG SentencePieceProcessor")

    def load(self, _path: str) -> None:
        pass

    def encode(self, text: str, out_type: Any = int) -> list[int]:
        return self._tok.encode(text, out_type=out_type)


class _SubsamplingEncoder(_MiniModule):
    """Encoder returning hidden states without output mask, exposing subsampling length helper."""

    def __init__(self, d_model: int = 8) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=d_model)
        self.proj = _MiniLinear(d_model, d_model)
        self.subsampling_called = False

    def _get_subsampling_output_length(self, input_lengths: _MiniTensor) -> _MiniTensor:
        self.subsampling_called = True
        # Deliberately return a value larger than enc_len for sample 0 to verify clamping.
        return _MiniTensor([len_v + 5 for len_v in input_lengths.tolist()], dtype="long")

    def forward(self, input_features: _MiniTensor) -> _MiniTensor:
        # Halve sequence length to simulate temporal subsampling.
        sub = [seq[::2] for seq in input_features.data]
        return self.proj(_MiniTensor(sub, dtype=input_features.dtype, device=input_features.device))


class _FrameIndexFeatureExtractor:
    """Encodes the sample index of each 80 ms frame directly into feature slot 0."""

    def __init__(self, d_model: int = 8, samples_per_frame: int = 1280) -> None:
        self.d_model = d_model
        self.samples_per_frame = samples_per_frame

    def __call__(
        self,
        waveforms: Sequence[Any],
        sampling_rate: int = 16000,
        padding: bool = True,
        return_attention_mask: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        del sampling_rate, padding, return_tensors
        seqs: list[list[list[float]]] = []
        masks: list[list[int]] = []
        for wav in waveforms:
            n_frames = max(1, int(round(len(wav) / float(self.samples_per_frame))))
            frames: list[list[float]] = []
            for f in range(n_frames):
                sample_val = float(wav[min(len(wav) - 1, f * self.samples_per_frame)])
                frames.append([sample_val] + [0.0] * (self.d_model - 1))
            seqs.append(frames)
            masks.append([1] * n_frames)
        out: dict[str, Any] = {"input_features": _MiniTensor(seqs, dtype="float32")}
        if return_attention_mask:
            out["attention_mask"] = _MiniTensor(masks, dtype="long")
        return out


class _DirectTokenEncoder(_MiniModule):
    """Maps feature[0] (an encoded token ID) straight to one-hot logits via identity head."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=num_classes)
        self.num_classes = num_classes
        self.dummy_param = _MiniParameter([1.0])

    def forward(
        self,
        input_features: _MiniTensor,
        attention_mask: _MiniTensor | None = None,
        output_attention_mask: bool = True,
    ) -> Any:
        out: list[list[list[float]]] = []
        for seq in input_features.data:
            frames: list[list[float]] = []
            for vec in seq:
                tid = int(round(vec[0]))
                row = [-5.0] * self.num_classes
                row[max(0, min(self.num_classes - 1, tid))] = 10.0
                frames.append(row)
            out.append(frames)
        hidden = _MiniTensor(out, dtype="float32")
        if output_attention_mask:
            return types.SimpleNamespace(last_hidden_state=hidden, attention_mask=attention_mask)
        return hidden


class _IdentityHead(_MiniModule):
    def forward(self, x: _MiniTensor) -> _MiniTensor:
        return x


class TestStreamTrainerRegressions:
    def test_critical_1_stream_ctc_collator_is_picklable_for_spawn_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tok = _CharMockTokenizer()
        spm_path = tmp_path / "spm.model"
        spm_path.write_bytes(b"fake-spm-model")

        collator = _StreamCTCCollator(
            feature_extractor=_TinyFeatureExtractor(d_model=8),
            spm_model_path=spm_path,
            audio_root=tmp_path,
            sample_rate_hz=16000,
            is_train=True,
            utterance_cmi_weighting=True,
            max_utterance_cmi_weight=3.0,
        )

        # 1. Picklable before worker initialization.
        blob_before = pickle.dumps(collator)
        restored_before = pickle.loads(blob_before)  # noqa: S301
        assert restored_before._spm_model_path == spm_path
        assert restored_before._sp_processor is None

        # 2. Lazily initialize an unpicklable SWIG-like processor, then verify pickle STILL works!
        fake_spm = types.SimpleNamespace(SentencePieceProcessor=lambda: _UnpicklableSWIGProc(tok))
        monkeypatch.setattr(
            st, "_lazy_import", lambda name: fake_spm if name == "sentencepiece" else None
        )
        assert collator._encode_text("Сәлем") == tok.encode("Сәлем")
        assert isinstance(collator._sp_processor, _UnpicklableSWIGProc)

        blob_after = pickle.dumps(collator)
        restored_after = pickle.loads(blob_after)  # noqa: S301
        assert restored_after._sp_processor is None
        assert restored_after._encode_text("әлем") == tok.encode("әлем")

    def test_critical_2_runtime_and_trainer_reject_vocab_and_blank_mismatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()

        # Tokenizer vocab_size != config.vocab_size
        bad_vocab_cfg = QuraqStreamConfig(
            vocab_size=tok.vocab_size + 5,
            blank_id=tok.vocab_size + 5,
            encoder_dim=8,
        )
        with pytest.raises(ValueError, match="does not match config.vocab_size"):
            QuraqStreamModelRuntime(
                config=bad_vocab_cfg,
                encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                tokenizer=tok,
                torch_mod=mini_torch,
            )

        # config.blank_id != tokenizer vocab_size
        bad_blank_cfg = QuraqStreamConfig(
            vocab_size=tok.vocab_size,
            blank_id=0,
            encoder_dim=8,
        )
        with pytest.raises(ValueError, match="must equal tokenizer vocab size"):
            QuraqStreamModelRuntime(
                config=bad_blank_cfg,
                encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                tokenizer=tok,
                torch_mod=mini_torch,
            )

        # train_quraq_stream rejects user-supplied spm.model with mismatched piece size.
        audio_dir = tmp_path / "audio"
        audio_dir.mkdir()
        (audio_dir / "u1.wav").write_bytes(b"RIFF")
        spm_path = tmp_path / "mismatch.model"
        spm_path.write_bytes(b"fake")
        manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                )
            ],
            manifest,
        )

        class _MismatchSPM:
            def load(self, _p: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return 512

        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
            "torch.utils.data": types.SimpleNamespace(),
            "torch.utils.data.distributed": types.SimpleNamespace(),
            "numpy": types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None)),
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_MismatchSPM),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        cfg = StreamTrainConfig(
            train_manifest=manifest,
            output_dir=tmp_path / "out_mismatch",
            audio_root=audio_dir,
            spm_model_path=spm_path,
            vocab_size=1024,
            num_workers=0,
        )
        with pytest.raises(ValueError, match="does not match config.vocab_size=1024"):
            train_quraq_stream(cfg)

    def test_high_1_and_low_3_ddp_world_size_2_frozen_encoder_zero_grad_and_nonfinite_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()

        audio_dir = tmp_path / "audio"
        audio_dir.mkdir()
        for name in ("u1.wav", "u2.wav"):
            (audio_dir / name).write_bytes(b"RIFF")
        spm_file = tmp_path / "spm.model"
        spm_file.write_bytes(b"mock-spm")

        train_manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                ),
                AudioManifestEntry(
                    id="u2",
                    audio_path="u2.wav",
                    duration_s=1.0,
                    text="әлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                ),
            ],
            train_manifest,
        )

        # Fake DDP wrapper that simulates PyTorch find_unused_parameters=True injecting
        # zero-tensor grads onto all encoder params during backward()!
        created_runtime: list[QuraqStreamModelRuntime] = []
        encoder_snapshots: list[dict[str, Any]] = []
        head_snapshots: list[dict[str, Any]] = []
        step_counter = {"calls": 0}
        inject_remote_nonfinite = {"active": False}

        class _FakeDDP:
            def __init__(self, module: Any, **kwargs: Any) -> None:
                self.module = module
                self.kwargs = kwargs

            def train(self, mode: bool = True) -> _FakeDDP:
                self.module.train(mode)
                return self

            def eval(self) -> _FakeDDP:
                self.module.eval()
                return self

            def no_sync(self) -> Any:
                return contextlib.nullcontext()

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                logits, lens = self.module(*args, **kwargs)
                if kwargs.get("freeze_encoder", False):
                    # Inject zero-tensor grads onto every encoder param to simulate DDP unused hook.
                    for p in self.module.encoder.parameters():
                        p.grad = _MiniTensor(_map_nested(p.data, lambda _: 0.0), dtype=p.dtype)
                return logits, lens

        mini_torch.nn.parallel = types.SimpleNamespace(DistributedDataParallel=_FakeDDP)

        orig_step = _MiniAdamW.step

        def _spy_step(self_opt: _MiniAdamW) -> None:
            orig_step(self_opt)
            step_counter["calls"] += 1
            rt = created_runtime[0]
            encoder_snapshots.append(
                {k: _deep_copy_nested(v.data) for k, v in rt.encoder.named_parameters()}
            )
            head_snapshots.append(
                {k: _deep_copy_nested(v.data) for k, v in rt.ctc_head.named_parameters()}
            )

        monkeypatch.setattr(_MiniAdamW, "step", _spy_step)

        class _FakeDist:
            ReduceOp = types.SimpleNamespace(SUM="SUM")
            initialized = False
            destroyed = False

            @classmethod
            def is_initialized(cls) -> bool:
                return cls.initialized

            @classmethod
            def init_process_group(cls, backend: str = "gloo") -> None:
                del backend
                cls.initialized = True

            @classmethod
            def destroy_process_group(cls) -> None:
                cls.destroyed = True
                cls.initialized = False

            @classmethod
            def barrier(cls) -> None:
                pass

            @classmethod
            def all_reduce(cls, tensor: _MiniTensor, op: Any = None) -> None:
                del op
                if inject_remote_nonfinite["active"] and tensor.dtype == "int64":
                    tensor.data = [1]  # Simulate remote rank reporting non-finite gradient!

        class _FakeDistributedSampler:
            def __init__(self, dataset: Any, **_kw: Any) -> None:
                self._n = len(dataset)

            def set_epoch(self, _epoch: int) -> None:
                pass

        class _MiniArray:
            def __init__(self, vals: list[Any]) -> None:
                self._vals = vals

            @property
            def shape(self) -> tuple[int, ...]:
                if self._vals and isinstance(self._vals[0], list):
                    return (len(self._vals), len(self._vals[0]))
                return (len(self._vals),)

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                if isinstance(idx, tuple):
                    return _MiniArray([row[idx[1]] for row in self._vals])
                return self._vals[idx]

            def astype(self, _dt: Any, copy: bool = False) -> _MiniArray:
                del copy
                return self

        class _FakeSoundFile:
            def __init__(self, _path: str, mode: str = "r") -> None:
                del mode
                self.samplerate = 16000

            def __enter__(self) -> _FakeSoundFile:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def __len__(self) -> int:
                return 16000

            def seek(self, _pos: int) -> None:
                pass

            def read(self, frames: int = 16000, **_kw: Any) -> _MiniArray:
                return _MiniArray([[0.05] for _ in range(min(frames, 16000))])

        class _FakeDataLoader:
            def __init__(
                self, dataset: Any, batch_size: int = 1, collate_fn: Any = None, **_kw: Any
            ) -> None:
                self._items = [dataset[i] for i in range(len(dataset))]
                self._bs = batch_size
                self._collate = collate_fn

            def __len__(self) -> int:
                return math.ceil(len(self._items) / self._bs)

            def __iter__(self) -> Iterator[Any]:
                for i in range(0, len(self._items), self._bs):
                    yield self._collate(self._items[i : i + self._bs])

        class _FakeSPMProc:
            def load(self, _path: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return tok.vocab_size

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                return tok.encode(text, out_type=out_type)

        fake_np = types.SimpleNamespace(
            float32=float,
            random=types.SimpleNamespace(seed=lambda _s: None),
            zeros=lambda n, dtype=float: _MiniArray([0.0] * n),
            nan_to_num=lambda a, **_kw: a,
            pad=lambda a, pw, mode="constant": _MiniArray(a._vals + [0.0] * pw[1]),
        )
        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": _FakeDist,
            "torch.utils.data": types.SimpleNamespace(DataLoader=_FakeDataLoader),
            "torch.utils.data.distributed": types.SimpleNamespace(
                DistributedSampler=_FakeDistributedSampler
            ),
            "numpy": fake_np,
            "soundfile": types.SimpleNamespace(SoundFile=_FakeSoundFile),
            "safetensors.torch": mini_st,
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_FakeSPMProc),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "2")

        initial_enc_state: dict[str, Any] = {}
        initial_head_state: dict[str, Any] = {}

        def _fake_from_base(
            cls: type[QuraqStreamModelRuntime],
            stream_cfg: QuraqStreamConfig,
            *,
            spm_model_path: Path | None = None,
            device: Any = "cpu",
            dtype: Any = None,
            local_files_only: bool = False,
        ) -> QuraqStreamModelRuntime:
            del local_files_only
            rt = cls(
                config=stream_cfg,
                encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                feature_extractor=_TinyFeatureExtractor(d_model=8, stride_samples=1600),
                tokenizer=tok,
                spm_model_path=spm_model_path,
                device=device,
                dtype=dtype,
                torch_mod=mini_torch,
            )
            created_runtime.clear()
            created_runtime.append(rt)
            initial_enc_state.clear()
            initial_enc_state.update(
                {k: _deep_copy_nested(v.data) for k, v in rt.encoder.named_parameters()}
            )
            initial_head_state.clear()
            initial_head_state.update(
                {k: _deep_copy_nested(v.data) for k, v in rt.ctc_head.named_parameters()}
            )
            return rt

        monkeypatch.setattr(
            QuraqStreamModelRuntime, "from_base_model", classmethod(_fake_from_base)
        )

        # Case A: Frozen encoder on step 1 (with non-zero weight_decay=0.1 and DDP zero-grad
        # injection) stays BITWISE unchanged while ctc_head updates; step 2 unfreezes encoder!
        cfg = StreamTrainConfig(
            train_manifest=train_manifest,
            output_dir=tmp_path / "ddp_run",
            audio_root=audio_dir,
            spm_model_path=spm_file,
            vocab_size=tok.vocab_size,
            max_epochs=2,
            batch_size=2,
            weight_decay=0.1,
            freeze_encoder_steps=1,
            warmup_steps=0,
            num_workers=0,
        )
        res = train_quraq_stream(cfg)
        assert res["world_size"] == 2
        assert res["global_steps"] == 2
        assert _FakeDist.destroyed is True
        # Step 1 (frozen): encoder bitwise identical despite DDP zero-grads + weight_decay=0.1!
        assert encoder_snapshots[0] == initial_enc_state
        # Step 1 (frozen): CTC head updated.
        assert head_snapshots[0] != initial_head_state
        # Step 2 (unfrozen): encoder updated!
        assert encoder_snapshots[1] != initial_enc_state

        # Case B: world_size=2 remote non-finite grad via all_reduce skips step cleanly!
        inject_remote_nonfinite["active"] = True
        step_counter["calls"] = 0
        res_skip = train_quraq_stream(
            StreamTrainConfig(
                train_manifest=train_manifest,
                output_dir=tmp_path / "ddp_skip",
                audio_root=audio_dir,
                spm_model_path=spm_file,
                vocab_size=tok.vocab_size,
                max_epochs=1,
                batch_size=2,
                num_workers=0,
            )
        )
        assert res_skip["skipped_steps"] == 1
        assert res_skip["global_steps"] == 0
        assert step_counter["calls"] == 0

    def test_high_2_resume_from_enforces_sanctions_gate_and_supports_spm_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Checkpoint trained from sanctioned GigaAM MUST be blocked even if config
        # specifies a clean base_model_repo!
        bad_ckpt = tmp_path / "sanctioned_ckpt"
        bad_ckpt.mkdir()
        bad_cfg = QuraqStreamConfig(
            base_model_repo="ai-sage/GigaAM-Multilingual-v2",
            vocab_size=512,
            blank_id=512,
            encoder_dim=8,
        )
        (bad_ckpt / "quraq_stream_config.json").write_text(
            json.dumps(bad_cfg.to_dict()), encoding="utf-8"
        )
        (bad_ckpt / "model.safetensors").write_text("{}", encoding="utf-8")

        manifest = tmp_path / "train.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                )
            ],
            manifest,
        )
        cfg_bad_resume = StreamTrainConfig(
            train_manifest=manifest,
            output_dir=tmp_path / "out_bad",
            base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
            resume_from=bad_ckpt,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            require_non_sanctioned=True,
        )
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            validate_stream_training_gates(cfg_bad_resume)
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            train_quraq_stream(cfg_bad_resume)

        # 2. Resume checkpoint missing spm.model falls back cleanly to config.spm_model_path
        # and logs runtime.config.base_model_repo in run_complete.
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()

        class _FakeSPMProc:
            def load(self, _p: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return tok.vocab_size

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                return tok.encode(text, out_type=out_type)

            def decode(self, ids: Sequence[int]) -> str:
                return tok.decode(ids)

        audio_dir = tmp_path / "audio_fb"
        audio_dir.mkdir()
        (audio_dir / "u1.wav").write_bytes(b"RIFF")
        fallback_spm = tmp_path / "fallback_spm.model"
        fallback_spm.write_bytes(b"fallback-spm")

        class _MiniArr:
            def __init__(self, vals: list[Any]) -> None:
                self._vals = vals

            @property
            def shape(self) -> tuple[int, ...]:
                return (
                    (len(self._vals), len(self._vals[0]))
                    if self._vals and isinstance(self._vals[0], list)
                    else (len(self._vals),)
                )

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                return (
                    _MiniArr([r[idx[1]] for r in self._vals])
                    if isinstance(idx, tuple)
                    else self._vals[idx]
                )

            def astype(self, _dt: Any, copy: bool = False) -> _MiniArr:
                del copy
                return self

        class _FakeSF:
            def __init__(self, _p: str, mode: str = "r") -> None:
                del mode
                self.samplerate = 16000

            def __enter__(self) -> _FakeSF:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def __len__(self) -> int:
                return 16000

            def seek(self, _pos: int) -> None:
                pass

            def read(self, frames: int = 16000, **_kw: Any) -> _MiniArr:
                return _MiniArr([[0.05] for _ in range(min(frames, 16000))])

        class _FakeDL:
            def __init__(
                self, ds: Any, batch_size: int = 1, collate_fn: Any = None, **_kw: Any
            ) -> None:
                self._items = [ds[i] for i in range(len(ds))]
                self._bs = batch_size
                self._collate = collate_fn

            def __len__(self) -> int:
                return math.ceil(len(self._items) / self._bs)

            def __iter__(self) -> Iterator[Any]:
                for i in range(0, len(self._items), self._bs):
                    yield self._collate(self._items[i : i + self._bs])

        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
            "torch.utils.data": types.SimpleNamespace(DataLoader=_FakeDL),
            "torch.utils.data.distributed": types.SimpleNamespace(),
            "numpy": types.SimpleNamespace(
                float32=float,
                random=types.SimpleNamespace(seed=lambda _s: None),
                zeros=lambda n, dtype=float: _MiniArr([0.0] * n),
                nan_to_num=lambda a, **_kw: a,
                pad=lambda a, pw, mode="constant": _MiniArr(a._vals + [0.0] * pw[1]),
            ),
            "soundfile": types.SimpleNamespace(SoundFile=_FakeSF),
            "safetensors.torch": mini_st,
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_FakeSPMProc),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        # Save a clean checkpoint and remove its spm.model to test fallback.
        clean_ckpt = tmp_path / "clean_no_spm_ckpt"
        clean_rt = QuraqStreamModelRuntime(
            config=QuraqStreamConfig(
                base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
                vocab_size=tok.vocab_size,
                blank_id=tok.vocab_size,
                encoder_dim=8,
            ),
            encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
            feature_extractor=_TinyFeatureExtractor(d_model=8),
            tokenizer=tok,
            torch_mod=mini_torch,
        )
        clean_rt.save_pretrained(clean_ckpt, atomic=True)
        (clean_ckpt / "spm.model").unlink()

        orig_from_pretrained = QuraqStreamModelRuntime.from_pretrained
        monkeypatch.setattr(
            QuraqStreamModelRuntime,
            "from_pretrained",
            classmethod(
                lambda cls, ckpt, device="cpu", dtype=None, **_kw: orig_from_pretrained(
                    ckpt,
                    device=device,
                    dtype=dtype,
                    encoder_factory=lambda c: _TinyConformerEncoder(
                        d_model=c["hidden_size"], num_blocks=c["num_blocks"]
                    ),
                    feature_extractor_factory=lambda _p: _TinyFeatureExtractor(d_model=8),
                    torch_mod=mini_torch,
                )
            ),
        )

        out_fb = tmp_path / "out_fb"
        res_fb = train_quraq_stream(
            StreamTrainConfig(
                train_manifest=manifest,
                output_dir=out_fb,
                audio_root=audio_dir,
                base_model_repo="nvidia/canary-1b-v2",  # differs from checkpoint's Parakeet
                resume_from=clean_ckpt,
                spm_model_path=fallback_spm,
                vocab_size=tok.vocab_size,
                max_epochs=1,
                batch_size=1,
                num_workers=0,
            )
        )
        assert res_fb["spm_model_path"] == str(fallback_spm)
        rows = [
            json.loads(line)
            for line in (out_fb / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        # Must log the checkpoint's true base_model_repo, not the stale config default!
        assert rows[-1]["base_model_repo"] == "nvidia/parakeet-tdt-0.6b-v3"

    def test_high_3_streaming_chunked_multi_token_zero_boundary_duplication(self) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()
        blank = tok.vocab_size
        target_text = "Сәлем, әлем!"
        # Build non-constant 24-frame sequence (1.92 s @ 12.5 Hz = 6 chunks of 0.32 s),
        # with blanks separating tokens so any frame duplication would visibly duplicate letters!
        frame_tokens: list[int] = []
        for tid in tok.encode(target_text):
            frame_tokens.extend([tid, blank])
        assert len(frame_tokens) == 24

        samples_per_frame = 1280  # 16000 Hz / 12.5 Hz
        waveform: list[float] = []
        for tid in frame_tokens:
            waveform.extend([float(tid)] * samples_per_frame)

        cfg = QuraqStreamConfig(
            vocab_size=tok.vocab_size,
            blank_id=blank,
            convert_bn_to_ln=False,
            chunk_duration_s=0.32,
            left_context_s=0.32,
            right_context_s=0.16,
            sample_rate_hz=16000,
            encoder_frame_rate_hz=12.5,
            encoder_dim=blank + 1,
        )
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_DirectTokenEncoder(num_classes=blank + 1),
            ctc_head=_IdentityHead(),
            feature_extractor=_FrameIndexFeatureExtractor(
                d_model=8, samples_per_frame=samples_per_frame
            ),
            tokenizer=tok,
            torch_mod=mini_torch,
        )

        transcript, stats = runtime.transcribe_streaming_chunked(
            waveform, chunk_s=0.32, left_context_s=0.32, right_context_s=0.16
        )
        assert transcript == target_text
        assert stats["num_chunks"] == pytest.approx(6.0)
        assert stats["rtfx"] > 0.0

    def test_medium_1_ctc_loss_contiguous_device_and_subsampling_length_clamping(self) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()
        enc = _SubsamplingEncoder(d_model=8)
        cfg = QuraqStreamConfig(
            vocab_size=tok.vocab_size,
            blank_id=tok.vocab_size,
            convert_bn_to_ln=False,
            encoder_dim=8,
        )
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=enc,
            tokenizer=tok,
            torch_mod=mini_torch,
        )

        feats = _MiniTensor([[[0.1 * d for d in range(8)] for _ in range(10)]])
        attn = _MiniTensor([[1] * 8 + [0] * 2], dtype="long")
        logits, out_lens = runtime.forward_logits(feats, attention_mask=attn)
        assert enc.subsampling_called is True
        # Subsampling halved 10 -> 5, so 8+5=13 MUST be clamped to enc_len=5!
        assert out_lens.tolist() == [5]

        # Verify contiguous log_probs and device alignment when logits are on cuda:0.
        logits_cuda = logits.to(device=_MiniDevice("cuda:0"))
        targets = _MiniTensor(tok.encode("Сә"), dtype="long", device=_MiniDevice("cpu"))
        target_lens = _MiniTensor([2], dtype="long", device=_MiniDevice("cpu"))
        loss = runtime.compute_ctc_loss(logits_cuda, out_lens, targets, target_lens)
        assert math.isfinite(float(loss.item()))
        assert _MiniCTCLoss.last_log_probs_contiguous is True
        assert _MiniCTCLoss.last_devices == ("cuda:0", "cuda:0", "cuda:0", "cuda:0")

    def test_medium_2_nan_val_loss_does_not_poison_best_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()

        audio_dir = tmp_path / "audio_nan"
        audio_dir.mkdir()
        (audio_dir / "u1.wav").write_bytes(b"RIFF")
        (audio_dir / "v1.wav").write_bytes(b"RIFF")
        spm_file = tmp_path / "spm.model"
        spm_file.write_bytes(b"spm")

        train_m = tmp_path / "train.jsonl"
        val_m = tmp_path / "val.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                )
            ],
            train_m,
        )
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="v1",
                    audio_path="v1.wav",
                    duration_s=1.0,
                    text="әлем",
                    dataset="FLEURS",
                )
            ],
            val_m,
        )

        class _FakeSPMProc:
            def load(self, _p: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return tok.vocab_size

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                return tok.encode(text, out_type=out_type)

        class _MiniArr:
            def __init__(self, vals: list[Any]) -> None:
                self._vals = vals

            @property
            def shape(self) -> tuple[int, ...]:
                return (
                    (len(self._vals), 1)
                    if self._vals and isinstance(self._vals[0], list)
                    else (len(self._vals),)
                )

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                return (
                    _MiniArr([r[idx[1]] for r in self._vals])
                    if isinstance(idx, tuple)
                    else self._vals[idx]
                )

            def astype(self, _dt: Any, copy: bool = False) -> _MiniArr:
                del copy
                return self

        class _FakeSF:
            def __init__(self, _p: str, mode: str = "r") -> None:
                del mode
                self.samplerate = 16000

            def __enter__(self) -> _FakeSF:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def __len__(self) -> int:
                return 16000

            def seek(self, _pos: int) -> None:
                pass

            def read(self, frames: int = 16000, **_kw: Any) -> _MiniArr:
                return _MiniArr([[0.05] for _ in range(min(frames, 16000))])

        class _FakeDL:
            def __init__(
                self, ds: Any, batch_size: int = 1, collate_fn: Any = None, **_kw: Any
            ) -> None:
                self._items = [ds[i] for i in range(len(ds))]
                self._bs = batch_size
                self._collate = collate_fn

            def __len__(self) -> int:
                return math.ceil(len(self._items) / self._bs)

            def __iter__(self) -> Iterator[Any]:
                for i in range(0, len(self._items), self._bs):
                    yield self._collate(self._items[i : i + self._bs])

        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
            "torch.utils.data": types.SimpleNamespace(DataLoader=_FakeDL),
            "torch.utils.data.distributed": types.SimpleNamespace(),
            "numpy": types.SimpleNamespace(
                float32=float,
                random=types.SimpleNamespace(seed=lambda _s: None),
                zeros=lambda n, dtype=float: _MiniArr([0.0] * n),
                nan_to_num=lambda a, **_kw: a,
                pad=lambda a, pw, mode="constant": _MiniArr(a._vals + [0.0] * pw[1]),
            ),
            "soundfile": types.SimpleNamespace(SoundFile=_FakeSF),
            "safetensors.torch": mini_st,
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_FakeSPMProc),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setattr(
            QuraqStreamModelRuntime,
            "from_base_model",
            classmethod(
                lambda cls, scfg, spm_model_path=None, device="cpu", dtype=None, **_kw: cls(
                    config=scfg,
                    encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                    feature_extractor=_TinyFeatureExtractor(d_model=8),
                    tokenizer=tok,
                    spm_model_path=spm_model_path,
                    device=device,
                    dtype=dtype,
                    torch_mod=mini_torch,
                )
            ),
        )

        # Return NaN on eval 1, then valid 0.42 on eval 2.
        eval_returns = iter([float("nan"), 0.42])
        monkeypatch.setattr(st, "_evaluate_stream_val_loss", lambda **_kw: next(eval_returns))

        out_dir = tmp_path / "nan_eval_run"
        res = train_quraq_stream(
            StreamTrainConfig(
                train_manifest=train_m,
                val_manifest=val_m,
                output_dir=out_dir,
                audio_root=audio_dir,
                val_audio_root=audio_dir,
                spm_model_path=spm_file,
                vocab_size=tok.vocab_size,
                max_epochs=2,
                batch_size=1,
                eval_every_steps=1,
                num_workers=0,
            )
        )
        assert res["best_val_loss"] == pytest.approx(0.42)
        eval_rows = [
            json.loads(line)
            for line in (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event"] == "eval"
        ]
        # Only the finite eval event was written; NaN never poisoned best_val_loss or JSON!
        assert len(eval_rows) == 1
        assert eval_rows[0]["val_loss"] == pytest.approx(0.42)

    def test_medium_3_spec_augment_attention_mask_protects_short_clips(self) -> None:
        # Batch of 2: sample 0 has valid_t=10 (padded to 100), sample 1 has valid_t=100.
        feats = _MiniTensor(
            [
                [[1.0] * 16 for _ in range(10)] + [[9.0] * 16 for _ in range(90)],
                [[1.0] * 16 for _ in range(100)],
            ]
        )
        mask = _MiniTensor([[1] * 10 + [0] * 90, [1] * 100], dtype="long")
        aug = apply_spec_augment(
            feats,
            attention_mask=mask,
            freq_mask_param=0,
            num_freq_masks=0,
            time_mask_param=40,
            num_time_masks=2,
            rng=random.Random(7),  # noqa: S311
        )
        # Padded region [10:100] of sample 0 must remain untouched (9.0).
        assert all(v == 9.0 for frame in aug.data[0][10:] for v in frame)
        # Sample 0 valid_t=10 => max_t_mask = 10//5 = 2 per mask => >= 6 valid frames stay 1.0.
        unmasked_valid = sum(1 for frame in aug.data[0][:10] if frame[0] == 1.0)
        assert unmasked_valid >= 6

    def test_low_1_and_low_2_encoder_dtype_inference_and_non_swallowed_typeerror(self) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()

        # BF16 encoder -> runtime infers bfloat16 for ctc_head when dtype=None.
        enc_bf16 = _TinyConformerEncoder(d_model=8, num_blocks=1)
        enc_bf16.to(dtype="bfloat16")
        rt = QuraqStreamModelRuntime(
            config=QuraqStreamConfig(
                vocab_size=tok.vocab_size,
                blank_id=tok.vocab_size,
                encoder_dim=8,
            ),
            encoder=enc_bf16,
            tokenizer=tok,
            dtype=None,
            torch_mod=mini_torch,
        )
        assert rt.dtype == "bfloat16"
        assert rt.ctc_head.weight.dtype == "bfloat16"

        # Genuine internal TypeError inside encoder.forward MUST NOT be swallowed!
        class _BuggyEncoder(_MiniModule):
            def __init__(self) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(hidden_size=8)

            def forward(
                self,
                input_features: _MiniTensor,
                attention_mask: _MiniTensor | None = None,
                output_attention_mask: bool = True,
            ) -> Any:
                del input_features, attention_mask, output_attention_mask
                raise TypeError("internal tensor bug")

        rt_buggy = QuraqStreamModelRuntime(
            config=QuraqStreamConfig(
                vocab_size=tok.vocab_size,
                blank_id=tok.vocab_size,
                convert_bn_to_ln=False,
                encoder_dim=8,
            ),
            encoder=_BuggyEncoder(),
            tokenizer=tok,
            torch_mod=mini_torch,
        )
        with pytest.raises(TypeError, match="internal tensor bug"):
            rt_buggy.forward_logits(_MiniTensor([[[0.0] * 8]]))

    def test_low_3_path_traversal_and_unknown_dataset_rejected_before_training(
        self, tmp_path: Path
    ) -> None:
        # 1. Path traversal ../escape.wav in manifest rejected before GPU/DDP init.
        traversal_manifest = tmp_path / "traversal.jsonl"
        traversal_manifest.write_text(
            json.dumps(
                {
                    "id": "bad-path",
                    "audio_path": "../escape.wav",
                    "duration_s": 1.5,
                    "text": "Сәлем",
                    "dataset": "issai/Kazakh_Speech_Corpus_2",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ManifestValidationError, match="Path traversal"):
            train_quraq_stream(
                StreamTrainConfig(
                    train_manifest=traversal_manifest,
                    output_dir=tmp_path / "out_trav",
                )
            )

        # 2. Unregistered / unknown dataset rejected fail-closed.
        unknown_manifest = tmp_path / "unknown_ds.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="unk-1",
                    audio_path="clip.wav",
                    duration_s=1.5,
                    text="Сәлем",
                    dataset="mystery_org/unverified_corpus",
                )
            ],
            unknown_manifest,
        )
        with pytest.raises(TrainingGateError, match="UNKNOWN_DATASET"):
            train_quraq_stream(
                StreamTrainConfig(
                    train_manifest=unknown_manifest,
                    output_dir=tmp_path / "out_unk",
                )
            )

    def test_cuda_ctc_norm_before_head_optimizer_group_and_checkpoint_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()
        monkeypatch.setattr(
            st,
            "_lazy_import",
            lambda name: mini_st if name == "safetensors.torch" else mini_torch,
        )

        # Tiny-variance encoder mimicking ParakeetEncoder's std=0.029 output.
        class _LowStdEncoder(_MiniModule):
            def __init__(self, d_model: int = 8) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(
                    hidden_size=d_model,
                    to_dict=lambda: {"hidden_size": d_model},
                )
                self.scale = _MiniParameter([0.029] * d_model)

            def forward(
                self,
                input_features: _MiniTensor,
                attention_mask: _MiniTensor | None = None,
                output_attention_mask: bool = True,
            ) -> Any:
                scaled = [
                    [[v * self.scale.data[c] for c, v in enumerate(vec)] for vec in seq]
                    for seq in input_features.data
                ]
                out = _MiniTensor(scaled, dtype=input_features.dtype, requires_grad=True)
                if output_attention_mask:
                    return types.SimpleNamespace(
                        last_hidden_state=out, attention_mask=attention_mask
                    )
                return out

        captured_head_inputs: list[_MiniTensor] = []

        class _SpyHead(_MiniLinear):
            def forward(self, x: _MiniTensor) -> _MiniTensor:
                captured_head_inputs.append(x)
                return super().forward(x)

        cfg = QuraqStreamConfig(
            vocab_size=tok.vocab_size,
            blank_id=tok.vocab_size,
            convert_bn_to_ln=False,
            encoder_dim=8,
        )
        rt = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_LowStdEncoder(d_model=8),
            ctc_head=_SpyHead(8, cfg.num_ctc_classes),
            tokenizer=tok,
            torch_mod=mini_torch,
        )
        assert isinstance(rt.ctc_norm, _MiniLayerNorm)
        assert rt.ctc_norm is rt.module.ctc_norm

        # Feed non-constant features; encoder scales them down by 0.029, then ctc_norm
        # restores unit std (~1.0) BEFORE ctc_head sees them!
        raw_feats = _MiniTensor([[[float(d - 3.5) for d in range(8)] for _ in range(4)]])
        logits, out_lens = rt.forward_logits(raw_feats, freeze_encoder=True)
        assert len(captured_head_inputs) == 1
        normed_vec = captured_head_inputs[0].data[0][0]
        mean = sum(normed_vec) / len(normed_vec)
        std = math.sqrt(sum((v - mean) ** 2 for v in normed_vec) / len(normed_vec))
        assert mean == pytest.approx(0.0, abs=1e-4)
        assert std == pytest.approx(1.0, abs=1e-2)

        # Gradients flow to ctc_norm and ctc_head even when encoder is frozen!
        targets = _MiniTensor(tok.encode("Сә"), dtype="long")
        target_lens = _MiniTensor([2], dtype="long")
        loss = rt.compute_ctc_loss(logits, out_lens, targets, target_lens)
        loss.backward()
        assert rt.ctc_norm.weight.grad is not None
        assert rt.ctc_norm.bias.grad is not None
        assert rt.ctc_head.weight.grad is not None
        assert rt.encoder.scale.grad is None

        # ctc_norm params MUST live in non-encoder (is_encoder=False) no-decay group with head lr.
        train_cfg = StreamTrainConfig(
            train_manifest=tmp_path / "t.jsonl",
            output_dir=tmp_path / "o",
            learning_rate=1e-4,
            ctc_head_lr_scale=5.0,
        )
        groups = st._build_stream_optimizer_param_groups(rt.module, train_cfg)
        norm_param_ids = {id(rt.ctc_norm.weight), id(rt.ctc_norm.bias)}
        found_norm_groups = [g for g in groups if any(id(p) in norm_param_ids for p in g["params"])]
        assert len(found_norm_groups) == 1
        assert found_norm_groups[0]["is_encoder"] is False
        assert found_norm_groups[0]["weight_decay"] == 0.0
        assert found_norm_groups[0]["lr_scale"] == pytest.approx(5.0)
        assert not any(
            id(p) in norm_param_ids for g in groups if g["is_encoder"] for p in g["params"]
        )

        # Mutate ctc_norm weight/bias and verify strict save_pretrained -> from_pretrained reload.
        rt.ctc_norm.weight.data[0] = 2.345
        rt.ctc_norm.bias.data[0] = -0.678
        ckpt_dir = tmp_path / "ctc_norm_ckpt"
        rt.save_pretrained(ckpt_dir, atomic=True)
        reloaded = QuraqStreamModelRuntime.from_pretrained(
            ckpt_dir,
            encoder_factory=lambda c: _LowStdEncoder(d_model=c["hidden_size"]),
            tokenizer_factory=lambda _p: tok,
            torch_mod=mini_torch,
        )
        assert reloaded.ctc_norm.weight.data[0] == pytest.approx(2.345)
        assert reloaded.ctc_norm.bias.data[0] == pytest.approx(-0.678)

    def test_cuda_train_uses_fp32_master_weights_under_cuda_bf16_autocast(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()

        amp_state = {"active": False, "calls": [], "fwd_in_amp": [], "loss_in_amp": []}

        @contextlib.contextmanager
        def _spy_autocast(device_type: str, dtype: Any = None) -> Iterator[None]:
            amp_state["calls"].append((device_type, dtype))
            amp_state["active"] = True
            try:
                yield
            finally:
                amp_state["active"] = False

        mini_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            set_device=lambda _idx: None,
            manual_seed_all=lambda _s: None,
        )
        mini_torch.amp = types.SimpleNamespace(autocast=_spy_autocast)

        audio_dir = tmp_path / "audio_cuda"
        audio_dir.mkdir()
        (audio_dir / "u1.wav").write_bytes(b"RIFF")
        (audio_dir / "v1.wav").write_bytes(b"RIFF")
        spm_file = tmp_path / "spm.model"
        spm_file.write_bytes(b"spm")

        train_m = tmp_path / "train.jsonl"
        val_m = tmp_path / "val.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                )
            ],
            train_m,
        )
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="v1",
                    audio_path="v1.wav",
                    duration_s=1.0,
                    text="әлем",
                    dataset="FLEURS",
                )
            ],
            val_m,
        )

        class _FakeSPMProc:
            def load(self, _p: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return tok.vocab_size

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                return tok.encode(text, out_type=out_type)

        class _MiniArr:
            def __init__(self, vals: list[Any]) -> None:
                self._vals = vals

            @property
            def shape(self) -> tuple[int, ...]:
                return (
                    (len(self._vals), 1)
                    if self._vals and isinstance(self._vals[0], list)
                    else (len(self._vals),)
                )

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                return (
                    _MiniArr([r[idx[1]] for r in self._vals])
                    if isinstance(idx, tuple)
                    else self._vals[idx]
                )

            def astype(self, _dt: Any, copy: bool = False) -> _MiniArr:
                del copy
                return self

        class _FakeSF:
            def __init__(self, _p: str, mode: str = "r") -> None:
                del mode
                self.samplerate = 16000

            def __enter__(self) -> _FakeSF:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def __len__(self) -> int:
                return 16000

            def seek(self, _pos: int) -> None:
                pass

            def read(self, frames: int = 16000, **_kw: Any) -> _MiniArr:
                return _MiniArr([[0.05] for _ in range(min(frames, 16000))])

        class _FakeDL:
            def __init__(
                self, ds: Any, batch_size: int = 1, collate_fn: Any = None, **_kw: Any
            ) -> None:
                self._items = [ds[i] for i in range(len(ds))]
                self._bs = batch_size
                self._collate = collate_fn

            def __len__(self) -> int:
                return math.ceil(len(self._items) / self._bs)

            def __iter__(self) -> Iterator[Any]:
                for i in range(0, len(self._items), self._bs):
                    yield self._collate(self._items[i : i + self._bs])

        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
            "torch.utils.data": types.SimpleNamespace(DataLoader=_FakeDL),
            "torch.utils.data.distributed": types.SimpleNamespace(),
            "numpy": types.SimpleNamespace(
                float32=float,
                random=types.SimpleNamespace(seed=lambda _s: None),
                zeros=lambda n, dtype=float: _MiniArr([0.0] * n),
                nan_to_num=lambda a, **_kw: a,
                pad=lambda a, pw, mode="constant": _MiniArr(a._vals + [0.0] * pw[1]),
            ),
            "soundfile": types.SimpleNamespace(SoundFile=_FakeSF),
            "safetensors.torch": mini_st,
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_FakeSPMProc),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")

        seen_init_dtypes: list[Any] = []
        seen_input_dtypes: list[str] = []
        created_rt: list[QuraqStreamModelRuntime] = []

        def _fake_from_base(
            cls: type[QuraqStreamModelRuntime],
            stream_cfg: QuraqStreamConfig,
            *,
            spm_model_path: Path | None = None,
            device: Any = "cpu",
            dtype: Any = None,
            local_files_only: bool = False,
        ) -> QuraqStreamModelRuntime:
            del local_files_only
            seen_init_dtypes.append(dtype)
            rt = cls(
                config=stream_cfg,
                encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                feature_extractor=_TinyFeatureExtractor(d_model=8, stride_samples=1600),
                tokenizer=tok,
                spm_model_path=spm_model_path,
                device=device,
                dtype=dtype,
                torch_mod=mini_torch,
            )
            orig_fwd = rt.module.forward
            orig_loss = rt.compute_ctc_loss

            def _spy_fwd(input_features: _MiniTensor, *args: Any, **kwargs: Any) -> Any:
                seen_input_dtypes.append(input_features.dtype)
                amp_state["fwd_in_amp"].append(amp_state["active"])
                return orig_fwd(input_features, *args, **kwargs)

            def _spy_loss(*args: Any, **kwargs: Any) -> Any:
                amp_state["loss_in_amp"].append(amp_state["active"])
                return orig_loss(*args, **kwargs)

            rt.module.forward = _spy_fwd
            rt.compute_ctc_loss = _spy_loss  # type: ignore[method-assign]
            created_rt.append(rt)
            return rt

        monkeypatch.setattr(
            QuraqStreamModelRuntime, "from_base_model", classmethod(_fake_from_base)
        )

        out_dir = tmp_path / "cuda_amp_run"
        res = train_quraq_stream(
            StreamTrainConfig(
                train_manifest=train_m,
                val_manifest=val_m,
                output_dir=out_dir,
                audio_root=audio_dir,
                val_audio_root=audio_dir,
                spm_model_path=spm_file,
                vocab_size=tok.vocab_size,
                max_epochs=1,
                batch_size=1,
                eval_every_steps=1,
                num_workers=0,
            )
        )
        assert res["global_steps"] == 1
        # Master weights MUST be FP32 even on CUDA!
        assert seen_init_dtypes == ["float32"]
        rt = created_rt[0]
        assert rt.dtype == "float32"
        assert all(p.dtype == "float32" for p in rt.module.parameters())
        # Input features cast to FP32 (autocast handles BF16 inside forward).
        assert seen_input_dtypes == ["float32", "float32"]  # 1 train + 1 eval
        # Forward passes ran inside CUDA BF16 autocast; CTC loss ran strictly outside!
        assert amp_state["calls"] == [("cuda", "bfloat16"), ("cuda", "bfloat16")]
        assert amp_state["fwd_in_amp"] == [True, True]
        assert amp_state["loss_in_amp"] == [False, False]


class TestStreamTelephonyAugmentation:
    """Tests for Quraq-Stream-0.6B telephony augmentation config, pickling & wiring."""

    def test_augment_preset_and_prob_validation(self, tmp_path: Path) -> None:
        base_kwargs: dict[str, Any] = {
            "train_manifest": tmp_path / "train.jsonl",
            "output_dir": tmp_path / "out",
        }
        # Defaults
        default_cfg = StreamTrainConfig(**base_kwargs)
        assert default_cfg.augment_preset == "none"
        assert default_cfg.augment_prob == 0.0

        # Allowed presets & boundary probabilities
        for preset in ("none", "mild", "robust_telephony"):
            for prob in (0.0, 0.35, 1.0):
                cfg = StreamTrainConfig(
                    **base_kwargs,
                    augment_preset=preset,  # type: ignore[arg-type]
                    augment_prob=prob,
                )
                assert cfg.augment_preset == preset
                assert cfg.augment_prob == pytest.approx(prob)

        # Invalid augment_preset values (unknown strings, control chars, non-str)
        for bad_preset in (
            "",
            "default",
            "telephony",
            "mild\n",
            "none\x00",
            "robust_telephony\x7f",
            123,
            None,
        ):
            with pytest.raises(ValueError, match="augment_preset"):
                StreamTrainConfig(
                    **base_kwargs,
                    augment_preset=bad_preset,  # type: ignore[arg-type]
                )

        # Invalid augment_prob values (NaN, Inf, -Inf, bool, out-of-range, non-numeric)
        for bad_prob in (
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            -0.01,
            1.01,
            "0.5",
        ):
            with pytest.raises(ValueError, match="augment_prob"):
                StreamTrainConfig(
                    **base_kwargs,
                    augment_prob=bad_prob,  # type: ignore[arg-type]
                )

    def test_resolve_stream_augment_config_presets(self) -> None:
        assert st._resolve_stream_augment_config("none", 1.0) is None
        assert st._resolve_stream_augment_config("mild", 0.0) is None
        assert st._resolve_stream_augment_config("robust_telephony", 0.0) is None

        mild_cfg = st._resolve_stream_augment_config("mild", 0.4, max_output_duration_s=20.0)
        assert mild_cfg is not None
        assert mild_cfg.prob == pytest.approx(0.4)
        assert mild_cfg.telephony_codec_prob == 0.0
        assert mild_cfg.speakerphone_echo_prob == 0.0
        assert mild_cfg.voip_plc_prob == 0.0
        assert mild_cfg.max_output_duration_s == pytest.approx(20.0)

        tele_cfg = st._resolve_stream_augment_config(
            "robust_telephony", 0.65, max_output_duration_s=25.0
        )
        assert tele_cfg is not None
        assert tele_cfg.prob == pytest.approx(0.65)
        assert tele_cfg.telephony_codec_prob > 0.0
        assert tele_cfg.speakerphone_echo_prob > 0.0
        assert tele_cfg.voip_plc_prob > 0.0
        assert tele_cfg.max_output_duration_s == pytest.approx(25.0)

    def test_waveform_augmenter_and_collator_pickle_roundtrip_spawn_safe(
        self, tmp_path: Path
    ) -> None:
        spm_path = tmp_path / "spm.model"
        spm_path.write_bytes(b"fake-spm")
        wave = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(1600)]

        aug = _StreamWaveformAugmenter(preset="robust_telephony", prob=1.0, seed=1337)
        # Pickle BEFORE first call
        restored_before = pickle.loads(pickle.dumps(aug))  # noqa: S301
        assert isinstance(restored_before, _StreamWaveformAugmenter)
        assert restored_before.preset == "robust_telephony"
        assert restored_before.prob == pytest.approx(1.0)
        assert restored_before.seed == 1337
        assert restored_before._rng is None

        # Call original to lazily initialize RNG, then pickle AFTER call
        out_orig = aug(wave, 16000)
        assert aug._rng is not None
        restored_after = pickle.loads(pickle.dumps(aug))  # noqa: S301
        assert restored_after._rng is None

        # Unpickled copies initialize deterministically from seed and match original first output.
        out_before = restored_before(wave, 16000)
        out_after = restored_after(wave, 16000)
        assert out_before == pytest.approx(out_orig, abs=1e-6)
        assert out_after == pytest.approx(out_orig, abs=1e-6)

        # Collator carrying _StreamWaveformAugmenter must also pickle cleanly for spawn workers.
        collator = _StreamCTCCollator(
            feature_extractor=_TinyFeatureExtractor(d_model=8),
            spm_model_path=spm_path,
            audio_root=tmp_path,
            sample_rate_hz=16000,
            is_train=True,
            utterance_cmi_weighting=True,
            max_utterance_cmi_weight=3.0,
            augment_fn=aug,
        )
        restored_collator = pickle.loads(pickle.dumps(collator))  # noqa: S301
        assert isinstance(restored_collator._augment_fn, _StreamWaveformAugmenter)
        assert restored_collator._augment_fn.preset == "robust_telephony"
        assert restored_collator._augment_fn._rng is None

    def test_deterministic_seeded_augmentation_vs_identity_passthrough(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wave = [0.3 * math.sin(2.0 * math.pi * 520.0 * i / 16000.0) for i in range(3200)]

        # Identity pass-through when prob=0.0 or preset="none"
        noop_none = _StreamWaveformAugmenter(preset="none", prob=1.0, seed=42)
        noop_zero = _StreamWaveformAugmenter(preset="robust_telephony", prob=0.0, seed=42)
        assert noop_none(wave, 16000) is wave
        assert noop_zero(wave, 16000) is wave

        # Deterministic seeded augmentation with prob=1.0 (both robust_telephony and mild)
        for preset in ("mild", "robust_telephony"):
            aug_a = _StreamWaveformAugmenter(
                preset=preset,  # type: ignore[arg-type]
                prob=1.0,
                seed=2026,
            )
            aug_b = _StreamWaveformAugmenter(
                preset=preset,  # type: ignore[arg-type]
                prob=1.0,
                seed=2026,
            )
            out_a = aug_a(wave, 16000)
            out_b = aug_b(wave, 16000)
            assert out_a == pytest.approx(out_b, abs=1e-6)
            assert len(out_a) >= 160
            # Verify augmentation actually modified the waveform (not identity)
            diff_l1 = sum(abs(a - b) for a, b in zip(out_a, wave, strict=False))
            assert diff_l1 > 1e-3

        # Per-worker deterministic RNG decorrelation (worker 0 != worker 1, same worker repeatable)
        def _run_for_worker(worker_id: int, worker_seed: int) -> list[float]:
            fake_data = types.SimpleNamespace(
                get_worker_info=lambda: types.SimpleNamespace(id=worker_id, seed=worker_seed)
            )
            monkeypatch.setattr(st, "_lazy_import", lambda name: fake_data)
            aug = _StreamWaveformAugmenter(preset="robust_telephony", prob=1.0, seed=99)
            return list(aug(wave, 16000))

        w0_first = _run_for_worker(0, 1000)
        w0_second = _run_for_worker(0, 1000)
        w1 = _run_for_worker(1, 1001)
        assert w0_first == pytest.approx(w0_second, abs=1e-6)
        assert w0_first != w1

    def test_train_quraq_stream_wires_augmenter_only_to_train_and_logs_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()

        audio_dir = tmp_path / "audio_tele"
        audio_dir.mkdir()
        (audio_dir / "u1.wav").write_bytes(b"RIFF")
        (audio_dir / "v1.wav").write_bytes(b"RIFF")
        spm_file = tmp_path / "spm.model"
        spm_file.write_bytes(b"spm")

        train_m = tmp_path / "train.jsonl"
        val_m = tmp_path / "val.jsonl"
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="u1",
                    audio_path="u1.wav",
                    duration_s=1.0,
                    text="Сәлем",
                    dataset="issai/Kazakh_Speech_Corpus_2",
                )
            ],
            train_m,
        )
        write_manifest_jsonl(
            [
                AudioManifestEntry(
                    id="v1",
                    audio_path="v1.wav",
                    duration_s=1.0,
                    text="әлем",
                    dataset="FLEURS",
                )
            ],
            val_m,
        )

        class _FakeSPMProc:
            def load(self, _p: str) -> None:
                pass

            def get_piece_size(self) -> int:
                return tok.vocab_size

            def encode(self, text: str, out_type: Any = int) -> list[int]:
                return tok.encode(text, out_type=out_type)

        class _MiniArr:
            def __init__(self, vals: list[Any]) -> None:
                self._vals = vals

            @property
            def shape(self) -> tuple[int, ...]:
                return (
                    (len(self._vals), 1)
                    if self._vals and isinstance(self._vals[0], list)
                    else (len(self._vals),)
                )

            def __len__(self) -> int:
                return len(self._vals)

            def __getitem__(self, idx: Any) -> Any:
                return (
                    _MiniArr([r[idx[1]] for r in self._vals])
                    if isinstance(idx, tuple)
                    else self._vals[idx]
                )

            def tolist(self) -> list[Any]:
                return list(self._vals)

            def astype(self, _dt: Any, copy: bool = False) -> _MiniArr:
                del copy
                return self

        class _FakeSF:
            def __init__(self, _p: str, mode: str = "r") -> None:
                del mode
                self.samplerate = 16000

            def __enter__(self) -> _FakeSF:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def __len__(self) -> int:
                return 1600

            def seek(self, _pos: int) -> None:
                pass

            def read(self, frames: int = 1600, **_kw: Any) -> _MiniArr:
                return _MiniArr(
                    [[0.2 * math.sin(2.0 * math.pi * 300.0 * i / 16000.0)] for i in range(1600)]
                )

        captured_collators: list[_StreamCTCCollator] = []

        class _SpyDL:
            def __init__(
                self, ds: Any, batch_size: int = 1, collate_fn: Any = None, **_kw: Any
            ) -> None:
                self._items = [ds[i] for i in range(len(ds))]
                self._bs = batch_size
                self._collate = collate_fn
                if isinstance(collate_fn, _StreamCTCCollator):
                    captured_collators.append(collate_fn)

            def __len__(self) -> int:
                return math.ceil(len(self._items) / self._bs)

            def __iter__(self) -> Iterator[Any]:
                for i in range(0, len(self._items), self._bs):
                    yield self._collate(self._items[i : i + self._bs])

        fake_mods: dict[str, Any] = {
            "torch": mini_torch,
            "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
            "torch.utils.data": types.SimpleNamespace(
                DataLoader=_SpyDL,
                get_worker_info=lambda: None,
            ),
            "torch.utils.data.distributed": types.SimpleNamespace(),
            "numpy": types.SimpleNamespace(
                float32=float,
                random=types.SimpleNamespace(seed=lambda _s: None),
                zeros=lambda n, dtype=float: _MiniArr([0.0] * n),
                nan_to_num=lambda a, **_kw: a,
                pad=lambda a, pw, mode="constant": _MiniArr(a._vals + [0.0] * pw[1]),
            ),
            "soundfile": types.SimpleNamespace(SoundFile=_FakeSF),
            "safetensors.torch": mini_st,
            "sentencepiece": types.SimpleNamespace(SentencePieceProcessor=_FakeSPMProc),
        }
        monkeypatch.setattr(st, "_lazy_import", lambda name: fake_mods[name])
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setattr(
            QuraqStreamModelRuntime,
            "from_base_model",
            classmethod(
                lambda cls, scfg, spm_model_path=None, device="cpu", dtype=None, **_kw: cls(
                    config=scfg,
                    encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
                    feature_extractor=_TinyFeatureExtractor(d_model=8, stride_samples=1600),
                    tokenizer=tok,
                    spm_model_path=spm_model_path,
                    device=device,
                    dtype=dtype,
                    torch_mod=mini_torch,
                )
            ),
        )

        out_dir = tmp_path / "tele_run"
        summary = train_quraq_stream(
            StreamTrainConfig(
                train_manifest=train_m,
                val_manifest=val_m,
                output_dir=out_dir,
                audio_root=audio_dir,
                val_audio_root=audio_dir,
                spm_model_path=spm_file,
                vocab_size=tok.vocab_size,
                max_epochs=1,
                batch_size=1,
                eval_every_steps=1,
                num_workers=0,
                augment_preset="robust_telephony",
                augment_prob=0.5,
            )
        )

        # Two collators: train_collator (_StreamWaveformAugmenter) and val_collator (None).
        assert len(captured_collators) == 2
        train_col, val_col = captured_collators
        assert train_col._is_train is True
        assert isinstance(train_col._augment_fn, _StreamWaveformAugmenter)
        assert train_col._augment_fn.preset == "robust_telephony"
        assert train_col._augment_fn.prob == pytest.approx(0.5)

        # Validation loader NEVER receives waveform augmentation!
        assert val_col._is_train is False
        assert val_col._augment_fn is None

        # Summary dict and final run_complete JSONL event both record augment_preset & augment_prob.
        assert summary["augment_preset"] == "robust_telephony"
        assert summary["augment_prob"] == pytest.approx(0.5)
        rows = [
            json.loads(line)
            for line in (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert rows[-1]["event"] == "run_complete"
        assert rows[-1]["augment_preset"] == "robust_telephony"
        assert rows[-1]["augment_prob"] == pytest.approx(0.5)

        # Also verify explicit augment_fn takes precedence over config preset
        captured_collators.clear()
        custom_calls = 0

        def _custom_aug(wav: Any, _sr: int) -> Any:
            nonlocal custom_calls
            custom_calls += 1
            return wav

        train_quraq_stream(
            StreamTrainConfig(
                train_manifest=train_m,
                val_manifest=val_m,
                output_dir=tmp_path / "custom_aug_run",
                audio_root=audio_dir,
                val_audio_root=audio_dir,
                spm_model_path=spm_file,
                vocab_size=tok.vocab_size,
                max_epochs=1,
                batch_size=1,
                eval_every_steps=1,
                num_workers=0,
                augment_preset="robust_telephony",
                augment_prob=0.8,
            ),
            augment_fn=_custom_aug,
        )
        assert custom_calls == 1
        assert captured_collators[0]._augment_fn is _custom_aug
        assert captured_collators[1]._augment_fn is None


class TestStreamProductionHardening:
    def test_dynamic_output_lengths_tensor_ops_do_not_bake_constant_clamp(self) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()

        class _VariableSubsampleEncoder(_MiniModule):
            """Encoder without _get_subsampling_output_length exercising tensor ceiling scaling."""

            def __init__(self, d_model: int = 8) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(d_model=d_model)
                self.proj = _MiniLinear(d_model, d_model)

            def forward(self, x: _MiniTensor, attention_mask: Any | None = None) -> _MiniTensor:
                del attention_mask
                # Subsample by factor of 4 dynamically along time dimension.
                subsampled = [seq[::4] for seq in x.data]
                return self.proj(_MiniTensor(subsampled, dtype=x.dtype, device=x.device))

        cfg = QuraqStreamConfig(vocab_size=tok.vocab_size, blank_id=tok.vocab_size, encoder_dim=8)
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_VariableSubsampleEncoder(d_model=8),
            tokenizer=tok,
            torch_mod=mini_torch,
        )

        # Pass 1: 16 frames -> 4 output frames (valid=12 -> ceil(12*4/16)=3; valid=16 -> 4).
        f1 = _MiniTensor(
            [[[0.1] * 8 for _ in range(16)] for _ in range(2)],
            dtype="float32",
        )
        m1 = _MiniTensor([[1] * 12 + [0] * 4, [1] * 16], dtype="long")
        _logits1, lens1 = runtime.forward_logits(f1, attention_mask=m1)
        assert lens1.tolist() == [3, 4]

        # Pass 2: 40 frames -> 10 output frames (MUST NOT truncate to 4!).
        f2 = _MiniTensor([[[0.1] * 8 for _ in range(40)]], dtype="float32")
        m2 = _MiniTensor([[1] * 37 + [0] * 3], dtype="long")
        _logits2, lens2 = runtime.forward_logits(f2, attention_mask=m2)
        assert lens2.tolist() == [10]

        # Pass 3: no attention_mask -> dynamic full length = 10.
        _logits3, lens3 = runtime.forward_logits(f2, attention_mask=None)
        assert lens3.tolist() == [10]

    def test_short_audio_reflect_stft_padding_guard(self) -> None:
        assert st._MIN_AUDIO_SAMPLES == 640
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()
        seen_lengths: list[int] = []

        class _InspectingFE:
            def __call__(
                self,
                waveforms: list[Any],
                sampling_rate: int = 16000,
                padding: bool = True,
                return_attention_mask: bool = True,
                return_tensors: str = "pt",
            ) -> dict[str, _MiniTensor]:
                del sampling_rate, padding, return_attention_mask, return_tensors
                for wav in waveforms:
                    seen_lengths.append(len(wav))
                feats = [[[0.1] * 8 for _ in range(4)] for _ in waveforms]
                masks = [[1] * 4 for _ in waveforms]
                return {
                    "input_features": _MiniTensor(feats, dtype="float32"),
                    "attention_mask": _MiniTensor(masks, dtype="long"),
                }

        cfg = QuraqStreamConfig(vocab_size=tok.vocab_size, blank_id=tok.vocab_size, encoder_dim=8)
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
            feature_extractor=_InspectingFE(),
            tokenizer=tok,
            torch_mod=mini_torch,
        )
        short_wav = [0.25] * 120
        long_wav = [0.1] * 1600
        runtime._extract_features_pt([short_wav, long_wav], sample_rate=16000)
        assert seen_lengths == [640, 1600]

    def test_extract_features_pt_flattens_arrays_before_length_check_without_mutating_caller(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        tok = _CharMockTokenizer()

        class _FakeNpArr:
            def __init__(self, data: list[Any], dtype: str = "float32") -> None:
                self.data = _deep_copy_nested(data)
                self.dtype = dtype

            @property
            def shape(self) -> tuple[int, ...]:
                return _infer_shape(self.data)

            @property
            def size(self) -> int:
                return len(_flatten_nested(self.data))

            def __len__(self) -> int:
                return len(self.data)

            def reshape(self, n: int) -> _FakeNpArr:
                assert n == -1
                return _FakeNpArr(_flatten_nested(self.data), dtype=self.dtype)

        class _FakeNp:
            float32 = "float32"
            float64 = "float64"

            @staticmethod
            def asarray(val: Any, dtype: str = "float32") -> _FakeNpArr:
                raw = val.data if isinstance(val, _FakeNpArr) else val
                return _FakeNpArr(_map_nested(raw, float), dtype=dtype)

            @staticmethod
            def pad(
                arr: _FakeNpArr, pad_width: tuple[int, int], mode: str = "constant"
            ) -> _FakeNpArr:
                assert mode == "constant"
                before, after = pad_width
                return _FakeNpArr(
                    [0.0] * before + list(arr.data) + [0.0] * after,
                    dtype=arr.dtype,
                )

        monkeypatch.setattr(
            st,
            "_lazy_import",
            lambda name: _FakeNp() if name == "numpy" else None,
        )

        seen_arrays: list[_FakeNpArr] = []

        class _CapturingFE:
            def __call__(
                self,
                waveforms: list[Any],
                sampling_rate: int = 16000,
                padding: bool = True,
                return_attention_mask: bool = True,
                return_tensors: str = "pt",
            ) -> dict[str, _MiniTensor]:
                del sampling_rate, padding, return_attention_mask, return_tensors
                seen_arrays.extend(waveforms)
                feats = [[[0.1] * 8 for _ in range(4)] for _ in waveforms]
                masks = [[1] * 4 for _ in waveforms]
                return {
                    "input_features": _MiniTensor(feats, dtype="float32"),
                    "attention_mask": _MiniTensor(masks, dtype="long"),
                }

        cfg = QuraqStreamConfig(vocab_size=tok.vocab_size, blank_id=tok.vocab_size, encoder_dim=8)
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
            feature_extractor=_CapturingFE(),
            tokenizer=tok,
            torch_mod=mini_torch,
        )

        arr_0 = _FakeNpArr([], dtype="float32")
        arr_1 = _FakeNpArr([0.5], dtype="float32")
        arr_200 = _FakeNpArr([0.2] * 200, dtype="float32")
        arr_2d = _FakeNpArr([[0.3] * 1000], dtype="float32")  # shape (1, 1000) -> len == 1!
        arr_f64 = _FakeNpArr([0.4] * 100, dtype="float64")

        runtime._extract_features_pt(
            [arr_0, arr_1, arr_200, arr_2d, arr_f64],
            sample_rate=16000,
        )

        assert [a.size for a in seen_arrays] == [640, 640, 640, 1000, 640]
        assert all(a.dtype == "float32" for a in seen_arrays)
        # Caller arrays must NEVER be mutated in-place.
        assert arr_0.size == 0
        assert arr_1.size == 1
        assert arr_200.size == 200
        assert arr_2d.shape == (1, 1000)
        assert arr_f64.dtype == "float64" and arr_f64.size == 100

    def test_from_pretrained_resolves_hf_hub_repo_id_and_rejects_unsafe_strings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini_torch = _make_mini_torch()
        mini_st = _make_mini_safetensors()
        tok = _CharMockTokenizer()
        cfg = QuraqStreamConfig(vocab_size=tok.vocab_size, blank_id=tok.vocab_size, encoder_dim=8)
        runtime = QuraqStreamModelRuntime(
            config=cfg,
            encoder=_TinyConformerEncoder(d_model=8, num_blocks=1),
            tokenizer=tok,
            torch_mod=mini_torch,
        )
        snapshot_dir = tmp_path / "hf_snapshot"
        monkeypatch.setattr(
            st,
            "_lazy_import",
            lambda name: mini_st if name == "safetensors.torch" else None,
        )
        runtime.save_pretrained(snapshot_dir)

        hub_calls: list[str] = []

        def _fake_snapshot_download(*, repo_id: str, ignore_patterns: list[str]) -> str:
            assert ignore_patterns == ["onnx/*"]
            hub_calls.append(repo_id)
            return str(snapshot_dir)

        fake_hf = types.SimpleNamespace(snapshot_download=_fake_snapshot_download)
        monkeypatch.setattr(
            st,
            "_lazy_import",
            lambda name: {
                "safetensors.torch": mini_st,
                "huggingface_hub": fake_hf,
            }[name],
        )

        loaded = QuraqStreamModelRuntime.from_pretrained(
            "unbatch/Quraq-Stream-0.6B",
            encoder_factory=lambda _enc: _TinyConformerEncoder(d_model=8, num_blocks=1),
            tokenizer_factory=lambda _p: tok,
            torch_mod=mini_torch,
        )
        assert hub_calls == ["unbatch/Quraq-Stream-0.6B"]
        assert loaded.config.vocab_size == tok.vocab_size

        # Unsafe strings must NEVER invoke snapshot_download and must raise FileNotFoundError.
        hub_calls.clear()
        for bad_id in (
            "../evil/repo",
            "/abs/nonexistent/path",
            "https://example.com/a/b",
            "owner\\repo",
            "owner/repo.git",
        ):
            with pytest.raises(FileNotFoundError):
                QuraqStreamModelRuntime.from_pretrained(bad_id, torch_mod=mini_torch)
        assert hub_calls == []
