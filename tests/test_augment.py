"""Pure-Python unit and regression tests for audio waveform and SpecAugment augmentations."""

from __future__ import annotations

import array
import math
import random
import subprocess
import sys
import types
import warnings
from typing import Any

import pytest

from quraq.data import augment as aug_mod
from quraq.data.augment import (
    MIN_AUDIO_SAMPLES,
    AudioAugmentConfig,
    SpecAugmentConfig,
    apply_spec_augment,
    augment_waveform,
)

# ---------------------------------------------------------------------------
# Lightweight Duck-Typed Fakes (Torch Tensor / NumPy Array / SciPy Signal)
# ---------------------------------------------------------------------------


class _FakeMelBase:
    """Minimal 2D/3D tensor/ndarray base supporting .shape and slice writes."""

    def __init__(self, data: Any) -> None:
        self._data = data

    @property
    def shape(self) -> tuple[int, ...]:
        dims: list[int] = []
        cur: Any = self._data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else None
        return tuple(dims)

    def _deep_copy_data(self) -> Any:
        if len(self.shape) == 2:
            return [list(row) for row in self._data]
        if len(self.shape) == 3:
            return [[list(row) for row in sample] for sample in self._data]
        return list(self._data)

    def tolist(self) -> Any:
        return self._deep_copy_data()

    def __setitem__(self, idx: Any, value: float) -> None:
        if not isinstance(idx, tuple):
            raise TypeError("Expected tuple index")
        if len(idx) == 2:
            f_sl, t_sl = idx
            n_mels, total_t = self.shape
            for fi in range(*f_sl.indices(n_mels)):
                for ti in range(*t_sl.indices(total_t)):
                    self._data[fi][ti] = float(value)
            return
        if len(idx) == 3:
            b_idx, f_sl, t_sl = idx
            _, n_mels, total_t = self.shape
            for fi in range(*f_sl.indices(n_mels)):
                for ti in range(*t_sl.indices(total_t)):
                    self._data[b_idx][fi][ti] = float(value)
            return
        raise IndexError(f"Unsupported index rank: {len(idx)}")


class _FakeTorchMel(_FakeMelBase):
    """Duck-typed torch.Tensor fake (exposes .clone(), not .copy())."""

    def clone(self) -> _FakeTorchMel:
        return _FakeTorchMel(self._deep_copy_data())


class _FakeNumpyMel(_FakeMelBase):
    """Duck-typed numpy.ndarray fake (exposes .copy(), not .clone())."""

    def copy(self) -> _FakeNumpyMel:
        return _FakeNumpyMel(self._deep_copy_data())


def _make_mel(data: Any, mode: str) -> Any:
    if mode == "torch":
        return _FakeTorchMel(data)
    if mode == "numpy":
        return _FakeNumpyMel(data)
    return data


class _FakeNdArray:
    """Minimal 1D NumPy ndarray fake to test _augment_waveform_numpy & SciPy branches."""

    def __init__(
        self,
        data: list[Any],
        dtype_kind: str = "f",
        ndim: int | None = None,
        dtype_name: str = "float32",
    ) -> None:
        self._data = list(data)
        self.dtype = types.SimpleNamespace(kind=dtype_kind, name=dtype_name)
        self._ndim = ndim

    @property
    def ndim(self) -> int:
        if self._ndim is not None:
            return self._ndim
        if self._data and isinstance(self._data[0], list):
            return 2
        return 1

    @property
    def shape(self) -> tuple[int, ...]:
        if self.ndim == 2:
            return (len(self._data), len(self._data[0]) if self._data else 0)
        return (len(self._data),)

    @property
    def size(self) -> int:
        if self.ndim == 2:
            return len(self._data) * (len(self._data[0]) if self._data else 0)
        return len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return _FakeNdArray(self._data[idx], self.dtype.kind, dtype_name=self.dtype.name)
        return self._data[idx]

    def __setitem__(self, idx: Any, val: Any) -> None:
        if isinstance(idx, slice):
            indices = range(*idx.indices(len(self._data)))
            if isinstance(val, _FakeNdArray):
                src = val._data
                if len(src) != len(indices):
                    raise ValueError(f"Slice length mismatch: {len(indices)} vs {len(src)}")
                for i, v in zip(indices, src, strict=True):
                    self._data[i] = float(v)
            else:
                for i in indices:
                    self._data[i] = float(val)
        else:
            self._data[idx] = float(val)

    def astype(self, dtype: object, copy: bool = True) -> _FakeNdArray:
        target_name = str(dtype)
        if not copy and self.dtype.name == target_name:
            return self
        return _FakeNdArray([float(x) for x in self._data], dtype_kind="f", dtype_name=target_name)

    def tolist(self) -> list[float]:
        return [float(x) for x in self._data]

    def _binop(self, other: Any, fn: Any) -> _FakeNdArray:
        if isinstance(other, _FakeNdArray):
            return _FakeNdArray([fn(a, b) for a, b in zip(self._data, other._data, strict=True)])
        return _FakeNdArray([fn(a, other) for a in self._data])

    def __add__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: b + a)

    def __sub__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: b - a)

    def __mul__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: b * a)

    def __truediv__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> _FakeNdArray:
        return self._binop(other, lambda a, b: b / a)

    def __neg__(self) -> _FakeNdArray:
        return _FakeNdArray([-x for x in self._data])

    def __lt__(self, other: Any) -> _FakeNdArray:
        if isinstance(other, _FakeNdArray):
            return _FakeNdArray(
                [a < b for a, b in zip(self._data, other._data, strict=True)], dtype_kind="b"
            )
        return _FakeNdArray([a < other for a in self._data], dtype_kind="b")


class _FakeBoolArray:
    def __init__(self, vals: list[bool]) -> None:
        self._vals = vals

    def all(self) -> bool:
        return all(self._vals)


def _build_fake_numpy_module() -> Any:
    """Build a lightweight fake numpy module covering the exact ops in _augment_waveform_numpy."""

    class _FakeNpRng:
        def __init__(self, seed: int) -> None:
            self._rng = random.Random(seed)  # noqa: S311

        def standard_normal(self, n: int) -> _FakeNdArray:
            return _FakeNdArray([self._rng.gauss(0.0, 1.0) for _ in range(n)])

    def _rfft(arr: _FakeNdArray, n: int | None = None) -> _FakeNdArray:
        data = arr.tolist()
        m = n if n is not None else len(data)
        if len(data) < m:
            data = data + [0.0] * (m - len(data))
        # Lightweight deterministic proxy preserving length (m // 2 + 1) for FFT-path coverage.
        return _FakeNdArray(data[: m // 2 + 1])

    def _irfft(arr: _FakeNdArray, n: int | None = None) -> _FakeNdArray:
        data = arr.tolist()
        m = n if n is not None else max(1, (len(data) - 1) * 2)
        out = [data[i % len(data)] for i in range(m)]
        return _FakeNdArray(out)

    def _rfftfreq(n: int, d: float = 1.0) -> _FakeNdArray:
        return _FakeNdArray([float(k) / (float(n) * d) for k in range(n // 2 + 1)])

    def _interp(x: _FakeNdArray, xp: _FakeNdArray, fp: _FakeNdArray) -> _FakeNdArray:
        xp_l = xp.tolist()
        fp_l = fp.tolist()
        last = len(xp_l) - 1
        out: list[float] = []
        for val in x.tolist():
            if val <= xp_l[0]:
                out.append(fp_l[0])
            elif val >= xp_l[last]:
                out.append(fp_l[last])
            else:
                lo, hi = 0, last
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if xp_l[mid] <= val:
                        lo = mid
                    else:
                        hi = mid
                span = xp_l[hi] - xp_l[lo]
                frac = 0.0 if span == 0.0 else (val - xp_l[lo]) / span
                out.append(fp_l[lo] * (1.0 - frac) + fp_l[hi] * frac)
        return _FakeNdArray(out)

    return types.SimpleNamespace(
        ndarray=_FakeNdArray,
        float32="float32",
        float64="float64",
        asarray=lambda x: x if isinstance(x, _FakeNdArray) else _FakeNdArray(list(x)),
        isfinite=lambda a: _FakeBoolArray([math.isfinite(float(v)) for v in a._data]),
        full=lambda n, val, dtype="float32": _FakeNdArray([float(val)] * n),
        zeros=lambda n, dtype="float64": _FakeNdArray([0.0] * n, dtype_name=str(dtype)),
        linspace=lambda a, b, num, dtype="float64": _FakeNdArray(
            [a] * num if num <= 1 else [a + (b - a) * i / (num - 1) for i in range(num)]
        ),
        arange=lambda n, dtype="float64": _FakeNdArray([float(i) for i in range(n)]),
        interp=_interp,
        exp=lambda a: _FakeNdArray([math.exp(v) for v in a._data]),
        log=lambda a: _FakeNdArray([math.log(v) for v in a._data]),
        sin=lambda a: _FakeNdArray([math.sin(v) for v in a._data]),
        cos=lambda a: _FakeNdArray([math.cos(v) for v in a._data]),
        tanh=lambda a: _FakeNdArray([math.tanh(v) for v in a._data]),
        sign=lambda a: _FakeNdArray(
            [0.0 if v == 0.0 else (1.0 if v > 0.0 else -1.0) for v in a._data]
        ),
        round=lambda a: _FakeNdArray([round(v) for v in a._data]),
        where=lambda cond, x, y: _FakeNdArray(
            [
                (x._data[i] if isinstance(x, _FakeNdArray) else float(x))
                if cond._data[i]
                else (y._data[i] if isinstance(y, _FakeNdArray) else float(y))
                for i in range(len(cond._data))
            ]
        ),
        sqrt=lambda a: (
            _FakeNdArray([math.sqrt(v) for v in a._data])
            if isinstance(a, _FakeNdArray)
            else math.sqrt(float(a))
        ),
        sum=lambda a: sum(a._data),
        mean=lambda a: sum(a._data) / float(len(a._data)),
        max=lambda a: max(a._data),
        abs=lambda a: _FakeNdArray([abs(v) for v in a._data]),
        maximum=lambda a, b: _FakeNdArray([max(v, b) for v in a._data]),
        power=lambda a, p: (
            _FakeNdArray([float(a) ** v for v in p._data])
            if isinstance(p, _FakeNdArray)
            else _FakeNdArray([v**p for v in a._data])
        ),
        clip=lambda a, lo, hi: _FakeNdArray([min(hi, max(lo, v)) for v in a._data]),
        pad=lambda a, pw, mode="constant": _FakeNdArray([0.0] * pw[0] + a._data + [0.0] * pw[1]),
        nan_to_num=lambda a, nan=0.0, posinf=1.0, neginf=-1.0: _FakeNdArray(
            [
                nan
                if math.isnan(v)
                else (posinf if v == float("inf") else neginf)
                if not math.isfinite(v)
                else v
                for v in a._data
            ]
        ),
        random=types.SimpleNamespace(default_rng=_FakeNpRng),
        fft=types.SimpleNamespace(rfft=_rfft, irfft=_irfft, rfftfreq=_rfftfreq),
    )


def _rng(seed: int) -> random.Random:
    return random.Random(seed)  # noqa: S311


def _sine_wave(
    freq_hz: float,
    duration_s: float = 0.25,
    sr: int = 16_000,
    amp: float = 0.5,
) -> list[float]:
    n = int(round(duration_s * sr))
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / float(sr)) for i in range(n)]


# ---------------------------------------------------------------------------
# 1. Zero Heavy Top-Level Imports
# ---------------------------------------------------------------------------


class TestZeroHeavyImports:
    def test_import_augment_loads_no_heavy_ml_or_scientific_deps(self) -> None:
        heavy = ("numpy", "scipy", "torch", "soundfile", "transformers")
        code = (
            "import sys, quraq.data.augment; "
            f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
            "assert not loaded, f'Heavy deps imported: {loaded}'"
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Config Validation
# ---------------------------------------------------------------------------


class TestAudioAugmentConfig:
    def test_defaults_and_frozen(self) -> None:
        cfg = AudioAugmentConfig()
        assert cfg.prob == 0.0
        assert cfg.speed_prob == 0.5
        assert cfg.speed_min == 0.90
        assert cfg.speed_max == 1.10
        assert cfg.noise_prob == 0.6
        assert cfg.snr_db_min == 6.0
        assert cfg.snr_db_max == 24.0
        assert cfg.bandpass_prob == 0.25
        assert cfg.reverb_prob == 0.30
        assert cfg.gain_prob == 0.50
        assert cfg.gain_db_min == -6.0
        assert cfg.gain_db_max == 6.0
        assert cfg.time_drop_prob == 0.20
        assert cfg.max_drop_chunks == 2
        assert cfg.max_drop_ratio == 0.08
        assert cfg.telephony_codec_prob == 0.0
        assert cfg.telephony_codecs == ("g711_ulaw", "g711_alaw", "gsm_narrowband")
        assert cfg.speakerphone_echo_prob == 0.0
        assert cfg.echo_delay_ms_min == 25.0
        assert cfg.echo_delay_ms_max == 90.0
        assert cfg.echo_attenuation_db_min == 12.0
        assert cfg.echo_attenuation_db_max == 24.0
        assert cfg.voip_plc_prob == 0.0
        assert cfg.voip_max_bursts == 3
        assert cfg.voip_burst_ms_min == 20.0
        assert cfg.voip_burst_ms_max == 60.0
        assert cfg.max_output_duration_s == 30.0

        with pytest.raises(AttributeError):
            cfg.prob = 0.5  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"prob": -0.01},
            {"prob": 1.01},
            {"prob": float("nan")},
            {"prob": True},
            {"speed_prob": -0.1},
            {"speed_prob": 1.5},
            {"speed_min": 0.0},
            {"speed_min": -0.5},
            {"speed_min": 0.01},
            {"speed_max": 25.0},
            {"speed_min": 1.2, "speed_max": 1.0},
            {"noise_prob": float("inf")},
            {"snr_db_min": -121.0},
            {"snr_db_max": 121.0},
            {"snr_db_min": 25.0, "snr_db_max": 10.0},
            {"snr_db_min": float("nan")},
            {"bandpass_prob": -0.5},
            {"reverb_prob": 1.2},
            {"gain_prob": -0.1},
            {"gain_db_min": -121.0},
            {"gain_db_max": 121.0},
            {"gain_db_min": 6.0, "gain_db_max": -6.0},
            {"time_drop_prob": 2.0},
            {"max_drop_chunks": -1},
            {"max_drop_chunks": True},
            {"max_drop_ratio": -0.01},
            {"max_drop_ratio": 1.1},
            {"telephony_codec_prob": -0.01},
            {"telephony_codec_prob": 1.01},
            {"telephony_codec_prob": float("nan")},
            {"telephony_codec_prob": True},
            {"telephony_codecs": ()},
            {"telephony_codecs": ("opus",)},
            {"telephony_codecs": ("g711_ulaw", "unknown")},
            {"telephony_codecs": ["g711_ulaw"]},
            {"telephony_codecs": "g711_ulaw"},
            {"telephony_codecs": (123,)},
            {"speakerphone_echo_prob": -0.1},
            {"speakerphone_echo_prob": 1.1},
            {"speakerphone_echo_prob": float("inf")},
            {"echo_delay_ms_min": 4.9},
            {"echo_delay_ms_min": 251.0},
            {"echo_delay_ms_min": float("nan")},
            {"echo_delay_ms_min": True},
            {"echo_delay_ms_max": 4.9},
            {"echo_delay_ms_max": 251.0},
            {"echo_delay_ms_min": 100.0, "echo_delay_ms_max": 50.0},
            {"echo_attenuation_db_min": 2.9},
            {"echo_attenuation_db_min": 40.1},
            {"echo_attenuation_db_max": 2.9},
            {"echo_attenuation_db_max": 40.1},
            {"echo_attenuation_db_min": 30.0, "echo_attenuation_db_max": 10.0},
            {"voip_plc_prob": -0.1},
            {"voip_plc_prob": 1.2},
            {"voip_max_bursts": 0},
            {"voip_max_bursts": 11},
            {"voip_max_bursts": True},
            {"voip_max_bursts": 2.5},
            {"voip_burst_ms_min": 4.9},
            {"voip_burst_ms_min": 201.0},
            {"voip_burst_ms_max": 4.9},
            {"voip_burst_ms_max": 201.0},
            {"voip_burst_ms_min": 80.0, "voip_burst_ms_max": 40.0},
            {"max_output_duration_s": 0.0},
            {"max_output_duration_s": -5.0},
            {"max_output_duration_s": float("inf")},
        ],
    )
    def test_invalid_configs_rejected(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            AudioAugmentConfig(**kwargs)

    def test_extreme_safe_boundary_configs_accepted(self) -> None:
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_min=0.05,
            speed_max=20.0,
            snr_db_min=-120.0,
            snr_db_max=120.0,
            gain_db_min=-120.0,
            gain_db_max=120.0,
            telephony_codec_prob=1.0,
            telephony_codecs=("g711_alaw",),
            speakerphone_echo_prob=1.0,
            echo_delay_ms_min=5.0,
            echo_delay_ms_max=250.0,
            echo_attenuation_db_min=3.0,
            echo_attenuation_db_max=40.0,
            voip_plc_prob=1.0,
            voip_max_bursts=10,
            voip_burst_ms_min=5.0,
            voip_burst_ms_max=200.0,
        )
        assert cfg.speed_min == 0.05
        assert cfg.speed_max == 20.0
        assert cfg.snr_db_min == -120.0
        assert cfg.snr_db_max == 120.0
        assert cfg.gain_db_min == -120.0
        assert cfg.gain_db_max == 120.0
        assert cfg.echo_delay_ms_min == 5.0
        assert cfg.echo_delay_ms_max == 250.0
        assert cfg.echo_attenuation_db_min == 3.0
        assert cfg.echo_attenuation_db_max == 40.0
        assert cfg.voip_max_bursts == 10
        assert cfg.voip_burst_ms_min == 5.0
        assert cfg.voip_burst_ms_max == 200.0

    def test_preset_factories_and_validation(self) -> None:
        eval_cfg = AudioAugmentConfig.telephony_eval_preset()
        assert eval_cfg.prob == 1.0
        assert eval_cfg.speed_prob == 0.0
        assert eval_cfg.reverb_prob == 0.0
        assert eval_cfg.bandpass_prob == 0.0
        assert eval_cfg.gain_prob == 0.0
        assert eval_cfg.time_drop_prob == 0.0
        assert eval_cfg.telephony_codec_prob == 1.0
        assert eval_cfg.telephony_codecs == ("g711_ulaw",)
        assert eval_cfg.noise_prob == 1.0
        assert eval_cfg.snr_db_min == 16.0
        assert eval_cfg.snr_db_max == 16.0
        assert eval_cfg.speakerphone_echo_prob == 0.35
        assert eval_cfg.voip_plc_prob == 0.25

        custom_eval = AudioAugmentConfig.telephony_eval_preset(codec="g711_alaw", snr_db=10.0)
        assert custom_eval.telephony_codecs == ("g711_alaw",)
        assert custom_eval.snr_db_min == 10.0
        assert custom_eval.snr_db_max == 10.0

        with pytest.raises(ValueError, match="unsupported"):
            AudioAugmentConfig.telephony_eval_preset(codec="opus")
        with pytest.raises(ValueError, match="snr_db_min"):
            AudioAugmentConfig.telephony_eval_preset(snr_db=float("nan"))

        train_cfg = AudioAugmentConfig.training_robust_preset()
        assert train_cfg.prob == 0.30
        assert train_cfg.speed_prob == 0.4
        assert train_cfg.noise_prob == 0.5
        assert train_cfg.snr_db_min == 8.0
        assert train_cfg.snr_db_max == 24.0
        assert train_cfg.reverb_prob == 0.25
        assert train_cfg.bandpass_prob == 0.15
        assert train_cfg.telephony_codec_prob == 0.35
        assert train_cfg.telephony_codecs == ("g711_ulaw", "g711_alaw", "gsm_narrowband")
        assert train_cfg.speakerphone_echo_prob == 0.20
        assert train_cfg.voip_plc_prob == 0.15
        assert train_cfg.gain_prob == 0.4
        assert train_cfg.time_drop_prob == 0.15

        with pytest.raises(ValueError, match="prob"):
            AudioAugmentConfig.training_robust_preset(prob=1.5)


class TestSpecAugmentConfig:
    def test_defaults_and_frozen(self) -> None:
        cfg = SpecAugmentConfig()
        assert cfg.prob == 1.0
        assert cfg.num_freq_masks == 2
        assert cfg.max_freq_width == 16
        assert cfg.num_time_masks == 2
        assert cfg.max_time_ratio == 0.10
        assert cfg.max_time_width == 80

        with pytest.raises(AttributeError):
            cfg.num_freq_masks = 3  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"prob": -0.1},
            {"prob": 1.1},
            {"prob": float("nan")},
            {"prob": False},
            {"num_freq_masks": -1},
            {"num_freq_masks": True},
            {"max_freq_width": -1},
            {"num_time_masks": -1},
            {"max_time_ratio": -0.05},
            {"max_time_ratio": 1.05},
            {"max_time_ratio": float("inf")},
            {"max_time_width": -2},
        ],
    )
    def test_invalid_configs_rejected(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            SpecAugmentConfig(**kwargs)


# ---------------------------------------------------------------------------
# 3. Waveform Augmentation Core Invariants & Individual DSP Transforms
# ---------------------------------------------------------------------------


class TestAugmentWaveform:
    @pytest.fixture(autouse=True)
    def _force_pure_python_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Guarantee pure-Python backend coverage even when numpy/scipy are installed."""
        monkeypatch.setattr(aug_mod, "_try_import", lambda _name: None)

    def test_input_validation_fail_closed(self) -> None:
        cfg = AudioAugmentConfig(prob=1.0)
        valid = [0.1] * 400

        with pytest.raises(ValueError, match="AudioAugmentConfig"):
            augment_waveform(valid, 16_000, "not-a-config")  # type: ignore[arg-type]
        for bad_sr in (0, -16_000, True, 16000.5):
            with pytest.raises(ValueError, match="sample_rate"):
                augment_waveform(valid, bad_sr, cfg)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="MIN_AUDIO_SAMPLES"):
            augment_waveform(
                valid, 16_000, AudioAugmentConfig(prob=1.0, max_output_duration_s=0.005)
            )
        with pytest.raises(ValueError, match="non-empty"):
            augment_waveform([], 16_000, cfg)
        with pytest.raises(ValueError):
            augment_waveform([[0.1, 0.2]], 16_000, cfg)
        with pytest.raises(ValueError, match="string/bytes"):
            augment_waveform("not-audio", 16_000, cfg)
        with pytest.raises(ValueError, match="finite"):
            augment_waveform([0.1, float("nan"), 0.2], 16_000, cfg)
        with pytest.raises(ValueError, match="finite"):
            augment_waveform([0.1, float("inf"), 0.2], 16_000, cfg)
        with pytest.raises(ValueError, match="finite"):
            augment_waveform([0.1, float("-inf"), 0.2], 16_000, cfg)
        with pytest.raises(ValueError):
            augment_waveform([0.1, True, 0.2], 16_000, cfg)

    def test_prob_zero_returns_untouched_copy_without_mutation(self) -> None:
        src = _sine_wave(440.0, duration_s=0.05)
        snapshot = list(src)
        out = augment_waveform(src, 16_000, AudioAugmentConfig(prob=0.0), rng=_rng(7))
        assert out == snapshot
        assert out is not src
        out[0] = 0.999
        assert src == snapshot

        # Array('f') container also preserved as distinct copy.
        arr_in = array.array("f", src)
        arr_out = augment_waveform(arr_in, 16_000, AudioAugmentConfig(prob=0.0))
        assert isinstance(arr_out, array.array)
        assert arr_out is not arr_in
        assert list(arr_out) == pytest.approx(list(arr_in))

    def test_full_pipeline_determinism_non_mutation_and_bounds(self) -> None:
        src = _sine_wave(600.0, duration_s=0.25, amp=0.6)
        snapshot = list(src)
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            noise_prob=1.0,
            bandpass_prob=1.0,
            reverb_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
            max_output_duration_s=1.0,
        )

        out_a = augment_waveform(src, 16_000, cfg, rng=_rng(1234))
        out_b = augment_waveform(src, 16_000, cfg, rng=_rng(1234))
        out_c = augment_waveform(src, 16_000, cfg, rng=_rng(5678))

        assert src == snapshot  # Never mutates input
        assert out_a == out_b  # Exact determinism
        assert out_a != out_c  # Distinct seeds produce diverse outputs
        assert MIN_AUDIO_SAMPLES <= len(out_a) <= 16_000
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out_a)

    def test_short_clip_padded_to_min_samples_and_stretched_clip_clamped_to_max_duration(
        self,
    ) -> None:
        # 50-sample clip must be padded to >= 160 samples when augmented.
        short_in = [0.2] * 50
        cfg_short = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )
        short_out = augment_waveform(short_in, 16_000, cfg_short, rng=_rng(1))
        assert len(short_out) == MIN_AUDIO_SAMPLES

        # 0.10s clip (1600 samples) slowed down by 0.5x would be 3200 samples,
        # but max_output_duration_s=0.10 must clamp strictly to <= 1600 samples!
        long_in = _sine_wave(440.0, duration_s=0.10)
        cfg_clamp = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            speed_min=0.5,
            speed_max=0.5,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            max_output_duration_s=0.10,
        )
        clamped = augment_waveform(long_in, 16_000, cfg_clamp, rng=_rng(2))
        assert MIN_AUDIO_SAMPLES <= len(clamped) <= 1600

    def test_speed_perturbation_lengths(self) -> None:
        src = _sine_wave(300.0, duration_s=0.20)  # 3200 samples
        cfg_fast = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            speed_min=1.1,
            speed_max=1.1,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )
        cfg_slow = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            speed_min=0.9,
            speed_max=0.9,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )
        fast_out = augment_waveform(src, 16_000, cfg_fast, rng=_rng(0))
        slow_out = augment_waveform(src, 16_000, cfg_slow, rng=_rng(0))
        assert len(fast_out) < len(src) < len(slow_out)

    def test_colored_noise_snr_and_silence_safety(self) -> None:
        src = _sine_wave(500.0, duration_s=0.20, amp=0.5)
        cfg_low_snr = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=1.0,
            snr_db_min=6.0,
            snr_db_max=6.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )
        cfg_high_snr = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=1.0,
            snr_db_min=24.0,
            snr_db_max=24.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )

        # Exercise multiple seeds so white/pink/brown/speech_modulated are all covered.
        low_deltas = []
        high_deltas = []
        for seed in range(12):
            out_low = augment_waveform(src, 16_000, cfg_low_snr, rng=_rng(seed))
            out_high = augment_waveform(src, 16_000, cfg_high_snr, rng=_rng(seed))
            rms_low = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(out_low, src, strict=True)) / len(src)
            )
            rms_high = math.sqrt(
                sum((a - b) ** 2 for a, b in zip(out_high, src, strict=True)) / len(src)
            )
            low_deltas.append(rms_low)
            high_deltas.append(rms_high)
        assert min(low_deltas) > max(high_deltas)

        # All-zero silence must remain finite and tiny without division-by-zero.
        silence = [0.0] * 1600
        out_sil = augment_waveform(silence, 16_000, cfg_low_snr, rng=_rng(42))
        assert all(math.isfinite(x) and abs(x) < 0.01 for x in out_sil)

    def test_bandpass_reverb_gain_and_time_drop_transforms(self) -> None:
        # 1. Bandpass attenuates DC offset significantly while passing 1 kHz.
        dc_plus_tone = [
            0.4 + 0.3 * math.sin(2.0 * math.pi * 1000.0 * i / 16_000.0) for i in range(3200)
        ]
        cfg_bp = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=1.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )
        bp_out = augment_waveform(dc_plus_tone, 16_000, cfg_bp, rng=_rng(3))
        assert len(bp_out) == len(dc_plus_tone)
        # Steady-state mean after transient should be near 0 (DC removed).
        assert abs(sum(bp_out[800:]) / len(bp_out[800:])) < 0.05

        # 2. Reverb adds decaying tail after impulse and preserves peak <= original peak.
        impulse = [0.0] * 3200
        impulse[10] = 0.8
        cfg_rev = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=1.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
        )
        rev_out = augment_waveform(impulse, 16_000, cfg_rev, rng=_rng(5))
        assert max(abs(x) for x in rev_out) <= 0.8 + 1e-6
        assert any(abs(x) > 1e-5 for x in rev_out[50:])

        # 3. Gain clips safely to [-1.0, 1.0] even at huge boost.
        tone = _sine_wave(440.0, duration_s=0.05, amp=0.5)
        cfg_gain = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=1.0,
            gain_db_min=30.0,
            gain_db_max=30.0,
            time_drop_prob=0.0,
        )
        gained = augment_waveform(tone, 16_000, cfg_gain, rng=_rng(1))
        assert max(abs(x) for x in gained) == pytest.approx(1.0)

        # 4. Time-drop zeroes at least one sample and at most max_drop_ratio of clip.
        nonzero = [0.5] * 2000
        cfg_drop = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=1.0,
            max_drop_chunks=2,
            max_drop_ratio=0.08,
        )
        dropped = augment_waveform(nonzero, 16_000, cfg_drop, rng=_rng(9))
        zero_count = sum(1 for x in dropped if x == 0.0)
        assert 1 <= zero_count <= int(len(nonzero) * 0.08)

    @pytest.mark.parametrize("sr", [500, 1_000, 8_000])
    def test_low_sample_rates_and_full_6_stage_silence_python(self, sr: int) -> None:
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            noise_prob=1.0,
            bandpass_prob=1.0,
            reverb_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
            max_output_duration_s=5.0,
        )
        max_samples = int(math.floor(cfg.max_output_duration_s * float(sr) + 1e-9))
        tone = _sine_wave(200.0, duration_s=0.5, sr=sr, amp=0.4)
        out = augment_waveform(tone, sr, cfg, rng=_rng(17))
        assert isinstance(out, list)
        assert MIN_AUDIO_SAMPLES <= len(out) <= max_samples
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out)

        # Full 6-stage pipeline on all-zero silent clip must remain finite and bounded.
        silent = [0.0] * max(MIN_AUDIO_SAMPLES, sr // 2)
        out_sil = augment_waveform(silent, sr, cfg, rng=_rng(23))
        assert isinstance(out_sil, list)
        assert MIN_AUDIO_SAMPLES <= len(out_sil) <= max_samples
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out_sil)

    def test_extreme_snr_and_speed_boundaries_no_overflow_and_nan_to_num_parity(self) -> None:
        cfg_ext = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            speed_min=0.05,
            speed_max=0.05,
            noise_prob=1.0,
            snr_db_min=-120.0,
            snr_db_max=120.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=1.0,
            gain_db_min=-120.0,
            gain_db_max=120.0,
            time_drop_prob=0.0,
            max_output_duration_s=0.2,
        )
        src = _sine_wave(440.0, duration_s=0.05, sr=16_000, amp=0.5)
        out = augment_waveform(src, 16_000, cfg_ext, rng=_rng(31))
        assert MIN_AUDIO_SAMPLES <= len(out) <= 3200
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out)

        # Speed length helper clamps non-finite/huge ratios safely.
        assert aug_mod._compute_speed_output_len(1000, 1e-320, 480_000) == 480_000

        # Pure-Python final sanitizer maps NaN -> 0.0, +inf -> 1.0, -inf -> -1.0 (NumPy parity).
        cfg_gain_inf = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=1.0,
            gain_db_min=120.0,
            gain_db_max=120.0,
            time_drop_prob=0.0,
        )
        huge = [1e306, -1e306] + [0.0] * 158
        sanitized = augment_waveform(huge, 16_000, cfg_gain_inf, rng=_rng(0))
        assert sanitized[0] == 1.0
        assert sanitized[1] == -1.0
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in sanitized)


class TestAugmentWaveformNumpyAndScipyPaths:
    def test_numpy_backend_with_and_without_scipy_signal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_np = _build_fake_numpy_module()
        scipy_calls: list[str] = []

        def _fake_butter(
            order: int, wn: list[float], btype: str = "bandpass", output: str = "sos"
        ) -> tuple[Any, ...]:
            assert isinstance(wn, list)
            assert len(wn) == 2
            assert 0.0 < wn[0] < wn[1] < 1.0
            scipy_calls.append("butter")
            return ("sos", order, wn, btype, output)

        fake_scipy_sig = types.SimpleNamespace(
            fftconvolve=lambda x, h, mode="full": (
                scipy_calls.append("fftconvolve") or _FakeNdArray(x.tolist() + [0.0] * (len(h) - 1))
            ),
            butter=_fake_butter,
            sosfilt=lambda sos, x: scipy_calls.append("sosfilt") or x,
            resample_poly=lambda x, up, down: (
                scipy_calls.append("resample_poly")
                or _FakeNdArray(
                    [
                        x.tolist()[min(len(x) - 1, int(round(i * down / float(up))))]
                        for i in range(max(1, int(round(len(x) * up / float(down)))))
                    ]
                )
            ),
        )

        # 1. With both fake numpy and fake scipy.signal
        def _import_with_scipy(name: str) -> Any | None:
            if name == "numpy":
                return fake_np
            if name == "scipy.signal":
                return fake_scipy_sig
            return None

        monkeypatch.setattr(aug_mod, "_try_import", _import_with_scipy)

        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            noise_prob=1.0,
            bandpass_prob=1.0,
            reverb_prob=1.0,
            speakerphone_echo_prob=1.0,
            telephony_codec_prob=1.0,
            telephony_codecs=("g711_ulaw",),
            voip_plc_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
            max_output_duration_s=1.0,
        )
        wav = _FakeNdArray(_sine_wave(440.0, duration_s=0.10, amp=0.5), dtype_name="float64")
        orig_snapshot = wav.tolist()

        out_a = augment_waveform(wav, 16_000, cfg, rng=_rng(42))
        out_b = augment_waveform(wav, 16_000, cfg, rng=_rng(42))
        assert isinstance(out_a, _FakeNdArray)
        assert out_a.dtype.name == "float32"
        assert wav.tolist() == orig_snapshot  # Input never mutated
        assert out_a.tolist() == out_b.tolist()  # Exact determinism
        assert "fftconvolve" in scipy_calls
        assert "butter" in scipy_calls
        assert "sosfilt" in scipy_calls
        assert "resample_poly" in scipy_calls
        assert MIN_AUDIO_SAMPLES <= len(out_a) <= 16_000
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out_a.tolist())

        # All 3 telephony codecs + presets work through the fake NumPy+SciPy path.
        for codec in ("g711_ulaw", "g711_alaw", "gsm_narrowband"):
            scipy_calls.clear()
            eval_cfg = AudioAugmentConfig.telephony_eval_preset(codec=codec, snr_db=16.0)
            eval_out = augment_waveform(wav, 16_000, eval_cfg, rng=_rng(7))
            assert isinstance(eval_out, _FakeNdArray)
            assert eval_out.dtype.name == "float32"
            assert len(eval_out) == len(wav)
            assert "resample_poly" in scipy_calls
            assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in eval_out.tolist())

            scipy_calls.clear()
            wav_8k = _FakeNdArray(_sine_wave(1000.0, duration_s=0.10, sr=8_000, amp=0.5))
            eval_8k = augment_waveform(wav_8k, 8_000, eval_cfg, rng=_rng(7))
            assert len(eval_8k) == len(wav_8k)
            assert "resample_poly" not in scipy_calls

        # Container preservation with numpy: list/tuple -> list, array('f') -> array('f')
        list_in = list(orig_snapshot)
        list_noop = augment_waveform(list_in, 16_000, AudioAugmentConfig(prob=0.0), rng=_rng(1))
        assert isinstance(list_noop, list)
        assert list_noop == orig_snapshot
        assert list_noop is not list_in
        list_aug = augment_waveform(list_in, 16_000, cfg, rng=_rng(42))
        assert isinstance(list_aug, list)
        assert MIN_AUDIO_SAMPLES <= len(list_aug) <= 16_000

        tuple_aug = augment_waveform(tuple(orig_snapshot), 16_000, cfg, rng=_rng(42))
        assert isinstance(tuple_aug, list)
        assert tuple_aug == list_aug

        arr_in = array.array("f", orig_snapshot)
        arr_noop = augment_waveform(arr_in, 16_000, AudioAugmentConfig(prob=0.0), rng=_rng(1))
        assert isinstance(arr_noop, array.array)
        assert arr_noop.typecode == "f"
        assert arr_noop is not arr_in
        assert list(arr_noop) == pytest.approx(list(arr_in))
        arr_aug = augment_waveform(arr_in, 16_000, cfg, rng=_rng(42))
        assert isinstance(arr_aug, array.array)
        assert arr_aug.typecode == "f"
        assert MIN_AUDIO_SAMPLES <= len(arr_aug) <= 16_000

        # Low sample rates (500, 1000, 8000 Hz) + full 6-stage silence on NumPy+SciPy path.
        for low_sr in (500, 1_000, 8_000):
            low_cfg = AudioAugmentConfig(
                prob=1.0,
                speed_prob=1.0,
                noise_prob=1.0,
                bandpass_prob=1.0,
                reverb_prob=1.0,
                gain_prob=1.0,
                time_drop_prob=1.0,
                max_output_duration_s=5.0,
            )
            max_len = int(math.floor(low_cfg.max_output_duration_s * float(low_sr) + 1e-9))
            low_wav = _FakeNdArray(_sine_wave(200.0, duration_s=0.5, sr=low_sr, amp=0.4))
            low_out = augment_waveform(low_wav, low_sr, low_cfg, rng=_rng(19))
            assert isinstance(low_out, _FakeNdArray)
            assert low_out.dtype.name == "float32"
            assert MIN_AUDIO_SAMPLES <= len(low_out) <= max_len
            assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in low_out.tolist())

            sil_wav = _FakeNdArray([0.0] * max(MIN_AUDIO_SAMPLES, low_sr // 2))
            sil_out = augment_waveform(sil_wav, low_sr, low_cfg, rng=_rng(29))
            assert isinstance(sil_out, _FakeNdArray)
            assert sil_out.dtype.name == "float32"
            assert MIN_AUDIO_SAMPLES <= len(sil_out) <= max_len
            assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in sil_out.tolist())

        # 2. Without scipy.signal -> safe NumPy FFT fallback (tone + full 6-stage silence)
        scipy_calls.clear()
        monkeypatch.setattr(
            aug_mod, "_try_import", lambda name: fake_np if name == "numpy" else None
        )
        out_no_scipy = augment_waveform(wav, 16_000, cfg, rng=_rng(42))
        assert isinstance(out_no_scipy, _FakeNdArray)
        assert out_no_scipy.dtype.name == "float32"
        assert scipy_calls == []
        assert MIN_AUDIO_SAMPLES <= len(out_no_scipy) <= 16_000
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out_no_scipy.tolist())

        sil_no_scipy = augment_waveform(_FakeNdArray([0.0] * 1600), 16_000, cfg, rng=_rng(42))
        assert isinstance(sil_no_scipy, _FakeNdArray)
        assert sil_no_scipy.dtype.name == "float32"
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in sil_no_scipy.tolist())

        # 3. Validation failures on NumPy path (2D, empty, bool dtype, NaN, prob=0 copy)
        with pytest.raises(ValueError, match="1D"):
            augment_waveform(_FakeNdArray([[0.1, 0.2]], ndim=2), 16_000, cfg)
        with pytest.raises(ValueError, match="non-empty"):
            augment_waveform(_FakeNdArray([]), 16_000, cfg)
        with pytest.raises(ValueError, match="real numeric dtype"):
            augment_waveform(_FakeNdArray([1, 0], dtype_kind="b"), 16_000, cfg)
        with pytest.raises(ValueError, match="finite"):
            augment_waveform(_FakeNdArray([0.1, float("nan")]), 16_000, cfg)
        with pytest.raises(ValueError, match="real finite number"):
            augment_waveform([0.1, True], 16_000, cfg)

        unchanged = augment_waveform(wav, 16_000, AudioAugmentConfig(prob=0.0))
        assert unchanged is not wav
        assert unchanged.dtype.name == "float32"
        assert unchanged.tolist() == orig_snapshot


def _tone_magnitude(samples: list[float], freq_hz: float, sr: int) -> float:
    """Compute normalized DFT amplitude at ``freq_hz`` without external dependencies."""
    n = len(samples)
    if n == 0:
        return 0.0
    two_pi_f = 2.0 * math.pi * freq_hz / float(sr)
    re = sum(x * math.cos(two_pi_f * i) for i, x in enumerate(samples))
    im = sum(x * math.sin(two_pi_f * i) for i, x in enumerate(samples))
    return 2.0 * math.hypot(re, im) / float(n)


def _sqnr_db(ref: list[float], test: list[float]) -> float:
    sig_pow = sum(x * x for x in ref)
    err_pow = sum((a - b) ** 2 for a, b in zip(ref, test, strict=True))
    if err_pow <= 1e-24:
        return 120.0
    return 10.0 * math.log10(sig_pow / err_pow)


class TestTelephonyDegradation:
    @pytest.fixture(autouse=True)
    def _force_pure_python_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(aug_mod, "_try_import", lambda _name: None)

    def test_g711_ulaw_alaw_and_gsm_roundtrip_silence_and_clipping(self) -> None:
        sweep = [-1.5, -1.0, -0.5, -0.1, -0.005, 0.0, 0.005, 0.1, 0.5, 1.0, 1.5]
        for fn in (aug_mod._g711_ulaw_python, aug_mod._g711_alaw_python):
            out = fn(sweep)
            assert len(out) == len(sweep)
            assert out[5] == 0.0
            assert out[0] == pytest.approx(-1.0)
            assert out[1] == pytest.approx(-1.0)
            assert out[9] == pytest.approx(1.0)
            assert out[10] == pytest.approx(1.0)
            assert all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in out)
            for src_val, dec_val in zip(sweep[2:-2], out[2:-2], strict=True):
                assert abs(dec_val - src_val) < 0.025

        gsm_sweep = aug_mod._gsm_narrowband_python(sweep)
        assert len(gsm_sweep) == len(sweep)
        assert all(math.isfinite(v) and -1.0 <= v <= 1.0 for v in gsm_sweep)
        assert aug_mod._gsm_narrowband_python([0.0, 0.0]) == [0.0, 0.0]

        # Quantization noise floor check on 1 kHz speech-band sine wave.
        tone = _sine_wave(1000.0, duration_s=0.10, sr=8_000, amp=0.5)
        ulaw = aug_mod._g711_ulaw_python(tone)
        alaw = aug_mod._g711_alaw_python(tone)
        gsm = aug_mod._gsm_narrowband_python(tone)
        assert 30.0 < _sqnr_db(tone, ulaw) < 50.0
        assert 30.0 < _sqnr_db(tone, alaw) < 50.0
        assert _sqnr_db(tone, gsm) < _sqnr_db(tone, ulaw)

        # All-zero silence remains exact 0.0 for all three codecs.
        zeros = [0.0] * 320
        assert aug_mod._g711_ulaw_python(zeros) == zeros
        assert aug_mod._g711_alaw_python(zeros) == zeros
        assert aug_mod._gsm_narrowband_python(zeros) == zeros

    @pytest.mark.parametrize("codec", ["g711_ulaw", "g711_alaw", "gsm_narrowband"])
    def test_telephony_codec_attenuates_6khz_and_preserves_1khz(self, codec: str) -> None:
        sr = 16_000
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            telephony_codec_prob=1.0,
            telephony_codecs=(codec,),
        )
        tone_1k = _sine_wave(1000.0, duration_s=0.25, sr=sr, amp=0.5)
        tone_6k = _sine_wave(6000.0, duration_s=0.25, sr=sr, amp=0.5)
        mixed = [a + b for a, b in zip(tone_1k, tone_6k, strict=True)]

        out_1k = augment_waveform(tone_1k, sr, cfg, rng=_rng(1))
        out_6k = augment_waveform(tone_6k, sr, cfg, rng=_rng(1))
        out_mix = augment_waveform(mixed, sr, cfg, rng=_rng(1))
        assert len(out_1k) == len(tone_1k)
        assert len(out_6k) == len(tone_6k)

        tail_start = 800  # Skip 50 ms filter turn-on transient.
        mag_1k = _tone_magnitude(out_1k[tail_start:], 1000.0, sr)
        mag_6k = _tone_magnitude(out_6k[tail_start:], 6000.0, sr)
        assert mag_1k > 0.25
        assert mag_6k < 0.02

        mix_1k = _tone_magnitude(out_mix[tail_start:], 1000.0, sr)
        mix_6k = _tone_magnitude(out_mix[tail_start:], 6000.0, sr)
        assert mix_1k > 0.20
        assert mix_6k / mix_1k < 0.05

    @pytest.mark.parametrize("sr", [500, 1_000, 8_000, 16_000])
    def test_low_sample_rates_silence_and_tiny_160_sample_clips(self, sr: int) -> None:
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            telephony_codec_prob=1.0,
            speakerphone_echo_prob=1.0,
            voip_plc_prob=1.0,
            max_output_duration_s=5.0,
        )
        # All-zero silence + tiny 160-sample clips must never crash or produce NaN/inf.
        for wav in ([0.0] * max(MIN_AUDIO_SAMPLES, sr // 2), [0.0] * 160, [0.3] * 160):
            out = augment_waveform(wav, sr, cfg, rng=_rng(13))
            assert len(out) == len(wav)
            assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out)

    def test_speakerphone_echo_delay_correlation_and_peak_safety(self) -> None:
        sr = 16_000
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            speakerphone_echo_prob=1.0,
            echo_delay_ms_min=40.0,
            echo_delay_ms_max=40.0,
            echo_attenuation_db_min=12.0,
            echo_attenuation_db_max=12.0,
        )
        impulse = [0.0] * 3200
        impulse[100] = 0.8
        out = augment_waveform(impulse, sr, cfg, rng=_rng(5))
        assert max(abs(x) for x in out) <= 0.8 + 1e-6

        delay_samples = 640
        expected_gain1 = 10.0 ** (-12.0 / 20.0)
        expected_gain2 = 10.0 ** (-18.0 / 20.0)
        assert out[100 + delay_samples] / out[100] == pytest.approx(expected_gain1, rel=1e-4)
        assert out[100 + 2 * delay_samples] / out[100] == pytest.approx(expected_gain2, rel=1e-4)

        # Correlation check on a short burst.
        burst = [0.0] * 4000
        rng_src = _rng(99)
        for idx in range(200, 320):
            burst[idx] = 0.4 * rng_src.uniform(-1.0, 1.0)
        echoed = augment_waveform(burst, sr, cfg, rng=_rng(5))
        lags = (200, 400, delay_samples, 900)
        corrs = {
            lag: sum(burst[i] * echoed[i + lag] for i in range(len(burst) - lag)) for lag in lags
        }
        assert max(corrs, key=lambda k: corrs[k]) == delay_samples

        # Short clip where delay exceeds length returns untouched copy.
        short_clip = [0.25] * 200
        short_out = augment_waveform(short_clip, sr, cfg, rng=_rng(5))
        assert short_out == short_clip

    def test_voip_plc_dropout_cap_ramps_and_determinism(self) -> None:
        sr = 16_000
        cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            voip_plc_prob=1.0,
            voip_max_bursts=5,
            voip_burst_ms_min=20.0,
            voip_burst_ms_max=60.0,
        )
        const_wav = [0.5] * 32_000  # 2.0 seconds
        out_a = augment_waveform(const_wav, sr, cfg, rng=_rng(77))
        out_b = augment_waveform(const_wav, sr, cfg, rng=_rng(77))
        assert out_a == out_b

        saw_ramp = False
        for seed in range(20):
            out = augment_waveform(const_wav, sr, cfg, rng=_rng(seed))
            dropped = sum(1 for x in out if x < 0.4999)
            assert 1 <= dropped <= int(len(const_wav) * 0.15)
            assert any(x <= 0.05 * 0.5 + 1e-6 for x in out)
            if any(0.05 * 0.5 + 1e-4 < x < 0.49 for x in out):
                saw_ramp = True
        assert saw_ramp

        # Tiny 160-sample clip (10 ms) still obeys strict <= 15% cap (<= 24 samples).
        tiny = [0.5] * 160
        tiny_out = augment_waveform(tiny, sr, cfg, rng=_rng(3))
        tiny_dropped = sum(1 for x in tiny_out if x < 0.4999)
        assert 1 <= tiny_dropped <= int(160 * 0.15)

        # Silence stays exact zero.
        silent = [0.0] * 3200
        assert augment_waveform(silent, sr, cfg, rng=_rng(3)) == silent

    def test_presets_end_to_end_and_container_preservation(self) -> None:
        sr = 16_000
        src_list = _sine_wave(800.0, duration_s=0.25, sr=sr, amp=0.5)
        snapshot = list(src_list)
        src_arr = array.array("f", src_list)

        for cfg in (
            AudioAugmentConfig.telephony_eval_preset(codec="g711_ulaw", snr_db=16.0),
            AudioAugmentConfig.telephony_eval_preset(codec="g711_alaw", snr_db=12.0),
            AudioAugmentConfig.telephony_eval_preset(codec="gsm_narrowband", snr_db=20.0),
            AudioAugmentConfig.training_robust_preset(prob=1.0),
        ):
            out_list = augment_waveform(src_list, sr, cfg, rng=_rng(11))
            out_list_b = augment_waveform(src_list, sr, cfg, rng=_rng(11))
            assert isinstance(out_list, list)
            assert out_list == out_list_b
            assert src_list == snapshot
            assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out_list)

            out_arr = augment_waveform(src_arr, sr, cfg, rng=_rng(11))
            assert isinstance(out_arr, array.array)
            assert out_arr.typecode == "f"
            assert list(out_arr) == pytest.approx(out_list, abs=1e-6)

    def test_unsupported_codec_fails_closed_and_rng_invariance_when_disabled(self) -> None:
        with pytest.raises(ValueError, match="Unsupported telephony codec"):
            aug_mod._apply_telephony_codec_python([0.0] * 160, 8_000, "opus")

        fake_np = _build_fake_numpy_module()
        with pytest.raises(ValueError, match="Unsupported telephony codec"):
            aug_mod._apply_telephony_codec_numpy(
                _FakeNdArray([0.0] * 160, dtype_name="float64"), 8_000, "opus", fake_np, None
            )

        # Early-return paths on NumPy echo/PLC helpers must return distinct copies.
        short_arr = _FakeNdArray([0.2] * 10, dtype_name="float64")
        echo_noop = aug_mod._apply_speakerphone_echo_numpy(
            short_arr, 16_000, AudioAugmentConfig(), _rng(1), fake_np
        )
        assert echo_noop is not short_arr
        assert echo_noop.tolist() == short_arr.tolist()

        tiny_arr = _FakeNdArray([0.2] * 4, dtype_name="float64")
        plc_noop = aug_mod._apply_voip_plc_numpy(
            tiny_arr, 16_000, AudioAugmentConfig(), _rng(1), fake_np
        )
        assert plc_noop is not tiny_arr
        assert plc_noop.tolist() == tiny_arr.tolist()

        # RNG state and output must be invariant when new probabilities are 0.0.
        src = _sine_wave(500.0, duration_s=0.10, sr=16_000, amp=0.4)
        base_cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            reverb_prob=1.0,
            bandpass_prob=1.0,
            noise_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
        )
        alt_cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            reverb_prob=1.0,
            bandpass_prob=1.0,
            noise_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
            telephony_codec_prob=0.0,
            telephony_codecs=("gsm_narrowband",),
            speakerphone_echo_prob=0.0,
            echo_delay_ms_min=10.0,
            echo_delay_ms_max=200.0,
            voip_plc_prob=0.0,
            voip_max_bursts=10,
        )
        rng_a = _rng(314)
        rng_b = _rng(314)
        out_a = augment_waveform(src, 16_000, base_cfg, rng=rng_a)
        out_b = augment_waveform(src, 16_000, alt_cfg, rng=rng_b)
        assert out_a == out_b
        assert rng_a.getstate() == rng_b.getstate()


class TestTelephonyRealNumpyParity:
    def test_real_numpy_codec_parity_rolloff_echo_and_plc(self) -> None:
        np = pytest.importorskip("numpy")
        sr = 16_000
        tone_1k = _sine_wave(1000.0, duration_s=0.25, sr=sr, amp=0.5)
        tone_6k = _sine_wave(6000.0, duration_s=0.25, sr=sr, amp=0.5)
        arr_1k = np.asarray(tone_1k, dtype=np.float64)

        # Bit-tight numerical parity between NumPy and pure-Python codec math.
        assert (
            np.max(
                np.abs(
                    aug_mod._g711_ulaw_numpy(arr_1k, np)
                    - np.asarray(aug_mod._g711_ulaw_python(tone_1k))
                )
            )
            < 1e-12
        )
        assert (
            np.max(
                np.abs(
                    aug_mod._g711_alaw_numpy(arr_1k, np)
                    - np.asarray(aug_mod._g711_alaw_python(tone_1k))
                )
            )
            < 1e-12
        )
        assert (
            np.max(
                np.abs(
                    aug_mod._gsm_narrowband_numpy(arr_1k, np)
                    - np.asarray(aug_mod._gsm_narrowband_python(tone_1k))
                )
            )
            < 1e-12
        )

        # 6 kHz rolloff and 1 kHz survival through full augment_waveform(np.ndarray).
        for codec in ("g711_ulaw", "g711_alaw", "gsm_narrowband"):
            cfg = AudioAugmentConfig(
                prob=1.0,
                speed_prob=0.0,
                noise_prob=0.0,
                bandpass_prob=0.0,
                reverb_prob=0.0,
                gain_prob=0.0,
                time_drop_prob=0.0,
                telephony_codec_prob=1.0,
                telephony_codecs=(codec,),
            )
            arr_6k = np.asarray(tone_6k, dtype=np.float32)
            out_1k = augment_waveform(arr_1k.astype(np.float32), sr, cfg, rng=_rng(1))
            out_6k = augment_waveform(arr_6k, sr, cfg, rng=_rng(1))
            assert isinstance(out_1k, np.ndarray)
            assert out_1k.dtype == np.float32
            assert _tone_magnitude(out_1k[800:].tolist(), 1000.0, sr) > 0.30
            assert _tone_magnitude(out_6k[800:].tolist(), 6000.0, sr) < 0.02

        # Echo bounce ratio and PLC cap on real NumPy arrays.
        echo_cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            speakerphone_echo_prob=1.0,
            echo_delay_ms_min=40.0,
            echo_delay_ms_max=40.0,
            echo_attenuation_db_min=12.0,
            echo_attenuation_db_max=12.0,
        )
        imp = np.zeros(3200, dtype=np.float32)
        imp[100] = 0.8
        echo_out = augment_waveform(imp, sr, echo_cfg, rng=_rng(5))
        assert echo_out[740] / echo_out[100] == pytest.approx(10.0 ** (-12.0 / 20.0), rel=1e-4)
        assert echo_out[1380] / echo_out[100] == pytest.approx(10.0 ** (-18.0 / 20.0), rel=1e-4)

        plc_cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=0.0,
            noise_prob=0.0,
            bandpass_prob=0.0,
            reverb_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            voip_plc_prob=1.0,
            voip_max_bursts=3,
        )
        const_arr = np.full(32_000, 0.5, dtype=np.float32)
        plc_out = augment_waveform(const_arr, sr, plc_cfg, rng=_rng(9))
        dropped = int(np.sum(plc_out < 0.4999))
        assert 1 <= dropped <= int(32_000 * 0.15)

    def test_real_numpy_fft_nyquist_upsampling_no_doubling(self) -> None:
        np = pytest.importorskip("numpy")
        n_cur = 1000
        nyq_wave = 0.5 * np.cos(np.pi * np.arange(n_cur, dtype=np.float64))
        for target_len in (1001, 1002, 2000, 2001):
            # Force the FFT fallback by passing scipy_sig=None.
            upsampled = aug_mod._resample_numpy(nyq_wave, 8_000, 16_000, target_len, np, None)
            assert len(upsampled) == target_len
            assert float(np.max(np.abs(upsampled))) == pytest.approx(0.5, abs=1e-6)

    def test_real_numpy_odd_lengths_alt_rates_silence_warnings_and_rng_invariance(self) -> None:
        np = pytest.importorskip("numpy")
        for length in (161, 16_001):
            wav = np.asarray(
                [0.4 * math.sin(2.0 * math.pi * 1000.0 * i / 16_000.0) for i in range(length)],
                dtype=np.float32,
            )
            cfg = AudioAugmentConfig.telephony_eval_preset(codec="g711_ulaw", snr_db=16.0)
            out = augment_waveform(wav, 16_000, cfg, rng=_rng(17))
            assert isinstance(out, np.ndarray)
            assert out.dtype == np.float32
            assert len(out) == length
            assert bool(np.isfinite(out).all())
            assert float(np.max(np.abs(out))) <= 1.0

        for alt_sr in (11_025, 22_050, 44_100, 48_000, 16_001):
            wav = np.asarray(_sine_wave(1000.0, duration_s=0.10, sr=alt_sr, amp=0.4), np.float32)
            cfg = AudioAugmentConfig(
                prob=1.0,
                speed_prob=0.0,
                noise_prob=0.0,
                bandpass_prob=0.0,
                reverb_prob=0.0,
                gain_prob=0.0,
                time_drop_prob=0.0,
                telephony_codec_prob=1.0,
                telephony_codecs=("g711_alaw",),
            )
            out = augment_waveform(wav, alt_sr, cfg, rng=_rng(23))
            assert len(out) == len(wav)
            assert out.dtype == np.float32
            assert bool(np.isfinite(out).all())

        # Zero RuntimeWarnings on all-zero silence across all 3 codecs.
        silence = np.zeros(3200, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for codec in ("g711_ulaw", "g711_alaw", "gsm_narrowband"):
                eval_cfg = AudioAugmentConfig.telephony_eval_preset(codec=codec, snr_db=16.0)
                sil_out = augment_waveform(silence, 16_000, eval_cfg, rng=_rng(3))
                assert bool(np.isfinite(sil_out).all())

        # RNG-state invariance on real NumPy backend when new probs are 0.0.
        src = np.asarray(_sine_wave(500.0, duration_s=0.10, sr=16_000, amp=0.4), dtype=np.float32)
        base_cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            reverb_prob=1.0,
            bandpass_prob=1.0,
            noise_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
        )
        alt_cfg = AudioAugmentConfig(
            prob=1.0,
            speed_prob=1.0,
            reverb_prob=1.0,
            bandpass_prob=1.0,
            noise_prob=1.0,
            gain_prob=1.0,
            time_drop_prob=1.0,
            telephony_codec_prob=0.0,
            telephony_codecs=("g711_alaw",),
            speakerphone_echo_prob=0.0,
            voip_plc_prob=0.0,
        )
        rng_a = _rng(2718)
        rng_b = _rng(2718)
        out_a = augment_waveform(src, 16_000, base_cfg, rng=rng_a)
        out_b = augment_waveform(src, 16_000, alt_cfg, rng=rng_b)
        assert np.array_equal(out_a, out_b)
        assert rng_a.getstate() == rng_b.getstate()


# ---------------------------------------------------------------------------
# 4. SpecAugment Tests (2D & 3D Torch/NumPy Fakes + Nested Lists + Valid Lengths)
# ---------------------------------------------------------------------------


class TestSpecAugment:
    @pytest.mark.parametrize("mode", ["torch", "numpy", "list"])
    def test_2d_spec_augment_determinism_non_mutation_and_mask_value(self, mode: str) -> None:
        raw_2d = [[1.0] * 100 for _ in range(64)]
        feats: Any = _make_mel([list(r) for r in raw_2d], mode)

        cfg = SpecAugmentConfig(
            prob=1.0,
            num_freq_masks=2,
            max_freq_width=8,
            num_time_masks=2,
            max_time_ratio=0.10,
            max_time_width=20,
        )
        out_a = apply_spec_augment(feats, cfg, rng=_rng(77), mask_value=-2.5)
        out_b = apply_spec_augment(feats, cfg, rng=_rng(77), mask_value=-2.5)

        data_in = feats if mode == "list" else feats.tolist()
        data_a = out_a if mode == "list" else out_a.tolist()
        data_b = out_b if mode == "list" else out_b.tolist()

        # Input untouched, outputs identical across identical seeds.
        assert all(v == 1.0 for row in data_in for v in row)
        assert data_a == data_b

        masked_cells = sum(1 for row in data_a for v in row if v == -2.5)
        assert masked_cells > 0
        # Verify at least one full frequency row and one full time column were masked.
        assert any(all(v == -2.5 for v in row) for row in data_a)
        assert any(all(data_a[f][t] == -2.5 for f in range(64)) for t in range(100))

    @pytest.mark.parametrize("mode", ["torch", "numpy", "list"])
    def test_3d_spec_augment_respects_valid_lengths_and_never_touches_padding(
        self, mode: str
    ) -> None:
        # Batch of 3 samples, 32 mels, padded width T=60.
        # Valid frames: sample 0 -> 40, sample 1 -> 0 (empty audio), sample 2 -> 60.
        # Sentinel 9.0 in padding region so any accidental overwrite is caught immediately!
        raw_3d = [
            [[1.0 if t < 40 else 9.0 for t in range(60)] for _ in range(32)],
            [[9.0 for _ in range(60)] for _ in range(32)],
            [[1.0 for _ in range(60)] for _ in range(32)],
        ]
        feats: Any = _make_mel(raw_3d, mode)

        cfg = SpecAugmentConfig(
            prob=1.0,
            num_freq_masks=2,
            max_freq_width=8,
            num_time_masks=2,
            max_time_ratio=0.15,
            max_time_width=20,
        )
        out = apply_spec_augment(
            feats,
            cfg,
            rng=_rng(101),
            mask_value=0.0,
            valid_lengths=[40, 0, 60],
        )
        data = out if mode == "list" else out.tolist()

        # Sample 0: masks applied strictly inside [0, 40); padding [40, 60) untouched (still 9.0)!
        assert any(data[0][f][t] == 0.0 for f in range(32) for t in range(40))
        assert all(data[0][f][t] == 9.0 for f in range(32) for t in range(40, 60))

        # Sample 1: 0 valid frames -> 100% untouched (still 9.0)!
        assert all(data[1][f][t] == 9.0 for f in range(32) for t in range(60))

        # Sample 2: masks applied across [0, 60) and distinct from sample 0!
        assert any(data[2][f][t] == 0.0 for f in range(32) for t in range(60))

    def test_prob_zero_and_tiny_or_empty_dimensions_never_crash(self) -> None:
        # prob == 0.0 returns untouched copy
        mel = _FakeTorchMel([[1.0] * 50 for _ in range(16)])
        same = apply_spec_augment(mel, SpecAugmentConfig(prob=0.0), rng=_rng(1))
        assert same is not mel
        assert same.tolist() == mel.tolist()

        # Tiny clips where n_mels < max_freq_width and T < 10 (time_cap == 0)
        for shape_data in (
            [[1.0, 2.0] for _ in range(4)],  # 2D (4, 2)
            [[[1.0]]],  # 3D (1, 1, 1)
            [[[] for _ in range(8)]],  # 3D (1, 8, 0)
        ):
            t_in = _FakeTorchMel(shape_data)
            t_out = apply_spec_augment(t_in, SpecAugmentConfig(prob=1.0), rng=_rng(5))
            assert t_out.shape == t_in.shape

    def test_invalid_spec_augment_inputs_rejected(self) -> None:
        cfg = SpecAugmentConfig(prob=1.0)
        mel_2d = _FakeTorchMel([[1.0] * 10 for _ in range(8)])

        with pytest.raises(ValueError, match="SpecAugmentConfig"):
            apply_spec_augment(mel_2d, "bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mask_value"):
            apply_spec_augment(mel_2d, cfg, mask_value=float("nan"))
        with pytest.raises(ValueError, match="2D"):
            apply_spec_augment(_FakeTorchMel([1.0, 2.0]), cfg)
        with pytest.raises(ValueError, match="valid_lengths"):
            apply_spec_augment(mel_2d, cfg, valid_lengths=[5, 5])
        with pytest.raises(ValueError, match="valid_lengths"):
            apply_spec_augment(mel_2d, cfg, valid_lengths=[-1])
        with pytest.raises(ValueError, match="valid_lengths"):
            apply_spec_augment(mel_2d, cfg, valid_lengths=[True])
        with pytest.raises(ValueError):
            apply_spec_augment("not-a-tensor", cfg)
