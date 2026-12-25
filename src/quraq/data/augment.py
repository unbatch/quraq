"""Deterministic, seedable audio waveform and SpecAugment robustness augmentations.

All heavy numerical/ML runtime dependencies (``numpy``, ``scipy.signal``, ``torch``)
are strictly lazy-imported inside runtime functions so configuration validation,
CLI help, and lightweight unit tests run without a GPU/scientific stack installed.
"""

from __future__ import annotations

import array
import importlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MIN_AUDIO_SAMPLES: int = 160  # 10 ms at 16 kHz

_BANDPASS_PROFILES_HZ: tuple[tuple[float, float], ...] = (
    (300.0, 3400.0),  # Telephony narrowband
    (120.0, 6500.0),  # Podcast / headset wideband
)
_NOISE_TYPES: tuple[str, ...] = ("white", "pink", "brown", "speech_modulated")
_TELEPHONY_CODECS: tuple[str, ...] = ("g711_ulaw", "g711_alaw", "gsm_narrowband")
_TELEPHONY_CODEC_SET: frozenset[str] = frozenset(_TELEPHONY_CODECS)
_G711_MU: float = 255.0
_G711_A: float = 87.6
_TELEPHONY_SR: int = 8000
_TELEPHONY_LOW_HZ: float = 300.0
_TELEPHONY_HIGH_HZ: float = 3400.0
_GSM_TILT: float = 0.18
_GSM_DRIVE: float = 1.6
_GSM_ULAW_LEVELS: float = 63.0
_VOIP_MAX_DROP_FRACTION: float = 0.15
_VOIP_RAMP_MS: float = 3.0
_MAX_RESAMPLE_POLY_FACTOR: int = 512
_BIQUAD_BUTTER4_QS: tuple[float, float] = (0.541196100146197, 1.3065629648763766)


def _try_import(module_name: str) -> Any | None:
    """Import an optional runtime dependency lazily, returning None if unavailable."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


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


@dataclass(frozen=True, slots=True)
class AudioAugmentConfig:
    """Strictly validated configuration for waveform robustness augmentation."""

    prob: float = 0.0
    speed_prob: float = 0.5
    speed_min: float = 0.90
    speed_max: float = 1.10
    noise_prob: float = 0.6
    snr_db_min: float = 6.0
    snr_db_max: float = 24.0
    bandpass_prob: float = 0.25
    reverb_prob: float = 0.30
    gain_prob: float = 0.50
    gain_db_min: float = -6.0
    gain_db_max: float = 6.0
    time_drop_prob: float = 0.20
    max_drop_chunks: int = 2
    max_drop_ratio: float = 0.08
    telephony_codec_prob: float = 0.0
    telephony_codecs: tuple[str, ...] = _TELEPHONY_CODECS
    speakerphone_echo_prob: float = 0.0
    echo_delay_ms_min: float = 25.0
    echo_delay_ms_max: float = 90.0
    echo_attenuation_db_min: float = 12.0
    echo_attenuation_db_max: float = 24.0
    voip_plc_prob: float = 0.0
    voip_max_bursts: int = 3
    voip_burst_ms_min: float = 20.0
    voip_burst_ms_max: float = 60.0
    max_output_duration_s: float = 30.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate all probabilities, ranges, and duration bounds."""
        _require_finite_float(self.prob, "prob", min_value=0.0, max_value=1.0)
        _require_finite_float(self.speed_prob, "speed_prob", min_value=0.0, max_value=1.0)
        speed_min = _require_finite_float(
            self.speed_min, "speed_min", min_value=0.05, max_value=20.0
        )
        speed_max = _require_finite_float(
            self.speed_max, "speed_max", min_value=0.05, max_value=20.0
        )
        if speed_min > speed_max:
            raise ValueError(f"speed_min ({speed_min}) must be <= speed_max ({speed_max}).")

        _require_finite_float(self.noise_prob, "noise_prob", min_value=0.0, max_value=1.0)
        snr_min = _require_finite_float(
            self.snr_db_min, "snr_db_min", min_value=-120.0, max_value=120.0
        )
        snr_max = _require_finite_float(
            self.snr_db_max, "snr_db_max", min_value=-120.0, max_value=120.0
        )
        if snr_min > snr_max:
            raise ValueError(f"snr_db_min ({snr_min}) must be <= snr_db_max ({snr_max}).")

        _require_finite_float(self.bandpass_prob, "bandpass_prob", min_value=0.0, max_value=1.0)
        _require_finite_float(self.reverb_prob, "reverb_prob", min_value=0.0, max_value=1.0)
        _require_finite_float(self.gain_prob, "gain_prob", min_value=0.0, max_value=1.0)
        gain_min = _require_finite_float(
            self.gain_db_min, "gain_db_min", min_value=-120.0, max_value=120.0
        )
        gain_max = _require_finite_float(
            self.gain_db_max, "gain_db_max", min_value=-120.0, max_value=120.0
        )
        if gain_min > gain_max:
            raise ValueError(f"gain_db_min ({gain_min}) must be <= gain_db_max ({gain_max}).")

        _require_finite_float(self.time_drop_prob, "time_drop_prob", min_value=0.0, max_value=1.0)
        _require_strict_int(self.max_drop_chunks, "max_drop_chunks", min_value=0)
        _require_finite_float(self.max_drop_ratio, "max_drop_ratio", min_value=0.0, max_value=1.0)

        _require_finite_float(
            self.telephony_codec_prob, "telephony_codec_prob", min_value=0.0, max_value=1.0
        )
        if not isinstance(self.telephony_codecs, tuple) or len(self.telephony_codecs) == 0:
            raise ValueError("telephony_codecs must be a non-empty tuple of codec names.")
        for idx, codec in enumerate(self.telephony_codecs):
            if not isinstance(codec, str) or codec not in _TELEPHONY_CODEC_SET:
                raise ValueError(
                    f"telephony_codecs[{idx}]={codec!r} is unsupported; "
                    f"expected one of {_TELEPHONY_CODECS}."
                )

        _require_finite_float(
            self.speakerphone_echo_prob, "speakerphone_echo_prob", min_value=0.0, max_value=1.0
        )
        echo_delay_min = _require_finite_float(
            self.echo_delay_ms_min, "echo_delay_ms_min", min_value=5.0, max_value=250.0
        )
        echo_delay_max = _require_finite_float(
            self.echo_delay_ms_max, "echo_delay_ms_max", min_value=5.0, max_value=250.0
        )
        if echo_delay_min > echo_delay_max:
            raise ValueError(
                f"echo_delay_ms_min ({echo_delay_min}) must be "
                f"<= echo_delay_ms_max ({echo_delay_max})."
            )
        echo_atten_min = _require_finite_float(
            self.echo_attenuation_db_min,
            "echo_attenuation_db_min",
            min_value=3.0,
            max_value=40.0,
        )
        echo_atten_max = _require_finite_float(
            self.echo_attenuation_db_max,
            "echo_attenuation_db_max",
            min_value=3.0,
            max_value=40.0,
        )
        if echo_atten_min > echo_atten_max:
            raise ValueError(
                f"echo_attenuation_db_min ({echo_atten_min}) must be "
                f"<= echo_attenuation_db_max ({echo_atten_max})."
            )

        _require_finite_float(self.voip_plc_prob, "voip_plc_prob", min_value=0.0, max_value=1.0)
        _require_strict_int(self.voip_max_bursts, "voip_max_bursts", min_value=1, max_value=10)
        voip_min = _require_finite_float(
            self.voip_burst_ms_min, "voip_burst_ms_min", min_value=5.0, max_value=200.0
        )
        voip_max = _require_finite_float(
            self.voip_burst_ms_max, "voip_burst_ms_max", min_value=5.0, max_value=200.0
        )
        if voip_min > voip_max:
            raise ValueError(
                f"voip_burst_ms_min ({voip_min}) must be <= voip_burst_ms_max ({voip_max})."
            )

        _require_finite_float(
            self.max_output_duration_s,
            "max_output_duration_s",
            min_value=0.0,
            strict_min=True,
        )

    @classmethod
    def telephony_eval_preset(
        cls,
        codec: str = "g711_ulaw",
        snr_db: float = 16.0,
    ) -> AudioAugmentConfig:
        """Return a deterministic 8 kHz call benchmark preset for telephony evaluation."""
        return cls(
            prob=1.0,
            speed_prob=0.0,
            reverb_prob=0.0,
            bandpass_prob=0.0,
            gain_prob=0.0,
            time_drop_prob=0.0,
            telephony_codec_prob=1.0,
            telephony_codecs=(codec,),
            noise_prob=1.0,
            snr_db_min=snr_db,
            snr_db_max=snr_db,
            speakerphone_echo_prob=0.35,
            voip_plc_prob=0.25,
        )

    @classmethod
    def training_robust_preset(cls, prob: float = 0.30) -> AudioAugmentConfig:
        """Return the balanced robustness training preset used for the 1.0 models."""
        return cls(
            prob=prob,
            speed_prob=0.4,
            noise_prob=0.5,
            snr_db_min=8.0,
            snr_db_max=24.0,
            reverb_prob=0.25,
            bandpass_prob=0.15,
            telephony_codec_prob=0.35,
            telephony_codecs=_TELEPHONY_CODECS,
            speakerphone_echo_prob=0.20,
            voip_plc_prob=0.15,
            gain_prob=0.4,
            time_drop_prob=0.15,
        )


@dataclass(frozen=True, slots=True)
class SpecAugmentConfig:
    """Strictly validated configuration for log-mel SpecAugment frequency/time masking."""

    prob: float = 1.0
    num_freq_masks: int = 2
    max_freq_width: int = 16
    num_time_masks: int = 2
    max_time_ratio: float = 0.10
    max_time_width: int = 80

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate SpecAugment mask counts, widths, and ratios."""
        _require_finite_float(self.prob, "prob", min_value=0.0, max_value=1.0)
        _require_strict_int(self.num_freq_masks, "num_freq_masks", min_value=0)
        _require_strict_int(self.max_freq_width, "max_freq_width", min_value=0)
        _require_strict_int(self.num_time_masks, "num_time_masks", min_value=0)
        _require_finite_float(self.max_time_ratio, "max_time_ratio", min_value=0.0, max_value=1.0)
        _require_strict_int(self.max_time_width, "max_time_width", min_value=0)


# ---------------------------------------------------------------------------
# NumPy (+ optional SciPy) Waveform Augmentation Backend
# ---------------------------------------------------------------------------


def _compute_speed_output_len(cur_len: int, factor: float, max_samples: int) -> int:
    raw_len = float(cur_len) / factor
    if not math.isfinite(raw_len) or raw_len >= float(max_samples):
        return max_samples
    return max(MIN_AUDIO_SAMPLES, min(max_samples, int(round(raw_len))))


def _g711_ulaw_numpy(x_f64: Any, np_mod: Any, *, levels: float = 127.0) -> Any:
    """ITU-T G.711 mu-law compand (mu=255), symmetric quantization, and expand."""
    clipped = np_mod.clip(x_f64, -1.0, 1.0)
    log_denom = math.log(1.0 + _G711_MU)
    y = np_mod.sign(clipped) * (np_mod.log(1.0 + _G711_MU * np_mod.abs(clipped)) / log_denom)
    y_q = np_mod.round(y * levels) / levels
    x_hat = np_mod.sign(y_q) * ((np_mod.power(1.0 + _G711_MU, np_mod.abs(y_q)) - 1.0) / _G711_MU)
    return np_mod.clip(x_hat, -1.0, 1.0)


def _g711_alaw_numpy(x_f64: Any, np_mod: Any, *, levels: float = 127.0) -> Any:
    """ITU-T G.711 A-law compand (A=87.6), symmetric quantization, and expand."""
    clipped = np_mod.clip(x_f64, -1.0, 1.0)
    ax = np_mod.abs(clipped)
    sign_x = np_mod.sign(clipped)
    inv_a = 1.0 / _G711_A
    denom = 1.0 + math.log(_G711_A)
    safe_ax = np_mod.maximum(_G711_A * ax, 1e-12)
    ay = np_mod.where(ax < inv_a, (_G711_A * ax) / denom, (1.0 + np_mod.log(safe_ax)) / denom)
    y_q = np_mod.round(sign_x * ay * levels) / levels
    ay_q = np_mod.abs(y_q)
    lin_thresh = 1.0 / denom
    ax_hat = np_mod.where(
        ay_q < lin_thresh,
        (ay_q * denom) / _G711_A,
        np_mod.exp(ay_q * denom - 1.0) / _G711_A,
    )
    return np_mod.clip(np_mod.sign(y_q) * ax_hat, -1.0, 1.0)


def _gsm_narrowband_numpy(x_f64: Any, np_mod: Any) -> Any:
    """Approximate GSM-FR narrowband tilt, soft tanh saturation, and coarse mu-law quantization."""
    tilted = x_f64.astype(np_mod.float64, copy=True)
    if len(x_f64) > 1:
        tilted[1:] = x_f64[1:] - _GSM_TILT * x_f64[:-1]
    soft_clipped = np_mod.tanh(_GSM_DRIVE * tilted) / math.tanh(_GSM_DRIVE)
    return _g711_ulaw_numpy(soft_clipped, np_mod, levels=_GSM_ULAW_LEVELS)


def _apply_bandpass_filter_numpy(
    x_f64: Any,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    np_mod: Any,
    scipy_sig: Any | None,
    *,
    min_sr: int = 1000,
    min_len: int = 16,
) -> Any:
    nyquist = 0.5 * float(sample_rate)
    low = min(low_hz, nyquist * 0.45)
    high = min(high_hz, nyquist * 0.95)
    if sample_rate < min_sr or not (0.0 < low < high < nyquist) or len(x_f64) < min_len:
        return x_f64
    if scipy_sig is not None and hasattr(scipy_sig, "butter") and hasattr(scipy_sig, "sosfilt"):
        sos = scipy_sig.butter(4, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
        return scipy_sig.sosfilt(sos, x_f64)
    n_cur = len(x_f64)
    freqs = np_mod.fft.rfftfreq(n_cur, d=1.0 / float(sample_rate))
    safe_f = np_mod.maximum(freqs, 1e-6)
    hp = 1.0 / np_mod.sqrt(1.0 + np_mod.power(low / safe_f, 8.0))
    hp[0] = 0.0
    lp = 1.0 / np_mod.sqrt(1.0 + np_mod.power(freqs / high, 8.0))
    return np_mod.fft.irfft(np_mod.fft.rfft(x_f64) * (hp * lp), n=n_cur)


def _fit_length_numpy(arr: Any, target_len: int, np_mod: Any) -> Any:
    if len(arr) > target_len:
        return arr[:target_len]
    if len(arr) < target_len:
        return np_mod.pad(arr, (0, target_len - len(arr)), mode="constant")
    return arr


def _resample_numpy(
    x_f64: Any,
    orig_sr: int,
    target_sr: int,
    target_len: int,
    np_mod: Any,
    scipy_sig: Any | None,
) -> Any:
    n_cur = len(x_f64)
    if target_len == n_cur and target_sr == orig_sr:
        return x_f64
    if n_cur == 1:
        return np_mod.full(target_len, float(x_f64[0]), dtype=np_mod.float64)
    if target_len == 1:
        return np_mod.full(1, float(x_f64[0]), dtype=np_mod.float64)

    gcd_val = math.gcd(target_sr, orig_sr)
    up = target_sr // gcd_val
    down = orig_sr // gcd_val
    if (
        scipy_sig is not None
        and hasattr(scipy_sig, "resample_poly")
        and n_cur >= 4
        and up <= _MAX_RESAMPLE_POLY_FACTOR
        and down <= _MAX_RESAMPLE_POLY_FACTOR
    ):
        resampled = scipy_sig.resample_poly(x_f64, up, down)
        return _fit_length_numpy(resampled, target_len, np_mod)

    if n_cur >= 4 and target_len >= 4:
        spec = np_mod.fft.rfft(x_f64)
        target_bins = target_len // 2 + 1
        if len(spec) >= target_bins:
            resized = spec[:target_bins] * (float(target_len) / float(n_cur))
            if target_len % 2 == 0 and target_bins > 0:
                resized[target_bins - 1] = 0.0
        else:
            resized = np_mod.zeros(target_bins, dtype=spec.dtype)
            resized[: len(spec)] = spec * (float(target_len) / float(n_cur))
        # Halve the real Nyquist bin when upsampling even-length signals into an interior bin.
        if n_cur % 2 == 0 and target_len > n_cur:
            nyq = n_cur // 2
            resized[nyq] = resized[nyq] * 0.5
        return _fit_length_numpy(np_mod.fft.irfft(resized, n=target_len), target_len, np_mod)

    src_x = np_mod.linspace(0.0, float(n_cur - 1), num=n_cur, dtype=np_mod.float64)
    dst_x = np_mod.linspace(0.0, float(n_cur - 1), num=target_len, dtype=np_mod.float64)
    return np_mod.interp(dst_x, src_x, x_f64)


def _apply_telephony_codec_numpy(
    x_f64: Any,
    sample_rate: int,
    codec: str,
    np_mod: Any,
    scipy_sig: Any | None,
) -> Any:
    """Apply 8 kHz telephony resampling (when sr > 8 kHz), 300-3400 Hz bandlimit, and codec."""
    n_orig = len(x_f64)
    if sample_rate > _TELEPHONY_SR:
        n_8k = max(1, int(round(n_orig * float(_TELEPHONY_SR) / float(sample_rate))))
        work = _resample_numpy(x_f64, sample_rate, _TELEPHONY_SR, n_8k, np_mod, scipy_sig)
        work_sr = _TELEPHONY_SR
    else:
        work = x_f64
        work_sr = sample_rate

    work = _apply_bandpass_filter_numpy(
        work,
        work_sr,
        _TELEPHONY_LOW_HZ,
        _TELEPHONY_HIGH_HZ,
        np_mod,
        scipy_sig,
        min_sr=100,
        min_len=8,
    )
    if codec == "g711_ulaw":
        work = _g711_ulaw_numpy(work, np_mod)
    elif codec == "g711_alaw":
        work = _g711_alaw_numpy(work, np_mod)
    elif codec == "gsm_narrowband":
        work = _gsm_narrowband_numpy(work, np_mod)
    else:
        raise ValueError(f"Unsupported telephony codec: {codec!r}.")

    if sample_rate > _TELEPHONY_SR:
        work = _resample_numpy(work, _TELEPHONY_SR, sample_rate, n_orig, np_mod, scipy_sig)
    return work


def _apply_speakerphone_echo_numpy(
    x_f64: Any,
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random,
    np_mod: Any,
) -> Any:
    """Add attenuated primary echo and -6 dB secondary bounce with peak preservation."""
    delay_ms = rng.uniform(config.echo_delay_ms_min, config.echo_delay_ms_max)
    atten_db = rng.uniform(config.echo_attenuation_db_min, config.echo_attenuation_db_max)
    n_cur = len(x_f64)
    delay_samples = int(round(delay_ms * float(sample_rate) / 1000.0))
    if delay_samples <= 0 or delay_samples >= n_cur:
        return x_f64.astype(np_mod.float64, copy=True)

    gain1 = 10.0 ** (-atten_db / 20.0)
    gain2 = 10.0 ** (-(atten_db + 6.0) / 20.0)
    mixed = x_f64.astype(np_mod.float64, copy=True)
    mixed[delay_samples:] = mixed[delay_samples:] + gain1 * x_f64[:-delay_samples]
    delay2 = 2 * delay_samples
    if delay2 < n_cur:
        mixed[delay2:] = mixed[delay2:] + gain2 * x_f64[:-delay2]

    orig_peak = float(np_mod.max(np_mod.abs(x_f64)))
    mixed_peak = float(np_mod.max(np_mod.abs(mixed)))
    if orig_peak > 1e-8 and mixed_peak > orig_peak:
        mixed = mixed * (orig_peak / mixed_peak)
    return mixed


def _apply_voip_plc_numpy(
    x_f64: Any,
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random,
    np_mod: Any,
) -> Any:
    """Attenuate 1..max VoIP packet-loss bursts with 3 ms raised-cosine edges (<= 15% cap)."""
    n_cur = len(x_f64)
    max_total_drop = int(n_cur * _VOIP_MAX_DROP_FRACTION)
    if n_cur <= 1 or max_total_drop <= 0:
        return x_f64.astype(np_mod.float64, copy=True)

    num_bursts = rng.randint(1, config.voip_max_bursts)
    min_w = max(1, int(round(config.voip_burst_ms_min * float(sample_rate) / 1000.0)))
    max_w = max(min_w, int(round(config.voip_burst_ms_max * float(sample_rate) / 1000.0)))
    ramp_len = max(0, int(round(_VOIP_RAMP_MS * float(sample_rate) / 1000.0)))

    out = x_f64.astype(np_mod.float64, copy=True)
    remaining = max_total_drop
    for _ in range(num_bursts):
        if remaining <= 0:
            break
        width = min(rng.randint(min_w, max_w), remaining)
        start = rng.randint(0, n_cur - width)
        floor = rng.uniform(0.0, 0.05)
        eff_ramp = min(ramp_len, width // 2)
        env = np_mod.full(width, floor, dtype=np_mod.float64)
        if eff_ramp > 0:
            steps = np_mod.arange(eff_ramp, dtype=np_mod.float64) + 1.0
            fade_down = floor + (1.0 - floor) * 0.5 * (
                1.0 + np_mod.cos(math.pi * steps / float(eff_ramp + 1))
            )
            env[:eff_ramp] = fade_down
            env[width - eff_ramp :] = fade_down[::-1]
        out[start : start + width] = out[start : start + width] * env
        remaining -= width
    return out


def _augment_waveform_numpy(
    samples: Any,
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random,
    max_samples: int,
    np_mod: Any,
    *,
    skip_gate: bool = False,
) -> Any:
    if isinstance(samples, np_mod.ndarray):
        raw_arr = samples
    else:
        if isinstance(samples, (str, bytes, bytearray)):
            raise ValueError("samples must be a 1D numeric array, not string/bytes.")
        if isinstance(samples, (list, tuple)) and any(isinstance(item, bool) for item in samples):
            raise ValueError("samples must not contain boolean values.")
        raw_arr = np_mod.asarray(samples)

    if raw_arr.ndim != 1:
        raise ValueError(f"samples must be 1D, got shape {tuple(raw_arr.shape)}.")
    if raw_arr.size == 0:
        raise ValueError("samples must be non-empty.")
    if raw_arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"samples must have a real numeric dtype, got {raw_arr.dtype!r}.")
    if not bool(np_mod.isfinite(raw_arr).all()):
        raise ValueError("samples must contain only finite values.")

    out = raw_arr.astype(np_mod.float32, copy=True)
    if not bool(np_mod.isfinite(out).all()):
        raise ValueError("samples overflowed float32 representation.")

    if not skip_gate and (config.prob <= 0.0 or rng.random() >= config.prob):
        return out

    # 1. Speed perturbation (post-speed length strictly clamped to [160, max_samples]).
    if config.speed_prob > 0.0 and rng.random() < config.speed_prob:
        factor = rng.uniform(config.speed_min, config.speed_max)
        if abs(factor - 1.0) > 1e-6:
            new_len = _compute_speed_output_len(len(out), factor, max_samples)
            if len(out) == 1:
                out = np_mod.full(new_len, float(out[0]), dtype=np_mod.float32)
            else:
                src_x = np_mod.linspace(
                    0.0, float(len(out) - 1), num=len(out), dtype=np_mod.float64
                )
                dst_x = np_mod.linspace(0.0, float(len(out) - 1), num=new_len, dtype=np_mod.float64)
                out = np_mod.interp(dst_x, src_x, out.astype(np_mod.float64)).astype(np_mod.float32)

    scipy_sig = _try_import("scipy.signal")

    # 2. Synthetic decaying exponential RIR reverb (RT60 0.10-0.45s, peak-preserving mix).
    if config.reverb_prob > 0.0 and rng.random() < config.reverb_prob:
        rt60 = rng.uniform(0.10, 0.45)
        wet_mix = rng.uniform(0.10, 0.40)
        rir_len = min(max(16, int(round(rt60 * sample_rate))), max(16, sample_rate // 2))
        np_rng = np_mod.random.default_rng(rng.randrange(0, 2**32))
        t_axis = np_mod.arange(rir_len, dtype=np_mod.float64) / float(sample_rate)
        decay = math.log(1000.0) / rt60
        rir = np_rng.standard_normal(rir_len) * np_mod.exp(-decay * t_axis) * 0.35
        rir[0] = 1.0
        rir_norm = float(np_mod.sqrt(np_mod.sum(rir * rir)))
        if rir_norm > 1e-12:
            rir = rir / rir_norm

        out_f64 = out.astype(np_mod.float64)
        n_cur = len(out_f64)
        if scipy_sig is not None and hasattr(scipy_sig, "fftconvolve"):
            wet = scipy_sig.fftconvolve(out_f64, rir, mode="full")[:n_cur]
        else:
            n_fft = 1 << (n_cur + rir_len - 1).bit_length()
            wet = np_mod.fft.irfft(
                np_mod.fft.rfft(out_f64, n=n_fft) * np_mod.fft.rfft(rir, n=n_fft),
                n=n_fft,
            )[:n_cur]

        orig_peak = float(np_mod.max(np_mod.abs(out_f64)))
        mixed = (1.0 - wet_mix) * out_f64 + wet_mix * wet
        mixed_peak = float(np_mod.max(np_mod.abs(mixed)))
        if orig_peak > 1e-8 and mixed_peak > orig_peak:
            mixed = mixed * (orig_peak / mixed_peak)
        out = mixed.astype(np_mod.float32)

    # 3. Speakerphone acoustic echo (primary delay + -6 dB second bounce).
    if config.speakerphone_echo_prob > 0.0 and rng.random() < config.speakerphone_echo_prob:
        out = _apply_speakerphone_echo_numpy(
            out.astype(np_mod.float64), sample_rate, config, rng, np_mod
        ).astype(np_mod.float32)

    # 4. Telephony / podcast bandpass simulation (Butterworth SOS or FFT fallback).
    if config.bandpass_prob > 0.0 and rng.random() < config.bandpass_prob:
        low_hz, high_hz = rng.choice(_BANDPASS_PROFILES_HZ)
        out = _apply_bandpass_filter_numpy(
            out.astype(np_mod.float64),
            sample_rate,
            low_hz,
            high_hz,
            np_mod,
            scipy_sig,
            min_sr=1000,
            min_len=16,
        ).astype(np_mod.float32)

    # 5. Colored additive background noise (white / pink / brown / speech-modulated).
    if config.noise_prob > 0.0 and rng.random() < config.noise_prob:
        snr_db = rng.uniform(config.snr_db_min, config.snr_db_max)
        noise_type = rng.choice(_NOISE_TYPES)
        n_cur = len(out)
        np_rng = np_mod.random.default_rng(rng.randrange(0, 2**32))
        white = np_rng.standard_normal(n_cur)

        if noise_type == "white":
            noise = white
        else:
            freqs = np_mod.fft.rfftfreq(n_cur, d=1.0 / float(sample_rate))
            f_floor = max(1.0, float(sample_rate) / max(float(n_cur), 1.0))
            safe_f = np_mod.maximum(freqs, f_floor)
            scale = 1.0 / safe_f if noise_type == "brown" else 1.0 / np_mod.sqrt(safe_f)
            scale[0] = 0.0
            noise = np_mod.fft.irfft(np_mod.fft.rfft(white) * scale, n=n_cur)
            if noise_type == "speech_modulated":
                mod_hz = rng.uniform(3.0, 6.0)
                phase = rng.uniform(0.0, 2.0 * math.pi)
                t_axis = np_mod.arange(n_cur, dtype=np_mod.float64) / float(sample_rate)
                envelope = 0.625 + 0.375 * np_mod.sin(2.0 * math.pi * mod_hz * t_axis + phase)
                noise = noise * envelope

        out_f64 = out.astype(np_mod.float64)
        sig_rms = float(np_mod.sqrt(np_mod.mean(out_f64 * out_f64)))
        noise_rms = float(np_mod.sqrt(np_mod.mean(noise * noise)))
        if noise_rms > 1e-12:
            ref_rms = sig_rms if sig_rms > 1e-8 else 1e-4
            target_noise_rms = ref_rms * (10.0 ** (-snr_db / 20.0))
            out = (out_f64 + noise * (target_noise_rms / noise_rms)).astype(np_mod.float32)

    # 6. Real 8 kHz telephony codec degradation (G.711 mu-law / A-law / GSM narrowband).
    if config.telephony_codec_prob > 0.0 and rng.random() < config.telephony_codec_prob:
        codec = rng.choice(config.telephony_codecs)
        out = _apply_telephony_codec_numpy(
            out.astype(np_mod.float64), sample_rate, codec, np_mod, scipy_sig
        ).astype(np_mod.float32)

    # 7. VoIP packet-loss concealment bursts (20-60 ms, 3 ms raised-cosine ramps, <= 15% cap).
    if config.voip_plc_prob > 0.0 and rng.random() < config.voip_plc_prob:
        out = _apply_voip_plc_numpy(
            out.astype(np_mod.float64), sample_rate, config, rng, np_mod
        ).astype(np_mod.float32)

    # 8. Random gain perturbation.
    if config.gain_prob > 0.0 and rng.random() < config.gain_prob:
        gain_db = rng.uniform(config.gain_db_min, config.gain_db_max)
        out = (out * float(10.0 ** (gain_db / 20.0))).astype(np_mod.float32)

    # 9. Short acoustic time-dropout / packet-loss simulation.
    if (
        config.time_drop_prob > 0.0
        and config.max_drop_chunks > 0
        and config.max_drop_ratio > 0.0
        and len(out) > 1
        and rng.random() < config.time_drop_prob
    ):
        n_cur = len(out)
        num_chunks = rng.randint(1, config.max_drop_chunks)
        remaining = min(n_cur - 1, max(1, int(n_cur * config.max_drop_ratio)))
        for chunk_idx in range(num_chunks):
            if remaining <= 0:
                break
            chunks_left = num_chunks - chunk_idx
            chunk_cap = max(1, remaining // chunks_left)
            width = rng.randint(1, chunk_cap)
            start = rng.randint(0, n_cur - width)
            out[start : start + width] = 0.0
            remaining -= width

    # Final safety guard: finite, length-clamped [160, max_samples], clipped [-1.0, 1.0].
    out = np_mod.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    if len(out) > max_samples:
        out = out[:max_samples]
    if len(out) < MIN_AUDIO_SAMPLES:
        out = np_mod.pad(out, (0, MIN_AUDIO_SAMPLES - len(out)), mode="constant")
    return np_mod.clip(out, -1.0, 1.0).astype(np_mod.float32, copy=False)


# ---------------------------------------------------------------------------
# Pure-Python Waveform Augmentation Fallback (Zero Heavy Deps)
# ---------------------------------------------------------------------------


def _extract_1d_python_samples(samples: Any) -> tuple[list[float], str]:
    """Validate and copy a 1D pure-Python sequence or duck-typed array into ``list[float]``."""
    if isinstance(samples, (str, bytes, bytearray)):
        raise ValueError("samples must be a 1D numeric array, not string/bytes.")

    kind = "list"
    raw_items: Any
    if isinstance(samples, array.array):
        kind = "array"
        raw_items = samples
    elif hasattr(samples, "shape") and hasattr(samples, "tolist"):
        shape = tuple(samples.shape)
        if len(shape) != 1:
            raise ValueError(f"samples must be 1D, got shape {shape}.")
        kind = "array_like"
        raw_items = samples.tolist()
    elif isinstance(samples, (list, tuple)):
        raw_items = samples
    else:
        raise ValueError(
            f"samples must be a 1D numeric numpy array or sequence, got {type(samples).__name__}."
        )

    if len(raw_items) == 0:
        raise ValueError("samples must be non-empty.")

    values: list[float] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                f"samples[{idx}] must be a real finite number, got {type(item).__name__}."
            )
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError("samples must contain only finite values.")
        values.append(fval)
    return values, kind


def _wrap_python_samples(values: list[float], original: Any, kind: str) -> Any:
    if kind == "array":
        return array.array("f", values)
    if kind == "array_like":
        return type(original)(values)
    return values


def _resample_linear_python(data: list[float], new_len: int) -> list[float]:
    n = len(data)
    if new_len == n:
        return list(data)
    if n == 1:
        return [data[0]] * new_len
    if new_len == 1:
        return [data[0]]
    scale = float(n - 1) / float(new_len - 1)
    out = [0.0] * new_len
    last = n - 1
    for i in range(new_len):
        pos = i * scale
        lo = int(pos)
        hi = lo + 1 if lo < last else last
        frac = pos - lo
        out[i] = data[lo] * (1.0 - frac) + data[hi] * frac
    return out


def _apply_reverb_python(data: list[float], sample_rate: int, rng: random.Random) -> list[float]:
    rt60 = rng.uniform(0.10, 0.45)
    wet_mix = rng.uniform(0.10, 0.40)
    n = len(data)
    rir_len = min(max(16, int(round(rt60 * sample_rate))), max(16, sample_rate // 2))
    decay = math.log(1000.0) / rt60

    # Sparse tapped exponential RIR keeps pure-Python runtime O(N) while preserving decay physics.
    num_taps = min(24, max(4, rir_len - 1))
    tap_delays: list[int] = [0]
    tap_gains: list[float] = [1.0]
    step = max(1, (rir_len - 1) // num_taps)
    for k in range(1, num_taps + 1):
        delay = min(rir_len - 1, k * step)
        if delay <= tap_delays[-1]:
            continue
        gain = rng.gauss(0.0, 1.0) * math.exp(-decay * float(delay) / float(sample_rate)) * 0.35
        tap_delays.append(delay)
        tap_gains.append(gain)

    norm = math.sqrt(sum(g * g for g in tap_gains))
    if norm > 1e-12:
        tap_gains = [g / norm for g in tap_gains]

    wet = [0.0] * n
    for delay, gain in zip(tap_delays, tap_gains, strict=True):
        if delay >= n:
            continue
        for i in range(delay, n):
            wet[i] += data[i - delay] * gain

    orig_peak = max((abs(x) for x in data), default=0.0)
    dry_mix = 1.0 - wet_mix
    mixed = [dry_mix * d + wet_mix * w for d, w in zip(data, wet, strict=True)]
    mixed_peak = max((abs(x) for x in mixed), default=0.0)
    if orig_peak > 1e-8 and mixed_peak > orig_peak:
        scale = orig_peak / mixed_peak
        mixed = [x * scale for x in mixed]
    return mixed


def _apply_bandpass_python(data: list[float], sample_rate: int, rng: random.Random) -> list[float]:
    low_hz, high_hz = rng.choice(_BANDPASS_PROFILES_HZ)
    nyquist = 0.5 * float(sample_rate)
    low = min(low_hz, nyquist * 0.45)
    high = min(high_hz, nyquist * 0.95)
    if sample_rate < 1000 or not (0.0 < low < high < nyquist) or len(data) < 16:
        return data

    dt = 1.0 / float(sample_rate)
    rc_hp = 1.0 / (2.0 * math.pi * low)
    alpha_hp = rc_hp / (rc_hp + dt)
    hp = [0.0] * len(data)
    hp[0] = data[0]
    for i in range(1, len(data)):
        hp[i] = alpha_hp * (hp[i - 1] + data[i] - data[i - 1])

    rc_lp = 1.0 / (2.0 * math.pi * high)
    alpha_lp = dt / (rc_lp + dt)
    lp = [0.0] * len(data)
    lp[0] = hp[0]
    for i in range(1, len(data)):
        lp[i] = lp[i - 1] + alpha_lp * (hp[i] - lp[i - 1])
    return lp


def _apply_colored_noise_python(
    data: list[float], sample_rate: int, config: AudioAugmentConfig, rng: random.Random
) -> list[float]:
    snr_db = rng.uniform(config.snr_db_min, config.snr_db_max)
    noise_type = rng.choice(_NOISE_TYPES)
    n = len(data)
    noise = [0.0] * n

    if noise_type == "white":
        for i in range(n):
            noise[i] = rng.gauss(0.0, 1.0)
    elif noise_type == "brown":
        acc = 0.0
        for i in range(n):
            acc = 0.985 * acc + rng.gauss(0.0, 1.0)
            noise[i] = acc
    else:
        # Paul Kellet 3-stage pink noise filter (-3 dB/octave).
        b0 = b1 = b2 = 0.0
        for i in range(n):
            w = rng.gauss(0.0, 1.0)
            b0 = 0.99765 * b0 + w * 0.0990460
            b1 = 0.96300 * b1 + w * 0.2965164
            b2 = 0.57000 * b2 + w * 1.0526913
            noise[i] = b0 + b1 + b2 + w * 0.1848
        if noise_type == "speech_modulated":
            mod_hz = rng.uniform(3.0, 6.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            two_pi_f = 2.0 * math.pi * mod_hz / float(sample_rate)
            for i in range(n):
                envelope = 0.625 + 0.375 * math.sin(two_pi_f * i + phase)
                noise[i] *= envelope

    sig_rms = math.sqrt(sum(x * x for x in data) / float(n))
    noise_rms = math.sqrt(sum(x * x for x in noise) / float(n))
    if noise_rms <= 1e-12:
        return data
    ref_rms = sig_rms if sig_rms > 1e-8 else 1e-4
    scale = (ref_rms * (10.0 ** (-snr_db / 20.0))) / noise_rms
    return [d + nv * scale for d, nv in zip(data, noise, strict=True)]


def _g711_ulaw_python(data: list[float], *, levels: float = 127.0) -> list[float]:
    """ITU-T G.711 mu-law compand (mu=255), symmetric quantization, and expand."""
    log_denom = math.log(1.0 + _G711_MU)
    out: list[float] = []
    for raw in data:
        x = 1.0 if raw > 1.0 else (-1.0 if raw < -1.0 else raw)
        if x == 0.0:
            out.append(0.0)
            continue
        sign = 1.0 if x > 0.0 else -1.0
        y = sign * (math.log(1.0 + _G711_MU * abs(x)) / log_denom)
        y_q = round(y * levels) / levels
        if y_q == 0.0:
            out.append(0.0)
            continue
        sign_q = 1.0 if y_q > 0.0 else -1.0
        x_hat = sign_q * ((math.pow(1.0 + _G711_MU, abs(y_q)) - 1.0) / _G711_MU)
        out.append(1.0 if x_hat > 1.0 else (-1.0 if x_hat < -1.0 else x_hat))
    return out


def _g711_alaw_python(data: list[float], *, levels: float = 127.0) -> list[float]:
    """ITU-T G.711 A-law compand (A=87.6), symmetric quantization, and expand."""
    inv_a = 1.0 / _G711_A
    denom = 1.0 + math.log(_G711_A)
    lin_thresh = 1.0 / denom
    out: list[float] = []
    for raw in data:
        x = 1.0 if raw > 1.0 else (-1.0 if raw < -1.0 else raw)
        ax = abs(x)
        if ax == 0.0:
            out.append(0.0)
            continue
        sign = 1.0 if x > 0.0 else -1.0
        ay = (_G711_A * ax) / denom if ax < inv_a else (1.0 + math.log(_G711_A * ax)) / denom
        y_q = round(sign * ay * levels) / levels
        ay_q = abs(y_q)
        if ay_q == 0.0:
            out.append(0.0)
            continue
        sign_q = 1.0 if y_q > 0.0 else -1.0
        if ay_q < lin_thresh:
            ax_hat = (ay_q * denom) / _G711_A
        else:
            ax_hat = math.exp(ay_q * denom - 1.0) / _G711_A
        x_hat = sign_q * ax_hat
        out.append(1.0 if x_hat > 1.0 else (-1.0 if x_hat < -1.0 else x_hat))
    return out


def _gsm_narrowband_python(data: list[float]) -> list[float]:
    """Approximate GSM-FR narrowband tilt, soft tanh saturation, and coarse mu-law quantization."""
    if not data:
        return []
    inv_tanh_drive = 1.0 / math.tanh(_GSM_DRIVE)
    shaped = [math.tanh(_GSM_DRIVE * data[0]) * inv_tanh_drive]
    for i in range(1, len(data)):
        tilted = data[i] - _GSM_TILT * data[i - 1]
        shaped.append(math.tanh(_GSM_DRIVE * tilted) * inv_tanh_drive)
    return _g711_ulaw_python(shaped, levels=_GSM_ULAW_LEVELS)


def _apply_biquad_section_python(
    data: list[float],
    fc_hz: float,
    sample_rate: int,
    q: float,
    *,
    highpass: bool,
) -> list[float]:
    w0 = 2.0 * math.pi * fc_hz / float(sample_rate)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    if highpass:
        b0 = ((1.0 + cos_w0) * 0.5) / a0
        b1 = -(1.0 + cos_w0) / a0
    else:
        b0 = ((1.0 - cos_w0) * 0.5) / a0
        b1 = (1.0 - cos_w0) / a0
    b2 = b0
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0

    out = [0.0] * len(data)
    z1 = 0.0
    z2 = 0.0
    for i, x in enumerate(data):
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        out[i] = y
    return out


def _apply_narrowband_biquad_python(
    data: list[float],
    sample_rate: int,
    low_hz: float = _TELEPHONY_LOW_HZ,
    high_hz: float = _TELEPHONY_HIGH_HZ,
) -> list[float]:
    nyquist = 0.5 * float(sample_rate)
    low = min(low_hz, nyquist * 0.45)
    high = min(high_hz, nyquist * 0.95)
    if sample_rate < 100 or not (0.0 < low < high < nyquist) or len(data) < 8:
        return list(data)
    out = data
    for q in _BIQUAD_BUTTER4_QS:
        out = _apply_biquad_section_python(out, low, sample_rate, q, highpass=True)
    for q in _BIQUAD_BUTTER4_QS:
        out = _apply_biquad_section_python(out, high, sample_rate, q, highpass=False)
    return out


def _apply_telephony_codec_python(data: list[float], sample_rate: int, codec: str) -> list[float]:
    """Pure-Python 8 kHz telephony pipeline with 4th-order anti-alias/anti-image biquads."""
    n_orig = len(data)
    if sample_rate > _TELEPHONY_SR:
        # Anti-alias narrowband filter before decimation prevents >4 kHz tones folding in-band.
        filtered = _apply_narrowband_biquad_python(data, sample_rate)
        n_8k = max(1, int(round(n_orig * float(_TELEPHONY_SR) / float(sample_rate))))
        work = _resample_linear_python(filtered, n_8k)
    else:
        work = _apply_narrowband_biquad_python(data, sample_rate)

    if codec == "g711_ulaw":
        work = _g711_ulaw_python(work)
    elif codec == "g711_alaw":
        work = _g711_alaw_python(work)
    elif codec == "gsm_narrowband":
        work = _gsm_narrowband_python(work)
    else:
        raise ValueError(f"Unsupported telephony codec: {codec!r}.")

    if sample_rate > _TELEPHONY_SR:
        work = _resample_linear_python(work, n_orig)
        # Anti-imaging pass suppresses >4 kHz harmonics introduced by linear upsampling.
        work = _apply_narrowband_biquad_python(work, sample_rate)
    return work


def _apply_speakerphone_echo_python(
    data: list[float],
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random,
) -> list[float]:
    delay_ms = rng.uniform(config.echo_delay_ms_min, config.echo_delay_ms_max)
    atten_db = rng.uniform(config.echo_attenuation_db_min, config.echo_attenuation_db_max)
    n = len(data)
    delay_samples = int(round(delay_ms * float(sample_rate) / 1000.0))
    if delay_samples <= 0 or delay_samples >= n:
        return list(data)

    gain1 = 10.0 ** (-atten_db / 20.0)
    gain2 = 10.0 ** (-(atten_db + 6.0) / 20.0)
    mixed = list(data)
    for i in range(delay_samples, n):
        mixed[i] += gain1 * data[i - delay_samples]
    delay2 = 2 * delay_samples
    if delay2 < n:
        for i in range(delay2, n):
            mixed[i] += gain2 * data[i - delay2]

    orig_peak = max((abs(x) for x in data), default=0.0)
    mixed_peak = max((abs(x) for x in mixed), default=0.0)
    if orig_peak > 1e-8 and mixed_peak > orig_peak:
        scale = orig_peak / mixed_peak
        mixed = [x * scale for x in mixed]
    return mixed


def _apply_voip_plc_python(
    data: list[float],
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random,
) -> list[float]:
    n = len(data)
    max_total_drop = int(n * _VOIP_MAX_DROP_FRACTION)
    if n <= 1 or max_total_drop <= 0:
        return list(data)

    num_bursts = rng.randint(1, config.voip_max_bursts)
    min_w = max(1, int(round(config.voip_burst_ms_min * float(sample_rate) / 1000.0)))
    max_w = max(min_w, int(round(config.voip_burst_ms_max * float(sample_rate) / 1000.0)))
    ramp_len = max(0, int(round(_VOIP_RAMP_MS * float(sample_rate) / 1000.0)))

    out = list(data)
    remaining = max_total_drop
    for _ in range(num_bursts):
        if remaining <= 0:
            break
        width = min(rng.randint(min_w, max_w), remaining)
        start = rng.randint(0, n - width)
        floor = rng.uniform(0.0, 0.05)
        eff_ramp = min(ramp_len, width // 2)
        for k in range(width):
            if k < eff_ramp:
                edge = k + 1
                gain = floor + (1.0 - floor) * 0.5 * (
                    1.0 + math.cos(math.pi * float(edge) / float(eff_ramp + 1))
                )
            elif k >= width - eff_ramp:
                edge = width - k
                gain = floor + (1.0 - floor) * 0.5 * (
                    1.0 + math.cos(math.pi * float(edge) / float(eff_ramp + 1))
                )
            else:
                gain = floor
            out[start + k] *= gain
        remaining -= width
    return out


def _augment_waveform_python(
    samples: Any,
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random,
    max_samples: int,
) -> Any:
    out, kind = _extract_1d_python_samples(samples)
    if config.prob <= 0.0 or rng.random() >= config.prob:
        return _wrap_python_samples(out, samples, kind)

    if config.speed_prob > 0.0 and rng.random() < config.speed_prob:
        factor = rng.uniform(config.speed_min, config.speed_max)
        if abs(factor - 1.0) > 1e-6:
            new_len = _compute_speed_output_len(len(out), factor, max_samples)
            out = _resample_linear_python(out, new_len)

    if config.reverb_prob > 0.0 and rng.random() < config.reverb_prob:
        out = _apply_reverb_python(out, sample_rate, rng)

    if config.speakerphone_echo_prob > 0.0 and rng.random() < config.speakerphone_echo_prob:
        out = _apply_speakerphone_echo_python(out, sample_rate, config, rng)

    if config.bandpass_prob > 0.0 and rng.random() < config.bandpass_prob:
        out = _apply_bandpass_python(out, sample_rate, rng)

    if config.noise_prob > 0.0 and rng.random() < config.noise_prob:
        out = _apply_colored_noise_python(out, sample_rate, config, rng)

    if config.telephony_codec_prob > 0.0 and rng.random() < config.telephony_codec_prob:
        codec = rng.choice(config.telephony_codecs)
        out = _apply_telephony_codec_python(out, sample_rate, codec)

    if config.voip_plc_prob > 0.0 and rng.random() < config.voip_plc_prob:
        out = _apply_voip_plc_python(out, sample_rate, config, rng)

    if config.gain_prob > 0.0 and rng.random() < config.gain_prob:
        gain_db = rng.uniform(config.gain_db_min, config.gain_db_max)
        scale = 10.0 ** (gain_db / 20.0)
        out = [x * scale for x in out]

    if (
        config.time_drop_prob > 0.0
        and config.max_drop_chunks > 0
        and config.max_drop_ratio > 0.0
        and len(out) > 1
        and rng.random() < config.time_drop_prob
    ):
        n_cur = len(out)
        num_chunks = rng.randint(1, config.max_drop_chunks)
        remaining = min(n_cur - 1, max(1, int(n_cur * config.max_drop_ratio)))
        for chunk_idx in range(num_chunks):
            if remaining <= 0:
                break
            chunks_left = num_chunks - chunk_idx
            chunk_cap = max(1, remaining // chunks_left)
            width = rng.randint(1, chunk_cap)
            start = rng.randint(0, n_cur - width)
            for pos in range(start, start + width):
                out[pos] = 0.0
            remaining -= width

    if len(out) > max_samples:
        out = out[:max_samples]
    elif len(out) < MIN_AUDIO_SAMPLES:
        out.extend([0.0] * (MIN_AUDIO_SAMPLES - len(out)))

    cleaned: list[float] = []
    for x in out:
        if math.isnan(x):
            cleaned.append(0.0)
        elif math.isinf(x):
            cleaned.append(1.0 if x > 0.0 else -1.0)
        elif x > 1.0:
            cleaned.append(1.0)
        elif x < -1.0:
            cleaned.append(-1.0)
        else:
            cleaned.append(x)
    return _wrap_python_samples(cleaned, samples, kind)


def augment_waveform(
    samples: Any,
    sample_rate: int,
    config: AudioAugmentConfig,
    rng: random.Random | None = None,
) -> Any:
    """Apply deterministic robustness augmentations to a 1D waveform without mutation.

    Validates ``sample_rate > 0``, 1D non-empty finite input, and duration bounds.
    When ``config.prob <= 0.0`` or the gate draw is ``>= config.prob``, returns an
    untouched float32 copy. Otherwise applies speed perturbation, synthetic RIR
    reverb, speakerphone echo, telephony/podcast bandpass filtering, colored noise,
    8 kHz telephony codec degradation (G.711 mu-law / A-law / GSM narrowband), VoIP
    packet-loss concealment bursts, gain scaling, and short time dropout, returning
    a finite float32 1D array clipped to ``[-1.0, 1.0]`` with length in
    ``[160, int(max_output_duration_s * sample_rate)]``.
    """
    if not isinstance(config, AudioAugmentConfig):
        raise ValueError(f"config must be an AudioAugmentConfig, got {type(config).__name__}.")
    sr = _require_strict_int(sample_rate, "sample_rate", min_value=1)
    max_samples = int(math.floor(config.max_output_duration_s * float(sr) + 1e-9))
    if max_samples < MIN_AUDIO_SAMPLES:
        raise ValueError(
            f"max_output_duration_s ({config.max_output_duration_s}) at sample_rate={sr} "
            f"yields {max_samples} samples (< MIN_AUDIO_SAMPLES={MIN_AUDIO_SAMPLES})."
        )

    eff_rng = rng if rng is not None else random.Random()  # noqa: S311
    np_mod = _try_import("numpy")
    if np_mod is not None:
        if isinstance(samples, np_mod.ndarray):
            return _augment_waveform_numpy(samples, sr, config, eff_rng, max_samples, np_mod)
        if not hasattr(samples, "shape") and isinstance(samples, (list, tuple, array.array)):
            values, kind = _extract_1d_python_samples(samples)
            if config.prob <= 0.0 or eff_rng.random() >= config.prob:
                return _wrap_python_samples(values, samples, kind)
            arr_out = _augment_waveform_numpy(
                values, sr, config, eff_rng, max_samples, np_mod, skip_gate=True
            )
            return _wrap_python_samples([float(x) for x in arr_out.tolist()], samples, kind)
    return _augment_waveform_python(samples, sr, config, eff_rng, max_samples)


# ---------------------------------------------------------------------------
# SpecAugment (2D / 3D torch.Tensor, numpy.ndarray, or nested Python list)
# ---------------------------------------------------------------------------


def _validate_valid_lengths(
    valid_lengths: Sequence[int] | None,
    expected_count: int,
) -> list[int] | None:
    if valid_lengths is None:
        return None
    if len(valid_lengths) != expected_count:
        raise ValueError(
            f"valid_lengths length ({len(valid_lengths)}) must match batch size ({expected_count})."
        )
    return [
        _require_strict_int(val, f"valid_lengths[{idx}]", min_value=0)
        for idx, val in enumerate(valid_lengths)
    ]


def _sample_spec_masks(
    n_mels: int,
    eff_t: int,
    config: SpecAugmentConfig,
    rng: random.Random,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    freq_spans: list[tuple[int, int]] = []
    time_spans: list[tuple[int, int]] = []
    if n_mels <= 0 or eff_t <= 0:
        return (freq_spans, time_spans)

    freq_cap = min(config.max_freq_width, n_mels)
    if freq_cap > 0:
        for _ in range(config.num_freq_masks):
            width = rng.randint(1, freq_cap)
            start = rng.randint(0, n_mels - width)
            freq_spans.append((start, start + width))

    time_cap = min(config.max_time_width, int(eff_t * config.max_time_ratio), eff_t)
    if time_cap > 0:
        for _ in range(config.num_time_masks):
            width = rng.randint(1, time_cap)
            start = rng.randint(0, eff_t - width)
            time_spans.append((start, start + width))

    return (freq_spans, time_spans)


def _apply_spec_augment_array_or_tensor(
    features: Any,
    config: SpecAugmentConfig,
    rng: random.Random,
    mask_value: float,
    valid_lengths: Sequence[int] | None,
) -> Any:
    shape = tuple(int(dim) for dim in features.shape)
    if len(shape) not in (2, 3):
        raise ValueError(
            f"features must be 2D (n_mels, T) or 3D (B, n_mels, T), got shape {shape}."
        )

    out = features.clone() if hasattr(features, "clone") else features.copy()
    if len(shape) == 2:
        n_mels, total_t = shape
        lengths = _validate_valid_lengths(valid_lengths, 1)
        eff_t = total_t if lengths is None else min(total_t, lengths[0])
        if config.prob <= 0.0 or eff_t <= 0 or n_mels <= 0 or rng.random() >= config.prob:
            return out
        freq_spans, time_spans = _sample_spec_masks(n_mels, eff_t, config, rng)
        for f0, f1 in freq_spans:
            out[f0:f1, :eff_t] = mask_value
        for t0, t1 in time_spans:
            out[:, t0:t1] = mask_value
        return out

    batch_size, n_mels, total_t = shape
    lengths = _validate_valid_lengths(valid_lengths, batch_size)
    if config.prob <= 0.0 or batch_size == 0 or n_mels == 0 or total_t == 0:
        return out

    for b_idx in range(batch_size):
        eff_t = total_t if lengths is None else min(total_t, lengths[b_idx])
        if eff_t <= 0 or rng.random() >= config.prob:
            continue
        freq_spans, time_spans = _sample_spec_masks(n_mels, eff_t, config, rng)
        for f0, f1 in freq_spans:
            out[b_idx, f0:f1, :eff_t] = mask_value
        for t0, t1 in time_spans:
            out[b_idx, :, t0:t1] = mask_value
    return out


def _apply_spec_augment_nested_list(
    features: list[Any],
    config: SpecAugmentConfig,
    rng: random.Random,
    mask_value: float,
    valid_lengths: Sequence[int] | None,
) -> list[Any]:
    if not features or not isinstance(features[0], list):
        raise ValueError("features must be a 2D (n_mels, T) or 3D (B, n_mels, T) nested list.")

    is_3d = bool(features[0]) and isinstance(features[0][0], list)
    if not is_3d:
        n_mels = len(features)
        total_t = len(features[0])
        for row in features:
            if not isinstance(row, list) or len(row) != total_t:
                raise ValueError("2D features list must be rectangular.")
        out_2d = [[float(v) for v in row] for row in features]
        lengths = _validate_valid_lengths(valid_lengths, 1)
        eff_t = total_t if lengths is None else min(total_t, lengths[0])
        if config.prob <= 0.0 or eff_t <= 0 or n_mels <= 0 or rng.random() >= config.prob:
            return out_2d
        freq_spans, time_spans = _sample_spec_masks(n_mels, eff_t, config, rng)
        for f0, f1 in freq_spans:
            for f_idx in range(f0, f1):
                for t_idx in range(eff_t):
                    out_2d[f_idx][t_idx] = mask_value
        for t0, t1 in time_spans:
            for f_idx in range(n_mels):
                for t_idx in range(t0, t1):
                    out_2d[f_idx][t_idx] = mask_value
        return out_2d

    batch_size = len(features)
    n_mels = len(features[0])
    total_t = len(features[0][0]) if n_mels > 0 else 0
    out_3d: list[list[list[float]]] = []
    for sample in features:
        if not isinstance(sample, list) or len(sample) != n_mels:
            raise ValueError("3D features list must be rectangular.")
        sample_copy: list[list[float]] = []
        for row in sample:
            if not isinstance(row, list) or len(row) != total_t:
                raise ValueError("3D features list must be rectangular.")
            sample_copy.append([float(v) for v in row])
        out_3d.append(sample_copy)

    lengths = _validate_valid_lengths(valid_lengths, batch_size)
    if config.prob <= 0.0 or batch_size == 0 or n_mels == 0 or total_t == 0:
        return out_3d

    for b_idx in range(batch_size):
        eff_t = total_t if lengths is None else min(total_t, lengths[b_idx])
        if eff_t <= 0 or rng.random() >= config.prob:
            continue
        freq_spans, time_spans = _sample_spec_masks(n_mels, eff_t, config, rng)
        for f0, f1 in freq_spans:
            for f_idx in range(f0, f1):
                for t_idx in range(eff_t):
                    out_3d[b_idx][f_idx][t_idx] = mask_value
        for t0, t1 in time_spans:
            for f_idx in range(n_mels):
                for t_idx in range(t0, t1):
                    out_3d[b_idx][f_idx][t_idx] = mask_value
    return out_3d


def apply_spec_augment(
    features: Any,
    config: SpecAugmentConfig,
    rng: random.Random | None = None,
    mask_value: float = 0.0,
    *,
    valid_lengths: Sequence[int] | None = None,
) -> Any:
    """Apply frequency and time SpecAugment masks to 2D or 3D mel features without mutation.

    Supports ``torch.Tensor`` (via ``.clone()``), ``numpy.ndarray`` (via ``.copy()``),
    and 2D/3D nested Python lists of shapes ``(n_mels, T)`` or ``(B, n_mels, T)``.
    When ``valid_lengths`` is provided, masks are strictly bounded to ``[0, valid_lengths[b])``
    so padded frames are never modified.
    """
    if not isinstance(config, SpecAugmentConfig):
        raise ValueError(f"config must be a SpecAugmentConfig, got {type(config).__name__}.")
    mval = _require_finite_float(mask_value, "mask_value")
    eff_rng = rng if rng is not None else random.Random()  # noqa: S311

    if hasattr(features, "shape") and (hasattr(features, "clone") or hasattr(features, "copy")):
        return _apply_spec_augment_array_or_tensor(features, config, eff_rng, mval, valid_lengths)
    if isinstance(features, list):
        return _apply_spec_augment_nested_list(features, config, eff_rng, mval, valid_lengths)
    raise ValueError(
        "features must be a 2D/3D torch.Tensor, numpy.ndarray, or nested list, "
        f"got {type(features).__name__}."
    )


__all__ = [
    "MIN_AUDIO_SAMPLES",
    "AudioAugmentConfig",
    "SpecAugmentConfig",
    "apply_spec_augment",
    "augment_waveform",
]
