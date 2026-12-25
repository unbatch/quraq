"""Speech segmentation for the model server, built on Silero VAD.

The server needs two things from a recording before it calls a model:

* whether there is any speech at all, so that silent or noise-only audio never reaches a model;
* for recordings longer than ``WHOLE_CLIP_S``, cut points that fall into pauses, so that every
  piece is short enough for the models (both were trained on clips of at most 28 s).

``SpeechSegmenter.split`` returns the pieces as sample ranges of the input waveform. A recording
of at most ``WHOLE_CLIP_S`` seconds with speech is returned whole and untouched.

Speech probabilities come from the ``silero-vad`` package (MIT licence), run through
``onnxruntime`` on the CPU. The model file ships inside the wheel, so nothing is downloaded at
run time. ``torch`` is not used for inference (``silero_vad`` still imports it, and the
TorchScript loader of recent ``torch`` releases cannot read the package's TorchScript model).
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

WHOLE_CLIP_S: float = 28.0
"""Recordings up to this long go to Quraq-Stream whole, in seconds."""

FLAGSHIP_WHOLE_CLIP_S: float = 35.0
"""Recordings up to this long go to Quraq-1.7B whole, in seconds."""

FRAME_S: float = 0.032
"""Duration of one speech-probability frame (512 samples at 16 kHz)."""

_VAD_RATE_HZ: int = 16_000
_SPEECH_THRESHOLD: float = 0.5
_SILENCE_THRESHOLD: float = 0.35
_MIN_SPEECH_RUN_S: float = 0.1
_MIN_SILENCE_S: float = 0.1
_MIN_TOTAL_SPEECH_S: float = 0.2
_TARGET_LEVEL_RMS: float = 0.05  # -26 dBFS: level the detector sees (the models get the original)
_MAX_GAIN: float = (
    31.6  # +30 dB: never turn faint noise into something the detector may take for speech
)

ProbabilityFn = Callable[[Any, int], Sequence[float]]
"""``(mono float32 waveform at 16 kHz, 16000) -> one speech probability per 32 ms frame``."""


class SpeechDetectorUnavailableError(RuntimeError):
    """Raised when the Silero VAD package is missing or cannot be loaded."""


@dataclass(frozen=True, slots=True)
class SpeechSplit:
    """Result of ``SpeechSegmenter.split``.

    ``pieces`` are ``(start, end)`` sample ranges of the input waveform, in order, each at most
    ``max_piece_s`` long. The tuple is empty when the recording holds no speech.
    """

    sample_rate_hz: int
    num_samples: int
    pieces: tuple[tuple[int, int], ...]

    @property
    def has_speech(self) -> bool:
        return bool(self.pieces)


def require_speech_detector() -> None:
    """Fail fast with an actionable message when the speech detector packages are missing."""
    missing = [
        name
        for name, module in (("silero-vad", "silero_vad"), ("onnxruntime", "onnxruntime"))
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise SpeechDetectorUnavailableError(
            f"The speech detector needs the package(s) {', '.join(missing)}, which are not "
            "installed. Install them in this environment with "
            '`pip install silero-vad onnxruntime` (or `pip install -e ".[serve]"`).'
        )


class SileroSpeechProbabilities:
    """Per-frame speech probabilities from the packaged Silero VAD model.

    Uses the batched ONNX model of ``silero-vad`` on the CPU with one thread. It does not
    depend on ``torch``, keeps no state between calls and can be called from several threads.
    """

    def __init__(self) -> None:
        require_speech_detector()
        try:
            silero_vad = importlib.import_module("silero_vad")
            self._model = silero_vad.load_silero_vad(sequence=True)
        except Exception as exc:  # noqa: BLE001 - report any load failure uniformly
            raise SpeechDetectorUnavailableError(
                f"The speech detector failed to load: {type(exc).__name__}: {exc}"
            ) from exc

    def __call__(self, waveform: Any, sample_rate_hz: int) -> list[float]:
        probs = self._model.audio_forward(waveform, sample_rate_hz)
        return [float(p) for p in probs.reshape(-1).tolist()]


def to_mono(waveform: Any) -> Any:
    """Return a 1-D waveform: multi-channel input is averaged, 1-D input is returned as is.

    Accepts ``(frames, channels)`` as written by ``soundfile`` and ``(channels, frames)``
    as used by ``torch``; the axis with at most 8 entries is taken as the channel axis.
    """
    ndim = getattr(waveform, "ndim", None)
    if ndim is None:
        first = waveform[0] if len(waveform) else None
        if first is None or not isinstance(first, (list, tuple)) and not hasattr(first, "ndim"):
            return waveform
    elif ndim == 1:
        return waveform
    np = importlib.import_module("numpy")
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D waveform, got {arr.ndim} dimensions")
    channel_axis = 0 if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0] else 1
    return np.ascontiguousarray(arr.mean(axis=channel_axis, dtype=np.float32))


def resample_waveform(waveform: Any, source_hz: int, target_hz: int) -> Any:
    """Resample a mono float waveform with a polyphase filter (``scipy`` is required)."""
    np = importlib.import_module("numpy")
    arr = np.asarray(waveform, dtype=np.float32)
    if source_hz == target_hz:
        return arr
    signal = importlib.import_module("scipy.signal")
    gcd = math.gcd(source_hz, target_hz)
    out = signal.resample_poly(arr, target_hz // gcd, source_hz // gcd)
    return np.asarray(out, dtype=np.float32)


_cutters: dict[str, SpeechSegmenter] = {}


def cut_long_audio(
    waveform: Any,
    sample_rate_hz: int,
    *,
    model: Literal["flagship", "stream"] = "flagship",
) -> list[Any]:
    """Cut a recording into pieces that a Quraq model transcribes reliably.

    Use this before ``Qwen3ASRModel.transcribe`` (``model="flagship"``) or
    ``QuraqStreamModelRuntime.transcribe_batch`` (``model="stream"``) for recordings of more
    than half a minute: both models lose words on long input. Returns mono pieces at the
    original sample rate, in order, to be joined with a space. A recording of at most
    ``WHOLE_CLIP_S`` seconds (``FLAGSHIP_WHOLE_CLIP_S`` for the 1.7B) comes back as one
    piece, unchanged; a recording without speech gives an empty list. Needs
    ``pip install silero-vad onnxruntime``.
    """
    if model not in ("flagship", "stream"):
        raise ValueError("model must be 'flagship' or 'stream'")
    require_speech_detector()
    segmenter = _cutters.get(model)
    if segmenter is None:
        segmenter = _cutters[model] = (
            SpeechSegmenter.for_flagship() if model == "flagship" else SpeechSegmenter.for_stream()
        )
    mono = to_mono(waveform)
    split = segmenter.split(mono, sample_rate_hz)
    return [mono[a:b] for a, b in split.pieces]


@dataclass(frozen=True, slots=True)
class _Gap:
    start: int  # first non-speech frame
    end: int  # first frame of the next speech run


class SpeechSegmenter:
    """Finds speech in a recording and cuts long recordings at pauses.

    ``whole_clip_s``: a recording up to this long that contains speech is returned as one
    piece, untouched. ``max_piece_s``: longest piece of a longer recording. ``pause_s``:
    shortest silence that counts as a pause worth cutting at. ``pad_s``: silence kept before the
    first and after the last word of a long recording. ``min_speech_s``: total speech needed
    for a recording to count as containing speech at all.
    """

    def __init__(
        self,
        probability_fn: ProbabilityFn | None = None,
        *,
        max_piece_s: float = 25.0,
        whole_clip_s: float = WHOLE_CLIP_S,
        pause_s: float = 0.3,
        pad_s: float = 0.1,
        min_speech_s: float = _MIN_TOTAL_SPEECH_S,
    ) -> None:
        if not (math.isfinite(max_piece_s) and max_piece_s >= 1.0):
            raise ValueError("max_piece_s must be a finite number of at least 1 second")
        if not (math.isfinite(whole_clip_s) and whole_clip_s >= max_piece_s):
            raise ValueError("whole_clip_s must be finite and at least max_piece_s")
        if not (
            math.isfinite(pause_s) and pause_s >= 0.0 and math.isfinite(pad_s) and pad_s >= 0.0
        ):
            raise ValueError("pause_s and pad_s must be finite and non-negative")
        self._probability_fn = probability_fn
        self._max_frames = int(max_piece_s / FRAME_S)
        self._max_piece_s = max_piece_s
        self._whole_clip_s = whole_clip_s
        self._pause_frames = math.ceil(pause_s / FRAME_S)
        self._pad_frames = round(pad_s / FRAME_S)
        self._min_speech_frames = math.ceil(min_speech_s / FRAME_S)

    @classmethod
    def for_stream(cls, probability_fn: ProbabilityFn | None = None) -> SpeechSegmenter:
        """Settings for ``Quraq-Stream-0.6B``: short pieces, cuts only at clear pauses."""
        return cls(probability_fn, max_piece_s=12.0, pause_s=0.3, pad_s=0.15)

    @classmethod
    def for_flagship(cls, probability_fn: ProbabilityFn | None = None) -> SpeechSegmenter:
        """Settings for ``Quraq-1.7B``."""
        return cls(
            probability_fn,
            max_piece_s=25.0,
            whole_clip_s=FLAGSHIP_WHOLE_CLIP_S,
            pause_s=0.3,
            pad_s=0.1,
        )

    def load(self) -> None:
        """Load the speech detector now (raises ``SpeechDetectorUnavailableError`` if missing)."""
        if self._probability_fn is None:
            self._probability_fn = SileroSpeechProbabilities()

    def _probabilities(self, waveform: Any, sample_rate_hz: int) -> list[float]:
        """Return one speech probability per 32 ms frame (computed at 16 kHz)."""
        np = importlib.import_module("numpy")
        self.load()
        assert self._probability_fn is not None
        wave = np.ascontiguousarray(waveform, dtype=np.float32)
        if sample_rate_hz != _VAD_RATE_HZ:
            wave = np.ascontiguousarray(resample_waveform(wave, sample_rate_hz, _VAD_RATE_HZ))
        wave = _normalise_level(wave)
        return [float(p) for p in self._probability_fn(wave, _VAD_RATE_HZ)]

    def split(self, waveform: Any, sample_rate_hz: int) -> SpeechSplit:
        """Cut ``waveform`` into pieces of at most ``max_piece_s`` that contain all speech."""
        if sample_rate_hz < 1:
            raise ValueError("sample_rate_hz must be positive")
        n = len(waveform)
        if n == 0:
            return SpeechSplit(sample_rate_hz, 0, ())
        probs = self._probabilities(waveform, sample_rate_hz)
        runs = _speech_runs(probs)
        if sum(b - a for a, b in runs) < self._min_speech_frames:
            return SpeechSplit(sample_rate_hz, n, ())
        if n <= round(self._whole_clip_s * sample_rate_hz):
            return SpeechSplit(sample_rate_hz, n, ((0, n),))

        def to_sample(frame: int) -> int:
            return min(n, max(0, round(frame * FRAME_S * sample_rate_hz)))

        max_samples = int(self._max_piece_s * sample_rate_hz)
        pieces: list[tuple[int, int]] = []
        for a, b in self._cut_frames(probs, runs):
            start = to_sample(a)
            end = n if b >= len(probs) else min(to_sample(b), start + max_samples)
            if end > start:
                pieces.append((start, end))
        return SpeechSplit(sample_rate_hz, n, tuple(pieces))

    def _cut_frames(
        self, probs: Sequence[float], runs: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Cut every group of speech runs; returns ``(start_frame, end_frame)`` pairs.

        A gap of half a piece or more ends a group and is dropped, so no piece spans a long
        stretch of silence, noise or music. A piece without a speech run is never returned.
        """
        longest_gap = max(1, self._max_frames // 2)
        groups: list[list[tuple[int, int]]] = [[runs[0]]]
        for run in runs[1:]:
            if run[0] - groups[-1][-1][1] >= longest_gap:
                groups.append([])
            groups[-1].append(run)
        pieces: list[tuple[int, int]] = []
        for group in groups:
            pieces.extend(self._cut_group(probs, group))
        return [(a, b) for a, b in pieces if any(ra < b and rb > a for ra, rb in runs)]

    def _cut_group(
        self, probs: Sequence[float], runs: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Greedy left-to-right cuts within one group of speech runs."""
        gaps = [_Gap(runs[i][1], runs[i + 1][0]) for i in range(len(runs) - 1)]
        width = self._max_frames
        first = max(0, runs[0][0] - self._pad_frames)
        last_end = min(len(probs), runs[-1][1] + self._pad_frames)
        pieces: list[tuple[int, int]] = []
        cur = first
        while True:
            limit = cur + width
            if last_end <= limit:
                pieces.append((cur, last_end))
                return pieces
            zone = cur + width // 2
            inside = [g for g in gaps if cur < g.start < limit]
            preferred = [g for g in inside if g.start >= zone or g.end > zone]
            pauses = [g for g in preferred if g.end - g.start >= self._pause_frames]
            if pauses:
                gap: _Gap | None = max(pauses, key=lambda g: (g.end - g.start, g.start))
            elif preferred:
                gap = preferred[-1]
            elif inside:
                gap = inside[-1]
            else:
                gap = None
            if gap is not None:
                lo, hi = max(gap.start, cur + 1), min(gap.end, limit)
            else:
                lo, hi = zone, limit
            cut = _lowest_probability_frame(probs, lo, hi)
            pieces.append((cur, cut))
            cur = cut  # the next piece starts where this one ends, keeping its lead-in


def _normalise_level(wave: Any) -> Any:
    """Boost quiet audio so that the detector sees speech at about -26 dBFS.

    The gain follows the 95th percentile of the 32 ms frame levels, so a few loud frames do not
    hide quiet speech, and it is capped at +30 dB. Loud audio is left alone.
    """
    np = importlib.import_module("numpy")
    frame = 512
    count = len(wave) // frame
    if count == 0:
        return wave
    frames = wave[: count * frame].reshape(count, frame)
    level = float(np.percentile(np.sqrt(np.mean(frames * frames, axis=1)), 95))
    if level <= 0.0:
        return wave
    gain = min(_TARGET_LEVEL_RMS / level, _MAX_GAIN)
    return wave * np.float32(gain) if gain > 1.0 else wave


def _lowest_probability_frame(probs: Sequence[float], lo: int, hi: int) -> int:
    """Frame in ``[lo, hi)`` with the lowest probability; among equals the most central."""
    hi = max(min(hi, len(probs)), lo + 1)
    mid = (lo + hi - 1) / 2.0
    return min(range(lo, hi), key=lambda f: (probs[f] if f < len(probs) else 0.0, abs(f - mid)))


def _speech_runs(probs: Sequence[float]) -> list[tuple[int, int]]:
    """Hysteresis over frame probabilities; returns ``[start, end)`` frame runs of speech."""
    min_speech = math.ceil(_MIN_SPEECH_RUN_S / FRAME_S)
    min_silence = math.ceil(_MIN_SILENCE_S / FRAME_S)
    total = len(probs)
    raw: list[tuple[int, int]] = []
    start: int | None = None
    silence_from: int | None = None
    for f, p in enumerate(probs):
        if start is None:
            if p >= _SPEECH_THRESHOLD:
                start, silence_from = f, None
            continue
        if p >= _SILENCE_THRESHOLD:
            silence_from = None
        elif silence_from is None:
            silence_from = f
        if silence_from is not None and f + 1 - silence_from >= min_silence:
            raw.append((start, silence_from))
            start, silence_from = None, None
    if start is not None:
        raw.append((start, silence_from if silence_from is not None else total))
    return [(a, b) for a, b in raw if b - a >= min_speech]


__all__ = [
    "FRAME_S",
    "FLAGSHIP_WHOLE_CLIP_S",
    "WHOLE_CLIP_S",
    "ProbabilityFn",
    "SileroSpeechProbabilities",
    "SpeechDetectorUnavailableError",
    "SpeechSegmenter",
    "SpeechSplit",
    "cut_long_audio",
    "require_speech_detector",
    "resample_waveform",
    "to_mono",
]
