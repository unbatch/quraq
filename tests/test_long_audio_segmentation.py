"""Long-recording and silence handling of the model server adapters, with fake runtimes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from quraq.serve_bridge import (
    InferenceResult,
    Qwen3ASRInferenceAdapter,
    StreamInferenceAdapter,
    _disable_cudnn_attention,
    create_bridge_server,
)
from quraq.speech_segmentation import (
    FLAGSHIP_WHOLE_CLIP_S,
    WHOLE_CLIP_S,
    SpeechDetectorUnavailableError,
    SpeechSegmenter,
    cut_long_audio,
    require_speech_detector,
    resample_waveform,
    to_mono,
)

_SPEECH_RATES = (8_000, 16_000, 48_000)


def make_wave(
    sample_rate_hz: int,
    duration_s: float,
    speech: list[tuple[float, float]],
) -> np.ndarray:
    """Zeros with a tone in each ``(start_s, end_s)`` span."""
    wave = np.zeros(round(duration_s * sample_rate_hz), dtype=np.float32)
    for start, end in speech:
        a, b = round(start * sample_rate_hz), round(end * sample_rate_hz)
        t = np.arange(b - a) / sample_rate_hz
        wave[a:b] = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    return wave


class _FakeStreamRuntime:
    """Emits one token per piece and records the pieces it was given."""

    class config:  # noqa: N801 - mimics the runtime config object
        blank_id = 1
        sample_rate_hz = 16_000

    def __init__(self) -> None:
        self.pieces: list[np.ndarray] = []
        self.calls = 0

    def _extract_features_pt(self, group: list[Any], sample_rate: int) -> tuple[Any, Any]:
        assert sample_rate == 16_000
        return group, None

    def forward_logits(self, features: Any, attention_mask: Any = None) -> tuple[Any, Any]:
        del attention_mask
        self.calls += 1
        self.pieces.extend(np.asarray(piece) for piece in features)
        logits = [[[0.0, 0.0, 9.0]] for _ in features]  # one non-blank token per piece
        return logits, [1] * len(features)

    def decode_ids(self, ids: list[int]) -> str:
        return "сөз" if ids else ""


class _FakeQwenModel:
    def __init__(self) -> None:
        self.pieces: list[np.ndarray] = []
        self.calls = 0

    def transcribe(self, *, audio: Any, context: str, language: str | None) -> list[Any]:
        del context, language
        self.calls += 1
        out = []
        for piece, rate in audio:
            assert rate in _SPEECH_RATES
            self.pieces.append(np.asarray(piece))
            out.append(type("Item", (), {"text": "сөз сөз", "language": "kk", "confidence": 0.9})())
        return out


def _run_stream(wave: np.ndarray, rate: int) -> tuple[InferenceResult, _FakeStreamRuntime]:
    runtime = _FakeStreamRuntime()
    adapter = StreamInferenceAdapter("quraq-stream-0.6b", device="cpu", runtime=runtime)
    return adapter.transcribe(wave, rate), runtime


def _run_qwen(wave: np.ndarray, rate: int) -> tuple[InferenceResult, _FakeQwenModel]:
    model = _FakeQwenModel()
    adapter = Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", model=model)
    return adapter.transcribe(wave, rate), model


def _cases() -> list[tuple[str, float, list[tuple[float, float]]]]:
    return [
        ("one_pause_46s", 46.0, [(0.0, 23.0), (24.0, 46.0)]),
        ("no_pause_46s", 46.0, [(0.0, 46.0)]),
        ("many_pauses_120s", 120.0, [(i * 6.0, i * 6.0 + 5.0) for i in range(20)]),
        ("speech_only_at_end_120s", 120.0, [(108.0, 118.0)]),
    ]


@pytest.mark.parametrize("backend", ["stream", "qwen"])
@pytest.mark.parametrize("rate", _SPEECH_RATES)
@pytest.mark.parametrize(("name", "duration", "speech"), _cases())
def test_long_recordings_are_cut_at_most_28_s(
    backend: str, rate: int, name: str, duration: float, speech: list[tuple[float, float]]
) -> None:
    wave = make_wave(rate, duration, speech)
    result, fake = _run_stream(wave, rate) if backend == "stream" else _run_qwen(wave, rate)
    model_rate = 16_000 if backend == "stream" else rate
    limit = round((12.0 if backend == "stream" else 25.0) * model_rate)
    pieces = fake.pieces
    assert pieces, name
    assert all(len(p) <= limit for p in pieces), name
    if backend == "stream":
        assert result.text == " ".join(["сөз"] * len(pieces))
    else:
        assert result.text == " ".join(["сөз сөз"] * len(pieces))
        assert result.confidence == pytest.approx(0.9)
    # All speech is inside the pieces: their energy equals the energy of the input.
    energy_in = float(np.sum(np.abs(wave))) / rate
    energy_out = float(sum(np.sum(np.abs(p)) for p in pieces)) / model_rate
    assert energy_out == pytest.approx(energy_in, rel=0.05)
    if name == "speech_only_at_end_120s":
        assert len(pieces) == 1
        assert len(pieces[0]) < 12 * model_rate
    if name == "many_pauses_120s":
        assert len(pieces) >= 5
        # Cuts fall into pauses: every piece ends in silence.
        assert all(abs(float(p[-1])) < 0.02 for p in pieces)


def test_one_pause_is_cut_inside_the_pause() -> None:
    rate = 16_000
    wave = make_wave(rate, 46.0, [(0.0, 23.0), (24.0, 46.0)])
    split = SpeechSegmenter().split(wave, rate)
    assert len(split.pieces) == 2
    cut = split.pieces[0][1]
    assert 23.0 * rate <= cut <= 24.0 * rate
    assert float(np.abs(wave[cut - 1 : cut + 1]).max()) == 0.0


def test_no_pause_is_cut_at_lowest_probability_in_late_window() -> None:
    rate = 16_000
    wave = make_wave(rate, 46.0, [(0.0, 46.0)])
    # One quiet frame (probability 0) at 20.0 s; everywhere else is speech.
    quiet = round(20.0 * rate)
    wave[quiet : quiet + 512] = 0.001
    split = SpeechSegmenter(max_piece_s=28.0).split(wave, rate)
    assert len(split.pieces) == 2
    assert abs(split.pieces[0][1] - quiet) <= 512


@pytest.mark.parametrize("rate", _SPEECH_RATES)
def test_no_speech_returns_empty_without_calling_the_model(rate: int) -> None:
    quiet = np.full(round(46.0 * rate), 0.0005, dtype=np.float32)  # noise below the detector
    stream_result, runtime = _run_stream(quiet, rate)
    qwen_result, model = _run_qwen(quiet, rate)
    assert stream_result.text == "" and stream_result.confidence is None
    assert qwen_result.text == "" and qwen_result.confidence is None
    assert runtime.calls == 0
    assert model.calls == 0


@pytest.mark.parametrize("rate", _SPEECH_RATES)
def test_exactly_28_s_goes_to_the_model_untouched(rate: int) -> None:
    wave = make_wave(rate, 28.0, [(1.0, 27.0)])
    _, model = _run_qwen(wave, rate)
    assert model.calls == 1 and len(model.pieces) == 1
    assert np.array_equal(model.pieces[0], wave)
    _, runtime = _run_stream(wave, rate)
    assert len(runtime.pieces) == 1 and len(runtime.pieces[0]) == 28 * 16_000


def test_short_clip_keeps_leading_and_trailing_silence() -> None:
    wave = make_wave(16_000, 10.0, [(4.0, 5.0)])
    _, model = _run_qwen(wave, 16_000)
    assert len(model.pieces[0]) == len(wave)


def test_pieces_are_batched_eight_per_runtime_call() -> None:
    wave = make_wave(16_000, 120.0, [(i * 6.0, i * 6.0 + 5.0) for i in range(20)])
    _, runtime = _run_stream(wave, 16_000)
    assert len(runtime.pieces) >= 10
    assert runtime.calls == -(-len(runtime.pieces) // 8)


def test_confidence_is_weighted_by_token_count() -> None:
    class _Model:
        def transcribe(self, *, audio: Any, context: str, language: str | None) -> list[Any]:
            del audio, context, language
            first = type("I", (), {"text": "a b c", "language": "kk", "confidence": 0.9})()
            second = type("I", (), {"text": "d", "language": "kk", "confidence": 0.5})()
            return [first, second]

    wave = make_wave(16_000, 46.0, [(0.0, 23.0), (24.0, 46.0)])
    adapter = Qwen3ASRInferenceAdapter("quraq-1.7b", device="cpu", model=_Model())
    result = adapter.transcribe(wave, 16_000)
    assert result.text == "a b c d"
    assert result.confidence == pytest.approx((0.9 * 3 + 0.5) / 4)


def test_missing_speech_detector_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import quraq.speech_segmentation as module

    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SpeechDetectorUnavailableError, match="silero-vad"):
        require_speech_detector()


def test_server_start_fails_without_speech_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    import quraq.serve_bridge as bridge
    import quraq.speech_segmentation as module

    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(bridge, "require_speech_detector", require_speech_detector)
    with pytest.raises(SpeechDetectorUnavailableError):
        create_bridge_server(backend="stream", model_id="x/y", port=0)


def test_recording_with_too_little_speech_counts_as_silent() -> None:
    segmenter = SpeechSegmenter()
    assert not segmenter.split(make_wave(16_000, 5.0, [(1.0, 1.15)]), 16_000).has_speech
    assert segmenter.split(make_wave(16_000, 5.0, [(1.0, 1.3)]), 16_000).has_speech


def test_cut_long_audio_helper_returns_mono_pieces_at_the_original_rate() -> None:
    rate = 44_100
    mono = make_wave(rate, 120.0, [(i * 6.0, i * 6.0 + 5.0) for i in range(20)])
    stereo = np.stack([mono, mono], axis=1)
    pieces = cut_long_audio(stereo, rate)
    assert len(pieces) >= 5
    assert all(p.ndim == 1 and len(p) <= 25 * rate for p in pieces)
    assert cut_long_audio(np.zeros((rate * 5, 2), dtype=np.float32), rate) == []
    short = make_wave(rate, 10.0, [(1.0, 9.0)])
    only = cut_long_audio(short, rate)
    assert len(only) == 1 and np.array_equal(only[0], short)


def test_a_33_s_clip_stays_whole_for_the_large_model_and_is_cut_for_stream() -> None:
    assert (WHOLE_CLIP_S, FLAGSHIP_WHOLE_CLIP_S) == (28.0, 35.0)
    rate = 16_000
    clip = make_wave(rate, 33.0, [(i * 5.5, i * 5.5 + 5.0) for i in range(6)])
    whole = cut_long_audio(clip, rate, model="flagship")
    assert len(whole) == 1 and np.array_equal(whole[0], clip)
    assert len(cut_long_audio(clip, rate, model="stream")) > 1


def test_cudnn_attention_is_turned_off_where_torch_offers_the_switch() -> None:
    calls: list[bool] = []
    cuda = SimpleNamespace(enable_cudnn_sdp=calls.append)
    _disable_cudnn_attention(SimpleNamespace(backends=SimpleNamespace(cuda=cuda)))
    assert calls == [False]
    _disable_cudnn_attention(SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace())))


def test_to_mono_averages_either_channel_layout() -> None:
    frames = np.stack([np.ones(1000), np.zeros(1000)], axis=1).astype(np.float32)
    assert np.allclose(to_mono(frames), 0.5) and to_mono(frames).shape == (1000,)
    assert np.allclose(to_mono(frames.T), 0.5)
    flat = np.ones(10, dtype=np.float32)
    assert to_mono(flat) is flat
    assert to_mono([0.1, 0.2]) == [0.1, 0.2]


def test_resample_waveform_keeps_a_tone_without_aliasing() -> None:
    t = np.arange(48_000) / 48_000
    tone = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    out = resample_waveform(tone, 48_000, 16_000)
    assert len(out) == 16_000
    expected = np.sin(2 * np.pi * 440.0 * np.arange(16_000) / 16_000)
    assert np.max(np.abs(out[2000:-2000] - expected[2000:-2000])) < 0.01


_GAP_LAYOUTS: dict[str, tuple[float, list[tuple[float, float]]]] = {
    "middle": (90.0, [(0.0, 10.0), (80.0, 90.0)]),
    "start": (80.0, [(70.0, 80.0)]),
    "end": (80.0, [(0.0, 10.0)]),
    "several": (160.0, [(0.0, 8.0), (40.0, 48.0), (100.0, 108.0), (150.0, 158.0)]),
}


@pytest.mark.parametrize("make", [SpeechSegmenter.for_stream, SpeechSegmenter.for_flagship])
@pytest.mark.parametrize("fill", ["silence", "noise"])
@pytest.mark.parametrize("layout", list(_GAP_LAYOUTS))
def test_long_gaps_without_speech_never_reach_a_model(make: Any, fill: str, layout: str) -> None:
    rate = 16_000
    duration, speech = _GAP_LAYOUTS[layout]
    wave = make_wave(rate, duration, speech)
    if fill == "noise":
        noise = np.random.default_rng(0).standard_normal(len(wave)).astype(np.float32) * 0.0004
        wave = np.where(np.abs(wave) > 0.0, wave, noise).astype(np.float32)
    split = make().split(wave, rate)
    assert split.pieces
    for a, b in split.pieces:
        assert float(np.abs(wave[a:b]).max()) >= 0.15, (a, b)  # every piece holds a tone
    tone_energy = float(np.sum(np.abs(make_wave(rate, duration, speech))))
    kept = sum(float(np.sum(np.abs(wave[a:b]))) for a, b in split.pieces if b > a)
    assert kept == pytest.approx(tone_energy, rel=0.05)
    assert sum(b - a for a, b in split.pieces) < len(wave) * 0.4 or layout == "several"


def test_cut_long_audio_drops_long_gaps() -> None:
    rate = 16_000
    wave = make_wave(rate, 90.0, [(0.0, 10.0), (80.0, 90.0)])
    pieces = cut_long_audio(wave, rate)
    assert len(pieces) == 2
    assert all(float(np.abs(p).max()) >= 0.15 for p in pieces)
    assert sum(len(p) for p in pieces) < 25 * rate


@pytest.mark.parametrize("rate", [16_000, 48_000])
def test_flagship_takes_35_s_whole_and_stream_28_s(rate: int) -> None:
    wave = make_wave(rate, 34.0, [(1.0, 33.0)])
    _, model = _run_qwen(wave, rate)
    assert len(model.pieces) == 1 and np.array_equal(model.pieces[0], wave)
    _, runtime = _run_stream(wave, rate)
    assert len(runtime.pieces) > 1
    longer = make_wave(rate, 37.0, [(1.0, 36.0)])
    _, model = _run_qwen(longer, rate)
    assert len(model.pieces) > 1 and all(len(p) <= 25 * rate for p in model.pieces)
    assert len(cut_long_audio(wave, rate)) == 1
    assert len(cut_long_audio(wave, rate, model="stream")) > 1
