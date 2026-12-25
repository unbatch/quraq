"""Pure-Python unit tests for phone-call evaluation (``quraq.eval.call_eval``)."""

from __future__ import annotations

import ast
import json
import math
import os
import random
import struct
import sys
import time
import unicodedata
import wave
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quraq.data.manifest import ManifestValidationError
from quraq.eval import call_eval
from quraq.eval.call_eval import (
    ABSOLUTE_NOISE_FLOOR_DBFS,
    MAX_ALLOWED_SEGMENT_S,
    MAX_LOOP_NGRAM,
    CallModelSpec,
    VADConfig,
    compare_models_on_calls,
    detect_repetition_loop,
    discover_call_files,
    prepare_call_segments,
    segment_call_waveform,
)
from quraq.eval.gpu_eval import AudioSegmentSpec, load_audio_segment

_HEAVY_PACKAGES: frozenset[str] = frozenset(
    {"torch", "transformers", "qwen_asr", "numpy", "soundfile", "scipy", "librosa"}
)


def _tone(
    duration_s: float,
    *,
    sr: int = 16_000,
    amp: float = 0.3,
    freq_hz: float = 440.0,
) -> list[float]:
    n = round(duration_s * sr)
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]


def _sine_dbfs(
    duration_s: float, dbfs: float, *, sr: int = 16_000, freq_hz: float = 440.0
) -> list[float]:
    rms = 10.0 ** (dbfs / 20.0)
    amp = rms * math.sqrt(2.0)
    return _tone(duration_s, sr=sr, amp=amp, freq_hz=freq_hz)


def _hiss_dbfs(duration_s: float, dbfs: float, *, sr: int = 16_000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)  # noqa: S311 - deterministic synthetic test signal
    target_rms = 10.0 ** (dbfs / 20.0)
    n = round(duration_s * sr)
    raw = [rng.gauss(0.0, 1.0) for _ in range(n)]
    actual_rms = math.sqrt(sum(x * x for x in raw) / n)
    scale = target_rms / actual_rms
    return [max(-1.0, min(1.0, x * scale)) for x in raw]


def _silence(duration_s: float, *, sr: int = 16_000) -> list[float]:
    return [0.0] * round(duration_s * sr)


def _write_pcm16_wav(
    path: Path,
    channels: Sequence[Sequence[float]],
    *,
    sr: int = 16_000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_ch = len(channels)
    assert n_ch >= 1
    n_frames = len(channels[0])
    assert all(len(ch) == n_frames for ch in channels)
    interleaved: list[int] = []
    for i in range(n_frames):
        for ch in channels:
            clamped = max(-1.0, min(1.0, ch[i]))
            interleaved.append(round(clamped * 32767.0))
    raw = struct.pack(f"<{len(interleaved)}h", *interleaved) if interleaved else b""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw)


def _write_pcm_wav_width(
    path: Path,
    samples: Sequence[float],
    *,
    sr: int = 16_000,
    sampwidth: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    for x in samples:
        clamped = max(-1.0, min(1.0, x))
        if sampwidth == 1:
            raw.append(max(0, min(255, round(clamped * 127.0) + 128)))
        elif sampwidth == 3:
            val = max(-8388608, min(8388607, round(clamped * 8388607.0)))
            if val < 0:
                val += 0x1000000
            raw.extend((val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF))
        elif sampwidth == 4:
            val = max(-2147483648, min(2147483647, round(clamped * 2147483647.0)))
            raw.extend(struct.pack("<i", val))
        else:
            raise AssertionError(f"Unexpected sampwidth={sampwidth}")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(bytes(raw))


def _strict_json_loads(raw_text: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token}")

    return json.loads(raw_text, parse_constant=_reject_constant)


class _FakeCallBackend:
    """Minimal ASRBackend-compatible mock that records exact received AudioSegmentSpecs."""

    def __init__(
        self,
        predictions: dict[str, tuple[str, str]],
        *,
        sleep_s: float = 0.0,
        mutate_input: bool = False,
        drop_last: bool = False,
        audio_root: Path | None = None,
    ) -> None:
        self._predictions = predictions
        self._sleep_s = sleep_s
        self._mutate_input = mutate_input
        self._drop_last = drop_last
        self._audio_root = audio_root
        self.received: list[list[AudioSegmentSpec]] = []

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        snapshot = list(segments)
        self.received.append(snapshot)
        if self._mutate_input and isinstance(segments, list):
            segments.clear()
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        out = [self._predictions.get(seg.sample_id, ("", "kk")) for seg in snapshot]
        if self._drop_last and out:
            return out[:-1]
        return out


# ---------------------------------------------------------------------------
# Zero heavy top-level imports & config validation
# ---------------------------------------------------------------------------


def test_no_top_level_heavy_imports() -> None:
    source_path = Path(call_eval.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".", 1)[0])
    assert top_imports.isdisjoint(_HEAVY_PACKAGES)


def test_vad_config_and_model_spec_validation() -> None:
    cfg = VADConfig()
    assert cfg.target_sr == 16_000
    assert cfg.max_segment_s == 25.0
    assert cfg.max_segment_s <= MAX_ALLOWED_SEGMENT_S

    with pytest.raises(ValueError, match="target_sr"):
        VADConfig(target_sr=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_segment_s"):
        VADConfig(max_segment_s=28.5)
    with pytest.raises(ValueError, match="min_speech_s"):
        VADConfig(min_speech_s=5.0, max_segment_s=5.0)
    with pytest.raises(ValueError, match="energy_threshold_db"):
        VADConfig(energy_threshold_db=2.0)
    with pytest.raises(ValueError, match="finite"):
        VADConfig(frame_ms=float("nan"))
    with pytest.raises(ValueError, match="pad_ms"):
        VADConfig(pad_ms=-10.0)
    with pytest.raises(ValueError, match="frame_ms"):
        VADConfig(frame_ms=600.0)

    spec = CallModelSpec("  ModelA  ", _FakeCallBackend({}))
    assert spec.name == "ModelA"


# ---------------------------------------------------------------------------
# VAD segmentation tests (including hiss and click regressions)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_stdlib", [True, False])
def test_segment_call_waveform_silence_and_short_clips(
    monkeypatch: pytest.MonkeyPatch,
    force_stdlib: bool,
) -> None:
    if force_stdlib:
        monkeypatch.setattr(call_eval, "_try_import", lambda _name: None)

    assert segment_call_waveform([], 16_000, call_id="empty") == []
    assert segment_call_waveform(_silence(2.0), 16_000, call_id="zero") == []

    # Sub -55 dBFS noise must yield 0 segments (absolute noise floor).
    sub_floor_amp = 10.0 ** ((ABSOLUTE_NOISE_FLOOR_DBFS - 10.0) / 20.0)
    quiet_noise = _tone(2.0, amp=sub_floor_amp)
    assert segment_call_waveform(quiet_noise, 16_000, call_id="quiet") == []

    # Very short standalone clip with speech above threshold is kept.
    short_speech = _tone(0.25, amp=0.25)
    short_segs = segment_call_waveform(short_speech, 16_000, call_id="short_ok")
    assert len(short_segs) == 1
    assert short_segs[0].start_s == 0.0
    assert short_segs[0].duration_s == pytest.approx(0.25, abs=1e-3)

    # Very short standalone silence clip yields 0 segments.
    assert segment_call_waveform(_silence(0.2), 16_000, call_id="short_sil") == []

    # Short noise burst inside a longer clip is dropped (< min_speech_s).
    burst_in_long = _silence(1.0) + _tone(0.2, amp=0.3) + _silence(1.0)
    assert segment_call_waveform(burst_in_long, 16_000, call_id="burst") == []


@pytest.mark.parametrize("force_stdlib", [True, False])
def test_segment_call_waveform_phone_hiss_and_loud_click_regressions(
    monkeypatch: pytest.MonkeyPatch,
    force_stdlib: bool,
) -> None:
    if force_stdlib:
        monkeypatch.setattr(call_eval, "_try_import", lambda _name: None)

    # 10s steady -50 dBFS hiss (both pure tone and white noise) -> 0 segments.
    assert segment_call_waveform(_sine_dbfs(10.0, -50.0), 16_000, call_id="hiss_tone") == []
    assert segment_call_waveform(_hiss_dbfs(10.0, -50.0), 16_000, call_id="hiss_noise") == []

    # -20 dBFS speech + 2s -50 dBFS pause + -20 dBFS speech -> 2 clean segments.
    speech_with_hiss_pause = (
        _sine_dbfs(1.5, -20.0) + _hiss_dbfs(2.0, -50.0) + _sine_dbfs(1.5, -20.0)
    )
    segs_hiss = segment_call_waveform(speech_with_hiss_pause, 16_000, call_id="hiss_pause")
    assert len(segs_hiss) == 2
    assert segs_hiss[0].end_s <= 1.75
    assert segs_hiss[1].start_s >= 3.25

    # 3s -40 dBFS sparse speech + 0.24s 0 dBFS click (both with silence & continuous).
    click_with_silence = (
        _silence(3.0) + _sine_dbfs(3.0, -40.0) + _tone(0.24, amp=1.0) + _silence(3.76)
    )
    segs_click_sil = segment_call_waveform(click_with_silence, 16_000, call_id="click_sil")
    assert len(segs_click_sil) == 1
    assert segs_click_sil[0].start_s <= 3.1
    assert segs_click_sil[0].end_s >= 5.9

    click_continuous = _sine_dbfs(3.0, -40.0) + _tone(0.24, amp=1.0)
    segs_click_cont = segment_call_waveform(click_continuous, 16_000, call_id="click_cont")
    assert len(segs_click_cont) == 1
    assert segs_click_cont[0].start_s == 0.0
    assert segs_click_cont[0].end_s >= 3.0


@pytest.mark.parametrize("force_stdlib", [True, False])
def test_segment_call_waveform_valleys_merge_and_forced_dip_split(
    monkeypatch: pytest.MonkeyPatch,
    force_stdlib: bool,
) -> None:
    if force_stdlib:
        monkeypatch.setattr(call_eval, "_try_import", lambda _name: None)

    wav_two = (
        _silence(0.5) + _tone(1.2, amp=0.3) + _silence(1.0) + _tone(1.0, amp=0.28) + _silence(0.5)
    )
    segs = segment_call_waveform(wav_two, 16_000, call_id="call_two")
    assert len(segs) == 2
    assert segs[0].segment_index == 0
    assert segs[1].segment_index == 1
    assert segs[0].end_s <= segs[1].start_s
    assert 0.3 <= segs[0].start_s <= 0.55
    assert 1.65 <= segs[0].end_s <= 1.9
    assert 2.5 <= segs[1].start_s <= 2.75

    # Brief pause (0.2s < min_silence_s=0.45s) merges into 1 segment.
    wav_merge = _tone(0.8, amp=0.3) + _silence(0.2) + _tone(0.8, amp=0.3)
    merged = segment_call_waveform(wav_merge, 16_000, call_id="call_merge")
    assert len(merged) == 1
    assert merged[0].duration_s == pytest.approx(1.8, abs=0.05)

    # Continuous speech > max_segment_s with a clear energy dip inside [0.65 * max, max].
    long_wav = _tone(7.8, amp=0.35) + _tone(0.4, amp=0.04) + _tone(5.0, amp=0.35)
    cfg = VADConfig(max_segment_s=10.0, pad_ms=150.0)
    split_segs = segment_call_waveform(long_wav, 16_000, call_id="call_long", config=cfg)
    assert len(split_segs) == 2
    assert all(s.duration_s <= cfg.max_segment_s + 1e-6 for s in split_segs)
    assert 7.75 <= split_segs[0].end_s <= 8.25
    assert split_segs[1].start_s == pytest.approx(split_segs[0].end_s, abs=1e-6)


def test_segment_call_waveform_pad_clamping_sparse_and_sanitization() -> None:
    # pad_ms=5000.0 must never overlap neighbors or exceed max_segment_s.
    wav_two = (
        _silence(2.0) + _tone(2.0, amp=0.3) + _silence(2.0) + _tone(2.0, amp=0.3) + _silence(2.0)
    )
    cfg_big_pad = VADConfig(max_segment_s=4.0, pad_ms=5000.0)
    padded = segment_call_waveform(wav_two, 16_000, call_id="big_pad", config=cfg_big_pad)
    assert len(padded) == 2
    assert padded[0].duration_s <= cfg_big_pad.max_segment_s + 1e-6
    assert padded[1].duration_s <= cfg_big_pad.max_segment_s + 1e-6
    assert padded[0].end_s <= padded[1].start_s

    # 0.8s speech in 30s of silence (only ~2.6% active) must still be found.
    sparse = _silence(10.0) + _tone(0.8, amp=0.25) + _silence(19.2)
    segs = segment_call_waveform(sparse, 16_000, call_id="sparse")
    assert len(segs) == 1
    assert 9.8 <= segs[0].start_s <= 10.05
    assert 10.75 <= segs[0].end_s <= 11.0

    # Non-finite values and clipping amplitudes are sanitized cleanly.
    dirty = _tone(0.8, amp=2.5)
    dirty[100] = float("nan")
    dirty[200] = float("inf")
    dirty[300] = float("-inf")
    sanitized_segs = segment_call_waveform(dirty, 16_000, call_id="dirty")
    assert len(sanitized_segs) == 1
    assert all(
        math.isfinite(float(x)) and -1.0 <= float(x) <= 1.0 for x in sanitized_segs[0].samples
    )

    with pytest.raises(ValueError, match="channel"):
        segment_call_waveform(_tone(0.6), 16_000, call_id="bad", channel="center")
    with pytest.raises(ValueError, match="call_id"):
        segment_call_waveform(_tone(0.6), 16_000, call_id="   ")
    with pytest.raises(ValueError, match="1-D"):
        segment_call_waveform([[0.1, 0.2], [0.3, 0.4]], 16_000, call_id="bad2d")


# ---------------------------------------------------------------------------
# Stereo splitting, 4-ch, 0-frame, resampling, Unicode IDs, and security
# ---------------------------------------------------------------------------


def test_prepare_call_segments_stereo_multichannel_zero_frame_and_silent(tmp_path: Path) -> None:
    calls_dir = tmp_path / "calls"
    work_dir = tmp_path / "work"

    left = _silence(0.5) + _tone(1.0, amp=0.3) + _silence(2.0) + _tone(1.0, amp=0.3) + _silence(0.5)
    right = _silence(2.0) + _tone(1.0, amp=0.3) + _silence(2.0)
    stereo_path = calls_dir / "call_001.wav"
    _write_pcm16_wav(stereo_path, [left, right], sr=16_000)

    one_sided_path = calls_dir / "call_002.wav"
    _write_pcm16_wav(one_sided_path, [_tone(1.0, amp=0.3), _silence(1.0)], sr=16_000)

    # 4-channel WAV downmixes cleanly to mono.
    four_ch_path = calls_dir / "call_4ch.wav"
    _write_pcm16_wav(
        four_ch_path,
        [_tone(0.8, amp=0.3), _silence(0.8), _silence(0.8), _silence(0.8)],
        sr=16_000,
    )

    # 0-frame WAV yields 0 segments cleanly.
    zero_frame_path = calls_dir / "call_zero.wav"
    _write_pcm16_wav(zero_frame_path, [[]], sr=16_000)

    segs = prepare_call_segments(
        [stereo_path, one_sided_path, four_ch_path, zero_frame_path],
        work_dir,
        split_stereo=True,
    )

    c1_segs = [s for s in segs if s.call_id == "call_001"]
    assert [s.channel for s in c1_segs] == ["left_ch0", "right_ch1", "left_ch0"]
    assert c1_segs[0].start_s <= c1_segs[1].start_s <= c1_segs[2].start_s
    assert all(s.samples is None for s in c1_segs)
    assert all(Path(s.audio_path).parent == (work_dir / "segments").resolve() for s in c1_segs)

    for seg in c1_segs:
        with wave.open(seg.audio_path, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16_000

    assert [s.channel for s in segs if s.call_id == "call_002"] == ["left_ch0"]
    assert [s.channel for s in segs if s.call_id == "call_4ch"] == ["mono"]
    assert [s for s in segs if s.call_id == "call_zero"] == []

    mono_segs = prepare_call_segments([one_sided_path], tmp_path / "work_mono", split_stereo=False)
    assert len(mono_segs) == 1
    assert mono_segs[0].channel == "mono"


def test_prepare_call_segments_unicode_ids_resampling_and_pcm_widths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(call_eval, "_try_import", lambda _name: None)

    wav_ru = tmp_path / "calls" / "Звонок_Айдос.wav"
    _write_pcm16_wav(wav_ru, [_tone(0.8, sr=16_000, amp=0.3)], sr=16_000)
    wav_kk = tmp_path / "calls" / "Қоңырау_Марат.wav"
    _write_pcm16_wav(wav_kk, [_tone(0.8, sr=16_000, amp=0.3)], sr=16_000)

    wav_8k = tmp_path / "a" / "dup.wav"
    _write_pcm16_wav(wav_8k, [_tone(0.8, sr=8_000, amp=0.3)], sr=8_000)
    wav_24bit = tmp_path / "b" / "dup.wav"
    _write_pcm_wav_width(wav_24bit, _tone(0.8, sr=16_000, amp=0.3), sr=16_000, sampwidth=3)
    wav_8bit = tmp_path / "c" / "w8.wav"
    _write_pcm_wav_width(wav_8bit, _tone(0.8, sr=16_000, amp=0.3), sr=16_000, sampwidth=1)
    wav_32bit = tmp_path / "d" / "w32.wav"
    _write_pcm_wav_width(wav_32bit, _tone(0.8, sr=16_000, amp=0.3), sr=16_000, sampwidth=4)

    segs = prepare_call_segments(
        [wav_ru, wav_kk, wav_8k, wav_24bit, wav_8bit, wav_32bit],
        tmp_path / "staged",
        split_stereo=False,
    )
    ids = [s.call_id for s in segs]
    assert "Звонок_Айдос" in ids
    assert "Қоңырау_Марат" in ids
    assert "dup" in ids and "dup_2" in ids
    assert "w8" in ids and "w32" in ids
    assert len(set(ids)) == 6
    for seg in segs:
        with wave.open(seg.audio_path, "rb") as wf:
            assert wf.getframerate() == 16_000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2


def test_read_audio_channels_librosa_zero_sr_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mp3 = tmp_path / "bad.mp3"
    fake_mp3.write_bytes(b"not-real-mp3")

    fake_np = SimpleNamespace(
        float32="float32",
        asarray=lambda v, dtype=None: v,
    )
    fake_librosa = SimpleNamespace(
        load=lambda *_a, **_kw: ([0.1, 0.2], 0),
    )

    def _fake_import(name: str) -> Any | None:
        if name == "numpy":
            return fake_np
        if name == "librosa":
            return fake_librosa
        return None

    monkeypatch.setattr(call_eval, "_try_import", _fake_import)
    with pytest.raises(RuntimeError, match="Unable to read audio file"):
        call_eval._read_audio_channels(fake_mp3, target_sr=16_000, split_stereo=False)


def test_discover_call_files_sorting_and_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "calls"
    f_b = root / "sub" / "b.WAV"
    f_a = root / "a.flac"
    f_ignore = root / "notes.txt"
    f_b.parent.mkdir(parents=True)
    f_a.write_bytes(b"fake")
    f_b.write_bytes(b"fake")
    f_ignore.write_text("ignore", encoding="utf-8")

    found = discover_call_files(root)
    assert found == [f_a.resolve(), f_b.resolve()]
    assert discover_call_files(f_a) == [f_a.resolve()]

    # Traversal, UNC, drive-relative, ADS, unsupported extension, and missing file rejected.
    with pytest.raises(ManifestValidationError):
        discover_call_files(root / ".." / "calls")
    with pytest.raises(ManifestValidationError):
        discover_call_files(Path(r"\\server\share\call.wav"))
    with pytest.raises(ManifestValidationError):
        discover_call_files(Path("C:call.wav"))
    with pytest.raises(ManifestValidationError):
        discover_call_files(Path(f"{f_a}:hidden"))
    with pytest.raises(ValueError, match="Unsupported call audio extension"):
        discover_call_files(f_ignore)
    with pytest.raises(FileNotFoundError):
        discover_call_files(root / "does_not_exist.wav")

    # Symlink / junction inside subdirectory rejected deterministically.
    monkeypatch.setattr(call_eval, "_is_symlink_or_junction", lambda p: p.name == "b.WAV")
    with pytest.raises(ValueError, match="symlink or junction"):
        discover_call_files(root)

    monkeypatch.undo()
    outside = tmp_path / "secret.wav"
    outside.write_bytes(b"secret")
    link_path = root / "sub" / "escape.wav"
    try:
        os.symlink(outside, link_path)
    except OSError:
        return
    with pytest.raises(ValueError, match="symlink or junction"):
        discover_call_files(root)


# ---------------------------------------------------------------------------
# Repetition-loop detection (including NFC, hybrids, degenerate n-gram)
# ---------------------------------------------------------------------------


def test_detect_repetition_loop_multilingual_hybrids_nfd_and_bounds() -> None:
    assert detect_repetition_loop("с такой силы, с такой силы, с такой силы, с такой силы") is True
    assert (
        detect_repetition_loop("бұл өте жақсы, бұл өте жақсы, бұл өте жақсы, бұл өте жақсы") is True
    )
    assert (
        detect_repetition_loop("please hold on please hold on please hold on please hold on")
        is True
    )
    assert detect_repetition_loop("а, а, а, а, а, а") is True
    assert detect_repetition_loop("а, а, а, а, а") is False
    assert detect_repetition_loop("иә иә иә иә", min_ngram=1, min_repeats=4) is True

    # NFD decomposed Cyrillic matches NFC form identically.
    nfd_loop = unicodedata.normalize(
        "NFD",
        "бұл өте жақсы, бұл өте жақсы, бұл өте жақсы, бұл өте жақсы",
    )
    assert detect_repetition_loop(nfd_loop) is True

    # Canon B hybrids count as single hyphenated words.
    assert (
        detect_repetition_loop("Kubernetes-те, Kubernetes-те, Kubernetes-те, Kubernetes-те")
        is False
    )
    assert (
        detect_repetition_loop(
            "Kubernetes-те жасадым, Kubernetes-те жасадым, "
            "Kubernetes-те жасадым, Kubernetes-те жасадым"
        )
        is True
    )
    assert detect_repetition_loop("GitHub-та " * 6) is True

    # Degenerate repeated single-token n-gram ("да", "да") * 2 must NOT bypass
    # single-token threshold (6), whereas distinct ("иә", "да") * 2 IS caught at min_repeats=2.
    assert detect_repetition_loop("да да да да", min_ngram=2, min_repeats=2) is False
    assert detect_repetition_loop("иә да иә да", min_ngram=2, min_repeats=2) is True

    # Natural speech must NOT trigger false positives.
    assert detect_repetition_loop("күшті сұрақ, күшті сұрақ") is False
    assert detect_repetition_loop("жоқ, жоқ, жоқ") is False
    assert detect_repetition_loop("қайда-қайда") is False
    assert detect_repetition_loop("Алло, сәлеметсіз бе! Заказ бойынша звондап тұрмын.") is False
    assert detect_repetition_loop("") is False
    assert detect_repetition_loop("... , !") is False

    # O(N) check on 20k tokens.
    large_clean = " ".join(f"tok{i}" for i in range(20_000))
    assert detect_repetition_loop(large_clean) is False

    with pytest.raises(ValueError, match="min_repeats"):
        detect_repetition_loop("a b", min_repeats=1)
    with pytest.raises(ValueError, match="max_ngram"):
        detect_repetition_loop("a b", min_ngram=4, max_ngram=2)
    with pytest.raises(ValueError, match="max_ngram must be <="):
        detect_repetition_loop("a b", max_ngram=MAX_LOOP_NGRAM + 1)
    with pytest.raises(ValueError, match="text must be a string"):
        detect_repetition_loop(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# End-to-end compare_models_on_calls (all HIGH/MEDIUM/LOW regressions)
# ---------------------------------------------------------------------------


def test_compare_models_on_calls_without_references_and_flat_staging(tmp_path: Path) -> None:
    src_dir = tmp_path / "private_raw_calls_dir"
    out_dir = tmp_path / "eval_out"
    left = _silence(0.5) + _tone(1.0, amp=0.3) + _silence(2.0) + _tone(1.0, amp=0.3) + _silence(0.5)
    right = _silence(2.0) + _tone(1.0, amp=0.3) + _silence(2.0)
    call_path = src_dir / "demo_call.wav"
    _write_pcm16_wav(call_path, [left, right], sr=16_000)

    b1 = _FakeCallBackend(
        {
            "demo_call:left_ch0:0000": ("Алло, сәлеметсіз бе | оператор", "kk"),
            "demo_call:right_ch1:0000": ("Сәлеметсіз бе, рахмет", "kk"),
            "demo_call:left_ch0:0001": ("", "kk"),
        },
        sleep_s=0.01,
        mutate_input=True,
        audio_root=out_dir,
    )
    b2 = _FakeCallBackend(
        {
            "demo_call:left_ch0:0000": (
                "с такой силы, с такой силы, с такой силы, с такой силы",
                "ru",
            ),
            "demo_call:right_ch1:0000": ("Сәлеметсіз бе, рахмет", "kk"),
            "demo_call:left_ch0:0001": ("Қош болыңыз", "kk"),
        },
        sleep_s=0.01,
        audio_root=None,
    )

    result = compare_models_on_calls(
        [call_path],
        [CallModelSpec("ModelA", b1), CallModelSpec("ModelB", b2)],
        out_dir,
        references=None,
        split_stereo=True,
    )

    # Staged segments live directly under output_dir/_segments/*.wav (no double nesting!).
    assert all(s.audio_path.parent == (out_dir / "_segments").resolve() for s in b1.received[0])
    assert not (out_dir / "_segments" / "segments").exists()

    # Both models received the exact same AudioSegmentSpec list despite mutation.
    assert b1.received[0] == b2.received[0]
    assert result["has_references"] is False
    assert result["num_segments"] == 3

    json_text = (out_dir / "call_comparison.json").read_text(encoding="utf-8")
    md_text = (out_dir / "call_comparison_report.md").read_text(encoding="utf-8")
    parsed = _strict_json_loads(json_text)
    assert parsed["report_json_path"] == "call_comparison.json"
    assert parsed["report_md_path"] == "call_comparison_report.md"
    assert all(
        seg["segment_path"].startswith("_segments/")
        and "_segments/segments/" not in seg["segment_path"]
        for seg in parsed["calls"][0]["segments"]
    )
    assert "private_raw_calls_dir" not in json_text
    assert "private_raw_calls_dir" not in md_text
    assert "[00:00–00:02]" in md_text
    assert "[00:02–00:03]" in md_text
    assert "[00:03–00:05]" in md_text
    assert "[left_ch0]" in md_text
    assert "[right_ch1]" in md_text
    assert "`[LOOP]`" in md_text
    assert "*(empty)*" in md_text
    assert "\\| оператор" in md_text


def test_backend_audio_root_contract_and_fail_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_path = tmp_path / "c.wav"
    _write_pcm16_wav(call_path, [_tone(0.8, amp=0.3)], sr=16_000)
    out_dir = tmp_path / "eval_out"
    unrelated_root = tmp_path / "unrelated"
    unrelated_root.mkdir()

    bad_backend = _FakeCallBackend({"c:mono:0000": ("Сәлем", "kk")}, audio_root=unrelated_root)
    with pytest.raises(ValueError, match="audio_root"):
        compare_models_on_calls([call_path], [CallModelSpec("BadRoot", bad_backend)], out_dir)
    # Must fail fast BEFORE creating out_dir / running VAD.
    assert not out_dir.exists()

    # Verify load_audio_segment works on staged segments with allowed_root=out_dir and None.
    good_backend = _FakeCallBackend({"c:mono:0000": ("Сәлем", "kk")}, audio_root=out_dir)
    compare_models_on_calls([call_path], [CallModelSpec("GoodRoot", good_backend)], out_dir)
    staged_path = good_backend.received[0][0].audio_path

    if (
        call_eval._try_import("numpy") is not None
        and call_eval._try_import("soundfile") is not None
    ):
        wav1, sr1 = load_audio_segment(staged_path, allowed_root=out_dir)
        wav2, sr2 = load_audio_segment(staged_path, allowed_root=None)
        assert sr1 == sr2 == 16_000
        assert len(wav1) == len(wav2) > 0
    else:
        # Pure-stdlib stub verification for load_audio_segment allowed_root check.
        class _Arr(list[float]):
            ndim = 1
            size = 1

        fake_np = SimpleNamespace(
            float32="float32",
            asarray=lambda v, dtype=None: _Arr(v),
            ascontiguousarray=lambda v, dtype=None: v,
            isfinite=lambda v: [True] * len(v),
            all=all,
            abs=lambda v: [abs(x) for x in v],
            max=max,
        )

        class _FakeSF:
            def __enter__(self) -> _FakeSF:
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            samplerate = 16_000

            def __len__(self) -> int:
                return 16_000

            def seek(self, _n: int) -> None:
                return None

            def read(self, **_kw: Any) -> list[float]:
                return [0.1] * 800

        fake_sf_mod = SimpleNamespace(SoundFile=lambda *_a, **_kw: _FakeSF())
        monkeypatch.setitem(sys.modules, "numpy", fake_np)
        monkeypatch.setitem(sys.modules, "soundfile", fake_sf_mod)
        wav1, sr1 = load_audio_segment(staged_path, allowed_root=out_dir)
        wav2, sr2 = load_audio_segment(staged_path, allowed_root=None)
        assert sr1 == sr2 == 16_000
        assert len(wav1) == len(wav2) == 800


def test_compare_models_unicode_refs_validation_and_silent_call(tmp_path: Path) -> None:
    src_dir = tmp_path / "calls"
    out_dir = tmp_path / "out_refs"

    left = _silence(0.5) + _tone(1.0, amp=0.3) + _silence(2.0) + _tone(1.0, amp=0.3) + _silence(0.5)
    right = _silence(2.0) + _tone(1.0, amp=0.3) + _silence(2.0)
    call_kk = src_dir / "Қоңырау_Марат.wav"
    _write_pcm16_wav(call_kk, [left, right], sr=16_000)

    call_ru = src_dir / "Звонок_Айдос.wav"
    _write_pcm16_wav(call_ru, [_silence(1.0)], sr=16_000)

    # Match one call by Unicode stem and one call by full filename!
    references = {
        "Қоңырау_Марат": "Мен Kubernetes-те deploy жасадым.",
        "Звонок_Айдос.wav": "Сәлем әлем",
    }

    b_exact = _FakeCallBackend(
        {
            "Қоңырау_Марат:left_ch0:0000": ("Мен", "kk"),
            "Қоңырау_Марат:right_ch1:0000": ("Kubernetes-те deploy", "en"),
            "Қоңырау_Марат:left_ch0:0001": ("жасадым.", "kk"),
        }
    )
    b_cyr = _FakeCallBackend(
        {
            "Қоңырау_Марат:left_ch0:0000": ("Мен", "kk"),
            "Қоңырау_Марат:right_ch1:0000": ("кубернетисте деплой", "kk"),
            "Қоңырау_Марат:left_ch0:0001": ("жасадым.", "kk"),
        }
    )

    result = compare_models_on_calls(
        [call_kk, call_ru],
        [CallModelSpec("Exact", b_exact), CallModelSpec("CyrillicVariant", b_cyr)],
        out_dir,
        references=references,
        split_stereo=True,
    )

    assert result["has_references"] is True
    assert [c["call_id"] for c in result["calls"]] == ["Қоңырау_Марат", "Звонок_Айдос"]
    m_exact, m_cyr = result["models"]
    assert m_exact["metrics"]["strict"]["wer"] == pytest.approx(2.0 / 6.0, abs=1e-6)
    assert m_exact["metrics"]["script_agnostic"]["wer"] == pytest.approx(2.0 / 6.0, abs=1e-6)
    assert m_cyr["metrics"]["strict"]["wer"] > m_exact["metrics"]["strict"]["wer"]
    assert m_cyr["metrics"]["script_agnostic"]["wer"] == pytest.approx(2.0 / 6.0, abs=1e-6)

    # Validation guards for references.
    with pytest.raises(ValueError, match="must be a string"):
        compare_models_on_calls(
            [call_kk],
            [CallModelSpec("A", b_exact)],
            tmp_path / "r1",
            references={"Қоңырау_Марат": None},  # type: ignore[dict-item]
        )
    with pytest.raises(ValueError, match="Unmatched reference"):
        compare_models_on_calls(
            [call_kk], [CallModelSpec("A", b_exact)], tmp_path / "r2", references={"typo_key": "hi"}
        )
    with pytest.raises(ValueError, match="multiple keys match call"):
        compare_models_on_calls(
            [call_kk],
            [CallModelSpec("A", b_exact)],
            tmp_path / "r3",
            references={"Қоңырау_Марат": "a", "Қоңырау_Марат.wav": "b"},
        )

    dup_a = tmp_path / "da" / "same.wav"
    dup_b = tmp_path / "db" / "same.wav"
    _write_pcm16_wav(dup_a, [_silence(0.5)], sr=16_000)
    _write_pcm16_wav(dup_b, [_silence(0.5)], sr=16_000)
    with pytest.raises(ValueError, match="Ambiguous reference key"):
        compare_models_on_calls(
            [dup_a, dup_b],
            [CallModelSpec("A", b_exact)],
            tmp_path / "r4",
            references={"same": "Алло"},
        )


def test_compare_models_long_call_linear_and_chunked_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # > 6,000-character call (> 36M char DP cells, exceeding DEFAULT_MAX_DP_CELLS=25M)
    # must NOT crash evaluate_samples!
    call_path = tmp_path / "long_call.wav"
    _write_pcm16_wav(call_path, [_tone(0.8, amp=0.3)], sr=16_000)

    # 850 words * 8 chars ≈ 6,800 chars => ~46M char DP cells.
    words = [f"сөз{i:04d}" for i in range(850)]
    ref_text = " ".join(words)
    assert len(ref_text) > 6_000

    hyp_words = list(words)
    hyp_words[400] = "өзгерген"
    hyp_text = " ".join(hyp_words)

    b_exact = _FakeCallBackend({"long_call:mono:0000": (ref_text, "kk")})
    b_edit = _FakeCallBackend({"long_call:mono:0000": (hyp_text, "kk")})

    result = compare_models_on_calls(
        [call_path],
        [CallModelSpec("ExactLong", b_exact), CallModelSpec("EditLong", b_edit)],
        tmp_path / "out_long",
        references={"long_call": ref_text},
    )
    m_exact, m_edit = result["models"]
    assert m_exact["metrics"]["alignment_mode"] == "linear_space"
    assert m_exact["metrics"]["strict"]["wer"] == 0.0
    assert m_exact["metrics"]["strict"]["cer"] == 0.0
    assert m_edit["metrics"]["strict"]["wer"] == pytest.approx(1.0 / 850.0, abs=1e-6)
    assert m_edit["metrics"]["strict"]["cer"] > 0.0

    # Also verify chunked fallback path triggers cleanly without crashing or OOM.
    monkeypatch.setattr(call_eval, "_MAX_EXACT_LINEAR_DP_CELLS", 10)
    res_chunk = compare_models_on_calls(
        [call_path],
        [CallModelSpec("Chunked", b_edit)],
        tmp_path / "out_chunk",
        references={"long_call": ref_text},
    )
    assert res_chunk["models"][0]["metrics"]["alignment_mode"] == "chunked_linear"
    assert res_chunk["models"][0]["metrics"]["strict"]["wer"] > 0.0


def test_compare_models_on_calls_error_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_path = tmp_path / "one.wav"
    _write_pcm16_wav(call_path, [_tone(0.8, amp=0.3)], sr=16_000)
    b_ok = _FakeCallBackend({"one:mono:0000": ("Сәлем", "kk")})
    b_short = _FakeCallBackend({"one:mono:0000": ("Сәлем", "kk")}, drop_last=True)

    with pytest.raises(ValueError, match="call_files must not be empty"):
        compare_models_on_calls([], [CallModelSpec("A", b_ok)], tmp_path / "o1")
    with pytest.raises(ValueError, match="models must not be empty"):
        compare_models_on_calls([call_path], [], tmp_path / "o2")
    with pytest.raises(ValueError, match="Duplicate model name"):
        compare_models_on_calls(
            [call_path],
            [CallModelSpec("A", b_ok), CallModelSpec("  A  ", b_ok)],
            tmp_path / "o3",
        )
    with pytest.raises(RuntimeError, match="returned 0 predictions"):
        compare_models_on_calls(
            [call_path],
            [CallModelSpec("Short", b_short)],
            tmp_path / "o4",
            split_stereo=False,
        )

    monkeypatch.setattr(
        call_eval,
        "_is_symlink_or_junction",
        lambda p: p.name == "call_comparison.json",
    )
    with pytest.raises(ValueError, match="symlink/junction"):
        compare_models_on_calls(
            [call_path],
            [CallModelSpec("A", b_ok)],
            tmp_path / "o5",
            split_stereo=False,
        )

    with pytest.raises(ValueError, match="transcribe_batch"):
        CallModelSpec("Bad", object())


def test_compare_models_all_silent_with_references(tmp_path: Path) -> None:
    call_path = tmp_path / "silent.wav"
    _write_pcm16_wav(call_path, [_silence(1.0)], sr=16_000)
    backend: Any = _FakeCallBackend({})
    result = compare_models_on_calls(
        [call_path],
        [CallModelSpec("M1", backend)],
        tmp_path / "out_sil",
        references={"silent": "Алло"},
    )
    assert result["num_segments"] == 0
    assert backend.received == []
    assert result["models"][0]["metrics"]["strict"]["wer"] == pytest.approx(1.0)


def test_compare_models_preloads_before_rtfx_timer_and_unloads_in_finally(
    tmp_path: Path,
) -> None:
    call_path = tmp_path / "call_lifecycle.wav"
    _write_pcm16_wav(call_path, [_tone(1.0, amp=0.3)], sr=16_000)

    events: list[str] = []

    class _LifecycleBackend:
        def __init__(self, name: str, *, fail_infer: bool = False) -> None:
            self._name = name
            self._fail_infer = fail_infer

        def load(self) -> None:
            events.append(f"{self._name}:load")
            # Artificial cold-load delay must NOT be billed into RTFx wall_time_s!
            time.sleep(0.18)

        def unload(self) -> None:
            events.append(f"{self._name}:unload")

        def transcribe_batch(self, segments: Sequence[AudioSegmentSpec]) -> list[tuple[str, str]]:
            events.append(f"{self._name}:transcribe")
            if self._fail_infer:
                raise RuntimeError("simulated OOM")
            return [("Алло", "kk") for _ in segments]

    m1 = _LifecycleBackend("M1")
    m2 = _LifecycleBackend("M2")
    result = compare_models_on_calls(
        [call_path],
        [CallModelSpec("M1", m1), CallModelSpec("M2", m2)],
        tmp_path / "out_lifecycle",
        split_stereo=False,
    )

    # Exact lifecycle ordering: load -> transcribe -> unload before next model loads.
    assert events == [
        "M1:load",
        "M1:transcribe",
        "M1:unload",
        "M2:load",
        "M2:transcribe",
        "M2:unload",
    ]
    # Cold 0.18s load() delay must not pollute wall_time_s (inference itself is <0.05s).
    for summary in result["models"]:
        assert summary["wall_time_s"] < 0.12

    # Unload MUST still execute in finally when transcribe_batch fails.
    events.clear()
    failing = _LifecycleBackend("FAIL", fail_infer=True)
    with pytest.raises(RuntimeError, match="simulated OOM"):
        compare_models_on_calls(
            [call_path],
            [CallModelSpec("FAIL", failing)],
            tmp_path / "out_fail",
            split_stereo=False,
        )
    assert events == ["FAIL:load", "FAIL:transcribe", "FAIL:unload"]


def test_call_eval_resample_1d_prime_ratio_skips_resample_poly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poly_called = False
    fft_called = False

    class _FakeScipy:
        @staticmethod
        def resample_poly(arr: Any, up: int, down: int) -> Any:
            nonlocal poly_called
            del arr, up, down
            poly_called = True
            raise AssertionError("resample_poly must not run when up/down > 512")

        @staticmethod
        def resample(arr: Any, num: int) -> Any:
            nonlocal fft_called
            del arr
            fft_called = True
            return [0.1] * num

    class _FakeNp:
        float32 = "float32"

        class _Arr(list):  # type: ignore[type-arg]
            ndim = 1

            @property
            def size(self) -> int:
                return len(self)

        @classmethod
        def asarray(cls, val: Any, dtype: Any = None) -> Any:
            del dtype
            return cls._Arr(val)

        @staticmethod
        def all(val: Any) -> bool:
            del val
            return True

        @staticmethod
        def isfinite(val: Any) -> Any:
            return val

        @staticmethod
        def clip(val: Any, lo: float, hi: float) -> Any:
            del lo, hi
            return val

        @classmethod
        def ascontiguousarray(cls, val: Any, dtype: Any = None) -> Any:
            del dtype
            return cls._Arr(val)

    monkeypatch.setattr(
        call_eval,
        "_try_import",
        lambda name: _FakeScipy if name == "scipy.signal" else None,
    )
    out = call_eval._resample_1d([0.1] * 441, 44_101, 16_000, np_mod=_FakeNp())
    assert len(out) == round(441 * 16_000 / 44_101)
    assert not poly_called
    assert fft_called
