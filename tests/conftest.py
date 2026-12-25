"""Shared fixtures: replace the Silero VAD model with an energy detector in every test."""

from __future__ import annotations

from typing import Any

import pytest

import quraq.serve_bridge as serve_bridge
import quraq.speech_segmentation as speech_segmentation

FAKE_VAD_AMPLITUDE = 0.02


def energy_probabilities(waveform: Any, sample_rate_hz: int) -> list[float]:
    """One probability per 32 ms frame: 1.0 if any sample reaches ``FAKE_VAD_AMPLITUDE``."""
    import numpy as np

    assert sample_rate_hz == 16_000
    frame = 512
    wave = np.abs(np.asarray(waveform, dtype=np.float32))
    pad = (-len(wave)) % frame
    if pad:
        wave = np.pad(wave, (0, pad))
    peaks = wave.reshape(-1, frame).max(axis=1)
    return [1.0 if peak >= FAKE_VAD_AMPLITUDE else 0.0 for peak in peaks]


class _EnergyDetector:
    def __call__(self, waveform: Any, sample_rate_hz: int) -> list[float]:
        return energy_probabilities(waveform, sample_rate_hz)


@pytest.fixture(autouse=True)
def _fake_speech_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speech_segmentation, "SileroSpeechProbabilities", _EnergyDetector)
    monkeypatch.setattr(serve_bridge, "require_speech_detector", lambda: None)
    monkeypatch.setattr(speech_segmentation, "require_speech_detector", lambda: None)
