"""Zero-GPU unit tests for the Clean-Room CS Splice & Hybrid TTS Engine."""

from __future__ import annotations

import array
import json
import math
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from quraq.data import cs_synth
from quraq.data.cs_synth import (
    DEFAULT_LONG_STITCH_DATASET_ID,
    MAX_HYBRID_CS_UTTERANCES,
    TARGET_SAMPLE_RATE_HZ,
    CleanRoomGateError,
    HybridUtterance,
    LongStitchConfig,
    Qwen3TTSBackend,
    SpliceSynthConfig,
    TTSSynthesizer,
    _atomic_write_manifest,
    _compute_script_agnostic_roundtrip_cer,
    _read_audio_mono_16k,
    generate_hybrid_cs_utterances,
    stitch_long_form_utterances,
    synthesize_clean_room_splices,
    synthesize_tts_hybrid_cs,
    validate_clean_room_entries,
)
from quraq.data.license_gate import PolicyMode
from quraq.data.manifest import (
    AudioManifestEntry,
    WordSpan,
    read_manifest_jsonl,
    write_manifest_jsonl,
)
from quraq.orthography.normalizer import has_valid_kz_suffix_hyphen
from quraq.training.qwen3_asr_trainer import detect_cs_word_flags


def _write_sine_wav(
    path: Path,
    duration_s: float,
    *,
    sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
    freq_hz: float = 440.0,
    amplitude: float = 0.25,
) -> float:
    """Create a pure-stdlib mono PCM16 WAV file on disk and return exact duration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration_s * sample_rate_hz)))
    pcm = array.array("h")
    for idx in range(n_frames):
        sample = amplitude * math.sin(2.0 * math.pi * freq_hz * idx / float(sample_rate_hz))
        pcm.append(int(round(max(-0.99, min(0.99, sample)) * 32767.0)))
    if array.array("h", [1]).tobytes() != b"\x01\x00":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm.tobytes())
    return round(n_frames / float(sample_rate_hz), 6)


def _read_wav_info(path: Path) -> tuple[int, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        return wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()


def _build_clean_source_manifest(
    root: Path,
    *,
    include_mfa_words: bool = True,
) -> Path:
    """Create a Clean-Room KK/RU/EN manifest with pure-stdlib PCM16 WAVs."""
    specs = [
        # KK donors (KSC2 GREEN)
        (
            "kk_01",
            "wavs/kk_01.wav",
            2.4,
            "Бүгін ауа райы жақсы",
            "kk",
            "issai/Kazakh_Speech_Corpus_2",
            "spk_kk_1",
            320.0,
        ),
        (
            "kk_02",
            "wavs/kk_02.wav",
            2.6,
            "Ертең жиналыс басталады",
            "kk",
            "govnejri/kazakh_speech_mfa_punctuation",
            "spk_kk_2",
            360.0,
        ),
        (
            "kk_03",
            "wavs/kk_03.wav",
            2.2,
            "Жаңа жоба сәтті аяқталды",
            "kk",
            "issai/KazakhTTS2",
            "spk_kk_3",
            400.0,
        ),
        # RU donors (ToneBooks / RuLS GREEN)
        (
            "ru_01",
            "wavs/ru_01.wav",
            2.5,
            "Сегодня мы обсудим задачу",
            "ru",
            "Vikhrmodels/ToneBooks",
            "spk_ru_1",
            440.0,
        ),
        (
            "ru_02",
            "wavs/ru_02.wav",
            2.3,
            "Нужно проверить новые данные",
            "ru",
            "SLR96/RuLS",
            "spk_ru_2",
            480.0,
        ),
        (
            "ru_03",
            "wavs/ru_03.wav",
            2.7,
            "Команда готова к запуску",
            "ru",
            "Vikhrmodels/ToneBooks",
            "spk_ru_3",
            520.0,
        ),
        # EN donors (LibriSpeech / AMI GREEN)
        (
            "en_01",
            "wavs/en_01.wav",
            2.4,
            "We deployed the service today",
            "en",
            "openslr/librispeech_asr",
            "spk_en_1",
            560.0,
        ),
        (
            "en_02",
            "wavs/en_02.wav",
            2.6,
            "Please check the latest logs",
            "en",
            "edinburghcstr/ami",
            "spk_en_2",
            600.0,
        ),
        (
            "en_03",
            "wavs/en_03.wav",
            2.2,
            "The cluster looks healthy now",
            "en",
            "openslr/libritts_r",
            "spk_en_3",
            640.0,
        ),
    ]
    entries: list[AudioManifestEntry] = []
    for clip_id, rel_wav, dur_s, text, lang, dataset, speaker, freq in specs:
        actual_dur = _write_sine_wav(root / rel_wav, dur_s, freq_hz=freq)
        words: tuple[WordSpan, ...] = ()
        if include_mfa_words and clip_id.endswith("_01"):
            toks = text.split()
            step = actual_dur / float(len(toks))
            words = tuple(
                WordSpan(
                    text=tok,
                    start=round(i * step, 4),
                    end=round(min(actual_dur, (i + 1) * step), 4),
                    lang=lang,
                    cs_active=True,
                    morph_type=f"{lang}_pure",
                    speaker=speaker,
                )
                for i, tok in enumerate(toks)
            )
        entries.append(
            AudioManifestEntry(
                id=clip_id,
                audio_path=rel_wav,
                duration_s=actual_dur,
                text=text,
                sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
                split="train",
                dataset=dataset,
                language=lang,
                speakers=(speaker,),
                words=words,
            )
        )

    manifest_path = root / "clean_source.jsonl"
    write_manifest_jsonl(entries, manifest_path, allowed_root=root)
    return manifest_path


# ---------------------------------------------------------------------------
# 1. SpliceSynthConfig Validation Tests
# ---------------------------------------------------------------------------


def test_splice_synth_config_defaults_and_validation() -> None:
    cfg = SpliceSynthConfig()
    assert cfg.monolingual_control_ratio == 1.0
    assert cfg.target_cs_hours == 25.0
    assert len(cfg.pair_weights) == 6
    assert math.isclose(sum(w for _, _, w in cfg.pair_weights), 1.0, abs_tol=1e-6)

    # Anti-shortcut invariant: monolingual_control_ratio MUST be >= 1.0
    for bad_ratio in (0.99, 0.5, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="monolingual_control_ratio"):
            SpliceSynthConfig(monolingual_control_ratio=bad_ratio)

    with pytest.raises(ValueError, match="monolingual_control_ratio"):
        SpliceSynthConfig(monolingual_control_ratio=True)

    # Invalid durations & NaN/inf
    with pytest.raises(ValueError, match="target_cs_hours"):
        SpliceSynthConfig(target_cs_hours=0.0)
    with pytest.raises(ValueError, match="target_cs_hours"):
        SpliceSynthConfig(target_cs_hours=float("nan"))
    with pytest.raises(ValueError, match="min_donor_duration_s"):
        SpliceSynthConfig(min_donor_duration_s=-0.5)
    with pytest.raises(ValueError, match="max_donor_duration_s"):
        SpliceSynthConfig(min_donor_duration_s=5.0, max_donor_duration_s=4.0)
    with pytest.raises(ValueError, match="max_combined_duration_s"):
        SpliceSynthConfig(min_donor_duration_s=3.0, max_combined_duration_s=5.0)
    with pytest.raises(ValueError, match="fade_ms"):
        SpliceSynthConfig(min_donor_duration_s=1.0, fade_ms=600.0)
    with pytest.raises(ValueError, match="pause_range_s"):
        SpliceSynthConfig(pause_range_s=(0.3, 0.1))
    with pytest.raises(ValueError, match="noise_std_range"):
        SpliceSynthConfig(noise_std_range=(0.01, 1.5))
    with pytest.raises(ValueError, match="target_rms"):
        SpliceSynthConfig(target_rms=0.0)

    # Invalid pair_weights
    with pytest.raises(ValueError, match="pair_weights"):
        SpliceSynthConfig(pair_weights=())
    with pytest.raises(ValueError, match="distinct languages"):
        SpliceSynthConfig(pair_weights=(("kk", "kk", 1.0),))
    with pytest.raises(ValueError, match="Duplicate pair"):
        SpliceSynthConfig(pair_weights=(("kk", "ru", 0.5), ("kk", "ru", 0.5)))
    with pytest.raises(ValueError, match="sum to 1.0"):
        SpliceSynthConfig(pair_weights=(("kk", "ru", 0.4), ("ru", "kk", 0.4)))
    with pytest.raises(ValueError, match="finite number"):
        SpliceSynthConfig(pair_weights=(("kk", "ru", float("nan")),))
    with pytest.raises(ValueError, match="must be in"):
        SpliceSynthConfig(pair_weights=(("kk", "de", 1.0),))


# ---------------------------------------------------------------------------
# 2. Clean-Room License Gate & Splice Synthesis Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "blocked_dataset",
    [
        "InflexionLab/Aralas",
        "Aralas",
        "https://huggingface.co/datasets/InflexionLab/Aralas",
        "fakeorg/aralas",
        "OpenSTT",
        "snakers4/open_stt",
        "baisalovar/Tynda-Synth-kk-ru",
        "openslr/SLR140",
        "FLEURS",
        "unknown_org/mystery_corpus",
        None,
    ],
)
def test_splice_clean_room_gate_rejects_before_touching_audio(
    tmp_path: Path,
    blocked_dataset: str | None,
) -> None:
    # Audio file intentionally does NOT exist on disk to prove gate runs BEFORE audio I/O.
    bad_entry = AudioManifestEntry(
        id="bad_01",
        audio_path="wavs/does_not_exist.wav",
        duration_s=3.0,
        text="Бұл тест сөйлем",
        language="kk",
        dataset=blocked_dataset,
    )
    manifest_path = tmp_path / "blocked.jsonl"
    write_manifest_jsonl([bad_entry], manifest_path, allowed_root=tmp_path)

    with pytest.raises(CleanRoomGateError):
        synthesize_clean_room_splices(
            manifest_path,
            tmp_path / "out",
            audio_root=tmp_path,
            config=SpliceSynthConfig(target_cs_hours=0.005),
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )

    # Also verify direct entry validation rejects Aralas even in RD_ONLY mode.
    if blocked_dataset in ("InflexionLab/Aralas", "Aralas"):
        with pytest.raises(CleanRoomGateError, match="ARALAS_BLOCKED"):
            validate_clean_room_entries([bad_entry], policy_mode=PolicyMode.RD_ONLY)


def test_synthesize_clean_room_splices_end_to_end_and_anti_shortcut(tmp_path: Path) -> None:
    src_dir = tmp_path / "source"
    out_dir = tmp_path / "spliced_out"
    manifest_path = _build_clean_source_manifest(src_dir, include_mfa_words=True)

    cfg = SpliceSynthConfig(
        target_cs_hours=0.015,  # ~54 seconds of CS splices -> fast unit test
        monolingual_control_ratio=1.25,
        min_donor_duration_s=2.0,
        max_donor_duration_s=11.0,
        max_combined_duration_s=26.0,
        seed=123,
    )
    summary = synthesize_clean_room_splices(
        manifest_path,
        out_dir,
        audio_root=src_dir,
        config=cfg,
        policy_mode=PolicyMode.COMMERCIAL_CLEAN,
    )

    # Anti-shortcut >= 1.25:1 guarantee on BOTH clip count and duration
    assert summary.cs_clips >= 6
    assert summary.mono_control_clips >= math.ceil(summary.cs_clips * 1.25)
    assert summary.mono_to_cs_clip_ratio >= 1.25
    assert summary.mono_to_cs_duration_ratio >= 1.25
    assert summary.total_clips == summary.cs_clips + summary.mono_control_clips

    # All 6 bidirectional CS pairs + all 3 monolingual control pairs represented
    for pair in ("kk+ru", "ru+kk", "kk+en", "en+kk", "ru+en", "en+ru", "kk+kk", "ru+ru", "en+en"):
        assert summary.pair_clip_counts.get(pair, 0) >= 1, f"Missing pair {pair}"

    # Verify strict RFC 8259 summary JSON
    summary_json = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))
    assert summary_json["cs_clips"] == summary.cs_clips
    assert summary_json["mono_control_clips"] == summary.mono_control_clips

    # Round-trip manifest via read_manifest_jsonl(..., allowed_root=out_dir)
    loaded = list(read_manifest_jsonl(summary.manifest_path, allowed_root=out_dir))
    assert len(loaded) == summary.total_clips

    cs_loaded = [e for e in loaded if e.metadata.get("splice_kind") == "cs_splice"]
    mono_loaded = [e for e in loaded if e.metadata.get("splice_kind") == "mono_control"]
    assert len(cs_loaded) == summary.cs_clips
    assert len(mono_loaded) == summary.mono_control_clips

    for entry in loaded:
        wav_path = out_dir / entry.audio_path
        assert wav_path.is_file()
        channels, sampwidth, framerate, n_frames = _read_wav_info(wav_path)
        assert channels == 1
        assert sampwidth == 2
        assert framerate == TARGET_SAMPLE_RATE_HZ
        assert math.isclose(n_frames / float(framerate), entry.duration_s, abs_tol=1e-4)
        assert entry.duration_s <= cfg.max_combined_duration_s + 0.05

        # WordSpan monotonicity, exact alignment, and cs_active / morph_type invariants
        tokens = entry.text.split()
        assert len(entry.words) == len(tokens)
        prev_end = 0.0
        for tok, w in zip(tokens, entry.words, strict=True):
            assert w.text == tok
            assert w.cs_active is True
            assert w.lang in ("kk", "ru", "en")
            assert w.morph_type == f"{w.lang}_pure"
            assert 0.0 <= w.start <= w.end <= entry.duration_s + 1e-6
            assert w.start >= prev_end - 1e-6
            prev_end = w.end

        # Verify CS loss boundary activation on CS splices vs zero switches on mono controls
        _, is_switch, _ = detect_cs_word_flags(entry.text, words=entry.words)
        if entry.metadata["splice_kind"] == "cs_splice":
            assert entry.language == "cs"
            assert sum(is_switch) == 1, f"Expected exactly 1 CS boundary in {entry.id}"
            lang_a = entry.metadata["lang_a"]
            lang_b = entry.metadata["lang_b"]
            assert entry.words[0].lang == lang_a
            assert entry.words[-1].lang == lang_b
        else:
            assert entry.language == entry.metadata["lang_a"]
            assert sum(is_switch) == 0


def test_synthesize_clean_room_splices_pure_stdlib_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pure-stdlib PCM16 WAV fallback works with numpy and soundfile unavailable."""
    monkeypatch.setattr(cs_synth, "_try_import_numpy", lambda: None)
    monkeypatch.setattr(cs_synth, "_try_import_soundfile", lambda: None)

    src_dir = tmp_path / "src_stdlib"
    out_dir = tmp_path / "out_stdlib"
    manifest_path = _build_clean_source_manifest(src_dir, include_mfa_words=False)

    cfg = SpliceSynthConfig(target_cs_hours=0.008, monolingual_control_ratio=1.0, seed=7)
    summary = synthesize_clean_room_splices(manifest_path, out_dir, audio_root=src_dir, config=cfg)

    assert summary.cs_clips >= 6
    assert summary.mono_control_clips >= summary.cs_clips
    loaded = list(read_manifest_jsonl(summary.manifest_path, allowed_root=out_dir))
    assert len(loaded) == summary.total_clips
    for entry in loaded:
        ch, sw, sr, frames = _read_wav_info(out_dir / entry.audio_path)
        assert (ch, sw, sr) == (1, 2, TARGET_SAMPLE_RATE_HZ)
        assert frames > 0


# ---------------------------------------------------------------------------
# 3. Dual-Text Intra-Word Hybrid CS Utterance Generator Tests
# ---------------------------------------------------------------------------


def test_generate_hybrid_cs_utterances_canon_b_uniqueness_and_determinism() -> None:
    batch_a = generate_hybrid_cs_utterances(250, seed=42)
    batch_b = generate_hybrid_cs_utterances(250, seed=42)
    batch_c = generate_hybrid_cs_utterances(250, seed=99)

    assert len(batch_a) == 250
    assert batch_a == batch_b
    assert [u.asr_text for u in batch_a] != [u.asr_text for u in batch_c]

    # Strict uniqueness
    asr_texts = [u.asr_text.lower() for u in batch_a]
    assert len(set(asr_texts)) == 250

    # Canonical Canon B mixed-script terms present in showcase/generated corpus
    all_asr = " ".join(u.asr_text for u in batch_a)
    for expected_term in (
        "Kubernetes-те",
        "TikTok-та",
        "API-дан",
        "Docker-де",
        "Python-да",
        "GitHub-тан",
        "Pull Request",
        "deadline-ға",
        "WhatsApp-қа",
        "YouTube-та",
        "Excel-де",
        "Zoom-да",
        "database-тен",
        "frontend-ті",
        "sprint-те",
        "AI-мен",
        "IT-маман",
    ):
        assert expected_term in all_asr, f"Expected Canon B term {expected_term!r} in corpus"

    seen_morph_types: set[str] = set()
    for utt in batch_a:
        assert utt.language == "cs"
        # tts_text MUST be pure spoken Cyrillic: zero ASCII Latin letters and zero hyphens!
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in utt.tts_text), (
            f"Latin leaked into tts_text: {utt.tts_text!r}"
        )
        assert "-" not in utt.tts_text, f"Hyphen leaked into tts_text: {utt.tts_text!r}"

        # Word spans aligned 1-to-1 with asr_text tokens
        tokens = utt.asr_text.split()
        assert len(utt.words) == len(tokens)
        for tok, w in zip(tokens, utt.words, strict=True):
            assert w.text == tok
            assert w.cs_active is True
            assert w.lang in ("kk", "ru", "en")
            assert w.morph_type is not None
            seen_morph_types.add(w.morph_type)

    assert {"en_root_kk_sfx", "ru_root_kk_sfx", "en_pure", "ru_pure", "kk_pure"} <= seen_morph_types

    # Verify intra-word hybrid flag activates in Quraq trainer loss helper
    k8s_utt = next(u for u in batch_a if "Kubernetes-те" in u.asr_text)
    _, _, is_hybrid = detect_cs_word_flags(k8s_utt.asr_text, words=k8s_utt.words)
    assert any(is_hybrid)

    # Reject invalid count / seed
    with pytest.raises(ValueError, match="count"):
        generate_hybrid_cs_utterances(0)
    with pytest.raises(ValueError, match="count"):
        generate_hybrid_cs_utterances(True)


def test_generate_hybrid_cs_utterances_high_volume_unique() -> None:
    """Verify generator scales cleanly to high volume (5,000 unique utterances, zero dupes)."""
    utterances = generate_hybrid_cs_utterances(5_000, seed=2026)
    assert len(utterances) == 5_000
    assert len({u.asr_text.lower() for u in utterances}) == 5_000
    assert all("-" not in u.tts_text for u in utterances)


# ---------------------------------------------------------------------------
# 4. Pluggable TTS Hybrid CS Synthesis Pipeline & Qwen3TTSBackend Tests
# ---------------------------------------------------------------------------


class _MockTTSSynthesizer:
    """Pure-stdlib mock synthesizer returning 24 kHz sine waveforms and recording calls."""

    def __init__(self, *, sample_rate_hz: int = 24_000, duration_s: float = 1.5) -> None:
        self.sample_rate_hz = sample_rate_hz
        self.duration_s = duration_s
        self.calls: list[tuple[str, Path, str, str]] = []

    def synthesize(
        self,
        tts_text: str,
        ref_audio_path: Path,
        ref_text: str,
        language: str,
    ) -> tuple[list[float], int]:
        self.calls.append((tts_text, ref_audio_path, ref_text, language))
        n = int(round(self.duration_s * self.sample_rate_hz))
        samples = [
            0.2 * math.sin(2.0 * math.pi * 330.0 * idx / float(self.sample_rate_hz))
            for idx in range(n)
        ]
        return samples, self.sample_rate_hz


def test_synthesize_tts_hybrid_cs_dual_text_and_cer_gate(tmp_path: Path) -> None:
    ref_dir = tmp_path / "refs"
    out_dir = tmp_path / "tts_out"
    ref_manifest = _build_clean_source_manifest(ref_dir, include_mfa_words=False)

    utterances = generate_hybrid_cs_utterances(6, seed=42)
    synth = _MockTTSSynthesizer(sample_rate_hz=24_000, duration_s=1.2)
    assert isinstance(synth, TTSSynthesizer)

    # Map generated WAV filename stem -> utterance index via deterministic order:
    # Accept first 4 clips (2 returning spoken Cyrillic, 2 returning Canon B Mixed-Script),
    # reject last 2 clips with high-CER gibberish.
    asr_call_idx = 0

    def _mock_roundtrip_asr(wav_path: Path) -> str:
        nonlocal asr_call_idx
        assert wav_path.is_file()
        idx = asr_call_idx
        asr_call_idx += 1
        if idx in (0, 1):
            return utterances[idx].tts_text
        if idx in (2, 3):
            return utterances[idx].asr_text
        return "мүлде бөлек қате транскрипция"

    summary = synthesize_tts_hybrid_cs(
        utterances,
        ref_manifest,
        out_dir,
        synthesizer=synth,
        audio_root=ref_dir,
        roundtrip_asr_fn=_mock_roundtrip_asr,
        max_roundtrip_cer=0.20,
        seed=42,
    )

    assert summary.total_requested == 6
    assert summary.kept_clips == 4
    assert summary.dropped_cer == 2
    assert summary.dropped_synth_error == 0
    assert summary.mean_roundtrip_cer is not None
    assert summary.mean_roundtrip_cer <= 0.20

    # Verify synthesizer received ONLY spoken Cyrillic tts_text (zero Latin, zero hyphens)
    assert len(synth.calls) == 6
    for utt, (called_tts_text, ref_path, _, lang) in zip(utterances, synth.calls, strict=True):
        assert called_tts_text == utt.tts_text
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in called_tts_text)
        assert "-" not in called_tts_text
        assert ref_path.is_file()
        assert lang == "cs"

    # Verify manifest stores Canon B Mixed-Script asr_text and 16 kHz resampled WAVs
    loaded = list(read_manifest_jsonl(summary.manifest_path, allowed_root=out_dir))
    assert len(loaded) == 4
    kept_wav_paths = {out_dir / e.audio_path for e in loaded}
    all_disk_wavs = set((out_dir / "wavs").rglob("*.wav"))
    # Rejected high-CER WAVs must be deleted from disk
    assert all_disk_wavs == kept_wav_paths

    for entry, expected_utt in zip(loaded, utterances[:4], strict=True):
        assert entry.text == expected_utt.asr_text
        assert entry.metadata["tts_text"] == expected_utt.tts_text
        assert entry.metadata["roundtrip_cer"] <= 0.20
        ch, sw, sr, frames = _read_wav_info(out_dir / entry.audio_path)
        assert (ch, sw, sr) == (1, 2, TARGET_SAMPLE_RATE_HZ)
        assert math.isclose(frames / float(sr), 1.2, abs_tol=1e-3)
        # Word spans projected onto [0.0, actual_duration_s] monotonically
        assert len(entry.words) == len(expected_utt.words)
        prev_end = 0.0
        for w in entry.words:
            assert 0.0 <= w.start <= w.end <= entry.duration_s + 1e-6
            assert w.start >= prev_end - 1e-6
            prev_end = w.end


def test_synthesize_tts_hybrid_cs_rejects_aralas_ref_manifest(tmp_path: Path) -> None:
    bad_ref = AudioManifestEntry(
        id="aralas_ref_01",
        audio_path="wavs/nonexistent.wav",
        duration_s=4.0,
        text="Сәлем",
        language="kk",
        dataset="InflexionLab/Aralas",
    )
    ref_manifest = tmp_path / "aralas_refs.jsonl"
    write_manifest_jsonl([bad_ref], ref_manifest, allowed_root=tmp_path)

    synth = _MockTTSSynthesizer()
    utts = [
        HybridUtterance(
            utterance_id="hybrid_cs_000000",
            asr_text="Kubernetes-те pod құлап қалды",
            tts_text="кубернетисте под құлап қалды",
            words=(),
        )
    ]

    with pytest.raises(CleanRoomGateError, match="ARALAS_BLOCKED"):
        synthesize_tts_hybrid_cs(
            utts,
            ref_manifest,
            tmp_path / "out",
            synthesizer=synth,
            audio_root=tmp_path,
        )
    # Synthesizer MUST NOT have been invoked when ref_manifest fails Clean-Room gate
    assert len(synth.calls) == 0


def test_qwen3_tts_backend_lazy_loading_and_24k_to_16k_resample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Qwen3TTSBackend lazy-imports torch + qwen_tts and resamples 24 kHz -> 16 kHz."""
    loaded_paths: list[str] = []
    clone_calls: list[dict[str, Any]] = []

    class _FakeModel:
        def generate_voice_clone(self, **kwargs: Any) -> tuple[list[list[float]], int]:
            clone_calls.append(kwargs)
            # 0.5 s at 24 kHz = 12,000 samples
            wav = [0.1 * math.sin(2.0 * math.pi * 440.0 * i / 24_000.0) for i in range(12_000)]
            return [wav], 24_000

    class _FakeQwen3TTSModel:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: Any) -> _FakeModel:
            loaded_paths.append(model_path)
            return _FakeModel()

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_qwen_tts: Any = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FakeQwen3TTSModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)

    backend = Qwen3TTSBackend(
        model_path="/path/to/qwen3-tts",
        device="cuda:0",
        dtype="bfloat16",
    )
    # Lazy: model not loaded on __init__
    assert loaded_paths == []

    ref_wav = tmp_path / "ref.wav"
    _write_sine_wav(ref_wav, 1.0)
    samples, sr = backend.synthesize("кубернетисте под құлап қалды", ref_wav, "Сәлем", "cs")

    assert loaded_paths == ["/path/to/qwen3-tts"]
    assert sr == TARGET_SAMPLE_RATE_HZ
    assert abs(len(samples) - 8_000) <= 4
    assert clone_calls[0]["text"] == "кубернетисте под құлап қалды"
    assert clone_calls[0]["language"] == "Auto"


# ---------------------------------------------------------------------------
# 5. Zero Heavy Top-Level Imports Subprocess Verification
# ---------------------------------------------------------------------------


def test_zero_heavy_top_level_imports_in_fresh_subprocess() -> None:
    """Confirm importing ``quraq.data.cs_synth`` loads zero heavy ML/audio libraries."""
    code = (
        "import sys; "
        "import quraq.data.cs_synth; "
        "forbidden = {'numpy', 'soundfile', 'torch', 'qwen_tts', 'scipy', 'librosa'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Heavy top-level imports leaked: {loaded}'; "
        "print('OK')"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}, stdout={proc.stdout!r}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 6. Security and edge-case regression tests
# ---------------------------------------------------------------------------


def _write_stereo_wav(
    path: Path,
    duration_s: float,
    *,
    sample_rate_hz: int = 24_000,
    left_amp: float = 0.4,
    right_amp: float = 0.2,
) -> float:
    """Create a pure-stdlib stereo PCM16 WAV file at arbitrary sample rate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration_s * sample_rate_hz)))
    pcm = array.array("h")
    for idx in range(n_frames):
        phase = 2.0 * math.pi * 440.0 * idx / float(sample_rate_hz)
        pcm.append(int(round(left_amp * math.sin(phase) * 32767.0)))
        pcm.append(int(round(right_amp * math.sin(phase) * 32767.0)))
    if array.array("h", [1]).tobytes() != b"\x01\x00":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm.tobytes())
    return round(n_frames / float(sample_rate_hz), 6)


def test_peoples_speech_shard_filter_enforcement() -> None:
    """MLCommons/peoples_speech must carry cc_by_only shard filter in commercial modes."""
    unfiltered = AudioManifestEntry(
        id="ps_unfiltered",
        audio_path="wavs/ps1.wav",
        duration_s=3.0,
        text="Hello world",
        language="en",
        dataset="MLCommons/peoples_speech",
        metadata={},
    )
    with pytest.raises(CleanRoomGateError, match="REQUIRED_SHARD_FILTER_MISSING"):
        validate_clean_room_entries([unfiltered], policy_mode=PolicyMode.COMMERCIAL_CLEAN)

    for valid_meta in (
        {"shard_filter": "cc_by_only"},
        {"cc_by_only": True},
        {"subset": "clean_cc_by"},
    ):
        filtered = AudioManifestEntry(
            id="ps_filtered",
            audio_path="wavs/ps2.wav",
            duration_s=3.0,
            text="Hello world",
            language="en",
            dataset="MLCommons/peoples_speech",
            metadata=valid_meta,
        )
        validate_clean_room_entries([filtered], policy_mode=PolicyMode.COMMERCIAL_CLEAN)

    # OPEN_SA permits unfiltered ShareAlike shards
    validate_clean_room_entries([unfiltered], policy_mode=PolicyMode.OPEN_SA)


@pytest.mark.parametrize(
    "spoofed_dataset",
    [
        "https://huggingface.co/datasets/mirror-org/Aralas",
        "hf://datasets/org/OpenSTT",
        "InflexionLab/Aralas:ru",
        "Tim2190/kazakh-codeswitch-asr",
    ],
)
def test_clean_room_gate_rejects_url_revision_spoofs_and_eval_sets(
    spoofed_dataset: str,
) -> None:
    """Verify URL/revision spoofs and eval-only CS datasets are rejected fail-closed."""
    entry = AudioManifestEntry(
        id="spoof_01",
        audio_path="wavs/x.wav",
        duration_s=3.0,
        text="Тест сөйлем",
        language="kk",
        dataset=spoofed_dataset,
    )
    with pytest.raises(CleanRoomGateError):
        validate_clean_room_entries([entry], policy_mode=PolicyMode.COMMERCIAL_CLEAN)


def test_splice_single_donor_language_excluded_and_tight_pause_clamped(tmp_path: Path) -> None:
    """Single-donor language is excluded; tight max_combined_duration_s clamps pause."""
    src_dir = tmp_path / "src_tight"
    out_dir = tmp_path / "out_tight"

    entries: list[AudioManifestEntry] = []
    # 2 KK donors (2.5s each), 2 RU donors (2.5s each), and only 1 EN donor (must be excluded!)
    specs = [
        (
            "kk_a",
            "wavs/kk_a.wav",
            2.5,
            "Бірінші қазақша сөйлем",
            "kk",
            "issai/Kazakh_Speech_Corpus_2",
        ),
        (
            "kk_b",
            "wavs/kk_b.wav",
            2.5,
            "Екінші қазақша сөйлем",
            "kk",
            "issai/Kazakh_Speech_Corpus_2",
        ),
        ("ru_a", "wavs/ru_a.wav", 2.5, "Первое русское предложение", "ru", "Vikhrmodels/ToneBooks"),
        ("ru_b", "wavs/ru_b.wav", 2.5, "Второе русское предложение", "ru", "Vikhrmodels/ToneBooks"),
        (
            "en_solo",
            "wavs/en_solo.wav",
            2.5,
            "Only one English donor",
            "en",
            "openslr/librispeech_asr",
        ),
    ]
    for cid, rel, dur, txt, lang, ds in specs:
        actual = _write_sine_wav(src_dir / rel, dur)
        entries.append(
            AudioManifestEntry(
                id=cid,
                audio_path=rel,
                duration_s=actual,
                text=txt,
                language=lang,
                dataset=ds,
            )
        )
    manifest_path = src_dir / "tight.jsonl"
    write_manifest_jsonl(entries, manifest_path, allowed_root=src_dir)

    # Tight max_combined_duration_s = 5.08 sits inside pause_range_s=(0.06, 0.22)!
    cfg = SpliceSynthConfig(
        target_cs_hours=0.005,
        monolingual_control_ratio=1.0,
        min_donor_duration_s=2.0,
        max_donor_duration_s=3.0,
        max_combined_duration_s=5.08,
        pause_range_s=(0.06, 0.22),
        seed=11,
    )
    summary = synthesize_clean_room_splices(manifest_path, out_dir, audio_root=src_dir, config=cfg)

    assert "en+kk" not in summary.pair_clip_counts
    assert "kk+en" not in summary.pair_clip_counts
    assert "en+en" not in summary.pair_clip_counts
    assert summary.pair_clip_counts.get("kk+ru", 0) >= 1
    assert summary.pair_clip_counts.get("ru+kk", 0) >= 1
    assert summary.pair_clip_counts.get("kk+kk", 0) >= 1
    assert summary.pair_clip_counts.get("ru+ru", 0) >= 1
    assert summary.mono_control_clips >= summary.cs_clips

    # Duplicate donor IDs in source manifest must be rejected upfront
    dup_manifest = src_dir / "dup.jsonl"
    write_manifest_jsonl([entries[0], entries[0]], dup_manifest, allowed_root=src_dir)
    with pytest.raises(ValueError, match="Duplicate donor entry id"):
        synthesize_clean_room_splices(
            dup_manifest, tmp_path / "out_dup", audio_root=src_dir, config=cfg
        )


def test_audio_offset_slicing_stereo_downmix_resampling_and_donor_nan_sanitization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct seek/slice on audio_offset_s > 0, stereo->mono, 24k->16k, and NaN/Inf donor."""
    wav_24k_stereo = tmp_path / "stereo_24k.wav"
    _write_stereo_wav(wav_24k_stereo, duration_s=3.0, sample_rate_hz=24_000)

    # Pure-stdlib path: seek offset_s=1.0, duration_s=0.5 -> 0.5s @ 16 kHz = 8000 samples
    monkeypatch.setattr(cs_synth, "_try_import_numpy", lambda: None)
    monkeypatch.setattr(cs_synth, "_try_import_soundfile", lambda: None)
    sliced_stdlib = _read_audio_mono_16k(wav_24k_stereo, offset_s=1.0, duration_s=0.5)
    assert isinstance(sliced_stdlib, list)
    assert abs(len(sliced_stdlib) - 8_000) <= 4
    assert all(math.isfinite(v) for v in sliced_stdlib)

    # SoundFile fast path with direct seek + NaN/Inf in donor samples BEFORE resampling
    seek_calls: list[int] = []
    read_frames_calls: list[int | None] = []

    class _FakeSoundFile:
        samplerate = 24_000

        def __init__(self, _path: str, _mode: str) -> None:
            self._pos = 0
            self._total = 72_000  # 3.0s @ 24 kHz

        def __enter__(self) -> _FakeSoundFile:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def __len__(self) -> int:
            return self._total

        def seek(self, pos: int) -> None:
            seek_calls.append(pos)
            self._pos = pos

        def read(
            self,
            frames: int | None = None,
            *,
            dtype: str = "float32",
            always_2d: bool = True,
        ) -> list[list[float]]:
            _ = (dtype, always_2d)
            read_frames_calls.append(frames)
            count = frames if frames is not None else (self._total - self._pos)
            # Inject NaN, +Inf, -Inf into donor audio to verify sanitization before resampling
            data = [[0.2, 0.2] for _ in range(count)]
            if count >= 3:
                data[0] = [float("nan"), 0.2]
                data[1] = [float("inf"), -0.2]
                data[2] = [float("-inf"), 0.2]
            return data

    fake_sf: Any = types.ModuleType("soundfile")
    fake_sf.SoundFile = _FakeSoundFile
    monkeypatch.setattr(cs_synth, "_try_import_soundfile", lambda: fake_sf)
    sliced_sf = _read_audio_mono_16k(wav_24k_stereo, offset_s=1.0, duration_s=0.5)
    assert seek_calls == [24_000]
    assert read_frames_calls == [12_000]
    assert abs(len(sliced_sf) - 8_000) <= 4
    assert all(math.isfinite(float(v)) for v in sliced_sf)


def test_tts_slices_ref_audio_with_offset_and_cleans_up_temp_wav(tmp_path: Path) -> None:
    """synthesize_tts_hybrid_cs slices offset ref donor into a temp WAV and cleans it up."""
    ref_dir = tmp_path / "refs_offset"
    out_dir = tmp_path / "tts_offset_out"
    full_wav = ref_dir / "wavs" / "long_donor.wav"
    _write_sine_wav(full_wav, duration_s=6.0, sample_rate_hz=TARGET_SAMPLE_RATE_HZ)

    ref_entry = AudioManifestEntry(
        id="ref_sub_01",
        audio_path="wavs/long_donor.wav",
        audio_offset_s=2.0,
        duration_s=2.5,
        text="Сәлем әлем",
        language="kk",
        dataset="issai/KazakhTTS2",
        speakers=("spk_1",),
    )
    ref_manifest = ref_dir / "refs.jsonl"
    write_manifest_jsonl([ref_entry], ref_manifest, allowed_root=ref_dir)

    seen_ref_paths: list[Path] = []
    seen_ref_durations: list[float] = []

    class _InspectingSynth:
        def synthesize(
            self,
            tts_text: str,
            ref_audio_path: Path,
            ref_text: str,
            language: str,
        ) -> tuple[list[float], int]:
            _ = (tts_text, ref_text, language)
            seen_ref_paths.append(ref_audio_path)
            _, _, sr, frames = _read_wav_info(ref_audio_path)
            seen_ref_durations.append(frames / float(sr))
            return [0.1] * 8_000, TARGET_SAMPLE_RATE_HZ

    utts = generate_hybrid_cs_utterances(2, seed=42)
    summary = synthesize_tts_hybrid_cs(
        utts, ref_manifest, out_dir, synthesizer=_InspectingSynth(), audio_root=ref_dir
    )
    assert summary.kept_clips == 2
    assert len(seen_ref_paths) == 2
    for ref_p, ref_dur in zip(seen_ref_paths, seen_ref_durations, strict=True):
        assert ref_p != full_wav
        assert math.isclose(ref_dur, 2.5, abs_tol=0.05)
        # Temp reference slice MUST be cleaned up after synthesis!
        assert not ref_p.exists()


def test_qwen3_tts_backend_dtype_allowlist_fallback_and_corrupt_output_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dtype allowlist, torch_dtype fallback, and NaN/Inf/None/0D/bool-SR guards."""
    with pytest.raises(ValueError, match="Unsupported dtype"):
        Qwen3TTSBackend(dtype="int8")

    from_pretrained_calls: list[dict[str, Any]] = []
    next_output: list[tuple[Any, Any]] = []

    class _FallbackModel:
        def generate_voice_clone(self, **_kwargs: Any) -> tuple[Any, Any]:
            return next_output.pop(0)

    class _FallbackLoader:
        @staticmethod
        def from_pretrained(_path: str, **kwargs: Any) -> _FallbackModel:
            from_pretrained_calls.append(dict(kwargs))
            if "dtype" in kwargs:
                raise TypeError("unexpected keyword argument 'dtype'")
            return _FallbackModel()

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_qwen_tts: Any = types.ModuleType("qwen_tts")
    fake_qwen_tts.Qwen3TTSModel = _FallbackLoader
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_qwen_tts)

    backend = Qwen3TTSBackend(dtype="bfloat16")
    ref_wav = tmp_path / "ref.wav"
    _write_sine_wav(ref_wav, 0.5)

    # First call verifies dtype -> torch_dtype fallback succeeds
    next_output.append(([[0.1] * 1_600], 16_000))
    wav_ok, sr_ok = backend.synthesize("сәлем", ref_wav, "сәлем", "kk")
    assert sr_ok == 16_000
    assert len(wav_ok) == 1_600
    assert len(from_pretrained_calls) == 2
    assert "dtype" in from_pretrained_calls[0]
    assert "torch_dtype" in from_pretrained_calls[1]

    # Corrupt outputs MUST raise ValueError (never silently replaced with zeros)
    corrupt_cases: list[tuple[Any, Any]] = [
        ([[]], 16_000),  # empty
        (None, 16_000),  # None
        (0.5, 16_000),  # 0-D scalar
        ([[0.1, float("nan"), 0.2]], 16_000),  # NaN
        ([[0.1, float("inf"), 0.2]], 16_000),  # +Inf
        ([[0.1] * 100], True),  # bool sample rate (int(True)==1 bypass blocked!)
        ([[0.1] * 100], 16000.5),  # non-integral float sample rate
    ]
    for bad_wavs, bad_sr in corrupt_cases:
        next_output.append((bad_wavs, bad_sr))
        with pytest.raises(ValueError):
            backend.synthesize("сәлем", ref_wav, "сәлем", "kk")


def test_tts_pipeline_corrupt_synth_cer_exceptions_empty_ref_and_duplicate_ids(
    tmp_path: Path,
) -> None:
    """Corrupt synth outputs, roundtrip exceptions, empty ref_cyr, duplicate IDs."""
    ref_dir = tmp_path / "refs"
    ref_manifest = _build_clean_source_manifest(ref_dir, include_mfa_words=False)

    # Empty normalized Cyrillic reference fails closed to CER = 1.0
    assert _compute_script_agnostic_roundtrip_cer("empty_ref", "!!!", "") == 1.0

    # Duplicate utterance_ids rejected upfront before invoking synthesizer
    dup_utt = generate_hybrid_cs_utterances(1, seed=42)[0]
    synth_never = _MockTTSSynthesizer()
    with pytest.raises(ValueError, match="Duplicate utterance_id"):
        synthesize_tts_hybrid_cs(
            [dup_utt, dup_utt],
            ref_manifest,
            tmp_path / "out_dup_utt",
            synthesizer=synth_never,
            audio_root=ref_dir,
        )
    assert len(synth_never.calls) == 0

    # Mix of corrupt TTS outputs, ASR exception, NaN CER, and empty ref_cyr
    utts = [
        *generate_hybrid_cs_utterances(5, seed=42),
        HybridUtterance(
            utterance_id="hybrid_cs_punct_only",
            asr_text="!!!",
            tts_text="леп",
            words=(),
        ),
    ]
    call_num = 0

    class _FlakySynth:
        def synthesize(
            self,
            tts_text: str,
            ref_audio_path: Path,
            ref_text: str,
            language: str,
        ) -> tuple[Any, Any]:
            nonlocal call_num
            _ = (tts_text, ref_audio_path, ref_text, language)
            i = call_num
            call_num += 1
            if i == 0:
                return None, 16_000  # None -> dropped_synth_error
            if i == 1:
                return [0.1, float("nan")], 16_000  # NaN -> dropped_synth_error
            if i == 2:
                return [0.1] * 800, True  # bool SR -> dropped_synth_error
            return [0.1] * 1_600, 16_000  # valid audio for i=3, 4, 5

    asr_idx = 0

    def _flaky_asr(_wav: Path) -> str:
        nonlocal asr_idx
        i = asr_idx
        asr_idx += 1
        if i == 0:
            raise RuntimeError("ASR timeout")  # exception -> dropped_cer + unlink WAV
        if i == 1:
            return utts[4].tts_text  # valid -> kept!
        return ""  # empty ref_cyr on utts[5] -> CER=1.0 -> dropped_cer + unlink WAV

    out_dir = tmp_path / "out_flaky"
    summary = synthesize_tts_hybrid_cs(
        utts,
        ref_manifest,
        out_dir,
        synthesizer=_FlakySynth(),
        audio_root=ref_dir,
        roundtrip_asr_fn=_flaky_asr,
        max_roundtrip_cer=0.20,
    )
    assert summary.dropped_synth_error == 3
    assert summary.dropped_cer == 2
    assert summary.kept_clips == 1
    disk_wavs = list((out_dir / "wavs").rglob("*.wav"))
    assert len(disk_wavs) == 1


def test_symlink_rejection_and_strict_manifest_rfc8259_nan_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject symlinked output_dir / target files and NaN in manifest metadata."""
    src_dir = tmp_path / "src_sym"
    manifest_path = _build_clean_source_manifest(src_dir, include_mfa_words=False)

    # _atomic_write_manifest rejects NaN in entry.metadata (RFC 8259 allow_nan=False)
    nan_entry = AudioManifestEntry(
        id="nan_meta_01",
        audio_path="wavs/kk_01.wav",
        duration_s=2.0,
        text="Сәлем",
        language="kk",
        dataset="issai/Kazakh_Speech_Corpus_2",
        metadata={"score": float("nan")},
    )
    with pytest.raises(ValueError, match="NaN/Infinity"):
        _atomic_write_manifest([nan_entry], tmp_path / "bad_meta.jsonl", allowed_root=src_dir)

    # Reject symlinked output_dir (works cross-platform even without Windows symlink privilege)
    sym_out = tmp_path / "sym_out"
    orig_is_symlink = Path.is_symlink

    def _fake_is_symlink(self: Path) -> bool:
        if self == sym_out:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    with pytest.raises(ValueError, match="symlink"):
        synthesize_clean_room_splices(
            manifest_path,
            sym_out,
            audio_root=src_dir,
            config=SpliceSynthConfig(target_cs_hours=0.005),
        )
    with pytest.raises(ValueError, match="symlink"):
        synthesize_tts_hybrid_cs(
            generate_hybrid_cs_utterances(1, seed=42),
            manifest_path,
            sym_out,
            synthesizer=_MockTTSSynthesizer(),
            audio_root=src_dir,
        )


def test_hybrid_generator_o1_upper_bound_vowel_harmony_and_distinct_connectors() -> None:
    """O(1) upper-bound ValueError, Kazakh vowel harmony, and no repeated connectors."""
    assert MAX_HYBRID_CS_UTTERANCES > 50_000
    with pytest.raises(ValueError, match="MAX_HYBRID_CS_UTTERANCES"):
        generate_hybrid_cs_utterances(MAX_HYBRID_CS_UTTERANCES + 1)

    for token in ("Docker-де", "frontend-ті", "Facebook-та", "GPU-де"):
        assert has_valid_kz_suffix_hyphen(token, check_harmony=True), (
            f"Harmony mismatch on {token!r}"
        )

    # Verify family-4 / family-2 utterances never repeat the same connector twice
    batch = generate_hybrid_cs_utterances(500, seed=1234)
    single_word_connectors = {"және", "сосын", "бірақ", "себебі", "сондықтан", "енді"}
    for utt in batch:
        lower_toks = utt.asr_text.lower().split()
        for conn in single_word_connectors:
            assert lower_toks.count(conn) <= 1, (
                f"Duplicate connector {conn!r} in utterance: {utt.asr_text!r}"
            )


# ---------------------------------------------------------------------------
# 7. KZ Banking/E-Gov/Call-Center Hybrids & Long-Form Stitcher Tests
# ---------------------------------------------------------------------------


def test_banking_egov_call_center_hybrids_and_tts_pronunciations() -> None:
    batch = generate_hybrid_cs_utterances(350, seed=42)
    all_asr = " ".join(u.asr_text for u in batch)
    all_tts = " ".join(u.tts_text for u in batch)

    # All new Banking & Fintech + E-Gov & Legal / Call-Center terms present.
    for expected_asr in (
        "Kaspi-ден",
        "Kaspi-ге",
        "картаны",
        "картадан",
        "счёттан",
        "счётқа",
        "балансты",
        "переводты",
        "переводтар",
        "кредитті",
        "кредитке",
        "депозитті",
        "терминалда",
        "чекті",
        "тарифті",
        "лимитті",
        "cashback-ті",
        "QR-мен",
        "IBAN-ды",
        "ИИН-ді",
        "ЭЦП-мен",
        "eGov-та",
        "ЦОН-да",
        "договорды",
        "заявканы",
        "справканы",
        "номерді",
        "операторға",
        "поддержкаға",
        "логинді",
        "парольді",
        "SMS-пен",
        "кодты",
        "подписканы",
    ):
        assert expected_asr in all_asr, f"Missing banking/e-gov hybrid {expected_asr!r}"

    # Verify exact spoken Cyrillic TTS forms for acronyms & brands.
    for expected_tts in (
        "каспиден",
        "каспиге",
        "кюармен",
        "айбанды",
        "кэшбэкті",
        "иинді",
        "эцэпэмен",
        "егофта",
        "цонда",
        "эсэмэспен",
    ):
        assert expected_tts in all_tts, f"Missing TTS pronunciation {expected_tts!r}"

    # Strict Kazakh vowel harmony check on Latin banking/e-gov hybrids.
    for token in ("Kaspi-ден", "Kaspi-ге", "IBAN-ды", "eGov-та", "SMS-пен", "cashback-ті"):
        assert has_valid_kz_suffix_hyphen(token, check_harmony=True), (
            f"Vowel harmony mismatch on {token!r}"
        )
    assert has_valid_kz_suffix_hyphen("QR-мен", check_harmony=False)

    # Zero ASCII Latin letters and zero hyphens in TTS texts.
    for utt in batch:
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in utt.tts_text)
        assert "-" not in utt.tts_text


def test_long_stitch_config_validation() -> None:
    cfg = LongStitchConfig()
    assert cfg.target_hours == 40.0
    assert cfg.min_target_s == 12.0
    assert cfg.max_target_s == 26.0
    assert cfg.pause_ms_min == 250
    assert cfg.pause_ms_max == 750
    assert cfg.same_speaker_only is True
    assert cfg.allow_unknown_speaker_fallback is False
    assert cfg.policy_mode is PolicyMode.COMMERCIAL_CLEAN
    assert cfg.dataset_id == DEFAULT_LONG_STITCH_DATASET_ID

    with pytest.raises(ValueError, match="target_hours"):
        LongStitchConfig(target_hours=0.0)
    with pytest.raises(ValueError, match="max_target_s"):
        LongStitchConfig(min_target_s=20.0, max_target_s=15.0)
    with pytest.raises(ValueError, match="pause_ms_max"):
        LongStitchConfig(pause_ms_min=500, pause_ms_max=300)
    with pytest.raises(ValueError, match="pause_ms_min"):
        LongStitchConfig(pause_ms_min=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="same_speaker_only"):
        LongStitchConfig(same_speaker_only="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allow_unknown_speaker_fallback"):
        LongStitchConfig(allow_unknown_speaker_fallback="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported policy_mode"):
        LongStitchConfig(policy_mode="invalid_mode")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "blocked_ds",
    [
        "InflexionLab/Aralas",
        "Joarnixon/open-stt-calls",
        "openslr/SLR140",
        "FLEURS",
    ],
)
def test_stitch_long_form_rejects_blocked_datasets_before_audio_io(
    tmp_path: Path,
    blocked_ds: str,
) -> None:
    bad_entries = [
        AudioManifestEntry(
            id=f"bad_{i}",
            audio_path="wavs/missing.wav",
            duration_s=5.0,
            text="Бұл тест сөйлем.",
            language="kk",
            dataset=blocked_ds,
            speakers=("spk_1",),
        )
        for i in range(3)
    ]
    manifest_path = tmp_path / "blocked.jsonl"
    write_manifest_jsonl(bad_entries, manifest_path, allowed_root=tmp_path)

    with pytest.raises(CleanRoomGateError):
        stitch_long_form_utterances(
            manifest_path,
            tmp_path / "out",
            audio_root=tmp_path,
            config=LongStitchConfig(target_hours=0.01),
        )


def test_stitch_long_form_speaker_grouping_duration_bounds_and_word_spans(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "stitch_src"
    out_dir = tmp_path / "stitch_out"

    # Two speakers (spk_A, spk_B) each with 3 clean 5.0 s punctuated clips -> 15-16.5 s stitches
    # plus 2 clips missing speaker_id (6.5 s each) -> fallback bucket yields ~13.5 s stitch.
    specs = [
        ("a_1", "spk_A", 5.0, "Бүгін біз жаңа жобаны бастаймыз.", 320.0),
        ("a_2", "spk_A", 5.0, "Барлық құжаттар дайын тұр!", 330.0),
        ("a_3", "spk_A", 5.0, "Ертең таңертең жиналыс өткіземіз?", 340.0),
        ("b_1", "spk_B", 5.0, "Саламатсыз ба, оператормен қосылыңыз.", 440.0),
        ("b_2", "spk_B", 5.0, "Тарифті тексеріп беріңізші.", 450.0),
        ("b_3", "spk_B", 5.0, "Рақмет, хабарлама келді!", 460.0),
        ("u_1", None, 6.5, "Бірінші аноним сөйлем.", 520.0),
        ("u_2", None, 6.5, "Екінші аноним сөйлем!", 530.0),
    ]
    entries: list[AudioManifestEntry] = []
    for cid, spk, dur, text, freq in specs:
        rel = f"wavs/{cid}.wav"
        actual_dur = _write_sine_wav(src_dir / rel, dur, freq_hz=freq)
        toks = text.split()
        step = actual_dur / float(len(toks))
        words = tuple(
            WordSpan(
                text=tok,
                start=round(i * step, 4),
                end=round(min(actual_dur, (i + 1) * step), 4),
                lang="kk",
                cs_active=False,
                speaker=spk,
            )
            for i, tok in enumerate(toks)
        )
        entries.append(
            AudioManifestEntry(
                id=cid,
                audio_path=rel,
                duration_s=actual_dur,
                text=text,
                language="kk",
                dataset="issai/Kazakh_Speech_Corpus_2",
                speakers=(spk,) if spk is not None else (),
                words=words,
            )
        )

    src_manifest = src_dir / "source.jsonl"
    write_manifest_jsonl(entries, src_manifest, allowed_root=src_dir)

    cfg = LongStitchConfig(
        target_hours=0.025,  # ~90 s total -> ~6 stitched utterances across all 3 groups
        min_target_s=12.0,
        max_target_s=26.0,
        pause_ms_min=250,
        pause_ms_max=750,
        same_speaker_only=True,
        allow_unknown_speaker_fallback=True,
        seed=42,
    )
    summary = stitch_long_form_utterances(src_manifest, out_dir, audio_root=src_dir, config=cfg)

    assert summary.stitched_clips >= 3
    assert summary.groups_available == 3
    assert 12.0 <= summary.mean_duration_s <= 26.0
    assert 2.0 <= summary.mean_utterances_per_stitch <= 5.0

    loaded = list(read_manifest_jsonl(summary.manifest_path, allowed_root=out_dir))
    assert len(loaded) == summary.stitched_clips
    seen_group_speakers: set[str] = set()
    for clip in loaded:
        assert 12.0 <= clip.duration_s <= 26.0
        assert 2 <= clip.metadata["num_utterances"] <= 5
        # Same-speaker invariant: never mix spk_A and spk_B inside one stitch!
        assert len(clip.speakers) <= 1
        grp_spk = clip.metadata["group_speaker"]
        seen_group_speakers.add(grp_spk)
        assert clip.metadata["same_speaker_verified"] is (grp_spk != "__unknown_speaker__")
        assert "  " not in clip.text
        assert clip.text.endswith((".", "!", "?"))
        # WordSpans exact count and monotonic ordering
        tokens = clip.text.split()
        assert len(clip.words) == len(tokens)
        prev_end = 0.0
        for tok, w in zip(tokens, clip.words, strict=True):
            assert w.text == tok
            assert 0.0 <= w.start <= w.end <= clip.duration_s + 1e-6
            assert w.start >= prev_end - 1e-6
            prev_end = w.end
        ch, sw, sr, frames = _read_wav_info(out_dir / clip.audio_path)
        assert (ch, sw, sr) == (1, 2, TARGET_SAMPLE_RATE_HZ)
        assert math.isclose(frames / float(sr), clip.duration_s, abs_tol=1e-4)

    assert seen_group_speakers == {"spk_A", "spk_B", "__unknown_speaker__"}


def test_stitch_long_form_strict_speaker_filter_dedup_guard_and_src_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_dir = tmp_path / "strict_spk_src"
    specs = [
        ("s1", ("spk_A",), 6.5, "Бірінші сөйлем."),
        ("s2", ("spk_A",), 6.5, "Екінші сөйлем."),
        # Unknown speaker MUST be skipped when allow_unknown_speaker_fallback=False (default).
        ("u1", (), 6.5, "Белгісіз бірінші."),
        ("u2", (), 6.5, "Белгісіз екінші."),
        # Multi-speaker entries MUST be skipped when same_speaker_only=True.
        ("m1", ("spk_A", "spk_B"), 6.5, "Екі спикер бірінші."),
        ("m2", ("spk_A", "spk_B"), 6.5, "Екі спикер екінші."),
    ]
    entries: list[AudioManifestEntry] = []
    for cid, spks, dur, txt in specs:
        rel = f"wavs/{cid}.wav"
        actual_dur = _write_sine_wav(src_dir / rel, dur)
        entries.append(
            AudioManifestEntry(
                id=cid,
                audio_path=rel,
                duration_s=actual_dur,
                text=txt,
                language="kk",
                dataset="issai/Kazakh_Speech_Corpus_2",
                speakers=spks,
            )
        )
    src_manifest = src_dir / "strict.jsonl"
    write_manifest_jsonl(entries, src_manifest, allowed_root=src_dir)

    # Request target_hours far exceeding the 2-clip pool -> duplicate-sequence guard stops cleanly
    # after emitting only the 2 unique ordered sequences (s1, s2) and (s2, s1).
    out_dir = tmp_path / "strict_spk_out"
    summary = stitch_long_form_utterances(
        src_manifest,
        out_dir,
        audio_root=src_dir,
        config=LongStitchConfig(target_hours=1.0, seed=13),
    )
    assert summary.groups_available == 1
    assert summary.skipped_donors == 4
    assert summary.stitched_clips == 2

    loaded = list(read_manifest_jsonl(summary.manifest_path, allowed_root=out_dir))
    seqs = [tuple(c.metadata["donor_ids"]) for c in loaded]
    assert len(seqs) == len(set(seqs)) == 2
    assert all(c.metadata["same_speaker_verified"] is True for c in loaded)
    assert all(c.speakers == ("spk_A",) for c in loaded)
    assert all(12.0 <= c.duration_s <= 26.0 for c in loaded)

    # Symlinked source_manifest must be rejected before reading.
    orig_is_symlink = Path.is_symlink

    def fake_src_symlink(self: Path) -> bool:
        if self == src_manifest:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_src_symlink)
    with pytest.raises(ValueError, match="symlink"):
        stitch_long_form_utterances(
            src_manifest,
            tmp_path / "sym_src_out",
            audio_root=src_dir,
            config=LongStitchConfig(target_hours=0.004),
        )


def test_stitch_long_form_stdlib_fallback_and_symlink_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cs_synth, "_try_import_numpy", lambda: None)
    monkeypatch.setattr(cs_synth, "_try_import_soundfile", lambda: None)

    src_dir = tmp_path / "stdlib_src"
    entries: list[AudioManifestEntry] = []
    for i in range(3):
        rel = f"wavs/s_{i}.wav"
        dur = _write_sine_wav(src_dir / rel, 5.0)
        entries.append(
            AudioManifestEntry(
                id=f"s_{i}",
                audio_path=rel,
                duration_s=dur,
                text=f"Сөйлем {i}.",
                language="kk",
                dataset="issai/Kazakh_Speech_Corpus_2",
                speakers=("spk_1",),
            )
        )
    src_manifest = src_dir / "src.jsonl"
    write_manifest_jsonl(entries, src_manifest, allowed_root=src_dir)

    out_dir = tmp_path / "stdlib_out"
    summary = stitch_long_form_utterances(
        src_manifest,
        out_dir,
        audio_root=src_dir,
        config=LongStitchConfig(target_hours=0.004, seed=7),
    )
    assert summary.stitched_clips >= 1
    assert 12.0 <= summary.mean_duration_s <= 26.0

    sym_out = tmp_path / "sym_stitch"
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self == sym_out:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="symlink"):
        stitch_long_form_utterances(
            src_manifest,
            sym_out,
            audio_root=src_dir,
            config=LongStitchConfig(target_hours=0.004),
        )
