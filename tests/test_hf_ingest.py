"""Unit tests for Quraq Hugging Face clean-room & segregated R&D data ingestion."""

from __future__ import annotations

import array
import importlib
import io
import json
import math
import types
import wave
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from quraq.data.hf_ingest import (
    ARALAS_REPO_ID,
    CLEAN_TRAIN_SPECS,
    FLEURS_REPO_ID,
    KAZAKH_STT_REPO_ID,
    MAX_HF_AUDIO_BYTES,
    OPEN_STT_CALLS_REPO_ID,
    SOVA_RUDEVICES_REPO_ID,
    TARGET_SAMPLE_RATE_HZ,
    TIM2190_REPO_ID,
    WrittenAudio,
    _atomic_write_json,
    _dedupe_entry_id,
    _deterministic_val_split,
    _first_non_none,
    _load_hf_dataset_with_parquet_fallback,
    _load_parquet_branch,
    _read_hf_uri_bytes,
    _sanitize_subdir,
    _split_source_qualifier,
    _try_decode_wav_bytes_stdlib,
    build_degraded_telephony_manifest,
    default_hf_dataset_loader,
    prepare_clean_train_corpus,
    prepare_eval_suite,
    prepare_telephony_eval_suite,
    sanitize_filename_stem,
    sanitize_word_spans,
    write_pcm16_wav,
)
from quraq.data.license_gate import load_and_validate_mix_yaml
from quraq.data.manifest import (
    AudioManifestEntry,
    WordSpan,
    read_manifest_jsonl,
    validate_safe_audio_path,
    write_manifest_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_clean.yaml"
TIER2_CLEAN_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier2_clean.yaml"
RD_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_rd.yaml"


def _make_wav_bytes(
    duration_s: float,
    *,
    sample_rate_hz: int = 16_000,
    channels: int = 1,
    freq_hz: float = 440.0,
) -> bytes:
    """Create a valid PCM16 WAV byte stream in pure stdlib Python."""
    n_frames = max(1, int(round(duration_s * sample_rate_hz)))
    samples = array.array("h")
    for i in range(n_frames):
        val = int(round(8000.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate_hz)))
        for _ in range(channels):
            samples.append(val)
    if array.array("h", [1]).tobytes() != b"\x01\x00":
        samples.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _read_wav_header(path: Path) -> tuple[int, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        return wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()


def _build_45s_aralas_words() -> list[dict[str, Any]]:
    """Create a 45s sequence of words with pauses, CS switches, spacing tokens, and jitter."""
    words: list[dict[str, Any]] = []
    words.append(
        {
            "text": "Сәлем",
            "start": -0.05,
            "end": 0.60,
            "lang": "kk",
            "cs_active": True,
            "morph_type": "none",
            "speaker": "spk_clean_long",
            "token_type": "word",
            "parent_start": 100.0,
            "parent_end": 100.60,
        }
    )
    words.append(
        {
            "text": " ",
            "start": 0.60,
            "end": 0.65,
            "token_type": "spacing",
            "speaker": "spk_clean_long",
        }
    )
    t = 0.65
    for idx in range(1, 44):
        if idx == 22:
            t += 0.55
            word_text = "болды."
            lang = "kk"
        elif idx == 10:
            word_text = "deploy-лап"
            lang = "en"
        elif idx % 5 == 0:
            word_text = "привет"
            lang = "ru"
        else:
            word_text = f"сөз{idx}"
            lang = "kk"

        w_start = t - 0.03 if idx == 3 else t
        w_end = t + 0.70
        words.append(
            {
                "text": word_text,
                "start": w_start,
                "end": w_end,
                "lang": lang,
                "cs_active": True,
                "morph_type": "hybrid_suffix" if idx == 10 else "none",
                "speaker": "spk_clean_long",
                "token_type": "word",
                "parent_start": 100.0 + max(0.0, w_start),
                "parent_end": 100.0 + w_end,
            }
        )
        t = w_end + 0.25

    words.append(
        {
            "text": "бітті.",
            "start": 44.4,
            "end": 45.35,
            "lang": "kk",
            "cs_active": True,
            "morph_type": "none",
            "speaker": "spk_clean_long",
            "token_type": "word",
            "parent_start": 144.4,
            "parent_end": 145.35,
        }
    )
    words.append({"text": "   ", "start": 44.9, "end": 45.0, "token_type": "word"})
    return words


# ---------------------------------------------------------------------------
# Audio Writer, Streaming/Pushdown/Parquet Fallback & Sanitization Unit Tests
# ---------------------------------------------------------------------------


def test_write_pcm16_wav_handles_wav_bytes_stereo_resample_clipping_and_atomic(
    tmp_path: Path,
) -> None:
    wav_16k = _make_wav_bytes(1.25, sample_rate_hz=16_000, channels=1)
    out1 = tmp_path / "mono16k.wav"
    res1 = write_pcm16_wav({"bytes": wav_16k, "path": "orig.wav"}, out1)
    assert res1.path == out1
    assert res1.sample_rate_hz == TARGET_SAMPLE_RATE_HZ
    assert abs(res1.duration_s - 1.25) < 1e-3
    assert _read_wav_header(out1) == (1, 2, 16_000, 20_000)

    # No leftover temp files after atomic WAV write.
    assert not list(tmp_path.glob("*.tmp"))

    wav_24k_stereo = _make_wav_bytes(1.0, sample_rate_hz=24_000, channels=2)
    out2 = tmp_path / "stereo24k_to_16k.wav"
    res2 = write_pcm16_wav(wav_24k_stereo, out2)
    assert res2.sample_rate_hz == 16_000
    assert abs(res2.duration_s - 1.0) < 0.02
    ch, sw, sr, _ = _read_wav_header(out2)
    assert (ch, sw, sr) == (1, 2, 16_000)

    out3 = tmp_path / "clipped.wav"
    res3 = write_pcm16_wav(
        {"array": [0.0, 2.5, -3.0, float("nan"), 0.5], "sampling_rate": 16_000},
        out3,
    )
    assert res3.sample_rate_hz == 16_000
    with wave.open(str(out3), "rb") as wf:
        pcm = array.array("h")
        pcm.frombytes(wf.readframes(wf.getnframes()))
    assert list(pcm) == [0, 32767, -32767, 0, 16384]

    out4 = tmp_path / "from_path.wav"
    res4 = write_pcm16_wav({"path": str(out1)}, out4)
    assert abs(res4.duration_s - 1.25) < 1e-3

    # Invalid source sample rate fails cleanly.
    with pytest.raises(ValueError, match="sampling_rate"):
        write_pcm16_wav({"array": [0.1, 0.2], "sampling_rate": 0}, tmp_path / "bad_sr.wav")


def test_parquet_fallback_streaming_and_columns_retry() -> None:
    calls: list[dict[str, Any]] = []

    def fake_load_dataset(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append({"args": args, "kwargs": dict(kwargs)})
        if "columns" in kwargs:
            raise TypeError("unexpected keyword argument 'columns'")
        if "revision" not in kwargs:
            raise RuntimeError("Dataset scripts are no longer supported, use trust_remote_code")
        return [{"ok": True}]

    res = _load_hf_dataset_with_parquet_fallback(
        fake_load_dataset,
        FLEURS_REPO_ID,
        "kk_kz",
        "test",
        streaming=True,
        columns=["id", "text"],
    )
    assert res == [{"ok": True}]
    assert len(calls) == 4
    assert calls[0]["kwargs"]["streaming"] is True
    assert calls[0]["kwargs"]["columns"] == ["id", "text"]
    assert "columns" not in calls[1]["kwargs"]
    # Parquet fallback preserves columns pushdown first, then retries without columns if rejected.
    assert calls[2]["kwargs"]["revision"] == "refs/convert/parquet"
    assert calls[2]["kwargs"]["columns"] == ["id", "text"]
    assert calls[2]["kwargs"]["streaming"] is True
    assert calls[3]["kwargs"]["revision"] == "refs/convert/parquet"
    assert "columns" not in calls[3]["kwargs"]
    assert calls[3]["kwargs"]["streaming"] is True

    def failing_other(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("unexpected network timeout")

    with pytest.raises(ValueError, match="unexpected network timeout"):
        _load_hf_dataset_with_parquet_fallback(failing_other, FLEURS_REPO_ID, "kk_kz", "test")


def test_default_hf_dataset_loader_streaming_pushdown_and_iterable_audio_decode_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: streaming=True, column pushdown, cast_column on column_names=None, take()."""
    recorded: dict[str, Any] = {
        "load_calls": [],
        "cast_calls": [],
        "decode_calls": [],
        "remove_calls": [],
        "take_calls": [],
    }

    class FakeIterableDataset:
        # Simulate HF IterableDataset where column_names is None.
        column_names = None
        features = None

        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def cast_column(self, col: str, feature: Any) -> FakeIterableDataset:
            recorded["cast_calls"].append((col, feature))
            return self

        def decode(self, flag: bool) -> FakeIterableDataset:
            recorded["decode_calls"].append(flag)
            return self

        def remove_columns(self, cols: list[str]) -> FakeIterableDataset:
            recorded["remove_calls"].append(list(cols))
            return self

        def take(self, n: int) -> FakeIterableDataset:
            recorded["take_calls"].append(n)
            return FakeIterableDataset(self._rows[:n])

        def __iter__(self) -> Iterator[dict[str, Any]]:
            return iter(self._rows)

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.Audio = lambda *, decode=True: ("Audio", decode)  # type: ignore[attr-defined]
    fake_ds_mod.get_dataset_config_info = lambda repo, cfg=None: types.SimpleNamespace(  # type: ignore[attr-defined]
        features={"id": "string", "audio": "Audio", "speakers": "list", "duration": "float"}
    )

    def fake_load(repo: str, *args: Any, **kwargs: Any) -> FakeIterableDataset:
        recorded["load_calls"].append((repo, args, dict(kwargs)))
        return FakeIterableDataset([{"id": "r1"}, {"id": "r2"}, {"id": "r3"}])

    fake_ds_mod.load_dataset = fake_load  # type: ignore[attr-defined]

    real_import = importlib.import_module

    def patched_import(name: str, package: str | None = None) -> Any:
        if name == "datasets":
            return fake_ds_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", patched_import)

    # 1. Metadata-only load pushes down non-audio columns and disables audio decoding.
    meta_rows = list(
        default_hf_dataset_loader(
            ARALAS_REPO_ID,
            "default",
            "train",
            include_audio=False,
        )
    )
    assert len(meta_rows) == 3
    assert recorded["load_calls"][0][2]["streaming"] is True
    assert recorded["load_calls"][0][2]["columns"] == ["id", "speakers", "duration"]
    assert recorded["decode_calls"] == [False]
    assert recorded["remove_calls"] == [["audio"]]

    # 2. Audio load with column_names=None STILL casts audio to Audio(decode=False) & calls take().
    audio_rows = list(
        default_hf_dataset_loader(
            FLEURS_REPO_ID,
            "kk_kz",
            "test",
            include_audio=True,
            max_rows=2,
        )
    )
    assert len(audio_rows) == 2
    assert recorded["load_calls"][1][2]["streaming"] is True
    assert "columns" not in recorded["load_calls"][1][2]
    assert recorded["cast_calls"] == [("audio", ("Audio", False))]
    assert recorded["take_calls"] == [2]


def test_librosa_fallback_uses_closed_temp_file_for_bytes_and_direct_path_for_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: librosa.load receives a closed temp file with ext hint (and cleans it up)."""
    seen_paths: list[tuple[str, bool, bytes]] = []

    fake_sf = types.ModuleType("soundfile")

    def failing_sf_read(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("unsupported codec: mp3")

    fake_sf.read = failing_sf_read  # type: ignore[attr-defined]

    fake_librosa = types.ModuleType("librosa")

    def fake_librosa_load(path: str, *, sr: int | None = None, mono: bool = True) -> Any:
        p = Path(path)
        assert p.is_file()
        seen_paths.append((path, p.exists(), p.read_bytes()))
        return [0.1, -0.1, 0.2, -0.2], 16_000

    fake_librosa.load = fake_librosa_load  # type: ignore[attr-defined]

    real_import = importlib.import_module

    def patched_import(name: str, package: str | None = None) -> Any:
        if name == "soundfile":
            return fake_sf
        if name == "librosa":
            return fake_librosa
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", patched_import)

    # 1. Raw MP3 bytes with path extension hint -> written to temp .mp3, loaded, then unlinked.
    out_from_bytes = tmp_path / "from_mp3_bytes.wav"
    write_pcm16_wav({"bytes": b"ID3fake_mp3_payload", "path": "episode.mp3"}, out_from_bytes)
    assert out_from_bytes.is_file()
    assert len(seen_paths) == 1
    tmp_used, existed_during_call, payload_seen = seen_paths[0]
    assert existed_during_call is True
    assert tmp_used.endswith(".mp3")
    assert payload_seen == b"ID3fake_mp3_payload"
    assert not Path(tmp_used).exists()  # cleaned up in finally

    # 2. Existing local file path -> passed directly to librosa.load without copying.
    local_mp3 = tmp_path / "existing.mp3"
    local_mp3.write_bytes(b"ID3local_file")
    out_from_file = tmp_path / "from_mp3_file.wav"
    write_pcm16_wav({"path": str(local_mp3)}, out_from_file)
    assert out_from_file.is_file()
    assert seen_paths[1][0] == str(local_mp3)
    assert local_mp3.is_file()


def test_truncated_and_odd_byte_wav_handled_gracefully() -> None:
    """Regression: EOFError and odd-byte PCM16 WAVs return None cleanly."""
    truncated_header = b"RIFF\x24\x00\x00\x00WAVEfmt "
    assert _try_decode_wav_bytes_stdlib(truncated_header) is None

    # Build a valid WAV and slice 1 byte off its data payload to create odd-byte PCM16.
    valid_wav = _make_wav_bytes(0.1)
    odd_truncated = valid_wav[:-1]
    assert _try_decode_wav_bytes_stdlib(odd_truncated) is None


def test_sanitize_word_spans_filters_spacing_and_clamps_monotonic() -> None:
    raw = [
        {"text": " ", "start": 0.0, "end": 0.1, "token_type": "spacing"},
        {
            "text": "Сәлем",
            "start": -0.2,
            "end": 0.8,
            "lang": "kk",
            "cs_active": True,
            "morph_type": "none",
            "speaker": "spk_1",
            "parent_start": 10.0,
            "parent_end": 10.8,
        },
        {
            "text": "Kubernetes-те",
            "start": 0.6,
            "end": 2.5,
            "lang": "en",
            "cs_active": True,
            "morph_type": "hybrid_suffix",
            "speaker": "spk_1",
            "parent_start": 10.6,
            "parent_end": 12.5,
        },
        {"text": "   ", "start": 1.9, "end": 2.0, "token_type": "word"},
    ]
    spans = sanitize_word_spans(raw, duration_s=2.0)
    assert len(spans) == 2
    assert spans[0].text == "Сәлем"
    assert spans[0].start == 0.0
    assert spans[0].end == 0.8
    assert spans[0].parent_start == 10.0
    assert spans[1].text == "Kubernetes-те"
    assert spans[1].start == 0.8
    assert spans[1].end == 2.0
    assert spans[1].morph_type == "hybrid_suffix"
    assert spans[1].speaker == "spk_1"


def test_helper_invariants_dedupe_subdir_first_non_none_and_strict_json(tmp_path: Path) -> None:
    """Regression checks: suffix dedup, reserved names, None fallthrough, non-finite floats."""
    # while-loop deduplication handles colliding pre-existing suffixes.
    seen: set[str] = set()
    ids = [_dedupe_entry_id(raw, seen, idx) for idx, raw in enumerate(["a", "a_2", "a", "a"])]
    assert len(ids) == len(set(ids)) == 4

    # Windows reserved names and >64 char subdirs are neutralized.
    assert _sanitize_subdir("CON") == "d_CON"
    assert _sanitize_subdir("nul.wav") == "d_nul.wav"
    assert len(_sanitize_subdir("x" * 120)) == 64

    # explicit None falls through to subsequent key.
    assert _first_non_none({"id": None, "audio_id": "aud_99"}, "id", "audio_id") == "aud_99"
    assert _first_non_none({"id": None}, "id", default="fallback") == "fallback"

    # non-finite floats become null and pass strict JSON parsing (allow_nan=False).
    json_path = tmp_path / "strict.json"
    _atomic_write_json(json_path, {"ok": 1.5, "nan_val": float("nan"), "inf_val": float("inf")})
    raw_text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    parsed = json.loads(raw_text)
    assert parsed == {"inf_val": None, "nan_val": None, "ok": 1.5}


# ---------------------------------------------------------------------------
# prepare_eval_suite Tests (Clean Only, FLEURS Validation, & R&D-Only Aralas)
# ---------------------------------------------------------------------------


def test_prepare_eval_suite_clean_only_excludes_rd_only_aralas(tmp_path: Path) -> None:
    wav_2s = _make_wav_bytes(2.0)
    loader_calls: list[tuple[str, str | None, str, bool]] = []

    fixtures: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {
        (TIM2190_REPO_ID, "default", "train"): [
            {
                "id": None,  # explicit None should fall through to audio_id
                "audio_id": "aud_001",
                "audio": {"bytes": wav_2s},
                "transcript_verbatim": "Бүгін деплой \ud800 жасаймыз ба?",  # lone surrogate
                "transcript_normalized_written": "Бүгін deploy жасаймыз ба?",
                "has_contraction": False,
                "has_dialect_slang": True,
                "has_barbarisms": True,
                "has_propers": False,
                "audio_source_link": "https://example.org/clip1",
            },
            {
                "id": "cs_002",
                "audio": {"bytes": wav_2s},
                "transcript_verbatim": "   ",
                "transcript_normalized_written": "Fallback normalized text.",
                "has_contraction": True,
            },
            {
                "id": "cs_corrupt_wav",
                "audio": {"bytes": b"RIFF\x24\x00\x00\x00WAVEfmt "},  # truncated WAV
                "transcript_verbatim": "Corrupt audio should be dropped cleanly.",
            },
            {
                "id": "cs_empty",
                "audio": {"bytes": wav_2s},
                "transcript_verbatim": "",
                "transcript_normalized_written": "",
            },
        ],
        (FLEURS_REPO_ID, "kk_kz", "test"): [
            {
                "id": 101,
                "audio": {"bytes": wav_2s},
                "raw_transcription": "Алматы — Қазақстанның ірі қаласы.",
                "transcription": "алматы қазақстанның ірі қаласы",
                "gender": 1,
                "lang_id": 49,
            }
        ],
        (FLEURS_REPO_ID, "ru_ru", "test"): [
            {
                "id": 202,
                "audio": {"bytes": wav_2s},
                "raw_transcription": "Привет, мир!",
                "transcription": "привет мир",
                "gender": 0,
                "lang_id": 78,
            }
        ],
        (FLEURS_REPO_ID, "en_us", "test"): [
            {
                "id": 303,
                "audio": {"bytes": wav_2s},
                "raw_transcription": "",
                "transcription": "hello world",
                "gender": 0,
                "lang_id": 19,
            }
        ],
    }

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        loader_calls.append((repo_id, config, split, include_audio))
        rows = fixtures[(repo_id, config, split)]
        return rows[:max_rows] if max_rows is not None else rows

    summary = prepare_eval_suite(
        tmp_path,
        include_rd_only_aralas=False,
        dataset_loader=mock_loader,
    )

    assert summary.include_rd_only_aralas is False
    assert summary.aralas is None
    assert not (tmp_path / "rd_only").exists()
    assert all(call[0] != ARALAS_REPO_ID for call in loader_calls)
    assert Path(summary.summary_path).is_file()

    tim_stats = summary.split_stats[0]
    assert tim_stats.kept_entries == 2
    assert tim_stats.dropped_audio_error == 1
    assert tim_stats.dropped_empty_text == 1

    clean_dir = tmp_path / "clean"
    tim_entries = list(read_manifest_jsonl(clean_dir / "tim2190_cs.jsonl", allowed_root=clean_dir))
    assert len(tim_entries) == 2
    assert tim_entries[0].id == "aud_001"
    assert tim_entries[0].text == "Бүгін деплой  жасаймыз ба?"
    assert tim_entries[0].split == "test"
    assert tim_entries[0].language == "cs"
    assert tim_entries[0].dataset == TIM2190_REPO_ID
    assert tim_entries[0].metadata["transcript_normalized_written"] == "Бүгін deploy жасаймыз ба?"
    assert tim_entries[0].metadata["has_barbarisms"] is True
    assert tim_entries[1].text == "Fallback normalized text."

    for key, expected_lang, expected_text in (
        ("fleurs_kk", "kk", "Алматы — Қазақстанның ірі қаласы."),
        ("fleurs_ru", "ru", "Привет, мир!"),
        ("fleurs_en", "en", "hello world"),
    ):
        manifest_path = clean_dir / f"{key}.jsonl"
        entries = list(read_manifest_jsonl(manifest_path, allowed_root=clean_dir))
        assert len(entries) == 1
        assert entries[0].language == expected_lang
        assert entries[0].split == "test"
        assert entries[0].dataset == FLEURS_REPO_ID
        assert entries[0].text == expected_text
        wav_file = clean_dir / entries[0].audio_path
        assert wav_file.is_file()
        assert _read_wav_header(wav_file)[:3] == (1, 2, 16_000)


def test_prepare_eval_suite_fleurs_config_validation_and_collision_handling(
    tmp_path: Path,
) -> None:
    """Regression: reject str/traversal/duplicates and disambiguate same-language configs."""
    loader_called = False

    def forbidden_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        nonlocal loader_called
        loader_called = True
        return []

    with pytest.raises(ValueError, match="not a bare string"):
        prepare_eval_suite(tmp_path / "s", fleurs_configs="kk_kz", dataset_loader=forbidden_loader)

    for bad_cfg in ("../../etc/passwd", "kk/kz", "bad:ads", "", "a" * 40):
        with pytest.raises(ValueError, match="Invalid FLEURS config"):
            prepare_eval_suite(
                tmp_path / "bad",
                fleurs_configs=(bad_cfg,),
                dataset_loader=forbidden_loader,
            )

    with pytest.raises(ValueError, match="Duplicate FLEURS config"):
        prepare_eval_suite(
            tmp_path / "dup",
            fleurs_configs=("kk_kz", "KK_KZ"),
            dataset_loader=forbidden_loader,
        )
    assert loader_called is False

    # Same-language prefix configs ('en_us', 'en_gb') produce distinct non-colliding manifests.
    wav_1s = _make_wav_bytes(1.0)
    fixtures: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {
        (TIM2190_REPO_ID, "default", "train"): [],
        (FLEURS_REPO_ID, "en_us", "test"): [
            {"id": 1, "audio": {"bytes": wav_1s}, "raw_transcription": "Color"}
        ],
        (FLEURS_REPO_ID, "en_gb", "test"): [
            {"id": 2, "audio": {"bytes": wav_1s}, "raw_transcription": "Colour"}
        ],
    }

    def ok_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        return fixtures[(repo_id, config, split)]

    summary = prepare_eval_suite(
        tmp_path / "multi_en",
        fleurs_configs=("en_us", "en_gb"),
        dataset_loader=ok_loader,
    )
    assert "fleurs_en_us" in summary.clean_manifests
    assert "fleurs_en_gb" in summary.clean_manifests
    clean_dir = tmp_path / "multi_en" / "clean"
    us_entries = list(read_manifest_jsonl(clean_dir / "fleurs_en_us.jsonl", allowed_root=clean_dir))
    gb_entries = list(read_manifest_jsonl(clean_dir / "fleurs_en_gb.jsonl", allowed_root=clean_dir))
    assert us_entries[0].text == "Color"
    assert gb_entries[0].text == "Colour"


def test_prepare_eval_suite_with_rd_only_aralas_segregation_audit_streaming_and_seg28(
    tmp_path: Path,
) -> None:
    """Verifies segregation, streaming test, seg28, tiny duration, & accounting."""
    wav_2s = _make_wav_bytes(2.0)
    wav_45s = _make_wav_bytes(45.0)

    loader_calls: list[tuple[str, str | None, str, bool, int | None]] = []
    written_dests: list[Path] = []
    events: list[str] = []

    def tracking_writer(
        audio_payload: Any,
        dest_path: Path,
        *,
        target_sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
    ) -> WrittenAudio:
        written_dests.append(dest_path)
        events.append(f"write:{dest_path.name}")
        return write_pcm16_wav(
            audio_payload,
            dest_path,
            target_sample_rate_hz=target_sample_rate_hz,
        )

    aralas_train = [
        {
            "id": "ar_tr_1",
            "duration": 1e-9,  # tiny positive metadata duration clamped to 1e-6
            "text": "Train utterance one",
            "speakers": ["spk_train_only", "spk_leaked_train_test"],
            "video_id": "vid_1",
            "channel": "ch_1",
            "words": [
                {"text": "Train", "start": 0.0, "end": 0.5, "lang": "kk", "cs_active": True},
                {"text": "one", "start": 0.6, "end": 1.0, "lang": "ru", "cs_active": True},
            ],
        }
    ]
    aralas_dev = [
        {
            "id": "ar_dv_1",
            "duration": 10.0,
            "text": "Dev utterance one",
            "speakers": ["spk_dev_only", "spk_leaked_dev_test"],
            "video_id": "vid_2",
            "channel": "ch_2",
            "words": [
                {"text": "Dev", "start": 0.0, "end": 0.4, "lang": "kk", "cs_active": True},
            ],
        }
    ]
    aralas_test_items = [
        {
            "id": "ar_te_leaked_train",
            "duration": 2.0,
            "audio": {"bytes": wav_2s},
            "text": "Dropped because speaker is in train",
            "speakers": ["spk_leaked_train_test"],
            "video_id": "vid_1",
            "channel": "ch_1",
            "words": [
                {"text": "Leaked", "start": 0.0, "end": 0.5, "lang": "kk", "cs_active": True}
            ],
        },
        {
            "id": "ar_te_leaked_dev",
            "duration": 2.0,
            "audio": {"bytes": wav_2s},
            "text": "Dropped because speaker is in dev",
            "speakers": ["spk_leaked_dev_test"],
            "video_id": "vid_2",
            "channel": "ch_2",
            "words": [{"text": "DevLeak", "start": 0.0, "end": 0.5, "lang": "ru"}],
        },
        {
            "id": "ar_te_corrupt_audio",
            "duration": 2.0,
            "audio": {"bytes": b"RIFF\x24\x00\x00\x00WAVEfmt "},
            "text": "Dropped because audio is truncated",
            "speakers": ["spk_clean_corrupt"],
        },
        {
            "id": "ar_te_empty_text",
            "duration": 2.0,
            "audio": {"bytes": wav_2s},
            "text": "   ",
            "speakers": ["spk_clean_empty"],
            "words": [],
        },
        {
            "id": "ar_te_clean_short",
            "duration": 2.0,
            "audio": {"bytes": wav_2s},
            "text": "Clean short test clip",
            "speakers": ["spk_clean_short"],
            "video_id": "vid_3",
            "channel": "ch_3",
            "parent_start": 10.0,
            "parent_end": 12.0,
            "speech_start": 0.1,
            "speech_end": 1.9,
            "cmi": 25.0,
            "words": [
                {
                    "text": "Clean",
                    "start": 0.1,
                    "end": 0.7,
                    "lang": "en",
                    "cs_active": True,
                    "speaker": "spk_clean_short",
                },
                {"text": " ", "start": 0.7, "end": 0.8, "token_type": "spacing"},
                {
                    "text": "клип",
                    "start": 0.8,
                    "end": 1.8,
                    "lang": "ru",
                    "cs_active": True,
                    "speaker": "spk_clean_short",
                },
            ],
        },
        {
            "id": "ar_te_clean_long_45s",
            "duration": 45.0,
            "audio": {"bytes": wav_45s},
            "text": "Long 45s test window requiring <=28s resegmentation",
            "speakers": ["spk_clean_long"],
            "video_id": "vid_4",
            "channel": "ch_4",
            "parent_start": 100.0,
            "parent_end": 145.0,
            "speech_start": 0.0,
            "speech_end": 45.2,
            "words": _build_45s_aralas_words(),
        },
    ]

    def streaming_test_gen() -> Iterator[dict[str, Any]]:
        for item in aralas_test_items:
            events.append(f"yield:{item['id']}")
            yield item

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        loader_calls.append((repo_id, config, split, include_audio, max_rows))
        if repo_id == TIM2190_REPO_ID:
            return [{"id": "t1", "audio": {"bytes": wav_2s}, "transcript_verbatim": "Тест клип"}]
        if repo_id == FLEURS_REPO_ID:
            return [{"id": 1, "audio": {"bytes": wav_2s}, "raw_transcription": "Сәлем."}]
        if repo_id == ARALAS_REPO_ID and split == "train":
            return aralas_train
        if repo_id == ARALAS_REPO_ID and split == "dev":
            return aralas_dev
        return streaming_test_gen()

    summary = prepare_eval_suite(
        tmp_path,
        include_rd_only_aralas=True,
        fleurs_configs=("kk_kz",),
        max_segment_duration_s=28.0,
        dataset_loader=mock_loader,
        audio_writer=tracking_writer,
    )

    assert summary.aralas is not None
    ar = summary.aralas
    assert ar.algebra_verified is True
    assert ar.total_records_audited == 8
    assert ar.test_total_records == 6
    assert ar.test_disjoint_records == 2
    assert ar.test_dropped_leaked_records == 2
    assert ar.test_dropped_audio_error == 1
    assert ar.test_dropped_empty_text == 1
    # Exact accounting identity.
    assert (
        ar.test_disjoint_records
        + ar.test_dropped_leaked_records
        + ar.test_dropped_audio_error
        + ar.test_dropped_empty_text
        == ar.test_total_records
    )

    # Streaming check: short clip WAV was written BEFORE long clip was yielded!
    idx_write_short = next(
        i for i, ev in enumerate(events) if ev.startswith("write:ar_te_clean_short_")
    )
    idx_yield_long = events.index("yield:ar_te_clean_long_45s")
    assert idx_write_short < idx_yield_long

    # Verify train and dev were requested metadata-only (include_audio=False, max_rows=None).
    aralas_calls = {
        split: (inc, mr) for repo, _, split, inc, mr in loader_calls if repo == ARALAS_REPO_ID
    }
    assert aralas_calls == {
        "train": (False, None),
        "dev": (False, None),
        "test": (True, None),
    }

    # Verify segregation: no Aralas files inside clean/.
    clean_dir = tmp_path / "clean"
    assert not any("aralas" in p.name.lower() for p in clean_dir.rglob("*"))

    aralas_dir = tmp_path / "rd_only" / "aralas"
    # Verify only the 2 kept disjoint clips remain as WAVs on disk (empty-text WAV unlinked).
    assert len(list((aralas_dir / "wavs").rglob("*.wav"))) == 2

    audit_json = json.loads((aralas_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert audit_json["algebra_verified"] is True
    assert audit_json["total_records"] == 8
    assert "spk_leaked_train_test" in audit_json["speaker_overlap"]["train_test_overlap"]
    assert "spk_leaked_dev_test" in audit_json["speaker_overlap"]["dev_test_overlap"]

    train_spks = (aralas_dir / "train_speakers.txt").read_text(encoding="utf-8").splitlines()
    assert train_spks == [
        "spk_dev_only",
        "spk_leaked_dev_test",
        "spk_leaked_train_test",
        "spk_train_only",
    ]

    disjoint = list(
        read_manifest_jsonl(aralas_dir / "aralas_test_disjoint.jsonl", allowed_root=aralas_dir)
    )
    assert [e.id for e in disjoint] == ["ar_te_clean_short", "ar_te_clean_long_45s"]
    for entry in disjoint:
        assert not (set(entry.speakers) & set(train_spks))
        assert (aralas_dir / entry.audio_path).is_file()
        assert all(w.token_type != "spacing" for w in entry.words)
        assert all(0.0 <= w.start <= w.end <= entry.duration_s for w in entry.words)

    # Verify <=28s re-segmented manifest splits the 45s window preserving audio_offset_s.
    seg28 = list(
        read_manifest_jsonl(
            aralas_dir / "aralas_test_disjoint_seg28.jsonl",
            allowed_root=aralas_dir,
        )
    )
    assert len(seg28) >= 3
    assert all(e.duration_s <= 28.0 for e in seg28)
    long_segs = [e for e in seg28 if e.id.startswith("ar_te_clean_long_45s_seg")]
    assert len(long_segs) >= 2
    assert long_segs[0].audio_offset_s == 0.0
    assert long_segs[1].audio_offset_s > 0.0
    assert len({e.audio_path for e in long_segs}) == 1
    assert (aralas_dir / long_segs[0].audio_path).is_file()
    assert abs(sum(e.duration_s for e in long_segs) - 45.0) < 0.05


def test_aralas_train_dev_never_truncated_under_max_samples_per_split(tmp_path: Path) -> None:
    """Regression: max_samples_per_split=1 still catches leaked speakers at train/dev idx>=2."""
    wav_1s = _make_wav_bytes(1.0)
    aralas_max_rows_seen: dict[str, int | None] = {}

    aralas_train = [
        {"id": "tr0", "duration": 2.0, "text": "t0", "speakers": ["spk_tr_0"]},
        {"id": "tr1", "duration": 2.0, "text": "t1", "speakers": ["spk_tr_1"]},
        {"id": "tr2", "duration": 2.0, "text": "t2", "speakers": ["spk_late_train_leak"]},
    ]
    aralas_dev = [
        {"id": "dv0", "duration": 2.0, "text": "d0", "speakers": ["spk_dv_0"]},
        {"id": "dv1", "duration": 2.0, "text": "d1", "speakers": ["spk_dv_1"]},
        {"id": "dv2", "duration": 2.0, "text": "d2", "speakers": ["spk_late_dev_leak"]},
    ]
    aralas_test = [
        {
            "id": "te_leak_tr",
            "duration": 1.0,
            "audio": {"bytes": wav_1s},
            "text": "Late train speaker leak",
            "speakers": ["spk_late_train_leak"],
        },
        {
            "id": "te_leak_dv",
            "duration": 1.0,
            "audio": {"bytes": wav_1s},
            "text": "Late dev speaker leak",
            "speakers": ["spk_late_dev_leak"],
        },
        {
            "id": "te_clean_1",
            "duration": 1.0,
            "audio": {"bytes": wav_1s},
            "text": "First clean test clip",
            "speakers": ["spk_clean_1"],
        },
        {
            "id": "te_clean_2",
            "duration": 1.0,
            "audio": {"bytes": wav_1s},
            "text": "Second clean test clip (capped)",
            "speakers": ["spk_clean_2"],
        },
    ]

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        if repo_id == ARALAS_REPO_ID:
            aralas_max_rows_seen[split] = max_rows
            if split == "train":
                return aralas_train
            if split == "dev":
                return aralas_dev
            return aralas_test
        return []

    summary = prepare_eval_suite(
        tmp_path,
        include_rd_only_aralas=True,
        fleurs_configs=("kk_kz",),
        max_samples_per_split=1,
        dataset_loader=mock_loader,
    )

    assert aralas_max_rows_seen == {"train": None, "dev": None, "test": None}
    assert summary.aralas is not None
    assert summary.aralas.train_dev_speaker_count == 6
    assert summary.aralas.test_dropped_leaked_records == 2
    assert summary.aralas.test_disjoint_records == 1

    aralas_dir = tmp_path / "rd_only" / "aralas"
    disjoint = list(
        read_manifest_jsonl(aralas_dir / "aralas_test_disjoint.jsonl", allowed_root=aralas_dir)
    )
    assert [e.id for e in disjoint] == ["te_clean_1"]


def test_hostile_ids_cannot_escape_output_dir(tmp_path: Path) -> None:
    wav_1s = _make_wav_bytes(1.0)
    hostile_ids = [
        "../../etc/passwd",
        "..\\..\\windows\\system32\\evil",
        "clip:ads:$DATA",
        "clip\x00nullbyte",
        "   ",
        "CON",
        "a" * 300,
    ]

    for raw in hostile_ids:
        bucket, stem = sanitize_filename_stem(raw)
        assert len(bucket) == 2
        assert ".." not in stem
        assert ":" not in stem
        assert "\x00" not in stem
        assert "/" not in stem
        assert "\\" not in stem

    fixtures: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {
        (TIM2190_REPO_ID, "default", "train"): [
            {
                "id": raw_id,
                "audio": {"bytes": wav_1s},
                "transcript_verbatim": f"Utterance {i}",
            }
            for i, raw_id in enumerate(hostile_ids)
        ],
        (FLEURS_REPO_ID, "kk_kz", "test"): [],
    }

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        return fixtures[(repo_id, config, split)]

    prepare_eval_suite(
        tmp_path,
        include_rd_only_aralas=False,
        fleurs_configs=("kk_kz",),
        dataset_loader=mock_loader,
    )

    clean_dir = tmp_path / "clean"
    entries = list(read_manifest_jsonl(clean_dir / "tim2190_cs.jsonl", allowed_root=clean_dir))
    assert len(entries) == len(hostile_ids)
    for entry in entries:
        resolved = validate_safe_audio_path(entry.audio_path, allowed_root=clean_dir)
        assert resolved.is_relative_to(tmp_path.resolve())
        assert resolved.is_file()
        assert ".." not in entry.audio_path
        assert ":" not in entry.audio_path
        assert "\x00" not in entry.audio_path


# ---------------------------------------------------------------------------
# prepare_clean_train_corpus Clean-Room Gate, Role Filtering & Ingestion Tests
# ---------------------------------------------------------------------------


def test_prepare_clean_train_corpus_rejects_rd_mix_bare_str_and_blocked_sources(
    tmp_path: Path,
) -> None:
    loader_called = False

    def forbidden_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        nonlocal loader_called
        loader_called = True
        return []

    # 1. R&D mix YAML (policy_mode: rd_only) MUST be rejected before loading.
    with pytest.raises(ValueError, match="commercial_clean"):
        prepare_clean_train_corpus(
            tmp_path / "out_rd",
            RD_MIX_YAML,
            dataset_loader=forbidden_loader,
        )
    assert loader_called is False
    assert not (tmp_path / "out_rd").exists()

    # 2. Bare string `sources` MUST be rejected.
    with pytest.raises(ValueError, match="not a bare string"):
        prepare_clean_train_corpus(
            tmp_path / "out_str",
            CLEAN_MIX_YAML,
            sources="Vikhrmodels/ToneBooks",
            dataset_loader=forbidden_loader,
        )
    assert loader_called is False

    # 3. Explicitly passing Aralas, NC, ShareAlike, eval-only, or unknown source MUST fail closed.
    for blocked in (
        "InflexionLab/Aralas",
        "baisalovar/Tynda-Synth-kk-ru",
        "openslr/SLR140",
        "google/fleurs",
        "unknown-org/unverified-speech",
    ):
        with pytest.raises(ValueError, match="Clean-Room License Gate"):
            prepare_clean_train_corpus(
                tmp_path / "out_blocked",
                CLEAN_MIX_YAML,
                sources=(blocked,),
                dataset_loader=forbidden_loader,
            )
        assert loader_called is False


def test_prepare_clean_train_corpus_respects_role_train_and_reports_skipped_sources(
    tmp_path: Path,
) -> None:
    """Regression: ignore role='eval', report unadapted skipped_sources, block unauthorized."""
    custom_mix = tmp_path / "custom_mix.yaml"
    custom_mix.write_text(
        "\n".join(
            [
                "policy_mode: commercial_clean",
                "datasets:",
                "  - id: Vikhrmodels/ToneBooks",
                "    role: train",
                "    weight: 0.5",
                "  - id: SLR96/RuLS",
                "    role: train",
                "    weight: 0.5",
                "  - id: google/fleurs",
                "    role: eval",
                "    weight: 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    loader_called = False

    def forbidden_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        nonlocal loader_called
        loader_called = True
        return []

    # Requesting a clean source NOT authorized in custom_mix.yaml fails closed before loading.
    with pytest.raises(ValueError, match="not authorized as a role='train' dataset"):
        prepare_clean_train_corpus(
            tmp_path / "out_unauth",
            custom_mix,
            sources=("edinburghcstr/ami",),
            dataset_loader=forbidden_loader,
        )
    assert loader_called is False

    # Running with sources=None ingests only ToneBooks, skips SLR96/RuLS, ignores role=eval.
    wav_2s = _make_wav_bytes(2.0)

    def ok_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        assert repo_id == "Vikhrmodels/ToneBooks"
        return [{"audio": {"bytes": wav_2s}, "text": f"Текст {split}", "voice_name": "v1"}]

    summary = prepare_clean_train_corpus(
        tmp_path / "out_ok",
        custom_mix,
        dataset_loader=ok_loader,
    )
    assert [s.dataset for s in summary.sources] == ["Vikhrmodels/ToneBooks"]
    assert summary.skipped_sources == ("SLR96/RuLS",)
    summary_json = json.loads(Path(summary.summary_path).read_text(encoding="utf-8"))
    assert summary_json["skipped_sources"] == ["SLR96/RuLS"]


def test_prepare_clean_train_corpus_filtering_normalization_and_native_splits(
    tmp_path: Path,
) -> None:
    wav_02s = _make_wav_bytes(0.2)
    wav_2s = _make_wav_bytes(2.0)
    wav_30s = _make_wav_bytes(30.0)

    fixtures: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {
        ("govnejri/kazakh_speech_mfa_punctuation", "default", "train"): [
            {
                "audio": {"bytes": wav_02s},
                "text": "Тым қысқа",
                "duration": 0.2,
                "lang": "kk",
                "words": [],
            },
            {
                "audio": {"bytes": wav_30s},
                "text": "Тым ұзақ клип",
                "duration": 30.0,
                "lang": "kk",
                "words": [],
            },
            {
                "audio": {"bytes": wav_2s},
                "text": "   ",
                "duration": 2.0,
                "lang": "kk",
                "words": [],
            },
            *[
                {
                    "audio": {"bytes": wav_2s},
                    "text": f"Бүгін kubernetes және mostы клип {i}.",
                    "duration": 2.0,
                    "lang": "kk",
                    "words": [
                        {"text": "Бүгін", "start": 0.0, "end": 0.5, "lang": "kk"},
                        {"text": "kubernetes", "start": 0.6, "end": 1.2, "lang": "en"},
                    ],
                }
                for i in range(10)
            ],
        ],
        ("Vikhrmodels/ToneBooks", "default", "train"): [
            {
                "audio": {"bytes": wav_2s},
                "text": "Привет из аудиокниги.",
                "text_description": "neutral",
                "voice_name": "ru_narrator_1",
            }
        ],
        ("Vikhrmodels/ToneBooks", "default", "validation"): [
            {
                "audio": {"bytes": wav_2s},
                "text": "Валидационный отрывок.",
                "text_description": "calm",
                "voice_name": "ru_val_only_narrator",
            }
        ],
        ("espnet/yodas-granary", "Russian", "asr_only"): [
            {
                "utt_id": "ru_utt_001",
                "audio": {"bytes": wav_2s},
                "duration": 2.0,
                "lang": "ru",
                "task": "asr",
                "text": "Привет, Казахстан! Как дела?",
                "translation_en": "Hello, Kazakhstan! How are you?",
                "original_audio_id": "yt_ru_vid_01",
                "original_audio_offset": 12.5,
            }
        ],
        ("espnet/yodas-granary", "English", "asr_only"): [
            {
                "utt_id": "en_utt_001",
                "audio": {"bytes": wav_2s},
                "duration": 2.0,
                "lang": "en",
                "task": "asr",
                "text": "Hello, world! Ready to deploy?",
                "translation_en": "Hello, world! Ready to deploy?",
                "original_audio_id": "yt_en_vid_01",
                "original_audio_offset": 4.25,
            }
        ],
        ("edinburghcstr/ami", "ihm", "train"): [
            {
                "audio": {"bytes": wav_2s},
                "text": "Let us review the api design.",
                "speaker_id": "AMI_SPK_01",
                "meeting_id": "EN2001a",
                "audio_id": "ami_tr_1",
            }
        ],
        ("edinburghcstr/ami", "ihm", "validation"): [
            {
                "audio": {"bytes": wav_2s},
                "text": "Validation meeting sentence.",
                "speaker_id": "AMI_SPK_VAL",
                "meeting_id": "EN2002a",
                "audio_id": "ami_val_1",
            }
        ],
        ("openslr/librispeech_asr", "clean", "train.100"): [
            {
                "id": "ls_100_1",
                "audio": {"bytes": wav_2s},
                "text": "Chapter one begins now.",
                "speaker_id": 103,
                "chapter_id": 1240,
            }
        ],
        ("openslr/librispeech_asr", "clean", "train.360"): [
            {
                "id": "ls_360_1",
                "audio": {"bytes": wav_2s},
                "text": "Chapter two continues.",
                "speaker_id": 204,
                "chapter_id": 5500,
            }
        ],
        ("openslr/librispeech_asr", "clean", "validation"): [
            {
                "id": "ls_val_1",
                "audio": {"bytes": wav_2s},
                "text": "LibriSpeech validation line.",
                "speaker_id": 999,
                "chapter_id": 8800,
            }
        ],
    }

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        return fixtures[(repo_id, config, split)]

    out_dir = tmp_path / "clean_train"
    summary = prepare_clean_train_corpus(
        out_dir,
        CLEAN_MIX_YAML,
        min_duration_s=0.5,
        max_duration_s=28.0,
        val_ratio=0.3,
        normalize_canon_b=True,
        dataset_loader=mock_loader,
    )

    assert summary.policy_mode == "commercial_clean"
    assert len(summary.sources) == 6
    assert {s.slug for s in summary.sources} == {
        "kazakh_speech_mfa_punctuation",
        "yodas_granary_ru",
        "tonebooks",
        "yodas_granary_en",
        "librispeech_asr",
        "ami",
    }
    assert len(summary.skipped_sources) > 0
    assert Path(summary.summary_path).is_file()

    kk_stats = next(s for s in summary.sources if s.slug == "kazakh_speech_mfa_punctuation")
    assert kk_stats.dropped_duration == 2
    assert kk_stats.dropped_empty_text == 1
    assert kk_stats.train_entries + kk_stats.val_entries == 10
    assert kk_stats.train_entries > 0
    assert kk_stats.val_entries > 0

    kk_wavs = list((out_dir / "wavs" / "kazakh_speech_mfa_punctuation").rglob("*.wav"))
    assert len(kk_wavs) == 10

    kk_train = list(
        read_manifest_jsonl(
            out_dir / "kazakh_speech_mfa_punctuation_train.jsonl",
            allowed_root=out_dir,
        )
    )
    assert all("Kubernetes" in e.text and "most-ы" in e.text for e in kk_train)
    assert all(len(e.words) == 2 for e in kk_train)

    tb_train = list(read_manifest_jsonl(out_dir / "tonebooks_train.jsonl", allowed_root=out_dir))
    tb_val = list(read_manifest_jsonl(out_dir / "tonebooks_val.jsonl", allowed_root=out_dir))
    assert len(tb_train) == 1 and tb_train[0].speakers == ("ru_narrator_1",)
    assert len(tb_val) == 1 and tb_val[0].speakers == ("ru_val_only_narrator",)

    ami_train = list(read_manifest_jsonl(out_dir / "ami_train.jsonl", allowed_root=out_dir))
    ami_val = list(read_manifest_jsonl(out_dir / "ami_val.jsonl", allowed_root=out_dir))
    assert len(ami_train) == 1 and ami_train[0].speakers == ("AMI_SPK_01",)
    assert "API" in ami_train[0].text
    assert len(ami_val) == 1 and ami_val[0].speakers == ("AMI_SPK_VAL",)

    ls_train = list(
        read_manifest_jsonl(out_dir / "librispeech_asr_train.jsonl", allowed_root=out_dir)
    )
    ls_val = list(read_manifest_jsonl(out_dir / "librispeech_asr_val.jsonl", allowed_root=out_dir))
    assert len(ls_train) == 2
    assert {e.speakers[0] for e in ls_train} == {"103", "204"}
    assert len(ls_val) == 1 and ls_val[0].speakers == ("999",)

    train_spks = (out_dir / "train_speakers.txt").read_text(encoding="utf-8").splitlines()
    assert train_spks == ["103", "204", "AMI_SPK_01", "ru_narrator_1"]

    combined_train = list(read_manifest_jsonl(out_dir / "train.jsonl", allowed_root=out_dir))
    combined_val = list(read_manifest_jsonl(out_dir / "val.jsonl", allowed_root=out_dir))
    assert len(combined_train) == summary.total_train_entries
    assert len(combined_val) == summary.total_val_entries
    for entry in combined_train + combined_val:
        assert (out_dir / entry.audio_path).is_file()

    out_dir_repeat = tmp_path / "clean_train_repeat"
    prepare_clean_train_corpus(
        out_dir_repeat,
        CLEAN_MIX_YAML,
        sources=("govnejri/kazakh_speech_mfa_punctuation",),
        val_ratio=0.3,
        dataset_loader=mock_loader,
    )
    kk_train_repeat = list(
        read_manifest_jsonl(
            out_dir_repeat / "kazakh_speech_mfa_punctuation_train.jsonl",
            allowed_root=out_dir_repeat,
        )
    )
    assert [e.id for e in kk_train_repeat] == [e.id for e in kk_train]


def test_prepare_clean_train_corpus_train_cap_does_not_starve_native_validation(
    tmp_path: Path,
) -> None:
    """Regression: train max_hours/max_samples cap never starves native validation splits."""
    wav_10s = _make_wav_bytes(10.0)
    fixtures: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {
        ("Vikhrmodels/ToneBooks", "default", "train"): [
            {"audio": {"bytes": wav_10s}, "text": f"Train line {i}", "voice_name": f"tr_{i}"}
            for i in range(5)
        ],
        ("Vikhrmodels/ToneBooks", "default", "validation"): [
            {"audio": {"bytes": wav_10s}, "text": f"Val line {i}", "voice_name": f"val_{i}"}
            for i in range(3)
        ],
    }

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        return fixtures[(repo_id, config, split)]

    # 1. Train capped at 15s (2 clips = 20s) while native validation stays completely populated!
    summary = prepare_clean_train_corpus(
        tmp_path / "capped_with_val",
        CLEAN_MIX_YAML,
        sources=("Vikhrmodels/ToneBooks",),
        max_hours_per_source=15.0 / 3600.0,
        dataset_loader=mock_loader,
    )
    st = summary.sources[0]
    assert st.capped_early is True
    assert st.train_entries == 2
    assert st.train_duration_s == 20.0
    assert st.val_entries == 3
    assert st.val_duration_s == 30.0

    # 2. Independent validation cap via max_val_samples_per_source=1.
    summary_val_cap = prepare_clean_train_corpus(
        tmp_path / "capped_val",
        CLEAN_MIX_YAML,
        sources=("Vikhrmodels/ToneBooks",),
        max_samples_per_source=2,
        max_val_samples_per_source=1,
        dataset_loader=mock_loader,
    )
    st2 = summary_val_cap.sources[0]
    assert st2.train_entries == 2
    assert st2.val_entries == 1


def test_prepare_clean_train_corpus_max_hours_cap_and_raw_text_mode(tmp_path: Path) -> None:
    wav_10s = _make_wav_bytes(10.0)
    rows = [
        {"audio": {"bytes": wav_10s}, "text": f"mostы raw line {i}", "duration": 10.0}
        for i in range(6)
    ]

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        return rows

    summary = prepare_clean_train_corpus(
        tmp_path / "capped",
        CLEAN_MIX_YAML,
        sources=("govnejri/kazakh_speech_mfa_punctuation",),
        max_hours_per_source=25.0 / 3600.0,
        val_ratio=0.0,
        normalize_canon_b=False,
        dataset_loader=mock_loader,
    )

    assert len(summary.sources) == 1
    st = summary.sources[0]
    assert st.capped_early is True
    assert st.train_entries == 3
    assert st.train_duration_s == 30.0

    train_entries = list(
        read_manifest_jsonl(tmp_path / "capped" / "train.jsonl", allowed_root=tmp_path / "capped")
    )
    assert len(train_entries) == 3
    assert train_entries[0].text == "mostы raw line 0"


# ---------------------------------------------------------------------------
# v0.3.0 Punctuated YODAS-Granary RU/EN, hf:// URI, Parquet & Clean Mix Tests
# ---------------------------------------------------------------------------


def test_yodas_granary_ru_en_punctuated_ingest_and_group_disjoint_split(
    tmp_path: Path,
) -> None:
    """Verify RU/EN yodas-granary punctuation, utt_id, video_id, offset, & video-disjoint splits."""
    assert "espnet/yodas-granary:ru" in CLEAN_TRAIN_SPECS
    assert "espnet/yodas-granary:en" in CLEAN_TRAIN_SPECS

    wav_2s = _make_wav_bytes(2.0)

    # 20 distinct videos x 3 utterances each = 60 rows per language.
    # All 3 chunks sharing an original_audio_id MUST stay in the same split (train OR val).
    ru_rows: list[dict[str, Any]] = []
    for vid_idx in range(20):
        vid = f"yt_ru_video_{vid_idx:03d}"
        for chunk_idx in range(3):
            ru_rows.append(
                {
                    "utt_id": f"ru_{vid_idx:03d}_seg_{chunk_idx}",
                    "audio": {"bytes": wav_2s},
                    "duration": 2.0,
                    "lang": "ru",
                    "task": "asr",
                    "text": f"Привет, мир! Сегмент {chunk_idx} — проверка.",
                    "translation_en": f"Hello, world! Segment {chunk_idx} check.",
                    "original_audio_id": vid,
                    "original_audio_offset": round(chunk_idx * 15.5, 2),
                }
            )
    # Row with missing original_audio_id falls back cleanly to utt_id hashing.
    ru_rows.append(
        {
            "utt_id": "ru_orphan_utt_999",
            "audio": {"bytes": wav_2s},
            "duration": 2.0,
            "lang": "ru",
            "task": "asr",
            "text": "Автономная фраза без video_id?",
            "translation_en": "Standalone phrase without video_id?",
            "original_audio_id": None,
            "original_audio_offset": 0.0,
        }
    )

    en_rows: list[dict[str, Any]] = []
    for vid_idx in range(20):
        vid = f"yt_en_video_{vid_idx:03d}"
        for chunk_idx in range(3):
            en_rows.append(
                {
                    "utt_id": f"en_{vid_idx:03d}_seg_{chunk_idx}",
                    "audio": {"bytes": wav_2s},
                    "duration": 2.0,
                    "lang": "en",
                    "task": "asr",
                    "text": f"Good morning, team! Check api chunk {chunk_idx}?",
                    "translation_en": f"Good morning, team! Check api chunk {chunk_idx}?",
                    "original_audio_id": vid,
                    "original_audio_offset": round(chunk_idx * 12.25, 2),
                }
            )

    seen_calls: list[tuple[str, str | None, str]] = []

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        seen_calls.append((repo_id, config, split))
        if (repo_id, config, split) == ("espnet/yodas-granary", "Russian", "asr_only"):
            return ru_rows
        if (repo_id, config, split) == ("espnet/yodas-granary", "English", "asr_only"):
            return en_rows
        raise AssertionError(f"Unexpected loader call: {(repo_id, config, split)}")

    out_dir = tmp_path / "yodas_both"
    summary = prepare_clean_train_corpus(
        out_dir,
        CLEAN_MIX_YAML,
        sources=("espnet/yodas-granary:ru", "espnet/yodas-granary:en"),
        val_ratio=0.30,
        normalize_canon_b=True,
        dataset_loader=mock_loader,
    )

    assert seen_calls == [
        ("espnet/yodas-granary", "Russian", "asr_only"),
        ("espnet/yodas-granary", "English", "asr_only"),
    ]
    assert [(s.slug, s.language, s.dataset) for s in summary.sources] == [
        ("yodas_granary_ru", "ru", "espnet/yodas-granary"),
        ("yodas_granary_en", "en", "espnet/yodas-granary"),
    ]

    for slug, lang, expected_punct in (
        ("yodas_granary_ru", "ru", "Привет, мир!"),
        ("yodas_granary_en", "en", "Good morning, team!"),
    ):
        tr_entries = list(
            read_manifest_jsonl(out_dir / f"{slug}_train.jsonl", allowed_root=out_dir)
        )
        va_entries = list(read_manifest_jsonl(out_dir / f"{slug}_val.jsonl", allowed_root=out_dir))
        assert len(tr_entries) > 0
        assert len(va_entries) > 0

        tr_vids = {e.video_id for e in tr_entries if e.video_id is not None}
        va_vids = {e.video_id for e in va_entries if e.video_id is not None}
        assert tr_vids and va_vids
        # Core group-disjoint invariant: ZERO original_audio_id overlap between train & val!
        assert tr_vids.isdisjoint(va_vids)

        # Every video keeps all 3 of its utterances together in the exact same split.
        for vid in tr_vids:
            assert sum(1 for e in tr_entries if e.video_id == vid) == 3
        for vid in va_vids:
            assert sum(1 for e in va_entries if e.video_id == vid) == 3

        for entry in tr_entries + va_entries:
            assert entry.dataset == "espnet/yodas-granary"
            assert entry.language == lang
            assert entry.audio_offset_s == 0.0
            assert "original_audio_offset" in entry.metadata
            assert entry.metadata["source_split"] == "asr_only"
            if entry.id != "ru_orphan_utt_999":
                assert entry.id.startswith(f"{lang}_")
                assert expected_punct in entry.text
                assert entry.video_id is not None
                assert entry.metadata["original_audio_id"] == entry.video_id
            else:
                assert entry.video_id is None
                assert entry.text == "Автономная фраза без video_id?"


def test_yodas_granary_bare_id_subset_resolution_and_fail_closed_auth(tmp_path: Path) -> None:
    """Verify bare 'espnet/yodas-granary' resolves mix subsets, defaults to RU, & fails closed."""
    wav_2s = _make_wav_bytes(2.0)

    def single_row(lang: str) -> list[dict[str, Any]]:
        return [
            {
                "utt_id": f"{lang}_single_1",
                "audio": {"bytes": wav_2s},
                "duration": 2.0,
                "lang": lang,
                "task": "asr",
                "text": "Привет!" if lang == "ru" else "Hello!",
                "original_audio_id": f"vid_{lang}_1",
                "original_audio_offset": 1.0,
            }
        ]

    # 1. Mix YAML with bare `id: espnet/yodas-granary` (no subset) defaults to Russian.
    bare_mix = tmp_path / "bare_yodas.yaml"
    bare_mix.write_text(
        "policy_mode: commercial_clean\n"
        "datasets:\n"
        "  - id: espnet/yodas-granary\n"
        "    role: train\n"
        "    weight: 1.0\n",
        encoding="utf-8",
    )
    calls_bare: list[tuple[str, str | None, str]] = []

    def loader_bare(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        calls_bare.append((repo_id, config, split))
        return single_row("ru")

    res_bare = prepare_clean_train_corpus(
        tmp_path / "out_bare",
        bare_mix,
        sources=("espnet/yodas-granary",),
        val_ratio=0.0,
        dataset_loader=loader_bare,
    )
    assert calls_bare == [("espnet/yodas-granary", "Russian", "asr_only")]
    assert [s.slug for s in res_bare.sources] == ["yodas_granary_ru"]

    # 2. Mix YAML with `subset: English` only -> bare "espnet/yodas-granary" resolves to English,
    #    while explicitly requesting ":ru" fails closed because only English is authorized!
    en_only_mix = tmp_path / "en_only_yodas.yaml"
    en_only_mix.write_text(
        "policy_mode: commercial_clean\n"
        "datasets:\n"
        "  - id: espnet/yodas-granary\n"
        "    role: train\n"
        "    subset: English\n"
        "    lang: en\n"
        "    weight: 1.0\n",
        encoding="utf-8",
    )
    calls_en: list[tuple[str, str | None, str]] = []

    def loader_en(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        calls_en.append((repo_id, config, split))
        return single_row("en")

    res_en = prepare_clean_train_corpus(
        tmp_path / "out_en_only",
        en_only_mix,
        sources=("espnet/yodas-granary",),
        val_ratio=0.0,
        dataset_loader=loader_en,
    )
    assert calls_en == [("espnet/yodas-granary", "English", "asr_only")]
    assert [s.slug for s in res_en.sources] == ["yodas_granary_en"]

    with pytest.raises(ValueError, match="not authorized as a role='train' dataset"):
        prepare_clean_train_corpus(
            tmp_path / "out_ru_blocked",
            en_only_mix,
            sources=("espnet/yodas-granary:ru",),
            dataset_loader=loader_en,
        )

    # 3. Bare "espnet/yodas-granary" against CLEAN_MIX_YAML resolves BOTH RU & EN subsets.
    calls_both: list[tuple[str, str | None, str]] = []

    def loader_both(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        calls_both.append((repo_id, config, split))
        return single_row("ru" if config == "Russian" else "en")

    res_both = prepare_clean_train_corpus(
        tmp_path / "out_both_bare",
        CLEAN_MIX_YAML,
        sources=("espnet/yodas-granary",),
        val_ratio=0.0,
        dataset_loader=loader_both,
    )
    assert calls_both == [
        ("espnet/yodas-granary", "Russian", "asr_only"),
        ("espnet/yodas-granary", "English", "asr_only"),
    ]
    assert [s.slug for s in res_both.sources] == ["yodas_granary_ru", "yodas_granary_en"]

    # 4. Qualified RED source (e.g. InflexionLab/Aralas:ru) is still blocked by Clean-Room Gate.
    with pytest.raises(ValueError, match="Clean-Room License Gate"):
        prepare_clean_train_corpus(
            tmp_path / "out_aralas_qual",
            CLEAN_MIX_YAML,
            sources=("InflexionLab/Aralas:ru",),
            dataset_loader=loader_en,
        )

    # 5. Hostile / malformed / multi-colon source qualifiers are rejected fail-closed.
    hostile_sources = (
        "espnet/yodas-granary:../../evil",
        "espnet/yodas-granary:../../evil:en",
        "espnet/yodas-granary:ru:en",
        "espnet/yodas-granary:",
        "espnet/yodas-granary:en\x00",
        "Vikhrmodels/ToneBooks:../../evil",
        "espnet/yodas-granary:sub/dir",
        "espnet/yodas-granary?foo=bar",
        "espnet/yodas-granary#frag",
        "espnet\\yodas-granary:ru",
        ":ru",
    )
    for bad_src in hostile_sources:
        with pytest.raises(ValueError):
            _split_source_qualifier(bad_src)
        with pytest.raises(ValueError):
            prepare_clean_train_corpus(
                tmp_path / "out_hostile_src",
                CLEAN_MIX_YAML,
                sources=(bad_src,),
                dataset_loader=loader_en,
            )

    # Valid scheme-prefixed source URLs are never mis-split on the scheme colon.
    assert _split_source_qualifier("https://huggingface.co/datasets/espnet/yodas-granary:ru") == (
        "https://huggingface.co/datasets/espnet/yodas-granary",
        "ru",
    )
    assert _split_source_qualifier("hf://datasets/espnet/yodas-granary") == (
        "hf://datasets/espnet/yodas-granary",
        None,
    )


def test_yodas_granary_hash_split_val_cap_no_deadlock_and_no_spill_to_train(
    tmp_path: Path,
) -> None:
    """Verify max_val_samples_per_source + val_ratio > 0 honors caps without deadlock or leak."""
    wav_2s = _make_wav_bytes(2.0)

    # 30 videos x 2 chunks = 60 rows; interleave val-hashed videos first so the val cap (4)
    # is reached well BEFORE the train cap (10), forcing subsequent val rows to be skipped.
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    expected_val_videos: set[str] = set()
    for vid_idx in range(30):
        vid = f"yt_cap_vid_{vid_idx:03d}"
        is_val_vid = _deterministic_val_split(f"espnet/yodas-granary:{vid}", 0.5)
        if is_val_vid:
            expected_val_videos.add(vid)
        bucket = val_rows if is_val_vid else train_rows
        for chunk_idx in range(2):
            bucket.append(
                {
                    "utt_id": f"ru_cap_{vid_idx:03d}_{chunk_idx}",
                    "audio": {"bytes": wav_2s},
                    "duration": 2.0,
                    "lang": "ru",
                    "task": "asr",
                    "text": f"Кап тест {vid_idx}, сегмент {chunk_idx}.",
                    "original_audio_id": vid,
                    "original_audio_offset": float(chunk_idx * 5.0),
                }
            )
    assert len(expected_val_videos) >= 8  # enough val rows to exceed max_val_samples_per_source=4
    assert len(train_rows) >= 12
    # Stream 10 val rows first (exceeding max_val_samples_per_source=4), then train + more val rows.
    rows: list[dict[str, Any]] = val_rows[:10] + train_rows[:6] + val_rows[10:] + train_rows[6:]

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        assert (repo_id, config, split) == ("espnet/yodas-granary", "Russian", "asr_only")
        return rows

    out_dir = tmp_path / "yodas_val_cap"
    summary = prepare_clean_train_corpus(
        out_dir,
        CLEAN_MIX_YAML,
        sources=("espnet/yodas-granary:ru",),
        val_ratio=0.5,
        max_samples_per_source=10,
        max_val_samples_per_source=4,
        dataset_loader=mock_loader,
    )

    assert len(summary.sources) == 1
    st = summary.sources[0]
    assert st.capped_early is True
    assert st.train_entries == 10
    assert st.val_entries == 4

    tr_entries = list(
        read_manifest_jsonl(out_dir / "yodas_granary_ru_train.jsonl", allowed_root=out_dir)
    )
    va_entries = list(
        read_manifest_jsonl(out_dir / "yodas_granary_ru_val.jsonl", allowed_root=out_dir)
    )
    tr_vids = {e.video_id for e in tr_entries if e.video_id is not None}
    va_vids = {e.video_id for e in va_entries if e.video_id is not None}

    assert tr_vids.isdisjoint(va_vids)
    # Capped val videos MUST NEVER spill over into train!
    assert tr_vids.isdisjoint(expected_val_videos)
    assert va_vids.issubset(expected_val_videos)


def test_read_hf_uri_bytes_and_write_pcm16_wav_with_mocked_hf_filesystem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hf://datasets/ URI streaming, traversal/encoding hardening, & bounded reads."""
    assert MAX_HF_AUDIO_BYTES == 128 * 1024 * 1024
    wav_1s = _make_wav_bytes(1.0, sample_rate_hz=16_000, channels=1)
    opened_uris: list[tuple[str, str]] = []
    read_sizes: list[int | None] = []

    class TrackingBytesIO:
        def __init__(self, payload: bytes) -> None:
            self._buf = io.BytesIO(payload)

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self._buf.read(size)

        def __enter__(self) -> TrackingBytesIO:
            return self

        def __exit__(self, *args: object) -> None:
            self._buf.close()

    class FakeHfFileSystem:
        def open(self, uri: str, mode: str = "rb") -> TrackingBytesIO:
            opened_uris.append((uri, mode))
            if uri == "hf://datasets/org/repo/empty.wav":
                return TrackingBytesIO(b"")
            if uri == "hf://datasets/org/repo/oversized.wav":
                return TrackingBytesIO(b"X" * 2048)
            return TrackingBytesIO(wav_1s)

    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub.HfFileSystem = FakeHfFileSystem  # type: ignore[attr-defined]

    real_import = importlib.import_module

    def patched_import(name: str, package: str | None = None) -> Any:
        if name == "huggingface_hub":
            return fake_hf_hub
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", patched_import)

    # 1. Direct _read_hf_uri_bytes succeeds on clean hf://datasets/ URI with bounded read.
    uri = "hf://datasets/org/repo/a.wav"
    assert _read_hf_uri_bytes(uri) == wav_1s
    assert opened_uris == [(uri, "rb")]
    assert read_sizes == [MAX_HF_AUDIO_BYTES + 1]

    # 2. write_pcm16_wav with {"bytes": None, "path": "hf://..."} decodes & writes valid WAV.
    out_wav = tmp_path / "from_hf_uri.wav"
    written = write_pcm16_wav({"bytes": None, "path": uri}, out_wav)
    assert written.path == out_wav
    assert written.sample_rate_hz == 16_000
    assert abs(written.duration_s - 1.0) < 1e-3
    assert _read_wav_header(out_wav) == (1, 2, 16_000, 16_000)

    # 3. Empty payload from HF URI raises ValueError.
    with pytest.raises(ValueError, match="Empty audio payload"):
        _read_hf_uri_bytes("hf://datasets/org/repo/empty.wav")

    # 4. Oversized payload is rejected via bounded read(max_bytes + 1).
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        _read_hf_uri_bytes("hf://datasets/org/repo/oversized.wav", max_bytes=1024)
    assert read_sizes[-1] == 1025

    # 5. Unsafe traversal, percent-encoded traversal/nulls, non-dataset URIs, empty/dot segments,
    #    query/fragment, whitespace, and excessive percent-encoding fail BEFORE HfFileSystem.
    opens_before_hostile = len(opened_uris)
    for unsafe_uri in (
        "hf://../evil.wav",
        "hf://datasets/org/../secret.wav",
        "hf://datasets/org/repo/%2e%2e/secret.wav",
        "hf://datasets/org/repo/%252e%252e/secret.wav",
        "hf://datasets/org/repo/%25252525252e/a.wav",
        "hf://datasets/org/repo/a%00.wav",
        "hf://datasets/org/repo/a%5c.wav",
        "hf://datasets/org/repo/a.wav?rev=main",
        "hf://datasets/org/repo/a.wav#frag",
        "hf://spaces/org/app/a.wav",
        "hf://models/org/model/a.wav",
        "hf://datasets/",
        "hf://datasets/onlyone",
        "hf://datasets/org//a.wav",
        "hf://datasets/org/./a.wav",
        " hf://datasets/org/repo/a.wav",
        "hf://datasets/org\\repo/a.wav",
        "hf://datasets/org/repo/a\x00.wav",
        "https://huggingface.co/datasets/org/repo/a.wav",
    ):
        with pytest.raises(ValueError, match="Unsafe or unsupported HF URI|Excessive percent"):
            _read_hf_uri_bytes(unsafe_uri)
    assert len(opened_uris) == opens_before_hostile


def test_load_parquet_branch_data_dir_fallback() -> None:
    """Verify _load_parquet_branch retries with data_dir on BuilderConfig not found."""
    pb_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_load_builder_fallback(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        pb_calls.append((args, dict(kwargs)))
        if len(args) == 2 and args[1] == "kk_kz":
            raise ValueError("BuilderConfig 'kk_kz' not found. Available: ['default']")
        return [{"id": "kk_1"}]

    pb_res = _load_parquet_branch(
        fake_load_builder_fallback,
        FLEURS_REPO_ID,
        "kk_kz",
        kwargs={"split": "test", "streaming": True},
    )
    assert pb_res == [{"id": "kk_1"}]
    assert len(pb_calls) == 2
    assert pb_calls[0][0] == (FLEURS_REPO_ID, "kk_kz")
    assert pb_calls[0][1]["revision"] == "refs/convert/parquet"
    assert pb_calls[1][0] == (FLEURS_REPO_ID,)
    assert pb_calls[1][1]["revision"] == "refs/convert/parquet"
    assert pb_calls[1][1]["data_dir"] == "kk_kz"


@pytest.mark.parametrize(
    "trigger_exc",
    [
        ImportError("torchcodec is required to decode audio"),
        AttributeError("'str' object has no attribute 'get'"),
    ],
)
def test_default_hf_loader_auto_reloads_parquet_and_closes_iterators(
    trigger_exc: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify torchcodec/str.get auto-reload onto refs/convert/parquet and iterator.close()."""
    reload_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    closed_flags: list[str] = []

    class FailingDataset:
        column_names = ["audio", "text"]

        def cast_column(self, col: str, feature: Any) -> FailingDataset:
            return self

        def take(self, n: int) -> FailingDataset:
            return self

        def __iter__(self) -> Iterator[dict[str, Any]]:
            def _gen() -> Iterator[dict[str, Any]]:
                try:
                    raise trigger_exc
                    yield {}  # pragma: no cover
                finally:
                    closed_flags.append("primary_closed")

            return _gen()

    class ParquetDataset:
        column_names = ["audio", "text"]

        def cast_column(self, col: str, feature: Any) -> ParquetDataset:
            return self

        def take(self, n: int) -> ParquetDataset:
            return self

        def __iter__(self) -> Iterator[dict[str, Any]]:
            def _gen() -> Iterator[dict[str, Any]]:
                try:
                    yield {"id": "p1", "text": "Row 1"}
                    yield {"id": "p2", "text": "Row 2"}
                    yield {"id": "p3", "text": "Row 3"}
                finally:
                    closed_flags.append("parquet_closed")

            return _gen()

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.Audio = lambda *, decode=True: ("Audio", decode)  # type: ignore[attr-defined]
    fake_ds_mod.Value = lambda dtype: ("Value", dtype)  # type: ignore[attr-defined]

    def fake_load(*args: Any, **kwargs: Any) -> Any:
        reload_calls.append((args, dict(kwargs)))
        if kwargs.get("revision") == "refs/convert/parquet":
            return ParquetDataset()
        return FailingDataset()

    fake_ds_mod.load_dataset = fake_load  # type: ignore[attr-defined]

    real_import = importlib.import_module

    def patched_import(name: str, package: str | None = None) -> Any:
        if name == "datasets":
            return fake_ds_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", patched_import)

    # Take only 1 row then close early -> both primary & parquet iterators must close cleanly!
    gen = default_hf_dataset_loader(
        "espnet/yodas-granary",
        "Russian",
        "asr_only",
        include_audio=True,
    )
    first = next(gen)
    assert first == {"id": "p1", "text": "Row 1"}
    gen.close()

    assert len(reload_calls) == 2
    assert "revision" not in reload_calls[0][1]
    assert reload_calls[1][1]["revision"] == "refs/convert/parquet"
    assert "primary_closed" in closed_flags
    assert "parquet_closed" in closed_flags


def test_shipped_clean_mix_yaml_passes_license_gate_with_zero_violations() -> None:
    """Verify updated configs/data_mix_tier1_clean.yaml passes Clean-Room gate with 0 violations."""
    report = load_and_validate_mix_yaml(CLEAN_MIX_YAML)
    assert report.passed is True, report.violations
    assert report.violations == ()
    assert math.isclose(report.total_weight, 1.0, abs_tol=1e-4)
    assert report.synthetic_weight <= 0.20 + 1e-9
    # Both RU and EN espnet/yodas-granary entries are present in checked_datasets.
    assert report.checked_datasets.count("espnet/yodas-granary") == 2


# ---------------------------------------------------------------------------
# SOVA-RuDevices, kazakh-stt, open-stt-calls & Degraded Eval Tests
# ---------------------------------------------------------------------------


def test_sova_rudevices_and_kazakh_stt_clean_train_adapters(tmp_path: Path) -> None:
    assert SOVA_RUDEVICES_REPO_ID in CLEAN_TRAIN_SPECS
    assert KAZAKH_STT_REPO_ID in CLEAN_TRAIN_SPECS

    wav_2s = _make_wav_bytes(2.0)
    calls: list[tuple[str, str | None, str]] = []

    fixtures: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {
        (SOVA_RUDEVICES_REPO_ID, None, "train"): [
            {"audio": {"bytes": wav_2s}, "transcription": "алло здравствуйте оператор"},
            {"audio": {"bytes": wav_2s}, "transcription": "   "},  # empty dropped
        ],
        (SOVA_RUDEVICES_REPO_ID, None, "validation"): [
            {"audio": {"bytes": wav_2s}, "transcription": "проверьте пожалуйста баланс"},
        ],
        (KAZAKH_STT_REPO_ID, None, "train"): [
            {"audio": {"bytes": wav_2s}, "text": "сәлем қалың қалай"},
            {"audio": {"bytes": wav_2s}, "text": "", "sentence": "бүгін жаңбыр жауды"},
            {
                "audio": {"bytes": wav_2s},
                "text": None,
                "sentence": "  ",
                "transcription": "ертең кездесеміз",
            },
        ],
        (KAZAKH_STT_REPO_ID, None, "validation"): [
            {"audio": {"bytes": wav_2s}, "sentence": "телефон арқылы сөйлестік"},
        ],
    }

    def mock_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        assert include_audio is True
        calls.append((repo_id, config, split))
        return fixtures[(repo_id, config, split)]

    out_dir = tmp_path / "tier2_train"
    summary = prepare_clean_train_corpus(
        out_dir,
        TIER2_CLEAN_MIX_YAML,
        sources=(SOVA_RUDEVICES_REPO_ID, KAZAKH_STT_REPO_ID),
        dataset_loader=mock_loader,
    )

    assert calls == [
        (SOVA_RUDEVICES_REPO_ID, None, "train"),
        (SOVA_RUDEVICES_REPO_ID, None, "validation"),
        (KAZAKH_STT_REPO_ID, None, "train"),
        (KAZAKH_STT_REPO_ID, None, "validation"),
    ]
    assert [(s.slug, s.language, s.train_entries, s.val_entries) for s in summary.sources] == [
        ("sova_rudevices", "ru", 1, 1),
        ("kazakh_stt", "kk", 3, 1),
    ]

    kk_train = list(read_manifest_jsonl(out_dir / "kazakh_stt_train.jsonl", allowed_root=out_dir))
    assert [e.text for e in kk_train] == [
        "сәлем қалың қалай",
        "бүгін жаңбыр жауды",
        "ертең кездесеміз",
    ]
    ru_train = list(
        read_manifest_jsonl(out_dir / "sova_rudevices_train.jsonl", allowed_root=out_dir)
    )
    assert [e.text for e in ru_train] == ["алло здравствуйте оператор"]


def test_prepare_telephony_eval_suite_clean_and_segregated_rd_only(tmp_path: Path) -> None:
    wav_2s = _make_wav_bytes(2.0)
    wav_0_5s = _make_wav_bytes(0.5)
    wav_29s = _make_wav_bytes(29.0)
    samples_2s = [0.1 * math.sin(2.0 * math.pi * 440.0 * i / 16_000.0) for i in range(32_000)]

    sova_rows = [
        {"audio": {"bytes": wav_2s}, "transcription": "первая тестовая фраза"},
        {"audio": {"bytes": wav_0_5s}, "transcription": "слишком коротко"},
        {"audio": {"bytes": wav_29s}, "transcription": "слишком длинно"},
        {"audio": {"bytes": wav_2s}, "transcription": "   "},
        {"audio": {"bytes": b"RIFFbad"}, "transcription": "битое аудио"},
        {"audio": {"bytes": wav_2s}, "transcription": "вторая тестовая фраза"},
    ]
    call_rows = [
        {"audio": {"bytes": wav_2s}, "sentence": f"звонок номер {i}", "path": f"call_{i}.wav"}
        for i in range(6)
    ] + [
        {"audio": None, "array": samples_2s, "sentence": "звонок из массива", "path": "arr.wav"},
        {"audio": {"bytes": wav_0_5s}, "sentence": "короткий звонок", "path": "short.wav"},
        {"audio": {"bytes": wav_29s}, "sentence": "длинный звонок", "path": "long.wav"},
        {"audio": {"bytes": wav_2s}, "sentence": "", "path": "empty.wav"},
    ]

    clean_calls: list[str] = []

    def clean_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        clean_calls.append(repo_id)
        assert (repo_id, config, split) == (SOVA_RUDEVICES_REPO_ID, None, "test")
        return sova_rows

    # 1. Clean-only MUST NOT touch open-stt-calls or create rd_only/
    clean_out = tmp_path / "tel_clean_only"
    clean_summary = prepare_telephony_eval_suite(
        clean_out,
        include_rd_only_calls=False,
        max_samples=10,
        dataset_loader=clean_loader,
    )
    assert clean_calls == [SOVA_RUDEVICES_REPO_ID]
    assert clean_summary.rd_only_manifests == {}
    assert not (clean_out / "rd_only").exists()
    sova_manifest = Path(clean_summary.clean_manifests["sova_rudevices_test"])
    sova_entries = list(read_manifest_jsonl(sova_manifest, allowed_root=clean_out / "clean"))
    assert [e.text for e in sova_entries] == ["первая тестовая фраза", "вторая тестовая фраза"]

    # 2. With include_rd_only_calls=True -> strictly segregated & deterministic by seed
    def full_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        if repo_id == SOVA_RUDEVICES_REPO_ID:
            assert (config, split) == (None, "test")
            return sova_rows
        if repo_id == OPEN_STT_CALLS_REPO_ID:
            assert (config, split) == (None, "train")
            return call_rows
        raise AssertionError(f"Unexpected repo: {repo_id}")

    rd_out_a = tmp_path / "tel_rd_a"
    rd_out_b = tmp_path / "tel_rd_b"
    rd_sum_a = prepare_telephony_eval_suite(
        rd_out_a,
        include_rd_only_calls=True,
        max_samples=4,
        seed=99,
        dataset_loader=full_loader,
    )
    rd_sum_b = prepare_telephony_eval_suite(
        rd_out_b,
        include_rd_only_calls=True,
        max_samples=4,
        seed=99,
        dataset_loader=full_loader,
    )
    rd_manifest_a = Path(rd_sum_a.rd_only_manifests["open_stt_calls_eval"])
    rd_manifest_b = Path(rd_sum_b.rd_only_manifests["open_stt_calls_eval"])
    assert rd_manifest_a == rd_out_a / "rd_only" / "open_stt_calls" / "open_stt_calls_eval.jsonl"
    assert rd_manifest_a.is_file()

    entries_a = list(read_manifest_jsonl(rd_manifest_a, allowed_root=rd_manifest_a.parent))
    entries_b = list(read_manifest_jsonl(rd_manifest_b, allowed_root=rd_manifest_b.parent))
    assert len(entries_a) == 4
    assert [e.id for e in entries_a] == [e.id for e in entries_b]
    assert all(1.0 <= e.duration_s <= 28.0 for e in entries_a)
    assert all(e.dataset == OPEN_STT_CALLS_REPO_ID for e in entries_a)
    assert all(e.metadata.get("rd_only") is True for e in entries_a)

    # Disk hygiene: evicted reservoir WAVs and rejected WAVs must be removed.
    kept_wavs = {rd_manifest_a.parent / e.audio_path for e in entries_a}
    actual_wavs = set((rd_manifest_a.parent / "wavs").rglob("*.wav"))
    assert actual_wavs == kept_wavs


def test_build_degraded_telephony_manifest_preserves_metadata_and_blocks_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_dir = tmp_path / "clean_eval"
    src_wav = src_dir / "wavs" / "clip_1.wav"
    src_wav.parent.mkdir(parents=True, exist_ok=True)
    src_wav.write_bytes(_make_wav_bytes(1.5, sample_rate_hz=16_000))

    entry = AudioManifestEntry(
        id="fleurs_kk_001",
        audio_path="wavs/clip_1.wav",
        duration_s=1.5,
        text="Сәлем, бұл тест сөйлем!",
        sample_rate_hz=16_000,
        split="test",
        dataset=FLEURS_REPO_ID,
        language="kk",
        speakers=("spk_eval_1",),
        words=(
            WordSpan(text="Сәлем,", start=0.0, end=0.5, lang="kk", cs_active=False),
            WordSpan(text="бұл", start=0.5, end=0.8, lang="kk", cs_active=False),
            WordSpan(text="тест", start=0.8, end=1.1, lang="kk", cs_active=False),
            WordSpan(text="сөйлем!", start=1.1, end=1.5, lang="kk", cs_active=False),
        ),
    )
    src_manifest = src_dir / "fleurs_kk.jsonl"
    write_manifest_jsonl([entry], src_manifest, allowed_root=src_dir)

    out_manifest = tmp_path / "degraded_eval" / "fleurs_kk_8k.jsonl"
    degrade_calls: list[tuple[int, int]] = []

    def fake_degrade(samples: Any, sr: int) -> list[float]:
        degrade_calls.append((len(samples), sr))
        # Halve amplitude and trim 10 samples to exercise safe WordSpan clamping.
        return [float(x) * 0.5 for x in list(samples)[:-10]]

    summary = build_degraded_telephony_manifest(
        src_manifest,
        out_manifest,
        audio_root=src_dir,
        degrade_fn=fake_degrade,
        dataset_tag="quraq/telephony_8k_eval",
    )
    assert degrade_calls == [(24_000, 16_000)]
    assert summary["written_entries"] == 1
    assert summary["total_entries"] == 1
    assert summary["dataset_tag"] == "quraq/telephony_8k_eval"

    loaded = list(read_manifest_jsonl(out_manifest, allowed_root=out_manifest.parent))
    assert len(loaded) == 1
    deg = loaded[0]
    assert deg.id == entry.id
    assert deg.text == entry.text
    assert deg.speakers == entry.speakers
    assert deg.language == entry.language
    assert [w.text for w in deg.words] == [w.text for w in entry.words]
    assert deg.dataset == FLEURS_REPO_ID
    assert deg.metadata["degraded_dataset_tag"] == "quraq/telephony_8k_eval"
    assert deg.metadata["degraded_telephony"] is True
    assert deg.metadata["source_dataset"] == FLEURS_REPO_ID
    out_wav = out_manifest.parent / deg.audio_path
    assert out_wav.is_file()
    assert _read_wav_header(out_wav)[:3] == (1, 2, 16_000)

    # Empty or non-finite output from degrade_fn must fail closed.
    with pytest.raises(ValueError, match="empty"):
        build_degraded_telephony_manifest(
            src_manifest,
            tmp_path / "bad_empty" / "out.jsonl",
            audio_root=src_dir,
            degrade_fn=lambda _s, _sr: [],
        )
    with pytest.raises(ValueError, match="non-finite"):
        build_degraded_telephony_manifest(
            src_manifest,
            tmp_path / "bad_nan" / "out.jsonl",
            audio_root=src_dir,
            degrade_fn=lambda _s, _sr: [0.0, float("nan")],
        )

    # Symlink rejection (cross-platform monkeypatch without Windows symlink privilege).
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self == src_manifest:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="symlink"):
        build_degraded_telephony_manifest(
            src_manifest,
            tmp_path / "sym_out" / "out.jsonl",
            audio_root=src_dir,
            degrade_fn=fake_degrade,
        )


def test_shipped_tier2_clean_mix_yaml_passes_license_gate_with_zero_violations() -> None:
    report = load_and_validate_mix_yaml(TIER2_CLEAN_MIX_YAML)
    assert report.passed is True, report.violations
    assert report.violations == ()
    assert math.isclose(report.total_weight, 1.0, abs_tol=1e-4)
    assert report.synthetic_weight <= 0.20 + 1e-9
    assert KAZAKH_STT_REPO_ID in report.checked_datasets
    assert SOVA_RUDEVICES_REPO_ID in report.checked_datasets
    assert "quraq/long_form_stitch_tier2" in report.checked_datasets
    assert ARALAS_REPO_ID not in report.checked_datasets
    assert OPEN_STT_CALLS_REPO_ID not in report.checked_datasets


def test_build_degraded_telephony_slicing_provenance_numpy_and_abs_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build a 4.0 s WAV with distinct amplitude halves (0.2 on [0, 2s), 0.6 on [2s, 4s)).
    sr = 16_000
    pcm = array.array("h")
    for i in range(4 * sr):
        amp = 0.2 if i < 2 * sr else 0.6
        val = int(round(amp * 32767.0 * math.sin(2.0 * math.pi * 440.0 * i / sr)))
        pcm.append(val)
    if array.array("h", [1]).tobytes() != b"\x01\x00":
        pcm.byteswap()
    src_dir = tmp_path / "src_slice"
    sub_dir = src_dir / "nested" / "wavs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    long_wav = sub_dir / "long_4s.wav"
    with wave.open(str(long_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    entries = [
        # Case 1: audio_offset_s == 0.0 on a longer 4.0 s WAV (must slice to 1.5 s = 24,000!)
        AudioManifestEntry(
            id="aralas_zero_off",
            audio_path="nested/wavs/long_4s.wav",
            audio_offset_s=0.0,
            duration_s=1.5,
            text="Первая часть.",
            sample_rate_hz=sr,
            split="test",
            dataset=ARALAS_REPO_ID,
            language="cs",
        ),
        # Case 2: audio_offset_s == 2.0 on 4.0 s WAV (must receive the louder second half!)
        AudioManifestEntry(
            id="calls_offset_2s",
            audio_path="nested/wavs/long_4s.wav",
            audio_offset_s=2.0,
            duration_s=1.5,
            text="Вторая часть.",
            sample_rate_hz=sr,
            split="test",
            dataset=OPEN_STT_CALLS_REPO_ID,
            language="ru",
        ),
    ]
    src_manifest = src_dir / "mixed_rd.jsonl"
    write_manifest_jsonl(entries, src_manifest, allowed_root=src_dir)

    seen_peaks: dict[str, float] = {}
    seen_lengths: list[int] = []
    np_mod = None
    try:
        np_mod = importlib.import_module("numpy")
    except ImportError:
        np_mod = None

    def degrade_with_optional_numpy(samples: Any, rate: int) -> Any:
        assert rate == sr
        seen_lengths.append(len(samples))
        peak = max(abs(float(x)) for x in samples)
        seen_peaks[str(len(seen_peaks))] = peak
        if np_mod is not None:
            return np_mod.asarray(samples, dtype=np_mod.float32) * 0.5
        return [float(x) * 0.5 for x in samples]

    out_manifest = tmp_path / "out_slice" / "degraded.jsonl"
    build_degraded_telephony_manifest(
        src_manifest,
        out_manifest,
        audio_root=src_dir,
        degrade_fn=degrade_with_optional_numpy,
        dataset_tag="quraq/telephony_8k_eval",
    )
    assert seen_lengths == [24_000, 24_000]
    assert seen_peaks["0"] < 0.30
    assert seen_peaks["1"] > 0.50

    loaded = list(read_manifest_jsonl(out_manifest, allowed_root=out_manifest.parent))
    # RED / Aralas / open-stt-calls provenance MUST be preserved on entry.dataset!
    assert [e.dataset for e in loaded] == [ARALAS_REPO_ID, OPEN_STT_CALLS_REPO_ID]
    assert all(e.metadata["degraded_dataset_tag"] == "quraq/telephony_8k_eval" for e in loaded)
    assert loaded[0].metadata["source_dataset"] == ARALAS_REPO_ID
    assert loaded[1].metadata["source_dataset"] == OPEN_STT_CALLS_REPO_ID

    # Absolute entry.audio_path with symlinked ancestor subdir MUST be rejected before resolve().
    abs_entry = AudioManifestEntry(
        id="abs_sym",
        audio_path=str(long_wav),
        duration_s=1.0,
        text="Тест.",
        sample_rate_hz=sr,
        split="test",
        dataset=FLEURS_REPO_ID,
    )
    abs_manifest = src_dir / "abs.jsonl"
    write_manifest_jsonl([abs_entry], abs_manifest, allowed_root=src_dir)
    orig_is_symlink = Path.is_symlink

    def fake_dir_symlink(self: Path) -> bool:
        if self == sub_dir:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_dir_symlink)
    with pytest.raises(ValueError, match="symlink"):
        build_degraded_telephony_manifest(
            abs_manifest,
            tmp_path / "out_abs_sym" / "degraded.jsonl",
            audio_root=src_dir,
            degrade_fn=lambda s, _sr: s,
        )


def test_prepare_telephony_eval_closes_iterators_and_uniform_reservoir_with_invalid_rows(
    tmp_path: Path,
) -> None:
    wav_2s = _make_wav_bytes(2.0)
    samples_2s = [0.1] * 32_000
    closed: list[str] = []
    writer_calls = 0

    def counting_writer(
        audio_payload: Any,
        dest_path: Path,
        *,
        target_sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ,
    ) -> WrittenAudio:
        nonlocal writer_calls
        writer_calls += 1
        return write_pcm16_wav(
            audio_payload,
            dest_path,
            target_sample_rate_hz=target_sample_rate_hz,
        )

    def make_gen(label: str, items: list[dict[str, Any]], *, fail_after: int | None = None) -> Any:
        try:
            for i, item in enumerate(items):
                if fail_after is not None and i >= fail_after:
                    raise RuntimeError("stream reset")
                yield item
        finally:
            closed.append(label)

    # 1. Early break on sova_rudevices AND exception on open-stt-calls both close iterators.
    sova_items = [{"audio": {"bytes": wav_2s}, "transcription": f"фраза {i}"} for i in range(5)]
    call_items = [
        {"audio": {"bytes": wav_2s}, "sentence": f"звонок {i}", "path": f"c_{i}.wav"}
        for i in range(3)
    ]

    def failing_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        if repo_id == SOVA_RUDEVICES_REPO_ID:
            return make_gen("sova", sova_items)
        return make_gen("calls", call_items, fail_after=1)

    with pytest.raises(RuntimeError, match="stream reset"):
        prepare_telephony_eval_suite(
            tmp_path / "close_err",
            include_rd_only_calls=True,
            max_samples=2,
            dataset_loader=failing_loader,
        )
    assert closed == ["sova", "calls"]

    # 2. Metadata duration pre-filter skips writer, empty audio dict falls back to row['array'],
    #    and corrupt/out-of-duration rows do not enter the reservoir sample count.
    mixed_calls = [
        # Filtered by metadata duration BEFORE calling writer!
        {"audio": {"bytes": wav_2s}, "duration": 0.2, "sentence": "короткий мета"},
        {"audio": {"bytes": wav_2s}, "duration": 35.0, "sentence": "длинный мета"},
        # Empty audio mapping falls back to row['array']!
        {
            "audio": {"bytes": None, "array": None, "path": None},
            "array": samples_2s,
            "sentence": "из массива fallback",
            "path": "arr_fb.wav",
        },
        # Corrupt bytes rejected cleanly (not counted in reservoir)
        {"audio": {"bytes": b"RIFFbad"}, "sentence": "битый", "path": "bad.wav"},
        # Valid row after corrupt row
        {"audio": {"bytes": wav_2s}, "sentence": "валидный 1", "path": "v1.wav"},
    ]

    def mixed_loader(
        repo_id: str,
        config: str | None,
        split: str,
        *,
        include_audio: bool = True,
        max_rows: int | None = None,
    ) -> Iterable[Mapping[str, Any]]:
        if repo_id == SOVA_RUDEVICES_REPO_ID:
            return []
        return mixed_calls

    summary = prepare_telephony_eval_suite(
        tmp_path / "reservoir_valid",
        include_rd_only_calls=True,
        max_samples=2,
        seed=42,
        dataset_loader=mixed_loader,
        audio_writer=counting_writer,
    )
    # Only 3 rows reached writer (2 metadata-filtered rows were skipped without decoding!).
    assert writer_calls == 3
    calls_stat = summary.split_stats[1]
    assert calls_stat.dropped_duration == 2
    assert calls_stat.dropped_audio_error == 1
    assert calls_stat.kept_entries == 2
    rd_manifest = Path(summary.rd_only_manifests["open_stt_calls_eval"])
    entries = list(read_manifest_jsonl(rd_manifest, allowed_root=rd_manifest.parent))
    assert {e.text for e in entries} == {"из массива fallback", "валидный 1"}


def test_default_hf_dataset_loader_prefers_raw_audio_struct_when_value_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """datasets>=5.0 compatibility: cast audio column to raw {bytes, path} binary/string struct."""
    cast_calls: list[tuple[str, Any]] = []

    class FakeIterableDataset:
        column_names = ["audio", "text"]
        features = None

        def cast_column(self, col: str, feature: Any) -> FakeIterableDataset:
            cast_calls.append((col, feature))
            return self

        def __iter__(self) -> Iterator[dict[str, Any]]:
            yield {"audio": {"bytes": b"wav", "path": "a.wav"}, "text": "ok"}

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.Audio = lambda *, decode=True: ("Audio", decode)  # type: ignore[attr-defined]
    fake_ds_mod.Value = lambda dtype: ("Value", dtype)  # type: ignore[attr-defined]
    fake_ds_mod.load_dataset = lambda *args, **kwargs: FakeIterableDataset()  # type: ignore[attr-defined]

    real_import = importlib.import_module

    def patched_import(name: str, package: str | None = None) -> Any:
        if name == "datasets":
            return fake_ds_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", patched_import)

    rows = list(
        default_hf_dataset_loader(
            SOVA_RUDEVICES_REPO_ID,
            None,
            "test",
            include_audio=True,
        )
    )
    assert len(rows) == 1
    assert cast_calls == [
        ("audio", {"bytes": ("Value", "binary"), "path": ("Value", "string")}),
    ]


def test_resample_audio_guards_prime_polyphase_dos_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quraq.data.hf_ingest import _resample_audio

    poly_calls: list[tuple[int, int]] = []
    interp_calls: list[int] = []

    class _FakeArr:
        def __init__(self, data: list[float]) -> None:
            self._data = data

        def __len__(self) -> int:
            return len(self._data)

        def reshape(self, _n: int) -> _FakeArr:
            return self

        def __iter__(self) -> Iterator[float]:
            return iter(self._data)

    class _FakeNp:
        float32 = "float32"
        float64 = "float64"

        @staticmethod
        def asarray(val: Any, dtype: Any = None) -> _FakeArr:
            del dtype
            return _FakeArr([float(x) for x in val])

        @staticmethod
        def linspace(start: float, stop: float, num: int, dtype: Any = None) -> list[float]:
            del dtype
            if num <= 1:
                return [start]
            step = (stop - start) / float(num - 1)
            return [start + step * i for i in range(num)]

        @staticmethod
        def interp(new_pos: list[float], old_pos: list[float], arr: _FakeArr) -> list[float]:
            del old_pos, arr
            interp_calls.append(len(new_pos))
            return [0.0] * len(new_pos)

    fake_scipy_signal = types.SimpleNamespace(
        resample_poly=lambda arr, up, down: (
            poly_calls.append((up, down)),
            [0.0] * max(1, round(len(arr) * up / down)),
        )[1]
    )

    real_import = importlib.import_module

    def _patched_import(name: str, package: str | None = None) -> Any:
        if name == "scipy.signal":
            return fake_scipy_signal
        if name == "librosa":
            raise ImportError("no librosa")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _patched_import)

    # Safe ratio: 48000 -> 16000 (up=1, down=3 <= 512) uses resample_poly.
    _resample_audio([0.1] * 480, 48_000, 16_000, np_mod=_FakeNp())
    assert poly_calls == [(1, 3)]
    assert interp_calls == []

    # Prime DoS ratio: 44101 -> 16000 (up=16000, down=44101 > 512) MUST bypass resample_poly!
    poly_calls.clear()
    _resample_audio([0.1] * 441, 44_101, 16_000, np_mod=_FakeNp())
    assert poly_calls == []
    assert len(interp_calls) == 1
