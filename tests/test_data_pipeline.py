"""Comprehensive unit tests for Quraq's clean-room data pipeline and Aralas audit engine."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from quraq.data import (
    DATASET_REGISTRY,
    MODEL_LICENSE_REGISTRY,
    AudioManifestEntry,
    BoundaryMode,
    BoundarySpec,
    DonorClip,
    LicenseTier,
    ManifestValidationError,
    PolicyMode,
    SegmentationError,
    SegmenterConfig,
    SplicePlanConfig,
    SplicePlanningError,
    WordSpan,
    audit_aralas_corpus,
    build_channel_speaker_components,
    build_speaker_disjoint_eval_ids,
    compute_padding_waste,
    compute_speaker_overlap,
    is_cs_switch_pair,
    load_and_validate_mix_yaml,
    plan_splices,
    read_manifest_jsonl,
    resegment_entry,
    resegment_entry_with_report,
    validate_base_model,
    validate_data_mix_config,
    validate_safe_audio_path,
    write_manifest_jsonl,
)

# ---------------------------------------------------------------------------
# 1. Manifest Schema, Path Safety & Streaming JSONL Tests
# ---------------------------------------------------------------------------


def test_manifest_roundtrip_jsonl_and_lhotse(tmp_path: Path) -> None:
    audio_root = tmp_path / "audio"
    audio_root.mkdir()
    clip_file = audio_root / "kz_clip_01.flac"
    clip_file.write_bytes(b"fLaC")

    entry = AudioManifestEntry(
        id="utt_0001",
        audio_path="kz_clip_01.flac",
        duration_s=4.5,
        text="Kubernetes-те pod құлап қалды",
        sample_rate_hz=16_000,
        split="train",
        dataset="govnejri/kazakh_speech_mfa_punctuation",
        language="kk",
        speakers=("spk_01",),
        words=(
            WordSpan(
                text="Kubernetes-те",
                start=0.2,
                end=1.1,
                lang="en",
                cs_active=True,
                morph_type="en_root_kk_sfx",
                speaker="spk_01",
            ),
            WordSpan(
                text="pod",
                start=1.2,
                end=1.6,
                lang="en",
                cs_active=True,
                morph_type="en_pure",
                speaker="spk_01",
            ),
            WordSpan(
                text="құлап",
                start=1.8,
                end=2.5,
                lang="kk",
                cs_active=True,
                morph_type="kk_pure",
                speaker="spk_01",
            ),
            WordSpan(
                text="қалды",
                start=2.6,
                end=3.4,
                lang="kk",
                cs_active=True,
                morph_type="kk_pure",
                speaker="spk_01",
            ),
        ),
        speech_start_s=0.2,
        speech_end_s=3.4,
    )

    manifest_file = tmp_path / "manifest.jsonl"
    written = write_manifest_jsonl([entry], manifest_file, allowed_root=audio_root)
    assert written == 1

    # Verify deterministic UTF-8 (ensure_ascii=False preserves Kazakh Cyrillic verbatim).
    raw_text = manifest_file.read_text(encoding="utf-8")
    assert "құлап қалды" in raw_text

    loaded = list(read_manifest_jsonl(manifest_file, allowed_root=audio_root))
    assert len(loaded) == 1
    assert loaded[0] == entry

    # Verify Lhotse Supervision & MonoCut conversion.
    cut = entry.to_lhotse_cut_dict()
    assert cut["type"] == "MonoCut"
    assert cut["recording"]["sampling_rate"] == 16_000
    assert cut["recording"]["num_samples"] == 72_000
    assert cut["supervisions"][0]["text"] == entry.text
    assert cut["supervisions"][0]["speaker"] == "spk_01"
    assert len(cut["supervisions"][0]["custom"]["words"]) == 4


def test_manifest_l1_audio_offset_and_m1_relaxed_tolerances() -> None:
    # from_dict defers validation so caller-supplied tolerances actually work.
    raw: dict[str, Any] = {
        "id": "relaxed_01",
        "audio_path": "clips/relaxed.flac",
        "duration_s": 2.0,
        "audio_offset_s": 12.5,
        "text": "one two",
        "words": [
            {"text": "one", "start": 0.0, "end": 1.1},
            {"text": "two", "start": 1.05, "end": 2.15},
        ],
    }
    entry = AudioManifestEntry.from_dict(
        raw,
        timestamp_tolerance_s=0.25,
        overlap_tolerance_s=0.10,
    )
    assert entry.audio_offset_s == 12.5
    cut = entry.to_lhotse_cut_dict()
    assert cut["start"] == 12.5
    assert cut["duration"] == 2.0
    assert cut["recording"]["duration"] == 14.5

    # Reject bool in WordSpan parent_start/parent_end and non-str token_type/speakers.
    with pytest.raises(ManifestValidationError, match="parent_start"):
        WordSpan.from_dict({"text": "ok", "start": 0.0, "end": 0.5, "parent_start": True})
    with pytest.raises(ManifestValidationError, match="token_type"):
        WordSpan.from_dict({"text": "ok", "start": 0.0, "end": 0.5, "token_type": None})
    with pytest.raises(ManifestValidationError, match="speakers"):
        AudioManifestEntry.from_dict(
            {
                "id": "bad_spk",
                "audio_path": "a.flac",
                "duration_s": 1.0,
                "text": "hi",
                "speakers": [None],
            }
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "../../etc/passwd",
        "subdir/../../secret.wav",
        "audio\\..\\..\\windows\\system32\\cmd.exe",
        "clip\x00.wav",
        "clip\n.wav",
        "clip\t.wav",
        "clip\x7f.wav",
        " leading_space.wav",
        "trailing_space.wav ",
        "clip_\ud800.wav",
        "\\\\server\\share\\clip.wav",
        "//server/share/clip.wav",
        "/\\server/share/clip.wav",
        "\\/server/share/clip.wav",
        "C:drive_relative.wav",
        "clip.wav:hidden_ads",
        "C:\\audio\\clip.wav:$DATA",
        "   ",
    ],
)
def test_manifest_rejects_path_traversal_and_null_bytes(bad_path: str) -> None:
    with pytest.raises(ManifestValidationError):
        validate_safe_audio_path(bad_path)

    with pytest.raises(ManifestValidationError):
        AudioManifestEntry(
            id="bad_path_utt",
            audio_path=bad_path,
            duration_s=2.0,
            text="сәлем",
        )


def test_manifest_rejects_escape_outside_allowed_root(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    outside_clip = outside / "secret.flac"
    outside_clip.write_bytes(b"fLaC")

    with pytest.raises(ManifestValidationError, match="escapes allowed_root"):
        validate_safe_audio_path(str(outside_clip), allowed_root=allowed)


def test_manifest_rejects_invalid_timestamps_and_fields(tmp_path: Path) -> None:
    with pytest.raises(ManifestValidationError):
        AudioManifestEntry(id="e1", audio_path="a.flac", duration_s=0.0, text="hello")

    with pytest.raises(ManifestValidationError):
        AudioManifestEntry(id="e2", audio_path="a.flac", duration_s=math.nan, text="hello")

    with pytest.raises(ManifestValidationError):
        AudioManifestEntry(
            id="e3", audio_path="a.flac", duration_s=2.0, text="hello", sample_rate_hz=0
        )

    with pytest.raises(ManifestValidationError):
        AudioManifestEntry(
            id="e4", audio_path="a.flac", duration_s=2.0, text="hello", sample_rate_hz=True
        )

    with pytest.raises(ManifestValidationError):
        AudioManifestEntry(id="e5", audio_path="a.flac", duration_s=2.0, text="   ")

    # Word exceeds duration + tolerance.
    with pytest.raises(ManifestValidationError, match="exceeds duration_s"):
        AudioManifestEntry(
            id="e6",
            audio_path="a.flac",
            duration_s=2.0,
            text="hello",
            words=(WordSpan(text="hello", start=1.5, end=2.5),),
        )

    # Non-monotonic words.
    with pytest.raises(ManifestValidationError, match="not monotonic"):
        AudioManifestEntry(
            id="e7",
            audio_path="a.flac",
            duration_s=5.0,
            text="one two",
            words=(
                WordSpan(text="one", start=2.0, end=2.5),
                WordSpan(text="two", start=1.0, end=1.5),
            ),
        )

    # Bounded line-length anti-DoS check.
    big_manifest = tmp_path / "oversized.jsonl"
    big_manifest.write_text('{"id": "x", "text": "' + ("a" * 512) + '"}\n', encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="exceeds max_line_bytes"):
        list(read_manifest_jsonl(big_manifest, max_line_bytes=128))


# ---------------------------------------------------------------------------
# 2. License Gate Tests (Datasets, Models, Policy Modes, Mix Invariants)
# ---------------------------------------------------------------------------


def _clean_tier1_mix() -> dict[str, Any]:
    return {
        "policy_mode": "commercial_clean",
        "require_non_sanctioned": True,
        "base_model": "nvidia/parakeet-tdt-0.6b-v3",
        "datasets": [
            {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.35},
            {"id": "espnet/yodas-granary", "weight": 0.20},
            {"id": "Vikhrmodels/ToneBooks", "weight": 0.05},
            {"id": "SLR96/RuLS", "weight": 0.05},
            {"id": "openslr/librispeech_asr", "weight": 0.10},
            {"id": "edinburghcstr/ami", "weight": 0.05},
            {"id": "facebook/voxpopuli", "weight": 0.05},
            {
                "id": "MLCommons/peoples_speech",
                "weight": 0.05,
                "shard_filter": "cc_by_only",
            },
            {
                "id": "quraq/clean-tts-kk-ru-en",
                "weight": 0.10,
                "is_synthetic": True,
                "tts_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                "declared_license": {
                    "spdx": "Apache-2.0",
                    "tier": "green",
                    "commercial_allowed": True,
                    "verified": True,
                },
            },
        ],
    }


def test_license_gate_registry_completeness() -> None:
    expected_green = {
        "issai/Kazakh_Speech_Corpus_2",
        "govnejri/kazakh_speech_mfa_punctuation",
        "issai/KazakhTTS2",
        "espnet/yodas-granary",
        "Vikhrmodels/ToneBooks",
        "SLR96/RuLS",
        "openslr/librispeech_asr",
        "edinburghcstr/ami",
        "facebook/voxpopuli",
        "LibriHeavy",
        "MLCommons/peoples_speech",
        "Mozilla Common Voice",
        "FLEURS",
        "Tim2190/kazakh-codeswitch-asr",
        "issai/PersonaMix",
    }
    for ds in expected_green:
        assert ds in DATASET_REGISTRY
        assert DATASET_REGISTRY[ds].tier is LicenseTier.GREEN

    expected_yellow = {
        "openslr/SLR140",
        "SberDevices/Golos",
        "TilQazyna/Til-Audio",
        "InflexionLab/ISSAI-KSC2-Structured",
    }
    for ds in expected_yellow:
        assert ds in DATASET_REGISTRY
        assert DATASET_REGISTRY[ds].tier is LicenseTier.YELLOW

    expected_red = {
        "InflexionLab/Aralas",
        "baisalovar/Tynda-Synth-kk-ru",
        "gtroiani/MultCorSKL",
        "OpenSTT",
        "speechcolab/gigaspeech",
        "amphion/Emilia-Dataset",
        "NCSpeech/YO-CPT-kk",
        "SWivid/F5-TTS",
        "facebook/mms-tts-kaz",
    }
    for ds in expected_red:
        assert ds in DATASET_REGISTRY
        assert DATASET_REGISTRY[ds].tier is LicenseTier.RED

    assert len(DATASET_REGISTRY["InflexionLab/Aralas"].legal_blockers) == 2
    assert "ai-sage/GigaAM-Multilingual-v2" in MODEL_LICENSE_REGISTRY
    assert "k5" in MODEL_LICENSE_REGISTRY
    assert "ai4kazakh/qwen3-asr" in MODEL_LICENSE_REGISTRY
    assert "CrisperWhisper" in MODEL_LICENSE_REGISTRY
    assert "Nemotron-3.5-Transcribe" in MODEL_LICENSE_REGISTRY


def test_license_gate_passes_clean_tier1_mix_and_yaml(tmp_path: Path) -> None:
    cfg = _clean_tier1_mix()
    report = validate_data_mix_config(cfg)
    assert report.passed is True
    assert report.violations == ()
    assert math.isclose(report.total_weight, 1.0, abs_tol=1e-6)
    assert math.isclose(report.synthetic_weight, 0.10, abs_tol=1e-6)

    import yaml

    yaml_path = tmp_path / "tier1.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    yaml_report = load_and_validate_mix_yaml(yaml_path)
    assert yaml_report.passed is True


def test_license_gate_aralas_policy_enforcement() -> None:
    for mode in ("commercial_clean", "commercial_closed", "open_sa"):
        report = validate_data_mix_config(
            {
                "policy_mode": mode,
                "allow_rd_only_aralas": True,
                "datasets": [
                    {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.8},
                    {"id": "InflexionLab/Aralas", "weight": 0.2},
                ],
            }
        )
        assert report.passed is False
        assert any(v.code == "ARALAS_COMMERCIAL_BLOCKED" for v in report.violations)

    # rd_only without explicit allow_rd_only_aralas=True must still FAIL CLOSED.
    rd_no_opt = validate_data_mix_config(
        {
            "policy_mode": "rd_only",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.8},
                {"id": "InflexionLab/Aralas", "weight": 0.2},
            ],
        }
    )
    assert rd_no_opt.passed is False
    assert any(v.code == "ARALAS_COMMERCIAL_BLOCKED" for v in rd_no_opt.violations)

    # rd_only WITH allow_rd_only_aralas=True passes with explicit R&D warning.
    rd_opt = validate_data_mix_config(
        {
            "policy_mode": "rd_only",
            "allow_rd_only_aralas": True,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.8},
                {"id": "InflexionLab/Aralas", "weight": 0.2},
            ],
        }
    )
    assert rd_opt.passed is True
    assert any(w.code == "ARALAS_RD_ONLY_ACTIVE" for w in rd_opt.warnings)


@pytest.mark.parametrize(
    "blocked_dataset",
    [
        "baisalovar/Tynda-Synth-kk-ru",
        "gtroiani/MultCorSKL",
        "OpenSTT",
        "speechcolab/gigaspeech",
        "amphion/Emilia-Dataset",
        "NCSpeech/YO-CPT-kk",
        "SWivid/F5-TTS",
        "facebook/mms-tts-kaz",
    ],
)
def test_license_gate_blocks_all_red_nc_datasets(blocked_dataset: str) -> None:
    report = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.9},
                {"id": blocked_dataset, "weight": 0.1},
            ],
        }
    )
    assert report.passed is False
    assert any(v.code == "RED_DATASET_BLOCKED" for v in report.violations)


def test_license_gate_slr140_share_alike_rules() -> None:
    # Blocked in commercial_closed even if allow_share_alike=True.
    closed_report = validate_data_mix_config(
        {
            "policy_mode": "commercial_closed",
            "allow_share_alike": True,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.7},
                {"id": "openslr/SLR140", "weight": 0.3},
            ],
        }
    )
    assert closed_report.passed is False
    assert any(v.code == "SHARE_ALIKE_BLOCKED" for v in closed_report.violations)

    # Blocked in open_sa without allow_share_alike=True.
    sa_missing_flag = validate_data_mix_config(
        {
            "policy_mode": "open_sa",
            "allow_share_alike": False,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.7},
                {"id": "openslr/SLR140", "weight": 0.3},
            ],
        }
    )
    assert sa_missing_flag.passed is False
    assert any(v.code == "SHARE_ALIKE_OPT_IN_REQUIRED" for v in sa_missing_flag.violations)

    # Allowed in open_sa WITH allow_share_alike=True.
    sa_allowed = validate_data_mix_config(
        {
            "policy_mode": "open_sa",
            "allow_share_alike": True,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.7},
                {"id": "openslr/SLR140", "weight": 0.3},
            ],
        }
    )
    assert sa_allowed.passed is True
    assert any(w.code == "SHARE_ALIKE_ALLOWED_OPEN_SA" for w in sa_allowed.warnings)


def test_license_gate_models_and_sanctions_screening() -> None:
    giga_blocked = validate_base_model(
        "ai-sage/GigaAM-Multilingual-v2",
        policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        require_non_sanctioned=True,
    )
    assert giga_blocked.passed is False
    assert any(v.code == "SANCTIONS_VENDOR_RISK" for v in giga_blocked.violations)

    giga_allowed = validate_base_model(
        "ai-sage/GigaAM-Multilingual-v2",
        policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        require_non_sanctioned=False,
    )
    assert giga_allowed.passed is True
    assert any(w.code == "SANCTIONS_VENDOR_RISK_ACCEPTED" for w in giga_allowed.warnings)

    assert validate_base_model("k5", policy_mode="commercial_closed").passed is False
    assert validate_base_model("ai4kazakh/qwen3-asr").passed is False
    assert validate_base_model("CrisperWhisper").passed is False
    assert validate_base_model("Nemotron-3.5-Transcribe").passed is False
    assert (
        validate_base_model(
            "Nemotron-3.5-Transcribe",
            approved_models=("Nemotron-3.5-Transcribe",),
        ).passed
        is True
    )
    assert validate_base_model("apertium/apertium-kaz").passed is False


def test_license_gate_mix_invariants_and_fail_closed() -> None:
    # Unknown dataset rejected (fail-closed).
    unknown = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [{"id": "mystery/unverified-dataset", "weight": 1.0}],
        }
    )
    assert unknown.passed is False
    assert any(v.code == "UNKNOWN_DATASET" for v in unknown.violations)

    # Synthetic share > 20% rejected.
    too_much_synth = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.75},
                {
                    "id": "quraq/synth-tts",
                    "weight": 0.25,
                    "is_synthetic": True,
                    "declared_license": {
                        "spdx": "Apache-2.0",
                        "tier": "green",
                        "commercial_allowed": True,
                        "verified": True,
                    },
                },
            ],
        }
    )
    assert too_much_synth.passed is False
    assert any(v.code == "SYNTHETIC_SHARE_EXCEEDED" for v in too_much_synth.violations)

    # Bad weight sum rejected.
    bad_sum = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.6},
                {"id": "Vikhrmodels/ToneBooks", "weight": 0.3},
            ],
        }
    )
    assert bad_sum.passed is False
    assert any(v.code == "INVALID_WEIGHT_SUM" for v in bad_sum.violations)

    # Missing Granary + YODAS2 dedup flag rejected; passes when enabled.
    no_dedup = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "espnet/yodas-granary", "weight": 0.5},
                {"id": "espnet/yodas2", "weight": 0.5},
            ],
        }
    )
    assert no_dedup.passed is False
    assert any(v.code == "MISSING_YODAS_GRANARY_DEDUP" for v in no_dedup.violations)

    with_dedup = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "require_original_audio_id_dedup": True,
            "datasets": [
                {"id": "espnet/yodas-granary", "weight": 0.5},
                {"id": "espnet/yodas2", "weight": 0.5},
            ],
        }
    )
    assert with_dedup.passed is True

    # Missing People's Speech cc_by_only shard filter rejected.
    no_ps_filter = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [{"id": "MLCommons/peoples_speech", "weight": 1.0}],
        }
    )
    assert no_ps_filter.passed is False
    assert any(v.code == "REQUIRED_SHARD_FILTER_MISSING" for v in no_ps_filter.violations)

    # Eval-only dataset in train rejected.
    eval_in_train = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [{"id": "FLEURS", "weight": 1.0, "role": "train"}],
        }
    )
    assert eval_in_train.passed is False
    assert any(v.code == "EVAL_ONLY_DATASET_IN_TRAIN" for v in eval_in_train.violations)


@pytest.mark.parametrize(
    "obfuscated_aralas",
    [
        "https://huggingface.co/datasets/InflexionLab/Aralas",
        "https://huggingface.co/datasets/InflexionLab/Aralas/",
        "https:///huggingface.co/datasets/InflexionLab/Aralas",
        "https://huggingface.co/datasets/InflexionLab/Aralas/tree/main",
        "https://huggingface.co/datasets/InflexionLab/Aralas/resolve/main/data.parquet",
        "https://huggingface.co/datasets/InflexionLab/Aralas/blob/main/README.md",
        "https://huggingface.co/datasets/InflexionLab/Aralas/raw/main/train.parquet",
        "http://huggingface.co/datasets/InflexionLab/Aralas",
        "huggingface.co/datasets/InflexionLab/Aralas",
        "hf://datasets/InflexionLab / Aralas",
        "hf:///datasets/InflexionLab/Aralas@main",
        "InflexionLab/Aralas@main",
        "InflexionLab/Aralas:train",
        "InflexionLab\\Aralas",
        "/InflexionLab/Aralas/",
    ],
)
def test_license_gate_c1_blocks_non_canonical_aralas_ids(obfuscated_aralas: str) -> None:
    report = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.9},
                {"id": obfuscated_aralas, "weight": 0.1},
            ],
        }
    )
    assert report.passed is False
    assert any(v.code == "ARALAS_COMMERCIAL_BLOCKED" for v in report.violations)


@pytest.mark.parametrize(
    "qualified_red_id",
    [
        "OpenSTT:train",
        "speechcolab/gigaspeech@v1",
        "https:///huggingface.co/datasets/amphion/Emilia-Dataset/tree/main",
        "https://huggingface.co/datasets/baisalovar/Tynda-Synth-kk-ru/resolve/main/shard.parquet",
    ],
)
def test_license_gate_r2_h1_blocks_subpath_and_revision_red_ids(qualified_red_id: str) -> None:
    report = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.9},
                {"id": qualified_red_id, "weight": 0.1},
            ],
        }
    )
    assert report.passed is False
    assert any(v.code == "RED_DATASET_BLOCKED" for v in report.violations)


@pytest.mark.parametrize(
    "nested_spoof_id",
    [
        "evil-mirror/Aralas/custom/subdir/data.parquet",
        "InflexionLab/Aralas/custom_folder/part_000",
        "mirror/gigaspeech/nested/shard_01",
    ],
)
def test_license_gate_r2_h1_blocks_nested_subpath_declared_license_spoof(
    nested_spoof_id: str,
) -> None:
    report = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {
                    "id": nested_spoof_id,
                    "weight": 1.0,
                    "declared_license": {
                        "spdx": "MIT",
                        "tier": "green",
                        "commercial_allowed": True,
                        "verified": True,
                    },
                }
            ],
        }
    )
    assert report.passed is False
    assert any(v.code == "DECLARED_LICENSE_SPOOF_BLOCKED" for v in report.violations)


def test_license_gate_c1_blocks_declared_license_spoofing_and_enforces_commercial_allowed() -> None:
    # Spoofing a RED registry entry under an alternate org prefix must be blocked.
    spoof_aralas = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {
                    "id": "evil-mirror/Aralas",
                    "weight": 1.0,
                    "declared_license": {
                        "spdx": "MIT",
                        "tier": "green",
                        "commercial_allowed": True,
                        "verified": True,
                    },
                }
            ],
        }
    )
    assert spoof_aralas.passed is False
    assert any(v.code == "DECLARED_LICENSE_SPOOF_BLOCKED" for v in spoof_aralas.violations)

    # Monotonic SPDX check: caller cannot clear NC/SA/GPL flags on NC/SA/GPL SPDX text.
    spoof_nc_spdx = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {
                    "id": "org/custom-nc-corpus",
                    "weight": 1.0,
                    "declared_license": {
                        "spdx": "CC-BY-NC-4.0",
                        "tier": "green",
                        "commercial_allowed": True,
                        "is_non_commercial": False,
                        "verified": True,
                    },
                }
            ],
        }
    )
    assert spoof_nc_spdx.passed is False
    assert any(v.code == "RED_DATASET_BLOCKED" for v in spoof_nc_spdx.violations)

    spoof_sa_spdx = validate_data_mix_config(
        {
            "policy_mode": "commercial_closed",
            "datasets": [
                {
                    "id": "org/custom-sa-corpus",
                    "weight": 1.0,
                    "declared_license": {
                        "spdx": "CC-BY-SA-4.0",
                        "tier": "green",
                        "commercial_allowed": True,
                        "is_share_alike": False,
                        "verified": True,
                    },
                }
            ],
        }
    )
    assert spoof_sa_spdx.passed is False
    assert any(v.code == "SHARE_ALIKE_BLOCKED" for v in spoof_sa_spdx.violations)

    # commercial_allowed=False on a GREEN declared_license must fail in commercial_clean.
    not_commercial = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {
                    "id": "org/research-only-green",
                    "weight": 1.0,
                    "declared_license": {
                        "spdx": "Custom-Research",
                        "tier": "green",
                        "commercial_allowed": False,
                        "verified": True,
                    },
                }
            ],
        }
    )
    assert not_commercial.passed is False
    assert any(v.code == "COMMERCIAL_NOT_ALLOWED" for v in not_commercial.violations)


def test_license_gate_c2_rejects_non_bool_flags_and_invalid_collections() -> None:
    # bool("false") == True must NEVER enable Aralas or disable sanctions checks!
    str_bool_report = validate_data_mix_config(
        {
            "policy_mode": "rd_only",
            "allow_rd_only_aralas": "false",
            "require_non_sanctioned": "false",
            "approved_yellow_datasets": "SberDevices/Golos",
            "approved_models": None,
            "base_model": "ai-sage/GigaAM-Multilingual-v2",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.9},
                {"id": "InflexionLab/Aralas", "weight": 0.1},
            ],
        }
    )
    assert str_bool_report.passed is False
    codes = {v.code for v in str_bool_report.violations}
    assert "INVALID_CONFIG" in codes
    assert "ARALAS_COMMERCIAL_BLOCKED" in codes
    assert "SANCTIONS_VENDOR_RISK" in codes


def test_license_gate_h1_track3_yaml_configs_and_aliases(tmp_path: Path) -> None:
    # Verify new registry entries & aliases.
    assert validate_base_model("mistralai/Voxtral-Mini-4B-Realtime-2602").passed is True
    alias_mix = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "mozilla-foundation/common_voice_kk", "weight": 0.2},
                {"id": "mozilla-foundation/common_voice_ru", "weight": 0.2},
                {"id": "mozilla-foundation/common_voice_en", "weight": 0.2},
                {"id": "openslr/libritts_r", "weight": 0.2},
                {"id": "MLCommons/peoples_speech", "weight": 0.2, "subset": "clean_cc_by"},
            ],
        }
    )
    assert alias_mix.passed is True

    # Validate actual repository Tier 1 YAML configs via load_and_validate_mix_yaml.
    repo_root = Path(__file__).resolve().parents[1]
    clean_yaml = repo_root / "configs" / "data_mix_tier1_clean.yaml"
    rd_yaml = repo_root / "configs" / "data_mix_tier1_rd.yaml"
    if clean_yaml.is_file():
        clean_report = load_and_validate_mix_yaml(clean_yaml)
        assert clean_report.passed is True, clean_report.violations
        assert math.isclose(clean_report.total_weight, 1.0, abs_tol=1e-4)
        assert clean_report.synthetic_weight <= 0.20 + 1e-9
    if rd_yaml.is_file():
        rd_report = load_and_validate_mix_yaml(rd_yaml)
        assert rd_report.passed is True, rd_report.violations
        assert any(w.code == "ARALAS_RD_ONLY_ACTIVE" for w in rd_report.warnings)

    # Reject path traversal in inherits_clean_base.
    bad_inherit = tmp_path / "bad_inherit.yaml"
    bad_inherit.write_text(
        "policy_mode: rd_only\n"
        "sampling_weights:\n  kk: 1.0\n"
        "sources:\n  inherits_clean_base: ../../etc/passwd\n",
        encoding="utf-8",
    )
    bad_report = load_and_validate_mix_yaml(bad_inherit)
    assert bad_report.passed is False
    assert any(v.code == "UNSAFE_INHERIT_PATH" for v in bad_report.violations)


# ---------------------------------------------------------------------------
# 3. 3-Tier Cascading Re-Segmentation Tests
# ---------------------------------------------------------------------------


def _build_continuous_long_entry(
    duration_s: float = 141.5,
    word_dur_s: float = 0.45,
    base_gap_s: float = 0.05,
    pause_every_n: int | None = None,
    pause_len_s: float = 0.4,
    punct_every_n: int | None = None,
) -> AudioManifestEntry:
    words: list[WordSpan] = []
    t = 0.0
    idx = 0
    while t + word_dur_s <= duration_s - 0.05:
        text = f"сөз{idx}"
        if punct_every_n and idx > 0 and idx % punct_every_n == 0:
            text += "."
        words.append(
            WordSpan(
                text=text,
                start=round(t, 4),
                end=round(t + word_dur_s, 4),
                lang="kk",
                cs_active=True,
                speaker="spk_1",
            )
        )
        gap = (
            pause_len_s if (pause_every_n and idx > 0 and idx % pause_every_n == 0) else base_gap_s
        )
        t += word_dur_s + gap
        idx += 1

    return AudioManifestEntry(
        id="aralas_long_001",
        audio_path="aralas/long_001.flac",
        duration_s=duration_s,
        text=" ".join(w.text for w in words),
        speakers=("spk_1",),
        words=tuple(words),
        parent_start_s=100.0,
        parent_end_s=100.0 + duration_s,
    )


def test_segmenter_splits_141_5s_window_cleanly_under_28s() -> None:
    entry = _build_continuous_long_entry(
        duration_s=141.5,
        pause_every_n=25,
        pause_len_s=0.45,
    )
    result = resegment_entry_with_report(entry, SegmenterConfig(max_duration_s=28.0))
    assert len(result.segments) >= 6
    assert all(tier == 1 for tier in result.tiers_used)
    assert result.cs_boundaries_broken == 0

    reconstructed_words: list[str] = []
    prev_parent_end = 100.0
    for seg in result.segments:
        assert 2.0 <= seg.duration_s <= 28.0
        assert seg.parent_id == entry.id
        assert seg.parent_start_s is not None and seg.parent_end_s is not None
        assert math.isclose(seg.parent_start_s, prev_parent_end, abs_tol=1e-4)
        assert math.isclose(seg.parent_end_s - seg.parent_start_s, seg.duration_s, abs_tol=1e-4)
        prev_parent_end = seg.parent_end_s
        for w in seg.words:
            assert 0.0 <= w.start <= w.end <= seg.duration_s + 1e-6
            assert w.parent_start is not None and w.parent_end is not None
            reconstructed_words.append(w.text)

    assert reconstructed_words == [w.text for w in entry.words]
    assert math.isclose(prev_parent_end, 100.0 + 141.5, abs_tol=1e-4)


def test_segmenter_tier2_and_tier3_fallbacks() -> None:
    # Tier 2: max gap is 0.20s at sentence punctuation (< 0.35s Tier 1 threshold).
    tier2_entry = _build_continuous_long_entry(
        duration_s=60.0,
        base_gap_s=0.05,
        pause_every_n=20,
        pause_len_s=0.20,
        punct_every_n=20,
    )
    res2 = resegment_entry_with_report(tier2_entry, SegmenterConfig(max_duration_s=28.0))
    assert all(t == 2 for t in res2.tiers_used)
    assert all(seg.duration_s <= 28.0 for seg in res2.segments)

    # Tier 3: no pauses >= 0.15s anywhere -> picks longest gap inside [20, 28]s.
    tier3_entry = _build_continuous_long_entry(
        duration_s=65.0,
        base_gap_s=0.04,
        pause_every_n=None,
    )
    res3 = resegment_entry_with_report(tier3_entry, SegmenterConfig(max_duration_s=28.0))
    assert all(t == 3 for t in res3.tiers_used)
    assert all(seg.duration_s <= 28.0 for seg in res3.segments)


def test_segmenter_protects_cs_switch_point_pairs() -> None:
    # Build a 40s window with a huge 0.80s pause right between a cs_active KK->EN switch pair
    # at ~24s, plus a smaller 0.10s non-switch gap at ~22s. Segmenter MUST NOT split the CS pair!
    words: list[WordSpan] = []
    t = 0.0
    for i in range(60):
        lang = "kk"
        gap = 0.05
        if i == 35:
            # Right before the switch pair: make a safe non-switch gap of 0.10s (kk -> kk).
            gap = 0.10
        elif i == 36:
            # Word 36 is KK, Word 37 is EN -> switch pair with HUGE 0.80s pause!
            gap = 0.80
        elif i == 37:
            lang = "en"
        words.append(
            WordSpan(
                text=f"tok{i}",
                start=round(t, 4),
                end=round(t + 0.55, 4),
                lang=lang,
                cs_active=True,
                speaker="spk_1",
            )
        )
        t += 0.55 + gap

    entry = AudioManifestEntry(
        id="cs_guard_01",
        audio_path="cs/guard.flac",
        duration_s=round(t + 0.2, 4),
        text=" ".join(w.text for w in words),
        words=tuple(words),
    )

    assert is_cs_switch_pair(words[36], words[37]) is True

    res = resegment_entry_with_report(entry, SegmenterConfig(max_duration_s=28.0))
    assert res.cs_boundaries_broken == 0
    assert res.cs_boundaries_skipped >= 1

    # Verify tok36 and tok37 stayed together in the same segment!
    seg_with_36 = [
        idx for idx, s in enumerate(res.segments) if any(w.text == "tok36" for w in s.words)
    ]
    seg_with_37 = [
        idx for idx, s in enumerate(res.segments) if any(w.text == "tok37" for w in s.words)
    ]
    assert seg_with_36 == seg_with_37


def test_segmenter_raises_on_long_entry_without_words() -> None:
    entry = AudioManifestEntry(
        id="no_words_long",
        audio_path="a.flac",
        duration_s=45.0,
        text="long utterance without alignment",
    )
    with pytest.raises(SegmentationError):
        resegment_entry(entry)


def test_segmenter_h3_trailing_silence_and_single_word_guards() -> None:
    # Multi-word speech ending at 20s followed by 25s of trailing silence (45s total).
    # Must cap trailing silence cleanly at <= 28s without raising IndexError!
    trailing_silence = AudioManifestEntry(
        id="trailing_sil_01",
        audio_path="a.flac",
        duration_s=45.0,
        text="сәлем әлем",
        words=(
            WordSpan(text="сәлем", start=1.0, end=2.0, lang="kk", cs_active=True),
            WordSpan(text="әлем", start=2.2, end=3.5, lang="kk", cs_active=True),
        ),
    )
    segs = resegment_entry(trailing_silence, SegmenterConfig(max_duration_s=28.0))
    assert len(segs) == 1
    assert segs[0].duration_s <= 28.0
    assert segs[0].audio_offset_s == 0.0
    assert [w.text for w in segs[0].words] == ["сәлем", "әлем"]

    # Single word whose speech fits inside 28s, followed by 15s trailing silence (40s total).
    single_word_tail = AudioManifestEntry(
        id="single_word_tail",
        audio_path="a.flac",
        duration_s=40.0,
        text="сәлем",
        words=(WordSpan(text="сәлем", start=0.5, end=2.5, lang="kk", cs_active=True),),
    )
    segs_single = resegment_entry(single_word_tail, SegmenterConfig(max_duration_s=28.0))
    assert len(segs_single) == 1
    assert segs_single[0].duration_s == 28.0

    # Single word whose speech itself exceeds max_duration_s -> SegmentationError (no IndexError).
    oversized_word = AudioManifestEntry(
        id="oversized_word",
        audio_path="a.flac",
        duration_s=35.0,
        text="loooooong",
        words=(WordSpan(text="loooooong", start=0.0, end=32.0, lang="en", cs_active=True),),
    )
    with pytest.raises(SegmentationError):
        resegment_entry(oversized_word, SegmenterConfig(max_duration_s=28.0))


def test_segmenter_h4_protects_cs_switch_across_fillers_and_m2_fixes() -> None:
    # kk(cs_active) -> filler(cs_active=False) -> en(cs_active) with huge pauses around filler.
    words: list[WordSpan] = []
    t = 0.0
    for i in range(55):
        lang: str | None = "KK"
        cs_active = True
        gap = 0.05
        if i == 32:
            # Safe kk -> kk gap before the switch region.
            gap = 0.12
        elif i == 34:
            # Word 34 is KK, Word 35 is non-cs_active filler, Word 36 is EN.
            gap = 0.70
        elif i == 35:
            lang = None
            cs_active = False
            gap = 0.70
        elif i == 36:
            lang = "en"
        words.append(
            WordSpan(
                text=f"w{i}",
                start=round(t, 4),
                end=round(t + 0.55, 4),
                lang=lang,
                cs_active=cs_active,
            )
        )
        t += 0.55 + gap

    entry = AudioManifestEntry(
        id="filler_cs_01",
        audio_path="cs/filler.flac",
        duration_s=round(t + 0.2, 4),
        text=" ".join(w.text for w in words),
        words=tuple(words),
        parent_start_s=50.0,
        parent_end_s=round(50.0 + t + 0.2, 4),
    )
    assert is_cs_switch_pair(words[0], words[1]) is False  # case-insensitive KK == kk
    res = resegment_entry_with_report(entry, SegmenterConfig(max_duration_s=28.0))
    assert res.cs_boundaries_broken == 0

    # Verify w34 (KK), w35 (filler), and w36 (EN) stayed together in the same segment!
    seg_34 = [idx for idx, s in enumerate(res.segments) if any(w.text == "w34" for w in s.words)]
    seg_35 = [idx for idx, s in enumerate(res.segments) if any(w.text == "w35" for w in s.words)]
    seg_36 = [idx for idx, s in enumerate(res.segments) if any(w.text == "w36" for w in s.words)]
    assert seg_34 == seg_35 == seg_36

    # verify parent_start frame alignment and audio_offset_s propagation.
    assert res.segments[0].words[0].parent_start == 50.0
    assert res.segments[1].audio_offset_s > 0.0
    assert res.segments[1].to_lhotse_cut_dict()["start"] == res.segments[1].audio_offset_s

    # short wordless entry with trim_outer_silence=True preserves parent.text.
    short_wordless = AudioManifestEntry(
        id="short_wl",
        audio_path="a.flac",
        duration_s=10.0,
        text="сәлем досым",
        speech_start_s=1.0,
        speech_end_s=8.0,
    )
    trimmed = resegment_entry(short_wordless, SegmenterConfig(trim_outer_silence=True))
    assert len(trimmed) == 1
    assert trimmed[0].text == "сәлем досым"
    assert trimmed[0].audio_offset_s == pytest.approx(0.85, abs=1e-4)

    # SegmenterConfig rejects non-finite float parameters.
    with pytest.raises(ValueError, match="finite"):
        SegmenterConfig(tier1_pause_s=math.nan)


# ---------------------------------------------------------------------------
# 4. Aralas Audit Engine Tests (Speaker Overlap Algebra, Disjoint Eval, Padding Waste)
# ---------------------------------------------------------------------------


def test_aralas_speaker_overlap_algebra_matches_44_identity() -> None:
    # Construct records reproducing Aralas' exact split speaker totals:
    # unique = 557, |train| = 498, |dev| = 43, |test| = 60, sum = 601 => n2 + 2*n3 = 44.
    # Case A: n3 = 10 (in all 3 splits), n2 = 24 (14 in train&dev, 10 in train&test, 0 in dev&test).
    # Check: n2 + 2*n3 = 24 + 20 = 44.
    # train_only = 498 - 10 - 14 - 10 = 464
    # dev_only   = 43  - 10 - 14 - 0  = 19
    # test_only  = 60  - 10 - 0  - 10 = 40
    # total unique = 464 + 19 + 40 + 24 + 10 = 557!
    records: list[dict[str, Any]] = []
    rec_idx = 0

    def _add(split: str, spk: str, channel: str = "ch_0") -> None:
        nonlocal rec_idx
        records.append(
            {
                "id": f"r_{rec_idx}",
                "split": split,
                "duration": 14.3,
                "speakers": [spk],
                "channel": channel,
                "words": [],
            }
        )
        rec_idx += 1

    for i in range(464):
        _add("train", f"spk_tr_{i}")
    for i in range(19):
        _add("dev", f"spk_dv_{i}")
    for i in range(40):
        _add("test", f"spk_ts_{i}")
    for i in range(14):
        spk = f"spk_tr_dv_{i}"
        _add("train", spk)
        _add("dev", spk)
    for i in range(10):
        spk = f"spk_tr_ts_{i}"
        _add("train", spk)
        _add("test", spk)
    for i in range(10):
        spk = f"spk_all3_{i}"
        _add("train", spk)
        _add("dev", spk)
        _add("test", spk)

    overlap = compute_speaker_overlap(records)
    assert overlap.unique_speakers_total == 557
    assert overlap.split_speaker_sum == 601
    assert overlap.speakers_per_split == {"dev": 43, "test": 60, "train": 498}
    assert overlap.n1_single_split == 523
    assert overlap.n2_two_splits == 24
    assert overlap.n3_three_splits == 10
    assert overlap.unique_multi_split_speakers == 34
    assert overlap.excess_split_occurrences == 44
    assert overlap.verify_algebra() is True
    assert len(overlap.train_dev_overlap) == 24
    assert len(overlap.train_test_overlap) == 20
    assert len(overlap.dev_test_overlap) == 10
    assert len(overlap.train_dev_test_overlap) == 10
    assert len(overlap.leaked_eval_speakers) == 34

    # Verify speaker-disjoint eval filter drops every leaked dev/test window.
    disjoint = build_speaker_disjoint_eval_ids(records)
    assert len(disjoint.kept_ids_by_split["dev"]) == 19
    assert len(disjoint.dropped_ids_by_split["dev"]) == 24
    assert len(disjoint.kept_ids_by_split["test"]) == 40
    assert len(disjoint.dropped_ids_by_split["test"]) == 20
    assert len(disjoint.leaked_speakers) == 34


def test_aralas_padding_waste_and_corpus_diagnostics() -> None:
    # 1 outlier at 141.47s + 31 normal windows at 14.33s in a batch of 32 -> ~87.06% waste.
    durations = [141.47] + [14.33] * 31
    overall_waste, worst_waste = compute_padding_waste(durations, batch_size=32)
    assert 86.5 <= overall_waste <= 87.5
    assert math.isclose(overall_waste, worst_waste, abs_tol=1e-4)

    records = [
        {
            "id": "u1",
            "split": "train",
            "duration": 14.0,
            "speakers": ["spk_A"],
            "channel": "ch_1",
            "words": [
                {"text": "Біз", "lang": "kk", "cs_active": True, "morph_type": "kk_pure"},
                {"text": "deploy", "lang": "en", "cs_active": True, "morph_type": "en_pure"},
                {"text": "жасадық", "lang": "kk", "cs_active": True, "morph_type": "kk_pure"},
                {
                    "text": "проблеманы",
                    "lang": "ru",
                    "cs_active": True,
                    "morph_type": "ru_root_kk_sfx",
                },
            ],
        },
        {
            "id": "u2",
            "split": "test",
            "duration": 35.0,
            "speakers": ["spk_A", "spk_B"],
            "channel": "ch_2",
            "words": [
                {
                    "text": "TikTok-та",
                    "lang": "en",
                    "cs_active": True,
                    "morph_type": "en_root_kk_sfx",
                },
                {"text": "123", "lang": None, "cs_active": False, "morph_type": "none"},
            ],
        },
    ]

    report = audit_aralas_corpus(records, batch_size=32)
    assert report.total_records == 2
    assert report.duration_percentiles.over_28s_count == 1
    assert report.duration_percentiles.over_30s_count == 1
    assert report.language_counts == {"en": 2, "kk": 2, "ru": 1, "unlabelled": 1}
    assert report.switch_point_counts == {"en->kk": 1, "kk->en": 1, "kk->ru": 1}
    assert report.total_switch_points == 3
    assert report.morph_type_counts["ru_root_kk_sfx"] == 1
    assert report.morph_type_counts["en_root_kk_sfx"] == 1

    # spk_A bridges ch_1 and ch_2 -> 1 connected component!
    components = build_channel_speaker_components(records)
    assert len(components) == 1
    assert components[0].channels == ("ch_1", "ch_2")
    assert components[0].speakers == ("spk_A", "spk_B")


def test_aralas_m4_validation_four_splits_and_word_speaker_fallback() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        compute_padding_waste([1.0, 2.0], batch_size=True)
    with pytest.raises(ValueError, match="finite"):
        compute_padding_waste([1.0, math.nan], batch_size=2)
    with pytest.raises(ValueError, match=">= 0.0"):
        compute_padding_waste([-1.0, 2.0], batch_size=2)

    # 4 splits (train/dev/test/extra) + Mapping words[].speaker fallback + whitespace stripping.
    records = [
        {"id": "1", "split": "train", "duration": 5.0, "speakers": [" spk_4 "], "words": []},
        {"id": "2", "split": "dev", "duration": 5.0, "speakers": ["spk_4"], "words": []},
        {"id": "3", "split": "test", "duration": 5.0, "speakers": ["spk_4"], "words": []},
        {
            "id": "4",
            "split": "extra_eval",
            "duration": 5.0,
            "words": [{"text": "hi", "speaker": "spk_4"}],
        },
        {"id": "5", "split": "train", "duration": 5.0, "speakers": ["spk_extra"], "words": []},
        {"id": "6", "split": "extra_eval", "duration": 5.0, "speakers": ["spk_extra"], "words": []},
    ]
    overlap = compute_speaker_overlap(records)
    assert overlap.split_multiplicity_counts == {2: 1, 4: 1}
    assert overlap.n3_three_splits == 0
    assert overlap.excess_split_occurrences == 4  # (2-1)*1 + (4-1)*1 = 4
    assert overlap.verify_algebra() is True
    assert set(overlap.leaked_eval_speakers) == {"spk_4", "spk_extra"}

    with pytest.raises(ValueError, match="duration"):
        audit_aralas_corpus([{"id": "bad", "split": "train", "duration": None}])


# ---------------------------------------------------------------------------
# 5. Anti-Shortcut Splice Planner Tests
# ---------------------------------------------------------------------------


def _sample_donors() -> list[DonorClip]:
    return [
        # Female ~210 Hz, rate ~3.0 wps across KK, RU, EN (2 speakers/lang for mono controls).
        DonorClip(
            "kk_f1", "kk/f1.wav", "kk", "spk_kk_f1", "female", 210.0, 3.0, 3.2, "Бүгін жиналыс бар"
        ),
        DonorClip(
            "kk_f2", "kk/f2.wav", "kk", "spk_kk_f2", "female", 215.0, 3.1, 3.0, "Жобаны талқылаймыз"
        ),
        DonorClip(
            "ru_f1",
            "ru/f1.wav",
            "ru",
            "spk_ru_f1",
            "female",
            205.0,
            2.9,
            2.8,
            "Давайте проверим релиз",
        ),
        DonorClip(
            "ru_f2",
            "ru/f2.wav",
            "ru",
            "spk_ru_f2",
            "female",
            212.0,
            3.05,
            3.1,
            "Сервер работает стабильно",
        ),
        DonorClip(
            "en_f1",
            "en/f1.wav",
            "en",
            "spk_en_f1",
            "female",
            208.0,
            3.0,
            2.5,
            "We need to deploy today",
        ),
        DonorClip(
            "en_f2",
            "en/f2.wav",
            "en",
            "spk_en_f2",
            "female",
            214.0,
            2.95,
            2.7,
            "Check the pipeline logs",
        ),
        # Incompatible male / high-rate / far-F0 donors (should never match female cluster).
        DonorClip(
            "kk_m1", "kk/m1.wav", "kk", "spk_kk_m1", "male", 115.0, 3.0, 3.0, "Ертең кездесеміз"
        ),
        DonorClip(
            "ru_f_fast",
            "ru/ff.wav",
            "ru",
            "spk_ru_ff",
            "female",
            210.0,
            5.5,
            2.0,
            "Очень быстрая речь",
        ),
        DonorClip(
            "en_f_high",
            "en/fh.wav",
            "en",
            "spk_en_fh",
            "female",
            280.0,
            3.0,
            2.0,
            "Very high pitch voice",
        ),
    ]


def test_splice_planner_enforces_mono_controls_matching_and_determinism() -> None:
    donors = _sample_donors()
    cfg = SplicePlanConfig(
        seed=123,
        target_cs_pairs=10,
        min_mono_to_cs_ratio=1.0,
        max_f0_diff_hz=20.0,
        max_rate_ratio=1.15,
        boundary_mode=BoundaryMode.NATURAL_PAUSE,
    )
    plan_a = plan_splices(donors, cfg)
    plan_b = plan_splices(donors, cfg)
    assert plan_a == plan_b

    # Only 3 distinct-speaker mono pairs exist (kk_f1+kk_f2, ru_f1+ru_f2, en_f1+en_f2),
    # so planner MUST cap CS pairs to 3 to preserve >= 1:1 anti-shortcut invariant!
    assert plan_a.cs_count == 3
    assert plan_a.mono_control_count == 3
    assert plan_a.mono_to_cs_ratio >= 1.0

    for recipe in plan_a.recipes:
        assert recipe.cs_scope == "inter_or_intra_sentential"
        assert recipe.f0_diff_hz <= 20.0
        assert recipe.rate_ratio <= 1.15
        assert recipe.gender == "female"
        assert recipe.speaker_a != recipe.speaker_b
        assert recipe.boundary.mode is BoundaryMode.NATURAL_PAUSE
        assert 50.0 <= recipe.boundary.room_tone_ms <= 120.0
        assert 10.0 <= recipe.boundary.fade_out_ms <= 15.0
        assert 10.0 <= recipe.boundary.fade_in_ms <= 15.0
        assert recipe.boundary.cross_fade_ms == 0.0
        assert recipe.donor_a_id not in ("kk_m1", "ru_f_fast", "en_f_high")
        assert recipe.donor_b_id not in ("kk_m1", "ru_f_fast", "en_f_high")


def test_splice_planner_cross_fade_mode_and_mutual_exclusivity() -> None:
    donors = _sample_donors()
    cfg = SplicePlanConfig(
        seed=7,
        target_cs_pairs=3,
        boundary_mode=BoundaryMode.CROSS_FADE,
    )
    plan = plan_splices(donors, cfg)
    assert plan.mono_control_count >= plan.cs_count
    for recipe in plan.recipes:
        assert recipe.boundary.mode is BoundaryMode.CROSS_FADE
        assert 15.0 <= recipe.boundary.cross_fade_ms <= 30.0
        assert recipe.boundary.room_tone_ms == 0.0
        assert recipe.boundary.fade_out_ms == 0.0
        assert recipe.boundary.fade_in_ms == 0.0

    # Directly verify BoundarySpec rejects mixing natural_pause and cross_fade parameters.
    with pytest.raises(ValueError, match="mutually exclusive"):
        BoundarySpec(
            mode=BoundaryMode.NATURAL_PAUSE,
            fade_out_ms=12.0,
            room_tone_ms=80.0,
            fade_in_ms=12.0,
            cross_fade_ms=20.0,
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        BoundarySpec(
            mode=BoundaryMode.CROSS_FADE,
            room_tone_ms=60.0,
            cross_fade_ms=20.0,
        )


def test_splice_planner_rejects_invalid_ratio_or_missing_controls() -> None:
    with pytest.raises(ValueError, match=">= 1.0"):
        SplicePlanConfig(min_mono_to_cs_ratio=0.5)

    # Only 1 speaker per language -> 0 valid distinct-speaker mono controls -> must raise!
    one_per_lang = [
        DonorClip("kk_1", "kk/1.wav", "kk", "spk_kk", "female", 210.0, 3.0, 3.0, "Сәлем"),
        DonorClip("ru_1", "ru/1.wav", "ru", "spk_ru", "female", 212.0, 3.0, 3.0, "Привет"),
    ]
    with pytest.raises(SplicePlanningError, match="monolingual negative control"):
        plan_splices(one_per_lang, SplicePlanConfig(target_cs_pairs=1))


def test_splice_planner_m3_l2_ieee754_per_lang_controls_and_mixed_gender() -> None:
    # Coerce string boundary_mode and reject path traversal in DonorClip.audio_path.
    coerced_cfg = SplicePlanConfig(boundary_mode="cross_fade")  # type: ignore[arg-type]
    assert coerced_cfg.boundary_mode is BoundaryMode.CROSS_FADE
    with pytest.raises(ManifestValidationError):
        DonorClip("bad", "../../etc/passwd", "kk", "s1", "female", 200.0, 3.0, 2.0, "hi")

    # Per-language control coverage: EN has only 1 speaker (0 EN mono controls),
    # while KK and RU have 2 speakers each -> planner must emit ONLY KK<->RU CS splices!
    donors_no_en_mono = [
        DonorClip("kk1", "kk/1.wav", "kk", "spk_kk1", "female", 210.0, 3.0, 2.5, "Сәлем"),
        DonorClip("kk2", "kk/2.wav", "kk", "spk_kk2", "female", 212.0, 3.0, 2.5, "Қалың қалай"),
        DonorClip("ru1", "ru/1.wav", "ru", "spk_ru1", "female", 208.0, 3.0, 2.5, "Привет"),
        DonorClip("ru2", "ru/2.wav", "ru", "spk_ru2", "female", 214.0, 3.0, 2.5, "Как дела"),
        DonorClip("en1", "en/1.wav", "en", "spk_en1", "female", 210.0, 3.0, 2.5, "Hello"),
    ]
    plan = plan_splices(donors_no_en_mono, SplicePlanConfig(seed=9, target_cs_pairs=5))
    assert plan.cs_count == 2
    assert plan.mono_control_count == 2
    for r in plan.recipes:
        assert "en" not in (r.lang_a, r.lang_b)

    # Exact rational arithmetic handles IEEE-754 boundary (187 controls @ 1.1 -> 170 CS).
    # C(12, 2) + C(12, 2) + C(11, 2) = 66 + 66 + 55 = 187 exact mono controls.
    large_donors: list[DonorClip] = []
    for i in range(12):
        large_donors.append(
            DonorClip(f"kk_{i}", f"kk/{i}.wav", "kk", f"skk_{i}", "female", 210.0, 3.0, 2.0, "сөз")
        )
    for i in range(12):
        large_donors.append(
            DonorClip(
                f"ru_{i}", f"ru/{i}.wav", "ru", f"sru_{i}", "female", 210.0, 3.0, 2.0, "слово"
            )
        )
    for i in range(11):
        large_donors.append(
            DonorClip(f"en_{i}", f"en/{i}.wav", "en", f"sen_{i}", "female", 210.0, 3.0, 2.0, "word")
        )
    plan_ratio = plan_splices(
        large_donors,
        SplicePlanConfig(
            seed=1,
            target_cs_pairs=200,
            min_mono_to_cs_ratio=1.1,
        ),
    )
    assert plan_ratio.cs_count == 170
    assert plan_ratio.mono_control_count == 187

    # Mixed gender labeling when require_same_gender=False.
    mixed_donors = [
        DonorClip("kk_f", "kk/f.wav", "kk", "skk_f", "female", 160.0, 3.0, 2.0, "Сәлем"),
        DonorClip("kk_m", "kk/m.wav", "kk", "skk_m", "male", 155.0, 3.0, 2.0, "Қалайсың"),
        DonorClip("ru_f", "ru/f.wav", "ru", "sru_f", "female", 162.0, 3.0, 2.0, "Привет"),
        DonorClip("ru_m", "ru/m.wav", "ru", "sru_m", "male", 152.0, 3.0, 2.0, "Хорошо"),
    ]
    mixed_plan = plan_splices(
        mixed_donors,
        SplicePlanConfig(
            seed=5,
            target_cs_pairs=4,
            require_same_gender=False,
            max_f0_diff_hz=20.0,
            language_pairs=(("kk", "ru"),),
        ),
    )
    assert any("+" in r.gender for r in mixed_plan.recipes)
