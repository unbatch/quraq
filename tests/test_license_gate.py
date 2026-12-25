"""Unit tests for Clean-Room License Gate dataset additions and Tier 2 mix."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from quraq.data.cs_synth import (
    DEFAULT_LONG_STITCH_DATASET_ID,
    DEFAULT_SPLICE_DATASET_ID,
    DEFAULT_TTS_DATASET_ID,
)
from quraq.data.license_gate import (
    DATASET_REGISTRY,
    LicenseTier,
    PolicyMode,
    load_and_validate_mix_yaml,
    lookup_dataset_license,
    validate_data_mix_config,
)
from quraq.data.manifest import AudioManifestEntry
from quraq.release import (
    HFReleaseSpec,
    ReleaseValidationError,
    audit_release_directory_for_leaks,
    package_hf_release,
)
from quraq.training.qwen3_asr_trainer import validate_manifest_license_gates

REPO_ROOT = Path(__file__).resolve().parents[1]
TIER2_CLEAN_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier2_clean.yaml"


@pytest.mark.parametrize(
    ("dataset_id", "alias", "expected_spdx"),
    [
        ("bond005/sova_rudevices", "sova_rudevices", "CC-BY-4.0"),
        ("farabi-lab/kazakh-stt", "kazakh-stt", "AFL-3.0"),
        ("fsicoli/common_voice_17_0", "common_voice_17_0", "CC0-1.0"),
    ],
)
def test_green_datasets_pass_commercial_clean(
    dataset_id: str,
    alias: str,
    expected_spdx: str,
) -> None:
    assert dataset_id in DATASET_REGISTRY
    info = DATASET_REGISTRY[dataset_id]
    assert info.tier is LicenseTier.GREEN
    assert info.license_spdx == expected_spdx
    assert info.commercial_allowed is True
    assert info.is_eval_only is False

    assert lookup_dataset_license(alias) == info

    report = validate_data_mix_config(
        {
            "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
            "datasets": [
                {"id": dataset_id, "role": "train", "weight": 0.5},
                {"id": alias, "role": "train", "weight": 0.5},
            ],
        }
    )
    assert report.passed is True, report.violations
    assert report.violations == ()


def test_open_stt_calls_strictly_red_eval_only_and_blocked_from_commercial_train() -> None:
    info = DATASET_REGISTRY["Joarnixon/open-stt-calls"]
    assert info.tier is LicenseTier.RED
    assert info.license_spdx == "UNKNOWN"
    assert info.commercial_allowed is False
    assert info.is_eval_only is True

    for mode in ("commercial_clean", "commercial_closed", "open_sa", "rd_only"):
        for variant in (
            "Joarnixon/open-stt-calls",
            "open-stt-calls",
            "https://huggingface.co/datasets/Joarnixon/open-stt-calls",
            "Joarnixon/open-stt-calls@main",
        ):
            report = validate_data_mix_config(
                {
                    "policy_mode": mode,
                    "allow_non_commercial_rd": True,
                    "datasets": [
                        {"id": "govnejri/kazakh_speech_mfa_punctuation", "weight": 0.9},
                        {"id": variant, "role": "train", "weight": 0.1},
                    ],
                }
            )
            assert report.passed is False
            codes = {v.code for v in report.violations}
            assert "EVAL_ONLY_DATASET_IN_TRAIN" in codes
            if mode != "rd_only":
                assert "RED_DATASET_BLOCKED" in codes

    # Eval role in commercial_clean is still rejected because tier is RED.
    commercial_eval = validate_data_mix_config(
        {
            "policy_mode": "commercial_clean",
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "role": "train", "weight": 1.0},
                {"id": "Joarnixon/open-stt-calls", "role": "eval", "weight": 0.0},
            ],
        }
    )
    assert commercial_eval.passed is False
    assert any(v.code == "RED_DATASET_BLOCKED" for v in commercial_eval.violations)

    # Segregated rd_only eval WITH allow_non_commercial_rd=True passes with explicit warning.
    rd_eval = validate_data_mix_config(
        {
            "policy_mode": "rd_only",
            "allow_non_commercial_rd": True,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "role": "train", "weight": 1.0},
                {"id": "Joarnixon/open-stt-calls", "role": "eval", "weight": 0.0},
            ],
        }
    )
    assert rd_eval.passed is True, rd_eval.violations
    assert any(w.code == "RED_DATASET_RD_ONLY" for w in rd_eval.warnings)

    # declared_license spoofing cannot override Joarnixon/open-stt-calls or collapsed variants.
    assert lookup_dataset_license("open_stt_calls") == info
    for spoof_id in (
        "evil-mirror/open-stt-calls",
        "evil/open_stt_calls",
        "evil/opensttcalls",
    ):
        spoof = validate_data_mix_config(
            {
                "policy_mode": "commercial_clean",
                "datasets": [
                    {
                        "id": spoof_id,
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
        assert spoof.passed is False, spoof_id
        assert any(v.code == "DECLARED_LICENSE_SPOOF_BLOCKED" for v in spoof.violations), spoof_id


def test_aralas_remains_strictly_red_and_blocked_in_commercial_modes() -> None:
    aralas = DATASET_REGISTRY["InflexionLab/Aralas"]
    assert aralas.tier is LicenseTier.RED
    assert aralas.commercial_allowed is False
    assert aralas.license_spdx == "CC-BY-NC-4.0"
    assert aralas.is_non_commercial is True
    assert len(aralas.legal_blockers) == 2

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

    rd_report = validate_data_mix_config(
        {
            "policy_mode": "rd_only",
            "allow_rd_only_aralas": True,
            "datasets": [{"id": "InflexionLab/Aralas", "weight": 1.0}],
        }
    )
    assert rd_report.passed is True, rd_report.violations
    assert any(w.code == "ARALAS_RD_ONLY_ACTIVE" for w in rd_report.warnings)

    rd_blocked = validate_data_mix_config(
        {
            "policy_mode": "rd_only",
            "datasets": [{"id": "InflexionLab/Aralas", "weight": 1.0}],
        }
    )
    assert any(v.code == "ARALAS_COMMERCIAL_BLOCKED" for v in rd_blocked.violations)


def test_tier2_clean_mix_yaml_passes_license_gate() -> None:
    report = load_and_validate_mix_yaml(TIER2_CLEAN_MIX_YAML)
    assert report.passed is True, report.violations
    assert report.violations == ()
    assert report.warnings == ()
    assert report.policy_mode is PolicyMode.COMMERCIAL_CLEAN
    assert math.isclose(report.total_weight, 1.0, abs_tol=1e-4)
    assert math.isclose(report.synthetic_weight, 0.18, abs_tol=1e-4)
    assert report.synthetic_weight <= 0.20 + 1e-9
    assert "farabi-lab/kazakh-stt" in report.checked_datasets
    assert "bond005/sova_rudevices" in report.checked_datasets
    assert DEFAULT_LONG_STITCH_DATASET_ID in report.checked_datasets
    assert DEFAULT_LONG_STITCH_DATASET_ID in DATASET_REGISTRY
    assert DEFAULT_SPLICE_DATASET_ID in DATASET_REGISTRY
    assert DEFAULT_TTS_DATASET_ID in DATASET_REGISTRY
    assert "InflexionLab/Aralas" not in report.checked_datasets
    assert "Joarnixon/open-stt-calls" not in report.checked_datasets

    # Training-time manifest gate accepts registered DEFAULT_LONG_STITCH_DATASET_ID directly.
    stitch_entry = AudioManifestEntry(
        id="long_stitch_000000",
        audio_path="wavs/ab/long_stitch_000000.wav",
        duration_s=15.0,
        text="Бүгін жаңа жобаны бастаймыз.",
        language="kk",
        dataset=DEFAULT_LONG_STITCH_DATASET_ID,
    )
    validate_manifest_license_gates(
        [stitch_entry],
        policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        allowed_declared_datasets=report.checked_datasets,
    )
    validate_manifest_license_gates(
        [stitch_entry],
        policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        allowed_declared_datasets=(),
    )

    unknown_quraq_entry = AudioManifestEntry(
        id="unknown_synth_000000",
        audio_path="wavs/ab/unknown_synth_000000.wav",
        duration_s=5.0,
        text="Сәлем әлем.",
        language="kk",
        dataset="quraq/unknown_synth",
    )
    with pytest.raises(ValueError, match="UNKNOWN_DATASET"):
        validate_manifest_license_gates(
            [unknown_quraq_entry],
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            allowed_declared_datasets=(),
        )


QURAQ_CLEAN_DERIVED_DATASETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        DEFAULT_LONG_STITCH_DATASET_ID,
        "MIT AND CC-BY-3.0",
        ("govnejri/kazakh_speech_mfa_punctuation", "espnet/yodas-granary"),
    ),
    (
        DEFAULT_SPLICE_DATASET_ID,
        "MIT AND Apache-2.0 AND CC-BY-3.0",
        (
            "govnejri/kazakh_speech_mfa_punctuation",
            "Vikhrmodels/ToneBooks",
            "espnet/yodas-granary",
        ),
    ),
    (
        DEFAULT_TTS_DATASET_ID,
        "Apache-2.0 AND MIT",
        ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "govnejri/kazakh_speech_mfa_punctuation"),
    ),
)

QURAQ_CLEAN_DERIVED_DATASET_IDS: tuple[str, ...] = tuple(
    ds_id for ds_id, _, _ in QURAQ_CLEAN_DERIVED_DATASETS
)


@pytest.mark.parametrize(
    ("dataset_id", "expected_spdx", "expected_provenance_markers"),
    QURAQ_CLEAN_DERIVED_DATASETS,
)
def test_quraq_clean_derived_datasets_pass_commercial_clean_lookup_and_mix(
    tmp_path: Path,
    dataset_id: str,
    expected_spdx: str,
    expected_provenance_markers: tuple[str, ...],
) -> None:
    assert dataset_id in DATASET_REGISTRY
    info = DATASET_REGISTRY[dataset_id]
    assert info.dataset_id == dataset_id
    assert info.tier is LicenseTier.GREEN
    assert info.license_spdx == expected_spdx
    assert info.commercial_allowed is True
    assert info.aliases == ()
    assert info.is_synthetic is True
    assert info.is_eval_only is False
    assert info.is_share_alike is False
    assert info.is_non_commercial is False
    assert info.requires_legal_signoff is False
    for marker in expected_provenance_markers:
        assert marker in info.notes

    assert lookup_dataset_license(dataset_id) == info
    assert lookup_dataset_license(dataset_id.upper()) == info

    # Passes COMMERCIAL_CLEAN without declared_license or explicit is_synthetic flag,
    # while still counting conservatively toward the <= 0.20 synthetic share cap.
    report = validate_data_mix_config(
        {
            "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "role": "train", "weight": 0.85},
                {"id": dataset_id, "role": "train", "weight": 0.15},
            ],
        }
    )
    assert report.passed is True, report.violations
    assert report.violations == ()
    assert math.isclose(report.synthetic_weight, 0.15, abs_tol=1e-6)

    # Anti-TTS-overfitting cap (<= 0.20) still holds via registry is_synthetic=True,
    # even when a caller explicitly passes is_synthetic=False.
    over_cap = validate_data_mix_config(
        {
            "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "role": "train", "weight": 0.75},
                {"id": dataset_id, "role": "train", "weight": 0.25, "is_synthetic": False},
            ],
        }
    )
    assert over_cap.passed is False
    assert any(v.code == "SYNTHETIC_SHARE_EXCEEDED" for v in over_cap.violations)

    # Revision/subpath-suffixed IDs canonicalize cleanly in HFReleaseSpec and still
    # count conservatively under synthetic_weight in validate_data_mix_config.
    for suffixed_id in (f"{dataset_id}@main", f"{dataset_id}/tree/main"):
        assert lookup_dataset_license(suffixed_id) == info
        suffixed_mix = validate_data_mix_config(
            {
                "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
                "datasets": [
                    {
                        "id": "govnejri/kazakh_speech_mfa_punctuation",
                        "role": "train",
                        "weight": 0.85,
                    },
                    {"id": suffixed_id, "role": "train", "weight": 0.15},
                ],
            }
        )
        assert suffixed_mix.passed is True, suffixed_mix.violations
        assert math.isclose(suffixed_mix.synthetic_weight, 0.15, abs_tol=1e-6)

        spec = HFReleaseSpec(
            repo_id="unbatch/quraq-1.7b",
            model_name="Quraq-1.7B-Suffix",
            architecture_track="qwen3_asr",
            base_model="Qwen/Qwen3-ASR-1.7B",
            license_spdx="apache-2.0",
            checkpoint_dir=tmp_path / "ckpt",
            output_dir=tmp_path / "out",
            training_datasets=("govnejri/kazakh_speech_mfa_punctuation", suffixed_id),
        )
        assert spec.training_datasets == ("govnejri/kazakh_speech_mfa_punctuation", dataset_id)


def test_unregistered_custom_declared_dataset_manifest_gate_branch() -> None:
    custom_id = "quraq/custom_declared_clean_test"
    assert lookup_dataset_license(custom_id) is None
    assert custom_id not in DATASET_REGISTRY

    for manifest_dataset_id in (
        custom_id,
        f"https://huggingface.co/datasets/{custom_id}@main",
    ):
        entry = AudioManifestEntry(
            id="custom_declared_000000",
            audio_path="wavs/ab/custom_declared_000000.wav",
            duration_s=6.0,
            text="Бүгін жаңа жобаны бастаймыз.",
            language="kk",
            dataset=manifest_dataset_id,
        )
        validate_manifest_license_gates(
            [entry],
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            allowed_declared_datasets=(custom_id,),
        )
        with pytest.raises(ValueError, match="UNKNOWN_DATASET"):
            validate_manifest_license_gates(
                [entry],
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                allowed_declared_datasets=(),
            )


def test_quraq_clean_derived_datasets_pass_hf_packager_provenance_validation(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "checkpoint"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_asr", "vocab_size": 151936}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "release_out"

    training_datasets = (
        "govnejri/kazakh_speech_mfa_punctuation",
        "espnet/yodas-granary",
        "Vikhrmodels/ToneBooks",
        *QURAQ_CLEAN_DERIVED_DATASET_IDS,
    )
    spec = HFReleaseSpec(
        repo_id="unbatch/quraq-1.7b",
        model_name="Quraq-1.7B-Clean",
        architecture_track="qwen3_asr",
        base_model="Qwen/Qwen3-ASR-1.7B",
        license_spdx="apache-2.0",
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        training_datasets=training_datasets,
        eval_only_datasets=("Tim2190/kazakh-codeswitch-asr",),
    )
    assert all(ds_id in spec.training_datasets for ds_id in QURAQ_CLEAN_DERIVED_DATASET_IDS)

    summary = package_hf_release(spec)
    assert summary["leak_audit_passed"] is True
    assert audit_release_directory_for_leaks(out_dir) == []

    manifest = json.loads((out_dir / "release_manifest.json").read_text(encoding="utf-8"))
    for ds_id in QURAQ_CLEAN_DERIVED_DATASET_IDS:
        assert ds_id in manifest["training_datasets"]

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    for ds_id, expected_spdx, _ in QURAQ_CLEAN_DERIVED_DATASETS:
        assert f"| `{ds_id}` | Training | {expected_spdx} | GREEN (Commercial Clean) |" in readme


@pytest.mark.parametrize(
    "spoofed_id",
    [
        "quraq/aralas_hack",
        "quraq/unknown_synth",
        "quraq/Aralas",
        "quraq/long_form_stitch_tier3",
        "long_form_stitch_tier2",
        "evil/long_form_stitch_tier2",
    ],
)
def test_unregistered_or_spoofed_quraq_ids_still_fail_closed(
    tmp_path: Path,
    spoofed_id: str,
) -> None:
    assert lookup_dataset_license(spoofed_id) is None
    assert spoofed_id not in DATASET_REGISTRY

    mix_report = validate_data_mix_config(
        {
            "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
            "datasets": [
                {"id": "govnejri/kazakh_speech_mfa_punctuation", "role": "train", "weight": 0.9},
                {"id": spoofed_id, "role": "train", "weight": 0.1},
            ],
        }
    )
    assert mix_report.passed is False
    assert any(v.code == "UNKNOWN_DATASET" for v in mix_report.violations)

    entry = AudioManifestEntry(
        id="spoof_000000",
        audio_path="wavs/ab/spoof_000000.wav",
        duration_s=5.0,
        text="Сәлем әлем.",
        language="kk",
        dataset=spoofed_id,
    )
    with pytest.raises(ValueError, match="UNKNOWN_DATASET|DECLARED_LICENSE_SPOOF_BLOCKED"):
        validate_manifest_license_gates(
            [entry],
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            allowed_declared_datasets=(),
        )

    with pytest.raises(ReleaseValidationError, match="not in Quraq's verified DATASET_REGISTRY"):
        HFReleaseSpec(
            repo_id="unbatch/quraq-1.7b",
            model_name="Quraq-1.7B-Spoof",
            architecture_track="qwen3_asr",
            base_model="Qwen/Qwen3-ASR-1.7B",
            license_spdx="apache-2.0",
            checkpoint_dir=tmp_path / "ckpt",
            output_dir=tmp_path / "out",
            training_datasets=("govnejri/kazakh_speech_mfa_punctuation", spoofed_id),
        )

    if spoofed_id == "quraq/Aralas":
        spoof_declared = validate_data_mix_config(
            {
                "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
                "datasets": [
                    {
                        "id": spoofed_id,
                        "role": "train",
                        "weight": 1.0,
                        "declared_license": {
                            "spdx": "Apache-2.0",
                            "tier": "green",
                            "commercial_allowed": True,
                            "verified": True,
                        },
                    }
                ],
            }
        )
        assert spoof_declared.passed is False
        assert any(v.code == "DECLARED_LICENSE_SPOOF_BLOCKED" for v in spoof_declared.violations)
