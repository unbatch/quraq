"""Unit, security, and regression tests for Quraq Clean-Room HF release packager."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import stat
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from quraq.release import (
    HFReleaseSpec,
    ReleaseSecurityError,
    ReleaseValidationError,
    audit_release_directory_for_leaks,
    package_hf_release,
    render_hf_model_card,
    upload_release_to_hf,
)


def _make_safetensors_bytes(
    metadata: dict[str, Any], payload: bytes = b"\x00\x01\x02\x03"
) -> bytes:
    header_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    return len(header_bytes).to_bytes(8, byteorder="little", signed=False) + header_bytes + payload


def _make_mock_benchmark_report(
    *,
    wer: float = 0.0812,
    cer: float = 0.0234,
    ms_wer: float = 0.0751,
    sp_wer_w1: float | None = 0.1125,
    iw_wer: float | None = 0.1450,
    script_accuracy: float | None = 0.9625,
    pc_combined_f1: float | None = 0.8840,
    rtfx: float | None = 42.5,
    num_samples: int = 120,
) -> dict[str, Any]:
    return {
        "strict": {
            "wer": wer,
            "cer": cer,
            "ms_wer": ms_wer,
            "sp_wer_w0": 0.1010,
            "sp_wer_w1": sp_wer_w1,
            "iw_wer": iw_wer,
            "iw_cer": 0.0410,
            "wer_kk": 0.0780,
            "wer_ru": 0.0850,
            "wer_en": 0.0910,
            "ref_words": 1500,
            "ref_chars": 9200,
            "ms_ref_tokens": 1620,
            "switch_points": 95,
            "sp_w0_ref_words": 180,
            "sp_w1_ref_words": 340,
            "iw_ref_words": 62,
            "lang_counts": {"kk": 800, "ru": 500, "en": 200},
        },
        "script_agnostic": {
            "wer": wer * 0.9,
            "cer": cer * 0.9,
            "ms_wer": ms_wer * 0.9,
            "sp_wer_w0": 0.0900,
            "sp_wer_w1": 0.1000,
            "iw_wer": 0.1200,
            "iw_cer": 0.0350,
            "wer_kk": 0.0700,
            "wer_ru": 0.0780,
            "wer_en": 0.0820,
            "ref_words": 1500,
            "ref_chars": 9200,
            "ms_ref_tokens": 1620,
            "switch_points": 95,
            "sp_w0_ref_words": 180,
            "sp_w1_ref_words": 340,
            "iw_ref_words": 62,
            "lang_counts": {"kk": 800, "ru": 500, "en": 200},
        },
        "script_accuracy": script_accuracy,
        "script_accuracy_correct": 77,
        "script_accuracy_total": 80,
        "pc_f1": {
            "punctuation_micro_f1": 0.8700,
            "punctuation_macro_f1": 0.8400,
            "capitalization_f1": 0.9000,
            "combined_f1": pc_combined_f1,
            "per_punct_f1": {".": 0.91, ",": 0.82, "?": 0.88, "!": 0.75, "-": 0.84},
        },
        "num_samples": num_samples,
        "pronunciation_map_version": "1.0.0",
        "benchmark": {
            "model_id": "unbatch/quraq-1.7b",
            "backend": "qwen3_asr",
            "manifest_path": "eval/kk_ru_cs_test.jsonl",
            "num_samples": num_samples,
            "total_audio_s": 637.5,
            "wall_time_s": 15.0,
            "rtfx": rtfx,
            "num_devices": 1,
            "devices": ["cuda:0"],
            "batch_size": 16,
            "max_new_tokens": 512,
            "language": None,
        },
    }


def _create_mock_checkpoint(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_asr", "vocab_size": 151936}, indent=2) + "\n",
        encoding="utf-8",
    )
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (ckpt_dir / "model.safetensors").write_bytes(
        _make_safetensors_bytes({"__metadata__": {"format": "pt"}}, b"\x00\xffWEIGHTBYTES")
    )
    nested = ckpt_dir / "tokenizer"
    nested.mkdir(exist_ok=True)
    (nested / "vocab.json").write_text('{"hello": 0}\n', encoding="utf-8")


def _make_valid_spec(
    tmp_path: Path,
    *,
    model_name: str = "Quraq-1.7B-v1.1",
    architecture_track: str = "qwen3_asr",
    license_spdx: str = "apache-2.0",
    benchmark_reports: dict[str, Path] | None = None,
    training_datasets: tuple[str, ...] = (
        "issai/Kazakh_Speech_Corpus_2",
        "Vikhrmodels/ToneBooks",
        "openslr/librispeech_asr",
    ),
    eval_only_datasets: tuple[str, ...] = (
        "Tim2190/kazakh-codeswitch-asr",
        "google/fleurs",
        "InflexionLab/Aralas",
    ),
    copy_weights: bool = False,
) -> HFReleaseSpec:
    ckpt_dir = tmp_path / "checkpoint"
    out_dir = tmp_path / "release_out"
    return HFReleaseSpec(
        repo_id="unbatch/quraq-1.7b",
        model_name=model_name,
        architecture_track=architecture_track,  # type: ignore[arg-type]
        base_model="Qwen/Qwen3-ASR-1.7B",
        license_spdx=license_spdx,  # type: ignore[arg-type]
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        benchmark_reports=benchmark_reports if benchmark_reports is not None else {},
        training_datasets=training_datasets,
        eval_only_datasets=eval_only_datasets,
        training_hours=1850.0,
        version="1.1.0",
        copy_weights=copy_weights,
    )


def _rewrite_sha256sums(release_dir: Path) -> None:
    entries: list[str] = []
    for root_str, dirnames, filenames in os.walk(release_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(root_str)
        for fname in filenames:
            fpath = cur / fname
            rel = fpath.relative_to(release_dir).as_posix()
            if rel == "SHA256SUMS.txt":
                continue
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
            entries.append(f"{digest}  {rel}")
    entries.sort(key=lambda line: line.split("  ", 1)[1])
    (release_dir / "SHA256SUMS.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Clean-Room & Spec Validation Gate Tests
# ---------------------------------------------------------------------------


class TestHFReleaseSpecValidation:
    def test_valid_spec_passes_clean_room_and_canonicalizes(self, tmp_path: Path) -> None:
        raw_reports = {" dev_cs ": tmp_path / "bench.json"}
        spec = _make_valid_spec(
            tmp_path,
            model_name="  Quraq-1.7B-v1.1  ",
            benchmark_reports=raw_reports,
            training_datasets=("KSC2", "Vikhrmodels/ToneBooks"),
            eval_only_datasets=("  fleurs  ",),
        )
        assert spec.repo_id == "unbatch/quraq-1.7b"
        assert spec.model_name == "Quraq-1.7B-v1.1"
        assert spec.training_datasets == (
            "issai/Kazakh_Speech_Corpus_2",
            "Vikhrmodels/ToneBooks",
        )
        assert spec.eval_only_datasets == ("FLEURS",)
        assert "dev_cs" in spec.benchmark_reports

        # Mutating caller dict or spec.benchmark_reports must not work.
        raw_reports["injected"] = tmp_path / "evil.json"
        assert "injected" not in spec.benchmark_reports
        with pytest.raises(TypeError):
            spec.benchmark_reports["x"] = tmp_path / "x.json"
        with pytest.raises(TypeError):
            del spec.benchmark_reports["dev_cs"]
        with pytest.raises(TypeError):
            spec.benchmark_reports.pop("dev_cs")
        with pytest.raises(TypeError):
            spec.benchmark_reports.popitem()
        with pytest.raises(TypeError):
            spec.benchmark_reports.clear()
        with pytest.raises(TypeError):
            spec.benchmark_reports.update({"a": tmp_path / "a.json"})
        with pytest.raises(TypeError):
            spec.benchmark_reports.setdefault("b", tmp_path / "b.json")
        with pytest.raises(TypeError):
            spec.benchmark_reports |= {"c": tmp_path / "c.json"}

        # dataclasses.asdict(spec) and copy.deepcopy(spec) must succeed cleanly.
        as_dict = dataclasses.asdict(spec)
        assert as_dict["repo_id"] == "unbatch/quraq-1.7b"
        assert as_dict["benchmark_reports"] == {"dev_cs": tmp_path / "bench.json"}
        deep_copied = copy.deepcopy(spec)
        assert deep_copied == spec
        assert deep_copied.benchmark_reports is not spec.benchmark_reports
        with pytest.raises(TypeError):
            deep_copied.benchmark_reports["z"] = tmp_path / "z.json"

    def test_base_model_alias_canonicalizes_to_registry_id(self, tmp_path: Path) -> None:
        spec = HFReleaseSpec(
            repo_id="unbatch/quraq-1.7b",
            model_name="Quraq-Alias",
            architecture_track="qwen3_asr",
            base_model="Qwen3-ASR-1.7B",
            license_spdx="apache-2.0",
            checkpoint_dir=tmp_path / "ckpt",
            output_dir=tmp_path / "out",
            training_datasets=("issai/Kazakh_Speech_Corpus_2",),
        )
        assert spec.base_model == "Qwen/Qwen3-ASR-1.7B"

    @pytest.mark.parametrize(
        "blocked_dataset",
        [
            "InflexionLab/Aralas",
            "Aralas",
            "https://huggingface.co/datasets/InflexionLab/Aralas",
            "baisalovar/Tynda-Synth-kk-ru",
            "openslr/SLR140",
            "SberDevices/Golos",
            "FLEURS",
            "Tim2190/kazakh-codeswitch-asr",
            "unknown-org/unverified-speech",
        ],
    )
    def test_rejects_non_clean_or_eval_only_training_datasets(
        self,
        tmp_path: Path,
        blocked_dataset: str,
    ) -> None:
        with pytest.raises(ReleaseValidationError):
            _make_valid_spec(
                tmp_path,
                training_datasets=("issai/Kazakh_Speech_Corpus_2", blocked_dataset),
            )

    @pytest.mark.parametrize(
        "blocked_base_model",
        [
            "ai-sage/GigaAM-Multilingual-v2",
            "ai4kazakh/qwen3-asr",
            "k5",
            "SWivid/F5-TTS",
            "apertium/apertium-kaz",
            "unknown-vendor/unscreened-asr-1b",
            " Qwen/Qwen3-ASR-1.7B",
            "Qwen/Qwen3-ASR-1.7B ",
            "Qwen/Qwen3-ASR-1.7B#fragment",
            "Qwen/Qwen3-ASR-1.7B?rev=main",
            "Qwen/Qwen3-ASR-1.7B`bad",
            "Qwen/Qwen3-ASR-1.7B@main",
            "Qwen/Qwen3-ASR-1.7B:fp16",
            "Qwen/Qwen3-ASR-1.7B/tree/main",
            "Qwen/Qwen3-ASR-1.7B/blob/main/config.json",
            "Qwen/Qwen3-ASR-1.7B/resolve/main/model.safetensors",
            "Qwen/Qwen3-ASR-1.7B/raw/main/README.md",
            "https://huggingface.co/Qwen/Qwen3-ASR-1.7B",
            "Qwen/Qwen3-ASR-1.7B extra",
            "Qwen/Qwen3-ASR-1.7B.git",
        ],
    )
    def test_rejects_sanctioned_or_malformed_base_models(
        self,
        tmp_path: Path,
        blocked_base_model: str,
    ) -> None:
        with pytest.raises(ReleaseValidationError):
            HFReleaseSpec(
                repo_id="unbatch/quraq-1.7b",
                model_name="Quraq-Test",
                architecture_track="qwen3_asr",
                base_model=blocked_base_model,
                license_spdx="apache-2.0",
                checkpoint_dir=tmp_path / "ckpt",
                output_dir=tmp_path / "out",
                training_datasets=("issai/Kazakh_Speech_Corpus_2",),
            )

    @pytest.mark.parametrize(
        "bad_repo_id",
        [
            "noslash",
            "a/b/c",
            "../escape",
            "unbatch/..",
            "unbatch/bad name",
            "unbatch/.hidden",
            "-unbatch/quraq",
            "unbatch-/quraq",
            "unbatch/-quraq",
            "unbatch/quraq-",
            "unbatch/quraq.",
            "unbatch/quraq--v1",
            "unbatch/quraq.git",
            "unbatch/quraq.GIT",
            "",
        ],
    )
    def test_rejects_invalid_repo_ids(self, tmp_path: Path, bad_repo_id: str) -> None:
        with pytest.raises(ReleaseValidationError):
            HFReleaseSpec(
                repo_id=bad_repo_id,
                model_name="Quraq-Test",
                architecture_track="qwen3_asr",
                base_model="Qwen/Qwen3-ASR-1.7B",
                license_spdx="apache-2.0",
                checkpoint_dir=tmp_path / "ckpt",
                output_dir=tmp_path / "out",
                training_datasets=("issai/Kazakh_Speech_Corpus_2",),
            )

    @pytest.mark.parametrize(
        "bad_name",
        [
            "Quraq\tTab",
            "Quraq\x00Nul",
            "Quraq\x7fDel",
            "Quraq\u0085Nel",
            "Quraq\u2028LineSep",
            "Quraq\u2029ParaSep",
            "Quraq\nInjected",
        ],
    )
    def test_rejects_control_chars_and_unicode_line_breaks(
        self,
        tmp_path: Path,
        bad_name: str,
    ) -> None:
        with pytest.raises(ReleaseValidationError, match="control characters"):
            _make_valid_spec(tmp_path, model_name=bad_name)

    def test_rejects_overlap_between_training_and_eval_only(self, tmp_path: Path) -> None:
        with pytest.raises(ReleaseValidationError, match="cannot appear in both"):
            _make_valid_spec(
                tmp_path,
                training_datasets=("issai/Kazakh_Speech_Corpus_2",),
                eval_only_datasets=("KSC2",),
            )

    def test_rejects_empty_training_datasets(self, tmp_path: Path) -> None:
        with pytest.raises(ReleaseValidationError, match="non-empty tuple"):
            _make_valid_spec(tmp_path, training_datasets=())


# ---------------------------------------------------------------------------
# 2. Model Card Rendering Tests
# ---------------------------------------------------------------------------


class TestModelCardRendering:
    @pytest.mark.parametrize(
        ("track", "expected_snippet_marker", "forbidden_snippet_marker"),
        [
            ("qwen3_asr", "Qwen3ASRModel.from_pretrained", "nemo.collections"),
            ("salm", "QuraqSALMRuntime.from_pretrained", "nemo.collections"),
            ("stream", "QuraqStreamModelRuntime.from_pretrained", "AutoModelForSpeechSeq2Seq"),
        ],
    )
    def test_render_model_card_frontmatter_metrics_and_tracks(
        self,
        tmp_path: Path,
        track: str,
        expected_snippet_marker: str,
        forbidden_snippet_marker: str,
    ) -> None:
        spec = _make_valid_spec(tmp_path, architecture_track=track, license_spdx="cc-by-4.0")
        benchmarks = {
            "fleurs_kk": _make_mock_benchmark_report(
                wer=0.0645,
                cer=0.0189,
                ms_wer=0.0601,
                sp_wer_w1=None,
                iw_wer=None,
                script_accuracy=None,
                pc_combined_f1=0.9120,
                rtfx=55.25,
                num_samples=412,
            ),
            "tim2190_cs": _make_mock_benchmark_report(
                wer=0.0912,
                cer=0.0315,
                ms_wer=0.0840,
                sp_wer_w1=0.1150,
                iw_wer=0.1320,
                script_accuracy=0.9600,
                pc_combined_f1=0.8750,
                rtfx=41.0,
                num_samples=31,
            ),
        }

        card = render_hf_model_card(spec, benchmarks)

        assert card.startswith("---\n")
        end_idx = card.find("\n---\n", 4)
        assert end_idx != -1
        frontmatter = yaml.safe_load(card[4:end_idx])
        assert frontmatter["language"] == ["kk", "ru", "en"]
        assert frontmatter["license"] == "cc-by-4.0"
        assert frontmatter["base_model"] == "Qwen/Qwen3-ASR-1.7B"
        assert frontmatter["pipeline_tag"] == "automatic-speech-recognition"
        for expected_tag in (
            "quraq",
            "speech-to-text",
            "code-switching",
            "kazakh",
            "russian",
            "english",
            "clean-room",
        ):
            assert expected_tag in frontmatter["tags"]

        expected_fleurs = (
            "| **fleurs_kk** | 6.45% | 1.89% | 6.01% | N/A | N/A | N/A | 91.20% | 55.25x | 412 |"
        )
        expected_tim = (
            "| **tim2190_cs** | 9.12% | 3.15% | 8.40% | 11.50% | 13.20% | 96.00% "
            "| 87.50% | 41.00x | 31 |"
        )
        assert expected_fleurs in card
        assert expected_tim in card

        assert "Canon B Mixed-Script" in card
        assert "issai/Kazakh_Speech_Corpus_2" in card
        assert "MIT / CC-BY-4.0" in card
        assert "Evaluation-only corpora" in card
        assert "InflexionLab/Aralas" in card
        assert expected_snippet_marker in card
        assert forbidden_snippet_marker not in card
        assert "СКЗИ" in card
        assert "CC-BY-4.0" in card

    def test_render_model_card_escapes_backticks_and_pipes(self, tmp_path: Path) -> None:
        spec = _make_valid_spec(tmp_path, model_name="Quraq `1.7B` | Test")
        card = render_hf_model_card(
            spec,
            {"suite|a`b": _make_mock_benchmark_report()},
        )
        assert "# Quraq '1.7B' | Test" in card
        assert "| **suite\\|a'b** |" in card

    def test_render_model_card_without_benchmarks_does_not_fabricate(self, tmp_path: Path) -> None:
        spec = _make_valid_spec(tmp_path)
        card = render_hf_model_card(spec, {})
        assert "No verified benchmark reports were attached" in card
        assert "| Suite | WER Strict |" not in card

    def test_render_model_card_rejects_negative_metrics_and_non_mapping(
        self,
        tmp_path: Path,
    ) -> None:
        spec = _make_valid_spec(tmp_path)
        with pytest.raises(ReleaseValidationError, match=">= 0.0"):
            render_hf_model_card(spec, {"bad": _make_mock_benchmark_report(wer=-0.05)})
        with pytest.raises(ReleaseValidationError, match=">= 0.0"):
            render_hf_model_card(spec, {"bad": _make_mock_benchmark_report(rtfx=-1.0)})
        with pytest.raises(ReleaseValidationError, match="JSON object"):
            render_hf_model_card(spec, {"bad": "not-a-mapping"})  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# 3. End-to-End Packaging & Atomic Staging Tests
# ---------------------------------------------------------------------------


class TestPackageHFRelease:
    def test_package_end_to_end_filters_states_and_writes_full_apache_license(
        self,
        tmp_path: Path,
    ) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)

        # Training states, forbidden secret files, case-variant generated files, and __pycache__
        # inside checkpoint_dir must be excluded from staging.
        (ckpt_dir / "optimizer.pt").write_bytes(b"OPT_STATE")
        (ckpt_dir / "scheduler.pt").write_bytes(b"SCHED_STATE")
        (ckpt_dir / "rng_state_0.pth").write_bytes(b"RNG_STATE")
        (ckpt_dir / "scaler.pt").write_bytes(b"SCALER")
        (ckpt_dir / ".env").write_text("SECRET=123\n", encoding="utf-8")
        (ckpt_dir / "train_speakers.txt").write_text("spk_001\n", encoding="utf-8")
        (ckpt_dir / "train_speakers.json").write_text('["spk_001"]\n', encoding="utf-8")
        (ckpt_dir / "signing.key").write_text("secret-key\n", encoding="utf-8")
        (ckpt_dir / "readme.md").write_text("stale readme\n", encoding="utf-8")
        (ckpt_dir / "license").write_text("stale license\n", encoding="utf-8")
        pycache_dir = ckpt_dir / "__pycache__"
        pycache_dir.mkdir()
        (pycache_dir / "helper.pyc").write_bytes(b"\x00\x00PYC")

        report_path = tmp_path / "reports" / "cs_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(_make_mock_benchmark_report(wer=0.0735, rtfx=64.0, num_samples=250)),
            encoding="utf-8",
        )

        spec = _make_valid_spec(
            tmp_path,
            benchmark_reports={"quraq_cs_dev": report_path},
            copy_weights=False,
        )
        summary = package_hf_release(spec)

        out_dir = spec.output_dir
        assert summary["repo_id"] == "unbatch/quraq-1.7b"
        assert summary["output_dir"] == str(out_dir.resolve())
        assert summary["benchmarks_included"] == ["quraq_cs_dev"]
        assert summary["leak_audit_passed"] is True
        assert summary["num_files"] >= 8
        assert summary["total_bytes"] > 0

        for skipped_name in (
            "optimizer.pt",
            "scheduler.pt",
            "rng_state_0.pth",
            "scaler.pt",
            ".env",
            "train_speakers.txt",
            "train_speakers.json",
            "signing.key",
            "__pycache__",
        ):
            assert not (out_dir / skipped_name).exists()

        for expected_rel in (
            "config.json",
            "tokenizer_config.json",
            "model.safetensors",
            "tokenizer/vocab.json",
            "README.md",
            "LICENSE",
            "release_manifest.json",
            "SHA256SUMS.txt",
        ):
            assert (out_dir / expected_rel).is_file()

        # Verify full Apache-2.0 text (Sections 1-9) + attribution.
        license_text = (out_dir / "LICENSE").read_text(encoding="utf-8")
        assert "1. Definitions." in license_text
        assert "2. Grant of Copyright License." in license_text
        assert "3. Grant of Patent License." in license_text
        assert "9. Accepting Warranty or Additional Liability." in license_text
        assert "END OF TERMS AND CONDITIONS" in license_text
        assert "Qwen/Qwen3-ASR-1.7B" in license_text

        readme = (out_dir / "README.md").read_text(encoding="utf-8")
        assert "| **quraq_cs_dev** | 7.35% |" in readme
        assert "64.00x" in readme
        assert "| 250 |" in readme

        sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        recorded_paths: list[str] = []
        for line in sums_lines:
            digest_hex, rel_posix = line.split("  ", 1)
            recorded_paths.append(rel_posix)
            actual_hex = hashlib.sha256((out_dir / rel_posix).read_bytes()).hexdigest()
            assert digest_hex == actual_hex
            assert summary["sha256_manifest"][rel_posix] == actual_hex
        assert recorded_paths == sorted(recorded_paths)
        assert "SHA256SUMS.txt" not in recorded_paths

        manifest = json.loads((out_dir / "release_manifest.json").read_text(encoding="utf-8"))
        assert manifest["repo_id"] == "unbatch/quraq-1.7b"
        assert manifest["policy_mode"] == "commercial_clean"
        assert manifest["benchmarks_included"] == ["quraq_cs_dev"]
        assert "model.safetensors" in manifest["files"]

    def test_cc_by_4_0_license_contains_full_attribution_and_no_warranties(
        self,
        tmp_path: Path,
    ) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        spec = _make_valid_spec(tmp_path, license_spdx="cc-by-4.0")
        package_hf_release(spec)
        license_text = (spec.output_dir / "LICENSE").read_text(encoding="utf-8")
        assert "Creative Commons Attribution 4.0 International (CC-BY-4.0)" in license_text
        assert "https://creativecommons.org/licenses/by/4.0/legalcode" in license_text
        assert "Disclaimer of Warranties and Limitation of Liability" in license_text
        assert "No additional restrictions" in license_text
        assert "Qwen/Qwen3-ASR-1.7B" in license_text

    def test_hardlinks_restricted_strictly_to_model_artifacts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)
        linked_sources: list[str] = []
        real_link = os.link

        def _spy_link(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
            linked_sources.append(Path(src).name)
            real_link(src, dst)

        monkeypatch.setattr(os, "link", _spy_link)
        spec = _make_valid_spec(tmp_path, copy_weights=False)
        package_hf_release(spec)

        # Only binary weight artifact should be hardlinked; JSON configs MUST be copied.
        assert linked_sources == ["model.safetensors"]

    def test_copy_weights_fallback_when_hardlink_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)

        def _failing_link(src: object, dst: object) -> None:
            raise OSError("EXDEV cross-device link not permitted")

        monkeypatch.setattr(os, "link", _failing_link)
        spec = _make_valid_spec(tmp_path, copy_weights=False)
        summary = package_hf_release(spec)
        assert summary["leak_audit_passed"] is True
        assert (spec.output_dir / "model.safetensors").read_bytes() == (
            ckpt_dir / "model.safetensors"
        ).read_bytes()

    def test_copy_weights_true_never_calls_os_link(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)

        def _forbid_link(src: object, dst: object) -> None:
            raise AssertionError("os.link must not be called when copy_weights=True")

        monkeypatch.setattr(os, "link", _forbid_link)
        spec = _make_valid_spec(tmp_path, copy_weights=True)
        summary = package_hf_release(spec)
        assert summary["leak_audit_passed"] is True

    def test_rejects_non_empty_output_dir(self, tmp_path: Path) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        spec = _make_valid_spec(tmp_path)
        spec.output_dir.mkdir(parents=True)
        (spec.output_dir / "preexisting.txt").write_text("stale\n", encoding="utf-8")

        with pytest.raises(ReleaseValidationError, match="not empty"):
            package_hf_release(spec)

    def test_accepts_existing_empty_output_dir(self, tmp_path: Path) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        spec = _make_valid_spec(tmp_path)
        spec.output_dir.mkdir(parents=True)

        summary = package_hf_release(spec)
        assert summary["leak_audit_passed"] is True
        assert (spec.output_dir / "README.md").is_file()

    def test_failed_leak_audit_leaves_no_tainted_output_dir(self, tmp_path: Path) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)
        (ckpt_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen3_asr", "train_host": "100.64.10.20"}),
            encoding="utf-8",
        )
        spec = _make_valid_spec(tmp_path)
        with pytest.raises(ReleaseSecurityError) as exc_info:
            package_hf_release(spec)
        assert any("cgnat_ip" in v for v in exc_info.value.violations)
        # Atomic temp staging guarantees output_dir is NOT created on failure.
        assert not spec.output_dir.exists()
        leftover_staging = list(tmp_path.glob("*.staging.*"))
        assert leftover_staging == []

    def test_rejects_internal_file_symlink_in_checkpoint_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)
        secret_file = ckpt_dir / ".env"
        secret_file.write_text("API_SECRET=topsecret\n", encoding="utf-8")
        disguised = ckpt_dir / "model.bin"

        try:
            os.symlink(secret_file, disguised)
            used_real = True
        except OSError:
            used_real = False

        if not used_real:
            disguised.write_bytes(b"placeholder")
            real_is_symlink = Path.is_symlink

            def _fake_is_symlink(self: Path) -> bool:
                if self.name == "model.bin":
                    return True
                return real_is_symlink(self)

            monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

        spec = _make_valid_spec(tmp_path)
        with pytest.raises(ReleaseSecurityError, match="Symlink or junction file"):
            package_hf_release(spec)
        assert not spec.output_dir.exists()

    def test_rejects_nan_or_infinity_in_benchmark_json(self, tmp_path: Path) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        bad_report = tmp_path / "bad_bench.json"
        bad_report.write_text(
            '{"strict": {"wer": NaN, "cer": 0.01, "ms_wer": 0.02}, "num_samples": 10}',
            encoding="utf-8",
        )
        spec = _make_valid_spec(tmp_path, benchmark_reports={"bad": bad_report})
        with pytest.raises(ReleaseValidationError, match="Non-standard JSON constant"):
            package_hf_release(spec)

    def test_package_rejects_missing_benchmark_report(self, tmp_path: Path) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        spec = _make_valid_spec(
            tmp_path,
            benchmark_reports={"missing_suite": tmp_path / "nonexistent.json"},
        )
        with pytest.raises(ReleaseValidationError, match="does not exist"):
            package_hf_release(spec)

    def test_package_rejects_empty_checkpoint_dir(self, tmp_path: Path) -> None:
        empty_ckpt = tmp_path / "checkpoint"
        empty_ckpt.mkdir()
        (empty_ckpt / "notes.txt").write_text("no weights here\n", encoding="utf-8")
        spec = _make_valid_spec(tmp_path)
        with pytest.raises(ReleaseValidationError, match="does not contain any model weight"):
            package_hf_release(spec)

    def test_package_rejects_same_or_nested_checkpoint_and_output_dirs(
        self,
        tmp_path: Path,
    ) -> None:
        ckpt_dir = tmp_path / "checkpoint"
        _create_mock_checkpoint(ckpt_dir)

        # 1. checkpoint_dir == output_dir
        same_spec = HFReleaseSpec(
            repo_id="unbatch/quraq-1.7b",
            model_name="Quraq-Test",
            architecture_track="qwen3_asr",
            base_model="Qwen/Qwen3-ASR-1.7B",
            license_spdx="apache-2.0",
            checkpoint_dir=ckpt_dir,
            output_dir=ckpt_dir,
            training_datasets=("issai/Kazakh_Speech_Corpus_2",),
        )
        with pytest.raises(ReleaseValidationError, match="distinct, non-nested"):
            package_hf_release(same_spec)

        # 2. output_dir nested inside checkpoint_dir
        nested_out_spec = HFReleaseSpec(
            repo_id="unbatch/quraq-1.7b",
            model_name="Quraq-Test",
            architecture_track="qwen3_asr",
            base_model="Qwen/Qwen3-ASR-1.7B",
            license_spdx="apache-2.0",
            checkpoint_dir=ckpt_dir,
            output_dir=ckpt_dir / "nested_release",
            training_datasets=("issai/Kazakh_Speech_Corpus_2",),
        )
        with pytest.raises(ReleaseValidationError, match="distinct, non-nested"):
            package_hf_release(nested_out_spec)

        # 3. checkpoint_dir nested inside output_dir
        outer_dir = tmp_path / "outer_parent"
        inner_ckpt = outer_dir / "inner_ckpt"
        _create_mock_checkpoint(inner_ckpt)
        nested_ckpt_spec = HFReleaseSpec(
            repo_id="unbatch/quraq-1.7b",
            model_name="Quraq-Test",
            architecture_track="qwen3_asr",
            base_model="Qwen/Qwen3-ASR-1.7B",
            license_spdx="apache-2.0",
            checkpoint_dir=inner_ckpt,
            output_dir=outer_dir,
            training_datasets=("issai/Kazakh_Speech_Corpus_2",),
        )
        with pytest.raises(ReleaseValidationError, match="distinct, non-nested"):
            package_hf_release(nested_ckpt_spec)

    def test_package_handles_minimal_benchmark_report_without_pc_f1_or_benchmark_meta(
        self,
        tmp_path: Path,
    ) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")

        # 1. pc_f1=None and benchmark=None
        null_opt_report = tmp_path / "null_opt.json"
        null_opt_report.write_text(
            json.dumps(
                {
                    "strict": {"wer": 0.05, "cer": 0.02, "ms_wer": 0.04},
                    "pc_f1": None,
                    "benchmark": None,
                    "num_samples": 40,
                }
            ),
            encoding="utf-8",
        )
        # 2. pc_f1 and benchmark completely omitted
        omitted_opt_report = tmp_path / "omitted_opt.json"
        omitted_opt_report.write_text(
            json.dumps(
                {
                    "strict": {"wer": 0.06, "cer": 0.03, "ms_wer": 0.05},
                    "num_samples": 50,
                }
            ),
            encoding="utf-8",
        )

        spec = _make_valid_spec(
            tmp_path,
            benchmark_reports={
                "suite_null": null_opt_report,
                "suite_omitted": omitted_opt_report,
            },
        )
        summary = package_hf_release(spec)
        assert summary["benchmarks_included"] == ["suite_null", "suite_omitted"]
        readme = (spec.output_dir / "README.md").read_text(encoding="utf-8")
        assert (
            "| **suite_null** | 5.00% | 2.00% | 4.00% | N/A | N/A | N/A | N/A | N/A | 40 |"
            in readme
        )
        assert (
            "| **suite_omitted** | 6.00% | 3.00% | 5.00% | N/A | N/A | N/A | N/A | N/A | 50 |"
            in readme
        )

    def test_package_rejects_malformed_benchmark_json(self, tmp_path: Path) -> None:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        malformed = tmp_path / "malformed.json"
        malformed.write_text('{"strict": {"wer": 0.05, ', encoding="utf-8")
        spec = _make_valid_spec(tmp_path, benchmark_reports={"broken": malformed})
        with pytest.raises(ReleaseValidationError, match="Failed to parse JSON"):
            package_hf_release(spec)


# ---------------------------------------------------------------------------
# 4. Fail-Closed Security, Encoding, Junction & Clean-Room Audit Tests
# ---------------------------------------------------------------------------


class TestAuditReleaseDirectoryForLeaks:
    def test_clean_directory_passes_and_skips_raw_binary_tensor_payload(
        self,
        tmp_path: Path,
    ) -> None:
        rel_dir = tmp_path / "clean_release"
        rel_dir.mkdir()
        (rel_dir / "README.md").write_text(
            "# Quraq\nVersion 10.2.3 on 8.8.8.8 and 172.32.0.1\n",
            encoding="utf-8",
        )
        (rel_dir / "config.json").write_text('{"arch": "qwen3_asr"}\n', encoding="utf-8")
        # Valid safetensors with clean JSON header and binary payload with arbitrary bytes.
        (rel_dir / "model.safetensors").write_bytes(
            _make_safetensors_bytes(
                {"__metadata__": {"format": "pt"}},
                b"\x00\x01\x02100.64.10.20\x00\xff",
            )
        )
        assert audit_release_directory_for_leaks(rel_dir) == []

    def test_catches_every_forbidden_content_category_and_nested_files(
        self,
        tmp_path: Path,
    ) -> None:
        cases: list[tuple[str, str, str]] = [
            ("cgnat_ip", "net1.txt", "endpoint=100.64.10.20:8080"),
            ("cgnat_ip", "nested/config.json", '{"url": "http://100.64.10.20/a"}'),
            ("rfc1918_10_ip", "net2.txt", "host=10.0.12.5"),
            ("rfc1918_192_168_ip", "net3.txt", "host=192.168.1.50"),
            ("rfc1918_172_16_ip", "net4.txt", "host=172.16.4.2"),
            ("hf_access_credential", "auth1.txt", "token=" + "hf" + "_" + "A1b2C3d4E5f6G7h8I9j0K1"),
            ("github_credential", "auth2.txt", "token=" + "ghp" + "_" + "AbCdEf0123456789AbCd"),
            ("github_credential", "auth3.txt", "token=" + "github_pat" + "_" + "11AABBCCDD_123456"),
            (
                "pem_private_key",
                "cert.txt",
                "-----BE" + "GIN RSA PRIVATE " + "KEY-----\nMIIEowIBAAKCAQEA\n",
            ),
        ]

        for idx, (expected_rule, rel_path_str, payload) in enumerate(cases):
            case_dir = tmp_path / f"case_{idx}"
            target = case_dir / rel_path_str
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload + "\n", encoding="utf-8")
            violations = audit_release_directory_for_leaks(case_dir)
            assert any(expected_rule in v for v in violations), (
                f"Expected rule {expected_rule!r} to trigger on {rel_path_str}, got: {violations}"
            )

    def test_catches_encoding_and_binary_evasion_bypasses(self, tmp_path: Path) -> None:
        secret_domain = "host=100.64.10.20"

        # 1. UTF-32LE with BOM (must check 4-byte BOM before 2-byte UTF-16LE BOM).
        d1 = tmp_path / "utf32le"
        d1.mkdir()
        (d1 / "note.dat").write_bytes(b"\xff\xfe\x00\x00" + secret_domain.encode("utf-32-le"))
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d1))

        # 2. UTF-32BE with BOM.
        d2 = tmp_path / "utf32be"
        d2.mkdir()
        (d2 / "note.dat").write_bytes(b"\x00\x00\xfe\xff" + secret_domain.encode("utf-32-be"))
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d2))

        # 3. BOM-less UTF-16LE.
        d3 = tmp_path / "utf16le_nobom"
        d3.mkdir()
        (d3 / "note.dat").write_bytes(("mirror=" + secret_domain).encode("utf-16-le"))
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d3))

        # 4. BOM-less UTF-16BE.
        d4 = tmp_path / "utf16be_nobom"
        d4.mkdir()
        (d4 / "note.dat").write_bytes(("mirror=" + secret_domain).encode("utf-16-be"))
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d4))

        # 5. Single NUL-byte smuggling on unknown extension (.dat).
        d5 = tmp_path / "nul_smuggle"
        d5.mkdir()
        (d5 / "blob.dat").write_bytes(b"\x00" + secret_domain.encode("utf-8"))
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d5))

        # 6. Disguised text file named model.bin / WEIGHTS.PT (uppercase extension too).
        d6 = tmp_path / "disguised_bin"
        d6.mkdir()
        (d6 / "MODEL.BIN").write_text("endpoint=100.64.10.20\n", encoding="utf-8")
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d6))

        # 7. Leak inside .safetensors JSON metadata header.
        d7 = tmp_path / "safetensors_header_leak"
        d7.mkdir()
        (d7 / "model.safetensors").write_bytes(
            _make_safetensors_bytes(
                {"__metadata__": {"source_host": secret_domain}},
                b"\x00\x01\x02\x03",
            )
        )
        assert any("cgnat_ip" in v for v in audit_release_directory_for_leaks(d7))

    @pytest.mark.parametrize(
        "forbidden_filename",
        [
            ".env",
            ".env.production",
            "prod.env",
            ".envrc",
            "id_rsa",
            "id_ed25519",
            "license.key",
            "signing.priv.json",
            "keystore.p12",
            "contacts.json",
            "customer.lic",
            "train_speakers.txt",
            "train_speakers.jsonl",
            "cached.pyc",
            ".ENV",
            "LICENSE.KEY",
            "CERT.PEM",
            "TRAIN_SPEAKERS.TXT",
        ],
    )
    def test_catches_forbidden_filenames_and_bytecode(
        self,
        tmp_path: Path,
        forbidden_filename: str,
    ) -> None:
        rel_dir = tmp_path / f"bad_{forbidden_filename.replace('.', '_')}"
        rel_dir.mkdir(exist_ok=True)
        (rel_dir / forbidden_filename).write_text("benign content\n", encoding="utf-8")
        violations = audit_release_directory_for_leaks(rel_dir)
        assert any("[FORBIDDEN_FILENAME:" in v and forbidden_filename in v for v in violations)

    def test_catches_forbidden_git_and_pycache_dirs(self, tmp_path: Path) -> None:
        rel_dir = tmp_path / "bad_dirs"
        (rel_dir / ".git").mkdir(parents=True)
        (rel_dir / "__pycache__").mkdir(parents=True)
        violations = audit_release_directory_for_leaks(rel_dir)
        assert any("[FORBIDDEN_DIR] .git" in v for v in violations)
        assert any("[FORBIDDEN_DIR] __pycache__" in v for v in violations)

    def test_catches_external_symlink_escape(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        outside_file = tmp_path / "outside_secret.txt"
        outside_file.write_text("outside data\n", encoding="utf-8")

        rel_dir = tmp_path / "release_with_symlink"
        rel_dir.mkdir()
        link_path = rel_dir / "escaped.txt"

        try:
            os.symlink(outside_file, link_path)
            used_real_symlink = True
        except OSError:
            used_real_symlink = False

        if used_real_symlink:
            violations = audit_release_directory_for_leaks(rel_dir)
            assert any("[SYMLINK_ESCAPE]" in v and "escaped.txt" in v for v in violations)
        else:
            link_path.write_text("placeholder\n", encoding="utf-8")
            real_is_symlink = Path.is_symlink
            real_resolve = Path.resolve

            def _fake_is_symlink(self: Path) -> bool:
                if self.name == "escaped.txt":
                    return True
                return real_is_symlink(self)

            def _fake_resolve(self: Path, strict: bool = False) -> Path:
                if self.name == "escaped.txt":
                    return outside_file.resolve()
                return real_resolve(self, strict=strict)

            monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
            monkeypatch.setattr(Path, "resolve", _fake_resolve)
            violations = audit_release_directory_for_leaks(rel_dir)
            assert any("[SYMLINK_ESCAPE]" in v and "escaped.txt" in v for v in violations)

    def test_catches_windows_ntfs_junction_escape(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        rel_dir = tmp_path / "release_with_junction"
        junction_dir = rel_dir / "linked_sub"
        junction_dir.mkdir(parents=True)

        real_lstat = os.lstat
        real_resolve = Path.resolve
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

        class _FakeStat:
            def __init__(self, inner: os.stat_result) -> None:
                self._inner = inner
                self.st_mode = inner.st_mode
                self.st_size = inner.st_size
                self.st_file_attributes = reparse_flag

        def _fake_lstat(path: os.PathLike[str] | str) -> Any:
            p = Path(path)
            inner = real_lstat(path)
            if p.name == "linked_sub":
                return _FakeStat(inner)
            return inner

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "linked_sub":
                return outside_dir.resolve()
            return real_resolve(self, strict=strict)

        monkeypatch.setattr(os, "lstat", _fake_lstat)
        monkeypatch.setattr(Path, "resolve", _fake_resolve)
        if not hasattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT"):
            monkeypatch.setattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, raising=False)

        violations = audit_release_directory_for_leaks(rel_dir)
        assert any("[SYMLINK_ESCAPE]" in v and "linked_sub" in v for v in violations)

    def test_catches_clean_room_violations_in_release_manifest_and_readme(
        self,
        tmp_path: Path,
    ) -> None:
        # 1. InflexionLab/Aralas in release_manifest.json training_datasets.
        d1 = tmp_path / "bad_manifest_aralas"
        d1.mkdir()
        (d1 / "release_manifest.json").write_text(
            json.dumps(
                {
                    "repo_id": "unbatch/quraq-1.7b",
                    "policy_mode": "commercial_clean",
                    "license_spdx": "apache-2.0",
                    "base_model": "Qwen/Qwen3-ASR-1.7B",
                    "training_datasets": ["InflexionLab/Aralas"],
                }
            ),
            encoding="utf-8",
        )
        v1 = audit_release_directory_for_leaks(d1)
        assert any("[CLEAN_ROOM_MANIFEST]" in v and "Aralas" in v for v in v1)

        # 2. Wrong policy_mode + sanctioned base_model + invalid license in release_manifest.json.
        d2 = tmp_path / "bad_manifest_policy"
        d2.mkdir()
        (d2 / "release_manifest.json").write_text(
            json.dumps(
                {
                    "repo_id": "unbatch/quraq-1.7b",
                    "policy_mode": "rd_only",
                    "license_spdx": "gpl-3.0",
                    "base_model": "ai-sage/GigaAM-Multilingual-v2",
                    "training_datasets": ["issai/Kazakh_Speech_Corpus_2"],
                }
            ),
            encoding="utf-8",
        )
        v2 = audit_release_directory_for_leaks(d2)
        assert any("policy_mode" in v for v in v2)
        assert any("license_spdx" in v for v in v2)
        assert any("GigaAM" in v for v in v2)

        # 3. Malformed release_manifest.json fails closed.
        d3 = tmp_path / "bad_manifest_json"
        d3.mkdir()
        (d3 / "release_manifest.json").write_text("{not-json", encoding="utf-8")
        v3 = audit_release_directory_for_leaks(d3)
        assert any("[CLEAN_ROOM_MANIFEST]" in v for v in v3)

        # 4. InflexionLab/Aralas in README.md YAML frontmatter datasets.
        d4 = tmp_path / "bad_readme_aralas"
        d4.mkdir()
        (d4 / "README.md").write_text(
            "---\n"
            "language: [kk, ru, en]\n"
            "license: apache-2.0\n"
            "base_model: Qwen/Qwen3-ASR-1.7B\n"
            "pipeline_tag: automatic-speech-recognition\n"
            "datasets:\n"
            "  - InflexionLab/Aralas\n"
            "---\n\n# Model\n",
            encoding="utf-8",
        )
        v4 = audit_release_directory_for_leaks(d4)
        assert any("[CLEAN_ROOM_README]" in v and "Aralas" in v for v in v4)


# ---------------------------------------------------------------------------
# 5. Upload Gate Tests (dry_run, mocked HfApi, Clean-Room & Integrity Checks)
# ---------------------------------------------------------------------------


class TestUploadReleaseToHF:
    def _build_packaged_release(self, tmp_path: Path) -> Path:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        report_path = tmp_path / "bench.json"
        report_path.write_text(json.dumps(_make_mock_benchmark_report()), encoding="utf-8")
        spec = _make_valid_spec(tmp_path, benchmark_reports={"dev_cs": report_path})
        package_hf_release(spec)
        return spec.output_dir

    def test_upload_dry_run_validates_without_importing_hf_hub(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        release_dir = self._build_packaged_release(tmp_path)
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)

        plan = upload_release_to_hf(
            release_dir,
            "unbatch/quraq-1.7b",
            private=True,
            commit_message="Dry-run verification",
            dry_run=True,
        )
        assert plan["dry_run"] is True
        assert plan["uploaded"] is False
        assert plan["private"] is True
        assert plan["leak_audit_passed"] is True
        assert plan["sha256_verified"] is True
        assert plan["commit_message"] == "Dry-run verification"
        assert "README.md" in plan["files"]
        assert "SHA256SUMS.txt" in plan["files"]

    def test_upload_live_with_mocked_hf_api(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        release_dir = self._build_packaged_release(tmp_path)
        calls: dict[str, Any] = {}

        class _FakeCommitInfo:
            commit_url = "https://huggingface.co/unbatch/quraq-1.7b/commit/abc123"

        class _FakeHfApi:
            def create_repo(
                self,
                *,
                repo_id: str,
                repo_type: str,
                private: bool,
                exist_ok: bool,
            ) -> None:
                calls["create_repo"] = {
                    "repo_id": repo_id,
                    "repo_type": repo_type,
                    "private": private,
                    "exist_ok": exist_ok,
                }

            def upload_folder(
                self,
                *,
                folder_path: str,
                repo_id: str,
                repo_type: str,
                commit_message: str,
            ) -> _FakeCommitInfo:
                calls["upload_folder"] = {
                    "folder_path": folder_path,
                    "repo_id": repo_id,
                    "repo_type": repo_type,
                    "commit_message": commit_message,
                }
                return _FakeCommitInfo()

        fake_mod = types.ModuleType("huggingface_hub")
        fake_mod.HfApi = _FakeHfApi  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

        result = upload_release_to_hf(
            release_dir,
            "unbatch/quraq-1.7b",
            private=False,
            commit_message="Release Quraq 1.7B v1.1",
            dry_run=False,
        )

        assert result["dry_run"] is False
        assert result["uploaded"] is True
        assert result["leak_audit_passed"] is True
        assert result["sha256_verified"] is True
        assert result["commit_url"] == "https://huggingface.co/unbatch/quraq-1.7b/commit/abc123"
        assert calls["create_repo"] == {
            "repo_id": "unbatch/quraq-1.7b",
            "repo_type": "model",
            "private": False,
            "exist_ok": True,
        }
        assert calls["upload_folder"]["folder_path"] == str(release_dir.resolve())
        assert calls["upload_folder"]["repo_id"] == "unbatch/quraq-1.7b"
        assert calls["upload_folder"]["repo_type"] == "model"
        assert calls["upload_folder"]["commit_message"] == "Release Quraq 1.7B v1.1"

    def test_upload_fails_closed_when_leak_injected_before_upload(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        release_dir = self._build_packaged_release(tmp_path)
        (release_dir / "leaked_note.txt").write_text(
            "internal mirror: endpoint=100.64.10.20:8080\n",
            encoding="utf-8",
        )

        api_called = False

        class _GuardHfApi:
            def create_repo(self, **kwargs: Any) -> None:
                nonlocal api_called
                api_called = True

            def upload_folder(self, **kwargs: Any) -> None:
                nonlocal api_called
                api_called = True

        fake_mod = types.ModuleType("huggingface_hub")
        fake_mod.HfApi = _GuardHfApi  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

        with pytest.raises(ReleaseSecurityError) as exc_info:
            upload_release_to_hf(release_dir, "unbatch/quraq-1.7b", dry_run=False)

        assert api_called is False
        assert any("cgnat_ip" in v for v in exc_info.value.violations)

    def test_upload_rejects_mismatched_repo_id_in_manifest(self, tmp_path: Path) -> None:
        release_dir = self._build_packaged_release(tmp_path)
        with pytest.raises(ReleaseValidationError, match="does not match upload target repo_id"):
            upload_release_to_hf(release_dir, "unbatch/different-repo", dry_run=True)

    def test_upload_rejects_missing_license_or_manifest(self, tmp_path: Path) -> None:
        rel1 = self._build_packaged_release(tmp_path / "case1")
        (rel1 / "LICENSE").unlink()
        _rewrite_sha256sums(rel1)
        with pytest.raises(ReleaseValidationError, match="Missing required LICENSE"):
            upload_release_to_hf(rel1, "unbatch/quraq-1.7b", dry_run=True)

        rel2 = self._build_packaged_release(tmp_path / "case2")
        (rel2 / "release_manifest.json").unlink()
        _rewrite_sha256sums(rel2)
        with pytest.raises(ReleaseValidationError, match="Missing required release_manifest.json"):
            upload_release_to_hf(rel2, "unbatch/quraq-1.7b", dry_run=True)

    def test_upload_rejects_incomplete_readme_frontmatter(self, tmp_path: Path) -> None:
        release_dir = self._build_packaged_release(tmp_path)
        (release_dir / "README.md").write_text(
            "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3-ASR-1.7B\n---\n\n# Missing fields\n",
            encoding="utf-8",
        )
        _rewrite_sha256sums(release_dir)
        with pytest.raises(ReleaseSecurityError, match="pipeline_tag"):
            upload_release_to_hf(release_dir, "unbatch/quraq-1.7b", dry_run=True)

    def test_upload_rejects_sha256_tampering_duplicates_backslashes_and_bad_utf8(
        self,
        tmp_path: Path,
    ) -> None:
        # 1. Tampered file hash.
        rel1 = self._build_packaged_release(tmp_path / "tamper")
        (rel1 / "config.json").write_text('{"tampered": true}\n', encoding="utf-8")
        with pytest.raises(ReleaseValidationError, match="SHA-256 mismatch"):
            upload_release_to_hf(rel1, "unbatch/quraq-1.7b", dry_run=True)

        # 2. Duplicate entry in SHA256SUMS.txt.
        rel2 = self._build_packaged_release(tmp_path / "dup")
        sums_path = rel2 / "SHA256SUMS.txt"
        lines = sums_path.read_text(encoding="utf-8").splitlines()
        sums_path.write_text("\n".join([*lines, lines[0]]) + "\n", encoding="utf-8")
        with pytest.raises(ReleaseValidationError, match="Duplicate entry"):
            upload_release_to_hf(rel2, "unbatch/quraq-1.7b", dry_run=True)

        # 3. Backslash path in SHA256SUMS.txt.
        rel3 = self._build_packaged_release(tmp_path / "backslash")
        sums3 = rel3 / "SHA256SUMS.txt"
        bad_text = sums3.read_text(encoding="utf-8").replace(
            "tokenizer/vocab.json",
            "tokenizer\\vocab.json",
        )
        sums3.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ReleaseSecurityError, match="Unsafe path"):
            upload_release_to_hf(rel3, "unbatch/quraq-1.7b", dry_run=True)

        # 4. Non-UTF-8 SHA256SUMS.txt raises ReleaseValidationError cleanly.
        rel4 = self._build_packaged_release(tmp_path / "bad_utf8")
        (rel4 / "SHA256SUMS.txt").write_bytes(b"\xff\xfe\x80\x81")
        with pytest.raises(ReleaseValidationError, match="Failed to read checksum manifest"):
            upload_release_to_hf(rel4, "unbatch/quraq-1.7b", dry_run=True)


class TestPrivateDenylist:
    def _release_dir(self, tmp_path: Path, note: str) -> Path:
        release_dir = tmp_path / "release"
        release_dir.mkdir()
        (release_dir / "note.txt").write_text(note + "\n", encoding="utf-8")
        return release_dir

    def test_denylist_hit_is_case_insensitive_and_never_echoes_the_pattern(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        denylist = tmp_path / "denylist.txt"
        denylist.write_text("# private names\n\nsecret-project-x\n", encoding="utf-8")
        monkeypatch.setenv("QURAQ_LEAK_DENYLIST", str(denylist))
        release_dir = self._release_dir(tmp_path, "built for SECRET-Project-X")

        violations = audit_release_directory_for_leaks(release_dir)

        assert any("private_denylist:3" in v and "note.txt" in v for v in violations)
        assert all("secret-project-x" not in v.lower() for v in violations)

    def test_denylist_applies_when_packaging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        denylist = tmp_path / "denylist.txt"
        denylist.write_text("kazakh_speech\n", encoding="utf-8")
        monkeypatch.setenv("QURAQ_LEAK_DENYLIST", str(denylist))
        _create_mock_checkpoint(tmp_path / "checkpoint")
        spec = _make_valid_spec(tmp_path)

        with pytest.raises(ReleaseSecurityError) as exc_info:
            package_hf_release(spec)

        assert any("private_denylist:1" in v for v in exc_info.value.violations)
        assert not spec.output_dir.exists()

    def test_unset_denylist_uses_builtin_rules_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("QURAQ_LEAK_DENYLIST", raising=False)
        release_dir = self._release_dir(tmp_path, "built for SECRET-Project-X")

        assert audit_release_directory_for_leaks(release_dir) == []

    def test_missing_denylist_file_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QURAQ_LEAK_DENYLIST", str(tmp_path / "absent.txt"))
        release_dir = self._release_dir(tmp_path, "clean text")

        with pytest.raises(ReleaseSecurityError, match="QURAQ_LEAK_DENYLIST"):
            audit_release_directory_for_leaks(release_dir)

    def test_invalid_regex_in_denylist_fails_closed_without_echoing_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        denylist = tmp_path / "denylist.txt"
        denylist.write_text("fine-name\na(?P=secretname)\n", encoding="utf-8")
        monkeypatch.setenv("QURAQ_LEAK_DENYLIST", str(denylist))
        release_dir = self._release_dir(tmp_path, "clean text")

        with pytest.raises(ReleaseSecurityError, match="line 2") as exc_info:
            audit_release_directory_for_leaks(release_dir)
        assert "secretname" not in str(exc_info.value)


class TestCustomModelCard:
    def _spec_and_card(self, tmp_path: Path) -> tuple[HFReleaseSpec, str]:
        _create_mock_checkpoint(tmp_path / "checkpoint")
        spec = _make_valid_spec(tmp_path)
        card = render_hf_model_card(spec, {}) + "\nHand-written release notes.\n"
        return spec, card

    def test_custom_model_card_is_staged_as_readme_and_covered_by_checksums(
        self, tmp_path: Path
    ) -> None:
        spec, card = self._spec_and_card(tmp_path)
        card_file = tmp_path / "card.md"
        card_file.write_text(card, encoding="utf-8")

        summary = package_hf_release(dataclasses.replace(spec, model_card=card_file))

        readme = spec.output_dir / "README.md"
        assert readme.read_text(encoding="utf-8") == card
        assert (
            summary["sha256_manifest"]["README.md"]
            == hashlib.sha256(card.encode("utf-8")).hexdigest()
        )
        manifest = json.loads((spec.output_dir / "release_manifest.json").read_text("utf-8"))
        assert "README.md" in manifest["files"]

    def test_default_model_card_is_generated_when_not_given(self, tmp_path: Path) -> None:
        spec, card = self._spec_and_card(tmp_path)

        package_hf_release(spec)

        assert (spec.output_dir / "README.md").read_text(encoding="utf-8") + "\n" != card
        assert "Hand-written release notes." not in (spec.output_dir / "README.md").read_text(
            encoding="utf-8"
        )

    def test_custom_model_card_license_mismatch_is_rejected(self, tmp_path: Path) -> None:
        spec, card = self._spec_and_card(tmp_path)
        card_file = tmp_path / "card.md"
        card_file.write_text(
            card.replace("license: apache-2.0", "license: cc-by-4.0", 1), encoding="utf-8"
        )

        with pytest.raises(ReleaseValidationError, match="license"):
            package_hf_release(dataclasses.replace(spec, model_card=card_file))
        assert not spec.output_dir.exists()

    def test_custom_model_card_without_frontmatter_is_rejected(self, tmp_path: Path) -> None:
        spec, _ = self._spec_and_card(tmp_path)
        card_file = tmp_path / "card.md"
        card_file.write_text("# Title only\n", encoding="utf-8")

        with pytest.raises(ReleaseValidationError, match="frontmatter"):
            package_hf_release(dataclasses.replace(spec, model_card=card_file))
        assert not spec.output_dir.exists()

    def test_custom_model_card_must_be_a_regular_file(self, tmp_path: Path) -> None:
        spec, _ = self._spec_and_card(tmp_path)

        with pytest.raises(ReleaseValidationError, match="regular file"):
            package_hf_release(dataclasses.replace(spec, model_card=tmp_path))
