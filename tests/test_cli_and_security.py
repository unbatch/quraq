"""End-to-end CLI integration tests and public-repo IP/security guard tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from quraq.cli import MAX_SPEAKER_LINE_BYTES, _load_speaker_set, main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_normalize_mixed_cyrillic_tts_and_flag_conflicts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["normalize", "ТикТогында контент жасаймыз, mostы жақсы"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert "TikTok" in out
    assert "most-ы" in out

    rc_cyr = main(["normalize", "--mode", "cyrillic", "Kubernetes-те IT-маман"])
    assert rc_cyr == 0
    out_cyr = capsys.readouterr().out.strip()
    assert "Кубернетисте" in out_cyr
    assert "Айти-маман" in out_cyr

    rc_tts = main(["normalize", "--tts-frontend", "Kubernetes-те API-дан timeout келді"])
    assert rc_tts == 0
    out_tts = capsys.readouterr().out.strip()
    assert "кубернетисте" in out_tts
    assert "-" not in out_tts

    rc_conflict = main(["normalize", "--tts-frontend", "--mode", "cyrillic", "Kubernetes-те"])
    assert rc_conflict == 2
    assert "cannot be combined" in capsys.readouterr().err

    rc_clean_norm = main(["normalize", "--clean-speech", "Э-э, ТикТогында, ыы, , контент жасаймыз"])
    assert rc_clean_norm == 0
    assert capsys.readouterr().out.strip() == "TikTok-ында, content жасаймыз"

    rc_clean_cmd = main(["clean-speech", "Э-э, мен і, , университетте оқимын."])
    assert rc_clean_cmd == 0
    assert capsys.readouterr().out.strip() == "Мен университетте оқимын."


def test_cli_eval_jsonl_markdown_json_and_bom_speaker_leak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_file = tmp_path / "sample_eval.jsonl"
    record = {
        "sample_id": "utt_001",
        "ref_text": "Мен Kubernetes-те deploy жасадым.",
        "hyp_text": "Мен кубернетисте деплой жасадым.",
        "speaker_id": "spk_eval_1",
        "words": [
            {"text": "Мен", "lang": "kk", "cs_active": True, "morph_type": "kk_pure"},
            {
                "text": "Kubernetes-те",
                "lang": "en",
                "cs_active": True,
                "morph_type": "en_root_kk_sfx",
            },
            {"text": "deploy", "lang": "en", "cs_active": True, "morph_type": "en_pure"},
            {"text": "жасадым.", "lang": "kk", "cs_active": True, "morph_type": "kk_root_kk_sfx"},
        ],
    }
    eval_file.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    rc_json = main(["eval", "--input", str(eval_file), "--format", "json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["num_samples"] == 1
    assert parsed["strict"]["wer"] > 0.0
    assert parsed["script_agnostic"]["wer"] == 0.0

    rc_md = main(["eval", "--input", str(eval_file), "--format", "markdown", "--title", "Smoke"])
    assert rc_md == 0
    md = capsys.readouterr().out
    assert "## Smoke" in md
    assert "SP-WER" in md

    # UTF-8 BOM on Windows PowerShell must NOT hide a leaked speaker on line 1.
    train_spks_bom = tmp_path / "train_spks_bom.txt"
    train_spks_bom.write_bytes(b"\xef\xbb\xbfspk_eval_1\r\nspk_other\r\n")
    rc_leak = main(["eval", "--input", str(eval_file), "--train-speakers", str(train_spks_bom)])
    assert rc_leak == 2
    assert "Speaker leakage" in capsys.readouterr().err

    # Oversized speaker line rejected with exit 2.
    huge_spk = tmp_path / "huge_spk.txt"
    huge_spk.write_bytes(b"a" * (MAX_SPEAKER_LINE_BYTES + 10) + b"\n")
    rc_huge = main(["eval", "--input", str(eval_file), "--train-speakers", str(huge_spk)])
    assert rc_huge == 2
    assert "exceeds maximum length" in capsys.readouterr().err

    # Directory path rejected by S_ISREG check.
    with pytest.raises(ValueError, match="regular file"):
        _load_speaker_set(tmp_path)


@pytest.mark.parametrize(
    "mix_relpath",
    [
        "configs/data_mix_tier1_clean.yaml",
        "configs/data_mix_tier1_rd.yaml",
    ],
)
def test_cli_data_validate_mix_shipped_configs(
    mix_relpath: str, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["data", "validate-mix", str(REPO_ROOT / mix_relpath), "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["total_weight"] == pytest.approx(1.0, abs=1e-4)
    assert payload["synthetic_weight"] <= 0.20


def test_cli_data_validate_mix_failure_and_malformed_yaml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_policy = tmp_path / "bad_mix.yaml"
    bad_policy.write_text(
        "policy_mode: commercial_clean\ndatasets:\n  - id: InflexionLab/Aralas\n    weight: 1.0\n",
        encoding="utf-8",
    )
    rc_fail = main(["data", "validate-mix", str(bad_policy)])
    assert rc_fail == 1
    assert "[FAIL]" in capsys.readouterr().out

    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("policy_mode: [unterminated\n", encoding="utf-8")
    rc_yaml = main(["data", "validate-mix", str(broken_yaml)])
    assert rc_yaml == 2
    assert "error:" in capsys.readouterr().err

    rc_missing = main(["data", "validate-mix", str(tmp_path / "missing.yaml")])
    assert rc_missing == 2
    assert "error:" in capsys.readouterr().err


def test_cli_data_check_model_sanctions_and_clean(capsys: pytest.CaptureFixture[str]) -> None:
    rc_clean = main(["data", "check-model", "Qwen/Qwen3-ASR-1.7B"])
    assert rc_clean == 0
    assert "[PASS]" in capsys.readouterr().out

    rc_blocked = main(["data", "check-model", "ai-sage/GigaAM-Multilingual-v2"])
    assert rc_blocked == 1
    assert "[FAIL]" in capsys.readouterr().out


def test_cli_data_segment_short_max_duration_and_audit_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    in_manifest = tmp_path / "in.jsonl"
    out_manifest = tmp_path / "out.jsonl"
    out_short = tmp_path / "out_short.jsonl"
    words = [
        {
            "text": f"сөз{i}",
            "start": float(i * 2),
            "end": float(i * 2 + 1.4),
            "lang": "kk",
            "cs_active": True,
            "morph_type": "kk_pure",
        }
        for i in range(20)
    ]
    row = {
        "id": "vid1_000",
        "audio_path": "clips/vid1_000.flac",
        "duration_s": 40.0,
        "text": " ".join(str(w["text"]) for w in words),
        "sample_rate_hz": 16000,
        "split": "train",
        "speakers": ["spk_1"],
        "words": words,
    }
    in_manifest.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    rc_seg = main(["data", "segment", "--input", str(in_manifest), "--output", str(out_manifest)])
    assert rc_seg == 0
    seg_summary = json.loads(capsys.readouterr().out)
    assert seg_summary["input_entries"] == 1
    assert seg_summary["output_segments"] >= 2
    assert out_manifest.exists()

    # Regression: --max-duration < 20.0 must succeed via auto-clamped tier3_min_split_s.
    rc_short = main(
        [
            "data",
            "segment",
            "--input",
            str(in_manifest),
            "--output",
            str(out_short),
            "--max-duration",
            "15.0",
            "--min-duration",
            "2.0",
        ]
    )
    assert rc_short == 0
    short_summary = json.loads(capsys.readouterr().out)
    assert short_summary["output_segments"] >= 3

    # Invalid bounds return exit 2 cleanly.
    rc_bad_dur = main(
        [
            "data",
            "segment",
            "--input",
            str(in_manifest),
            "--output",
            str(out_short),
            "--max-duration",
            "2.0",
            "--min-duration",
            "5.0",
        ]
    )
    assert rc_bad_dur == 2
    assert "error:" in capsys.readouterr().err

    rc_audit = main(["data", "audit-aralas", "--input", str(in_manifest)])
    assert rc_audit == 0
    audit_summary = json.loads(capsys.readouterr().out)
    assert audit_summary["total_records"] == 1
    assert audit_summary["speaker_overlap"]["algebra_verified"] is True

    # Negative/zero --batch-size fails fast before reading non-existent file.
    rc_bad_bs = main(
        [
            "data",
            "audit-aralas",
            "--input",
            str(tmp_path / "does_not_exist.jsonl"),
            "--batch-size",
            "0",
        ]
    )
    assert rc_bad_bs == 2
    assert "--batch-size" in capsys.readouterr().err


@pytest.mark.parametrize(
    "recipe_relpath",
    [
        "configs/train_quraq_salm_qwen35.yaml",
        "configs/train_quraq_qwen3_asr.yaml",
        "configs/train_quraq_stream_parakeet.yaml",
    ],
)
def test_cli_train_validate_and_plan_shipped_recipes(
    recipe_relpath: str, capsys: pytest.CaptureFixture[str]
) -> None:
    recipe = str(REPO_ROOT / recipe_relpath)
    rc_val = main(["train", "validate", recipe])
    assert rc_val == 0
    assert "[PASS]" in capsys.readouterr().out

    rc_plan = main(["train", "plan", recipe])
    assert rc_plan == 0
    plan_out = capsys.readouterr().out
    assert "1 server, 8x" in plan_out
    assert "torchrun" in plan_out


def test_cli_train_validate_and_plan_return_1_on_invalid_recipe_and_2_on_broken_yaml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = (REPO_ROOT / "configs/train_quraq_salm_qwen35.yaml").read_text(encoding="utf-8")
    invalid = raw.replace("use_chunked_cross_entropy: true", "use_chunked_cross_entropy: false")
    bad_recipe = tmp_path / "bad_recipe.yaml"
    bad_recipe.write_text(invalid, encoding="utf-8")

    rc_val = main(["train", "validate", str(bad_recipe)])
    assert rc_val == 1
    assert "[FAIL]" in capsys.readouterr().out

    rc_plan = main(["train", "plan", str(bad_recipe)])
    assert rc_plan == 1
    assert "[FAIL]" in capsys.readouterr().out

    broken_yaml = tmp_path / "broken_recipe.yaml"
    broken_yaml.write_text("name: [broken\n", encoding="utf-8")
    rc_broken = main(["train", "plan", str(broken_yaml)])
    assert rc_broken == 2
    assert "error:" in capsys.readouterr().err


def test_cli_subcommands_dispatch_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI wiring for prepare-eval, prepare-train, benchmark, and run-qwen3-asr."""
    import quraq.cli as cli_mod
    from quraq.data.hf_ingest import EvalSuiteSummary, TrainCorpusSummary
    from quraq.data.license_gate import PolicyMode
    from quraq.eval.gpu_eval import BenchmarkSummary
    from quraq.eval.metrics import EvalSample, evaluate_samples
    from quraq.training.qwen3_asr_trainer import Qwen3ASRRunConfig, TrainingRunResult

    # 1. data prepare-eval dispatch
    captured_eval: dict[str, object] = {}

    def _fake_prepare_eval(output_dir: Path, **kwargs: object) -> EvalSuiteSummary:
        captured_eval["output_dir"] = output_dir
        captured_eval.update(kwargs)
        return EvalSuiteSummary(
            output_dir=str(output_dir),
            summary_path=str(output_dir / "eval_suite_summary.json"),
            include_rd_only_aralas=bool(kwargs.get("include_rd_only_aralas", False)),
            clean_manifests={},
            split_stats=(),
            aralas=None,
        )

    monkeypatch.setattr(cli_mod, "prepare_eval_suite", _fake_prepare_eval)
    rc_pe = main(
        [
            "data",
            "prepare-eval",
            "--output",
            str(tmp_path / "eval_out"),
            "--include-rd-only-aralas",
            "--fleurs-configs",
            "kk_kz",
            "ru_ru",
            "--max-samples",
            "10",
        ]
    )
    assert rc_pe == 0
    pe_json = json.loads(capsys.readouterr().out)
    assert pe_json["output_dir"] == str(tmp_path / "eval_out")
    assert captured_eval["include_rd_only_aralas"] is True
    assert captured_eval["fleurs_configs"] == ("kk_kz", "ru_ru")
    assert captured_eval["max_samples_per_split"] == 10

    # 2. data prepare-train dispatch
    captured_train_data: dict[str, object] = {}

    def _fake_prepare_train(
        output_dir: Path, mix_config_path: Path, **kwargs: object
    ) -> TrainCorpusSummary:
        captured_train_data["output_dir"] = output_dir
        captured_train_data["mix_config_path"] = mix_config_path
        captured_train_data.update(kwargs)
        return TrainCorpusSummary(
            output_dir=str(output_dir),
            mix_config_path=str(mix_config_path),
            policy_mode="commercial_clean",
            train_manifest_path=str(output_dir / "train.jsonl"),
            val_manifest_path=str(output_dir / "val.jsonl"),
            train_speakers_path=str(output_dir / "train_speakers.txt"),
            summary_path=str(output_dir / "train_corpus_summary.json"),
            total_train_entries=5,
            total_val_entries=1,
            total_train_duration_s=20.0,
            total_val_duration_s=4.0,
            unique_train_speakers=3,
            sources=(),
            skipped_sources=("common_voice_kk",),
        )

    monkeypatch.setattr(cli_mod, "prepare_clean_train_corpus", _fake_prepare_train)
    rc_pt = main(
        [
            "data",
            "prepare-train",
            "--output",
            str(tmp_path / "train_out"),
            "--mix-config",
            str(REPO_ROOT / "configs/data_mix_tier1_clean.yaml"),
            "--max-hours-per-source",
            "25.0",
            "--no-canon-b",
        ]
    )
    assert rc_pt == 0
    pt_json = json.loads(capsys.readouterr().out)
    assert pt_json["total_train_entries"] == 5
    assert captured_train_data["max_hours_per_source"] == 25.0
    assert captured_train_data["normalize_canon_b"] is False

    # 3. benchmark dispatch (markdown & json)
    dummy_report = evaluate_samples(
        [EvalSample(sample_id="s1", ref_text="Сәлем", hyp_text="Сәлем")]
    )
    captured_bench: dict[str, object] = {}

    def _fake_bench(manifest_path: Path, **kwargs: object) -> BenchmarkSummary:
        captured_bench["manifest_path"] = manifest_path
        captured_bench.update(kwargs)
        return BenchmarkSummary(
            model_id=str(kwargs["model_id"]),
            backend=str(kwargs["backend"]),
            manifest_path=str(manifest_path),
            num_samples=1,
            total_audio_s=3.5,
            wall_time_s=0.5,
            rtfx=7.0,
            num_devices=1,
            eval_report=dummy_report,
            predictions_path=str(tmp_path / "bench/predictions.jsonl"),
            report_json_path=str(tmp_path / "bench/report.json"),
            report_md_path=str(tmp_path / "bench/report.md"),
        )

    monkeypatch.setattr(cli_mod, "evaluate_manifest_multi_gpu", _fake_bench)
    rc_bm = main(
        [
            "benchmark",
            "--manifest",
            str(tmp_path / "eval.jsonl"),
            "--model",
            "Qwen/Qwen3-ASR-1.7B",
            "--output",
            str(tmp_path / "bench"),
            "--backend",
            "qwen3_asr",
            "--devices",
            "cuda:0",
            "cuda:1",
            "--format",
            "json",
        ]
    )
    assert rc_bm == 0
    bm_json = json.loads(capsys.readouterr().out)
    assert bm_json["rtfx"] == 7.0
    assert captured_bench["devices"] == ("cuda:0", "cuda:1")

    rc_bm_md = main(
        [
            "benchmark",
            "--manifest",
            str(tmp_path / "eval.jsonl"),
            "--model",
            "openai/whisper-large-v3-turbo",
            "--output",
            str(tmp_path / "bench"),
            "--backend",
            "whisper",
        ]
    )
    assert rc_bm_md == 0
    assert "whisper-large-v3-turbo" in capsys.readouterr().out

    # 4. train run-qwen3-asr dispatch & TrainingGateError exit code 2
    captured_cfg: list[object] = []

    def _fake_train(cfg: object) -> TrainingRunResult:
        captured_cfg.append(cfg)
        return TrainingRunResult(
            output_dir=tmp_path / "run",
            final_checkpoint_dir=tmp_path / "run/final",
            best_checkpoint_dir=tmp_path / "run/best",
            global_steps=10,
            epochs_completed=1,
            train_samples=100,
            val_samples=10,
            final_train_loss=0.42,
            best_val_loss=0.39,
            world_size=8,
            metrics_path=tmp_path / "run/train_metrics.jsonl",
        )

    monkeypatch.setattr(cli_mod, "run_qwen3_asr_training", _fake_train)
    rc_tr = main(
        [
            "train",
            "run-qwen3-asr",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "run"),
            "--max-steps",
            "10",
            "--use-lora",
        ]
    )
    assert rc_tr == 0
    tr_json = json.loads(capsys.readouterr().out)
    assert tr_json["world_size"] == 8
    assert tr_json["global_steps"] == 10
    assert len(captured_cfg) == 1
    parsed_cfg = captured_cfg[0]
    assert isinstance(parsed_cfg, Qwen3ASRRunConfig)
    assert parsed_cfg.max_steps == 10
    assert parsed_cfg.use_lora is True
    assert parsed_cfg.gradient_checkpointing is True
    assert parsed_cfg.policy_mode == PolicyMode.COMMERCIAL_CLEAN

    # Non-zero DDP rank suppresses stdout JSON summary.
    monkeypatch.setenv("RANK", "1")
    rc_rank1 = main(
        [
            "train",
            "run-qwen3-asr",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "run"),
            "--max-steps",
            "10",
        ]
    )
    assert rc_rank1 == 0
    assert capsys.readouterr().out == ""
    monkeypatch.delenv("RANK", raising=False)

    # Non-finite float rejected cleanly with exit 2 (allow_nan=False).
    def _fake_train_nan(_cfg: object) -> TrainingRunResult:
        return TrainingRunResult(
            output_dir=tmp_path / "run",
            final_checkpoint_dir=tmp_path / "run/final",
            best_checkpoint_dir=None,
            global_steps=1,
            epochs_completed=0,
            train_samples=1,
            val_samples=0,
            final_train_loss=float("nan"),
            best_val_loss=None,
            world_size=1,
            metrics_path=tmp_path / "run/train_metrics.jsonl",
        )

    monkeypatch.setattr(cli_mod, "run_qwen3_asr_training", _fake_train_nan)
    rc_nan = main(
        [
            "train",
            "run-qwen3-asr",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "run"),
        ]
    )
    assert rc_nan == 2
    assert "error:" in capsys.readouterr().err

    # Missing optional dependency / RuntimeError returns clean exit 2 without traceback.
    def _raise_missing_dep(*_args: object, **_kwargs: object) -> EvalSuiteSummary:
        raise ModuleNotFoundError("No module named 'datasets'")

    monkeypatch.setattr(cli_mod, "prepare_eval_suite", _raise_missing_dep)
    rc_imp = main(["data", "prepare-eval", "--output", str(tmp_path / "eval_out")])
    assert rc_imp == 2
    assert "datasets" in capsys.readouterr().err

    def _raise_runtime(*_args: object, **_kwargs: object) -> BenchmarkSummary:
        raise RuntimeError("GPU worker exited unexpectedly")

    monkeypatch.setattr(cli_mod, "evaluate_manifest_multi_gpu", _raise_runtime)
    rc_rt = main(
        [
            "benchmark",
            "--manifest",
            str(tmp_path / "eval.jsonl"),
            "--model",
            "Qwen/Qwen3-ASR-1.7B",
            "--output",
            str(tmp_path / "bench"),
        ]
    )
    assert rc_rt == 2
    assert "GPU worker" in capsys.readouterr().err

    # Unmocked blocked base model triggers TrainingGateError -> clean exit 2.
    monkeypatch.undo()
    rc_gate = main(
        [
            "train",
            "run-qwen3-asr",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "run"),
            "--base-model",
            "ai-sage/GigaAM-Multilingual-v2",
        ]
    )
    assert rc_gate == 2
    assert "error:" in capsys.readouterr().err


def test_cli_v030_synth_splices_tts_and_resume_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify v0.3.0 CLI wiring for synth-splices, synth-tts-cs, audio-attn-impl, and resume."""
    import quraq.cli as cli_mod
    from quraq.data.cs_synth import (
        CleanRoomGateError,
        SpliceSynthSummary,
        TTSSynthSummary,
    )
    from quraq.training.qwen3_asr_trainer import Qwen3ASRRunConfig, TrainingRunResult

    # 1. data synth-splices dispatch
    captured_sp: dict[str, object] = {}

    def _fake_splices(
        source_manifest: Path, output_dir: Path, **kwargs: object
    ) -> SpliceSynthSummary:
        captured_sp["source_manifest"] = source_manifest
        captured_sp["output_dir"] = output_dir
        captured_sp.update(kwargs)
        return SpliceSynthSummary(
            output_dir=str(output_dir),
            manifest_path=str(output_dir / "splices_train.jsonl"),
            summary_path=str(output_dir / "splice_summary.json"),
            dataset_id="quraq/mfa_splice_cs_tier1",
            policy_mode="commercial_clean",
            seed=42,
            cs_clips=5,
            mono_control_clips=5,
            total_clips=10,
            cs_duration_s=50.0,
            mono_control_duration_s=50.0,
            total_duration_s=100.0,
            mono_to_cs_clip_ratio=1.0,
            mono_to_cs_duration_ratio=1.0,
            pair_clip_counts={"kk+ru": 5},
            pair_duration_s={"kk+ru": 50.0},
            donor_counts_by_lang={"kk": 4, "ru": 4},
            skipped_donors=0,
        )

    monkeypatch.setattr(cli_mod, "synthesize_clean_room_splices", _fake_splices)
    rc_sp = main(
        [
            "data",
            "synth-splices",
            "--source-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "splices"),
            "--target-cs-hours",
            "12.0",
            "--mono-ratio",
            "1.0",
        ]
    )
    assert rc_sp == 0
    sp_json = json.loads(capsys.readouterr().out)
    assert sp_json["total_clips"] == 10

    # 2. data synth-tts-cs dispatch & CleanRoomGateError -> clean exit 2
    def _fake_tts(*_args: object, **_kwargs: object) -> TTSSynthSummary:
        return TTSSynthSummary(
            output_dir=str(tmp_path / "tts"),
            manifest_path=str(tmp_path / "tts/tts_cs_train.jsonl"),
            summary_path=str(tmp_path / "tts/tts_synth_summary.json"),
            dataset_id="quraq/synth_tts_cs_tier1",
            policy_mode="commercial_clean",
            seed=42,
            total_requested=4,
            kept_clips=4,
            dropped_cer=0,
            dropped_synth_error=0,
            total_duration_s=16.0,
            mean_roundtrip_cer=None,
            max_roundtrip_cer=0.20,
            ref_donors_available=2,
        )

    monkeypatch.setattr(cli_mod, "synthesize_tts_hybrid_cs", _fake_tts)
    rc_tts = main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(tmp_path / "ref.jsonl"),
            "--output",
            str(tmp_path / "tts"),
            "--count",
            "4",
        ]
    )
    assert rc_tts == 0
    assert json.loads(capsys.readouterr().out)["kept_clips"] == 4

    def _raise_clean_room(*_args: object, **_kwargs: object) -> SpliceSynthSummary:
        raise CleanRoomGateError("Aralas blocked")

    monkeypatch.setattr(cli_mod, "synthesize_clean_room_splices", _raise_clean_room)
    rc_cr = main(
        [
            "data",
            "synth-splices",
            "--source-manifest",
            str(tmp_path / "aralas.jsonl"),
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert rc_cr == 2
    assert "Aralas blocked" in capsys.readouterr().err

    # 3. train run-qwen3-asr --audio-attn-impl & --resume-from & skipped_steps
    captured_cfg: list[Qwen3ASRRunConfig] = []

    def _fake_train(cfg: Qwen3ASRRunConfig) -> TrainingRunResult:
        captured_cfg.append(cfg)
        return TrainingRunResult(
            output_dir=cfg.output_dir,
            final_checkpoint_dir=cfg.output_dir / "final",
            best_checkpoint_dir=None,
            global_steps=5,
            epochs_completed=1,
            train_samples=20,
            val_samples=0,
            final_train_loss=0.25,
            best_val_loss=None,
            world_size=8,
            metrics_path=cfg.output_dir / "train_metrics.jsonl",
            skipped_steps=0,
        )

    monkeypatch.setattr(cli_mod, "run_qwen3_asr_training", _fake_train)
    rc_tr = main(
        [
            "train",
            "run-qwen3-asr",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "run"),
            "--audio-attn-impl",
            "eager",
            "--resume-from",
            str(tmp_path / "prev_ckpt"),
        ]
    )
    assert rc_tr == 0
    tr_out = json.loads(capsys.readouterr().out)
    assert tr_out["skipped_steps"] == 0
    assert captured_cfg[0].audio_attn_implementation == "eager"
    assert captured_cfg[0].resume_from == tmp_path / "prev_ckpt"


def test_cli_train_run_stream_augment_presets_and_native_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import quraq.cli as cli_mod
    from quraq.training import StreamTrainConfig

    captured_stream: list[StreamTrainConfig] = []

    def _fake_stream(cfg: StreamTrainConfig) -> dict[str, object]:
        captured_stream.append(cfg)
        return {"global_steps": 10, "augment_preset": cfg.augment_preset}

    monkeypatch.setattr(cli_mod, "train_quraq_stream", _fake_stream)

    rc = main(
        [
            "train",
            "run-stream",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "stream_run"),
            "--augment-preset",
            "robust_telephony",
            "--augment-prob",
            "0.35",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["augment_preset"] == "robust_telephony"
    assert captured_stream[-1].augment_preset == "robust_telephony"
    assert captured_stream[-1].augment_prob == pytest.approx(0.35)

    rc_default = main(
        [
            "train",
            "run-stream",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "stream_run2"),
            "--augment-prob",
            "0.2",
        ]
    )
    assert rc_default == 0
    _ = capsys.readouterr()
    assert captured_stream[-1].augment_preset == "mild"
    assert captured_stream[-1].augment_prob == pytest.approx(0.2)

    rc_none = main(
        [
            "train",
            "run-stream",
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "stream_run3"),
        ]
    )
    assert rc_none == 0
    _ = capsys.readouterr()
    assert captured_stream[-1].augment_preset == "none"
    assert captured_stream[-1].augment_prob == 0.0

    # quraq native info
    rc_info = main(["native", "info"])
    assert rc_info == 0
    info_payload = json.loads(capsys.readouterr().out)
    assert set(info_payload["binaries"].keys()) == {
        "quraq-text",
        "quraq-dataprep",
        "quraq-serve",
    }

    # quraq native bench (alignment + dataprep missing graceful report)
    monkeypatch.setattr(cli_mod, "find_native_binary", lambda _name: None)
    rc_bench = main(
        ["native", "bench", "--pairs", "10", "--tokens-per-seq", "16", "--dataprep-files", "5"]
    )
    assert rc_bench == 0
    bench_payload = json.loads(capsys.readouterr().out)
    assert bench_payload["alignment"]["num_pairs"] == 10
    assert bench_payload["dataprep"]["available"] is False

    # Invalid bounds exit with code 2
    assert main(["native", "bench", "--dataprep-files", "-1"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["native", "bench", "--threads", "999"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_native_bench_dataprep_subprocess_paths_and_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse
    import subprocess

    import quraq.cli as cli_mod

    fake_bin = tmp_path / "quraq-dataprep"
    monkeypatch.setattr(cli_mod, "find_native_binary", lambda _name: fake_bin)
    monkeypatch.setattr(
        cli_mod,
        "benchmark_alignment_vs_python",
        lambda **_kw: {
            "num_pairs": 4,
            "tokens_per_seq": 8,
            "seed": 42,
            "python_seconds": 0.001,
            "python_ms": 1.0,
            "native_available": False,
            "native_binary": None,
            "native_seconds": None,
            "native_ms": None,
            "speedup": None,
            "parity_exact": None,
        },
    )

    # 1. bool-is-int rejection on direct Namespace calls
    with pytest.raises(ValueError, match="--dataprep-files"):
        cli_mod._cmd_native_bench(
            argparse.Namespace(
                pairs=4,
                tokens_per_seq=8,
                seed=1,
                dataprep_files=True,
                threads=None,
                decode_samples=False,
                dedup_audio=False,
            )
        )
    with pytest.raises(ValueError, match="--threads"):
        cli_mod._cmd_native_bench(
            argparse.Namespace(
                pairs=4,
                tokens_per_seq=8,
                seed=1,
                dataprep_files=5,
                threads=True,
                decode_samples=False,
                dedup_audio=False,
            )
        )
    with pytest.raises(ValueError, match="--decode-samples"):
        cli_mod._cmd_native_bench(
            argparse.Namespace(
                pairs=4,
                tokens_per_seq=8,
                seed=1,
                dataprep_files=5,
                threads=2,
                decode_samples="yes",
                dedup_audio=False,
            )
        )

    # 2. Happy path + trusted metadata overwrite protection (available/binary cannot be spoofed)
    seen: dict[str, object] = {}

    def _fake_ok(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen["cmd"] = cmd
        seen["shell"] = kwargs.get("shell")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "available": False,
                    "binary": "/spoofed/bin",
                    "num_files": 12,
                    "files_per_sec": 5000.0,
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_ok)
    rc_ok = main(
        [
            "native",
            "bench",
            "--pairs",
            "4",
            "--tokens-per-seq",
            "8",
            "--dataprep-files",
            "12",
            "--threads",
            "4",
            "--decode-samples",
            "--dedup-audio",
        ]
    )
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert seen["shell"] is False
    assert seen["cmd"] == [
        str(fake_bin),
        "bench",
        "--num-files=12",
        "--threads=4",
        "--decode-samples",
        "--dedup-audio",
    ]
    assert out_ok["dataprep"]["available"] is True
    assert out_ok["dataprep"]["binary"] == str(fake_bin)
    assert out_ok["dataprep"]["num_files"] == 12

    # 3. Non-zero exit with control characters sanitized from stderr
    monkeypatch.setattr(
        cli_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="\x1b[31mbad\x00\x9bboom"
        ),
    )
    assert (
        main(["native", "bench", "--pairs", "4", "--tokens-per-seq", "8", "--dataprep-files", "5"])
        == 2
    )
    err_txt = capsys.readouterr().err
    assert "exited with code 1" in err_txt
    assert "\x1b" not in err_txt and "\x00" not in err_txt and "\x9b" not in err_txt

    # 4. Timeout
    def _fake_timeout(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=120.0)

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_timeout)
    assert (
        main(["native", "bench", "--pairs", "4", "--tokens-per-seq", "8", "--dataprep-files", "5"])
        == 2
    )
    assert "timed out" in capsys.readouterr().err

    # 5. Oversized stdout rejected
    monkeypatch.setattr(cli_mod, "MAX_NATIVE_STDOUT_BYTES", 16)
    monkeypatch.setattr(
        cli_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout='{"x": "' + "a" * 32 + '"}', stderr=""
        ),
    )
    assert (
        main(["native", "bench", "--pairs", "4", "--tokens-per-seq", "8", "--dataprep-files", "5"])
        == 2
    )
    assert "exceeded size limit" in capsys.readouterr().err
    monkeypatch.setattr(cli_mod, "MAX_NATIVE_STDOUT_BYTES", 64 * 1024 * 1024)

    # 6. Malformed JSON, non-dict JSON, and non-finite NaN JSON rejected
    for bad_stdout, match_str in (
        ("{not-json", "malformed JSON"),
        ("[1, 2, 3]", "JSON object"),
        ('{"files_per_sec": NaN}', "Non-finite JSON constant"),
    ):
        monkeypatch.setattr(
            cli_mod.subprocess,
            "run",
            lambda cmd, _s=bad_stdout, **_kw: subprocess.CompletedProcess(
                cmd, 0, stdout=_s, stderr=""
            ),
        )
        assert (
            main(
                [
                    "native",
                    "bench",
                    "--pairs",
                    "4",
                    "--tokens-per-seq",
                    "8",
                    "--dataprep-files",
                    "5",
                ]
            )
            == 2
        )
        assert match_str in capsys.readouterr().err


def test_cli_itn_export_and_eval_cascade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import quraq.cli as cli_mod
    from quraq.export import OnnxExportConfig, OnnxExportResult
    from quraq.serve_bridge import ServeBridgeError

    # 1. quraq itn
    assert main(["itn", "И даже в Бразилии двадцать три процента."]) == 0
    assert capsys.readouterr().out.strip() == "И даже в Бразилии 23%."

    # 2. quraq data apply-itn
    in_m = tmp_path / "in.jsonl"
    out_m = tmp_path / "out.jsonl"
    in_m.write_text(
        json.dumps(
            {
                "id": "u1",
                "audio_path": "u1.wav",
                "duration_s": 2.0,
                "text": "Ну, семьдесят тысяч.",
                "dataset": "bond005/sova_rudevices",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "data",
                "apply-itn",
                "--input",
                str(in_m),
                "--output",
                str(out_m),
                "--datasets",
                "bond005/sova_rudevices",
            ]
        )
        == 0
    )
    itn_stats = json.loads(capsys.readouterr().out)
    assert itn_stats["modified_rows"] == 1
    assert "70000" in out_m.read_text(encoding="utf-8")

    # 3. quraq export onnx-stream (mocked exporter)
    seen_cfg: list[OnnxExportConfig] = []

    def _fake_export(cfg: OnnxExportConfig) -> OnnxExportResult:
        seen_cfg.append(cfg)
        return OnnxExportResult(
            onnx_path=str(cfg.output_dir / "quraq_stream_encoder_ctc.onnx"),
            int8_onnx_path=None,
            manifest_path=str(cfg.output_dir / "onnx_export_manifest.json"),
            spm_model_path=str(cfg.output_dir / "spm.model"),
            stream_config_path=str(cfg.output_dir / "quraq_stream_config.json"),
            opset_version=cfg.opset_version,
            onnx_bytes=1234,
            int8_bytes=None,
            parity_verified=cfg.verify_parity,
            max_abs_diff=1e-4,
            mean_abs_diff=2e-5,
            sha256="0" * 64,
        )

    monkeypatch.setattr(cli_mod, "export_quraq_stream_onnx", _fake_export)
    assert (
        main(
            [
                "export",
                "onnx-stream",
                "--checkpoint",
                str(tmp_path / "ckpt"),
                "--output",
                str(tmp_path / "onnx_out"),
                "--opset",
                "17",
            ]
        )
        == 0
    )
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["opset_version"] == 17
    assert seen_cfg[0].verify_parity is True

    # 4. quraq eval-cascade (mocked + env var secret + ServeBridgeError -> exit 2)
    monkeypatch.setenv("QURAQ_TEST_API_KEY", "secret-token")
    seen_modes: list[str] = []

    def _fake_eval_cascade(
        _manifest: Path,
        *,
        gateway_url: str,
        cascade_mode: str = "auto",
        api_key: str | None = None,
        **_kw: object,
    ) -> dict[str, object]:
        assert gateway_url == "http://127.0.0.1:8080"
        assert api_key == "secret-token"
        seen_modes.append(cascade_mode)
        return {
            "cascade_mode": cascade_mode,
            "total_samples": 2,
            "escalated_count": 1 if cascade_mode == "auto" else 0,
            "escalation_rate": 0.5 if cascade_mode == "auto" else 0.0,
            "fallback_count": 0,
            "mean_latency_ms": 25.0,
            "p95_latency_ms": 30.0,
            "rtfx": 40.0,
            "strict": {"wer": 0.1, "cer": 0.04, "pc_f1": 0.9},
            "script_agnostic": {"wer": 0.1},
        }

    monkeypatch.setattr(cli_mod, "evaluate_cascade_e2e", _fake_eval_cascade)
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--modes",
                "stream",
                "auto",
                "--api-key-env",
                "QURAQ_TEST_API_KEY",
                "--format",
                "markdown",
            ]
        )
        == 0
    )
    md = capsys.readouterr().out
    assert "stream" in md and "auto" in md
    assert seen_modes == ["stream", "auto"]

    def _fail_cascade(*_a: object, **_kw: object) -> dict[str, object]:
        raise ServeBridgeError("gateway unreachable")

    monkeypatch.setattr(cli_mod, "evaluate_cascade_e2e", _fail_cascade)
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
            ]
        )
        == 2
    )
    assert "gateway unreachable" in capsys.readouterr().err

    # 5. --api-key-env raw secret redaction, unset/whitespace env vars, --format json, and bounds
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--api-key-env",
                "sk-live-super-secret-token",
            ]
        )
        == 2
    )
    err_secret = capsys.readouterr().err
    assert "sk-live-super-secret-token" not in err_secret
    assert "valid environment variable name" in err_secret

    monkeypatch.setenv("QURAQ_WS_KEY", "   ")
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--api-key-env",
                "QURAQ_WS_KEY",
            ]
        )
        == 2
    )
    assert "unset or empty" in capsys.readouterr().err

    monkeypatch.delenv("QURAQ_MISSING_KEY", raising=False)
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--api-key-env",
                "QURAQ_MISSING_KEY",
            ]
        )
        == 2
    )
    assert "unset or empty" in capsys.readouterr().err

    monkeypatch.setattr(cli_mod, "evaluate_cascade_e2e", _fake_eval_cascade)
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--modes",
                "auto",
                "--api-key-env",
                "QURAQ_TEST_API_KEY",
                "--format",
                "json",
            ]
        )
        == 0
    )
    json_out = json.loads(capsys.readouterr().out)
    assert "auto" in json_out

    # Invalid numeric bounds across CLI commands -> exit 2
    assert main(["itn", "--min-standalone", "1", "двадцать"]) == 2
    _ = capsys.readouterr()
    assert (
        main(
            [
                "export",
                "onnx-stream",
                "--checkpoint",
                str(tmp_path / "ckpt"),
                "--output",
                str(tmp_path / "onnx_out"),
                "--opset",
                "99",
            ]
        )
        == 2
    )
    _ = capsys.readouterr()
    assert (
        main(
            [
                "export",
                "onnx-stream",
                "--checkpoint",
                str(tmp_path / "ckpt"),
                "--output",
                str(tmp_path / "onnx_out"),
                "--max-parity-abs-diff=nan",
            ]
        )
        == 2
    )
    _ = capsys.readouterr()
    monkeypatch.undo()
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--timeout=-1",
            ]
        )
        == 2
    )
    _ = capsys.readouterr()
    assert (
        main(
            [
                "eval-cascade",
                "--manifest",
                str(in_m),
                "--gateway-url",
                "http://127.0.0.1:8080",
                "--max-samples",
                "0",
            ]
        )
        == 2
    )
    _ = capsys.readouterr()


def test_public_repo_ip_and_secret_hygiene() -> None:
    """Guard against committed private keys and Hugging Face / GitHub credentials."""
    # Dynamically constructed patterns so this test never triggers leak scanners.
    forbidden = [
        (
            "private_key_block",
            re.compile(r"-----BEGIN [A-Z0-9 ]*" + "PRIVATE" + r" KEY-----"),
        ),
        (
            "hf_access_credential",
            re.compile(r"(?<![A-Za-z0-9_])" + "hf" + r"_[A-Za-z0-9]{20,}"),
        ),
        (
            "github_credential",
            re.compile(
                r"(?<![A-Za-z0-9_])(?:"
                + "ghp"
                + r"_[A-Za-z0-9]+|"
                + "github_pat"
                + r"_[A-Za-z0-9_]+)"
            ),
        ),
    ]
    skip_dirs = {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "target",
    }
    violations: list[str] = []

    for path in REPO_ROOT.rglob("*"):
        if (
            any(part in skip_dirs or part.startswith("target-") for part in path.parts)
            or not path.is_file()
        ):
            continue
        raw = path.read_bytes()
        if b"\x00" in raw and not (raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff")):
            continue
        text = raw.decode("utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for label, pattern in forbidden:
            if pattern.search(text):
                violations.append(f"{rel}: matched {label}")

    assert violations == [], f"Public-repo hygiene violations: {violations}"
