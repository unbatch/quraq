"""Unit and integration tests for CLI commands, version bump, and exports."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

import quraq
from quraq import cli
from quraq import data as qdata
from quraq import eval as qeval
from quraq import training as qtraining
from quraq.data.cs_synth import LongStitchConfig, LongStitchSummary
from quraq.data.hf_ingest import TelephonyEvalSuiteSummary
from quraq.data.license_gate import PolicyMode
from quraq.eval.gpu_eval import (
    QuraqSALMBackend,
    QuraqStreamBackend,
    Qwen3ASRBackend,
    WhisperBackend,
)
from quraq.training.qwen3_asr_trainer import Qwen3ASRRunConfig, TrainingRunResult
from quraq.training.salm_trainer import SALMTrainingResult


def _write_sine_wav(path: Path, *, sr: int = 16_000, duration_s: float = 0.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(sr * duration_s))
    samples = [
        round(0.35 * 32767.0 * math.sin(2.0 * math.pi * 440.0 * idx / sr))
        for idx in range(n_frames)
    ]
    raw = struct.pack(f"<{n_frames}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw)


def test_version_and_public_exports(capsys: pytest.CaptureFixture[str]) -> None:
    assert quraq.__version__ == "1.0.0"
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert "1.0.0" in capsys.readouterr().out
    assert hasattr(quraq, "native")
    assert hasattr(quraq, "export")
    assert hasattr(quraq, "serve_bridge")
    assert "native" in quraq.__all__
    assert "export" in quraq.__all__
    assert "serve_bridge" in quraq.__all__

    for sym in (
        "KAZAKH_STT_REPO_ID",
        "OPEN_STT_CALLS_REPO_ID",
        "SOVA_RUDEVICES_REPO_ID",
        "TelephonyEvalSuiteSummary",
        "build_degraded_telephony_manifest",
        "prepare_telephony_eval_suite",
        "DEFAULT_LONG_STITCH_DATASET_ID",
        "LongStitchConfig",
        "LongStitchSummary",
        "stitch_long_form_utterances",
    ):
        assert hasattr(qdata, sym), f"Missing quraq.data.{sym}"
        assert sym in qdata.__all__, f"Missing quraq.data.__all__ entry {sym}"

    for sym in (
        "ABSOLUTE_NOISE_FLOOR_DBFS",
        "ALLOWED_CALL_EXTENSIONS",
        "MAX_ALLOWED_SEGMENT_S",
        "MAX_LOOP_NGRAM",
        "NOISE_SNR_MARGIN_DB",
        "VALID_CHANNELS",
        "CallModelSpec",
        "CallSegment",
        "VADConfig",
        "compare_models_on_calls",
        "detect_repetition_loop",
        "discover_call_files",
        "prepare_call_segments",
        "segment_call_waveform",
    ):
        assert hasattr(qeval, sym), f"Missing quraq.eval.{sym}"
        assert sym in qeval.__all__, f"Missing quraq.eval.__all__ entry {sym}"

    assert "detect_devices" in qeval.__all__
    assert hasattr(qtraining, "AugmentPreset")
    assert "AugmentPreset" in qtraining.__all__


def test_cli_import_has_no_heavy_ml_deps() -> None:
    heavy = ("torch", "transformers", "qwen_asr", "peft", "soundfile", "safetensors", "datasets")
    code = (
        "import sys, quraq.cli; "
        f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
        "assert not loaded, f'Heavy deps imported: {loaded}'"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_eval_calls_model_parsing_and_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls_dir = tmp_path / "calls"
    call_wav = calls_dir / "call_01.wav"
    _write_sine_wav(call_wav)

    refs_path = tmp_path / "refs.json"
    refs_path.write_text(
        json.dumps({"call_01": "Сәлем, deploy жасаймыз"}, ensure_ascii=False),
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    captured: dict[str, Any] = {}

    def _fake_compare(
        call_files: list[Path],
        models: list[qeval.CallModelSpec],
        output_dir: Path,
        *,
        references: dict[str, str] | None = None,
        split_stereo: bool = True,
        vad_config: qeval.VADConfig | None = None,
    ) -> dict[str, Any]:
        captured["call_files"] = call_files
        captured["models"] = models
        captured["output_dir"] = output_dir
        captured["references"] = references
        captured["split_stereo"] = split_stereo
        captured["vad_config"] = vad_config
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "call_comparison_report.md").write_text(
            "# Mock Comparison\n\nOK\n",
            encoding="utf-8",
        )
        return {
            "num_calls": len(call_files),
            "models": [{"name": m.name} for m in models],
            "report_md_path": "call_comparison_report.md",
        }

    monkeypatch.setattr(cli, "compare_models_on_calls", _fake_compare)

    rc = cli.main(
        [
            "eval-calls",
            "--input",
            str(calls_dir),
            "--model",
            r"cand=qwen3_asr:C:\models\best",
            "--model",
            "base=whisper:openai/whisper-large-v3-turbo",
            "--model",
            "salm_m=salm:/models/salm_ckpt",
            "--model",
            "stream_m=stream:unbatch/quraq-stream-0.6b",
            "--output",
            str(out_dir),
            "--references",
            str(refs_path),
            "--no-split-stereo",
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--max-new-tokens",
            "256",
            "--language",
            "Kazakh",
            "--context",
            "Kubernetes",
            "--vad-threshold-db",
            "-40.0",
            "--max-segment-s",
            "20.0",
            "--min-speech-s",
            "0.5",
            "--min-silence-s",
            "0.6",
            "--pad-ms",
            "120.0",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["num_calls"] == 1
    assert captured["split_stereo"] is False
    assert captured["references"] == {"call_01": "Сәлем, deploy жасаймыз"}
    assert captured["output_dir"] == out_dir
    assert captured["vad_config"] == qeval.VADConfig(
        energy_threshold_db=-40.0,
        max_segment_s=20.0,
        min_speech_s=0.5,
        min_silence_s=0.6,
        pad_ms=120.0,
    )

    models = captured["models"]
    assert len(models) == 4
    assert isinstance(models[0].backend, Qwen3ASRBackend)
    assert models[0].name == "cand"
    assert models[0].backend.model_id == r"C:\models\best"
    assert models[0].backend._audio_root == out_dir

    assert isinstance(models[1].backend, WhisperBackend)
    assert models[1].backend.model_id == "openai/whisper-large-v3-turbo"
    assert models[1].backend._audio_root == out_dir

    assert isinstance(models[2].backend, QuraqSALMBackend)
    assert models[2].backend.model_id == "/models/salm_ckpt"
    assert models[2].backend._audio_root == out_dir

    assert isinstance(models[3].backend, QuraqStreamBackend)
    assert models[3].backend.model_id == "unbatch/quraq-stream-0.6b"
    assert models[3].backend._audio_root == out_dir

    # Markdown output prints generated report file.
    rc_md = cli.main(
        [
            "eval-calls",
            "--input",
            str(call_wav),
            "--model",
            "base=whisper:openai/whisper-large-v3-turbo",
            "--output",
            str(out_dir),
            "--format",
            "markdown",
        ]
    )
    assert rc_md == 0
    assert "# Mock Comparison" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad_models",
    [
        ["no_equals_sign"],
        ["=qwen3_asr:foo/bar"],
        ["m1=no_colon"],
        ["m1=bad_backend:foo/bar"],
        ["m1=qwen3_asr:"],
        ["m1=qwen3_asr:   "],
        ["dup=qwen3_asr:a/b", "dup=whisper:c/d"],
        ["bad\nname=qwen3_asr:a/b"],
    ],
)
def test_eval_calls_rejects_invalid_model_specs(
    bad_models: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    call_wav = tmp_path / "call.wav"
    _write_sine_wav(call_wav)
    argv = ["eval-calls", "--input", str(call_wav), "--output", str(tmp_path / "out")]
    for spec in bad_models:
        argv.extend(["--model", spec])
    rc = cli.main(argv)
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_eval_calls_empty_dir_and_path_escape_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "empty_calls"
    empty_dir.mkdir()
    rc_empty = cli.main(
        [
            "eval-calls",
            "--input",
            str(empty_dir),
            "--model",
            "m1=whisper:openai/whisper-large-v3-turbo",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert rc_empty == 2
    assert "No supported call audio files" in capsys.readouterr().err

    call_wav = tmp_path / "call.wav"
    _write_sine_wav(call_wav)

    def _escape_compare(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {"report_md_path": "../escape.md"}

    monkeypatch.setattr(cli, "compare_models_on_calls", _escape_compare)
    rc_esc = cli.main(
        [
            "eval-calls",
            "--input",
            str(call_wav),
            "--model",
            "m1=whisper:openai/whisper-large-v3-turbo",
            "--output",
            str(tmp_path / "out"),
            "--format",
            "markdown",
        ]
    )
    assert rc_esc == 2
    assert "escapes output_dir" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"call_01": NaN}',
        '{"call_01": Infinity}',
        '{"call_01": "a", "call_01": "b"}',
        '["not", "an", "object"]',
        '{"call_01": 123}',
        '{"   ": "text"}',
        "{invalid",
    ],
)
def test_load_references_json_strict_validation(
    bad_json: str,
    tmp_path: Path,
) -> None:
    ref_file = tmp_path / "refs.json"
    ref_file.write_text(bad_json, encoding="utf-8")
    with pytest.raises(ValueError):
        cli._load_references_json(ref_file)


def test_load_references_json_rejects_dir_utf8_and_oversized(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="regular file"):
        cli._load_references_json(tmp_path)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        cli._load_references_json(bad_utf8)

    big = tmp_path / "big.json"
    big.write_text('{"a": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds limit"):
        cli._load_references_json(big, max_file_bytes=4)


def test_prepare_telephony_eval_mocked_and_e2e_skip_hf_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Build synthetic clean WAV manifest for real end-to-end degradation.
    src_dir = tmp_path / "src_eval"
    wav_path = src_dir / "utt1.wav"
    _write_sine_wav(wav_path, sr=16_000, duration_s=1.2)
    src_manifest = src_dir / "fleurs_kk.jsonl"
    src_manifest.write_text(
        json.dumps(
            {
                "id": "utt1",
                "audio_path": "utt1.wav",
                "duration_s": 1.2,
                "text": "Сәлем, бұл тест.",
                "sample_rate_hz": 16000,
                "split": "test",
                "dataset": "google/fleurs",
                "language": "kk",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. Real E2E with --skip-hf-suite --degrade-manifest (deterministic across runs).
    out_a = tmp_path / "tel_a"
    out_b = tmp_path / "tel_b"
    for out_dir in (out_a, out_b):
        rc = cli.main(
            [
                "data",
                "prepare-telephony-eval",
                "--output",
                str(out_dir),
                "--skip-hf-suite",
                "--degrade-manifest",
                f"fleurs_kk={src_manifest}",
                "--codec",
                "g711_alaw",
                "--snr-db",
                "14.0",
                "--seed",
                "77",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["skip_hf_suite"] is True
        assert "fleurs_kk" in payload["degraded_manifests"]
        deg_info = payload["degraded_manifests"]["fleurs_kk"]
        assert deg_info["dataset_tag"] == "quraq/telephony_8k_fleurs_kk"
        assert deg_info["written_entries"] == 1

    man_a = out_a / "clean" / "telephony_8k_fleurs_kk.jsonl"
    man_b = out_b / "clean" / "telephony_8k_fleurs_kk.jsonl"
    assert man_a.is_file()
    row_a = json.loads(man_a.read_text(encoding="utf-8").strip())
    row_b = json.loads(man_b.read_text(encoding="utf-8").strip())
    assert row_a["id"] == "utt1"
    assert row_a["text"] == "Сәлем, бұл тест."
    wav_a = (man_a.parent / row_a["audio_path"]).read_bytes()
    wav_b = (man_b.parent / row_b["audio_path"]).read_bytes()
    assert wav_a == wav_b

    # 2. Mocked prepare_telephony_eval_suite wiring.
    seen_hf: dict[str, Any] = {}

    def _fake_prepare_tel(output_dir: Path, **kwargs: object) -> TelephonyEvalSuiteSummary:
        seen_hf["output_dir"] = output_dir
        seen_hf.update(kwargs)
        return TelephonyEvalSuiteSummary(
            output_dir=str(output_dir),
            summary_path=str(output_dir / "telephony_eval_suite_summary.json"),
            include_rd_only_calls=bool(kwargs.get("include_rd_only_calls", False)),
            clean_manifests={"sova_rudevices_test": str(output_dir / "clean/sova.jsonl")},
            rd_only_manifests={},
            split_stats=(),
        )

    monkeypatch.setattr(cli, "prepare_telephony_eval_suite", _fake_prepare_tel)
    rc_hf = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(tmp_path / "hf_tel"),
            "--include-rd-only-calls",
            "--max-samples",
            "25",
            "--min-duration",
            "1.5",
            "--max-duration",
            "24.0",
            "--seed",
            "99",
        ]
    )
    assert rc_hf == 0
    hf_json = json.loads(capsys.readouterr().out)
    assert hf_json["degraded_manifests"] == {}
    assert seen_hf["include_rd_only_calls"] is True
    assert seen_hf["max_samples"] == 25
    assert seen_hf["min_duration_s"] == 1.5
    assert seen_hf["max_duration_s"] == 24.0
    assert seen_hf["seed"] == 99


@pytest.mark.parametrize(
    "bad_entries",
    [
        ["../escape=a.jsonl"],
        ["a/b=a.jsonl"],
        [r"a\b=a.jsonl"],
        ["bad suite=a.jsonl"],
        ["CON=a.jsonl"],
        ["foo__bar=a.jsonl"],
        ["no_equals"],
        ["=a.jsonl"],
        ["suite="],
        ["Foo=a.jsonl", "foo=b.jsonl"],
    ],
)
def test_prepare_telephony_eval_rejects_unsafe_degrade_manifest(
    bad_entries: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["data", "prepare-telephony-eval", "--output", str(tmp_path / "out"), "--skip-hf-suite"]
    for item in bad_entries:
        argv.extend(["--degrade-manifest", item])
    rc = cli.main(argv)
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_prepare_telephony_eval_requires_degrade_with_skip_hf_and_validates_snr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_skip = cli.main(
        ["data", "prepare-telephony-eval", "--output", str(tmp_path / "out"), "--skip-hf-suite"]
    )
    assert rc_skip == 2
    assert "--skip-hf-suite" in capsys.readouterr().err

    rc_snr = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(tmp_path / "out"),
            "--skip-hf-suite",
            "--degrade-manifest",
            "ok=missing.jsonl",
            "--snr-db=nan",
        ]
    )
    assert rc_snr == 2
    assert "error:" in capsys.readouterr().err


def test_data_stitch_long_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, Any] = {}

    def _fake_stitch(
        source_manifest: Path,
        output_dir: Path,
        *,
        audio_root: Path | None = None,
        config: LongStitchConfig | None = None,
    ) -> LongStitchSummary:
        seen["source_manifest"] = source_manifest
        seen["output_dir"] = output_dir
        seen["audio_root"] = audio_root
        seen["config"] = config
        return LongStitchSummary(
            output_dir=str(output_dir),
            manifest_path=str(output_dir / "long_stitch_train.jsonl"),
            summary_path=str(output_dir / "long_stitch_summary.json"),
            dataset_id="quraq/long_form_stitch_tier2",
            policy_mode="commercial_clean",
            seed=123,
            same_speaker_only=False,
            stitched_clips=10,
            total_duration_s=180.0,
            mean_duration_s=18.0,
            groups_available=2,
            skipped_donors=1,
            mean_utterances_per_stitch=3.0,
        )

    monkeypatch.setattr(cli, "stitch_long_form_utterances", _fake_stitch)
    rc = cli.main(
        [
            "data",
            "stitch-long",
            "--source-manifest",
            str(tmp_path / "donors.jsonl"),
            "--output",
            str(tmp_path / "stitched"),
            "--audio-root",
            str(tmp_path / "audio"),
            "--target-hours",
            "5.0",
            "--min-target-s",
            "10.0",
            "--max-target-s",
            "24.0",
            "--pause-ms-min",
            "200",
            "--pause-ms-max",
            "600",
            "--no-same-speaker-only",
            "--allow-unknown-speaker-fallback",
            "--policy",
            "commercial_clean",
            "--seed",
            "123",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stitched_clips"] == 10
    assert seen["source_manifest"] == tmp_path / "donors.jsonl"
    assert seen["output_dir"] == tmp_path / "stitched"
    assert seen["audio_root"] == tmp_path / "audio"
    cfg = seen["config"]
    assert isinstance(cfg, LongStitchConfig)
    assert cfg.target_hours == 5.0
    assert cfg.min_target_s == 10.0
    assert cfg.max_target_s == 24.0
    assert cfg.pause_ms_min == 200
    assert cfg.pause_ms_max == 600
    assert cfg.same_speaker_only is False
    assert cfg.allow_unknown_speaker_fallback is True
    assert cfg.policy_mode is PolicyMode.COMMERCIAL_CLEAN
    assert cfg.seed == 123


def test_train_augment_preset_robust_telephony_all_tracks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_qwen: list[Qwen3ASRRunConfig] = []
    captured_salm: list[Any] = []
    captured_stream: list[Any] = []

    def _fake_qwen(cfg: Qwen3ASRRunConfig) -> TrainingRunResult:
        captured_qwen.append(cfg)
        return TrainingRunResult(
            output_dir=cfg.output_dir,
            final_checkpoint_dir=cfg.output_dir / "final",
            best_checkpoint_dir=None,
            global_steps=1,
            epochs_completed=1,
            train_samples=1,
            val_samples=0,
            final_train_loss=0.1,
            best_val_loss=None,
            world_size=1,
            metrics_path=cfg.output_dir / "train_metrics.jsonl",
        )

    def _fake_salm(cfg: Any, *, augment_fn: Any = None) -> SALMTrainingResult:
        captured_salm.append((cfg, augment_fn))
        return SALMTrainingResult(
            output_dir=cfg.output_dir,
            final_checkpoint_dir=cfg.output_dir / "final",
            best_checkpoint_dir=None,
            stage=cfg.stage,
            global_steps=1,
            skipped_steps=0,
            epochs_completed=1,
            train_samples=1,
            val_samples=0,
            final_train_loss=0.1,
            best_val_loss=None,
            world_size=1,
            metrics_path=cfg.output_dir / "train_metrics.jsonl",
        )

    def _fake_stream(cfg: Any, *, augment_fn: Any = None) -> dict[str, Any]:
        captured_stream.append((cfg, augment_fn))
        return {"global_steps": 1}

    monkeypatch.setattr(cli, "run_qwen3_asr_training", _fake_qwen)
    monkeypatch.setattr(cli, "run_salm_training", _fake_salm)
    monkeypatch.setattr(cli, "train_quraq_stream", _fake_stream)

    assert (
        cli.main(
            [
                "train",
                "run-qwen3-asr",
                "--train-manifest",
                str(tmp_path / "t.jsonl"),
                "--output",
                str(tmp_path / "q_out"),
                "--augment-prob",
                "0.35",
                "--augment-preset",
                "robust_telephony",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert captured_qwen[0].augment_preset == "robust_telephony"
    assert captured_qwen[0].augment_prob == 0.35

    assert (
        cli.main(
            [
                "train",
                "run-salm",
                "--train-manifest",
                str(tmp_path / "t.jsonl"),
                "--output",
                str(tmp_path / "run-salm_out"),
                "--augment-prob",
                "0.4",
                "--augment-preset",
                "robust_telephony",
                "--max-duration",
                "24.0",
            ]
        )
        == 0
    )
    capsys.readouterr()
    aug_fn = captured_salm[0][1]
    assert isinstance(aug_fn, cli._PicklableWaveformAugmenter)
    assert aug_fn._config.prob == 0.4
    assert aug_fn._config.telephony_codec_prob > 0.0
    assert aug_fn._config.speakerphone_echo_prob > 0.0
    assert aug_fn._config.voip_plc_prob > 0.0
    assert aug_fn._config.max_output_duration_s == 24.0

    # --augment-prob 0.0 with robust_telephony must remain a no-op (augment_fn=None).
    assert (
        cli.main(
            [
                "train",
                "run-salm",
                "--train-manifest",
                str(tmp_path / "t.jsonl"),
                "--output",
                str(tmp_path / "run-salm_noop"),
                "--augment-prob",
                "0.0",
                "--augment-preset",
                "robust_telephony",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert captured_salm[1][1] is None

    # run-stream natively wires augment_preset & augment_prob into StreamTrainConfig.
    assert (
        cli.main(
            [
                "train",
                "run-stream",
                "--train-manifest",
                str(tmp_path / "t.jsonl"),
                "--output",
                str(tmp_path / "run-stream_out"),
                "--augment-prob",
                "0.4",
                "--augment-preset",
                "robust_telephony",
                "--max-duration",
                "24.0",
            ]
        )
        == 0
    )
    capsys.readouterr()
    stream_cfg, stream_aug_fn = captured_stream[0]
    assert stream_aug_fn is None
    assert stream_cfg.augment_preset == "robust_telephony"
    assert stream_cfg.augment_prob == 0.4
    assert stream_cfg.max_audio_duration_s == 24.0

    assert (
        cli.main(
            [
                "train",
                "run-stream",
                "--train-manifest",
                str(tmp_path / "t.jsonl"),
                "--output",
                str(tmp_path / "run-stream_noop"),
                "--augment-prob",
                "0.0",
                "--augment-preset",
                "robust_telephony",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert captured_stream[1][0].augment_prob == 0.0
    assert captured_stream[1][1] is None

    # Invalid preset rejected cleanly by argparse.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "train",
                "run-qwen3-asr",
                "--train-manifest",
                str(tmp_path / "t.jsonl"),
                "--output",
                str(tmp_path / "q_bad"),
                "--augment-preset",
                "unknown_preset",
            ]
        )
    assert exc_info.value.code == 2


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "rd_dataset",
    ["InflexionLab/Aralas", "Joarnixon/open-stt-calls"],
)
def test_prepare_telephony_eval_rd_only_routing_and_mixed_rejection(
    rd_dataset: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src_dir = tmp_path / "rd_src"
    _write_sine_wav(src_dir / "u1.wav", sr=16_000, duration_s=1.1)
    rd_manifest = src_dir / "calls.jsonl"
    rd_row = {
        "id": "u1",
        "audio_path": "u1.wav",
        "duration_s": 1.1,
        "text": "Тест қоңырау",
        "sample_rate_hz": 16000,
        "split": "test",
        "dataset": rd_dataset,
        "language": "kk",
    }
    _write_manifest(rd_manifest, [rd_row])

    # Refused without --allow-rd-only-degrade.
    out_dir = tmp_path / "tel_out"
    rc_block = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(out_dir),
            "--skip-hf-suite",
            "--degrade-manifest",
            f"calls_eval={rd_manifest}",
        ]
    )
    assert rc_block == 2
    assert "--allow-rd-only-degrade" in capsys.readouterr().err
    assert not (out_dir / "clean").exists()

    # Allowed with --allow-rd-only-degrade and routed strictly under rd_only/<suite>/.
    rc_allow = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(out_dir),
            "--skip-hf-suite",
            "--allow-rd-only-degrade",
            "--degrade-manifest",
            f"calls_eval={rd_manifest}",
        ]
    )
    assert rc_allow == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["degraded_manifests"] == {}
    assert "calls_eval" in payload["degraded_rd_only_manifests"]
    rd_out_manifest = out_dir / "rd_only" / "calls_eval" / "telephony_8k_calls_eval.jsonl"
    assert rd_out_manifest.is_file()
    assert not (out_dir / "clean" / "telephony_8k_calls_eval.jsonl").exists()

    # Mixed clean + RED manifest must fail closed even with --allow-rd-only-degrade.
    _write_sine_wav(src_dir / "u2.wav", sr=16_000, duration_s=1.1)
    mixed_manifest = src_dir / "mixed.jsonl"
    clean_row = {
        "id": "u2",
        "audio_path": "u2.wav",
        "duration_s": 1.1,
        "text": "Таза тест",
        "sample_rate_hz": 16000,
        "split": "test",
        "dataset": "google/fleurs",
        "language": "kk",
    }
    _write_manifest(mixed_manifest, [clean_row, rd_row])
    rc_mixed = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(tmp_path / "tel_mixed"),
            "--skip-hf-suite",
            "--allow-rd-only-degrade",
            "--degrade-manifest",
            f"mix_suite={mixed_manifest}",
        ]
    )
    assert rc_mixed == 2
    assert "mixes clean" in capsys.readouterr().err


def test_prepare_telephony_eval_self_overwrite_and_independent_suite_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "tel_self"
    clean_dir = out_dir / "clean"
    _write_sine_wav(clean_dir / "u1.wav", sr=16_000, duration_s=1.1)
    self_manifest = clean_dir / "telephony_8k_fleurs_kk.jsonl"
    _write_manifest(
        self_manifest,
        [
            {
                "id": "u1",
                "audio_path": "u1.wav",
                "duration_s": 1.1,
                "text": "Сәлем",
                "sample_rate_hz": 16000,
                "split": "test",
                "dataset": "google/fleurs",
                "language": "kk",
            }
        ],
    )
    rc_self = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(out_dir),
            "--skip-hf-suite",
            "--degrade-manifest",
            f"fleurs_kk={self_manifest}",
        ]
    )
    assert rc_self == 2
    assert "equals output path" in capsys.readouterr().err

    # Distinct suites receive distinct SHA-256-derived RNG draws for the same --seed.
    rng_states: dict[str, float] = {}

    def _fake_augment(samples: Any, _sr: int, _cfg: Any, rng: Any = None) -> Any:
        rng_states[current_suite] = rng.random()
        return samples

    current_suite = ""

    def _fake_build(
        _src: Path,
        out_manifest: Path,
        *,
        degrade_fn: Any,
        dataset_tag: str,
    ) -> dict[str, Any]:
        nonlocal current_suite
        current_suite = dataset_tag
        degrade_fn([0.1] * 1600, 16000)
        return {"output_manifest": str(out_manifest), "dataset_tag": dataset_tag}

    monkeypatch.setattr(cli, "augment_waveform", _fake_augment)
    monkeypatch.setattr(cli, "build_degraded_telephony_manifest", _fake_build)

    src_a = tmp_path / "src_a.jsonl"
    src_b = tmp_path / "src_b.jsonl"
    _write_sine_wav(tmp_path / "a.wav", sr=16_000, duration_s=1.0)
    clean_entry = {
        "id": "c1",
        "audio_path": "a.wav",
        "duration_s": 1.0,
        "text": "Сәлем",
        "sample_rate_hz": 16000,
        "split": "test",
        "dataset": "Tim2190/kazakh-codeswitch-asr",
        "language": "kk",
    }
    _write_manifest(src_a, [clean_entry])
    _write_manifest(src_b, [clean_entry])

    rc_multi = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(tmp_path / "tel_multi"),
            "--skip-hf-suite",
            "--seed",
            "42",
            "--degrade-manifest",
            f"suite_a={src_a}",
            "--degrade-manifest",
            f"suite_b={src_b}",
        ]
    )
    assert rc_multi == 0
    capsys.readouterr()
    assert rng_states["quraq/telephony_8k_suite_a"] != rng_states["quraq/telephony_8k_suite_b"]


def test_load_references_json_bom_symlinks_and_deep_nesting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # UTF-8 BOM accepted.
    bom_file = tmp_path / "refs_bom.json"
    bom_file.write_bytes(b"\xef\xbb\xbf" + json.dumps({"call_01": "Сәлем"}).encode("utf-8"))
    assert cli._load_references_json(bom_file) == {"call_01": "Сәлем"}

    # Deep nesting / RecursionError raises ValueError instead of crashing.
    deep_file = tmp_path / "deep.json"
    deep_file.write_text('{"a": "b"}', encoding="utf-8")
    real_loads = cli.json.loads

    def _raise_recursion(*_args: Any, **_kwargs: Any) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(cli.json, "loads", _raise_recursion)
    with pytest.raises(ValueError, match="nesting depth exceeded"):
        cli._load_references_json(deep_file)
    monkeypatch.setattr(cli.json, "loads", real_loads)

    # Leaf symlink rejected.
    monkeypatch.setattr(cli, "_is_symlink_or_junction", lambda p: p == bom_file)
    with pytest.raises(ValueError, match="symlink"):
        cli._load_references_json(bom_file)

    # Ancestor symlink rejected.
    nested_dir = tmp_path / "ancestor_dir"
    nested_dir.mkdir()
    nested_ref = nested_dir / "refs.json"
    nested_ref.write_text('{"c": "ok"}', encoding="utf-8")
    monkeypatch.setattr(cli, "_is_symlink_or_junction", lambda p: p == nested_dir)
    with pytest.raises(ValueError, match="symlink"):
        cli._load_references_json(nested_ref)


def test_eval_calls_rejects_symlink_report_abs_path_and_stream_bad_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    call_wav = tmp_path / "call.wav"
    _write_sine_wav(call_wav)
    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()
    md_path = out_dir / "call_comparison_report.md"
    md_path.write_text("# Report\n", encoding="utf-8")

    # --max-new-tokens 0 rejected even for stream backend.
    rc_tok = cli.main(
        [
            "eval-calls",
            "--input",
            str(call_wav),
            "--model",
            "s=stream:unbatch/quraq-stream-0.6b",
            "--output",
            str(out_dir),
            "--max-new-tokens",
            "0",
        ]
    )
    assert rc_tok == 2
    assert "--max-new-tokens" in capsys.readouterr().err

    # Absolute report_md_path rejected.
    monkeypatch.setattr(
        cli,
        "compare_models_on_calls",
        lambda *_args, **_kwargs: {"report_md_path": str(md_path.resolve())},
    )
    rc_abs = cli.main(
        [
            "eval-calls",
            "--input",
            str(call_wav),
            "--model",
            "s=stream:unbatch/quraq-stream-0.6b",
            "--output",
            str(out_dir),
            "--format",
            "markdown",
        ]
    )
    assert rc_abs == 2
    assert "Invalid report path" in capsys.readouterr().err

    # Symlinked report file rejected.
    monkeypatch.setattr(
        cli,
        "compare_models_on_calls",
        lambda *_args, **_kwargs: {"report_md_path": "call_comparison_report.md"},
    )
    monkeypatch.setattr(cli, "_is_symlink_or_junction", lambda p: p == md_path)
    rc_sym = cli.main(
        [
            "eval-calls",
            "--input",
            str(call_wav),
            "--model",
            "s=stream:unbatch/quraq-stream-0.6b",
            "--output",
            str(out_dir),
            "--format",
            "markdown",
        ]
    )
    assert rc_sym == 2
    assert "symlink" in capsys.readouterr().err


@pytest.mark.parametrize("subcmd", ["run-salm", "run-stream"])
@pytest.mark.parametrize("bad_max_dur", ["0", "-1.0", "0.005", "nan", "inf"])
def test_train_salm_stream_reject_invalid_max_duration(
    subcmd: str,
    bad_max_dur: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(
        [
            "train",
            subcmd,
            "--train-manifest",
            str(tmp_path / "t.jsonl"),
            "--output",
            str(tmp_path / "out"),
            f"--max-duration={bad_max_dur}",
        ]
    )
    assert rc == 2
    assert "--max-duration" in capsys.readouterr().err


def test_c1_control_chars_and_dot_in_suite_name_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    call_wav = tmp_path / "call.wav"
    _write_sine_wav(call_wav)
    rc_c1_model = cli.main(
        [
            "eval-calls",
            "--input",
            str(call_wav),
            "--model",
            "bad\x85name=whisper:openai/whisper-large-v3-turbo",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert rc_c1_model == 2
    assert "control characters" in capsys.readouterr().err

    rc_c1_path = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(tmp_path / "out"),
            "--skip-hf-suite",
            "--degrade-manifest",
            "ok=bad\x85path.jsonl",
        ]
    )
    assert rc_c1_path == 2
    assert "control chars" in capsys.readouterr().err

    rc_dot = cli.main(
        [
            "data",
            "prepare-telephony-eval",
            "--output",
            str(tmp_path / "out"),
            "--skip-hf-suite",
            "--degrade-manifest",
            "fleurs.kk=a.jsonl",
        ]
    )
    assert rc_dot == 2
    assert "ASCII letters, digits" in capsys.readouterr().err


def test_pep562_lazy_subpackage_exports_and_zero_runtime_warnings() -> None:
    # Fresh subprocess checks: zero RuntimeWarning on -m execution & lazy package init.
    for mod in ("quraq.serve_bridge", "quraq.cli"):
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-W", "error::RuntimeWarning", "-m", mod, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mod} failed: {proc.stderr or proc.stdout}"
        assert "RuntimeWarning" not in proc.stderr

    lazy_check = (
        "import sys, quraq; "
        "assert 'quraq.serve_bridge' not in sys.modules; "
        "assert 'quraq.cli' not in sys.modules; "
        "assert callable(quraq.orthography.clean_speech); "
        "assert hasattr(quraq.evaluation, 'evaluate_jsonl'); "
        "assert hasattr(quraq.serve_bridge, 'evaluate_cascade_e2e'); "
        "names = dir(quraq); "
        "assert all(n in names for n in quraq.__all__)"
    )
    proc_lazy = subprocess.run(  # noqa: S603
        [sys.executable, "-W", "error::RuntimeWarning", "-c", lazy_check],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_lazy.returncode == 0, proc_lazy.stderr or proc_lazy.stdout

    with pytest.raises(AttributeError):
        _ = quraq.__getattr__("definitely_nonexistent_subpackage")


def test_cli_clean_speech_normalize_and_eval_cascade_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    live_mic = (
        "Менің атым арын, мен қазақша сөйлеймін, енді, ыы мен адеманы жақсы көремін, "
        "мен і, , университетте оқимын. Қазір қазақ университетінде."
    )
    expected_live = (
        "Менің атым арын, мен қазақша сөйлеймін, енді мен адеманы жақсы көремін, "
        "мен университетте оқимын. Қазір қазақ университетінде."
    )

    # Positional text (exact live-mic regression)
    rc = cli.main(["clean-speech", live_mic])
    assert rc == 0
    assert capsys.readouterr().out.strip() == expected_live

    # --stdin + --format json
    monkeypatch.setattr(sys, "stdin", io.StringIO("Э-э, мен мен барамын."))
    rc_stdin = cli.main(["clean-speech", "--stdin", "--format", "json"])
    assert rc_stdin == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "input": "Э-э, мен мен барамын.",
        "text": "Мен барамын.",
        "changed": True,
    }

    # --no-fillers toggle
    rc_nf = cli.main(["clean-speech", "--no-fillers", "Э-э, мен мен барамын."])
    assert rc_nf == 0
    assert capsys.readouterr().out.strip() == "Э-э, мен барамын."

    # Missing text and both text + --stdin fail cleanly with exit 2
    assert cli.main(["clean-speech"]) == 2
    assert "Provide input text" in capsys.readouterr().err
    assert cli.main(["clean-speech", "--stdin", "сәлем"]) == 2
    assert "Cannot specify both" in capsys.readouterr().err

    # normalize --clean-speech
    rc_norm = cli.main(["normalize", "--clean-speech", "ТикТогында, ыы, , контент жасаймыз"])
    assert rc_norm == 0
    assert capsys.readouterr().out.strip() == "TikTok-ында, content жасаймыз"

    # eval-cascade --clean-speech forwarding
    captured_cs: list[bool] = []

    def _fake_eval_cascade(manifest_path: Path, **kwargs: Any) -> dict[str, Any]:
        _ = manifest_path
        captured_cs.append(bool(kwargs.get("clean_speech", False)))
        return {"cascade_mode": kwargs["cascade_mode"], "num_samples": 0}

    monkeypatch.setattr(cli, "evaluate_cascade_e2e", _fake_eval_cascade)
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("", encoding="utf-8")

    rc_ec_on = cli.main(
        [
            "eval-cascade",
            "--manifest",
            str(manifest),
            "--gateway-url",
            "http://127.0.0.1:8080",
            "--modes",
            "auto",
            "--clean-speech",
            "--format",
            "json",
        ]
    )
    assert rc_ec_on == 0
    _ = capsys.readouterr()
    assert captured_cs == [True]

    rc_ec_off = cli.main(
        [
            "eval-cascade",
            "--manifest",
            str(manifest),
            "--gateway-url",
            "http://127.0.0.1:8080",
            "--modes",
            "auto",
            "--format",
            "json",
        ]
    )
    assert rc_ec_off == 0
    _ = capsys.readouterr()
    assert captured_cs == [True, False]


def test_synth_tts_cs_max_cer_warning_and_verifier_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ref_manifest = tmp_path / "ref.jsonl"
    ref_manifest.write_text("", encoding="utf-8")
    out_dir = tmp_path / "tts_out"

    # Half-specified verifier flags fail fast with exit code 2.
    rc_only_backend = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
            "--asr-verifier-backend",
            "stream",
        ]
    )
    assert rc_only_backend == 2
    assert "must be provided together" in capsys.readouterr().err

    rc_only_model = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
            "--asr-verifier-model",
            "unbatch/quraq-stream-0.6b",
        ]
    )
    assert rc_only_model == 2
    assert "must be provided together" in capsys.readouterr().err

    class _DummySummary:
        def to_dict(self) -> dict[str, Any]:
            return {"synthesized": 0}

    recorded: list[dict[str, Any]] = []

    def _fake_synth(*args: Any, **kwargs: Any) -> _DummySummary:
        _ = args
        recorded.append(kwargs)
        return _DummySummary()

    monkeypatch.setattr(cli, "generate_hybrid_cs_utterances", lambda count, seed: [])
    monkeypatch.setattr(cli, "Qwen3TTSBackend", lambda model_path, device: object())
    monkeypatch.setattr(cli, "synthesize_tts_hybrid_cs", _fake_synth)

    # Explicit --max-cer without verifier emits stderr warning.
    rc_warn = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
            "--max-cer",
            "0.15",
        ]
    )
    assert rc_warn == 0
    captured = capsys.readouterr()
    assert "warning: --max-cer has no effect" in captured.err
    assert recorded[-1]["roundtrip_asr_fn"] is None
    assert recorded[-1]["max_roundtrip_cer"] == pytest.approx(0.15)

    # Without explicit --max-cer and without verifier: no warning, default 0.20.
    rc_default = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
        ]
    )
    assert rc_default == 0
    assert capsys.readouterr().err == ""
    assert recorded[-1]["roundtrip_asr_fn"] is None
    assert recorded[-1]["max_roundtrip_cer"] == pytest.approx(0.20)

    # With both --asr-verifier-backend and --asr-verifier-model: verifies & unloads cleanly.
    unloaded = {"called": False}

    class _FakeStreamBackend:
        def __init__(self, model_id: str, **kwargs: Any) -> None:
            self.model_id = model_id
            self.kwargs = kwargs

        def transcribe_batch(self, segments: list[Any]) -> list[tuple[str, str]]:
            assert len(segments) == 1
            assert segments[0].duration_s > 0.0
            return [("kubernetes-те pod", "kk")]

        def unload(self) -> None:
            unloaded["called"] = True

    monkeypatch.setattr(cli, "QuraqStreamBackend", _FakeStreamBackend)
    probe_wav = out_dir / "probe.wav"
    _write_sine_wav(probe_wav)

    def _fake_synth_invoke(*args: Any, **kwargs: Any) -> _DummySummary:
        _ = args
        fn = kwargs["roundtrip_asr_fn"]
        assert callable(fn)
        assert fn(probe_wav) == "kubernetes-те pod"
        recorded.append(kwargs)
        return _DummySummary()

    monkeypatch.setattr(cli, "synthesize_tts_hybrid_cs", _fake_synth_invoke)
    rc_ver = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
            "--asr-verifier-backend",
            "stream",
            "--asr-verifier-model",
            "unbatch/quraq-stream-0.6b",
            "--max-cer",
            "0.12",
        ]
    )
    assert rc_ver == 0
    assert capsys.readouterr().err == ""
    assert unloaded["called"] is True
    assert recorded[-1]["max_roundtrip_cer"] == pytest.approx(0.12)


@pytest.mark.parametrize("bad_cer", ["nan", "inf", "-0.1", "1.5"])
def test_synth_tts_cs_rejects_invalid_max_cer_upfront(
    bad_cer: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ref_manifest = tmp_path / "ref.jsonl"
    ref_manifest.write_text("", encoding="utf-8")
    called = {"synth": False, "backend": False}

    def _fail_backend(*_args: Any, **_kwargs: Any) -> Any:
        called["backend"] = True
        raise AssertionError("Backend must not be constructed on invalid --max-cer")

    def _fail_synth(*_args: Any, **_kwargs: Any) -> Any:
        called["synth"] = True
        raise AssertionError("Synthesis must not run on invalid --max-cer")

    monkeypatch.setattr(cli, "Qwen3TTSBackend", _fail_backend)
    monkeypatch.setattr(cli, "QuraqStreamBackend", _fail_backend)
    monkeypatch.setattr(cli, "synthesize_tts_hybrid_cs", _fail_synth)

    rc = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(tmp_path / "out"),
            f"--max-cer={bad_cer}",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--max-cer must be a finite float in [0.0, 1.0]" in err
    assert "warning:" not in err
    assert called == {"synth": False, "backend": False}


def test_synth_tts_cs_whitespace_model_unload_on_error_and_corrupt_wav(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ref_manifest = tmp_path / "ref.jsonl"
    ref_manifest.write_text("", encoding="utf-8")
    out_dir = tmp_path / "tts_err_out"

    # Whitespace-only --asr-verifier-model rejected with exit 2.
    rc_ws = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
            "--asr-verifier-backend",
            "stream",
            "--asr-verifier-model",
            "   ",
        ]
    )
    assert rc_ws == 2
    assert "non-empty model ID" in capsys.readouterr().err

    # verifier_backend.unload() still runs in finally: when synthesis raises.
    unloaded = {"called": False}

    class _FakeStreamBackend:
        def __init__(self, model_id: str, **kwargs: Any) -> None:
            self.model_id = model_id
            self.kwargs = kwargs

        def transcribe_batch(self, segments: list[Any]) -> list[tuple[str, str]]:
            _ = segments
            return [("", "")]

        def unload(self) -> None:
            unloaded["called"] = True

    monkeypatch.setattr(cli, "QuraqStreamBackend", _FakeStreamBackend)
    monkeypatch.setattr(cli, "generate_hybrid_cs_utterances", lambda count, seed: [])
    monkeypatch.setattr(cli, "Qwen3TTSBackend", lambda model_path, device: object())

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("synthetic synthesis failure")

    monkeypatch.setattr(cli, "synthesize_tts_hybrid_cs", _boom)

    rc_err = cli.main(
        [
            "data",
            "synth-tts-cs",
            "--ref-manifest",
            str(ref_manifest),
            "--output",
            str(out_dir),
            "--asr-verifier-backend",
            "stream",
            "--asr-verifier-model",
            "unbatch/quraq-stream-0.6b",
        ]
    )
    assert rc_err == 2
    assert "synthetic synthesis failure" in capsys.readouterr().err
    assert unloaded["called"] is True

    # Corrupt/non-WAV file raises clean ValueError (never raw wave.Error).
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_VALID_AUDIO_FILE_HEADER")
    _backend, verifier_fn = cli._build_roundtrip_asr_verifier(
        "stream",
        "unbatch/quraq-stream-0.6b",
        device="cpu",
        output_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="Unable to read synthesized audio"):
        verifier_fn(corrupt_wav)


def test_cli_clean_speech_toggles_and_bounded_stdin_overflow(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from quraq.orthography import DEFAULT_MAX_INPUT_CHARS

    # --no-stutters
    assert cli.main(["clean-speech", "--no-stutters", "Мен мен барамын."]) == 0
    assert capsys.readouterr().out.strip() == "Мен мен барамын."

    # --no-punctuation
    assert cli.main(["clean-speech", "--no-punctuation", "Сәлем , , қалайсың ?"]) == 0
    assert capsys.readouterr().out.strip() == "Сәлем , , қалайсың ?"

    # --no-case
    assert cli.main(["clean-speech", "--no-case", "э-э, бүгін жақсы күн."]) == 0
    assert capsys.readouterr().out.strip() == "бүгін жақсы күн."

    # Bounded --stdin overflow -> clean exit code 2, no raw traceback
    monkeypatch.setattr(sys, "stdin", io.StringIO("a" * (DEFAULT_MAX_INPUT_CHARS + 5)))
    rc_overflow = cli.main(["clean-speech", "--stdin"])
    assert rc_overflow == 2
    err = capsys.readouterr().err
    assert "max_input_chars" in err
    assert "Traceback" not in err


def test_cli_clean_speech_piped_utf8_stdin_under_non_utf8_locale() -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    raw_in = "Э-э, қазақша сөйлеймін, і, , университетте!".encode()
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-X", "utf8=0", "-m", "quraq.cli", "clean-speech", "--stdin"],
        input=raw_in,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert proc.stdout.decode("utf-8").strip() == "Қазақша сөйлеймін, университетте!"


def _package_hf_argv(tmp_path: Path, *extra: str) -> list[str]:
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir(exist_ok=True)
    (ckpt / "config.json").write_text('{"model_type": "qwen3_asr"}\n', encoding="utf-8")
    return [
        "release",
        "package-hf",
        "--repo-id",
        "unbatch/quraq-1.7b",
        "--model-name",
        "Quraq-1.7B",
        "--track",
        "qwen3_asr",
        "--base-model",
        "Qwen/Qwen3-ASR-1.7B",
        "--license",
        "apache-2.0",
        "--checkpoint",
        str(ckpt),
        "--output",
        str(tmp_path / "release_out"),
        "--train-datasets",
        "issai/Kazakh_Speech_Corpus_2",
        *extra,
    ]


_CUSTOM_CARD = (
    "---\n"
    "language: [kk, ru, en]\n"
    "license: apache-2.0\n"
    "base_model: Qwen/Qwen3-ASR-1.7B\n"
    "pipeline_tag: automatic-speech-recognition\n"
    "---\n\n# Custom card\n"
)


def test_cli_release_package_hf_uses_custom_model_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    card = tmp_path / "card.md"
    card.write_text(_CUSTOM_CARD, encoding="utf-8")

    rc = cli.main(_package_hf_argv(tmp_path, "--model-card", str(card)))

    assert rc == 0, capsys.readouterr().err
    assert (tmp_path / "release_out" / "README.md").read_text(encoding="utf-8") == _CUSTOM_CARD


def test_cli_release_package_hf_rejects_model_card_with_other_license(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    card = tmp_path / "card.md"
    card.write_text(_CUSTOM_CARD.replace("apache-2.0", "cc-by-4.0"), encoding="utf-8")

    rc = cli.main(_package_hf_argv(tmp_path, "--model-card", str(card)))

    assert rc == 2
    assert "license" in capsys.readouterr().err
    assert not (tmp_path / "release_out").exists()
