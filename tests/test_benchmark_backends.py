"""Integration tests for SALM/Stream benchmark backends and CLI glue."""

from __future__ import annotations

import contextlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quraq import cli
from quraq.data.augment import AudioAugmentConfig
from quraq.eval import gpu_eval
from quraq.training.salm_trainer import SALMTrainingResult


class _FakeTorch:
    bfloat16 = "bf16"
    float32 = "fp32"

    @staticmethod
    @contextlib.contextmanager
    def inference_mode() -> Any:
        yield


def test_salm_backend_load_calls_eval_and_transcribes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: dict[str, Any] = {"eval_called": False, "from_pretrained": None, "generate_batch": None}

    class _FakeSALMRuntime:
        def eval(self) -> _FakeSALMRuntime:
            calls["eval_called"] = True
            return self

        def generate_batch(
            self,
            waveforms: list[Any],
            *,
            sample_rate: int,
            max_new_tokens: int,
            context: str,
        ) -> list[str]:
            calls["generate_batch"] = (len(waveforms), sample_rate, max_new_tokens, context)
            return ["Сәлем, deploy дайын!"] * len(waveforms)

    class _FakeSALMMod:
        class QuraqSALMRuntime:
            @staticmethod
            def from_pretrained(
                path: Path, *, device: str, dtype: Any, is_trainable: bool
            ) -> _FakeSALMRuntime:
                calls["from_pretrained"] = (path, device, dtype, is_trainable)
                return _FakeSALMRuntime()

    def _fake_import(name: str) -> Any:
        if name == "torch":
            return _FakeTorch
        if name == "quraq.training.salm_model":
            return _FakeSALMMod
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(gpu_eval.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda *_args, **_kwargs: ([0.0] * 1600, 16000),
    )

    backend = gpu_eval._create_builtin_backend(
        "salm",
        model_id=str(tmp_path / "salm_ckpt"),
        device="cpu",
        batch_size=4,
        max_new_tokens=128,
        language=None,
        context="Kubernetes",
        audio_root=tmp_path,
    )
    assert isinstance(backend, gpu_eval.QuraqSALMBackend)
    assert backend.backend_name == "salm"
    seg = gpu_eval.AudioSegmentSpec(
        sample_id="s1",
        audio_path=str(tmp_path / "a.wav"),
        offset_s=0.0,
        duration_s=1.0,
        sample_rate_hz=16000,
        ref_text="ref",
        speaker_id="spk1",
        dataset="test",
        words=(),
    )
    out = backend.transcribe_batch([seg])
    assert out == [("Сәлем, deploy дайын!", "")]
    assert calls["eval_called"] is True
    assert calls["from_pretrained"] == (str(tmp_path / "salm_ckpt"), "cpu", "fp32", False)
    assert calls["generate_batch"] == (1, 16000, 128, "Kubernetes")


def test_stream_backend_load_and_transcribe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: dict[str, Any] = {}

    class _FakeStreamRuntime:
        def transcribe_batch(self, waveforms: list[Any], *, sample_rate: int) -> list[str]:
            calls["transcribe_batch"] = (len(waveforms), sample_rate)
            return ["Қазақстан"] * len(waveforms)

    class _FakeStreamMod:
        class QuraqStreamModelRuntime:
            @staticmethod
            def from_pretrained(path: Path, *, device: str, dtype: Any) -> _FakeStreamRuntime:
                calls["from_pretrained"] = (path, device, dtype)
                return _FakeStreamRuntime()

    def _fake_import(name: str) -> Any:
        if name == "torch":
            return _FakeTorch
        if name == "quraq.training.stream_trainer":
            return _FakeStreamMod
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(gpu_eval.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda *_args, **_kwargs: ([0.0] * 1600, 16000),
    )

    backend = gpu_eval._create_builtin_backend(
        "stream",
        model_id=str(tmp_path / "stream_ckpt"),
        device="cpu",
        batch_size=8,
        max_new_tokens=64,
        language=None,
        context="",
        audio_root=tmp_path,
    )
    assert isinstance(backend, gpu_eval.QuraqStreamBackend)
    assert backend.backend_name == "stream"
    seg = gpu_eval.AudioSegmentSpec(
        sample_id="s1",
        audio_path=str(tmp_path / "a.wav"),
        offset_s=0.0,
        duration_s=1.0,
        sample_rate_hz=16000,
        ref_text="ref",
        speaker_id="spk1",
        dataset="test",
        words=(),
    )
    out = backend.transcribe_batch([seg])
    assert out == [("Қазақстан", "")]
    assert calls["from_pretrained"] == (str(tmp_path / "stream_ckpt"), "cpu", "fp32")
    assert calls["transcribe_batch"] == (1, 16000)


def test_picklable_waveform_augmenter_survives_pickle_and_bad_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RANK", "not-a-number")
    aug = cli._PicklableWaveformAugmenter(AudioAugmentConfig(prob=1.0), base_seed=7)
    out1 = aug([0.1] * 320, 16000)
    assert len(out1) >= 160
    restored = pickle.loads(pickle.dumps(aug))  # noqa: S301
    assert restored._rng is None
    out2 = restored([0.1] * 320, 16000)
    assert len(out2) >= 160


@pytest.mark.parametrize("subcmd", ["run-salm", "run-stream"])
@pytest.mark.parametrize("bad_prob", ["-0.5", "nan", "-inf", "1.5"])
def test_cli_train_rejects_invalid_augment_prob(
    subcmd: str, bad_prob: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(
        [
            "train",
            subcmd,
            "--train-manifest",
            str(tmp_path / "train.jsonl"),
            "--output",
            str(tmp_path / "out"),
            f"--augment-prob={bad_prob}",
        ]
    )
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_train_run_salm_and_stream_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def _fake_salm(cfg: Any, *, augment_fn: Any = None) -> SALMTrainingResult:
        seen["salm"] = (cfg, augment_fn)
        return SALMTrainingResult(
            output_dir=tmp_path / "salm_out",
            final_checkpoint_dir=tmp_path / "salm_out" / "final",
            best_checkpoint_dir=tmp_path / "salm_out" / "best",
            stage=cfg.stage,
            global_steps=10,
            skipped_steps=0,
            epochs_completed=1,
            train_samples=4,
            val_samples=2,
            final_train_loss=0.25,
            best_val_loss=0.30,
            world_size=1,
            metrics_path=tmp_path / "salm_out" / "train_metrics.jsonl",
        )

    def _fake_stream(cfg: Any, *, augment_fn: Any = None) -> dict[str, Any]:
        seen["stream"] = (cfg, augment_fn)
        return {"global_steps": 12, "best_val_loss": 0.42}

    monkeypatch.setattr(cli, "run_salm_training", _fake_salm)
    monkeypatch.setattr(cli, "train_quraq_stream", _fake_stream)

    rc1 = cli.main(
        [
            "train",
            "run-salm",
            "--train-manifest",
            str(tmp_path / "t.jsonl"),
            "--output",
            str(tmp_path / "salm_out"),
            "--augment-prob",
            "0.5",
        ]
    )
    assert rc1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["global_steps"] == 10
    assert isinstance(seen["salm"][1], cli._PicklableWaveformAugmenter)

    rc2 = cli.main(
        [
            "train",
            "run-stream",
            "--train-manifest",
            str(tmp_path / "t.jsonl"),
            "--output",
            str(tmp_path / "stream_out"),
            "--augment-prob",
            "0.0",
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["global_steps"] == 12
    assert seen["stream"][1] is None


def test_cli_release_package_and_audit_and_flag_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen3_asr"}\n', encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")

    out_dir = tmp_path / "release_out"

    # Guard: --dry-run without --upload must fail closed
    rc_bad = cli.main(
        [
            "release",
            "package-hf",
            "--repo-id",
            "unbatch/quraq-1.7b",
            "--model-name",
            "Quraq-1.7B-v1",
            "--track",
            "qwen3_asr",
            "--base-model",
            "Qwen/Qwen3-ASR-1.7B",
            "--license",
            "apache-2.0",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out_dir),
            "--train-datasets",
            "govnejri/kazakh_speech_mfa_punctuation",
            "--dry-run",
        ]
    )
    assert rc_bad == 2
    assert "--upload" in capsys.readouterr().err

    # Guard: duplicate --benchmark suite name must fail closed
    rc_dup = cli.main(
        [
            "release",
            "package-hf",
            "--repo-id",
            "unbatch/quraq-1.7b",
            "--model-name",
            "Quraq-1.7B-v1",
            "--track",
            "qwen3_asr",
            "--base-model",
            "Qwen/Qwen3-ASR-1.7B",
            "--license",
            "apache-2.0",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out_dir),
            "--train-datasets",
            "govnejri/kazakh_speech_mfa_punctuation",
            "--benchmark",
            "fleurs_kk=a.json",
            "--benchmark",
            "fleurs_kk=b.json",
        ]
    )
    assert rc_dup == 2
    assert "Duplicate" in capsys.readouterr().err

    # End-to-end clean package + dry-run upload + audit
    rc_ok = cli.main(
        [
            "release",
            "package-hf",
            "--repo-id",
            "unbatch/quraq-1.7b",
            "--model-name",
            "Quraq-1.7B-v1",
            "--track",
            "qwen3_asr",
            "--base-model",
            "Qwen/Qwen3-ASR-1.7B",
            "--license",
            "apache-2.0",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(out_dir),
            "--train-datasets",
            "govnejri/kazakh_speech_mfa_punctuation",
            "--upload",
            "--dry-run",
        ]
    )
    assert rc_ok == 0
    pkg_out = json.loads(capsys.readouterr().out)
    assert pkg_out["leak_audit_passed"] is True
    assert pkg_out["upload"]["dry_run"] is True

    rc_audit = cli.main(["release", "audit", str(out_dir)])
    assert rc_audit == 0
    audit_out = json.loads(capsys.readouterr().out)
    assert audit_out["clean"] is True
    assert SimpleNamespace(**audit_out).violation_count == 0
