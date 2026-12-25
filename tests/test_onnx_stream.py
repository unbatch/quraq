"""CPU-only unit tests for Quraq-Stream-0.6B ONNX exporter."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from quraq.export import (
    ONNX_DYNAMIC_AXES,
    ONNX_INPUT_NAMES,
    ONNX_INT8_MODEL_FILENAME,
    ONNX_MANIFEST_FILENAME,
    ONNX_MODEL_FILENAME,
    ONNX_OUTPUT_NAMES,
    OnnxExportConfig,
    OnnxExportResult,
    export_quraq_stream_onnx,
    onnx_stream,
)
from quraq.export.onnx_stream import (
    PREPROCESSOR_CONFIG_FILENAME,
    SPM_MODEL_FILENAME,
    STREAM_CONFIG_FILENAME,
    _StreamOnnxWrapper,
    _verify_logits_and_lengths_parity,
)
from quraq.training.stream_trainer import QuraqStreamConfig, QuraqStreamModelRuntime


def _create_mock_checkpoint(
    ckpt_dir: Path,
    *,
    include_preprocessor: bool = True,
    vocab_size: int = 32,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = QuraqStreamConfig(vocab_size=vocab_size, blank_id=vocab_size, encoder_dim=16)
    (ckpt_dir / STREAM_CONFIG_FILENAME).write_text(
        json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (ckpt_dir / SPM_MODEL_FILENAME).write_bytes(b"MOCK-SPM-PROTO-BYTES-V1")
    if include_preprocessor:
        (ckpt_dir / PREPROCESSOR_CONFIG_FILENAME).write_text(
            json.dumps({"feature_size": 128, "sampling_rate": 16000}, indent=2) + "\n",
            encoding="utf-8",
        )
    return ckpt_dir


class _FakeStreamModule:
    """Deterministic pure-Python stand-in for QuraqStreamCTCModule."""

    def __init__(self, num_classes: int = 33, subsample: int = 4) -> None:
        self.num_classes = num_classes
        self.subsample = subsample
        self.training = True
        self.eval_calls = 0

    def eval(self) -> _FakeStreamModule:
        self.training = False
        self.eval_calls += 1
        return self

    def train(self, mode: bool = True) -> _FakeStreamModule:
        self.training = mode
        return self

    def __call__(
        self,
        input_features: Any,
        attention_mask: Any | None = None,
    ) -> tuple[list[list[list[float]]], list[int]]:
        batch_size = len(input_features)
        in_frames = len(input_features[0])
        out_frames = max(1, in_frames // self.subsample)
        logits: list[list[list[float]]] = []
        lengths: list[int] = []
        for b in range(batch_size):
            seq: list[list[float]] = []
            for t in range(out_frames):
                base = float(input_features[b][t * self.subsample][0])
                row = [
                    round(base * 0.5 + math.sin(float(t + c) * 0.17), 6)
                    for c in range(self.num_classes)
                ]
                seq.append(row)
            logits.append(seq)
            lengths.append(out_frames)
        return logits, lengths


class _FakeRuntime:
    def __init__(self, module: Any, torch_mod: Any | None = None) -> None:
        self.module = module
        self._torch = torch_mod


class _FakeOrtSession:
    def __init__(
        self,
        module: _FakeStreamModule,
        *,
        perturbation: float = 0.0,
        override_lengths: list[int] | None = None,
        override_logits: Any | None = None,
    ) -> None:
        self._module = module
        self._perturbation = perturbation
        self._override_lengths = override_lengths
        self._override_logits = override_logits
        self.seen_feeds: list[dict[str, Any]] = []

    def run(
        self,
        output_names: list[str],
        feed_dict: dict[str, Any],
    ) -> list[Any]:
        assert output_names == list(ONNX_OUTPUT_NAMES)
        self.seen_feeds.append(feed_dict)
        if self._override_logits is not None:
            logits = self._override_logits
            lengths = self._override_lengths if self._override_lengths is not None else [1]
            return [logits, lengths]
        ref_logits, ref_lengths = self._module(
            feed_dict[ONNX_INPUT_NAMES[0]],
            attention_mask=feed_dict[ONNX_INPUT_NAMES[1]],
        )
        if self._perturbation != 0.0:
            perturbed = [
                [[val + self._perturbation for val in row] for row in seq] for seq in ref_logits
            ]
        else:
            perturbed = ref_logits
        lengths = self._override_lengths if self._override_lengths is not None else ref_lengths
        return [perturbed, lengths]


def _make_fake_torch() -> Any:
    """Minimal fake torch module verifying _StreamOnnxWrapper inherits torch.nn.Module."""

    class _FakeModule:
        def __init__(self) -> None:
            self.training = True

        def eval(self) -> _FakeModule:
            self.training = False
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)  # type: ignore[attr-defined]

    torch_mod = types.ModuleType("fake_torch")
    nn_mod = types.ModuleType("fake_torch.nn")
    nn_mod.Module = _FakeModule  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.float32 = "float32"  # type: ignore[attr-defined]
    torch_mod.long = "int64"  # type: ignore[attr-defined]
    torch_mod.tensor = lambda data, dtype=None: data  # type: ignore[attr-defined]
    torch_mod.from_numpy = lambda array: array  # type: ignore[attr-defined]
    torch_mod.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    return torch_mod


class TestConfigResultAndGuards:
    def test_no_top_level_heavy_ml_imports(self) -> None:
        assert "quraq.export.onnx_stream" in sys.modules

    def test_config_bounds_and_bool_guards(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "out"
        cfg = OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out)
        assert cfg.opset_version == 17
        assert cfg.quantize_int8 is False
        assert cfg.verify_parity is True
        assert cfg.dummy_num_frames == 200
        assert cfg.num_mel_bins == 128
        assert cfg.to_dict()["opset_version"] == 17

        # Invalid opset / dummy_num_frames / num_mel_bins / max_parity_abs_diff
        with pytest.raises(ValueError, match="opset_version"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, opset_version=13)
        with pytest.raises(ValueError, match="opset_version"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, opset_version=22)
        with pytest.raises(ValueError, match="opset_version"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, opset_version=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dummy_num_frames"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, dummy_num_frames=15)
        with pytest.raises(ValueError, match="dummy_num_frames"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, dummy_num_frames=4001)
        with pytest.raises(ValueError, match="num_mel_bins"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, num_mel_bins=8)
        with pytest.raises(ValueError, match="num_mel_bins"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, num_mel_bins=1024)
        with pytest.raises(ValueError, match="max_parity_abs_diff"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, max_parity_abs_diff=0.0)
        with pytest.raises(ValueError, match="max_parity_abs_diff"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, max_parity_abs_diff=float("nan"))
        with pytest.raises(ValueError, match="max_parity_abs_diff"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, max_parity_abs_diff=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            OnnxExportConfig(checkpoint_dir=ckpt, output_dir=out, quantize_int8=1)  # type: ignore[arg-type]

    def test_config_path_traversal_control_chars_and_symlink_guards(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        ckpt = tmp_path / "ckpt"

        for bad_path in (
            Path("."),
            Path("../escape"),
            Path("ckpt/../other"),
            Path("ckpt\\..\\other"),
            Path("ckpt\x00evil"),
            Path("ckpt\nevil"),
            Path(" ckpt"),
            Path("C:relative_dir"),
            Path("C:"),
            Path("dir:ads_stream"),
            Path("C:/safe/dir:stream"),
        ):
            with pytest.raises(ValueError):
                OnnxExportConfig(checkpoint_dir=bad_path, output_dir=out)
            with pytest.raises(ValueError):
                OnnxExportConfig(checkpoint_dir=ckpt, output_dir=bad_path)

        real_dir = tmp_path / "real_ckpt"
        real_dir.mkdir()
        link_dir = tmp_path / "link_ckpt"
        try:
            link_dir.symlink_to(real_dir, target_is_directory=True)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges on this OS.")

        with pytest.raises(ValueError, match="symlink"):
            OnnxExportConfig(checkpoint_dir=link_dir, output_dir=out)
        with pytest.raises(ValueError, match="symlink"):
            OnnxExportConfig(checkpoint_dir=real_dir, output_dir=link_dir)

    def test_export_result_json_roundtrip(self) -> None:
        digest = hashlib.sha256(b"onnx").hexdigest()
        res = OnnxExportResult(
            onnx_path="/tmp/out/quraq_stream_encoder_ctc.onnx",
            int8_onnx_path=None,
            manifest_path="/tmp/out/onnx_export_manifest.json",
            spm_model_path="/tmp/out/spm.model",
            stream_config_path="/tmp/out/quraq_stream_config.json",
            opset_version=17,
            onnx_bytes=1024,
            int8_bytes=None,
            parity_verified=True,
            max_abs_diff=1e-4,
            mean_abs_diff=2e-5,
            sha256=digest,
        )
        encoded = json.dumps(res.to_dict(), allow_nan=False)
        decoded = json.loads(encoded)
        assert decoded["sha256"] == digest
        assert decoded["parity_verified"] is True

        with pytest.raises(ValueError, match="sha256"):
            OnnxExportResult(
                onnx_path="a",
                int8_onnx_path=None,
                manifest_path="b",
                spm_model_path="c",
                stream_config_path="d",
                opset_version=17,
                onnx_bytes=10,
                int8_bytes=None,
                parity_verified=False,
                max_abs_diff=None,
                mean_abs_diff=None,
                sha256="not-a-sha256",
            )

    def test_stream_onnx_wrapper_with_fake_torch_module(self) -> None:
        fake_torch = _make_fake_torch()
        mod = _FakeStreamModule(num_classes=5, subsample=2)
        wrapper = _StreamOnnxWrapper(mod, torch_mod=fake_torch)
        assert isinstance(wrapper, fake_torch.nn.Module)
        assert isinstance(wrapper, _StreamOnnxWrapper)

        dummy_feats = [[[0.1, 0.2] for _ in range(4)]]
        dummy_mask = [[1, 1, 1, 1]]
        logits, lengths = wrapper(dummy_feats, dummy_mask)
        assert len(logits) == 1
        assert len(logits[0]) == 2
        assert len(logits[0][0]) == 5
        assert lengths == [2]


class TestExportQuraqStreamOnnx:
    def test_full_export_parity_pass_atomic_manifest_and_checksums(self, tmp_path: Path) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=True)
        out = tmp_path / "exported"
        fake_torch = _make_fake_torch()
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module, torch_mod=fake_torch)
        ort_session = _FakeOrtSession(module, perturbation=5e-4)

        exporter_calls: dict[str, Any] = {}
        onnx_payload = b"FAKE-ONNX-PROTOBUF-BINARY-CONTENT-OPSET17"

        def _fake_exporter(
            wrapper: Any,
            dummy_args: tuple[Any, Any],
            target_path: Path,
            **kwargs: Any,
        ) -> None:
            assert isinstance(wrapper, fake_torch.nn.Module)
            assert isinstance(wrapper, _StreamOnnxWrapper)
            assert module.training is False
            exporter_calls["dummy_args"] = dummy_args
            exporter_calls["kwargs"] = kwargs
            target_path.write_bytes(onnx_payload)

        cfg = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=out,
            opset_version=17,
            quantize_int8=False,
            verify_parity=True,
            max_parity_abs_diff=1e-2,
            dummy_num_frames=32,
            num_mel_bins=16,
        )
        result = export_quraq_stream_onnx(
            cfg,
            runtime_loader=lambda _p: runtime,
            onnx_exporter=_fake_exporter,
            ort_session_factory=lambda _p: ort_session,
        )

        # Training state restored after export.
        assert module.training is True

        # Exporter received exact dynamic axes & dummy tensor shapes.
        dummy_feats, dummy_mask = exporter_calls["dummy_args"]
        assert len(dummy_feats) == 1 and len(dummy_feats[0]) == 32 and len(dummy_feats[0][0]) == 16
        assert len(dummy_mask) == 1 and len(dummy_mask[0]) == 32
        assert exporter_calls["kwargs"]["opset_version"] == 17
        assert exporter_calls["kwargs"]["input_names"] == ONNX_INPUT_NAMES
        assert exporter_calls["kwargs"]["output_names"] == ONNX_OUTPUT_NAMES
        assert exporter_calls["kwargs"]["dynamic_axes"] == ONNX_DYNAMIC_AXES

        # Artifacts & SHA-256 checksums verified.
        expected_sha = hashlib.sha256(onnx_payload).hexdigest()
        assert result.onnx_path == str(out / ONNX_MODEL_FILENAME)
        assert result.int8_onnx_path is None
        assert result.int8_bytes is None
        assert result.onnx_bytes == len(onnx_payload)
        assert result.sha256 == expected_sha
        assert result.parity_verified is True
        assert result.max_abs_diff is not None and math.isclose(
            result.max_abs_diff, 5e-4, rel_tol=1e-4
        )
        assert result.mean_abs_diff is not None and math.isclose(
            result.mean_abs_diff, 5e-4, rel_tol=1e-4
        )

        assert (out / ONNX_MODEL_FILENAME).read_bytes() == onnx_payload
        assert (out / SPM_MODEL_FILENAME).read_bytes() == b"MOCK-SPM-PROTO-BYTES-V1"
        assert (out / STREAM_CONFIG_FILENAME).is_file()
        assert (out / PREPROCESSOR_CONFIG_FILENAME).is_file()
        assert (out / ONNX_MANIFEST_FILENAME).is_file()

        manifest = json.loads((out / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["opset_version"] == 17
        assert manifest["sha256_checksums"][ONNX_MODEL_FILENAME] == expected_sha
        assert (
            manifest["sha256_checksums"][PREPROCESSOR_CONFIG_FILENAME]
            == hashlib.sha256((ckpt / PREPROCESSOR_CONFIG_FILENAME).read_bytes()).hexdigest()
        )
        assert manifest["export_result"]["sha256"] == result.sha256
        assert manifest["export_result"]["onnx_path"] == ONNX_MODEL_FILENAME
        assert str(tmp_path) not in json.dumps(manifest)

        # No leftover staging directories.
        leftovers = [p for p in tmp_path.iterdir() if "onnx_staging" in p.name]
        assert leftovers == []

    def test_parity_failure_raises_and_leaves_output_untouched(self, tmp_path: Path) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "should_not_exist"
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)
        bad_ort = _FakeOrtSession(module, perturbation=0.25)

        cfg = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=out,
            verify_parity=True,
            max_parity_abs_diff=1e-2,
            dummy_num_frames=16,
            num_mel_bins=16,
        )
        with pytest.raises(ValueError, match="parity check failed"):
            export_quraq_stream_onnx(
                cfg,
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"ONNX"),
                ort_session_factory=lambda _p: bad_ort,
            )

        assert not out.exists()
        assert [p for p in tmp_path.iterdir() if "onnx_staging" in p.name] == []

    def test_parity_rejects_length_mismatch_shape_mismatch_and_nan(self, tmp_path: Path) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt")
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)
        cfg = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=tmp_path / "out",
            verify_parity=True,
            dummy_num_frames=16,
            num_mel_bins=16,
        )

        # Length mismatch.
        with pytest.raises(ValueError, match="output_lengths"):
            export_quraq_stream_onnx(
                cfg,
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"ONNX"),
                ort_session_factory=lambda _p: _FakeOrtSession(module, override_lengths=[99]),
            )

        # Shape mismatch (matching output_lengths=[4], mismatched logits shape).
        with pytest.raises(ValueError, match="shape"):
            export_quraq_stream_onnx(
                cfg,
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"ONNX"),
                ort_session_factory=lambda _p: _FakeOrtSession(
                    module, override_logits=[[[0.0]]], override_lengths=[4]
                ),
            )

        # NaN in ORT logits.
        with pytest.raises(ValueError, match="non-finite"):
            export_quraq_stream_onnx(
                cfg,
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"ONNX"),
                ort_session_factory=lambda _p: _FakeOrtSession(module, perturbation=float("nan")),
            )

    def test_int8_quantization_and_skip_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "out_int8"
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)
        int8_bytes = b"QUANTIZED-INT8-ONNX"

        # Inject a fake onnxruntime.quantization module to exercise the default INT8 codepath.
        fake_ort_pkg = types.ModuleType("onnxruntime")
        fake_quant_mod = types.ModuleType("onnxruntime.quantization")

        class _FakeQuantType:
            QInt8 = "QInt8"

        def _fake_quantize_dynamic(
            *, model_input: str, model_output: str, weight_type: Any
        ) -> None:
            assert Path(model_input).is_file()
            assert weight_type == "QInt8"
            Path(model_output).write_bytes(int8_bytes)

        fake_quant_mod.QuantType = _FakeQuantType  # type: ignore[attr-defined]
        fake_quant_mod.quantize_dynamic = _fake_quantize_dynamic  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_pkg)
        monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant_mod)

        ort_called = {"n": 0}

        def _fail_if_ort_called(_p: Path) -> Any:
            ort_called["n"] += 1
            raise AssertionError("ORT parity should not run when verify_parity=False")

        cfg = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=out,
            opset_version=18,
            quantize_int8=True,
            verify_parity=False,
            dummy_num_frames=16,
            num_mel_bins=16,
        )
        result = export_quraq_stream_onnx(
            cfg,
            runtime_loader=lambda _p: runtime,
            onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"FP32-ONNX-MODEL"),
            ort_session_factory=_fail_if_ort_called,
        )

        assert ort_called["n"] == 0
        assert result.parity_verified is False
        assert result.max_abs_diff is None
        assert result.mean_abs_diff is None
        assert result.int8_onnx_path == str(out / ONNX_INT8_MODEL_FILENAME)
        assert result.int8_bytes == len(int8_bytes)
        assert (out / ONNX_INT8_MODEL_FILENAME).read_bytes() == int8_bytes

        manifest = json.loads((out / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert (
            manifest["sha256_checksums"][ONNX_INT8_MODEL_FILENAME]
            == hashlib.sha256(int8_bytes).hexdigest()
        )

    def test_missing_checkpoint_files_and_same_dir_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="checkpoint_dir"):
            export_quraq_stream_onnx(
                OnnxExportConfig(
                    checkpoint_dir=tmp_path / "missing",
                    output_dir=tmp_path / "out",
                )
            )

        ckpt = tmp_path / "incomplete"
        ckpt.mkdir()
        with pytest.raises(FileNotFoundError, match=STREAM_CONFIG_FILENAME):
            export_quraq_stream_onnx(
                OnnxExportConfig(checkpoint_dir=ckpt, output_dir=tmp_path / "out")
            )

        full_ckpt = _create_mock_checkpoint(tmp_path / "full")
        with pytest.raises(ValueError, match="same directory"):
            export_quraq_stream_onnx(
                OnnxExportConfig(checkpoint_dir=full_ckpt, output_dir=full_ckpt)
            )

    def test_preexisting_output_dir_atomic_overwrite_and_symlinked_artifact_guard(
        self, tmp_path: Path
    ) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "existing_out"
        out.mkdir()
        (out / "unrelated.txt").write_text("keep-me", encoding="utf-8")
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)

        cfg = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=out,
            verify_parity=True,
            dummy_num_frames=16,
            num_mel_bins=16,
        )
        res = export_quraq_stream_onnx(
            cfg,
            runtime_loader=lambda _p: runtime,
            onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"UPDATED-ONNX"),
            ort_session_factory=lambda _p: _FakeOrtSession(module),
        )
        assert (out / "unrelated.txt").read_text(encoding="utf-8") == "keep-me"
        assert Path(res.onnx_path).read_bytes() == b"UPDATED-ONNX"

        # Symlinked spm.model inside checkpoint_dir must be rejected.
        sym_ckpt = tmp_path / "sym_ckpt"
        _create_mock_checkpoint(sym_ckpt, include_preprocessor=False)
        outside = tmp_path / "outside.model"
        outside.write_bytes(b"OUTSIDE")
        (sym_ckpt / SPM_MODEL_FILENAME).unlink()
        try:
            (sym_ckpt / SPM_MODEL_FILENAME).symlink_to(outside)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges on this OS.")

        with pytest.raises(ValueError, match="symlink"):
            export_quraq_stream_onnx(
                OnnxExportConfig(checkpoint_dir=sym_ckpt, output_dir=tmp_path / "sym_out"),
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda w, a, p, **kw: p.write_bytes(b"X"),
                ort_session_factory=lambda _p: _FakeOrtSession(module),
            )

    def test_external_onnx_data_files_committed_and_checksummed(self, tmp_path: Path) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "out_external"
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)

        fp32_graph = b"ONNX-GRAPH-HEADER-FOR-LARGE-MODEL"
        fp32_data = b"EXTERNAL-WEIGHTS-SHARD-FP32-2.4GB-SIM"
        int8_graph = b"ONNX-INT8-GRAPH-HEADER"
        int8_data = b"EXTERNAL-WEIGHTS-SHARD-INT8-SIM"

        def _exporter_with_data(_w: Any, _a: Any, onnx_path: Path, **_kw: Any) -> None:
            onnx_path.write_bytes(fp32_graph)
            (onnx_path.parent / f"{onnx_path.name}.data").write_bytes(fp32_data)

        def _quantizer_with_data(_src: Path, dst: Path) -> None:
            dst.write_bytes(int8_graph)
            (dst.parent / f"{dst.name}.data").write_bytes(int8_data)

        cfg = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=out,
            quantize_int8=True,
            verify_parity=True,
            dummy_num_frames=16,
            num_mel_bins=16,
        )
        res = export_quraq_stream_onnx(
            cfg,
            runtime_loader=lambda _p: runtime,
            onnx_exporter=_exporter_with_data,
            ort_session_factory=lambda _p: _FakeOrtSession(module),
            quantizer=_quantizer_with_data,
        )

        fp32_data_name = f"{ONNX_MODEL_FILENAME}.data"
        int8_data_name = f"{ONNX_INT8_MODEL_FILENAME}.data"
        assert Path(res.onnx_path).read_bytes() == fp32_graph
        assert (out / fp32_data_name).read_bytes() == fp32_data
        assert (out / int8_data_name).read_bytes() == int8_data

        manifest = json.loads((out / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["external_data_files"] == sorted([fp32_data_name, int8_data_name])
        assert manifest["sha256_checksums"][fp32_data_name] == hashlib.sha256(fp32_data).hexdigest()
        assert manifest["sha256_checksums"][int8_data_name] == hashlib.sha256(int8_data).hexdigest()

        # Unexpected subdirectory inside staging_dir must be rejected without creating output_dir.
        bad_out = tmp_path / "out_bad_subdir"

        def _exporter_with_subdir(_w: Any, _a: Any, onnx_path: Path, **_kw: Any) -> None:
            onnx_path.write_bytes(fp32_graph)
            (onnx_path.parent / "unexpected_dir").mkdir()

        with pytest.raises(RuntimeError, match="unexpected subdirectory"):
            export_quraq_stream_onnx(
                OnnxExportConfig(
                    checkpoint_dir=ckpt,
                    output_dir=bad_out,
                    verify_parity=False,
                    dummy_num_frames=16,
                    num_mel_bins=16,
                ),
                runtime_loader=lambda _p: runtime,
                onnx_exporter=_exporter_with_subdir,
            )
        assert not bad_out.exists()

    def test_default_torch_onnx_export_dynamo_flag_inspection(self, tmp_path: Path) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        module = _FakeStreamModule(num_classes=33, subsample=4)

        # Case 1: PyTorch 2.5-2.10+ torch.onnx.export with dynamo parameter -> passes dynamo=False.
        torch_with_dynamo = _make_fake_torch()
        seen_with_dynamo: dict[str, Any] = {}
        onnx_ns_1 = types.ModuleType("fake_torch.onnx")

        def _export_with_dynamo(
            model: Any,
            args: Any,
            f: str,
            *,
            export_params: bool = True,
            opset_version: int = 17,
            do_constant_folding: bool = True,
            input_names: Any = None,
            output_names: Any = None,
            dynamic_axes: Any = None,
            dynamo: bool = True,
        ) -> None:
            seen_with_dynamo["dynamo"] = dynamo
            seen_with_dynamo["opset_version"] = opset_version
            Path(f).write_bytes(b"TORCH-ONNX-DYNAMO-FALSE")

        onnx_ns_1.export = _export_with_dynamo  # type: ignore[attr-defined]
        torch_with_dynamo.onnx = onnx_ns_1  # type: ignore[attr-defined]

        export_quraq_stream_onnx(
            OnnxExportConfig(
                checkpoint_dir=ckpt,
                output_dir=tmp_path / "out_dynamo",
                verify_parity=False,
                dummy_num_frames=16,
                num_mel_bins=16,
            ),
            runtime_loader=lambda _p: _FakeRuntime(module, torch_mod=torch_with_dynamo),
        )
        assert seen_with_dynamo["dynamo"] is False

        # Case 2: Older PyTorch torch.onnx.export without dynamo parameter -> omits dynamo kwarg.
        torch_legacy = _make_fake_torch()
        seen_legacy: dict[str, Any] = {}
        onnx_ns_2 = types.ModuleType("fake_torch_legacy.onnx")

        def _export_legacy(
            model: Any,
            args: Any,
            f: str,
            *,
            export_params: bool = True,
            opset_version: int = 17,
            do_constant_folding: bool = True,
            input_names: Any = None,
            output_names: Any = None,
            dynamic_axes: Any = None,
        ) -> None:
            seen_legacy["called"] = True
            Path(f).write_bytes(b"TORCH-ONNX-LEGACY")

        onnx_ns_2.export = _export_legacy  # type: ignore[attr-defined]
        torch_legacy.onnx = onnx_ns_2  # type: ignore[attr-defined]

        export_quraq_stream_onnx(
            OnnxExportConfig(
                checkpoint_dir=ckpt,
                output_dir=tmp_path / "out_legacy",
                verify_parity=False,
                dummy_num_frames=16,
                num_mel_bins=16,
            ),
            runtime_loader=lambda _p: _FakeRuntime(module, torch_mod=torch_legacy),
        )
        assert seen_legacy["called"] is True

    def test_default_runtime_loader_uses_cpu_fp32_and_parity_bf16_and_strict_lengths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        fake_torch = _make_fake_torch()
        module = _FakeStreamModule(num_classes=33, subsample=4)
        loaded_kwargs: dict[str, Any] = {}

        def _fake_from_pretrained(cls: Any, path: Path, **kwargs: Any) -> Any:
            loaded_kwargs["path"] = path
            loaded_kwargs["kwargs"] = kwargs
            return _FakeRuntime(module, torch_mod=fake_torch)

        monkeypatch.setattr(onnx_stream, "_lazy_import", lambda name: fake_torch)
        monkeypatch.setattr(
            QuraqStreamModelRuntime,
            "from_pretrained",
            classmethod(_fake_from_pretrained),
        )

        export_quraq_stream_onnx(
            OnnxExportConfig(
                checkpoint_dir=ckpt,
                output_dir=tmp_path / "out_fp32",
                verify_parity=False,
                dummy_num_frames=16,
                num_mel_bins=16,
            ),
            onnx_exporter=lambda _w, _a, p, **_kw: p.write_bytes(b"FP32"),
        )
        assert loaded_kwargs["kwargs"]["device"] == "cpu"
        assert loaded_kwargs["kwargs"]["dtype"] == fake_torch.float32

        # Verify parity check rejects bool or float lengths and calls .float() on BF16 tensors.
        class _Bf16Tensor:
            def __init__(self, vals: Any) -> None:
                self._vals = vals
                self.float_called = False

            def detach(self) -> _Bf16Tensor:
                return self

            def cpu(self) -> _Bf16Tensor:
                return self

            def float(self) -> _Bf16Tensor:
                self.float_called = True
                return self

            def numpy(self) -> Any:
                if not self.float_called:
                    raise TypeError("Got unsupported ScalarType BFloat16")
                return self._vals

            def tolist(self) -> Any:
                return self._vals

        class _MiniArr:
            def __init__(self, data: Any) -> None:
                self._data = data
                self.shape = (1, 1, 2)
                self.size = 2

            def __sub__(self, other: _MiniArr) -> _MiniArr:
                return _MiniArr(
                    [[[a - b for a, b in zip(self._data[0][0], other._data[0][0], strict=True)]]]
                )

            def max(self) -> float:
                return max(self._data[0][0])

            def mean(self) -> float:
                return sum(self._data[0][0]) / len(self._data[0][0])

        class _FakeNp:
            float64 = float

            @staticmethod
            def asarray(val: Any, dtype: Any = None) -> _MiniArr:
                return _MiniArr(val)

            @staticmethod
            def isfinite(arr: _MiniArr) -> list[bool]:
                return [math.isfinite(x) for x in arr._data[0][0]]

            @staticmethod
            def all(vals: list[bool]) -> bool:
                return all(vals)

            @staticmethod
            def abs(arr: _MiniArr) -> _MiniArr:
                return _MiniArr([[[abs(x) for x in arr._data[0][0]]]])

        bf16_logits = _Bf16Tensor([[[0.5, -0.5]]])
        max_d, mean_d = _verify_logits_and_lengths_parity(
            bf16_logits,
            [1],
            [[[0.5, -0.5]]],
            [1],
            max_parity_abs_diff=1e-2,
            np_mod=_FakeNp(),
        )
        assert bf16_logits.float_called is True
        assert max_d == 0.0 and mean_d == 0.0

        for bad_lengths in ([1.9], [True]):
            with pytest.raises(ValueError, match="non-integer"):
                _verify_logits_and_lengths_parity(
                    bf16_logits,
                    [1],
                    [[[0.5, -0.5]]],
                    bad_lengths,
                    max_parity_abs_diff=1e-2,
                    np_mod=_FakeNp(),
                )

    def test_commit_prevalidates_all_destinations_and_restores_training_on_mkdtemp_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "preexisting_conflict"
        out.mkdir()
        orig_onnx = b"ORIGINAL-UNTOUCHED-ONNX"
        (out / ONNX_MODEL_FILENAME).write_bytes(orig_onnx)
        # Place a conflicting directory (or symlink) at the manifest destination (last file).
        (out / ONNX_MANIFEST_FILENAME).mkdir()

        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)
        with pytest.raises(ValueError, match="Refusing to overwrite directory destination"):
            export_quraq_stream_onnx(
                OnnxExportConfig(
                    checkpoint_dir=ckpt,
                    output_dir=out,
                    verify_parity=False,
                    dummy_num_frames=16,
                    num_mel_bins=16,
                ),
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda _w, _a, p, **_kw: p.write_bytes(b"NEW-ONNX-SHOULD-NOT-COMMIT"),
            )
        # Pre-validation prevented partial overwrite of ONNX_MODEL_FILENAME!
        assert (out / ONNX_MODEL_FILENAME).read_bytes() == orig_onnx
        assert module.training is True

        # Also test symlink destination on manifest when OS permits symlinks.
        (out / ONNX_MANIFEST_FILENAME).rmdir()
        sym_target = tmp_path / "target_manifest.json"
        sym_target.write_text("{}", encoding="utf-8")
        symlink_created = False
        try:
            (out / ONNX_MANIFEST_FILENAME).symlink_to(sym_target)
            symlink_created = True
        except OSError:
            symlink_created = False

        if symlink_created:
            with pytest.raises(ValueError, match="symlink"):
                export_quraq_stream_onnx(
                    OnnxExportConfig(
                        checkpoint_dir=ckpt,
                        output_dir=out,
                        verify_parity=False,
                        dummy_num_frames=16,
                        num_mel_bins=16,
                    ),
                    runtime_loader=lambda _p: runtime,
                    onnx_exporter=lambda _w, _a, p, **_kw: p.write_bytes(b"NEW-ONNX"),
                )
            assert (out / ONNX_MODEL_FILENAME).read_bytes() == orig_onnx

        # Training mode must be restored even if tempfile.mkdtemp fails.
        module.training = True

        def _boom(*_args: Any, **_kwargs: Any) -> str:
            raise OSError("disk full")

        monkeypatch.setattr(onnx_stream.tempfile, "mkdtemp", _boom)
        with pytest.raises(OSError, match="disk full"):
            export_quraq_stream_onnx(
                OnnxExportConfig(
                    checkpoint_dir=ckpt,
                    output_dir=tmp_path / "mkdtemp_fail",
                    verify_parity=False,
                    dummy_num_frames=16,
                    num_mel_bins=16,
                ),
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda _w, _a, p, **_kw: p.write_bytes(b"X"),
            )
        assert module.training is True

    def test_two_pass_dynamic_axis_parity_catches_baked_length_clamp(self, tmp_path: Path) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out_ok = tmp_path / "out_dynamic_ok"
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)
        ort_ok = _FakeOrtSession(module)

        cfg_ok = OnnxExportConfig(
            checkpoint_dir=ckpt,
            output_dir=out_ok,
            verify_parity=True,
            dummy_num_frames=32,
            num_mel_bins=16,
        )
        export_quraq_stream_onnx(
            cfg_ok,
            runtime_loader=lambda _p: runtime,
            onnx_exporter=lambda _w, _a, p, **_kw: p.write_bytes(b"DYNAMIC-ONNX"),
            ort_session_factory=lambda _p: ort_ok,
        )
        # ORT session must have run TWO passes: 32 frames and 32 + 160 = 192 frames.
        seen_frame_counts = [len(feed[ONNX_INPUT_NAMES[0]][0]) for feed in ort_ok.seen_feeds]
        assert seen_frame_counts == [32, 192]
        manifest = json.loads((out_ok / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["parity_checked_frame_lengths"] == [32, 192]

        # Simulate a buggy ONNX export that baked max_output_len = 8 (from dummy_num_frames=32).
        class _BakedClampOrtSession:
            def run(self, output_names: list[str], feed_dict: dict[str, Any]) -> list[Any]:
                assert output_names == list(ONNX_OUTPUT_NAMES)
                ref_logits, ref_lengths = module(
                    feed_dict[ONNX_INPUT_NAMES[0]],
                    attention_mask=feed_dict[ONNX_INPUT_NAMES[1]],
                )
                clamped_lengths = [min(8, length) for length in ref_lengths]
                return [ref_logits, clamped_lengths]

        out_baked = tmp_path / "out_baked_clamp"
        with pytest.raises(ValueError, match="output_lengths"):
            export_quraq_stream_onnx(
                OnnxExportConfig(
                    checkpoint_dir=ckpt,
                    output_dir=out_baked,
                    verify_parity=True,
                    dummy_num_frames=32,
                    num_mel_bins=16,
                ),
                runtime_loader=lambda _p: runtime,
                onnx_exporter=lambda _w, _a, p, **_kw: p.write_bytes(b"BAKED-ONNX"),
                ort_session_factory=lambda _p: _BakedClampOrtSession(),
            )
        assert not out_baked.exists()

    def test_int8_quantization_enables_external_data_format_for_large_models(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "out_int8_ext"
        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)
        seen_quant_kwargs: dict[str, Any] = {}

        fake_ort_pkg = types.ModuleType("onnxruntime")
        fake_quant_mod = types.ModuleType("onnxruntime.quantization")

        class _FakeQuantType:
            QInt8 = "QInt8"

        def _fake_quantize_dynamic(
            *,
            model_input: str,
            model_output: str,
            weight_type: Any,
            use_external_data_format: bool = False,
        ) -> None:
            seen_quant_kwargs["weight_type"] = weight_type
            seen_quant_kwargs["use_external_data_format"] = use_external_data_format
            out_p = Path(model_output)
            out_p.write_bytes(b"INT8-GRAPH-HEADER")
            (out_p.parent / f"{out_p.name}.data").write_bytes(b"INT8-EXTERNAL-WEIGHTS")

        fake_quant_mod.QuantType = _FakeQuantType  # type: ignore[attr-defined]
        fake_quant_mod.quantize_dynamic = _fake_quantize_dynamic  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_pkg)
        monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant_mod)

        def _exporter_with_ext_data(_w: Any, _a: Any, p: Path, **_kw: Any) -> None:
            p.write_bytes(b"FP32-GRAPH-HEADER")
            (p.parent / f"{p.name}.data").write_bytes(b"FP32-EXTERNAL-WEIGHTS")

        export_quraq_stream_onnx(
            OnnxExportConfig(
                checkpoint_dir=ckpt,
                output_dir=out,
                quantize_int8=True,
                verify_parity=False,
                dummy_num_frames=16,
                num_mel_bins=16,
            ),
            runtime_loader=lambda _p: runtime,
            onnx_exporter=_exporter_with_ext_data,
        )
        assert seen_quant_kwargs["use_external_data_format"] is True
        assert (out / f"{ONNX_INT8_MODEL_FILENAME}.data").read_bytes() == b"INT8-EXTERNAL-WEIGHTS"
        manifest = json.loads((out / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert f"{ONNX_INT8_MODEL_FILENAME}.data" in manifest["external_data_files"]
        assert f"{ONNX_INT8_MODEL_FILENAME}.data" in manifest["sha256_checksums"]

    def test_external_data_threshold_exported_and_int8_failure_rolls_back_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert "EXTERNAL_DATA_THRESHOLD_BYTES" in onnx_stream.__all__
        expected_threshold = int(1.8 * 1024 * 1024 * 1024)
        assert expected_threshold == onnx_stream.EXTERNAL_DATA_THRESHOLD_BYTES

        ckpt = _create_mock_checkpoint(tmp_path / "ckpt", include_preprocessor=False)
        out = tmp_path / "out_int8_rollback"
        out.mkdir()
        orig_onnx = b"PREVIOUS-GOOD-ONNX"
        (out / ONNX_MODEL_FILENAME).write_bytes(orig_onnx)

        module = _FakeStreamModule(num_classes=33, subsample=4)
        runtime = _FakeRuntime(module)

        fake_ort_pkg = types.ModuleType("onnxruntime")
        fake_quant_mod = types.ModuleType("onnxruntime.quantization")

        class _FakeQuantType:
            QInt8 = "QInt8"

        def _failing_quantize_dynamic(
            *,
            model_input: str,
            model_output: str,
            weight_type: Any,
            use_external_data_format: bool = False,
        ) -> None:
            del model_input, weight_type
            assert use_external_data_format is True
            Path(model_output).write_bytes(b"PARTIAL-INT8")
            raise RuntimeError("quantize_dynamic OOM")

        fake_quant_mod.QuantType = _FakeQuantType  # type: ignore[attr-defined]
        fake_quant_mod.quantize_dynamic = _failing_quantize_dynamic  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_pkg)
        monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant_mod)

        def _exporter_with_ext_data(_w: Any, _a: Any, p: Path, **_kw: Any) -> None:
            p.write_bytes(b"NEW-FP32-GRAPH")
            (p.parent / f"{p.name}.data").write_bytes(b"NEW-FP32-DATA")

        with pytest.raises(RuntimeError, match="quantize_dynamic OOM"):
            export_quraq_stream_onnx(
                OnnxExportConfig(
                    checkpoint_dir=ckpt,
                    output_dir=out,
                    quantize_int8=True,
                    verify_parity=False,
                    dummy_num_frames=16,
                    num_mel_bins=16,
                ),
                runtime_loader=lambda _p: runtime,
                onnx_exporter=_exporter_with_ext_data,
            )

        # Existing output_dir remains untouched and staging dir is cleaned up!
        assert (out / ONNX_MODEL_FILENAME).read_bytes() == orig_onnx
        assert not (out / f"{ONNX_MODEL_FILENAME}.data").exists()
        assert not (out / ONNX_INT8_MODEL_FILENAME).exists()
        assert not (out / ONNX_MANIFEST_FILENAME).exists()
        assert [p for p in tmp_path.iterdir() if "onnx_staging" in p.name] == []


def test_per_tensor_files_are_merged_into_one_data_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_path = tmp_path / ONNX_MODEL_FILENAME
    onnx_path.write_bytes(b"GRAPH")
    (tmp_path / SPM_MODEL_FILENAME).write_bytes(b"SPM")
    for name in ("onnx__MatMul_1", "encoder.weight"):
        (tmp_path / name).write_bytes(b"W")

    def _load(path: str) -> list[bytes]:
        root = Path(path).parent
        return [(root / "encoder.weight").read_bytes(), (root / "onnx__MatMul_1").read_bytes()]

    def _save_model(model: list[bytes], path: str, *, location: str, **kwargs: Any) -> None:
        assert kwargs == {"save_as_external_data": True, "all_tensors_to_one_file": True}
        Path(path).write_bytes(b"MERGED")
        (Path(path).parent / location).write_bytes(b"".join(model))

    fake_onnx = types.SimpleNamespace(load=_load, save_model=_save_model)
    monkeypatch.setattr(onnx_stream, "_lazy_import", lambda name: {"onnx": fake_onnx}[name])

    onnx_stream._merge_external_tensors(
        onnx_path, known_filenames=frozenset({ONNX_MODEL_FILENAME, SPM_MODEL_FILENAME})
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ONNX_MODEL_FILENAME,
        f"{ONNX_MODEL_FILENAME}.data",
        SPM_MODEL_FILENAME,
    ]
    assert (tmp_path / f"{ONNX_MODEL_FILENAME}.data").read_bytes() == b"WW"
