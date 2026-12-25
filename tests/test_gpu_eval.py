"""Pure-Python unit tests for multi-GPU ASR evaluation (``quraq.eval.gpu_eval``)."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import queue
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quraq.data.manifest import (
    AudioManifestEntry,
    ManifestValidationError,
    WordSpan,
    write_manifest_jsonl,
)
from quraq.eval import gpu_eval
from quraq.eval.gpu_eval import (
    ASRBackend,
    AudioSegmentSpec,
    BenchmarkSummary,
    Qwen3ASRBackend,
    WhisperBackend,
    _atomic_write_text,
    _fmt_metric,
    _fmt_pct,
    _format_benchmark_markdown,
    _run_multi_gpu_spawn,
    evaluate_manifest_multi_gpu,
    format_benchmark_leaderboard,
    load_audio_segment,
    manifest_entries_to_eval_segments,
    shard_segments_balanced,
)
from quraq.eval.metrics import EvalSample, EvalWord, evaluate_samples
from quraq.eval.runner import load_eval_jsonl

_HEAVY_PACKAGES: frozenset[str] = frozenset(
    {"torch", "transformers", "qwen_asr", "numpy", "soundfile", "scipy", "librosa"}
)


def _make_segment(
    sample_id: str,
    duration_s: float,
    *,
    ref_text: str = "Сәлем әлем",
    speaker_id: str | None = None,
) -> AudioSegmentSpec:
    return AudioSegmentSpec(
        sample_id=sample_id,
        audio_path=Path(f"{sample_id}.wav"),
        offset_s=0.0,
        duration_s=duration_s,
        sample_rate_hz=16_000,
        ref_text=ref_text,
        speaker_id=speaker_id,
        dataset="unit_test",
        words=(),
    )


class _MockASRBackend:
    """Deterministic mock backend for pure-Python multi-device eval testing."""

    def __init__(
        self,
        *,
        device: str,
        predictions: dict[str, tuple[str, str]],
        recorded_batches: list[tuple[str, list[str]]],
        sleep_s: float = 0.0,
        drop_last_prediction: bool = False,
    ) -> None:
        self._device = device
        self._predictions = predictions
        self._recorded_batches = recorded_batches
        self._sleep_s = sleep_s
        self._drop_last_prediction = drop_last_prediction

    @property
    def model_id(self) -> str:
        return "mock/model-v1"

    @property
    def backend_name(self) -> str:
        return "qwen3_asr"

    def transcribe_batch(
        self,
        segments: Sequence[AudioSegmentSpec],
    ) -> list[tuple[str, str]]:
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        self._recorded_batches.append((self._device, [seg.sample_id for seg in segments]))
        out = [self._predictions[seg.sample_id] for seg in segments]
        if self._drop_last_prediction and out:
            return out[:-1]
        return out


# ---------------------------------------------------------------------------
# Minimal pure-Python fake numpy / torch helpers (zero ML deps required)
# ---------------------------------------------------------------------------


class _FakeArray:
    """Tiny 1-D / 2-D numeric array stub supporting load_audio_segment operations."""

    def __init__(self, data: Any) -> None:
        if isinstance(data, _FakeArray):
            self.data = list(data.data)
        else:
            self.data = list(data)

    @property
    def ndim(self) -> int:
        if self.data and isinstance(self.data[0], (list, tuple)):
            return 2
        return 1

    @property
    def size(self) -> int:
        if self.ndim == 2:
            return sum(len(row) for row in self.data)
        return len(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def mean(self, axis: int = -1, dtype: Any = None) -> _FakeArray:
        if self.ndim == 2 and axis in (-1, 1):
            return _FakeArray([sum(row) / len(row) for row in self.data])
        return _FakeArray(self.data)

    def __truediv__(self, scalar: float) -> _FakeArray:
        return _FakeArray([float(x) / scalar for x in self.data])


def _make_fake_numpy() -> SimpleNamespace:
    def asarray(val: Any, dtype: Any = None) -> _FakeArray:
        return _FakeArray(val)

    def ascontiguousarray(val: Any, dtype: Any = None) -> _FakeArray:
        return _FakeArray(val)

    def isfinite(arr: _FakeArray) -> list[bool]:
        return [math.isfinite(float(x)) for x in arr.data]

    def all_fn(vals: Sequence[bool]) -> bool:
        return all(vals)

    def nan_to_num(
        arr: _FakeArray,
        *,
        nan: float = 0.0,
        posinf: float = 0.0,
        neginf: float = 0.0,
    ) -> _FakeArray:
        out: list[float] = []
        for x in arr.data:
            fx = float(x)
            if math.isnan(fx):
                out.append(nan)
            elif math.isinf(fx):
                out.append(posinf if fx > 0 else neginf)
            else:
                out.append(fx)
        return _FakeArray(out)

    def abs_fn(arr: _FakeArray) -> list[float]:
        return [abs(float(x)) for x in arr.data]

    def max_fn(vals: Sequence[float]) -> float:
        return max(vals)

    return SimpleNamespace(
        float32="float32",
        asarray=asarray,
        ascontiguousarray=ascontiguousarray,
        isfinite=isfinite,
        all=all_fn,
        nan_to_num=nan_to_num,
        abs=abs_fn,
        max=max_fn,
    )


def _make_fake_torch(*, cuda_available: bool = True) -> tuple[SimpleNamespace, list[Any]]:
    set_device_calls: list[Any] = []

    @contextlib.contextmanager
    def inference_mode() -> Iterator[None]:
        yield

    torch_mod = SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        device=lambda d: f"device({d})",
        inference_mode=inference_mode,
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            device_count=lambda: 2 if cuda_available else 0,
            set_device=lambda dev: set_device_calls.append(dev),
        ),
    )
    return torch_mod, set_device_calls


# ---------------------------------------------------------------------------
# Import hygiene & Protocol checks
# ---------------------------------------------------------------------------


def test_zero_heavy_top_level_imports() -> None:
    """Verify gpu_eval.py has no top-level imports of heavy ML/audio libraries."""
    module_path = Path(__file__).resolve().parents[1] / "src" / "quraq" / "eval" / "gpu_eval.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))

    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])

    assert top_level_imports.isdisjoint(_HEAVY_PACKAGES)


def test_builtin_backends_conform_to_protocol_and_validate_args() -> None:
    qwen = Qwen3ASRBackend("Qwen/Qwen3-ASR-1.7B", device="cuda:0", batch_size=8, max_new_tokens=256)
    whisper = WhisperBackend(
        "openai/whisper-large-v3-turbo", device="cuda:1", batch_size=4, max_new_tokens=440
    )

    assert isinstance(qwen, ASRBackend)
    assert isinstance(whisper, ASRBackend)
    assert qwen.backend_name == "qwen3_asr"
    assert whisper.backend_name == "whisper"
    assert qwen.transcribe_batch([]) == []
    assert whisper.transcribe_batch([]) == []

    with pytest.raises(ValueError, match="model_id"):
        Qwen3ASRBackend("   ")
    with pytest.raises(ValueError, match="device"):
        Qwen3ASRBackend("m", device="")
    with pytest.raises(ValueError, match="batch_size"):
        Qwen3ASRBackend("m", batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        Qwen3ASRBackend("m", batch_size=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_new_tokens"):
        WhisperBackend("m", max_new_tokens=-1)


# ---------------------------------------------------------------------------
# Qwen3ASRBackend & WhisperBackend unit tests (mocked runtime)
# ---------------------------------------------------------------------------


def test_qwen3_asr_backend_load_dtype_first_set_device_and_transcribe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_mod, set_device_calls = _make_fake_torch(cuda_available=True)
    from_pretrained_calls: list[dict[str, Any]] = []
    transcribe_calls: list[dict[str, Any]] = []

    class _FakeQwenModel:
        def transcribe(self, **kwargs: Any) -> list[Any]:
            transcribe_calls.append(kwargs)
            return [
                SimpleNamespace(text="  Біз deploy жасадық. \n", language=" Kazakh "),
                SimpleNamespace(text="  Привет! ", language=" Russian "),
            ]

    class _FakeQwenCls:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeQwenModel:
            from_pretrained_calls.append({"model_id": model_id, **kwargs})
            return _FakeQwenModel()

    def fake_import(name: str) -> Any:
        if name == "torch":
            return torch_mod
        if name == "qwen_asr":
            return SimpleNamespace(Qwen3ASRModel=_FakeQwenCls)
        if name.startswith("qwen_asr."):
            raise ImportError(name)
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(gpu_eval.importlib, "import_module", fake_import)
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda path, **kw: (_FakeArray([0.1] * 160), 16_000),
    )

    backend = Qwen3ASRBackend(
        "Qwen/Qwen3-ASR-1.7B",
        device="cuda:2",
        batch_size=4,
        max_new_tokens=256,
        context="tech terms",
    )
    segs = [_make_segment("a", 1.0), _make_segment("b", 1.5)]
    out = backend.transcribe_batch(segs)

    assert set_device_calls == ["device(cuda:2)"]
    assert len(from_pretrained_calls) == 1
    assert from_pretrained_calls[0]["dtype"] == "bf16"
    assert "torch_dtype" not in from_pretrained_calls[0]
    assert from_pretrained_calls[0]["device_map"] == {"": "cuda:2"}
    assert transcribe_calls[0]["context"] == "tech terms"
    assert transcribe_calls[0]["language"] is None
    assert out == [("Біз deploy жасадық.", "Kazakh"), ("Привет!", "Russian")]


def test_qwen3_asr_backend_dtype_fallback_and_mismatch_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_mod, _ = _make_fake_torch(cuda_available=False)
    calls: list[dict[str, Any]] = []

    class _FakeQwenModel:
        def transcribe(self, **kwargs: Any) -> list[Any]:
            return [SimpleNamespace(text="only one", language="kk")]

    class _FakeQwenCls:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeQwenModel:
            calls.append(kwargs)
            if "dtype" in kwargs:
                raise TypeError("unexpected keyword argument 'dtype'")
            return _FakeQwenModel()

    monkeypatch.setattr(
        gpu_eval.importlib,
        "import_module",
        lambda name: torch_mod if name == "torch" else SimpleNamespace(Qwen3ASRModel=_FakeQwenCls),
    )
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda path, **kw: (_FakeArray([0.0] * 16), 16_000),
    )

    backend = Qwen3ASRBackend("Qwen/Qwen3-ASR-1.7B", device="cpu", batch_size=4)
    with pytest.raises(RuntimeError, match="returned 1 results for batch of 2"):
        backend.transcribe_batch([_make_segment("a", 1.0), _make_segment("b", 1.0)])

    assert len(calls) == 2
    assert "dtype" in calls[0]
    assert calls[1]["torch_dtype"] == "fp32"


def test_whisper_backend_short_and_long_form_and_forced_decoder_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_mod, set_device_calls = _make_fake_torch(cuda_available=True)
    from_pretrained_calls: list[dict[str, Any]] = []
    processor_calls: list[dict[str, Any]] = []
    generate_calls: list[dict[str, Any]] = []

    class _FakeTensor:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.moved_to: list[dict[str, Any]] = []

        def to(self, **kwargs: Any) -> _FakeTensor:
            self.moved_to.append(kwargs)
            return self

    class _FakeGeneratedIds:
        def __getitem__(self, item: Any) -> list[str]:
            return ["<|startoftranscript|><|kk|><|transcribe|>"]

    class _FakeWhisperModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                forced_decoder_ids=[(1, 50259)],
                max_target_positions=448,
            )
            self.generation_config = SimpleNamespace(forced_decoder_ids=[(1, 50259)])
            self.eval_called = False
            self.moved_device: str | None = None

        def to(self, device: str) -> _FakeWhisperModel:
            self.moved_device = device
            return self

        def eval(self) -> None:
            self.eval_called = True

        def generate(self, input_features: Any, **kwargs: Any) -> _FakeGeneratedIds:
            generate_calls.append({"input_features": input_features, **kwargs})
            return _FakeGeneratedIds()

    created_model = _FakeWhisperModel()

    class _FakeProcessor:
        def __call__(self, audio_arrays: Any, **kwargs: Any) -> Any:
            processor_calls.append({"num_arrays": len(audio_arrays), **kwargs})
            feat = _FakeTensor("features")
            mask = _FakeTensor("mask")
            return SimpleNamespace(
                input_features=feat,
                attention_mask=mask,
                get=lambda k, default=None: mask if k == "attention_mask" else default,
            )

        def batch_decode(self, ids: Any, *, skip_special_tokens: bool) -> list[str]:
            if skip_special_tokens:
                return ["  Сәлем әлем  "]
            return ["<|startoftranscript|><|kk|><|transcribe|>"]

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeWhisperModel:
            from_pretrained_calls.append(kwargs)
            if "dtype" in kwargs:
                raise TypeError("legacy transformers expects torch_dtype")
            return created_model

    class _FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id: str) -> _FakeProcessor:
            return _FakeProcessor()

    def fake_import(name: str) -> Any:
        if name == "torch":
            return torch_mod
        if name == "transformers":
            return SimpleNamespace(
                AutoModelForSpeechSeq2Seq=_FakeAutoModel,
                AutoProcessor=_FakeAutoProcessor,
            )
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(gpu_eval.importlib, "import_module", fake_import)

    # First call: seg.duration_s=35.0 BUT actual waveform is 1s (short-form based on actual len!)
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda path, **kw: (_FakeArray([0.1] * 16_000), 16_000),
    )

    backend = WhisperBackend(
        "openai/whisper-large-v3-turbo",
        device="cuda:1",
        batch_size=4,
        max_new_tokens=512,
    )
    short_out = backend.transcribe_batch([_make_segment("short_meta_long", 35.0)])

    assert set_device_calls == ["device(cuda:1)"]
    assert len(from_pretrained_calls) == 2
    assert from_pretrained_calls[0]["dtype"] == "bf16"
    assert from_pretrained_calls[1]["torch_dtype"] == "bf16"
    assert created_model.moved_device == "cuda:1"
    assert created_model.eval_called is True
    assert created_model.config.forced_decoder_ids is None
    assert created_model.generation_config.forced_decoder_ids is None
    assert short_out == [("Сәлем әлем", "kk")]

    # Short-form processor & generate kwargs
    assert processor_calls[0]["padding"] == "max_length"
    assert processor_calls[0]["truncation"] is True
    assert processor_calls[0]["return_attention_mask"] is True
    assert "return_timestamps" not in generate_calls[0]
    assert generate_calls[0]["max_new_tokens"] == 440  # clamped from 512 to 448 - 8
    assert generate_calls[0]["attention_mask"].tag == "mask"

    # Second call: seg.duration_s=10.0 BUT actual waveform is >30s -> triggers long-form!
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda path, **kw: (_FakeArray([0.1] * (31 * 16_000)), 16_000),
    )
    long_out = backend.transcribe_batch([_make_segment("long_wav", 10.0)])
    assert long_out == [("Сәлем әлем", "kk")]

    assert processor_calls[1]["padding"] == "longest"
    assert processor_calls[1]["truncation"] is False
    assert processor_calls[1]["return_attention_mask"] is True
    assert generate_calls[1]["return_timestamps"] is True
    assert generate_calls[1]["max_new_tokens"] <= 448 // 2 - 8


# ---------------------------------------------------------------------------
# load_audio_segment unit tests (slice, stereo, NaN-before-resample, fallback)
# ---------------------------------------------------------------------------


def test_load_audio_segment_slice_stereo_nan_before_resample_and_peak_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_file = tmp_path / "clip.wav"
    wav_file.write_bytes(b"RIFF")

    fake_np = _make_fake_numpy()
    seek_calls: list[int] = []
    read_calls: list[dict[str, Any]] = []
    resample_inputs: list[list[float]] = []

    class _FakeSoundFile:
        def __init__(self, path: str, mode: str = "r") -> None:
            self.samplerate = 32_000

        def __enter__(self) -> _FakeSoundFile:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def __len__(self) -> int:
            return 64_000  # 2.0s at 32kHz

        def seek(self, frame: int) -> None:
            seek_calls.append(frame)

        def read(
            self,
            frames: int = -1,
            dtype: str = "float32",
            always_2d: bool = False,
        ) -> _FakeArray:
            read_calls.append({"frames": frames, "dtype": dtype})
            # Stereo with NaN, +Inf, and out-of-range peak (2.0)
            return _FakeArray([[float("nan"), 1.0], [float("inf"), 0.5], [2.0, 2.0], [-1.0, -1.0]])

    def fake_resample_poly(wav: _FakeArray, up: int, down: int) -> _FakeArray:
        # Must receive ONLY finite values (sanitized BEFORE resampling!)
        assert all(math.isfinite(float(x)) for x in wav.data)
        resample_inputs.append([float(x) for x in wav.data])
        return wav

    def fake_import(name: str) -> Any:
        if name == "numpy":
            return fake_np
        if name == "soundfile":
            return SimpleNamespace(SoundFile=_FakeSoundFile)
        if name == "scipy.signal":
            return SimpleNamespace(resample_poly=fake_resample_poly)
        raise ImportError(name)

    monkeypatch.setattr(gpu_eval.importlib, "import_module", fake_import)

    # With offset_s=0.0 -> seek must NOT be called
    wav0, sr0 = load_audio_segment(wav_file, offset_s=0.0, duration_s=0.5, allowed_root=tmp_path)
    assert sr0 == 16_000
    assert seek_calls == []
    assert read_calls[0]["frames"] == 16_000
    assert len(resample_inputs) == 1
    assert resample_inputs[0] == [0.0, 0.0, 2.0, -1.0]
    # Peak 2.0 normalized to 1.0
    assert wav0.data == pytest.approx([0.0, 0.0, 1.0, -0.5])

    # With offset_s=0.5 -> seek MUST be called with 16_000
    _, _ = load_audio_segment(wav_file, offset_s=0.5, duration_s=0.25, allowed_root=tmp_path)
    assert seek_calls == [16_000]
    assert read_calls[1]["frames"] == 8_000


def test_load_audio_segment_soundfile_fallback_and_eof_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "audio.mp3"
    audio_file.write_bytes(b"ID3")
    fake_np = _make_fake_numpy()
    librosa_calls: list[dict[str, Any]] = []

    class _FailingCodecSoundFile:
        def __init__(self, path: str, mode: str = "r") -> None:
            pass

        def __enter__(self) -> _FailingCodecSoundFile:
            raise ValueError("Unsupported format")

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_librosa_load(path: str, **kwargs: Any) -> tuple[_FakeArray, int]:
        librosa_calls.append(kwargs)
        return _FakeArray([0.25, -0.25]), 16_000

    def fake_import_fallback(name: str) -> Any:
        if name == "numpy":
            return fake_np
        if name == "soundfile":
            return SimpleNamespace(SoundFile=_FailingCodecSoundFile)
        if name == "librosa":
            return SimpleNamespace(load=fake_librosa_load)
        raise ImportError(name)

    monkeypatch.setattr(gpu_eval.importlib, "import_module", fake_import_fallback)

    wav, sr = load_audio_segment(audio_file, offset_s=0.1, duration_s=0.5, allowed_root=tmp_path)
    assert sr == 16_000
    assert wav.data == pytest.approx([0.25, -0.25])
    assert len(librosa_calls) == 1

    # Genuine EOF offset out-of-range must raise ValueError and NOT fall back to librosa.
    librosa_calls.clear()

    class _ShortSoundFile:
        def __init__(self, path: str, mode: str = "r") -> None:
            self.samplerate = 16_000

        def __enter__(self) -> _ShortSoundFile:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def __len__(self) -> int:
            return 8_000  # 0.5s

    def fake_import_eof(name: str) -> Any:
        if name == "numpy":
            return fake_np
        if name == "soundfile":
            return SimpleNamespace(SoundFile=_ShortSoundFile)
        if name == "librosa":
            return SimpleNamespace(load=fake_librosa_load)
        raise ImportError(name)

    monkeypatch.setattr(gpu_eval.importlib, "import_module", fake_import_eof)

    with pytest.raises(ValueError, match="beyond audio length"):
        load_audio_segment(audio_file, offset_s=1.0, allowed_root=tmp_path)
    assert librosa_calls == []


def test_load_audio_segment_validation_and_path_safety(tmp_path: Path) -> None:
    with pytest.raises(ManifestValidationError, match="traversal"):
        load_audio_segment("../escape.wav", allowed_root=tmp_path)

    with pytest.raises(ValueError, match="offset_s"):
        load_audio_segment("clip.wav", offset_s=-0.5, allowed_root=tmp_path)

    with pytest.raises(ValueError, match="duration_s"):
        load_audio_segment("clip.wav", duration_s=0.0, allowed_root=tmp_path)

    with pytest.raises(ValueError, match="target_sr"):
        load_audio_segment("clip.wav", target_sr=0, allowed_root=tmp_path)

    with pytest.raises(FileNotFoundError):
        load_audio_segment("missing.wav", allowed_root=tmp_path)

    subdir = tmp_path / "not_a_file"
    subdir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        load_audio_segment(subdir, allowed_root=tmp_path)


# ---------------------------------------------------------------------------
# _run_multi_gpu_spawn unit tests (mocked spawn context)
# ---------------------------------------------------------------------------


def test_run_multi_gpu_spawn_success_error_and_unexpected_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeQueue:
        def __init__(self, items: list[Any]) -> None:
            self._items = list(items)
            self.events: list[str] = []
            self.get_timeouts: list[float | None] = []

        def get(self, timeout: float | None = None) -> Any:
            self.get_timeouts.append(timeout)
            if not self._items:
                raise queue.Empty
            item = self._items.pop(0)
            if item is queue.Empty:
                raise queue.Empty
            return item

        def cancel_join_thread(self) -> None:
            self.events.append("cancel_join_thread")

        def close(self) -> None:
            self.events.append("close")

        def join_thread(self) -> None:
            self.events.append("join_thread")

    class _FakeProcess:
        def __init__(self, *, alive: bool, exitcode: int | None, stubborn: bool = False) -> None:
            self._alive = alive
            self.exitcode = exitcode
            self._stubborn = stubborn
            self.events: list[str] = []

        def start(self) -> None:
            self.events.append("start")

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            self.events.append("terminate")
            if not self._stubborn:
                self._alive = False

        def kill(self) -> None:
            self.events.append("kill")
            self._alive = False

        def join(self, timeout: float | None = None) -> None:
            self.events.append("join")

    seg0 = _make_segment("s0", 2.0)
    seg1 = _make_segment("s1", 3.0)

    # 1) Success path (including flushed message caught by bounded timeout=1.0)
    q_ok = _FakeQueue(
        [
            queue.Empty,
            ("ok", 0, [(0, "hyp0", "kk")], 1.25),
            ("ok", 1, [(1, "hyp1", "ru")], 2.5),
        ]
    )
    procs_ok = [_FakeProcess(alive=False, exitcode=0), _FakeProcess(alive=True, exitcode=None)]
    idx_ok = iter(procs_ok)
    monkeypatch.setattr(
        gpu_eval.multiprocessing,
        "get_context",
        lambda name: SimpleNamespace(
            Queue=lambda: q_ok,
            Process=lambda target, args: next(idx_ok),
        ),
    )
    merged, wall = _run_multi_gpu_spawn(
        active_devices=["cuda:0", "cuda:1"],
        active_shards=[[(0, seg0)], [(1, seg1)]],
        backend="qwen3_asr",
        model_id="m",
        batch_size=2,
        max_new_tokens=64,
        language=None,
        context="",
        audio_root=tmp_path,
    )
    assert merged == [(0, "hyp0", "kk"), (1, "hyp1", "ru")]
    assert wall == pytest.approx(2.5)
    assert 1.0 in q_ok.get_timeouts
    assert q_ok.events == ["close", "join_thread"]

    # 2) Worker error path: single terminate + kill escalation + cancel_join_thread before close
    q_err = _FakeQueue([("error", 0, "cuda:0", "RuntimeError", "CUDA OOM", "Traceback...")])
    stubborn_proc = _FakeProcess(alive=True, exitcode=None, stubborn=True)
    procs_err = [_FakeProcess(alive=False, exitcode=1), stubborn_proc]
    idx_err = iter(procs_err)
    monkeypatch.setattr(
        gpu_eval.multiprocessing,
        "get_context",
        lambda name: SimpleNamespace(
            Queue=lambda: q_err,
            Process=lambda target, args: next(idx_err),
        ),
    )
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        _run_multi_gpu_spawn(
            active_devices=["cuda:0", "cuda:1"],
            active_shards=[[(0, seg0)], [(1, seg1)]],
            backend="qwen3_asr",
            model_id="m",
            batch_size=2,
            max_new_tokens=64,
            language=None,
            context="",
            audio_root=tmp_path,
        )
    assert stubborn_proc.events.count("terminate") == 1
    assert stubborn_proc.events.count("kill") == 1
    assert q_err.events == ["cancel_join_thread", "close"]

    # 3) Unexpected worker exit path: bounded drain timeout=1.0 -> RuntimeError + cleanup
    q_dead = _FakeQueue([])
    procs_dead = [_FakeProcess(alive=False, exitcode=-9), _FakeProcess(alive=True, exitcode=None)]
    idx_dead = iter(procs_dead)
    monkeypatch.setattr(
        gpu_eval.multiprocessing,
        "get_context",
        lambda name: SimpleNamespace(
            Queue=lambda: q_dead,
            Process=lambda target, args: next(idx_dead),
        ),
    )
    with pytest.raises(RuntimeError, match="exited unexpectedly with exit code -9"):
        _run_multi_gpu_spawn(
            active_devices=["cuda:0", "cuda:1"],
            active_shards=[[(0, seg0)], [(1, seg1)]],
            backend="qwen3_asr",
            model_id="m",
            batch_size=2,
            max_new_tokens=64,
            language=None,
            context="",
            audio_root=tmp_path,
        )
    assert 1.0 in q_dead.get_timeouts
    assert procs_dead[1].events.count("terminate") == 1
    assert q_dead.events == ["cancel_join_thread", "close"]


# ---------------------------------------------------------------------------
# shard_segments_balanced
# ---------------------------------------------------------------------------


def test_shard_segments_balanced_lpt_load_and_coverage() -> None:
    durations = [2.0, 10.0, 5.0, 9.0, 4.0, 8.0, 6.0, 7.0, 3.0]
    segments = [_make_segment(f"s{i}", dur) for i, dur in enumerate(durations)]

    shards = shard_segments_balanced(segments, num_shards=3)
    assert len(shards) == 3

    seen_indices = sorted(orig_idx for shard in shards for orig_idx, _ in shard)
    assert seen_indices == list(range(len(segments)))

    shard_totals = [sum(seg.duration_s for _, seg in shard) for shard in shards]
    assert sum(shard_totals) == pytest.approx(sum(durations))
    assert max(shard_totals) - min(shard_totals) <= 2.0


def test_shard_segments_balanced_deterministic_tie_breaking() -> None:
    segments = [_make_segment(f"eq{i}", 5.0) for i in range(6)]

    shards_a = shard_segments_balanced(segments, num_shards=3)
    shards_b = shard_segments_balanced(segments, num_shards=3)

    assert shards_a == shards_b
    assert [[idx for idx, _ in shard] for shard in shards_a] == [
        [0, 3],
        [1, 4],
        [2, 5],
    ]


def test_shard_segments_balanced_more_shards_than_segments_and_empty() -> None:
    segments = [_make_segment("short", 1.5), _make_segment("long", 9.0)]
    shards = shard_segments_balanced(segments, num_shards=4)

    assert len(shards) == 4
    assert [len(s) for s in shards] == [1, 1, 0, 0]
    assert shards[0][0][0] == 1
    assert shards[1][0][0] == 0

    empty_shards = shard_segments_balanced([], num_shards=3)
    assert empty_shards == [[], [], []]


@pytest.mark.parametrize("bad_shards", [0, -1, -10, False, True, 1.5, 2.0])
def test_shard_segments_balanced_rejects_invalid_num_shards(bad_shards: Any) -> None:
    segments = [_make_segment("s0", 1.0)]
    with pytest.raises(ValueError, match="num_shards"):
        shard_segments_balanced(segments, num_shards=bad_shards)


# ---------------------------------------------------------------------------
# manifest_entries_to_eval_segments
# ---------------------------------------------------------------------------


def test_manifest_entries_to_eval_segments_word_sanitization_and_paths(tmp_path: Path) -> None:
    audio_file = tmp_path / "clips" / "utt_01.wav"
    audio_file.parent.mkdir(parents=True, exist_ok=True)
    audio_file.write_bytes(b"RIFF")

    entry = AudioManifestEntry(
        id="utt_01",
        audio_path="clips/utt_01.wav",
        duration_s=6.0,
        audio_offset_s=1.25,
        text="Біз TikTok-та deploy жасадық 2026 ???",
        speakers=("spk_primary", "spk_secondary"),
        dataset="quraq_cs",
        words=(
            WordSpan(text="Біз", start=0.0, end=0.5, lang="KK", cs_active=True),
            WordSpan(
                text="TikTok-та",
                start=0.5,
                end=1.5,
                lang=" en ",
                cs_active=True,
                morph_type="en_root_kk_sfx",
            ),
            WordSpan(text="deploy", start=1.5, end=2.5, lang=None, cs_active=True),
            WordSpan(text="жасадық", start=2.5, end=3.5, lang="unknown_tag", cs_active=True),
            WordSpan(text="2026", start=3.5, end=4.5, lang="other", cs_active=True),
            WordSpan(text="???", start=4.5, end=5.0, lang="none", cs_active=True),
        ),
    )

    segments = manifest_entries_to_eval_segments([entry], allowed_root=tmp_path)
    assert len(segments) == 1
    seg = segments[0]

    assert seg.sample_id == "utt_01"
    assert seg.audio_path == audio_file.resolve()
    assert seg.offset_s == pytest.approx(1.25)
    assert seg.duration_s == pytest.approx(6.0)
    assert seg.speaker_id == "spk_primary"
    assert seg.dataset == "quraq_cs"

    assert seg.words == (
        EvalWord(text="Біз", lang="kk", cs_active=True, morph_type=None),
        EvalWord(text="TikTok-та", lang="en", cs_active=True, morph_type="en_root_kk_sfx"),
        EvalWord(text="deploy", lang="none", cs_active=False, morph_type=None),
        EvalWord(text="жасадық", lang="none", cs_active=False, morph_type=None),
        EvalWord(text="2026", lang="other", cs_active=False, morph_type=None),
        EvalWord(text="???", lang="none", cs_active=False, morph_type=None),
    )


def test_manifest_entries_to_eval_segments_rejects_path_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    outside_clip = outside / "secret.wav"
    outside_clip.write_bytes(b"RIFF")

    entry_abs_escape = AudioManifestEntry(
        id="escape_abs",
        audio_path=str(outside_clip),
        duration_s=2.0,
        text="Сәлем",
    )
    with pytest.raises(ManifestValidationError, match="escapes allowed_root"):
        manifest_entries_to_eval_segments([entry_abs_escape], allowed_root=allowed)


# ---------------------------------------------------------------------------
# evaluate_manifest_multi_gpu, atomic writes & security guards
# ---------------------------------------------------------------------------


def _write_sample_manifest(tmp_path: Path) -> Path:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(5):
        (audio_dir / f"u{idx}.wav").write_bytes(b"RIFF")

    entries = [
        AudioManifestEntry(
            id="u0",
            audio_path="audio/u0.wav",
            duration_s=2.0,
            text="Біз deploy жасадық.",
            speakers=("spk_a",),
            dataset="suite_cs",
            words=(
                WordSpan(text="Біз", start=0.0, end=0.5, lang="kk", cs_active=True),
                WordSpan(text="deploy", start=0.5, end=1.2, lang="en", cs_active=True),
                WordSpan(text="жасадық.", start=1.2, end=1.9, lang="kk", cs_active=True),
            ),
        ),
        AudioManifestEntry(
            id="u1",
            audio_path="audio/u1.wav",
            duration_s=12.0,
            text="TikTok-та видео көрдік.",
            speakers=("spk_b",),
            dataset="suite_cs",
            words=(
                WordSpan(
                    text="TikTok-та",
                    start=0.0,
                    end=2.0,
                    lang="en",
                    cs_active=True,
                    morph_type="en_root_kk_sfx",
                ),
                WordSpan(text="видео", start=2.0, end=4.0, lang="ru", cs_active=True),
                WordSpan(text="көрдік.", start=4.0, end=6.0, lang="kk", cs_active=True),
            ),
        ),
        AudioManifestEntry(
            id="u2",
            audio_path="audio/u2.wav",
            duration_s=7.0,
            text="Жақсы, рақмет!",
            speakers=("spk_c",),
            dataset="suite_cs",
            words=(
                WordSpan(
                    text="Жақсы,",
                    start=0.0,
                    end=1.0,
                    lang="kk",
                    cs_active=True,
                    speaker="spk_word_only",
                ),
                WordSpan(text="рақмет!", start=1.0, end=2.0, lang=None, cs_active=True),
            ),
        ),
        AudioManifestEntry(
            id="u3",
            audio_path="audio/u3.wav",
            duration_s=9.0,
            text="Привет, как дела?",
            speakers=("spk_d", "spk_extra"),
            dataset="suite_cs",
            words=(
                WordSpan(text="Привет,", start=0.0, end=1.0, lang="ru", cs_active=True),
                WordSpan(text="как", start=1.0, end=1.5, lang="ru", cs_active=True),
                WordSpan(text="дела?", start=1.5, end=2.5, lang="ru", cs_active=True),
            ),
        ),
        AudioManifestEntry(
            id="u4",
            audio_path="audio/u4.wav",
            duration_s=4.0,
            text="Python коды дайын.",
            speakers=("spk_e",),
            dataset="suite_cs",
            words=(
                WordSpan(text="Python", start=0.0, end=1.0, lang="en", cs_active=True),
                WordSpan(text="коды", start=1.0, end=2.0, lang="kk", cs_active=True),
                WordSpan(text="дайын.", start=2.0, end=3.0, lang="kk", cs_active=True),
            ),
        ),
    ]
    manifest_path = tmp_path / "aralas_test.jsonl"
    write_manifest_jsonl(entries, manifest_path, allowed_root=tmp_path)
    return manifest_path


def test_evaluate_manifest_multi_gpu_end_to_end_order_and_artifacts(tmp_path: Path) -> None:
    manifest_path = _write_sample_manifest(tmp_path)
    out_dir = tmp_path / "out"

    predictions: dict[str, tuple[str, str]] = {
        "u0": ("Біз deploy жасадық.", "Kazakh"),
        "u1": ("TikTok-та видео көрдік.", "Kazakh"),
        "u2": ("Жақсы, рақмет!", "Kazakh"),
        "u3": ("Привет, как дела?", "Russian"),
        "u4": ("пайтон коды дайын.", "Kazakh"),
    }
    recorded_batches: list[tuple[str, list[str]]] = []
    factory_devices: list[str] = []

    def factory(device: str) -> ASRBackend:
        factory_devices.append(device)
        return _MockASRBackend(
            device=device,
            predictions=predictions,
            recorded_batches=recorded_batches,
            sleep_s=0.002,
        )

    summary = evaluate_manifest_multi_gpu(
        manifest_path,
        backend="qwen3_asr",
        model_id="Qwen/Qwen3-ASR-1.7B",
        output_dir=out_dir,
        devices=["mock:0", "mock:1", "mock:2"],
        batch_size=1,
        max_new_tokens=256,
        train_speakers={"spk_train_only"},
        backend_factory=factory,
    )

    assert factory_devices == ["mock:0", "mock:1", "mock:2"]
    assert summary.num_samples == 5
    assert summary.num_devices == 3
    assert summary.total_audio_s == pytest.approx(34.0)
    assert summary.wall_time_s > 0.0
    assert summary.rtfx == pytest.approx(summary.total_audio_s / summary.wall_time_s)

    # Atomic writes must not leave leftover temp files.
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "predictions.jsonl",
        "report.json",
        "report.md",
    ]

    assert summary.predictions_path is not None
    loaded_samples = load_eval_jsonl(summary.predictions_path)
    assert [s.sample_id for s in loaded_samples] == ["u0", "u1", "u2", "u3", "u4"]
    assert loaded_samples[0].hyp_text == "Біз deploy жасадық."
    assert loaded_samples[4].hyp_text == "пайтон коды дайын."
    assert loaded_samples[2].words[1] == EvalWord(
        text="рақмет!", lang="none", cs_active=False, morph_type=None
    )

    expected_report = evaluate_samples(loaded_samples)
    assert summary.eval_report == expected_report
    assert summary.eval_report.strict.wer > summary.eval_report.script_agnostic.wer
    assert summary.eval_report.script_accuracy is not None
    assert summary.eval_report.script_accuracy == pytest.approx(2.0 / 3.0)

    assert summary.report_json_path is not None
    report_json = json.loads(Path(summary.report_json_path).read_text(encoding="utf-8"))
    assert report_json["num_samples"] == 5
    assert report_json["strict"]["wer"] == pytest.approx(expected_report.strict.wer)
    assert report_json["script_agnostic"]["wer"] == pytest.approx(
        expected_report.script_agnostic.wer
    )
    assert report_json["script_accuracy"] == pytest.approx(2.0 / 3.0)
    bench = report_json["benchmark"]
    assert bench["model_id"] == "Qwen/Qwen3-ASR-1.7B"
    assert bench["backend"] == "qwen3_asr"
    assert bench["num_devices"] == 3
    assert bench["devices"] == ["mock:0", "mock:1", "mock:2"]
    assert bench["total_audio_s"] == pytest.approx(34.0)
    assert bench["rtfx"] > 0.0

    assert summary.report_md_path is not None
    report_md = Path(summary.report_md_path).read_text(encoding="utf-8")
    assert "Qwen/Qwen3-ASR-1.7B" in report_md
    assert "### Benchmark Metadata" in report_md
    assert "RTFx" in report_md
    assert "Script Accuracy" in report_md


@pytest.mark.parametrize("leaked_speaker", [" spk_extra ", "spk_word_only"])
def test_evaluate_manifest_multi_gpu_fail_fast_speaker_leak(
    tmp_path: Path,
    leaked_speaker: str,
) -> None:
    manifest_path = _write_sample_manifest(tmp_path)
    out_dir = tmp_path / "out_leak"

    factory_called = False

    def factory(device: str) -> ASRBackend:
        nonlocal factory_called
        factory_called = True
        return _MockASRBackend(device=device, predictions={}, recorded_batches=[])

    with pytest.raises(ValueError, match="Speaker leakage detected"):
        evaluate_manifest_multi_gpu(
            manifest_path,
            model_id="mock/model",
            output_dir=out_dir,
            devices=["mock:0"],
            train_speakers={"spk_other", leaked_speaker},
            fail_on_speaker_leak=True,
            backend_factory=factory,
        )

    assert factory_called is False
    assert not out_dir.exists()


def test_evaluate_manifest_multi_gpu_allows_overlap_when_leak_check_disabled(
    tmp_path: Path,
) -> None:
    manifest_path = _write_sample_manifest(tmp_path)
    out_dir = tmp_path / "out_allow_leak"
    preds = {f"u{i}": ("text", "kk") for i in range(5)}

    summary = evaluate_manifest_multi_gpu(
        manifest_path,
        model_id="mock/model",
        output_dir=out_dir,
        devices=["mock:0"],
        train_speakers={"spk_extra"},
        fail_on_speaker_leak=False,
        backend_factory=lambda dev: _MockASRBackend(
            device=dev, predictions=preds, recorded_batches=[]
        ),
    )
    assert summary.num_samples == 5


def test_evaluate_manifest_multi_gpu_max_samples_truncation(tmp_path: Path) -> None:
    manifest_path = _write_sample_manifest(tmp_path)
    out_dir = tmp_path / "out_trunc"

    preds = {
        "u0": ("Біз deploy жасадық.", "Kazakh"),
        "u1": ("TikTok-та видео көрдік.", "Kazakh"),
    }
    recorded: list[tuple[str, list[str]]] = []

    summary = evaluate_manifest_multi_gpu(
        manifest_path,
        model_id="mock/model",
        output_dir=out_dir,
        devices=["mock:0", "mock:1", "mock:2", "mock:3"],
        max_samples=2,
        backend_factory=lambda dev: _MockASRBackend(
            device=dev, predictions=preds, recorded_batches=recorded
        ),
    )

    assert summary.num_samples == 2
    assert summary.num_devices == 2
    assert summary.predictions_path is not None
    loaded = load_eval_jsonl(summary.predictions_path)
    assert [s.sample_id for s in loaded] == ["u0", "u1"]
    assert summary.eval_report.strict.wer == pytest.approx(0.0)


def test_atomic_write_cleanup_and_symlink_and_non_regular_manifest_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Non-regular manifest_path (directory) rejected via S_ISREG check.
    with pytest.raises(ValueError, match="regular file"):
        evaluate_manifest_multi_gpu(
            tmp_path,
            model_id="m",
            output_dir=tmp_path / "out",
            devices=["mock:0"],
        )

    # 2) Atomic write failure preserves existing file and cleans up temp file.
    target = tmp_path / "report.json"
    target.write_text("original", encoding="utf-8")

    def boom_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(gpu_eval.os, "replace", boom_replace)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write_text(target, "replacement")
    assert target.read_text(encoding="utf-8") == "original"
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]

    # 3) Symlinked output_dir and symlinked target file rejected.
    manifest_path = _write_sample_manifest(tmp_path / "case_sym")
    out_dir = tmp_path / "case_sym" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_target = out_dir / "report.json"

    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: True if self == out_dir else orig_is_symlink(self),
    )
    with pytest.raises(ValueError, match="symlinked output directory"):
        evaluate_manifest_multi_gpu(
            manifest_path,
            model_id="m",
            output_dir=out_dir,
            devices=["mock:0"],
            backend_factory=lambda dev: _MockASRBackend(
                device=dev, predictions={}, recorded_batches=[]
            ),
        )

    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: True if self == report_target else orig_is_symlink(self),
    )
    with pytest.raises(ValueError, match="symlink target"):
        evaluate_manifest_multi_gpu(
            manifest_path,
            model_id="m",
            output_dir=out_dir,
            devices=["mock:0"],
            backend_factory=lambda dev: _MockASRBackend(
                device=dev, predictions={}, recorded_batches=[]
            ),
        )


def test_evaluate_manifest_multi_gpu_validation_errors(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "empty.jsonl"
    empty_manifest.write_text("\n   \n", encoding="utf-8")
    out_dir = tmp_path / "out_err"

    with pytest.raises(ValueError, match="contains no entries"):
        evaluate_manifest_multi_gpu(
            empty_manifest,
            model_id="mock/model",
            output_dir=out_dir,
            devices=["mock:0"],
            backend_factory=lambda dev: _MockASRBackend(
                device=dev, predictions={}, recorded_batches=[]
            ),
        )

    manifest_path = _write_sample_manifest(tmp_path)

    with pytest.raises(ValueError, match="batch_size"):
        evaluate_manifest_multi_gpu(manifest_path, model_id="m", output_dir=out_dir, batch_size=0)

    with pytest.raises(ValueError, match="batch_size"):
        evaluate_manifest_multi_gpu(manifest_path, model_id="m", output_dir=out_dir, batch_size=-4)

    with pytest.raises(ValueError, match="batch_size"):
        evaluate_manifest_multi_gpu(
            manifest_path,
            model_id="m",
            output_dir=out_dir,
            batch_size=2.5,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="max_new_tokens"):
        evaluate_manifest_multi_gpu(
            manifest_path, model_id="m", output_dir=out_dir, max_new_tokens=0
        )

    with pytest.raises(ValueError, match="max_samples"):
        evaluate_manifest_multi_gpu(manifest_path, model_id="m", output_dir=out_dir, max_samples=0)

    with pytest.raises(ValueError, match="devices"):
        evaluate_manifest_multi_gpu(manifest_path, model_id="m", output_dir=out_dir, devices=[])

    with pytest.raises(ValueError, match="Unsupported backend"):
        evaluate_manifest_multi_gpu(
            manifest_path,
            backend="unknown_engine",  # type: ignore[arg-type]
            model_id="m",
            output_dir=out_dir,
        )

    preds = {f"u{i}": ("text", "kk") for i in range(5)}
    with pytest.raises(RuntimeError, match="returned"):
        evaluate_manifest_multi_gpu(
            manifest_path,
            model_id="m",
            output_dir=out_dir,
            devices=["mock:0"],
            batch_size=3,
            backend_factory=lambda dev: _MockASRBackend(
                device=dev,
                predictions=preds,
                recorded_batches=[],
                drop_last_prediction=True,
            ),
        )


# ---------------------------------------------------------------------------
# format_benchmark_leaderboard & non-finite float formatting
# ---------------------------------------------------------------------------


def test_format_benchmark_leaderboard_columns_escaping_empty_and_non_finite() -> None:
    empty_md = format_benchmark_leaderboard([])
    assert len(empty_md.splitlines()) == 2

    assert _fmt_pct(None) == "N/A"
    assert _fmt_pct(float("nan")) == "N/A"
    assert _fmt_pct(float("inf")) == "N/A"
    assert _fmt_pct(float("-inf")) == "N/A"
    assert _fmt_metric(float("nan"), "x") == "N/A"
    assert _fmt_metric(float("inf"), "s") == "N/A"

    report_a = evaluate_samples(
        [
            EvalSample(
                sample_id="1",
                ref_text="Біз deploy жасадық.",
                hyp_text="Біз deploy жасадық.",
                words=[
                    EvalWord(text="Біз", lang="kk", cs_active=True),
                    EvalWord(text="deploy", lang="en", cs_active=True),
                    EvalWord(text="жасадық.", lang="kk", cs_active=True),
                ],
            )
        ]
    )
    report_b = evaluate_samples(
        [
            EvalSample(
                sample_id="2",
                ref_text="Сәлем әлем",
                hyp_text="Сәлем",
                words=[],
            )
        ]
    )

    md_non_finite = _format_benchmark_markdown(
        report_a,
        title="Non-Finite Guard",
        model_id="m",
        backend="qwen3_asr",
        manifest_path="test.jsonl",
        total_audio_s=float("nan"),
        wall_time_s=float("inf"),
        rtfx=float("-inf"),
        devices=["cuda:0"],
    )
    assert "**Audio Duration:** `N/A`" in md_non_finite
    assert "**Wall Time:** `N/A`" in md_non_finite
    assert "**RTFx:** `N/A`" in md_non_finite

    summaries = [
        BenchmarkSummary(
            model_id="org/model|v1\nline2",
            backend="qwen3_asr",
            manifest_path="suites/aralas|test\r\nv2.jsonl",
            num_samples=100,
            total_audio_s=500.0,
            wall_time_s=10.0,
            rtfx=50.0,
            num_devices=4,
            eval_report=report_a,
            predictions_path=None,
            report_json_path=None,
            report_md_path=None,
        ),
        BenchmarkSummary(
            model_id="openai/whisper-large-v3-turbo",
            backend="whisper",
            manifest_path="suites/clean_kk.jsonl",
            num_samples=50,
            total_audio_s=250.0,
            wall_time_s=20.0,
            rtfx=float("nan"),
            num_devices=2,
            eval_report=report_b,
            predictions_path=None,
            report_json_path=None,
            report_md_path=None,
        ),
    ]

    md = format_benchmark_leaderboard(summaries)
    lines = md.splitlines()
    assert len(lines) == 4

    header = lines[0]
    for col in (
        "Model",
        "Backend",
        "Suite",
        "Samples",
        "WER (Strict)",
        "WER (SA)",
        "MS-WER",
        "SP-WER (±1)",
        "IW-WER (Strict)",
        "Script Acc",
        "P&C F1",
        "RTFx",
    ):
        assert col in header

    row_a = lines[2]
    assert "org/model\\|v1 line2" in row_a
    assert "aralas\\|test  v2" in row_a
    assert "| 100 |" in row_a
    assert "| 0.00% |" in row_a
    assert "| 50.00x |" in row_a

    row_b = lines[3]
    assert "**openai/whisper-large-v3-turbo**" in row_b
    assert "| whisper |" in row_b
    assert "| clean_kk |" in row_b
    assert "| 50.00% |" in row_b
    assert "| N/A |" in row_b
    assert row_b.endswith("| N/A |")


def test_qwen3_backend_shared_language_normalization_fallback_and_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    empty_cache_calls: list[bool] = []
    torch_mod, _ = _make_fake_torch(cuda_available=True)
    torch_mod.cuda.empty_cache = lambda: empty_cache_calls.append(True)

    fake_utils = types.ModuleType("qwen_asr.inference.utils")
    fake_utils.SUPPORTED_LANGUAGES = ["Chinese", "English", "Russian"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", fake_utils)

    seen_languages: list[str | None] = []

    class _FakeQwenModel:
        class _Cfg:
            support_languages = ["Kazakh", "Russian", "English"]

        config = _Cfg()

        def transcribe(self, **kwargs: Any) -> list[Any]:
            seen_languages.append(kwargs["language"])
            return [SimpleNamespace(text="Сәлем", language="Kazakh")]

    class _FakeQwenCls:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeQwenModel:
            del model_id, kwargs
            return _FakeQwenModel()

    monkeypatch.setattr(
        gpu_eval.importlib,
        "import_module",
        lambda name: torch_mod if name == "torch" else SimpleNamespace(Qwen3ASRModel=_FakeQwenCls),
    )
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda path, **kw: (_FakeArray([0.1] * 160), 16_000),
    )

    # BCP-47 "kk-KZ" normalizes eagerly to "Kazakh" and registers Kazakh on load().
    backend = Qwen3ASRBackend("quraq-1.7b", device="cuda:0", language="kk-KZ")
    assert backend._language == "Kazakh"
    out = backend.transcribe_batch([_make_segment("u1", 1.0)])
    assert out == [("Сәлем", "Kazakh")]
    assert seen_languages == ["Kazakh"]
    assert "Kazakh" in fake_utils.SUPPORTED_LANGUAGES  # type: ignore[attr-defined]

    # unload() clears model/torch references and calls torch.cuda.empty_cache().
    backend.unload()
    assert backend._model is None
    assert backend._torch is None
    assert empty_cache_calls == [True]

    # Code-switching tag "kk-ru" normalizes to None (auto-LID).
    cs_backend = Qwen3ASRBackend("quraq-1.7b", device="cpu", language="kk-ru")
    assert cs_backend._language is None

    # Unsupported language ValueError retries once with language=None.
    retry_langs: list[str | None] = []

    class _RejectLangModel:
        def transcribe(self, **kwargs: Any) -> list[Any]:
            retry_langs.append(kwargs["language"])
            if kwargs["language"] is not None:
                raise ValueError("Unsupported language: Klingon")
            return [SimpleNamespace(text="Авто", language="Kazakh")]

    monkeypatch.setattr(
        gpu_eval.importlib,
        "import_module",
        lambda name: (
            torch_mod
            if name == "torch"
            else SimpleNamespace(
                Qwen3ASRModel=SimpleNamespace(from_pretrained=lambda *a, **k: _RejectLangModel())
            )
        ),
    )
    retry_backend = Qwen3ASRBackend("quraq-1.7b", device="cpu", language="Klingon")
    assert retry_backend.transcribe_batch([_make_segment("u2", 1.0)]) == [("Авто", "Kazakh")]
    assert retry_langs == ["Klingon", None]


def test_gpu_eval_resample_poly_prime_ratio_guard_and_all_backends_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poly_called = False
    fft_called = False

    class _FakeScipy:
        @staticmethod
        def resample_poly(wav: Any, up: int, down: int) -> Any:
            nonlocal poly_called
            del wav, up, down
            poly_called = True
            raise AssertionError("resample_poly must not run when up/down > 512")

        @staticmethod
        def resample(wav: Any, num: int) -> Any:
            nonlocal fft_called
            del wav
            fft_called = True
            return _FakeArray([0.1] * num)

    fake_np = SimpleNamespace(
        float32="float32",
        asarray=lambda val, dtype=None: val if isinstance(val, _FakeArray) else _FakeArray(val),
    )

    def _patched_import(name: str) -> Any:
        if name == "numpy":
            return fake_np
        if name == "scipy.signal":
            return _FakeScipy
        raise ImportError(name)

    monkeypatch.setattr(gpu_eval.importlib, "import_module", _patched_import)

    out = gpu_eval._resample_waveform(_FakeArray([0.1] * 441), 44_101, 16_000)
    assert len(out) == round(441 * 16_000 / 44_101)
    assert not poly_called
    assert fft_called

    # Verify unload() releases references & calls empty_cache() on Whisper, SALM, and Stream too.
    empty_calls: list[bool] = []
    fake_torch, _ = _make_fake_torch(cuda_available=True)
    fake_torch.cuda.empty_cache = lambda: empty_calls.append(True)

    whisper_b = WhisperBackend("openai/whisper-large-v3", device="cuda:0")
    whisper_b._model = object()
    whisper_b._processor = object()
    whisper_b._torch = fake_torch
    whisper_b.unload()
    assert whisper_b._model is None
    assert whisper_b._processor is None
    assert whisper_b._torch is None

    salm_b = gpu_eval.QuraqSALMBackend("salm-ckpt", device="cuda:0")
    salm_b._runtime = object()
    salm_b._torch = fake_torch
    salm_b.unload()
    assert salm_b._runtime is None
    assert salm_b._torch is None

    stream_b = gpu_eval.QuraqStreamBackend("stream-ckpt", device="cuda:0")
    stream_b._runtime = object()
    stream_b._torch = fake_torch
    stream_b.unload()
    assert stream_b._runtime is None
    assert stream_b._torch is None

    assert len(empty_calls) == 3


def test_qwen3_backend_eager_language_validation_and_non_language_value_error_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Eager rejection of invalid language (control chars / non-str) in __init__.
    for bad_lang in ("kk\r\n", "kk\x00", 123, True):
        with pytest.raises(ValueError):
            Qwen3ASRBackend("quraq-1.7b", device="cpu", language=bad_lang)  # type: ignore[arg-type]

    # 2. Non-language ValueError ("corrupt audio shape") must NOT be retried or swallowed.
    torch_mod, _ = _make_fake_torch(cuda_available=False)
    call_count = 0

    class _CorruptShapeModel:
        def transcribe(self, **kwargs: Any) -> list[Any]:
            nonlocal call_count
            del kwargs
            call_count += 1
            raise ValueError("corrupt audio shape")

    monkeypatch.setattr(
        gpu_eval.importlib,
        "import_module",
        lambda name: (
            torch_mod
            if name == "torch"
            else SimpleNamespace(
                Qwen3ASRModel=SimpleNamespace(from_pretrained=lambda *a, **k: _CorruptShapeModel())
            )
            if name == "qwen_asr"
            else (_ for _ in ()).throw(ImportError(name))
        ),
    )
    monkeypatch.setattr(
        gpu_eval,
        "load_audio_segment",
        lambda path, **kw: (_FakeArray([0.1] * 160), 16_000),
    )

    backend = Qwen3ASRBackend("quraq-1.7b", device="cpu", language="kk")
    with pytest.raises(ValueError, match="corrupt audio shape"):
        backend.transcribe_batch([_make_segment("u1", 1.0)])
    assert call_count == 1
