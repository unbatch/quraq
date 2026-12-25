"""Pure-Python unit and regression tests for Qwen3-ASR multi-GPU trainer primitives."""

from __future__ import annotations

import json
import logging
import math
import random
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from quraq.data.license_gate import PolicyMode
from quraq.data.manifest import AudioManifestEntry, WordSpan
from quraq.training import qwen3_asr_trainer as trainer_mod
from quraq.training.losses import IGNORE_INDEX
from quraq.training.qwen3_asr_trainer import (
    DurationBucketBatchSampler,
    Qwen3ASRFeatureLength,
    Qwen3ASRRunConfig,
    TrainingGateError,
    TrainingRunResult,
    _apply_waveform_augmentations,
    _build_optimizer_param_groups,
    _clip_grad_norm_safe,
    _configure_audio_tower_attention,
    _diagnose_non_finite_grads,
    _has_processor_files,
    _load_audio_segment,
    _Qwen3ASRCollator,
    _resample_waveform_linear,
    _sanitize_generation_configs,
    _save_qwen3_asr_checkpoint,
    _validate_resume_checkpoint_dir,
    build_subword_token_weights,
    compute_cosine_lr,
    compute_qwen3_audio_token_length,
    detect_cs_word_flags,
    format_qwen3_asr_target,
    resolve_qwen_language_name,
    run_qwen3_asr_training,
    validate_manifest_license_gates,
    validate_training_gates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_clean.yaml"
RD_MIX_YAML = REPO_ROOT / "configs" / "data_mix_tier1_rd.yaml"


def _make_cfg(tmp_path: Path, **overrides: object) -> Qwen3ASRRunConfig:
    defaults: dict[str, object] = {
        "train_manifest": tmp_path / "train.jsonl",
        "output_dir": tmp_path / "out",
    }
    defaults.update(overrides)
    return Qwen3ASRRunConfig(**defaults)  # type: ignore[arg-type]


def _make_entry(
    entry_id: str = "utt-1",
    *,
    audio_path: str = "clip.wav",
    duration_s: float = 2.0,
    text: str = "Сәлем әлем",
    language: str | None = "kk",
    dataset: str | None = "issai/Kazakh_Speech_Corpus_2",
    words: tuple[WordSpan, ...] = (),
) -> AudioManifestEntry:
    return AudioManifestEntry(
        id=entry_id,
        audio_path=audio_path,
        duration_s=duration_s,
        text=text,
        language=language,
        dataset=dataset,
        words=words,
    )


# ---------------------------------------------------------------------------
# Lightweight Pure-Python Fakes (Zero GPU / torch / numpy / soundfile)
# ---------------------------------------------------------------------------


class _FakeArray:
    """Minimal 1D/2D numeric array fake implementing the subset used by audio helpers."""

    def __init__(self, data: list[Any]) -> None:
        self._data = data

    @property
    def shape(self) -> tuple[int, ...]:
        if self._data and isinstance(self._data[0], list):
            return (len(self._data), len(self._data[0]))
        return (len(self._data),)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple):
            row_idx, col_idx = idx
            if isinstance(row_idx, slice) and isinstance(col_idx, int):
                return _FakeArray([row[col_idx] for row in self._data[row_idx]])
            return self._data[row_idx][col_idx]
        if isinstance(idx, slice):
            return _FakeArray(self._data[idx])
        return self._data[idx]

    def mean(self, axis: int = 0) -> _FakeArray:
        if axis == 1:
            return _FakeArray([sum(row) / len(row) for row in self._data])
        return _FakeArray([sum(self._data) / len(self._data)])

    def astype(self, _dtype: object, copy: bool = True) -> _FakeArray:
        if copy:
            return _FakeArray([float(x) for x in self._data])
        return self

    def tolist(self) -> list[Any]:
        return list(self._data)


class _FakeNumpy:
    float32 = float

    @staticmethod
    def zeros(n: int, dtype: object = float) -> _FakeArray:
        return _FakeArray([0.0] * n)

    @staticmethod
    def full(n: int, fill_value: float, dtype: object = float) -> _FakeArray:
        return _FakeArray([float(fill_value)] * n)

    @staticmethod
    def linspace(start: float, stop: float, num: int) -> _FakeArray:
        if num <= 1:
            return _FakeArray([float(start)] * num)
        step = (stop - start) / float(num - 1)
        return _FakeArray([start + step * i for i in range(num)])

    @staticmethod
    def interp(x: _FakeArray, xp: _FakeArray, fp: _FakeArray) -> _FakeArray:
        xp_list = xp.tolist()
        fp_list = fp.tolist()
        out: list[float] = []
        last_idx = len(xp_list) - 1
        for val in x.tolist():
            if val <= xp_list[0]:
                out.append(float(fp_list[0]))
                continue
            if val >= xp_list[last_idx]:
                out.append(float(fp_list[last_idx]))
                continue
            lo = 0
            hi = last_idx
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if xp_list[mid] <= val:
                    lo = mid
                else:
                    hi = mid
            span = xp_list[hi] - xp_list[lo]
            frac = 0.0 if span == 0.0 else (val - xp_list[lo]) / span
            out.append(float(fp_list[lo]) * (1.0 - frac) + float(fp_list[hi]) * frac)
        return _FakeArray(out)

    @staticmethod
    def pad(arr: _FakeArray, pad_width: tuple[int, int], mode: str = "constant") -> _FakeArray:
        before, after = pad_width
        return _FakeArray([0.0] * before + arr.tolist() + [0.0] * after)

    @staticmethod
    def nan_to_num(
        arr: _FakeArray,
        *,
        nan: float = 0.0,
        posinf: float = 0.0,
        neginf: float = 0.0,
    ) -> _FakeArray:
        cleaned: list[float] = []
        for x in arr.tolist():
            fx = float(x)
            if math.isnan(fx):
                cleaned.append(nan)
            elif math.isinf(fx):
                cleaned.append(posinf if fx > 0 else neginf)
            else:
                cleaned.append(fx)
        return _FakeArray(cleaned)


class _FakeScalar:
    def __init__(self, val: int | float) -> None:
        self._val = val

    def item(self) -> int | float:
        return self._val


class _FakeTensor:
    def __init__(self, data: Any, dtype: str = "long") -> None:
        self.data = data
        self.dtype = dtype

    def __getitem__(self, idx: int) -> _FakeTensor:
        return _FakeTensor(self.data[idx], dtype=self.dtype)

    def sum(self) -> _FakeScalar:
        return _FakeScalar(sum(self.data))

    def tolist(self) -> Any:
        return self.data


class _FakeTorch:
    long = "long"
    float32 = "float32"

    @staticmethod
    def tensor(data: Any, dtype: str = "long") -> _FakeTensor:
        return _FakeTensor(data, dtype=dtype)


class TestZeroHeavyTopLevelImports:
    def test_module_import_has_no_heavy_ml_deps(self) -> None:
        import subprocess

        heavy = ("torch", "transformers", "qwen_asr", "peft", "soundfile", "safetensors")
        code = (
            "import sys, quraq.training.qwen3_asr_trainer; "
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


class TestQwen3ASRRunConfig:
    def test_valid_defaults_and_resolved_roots(self, tmp_path: Path) -> None:
        val_manifest = tmp_path / "val_dir" / "val.jsonl"
        cfg = _make_cfg(tmp_path, val_manifest=val_manifest)
        assert cfg.base_model == "Qwen/Qwen3-ASR-1.7B"
        assert cfg.policy_mode is PolicyMode.COMMERCIAL_CLEAN
        assert cfg.require_non_sanctioned is True
        assert cfg.attn_implementation == "sdpa"
        assert cfg.audio_attn_implementation == "eager"
        assert cfg.augment_prob == 0.0
        assert cfg.spec_augment_prob == 0.0
        assert cfg.resume_from is None
        assert cfg.resolved_audio_root == tmp_path
        assert cfg.resolved_val_audio_root == val_manifest.parent

    def test_explicit_audio_roots_override_defaults(self, tmp_path: Path) -> None:
        audio_dir = tmp_path / "audio"
        val_audio_dir = tmp_path / "val_audio"
        cfg = _make_cfg(
            tmp_path,
            val_manifest=tmp_path / "val.jsonl",
            audio_root=audio_dir,
            val_audio_root=val_audio_dir,
        )
        assert cfg.resolved_audio_root == audio_dir
        assert cfg.resolved_val_audio_root == val_audio_dir

    @pytest.mark.parametrize(
        "field_name,bad_value",
        [
            ("learning_rate", float("nan")),
            ("learning_rate", float("inf")),
            ("learning_rate", -1e-4),
            ("learning_rate", 0.0),
            ("max_batch_duration_s", 0.0),
            ("max_batch_duration_s", -10.0),
            ("max_batch_duration_s", float("nan")),
            ("max_batch_size", 0),
            ("max_batch_size", -1),
            ("max_epochs", 0),
            ("max_epochs", -2),
            ("max_epochs", True),
            ("max_steps", 0),
            ("grad_accum_steps", 0),
            ("weight_decay", -0.01),
            ("weight_decay", float("inf")),
            ("audio_tower_lr_scale", -0.1),
            ("min_lr_ratio", -0.1),
            ("min_lr_ratio", 1.1),
            ("max_grad_norm", 0.0),
            ("max_grad_norm", float("nan")),
            ("switch_boundary_lambda", 0.5),
            ("intra_word_hybrid_lambda", float("nan")),
            ("speed_perturb_prob", 1.5),
            ("telephony_bandlimit_prob", -0.1),
            ("augment_prob", -0.01),
            ("augment_prob", 1.01),
            ("augment_prob", float("nan")),
            ("augment_prob", float("inf")),
            ("augment_prob", True),
            ("spec_augment_prob", -0.1),
            ("spec_augment_prob", 1.5),
            ("spec_augment_prob", float("nan")),
            ("spec_augment_prob", False),
            ("speed_perturb_factors", ()),
            ("speed_perturb_factors", (1.0, -0.5)),
            ("attn_implementation", "invalid_attn"),
            ("audio_attn_implementation", "invalid_attn"),
            ("audio_attn_implementation", "flash"),
            ("resume_from", ""),
            ("resume_from", "   "),
            ("resume_from", Path("")),
            ("resume_from", Path(".")),
            ("resume_from", Path("   ")),
            ("resume_from", Path(" ckpt")),
            ("resume_from", Path("ckpt ")),
            ("resume_from", Path("../ckpt")),
            ("resume_from", Path("a/../ckpt")),
            ("resume_from", Path("a\\..\\ckpt")),
            ("resume_from", Path("ckpt\x00dir")),
            ("resume_from", Path("ckpt\ndir")),
            ("resume_from", Path("ckpt\tdir")),
            ("resume_from", Path("ckpt\x7fdir")),
            ("log_every_steps", 0),
            ("eval_every_steps", 0),
            ("save_every_steps", 0),
            ("num_workers", -1),
            ("lora_rank", 0),
            ("lora_alpha", 0),
            ("base_model", "   "),
            ("cs_language_tag", ""),
            ("policy_mode", "commercial_clean"),
        ],
    )
    def test_invalid_fields_rejected(
        self, tmp_path: Path, field_name: str, bad_value: object
    ) -> None:
        with pytest.raises(ValueError):
            _make_cfg(tmp_path, **{field_name: bad_value})

    def test_min_audio_duration_must_be_less_than_max(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="min_audio_duration_s"):
            _make_cfg(tmp_path, min_audio_duration_s=10.0, max_audio_duration_s=10.0)
        with pytest.raises(ValueError, match="min_audio_duration_s"):
            _make_cfg(tmp_path, min_audio_duration_s=15.0, max_audio_duration_s=10.0)


class TestValidateTrainingGates:
    def test_accepts_qwen3_asr_with_tier1_clean_mix(self, tmp_path: Path) -> None:
        cfg = _make_cfg(
            tmp_path,
            base_model="Qwen/Qwen3-ASR-1.7B",
            data_mix_config=CLEAN_MIX_YAML,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            require_non_sanctioned=True,
        )
        validate_training_gates(cfg)

    def test_accepts_qwen3_asr_without_mix_config(self, tmp_path: Path) -> None:
        cfg = _make_cfg(tmp_path, base_model="Qwen/Qwen3-ASR-1.7B")
        validate_training_gates(cfg)

    @pytest.mark.parametrize(
        "sanctioned_model",
        [
            "ai-sage/GigaAM-Multilingual-v2",
            "GigaAM-v2",
        ],
    )
    def test_rejects_sanctioned_gigaam_models(self, tmp_path: Path, sanctioned_model: str) -> None:
        cfg = _make_cfg(
            tmp_path,
            base_model=sanctioned_model,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            require_non_sanctioned=True,
        )
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            validate_training_gates(cfg)

    def test_rejects_non_commercial_base_model(self, tmp_path: Path) -> None:
        cfg = _make_cfg(
            tmp_path,
            base_model="ai4kazakh/qwen3-asr",
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        with pytest.raises(TrainingGateError, match="NON_COMMERCIAL_MODEL_BLOCKED"):
            validate_training_gates(cfg)

    def test_rejects_rd_mix_under_commercial_clean(self, tmp_path: Path) -> None:
        cfg = _make_cfg(
            tmp_path,
            base_model="Qwen/Qwen3-ASR-1.7B",
            data_mix_config=RD_MIX_YAML,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        with pytest.raises(TrainingGateError, match="does not match run policy_mode"):
            validate_training_gates(cfg)

    def test_accepts_rd_mix_under_rd_only_mode(self, tmp_path: Path) -> None:
        cfg = _make_cfg(
            tmp_path,
            base_model="Qwen/Qwen3-ASR-1.7B",
            data_mix_config=RD_MIX_YAML,
            policy_mode=PolicyMode.RD_ONLY,
        )
        validate_training_gates(cfg)


class TestManifestLicenseGates:
    def test_allows_clean_commercial_datasets_and_none_dataset(self) -> None:
        entries = [
            _make_entry("u1", dataset="issai/Kazakh_Speech_Corpus_2"),
            _make_entry("u2", dataset="Vikhrmodels/ToneBooks"),
            _make_entry("u3", dataset="openslr/librispeech_asr"),
            _make_entry("u4", dataset=None),
        ]
        validate_manifest_license_gates(
            entries,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            split_role="train",
        )

    @pytest.mark.parametrize(
        "blocked_dataset,expected_code",
        [
            ("InflexionLab/Aralas", "ARALAS_COMMERCIAL_BLOCKED"),
            ("OpenSTT", "RED_DATASET_BLOCKED"),
            ("baisalovar/Tynda-Synth-kk-ru", "RED_DATASET_BLOCKED"),
            ("speechcolab/gigaspeech", "RED_DATASET_BLOCKED"),
            ("openslr/SLR140", "SHARE_ALIKE_BLOCKED"),
            ("SberDevices/Golos", "YELLOW_LEGAL_REVIEW_REQUIRED"),
            ("FLEURS", "EVAL_ONLY_DATASET_IN_TRAIN"),
            ("Tim2190/kazakh-codeswitch-asr", "EVAL_ONLY_DATASET_IN_TRAIN"),
            ("unknown/unregistered_corpus", "UNKNOWN_DATASET"),
        ],
    )
    def test_rejects_blocked_datasets_in_commercial_train(
        self, blocked_dataset: str, expected_code: str
    ) -> None:
        entries = [
            _make_entry("clean", dataset="issai/Kazakh_Speech_Corpus_2"),
            _make_entry("bad", dataset=blocked_dataset),
        ]
        with pytest.raises(TrainingGateError, match=expected_code):
            validate_manifest_license_gates(
                entries,
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                split_role="train",
            )

    def test_allows_eval_only_datasets_in_eval_split(self) -> None:
        entries = [
            _make_entry("e1", dataset="FLEURS"),
            _make_entry("e2", dataset="Tim2190/kazakh-codeswitch-asr"),
        ]
        validate_manifest_license_gates(
            entries,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            split_role="eval",
        )

    def test_aralas_allowed_only_in_rd_only_with_explicit_opt_in(self) -> None:
        entries = [_make_entry("a1", dataset="InflexionLab/Aralas")]
        with pytest.raises(TrainingGateError, match="ARALAS_COMMERCIAL_BLOCKED"):
            validate_manifest_license_gates(
                entries,
                policy_mode=PolicyMode.RD_ONLY,
                allow_rd_only_aralas=False,
            )
        validate_manifest_license_gates(
            entries,
            policy_mode=PolicyMode.RD_ONLY,
            allow_rd_only_aralas=True,
        )

    def test_declared_dataset_allowed_but_spoofed_red_basename_blocked(self) -> None:
        # Use an unregistered custom ID so the `info is None -> allowed_declared_norm`
        # branch is actively exercised.
        valid_declared = [_make_entry("s1", dataset="quraq/custom_declared_synth_test")]
        with pytest.raises(TrainingGateError, match="UNKNOWN_DATASET"):
            validate_manifest_license_gates(
                valid_declared,
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                allowed_declared_datasets=(),
            )
        validate_manifest_license_gates(
            valid_declared,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            allowed_declared_datasets=("quraq/custom_declared_synth_test",),
        )

        spoofed = [_make_entry("s2", dataset="mirror-org/Aralas")]
        with pytest.raises(TrainingGateError, match="DECLARED_LICENSE_SPOOF_BLOCKED"):
            validate_manifest_license_gates(
                spoofed,
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                allowed_declared_datasets=("mirror-org/Aralas",),
            )

    @pytest.mark.parametrize(
        "spoofed_url",
        [
            "https://huggingface.co/datasets/mirror-org/Aralas",
            "hf://datasets/mirror-org/Aralas",
            "https://huggingface.co/datasets/mirror-org/Aralas/tree/main?download=1",
            "https://example.com/mirror-org/Aralas",
        ],
    )
    def test_url_wrapped_spoofed_aralas_blocked_even_with_url_declared_datasets(
        self, spoofed_url: str
    ) -> None:
        entries = [_make_entry("u-spoof", dataset=spoofed_url)]
        with pytest.raises(TrainingGateError, match="DECLARED_LICENSE_SPOOF_BLOCKED"):
            validate_manifest_license_gates(
                entries,
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                allowed_declared_datasets=(
                    "https://huggingface.co/datasets/quraq/clean_tts",
                    "hf://datasets/quraq/clean_tts",
                ),
            )

    def test_url_wrapped_unknown_dataset_rejected_even_with_https_declared_dataset(self) -> None:
        entries = [
            _make_entry("u-unk", dataset="https://huggingface.co/datasets/unknown/other_corpus")
        ]
        with pytest.raises(TrainingGateError, match="UNKNOWN_DATASET"):
            validate_manifest_license_gates(
                entries,
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                allowed_declared_datasets=("https://huggingface.co/datasets/quraq/clean_tts",),
            )

    @pytest.mark.parametrize(
        "url_variant",
        [
            "https://huggingface.co/datasets/quraq/custom_declared_synth_test",
            "hf://datasets/quraq/custom_declared_synth_test@main",
            "https://huggingface.co/datasets/quraq/custom_declared_synth_test/tree/main",
            "https://www.huggingface.co/datasets/quraq/custom_declared_synth_test.git",
        ],
    )
    def test_url_wrapped_declared_dataset_matches_bare_allowed_name(self, url_variant: str) -> None:
        entries = [_make_entry("u-clean", dataset=url_variant)]
        with pytest.raises(TrainingGateError, match="UNKNOWN_DATASET"):
            validate_manifest_license_gates(
                entries,
                policy_mode=PolicyMode.COMMERCIAL_CLEAN,
                allowed_declared_datasets=(),
            )
        validate_manifest_license_gates(
            entries,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            allowed_declared_datasets=("quraq/custom_declared_synth_test",),
        )

    def test_approved_yellow_and_open_sa_opt_ins(self) -> None:
        yellow_entries = [_make_entry("y1", dataset="SberDevices/Golos")]
        validate_manifest_license_gates(
            yellow_entries,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            approved_yellow_datasets=("Golos",),
        )

        sa_entries = [_make_entry("sa1", dataset="openslr/SLR140")]
        with pytest.raises(TrainingGateError, match="SHARE_ALIKE_OPT_IN_REQUIRED"):
            validate_manifest_license_gates(
                sa_entries,
                policy_mode=PolicyMode.OPEN_SA,
                allow_share_alike=False,
            )
        validate_manifest_license_gates(
            sa_entries,
            policy_mode=PolicyMode.OPEN_SA,
            allow_share_alike=True,
        )


class TestLanguageAndTargetFormatting:
    @pytest.mark.parametrize(
        "lang_code,expected",
        [
            ("kk", "Kazakh"),
            ("KK", "Kazakh"),
            ("kaz", "Kazakh"),
            ("ru", "Russian"),
            ("en", "English"),
            ("cs", "Kazakh"),
            ("code-switch", "Kazakh"),
            (None, "Kazakh"),
            ("   ", "Kazakh"),
            ("Turkish", "Turkish"),
            ("turkish", "Turkish"),
            ("Cantonese", "Cantonese"),
        ],
    )
    def test_resolve_qwen_language_name(self, lang_code: str | None, expected: str) -> None:
        assert resolve_qwen_language_name(lang_code) == expected

    def test_resolve_custom_cs_language_tag(self) -> None:
        assert resolve_qwen_language_name("cs", cs_language_tag="Russian") == "Russian"
        assert resolve_qwen_language_name(None, cs_language_tag="Russian") == "Russian"

    def test_format_qwen3_asr_target(self) -> None:
        formatted = format_qwen3_asr_target("  Сәлем, deploy жасаймыз! ", "Kazakh")
        assert formatted == "language Kazakh<asr_text>Сәлем, deploy жасаймыз!<|im_end|>"

    def test_format_qwen3_asr_target_custom_eos(self) -> None:
        formatted = format_qwen3_asr_target("Hello", "English", eos_token="</s>")
        assert formatted == "language English<asr_text>Hello</s>"


class TestCSFlagsAndSubwordWeights:
    def test_intra_word_hybrids_sum_to_intra_word_lambda_regardless_of_fertility(self) -> None:
        text = "Біз Kubernetes-те және TikTok-та API-дан қарадық"
        tokens, is_sw, is_iw = detect_cs_word_flags(text)
        assert tokens == ["Біз", "Kubernetes-те", "және", "TikTok-та", "API-дан", "қарадық"]
        assert is_iw == [False, True, False, True, True, False]
        assert is_sw == [False, False, False, False, False, False]

        fertility_by_word = {
            "Біз": 1,
            " Kubernetes-те": 5,
            " және": 2,
            " TikTok-та": 7,
            " API-дан": 3,
            " қарадық": 2,
        }
        seen_pieces: list[str] = []

        def fake_encode(piece: str) -> list[int]:
            seen_pieces.append(piece)
            k = fertility_by_word[piece]
            return list(range(100, 100 + k))

        ids, weights = build_subword_token_weights(
            text,
            fake_encode,
            switch_lambda=2.0,
            intra_word_lambda=3.0,
        )
        assert seen_pieces == list(fertility_by_word.keys())
        assert len(ids) == len(weights) == sum(fertility_by_word.values())

        expected_word_totals = [1.0, 3.0, 1.0, 3.0, 3.0, 1.0]
        cursor = 0
        for piece, expected_total in zip(seen_pieces, expected_word_totals, strict=True):
            k = fertility_by_word[piece]
            word_slice = weights[cursor : cursor + k]
            assert math.isclose(sum(word_slice), expected_total, rel_tol=1e-9, abs_tol=1e-9)
            for w in word_slice:
                assert math.isclose(w, expected_total / k, rel_tol=1e-9, abs_tol=1e-9)
            cursor += k

    def test_script_switches_mark_boundaries_with_switch_lambda(self) -> None:
        text = "Бүгін deploy жасаймыз"
        tokens, is_sw, is_iw = detect_cs_word_flags(text)
        assert tokens == ["Бүгін", "deploy", "жасаймыз"]
        assert is_sw == [False, True, True]
        assert is_iw == [False, False, False]

        def char_chunk_encode(piece: str) -> list[int]:
            return [len(piece), len(piece) + 1]

        ids, weights = build_subword_token_weights(
            text,
            char_chunk_encode,
            switch_lambda=2.0,
            intra_word_lambda=3.0,
        )
        assert len(ids) == 6
        assert weights == pytest.approx([0.5, 0.5, 1.0, 1.0, 1.0, 1.0])

    def test_word_spans_take_precedence_for_cyrillic_kk_ru_switches_and_hybrids(self) -> None:
        text = "Мен проблеманы шештім"
        spans = (
            WordSpan(
                text="Мен", start=0.0, end=0.3, lang="kk", cs_active=True, morph_type="kk_pure"
            ),
            WordSpan(
                text="проблеманы",
                start=0.3,
                end=0.9,
                lang="ru",
                cs_active=True,
                morph_type="ru_root_kk_sfx",
            ),
            WordSpan(
                text="шештім", start=0.9, end=1.4, lang="kk", cs_active=True, morph_type="kk_pure"
            ),
        )
        tokens, is_sw, is_iw = detect_cs_word_flags(text, words=spans)
        assert tokens == ["Мен", "проблеманы", "шештім"]
        assert is_sw == [False, True, True]
        assert is_iw == [False, True, False]

        ferts = [1, 3, 2]
        call_idx = 0

        def enc(_: str) -> list[int]:
            nonlocal call_idx
            k = ferts[call_idx]
            call_idx += 1
            return [1] * k

        _, weights = build_subword_token_weights(
            text, enc, words=spans, switch_lambda=2.0, intra_word_lambda=3.0
        )
        assert math.isclose(sum(weights[0:1]), 1.0)
        assert math.isclose(sum(weights[1:4]), 3.0)
        assert math.isclose(sum(weights[4:6]), 2.0)

    def test_word_spans_detect_pure_cyrillic_kk_ru_switch_without_hybrid(self) -> None:
        text = "Мен завтра келемін"
        spans = (
            WordSpan(text="Мен", start=0.0, end=0.2, lang="kk"),
            WordSpan(text="завтра", start=0.2, end=0.6, lang="ru"),
            WordSpan(text="келемін", start=0.6, end=1.0, lang="kk"),
        )
        _, is_sw, is_iw = detect_cs_word_flags(text, words=spans)
        assert is_sw == [False, True, True]
        assert is_iw == [False, False, False]

    def test_empty_transcript(self) -> None:
        assert detect_cs_word_flags("   ") == ([], [], [])
        assert build_subword_token_weights("   ", lambda s: [1]) == ([], [])


class TestCosineLRSchedule:
    def test_warmup_peak_midpoint_and_floor(self) -> None:
        base_lr = 1.5e-4
        min_ratio = 0.1
        total_steps = 100
        warmup_steps = 20

        assert compute_cosine_lr(0, total_steps, warmup_steps, base_lr, min_ratio) == 0.0
        assert math.isclose(
            compute_cosine_lr(10, total_steps, warmup_steps, base_lr, min_ratio),
            base_lr * 0.5,
            rel_tol=1e-9,
        )
        assert math.isclose(
            compute_cosine_lr(20, total_steps, warmup_steps, base_lr, min_ratio),
            base_lr,
            rel_tol=1e-9,
        )
        expected_mid = base_lr * min_ratio + 0.5 * (base_lr - base_lr * min_ratio)
        assert math.isclose(
            compute_cosine_lr(60, total_steps, warmup_steps, base_lr, min_ratio),
            expected_mid,
            rel_tol=1e-9,
        )
        expected_floor = base_lr * min_ratio
        assert math.isclose(
            compute_cosine_lr(100, total_steps, warmup_steps, base_lr, min_ratio),
            expected_floor,
            rel_tol=1e-9,
        )
        assert math.isclose(
            compute_cosine_lr(250, total_steps, warmup_steps, base_lr, min_ratio),
            expected_floor,
            rel_tol=1e-9,
        )

    def test_edge_cases_zero_warmup_and_single_step(self) -> None:
        base_lr = 1e-4
        assert math.isclose(compute_cosine_lr(0, 100, 0, base_lr, 0.1), base_lr, rel_tol=1e-9)
        assert math.isclose(
            compute_cosine_lr(50, 100, 0, base_lr, 0.1), base_lr * 0.55, rel_tol=1e-9
        )
        assert math.isclose(compute_cosine_lr(0, 1, 0, base_lr, 0.1), base_lr, rel_tol=1e-9)
        assert math.isclose(compute_cosine_lr(0, 1, 50, base_lr, 0.1), base_lr, rel_tol=1e-9)

    def test_rejects_invalid_lr_arguments(self) -> None:
        with pytest.raises(ValueError):
            compute_cosine_lr(-1, 100, 10, 1e-4)
        with pytest.raises(ValueError):
            compute_cosine_lr(0, 0, 0, 1e-4)
        with pytest.raises(ValueError):
            compute_cosine_lr(0, 10, 0, float("nan"))


class TestDurationBucketBatchSampler:
    def test_respects_duration_cap_and_max_batch_size(self) -> None:
        durations = [1.0 + (i % 20) * 0.75 for i in range(200)]
        max_dur = 25.0
        max_bs = 6
        sampler = DurationBucketBatchSampler(
            durations=durations,
            max_batch_duration_s=max_dur,
            max_batch_size=max_bs,
            seed=42,
            rank=0,
            world_size=1,
        )
        batches = list(sampler)
        assert len(batches) == len(sampler)
        seen: list[int] = []
        for batch in batches:
            assert 1 <= len(batch) <= max_bs
            batch_durs = [durations[i] for i in batch]
            if len(batch) > 1:
                assert max(batch_durs) * len(batch) <= max_dur + 1e-9
                assert sum(batch_durs) <= max_dur + 1e-9
            seen.extend(batch)
        assert sorted(seen) == list(range(len(durations)))

    def test_deterministic_epoch_shuffling(self) -> None:
        durations = [2.0 + (i % 15) * 0.5 for i in range(120)]
        s1 = DurationBucketBatchSampler(
            durations, max_batch_duration_s=30.0, max_batch_size=8, seed=7
        )
        s2 = DurationBucketBatchSampler(
            durations, max_batch_duration_s=30.0, max_batch_size=8, seed=7
        )

        s1.set_epoch(0)
        s2.set_epoch(0)
        epoch0_a = list(s1)
        epoch0_b = list(s2)
        assert epoch0_a == epoch0_b

        s1.set_epoch(1)
        epoch1 = list(s1)
        assert epoch1 != epoch0_a

        s1.set_epoch(0)
        assert list(s1) == epoch0_a

    def test_ddp_8_ranks_disjoint_and_equal_batch_counts(self) -> None:
        # Deliberately choose a sample count whose global batch count is not divisible by 8.
        durations = [1.5 + (i % 19) * 0.6 for i in range(317)]
        world_size = 8
        samplers = [
            DurationBucketBatchSampler(
                durations=durations,
                max_batch_duration_s=24.0,
                max_batch_size=8,
                seed=42,
                rank=r,
                world_size=world_size,
            )
            for r in range(world_size)
        ]

        for epoch in (0, 1, 2):
            for s in samplers:
                s.set_epoch(epoch)

            lengths = [len(s) for s in samplers]
            assert len(set(lengths)) == 1, f"Unequal DDP rank lengths: {lengths}"
            assert lengths[0] > 0

            all_indices: list[int] = []
            for s in samplers:
                rank_batches = list(s)
                assert len(rank_batches) == lengths[0]
                for batch in rank_batches:
                    all_indices.extend(batch)

            assert len(all_indices) == len(set(all_indices))

    def test_ddp_forbids_drop_last_false(self) -> None:
        with pytest.raises(ValueError, match="drop_last=True"):
            DurationBucketBatchSampler(
                durations=[2.0, 3.0, 4.0],
                max_batch_duration_s=10.0,
                rank=0,
                world_size=8,
                drop_last=False,
            )

    def test_empty_durations(self) -> None:
        sampler = DurationBucketBatchSampler(durations=[], max_batch_duration_s=30.0)
        assert len(sampler) == 0
        assert list(sampler) == []


class TestQwen3AudioTokenLength:
    @pytest.mark.parametrize(
        "mel_frames,expected_tokens",
        [
            (0, 0),
            (1, 1),
            (2, 1),
            (99, 13),
            (100, 13),
            (101, 14),
            (150, 20),
            (3000, 390),
        ],
    )
    def test_exact_formula_edge_cases(self, mel_frames: int, expected_tokens: int) -> None:
        assert compute_qwen3_audio_token_length(mel_frames) == expected_tokens
        assert Qwen3ASRFeatureLength.compute(mel_frames) == expected_tokens
        info = Qwen3ASRFeatureLength.from_mel_frames(mel_frames)
        assert info.mel_frames == mel_frames
        assert info.audio_tokens == expected_tokens

    def test_monotonic_non_decreasing(self) -> None:
        prev = 0
        for n in range(0, 501):
            cur = compute_qwen3_audio_token_length(n)
            assert cur >= prev
            prev = cur

    @pytest.mark.parametrize("bad_value", [-1, True, 1.5])
    def test_rejects_invalid_mel_frames(self, bad_value: object) -> None:
        with pytest.raises(ValueError):
            compute_qwen3_audio_token_length(bad_value)  # type: ignore[arg-type]


class TestCollatorAlignmentAndWorkerRNG:
    def test_collator_exact_ids_labels_weights_multispace_bpe_zero_audio_and_right_pad(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Fake tokenizer whose encoding would differ if full text were tokenized with spaces
        # vs word-by-word, verifying that it constructs input_ids directly from word-by-word tokens.
        audio_pad_id = 900
        eos_id = 901
        pad_id = 902

        class _FakeTokenizer:
            eos_token = "<|im_end|>"
            pad_token_id = pad_id
            eos_token_id = eos_id

            def convert_tokens_to_ids(self, tok: str) -> int:
                return audio_pad_id if tok == "<|audio_pad|>" else -1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == "<|im_end|>":
                    return [eos_id]
                if "<|audio_pad|>" in text:
                    return [10, audio_pad_id, 11]
                if text.startswith("language "):
                    return [20, 21]
                # Simulate BPE fertility varying per word (hybrids produce 3 tokens, others 2).
                stripped = text.strip()
                if "-" in stripped:
                    return [301, 302, 303]
                return [401, 402]

        mel_frame_counts = [100, 0]  # Sample 0 -> 13 audio tokens; Sample 1 -> 0 audio tokens!

        class _FakeFeatureExtractor:
            def __call__(
                self,
                waveforms: list[Any],
                *,
                sampling_rate: int,
                padding: bool,
                return_attention_mask: bool,
                return_tensors: str,
            ) -> dict[str, Any]:
                assert sampling_rate == 16_000
                assert padding is True
                assert return_attention_mask is True
                assert return_tensors == "pt"
                max_m = max(mel_frame_counts)
                masks = [[1] * m + [0] * (max_m - m) for m in mel_frame_counts]
                return {
                    "input_features": _FakeTensor([[0.0] * max_m for _ in waveforms], "float32"),
                    "attention_mask": _FakeTensor(masks, "long"),
                }

        class _FakeProcessor:
            tokenizer = _FakeTokenizer()
            feature_extractor = _FakeFeatureExtractor()

            def apply_chat_template(
                self,
                messages: list[dict[str, Any]],
                add_generation_prompt: bool,
                tokenize: bool,
            ) -> str:
                return "<|im_start|><|audio_pad|><|im_end|>"

        class _FakeSoundFileHandle:
            samplerate = 16_000

            def __init__(self, path: str, mode: str = "r") -> None:
                self._frames = 1600

            def __enter__(self) -> _FakeSoundFileHandle:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __len__(self) -> int:
                return self._frames

            def seek(self, _pos: int) -> None:
                return None

            def read(
                self, frames: int, dtype: str = "float32", always_2d: bool = True
            ) -> _FakeArray:
                return _FakeArray([[0.1] for _ in range(min(frames, self._frames))])

        fake_sf = types.SimpleNamespace(SoundFile=_FakeSoundFileHandle)
        worker_state: dict[str, Any] = {"info": None}
        fake_data = types.SimpleNamespace(get_worker_info=lambda: worker_state["info"])

        def fake_lazy(name: str) -> Any:
            mapping: dict[str, Any] = {
                "torch": _FakeTorch,
                "torch.utils.data": fake_data,
                "numpy": _FakeNumpy,
                "soundfile": fake_sf,
            }
            return mapping[name]

        monkeypatch.setattr(trainer_mod, "_lazy_import", fake_lazy)

        (tmp_path / "a.wav").write_bytes(b"RIFF")
        (tmp_path / "b.wav").write_bytes(b"RIFF")

        cfg = _make_cfg(tmp_path, switch_boundary_lambda=2.0, intra_word_hybrid_lambda=3.0)
        collator = _Qwen3ASRCollator(
            processor=_FakeProcessor(),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=False,
            seed=42,
        )

        entries = [
            _make_entry(
                "s0",
                audio_path="a.wav",
                text="Біз   Kubernetes-те   deploy   жасаймыз",
                language="cs",
            ),
            _make_entry("s1", audio_path="b.wav", text="Сәлем", language="kk"),
        ]
        batch = collator(entries)

        input_ids = batch["input_ids"].tolist()
        attn_mask = batch["attention_mask"].tolist()
        labels = batch["labels"].tolist()
        weights = batch["token_weights"].tolist()

        # Sample 0: prefix [10] + 13*[900] + [11] (len 15)
        #           header [20, 21] (len 2, weight 1.0 each)
        #           transcript: Біз(2,0.5) + Kubernetes-те(3,1.0) + deploy(2,1.0) + жасаймыз(2,1.0)
        #           eos [901] (len 1, weight 1.0) -> total = 27
        expected_ids_0 = (
            [10]
            + [audio_pad_id] * 13
            + [11]
            + [20, 21]
            + [401, 402, 301, 302, 303, 401, 402, 401, 402]
            + [eos_id]
        )
        expected_labels_0 = [IGNORE_INDEX] * 15 + expected_ids_0[15:]
        expected_weights_0 = (
            [0.0] * 15 + [1.0, 1.0] + [0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] + [1.0]
        )
        assert input_ids[0] == expected_ids_0
        assert attn_mask[0] == [1] * 27
        assert labels[0] == expected_labels_0
        assert weights[0] == pytest.approx(expected_weights_0)

        # Sample 1: audio_tokens == 0 -> prefix [10, 11] (len 2!), header [20, 21] (len 2),
        #           transcript [401, 402] (len 2, weight 0.5 each), eos [901] (len 1, weight 1.0)
        #           real_len = 7, right-padded by 20 tokens!
        real_ids_1 = [10, 11, 20, 21, 401, 402, eos_id]
        pad_len_1 = 27 - len(real_ids_1)
        assert input_ids[1] == real_ids_1 + [pad_id] * pad_len_1
        assert attn_mask[1] == [1] * 7 + [0] * pad_len_1
        assert labels[1] == [IGNORE_INDEX] * 2 + real_ids_1[2:] + [IGNORE_INDEX] * pad_len_1
        assert weights[1] == pytest.approx([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 1.0] + [0.0] * pad_len_1)

        # Verify per-worker RNG reseeding yields distinct RNG streams per DataLoader worker.
        worker_state["info"] = types.SimpleNamespace(id=0, seed=1001)
        collator._ensure_worker_rng()
        draw_w0 = collator._rng.random()

        worker_state["info"] = types.SimpleNamespace(id=1, seed=2002)
        collator._ensure_worker_rng()
        draw_w1 = collator._rng.random()
        assert draw_w0 != draw_w1


class TestOptimizerParamGroups:
    def test_differential_lr_scale_decay_split_and_frozen_audio_tower(self, tmp_path: Path) -> None:
        class _FakeParam:
            def __init__(self, ndim: int, requires_grad: bool = True) -> None:
                self.ndim = ndim
                self.requires_grad = requires_grad

        class _FakeThinker:
            def __init__(self, params: list[tuple[str, _FakeParam]]) -> None:
                self._params = params

            def named_parameters(self) -> list[tuple[str, _FakeParam]]:
                return self._params

        cfg = _make_cfg(
            tmp_path,
            learning_rate=2e-4,
            audio_tower_lr_scale=0.25,
            weight_decay=0.01,
        )
        p_aud_w = _FakeParam(ndim=2)
        p_aud_b = _FakeParam(ndim=1)
        p_aud_ln = _FakeParam(ndim=2)
        p_llm_w = _FakeParam(ndim=2)
        p_llm_b = _FakeParam(ndim=1)
        p_frozen = _FakeParam(ndim=2, requires_grad=False)

        thinker = _FakeThinker(
            [
                ("audio_tower.conv.weight", p_aud_w),
                ("audio_tower.conv.bias", p_aud_b),
                ("audio_tower.layer_norm.weight", p_aud_ln),
                ("model.layers.0.q_proj.weight", p_llm_w),
                ("model.layers.0.q_proj.bias", p_llm_b),
                ("audio_tower.frozen.weight", p_frozen),
            ]
        )

        groups = _build_optimizer_param_groups(thinker, cfg)
        assert len(groups) == 4
        by_key = {(g["lr_scale"], g["weight_decay"]): g for g in groups}

        assert by_key[(0.25, 0.01)]["params"] == [p_aud_w]
        assert math.isclose(by_key[(0.25, 0.01)]["lr"], 5e-5, rel_tol=1e-9)
        assert by_key[(0.25, 0.0)]["params"] == [p_aud_b, p_aud_ln]
        assert math.isclose(by_key[(0.25, 0.0)]["lr"], 5e-5, rel_tol=1e-9)
        assert by_key[(1.0, 0.01)]["params"] == [p_llm_w]
        assert math.isclose(by_key[(1.0, 0.01)]["lr"], 2e-4, rel_tol=1e-9)
        assert by_key[(1.0, 0.0)]["params"] == [p_llm_b]
        assert math.isclose(by_key[(1.0, 0.0)]["lr"], 2e-4, rel_tol=1e-9)


class TestAudioLoadingAndAugmentations:
    def test_nan_inf_sanitization_and_invalid_sr_guard(self, tmp_path: Path) -> None:
        (tmp_path / "dirty.wav").write_bytes(b"RIFF")
        entry = _make_entry("dirty", audio_path="dirty.wav", duration_s=0.02)

        class _DirtySFHandle:
            samplerate = 8_000

            def __init__(self, path: str, mode: str = "r") -> None:
                self._samples = [
                    [float("nan"), 0.5],
                    [float("inf"), -0.5],
                    [float("-inf"), 0.25],
                    [0.2, 0.4],
                ] * 40  # 160 frames at 8 kHz -> 320 frames at 16 kHz

            def __enter__(self) -> _DirtySFHandle:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __len__(self) -> int:
                return len(self._samples)

            def seek(self, _pos: int) -> None:
                return None

            def read(
                self, frames: int, dtype: str = "float32", always_2d: bool = True
            ) -> _FakeArray:
                return _FakeArray(self._samples[:frames])

        sf_mod = types.SimpleNamespace(SoundFile=_DirtySFHandle)
        wav = _load_audio_segment(
            entry,
            audio_root=tmp_path,
            np_mod=_FakeNumpy,
            sf_mod=sf_mod,
        )
        assert len(wav) == 320
        assert all(math.isfinite(x) for x in wav.tolist())

        # Zero / negative sample rate must fail closed.
        class _ZeroSRHandle(_DirtySFHandle):
            samplerate = 0

        with pytest.raises(ValueError, match="Invalid audio sample rate"):
            _load_audio_segment(
                entry,
                audio_root=tmp_path,
                np_mod=_FakeNumpy,
                sf_mod=types.SimpleNamespace(SoundFile=_ZeroSRHandle),
            )

    def test_short_clip_telephony_preserves_length_without_inflating(self, tmp_path: Path) -> None:
        # 160 samples = 10ms at 16 kHz. Downsampling to 8 kHz yields 80 samples (NOT 160),
        # and upsampling back to 16 kHz preserves exact 160-sample duration.
        short_wav = _FakeArray([0.1 * math.sin(i) for i in range(160)])
        down = _resample_waveform_linear(short_wav, 16_000, 8_000, _FakeNumpy)
        assert len(down) == 80

        cfg = _make_cfg(
            tmp_path,
            speed_perturb_prob=0.0,
            telephony_bandlimit_prob=1.0,
        )
        rng = random.Random(1)  # noqa: S311
        out = _apply_waveform_augmentations(short_wav, cfg, rng, _FakeNumpy)
        assert len(out) == 160

    def test_speed_perturb_respects_30s_and_max_audio_duration_cap(self, tmp_path: Path) -> None:
        # 28.0s clip at 16 kHz = 448_000 samples. With max_audio_duration_s=28.0 and factors=(0.9,),
        # factor 0.9 would stretch to ~31.1s (> 28.0s and > 30.0s), so it MUST be filtered out!
        cfg = _make_cfg(
            tmp_path,
            max_audio_duration_s=28.0,
            speed_perturb_factors=(0.9,),
            speed_perturb_prob=1.0,
        )
        clip_28s = _FakeArray([0.0] * (28 * 16_000))
        rng = random.Random(0)  # noqa: S311
        out = _apply_waveform_augmentations(clip_28s, cfg, rng, _FakeNumpy)
        assert len(out) == 28 * 16_000

        # With max_audio_duration_s=35.0, hard 30.0s cap still blocks stretching 29s by 0.9.
        cfg_35 = _make_cfg(
            tmp_path,
            max_audio_duration_s=35.0,
            speed_perturb_factors=(0.9, 1.1),
            speed_perturb_prob=1.0,
        )
        clip_29s = _FakeArray([0.0] * (29 * 16_000))
        rng_35 = random.Random(0)  # noqa: S311
        out_35 = _apply_waveform_augmentations(clip_29s, cfg_35, rng_35, _FakeNumpy)
        assert len(out_35) <= 30 * 16_000


class TestCheckpointSaveLoRAAndUseCache:
    def test_save_restores_use_cache_during_export_and_persists_lora_plus_audio_tower(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        saved_events: list[tuple[str, Any]] = []

        class _FakeTensorWeight:
            def __init__(self, requires_grad: bool) -> None:
                self.requires_grad = requires_grad

            def detach(self) -> _FakeTensorWeight:
                return self

            def cpu(self) -> _FakeTensorWeight:
                return self

            def contiguous(self) -> _FakeTensorWeight:
                return self

        class _FakeCfg:
            def __init__(self, *, include_langs: bool = False) -> None:
                self.use_cache = False
                if include_langs:
                    self.support_languages = ["English", "Russian"]

            def save_pretrained(self, path: str) -> None:
                saved_events.append(
                    ("config", (path, self.use_cache, list(getattr(self, "support_languages", []))))
                )

        class _FakeAudioTower:
            def __init__(self, trainable: bool) -> None:
                self._w = _FakeTensorWeight(requires_grad=trainable)

            def parameters(self) -> list[_FakeTensorWeight]:
                return [self._w]

            def state_dict(self) -> dict[str, _FakeTensorWeight]:
                return {"conv.weight": self._w}

        class _FakeLoRAModel:
            def save_pretrained(self, path: str, safe_serialization: bool = True) -> None:
                saved_events.append(("lora_adapter", (path, safe_serialization)))

        class _FakeProcessor:
            def save_pretrained(self, path: str) -> None:
                saved_events.append(("processor", path))

        def _make_fake_model(*, audio_trainable: bool) -> Any:
            outer_cfg = _FakeCfg(include_langs=True)
            thinker_cfg = _FakeCfg()
            text_cfg = _FakeCfg()
            thinker_cfg.text_config = text_cfg  # type: ignore[attr-defined]
            thinker = types.SimpleNamespace(
                config=thinker_cfg,
                model=_FakeLoRAModel(),
                audio_tower=_FakeAudioTower(trainable=audio_trainable),
            )
            model = types.SimpleNamespace(config=outer_cfg, thinker=thinker)

            def _save_full(path: str, safe_serialization: bool = True) -> None:
                saved_events.append(
                    (
                        "full_model",
                        (
                            path,
                            safe_serialization,
                            outer_cfg.use_cache,
                            thinker_cfg.use_cache,
                            text_cfg.use_cache,
                        ),
                    )
                )

            model.save_pretrained = _save_full
            return model

        fake_st = types.SimpleNamespace(
            save_file=lambda state, path: saved_events.append(
                ("audio_tower_safetensors", (list(state.keys()), path))
            )
        )
        monkeypatch.setattr(
            trainer_mod,
            "_lazy_import",
            lambda name: fake_st if name == "safetensors.torch" else None,
        )

        # 1. Full FT: verifies use_cache=True during save, rolled back to False after.
        full_model = _make_fake_model(audio_trainable=True)
        _save_qwen3_asr_checkpoint(
            full_model, _FakeProcessor(), tmp_path / "full_ckpt", use_lora=False
        )
        assert ("full_model", (str(tmp_path / "full_ckpt"), True, True, True, True)) in saved_events
        assert full_model.config.use_cache is False
        assert full_model.thinker.config.use_cache is False
        assert full_model.thinker.config.text_config.use_cache is False
        assert "Kazakh" in full_model.config.support_languages

        # 2. LoRA with trainable audio_tower: saves config, lora_adapter, audio_tower.safetensors.
        saved_events.clear()
        lora_model = _make_fake_model(audio_trainable=True)
        _save_qwen3_asr_checkpoint(
            lora_model, _FakeProcessor(), tmp_path / "lora_ckpt", use_lora=True
        )
        event_names = [e[0] for e in saved_events]
        assert event_names == ["config", "lora_adapter", "audio_tower_safetensors", "processor"]
        assert saved_events[0][1][1] is True  # use_cache=True in saved config
        assert "Kazakh" in saved_events[0][1][2]
        assert lora_model.config.use_cache is False

        # 3. LoRA with frozen audio_tower: skips audio_tower.safetensors.
        saved_events.clear()
        frozen_lora = _make_fake_model(audio_trainable=False)
        _save_qwen3_asr_checkpoint(
            frozen_lora, _FakeProcessor(), tmp_path / "lora_frozen", use_lora=True
        )
        assert [e[0] for e in saved_events] == ["config", "lora_adapter", "processor"]


class TestAudioTowerAttentionAndGenerationSanitization:
    def test_audio_attn_implementation_defaults_and_accepts_valid_values(
        self, tmp_path: Path
    ) -> None:
        cfg_default = _make_cfg(tmp_path)
        assert cfg_default.audio_attn_implementation == "eager"
        assert cfg_default.attn_implementation == "sdpa"

        for impl in ("eager", "sdpa", "flash_attention_2"):
            cfg = _make_cfg(tmp_path, audio_attn_implementation=impl)
            assert cfg.audio_attn_implementation == impl

    def test_configure_audio_tower_attention_updates_audio_only_and_deduplicates(self) -> None:
        shared_audio_cfg = types.SimpleNamespace(_attn_implementation="sdpa")
        distinct_attn_cfg = types.SimpleNamespace(_attn_implementation="sdpa")
        unrelated_cfg = types.SimpleNamespace(hidden_size=1280)
        llm_cfg = types.SimpleNamespace(_attn_implementation="sdpa")

        layer_shared = types.SimpleNamespace(config=shared_audio_cfg)
        layer_distinct = types.SimpleNamespace(config=distinct_attn_cfg)
        layer_unrelated = types.SimpleNamespace(config=unrelated_cfg)
        layer_no_cfg = types.SimpleNamespace()

        class _FakeAudioTower:
            def __init__(self) -> None:
                self.config = shared_audio_cfg

            def modules(self) -> list[Any]:
                return [self, layer_shared, layer_distinct, layer_unrelated, layer_no_cfg]

        thinker = types.SimpleNamespace(
            audio_tower=_FakeAudioTower(),
            model=types.SimpleNamespace(config=llm_cfg),
        )

        updated_count = _configure_audio_tower_attention(thinker, "eager")
        assert updated_count == 2
        assert shared_audio_cfg._attn_implementation == "eager"
        assert distinct_attn_cfg._attn_implementation == "eager"
        assert not hasattr(unrelated_cfg, "_attn_implementation")
        # Critical invariant: LLM decoder stays on fast SDPA!
        assert llm_cfg._attn_implementation == "sdpa"

    def test_configure_audio_tower_attention_handles_missing_tower_and_invalid_impl(self) -> None:
        assert _configure_audio_tower_attention(types.SimpleNamespace(), "eager") == 0
        assert (
            _configure_audio_tower_attention(types.SimpleNamespace(audio_tower=None), "eager") == 0
        )
        with pytest.raises(ValueError, match="audio_attn_implementation"):
            _configure_audio_tower_attention(
                types.SimpleNamespace(),
                "invalid",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("alias_target", ["thinker_config", "text_config", "llm_model_config"])
    def test_configure_audio_tower_attention_raises_on_root_config_aliasing(
        self, alias_target: str
    ) -> None:
        text_cfg = types.SimpleNamespace(_attn_implementation="sdpa")
        thinker_cfg = types.SimpleNamespace(_attn_implementation="sdpa", text_config=text_cfg)
        llm_cfg = types.SimpleNamespace(_attn_implementation="sdpa")

        aliased_cfg = {
            "thinker_config": thinker_cfg,
            "text_config": text_cfg,
            "llm_model_config": llm_cfg,
        }[alias_target]

        thinker = types.SimpleNamespace(
            config=thinker_cfg,
            model=types.SimpleNamespace(config=llm_cfg),
            audio_tower=types.SimpleNamespace(config=aliased_cfg),
        )
        with pytest.raises(RuntimeError, match="aliases a protected"):
            _configure_audio_tower_attention(thinker, "eager")
        assert aliased_cfg._attn_implementation == "sdpa"

    def test_configure_audio_tower_attention_skips_aliased_submodule_configs(self) -> None:
        audio_cfg = types.SimpleNamespace(_attn_implementation="sdpa")
        text_cfg = types.SimpleNamespace(_attn_implementation="sdpa")
        thinker_cfg = types.SimpleNamespace(_attn_implementation="sdpa", text_config=text_cfg)
        llm_cfg = types.SimpleNamespace(_attn_implementation="sdpa")

        class _FakeAudioTower:
            def __init__(self) -> None:
                self.config = audio_cfg

            def modules(self) -> list[Any]:
                return [
                    self,
                    types.SimpleNamespace(config=thinker_cfg),
                    types.SimpleNamespace(config=text_cfg),
                    types.SimpleNamespace(config=llm_cfg),
                ]

        thinker = types.SimpleNamespace(
            config=thinker_cfg,
            model=types.SimpleNamespace(config=llm_cfg),
            audio_tower=_FakeAudioTower(),
        )
        updated = _configure_audio_tower_attention(thinker, "eager")
        assert updated == 1
        assert audio_cfg._attn_implementation == "eager"
        assert thinker_cfg._attn_implementation == "sdpa"
        assert text_cfg._attn_implementation == "sdpa"
        assert llm_cfg._attn_implementation == "sdpa"

    def test_sanitize_generation_configs_clears_sampling_only_when_greedy(self) -> None:
        greedy_outer = types.SimpleNamespace(
            do_sample=False, temperature=0.7, top_p=0.9, top_k=50, max_new_tokens=256
        )
        greedy_thinker = types.SimpleNamespace(
            do_sample=False, temperature=0.8, top_p=0.95, top_k=40
        )
        model_greedy = types.SimpleNamespace(
            generation_config=greedy_outer,
            thinker=types.SimpleNamespace(generation_config=greedy_thinker),
        )
        _sanitize_generation_configs(model_greedy)
        assert greedy_outer.temperature is None
        assert greedy_outer.top_p is None
        assert greedy_outer.top_k is None
        assert greedy_outer.max_new_tokens == 256
        assert greedy_thinker.temperature is None
        assert greedy_thinker.top_p is None
        assert greedy_thinker.top_k is None

        sampling_outer = types.SimpleNamespace(do_sample=True, temperature=0.7, top_p=0.9, top_k=50)
        sampling_thinker = types.SimpleNamespace(
            do_sample=True, temperature=0.6, top_p=0.85, top_k=20
        )
        model_sampling = types.SimpleNamespace(
            generation_config=sampling_outer,
            thinker=types.SimpleNamespace(generation_config=sampling_thinker),
        )
        _sanitize_generation_configs(model_sampling)
        assert sampling_outer.temperature == 0.7
        assert sampling_outer.top_p == 0.9
        assert sampling_outer.top_k == 50
        assert sampling_thinker.temperature == 0.6
        assert sampling_thinker.top_p == 0.85
        assert sampling_thinker.top_k == 20

        # None generation configs must not raise.
        _sanitize_generation_configs(types.SimpleNamespace(generation_config=None, thinker=None))


class TestResumeFromAndSkippedStepAccounting:
    def test_resume_from_accepts_valid_path_and_gates_still_block_sanctioned_base_model(
        self, tmp_path: Path
    ) -> None:
        ckpt_dir = tmp_path / "phase1_ckpt"
        ckpt_dir.mkdir()
        train_manifest = tmp_path / "train.jsonl"
        train_manifest.write_text("", encoding="utf-8")

        valid_cfg = _make_cfg(
            tmp_path,
            base_model="Qwen/Qwen3-ASR-1.7B",
            resume_from=ckpt_dir,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        )
        assert valid_cfg.resume_from == ckpt_dir
        validate_training_gates(valid_cfg)

        sanctioned_cfg = _make_cfg(
            tmp_path,
            base_model="ai-sage/GigaAM-Multilingual-v2",
            resume_from=ckpt_dir,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            require_non_sanctioned=True,
        )
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            validate_training_gates(sanctioned_cfg)
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            run_qwen3_asr_training(sanctioned_cfg)

    def test_run_qwen3_asr_training_rejects_missing_resume_dir(self, tmp_path: Path) -> None:
        train_manifest = tmp_path / "train.jsonl"
        train_manifest.write_text("", encoding="utf-8")
        missing_dir = tmp_path / "does_not_exist"
        cfg = _make_cfg(
            tmp_path,
            train_manifest=train_manifest,
            base_model="Qwen/Qwen3-ASR-1.7B",
            resume_from=missing_dir,
        )
        with pytest.raises(FileNotFoundError, match="Resume checkpoint directory not found"):
            run_qwen3_asr_training(cfg)

    def test_training_run_result_skipped_steps_default_and_override(self, tmp_path: Path) -> None:
        base_kwargs: dict[str, Any] = {
            "output_dir": tmp_path / "out",
            "final_checkpoint_dir": tmp_path / "out" / "final",
            "best_checkpoint_dir": None,
            "global_steps": 100,
            "epochs_completed": 1,
            "train_samples": 1000,
            "val_samples": 100,
            "final_train_loss": 0.42,
            "best_val_loss": 0.45,
            "world_size": 8,
            "metrics_path": tmp_path / "out" / "train_metrics.jsonl",
        }
        res_default = TrainingRunResult(**base_kwargs)
        assert res_default.skipped_steps == 0

        res_custom = TrainingRunResult(**base_kwargs, skipped_steps=7)
        assert res_custom.skipped_steps == 7

    def test_diagnose_non_finite_grads_distinguishes_audio_tower_and_llm(self) -> None:
        class _FakeBoolScalar:
            def __init__(self, val: bool) -> None:
                self._val = val

            def all(self) -> _FakeBoolScalar:
                return self

            def item(self) -> bool:
                return self._val

        class _FakeGradTorch:
            @staticmethod
            def isfinite(grad: list[float]) -> _FakeBoolScalar:
                return _FakeBoolScalar(all(math.isfinite(x) for x in grad))

        class _FakeParam:
            def __init__(self, grad: list[float] | None) -> None:
                self.grad = grad

        class _FakeThinker:
            def __init__(self, params: list[tuple[str, _FakeParam]]) -> None:
                self._params = params

            def named_parameters(self) -> list[tuple[str, _FakeParam]]:
                return self._params

        thinker_bad = _FakeThinker(
            [
                ("audio_tower.layers.0.self_attn.q_proj.weight", _FakeParam([float("nan"), 1.0])),
                ("audio_tower.layers.0.self_attn.k_proj.weight", _FakeParam([float("inf")])),
                ("model.layers.0.self_attn.q_proj.weight", _FakeParam([1.0, float("-inf")])),
                ("model.layers.1.mlp.down_proj.weight", _FakeParam([0.1, 0.2])),
                ("audio_tower.frozen.weight", _FakeParam(None)),
            ]
        )
        diag_bad = _diagnose_non_finite_grads(thinker_bad, _FakeGradTorch)
        assert "audio_tower_bad=2" in diag_bad
        assert "llm_bad=1" in diag_bad
        assert "first_bad=audio_tower.layers.0.self_attn.q_proj.weight" in diag_bad

        thinker_clean = _FakeThinker(
            [
                ("audio_tower.layers.0.weight", _FakeParam([0.5, -0.5])),
                ("model.layers.0.weight", _FakeParam([0.1])),
            ]
        )
        assert _diagnose_non_finite_grads(thinker_clean, _FakeGradTorch) == (
            "local_non_finite_grads=none(remote_rank_or_loss)"
        )

    def test_diagnose_non_finite_grads_crash_proof_on_meta_empty_sparse_tied_and_bad_grads(
        self,
    ) -> None:
        class _FakeBoolScalar:
            def __init__(self, val: bool) -> None:
                self._val = val

            def all(self) -> _FakeBoolScalar:
                return self

            def item(self) -> bool:
                return self._val

        class _FakeGradTensor:
            def __init__(
                self,
                vals: list[float],
                *,
                is_meta: bool = False,
                is_sparse: bool = False,
            ) -> None:
                self._vals = vals
                self.is_meta = is_meta
                self.is_sparse = is_sparse

            def numel(self) -> int:
                return len(self._vals)

            def coalesce(self) -> _FakeGradTensor:
                return self

            def values(self) -> _FakeGradTensor:
                return _FakeGradTensor(self._vals, is_meta=False, is_sparse=False)

        class _FakeSparseEmptyValues:
            is_meta = False
            is_sparse = True

            def numel(self) -> int:
                return 16  # dense shape non-empty, but 0 nnz values

            def coalesce(self) -> _FakeSparseEmptyValues:
                return self

            def values(self) -> _FakeGradTensor:
                return _FakeGradTensor([])

        class _FakeStrictTorch:
            @staticmethod
            def isfinite(grad: Any) -> _FakeBoolScalar:
                if not isinstance(grad, _FakeGradTensor):
                    raise TypeError(f"Expected tensor, got {type(grad).__name__}")
                if grad.is_meta:
                    raise RuntimeError("isfinite unsupported on meta tensor")
                if grad.is_sparse:
                    raise RuntimeError("isfinite unsupported on sparse tensor")
                return _FakeBoolScalar(all(math.isfinite(x) for x in grad._vals))

        class _FakeParam:
            def __init__(self, grad: Any) -> None:
                self.grad = grad

        class _FakeThinker:
            def __init__(self, params: list[tuple[str, _FakeParam]]) -> None:
                self._params = params

            def named_parameters(self) -> list[tuple[str, _FakeParam]]:
                return self._params

        tied_bad_param = _FakeParam(_FakeGradTensor([float("nan"), 1.0]))
        meta_param = _FakeParam(_FakeGradTensor([float("nan")], is_meta=True))
        empty_param = _FakeParam(_FakeGradTensor([]))
        sparse_bad_param = _FakeParam(_FakeGradTensor([1.0, float("inf")], is_sparse=True))
        sparse_empty_param = _FakeParam(_FakeSparseEmptyValues())
        non_tensor_param = _FakeParam("not-a-tensor-grad")

        thinker = _FakeThinker(
            [
                ("audio_tower.shared.weight", tied_bad_param),
                ("audio_tower.shared_alias.weight", tied_bad_param),  # duplicate id(param)
                ("audio_tower.meta.weight", meta_param),
                ("audio_tower.empty.weight", empty_param),
                ("model.embed_tokens.weight", sparse_bad_param),
                ("model.sparse_empty.weight", sparse_empty_param),
                ("model.weird.weight", non_tensor_param),
            ]
        )

        diag = _diagnose_non_finite_grads(thinker, _FakeStrictTorch)
        assert "audio_tower_bad=1" in diag
        assert "llm_bad=1" in diag
        assert "first_bad=audio_tower.shared.weight" in diag
        assert "uninspectable=1" in diag

        thinker_only_uninspectable = _FakeThinker([("model.weird.weight", _FakeParam(object()))])
        assert _diagnose_non_finite_grads(thinker_only_uninspectable, _FakeStrictTorch) == (
            "local_non_finite_grads=none(remote_rank_or_loss), uninspectable=1"
        )

    def test_clip_grad_norm_safe_uses_error_if_nonfinite_and_preserves_unpoisoned_grads(
        self,
    ) -> None:
        calls: list[tuple[float, bool]] = []

        class _FakeParam:
            def __init__(self, grad: list[float]) -> None:
                self.grad = list(grad)

        p_bad = _FakeParam([float("nan"), 1.0])
        p_good = _FakeParam([0.5, -0.25])

        def _fake_clip_nonfinite(
            params: Any, max_norm: float, *, error_if_nonfinite: bool = False
        ) -> _FakeScalar:
            calls.append((max_norm, error_if_nonfinite))
            if error_if_nonfinite:
                raise RuntimeError(
                    "The total norm of order 2.0 for gradients from `parameters` is non-finite, "
                    "so it cannot be clipped."
                )
            # Without error_if_nonfinite=True, PyTorch poisons healthy grads with NaN in-place!
            for p in params:
                p.grad = [float("nan")] * len(p.grad)
            return _FakeScalar(float("nan"))

        fake_torch_nf = types.SimpleNamespace(
            nn=types.SimpleNamespace(
                utils=types.SimpleNamespace(clip_grad_norm_=_fake_clip_nonfinite)
            )
        )
        grad_norm = _clip_grad_norm_safe([p_bad, p_good], 1.0, torch_mod=fake_torch_nf)
        assert math.isnan(grad_norm)
        assert calls == [(1.0, True)]
        # Healthy parameter gradient remained completely unpoisoned!
        assert p_good.grad == [0.5, -0.25]

        # Finite case returns exact float norm.
        fake_torch_ok = types.SimpleNamespace(
            nn=types.SimpleNamespace(
                utils=types.SimpleNamespace(
                    clip_grad_norm_=lambda _p, _m, *, error_if_nonfinite=False: _FakeScalar(0.75)
                )
            )
        )
        assert _clip_grad_norm_safe([p_good], 1.0, torch_mod=fake_torch_ok) == 0.75

        # Unrelated RuntimeError (e.g. CUDA OOM) must NOT be swallowed.
        def _fake_clip_oom(
            _params: Any, _max_norm: float, *, error_if_nonfinite: bool = False
        ) -> _FakeScalar:
            raise RuntimeError("CUDA out of memory")

        fake_torch_oom = types.SimpleNamespace(
            nn=types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=_fake_clip_oom))
        )
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            _clip_grad_norm_safe([p_good], 1.0, torch_mod=fake_torch_oom)

    @pytest.mark.parametrize(
        "weight_filename",
        [
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
            "model-00001-of-00002.safetensors",
            "pytorch_model-00001-of-00002.bin",
        ],
    )
    def test_validate_resume_checkpoint_dir_accepts_full_weight_layouts(
        self, tmp_path: Path, weight_filename: str
    ) -> None:
        ckpt = tmp_path / "full_ckpt"
        ckpt.mkdir()
        (ckpt / "config.json").write_text("{}", encoding="utf-8")
        (ckpt / weight_filename).write_bytes(b"weights")

        resolved = _validate_resume_checkpoint_dir(ckpt)
        assert resolved == ckpt.resolve(strict=True)

    def test_validate_resume_checkpoint_dir_rejects_symlinks_empty_and_lora_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Missing directory -> FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Resume checkpoint directory not found"):
            _validate_resume_checkpoint_dir(tmp_path / "missing")

        # 2. Regular file -> FileNotFoundError
        not_a_dir = tmp_path / "weights.safetensors"
        not_a_dir.write_bytes(b"x")
        with pytest.raises(FileNotFoundError, match="Resume checkpoint directory not found"):
            _validate_resume_checkpoint_dir(not_a_dir)

        # 3. Empty directory -> ValueError (missing config.json)
        empty_dir = tmp_path / "empty_ckpt"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="config.json"):
            _validate_resume_checkpoint_dir(empty_dir)

        # 4. config.json without weights -> ValueError (missing full model weights)
        no_weights_dir = tmp_path / "no_weights"
        no_weights_dir.mkdir()
        (no_weights_dir / "config.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="missing full model weights"):
            _validate_resume_checkpoint_dir(no_weights_dir)

        # 5. Outer LoRA checkpoint dir with lora_adapter/ subdir -> actionable ValueError
        lora_outer = tmp_path / "lora_outer"
        (lora_outer / "lora_adapter").mkdir(parents=True)
        (lora_outer / "config.json").write_text("{}", encoding="utf-8")
        (lora_outer / "lora_adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="LoRA-only adapter checkpoint"):
            _validate_resume_checkpoint_dir(lora_outer)

        # 6. Direct lora_adapter/ dir with adapter_config.json -> actionable ValueError
        with pytest.raises(ValueError, match="LoRA-only adapter checkpoint"):
            _validate_resume_checkpoint_dir(lora_outer / "lora_adapter")

        # 7. Symlink -> ValueError (tested deterministically via monkeypatch across OSes)
        valid_dir = tmp_path / "valid_ckpt"
        valid_dir.mkdir()
        (valid_dir / "config.json").write_text("{}", encoding="utf-8")
        (valid_dir / "model.safetensors").write_bytes(b"ok")
        orig_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda p: True if p == valid_dir else orig_is_symlink(p),
        )
        with pytest.raises(ValueError, match="must not be a symlink"):
            _validate_resume_checkpoint_dir(valid_dir)

    def test_sanctioned_base_model_blocked_strictly_before_resume_dir_validation(
        self, tmp_path: Path
    ) -> None:
        # Even when resume_from points to an invalid/empty dir, Clean-Room/sanctions
        # gates MUST fire first (TrainingGateError, not ValueError/FileNotFoundError).
        empty_dir = tmp_path / "empty_ckpt"
        empty_dir.mkdir()
        cfg = _make_cfg(
            tmp_path,
            base_model="ai-sage/GigaAM-Multilingual-v2",
            resume_from=empty_dir,
            policy_mode=PolicyMode.COMMERCIAL_CLEAN,
            require_non_sanctioned=True,
        )
        with pytest.raises(TrainingGateError, match="SANCTIONS_VENDOR_RISK"):
            run_qwen3_asr_training(cfg)

    def test_has_processor_files_and_resume_load_processor_fallback_and_zero_update_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        weights_only = tmp_path / "weights_only_ckpt"
        weights_only.mkdir()
        (weights_only / "config.json").write_text("{}", encoding="utf-8")
        (weights_only / "model.safetensors").write_bytes(b"w")
        assert _has_processor_files(weights_only) is False

        with_proc = tmp_path / "with_proc_ckpt"
        with_proc.mkdir()
        (with_proc / "config.json").write_text("{}", encoding="utf-8")
        (with_proc / "model.safetensors").write_bytes(b"w")
        (with_proc / "preprocessor_config.json").write_text("{}", encoding="utf-8")
        (with_proc / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        assert _has_processor_files(with_proc) is True

        # Verify end-to-end loading kwargs (local_files_only=True, processor fallback,
        # and a warning when audio_tower has 0 updated configs).
        audio_file = tmp_path / "clip.wav"
        audio_file.write_bytes(b"RIFF")
        manifest = tmp_path / "train.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "id": "u1",
                    "audio_path": "clip.wav",
                    "duration_s": 2.0,
                    "text": "Сәлем",
                    "language": "kk",
                    "dataset": "issai/Kazakh_Speech_Corpus_2",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        class _StopAfterConfig(RuntimeError):
            pass

        def _run_load_probe(resume_dir: Path) -> tuple[list[Any], list[Any]]:
            proc_calls: list[Any] = []
            model_calls: list[Any] = []

            class _FakeTokenizer:
                pad_token_id = 0
                eos_token = "<|im_end|>"
                padding_side = "right"

            class _FakeAutoProcessor:
                @staticmethod
                def from_pretrained(src: str, **kwargs: Any) -> Any:
                    proc_calls.append((src, kwargs))
                    return types.SimpleNamespace(tokenizer=_FakeTokenizer())

            class _FakeAutoModel:
                @staticmethod
                def from_pretrained(src: str, **kwargs: Any) -> Any:
                    model_calls.append((src, kwargs))
                    # Missing audio_tower triggers updated_audio_attn == 0 (warning).
                    thinker = types.SimpleNamespace(audio_tower=None)
                    model_obj = types.SimpleNamespace(
                        config=types.SimpleNamespace(support_languages=["Kazakh"]),
                        thinker=thinker,
                    )

                    def _stop_on_to(_device: Any) -> Any:
                        raise _StopAfterConfig("probe complete")

                    model_obj.to = _stop_on_to
                    return model_obj

            fake_torch = types.SimpleNamespace(
                bfloat16="bf16",
                float32="fp32",
                manual_seed=lambda _s: None,
                device=lambda d: types.SimpleNamespace(type=d),
                cuda=types.SimpleNamespace(is_available=lambda: False),
            )
            fake_np = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None))
            fake_transformers = types.SimpleNamespace(
                AutoProcessor=_FakeAutoProcessor,
                AutoModel=_FakeAutoModel,
            )
            fake_mods: dict[str, Any] = {
                "torch": fake_torch,
                "torch.distributed": types.SimpleNamespace(is_initialized=lambda: False),
                "torch.nn.functional": types.SimpleNamespace(),
                "torch.utils.data": types.SimpleNamespace(),
                "numpy": fake_np,
                "transformers": fake_transformers,
                "qwen_asr": types.SimpleNamespace(),
            }
            monkeypatch.setattr(trainer_mod, "_lazy_import", lambda name: fake_mods[name])
            monkeypatch.setenv("RANK", "0")
            monkeypatch.setenv("LOCAL_RANK", "0")
            monkeypatch.setenv("WORLD_SIZE", "1")

            cfg = _make_cfg(
                tmp_path,
                train_manifest=manifest,
                base_model="Qwen/Qwen3-ASR-1.7B",
                resume_from=resume_dir,
                attn_implementation="sdpa",
                audio_attn_implementation="eager",
                gradient_checkpointing=False,
            )
            with pytest.raises(_StopAfterConfig):
                run_qwen3_asr_training(cfg)
            return proc_calls, model_calls

        # Case A: weights-only checkpoint -> processor falls back to base_model with warning,
        # model loads from resolved_resume with local_files_only=True, and warns on 0 updates.
        with caplog.at_level(logging.WARNING, logger=trainer_mod.LOGGER.name):
            proc_calls_a, model_calls_a = _run_load_probe(weights_only)
        assert proc_calls_a == [("Qwen/Qwen3-ASR-1.7B", {})]
        assert model_calls_a == [
            (
                str(weights_only.resolve(strict=True)),
                {"dtype": "fp32", "attn_implementation": "sdpa", "local_files_only": True},
            )
        ]
        assert any("falling back to AutoProcessor" in rec.message for rec in caplog.records)
        assert any(
            "0 audio_tower config objects were updated" in rec.message for rec in caplog.records
        )

        # Case B: checkpoint with processor files -> both processor and model load locally!
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=trainer_mod.LOGGER.name):
            proc_calls_b, model_calls_b = _run_load_probe(with_proc)
        assert proc_calls_b == [(str(with_proc.resolve(strict=True)), {"local_files_only": True})]
        assert model_calls_b == [
            (
                str(with_proc.resolve(strict=True)),
                {"dtype": "fp32", "attn_implementation": "sdpa", "local_files_only": True},
            )
        ]
        assert not any("falling back to AutoProcessor" in rec.message for rec in caplog.records)


class TestRobustnessAugmentWiring:
    def test_collator_applies_waveform_and_spec_augment_only_in_train_and_respects_padding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        audio_pad_id = 900
        eos_id = 901
        pad_id = 902

        class _Fake3DMelTensor:
            def __init__(self, data: Any) -> None:
                self._data = data

            @property
            def shape(self) -> tuple[int, ...]:
                dims: list[int] = []
                cur: Any = self._data
                while isinstance(cur, list):
                    dims.append(len(cur))
                    cur = cur[0] if cur else None
                return tuple(dims)

            def clone(self) -> _Fake3DMelTensor:
                if len(self.shape) == 2:
                    return _Fake3DMelTensor([list(r) for r in self._data])
                return _Fake3DMelTensor([[list(r) for r in s] for s in self._data])

            def tolist(self) -> Any:
                return self.clone()._data

            def __setitem__(self, idx: Any, val: float) -> None:
                if len(idx) == 2:
                    f_sl, t_sl = idx
                    n_mels, total_t = self.shape
                    for fi in range(*f_sl.indices(n_mels)):
                        for ti in range(*t_sl.indices(total_t)):
                            self._data[fi][ti] = float(val)
                elif len(idx) == 3:
                    b_idx, f_sl, t_sl = idx
                    _, n_mels, total_t = self.shape
                    for fi in range(*f_sl.indices(n_mels)):
                        for ti in range(*t_sl.indices(total_t)):
                            self._data[b_idx][fi][ti] = float(val)

        class _FakeTokenizer:
            eos_token = "<|im_end|>"
            pad_token_id = pad_id
            eos_token_id = eos_id

            def convert_tokens_to_ids(self, tok: str) -> int:
                return audio_pad_id if tok == "<|audio_pad|>" else -1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == "<|im_end|>":
                    return [eos_id]
                if "<|audio_pad|>" in text:
                    return [10, audio_pad_id, 11]
                if text.startswith("language "):
                    return [20, 21]
                return [401]

        captured_waveforms: list[list[float]] = []

        def _make_processor(mel_lengths: list[int], *, squeeze_2d: bool = False) -> Any:
            class _FakeFeatureExtractor:
                def __call__(
                    self,
                    waveforms: list[Any],
                    *,
                    sampling_rate: int,
                    padding: bool,
                    return_attention_mask: bool,
                    return_tensors: str,
                ) -> dict[str, Any]:
                    captured_waveforms.clear()
                    captured_waveforms.extend(w.tolist() for w in waveforms)
                    max_t = max(mel_lengths)
                    masks = [[1] * m + [0] * (max_t - m) for m in mel_lengths]
                    if squeeze_2d:
                        assert len(waveforms) == 1
                        m = mel_lengths[0]
                        mel = [[1.0 if t < m else 7.0 for t in range(max_t)] for _ in range(32)]
                    else:
                        mel = [
                            [[1.0 if t < m else 7.0 for t in range(max_t)] for _ in range(32)]
                            for m in mel_lengths
                        ]
                    return {
                        "input_features": _Fake3DMelTensor(mel),
                        "attention_mask": _FakeTensor(masks, "long"),
                    }

            class _FakeProcessor:
                tokenizer = _FakeTokenizer()
                feature_extractor = _FakeFeatureExtractor()

                def apply_chat_template(
                    self,
                    messages: list[dict[str, Any]],
                    add_generation_prompt: bool,
                    tokenize: bool,
                ) -> str:
                    return "<|im_start|><|audio_pad|><|im_end|>"

            return _FakeProcessor()

        raw_signal = [0.4 * math.sin(2.0 * math.pi * 440.0 * i / 16_000.0) for i in range(1600)]

        class _FakeSoundFileHandle:
            samplerate = 16_000

            def __init__(self, path: str, mode: str = "r") -> None:
                self._samples = [[v] for v in raw_signal]

            def __enter__(self) -> _FakeSoundFileHandle:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __len__(self) -> int:
                return len(self._samples)

            def seek(self, _pos: int) -> None:
                return None

            def read(
                self, frames: int, dtype: str = "float32", always_2d: bool = True
            ) -> _FakeArray:
                return _FakeArray(self._samples[:frames])

        fake_sf = types.SimpleNamespace(SoundFile=_FakeSoundFileHandle)
        worker_state: dict[str, Any] = {"info": None}
        fake_data = types.SimpleNamespace(get_worker_info=lambda: worker_state["info"])

        def fake_lazy(name: str) -> Any:
            return {
                "torch": _FakeTorch,
                "torch.utils.data": fake_data,
                "numpy": _FakeNumpy,
                "soundfile": fake_sf,
            }[name]

        monkeypatch.setattr(trainer_mod, "_lazy_import", fake_lazy)
        (tmp_path / "a.wav").write_bytes(b"RIFF")
        (tmp_path / "b.wav").write_bytes(b"RIFF")

        cfg = _make_cfg(
            tmp_path,
            augment_prob=1.0,
            spec_augment_prob=1.0,
            max_audio_duration_s=10.0,
        )
        entries = [
            _make_entry("s0", audio_path="a.wav", duration_s=0.10, text="Сәлем", language="kk"),
            _make_entry("s1", audio_path="b.wav", duration_s=0.10, text="Привет", language="ru"),
        ]

        # 1. Contradictory or invalid split_role must fail closed.
        with pytest.raises(ValueError, match="contradicts"):
            _Qwen3ASRCollator(
                processor=_make_processor([60, 40]),
                cfg=cfg,
                audio_root=tmp_path,
                is_train=True,
                split_role="eval",
                seed=42,
            )
        with pytest.raises(ValueError, match="split_role"):
            _Qwen3ASRCollator(
                processor=_make_processor([60, 40]),
                cfg=cfg,
                audio_root=tmp_path,
                is_train=True,
                split_role="test",  # type: ignore[arg-type]
                seed=42,
            )

        # 2. Eval collator MUST NEVER augment waveforms or mel features even with prob=1.0!
        eval_collator = _Qwen3ASRCollator(
            processor=_make_processor([60, 40]),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=False,
            split_role="eval",
            seed=42,
        )
        eval_batch = eval_collator(entries)
        assert captured_waveforms[0] == pytest.approx(raw_signal)
        assert captured_waveforms[1] == pytest.approx(raw_signal)
        eval_feats = eval_batch["input_features"].tolist()
        assert all(eval_feats[0][f][t] == 1.0 for f in range(32) for t in range(60))
        assert all(eval_feats[1][f][t] == 1.0 for f in range(32) for t in range(40))
        assert all(eval_feats[1][f][t] == 7.0 for f in range(32) for t in range(40, 60))

        # 3. Train collator augments waveforms AND applies SpecAugment within valid frames only!
        train_collator = _Qwen3ASRCollator(
            processor=_make_processor([60, 40]),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=True,
            split_role="train",
            seed=42,
        )
        train_batch = train_collator(entries)
        assert captured_waveforms[0] != raw_signal
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in captured_waveforms[0])
        train_feats = train_batch["input_features"].tolist()
        assert any(train_feats[0][f][t] == 0.0 for f in range(32) for t in range(60))
        assert any(train_feats[1][f][t] == 0.0 for f in range(32) for t in range(40))
        # Padding frames [40, 60) of sample 1 MUST stay 7.0 (untouched)!
        assert all(train_feats[1][f][t] == 7.0 for f in range(32) for t in range(40, 60))

        # Subsequent call (next batch / next epoch) produces diverse augmented waveforms.
        first_wav_snapshot = list(captured_waveforms[0])
        _ = train_collator(entries)
        assert captured_waveforms[0] != first_wav_snapshot

        # 4. 2D mel input_features (single sample) also handled safely within valid frames.
        train_2d = _Qwen3ASRCollator(
            processor=_make_processor([40], squeeze_2d=True),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=True,
            split_role="train",
            seed=99,
        )
        batch_2d = train_2d([entries[0]])
        feats_2d = batch_2d["input_features"].tolist()
        assert any(feats_2d[f][t] == 0.0 for f in range(32) for t in range(40))

        # 5. Rank-safe multi-worker RNG: rank 0 vs rank 1 with identical worker_info.seed diverge!
        worker_state["info"] = types.SimpleNamespace(id=0, seed=5555)
        rank0_collator = _Qwen3ASRCollator(
            processor=_make_processor([60, 40]),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=True,
            split_role="train",
            seed=42,
        )
        rank1_collator = _Qwen3ASRCollator(
            processor=_make_processor([60, 40]),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=True,
            split_role="train",
            seed=43,
        )
        rank0_collator._ensure_worker_rng()
        rank1_collator._ensure_worker_rng()
        assert rank0_collator._rng.random() != rank1_collator._rng.random()

    def test_apply_waveform_augmentations_with_augment_prob_clamps_duration(
        self, tmp_path: Path
    ) -> None:
        cfg = _make_cfg(
            tmp_path,
            augment_prob=1.0,
            min_audio_duration_s=0.05,
            max_audio_duration_s=0.10,
        )
        wav = _FakeArray([0.3 * math.sin(i * 0.1) for i in range(1600)])
        out = _apply_waveform_augmentations(wav, cfg, random.Random(7), _FakeNumpy)  # noqa: S311
        assert 160 <= len(out) <= 1600
        assert all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in out.tolist())

    def test_collator_speed_perturb_resyncs_audio_pad_tokens_with_dynamic_mel_frames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        audio_pad_id = 900
        eos_id = 901
        pad_id = 902
        orig_samples = 16_000  # 1.0s at 16 kHz -> unaugmented mel_frames = 100 -> 13 tokens

        class _Dynamic3DMel:
            def __init__(self, data: list[list[list[float]]]) -> None:
                self._data = data

            @property
            def shape(self) -> tuple[int, ...]:
                return (len(self._data), len(self._data[0]), len(self._data[0][0]))

            def clone(self) -> _Dynamic3DMel:
                return _Dynamic3DMel([[list(r) for r in s] for s in self._data])

            def __setitem__(self, idx: Any, val: float) -> None:
                b_idx, f_sl, t_sl = idx
                _, n_mels, total_t = self.shape
                for fi in range(*f_sl.indices(n_mels)):
                    for ti in range(*t_sl.indices(total_t)):
                        self._data[b_idx][fi][ti] = float(val)

        class _FakeTokenizer:
            eos_token = "<|im_end|>"
            pad_token_id = pad_id
            eos_token_id = eos_id

            def convert_tokens_to_ids(self, tok: str) -> int:
                return audio_pad_id if tok == "<|audio_pad|>" else -1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == "<|im_end|>":
                    return [eos_id]
                if "<|audio_pad|>" in text:
                    return [10, audio_pad_id, 11]
                if text.startswith("language "):
                    return [20, 21]
                return [401]

        seen_lengths: list[int] = []

        class _LengthSensitiveFeatureExtractor:
            def __call__(
                self,
                waveforms: list[Any],
                *,
                sampling_rate: int,
                padding: bool,
                return_attention_mask: bool,
                return_tensors: str,
            ) -> dict[str, Any]:
                seen_lengths.clear()
                mel_counts: list[int] = []
                for wav in waveforms:
                    seen_lengths.append(len(wav))
                    mel_counts.append(max(1, len(wav) // 160))
                max_t = max(mel_counts)
                masks = [[1] * m + [0] * (max_t - m) for m in mel_counts]
                mels = [
                    [[1.0 if t < m else 0.0 for t in range(max_t)] for _ in range(16)]
                    for m in mel_counts
                ]
                return {
                    "input_features": _Dynamic3DMel(mels),
                    "attention_mask": _FakeTensor(masks, "long"),
                }

        class _FakeProcessor:
            tokenizer = _FakeTokenizer()
            feature_extractor = _LengthSensitiveFeatureExtractor()

            def apply_chat_template(
                self,
                messages: list[dict[str, Any]],
                add_generation_prompt: bool,
                tokenize: bool,
            ) -> str:
                return "<|im_start|><|audio_pad|><|im_end|>"

        raw_signal = [
            0.35 * math.sin(2.0 * math.pi * 440.0 * i / 16_000.0) for i in range(orig_samples)
        ]

        class _FakeSoundFileHandle:
            samplerate = 16_000

            def __init__(self, path: str, mode: str = "r") -> None:
                self._samples = [[v] for v in raw_signal]

            def __enter__(self) -> _FakeSoundFileHandle:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __len__(self) -> int:
                return len(self._samples)

            def seek(self, _pos: int) -> None:
                return None

            def read(
                self, frames: int, dtype: str = "float32", always_2d: bool = True
            ) -> _FakeArray:
                return _FakeArray(self._samples[:frames])

        fake_sf = types.SimpleNamespace(SoundFile=_FakeSoundFileHandle)
        fake_data = types.SimpleNamespace(get_worker_info=lambda: None)

        monkeypatch.setattr(
            trainer_mod,
            "_lazy_import",
            lambda name: {
                "torch": _FakeTorch,
                "torch.utils.data": fake_data,
                "numpy": _FakeNumpy,
                "soundfile": fake_sf,
            }[name],
        )

        # Create 6 clips so speed_prob=0.5 guarantees multiple speed-perturbed lengths in one batch.
        entries = []
        for idx in range(6):
            wav_name = f"clip_{idx}.wav"
            (tmp_path / wav_name).write_bytes(b"RIFF")
            entries.append(
                _make_entry(
                    f"u{idx}",
                    audio_path=wav_name,
                    duration_s=1.0,
                    text="Сәлем",
                    language="kk",
                )
            )

        cfg = _make_cfg(
            tmp_path,
            augment_prob=1.0,
            spec_augment_prob=1.0,
            max_audio_duration_s=10.0,
        )
        collator = _Qwen3ASRCollator(
            processor=_FakeProcessor(),
            cfg=cfg,
            audio_root=tmp_path,
            is_train=True,
            split_role="train",
            seed=123,
        )
        batch = collator(entries)

        # Speed perturbation must have altered waveform length for at least one sample.
        assert any(wlen != orig_samples for wlen in seen_lengths)

        # Every sample's <|audio_pad|> token count in input_ids must match the augmented mel_frames!
        input_ids = batch["input_ids"].tolist()
        feat_mask = batch["feature_attention_mask"]
        for b_idx, wlen in enumerate(seen_lengths):
            expected_mel = max(1, wlen // 160)
            actual_mel = int(feat_mask[b_idx].sum().item())
            assert actual_mel == expected_mel
            expected_audio_tokens = compute_qwen3_audio_token_length(expected_mel)
            actual_audio_tokens = sum(1 for tok in input_ids[b_idx] if tok == audio_pad_id)
            assert actual_audio_tokens == expected_audio_tokens


class TestAugmentPreset:
    def test_default_and_robust_telephony_config_validation(self, tmp_path: Path) -> None:
        cfg_default = _make_cfg(tmp_path)
        assert cfg_default.augment_preset == "default"

        cfg_robust = _make_cfg(tmp_path, augment_preset="robust_telephony")
        assert cfg_robust.augment_preset == "robust_telephony"

        for bad_preset in ("telephony", "", "DEFAULT", None, 123, ["default"]):
            with pytest.raises(ValueError, match="augment_preset"):
                _make_cfg(tmp_path, augment_preset=bad_preset)

    def test_apply_waveform_augmentations_uses_robust_telephony_preset(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen_configs: list[Any] = []

        def _fake_augment(samples: Any, sample_rate: int, config: Any, rng: Any = None) -> Any:
            seen_configs.append((sample_rate, config))
            return samples

        monkeypatch.setattr(trainer_mod, "augment_waveform", _fake_augment)
        wav = _FakeArray([0.1] * 1600)

        cfg_robust = _make_cfg(
            tmp_path,
            augment_prob=0.4,
            augment_preset="robust_telephony",
            max_audio_duration_s=22.0,
        )
        _apply_waveform_augmentations(wav, cfg_robust, random.Random(7), _FakeNumpy)  # noqa: S311
        assert len(seen_configs) == 1
        sr, aug_cfg = seen_configs[0]
        assert sr == 16_000
        assert aug_cfg.prob == 0.4
        assert aug_cfg.telephony_codec_prob > 0.0
        assert aug_cfg.speakerphone_echo_prob > 0.0
        assert aug_cfg.voip_plc_prob > 0.0
        assert aug_cfg.max_output_duration_s == 22.0

        cfg_default = _make_cfg(
            tmp_path,
            augment_prob=0.4,
            augment_preset="default",
            max_audio_duration_s=22.0,
        )
        _apply_waveform_augmentations(wav, cfg_default, random.Random(7), _FakeNumpy)  # noqa: S311
        assert len(seen_configs) == 2
        assert seen_configs[1][1].telephony_codec_prob == 0.0
        assert seen_configs[1][1].max_output_duration_s == 22.0

    def test_append_metrics_jsonl_rejects_nan_and_inf(self, tmp_path: Path) -> None:
        metrics_path = tmp_path / "train_metrics.jsonl"
        with pytest.raises(ValueError):
            trainer_mod._append_metrics_jsonl(
                metrics_path,
                {"event": "train_step", "train_loss": float("nan")},
            )
        with pytest.raises(ValueError):
            trainer_mod._append_metrics_jsonl(
                metrics_path,
                {"event": "eval", "val_loss": float("inf")},
            )
        trainer_mod._append_metrics_jsonl(
            metrics_path,
            {"event": "train_step", "train_loss": 0.25},
        )
        parsed = json.loads(metrics_path.read_text(encoding="utf-8").strip())
        assert parsed == {"event": "train_step", "train_loss": 0.25}

    def test_evaluate_validation_loss_returns_none_for_non_finite(self) -> None:
        class _ScalarBox:
            def __init__(self, val: float) -> None:
                self._val = val

            def item(self) -> float:
                return self._val

            def detach(self) -> _ScalarBox:
                return self

            def double(self) -> _ScalarBox:
                return self

            def __mul__(self, other: _ScalarBox) -> _ScalarBox:
                return _ScalarBox(self._val * other._val)

            def __iadd__(self, other: _ScalarBox) -> _ScalarBox:
                self._val += other._val
                return self

        class _FakeNoGradTorch:
            float64 = "float64"

            @staticmethod
            def zeros(_n: int, device: Any = None, dtype: Any = None) -> _ScalarBox:
                return _ScalarBox(0.0)

            @staticmethod
            def no_grad() -> Any:
                import contextlib

                return contextlib.nullcontext()

        class _FakeDev:
            type = "cpu"

        class _FakeTensorBox:
            def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensorBox:
                return self

        class _FakeThinker:
            def eval(self) -> None:
                return None

            def train(self) -> None:
                return None

            def __call__(self, **_kwargs: Any) -> Any:
                return types.SimpleNamespace(logits=_FakeTensorBox())

        batch = {
            "input_ids": _FakeTensorBox(),
            "attention_mask": _FakeTensorBox(),
            "input_features": _FakeTensorBox(),
            "feature_attention_mask": _FakeTensorBox(),
            "labels": _FakeTensorBox(),
            "token_weights": _FakeTensorBox(),
        }
        orig_ce = trainer_mod._compute_weighted_ce_loss
        try:
            trainer_mod._compute_weighted_ce_loss = lambda *_args, **_kwargs: (  # type: ignore[assignment]
                _ScalarBox(float("nan")),
                _ScalarBox(1.0),
            )
            val = trainer_mod._evaluate_validation_loss(
                ddp_thinker=_FakeThinker(),
                val_loader=[batch],
                device=_FakeDev(),
                model_dtype="float32",
                world_size=1,
                torch_mod=_FakeNoGradTorch,
                dist_mod=types.SimpleNamespace(),
                f_module=types.SimpleNamespace(),
            )
            assert val is None
        finally:
            trainer_mod._compute_weighted_ce_loss = orig_ce

    def test_run_complete_records_augment_preset(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manifest = tmp_path / "train.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "id": "u1",
                    "audio_path": "clip.wav",
                    "duration_s": 1.0,
                    "text": "Сәлем",
                    "sample_rate_hz": 16000,
                    "split": "train",
                    "dataset": "issai/Kazakh_Speech_Corpus_2",
                    "language": "kk",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (tmp_path / "clip.wav").write_bytes(b"RIFF")

        class _Scalar:
            def __init__(self, val: float) -> None:
                self._val = val

            def detach(self) -> _Scalar:
                return self

            def item(self) -> float:
                return self._val

            def __truediv__(self, other: float) -> _Scalar:
                return _Scalar(self._val / other)

            def backward(self) -> None:
                return None

        class _FakeBatchTensor:
            def to(self, *_args: Any, **_kwargs: Any) -> _FakeBatchTensor:
                return self

        class _FakeParam:
            ndim = 2
            requires_grad = True
            grad = None

        class _FakeConfig:
            use_cache = True
            support_languages = ["Kazakh"]
            _attn_implementation = "eager"

        class _FakeThinker:
            def __init__(self) -> None:
                self.config = _FakeConfig()
                self.audio_tower = types.SimpleNamespace(
                    config=_FakeConfig(),
                    parameters=lambda: [],
                    modules=lambda: [],
                )
                self.model = types.SimpleNamespace(config=_FakeConfig())

            def named_parameters(self) -> list[tuple[str, _FakeParam]]:
                return [("model.weight", _FakeParam())]

            def train(self) -> None:
                return None

            def __call__(self, **_kwargs: Any) -> Any:
                return types.SimpleNamespace(logits=_FakeBatchTensor())

        class _FakeModel:
            def __init__(self) -> None:
                self.config = _FakeConfig()
                self.thinker = _FakeThinker()

            def to(self, _device: Any) -> _FakeModel:
                return self

            def save_pretrained(self, *_args: Any, **_kwargs: Any) -> None:
                return None

        class _FakeOpt:
            def __init__(self, groups: list[dict[str, Any]], **_kwargs: Any) -> None:
                self.param_groups = groups

            def zero_grad(self, set_to_none: bool = True) -> None:
                return None

            def step(self) -> None:
                return None

        fake_batch = {
            "input_ids": _FakeBatchTensor(),
            "attention_mask": _FakeBatchTensor(),
            "input_features": _FakeBatchTensor(),
            "feature_attention_mask": _FakeBatchTensor(),
            "labels": _FakeBatchTensor(),
            "token_weights": _FakeBatchTensor(),
        }
        fake_torch = types.SimpleNamespace(
            float32="float32",
            bfloat16="bfloat16",
            float64="float64",
            int64="int64",
            manual_seed=lambda _s: None,
            cuda=types.SimpleNamespace(is_available=lambda: False),
            device=lambda s: types.SimpleNamespace(type=s),
            optim=types.SimpleNamespace(AdamW=_FakeOpt),
        )
        fake_dist = types.SimpleNamespace(is_initialized=lambda: False)
        fake_data = types.SimpleNamespace(DataLoader=lambda *_a, **_kw: [fake_batch])
        fake_np = types.SimpleNamespace(
            random=types.SimpleNamespace(seed=lambda _s: None),
        )
        fake_proc = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(
                pad_token_id=0,
                eos_token="</s>",
                padding_side="left",
                convert_tokens_to_ids=lambda _t: 99,
                encode=lambda _t, add_special_tokens=False: [1],
            ),
            apply_chat_template=lambda *_a, **_kw: "<|audio_pad|>",
            save_pretrained=lambda *_a, **_kw: None,
        )
        fake_transformers = types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_proc),
            AutoModel=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeModel()),
        )

        monkeypatch.setattr(
            trainer_mod,
            "_lazy_import",
            lambda name: {
                "torch": fake_torch,
                "torch.distributed": fake_dist,
                "torch.nn.functional": types.SimpleNamespace(),
                "torch.utils.data": fake_data,
                "numpy": fake_np,
                "transformers": fake_transformers,
                "qwen_asr": types.SimpleNamespace(),
            }[name],
        )
        monkeypatch.setattr(
            trainer_mod,
            "_compute_weighted_ce_loss",
            lambda *_a, **_kw: (_Scalar(0.5), _Scalar(1.0)),
        )
        monkeypatch.setattr(
            trainer_mod,
            "_clip_grad_norm_safe",
            lambda *_a, **_kw: 1.0,
        )
        monkeypatch.setattr(
            trainer_mod,
            "_save_qwen3_asr_checkpoint",
            lambda *_a, **_kw: None,
        )

        cfg = _make_cfg(
            tmp_path,
            train_manifest=manifest,
            output_dir=tmp_path / "run_out",
            max_epochs=1,
            max_steps=1,
            num_workers=0,
            augment_preset="robust_telephony",
        )
        result = run_qwen3_asr_training(cfg)
        lines = [
            json.loads(line)
            for line in result.metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        complete_events = [rec for rec in lines if rec.get("event") == "run_complete"]
        assert len(complete_events) == 1
        assert complete_events[0]["augment_preset"] == "robust_telephony"

    def test_fp32_master_weight_promotion_and_compact_bf16_checkpoint_save(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeTensorData:
            def __init__(self, vals: list[float], dtype: str) -> None:
                self.vals = vals
                self.dtype = dtype

            def is_floating_point(self) -> bool:
                return self.dtype in ("float32", "bfloat16")

            def to(self, *, dtype: str) -> _FakeTensorData:
                return _FakeTensorData(list(self.vals), dtype=dtype)

            def detach(self) -> _FakeTensorData:
                return self

            def cpu(self) -> _FakeTensorData:
                return self

            def contiguous(self) -> _FakeTensorData:
                return self

        class _FakeParam:
            def __init__(self, vals: list[float], dtype: str, requires_grad: bool) -> None:
                self.data = _FakeTensorData(vals, dtype=dtype)
                self.requires_grad = requires_grad

            @property
            def dtype(self) -> str:
                return self.data.dtype

        frozen_p = _FakeParam([1.0, 2.0], dtype="bfloat16", requires_grad=False)
        trainable_p = _FakeParam([0.1234567, -0.7654321], dtype="bfloat16", requires_grad=True)
        audio_p = _FakeParam([0.5, 0.25], dtype="bfloat16", requires_grad=True)
        fake_torch = types.SimpleNamespace(float32="float32", bfloat16="bfloat16")

        class _Owner:
            def __init__(self, params: list[_FakeParam]) -> None:
                self._params = params

            def parameters(self) -> list[_FakeParam]:
                return list(self._params)

        thinker_owner = _Owner([frozen_p, trainable_p, audio_p])
        promoted = trainer_mod._promote_trainable_params_to_fp32(
            thinker_owner, torch_mod=fake_torch
        )
        assert promoted == 2
        assert frozen_p.dtype == "bfloat16"
        assert trainable_p.dtype == "float32"
        assert audio_p.dtype == "float32"

        # Save checkpoint compactly in bfloat16 while preserving exact FP32 master tensor object!
        orig_trainable_data = trainable_p.data
        saved_dtypes: dict[str, Any] = {}

        class _Cfg:
            def __init__(self) -> None:
                self.use_cache = False
                self.support_languages = ["Kazakh"]

            def save_pretrained(self, _path: str) -> None:
                pass

        class _LoraModel:
            def parameters(self) -> list[_FakeParam]:
                return [frozen_p, trainable_p]

            def save_pretrained(self, _path: str, safe_serialization: bool = True) -> None:
                del safe_serialization
                saved_dtypes["lora_trainable_during_save"] = trainable_p.data.dtype

        class _AudioTower:
            def parameters(self) -> list[_FakeParam]:
                return [audio_p]

            def state_dict(self) -> dict[str, _FakeTensorData]:
                return {"conv.weight": audio_p.data}

        fake_st = types.SimpleNamespace(
            save_file=lambda state, _path: saved_dtypes.__setitem__(
                "audio_saved_dtype", state["conv.weight"].dtype
            )
        )
        monkeypatch.setattr(
            trainer_mod,
            "_lazy_import",
            lambda name: fake_st if name == "safetensors.torch" else None,
        )

        model = types.SimpleNamespace(
            config=_Cfg(),
            thinker=types.SimpleNamespace(
                config=_Cfg(),
                model=_LoraModel(),
                audio_tower=_AudioTower(),
            ),
        )
        proc = types.SimpleNamespace(save_pretrained=lambda _p: None)
        _save_qwen3_asr_checkpoint(
            model,
            proc,
            tmp_path / "bf16_ckpt",
            use_lora=True,
            save_dtype="bfloat16",
        )
        assert saved_dtypes["lora_trainable_during_save"] == "bfloat16"
        assert saved_dtypes["audio_saved_dtype"] == "bfloat16"
        # Exact bit-identical FP32 master data object restored after save.
        assert trainable_p.data is orig_trainable_data
        assert trainable_p.dtype == "float32"

    def test_save_checkpoint_cpu_state_dict_preserves_tied_weights_without_param_mutation(
        self, tmp_path: Path
    ) -> None:
        class _GpuTensor:
            def __init__(
                self,
                vals: list[float],
                *,
                dtype: str = "float32",
                device: str = "cuda:0",
                ptr: int = 0x1000,
                shape: tuple[int, ...] = (2, 2),
                stride: tuple[int, ...] = (2, 1),
            ) -> None:
                self.vals = vals
                self.dtype = dtype
                self.device = device
                self._ptr = ptr
                self.shape = shape
                self._stride = stride

            def data_ptr(self) -> int:
                return self._ptr

            def stride(self) -> tuple[int, ...]:
                return self._stride

            def is_floating_point(self) -> bool:
                return self.dtype in ("float32", "bfloat16", "float16")

            def detach(self) -> _GpuTensor:
                return self

            def cpu(self) -> _GpuTensor:
                return _GpuTensor(
                    list(self.vals),
                    dtype=self.dtype,
                    device="cpu",
                    ptr=self._ptr,
                    shape=self.shape,
                    stride=self._stride,
                )

            def to(self, *, device: str | None = None, dtype: str | None = None) -> _GpuTensor:
                return _GpuTensor(
                    list(self.vals),
                    dtype=dtype or self.dtype,
                    device=device or self.device,
                    ptr=self._ptr,
                    shape=self.shape,
                    stride=self._stride,
                )

            def contiguous(self) -> _GpuTensor:
                return self

        class _GpuParam:
            def __init__(self, data: _GpuTensor) -> None:
                self.data = data
                self.requires_grad = True

        tied_gpu = _GpuTensor([1.0, 2.0, 3.0, 4.0], dtype="float32", device="cuda:0", ptr=0xABCD)
        other_gpu = _GpuTensor(
            [0.5, 0.25], dtype="float32", device="cuda:0", ptr=0xBEEF, shape=(2,), stride=(1,)
        )
        int_buf = _GpuTensor(
            [42], dtype="int64", device="cuda:0", ptr=0xCAFE, shape=(1,), stride=(1,)
        )
        p_tied = _GpuParam(tied_gpu)
        p_other = _GpuParam(other_gpu)

        captured: dict[str, Any] = {}

        class _Cfg:
            def __init__(self) -> None:
                self.use_cache = False
                self.support_languages = ["Kazakh"]

        class _FullModel:
            def __init__(self) -> None:
                self.config = _Cfg()
                self.thinker = types.SimpleNamespace(config=_Cfg(), model=types.SimpleNamespace())

            def parameters(self) -> list[_GpuParam]:
                return [p_tied, p_other]

            def state_dict(self) -> dict[str, _GpuTensor]:
                return {
                    "embed_tokens.weight": tied_gpu,
                    "lm_head.weight": tied_gpu,
                    "norm.weight": other_gpu,
                    "step_counter": int_buf,
                }

            def save_pretrained(
                self,
                _path: str,
                *,
                safe_serialization: bool = True,
                state_dict: dict[str, Any] | None = None,
            ) -> None:
                assert safe_serialization is True
                # Live GPU params MUST NOT be mutated during save_pretrained!
                assert p_tied.data is tied_gpu
                assert p_tied.data.device == "cuda:0"
                assert p_tied.data.dtype == "float32"
                assert p_other.data is other_gpu
                captured["state_dict"] = state_dict

        proc = types.SimpleNamespace(save_pretrained=lambda _p: None)
        _save_qwen3_asr_checkpoint(
            _FullModel(),
            proc,
            tmp_path / "ddp_safe_ckpt",
            use_lora=False,
            save_dtype="bfloat16",
        )

        sd = captured["state_dict"]
        assert sd is not None
        assert sd["embed_tokens.weight"].device == "cpu"
        assert sd["embed_tokens.weight"].dtype == "bfloat16"
        assert sd["lm_head.weight"] is sd["embed_tokens.weight"]  # tied identity preserved!
        assert sd["norm.weight"].device == "cpu"
        assert sd["norm.weight"].dtype == "bfloat16"
        assert sd["step_counter"].device == "cpu"
        assert sd["step_counter"].dtype == "int64"

    def test_save_checkpoint_fallback_param_swap_restores_exact_identity_on_error(
        self, tmp_path: Path
    ) -> None:
        class _Data:
            def __init__(self, dtype: str) -> None:
                self.dtype = dtype

            def is_floating_point(self) -> bool:
                return True

            def to(self, *, dtype: str) -> _Data:
                return _Data(dtype)

        class _Param:
            def __init__(self, data: _Data) -> None:
                self.data = data

        orig_data = _Data("float32")
        param = _Param(orig_data)

        class _Cfg:
            def __init__(self) -> None:
                self.use_cache = False
                self.support_languages = ["Kazakh"]

        outer_cfg = _Cfg()

        class _NoStateDictModel:
            def __init__(self) -> None:
                self.config = outer_cfg
                self.thinker = types.SimpleNamespace(config=_Cfg(), model=types.SimpleNamespace())

            def parameters(self) -> list[_Param]:
                return [param]

            def save_pretrained(self, _path: str, safe_serialization: bool = True) -> None:
                del safe_serialization
                assert param.data.dtype == "bfloat16"
                raise RuntimeError("simulated disk I/O error mid-save")

        proc = types.SimpleNamespace(save_pretrained=lambda _p: None)
        with pytest.raises(RuntimeError, match="simulated disk I/O error"):
            _save_qwen3_asr_checkpoint(
                _NoStateDictModel(),
                proc,
                tmp_path / "failing_ckpt",
                use_lora=False,
                save_dtype="bfloat16",
            )

        assert param.data is orig_data
        assert param.data.dtype == "float32"
        assert outer_cfg.use_cache is False
