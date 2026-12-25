"""Tests for Quraq training configs, safety validators, CS losses, and H200 cluster planner."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from quraq.data.license_gate import load_and_validate_mix_yaml
from quraq.training import (
    FRAME_LID_EN,
    FRAME_LID_KK,
    FRAME_LID_MIXED_INTRA_WORD,
    FRAME_LID_RU,
    FRAME_LID_SIL,
    IGNORE_INDEX,
    KAZAKH_SPECIFIC_CYRILLIC,
    RECOMMENDED_NON_SANCTIONED_MODELS,
    AudioEncoderConfig,
    ClusterConfig,
    DataLoaderConfig,
    LlmBackboneConfig,
    LossConfig,
    TokenizerConfig,
    TrainingRecipeConfig,
    WordSpan,
    assert_valid_config,
    build_frame_lid_targets,
    compute_subword_normalized_cs_weights,
    compute_utterance_cmi_weight,
    estimate_ddp_static_vram_gb,
    generate_launch_plan,
    load_training_config,
    parse_training_config,
    validate_training_config,
    weighted_average_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def _make_valid_salm_config() -> TrainingRecipeConfig:
    return TrainingRecipeConfig(
        name="test-salm-qwen35",
        architecture="speech_llm",
        require_non_sanctioned=True,
        audio_only_stt=True,
        base_model_repo="issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer",
        encoder=AudioEncoderConfig(
            pretrained_repo="openai/whisper-large-v3-turbo",
            encoder_type="whisper",
            license="MIT",
            num_params_b=0.64,
            frame_rate_hz=50.0,
            projector_downsample_factor=4,
            conv_norm_type="layer_norm",
            streaming_mode=False,
        ),
        llm=LlmBackboneConfig(
            pretrained_repo="issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer",
            license="Apache-2.0",
            num_params_b=4.25,
            vocab_size=264_192,
            hidden_size=2560,
            has_vision_encoder=True,
            strip_vision_encoder=True,
        ),
        tokenizer=TokenizerConfig(
            tokenizer_type="hf_bpe",
            vocab_size=264_192,
            kazakh_cyrillic_chars=KAZAKH_SPECIFIC_CYRILLIC,
            orthography_canon="canon_b_mixed_script",
        ),
        dataloader=DataLoaderConfig(
            format="lhotse_shar",
            use_duration_bucketing=True,
            batch_duration_s=500.0,
            num_buckets=40,
            max_audio_duration_s=28.0,
        ),
        cluster=ClusterConfig(
            gpus_per_node=8,
        ),
        loss=LossConfig(
            primary_loss="cross_entropy",
            use_chunked_cross_entropy=True,
            chunked_ce_backend="liger_kernel",
            per_token_cs_weighting=True,
            subword_normalized_cs_weights=True,
        ),
    )


def _make_valid_tdt_config() -> TrainingRecipeConfig:
    return TrainingRecipeConfig(
        name="test-parakeet-tdt",
        architecture="tdt",
        require_non_sanctioned=True,
        base_model_repo="nvidia/parakeet-tdt-0.6b-v3",
        encoder=AudioEncoderConfig(
            pretrained_repo="nvidia/parakeet-tdt-0.6b-v3",
            encoder_type="fastconformer",
            license="CC-BY-4.0",
            num_params_b=0.60,
            frame_rate_hz=12.5,
            projector_downsample_factor=1,
            conv_norm_type="layer_norm",
            streaming_mode=True,
            lookahead_ms=560,
        ),
        llm=None,
        tokenizer=TokenizerConfig(
            tokenizer_type="sentencepiece_unigram",
            vocab_size=6144,
            kazakh_cyrillic_chars=KAZAKH_SPECIFIC_CYRILLIC,
            bpe_dropout=0.15,
        ),
        dataloader=DataLoaderConfig(
            format="lhotse_shar",
            use_duration_bucketing=True,
            batch_duration_s=800.0,
            num_buckets=40,
            max_audio_duration_s=30.0,
        ),
        cluster=ClusterConfig(
            gpus_per_node=8,
        ),
        loss=LossConfig(
            primary_loss="tdt",
            per_token_cs_weighting=False,
            utterance_cmi_weighting=True,
            aux_ctc_weight=0.3,
            aux_frame_lid_weight=0.15,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Production YAML configs end-to-end validation & License Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "train_quraq_salm_qwen35.yaml",
        "train_quraq_qwen3_asr.yaml",
        "train_quraq_stream_parakeet.yaml",
    ],
)
def test_production_train_configs_load_and_validate(filename: str) -> None:
    cfg = load_training_config(CONFIGS_DIR / filename)
    assert validate_training_config(cfg) == []
    assert_valid_config(cfg)
    assert cfg.require_non_sanctioned is True
    assert cfg.encoder.output_token_rate_hz >= 10.0

    plan = generate_launch_plan(cfg)
    assert cfg.name in plan
    assert "torchrun" in plan
    assert "nvidia-smi topo -m" in plan
    assert "DynamicBucketingSampler" in plan


def test_data_mix_yaml_configs_pass_license_gate_standalone() -> None:
    """Both Tier 1 data mix YAMLs pass load_and_validate_mix_yaml standalone."""
    clean_report = load_and_validate_mix_yaml(CONFIGS_DIR / "data_mix_tier1_clean.yaml")
    assert clean_report.passed is True, f"Clean mix violations: {clean_report.violations}"
    assert clean_report.violations == ()
    assert clean_report.warnings == ()
    assert math.isclose(clean_report.total_weight, 1.0, abs_tol=1e-4)
    assert clean_report.synthetic_weight <= 0.20
    assert "InflexionLab/Aralas" not in clean_report.checked_datasets

    rd_report = load_and_validate_mix_yaml(CONFIGS_DIR / "data_mix_tier1_rd.yaml")
    assert rd_report.passed is True, f"R&D mix violations: {rd_report.violations}"
    assert rd_report.violations == ()
    assert math.isclose(rd_report.total_weight, 1.0, abs_tol=1e-4)
    assert rd_report.synthetic_weight <= 0.20
    assert "InflexionLab/Aralas" in rd_report.checked_datasets
    assert any(w.code == "ARALAS_RD_ONLY_ACTIVE" for w in rd_report.warnings)


def test_data_mix_yaml_invariants() -> None:
    with (CONFIGS_DIR / "data_mix_tier1_clean.yaml").open("r", encoding="utf-8") as handle:
        clean_mix: dict[str, Any] = yaml.safe_load(handle)
    assert clean_mix["policy_mode"] == "commercial_clean"
    assert clean_mix["allow_rd_only_aralas"] is False
    weights = clean_mix["sampling_weights"]
    assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9)
    assert weights["cs_real_aralas"] == 0.0
    assert weights["cs_synth_and_splice"] <= clean_mix["max_synthetic_share"] <= 0.20
    synth_entry = next(d for d in clean_mix["datasets"] if d["id"] == "quraq/synth_tts_cs_tier1")
    splice_entry = next(d for d in clean_mix["datasets"] if d["id"] == "quraq/mfa_splice_cs_tier1")
    assert synth_entry["kk_studio_base"]["id"] == "issai/KazakhTTS2"
    assert splice_entry["monolingual_control_ratio_min"] >= 1.0

    with (CONFIGS_DIR / "data_mix_tier1_rd.yaml").open("r", encoding="utf-8") as handle:
        rd_mix: dict[str, Any] = yaml.safe_load(handle)
    assert rd_mix["policy_mode"] == "rd_only"
    assert rd_mix["allow_rd_only_aralas"] is True
    assert rd_mix["commercial_release_allowed"] is False
    assert "speaker_disjoint_split_warning" in rd_mix["rd_only_warnings"]
    assert math.isclose(sum(rd_mix["sampling_weights"].values()), 1.0, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 2. Negative architectural, security & systems guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../escape",
        "foo..bar",
        "recipe; rm -rf /",
        "recipe`id`",
        "recipe\n# injected",
        "-leading-dash",
        "dir/subname",
    ],
)
def test_h1_rejects_unsafe_recipe_names_and_whitespace(bad_name: str) -> None:
    cfg = _make_valid_tdt_config()
    cfg.name = bad_name
    errors = validate_training_config(cfg)
    assert any("name-guard" in err for err in errors)
    with pytest.raises(ValueError, match="name-guard"):
        generate_launch_plan(cfg)

    # Whitespace-only strings rejected directly by YAML parser as well.
    raw = {
        "name": "   ",
        "architecture": "tdt",
        "encoder": {
            "pretrained_repo": "nvidia/parakeet-tdt-0.6b-v3",
            "encoder_type": "fastconformer",
            "license": "CC-BY-4.0",
            "num_params_b": 0.6,
            "frame_rate_hz": 12.5,
        },
        "tokenizer": {"tokenizer_type": "sentencepiece_unigram", "vocab_size": 6144},
    }
    with pytest.raises(ValueError, match="non-whitespace"):
        parse_training_config(raw)


def test_h1_launch_plan_sanitizes_markdown_control_chars_and_backticks() -> None:
    cfg = _make_valid_tdt_config()
    cfg.dataloader.data_mix_config = "configs/mix`injected`\n## H2.yaml"
    plan = generate_launch_plan(cfg)
    assert "`injected`" not in plan
    assert "\n## H2" not in plan


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_h2_rejects_nan_and_inf_in_dataclass_and_yaml(bad_float: float) -> None:
    cfg = _make_valid_salm_config()
    cfg.encoder.frame_rate_hz = bad_float
    cfg.dataloader.max_audio_duration_s = bad_float
    cfg.loss.switch_boundary_lambda = bad_float
    cfg.learning_rate = bad_float
    errors = validate_training_config(cfg)
    assert any("frame_rate_hz" in err for err in errors)
    assert any("max_audio_duration_s" in err for err in errors)
    assert any("switch_boundary_lambda" in err for err in errors)
    assert any("learning_rate" in err for err in errors)

    # YAML parser rejects .nan/.inf at parse time.
    raw = {
        "name": "valid-name",
        "architecture": "tdt",
        "encoder": {
            "pretrained_repo": "nvidia/parakeet-tdt-0.6b-v3",
            "encoder_type": "fastconformer",
            "license": "CC-BY-4.0",
            "num_params_b": bad_float,
            "frame_rate_hz": 12.5,
        },
        "tokenizer": {"tokenizer_type": "sentencepiece_unigram", "vocab_size": 6144},
    }
    with pytest.raises(ValueError, match="finite float"):
        parse_training_config(raw)


@pytest.mark.parametrize(
    "sanctioned_repo",
    [
        "ai-sage/GigaAM-Multilingual-v2",
        "ai-sage\\GigaAM-v2",
        " ai-sage / GigaAM-v2 ",
        "SberDevices/conformer-asr",
        "salute-developers/speech-enc",
        "sberbank-ai/ru-asr",
    ],
)
def test_guard_rejects_sanctioned_vendors_and_normalizes_paths(sanctioned_repo: str) -> None:
    cfg = _make_valid_tdt_config()
    cfg.encoder.pretrained_repo = sanctioned_repo
    cfg.base_model_repo = sanctioned_repo
    errors = validate_training_config(cfg)
    assert any("non-sanctioned-guard" in err for err in errors)
    assert any("nvidia/parakeet-tdt-0.6b-v3" in err for err in errors)
    assert "mistralai/Voxtral-Mini-4B-Realtime" in RECOMMENDED_NON_SANCTIONED_MODELS
    with pytest.raises(ValueError, match="non-sanctioned-guard"):
        assert_valid_config(cfg)

    # Explicitly opting out of non-sanctioned mode allows R&D validation.
    cfg.require_non_sanctioned = False
    assert validate_training_config(cfg) == []


def test_guard_rejects_sub_10hz_downsampled_token_rate() -> None:
    cfg = _make_valid_salm_config()
    cfg.encoder.frame_rate_hz = 25.0
    cfg.encoder.projector_downsample_factor = 4  # 6.25 Hz -> smears Kazakh suffixes!
    errors = validate_training_config(cfg)
    assert any("frame-rate-guard" in err and "6.25 Hz" in err for err in errors)

    # 25 Hz / 2 = 12.5 Hz passes.
    cfg.encoder.projector_downsample_factor = 2
    assert validate_training_config(cfg) == []


def test_guard_enforces_chunked_ce_and_vision_strip_for_264k_vocab() -> None:
    cfg = _make_valid_salm_config()
    cfg.loss.use_chunked_cross_entropy = False
    errors = validate_training_config(cfg)
    assert any("vocab-memory-guard" in err for err in errors)

    cfg.loss.use_chunked_cross_entropy = True
    assert cfg.llm is not None
    cfg.llm.strip_vision_encoder = False
    errors_vision = validate_training_config(cfg)
    assert any("vision-strip-guard" in err for err in errors_vision)

    # Chunked_ce_backend='none' rejected even when vocab_size < 200k.
    cfg_small = _make_valid_salm_config()
    assert cfg_small.llm is not None
    cfg_small.llm.vocab_size = 151_936
    cfg_small.loss.use_chunked_cross_entropy = True
    cfg_small.loss.chunked_ce_backend = "none"
    assert any("chunked_ce_backend" in err for err in validate_training_config(cfg_small))


def test_m1_architecture_and_numeric_bounds_guards() -> None:
    # speech_llm without llm backbone rejected.
    cfg_no_llm = _make_valid_salm_config()
    cfg_no_llm.llm = None
    assert any("architecture-guard" in err for err in validate_training_config(cfg_no_llm))

    # Invalid numeric bounds caught cleanly.
    cfg_bounds = _make_valid_tdt_config()
    cfg_bounds.cluster.gpus_per_node = 0
    cfg_bounds.cluster.grad_accum_steps = 0
    cfg_bounds.encoder.num_params_b = -0.5
    cfg_bounds.tokenizer.bpe_dropout = 1.0
    cfg_bounds.dataloader.min_audio_duration_s = 30.0
    cfg_bounds.dataloader.max_audio_duration_s = 30.0
    cfg_bounds.learning_rate = 0.0
    cfg_bounds.loss.aux_ctc_weight = -0.1
    b_errs = validate_training_config(cfg_bounds)
    assert any("gpus_per_node" in err for err in b_errs)
    assert any("grad_accum_steps" in err for err in b_errs)
    assert any("encoder.num_params_b" in err for err in b_errs)
    assert any("bpe_dropout" in err for err in b_errs)
    assert any("min_audio_duration_s must be <" in err for err in b_errs)
    assert any("learning_rate" in err for err in b_errs)
    assert any("aux_ctc_weight" in err for err in b_errs)


def test_guard_rejects_batch_norm_under_streaming() -> None:
    cfg_stream = _make_valid_tdt_config()
    cfg_stream.encoder.streaming_mode = True
    cfg_stream.encoder.conv_norm_type = "batch_norm"
    assert any("batchnorm-guard" in err for err in validate_training_config(cfg_stream))


@pytest.mark.parametrize("arch", ["tdt", "rnnt", "ctc"])
def test_guard_rejects_per_token_cs_weighting_on_lattice_heads(arch: str) -> None:
    cfg = _make_valid_tdt_config()
    cfg.architecture = arch  # type: ignore[assignment]
    cfg.loss.per_token_cs_weighting = True
    errors = validate_training_config(cfg)
    assert any("loss-head-guard" in err for err in errors)


def test_guard_enforces_duration_bucketing_and_whisper_30s_limit() -> None:
    cfg = _make_valid_salm_config()
    cfg.dataloader.use_duration_bucketing = False
    assert any("bucketing-guard" in err for err in validate_training_config(cfg))

    cfg.dataloader.use_duration_bucketing = True
    cfg.dataloader.max_audio_duration_s = 45.0
    assert any("whisper-duration-guard" in err for err in validate_training_config(cfg))


def test_guard_enforces_all_nine_kazakh_cyrillic_letters() -> None:
    cfg = copy.deepcopy(_make_valid_tdt_config())
    cfg.tokenizer.kazakh_cyrillic_chars = tuple(
        ch for ch in KAZAKH_SPECIFIC_CYRILLIC if ch not in {"ә", "ұ"}
    )
    errors = validate_training_config(cfg)
    assert any("kazakh-alphabet-guard" in err and "ә" in err and "ұ" in err for err in errors)


# ---------------------------------------------------------------------------
# 3. Code-switching losses (losses.py)
# ---------------------------------------------------------------------------


def test_subword_normalized_cs_weights_preserve_total_word_weight_invariant() -> None:
    for k in range(1, 7):
        weights = compute_subword_normalized_cs_weights(
            is_switch_boundary=[False, True, True],
            is_intra_word_hybrid=[False, False, True],
            subwords_per_word=[k, k, k],
            switch_lambda=2.5,
            intra_word_lambda=3.5,
        )
        assert len(weights) == 3 * k
        assert math.isclose(sum(weights[0:k]), 1.0, rel_tol=1e-12)
        assert math.isclose(sum(weights[k : 2 * k]), 2.5, rel_tol=1e-12)
        assert math.isclose(sum(weights[2 * k : 3 * k]), 3.5, rel_tol=1e-12)

    mixed = compute_subword_normalized_cs_weights(
        is_switch_boundary=[False, False],
        is_intra_word_hybrid=[True, True],
        subwords_per_word=[1, 5],
        intra_word_lambda=3.0,
    )
    assert math.isclose(mixed[0], 3.0)
    assert math.isclose(sum(mixed[1:]), 3.0)
    assert math.isclose(mixed[1], 0.6)

    with pytest.raises(ValueError, match="switch_lambda"):
        compute_subword_normalized_cs_weights([False], [False], [1], switch_lambda=0.5)
    with pytest.raises(ValueError, match="subwords_per_word"):
        compute_subword_normalized_cs_weights([False], [False], [0])
    # Bool/float type guards.
    with pytest.raises(ValueError, match="switch_lambda"):
        compute_subword_normalized_cs_weights([False], [False], [1], switch_lambda=True)
    with pytest.raises(ValueError, match="subwords_per_word"):
        compute_subword_normalized_cs_weights(
            [False],
            [False],
            [2.5],  # type: ignore[list-item]
        )


def test_utterance_cmi_weight_monotonic_and_bounded() -> None:
    w_mono = compute_utterance_cmi_weight(cmi=0.0, n_switches=0, has_intra_word=False)
    w_mild = compute_utterance_cmi_weight(cmi=13.7, n_switches=3, has_intra_word=False)
    w_hybrid = compute_utterance_cmi_weight(cmi=13.7, n_switches=3, has_intra_word=True)
    w_extreme = compute_utterance_cmi_weight(
        cmi=65.0, n_switches=40, has_intra_word=True, max_weight=3.0
    )

    assert w_mono == 1.0
    assert 1.0 < w_mild < w_hybrid <= 3.0
    assert w_extreme == 3.0

    with pytest.raises(ValueError, match="cmi"):
        compute_utterance_cmi_weight(cmi=-1.0, n_switches=0, has_intra_word=False)
    with pytest.raises(ValueError, match="max_weight"):
        compute_utterance_cmi_weight(cmi=10.0, n_switches=1, has_intra_word=False, max_weight=0.9)
    # Bool-for-float and float-for-int rejected.
    with pytest.raises(ValueError, match="cmi"):
        compute_utterance_cmi_weight(cmi=True, n_switches=0, has_intra_word=False)
    with pytest.raises(ValueError, match="n_switches"):
        bad_switches: Any = 1.5
        compute_utterance_cmi_weight(cmi=10.0, n_switches=bad_switches, has_intra_word=False)


def test_build_frame_lid_targets_rules_and_boundary_jitter() -> None:
    words = [
        WordSpan(start_s=0.20, end_s=0.60, lang=" kk ", cs_active=True, morph_type=" kk_pure "),
        WordSpan(start_s=0.80, end_s=1.20, lang="ru", cs_active=True, morph_type="ru_root_kk_sfx"),
        WordSpan(start_s=1.40, end_s=1.80, lang="en", cs_active=True, morph_type="en_pure"),
        WordSpan(start_s=2.00, end_s=2.40, lang="kk", cs_active=True, morph_type="none"),
        WordSpan(start_s=2.60, end_s=3.00, lang="ru", cs_active=True, morph_type="other"),
        WordSpan(start_s=3.20, end_s=3.60, lang="ru", cs_active=False, morph_type="ru_pure"),
    ]
    targets = build_frame_lid_targets(
        words,
        num_frames=100,
        frame_rate_hz=25.0,
        boundary_jitter_frames=1,
    )
    assert len(targets) == 100
    assert targets[0:4] == [FRAME_LID_SIL] * 4
    assert targets[92:100] == [FRAME_LID_SIL] * 8

    assert targets[4] == IGNORE_INDEX
    assert targets[5] == IGNORE_INDEX
    assert targets[6:14] == [FRAME_LID_KK] * 8
    assert targets[14] == IGNORE_INDEX
    assert targets[15] == IGNORE_INDEX

    assert targets[19] == IGNORE_INDEX
    assert targets[20] == IGNORE_INDEX
    assert targets[21:29] == [FRAME_LID_MIXED_INTRA_WORD] * 8
    assert targets[29] == IGNORE_INDEX
    assert targets[30] == IGNORE_INDEX

    assert targets[36:44] == [FRAME_LID_EN] * 8
    assert set(targets[50:60]) == {IGNORE_INDEX}
    assert set(targets[65:75]) == {IGNORE_INDEX}
    assert set(targets[80:90]) == {IGNORE_INDEX}

    ru_word = [WordSpan(start_s=0.40, end_s=0.80, lang="ru", cs_active=True, morph_type="ru_pure")]
    targets_no_jitter = build_frame_lid_targets(
        ru_word, num_frames=30, frame_rate_hz=25.0, boundary_jitter_frames=0
    )
    assert targets_no_jitter[0:10] == [FRAME_LID_SIL] * 10
    assert targets_no_jitter[10:20] == [FRAME_LID_RU] * 10
    assert targets_no_jitter[20:30] == [FRAME_LID_SIL] * 10


def test_m2_frame_lid_truncated_span_overflow_and_order_independent_overlap() -> None:
    # Truncated span past num_frames must NOT create a phantom boundary mask at frame 49.
    truncated = [WordSpan(start_s=0.80, end_s=5.00, lang="kk", cs_active=True)]
    targets_trunc = build_frame_lid_targets(
        truncated, num_frames=50, frame_rate_hz=25.0, boundary_jitter_frames=1
    )
    # Boundary at frame 20 masks 19 & 20; tail 21..49 stays kk (no phantom mask).
    assert targets_trunc[19] == IGNORE_INDEX
    assert targets_trunc[20] == IGNORE_INDEX
    assert targets_trunc[21:50] == [FRAME_LID_KK] * 29

    # Overlapping conflicting words resolve identically regardless of input ordering.
    w_kk = WordSpan(start_s=0.40, end_s=1.20, lang="kk", cs_active=True)
    w_ru = WordSpan(start_s=0.80, end_s=1.60, lang="ru", cs_active=True)
    t_ab = build_frame_lid_targets(
        [w_kk, w_ru], num_frames=50, frame_rate_hz=25.0, boundary_jitter_frames=0
    )
    t_ba = build_frame_lid_targets(
        [w_ru, w_kk], num_frames=50, frame_rate_hz=25.0, boundary_jitter_frames=0
    )
    assert t_ab == t_ba
    assert t_ab[10:20] == [FRAME_LID_KK] * 10
    assert t_ab[20:30] == [IGNORE_INDEX] * 10
    assert t_ab[30:40] == [FRAME_LID_RU] * 10

    # Scaling overflow raises ValueError cleanly (never uncaught OverflowError).
    overflow_word = [WordSpan(start_s=0.0, end_s=1e308, lang="kk", cs_active=True)]
    with pytest.raises(ValueError, match="overflowed"):
        build_frame_lid_targets(overflow_word, num_frames=10, frame_rate_hz=25.0)


def test_weighted_average_loss_helper_and_overflow_guard() -> None:
    assert math.isclose(weighted_average_loss([1.0, 4.0], [1.0, 2.0]), 3.0)
    with pytest.raises(ValueError, match="identical lengths"):
        weighted_average_loss([1.0], [1.0, 2.0])
    # Overflow to inf/inf -> nan caught as ValueError.
    with pytest.raises(ValueError, match="overflowed"):
        weighted_average_loss([1e308, 1e308], [1e308, 1e308])
    with pytest.raises(ValueError, match="finite number"):
        weighted_average_loss([True], [1.0])


# ---------------------------------------------------------------------------
# 4. Single-Server Launch Planner & Math Engine (planner.py)
# ---------------------------------------------------------------------------


def test_planner_ddp_static_vram_for_8_6b() -> None:
    full_gb = estimate_ddp_static_vram_gb(8.6)
    lora_gb = estimate_ddp_static_vram_gb(8.6, lora_only=True)

    assert math.isclose(full_gb, 137.6, rel_tol=1e-6)
    assert lora_gb < full_gb

    # Strict bool/float type guards.
    with pytest.raises(ValueError, match="num_params_b"):
        estimate_ddp_static_vram_gb(True)
    with pytest.raises(ValueError, match="lora_only"):
        bad_lora: Any = 1
        estimate_ddp_static_vram_gb(8.6, lora_only=bad_lora)


def test_l1_launch_plan_reports_replicated_ddp_vram() -> None:
    cfg = _make_valid_salm_config()
    assert cfg.llm is not None
    cfg.encoder.num_params_b = 0.60
    cfg.llm.num_params_b = 8.00  # 8.60B total
    cfg.cluster.gpus_per_node = 8

    plan = generate_launch_plan(cfg)
    assert "137.60 GB/GPU" in plan
    assert "replicated DDP" in plan
    assert "**Hardware:** 1 server, 8x `H200_SXM`" in plan


def test_planner_generate_launch_plan_emits_real_cli_entrypoints() -> None:
    stream_cfg = _make_valid_tdt_config()
    stream_plan = generate_launch_plan(stream_cfg)
    assert "-m quraq.cli train run-stream" in stream_plan
    assert "-m quraq.training.run" not in stream_plan

    salm_cfg = _make_valid_salm_config()
    salm_plan = generate_launch_plan(salm_cfg)
    assert "-m quraq.cli train run-salm" in salm_plan
    assert "-m quraq.training.run" not in salm_plan

    qwen_cfg = _make_valid_salm_config()
    qwen_cfg.name = "quraq-qwen3-asr-1.7b"
    qwen_cfg.base_model_repo = "Qwen/Qwen3-ASR-1.7B"
    qwen_cfg.encoder.pretrained_repo = "Qwen/Qwen3-ASR-1.7B"
    qwen_cfg.encoder.encoder_type = "aut"
    qwen_plan = generate_launch_plan(qwen_cfg)
    assert "-m quraq.cli train run-qwen3-asr" in qwen_plan
    assert "-m quraq.training.run" not in qwen_plan
