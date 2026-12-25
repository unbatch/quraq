"""Comprehensive tests for Quraq alignment, code-switching metrics, and JSONL eval runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quraq.eval import (
    EvalSample,
    EvalWord,
    align_sequences,
    check_speaker_disjoint,
    compute_cer,
    compute_iw_metrics,
    compute_ms_wer,
    compute_pc_f1,
    compute_per_lang_wer,
    compute_script_accuracy,
    compute_sp_wer,
    compute_wer,
    evaluate_jsonl,
    evaluate_samples,
    format_json_report,
    format_markdown_leaderboard,
    format_markdown_report,
    load_eval_jsonl,
)


def test_align_sequences_exact_ops_and_edge_cases() -> None:
    res = align_sequences(["a", "b", "c"], ["a", "x", "c", "d"])
    assert (res.hits, res.substitutions, res.deletions, res.insertions) == (2, 1, 0, 1)
    assert res.distance == 2
    assert res.error_rate == pytest.approx(2 / 3)
    assert [(op.op, op.ref_idx, op.hyp_idx) for op in res.ops] == [
        ("equal", 0, 0),
        ("substitute", 1, 1),
        ("equal", 2, 2),
        ("insert", None, 3),
    ]

    empty_both = align_sequences([], [])
    assert (empty_both.distance, empty_both.error_rate, empty_both.ops) == (0, 0.0, [])

    empty_ref = align_sequences([], ["hello", "world"])
    assert (empty_ref.insertions, empty_ref.error_rate) == (2, 1.0)
    assert all(op.op == "insert" and op.ref_idx is None for op in empty_ref.ops)

    empty_hyp = align_sequences(["hello", "world"], [])
    assert (empty_hyp.deletions, empty_hyp.error_rate) == (2, 1.0)
    assert all(op.op == "delete" and op.hyp_idx is None for op in empty_hyp.ops)


def test_align_sequences_dos_guards() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        align_sequences(["a"] * 11, ["a"] * 5, max_tokens=10)

    with pytest.raises(ValueError, match="max_dp_cells"):
        align_sequences(["a"] * 10, ["b"] * 10, max_tokens=100, max_dp_cells=50)

    with pytest.raises(ValueError, match="max_tokens must be a non-negative int"):
        align_sequences([], [], max_tokens=-1)

    with pytest.raises(ValueError, match="max_tokens must be a non-negative int"):
        align_sequences([], [], max_tokens=True)

    with pytest.raises(ValueError, match="max_dp_cells must be a non-negative int"):
        align_sequences([], [], max_dp_cells=False)


def test_wer_cer_ms_wer_strict_vs_script_agnostic() -> None:
    sample = EvalSample(
        sample_id="s1",
        ref_text="Kubernetes-те pod құлап қалды, API-дан timeout келді.",
        hyp_text="кубернетесте под құлап қалды, апидан таймаут келді.",
    )
    # Strict catches script differences; script-agnostic sees 0 acoustic error.
    assert compute_wer([sample], script_agnostic=False) == pytest.approx(4 / 7)
    assert compute_wer([sample], script_agnostic=True) == 0.0
    assert compute_cer([sample], script_agnostic=False) > 0.0
    assert compute_cer([sample], script_agnostic=True) == 0.0

    # MS-WER splits on hyphens: "TikTok-та" vs "TikTok та" is 0.0 MS-WER,
    # whereas strict WER treats them as 2 errors over 1 ref word (WER = 2.0, NOT jiwer.mer 2/3).
    hyph_sample = EvalSample(sample_id="s2", ref_text="TikTok-та", hyp_text="TikTok та")
    assert compute_wer([hyph_sample], script_agnostic=False) == pytest.approx(2.0)
    assert compute_ms_wer([hyph_sample], script_agnostic=False) == 0.0
    assert compute_ms_wer([hyph_sample], script_agnostic=True) == 0.0

    # Distinct from jiwer.mer Match Error Rate: 1 ref + 2 insertions -> MS-WER = 2.0 (not 2/3).
    ins_sample = EvalSample(sample_id="s3", ref_text="сәлем", hyp_text="сәлем бір екі")
    assert compute_ms_wer([ins_sample], script_agnostic=False) == pytest.approx(2.0)


def test_sp_wer_symmetry_window_0_and_1() -> None:
    # 6 cs_active words: [kk0, kk1, kk2 | en3, en4, en5]
    # Switch boundary is (kk2, en3):
    #   window=0 -> {2, 3}
    #   window=1 -> {1, 2, 3, 4} (2 words before, 2 words after — symmetric!)
    words = [
        EvalWord("бүгін", "kk", True),
        EvalWord("мен", "kk", True),
        EvalWord("кеше", "kk", True),
        EvalWord("deploy", "en", True),
        EvalWord("timeout", "en", True),
        EvalWord("rollback", "en", True),
    ]
    ref_text = "бүгін мен кеше deploy timeout rollback"

    # Error at kk0 (far left, index 0): outside both w=0 and w=1
    s_far_left = EvalSample("fl", ref_text, "ертең мен кеше deploy timeout rollback", words)
    assert compute_sp_wer([s_far_left], window=0) == 0.0
    assert compute_sp_wer([s_far_left], window=1) == 0.0

    # Error at en5 (far right, index 5): outside both w=0 and w=1
    s_far_right = EvalSample("fr", ref_text, "бүгін мен кеше deploy timeout hotfix", words)
    assert compute_sp_wer([s_far_right], window=0) == 0.0
    assert compute_sp_wer([s_far_right], window=1) == 0.0

    # Error at kk1 (index 1, 2nd word before boundary): 0 on w=0, 1/4 on w=1
    s_left_1 = EvalSample("l1", ref_text, "бүгін сен кеше deploy timeout rollback", words)
    assert compute_sp_wer([s_left_1], window=0) == 0.0
    assert compute_sp_wer([s_left_1], window=1) == pytest.approx(1 / 4)

    # Error at en4 (index 4, 2nd word after boundary): 0 on w=0, 1/4 on w=1 (SYMMETRIC!)
    s_right_1 = EvalSample("r1", ref_text, "бүгін мен кеше deploy commit rollback", words)
    assert compute_sp_wer([s_right_1], window=0) == 0.0
    assert compute_sp_wer([s_right_1], window=1) == pytest.approx(1 / 4)

    # Error right at switch boundary en3 (index 3): 1/2 on w=0, 1/4 on w=1
    s_core = EvalSample("c", ref_text, "бүгін мен кеше диплом timeout rollback", words)
    assert compute_sp_wer([s_core], window=0) == pytest.approx(1 / 2)
    assert compute_sp_wer([s_core], window=1) == pytest.approx(1 / 4)


def test_sp_wer_excludes_non_cs_active_and_attributes_adjacent_insertions() -> None:
    # Non-CS-active proper name "Айдоспен" and number "2026" must be excluded from C
    # without breaking switch detection between "кеше" (kk) and "deploy" (en).
    words = [
        EvalWord("бүгін", "kk", True),
        EvalWord("кеше", "kk", True),
        EvalWord("Айдоспен", "other", False),
        EvalWord("2026", "none", False),
        EvalWord("deploy", "en", True),
        EvalWord("жасадық", "kk", True),
    ]
    ref_text = "бүгін кеше Айдоспен 2026 deploy жасадық"

    # Errors ONLY on cs_active=False tokens ("Айдоспен", "2026") must yield 0.0 SP-WER!
    s_non_cs_err = EvalSample(
        "nc",
        ref_text,
        "бүгін кеше Ерланмен 2025 deploy жасадық",
        words,
    )
    assert compute_sp_wer([s_non_cs_err], window=0) == 0.0
    assert compute_sp_wer([s_non_cs_err], window=1) == 0.0

    # Adjacent insertion attribution:
    # Simple 6-word utterance with single switch between index 2 ("кеше") and index 3 ("deploy").
    sw_words = [
        EvalWord("бүгін", "kk", True),
        EvalWord("мен", "kk", True),
        EvalWord("кеше", "kk", True),
        EvalWord("deploy", "en", True),
        EvalWord("timeout", "en", True),
        EvalWord("rollback", "en", True),
    ]
    sw_ref = "бүгін мен кеше deploy timeout rollback"

    # Insertion right at the switch boundary counted ONCE (even when both sides are in W)
    s_ins_boundary = EvalSample(
        "ib",
        sw_ref,
        "бүгін мен кеше вот deploy timeout rollback",
        sw_words,
    )
    assert compute_sp_wer([s_ins_boundary], window=0) == pytest.approx(1 / 2)
    assert compute_sp_wer([s_ins_boundary], window=1) == pytest.approx(1 / 4)

    # Insertion immediately left of index 1 ("мен"): adjacent to w=1, NOT adjacent to w=0
    s_ins_left_edge = EvalSample(
        "il",
        sw_ref,
        "бүгін ээ мен кеше deploy timeout rollback",
        sw_words,
    )
    assert compute_sp_wer([s_ins_left_edge], window=0) == 0.0
    assert compute_sp_wer([s_ins_left_edge], window=1) == pytest.approx(1 / 4)

    # Insertion before index 0 ("бүгін"): outside both windows -> 0.0
    s_ins_far = EvalSample(
        "if",
        sw_ref,
        "ээ бүгін мен кеше deploy timeout rollback",
        sw_words,
    )
    assert compute_sp_wer([s_ins_far], window=0) == 0.0
    assert compute_sp_wer([s_ins_far], window=1) == 0.0

    # Monolingual utterance with no switches -> None
    mono = EvalSample(
        "m",
        "бүгін жақсы күн",
        "бүгін жақсы күн",
        [
            EvalWord("бүгін", "kk", True),
            EvalWord("жақсы", "kk", True),
            EvalWord("күн", "kk", True),
        ],
    )
    assert compute_sp_wer([mono], window=0) is None
    assert compute_sp_wer([mono], window=1) is None


def test_iw_wer_iw_cer_and_per_language_wer() -> None:
    words = [
        EvalWord("Кеше", "kk", True, "kk_pure"),
        EvalWord("TikTok-та", "en", True, "en_root_kk_sfx"),
        EvalWord("проблеманы", "ru", True, "ru_root_kk_sfx"),
        EvalWord("тез", "kk", True, "kk_pure"),
        EvalWord("шештік", "kk", True, "kk_pure"),
    ]
    sample = EvalSample(
        sample_id="iw1",
        ref_text="Кеше TikTok-та проблеманы тез шештік",
        hyp_text="Кеше ТикТокта проблемада тез шештік",
        words=words,
    )

    # Strict: BOTH TikTok-та (vs ТикТокта) and проблеманы (vs проблемада) are substitutions -> 2/2
    iw_wer_strict, iw_cer_strict = compute_iw_metrics([sample], script_agnostic=False)
    assert iw_wer_strict == pytest.approx(1.0)
    assert iw_cer_strict is not None and iw_cer_strict > 0.0

    # Script-Agnostic: TikTok-та == ТикТокта (0 err), проблеманы vs проблемада (1 err, 2 char diff)
    iw_wer_sa, iw_cer_sa = compute_iw_metrics([sample], script_agnostic=True)
    assert iw_wer_sa == pytest.approx(0.5)
    # "тиктокта" (len 8, 0 err) + "проблеманы" (len 10, 2 char err -> "проблемада") => 2/18
    assert iw_cer_sa == pytest.approx(2 / 18)

    # Per-language WER
    per_lang_strict = compute_per_lang_wer([sample], script_agnostic=False)
    assert per_lang_strict["kk"] == 0.0
    assert per_lang_strict["ru"] == 1.0
    assert per_lang_strict["en"] == 1.0

    per_lang_sa = compute_per_lang_wer([sample], script_agnostic=True)
    assert per_lang_sa["kk"] == 0.0
    assert per_lang_sa["ru"] == 1.0
    assert per_lang_sa["en"] == 0.0


def test_script_accuracy_excludes_assimilated_and_unmatched() -> None:
    # 4 canonical Latin EN stems: Kubernetes-те, pod, API-дан, timeout
    # 1 established Cyrillic borrowing: проблеманы (excluded)
    # In hyp:
    #   Kubernetes-те -> кубернетесте (matched acoustically, WRONG script)
    #   pod -> под (matched acoustically, WRONG script)
    #   API-дан -> API-дан (matched acoustically, RIGHT script)
    #   timeout -> deleted (NOT matched acoustically -> excluded from Script Accuracy denominator!)
    sample = EvalSample(
        sample_id="sa1",
        ref_text="Kubernetes-те pod құлап, API-дан timeout және проблеманы көрдік",
        hyp_text="кубернетесте под құлап, API-дан және проблеманы көрдік",
    )
    acc, correct, total = compute_script_accuracy([sample])
    assert (correct, total) == (1, 3)
    assert acc == pytest.approx(1 / 3)

    # Cyrillic-only reference -> None
    cyr_only = EvalSample("sa2", "проблеманы шештік", "проблеманы шештік")
    assert compute_script_accuracy([cyr_only]) == (None, 0, 0)


def test_pc_f1_perfect_zero_and_partial() -> None:
    ref = "Сәлем, API-дан timeout келді!"
    perfect = compute_pc_f1([EvalSample("p1", ref, ref)])
    assert perfect.punctuation_micro_f1 == 1.0
    assert perfect.punctuation_macro_f1 == 1.0
    assert perfect.capitalization_f1 == 1.0
    assert perfect.combined_f1 == 1.0

    stripped = compute_pc_f1([EvalSample("p2", ref, "сәлем api дан timeout келді")])
    assert stripped.punctuation_micro_f1 == 0.0
    assert stripped.capitalization_f1 == 0.0
    assert stripped.combined_f1 == 0.0

    partial = compute_pc_f1([EvalSample("p3", ref, "Сәлем API-дан timeout келді.")])
    assert partial.punctuation_micro_f1 is not None
    assert 0.0 < partial.punctuation_micro_f1 < 1.0
    assert partial.capitalization_f1 == 1.0
    assert partial.combined_f1 is not None
    assert 0.0 < partial.combined_f1 < 1.0

    # Internal decimal dots must NOT be counted as sentence periods
    dec = compute_pc_f1([EvalSample("p4", "Версия 2.0", "Версия 2.0.")])
    assert dec.per_punct_f1["."] == 0.0
    assert dec.punctuation_micro_f1 == 0.0
    assert dec.capitalization_f1 == 1.0

    # Standalone/spaced punctuation must be scored as FPs/FNs, never silently dropped
    spaced = compute_pc_f1([EvalSample("p5", "сәлем", "сәлем ! ? , .")])
    assert spaced.punctuation_micro_f1 == 0.0

    orphan = compute_pc_f1([EvalSample("p6", "! ?", "")])
    assert orphan.punctuation_micro_f1 == 0.0

    # Zero-support inputs return None rather than misleading 1.0
    empty_pc = compute_pc_f1([])
    assert empty_pc.punctuation_micro_f1 is None
    assert empty_pc.punctuation_macro_f1 is None
    assert empty_pc.capitalization_f1 is None
    assert empty_pc.combined_f1 is None

    plain_pc = compute_pc_f1([EvalSample("p7", "сәлем әлем", "сәлем әлем")])
    assert plain_pc.punctuation_micro_f1 is None
    assert plain_pc.capitalization_f1 is None
    assert plain_pc.combined_f1 is None


def test_identical_ref_hyp_cross_token_script_agnostic_zero_error() -> None:
    """Regression #1: identical ref == hyp MUST score exact 0.0 across multi-word & merged cases."""
    cases = [
        EvalSample(
            "ct1",
            "Мен Pull Request жасадым",
            "Мен Pull Request жасадым",
            [
                EvalWord("Мен", "kk", True),
                EvalWord("Pull", "en", True),
                EvalWord("Request", "en", True),
                EvalWord("жасадым", "kk", True),
            ],
        ),
        EvalSample(
            "ct2",
            "Python мен Docker",
            "Python мен Docker",
            [
                EvalWord("Python", "en", True),
                EvalWord("мен", "kk", True),
                EvalWord("Docker", "en", True),
            ],
        ),
        EvalSample(
            "ct3",
            "под те условия",
            "под те условия",
            [
                EvalWord("под", "ru", True),
                EvalWord("те", "ru", True),
                EvalWord("условия", "ru", True),
            ],
        ),
        EvalSample(
            "ct4",
            "TikTok та көрдім",
            "TikTok та көрдім",
            [
                EvalWord("TikTok", "en", True),
                EvalWord("та", "kk", True),
                EvalWord("көрдім", "kk", True),
            ],
        ),
    ]

    for sample in cases:
        rep = evaluate_samples([sample])
        assert rep.strict.wer == 0.0
        assert rep.script_agnostic.wer == 0.0
        if rep.script_agnostic.sp_wer_w0 is not None:
            assert rep.script_agnostic.sp_wer_w0 == 0.0
        if rep.script_agnostic.sp_wer_w1 is not None:
            assert rep.script_agnostic.sp_wer_w1 == 0.0
        for lang_err in (
            rep.script_agnostic.wer_kk,
            rep.script_agnostic.wer_ru,
            rep.script_agnostic.wer_en,
        ):
            if lang_err is not None:
                assert lang_err == 0.0


def test_multiword_mixed_morph_counts_consistent_iw_ref_words() -> None:
    """Regression #12: multi-word hybrid EvalWord counts 1 iw_ref_word in both modes."""
    sample = EvalSample(
        "mw1",
        "Бүгін Pull Request-ті көрдік",
        "Бүгін Pull Request-ті көрдік",
        [
            EvalWord("Бүгін", "kk", True, "kk_pure"),
            EvalWord("Pull Request-ті", "en", True, "en_root_kk_sfx"),
            EvalWord("көрдік", "kk", True, "kk_pure"),
        ],
    )
    rep = evaluate_samples([sample])
    assert rep.strict.iw_ref_words == 1
    assert rep.script_agnostic.iw_ref_words == 1
    assert rep.strict.iw_wer == 0.0
    assert rep.script_agnostic.iw_wer == 0.0


def test_sp_wer_validates_window_even_on_empty_samples() -> None:
    with pytest.raises(ValueError, match="window must be a non-negative int"):
        compute_sp_wer([], window=-1)
    with pytest.raises(ValueError, match="window must be a non-negative int"):
        compute_sp_wer([], window=True)


def test_empty_samples_and_full_evaluate_samples() -> None:
    empty_report = evaluate_samples([])
    assert empty_report.num_samples == 0
    assert empty_report.strict.wer == 0.0
    assert empty_report.script_agnostic.wer == 0.0
    assert empty_report.strict.sp_wer_w1 is None
    assert empty_report.script_accuracy is None

    empty_ref_sample = EvalSample("e1", "", "артық сөз")
    rep = evaluate_samples([empty_ref_sample])
    assert rep.strict.wer == 1.0
    assert rep.strict.cer == 1.0


def test_jsonl_runner_speaker_disjoint_and_reports(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval.jsonl"
    rows = [
        {
            "sample_id": "utt_001",
            "speaker_id": "spk_eval_1",
            "ref_text": "Кеше TikTok-та проблеманы шештік!",
            "hyp_text": "Кеше ТикТокта проблеманы шештік!",
            "words": [
                {"text": "Кеше", "lang": "kk", "cs_active": True, "morph_type": "kk_pure"},
                {
                    "text": "TikTok-та",
                    "lang": "en",
                    "cs_active": True,
                    "morph_type": "en_root_kk_sfx",
                },
                {
                    "text": "проблеманы",
                    "lang": "ru",
                    "cs_active": True,
                    "morph_type": "ru_root_kk_sfx",
                },
                {"text": "шештік", "lang": "kk", "cs_active": True, "morph_type": "kk_pure"},
            ],
        },
        {
            "sample_id": "utt_002",
            "speaker_id": "spk_eval_2",
            "ref_text": "API-дан timeout келді.",
            "hyp_text": "API-дан timeout келді.",
            "words": [
                {
                    "text": "API-дан",
                    "lang": "en",
                    "cs_active": True,
                    "morph_type": "en_root_kk_sfx",
                },
                {"text": "timeout", "lang": "en", "cs_active": True, "morph_type": "en_pure"},
                {"text": "келді", "lang": "kk", "cs_active": True, "morph_type": "kk_pure"},
            ],
        },
    ]
    eval_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    loaded = load_eval_jsonl(eval_file)
    assert len(loaded) == 2
    assert check_speaker_disjoint({"spk_train_1", "spk_train_2"}, loaded) == set()
    assert check_speaker_disjoint({"spk_train_1", " spk_eval_2 "}, loaded) == {"spk_eval_2"}

    # Speaker leak enforcement is ON by default when train_speakers is provided
    with pytest.raises(ValueError, match="Speaker leakage detected"):
        evaluate_jsonl(eval_file, train_speakers={"spk_eval_1"})

    report = evaluate_jsonl(
        eval_file,
        train_speakers={"spk_train_99"},
    )
    assert report.num_samples == 2
    assert report.strict.wer > 0.0
    assert report.script_agnostic.wer == 0.0
    assert report.script_accuracy == pytest.approx(2 / 3)

    json_str = format_json_report(report)
    parsed = json.loads(json_str)
    assert parsed["pronunciation_map_version"] == "0.1.0"
    assert parsed["num_samples"] == 2
    assert parsed["script_agnostic"]["wer"] == 0.0

    md = format_markdown_report(report, title="Tier E1 Smoke")
    assert "## Tier E1 Smoke" in md
    assert "| **SP-WER** *(w=±1)* |" in md
    assert "| **Script Accuracy** *(EN Latin stems)* |" in md

    lb = format_markdown_leaderboard({"quraq-v1": report, "bad\n|name\r": report})
    assert "| **quraq-v1** |" in lb
    assert r"| **bad \|name ** |" in lb
    assert "\n|name" not in lb


def test_jsonl_runner_validation_errors_and_guards(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"ref_text": "a", "hyp_text": "a"}\n{not-json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid JSON"):
        load_eval_jsonl(bad_json)

    missing_field = tmp_path / "missing.jsonl"
    missing_field.write_text('{"ref_text": "hello"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing\.jsonl:1: missing or non-string 'hyp_text'"):
        load_eval_jsonl(missing_field)

    bad_lang = tmp_path / "bad_lang.jsonl"
    bad_lang.write_text(
        json.dumps(
            {
                "ref_text": "hello",
                "hyp_text": "hello",
                "words": [{"text": "hello", "lang": "fr", "cs_active": True}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"bad_lang\.jsonl:1: words\[0\]\.lang"):
        load_eval_jsonl(bad_lang)

    # Missing 'lang' key must be rejected (no silent default to 'none')
    missing_lang = tmp_path / "missing_lang.jsonl"
    missing_lang.write_text(
        json.dumps(
            {
                "ref_text": "hello",
                "hyp_text": "hello",
                "words": [{"text": "hello", "cs_active": False}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"missing required 'lang'"):
        load_eval_jsonl(missing_lang)

    # cs_active=True with lang='none' or 'other' must be rejected
    bad_cs_active = tmp_path / "bad_cs_active.jsonl"
    bad_cs_active.write_text(
        json.dumps(
            {
                "ref_text": "2026",
                "hyp_text": "2026",
                "words": [{"text": "2026", "lang": "none", "cs_active": True}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"cannot have cs_active=True"):
        load_eval_jsonl(bad_cs_active)

    # Empty/whitespace-only speaker_id must be rejected
    blank_spk = tmp_path / "blank_spk.jsonl"
    blank_spk.write_text(
        json.dumps({"ref_text": "a", "hyp_text": "a", "speaker_id": "   "}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"speaker_id must be a non-empty string or null"):
        load_eval_jsonl(blank_spk)

    # Non-regular file (directory) must be rejected
    with pytest.raises(ValueError, match="expected a regular file"):
        load_eval_jsonl(tmp_path)

    # Deterministic JSON nesting-depth guard (works consistently across Python 3.11-3.14+)
    deep_json = tmp_path / "deep.jsonl"
    deep_json.write_text("[" * 33 + "]" * 33 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"deep\.jsonl:1: JSON nesting depth exceeded"):
        load_eval_jsonl(deep_json)

    # Brackets inside JSON string literals (including escapes) must NOT false-positive
    bracket_str = tmp_path / "bracket_str.jsonl"
    bracket_payload = {
        "ref_text": '\\"' + "[" * 40 + "\\\\",
        "hyp_text": "{" * 40,
    }
    bracket_str.write_text(json.dumps(bracket_payload) + "\n", encoding="utf-8")
    loaded_brackets = load_eval_jsonl(bracket_str)
    assert len(loaded_brackets) == 1
    assert loaded_brackets[0].ref_text == bracket_payload["ref_text"]

    # Size, line-length, line-count, depth, and bool guards
    valid = tmp_path / "small.jsonl"
    valid.write_text('{"ref_text": "a", "hyp_text": "a"}\n' * 3, encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds limit"):
        load_eval_jsonl(valid, max_file_bytes=10)
    with pytest.raises(ValueError, match="line exceeds max_line_bytes"):
        load_eval_jsonl(valid, max_line_bytes=10)
    with pytest.raises(ValueError, match="line count exceeds limit"):
        load_eval_jsonl(valid, max_lines=2)
    with pytest.raises(ValueError, match="must be a positive int"):
        load_eval_jsonl(valid, max_lines=True)
    with pytest.raises(ValueError, match="must be a positive int"):
        load_eval_jsonl(valid, max_line_bytes=False)
    with pytest.raises(ValueError, match="must be a positive int"):
        load_eval_jsonl(valid, max_json_depth=True)
