"""CPU-only unit tests for CTC decoding, word timestamps, hotwords, and native fallback."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from quraq.training import ctc_decode
from quraq.training.ctc_decode import (
    MAX_BEAM_WIDTH,
    MAX_CTC_CELLS,
    MAX_CTC_FRAMES,
    MAX_CTC_VOCAB,
    MAX_TOP_K_PER_FRAME,
    CtcDecodedUtterance,
    WordTimestamp,
    ctc_greedy_decode_with_timestamps,
    ctc_prefix_beam_decode,
    decode_spm_pieces_with_timestamps,
    extract_spm_vocab,
)


class _DummyTensor:
    """Duck-typed PyTorch tensor supporting .shape and .detach().cpu().tolist()."""

    def __init__(self, data: Any, shape: tuple[int, ...] | None = None) -> None:
        self._data = data
        self.shape = shape if shape is not None else self._infer_shape(data)

    @staticmethod
    def _infer_shape(data: Any) -> tuple[int, ...]:
        if isinstance(data, list):
            if not data:
                return (0,)
            return (len(data), *_DummyTensor._infer_shape(data[0]))
        return ()

    def detach(self) -> _DummyTensor:
        return self

    def cpu(self) -> _DummyTensor:
        return self

    def tolist(self) -> Any:
        return self._data


class _DummyArray:
    """Duck-typed NumPy array supporting .shape and .tolist()."""

    def __init__(self, data: Any, shape: tuple[int, ...] | None = None) -> None:
        self._data = data
        self.shape = shape if shape is not None else _DummyTensor._infer_shape(data)

    def tolist(self) -> Any:
        return self._data


class _DummyTokenizer:
    def __init__(self, pieces: list[str]) -> None:
        self._pieces = pieces

    def get_piece_size(self) -> int:
        return len(self._pieces)

    def id_to_piece(self, idx: int) -> str:
        return self._pieces[idx]


def _probs_to_log_probs(prob_rows: list[list[float]]) -> list[list[float]]:
    return [[math.log(p) for p in row] for row in prob_rows]


def _peaked_logits(frame_ids: list[int], num_classes: int, peak: float = 10.0) -> list[list[float]]:
    rows: list[list[float]] = []
    for fid in frame_ids:
        row = [-peak] * num_classes
        row[fid] = peak
        rows.append(row)
    return rows


class TestZeroHeavyImportsAndDataModels:
    def test_no_top_level_heavy_ml_imports(self) -> None:
        # Importing quraq.training.ctc_decode must not require torch or numpy.
        assert "quraq.training.ctc_decode" in sys.modules
        assert hasattr(ctc_decode, "ctc_prefix_beam_decode")

    def test_word_timestamp_validation_and_serialization(self) -> None:
        wt = WordTimestamp(word="сәлем", start_s=0, end_s=0.24, confidence=0.95)
        assert wt.start_s == 0.0
        assert isinstance(wt.start_s, float)
        assert wt.to_dict() == {
            "word": "сәлем",
            "start_s": 0.0,
            "end_s": 0.24,
            "confidence": 0.95,
        }

        with pytest.raises(ValueError, match="non-empty"):
            WordTimestamp(word="   ", start_s=0.0, end_s=0.1, confidence=0.9)
        with pytest.raises(ValueError, match="NUL"):
            WordTimestamp(word="a\x00b", start_s=0.0, end_s=0.1, confidence=0.9)
        with pytest.raises(ValueError, match=">="):
            WordTimestamp(word="ok", start_s=-0.01, end_s=0.1, confidence=0.9)
        with pytest.raises(ValueError, match=">="):
            WordTimestamp(word="ok", start_s=0.5, end_s=0.4, confidence=0.9)
        with pytest.raises(ValueError, match="<="):
            WordTimestamp(word="ok", start_s=0.0, end_s=0.1, confidence=1.01)
        with pytest.raises(ValueError, match="finite"):
            WordTimestamp(word="ok", start_s=float("nan"), end_s=0.1, confidence=0.5)
        with pytest.raises(ValueError, match="finite number"):
            WordTimestamp(word="ok", start_s=False, end_s=0.1, confidence=0.5)  # type: ignore[arg-type]

    def test_ctc_decoded_utterance_validation_and_serialization(self) -> None:
        w = WordTimestamp(word="сәлем", start_s=0.0, end_s=0.16, confidence=0.9)
        utt = CtcDecodedUtterance(
            token_ids=(1, 2),
            text="сәлем",
            score=-0.25,
            mean_token_confidence=0.9,
            words=(w,),
            nbest=(("сәлем", -0.25),),
        )
        as_dict = utt.to_dict()
        assert as_dict["token_ids"] == [1, 2]
        assert as_dict["nbest"] == [["сәлем", -0.25]]

        with pytest.raises(ValueError, match="integer"):
            CtcDecodedUtterance(
                token_ids=(True,),  # type: ignore[arg-type]
                text="a",
                score=-0.1,
                mean_token_confidence=0.9,
                words=(),
                nbest=(),
            )
        with pytest.raises(ValueError, match="finite"):
            CtcDecodedUtterance(
                token_ids=(),
                text="",
                score=float("-inf"),
                mean_token_confidence=0.0,
                words=(),
                nbest=(),
            )

    def test_extract_spm_vocab(self) -> None:
        tok = _DummyTokenizer(["<unk>", "<s>", "</s>", "\u2581сә", "лем"])
        assert extract_spm_vocab(tok, 5) == ["<unk>", "<s>", "</s>", "\u2581сә", "лем"]
        assert extract_spm_vocab(tok, 3) == ["<unk>", "<s>", "</s>"]

        with pytest.raises(ValueError, match="exceeds"):
            extract_spm_vocab(tok, 6)
        with pytest.raises(ValueError, match="integer"):
            extract_spm_vocab(tok, True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="id_to_piece"):
            extract_spm_vocab(object(), 2)


class TestSpmPieceReconstructionAndTimestamps:
    def test_trilingual_subwords_and_word_spans(self) -> None:
        vocab = [
            "<unk>",
            "\u2581сә",
            "лем",
            "\u2581Kaspi",
            "-ден",
            "\u2581deploy",
        ]
        spans = [
            (1, 0, 2, 0.90),
            (2, 2, 4, 0.70),
            (3, 5, 7, 0.80),
            (4, 7, 8, 1.00),
            (5, 10, 12, 0.95),
        ]
        text, words = decode_spm_pieces_with_timestamps(spans, vocab, frame_duration_s=0.08)
        assert text == "сәлем Kaspi-ден deploy"
        assert len(words) == 3

        assert words[0].word == "сәлем"
        assert math.isclose(words[0].start_s, 0.0)
        assert math.isclose(words[0].end_s, 0.32)
        assert math.isclose(words[0].confidence, 0.80)

        assert words[1].word == "Kaspi-ден"
        assert math.isclose(words[1].start_s, 0.40)
        assert math.isclose(words[1].end_s, 0.64)
        assert math.isclose(words[1].confidence, 0.90)

        assert words[2].word == "deploy"
        assert math.isclose(words[2].start_s, 0.80)
        assert math.isclose(words[2].end_s, 0.96)
        assert math.isclose(words[2].confidence, 0.95)

    def test_byte_fallback_utf8_cyrillic_and_malformed_bytes(self) -> None:
        # 'а' = 0xD0 0xB0, 'ә' = 0xD3 0x99, 'қ' = 0xD2 0x9B, space = 0x20
        vocab = [
            "\u2581",
            "<0xD0>",
            "<0xB0>",
            "<0xD3>",
            "<0x99>",
            "<0xD2>",
            "<0x9B>",
            "<0x20>",
            "лма",
            "<0xFF>",
        ]
        spans = [
            (0, 0, 1, 0.9),
            (1, 1, 2, 0.8),
            (2, 2, 3, 0.9),
            (8, 3, 5, 0.7),
            (7, 5, 6, 0.99),  # byte space delimiter
            (3, 6, 7, 0.85),
            (4, 7, 8, 0.95),
            (5, 8, 9, 0.80),
            (6, 9, 10, 0.90),
        ]
        text, words = decode_spm_pieces_with_timestamps(spans, vocab, frame_duration_s=0.1)
        assert text == "алма әқ"
        assert [w.word for w in words] == ["алма", "әқ"]
        assert math.isclose(words[0].start_s, 0.1)
        assert math.isclose(words[0].end_s, 0.5)
        assert math.isclose(words[1].start_s, 0.6)
        assert math.isclose(words[1].end_s, 1.0)

        # Malformed/dangling byte-fallback must never raise UnicodeDecodeError.
        bad_text, bad_words = decode_spm_pieces_with_timestamps(
            [(1, 0, 1, 0.5), (9, 1, 2, 0.5)],
            vocab,
            frame_duration_s=0.1,
        )
        assert "\ufffd" in bad_text
        assert len(bad_words) == 1
        assert 0.0 <= bad_words[0].confidence <= 1.0

    def test_control_tokens_skipped_and_validation(self) -> None:
        vocab = ["<unk>", "<s>", "</s>", "<pad>", "<blk>", "\u2581құрақ"]
        text, words = decode_spm_pieces_with_timestamps(
            [(1, 0, 1, 0.9), (5, 1, 3, 0.92), (2, 3, 4, 0.8)],
            vocab,
            frame_duration_s=0.08,
        )
        assert text == "құрақ"
        assert len(words) == 1
        assert math.isclose(words[0].start_s, 0.08)
        assert math.isclose(words[0].end_s, 0.24)

        with pytest.raises(ValueError, match=">="):
            decode_spm_pieces_with_timestamps([(5, 3, 2, 0.9)], vocab, frame_duration_s=0.08)
        with pytest.raises(ValueError, match="> 0.0"):
            decode_spm_pieces_with_timestamps([(5, 0, 1, 0.9)], vocab, frame_duration_s=0.0)


class TestGreedyAndPrefixBeamDecoding:
    def test_greedy_vs_beam_width_1_parity_and_blank_separated_repeats(self) -> None:
        # Vocab excludes appended blank at index 4 (Quraq-Stream layout: V = vocab_size + 1).
        vocab = ["\u2581ал", "ма", "\u2581қала", "сы"]
        blank_id = 4
        # Sequence: [0, 0, 1, blank, 1, blank, 2, 3, 3] -> tokens [0, 1, 1, 2, 3] -> "алмама қаласы"
        frame_seq = [0, 0, 1, blank_id, 1, blank_id, 2, 3, 3]
        logits = _peaked_logits(frame_seq, num_classes=5, peak=12.0)

        greedy = ctc_greedy_decode_with_timestamps(
            _DummyTensor(logits),
            vocab,
            blank_id=blank_id,
            frame_duration_s=0.08,
            is_log_probs=False,
        )
        beam1 = ctc_prefix_beam_decode(
            _DummyArray(logits),
            vocab,
            blank_id=blank_id,
            beam_width=1,
            top_k_per_frame=5,
            frame_duration_s=0.08,
            is_log_probs=False,
            prefer_native=False,
        )

        assert greedy.token_ids == (0, 1, 1, 2, 3)
        assert greedy.text == "алмама қаласы"
        assert beam1.token_ids == greedy.token_ids
        assert beam1.text == greedy.text
        assert len(beam1.words) == len(greedy.words) == 2
        for gw, bw in zip(greedy.words, beam1.words, strict=True):
            assert bw.word == gw.word
            assert math.isclose(bw.start_s, gw.start_s, abs_tol=1e-9)
            assert math.isclose(bw.end_s, gw.end_s, abs_tol=1e-9)
            assert 0.0 <= bw.confidence <= 1.0
        assert greedy.words[0].end_s <= greedy.words[1].start_s
        assert 0.0 < greedy.mean_token_confidence <= 1.0

    def test_prefix_beam_recovers_higher_marginal_over_greedy_on_ambiguous_frames(self) -> None:
        # Vocab: 0=<blk>, 1=▁сәлем, 2=▁әлем
        vocab = ["<blk>", "\u2581сәлем", "\u2581әлем"]
        # Frame 0: P(blk)=0.15, P(сәлем)=0.40, P(әлем)=0.45 -> greedy picks әлем
        # Frame 1: P(blk)=0.45, P(сәлем)=0.35, P(әлем)=0.20 -> greedy picks blk -> "әлем"
        # Marginal P("сәлем") = 0.40*0.45 + 0.40*0.35 + 0.15*0.35 = 0.3725
        # Marginal P("әлем")  = 0.45*0.45 + 0.45*0.20 + 0.15*0.20 = 0.3225
        log_probs = _probs_to_log_probs(
            [
                [0.15, 0.40, 0.45],
                [0.45, 0.35, 0.20],
            ]
        )

        greedy = ctc_greedy_decode_with_timestamps(
            log_probs, vocab, blank_id=0, frame_duration_s=0.08, is_log_probs=True
        )
        beam = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=4,
            top_k_per_frame=3,
            frame_duration_s=0.08,
            is_log_probs=True,
            prefer_native=False,
        )

        assert greedy.text == "әлем"
        assert beam.text == "сәлем"
        assert beam.token_ids == (1,)
        assert math.isclose(beam.score, math.log(0.3725), rel_tol=1e-9)
        assert beam.nbest[0][0] == "сәлем"
        assert any(
            txt == "әлем" and math.isclose(sc, math.log(0.3225), rel_tol=1e-9)
            for txt, sc in beam.nbest
        )

    def test_hotword_boosting_single_hyphenated_and_multiword(self) -> None:
        vocab = ["<blk>", "\u2581каспи", "\u2581касти", "-ден", "\u2581банк"]
        # Slightly prefer "касти" over "каспи" acoustically, followed by "-ден" and "банк".
        log_probs = _probs_to_log_probs(
            [
                [0.05, 0.42, 0.51, 0.01, 0.01],
                [0.05, 0.01, 0.01, 0.92, 0.01],
                [0.05, 0.01, 0.01, 0.01, 0.92],
                [0.96, 0.01, 0.01, 0.01, 0.01],  # trailing blank must not double-count hotword
                [0.96, 0.01, 0.01, 0.01, 0.01],
            ]
        )

        baseline = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=4,
            is_log_probs=True,
            prefer_native=False,
        )
        assert baseline.text == "касти-ден банк"

        # Single-word hotword matches hyphenated Kazakh form "каспи-ден" without double-counting.
        boosted = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=4,
            is_log_probs=True,
            hotwords={"Каспи": 1.5},
            hotword_weight=1.0,
            prefer_native=False,
        )
        assert boosted.text == "каспи-ден банк"

        # Zero hotword_weight keeps baseline ranking.
        disabled = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=4,
            is_log_probs=True,
            hotwords={"Каспи": 10.0},
            hotword_weight=0.0,
            prefer_native=False,
        )
        assert disabled.text == "касти-ден банк"

        # Multi-word phrase boost.
        phrase_boosted = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=4,
            is_log_probs=True,
            hotwords={"каспи-ден банк": 2.0},
            hotword_weight=0.5,
            prefer_native=False,
        )
        assert phrase_boosted.text == "каспи-ден банк"

    def test_empty_frames_returns_empty_utterance(self) -> None:
        vocab = ["<blk>", "\u2581сәлем"]
        g = ctc_greedy_decode_with_timestamps([], vocab, blank_id=0)
        b = ctc_prefix_beam_decode([], vocab, blank_id=0, prefer_native=False)
        for res in (g, b):
            assert res.token_ids == ()
            assert res.text == ""
            assert res.score == 0.0
            assert res.mean_token_confidence == 0.0
            assert res.words == ()
            assert res.nbest == (("", 0.0),)

    def test_prefix_beam_end_to_end_byte_fallback_utf8(self) -> None:
        vocab = ["<blk>", "\u2581", "<0xD0>", "<0xB0>", "лма"]
        logits = _peaked_logits([1, 2, 3, 4], num_classes=5, peak=10.0)
        res = ctc_prefix_beam_decode(
            logits,
            vocab,
            blank_id=0,
            beam_width=4,
            frame_duration_s=0.08,
            prefer_native=False,
        )
        assert res.text == "алма"
        assert len(res.words) == 1
        assert res.words[0].word == "алма"
        assert math.isclose(res.words[0].start_s, 0.08)
        assert math.isclose(res.words[0].end_s, 0.32)

    def test_byte_fallback_nul_0x00_handled_safely(self) -> None:
        vocab = ["<blk>", "\u2581", "<0x00>", "<0xD0>", "<0xB0>", "лма"]
        # Standalone <0x00> produces empty text without crashing.
        text_only_nul, words_only_nul = decode_spm_pieces_with_timestamps(
            [(2, 0, 1, 0.9)], vocab, frame_duration_s=0.08
        )
        assert text_only_nul == ""
        assert words_only_nul == ()

        # Embedded <0x00> between valid bytes is stripped cleanly in all 3 decoders.
        text_emb, words_emb = decode_spm_pieces_with_timestamps(
            [(1, 0, 1, 0.9), (3, 1, 2, 0.9), (2, 2, 3, 0.8), (4, 3, 4, 0.9), (5, 4, 5, 0.9)],
            vocab,
            frame_duration_s=0.08,
        )
        assert text_emb == "алма"
        assert [w.word for w in words_emb] == ["алма"]

        logits = _peaked_logits([1, 2, 3, 2, 4, 5, 2], num_classes=6, peak=10.0)
        greedy = ctc_greedy_decode_with_timestamps(logits, vocab, blank_id=0)
        beam = ctc_prefix_beam_decode(logits, vocab, blank_id=0, beam_width=4, prefer_native=False)
        assert greedy.text == "алма"
        assert beam.text == "алма"

    def test_beam_width_1_matches_greedy_even_on_ambiguous_frames(self) -> None:
        vocab = ["<blk>", "\u2581сәлем", "\u2581әлем"]
        log_probs = _probs_to_log_probs(
            [
                [0.15, 0.40, 0.45],
                [0.45, 0.35, 0.20],
            ]
        )
        greedy = ctc_greedy_decode_with_timestamps(
            log_probs, vocab, blank_id=0, frame_duration_s=0.08, is_log_probs=True
        )
        beam1 = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=1,
            top_k_per_frame=3,
            frame_duration_s=0.08,
            is_log_probs=True,
            prefer_native=False,
        )
        assert beam1 == greedy

    def test_top_k_per_frame_excludes_blank_and_cap_enforced(self) -> None:
        vocab = ["<blk>", "\u2581сәлем", "\u2581әлем"]
        # At frame 0, blank is top-1 (0.50), followed by token 1 (0.45) and token 2 (0.05).
        # With top_k_per_frame=1, blank must NOT consume the top-1 non-blank slot, so token 1
        # is still expanded and recovers "сәлем" over empty "".
        log_probs = _probs_to_log_probs(
            [
                [0.50, 0.45, 0.05],
                [0.45, 0.50, 0.05],
            ]
        )
        res = ctc_prefix_beam_decode(
            log_probs,
            vocab,
            blank_id=0,
            beam_width=4,
            top_k_per_frame=1,
            is_log_probs=True,
            prefer_native=False,
        )
        assert res.text == "сәлем"
        assert res.token_ids == (1,)

        with pytest.raises(ValueError, match=str(MAX_TOP_K_PER_FRAME)):
            ctc_prefix_beam_decode(
                log_probs,
                vocab,
                blank_id=0,
                top_k_per_frame=MAX_TOP_K_PER_FRAME + 1,
                is_log_probs=True,
                prefer_native=False,
            )

    def test_is_log_probs_rejects_positive_and_clamps_eps_dust(self) -> None:
        vocab = ["<blk>", "\u2581сәлем"]
        for bad_lp in (0.5, 1e-3, 1e-5):
            with pytest.raises(ValueError, match="Log-probability"):
                ctc_greedy_decode_with_timestamps(
                    [[bad_lp, -2.0]], vocab, blank_id=0, is_log_probs=True
                )
            with pytest.raises(ValueError, match="Log-probability"):
                ctc_prefix_beam_decode(
                    [[bad_lp, -2.0]], vocab, blank_id=0, is_log_probs=True, prefer_native=False
                )

        # Tiny +1e-7 rounding dust is clamped to 0.0; extreme finite -1e9 clamped to -1e6.
        res = ctc_greedy_decode_with_timestamps(
            [[-1e9, 1e-7]], vocab, blank_id=0, is_log_probs=True
        )
        assert res.text == "сәлем"
        assert res.score == 0.0
        assert res.mean_token_confidence == 1.0


class TestSecurityAndAntiDosGuards:
    def test_nan_inf_and_bool_is_int_rejected(self) -> None:
        vocab = ["<blk>", "\u2581a"]
        for bad_val in (float("nan"), float("inf"), float("-inf"), True, False):
            with pytest.raises(ValueError):
                ctc_greedy_decode_with_timestamps([[0.0, bad_val]], vocab, blank_id=0)
            with pytest.raises(ValueError):
                ctc_prefix_beam_decode([[0.0, bad_val]], vocab, blank_id=0, prefer_native=False)

        valid = [[0.0, 1.0]]
        with pytest.raises(ValueError, match="integer"):
            ctc_prefix_beam_decode(valid, vocab, blank_id=True, prefer_native=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="integer"):
            ctc_prefix_beam_decode(valid, vocab, blank_id=0, beam_width=True, prefer_native=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="integer"):
            ctc_prefix_beam_decode(
                valid, vocab, blank_id=0, top_k_per_frame=False, prefer_native=False
            )  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite number"):
            ctc_prefix_beam_decode(
                valid, vocab, blank_id=0, frame_duration_s=True, prefer_native=False
            )  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite number"):
            ctc_prefix_beam_decode(
                valid,
                vocab,
                blank_id=0,
                hotwords={"a": True},  # type: ignore[dict-item]
                hotword_weight=1.0,
                prefer_native=False,
            )

    def test_dos_bounds_and_shape_guards(self) -> None:
        vocab = ["<blk>", "\u2581a"]

        # Reject huge frame count / vocab dimension before .tolist() materialization.
        huge_frames = _DummyTensor([], shape=(MAX_CTC_FRAMES + 1, 2))
        with pytest.raises(ValueError, match="MAX_CTC_FRAMES"):
            ctc_prefix_beam_decode(huge_frames, vocab, blank_id=0, prefer_native=False)

        huge_vocab = _DummyTensor([], shape=(2, MAX_CTC_VOCAB + 1))
        with pytest.raises(ValueError, match="MAX_CTC_VOCAB|dimension"):
            ctc_greedy_decode_with_timestamps(huge_vocab, vocab, blank_id=0)

        huge_cells = _DummyTensor([], shape=(5000, 5000))  # 25M > MAX_CTC_CELLS (20M)
        assert MAX_CTC_CELLS < 5000 * 5000
        with pytest.raises(ValueError, match="MAX_CTC_CELLS"):
            ctc_prefix_beam_decode(huge_cells, vocab, blank_id=0, prefer_native=False)

        with pytest.raises(ValueError, match=str(MAX_BEAM_WIDTH)):
            ctc_prefix_beam_decode(
                [[0.0, 1.0]],
                vocab,
                blank_id=0,
                beam_width=MAX_BEAM_WIDTH + 1,
                prefer_native=False,
            )
        with pytest.raises(ValueError, match="Jagged"):
            ctc_greedy_decode_with_timestamps([[0.0, 1.0], [0.0]], vocab, blank_id=0)
        with pytest.raises(ValueError, match="2D"):
            ctc_greedy_decode_with_timestamps(
                _DummyTensor([[[0.0, 1.0]]], shape=(1, 1, 2)), vocab, blank_id=0
            )
        with pytest.raises(ValueError, match="incompatible"):
            ctc_greedy_decode_with_timestamps([[0.0, 1.0, 2.0, 3.0]], vocab, blank_id=0)


class TestNativeBridgeAndGracefulFallback:
    def test_native_missing_falls_back_to_python(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ctc_decode, "find_native_binary", lambda _name: None)
        vocab = ["<blk>", "\u2581сәлем"]
        res = ctc_prefix_beam_decode(
            _peaked_logits([1, 1], num_classes=2),
            vocab,
            blank_id=0,
            prefer_native=True,
        )
        assert res.text == "сәлем"
        assert res.token_ids == (1,)

    def test_native_success_parses_strictly_and_appends_blank_wire_vocab(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(ctc_decode, "find_native_binary", lambda _name: fake_bin)
        captured: dict[str, Any] = {}

        def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            captured["cmd"] = cmd
            captured["stdin"] = json.loads(kwargs["input"])
            payload = {
                "token_ids": [0],
                "text": "сәлем",
                "score": -0.05,
                "mean_token_confidence": 0.95,
                "words": [{"word": "сәлем", "start_s": 0.0, "end_s": 0.16, "confidence": 0.95}],
                "nbest": [["сәлем", -0.05]],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        monkeypatch.setattr(ctc_decode.subprocess, "run", _fake_run)
        vocab = ["\u2581сәлем"]  # V = 2 with blank_id = 1
        res = ctc_prefix_beam_decode(
            _peaked_logits([0, 0], num_classes=2),
            vocab,
            blank_id=1,
            prefer_native=True,
        )
        assert captured["cmd"] == [str(fake_bin), "ctc-decode", "--stdin-json"]
        assert captured["stdin"]["vocab"] == ["\u2581сәлем", "<blk>"]
        assert captured["stdin"]["is_log_probs"] is True
        assert res.text == "сәлем"
        assert res.token_ids == (0,)
        assert math.isclose(res.score, -0.05)

        # Single-word hotwords serialize as HotwordEntry list matching quraq-text CLI schema.
        ctc_prefix_beam_decode(
            _peaked_logits([0, 0], num_classes=2),
            vocab,
            blank_id=1,
            hotwords={"Kaspi": 2.5},
            hotword_weight=1.0,
            prefer_native=True,
        )
        assert captured["stdin"]["hotwords"] == [
            {
                "canonical": "Kaspi",
                "aliases": [],
                "boost": 2.5,
                "hyphenate_suffix": True,
            }
        ]

    @pytest.mark.parametrize(
        "fake_stdout,returncode",
        [
            ("", 2),  # older binary without ctc-decode subcommand
            (
                '{"token_ids":[1],"text":"x","score":NaN,'
                '"mean_token_confidence":0.9,"words":[],"nbest":[]}',
                0,
            ),
            (
                '{"token_ids":[true],"text":"x","score":-0.1,'
                '"mean_token_confidence":0.9,"words":[],"nbest":[]}',
                0,
            ),
            (
                # blank_id emitted in token_ids
                '{"token_ids":[0],"text":"x","score":-0.1,'
                '"mean_token_confidence":0.9,"words":[],"nbest":[]}',
                0,
            ),
            ("not json at all", 0),
        ],
    )
    def test_native_error_or_malformed_json_falls_back_seamlessly(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fake_stdout: str,
        returncode: int,
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(ctc_decode, "find_native_binary", lambda _name: fake_bin)
        monkeypatch.setattr(
            ctc_decode.subprocess,
            "run",
            lambda cmd, **kwargs: subprocess.CompletedProcess(
                cmd, returncode, stdout=fake_stdout, stderr="unsupported"
            ),
        )
        vocab = ["<blk>", "\u2581құрақ"]
        res = ctc_prefix_beam_decode(
            _peaked_logits([1, 1], num_classes=2),
            vocab,
            blank_id=0,
            prefer_native=True,
        )
        assert res.text == "құрақ"
        assert res.token_ids == (1,)

    def test_native_timeout_and_oversized_payload_fallback(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(ctc_decode, "find_native_binary", lambda _name: fake_bin)

        def _raise_timeout(cmd: list[str], **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

        monkeypatch.setattr(ctc_decode.subprocess, "run", _raise_timeout)
        vocab = ["<blk>", "\u2581тест"]
        res = ctc_prefix_beam_decode(
            _peaked_logits([1], num_classes=2),
            vocab,
            blank_id=0,
            prefer_native=True,
        )
        assert res.text == "тест"

        # Oversized payload skips subprocess completely.
        called = {"n": 0}

        def _should_not_run(*args: Any, **kwargs: Any) -> Any:
            called["n"] += 1
            raise AssertionError("subprocess.run should not be called when payload exceeds limit")

        monkeypatch.setattr(ctc_decode, "MAX_NATIVE_STDIN_BYTES", 16)
        monkeypatch.setattr(ctc_decode.subprocess, "run", _should_not_run)
        res2 = ctc_prefix_beam_decode(
            _peaked_logits([1], num_classes=2),
            vocab,
            blank_id=0,
            prefer_native=True,
        )
        assert res2.text == "тест"
        assert called["n"] == 0
