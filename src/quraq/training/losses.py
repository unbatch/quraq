"""Pure-Python reference implementations of Quraq code-switching loss primitives."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

FRAME_LID_SIL: int = 0
FRAME_LID_KK: int = 1
FRAME_LID_RU: int = 2
FRAME_LID_EN: int = 3
FRAME_LID_MIXED_INTRA_WORD: int = 4
IGNORE_INDEX: int = -100

INTRA_WORD_MORPH_TYPES: frozenset[str] = frozenset(
    {
        "ru_root_kk_sfx",
        "en_root_kk_sfx",
        "en_root_ru_sfx",
        "kk_root_ru_sfx",
    }
)

IGNORED_MORPH_TYPES: frozenset[str] = frozenset({"none", "other"})

LANG_TO_FRAME_LID: Mapping[str, int] = {
    "kk": FRAME_LID_KK,
    "ru": FRAME_LID_RU,
    "en": FRAME_LID_EN,
}


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {result}.")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


@dataclass(frozen=True, slots=True)
class WordSpan:
    """Word-level timestamp and linguistic metadata span for Frame-LID targets."""

    start_s: float
    end_s: float
    lang: str | None
    cs_active: bool = True
    morph_type: str = "kk_pure"


def compute_subword_normalized_cs_weights(
    is_switch_boundary: Sequence[bool],
    is_intra_word_hybrid: Sequence[bool],
    subwords_per_word: Sequence[int],
    *,
    switch_lambda: float = 2.0,
    intra_word_lambda: float = 3.0,
) -> list[float]:
    """Compute subword-normalized Cross-Entropy loss weights for AED / Speech-LLM.

    Formula:
        For word i with effective word weight:
            w_i = max(
                1.0,
                switch_lambda if is_switch_boundary[i] else 1.0,
                intra_word_lambda if is_intra_word_hybrid[i] else 1.0,
            )
        and k_i = subwords_per_word[i] >= 1, each subword token belonging to word i
        receives weight:
            token_weight = w_i / k_i

    Invariant:
        The sum of token weights across all k_i subwords of word i equals w_i
        regardless of subword fertility k_i, preventing a 5-subword hybrid or EN term
        from exerting 5x total gradient relative to a 1-subword word.
    """
    n_words = len(subwords_per_word)
    if len(is_switch_boundary) != n_words or len(is_intra_word_hybrid) != n_words:
        raise ValueError(
            "is_switch_boundary, is_intra_word_hybrid, and subwords_per_word "
            "must have the same length."
        )
    sw_lam = _require_finite_float(switch_lambda, "switch_lambda", min_value=1.0)
    iw_lam = _require_finite_float(intra_word_lambda, "intra_word_lambda", min_value=1.0)

    weights: list[float] = []
    for idx, (is_sw, is_iw, raw_k) in enumerate(
        zip(is_switch_boundary, is_intra_word_hybrid, subwords_per_word, strict=True)
    ):
        k_subwords = _require_int(raw_k, f"subwords_per_word[{idx}]", min_value=1)
        word_weight = 1.0
        if is_sw:
            word_weight = max(word_weight, sw_lam)
        if is_iw:
            word_weight = max(word_weight, iw_lam)
        per_subword_weight = word_weight / float(k_subwords)
        weights.extend([per_subword_weight] * k_subwords)
    return weights


def compute_utterance_cmi_weight(
    cmi: float,
    n_switches: int,
    has_intra_word: bool,
    max_weight: float = 3.0,
) -> float:
    """Compute bounded utterance-level code-switching weight for TDT / RNN-T / CTC.

    Lattice losses (TDT, RNN-T, CTC) cannot apply naive per-token weights; instead,
    each utterance receives a smooth scalar weight in ``[1.0, max_weight]`` driven by
    its Code-Mixing Index (CMI in ``[0, 100]``), switch-point count, and presence of
    intra-word morphological hybrids.
    """
    cmi_val = _require_finite_float(cmi, "cmi", min_value=0.0, max_value=100.0)
    switches_val = _require_int(n_switches, "n_switches", min_value=0)
    max_w = _require_finite_float(max_weight, "max_weight", min_value=1.0)

    cmi_bonus = (cmi_val / 50.0) * 0.8
    switch_bonus = 0.25 * math.log1p(float(switches_val))
    intra_word_bonus = 0.5 if has_intra_word else 0.0
    raw_weight = 1.0 + cmi_bonus + switch_bonus + intra_word_bonus
    return min(max_w, max(1.0, raw_weight))


def _resolve_word_lid_label(word: WordSpan, ignore_index: int) -> int:
    morph = word.morph_type.strip().lower()
    if morph in IGNORED_MORPH_TYPES or not word.cs_active:
        return ignore_index
    if morph in INTRA_WORD_MORPH_TYPES:
        return FRAME_LID_MIXED_INTRA_WORD
    if word.lang is None:
        return ignore_index
    return LANG_TO_FRAME_LID.get(word.lang.strip().lower(), ignore_index)


def build_frame_lid_targets(
    words: Sequence[WordSpan],
    num_frames: int,
    frame_rate_hz: float = 25.0,
    *,
    boundary_jitter_frames: int = 1,
    ignore_index: int = IGNORE_INDEX,
) -> list[int]:
    """Convert word-level timestamps and tags into frame-level LID class IDs.

    Class mapping:
        0    = silence / non-speech
        1    = Kazakh (kk)
        2    = Russian (ru)
        3    = English (en)
        4    = mixed intra-word hybrid (ru_root_kk_sfx, en_root_kk_sfx,
               en_root_ru_sfx, kk_root_ru_sfx) across the full word span
        -100 = IGNORE_INDEX (none, other, cs_active=False, unknown lang,
               order-independent conflicting overlapping spans, and
               ±boundary_jitter_frames around actual in-range word boundaries)
    """
    n_frames = _require_int(num_frames, "num_frames", min_value=0)
    rate_hz = _require_finite_float(frame_rate_hz, "frame_rate_hz", min_value=0.0, strict_min=True)
    jitter = _require_int(boundary_jitter_frames, "boundary_jitter_frames", min_value=0)
    ign_idx = _require_int(ignore_index, "ignore_index")

    # Track frame ownership deterministically: None = unassigned (silence),
    # matching overlaps preserve the shared label, conflicting overlaps resolve to ign_idx.
    assigned: list[int | None] = [None] * n_frames
    real_boundaries: set[int] = set()

    for idx, word in enumerate(words):
        start_s = _require_finite_float(word.start_s, f"words[{idx}].start_s", min_value=0.0)
        end_s = _require_finite_float(word.end_s, f"words[{idx}].end_s", min_value=0.0)
        if end_s < start_s:
            raise ValueError(
                f"words[{idx}] has invalid span [{start_s}, {end_s}]: "
                f"expected 0 <= start_s <= end_s."
            )

        scaled_start = start_s * rate_hz
        scaled_end = end_s * rate_hz
        if not math.isfinite(scaled_start) or not math.isfinite(scaled_end):
            raise ValueError(
                f"words[{idx}] scaled frame indices overflowed for frame_rate_hz={rate_hz}."
            )

        raw_start_f = int(math.floor(round(scaled_start, 9)))
        raw_end_f = int(math.ceil(round(scaled_end, 9)))
        start_f = max(0, raw_start_f)
        end_f = min(n_frames, raw_end_f)
        if start_f >= end_f:
            continue

        label = _resolve_word_lid_label(word, ignore_index=ign_idx)
        for frame_idx in range(start_f, end_f):
            existing = assigned[frame_idx]
            if existing is None:
                assigned[frame_idx] = label
            elif existing != label:
                assigned[frame_idx] = ign_idx

        # Record only true word boundaries that actually fall within [0, n_frames]
        # (never create phantom boundary masks when a span is truncated past n_frames).
        if 0 <= raw_start_f <= n_frames:
            real_boundaries.add(raw_start_f)
        if 0 <= raw_end_f <= n_frames:
            real_boundaries.add(raw_end_f)

    targets: list[int] = [FRAME_LID_SIL if val is None else val for val in assigned]

    if jitter > 0:
        for boundary in real_boundaries:
            mask_lo = max(0, boundary - jitter)
            mask_hi = min(n_frames, boundary + jitter)
            for frame_idx in range(mask_lo, mask_hi):
                targets[frame_idx] = ign_idx

    return targets


def weighted_average_loss(
    per_item_losses: Sequence[float],
    weights: Sequence[float],
) -> float:
    """Compute normalized weighted mean loss in pure Python."""
    if len(per_item_losses) != len(weights):
        raise ValueError("per_item_losses and weights must have identical lengths.")
    if not per_item_losses:
        raise ValueError("per_item_losses must not be empty.")
    total_weight = 0.0
    weighted_sum = 0.0
    for idx, (raw_loss, raw_weight) in enumerate(zip(per_item_losses, weights, strict=True)):
        loss_val = _require_finite_float(raw_loss, f"per_item_losses[{idx}]")
        weight = _require_finite_float(raw_weight, f"weights[{idx}]", min_value=0.0)
        weighted_sum += loss_val * weight
        total_weight += weight
    if not math.isfinite(weighted_sum) or not math.isfinite(total_weight):
        raise ValueError("Weighted loss accumulation overflowed to a non-finite value.")
    if total_weight <= 0.0:
        raise ValueError("Sum of weights must be > 0.")
    result = weighted_sum / total_weight
    if not math.isfinite(result):
        raise ValueError("Weighted average loss overflowed to a non-finite value.")
    return result
