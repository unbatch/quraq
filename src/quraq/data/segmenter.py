"""3-tier cascading re-segmentation for long audio windows with CS switch-point protection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from quraq.data.manifest import AudioManifestEntry, WordSpan


class SegmentationError(ValueError):
    """Raised when an audio window cannot be safely re-segmented."""


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    """Parameters governing 3-tier cascading re-segmentation."""

    max_duration_s: float = 28.0
    min_duration_s: float = 2.0
    tier1_pause_s: float = 0.35
    tier2_pause_s: float = 0.15
    tier3_min_split_s: float = 20.0
    boundary_pad_s: float = 0.15
    trim_outer_silence: bool = False
    sentence_end_chars: tuple[str, ...] = (".", "?", "!")

    def __post_init__(self) -> None:
        float_fields = (
            ("max_duration_s", self.max_duration_s),
            ("min_duration_s", self.min_duration_s),
            ("tier1_pause_s", self.tier1_pause_s),
            ("tier2_pause_s", self.tier2_pause_s),
            ("tier3_min_split_s", self.tier3_min_split_s),
            ("boundary_pad_s", self.boundary_pad_s),
        )
        for name, val in float_fields:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number.")
        if self.max_duration_s <= 0.0:
            raise ValueError("max_duration_s must be > 0.")
        if self.min_duration_s <= 0.0:
            raise ValueError("min_duration_s must be > 0.")
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError("min_duration_s must be strictly less than max_duration_s.")
        if self.tier1_pause_s < 0.0 or self.tier2_pause_s < 0.0:
            raise ValueError("Pause thresholds must be >= 0.")
        if self.tier1_pause_s < self.tier2_pause_s:
            raise ValueError("tier1_pause_s must be >= tier2_pause_s.")
        if self.tier3_min_split_s <= 0.0 or self.tier3_min_split_s > self.max_duration_s:
            raise ValueError("tier3_min_split_s must be in (0, max_duration_s].")
        if self.boundary_pad_s < 0.0:
            raise ValueError("boundary_pad_s must be >= 0.")


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """Re-segmented entries plus diagnostics about split tiers and CS-boundary preservation."""

    segments: tuple[AudioManifestEntry, ...]
    tiers_used: tuple[int, ...]
    cs_boundaries_skipped: int
    cs_boundaries_broken: int


def _norm_lang(lang: str | None) -> str | None:
    if lang is None:
        return None
    norm = lang.strip().lower()
    return norm if norm else None


def is_cs_switch_pair(left: WordSpan, right: WordSpan) -> bool:
    """Return True if ``(left, right)`` is an adjacent ``cs_active`` code-switch pair."""
    left_lang = _norm_lang(left.lang) if left.cs_active else None
    right_lang = _norm_lang(right.lang) if right.cs_active else None
    return left_lang is not None and right_lang is not None and left_lang != right_lang


def _precompute_flanking_cs_langs(
    words: Sequence[WordSpan],
) -> tuple[list[str | None], list[str | None]]:
    """Precompute nearest left (<= i) and nearest right (>= i) ``cs_active`` languages."""
    n = len(words)
    nearest_left: list[str | None] = [None] * n
    nearest_right: list[str | None] = [None] * n

    last_lang: str | None = None
    for i in range(n):
        w = words[i]
        if w.cs_active:
            nl = _norm_lang(w.lang)
            if nl is not None:
                last_lang = nl
        nearest_left[i] = last_lang

    next_lang: str | None = None
    for i in range(n - 1, -1, -1):
        w = words[i]
        if w.cs_active:
            nl = _norm_lang(w.lang)
            if nl is not None:
                next_lang = nl
        nearest_right[i] = next_lang

    return nearest_left, nearest_right


def _is_protected_cs_gap(
    gap_idx: int,
    nearest_left: Sequence[str | None],
    nearest_right: Sequence[str | None],
) -> bool:
    """Return True if splitting at ``gap_idx`` separates flanking ``cs_active`` languages."""
    left_lang = nearest_left[gap_idx]
    right_lang = nearest_right[gap_idx + 1]
    return left_lang is not None and right_lang is not None and left_lang != right_lang


def _ends_with_sentence_punct(word: WordSpan, sentence_end_chars: tuple[str, ...]) -> bool:
    stripped = word.text.rstrip("\"'»)]}")
    return bool(stripped) and stripped.endswith(sentence_end_chars)


def _is_speaker_boundary(left: WordSpan, right: WordSpan) -> bool:
    return left.speaker is not None and right.speaker is not None and left.speaker != right.speaker


def _gap_midpoint(left: WordSpan, right: WordSpan) -> float:
    if right.start >= left.end:
        return (left.end + right.start) * 0.5
    return left.end


def _gap_duration(left: WordSpan, right: WordSpan) -> float:
    return max(0.0, right.start - left.end)


def _choose_split_index(
    words: tuple[WordSpan, ...],
    start_idx: int,
    seg_start_s: float,
    total_end_s: float,
    config: SegmenterConfig,
    nearest_left: Sequence[str | None],
    nearest_right: Sequence[str | None],
) -> tuple[int, int, bool, int]:
    """Select the optimal word index ``split_after`` for the current sub-window.

    Returns:
        ``(split_after_idx, tier_used, broke_cs_boundary, skipped_cs_candidates)``
    """
    n_words = len(words)
    if start_idx >= n_words - 1:
        raise SegmentationError(
            f"Cannot split at word index {start_idx} of {n_words}: no subsequent word exists."
        )

    feasible: list[int] = []
    for idx in range(start_idx, n_words - 1):
        cut_s = _gap_midpoint(words[idx], words[idx + 1])
        seg_dur = cut_s - seg_start_s
        if seg_dur > config.max_duration_s:
            break
        if seg_dur >= config.min_duration_s:
            feasible.append(idx)

    # Edge case: even splitting after the first word is < min_duration_s, or word[start_idx]
    # ends past max_duration_s.
    if not feasible:
        first_cut = _gap_midpoint(words[start_idx], words[start_idx + 1])
        if first_cut - seg_start_s > config.max_duration_s:
            raise SegmentationError(
                f"Single word at index {start_idx} ({words[start_idx].text!r}) exceeds "
                f"max_duration_s={config.max_duration_s}."
            )
        for idx in range(start_idx, n_words - 1):
            cut_s = _gap_midpoint(words[idx], words[idx + 1])
            if cut_s - seg_start_s <= config.max_duration_s:
                feasible.append(idx)
            else:
                break
        if not feasible:
            raise SegmentationError(
                "Unable to find any feasible split boundary within max_duration_s."
            )

    # CRITICAL INVARIANT: Never split across flanking cs_active different-language words
    # (even across intervening non-cs_active fillers/names) unless NO safe gap exists.
    safe_candidates = [
        i for i in feasible if not _is_protected_cs_gap(i, nearest_left, nearest_right)
    ]
    skipped_cs = len(feasible) - len(safe_candidates)
    if safe_candidates:
        pool = safe_candidates
        broke_cs = False
    else:
        pool = feasible
        broke_cs = True

    # Prefer candidates that do not leave an orphan tail < min_duration_s when avoidable.
    non_orphan = [
        i
        for i in pool
        if (total_end_s - _gap_midpoint(words[i], words[i + 1])) >= config.min_duration_s
    ]
    if non_orphan:
        pool = non_orphan

    effective_tier3_min = min(config.tier3_min_split_s, config.max_duration_s * 0.75)

    def _seg_dur(idx: int) -> float:
        return _gap_midpoint(words[idx], words[idx + 1]) - seg_start_s

    # Tier 1: inter-word pause >= tier1_pause_s (default 0.35 s).
    tier1 = [i for i in pool if _gap_duration(words[i], words[i + 1]) >= config.tier1_pause_s]
    if tier1:
        tier1_preferred = [i for i in tier1 if _seg_dur(i) >= effective_tier3_min]
        candidates = tier1_preferred or tier1
        chosen = max(
            candidates,
            key=lambda i: (
                int(
                    _ends_with_sentence_punct(words[i], config.sentence_end_chars)
                    or _is_speaker_boundary(words[i], words[i + 1])
                ),
                round(_seg_dur(i), 6),
                round(_gap_duration(words[i], words[i + 1]), 6),
            ),
        )
        return chosen, 1, broke_cs, skipped_cs

    # Tier 2: inter-word pause >= tier2_pause_s (default 0.15 s) at sentence punctuation
    # or speaker boundary.
    tier2 = [
        i
        for i in pool
        if _gap_duration(words[i], words[i + 1]) >= config.tier2_pause_s
        and (
            _ends_with_sentence_punct(words[i], config.sentence_end_chars)
            or _is_speaker_boundary(words[i], words[i + 1])
        )
    ]
    if tier2:
        tier2_preferred = [i for i in tier2 if _seg_dur(i) >= effective_tier3_min]
        candidates = tier2_preferred or tier2
        chosen = max(
            candidates,
            key=lambda i: (
                int(_is_speaker_boundary(words[i], words[i + 1])),
                round(_seg_dur(i), 6),
                round(_gap_duration(words[i], words[i + 1]), 6),
            ),
        )
        return chosen, 2, broke_cs, skipped_cs

    # Tier 3: longest inter-word gap inside [tier3_min_split_s, max_duration_s] (fallback: pool).
    tier3_window = [i for i in pool if _seg_dur(i) >= config.tier3_min_split_s]
    candidates = tier3_window or pool
    chosen = max(
        candidates,
        key=lambda i: (
            round(_gap_duration(words[i], words[i + 1]), 6),
            round(_seg_dur(i), 6),
        ),
    )
    return chosen, 3, broke_cs, skipped_cs


def _build_sub_entry(
    parent: AudioManifestEntry,
    sub_words: tuple[WordSpan, ...],
    *,
    seg_idx: int,
    seg_start_s: float,
    seg_end_s: float,
    split_tier: int,
    broke_cs_boundary: bool,
) -> AudioManifestEntry:
    sub_duration_s = round(seg_end_s - seg_start_s, 6)
    if sub_duration_s <= 0.0:
        raise SegmentationError(
            f"Computed non-positive sub-segment duration ({sub_duration_s}) for {parent.id}."
        )

    base_parent_start = parent.parent_start_s if parent.parent_start_s is not None else 0.0

    rebased_words: list[WordSpan] = []
    for w in sub_words:
        new_start = max(0.0, round(w.start - seg_start_s, 6))
        new_end = min(sub_duration_s, round(w.end - seg_start_s, 6))
        if new_end < new_start:
            new_end = new_start
        # Align parent_start/parent_end with parent's coordinate frame when absent.
        w_parent_start = (
            w.parent_start if w.parent_start is not None else round(base_parent_start + w.start, 6)
        )
        w_parent_end = (
            w.parent_end if w.parent_end is not None else round(base_parent_start + w.end, 6)
        )
        rebased_words.append(
            WordSpan(
                text=w.text,
                start=new_start,
                end=new_end,
                lang=w.lang,
                cs_active=w.cs_active,
                morph_type=w.morph_type,
                speaker=w.speaker,
                token_type=w.token_type,
                parent_start=w_parent_start,
                parent_end=w_parent_end,
            )
        )

    word_speakers = tuple(dict.fromkeys(w.speaker for w in sub_words if w.speaker is not None))
    sub_speakers = word_speakers if word_speakers else parent.speakers

    sub_parent_start = round(base_parent_start + seg_start_s, 6)
    sub_parent_end = round(base_parent_start + seg_end_s, 6)
    sub_audio_offset = round(parent.audio_offset_s + seg_start_s, 6)

    sub_meta = dict(parent.metadata)
    sub_meta["segment_index"] = seg_idx
    sub_meta["split_tier"] = split_tier
    sub_meta["broke_cs_boundary"] = broke_cs_boundary

    sub_text = " ".join(w.text for w in sub_words) if sub_words else parent.text

    return AudioManifestEntry(
        id=f"{parent.id}_seg{seg_idx:04d}",
        audio_path=parent.audio_path,
        duration_s=sub_duration_s,
        text=sub_text,
        sample_rate_hz=parent.sample_rate_hz,
        split=parent.split,
        dataset=parent.dataset,
        language=parent.language,
        speakers=sub_speakers,
        words=tuple(rebased_words),
        speech_start_s=rebased_words[0].start if rebased_words else 0.0,
        speech_end_s=rebased_words[-1].end if rebased_words else sub_duration_s,
        parent_id=parent.parent_id or parent.id,
        parent_start_s=sub_parent_start,
        parent_end_s=sub_parent_end,
        video_id=parent.video_id,
        channel=parent.channel,
        audio_offset_s=sub_audio_offset,
        metadata=sub_meta,
    )


def resegment_entry_with_report(
    entry: AudioManifestEntry,
    config: SegmenterConfig | None = None,
) -> SegmentationResult:
    """Re-segment an ``AudioManifestEntry`` to <= ``max_duration_s`` with full diagnostics."""
    cfg = config or SegmenterConfig()

    # Compute optional outer silence trim bounds while never clipping words or exceeding duration.
    window_start_s = 0.0
    window_end_s = entry.duration_s
    if cfg.trim_outer_silence:
        if entry.speech_start_s is not None:
            trim_start = max(0.0, entry.speech_start_s - cfg.boundary_pad_s)
            if entry.words:
                trim_start = min(trim_start, entry.words[0].start)
            window_start_s = max(0.0, trim_start)
        if entry.speech_end_s is not None:
            trim_end = min(entry.duration_s, entry.speech_end_s + cfg.boundary_pad_s)
            if entry.words:
                trim_end = min(entry.duration_s, max(trim_end, entry.words[-1].end))
            window_end_s = max(window_start_s, trim_end)

    effective_duration = window_end_s - window_start_s
    if effective_duration <= cfg.max_duration_s:
        if not cfg.trim_outer_silence or (
            window_start_s == 0.0 and window_end_s == entry.duration_s
        ):
            return SegmentationResult(
                segments=(entry,),
                tiers_used=(),
                cs_boundaries_skipped=0,
                cs_boundaries_broken=0,
            )
        trimmed = _build_sub_entry(
            entry,
            entry.words,
            seg_idx=0,
            seg_start_s=window_start_s,
            seg_end_s=window_end_s,
            split_tier=0,
            broke_cs_boundary=False,
        )
        return SegmentationResult(
            segments=(trimmed,),
            tiers_used=(),
            cs_boundaries_skipped=0,
            cs_boundaries_broken=0,
        )

    if len(entry.words) < 1:
        raise SegmentationError(
            f"Entry '{entry.id}' has duration {entry.duration_s:.2f}s > "
            f"max_duration_s={cfg.max_duration_s:.2f}s but lacks word-level timestamps "
            "for safe re-segmentation."
        )

    words = entry.words
    nearest_left, nearest_right = _precompute_flanking_cs_langs(words)

    segments: list[AudioManifestEntry] = []
    tiers_used: list[int] = []
    total_skipped_cs = 0
    total_broken_cs = 0

    start_idx = 0
    seg_start_s = window_start_s
    seg_idx = 0

    while start_idx < len(words):
        remaining_dur = window_end_s - seg_start_s
        if remaining_dur <= cfg.max_duration_s:
            segments.append(
                _build_sub_entry(
                    entry,
                    words[start_idx:],
                    seg_idx=seg_idx,
                    seg_start_s=seg_start_s,
                    seg_end_s=window_end_s,
                    split_tier=0,
                    broke_cs_boundary=False,
                )
            )
            break

        # If all remaining words fit inside max_duration_s and only trailing silence overflows,
        # cap the trailing silence cleanly without splitting or raising IndexError.
        if words[-1].end - seg_start_s <= cfg.max_duration_s:
            capped_end = min(window_end_s, round(seg_start_s + cfg.max_duration_s, 6))
            segments.append(
                _build_sub_entry(
                    entry,
                    words[start_idx:],
                    seg_idx=seg_idx,
                    seg_start_s=seg_start_s,
                    seg_end_s=capped_end,
                    split_tier=0,
                    broke_cs_boundary=False,
                )
            )
            break

        if start_idx >= len(words) - 1:
            raise SegmentationError(
                f"Final word at index {start_idx} ({words[start_idx].text!r}) exceeds "
                f"max_duration_s={cfg.max_duration_s}."
            )

        split_after, tier, broke_cs, skipped_cs = _choose_split_index(
            words,
            start_idx=start_idx,
            seg_start_s=seg_start_s,
            total_end_s=window_end_s,
            config=cfg,
            nearest_left=nearest_left,
            nearest_right=nearest_right,
        )
        cut_s = _gap_midpoint(words[split_after], words[split_after + 1])

        segments.append(
            _build_sub_entry(
                entry,
                words[start_idx : split_after + 1],
                seg_idx=seg_idx,
                seg_start_s=seg_start_s,
                seg_end_s=cut_s,
                split_tier=tier,
                broke_cs_boundary=broke_cs,
            )
        )
        tiers_used.append(tier)
        total_skipped_cs += skipped_cs
        if broke_cs:
            total_broken_cs += 1

        start_idx = split_after + 1
        seg_start_s = cut_s
        seg_idx += 1

    return SegmentationResult(
        segments=tuple(segments),
        tiers_used=tuple(tiers_used),
        cs_boundaries_skipped=total_skipped_cs,
        cs_boundaries_broken=total_broken_cs,
    )


def resegment_entry(
    entry: AudioManifestEntry,
    config: SegmenterConfig | None = None,
) -> list[AudioManifestEntry]:
    """Re-segment an ``AudioManifestEntry`` and return the resulting sub-entries."""
    return list(resegment_entry_with_report(entry, config=config).segments)
