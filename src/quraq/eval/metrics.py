"""Code-switching ASR evaluation metrics for Quraq (KK/RU/EN).

Computes all benchmark metrics in both **Strict Policy** (Canon B exact script +
hyphenation) and **Script-Agnostic** (versioned pronunciation equivalence map +
phonetic fallback) modes:

- ``WER`` and ``CER``
- ``MS-WER`` (Morpheme-Split WER: ``re.split(r"[\\s\\-]+", ...)`` — distinct from
  SEAME CJK/EN MER and ``jiwer.mer`` Match Error Rate)
- Symmetric ``SP-WER`` (Switch-Point WER / PIER ``w=0`` and ``w=±1``) strictly
  filtered to ``cs_active == True`` words with explicit adjacent insertion attribution
- ``IW-WER`` and ``IW-CER`` (Intra-Word CS WER & CER on mixed-morphology words)
- Per-language WER (``wer_kk``, ``wer_ru``, ``wer_en``) over ``cs_active`` words
- ``Script Accuracy`` (canonical Latin EN stems rendered in Latin script)
- ``P&C F1`` (Punctuation & Capitalization micro/macro/combined F1)
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from quraq.eval.alignment import DEFAULT_MAX_TOKENS, EditOp, align_sequences
from quraq.orthography.normalizer import (
    clean_unicode_and_typography,
    normalize_eval_sequence_with_sources,
    normalize_eval_tokens_with_surface,
    normalize_for_eval,
    split_morpheme_tokens,
)
from quraq.orthography.pronunciation_map import is_assimilated_cyrillic

LangTag = Literal["kk", "ru", "en", "other", "none"]

MIXED_MORPH_TYPES: frozenset[str] = frozenset(
    {
        "ru_root_kk_sfx",
        "en_root_kk_sfx",
        "en_root_ru_sfx",
        "kk_root_ru_sfx",
    }
)

PC_PUNCT_MARKS: tuple[str, ...] = (".", ",", "?", "!", "-")

_WORD_CHAR_CLASS = r"A-Za-z0-9\u0400-\u04FF"
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_WORD_CHARS_ONLY_RE = re.compile(rf"[^{_WORD_CHAR_CLASS}]+")
_PC_WRAPPER_RE = re.compile(rf"^([^{_WORD_CHAR_CLASS}]*)(.*?)([^{_WORD_CHAR_CLASS}]*)$")
_INTRAWORD_HYPHEN_RE = re.compile(rf"(?<=[{_WORD_CHAR_CLASS}])-(?=[{_WORD_CHAR_CLASS}])")


@dataclass(frozen=True, slots=True)
class EvalWord:
    """Word-level reference annotation for code-switching evaluation."""

    text: str
    lang: LangTag
    cs_active: bool
    morph_type: str | None = None


@dataclass(frozen=True, slots=True)
class EvalSample:
    """Single evaluation utterance with reference, hypothesis, and optional word tags."""

    sample_id: str
    ref_text: str
    hyp_text: str
    words: list[EvalWord] = field(default_factory=list)
    speaker_id: str | None = None


@dataclass(frozen=True, slots=True)
class PunctCaseMetrics:
    """Punctuation and Capitalization F1 metrics over aligned tokens.

    Fields are ``None`` when there is zero support (no punctuation or
    capitalization events in either reference or hypothesis, or empty corpus).
    """

    punctuation_micro_f1: float | None
    punctuation_macro_f1: float | None
    capitalization_f1: float | None
    combined_f1: float | None
    per_punct_f1: dict[str, float | None]


@dataclass(frozen=True, slots=True)
class ModeMetrics:
    """Full suite of ASR + code-switching metrics for a single evaluation policy mode."""

    wer: float
    cer: float
    ms_wer: float
    sp_wer_w0: float | None
    sp_wer_w1: float | None
    iw_wer: float | None
    iw_cer: float | None
    wer_kk: float | None
    wer_ru: float | None
    wer_en: float | None
    ref_words: int
    ref_chars: int
    ms_ref_tokens: int
    switch_points: int
    sp_w0_ref_words: int
    sp_w1_ref_words: int
    iw_ref_words: int
    lang_counts: dict[str, int]


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Complete dual-mode Quraq evaluation report."""

    strict: ModeMetrics
    script_agnostic: ModeMetrics
    script_accuracy: float | None
    script_accuracy_correct: int
    script_accuracy_total: int
    pc_f1: PunctCaseMetrics
    num_samples: int


def _safe_rate(errors: int, total: int, extra_hyp: int = 0) -> float:
    """Compute error rate safely when denominator may be zero."""
    if total == 0:
        return 0.0 if (errors == 0 and extra_hyp == 0) else 1.0
    return errors / total


def _f1_score(tp: int, fp: int, fn: int) -> float | None:
    denom = 2 * tp + fp + fn
    if denom == 0:
        return None
    return (2 * tp) / denom


def _has_latin_stem(raw_token: str) -> bool:
    """Return True if ``raw_token`` contains a Latin stem and is not an assimilated borrowing."""
    cleaned = _WORD_CHARS_ONLY_RE.sub("", raw_token)
    if not cleaned:
        return False
    if is_assimilated_cyrillic(cleaned):
        return False
    return bool(_LATIN_CHAR_RE.search(raw_token))


def _build_annotated_ref_tokens(
    words: Sequence[EvalWord],
    *,
    script_agnostic: bool,
) -> tuple[list[str], list[tuple[int, ...]]]:
    """Normalize ``words`` using the full sequence pipeline, returning source ``word_idx`` tuples.

    Guarantees ``tokens == normalize_for_eval(" ".join(w.text for w in words), script_agnostic)``
    so cross-token script-agnostic rules (multi-word phrases and detached-suffix merging)
    behave identically on annotated references and hypotheses.
    """
    items = normalize_eval_sequence_with_sources(
        [word.text for word in words],
        script_agnostic=script_agnostic,
    )
    tokens = [tok for tok, _, _ in items]
    token_word_indices = [src_idxs for _, _, src_idxs in items]
    return tokens, token_word_indices


def _find_iw_ref_indices(
    words: Sequence[EvalWord],
    ann_ref_toks: Sequence[str],
    token_word_indices: Sequence[tuple[int, ...]],
) -> set[int]:
    """Return reference token indices representing mixed-morphology ``EvalWord``s.

    If a single mixed-morphology ``EvalWord`` expands into multiple strict tokens
    (e.g. ``Pull Request-ті`` -> ``["pull", "request-ті"]``), selects only the
    hyphenated token (or the final emitted token if none contains ``-``) so
    ``iw_ref_words`` counts each hybrid word consistently across modes.
    """
    ref_indices_by_word: dict[int, list[int]] = {}
    for ref_idx, w_idxs in enumerate(token_word_indices):
        for w_idx in w_idxs:
            if words[w_idx].morph_type in MIXED_MORPH_TYPES:
                ref_indices_by_word.setdefault(w_idx, []).append(ref_idx)

    iw_indices: set[int] = set()
    for ref_list in ref_indices_by_word.values():
        if len(ref_list) == 1:
            iw_indices.add(ref_list[0])
            continue
        hyphenated = [idx for idx in ref_list if "-" in ann_ref_toks[idx]]
        if hyphenated:
            iw_indices.add(hyphenated[-1])
        else:
            iw_indices.add(ref_list[-1])
    return iw_indices


def _find_switch_window_ref_indices(
    words: Sequence[EvalWord],
    token_word_indices: Sequence[tuple[int, ...]],
    *,
    window: int,
) -> tuple[set[int], int]:
    """Identify reference token indices in the symmetric switch-point window.

    Strictly filters to ``cs_active == True`` words ``c_0, ..., c_{m-1}``. A switch
    occurs at ``(c_{i-1}, c_i)`` whenever ``lang(c_i) != lang(c_{i-1})``.
    - ``window=0`` selects ``{c_{i-1}, c_i}``
    - ``window=1`` selects ``{c_{i-2}, c_{i-1}, c_i, c_{i+1}}`` (clamped to ``[0, m-1]``)
    """
    if isinstance(window, bool) or window < 0:
        raise ValueError(f"window must be a non-negative int, got {window!r}")

    # Preserve order of distinct word indices that emitted at least one normalized token.
    seen: set[int] = set()
    cs_active_word_indices: list[int] = []
    for w_idxs in token_word_indices:
        for w_idx in w_idxs:
            if w_idx not in seen:
                seen.add(w_idx)
                if words[w_idx].cs_active:
                    cs_active_word_indices.append(w_idx)

    m = len(cs_active_word_indices)
    if m < 2:
        return set(), 0

    selected_word_indices: set[int] = set()
    switch_count = 0
    for i in range(1, m):
        prev_lang = words[cs_active_word_indices[i - 1]].lang
        curr_lang = words[cs_active_word_indices[i]].lang
        if curr_lang != prev_lang:
            switch_count += 1
            lo = max(0, i - 1 - window)
            hi = min(m - 1, i + window)
            for k in range(lo, hi + 1):
                selected_word_indices.add(cs_active_word_indices[k])

    sw_ref_indices = {
        ref_idx
        for ref_idx, w_idxs in enumerate(token_word_indices)
        if any(w_idx in selected_word_indices for w_idx in w_idxs)
    }
    return sw_ref_indices, switch_count


def _count_switch_errors(
    ops: Sequence[EditOp],
    sw_ref_indices: set[int],
) -> tuple[int, int, int]:
    """Count ``(S_sw, D_sw, I_adj)`` over global Levenshtein ops for ``sw_ref_indices``.

    Explicit insertion attribution: every ``insert`` op immediately adjacent on
    the left or right (in reference-index space) to any ``ref_idx in sw_ref_indices``
    is attributed to ``I_adj`` **exactly once**.
    """
    if not sw_ref_indices:
        return (0, 0, 0)

    n_ops = len(ops)
    prev_refs: list[int | None] = [None] * n_ops
    next_refs: list[int | None] = [None] * n_ops

    last_ref: int | None = None
    for idx, op in enumerate(ops):
        prev_refs[idx] = last_ref
        if op.ref_idx is not None:
            last_ref = op.ref_idx

    upcoming_ref: int | None = None
    for idx in range(n_ops - 1, -1, -1):
        next_refs[idx] = upcoming_ref
        if ops[idx].ref_idx is not None:
            upcoming_ref = ops[idx].ref_idx

    subs = 0
    dels = 0
    ins_adj = 0
    for idx, op in enumerate(ops):
        if op.op == "substitute" and op.ref_idx in sw_ref_indices:
            subs += 1
        elif op.op == "delete" and op.ref_idx in sw_ref_indices:
            dels += 1
        elif op.op == "insert":
            left_in = prev_refs[idx] in sw_ref_indices
            right_in = next_refs[idx] in sw_ref_indices
            if left_in or right_in:
                ins_adj += 1

    return (subs, dels, ins_adj)


def compute_wer(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> float:
    """Compute corpus-level Word Error Rate (WER)."""
    total_err = 0
    total_ref = 0
    total_hyp = 0
    for sample in samples:
        ref_toks = normalize_for_eval(sample.ref_text, script_agnostic=script_agnostic)
        hyp_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
        aln = align_sequences(ref_toks, hyp_toks, max_tokens=max_tokens)
        total_err += aln.distance
        total_ref += aln.ref_len
        total_hyp += aln.hyp_len
    return _safe_rate(total_err, total_ref, extra_hyp=total_hyp)


def compute_cer(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> float:
    """Compute corpus-level Character Error Rate (CER)."""
    total_err = 0
    total_ref = 0
    total_hyp = 0
    for sample in samples:
        ref_str = " ".join(normalize_for_eval(sample.ref_text, script_agnostic=script_agnostic))
        hyp_str = " ".join(normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic))
        aln = align_sequences(list(ref_str), list(hyp_str), max_tokens=max_tokens)
        total_err += aln.distance
        total_ref += aln.ref_len
        total_hyp += aln.hyp_len
    return _safe_rate(total_err, total_ref, extra_hyp=total_hyp)


def compute_ms_wer(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> float:
    """Compute corpus-level Morpheme-Split WER (``MS-WER``).

    Tokenizes on whitespace and hyphens (``re.split(r"[\\s\\-]+", ...)``), splitting
    hybrids such as ``TikTok-та`` into ``["tiktok", "та"]``. Distinct from SEAME
    CJK/EN MER and ``jiwer.mer`` Match Error Rate (``(S+D+I)/(H+S+D+I)``).
    """
    total_err = 0
    total_ref = 0
    total_hyp = 0
    for sample in samples:
        ref_toks = split_morpheme_tokens(sample.ref_text, script_agnostic=script_agnostic)
        hyp_toks = split_morpheme_tokens(sample.hyp_text, script_agnostic=script_agnostic)
        aln = align_sequences(ref_toks, hyp_toks, max_tokens=max_tokens)
        total_err += aln.distance
        total_ref += aln.ref_len
        total_hyp += aln.hyp_len
    return _safe_rate(total_err, total_ref, extra_hyp=total_hyp)


def compute_sp_wer(
    samples: Sequence[EvalSample],
    *,
    window: int = 1,
    script_agnostic: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> float | None:
    """Compute symmetric Switch-Point WER (``SP-WER`` / PIER) over ``cs_active`` words.

    Returns ``None`` when no code-switching boundary exists across ``samples``.
    """
    if isinstance(window, bool) or window < 0:
        raise ValueError(f"window must be a non-negative int, got {window!r}")

    total_err = 0
    total_sw_ref = 0
    for sample in samples:
        if not sample.words:
            continue
        ref_toks, tok_w_idxs = _build_annotated_ref_tokens(
            sample.words,
            script_agnostic=script_agnostic,
        )
        sw_indices, _ = _find_switch_window_ref_indices(
            sample.words,
            tok_w_idxs,
            window=window,
        )
        if not sw_indices:
            continue
        hyp_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
        aln = align_sequences(ref_toks, hyp_toks, max_tokens=max_tokens)
        s_sw, d_sw, i_adj = _count_switch_errors(aln.ops, sw_indices)
        total_err += s_sw + d_sw + i_adj
        total_sw_ref += len(sw_indices)
    if total_sw_ref == 0:
        return None
    return total_err / total_sw_ref


def compute_iw_metrics(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[float | None, float | None]:
    """Compute Intra-Word CS WER and CER (``(iw_wer, iw_cer)``) on mixed-morphology words."""
    iw_word_err = 0
    iw_word_total = 0
    iw_char_err = 0
    iw_char_total = 0
    for sample in samples:
        if not sample.words:
            continue
        ref_toks, tok_w_idxs = _build_annotated_ref_tokens(
            sample.words,
            script_agnostic=script_agnostic,
        )
        iw_indices = _find_iw_ref_indices(sample.words, ref_toks, tok_w_idxs)
        if not iw_indices:
            continue
        hyp_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
        aln = align_sequences(ref_toks, hyp_toks, max_tokens=max_tokens)
        iw_word_total += len(iw_indices)
        for op in aln.ops:
            if op.ref_idx not in iw_indices or op.ref_token is None:
                continue
            ref_tok = op.ref_token
            iw_char_total += len(ref_tok)
            if op.op == "equal":
                continue
            if op.op == "substitute" and op.hyp_token is not None:
                iw_word_err += 1
                char_aln = align_sequences(
                    list(ref_tok),
                    list(op.hyp_token),
                    max_tokens=max_tokens,
                )
                iw_char_err += char_aln.distance
            elif op.op == "delete":
                iw_word_err += 1
                iw_char_err += len(ref_tok)

    iw_wer = (iw_word_err / iw_word_total) if iw_word_total > 0 else None
    iw_cer = (iw_char_err / iw_char_total) if iw_char_total > 0 else None
    return (iw_wer, iw_cer)


def compute_per_lang_wer(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, float | None]:
    """Compute per-language WER (``kk``, ``ru``, ``en``) over ``cs_active`` reference words."""
    err_by_lang: dict[str, int] = {"kk": 0, "ru": 0, "en": 0}
    tot_by_lang: dict[str, int] = {"kk": 0, "ru": 0, "en": 0}
    for sample in samples:
        if not sample.words:
            continue
        ref_toks, tok_w_idxs = _build_annotated_ref_tokens(
            sample.words,
            script_agnostic=script_agnostic,
        )
        hyp_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
        aln = align_sequences(ref_toks, hyp_toks, max_tokens=max_tokens)
        for op in aln.ops:
            if op.ref_idx is None:
                continue
            for w_idx in tok_w_idxs[op.ref_idx]:
                word = sample.words[w_idx]
                if not word.cs_active or word.lang not in tot_by_lang:
                    continue
                tot_by_lang[word.lang] += 1
                if op.op in ("substitute", "delete"):
                    err_by_lang[word.lang] += 1

    return {
        lang: (err_by_lang[lang] / tot_by_lang[lang]) if tot_by_lang[lang] > 0 else None
        for lang in ("kk", "ru", "en")
    }


def compute_script_accuracy(
    samples: Sequence[EvalSample],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[float | None, int, int]:
    """Compute Script Accuracy: share of acoustically-matched canonical Latin EN stems
    correctly rendered in Latin script (excluding Cyrillic-only assimilated borrowings).

    Returns ``(accuracy_or_none, correct_count, total_count)``.
    """
    correct = 0
    total = 0
    for sample in samples:
        ref_pairs = normalize_eval_tokens_with_surface(sample.ref_text, script_agnostic=True)
        hyp_pairs = normalize_eval_tokens_with_surface(sample.hyp_text, script_agnostic=True)
        aln = align_sequences(
            [tok for tok, _ in ref_pairs],
            [tok for tok, _ in hyp_pairs],
            max_tokens=max_tokens,
        )
        for op in aln.ops:
            if op.op != "equal" or op.ref_idx is None or op.hyp_idx is None:
                continue
            ref_raw = ref_pairs[op.ref_idx][1]
            hyp_raw = hyp_pairs[op.hyp_idx][1]
            if _has_latin_stem(ref_raw):
                total += 1
                if _has_latin_stem(hyp_raw):
                    correct += 1
    if total == 0:
        return (None, 0, 0)
    return (correct / total, correct, total)


@dataclass(slots=True)
class _PCToken:
    align_key: str
    puncts: Counter[str]
    is_capitalized: bool


def _extract_pc_tokens(text: str) -> tuple[list[_PCToken], Counter[str]]:
    """Extract aligned word keys, wrapper punctuation counts, and capitalization flags.

    - Sentence punctuation (`.`, `,`, `?`, `!`) is extracted ONLY from leading/trailing
      punctuation wrappers outside the alphanumeric word core so decimal numbers
      (``2.0``) or domain dots are not confused with sentence periods.
    - Standalone/spaced punctuation tokens (e.g. ``сәлем ! ? , .``) attach to the
      preceding word token when present, or are returned in ``orphan_puncts`` so
      they are always scored rather than silently dropped.
    """
    cleaned = clean_unicode_and_typography(text)
    if not cleaned:
        return ([], Counter())

    tokens: list[_PCToken] = []
    orphan_puncts: Counter[str] = Counter()

    for raw in cleaned.split(" "):
        if not raw:
            continue
        match = _PC_WRAPPER_RE.match(raw)
        if not match:
            continue
        lead_p, core, trail_p = match.group(1), match.group(2), match.group(3)
        wrapper_marks = Counter(ch for ch in (lead_p + trail_p) if ch in (".", ",", "?", "!"))

        if not core:
            if wrapper_marks:
                if tokens:
                    tokens[-1].puncts.update(wrapper_marks)
                else:
                    orphan_puncts.update(wrapper_marks)
            continue

        align_key = core.lower().replace("-", "")
        puncts: Counter[str] = Counter(wrapper_marks)
        if _INTRAWORD_HYPHEN_RE.search(core):
            puncts["-"] += 1
        first_alpha = next((ch for ch in core if ch.isalpha()), "")
        is_cap = bool(first_alpha and first_alpha.isupper())
        tokens.append(_PCToken(align_key=align_key, puncts=puncts, is_capitalized=is_cap))

    return (tokens, orphan_puncts)


def compute_pc_f1(
    samples: Sequence[EvalSample],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> PunctCaseMetrics:
    """Compute Punctuation & Capitalization F1 (micro, macro, capitalization, and combined)."""
    tp: dict[str, int] = dict.fromkeys(PC_PUNCT_MARKS, 0)
    fp: dict[str, int] = dict.fromkeys(PC_PUNCT_MARKS, 0)
    fn: dict[str, int] = dict.fromkeys(PC_PUNCT_MARKS, 0)
    cap_tp = 0
    cap_fp = 0
    cap_fn = 0

    for sample in samples:
        ref_toks, ref_orphans = _extract_pc_tokens(sample.ref_text)
        hyp_toks, hyp_orphans = _extract_pc_tokens(sample.hyp_text)

        # Score any leading/standalone punctuation with no preceding word token.
        for mark in PC_PUNCT_MARKS:
            r_cnt = ref_orphans.get(mark, 0)
            h_cnt = hyp_orphans.get(mark, 0)
            tp[mark] += min(r_cnt, h_cnt)
            fp[mark] += max(0, h_cnt - r_cnt)
            fn[mark] += max(0, r_cnt - h_cnt)

        aln = align_sequences(
            [t.align_key for t in ref_toks],
            [t.align_key for t in hyp_toks],
            max_tokens=max_tokens,
        )
        for op in aln.ops:
            ref_t = ref_toks[op.ref_idx] if op.ref_idx is not None else None
            hyp_t = hyp_toks[op.hyp_idx] if op.hyp_idx is not None else None
            for mark in PC_PUNCT_MARKS:
                r_cnt = ref_t.puncts.get(mark, 0) if ref_t is not None else 0
                h_cnt = hyp_t.puncts.get(mark, 0) if hyp_t is not None else 0
                tp[mark] += min(r_cnt, h_cnt)
                fp[mark] += max(0, h_cnt - r_cnt)
                fn[mark] += max(0, r_cnt - h_cnt)

            r_cap = ref_t.is_capitalized if ref_t is not None else False
            h_cap = hyp_t.is_capitalized if hyp_t is not None else False
            if r_cap and h_cap:
                cap_tp += 1
            elif not r_cap and h_cap:
                cap_fp += 1
            elif r_cap and not h_cap:
                cap_fn += 1

    per_punct_f1: dict[str, float | None] = {
        mark: _f1_score(tp[mark], fp[mark], fn[mark]) for mark in PC_PUNCT_MARKS
    }
    p_tp = sum(tp.values())
    p_fp = sum(fp.values())
    p_fn = sum(fn.values())
    punct_micro = _f1_score(p_tp, p_fp, p_fn)

    active_scores = [score for mark in PC_PUNCT_MARKS if (score := per_punct_f1[mark]) is not None]
    punct_macro = (sum(active_scores) / len(active_scores)) if active_scores else None
    cap_f1 = _f1_score(cap_tp, cap_fp, cap_fn)
    combined = _f1_score(p_tp + cap_tp, p_fp + cap_fp, p_fn + cap_fn)

    return PunctCaseMetrics(
        punctuation_micro_f1=punct_micro,
        punctuation_macro_f1=punct_macro,
        capitalization_f1=cap_f1,
        combined_f1=combined,
        per_punct_f1=per_punct_f1,
    )


def _evaluate_mode(
    samples: Sequence[EvalSample],
    *,
    script_agnostic: bool,
    max_tokens: int,
) -> ModeMetrics:
    """Compute all metrics for a single policy mode in a single pass per sample."""
    wer_err = 0
    wer_ref = 0
    wer_hyp = 0

    cer_err = 0
    cer_ref = 0
    cer_hyp = 0

    ms_err = 0
    ms_ref = 0
    ms_hyp = 0

    total_switches = 0
    sp_w0_err = 0
    sp_w0_ref = 0
    sp_w1_err = 0
    sp_w1_ref = 0

    iw_w_err = 0
    iw_w_ref = 0
    iw_c_err = 0
    iw_c_ref = 0

    lang_err: dict[str, int] = {"kk": 0, "ru": 0, "en": 0}
    lang_tot: dict[str, int] = {"kk": 0, "ru": 0, "en": 0}

    for sample in samples:
        ref_toks = normalize_for_eval(sample.ref_text, script_agnostic=script_agnostic)
        hyp_toks = normalize_for_eval(sample.hyp_text, script_agnostic=script_agnostic)
        word_aln = align_sequences(ref_toks, hyp_toks, max_tokens=max_tokens)
        wer_err += word_aln.distance
        wer_ref += word_aln.ref_len
        wer_hyp += word_aln.hyp_len

        ref_chars = list(" ".join(ref_toks))
        hyp_chars = list(" ".join(hyp_toks))
        char_aln = align_sequences(ref_chars, hyp_chars, max_tokens=max_tokens)
        cer_err += char_aln.distance
        cer_ref += char_aln.ref_len
        cer_hyp += char_aln.hyp_len

        ms_ref_toks = split_morpheme_tokens(sample.ref_text, script_agnostic=script_agnostic)
        ms_hyp_toks = split_morpheme_tokens(sample.hyp_text, script_agnostic=script_agnostic)
        ms_aln = align_sequences(ms_ref_toks, ms_hyp_toks, max_tokens=max_tokens)
        ms_err += ms_aln.distance
        ms_ref += ms_aln.ref_len
        ms_hyp += ms_aln.hyp_len

        if sample.words:
            ann_ref_toks, tok_w_idxs = _build_annotated_ref_tokens(
                sample.words,
                script_agnostic=script_agnostic,
            )
            ann_aln = (
                word_aln
                if ann_ref_toks == ref_toks
                else align_sequences(ann_ref_toks, hyp_toks, max_tokens=max_tokens)
            )

            sw0_indices, n_sw = _find_switch_window_ref_indices(
                sample.words,
                tok_w_idxs,
                window=0,
            )
            sw1_indices, _ = _find_switch_window_ref_indices(
                sample.words,
                tok_w_idxs,
                window=1,
            )
            total_switches += n_sw
            if sw0_indices:
                s0, d0, i0 = _count_switch_errors(ann_aln.ops, sw0_indices)
                sp_w0_err += s0 + d0 + i0
                sp_w0_ref += len(sw0_indices)
            if sw1_indices:
                s1, d1, i1 = _count_switch_errors(ann_aln.ops, sw1_indices)
                sp_w1_err += s1 + d1 + i1
                sp_w1_ref += len(sw1_indices)

            iw_indices = _find_iw_ref_indices(sample.words, ann_ref_toks, tok_w_idxs)
            iw_w_ref += len(iw_indices)

            for op in ann_aln.ops:
                if op.ref_idx is None:
                    continue
                for w_idx in tok_w_idxs[op.ref_idx]:
                    word = sample.words[w_idx]
                    if word.cs_active and word.lang in lang_tot:
                        lang_tot[word.lang] += 1
                        if op.op in ("substitute", "delete"):
                            lang_err[word.lang] += 1

                if op.ref_idx in iw_indices and op.ref_token is not None:
                    ref_tok = op.ref_token
                    iw_c_ref += len(ref_tok)
                    if op.op == "substitute" and op.hyp_token is not None:
                        iw_w_err += 1
                        c_aln = align_sequences(
                            list(ref_tok),
                            list(op.hyp_token),
                            max_tokens=max_tokens,
                        )
                        iw_c_err += c_aln.distance
                    elif op.op == "delete":
                        iw_w_err += 1
                        iw_c_err += len(ref_tok)

    return ModeMetrics(
        wer=_safe_rate(wer_err, wer_ref, extra_hyp=wer_hyp),
        cer=_safe_rate(cer_err, cer_ref, extra_hyp=cer_hyp),
        ms_wer=_safe_rate(ms_err, ms_ref, extra_hyp=ms_hyp),
        sp_wer_w0=(sp_w0_err / sp_w0_ref) if sp_w0_ref > 0 else None,
        sp_wer_w1=(sp_w1_err / sp_w1_ref) if sp_w1_ref > 0 else None,
        iw_wer=(iw_w_err / iw_w_ref) if iw_w_ref > 0 else None,
        iw_cer=(iw_c_err / iw_c_ref) if iw_c_ref > 0 else None,
        wer_kk=(lang_err["kk"] / lang_tot["kk"]) if lang_tot["kk"] > 0 else None,
        wer_ru=(lang_err["ru"] / lang_tot["ru"]) if lang_tot["ru"] > 0 else None,
        wer_en=(lang_err["en"] / lang_tot["en"]) if lang_tot["en"] > 0 else None,
        ref_words=wer_ref,
        ref_chars=cer_ref,
        ms_ref_tokens=ms_ref,
        switch_points=total_switches,
        sp_w0_ref_words=sp_w0_ref,
        sp_w1_ref_words=sp_w1_ref,
        iw_ref_words=iw_w_ref,
        lang_counts=lang_tot,
    )


def evaluate_samples(
    samples: Sequence[EvalSample],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> EvalReport:
    """Evaluate ``samples`` across both Strict Policy and Script-Agnostic modes."""
    strict = _evaluate_mode(samples, script_agnostic=False, max_tokens=max_tokens)
    script_agnostic = _evaluate_mode(samples, script_agnostic=True, max_tokens=max_tokens)
    script_acc, sa_correct, sa_total = compute_script_accuracy(samples, max_tokens=max_tokens)
    pc_f1 = compute_pc_f1(samples, max_tokens=max_tokens)

    return EvalReport(
        strict=strict,
        script_agnostic=script_agnostic,
        script_accuracy=script_acc,
        script_accuracy_correct=sa_correct,
        script_accuracy_total=sa_total,
        pc_f1=pc_f1,
        num_samples=len(samples),
    )


__all__ = [
    "MIXED_MORPH_TYPES",
    "PC_PUNCT_MARKS",
    "EvalReport",
    "EvalSample",
    "EvalWord",
    "LangTag",
    "ModeMetrics",
    "PunctCaseMetrics",
    "compute_cer",
    "compute_iw_metrics",
    "compute_ms_wer",
    "compute_pc_f1",
    "compute_per_lang_wer",
    "compute_script_accuracy",
    "compute_sp_wer",
    "compute_wer",
    "evaluate_samples",
]
