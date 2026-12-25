"""Quraq Orthography Canon B (Mixed-Script) & Dual-Mode ITN Normalizer.

Implements:
- Unicode NFC normalization, zero-width stripping, and Kazakh/Russian typography cleanup
- Preservation of all 9 Kazakh-specific Cyrillic letters (Әә, Ғғ, Ққ, Ңң, Өө, Ұұ, Үү, Һһ, Іі)
- Detection and normalization of Latin-stem + Kazakh-suffix hybrids (e.g. ``mostы`` -> ``most-ы``)
- Kazakh vowel harmony classification and Canon B hyphenation validation
- Dual-Mode conversion (``mixed`` Canon B vs ``cyrillic``)
- Evaluation tokenizers for Strict Policy, Script-Agnostic, and Morpheme-Split WER (MS-WER)
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

from quraq.orthography.pronunciation_map import (
    CANONICAL_LATIN_MAP,
    CYRILLIC_TO_CANONICAL,
    KAZAKH_AFFIXES,
    MULTI_WORD_ENTRIES,
    PROMOTABLE_CYRILLIC_TO_CANONICAL,
    PronunciationEntry,
    canonicalize_stem,
    is_assimilated_cyrillic,
    match_cyrillic_hybrid,
    to_cyrillic_phonetic,
)

NormalizationMode = Literal["mixed", "cyrillic"]
HarmonyClass = Literal["back", "front", "unknown"]

KAZAKH_SPECIFIC_CHARS: frozenset[str] = frozenset("ӘәҒғҚқҢңӨөҰұҮүҺһІі")

_KAZAKH_AFFIX_SET: frozenset[str] = frozenset(KAZAKH_AFFIXES)
# Suffixes commonly detached by ASR decoders after Latin stems (e.g. "TikTok та", "API дан").
_DETACHED_MERGEABLE_SUFFIXES: frozenset[str] = frozenset(
    {
        "та",
        "те",
        "да",
        "де",
        "тан",
        "тен",
        "дан",
        "ден",
        "нан",
        "нен",
        "қа",
        "ке",
        "ға",
        "ге",
        "ты",
        "ті",
        "ды",
        "ді",
        "ны",
        "ні",
        "тың",
        "тің",
        "дың",
        "дің",
        "ның",
        "нің",
        "пен",
        "бен",
        "мен",
        "тар",
        "тер",
        "дар",
        "дер",
        "лар",
        "лер",
        "лап",
        "леп",
        "лау",
        "леу",
        "ында",
        "інде",
        "ынан",
        "інен",
    }
)

# Kazakh vowel harmony sets:
# - Definitive back vowels: а, о, ұ, ы, я, ё
# - Definitive front vowels: ә, е, ө, ү, і, э, и, ю (loanwords: ревью, меню, CPU)
# - Glide/vowel 'у': neutral when word-final after an earlier vowel (келу, білу, сөйлеу),
#   back when non-final (YouTube/ютуб, timeout/таймаут) or sole vowel (су).
_STRONG_BACK_VOWELS: frozenset[str] = frozenset("аоұыяё")
_STRONG_FRONT_VOWELS: frozenset[str] = frozenset("әеөүіэию")

_CYRILLIC_CLASS = r"\u0400-\u04FF"
_WORD_CHAR_CLASS = rf"A-Za-z0-9{_CYRILLIC_CLASS}"

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_WHITESPACE_RE = re.compile(r"\s+")
_DOUBLE_QUOTE_RE = re.compile(r"[«»“”„‟]")
_SINGLE_QUOTE_RE = re.compile(r"[’‘‛ʼ`]")

# Hyphen-like dashes joining two word characters (e.g. "TikTok–та", "API—дан") -> ASCII "-".
_INTRAWORD_DASH_RE = re.compile(
    rf"(?<=[{_WORD_CHAR_CLASS}])[\u2010\u2011\u2012\u2013\u2014\u2212](?=[{_WORD_CHAR_CLASS}])"
)
# Standalone clause dashes surrounded by whitespace -> em-dash " — ".
_CLAUSE_DASH_RE = re.compile(r"(?<=\s)(?:--|\u2013|\u2014)(?=\s)")

# Split a surface token into (leading_punct, core, trailing_punct).
_TOKEN_WRAPPER_RE = re.compile(rf"^([^{_WORD_CHAR_CLASS}]*)(.*?)([^{_WORD_CHAR_CLASS}]*)$")

_LATIN_HYPHEN_CYR_RE = re.compile(
    rf"^([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z][A-Za-z0-9]*)*)-([{_CYRILLIC_CLASS}]+)$"
)
# Multi-word Latin stem + hyphen + Cyrillic suffix (e.g. "Pull Request-ті").
_LATIN_MULTI_HYPHEN_CYR_RE = re.compile(
    rf"^([A-Za-z][A-Za-z0-9]*(?:[\s\-][A-Za-z0-9]+)*)-([{_CYRILLIC_CLASS}]+)$"
)
_LATIN_GLUED_CYR_RE = re.compile(rf"^([A-Za-z][A-Za-z0-9]*)([{_CYRILLIC_CLASS}]+)$")
_PURE_LATIN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z][A-Za-z0-9]*)*$")
_PURE_CYRILLIC_RE = re.compile(rf"^[{_CYRILLIC_CLASS}]+$")
_HAS_CYRILLIC_RE = re.compile(rf"[{_CYRILLIC_CLASS}]")
_CYRILLIC_HYPHEN_CYR_RE = re.compile(
    rf"^([{_CYRILLIC_CLASS}]+(?:-[{_CYRILLIC_CLASS}]+)*)-([{_CYRILLIC_CLASS}]+)$"
)
_NON_EVAL_PUNCT_RE = re.compile(rf"[^{_WORD_CHAR_CLASS}\-\s]+")
_MS_SPLIT_RE = re.compile(r"[\s\-]+")

# Common English lexical words that collide with uppercase/brand canonical entries
# in ``CANONICAL_LATIN_MAP`` (e.g. pronoun "it" vs "IT", units "ml"/"hr", plus
# "rag", "whisper", "zoom", "slack", "threads", "notion", "python", "telegram",
# "android", "docker"). Standalone pure-Latin tokens keep their natural input
# casing instead of being force-capitalized/uppercased so ordinary English prose
# (e.g. "who wrote it", "500 ml", "1 hr") is not rewritten to brand/acronym casing.
_AMBIGUOUS_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "it",
        "rag",
        "whisper",
        "zoom",
        "slack",
        "threads",
        "notion",
        "python",
        "telegram",
        "ml",
        "hr",
        "android",
        "docker",
    }
)

# Precompile multi-word phrase normalization regexes once at module import time.
_AFFIX_ALT = "|".join(re.escape(sfx) for sfx in KAZAKH_AFFIXES)


def _compile_multi_word_norm_pattern(entry: PronunciationEntry) -> re.Pattern[str]:
    variants = sorted((entry.canonical, *entry.cyrillic_variants), key=len, reverse=True)
    variant_alt = "|".join(re.escape(v) for v in variants)
    return re.compile(
        rf"(?<![{_WORD_CHAR_CLASS}])({variant_alt})"
        rf"(?:-(?P<hsfx>[{_CYRILLIC_CLASS}]+)|(?P<gsfx>{_AFFIX_ALT}))?"
        rf"(?![{_WORD_CHAR_CLASS}])",
        flags=re.IGNORECASE,
    )


_COMPILED_MULTI_WORD_NORM: tuple[tuple[re.Pattern[str], PronunciationEntry], ...] = tuple(
    (_compile_multi_word_norm_pattern(e), e) for e in MULTI_WORD_ENTRIES
)

_MULTI_WORD_COMPACT_PRONS: frozenset[str] = frozenset(
    e.tts_pronunciation.replace(" ", "") for e in MULTI_WORD_ENTRIES
)


def clean_unicode_and_typography(text: str) -> str:
    """Apply Unicode NFC, strip zero-width characters, and normalize quotes/dashes/spaces.

    Preserves all 9 Kazakh-specific Cyrillic letters (``ӘәҒғҚқҢңӨөҰұҮүҺһІі``)
    and distinguishes standalone clause em-dashes (`` — ``) from intra-word
    hyphens (``-``).
    """
    out = unicodedata.normalize("NFC", text)
    out = _ZERO_WIDTH_RE.sub("", out)
    out = _DOUBLE_QUOTE_RE.sub('"', out)
    out = _SINGLE_QUOTE_RE.sub("'", out)
    out = _INTRAWORD_DASH_RE.sub("-", out)
    out = _WHITESPACE_RE.sub(" ", out)
    out = _CLAUSE_DASH_RE.sub("—", out)
    return out.strip()


def detect_harmony_class(stem: str) -> HarmonyClass:
    """Detect Kazakh vowel harmony class (``back`` / ``front`` / ``unknown``) of ``stem``.

    For Latin stems, resolves spoken pronunciation via ``to_cyrillic_phonetic``
    before inspecting the final vowel so Kazakh suffix selection matches actual
    spoken phonology (e.g. ``TikTok`` -> ``тикток`` -> ``back``;
    ``Kubernetes`` -> ``кубернетис`` -> ``front``; ``келу``/``білу``/``сөйлеу``
    -> ``front``; ``YouTube``/``timeout`` -> ``back``; ``ревью``/``CPU`` -> ``front``).
    """
    cleaned = unicodedata.normalize("NFC", stem).strip()
    if not cleaned:
        return "unknown"

    cyrillic_form = (
        to_cyrillic_phonetic(cleaned).lower()
        if any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in cleaned)
        else cleaned.lower()
    )
    # Inspect the last word for multi-word stems (e.g. "Pull Request" -> "риквест").
    last_word = cyrillic_form.rsplit(" ", maxsplit=1)[-1]
    saw_final_u = False
    last_idx = len(last_word) - 1
    for idx in range(last_idx, -1, -1):
        ch = last_word[idx]
        if ch in _STRONG_BACK_VOWELS:
            return "back"
        if ch in _STRONG_FRONT_VOWELS:
            return "front"
        if ch == "у":
            # Non-final 'у' (e.g. "ютуб", "таймаут") is a back vowel; word-final 'у'
            # (e.g. Kazakh infinitive "келу", "білу", "сөйлеу") defers to earlier vowels.
            if idx < last_idx:
                return "back"
            saw_final_u = True
    return "back" if saw_final_u else "unknown"


def has_valid_kz_suffix_hyphen(token: str, *, check_harmony: bool = False) -> bool:
    """Validate whether ``token`` is a Canon B Latin-stem + hyphen + Kazakh-suffix hybrid.

    Supports both single-word and multi-word Latin stems (e.g. ``TikTok-та``,
    ``Kubernetes-те``, ``API-дан``, ``deploy-лап``, ``most-ы``, ``Pull Request-ті``).
    Rejects missing hyphens (``mostы``), Cyrillic stems (``ТикТокта``), and
    non-Kazakh suffixes (``TikTok-xyz``).

    When ``check_harmony=True``, also verifies that stem and suffix do not clash
    on back vs front Kazakh vowel harmony.
    """
    cleaned = clean_unicode_and_typography(token)
    match = _LATIN_MULTI_HYPHEN_CYR_RE.match(cleaned)
    if not match:
        return False
    stem, suffix = match.group(1), match.group(2).lower()
    if suffix not in _KAZAKH_AFFIX_SET:
        return False
    if check_harmony:
        stem_harmony = detect_harmony_class(stem)
        suffix_harmony = detect_harmony_class(suffix)
        if (
            stem_harmony != "unknown"
            and suffix_harmony != "unknown"
            and stem_harmony != suffix_harmony
        ):
            return False
    return True


def _apply_canonical_casing(canonical: str, original: str, preserve_case: bool) -> str:
    """Apply canonical casing while respecting sentence-initial capitalization."""
    if not preserve_case:
        return canonical.lower()
    if any(ch.isupper() for ch in canonical):
        return canonical
    if original and original[0].isupper():
        return canonical[0].upper() + canonical[1:]
    return canonical


def _apply_cyrillic_casing(cyrillic: str, original: str, preserve_case: bool) -> str:
    """Preserve initial capitalization when rendering a Latin token in Cyrillic mode."""
    if not preserve_case or not cyrillic:
        return cyrillic
    if original and original[0].isupper():
        return cyrillic[0].upper() + cyrillic[1:]
    return cyrillic


def _normalize_multi_word_phrases(
    text: str,
    mode: NormalizationMode,
    preserve_case: bool,
) -> str:
    """Normalize known multi-word canonical EN phrases (e.g. ``Pull Request-ті``)."""
    has_cyrillic = bool(_HAS_CYRILLIC_RE.search(text))
    result = text
    for phrase_re, entry in _COMPILED_MULTI_WORD_NORM:

        def _replace_match(
            match: re.Match[str],
            *,
            canon: str = entry.canonical,
            pron: str = entry.tts_pronunciation,
        ) -> str:
            orig = match.group(1)
            hsfx = match.group("hsfx")
            gsfx = match.group("gsfx")
            suffix = hsfx or gsfx
            if mode == "mixed":
                if suffix is None and not has_cyrillic and orig.isascii():
                    return orig if preserve_case else orig.lower()
                stem = _apply_canonical_casing(canon, orig, preserve_case)
                return f"{stem}-{suffix.lower()}" if suffix else stem
            base = _apply_cyrillic_casing(pron, orig, preserve_case)
            if not suffix:
                return base
            sfx_low = suffix.lower()
            if hsfx is not None and sfx_low not in _KAZAKH_AFFIX_SET:
                return f"{base}-{sfx_low}"
            return f"{base}{sfx_low}"

        result = phrase_re.sub(_replace_match, result)
    return result


def _normalize_core_mixed(core: str, preserve_case: bool) -> str:
    """Normalize a single core word token into Canon B (Mixed-Script)."""
    if not core:
        return core

    # 1. Latin-stem + hyphen + Cyrillic suffix (e.g. "tiktok-та" -> "TikTok-та").
    m_hyph = _LATIN_HYPHEN_CYR_RE.match(core)
    if m_hyph:
        stem, suffix = m_hyph.group(1), m_hyph.group(2).lower()
        canonical = canonicalize_stem(stem)
        norm_stem = (
            _apply_canonical_casing(canonical, stem, preserve_case)
            if canonical is not None
            else (stem if preserve_case else stem.lower())
        )
        return f"{norm_stem}-{suffix}"

    # 2. Glued Latin-stem + Cyrillic suffix without hyphen (e.g. "mostы" -> "most-ы").
    #    Require len(stem) >= 2 and valid affix or known canonical stem so single-char
    #    Latin homoglyph glitches ("oфис", "Tелефон", "cәлем") are never corrupted.
    m_glued = _LATIN_GLUED_CYR_RE.match(core)
    if m_glued:
        stem, suffix = m_glued.group(1), m_glued.group(2).lower()
        canonical = canonicalize_stem(stem)
        if len(stem) >= 2 and (suffix in _KAZAKH_AFFIX_SET or canonical is not None):
            norm_stem = (
                _apply_canonical_casing(canonical, stem, preserve_case)
                if canonical is not None
                else (stem if preserve_case else stem.lower())
            )
            return f"{norm_stem}-{suffix}"
        return core if preserve_case else core.lower()

    # 3. Pure Latin token (e.g. "kubernetes" -> "Kubernetes", "api" -> "API").
    #    Skip canonical casing for ambiguous English lexical words (e.g. "it", "zoom")
    #    so standalone prose keeps its input casing while explicit "IT"/"Zoom" and
    #    Latin+Kazakh hybrids ("it-да", "zoom-да") still canonicalize.
    if _PURE_LATIN_RE.match(core):
        if core.lower() in _AMBIGUOUS_ENGLISH_WORDS:
            return core if preserve_case else core.lower()
        canonical = canonicalize_stem(core)
        if canonical is not None:
            return _apply_canonical_casing(canonical, core, preserve_case)
        return core if preserve_case else core.lower()

    # 4. Cyrillic-stem + hyphen + Kazakh suffix (e.g. "мердж-леп" -> "merge-леп").
    m_cyr_hyph = _CYRILLIC_HYPHEN_CYR_RE.match(core)
    if m_cyr_hyph:
        cyr_stem, suffix = m_cyr_hyph.group(1), m_cyr_hyph.group(2).lower()
        if not is_assimilated_cyrillic(cyr_stem) and suffix in _KAZAKH_AFFIX_SET:
            canonical = canonicalize_stem(cyr_stem, promotable_only=True)
            if canonical is not None:
                norm_stem = _apply_canonical_casing(canonical, cyr_stem, preserve_case)
                return f"{norm_stem}-{suffix}"
        # Also handle hyphenated Cyrillic variants without suffix (e.g. "эй-пи-ай" -> "API").
        canonical_full = canonicalize_stem(core, promotable_only=True)
        if canonical_full is not None:
            return _apply_canonical_casing(canonical_full, core, preserve_case)
        return core if preserve_case else core.lower()

    # 5. Pure Cyrillic token: keep established borrowings in Cyrillic, promote mapped EN terms.
    if _PURE_CYRILLIC_RE.match(core):
        if is_assimilated_cyrillic(core):
            return core if preserve_case else core.lower()
        hybrid = match_cyrillic_hybrid(core, promotable_only=True)
        if hybrid is not None:
            canon_stem, suffix = hybrid
            norm_stem = _apply_canonical_casing(canon_stem, core, preserve_case)
            return f"{norm_stem}-{suffix}"
        canonical = canonicalize_stem(core, promotable_only=True)
        if canonical is not None:
            return _apply_canonical_casing(canonical, core, preserve_case)
        return core if preserve_case else core.lower()

    return core if preserve_case else core.lower()


def _normalize_core_cyrillic(core: str, preserve_case: bool) -> str:
    """Normalize a single core word token into Cyrillic mode."""
    if not core:
        return core

    m_hyph = _LATIN_HYPHEN_CYR_RE.match(core)
    if m_hyph:
        stem, suffix = m_hyph.group(1), m_hyph.group(2).lower()
        base = _apply_cyrillic_casing(to_cyrillic_phonetic(stem), stem, preserve_case)
        if suffix in _KAZAKH_AFFIX_SET:
            return f"{base}{suffix}"
        return f"{base}-{suffix}"

    m_glued = _LATIN_GLUED_CYR_RE.match(core)
    if m_glued:
        stem, suffix = m_glued.group(1), m_glued.group(2).lower()
        base = _apply_cyrillic_casing(to_cyrillic_phonetic(stem), stem, preserve_case)
        return f"{base}{suffix}"

    if _PURE_LATIN_RE.match(core):
        return _apply_cyrillic_casing(to_cyrillic_phonetic(core), core, preserve_case)

    return core if preserve_case else core.lower()


def normalize_text(
    text: str,
    mode: NormalizationMode = "mixed",
    preserve_case: bool = True,
    preserve_punctuation: bool = True,
) -> str:
    """Normalize trilingual KK/RU/EN text under Quraq Canon B (``mixed``) or ``cyrillic`` mode.

    Args:
        text: Input utterance text.
        mode: ``"mixed"`` for Canon B mixed-script with hyphenated affixation, or
            ``"cyrillic"`` for pure Cyrillic rendering.
        preserve_case: Whether to preserve capitalization (and canonical casing).
        preserve_punctuation: Whether to retain punctuation marks.
    """
    if mode not in ("mixed", "cyrillic"):
        raise ValueError(f"Unsupported normalization mode: {mode!r}")

    cleaned = clean_unicode_and_typography(text)
    if not cleaned:
        return ""

    cleaned = _normalize_multi_word_phrases(cleaned, mode=mode, preserve_case=preserve_case)

    out_tokens: list[str] = []
    for raw_tok in cleaned.split(" "):
        if not raw_tok:
            continue
        match = _TOKEN_WRAPPER_RE.match(raw_tok)
        if not match:
            continue
        lead_p, core, trail_p = match.group(1), match.group(2), match.group(3)
        if not core:
            if preserve_punctuation and lead_p:
                out_tokens.append(lead_p)
            continue

        norm_core = (
            _normalize_core_mixed(core, preserve_case=preserve_case)
            if mode == "mixed"
            else _normalize_core_cyrillic(core, preserve_case=preserve_case)
        )
        if preserve_punctuation:
            out_tokens.append(f"{lead_p}{norm_core}{trail_p}")
        else:
            out_tokens.append(norm_core)

    joined = _WHITESPACE_RE.sub(" ", " ".join(out_tokens)).strip()
    if not preserve_case:
        joined = joined.lower()
    return joined


def _canonical_cyrillic_stem(stem: str) -> str:
    """Resolve a Latin or Cyrillic stem to its primary script-agnostic Cyrillic key."""
    lowered = stem.lower()
    if lowered in CANONICAL_LATIN_MAP:
        return CANONICAL_LATIN_MAP[lowered].tts_pronunciation
    if lowered in CYRILLIC_TO_CANONICAL:
        canon = CYRILLIC_TO_CANONICAL[lowered]
        return CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation
    if any("a" <= ch <= "z" for ch in lowered):
        return to_cyrillic_phonetic(stem).lower()
    return lowered


def _match_multi_word_at(
    strict_items: Sequence[tuple[str, str, int]],
    start: int,
) -> tuple[str, str, tuple[int, ...], int] | None:
    """Match a multi-word canonical phrase starting at ``start``, preserving surface & sources."""
    total = len(strict_items)
    for entry in MULTI_WORD_ENTRIES:
        compact_pron = entry.tts_pronunciation.replace(" ", "")
        for variant in (entry.canonical.lower(), *(v.lower() for v in entry.cyrillic_variants)):
            parts = variant.split()
            span_len = len(parts)
            if span_len < 2 or start + span_len > total:
                continue
            if any(strict_items[start + k][0] != parts[k] for k in range(span_len - 1)):
                continue
            last_tok = strict_items[start + span_len - 1][0]
            last_expected = parts[-1]
            raw_surface = " ".join(strict_items[start + k][1] for k in range(span_len))
            src_indices = tuple(dict.fromkeys(strict_items[start + k][2] for k in range(span_len)))
            if last_tok == last_expected:
                return (compact_pron, raw_surface, src_indices, span_len)
            if last_tok.startswith(f"{last_expected}-"):
                suffix = last_tok[len(last_expected) + 1 :]
                if suffix:
                    return (f"{compact_pron}{suffix}", raw_surface, src_indices, span_len)
            if last_tok.startswith(last_expected):
                suffix = last_tok[len(last_expected) :]
                if suffix in _KAZAKH_AFFIX_SET:
                    return (f"{compact_pron}{suffix}", raw_surface, src_indices, span_len)
    return None


def _script_agnostic_token(token: str) -> tuple[str, bool]:
    """Convert one punctuation-stripped lowercased token to its script-agnostic form.

    Returns ``(normalized_token, is_bare_en_stem)``, where ``is_bare_en_stem`` is
    True when the token represents an unambiguous uninflected EN stem eligible to
    merge with an immediately following detached Kazakh suffix token (e.g. ``TikTok та``).
    Homograph Cyrillic tokens (e.g. Russian ``под``) retain standalone equivalence with
    ``pod`` while keeping ``is_bare_en_stem=False`` so ``под те`` / ``подле`` / ``подмен``
    are never corrupted.
    """
    m_hyph = _LATIN_HYPHEN_CYR_RE.match(token)
    if m_hyph:
        stem, suffix = m_hyph.group(1), m_hyph.group(2)
        return (f"{_canonical_cyrillic_stem(stem).replace(' ', '')}{suffix}", False)

    m_glued = _LATIN_GLUED_CYR_RE.match(token)
    if m_glued:
        stem, suffix = m_glued.group(1), m_glued.group(2)
        return (f"{_canonical_cyrillic_stem(stem).replace(' ', '')}{suffix}", False)

    if _PURE_LATIN_RE.match(token):
        return (_canonical_cyrillic_stem(token).replace(" ", ""), True)

    if _PURE_CYRILLIC_RE.match(token):
        if is_assimilated_cyrillic(token):
            return (token, False)
        hybrid = match_cyrillic_hybrid(token, promotable_only=True)
        if hybrid is not None:
            canon_stem, suffix = hybrid
            primary = CANONICAL_LATIN_MAP[canon_stem.lower()].tts_pronunciation.replace(" ", "")
            return (f"{primary}{suffix}", False)
        if token in CYRILLIC_TO_CANONICAL:
            canon = CYRILLIC_TO_CANONICAL[token]
            primary = CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation.replace(" ", "")
            return (primary, token in PROMOTABLE_CYRILLIC_TO_CANONICAL)
        return (token, False)

    # Fallback for hyphenated Cyrillic-only or alphanumeric tokens.
    if "-" in token:
        if token in CYRILLIC_TO_CANONICAL:
            canon = CYRILLIC_TO_CANONICAL[token]
            primary = CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation.replace(" ", "")
            return (primary, token in PROMOTABLE_CYRILLIC_TO_CANONICAL)
        m_cyr_hyph = _CYRILLIC_HYPHEN_CYR_RE.match(token)
        if m_cyr_hyph:
            cyr_stem, suffix = m_cyr_hyph.group(1), m_cyr_hyph.group(2)
            if (
                not is_assimilated_cyrillic(cyr_stem)
                and suffix in _KAZAKH_AFFIX_SET
                and cyr_stem in PROMOTABLE_CYRILLIC_TO_CANONICAL
            ):
                canon = PROMOTABLE_CYRILLIC_TO_CANONICAL[cyr_stem]
                primary = CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation.replace(" ", "")
                return (f"{primary}{suffix}", False)
        parts = [p for p in token.split("-") if p]
        if parts and _PURE_LATIN_RE.match(parts[0]):
            return ("".join(_canonical_cyrillic_stem(p).replace(" ", "") for p in parts), False)
    return (token, False)


def normalize_eval_sequence_with_sources(
    word_texts: Sequence[str],
    *,
    script_agnostic: bool = False,
) -> list[tuple[str, str, tuple[int, ...]]]:
    """Normalize a sequence of word strings for evaluation, preserving source indices.

    Runs the exact same tokenization, multi-word phrase collapse, script-agnostic
    mapping, and detached-suffix merging pipeline across the full sequence,
    guaranteeing that normalizing annotated ``EvalWord`` lists yields identical
    tokens to ``normalize_for_eval(" ".join(w.text for w in words))``.

    Returns a list of ``(eval_token, raw_surface, source_word_indices)`` tuples.
    """
    strict_items: list[tuple[str, str, int]] = []
    for src_idx, text in enumerate(word_texts):
        cleaned = clean_unicode_and_typography(text)
        if not cleaned:
            continue
        for raw in cleaned.split(" "):
            if not raw:
                continue
            stripped = _NON_EVAL_PUNCT_RE.sub("", raw).strip("-")
            if not stripped:
                continue
            strict_items.append((stripped.lower(), raw, src_idx))

    if not script_agnostic:
        return [(tok, raw, (src_idx,)) for tok, raw, src_idx in strict_items]

    converted: list[tuple[str, str, tuple[int, ...], bool]] = []
    idx = 0
    n_items = len(strict_items)
    while idx < n_items:
        mw = _match_multi_word_at(strict_items, idx)
        if mw is not None:
            sa_tok, raw_span, src_indices, span_len = mw
            is_bare = sa_tok in _MULTI_WORD_COMPACT_PRONS
            converted.append((sa_tok, raw_span, src_indices, is_bare))
            idx += span_len
            continue
        norm_tok, raw, src_idx = strict_items[idx]
        sa_tok, is_en_stem = _script_agnostic_token(norm_tok)
        converted.append((sa_tok, raw, (src_idx,), is_en_stem))
        idx += 1

    # Merge detached EN-stem + standalone Kazakh suffix token (e.g. "TikTok та" -> "тиктокта").
    merged: list[tuple[str, str, tuple[int, ...]]] = []
    idx = 0
    total = len(converted)
    while idx < total:
        sa_tok, raw, src_indices, is_en_stem = converted[idx]
        if (
            is_en_stem
            and idx + 1 < total
            and converted[idx + 1][0] in _DETACHED_MERGEABLE_SUFFIXES
            and not converted[idx + 1][3]
        ):
            next_sa, next_raw, next_srcs, _ = converted[idx + 1]
            combined_srcs = tuple(dict.fromkeys((*src_indices, *next_srcs)))
            merged.append((f"{sa_tok}{next_sa}", f"{raw} {next_raw}", combined_srcs))
            idx += 2
            continue
        merged.append((sa_tok, raw, src_indices))
        idx += 1

    return merged


def normalize_eval_tokens_with_surface(
    text: str,
    script_agnostic: bool = False,
) -> list[tuple[str, str]]:
    """Tokenize ``text`` for evaluation, returning ``(eval_token, raw_surface)`` pairs.

    In Strict Policy mode (``script_agnostic=False``), lowercases and strips
    punctuation while preserving script and intra-word hyphens so ``TikTok-та``,
    ``TikTok та``, and ``ТикТокта`` remain strictly distinct.

    In Script-Agnostic mode (``script_agnostic=True``), unifies canonical Latin
    stems and accepted Cyrillic variants via ``pronunciation_map`` (plus phonetic
    G2P fallback), strips intra-word hyphens on hybrids, and merges detached
    EN-stem + Kazakh-suffix pairs (``TikTok та`` -> ``тиктокта``).
    """
    return [
        (tok, raw)
        for tok, raw, _ in normalize_eval_sequence_with_sources(
            [text],
            script_agnostic=script_agnostic,
        )
    ]


def normalize_for_eval(text: str, script_agnostic: bool = False) -> list[str]:
    """Normalize and tokenize ``text`` for WER/SP-WER/IW-WER evaluation."""
    return [tok for tok, _ in normalize_eval_tokens_with_surface(text, script_agnostic)]


def _expand_ms_script_agnostic_token(tok: str) -> list[str]:
    """Convert a single pre-split token for script-agnostic MS-WER with no embedded spaces."""
    # Check full hyphenated Cyrillic variants BEFORE splitting on '-' (e.g. "эй-пи-ай").
    if tok in CYRILLIC_TO_CANONICAL:
        canon = CYRILLIC_TO_CANONICAL[tok]
        return CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation.split()

    m_cyr_hyph = _CYRILLIC_HYPHEN_CYR_RE.match(tok)
    if m_cyr_hyph:
        cyr_stem, suffix = m_cyr_hyph.group(1), m_cyr_hyph.group(2)
        if (
            not is_assimilated_cyrillic(cyr_stem)
            and suffix in _KAZAKH_AFFIX_SET
            and cyr_stem in PROMOTABLE_CYRILLIC_TO_CANONICAL
        ):
            canon = PROMOTABLE_CYRILLIC_TO_CANONICAL[cyr_stem]
            return [*CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation.split(), suffix]

    # Split remaining hyphens and process each morpheme piece cleanly.
    out: list[str] = []
    for piece in _MS_SPLIT_RE.split(tok):
        if not piece:
            continue
        m_glued = _LATIN_GLUED_CYR_RE.match(piece)
        if m_glued:
            stem, suffix = m_glued.group(1), m_glued.group(2)
            if len(stem) >= 2 and (
                suffix in _KAZAKH_AFFIX_SET or canonicalize_stem(stem) is not None
            ):
                out.extend(_canonical_cyrillic_stem(stem).split())
                out.append(suffix)
                continue
        if _PURE_LATIN_RE.match(piece):
            out.extend(_canonical_cyrillic_stem(piece).split())
            continue
        if _PURE_CYRILLIC_RE.match(piece) and not is_assimilated_cyrillic(piece):
            hybrid = match_cyrillic_hybrid(piece, promotable_only=True)
            if hybrid is not None:
                canon_stem, suffix = hybrid
                out.extend(CANONICAL_LATIN_MAP[canon_stem.lower()].tts_pronunciation.split())
                out.append(suffix)
                continue
            if piece in CYRILLIC_TO_CANONICAL:
                canon = CYRILLIC_TO_CANONICAL[piece]
                out.extend(CANONICAL_LATIN_MAP[canon.lower()].tts_pronunciation.split())
                continue
        out.append(piece)
    return out


def split_morpheme_tokens(text: str, *, script_agnostic: bool = False) -> list[str]:
    """Tokenize ``text`` on whitespace and hyphens for Morpheme-Split WER (``MS-WER``).

    Explicitly splits hyphenated hybrids (e.g. ``TikTok-та`` -> ``["tiktok", "та"]``)
    via ``re.split(r"[\\s\\-]+", ...)``. Distinct from SEAME CJK/EN MER and
    ``jiwer.mer`` Match Error Rate.

    When ``script_agnostic=True``, normalizes multi-word phrases and hyphenated
    Cyrillic variants (e.g. ``эй-пи-ай-дан`` -> ``["эйпиай", "дан"]``) before
    splitting on hyphens, decomposes promotable Cyrillic hybrids
    (e.g. ``ТикТокта`` -> ``["тикток", "та"]``, ``ТикТогында`` -> ``["тикток", "ында"]``),
    and guarantees that no emitted token contains embedded whitespace.
    """
    cleaned = clean_unicode_and_typography(text)
    if not cleaned:
        return []
    stripped = _NON_EVAL_PUNCT_RE.sub(" ", cleaned).lower()
    if not script_agnostic:
        return [tok for tok in _MS_SPLIT_RE.split(stripped) if tok]

    # Pre-split on whitespace while keeping hyphens intact so multi-word phrases and
    # hyphenated Cyrillic variants ("эй-пи-ай-дан") are recognized before hyphen-splitting.
    ws_tokens = [tok.strip("-") for tok in stripped.split() if tok.strip("-")]
    strict_items = [(tok, tok, idx) for idx, tok in enumerate(ws_tokens)]

    out: list[str] = []
    idx = 0
    n_items = len(strict_items)
    while idx < n_items:
        mw_matched = False
        for entry in MULTI_WORD_ENTRIES:
            for variant in (entry.canonical.lower(), *(v.lower() for v in entry.cyrillic_variants)):
                parts = variant.split()
                span_len = len(parts)
                if span_len < 2 or idx + span_len > n_items:
                    continue
                if any(strict_items[idx + k][0] != parts[k] for k in range(span_len - 1)):
                    continue
                last_tok = strict_items[idx + span_len - 1][0]
                last_expected = parts[-1]
                pron_parts = entry.tts_pronunciation.split()
                if last_tok == last_expected:
                    out.extend(pron_parts)
                    idx += span_len
                    mw_matched = True
                    break
                if last_tok.startswith(f"{last_expected}-"):
                    suffix = last_tok[len(last_expected) + 1 :]
                    if suffix:
                        out.extend(pron_parts)
                        out.append(suffix)
                        idx += span_len
                        mw_matched = True
                        break
                if last_tok.startswith(last_expected):
                    suffix = last_tok[len(last_expected) :]
                    if suffix in _KAZAKH_AFFIX_SET:
                        out.extend(pron_parts)
                        out.append(suffix)
                        idx += span_len
                        mw_matched = True
                        break
            if mw_matched:
                break
        if mw_matched:
            continue

        out.extend(_expand_ms_script_agnostic_token(strict_items[idx][0]))
        idx += 1

    return out


__all__ = [
    "HarmonyClass",
    "KAZAKH_SPECIFIC_CHARS",
    "NormalizationMode",
    "clean_unicode_and_typography",
    "detect_harmony_class",
    "has_valid_kz_suffix_hyphen",
    "normalize_eval_sequence_with_sources",
    "normalize_eval_tokens_with_surface",
    "normalize_for_eval",
    "normalize_text",
    "split_morpheme_tokens",
]
