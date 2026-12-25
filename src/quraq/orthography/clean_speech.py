"""Conservative, homograph-safe Clean Speech (disfluency & artifact cleaner) for KK / RU / EN.

Removes vocalized hesitations, collapses immediate unhyphenated stutters, repairs
stray/duplicate ASR punctuation artifacts, and restores sentence-start capitalization
while preserving Kazakh/Russian/English real words, Canon B mixed-script hybrids
(``Kubernetes-те``, ``API-дан``, ``TikTok-та``), numbers/ITN, initials, acronyms,
backchannels, and reduplications.

Zero external dependencies; strictly O(N) linear time (ReDoS-safe).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_MAX_INPUT_CHARS: int = 200_000


@dataclass(frozen=True, slots=True)
class CleanSpeechConfig:
    """Configuration for conservative multilingual Clean Speech normalization.

    Attributes:
        remove_fillers: Remove unambiguous KK/RU/EN vocalized hesitation fillers.
        collapse_stutters: Collapse immediate exact word stutters while preserving
            hyphenated reduplications, numbers, and emphatic comma-separated words.
        fix_punctuation: Collapse duplicate/stray punctuation and normalize spacing
            while preserving ellipsis (``...``), decimals, versions, and URLs.
        fix_sentence_case: Capitalize lowercase sentence starts while preserving
            mixed-case brand/tech identifiers (``iPhone``, ``eGov``, ``vLLM``, ``k8s``).
        max_input_chars: Anti-DoS upper bound on input character length (strict ``int >= 1``).
    """

    remove_fillers: bool = True
    collapse_stutters: bool = True
    fix_punctuation: bool = True
    fix_sentence_case: bool = True
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS

    def __post_init__(self) -> None:
        for flag_name in (
            "remove_fillers",
            "collapse_stutters",
            "fix_punctuation",
            "fix_sentence_case",
        ):
            val = getattr(self, flag_name)
            if not isinstance(val, bool):
                raise ValueError(
                    f"CleanSpeechConfig.{flag_name} must be a bool, got {type(val).__name__}."
                )
        if isinstance(self.max_input_chars, bool) or not isinstance(self.max_input_chars, int):
            raise ValueError(
                "CleanSpeechConfig.max_input_chars must be a strict int (not bool), "
                f"got {type(self.max_input_chars).__name__}."
            )
        if self.max_input_chars < 1:
            raise ValueError(
                f"CleanSpeechConfig.max_input_chars must be >= 1, got {self.max_input_chars}."
            )


_DEFAULT_CONFIG = CleanSpeechConfig()

# Hyphenated Cyrillic vocalized pauses ("э-э", "а-а-а", "ы-ы", "м-м", "ә-ә", "ө-ө", "і-і").
_HYPHEN_FILLER_CHARS: frozenset[str] = frozenset("эаымуиоәөі")

# Prolonged repeated-letter Cyrillic vocalizations:
# - >=2 identical chars for letters that never form standalone doubled real words
_PROLONGED_2_CHARS: frozenset[str] = frozenset("эыәөім")
# - >=3 identical chars for letters that can appear doubled in real words or abbreviations
_PROLONGED_3_CHARS: frozenset[str] = frozenset("аоуинс")

# Single-letter Cyrillic hesitation tokens that are NEVER standalone lexical words in KK/RU/EN.
# Real 1-letter words ("а", "и", "о", "у", "в", "к", "с", "я", "ж", "б", "a", "I") are excluded.
_SINGLE_LETTER_FILLERS: frozenset[str] = frozenset("эыәіө")

# Intentional emphatic / lexical repetitions separated by a comma that must NOT be collapsed.
_EMPHATIC_COMMA_WORDS: frozenset[str] = frozenset(
    {
        "да",
        "нет",
        "иә",
        "жоқ",
        "yes",
        "no",
        "ок",
        "окей",
        "okay",
        "ok",
        "ладно",
        "жарайды",
        "алло",
        "привет",
        "сәлем",
        "рахмет",
        "спасибо",
        "please",
        "wait",
        "stop",
        "стоп",
        "тоқта",
    }
)

_WRAPPER_PAIRS: dict[str, str] = {
    "«": "»",
    '"': '"',
    "'": "'",
    "(": ")",
    "[": "]",
}
_OPENING_WRAPPER_CHARS: frozenset[str] = frozenset(_WRAPPER_PAIRS)
_CLOSING_WRAPPER_CHARS: frozenset[str] = frozenset(_WRAPPER_PAIRS.values())
_DASH_TOKENS: frozenset[str] = frozenset({"—", "–"})
_TERMINAL_PUNCT_CHARS: frozenset[str] = frozenset(".?!")

# All regexes below use strictly disjoint character classes -> mathematically O(N) (no ReDoS).
_HORIZ_WS_RE = re.compile(r"[ \t]+")
_DUP_COMMAS_RE = re.compile(r",(?:[ \t]*,)+")
_COMMA_BEFORE_TERM_RE = re.compile(r",[ \t]*([.?!])")
_TERM_BEFORE_COMMA_RE = re.compile(r"([.?!])(?:[ \t]*,)+")
_MULTI_BANG_RE = re.compile(r"!{2,}")
_MULTI_QUEST_RE = re.compile(r"\?{2,}")
_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_LONG_ELLIPSIS_RE = re.compile(r"\.{4,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.?!:;])")
_COMMA_BEFORE_LETTER_RE = re.compile(r",(?=[^\W\d_])")
_LEADING_STRAY_PUNCT_RE = re.compile(r"^[ \t]*[,;:]+[ \t]*")


@dataclass(slots=True)
class _Tok:
    lead: str
    core: str
    trail: str

    def render(self) -> str:
        return f"{self.lead}{self.core}{self.trail}"


def _split_token(raw: str) -> _Tok:
    """Split a non-whitespace token into ``(lead_punct, core, trail_punct)`` in O(len(raw))."""
    n = len(raw)
    first = 0
    while first < n and not raw[first].isalnum():
        first += 1
    if first == n:
        return _Tok(lead=raw, core="", trail="")
    last = n - 1
    while last > first and not raw[last].isalnum():
        last -= 1
    return _Tok(lead=raw[:first], core=raw[first : last + 1], trail=raw[last + 1 :])


def _has_digits(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _is_filler_token(
    tok: _Tok,
    *,
    prev_tok: _Tok | None,
) -> bool:
    """Return True iff ``tok`` is an unmistakable KK/RU/EN hesitation filler."""
    core = tok.core
    if not core or _has_digits(core):
        return False

    low = core.lower()

    # 1. Hyphenated Cyrillic vocalized pauses ("э-э", "а-а-а", "ы-ы", "м-м", "ә-ә", "ө-ө", "і-і").
    #    Protect all-caps technical codes ("А-А") and English hyphenated tokens ("uh-huh", "uh-uh").
    if "-" in low:
        if core.isupper():
            return False
        parts = low.split("-")
        if len(parts) < 2 or any(not p for p in parts):
            return False
        first_ch = parts[0][0]
        if first_ch not in _HYPHEN_FILLER_CHARS:
            return False
        return all(all(ch == first_ch for ch in p) for p in parts)

    if not core.isalpha():
        return False

    # 2. Standalone single-letter Cyrillic hesitation tokens ("э", "ы", "ә", "і", "ө").
    #    Never strip uppercase initials followed by "." (e.g. "Э. Хемингуэй", "Ә. Бөкейхан").
    if len(low) == 1:
        if low not in _SINGLE_LETTER_FILLERS:
            return False
        if core.isupper() and tok.trail.startswith("."):
            return False
        # Guard standalone uppercase Cyrillic "І" (could be a section/Roman numeral I)
        # unless followed by a comma (e.g. "І, ...").
        return not (core == "І" and not tok.trail.startswith(","))

    # 3. Prolonged repeated-letter Cyrillic vocalizations.
    first_ch = low[0]
    if all(ch == first_ch for ch in low):
        if first_ch in _PROLONGED_2_CHARS and len(low) >= 2:
            # Protect Russian/Kazakh millimeter unit "мм" after numbers ("5 мм", "10 мм").
            if low == "мм" and prev_tok is not None and _has_digits(prev_tok.core):
                return False
            # Protect all-caps Roman numerals & acronyms ("ІІІ", "МММ", "ММ", "ЭЭ").
            return not core.isupper()
        if first_ch in _PROLONGED_3_CHARS and len(low) >= 3:
            # Protect all-caps Russian acronyms like "ООО" (LLC) or "ССС".
            return not core.isupper()
        return False

    # 4. Cyrillic thinking/hesitation "хм", "хмм", "хммм" (not all-caps acronym).
    if len(low) >= 2 and low[0] == "х" and all(ch == "м" for ch in low[1:]):
        return not core.isupper()

    # 5. English vocalized fillers ("uh", "uhh", "um", "umm", "erm", "hmm").
    #    Never strip all-caps acronyms ("UM", "UH", "ERM", "HMM") or digit-preceded "um" ("5 um").
    if core.isupper():
        return False
    if low == "um" and prev_tok is not None and _has_digits(prev_tok.core):
        return False
    if low[0] == "u" and (all(ch == "h" for ch in low[1:]) or all(ch == "m" for ch in low[1:])):
        return True
    if len(low) >= 3 and low[:2] == "er" and all(ch == "m" for ch in low[2:]):
        return True
    return len(low) >= 3 and low[0] == "h" and all(ch == "m" for ch in low[1:])


def _is_comma_only_token(tok: _Tok) -> bool:
    return tok.core == "" and bool(tok.lead) and all(ch == "," for ch in tok.lead)


def _ends_with_terminal_punct(tok: _Tok | None) -> bool:
    if tok is None:
        return True
    tail = tok.trail if tok.core else tok.lead
    return bool(tail) and tail[-1] in _TERMINAL_PUNCT_CHARS


def _extract_terminal_punct(s: str) -> str:
    """Extract terminal sentence punctuation (``.``, ``...``, ``?``, ``!``) from ``s``."""
    if "..." in s:
        return "..."
    for ch in s:
        if ch in _TERMINAL_PUNCT_CHARS:
            return ch
    return ""


def _is_dash_token(tok: _Tok) -> bool:
    return tok.core == "" and tok.lead in _DASH_TOKENS


def _cancel_matched_wrappers(opening: str, closing: str) -> tuple[str, str]:
    """Cancel self-contained matching open+close wrapper pairs around a removed filler run."""
    open_chars = list(opening)
    close_chars = list(closing)
    while open_chars and close_chars and _WRAPPER_PAIRS.get(open_chars[-1]) == close_chars[0]:
        open_chars.pop()
        close_chars.pop(0)
    return ("".join(open_chars), "".join(close_chars))


def _remove_fillers_from_tokens(tokens: list[_Tok]) -> list[_Tok]:
    """Remove hesitation filler runs and repair adjacent comma/wrapper/dash attachment in O(N)."""
    out: list[_Tok] = []
    pending_open_lead = ""
    i = 0
    n = len(tokens)

    while i < n:
        prev_tok = out[-1] if out else None
        tok = tokens[i]

        if not _is_filler_token(tok, prev_tok=prev_tok):
            if pending_open_lead:
                tok = _Tok(lead=f"{pending_open_lead}{tok.lead}", core=tok.core, trail=tok.trail)
                pending_open_lead = ""
            out.append(tok)
            i += 1
            continue

        # Consume a maximal contiguous run of filler tokens (including commas between them).
        run_lead = tok.lead
        last_filler_trail = tok.trail
        has_comma_after = "," in tok.trail
        term_after = _extract_terminal_punct(tok.trail)
        j = i + 1

        while j < n:
            nxt = tokens[j]
            if _is_comma_only_token(nxt):
                has_comma_after = True
                j += 1
                continue
            if not term_after and _is_filler_token(nxt, prev_tok=prev_tok):
                last_filler_trail = nxt.trail
                if "," in nxt.trail:
                    has_comma_after = True
                term_after = _extract_terminal_punct(nxt.trail)
                j += 1
                continue
            break

        # Extract opening/closing wrappers and cancel any self-contained pairs ("«э-э»", "(э-э)").
        raw_opening = "".join(ch for ch in run_lead if ch in _OPENING_WRAPPER_CHARS)
        raw_closing = "".join(ch for ch in last_filler_trail if ch in _CLOSING_WRAPPER_CHARS)
        opening, closing = _cancel_matched_wrappers(raw_opening, raw_closing)

        if opening:
            pending_open_lead += opening

        # Inspect whether a comma or standalone dash immediately preceded this filler run.
        at_sentence_start = _ends_with_terminal_punct(prev_tok)
        has_comma_before = False
        if out:
            if _is_comma_only_token(out[-1]):
                has_comma_before = True
                while out and _is_comma_only_token(out[-1]):
                    out.pop()
                at_sentence_start = _ends_with_terminal_punct(out[-1] if out else None)
            elif out[-1].trail.endswith(","):
                has_comma_before = True

        # Collapse duplicate standalone dashes flanking a removed filler ("Привет — э-э — пока.").
        if out and _is_dash_token(out[-1]) and j < n and _is_dash_token(tokens[j]):
            j += 1

        # Reconcile commas, closing wrappers, and terminal punctuation around the removed run.
        at_line_end = j == n
        if closing and out:
            if has_comma_before and out[-1].trail.endswith(","):
                out[-1].trail = out[-1].trail.rstrip(",")
            if term_after and not at_sentence_start:
                close_pos = last_filler_trail.find(closing[0])
                term_pos = last_filler_trail.find(term_after)
                if close_pos != -1 and term_pos != -1 and close_pos < term_pos:
                    out[-1].trail = f"{out[-1].trail}{closing}{term_after}"
                else:
                    out[-1].trail = f"{out[-1].trail}{term_after}{closing}"
            else:
                out[-1].trail = f"{out[-1].trail}{closing}"
                # Preserve a comma explicitly outside the closing wrapper ("«сәлем, э-э», деді").
                if (
                    has_comma_after
                    and not at_line_end
                    and not at_sentence_start
                    and last_filler_trail.endswith(",")
                ):
                    out[-1].trail = f"{out[-1].trail},"
        elif term_after:
            if out and not at_sentence_start:
                if has_comma_before and out[-1].trail.endswith(","):
                    out[-1].trail = out[-1].trail.rstrip(",")
                out[-1].trail = f"{out[-1].trail}{term_after}"
        elif at_sentence_start or at_line_end:
            if out and has_comma_before and out[-1].trail.endswith(","):
                out[-1].trail = out[-1].trail.rstrip(",")
        elif has_comma_before and has_comma_after:
            if out and not out[-1].trail.endswith(","):
                out[-1].trail = f"{out[-1].trail},"
        elif has_comma_before and not has_comma_after and out and out[-1].trail.endswith(","):
            out[-1].trail = out[-1].trail.rstrip(",")

        i = j

    return out


def _collapse_stutters_in_tokens(tokens: list[_Tok]) -> list[_Tok]:
    """Collapse immediate exact alphabetic word stutters in O(N)."""
    if len(tokens) < 2:
        return tokens

    out: list[_Tok] = []
    i = 0
    n = len(tokens)

    while i < n:
        cur = tokens[i]
        # Only collapse pure alphabetic single words (never hyphens, digits, or version tokens).
        if not cur.core or not cur.core.isalpha():
            out.append(cur)
            i += 1
            continue

        cur_low = cur.core.lower()
        merged_trail = cur.trail
        j = i + 1

        while j < n:
            nxt = tokens[j]
            if not nxt.core or not nxt.core.isalpha() or nxt.lead:
                break
            if nxt.core.lower() != cur_low:
                break
            if merged_trail == "":
                merged_trail = nxt.trail
                j += 1
                continue
            if merged_trail == "," and cur_low not in _EMPHATIC_COMMA_WORDS:
                merged_trail = nxt.trail
                j += 1
                continue
            break

        out.append(_Tok(lead=cur.lead, core=cur.core, trail=merged_trail))
        i = j

    return out


def _insert_space_after_commas_non_url(line: str) -> str:
    """Insert a space after commas followed by a letter, skipping URL/email tokens."""
    if "," not in line:
        return line
    parts = line.split(" ")
    for idx, part in enumerate(parts):
        if "," in part and "://" not in part and "@" not in part:
            parts[idx] = _COMMA_BEFORE_LETTER_RE.sub(", ", part)
    return " ".join(parts)


def _fix_punctuation_line(line: str) -> str:
    """Repair duplicate/stray punctuation and whitespace on a single line in O(N)."""
    out = _HORIZ_WS_RE.sub(" ", line).strip()
    if not out:
        return ""
    # Collapse spaces before punctuation FIRST so spaced duplicates ("! !", ". .", ". , .")
    # converge in a single idempotent pass.
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _DUP_COMMAS_RE.sub(",", out)
    out = _insert_space_after_commas_non_url(out)
    out = _COMMA_BEFORE_TERM_RE.sub(r"\1", out)
    out = _TERM_BEFORE_COMMA_RE.sub(r"\1", out)
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _LONG_ELLIPSIS_RE.sub("...", out)
    out = _DOUBLE_DOT_RE.sub(".", out)
    out = _MULTI_BANG_RE.sub("!", out)
    out = _MULTI_QUEST_RE.sub("?", out)
    out = _DUP_COMMAS_RE.sub(",", out)
    out = _LEADING_STRAY_PUNCT_RE.sub("", out)
    out = _HORIZ_WS_RE.sub(" ", out).strip()
    # If line was reduced to stray punctuation only (e.g. "," or ";"), return empty string.
    if out and all(ch in ",;:" for ch in out):
        return ""
    return out


def _is_preserved_brand_or_tech_token(core: str) -> bool:
    """Return True for mixed-case/tech identifiers like ``iPhone``, ``eGov``, ``vLLM``, ``k8s``."""
    if any(ch.isupper() for ch in core[1:]):
        return True
    if any(ch.isdigit() for ch in core):
        return True
    return "://" in core or "@" in core or "." in core


def _fix_sentence_case_line(line: str) -> str:
    """Capitalize lowercase sentence starts while preserving mixed-case brand identifiers."""
    if not line:
        return ""

    raw_tokens = line.split(" ")
    out_tokens: list[str] = []
    at_sentence_start = True

    for raw in raw_tokens:
        if not raw:
            continue
        tok = _split_token(raw)
        if not tok.core:
            out_tokens.append(raw)
            if tok.lead in ("!", "?") or (tok.lead == "."):
                at_sentence_start = True
            continue

        core = tok.core
        if at_sentence_start and core[0].islower() and not _is_preserved_brand_or_tech_token(core):
            core = core[0].upper() + core[1:]

        rendered = f"{tok.lead}{core}{tok.trail}"
        out_tokens.append(rendered)

        # Determine if token ends a sentence (ignoring ellipsis "..." and 1-letter abbr "т.б.").
        trail = tok.trail
        if trail.endswith(("!", "?")):
            at_sentence_start = True
        elif trail.endswith(".") and not trail.endswith("..."):
            # Do not treat lowercase single-letter abbreviations ("т.б.", "г.") as sentence end.
            at_sentence_start = not (len(tok.core) == 1 and tok.core.islower()) and not (
                "." in tok.core and tok.core.rsplit(".", maxsplit=1)[-1].islower()
            )
        else:
            at_sentence_start = False

    return " ".join(out_tokens)


def _clean_line(line: str, config: CleanSpeechConfig) -> str:
    stripped = line.strip()
    if not stripped:
        return ""

    tokens = [_split_token(raw) for raw in stripped.split()]
    if config.remove_fillers:
        tokens = _remove_fillers_from_tokens(tokens)
    if config.collapse_stutters:
        tokens = _collapse_stutters_in_tokens(tokens)

    text = " ".join(tok.render() for tok in tokens if tok.lead or tok.core or tok.trail)
    if not text:
        return ""

    if config.fix_punctuation:
        text = _fix_punctuation_line(text)
    if config.fix_sentence_case and text:
        text = _fix_sentence_case_line(text)
    return text


def clean_speech(text: str, config: CleanSpeechConfig | None = None) -> str:
    """Clean ASR disfluencies, immediate stutters, and punctuation artifacts from ``text``.

    Args:
        text: Raw transcript string (KK / RU / EN or code-switched Canon B).
        config: Optional :class:`CleanSpeechConfig`. Uses conservative defaults if omitted.

    Returns:
        Cleaned transcript string.

    Raises:
        ValueError: If ``text`` is not a ``str``, ``config`` is not a ``CleanSpeechConfig``,
            or ``len(text) > config.max_input_chars``.
    """
    if not isinstance(text, str):
        raise ValueError(f"clean_speech() expects str, got {type(text).__name__}.")

    cfg = _DEFAULT_CONFIG if config is None else config
    if not isinstance(cfg, CleanSpeechConfig):
        raise ValueError(
            f"clean_speech() config must be CleanSpeechConfig or None, got {type(cfg).__name__}."
        )
    if len(text) > cfg.max_input_chars:
        raise ValueError(
            f"Input text length ({len(text)}) exceeds max_input_chars ({cfg.max_input_chars})."
        )
    text = unicodedata.normalize("NFC", text)
    if not text or not text.strip():
        return ""

    if "\n" not in text and "\r" not in text:
        return _clean_line(text, cfg)

    normalized_newlines = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [_clean_line(line, cfg) for line in normalized_newlines.split("\n")]
    return "\n".join(cleaned_lines).strip("\n")


__all__ = [
    "DEFAULT_MAX_INPUT_CHARS",
    "CleanSpeechConfig",
    "clean_speech",
]
