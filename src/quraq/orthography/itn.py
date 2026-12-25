"""Conservative, homograph-safe multilingual Inverse Text Normalization (ITN) for RU / KK / EN.

Converts spelled-out numbers into standard Arabic digits (matching FLEURS / YODAS / Canon B)
with zero external dependencies, strict O(N) linear scanning, and strong homograph protection
so ordinary prose, idioms, and Canon B mixed-script tokens (e.g. ``Kubernetes-те``,
``TikTok-та``, ``API-лар``) are never corrupted.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

MAX_ITN_INPUT_CHARS: int = 1_000_000
MAX_MANIFEST_LINE_BYTES: int = 1_048_576
SUPPORTED_ITN_LANGUAGES: frozenset[str] = frozenset({"ru", "kk", "en"})
_FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400

_NON_WS_RE = re.compile(r"\S+")
_KAZAKH_SPECIFIC_CHAR_SET: frozenset[str] = frozenset("ӘәҒғҚқҢңӨөҰұҮүҺһІі")


@dataclass(frozen=True, slots=True)
class ITNConfig:
    """Configuration for conservative multilingual Inverse Text Normalization.

    Attributes:
        languages: Ordered subset of ``{"ru", "kk", "en"}`` to apply. Must be non-empty.
        min_standalone_value: Minimum numeric value (strict ``int >= 2``) required before a
            standalone single-word cardinal is converted outside percentage, currency,
            decimal, year, or safe ordinal contexts.
        convert_percentages: Convert ``<number> процент*/пайыз/percent`` expressions.
        convert_years: Convert spoken calendar years in year contexts (RU/KK) and 4-digit
            spoken English years (e.g. ``nineteen ninety nine`` -> ``1999``).
        convert_ordinals_with_context: Convert ordinals only in unambiguous date, century,
            floor, and article/clause/chapter contexts.
    """

    languages: tuple[str, ...] = ("ru", "kk", "en")
    min_standalone_value: int = 10
    convert_percentages: bool = True
    convert_years: bool = True
    convert_ordinals_with_context: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.languages, tuple) or not self.languages:
            raise ValueError("ITNConfig.languages must be a non-empty tuple of language codes.")
        seen: set[str] = set()
        for lang in self.languages:
            if not isinstance(lang, str) or lang not in SUPPORTED_ITN_LANGUAGES:
                raise ValueError(
                    f"Unsupported ITN language {lang!r}; "
                    f"expected subset of {sorted(SUPPORTED_ITN_LANGUAGES)}."
                )
            if lang in seen:
                raise ValueError(f"Duplicate language {lang!r} in ITNConfig.languages.")
            seen.add(lang)

        if isinstance(self.min_standalone_value, bool) or not isinstance(
            self.min_standalone_value, int
        ):
            raise ValueError(
                "ITNConfig.min_standalone_value must be a strict int (not bool), "
                f"got {type(self.min_standalone_value).__name__}."
            )
        if self.min_standalone_value < 2:
            raise ValueError(
                f"ITNConfig.min_standalone_value must be >= 2, got {self.min_standalone_value}."
            )

        for flag_name in (
            "convert_percentages",
            "convert_years",
            "convert_ordinals_with_context",
        ):
            flag_val = getattr(self, flag_name)
            if not isinstance(flag_val, bool):
                raise ValueError(
                    f"ITNConfig.{flag_name} must be a bool, got {type(flag_val).__name__}."
                )


_DEFAULT_CONFIG = ITNConfig()


@dataclass(frozen=True, slots=True)
class _Token:
    start: int
    end: int
    raw: str
    lead_punct: str
    core: str
    trail_punct: str
    lower: str
    ru_key: str  # lower with 'ё' -> 'е' for Russian lookup only


@dataclass(frozen=True, slots=True)
class _ParsedSpan:
    end_idx: int  # exclusive token index
    replacement: str | None  # None means preserve/skip [start, end_idx) untouched
    keep_last_trailing_punct: bool = True


# ---------------------------------------------------------------------------
# Russian (ru) lexicons
# ---------------------------------------------------------------------------

_RU_ZERO: frozenset[str] = frozenset({"ноль", "нуль", "нуля", "нулю", "нулем", "нуле"})

# Note: "одни/одних/одними" ("some/alone") and "раз"/"пара" are intentionally excluded.
_RU_UNITS: dict[str, int] = {
    "один": 1,
    "одна": 1,
    "одно": 1,
    "одного": 1,
    "одной": 1,
    "одному": 1,
    "одну": 1,
    "одним": 1,
    "одном": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "двум": 2,
    "двумя": 2,
    "три": 3,
    "трех": 3,
    "трем": 3,
    "тремя": 3,
    "четыре": 4,
    "четырех": 4,
    "четырем": 4,
    "четырьмя": 4,
    "пять": 5,
    "пяти": 5,
    "пятью": 5,
    "шесть": 6,
    "шести": 6,
    "шестью": 6,
    "семь": 7,
    "семи": 7,
    "семью": 7,  # Guarded against accusative of "семья" in compound parser
    "восемь": 8,
    "восьми": 8,
    "восемью": 8,
    "восьмью": 8,
    "девять": 9,
    "девяти": 9,
    "девятью": 9,
}

# Forms that can grammatically precede instrumental "семью" (7) in Russian.
_RU_INSTRUMENTAL_PREFIXES: frozenset[str] = frozenset(
    {
        "двадцатью",
        "тридцатью",
        "сорока",
        "пятьюдесятью",
        "шестьюдесятью",
        "семьюдесятью",
        "восемьюдесятью",
        "восьмьюдесятью",
        "девяноста",
        "ста",
        "двумястами",
        "тремястами",
        "четырьмястами",
        "пятьюстами",
        "шестьюстами",
        "семьюстами",
        "восемьюстами",
        "восьмьюстами",
        "девятьюстами",
        "тысячью",
        "тысячей",
        "тысячею",
        "тысячами",
        "миллионом",
        "миллионами",
        "миллиардом",
        "миллиардами",
    }
)

_RU_TEENS: dict[str, int] = {
    "десять": 10,
    "десяти": 10,
    "десятью": 10,
    "одиннадцать": 11,
    "одиннадцати": 11,
    "одиннадцатью": 11,
    "двенадцать": 12,
    "двенадцати": 12,
    "двенадцатью": 12,
    "тринадцать": 13,
    "тринадцати": 13,
    "тринадцатью": 13,
    "четырнадцать": 14,
    "четырнадцати": 14,
    "четырнадцатью": 14,
    "пятнадцать": 15,
    "пятнадцати": 15,
    "пятнадцатью": 15,
    "шестнадцать": 16,
    "шестнадцати": 16,
    "шестнадцатью": 16,
    "семнадцать": 17,
    "семнадцати": 17,
    "семнадцатью": 17,
    "восемнадцать": 18,
    "восемнадцати": 18,
    "восемнадцатью": 18,
    "девятнадцать": 19,
    "девятнадцати": 19,
    "девятнадцатью": 19,
}

_RU_TENS: dict[str, int] = {
    "двадцать": 20,
    "двадцати": 20,
    "двадцатью": 20,
    "тридцать": 30,
    "тридцати": 30,
    "тридцатью": 30,
    "сорок": 40,
    "сорока": 40,  # Ambiguous standalone ("magpie"); guarded below
    "пятьдесят": 50,
    "пятидесяти": 50,
    "пятьюдесятью": 50,
    "шестьдесят": 60,
    "шестидесяти": 60,
    "шестьюдесятью": 60,
    "семьдесят": 70,
    "семидесяти": 70,
    "семьюдесятью": 70,
    "восемьдесят": 80,
    "восьмидесяти": 80,
    "восемьюдесятью": 80,
    "восьмьюдесятью": 80,
    "девяносто": 90,
    "девяноста": 90,
}

_RU_HUNDREDS: dict[str, int] = {
    "сто": 100,
    "ста": 100,
    "двести": 200,
    "двухсот": 200,
    "двумстам": 200,
    "двумястами": 200,
    "двухстах": 200,
    "триста": 300,
    "трехсот": 300,
    "тремстам": 300,
    "тремястами": 300,
    "трехстах": 300,
    "четыреста": 400,
    "четырехсот": 400,
    "четыремстам": 400,
    "четырьмястами": 400,
    "четырехстах": 400,
    "пятьсот": 500,
    "пятисот": 500,
    "пятистам": 500,
    "пятьюстами": 500,
    "пятистах": 500,
    "шестьсот": 600,
    "шестисот": 600,
    "шестистам": 600,
    "шестьюстами": 600,
    "шестистах": 600,
    "семьсот": 700,
    "семисот": 700,
    "семистам": 700,
    "семьюстами": 700,
    "семистах": 700,
    "восемьсот": 800,
    "восьмисот": 800,
    "восьмистам": 800,
    "восемьюстами": 800,
    "восьмьюстами": 800,
    "восьмистах": 800,
    "девятьсот": 900,
    "девятисот": 900,
    "девятистам": 900,
    "девятьюстами": 900,
    "девятистах": 900,
}

# Scale word -> (multiplier, allow_bare_standalone, allow_bare_with_following)
_RU_SCALES: dict[str, tuple[int, bool, bool]] = {
    "тысяча": (1_000, True, True),
    "тысячу": (1_000, True, True),
    "тысячей": (1_000, False, True),
    "тысячею": (1_000, False, True),
    "тысячью": (1_000, False, True),
    "тысячи": (1_000, False, False),
    "тысяч": (1_000, False, False),
    "тысяче": (1_000, False, False),
    "тысячам": (1_000, False, False),
    "тысячами": (1_000, False, False),
    "тысячах": (1_000, False, False),
    "миллион": (1_000_000, False, True),
    "миллиона": (1_000_000, False, False),
    "миллиону": (1_000_000, False, False),
    "миллионом": (1_000_000, False, False),
    "миллионе": (1_000_000, False, False),
    "миллионы": (1_000_000, False, False),
    "миллионов": (1_000_000, False, False),
    "миллионам": (1_000_000, False, False),
    "миллионами": (1_000_000, False, False),
    "миллионах": (1_000_000, False, False),
    "миллиард": (1_000_000_000, False, True),
    "миллиарда": (1_000_000_000, False, False),
    "миллиарду": (1_000_000_000, False, False),
    "миллиардом": (1_000_000_000, False, False),
    "миллиарде": (1_000_000_000, False, False),
    "миллиарды": (1_000_000_000, False, False),
    "миллиардов": (1_000_000_000, False, False),
    "миллиардам": (1_000_000_000, False, False),
    "миллиардами": (1_000_000_000, False, False),
    "миллиардах": (1_000_000_000, False, False),
}

_RU_AMBIGUOUS_STANDALONE: frozenset[str] = frozenset({"сорока"})
_RU_HYPERBOLIC_IDIOM_WORDS: frozenset[str] = frozenset({"сто", "тысяча", "тысячу"})
_RU_HYPERBOLIC_IDIOM_FOLLOWERS: frozenset[str] = frozenset(
    {"раз", "извинений", "чертей", "мелочей", "благодарностей"}
)

_RU_PERCENT_WORDS: frozenset[str] = frozenset(
    {
        "процент",
        "процента",
        "процентов",
        "проценту",
        "процентом",
        "проценте",
        "процентам",
        "процентами",
        "процентах",
    }
)

_RU_CURRENCY_WORDS: frozenset[str] = frozenset(
    {
        "рубль",
        "рубля",
        "рублей",
        "рублю",
        "рублем",
        "рубле",
        "рублям",
        "рублями",
        "рублях",
        "копейка",
        "копейки",
        "копеек",
        "копейке",
        "копейку",
        "тенге",
        "доллар",
        "доллара",
        "долларов",
        "доллару",
        "долларом",
        "долларе",
        "долларам",
        "долларами",
        "евро",
    }
)

_RU_DECIMAL_WHOLE_WORDS: frozenset[str] = frozenset(
    {"целая", "целых", "целой", "целую", "целым", "целом"}
)

_RU_DECIMAL_DENOMS: dict[str, tuple[int, int]] = {
    # word -> (max_frac_val, zero_pad_width)
    "десятая": (9, 1),
    "десятых": (9, 1),
    "десятой": (9, 1),
    "десятую": (9, 1),
    "десятым": (9, 1),
    "сотая": (99, 2),
    "сотых": (99, 2),
    "сотой": (99, 2),
    "сотую": (99, 2),
    "сотым": (99, 2),
    "тысячная": (999, 3),
    "тысячных": (999, 3),
    "тысячной": (999, 3),
    "тысячную": (999, 3),
    "тысячным": (999, 3),
}

_RU_YEAR_WORDS: frozenset[str] = frozenset({"год", "года", "году", "годом"})

_RU_MONTH_GENITIVE_WORDS: frozenset[str] = frozenset(
    {
        "января",
        "февраля",
        "марта",
        "апреля",
        "мая",
        "июня",
        "июля",
        "августа",
        "сентября",
        "октября",
        "ноября",
        "декабря",
    }
)

_RU_CENTURY_WORDS: frozenset[str] = frozenset({"век", "века", "веке", "веку", "веком"})
_RU_FLOOR_WORDS: frozenset[str] = frozenset({"этаж", "этажа", "этаже", "этажу", "этажом"})
_RU_ARTICLE_WORDS: frozenset[str] = frozenset(
    {
        "статья",
        "статьи",
        "статье",
        "статью",
        "статьей",
        "глава",
        "главы",
        "главе",
        "главу",
        "главой",
        "пункт",
        "пункта",
        "пункте",
        "пункту",
        "пунктом",
    }
)


def _build_ru_ordinals() -> tuple[dict[str, tuple[int, str, bool]], dict[str, tuple[int, bool]]]:
    """Build exact Russian ordinal lookup tables (no heuristic stem stripping).

    Returns:
        ``(ordinals_map, compound_thousand_ordinals)`` where:
        - ``ordinals_map[word] = (value, slot_kind, is_singular)``
          with ``slot_kind`` in ``{"unit", "teen", "ten", "hundred", "thousand"}``
        - ``compound_thousand_ordinals[word] = (value, is_singular)`` for words like
          ``двухтысячного`` (2000).
    """
    hard_sg = ("ый", "ой", "ая", "ое", "ого", "ой", "ому", "ую", "ым", "ом")
    hard_pl = ("ые", "ых", "ым", "ыми")

    stem_specs: list[tuple[str, int, str, tuple[str, ...], tuple[str, ...]]] = [
        ("перв", 1, "unit", hard_sg, hard_pl),
        ("втор", 2, "unit", hard_sg, hard_pl),
        (
            "трет",
            3,
            "unit",
            ("ий", "ья", "ье", "ьего", "ьей", "ьему", "ью", "ьим", "ьем"),
            ("ьи", "ьих", "ьим", "ьими"),
        ),
        ("четверт", 4, "unit", hard_sg, hard_pl),
        ("пят", 5, "unit", hard_sg, hard_pl),
        ("шест", 6, "unit", hard_sg, hard_pl),
        ("седьм", 7, "unit", hard_sg, hard_pl),
        ("восьм", 8, "unit", hard_sg, hard_pl),
        ("девят", 9, "unit", hard_sg, hard_pl),
        ("десят", 10, "teen", hard_sg, hard_pl),
        ("одиннадцат", 11, "teen", hard_sg, hard_pl),
        ("двенадцат", 12, "teen", hard_sg, hard_pl),
        ("тринадцат", 13, "teen", hard_sg, hard_pl),
        ("четырнадцат", 14, "teen", hard_sg, hard_pl),
        ("пятнадцат", 15, "teen", hard_sg, hard_pl),
        ("шестнадцат", 16, "teen", hard_sg, hard_pl),
        ("семнадцат", 17, "teen", hard_sg, hard_pl),
        ("восемнадцат", 18, "teen", hard_sg, hard_pl),
        ("девятнадцат", 19, "teen", hard_sg, hard_pl),
        ("двадцат", 20, "ten", hard_sg, hard_pl),
        ("тридцат", 30, "ten", hard_sg, hard_pl),
        ("сороков", 40, "ten", hard_sg, hard_pl),
        ("пятидесят", 50, "ten", hard_sg, hard_pl),
        ("шестидесят", 60, "ten", hard_sg, hard_pl),
        ("семидесят", 70, "ten", hard_sg, hard_pl),
        ("восьмидесят", 80, "ten", hard_sg, hard_pl),
        ("девяност", 90, "ten", hard_sg, hard_pl),
        ("сот", 100, "hundred", hard_sg, hard_pl),
        ("двухсот", 200, "hundred", hard_sg, hard_pl),
        ("трехсот", 300, "hundred", hard_sg, hard_pl),
        ("четырехсот", 400, "hundred", hard_sg, hard_pl),
        ("пятисот", 500, "hundred", hard_sg, hard_pl),
        ("шестисот", 600, "hundred", hard_sg, hard_pl),
        ("семисот", 700, "hundred", hard_sg, hard_pl),
        ("восьмисот", 800, "hundred", hard_sg, hard_pl),
        ("девятисот", 900, "hundred", hard_sg, hard_pl),
        ("тысячн", 1000, "thousand", hard_sg, hard_pl),
    ]

    ordinals: dict[str, tuple[int, str, bool]] = {}
    for stem, val, kind, sg_ends, pl_ends in stem_specs:
        # Insert plural first so ambiguous dative/instrumental "-ым"/"-ьим" stays singular-capable.
        for end in pl_ends:
            ordinals[f"{stem}{end}"] = (val, kind, False)
        for end in sg_ends:
            ordinals[f"{stem}{end}"] = (val, kind, True)

    compound_thousands: dict[str, tuple[int, bool]] = {}
    for stem, val in (("двухтысячн", 2000), ("трехтысячн", 3000)):
        for end in hard_pl:
            compound_thousands[f"{stem}{end}"] = (val, False)
        for end in hard_sg:
            compound_thousands[f"{stem}{end}"] = (val, True)

    return ordinals, compound_thousands


_RU_ORDINALS, _RU_COMPOUND_THOUSAND_ORDINALS = _build_ru_ordinals()

# ---------------------------------------------------------------------------
# Kazakh (kk) lexicons
# ---------------------------------------------------------------------------

_KK_ZERO: frozenset[str] = frozenset({"нөл"})

_KK_UNITS: dict[str, int] = {
    "бір": 1,
    "екі": 2,
    "үш": 3,
    "төрт": 4,
    "бес": 5,
    "алты": 6,
    "жеті": 7,
    "сегіз": 8,
    "тоғыз": 9,
}

_KK_TENS: dict[str, int] = {
    "он": 10,
    "жиырма": 20,
    "отыз": 30,
    "қырық": 40,
    "елу": 50,
    "алпыс": 60,
    "жетпіс": 70,
    "сексен": 80,
    "тоқсан": 90,
}

_KK_HUNDRED_WORD = "жүз"

_KK_SCALES: dict[str, int] = {
    "мың": 1_000,
    "миллион": 1_000_000,
    "миллиард": 1_000_000_000,
}

_KK_ORDINALS: dict[str, tuple[int, str]] = {
    "бірінші": (1, "unit"),
    "екінші": (2, "unit"),
    "үшінші": (3, "unit"),
    "төртінші": (4, "unit"),
    "бесінші": (5, "unit"),
    "алтыншы": (6, "unit"),
    "жетінші": (7, "unit"),
    "сегізінші": (8, "unit"),
    "тоғызыншы": (9, "unit"),
    "оныншы": (10, "ten"),
    "жиырмасыншы": (20, "ten"),
    "жиырманшы": (20, "ten"),
    "отызыншы": (30, "ten"),
    "қырқыншы": (40, "ten"),
    "қырықыншы": (40, "ten"),
    "елуінші": (50, "ten"),
    "алпысыншы": (60, "ten"),
    "жетпісінші": (70, "ten"),
    "сексенінші": (80, "ten"),
    "тоқсаныншы": (90, "ten"),
    "жүзінші": (100, "hundred"),
    "мыңыншы": (1000, "thousand"),
}

_KK_ZHUZ_PREFIXES: frozenset[str] = frozenset({"ұлы", "орта", "кіші"})
_KK_ZHUZ_HYPERBOLIC_FOLLOWERS: frozenset[str] = frozenset({"рет", "рахмет"})
_KK_TERM_PREFIXES: frozenset[str] = frozenset(
    {"бірінші", "екінші", "үшінші", "төртінші", "1", "2", "3", "4"}
)

_KK_PERCENT_BARE: str = "пайыз"
_KK_PERCENT_INFLECTED: frozenset[str] = frozenset(
    {
        "пайызы",
        "пайызға",
        "пайызды",
        "пайыздық",
        "пайыздан",
        "пайызбен",
        "пайызын",
        "пайызына",
        "пайызда",
        "пайыздың",
    }
)

_KK_CURRENCY_WORDS: frozenset[str] = frozenset(
    {
        "теңге",
        "теңгеге",
        "теңгеден",
        "теңгені",
        "теңгенің",
        "доллар",
        "долларға",
        "доллардан",
        "евро",
        "рубль",
    }
)

_KK_DECIMAL_DENOMS: dict[str, tuple[int, int]] = {
    "оннан": (9, 1),
    "жүзден": (99, 2),
    "мыңнан": (999, 3),
}

_KK_YEAR_WORDS: frozenset[str] = frozenset(
    {"жыл", "жылы", "жылғы", "жылдың", "жылдан", "жылға", "жылда"}
)

_KK_MONTH_WORDS: frozenset[str] = frozenset(
    {
        "қаңтар",
        "қаңтарда",
        "қаңтардың",
        "ақпан",
        "ақпанда",
        "ақпанның",
        "наурыз",
        "наурызда",
        "наурыздың",
        "сәуір",
        "сәуірде",
        "сәуірдің",
        "мамыр",
        "мамырда",
        "мамырдың",
        "маусым",
        "маусымда",
        "маусымның",
        "шілде",
        "шілдеде",
        "шілденің",
        "тамыз",
        "тамызда",
        "тамыздың",
        "қыркүйек",
        "қыркүйекте",
        "қыркүйектің",
        "қазан",
        "қазанда",
        "қазанның",
        "қараша",
        "қарашада",
        "қарашаның",
        "желтоқсан",
        "желтоқсанда",
        "желтоқсанның",
    }
)

_KK_CENTURY_WORDS: frozenset[str] = frozenset(
    {"ғасыр", "ғасырда", "ғасырдың", "ғасырдан", "ғасырға"}
)
_KK_FLOOR_WORDS: frozenset[str] = frozenset(
    {"қабат", "қабатта", "қабатқа", "қабаттан", "қабатында"}
)
_KK_ARTICLE_WORDS: frozenset[str] = frozenset({"бап", "бабы", "бабында", "бабының", "бапқа"})

_KK_LOCAL_ON_SCALE_FOLLOWERS: frozenset[str] = (
    _KK_CURRENCY_WORDS
    | _KK_PERCENT_INFLECTED
    | frozenset({_KK_PERCENT_BARE, "адам", "жыл", "метр", "тонна", "километр"})
)

# ---------------------------------------------------------------------------
# English (en) lexicons
# ---------------------------------------------------------------------------

_EN_ZERO: str = "zero"

_EN_UNITS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_EN_TEENS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_EN_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_EN_SCALES: dict[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_EN_ORDINALS: dict[str, tuple[int, str]] = {
    "first": (1, "unit"),
    "second": (2, "unit"),
    "third": (3, "unit"),
    "fourth": (4, "unit"),
    "fifth": (5, "unit"),
    "sixth": (6, "unit"),
    "seventh": (7, "unit"),
    "eighth": (8, "unit"),
    "ninth": (9, "unit"),
    "tenth": (10, "teen"),
    "eleventh": (11, "teen"),
    "twelfth": (12, "teen"),
    "thirteenth": (13, "teen"),
    "fourteenth": (14, "teen"),
    "fifteenth": (15, "teen"),
    "sixteenth": (16, "teen"),
    "seventeenth": (17, "teen"),
    "eighteenth": (18, "teen"),
    "nineteenth": (19, "teen"),
    "twentieth": (20, "ten"),
    "thirtieth": (30, "ten"),
    "fortieth": (40, "ten"),
    "fiftieth": (50, "ten"),
    "sixtieth": (60, "ten"),
    "seventieth": (70, "ten"),
    "eightieth": (80, "ten"),
    "ninetieth": (90, "ten"),
}

_EN_CURRENCY_WORDS: frozenset[str] = frozenset(
    {"dollar", "dollars", "euro", "euros", "tenge", "ruble", "rubles"}
)

_EN_YEAR_FIRST_HALVES: dict[str, int] = {
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_EN_YEAR_PRECEDING_CUES: frozenset[str] = frozenset(
    {
        "in",
        "since",
        "from",
        "until",
        "before",
        "after",
        "around",
        "circa",
        "year",
        "born",
        "during",
        "of",
        "by",
    }
)

_EN_YEAR_BLOCKING_FOLLOWERS: frozenset[str] = _EN_CURRENCY_WORDS | frozenset(
    {
        "pound",
        "pounds",
        "buck",
        "bucks",
        "cent",
        "cents",
        "yen",
        "yuan",
        "franc",
        "francs",
        "peso",
        "pesos",
        "rupee",
        "rupees",
        "minute",
        "minutes",
        "second",
        "seconds",
        "hour",
        "hours",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "people",
        "person",
        "persons",
        "time",
        "times",
        "item",
        "items",
        "page",
        "pages",
        "meter",
        "meters",
        "metre",
        "metres",
        "mile",
        "miles",
        "kilometer",
        "kilometers",
        "kilometre",
        "kilometres",
        "km",
        "kg",
        "gram",
        "grams",
        "kilogram",
        "kilograms",
        "liter",
        "liters",
        "litre",
        "litres",
        "foot",
        "feet",
        "inch",
        "inches",
        "yard",
        "yards",
        "ton",
        "tons",
        "student",
        "students",
        "user",
        "users",
    }
)

_EN_DIGITS: dict[str, int] = {"zero": 0, **_EN_UNITS}


# ---------------------------------------------------------------------------
# Tokenization & boundary helpers (strictly O(N))
# ---------------------------------------------------------------------------


def _split_token_punct(raw: str) -> tuple[str, str, str]:
    """Split a non-whitespace token into ``(lead_punct, core, trail_punct)`` in O(len(raw))."""
    n = len(raw)
    first = 0
    while first < n and not raw[first].isalnum():
        first += 1
    if first == n:
        return (raw, "", "")
    last = n - 1
    while last > first and not raw[last].isalnum():
        last -= 1
    return (raw[:first], raw[first : last + 1], raw[last + 1 :])


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    for match in _NON_WS_RE.finditer(text):
        raw = match.group(0)
        lead, core, trail = _split_token_punct(raw)
        lower = core.lower()
        ru_key = lower.replace("ё", "е") if "ё" in lower else lower
        tokens.append(
            _Token(
                start=match.start(),
                end=match.end(),
                raw=raw,
                lead_punct=lead,
                core=core,
                trail_punct=trail,
                lower=lower,
                ru_key=ru_key,
            )
        )
    return tokens


def _can_join(text: str, tokens: Sequence[_Token], left_idx: int, right_idx: int) -> bool:
    """Return True if ``tokens[left_idx]`` and ``tokens[right_idx]`` can belong to one phrase."""
    if right_idx >= len(tokens):
        return False
    left = tokens[left_idx]
    right = tokens[right_idx]
    if left.trail_punct or right.lead_punct:
        return False
    sep = text[left.end : right.start]
    return "\n" not in sep and "\r" not in sep


def _en_ordinal_suffix(value: int) -> str:
    mod100 = value % 100
    if 11 <= mod100 <= 13:
        return "th"
    mod10 = value % 10
    if mod10 == 1:
        return "st"
    if mod10 == 2:
        return "nd"
    if mod10 == 3:
        return "rd"
    return "th"


def _parse_en_hyphen_tens_unit(lower: str) -> int | None:
    if "-" not in lower:
        return None
    parts = lower.split("-")
    if len(parts) != 2:
        return None
    tens = _EN_TENS.get(parts[0])
    unit = _EN_UNITS.get(parts[1])
    if tens is not None and unit is not None:
        return tens + unit
    return None


def _parse_en_hyphen_ordinal(lower: str) -> int | None:
    if "-" not in lower:
        return None
    parts = lower.split("-")
    if len(parts) != 2:
        return None
    tens = _EN_TENS.get(parts[0])
    ord_info = _EN_ORDINALS.get(parts[1])
    if tens is not None and ord_info is not None and ord_info[1] == "unit":
        return tens + ord_info[0]
    return None


# ---------------------------------------------------------------------------
# Russian (ru) parser
# ---------------------------------------------------------------------------


def _ru_parse_under_1000(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
    prev_ru_key: str | None = None,
) -> tuple[int, int, bool, bool] | None:
    """Parse a Russian ``1..999`` cardinal (or ordinal-ending) group.

    Returns ``(value, next_idx, ended_with_ordinal, ordinal_is_singular)`` or ``None``.
    """
    n = len(tokens)
    if start >= n:
        return None

    idx = start
    total = 0
    consumed = 0
    last_ru_key = prev_ru_key

    # Optional hundreds slot
    k = tokens[idx].ru_key
    if k in _RU_HUNDREDS:
        total += _RU_HUNDREDS[k]
        last_ru_key = k
        idx += 1
        consumed += 1
        if idx < n and not _can_join(text, tokens, idx - 1, idx):
            return (total, idx, False, False)
    elif allow_ordinal_end and k in _RU_ORDINALS and _RU_ORDINALS[k][1] == "hundred":
        val, _, is_sg = _RU_ORDINALS[k]
        return (val, idx + 1, True, is_sg)

    if idx < n and (consumed == 0 or _can_join(text, tokens, idx - 1, idx)):
        k = tokens[idx].ru_key
        if k in _RU_TEENS:
            total += _RU_TEENS[k]
            return (total, idx + 1, False, False)
        if allow_ordinal_end and k in _RU_ORDINALS and _RU_ORDINALS[k][1] == "teen":
            val, _, is_sg = _RU_ORDINALS[k]
            return (total + val, idx + 1, True, is_sg)
        if k in _RU_TENS:
            total += _RU_TENS[k]
            last_ru_key = k
            idx += 1
            consumed += 1
            if idx < n and _can_join(text, tokens, idx - 1, idx):
                k2 = tokens[idx].ru_key
                if k2 in _RU_UNITS:
                    if k2 == "семью" and last_ru_key not in _RU_INSTRUMENTAL_PREFIXES:
                        return (total, idx, False, False)
                    total += _RU_UNITS[k2]
                    return (total, idx + 1, False, False)
                if allow_ordinal_end and k2 in _RU_ORDINALS and _RU_ORDINALS[k2][1] == "unit":
                    val, _, is_sg = _RU_ORDINALS[k2]
                    return (total + val, idx + 1, True, is_sg)
            return (total, idx, False, False)
        if allow_ordinal_end and k in _RU_ORDINALS and _RU_ORDINALS[k][1] == "ten":
            val, _, is_sg = _RU_ORDINALS[k]
            return (total + val, idx + 1, True, is_sg)
        if k in _RU_UNITS:
            if k == "семью" and consumed > 0 and last_ru_key not in _RU_INSTRUMENTAL_PREFIXES:
                return (total, idx, False, False)
            total += _RU_UNITS[k]
            return (total, idx + 1, False, False)
        if allow_ordinal_end and k in _RU_ORDINALS and _RU_ORDINALS[k][1] == "unit":
            val, _, is_sg = _RU_ORDINALS[k]
            return (total + val, idx + 1, True, is_sg)

    if consumed == 0:
        return None
    return (total, idx, False, False)


def _ru_parse_number(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
) -> tuple[int, int, bool, bool, bool] | None:
    """Parse a full Russian cardinal or ordinal-ending number starting at ``start``.

    Returns ``(value, end_idx, is_ordinal, ordinal_is_singular, ambiguous_standalone)``.
    """
    n = len(tokens)
    if start >= n:
        return None

    first_k = tokens[start].ru_key
    if first_k in _RU_ZERO:
        return (0, start + 1, False, False, False)

    if allow_ordinal_end and first_k in _RU_COMPOUND_THOUSAND_ORDINALS:
        val, is_sg = _RU_COMPOUND_THOUSAND_ORDINALS[first_k]
        return (val, start + 1, True, is_sg, False)

    idx = start
    total = 0
    max_scale = 10**12
    any_consumed = False
    bare_scale_blocked_standalone = False

    while idx < n:
        if any_consumed and not _can_join(text, tokens, idx - 1, idx):
            break

        k = tokens[idx].ru_key

        # Bare scale word without leading < 1000 multiplier (e.g. "тысяча девятьсот ...", "тысяча").
        if k in _RU_SCALES:
            mult, allow_bare_alone, allow_bare_following = _RU_SCALES[k]
            if mult >= max_scale:
                break
            if not allow_bare_alone and not allow_bare_following:
                # Bare plural/oblique scale words ("тысячи людей", "миллионов") are blocked.
                break
            total += mult
            max_scale = mult
            idx += 1
            any_consumed = True
            if not allow_bare_alone:
                bare_scale_blocked_standalone = True
            continue

        if allow_ordinal_end and k in _RU_ORDINALS and _RU_ORDINALS[k][1] == "thousand":
            val, _, is_sg = _RU_ORDINALS[k]
            if val < max_scale:
                return (total + val, idx + 1, True, is_sg, False)
            break

        prev_key = tokens[idx - 1].ru_key if any_consumed else None
        group = _ru_parse_under_1000(
            text,
            tokens,
            idx,
            allow_ordinal_end=allow_ordinal_end,
            prev_ru_key=prev_key,
        )
        if group is None:
            break

        g_val, g_end, g_ord, g_ord_sg = group
        if g_ord:
            return (total + g_val, g_end, True, g_ord_sg, False)

        # Check if followed by a scale word (e.g. "две тысячи", "два миллиона").
        if g_end < n and _can_join(text, tokens, g_end - 1, g_end):
            sk = tokens[g_end].ru_key
            if sk in _RU_SCALES:
                mult, _, _ = _RU_SCALES[sk]
                if mult < max_scale:
                    total += g_val * mult
                    max_scale = mult
                    idx = g_end + 1
                    any_consumed = True
                    bare_scale_blocked_standalone = False
                    continue
                # A scale >= max_scale means this group starts a separate number
                # (e.g. "сто тысяч двести тысяч" -> "100000 200000").
                break
            if allow_ordinal_end and sk in _RU_ORDINALS and _RU_ORDINALS[sk][1] == "thousand":
                mult_val, _, is_sg = _RU_ORDINALS[sk]
                if mult_val < max_scale:
                    return (total + g_val * mult_val, g_end + 1, True, is_sg, False)
                break

        # Final < 1000 group (no scale after it).
        total += g_val
        idx = g_end
        any_consumed = True
        bare_scale_blocked_standalone = False
        break

    if not any_consumed:
        return None

    single_tok = (idx - start) == 1
    ambiguous = single_tok and (
        bare_scale_blocked_standalone or first_k in _RU_AMBIGUOUS_STANDALONE
    )
    return (total, idx, False, False, ambiguous)


def _is_ru_year_trigger(tok: _Token) -> bool:
    if tok.ru_key in _RU_YEAR_WORDS:
        return True
    return tok.ru_key == "г" and tok.trail_punct.startswith(".")


def _try_parse_ru(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    config: ITNConfig,
) -> _ParsedSpan | None:
    n = len(tokens)
    parsed = _ru_parse_number(
        text,
        tokens,
        start,
        allow_ordinal_end=True,
    )
    if parsed is None:
        return None

    val, end_idx, is_ord, ord_is_sg, ambiguous_standalone = parsed

    # 1. Russian decimal fractions: "<int> целых <frac> десятых/сотых/тысячных [процента]"
    if not is_ord and end_idx < n and _can_join(text, tokens, end_idx - 1, end_idx):
        whole_tok = tokens[end_idx]
        if (
            whole_tok.ru_key in _RU_DECIMAL_WHOLE_WORDS
            and end_idx + 1 < n
            and _can_join(text, tokens, end_idx, end_idx + 1)
        ):
            frac = _ru_parse_number(text, tokens, end_idx + 1, allow_ordinal_end=False)
            if frac is not None:
                frac_val, frac_end, _, _, _ = frac
                if frac_end < n and _can_join(text, tokens, frac_end - 1, frac_end):
                    denom_tok = tokens[frac_end]
                    denom_info = _RU_DECIMAL_DENOMS.get(denom_tok.ru_key)
                    if denom_info is not None:
                        max_frac, pad_w = denom_info
                        if 0 <= frac_val <= max_frac:
                            dec_str = f"{val}.{frac_val:0{pad_w}d}"
                            dec_end = frac_end + 1
                            if (
                                config.convert_percentages
                                and dec_end < n
                                and _can_join(text, tokens, dec_end - 1, dec_end)
                                and tokens[dec_end].ru_key in _RU_PERCENT_WORDS
                            ):
                                return _ParsedSpan(dec_end + 1, f"{dec_str}%")
                            return _ParsedSpan(dec_end, dec_str)

    # 2. Russian calendar years: "<1000..2999> год/года/году/годом/г."
    if (
        config.convert_years
        and 1000 <= val <= 2999
        and (not is_ord or ord_is_sg)
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and _is_ru_year_trigger(tokens[end_idx])
    ):
        return _ParsedSpan(end_idx, str(val))

    # 3. Russian percentages: "<N> процент/процента/процентов/..."
    if (
        config.convert_percentages
        and not is_ord
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and tokens[end_idx].ru_key in _RU_PERCENT_WORDS
    ):
        # Guard bare "семью" -> allow only with instrumental "процентами".
        if (end_idx - start) == 1 and tokens[start].ru_key == "семью":
            if tokens[end_idx].ru_key == "процентами":
                return _ParsedSpan(end_idx + 1, f"{val}%")
        else:
            return _ParsedSpan(end_idx + 1, f"{val}%")

    # 4. Russian safe ordinal contexts (dates, centuries, floors, articles/clauses/chapters).
    if config.convert_ordinals_with_context:
        if is_ord and end_idx < n and _can_join(text, tokens, end_idx - 1, end_idx):
            nxt = tokens[end_idx].ru_key
            if (
                (1 <= val <= 31 and nxt in _RU_MONTH_GENITIVE_WORDS)
                or (1 <= val <= 30 and nxt in _RU_CENTURY_WORDS)
                or (1 <= val <= 200 and nxt in _RU_FLOOR_WORDS)
                or (1 <= val <= 10_000 and nxt in _RU_ARTICLE_WORDS)
            ):
                return _ParsedSpan(end_idx, str(val))

        # Preceding article/clause/chapter noun ("статья пять", "пункт три", "глава вторая").
        if (
            start > 0
            and _can_join(text, tokens, start - 1, start)
            and tokens[start - 1].ru_key in _RU_ARTICLE_WORDS
            and 1 <= val <= 10_000
            and not ambiguous_standalone
            and not (is_ord and not ord_is_sg)
        ):
            return _ParsedSpan(end_idx, str(val))

    # Never convert ordinals outside safe year/date/century/floor/article contexts.
    # For multi-token rejected ordinals, emit a preserve/skip span so inner prefixes or
    # trailing ordinals cannot be partially converted on this pass or subsequent passes.
    if is_ord:
        return _ParsedSpan(end_idx, None) if end_idx > start + 1 else None

    # 5. Russian currency context (allows small numbers 1..9 and disambiguates "сорока рублей").
    if (
        end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and tokens[end_idx].ru_key in _RU_CURRENCY_WORDS
        and not ((end_idx - start) == 1 and tokens[start].ru_key == "семью")
        and not (
            (end_idx - start) == 1
            and tokens[start].ru_key in _RU_SCALES
            and not _RU_SCALES[tokens[start].ru_key][1]
        )
    ):
        return _ParsedSpan(end_idx, str(val))

    # 6. General Russian cardinal: compound (>= 2 tokens) or standalone >= min_standalone_value.
    tok_count = end_idx - start
    if tok_count >= 2:
        return _ParsedSpan(end_idx, str(val))

    # Guard Russian hyperbolic idioms ("сто раз", "тысяча извинений", "тысяча и одна ночь").
    first_ru = tokens[start].ru_key
    if (
        first_ru in _RU_HYPERBOLIC_IDIOM_WORDS
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
    ):
        nxt_ru = tokens[end_idx].ru_key
        if nxt_ru in _RU_HYPERBOLIC_IDIOM_FOLLOWERS:
            return None
        if (
            first_ru in ("тысяча", "тысячу")
            and nxt_ru == "и"
            and end_idx + 1 < n
            and _can_join(text, tokens, end_idx, end_idx + 1)
            and tokens[end_idx + 1].ru_key in ("одна", "одну")
        ):
            return None

    if ambiguous_standalone:
        return None
    if val >= config.min_standalone_value:
        return _ParsedSpan(end_idx, str(val))
    return None


# ---------------------------------------------------------------------------
# Kazakh (kk) parser
# ---------------------------------------------------------------------------


def _kk_parse_under_1000(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
) -> tuple[int, int, bool] | None:
    """Parse a Kazakh ``1..999`` cardinal (or ordinal-ending) group."""
    n = len(tokens)
    if start >= n:
        return None

    idx = start
    total = 0
    consumed = 0

    k = tokens[idx].lower
    # Hundreds slot: "<1..9> жүз" / "<1..9> жүзінші" OR bare "жүз" / "жүзінші"
    if k == _KK_HUNDRED_WORD:
        total += 100
        idx += 1
        consumed += 1
    elif allow_ordinal_end and k in _KK_ORDINALS and _KK_ORDINALS[k][1] == "hundred":
        return (100, idx + 1, True)
    elif k in _KK_UNITS and idx + 1 < n and _can_join(text, tokens, idx, idx + 1):
        k_next = tokens[idx + 1].lower
        if k_next == _KK_HUNDRED_WORD:
            total += _KK_UNITS[k] * 100
            idx += 2
            consumed += 2
        elif allow_ordinal_end and k_next in _KK_ORDINALS and _KK_ORDINALS[k_next][1] == "hundred":
            return (_KK_UNITS[k] * 100, idx + 2, True)

    # Tens + Units slot (in Kazakh 11..19 are "он бір".."он тоғыз")
    if idx < n and (consumed == 0 or _can_join(text, tokens, idx - 1, idx)):
        k = tokens[idx].lower
        if k in _KK_TENS:
            total += _KK_TENS[k]
            idx += 1
            consumed += 1
            if idx < n and _can_join(text, tokens, idx - 1, idx):
                k2 = tokens[idx].lower
                if k2 in _KK_UNITS:
                    return (total + _KK_UNITS[k2], idx + 1, False)
                if allow_ordinal_end and k2 in _KK_ORDINALS and _KK_ORDINALS[k2][1] == "unit":
                    return (total + _KK_ORDINALS[k2][0], idx + 1, True)
            return (total, idx, False)
        if allow_ordinal_end and k in _KK_ORDINALS and _KK_ORDINALS[k][1] == "ten":
            return (total + _KK_ORDINALS[k][0], idx + 1, True)
        if k in _KK_UNITS:
            return (total + _KK_UNITS[k], idx + 1, False)
        if allow_ordinal_end and k in _KK_ORDINALS and _KK_ORDINALS[k][1] == "unit":
            return (total + _KK_ORDINALS[k][0], idx + 1, True)

    if consumed == 0:
        return None
    return (total, idx, False)


def _kk_parse_number(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
) -> tuple[int, int, bool, bool] | None:
    """Parse a full Kazakh cardinal or ordinal-ending number starting at ``start``.

    Returns ``(value, end_idx, is_ordinal, bare_scale_only)``.
    """
    n = len(tokens)
    if start >= n:
        return None

    first_k = tokens[start].lower
    if first_k in _KK_ZERO:
        return (0, start + 1, False, False)

    idx = start
    total = 0
    max_scale = 10**12
    any_consumed = False
    bare_scale_only = False

    while idx < n:
        if any_consumed and not _can_join(text, tokens, idx - 1, idx):
            break

        k = tokens[idx].lower
        if k in _KK_SCALES:
            mult = _KK_SCALES[k]
            if mult >= max_scale:
                break
            total += mult
            max_scale = mult
            idx += 1
            any_consumed = True
            bare_scale_only = (idx - start) == 1
            continue

        if allow_ordinal_end and k in _KK_ORDINALS and _KK_ORDINALS[k][1] == "thousand":
            if max_scale > 1000:
                return (total + 1000, idx + 1, True, False)
            break

        group = _kk_parse_under_1000(text, tokens, idx, allow_ordinal_end=allow_ordinal_end)
        if group is None:
            break

        g_val, g_end, g_ord = group
        if g_ord:
            return (total + g_val, g_end, True, False)

        if g_end < n and _can_join(text, tokens, g_end - 1, g_end):
            sk = tokens[g_end].lower
            if sk in _KK_SCALES:
                mult = _KK_SCALES[sk]
                if mult < max_scale:
                    total += g_val * mult
                    max_scale = mult
                    idx = g_end + 1
                    any_consumed = True
                    bare_scale_only = False
                    continue
                break
            if allow_ordinal_end and sk in _KK_ORDINALS and _KK_ORDINALS[sk][1] == "thousand":
                if max_scale > 1000:
                    return (total + g_val * 1000, g_end + 1, True, False)
                break

        total += g_val
        idx = g_end
        any_consumed = True
        bare_scale_only = False
        break

    if not any_consumed:
        return None

    return (total, idx, False, bare_scale_only)


def _is_kk_year_trigger(tok: _Token) -> bool:
    if tok.lower in _KK_YEAR_WORDS:
        return True
    return tok.lower == "ж" and tok.trail_punct.startswith(".")


def _has_local_kk_on_scale_context(text: str, tokens: Sequence[_Token], end_idx: int) -> bool:
    """Return True if the token immediately after ``он миллион/миллиард`` is local Kazakh."""
    if end_idx >= len(tokens) or not _can_join(text, tokens, end_idx - 1, end_idx):
        return False
    nxt = tokens[end_idx]
    if nxt.lower == "раз":
        return False
    if nxt.lower in _KK_LOCAL_ON_SCALE_FOLLOWERS:
        return True
    return any(ch in _KAZAKH_SPECIFIC_CHAR_SET for ch in nxt.core)


def _try_parse_kk(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    config: ITNConfig,
) -> _ParsedSpan | None:
    n = len(tokens)
    parsed = _kk_parse_number(
        text,
        tokens,
        start,
        allow_ordinal_end=True,
    )
    if parsed is None:
        return None

    val, end_idx, is_ord, bare_scale_only = parsed
    tok_count = end_idx - start
    first_k = tokens[start].lower

    # Guard Russian pronoun "он" + shared "миллион"/"миллиард" (e.g. "Он миллион раз говорил").
    # Require immediate local Kazakh context directly after the scale word, never sentence-wide.
    if (
        "ru" in config.languages
        and tok_count == 2
        and first_k == "он"
        and tokens[start + 1].lower in ("миллион", "миллиард")
        and not _has_local_kk_on_scale_context(text, tokens, end_idx)
    ):
        return None

    # 1. Kazakh decimal fractions: "<int> бүтін (оннан|жүзден|мыңнан) <frac> [пайыз*]"
    if (
        not is_ord
        and end_idx + 2 < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and tokens[end_idx].lower == "бүтін"
        and _can_join(text, tokens, end_idx, end_idx + 1)
        and _can_join(text, tokens, end_idx + 1, end_idx + 2)
    ):
        denom_info = _KK_DECIMAL_DENOMS.get(tokens[end_idx + 1].lower)
        if denom_info is not None:
            frac = _kk_parse_number(text, tokens, end_idx + 2, allow_ordinal_end=False)
            if frac is not None:
                frac_val, frac_end, _, _ = frac
                max_frac, pad_w = denom_info
                if 0 <= frac_val <= max_frac:
                    dec_str = f"{val}.{frac_val:0{pad_w}d}"
                    if (
                        config.convert_percentages
                        and frac_end < n
                        and _can_join(text, tokens, frac_end - 1, frac_end)
                    ):
                        nxt_k = tokens[frac_end].lower
                        if nxt_k == _KK_PERCENT_BARE:
                            return _ParsedSpan(frac_end + 1, f"{dec_str}%")
                        if nxt_k in _KK_PERCENT_INFLECTED:
                            return _ParsedSpan(frac_end, dec_str)
                    return _ParsedSpan(frac_end, dec_str)

    # 2. Kazakh calendar years: "<1000..2999> жыл/жылы/жылғы/жылдың/жылдан/ж."
    if (
        config.convert_years
        and 1000 <= val <= 2999
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and _is_kk_year_trigger(tokens[end_idx])
    ):
        return _ParsedSpan(end_idx, str(val))

    # 3. Kazakh percentages: "<N> пайыз" -> "<N>%", "<N> пайызға/пайызы" -> "<N> пайызға/пайызы"
    if (
        config.convert_percentages
        and not is_ord
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
    ):
        nxt_k = tokens[end_idx].lower
        if nxt_k == _KK_PERCENT_BARE:
            return _ParsedSpan(end_idx + 1, f"{val}%")
        if nxt_k in _KK_PERCENT_INFLECTED:
            return _ParsedSpan(end_idx, str(val))

    # 4. Kazakh safe ordinal contexts (dates, centuries, floors, articles).
    if (
        config.convert_ordinals_with_context
        and is_ord
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
    ):
        nxt_k = tokens[end_idx].lower
        if (
            (1 <= val <= 31 and nxt_k in _KK_MONTH_WORDS)
            or (1 <= val <= 30 and nxt_k in _KK_CENTURY_WORDS)
            or (1 <= val <= 200 and nxt_k in _KK_FLOOR_WORDS)
            or (1 <= val <= 10_000 and nxt_k in _KK_ARTICLE_WORDS)
        ):
            return _ParsedSpan(end_idx, str(val))

    if is_ord:
        return _ParsedSpan(end_idx, None) if end_idx > start + 1 else None

    # Homograph guards for standalone Kazakh words:
    # - "Ұлы жүз" / "Орта жүз" / "Кіші жүз" (Kazakh zhuzes)
    # - "жүз рет" / "жүз рахмет" (Kazakh hyperbolic idioms)
    # - "бірінші тоқсан" / "екінші тоқсан" (school quarter/term)
    # - Bare "мың"/"миллион"/"миллиард" ("мың рахмет")
    # - Standalone "он" when Russian is also enabled ("он сказал")
    if tok_count == 1:
        if bare_scale_only:
            return None
        if first_k == _KK_HUNDRED_WORD:
            if (
                start > 0
                and _can_join(text, tokens, start - 1, start)
                and tokens[start - 1].lower in _KK_ZHUZ_PREFIXES
            ):
                return None
            if (
                end_idx < n
                and _can_join(text, tokens, end_idx - 1, end_idx)
                and tokens[end_idx].lower in _KK_ZHUZ_HYPERBOLIC_FOLLOWERS
            ):
                return None
        if (
            first_k == "тоқсан"
            and start > 0
            and _can_join(text, tokens, start - 1, start)
            and tokens[start - 1].lower in _KK_TERM_PREFIXES
        ):
            return None

    # 5. Kazakh currency context (also disambiguates "он теңге" and small "бес теңге").
    if (
        end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and tokens[end_idx].lower in _KK_CURRENCY_WORDS
        and not bare_scale_only
    ):
        return _ParsedSpan(end_idx, str(val))

    # 6. General Kazakh cardinal
    if tok_count >= 2:
        return _ParsedSpan(end_idx, str(val))

    if first_k == "он" and "ru" in config.languages:
        return None
    if val >= config.min_standalone_value:
        return _ParsedSpan(end_idx, str(val))
    return None


# ---------------------------------------------------------------------------
# English (en) parser
# ---------------------------------------------------------------------------


def _en_parse_under_100(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
) -> tuple[int, int, bool] | None:
    n = len(tokens)
    if start >= n:
        return None
    k = tokens[start].lower

    hyph_val = _parse_en_hyphen_tens_unit(k)
    if hyph_val is not None:
        return (hyph_val, start + 1, False)

    if allow_ordinal_end:
        hyph_ord = _parse_en_hyphen_ordinal(k)
        if hyph_ord is not None:
            return (hyph_ord, start + 1, True)

    if k in _EN_TEENS:
        return (_EN_TEENS[k], start + 1, False)
    if allow_ordinal_end and k in _EN_ORDINALS and _EN_ORDINALS[k][1] == "teen":
        return (_EN_ORDINALS[k][0], start + 1, True)
    if k in _EN_TENS:
        val = _EN_TENS[k]
        if start + 1 < n and _can_join(text, tokens, start, start + 1):
            k2 = tokens[start + 1].lower
            if k2 in _EN_UNITS:
                return (val + _EN_UNITS[k2], start + 2, False)
            if allow_ordinal_end and k2 in _EN_ORDINALS and _EN_ORDINALS[k2][1] == "unit":
                return (val + _EN_ORDINALS[k2][0], start + 2, True)
        return (val, start + 1, False)
    if allow_ordinal_end and k in _EN_ORDINALS and _EN_ORDINALS[k][1] == "ten":
        return (_EN_ORDINALS[k][0], start + 1, True)
    if k in _EN_UNITS:
        return (_EN_UNITS[k], start + 1, False)
    if allow_ordinal_end and k in _EN_ORDINALS and _EN_ORDINALS[k][1] == "unit":
        return (_EN_ORDINALS[k][0], start + 1, True)
    return None


def _en_parse_under_1000(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
) -> tuple[int, int, bool] | None:
    n = len(tokens)
    if start >= n:
        return None

    idx = start
    total = 0
    consumed = 0

    k = tokens[idx].lower
    if (
        k in _EN_UNITS
        and idx + 1 < n
        and _can_join(text, tokens, idx, idx + 1)
        and tokens[idx + 1].lower == "hundred"
    ):
        total += _EN_UNITS[k] * 100
        idx += 2
        consumed += 2

        # Optional "and" before < 100 remainder ("one hundred and twenty five").
        rem_start = idx
        if (
            rem_start < n
            and _can_join(text, tokens, rem_start - 1, rem_start)
            and tokens[rem_start].lower == "and"
            and rem_start + 1 < n
            and _can_join(text, tokens, rem_start, rem_start + 1)
        ):
            rem = _en_parse_under_100(
                text, tokens, rem_start + 1, allow_ordinal_end=allow_ordinal_end
            )
            if rem is not None:
                return (total + rem[0], rem[1], rem[2])

        if idx < n and _can_join(text, tokens, idx - 1, idx):
            rem = _en_parse_under_100(text, tokens, idx, allow_ordinal_end=allow_ordinal_end)
            if rem is not None:
                return (total + rem[0], rem[1], rem[2])
        return (total, idx, False)

    return _en_parse_under_100(text, tokens, start, allow_ordinal_end=allow_ordinal_end)


def _en_parse_number(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    *,
    allow_ordinal_end: bool,
) -> tuple[int, int, bool] | None:
    n = len(tokens)
    if start >= n:
        return None

    if tokens[start].lower == _EN_ZERO:
        return (0, start + 1, False)

    idx = start
    total = 0
    max_scale = 10**12
    any_consumed = False

    while idx < n:
        if any_consumed:
            if not _can_join(text, tokens, idx - 1, idx):
                break
            # Optional "and" after a scale before < 100 remainder ("two thousand and twenty four").
            if tokens[idx].lower == "and" and idx + 1 < n and _can_join(text, tokens, idx, idx + 1):
                rem = _en_parse_under_100(
                    text, tokens, idx + 1, allow_ordinal_end=allow_ordinal_end
                )
                if rem is not None:
                    return (total + rem[0], rem[1], rem[2])
                break

        group = _en_parse_under_1000(text, tokens, idx, allow_ordinal_end=allow_ordinal_end)
        if group is None:
            break
        g_val, g_end, g_ord = group
        if g_ord:
            return (total + g_val, g_end, True)

        if g_end < n and _can_join(text, tokens, g_end - 1, g_end):
            sk = tokens[g_end].lower
            if sk in _EN_SCALES:
                mult = _EN_SCALES[sk]
                if mult < max_scale:
                    total += g_val * mult
                    max_scale = mult
                    idx = g_end + 1
                    any_consumed = True
                    continue
                break

        total += g_val
        idx = g_end
        any_consumed = True
        break

    if not any_consumed:
        return None
    return (total, idx, False)


def _en_match_percent_after(text: str, tokens: Sequence[_Token], end_idx: int) -> int | None:
    """If ``percent`` or ``per cent`` follows ``end_idx``, return the new exclusive end index."""
    n = len(tokens)
    if end_idx >= n or not _can_join(text, tokens, end_idx - 1, end_idx):
        return None
    k = tokens[end_idx].lower
    if k == "percent":
        return end_idx + 1
    if (
        k == "per"
        and end_idx + 1 < n
        and _can_join(text, tokens, end_idx, end_idx + 1)
        and tokens[end_idx + 1].lower == "cent"
    ):
        return end_idx + 2
    return None


def _en_is_valid_spoken_year(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    year_end: int,
    year_val: int,
) -> bool:
    """Validate that an English 2+2 spoken year is not a price, duration, range, or percent."""
    if _en_match_percent_after(text, tokens, year_end) is not None:
        return False
    if (
        year_end < len(tokens)
        and _can_join(text, tokens, year_end - 1, year_end)
        and tokens[year_end].lower in _EN_YEAR_BLOCKING_FOLLOWERS
    ):
        return False
    has_cue = (
        start > 0
        and _can_join(text, tokens, start - 1, start)
        and tokens[start - 1].lower in _EN_YEAR_PRECEDING_CUES
    )
    if has_cue:
        return 1500 <= year_val <= 2099
    return (1900 <= year_val <= 1999 and year_val != 1920) or (2010 <= year_val <= 2029)


def _try_parse_en(
    text: str,
    tokens: Sequence[_Token],
    start: int,
    config: ITNConfig,
) -> _ParsedSpan | None:
    n = len(tokens)
    first_k = tokens[start].lower

    # 1. English 2+2 spoken 4-digit years ("nineteen ninety nine" -> "1999",
    #    "twenty twenty four" -> "2024", "nineteen oh five" -> "1905", "nineteen hundred" -> "1900")
    if config.convert_years and first_k in _EN_YEAR_FIRST_HALVES:
        first_half = _EN_YEAR_FIRST_HALVES[first_k]
        if start + 1 < n and _can_join(text, tokens, start, start + 1):
            second_k = tokens[start + 1].lower
            if second_k == "hundred" and first_half < 20:
                base_year = first_half * 100
                rem_idx = start + 2
                if rem_idx < n and _can_join(text, tokens, rem_idx - 1, rem_idx):
                    if (
                        tokens[rem_idx].lower == "and"
                        and rem_idx + 1 < n
                        and _can_join(text, tokens, rem_idx, rem_idx + 1)
                    ):
                        rem = _en_parse_under_100(
                            text, tokens, rem_idx + 1, allow_ordinal_end=False
                        )
                        if rem is not None and _en_is_valid_spoken_year(
                            text, tokens, start, rem[1], base_year + rem[0]
                        ):
                            return _ParsedSpan(rem[1], str(base_year + rem[0]))
                    else:
                        rem = _en_parse_under_100(text, tokens, rem_idx, allow_ordinal_end=False)
                        if rem is not None and _en_is_valid_spoken_year(
                            text, tokens, start, rem[1], base_year + rem[0]
                        ):
                            return _ParsedSpan(rem[1], str(base_year + rem[0]))
                if _en_is_valid_spoken_year(text, tokens, start, start + 2, base_year):
                    return _ParsedSpan(start + 2, str(base_year))
            if (
                second_k in ("oh", "o")
                and start + 2 < n
                and _can_join(text, tokens, start + 1, start + 2)
                and tokens[start + 2].lower in _EN_UNITS
            ):
                year_val = first_half * 100 + _EN_UNITS[tokens[start + 2].lower]
                if _en_is_valid_spoken_year(text, tokens, start, start + 3, year_val):
                    return _ParsedSpan(start + 3, str(year_val))
            tail = _en_parse_under_100(text, tokens, start + 1, allow_ordinal_end=False)
            if tail is not None:
                tail_val, tail_end, _ = tail
                # Must be 10..99 so "twenty five" stays 25 rather than 2005.
                year_val = first_half * 100 + tail_val
                if 10 <= tail_val <= 99 and _en_is_valid_spoken_year(
                    text, tokens, start, tail_end, year_val
                ):
                    return _ParsedSpan(tail_end, str(year_val))

    parsed = _en_parse_number(
        text,
        tokens,
        start,
        allow_ordinal_end=True,
    )
    if parsed is None:
        return None
    val, end_idx, is_ord = parsed

    # 2. English decimal numbers: "<int> point <digit>+ [percent]"
    if (
        not is_ord
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and tokens[end_idx].lower == "point"
        and end_idx + 1 < n
        and _can_join(text, tokens, end_idx, end_idx + 1)
        and tokens[end_idx + 1].lower in _EN_DIGITS
    ):
        digits: list[str] = []
        d_idx = end_idx + 1
        while d_idx < n and (d_idx == end_idx + 1 or _can_join(text, tokens, d_idx - 1, d_idx)):
            dk = tokens[d_idx].lower
            if dk not in _EN_DIGITS:
                break
            digits.append(str(_EN_DIGITS[dk]))
            d_idx += 1
        dec_str = f"{val}.{''.join(digits)}"
        if config.convert_percentages:
            pct_end = _en_match_percent_after(text, tokens, d_idx)
            if pct_end is not None:
                return _ParsedSpan(pct_end, f"{dec_str}%")
        return _ParsedSpan(d_idx, dec_str)

    # 3. English percentages: "<N> percent" / "<N> per cent"
    if config.convert_percentages and not is_ord:
        pct_end = _en_match_percent_after(text, tokens, end_idx)
        if pct_end is not None:
            return _ParsedSpan(pct_end, f"{val}%")

    # 4. English safe ordinal contexts (century / floor).
    if (
        config.convert_ordinals_with_context
        and is_ord
        and end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
    ):
        nxt_k = tokens[end_idx].lower
        if (1 <= val <= 30 and nxt_k == "century") or (1 <= val <= 200 and nxt_k == "floor"):
            return _ParsedSpan(end_idx, f"{val}{_en_ordinal_suffix(val)}")

    if is_ord:
        return _ParsedSpan(end_idx, None) if end_idx > start + 1 else None

    # 5. English currency context (allows small numbers like "five dollars").
    if (
        end_idx < n
        and _can_join(text, tokens, end_idx - 1, end_idx)
        and tokens[end_idx].lower in _EN_CURRENCY_WORDS
    ):
        return _ParsedSpan(end_idx, str(val))

    # 6. General English cardinal
    is_compound = (end_idx - start) >= 2 or _parse_en_hyphen_tens_unit(first_k) is not None
    if is_compound or val >= config.min_standalone_value:
        return _ParsedSpan(end_idx, str(val))
    return None


# ---------------------------------------------------------------------------
# Public ITN API
# ---------------------------------------------------------------------------


def apply_itn(text: str, *, config: ITNConfig | None = None) -> str:
    """Apply conservative, homograph-safe multilingual ITN to ``text``.

    Preserves surrounding punctuation, capitalization of non-number words,
    whitespace, and Canon B mixed-script tokens (e.g. ``Kubernetes-те``,
    ``TikTok-та``, ``API-лар``). Runs in strictly O(N) linear time.

    Args:
        text: Input utterance text.
        config: Optional :class:`ITNConfig`. Defaults to RU/KK/EN with
            ``min_standalone_value=10``.

    Returns:
        Normalized text with spelled-out numbers converted to Arabic digits.

    Raises:
        TypeError: If ``text`` is not a ``str`` or ``config`` is not an ``ITNConfig``.
        ValueError: If ``len(text) > MAX_ITN_INPUT_CHARS``.
    """
    if not isinstance(text, str):
        raise TypeError(f"apply_itn() expects str, got {type(text).__name__}.")
    if len(text) > MAX_ITN_INPUT_CHARS:
        raise ValueError(
            f"Input text length ({len(text)}) exceeds MAX_ITN_INPUT_CHARS ({MAX_ITN_INPUT_CHARS})."
        )

    cfg = _DEFAULT_CONFIG if config is None else config
    if not isinstance(cfg, ITNConfig):
        raise TypeError(f"config must be ITNConfig or None, got {type(cfg).__name__}.")

    if not text:
        return ""

    tokens = _tokenize(text)
    if not tokens:
        return text

    out_parts: list[str] = []
    cursor = 0
    idx = 0
    n = len(tokens)

    while idx < n:
        tok = tokens[idx]
        if not tok.core:
            idx += 1
            continue

        best_convert: _ParsedSpan | None = None
        best_skip: _ParsedSpan | None = None
        for lang in cfg.languages:
            if lang == "ru":
                cand = _try_parse_ru(text, tokens, idx, cfg)
            elif lang == "kk":
                cand = _try_parse_kk(text, tokens, idx, cfg)
            else:
                cand = _try_parse_en(text, tokens, idx, cfg)
            if cand is None:
                continue
            if cand.replacement is not None:
                if best_convert is None or cand.end_idx > best_convert.end_idx:
                    best_convert = cand
            elif best_skip is None or cand.end_idx > best_skip.end_idx:
                best_skip = cand

        if best_convert is not None:
            first_tok = tokens[idx]
            last_tok = tokens[best_convert.end_idx - 1]
            out_parts.append(text[cursor : first_tok.start])
            trail = last_tok.trail_punct if best_convert.keep_last_trailing_punct else ""
            out_parts.append(f"{first_tok.lead_punct}{best_convert.replacement}{trail}")
            cursor = last_tok.end
            idx = best_convert.end_idx
            continue

        if best_skip is not None:
            idx = best_skip.end_idx
            continue

        idx += 1

    if cursor == 0:
        return text
    out_parts.append(text[cursor:])
    return "".join(out_parts)


# ---------------------------------------------------------------------------
# Safe manifest JSONL rewriting
# ---------------------------------------------------------------------------


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a POSIX symlink, Windows junction, or reparse point."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction) and bool(isjunction(path)):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _reject_symlink_ancestors(path: Path, label: str) -> None:
    """Reject symlinks/junctions at ``path`` or any ancestor directory down to root."""
    nodes: list[Path] = [path]
    cur = path
    while True:
        parent = cur.parent
        if parent == cur:
            break
        nodes.append(parent)
        cur = parent
    if not path.is_absolute():
        cwd = Path.cwd()
        nodes.append(cwd)
        cur = cwd
        while True:
            parent = cur.parent
            if parent == cur:
                break
            nodes.append(parent)
            cur = parent
    for node in nodes:
        if _is_symlink_or_junction(node):
            raise ValueError(f"{path}: refusing symlink or junction {label} component: {node}")


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def _validate_manifest_path(path: Path, *, role: str) -> None:
    if not isinstance(path, Path):
        raise TypeError(f"{role} must be a pathlib.Path, got {type(path).__name__}.")
    raw = str(path)
    if not raw or not raw.strip():
        raise ValueError(f"{role} must be non-empty.")
    if raw != raw.strip():
        raise ValueError(f"{role} must not have leading or trailing whitespace: {raw!r}")
    if "\x00" in raw or any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in raw):
        raise ValueError(f"{role} contains forbidden control characters.")

    norm = raw.replace("\\", "/")
    if norm.startswith("//"):
        raise ValueError(f"{role} must not use UNC or device path prefixes: {raw!r}")

    win_path = PureWindowsPath(raw)
    if win_path.drive.startswith("\\\\"):
        raise ValueError(f"{role} must not use UNC or device drives: {raw!r}")
    if bool(win_path.drive) and not bool(win_path.root):
        raise ValueError(f"Windows drive-relative paths are forbidden for {role}: {raw!r}")

    for part_idx, part in enumerate(win_path.parts):
        if part_idx == 0 and win_path.drive:
            if part.count(":") != 1 or len(win_path.drive) != 2 or win_path.drive[1] != ":":
                raise ValueError(f"Invalid drive syntax in {role}: {raw!r}")
        elif ":" in part:
            raise ValueError(f"Colon / NTFS Alternate Data Stream is forbidden in {role}: {raw!r}")

    if ".." in PurePosixPath(norm).parts or ".." in win_path.parts:
        raise ValueError(f"Path traversal component '..' is forbidden in {role}: {raw!r}")


def apply_itn_to_manifest_file(
    input_manifest: Path,
    output_manifest: Path,
    *,
    target_datasets: frozenset[str] | None = None,
    config: ITNConfig | None = None,
) -> dict[str, Any]:
    """Stream a JSONL manifest, apply ITN to selected datasets, and write atomically.

    Security & reliability guarantees:
    - Rejects path traversal (``..``), control characters, whitespace padding, UNC/ADS paths,
      and symlinks/junctions anywhere along ``input_manifest`` or ``output_manifest``.
    - Verifies ``input_manifest`` is a regular file via ``os.lstat`` + ``os.fstat`` inode binding.
    - Reads line-by-line in strict UTF-8 with bounded line size (``MAX_MANIFEST_LINE_BYTES``)
      and strict finite-only RFC 8259 JSON (rejecting ``NaN``/``Infinity``).
    - Writes to a sibling temporary file with ``os.fsync`` and atomically replaces
      ``output_manifest`` via ``os.replace`` (safe for in-place updates too).
    - Preserves all non-``text`` fields identically; leaves non-target datasets untouched.

    Returns:
        Summary dictionary with keys ``total_rows``, ``eligible_rows``,
        ``modified_rows``, ``unchanged_rows``, and ``by_dataset``.
    """
    _validate_manifest_path(input_manifest, role="input_manifest")
    _validate_manifest_path(output_manifest, role="output_manifest")

    cfg = _DEFAULT_CONFIG if config is None else config
    if not isinstance(cfg, ITNConfig):
        raise TypeError(f"config must be ITNConfig or None, got {type(cfg).__name__}.")

    if target_datasets is not None and (
        not isinstance(target_datasets, frozenset)
        or any(not isinstance(ds, str) for ds in target_datasets)
    ):
        raise TypeError("target_datasets must be a frozenset[str] or None.")

    _reject_symlink_ancestors(input_manifest, "input_manifest")
    _reject_symlink_ancestors(output_manifest, "output_manifest")

    lst = os.lstat(input_manifest)
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"input_manifest must be a regular file: {input_manifest}")

    if output_manifest.exists() and output_manifest.is_dir():
        raise ValueError(f"output_manifest is a directory: {output_manifest}")

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_ancestors(output_manifest, "output_manifest")

    total_rows = 0
    eligible_rows = 0
    modified_rows = 0
    unchanged_rows = 0
    by_dataset: dict[str, dict[str, int]] = {}

    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    tmp_path: Path | None = None
    try:
        src_fd = os.open(os.fspath(input_manifest), open_flags)
        with (
            os.fdopen(src_fd, "rb") as src_fh,
            tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=output_manifest.parent,
                prefix=f".{output_manifest.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh,
        ):
            tmp_path = Path(tmp_fh.name)
            fst = os.fstat(src_fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"input_manifest must be a regular file: {input_manifest}")
            if (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
                raise ValueError(f"input_manifest changed during open: {input_manifest}")

            line_no = 0
            while True:
                raw_line = src_fh.readline(MAX_MANIFEST_LINE_BYTES + 1)
                if not raw_line:
                    break
                line_no += 1
                if len(raw_line) > MAX_MANIFEST_LINE_BYTES:
                    raise ValueError(
                        f"Manifest line {line_no} exceeds MAX_MANIFEST_LINE_BYTES "
                        f"({MAX_MANIFEST_LINE_BYTES})."
                    )
                try:
                    line_str = raw_line.decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"Manifest line {line_no} is not valid UTF-8.") from exc

                stripped = line_str.strip()
                if not stripped:
                    continue

                try:
                    row = json.loads(stripped, parse_constant=_reject_non_finite_json)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"Manifest line {line_no} is not valid strict JSON.") from exc

                if not isinstance(row, dict):
                    raise ValueError(f"Manifest line {line_no} must be a JSON object.")
                text_val = row.get("text")
                if not isinstance(text_val, str):
                    raise ValueError(
                        f"Manifest line {line_no} requires string field 'text', "
                        f"got {type(text_val).__name__}."
                    )

                dataset_raw = row.get("dataset")
                if dataset_raw is not None and not isinstance(dataset_raw, str):
                    raise ValueError(
                        f"Manifest line {line_no} field 'dataset' must be a string if present."
                    )
                ds_key = dataset_raw if dataset_raw is not None else ""

                ds_stats = by_dataset.setdefault(
                    ds_key,
                    {
                        "total_rows": 0,
                        "eligible_rows": 0,
                        "modified_rows": 0,
                        "unchanged_rows": 0,
                    },
                )
                total_rows += 1
                ds_stats["total_rows"] += 1

                is_eligible = target_datasets is None or (
                    dataset_raw is not None and dataset_raw in target_datasets
                )
                if is_eligible:
                    eligible_rows += 1
                    ds_stats["eligible_rows"] += 1
                    new_text = apply_itn(text_val, config=cfg)
                    if new_text != text_val:
                        row["text"] = new_text
                        modified_rows += 1
                        ds_stats["modified_rows"] += 1
                    else:
                        unchanged_rows += 1
                        ds_stats["unchanged_rows"] += 1
                else:
                    unchanged_rows += 1
                    ds_stats["unchanged_rows"] += 1

                tmp_fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())

        # Both handles are now closed (required on Windows for in-place os.replace).
        os.replace(tmp_path, output_manifest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "total_rows": total_rows,
        "eligible_rows": eligible_rows,
        "modified_rows": modified_rows,
        "unchanged_rows": unchanged_rows,
        "by_dataset": by_dataset,
    }


__all__ = [
    "MAX_ITN_INPUT_CHARS",
    "MAX_MANIFEST_LINE_BYTES",
    "SUPPORTED_ITN_LANGUAGES",
    "ITNConfig",
    "apply_itn",
    "apply_itn_to_manifest_file",
]
