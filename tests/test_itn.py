"""Comprehensive tests for conservative, homograph-safe multilingual ITN (RU / KK / EN)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from quraq.orthography.itn import (
    MAX_ITN_INPUT_CHARS,
    MAX_MANIFEST_LINE_BYTES,
    SUPPORTED_ITN_LANGUAGES,
    ITNConfig,
    apply_itn,
    apply_itn_to_manifest_file,
)

# ---------------------------------------------------------------------------
# ITNConfig validation
# ---------------------------------------------------------------------------


def test_itn_config_defaults_and_validation() -> None:
    cfg = ITNConfig()
    assert cfg.languages == ("ru", "kk", "en")
    assert cfg.min_standalone_value == 10
    assert cfg.convert_percentages is True
    assert cfg.convert_years is True
    assert cfg.convert_ordinals_with_context is True
    assert set(SUPPORTED_ITN_LANGUAGES) == {"ru", "kk", "en"}

    # Custom valid configs
    custom = ITNConfig(
        languages=("ru",),
        min_standalone_value=2,
        convert_percentages=False,
        convert_years=False,
        convert_ordinals_with_context=False,
    )
    assert custom.languages == ("ru",)
    assert custom.min_standalone_value == 2

    # Invalid languages
    with pytest.raises(ValueError, match="non-empty tuple"):
        ITNConfig(languages=())
    with pytest.raises(ValueError, match="non-empty tuple"):
        ITNConfig(languages=["ru"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported ITN language"):
        ITNConfig(languages=("ru", "fr"))
    with pytest.raises(ValueError, match="Duplicate language"):
        ITNConfig(languages=("ru", "ru"))

    # Invalid min_standalone_value (including bool subclass of int!)
    with pytest.raises(ValueError, match="strict int"):
        ITNConfig(min_standalone_value=True)
    with pytest.raises(ValueError, match="strict int"):
        ITNConfig(min_standalone_value=False)
    with pytest.raises(ValueError, match="strict int"):
        ITNConfig(min_standalone_value=10.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 2"):
        ITNConfig(min_standalone_value=1)
    with pytest.raises(ValueError, match=">= 2"):
        ITNConfig(min_standalone_value=0)
    with pytest.raises(ValueError, match=">= 2"):
        ITNConfig(min_standalone_value=-5)

    # Invalid boolean flags
    with pytest.raises(ValueError, match="convert_percentages must be a bool"):
        ITNConfig(convert_percentages=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="convert_years must be a bool"):
        ITNConfig(convert_years="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="convert_ordinals_with_context must be a bool"):
        ITNConfig(convert_ordinals_with_context=0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Russian (ru): cardinals, inflections, compounds, years, percentages, decimals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Cardinals & compounds
        ("двадцать пять", "25"),
        ("сто сорок восемь", "148"),
        ("сто двадцать пять", "125"),
        ("две тысячи пятьсот", "2500"),
        ("три тысячи двести", "3200"),
        ("одна тысяча пятьсот", "1500"),
        ("тысяча двести", "1200"),
        ("два миллиона пятьсот тысяч", "2500000"),
        ("один миллиард двести миллионов", "1200000000"),
        ("десять человек", "10 человек"),
        ("девятнадцать книг", "19 книг"),
        ("сорок человек", "40 человек"),
        ("сто рублей", "100 рублей"),
        ("около ста человек", "около 100 человек"),
        ("более двухсот участников", "более 200 участников"),
        ("до пятисот километров", "до 500 километров"),
        ("около девятисот метров", "около 900 метров"),
        # Inflected compounds & oblique forms
        ("около сорока пяти минут", "около 45 минут"),
        ("из ста двадцати трёх страниц", "из 123 страниц"),
        ("с двадцатью семью участниками", "с 27 участниками"),
        ("с сорока семью участниками", "с 47 участниками"),
        ("свыше трёхсот пятидесяти тысяч рублей", "свыше 350000 рублей"),
        # Percentages (including small 0..9 and oblique forms)
        ("ноль процентов", "0%"),
        ("один процент", "1%"),
        ("два процента", "2%"),
        ("три процента", "3%"),
        ("пять процентов", "5%"),
        ("семью процентами", "7%"),
        ("тридцать пять процентов", "35%"),
        ("сорока процентов", "40%"),
        ("сто процентов", "100%"),
        # Decimals & decimal percentages
        ("ноль целых пять десятых процента", "0.5%"),
        ("тридцать пять целых пять десятых", "35.5"),
        ("ноль целых пять сотых", "0.05"),
        ("ноль целых двадцать пять сотых процента", "0.25%"),
        ("одна целая сто двадцать пять тысячных", "1.125"),
        ("три целых четырнадцать сотых", "3.14"),
        # Years (with both ё and е, plus г. abbreviation and compound 2000)
        ("две тысячи двадцать четвёртого года", "2024 года"),
        ("две тысячи двадцать четвертого года", "2024 года"),
        ("в две тысячи двадцать четвёртом году", "в 2024 году"),
        ("две тысячи двадцать четвёртого г.", "2024 г."),
        ("тысяча девятьсот девяносто первом году", "1991 году"),
        ("тысяча девятьсот восемьдесят пятого года", "1985 года"),
        ("двухтысячного года", "2000 года"),
        ("в двухтысячном году", "в 2000 году"),
        ("две тысячи десятого года", "2010 года"),
        ("две тысячи пятого года", "2005 года"),
        ("тысяча девятисотого года", "1900 года"),
        # Safe ordinal contexts (dates, centuries, floors, articles/chapters/clauses)
        ("первого января", "1 января"),
        ("девятого мая", "9 мая"),
        ("двадцать пятого декабря", "25 декабря"),
        ("двадцать первый век", "21 век"),
        ("в девятнадцатом веке", "в 19 веке"),
        ("пятый этаж", "5 этаж"),
        ("на третьем этаже", "на 3 этаже"),
        ("пятая статья", "5 статья"),
        ("третья глава", "3 глава"),
        ("второй пункт", "2 пункт"),
        ("статья пять", "статья 5"),
        ("пункт три", "пункт 3"),
        # Small numbers with currency
        ("пять рублей", "5 рублей"),
        ("три доллара", "3 доллара"),
        ("сорока рублей", "40 рублей"),
        # Separate consecutive numbers MUST NOT falsely sum!
        ("двадцать тридцать", "20 30"),
        ("сто двести", "100 200"),
        ("сто тысяч двести тысяч", "100000 200000"),
        ("пять миллионов три миллиона", "5000000 3000000"),
    ],
)
def test_russian_itn(src: str, expected: str) -> None:
    assert apply_itn(src) == expected


# ---------------------------------------------------------------------------
# Kazakh (kk): cardinals, years, percentages, decimals, safe ordinals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Cardinals & compounds
        ("он бір", "11"),
        ("он бес", "15"),
        ("жиырма бес", "25"),
        ("отыз алты", "36"),
        ("қырық екі", "42"),
        ("елу сегіз", "58"),
        ("алпыс төрт", "64"),
        ("жетпіс үш", "73"),
        ("сексен тоғыз", "89"),
        ("тоқсан жеті", "97"),
        ("жүз елу", "150"),
        ("екі жүз отыз бес", "235"),
        ("бір мың", "1000"),
        ("екі мың бес жүз", "2500"),
        ("мың бес жүз", "1500"),
        ("үш миллион екі жүз мың", "3200000"),
        ("бір миллиард", "1000000000"),
        # Years
        ("екі мың жиырма алтыншы жылы", "2026 жылы"),
        ("бір мың тоғыз жүз тоқсан бірінші жылы", "1991 жылы"),
        ("екі мыңыншы жылы", "2000 жылы"),
        ("мың тоғыз жүз сексен алтыншы жылдың", "1986 жылдың"),
        ("екі мың жиырма төртінші жылғы", "2024 жылғы"),
        # Percentages (bare -> %, inflected preserves Kazakh suffix)
        ("бес пайыз", "5%"),
        ("нөл пайыз", "0%"),
        ("он пайыз", "10%"),
        ("жиырма бес пайыз", "25%"),
        ("жүз пайыз", "100%"),
        ("бес пайызға", "5 пайызға"),
        ("бес пайызы", "5 пайызы"),
        ("жиырма бес пайызға өсті", "25 пайызға өсті"),
        # Kazakh decimals
        ("нөл бүтін оннан бес", "0.5"),
        ("нөл бүтін оннан бес пайыз", "0.5%"),
        ("екі бүтін жүзден жиырма бес", "2.25"),
        # Safe Kazakh ordinal contexts
        ("жиырма екінші наурыз", "22 наурыз"),
        ("тоғызыншы мамырда", "9 мамырда"),
        ("жиырма бірінші ғасыр", "21 ғасыр"),
        ("бесінші қабатта", "5 қабатта"),
        ("он екінші бап", "12 бап"),
        # Currency & Kazakh-context disambiguation of "он"
        ("бес теңге", "5 теңге"),
        ("он теңге", "10 теңге"),
        ("Қазақстанда он миллион теңге бөлінді", "Қазақстанда 10000000 теңге бөлінді"),
        # Consecutive Kazakh scales must not merge
        ("екі мың үш мың", "2000 3000"),
    ],
)
def test_kazakh_itn(src: str, expected: str) -> None:
    assert apply_itn(src) == expected


# ---------------------------------------------------------------------------
# English (en): cardinals, years, percentages, decimals, safe ordinals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Cardinals & compounds
        ("ten", "10"),
        ("nineteen", "19"),
        ("twenty five", "25"),
        ("twenty-five", "25"),
        ("one hundred twenty five", "125"),
        ("one hundred and twenty five", "125"),
        ("three thousand two hundred", "3200"),
        ("two million five hundred thousand", "2500000"),
        ("one billion", "1000000000"),
        # Percentages
        ("zero percent", "0%"),
        ("five percent", "5%"),
        ("twenty five percent", "25%"),
        ("twenty-five percent", "25%"),
        ("one hundred percent", "100%"),
        ("five per cent", "5%"),
        # Decimals
        ("zero point five", "0.5"),
        ("zero point five percent", "0.5%"),
        ("three point one four", "3.14"),
        # Spoken 4-digit years
        ("nineteen ninety nine", "1999"),
        ("nineteen ninety-nine", "1999"),
        ("nineteen eighty four", "1984"),
        ("nineteen oh five", "1905"),
        ("nineteen hundred", "1900"),
        ("nineteen hundred and ninety nine", "1999"),
        ("twenty twenty four", "2024"),
        ("twenty twenty-four", "2024"),
        ("two thousand twenty four", "2024"),
        ("two thousand and twenty four", "2024"),
        ("two thousand five", "2005"),
        # Safe ordinal contexts & currency
        ("fifth floor", "5th floor"),
        ("twenty first century", "21st century"),
        ("twenty-first century", "21st century"),
        ("five dollars", "5 dollars"),
        # Clock-time protection (12:30 must NOT become year 1230!)
        ("twelve thirty", "12 30"),
        ("eleven fifteen", "11 15"),
        # Separate scales must not merge
        ("two thousand three thousand", "2000 3000"),
    ],
)
def test_english_itn(src: str, expected: str) -> None:
    assert apply_itn(src) == expected


# ---------------------------------------------------------------------------
# Homograph & prose safety (MUST NEVER BE CORRUPTED)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prose",
    [
        # Russian standalone small numbers & pronouns
        "один человек",
        "в один день",
        "одна из причин",
        "одно окно",
        "одного друга",
        "одной рукой",
        "одни проблемы",
        "два дня и три ночи",
        "три морковь на тёрке",
        "четыре стороны света",
        "пять минут назад",
        "девять жизней",
        "ноль внимания",
        # Russian non-numeric quantifiers & idioms
        "ещё раз",
        "один раз",
        "пара минут",
        "сотня вопросов",
        "сотни людей",
        "десяток яиц",
        "десятки тысяч людей",
        # Bare plural / unquantified scales & fractional Russian phrases
        "тысячи людей вышли на площадь",
        "тысяч вопросов без ответа",
        "миллионы людей смотрели эфир",
        "миллионов звёзд на небе",
        "миллиарды долларов",
        "полтора миллиона жителей",
        "два с половиной миллиона",
        "у него миллион дел",
        # Russian homographs: "сорока" (magpie), "семью" (family)
        "сорока сидит на ветке",
        "прилетела сорока",
        "люблю свою семью",
        "создать семью",
        # Russian unsafe ordinal adjectives
        "первый раз в жизни",
        "второй день подряд",
        "третье место",
        "двадцать первый раз",
        "в первом году обучения",
        "в девяностых годах",
        "две тысячи двадцать четвёртый участник",
        # Cross-lingual RU/KK homograph: Russian "он" ("he")!
        "он сказал, что придёт завтра",
        "Он миллион раз об этом говорил",
        # Kazakh homographs & standalone small numbers
        "бір күн",
        "бір адам",
        "бірақ бұл дұрыс емес",
        "бірге барайық",
        "екі дос",
        "үш бала",
        "бес саусақ",
        "бірінші рет көрдім",
        "екінші күн",
        "Ұлы жүз, Орта жүз, Кіші жүз",
        "бірінші тоқсан аяқталды",
        "мың рахмет сізге",
        # English homographs & standalone small numbers
        "one day we will see",
        "someone called yesterday",
        "one two three",
        "from one point to another",
        "make one point clear",
        "first time I saw it",
        "second day of work",
        "third place finish",
        "hundreds of people and thousands of stars",
        "a thousand apologies",
        # Consecutive small cardinals must never add together
        "один два три",
        "два три",
        "бір екі үш",
    ],
)
def test_homograph_and_prose_safety(prose: str) -> None:
    assert apply_itn(prose) == prose


def test_ru_sorok_semyu_homograph_does_not_merge() -> None:
    # Nominative "сорок" (40) + accusative noun "семью" ("family") MUST NOT become "47"!
    assert apply_itn("в сорок семью завёл") == "в 40 семью завёл"


# ---------------------------------------------------------------------------
# Canon B mixed-script preservation, punctuation, whitespace, casing, flags
# ---------------------------------------------------------------------------


def test_canon_b_mixed_script_punctuation_whitespace_and_casing() -> None:
    assert apply_itn("Kubernetes-те жиырма бес pod бар") == "Kubernetes-те 25 pod бар"
    assert (
        apply_itn("TikTok-та  екі мың жиырма алтыншы жылы, API-лар  (тридцать пять процентов)!")
        == "TikTok-та  2026 жылы, API-лар  (35%)!"
    )
    assert apply_itn("«Двадцать пять процентов» — это норма.") == "«25%» — это норма."
    # Punctuation and newlines must block cross-clause number merging!
    assert apply_itn("У нас сто. Пять человек ушли.") == "У нас 100. Пять человек ушли."
    assert apply_itn("двадцать, пять") == "20, пять"
    assert apply_itn("двадцать\nпять") == "20\nпять"
    assert apply_itn("   ") == "   "
    assert apply_itn("") == ""


def test_config_feature_flags_and_language_scoping() -> None:
    # Disable percentages
    no_pct = ITNConfig(convert_percentages=False)
    assert apply_itn("пять процентов", config=no_pct) == "пять процентов"
    assert apply_itn("тридцать пять процентов", config=no_pct) == "35 процентов"
    assert apply_itn("бес пайыз", config=no_pct) == "бес пайыз"
    assert apply_itn("five percent", config=no_pct) == "five percent"

    # Disable years (must NOT partially corrupt ordinals into cardinals!)
    no_years = ITNConfig(convert_years=False)
    assert (
        apply_itn("в две тысячи двадцать четвёртом году", config=no_years)
        == "в две тысячи двадцать четвёртом году"
    )
    assert (
        apply_itn("тысяча девятьсот девяносто пятого года", config=no_years)
        == "тысяча девятьсот девяносто пятого года"
    )
    assert (
        apply_itn("екі мың жиырма алтыншы жылы", config=no_years) == "екі мың жиырма алтыншы жылы"
    )
    assert apply_itn("nineteen ninety nine", config=no_years) == "19 99"

    # Disable ordinals_with_context (must NOT corrupt compound ordinals!)
    no_ord = ITNConfig(convert_ordinals_with_context=False)
    assert apply_itn("двадцать первый век", config=no_ord) == "двадцать первый век"
    assert apply_itn("пятый этаж", config=no_ord) == "пятый этаж"
    assert apply_itn("жиырма бірінші ғасыр", config=no_ord) == "жиырма бірінші ғасыр"
    assert apply_itn("twenty first century", config=no_ord) == "twenty first century"

    # Higher min_standalone_value
    high_min = ITNConfig(min_standalone_value=100)
    assert apply_itn("двадцать человек", config=high_min) == "двадцать человек"
    assert apply_itn("двадцать пять человек", config=high_min) == "25 человек"
    assert apply_itn("сто человек", config=high_min) == "100 человек"
    assert apply_itn("пять процентов", config=high_min) == "5%"

    # Language-scoped config: Kazakh-only allows standalone "он" -> "10"
    kk_only = ITNConfig(languages=("kk",))
    assert apply_itn("он адам және twenty five", config=kk_only) == "10 адам және twenty five"

    # Russian-only leaves Kazakh and English untouched
    ru_only = ITNConfig(languages=("ru",))
    assert apply_itn("двадцать пять, жиырма бес, twenty five", config=ru_only) == (
        "25, жиырма бес, twenty five"
    )


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample",
    [
        "две тысячи двадцать четвёртого года тридцать пять процентов сто двадцать пять",
        "ноль целых пять десятых процента и три целых четырнадцать сотых",
        "екі мың жиырма алтыншы жылы бес пайыз және бес пайызға өсті",
        "Kubernetes-те жиырма бес pod бар, API-лар тоқсан бес пайыз дайын",
        "In nineteen ninety nine and twenty twenty four, twenty five percent grew.",
        "twenty first century fifth floor, двадцать первый век пятый этаж",
        "один человек, сорока на ветке, он сказал, бір күн, one day",
    ],
)
def test_apply_itn_is_idempotent(sample: str) -> None:
    once = apply_itn(sample)
    twice = apply_itn(once)
    assert twice == once


# ---------------------------------------------------------------------------
# Anti-DoS & input type guards
# ---------------------------------------------------------------------------


def test_apply_itn_type_and_dos_guards() -> None:
    with pytest.raises(TypeError, match="expects str"):
        apply_itn(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ITNConfig"):
        apply_itn("сто", config={"languages": ("ru",)})  # type: ignore[arg-type]

    too_long = "a" * (MAX_ITN_INPUT_CHARS + 1)
    with pytest.raises(ValueError, match="MAX_ITN_INPUT_CHARS"):
        apply_itn(too_long)

    # Large valid input runs linearly without backtracking
    large = ("двадцать пять " * 5000).strip()
    out = apply_itn(large)
    assert out == ("25 " * 5000).strip()


# ---------------------------------------------------------------------------
# Manifest atomic rewrite, dataset filtering, and security checks
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_apply_itn_to_manifest_file_dataset_filtering_and_preservation(tmp_path: Path) -> None:
    inp = tmp_path / "train.jsonl"
    out = tmp_path / "train_itn.jsonl"

    rows = [
        {
            "id": "r1",
            "dataset": "tonebooks",
            "audio_path": "audio/r1.wav",
            "duration": 4.2,
            "text": "В две тысячи двадцать четвёртом году рост составил тридцать пять процентов.",
            "meta": {"speaker": "spk_1", "tags": ["ru", "books"]},
        },
        {
            "id": "r2",
            "dataset": "tonebooks",
            "audio_path": "audio/r2.wav",
            "duration": 2.1,
            "text": "Один человек и сорока на ветке.",
            "meta": {"speaker": "spk_2"},
        },
        {
            "id": "r3",
            "dataset": "sova_rudevices",
            "audio_path": "audio/r3.wav",
            "duration": 3.0,
            "text": "Заказ номер сто двадцать пять готов.",
            "lang": "ru",
        },
        {
            "id": "r4",
            "dataset": "fleurs_ru",
            "audio_path": "audio/r4.wav",
            "duration": 3.5,
            "text": "Двадцать пять человек уже здесь.",
            "lang": "ru",
        },
    ]
    _write_jsonl(inp, rows)

    stats = apply_itn_to_manifest_file(
        inp,
        out,
        target_datasets=frozenset({"tonebooks", "sova_rudevices"}),
    )

    assert stats["total_rows"] == 4
    assert stats["eligible_rows"] == 3
    assert stats["modified_rows"] == 2
    assert stats["unchanged_rows"] == 2
    assert stats["by_dataset"] == {
        "tonebooks": {
            "total_rows": 2,
            "eligible_rows": 2,
            "modified_rows": 1,
            "unchanged_rows": 1,
        },
        "sova_rudevices": {
            "total_rows": 1,
            "eligible_rows": 1,
            "modified_rows": 1,
            "unchanged_rows": 0,
        },
        "fleurs_ru": {
            "total_rows": 1,
            "eligible_rows": 0,
            "modified_rows": 0,
            "unchanged_rows": 1,
        },
    }

    written = _read_jsonl(out)
    assert len(written) == 4
    assert written[0]["text"] == "В 2024 году рост составил 35%."
    assert written[0]["meta"] == {"speaker": "spk_1", "tags": ["ru", "books"]}
    assert written[0]["duration"] == 4.2
    # Unchanged eligible row
    assert written[1] == rows[1]
    # Modified sova row
    assert written[2]["text"] == "Заказ номер 125 готов."
    assert written[2]["lang"] == "ru"
    # Non-target dataset row MUST be completely untouched!
    assert written[3] == rows[3]
    # No leftover temporary files
    assert list(tmp_path.glob("*.tmp")) == []


def test_apply_itn_to_manifest_file_in_place_and_all_datasets(tmp_path: Path) -> None:
    manifest = tmp_path / "inplace.jsonl"
    rows = [
        {"id": "1", "dataset": "kk_mix", "text": "Kubernetes-те жиырма бес pod бар"},
        {"id": "2", "dataset": "en_mix", "text": "In twenty twenty four we hit five percent."},
    ]
    _write_jsonl(manifest, rows)

    stats = apply_itn_to_manifest_file(manifest, manifest, target_datasets=None)
    assert stats["total_rows"] == 2
    assert stats["eligible_rows"] == 2
    assert stats["modified_rows"] == 2
    assert stats["unchanged_rows"] == 0

    written = _read_jsonl(manifest)
    assert written[0]["text"] == "Kubernetes-те 25 pod бар"
    assert written[1]["text"] == "In 2024 we hit 5%."


def test_apply_itn_to_manifest_file_security_and_validation_guards(tmp_path: Path) -> None:
    good_in = tmp_path / "good.jsonl"
    _write_jsonl(good_in, [{"dataset": "tonebooks", "text": "двадцать пять"}])

    # Path traversal rejected on input and output
    with pytest.raises(ValueError, match="Path traversal"):
        apply_itn_to_manifest_file(good_in, tmp_path / ".." / "escape.jsonl")
    with pytest.raises(ValueError, match="Path traversal"):
        apply_itn_to_manifest_file(tmp_path / ".." / "escape.jsonl", tmp_path / "out.jsonl")

    # Symlink rejection (when OS allows creating symlinks)
    sym_out = tmp_path / "link_out.jsonl"
    sym_in = tmp_path / "link_in.jsonl"
    try:
        os.symlink(good_in, sym_in)
        os.symlink(tmp_path / "target.jsonl", sym_out)
        symlinks_supported = True
    except OSError:
        symlinks_supported = False

    if symlinks_supported:
        with pytest.raises(ValueError, match="symlink"):
            apply_itn_to_manifest_file(sym_in, tmp_path / "out.jsonl")
        with pytest.raises(ValueError, match="symlink"):
            apply_itn_to_manifest_file(good_in, sym_out)

    # Non-UTF-8 bytes rejected strictly
    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b'\xff\xfe{"text": "hi"}\n')
    with pytest.raises(ValueError, match="valid UTF-8"):
        apply_itn_to_manifest_file(bad_utf8, tmp_path / "out_utf8.jsonl")

    # Oversized line rejected before decoding (bounded line size anti-DoS)
    huge_line = tmp_path / "huge.jsonl"
    huge_line.write_bytes(b'{"text": "' + (b"a" * (MAX_MANIFEST_LINE_BYTES + 10)) + b'"}\n')
    with pytest.raises(ValueError, match="MAX_MANIFEST_LINE_BYTES"):
        apply_itn_to_manifest_file(huge_line, tmp_path / "out_huge.jsonl")

    # Invalid JSON / missing text field rejected cleanly with no leftover temp file
    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text('{"dataset": "tonebooks"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="string field 'text'"):
        apply_itn_to_manifest_file(bad_json, tmp_path / "out_bad.jsonl")
    assert not (tmp_path / "out_bad.jsonl").exists()
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# Regression tests: ordinals, years, pronouns, idioms, strict JSON, path safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        # Russian out-of-range compound ordinals
        "тридцать первый век",
        "тридцать второе января",
        "двести пятый этаж",
        "три тысячи первый год",
        # Kazakh out-of-range compound ordinals
        "отыз бірінші ғасыр",
        "екі жүз бесінші қабат",
        "отыз екінші қаңтар",
        # English out-of-range compound ordinals
        "thirty first century",
        "thirty-first century",
        "two hundred twenty fifth floor",
    ],
)
def test_rejected_compound_ordinals_preserve_intact_and_idempotent(phrase: str) -> None:
    once = apply_itn(phrase)
    assert once == phrase
    assert apply_itn(once) == phrase


def test_rejected_compound_ordinal_does_not_block_later_numbers() -> None:
    src = "тридцать первый век, двадцать пять процентов"
    assert apply_itn(src) == "тридцать первый век, 25%"
    assert apply_itn(apply_itn(src)) == "тридцать первый век, 25%"


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # prices, durations, spoken ranges, percentages must NOT become 4-digit years
        ("fifteen fifty dollars", "15 50 dollars"),
        ("fifteen twenty minutes", "15 20 minutes"),
        ("twenty thirty people", "20 30 people"),
        ("eighteen nineteen", "18 19"),
        ("nineteen twenty", "19 20"),
        ("nineteen ninety nine percent", "19 99%"),
        ("twenty ten percent", "20 10%"),
        ("twenty twenty four percent", "20 24%"),
        ("in fifteen fifty dollars", "in 15 50 dollars"),
        # cued historical / future years & bare modern years still convert cleanly
        ("in eighteen sixty five", "in 1865"),
        ("by twenty fifty", "by 2050"),
        ("in nineteen twenty", "in 1920"),
        ("since seventeen seventy six", "since 1776"),
        ("around twenty thirty", "around 2030"),
        ("nineteen ninety nine", "1999"),
        ("twenty twenty four", "2024"),
    ],
)
def test_english_year_parser_guards_prices_ranges_durations_and_percents(
    src: str,
    expected: str,
) -> None:
    assert apply_itn(src) == expected
    assert apply_itn(expected) == expected


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Russian "он" pronoun must NOT be corrupted even in code-switched RU+KK sentences
        (
            "Он миллион раз говорил, что Қазақстанда бәрі жақсы",
            "Он миллион раз говорил, что Қазақстанда бәрі жақсы",
        ),
        (
            "Он миллиард раз говорил, бауырым, жәй ғана бар",
            "Он миллиард раз говорил, бауырым, жәй ғана бар",
        ),
        # Immediate local Kazakh context DOES convert
        ("Қазақстанда он миллион теңге бөлінді", "Қазақстанда 10000000 теңге бөлінді"),
        ("он миллион адам", "10000000 адам"),
        ("он миллиард теңге", "10000000000 теңге"),
    ],
)
def test_cross_lingual_on_million_requires_local_kazakh_context(src: str, expected: str) -> None:
    assert apply_itn(src) == expected
    assert apply_itn(expected) == expected


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Russian & Kazakh hyperbolic idioms preserved
        ("сто раз говорил", "сто раз говорил"),
        ("тысяча извинений", "тысяча извинений"),
        ("тысяча чертей", "тысяча чертей"),
        ("тысяча мелочей", "тысяча мелочей"),
        ("тысяча благодарностей", "тысяча благодарностей"),
        ("тысячу раз просил", "тысячу раз просил"),
        ("тысяча и одна ночь", "тысяча и одна ночь"),
        ("тысячу и одну ночь", "тысячу и одну ночь"),
        ("жүз рет айттым", "жүз рет айттым"),
        ("жүз рахмет", "жүз рахмет"),
        # Genuine numeric quantities still convert
        ("тысячу рублей", "1000 рублей"),
        ("сто процентов", "100%"),
        ("тысяча человек", "1000 человек"),
        ("жүз теңге", "100 теңге"),
        ("жүз пайыз", "100%"),
    ],
)
def test_hyperbolic_idioms_preserved_while_genuine_quantities_convert(
    src: str,
    expected: str,
) -> None:
    assert apply_itn(src) == expected
    assert apply_itn(expected) == expected


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_manifest_rejects_non_finite_json_constants(tmp_path: Path, bad_literal: str) -> None:
    # Strict finite-only JSON rejects NaN / Infinity / -Infinity
    inp = tmp_path / f"nonfinite_{bad_literal}.jsonl"
    out = tmp_path / f"out_{bad_literal}.jsonl"
    inp.write_text(
        f'{{"dataset": "tonebooks", "duration": {bad_literal}, "text": "двадцать пять"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Manifest line 1 is not valid strict JSON"):
        apply_itn_to_manifest_file(inp, out)
    assert not out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_manifest_path_validation_whitespace_c1_nonreg_and_ancestor_junctions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Leading/trailing whitespace & C1 control characters rejected
    good_in = tmp_path / "good.jsonl"
    _write_jsonl(good_in, [{"dataset": "tonebooks", "text": "двадцать пять"}])

    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        apply_itn_to_manifest_file(Path(f" {good_in}"), tmp_path / "out.jsonl")
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        apply_itn_to_manifest_file(good_in, Path(f"{tmp_path / 'out.jsonl'} "))

    with pytest.raises(ValueError, match="control characters"):
        apply_itn_to_manifest_file(good_in, tmp_path / "bad\x85out.jsonl")
    with pytest.raises(ValueError, match="control characters"):
        apply_itn_to_manifest_file(tmp_path / "bad\x9fin.jsonl", tmp_path / "out.jsonl")

    # Non-regular input_manifest (directory) rejected
    dir_in = tmp_path / "dir_input"
    dir_in.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        apply_itn_to_manifest_file(dir_in, tmp_path / "out.jsonl")

    # Ancestor symlink / NTFS junction rejected on both input and output
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    nested_in = real_dir / "in.jsonl"
    _write_jsonl(nested_in, [{"dataset": "tonebooks", "text": "двадцать пять"}])

    ancestor_link = tmp_path / "ancestor_link"
    created_real_link = False
    try:
        os.symlink(real_dir, ancestor_link, target_is_directory=True)
        created_real_link = True
    except OSError:
        created_real_link = False

    if created_real_link:
        with pytest.raises(ValueError, match="symlink or junction"):
            apply_itn_to_manifest_file(
                ancestor_link / "in.jsonl",
                tmp_path / "out.jsonl",
            )
        with pytest.raises(ValueError, match="symlink or junction"):
            apply_itn_to_manifest_file(
                good_in,
                ancestor_link / "deep" / "out.jsonl",
            )

    # Also verify ancestor junction/reparse-point detection deterministically via monkeypatch
    # so this branch is exercised on every platform regardless of OS symlink privileges.
    from quraq.orthography import itn as itn_mod

    fake_junc = tmp_path / "fake_junc"
    fake_junc.mkdir()
    fake_in = fake_junc / "sub" / "in.jsonl"
    fake_in.parent.mkdir()
    _write_jsonl(fake_in, [{"dataset": "tonebooks", "text": "двадцать пять"}])

    orig_check = itn_mod._is_symlink_or_junction

    def _mock_junction(path: Path) -> bool:
        if path == fake_junc:
            return True
        return orig_check(path)

    monkeypatch.setattr(itn_mod, "_is_symlink_or_junction", _mock_junction)
    with pytest.raises(ValueError, match="symlink or junction input_manifest"):
        apply_itn_to_manifest_file(fake_in, tmp_path / "out_junc.jsonl")
    with pytest.raises(ValueError, match="symlink or junction output_manifest"):
        apply_itn_to_manifest_file(good_in, fake_junc / "nested" / "out_junc.jsonl")
