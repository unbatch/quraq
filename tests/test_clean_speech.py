"""Comprehensive unit and edge-case tests for Quraq Clean Speech."""

from __future__ import annotations

import time
import unicodedata

import pytest

from quraq.orthography import CleanSpeechConfig, clean_speech
from quraq.orthography.clean_speech import DEFAULT_MAX_INPUT_CHARS

# ---------------------------------------------------------------------------
# Live microphone regression
# ---------------------------------------------------------------------------


def test_live_microphone_kazakh_regression() -> None:
    raw = (
        "Менің атым арын, мен қазақша сөйлеймін, енді, ыы мен адеманы жақсы көремін, "
        "мен і, , университетте оқимын. Қазір қазақ университетінде."
    )
    expected = (
        "Менің атым арын, мен қазақша сөйлеймін, енді мен адеманы жақсы көремін, "
        "мен университетте оқимын. Қазір қазақ университетінде."
    )
    cleaned = clean_speech(raw)
    assert cleaned == expected
    # Must be idempotent
    assert clean_speech(cleaned) == expected


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_clean_speech_config_defaults_and_validation() -> None:
    cfg = CleanSpeechConfig()
    assert cfg.remove_fillers is True
    assert cfg.collapse_stutters is True
    assert cfg.fix_punctuation is True
    assert cfg.fix_sentence_case is True
    assert cfg.max_input_chars == DEFAULT_MAX_INPUT_CHARS == 200_000

    with pytest.raises(ValueError, match="remove_fillers must be a bool"):
        CleanSpeechConfig(remove_fillers=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="collapse_stutters must be a bool"):
        CleanSpeechConfig(collapse_stutters="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fix_punctuation must be a bool"):
        CleanSpeechConfig(fix_punctuation=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fix_sentence_case must be a bool"):
        CleanSpeechConfig(fix_sentence_case=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strict int"):
        CleanSpeechConfig(max_input_chars=True)
    with pytest.raises(ValueError, match=">= 1"):
        CleanSpeechConfig(max_input_chars=0)
    with pytest.raises(ValueError, match=">= 1"):
        CleanSpeechConfig(max_input_chars=-10)


# ---------------------------------------------------------------------------
# Multilingual hesitation filler removal (KK / RU / EN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Kazakh & Russian hyphenated and prolonged fillers
        ("Э-э, бүгін жақсы күн.", "Бүгін жақсы күн."),
        ("Э-э-э, мен келемін.", "Мен келемін."),
        ("Ыы мен барамын.", "Мен барамын."),
        ("Бүгін ы-ы жаңбыр жауды.", "Бүгін жаңбыр жауды."),
        ("Мен ә-ә ойланып тұрмын.", "Мен ойланып тұрмын."),
        ("Бұл ө-ө қызық екен.", "Бұл қызық екен."),
        ("Мен і-і білмеймін.", "Мен білмеймін."),
        ("Ну, эээ, я думаю да.", "Ну, я думаю да."),
        ("Я, ммм, не уверен в этом.", "Я, не уверен в этом."),
        ("Хмм, надо подумать.", "Надо подумать."),
        ("Хм, интересно.", "Интересно."),
        ("Ааа, понятно теперь.", "Понятно теперь."),
        ("Ооо, какой большой дом.", "Какой большой дом."),
        ("Ууу, как холодно.", "Как холодно."),
        ("Иии, что дальше?", "Что дальше?"),
        # Single-letter Cyrillic fillers (non-lexical in KK/RU/EN)
        ("Мен э білмеймін.", "Мен білмеймін."),
        ("Мен ы келдім.", "Мен келдім."),
        ("Мен ә көрдім.", "Мен көрдім."),
        ("Мен ө ойладым.", "Мен ойладым."),
        ("Мен і, , университетте оқимын.", "Мен университетте оқимын."),
        # Multiple consecutive fillers
        ("Э-э, ыы, ммм, мен дайынмын.", "Мен дайынмын."),
        ("Я, э-э, ыы, скоро приду.", "Я, скоро приду."),
        # Comma reconciliation around fillers
        ("Енді, ыы мен барамын.", "Енді мен барамын."),
        ("Енді, ыы, мен барамын.", "Енді, мен барамын."),
        ("Мен э-э, барамын.", "Мен барамын."),
        ("Мен келдім, э-э.", "Мен келдім."),
        ("Сәлем. Э-э, қалайсың?", "Сәлем. Қалайсың?"),
        # Quoted / parenthesized fillers keep wrapper punctuation
        ("Ол «э-э, сәлем» деді.", "Ол «сәлем» деді."),
        ("Мы (ыы завтра) начнём.", "Мы (завтра) начнём."),
        # English fillers
        ("Uh, we need to deploy today.", "We need to deploy today."),
        ("I think umm we should wait.", "I think we should wait."),
        ("Erm, let me check the logs.", "Let me check the logs."),
        ("Well, uhh, that makes sense.", "Well, that makes sense."),
        ("Hmm, let's test this.", "Let's test this."),
        # Only fillers -> empty string
        ("Э-э, ыы, ммм", ""),
        ("Э-э.", ""),
    ],
)
def test_multilingual_filler_removal(src: str, expected: str) -> None:
    cleaned = clean_speech(src)
    assert cleaned == expected
    assert clean_speech(cleaned) == expected


# ---------------------------------------------------------------------------
# Immediate unhyphenated stutter collapse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("мен мен барамын", "Мен барамын"),
        ("Мен мен барамын.", "Мен барамын."),
        ("я, я думаю так.", "Я думаю так."),
        ("я, я, я думаю так.", "Я думаю так."),
        ("бұл бұл дұрыс.", "Бұл дұрыс."),
        ("the the server crashed.", "The server crashed."),
        ("Мен ыы мен барамын.", "Мен барамын."),
        ("Бұл бұл?", "Бұл?"),
    ],
)
def test_stutter_collapse(src: str, expected: str) -> None:
    cleaned = clean_speech(src)
    assert cleaned == expected
    assert clean_speech(cleaned) == expected


# ---------------------------------------------------------------------------
# Punctuation & whitespace hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("Сәлем , , қалайсың ?", "Сәлем, қалайсың?"),
        ("Сөйлеймін. , Қазір келемін.", "Сөйлеймін. Қазір келемін."),
        ("Привет , . Как дела , ?", "Привет. Как дела?"),
        (", университетте оқимын.", "Университетте оқимын."),
        ("Сәлем!! Қалайсың??", "Сәлем! Қалайсың?"),
        ("Мен   қазақша    сөйлеймін .", "Мен қазақша сөйлеймін."),
        ("Ол келді... Бірақ кеш.", "Ол келді... Бірақ кеш."),
        ("Алма,алмұрт,өрік.", "Алма, алмұрт, өрік."),
        ("", ""),
        ("   \t  ", ""),
    ],
)
def test_punctuation_and_whitespace_hygiene(src: str, expected: str) -> None:
    cleaned = clean_speech(src)
    assert cleaned == expected
    assert clean_speech(cleaned) == expected


# ---------------------------------------------------------------------------
# Homograph, acronym, initial, backchannel, reduplication & Canon B safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "safe_text",
    [
        # Real 1-letter words in RU / KK / EN must NEVER be stripped
        "А я и о тебе, и у дома, в саду, к реке, с другом.",
        "I saw a cat and a dog.",
        "Ол ж. б. мәліметтерді оқыды.",
        # Backchannels & emphatic comma repetitions
        "Да, да, да, я согласен.",
        "Нет, нет, так нельзя.",
        "Иә, иә, дұрыс айтасың.",
        "Жоқ, жоқ, олай емес.",
        "Yes, yes, that works.",
        "No, no, wait a second.",
        "Ага, понял тебя.",
        "Uh-huh, I hear you.",
        "Uh-uh, that is not right.",
        "Aha, now I see.",
        # Hyphenated KK / RU reduplications
        "Ол жылдам-жылдам жүгіріп кетті.",
        "Қайта-қайта сұрады, көп-көп рахмет.",
        "Мы еле-еле успели, чуть-чуть опоздали, давным-давно это было.",
        # Initials, uppercase acronyms, company forms & millimeter units
        "Э. Хемингуэй жазған кітап.",
        "Ә. Бөкейхан және І. Жансүгіров.",
        "А. Б. Құнанбаев.",
        "UM model and UH protocol with HMM tagger.",
        "ООО «Вектор» подписало договор.",
        "Толщина 5 мм и длина 10 мм.",
        # Numbers, ITN, phone numbers, decimals, versions, URLs & emails
        "Телефон нөмірі: 8 701 555 55 55.",
        "Координаты 2 2 и 5, 5.",
        "Число пи равно 3.14, а сумма 10,000 тенге и 15% скидка в 2026 году.",
        "Релиз v0.7.0 доступен на https://unbatch.dev и hello@unbatch.dev.",
        # Canon B mixed-script hybrids & mixed-case brand/tech identifiers
        "Kubernetes-те pod құлап, API-дан timeout келді, TikTok-та тренд болды.",
        "iPhone сатып алдым. eGov істеп тұр. vLLM және k8s-те жұмыс істейді.",
        # Ellipsis preserved
        "Білмеймін... мүмкін ертең.",
        # Same word across sentence boundary must NOT collapse
        "Келді. Келді ме?",
    ],
)
def test_homograph_and_artifact_preservation(safe_text: str) -> None:
    assert clean_speech(safe_text) == safe_text


def test_filler_before_brand_preserves_brand_casing() -> None:
    assert clean_speech("Э-э, iPhone жақсы. Ыы, eGov ашылды. Ууу, vLLM тез.") == (
        "iPhone жақсы. eGov ашылды. vLLM тез."
    )


# ---------------------------------------------------------------------------
# Config toggles
# ---------------------------------------------------------------------------


def test_config_toggles_behave_independently() -> None:
    assert (
        clean_speech(
            "Э-э, мен мен барамын.",
            CleanSpeechConfig(remove_fillers=False),
        )
        == "Э-э, мен барамын."
    )
    assert (
        clean_speech(
            "Мен мен барамын.",
            CleanSpeechConfig(collapse_stutters=False),
        )
        == "Мен мен барамын."
    )
    assert (
        clean_speech(
            "Сәлем , , қалайсың ?",
            CleanSpeechConfig(fix_punctuation=False),
        )
        == "Сәлем , , қалайсың ?"
    )
    assert (
        clean_speech(
            "э-э, бүгін жақсы күн.",
            CleanSpeechConfig(fix_sentence_case=False),
        )
        == "бүгін жақсы күн."
    )


# ---------------------------------------------------------------------------
# Multiline preservation, anti-DoS & ReDoS performance guard
# ---------------------------------------------------------------------------


def test_multiline_cleaning() -> None:
    src = "Э-э, бірінші жол.\nЫы, екінші жол."
    assert clean_speech(src) == "Бірінші жол.\nЕкінші жол."


def test_fail_closed_type_and_max_input_chars_guards() -> None:
    with pytest.raises(ValueError, match="expects str"):
        clean_speech(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CleanSpeechConfig"):
        clean_speech("сәлем", config={"remove_fillers": True})  # type: ignore[arg-type]

    tiny_cfg = CleanSpeechConfig(max_input_chars=10)
    with pytest.raises(ValueError, match="max_input_chars"):
        clean_speech("a" * 11, config=tiny_cfg)
    assert clean_speech("a" * 10, config=tiny_cfg) == "A" + "a" * 9


def test_linear_time_redos_resistance_on_50k_pathological_input() -> None:
    pathological = ", , э-э, ыы, " * 3_900 + "сәлем"
    assert len(pathological) >= 50_000
    t0 = time.perf_counter()
    out = clean_speech(pathological)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out == "Сәлем"
    assert elapsed_ms < 500.0  # Generous CI headroom; typically <20ms

    punct_storm = (". , ! , ? , " * 4_200) + "сәлем"
    assert len(punct_storm) >= 50_000
    t1 = time.perf_counter()
    out2 = clean_speech(punct_storm)
    elapsed2_ms = (time.perf_counter() - t1) * 1000.0
    assert out2.endswith("Сәлем")
    assert elapsed2_ms < 500.0


# ---------------------------------------------------------------------------
# Regression tests: NFD input, filler wrappers, Roman numerals, idempotency, dangling commas
# ---------------------------------------------------------------------------


def test_nfd_unicode_combining_marks_normalized_and_stutters_collapsed() -> None:
    # Decomposed NFD 'й' (и + U+0306) and 'ё' (е + U+0308)
    nfd_kk = unicodedata.normalize("NFD", "сөйлеймін сөйлеймін")
    assert clean_speech(nfd_kk) == "Сөйлеймін"

    nfd_ru = unicodedata.normalize("NFD", "мой мой")
    assert clean_speech(nfd_ru) == "Мой"

    nfd_mixed = unicodedata.normalize("NFD", "Э-э, мой мой ёжик ёжик сөйлеймін сөйлеймін.")
    expected = "Мой ёжик сөйлеймін."
    assert clean_speech(nfd_mixed) == expected
    assert clean_speech(expected) == expected


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Self-contained wrappers around removed filler drop both wrappers
        ("Ол «э-э» деді.", "Ол деді."),
        ("Мы (э-э) пошли.", "Мы пошли."),
        # Closing wrappers & punctuation propagate cleanly onto preceding token
        ("Ол «сәлем, э-э!» деді.", "Ол «сәлем!» деді."),
        ("Он сказал (да, э-э)", "Он сказал (да)"),
        ('"hello, um"', '"Hello"'),
        ("Ол «сәлем, э-э» деді.", "Ол «сәлем» деді."),
        # Paired dashes flanking a removed filler collapse to a single dash
        ("— э-э — привет", "— Привет"),
        ("Привет — э-э — пока.", "Привет — пока."),
    ],
)
def test_wrapper_punctuation_quotes_parens_and_dashes(src: str, expected: str) -> None:
    cleaned = clean_speech(src)
    assert cleaned == expected
    assert clean_speech(cleaned) == expected


@pytest.mark.parametrize(
    "preserved",
    [
        # Kazakh Cyrillic Roman numerals, all-caps acronyms/codes, digit-preceded um
        "ІІІ тоқсан басталды.",
        "МММ компаниясы.",
        "Сечение А-А на чертеже.",
        "Размер 5 um и 10 um.",
    ],
)
def test_roman_numerals_allcaps_codes_and_micrometer_unit_preserved(preserved: str) -> None:
    assert clean_speech(preserved) == preserved


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        # Single-pass idempotency on spaced duplicate punctuation
        ("Сәлем ! ! Қалайсың ? ?", "Сәлем! Қалайсың?"),
        ("Привет. , . Как дела?", "Привет. Как дела?"),
        ("Привет . . Как дела?", "Привет. Как дела?"),
        # Line-final dangling comma stripped & URL commas preserved untouched
        ("Мен келдім, э-э,", "Мен келдім"),
        ("https://unbatch.dev/a,b test", "https://unbatch.dev/a,b test"),
    ],
)
def test_spaced_duplicate_punct_idempotency_line_final_comma_and_url_commas(
    src: str,
    expected: str,
) -> None:
    once = clean_speech(src)
    assert once == expected
    assert clean_speech(once) == expected
