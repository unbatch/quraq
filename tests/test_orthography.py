"""Tests for Quraq Orthography Canon B, Dual-Mode ITN, and TTS Pronunciation Front-End."""

from __future__ import annotations

import unicodedata

import pytest

from quraq.orthography import (
    KAZAKH_SPECIFIC_CHARS,
    MAP_VERSION,
    PRONUNCIATION_ENTRIES,
    canonicalize_stem,
    clean_unicode_and_typography,
    detect_harmony_class,
    has_valid_kz_suffix_hyphen,
    is_assimilated_cyrillic,
    match_cyrillic_hybrid,
    normalize_for_eval,
    normalize_text,
    split_morpheme_tokens,
    to_cyrillic_phonetic,
    tts_pronunciation_frontend,
)


def test_pronunciation_map_version_and_coverage() -> None:
    assert MAP_VERSION == "0.1.0"
    assert len(PRONUNCIATION_ENTRIES) >= 50
    for term in (
        "Kubernetes",
        "TikTok",
        "Instagram",
        "Telegram",
        "YouTube",
        "WhatsApp",
        "ChatGPT",
        "Python",
        "Docker",
        "API",
        "SDK",
        "SQL",
        "KPI",
        "SLA",
        "VPN",
        "CEO",
        "CTO",
        "PR",
        "Pull Request",
        "deploy",
        "rollback",
        "merge",
        "commit",
        "timeout",
        "frontend",
        "backend",
        "deadline",
        "meeting",
        "startup",
        "podcast",
        "content",
        "stories",
        "trend",
        "brand",
        "marketing",
        "compliance",
        "onboarding",
        "fintech",
        "cashback",
        "AWS",
        "IP",
        "SEO",
        "CLI",
        "CI",
        "CD",
    ):
        assert canonicalize_stem(term) == term
    # SEO is distinct from CEO
    assert canonicalize_stem("сео") == "SEO"
    assert canonicalize_stem("сио") == "CEO"


def test_canonicalize_stem_bidirectional_and_inflected_variants() -> None:
    assert canonicalize_stem("tiktok") == "TikTok"
    assert canonicalize_stem("тикток") == "TikTok"
    assert canonicalize_stem("тиктог") == "TikTok"
    assert canonicalize_stem("ТикТог") == "TikTok"
    assert canonicalize_stem("кубернетес") == "Kubernetes"
    assert canonicalize_stem("кубернетис") == "Kubernetes"
    assert canonicalize_stem("эй-пи-ай") == "API"
    assert canonicalize_stem("апи") == "API"
    assert canonicalize_stem("средс") == "Threads"
    assert canonicalize_stem("чатгпт") == "ChatGPT"
    assert canonicalize_stem("пул риквест") == "Pull Request"
    assert canonicalize_stem("неизвестное") is None
    assert canonicalize_stem("   ") is None


def test_match_cyrillic_hybrid_and_assimilated_exclusions() -> None:
    assert match_cyrillic_hybrid("ТикТогында") == ("TikTok", "ында")
    assert match_cyrillic_hybrid("ТикТокта") == ("TikTok", "та")
    assert match_cyrillic_hybrid("инстаграмда") == ("Instagram", "да")
    assert match_cyrillic_hybrid("кубернетесте") == ("Kubernetes", "те")
    assert match_cyrillic_hybrid("чатджипитидан") == ("ChatGPT", "дан")
    assert match_cyrillic_hybrid("Тредсте") == ("Threads", "те")
    assert match_cyrillic_hybrid("фейсбукта") == ("Facebook", "та")

    # Established Cyrillic borrowings must NEVER be treated as EN hybrids.
    for word in ("проблеманы", "магазинге", "звондайсың", "менеджермен", "офисте", "шоуында"):
        assert is_assimilated_cyrillic(word)
        assert match_cyrillic_hybrid(word) is None


def test_to_cyrillic_phonetic_mapped_and_g2p_fallback() -> None:
    # Mapped entries
    assert to_cyrillic_phonetic("Kubernetes") == "кубернетис"
    assert to_cyrillic_phonetic("API") == "эйпиай"
    assert to_cyrillic_phonetic("Pull Request") == "пул риквест"
    assert to_cyrillic_phonetic("rollback") == "роллбэк"

    # Unmapped Latin words: deterministic G2P digraph/trigraph rules (NOT naive char-by-char)
    assert to_cyrillic_phonetic("shift") == "шифт"
    assert to_cyrillic_phonetic("phone") == "фон"
    assert to_cyrillic_phonetic("sleep") == "слип"
    assert to_cyrillic_phonetic("motion") == "мошн"
    assert to_cyrillic_phonetic("node") == "нод"
    assert to_cyrillic_phonetic("DNS") == "диэнэс"
    assert to_cyrillic_phonetic("SSH") == "эсэсэйч"
    # Doubled 'gg' is hard 'г' (not 'дж')
    assert to_cyrillic_phonetic("logger") == "логер"
    assert to_cyrillic_phonetic("trigger") == "тригер"
    assert to_cyrillic_phonetic("debugger") == "дебугер"


def test_tts_pronunciation_frontend_removes_hybrid_hyphens_and_preserves_kk() -> None:
    src = "Kubernetes-те pod құлап қалды, API-дан timeout келді."
    tts = tts_pronunciation_frontend(src)
    assert tts == "кубернетисте под құлап қалды, эйпиайдан таймаут келді."
    assert "-" not in tts

    src_mw = "Pull Request-ті merge-леп жіберші, TikTok-та тренд болды!"
    assert (
        tts_pronunciation_frontend(src_mw)
        == "пул риквестті мерджлеп жіберші, тиктокта тренд болды!"
    )

    assert tts_pronunciation_frontend("mostы көрдім") == "мосты көрдім"
    assert tts_pronunciation_frontend("") == ""

    # Digit/alphanumeric hybrids, glued multi-word phrases, and non-affix compounds
    assert tts_pronunciation_frontend("5G-желі істеп тұр") == "5джи желі істеп тұр"
    assert tts_pronunciation_frontend("GPT-4-те жауап берді") == "джипити 4те жауап берді"
    assert tts_pronunciation_frontend("HTTP2 және GPT4") == "эйчтитипи2 және джипити4"
    assert tts_pronunciation_frontend("Pull Requestті тексердік") == "пул риквестті тексердік"
    assert tts_pronunciation_frontend("IT-маман келді") == "айти маман келді"
    assert tts_pronunciation_frontend("Wi-Fi-роутер өшіп қалды") == "ви фи роутер өшіп қалды"


def test_kazakh_nine_specific_letters_preserved_everywhere() -> None:
    sample = "Әже Ғарыш Қала ҢӨҰҮҺІ — әдемі ғимарат қалаң өте ұзақ үлкен һәкім іні"
    for ch in KAZAKH_SPECIFIC_CHARS:
        assert ch in sample

    assert all(ch in clean_unicode_and_typography(sample) for ch in KAZAKH_SPECIFIC_CHARS)
    assert all(ch in normalize_text(sample, mode="mixed") for ch in KAZAKH_SPECIFIC_CHARS)
    assert all(ch in normalize_text(sample, mode="cyrillic") for ch in KAZAKH_SPECIFIC_CHARS)
    assert all(ch in tts_pronunciation_frontend(sample) for ch in KAZAKH_SPECIFIC_CHARS)

    # Kazakh vowel corruption must stay strictly distinct in BOTH eval modes!
    assert normalize_for_eval("Бізде", script_agnostic=False) != normalize_for_eval(
        "Бизде", script_agnostic=False
    )
    assert normalize_for_eval("Бізде", script_agnostic=True) != normalize_for_eval(
        "Бизде", script_agnostic=True
    )


def test_unicode_nfc_zero_width_and_typography_normalization() -> None:
    decomposed = unicodedata.normalize("NFD", "Қазақстан йё")
    messy = f"\ufeff«Tik\u200bTok\u2013та»  —  {decomposed}\u00ad   ‘deploy\u2014лап’"
    cleaned = clean_unicode_and_typography(messy)
    assert unicodedata.is_normalized("NFC", cleaned)
    assert "\u200b" not in cleaned
    assert "\ufeff" not in cleaned
    assert "\u00ad" not in cleaned
    assert '"TikTok-та"' in cleaned
    assert " — " in cleaned
    assert "'deploy-лап'" in cleaned


def test_normalize_text_canon_b_mixed_mode() -> None:
    # Glued Latin+Cyrillic hybrid gets Canon B hyphen
    assert normalize_text("mostы көрдің бе?", mode="mixed") == "most-ы көрдің бе?"
    assert normalize_text("TikTokта видео бар", mode="mixed") == "TikTok-та видео бар"

    # Cyrillic-rendered EN hybrids promoted to Canon B Latin+hyphen
    assert normalize_text("ТикТогында көрдім", mode="mixed") == "TikTok-ында көрдім"
    assert (
        normalize_text("кубернетесте проблеманы шешіп, магазинге бардық", mode="mixed")
        == "Kubernetes-те проблеманы шешіп, магазинге бардық"
    )
    assert (
        normalize_text("Қазір звондайсың, сосын пул риквест-ті мердж-леп жіберші", mode="mixed")
        == "Қазір звондайсың, сосын Pull Request-ті merge-леп жіберші"
    )

    # Homograph protection: KK/RU words MUST NOT be corrupted into Latin!
    assert normalize_text("под контролем, кешке кездесеміз", mode="mixed") == (
        "под контролем, кешке кездесеміз"
    )
    assert normalize_text("она слала письма", mode="mixed") == "она слала письма"
    assert normalize_text("Алматыда митингке шықты", mode="mixed") == "Алматыда митингке шықты"
    assert normalize_text("кэшпен төледім", mode="mixed") == "кэшпен төледім"
    assert normalize_text("сиквел фильма", mode="mixed") == "сиквел фильма"
    assert normalize_text("сео маман", mode="mixed") == "SEO маман"
    assert normalize_text("много телеграмм, питон, пиар, Кафка, сиди дома", mode="mixed") == (
        "много телеграмм, питон, пиар, Кафка, сиди дома"
    )

    # Single-char Latin homoglyph glitches must NOT get spurious hyphens!
    assert normalize_text("oфис Tелефон cәлем", mode="mixed") == "oфис Tелефон cәлем"


def test_normalize_text_dual_mode_cyrillic_and_options() -> None:
    src = "Kubernetes-те pod құлап қалды, API-дан timeout келді!"
    assert (
        normalize_text(src, mode="cyrillic")
        == "Кубернетисте под құлап қалды, Эйпиайдан таймаут келді!"
    )
    # Non-affix hyphenated compounds retain their hyphen in cyrillic mode
    assert normalize_text("IT-маман Pull Request-шаблон жасады", mode="cyrillic") == (
        "Айти-маман Пул риквест-шаблон жасады"
    )
    assert (
        normalize_text(src, mode="cyrillic", preserve_case=False, preserve_punctuation=False)
        == "кубернетисте под құлап қалды эйпиайдан таймаут келді"
    )
    assert (
        normalize_text(src, mode="mixed", preserve_case=False, preserve_punctuation=False)
        == "kubernetes-те pod құлап қалды api-дан timeout келді"
    )

    with pytest.raises(ValueError, match="Unsupported normalization mode"):
        normalize_text("hello", mode="latin")  # type: ignore[arg-type]


def test_vowel_harmony_and_kz_suffix_hyphen_validation() -> None:
    assert detect_harmony_class("TikTok") == "back"
    assert detect_harmony_class("Kubernetes") == "front"
    assert detect_harmony_class("deploy") == "back"
    assert detect_harmony_class("merge") == "front"
    assert detect_harmony_class("қазақ") == "back"
    assert detect_harmony_class("мектеп") == "front"
    assert detect_harmony_class("12345") == "unknown"
    # Kazakh infinitive '-у' verbs, loanwords with 'ю', and back 'YouTube'/'timeout'
    assert detect_harmony_class("келу") == "front"
    assert detect_harmony_class("білу") == "front"
    assert detect_harmony_class("сөйлеу") == "front"
    assert detect_harmony_class("су") == "back"
    assert detect_harmony_class("YouTube") == "back"
    assert detect_harmony_class("timeout") == "back"
    assert detect_harmony_class("ревью") == "front"
    assert detect_harmony_class("меню") == "front"
    assert detect_harmony_class("CPU") == "front"
    assert detect_harmony_class("ChatGPT") == "front"

    assert has_valid_kz_suffix_hyphen("TikTok-та")
    assert has_valid_kz_suffix_hyphen("TikTok-та", check_harmony=True)
    assert has_valid_kz_suffix_hyphen("TikTok-те", check_harmony=False)
    assert not has_valid_kz_suffix_hyphen("TikTok-те", check_harmony=True)

    assert has_valid_kz_suffix_hyphen("Kubernetes-те", check_harmony=True)
    assert not has_valid_kz_suffix_hyphen("Kubernetes-та", check_harmony=True)
    assert has_valid_kz_suffix_hyphen("API-дан", check_harmony=True)
    assert has_valid_kz_suffix_hyphen("deploy-лап", check_harmony=True)
    assert has_valid_kz_suffix_hyphen("ChatGPT-ден", check_harmony=True)
    assert has_valid_kz_suffix_hyphen("Pull Request-ті", check_harmony=True)
    assert not has_valid_kz_suffix_hyphen("Pull Request-та", check_harmony=True)
    assert has_valid_kz_suffix_hyphen("most-ы")

    assert not has_valid_kz_suffix_hyphen("mostы")
    assert not has_valid_kz_suffix_hyphen("ТикТокта")
    assert not has_valid_kz_suffix_hyphen("TikTok-xyz")


def test_eval_normalization_strict_vs_script_agnostic_and_ms_split() -> None:
    # Strict mode distinguishes hyphenation and script
    strict_a = normalize_for_eval("TikTok-та", script_agnostic=False)
    strict_b = normalize_for_eval("TikTok та", script_agnostic=False)
    strict_c = normalize_for_eval("ТикТокта", script_agnostic=False)
    assert strict_a == ["tiktok-та"]
    assert strict_b == ["tiktok", "та"]
    assert strict_c == ["тиктокта"]
    assert strict_a != strict_b != strict_c

    # Script-agnostic unifies all three via pronunciation_map + suffix merging
    sa_a = normalize_for_eval("TikTok-та", script_agnostic=True)
    sa_b = normalize_for_eval("TikTok та", script_agnostic=True)
    sa_c = normalize_for_eval("ТикТокта", script_agnostic=True)
    assert sa_a == sa_b == sa_c == ["тиктокта"]

    assert normalize_for_eval("ТикТогында", script_agnostic=True) == normalize_for_eval(
        "TikTok-ында", script_agnostic=True
    )
    assert normalize_for_eval("Kubernetes-те", script_agnostic=True) == normalize_for_eval(
        "кубернетесте", script_agnostic=True
    )
    assert normalize_for_eval("API-дан", script_agnostic=True) == normalize_for_eval(
        "апидан", script_agnostic=True
    )
    assert normalize_for_eval("Pull Request-ті", script_agnostic=True) == normalize_for_eval(
        "пул риквестті", script_agnostic=True
    )
    # Out-of-lexicon phonetic fallback equivalence
    assert normalize_for_eval("shift-те", script_agnostic=True) == normalize_for_eval(
        "шифтте", script_agnostic=True
    )

    # Script-agnostic homograph safety: Russian "под те"/"подле"/"подмен" never corrupted,
    # while standalone "pod" == "под" remains equivalent.
    assert normalize_for_eval("под те условия", script_agnostic=True) == ["под", "те", "условия"]
    assert normalize_for_eval("подле подмен", script_agnostic=True) == ["подле", "подмен"]
    assert normalize_for_eval("pod", script_agnostic=True) == normalize_for_eval(
        "под", script_agnostic=True
    )

    # Morpheme-Split WER tokenization
    assert split_morpheme_tokens("TikTok-та pod құлап қалды!") == [
        "tiktok",
        "та",
        "pod",
        "құлап",
        "қалды",
    ]
    assert split_morpheme_tokens("ТикТокта pod", script_agnostic=True) == [
        "тикток",
        "та",
        "под",
    ]
    ms_sa = split_morpheme_tokens(
        "эй-пи-ай-дан Pull Request-ті подле подмен под те",
        script_agnostic=True,
    )
    assert ms_sa == ["эйпиай", "дан", "пул", "риквест", "ті", "подле", "подмен", "под", "те"]
    assert all(" " not in tok for tok in ms_sa)


def test_normalize_text_preserves_ambiguous_english_words_and_pure_en_phrases() -> None:
    # Regression: English pronoun "it" / "It" must not become "IT".
    sentence = "While no one knows for certain who wrote it, it is known. It matters."
    assert normalize_text(sentence, mode="mixed") == sentence

    # All 13 ambiguous English lexical words keep natural casing when standalone pure-Latin.
    en_prose = (
        "He wiped it with a rag, heard a whisper, saw it zoom, felt the slack, "
        "pulled threads, had a notion, and spotted a python. "
        "She sent a telegram yesterday. Add 500 ml of water and wait 1 hr. "
        "The android waited. The docker lifted cargo."
    )
    assert normalize_text(en_prose, mode="mixed") == en_prose

    # Explicit uppercase/Title Case in English prose is preserved.
    explicit_case = (
        "IT, RAG, Whisper, Zoom, Slack, Threads, Notion, Python, "
        "Telegram, ML, HR, Android, and Docker."
    )
    assert normalize_text(explicit_case, mode="mixed") == explicit_case

    # Pure English multi-word phrases keep input casing when there is no Cyrillic or suffix.
    en_phrases = "We study machine learning, do code review, and open a pull request."
    assert normalize_text(en_phrases, mode="mixed") == en_phrases
    assert (
        normalize_text("Machine learning and Code review help.", mode="mixed")
        == "Machine learning and Code review help."
    )

    # Pure English with unambiguous acronyms/brands still canonicalizes normally.
    assert (
        normalize_text(
            "Build an api for kubernetes on github using ai, gpu, and tiktok.",
            mode="mixed",
        )
        == "Build an API for Kubernetes on GitHub using AI, GPU, and TikTok."
    )

    # Mixed KK/RU/EN sentences: English "it" stays lowercase while IT/hybrids/Cyrillic promote.
    assert normalize_text("I like it, өте жақсы", mode="mixed") == "I like it, өте жақсы"
    assert (
        normalize_text(
            "IT, IT-да, it-да, itда, айти, айти-да, ай-ти, зум, пайтон, zoom-да, "
            "python-да, rag-пен, whisper-да, slack-те, threads-те, notion-да, "
            "telegram-да, docker-де, android-та, ml-де, hr-мен, телеграм, докер, "
            "андроид, эмэл, эйчар",
            mode="mixed",
        )
        == "IT, IT-да, IT-да, IT-да, IT, IT-да, IT, Zoom, Python, Zoom-да, "
        "Python-да, RAG-пен, Whisper-да, Slack-те, Threads-те, Notion-да, "
        "Telegram-да, Docker-де, Android-та, ML-де, HR-мен, Telegram, Docker, "
        "Android, ML, HR"
    )
    # Non-affix Cyrillic compound "айти-маман" remains unchanged in existing branch 4;
    # non-promotable variants "питон" and "телеграмм" remain Cyrillic.
    assert (
        normalize_text("айти-маман, питон және телеграмм", mode="mixed")
        == "айти-маман, питон және телеграмм"
    )
    # Multi-word phrases still canonicalize when suffixed or inside Cyrillic code-switching.
    assert normalize_text("pull request-ті", mode="mixed") == "Pull Request-ті"
    assert normalize_text("pull requestті", mode="mixed") == "Pull Request-ті"
    assert (
        normalize_text("Бүгін machine learning пен code review болады", mode="mixed")
        == "Бүгін Machine Learning пен Code Review болады"
    )
    # Unambiguous acronyms/brands still canonicalize in mixed utterances.
    assert (
        normalize_text(
            "Бізге api, gpu, kubernetes, github, ai және tiktok керек.",
            mode="mixed",
        )
        == "Бізге API, GPU, Kubernetes, GitHub, AI және TikTok керек."
    )

    # Punctuation-wrapped ambiguous tokens still keep natural casing.
    assert normalize_text('(it), "It", it.', mode="mixed") == '(it), "It", it.'

    # Detached suffix merge in script-agnostic eval still works without affecting pure English.
    assert normalize_for_eval("IT та", script_agnostic=True) == ["айтита"]
    assert normalize_for_eval("IT-та", script_agnostic=True) == ["айтита"]
    assert normalize_for_eval("айтита", script_agnostic=True) == ["айтита"]
    assert normalize_for_eval("it is good", script_agnostic=False) == ["it", "is", "good"]
    assert normalize_for_eval("it is good", script_agnostic=True) == ["айти", "ис", "гуд"]

    # cyrillic mode remains unaffected.
    assert normalize_text("It works", mode="cyrillic") == "Айти воркс"
    assert normalize_text("machine learning", mode="cyrillic") == "машин лернинг"

    # preserve_case=False lowercases everything cleanly.
    mixed_all = (
        "While It wrote IT, Zoom, RAG, API, Kubernetes, GitHub, AI, "
        "Machine Learning, Pull Request-ті, zoom-да"
    )
    assert (
        normalize_text(mixed_all, mode="mixed", preserve_case=False)
        == "while it wrote it, zoom, rag, api, kubernetes, github, ai, "
        "machine learning, pull request-ті, zoom-да"
    )
