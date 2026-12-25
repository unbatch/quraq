"""Versioned bidirectional pronunciation and equivalence map for Quraq.

Maps canonical Latin English/IT/brand/product stems (Quraq Canon B) to accepted
Cyrillic spelling and phonetic variants (including stem alternations before
Kazakh vowel-initial suffixes such as ``ТикТогында`` -> ``TikTok``), and
provides a deterministic phonetic fallback plus the TTS Pronunciation Front-End.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MAP_VERSION: str = "0.1.0"


@dataclass(frozen=True, slots=True)
class PronunciationEntry:
    """Single canonical Latin entry with TTS form and accepted Cyrillic variants.

    ``promote_cyrillic`` controls whether standalone/affixed Cyrillic occurrences
    are promoted to Latin in Canon B ``mixed`` mode. Entries whose Cyrillic form
    collides with a high-frequency Russian/Kazakh homograph (e.g. ``pod`` vs
    Russian preposition ``под``, ``meeting`` vs ``митинг`` "rally", ``cache`` vs
    ``кэш`` "cash") set ``promote_cyrillic=False`` while still supporting
    Latin-to-Cyrillic TTS conversion and standalone script-agnostic evaluation.

    ``non_promotable_variants`` lists specific ambiguous Cyrillic variants of an
    otherwise promotable entry (e.g. ``сла`` for ``SLA``, ``сиквел`` for ``SQL``,
    ``питон`` for ``Python``, ``телеграмм`` for ``Telegram``) that remain valid
    for standalone script-agnostic equivalence but are never promoted to Latin
    or matched as Cyrillic hybrid stems.
    """

    canonical: str
    tts_pronunciation: str
    cyrillic_variants: tuple[str, ...]
    promote_cyrillic: bool = True
    non_promotable_variants: tuple[str, ...] = ()


# Canonical Latin EN/IT/brand/business stems -> primary TTS Cyrillic pronunciation
# and accepted Cyrillic orthographic/phonetic variants (lowercase).
# Variants include stem alternations (e.g. к->г, п->б) that occur before
# vowel-initial Kazakh suffixes (e.g. "ТикТогында", "фейсбугында", "ютубында").
PRONUNCIATION_ENTRIES: tuple[PronunciationEntry, ...] = (
    # --- Brands, platforms, tools ---
    PronunciationEntry("Kubernetes", "кубернетис", ("кубернетис", "кубернетес", "кубер")),
    PronunciationEntry("TikTok", "тикток", ("тикток", "тиктог", "тик-ток")),
    PronunciationEntry("Instagram", "инстаграм", ("инстаграм", "инстаграмм", "инста")),
    PronunciationEntry(
        "Telegram",
        "телеграм",
        ("телеграм", "телеграмм"),
        non_promotable_variants=("телеграмм",),
    ),
    PronunciationEntry("YouTube", "ютуб", ("ютуб", "ютюб", "ютуп")),
    PronunciationEntry("WhatsApp", "ватсап", ("ватсап", "уатсап", "вотсап", "ватсапп", "ватсаб")),
    PronunciationEntry(
        "ChatGPT",
        "чатджипити",
        ("чатджипити", "чатгпт", "чат-джипити", "чат-гпт", "чатжипити"),
    ),
    PronunciationEntry(
        "Python",
        "пайтон",
        ("пайтон", "питон"),
        non_promotable_variants=("питон",),
    ),
    PronunciationEntry("Docker", "докер", ("докер", "доккер")),
    PronunciationEntry("GitHub", "гитхаб", ("гитхаб", "гитхап", "гит-хаб")),
    PronunciationEntry("GitLab", "гитлаб", ("гитлаб", "гитлап", "гит-лаб")),
    PronunciationEntry("Facebook", "фейсбук", ("фейсбук", "фейсбуг", "фэйсбук")),
    PronunciationEntry("Threads", "тредс", ("тредс", "средс", "трэдс")),
    PronunciationEntry("LinkedIn", "линкедин", ("линкедин", "линкдин", "линкедын")),
    PronunciationEntry("Slack", "слэк", ("слэк", "слак", "слэг")),
    PronunciationEntry("Zoom", "зум", ("зум",)),
    PronunciationEntry("Notion", "ноушн", ("ноушн", "ношн")),
    PronunciationEntry("Figma", "фигма", ("фигма",)),
    PronunciationEntry("Jira", "джира", ("джира",)),
    PronunciationEntry("JavaScript", "джаваскрипт", ("джаваскрипт", "яваскрипт")),
    PronunciationEntry("TypeScript", "тайпскрипт", ("тайпскрипт",)),
    PronunciationEntry("PostgreSQL", "постгрес", ("постгрес", "постгрескюэль", "постгре")),
    PronunciationEntry("Redis", "редис", ("редис", "рэдис"), promote_cyrillic=False),
    PronunciationEntry("Kafka", "кафка", ("кафка",), promote_cyrillic=False),
    PronunciationEntry("Linux", "линукс", ("линукс",)),
    PronunciationEntry("Android", "андроид", ("андроид",)),
    PronunciationEntry("iOS", "айос", ("айос", "айоэс")),
    PronunciationEntry("OpenAI", "оупэнай", ("оупэнай", "опенай", "оупенай")),
    PronunciationEntry("Whisper", "виспер", ("виспер", "уиспер")),
    # --- Acronyms & abbreviations ---
    PronunciationEntry("API", "эйпиай", ("эйпиай", "эй-пи-ай", "апи", "эпиай")),
    PronunciationEntry(
        "SDK",
        "эсдикей",
        ("эсдикей", "эс-ди-кей", "сдк"),
        non_promotable_variants=("сдк",),
    ),
    PronunciationEntry(
        "SQL",
        "эскюэль",
        ("эскюэль", "сиквел", "эс-кю-эль", "скл"),
        non_promotable_variants=("сиквел", "скл"),
    ),
    PronunciationEntry(
        "KPI",
        "кейпиай",
        ("кейпиай", "кей-пи-ай", "кпи", "кипиай"),
        non_promotable_variants=("кпи",),
    ),
    PronunciationEntry(
        "SLA",
        "эсэлэй",
        ("эсэлэй", "эс-эл-эй", "сла"),
        non_promotable_variants=("сла",),
    ),
    PronunciationEntry("VPN", "випиэн", ("випиэн", "ви-пи-эн", "впн", "випиен")),
    PronunciationEntry(
        "CEO",
        "сио",
        ("сио", "си-и-о", "сиио"),
        non_promotable_variants=("сио",),
    ),
    PronunciationEntry("SEO", "сео", ("сео", "эс-и-о", "эсио")),
    PronunciationEntry("CTO", "ситио", ("ситио", "си-ти-о")),
    PronunciationEntry("CFO", "сиэфо", ("сиэфо", "си-эф-о")),
    PronunciationEntry("PR", "пиар", ("пиар", "пи-ар"), promote_cyrillic=False),
    PronunciationEntry("IT", "айти", ("айти", "ай-ти")),
    PronunciationEntry("IP", "айпи", ("айпи", "ай-пи")),
    PronunciationEntry(
        "AWS",
        "эйдаблюэс",
        ("эйдаблюэс", "эй-даблю-эс", "авс"),
        non_promotable_variants=("авс",),
    ),
    PronunciationEntry("CLI", "сиэлай", ("сиэлай", "си-эл-ай")),
    PronunciationEntry("CI", "сиай", ("сиай", "си-ай")),
    PronunciationEntry("CD", "сиди", ("сиди", "си-ди"), promote_cyrillic=False),
    PronunciationEntry(
        "AI",
        "эйай",
        ("эйай", "эй-ай", "айай"),
        non_promotable_variants=("айай",),
    ),
    PronunciationEntry("ML", "эмэл", ("эмэл", "эм-эл")),
    PronunciationEntry("LLM", "элэлэм", ("элэлэм", "эл-эл-эм")),
    PronunciationEntry("RAG", "раг", ("раг", "рэг"), promote_cyrillic=False),
    PronunciationEntry("STT", "эстити", ("эстити", "эс-ти-ти")),
    PronunciationEntry("TTS", "титиэс", ("титиэс", "ти-ти-эс")),
    PronunciationEntry("UI", "юай", ("юай", "ю-ай")),
    PronunciationEntry("UX", "юикс", ("юикс", "ю-икс", "юэкс")),
    PronunciationEntry("QA", "кьюэй", ("кьюэй", "кью-эй")),
    PronunciationEntry("HR", "эйчар", ("эйчар", "эйч-ар")),
    PronunciationEntry(
        "SMS",
        "эсэмэс",
        ("эсэмэс", "смс"),
        non_promotable_variants=("смс",),
    ),
    PronunciationEntry("MVP", "эмвипи", ("эмвипи", "эм-ви-пи")),
    PronunciationEntry("ROI", "роуай", ("роуай", "рой"), promote_cyrillic=False),
    PronunciationEntry("SaaS", "саас", ("саас",)),
    PronunciationEntry("B2B", "битуби", ("битуби", "би-ту-би")),
    PronunciationEntry("B2C", "битуси", ("битуси", "би-ту-си")),
    PronunciationEntry(
        "GPU",
        "джипию",
        ("джипию", "гпу"),
        non_promotable_variants=("гпу",),
    ),
    PronunciationEntry(
        "CPU",
        "сипию",
        ("сипию", "цпу"),
        non_promotable_variants=("цпу",),
    ),
    PronunciationEntry(
        "JSON",
        "джейсон",
        ("джейсон", "жсон"),
        non_promotable_variants=("жсон",),
    ),
    # --- Multi-word IT/product terms ---
    PronunciationEntry(
        "Pull Request", "пул риквест", ("пул риквест", "пулл риквест", "пулриквест")
    ),
    PronunciationEntry("Code Review", "код ревью", ("код ревью", "кодревью")),
    PronunciationEntry("Machine Learning", "машин лернинг", ("машин лернинг",)),
    # --- Engineering, DevOps & Software ---
    PronunciationEntry("deploy", "деплой", ("деплой", "диплой")),
    PronunciationEntry("rollback", "роллбэк", ("роллбэк", "ролбэк", "ролбек", "роллбек")),
    PronunciationEntry("merge", "мердж", ("мердж", "мёрдж", "мерж")),
    PronunciationEntry("commit", "коммит", ("коммит", "комит")),
    PronunciationEntry("timeout", "таймаут", ("таймаут", "тайм-аут")),
    PronunciationEntry("frontend", "фронтенд", ("фронтенд", "фронтэнд")),
    PronunciationEntry("backend", "бэкенд", ("бэкенд", "бекенд", "бэкэнд")),
    PronunciationEntry("devops", "девопс", ("девопс", "дэвопс")),
    PronunciationEntry("pipeline", "пайплайн", ("пайплайн",)),
    PronunciationEntry("pod", "под", ("под",), promote_cyrillic=False),
    PronunciationEntry("cluster", "кластер", ("кластер",)),
    PronunciationEntry("webhook", "вебхук", ("вебхук", "вебхуг")),
    PronunciationEntry("endpoint", "эндпоинт", ("эндпоинт", "эндпойнт")),
    PronunciationEntry("cache", "кэш", ("кэш",), promote_cyrillic=False),
    PronunciationEntry("debug", "дебаг", ("дебаг", "дибаг")),
    PronunciationEntry("refactor", "рефактор", ("рефактор",)),
    PronunciationEntry("release", "релиз", ("релиз",)),
    PronunciationEntry("sprint", "спринт", ("спринт",)),
    PronunciationEntry("backlog", "бэклог", ("бэклог", "беклог")),
    PronunciationEntry("hotfix", "хотфикс", ("хотфикс",)),
    PronunciationEntry("branch", "бранч", ("бранч", "брэнч")),
    PronunciationEntry("prompt", "промпт", ("промпт", "промт")),
    # --- Business, product, fintech & digital media ---
    PronunciationEntry("deadline", "дедлайн", ("дедлайн", "дэдлайн")),
    PronunciationEntry("meeting", "митинг", ("митинг",), promote_cyrillic=False),
    PronunciationEntry("startup", "стартап", ("стартап", "стартаб")),
    PronunciationEntry("podcast", "подкаст", ("подкаст",)),
    PronunciationEntry("content", "контент", ("контент",)),
    PronunciationEntry("stories", "сторис", ("сторис", "сториз")),
    PronunciationEntry("trend", "тренд", ("тренд", "трэнд")),
    PronunciationEntry("brand", "бренд", ("бренд", "брэнд")),
    PronunciationEntry("marketing", "маркетинг", ("маркетинг",)),
    PronunciationEntry("compliance", "комплаенс", ("комплаенс", "комплайенс")),
    PronunciationEntry("onboarding", "онбординг", ("онбординг",)),
    PronunciationEntry("fintech", "финтех", ("финтех",)),
    PronunciationEntry("cashback", "кэшбэк", ("кэшбэк", "кешбек", "кэшбек", "кешбэк")),
    PronunciationEntry("feedback", "фидбэк", ("фидбэк", "фидбек", "фидбэг")),
    PronunciationEntry("roadmap", "роудмэп", ("роудмэп", "родмап", "роудмап")),
    PronunciationEntry("benchmark", "бенчмарк", ("бенчмарк", "бэнчмарк")),
    PronunciationEntry("dashboard", "дашборд", ("дашборд", "дэшборд")),
    PronunciationEntry("pitch", "питч", ("питч",)),
    PronunciationEntry("target", "таргет", ("таргет",)),
    PronunciationEntry("traffic", "трафик", ("трафик", "траффик")),
    PronunciationEntry("stream", "стрим", ("стрим",)),
    PronunciationEntry("update", "апдейт", ("апдейт", "апдэйт")),
    PronunciationEntry("support", "саппорт", ("саппорт", "сапорт")),
    PronunciationEntry("checkout", "чекаут", ("чекаут",)),
    PronunciationEntry("streaming", "стриминг", ("стриминг",)),
)

# Established Cyrillic borrowings in KK/RU speech that MUST stay in Cyrillic
# in Canon B mixed-script mode (disjoint from promotable PRONUNCIATION_ENTRIES).
ASSIMILATED_CYRILLIC_LEXICON: frozenset[str] = frozenset(
    {
        "проблема",
        "магазин",
        "менеджер",
        "офис",
        "бизнес",
        "ситуация",
        "звонда",
        "компьютер",
        "интернет",
        "телефон",
        "проект",
        "программа",
        "система",
        "компания",
        "клиент",
        "сервис",
        "банк",
        "кредит",
        "карта",
        "документ",
        "контракт",
        "бюджет",
        "результат",
        "формат",
        "процесс",
        "вариант",
        "момент",
        "статус",
        "режим",
        "лимит",
        "баланс",
        "тариф",
        "пакет",
        "шоу",
        "кринж",
        "кейс",
        "стендап",
        "триггер",
        "блогер",
        "информация",
        "организация",
        "операция",
        "позиция",
        "комиссия",
        "директор",
        "инженер",
        "администратор",
    }
)

# Lookup indexes built once at import time.
CANONICAL_LATIN_MAP: dict[str, PronunciationEntry] = {
    entry.canonical.lower(): entry for entry in PRONUNCIATION_ENTRIES
}

# Full Cyrillic-variant -> canonical Latin index (includes all entries for eval equivalence).
CYRILLIC_TO_CANONICAL: dict[str, str] = {}
# Safe promotion index for Canon B mixed-script text normalization (excludes homographs).
PROMOTABLE_CYRILLIC_TO_CANONICAL: dict[str, str] = {}
for _entry in PRONUNCIATION_ENTRIES:
    _blocked = frozenset(v.lower() for v in _entry.non_promotable_variants)
    for _variant in _entry.cyrillic_variants:
        _v = _variant.lower()
        CYRILLIC_TO_CANONICAL.setdefault(_v, _entry.canonical)
        if _entry.promote_cyrillic and _v not in _blocked:
            PROMOTABLE_CYRILLIC_TO_CANONICAL.setdefault(_v, _entry.canonical)

# Multi-word canonical entries sorted longest-first for safe regex replacement.
MULTI_WORD_ENTRIES: tuple[PronunciationEntry, ...] = tuple(
    sorted(
        (e for e in PRONUNCIATION_ENTRIES if " " in e.canonical),
        key=lambda e: len(e.canonical),
        reverse=True,
    )
)

# Common Kazakh (and select Russian) inflectional/derivational suffixes attached
# to borrowed stems. Ordered longest-first for deterministic suffix stripping.
KAZAKH_AFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            # Verbal / participial / compound
            "лаймыз",
            "лейміз",
            "лайсың",
            "лейсің",
            "лайды",
            "лейді",
            "ланған",
            "ленген",
            "лаған",
            "леген",
            "лап",
            "леп",
            "лау",
            "леу",
            "ла",
            "ле",
            # Plural + case
            "лардан",
            "лерден",
            "дардан",
            "дерден",
            "тардан",
            "терден",
            "лардың",
            "лердің",
            "дардың",
            "дердің",
            "тардың",
            "тердің",
            "ларға",
            "лерге",
            "дарға",
            "дерге",
            "тарға",
            "терге",
            "ларда",
            "лерде",
            "дарда",
            "дерде",
            "тарда",
            "терде",
            "ларды",
            "лерді",
            "дарды",
            "дерді",
            "тарды",
            "терді",
            "лармен",
            "лермен",
            "дармен",
            "дермен",
            "тармен",
            "термен",
            # Possessive + case / locative-attributive
            "ындағы",
            "індегі",
            "ымызда",
            "імізде",
            "ыңызда",
            "іңізде",
            "ында",
            "інде",
            "ынан",
            "інен",
            "ымен",
            "імен",
            "ымда",
            "імде",
            "ыңда",
            "іңде",
            "дағы",
            "дегі",
            "тағы",
            "тегі",
            "ндағы",
            "ндегі",
            "ына",
            "іне",
            "ым",
            "ім",
            "ың",
            "ің",
            "ын",
            "ін",
            # Simple plural
            "лар",
            "лер",
            "дар",
            "дер",
            "тар",
            "тер",
            # Simple case endings
            "ның",
            "нің",
            "дың",
            "дің",
            "тың",
            "тің",
            "дан",
            "ден",
            "тан",
            "тен",
            "нан",
            "нен",
            "мен",
            "бен",
            "пен",
            "ға",
            "ге",
            "қа",
            "ке",
            "да",
            "де",
            "та",
            "те",
            "ны",
            "ні",
            "ды",
            "ді",
            "ты",
            "ті",
            "на",
            "не",
            "ы",
            "і",
        },
        key=len,
        reverse=True,
    )
)

_KAZAKH_AFFIX_SET: frozenset[str] = frozenset(KAZAKH_AFFIXES)

# Cyrillic phonetic reading of single English alphabet letters (for unknown acronyms).
_EN_LETTER_NAMES_CYR: dict[str, str] = {
    "A": "эй",
    "B": "би",
    "C": "си",
    "D": "ди",
    "E": "и",
    "F": "эф",
    "G": "джи",
    "H": "эйч",
    "I": "ай",
    "J": "джей",
    "K": "кей",
    "L": "эл",
    "M": "эм",
    "N": "эн",
    "O": "оу",
    "P": "пи",
    "Q": "кью",
    "R": "ар",
    "S": "эс",
    "T": "ти",
    "U": "ю",
    "V": "ви",
    "W": "даблю",
    "X": "икс",
    "Y": "уай",
    "Z": "зет",
}

# Multi-character English G2P patterns ordered longest-first.
_G2P_MULTI_RULES: tuple[tuple[str, str], ...] = (
    ("tion", "шн"),
    ("sion", "жн"),
    ("ture", "чер"),
    ("ough", "оу"),
    ("ight", "айт"),
    ("eigh", "ей"),
    ("ious", "иос"),
    ("eous", "еос"),
    ("tch", "тч"),
    ("dge", "дж"),
    ("sch", "ск"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("th", "т"),
    ("ph", "ф"),
    ("ck", "к"),
    ("qu", "кв"),
    ("wh", "в"),
    ("wr", "р"),
    ("ng", "нг"),
    ("oo", "у"),
    ("ee", "и"),
    ("ea", "и"),
    ("ou", "ау"),
    ("ow", "оу"),
    ("ai", "ей"),
    ("ay", "ей"),
    ("ei", "ей"),
    ("ey", "ей"),
    ("oi", "ой"),
    ("oy", "ой"),
    ("au", "о"),
    ("aw", "о"),
    ("eu", "ю"),
    ("ew", "ю"),
    ("ie", "и"),
    ("ue", "у"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
)

_G2P_SINGLE: dict[str, str] = {
    "a": "а",
    "b": "б",
    "d": "д",
    "e": "е",
    "f": "ф",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "z": "з",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_WHITESPACE_RE = re.compile(r"\s+")
_CYRILLIC_CLASS = r"\u0400-\u04FF"
_BOUNDARY_CHARS = rf"A-Za-z0-9{_CYRILLIC_CLASS}"
# Alphanumeric stem that contains at least one ASCII Latin letter (handles "5G", "GPT-4", "Wi-Fi").
_ALNUM_LATIN_STEM = r"(?=[A-Za-z0-9\-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
_ALNUM_LATIN_NO_HYPHEN = r"(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]+"

_LATIN_HYBRID_HYPHEN_RE = re.compile(
    rf"(?<![{_BOUNDARY_CHARS}])({_ALNUM_LATIN_STEM})"
    rf"[\-\u2010\u2011\u2012\u2013\u2014]([{_CYRILLIC_CLASS}]+)"
    rf"(?![{_BOUNDARY_CHARS}])"
)
_LATIN_HYBRID_GLUED_RE = re.compile(
    rf"(?<![{_BOUNDARY_CHARS}])({_ALNUM_LATIN_NO_HYPHEN})([{_CYRILLIC_CLASS}]+)"
    rf"(?![{_BOUNDARY_CHARS}])"
)
_LATIN_WORD_RE = re.compile(
    rf"(?<![{_BOUNDARY_CHARS}])({_ALNUM_LATIN_STEM})(?![{_BOUNDARY_CHARS}])"
)
_ALNUM_PARTS_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^A-Za-z0-9]+")

# Precompile multi-word phrase TTS patterns once at module import time.
_AFFIX_ALT = "|".join(re.escape(sfx) for sfx in KAZAKH_AFFIXES)
_COMPILED_MULTI_WORD_TTS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(
            rf"(?<![{_BOUNDARY_CHARS}])({re.escape(entry.canonical)})"
            rf"(?:[\-\u2010\u2011\u2012\u2013\u2014](?P<hsfx>[{_CYRILLIC_CLASS}]+)"
            rf"|(?P<gsfx>{_AFFIX_ALT}))?"
            rf"(?![{_BOUNDARY_CHARS}])",
            flags=re.IGNORECASE,
        ),
        entry.tts_pronunciation,
    )
    for entry in MULTI_WORD_ENTRIES
)


def canonicalize_stem(stem: str, *, promotable_only: bool = False) -> str | None:
    """Return the canonical Latin form for a Latin or Cyrillic stem, or ``None``.

    Looks up ``stem`` case-insensitively in both the canonical Latin index and
    the accepted Cyrillic variant index (including inflected stem alternations
    like ``тиктог`` -> ``TikTok``). When ``promotable_only=True``, Cyrillic
    homographs (e.g. Russian preposition ``под``, ``митинг``, ``кэш``, ``сла``)
    are not promoted to Latin.
    """
    cleaned = unicodedata.normalize("NFC", stem).strip().lower()
    if not cleaned:
        return None
    if cleaned in CANONICAL_LATIN_MAP:
        return CANONICAL_LATIN_MAP[cleaned].canonical
    cyr_index = PROMOTABLE_CYRILLIC_TO_CANONICAL if promotable_only else CYRILLIC_TO_CANONICAL
    if cleaned in cyr_index:
        return cyr_index[cleaned]
    return None


def is_assimilated_cyrillic(word: str) -> bool:
    """Return True if ``word`` is an established Cyrillic borrowing (or inflected form)."""
    lowered = unicodedata.normalize("NFC", word).strip().lower()
    if not lowered:
        return False
    if lowered in ASSIMILATED_CYRILLIC_LEXICON:
        return True
    for suffix in KAZAKH_AFFIXES:
        if lowered.endswith(suffix):
            stem = lowered[: -len(suffix)]
            if stem in ASSIMILATED_CYRILLIC_LEXICON:
                return True
    # Also handle common Russian/Kazakh inflections of assimilated stems
    # (e.g. "звондайсың", "кринжовый", "триггерит", "проблемы").
    return any(
        lowered.startswith(root) and len(lowered) - len(root) <= 6
        for root in ASSIMILATED_CYRILLIC_LEXICON
        if len(root) >= 4
    )


def match_cyrillic_hybrid(
    word: str,
    *,
    promotable_only: bool = False,
) -> tuple[str, str] | None:
    """Match a Cyrillic-rendered EN-root + Kazakh-suffix hybrid (e.g. ``ТикТогында``).

    Returns ``(canonical_latin_stem, kazakh_suffix)`` if the word decomposes into
    a known Cyrillic variant of a canonical Latin stem followed by a valid Kazakh
    suffix (and is not an established Cyrillic borrowing). Otherwise ``None``.
    """
    lowered = unicodedata.normalize("NFC", word).strip().lower()
    if not lowered or is_assimilated_cyrillic(lowered):
        return None
    cyr_index = PROMOTABLE_CYRILLIC_TO_CANONICAL if promotable_only else CYRILLIC_TO_CANONICAL
    # Exact match without suffix is not a hybrid.
    if lowered in cyr_index:
        return None
    for suffix in KAZAKH_AFFIXES:
        if lowered.endswith(suffix):
            stem = lowered[: -len(suffix)]
            if len(stem) >= 2 and stem in cyr_index:
                return (cyr_index[stem], suffix)
    return None


def _phonetic_fallback_word(word: str) -> str:
    """Deterministic English-to-Cyrillic G2P fallback for out-of-lexicon Latin words."""
    if not word:
        return ""

    # Preserve original case when splitting alphanumeric compounds (e.g. "HTTP2", "GPT4", "5G").
    if not word.isalpha():
        parts = _ALNUM_PARTS_RE.findall(word)
        has_digit = any(p.isdigit() for p in parts)
        rendered: list[str] = []
        for part in parts:
            if part.isalpha():
                if has_digit and len(part) == 1 and part.isupper() and part in _EN_LETTER_NAMES_CYR:
                    rendered.append(_EN_LETTER_NAMES_CYR[part])
                else:
                    rendered.append(_phonetic_fallback_word(part))
            else:
                rendered.append(part)
        return "".join(rendered)

    # Short all-uppercase consonant-only acronyms (e.g. DNS, SSH, TLS, JWT, HTTP, GPT).
    if (
        word.isascii()
        and word.isupper()
        and 2 <= len(word) <= 5
        and not any(ch in "AEIOUY" for ch in word)
    ):
        return "".join(_EN_LETTER_NAMES_CYR[ch] for ch in word)

    lowered = word.lower()
    if lowered in CANONICAL_LATIN_MAP:
        return CANONICAL_LATIN_MAP[lowered].tts_pronunciation

    # Drop silent trailing 'e' when the word has an earlier vowel and doesn't end in 'le'.
    work = lowered
    if (
        len(work) > 3
        and work.endswith("e")
        and not work.endswith(("le", "ee", "ie", "ue", "oe", "ye"))
        and any(v in work[:-1] for v in "aeiouy")
    ):
        work = work[:-1]

    out: list[str] = []
    i = 0
    n = len(work)
    while i < n:
        # Word-initial silent 'k' in 'kn-'
        if i == 0 and work.startswith("kn") and n > 2:
            out.append("н")
            i += 2
            continue

        # Non-initial silent 'gh'
        if i > 0 and work[i : i + 2] == "gh":
            i += 2
            continue

        # Doubled 'gg' is always hard 'г' (e.g. "logger" -> "логер", "trigger" -> "тригер").
        if work[i : i + 2] == "gg":
            out.append("г")
            i += 2
            continue

        # Multi-character G2P rules (longest-first).
        matched_multi = False
        for pattern, replacement in _G2P_MULTI_RULES:
            if work.startswith(pattern, i):
                out.append(replacement)
                i += len(pattern)
                matched_multi = True
                break
        if matched_multi:
            continue

        ch = work[i]
        # Collapse identical doubled consonants (e.g. "tt" -> single pass) except 'cc'
        if i + 1 < n and work[i + 1] == ch and ch not in "aeiouyc":
            i += 1
            continue

        next_ch = work[i + 1] if i + 1 < n else ""
        if ch == "c":
            out.append("с" if next_ch in "eiy" else "к")
        elif ch == "g":
            out.append("дж" if next_ch in "eiy" else "г")
        elif ch == "y":
            out.append("й" if i == 0 else "и")
        else:
            out.append(_G2P_SINGLE.get(ch, ch))
        i += 1

    return "".join(out)


def to_cyrillic_phonetic(latin_stem: str) -> str:
    """Convert a Latin English stem/phrase to its Cyrillic phonetic form.

    Uses ``PRONUNCIATION_ENTRIES`` first (exact case-insensitive match), then
    falls back to deterministic digraph/trigraph phonetic G2P rules (never naive
    letter-by-letter transliteration).
    """
    cleaned = unicodedata.normalize("NFC", latin_stem).strip()
    if not cleaned:
        return ""

    key = cleaned.lower()
    if key in CANONICAL_LATIN_MAP:
        return CANONICAL_LATIN_MAP[key].tts_pronunciation

    # Handle multi-word or hyphen-separated Latin compounds (e.g. "fine-tuning", "GPT-4").
    if " " in cleaned:
        return " ".join(to_cyrillic_phonetic(part) for part in cleaned.split())
    if "-" in cleaned:
        return " ".join(to_cyrillic_phonetic(part) for part in cleaned.split("-") if part)

    return _phonetic_fallback_word(cleaned)


def tts_pronunciation_frontend(text: str) -> str:
    """Convert Canon B mixed-script text into clean Cyrillicized spoken TTS form.

    Removes hyphens between Latin English stems and valid Kazakh/Russian affixes
    so multilingual/Kazakh TTS synthesizers do not pause or spell out letters
    (e.g. ``Kubernetes-те pod құлап қалды, API-дан timeout келді`` ->
    ``кубернетисте под құлап қалды, эйпиайдан таймаут келді``). Non-affix
    compounds such as ``IT-маман`` or ``Wi-Fi-роутер`` are separated with a
    space (``айти маман``, ``ви фи роутер``).
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    if not normalized:
        return ""

    result = normalized

    # 1. Replace multi-word canonical phrases first (with hyphenated or glued Kazakh suffix).
    for phrase_re, pron in _COMPILED_MULTI_WORD_TTS:

        def _replace_phrase(match: re.Match[str], *, base: str = pron) -> str:
            hsfx = match.group("hsfx")
            gsfx = match.group("gsfx")
            if hsfx is not None:
                sfx_low = hsfx.lower()
                if sfx_low in _KAZAKH_AFFIX_SET:
                    return f"{base}{sfx_low}"
                return f"{base} {sfx_low}"
            if gsfx is not None:
                return f"{base}{gsfx.lower()}"
            return base

        result = phrase_re.sub(_replace_phrase, result)

    # 2. Replace Latin/alphanumeric stem + hyphen + Cyrillic tail:
    #    glue onto stem ONLY when tail is a valid Kazakh affix; else separate with space.
    def _replace_hyphen_hybrid(match: re.Match[str]) -> str:
        stem, tail = match.group(1), match.group(2).lower()
        phonetic_stem = to_cyrillic_phonetic(stem)
        if tail in _KAZAKH_AFFIX_SET:
            return f"{phonetic_stem}{tail}"
        return f"{phonetic_stem} {tail}"

    result = _LATIN_HYBRID_HYPHEN_RE.sub(_replace_hyphen_hybrid, result)

    # 3. Replace glued Latin-stem + Cyrillic suffix (e.g. "mostы" -> "мосты").
    def _replace_glued_hybrid(match: re.Match[str]) -> str:
        stem, suffix = match.group(1), match.group(2).lower()
        return f"{to_cyrillic_phonetic(stem)}{suffix}"

    result = _LATIN_HYBRID_GLUED_RE.sub(_replace_glued_hybrid, result)

    # 4. Replace remaining standalone Latin/alphanumeric words and compounds.
    result = _LATIN_WORD_RE.sub(lambda m: to_cyrillic_phonetic(m.group(1)), result)

    return _WHITESPACE_RE.sub(" ", result).strip()


__all__ = [
    "ASSIMILATED_CYRILLIC_LEXICON",
    "CANONICAL_LATIN_MAP",
    "CYRILLIC_TO_CANONICAL",
    "KAZAKH_AFFIXES",
    "MAP_VERSION",
    "MULTI_WORD_ENTRIES",
    "PROMOTABLE_CYRILLIC_TO_CANONICAL",
    "PRONUNCIATION_ENTRIES",
    "PronunciationEntry",
    "canonicalize_stem",
    "is_assimilated_cyrillic",
    "match_cyrillic_hybrid",
    "to_cyrillic_phonetic",
    "tts_pronunciation_frontend",
]
