# Quraq Orthography Specification (Canon B & Dual-Mode ITN)

**Status:** Active (`pronunciation_map` v0.1.0)  
**Scope:** Trilingual Kazakh–Russian–English (KK–RU–EN) code-switching Speech-to-Text training targets, evaluation normalization, and synthetic TTS text preparation.

---

## 1. Motivation

Spontaneous KK–RU–EN speech exhibits frequent inter-sentential, intra-sentential, and **intra-word** code-switching (agglutinative Kazakh suffixes attached directly to Russian or English stems). Unnormalized ASR transcripts mix incompatible orthographic conventions even for the same word:

- `ТикТогында` (Cyrillic, glued, voiced stem `к -> г`) vs. `TikTok-та` (Latin + hyphen + Kazakh suffix)
- `ChatGPT-дан` vs. `Тредсте` vs. `фейсбукта`
- `mostы` (Latin stem + Cyrillic suffix attached without a hyphen)

Without a single deterministic orthographic canon, ASR models suffer from label ambiguity across scripts, oscillate between Latin and Cyrillic spellings, and inflate WER on downstream engineering, search, and RAG workloads.

---

## 2. Quraq Orthography Canon B (Mixed-Script)

Quraq adopts **Canon B (Canonical Mixed-Script with Hyphenated Affixation)** as its default representation:

1. **Kazakh & Russian native vocabulary -> Cyrillic:**
   - All native Kazakh and Russian words remain in standard Cyrillic.
   - **Hard Invariant — 9 Kazakh-Specific Cyrillic Letters:** `Әә, Ғғ, Ққ, Ңң, Өө, Ұұ, Үү, Һһ, Іі` are **never** stripped, ASCII-folded, or substituted with Russian counterparts (`Бізде` and `Бизде` are strictly distinct in both Strict and Script-Agnostic evaluation).
2. **Established Cyrillic borrowings -> Cyrillic:**
   - Assimilated borrowings in everyday Kazakh/Russian speech stay in Cyrillic (even when inflected with Kazakh or Russian suffixes), e.g., `проблеманы`, `магазинге`, `звондайсың`, `менеджермен`, `офисте`, `бизнесті`, `шоуында`, `кринжовый`, `триггерит`.
   - Governed by the versioned `ASSIMILATED_CYRILLIC_LEXICON` in `quraq.orthography.pronunciation_map`.
3. **Modern English technical terms, brands, products, and acronyms -> Canonical Latin:**
   - Examples: `Kubernetes`, `TikTok`, `Instagram`, `Telegram`, `YouTube`, `WhatsApp`, `ChatGPT`, `Python`, `Docker`, `API`, `SDK`, `SQL`, `KPI`, `SLA`, `VPN`, `CEO`, `CTO`, `PR`, `Pull Request`, `deploy`, `rollback`, `merge`, `commit`, `timeout`, `frontend`, `backend`, `deadline`, `meeting`, `startup`, `podcast`, `content`, `fintech`, `cashback`.
   - Governed by the versioned `PRONUNCIATION_ENTRIES` equivalence table (`MAP_VERSION`).
   - Homograph protection: Latin terms whose Cyrillic rendering collides with a high-frequency Russian or Kazakh word (e.g., `pod` vs. Russian preposition `под`, `ROI` vs. Russian `рой`, `Redis` vs. Russian `редис`) are **not** auto-promoted from Cyrillic to Latin during text normalization, while still supporting Latin-to-Cyrillic TTS conversion and script-agnostic evaluation.
4. **Intra-word hybrids (`en_root_kk_sfx`) -> `LatinStem-CyrillicSuffix`:**
   - English/Latin stems taking Kazakh suffixes are always joined with an ASCII hyphen `-`:
     - `TikTok-та`, `Kubernetes-те`, `API-дан`, `ChatGPT-ден`, `Pull Request-ті`, `deploy-лап`, `merge-леп`.
   - Glued hybrids lacking a hyphen are automatically repaired in `mixed` mode:
     - `mostы` -> `most-ы`, `TikTokта` -> `TikTok-та`, `APIдан` -> `API-дан`.
   - Inflected Cyrillic renderings of mapped English stems are canonicalized:
     - `ТикТогында` -> `TikTok-ында`, `ТикТокта` -> `TikTok-та`, `кубернетесте` -> `Kubernetes-те`, `инстаграмда` -> `Instagram-да`.
5. **Unicode & typography hygiene:**
   - NFC normalization (`unicodedata.normalize("NFC", text)`).
   - Removal of zero-width characters (`U+200B`, `U+200C`, `U+200D`, `U+2060`, `U+FEFF`, `U+00AD`).
   - Typographic quotes (`«»“”„‟` -> `"`, `’‘‛ʼ` -> `'`).
   - Distinction between intra-word hyphen (`-`, normalized from `‐`/`‑`/`‒`/`–`/`—`/`−` inside tokens such as `TikTok–та` -> `TikTok-та`) and standalone clause em-dash (` — `).

---

## 3. Kazakh Hyphenation & Vowel Harmony Rules

When attaching Kazakh suffixes to Latin stems, suffix vowel selection follows spoken Kazakh vowel harmony (**сингармонизм**), determined by the **final vowel of the spoken Cyrillic pronunciation** of the stem (`detect_harmony_class`):

| Stem | Spoken Form | Final Vowel | Harmony Class | Example Canon B Hybrids |
|---|---|---|---|---|
| `TikTok` | `тикток` | `о` | **Back (жуан)** | `TikTok-та`, `TikTok-тан`, `TikTok-ында` |
| `Kubernetes` | `кубернетис` | `и` | **Front (жіңішке)** | `Kubernetes-те`, `Kubernetes-тен`, `Kubernetes-ке` |
| `API` | `эйпиай` | `а` | **Back (жуан)** | `API-дан`, `API-да`, `API-ға` |
| `deploy` | `деплой` | `о` | **Back (жуан)** | `deploy-лап`, `deploy-лау` |
| `merge` | `мердж` | `е` | **Front (жіңішке)** | `merge-леп`, `merge-леу` |
| `Pull Request` | `пул риквест` | `е` | **Front (жіңішке)** | `Pull Request-ті`, `Pull Request-те` |
| `Docker` | `докер` | `е` | **Front (жіңішке)** | `Docker-де`, `Docker-ден` |
| `Python` | `пайтон` | `о` | **Back (жуан)** | `Python-да`, `Python-нан` |

Use `has_valid_kz_suffix_hyphen(token, check_harmony=True)` in `quraq.orthography.normalizer` to validate both Canon B hyphen structure and vowel harmony compatibility.

---

## 4. Dual-Mode ITN (`mixed` vs. `cyrillic`)

Quraq supports **Dual-Mode** normalization via `normalize_text(text, mode=...)`:

- **`mode="mixed"` (default — Canon B):** Production output format suitable for developer tools, meeting transcripts, search, and RAG.
- **`mode="cyrillic"`:** Pure Cyrillic rendering suitable for benchmarking against legacy Cyrillic-only datasets or downstream pipelines that require single-script Cyrillic output.

| Input | `mode="mixed"` (Canon B) | `mode="cyrillic"` |
|---|---|---|
| `ТикТогында тренд болып жатыр` | `TikTok-ында trend болып жатыр` | `ТикТогында тренд болып жатыр` |
| `Kubernetes-те pod құлап қалды` | `Kubernetes-те pod құлап қалды` | `Кубернетисте под құлап қалды` |
| `API-дан timeout келді, проблеманы шешейік` | `API-дан timeout келді, проблеманы шешейік` | `Эйпиайдан таймаут келді, проблеманы шешейік` |
| `mostы көрдің бе?` | `most-ы көрдің бе?` | `мосты көрдің бе?` |

---

## 5. TTS Pronunciation Front-End

Multilingual and Kazakh neural TTS models often stumble on mixed-script tokens (`Kubernetes-те`, `API-дан`, `Pull Request-ті`): hyphens cause unnatural pauses, and acronyms may be misread letter-by-letter.

Every synthetic code-switching training example therefore keeps **two paired strings**:

1. **TTS Pronunciation Front-End input** (`tts_pronunciation_frontend(text)`): Cyrillicized spoken form with intra-word hyphens between English stems and Kazakh suffixes removed:
   - Canon B ASR target: `Kubernetes-те pod құлап қалды, API-дан timeout келді.`
   - TTS front-end input: `кубернетисте под құлап қалды, эйпиайдан таймаут келді.`
2. **Canonical ASR training target**: Original Canon B mixed-script string.

For out-of-vocabulary Latin stems not listed in `PRONUNCIATION_ENTRIES`, `to_cyrillic_phonetic()` applies deterministic English digraph/trigraph G2P rules (`tion -> шн`, `sh -> ш`, `ch -> ч`, `th -> т`, `ph -> ф`, `oo -> у`, `ee -> и`, silent final `e`, consonant-only acronym letter readings like `DNS -> диэнэс`) rather than naive character-by-character transliteration.

---

## 6. Evaluation Protocol (Strict Policy vs. Script-Agnostic)

Every Quraq evaluation run reports two parallel views (`quraq.eval.metrics.evaluate_samples`):

1. **Strict Policy:** Evaluates exact conformance to Canon B script and hyphenation (`TikTok-та` $\neq$ `TikTok та` $\neq$ `ТикТокта`).
2. **Script-Agnostic:** Normalizes canonical Latin stems and their accepted Cyrillic variants via the versioned `pronunciation_map` (+ phonetic G2P fallback), removing hyphens and merging detached Kazakh suffixes (`TikTok-та` == `TikTok та` == `ТикТокта`, `ТикТогында` == `TikTok-ында`). This cleanly separates **acoustic recognition accuracy** from **orthographic/script compliance**.

### Metric Definitions

- **WER / CER:** Standard corpus-level Levenshtein error rates over words / characters.
- **MS-WER (Morpheme-Split WER):** WER after splitting on whitespace and hyphens (`re.split(r"[\s\-]+", text)`), separating `TikTok-та` into `["tiktok", "та"]`. Note: **MS-WER is distinct from SEAME CJK/EN MER and from `jiwer.mer` Match Error Rate** $\frac{S+D+I}{H+S+D+I}$.
- **Symmetric SP-WER (Switch-Point WER / PIER):** Computed strictly over `cs_active == True` reference words $C = (c_0, \dots, c_{m-1})$, excluding proper names, numbers, and fillers. Every adjacent pair $(c_{i-1}, c_i)$ with $\text{lang}(c_i) \neq \text{lang}(c_{i-1})$ defines symmetric windows:
  - `window=0`: $\{c_{i-1}, c_i\}$
  - `window=1`: $\{c_{i-2}, c_{i-1}, c_i, c_{i+1}\} \cap [0, m-1]$
  - Adjacent insertions immediately bordering any reference index in $W_{\text{sw}}$ on the left or right are attributed to the switch numerator **exactly once**.
- **IW-WER & IW-CER:** Word and character error rates restricted to mixed-morphology tokens (`ru_root_kk_sfx`, `en_root_kk_sfx`, `en_root_ru_sfx`, `kk_root_ru_sfx`).
- **Per-Language WER (`wer_kk`, `wer_ru`, `wer_en`):** Error rate over `cs_active` reference words of each language inside CS utterances.
- **Script Accuracy:** Percentage of acoustically recognized (script-agnostic matched) canonical Latin EN stems rendered in Latin script, excluding Cyrillic-only assimilated borrowings.
- **P&C F1:** Micro-F1, macro-F1, capitalization F1, and combined F1 across punctuation marks (`.`, `,`, `?`, `!`, `-`) and token capitalization over aligned words.
