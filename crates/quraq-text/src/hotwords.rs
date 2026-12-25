//! Agglutinative trilingual (KK/RU/EN) hotword stem-prefix Trie & Canon B canonicalizer.
//!
//! Designed for sub-millisecond code-switching hotword recognition and canonical rewriting
//! across Kazakh, Russian, and English tokens, including agglutinative Kazakh/Russian suffixes
//! (e.g. `Kubernetes-те`, `Kaspi-ден`, `ИИН-ді`, `Астанада`, `API-дан`,
//! `кубернетисте -> Kubernetes-те`, `каспиден -> Kaspi-ден`) while preventing false-positive
//! homograph corruption (e.g. Russian `слала` is never rewritten to `SLA-ла`).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::error::TextError;

/// Maximum number of hotword entries permitted in a single [`HotwordTrie`].
pub const MAX_HOTWORD_ENTRIES: usize = 50_000;

/// Maximum number of aliases permitted per [`HotwordEntry`].
pub const MAX_ALIASES_PER_ENTRY: usize = 64;

/// Maximum character length permitted for a hotword canonical stem or alias.
pub const MAX_STEM_CHARS: usize = 128;

/// Maximum absolute value permitted for a hotword boost weight.
pub const MAX_BOOST_ABS: f32 = 1_000.0;

/// Maximum number of custom suffixes permitted in a [`HotwordTrie`].
pub const MAX_SUFFIX_COUNT: usize = 2_048;

/// Maximum UTF-8 byte length of a single token inspected by [`HotwordTrie::match_token`].
pub const MAX_TOKEN_BYTES: usize = 4_096;

/// Built-in Kazakh and Russian Cyrillic agglutinative inflectional/derivational suffixes.
pub const DEFAULT_AGGLUTINATIVE_SUFFIXES: &[&str] = &[
    // Kazakh compound verbal / participial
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
    // Kazakh plural + case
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
    // Kazakh possessive + case / locative-attributive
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
    // Kazakh plural
    "лар",
    "лер",
    "дар",
    "дер",
    "тар",
    "тер",
    // Kazakh case endings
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
    // Russian nominal inflectional suffixes
    "ами",
    "ями",
    "иями",
    "иях",
    "иям",
    "ией",
    "ом",
    "ем",
    "ём",
    "ов",
    "ев",
    "ёв",
    "ей",
    "ой",
    "ою",
    "ею",
    "ам",
    "ям",
    "ах",
    "ях",
    "ии",
    "ию",
    "а",
    "у",
    "е",
    "ю",
    "я",
    "и",
    "о",
];

const fn default_boost() -> f32 {
    1.0
}

const fn default_hyphenate_suffix() -> bool {
    true
}

/// Configuration entry for a single canonical hotword and its surface aliases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotwordEntry {
    /// Canonical spelling (e.g. `"Kubernetes"`, `"Kaspi"`, `"ИИН"`, `"Астана"`).
    pub canonical: String,
    /// Optional orthographic or phonetic aliases (e.g. `["кубернетис", "кубер"]`).
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Recognition boost weight (must be finite and within `[-1000.0, 1000.0]`).
    #[serde(default = "default_boost")]
    pub boost: f32,
    /// Whether to hyphenate Cyrillic suffixes on Latin stems and all-caps Cyrillic acronyms
    /// (Canon B: `Kubernetes-те`, `Kaspi-ден`, `ИИН-ді`; normal Cyrillic stays glued: `Астанада`).
    #[serde(default = "default_hyphenate_suffix")]
    pub hyphenate_suffix: bool,
}

/// Result of matching a single surface token against a [`HotwordTrie`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotwordMatch {
    /// Canonical hotword stem.
    pub canonical: String,
    /// Case-folded NFC stem key that matched in the trie.
    pub matched_stem: String,
    /// Matched agglutinative suffix without any leading hyphen, if present.
    pub suffix: Option<String>,
    /// Canonically rewritten core token (without surrounding punctuation).
    pub replacement: String,
    /// Boost weight of the matched entry.
    pub boost: f32,
    /// `true` when the entire token matched a stem exactly with no remaining suffix.
    pub is_exact: bool,
}

/// Output of [`HotwordTrie::canonicalize_text`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalizeReport {
    /// Text rewritten with matched hotwords canonicalized and surrounding punctuation preserved.
    pub text: String,
    /// Ordered list of applied hotword matches.
    pub matches: Vec<HotwordMatch>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CanonicalKind {
    Latin,
    CyrillicAcronym,
    Other,
}

#[derive(Debug, Clone)]
struct StoredEntry {
    canonical: String,
    boost: f32,
    hyphenate_suffix: bool,
    kind: CanonicalKind,
    has_uppercase: bool,
}

#[derive(Debug, Default, Clone)]
struct TrieNode {
    children: Vec<(char, usize)>,
    entry_idx: Option<usize>,
}

impl TrieNode {
    fn find_child(&self, ch: char) -> Option<usize> {
        self.children
            .binary_search_by_key(&ch, |&(k, _)| k)
            .ok()
            .map(|pos| self.children[pos].1)
    }

    fn insert_child(&mut self, ch: char, next_idx: usize) {
        match self.children.binary_search_by_key(&ch, |&(k, _)| k) {
            Ok(pos) => self.children[pos].1 = next_idx,
            Err(pos) => self.children.insert(pos, (ch, next_idx)),
        }
    }
}

/// Unicode-NFC case-folded character trie for agglutinative trilingual hotwords.
#[derive(Debug, Clone)]
pub struct HotwordTrie {
    nodes: Vec<TrieNode>,
    entries: Vec<StoredEntry>,
    suffixes: HashSet<String>,
}

impl Default for HotwordTrie {
    fn default() -> Self {
        Self::new()
    }
}

impl HotwordTrie {
    /// Create a new [`HotwordTrie`] preloaded with [`DEFAULT_AGGLUTINATIVE_SUFFIXES`].
    #[must_use]
    pub fn new() -> Self {
        let suffixes = DEFAULT_AGGLUTINATIVE_SUFFIXES
            .iter()
            .map(|s| nfc_casefold(s))
            .collect();
        Self {
            nodes: vec![TrieNode::default()],
            entries: Vec::new(),
            suffixes,
        }
    }

    /// Create a [`HotwordTrie`] with a custom agglutinative suffix allowlist.
    ///
    /// # Errors
    ///
    /// Returns [`TextError::HotwordLimitExceeded`] if `suffixes.len() > MAX_SUFFIX_COUNT` or
    /// any suffix exceeds [`MAX_STEM_CHARS`], or [`TextError::InvalidParameter`] if any suffix
    /// is empty or contains non-alphabetic characters.
    pub fn with_suffixes<I, S>(suffixes: I) -> Result<Self, TextError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut trie = Self {
            nodes: vec![TrieNode::default()],
            entries: Vec::new(),
            suffixes: HashSet::new(),
        };
        for suffix in suffixes {
            trie.add_suffix(suffix.as_ref())?;
        }
        Ok(trie)
    }

    /// Add an allowed agglutinative suffix (normalized to NFC lowercase).
    ///
    /// # Errors
    ///
    /// Returns [`TextError::HotwordLimitExceeded`] if the suffix table is full or the suffix is
    /// longer than [`MAX_STEM_CHARS`], or [`TextError::InvalidParameter`] if empty or invalid.
    pub fn add_suffix(&mut self, suffix: &str) -> Result<(), TextError> {
        let norm = nfc_casefold(suffix.trim());
        let char_len = norm.chars().count();
        if char_len == 0 {
            return Err(TextError::InvalidParameter {
                name: "suffix",
                detail: "suffix must not be empty".to_owned(),
            });
        }
        if char_len > MAX_STEM_CHARS {
            return Err(TextError::HotwordLimitExceeded {
                detail: format!("suffix length {char_len} exceeds MAX_STEM_CHARS={MAX_STEM_CHARS}"),
            });
        }
        if !norm.chars().all(char::is_alphabetic) {
            return Err(TextError::InvalidParameter {
                name: "suffix",
                detail: format!("suffix `{norm}` must contain only alphabetic characters"),
            });
        }
        if !self.suffixes.contains(&norm) && self.suffixes.len() >= MAX_SUFFIX_COUNT {
            return Err(TextError::HotwordLimitExceeded {
                detail: format!("suffix count exceeds MAX_SUFFIX_COUNT={MAX_SUFFIX_COUNT}"),
            });
        }
        self.suffixes.insert(norm);
        Ok(())
    }

    /// Return the number of hotword entries currently stored in this trie.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no hotword entries have been inserted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert a validated [`HotwordEntry`] and all of its aliases into the trie.
    ///
    /// # Errors
    ///
    /// Returns [`TextError::InvalidParameter`] if `canonical` is empty or `boost` is non-finite
    /// or out of range, or [`TextError::HotwordLimitExceeded`] if entry count, alias count, or
    /// stem character length exceeds safety bounds.
    pub fn insert(&mut self, entry: &HotwordEntry) -> Result<(), TextError> {
        if self.entries.len() >= MAX_HOTWORD_ENTRIES {
            return Err(TextError::HotwordLimitExceeded {
                detail: format!(
                    "hotword entry count exceeds MAX_HOTWORD_ENTRIES={MAX_HOTWORD_ENTRIES}"
                ),
            });
        }

        if !entry.boost.is_finite() || entry.boost.abs() > MAX_BOOST_ABS {
            return Err(TextError::InvalidParameter {
                name: "boost",
                detail: format!(
                    "boost must be finite with |boost| <= {MAX_BOOST_ABS}, got {}",
                    entry.boost
                ),
            });
        }

        let canonical_nfc: String =
            normalize_dashes(&entry.canonical.trim().nfc().collect::<String>());
        let canon_chars = canonical_nfc.chars().count();
        if canon_chars == 0 {
            return Err(TextError::InvalidParameter {
                name: "canonical",
                detail: "canonical hotword must not be empty".to_owned(),
            });
        }
        if canon_chars > MAX_STEM_CHARS {
            return Err(TextError::HotwordLimitExceeded {
                detail: format!(
                    "canonical stem length {canon_chars} exceeds MAX_STEM_CHARS={MAX_STEM_CHARS}"
                ),
            });
        }

        if entry.aliases.len() > MAX_ALIASES_PER_ENTRY {
            return Err(TextError::HotwordLimitExceeded {
                detail: format!(
                    "alias count {} exceeds MAX_ALIASES_PER_ENTRY={MAX_ALIASES_PER_ENTRY}",
                    entry.aliases.len()
                ),
            });
        }

        let mut normalized_aliases = Vec::with_capacity(entry.aliases.len());
        for alias in &entry.aliases {
            let trimmed = alias.trim();
            if trimmed.is_empty() {
                continue;
            }
            let norm_alias = normalize_dashes(&nfc_casefold(trimmed));
            let alias_chars = norm_alias.chars().count();
            if alias_chars > MAX_STEM_CHARS {
                return Err(TextError::HotwordLimitExceeded {
                    detail: format!(
                        "alias stem length {alias_chars} exceeds MAX_STEM_CHARS={MAX_STEM_CHARS}"
                    ),
                });
            }
            normalized_aliases.push(norm_alias);
        }

        let has_latin = canonical_nfc.chars().any(is_latin_letter);
        let has_uppercase = canonical_nfc.chars().any(char::is_uppercase);
        let alpha_count = canonical_nfc.chars().filter(|c| c.is_alphabetic()).count();
        let is_all_caps_acronym = alpha_count >= 2
            && canonical_nfc
                .chars()
                .filter(|c| c.is_alphabetic())
                .all(char::is_uppercase);
        let kind = if has_latin {
            CanonicalKind::Latin
        } else if is_all_caps_acronym {
            CanonicalKind::CyrillicAcronym
        } else {
            CanonicalKind::Other
        };

        let entry_idx = self.entries.len();
        let canonical_key = nfc_casefold(&canonical_nfc);
        self.entries.push(StoredEntry {
            canonical: canonical_nfc,
            boost: entry.boost,
            hyphenate_suffix: entry.hyphenate_suffix,
            kind,
            has_uppercase,
        });

        self.insert_stem(&canonical_key, entry_idx);
        for alias_key in normalized_aliases {
            self.insert_stem(&alias_key, entry_idx);
        }

        Ok(())
    }

    fn insert_stem(&mut self, stem: &str, entry_idx: usize) {
        let mut node_idx = 0usize;
        for ch in stem.chars() {
            if let Some(next_idx) = self.nodes[node_idx].find_child(ch) {
                node_idx = next_idx;
            } else {
                let next_idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[node_idx].insert_child(ch, next_idx);
                node_idx = next_idx;
            }
        }
        let should_replace = match self.nodes[node_idx].entry_idx {
            None => true,
            Some(existing_idx) => self.entries[entry_idx].boost > self.entries[existing_idx].boost,
        };
        if should_replace {
            self.nodes[node_idx].entry_idx = Some(entry_idx);
        }
    }

    /// Match a single surface token (e.g. `"Kubernetes-те"`, `"кубернетисте"`, `"ИИН-ді"`)
    /// against the trie, returning the longest valid stem match.
    ///
    /// Returns `None` immediately for empty tokens or tokens exceeding [`MAX_TOKEN_BYTES`].
    /// Rejects glued Cyrillic matches on short (`< 4` char) stems unless the stem is an
    /// uppercase Cyrillic acronym matching a Cyrillic canonical entry (e.g. `ИИНді`), so
    /// unrelated Russian/Kazakh words such as `слала` are never corrupted into `SLA-ла`.
    #[must_use]
    pub fn match_token(&self, token: &str) -> Option<HotwordMatch> {
        let trimmed = token.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_TOKEN_BYTES {
            return None;
        }
        let orig_nfc = normalize_dashes(&trimmed.nfc().collect::<String>());
        let norm = nfc_casefold(&orig_nfc);
        if norm.is_empty() {
            return None;
        }

        let mut node_idx = 0usize;
        let mut best: Option<(usize, usize, Option<&str>)> = None; // (stem_byte_end, entry_idx, suffix)

        for (byte_pos, ch) in norm.char_indices() {
            let Some(next_idx) = self.nodes[node_idx].find_child(ch) else {
                break;
            };
            node_idx = next_idx;
            let stem_end = byte_pos + ch.len_utf8();

            if let Some(entry_idx) = self.nodes[node_idx].entry_idx {
                let rem = &norm[stem_end..];
                if rem.is_empty() {
                    best = Some((stem_end, entry_idx, None));
                } else if let Some(suffix) = rem.strip_prefix('-') {
                    if !suffix.is_empty() && self.suffixes.contains(suffix) {
                        best = Some((stem_end, entry_idx, Some(suffix)));
                    }
                } else if self.suffixes.contains(rem) {
                    let matched_stem = &norm[..stem_end];
                    let stored = &self.entries[entry_idx];
                    if is_safe_glued_match(&orig_nfc, matched_stem, rem, stored) {
                        best = Some((stem_end, entry_idx, Some(rem)));
                    }
                }
            }
        }

        let (stem_end, entry_idx, suffix_opt) = best?;
        let stored = &self.entries[entry_idx];
        let matched_stem = norm[..stem_end].to_owned();
        let canonical_surface = format_canonical_surface(stored, &orig_nfc);

        let (suffix, replacement, is_exact) = match suffix_opt {
            None => (None, canonical_surface, true),
            Some(sfx) => {
                let joined = join_stem_and_suffix(&canonical_surface, sfx, stored);
                (Some(sfx.to_owned()), joined, false)
            }
        };

        Some(HotwordMatch {
            canonical: stored.canonical.clone(),
            matched_stem,
            suffix,
            replacement,
            boost: stored.boost,
            is_exact,
        })
    }

    /// Canonicalize all matched hotwords in `text`, preserving surrounding punctuation and
    /// exact whitespace layout.
    #[must_use]
    pub fn canonicalize_text(&self, text: &str) -> CanonicalizeReport {
        if text.is_empty() {
            return CanonicalizeReport {
                text: String::new(),
                matches: Vec::new(),
            };
        }

        let mut out = String::with_capacity(text.len());
        let mut matches = Vec::new();
        let mut cursor = 0usize;

        while cursor < text.len() {
            let rest = &text[cursor..];
            if let Some(first) = rest.chars().next() {
                if first.is_whitespace() {
                    let ws_len = rest
                        .char_indices()
                        .find(|&(_, c)| !c.is_whitespace())
                        .map_or(rest.len(), |(idx, _)| idx);
                    out.push_str(&rest[..ws_len]);
                    cursor += ws_len;
                    continue;
                }

                let tok_len = rest
                    .char_indices()
                    .find(|&(_, c)| c.is_whitespace())
                    .map_or(rest.len(), |(idx, _)| idx);
                let chunk = &rest[..tok_len];
                if chunk.len() > MAX_TOKEN_BYTES {
                    out.push_str(chunk);
                } else {
                    let chunk_nfc: String = chunk.nfc().collect();
                    let (lead, core, trail) = split_wrapping_punctuation(&chunk_nfc);

                    if core.is_empty() {
                        out.push_str(chunk);
                    } else if let Some(hw_match) = self.match_token(core) {
                        out.push_str(lead);
                        out.push_str(&hw_match.replacement);
                        out.push_str(trail);
                        matches.push(hw_match);
                    } else {
                        out.push_str(chunk);
                    }
                }
                cursor += tok_len;
            } else {
                break;
            }
        }

        CanonicalizeReport { text: out, matches }
    }
}

/// Normalize text to Unicode NFC and apply Unicode case folding (including `ß`/`ẞ -> ss`).
#[must_use]
pub(crate) fn nfc_casefold(input: &str) -> String {
    let mut folded = String::with_capacity(input.len());
    for ch in input.nfc() {
        match ch {
            'ß' | 'ẞ' => folded.push_str("ss"),
            other => {
                for lower in other.to_lowercase() {
                    folded.push(lower);
                }
            }
        }
    }
    folded.nfc().collect()
}

fn normalize_dashes(input: &str) -> String {
    input
        .chars()
        .map(|c| match c {
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
            other => other,
        })
        .collect()
}

const fn is_latin_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

const fn is_cyrillic_char(c: char) -> bool {
    matches!(c, '\u{0400}'..='\u{04FF}')
}

fn is_safe_glued_match(
    orig_nfc: &str,
    matched_stem: &str,
    suffix: &str,
    stored: &StoredEntry,
) -> bool {
    let stem_char_len = matched_stem.chars().count();
    let stem_has_latin = matched_stem.chars().any(is_latin_letter);
    let stem_all_cyrillic = !matched_stem.is_empty() && matched_stem.chars().all(is_cyrillic_char);
    let suffix_all_cyrillic = !suffix.is_empty() && suffix.chars().all(is_cyrillic_char);

    if stem_has_latin && suffix_all_cyrillic {
        // Explicit Latin->Cyrillic script boundary (e.g. "APIдан", "Kubernetesте").
        // Require >= 2 stem chars so single-char Latin homoglyph glitches never split.
        return stem_char_len >= 2;
    }

    if stem_all_cyrillic && suffix_all_cyrillic {
        if stem_char_len >= 4 {
            return true;
        }
        // Short (<= 3 char) Cyrillic glued stems (e.g. "сла" in "слала", "под" in "подла")
        // are blocked unless the entry is an all-caps Cyrillic acronym written uppercase in
        // the input token with a lowercase suffix (e.g. "ИИНді").
        if stem_char_len >= 3 && stored.kind == CanonicalKind::CyrillicAcronym {
            let orig_chars: Vec<char> = orig_nfc.chars().collect();
            if orig_chars.len() > stem_char_len {
                let stem_upper = orig_chars[..stem_char_len].iter().all(|c| c.is_uppercase());
                let sfx_lower = orig_chars[stem_char_len..].iter().all(|c| c.is_lowercase());
                return stem_upper && sfx_lower;
            }
        }
        return false;
    }

    stem_char_len >= 4
}

fn format_canonical_surface(stored: &StoredEntry, orig_nfc: &str) -> String {
    if stored.has_uppercase {
        return stored.canonical.clone();
    }
    if orig_nfc.chars().next().is_some_and(char::is_uppercase) {
        let mut chars = stored.canonical.chars();
        if let Some(first) = chars.next() {
            let mut out = String::with_capacity(stored.canonical.len());
            for up in first.to_uppercase() {
                out.push(up);
            }
            out.push_str(chars.as_str());
            return out;
        }
    }
    stored.canonical.clone()
}

fn join_stem_and_suffix(canonical_surface: &str, suffix: &str, stored: &StoredEntry) -> String {
    let suffix_is_cyrillic = suffix.chars().all(is_cyrillic_char);
    let should_hyphenate = stored.hyphenate_suffix
        && suffix_is_cyrillic
        && matches!(
            stored.kind,
            CanonicalKind::Latin | CanonicalKind::CyrillicAcronym
        );

    if should_hyphenate {
        format!("{canonical_surface}-{suffix}")
    } else {
        format!("{canonical_surface}{suffix}")
    }
}

fn split_wrapping_punctuation(chunk: &str) -> (&str, &str, &str) {
    let Some(first_word_byte) = chunk
        .char_indices()
        .find(|&(_, c)| c.is_alphanumeric())
        .map(|(i, _)| i)
    else {
        return (chunk, "", "");
    };

    let last_word_end = chunk
        .char_indices()
        .rev()
        .find(|&(_, c)| c.is_alphanumeric())
        .map_or(chunk.len(), |(i, c)| i + c.len_utf8());

    (
        &chunk[..first_word_byte],
        &chunk[first_word_byte..last_word_end],
        &chunk[last_word_end..],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sample_trie() -> Result<HotwordTrie, TextError> {
        let mut trie = HotwordTrie::new();
        trie.insert(&HotwordEntry {
            canonical: "Kubernetes".to_owned(),
            aliases: vec!["кубернетис".to_owned(), "кубер".to_owned()],
            boost: 5.0,
            hyphenate_suffix: true,
        })?;
        trie.insert(&HotwordEntry {
            canonical: "Kaspi".to_owned(),
            aliases: vec!["каспи".to_owned()],
            boost: 4.0,
            hyphenate_suffix: true,
        })?;
        trie.insert(&HotwordEntry {
            canonical: "API".to_owned(),
            aliases: vec!["эйпиай".to_owned(), "эй-пи-ай".to_owned(), "апи".to_owned()],
            boost: 3.5,
            hyphenate_suffix: true,
        })?;
        trie.insert(&HotwordEntry {
            canonical: "SLA".to_owned(),
            aliases: vec!["сла".to_owned(), "эсэлэй".to_owned()],
            boost: 3.0,
            hyphenate_suffix: true,
        })?;
        trie.insert(&HotwordEntry {
            canonical: "ИИН".to_owned(),
            aliases: vec![],
            boost: 3.0,
            hyphenate_suffix: true,
        })?;
        trie.insert(&HotwordEntry {
            canonical: "Астана".to_owned(),
            aliases: vec![],
            boost: 2.0,
            hyphenate_suffix: false,
        })?;
        Ok(trie)
    }

    #[test]
    fn agglutinative_kazakh_and_russian_canonicalization() -> Result<(), TextError> {
        let trie = build_sample_trie()?;

        let cases = [
            ("Kubernetes-те", "Kubernetes-те", Some("те")),
            ("kubernetes-тің", "Kubernetes-тің", Some("тің")),
            ("кубернетисте", "Kubernetes-те", Some("те")),
            ("кубернетиса", "Kubernetes-а", Some("а")),
            ("Kaspi-ден", "Kaspi-ден", Some("ден")),
            ("каспиден", "Kaspi-ден", Some("ден")),
            ("API-дан", "API-дан", Some("дан")),
            ("эйпиайдан", "API-дан", Some("дан")),
            ("ИИН-ді", "ИИН-ді", Some("ді")),
            ("ИИНді", "ИИН-ді", Some("ді")),
            ("Астанада", "Астанада", Some("да")),
            ("астанада", "Астанада", Some("да")),
        ];

        for (input, expected, expected_suffix) in cases {
            let matched = trie.match_token(input);
            assert!(matched.is_some(), "expected match for `{input}`");
            if let Some(m) = matched {
                assert_eq!(m.replacement, expected, "mismatch for `{input}`");
                assert_eq!(m.suffix.as_deref(), expected_suffix);
            }
        }
        Ok(())
    }

    #[test]
    fn homograph_safety_never_corrupts_unrelated_words() -> Result<(), TextError> {
        let trie = build_sample_trie()?;
        // "слала" (Russian past tense "was sending") must NOT become "SLA-ла".
        assert!(trie.match_token("слала").is_none());
        // "апила" must NOT become "API-ла".
        assert!(trie.match_token("апила").is_none());
        // Explicit hyphenated "SLA-да" IS matched.
        let m = trie.match_token("SLA-да");
        assert_eq!(m.as_ref().map(|x| x.replacement.as_str()), Some("SLA-да"));
        Ok(())
    }

    #[test]
    fn canonicalize_text_preserves_punctuation_and_whitespace() -> Result<(), TextError> {
        let trie = build_sample_trie()?;
        let input = "«кубернетисте»,   каспиден  және (ИИН-ді) астанада  слала!";
        let report = trie.canonicalize_text(input);
        assert_eq!(
            report.text,
            "«Kubernetes-те»,   Kaspi-ден  және (ИИН-ді) Астанада  слала!"
        );
        assert_eq!(report.matches.len(), 4);
        Ok(())
    }

    #[test]
    fn stem_collision_respects_boost_priority_and_deterministic_tie_breaking()
    -> Result<(), TextError> {
        // High-then-low: higher boost survives.
        let mut high_then_low = HotwordTrie::new();
        high_then_low.insert(&HotwordEntry {
            canonical: "HighBrand".to_owned(),
            aliases: vec!["shared".to_owned()],
            boost: 5.0,
            hyphenate_suffix: true,
        })?;
        high_then_low.insert(&HotwordEntry {
            canonical: "LowBrand".to_owned(),
            aliases: vec!["shared".to_owned()],
            boost: 2.0,
            hyphenate_suffix: true,
        })?;
        let m1 = high_then_low.match_token("shared");
        assert_eq!(m1.as_ref().map(|x| x.canonical.as_str()), Some("HighBrand"));

        // Low-then-high: higher boost replaces lower boost.
        let mut low_then_high = HotwordTrie::new();
        low_then_high.insert(&HotwordEntry {
            canonical: "LowBrand".to_owned(),
            aliases: vec!["shared".to_owned()],
            boost: 2.0,
            hyphenate_suffix: true,
        })?;
        low_then_high.insert(&HotwordEntry {
            canonical: "HighBrand".to_owned(),
            aliases: vec!["shared".to_owned()],
            boost: 5.0,
            hyphenate_suffix: true,
        })?;
        let m2 = low_then_high.match_token("shared");
        assert_eq!(m2.as_ref().map(|x| x.canonical.as_str()), Some("HighBrand"));

        // Equal boost: first-inserted entry wins deterministically.
        let mut equal_boost = HotwordTrie::new();
        equal_boost.insert(&HotwordEntry {
            canonical: "FirstBrand".to_owned(),
            aliases: vec!["shared".to_owned()],
            boost: 3.0,
            hyphenate_suffix: true,
        })?;
        equal_boost.insert(&HotwordEntry {
            canonical: "SecondBrand".to_owned(),
            aliases: vec!["shared".to_owned()],
            boost: 3.0,
            hyphenate_suffix: true,
        })?;
        let m3 = equal_boost.match_token("shared");
        assert_eq!(
            m3.as_ref().map(|x| x.canonical.as_str()),
            Some("FirstBrand")
        );
        Ok(())
    }

    #[test]
    fn canonicalize_text_handles_nfd_combining_marks_without_corruption() -> Result<(), TextError> {
        let trie = build_sample_trie()?;

        let nfd_api: String = "эйпиай".nfd().collect();
        let rep_api = trie.canonicalize_text(&nfd_api);
        assert_eq!(rep_api.text, "API");
        assert_eq!(rep_api.matches.len(), 1);

        let nfd_kaspi_oj: String = "Kaspi-ой".nfd().collect();
        let rep_kaspi_oj = trie.canonicalize_text(&nfd_kaspi_oj);
        assert_eq!(rep_kaspi_oj.text, "Kaspi-ой");
        assert_eq!(rep_kaspi_oj.matches.len(), 1);
        assert_eq!(rep_kaspi_oj.matches[0].suffix.as_deref(), Some("ой"));

        let nfd_k8s_ej: String = "«Kubernetes-ей»!".nfd().collect();
        let rep_k8s_ej = trie.canonicalize_text(&nfd_k8s_ej);
        assert_eq!(rep_k8s_ej.text, "«Kubernetes-ей»!");
        assert_eq!(rep_k8s_ej.matches.len(), 1);
        assert_eq!(rep_k8s_ej.matches[0].suffix.as_deref(), Some("ей"));

        // NFD "каспий" ("каспи\u{0306}") must NOT be corrupted into "Kaspi\u{0306}".
        let nfd_kaspiy: String = "каспий".nfd().collect();
        let rep_kaspiy = trie.canonicalize_text(&nfd_kaspiy);
        assert_eq!(rep_kaspiy.text, nfd_kaspiy);
        assert_eq!(rep_kaspiy.matches, Vec::new());
        Ok(())
    }

    #[test]
    fn oversized_tokens_fast_exit_without_matching() -> Result<(), TextError> {
        let trie = build_sample_trie()?;
        let oversized = format!("Kubernetes-{}", "а".repeat(MAX_TOKEN_BYTES));
        assert!(oversized.len() > MAX_TOKEN_BYTES);
        assert!(trie.match_token(&oversized).is_none());

        let report = trie.canonicalize_text(&oversized);
        assert_eq!(report.text, oversized);
        assert_eq!(report.matches, Vec::new());
        Ok(())
    }

    #[test]
    fn validation_rejects_empty_canonical_and_non_finite_boost() {
        let mut trie = HotwordTrie::new();
        assert!(matches!(
            trie.insert(&HotwordEntry {
                canonical: "   ".to_owned(),
                aliases: vec![],
                boost: 1.0,
                hyphenate_suffix: true,
            }),
            Err(TextError::InvalidParameter {
                name: "canonical",
                ..
            })
        ));
        assert!(matches!(
            trie.insert(&HotwordEntry {
                canonical: "Kaspi".to_owned(),
                aliases: vec![],
                boost: f32::NAN,
                hyphenate_suffix: true,
            }),
            Err(TextError::InvalidParameter { name: "boost", .. })
        ));
    }
}
