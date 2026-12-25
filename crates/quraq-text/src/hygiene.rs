//! Text hygiene, deduplication keys, and `O(N)` autoregressive repetition-loop detection.
//!
//! Achieves exact parity with `quraq.eval.call_eval.detect_repetition_loop` across
//! Unicode NFC/NFD normalization, case folding, hyphen-aware Canon B tokenization,
//! single-token stutter runs, and 2..6-gram phrase repetition loops.

use unicode_normalization::UnicodeNormalization;

use crate::alignment::usize_to_f64;
use crate::error::TextError;
use crate::hotwords::nfc_casefold;

/// Minimum consecutive repeats required to flag a single-token stutter loop when `min_ngram > 1`.
pub const SINGLE_TOKEN_MIN_REPEATS: usize = 6;

/// Maximum allowed `max_ngram` parameter for [`detect_repetition_loop_with_options`].
pub const MAX_LOOP_NGRAM: usize = 64;

/// Default minimum n-gram width for phrase repetition detection.
pub const DEFAULT_MIN_NGRAM: usize = 2;

/// Default maximum n-gram width for phrase repetition detection.
pub const DEFAULT_MAX_NGRAM: usize = 6;

/// Default minimum consecutive phrase repetitions.
pub const DEFAULT_MIN_REPEATS: usize = 4;

/// Minimum utterance duration (seconds) accepted by [`is_clean_punctuated_text`].
pub const MIN_CLEAN_DURATION_S: f64 = 1.0;

/// Maximum utterance duration (seconds) accepted by [`is_clean_punctuated_text`].
pub const MAX_CLEAN_DURATION_S: f64 = 28.0;

/// Minimum speaking rate (characters per second) accepted by [`is_clean_punctuated_text`].
pub const MIN_CLEAN_CHARS_PER_SEC: f64 = 4.0;

/// Maximum speaking rate (characters per second) accepted by [`is_clean_punctuated_text`].
pub const MAX_CLEAN_CHARS_PER_SEC: f64 = 35.0;

/// Detect autoregressive ASR repetition loops in KK/RU/EN transcripts in `O(N)` time.
///
/// Matches `quraq.eval.call_eval.detect_repetition_loop(text)` with default parameters
/// (`min_ngram = 2`, `max_ngram = 6`, `min_repeats = 4`, single-token threshold `6`).
#[must_use]
pub fn detect_repetition_loop(text: &str) -> bool {
    detect_repetition_loop_unchecked(
        text,
        DEFAULT_MIN_NGRAM,
        DEFAULT_MAX_NGRAM,
        DEFAULT_MIN_REPEATS,
    )
}

/// Detect repetition loops with explicit n-gram and repetition threshold parameters.
///
/// # Errors
///
/// Returns [`TextError::InvalidParameter`] if:
/// - `min_ngram == 0` or `max_ngram == 0`,
/// - `max_ngram < min_ngram`,
/// - `max_ngram > MAX_LOOP_NGRAM`, or
/// - `min_repeats < 2`.
pub fn detect_repetition_loop_with_options(
    text: &str,
    min_ngram: usize,
    max_ngram: usize,
    min_repeats: usize,
) -> Result<bool, TextError> {
    if min_ngram == 0 {
        return Err(TextError::InvalidParameter {
            name: "min_ngram",
            detail: "min_ngram must be a positive integer".to_owned(),
        });
    }
    if max_ngram == 0 {
        return Err(TextError::InvalidParameter {
            name: "max_ngram",
            detail: "max_ngram must be a positive integer".to_owned(),
        });
    }
    if max_ngram < min_ngram {
        return Err(TextError::InvalidParameter {
            name: "max_ngram",
            detail: format!("max_ngram ({max_ngram}) must be >= min_ngram ({min_ngram})"),
        });
    }
    if max_ngram > MAX_LOOP_NGRAM {
        return Err(TextError::InvalidParameter {
            name: "max_ngram",
            detail: format!("max_ngram must be <= {MAX_LOOP_NGRAM}, got {max_ngram}"),
        });
    }
    if min_repeats < 2 {
        return Err(TextError::InvalidParameter {
            name: "min_repeats",
            detail: format!("min_repeats must be >= 2, got {min_repeats}"),
        });
    }

    Ok(detect_repetition_loop_unchecked(
        text,
        min_ngram,
        max_ngram,
        min_repeats,
    ))
}

fn detect_repetition_loop_unchecked(
    text: &str,
    min_ngram: usize,
    max_ngram: usize,
    min_repeats: usize,
) -> bool {
    if text.trim().is_empty() {
        return false;
    }

    let normalized = nfc_casefold(text);
    let tokens = tokenize_hyphen_aware(&normalized);
    if tokens.is_empty() {
        return false;
    }

    let single_threshold = if min_ngram == 1 {
        min_repeats
    } else {
        SINGLE_TOKEN_MIN_REPEATS.max(min_repeats)
    };
    if has_consecutive_ngram_repeat(&tokens, 1, single_threshold, false) {
        return true;
    }

    let start_n = min_ngram.max(2);
    for n in start_n..=max_ngram {
        if has_consecutive_ngram_repeat(&tokens, n, min_repeats, true) {
            return true;
        }
    }
    false
}

/// Tokenize an NFC case-folded string matching Python's `r"[^\W_]+(?:-[^\W_]+)*"` (`re.UNICODE`).
fn tokenize_hyphen_aware(normalized: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let bytes = normalized.as_bytes();
    let mut cursor = 0usize;

    while cursor < bytes.len() {
        let rest = &normalized[cursor..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if !ch.is_alphanumeric() {
            cursor += ch.len_utf8();
            continue;
        }

        let start = cursor;
        let mut end = cursor + ch.len_utf8();

        loop {
            while end < bytes.len() {
                let Some(next_ch) = normalized[end..].chars().next() else {
                    break;
                };
                if next_ch.is_alphanumeric() {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }

            if end < bytes.len() && bytes[end] == b'-' {
                let after_hyphen = end + 1;
                if let Some(after_ch) = normalized[after_hyphen..].chars().next()
                    && after_ch.is_alphanumeric()
                {
                    end = after_hyphen + after_ch.len_utf8();
                    continue;
                }
            }
            break;
        }

        tokens.push(&normalized[start..end]);
        cursor = end;
    }

    tokens
}

fn has_consecutive_ngram_repeat(
    tokens: &[&str],
    n: usize,
    min_repeats: usize,
    require_distinct: bool,
) -> bool {
    let Some(span_len) = min_repeats.checked_mul(n) else {
        return false;
    };
    if tokens.len() < span_len {
        return false;
    }
    let needed_matches = (min_repeats - 1) * n;
    let mut run = 0usize;
    let mut last_diff_idx: Option<usize> = None;

    for idx in 1..tokens.len() {
        if tokens[idx] != tokens[idx - 1] {
            last_diff_idx = Some(idx);
        }
        if idx >= n {
            if tokens[idx] == tokens[idx - n] {
                run += 1;
                if run >= needed_matches {
                    if !require_distinct {
                        return true;
                    }
                    let start = idx + 1 - span_len;
                    if last_diff_idx.is_some_and(|diff_idx| diff_idx > start) {
                        return true;
                    }
                }
            } else {
                run = 0;
            }
        }
    }
    false
}

/// Produce a canonical Unicode-NFC lowercase alphanumeric key for fast corpus deduplication.
#[must_use]
pub fn text_dedup_key(text: &str) -> String {
    let folded = nfc_casefold(text);
    folded.chars().filter(|c| c.is_alphanumeric()).collect()
}

/// Check whether `text` and `duration_s` represent a clean punctuated utterance.
///
/// Returns `true` iff all of the following hold:
/// - `duration_s` is finite and in `[1.0, 28.0]` seconds,
/// - NFC-trimmed text contains at least one punctuation character,
/// - NFC-trimmed text contains at least one uppercase letter,
/// - speaking rate `chars / duration_s` is in `[4.0, 35.0]`, and
/// - `!detect_repetition_loop(text)`.
#[must_use]
pub fn is_clean_punctuated_text(text: &str, duration_s: f64) -> bool {
    if !duration_s.is_finite()
        || !(MIN_CLEAN_DURATION_S..=MAX_CLEAN_DURATION_S).contains(&duration_s)
    {
        return false;
    }

    let nfc: String = text.trim().nfc().collect();
    if nfc.is_empty() {
        return false;
    }

    let mut char_count = 0usize;
    let mut has_punct = false;
    let mut has_upper = false;
    for ch in nfc.chars() {
        char_count += 1;
        if is_punctuation_char(ch) {
            has_punct = true;
        }
        if ch.is_uppercase() {
            has_upper = true;
        }
    }

    if !has_punct || !has_upper {
        return false;
    }

    let chars_per_sec = usize_to_f64(char_count) / duration_s;
    if !(MIN_CLEAN_CHARS_PER_SEC..=MAX_CLEAN_CHARS_PER_SEC).contains(&chars_per_sec) {
        return false;
    }

    !detect_repetition_loop(&nfc)
}

const fn is_punctuation_char(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c,
            '«' | '»'
                | '—'
                | '–'
                | '…'
                | '“'
                | '”'
                | '„'
                | '‘'
                | '’'
                | '№'
                | '‐'
                | '‑'
                | '¿'
                | '¡'
        )
}

#[cfg(test)]
mod tests {
    use unicode_normalization::UnicodeNormalization;

    use super::*;

    #[test]
    fn detect_repetition_loop_matches_python_parity_suite() -> Result<(), TextError> {
        assert!(detect_repetition_loop(
            "с такой силы, с такой силы, с такой силы, с такой силы"
        ));
        assert!(detect_repetition_loop(
            "бұл өте жақсы, бұл өте жақсы, бұл өте жақсы, бұл өте жақсы"
        ));
        assert!(detect_repetition_loop(
            "please hold on please hold on please hold on please hold on"
        ));
        assert!(detect_repetition_loop("а, а, а, а, а, а"));
        assert!(!detect_repetition_loop("а, а, а, а, а"));
        assert!(detect_repetition_loop_with_options("иә иә иә иә", 1, 6, 4)?);

        // NFD decomposed Cyrillic matches NFC identically.
        let nfd_loop: String = "бұл өте жақсы, бұл өте жақсы, бұл өте жақсы, бұл өте жақсы"
            .nfd()
            .collect();
        assert!(detect_repetition_loop(&nfd_loop));

        // Canon B hybrids count as single hyphenated words.
        assert!(!detect_repetition_loop(
            "Kubernetes-те, Kubernetes-те, Kubernetes-те, Kubernetes-те"
        ));
        assert!(detect_repetition_loop(
            "Kubernetes-те жасадым, Kubernetes-те жасадым, Kubernetes-те жасадым, Kubernetes-те жасадым"
        ));
        assert!(detect_repetition_loop(&"GitHub-та ".repeat(6)));

        // Degenerate single-token n-gram cannot bypass single-token threshold.
        assert!(!detect_repetition_loop_with_options(
            "да да да да",
            2,
            6,
            2
        )?);
        assert!(detect_repetition_loop_with_options("иә да иә да", 2, 6, 2)?);

        // Trailing collapse after clean prefix.
        assert!(detect_repetition_loop(
            "Сәлеметсіз бе, бүгін ауа райы жақсы. иә иә иә иә иә иә"
        ));

        // Natural speech is not flagged.
        assert!(!detect_repetition_loop("күшті сұрақ, күшті сұрақ"));
        assert!(!detect_repetition_loop("жоқ, жоқ, жоқ"));
        assert!(!detect_repetition_loop("қайда-қайда"));
        assert!(!detect_repetition_loop(
            "Алло, сәлеметсіз бе! Заказ бойынша звондап тұрмын."
        ));
        assert!(!detect_repetition_loop(""));
        assert!(!detect_repetition_loop("... , !"));

        // Validation errors.
        assert!(detect_repetition_loop_with_options("a b", 2, 6, 1).is_err());
        assert!(detect_repetition_loop_with_options("a b", 4, 2, 4).is_err());
        assert!(detect_repetition_loop_with_options("a b", 2, MAX_LOOP_NGRAM + 1, 4).is_err());
        Ok(())
    }

    #[test]
    fn text_dedup_key_normalizes_nfd_case_and_punctuation() {
        let nfd: String = "Сәлем, Kubernetes-те!  ".nfd().collect();
        let nfc = "сәлем kubernetes те";
        assert_eq!(text_dedup_key(&nfd), text_dedup_key(nfc));
        assert_eq!(text_dedup_key(&nfd), "сәлемkubernetesте");
    }

    #[test]
    fn is_clean_punctuated_text_checks_all_gates() {
        assert!(is_clean_punctuated_text(
            "Сәлеметсіз бе, қалыңыз қалай?",
            3.0
        ));
        assert!(!is_clean_punctuated_text(
            "Сәлеметсіз бе, қалыңыз қалай?",
            0.5
        ));
        assert!(!is_clean_punctuated_text(
            "Сәлеметсіз бе, қалыңыз қалай?",
            28.1
        ));
        assert!(!is_clean_punctuated_text(
            "Сәлеметсіз бе, қалыңыз қалай?",
            f64::NAN
        ));
        assert!(!is_clean_punctuated_text(
            "Сәлеметсіз бе, қалыңыз қалай?",
            f64::INFINITY
        ));
        // Missing uppercase.
        assert!(!is_clean_punctuated_text(
            "сәлеметсіз бе, қалыңыз қалай?",
            3.0
        ));
        // Missing punctuation.
        assert!(!is_clean_punctuated_text(
            "Сәлеметсіз бе қалыңыз қалай",
            3.0
        ));
        // Too slow (< 4 chars/s).
        assert!(!is_clean_punctuated_text("Иә, жақсы.", 5.0));
        // Too fast (> 35 chars/s).
        assert!(!is_clean_punctuated_text(
            &format!("{}!", "А".repeat(100)),
            2.0
        ));
        // Repetition loop rejected.
        assert!(!is_clean_punctuated_text(
            "Бұл өте жақсы, бұл өте жақсы, бұл өте жақсы, бұл өте жақсы.",
            5.0
        ));
    }
}
