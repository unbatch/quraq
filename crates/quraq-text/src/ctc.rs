//! High-performance CTC greedy decoder, Graves/Hannun prefix beam search,
//! agglutinative [`HotwordTrie`] boosting, and exact frame-to-word timestamp alignment.
//!
//! Designed for `FastConformer` / `SentencePiece` CTC acoustic models (default 12.5 Hz /
//! `0.08s` per frame) supporting both inclusive-blank (`num_classes == vocab.len()`) and
//! `NeMo` / `Quraq-Stream-0.6B` trailing-blank (`num_classes == vocab.len() + 1`,
//! `blank_id == vocab.len()`) layouts, with strict `DoS` bounds, checked finite-float
//! arithmetic, UTF-8 byte-fallback (`<0xXX>`) reconstruction, and zero panics.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::alignment::usize_to_f64;
use crate::error::TextError;
use crate::hotwords::{HotwordTrie, MAX_TOKEN_BYTES};

/// Maximum number of acoustic frames accepted in a single CTC decode call
/// (~13.3 minutes at 12.5 Hz).
pub const MAX_CTC_FRAMES: usize = 10_000;

/// Maximum output class / vocabulary size accepted in a single CTC decode call.
pub const MAX_CTC_VOCAB: usize = 65_536;

/// Maximum number of `frames * num_classes` cells accepted in a single CTC decode call (`20M`).
pub const MAX_CTC_CELLS: usize = 20_000_000;

/// Maximum beam width permitted for [`ctc_prefix_beam_search`].
pub const MAX_BEAM_WIDTH: usize = 64;

/// Maximum per-frame non-blank top-k expansion width permitted for [`ctc_prefix_beam_search`].
pub const MAX_TOP_K_PER_FRAME: usize = 256;

/// Default beam width for [`CtcBeamConfig`].
pub const DEFAULT_BEAM_WIDTH: usize = 8;

/// Default per-frame top-k non-blank pruning width for [`CtcBeamConfig`].
pub const DEFAULT_TOP_K_PER_FRAME: usize = 16;

/// Default acoustic frame duration in seconds (`0.08s` for 12.5 Hz `FastConformer`).
pub const DEFAULT_FRAME_DURATION_S: f64 = 0.08;

/// Maximum allowed acoustic frame duration in seconds (`60.0s`).
pub const MAX_FRAME_DURATION_S: f64 = 60.0;

/// Maximum allowed multiplicative hotword boost weight (`1000.0`).
pub const MAX_HOTWORD_WEIGHT: f64 = 1_000.0;

/// Tolerance for tiny positive floating-point rounding dust in caller-supplied log-probabilities.
const LOG_PROB_POS_EPS: f64 = 1e-6;

/// Lower clamp applied to finite caller-supplied log-probabilities so sums across up to
/// [`MAX_CTC_FRAMES`] frames can never overflow `f64` to `-inf`.
const MIN_FINITE_LOG_PROB: f64 = -1e6;

const fn default_beam_width() -> usize {
    DEFAULT_BEAM_WIDTH
}

const fn default_top_k_per_frame() -> usize {
    DEFAULT_TOP_K_PER_FRAME
}

const fn default_frame_duration_s() -> f64 {
    DEFAULT_FRAME_DURATION_S
}

const fn default_hotword_weight() -> f64 {
    0.0
}

/// Configuration for [`ctc_prefix_beam_search`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtcBeamConfig {
    /// Index of the CTC blank token (`0..num_classes`; either `< vocab.len()` for
    /// inclusive-blank layouts or `== vocab.len()` for `NeMo` `V + 1` layouts).
    pub blank_id: usize,
    /// Number of active prefixes retained after each frame (`1..=MAX_BEAM_WIDTH`).
    #[serde(default = "default_beam_width")]
    pub beam_width: usize,
    /// Number of highest-probability non-blank tokens expanded per frame
    /// (`1..=MAX_TOP_K_PER_FRAME`).
    #[serde(default = "default_top_k_per_frame")]
    pub top_k_per_frame: usize,
    /// Duration of one acoustic frame in seconds (finite, `> 0.0`, `<= MAX_FRAME_DURATION_S`;
    /// default `0.08`).
    #[serde(default = "default_frame_duration_s")]
    pub frame_duration_s: f64,
    /// Multiplicative weight applied to [`HotwordTrie`] match boosts
    /// (finite, `>= 0.0`, `<= MAX_HOTWORD_WEIGHT`).
    #[serde(default = "default_hotword_weight")]
    pub hotword_weight: f64,
}

impl Default for CtcBeamConfig {
    fn default() -> Self {
        Self::new(0)
    }
}

impl CtcBeamConfig {
    /// Construct a [`CtcBeamConfig`] with default beam width, top-k, `0.08s` frame duration,
    /// and zero hotword weight for the given `blank_id`.
    #[must_use]
    pub const fn new(blank_id: usize) -> Self {
        Self {
            blank_id,
            beam_width: DEFAULT_BEAM_WIDTH,
            top_k_per_frame: DEFAULT_TOP_K_PER_FRAME,
            frame_duration_s: DEFAULT_FRAME_DURATION_S,
            hotword_weight: 0.0,
        }
    }

    /// Validate all configuration parameters against `num_classes` and anti-`DoS` bounds.
    ///
    /// # Errors
    ///
    /// Returns [`TextError::InvalidParameter`] if `num_classes` is `0` or exceeds
    /// [`MAX_CTC_VOCAB`], if `blank_id >= num_classes`, if `beam_width` is outside
    /// `1..=MAX_BEAM_WIDTH`, if `top_k_per_frame` is outside `1..=MAX_TOP_K_PER_FRAME`,
    /// if `frame_duration_s` is non-finite, `<= 0.0`, or `> MAX_FRAME_DURATION_S`, or if
    /// `hotword_weight` is non-finite, `< 0.0`, or `> MAX_HOTWORD_WEIGHT`.
    pub fn validate(&self, num_classes: usize) -> Result<(), TextError> {
        validate_num_classes_and_blank(num_classes, self.blank_id)?;
        if self.beam_width == 0 || self.beam_width > MAX_BEAM_WIDTH {
            return Err(TextError::InvalidParameter {
                name: "beam_width",
                detail: format!(
                    "beam_width must be in 1..={MAX_BEAM_WIDTH}, got {}",
                    self.beam_width
                ),
            });
        }
        if self.top_k_per_frame == 0 || self.top_k_per_frame > MAX_TOP_K_PER_FRAME {
            return Err(TextError::InvalidParameter {
                name: "top_k_per_frame",
                detail: format!(
                    "top_k_per_frame must be in 1..={MAX_TOP_K_PER_FRAME}, got {}",
                    self.top_k_per_frame
                ),
            });
        }
        validate_frame_duration(self.frame_duration_s)?;
        if !self.hotword_weight.is_finite()
            || self.hotword_weight < 0.0
            || self.hotword_weight > MAX_HOTWORD_WEIGHT
        {
            return Err(TextError::InvalidParameter {
                name: "hotword_weight",
                detail: format!(
                    "hotword_weight must be finite and in 0.0..={MAX_HOTWORD_WEIGHT}, got {}",
                    self.hotword_weight
                ),
            });
        }
        Ok(())
    }
}

/// Time-aligned word emitted by a CTC decoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    /// Decoded (and optionally hotword-canonicalized) word surface.
    pub word: String,
    /// Word start timestamp in seconds (`>= 0.0`).
    pub start_s: f64,
    /// Word end timestamp in seconds (`>= start_s`).
    pub end_s: f64,
    /// Mean constituent emission probability in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// Output of CTC greedy or prefix beam search decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtcDecodeResult {
    /// Collapsed non-blank vocabulary token IDs of the top hypothesis.
    pub token_ids: Vec<usize>,
    /// Reconstructed UTF-8 text of the top hypothesis.
    pub text: String,
    /// Total log-probability (plus hotword bonus when enabled) of the top hypothesis.
    pub score: f64,
    /// Mean emission probability across emitted tokens in `[0.0, 1.0]` (`0.0` if empty).
    pub mean_token_confidence: f64,
    /// Exact frame-aligned word timestamps for the top hypothesis.
    pub words: Vec<WordTimestamp>,
    /// Top decoded hypotheses `(text, score)` sorted by descending score (up to `beam_width`).
    pub nbest: Vec<(String, f64)>,
}

/// Numerically stable `ln(exp(a) + exp(b))` that handles `-inf` without producing `NaN`.
///
/// Returns `b` when `a == -inf`, `a` when `b == -inf`, `-inf` when both are `-inf`,
/// `+inf` when either finite-paired operand is `+inf`, and `NaN` if either operand is `NaN`.
#[must_use]
pub fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() && a.is_sign_negative() {
        return b;
    }
    if b.is_infinite() && b.is_sign_negative() {
        return a;
    }
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    let max_val = a.max(b);
    let diff = (a - b).abs();
    max_val + (-diff).exp().ln_1p()
}

/// Compute numerically stable `log_softmax` for a single frame of raw acoustic logits.
///
/// # Errors
///
/// Returns [`TextError::InvalidParameter`] if `logits` is empty, exceeds [`MAX_CTC_VOCAB`],
/// or contains any non-finite value (`NaN`, `+inf`, or `-inf`).
pub fn log_softmax_frame(logits: &[f64]) -> Result<Vec<f64>, TextError> {
    if logits.is_empty() {
        return Err(TextError::InvalidParameter {
            name: "logits",
            detail: "frame logits must not be empty".to_owned(),
        });
    }
    if logits.len() > MAX_CTC_VOCAB {
        return Err(TextError::InvalidParameter {
            name: "logits",
            detail: format!(
                "frame class count {} exceeds MAX_CTC_VOCAB={MAX_CTC_VOCAB}",
                logits.len()
            ),
        });
    }

    let mut max_val = f64::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            return Err(TextError::InvalidParameter {
                name: "logits",
                detail: format!("non-finite logit at index {idx}: {val}"),
            });
        }
        if val > max_val {
            max_val = val;
        }
    }

    let mut sum_exp = 0.0_f64;
    for &val in logits {
        sum_exp += (val - max_val).exp();
    }
    let log_norm = max_val + sum_exp.ln();

    let mut out = Vec::with_capacity(logits.len());
    for &val in logits {
        let lp = (val - log_norm).min(0.0);
        out.push(if lp.is_finite() {
            lp.max(MIN_FINITE_LOG_PROB)
        } else {
            MIN_FINITE_LOG_PROB
        });
    }
    Ok(out)
}

/// Perform CTC greedy argmax decoding with exact frame-to-word timestamp reconstruction.
///
/// Supports both inclusive-blank (`num_classes == vocab.len()`, `blank_id < vocab.len()`)
/// and `NeMo` / `Quraq-Stream-0.6B` trailing-blank (`num_classes == vocab.len() + 1`,
/// `blank_id == vocab.len()`) layouts.
///
/// Collapses consecutive identical tokens and removes `blank_id` while tracking
/// `(start_frame, end_frame, peak_prob)` for every emitted `SentencePiece` token.
/// Handles `\u{2581}` (`▁`) word boundaries and `<0xXX>` byte-fallback pieces safely
/// (using lossy UTF-8 decoding for malformed byte sequences).
///
/// # Errors
///
/// Returns [`TextError::InvalidParameter`] if `vocab` / `blank_id` / frame width do not match
/// a valid CTC layout, `num_classes` is outside `1..=MAX_CTC_VOCAB`, `frame_duration_s` is
/// non-finite or outside `(0.0, MAX_FRAME_DURATION_S]`, frame count exceeds
/// [`MAX_CTC_FRAMES`], `frames * num_classes` overflows or exceeds [`MAX_CTC_CELLS`],
/// any frame has a mismatched width, or logits/log-probabilities contain invalid values.
pub fn ctc_greedy_with_timestamps(
    log_probs_or_logits: &[Vec<f64>],
    vocab: &[String],
    blank_id: usize,
    frame_duration_s: f64,
    is_log_probs: bool,
) -> Result<CtcDecodeResult, TextError> {
    let num_classes = resolve_num_classes(log_probs_or_logits, vocab.len(), blank_id)?;
    validate_frame_duration(frame_duration_s)?;
    let log_probs = prepare_log_probs(log_probs_or_logits, num_classes, is_log_probs)?;
    Ok(greedy_decode_prepared(
        &log_probs,
        vocab,
        blank_id,
        frame_duration_s,
    ))
}

/// Perform Graves/Hannun CTC prefix beam search with optional [`HotwordTrie`] boosting
/// and exact frame-to-word timestamp alignment.
///
/// Supports both inclusive-blank (`num_classes == vocab.len()`, `blank_id < vocab.len()`)
/// and `NeMo` / `Quraq-Stream-0.6B` trailing-blank (`num_classes == vocab.len() + 1`,
/// `blank_id == vocab.len()`) layouts.
///
/// Maintains `(p_blank, p_non_blank)` in log-space for every prefix in a compact
/// prefix-tree arena, prunes each frame's non-blank expansion to `config.top_k_per_frame`,
/// and retains the top `config.beam_width` prefixes after each frame.
///
/// When `hotwords` is `Some(trie)` and `config.hotword_weight > 0.0`, candidate prefixes
/// receive `+ config.hotword_weight * boost` for each word matched by `trie` and matched
/// hotword surfaces are canonicalized in the final output.
///
/// When `config.beam_width == 1` and hotword boosting is inactive (`hotwords.is_none()` or
/// `config.hotword_weight == 0.0`), results match [`ctc_greedy_with_timestamps`] exactly.
///
/// # Errors
///
/// Returns [`TextError::InvalidParameter`] if `vocab` / `blank_id` / frame width do not match
/// a valid CTC layout, `config` fails validation, frame count exceeds [`MAX_CTC_FRAMES`],
/// `frames * num_classes` overflows or exceeds [`MAX_CTC_CELLS`], any frame width differs
/// from `num_classes`, or logits/log-probabilities are invalid.
pub fn ctc_prefix_beam_search(
    log_probs_or_logits: &[Vec<f64>],
    vocab: &[String],
    config: &CtcBeamConfig,
    hotwords: Option<&HotwordTrie>,
    is_log_probs: bool,
) -> Result<CtcDecodeResult, TextError> {
    let num_classes = resolve_num_classes(log_probs_or_logits, vocab.len(), config.blank_id)?;
    config.validate(num_classes)?;
    let log_probs = prepare_log_probs(log_probs_or_logits, num_classes, is_log_probs)?;

    let active_hotwords = hotwords.filter(|_| config.hotword_weight > 0.0);
    if config.beam_width == 1 && active_hotwords.is_none() {
        return Ok(greedy_decode_prepared(
            &log_probs,
            vocab,
            config.blank_id,
            config.frame_duration_s,
        ));
    }

    if log_probs.is_empty() {
        return Ok(empty_decode_result());
    }

    let (arena, ranked_beams) = run_prefix_beam_search(&log_probs, vocab, config, active_hotwords);
    let Some(winner) = ranked_beams.first() else {
        return Ok(empty_decode_result());
    };

    let winner_prefix = arena.reconstruct(winner.prefix_id);
    let emitted = align_prefix_to_frames(&log_probs, &winner_prefix, config.blank_id);
    let words = build_words_from_emitted(&emitted, vocab, config.frame_duration_s, active_hotwords);
    let text = join_words(&words);
    let mean_token_confidence = compute_mean_confidence(&emitted);

    let nbest = ranked_beams
        .iter()
        .take(config.beam_width)
        .map(|cand| {
            let prefix = arena.reconstruct(cand.prefix_id);
            let cand_text = decode_prefix_text(&prefix, vocab, active_hotwords);
            (cand_text, sanitize_score(cand.total_score()))
        })
        .collect();

    Ok(CtcDecodeResult {
        token_ids: winner_prefix,
        text,
        score: sanitize_score(winner.total_score()),
        mean_token_confidence,
        words,
        nbest,
    })
}

fn validate_num_classes_and_blank(num_classes: usize, blank_id: usize) -> Result<(), TextError> {
    if num_classes == 0 || num_classes > MAX_CTC_VOCAB {
        return Err(TextError::InvalidParameter {
            name: "vocab",
            detail: format!("num_classes must be in 1..={MAX_CTC_VOCAB}, got {num_classes}"),
        });
    }
    if blank_id >= num_classes {
        return Err(TextError::InvalidParameter {
            name: "blank_id",
            detail: format!("blank_id {blank_id} is out of bounds for num_classes {num_classes}"),
        });
    }
    Ok(())
}

fn resolve_num_classes(
    frames: &[Vec<f64>],
    vocab_len: usize,
    blank_id: usize,
) -> Result<usize, TextError> {
    if vocab_len == 0 {
        return Err(TextError::InvalidParameter {
            name: "vocab",
            detail: "vocab must not be empty".to_owned(),
        });
    }

    let num_classes = match frames.first() {
        Some(first_frame) => first_frame.len(),
        None => {
            if blank_id == vocab_len {
                vocab_len.saturating_add(1)
            } else {
                vocab_len
            }
        }
    };

    validate_num_classes_and_blank(num_classes, blank_id)?;

    let valid_inclusive = num_classes == vocab_len && blank_id < num_classes;
    let valid_nemo_trailing =
        vocab_len.checked_add(1) == Some(num_classes) && blank_id == vocab_len;

    if !valid_inclusive && !valid_nemo_trailing {
        return Err(TextError::InvalidParameter {
            name: "logits",
            detail: format!(
                "incompatible CTC layout: num_classes={num_classes}, vocab_len={vocab_len}, \
                 blank_id={blank_id} (expected num_classes == vocab_len with blank_id < vocab_len, \
                 or num_classes == vocab_len + 1 with blank_id == vocab_len)"
            ),
        });
    }

    Ok(num_classes)
}

fn validate_frame_duration(frame_duration_s: f64) -> Result<(), TextError> {
    if !frame_duration_s.is_finite()
        || frame_duration_s <= 0.0
        || frame_duration_s > MAX_FRAME_DURATION_S
    {
        return Err(TextError::InvalidParameter {
            name: "frame_duration_s",
            detail: format!(
                "frame_duration_s must be finite and in (0.0, {MAX_FRAME_DURATION_S}], \
                 got {frame_duration_s}"
            ),
        });
    }
    Ok(())
}

fn sanitize_score(score: f64) -> f64 {
    if score.is_finite() { score } else { 0.0 }
}

fn prepare_log_probs(
    frames: &[Vec<f64>],
    num_classes: usize,
    is_log_probs: bool,
) -> Result<Vec<Vec<f64>>, TextError> {
    if frames.len() > MAX_CTC_FRAMES {
        return Err(TextError::InvalidParameter {
            name: "logits",
            detail: format!(
                "frame count {} exceeds MAX_CTC_FRAMES={MAX_CTC_FRAMES}",
                frames.len()
            ),
        });
    }
    let cells = frames.len().checked_mul(num_classes);
    if !matches!(cells, Some(c) if c <= MAX_CTC_CELLS) {
        return Err(TextError::InvalidParameter {
            name: "logits",
            detail: format!(
                "CTC matrix {}x{} exceeds MAX_CTC_CELLS={MAX_CTC_CELLS}",
                frames.len(),
                num_classes
            ),
        });
    }

    let mut out = Vec::with_capacity(frames.len());
    for (frame_idx, frame) in frames.iter().enumerate() {
        if frame.len() != num_classes {
            return Err(TextError::InvalidParameter {
                name: "logits",
                detail: format!(
                    "frame {frame_idx} has length {}, expected num_classes {num_classes}",
                    frame.len()
                ),
            });
        }
        if is_log_probs {
            let mut row = Vec::with_capacity(num_classes);
            let mut has_finite = false;
            for (tok_idx, &val) in frame.iter().enumerate() {
                if val.is_nan() || val > LOG_PROB_POS_EPS {
                    return Err(TextError::InvalidParameter {
                        name: "logits",
                        detail: format!(
                            "invalid log-probability at frame {frame_idx}, token {tok_idx}: {val}"
                        ),
                    });
                }
                if val.is_finite() {
                    has_finite = true;
                    row.push(val.clamp(MIN_FINITE_LOG_PROB, 0.0));
                } else {
                    // Exact -inf represents an impossible transition.
                    row.push(f64::NEG_INFINITY);
                }
            }
            if !has_finite {
                return Err(TextError::InvalidParameter {
                    name: "logits",
                    detail: format!("frame {frame_idx} contains no finite log-probabilities"),
                });
            }
            out.push(row);
        } else {
            out.push(log_softmax_frame(frame)?);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct EmittedToken {
    token_id: usize,
    start_frame: usize,
    end_frame: usize,
    peak_prob: f64,
}

fn empty_decode_result() -> CtcDecodeResult {
    CtcDecodeResult {
        token_ids: Vec::new(),
        text: String::new(),
        score: 0.0,
        mean_token_confidence: 0.0,
        words: Vec::new(),
        nbest: vec![(String::new(), 0.0)],
    }
}

fn greedy_decode_prepared(
    log_probs: &[Vec<f64>],
    vocab: &[String],
    blank_id: usize,
    frame_duration_s: f64,
) -> CtcDecodeResult {
    if log_probs.is_empty() {
        return empty_decode_result();
    }

    let mut total_score = 0.0_f64;
    let mut emitted: Vec<EmittedToken> = Vec::new();
    let mut prev_id: Option<usize> = None;

    for (frame_idx, frame) in log_probs.iter().enumerate() {
        let mut best_id = 0usize;
        let mut best_lp = f64::NEG_INFINITY;
        for (tok_idx, &lp) in frame.iter().enumerate() {
            if lp > best_lp {
                best_lp = lp;
                best_id = tok_idx;
            }
        }
        total_score += best_lp;
        let prob = best_lp.exp().clamp(0.0, 1.0);

        if best_id == blank_id {
            prev_id = Some(blank_id);
            continue;
        }

        if prev_id == Some(best_id) {
            if let Some(last) = emitted.last_mut() {
                last.end_frame = frame_idx;
                if prob > last.peak_prob {
                    last.peak_prob = prob;
                }
            }
        } else {
            emitted.push(EmittedToken {
                token_id: best_id,
                start_frame: frame_idx,
                end_frame: frame_idx,
                peak_prob: prob,
            });
        }
        prev_id = Some(best_id);
    }

    let token_ids: Vec<usize> = emitted.iter().map(|t| t.token_id).collect();
    let words = build_words_from_emitted(&emitted, vocab, frame_duration_s, None);
    let text = join_words(&words);
    let mean_token_confidence = compute_mean_confidence(&emitted);
    let score = sanitize_score(total_score);
    let nbest = vec![(text.clone(), score)];

    CtcDecodeResult {
        token_ids,
        text,
        score,
        mean_token_confidence,
        words,
        nbest,
    }
}

#[derive(Debug, Clone, Default)]
struct HotwordPrefixState {
    completed_bonus: f64,
    trailing_bytes: Vec<u8>,
    trailing_bonus: f64,
    trailing_overflowed: bool,
}

impl HotwordPrefixState {
    fn total_bonus(&self) -> f64 {
        self.completed_bonus + self.trailing_bonus
    }

    fn push_trailing_bytes(&mut self, bytes: &[u8]) {
        if self.trailing_overflowed {
            return;
        }
        if self.trailing_bytes.len().saturating_add(bytes.len()) > MAX_TOKEN_BYTES {
            self.trailing_bytes.clear();
            self.trailing_overflowed = true;
            self.trailing_bonus = 0.0;
        } else {
            self.trailing_bytes.extend_from_slice(bytes);
        }
    }

    fn advance(&self, piece: &str, trie: &HotwordTrie, weight: f64) -> Self {
        let mut next = Self {
            completed_bonus: self.completed_bonus,
            trailing_bytes: self.trailing_bytes.clone(),
            trailing_bonus: self.trailing_bonus,
            trailing_overflowed: self.trailing_overflowed,
        };
        if is_control_piece(piece) {
            return next;
        }
        if let Some(byte) = parse_byte_fallback(piece) {
            if byte == 0 {
                return next;
            }
            if byte.is_ascii_whitespace() {
                next.flush_trailing(trie, weight);
            } else {
                next.push_trailing_bytes(&[byte]);
            }
        } else {
            let mut first = true;
            for segment in piece.split(|c: char| c == '\u{2581}' || c.is_whitespace()) {
                if !first {
                    next.flush_trailing(trie, weight);
                }
                first = false;
                if segment.contains('\0') {
                    let clean: String = segment.chars().filter(|&c| c != '\0').collect();
                    if !clean.is_empty() {
                        next.push_trailing_bytes(clean.as_bytes());
                    }
                } else if !segment.is_empty() {
                    next.push_trailing_bytes(segment.as_bytes());
                }
            }
        }
        next.trailing_bonus = if next.trailing_overflowed || next.trailing_bytes.is_empty() {
            0.0
        } else {
            let word = String::from_utf8_lossy(&next.trailing_bytes);
            weight * match_word_boost(trie, &word)
        };
        next
    }

    fn flush_trailing(&mut self, trie: &HotwordTrie, weight: f64) {
        if self.trailing_overflowed {
            self.trailing_overflowed = false;
            self.trailing_bytes.clear();
            return;
        }
        if !self.trailing_bytes.is_empty() {
            let word = String::from_utf8_lossy(&self.trailing_bytes);
            self.completed_bonus += weight * match_word_boost(trie, &word);
            self.trailing_bytes.clear();
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PrefixNode {
    parent: Option<usize>,
    token: usize,
}

#[derive(Debug)]
struct PrefixArena {
    nodes: Vec<PrefixNode>,
    edges: HashMap<(usize, usize), usize>,
}

impl PrefixArena {
    fn new() -> Self {
        Self {
            nodes: vec![PrefixNode {
                parent: None,
                token: 0,
            }],
            edges: HashMap::new(),
        }
    }

    fn intern(&mut self, parent_id: usize, tok_id: usize) -> usize {
        if let Some(&existing) = self.edges.get(&(parent_id, tok_id)) {
            return existing;
        }
        let next_id = self.nodes.len();
        self.nodes.push(PrefixNode {
            parent: Some(parent_id),
            token: tok_id,
        });
        self.edges.insert((parent_id, tok_id), next_id);
        next_id
    }

    fn last_token(&self, prefix_id: usize) -> Option<usize> {
        let node = self.nodes.get(prefix_id)?;
        node.parent.map(|_| node.token)
    }

    fn reconstruct(&self, mut prefix_id: usize) -> Vec<usize> {
        let mut tokens = Vec::new();
        while let Some(node) = self.nodes.get(prefix_id) {
            let Some(parent) = node.parent else {
                break;
            };
            tokens.push(node.token);
            prefix_id = parent;
        }
        tokens.reverse();
        tokens
    }

    fn compact_tail(&mut self, prev_len: usize, survivors: &mut [RankedBeam]) {
        if self.nodes.len() <= prev_len {
            return;
        }
        for node in &self.nodes[prev_len..] {
            if let Some(parent) = node.parent {
                self.edges.remove(&(parent, node.token));
            }
        }
        let mut kept: Vec<(usize, Option<usize>, usize)> = Vec::new();
        for (beam_idx, cand) in survivors.iter().enumerate() {
            if cand.prefix_id >= prev_len {
                let node = self.nodes[cand.prefix_id];
                kept.push((beam_idx, node.parent, node.token));
            }
        }
        self.nodes.truncate(prev_len);
        for (beam_idx, parent, token) in kept {
            let new_id = self.nodes.len();
            self.nodes.push(PrefixNode { parent, token });
            if let Some(p) = parent {
                self.edges.insert((p, token), new_id);
            }
            survivors[beam_idx].prefix_id = new_id;
        }
    }
}

#[derive(Debug, Clone)]
struct BeamEntry {
    p_blank: f64,
    p_non_blank: f64,
    hw: HotwordPrefixState,
}

impl BeamEntry {
    fn ctc_total(&self) -> f64 {
        log_sum_exp(self.p_blank, self.p_non_blank)
    }

    fn total_score(&self) -> f64 {
        self.ctc_total() + self.hw.total_bonus()
    }
}

#[derive(Debug, Clone)]
struct RankedBeam {
    prefix_id: usize,
    entry: BeamEntry,
}

impl RankedBeam {
    fn total_score(&self) -> f64 {
        self.entry.total_score()
    }
}

fn select_top_k_non_blank(frame: &[f64], blank_id: usize, top_k: usize) -> Vec<(usize, f64)> {
    let mut candidates: Vec<(usize, f64)> = frame
        .iter()
        .enumerate()
        .filter(|&(idx, &lp)| idx != blank_id && !(lp.is_infinite() && lp.is_sign_negative()))
        .map(|(idx, &lp)| (idx, lp))
        .collect();

    let cmp = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

    if candidates.len() > top_k {
        candidates.select_nth_unstable_by(top_k - 1, cmp);
        candidates.truncate(top_k);
        candidates.sort_unstable_by(cmp);
    } else {
        candidates.sort_unstable_by(cmp);
    }
    candidates
}

fn run_prefix_beam_search(
    log_probs: &[Vec<f64>],
    vocab: &[String],
    config: &CtcBeamConfig,
    hotwords: Option<&HotwordTrie>,
) -> (PrefixArena, Vec<RankedBeam>) {
    let mut arena = PrefixArena::new();
    let mut beam: Vec<RankedBeam> = vec![RankedBeam {
        prefix_id: 0,
        entry: BeamEntry {
            p_blank: 0.0,
            p_non_blank: f64::NEG_INFINITY,
            hw: HotwordPrefixState::default(),
        },
    }];

    let mut next_beam: HashMap<usize, BeamEntry> = HashMap::new();

    for frame in log_probs {
        next_beam.clear();
        let prev_arena_len = arena.nodes.len();
        let lp_blank = frame[config.blank_id];
        let top_k = select_top_k_non_blank(frame, config.blank_id, config.top_k_per_frame);

        for cand in &beam {
            let p_total = cand.entry.ctc_total();

            // 1. Blank transition: stays on the same prefix.
            if !(lp_blank.is_infinite() && lp_blank.is_sign_negative()) {
                let target = next_beam
                    .entry(cand.prefix_id)
                    .or_insert_with(|| BeamEntry {
                        p_blank: f64::NEG_INFINITY,
                        p_non_blank: f64::NEG_INFINITY,
                        hw: cand.entry.hw.clone(),
                    });
                target.p_blank = log_sum_exp(target.p_blank, p_total + lp_blank);
            }

            let last_tok = arena.last_token(cand.prefix_id);

            // 2. Non-blank top-k transitions.
            for &(tok_id, lp_tok) in &top_k {
                let piece = vocab.get(tok_id).map_or("", String::as_str);
                if last_tok == Some(tok_id) {
                    // Repeat without intervening blank stays on the same prefix.
                    if !(cand.entry.p_non_blank.is_infinite()
                        && cand.entry.p_non_blank.is_sign_negative())
                    {
                        let same = next_beam
                            .entry(cand.prefix_id)
                            .or_insert_with(|| BeamEntry {
                                p_blank: f64::NEG_INFINITY,
                                p_non_blank: f64::NEG_INFINITY,
                                hw: cand.entry.hw.clone(),
                            });
                        same.p_non_blank =
                            log_sum_exp(same.p_non_blank, cand.entry.p_non_blank + lp_tok);
                    }

                    // Repeat separated by a blank extends the prefix with a second `tok_id`.
                    if !(cand.entry.p_blank.is_infinite() && cand.entry.p_blank.is_sign_negative())
                    {
                        let ext_id = arena.intern(cand.prefix_id, tok_id);
                        let target = next_beam.entry(ext_id).or_insert_with(|| BeamEntry {
                            p_blank: f64::NEG_INFINITY,
                            p_non_blank: f64::NEG_INFINITY,
                            hw: advance_hw(&cand.entry.hw, piece, hotwords, config),
                        });
                        target.p_non_blank =
                            log_sum_exp(target.p_non_blank, cand.entry.p_blank + lp_tok);
                    }
                } else {
                    let ext_id = arena.intern(cand.prefix_id, tok_id);
                    let target = next_beam.entry(ext_id).or_insert_with(|| BeamEntry {
                        p_blank: f64::NEG_INFINITY,
                        p_non_blank: f64::NEG_INFINITY,
                        hw: advance_hw(&cand.entry.hw, piece, hotwords, config),
                    });
                    target.p_non_blank = log_sum_exp(target.p_non_blank, p_total + lp_tok);
                }
            }
        }

        beam.clear();
        beam.extend(next_beam.drain().filter_map(|(prefix_id, entry)| {
            entry
                .total_score()
                .is_finite()
                .then_some(RankedBeam { prefix_id, entry })
        }));
        beam.sort_unstable_by(|a, b| {
            b.total_score()
                .total_cmp(&a.total_score())
                .then_with(|| a.prefix_id.cmp(&b.prefix_id))
        });
        beam.truncate(config.beam_width);
        arena.compact_tail(prev_arena_len, &mut beam);
    }

    (arena, beam)
}

fn advance_hw(
    parent: &HotwordPrefixState,
    piece: &str,
    hotwords: Option<&HotwordTrie>,
    config: &CtcBeamConfig,
) -> HotwordPrefixState {
    match hotwords {
        Some(trie) => parent.advance(piece, trie, config.hotword_weight),
        None => HotwordPrefixState::default(),
    }
}

fn align_prefix_to_frames(
    log_probs: &[Vec<f64>],
    token_ids: &[usize],
    blank_id: usize,
) -> Vec<EmittedToken> {
    if token_ids.is_empty() || log_probs.is_empty() {
        return Vec::new();
    }

    let num_frames = log_probs.len();
    let num_states = token_ids.len().saturating_mul(2).saturating_add(1);
    let dp_cells = num_frames.checked_mul(num_states);

    if matches!(dp_cells, Some(c) if c <= MAX_CTC_CELLS)
        && let Some(aligned) = viterbi_align_prefix(log_probs, token_ids, blank_id, num_states)
    {
        return aligned;
    }

    proportional_fallback_alignment(log_probs, token_ids)
}

fn viterbi_align_prefix(
    log_probs: &[Vec<f64>],
    token_ids: &[usize],
    blank_id: usize,
    num_states: usize,
) -> Option<Vec<EmittedToken>> {
    let num_frames = log_probs.len();
    let mut states = Vec::with_capacity(num_states);
    for &tok in token_ids {
        states.push(blank_id);
        states.push(tok);
    }
    states.push(blank_id);

    let mut dp_prev = vec![f64::NEG_INFINITY; num_states];
    let mut dp_curr = vec![f64::NEG_INFINITY; num_states];
    let mut bp = vec![0u8; num_frames * num_states];

    dp_prev[0] = log_probs[0][states[0]];
    if num_states > 1 {
        dp_prev[1] = log_probs[0][states[1]];
    }

    for (t, frame) in log_probs.iter().enumerate().skip(1) {
        let row_off = t * num_states;
        for s in 0..num_states {
            let emit = frame[states[s]];
            if emit.is_infinite() && emit.is_sign_negative() {
                dp_curr[s] = f64::NEG_INFINITY;
                bp[row_off + s] = 0;
                continue;
            }

            let mut best_prev = dp_prev[s];
            let mut best_step = 0u8;

            if s >= 1 && dp_prev[s - 1] > best_prev {
                best_prev = dp_prev[s - 1];
                best_step = 1;
            }
            if s >= 2 && s % 2 == 1 && states[s] != states[s - 2] && dp_prev[s - 2] > best_prev {
                best_prev = dp_prev[s - 2];
                best_step = 2;
            }

            if best_prev.is_infinite() && best_prev.is_sign_negative() {
                dp_curr[s] = f64::NEG_INFINITY;
                bp[row_off + s] = 0;
            } else {
                dp_curr[s] = best_prev + emit;
                bp[row_off + s] = best_step;
            }
        }
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    let last_tok_state = num_states - 2;
    let last_blk_state = num_states - 1;
    let mut cur_state = if dp_prev[last_blk_state] > dp_prev[last_tok_state] {
        last_blk_state
    } else {
        last_tok_state
    };
    if dp_prev[cur_state].is_infinite() && dp_prev[cur_state].is_sign_negative() {
        return None;
    }

    let mut path = vec![0usize; num_frames];
    for t in (0..num_frames).rev() {
        path[t] = cur_state;
        if t > 0 {
            let step = usize::from(bp[t * num_states + cur_state]);
            cur_state = cur_state.saturating_sub(step);
        }
    }

    let mut emitted = Vec::with_capacity(token_ids.len());
    let mut t = 0usize;
    while t < num_frames {
        let state_at_t = path[t];
        if state_at_t % 2 == 1 {
            let tok_idx = state_at_t / 2;
            let tok_id = token_ids[tok_idx];
            let start_frame = t;
            let mut end_frame = t;
            let mut peak_prob = log_probs[t][tok_id].exp().clamp(0.0, 1.0);
            t += 1;
            while t < num_frames && path[t] == state_at_t {
                end_frame = t;
                let prob = log_probs[t][tok_id].exp().clamp(0.0, 1.0);
                if prob > peak_prob {
                    peak_prob = prob;
                }
                t += 1;
            }
            emitted.push(EmittedToken {
                token_id: tok_id,
                start_frame,
                end_frame,
                peak_prob,
            });
        } else {
            t += 1;
        }
    }

    if emitted.len() != token_ids.len() {
        return None;
    }

    Some(emitted)
}

fn proportional_fallback_alignment(
    log_probs: &[Vec<f64>],
    token_ids: &[usize],
) -> Vec<EmittedToken> {
    let num_frames = log_probs.len();
    let num_tokens = token_ids.len();
    let mut emitted = Vec::with_capacity(num_tokens);

    for (idx, &tok_id) in token_ids.iter().enumerate() {
        let start = (idx.saturating_mul(num_frames)) / num_tokens;
        let end_excl = ((idx + 1).saturating_mul(num_frames)) / num_tokens;
        let clamped_start = start.min(num_frames - 1);
        let clamped_end = end_excl
            .saturating_sub(1)
            .max(clamped_start)
            .min(num_frames - 1);

        let mut peak_prob = 0.0_f64;
        for frame in &log_probs[clamped_start..=clamped_end] {
            let prob = frame[tok_id].exp().clamp(0.0, 1.0);
            if prob > peak_prob {
                peak_prob = prob;
            }
        }

        emitted.push(EmittedToken {
            token_id: tok_id,
            start_frame: clamped_start,
            end_frame: clamped_end,
            peak_prob,
        });
    }

    emitted
}

#[derive(Debug, Default)]
struct WordBuilder {
    bytes: Vec<u8>,
    start_frame: Option<usize>,
    end_frame: usize,
    prob_sum: f64,
    prob_count: usize,
}

impl WordBuilder {
    fn push_span(&mut self, bytes: &[u8], tok: EmittedToken) {
        self.bytes.extend_from_slice(bytes);
        if self.start_frame.is_none() {
            self.start_frame = Some(tok.start_frame);
        }
        self.end_frame = tok.end_frame;
        self.prob_sum += tok.peak_prob;
        self.prob_count += 1;
    }

    fn flush(
        &mut self,
        out: &mut Vec<WordTimestamp>,
        frame_duration_s: f64,
        hotwords: Option<&HotwordTrie>,
    ) {
        if self.bytes.is_empty() {
            return;
        }
        let raw_decoded = String::from_utf8_lossy(&self.bytes);
        let cleaned = if raw_decoded.contains('\0') {
            raw_decoded.replace('\0', "")
        } else {
            raw_decoded.into_owned()
        };
        let raw = cleaned.trim().to_owned();
        self.bytes.clear();

        let word = if raw.is_empty() {
            String::new()
        } else {
            match hotwords {
                Some(trie) => canonicalize_word(trie, &raw),
                None => raw,
            }
        };
        let start_frame = self.start_frame.take().unwrap_or(0);
        let end_frame = self.end_frame.max(start_frame);
        let confidence = if self.prob_count == 0 {
            0.0
        } else {
            (self.prob_sum / usize_to_f64(self.prob_count)).clamp(0.0, 1.0)
        };
        self.prob_sum = 0.0;
        self.prob_count = 0;

        if !word.is_empty() {
            out.push(WordTimestamp {
                word,
                start_s: usize_to_f64(start_frame) * frame_duration_s,
                end_s: usize_to_f64(end_frame + 1) * frame_duration_s,
                confidence,
            });
        }
    }
}

/// Return `true` if `piece` is a SentencePiece/CTC control token that must never leak into text.
fn is_control_piece(piece: &str) -> bool {
    let trimmed = piece.trim();
    trimmed.eq_ignore_ascii_case("<unk>")
        || trimmed.eq_ignore_ascii_case("<s>")
        || trimmed.eq_ignore_ascii_case("</s>")
        || trimmed.eq_ignore_ascii_case("<pad>")
        || trimmed.eq_ignore_ascii_case("<blk>")
        || trimmed.eq_ignore_ascii_case("<blank>")
}

fn build_words_from_emitted(
    emitted: &[EmittedToken],
    vocab: &[String],
    frame_duration_s: f64,
    hotwords: Option<&HotwordTrie>,
) -> Vec<WordTimestamp> {
    let mut words = Vec::new();
    let mut builder = WordBuilder::default();

    for &tok in emitted {
        let piece = vocab.get(tok.token_id).map_or("", String::as_str);
        if is_control_piece(piece) {
            continue;
        }
        if let Some(byte) = parse_byte_fallback(piece) {
            if byte == 0 {
                continue;
            }
            if byte.is_ascii_whitespace() {
                builder.flush(&mut words, frame_duration_s, hotwords);
            } else {
                builder.push_span(&[byte], tok);
            }
        } else {
            let mut first = true;
            for segment in piece.split(|c: char| c == '\u{2581}' || c.is_whitespace()) {
                if !first {
                    builder.flush(&mut words, frame_duration_s, hotwords);
                }
                first = false;
                if segment.contains('\0') {
                    let clean: String = segment.chars().filter(|&c| c != '\0').collect();
                    if !clean.is_empty() {
                        builder.push_span(clean.as_bytes(), tok);
                    }
                } else if !segment.is_empty() {
                    builder.push_span(segment.as_bytes(), tok);
                }
            }
        }
    }
    builder.flush(&mut words, frame_duration_s, hotwords);
    words
}

fn decode_prefix_text(
    prefix: &[usize],
    vocab: &[String],
    hotwords: Option<&HotwordTrie>,
) -> String {
    let mut words = Vec::new();
    let mut bytes = Vec::new();

    let flush_raw = |buf: &mut Vec<u8>, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let raw_decoded = String::from_utf8_lossy(buf);
        let cleaned = if raw_decoded.contains('\0') {
            raw_decoded.replace('\0', "")
        } else {
            raw_decoded.into_owned()
        };
        let raw = cleaned.trim().to_owned();
        buf.clear();
        if raw.is_empty() {
            return;
        }
        let word = match hotwords {
            Some(trie) => canonicalize_word(trie, &raw),
            None => raw,
        };
        if !word.is_empty() {
            out.push(word);
        }
    };

    for &tok_id in prefix {
        let piece = vocab.get(tok_id).map_or("", String::as_str);
        if is_control_piece(piece) {
            continue;
        }
        if let Some(byte) = parse_byte_fallback(piece) {
            if byte == 0 {
                continue;
            }
            if byte.is_ascii_whitespace() {
                flush_raw(&mut bytes, &mut words);
            } else {
                bytes.push(byte);
            }
        } else {
            let mut first = true;
            for segment in piece.split(|c: char| c == '\u{2581}' || c.is_whitespace()) {
                if !first {
                    flush_raw(&mut bytes, &mut words);
                }
                first = false;
                if segment.contains('\0') {
                    let clean: String = segment.chars().filter(|&c| c != '\0').collect();
                    if !clean.is_empty() {
                        bytes.extend_from_slice(clean.as_bytes());
                    }
                } else if !segment.is_empty() {
                    bytes.extend_from_slice(segment.as_bytes());
                }
            }
        }
    }
    flush_raw(&mut bytes, &mut words);
    words.join(" ")
}

fn join_words(words: &[WordTimestamp]) -> String {
    let mut out = String::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&w.word);
    }
    out
}

fn compute_mean_confidence(emitted: &[EmittedToken]) -> f64 {
    if emitted.is_empty() {
        return 0.0;
    }
    let sum: f64 = emitted.iter().map(|t| t.peak_prob).sum();
    (sum / usize_to_f64(emitted.len())).clamp(0.0, 1.0)
}

fn parse_byte_fallback(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() == 6
        && bytes[0] == b'<'
        && bytes[1] == b'0'
        && bytes[2] == b'x'
        && bytes[5] == b'>'
        && bytes[3].is_ascii_hexdigit()
        && bytes[4].is_ascii_hexdigit()
    {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

fn strip_wrapping_punct(chunk: &str) -> &str {
    let Some(first_word_byte) = chunk
        .char_indices()
        .find(|&(_, c)| c.is_alphanumeric())
        .map(|(i, _)| i)
    else {
        return "";
    };
    let last_word_end = chunk
        .char_indices()
        .rev()
        .find(|&(_, c)| c.is_alphanumeric())
        .map_or(chunk.len(), |(i, c)| i + c.len_utf8());
    &chunk[first_word_byte..last_word_end]
}

fn match_word_boost(trie: &HotwordTrie, raw_word: &str) -> f64 {
    if raw_word.is_empty() || raw_word.len() > MAX_TOKEN_BYTES {
        return 0.0;
    }
    if let Some(m) = trie.match_token(raw_word) {
        return f64::from(m.boost);
    }
    let nfc_word: String = raw_word.nfc().collect();
    let core = strip_wrapping_punct(&nfc_word);
    if core.is_empty() || core.len() == nfc_word.len() {
        return 0.0;
    }
    trie.match_token(core).map_or(0.0, |m| f64::from(m.boost))
}

fn canonicalize_word(trie: &HotwordTrie, raw_word: &str) -> String {
    if let Some(m) = trie.match_token(raw_word) {
        return m.replacement;
    }
    trie.canonicalize_text(raw_word).text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hotwords::HotwordEntry;

    fn str_vocab(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn log_sum_exp_handles_neg_inf_and_precision() {
        assert!(log_sum_exp(f64::NEG_INFINITY, f64::NEG_INFINITY).is_infinite());
        assert!(log_sum_exp(f64::NEG_INFINITY, f64::NEG_INFINITY).is_sign_negative());
        assert!((log_sum_exp(f64::NEG_INFINITY, -2.5) - (-2.5)).abs() < 1e-12);
        assert!((log_sum_exp(-2.5, f64::NEG_INFINITY) - (-2.5)).abs() < 1e-12);
        assert!((log_sum_exp(-1000.0, -1000.0) - (-1000.0 + std::f64::consts::LN_2)).abs() < 1e-12);
        assert!(log_sum_exp(f64::NAN, -1.0).is_nan());
    }

    #[test]
    fn log_softmax_frame_normalizes_and_rejects_invalid() -> Result<(), TextError> {
        let lp = log_softmax_frame(&[1.0, 2.0, 3.0])?;
        let prob_sum: f64 = lp.iter().map(|v| v.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-12);
        assert!(lp.iter().all(|&v| v <= 0.0));

        assert!(log_softmax_frame(&[]).is_err());
        assert!(log_softmax_frame(&[1.0, f64::NAN]).is_err());
        assert!(log_softmax_frame(&[1.0, f64::INFINITY]).is_err());
        assert!(log_softmax_frame(&[1.0, f64::NEG_INFINITY]).is_err());
        Ok(())
    }

    #[test]
    fn greedy_ctc_collapse_and_exact_word_timestamps() -> Result<(), TextError> {
        // Vocab: 0=blank, 1=▁сә, 2=лем, 3=▁әлем
        let vocab = str_vocab(&["<blk>", "\u{2581}сә", "лем", "\u{2581}әлем"]);
        // Frame sequence: [blk, ▁сә, ▁сә, лем, blk, ▁әлем, blk]
        let frames = vec![
            vec![5.0, 0.0, 0.0, 0.0], // 0: blk
            vec![0.0, 6.0, 0.0, 0.0], // 1: ▁сә
            vec![0.0, 4.0, 0.0, 0.0], // 2: ▁сә (collapsed)
            vec![0.0, 0.0, 6.0, 0.0], // 3: лем
            vec![5.0, 0.0, 0.0, 0.0], // 4: blk
            vec![0.0, 0.0, 0.0, 6.0], // 5: ▁әлем
            vec![5.0, 0.0, 0.0, 0.0], // 6: blk
        ];

        let res = ctc_greedy_with_timestamps(&frames, &vocab, 0, 0.08, false)?;
        assert_eq!(res.token_ids, vec![1, 2, 3]);
        assert_eq!(res.text, "сәлем әлем");
        assert_eq!(res.words.len(), 2);
        assert_eq!(res.words[0].word, "сәлем");
        assert!((res.words[0].start_s - 0.08).abs() < 1e-12);
        assert!((res.words[0].end_s - 0.32).abs() < 1e-12);
        assert_eq!(res.words[1].word, "әлем");
        assert!((res.words[1].start_s - 0.40).abs() < 1e-12);
        assert!((res.words[1].end_s - 0.48).abs() < 1e-12);
        assert!(res.mean_token_confidence > 0.98 && res.mean_token_confidence <= 1.0);
        Ok(())
    }

    #[test]
    fn nemo_trailing_blank_layout_supported_in_greedy_and_beam() -> Result<(), TextError> {
        // NeMo / Quraq-Stream-0.6B layout: vocab has V=3 tokens (0, 1, 2), blank_id == V == 3,
        // logits have width V + 1 == 4.
        let vocab = str_vocab(&["\u{2581}сә", "лем", "\u{2581}әлем"]);
        let blank_id = vocab.len();
        let frames = vec![
            vec![0.0, 0.0, 0.0, 5.0], // 0: blk (id=3)
            vec![6.0, 0.0, 0.0, 0.0], // 1: ▁сә (id=0)
            vec![0.0, 6.0, 0.0, 0.0], // 2: лем (id=1)
            vec![0.0, 0.0, 0.0, 5.0], // 3: blk (id=3)
            vec![0.0, 0.0, 6.0, 0.0], // 4: ▁әлем (id=2)
        ];

        let greedy = ctc_greedy_with_timestamps(&frames, &vocab, blank_id, 0.08, false)?;
        assert_eq!(greedy.token_ids, vec![0, 1, 2]);
        assert_eq!(greedy.text, "сәлем әлем");
        assert_eq!(greedy.words.len(), 2);

        let beam =
            ctc_prefix_beam_search(&frames, &vocab, &CtcBeamConfig::new(blank_id), None, false)?;
        assert_eq!(beam.token_ids, vec![0, 1, 2]);
        assert_eq!(beam.text, "сәлем әлем");
        assert_eq!(beam.words.len(), 2);

        // Width V + 1 with blank_id != V MUST be rejected.
        assert!(ctc_greedy_with_timestamps(&frames, &vocab, 0, 0.08, false).is_err());
        assert!(
            ctc_prefix_beam_search(&frames, &vocab, &CtcBeamConfig::new(0), None, false).is_err()
        );
        Ok(())
    }

    #[test]
    fn byte_fallback_utf8_and_malformed_lossy_decode() -> Result<(), TextError> {
        // Cyrillic 'а' = [0xD0, 0xB0]; malformed 0xFF should lossy-decode to U+FFFD without panic.
        let vocab = str_vocab(&["<blk>", "\u{2581}", "<0xD0>", "<0xB0>", "<0xFF>"]);
        let frames = vec![
            vec![0.0, 5.0, 0.0, 0.0, 0.0], // ▁
            vec![0.0, 0.0, 5.0, 0.0, 0.0], // <0xD0>
            vec![0.0, 0.0, 0.0, 5.0, 0.0], // <0xB0>
            vec![0.0, 5.0, 0.0, 0.0, 0.0], // ▁
            vec![0.0, 0.0, 0.0, 0.0, 5.0], // <0xFF>
        ];

        let res = ctc_greedy_with_timestamps(&frames, &vocab, 0, 0.1, false)?;
        assert_eq!(res.words.len(), 2);
        assert_eq!(res.words[0].word, "а");
        assert_eq!(res.words[1].word, "\u{FFFD}");
        assert_eq!(res.text, "а \u{FFFD}");
        Ok(())
    }

    #[test]
    fn beam_search_merges_paths_and_beats_greedy_when_marginal_mass_higher() -> Result<(), TextError>
    {
        let vocab = str_vocab(&["<blk>", "\u{2581}a", "\u{2581}b"]);
        let log_probs = vec![
            vec![0.20_f64.ln(), 0.35_f64.ln(), 0.45_f64.ln()],
            vec![0.50_f64.ln(), 0.45_f64.ln(), 0.05_f64.ln()],
        ];

        let greedy = ctc_greedy_with_timestamps(&log_probs, &vocab, 0, 0.08, true)?;
        assert_eq!(greedy.text, "b");

        let cfg_b1 = CtcBeamConfig {
            blank_id: 0,
            beam_width: 1,
            top_k_per_frame: 4,
            frame_duration_s: 0.08,
            hotword_weight: 0.0,
        };
        let beam1 = ctc_prefix_beam_search(&log_probs, &vocab, &cfg_b1, None, true)?;
        assert_eq!(beam1, greedy);

        let cfg_b4 = CtcBeamConfig {
            beam_width: 4,
            ..cfg_b1
        };
        let beam4 = ctc_prefix_beam_search(&log_probs, &vocab, &cfg_b4, None, true)?;
        assert_eq!(beam4.text, "a");
        assert!((beam4.score.exp() - 0.4225).abs() < 1e-9);
        assert_eq!(beam4.words.len(), 1);
        assert_eq!(beam4.words[0].word, "a");
        assert!(beam4.nbest.len() >= 2);
        Ok(())
    }

    #[test]
    fn beam_search_hotword_boost_promotes_and_canonicalizes() -> Result<(), TextError> {
        let vocab = str_vocab(&["<blk>", "\u{2581}каспи", "\u{2581}каска", "ден"]);
        // Acoustically "каскаден" slightly beats "каспиден", but HotwordTrie boosts "каспиден" -> "Kaspi-ден".
        let log_probs = vec![
            vec![0.05_f64.ln(), 0.45_f64.ln(), 0.49_f64.ln(), 0.01_f64.ln()],
            vec![0.05_f64.ln(), 0.01_f64.ln(), 0.01_f64.ln(), 0.93_f64.ln()],
        ];

        let mut trie = HotwordTrie::new();
        trie.insert(&HotwordEntry {
            canonical: "Kaspi".to_owned(),
            aliases: vec!["каспи".to_owned()],
            boost: 4.0,
            hyphenate_suffix: true,
        })?;

        let cfg_no_hw = CtcBeamConfig::new(0);
        let baseline = ctc_prefix_beam_search(&log_probs, &vocab, &cfg_no_hw, None, true)?;
        assert_eq!(baseline.text, "каскаден");

        let cfg_hw = CtcBeamConfig {
            hotword_weight: 1.5,
            ..cfg_no_hw
        };
        let boosted = ctc_prefix_beam_search(&log_probs, &vocab, &cfg_hw, Some(&trie), true)?;
        assert_eq!(boosted.text, "Kaspi-ден");
        assert_eq!(boosted.words.len(), 1);
        assert_eq!(boosted.words[0].word, "Kaspi-ден");
        assert!((boosted.words[0].start_s - 0.0).abs() < 1e-12);
        assert!((boosted.words[0].end_s - 0.16).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn hotword_trailing_overflow_guard_resets_at_next_word() -> Result<(), TextError> {
        let mut trie = HotwordTrie::new();
        trie.insert(&HotwordEntry {
            canonical: "Kaspi".to_owned(),
            aliases: vec!["каспи".to_owned()],
            boost: 4.0,
            hyphenate_suffix: true,
        })?;

        let huge_piece = "a".repeat(MAX_TOKEN_BYTES + 16);
        let s0 = HotwordPrefixState::default();
        let s1 = s0.advance(&huge_piece, &trie, 1.5);
        assert!(s1.trailing_overflowed);
        assert_eq!(s1.trailing_bytes, Vec::<u8>::new());
        assert!((s1.total_bonus() - 0.0).abs() < 1e-12);

        // Next word boundary resets overflow flag and scores subsequent hotword normally.
        let s2 = s1.advance("\u{2581}каспиден", &trie, 1.5);
        assert!(!s2.trailing_overflowed);
        assert!((s2.total_bonus() - 6.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn control_tokens_and_nul_bytes_filtered_in_greedy_beam_and_hotwords() -> Result<(), TextError>
    {
        // Vocab includes SentencePiece control tokens (mixed case), <0x00> NUL fallback,
        // and an embedded literal NUL inside a piece.
        let vocab = str_vocab(&[
            "<blk>",
            "<s>",
            "<UNK>",
            "\u{2581}каспи",
            "<pad>",
            "<0x00>",
            "ден\0",
            "<BLANK>",
            "</s>",
            "\u{2581}әлем",
        ]);
        let n_classes = vocab.len();
        let make_frame = |winner: usize| -> Vec<f64> {
            let mut row = vec![-10.0; n_classes];
            row[winner] = 0.0;
            row
        };

        // Sequence: <s> <UNK> ▁каспи <pad> <0x00> ден\0 <BLANK> ▁әлем </s>
        let frames = vec![
            make_frame(1), // <s>
            make_frame(2), // <UNK>
            make_frame(3), // ▁каспи
            make_frame(4), // <pad>
            make_frame(5), // <0x00>
            make_frame(6), // ден\0
            make_frame(7), // <BLANK>
            make_frame(9), // ▁әлем
            make_frame(8), // </s>
        ];

        let greedy = ctc_greedy_with_timestamps(&frames, &vocab, 0, 0.08, false)?;
        assert_eq!(greedy.text, "каспиден әлем");
        assert_eq!(greedy.words.len(), 2);
        assert_eq!(greedy.words[0].word, "каспиден");
        assert_eq!(greedy.words[1].word, "әлем");
        assert!(!greedy.text.contains('\0'));
        assert!(greedy.words.iter().all(|w| !w.word.contains('\0')));

        let mut trie = HotwordTrie::new();
        trie.insert(&HotwordEntry {
            canonical: "Kaspi".to_owned(),
            aliases: vec!["каспи".to_owned()],
            boost: 4.0,
            hyphenate_suffix: true,
        })?;
        let cfg = CtcBeamConfig {
            blank_id: 0,
            beam_width: 4,
            top_k_per_frame: 4,
            frame_duration_s: 0.08,
            hotword_weight: 1.5,
        };
        let beam = ctc_prefix_beam_search(&frames, &vocab, &cfg, Some(&trie), false)?;
        assert_eq!(beam.text, "Kaspi-ден әлем");
        assert_eq!(beam.words.len(), 2);
        assert_eq!(beam.words[0].word, "Kaspi-ден");
        assert_eq!(beam.words[1].word, "әлем");
        assert!(beam.nbest.iter().all(|(t, _)| {
            !t.contains('\0')
                && !t.contains("<unk>")
                && !t.contains("<UNK>")
                && !t.contains("<s>")
                && !t.contains("</s>")
                && !t.contains("<pad>")
                && !t.contains("<BLANK>")
        }));

        // Verify HotwordPrefixState::advance ignores control pieces and NUL bytes directly.
        let st = HotwordPrefixState::default()
            .advance("<s>", &trie, 1.5)
            .advance("\u{2581}каспи", &trie, 1.5)
            .advance("<PAD>", &trie, 1.5)
            .advance("<0x00>", &trie, 1.5)
            .advance("ден\0", &trie, 1.5)
            .advance("</s>", &trie, 1.5);
        assert!((st.total_bonus() - 6.0).abs() < 1e-12);

        // Standalone Unicode NBSP (<0xC2><0xA0>) must never emit a whitespace-only WordTimestamp.
        let nbsp_vocab = str_vocab(&["<blk>", "<0xC2>", "<0xA0>"]);
        let nbsp_frames = vec![vec![0.0, 5.0, 0.0], vec![0.0, 0.0, 5.0]];
        let nbsp_res = ctc_greedy_with_timestamps(&nbsp_frames, &nbsp_vocab, 0, 0.08, false)?;
        assert_eq!(nbsp_res.text, "");
        assert_eq!(nbsp_res.words, Vec::<WordTimestamp>::new());
        Ok(())
    }
}
