//! High-speed trilingual (KK/RU/EN) text engine for Quraq.
//!
//! Provides:
//! - [`alignment`]: Optimal Levenshtein sequence alignment with deterministic tie-breaking
//!   parity with `quraq.eval.alignment.align_sequences`, checked `DoS` bounds, and linear-space
//!   [`alignment::edit_distance`].
//! - [`ctc`]: High-performance CTC greedy decoder, Graves/Hannun prefix beam search with
//!   agglutinative [`HotwordTrie`] boosting, and exact frame-to-word timestamp alignment.
//! - [`hotwords`]: Agglutinative trilingual hotword stem-prefix Trie (`HotwordTrie`) and
//!   Canon B canonicalizer supporting Kazakh/Russian suffixes with homograph safety.
//! - [`hygiene`]: `O(N)` autoregressive repetition-loop detection matching
//!   `quraq.eval.call_eval.detect_repetition_loop`, NFC alphanumeric deduplication keys,
//!   and punctuated transcript hygiene gates.

pub mod alignment;
pub mod ctc;
pub mod error;
pub mod hotwords;
pub mod hygiene;

pub use alignment::{
    AlignmentResult, DEFAULT_MAX_DP_CELLS, DEFAULT_MAX_TOKENS, EditOp, EditOpType, align_sequences,
    edit_distance,
};
pub use ctc::{
    CtcBeamConfig, CtcDecodeResult, DEFAULT_BEAM_WIDTH, DEFAULT_FRAME_DURATION_S,
    DEFAULT_TOP_K_PER_FRAME, MAX_BEAM_WIDTH, MAX_CTC_CELLS, MAX_CTC_FRAMES, MAX_CTC_VOCAB,
    MAX_FRAME_DURATION_S, MAX_HOTWORD_WEIGHT, MAX_TOP_K_PER_FRAME, WordTimestamp,
    ctc_greedy_with_timestamps, ctc_prefix_beam_search, log_softmax_frame, log_sum_exp,
};
pub use error::TextError;
pub use hotwords::{
    CanonicalizeReport, DEFAULT_AGGLUTINATIVE_SUFFIXES, HotwordEntry, HotwordMatch, HotwordTrie,
    MAX_ALIASES_PER_ENTRY, MAX_BOOST_ABS, MAX_HOTWORD_ENTRIES, MAX_STEM_CHARS, MAX_SUFFIX_COUNT,
    MAX_TOKEN_BYTES,
};
pub use hygiene::{
    DEFAULT_MAX_NGRAM, DEFAULT_MIN_NGRAM, DEFAULT_MIN_REPEATS, MAX_CLEAN_CHARS_PER_SEC,
    MAX_CLEAN_DURATION_S, MAX_LOOP_NGRAM, MIN_CLEAN_CHARS_PER_SEC, MIN_CLEAN_DURATION_S,
    SINGLE_TOKEN_MIN_REPEATS, detect_repetition_loop, detect_repetition_loop_with_options,
    is_clean_punctuated_text, text_dedup_key,
};
