//! Error types for the Quraq text alignment, hotword trie, and hygiene engine.

use thiserror::Error;

/// Errors returned by `quraq-text` library and CLI operations.
#[derive(Debug, Error)]
pub enum TextError {
    /// Reference or hypothesis token count exceeds the configured `DoS` bound.
    #[error("sequence length exceeds max_tokens={max_tokens} (ref={ref_len}, hyp={hyp_len})")]
    SequenceTooLong {
        /// Reference token count.
        ref_len: usize,
        /// Hypothesis token count.
        hyp_len: usize,
        /// Maximum allowed tokens per sequence.
        max_tokens: usize,
    },

    /// Dynamic programming grid area exceeds the configured `DoS` bound or overflows `usize`.
    #[error(
        "alignment grid {ref_len}x{hyp_len} ({}) exceeds max_dp_cells={max_dp_cells}",
        cells.map_or_else(|| "overflow".to_owned(), |c| c.to_string())
    )]
    DpGridExceeded {
        /// Reference token count.
        ref_len: usize,
        /// Hypothesis token count.
        hyp_len: usize,
        /// Product `ref_len * hyp_len`, or `None` if multiplication overflowed `usize`.
        cells: Option<usize>,
        /// Maximum allowed DP cells.
        max_dp_cells: usize,
    },

    /// Caller supplied an invalid configuration parameter or malformed input value.
    #[error("invalid parameter `{name}`: {detail}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable reason.
        detail: String,
    },

    /// Hotword table exceeded a configured safety limit (entries, aliases, or stem length).
    #[error("hotword limit exceeded: {detail}")]
    HotwordLimitExceeded {
        /// Description of the exceeded limit.
        detail: String,
    },

    /// Bounded stdin or file read exceeded its byte cap.
    #[error("input exceeds maximum allowed size of {max_bytes} bytes")]
    InputTooLarge {
        /// Maximum allowed byte length.
        max_bytes: usize,
    },

    /// JSON serialization or deserialization failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// I/O error reading from stdin/files or writing output.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

impl TextError {
    /// Return a stable machine-readable error code for CLI stderr reporting.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::SequenceTooLong { .. } => "sequence_too_long",
            Self::DpGridExceeded { .. } => "dp_grid_exceeded",
            Self::InvalidParameter { .. } => "invalid_parameter",
            Self::HotwordLimitExceeded { .. } => "hotword_limit_exceeded",
            Self::InputTooLarge { .. } => "input_too_large",
            Self::Json(_) => "json_error",
            Self::Io(_) => "io_error",
        }
    }

    /// Return the recommended CLI exit code (`2` for input/validation errors, `1` for I/O).
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::Io(_) => 1,
            Self::SequenceTooLong { .. }
            | Self::DpGridExceeded { .. }
            | Self::InvalidParameter { .. }
            | Self::HotwordLimitExceeded { .. }
            | Self::InputTooLarge { .. }
            | Self::Json(_) => 2,
        }
    }
}
