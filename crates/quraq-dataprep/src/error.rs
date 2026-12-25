//! Error types for the `quraq-dataprep` crate.

use std::path::PathBuf;

/// Unified error type returned by all `quraq-dataprep` operations.
#[derive(Debug, thiserror::Error)]
pub enum DataPrepError {
    /// Filesystem or stream I/O failure associated with a path.
    #[error("I/O error at '{}': {source}", path.display())]
    Io {
        /// Path where the I/O failure occurred.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Audio or output path failed security validation (traversal, control chars, symlink escape, etc.).
    #[error("unsafe path '{path}': {reason}")]
    UnsafePath {
        /// Raw path string that failed validation.
        path: String,
        /// Human-readable reason for rejection.
        reason: String,
    },

    /// JSONL manifest failed structural or encoding validation.
    #[error("invalid manifest at line {line}: {reason}")]
    InvalidManifest {
        /// 1-based line number in the manifest file.
        line: usize,
        /// Human-readable validation error description.
        reason: String,
    },

    /// Audio container format is not supported by the inspector/decoder.
    #[error("unsupported audio format for '{}': {reason}", path.display())]
    UnsupportedAudioFormat {
        /// Path to the unsupported file.
        path: PathBuf,
        /// Human-readable reason.
        reason: String,
    },

    /// Audio header or sample stream is corrupt, truncated, or contains invalid values.
    #[error("corrupt audio file '{}': {reason}", path.display())]
    CorruptAudio {
        /// Path to the corrupt audio file.
        path: PathBuf,
        /// Human-readable reason.
        reason: String,
    },

    /// Caller-supplied configuration parameter violates a domain invariant.
    #[error("invalid configuration parameter '{name}': {reason}")]
    InvalidConfig {
        /// Parameter name.
        name: String,
        /// Human-readable reason.
        reason: String,
    },

    /// Rayon worker thread pool failed to initialize.
    #[error("thread pool initialization error: {0}")]
    ThreadPool(String),

    /// JSON serialization or deserialization failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl DataPrepError {
    /// Convenience constructor for [`DataPrepError::Io`].
    #[must_use]
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    /// Convenience constructor for [`DataPrepError::UnsafePath`].
    #[must_use]
    pub fn unsafe_path(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::UnsafePath {
            path: path.into(),
            reason: reason.into(),
        }
    }

    /// Convenience constructor for [`DataPrepError::InvalidConfig`].
    #[must_use]
    pub fn invalid_config(name: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidConfig {
            name: name.into(),
            reason: reason.into(),
        }
    }
}
