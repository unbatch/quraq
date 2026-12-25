//! Zero-GIL parallel audio dataprep engine for Quraq.
//!
//! Provides:
//! - [`manifest`]: `AudioManifestEntry`-compatible JSONL I/O, safe audio path
//!   validation against traversal/symlink escapes, NFC alphanumeric deduplication
//!   keys, and Windows-safe atomic JSONL writing.
//! - [`audio`]: WAV (`hound`) and FLAC (`claxon`) metadata inspection, streaming
//!   SHA-256 hashing, full-sample quality diagnostics (`rms_dbfs`, `peak_abs`,
//!   `clipped_ratio`, `is_silent`), multi-channel decoding, and atomic PCM16 WAV export.
//! - [`audit`]: Parallel Rayon corpus auditing, eval-leakage filtering, and
//!   deterministic audio/text deduplication.
//! - [`vad`]: Parallel adaptive noise-floor energy VAD and stereo L/R channel
//!   splitting with JSONL manifest generation.
//! - [`stats`]: Single-pass JSONL duration statistics and sorted-bucketing padding
//!   waste planner.

pub mod audio;
pub mod audit;
pub mod error;
pub mod manifest;
pub mod stats;
pub mod vad;

pub use audio::{
    AudioFormat, AudioInspection, CLIPPING_THRESHOLD, DecodedAudio, SILENCE_THRESHOLD_DBFS,
    decode_audio_file, inspect_audio_file, sha256_file, write_wav_pcm16_atomic,
};
pub use audit::{
    AuditConfig, AuditOutcome, AuditReport, DEFAULT_MAX_THREADS, DropCounts, DropReason,
    MAX_ALLOWED_THREADS, audit_entries, audit_manifest, default_thread_count, load_exclusion_keys,
};
pub use error::DataPrepError;
pub use manifest::{
    DEFAULT_SAMPLE_RATE_HZ, MAX_MANIFEST_LINE_BYTES, ManifestEntry, read_manifest_jsonl,
    text_dedup_key, validate_safe_audio_path, write_manifest_atomic,
};
pub use stats::{
    BucketingStats, CorpusStats, DurationPercentiles, compute_corpus_stats,
    compute_corpus_stats_from_file, compute_padding_waste,
};
pub use vad::{
    Channel, MAX_ALLOWED_SEGMENT_S, VadConfig, VadSegment, VadSplitConfig, VadSplitReport,
    segment_waveform, split_recordings_to_manifest,
};
