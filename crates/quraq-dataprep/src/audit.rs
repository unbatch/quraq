//! Zero-GIL parallel corpus auditor, leakage filter, and deterministic deduplication engine.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::audio::inspect_audio_file;
use crate::error::DataPrepError;
use crate::manifest::{
    ManifestEntry, read_manifest_jsonl, text_dedup_key,
    validate_safe_audio_path_with_canonical_root, write_manifest_atomic,
};

/// Upper bound for automatic default Rayon thread count to avoid oversubscribing host CPUs.
pub const DEFAULT_MAX_THREADS: usize = 16;

/// Hard upper bound for caller-supplied `--threads` / `threads` configuration.
pub const MAX_ALLOWED_THREADS: usize = 128;

/// Compute a sensible default worker thread count (capped at [`DEFAULT_MAX_THREADS`]).
#[must_use]
pub fn default_thread_count() -> usize {
    let available = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let half = (available / 2).max(1);
    half.min(DEFAULT_MAX_THREADS)
}

/// Validate an optional worker thread count and resolve it to a bounded count in `1..=MAX_ALLOWED_THREADS`.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `threads` is `Some(0)` or exceeds [`MAX_ALLOWED_THREADS`].
pub(crate) fn validate_threads(threads: Option<usize>) -> Result<usize, DataPrepError> {
    match threads {
        Some(0) => Err(DataPrepError::invalid_config(
            "threads",
            format!("must be in 1..={MAX_ALLOWED_THREADS}"),
        )),
        Some(n) if n > MAX_ALLOWED_THREADS => Err(DataPrepError::invalid_config(
            "threads",
            format!("must be <= {MAX_ALLOWED_THREADS}, got {n}"),
        )),
        Some(n) => Ok(n),
        None => Ok(default_thread_count()),
    }
}

/// Build a dedicated Rayon thread pool with `threads` (or [`default_thread_count`]) workers.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `threads == Some(0)` or exceeds [`MAX_ALLOWED_THREADS`],
/// or [`DataPrepError::ThreadPool`] if Rayon fails to spawn worker threads.
pub(crate) fn build_thread_pool(
    threads: Option<usize>,
) -> Result<rayon::ThreadPool, DataPrepError> {
    let count = validate_threads(threads)?;

    rayon::ThreadPoolBuilder::new()
        .num_threads(count)
        .build()
        .map_err(|err| DataPrepError::ThreadPool(err.to_string()))
}

/// Reason an entry was dropped during corpus auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    /// Audio file is missing, outside `audio_root`, a symlink escape, or uses an unsafe path.
    MissingOrUnsafe,
    /// Audio file header or sample stream is corrupt, truncated, or unsupported.
    CorruptAudio,
    /// Audio duration is outside `[min_duration_s, max_duration_s]` or non-finite.
    BadDuration,
    /// Audio sample rate does not match `required_sample_rate_hz`.
    BadSampleRate,
    /// Normalized transcript matches an exclusion/eval manifest entry.
    EvalLeak,
    /// Normalized transcript duplicates an earlier kept utterance.
    DuplicateText,
    /// Audio SHA-256 hash duplicates an earlier kept utterance.
    DuplicateAudio,
    /// Decoded waveform is silent (`rms_dbfs < -65.0`) or exceeds `max_clipped_ratio`.
    SilentOrClipped,
}

/// Per-reason counts of dropped manifest entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropCounts {
    /// Count dropped for missing or unsafe paths.
    pub missing_or_unsafe: usize,
    /// Count dropped for corrupt or unreadable audio.
    pub corrupt_audio: usize,
    /// Count dropped for out-of-range duration.
    pub bad_duration: usize,
    /// Count dropped for mismatched sample rate.
    pub bad_sample_rate: usize,
    /// Count dropped due to eval-set transcript leakage.
    pub eval_leak: usize,
    /// Count dropped due to duplicate normalized transcript text.
    pub duplicate_text: usize,
    /// Count dropped due to duplicate audio SHA-256 content.
    pub duplicate_audio: usize,
    /// Count dropped for silence or excessive clipping.
    pub silent_or_clipped: usize,
}

impl DropCounts {
    fn record(&mut self, reason: DropReason) {
        match reason {
            DropReason::MissingOrUnsafe => self.missing_or_unsafe += 1,
            DropReason::CorruptAudio => self.corrupt_audio += 1,
            DropReason::BadDuration => self.bad_duration += 1,
            DropReason::BadSampleRate => self.bad_sample_rate += 1,
            DropReason::EvalLeak => self.eval_leak += 1,
            DropReason::DuplicateText => self.duplicate_text += 1,
            DropReason::DuplicateAudio => self.duplicate_audio += 1,
            DropReason::SilentOrClipped => self.silent_or_clipped += 1,
        }
    }

    /// Total number of dropped entries across all categories.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.missing_or_unsafe
            + self.corrupt_audio
            + self.bad_duration
            + self.bad_sample_rate
            + self.eval_leak
            + self.duplicate_text
            + self.duplicate_audio
            + self.silent_or_clipped
    }
}

/// Configuration for [`audit_manifest`].
#[derive(Debug, Clone)]
pub struct AuditConfig {
    /// Root directory under which every `audio_path` must safely resolve.
    pub audio_root: PathBuf,
    /// Optional exclusion manifests (e.g., dev/test splits) used to block eval leakage.
    pub exclude_manifests: Vec<PathBuf>,
    /// Minimum permitted audio duration in seconds (inclusive).
    pub min_duration_s: f64,
    /// Maximum permitted audio duration in seconds (inclusive).
    pub max_duration_s: f64,
    /// Optional required sample rate in Hertz.
    pub required_sample_rate_hz: Option<u32>,
    /// Whether to decode all samples for RMS silence and clipping checks.
    pub decode_samples: bool,
    /// Maximum allowed fraction of clipped samples (`>= 0.999`) when `decode_samples = true`.
    pub max_clipped_ratio: f64,
    /// Whether to deduplicate identical audio files by streaming SHA-256.
    pub dedup_audio: bool,
    /// Whether to deduplicate identical normalized transcripts.
    pub dedup_text: bool,
    /// Optional explicit Rayon worker thread count.
    pub threads: Option<usize>,
    /// Optional output path to atomically write verified clean JSONL entries.
    pub out_manifest: Option<PathBuf>,
}

impl AuditConfig {
    /// Create a sensible default audit configuration rooted at `audio_root`.
    #[must_use]
    pub fn new(audio_root: impl Into<PathBuf>) -> Self {
        Self {
            audio_root: audio_root.into(),
            exclude_manifests: Vec::new(),
            min_duration_s: 0.2,
            max_duration_s: 30.0,
            required_sample_rate_hz: None,
            decode_samples: false,
            max_clipped_ratio: 0.01,
            dedup_audio: false,
            dedup_text: false,
            threads: None,
            out_manifest: None,
        }
    }

    fn validate(&self) -> Result<(), DataPrepError> {
        if !self.min_duration_s.is_finite() || self.min_duration_s < 0.0 {
            return Err(DataPrepError::invalid_config(
                "min_duration_s",
                "must be finite and >= 0.0",
            ));
        }
        if !self.max_duration_s.is_finite() || self.max_duration_s <= 0.0 {
            return Err(DataPrepError::invalid_config(
                "max_duration_s",
                "must be finite and > 0.0",
            ));
        }
        if self.min_duration_s > self.max_duration_s {
            return Err(DataPrepError::invalid_config(
                "min_duration_s",
                "must be <= max_duration_s",
            ));
        }
        if !self.max_clipped_ratio.is_finite()
            || self.max_clipped_ratio < 0.0
            || self.max_clipped_ratio > 1.0
        {
            return Err(DataPrepError::invalid_config(
                "max_clipped_ratio",
                "must be finite and in [0.0, 1.0]",
            ));
        }
        if let Some(0) = self.required_sample_rate_hz {
            return Err(DataPrepError::invalid_config(
                "required_sample_rate_hz",
                "must be > 0",
            ));
        }
        let _ = validate_threads(self.threads)?;
        Ok(())
    }
}

/// Structured audit report serialized to JSON by the CLI and returned by [`audit_manifest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Total input manifest rows evaluated.
    pub total_input: usize,
    /// Total verified entries kept.
    pub total_kept: usize,
    /// Total entries dropped across all drop reasons.
    pub total_dropped: usize,
    /// Breakdown of dropped entries by reason.
    pub drops: DropCounts,
    /// Total verified audio hours across all kept entries.
    pub total_hours: f64,
    /// Wall-clock audit runtime in milliseconds.
    pub elapsed_ms: u64,
    /// Parallel audit throughput in files per second.
    pub files_per_sec: f64,
    /// Verified audio hours broken down by language tag (`"unknown"` when omitted).
    pub hours_by_language: BTreeMap<String, f64>,
    /// Verified audio hours broken down by dataset name (`"unknown"` when omitted).
    pub hours_by_dataset: BTreeMap<String, f64>,
}

/// Combined result of [`audit_manifest`], holding both the report and the kept entries.
#[derive(Debug, Clone)]
pub struct AuditOutcome {
    /// Structured audit metrics and drop counts.
    pub report: AuditReport,
    /// Verified clean manifest entries in deterministic input order.
    pub kept_entries: Vec<ManifestEntry>,
}

/// Load normalized NFC alphanumeric [`text_dedup_key`] sets from one or more exclusion manifests.
///
/// # Errors
///
/// Returns [`DataPrepError::Io`] or [`DataPrepError::InvalidManifest`] if any
/// exclusion manifest cannot be read or parsed.
pub fn load_exclusion_keys(paths: &[PathBuf]) -> Result<HashSet<String>, DataPrepError> {
    let mut keys = HashSet::new();
    for path in paths {
        let entries = read_manifest_jsonl(path)?;
        for entry in entries {
            let key = text_dedup_key(&entry.text);
            if !key.is_empty() {
                keys.insert(key);
            }
        }
    }
    Ok(keys)
}

/// Tolerance in seconds when verifying `audio_offset_s + duration_s <= file_duration_s`.
const SUBCLIP_TOLERANCE_S: f64 = 0.05;

/// Audio deduplication key distinguishing full-file hashes from sub-clip spans.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum AudioDedupKey {
    FullFile(String),
    SubClip {
        sha256: String,
        offset_ms: u64,
        duration_ms: u64,
    },
}

/// Per-entry result computed in parallel during Phase 1 before deterministic dedup.
enum Phase1Eval {
    Dropped(DropReason),
    Valid {
        duration_s: f64,
        audio_key: Option<AudioDedupKey>,
        text_key: String,
    },
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn evaluate_entry_phase1(
    entry: &ManifestEntry,
    canonical_audio_root: &Path,
    config: &AuditConfig,
    exclusion_keys: &HashSet<String>,
) -> Phase1Eval {
    let Ok(resolved_path) =
        validate_safe_audio_path_with_canonical_root(&entry.audio_path, canonical_audio_root)
    else {
        return Phase1Eval::Dropped(DropReason::MissingOrUnsafe);
    };

    let Ok(inspection) =
        inspect_audio_file(&resolved_path, config.dedup_audio, config.decode_samples)
    else {
        return Phase1Eval::Dropped(DropReason::CorruptAudio);
    };

    if let Some(req_sr) = config.required_sample_rate_hz
        && inspection.sample_rate_hz != req_sr
    {
        return Phase1Eval::Dropped(DropReason::BadSampleRate);
    }

    let file_dur = inspection.duration_s;
    let offset_s = entry.audio_offset_s.unwrap_or(0.0);
    if !file_dur.is_finite()
        || file_dur <= 0.0
        || !offset_s.is_finite()
        || offset_s < 0.0
        || !entry.duration_s.is_finite()
        || entry.duration_s < 0.0
    {
        return Phase1Eval::Dropped(DropReason::BadDuration);
    }

    let effective_dur = if entry.duration_s > 0.0 {
        entry.duration_s
    } else if offset_s == 0.0 {
        file_dur
    } else {
        return Phase1Eval::Dropped(DropReason::BadDuration);
    };

    if effective_dur < config.min_duration_s
        || effective_dur > config.max_duration_s
        || (offset_s + effective_dur) > (file_dur + SUBCLIP_TOLERANCE_S)
    {
        return Phase1Eval::Dropped(DropReason::BadDuration);
    }

    if config.decode_samples {
        let silent = inspection.is_silent.unwrap_or(false);
        let clipped = inspection
            .clipped_ratio
            .is_some_and(|ratio| ratio > config.max_clipped_ratio);
        if silent || clipped {
            return Phase1Eval::Dropped(DropReason::SilentOrClipped);
        }
    }

    let text_key = text_dedup_key(&entry.text);
    if !text_key.is_empty() && exclusion_keys.contains(&text_key) {
        return Phase1Eval::Dropped(DropReason::EvalLeak);
    }

    let audio_key = inspection.sha256.map(|hash| {
        let is_subclip = offset_s > 0.0 || (effective_dur + SUBCLIP_TOLERANCE_S) < file_dur;
        if is_subclip {
            AudioDedupKey::SubClip {
                sha256: hash,
                offset_ms: (offset_s * 1000.0).round() as u64,
                duration_ms: (effective_dur * 1000.0).round() as u64,
            }
        } else {
            AudioDedupKey::FullFile(hash)
        }
    });

    Phase1Eval::Valid {
        duration_s: effective_dur,
        audio_key,
        text_key,
    }
}

/// Audit a JSONL manifest file in parallel using Rayon while preserving exact
/// deterministic input ordering.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] on invalid bounds,
/// [`DataPrepError::Io`] or [`DataPrepError::InvalidManifest`] on I/O/parse failure,
/// or [`DataPrepError::ThreadPool`] if Rayon pool setup fails.
pub fn audit_manifest(
    manifest_path: &Path,
    config: &AuditConfig,
) -> Result<AuditOutcome, DataPrepError> {
    config.validate()?;
    let entries = read_manifest_jsonl(manifest_path)?;
    audit_entries(entries, config)
}

struct Phase2Aggregate {
    drops: DropCounts,
    kept_entries: Vec<ManifestEntry>,
    total_duration_s: f64,
    dur_by_lang: BTreeMap<String, f64>,
    dur_by_dataset: BTreeMap<String, f64>,
}

fn aggregate_phase2(
    entries: Vec<ManifestEntry>,
    phase1_results: Vec<Phase1Eval>,
    config: &AuditConfig,
) -> Phase2Aggregate {
    let mut drops = DropCounts::default();
    let mut seen_audio: HashSet<AudioDedupKey> = HashSet::new();
    let mut seen_text: HashSet<String> = HashSet::new();
    let mut kept_entries = Vec::with_capacity(entries.len());
    let mut total_duration_s = 0.0_f64;
    let mut dur_by_lang: BTreeMap<String, f64> = BTreeMap::new();
    let mut dur_by_dataset: BTreeMap<String, f64> = BTreeMap::new();

    for (mut entry, eval) in entries.into_iter().zip(phase1_results) {
        match eval {
            Phase1Eval::Dropped(reason) => {
                drops.record(reason);
            }
            Phase1Eval::Valid {
                duration_s,
                audio_key,
                text_key,
            } => {
                if config.dedup_audio
                    && let Some(ref key) = audio_key
                    && seen_audio.contains(key)
                {
                    drops.record(DropReason::DuplicateAudio);
                    continue;
                }
                if config.dedup_text && !text_key.is_empty() && seen_text.contains(&text_key) {
                    drops.record(DropReason::DuplicateText);
                    continue;
                }

                if config.dedup_audio
                    && let Some(key) = audio_key
                {
                    seen_audio.insert(key);
                }
                if config.dedup_text && !text_key.is_empty() {
                    seen_text.insert(text_key);
                }

                if entry.duration_s == 0.0 {
                    entry.duration_s = duration_s;
                }

                total_duration_s += duration_s;
                let lang = entry
                    .language
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("unknown")
                    .to_string();
                *dur_by_lang.entry(lang).or_insert(0.0) += duration_s;

                let ds = entry
                    .dataset
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("unknown")
                    .to_string();
                *dur_by_dataset.entry(ds).or_insert(0.0) += duration_s;

                kept_entries.push(entry);
            }
        }
    }

    Phase2Aggregate {
        drops,
        kept_entries,
        total_duration_s,
        dur_by_lang,
        dur_by_dataset,
    }
}

/// Audit an in-memory slice/vector of [`ManifestEntry`] records in parallel with
/// deterministic output ordering and optional atomic JSONL export.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`], [`DataPrepError::Io`],
/// [`DataPrepError::InvalidManifest`], or [`DataPrepError::ThreadPool`].
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn audit_entries(
    entries: Vec<ManifestEntry>,
    config: &AuditConfig,
) -> Result<AuditOutcome, DataPrepError> {
    config.validate()?;
    let canonical_audio_root = fs::canonicalize(&config.audio_root)
        .map_err(|source| DataPrepError::io(&config.audio_root, source))?;
    if !canonical_audio_root.is_dir() {
        return Err(DataPrepError::unsafe_path(
            config.audio_root.display().to_string(),
            "audio_root must be an existing directory",
        ));
    }

    let started = Instant::now();
    let exclusion_keys = load_exclusion_keys(&config.exclude_manifests)?;
    let pool = build_thread_pool(config.threads)?;
    let total_input = entries.len();

    // Phase 1: parallel per-entry path safety, audio inspection, SHA-256, and leakage check.
    // `par_iter().map().collect()` preserves exact input index order.
    let phase1_results: Vec<Phase1Eval> = pool.install(|| {
        entries
            .par_iter()
            .map(|entry| {
                evaluate_entry_phase1(entry, &canonical_audio_root, config, &exclusion_keys)
            })
            .collect()
    });

    // Phase 2: deterministic sequential deduplication and hour accounting in input order.
    let agg = aggregate_phase2(entries, phase1_results, config);

    if let Some(ref out_path) = config.out_manifest {
        write_manifest_atomic(out_path, &agg.kept_entries)?;
    }

    let elapsed = started.elapsed();
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    let elapsed_secs = elapsed.as_secs_f64();
    let files_per_sec = if elapsed_secs > 0.0 {
        (total_input as f64) / elapsed_secs
    } else {
        0.0
    };

    let hours_by_language = agg
        .dur_by_lang
        .into_iter()
        .map(|(k, v)| (k, round6(v / 3600.0)))
        .collect();
    let hours_by_dataset = agg
        .dur_by_dataset
        .into_iter()
        .map(|(k, v)| (k, round6(v / 3600.0)))
        .collect();

    let report = AuditReport {
        total_input,
        total_kept: agg.kept_entries.len(),
        total_dropped: agg.drops.total(),
        drops: agg.drops,
        total_hours: round6(agg.total_duration_s / 3600.0),
        elapsed_ms,
        files_per_sec: round2(files_per_sec),
        hours_by_language,
        hours_by_dataset,
    };

    Ok(AuditOutcome {
        report,
        kept_entries: agg.kept_entries,
    })
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_bounds_reject_zero_and_above_max() {
        assert!(matches!(
            validate_threads(Some(0)),
            Err(DataPrepError::InvalidConfig { .. })
        ));
        assert!(matches!(
            validate_threads(Some(MAX_ALLOWED_THREADS + 1)),
            Err(DataPrepError::InvalidConfig { .. })
        ));
        assert_eq!(validate_threads(Some(1)).ok(), Some(1));
        assert_eq!(
            validate_threads(Some(MAX_ALLOWED_THREADS)).ok(),
            Some(MAX_ALLOWED_THREADS)
        );
    }

    #[test]
    fn audit_config_validate_checks_thread_limits() {
        let mut cfg = AuditConfig::new(".");
        cfg.threads = Some(0);
        assert!(matches!(
            cfg.validate(),
            Err(DataPrepError::InvalidConfig { .. })
        ));

        cfg.threads = Some(MAX_ALLOWED_THREADS + 1);
        assert!(matches!(
            cfg.validate(),
            Err(DataPrepError::InvalidConfig { .. })
        ));

        cfg.threads = Some(4);
        assert!(cfg.validate().is_ok());
    }
}
