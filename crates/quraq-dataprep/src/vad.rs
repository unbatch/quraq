//! Parallel adaptive noise-floor energy VAD and stereo L/R channel splitter.
//!
//! Mirrors Quraq's `call_eval.py` adaptive noise-floor VAD semantics:
//! - Dynamic background floor at the 15th percentile of frame RMS with a `+10 dB`
//!   SNR gate (rejecting steady `-50 dBFS` room/phone hiss).
//! - Speech reference level at the 75th percentile of active frames (resisting
//!   brief `0 dBFS` clicks while detecting sparse quiet speech).
//! - Isolated single-frame impulse clicks are rejected before gap merging.
//! - Runs exceeding `max_segment_s` (`<= 25.0 s`) are split at the lowest-energy
//!   dip inside `[0.65 * max_segment_s, max_segment_s]`.
//! - Non-overlapping boundary padding (`pad_ms`) capped to `max_segment_s`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::audio::{decode_audio_file, write_wav_pcm16_atomic};
use crate::audit::{build_thread_pool, validate_threads};
use crate::error::DataPrepError;
use crate::manifest::{ManifestEntry, ensure_not_symlink, write_manifest_atomic};

/// Absolute minimum noise floor in dBFS.
pub const ABSOLUTE_NOISE_FLOOR_DBFS: f64 = -55.0;
/// Minimum SNR margin above the estimated background floor in dB.
pub const NOISE_SNR_MARGIN_DB: f64 = 10.0;
/// Candidate active-frame margin above the estimated background floor in dB.
pub const NOISE_CANDIDATE_MARGIN_DB: f64 = 6.0;
/// Quantile used to estimate background noise floor (15th percentile).
pub const NOISE_FLOOR_PERCENTILE: f64 = 0.15;
/// Quantile used to estimate active speech reference level (75th percentile).
pub const SPEECH_REF_PERCENTILE: f64 = 0.75;
/// Hard upper bound for `max_segment_s` in seconds.
pub const MAX_ALLOWED_SEGMENT_S: f64 = 25.0;
/// Start fraction of `max_segment_s` searched for lowest-energy forced split point.
pub const FORCED_SPLIT_MIN_FRAC: f64 = 0.65;

const EPS_RMS: f64 = 1e-12;

/// Channel label for a segmented recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    /// Downmixed or single-channel mono track.
    Mono,
    /// Left stereo channel (index 0).
    #[serde(rename = "left_ch0")]
    Left,
    /// Right stereo channel (index 1).
    #[serde(rename = "right_ch1")]
    Right,
}

impl Channel {
    /// Return the canonical lowercase channel name (`"mono"`, `"left_ch0"`, or `"right_ch1"`),
    /// matching Quraq Python `call_eval.VALID_CHANNELS`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mono => "mono",
            Self::Left => "left_ch0",
            Self::Right => "right_ch1",
        }
    }
}

/// Validated parameters for adaptive energy VAD segmentation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
    /// Analysis frame length in milliseconds (default `30.0`).
    pub frame_ms: f64,
    /// Relative speech threshold in dB below the active speech reference (default `-38.0`).
    pub energy_threshold_db: f64,
    /// Minimum speech run duration in seconds (default `0.4`).
    pub min_speech_s: f64,
    /// Minimum silence gap in seconds required to separate two segments (default `0.45`).
    pub min_silence_s: f64,
    /// Maximum output segment duration in seconds (default `25.0`, must be `<= 25.0`).
    pub max_segment_s: f64,
    /// Boundary padding applied around speech spans in milliseconds (default `150.0`).
    pub pad_ms: f64,
    /// Whether to split 2-channel stereo audio into separate `left` and `right` tracks.
    pub split_stereo: bool,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_ms: 30.0,
            energy_threshold_db: -38.0,
            min_speech_s: 0.4,
            min_silence_s: 0.45,
            max_segment_s: 25.0,
            pad_ms: 150.0,
            split_stereo: true,
        }
    }
}

impl VadConfig {
    /// Validate all parameter bounds and invariants.
    ///
    /// # Errors
    ///
    /// Returns [`DataPrepError::InvalidConfig`] if any parameter is non-finite or out of bounds.
    pub fn validate(&self) -> Result<(), DataPrepError> {
        if !self.frame_ms.is_finite() || self.frame_ms <= 0.0 || self.frame_ms > 500.0 {
            return Err(DataPrepError::invalid_config(
                "frame_ms",
                "must be finite and in (0.0, 500.0]",
            ));
        }
        if !self.energy_threshold_db.is_finite()
            || self.energy_threshold_db < -120.0
            || self.energy_threshold_db > 0.0
        {
            return Err(DataPrepError::invalid_config(
                "energy_threshold_db",
                "must be finite and in [-120.0, 0.0]",
            ));
        }
        if !self.min_speech_s.is_finite() || self.min_speech_s <= 0.0 {
            return Err(DataPrepError::invalid_config(
                "min_speech_s",
                "must be finite and > 0.0",
            ));
        }
        if !self.min_silence_s.is_finite() || self.min_silence_s < 0.0 {
            return Err(DataPrepError::invalid_config(
                "min_silence_s",
                "must be finite and >= 0.0",
            ));
        }
        if !self.max_segment_s.is_finite()
            || self.max_segment_s <= 0.0
            || self.max_segment_s > MAX_ALLOWED_SEGMENT_S
        {
            return Err(DataPrepError::invalid_config(
                "max_segment_s",
                format!("must be finite and in (0.0, {MAX_ALLOWED_SEGMENT_S}]"),
            ));
        }
        if self.min_speech_s >= self.max_segment_s {
            return Err(DataPrepError::invalid_config(
                "min_speech_s",
                "must be strictly less than max_segment_s",
            ));
        }
        if (self.frame_ms / 1000.0) >= self.max_segment_s {
            return Err(DataPrepError::invalid_config(
                "frame_ms",
                "must be strictly less than max_segment_s",
            ));
        }
        if !self.pad_ms.is_finite() || self.pad_ms < 0.0 || self.pad_ms > 5000.0 {
            return Err(DataPrepError::invalid_config(
                "pad_ms",
                "must be finite and in [0.0, 5000.0]",
            ));
        }
        Ok(())
    }
}

/// Single speech segment produced by [`segment_waveform`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadSegment {
    /// Segment index within its `(call_id, channel)` track.
    pub segment_index: usize,
    /// Source channel label (`mono`, `left`, or `right`).
    pub channel: Channel,
    /// Start sample offset (inclusive) in the channel waveform.
    pub start_sample: usize,
    /// End sample offset (exclusive) in the channel waveform.
    pub end_sample: usize,
    /// Segment start time in seconds.
    pub start_s: f64,
    /// Segment end time in seconds.
    pub end_s: f64,
    /// Segment duration in seconds.
    pub duration_s: f64,
    /// Sample rate in Hertz.
    pub sample_rate_hz: u32,
}

/// Configuration for batch parallel VAD splitting and manifest export.
#[derive(Debug, Clone, Default)]
pub struct VadSplitConfig {
    /// Adaptive VAD parameters.
    pub vad: VadConfig,
    /// Optional dataset label stamped onto generated manifest entries.
    pub dataset: Option<String>,
    /// Optional language label stamped onto generated manifest entries.
    pub language: Option<String>,
    /// Optional split label stamped onto generated manifest entries.
    pub split: Option<String>,
    /// Optional explicit Rayon worker thread count.
    pub threads: Option<usize>,
}

/// Summary report produced by [`split_recordings_to_manifest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadSplitReport {
    /// Number of source audio files discovered and processed.
    pub input_files: usize,
    /// Number of mono PCM16 WAV segments exported.
    pub segments_written: usize,
    /// Total speech duration exported in hours.
    pub total_hours: f64,
    /// Output directory containing exported WAV segments.
    pub out_dir: String,
    /// Output JSONL manifest path.
    pub out_manifest: String,
}

#[allow(clippy::cast_precision_loss)]
fn compute_frame_rms_db(samples: &[f32], frame_len: usize) -> Vec<f64> {
    let mut dbs = Vec::with_capacity(samples.len().div_ceil(frame_len));
    for chunk in samples.chunks(frame_len) {
        let mut sq_sum = 0.0_f64;
        for &raw in chunk {
            let v = if raw.is_finite() {
                f64::from(raw.clamp(-1.0, 1.0))
            } else {
                0.0
            };
            sq_sum += v * v;
        }
        let rms = (sq_sum / (chunk.len() as f64)).sqrt();
        dbs.push(20.0 * rms.max(EPS_RMS).log10());
    }
    dbs
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn compute_adaptive_vad_threshold(frame_dbs: &[f64], energy_threshold_db: f64) -> Option<f64> {
    if frame_dbs.is_empty() {
        return None;
    }

    let mut sorted_all = frame_dbs.to_vec();
    sorted_all.sort_by(f64::total_cmp);
    let n_all = sorted_all.len();
    let max_idx = n_all - 1;
    let p15_idx = ((NOISE_FLOOR_PERCENTILE * (max_idx as f64)).floor() as usize).min(max_idx);
    let p75_idx = ((SPEECH_REF_PERCENTILE * (max_idx as f64)).floor() as usize).min(max_idx);
    let bg_p15_db = sorted_all[p15_idx];
    let bg_p75_db = sorted_all[p75_idx];

    let (est_noise_floor_db, noise_gate_db) = if bg_p15_db
        <= ABSOLUTE_NOISE_FLOOR_DBFS + NOISE_SNR_MARGIN_DB
        || (bg_p75_db - bg_p15_db) >= NOISE_SNR_MARGIN_DB
    {
        let floor = ABSOLUTE_NOISE_FLOOR_DBFS.max(bg_p15_db);
        (floor, floor + NOISE_SNR_MARGIN_DB)
    } else {
        (ABSOLUTE_NOISE_FLOOR_DBFS, ABSOLUTE_NOISE_FLOOR_DBFS)
    };

    let candidate_floor_db =
        ABSOLUTE_NOISE_FLOOR_DBFS.max(est_noise_floor_db + NOISE_CANDIDATE_MARGIN_DB);
    let mut active_dbs: Vec<f64> = frame_dbs
        .iter()
        .copied()
        .filter(|&db| db > candidate_floor_db)
        .collect();
    if active_dbs.is_empty() {
        return None;
    }
    active_dbs.sort_by(f64::total_cmp);
    let active_max = active_dbs.len() - 1;
    let ref_idx = ((SPEECH_REF_PERCENTILE * (active_max as f64)).floor() as usize).min(active_max);
    let ref_db = active_dbs[ref_idx];

    Some(noise_gate_db.max(ref_db + energy_threshold_db))
}

/// Segment a single mono waveform using adaptive noise-floor energy VAD.
///
/// Rejects steady background room tone (e.g., `-50 dBFS`), rejects isolated
/// single-frame impulse clicks, merges silence gaps shorter than `min_silence_s`,
/// force-splits runs longer than `max_segment_s` at the lowest-energy frame in
/// `[0.65 * max_segment_s, max_segment_s]`, and applies non-overlapping `pad_ms`
/// boundary padding.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `sample_rate_hz == 0` or `config`
/// fails validation.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn segment_waveform(
    samples: &[f32],
    sample_rate_hz: u32,
    channel: Channel,
    config: &VadConfig,
) -> Result<Vec<VadSegment>, DataPrepError> {
    if sample_rate_hz == 0 {
        return Err(DataPrepError::invalid_config(
            "sample_rate_hz",
            "must be > 0",
        ));
    }
    config.validate()?;

    let n_samples = samples.len();
    if n_samples == 0 {
        return Ok(Vec::new());
    }

    let sr_f = f64::from(sample_rate_hz);
    let frame_len = ((sr_f * config.frame_ms / 1000.0).round() as usize).max(1);
    let frame_dbs = compute_frame_rms_db(samples, frame_len);

    let Some(threshold_db) = compute_adaptive_vad_threshold(&frame_dbs, config.energy_threshold_db)
    else {
        return Ok(Vec::new());
    };

    let mut is_speech: Vec<bool> = frame_dbs.iter().map(|&db| db > threshold_db).collect();

    // Reject isolated single-frame impulse clicks (1 frame surrounded by silence).
    if is_speech.len() == 1 {
        return Ok(Vec::new());
    }
    let snapshot = is_speech.clone();
    for (idx, active) in is_speech.iter_mut().enumerate() {
        if *active {
            let prev = idx > 0 && snapshot[idx - 1];
            let next = idx + 1 < snapshot.len() && snapshot[idx + 1];
            if !prev && !next {
                *active = false;
            }
        }
    }

    if !is_speech.iter().any(|&v| v) {
        return Ok(Vec::new());
    }

    let total_duration_s = (n_samples as f64) / sr_f;
    if total_duration_s < config.min_speech_s {
        let dur = round6(total_duration_s);
        return Ok(vec![VadSegment {
            segment_index: 0,
            channel,
            start_sample: 0,
            end_sample: n_samples,
            start_s: 0.0,
            end_s: dur,
            duration_s: dur,
            sample_rate_hz,
        }]);
    }

    // Collect contiguous speech runs in frame coordinates [start_f, end_f_excl).
    let mut raw_runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start: Option<usize> = None;
    for (idx, &active) in is_speech.iter().enumerate() {
        if active && run_start.is_none() {
            run_start = Some(idx);
        } else if !active && let Some(start) = run_start.take() {
            raw_runs.push((start, idx));
        }
    }
    if let Some(start) = run_start {
        raw_runs.push((start, is_speech.len()));
    }
    if raw_runs.is_empty() {
        return Ok(Vec::new());
    }

    // Merge runs separated by silence gaps shorter than min_silence_s.
    let mut merged_runs: Vec<(usize, usize)> = Vec::with_capacity(raw_runs.len());
    merged_runs.push(raw_runs[0]);
    for &(start_f, end_f) in &raw_runs[1..] {
        if let Some(last) = merged_runs.last_mut() {
            let gap_s = ((start_f - last.1) * frame_len) as f64 / sr_f;
            if gap_s < config.min_silence_s {
                last.1 = end_f;
            } else {
                merged_runs.push((start_f, end_f));
            }
        }
    }

    // Drop short bursts below min_speech_s.
    let speech_runs: Vec<(usize, usize)> = merged_runs
        .into_iter()
        .filter(|&(s_f, e_f)| {
            let span_samples = (e_f * frame_len)
                .min(n_samples)
                .saturating_sub(s_f * frame_len);
            (span_samples as f64) / sr_f >= config.min_speech_s
        })
        .collect();
    if speech_runs.is_empty() {
        return Ok(Vec::new());
    }

    // Force-split runs exceeding max_segment_s at lowest-energy dip in [0.65 * max, max].
    let max_samples = ((config.max_segment_s * sr_f).floor() as usize).max(1);
    let max_frames = (max_samples / frame_len).max(1);
    let win_lo_frames = ((FORCED_SPLIT_MIN_FRAC * config.max_segment_s * sr_f / (frame_len as f64))
        .floor() as usize)
        .max(1);

    let mut sample_spans: Vec<(usize, usize)> = Vec::new();
    for (s_f, e_f) in speech_runs {
        let mut cur_f = s_f;
        let run_end_samp = (e_f * frame_len).min(n_samples);
        while run_end_samp.saturating_sub(cur_f * frame_len) > max_samples {
            let max_end_frame = (e_f.saturating_sub(1)).min(cur_f + max_frames);
            let search_start = cur_f + win_lo_frames;
            let split_f = if search_start <= max_end_frame {
                let mut best_f = search_start;
                let mut best_db = frame_dbs[search_start];
                for (f, &db) in frame_dbs
                    .iter()
                    .enumerate()
                    .take(max_end_frame + 1)
                    .skip(search_start + 1)
                {
                    if db < best_db {
                        best_db = db;
                        best_f = f;
                    }
                }
                best_f
            } else if max_end_frame > cur_f {
                max_end_frame
            } else {
                cur_f + 1
            };

            let cur_samp = cur_f * frame_len;
            let mut split_samp = (split_f * frame_len)
                .min(cur_samp + max_samples)
                .min(run_end_samp);
            if split_samp <= cur_samp {
                split_samp = (cur_samp + max_samples).min(run_end_samp);
            }
            sample_spans.push((cur_samp, split_samp));
            cur_f = if split_f * frame_len == split_samp {
                split_f
            } else {
                split_samp.div_ceil(frame_len)
            };
            if cur_f * frame_len >= run_end_samp {
                break;
            }
        }
        if cur_f * frame_len < run_end_samp {
            sample_spans.push((cur_f * frame_len, run_end_samp));
        }
    }

    // Apply non-overlapping boundary padding without exceeding max_segment_s.
    let pad_samples = (sr_f * config.pad_ms / 1000.0).round() as usize;
    let n_spans = sample_spans.len();
    let mut padded_spans: Vec<(usize, usize)> = Vec::with_capacity(n_spans);

    for (idx, &(raw_s, raw_e)) in sample_spans.iter().enumerate() {
        let left_limit = if idx == 0 {
            0
        } else {
            usize::midpoint(sample_spans[idx - 1].1, raw_s)
        };
        let right_limit = if idx + 1 == n_spans {
            n_samples
        } else {
            usize::midpoint(raw_e, sample_spans[idx + 1].0)
        };
        let raw_len = raw_e.saturating_sub(raw_s);
        let pad_budget = max_samples.saturating_sub(raw_len);
        let mut left_pad = pad_samples
            .min(raw_s.saturating_sub(left_limit))
            .min(pad_budget / 2);
        let right_pad = pad_samples
            .min(right_limit.saturating_sub(raw_e))
            .min(pad_budget.saturating_sub(left_pad));
        let extra_left = pad_samples
            .saturating_sub(left_pad)
            .min(raw_s.saturating_sub(left_limit).saturating_sub(left_pad))
            .min(
                pad_budget
                    .saturating_sub(left_pad)
                    .saturating_sub(right_pad),
            );
        left_pad += extra_left;

        let padded_s = raw_s.saturating_sub(left_pad).max(left_limit);
        let padded_e = (raw_e + right_pad).min(right_limit);
        if padded_e > padded_s {
            padded_spans.push((padded_s, padded_e));
        }
    }

    let segments = padded_spans
        .into_iter()
        .enumerate()
        .map(|(seg_idx, (s_samp, e_samp))| VadSegment {
            segment_index: seg_idx,
            channel,
            start_sample: s_samp,
            end_sample: e_samp,
            start_s: round6((s_samp as f64) / sr_f),
            end_s: round6((e_samp as f64) / sr_f),
            duration_s: round6(((e_samp - s_samp) as f64) / sr_f),
            sample_rate_hz,
        })
        .collect();

    Ok(segments)
}

/// Downmix multi-channel audio into a single mono waveform without cloning single-channel input.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn downmix_to_mono(channels: Vec<Vec<f32>>) -> Vec<f32> {
    if channels.len() <= 1 {
        return channels.into_iter().next().unwrap_or_default();
    }
    let min_len = channels.iter().map(Vec::len).min().unwrap_or(0);
    let n_ch = channels.len() as f64;
    let mut out = Vec::with_capacity(min_len);
    for i in 0..min_len {
        let mut sum = 0.0_f64;
        for ch in &channels {
            let v = ch[i];
            if v.is_finite() {
                sum += f64::from(v);
            }
        }
        out.push((sum / n_ch) as f32);
    }
    out
}

/// Truncate `s` to at most `max_bytes` UTF-8 bytes along a valid char boundary.
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = 0_usize;
    for (idx, ch) in s.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    &s[..end]
}

/// Sanitize a file stem into a filesystem-safe, collision-resistant call identifier.
fn sanitize_call_id(raw: &str) -> String {
    let normalized: String = raw.trim().nfc().collect();
    let mut cleaned = String::with_capacity(normalized.len());
    let mut prev_dot = false;
    for ch in normalized.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            cleaned.push(ch);
            prev_dot = false;
        } else if ch == '.' {
            if !prev_dot {
                cleaned.push('.');
                prev_dot = true;
            }
        } else {
            cleaned.push('_');
            prev_dot = false;
        }
    }
    let trimmed = cleaned.trim_matches(['.', '_', '-']);
    let mut base = if trimmed.is_empty() {
        "call".to_string()
    } else {
        trimmed.to_string()
    };

    let first_part = base.split('.').next().unwrap_or("");
    let upper = first_part.to_ascii_uppercase();
    let is_windows_reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper
                .as_bytes()
                .get(3)
                .is_some_and(|b| b.is_ascii_digit() && *b != b'0'));
    if is_windows_reserved {
        base = format!("call_{base}");
    }

    if base != normalized || base.len() > 100 {
        let digest = hex::encode(Sha256::digest(normalized.as_bytes()));
        let prefix = truncate_utf8_bytes(&base, 100);
        let short_hash: String = digest.chars().take(8).collect();
        format!("{prefix}_{short_hash}")
    } else {
        base
    }
}

fn allocate_call_id(stem: &str, used: &mut HashSet<String>) -> String {
    let base = sanitize_call_id(stem);
    let mut candidate = base.clone();
    let mut suffix = 2_usize;
    while used.contains(&candidate) {
        candidate = format!("{base}_{suffix}");
        suffix += 1;
    }
    used.insert(candidate.clone());
    candidate
}

fn is_supported_audio_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("flac"))
}

/// Safely discover `.wav` and `.flac` files from a single file or directory (rejecting symlinks).
fn discover_audio_files(input: &Path) -> Result<Vec<PathBuf>, DataPrepError> {
    ensure_not_symlink(input)?;
    let meta = fs::metadata(input).map_err(|source| DataPrepError::io(input, source))?;

    if meta.is_file() {
        if !is_supported_audio_ext(input) {
            return Err(DataPrepError::UnsupportedAudioFormat {
                path: input.to_path_buf(),
                reason: "input file must have .wav or .flac extension".to_string(),
            });
        }
        let canonical =
            fs::canonicalize(input).map_err(|source| DataPrepError::io(input, source))?;
        return Ok(vec![canonical]);
    }

    if !meta.is_dir() {
        return Err(DataPrepError::unsafe_path(
            input.display().to_string(),
            "input must be a regular file or directory",
        ));
    }

    let root = fs::canonicalize(input).map_err(|source| DataPrepError::io(input, source))?;
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    visited_dirs.insert(root.clone());
    let mut stack = vec![root.clone()];
    let mut files = Vec::new();

    while let Some(dir) = stack.pop() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
            .map_err(|source| DataPrepError::io(&dir, source))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|source| DataPrepError::io(&dir, source))?
            .into_iter()
            .map(|e| e.path())
            .collect();
        entries.sort();

        for entry_path in entries {
            ensure_not_symlink(&entry_path)?;
            let canonical = fs::canonicalize(&entry_path)
                .map_err(|source| DataPrepError::io(&entry_path, source))?;
            if !canonical.starts_with(&root) {
                return Err(DataPrepError::unsafe_path(
                    entry_path.display().to_string(),
                    "discovered path escapes input root",
                ));
            }
            let entry_meta =
                fs::metadata(&canonical).map_err(|source| DataPrepError::io(&canonical, source))?;
            if entry_meta.is_dir() {
                if visited_dirs.insert(canonical.clone()) {
                    stack.push(canonical);
                }
            } else if entry_meta.is_file() && is_supported_audio_ext(&canonical) {
                files.push(canonical);
            }
        }
    }

    files.sort();
    Ok(files)
}

struct ExportedSegmentRow {
    call_id: String,
    start_s: f64,
    channel: Channel,
    segment_index: usize,
    entry: ManifestEntry,
}

/// Process a single recording file: decode, split stereo or downmix, run VAD, and
/// return exported segment manifest entries with sort keys.
fn process_recording(
    audio_path: &Path,
    call_id: &str,
    out_dir: &Path,
    config: &VadSplitConfig,
) -> Result<Vec<ExportedSegmentRow>, DataPrepError> {
    let decoded = decode_audio_file(audio_path)?;
    let sr = decoded.sample_rate_hz;

    let tracks: Vec<(Channel, Vec<f32>)> = if config.vad.split_stereo && decoded.channels.len() == 2
    {
        let mut iter = decoded.channels.into_iter();
        let mut out_tracks = Vec::with_capacity(2);
        if let Some(left) = iter.next() {
            out_tracks.push((Channel::Left, left));
        }
        if let Some(right) = iter.next() {
            out_tracks.push((Channel::Right, right));
        }
        out_tracks
    } else {
        vec![(Channel::Mono, downmix_to_mono(decoded.channels))]
    };

    let mut out = Vec::new();
    for (channel, samples) in tracks {
        let segs = segment_waveform(&samples, sr, channel, &config.vad)?;
        for seg in segs {
            let seg_id = format!("{call_id}_{}_{:04}", channel.as_str(), seg.segment_index);
            let filename = format!("{seg_id}.wav");
            let dest_path = out_dir.join(&filename);
            let slice = &samples[seg.start_sample..seg.end_sample];
            write_wav_pcm16_atomic(&dest_path, slice, sr)?;

            let mut extra = Map::new();
            extra.insert(
                "channel".to_string(),
                Value::String(channel.as_str().to_string()),
            );
            extra.insert("parent_id".to_string(), Value::String(call_id.to_string()));
            extra.insert("parent_start_s".to_string(), serde_json::json!(seg.start_s));
            extra.insert("parent_end_s".to_string(), serde_json::json!(seg.end_s));

            let entry = ManifestEntry {
                id: seg_id,
                audio_path: filename,
                duration_s: seg.duration_s,
                sample_rate_hz: sr,
                text: String::new(),
                dataset: config.dataset.clone(),
                language: config.language.clone(),
                split: config.split.clone(),
                speaker_id: None,
                video_id: None,
                audio_offset_s: None,
                metadata: None,
                extra,
            };

            out.push(ExportedSegmentRow {
                call_id: call_id.to_string(),
                start_s: seg.start_s,
                channel,
                segment_index: seg.segment_index,
                entry,
            });
        }
    }

    Ok(out)
}

/// Load mono or stereo WAV/FLAC recordings, run adaptive energy VAD and stereo L/R
/// splitting in parallel via Rayon, export PCM16 mono WAV segments into `out_dir`,
/// and atomically write an `AudioManifestEntry`-compatible JSONL manifest.
///
/// Generated `audio_path` values in the output manifest are relative filenames inside
/// `out_dir` so they immediately pass [`crate::manifest::validate_safe_audio_path`].
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`], [`DataPrepError::UnsafePath`],
/// [`DataPrepError::Io`], [`DataPrepError::CorruptAudio`],
/// [`DataPrepError::UnsupportedAudioFormat`], or [`DataPrepError::ThreadPool`].
pub fn split_recordings_to_manifest(
    input: &Path,
    out_dir: &Path,
    out_manifest: &Path,
    config: &VadSplitConfig,
) -> Result<VadSplitReport, DataPrepError> {
    config.vad.validate()?;
    let _ = validate_threads(config.threads)?;
    ensure_not_symlink(out_dir)?;
    fs::create_dir_all(out_dir).map_err(|source| DataPrepError::io(out_dir, source))?;
    ensure_not_symlink(out_dir)?;
    let out_dir_canonical =
        fs::canonicalize(out_dir).map_err(|source| DataPrepError::io(out_dir, source))?;

    let files = discover_audio_files(input)?;
    let mut used_ids = HashSet::new();
    let jobs: Vec<(PathBuf, String)> = files
        .into_iter()
        .map(|path| {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("recording");
            let call_id = allocate_call_id(stem, &mut used_ids);
            (path, call_id)
        })
        .collect();

    let input_files = jobs.len();
    let pool = build_thread_pool(config.threads)?;

    let per_file: Vec<Result<Vec<ExportedSegmentRow>, DataPrepError>> = pool.install(|| {
        jobs.par_iter()
            .map(|(path, call_id)| process_recording(path, call_id, &out_dir_canonical, config))
            .collect()
    });

    let mut all_rows = Vec::new();
    for res in per_file {
        all_rows.extend(res?);
    }

    // Deterministic output ordering across parallel jobs.
    all_rows.sort_by(|a, b| {
        a.call_id
            .cmp(&b.call_id)
            .then_with(|| a.start_s.total_cmp(&b.start_s))
            .then_with(|| a.channel.cmp(&b.channel))
            .then_with(|| a.segment_index.cmp(&b.segment_index))
    });

    let total_duration_s: f64 = all_rows.iter().map(|r| r.entry.duration_s).sum();
    let entries: Vec<ManifestEntry> = all_rows.into_iter().map(|r| r.entry).collect();
    let segments_written = write_manifest_atomic(out_manifest, &entries)?;

    Ok(VadSplitReport {
        input_files,
        segments_written,
        total_hours: round6(total_duration_s / 3600.0),
        out_dir: out_dir_canonical.display().to_string(),
        out_manifest: out_manifest.display().to_string(),
    })
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[allow(clippy::cast_precision_loss)]
    fn sine_samples(sr: u32, duration_s: f32, amp: f32, freq_hz: f32) -> Vec<f32> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = ((sr as f32) * duration_s).round() as usize;
        (0..n)
            .map(|i| amp * (TAU * freq_hz * (i as f32) / (sr as f32)).sin())
            .collect()
    }

    #[test]
    fn steady_minus_50_dbfs_room_tone_produces_no_speech() -> Result<(), Box<dyn std::error::Error>>
    {
        // -50 dBFS peak amplitude for sine is sqrt(2) * 10^(-50/20) ~= 0.00447.
        let sr = 16_000_u32;
        let tone = sine_samples(sr, 3.0, 0.00447, 180.0);
        let segs = segment_waveform(&tone, sr, Channel::Mono, &VadConfig::default())?;
        assert!(
            segs.is_empty(),
            "expected 0 segments for -50 dBFS room tone"
        );
        Ok(())
    }

    #[test]
    fn single_frame_impulse_clicks_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let sr = 16_000_u32;
        let mut samples = vec![0.0_f32; 48_000]; // 3.0 s silence
        // Place two isolated 1-frame (30 ms = 480 samples) clicks 300 ms apart.
        for s in &mut samples[8_000..8_480] {
            *s = 0.9;
        }
        for s in &mut samples[13_280..13_760] {
            *s = 0.9;
        }
        let segs = segment_waveform(&samples, sr, Channel::Mono, &VadConfig::default())?;
        assert!(
            segs.is_empty(),
            "expected isolated single-frame clicks to be rejected"
        );
        Ok(())
    }

    #[test]
    fn detects_two_utterances_and_caps_max_segment_s() -> Result<(), Box<dyn std::error::Error>> {
        let sr = 16_000_u32;
        let mut samples = vec![0.0_f32; 8_000]; // 0.5 s lead silence
        samples.extend(sine_samples(sr, 1.0, 0.4, 300.0));
        samples.extend(vec![0.0_f32; 16_000]); // 1.0 s silence
        samples.extend(sine_samples(sr, 1.2, 0.4, 420.0));
        samples.extend(vec![0.0_f32; 8_000]); // 0.5 s tail silence

        let cfg = VadConfig::default();
        let segs = segment_waveform(&samples, sr, Channel::Mono, &cfg)?;
        assert_eq!(segs.len(), 2);
        assert!(segs.iter().all(|s| s.duration_s <= cfg.max_segment_s));
        assert!(segs[0].end_sample <= segs[1].start_sample);
        Ok(())
    }

    #[test]
    fn long_continuous_speech_is_force_split_under_max_segment_s()
    -> Result<(), Box<dyn std::error::Error>> {
        let sr = 16_000_u32;
        let speech = sine_samples(sr, 12.0, 0.4, 320.0);
        let cfg = VadConfig {
            max_segment_s: 5.0,
            ..VadConfig::default()
        };
        let segs = segment_waveform(&speech, sr, Channel::Mono, &cfg)?;
        assert!(segs.len() >= 3);
        for seg in &segs {
            assert!(seg.duration_s <= 5.0 + 1e-6);
        }
        Ok(())
    }

    #[test]
    fn sanitize_call_id_blocks_dotted_windows_reserved_and_overlong_unicode() {
        let con_dotted = sanitize_call_id("CON.part1");
        assert!(
            con_dotted.starts_with("call_"),
            "expected 'call_' prefix for CON.part1, got {con_dotted}"
        );

        let nul_dotted = sanitize_call_id("NUL.test");
        assert!(
            nul_dotted.starts_with("call_"),
            "expected 'call_' prefix for NUL.test, got {nul_dotted}"
        );

        let com1_dotted = sanitize_call_id("com1.record");
        assert!(
            com1_dotted.starts_with("call_"),
            "expected 'call_' prefix for com1.record, got {com1_dotted}"
        );

        // 120 4-byte Unicode characters (480 UTF-8 bytes) must stay well below 255-byte filename cap.
        let long_unicode: String = "қ".repeat(60) + &"🎙".repeat(60);
        let id = sanitize_call_id(&long_unicode);
        let filename = format!("{id}_right_0000.wav");
        assert!(
            filename.len() <= 255,
            "filename exceeded 255 UTF-8 bytes: {} bytes",
            filename.len()
        );
    }
}
