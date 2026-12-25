//! Fast single-pass corpus duration statistics and sorted-bucketing padding planner.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::DataPrepError;
use crate::manifest::{MAX_MANIFEST_LINE_BYTES, ManifestEntry, read_bounded_line};

/// Summary percentiles of utterance durations in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DurationPercentiles {
    /// Minimum duration in seconds.
    pub min_s: f64,
    /// Median (50th percentile) duration in seconds.
    pub p50_s: f64,
    /// 90th percentile duration in seconds.
    pub p90_s: f64,
    /// 95th percentile duration in seconds.
    pub p95_s: f64,
    /// 99th percentile duration in seconds.
    pub p99_s: f64,
    /// Maximum duration in seconds.
    pub max_s: f64,
    /// Arithmetic mean duration in seconds.
    pub mean_s: f64,
}

/// Simulated batch padding waste comparison between unsorted batches and duration-sorted buckets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketingStats {
    /// Batch size simulated.
    pub batch_size: usize,
    /// Overall padding waste percentage (`0..100`) for unsorted batches.
    pub unsorted_padding_waste_pct: f64,
    /// Worst single-batch padding waste percentage for unsorted batches.
    pub unsorted_worst_batch_waste_pct: f64,
    /// Overall padding waste percentage (`0..100`) for duration-sorted buckets.
    pub sorted_padding_waste_pct: f64,
    /// Worst single-batch padding waste percentage for duration-sorted buckets.
    pub sorted_worst_batch_waste_pct: f64,
    /// Percentage-point reduction in padding waste achieved by duration bucketing.
    pub padding_savings_pct: f64,
    /// Estimated effective throughput multiplier from reduced padding (`>= 1.0`).
    pub estimated_throughput_gain: f64,
}

/// Complete single-pass corpus statistics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusStats {
    /// Total number of utterances in the manifest.
    pub total_utterances: usize,
    /// Total audio duration in hours.
    pub total_hours: f64,
    /// Audio hours broken down by language tag (`"unknown"` when omitted).
    pub hours_by_language: BTreeMap<String, f64>,
    /// Audio hours broken down by dataset name (`"unknown"` when omitted).
    pub hours_by_dataset: BTreeMap<String, f64>,
    /// Duration distribution percentiles.
    pub duration_percentiles: DurationPercentiles,
    /// Unsorted vs duration-sorted batch padding simulation.
    pub bucketing: BucketingStats,
}

/// Lightweight projection struct for fast single-pass JSONL stats parsing.
#[derive(Deserialize)]
struct StatsRow {
    #[serde(alias = "duration")]
    duration_s: f64,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    dataset: Option<String>,
}

/// Compute overall and worst-batch padding waste percentages (`0.0..=100.0`) for
/// fixed-size batches over `durations_s`.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `batch_size == 0` or if any
/// duration is non-finite or negative.
#[allow(clippy::cast_precision_loss)]
pub fn compute_padding_waste(
    durations_s: &[f64],
    batch_size: usize,
) -> Result<(f64, f64), DataPrepError> {
    if batch_size == 0 {
        return Err(DataPrepError::invalid_config("batch_size", "must be >= 1"));
    }
    if durations_s.is_empty() {
        return Ok((0.0, 0.0));
    }

    let mut total_real = 0.0_f64;
    let mut total_padded = 0.0_f64;
    let mut worst_waste = 0.0_f64;

    for chunk in durations_s.chunks(batch_size) {
        let mut batch_real = 0.0_f64;
        let mut batch_max = 0.0_f64;
        for &d in chunk {
            if !d.is_finite() || d < 0.0 {
                return Err(DataPrepError::invalid_config(
                    "durations_s",
                    "all durations must be finite and >= 0.0",
                ));
            }
            batch_real += d;
            if d > batch_max {
                batch_max = d;
            }
        }
        let batch_padded = batch_max * (chunk.len() as f64);
        total_real += batch_real;
        total_padded += batch_padded;
        if !batch_real.is_finite()
            || !batch_padded.is_finite()
            || !total_real.is_finite()
            || !total_padded.is_finite()
        {
            return Err(DataPrepError::invalid_config(
                "durations_s",
                "duration sum overflowed to a non-finite value",
            ));
        }
        if batch_padded > 0.0 {
            let waste = 100.0 * (batch_padded - batch_real) / batch_padded;
            if !waste.is_finite() {
                return Err(DataPrepError::invalid_config(
                    "durations_s",
                    "padding waste calculation produced a non-finite value",
                ));
            }
            if waste > worst_waste {
                worst_waste = waste;
            }
        }
    }

    let overall = if total_padded > 0.0 {
        100.0 * (total_padded - total_real) / total_padded
    } else {
        0.0
    };
    if !overall.is_finite() || !worst_waste.is_finite() {
        return Err(DataPrepError::invalid_config(
            "durations_s",
            "padding waste summary produced a non-finite value",
        ));
    }

    Ok((round4(overall), round4(worst_waste)))
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn percentile_linear(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (pct / 100.0) * ((sorted.len() - 1) as f64);
    let low = rank.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    let frac = rank - (low as f64);
    sorted[low] * (1.0 - frac) + sorted[high] * frac
}

#[allow(clippy::cast_precision_loss)]
fn finalize_stats(
    durations: Vec<f64>,
    total_duration_s: f64,
    dur_by_lang: BTreeMap<String, f64>,
    dur_by_dataset: BTreeMap<String, f64>,
    batch_size: usize,
) -> Result<CorpusStats, DataPrepError> {
    if !total_duration_s.is_finite() {
        return Err(DataPrepError::invalid_config(
            "durations_s",
            "total duration overflowed to a non-finite value",
        ));
    }
    let total_utterances = durations.len();
    let (unsorted_waste, unsorted_worst) = compute_padding_waste(&durations, batch_size)?;

    let mut sorted = durations;
    sorted.sort_by(f64::total_cmp);
    let (sorted_waste, sorted_worst) = compute_padding_waste(&sorted, batch_size)?;

    let duration_percentiles = if sorted.is_empty() {
        DurationPercentiles {
            min_s: 0.0,
            p50_s: 0.0,
            p90_s: 0.0,
            p95_s: 0.0,
            p99_s: 0.0,
            max_s: 0.0,
            mean_s: 0.0,
        }
    } else {
        DurationPercentiles {
            min_s: round6(sorted[0]),
            p50_s: round6(percentile_linear(&sorted, 50.0)),
            p90_s: round6(percentile_linear(&sorted, 90.0)),
            p95_s: round6(percentile_linear(&sorted, 95.0)),
            p99_s: round6(percentile_linear(&sorted, 99.0)),
            max_s: round6(sorted[sorted.len() - 1]),
            mean_s: round6(total_duration_s / (total_utterances as f64)),
        }
    };

    let padding_savings_pct = round4((unsorted_waste - sorted_waste).max(0.0));
    let unsorted_util = 100.0 - unsorted_waste;
    let sorted_util = 100.0 - sorted_waste;
    let estimated_throughput_gain = if unsorted_util > 0.0 {
        round4(sorted_util / unsorted_util)
    } else {
        1.0
    };

    let hours_by_language = dur_by_lang
        .into_iter()
        .map(|(k, v)| (k, round6(v / 3600.0)))
        .collect();
    let hours_by_dataset = dur_by_dataset
        .into_iter()
        .map(|(k, v)| (k, round6(v / 3600.0)))
        .collect();

    Ok(CorpusStats {
        total_utterances,
        total_hours: round6(total_duration_s / 3600.0),
        hours_by_language,
        hours_by_dataset,
        duration_percentiles,
        bucketing: BucketingStats {
            batch_size,
            unsorted_padding_waste_pct: unsorted_waste,
            unsorted_worst_batch_waste_pct: unsorted_worst,
            sorted_padding_waste_pct: sorted_waste,
            sorted_worst_batch_waste_pct: sorted_worst,
            padding_savings_pct,
            estimated_throughput_gain,
        },
    })
}

/// Compute single-pass corpus duration statistics and bucketing simulation directly
/// from a JSONL manifest file without retaining full entries in memory.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `batch_size == 0`,
/// [`DataPrepError::Io`] on file read failure, or [`DataPrepError::InvalidManifest`]
/// on malformed JSONL lines or invalid durations.
pub fn compute_corpus_stats_from_file(
    manifest_path: &Path,
    batch_size: usize,
) -> Result<CorpusStats, DataPrepError> {
    if batch_size == 0 {
        return Err(DataPrepError::invalid_config("batch_size", "must be >= 1"));
    }

    let file =
        File::open(manifest_path).map_err(|source| DataPrepError::io(manifest_path, source))?;
    let mut reader = BufReader::new(file);
    let mut scratch = Vec::with_capacity(512);
    let mut durations = Vec::new();
    let mut total_duration_s = 0.0_f64;
    let mut dur_by_lang: BTreeMap<String, f64> = BTreeMap::new();
    let mut dur_by_dataset: BTreeMap<String, f64> = BTreeMap::new();
    let mut line_no = 0_usize;

    loop {
        line_no += 1;
        let Some(line) = read_bounded_line(
            &mut reader,
            &mut scratch,
            MAX_MANIFEST_LINE_BYTES,
            line_no,
            manifest_path,
        )?
        else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }

        let row: StatsRow =
            serde_json::from_str(&line).map_err(|err| DataPrepError::InvalidManifest {
                line: line_no,
                reason: format!("invalid JSON row: {err}"),
            })?;

        if !row.duration_s.is_finite() || row.duration_s < 0.0 {
            return Err(DataPrepError::InvalidManifest {
                line: line_no,
                reason: format!(
                    "duration_s must be finite and >= 0.0, got {}",
                    row.duration_s
                ),
            });
        }

        durations.push(row.duration_s);
        total_duration_s += row.duration_s;

        let lang = row
            .language
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("unknown")
            .to_string();
        *dur_by_lang.entry(lang).or_insert(0.0) += row.duration_s;

        let ds = row
            .dataset
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("unknown")
            .to_string();
        *dur_by_dataset.entry(ds).or_insert(0.0) += row.duration_s;
    }

    finalize_stats(
        durations,
        total_duration_s,
        dur_by_lang,
        dur_by_dataset,
        batch_size,
    )
}

/// Compute corpus duration statistics and bucketing simulation from an in-memory slice
/// of [`ManifestEntry`] items.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `batch_size == 0` or any entry has a
/// negative or non-finite duration.
pub fn compute_corpus_stats(
    entries: &[ManifestEntry],
    batch_size: usize,
) -> Result<CorpusStats, DataPrepError> {
    if batch_size == 0 {
        return Err(DataPrepError::invalid_config("batch_size", "must be >= 1"));
    }

    let mut durations = Vec::with_capacity(entries.len());
    let mut total_duration_s = 0.0_f64;
    let mut dur_by_lang: BTreeMap<String, f64> = BTreeMap::new();
    let mut dur_by_dataset: BTreeMap<String, f64> = BTreeMap::new();

    for entry in entries {
        if !entry.duration_s.is_finite() || entry.duration_s < 0.0 {
            return Err(DataPrepError::invalid_config(
                "duration_s",
                "all entry durations must be finite and >= 0.0",
            ));
        }
        durations.push(entry.duration_s);
        total_duration_s += entry.duration_s;

        let lang = entry
            .language
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("unknown")
            .to_string();
        *dur_by_lang.entry(lang).or_insert(0.0) += entry.duration_s;

        let ds = entry
            .dataset
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("unknown")
            .to_string();
        *dur_by_dataset.entry(ds).or_insert(0.0) += entry.duration_s;
    }

    finalize_stats(
        durations,
        total_duration_s,
        dur_by_lang,
        dur_by_dataset,
        batch_size,
    )
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Map;

    #[test]
    fn sorted_bucketing_reduces_padding_waste() -> Result<(), Box<dyn std::error::Error>> {
        // Interleaved short (1 s) and long (20 s) utterances cause heavy unsorted padding waste.
        let mut entries = Vec::new();
        for i in 0..32_usize {
            let dur = if i % 2 == 0 { 1.0 } else { 20.0 };
            entries.push(ManifestEntry {
                id: format!("u{i}"),
                audio_path: format!("u{i}.wav"),
                duration_s: dur,
                sample_rate_hz: 16_000,
                text: "test".to_string(),
                dataset: Some("ds_a".to_string()),
                language: Some(if i % 2 == 0 { "kk" } else { "ru" }.to_string()),
                split: Some("train".to_string()),
                speaker_id: None,
                video_id: None,
                audio_offset_s: None,
                metadata: None,
                extra: Map::new(),
            });
        }

        let stats = compute_corpus_stats(&entries, 8)?;
        assert_eq!(stats.total_utterances, 32);
        assert!(stats.bucketing.unsorted_padding_waste_pct > 40.0);
        assert!(stats.bucketing.sorted_padding_waste_pct < 1.0);
        assert!(stats.bucketing.padding_savings_pct > 40.0);
        assert!(stats.bucketing.estimated_throughput_gain > 1.5);
        assert!((stats.duration_percentiles.min_s - 1.0).abs() < 1e-6);
        assert!((stats.duration_percentiles.max_s - 20.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn padding_waste_rejects_overflow_to_non_finite() {
        let huge = [f64::MAX, f64::MAX];
        assert!(matches!(
            compute_padding_waste(&huge, 2),
            Err(DataPrepError::InvalidConfig { .. })
        ));
    }
}
