//! CLI entrypoint for `quraq-dataprep`.
//!
//! Subcommands:
//! - `audit`: Parallel corpus auditor, leakage filter, and deterministic deduplicator.
//! - `vad-split`: Parallel adaptive energy VAD and stereo L/R splitter.
//! - `stats`: Single-pass JSONL duration percentiles and sorted-bucketing planner.
//! - `bench`: Synthetic temporary WAV throughput benchmark for parallel auditing.

use std::f32::consts::TAU;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use serde::Serialize;
use serde_json::Map;

use quraq_dataprep::{
    AuditConfig, DataPrepError, MAX_ALLOWED_THREADS, ManifestEntry, VadConfig, VadSplitConfig,
    audit_entries, audit_manifest, compute_corpus_stats_from_file, default_thread_count,
    split_recordings_to_manifest, write_wav_pcm16_atomic,
};

static BENCH_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Parser)]
#[command(
    name = "quraq-dataprep",
    version,
    about = "Zero-GIL parallel audio manifest auditor, VAD splitter, and corpus planner for Quraq"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Audit an audio JSONL manifest in parallel with path safety, format inspection,
    /// eval-leakage filtering, and deterministic deduplication.
    Audit {
        /// Path to the input JSONL manifest file.
        #[arg(long)]
        manifest: PathBuf,
        /// Allowed root directory containing referenced audio files.
        #[arg(long)]
        audio_root: PathBuf,
        /// Optional output path to write the verified clean JSONL manifest.
        #[arg(long)]
        out_manifest: Option<PathBuf>,
        /// Optional exclusion manifest(s) (repeatable) used to block eval-set text leakage.
        #[arg(long = "exclude-manifest")]
        exclude_manifests: Vec<PathBuf>,
        /// Minimum permitted audio duration in seconds.
        #[arg(long, default_value_t = 0.2)]
        min_duration_s: f64,
        /// Maximum permitted audio duration in seconds.
        #[arg(long, default_value_t = 30.0)]
        max_duration_s: f64,
        /// Optional required audio sample rate in Hertz.
        #[arg(long)]
        required_sample_rate_hz: Option<u32>,
        /// Decode all samples to reject silent or heavily clipped audio.
        #[arg(long)]
        decode_samples: bool,
        /// Maximum allowed fraction of clipped samples (`>= 0.999`) when `--decode-samples` is set.
        #[arg(long, default_value_t = 0.01)]
        max_clipped_ratio: f64,
        /// Deduplicate audio files by streaming SHA-256 digest.
        #[arg(long)]
        dedup_audio: bool,
        /// Deduplicate utterances by normalized NFC alphanumeric transcript text.
        #[arg(long)]
        dedup_text: bool,
        /// Number of parallel Rayon worker threads (default: half of available CPUs, capped at 16).
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Split mono or stereo WAV/FLAC recordings into VAD speech segments and emit a JSONL manifest.
    VadSplit {
        /// Input audio file or directory of WAV/FLAC files.
        #[arg(long)]
        input: PathBuf,
        /// Output directory where PCM16 mono WAV segments are written.
        #[arg(long)]
        out_dir: PathBuf,
        /// Output JSONL manifest path describing exported segments.
        #[arg(long)]
        out_manifest: PathBuf,
        /// Downmix stereo recordings to mono instead of splitting into `left`/`right` channels.
        #[arg(long)]
        no_split_stereo: bool,
        /// VAD analysis frame duration in milliseconds.
        #[arg(long, default_value_t = 30.0)]
        frame_ms: f64,
        /// Relative VAD energy threshold in dB below active speech reference.
        #[arg(long, default_value_t = -38.0, allow_negative_numbers = true)]
        energy_threshold_db: f64,
        /// Minimum speech segment duration in seconds.
        #[arg(long, default_value_t = 0.4)]
        min_speech_s: f64,
        /// Minimum silence gap in seconds separating speech segments.
        #[arg(long, default_value_t = 0.45)]
        min_silence_s: f64,
        /// Maximum output segment duration in seconds (`<= 25.0`).
        #[arg(long, default_value_t = 25.0)]
        max_segment_s: f64,
        /// Boundary padding applied around speech segments in milliseconds.
        #[arg(long, default_value_t = 150.0)]
        pad_ms: f64,
        /// Optional dataset name stamped onto generated manifest entries.
        #[arg(long)]
        dataset: Option<String>,
        /// Optional language tag stamped onto generated manifest entries.
        #[arg(long)]
        language: Option<String>,
        /// Optional split label stamped onto generated manifest entries.
        #[arg(long)]
        split: Option<String>,
        /// Number of parallel Rayon worker threads.
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Compute single-pass duration percentiles and sorted-bucketing padding waste stats.
    Stats {
        /// Path to the input JSONL manifest file.
        #[arg(long)]
        manifest: PathBuf,
        /// Batch size used to simulate unsorted vs duration-sorted padding waste.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
    },

    /// Generate synthetic temporary WAV files and benchmark parallel audit throughput.
    Bench {
        /// Number of synthetic WAV files to generate and audit.
        #[arg(long, default_value_t = 200)]
        num_files: usize,
        /// Duration of each synthetic WAV file in seconds.
        #[arg(long, default_value_t = 1.0)]
        duration_s: f64,
        /// Sample rate of generated WAV files in Hertz.
        #[arg(long, default_value_t = 16_000)]
        sample_rate_hz: u32,
        /// Enable full-sample decode during benchmark audit.
        #[arg(long)]
        decode_samples: bool,
        /// Enable streaming SHA-256 deduplication during benchmark audit.
        #[arg(long)]
        dedup_audio: bool,
        /// Number of parallel Rayon worker threads.
        #[arg(long)]
        threads: Option<usize>,
    },
}

/// RAII temporary directory removed automatically on drop.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, DataPrepError> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0_u128, |d| d.as_nanos());

        for _ in 0..128 {
            let seq = BENCH_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = base.join(format!("{prefix}-{pid}-{nanos}-{seq}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(source) => return Err(DataPrepError::io(candidate, source)),
            }
        }

        Err(DataPrepError::io(
            base,
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to create unique benchmark temp directory",
            ),
        ))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Serialize)]
struct BenchReport {
    num_files: usize,
    threads: usize,
    decode_samples: bool,
    dedup_audio: bool,
    elapsed_ms: u64,
    files_per_sec: f64,
    total_hours: f64,
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn run_bench(
    num_files: usize,
    duration_s: f64,
    sample_rate_hz: u32,
    decode_samples: bool,
    dedup_audio: bool,
    threads: Option<usize>,
) -> Result<BenchReport, DataPrepError> {
    if num_files == 0 {
        return Err(DataPrepError::invalid_config("num_files", "must be >= 1"));
    }
    if !duration_s.is_finite() || duration_s <= 0.0 || duration_s > 60.0 {
        return Err(DataPrepError::invalid_config(
            "duration_s",
            "must be finite and in (0.0, 60.0]",
        ));
    }
    if sample_rate_hz == 0 {
        return Err(DataPrepError::invalid_config(
            "sample_rate_hz",
            "must be > 0",
        ));
    }
    let effective_threads = match threads {
        Some(0) => {
            return Err(DataPrepError::invalid_config(
                "threads",
                format!("must be in 1..={MAX_ALLOWED_THREADS}"),
            ));
        }
        Some(n) if n > MAX_ALLOWED_THREADS => {
            return Err(DataPrepError::invalid_config(
                "threads",
                format!("must be <= {MAX_ALLOWED_THREADS}, got {n}"),
            ));
        }
        Some(n) => n,
        None => default_thread_count(),
    };

    let tmp_dir = TempDirGuard::create("quraq-dataprep-bench")?;
    let n_samples = ((f64::from(sample_rate_hz) * duration_s).round() as usize).max(1);
    let base_samples: Vec<f32> = (0..n_samples)
        .map(|i| 0.35 * (TAU * 440.0 * (i as f32) / (sample_rate_hz as f32)).sin())
        .collect();

    let mut entries = Vec::with_capacity(num_files);
    for idx in 0..num_files {
        let rel = format!("bench_{idx:06}.wav");
        let wav_path = tmp_dir.path.join(&rel);
        // Slightly perturb first sample so SHA-256 hashes are distinct when dedup_audio is enabled.
        let mut samples = base_samples.clone();
        if let Some(first) = samples.first_mut() {
            *first = ((idx % 1000) as f32) / 10_000.0;
        }
        write_wav_pcm16_atomic(&wav_path, &samples, sample_rate_hz)?;
        entries.push(ManifestEntry {
            id: format!("bench_{idx:06}"),
            audio_path: rel,
            duration_s,
            sample_rate_hz,
            text: format!("synthetic utterance {idx}"),
            dataset: Some("bench".to_string()),
            language: Some("kk".to_string()),
            split: Some("train".to_string()),
            speaker_id: None,
            video_id: None,
            audio_offset_s: None,
            metadata: None,
            extra: Map::new(),
        });
    }

    let mut cfg = AuditConfig::new(&tmp_dir.path);
    cfg.min_duration_s = 0.01;
    cfg.max_duration_s = 60.0;
    cfg.decode_samples = decode_samples;
    cfg.dedup_audio = dedup_audio;
    cfg.threads = Some(effective_threads);

    let outcome = audit_entries(entries, &cfg)?;
    Ok(BenchReport {
        num_files,
        threads: effective_threads,
        decode_samples,
        dedup_audio,
        elapsed_ms: outcome.report.elapsed_ms,
        files_per_sec: outcome.report.files_per_sec,
        total_hours: outcome.report.total_hours,
    })
}

fn run() -> Result<(), DataPrepError> {
    let cli = Cli::parse();

    match cli.command {
        Command::Audit {
            manifest,
            audio_root,
            out_manifest,
            exclude_manifests,
            min_duration_s,
            max_duration_s,
            required_sample_rate_hz,
            decode_samples,
            max_clipped_ratio,
            dedup_audio,
            dedup_text,
            threads,
        } => {
            let cfg = AuditConfig {
                audio_root,
                exclude_manifests,
                min_duration_s,
                max_duration_s,
                required_sample_rate_hz,
                decode_samples,
                max_clipped_ratio,
                dedup_audio,
                dedup_text,
                threads,
                out_manifest,
            };
            let outcome = audit_manifest(&manifest, &cfg)?;
            println!("{}", serde_json::to_string_pretty(&outcome.report)?);
        }

        Command::VadSplit {
            input,
            out_dir,
            out_manifest,
            no_split_stereo,
            frame_ms,
            energy_threshold_db,
            min_speech_s,
            min_silence_s,
            max_segment_s,
            pad_ms,
            dataset,
            language,
            split,
            threads,
        } => {
            let cfg = VadSplitConfig {
                vad: VadConfig {
                    frame_ms,
                    energy_threshold_db,
                    min_speech_s,
                    min_silence_s,
                    max_segment_s,
                    pad_ms,
                    split_stereo: !no_split_stereo,
                },
                dataset,
                language,
                split,
                threads,
            };
            let report = split_recordings_to_manifest(&input, &out_dir, &out_manifest, &cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }

        Command::Stats {
            manifest,
            batch_size,
        } => {
            let stats = compute_corpus_stats_from_file(&manifest, batch_size)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }

        Command::Bench {
            num_files,
            duration_s,
            sample_rate_hz,
            decode_samples,
            dedup_audio,
            threads,
        } => {
            let report = run_bench(
                num_files,
                duration_s,
                sample_rate_hz,
                decode_samples,
                dedup_audio,
                threads,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
