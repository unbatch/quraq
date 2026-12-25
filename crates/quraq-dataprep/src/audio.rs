//! WAV and FLAC audio inspection, streaming SHA-256 hashing, sample decoding,
//! and atomic PCM16 mono WAV export.

use std::fs::{self, File};
use std::io::{BufWriter, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::DataPrepError;
use crate::manifest::{atomic_replace, create_unique_temp_file, ensure_not_symlink};

/// Minimum RMS floor used before `log10` conversion (`-240 dBFS`).
const EPS_RMS: f64 = 1e-12;

/// Upper bound on initial per-channel vector capacity pre-allocated from untrusted FLAC headers.
const MAX_INITIAL_FLAC_CAPACITY: usize = 1_048_576;

/// Amplitude threshold at or above which a normalized sample is counted as clipped.
pub const CLIPPING_THRESHOLD: f64 = 0.999;

/// RMS level (dBFS) below which a recording is classified as silent.
pub const SILENCE_THRESHOLD_DBFS: f64 = -65.0;

/// Supported audio container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    /// RIFF/WAVE container (`hound`).
    Wav,
    /// Free Lossless Audio Codec container (`claxon`).
    Flac,
}

/// Inspection summary for a single WAV or FLAC audio file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioInspection {
    /// Detected audio container format.
    pub format: AudioFormat,
    /// Sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Number of channels (`1` for mono, `2` for stereo, etc.).
    pub channels: u16,
    /// Bits per sample (e.g., `8`, `16`, `24`, `32`).
    pub bits_per_sample: u16,
    /// Total number of per-channel sample frames.
    pub num_frames: u64,
    /// Exact audio duration in seconds (`num_frames / sample_rate_hz`).
    pub duration_s: f64,
    /// Optional lowercase hex-encoded SHA-256 digest of the raw audio file bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Optional RMS signal level in dBFS (populated when `decode_samples = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_dbfs: Option<f64>,
    /// Optional maximum absolute sample amplitude (populated when `decode_samples = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_abs: Option<f64>,
    /// Optional fraction of samples with `|x| >= 0.999` (populated when `decode_samples = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipped_ratio: Option<f64>,
    /// Optional silence flag (`rms_dbfs < -65.0`, populated when `decode_samples = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_silent: Option<bool>,
}

/// Decoded multi-channel `f32` audio waveform normalized to `[-1.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    /// Detected audio container format.
    pub format: AudioFormat,
    /// Sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Bits per sample in the source file.
    pub bits_per_sample: u16,
    /// Per-channel waveforms (`channels[ch_idx][frame_idx]`).
    pub channels: Vec<Vec<f32>>,
}

/// Running signal statistics accumulated during full-sample decode.
#[derive(Debug, Default)]
struct SampleAccumulator {
    sum_sq: f64,
    peak_abs: f64,
    clipped_count: u64,
    total_samples: u64,
}

impl SampleAccumulator {
    #[inline]
    fn push(&mut self, value: f64) {
        self.sum_sq += value * value;
        let abs_v = value.abs();
        if abs_v > self.peak_abs {
            self.peak_abs = abs_v;
        }
        if abs_v >= CLIPPING_THRESHOLD {
            self.clipped_count += 1;
        }
        self.total_samples += 1;
    }

    #[allow(clippy::cast_precision_loss)]
    fn finalize(self, path: &Path) -> Result<(f64, f64, f64, bool), DataPrepError> {
        if self.total_samples == 0 {
            return Err(DataPrepError::CorruptAudio {
                path: path.to_path_buf(),
                reason: "audio stream contains 0 decoded samples".to_string(),
            });
        }
        let n = self.total_samples as f64;
        let rms = (self.sum_sq / n).sqrt();
        let rms_dbfs = 20.0 * rms.max(EPS_RMS).log10();
        let clipped_ratio = (self.clipped_count as f64) / n;
        let is_silent = rms_dbfs < SILENCE_THRESHOLD_DBFS;
        Ok((rms_dbfs, self.peak_abs, clipped_ratio, is_silent))
    }
}

/// Compute the streaming SHA-256 hex digest of a file using a 64 KiB buffer.
///
/// # Errors
///
/// Returns [`DataPrepError::Io`] if the file cannot be opened or read.
pub fn sha256_file(path: &Path) -> Result<String, DataPrepError> {
    let mut file = File::open(path).map_err(|source| DataPrepError::io(path, source))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 65_536];

    loop {
        let n = file
            .read(&mut buf)
            .map_err(|source| DataPrepError::io(path, source))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(hex::encode(hasher.finalize()))
}

/// Detect audio container format from file magic bytes and extension.
fn detect_format(path: &Path) -> Result<AudioFormat, DataPrepError> {
    let mut file = File::open(path).map_err(|source| DataPrepError::io(path, source))?;
    let mut magic = [0_u8; 4];
    let n = file
        .read(&mut magic)
        .map_err(|source| DataPrepError::io(path, source))?;

    if n == 4 {
        if &magic == b"RIFF" {
            return Ok(AudioFormat::Wav);
        }
        if &magic == b"fLaC" {
            return Ok(AudioFormat::Flac);
        }
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if matches!(ext.as_deref(), Some("wav" | "flac")) {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "missing or corrupt RIFF/fLaC header magic".to_string(),
        });
    }

    Err(DataPrepError::UnsupportedAudioFormat {
        path: path.to_path_buf(),
        reason: "only WAV (RIFF) and FLAC (fLaC) audio files are supported".to_string(),
    })
}

/// Validate WAV header invariants and verify the file is not truncated relative to its claimed length.
fn validate_wav_spec(
    path: &Path,
    spec: hound::WavSpec,
    num_frames: u64,
    file_len: u64,
) -> Result<(), DataPrepError> {
    if spec.sample_rate == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "WAV sample_rate must be > 0".to_string(),
        });
    }
    if spec.channels == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "WAV channels must be >= 1".to_string(),
        });
    }
    if num_frames == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "WAV contains 0 audio frames".to_string(),
        });
    }

    match spec.sample_format {
        hound::SampleFormat::Int => {
            if !matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) {
                return Err(DataPrepError::UnsupportedAudioFormat {
                    path: path.to_path_buf(),
                    reason: format!(
                        "unsupported PCM WAV bit depth: {} bits",
                        spec.bits_per_sample
                    ),
                });
            }
        }
        hound::SampleFormat::Float => {
            if spec.bits_per_sample != 32 {
                return Err(DataPrepError::UnsupportedAudioFormat {
                    path: path.to_path_buf(),
                    reason: format!(
                        "unsupported float WAV bit depth: {} bits (only 32-bit float supported)",
                        spec.bits_per_sample
                    ),
                });
            }
        }
    }

    let bytes_per_sample = u64::from(spec.bits_per_sample / 8);
    let expected_payload = num_frames
        .saturating_mul(u64::from(spec.channels))
        .saturating_mul(bytes_per_sample);
    if file_len < expected_payload.saturating_add(12) {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!(
                "truncated WAV file: file size {file_len} bytes < claimed payload {expected_payload} bytes"
            ),
        });
    }

    Ok(())
}

fn accumulate_wav_samples<R: Read>(
    path: &Path,
    reader: &mut hound::WavReader<R>,
    spec: hound::WavSpec,
    expected_samples: u64,
) -> Result<(f64, f64, f64, bool), DataPrepError> {
    let mut acc = SampleAccumulator::default();

    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 8) => {
            for sample in reader.samples::<i8>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 8-bit decode error: {err}"),
                })?;
                acc.push(f64::from(s) / 128.0);
            }
        }
        (hound::SampleFormat::Int, 16) => {
            for sample in reader.samples::<i16>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 16-bit decode error: {err}"),
                })?;
                acc.push(f64::from(s) / 32_768.0);
            }
        }
        (hound::SampleFormat::Int, 24) => {
            for sample in reader.samples::<i32>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 24-bit decode error: {err}"),
                })?;
                acc.push(f64::from(s) / 8_388_608.0);
            }
        }
        (hound::SampleFormat::Int, 32) => {
            for sample in reader.samples::<i32>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 32-bit decode error: {err}"),
                })?;
                acc.push(f64::from(s) / 2_147_483_648.0);
            }
        }
        (hound::SampleFormat::Float, 32) => {
            for sample in reader.samples::<f32>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 32-bit float decode error: {err}"),
                })?;
                if !s.is_finite() {
                    return Err(DataPrepError::CorruptAudio {
                        path: path.to_path_buf(),
                        reason: "WAV float stream contains NaN or Inf sample".to_string(),
                    });
                }
                acc.push(f64::from(s));
            }
        }
        _ => {
            return Err(DataPrepError::UnsupportedAudioFormat {
                path: path.to_path_buf(),
                reason: format!(
                    "unsupported WAV format: {:?} {} bits",
                    spec.sample_format, spec.bits_per_sample
                ),
            });
        }
    }

    if acc.total_samples < expected_samples {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!(
                "truncated WAV sample stream: decoded {} of {} expected samples",
                acc.total_samples, expected_samples
            ),
        });
    }

    acc.finalize(path)
}

/// Inspect a WAV file using `hound`.
#[allow(clippy::cast_precision_loss)]
fn inspect_wav(path: &Path, decode_samples: bool) -> Result<AudioInspection, DataPrepError> {
    let file_len = fs::metadata(path)
        .map_err(|source| DataPrepError::io(path, source))?
        .len();
    let mut reader = hound::WavReader::open(path).map_err(|err| DataPrepError::CorruptAudio {
        path: path.to_path_buf(),
        reason: format!("invalid WAV header: {err}"),
    })?;

    let spec = reader.spec();
    let num_frames = u64::from(reader.duration());
    validate_wav_spec(path, spec, num_frames, file_len)?;

    let (rms_dbfs, peak_abs, clipped_ratio, is_silent) = if decode_samples {
        let expected_samples = num_frames.saturating_mul(u64::from(spec.channels));
        let (rms, peak, clip, silent) =
            accumulate_wav_samples(path, &mut reader, spec, expected_samples)?;
        (Some(rms), Some(peak), Some(clip), Some(silent))
    } else {
        (None, None, None, None)
    };

    let duration_s = (num_frames as f64) / f64::from(spec.sample_rate);
    Ok(AudioInspection {
        format: AudioFormat::Wav,
        sample_rate_hz: spec.sample_rate,
        channels: spec.channels,
        bits_per_sample: spec.bits_per_sample,
        num_frames,
        duration_s,
        sha256: None,
        rms_dbfs,
        peak_abs,
        clipped_ratio,
        is_silent,
    })
}

type FlacBlockStats = (u64, Option<f64>, Option<f64>, Option<f64>, Option<bool>);

fn accumulate_flac_blocks(
    path: &Path,
    reader: &mut claxon::FlacReader<File>,
    bits_per_sample: u16,
    expected_channels: u32,
    expected_samples: Option<u64>,
    decode_samples: bool,
) -> Result<FlacBlockStats, DataPrepError> {
    let scale = f64::from(1_u32 << (bits_per_sample - 1));
    let mut acc = SampleAccumulator::default();
    let mut decoded_frames = 0_u64;
    let mut block_buf = Vec::new();
    let mut blocks = reader.blocks();

    while let Some(block) =
        blocks
            .read_next_or_eof(block_buf)
            .map_err(|err| DataPrepError::CorruptAudio {
                path: path.to_path_buf(),
                reason: format!("FLAC block decode error: {err}"),
            })?
    {
        if block.channels() != expected_channels {
            return Err(DataPrepError::CorruptAudio {
                path: path.to_path_buf(),
                reason: format!(
                    "FLAC block channel count {} does not match streaminfo {}",
                    block.channels(),
                    expected_channels
                ),
            });
        }
        decoded_frames = decoded_frames.saturating_add(u64::from(block.duration()));
        if decode_samples {
            for ch in 0..block.channels() {
                for &s in block.channel(ch) {
                    acc.push(f64::from(s) / scale);
                }
            }
        }
        block_buf = block.into_buffer();
    }

    if decoded_frames == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC contains 0 decoded frames".to_string(),
        });
    }

    if let Some(expected) = expected_samples
        && decoded_frames < expected
    {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!(
                "truncated FLAC stream: decoded {decoded_frames} of {expected} expected frames"
            ),
        });
    }

    if decode_samples {
        let (rms, peak, clip, silent) = acc.finalize(path)?;
        Ok((
            decoded_frames,
            Some(rms),
            Some(peak),
            Some(clip),
            Some(silent),
        ))
    } else {
        Ok((decoded_frames, None, None, None, None))
    }
}

/// Inspect a FLAC file using `claxon`.
#[allow(clippy::cast_precision_loss)]
fn inspect_flac(path: &Path, decode_samples: bool) -> Result<AudioInspection, DataPrepError> {
    let mut reader = claxon::FlacReader::open(path).map_err(|err| DataPrepError::CorruptAudio {
        path: path.to_path_buf(),
        reason: format!("invalid FLAC header: {err}"),
    })?;

    let info = reader.streaminfo();
    if info.sample_rate == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC sample_rate must be > 0".to_string(),
        });
    }
    let channels = u16::try_from(info.channels).map_err(|_| DataPrepError::CorruptAudio {
        path: path.to_path_buf(),
        reason: format!("invalid FLAC channel count: {}", info.channels),
    })?;
    if channels == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC channels must be >= 1".to_string(),
        });
    }
    let bits_per_sample =
        u16::try_from(info.bits_per_sample).map_err(|_| DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!("invalid FLAC bit depth: {}", info.bits_per_sample),
        })?;
    if !matches!(bits_per_sample, 16 | 24) {
        return Err(DataPrepError::UnsupportedAudioFormat {
            path: path.to_path_buf(),
            reason: format!(
                "unsupported FLAC bit depth: {bits_per_sample} bits (only 16/24-bit int supported)"
            ),
        });
    }
    if let Some(0) = info.samples {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC contains 0 audio frames".to_string(),
        });
    }

    let (num_frames, rms_dbfs, peak_abs, clipped_ratio, is_silent) =
        if decode_samples || info.samples.is_none() {
            accumulate_flac_blocks(
                path,
                &mut reader,
                bits_per_sample,
                info.channels,
                info.samples,
                decode_samples,
            )?
        } else {
            let first_block = reader
                .blocks()
                .read_next_or_eof(Vec::new())
                .map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("FLAC block decode error: {err}"),
                })?;
            let Some(block) = first_block else {
                return Err(DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: "FLAC contains no audio blocks (header-only file)".to_string(),
                });
            };
            if block.channels() != info.channels {
                return Err(DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!(
                        "FLAC block channel count {} does not match streaminfo {}",
                        block.channels(),
                        info.channels
                    ),
                });
            }
            (info.samples.unwrap_or(0), None, None, None, None)
        };

    let duration_s = (num_frames as f64) / f64::from(info.sample_rate);
    Ok(AudioInspection {
        format: AudioFormat::Flac,
        sample_rate_hz: info.sample_rate,
        channels,
        bits_per_sample,
        num_frames,
        duration_s,
        sha256: None,
        rms_dbfs,
        peak_abs,
        clipped_ratio,
        is_silent,
    })
}

/// Inspect a WAV or FLAC file for metadata, optional streaming SHA-256, and optional
/// full-sample quality diagnostics (`rms_dbfs`, `peak_abs`, `clipped_ratio`, `is_silent`).
///
/// # Errors
///
/// Returns [`DataPrepError::Io`] on filesystem errors,
/// [`DataPrepError::UnsupportedAudioFormat`] for unsupported containers or bit depths,
/// or [`DataPrepError::CorruptAudio`] for corrupt/truncated headers, zero frames,
/// invalid sample rates, or `NaN`/`Inf` float samples.
pub fn inspect_audio_file(
    path: &Path,
    compute_sha256: bool,
    decode_samples: bool,
) -> Result<AudioInspection, DataPrepError> {
    let format = detect_format(path)?;
    let mut inspection = match format {
        AudioFormat::Wav => inspect_wav(path, decode_samples)?,
        AudioFormat::Flac => inspect_flac(path, decode_samples)?,
    };

    if compute_sha256 {
        inspection.sha256 = Some(sha256_file(path)?);
    }

    Ok(inspection)
}

/// Decode all channels of a WAV or FLAC file into per-channel `f32` vectors in `[-1.0, 1.0]`.
///
/// # Errors
///
/// Returns [`DataPrepError::Io`], [`DataPrepError::UnsupportedAudioFormat`], or
/// [`DataPrepError::CorruptAudio`] if the file cannot be read or decoded cleanly.
#[allow(clippy::cast_possible_truncation)]
pub fn decode_audio_file(path: &Path) -> Result<DecodedAudio, DataPrepError> {
    let format = detect_format(path)?;
    match format {
        AudioFormat::Wav => decode_wav(path),
        AudioFormat::Flac => decode_flac(path),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn decode_wav(path: &Path) -> Result<DecodedAudio, DataPrepError> {
    let file_len = fs::metadata(path)
        .map_err(|source| DataPrepError::io(path, source))?
        .len();
    let mut reader = hound::WavReader::open(path).map_err(|err| DataPrepError::CorruptAudio {
        path: path.to_path_buf(),
        reason: format!("invalid WAV header: {err}"),
    })?;

    let spec = reader.spec();
    let num_frames = u64::from(reader.duration());
    validate_wav_spec(path, spec, num_frames, file_len)?;

    let n_ch = usize::from(spec.channels);
    let cap = usize::try_from(num_frames).unwrap_or(0);
    let mut channels: Vec<Vec<f32>> = (0..n_ch).map(|_| Vec::with_capacity(cap)).collect();
    let mut ch_idx = 0_usize;

    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 8) => {
            for sample in reader.samples::<i8>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 8-bit decode error: {err}"),
                })?;
                channels[ch_idx].push(f32::from(s) / 128.0);
                ch_idx = (ch_idx + 1) % n_ch;
            }
        }
        (hound::SampleFormat::Int, 16) => {
            for sample in reader.samples::<i16>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 16-bit decode error: {err}"),
                })?;
                channels[ch_idx].push(f32::from(s) / 32_768.0);
                ch_idx = (ch_idx + 1) % n_ch;
            }
        }
        (hound::SampleFormat::Int, 24) => {
            for sample in reader.samples::<i32>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 24-bit decode error: {err}"),
                })?;
                channels[ch_idx].push((f64::from(s) / 8_388_608.0) as f32);
                ch_idx = (ch_idx + 1) % n_ch;
            }
        }
        (hound::SampleFormat::Int, 32) => {
            for sample in reader.samples::<i32>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 32-bit decode error: {err}"),
                })?;
                channels[ch_idx].push((f64::from(s) / 2_147_483_648.0) as f32);
                ch_idx = (ch_idx + 1) % n_ch;
            }
        }
        (hound::SampleFormat::Float, 32) => {
            for sample in reader.samples::<f32>() {
                let s = sample.map_err(|err| DataPrepError::CorruptAudio {
                    path: path.to_path_buf(),
                    reason: format!("WAV 32-bit float decode error: {err}"),
                })?;
                if !s.is_finite() {
                    return Err(DataPrepError::CorruptAudio {
                        path: path.to_path_buf(),
                        reason: "WAV float stream contains NaN or Inf sample".to_string(),
                    });
                }
                channels[ch_idx].push(s);
                ch_idx = (ch_idx + 1) % n_ch;
            }
        }
        _ => {
            return Err(DataPrepError::UnsupportedAudioFormat {
                path: path.to_path_buf(),
                reason: format!(
                    "unsupported WAV format: {:?} {} bits",
                    spec.sample_format, spec.bits_per_sample
                ),
            });
        }
    }

    let expected_samples = num_frames.saturating_mul(u64::from(spec.channels));
    let decoded_samples: u64 = channels
        .iter()
        .map(|c| u64::try_from(c.len()).unwrap_or(u64::MAX))
        .sum();
    if channels.first().is_none_or(Vec::is_empty) || decoded_samples < expected_samples {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!(
                "truncated WAV sample stream: decoded {decoded_samples} of {expected_samples} expected samples"
            ),
        });
    }

    Ok(DecodedAudio {
        format: AudioFormat::Wav,
        sample_rate_hz: spec.sample_rate,
        bits_per_sample: spec.bits_per_sample,
        channels,
    })
}

#[allow(clippy::cast_possible_truncation)]
fn decode_flac(path: &Path) -> Result<DecodedAudio, DataPrepError> {
    let mut reader = claxon::FlacReader::open(path).map_err(|err| DataPrepError::CorruptAudio {
        path: path.to_path_buf(),
        reason: format!("invalid FLAC header: {err}"),
    })?;

    let info = reader.streaminfo();
    if info.sample_rate == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC sample_rate must be > 0".to_string(),
        });
    }
    let n_ch = usize::try_from(info.channels).map_err(|_| DataPrepError::CorruptAudio {
        path: path.to_path_buf(),
        reason: format!("invalid FLAC channel count: {}", info.channels),
    })?;
    if n_ch == 0 {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC channels must be >= 1".to_string(),
        });
    }
    let bits_per_sample =
        u16::try_from(info.bits_per_sample).map_err(|_| DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!("invalid FLAC bit depth: {}", info.bits_per_sample),
        })?;
    if !matches!(bits_per_sample, 16 | 24) {
        return Err(DataPrepError::UnsupportedAudioFormat {
            path: path.to_path_buf(),
            reason: format!(
                "unsupported FLAC bit depth: {bits_per_sample} bits (only 16/24-bit int supported)"
            ),
        });
    }

    let scale = f64::from(1_u32 << (bits_per_sample - 1));
    let cap = info
        .samples
        .and_then(|s| usize::try_from(s).ok())
        .unwrap_or(0)
        .min(MAX_INITIAL_FLAC_CAPACITY);
    let mut channels: Vec<Vec<f32>> = (0..n_ch).map(|_| Vec::with_capacity(cap)).collect();
    let mut decoded_frames = 0_u64;
    let mut block_buf = Vec::new();
    let mut blocks = reader.blocks();

    while let Some(block) =
        blocks
            .read_next_or_eof(block_buf)
            .map_err(|err| DataPrepError::CorruptAudio {
                path: path.to_path_buf(),
                reason: format!("FLAC block decode error: {err}"),
            })?
    {
        if block.channels() != info.channels {
            return Err(DataPrepError::CorruptAudio {
                path: path.to_path_buf(),
                reason: format!(
                    "FLAC block channel count {} does not match streaminfo {}",
                    block.channels(),
                    info.channels
                ),
            });
        }
        decoded_frames = decoded_frames.saturating_add(u64::from(block.duration()));
        for (ch_idx, ch_vec) in channels.iter_mut().enumerate() {
            let Ok(ch_u32) = u32::try_from(ch_idx) else {
                continue;
            };
            for &s in block.channel(ch_u32) {
                ch_vec.push((f64::from(s) / scale) as f32);
            }
        }
        block_buf = block.into_buffer();
    }

    if decoded_frames == 0 || channels.first().is_none_or(Vec::is_empty) {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: "FLAC decoded 0 frames".to_string(),
        });
    }

    if let Some(expected) = info.samples
        && decoded_frames < expected
    {
        return Err(DataPrepError::CorruptAudio {
            path: path.to_path_buf(),
            reason: format!(
                "truncated FLAC stream: decoded {decoded_frames} of {expected} expected frames"
            ),
        });
    }

    Ok(DecodedAudio {
        format: AudioFormat::Flac,
        sample_rate_hz: info.sample_rate,
        bits_per_sample,
        channels,
    })
}

/// Atomically write mono 16-bit PCM WAV samples to `path`.
///
/// Non-finite samples are sanitized to `0.0` and amplitudes are clamped to `[-1.0, 1.0]`.
///
/// # Errors
///
/// Returns [`DataPrepError::InvalidConfig`] if `sample_rate_hz == 0` or `samples` is empty,
/// [`DataPrepError::UnsafePath`] if `path` is a symlink, or [`DataPrepError::Io`] on
/// filesystem errors.
#[allow(clippy::cast_possible_truncation)]
pub fn write_wav_pcm16_atomic(
    path: &Path,
    samples: &[f32],
    sample_rate_hz: u32,
) -> Result<(), DataPrepError> {
    if sample_rate_hz == 0 {
        return Err(DataPrepError::invalid_config(
            "sample_rate_hz",
            "must be > 0",
        ));
    }
    if samples.is_empty() {
        return Err(DataPrepError::invalid_config(
            "samples",
            "must contain at least one sample",
        ));
    }

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent).map_err(|source| DataPrepError::io(parent, source))?;
    ensure_not_symlink(path)?;

    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("segment");
    let (file, mut guard) = create_unique_temp_file(parent, stem)?;

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate_hz,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    {
        let file = file;
        let mut writer = hound::WavWriter::new(BufWriter::new(&file), spec).map_err(|err| {
            DataPrepError::io(
                path,
                std::io::Error::other(format!("WAV header error: {err}")),
            )
        })?;

        for &raw in samples {
            let clean = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let pcm = (f64::from(clean) * 32_767.0).round() as i16;
            writer.write_sample(pcm).map_err(|err| {
                DataPrepError::io(
                    path,
                    std::io::Error::other(format!("WAV write error: {err}")),
                )
            })?;
        }

        writer.finalize().map_err(|err| {
            DataPrepError::io(
                path,
                std::io::Error::other(format!("WAV finalize error: {err}")),
            )
        })?;
        file.sync_all()
            .map_err(|source| DataPrepError::io(path, source))?;
    }

    if let Some(tmp_path) = guard.path() {
        atomic_replace(tmp_path, path)?;
    }
    guard.disarm();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn write_test_wav_f32(
        path: &Path,
        sr: u32,
        samples: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(path, spec)?;
        for &s in samples {
            writer.write_sample(s)?;
        }
        writer.finalize()?;
        Ok(())
    }

    #[test]
    fn inspect_wav_metadata_and_full_decode() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let wav_path = tmp.path().join("tone.wav");
        let sr = 16_000_u32;
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..sr)
            .map(|i| 0.5 * (TAU * 440.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        write_wav_pcm16_atomic(&wav_path, &samples, sr)?;

        let fast = inspect_audio_file(&wav_path, true, false)?;
        assert_eq!(fast.format, AudioFormat::Wav);
        assert_eq!(fast.sample_rate_hz, 16_000);
        assert_eq!(fast.channels, 1);
        assert_eq!(fast.bits_per_sample, 16);
        assert_eq!(fast.num_frames, 16_000);
        assert!((fast.duration_s - 1.0).abs() < 1e-6);
        assert_eq!(fast.sha256.as_ref().map(String::len), Some(64));
        assert!(fast.rms_dbfs.is_none());

        let full = inspect_audio_file(&wav_path, false, true)?;
        assert!(full.rms_dbfs.is_some_and(|db| (-10.0..-8.0).contains(&db)));
        assert!(full.peak_abs.is_some_and(|p| (0.49..=0.51).contains(&p)));
        assert_eq!(full.clipped_ratio, Some(0.0));
        assert_eq!(full.is_silent, Some(false));
        Ok(())
    }

    #[test]
    fn inspect_rejects_nan_float_wav() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let wav_path = tmp.path().join("nan.wav");
        write_test_wav_f32(&wav_path, 16_000, &[0.1, f32::NAN, 0.2])?;
        let res = inspect_audio_file(&wav_path, false, true);
        assert!(matches!(res, Err(DataPrepError::CorruptAudio { .. })));
        Ok(())
    }

    #[test]
    fn inspect_detects_silence_and_clipping() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let silent_path = tmp.path().join("silent.wav");
        write_wav_pcm16_atomic(&silent_path, &vec![0.0_f32; 8_000], 16_000)?;
        let silent = inspect_audio_file(&silent_path, false, true)?;
        assert_eq!(silent.is_silent, Some(true));

        let clipped_path = tmp.path().join("clipped.wav");
        write_wav_pcm16_atomic(&clipped_path, &vec![1.0_f32; 8_000], 16_000)?;
        let clipped = inspect_audio_file(&clipped_path, false, true)?;
        assert!(clipped.clipped_ratio.is_some_and(|r| r >= 0.99));
        Ok(())
    }
}
