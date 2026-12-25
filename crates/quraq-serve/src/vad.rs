//! Stateful incremental PCM16 16 kHz mono energy VAD and WAV framing for WebSocket streaming.

use bytes::{BufMut, Bytes, BytesMut};

use crate::config::{MIN_WS_BUFFER_BYTES, VadPolicy};
use crate::error::ServeError;

/// Expected streaming PCM sample rate in Hz (16 kHz).
pub const SAMPLE_RATE_HZ: u32 = 16_000;

/// Expected streaming PCM channel count (mono).
pub const CHANNELS: u16 = 1;

/// Expected streaming PCM bit depth (signed 16-bit little-endian).
pub const BITS_PER_SAMPLE: u16 = 16;

/// Bytes per single mono PCM16 sample.
pub const BYTES_PER_SAMPLE: usize = 2;

/// Default VAD analysis chunk duration in milliseconds (`320 ms` = `5120` samples = `10240` bytes).
pub const DEFAULT_CHUNK_MS: u32 = 320;

/// Default trailing silence duration before finalizing an utterance (`640 ms`).
pub const DEFAULT_END_SILENCE_MS: u32 = 640;

/// Default minimum speech duration required before emitting an utterance (`200 ms` = `6400` bytes).
pub const DEFAULT_MIN_SPEECH_MS: u32 = 200;

/// Default maximum utterance duration before forcing an endpoint (`25.0 s`).
pub const DEFAULT_MAX_UTTERANCE_SECS: f32 = 25.0;

/// Default normalized RMS energy threshold in `[0.0, 1.0]` for speech detection.
pub const DEFAULT_ENERGY_THRESHOLD_RMS: f32 = 0.015;

/// Hard ceiling on the adaptive noise-floor term so soft speech or hum cannot deafen the VAD.
const MAX_ADAPTIVE_THRESHOLD_RMS: f64 = 0.08;

/// Standard RIFF/WAVE header length in bytes for uncompressed PCM audio.
pub const WAV_HEADER_BYTES: usize = 44;

/// Configuration for [`StreamingVad`].
#[derive(Clone, Debug, PartialEq)]
pub struct VadConfig {
    /// Analysis frame size in milliseconds (default `320`).
    pub chunk_ms: u32,
    /// Base normalized RMS energy threshold in `(0.0, 1.0]` (default `0.015`).
    pub energy_threshold_rms: f32,
    /// Consecutive trailing silence duration in ms to trigger utterance finalization.
    pub end_silence_ms: u32,
    /// Minimum speech duration in ms required to emit a finalized utterance (default `200`).
    pub min_speech_ms: u32,
    /// Maximum utterance duration in seconds before forcing an endpoint (`25.0`).
    pub max_utterance_secs: f32,
    /// Maximum total buffered bytes (`pending + utterance_buf`) to prevent OOM denial-of-service.
    pub max_buffer_bytes: usize,
    /// Whether to gently track background silence RMS and raise threshold above steady noise.
    pub adaptive_noise_floor: bool,
}

impl VadConfig {
    /// Creates a [`VadConfig`] using standard 16 kHz PCM16 defaults and a given buffer cap.
    #[must_use]
    pub const fn with_max_buffer_bytes(max_buffer_bytes: usize) -> Self {
        Self {
            chunk_ms: DEFAULT_CHUNK_MS,
            energy_threshold_rms: DEFAULT_ENERGY_THRESHOLD_RMS,
            end_silence_ms: DEFAULT_END_SILENCE_MS,
            min_speech_ms: DEFAULT_MIN_SPEECH_MS,
            max_utterance_secs: DEFAULT_MAX_UTTERANCE_SECS,
            max_buffer_bytes,
            adaptive_noise_floor: true,
        }
    }

    /// Creates a [`VadConfig`] from a validated [`VadPolicy`] and `max_buffer_bytes`.
    #[must_use]
    pub const fn from_policy(policy: &VadPolicy, max_buffer_bytes: usize) -> Self {
        Self {
            chunk_ms: DEFAULT_CHUNK_MS,
            energy_threshold_rms: policy.energy_threshold_rms,
            end_silence_ms: policy.end_silence_ms,
            min_speech_ms: policy.min_speech_ms,
            max_utterance_secs: DEFAULT_MAX_UTTERANCE_SECS,
            max_buffer_bytes,
            adaptive_noise_floor: policy.adaptive_noise_floor,
        }
    }

    /// Validates the VAD parameters and returns `(chunk_bytes, max_utterance_bytes, min_speech_bytes)`.
    ///
    /// Guarantees `max_buffer_bytes >= 2 * chunk_bytes` and bounds `max_utterance_bytes` to
    /// at most `max_buffer_bytes - chunk_bytes` (rounded down to a chunk multiple), ensuring
    /// continuous speech always forces a clean endpoint before triggering `PayloadTooLarge`.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if any parameter is out of range.
    pub fn validate(&self) -> Result<(usize, usize, usize), ServeError> {
        if self.chunk_ms == 0 || self.chunk_ms > 5_000 {
            return Err(ServeError::Config(
                "vad.chunk_ms must be in 1..=5000".to_owned(),
            ));
        }
        if !self.energy_threshold_rms.is_finite()
            || self.energy_threshold_rms <= 0.0
            || self.energy_threshold_rms > 1.0
        {
            return Err(ServeError::Config(
                "vad.energy_threshold_rms must be finite in (0.0, 1.0]".to_owned(),
            ));
        }
        if self.end_silence_ms == 0 {
            return Err(ServeError::Config(
                "vad.end_silence_ms must be greater than zero".to_owned(),
            ));
        }
        if self.min_speech_ms > 10_000 {
            return Err(ServeError::Config(
                "vad.min_speech_ms must be in 0..=10000".to_owned(),
            ));
        }
        if !self.max_utterance_secs.is_finite() || self.max_utterance_secs <= 0.0 {
            return Err(ServeError::Config(
                "vad.max_utterance_secs must be finite and positive".to_owned(),
            ));
        }

        let samples_per_chunk = u64::from(SAMPLE_RATE_HZ)
            .checked_mul(u64::from(self.chunk_ms))
            .map(|v| v / 1_000)
            .ok_or_else(|| ServeError::Config("vad chunk_ms overflow".to_owned()))?;
        let chunk_bytes_u64 = samples_per_chunk
            .checked_mul(BYTES_PER_SAMPLE as u64)
            .ok_or_else(|| ServeError::Config("vad chunk_bytes overflow".to_owned()))?;
        let chunk_bytes = usize::try_from(chunk_bytes_u64)
            .map_err(|_| ServeError::Config("vad chunk_bytes exceeds platform usize".to_owned()))?;
        if chunk_bytes == 0 {
            return Err(ServeError::Config(
                "vad chunk_bytes computed to zero".to_owned(),
            ));
        }

        let min_required_buffer = chunk_bytes.saturating_mul(2).max(MIN_WS_BUFFER_BYTES);
        if self.max_buffer_bytes < min_required_buffer {
            return Err(ServeError::Config(format!(
                "vad.max_buffer_bytes must be at least {min_required_buffer}"
            )));
        }

        let max_safe_utterance = ((self.max_buffer_bytes - chunk_bytes) / chunk_bytes)
            .saturating_mul(chunk_bytes)
            .max(chunk_bytes);

        let requested_utterance_bytes = if self.max_utterance_secs > 86_400.0 {
            max_safe_utterance
        } else {
            let max_utterance_samples = (f64::from(self.max_utterance_secs)
                * f64::from(SAMPLE_RATE_HZ))
            .round()
            .max(1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let raw_bytes = (max_utterance_samples as u64).saturating_mul(BYTES_PER_SAMPLE as u64);
            usize::try_from(raw_bytes).unwrap_or(max_safe_utterance)
        };
        let max_utterance_bytes = requested_utterance_bytes
            .min(max_safe_utterance)
            .max(chunk_bytes);

        let min_speech_samples =
            u64::from(SAMPLE_RATE_HZ).saturating_mul(u64::from(self.min_speech_ms)) / 1_000;
        let min_speech_bytes =
            usize::try_from(min_speech_samples.saturating_mul(BYTES_PER_SAMPLE as u64))
                .unwrap_or(max_utterance_bytes)
                .min(max_utterance_bytes);

        Ok((chunk_bytes, max_utterance_bytes, min_speech_bytes))
    }
}

/// Speech segmentation event emitted by [`StreamingVad`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VadEvent {
    /// Active speech utterance snapshot suitable for fast partial streaming transcription.
    Partial(Vec<u8>),
    /// Completed utterance PCM16 bytes ready for finalized (and optionally escalated) ASR.
    Final {
        /// Raw PCM16LE 16 kHz mono audio bytes for the utterance.
        pcm_bytes: Vec<u8>,
        /// `true` when finalized due to hitting `max_utterance_secs` or buffer headroom.
        forced_endpoint: bool,
    },
}

/// Stateful incremental energy-based Voice Activity Detector for 16 kHz mono PCM16 streams.
///
/// Features:
/// - 1-chunk pre-roll ring buffer so word onsets are never clipped,
/// - Optional gentle adaptive background noise-floor tracking,
/// - Minimum speech duration filtering (`min_speech_ms`),
/// - Incremental chunk draining so misaligned/large valid frames force clean endpoints
///   without triggering premature `PayloadTooLarge` errors.
#[derive(Debug)]
pub struct StreamingVad {
    config: VadConfig,
    chunk_bytes: usize,
    max_utterance_bytes: usize,
    min_speech_bytes: usize,
    pending: Vec<u8>,
    prev_silent_chunk: Vec<u8>,
    utterance_buf: Vec<u8>,
    speech_bytes: usize,
    in_speech: bool,
    silence_ms: u32,
    noise_floor_rms: f64,
}

impl StreamingVad {
    /// Creates a validated [`StreamingVad`] instance.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::Config`] if `config` fails validation.
    pub fn new(config: VadConfig) -> Result<Self, ServeError> {
        let (chunk_bytes, max_utterance_bytes, min_speech_bytes) = config.validate()?;
        Ok(Self {
            config,
            chunk_bytes,
            max_utterance_bytes,
            min_speech_bytes,
            pending: Vec::with_capacity(chunk_bytes),
            prev_silent_chunk: Vec::with_capacity(chunk_bytes),
            utterance_buf: Vec::new(),
            speech_bytes: 0,
            in_speech: false,
            silence_ms: 0,
            noise_floor_rms: 0.0,
        })
    }

    /// Returns the analysis frame size in bytes (e.g. `10240` for `320 ms` at 16 kHz PCM16).
    #[must_use]
    pub const fn chunk_bytes(&self) -> usize {
        self.chunk_bytes
    }

    /// Returns the minimum voiced byte length required before finalizing an utterance.
    #[must_use]
    pub const fn min_speech_bytes(&self) -> usize {
        self.min_speech_bytes
    }

    /// Returns the total currently buffered bytes (`pending + utterance_buf`).
    #[must_use]
    pub fn buffered_bytes(&self) -> usize {
        self.pending.len().saturating_add(self.utterance_buf.len())
    }

    /// Returns the currently allocated capacity of the internal `pending` byte buffer.
    #[must_use]
    pub fn pending_capacity(&self) -> usize {
        self.pending.capacity()
    }

    /// Returns the current effective normalized RMS threshold (including adaptive floor).
    ///
    /// Caps only the adaptive term (`(base * 3.0).min(0.08)`) so an explicit high
    /// `energy_threshold_rms` is never clamped down.
    #[must_use]
    pub fn effective_threshold_rms(&self) -> f64 {
        let base = f64::from(self.config.energy_threshold_rms);
        if self.config.adaptive_noise_floor {
            let adaptive_cap = (base * 3.0).min(MAX_ADAPTIVE_THRESHOLD_RMS);
            base.max((self.noise_floor_rms * 2.0).min(adaptive_cap))
        } else {
            base
        }
    }

    /// Pushes raw PCM16LE 16 kHz mono bytes into the VAD and returns zero or more [`VadEvent`]s.
    ///
    /// Rejects single frames larger than `max_buffer_bytes` immediately before allocating,
    /// then drains `pcm_chunk` incrementally in `chunk_bytes` steps so forced endpoints free
    /// buffer headroom automatically on misaligned or multi-chunk browser frames. Coalesces
    /// superseded [`VadEvent::Partial`] snapshots to at most one per call.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::PayloadTooLarge`] if `pcm_chunk` exceeds `VadConfig::max_buffer_bytes`.
    pub fn push_pcm(&mut self, pcm_chunk: &[u8]) -> Result<Vec<VadEvent>, ServeError> {
        if pcm_chunk.len() > self.config.max_buffer_bytes {
            return Err(ServeError::PayloadTooLarge {
                max_bytes: self.config.max_buffer_bytes,
            });
        }
        if pcm_chunk.is_empty() {
            return Ok(Vec::new());
        }

        let mut events = Vec::new();
        let mut emit_partial = false;
        let mut cursor = 0usize;

        while cursor < pcm_chunk.len() {
            let need = self.chunk_bytes.saturating_sub(self.pending.len());
            let take = need.min(pcm_chunk.len() - cursor);
            let projected = self
                .pending
                .len()
                .saturating_add(self.utterance_buf.len())
                .saturating_add(take);
            if projected > self.config.max_buffer_bytes {
                return Err(ServeError::PayloadTooLarge {
                    max_bytes: self.config.max_buffer_bytes,
                });
            }

            let slice = &pcm_chunk[cursor..cursor + take];
            cursor += take;

            if self.pending.is_empty() && slice.len() == self.chunk_bytes {
                self.process_frame(slice, &mut events, &mut emit_partial);
            } else {
                self.pending.extend_from_slice(slice);
                if self.pending.len() == self.chunk_bytes {
                    let frame = std::mem::take(&mut self.pending);
                    self.process_frame(&frame, &mut events, &mut emit_partial);
                    self.pending = frame;
                    self.pending.clear();
                }
            }
        }

        if self.pending.is_empty() && self.pending.capacity() > self.chunk_bytes.saturating_mul(4) {
            self.pending.shrink_to(self.chunk_bytes);
        }

        if emit_partial
            && self.in_speech
            && !self.utterance_buf.is_empty()
            && self.speech_bytes >= self.min_speech_bytes
        {
            events.push(VadEvent::Partial(self.utterance_buf.clone()));
        }

        Ok(events)
    }

    fn process_frame(&mut self, frame: &[u8], events: &mut Vec<VadEvent>, emit_partial: &mut bool) {
        let rms = pcm16le_rms(frame);
        let threshold = self.effective_threshold_rms();
        let is_speech = rms >= threshold;

        if is_speech {
            if self.in_speech {
                self.silence_ms = 0;
            } else {
                self.in_speech = true;
                self.silence_ms = 0;
                self.speech_bytes = 0;
                if !self.prev_silent_chunk.is_empty()
                    && self.prev_silent_chunk.len().saturating_add(frame.len())
                        <= self.max_utterance_bytes
                {
                    self.utterance_buf
                        .extend_from_slice(&self.prev_silent_chunk);
                }
                self.prev_silent_chunk.clear();
            }

            self.utterance_buf.extend_from_slice(frame);
            self.speech_bytes = self.speech_bytes.saturating_add(frame.len());

            if self.utterance_buf.len() >= self.max_utterance_bytes {
                let pcm_bytes = std::mem::take(&mut self.utterance_buf);
                let voiced = self.speech_bytes;
                self.reset_utterance();
                *emit_partial = false;
                if voiced >= self.min_speech_bytes {
                    events.push(VadEvent::Final {
                        pcm_bytes,
                        forced_endpoint: true,
                    });
                }
            } else {
                *emit_partial = true;
            }
        } else if self.in_speech {
            self.utterance_buf.extend_from_slice(frame);
            self.silence_ms = self.silence_ms.saturating_add(self.config.chunk_ms);

            let hit_max_len = self.utterance_buf.len() >= self.max_utterance_bytes;
            let hit_silence = self.silence_ms >= self.config.end_silence_ms;
            if hit_max_len || hit_silence {
                let pcm_bytes = std::mem::take(&mut self.utterance_buf);
                let voiced = self.speech_bytes;
                self.reset_utterance();
                *emit_partial = false;
                if voiced >= self.min_speech_bytes {
                    events.push(VadEvent::Final {
                        pcm_bytes,
                        forced_endpoint: hit_max_len && !hit_silence,
                    });
                }
            }
        } else {
            // Update asymmetric clamped adaptive noise floor on silence and retain 1-chunk pre-roll.
            if self.config.adaptive_noise_floor {
                let base = f64::from(self.config.energy_threshold_rms);
                let adaptive_cap = (base * 3.0).min(MAX_ADAPTIVE_THRESHOLD_RMS);
                if self.noise_floor_rms == 0.0 {
                    self.noise_floor_rms = rms.min(base);
                } else if rms < self.noise_floor_rms {
                    self.noise_floor_rms = 0.85 * self.noise_floor_rms + 0.15 * rms;
                } else {
                    let clamped_sample =
                        rms.min(self.noise_floor_rms * 1.25).min(adaptive_cap / 2.0);
                    self.noise_floor_rms = 0.98 * self.noise_floor_rms + 0.02 * clamped_sample;
                }
            }
            self.prev_silent_chunk.clear();
            self.prev_silent_chunk.extend_from_slice(frame);
        }
    }

    fn reset_utterance(&mut self) {
        self.in_speech = false;
        self.silence_ms = 0;
        self.speech_bytes = 0;
        self.prev_silent_chunk.clear();
    }

    /// Flushes any active buffered utterance into a finalized [`VadEvent::Final`].
    ///
    /// Drops empty, silent, or sub-`min_speech_bytes` remnants cleanly, returning `None`.
    #[must_use]
    pub fn flush(&mut self) -> Option<VadEvent> {
        let even_pending = self.pending.len() - (self.pending.len() % BYTES_PER_SAMPLE);

        if !self.in_speech && self.utterance_buf.is_empty() {
            if even_pending < self.min_speech_bytes || even_pending == 0 {
                self.pending.clear();
                self.prev_silent_chunk.clear();
                return None;
            }
            let rms = pcm16le_rms(&self.pending[..even_pending]);
            if rms < self.effective_threshold_rms() {
                self.pending.clear();
                self.prev_silent_chunk.clear();
                return None;
            }
            let mut pcm_bytes = Vec::with_capacity(self.prev_silent_chunk.len() + even_pending);
            if !self.prev_silent_chunk.is_empty() {
                pcm_bytes.extend_from_slice(&self.prev_silent_chunk);
            }
            pcm_bytes.extend_from_slice(&self.pending[..even_pending]);
            self.pending.clear();
            self.prev_silent_chunk.clear();
            return Some(VadEvent::Final {
                pcm_bytes,
                forced_endpoint: false,
            });
        }

        if even_pending > 0 {
            let tail = &self.pending[..even_pending];
            self.utterance_buf.extend_from_slice(tail);
            if pcm16le_rms(tail) >= self.effective_threshold_rms() {
                self.speech_bytes = self.speech_bytes.saturating_add(even_pending);
            }
        }
        self.pending.clear();

        let voiced = self.speech_bytes;
        let pcm_bytes = std::mem::take(&mut self.utterance_buf);
        self.reset_utterance();

        if pcm_bytes.is_empty() || voiced < self.min_speech_bytes {
            None
        } else {
            Some(VadEvent::Final {
                pcm_bytes,
                forced_endpoint: false,
            })
        }
    }
}

/// Computes normalized root-mean-square energy in `[0.0, 1.0]` for PCM16LE samples.
#[must_use]
pub fn pcm16le_rms(pcm_bytes: &[u8]) -> f64 {
    let mut sum_sq = 0.0_f64;
    let mut samples = 0_u64;

    for chunk in pcm_bytes.as_chunks::<BYTES_PER_SAMPLE>().0 {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        let norm = f64::from(sample) / 32_768.0_f64;
        sum_sq += norm * norm;
        samples += 1;
    }

    if samples == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let denom = samples as f64;
    (sum_sq / denom).sqrt()
}

/// Wraps raw PCM16LE audio bytes in a standard 44-byte RIFF/WAVE header without external crates.
///
/// # Errors
///
/// Returns [`ServeError::BadRequest`] if `sample_rate == 0`, `channels == 0`, `pcm_bytes` has an
/// odd byte length, or the payload size overflows the 32-bit RIFF chunk size header.
pub fn encode_pcm16_wav(
    pcm_bytes: &[u8],
    sample_rate: u32,
    channels: u16,
) -> Result<Bytes, ServeError> {
    if sample_rate == 0 {
        return Err(ServeError::BadRequest(
            "WAV sample_rate must be greater than zero".to_owned(),
        ));
    }
    if channels == 0 {
        return Err(ServeError::BadRequest(
            "WAV channels must be greater than zero".to_owned(),
        ));
    }
    if !pcm_bytes.len().is_multiple_of(BYTES_PER_SAMPLE) {
        return Err(ServeError::BadRequest(
            "PCM16 payload length must be an even number of bytes".to_owned(),
        ));
    }

    let data_len = u32::try_from(pcm_bytes.len()).map_err(|_| {
        ServeError::BadRequest("PCM16 payload exceeds 4 GiB RIFF WAV limit".to_owned())
    })?;
    let riff_size = data_len.checked_add(36).ok_or_else(|| {
        ServeError::BadRequest("PCM16 payload exceeds 4 GiB RIFF WAV limit".to_owned())
    })?;
    let block_align = channels
        .checked_mul(2)
        .ok_or_else(|| ServeError::BadRequest("WAV block_align overflow".to_owned()))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| ServeError::BadRequest("WAV byte_rate overflow".to_owned()))?;
    let total_len = WAV_HEADER_BYTES
        .checked_add(pcm_bytes.len())
        .ok_or_else(|| ServeError::BadRequest("WAV output buffer size overflow".to_owned()))?;

    let mut out = BytesMut::with_capacity(total_len);
    out.put_slice(b"RIFF");
    out.put_u32_le(riff_size);
    out.put_slice(b"WAVE");
    out.put_slice(b"fmt ");
    out.put_u32_le(16);
    out.put_u16_le(1);
    out.put_u16_le(channels);
    out.put_u32_le(sample_rate);
    out.put_u32_le(byte_rate);
    out.put_u16_le(block_align);
    out.put_u16_le(BITS_PER_SAMPLE);
    out.put_slice(b"data");
    out.put_u32_le(data_len);
    out.put_slice(pcm_bytes);
    Ok(out.freeze())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_tone_pcm(chunks: usize, chunk_bytes: usize, amplitude: i16) -> Vec<u8> {
        let total_samples = (chunks * chunk_bytes) / 2;
        let mut buf = Vec::with_capacity(chunks * chunk_bytes);
        for i in 0..total_samples {
            let sample = if i % 2 == 0 { amplitude } else { -amplitude };
            buf.extend_from_slice(&sample.to_le_bytes());
        }
        buf
    }

    #[test]
    fn vad_prepends_preroll_emits_coalesced_partial_and_final_after_silence()
    -> Result<(), ServeError> {
        let mut vad = StreamingVad::new(VadConfig::with_max_buffer_bytes(256 * 1024))?;
        let chunk = vad.chunk_bytes();
        assert_eq!(chunk, 10_240);

        // Leading silence is stored in the 1-chunk pre-roll slot (not utterance_buf).
        let leading_silence = vec![0u8; chunk * 2];
        assert_eq!(vad.push_pcm(&leading_silence)?, Vec::<VadEvent>::new());
        assert_eq!(vad.buffered_bytes(), 0);

        // Two chunks pushed in one call coalesce into 1 Partial including 1-chunk pre-roll.
        let speech = synth_tone_pcm(2, chunk, 8_000);
        let speech_events = vad.push_pcm(&speech)?;
        assert_eq!(speech_events.len(), 1);
        assert!(matches!(
            &speech_events[0],
            VadEvent::Partial(buf) if buf.len() == chunk * 3
        ));

        // Two chunks (640 ms) of trailing silence finalize the utterance (1 pre-roll + 2 speech + 2 silence).
        let trailing_silence = vec![0u8; chunk * 2];
        let end_events = vad.push_pcm(&trailing_silence)?;
        assert_eq!(end_events.len(), 1);
        assert!(matches!(
            &end_events[0],
            VadEvent::Final {
                pcm_bytes,
                forced_endpoint: false
            } if pcm_bytes.len() == chunk * 5
        ));
        Ok(())
    }

    #[test]
    fn vad_forces_endpoint_at_max_utterance_duration() -> Result<(), ServeError> {
        let mut cfg = VadConfig::with_max_buffer_bytes(2 * 1024 * 1024);
        cfg.max_utterance_secs = 0.64; // 2 chunks of 320 ms
        let mut vad = StreamingVad::new(cfg)?;
        let chunk = vad.chunk_bytes();

        let speech = synth_tone_pcm(2, chunk, 10_000);
        let events = vad.push_pcm(&speech)?;
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            VadEvent::Final {
                pcm_bytes,
                forced_endpoint: true
            } if pcm_bytes.len() == chunk * 2
        ));
        Ok(())
    }

    #[test]
    fn vad_coalesces_large_multi_chunk_push_and_keeps_pending_bounded() -> Result<(), ServeError> {
        let mut vad = StreamingVad::new(VadConfig::with_max_buffer_bytes(2 * 1024 * 1024))?;
        let chunk = vad.chunk_bytes();

        let big_speech = synth_tone_pcm(10, chunk, 9_000);
        let events = vad.push_pcm(&big_speech)?;
        let partial_count = events
            .iter()
            .filter(|e| matches!(e, VadEvent::Partial(_)))
            .count();
        assert_eq!(partial_count, 1);
        assert!(vad.pending_capacity() <= chunk * 4);
        Ok(())
    }

    #[test]
    fn vad_incremental_drain_handles_misaligned_large_frames_without_payload_too_large()
    -> Result<(), ServeError> {
        let mut vad = StreamingVad::new(VadConfig::with_max_buffer_bytes(65_536))?;
        // Push misaligned 32_768-byte browser frames continuously (7 frames = ~224 KiB).
        let mut misaligned = Vec::with_capacity(32_768);
        for i in 0..(32_768 / 2) {
            let sample: i16 = if i % 2 == 0 { 10_000 } else { -10_000 };
            misaligned.extend_from_slice(&sample.to_le_bytes());
        }

        let mut forced_finals = 0usize;
        for _ in 0..7 {
            let events = vad.push_pcm(&misaligned)?;
            for event in events {
                if matches!(
                    event,
                    VadEvent::Final {
                        forced_endpoint: true,
                        ..
                    }
                ) {
                    forced_finals += 1;
                }
            }
        }
        assert!(forced_finals >= 3);
        Ok(())
    }

    #[test]
    fn vad_adaptive_noise_floor_and_min_speech_flush_filter() -> Result<(), ServeError> {
        let mut vad = StreamingVad::new(VadConfig::with_max_buffer_bytes(256 * 1024))?;
        let chunk = vad.chunk_bytes();

        // Feed low-level hum below base threshold (amplitude 360 -> RMS ~0.011 < 0.015).
        let hum = synth_tone_pcm(1, chunk, 360);
        for _ in 0..10 {
            assert_eq!(vad.push_pcm(&hum)?, Vec::<VadEvent>::new());
        }
        // Adaptive noise floor elevates threshold above base 0.015.
        assert!(vad.effective_threshold_rms() > f64::from(DEFAULT_ENERGY_THRESHOLD_RMS));

        // Tiny <200 ms speech remnant (100 bytes) is dropped cleanly on flush instead of crashing WAV.
        let tiny_remnant = synth_tone_pcm(1, 100, 12_000);
        assert_eq!(vad.push_pcm(&tiny_remnant)?, Vec::<VadEvent>::new());
        assert_eq!(vad.flush(), None);
        Ok(())
    }

    #[test]
    fn vad_adaptive_noise_floor_does_not_ratchet_deaf_and_preserves_high_base()
    -> Result<(), ServeError> {
        let mut vad = StreamingVad::new(VadConfig::with_max_buffer_bytes(256 * 1024))?;
        let chunk = vad.chunk_bytes();
        let adaptive_cap = (f64::from(DEFAULT_ENERGY_THRESHOLD_RMS) * 3.0).min(0.08);

        // Feed many ramping sub-threshold frames trying to ratchet the floor upward.
        for amp in [350i16, 450, 550, 650, 750, 900, 1_100, 1_300] {
            for _ in 0..5 {
                let frame = synth_tone_pcm(1, chunk, amp);
                let _ = vad.push_pcm(&frame)?;
            }
        }
        assert!(vad.effective_threshold_rms() <= adaptive_cap + 1e-9);

        // Real speech at ~0.10 RMS (amplitude ~3277) is still reliably detected.
        let real_speech = synth_tone_pcm(1, chunk, 3_300);
        let events = vad.push_pcm(&real_speech)?;
        assert!(events.iter().any(|e| matches!(e, VadEvent::Partial(_))));

        // Explicit base energy_threshold_rms = 0.4 with adaptive_noise_floor = true stays 0.4.
        let mut high_cfg = VadConfig::with_max_buffer_bytes(256 * 1024);
        high_cfg.energy_threshold_rms = 0.4;
        high_cfg.adaptive_noise_floor = true;
        let mut high_vad = StreamingVad::new(high_cfg)?;
        let low_noise = synth_tone_pcm(1, chunk, 1_000);
        let _ = high_vad.push_pcm(&low_noise)?;
        assert!((high_vad.effective_threshold_rms() - 0.4).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn vad_rejects_oversized_buffer_and_sub_minimum_config() -> Result<(), ServeError> {
        assert!(StreamingVad::new(VadConfig::with_max_buffer_bytes(10_240)).is_err());

        let mut vad = StreamingVad::new(VadConfig::with_max_buffer_bytes(MIN_WS_BUFFER_BYTES))?;
        let huge = vec![1u8; MIN_WS_BUFFER_BYTES + 1];
        let err = vad.push_pcm(&huge);
        assert!(matches!(
            err,
            Err(ServeError::PayloadTooLarge {
                max_bytes: MIN_WS_BUFFER_BYTES
            })
        ));
        assert_eq!(vad.buffered_bytes(), 0);
        Ok(())
    }

    #[test]
    fn wav_encoder_produces_valid_44_byte_header() -> Result<(), ServeError> {
        let pcm = vec![0u8; 320];
        let wav = encode_pcm16_wav(&pcm, SAMPLE_RATE_HZ, CHANNELS)?;
        assert_eq!(wav.len(), 44 + 320);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]), 356);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            16_000
        );
        assert_eq!(
            u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]),
            32_000
        );
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
            320
        );
        Ok(())
    }
}
