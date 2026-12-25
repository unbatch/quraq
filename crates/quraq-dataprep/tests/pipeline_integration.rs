//! End-to-end integration tests for `quraq-dataprep` library APIs and CLI binary.

use std::f32::consts::TAU;
use std::fs;
use std::path::Path;
use std::process::Command;

use quraq_dataprep::{
    AudioFormat, AuditConfig, DataPrepError, ManifestEntry, VadConfig, VadSplitConfig,
    audit_entries, audit_manifest, compute_corpus_stats_from_file, decode_audio_file,
    inspect_audio_file, read_manifest_jsonl, split_recordings_to_manifest,
    validate_safe_audio_path, write_manifest_atomic,
};
use serde_json::{Map, Value};

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn write_pcm16_mono_wav(
    path: &Path,
    sr: u32,
    samples: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        writer.write_sample((f64::from(clamped) * 32_767.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn write_pcm16_stereo_wav(
    path: &Path,
    sr: u32,
    left: &[f32],
    right: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(left.len(), right.len());
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for (&l, &r) in left.iter().zip(right.iter()) {
        writer.write_sample((f64::from(l.clamp(-1.0, 1.0)) * 32_767.0).round() as i16)?;
        writer.write_sample((f64::from(r.clamp(-1.0, 1.0)) * 32_767.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn sine_wave(sr: u32, duration_s: f32, amp: f32, freq_hz: f32) -> Vec<f32> {
    let n = ((sr as f32) * duration_s).round() as usize;
    (0..n)
        .map(|i| amp * (TAU * freq_hz * (i as f32) / (sr as f32)).sin())
        .collect()
}

fn make_entry(
    id: &str,
    audio_path: &str,
    duration_s: f64,
    text: &str,
    lang: &str,
    dataset: &str,
) -> ManifestEntry {
    ManifestEntry {
        id: id.to_string(),
        audio_path: audio_path.to_string(),
        duration_s,
        sample_rate_hz: 16_000,
        text: text.to_string(),
        dataset: Some(dataset.to_string()),
        language: Some(lang.to_string()),
        split: Some("train".to_string()),
        speaker_id: Some("spk_01".to_string()),
        video_id: None,
        audio_offset_s: Some(0.0),
        metadata: Some(serde_json::json!({"source": "integration_test"})),
        extra: Map::new(),
    }
}

/// CRC-8 with polynomial 0x07 (used by FLAC frame headers).
fn flac_crc8(bytes: &[u8]) -> u8 {
    let mut crc = 0_u8;
    for &b in bytes {
        crc ^= b;
        for _ in 0..8 {
            if (crc & 0x80) != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// CRC-16 with polynomial 0x8005 (used by FLAC frame footers).
fn flac_crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0_u16;
    for &b in bytes {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x8005;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Write a valid minimal 16-bit mono FLAC file containing 16000 constant samples (`1.0 s` at `16 kHz`).
fn write_minimal_flac_16bit_mono(
    path: &Path,
    constant_sample: i16,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    // Magic header
    out.extend_from_slice(b"fLaC");

    // STREAMINFO metadata block (is_last=1, type=0, length=34)
    out.push(0x80);
    out.extend_from_slice(&[0x00, 0x00, 0x22]);
    // min_block_size = 4096, max_block_size = 4096
    out.extend_from_slice(&4096_u16.to_be_bytes());
    out.extend_from_slice(&4096_u16.to_be_bytes());
    // min_frame_size = 0, max_frame_size = 0 (24-bit each)
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    // sample_rate (20 bits = 16000 = 0x03E80) | channels-1 (3 bits = 0) | bps-1 (5 bits = 15 = 0x0F) | total_samples (36 bits = 4096)
    let sr: u64 = 16_000;
    let ch_m1: u64 = 0;
    let bps_m1: u64 = 15;
    let total_samples: u64 = 4096;
    let packed: u64 = (sr << 44) | (ch_m1 << 41) | (bps_m1 << 36) | total_samples;
    out.extend_from_slice(&packed.to_be_bytes());
    // MD5 signature (16 bytes of 0 = unset)
    out.extend_from_slice(&[0_u8; 16]);

    // Single FLAC frame: 4096 samples, 16 kHz, mono, 16-bit, CONSTANT subframe.
    let mut frame = Vec::new();
    // Sync code (14 bits: 0x3FFE) + reserved(0) + blocking_strategy(0: fixed)
    frame.extend_from_slice(&[0xFF, 0xF8]);
    // block_size code = 0b1100 (4096 = 256 << 4), sample_rate code = 0b0000 (get from STREAMINFO)
    frame.push(0xC0);
    // channel_assignment = 0b0000 (1ch mono), sample_size = 0b100 (16-bit), reserved = 0
    frame.push(0x08);
    // UTF-8 coded frame number = 0
    frame.push(0x00);
    // CRC-8 over frame header
    let hdr_crc = flac_crc8(&frame);
    frame.push(hdr_crc);

    // Subframe header: 0 (pad) | 000000 (CONSTANT) | 0 (no wasted bits) = 0x00
    frame.push(0x00);
    // Constant sample value (16-bit signed big-endian)
    frame.extend_from_slice(&constant_sample.to_be_bytes());
    // CRC-16 over entire frame
    let footer_crc = flac_crc16(&frame);
    frame.extend_from_slice(&footer_crc.to_be_bytes());

    out.extend_from_slice(&frame);
    fs::write(path, out)?;
    Ok(())
}

#[test]
fn inspect_all_wav_bit_depths_and_flac() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let sr = 16_000_u32;

    // 8-bit PCM WAV
    let wav8 = tmp.path().join("pcm8.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 8,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav8, spec)?;
        for i in 0..4_000_i32 {
            #[allow(clippy::cast_possible_truncation)]
            let v = ((i % 64) - 32) as i8;
            w.write_sample(v)?;
        }
        w.finalize()?;
    }
    let i8_info = inspect_audio_file(&wav8, true, true)?;
    assert_eq!(i8_info.format, AudioFormat::Wav);
    assert_eq!(i8_info.bits_per_sample, 8);
    assert_eq!(i8_info.num_frames, 4_000);
    assert_eq!(i8_info.is_silent, Some(false));

    // 24-bit PCM WAV
    let wav24 = tmp.path().join("pcm24.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav24, spec)?;
        for _ in 0..4_000 {
            w.write_sample(2_000_000_i32)?;
        }
        w.finalize()?;
    }
    let i24_info = inspect_audio_file(&wav24, false, true)?;
    assert_eq!(i24_info.bits_per_sample, 24);
    assert_eq!(i24_info.is_silent, Some(false));

    // 32-bit PCM WAV
    let wav32 = tmp.path().join("pcm32.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav32, spec)?;
        for _ in 0..4_000 {
            w.write_sample(500_000_000_i32)?;
        }
        w.finalize()?;
    }
    let i32_info = inspect_audio_file(&wav32, false, true)?;
    assert_eq!(i32_info.bits_per_sample, 32);
    assert_eq!(i32_info.is_silent, Some(false));

    // 32-bit float WAV
    let float_wav = tmp.path().join("f32.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(&float_wav, spec)?;
        for s in sine_wave(sr, 0.25, 0.4, 440.0) {
            w.write_sample(s)?;
        }
        w.finalize()?;
    }
    let f32_info = inspect_audio_file(&float_wav, false, true)?;
    assert_eq!(f32_info.bits_per_sample, 32);
    assert_eq!(f32_info.is_silent, Some(false));

    // Minimal 16-bit mono FLAC
    let flac_path = tmp.path().join("const16.flac");
    write_minimal_flac_16bit_mono(&flac_path, 8_192)?;
    let flac_info = inspect_audio_file(&flac_path, true, true)?;
    assert_eq!(flac_info.format, AudioFormat::Flac);
    assert_eq!(flac_info.sample_rate_hz, 16_000);
    assert_eq!(flac_info.channels, 1);
    assert_eq!(flac_info.bits_per_sample, 16);
    assert_eq!(flac_info.num_frames, 4_096);
    assert_eq!(flac_info.is_silent, Some(false));
    assert_eq!(flac_info.sha256.as_ref().map(String::len), Some(64));

    let decoded_flac = decode_audio_file(&flac_path)?;
    assert_eq!(decoded_flac.channels.len(), 1);
    assert_eq!(decoded_flac.channels[0].len(), 4_096);
    assert!((decoded_flac.channels[0][0] - 0.25).abs() < 1e-4);

    Ok(())
}

#[test]
fn symlink_escape_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("corpus");
    fs::create_dir_all(&root)?;
    let outside = tmp.path().join("secret.wav");
    write_pcm16_mono_wav(&outside, 16_000, &sine_wave(16_000, 0.5, 0.3, 440.0))?;

    let link_path = root.join("escape_link.wav");

    #[cfg(unix)]
    let link_res = std::os::unix::fs::symlink(&outside, &link_path);
    #[cfg(windows)]
    let link_res = std::os::windows::fs::symlink_file(&outside, &link_path);

    if link_res.is_ok() {
        let check = validate_safe_audio_path("escape_link.wav", &root);
        assert!(check.is_err(), "symlink escaping allowed_root must fail");
    }

    // Traversal must always fail regardless of OS symlink privileges.
    assert!(validate_safe_audio_path("../secret.wav", &root).is_err());
    Ok(())
}

fn create_audit_fixture(
    root: &Path,
) -> Result<(std::path::PathBuf, std::path::PathBuf, std::path::PathBuf), Box<dyn std::error::Error>>
{
    let audio_root = root.join("audio");
    fs::create_dir_all(&audio_root)?;

    let sr = 16_000_u32;
    let good_a = sine_wave(sr, 1.0, 0.4, 300.0);
    write_pcm16_mono_wav(&audio_root.join("good_a.wav"), sr, &good_a)?;
    write_pcm16_mono_wav(&audio_root.join("good_a_copy.wav"), sr, &good_a)?;
    write_pcm16_mono_wav(
        &audio_root.join("good_b.wav"),
        sr,
        &sine_wave(sr, 1.5, 0.4, 520.0),
    )?;
    write_pcm16_mono_wav(
        &audio_root.join("good_c.wav"),
        sr,
        &sine_wave(sr, 1.2, 0.4, 680.0),
    )?;
    write_pcm16_mono_wav(
        &audio_root.join("short.wav"),
        sr,
        &sine_wave(sr, 0.05, 0.4, 440.0),
    )?;
    write_pcm16_mono_wav(&audio_root.join("silent.wav"), sr, &vec![0.0_f32; 16_000])?;
    write_pcm16_mono_wav(&audio_root.join("clipped.wav"), sr, &vec![1.0_f32; 16_000])?;
    fs::write(
        audio_root.join("corrupt.wav"),
        b"RIFF\x24\x00\x00\x00WAVEfmt ",
    )?;

    // Exclusion manifest with NFD decomposed 'й' to verify NFC alphanumeric normalization.
    let eval_manifest = root.join("eval_test.jsonl");
    let eval_entry = make_entry(
        "eval_1",
        "good_c.wav",
        1.2,
        "Сәлем, и\u{0306}әлем!",
        "kk",
        "eval_set",
    );
    write_manifest_atomic(&eval_manifest, &[eval_entry])?;

    let input_entries = vec![
        make_entry(
            "01_good_a",
            "good_a.wav",
            1.0,
            "Бүгін күн жақсы.",
            "kk",
            "ds1",
        ),
        make_entry(
            "02_dup_audio",
            "good_a_copy.wav",
            1.0,
            "Басқа мәтін",
            "kk",
            "ds1",
        ),
        make_entry(
            "03_dup_text",
            "good_b.wav",
            1.5,
            "бүгін, күн жақсы!",
            "kk",
            "ds1",
        ),
        make_entry(
            "04_eval_leak",
            "good_c.wav",
            1.2,
            "сәлем йәлем",
            "kk",
            "ds1",
        ),
        make_entry("05_traversal", "../escape.wav", 1.0, "escape", "kk", "ds1"),
        make_entry("06_corrupt", "corrupt.wav", 1.0, "broken", "ru", "ds2"),
        make_entry("07_short", "short.wav", 0.05, "tiny", "ru", "ds2"),
        make_entry("08_silent", "silent.wav", 1.0, "quiet", "ru", "ds2"),
        make_entry("09_clipped", "clipped.wav", 1.0, "loud", "ru", "ds2"),
        make_entry(
            "10_good_b_unique",
            "good_b.wav",
            1.5,
            "Уникальный текст",
            "ru",
            "ds2",
        ),
    ];
    let in_manifest = root.join("train.jsonl");
    write_manifest_atomic(&in_manifest, &input_entries)?;

    Ok((audio_root, eval_manifest, in_manifest))
}

#[test]
fn parallel_audit_determinism_leakage_dedup_and_drop_reasons()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let (audio_root, eval_manifest, in_manifest) = create_audit_fixture(tmp.path())?;

    let out_t1 = tmp.path().join("clean_t1.jsonl");
    let out_t4 = tmp.path().join("clean_t4.jsonl");

    let mut cfg1 = AuditConfig::new(&audio_root);
    cfg1.exclude_manifests = vec![eval_manifest];
    cfg1.min_duration_s = 0.2;
    cfg1.max_duration_s = 30.0;
    cfg1.decode_samples = true;
    cfg1.dedup_audio = true;
    cfg1.dedup_text = true;
    cfg1.threads = Some(1);
    cfg1.out_manifest = Some(out_t1.clone());

    let mut cfg4 = cfg1.clone();
    cfg4.threads = Some(4);
    cfg4.out_manifest = Some(out_t4.clone());

    let res1 = audit_manifest(&in_manifest, &cfg1)?;
    let res4 = audit_manifest(&in_manifest, &cfg4)?;

    // Exact determinism between 1 thread and 4 threads.
    assert_eq!(res1.kept_entries, res4.kept_entries);
    assert_eq!(res1.report.drops, res4.report.drops);
    assert_eq!(res1.report.total_kept, 2);
    assert_eq!(res1.report.total_dropped, 8);
    assert_eq!(res1.report.drops.missing_or_unsafe, 1);
    assert_eq!(res1.report.drops.corrupt_audio, 1);
    assert_eq!(res1.report.drops.bad_duration, 1);
    assert_eq!(res1.report.drops.eval_leak, 1);
    assert_eq!(res1.report.drops.duplicate_text, 1);
    assert_eq!(res1.report.drops.duplicate_audio, 1);
    assert_eq!(res1.report.drops.silent_or_clipped, 2);

    let kept_ids: Vec<&str> = res1.kept_entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(kept_ids, vec!["01_good_a", "10_good_b_unique"]);

    // Verify atomic JSONL output files are byte-identical.
    assert_eq!(fs::read(&out_t1)?, fs::read(&out_t4)?);
    assert_eq!(read_manifest_jsonl(&out_t4)?, res4.kept_entries);

    Ok(())
}

fn create_stereo_call_wav(
    calls_dir: &Path,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    fs::create_dir_all(calls_dir)?;
    let sr = 16_000_u32;
    let total_samples = 64_000_usize; // 4.0 s
    let mut left = vec![0.0_f32; total_samples];
    let mut right = vec![0.0_f32; total_samples];

    // Left channel speaks at [0.5s, 1.5s]; right channel speaks at [2.0s, 3.2s].
    let left_speech = sine_wave(sr, 1.0, 0.45, 340.0);
    left[8_000..8_000 + left_speech.len()].copy_from_slice(&left_speech);

    let right_speech = sine_wave(sr, 1.2, 0.45, 480.0);
    right[32_000..32_000 + right_speech.len()].copy_from_slice(&right_speech);

    let stereo_wav = calls_dir.join("call_001.wav");
    write_pcm16_stereo_wav(&stereo_wav, sr, &left, &right)?;
    Ok(stereo_wav)
}

#[test]
fn stereo_vad_split_and_audit_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let calls_dir = tmp.path().join("calls");
    let _stereo_wav = create_stereo_call_wav(&calls_dir)?;

    let seg_dir = tmp.path().join("segments");
    let seg_manifest = tmp.path().join("segments.jsonl");

    let cfg = VadSplitConfig {
        vad: VadConfig::default(),
        dataset: Some("calls_kz".to_string()),
        language: Some("kk-ru".to_string()),
        split: Some("unlabeled".to_string()),
        threads: Some(2),
    };
    let split_report = split_recordings_to_manifest(&calls_dir, &seg_dir, &seg_manifest, &cfg)?;
    assert_eq!(split_report.input_files, 1);
    assert_eq!(split_report.segments_written, 2);

    let entries = read_manifest_jsonl(&seg_manifest)?;
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0].extra.get("channel").and_then(Value::as_str),
        Some("left_ch0")
    );
    assert_eq!(
        entries[1].extra.get("channel").and_then(Value::as_str),
        Some("right_ch1")
    );
    // Standalone sliced WAVs start at 0.0 internally (`audio_offset_s == None`),
    // while `parent_start_s` / `parent_end_s` preserve source offsets in `extra`.
    for entry in &entries {
        assert!(entry.audio_offset_s.is_none());
        assert!(
            entry
                .extra
                .get("parent_start_s")
                .and_then(Value::as_f64)
                .is_some_and(|s| s > 0.0)
        );
    }

    // Every exported segment must pass safe-path + WAV inspection via audit.
    let mut audit_cfg = AuditConfig::new(&seg_dir);
    audit_cfg.decode_samples = true;
    audit_cfg.threads = Some(2);
    let audited = audit_manifest(&seg_manifest, &audit_cfg)?;
    assert_eq!(audited.report.total_kept, 2);
    assert_eq!(audited.report.total_dropped, 0);

    let stats = compute_corpus_stats_from_file(&seg_manifest, 2)?;
    assert_eq!(stats.total_utterances, 2);
    assert!(stats.total_hours > 0.0);

    Ok(())
}

#[test]
fn cli_subcommands_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let stereo_wav = create_stereo_call_wav(&tmp.path().join("calls"))?;
    let seg_dir = tmp.path().join("cli_segments");
    let seg_manifest = tmp.path().join("cli_segments.jsonl");
    let bin = env!("CARGO_BIN_EXE_quraq-dataprep");

    let vad_out = Command::new(bin)
        .args([
            "vad-split",
            "--input",
            &stereo_wav.display().to_string(),
            "--out-dir",
            &seg_dir.display().to_string(),
            "--out-manifest",
            &seg_manifest.display().to_string(),
            "--energy-threshold-db",
            "-30.0",
            "--threads",
            "2",
        ])
        .output()?;
    assert!(
        vad_out.status.success(),
        "CLI vad-split failed: {vad_out:?}"
    );
    let vad_json: Value = serde_json::from_slice(&vad_out.stdout)?;
    assert_eq!(vad_json["segments_written"], 2);

    let audit_out = Command::new(bin)
        .args([
            "audit",
            "--manifest",
            &seg_manifest.display().to_string(),
            "--audio-root",
            &seg_dir.display().to_string(),
            "--decode-samples",
            "--threads",
            "2",
        ])
        .output()?;
    assert!(
        audit_out.status.success(),
        "CLI audit failed: {audit_out:?}"
    );
    let audit_json: Value = serde_json::from_slice(&audit_out.stdout)?;
    assert_eq!(audit_json["total_kept"], 2);

    let stats_out = Command::new(bin)
        .args([
            "stats",
            "--manifest",
            &seg_manifest.display().to_string(),
            "--batch-size",
            "2",
        ])
        .output()?;
    assert!(
        stats_out.status.success(),
        "CLI stats failed: {stats_out:?}"
    );
    let stats_json: Value = serde_json::from_slice(&stats_out.stdout)?;
    assert_eq!(stats_json["total_utterances"], 2);

    let bench_out = Command::new(bin)
        .args([
            "bench",
            "--num-files",
            "16",
            "--duration-s",
            "0.2",
            "--threads",
            "2",
        ])
        .output()?;
    assert!(
        bench_out.status.success(),
        "CLI bench failed: {bench_out:?}"
    );
    let bench_json: Value = serde_json::from_slice(&bench_out.stdout)?;
    assert_eq!(bench_json["num_files"], 16);

    Ok(())
}

#[test]
fn edge_cases_zero_frames_inf_float_sample_rate_and_mono_downmix()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    // 1. Zero-frame WAV rejected.
    let zero_wav = tmp.path().join("empty.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let w = hound::WavWriter::create(&zero_wav, spec)?;
        w.finalize()?;
    }
    assert!(inspect_audio_file(&zero_wav, false, false).is_err());

    // 2. +Inf float WAV rejected.
    let inf_wav = tmp.path().join("inf.wav");
    {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(&inf_wav, spec)?;
        w.write_sample(0.1_f32)?;
        w.write_sample(f32::INFINITY)?;
        w.finalize()?;
    }
    assert!(inspect_audio_file(&inf_wav, false, true).is_err());

    // 3. Stereo downmix (`split_stereo = false`) preserves 22050 Hz sample rate.
    let sr = 22_050_u32;
    let total = (sr as usize) * 3;
    let mut left = vec![0.0_f32; total];
    let right = vec![0.0_f32; total];
    let burst = sine_wave(sr, 1.0, 0.5, 400.0);
    left[sr as usize..(sr as usize) + burst.len()].copy_from_slice(&burst);
    let stereo_22k = tmp.path().join("stereo_22k.wav");
    write_pcm16_stereo_wav(&stereo_22k, sr, &left, &right)?;

    let out_dir = tmp.path().join("mono_segs");
    let out_manifest = tmp.path().join("mono_segs.jsonl");
    let cfg = VadSplitConfig {
        vad: VadConfig {
            split_stereo: false,
            ..VadConfig::default()
        },
        ..VadSplitConfig::default()
    };
    let report = split_recordings_to_manifest(&stereo_22k, &out_dir, &out_manifest, &cfg)?;
    assert_eq!(report.segments_written, 1);

    let entries = read_manifest_jsonl(&out_manifest)?;
    assert_eq!(entries[0].sample_rate_hz, 22_050);
    assert_eq!(
        entries[0].extra.get("channel").and_then(Value::as_str),
        Some("mono")
    );

    // 4. Audit required_sample_rate_hz drops 22050 Hz when 16000 Hz is required.
    let mut audit_cfg = AuditConfig::new(&out_dir);
    audit_cfg.required_sample_rate_hz = Some(16_000);
    let audited = audit_manifest(&out_manifest, &audit_cfg)?;
    assert_eq!(audited.report.total_kept, 0);
    assert_eq!(audited.report.drops.bad_sample_rate, 1);

    // 5. VadConfig rejects max_segment_s > 25.0.
    let bad_vad = VadConfig {
        max_segment_s: 26.0,
        ..VadConfig::default()
    };
    assert!(bad_vad.validate().is_err());

    Ok(())
}

/// Build a 16-bit mono FLAC buffer with configurable declared `total_samples` and optional single 4096-sample frame.
fn build_custom_flac(declared_total_samples: u64, include_one_4096_frame: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    out.push(0x80);
    out.extend_from_slice(&[0x00, 0x00, 0x22]);
    out.extend_from_slice(&4096_u16.to_be_bytes());
    out.extend_from_slice(&4096_u16.to_be_bytes());
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    let sr: u64 = 16_000;
    let bps_m1: u64 = 15;
    let total_masked = declared_total_samples & 0x0F_FFFF_FFFF;
    let packed: u64 = (sr << 44) | (bps_m1 << 36) | total_masked;
    out.extend_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&[0_u8; 16]);

    if include_one_4096_frame {
        let mut frame = Vec::new();
        frame.extend_from_slice(&[0xFF, 0xF8, 0xC0, 0x08, 0x00]);
        let hdr_crc = flac_crc8(&frame);
        frame.push(hdr_crc);
        frame.push(0x00);
        frame.extend_from_slice(&8_192_i16.to_be_bytes());
        let footer_crc = flac_crc16(&frame);
        frame.extend_from_slice(&footer_crc.to_be_bytes());
        out.extend_from_slice(&frame);
    }

    out
}

#[test]
fn flac_hardening_oom_cap_header_only_and_truncated() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    // Crafted FLAC declaring 36-bit max total_samples (0x0F_FFFF_FFFF) must fail cleanly without OOM.
    let huge_flac = tmp.path().join("huge_header.flac");
    fs::write(&huge_flac, build_custom_flac(0x0F_FFFF_FFFF, false))?;
    assert!(matches!(
        decode_audio_file(&huge_flac),
        Err(DataPrepError::CorruptAudio { .. })
    ));
    assert!(matches!(
        inspect_audio_file(&huge_flac, false, false),
        Err(DataPrepError::CorruptAudio { .. })
    ));

    // Header-only FLAC (declares 4096 samples, contains 0 audio blocks).
    let header_only_flac = tmp.path().join("header_only.flac");
    fs::write(&header_only_flac, build_custom_flac(4096, false))?;
    assert!(matches!(
        inspect_audio_file(&header_only_flac, false, false),
        Err(DataPrepError::CorruptAudio { .. })
    ));
    assert!(matches!(
        inspect_audio_file(&header_only_flac, false, true),
        Err(DataPrepError::CorruptAudio { .. })
    ));
    assert!(matches!(
        decode_audio_file(&header_only_flac),
        Err(DataPrepError::CorruptAudio { .. })
    ));

    // Frame-boundary-truncated FLAC (declares 8192 samples, only 4096 samples present).
    let truncated_flac = tmp.path().join("truncated_frame.flac");
    fs::write(&truncated_flac, build_custom_flac(8192, true))?;
    assert!(matches!(
        inspect_audio_file(&truncated_flac, false, true),
        Err(DataPrepError::CorruptAudio { .. })
    ));
    assert!(matches!(
        decode_audio_file(&truncated_flac),
        Err(DataPrepError::CorruptAudio { .. })
    ));

    Ok(())
}

#[test]
fn audit_drops_bad_manifest_duration_and_negative_offset_and_missing_root()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let audio_root = tmp.path().join("audio");
    fs::create_dir_all(&audio_root)?;
    write_pcm16_mono_wav(
        &audio_root.join("ok.wav"),
        16_000,
        &sine_wave(16_000, 1.0, 0.4, 300.0),
    )?;

    let mut neg_dur = make_entry("neg_dur", "ok.wav", -1.5, "bad negative", "kk", "ds");
    neg_dur.audio_offset_s = Some(0.0);

    // Zero duration with positive sub-clip offset must be dropped.
    let mut zero_subclip = make_entry(
        "zero_subclip",
        "ok.wav",
        0.0,
        "bad zero subclip",
        "kk",
        "ds",
    );
    zero_subclip.audio_offset_s = Some(0.2);

    // Zero duration with 0.0 offset falls back to the actual WAV duration (1.0 s) and is kept.
    let mut zero_full_fallback =
        make_entry("zero_full", "ok.wav", 0.0, "full fallback", "kk", "ds");
    zero_full_fallback.audio_offset_s = Some(0.0);

    let mut neg_off = make_entry("neg_off", "ok.wav", 1.0, "bad offset", "kk", "ds");
    neg_off.audio_offset_s = Some(-0.25);

    let valid = make_entry("good", "ok.wav", 1.0, "valid row", "kk", "ds");

    let mut cfg = AuditConfig::new(&audio_root);
    cfg.threads = Some(2);
    let outcome = audit_entries(
        vec![neg_dur, zero_subclip, zero_full_fallback, neg_off, valid],
        &cfg,
    )?;
    assert_eq!(outcome.report.total_kept, 2);
    assert_eq!(outcome.report.drops.bad_duration, 3);
    assert_eq!(outcome.kept_entries[0].id, "zero_full");
    assert!((outcome.kept_entries[0].duration_s - 1.0).abs() < 1e-6);
    assert_eq!(outcome.kept_entries[1].id, "good");

    // Missing audio_root fails fast with I/O error instead of silently running the full pass.
    let missing_cfg = AuditConfig::new(tmp.path().join("nonexistent_root"));
    assert!(matches!(
        audit_entries(Vec::new(), &missing_cfg),
        Err(DataPrepError::Io { .. })
    ));

    Ok(())
}

#[test]
fn audit_subclips_long_parent_hours_dedup_and_absolute_path()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let audio_root = tmp.path().join("audio");
    fs::create_dir_all(&audio_root)?;

    // Parent recording is 35.0 s (> max_duration_s = 30.0).
    let sr = 8_000_u32;
    let long_wav = audio_root.join("long_call.wav");
    write_pcm16_mono_wav(&long_wav, sr, &sine_wave(sr, 35.0, 0.35, 320.0))?;

    let mut clip1 = make_entry(
        "clip1",
        "long_call.wav",
        10.0,
        "first segment",
        "kk",
        "calls",
    );
    clip1.audio_offset_s = Some(0.0);

    // Absolute path strictly inside audio_root must also be accepted.
    let mut clip2 = make_entry(
        "clip2",
        &long_wav.display().to_string(),
        12.0,
        "second segment",
        "kk",
        "calls",
    );
    clip2.audio_offset_s = Some(15.0);

    // Exact duplicate span of clip1 must be dropped as DuplicateAudio.
    let mut clip1_dup = make_entry(
        "clip1_dup",
        "long_call.wav",
        10.0,
        "dup span",
        "kk",
        "calls",
    );
    clip1_dup.audio_offset_s = Some(0.0);

    // Exceeds parent duration beyond 50 ms tolerance (30.0 + 6.0 = 36.0 > 35.05).
    let mut clip_oob = make_entry(
        "clip_oob",
        "long_call.wav",
        6.0,
        "out of bounds",
        "kk",
        "calls",
    );
    clip_oob.audio_offset_s = Some(30.0);

    let mut cfg = AuditConfig::new(&audio_root);
    cfg.min_duration_s = 0.2;
    cfg.max_duration_s = 30.0;
    cfg.dedup_audio = true;
    cfg.threads = Some(2);

    let outcome = audit_entries(vec![clip1, clip2, clip1_dup, clip_oob], &cfg)?;
    assert_eq!(outcome.report.total_kept, 2);
    assert_eq!(outcome.report.drops.duplicate_audio, 1);
    assert_eq!(outcome.report.drops.bad_duration, 1);
    let kept_ids: Vec<&str> = outcome.kept_entries.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(kept_ids, vec!["clip1", "clip2"]);

    // Hours must sum sub-clip durations (10.0 + 12.0 = 22.0 s), NOT parent file duration (70.0 s).
    let expected_hours = 22.0 / 3600.0;
    assert!(
        (outcome.report.total_hours - expected_hours).abs() < 1e-5,
        "expected total_hours ~= {expected_hours}, got {}",
        outcome.report.total_hours
    );

    Ok(())
}

#[cfg(windows)]
#[test]
fn windows_ntfs_junction_out_dir_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let calls_dir = tmp.path().join("calls");
    let stereo_wav = create_stereo_call_wav(&calls_dir)?;
    let real_target = tmp.path().join("real_target");
    fs::create_dir_all(&real_target)?;
    let junction_dir = tmp.path().join("junction_out");

    let status = Command::new("cmd")
        .args([
            "/C",
            "mklink",
            "/J",
            &junction_dir.display().to_string(),
            &real_target.display().to_string(),
        ])
        .output()?;
    if status.status.success() {
        let out_manifest = tmp.path().join("segs.jsonl");
        let res = split_recordings_to_manifest(
            &stereo_wav,
            &junction_dir,
            &out_manifest,
            &VadSplitConfig::default(),
        );
        assert!(
            matches!(res, Err(DataPrepError::UnsafePath { .. })),
            "expected UnsafePath for NTFS junction out_dir, got {res:?}"
        );
    }

    Ok(())
}
