//! Quraq text engine CLI binary (`quraq-text`).
//!
//! Subcommands:
//! - `align --stdin-json`: optimal Levenshtein alignment for one JSON pair.
//! - `align-batch --stdin-jsonl [--summary-only]`: streaming JSONL batch alignment / WER summary.
//! - `ctc-decode --stdin-json [...]`: CTC prefix beam search with optional hotword boosting.
//! - `ctc-timestamps --stdin-json [...]`: fast greedy CTC decoding with exact word timestamps.
//! - `hotwords --config <path> (--text <str> | --stdin-jsonl)`: agglutinative hotword rewriting.
//! - `filter-loop --stdin-jsonl [--drop-loops]`: repetition-loop tagging/filtering & dedup keys.
//! - `bench --pairs <N> --tokens <M>`: throughput micro-benchmark for alignment & hotwords.

use std::fs::File;
use std::hint::black_box;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use quraq_text::alignment::{
    DEFAULT_MAX_DP_CELLS, DEFAULT_MAX_TOKENS, align_sequences, edit_distance,
};
use quraq_text::ctc::{
    CtcBeamConfig, DEFAULT_BEAM_WIDTH, DEFAULT_FRAME_DURATION_S, DEFAULT_TOP_K_PER_FRAME,
    ctc_greedy_with_timestamps, ctc_prefix_beam_search,
};
use quraq_text::error::TextError;
use quraq_text::hotwords::{HotwordEntry, HotwordMatch, HotwordTrie};
use quraq_text::hygiene::{detect_repetition_loop, is_clean_punctuated_text, text_dedup_key};

/// Maximum bytes accepted from stdin or a hotword config file (16 MiB).
const MAX_STDIN_BYTES: usize = 16 * 1024 * 1024;
const MAX_BENCH_PAIRS: usize = 100_000;
const MAX_BENCH_TOKENS: usize = 2_000;
const DEFAULT_CLI_HOTWORD_WEIGHT: f64 = 1.5;

#[derive(Debug, Parser)]
#[command(
    name = "quraq-text",
    version,
    about = "Quraq trilingual Levenshtein alignment, agglutinative hotword trie, and hygiene CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Compute optimal Levenshtein alignment from a JSON request on stdin.
    Align {
        /// Read JSON `{"ref": [...], "hyp": [...], "max_tokens": ..., "max_dp_cells": ...}` from stdin.
        #[arg(long)]
        stdin_json: bool,
    },

    /// Stream JSONL alignment pairs from stdin and emit per-pair JSONL or an aggregate WER summary.
    AlignBatch {
        /// Read newline-delimited JSON pairs from stdin.
        #[arg(long)]
        stdin_jsonl: bool,
        /// Emit a single aggregate summary JSON object instead of per-pair `AlignmentResult` lines.
        #[arg(long)]
        summary_only: bool,
    },

    /// Canonicalize text or JSONL transcripts using an agglutinative hotword Trie.
    Hotwords {
        /// Path to a JSON hotword configuration file (array of entries or `{entries, extra_suffixes}`).
        #[arg(long)]
        config: PathBuf,
        /// Single text string to canonicalize.
        #[arg(long, conflicts_with = "stdin_jsonl")]
        text: Option<String>,
        /// Read newline-delimited JSON objects with a `"text"` field from stdin.
        #[arg(long, conflicts_with = "text")]
        stdin_jsonl: bool,
    },

    /// Tag or filter autoregressive repetition loops on JSONL transcripts from stdin.
    FilterLoop {
        /// Read newline-delimited JSON objects with a `"text"` field from stdin.
        #[arg(long)]
        stdin_jsonl: bool,
        /// Drop records detected as repetition loops instead of emitting them tagged.
        #[arg(long)]
        drop_loops: bool,
    },

    /// Benchmark Levenshtein alignment and agglutinative hotword lookup throughput.
    Bench {
        /// Number of synthetic sequence pairs to evaluate.
        #[arg(long, default_value_t = 1_000)]
        pairs: usize,
        /// Number of tokens per synthetic sequence.
        #[arg(long, default_value_t = 64)]
        tokens: usize,
    },

    /// Decode CTC logits or log-probabilities using prefix beam search and optional hotwords.
    CtcDecode {
        /// Read JSON `{"logits": [[...]], "vocab": [...], "blank_id": N, ...}` from stdin.
        #[arg(long)]
        stdin_json: bool,
        /// Beam width (1..=64; overrides JSON `beam_width`, default 8).
        #[arg(long)]
        beam_width: Option<usize>,
        /// Per-frame non-blank top-k expansion limit (overrides JSON `top_k`, default 16).
        #[arg(long)]
        top_k: Option<usize>,
        /// Acoustic frame duration in seconds (overrides JSON `frame_duration_s`, default 0.08).
        #[arg(long)]
        frame_duration_s: Option<f64>,
        /// Treat input matrix rows as log-probabilities instead of raw logits.
        #[arg(long)]
        is_log_probs: bool,
        /// Optional path to a JSON hotword configuration file.
        #[arg(long)]
        hotwords: Option<PathBuf>,
        /// Multiplicative hotword boost weight (default 1.5 when hotwords are provided, else 0.0).
        #[arg(long)]
        hotword_weight: Option<f64>,
    },

    /// Fast greedy CTC decoding with exact frame-to-word timestamps from JSON on stdin.
    CtcTimestamps {
        /// Read JSON `{"logits": [[...]], "vocab": [...], "blank_id": N, ...}` from stdin.
        #[arg(long)]
        stdin_json: bool,
        /// Acoustic frame duration in seconds (overrides JSON `frame_duration_s`, default 0.08).
        #[arg(long)]
        frame_duration_s: Option<f64>,
        /// Treat input matrix rows as log-probabilities instead of raw logits.
        #[arg(long)]
        is_log_probs: bool,
    },
}

const fn default_max_tokens() -> usize {
    DEFAULT_MAX_TOKENS
}

const fn default_max_dp_cells() -> usize {
    DEFAULT_MAX_DP_CELLS
}

#[derive(Debug, Deserialize)]
struct AlignRequest {
    #[serde(rename = "ref")]
    reference: Vec<String>,
    hyp: Vec<String>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_max_dp_cells")]
    max_dp_cells: usize,
}

#[derive(Debug, Serialize)]
struct BatchAlignSummary {
    total_pairs: usize,
    total_hits: usize,
    total_substitutions: usize,
    total_deletions: usize,
    total_insertions: usize,
    total_ref_len: usize,
    total_hyp_len: usize,
    wer: f64,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HotwordConfig {
    List(Vec<HotwordEntry>),
    Object {
        entries: Vec<HotwordEntry>,
        #[serde(default)]
        extra_suffixes: Vec<String>,
    },
}

#[derive(Debug, Deserialize)]
struct CtcDecodeRequest {
    #[serde(alias = "log_probs")]
    logits: Vec<Vec<f64>>,
    vocab: Vec<String>,
    blank_id: usize,
    #[serde(default)]
    beam_width: Option<usize>,
    #[serde(default, alias = "top_k")]
    top_k_per_frame: Option<usize>,
    #[serde(default)]
    frame_duration_s: Option<f64>,
    #[serde(default)]
    is_log_probs: Option<bool>,
    #[serde(default)]
    hotwords: Option<HotwordConfig>,
    #[serde(default)]
    hotword_weight: Option<f64>,
}

struct CtcDecodeCliArgs {
    stdin_json: bool,
    beam_width: Option<usize>,
    top_k: Option<usize>,
    frame_duration_s: Option<f64>,
    is_log_probs: bool,
    hotwords: Option<PathBuf>,
    hotword_weight: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct TextRecordIn {
    #[serde(default)]
    id: Option<Value>,
    text: String,
    #[serde(default)]
    duration_s: Option<f64>,
}

#[derive(Debug, Serialize)]
struct HotwordRecordOut {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    original_text: String,
    text: String,
    matches: Vec<HotwordMatch>,
}

#[derive(Debug, Serialize)]
struct FilterLoopRecordOut {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    text: String,
    is_repetition_loop: bool,
    dedup_key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    is_clean_punctuated: Option<bool>,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    pairs: usize,
    tokens: usize,
    alignment_elapsed_ms: f64,
    alignment_ops_per_sec: f64,
    edit_distance_elapsed_ms: f64,
    edit_distance_ops_per_sec: f64,
    hotword_lookups: usize,
    hotword_elapsed_ms: f64,
    hotword_lookups_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct CliErrorOutput<'a> {
    error: &'a str,
    code: &'a str,
}

fn read_bounded<R: Read>(reader: R, max_bytes: usize) -> Result<String, TextError> {
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buf = Vec::new();
    reader.take(limit).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(TextError::InputTooLarge { max_bytes });
    }
    String::from_utf8(buf).map_err(|e| TextError::InvalidParameter {
        name: "input",
        detail: format!("invalid UTF-8 input: {e}"),
    })
}

fn read_bounded_lines<R: Read, F>(
    reader: R,
    max_bytes: usize,
    mut on_line: F,
) -> Result<(), TextError>
where
    F: FnMut(&str) -> Result<(), TextError>,
{
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buf_reader = BufReader::new(reader.take(limit));
    let mut total_bytes = 0usize;
    let mut byte_buf = Vec::new();

    loop {
        byte_buf.clear();
        let read_n = buf_reader.read_until(b'\n', &mut byte_buf)?;
        if read_n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(read_n);
        if total_bytes > max_bytes {
            return Err(TextError::InputTooLarge { max_bytes });
        }
        let line = std::str::from_utf8(&byte_buf).map_err(|e| TextError::InvalidParameter {
            name: "input",
            detail: format!("invalid UTF-8 input: {e}"),
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        on_line(trimmed)?;
    }

    Ok(())
}

fn write_json_line<W: Write, T: Serialize>(writer: &mut W, value: &T) -> Result<(), TextError> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    Ok(())
}

fn insert_hotword_config(trie: &mut HotwordTrie, config: &HotwordConfig) -> Result<(), TextError> {
    match config {
        HotwordConfig::List(entries) => {
            for entry in entries {
                trie.insert(entry)?;
            }
        }
        HotwordConfig::Object {
            entries,
            extra_suffixes,
        } => {
            for suffix in extra_suffixes {
                trie.add_suffix(suffix)?;
            }
            for entry in entries {
                trie.insert(entry)?;
            }
        }
    }
    Ok(())
}

fn load_hotword_trie(path: &Path) -> Result<HotwordTrie, TextError> {
    let meta = std::fs::symlink_metadata(path)?;
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        return Err(TextError::InvalidParameter {
            name: "hotwords",
            detail: format!(
                "hotword config path must not be a symlink: {}",
                path.display()
            ),
        });
    }
    if !file_type.is_file() {
        return Err(TextError::InvalidParameter {
            name: "hotwords",
            detail: format!(
                "hotword config path must be a regular file: {}",
                path.display()
            ),
        });
    }
    let file = File::open(path)?;
    let raw = read_bounded(file, MAX_STDIN_BYTES)?;
    let config: HotwordConfig = serde_json::from_str(&raw)?;
    let mut trie = HotwordTrie::new();
    insert_hotword_config(&mut trie, &config)?;
    Ok(trie)
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

fn cmd_align(stdin_json: bool) -> Result<(), TextError> {
    if !stdin_json {
        return Err(TextError::InvalidParameter {
            name: "stdin_json",
            detail: "pass --stdin-json to read alignment input from stdin".to_owned(),
        });
    }
    let raw = read_bounded(io::stdin().lock(), MAX_STDIN_BYTES)?;
    let req: AlignRequest = serde_json::from_str(&raw)?;
    let result = align_sequences(&req.reference, &req.hyp, req.max_tokens, req.max_dp_cells)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    write_json_line(&mut out, &result)?;
    out.flush()?;
    Ok(())
}

fn cmd_align_batch(stdin_jsonl: bool, summary_only: bool) -> Result<(), TextError> {
    if !stdin_jsonl {
        return Err(TextError::InvalidParameter {
            name: "stdin_jsonl",
            detail: "pass --stdin-jsonl to stream JSONL alignment pairs from stdin".to_owned(),
        });
    }

    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut total_pairs = 0usize;
    let mut total_hits = 0usize;
    let mut total_substitutions = 0usize;
    let mut total_deletions = 0usize;
    let mut total_insertions = 0usize;
    let mut total_ref_len = 0usize;
    let mut total_hyp_len = 0usize;

    read_bounded_lines(io::stdin().lock(), MAX_STDIN_BYTES, |line| {
        let req: AlignRequest = serde_json::from_str(line)?;
        let res = align_sequences(&req.reference, &req.hyp, req.max_tokens, req.max_dp_cells)?;
        total_pairs = total_pairs.saturating_add(1);
        total_hits = total_hits.saturating_add(res.hits);
        total_substitutions = total_substitutions.saturating_add(res.substitutions);
        total_deletions = total_deletions.saturating_add(res.deletions);
        total_insertions = total_insertions.saturating_add(res.insertions);
        total_ref_len = total_ref_len.saturating_add(res.ref_len);
        total_hyp_len = total_hyp_len.saturating_add(res.hyp_len);

        if !summary_only {
            write_json_line(&mut out, &res)?;
        }
        Ok(())
    })?;

    if summary_only {
        let total_edits = total_substitutions
            .saturating_add(total_deletions)
            .saturating_add(total_insertions);
        let wer = if total_ref_len == 0 {
            if total_hyp_len == 0 { 0.0 } else { 1.0 }
        } else {
            usize_to_f64(total_edits) / usize_to_f64(total_ref_len)
        };
        let summary = BatchAlignSummary {
            total_pairs,
            total_hits,
            total_substitutions,
            total_deletions,
            total_insertions,
            total_ref_len,
            total_hyp_len,
            wer,
        };
        write_json_line(&mut out, &summary)?;
    }

    out.flush()?;
    Ok(())
}

fn cmd_hotwords(config: &Path, text: Option<&str>, stdin_jsonl: bool) -> Result<(), TextError> {
    if text.is_none() && !stdin_jsonl {
        return Err(TextError::InvalidParameter {
            name: "text",
            detail: "pass either --text <str> or --stdin-jsonl".to_owned(),
        });
    }

    let trie = load_hotword_trie(config)?;
    let mut out = io::BufWriter::new(io::stdout().lock());

    if let Some(input_text) = text {
        let report = trie.canonicalize_text(input_text);
        write_json_line(&mut out, &report)?;
    } else {
        read_bounded_lines(io::stdin().lock(), MAX_STDIN_BYTES, |line| {
            let rec: TextRecordIn = serde_json::from_str(line)?;
            let report = trie.canonicalize_text(&rec.text);
            let out_rec = HotwordRecordOut {
                id: rec.id,
                original_text: rec.text,
                text: report.text,
                matches: report.matches,
            };
            write_json_line(&mut out, &out_rec)
        })?;
    }

    out.flush()?;
    Ok(())
}

fn cmd_filter_loop(stdin_jsonl: bool, drop_loops: bool) -> Result<(), TextError> {
    if !stdin_jsonl {
        return Err(TextError::InvalidParameter {
            name: "stdin_jsonl",
            detail: "pass --stdin-jsonl to stream JSONL transcripts from stdin".to_owned(),
        });
    }

    let mut out = io::BufWriter::new(io::stdout().lock());
    read_bounded_lines(io::stdin().lock(), MAX_STDIN_BYTES, |line| {
        let rec: TextRecordIn = serde_json::from_str(line)?;
        let is_loop = detect_repetition_loop(&rec.text);
        if drop_loops && is_loop {
            return Ok(());
        }
        let is_clean = rec
            .duration_s
            .map(|dur| is_clean_punctuated_text(&rec.text, dur));
        let out_rec = FilterLoopRecordOut {
            id: rec.id,
            dedup_key: text_dedup_key(&rec.text),
            text: rec.text,
            is_repetition_loop: is_loop,
            is_clean_punctuated: is_clean,
        };
        write_json_line(&mut out, &out_rec)
    })?;
    out.flush()?;
    Ok(())
}

fn build_bench_trie() -> Result<HotwordTrie, TextError> {
    let mut trie = HotwordTrie::new();
    let seed_entries = [
        ("Kubernetes", vec!["кубернетис", "кубер"], true),
        ("Kaspi", vec!["каспи"], true),
        ("API", vec!["эйпиай", "апи"], true),
        ("ИИН", vec![], true),
        ("Астана", vec![], false),
        ("SLA", vec!["сла", "эсэлэй"], true),
    ];
    for (canon, aliases, hyphenate) in seed_entries {
        trie.insert(&HotwordEntry {
            canonical: canon.to_owned(),
            aliases: aliases.into_iter().map(str::to_owned).collect(),
            boost: 4.0,
            hyphenate_suffix: hyphenate,
        })?;
    }
    Ok(trie)
}

fn cmd_bench(pairs: usize, tokens: usize) -> Result<(), TextError> {
    if pairs == 0 || pairs > MAX_BENCH_PAIRS {
        return Err(TextError::InvalidParameter {
            name: "pairs",
            detail: format!("pairs must be in 1..={MAX_BENCH_PAIRS}, got {pairs}"),
        });
    }
    if tokens == 0 || tokens > MAX_BENCH_TOKENS {
        return Err(TextError::InvalidParameter {
            name: "tokens",
            detail: format!("tokens must be in 1..={MAX_BENCH_TOKENS}, got {tokens}"),
        });
    }

    let ref_seq: Vec<String> = (0..tokens).map(|i| format!("сөз_{i}")).collect();
    let hyp_seq: Vec<String> = (0..tokens)
        .map(|i| {
            if i % 7 == 0 {
                format!("қате_{i}")
            } else {
                format!("сөз_{i}")
            }
        })
        .collect();

    let t_align = Instant::now();
    let mut align_acc = 0usize;
    for _ in 0..pairs {
        let res = align_sequences(
            black_box(&ref_seq),
            black_box(&hyp_seq),
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?;
        align_acc = align_acc.wrapping_add(res.distance());
    }
    black_box(align_acc);
    let align_secs = t_align.elapsed().as_secs_f64().max(1e-9);

    let t_ed = Instant::now();
    let mut ed_acc = 0usize;
    for _ in 0..pairs {
        let dist = edit_distance(
            black_box(&ref_seq),
            black_box(&hyp_seq),
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?;
        ed_acc = ed_acc.wrapping_add(dist);
    }
    black_box(ed_acc);
    let ed_secs = t_ed.elapsed().as_secs_f64().max(1e-9);

    let trie = build_bench_trie()?;
    let probe_tokens = [
        "кубернетисте",
        "Kaspi-ден",
        "ИИН-ді",
        "Астанада",
        "слала",
        "сәлем",
        "API-дан",
        "Kubernetes-тің",
    ];
    let hotword_lookups = pairs.saturating_mul(probe_tokens.len());

    let t_hw = Instant::now();
    let mut hw_hits = 0usize;
    for _ in 0..pairs {
        for tok in probe_tokens {
            if trie.match_token(black_box(tok)).is_some() {
                hw_hits += 1;
            }
        }
    }
    black_box(hw_hits);
    let hw_secs = t_hw.elapsed().as_secs_f64().max(1e-9);

    let report = BenchReport {
        pairs,
        tokens,
        alignment_elapsed_ms: align_secs * 1_000.0,
        alignment_ops_per_sec: usize_to_f64(pairs) / align_secs,
        edit_distance_elapsed_ms: ed_secs * 1_000.0,
        edit_distance_ops_per_sec: usize_to_f64(pairs) / ed_secs,
        hotword_lookups,
        hotword_elapsed_ms: hw_secs * 1_000.0,
        hotword_lookups_per_sec: usize_to_f64(hotword_lookups) / hw_secs,
    };

    let mut out = io::BufWriter::new(io::stdout().lock());
    write_json_line(&mut out, &report)?;
    out.flush()?;
    Ok(())
}

fn cmd_ctc_decode(args: &CtcDecodeCliArgs) -> Result<(), TextError> {
    if !args.stdin_json {
        return Err(TextError::InvalidParameter {
            name: "stdin_json",
            detail: "pass --stdin-json to read CTC decode input from stdin".to_owned(),
        });
    }

    let raw = read_bounded(io::stdin().lock(), MAX_STDIN_BYTES)?;
    let req: CtcDecodeRequest = serde_json::from_str(&raw)?;

    let mut trie = match args.hotwords.as_deref() {
        Some(path) => Some(load_hotword_trie(path)?),
        None => None,
    };
    if let Some(inline_hw) = req.hotwords.as_ref() {
        let target = trie.get_or_insert_with(HotwordTrie::new);
        insert_hotword_config(target, inline_hw)?;
    }

    let resolved_hw_weight =
        args.hotword_weight
            .or(req.hotword_weight)
            .unwrap_or(if trie.is_some() {
                DEFAULT_CLI_HOTWORD_WEIGHT
            } else {
                0.0
            });
    let config = CtcBeamConfig {
        blank_id: req.blank_id,
        beam_width: args
            .beam_width
            .or(req.beam_width)
            .unwrap_or(DEFAULT_BEAM_WIDTH),
        top_k_per_frame: args
            .top_k
            .or(req.top_k_per_frame)
            .unwrap_or(DEFAULT_TOP_K_PER_FRAME),
        frame_duration_s: args
            .frame_duration_s
            .or(req.frame_duration_s)
            .unwrap_or(DEFAULT_FRAME_DURATION_S),
        hotword_weight: resolved_hw_weight,
    };
    let resolved_is_log_probs = args.is_log_probs || req.is_log_probs.unwrap_or(false);

    let result = ctc_prefix_beam_search(
        &req.logits,
        &req.vocab,
        &config,
        trie.as_ref(),
        resolved_is_log_probs,
    )?;

    let mut out = io::BufWriter::new(io::stdout().lock());
    write_json_line(&mut out, &result)?;
    out.flush()?;
    Ok(())
}

fn cmd_ctc_timestamps(
    stdin_json: bool,
    frame_duration_s: Option<f64>,
    is_log_probs: bool,
) -> Result<(), TextError> {
    if !stdin_json {
        return Err(TextError::InvalidParameter {
            name: "stdin_json",
            detail: "pass --stdin-json to read CTC decode input from stdin".to_owned(),
        });
    }

    let raw = read_bounded(io::stdin().lock(), MAX_STDIN_BYTES)?;
    let req: CtcDecodeRequest = serde_json::from_str(&raw)?;

    let resolved_frame_duration_s = frame_duration_s
        .or(req.frame_duration_s)
        .unwrap_or(DEFAULT_FRAME_DURATION_S);
    let resolved_is_log_probs = is_log_probs || req.is_log_probs.unwrap_or(false);

    let result = ctc_greedy_with_timestamps(
        &req.logits,
        &req.vocab,
        req.blank_id,
        resolved_frame_duration_s,
        resolved_is_log_probs,
    )?;

    let mut out = io::BufWriter::new(io::stdout().lock());
    write_json_line(&mut out, &result)?;
    out.flush()?;
    Ok(())
}

fn run(cli: Cli) -> Result<(), TextError> {
    match cli.command {
        Commands::Align { stdin_json } => cmd_align(stdin_json),
        Commands::AlignBatch {
            stdin_jsonl,
            summary_only,
        } => cmd_align_batch(stdin_jsonl, summary_only),
        Commands::Hotwords {
            config,
            text,
            stdin_jsonl,
        } => cmd_hotwords(&config, text.as_deref(), stdin_jsonl),
        Commands::FilterLoop {
            stdin_jsonl,
            drop_loops,
        } => cmd_filter_loop(stdin_jsonl, drop_loops),
        Commands::Bench { pairs, tokens } => cmd_bench(pairs, tokens),
        Commands::CtcDecode {
            stdin_json,
            beam_width,
            top_k,
            frame_duration_s,
            is_log_probs,
            hotwords,
            hotword_weight,
        } => cmd_ctc_decode(&CtcDecodeCliArgs {
            stdin_json,
            beam_width,
            top_k,
            frame_duration_s,
            is_log_probs,
            hotwords,
            hotword_weight,
        }),
        Commands::CtcTimestamps {
            stdin_json,
            frame_duration_s,
            is_log_probs,
        } => cmd_ctc_timestamps(stdin_json, frame_duration_s, is_log_probs),
    }
}

fn report_error(err: &TextError) {
    let msg = err.to_string();
    let payload = CliErrorOutput {
        error: &msg,
        code: err.code(),
    };
    let mut stderr = io::stderr().lock();
    if serde_json::to_writer(&mut stderr, &payload).is_ok() {
        let _ = stderr.write_all(b"\n");
    } else {
        let _ = writeln!(
            stderr,
            "{{\"error\":\"{}\",\"code\":\"{}\"}}",
            msg,
            err.code()
        );
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            report_error(&err);
            let code = u8::try_from(err.exit_code()).unwrap_or(1);
            ExitCode::from(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_bounded_lines_exact_max_bytes_succeeds() -> Result<(), TextError> {
        let input = "сәлем\nәлем\n";
        let max_bytes = input.len();
        let mut lines = Vec::new();
        read_bounded_lines(input.as_bytes(), max_bytes, |line| {
            lines.push(line.to_owned());
            Ok(())
        })?;
        assert_eq!(lines, vec!["сәлем", "әлем"]);
        Ok(())
    }

    #[test]
    fn read_bounded_lines_oversized_cut_mid_multibyte_utf8_returns_input_too_large() {
        // Each Cyrillic 'а' is 2 bytes ([0xD0, 0xB0]); 4 bytes holds "аа".
        // With max_bytes = 4, limit = 5 slices the 3rd 'а' mid-character ([0xD0]).
        let input = "ааа\n";
        let err = read_bounded_lines(input.as_bytes(), 4, |_| Ok(()));
        assert!(matches!(
            err,
            Err(TextError::InputTooLarge { max_bytes: 4 })
        ));
        if let Err(e) = err {
            assert_eq!(e.code(), "input_too_large");
            assert_eq!(e.exit_code(), 2);
        }
    }

    #[test]
    fn read_bounded_lines_invalid_utf8_within_limit_returns_invalid_parameter() {
        let invalid: &[u8] = b"\xff\xfe\n";
        let err = read_bounded_lines(invalid, 32, |_| Ok(()));
        assert!(matches!(
            err,
            Err(TextError::InvalidParameter { name: "input", .. })
        ));
        if let Err(e) = err {
            assert_eq!(e.code(), "invalid_parameter");
            assert_eq!(e.exit_code(), 2);
        }
    }
}
