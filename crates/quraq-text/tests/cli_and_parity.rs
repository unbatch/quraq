//! Integration and parity tests for `quraq-text` library APIs and CLI binary.

use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use quraq_text::{
    AlignmentResult, CanonicalizeReport, CtcBeamConfig, CtcDecodeResult, DEFAULT_MAX_DP_CELLS,
    DEFAULT_MAX_TOKENS, EditOpType, HotwordEntry, HotwordTrie, MAX_ALIASES_PER_ENTRY,
    MAX_BEAM_WIDTH, MAX_CTC_FRAMES, MAX_CTC_VOCAB, MAX_FRAME_DURATION_S, MAX_HOTWORD_WEIGHT,
    MAX_LOOP_NGRAM, MAX_STEM_CHARS, MAX_TOP_K_PER_FRAME, TextError, align_sequences,
    ctc_greedy_with_timestamps, ctc_prefix_beam_search, detect_repetition_loop,
    detect_repetition_loop_with_options, edit_distance, is_clean_punctuated_text,
    log_softmax_frame, log_sum_exp, text_dedup_key,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(name: &str, content: &str) -> Result<Self, Box<dyn Error>> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("quraq_text_test_{pid}_{seq}_{name}"));
        fs::write(&path, content)?;
        Ok(Self { path })
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn run_cli(
    args: &[&str],
    stdin_bytes: Option<&[u8]>,
) -> Result<std::process::Output, Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_quraq-text");
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    if let Some(payload) = stdin_bytes
        && let Some(mut stdin) = child.stdin.take()
    {
        let _ = stdin.write_all(payload);
    }
    let output = child.wait_with_output()?;
    Ok(output)
}

#[test]
fn alignment_python_tie_breaking_parity_on_tricky_cases() -> Result<(), Box<dyn Error>> {
    // Case 1: ["a", "b", "c"] vs ["b", "c", "d"] -> distance 2.
    // Python DP:
    //   (3,3) c vs d: diag=(2,2)+1=3, del=(2,3)+1=3, ins=(3,2)+1=2 -> insert "d"
    //   (3,2) c vs c: equal -> (2,1)
    //   (2,1) b vs b: equal -> (1,0)
    //   (1,0) a vs _: delete "a"
    // Ops: [Delete("a"), Equal("b"), Equal("c"), Insert("d")].
    let r1 = align_sequences(
        &["a", "b", "c"],
        &["b", "c", "d"],
        DEFAULT_MAX_TOKENS,
        DEFAULT_MAX_DP_CELLS,
    )?;
    assert_eq!(r1.distance(), 2);
    assert_eq!(
        r1.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
        vec![
            EditOpType::Delete,
            EditOpType::Equal,
            EditOpType::Equal,
            EditOpType::Insert,
        ]
    );
    assert_eq!(
        edit_distance(
            &["a", "b", "c"],
            &["b", "c", "d"],
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?,
        2
    );

    // Case 2: ["x", "y", "z"] vs ["y", "x", "z"] -> distance 2.
    // Python DP: equal "z" at (3,3) -> (2,2); "y" vs "x" -> diag=(1,1)+1=2, del=(1,2)+1=2, ins=(2,1)+1=2 -> sub!
    // (1,1) "x" vs "y" -> sub!
    // Ops: [Substitute("x","y"), Substitute("y","x"), Equal("z")].
    let r2 = align_sequences(
        &["x", "y", "z"],
        &["y", "x", "z"],
        DEFAULT_MAX_TOKENS,
        DEFAULT_MAX_DP_CELLS,
    )?;
    assert_eq!(r2.distance(), 2);
    assert_eq!(
        r2.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
        vec![
            EditOpType::Substitute,
            EditOpType::Substitute,
            EditOpType::Equal,
        ]
    );
    assert_eq!(r2.ops[0].ref_idx, Some(0));
    assert_eq!(r2.ops[0].hyp_idx, Some(0));
    assert_eq!(r2.ops[2].ref_token.as_deref(), Some("z"));

    // Case 3: ["a", "a", "b"] vs ["a", "b", "b"] -> distance 2.
    // Python DP:
    //   (3,3) b==b -> Equal -> (2,2)
    //   (2,2) a vs b -> diag=(1,1)+1=1, del=(1,2)+1=2, ins=(2,1)+1=2 -> Sub -> (1,1)
    //   (1,1) a==a -> Equal -> (0,0)
    // Total distance 1! [Equal("a"), Substitute("a","b"), Equal("b")].
    let r3 = align_sequences(
        &["a", "a", "b"],
        &["a", "b", "b"],
        DEFAULT_MAX_TOKENS,
        DEFAULT_MAX_DP_CELLS,
    )?;
    assert_eq!(r3.distance(), 1);
    assert_eq!(
        r3.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
        vec![EditOpType::Equal, EditOpType::Substitute, EditOpType::Equal]
    );
    assert_eq!(
        edit_distance(
            &["a", "a", "b"],
            &["a", "b", "b"],
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?,
        1
    );

    // Case 4: Trilingual Kazakh/Russian/English code-switching tokens.
    let kk_ref = ["Біз", "Kubernetes-те", "жаңа", "API-дан", "дерек", "алдық"];
    let kk_hyp = ["Біз", "кубернетисте", "жаңа", "API-дан", "алдық"];
    let r4 = align_sequences(&kk_ref, &kk_hyp, DEFAULT_MAX_TOKENS, DEFAULT_MAX_DP_CELLS)?;
    assert_eq!(r4.hits, 4);
    assert_eq!(r4.substitutions, 1);
    assert_eq!(r4.deletions, 1);
    assert_eq!(r4.insertions, 0);
    assert_eq!(
        edit_distance(&kk_ref, &kk_hyp, DEFAULT_MAX_TOKENS, DEFAULT_MAX_DP_CELLS)?,
        r4.distance()
    );
    Ok(())
}

#[test]
fn dos_bounds_and_checked_arithmetic_guards() {
    let ref_tokens = vec!["ә"; 100];
    let hyp_tokens = vec!["ғ"; 100];
    assert!(matches!(
        align_sequences(&ref_tokens, &hyp_tokens, 50, DEFAULT_MAX_DP_CELLS),
        Err(TextError::SequenceTooLong {
            ref_len: 100,
            hyp_len: 100,
            max_tokens: 50
        })
    ));
    assert!(matches!(
        align_sequences(&ref_tokens, &hyp_tokens, 200, 9_999),
        Err(TextError::DpGridExceeded {
            cells: Some(10_000),
            max_dp_cells: 9_999,
            ..
        })
    ));
    assert!(matches!(
        edit_distance(&ref_tokens, &hyp_tokens, 200, 9_999),
        Err(TextError::DpGridExceeded {
            cells: Some(10_000),
            max_dp_cells: 9_999,
            ..
        })
    ));

    // Hotword DoS bounds: overly long stem & too many aliases.
    let mut trie = HotwordTrie::new();
    assert!(matches!(
        trie.insert(&HotwordEntry {
            canonical: "қ".repeat(MAX_STEM_CHARS + 1),
            aliases: vec![],
            boost: 1.0,
            hyphenate_suffix: true,
        }),
        Err(TextError::HotwordLimitExceeded { .. })
    ));
    assert!(matches!(
        trie.insert(&HotwordEntry {
            canonical: "Kaspi".to_owned(),
            aliases: vec!["каспи".to_owned(); MAX_ALIASES_PER_ENTRY + 1],
            boost: 1.0,
            hyphenate_suffix: true,
        }),
        Err(TextError::HotwordLimitExceeded { .. })
    ));
}

#[test]
fn hotwords_agglutinative_cyrillic_utf8_and_homograph_safety() -> Result<(), Box<dyn Error>> {
    let mut trie = HotwordTrie::new();
    let entries = [
        HotwordEntry {
            canonical: "Kubernetes".to_owned(),
            aliases: vec!["кубернетис".to_owned(), "кубернетес".to_owned()],
            boost: 5.0,
            hyphenate_suffix: true,
        },
        HotwordEntry {
            canonical: "Kaspi".to_owned(),
            aliases: vec!["каспи".to_owned()],
            boost: 4.5,
            hyphenate_suffix: true,
        },
        HotwordEntry {
            canonical: "API".to_owned(),
            aliases: vec!["эйпиай".to_owned(), "эй-пи-ай".to_owned(), "апи".to_owned()],
            boost: 4.0,
            hyphenate_suffix: true,
        },
        HotwordEntry {
            canonical: "SLA".to_owned(),
            aliases: vec!["сла".to_owned(), "эсэлэй".to_owned()],
            boost: 3.0,
            hyphenate_suffix: true,
        },
        HotwordEntry {
            canonical: "pod".to_owned(),
            aliases: vec!["под".to_owned()],
            boost: 2.0,
            hyphenate_suffix: true,
        },
        HotwordEntry {
            canonical: "ИИН".to_owned(),
            aliases: vec![],
            boost: 4.0,
            hyphenate_suffix: true,
        },
        HotwordEntry {
            canonical: "Астана".to_owned(),
            aliases: vec![],
            boost: 3.0,
            hyphenate_suffix: false,
        },
    ];
    for e in &entries {
        trie.insert(e)?;
    }

    // All 9 Kazakh-specific letters in surrounding text + NFD decomposed input.
    let nfd_input: String = "Әке, Ғалым Қайратұлы: «кубернетисте, Kubernetes-тің Kaspi-ден ИИН-ді API-дан Астанада каспиден» — слала, подла, подом, апила!"
        .nfd()
        .collect();
    let report = trie.canonicalize_text(&nfd_input);

    assert!(report.text.contains("Kubernetes-те,"));
    assert!(report.text.contains("Kubernetes-тің"));
    assert!(report.text.contains("Kaspi-ден"));
    assert!(report.text.contains("ИИН-ді"));
    assert!(report.text.contains("API-дан"));
    assert!(report.text.contains("Астанада"));
    // Homograph safety: Russian words MUST stay completely untouched.
    assert!(report.text.contains("слала,"));
    assert!(report.text.contains("подла,"));
    assert!(report.text.contains("подом,"));
    assert!(report.text.contains("апила!"));
    assert_eq!(report.matches.len(), 7);

    // Non-ASCII dash normalization (en-dash/em-dash between stem and suffix).
    let em_dash = trie.match_token("Kaspi—ден");
    assert_eq!(
        em_dash.as_ref().map(|m| m.replacement.as_str()),
        Some("Kaspi-ден")
    );
    Ok(())
}

#[test]
fn hygiene_and_repetition_loop_large_input_and_edge_cases() {
    // O(N) performance and correctness on 20k distinct tokens.
    let large_clean = (0..20_000)
        .map(|i| format!("сөз{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    assert!(!detect_repetition_loop(&large_clean));

    // Trailing collapse at the end of a long transcript.
    let trailing_collapse = format!(
        "{} {}",
        (0..100)
            .map(|i| format!("токен{i}"))
            .collect::<Vec<_>>()
            .join(" "),
        "иә жақсы иә жақсы иә жақсы иә жақсы"
    );
    assert!(detect_repetition_loop(&trailing_collapse));

    // Kazakh special letters preserved in dedup key.
    let key = text_dedup_key("ӘҒҚҢӨҰҮҺІ — әғқңөұүһі!");
    assert_eq!(key, "әғқңөұүһіәғқңөұүһі");

    // Clean punctuated text boundaries (distinct non-looping >= 112 chars for 28.0s >= 4 chars/s).
    assert!(is_clean_punctuated_text("Қалайсың, досым?", 1.0));
    let long_clean = "Бүгін Астанада ауа райы өте жақсы, ал ертең біз Kubernetes-те жаңа сервисті іске қосамыз және Kaspi-ден келген барлық сұраныстарды мұқият тексереміз.";
    assert!(is_clean_punctuated_text(long_clean, 28.0));
    assert!(!is_clean_punctuated_text("Қалайсың, досым?", 0.99));
    assert!(!is_clean_punctuated_text(long_clean, 28.01));

    // Invalid options return TextError.
    assert!(detect_repetition_loop_with_options("a b", 0, 6, 4).is_err());
    assert!(detect_repetition_loop_with_options("a b", 2, MAX_LOOP_NGRAM + 1, 4).is_err());
}

#[test]
fn cli_align_and_align_batch_roundtrip() -> Result<(), Box<dyn Error>> {
    let payload = r#"{"ref":["Біз","Kubernetes-те","жұмыс","істейміз"],"hyp":["Біз","Kubernetes-те","жұмыс","жасаймыз"]}"#;
    let out = run_cli(&["align", "--stdin-json"], Some(payload.as_bytes()))?;
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let res: AlignmentResult = serde_json::from_slice(&out.stdout)?;
    assert_eq!(res.hits, 3);
    assert_eq!(res.substitutions, 1);
    assert_eq!(res.deletions, 0);
    assert_eq!(res.insertions, 0);
    assert_eq!(res.distance(), 1);

    // DoS error returns structured JSON error on stderr and exit code 2.
    let dos_payload = r#"{"ref":["a","b","c"],"hyp":["a","b","c"],"max_tokens":2}"#;
    let dos_out = run_cli(&["align", "--stdin-json"], Some(dos_payload.as_bytes()))?;
    assert_eq!(dos_out.status.code(), Some(2));
    let err_json: Value = serde_json::from_slice(&dos_out.stderr)?;
    assert_eq!(err_json["code"], "sequence_too_long");

    // Batch streaming per-pair JSONL.
    let batch_jsonl = concat!(
        "{\"ref\":[\"a\",\"b\"],\"hyp\":[\"a\",\"x\"]}\n",
        "{\"ref\":[\"c\",\"d\",\"e\"],\"hyp\":[\"c\",\"d\"]}\n"
    );
    let batch_out = run_cli(
        &["align-batch", "--stdin-jsonl"],
        Some(batch_jsonl.as_bytes()),
    )?;
    assert!(batch_out.status.success());
    let lines: Vec<&str> = std::str::from_utf8(&batch_out.stdout)?.lines().collect();
    assert_eq!(lines.len(), 2);
    let r0: AlignmentResult = serde_json::from_str(lines[0])?;
    let r1: AlignmentResult = serde_json::from_str(lines[1])?;
    assert_eq!(r0.substitutions, 1);
    assert_eq!(r1.deletions, 1);

    // Batch summary-only mode.
    let sum_out = run_cli(
        &["align-batch", "--stdin-jsonl", "--summary-only"],
        Some(batch_jsonl.as_bytes()),
    )?;
    assert!(sum_out.status.success());
    let summary: Value = serde_json::from_slice(&sum_out.stdout)?;
    assert_eq!(summary["total_pairs"], 2);
    assert_eq!(summary["total_hits"], 3);
    assert_eq!(summary["total_substitutions"], 1);
    assert_eq!(summary["total_deletions"], 1);
    assert_eq!(summary["total_insertions"], 0);
    assert_eq!(summary["total_ref_len"], 5);
    let wer = summary["wer"].as_f64().ok_or("missing wer float")?;
    assert!((wer - 0.4).abs() < 1e-12);
    Ok(())
}

#[test]
fn cli_hotwords_filter_loop_and_bench_roundtrip() -> Result<(), Box<dyn Error>> {
    let config_json = r#"[
        {"canonical": "Kubernetes", "aliases": ["кубернетис"], "boost": 5.0, "hyphenate_suffix": true},
        {"canonical": "Kaspi", "aliases": ["каспи"], "boost": 4.0, "hyphenate_suffix": true},
        {"canonical": "SLA", "aliases": ["сла"], "boost": 3.0, "hyphenate_suffix": true},
        {"canonical": "ИИН", "aliases": [], "boost": 3.0, "hyphenate_suffix": true}
    ]"#;
    let cfg = TempFileGuard::new("hotwords.json", config_json)?;
    let cfg_str = cfg.path.to_str().ok_or("non-utf8 temp path")?;

    // Single --text mode.
    let hw_out = run_cli(
        &[
            "hotwords",
            "--config",
            cfg_str,
            "--text",
            "кубернетисте каспиден ИИН-ді слала.",
        ],
        None,
    )?;
    assert!(
        hw_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&hw_out.stderr)
    );
    let report: CanonicalizeReport = serde_json::from_slice(&hw_out.stdout)?;
    assert_eq!(report.text, "Kubernetes-те Kaspi-ден ИИН-ді слала.");
    assert_eq!(report.matches.len(), 3);

    // --stdin-jsonl mode.
    let hw_jsonl = "{\"id\":1,\"text\":\"каспиден жібердім\"}\n";
    let hw_stream = run_cli(
        &["hotwords", "--config", cfg_str, "--stdin-jsonl"],
        Some(hw_jsonl.as_bytes()),
    )?;
    assert!(hw_stream.status.success());
    let hw_rec: Value = serde_json::from_slice(&hw_stream.stdout)?;
    assert_eq!(hw_rec["id"], 1);
    assert_eq!(hw_rec["text"], "Kaspi-ден жібердім");

    // filter-loop tagging & --drop-loops.
    let loop_jsonl = concat!(
        "{\"id\":\"ok\",\"text\":\"Сәлеметсіз бе, қалыңыз қалай?\",\"duration_s\":3.0}\n",
        "{\"id\":\"bad\",\"text\":\"бұл өте жақсы, бұл өте жақсы, бұл өте жақсы, бұл өте жақсы\",\"duration_s\":5.0}\n"
    );
    let fl_out = run_cli(
        &["filter-loop", "--stdin-jsonl"],
        Some(loop_jsonl.as_bytes()),
    )?;
    assert!(fl_out.status.success());
    let fl_lines: Vec<&str> = std::str::from_utf8(&fl_out.stdout)?.lines().collect();
    assert_eq!(fl_lines.len(), 2);
    let rec0: Value = serde_json::from_str(fl_lines[0])?;
    let rec1: Value = serde_json::from_str(fl_lines[1])?;
    assert_eq!(rec0["is_repetition_loop"], false);
    assert_eq!(rec0["is_clean_punctuated"], true);
    assert_eq!(rec1["is_repetition_loop"], true);
    assert_eq!(rec1["is_clean_punctuated"], false);

    let drop_out = run_cli(
        &["filter-loop", "--stdin-jsonl", "--drop-loops"],
        Some(loop_jsonl.as_bytes()),
    )?;
    assert!(drop_out.status.success());
    let drop_lines: Vec<&str> = std::str::from_utf8(&drop_out.stdout)?.lines().collect();
    assert_eq!(drop_lines.len(), 1);

    // bench subcommand.
    let bench_out = run_cli(&["bench", "--pairs", "50", "--tokens", "16"], None)?;
    assert!(
        bench_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bench_json: Value = serde_json::from_slice(&bench_out.stdout)?;
    assert_eq!(bench_json["pairs"], 50);
    assert_eq!(bench_json["tokens"], 16);
    assert!(bench_json["alignment_ops_per_sec"].as_f64().unwrap_or(0.0) > 0.0);
    assert!(
        bench_json["hotword_lookups_per_sec"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0
    );
    Ok(())
}

#[test]
fn cli_rejects_oversized_stdin_over_16_mib() -> Result<(), Box<dyn Error>> {
    // 16 MiB + 1024 bytes of whitespace/JSON-like payload must trigger InputTooLarge (exit 2).
    let oversized = vec![b' '; 16 * 1024 * 1024 + 1024];
    let out = run_cli(&["align", "--stdin-json"], Some(&oversized))?;
    assert_eq!(out.status.code(), Some(2));
    let err_json: Value = serde_json::from_slice(&out.stderr)?;
    assert_eq!(err_json["code"], "input_too_large");
    Ok(())
}

#[test]
fn cli_rejects_oversized_multibyte_jsonl_as_input_too_large() -> Result<(), Box<dyn Error>> {
    // Construct a valid UTF-8 Cyrillic JSONL line whose (16 MiB + 1) byte boundary lands
    // directly inside a 2-byte UTF-8 character ('а' = [0xD0, 0xB0]).
    // Leading space makes prefix length 10 (even), so index 16 MiB is 0xD0 (lead byte).
    let prefix = b" {\"text\":\"";
    let mut payload = Vec::with_capacity(16 * 1024 * 1024 + 64);
    payload.extend_from_slice(prefix);
    while payload.len() <= 16 * 1024 * 1024 + 16 {
        payload.extend_from_slice("а".as_bytes());
    }
    payload.extend_from_slice(b"\"}\n");
    assert_eq!(payload[16 * 1024 * 1024], 0xD0);

    let out = run_cli(&["filter-loop", "--stdin-jsonl"], Some(&payload))?;
    assert_eq!(out.status.code(), Some(2));
    let err_json: Value = serde_json::from_slice(&out.stderr)?;
    assert_eq!(err_json["code"], "input_too_large");
    Ok(())
}

fn ctc_vocab(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn ctc_log_sum_exp_and_log_softmax_stability() -> Result<(), Box<dyn Error>> {
    // -inf handling without NaN
    let both_neg_inf = log_sum_exp(f64::NEG_INFINITY, f64::NEG_INFINITY);
    assert!(both_neg_inf.is_infinite() && both_neg_inf.is_sign_negative());
    assert!((log_sum_exp(f64::NEG_INFINITY, -3.25) - (-3.25)).abs() < 1e-12);
    assert!((log_sum_exp(-3.25, f64::NEG_INFINITY) - (-3.25)).abs() < 1e-12);
    assert!((log_sum_exp(-500.0, -500.0) - (-500.0 + std::f64::consts::LN_2)).abs() < 1e-12);
    assert!(log_sum_exp(f64::INFINITY, -1.0).is_infinite());
    assert!(log_sum_exp(f64::NAN, -1.0).is_nan());

    // Shift-invariance of log_softmax_frame
    let base = log_softmax_frame(&[-1.0, 0.5, 2.0, -0.25])?;
    let shifted = log_softmax_frame(&[999.0, 1000.5, 1002.0, 999.75])?;
    for (a, b) in base.iter().zip(shifted.iter()) {
        assert!((a - b).abs() < 1e-12);
        assert!(*a <= 0.0);
    }
    let prob_sum: f64 = base.iter().map(|v| v.exp()).sum();
    assert!((prob_sum - 1.0).abs() < 1e-12);

    assert!(log_softmax_frame(&[]).is_err());
    assert!(log_softmax_frame(&[0.0, f64::NAN]).is_err());
    assert!(log_softmax_frame(&[0.0, f64::INFINITY]).is_err());
    assert!(log_softmax_frame(&[0.0, f64::NEG_INFINITY]).is_err());
    Ok(())
}

#[test]
fn ctc_beam_width_1_matches_greedy_across_edge_cases() -> Result<(), Box<dyn Error>> {
    let vocab = ctc_vocab(&["<blk>", "\u{2581}a", "\u{2581}b", "c"]);
    let cfg_b1 = CtcBeamConfig {
        blank_id: 0,
        beam_width: 1,
        top_k_per_frame: 16,
        frame_duration_s: 0.08,
        hotword_weight: 0.0,
    };

    // Case 1: Empty frames
    let empty: Vec<Vec<f64>> = Vec::new();
    let g_empty = ctc_greedy_with_timestamps(&empty, &vocab, 0, 0.08, false)?;
    let b_empty = ctc_prefix_beam_search(&empty, &vocab, &cfg_b1, None, false)?;
    assert_eq!(b_empty, g_empty);
    assert_eq!(g_empty.token_ids, Vec::<usize>::new());
    assert_eq!(g_empty.text, "");
    assert_eq!(g_empty.words, Vec::new());

    // Case 2: All-blank frames
    let all_blank = vec![vec![5.0, -2.0, -2.0, -2.0]; 4];
    let g_blk = ctc_greedy_with_timestamps(&all_blank, &vocab, 0, 0.08, false)?;
    let b_blk = ctc_prefix_beam_search(&all_blank, &vocab, &cfg_b1, None, false)?;
    assert_eq!(b_blk, g_blk);
    assert_eq!(g_blk.text, "");
    assert_eq!(g_blk.words, Vec::new());

    // Case 3: Tricky marginalization split where greedy argmax picks [▁a, ▁b]
    // Frame 0: p(▁a)=0.60, p(blk)=0.30, p(▁b)=0.05, p(c)=0.05
    // Frame 1: p(▁b)=0.40, p(▁a)=0.30, p(blk)=0.28, p(c)=0.02
    let tricky = vec![
        vec![0.30_f64.ln(), 0.60_f64.ln(), 0.05_f64.ln(), 0.05_f64.ln()],
        vec![0.28_f64.ln(), 0.30_f64.ln(), 0.40_f64.ln(), 0.02_f64.ln()],
    ];
    let g_tricky = ctc_greedy_with_timestamps(&tricky, &vocab, 0, 0.08, true)?;
    let b_tricky = ctc_prefix_beam_search(&tricky, &vocab, &cfg_b1, None, true)?;
    assert_eq!(b_tricky, g_tricky);
    assert_eq!(g_tricky.token_ids, vec![1, 2]);
    assert_eq!(g_tricky.text, "a b");

    // Case 4: Multi-token trilingual sequence with repeats and blanks
    let seq = vec![
        vec![4.0, 0.0, 0.0, 0.0], // blk
        vec![0.0, 5.0, 0.0, 0.0], // ▁a
        vec![0.0, 4.5, 0.0, 0.0], // ▁a (collapse)
        vec![0.0, 0.0, 0.0, 5.0], // c
        vec![4.0, 0.0, 0.0, 0.0], // blk
        vec![0.0, 0.0, 5.0, 0.0], // ▁b
    ];
    let g_seq = ctc_greedy_with_timestamps(&seq, &vocab, 0, 0.08, false)?;
    let b_seq = ctc_prefix_beam_search(&seq, &vocab, &cfg_b1, None, false)?;
    assert_eq!(b_seq, g_seq);
    assert_eq!(g_seq.text, "ac b");
    assert_eq!(g_seq.words.len(), 2);
    Ok(())
}

#[test]
fn ctc_prefix_beam_search_repeated_tokens_and_viterbi_timestamps() -> Result<(), Box<dyn Error>> {
    // Vocab: 0=blk, 1=▁a, 2=a
    // Blank-separated identical token [2, blk, 2] MUST produce two 'a' tokens ("aaa"),
    // whereas consecutive [2, 2] without blank collapses to one 'a'.
    let vocab = ctc_vocab(&["<blk>", "\u{2581}a", "a"]);
    let log_probs = vec![
        vec![0.02_f64.ln(), 0.96_f64.ln(), 0.02_f64.ln()], // 0: ▁a
        vec![0.02_f64.ln(), 0.02_f64.ln(), 0.96_f64.ln()], // 1: a
        vec![0.96_f64.ln(), 0.02_f64.ln(), 0.02_f64.ln()], // 2: blk (separates repeats!)
        vec![0.02_f64.ln(), 0.02_f64.ln(), 0.96_f64.ln()], // 3: a
        vec![0.02_f64.ln(), 0.02_f64.ln(), 0.96_f64.ln()], // 4: a (collapses with frame 3)
    ];

    let cfg = CtcBeamConfig {
        blank_id: 0,
        beam_width: 6,
        top_k_per_frame: 4,
        frame_duration_s: 0.1,
        hotword_weight: 0.0,
    };
    let res = ctc_prefix_beam_search(&log_probs, &vocab, &cfg, None, true)?;
    assert_eq!(res.token_ids, vec![1, 2, 2]);
    assert_eq!(res.text, "aaa");
    assert_eq!(res.words.len(), 1);
    assert_eq!(res.words[0].word, "aaa");
    assert!((res.words[0].start_s - 0.0).abs() < 1e-12);
    assert!((res.words[0].end_s - 0.5).abs() < 1e-12);
    assert!(res.words[0].confidence > 0.95 && res.words[0].confidence <= 1.0);

    // Two separate words with identical token separated by blank: [▁a, blk, ▁a] -> "a a"
    let two_a = vec![
        vec![0.05_f64.ln(), 0.90_f64.ln(), 0.05_f64.ln()], // 0: ▁a
        vec![0.90_f64.ln(), 0.05_f64.ln(), 0.05_f64.ln()], // 1: blk
        vec![0.05_f64.ln(), 0.90_f64.ln(), 0.05_f64.ln()], // 2: ▁a
    ];
    let res2 = ctc_prefix_beam_search(&two_a, &vocab, &cfg, None, true)?;
    assert_eq!(res2.token_ids, vec![1, 1]);
    assert_eq!(res2.text, "a a");
    assert_eq!(res2.words.len(), 2);
    assert!((res2.words[0].start_s - 0.0).abs() < 1e-12);
    assert!((res2.words[0].end_s - 0.1).abs() < 1e-12);
    assert!((res2.words[1].start_s - 0.2).abs() < 1e-12);
    assert!((res2.words[1].end_s - 0.3).abs() < 1e-12);
    Ok(())
}

#[test]
fn ctc_beam_search_top_k_pruning_and_nbest_invariants() -> Result<(), Box<dyn Error>> {
    // Build a 40-token vocabulary to exercise top_k_per_frame truncation.
    let mut vocab = vec!["<blk>".to_owned()];
    for i in 1..40 {
        vocab.push(format!("\u{2581}w{i}"));
    }

    let mut frames = Vec::new();
    for step in 0..5 {
        let mut row = vec![-6.0_f64; 40];
        row[0] = -1.0; // blank
        row[step + 1] = 3.5; // primary token
        row[step + 10] = 2.8; // runner-up token
        row[step + 20] = 2.0; // 3rd token
        frames.push(row);
    }

    let cfg = CtcBeamConfig {
        blank_id: 0,
        beam_width: 6,
        top_k_per_frame: 4,
        frame_duration_s: 0.08,
        hotword_weight: 0.0,
    };
    let res = ctc_prefix_beam_search(&frames, &vocab, &cfg, None, false)?;
    assert_eq!(res.text, "w1 w2 w3 w4 w5");
    assert_eq!(res.words.len(), 5);
    assert!(res.nbest.len() <= cfg.beam_width);
    assert_eq!(res.nbest.len(), 6);
    assert_eq!(res.nbest[0].0, res.text);
    assert!((res.nbest[0].1 - res.score).abs() < 1e-12);

    // nbest must be sorted descending by score
    for pair in res.nbest.windows(2) {
        assert!(pair[0].1 >= pair[1].1);
    }
    // Word timestamps must be strictly non-overlapping and confidences in [0, 1]
    for (idx, w) in res.words.iter().enumerate() {
        assert!(w.start_s >= 0.0);
        assert!(w.end_s > w.start_s);
        assert!((0.0..=1.0).contains(&w.confidence));
        if idx > 0 {
            assert!(res.words[idx - 1].end_s <= w.start_s + 1e-12);
        }
    }
    Ok(())
}

#[test]
fn ctc_beam_search_hotword_boost_agglutinative_and_homograph_safe() -> Result<(), Box<dyn Error>> {
    // Vocab:
    // 0=<blk>, 1=▁кубер, 2=нетис, 3=те, 4=▁кубик, 5=▁сла, 6=ла
    let vocab = ctc_vocab(&[
        "<blk>",
        "\u{2581}кубер",
        "нетис",
        "те",
        "\u{2581}кубик",
        "\u{2581}сла",
        "ла",
    ]);

    // Acoustically "кубикте слала" slightly beats "кубернетисте слала".
    // With HotwordTrie(Kubernetes/кубернетис + SLA/сла):
    // - "кубернетисте" gets boosted and canonicalized to "Kubernetes-те".
    // - "слала" is homograph-protected and MUST remain "слала" (never "SLA-ла")!
    let frames = vec![
        vec![-3.0, 2.6, -3.0, -3.0, 3.0, -3.0, -3.0], // 0: ▁кубик(3.0) vs ▁кубер(2.6)
        vec![2.6, -3.0, 2.5, -3.0, -3.0, -3.0, -3.0], // 1: blk(2.6) vs нетис(2.5)
        vec![-3.0, -3.0, -3.0, 4.0, -3.0, -3.0, -3.0], // 2: те
        vec![-3.0, -3.0, -3.0, -3.0, -3.0, 4.0, -3.0], // 3: ▁сла
        vec![-3.0, -3.0, -3.0, -3.0, -3.0, -3.0, 4.0], // 4: ла
    ];

    let mut trie = HotwordTrie::new();
    trie.insert(&HotwordEntry {
        canonical: "Kubernetes".to_owned(),
        aliases: vec!["кубернетис".to_owned()],
        boost: 5.0,
        hyphenate_suffix: true,
    })?;
    trie.insert(&HotwordEntry {
        canonical: "SLA".to_owned(),
        aliases: vec!["сла".to_owned()],
        boost: 4.0,
        hyphenate_suffix: true,
    })?;

    // Baseline with hotword_weight = 0.0: no boost, no canonicalization.
    let cfg_zero = CtcBeamConfig {
        blank_id: 0,
        beam_width: 8,
        top_k_per_frame: 8,
        frame_duration_s: 0.08,
        hotword_weight: 0.0,
    };
    let no_boost = ctc_prefix_beam_search(&frames, &vocab, &cfg_zero, Some(&trie), false)?;
    assert_eq!(no_boost.text, "кубикте слала");

    // Active hotword boosting.
    let cfg_boost = CtcBeamConfig {
        hotword_weight: 1.5,
        ..cfg_zero
    };
    let boosted = ctc_prefix_beam_search(&frames, &vocab, &cfg_boost, Some(&trie), false)?;
    assert_eq!(boosted.text, "Kubernetes-те слала");
    assert_eq!(boosted.words.len(), 2);
    assert_eq!(boosted.words[0].word, "Kubernetes-те");
    assert!((boosted.words[0].start_s - 0.0).abs() < 1e-12);
    assert!((boosted.words[0].end_s - 0.24).abs() < 1e-12);
    assert_eq!(boosted.words[1].word, "слала");
    assert!((boosted.words[1].start_s - 0.24).abs() < 1e-12);
    assert!((boosted.words[1].end_s - 0.40).abs() < 1e-12);
    Ok(())
}

#[test]
fn ctc_byte_fallback_kazakh_utf8_and_malformed_sequences() -> Result<(), Box<dyn Error>> {
    // Kazakh 'Қ' = UTF-8 [0xD2, 0x9A], 'ә' = UTF-8 [0xD3, 0x99], space = 0x20, invalid = 0xFE
    let vocab = ctc_vocab(&[
        "<blk>", "<0xD2>", "<0x9A>", "<0xD3>", "<0x99>", "<0x20>", "<0xFE>",
    ]);
    let frames = vec![
        vec![-3.0, 5.0, -3.0, -3.0, -3.0, -3.0, -3.0], // <0xD2>
        vec![-3.0, -3.0, 5.0, -3.0, -3.0, -3.0, -3.0], // <0x9A>
        vec![-3.0, -3.0, -3.0, 5.0, -3.0, -3.0, -3.0], // <0xD3>
        vec![-3.0, -3.0, -3.0, -3.0, 5.0, -3.0, -3.0], // <0x99>
        vec![-3.0, -3.0, -3.0, -3.0, -3.0, 5.0, -3.0], // <0x20> (word break)
        vec![-3.0, -3.0, -3.0, -3.0, -3.0, -3.0, 5.0], // <0xFE> (malformed UTF-8)
    ];

    let greedy = ctc_greedy_with_timestamps(&frames, &vocab, 0, 0.08, false)?;
    assert_eq!(greedy.words.len(), 2);
    assert_eq!(greedy.words[0].word, "Қә");
    assert_eq!(greedy.words[1].word, "\u{FFFD}");
    assert_eq!(greedy.text, "Қә \u{FFFD}");

    let beam = ctc_prefix_beam_search(&frames, &vocab, &CtcBeamConfig::new(0), None, false)?;
    assert_eq!(beam.text, "Қә \u{FFFD}");
    assert_eq!(beam.words.len(), 2);
    assert!((beam.words[0].start_s - 0.0).abs() < 1e-12);
    assert!((beam.words[0].end_s - 0.32).abs() < 1e-12);
    assert!((beam.words[1].start_s - 0.40).abs() < 1e-12);
    assert!((beam.words[1].end_s - 0.48).abs() < 1e-12);
    Ok(())
}

#[test]
fn ctc_config_validation_bounds() {
    assert!(CtcBeamConfig::new(0).validate(0).is_err());
    assert!(CtcBeamConfig::new(0).validate(MAX_CTC_VOCAB + 1).is_err());
    assert!(CtcBeamConfig::new(2).validate(2).is_err());
    assert!(
        CtcBeamConfig {
            beam_width: 0,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            beam_width: MAX_BEAM_WIDTH + 1,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            top_k_per_frame: 0,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            frame_duration_s: 0.0,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            frame_duration_s: f64::NAN,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            hotword_weight: -0.5,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            hotword_weight: f64::INFINITY,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
}

#[test]
fn ctc_config_upper_bounds_for_top_k_duration_and_hotword_weight() {
    assert_eq!(MAX_TOP_K_PER_FRAME, 256);
    assert!(
        CtcBeamConfig {
            top_k_per_frame: MAX_TOP_K_PER_FRAME + 1,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            top_k_per_frame: MAX_TOP_K_PER_FRAME,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_ok()
    );
    assert!(
        CtcBeamConfig {
            frame_duration_s: 1e308,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            frame_duration_s: MAX_FRAME_DURATION_S + 0.01,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            hotword_weight: 1e308,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
    assert!(
        CtcBeamConfig {
            hotword_weight: MAX_HOTWORD_WEIGHT + 0.01,
            ..CtcBeamConfig::new(0)
        }
        .validate(2)
        .is_err()
    );
}

#[test]
fn ctc_matrix_validation_and_anti_dos_bounds() {
    let vocab = ctc_vocab(&["<blk>", "\u{2581}a"]);
    let valid_frame = vec![vec![0.0, 0.0]];

    // Frame count DoS bound (> MAX_CTC_FRAMES)
    let too_many_frames: Vec<Vec<f64>> = vec![Vec::new(); MAX_CTC_FRAMES + 1];
    assert!(
        ctc_prefix_beam_search(
            &too_many_frames,
            &vocab,
            &CtcBeamConfig::new(0),
            None,
            false
        )
        .is_err()
    );

    // Cell count DoS bound (T * V > MAX_CTC_CELLS = 20_000_000) without allocating 20M floats
    let big_vocab: Vec<String> = vec![String::new(); 4_001];
    let many_empty_frames: Vec<Vec<f64>> = vec![Vec::new(); 5_001]; // 5001 * 4001 = 20_009_001
    assert!(ctc_greedy_with_timestamps(&many_empty_frames, &big_vocab, 0, 0.08, false).is_err());

    // Ragged frame width
    assert!(ctc_greedy_with_timestamps(&[vec![0.0]], &vocab, 0, 0.08, false).is_err());

    // Non-finite raw logits
    assert!(ctc_greedy_with_timestamps(&[vec![0.0, f64::NAN]], &vocab, 0, 0.08, false).is_err());
    assert!(
        ctc_prefix_beam_search(
            &[vec![0.0, f64::INFINITY]],
            &vocab,
            &CtcBeamConfig::new(0),
            None,
            false
        )
        .is_err()
    );

    // Invalid log_probs (positive > eps, NaN, all -inf)
    assert!(ctc_greedy_with_timestamps(&[vec![0.5, -1.0]], &vocab, 0, 0.08, true).is_err());
    assert!(
        ctc_greedy_with_timestamps(
            &[vec![f64::NEG_INFINITY, f64::NEG_INFINITY]],
            &vocab,
            0,
            0.08,
            true
        )
        .is_err()
    );
    // Valid sparse log_probs with -inf on impossible token
    assert!(
        ctc_prefix_beam_search(
            &[vec![f64::NEG_INFINITY, 0.0]],
            &vocab,
            &CtcBeamConfig::new(0),
            None,
            true
        )
        .is_ok()
    );
    assert!(
        ctc_prefix_beam_search(&valid_frame, &vocab, &CtcBeamConfig::new(0), None, false).is_ok()
    );
}

#[test]
fn cli_ctc_timestamps_and_error_codes() -> Result<(), Box<dyn Error>> {
    let greedy_payload = r#"{
        "logits": [
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0],
            [0.0, 0.0, 6.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 6.0]
        ],
        "vocab": ["<blk>", "▁сә", "лем", "▁әлем"],
        "blank_id": 0,
        "frame_duration_s": 0.08
    }"#;
    let ts_out = run_cli(
        &["ctc-timestamps", "--stdin-json"],
        Some(greedy_payload.as_bytes()),
    )?;
    assert!(
        ts_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ts_out.stderr)
    );
    let ts_res: CtcDecodeResult = serde_json::from_slice(&ts_out.stdout)?;
    assert_eq!(ts_res.text, "сәлем әлем");
    assert_eq!(ts_res.words.len(), 2);
    assert!((ts_res.words[0].start_s - 0.08).abs() < 1e-12);
    assert!((ts_res.words[0].end_s - 0.24).abs() < 1e-12);
    assert!((ts_res.words[1].start_s - 0.32).abs() < 1e-12);
    assert!((ts_res.words[1].end_s - 0.40).abs() < 1e-12);

    // Invalid blank_id and missing --stdin-json exit with code 2 and JSON error on stderr
    let invalid_payload = r#"{"logits": [[0.0, 0.0]], "vocab": ["<blk>", "a"], "blank_id": 5}"#;
    let err_out = run_cli(
        &["ctc-decode", "--stdin-json"],
        Some(invalid_payload.as_bytes()),
    )?;
    assert_eq!(err_out.status.code(), Some(2));
    let err_json: Value = serde_json::from_slice(&err_out.stderr)?;
    assert_eq!(err_json["code"], "invalid_parameter");

    let missing_flag = run_cli(&["ctc-timestamps"], None)?;
    assert_eq!(missing_flag.status.code(), Some(2));
    Ok(())
}

#[test]
fn cli_ctc_decode_hotwords_file_and_inline_roundtrip() -> Result<(), Box<dyn Error>> {
    // 1. ctc-decode with --hotwords file and --hotword-weight
    let hw_json = r#"[
        {"canonical": "Kaspi", "aliases": ["каспи"], "boost": 4.0, "hyphenate_suffix": true}
    ]"#;
    let hw_file = TempFileGuard::new("ctc_hotwords.json", hw_json)?;
    let hw_path = hw_file.path.to_str().ok_or("non-utf8 path")?;

    let beam_payload = format!(
        r#"{{
            "logits": [
                [{}, {}, {}, {}],
                [{}, {}, {}, {}]
            ],
            "vocab": ["<blk>", "▁каспи", "▁каска", "ден"],
            "blank_id": 0
        }}"#,
        0.05_f64.ln(),
        0.45_f64.ln(),
        0.49_f64.ln(),
        0.01_f64.ln(),
        0.05_f64.ln(),
        0.01_f64.ln(),
        0.01_f64.ln(),
        0.93_f64.ln(),
    );

    let dec_out = run_cli(
        &[
            "ctc-decode",
            "--stdin-json",
            "--beam-width",
            "8",
            "--top-k",
            "4",
            "--frame-duration-s",
            "0.08",
            "--is-log-probs",
            "--hotwords",
            hw_path,
            "--hotword-weight",
            "1.5",
        ],
        Some(beam_payload.as_bytes()),
    )?;
    assert!(
        dec_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dec_out.stderr)
    );
    let dec_res: CtcDecodeResult = serde_json::from_slice(&dec_out.stdout)?;
    assert_eq!(dec_res.text, "Kaspi-ден");
    assert_eq!(dec_res.words.len(), 1);
    assert_eq!(dec_res.words[0].word, "Kaspi-ден");

    // 2. ctc-decode with inline hotwords JSON field (uses default weight 1.5)
    let inline_payload = format!(
        r#"{{
            "logits": [
                [{}, {}, {}, {}],
                [{}, {}, {}, {}]
            ],
            "vocab": ["<blk>", "▁каспи", "▁каска", "ден"],
            "blank_id": 0,
            "is_log_probs": true,
            "beam_width": 6,
            "hotwords": [
                {{"canonical": "Kaspi", "aliases": ["каспи"], "boost": 4.0, "hyphenate_suffix": true}}
            ]
        }}"#,
        0.05_f64.ln(),
        0.45_f64.ln(),
        0.49_f64.ln(),
        0.01_f64.ln(),
        0.05_f64.ln(),
        0.01_f64.ln(),
        0.01_f64.ln(),
        0.93_f64.ln(),
    );
    let inline_out = run_cli(
        &["ctc-decode", "--stdin-json"],
        Some(inline_payload.as_bytes()),
    )?;
    assert!(
        inline_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&inline_out.stderr)
    );
    let inline_res: CtcDecodeResult = serde_json::from_slice(&inline_out.stdout)?;
    assert_eq!(inline_res.text, "Kaspi-ден");
    Ok(())
}

#[test]
fn ctc_both_layouts_nemo_v_plus_1_and_inclusive_v_lib_and_cli() -> Result<(), Box<dyn Error>> {
    // Layout B (NeMo / Quraq-Stream-0.6B): vocab.len() == blank_id, logits width == V + 1.
    let nemo_vocab = ctc_vocab(&["\u{2581}сә", "лем", "\u{2581}әлем"]);
    let nemo_blank = nemo_vocab.len(); // 3
    let nemo_frames = vec![
        vec![0.0, 0.0, 0.0, 5.0], // blank (id=3)
        vec![6.0, 0.0, 0.0, 0.0], // ▁сә (id=0)
        vec![0.0, 6.0, 0.0, 0.0], // лем (id=1)
        vec![0.0, 0.0, 0.0, 5.0], // blank (id=3)
        vec![0.0, 0.0, 6.0, 0.0], // ▁әлем (id=2)
    ];

    let g_nemo = ctc_greedy_with_timestamps(&nemo_frames, &nemo_vocab, nemo_blank, 0.08, false)?;
    assert_eq!(g_nemo.token_ids, vec![0, 1, 2]);
    assert_eq!(g_nemo.text, "сәлем әлем");
    assert_eq!(g_nemo.words.len(), 2);

    let b_nemo = ctc_prefix_beam_search(
        &nemo_frames,
        &nemo_vocab,
        &CtcBeamConfig::new(nemo_blank),
        None,
        false,
    )?;
    assert_eq!(b_nemo.token_ids, vec![0, 1, 2]);
    assert_eq!(b_nemo.text, "сәлем әлем");

    // Empty frames with NeMo layout (blank_id == vocab.len()) succeeds cleanly.
    let empty: Vec<Vec<f64>> = Vec::new();
    let e_nemo = ctc_prefix_beam_search(
        &empty,
        &nemo_vocab,
        &CtcBeamConfig::new(nemo_blank),
        None,
        false,
    )?;
    assert_eq!(e_nemo.text, "");

    // Width V + 1 with blank_id != V MUST be rejected.
    assert!(ctc_greedy_with_timestamps(&nemo_frames, &nemo_vocab, 0, 0.08, false).is_err());
    assert!(
        ctc_prefix_beam_search(
            &nemo_frames,
            &nemo_vocab,
            &CtcBeamConfig::new(0),
            None,
            false
        )
        .is_err()
    );

    // Layout A (inclusive blank at end): vocab.len() == blank_id + 1, logits width == V.
    let inc_vocab = ctc_vocab(&["\u{2581}сә", "лем", "\u{2581}әлем", "<blk>"]);
    let inc_blank = 3;
    let b_inc = ctc_prefix_beam_search(
        &nemo_frames,
        &inc_vocab,
        &CtcBeamConfig::new(inc_blank),
        None,
        false,
    )?;
    assert_eq!(b_inc.text, "сәлем әлем");
    assert_eq!(b_inc.token_ids, vec![0, 1, 2]);

    // CLI parity for NeMo V + 1 layout on both ctc-decode and ctc-timestamps.
    let nemo_cli_payload = r#"{
        "logits": [
            [0.0, 0.0, 0.0, 5.0],
            [6.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 6.0, 0.0]
        ],
        "vocab": ["▁сә", "лем", "▁әлем"],
        "blank_id": 3
    }"#;
    let cli_dec = run_cli(
        &["ctc-decode", "--stdin-json"],
        Some(nemo_cli_payload.as_bytes()),
    )?;
    assert!(
        cli_dec.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&cli_dec.stderr)
    );
    let cli_dec_res: CtcDecodeResult = serde_json::from_slice(&cli_dec.stdout)?;
    assert_eq!(cli_dec_res.text, "сәлем әлем");

    let cli_ts = run_cli(
        &["ctc-timestamps", "--stdin-json"],
        Some(nemo_cli_payload.as_bytes()),
    )?;
    assert!(
        cli_ts.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&cli_ts.stderr)
    );
    let cli_ts_res: CtcDecodeResult = serde_json::from_slice(&cli_ts.stdout)?;
    assert_eq!(cli_ts_res.text, "сәлем әлем");
    Ok(())
}

#[test]
fn ctc_extreme_finite_log_probs_never_overflow_to_json_null() -> Result<(), Box<dyn Error>> {
    let vocab = ctc_vocab(&["<blk>", "\u{2581}a"]);
    let extreme_frames = vec![vec![-1e308, -1e308]; 4];

    let greedy = ctc_greedy_with_timestamps(&extreme_frames, &vocab, 0, 0.08, true)?;
    assert!(greedy.score.is_finite());
    let greedy_json: Value = serde_json::to_value(&greedy)?;
    assert!(greedy_json["score"].is_f64());

    let beam = ctc_prefix_beam_search(&extreme_frames, &vocab, &CtcBeamConfig::new(0), None, true)?;
    assert!(beam.score.is_finite());
    for (_, sc) in &beam.nbest {
        assert!(sc.is_finite());
    }
    let beam_json: Value = serde_json::to_value(&beam)?;
    assert!(beam_json["score"].is_f64());
    Ok(())
}

#[test]
fn ctc_nfd_punctuated_hotword_boost_and_no_false_positive() -> Result<(), Box<dyn Error>> {
    let mut trie = HotwordTrie::new();
    trie.insert(&HotwordEntry {
        canonical: "API".to_owned(),
        aliases: vec!["эйпиай".to_owned()],
        boost: 5.0,
        hyphenate_suffix: true,
    })?;
    trie.insert(&HotwordEntry {
        canonical: "Kaspi".to_owned(),
        aliases: vec!["каспи".to_owned()],
        boost: 5.0,
        hyphenate_suffix: true,
    })?;

    // Case 1: NFD "«эйпиай»!" MUST boost over acoustically slightly stronger distractor "«эйпиа»!".
    let nfd_api: String = "\u{2581}«эйпиай»!".nfd().collect();
    let vocab1 = ctc_vocab(&["<blk>", &nfd_api, "\u{2581}«эйпиа»!"]);
    let frames1 = vec![vec![0.05_f64.ln(), 0.45_f64.ln(), 0.50_f64.ln()]];
    let cfg = CtcBeamConfig {
        hotword_weight: 1.5,
        ..CtcBeamConfig::new(0)
    };
    let res1 = ctc_prefix_beam_search(&frames1, &vocab1, &cfg, Some(&trie), true)?;
    assert_eq!(res1.text, "«API»!");

    // Case 2: NFD "«каспий»" MUST NOT false-positive boost over "«каспия»" distractor when
    // "«каспий»" is acoustically weaker.
    let nfd_kaspiy: String = "\u{2581}«каспий»".nfd().collect();
    let vocab2 = ctc_vocab(&["<blk>", &nfd_kaspiy, "\u{2581}«тест»"]);
    let frames2 = vec![vec![0.05_f64.ln(), 0.40_f64.ln(), 0.55_f64.ln()]];
    let res2 = ctc_prefix_beam_search(&frames2, &vocab2, &cfg, Some(&trie), true)?;
    assert_eq!(res2.text, "«тест»");
    Ok(())
}

#[test]
fn cli_rejects_directory_and_symlink_hotword_paths() -> Result<(), Box<dyn Error>> {
    let dir_path = std::env::temp_dir();
    let dir_str = dir_path.to_str().ok_or("non-utf8 temp dir")?;
    let payload = r#"{"logits": [[0.0, 1.0]], "vocab": ["<blk>", "▁a"], "blank_id": 0}"#;

    let dir_out = run_cli(
        &["ctc-decode", "--stdin-json", "--hotwords", dir_str],
        Some(payload.as_bytes()),
    )?;
    assert_eq!(dir_out.status.code(), Some(2));
    let err_json: Value = serde_json::from_slice(&dir_out.stderr)?;
    assert_eq!(err_json["code"], "invalid_parameter");

    // Also test symlink rejection when the OS allows creating symlinks.
    let target = TempFileGuard::new("symlink_target.json", "[]")?;
    let link_seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let link_path = std::env::temp_dir().join(format!(
        "quraq_text_symlink_{}_{link_seq}.json",
        std::process::id()
    ));

    #[cfg(unix)]
    let link_res = std::os::unix::fs::symlink(&target.path, &link_path);
    #[cfg(windows)]
    let link_res = std::os::windows::fs::symlink_file(&target.path, &link_path);

    if link_res.is_ok() {
        let link_str = link_path.to_str().ok_or("non-utf8 link path")?;
        let sym_out = run_cli(
            &["ctc-decode", "--stdin-json", "--hotwords", link_str],
            Some(payload.as_bytes()),
        );
        let _ = fs::remove_file(&link_path);
        let sym_out = sym_out?;
        assert_eq!(sym_out.status.code(), Some(2));
        let sym_err: Value = serde_json::from_slice(&sym_out.stderr)?;
        assert_eq!(sym_err["code"], "invalid_parameter");
    }
    Ok(())
}
