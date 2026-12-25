//! Optimal Levenshtein sequence alignment and linear-space edit distance with `DoS` guards.
//!
//! Achieves exact algorithmic and tie-breaking parity with `quraq.eval.alignment.align_sequences`:
//! deterministic precedence `equal < substitute < delete < insert`, explicit checked arithmetic
//! for quadratic DP bounds, and zero panics.

use serde::{Deserialize, Serialize};

use crate::error::TextError;

/// Default maximum tokens per input sequence before returning [`TextError::SequenceTooLong`].
pub const DEFAULT_MAX_TOKENS: usize = 20_000;

/// Default maximum DP grid cells (`ref_len * hyp_len`) before returning [`TextError::DpGridExceeded`].
pub const DEFAULT_MAX_DP_CELLS: usize = 25_000_000;

const OP_EQUAL: u8 = 0;
const OP_SUB: u8 = 1;
const OP_DEL: u8 = 2;
const OP_INS: u8 = 3;

/// Type of aligned Levenshtein edit operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EditOpType {
    /// Reference and hypothesis tokens match exactly.
    Equal,
    /// Hypothesis token substitutes the reference token.
    Substitute,
    /// Reference token is omitted from the hypothesis.
    Delete,
    /// Hypothesis token is inserted relative to the reference.
    Insert,
}

/// Single aligned operation between a reference sequence and a hypothesis sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditOp {
    /// Operation type.
    pub op: EditOpType,
    /// Zero-based index in the reference sequence, if applicable.
    pub ref_idx: Option<usize>,
    /// Zero-based index in the hypothesis sequence, if applicable.
    pub hyp_idx: Option<usize>,
    /// Reference token at `ref_idx`, if applicable.
    pub ref_token: Option<String>,
    /// Hypothesis token at `hyp_idx`, if applicable.
    pub hyp_token: Option<String>,
}

/// Optimal Levenshtein alignment result with edit counts and ordered operations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignmentResult {
    /// Count of matching tokens (`EditOpType::Equal`).
    pub hits: usize,
    /// Count of substitutions (`EditOpType::Substitute`).
    pub substitutions: usize,
    /// Count of deletions (`EditOpType::Delete`).
    pub deletions: usize,
    /// Count of insertions (`EditOpType::Insert`).
    pub insertions: usize,
    /// Number of tokens in the reference sequence.
    pub ref_len: usize,
    /// Number of tokens in the hypothesis sequence.
    pub hyp_len: usize,
    /// Ordered sequence of aligned edit operations.
    pub ops: Vec<EditOp>,
}

impl AlignmentResult {
    /// Total Levenshtein edit distance `substitutions + deletions + insertions`.
    #[must_use]
    pub const fn distance(&self) -> usize {
        self.substitutions
            .saturating_add(self.deletions)
            .saturating_add(self.insertions)
    }

    /// Error rate `(S + D + I) / ref_len`, returning `0.0` when both sequences are empty
    /// and `1.0` when `ref_len == 0` with a non-empty hypothesis.
    #[must_use]
    pub fn error_rate(&self) -> f64 {
        if self.ref_len == 0 {
            return if self.hyp_len == 0 { 0.0 } else { 1.0 };
        }
        usize_to_f64(self.distance()) / usize_to_f64(self.ref_len)
    }
}

#[allow(clippy::cast_precision_loss)]
pub(crate) const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

fn validate_bounds(
    m: usize,
    n: usize,
    max_tokens: usize,
    max_dp_cells: usize,
) -> Result<(), TextError> {
    if m > max_tokens || n > max_tokens {
        return Err(TextError::SequenceTooLong {
            ref_len: m,
            hyp_len: n,
            max_tokens,
        });
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let cells = m.checked_mul(n);
    match cells {
        Some(c) if c <= max_dp_cells => Ok(()),
        other => Err(TextError::DpGridExceeded {
            ref_len: m,
            hyp_len: n,
            cells: other,
            max_dp_cells,
        }),
    }
}

/// Compute optimal Levenshtein alignment between `ref_tokens` and `hyp_tokens`.
///
/// Uses deterministic tie-breaking (`equal < substitute < delete < insert`) matching
/// `quraq.eval.alignment.align_sequences` and enforces checked arithmetic `DoS` guards via
/// `max_tokens` and `max_dp_cells`.
///
/// # Errors
///
/// Returns [`TextError::SequenceTooLong`] if either sequence length exceeds `max_tokens`,
/// or [`TextError::DpGridExceeded`] if `ref_tokens.len() * hyp_tokens.len()` overflows or
/// exceeds `max_dp_cells` (or if the `(m + 1) * (n + 1)` backpointer table size overflows).
pub fn align_sequences<T: AsRef<str>, U: AsRef<str>>(
    ref_tokens: &[T],
    hyp_tokens: &[U],
    max_tokens: usize,
    max_dp_cells: usize,
) -> Result<AlignmentResult, TextError> {
    let m = ref_tokens.len();
    let n = hyp_tokens.len();

    validate_bounds(m, n, max_tokens, max_dp_cells)?;

    if let Some(trivial) = align_trivial_empty(ref_tokens, hyp_tokens) {
        return Ok(trivial);
    }

    let stride = n.checked_add(1).ok_or(TextError::DpGridExceeded {
        ref_len: m,
        hyp_len: n,
        cells: None,
        max_dp_cells,
    })?;
    let rows = m.checked_add(1).ok_or(TextError::DpGridExceeded {
        ref_len: m,
        hyp_len: n,
        cells: None,
        max_dp_cells,
    })?;
    let bp_len = rows.checked_mul(stride).ok_or(TextError::DpGridExceeded {
        ref_len: m,
        hyp_len: n,
        cells: None,
        max_dp_cells,
    })?;

    let mut bp = vec![0u8; bp_len];
    let mut prev: Vec<usize> = (0..stride).collect();
    let mut curr: Vec<usize> = vec![0; stride];

    for cell in bp.iter_mut().take(stride).skip(1) {
        *cell = OP_INS;
    }

    for (i, ref_item) in ref_tokens.iter().enumerate() {
        let row_idx = i + 1;
        let row_off = row_idx * stride;
        curr[0] = row_idx;
        bp[row_off] = OP_DEL;
        let ref_tok = ref_item.as_ref();

        for (j, hyp_item) in hyp_tokens.iter().enumerate() {
            let col_idx = j + 1;
            let is_eq = ref_tok == hyp_item.as_ref();
            let diag_cost = prev[j] + usize::from(!is_eq);
            let del_cost = prev[col_idx] + 1;
            let ins_cost = curr[j] + 1;

            if diag_cost <= del_cost && diag_cost <= ins_cost {
                curr[col_idx] = diag_cost;
                bp[row_off + col_idx] = if is_eq { OP_EQUAL } else { OP_SUB };
            } else if del_cost <= ins_cost {
                curr[col_idx] = del_cost;
                bp[row_off + col_idx] = OP_DEL;
            } else {
                curr[col_idx] = ins_cost;
                bp[row_off + col_idx] = OP_INS;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    Ok(backtrack_alignment(&bp, stride, ref_tokens, hyp_tokens))
}

fn align_trivial_empty<T: AsRef<str>, U: AsRef<str>>(
    ref_tokens: &[T],
    hyp_tokens: &[U],
) -> Option<AlignmentResult> {
    let m = ref_tokens.len();
    let n = hyp_tokens.len();
    if m == 0 && n == 0 {
        return Some(AlignmentResult {
            hits: 0,
            substitutions: 0,
            deletions: 0,
            insertions: 0,
            ref_len: 0,
            hyp_len: 0,
            ops: Vec::new(),
        });
    }
    if m == 0 {
        let ops = hyp_tokens
            .iter()
            .enumerate()
            .map(|(j, tok)| EditOp {
                op: EditOpType::Insert,
                ref_idx: None,
                hyp_idx: Some(j),
                ref_token: None,
                hyp_token: Some(tok.as_ref().to_owned()),
            })
            .collect();
        return Some(AlignmentResult {
            hits: 0,
            substitutions: 0,
            deletions: 0,
            insertions: n,
            ref_len: 0,
            hyp_len: n,
            ops,
        });
    }
    if n == 0 {
        let ops = ref_tokens
            .iter()
            .enumerate()
            .map(|(i, tok)| EditOp {
                op: EditOpType::Delete,
                ref_idx: Some(i),
                hyp_idx: None,
                ref_token: Some(tok.as_ref().to_owned()),
                hyp_token: None,
            })
            .collect();
        return Some(AlignmentResult {
            hits: 0,
            substitutions: 0,
            deletions: m,
            insertions: 0,
            ref_len: m,
            hyp_len: 0,
            ops,
        });
    }
    None
}

fn backtrack_alignment<T: AsRef<str>, U: AsRef<str>>(
    bp: &[u8],
    stride: usize,
    ref_tokens: &[T],
    hyp_tokens: &[U],
) -> AlignmentResult {
    let m = ref_tokens.len();
    let n = hyp_tokens.len();
    let mut ops = Vec::with_capacity(m.max(n));
    let mut hits = 0usize;
    let mut subs = 0usize;
    let mut dels = 0usize;
    let mut ins = 0usize;

    let mut i = m;
    let mut j = n;
    while i > 0 || j > 0 {
        let code = bp[i * stride + j];
        match code {
            OP_EQUAL => {
                i -= 1;
                j -= 1;
                ops.push(EditOp {
                    op: EditOpType::Equal,
                    ref_idx: Some(i),
                    hyp_idx: Some(j),
                    ref_token: Some(ref_tokens[i].as_ref().to_owned()),
                    hyp_token: Some(hyp_tokens[j].as_ref().to_owned()),
                });
                hits += 1;
            }
            OP_SUB => {
                i -= 1;
                j -= 1;
                ops.push(EditOp {
                    op: EditOpType::Substitute,
                    ref_idx: Some(i),
                    hyp_idx: Some(j),
                    ref_token: Some(ref_tokens[i].as_ref().to_owned()),
                    hyp_token: Some(hyp_tokens[j].as_ref().to_owned()),
                });
                subs += 1;
            }
            OP_DEL => {
                i -= 1;
                ops.push(EditOp {
                    op: EditOpType::Delete,
                    ref_idx: Some(i),
                    hyp_idx: None,
                    ref_token: Some(ref_tokens[i].as_ref().to_owned()),
                    hyp_token: None,
                });
                dels += 1;
            }
            _ => {
                j -= 1;
                ops.push(EditOp {
                    op: EditOpType::Insert,
                    ref_idx: None,
                    hyp_idx: Some(j),
                    ref_token: None,
                    hyp_token: Some(hyp_tokens[j].as_ref().to_owned()),
                });
                ins += 1;
            }
        }
    }

    ops.reverse();
    AlignmentResult {
        hits,
        substitutions: subs,
        deletions: dels,
        insertions: ins,
        ref_len: m,
        hyp_len: n,
        ops,
    }
}

/// Compute exact Levenshtein edit distance in `O(min(m, n))` linear memory.
///
/// Intended for high-throughput batch WER/CER scoring when the aligned [`EditOp`]
/// trace is not needed. Applies identical `max_tokens` and `max_dp_cells` `DoS` guards
/// as [`align_sequences`], and strips common prefixes and suffixes before DP.
///
/// # Errors
///
/// Returns [`TextError::SequenceTooLong`] if either sequence exceeds `max_tokens`, or
/// [`TextError::DpGridExceeded`] if `ref_tokens.len() * hyp_tokens.len()` overflows or
/// exceeds `max_dp_cells`.
pub fn edit_distance<T: AsRef<str>, U: AsRef<str>>(
    ref_tokens: &[T],
    hyp_tokens: &[U],
    max_tokens: usize,
    max_dp_cells: usize,
) -> Result<usize, TextError> {
    let m = ref_tokens.len();
    let n = hyp_tokens.len();

    validate_bounds(m, n, max_tokens, max_dp_cells)?;

    if m == 0 {
        return Ok(n);
    }
    if n == 0 {
        return Ok(m);
    }

    let mut lo = 0usize;
    let mut m_end = m;
    let mut n_end = n;
    while lo < m_end && lo < n_end && ref_tokens[lo].as_ref() == hyp_tokens[lo].as_ref() {
        lo += 1;
    }
    while m_end > lo
        && n_end > lo
        && ref_tokens[m_end - 1].as_ref() == hyp_tokens[n_end - 1].as_ref()
    {
        m_end -= 1;
        n_end -= 1;
    }

    let lr = m_end - lo;
    let lh = n_end - lo;
    if lr == 0 {
        return Ok(lh);
    }
    if lh == 0 {
        return Ok(lr);
    }

    let r_slice = &ref_tokens[lo..m_end];
    let h_slice = &hyp_tokens[lo..n_end];

    if lr >= lh {
        Ok(linear_dp_distance(r_slice, h_slice))
    } else {
        Ok(linear_dp_distance(h_slice, r_slice))
    }
}

fn linear_dp_distance<A: AsRef<str>, B: AsRef<str>>(outer: &[A], inner: &[B]) -> usize {
    let cols = inner.len();
    let mut prev: Vec<usize> = (0..=cols).collect();
    let mut curr: Vec<usize> = vec![0; cols + 1];

    for (i, a_item) in outer.iter().enumerate() {
        curr[0] = i + 1;
        let a_tok = a_item.as_ref();
        for (j, b_item) in inner.iter().enumerate() {
            let cost = usize::from(a_tok != b_item.as_ref());
            let sub = prev[j] + cost;
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            curr[j + 1] = sub.min(del).min(ins);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[cols]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_ops_and_tie_breaking_parity() -> Result<(), TextError> {
        let res = align_sequences(
            &["a", "b", "c"],
            &["a", "x", "c", "d"],
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?;
        assert_eq!(res.hits, 2);
        assert_eq!(res.substitutions, 1);
        assert_eq!(res.deletions, 0);
        assert_eq!(res.insertions, 1);
        assert_eq!(res.distance(), 2);
        assert!((res.error_rate() - (2.0 / 3.0)).abs() < 1e-12);
        assert_eq!(
            res.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
            vec![
                EditOpType::Equal,
                EditOpType::Substitute,
                EditOpType::Equal,
                EditOpType::Insert,
            ]
        );
        assert_eq!(
            edit_distance(
                &["a", "b", "c"],
                &["a", "x", "c", "d"],
                DEFAULT_MAX_TOKENS,
                DEFAULT_MAX_DP_CELLS,
            )?,
            2
        );
        Ok(())
    }

    #[test]
    fn deterministic_tie_breaking_sub_before_del_before_ins() -> Result<(), TextError> {
        // ["a", "b"] -> ["b", "c"]: optimal distance is 2.
        // Python align_sequences tie-breaking (equal < substitute < delete < insert):
        // At (2,2) "b" vs "c": diag=(1,1)+1=2, del=(1,2)+1=2, ins=(2,1)+1=2 -> substitute wins.
        // At (1,1) "a" vs "b": diag=(0,0)+1=1, del=(0,1)+1=2, ins=(1,0)+1=2 -> substitute wins.
        let res = align_sequences(
            &["a", "b"],
            &["b", "c"],
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?;
        assert_eq!(res.distance(), 2);
        assert_eq!(res.substitutions, 2);
        assert_eq!(res.deletions, 0);
        assert_eq!(res.insertions, 0);
        assert_eq!(
            res.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
            vec![EditOpType::Substitute, EditOpType::Substitute]
        );

        // ["a", "b"] -> ["b"]: distance 1 -> delete "a", equal "b".
        let res2 = align_sequences(
            &["a", "b"],
            &["b"],
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?;
        assert_eq!(
            res2.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
            vec![EditOpType::Delete, EditOpType::Equal]
        );

        // ["a", "a"] -> ["a"]: at (2,1) equal cost 1, del cost 2 -> equal (1,0) then delete (0,0).
        // So ops = [Delete("a"), Equal("a")].
        let res3 = align_sequences(
            &["a", "a"],
            &["a"],
            DEFAULT_MAX_TOKENS,
            DEFAULT_MAX_DP_CELLS,
        )?;
        assert_eq!(
            res3.ops.iter().map(|o| o.op).collect::<Vec<_>>(),
            vec![EditOpType::Delete, EditOpType::Equal]
        );
        Ok(())
    }

    #[test]
    fn empty_sequences_edge_cases() -> Result<(), TextError> {
        let empty: [&str; 0] = [];
        let both = align_sequences(&empty, &empty, 0, 0)?;
        assert_eq!(both.distance(), 0);
        assert!((both.error_rate() - 0.0).abs() < f64::EPSILON);
        assert_eq!(both.ops, Vec::new());

        let ref_empty = align_sequences(&empty, &["сәлем", "әлем"], 10, 0)?;
        assert_eq!(ref_empty.insertions, 2);
        assert!((ref_empty.error_rate() - 1.0).abs() < f64::EPSILON);

        let hyp_empty = align_sequences(&["сәлем", "әлем"], &empty, 10, 0)?;
        assert_eq!(hyp_empty.deletions, 2);
        assert!((hyp_empty.error_rate() - 1.0).abs() < f64::EPSILON);
        Ok(())
    }

    #[test]
    fn dos_bounds_checked_arithmetic() {
        let a = vec!["x"; 11];
        let b = vec!["y"; 5];
        let err = align_sequences(&a, &b, 10, DEFAULT_MAX_DP_CELLS);
        assert!(matches!(err, Err(TextError::SequenceTooLong { .. })));

        let c = vec!["a"; 10];
        let d = vec!["b"; 10];
        let err2 = align_sequences(&c, &d, 100, 50);
        assert!(matches!(
            err2,
            Err(TextError::DpGridExceeded {
                cells: Some(100),
                ..
            })
        ));

        let err3 = edit_distance(&c, &d, 100, 50);
        assert!(matches!(err3, Err(TextError::DpGridExceeded { .. })));
    }
}
