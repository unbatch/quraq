"""Pure-Python optimal Levenshtein sequence alignment with DoS guards.

Produces exact edit counts ``(hits, substitutions, deletions, insertions)`` and
an explicit sequence of aligned ``EditOp`` entries with ``ref_idx`` and
``hyp_idx`` indices required for symmetric Switch-Point WER (``SP-WER``),
adjacent insertion attribution, Intra-Word CS WER (``IW-WER``), and P&C F1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

DEFAULT_MAX_TOKENS: int = 20_000
DEFAULT_MAX_DP_CELLS: int = 25_000_000

EditOpType = Literal["equal", "substitute", "delete", "insert"]

_OP_EQUAL = 0
_OP_SUB = 1
_OP_DEL = 2
_OP_INS = 3


@dataclass(frozen=True, slots=True)
class EditOp:
    """Single aligned operation between a reference sequence and hypothesis sequence."""

    op: EditOpType
    ref_idx: int | None
    hyp_idx: int | None
    ref_token: str | None
    hyp_token: str | None


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    """Optimal Levenshtein alignment result with counts and ordered edit operations."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int
    hyp_len: int
    ops: list[EditOp]

    @property
    def distance(self) -> int:
        """Total Levenshtein edit distance ``S + D + I``."""
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        """Error rate ``(S + D + I) / ref_len`` (``0.0`` if both empty, ``1.0`` if ref empty)."""
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else 1.0
        return self.distance / self.ref_len


def align_sequences(
    ref: Sequence[str],
    hyp: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_dp_cells: int = DEFAULT_MAX_DP_CELLS,
) -> AlignmentResult:
    """Compute optimal Levenshtein alignment between ``ref`` and ``hyp``.

    Uses deterministic tie-breaking (``equal`` < ``substitute`` < ``delete`` < ``insert``)
    and guards against quadratic memory/CPU DoS via ``max_tokens`` and ``max_dp_cells``.

    Raises:
        ValueError: If ``max_tokens``/``max_dp_cells`` is invalid or input lengths exceed bounds.
    """
    if isinstance(max_tokens, bool) or max_tokens < 0:
        raise ValueError(f"max_tokens must be a non-negative int, got {max_tokens!r}")
    if isinstance(max_dp_cells, bool) or max_dp_cells < 0:
        raise ValueError(f"max_dp_cells must be a non-negative int, got {max_dp_cells!r}")

    m = len(ref)
    n = len(hyp)

    if m > max_tokens or n > max_tokens:
        raise ValueError(f"Sequence length exceeds max_tokens={max_tokens} (ref={m}, hyp={n})")

    if m == 0 and n == 0:
        return AlignmentResult(
            hits=0,
            substitutions=0,
            deletions=0,
            insertions=0,
            ref_len=0,
            hyp_len=0,
            ops=[],
        )

    if m == 0:
        return AlignmentResult(
            hits=0,
            substitutions=0,
            deletions=0,
            insertions=n,
            ref_len=0,
            hyp_len=n,
            ops=[EditOp("insert", None, j, None, hyp[j]) for j in range(n)],
        )

    if n == 0:
        return AlignmentResult(
            hits=0,
            substitutions=0,
            deletions=m,
            insertions=0,
            ref_len=m,
            hyp_len=0,
            ops=[EditOp("delete", i, None, ref[i], None) for i in range(m)],
        )

    if m * n > max_dp_cells:
        raise ValueError(f"Alignment grid {m}x{n}={m * n} exceeds max_dp_cells={max_dp_cells}")

    stride = n + 1
    bp = bytearray((m + 1) * stride)
    prev = list(range(stride))
    for j in range(1, stride):
        bp[j] = _OP_INS

    for i in range(1, m + 1):
        curr = [0] * stride
        curr[0] = i
        row_off = i * stride
        bp[row_off] = _OP_DEL
        ref_tok = ref[i - 1]
        for j in range(1, stride):
            is_eq = ref_tok == hyp[j - 1]
            diag_cost = prev[j - 1] + (0 if is_eq else 1)
            del_cost = prev[j] + 1
            ins_cost = curr[j - 1] + 1

            if diag_cost <= del_cost and diag_cost <= ins_cost:
                curr[j] = diag_cost
                bp[row_off + j] = _OP_EQUAL if is_eq else _OP_SUB
            elif del_cost <= ins_cost:
                curr[j] = del_cost
                bp[row_off + j] = _OP_DEL
            else:
                curr[j] = ins_cost
                bp[row_off + j] = _OP_INS
        prev = curr

    ops: list[EditOp] = []
    hits = 0
    subs = 0
    dels = 0
    ins = 0

    i = m
    j = n
    while i > 0 or j > 0:
        code = bp[i * stride + j]
        if code == _OP_EQUAL:
            ops.append(EditOp("equal", i - 1, j - 1, ref[i - 1], hyp[j - 1]))
            hits += 1
            i -= 1
            j -= 1
        elif code == _OP_SUB:
            ops.append(EditOp("substitute", i - 1, j - 1, ref[i - 1], hyp[j - 1]))
            subs += 1
            i -= 1
            j -= 1
        elif code == _OP_DEL:
            ops.append(EditOp("delete", i - 1, None, ref[i - 1], None))
            dels += 1
            i -= 1
        else:
            ops.append(EditOp("insert", None, j - 1, None, hyp[j - 1]))
            ins += 1
            j -= 1

    ops.reverse()
    return AlignmentResult(
        hits=hits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_len=m,
        hyp_len=n,
        ops=ops,
    )


__all__ = [
    "DEFAULT_MAX_DP_CELLS",
    "DEFAULT_MAX_TOKENS",
    "AlignmentResult",
    "EditOp",
    "EditOpType",
    "align_sequences",
]
