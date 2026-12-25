"""CTC greedy & prefix beam search decoding with word timestamps and Rust native bridge.

Designed with zero heavy top-level dependencies (no top-level ``torch`` or ``numpy``
imports): accepts pure-Python nested sequences, NumPy arrays, or PyTorch tensors via
duck-typing. Matches the numerical semantics and anti-DoS bounds of
``crates/quraq-text/src/ctc.rs``, and transparently delegates prefix beam search to
``quraq-text ctc-decode --stdin-json`` when available with seamless pure-Python fallback.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess  # noqa: S404
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from quraq.native import (
    MAX_NATIVE_STDIN_BYTES,
    MAX_NATIVE_STDOUT_BYTES,
    find_native_binary,
)

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Anti-DoS Bounds
# ---------------------------------------------------------------------------

MAX_CTC_FRAMES: int = 10_000
MAX_CTC_VOCAB: int = 65_536
MAX_CTC_CELLS: int = 20_000_000
MAX_BEAM_WIDTH: int = 64
MAX_TOP_K_PER_FRAME: int = 256
DEFAULT_NATIVE_CTC_TIMEOUT_S: float = 30.0
SPM_WORD_BOUNDARY: str = "\u2581"

_NEG_INF: float = float("-inf")
_LOG_PROB_POS_EPS: float = 1e-6
_MIN_FINITE_LOG_PROB: float = -1e6
_NATIVE_CTC_STDIN_CAP_BYTES: int = 16 * 1024 * 1024
_BYTE_FALLBACK_RE: re.Pattern[str] = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_CONTROL_PIECES: frozenset[str] = frozenset({"<unk>", "<s>", "</s>", "<pad>", "<blk>", "<blank>"})
_ASCII_WHITESPACE_BYTES: frozenset[int] = frozenset({0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20})


# ---------------------------------------------------------------------------
# Strict Validation Helpers
# ---------------------------------------------------------------------------


def _has_control_chars(value: str) -> bool:
    return "\x00" in value or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _require_strict_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {result}.")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {type(value).__name__}.")
    return value


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed.")


def _log_add(a: float, b: float) -> float:
    """Numerically stable ``log(exp(a) + exp(b))`` handling ``-inf``."""
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _clamp_prob(log_prob: float) -> float:
    if log_prob >= 0.0:
        return 1.0
    if log_prob == _NEG_INF:
        return 0.0
    val = math.exp(log_prob)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WordTimestamp:
    """Word-level timestamp and aggregated confidence emitted by CTC decoding."""

    word: str
    start_s: float
    end_s: float
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.word, str) or not self.word.strip():
            raise ValueError("word must be a non-empty, non-whitespace string.")
        if "\x00" in self.word:
            raise ValueError("word must not contain NUL characters.")
        start_val = _require_finite_float(self.start_s, "start_s", min_value=0.0)
        end_val = _require_finite_float(self.end_s, "end_s", min_value=start_val)
        conf_val = _require_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )
        object.__setattr__(self, "start_s", start_val)
        object.__setattr__(self, "end_s", end_val)
        object.__setattr__(self, "confidence", conf_val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "word": self.word,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class CtcDecodedUtterance:
    """Complete CTC decoded utterance with tokens, text, score, word timestamps, and N-best."""

    token_ids: tuple[int, ...]
    text: str
    score: float
    mean_token_confidence: float
    words: tuple[WordTimestamp, ...]
    nbest: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.token_ids, tuple):
            raise ValueError(f"token_ids must be a tuple[int, ...], got {type(self.token_ids)}.")
        validated_ids = tuple(
            _require_strict_int(tid, f"token_ids[{idx}]", min_value=0)
            for idx, tid in enumerate(self.token_ids)
        )
        if not isinstance(self.text, str):
            raise ValueError(f"text must be a str, got {type(self.text).__name__}.")
        score_val = _require_finite_float(self.score, "score")
        mean_conf_val = _require_finite_float(
            self.mean_token_confidence,
            "mean_token_confidence",
            min_value=0.0,
            max_value=1.0,
        )
        if not isinstance(self.words, tuple):
            raise ValueError(f"words must be a tuple[WordTimestamp, ...], got {type(self.words)}.")
        for idx, word in enumerate(self.words):
            if not isinstance(word, WordTimestamp):
                raise ValueError(
                    f"words[{idx}] must be a WordTimestamp, got {type(word).__name__}."
                )
        if not isinstance(self.nbest, tuple):
            raise ValueError(
                f"nbest must be a tuple[tuple[str, float], ...], got {type(self.nbest)}."
            )
        validated_nbest: list[tuple[str, float]] = []
        for idx, entry in enumerate(self.nbest):
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError(f"nbest[{idx}] must be a 2-tuple of (str, float).")
            hyp_text, hyp_score = entry
            if not isinstance(hyp_text, str):
                raise ValueError(f"nbest[{idx}][0] must be a str, got {type(hyp_text).__name__}.")
            validated_nbest.append((hyp_text, _require_finite_float(hyp_score, f"nbest[{idx}][1]")))

        object.__setattr__(self, "token_ids", validated_ids)
        object.__setattr__(self, "score", score_val)
        object.__setattr__(self, "mean_token_confidence", mean_conf_val)
        object.__setattr__(self, "nbest", tuple(validated_nbest))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "token_ids": list(self.token_ids),
            "text": self.text,
            "score": self.score,
            "mean_token_confidence": self.mean_token_confidence,
            "words": [w.to_dict() for w in self.words],
            "nbest": [[txt, sc] for txt, sc in self.nbest],
        }


# ---------------------------------------------------------------------------
# Vocabulary & Tensor Normalization
# ---------------------------------------------------------------------------


def extract_spm_vocab(tokenizer: Any, vocab_size: int) -> list[str]:
    """Extract ``[id_to_piece(i) for i in range(vocab_size)]`` from a SentencePiece tokenizer."""
    size = _require_strict_int(vocab_size, "vocab_size", min_value=1, max_value=MAX_CTC_VOCAB)
    id_to_piece = getattr(tokenizer, "id_to_piece", None)
    if not callable(id_to_piece):
        raise ValueError(
            f"tokenizer of type {type(tokenizer).__name__} lacks a callable id_to_piece()."
        )

    get_piece_size = getattr(tokenizer, "get_piece_size", None)
    if callable(get_piece_size):
        actual_size = get_piece_size()
        if (
            isinstance(actual_size, int)
            and not isinstance(actual_size, bool)
            and size > actual_size
        ):
            raise ValueError(
                f"Requested vocab_size={size} exceeds tokenizer get_piece_size()={actual_size}."
            )

    pieces: list[str] = []
    for idx in range(size):
        piece = id_to_piece(idx)
        if not isinstance(piece, str):
            raise ValueError(
                f"tokenizer.id_to_piece({idx}) returned {type(piece).__name__}, expected str."
            )
        pieces.append(piece)
    return pieces


def _validate_vocab(vocab: Sequence[str]) -> list[str]:
    if isinstance(vocab, (str, bytes, bytearray)) or not isinstance(vocab, Sequence):
        raise ValueError(f"vocab must be a sequence of strings, got {type(vocab).__name__}.")
    if len(vocab) == 0:
        raise ValueError("vocab must be non-empty.")
    if len(vocab) > MAX_CTC_VOCAB:
        raise ValueError(f"vocab length ({len(vocab)}) exceeds MAX_CTC_VOCAB={MAX_CTC_VOCAB}.")
    result: list[str] = []
    for idx, piece in enumerate(vocab):
        if not isinstance(piece, str):
            raise ValueError(f"vocab[{idx}] must be a str, got {type(piece).__name__}.")
        result.append(piece)
    return result


def _extract_2d_log_probs(
    logits_or_log_probs: Any,
    vocab: Sequence[str],
    *,
    blank_id: int,
    is_log_probs: bool,
) -> tuple[list[list[float]], list[str], int]:
    """Validate 2D ``(T, V)`` matrix, enforce anti-DoS bounds, and return log-probabilities."""
    vocab_list = _validate_vocab(vocab)
    blank = _require_strict_int(blank_id, "blank_id", min_value=0)
    is_lp = _require_bool(is_log_probs, "is_log_probs")

    # Early O(1) shape & dimensionality checks for NumPy arrays and PyTorch tensors
    # before calling .tolist() to prevent DoS memory blowups.
    shape_attr = getattr(logits_or_log_probs, "shape", None)
    if shape_attr is not None:
        shape_tuple = tuple(int(dim) for dim in shape_attr)
        if len(shape_tuple) != 2:
            raise ValueError(f"logits_or_log_probs must be 2D (T, V), got shape {shape_tuple}.")
        num_frames, num_classes = shape_tuple
        if num_frames > MAX_CTC_FRAMES:
            raise ValueError(f"Frame count ({num_frames}) exceeds MAX_CTC_FRAMES={MAX_CTC_FRAMES}.")
        if num_classes < 1 or num_classes > MAX_CTC_VOCAB:
            raise ValueError(
                f"Vocab/class dimension ({num_classes}) must be in [1, {MAX_CTC_VOCAB}]."
            )
        if num_frames * num_classes > MAX_CTC_CELLS:
            raise ValueError(
                f"CTC matrix cells ({num_frames} * {num_classes} = {num_frames * num_classes}) "
                f"exceeds MAX_CTC_CELLS={MAX_CTC_CELLS}."
            )

    raw_rows: Any
    if hasattr(logits_or_log_probs, "detach"):
        raw_rows = logits_or_log_probs.detach().cpu().tolist()
    elif hasattr(logits_or_log_probs, "tolist"):
        raw_rows = logits_or_log_probs.tolist()
    else:
        if isinstance(logits_or_log_probs, (str, bytes, bytearray)) or not isinstance(
            logits_or_log_probs, Sequence
        ):
            raise ValueError(
                "logits_or_log_probs must be a 2D sequence, numpy array, or torch tensor, "
                f"got {type(logits_or_log_probs).__name__}."
            )
        raw_rows = logits_or_log_probs

    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes, bytearray)):
        raise ValueError("logits_or_log_probs must be 2D (T, V).")

    num_frames = len(raw_rows)
    if num_frames > MAX_CTC_FRAMES:
        raise ValueError(f"Frame count ({num_frames}) exceeds MAX_CTC_FRAMES={MAX_CTC_FRAMES}.")

    if num_frames == 0:
        if blank > len(vocab_list):
            raise ValueError(f"blank_id ({blank}) exceeds vocab length ({len(vocab_list)}).")
        return [], vocab_list, blank

    first_row = raw_rows[0]
    if isinstance(first_row, (str, bytes, bytearray)) or not isinstance(first_row, Sequence):
        raise ValueError("logits_or_log_probs must be 2D (T, V); row 0 is not a sequence.")
    num_classes = len(first_row)
    if num_classes < 1:
        raise ValueError("logits_or_log_probs must have at least 1 class column (V >= 1).")
    if num_classes > MAX_CTC_VOCAB:
        raise ValueError(
            f"Vocab/class dimension ({num_classes}) exceeds MAX_CTC_VOCAB={MAX_CTC_VOCAB}."
        )
    if num_frames * num_classes > MAX_CTC_CELLS:
        raise ValueError(
            f"CTC matrix cells ({num_frames} * {num_classes} = {num_frames * num_classes}) "
            f"exceeds MAX_CTC_CELLS={MAX_CTC_CELLS}."
        )
    if blank >= num_classes:
        raise ValueError(f"blank_id ({blank}) must be < num_classes ({num_classes}).")

    # Support both vocab including blank (len(vocab) == V) and SentencePiece vocab
    # excluding appended blank at index vocab_size (len(vocab) == V - 1 and blank_id == V - 1).
    valid_vocab_len = len(vocab_list) == num_classes or (
        len(vocab_list) + 1 == num_classes and blank == len(vocab_list)
    )
    if not valid_vocab_len:
        raise ValueError(
            f"vocab length ({len(vocab_list)}) is incompatible with logits class dimension "
            f"({num_classes}) and blank_id ({blank}); expected len(vocab) == V or "
            "len(vocab) == V - 1 with blank_id == len(vocab)."
        )

    log_probs: list[list[float]] = []
    for t_idx, row in enumerate(raw_rows):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ValueError(f"logits_or_log_probs[{t_idx}] must be a 1D sequence.")
        if len(row) != num_classes:
            raise ValueError(
                f"Jagged logits_or_log_probs at frame {t_idx}: expected {num_classes} "
                f"columns, got {len(row)}."
            )

        vals: list[float] = []
        max_v = _NEG_INF
        for v_idx, raw_val in enumerate(row):
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(
                    f"logits_or_log_probs[{t_idx}][{v_idx}] must be a finite number, "
                    f"got {type(raw_val).__name__}."
                )
            fval = float(raw_val)
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite logit/log_prob at [{t_idx}][{v_idx}]: {raw_val!r}.")
            vals.append(fval)
            if fval > max_v:
                max_v = fval

        if is_lp:
            clamped_lp: list[float] = []
            for v_idx, fval in enumerate(vals):
                if fval > _LOG_PROB_POS_EPS:
                    raise ValueError(
                        f"Log-probability at [{t_idx}][{v_idx}] must be <= 0.0 "
                        f"(tolerance {_LOG_PROB_POS_EPS:g}), got {fval!r}."
                    )
                clamped_lp.append(max(_MIN_FINITE_LOG_PROB, min(0.0, fval)))
            log_probs.append(clamped_lp)
        else:
            sum_exp = math.fsum(math.exp(v - max_v) for v in vals)
            log_norm = max_v + math.log(sum_exp)
            log_probs.append([max(_MIN_FINITE_LOG_PROB, min(0.0, v - log_norm)) for v in vals])

    return log_probs, vocab_list, blank


# ---------------------------------------------------------------------------
# SentencePiece Piece & Byte-Fallback Word Reconstruction
# ---------------------------------------------------------------------------


def _normalize_hotwords(
    hotwords: Mapping[str, float] | None,
    hotword_weight: float,
) -> tuple[dict[tuple[str, ...], float], dict[str, float], float]:
    """Validate hotwords and split into normalized multi-word phrases and single-word boosts."""
    weight = _require_finite_float(hotword_weight, "hotword_weight", min_value=0.0)
    if hotwords is None:
        return {}, {}, weight
    if not isinstance(hotwords, Mapping):
        raise ValueError(
            f"hotwords must be a mapping[str, float] or None, got {type(hotwords).__name__}."
        )
    phrase_boosts: dict[tuple[str, ...], float] = {}
    single_boosts: dict[str, float] = {}
    for raw_key, raw_boost in hotwords.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("hotwords keys must be non-empty strings.")
        if _has_control_chars(raw_key):
            raise ValueError(f"hotwords key {raw_key!r} must not contain control characters.")
        boost = _require_finite_float(raw_boost, f"hotwords[{raw_key!r}]")
        tokens = tuple(tok for tok in raw_key.strip().lower().split() if tok)
        if not tokens:
            raise ValueError("hotwords keys must contain at least one non-whitespace token.")
        if len(tokens) == 1:
            single_boosts[tokens[0]] = boost
        else:
            phrase_boosts[tokens] = boost
    return phrase_boosts, single_boosts, weight


def decode_spm_pieces_with_timestamps(
    token_ids_and_spans: Sequence[tuple[int, int, int, float]],
    vocab: Sequence[str],
    frame_duration_s: float,
) -> tuple[str, tuple[WordTimestamp, ...]]:
    """Reconstruct UTF-8 text and word-level timestamps from SentencePiece token spans.

    Handles SentencePiece ``\\u2581`` (``▁``) word boundaries and ``<0xXX>`` UTF-8
    byte-fallback tokens losslessly for valid multi-byte UTF-8 sequences (such as
    Kazakh/Russian Cyrillic) and safely (via UTF-8 replacement) for malformed byte runs.

    Args:
        token_ids_and_spans: Sequence of ``(token_id, start_frame, end_frame, confidence)``.
        vocab: Token-ID to SentencePiece piece table.
        frame_duration_s: Duration of one encoder output frame in seconds (e.g. ``0.08``
            for 12.5 Hz FastConformer).

    Returns:
        ``(text, words)`` where ``words`` is a tuple of :class:`WordTimestamp`.
    """
    vocab_list = _validate_vocab(vocab)
    frame_dur = _require_finite_float(
        frame_duration_s, "frame_duration_s", min_value=0.0, strict_min=True
    )
    if isinstance(token_ids_and_spans, (str, bytes, bytearray)) or not isinstance(
        token_ids_and_spans, Sequence
    ):
        raise ValueError(
            "token_ids_and_spans must be a sequence of (token_id, start_frame, end_frame, conf)."
        )

    words: list[WordTimestamp] = []
    cur_bytes = bytearray()
    cur_start: int | None = None
    cur_end: int | None = None
    cur_confs: list[float] = []

    def _flush_word() -> None:
        nonlocal cur_start, cur_end
        if not cur_bytes:
            cur_start = None
            cur_end = None
            cur_confs.clear()
            return
        decoded = cur_bytes.decode("utf-8", errors="replace").replace("\x00", "").strip()
        if decoded and cur_start is not None and cur_end is not None and cur_confs:
            mean_conf = math.fsum(cur_confs) / float(len(cur_confs))
            mean_conf = min(1.0, max(0.0, mean_conf))
            words.append(
                WordTimestamp(
                    word=decoded,
                    start_s=float(cur_start) * frame_dur,
                    end_s=float(cur_end) * frame_dur,
                    confidence=mean_conf,
                )
            )
        cur_bytes.clear()
        cur_start = None
        cur_end = None
        cur_confs.clear()

    def _append_bytes(raw: bytes, start_f: int, end_f: int, conf: float) -> None:
        nonlocal cur_start, cur_end
        if not raw:
            return
        cur_bytes.extend(raw)
        cur_start = start_f if cur_start is None else min(cur_start, start_f)
        cur_end = end_f if cur_end is None else max(cur_end, end_f)
        cur_confs.append(conf)

    for idx, item in enumerate(token_ids_and_spans):
        if not isinstance(item, (tuple, list)) or len(item) != 4:
            raise ValueError(
                f"token_ids_and_spans[{idx}] must be a 4-tuple "
                "(token_id, start_frame, end_frame, confidence)."
            )
        tok_id = _require_strict_int(
            item[0], f"token_ids_and_spans[{idx}][0]", min_value=0, max_value=len(vocab_list) - 1
        )
        start_f = _require_strict_int(item[1], f"token_ids_and_spans[{idx}][1]", min_value=0)
        end_f = _require_strict_int(item[2], f"token_ids_and_spans[{idx}][2]", min_value=start_f)
        conf = _require_finite_float(
            item[3], f"token_ids_and_spans[{idx}][3]", min_value=0.0, max_value=1.0
        )

        piece = vocab_list[tok_id]
        if not piece or piece in _CONTROL_PIECES:
            continue

        byte_match = _BYTE_FALLBACK_RE.fullmatch(piece)
        if byte_match is not None:
            byte_val = int(byte_match.group(1), 16)
            if byte_val == 0x00:
                continue
            if byte_val in _ASCII_WHITESPACE_BYTES:
                _flush_word()
            else:
                _append_bytes(bytes((byte_val,)), start_f, end_f, conf)
            continue

        # Normalize SentencePiece boundary markers and spaces to split cleanly into words.
        normalized = piece.replace(SPM_WORD_BOUNDARY, " ")
        segments = normalized.split(" ")
        for seg_idx, segment in enumerate(segments):
            if seg_idx > 0:
                _flush_word()
            if segment:
                _append_bytes(segment.encode("utf-8"), start_f, end_f, conf)

    _flush_word()
    text = " ".join(w.word for w in words)
    return text, tuple(words)


def _decode_prefix_words_fast(prefix: tuple[int, ...], vocab_list: list[str]) -> list[str]:
    """Fast token-ID-only SentencePiece + byte-fallback word decoder for beam scoring."""
    words: list[str] = []
    cur_bytes = bytearray()

    def _flush() -> None:
        if cur_bytes:
            decoded = cur_bytes.decode("utf-8", errors="replace").replace("\x00", "").strip()
            if decoded:
                words.append(decoded)
            cur_bytes.clear()

    for tok_id in prefix:
        piece = vocab_list[tok_id]
        if not piece or piece in _CONTROL_PIECES:
            continue
        byte_match = _BYTE_FALLBACK_RE.fullmatch(piece)
        if byte_match is not None:
            byte_val = int(byte_match.group(1), 16)
            if byte_val == 0x00:
                continue
            if byte_val in _ASCII_WHITESPACE_BYTES:
                _flush()
            else:
                cur_bytes.append(byte_val)
            continue
        normalized = piece.replace(SPM_WORD_BOUNDARY, " ")
        segments = normalized.split(" ")
        for seg_idx, segment in enumerate(segments):
            if seg_idx > 0:
                _flush()
            if segment:
                cur_bytes.extend(segment.encode("utf-8"))

    _flush()
    return words


def _compute_hotword_bonus(
    words_lower: list[str],
    phrase_boosts: dict[tuple[str, ...], float],
    single_boosts: dict[str, float],
    hotword_weight: float,
) -> float:
    """Compute pure-function hotword boost for a decoded word list (no double-counting)."""
    if hotword_weight == 0.0 or not words_lower or (not single_boosts and not phrase_boosts):
        return 0.0

    total_boost = 0.0
    if single_boosts:
        for word in words_lower:
            exact = single_boosts.get(word)
            if exact is not None:
                total_boost += exact
                continue
            # Support Kazakh/Canon-B hyphenated stems (e.g., "kaspi-ден" matching "kaspi").
            hyphen_pos = word.find("-")
            if hyphen_pos > 0:
                stem_boost = single_boosts.get(word[:hyphen_pos])
                if stem_boost is not None:
                    total_boost += stem_boost

    if phrase_boosts:
        n_words = len(words_lower)
        for phrase_tokens, boost in phrase_boosts.items():
            plen = len(phrase_tokens)
            if plen > n_words:
                continue
            for idx in range(n_words - plen + 1):
                matched = True
                for offset in range(plen):
                    w = words_lower[idx + offset]
                    target = phrase_tokens[offset]
                    if w == target:
                        continue
                    if offset == plen - 1 and w.startswith(target + "-"):
                        continue
                    matched = False
                    break
                if matched:
                    total_boost += boost

    return hotword_weight * total_boost


# ---------------------------------------------------------------------------
# Greedy CTC Decoding with Word Timestamps
# ---------------------------------------------------------------------------


def _ctc_greedy_decode_prepared(
    log_probs: list[list[float]],
    vocab_list: list[str],
    *,
    blank: int,
    frame_duration_s: float,
) -> CtcDecodedUtterance:
    """Run greedy CTC argmax collapse on pre-validated log-probabilities."""
    if not log_probs:
        return CtcDecodedUtterance(
            token_ids=(),
            text="",
            score=0.0,
            mean_token_confidence=0.0,
            words=(),
            nbest=(("", 0.0),),
        )

    total_score = 0.0
    spans: list[tuple[int, int, int, float]] = []
    prev_id: int | None = None

    for t_idx, frame_lp in enumerate(log_probs):
        best_id = 0
        best_lp = frame_lp[0]
        for v_idx in range(1, len(frame_lp)):
            val = frame_lp[v_idx]
            if val > best_lp:
                best_lp = val
                best_id = v_idx
        total_score += best_lp

        if best_id != blank:
            prob = _clamp_prob(best_lp)
            if best_id == prev_id and spans:
                prev_tok, prev_start, _prev_end, prev_conf = spans[-1]
                spans[-1] = (prev_tok, prev_start, t_idx + 1, max(prev_conf, prob))
            else:
                spans.append((best_id, t_idx, t_idx + 1, prob))
        prev_id = best_id

    token_ids = tuple(s[0] for s in spans)
    mean_conf = (
        min(1.0, max(0.0, math.fsum(s[3] for s in spans) / float(len(spans)))) if spans else 0.0
    )
    text, words = decode_spm_pieces_with_timestamps(spans, vocab_list, frame_duration_s)

    return CtcDecodedUtterance(
        token_ids=token_ids,
        text=text,
        score=total_score,
        mean_token_confidence=mean_conf,
        words=words,
        nbest=((text, total_score),),
    )


def ctc_greedy_decode_with_timestamps(
    logits_or_log_probs: Any,
    vocab: Sequence[str],
    *,
    blank_id: int,
    frame_duration_s: float = 0.08,
    is_log_probs: bool = False,
) -> CtcDecodedUtterance:
    """Greedy CTC decoding with frame-span collapse and word-level timestamps."""
    frame_dur = _require_finite_float(
        frame_duration_s, "frame_duration_s", min_value=0.0, strict_min=True
    )
    log_probs, vocab_list, blank = _extract_2d_log_probs(
        logits_or_log_probs,
        vocab,
        blank_id=blank_id,
        is_log_probs=is_log_probs,
    )
    return _ctc_greedy_decode_prepared(
        log_probs,
        vocab_list,
        blank=blank,
        frame_duration_s=frame_dur,
    )


# ---------------------------------------------------------------------------
# Pure-Python CTC Prefix Beam Search
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _BeamState:
    p_b: float = _NEG_INF
    p_nb: float = _NEG_INF
    best_b_score: float = _NEG_INF
    best_nb_score: float = _NEG_INF
    spans_b: tuple[tuple[int, int, int, float], ...] = ()
    spans_nb: tuple[tuple[int, int, int, float], ...] = ()

    def total_log_prob(self) -> float:
        return _log_add(self.p_b, self.p_nb)

    def best_spans(self) -> tuple[tuple[int, int, int, float], ...]:
        if self.best_b_score >= self.best_nb_score:
            return self.spans_b
        return self.spans_nb


def _ctc_prefix_beam_decode_python(
    log_probs: list[list[float]],
    vocab_list: list[str],
    *,
    blank: int,
    beam_width: int,
    top_k_per_frame: int,
    frame_duration_s: float,
    phrase_boosts: dict[tuple[str, ...], float],
    single_boosts: dict[str, float],
    hotword_weight: float,
) -> CtcDecodedUtterance:
    if not log_probs:
        return CtcDecodedUtterance(
            token_ids=(),
            text="",
            score=0.0,
            mean_token_confidence=0.0,
            words=(),
            nbest=(("", 0.0),),
        )

    num_classes = len(log_probs[0])
    non_blank_ids = [idx for idx in range(num_classes) if idx != blank]
    eff_top_k = min(top_k_per_frame, len(non_blank_ids))
    use_hotwords = hotword_weight > 0.0 and bool(phrase_boosts or single_boosts)
    hw_bonus_cache: dict[tuple[int, ...], float] = {(): 0.0}

    def _prefix_hw_bonus(prefix: tuple[int, ...]) -> float:
        if not use_hotwords:
            return 0.0
        cached = hw_bonus_cache.get(prefix)
        if cached is not None:
            return cached
        words = _decode_prefix_words_fast(prefix, vocab_list)
        bonus = _compute_hotword_bonus(
            [w.lower() for w in words],
            phrase_boosts,
            single_boosts,
            hotword_weight,
        )
        hw_bonus_cache[prefix] = bonus
        return bonus

    beam: dict[tuple[int, ...], _BeamState] = {
        (): _BeamState(p_b=0.0, p_nb=_NEG_INF, best_b_score=0.0, best_nb_score=_NEG_INF)
    }

    for t_idx, frame_lp in enumerate(log_probs):
        # Select top-k non-blank token indices by log-probability (deterministic tie-break).
        if eff_top_k >= len(non_blank_ids):
            non_blank_candidates = non_blank_ids
        else:
            non_blank_candidates = sorted(
                non_blank_ids,
                key=lambda idx: (-frame_lp[idx], idx),
            )[:eff_top_k]

        lp_blank = frame_lp[blank]
        next_beam: dict[tuple[int, ...], _BeamState] = {}

        for prefix, state in beam.items():
            p_total = state.total_log_prob()
            if p_total == _NEG_INF:
                continue

            # 1. Blank extension (always evaluated for every active beam hypothesis).
            same_entry = next_beam.get(prefix)
            if same_entry is None:
                same_entry = _BeamState()
                next_beam[prefix] = same_entry
            same_entry.p_b = _log_add(same_entry.p_b, p_total + lp_blank)

            if state.best_b_score >= state.best_nb_score:
                cand_b_score = state.best_b_score + lp_blank
                cand_b_spans = state.spans_b
            else:
                cand_b_score = state.best_nb_score + lp_blank
                cand_b_spans = state.spans_nb
            if cand_b_score > same_entry.best_b_score:
                same_entry.best_b_score = cand_b_score
                same_entry.spans_b = cand_b_spans

            # 2. Non-blank extensions over top-k candidates.
            last_tok = prefix[-1] if prefix else None
            for tok_id in non_blank_candidates:
                lp_tok = frame_lp[tok_id]
                prob_tok = _clamp_prob(lp_tok)

                if tok_id == last_tok:
                    # 2a. Repeated emission without intervening blank -> same prefix.
                    if state.p_nb > _NEG_INF:
                        same_entry.p_nb = _log_add(same_entry.p_nb, state.p_nb + lp_tok)
                        cand_rep_score = state.best_nb_score + lp_tok
                        if cand_rep_score > same_entry.best_nb_score and state.spans_nb:
                            prev_t, prev_s, _prev_e, prev_c = state.spans_nb[-1]
                            updated_spans = (
                                *state.spans_nb[:-1],
                                (prev_t, prev_s, t_idx + 1, max(prev_c, prob_tok)),
                            )
                            same_entry.best_nb_score = cand_rep_score
                            same_entry.spans_nb = updated_spans

                    # 2b. Repeated token separated by a blank -> prefix + (tok_id,).
                    if state.p_b > _NEG_INF:
                        ext_prefix = (*prefix, tok_id)
                        ext_entry = next_beam.get(ext_prefix)
                        if ext_entry is None:
                            ext_entry = _BeamState()
                            next_beam[ext_prefix] = ext_entry
                        ext_entry.p_nb = _log_add(ext_entry.p_nb, state.p_b + lp_tok)
                        cand_ext_score = state.best_b_score + lp_tok
                        if cand_ext_score > ext_entry.best_nb_score:
                            ext_entry.best_nb_score = cand_ext_score
                            ext_entry.spans_nb = (
                                *state.spans_b,
                                (tok_id, t_idx, t_idx + 1, prob_tok),
                            )
                else:
                    # 2c. Distinct non-blank token -> prefix + (tok_id,).
                    ext_prefix = (*prefix, tok_id)
                    ext_entry = next_beam.get(ext_prefix)
                    if ext_entry is None:
                        ext_entry = _BeamState()
                        next_beam[ext_prefix] = ext_entry
                    ext_entry.p_nb = _log_add(ext_entry.p_nb, p_total + lp_tok)

                    if state.best_b_score >= state.best_nb_score:
                        base_score = state.best_b_score
                        base_spans = state.spans_b
                    else:
                        base_score = state.best_nb_score
                        base_spans = state.spans_nb
                    cand_ext_score = base_score + lp_tok
                    if cand_ext_score > ext_entry.best_nb_score:
                        ext_entry.best_nb_score = cand_ext_score
                        ext_entry.spans_nb = (
                            *base_spans,
                            (tok_id, t_idx, t_idx + 1, prob_tok),
                        )

        ranked = sorted(
            next_beam.items(),
            key=lambda kv: (-(kv[1].total_log_prob() + _prefix_hw_bonus(kv[0])), kv[0]),
        )
        beam = dict(ranked[:beam_width])
        if use_hotwords:
            # Keep hotword bonus cache bounded to O(beam_width) active prefixes.
            hw_bonus_cache = {k: hw_bonus_cache[k] for k in beam if k in hw_bonus_cache}

    final_ranked = sorted(
        beam.items(),
        key=lambda kv: (-(kv[1].total_log_prob() + _prefix_hw_bonus(kv[0])), kv[0]),
    )

    best_prefix, best_state = final_ranked[0]
    best_score = best_state.total_log_prob() + _prefix_hw_bonus(best_prefix)
    best_spans = best_state.best_spans()
    best_text, best_words = decode_spm_pieces_with_timestamps(
        best_spans, vocab_list, frame_duration_s
    )
    mean_conf = (
        min(1.0, max(0.0, math.fsum(s[3] for s in best_spans) / float(len(best_spans))))
        if best_spans
        else 0.0
    )

    nbest_list: list[tuple[str, float]] = []
    seen_texts: set[str] = set()
    for prefix, state in final_ranked:
        hyp_score = state.total_log_prob() + _prefix_hw_bonus(prefix)
        if prefix == best_prefix:
            hyp_text = best_text
        else:
            hyp_text = " ".join(_decode_prefix_words_fast(prefix, vocab_list))
        if hyp_text not in seen_texts:
            seen_texts.add(hyp_text)
            nbest_list.append((hyp_text, hyp_score))

    return CtcDecodedUtterance(
        token_ids=best_prefix,
        text=best_text,
        score=best_score,
        mean_token_confidence=mean_conf,
        words=best_words,
        nbest=tuple(nbest_list),
    )


# ---------------------------------------------------------------------------
# Native Rust Bridge (`quraq-text ctc-decode --stdin-json`)
# ---------------------------------------------------------------------------


def _parse_native_ctc_payload(
    payload: Any,
    *,
    vocab_size: int,
    blank_id: int,
) -> CtcDecodedUtterance:
    """Strictly validate JSON returned by ``quraq-text ctc-decode --stdin-json``."""
    if not isinstance(payload, dict):
        raise ValueError(
            f"Native ctc-decode output must be a JSON object, got {type(payload).__name__}."
        )

    raw_token_ids = payload.get("token_ids")
    if not isinstance(raw_token_ids, list):
        raise ValueError("Native ctc-decode output missing 'token_ids' list.")
    token_ids: list[int] = []
    for idx, raw_tid in enumerate(raw_token_ids):
        tid = _require_strict_int(
            raw_tid, f"token_ids[{idx}]", min_value=0, max_value=vocab_size - 1
        )
        if tid == blank_id:
            raise ValueError(f"Native ctc-decode emitted blank_id={blank_id} in token_ids[{idx}].")
        token_ids.append(tid)

    raw_text = payload.get("text")
    if not isinstance(raw_text, str):
        raise ValueError("Native ctc-decode output missing 'text' string.")
    score = _require_finite_float(payload.get("score"), "score")
    mean_conf = _require_finite_float(
        payload.get("mean_token_confidence"),
        "mean_token_confidence",
        min_value=0.0,
        max_value=1.0,
    )

    raw_words = payload.get("words")
    if not isinstance(raw_words, list):
        raise ValueError("Native ctc-decode output missing 'words' list.")
    words: list[WordTimestamp] = []
    prev_start = 0.0
    for idx, raw_w in enumerate(raw_words):
        if not isinstance(raw_w, dict):
            raise ValueError(f"Native ctc-decode words[{idx}] must be a JSON object.")
        wt = WordTimestamp(
            word=raw_w.get("word"),  # type: ignore[arg-type]
            start_s=raw_w.get("start_s"),  # type: ignore[arg-type]
            end_s=raw_w.get("end_s"),  # type: ignore[arg-type]
            confidence=raw_w.get("confidence"),  # type: ignore[arg-type]
        )
        if wt.start_s < prev_start:
            raise ValueError(
                f"Native ctc-decode words[{idx}].start_s={wt.start_s} "
                f"precedes previous {prev_start}."
            )
        prev_start = wt.start_s
        words.append(wt)

    raw_nbest = payload.get("nbest")
    if not isinstance(raw_nbest, list):
        raise ValueError("Native ctc-decode output missing 'nbest' list.")
    nbest: list[tuple[str, float]] = []
    for idx, raw_hyp in enumerate(raw_nbest):
        if isinstance(raw_hyp, list) and len(raw_hyp) == 2:
            hyp_text, hyp_score = raw_hyp[0], raw_hyp[1]
        elif isinstance(raw_hyp, dict):
            hyp_text, hyp_score = raw_hyp.get("text"), raw_hyp.get("score")
        else:
            raise ValueError(f"Native ctc-decode nbest[{idx}] must be [text, score] or object.")
        if not isinstance(hyp_text, str):
            raise ValueError(f"Native ctc-decode nbest[{idx}] text must be a string.")
        nbest.append((hyp_text, _require_finite_float(hyp_score, f"nbest[{idx}].score")))

    return CtcDecodedUtterance(
        token_ids=tuple(token_ids),
        text=raw_text,
        score=score,
        mean_token_confidence=mean_conf,
        words=tuple(words),
        nbest=tuple(nbest),
    )


def _try_native_ctc_prefix_beam_decode(
    log_probs: list[list[float]],
    vocab_list: list[str],
    *,
    blank: int,
    beam_width: int,
    top_k_per_frame: int,
    frame_duration_s: float,
    hotwords: Mapping[str, float] | None,
    hotword_weight: float,
) -> CtcDecodedUtterance | None:
    """Attempt native ``quraq-text ctc-decode --stdin-json``; return ``None`` on fallback."""
    binary = find_native_binary("quraq-text")
    if binary is None:
        return None

    num_classes = len(log_probs[0]) if log_probs else len(vocab_list)
    wire_vocab = (
        [*vocab_list, "<blk>"]
        if len(vocab_list) + 1 == num_classes and blank == len(vocab_list)
        else vocab_list
    )

    request_body: dict[str, Any] = {
        "log_probs": log_probs,
        "vocab": wire_vocab,
        "blank_id": blank,
        "beam_width": beam_width,
        "top_k_per_frame": top_k_per_frame,
        "frame_duration_s": frame_duration_s,
        "is_log_probs": True,
        "hotword_weight": hotword_weight,
    }
    if hotwords is not None and hotword_weight > 0.0:
        hw_entries: list[dict[str, Any]] = []
        for raw_key, raw_boost in hotwords.items():
            cleaned = raw_key.strip()
            if any(ch.isspace() for ch in cleaned):
                # Multi-word phrases are handled by the pure-Python decoder.
                return None
            hw_entries.append(
                {
                    "canonical": cleaned,
                    "aliases": [],
                    "boost": float(raw_boost),
                    "hyphenate_suffix": True,
                }
            )
        if hw_entries:
            request_body["hotwords"] = hw_entries

    payload = json.dumps(request_body, ensure_ascii=False, allow_nan=False)
    stdin_limit = min(MAX_NATIVE_STDIN_BYTES, _NATIVE_CTC_STDIN_CAP_BYTES)
    if len(payload.encode("utf-8")) > stdin_limit:
        LOGGER.debug(
            "Skipping native quraq-text ctc-decode: payload exceeds %d bytes.",
            stdin_limit,
        )
        return None

    try:
        proc = subprocess.run(  # noqa: S603
            [str(binary), "ctc-decode", "--stdin-json"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=DEFAULT_NATIVE_CTC_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.debug("Native quraq-text ctc-decode unavailable (%s); falling back to Python.", exc)
        return None

    if proc.returncode != 0:
        LOGGER.debug(
            "Native quraq-text ctc-decode exited with code %d; falling back to Python.",
            proc.returncode,
        )
        return None

    stdout = proc.stdout
    if len(stdout.encode("utf-8")) > MAX_NATIVE_STDOUT_BYTES:
        LOGGER.warning(
            "Native quraq-text ctc-decode stdout exceeded MAX_NATIVE_STDOUT_BYTES=%d; "
            "falling back to Python.",
            MAX_NATIVE_STDOUT_BYTES,
        )
        return None

    try:
        parsed = json.loads(stdout, parse_constant=_reject_json_constant)
        return _parse_native_ctc_payload(
            parsed,
            vocab_size=len(vocab_list),
            blank_id=blank,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        LOGGER.warning(
            "Native quraq-text ctc-decode returned invalid JSON/payload (%s); "
            "falling back to Python.",
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# Public CTC Prefix Beam Search API
# ---------------------------------------------------------------------------


def ctc_prefix_beam_decode(
    logits_or_log_probs: Any,
    vocab: Sequence[str],
    *,
    blank_id: int,
    beam_width: int = 8,
    top_k_per_frame: int = 16,
    frame_duration_s: float = 0.08,
    is_log_probs: bool = False,
    hotwords: Mapping[str, float] | None = None,
    hotword_weight: float = 0.0,
    prefer_native: bool = True,
) -> CtcDecodedUtterance:
    """Decode CTC logits/log-probs with prefix beam search, word timestamps, and hotwords.

    When ``prefer_native=True`` and a ``quraq-text`` binary supporting ``ctc-decode``
    is discovered via :func:`quraq.native.find_native_binary`, delegates to the Rust
    decoder (bounded by ``MAX_NATIVE_STDIN_BYTES`` and strict JSON validation) and
    falls back seamlessly to the pure-Python implementation if the binary is absent,
    lacks ``ctc-decode``, times out, or returns an error.
    """
    beam_w = _require_strict_int(beam_width, "beam_width", min_value=1, max_value=MAX_BEAM_WIDTH)
    top_k = _require_strict_int(
        top_k_per_frame, "top_k_per_frame", min_value=1, max_value=MAX_TOP_K_PER_FRAME
    )
    frame_dur = _require_finite_float(
        frame_duration_s, "frame_duration_s", min_value=0.0, strict_min=True
    )
    use_native = _require_bool(prefer_native, "prefer_native")
    phrase_boosts, single_boosts, hw_weight = _normalize_hotwords(hotwords, hotword_weight)

    log_probs, vocab_list, blank = _extract_2d_log_probs(
        logits_or_log_probs,
        vocab,
        blank_id=blank_id,
        is_log_probs=is_log_probs,
    )

    if not log_probs:
        return CtcDecodedUtterance(
            token_ids=(),
            text="",
            score=0.0,
            mean_token_confidence=0.0,
            words=(),
            nbest=(("", 0.0),),
        )

    has_active_hotwords = hw_weight > 0.0 and bool(phrase_boosts or single_boosts)
    if beam_w == 1 and not has_active_hotwords:
        return _ctc_greedy_decode_prepared(
            log_probs,
            vocab_list,
            blank=blank,
            frame_duration_s=frame_dur,
        )

    if use_native:
        native_result = _try_native_ctc_prefix_beam_decode(
            log_probs,
            vocab_list,
            blank=blank,
            beam_width=beam_w,
            top_k_per_frame=top_k,
            frame_duration_s=frame_dur,
            hotwords=hotwords,
            hotword_weight=hw_weight,
        )
        if native_result is not None:
            return native_result

    return _ctc_prefix_beam_decode_python(
        log_probs,
        vocab_list,
        blank=blank,
        beam_width=beam_w,
        top_k_per_frame=top_k,
        frame_duration_s=frame_dur,
        phrase_boosts=phrase_boosts,
        single_boosts=single_boosts,
        hotword_weight=hw_weight,
    )


__all__ = [
    "DEFAULT_NATIVE_CTC_TIMEOUT_S",
    "MAX_BEAM_WIDTH",
    "MAX_CTC_CELLS",
    "MAX_CTC_FRAMES",
    "MAX_CTC_VOCAB",
    "MAX_TOP_K_PER_FRAME",
    "SPM_WORD_BOUNDARY",
    "CtcDecodedUtterance",
    "WordTimestamp",
    "ctc_greedy_decode_with_timestamps",
    "ctc_prefix_beam_decode",
    "decode_spm_pieces_with_timestamps",
    "extract_spm_vocab",
]
