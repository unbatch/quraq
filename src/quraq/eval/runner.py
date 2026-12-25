"""Safe JSONL evaluation runner, speaker-disjoint guard, and JSON/Markdown reporters."""

from __future__ import annotations

import json
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from quraq.eval.alignment import DEFAULT_MAX_TOKENS
from quraq.eval.metrics import (
    EvalReport,
    EvalSample,
    EvalWord,
    LangTag,
    evaluate_samples,
)
from quraq.orthography.pronunciation_map import MAP_VERSION

DEFAULT_MAX_FILE_BYTES: int = 100 * 1024 * 1024  # 100 MiB
DEFAULT_MAX_LINE_BYTES: int = 1 * 1024 * 1024  # 1 MiB
DEFAULT_MAX_LINES: int = 200_000
DEFAULT_MAX_JSON_DEPTH: int = 32

_VALID_LANG_TAGS: frozenset[str] = frozenset({"kk", "ru", "en", "other", "none"})


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _check_json_nesting_depth(
    text: str,
    max_depth: int,
    source: Path,
    line_no: int,
) -> None:
    """Deterministically bound JSON container nesting depth across Python versions."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"{source}:{line_no}: JSON nesting depth exceeded")
        elif ch in "}]" and depth > 0:
            depth -= 1


def _parse_eval_word(raw_word: object, source: Path, line_no: int, word_idx: int) -> EvalWord:
    """Validate and parse a single word annotation object from JSONL."""
    if not isinstance(raw_word, dict):
        raise ValueError(f"{source}:{line_no}: words[{word_idx}] must be a JSON object")
    text = raw_word.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{source}:{line_no}: words[{word_idx}].text must be a string")

    if "lang" not in raw_word:
        raise ValueError(f"{source}:{line_no}: words[{word_idx}] is missing required 'lang'")

    raw_lang = raw_word["lang"]
    lang_str = "none" if raw_lang is None else raw_lang
    if not isinstance(lang_str, str) or lang_str not in _VALID_LANG_TAGS:
        raise ValueError(
            f"{source}:{line_no}: words[{word_idx}].lang must be one of "
            f"{sorted(_VALID_LANG_TAGS)}, got {raw_lang!r}"
        )

    cs_active = raw_word.get("cs_active")
    if not isinstance(cs_active, bool):
        raise ValueError(f"{source}:{line_no}: words[{word_idx}].cs_active must be a boolean")

    if cs_active and lang_str in ("none", "other"):
        raise ValueError(
            f"{source}:{line_no}: words[{word_idx}] cannot have cs_active=True "
            f"with lang={lang_str!r}"
        )

    morph_type = raw_word.get("morph_type")
    if morph_type is not None and not isinstance(morph_type, str):
        raise ValueError(
            f"{source}:{line_no}: words[{word_idx}].morph_type must be a string or null"
        )

    return EvalWord(
        text=text,
        lang=cast(LangTag, lang_str),
        cs_active=cs_active,
        morph_type=morph_type,
    )


def load_eval_jsonl(
    path: Path | str,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    max_lines: int = DEFAULT_MAX_LINES,
    max_json_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> list[EvalSample]:
    """Load evaluation samples safely from a regular UTF-8 JSONL file.

    Enforces regular-file check (blocking FIFO/device hangs), cumulative byte
    size limit, per-line byte limit, line-count limit, and deterministic JSON
    container nesting depth limit (with ``RecursionError`` as defense-in-depth)
    with exact ``path:line`` diagnostics. Uses ``json.loads`` only.
    """
    _validate_positive_int(max_file_bytes, "max_file_bytes")
    _validate_positive_int(max_line_bytes, "max_line_bytes")
    _validate_positive_int(max_lines, "max_lines")
    _validate_positive_int(max_json_depth, "max_json_depth")

    file_path = Path(path)
    st = file_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{file_path}: expected a regular file")
    if st.st_size > max_file_bytes:
        raise ValueError(
            f"{file_path}: file size {st.st_size} bytes exceeds limit {max_file_bytes} bytes"
        )

    samples: list[EvalSample] = []
    bytes_read = 0
    line_no = 0
    with file_path.open("rb") as fh:
        while True:
            raw_bytes = fh.readline(max_line_bytes + 1)
            if not raw_bytes:
                break
            line_no += 1
            if line_no > max_lines:
                raise ValueError(f"{file_path}:{line_no}: line count exceeds limit {max_lines}")
            if len(raw_bytes) > max_line_bytes:
                raise ValueError(
                    f"{file_path}:{line_no}: line exceeds max_line_bytes={max_line_bytes}"
                )
            bytes_read += len(raw_bytes)
            if bytes_read > max_file_bytes:
                raise ValueError(
                    f"{file_path}:{line_no}: cumulative bytes {bytes_read} exceeds "
                    f"limit {max_file_bytes}"
                )

            try:
                raw_line = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{file_path}:{line_no}: invalid UTF-8: {exc.reason}") from exc

            stripped = raw_line.strip()
            if not stripped:
                continue

            _check_json_nesting_depth(stripped, max_json_depth, file_path, line_no)

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_no}: invalid JSON: {exc.msg}") from exc
            except RecursionError as exc:
                raise ValueError(f"{file_path}:{line_no}: JSON nesting depth exceeded") from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"{file_path}:{line_no}: expected a JSON object, got {type(record).__name__}"
                )

            raw_id = record.get("sample_id", record.get("id", f"line-{line_no}"))
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(f"{file_path}:{line_no}: sample_id must be a non-empty string")

            ref_text = record.get("ref_text", record.get("ref"))
            if not isinstance(ref_text, str):
                raise ValueError(f"{file_path}:{line_no}: missing or non-string 'ref_text'")

            hyp_text = record.get("hyp_text", record.get("hyp"))
            if not isinstance(hyp_text, str):
                raise ValueError(f"{file_path}:{line_no}: missing or non-string 'hyp_text'")

            raw_speaker = record.get("speaker_id")
            speaker_id: str | None = None
            if raw_speaker is not None:
                if not isinstance(raw_speaker, str) or not raw_speaker.strip():
                    raise ValueError(
                        f"{file_path}:{line_no}: speaker_id must be a non-empty string or null"
                    )
                speaker_id = raw_speaker.strip()

            words: list[EvalWord] = []
            raw_words = record.get("words")
            if raw_words is not None:
                if not isinstance(raw_words, list):
                    raise ValueError(f"{file_path}:{line_no}: 'words' must be a list when provided")
                for w_idx, raw_word in enumerate(raw_words):
                    words.append(_parse_eval_word(raw_word, file_path, line_no, w_idx))

            samples.append(
                EvalSample(
                    sample_id=raw_id.strip(),
                    ref_text=ref_text,
                    hyp_text=hyp_text,
                    words=words,
                    speaker_id=speaker_id,
                )
            )

    return samples


def check_speaker_disjoint(
    train_speakers: set[str],
    eval_samples: Sequence[EvalSample],
) -> set[str]:
    """Return the set of speaker IDs leaking between ``train_speakers`` and ``eval_samples``.

    Strips leading/trailing whitespace on both sides before comparing. An empty
    set confirms the evaluation split is strictly speaker-disjoint.
    """
    norm_train = {spk.strip() for spk in train_speakers if spk.strip()}
    eval_speakers = {
        sample.speaker_id.strip()
        for sample in eval_samples
        if sample.speaker_id is not None and sample.speaker_id.strip()
    }
    return norm_train & eval_speakers


def evaluate_jsonl(
    path: Path | str,
    *,
    train_speakers: set[str] | None = None,
    fail_on_speaker_leak: bool = True,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    max_lines: int = DEFAULT_MAX_LINES,
    max_json_depth: int = DEFAULT_MAX_JSON_DEPTH,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> EvalReport:
    """Load JSONL evaluation samples, enforce speaker disjointness when provided, and evaluate."""
    samples = load_eval_jsonl(
        path,
        max_file_bytes=max_file_bytes,
        max_line_bytes=max_line_bytes,
        max_lines=max_lines,
        max_json_depth=max_json_depth,
    )
    if train_speakers is not None and fail_on_speaker_leak:
        overlap = check_speaker_disjoint(train_speakers, samples)
        if overlap:
            leaked = ", ".join(sorted(overlap))
            raise ValueError(
                f"Speaker leakage detected between train and eval ({len(overlap)} speakers): "
                f"{leaked}"
            )
    return evaluate_samples(samples, max_tokens=max_tokens)


def report_to_dict(report: EvalReport) -> dict[str, Any]:
    """Serialize ``EvalReport`` into a JSON-compatible dictionary with map version metadata."""
    payload = asdict(report)
    payload["pronunciation_map_version"] = MAP_VERSION
    return payload


def format_json_report(report: EvalReport, *, indent: int = 2) -> str:
    """Format ``EvalReport`` as pretty-printed UTF-8 JSON."""
    return json.dumps(report_to_dict(report), ensure_ascii=False, indent=indent)


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _escape_md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def format_markdown_report(
    report: EvalReport,
    *,
    title: str = "Quraq Evaluation Report",
) -> str:
    """Render a crisp dual-mode (Strict Policy vs Script-Agnostic) Markdown report."""
    s = report.strict
    sa = report.script_agnostic
    pc = report.pc_f1
    safe_title = title.replace("\r", " ").replace("\n", " ")

    lines = [
        f"## {safe_title}",
        "",
        (
            f"- **Samples:** {report.num_samples} | "
            f"**Ref words (strict):** {s.ref_words} | "
            f"**Switch points:** {s.switch_points} | "
            f"**Pronunciation map:** `v{MAP_VERSION}`"
        ),
        "",
        "| Metric | Strict Policy | Script-Agnostic |",
        "|---|---:|---:|",
        f"| **WER** | {_fmt_pct(s.wer)} | {_fmt_pct(sa.wer)} |",
        f"| **CER** | {_fmt_pct(s.cer)} | {_fmt_pct(sa.cer)} |",
        f"| **MS-WER** *(morpheme-split)* | {_fmt_pct(s.ms_wer)} | {_fmt_pct(sa.ms_wer)} |",
        f"| **SP-WER** *(w=0)* | {_fmt_pct(s.sp_wer_w0)} | {_fmt_pct(sa.sp_wer_w0)} |",
        f"| **SP-WER** *(w=±1)* | {_fmt_pct(s.sp_wer_w1)} | {_fmt_pct(sa.sp_wer_w1)} |",
        f"| **IW-WER** *(intra-word)* | {_fmt_pct(s.iw_wer)} | {_fmt_pct(sa.iw_wer)} |",
        f"| **IW-CER** *(intra-word)* | {_fmt_pct(s.iw_cer)} | {_fmt_pct(sa.iw_cer)} |",
        f"| **WER (kk)** | {_fmt_pct(s.wer_kk)} | {_fmt_pct(sa.wer_kk)} |",
        f"| **WER (ru)** | {_fmt_pct(s.wer_ru)} | {_fmt_pct(sa.wer_ru)} |",
        f"| **WER (en)** | {_fmt_pct(s.wer_en)} | {_fmt_pct(sa.wer_en)} |",
        "",
        "| Orthography & Formatting | Score |",
        "|---|---:|",
        (
            f"| **Script Accuracy** *(EN Latin stems)* | "
            f"{_fmt_pct(report.script_accuracy)} "
            f"({report.script_accuracy_correct}/{report.script_accuracy_total}) |"
        ),
        f"| **P&C F1 (combined)** | {_fmt_pct(pc.combined_f1)} |",
        f"| **Punctuation Micro-F1** | {_fmt_pct(pc.punctuation_micro_f1)} |",
        f"| **Punctuation Macro-F1** | {_fmt_pct(pc.punctuation_macro_f1)} |",
        f"| **Capitalization F1** | {_fmt_pct(pc.capitalization_f1)} |",
    ]
    return "\n".join(lines)


def format_markdown_leaderboard(results: Mapping[str, EvalReport]) -> str:
    """Render a multi-model Markdown comparison leaderboard table."""
    lines = [
        (
            "| Model | WER (Strict) | WER (SA) | MS-WER | SP-WER (±1) | "
            "IW-WER (Strict) | IW-WER (SA) | Script Acc | P&C F1 |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name, report in results.items():
        safe_name = _escape_md_cell(model_name)
        lines.append(
            f"| **{safe_name}** "
            f"| {_fmt_pct(report.strict.wer)} "
            f"| {_fmt_pct(report.script_agnostic.wer)} "
            f"| {_fmt_pct(report.strict.ms_wer)} "
            f"| {_fmt_pct(report.strict.sp_wer_w1)} "
            f"| {_fmt_pct(report.strict.iw_wer)} "
            f"| {_fmt_pct(report.script_agnostic.iw_wer)} "
            f"| {_fmt_pct(report.script_accuracy)} "
            f"| {_fmt_pct(report.pc_f1.combined_f1)} |"
        )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MAX_JSON_DEPTH",
    "DEFAULT_MAX_LINE_BYTES",
    "DEFAULT_MAX_LINES",
    "check_speaker_disjoint",
    "evaluate_jsonl",
    "format_json_report",
    "format_markdown_leaderboard",
    "format_markdown_report",
    "load_eval_jsonl",
    "report_to_dict",
]
