"""Command-line interface for Quraq."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import random
import re
import stat
import subprocess
import sys
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from quraq import __version__
from quraq.data import (
    AudioAugmentConfig,
    AudioManifestEntry,
    CleanRoomGateError,
    LicenseTier,
    LongStitchConfig,
    ManifestValidationError,
    PolicyMode,
    Qwen3TTSBackend,
    SegmentationError,
    SegmenterConfig,
    SpliceSynthConfig,
    audit_aralas_corpus,
    augment_waveform,
    build_degraded_telephony_manifest,
    generate_hybrid_cs_utterances,
    load_and_validate_mix_yaml,
    lookup_dataset_license,
    prepare_clean_train_corpus,
    prepare_eval_suite,
    prepare_telephony_eval_suite,
    read_manifest_jsonl,
    resegment_entry_with_report,
    sanitize_filename_stem,
    stitch_long_form_utterances,
    synthesize_clean_room_splices,
    synthesize_tts_hybrid_cs,
    validate_base_model,
    write_manifest_jsonl,
)
from quraq.eval import (
    BackendName,
    CallModelSpec,
    QuraqSALMBackend,
    QuraqStreamBackend,
    Qwen3ASRBackend,
    VADConfig,
    WhisperBackend,
    compare_models_on_calls,
    discover_call_files,
    evaluate_jsonl,
    evaluate_manifest_multi_gpu,
    format_benchmark_leaderboard,
    format_json_report,
    format_markdown_report,
    report_to_dict,
)
from quraq.eval.gpu_eval import AudioSegmentSpec
from quraq.export import OnnxExportConfig, export_quraq_stream_onnx
from quraq.native import (
    MAX_AUDIT_THREADS,
    MAX_NATIVE_STDOUT_BYTES,
    NativeToolError,
    benchmark_alignment_vs_python,
    find_native_binary,
    native_capabilities,
)
from quraq.orthography import (
    DEFAULT_MAX_INPUT_CHARS,
    CleanSpeechConfig,
    ITNConfig,
    NormalizationMode,
    apply_itn,
    apply_itn_to_manifest_file,
    clean_speech,
    normalize_text,
    tts_pronunciation_frontend,
)
from quraq.release import (
    ArchitectureTrack,
    HFReleaseSpec,
    LicenseSPDX,
    ReleaseSecurityError,
    ReleaseValidationError,
    audit_release_directory_for_leaks,
    package_hf_release,
    upload_release_to_hf,
)
from quraq.serve_bridge import (
    ServeBridgeError,
    evaluate_cascade_e2e,
    format_cascade_comparison_markdown,
)
from quraq.training import (
    AttnImplementation,
    AugmentPreset,
    Qwen3ASRRunConfig,
    SALMStage,
    SALMTrainConfig,
    StreamAugmentPreset,
    StreamTrainConfig,
    TrainingGateError,
    generate_launch_plan,
    load_training_config,
    run_qwen3_asr_training,
    run_salm_training,
    train_quraq_stream,
    validate_training_config,
)

MAX_SPEAKER_FILE_BYTES: int = 16 * 1024 * 1024
MAX_SPEAKER_LINE_BYTES: int = 4096
MAX_SPEAKER_LINES: int = 500_000
MAX_REFERENCES_FILE_BYTES: int = 16 * 1024 * 1024
MAX_REPORT_FILE_BYTES: int = 64 * 1024 * 1024
_FILE_ATTRIBUTE_REPARSE_POINT: int = 0x0400
_SAFE_SUITE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_VALID_CALL_BACKENDS: frozenset[str] = frozenset({"qwen3_asr", "whisper", "salm", "stream"})
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def _print_json(payload: object) -> None:
    """Emit strict RFC 8259 UTF-8 JSON (rejecting NaN/Infinity)."""
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def _is_rank_zero() -> bool:
    """Return True if current process is DDP rank 0 (or non-distributed)."""
    raw_rank = os.environ.get("RANK", "0").strip()
    if not raw_rank:
        return True
    try:
        return int(raw_rank) == 0
    except ValueError:
        return False


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 stdio on Windows consoles/pipes for Kazakh Cyrillic characters."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8")


def _cmd_normalize(args: argparse.Namespace) -> int:
    text = cast(str, args.text)
    if cast(bool, args.clean_speech):
        text = clean_speech(text)
    if cast(bool, args.tts_frontend):
        if args.mode is not None or cast(bool, args.lowercase) or cast(bool, args.strip_punct):
            raise ValueError(
                "--tts-frontend cannot be combined with --mode, --lowercase, or --strip-punct."
            )
        print(tts_pronunciation_frontend(text))
        return 0

    mode = cast(NormalizationMode, args.mode or "mixed")
    result = normalize_text(
        text,
        mode=mode,
        preserve_case=not cast(bool, args.lowercase),
        preserve_punctuation=not cast(bool, args.strip_punct),
    )
    print(result)
    return 0


def _cmd_clean_speech(args: argparse.Namespace) -> int:
    use_stdin = cast(bool, args.stdin)
    raw_arg = cast(str | None, args.text)
    if use_stdin and raw_arg is not None:
        raise ValueError("Cannot specify both positional text and --stdin.")
    if not use_stdin and raw_arg is None:
        raise ValueError("Provide input text or pass --stdin.")

    if use_stdin:
        text = sys.stdin.read(DEFAULT_MAX_INPUT_CHARS + 1)
    else:
        assert raw_arg is not None
        text = raw_arg

    cfg = CleanSpeechConfig(
        remove_fillers=not cast(bool, args.no_fillers),
        collapse_stutters=not cast(bool, args.no_stutters),
        fix_punctuation=not cast(bool, args.no_punctuation),
        fix_sentence_case=not cast(bool, args.no_case),
    )
    cleaned = clean_speech(text, config=cfg)
    out_fmt = cast(Literal["text", "json"], args.format)
    if out_fmt == "json":
        _print_json({"input": text, "text": cleaned, "changed": cleaned != text})
    else:
        print(cleaned)
    return 0


def _load_speaker_set(
    path: Path,
    *,
    max_file_bytes: int = MAX_SPEAKER_FILE_BYTES,
    max_line_bytes: int = MAX_SPEAKER_LINE_BYTES,
    max_lines: int = MAX_SPEAKER_LINES,
) -> set[str]:
    """Load newline-delimited speaker IDs with regular-file, size, line, and BOM guards."""
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{path}: speaker file must be a regular file")
    if st.st_size > max_file_bytes:
        raise ValueError(
            f"{path}: speaker file size {st.st_size} exceeds limit {max_file_bytes} bytes"
        )

    speakers: set[str] = set()
    bytes_read = 0
    with path.open("rb") as fh:
        for line_no in range(1, max_lines + 2):
            raw = fh.readline(max_line_bytes + 1)
            if not raw:
                break
            if line_no > max_lines:
                raise ValueError(f"{path}: exceeds maximum line count ({max_lines})")
            if len(raw) > max_line_bytes:
                raise ValueError(
                    f"{path}:{line_no}: line exceeds maximum length ({max_line_bytes} bytes)"
                )
            bytes_read += len(raw)
            if bytes_read > max_file_bytes:
                raise ValueError(f"{path}: streamed size exceeds limit ({max_file_bytes} bytes)")
            if line_no == 1 and raw.startswith(b"\xef\xbb\xbf"):
                raw = raw[3:]
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid UTF-8: {exc.reason}") from exc
            cleaned = decoded.strip()
            if cleaned:
                speakers.add(cleaned)
    return speakers


def _has_control_chars(text: str) -> bool:
    """Return True if ``text`` contains ASCII C0, DEL, or C1 control characters."""
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in text)


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a POSIX symlink, Windows junction, or reparse point."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction) and bool(isjunction(path)):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _reject_symlink_ancestors(path: Path, label: str) -> None:
    """Reject symlinks/junctions at ``path`` or any ancestor directory down to root."""
    nodes: list[Path] = [path]
    cur = path
    while True:
        parent = cur.parent
        if parent == cur:
            break
        nodes.append(parent)
        cur = parent
    if not path.is_absolute():
        cwd = Path.cwd()
        nodes.append(cwd)
        cur = cwd
        while True:
            parent = cur.parent
            if parent == cur:
                break
            nodes.append(parent)
            cur = parent
    for node in nodes:
        if _is_symlink_or_junction(node):
            raise ValueError(f"{path}: refusing symlink or junction {label} component: {node}")


def _read_regular_file_bytes_safe(path: Path, *, label: str, max_file_bytes: int) -> bytes:
    """Read a regular file safely with O_NOFOLLOW, lstat/fstat inode binding, and size cap."""
    lst = os.lstat(path)
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"{path}: {label} must be a regular file")
    if lst.st_size > max_file_bytes:
        raise ValueError(f"{path}: {label} size {lst.st_size} exceeds limit {max_file_bytes} bytes")
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY
    fd = os.open(os.fspath(path), open_flags)
    with os.fdopen(fd, "rb") as fh:
        fst = os.fstat(fh.fileno())
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"{path}: {label} must be a regular file")
        if (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            raise ValueError(f"{path}: {label} changed during open")
        if fst.st_size > max_file_bytes:
            raise ValueError(
                f"{path}: {label} size {fst.st_size} exceeds limit {max_file_bytes} bytes"
            )
        raw = fh.read(max_file_bytes + 1)
    if len(raw) > max_file_bytes:
        raise ValueError(f"{path}: streamed {label} exceeds limit ({max_file_bytes} bytes)")
    return raw


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed (strict RFC 8259).")


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key {key!r} in JSON object.")
        obj[key] = value
    return obj


def _load_references_json(
    path: Path,
    *,
    max_file_bytes: int = MAX_REFERENCES_FILE_BYTES,
) -> dict[str, str]:
    """Load strict RFC 8259 ``dict[str, str]`` references JSON with safety guards."""
    _reject_symlink_ancestors(path, "references file")
    raw = _read_regular_file_bytes_safe(
        path,
        label="references file",
        max_file_bytes=max_file_bytes,
    )
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: invalid UTF-8: {exc.reason}") from exc
    try:
        parsed = json.loads(
            decoded,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_strict_object_pairs_hook,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise ValueError(f"{path}: JSON nesting depth exceeded") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: references JSON must be a top-level object mapping call to text")
    validated: dict[str, str] = {}
    for key, val in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{path}: reference key must be a non-empty string, got {key!r}")
        if not isinstance(val, str):
            raise ValueError(
                f"{path}: reference value for {key!r} must be a string, got {type(val).__name__}"
            )
        validated[key] = val
    return validated


def _parse_call_model_specs(
    items: Sequence[str] | None,
    *,
    device: str,
    batch_size: int,
    max_new_tokens: int,
    language: str | None,
    context: str,
    audio_root: Path,
) -> list[CallModelSpec]:
    """Parse repeatable ``NAME=BACKEND:MODEL_ID`` flags into ``CallModelSpec`` instances."""
    if not items:
        raise ValueError("At least one --model NAME=BACKEND:MODEL_ID argument is required.")

    specs: list[CallModelSpec] = []
    seen_names: set[str] = set()
    for raw in items:
        if _has_control_chars(raw):
            raise ValueError(f"--model entry must not contain control characters: {raw!r}")
        if "=" not in raw:
            raise ValueError(f"--model entry must have format NAME=BACKEND:MODEL_ID, got {raw!r}")
        name, rhs = raw.split("=", 1)
        name = name.strip()
        rhs = rhs.strip()
        if not name:
            raise ValueError(f"--model entry must have a non-empty NAME, got {raw!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate --model name: {name!r}")
        if ":" not in rhs:
            raise ValueError(f"--model entry must have format NAME=BACKEND:MODEL_ID, got {raw!r}")
        backend_name, model_id = rhs.split(":", 1)
        backend_name = backend_name.strip()
        model_id = model_id.strip()
        if backend_name not in _VALID_CALL_BACKENDS:
            allowed = ", ".join(sorted(_VALID_CALL_BACKENDS))
            raise ValueError(
                f"Invalid --model backend {backend_name!r} for {name!r}; expected one of {allowed}."
            )
        if not model_id:
            raise ValueError(f"--model entry for {name!r} must have a non-empty MODEL_ID.")

        backend: Any
        if backend_name == "qwen3_asr":
            backend = Qwen3ASRBackend(
                model_id,
                device=device,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                language=language,
                context=context,
                audio_root=audio_root,
            )
        elif backend_name == "whisper":
            backend = WhisperBackend(
                model_id,
                device=device,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                language=language,
                audio_root=audio_root,
            )
        elif backend_name == "salm":
            backend = QuraqSALMBackend(
                model_id,
                device=device,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                context=context,
                audio_root=audio_root,
            )
        else:
            backend = QuraqStreamBackend(
                model_id,
                device=device,
                batch_size=batch_size,
                audio_root=audio_root,
            )

        seen_names.add(name)
        specs.append(CallModelSpec(name=name, backend=backend))
    return specs


def _cmd_eval_calls(args: argparse.Namespace) -> int:
    output_dir = Path(cast(str, args.output))
    batch_size = cast(int, args.batch_size)
    max_new_tokens = cast(int, args.max_new_tokens)
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"--batch-size must be a positive integer, got {batch_size}")
    if isinstance(max_new_tokens, bool) or max_new_tokens <= 0:
        raise ValueError(f"--max-new-tokens must be a positive integer, got {max_new_tokens}")
    vad_cfg = VADConfig(
        energy_threshold_db=cast(float, args.vad_threshold_db),
        max_segment_s=cast(float, args.max_segment_s),
        min_speech_s=cast(float, args.min_speech_s),
        min_silence_s=cast(float, args.min_silence_s),
        pad_ms=cast(float, args.pad_ms),
    )
    models = _parse_call_model_specs(
        cast(list[str] | None, args.model),
        device=cast(str, args.device),
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        language=cast(str | None, args.language),
        context=cast(str, args.context),
        audio_root=output_dir,
    )
    references: dict[str, str] | None = None
    if args.references is not None:
        references = _load_references_json(Path(cast(str, args.references)))

    call_files = discover_call_files(Path(cast(str, args.input)))
    if not call_files:
        raise ValueError(f"No supported call audio files found in {args.input}")

    payload = compare_models_on_calls(
        call_files,
        models,
        output_dir,
        references=references,
        split_stereo=not cast(bool, args.no_split_stereo),
        vad_config=vad_cfg,
    )
    out_format = cast(Literal["markdown", "json"], args.format)
    if out_format == "json":
        _print_json(payload)
    else:
        report_name = str(payload.get("report_md_path", "call_comparison_report.md"))
        report_rel = Path(report_name)
        if not report_name.strip() or report_rel.is_absolute() or _has_control_chars(report_name):
            raise ValueError(f"Invalid report path: {report_name!r}")
        if _is_symlink_or_junction(output_dir):
            raise ValueError(f"Refusing symlink/junction output_dir: {output_dir}")
        cur = output_dir
        for part in report_rel.parts:
            cur = cur / part
            if _is_symlink_or_junction(cur):
                raise ValueError(f"Refusing symlink/junction report file component: {cur}")
        out_root_resolved = output_dir.resolve()
        md_resolved = cur.resolve()
        if not md_resolved.is_relative_to(out_root_resolved):
            raise ValueError(f"Report path escapes output_dir: {report_name!r}")
        raw_md = _read_regular_file_bytes_safe(
            md_resolved,
            label="report file",
            max_file_bytes=MAX_REPORT_FILE_BYTES,
        )
        md_content = raw_md.decode("utf-8")
        print(md_content, end="" if md_content.endswith("\n") else "\n")
    return 0


def _validate_safe_suite_name(suite: str) -> str:
    if not suite or _has_control_chars(suite):
        raise ValueError(f"Unsafe --degrade-manifest suite name: {suite!r}")
    if "/" in suite or "\\" in suite or ".." in suite:
        raise ValueError(
            f"--degrade-manifest suite name must not contain path separators or '..': {suite!r}"
        )
    if suite.upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"--degrade-manifest suite name is a reserved device name: {suite!r}")
    if _SAFE_SUITE_NAME_RE.fullmatch(suite) is None:
        raise ValueError(
            f"Unsafe --degrade-manifest suite name {suite!r}; "
            "must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ (ASCII letters, digits, '_', or '-')."
        )
    _, safe_with_hash = sanitize_filename_stem(suite)
    sanitized_prefix = safe_with_hash.rsplit("_", 1)[0]
    if sanitized_prefix != suite:
        raise ValueError(
            f"Unsafe --degrade-manifest suite name {suite!r}; "
            "must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ "
            "(no repeated underscores or trailing '_-')."
        )
    return suite


def _parse_degrade_manifest_args(items: Sequence[str] | None) -> list[tuple[str, Path]]:
    entries: list[tuple[str, Path]] = []
    seen_lower: set[str] = set()
    if not items:
        return entries
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--degrade-manifest entry must have format SUITE=PATH, got {raw!r}")
        suite, path_str = raw.split("=", 1)
        suite = suite.strip()
        path_str = path_str.strip()
        if not suite or not path_str:
            raise ValueError(
                f"--degrade-manifest entry must have non-empty SUITE and PATH, got {raw!r}"
            )
        if _has_control_chars(path_str):
            raise ValueError(f"--degrade-manifest PATH must not contain control chars: {raw!r}")
        _validate_safe_suite_name(suite)
        key_lower = suite.lower()
        if key_lower in seen_lower:
            raise ValueError(f"Duplicate --degrade-manifest suite name: {suite!r}")
        seen_lower.add(key_lower)
        entries.append((suite, Path(path_str)))
    return entries


def _is_clean_eval_entry(entry: AudioManifestEntry) -> bool:
    """Return True only for GREEN commercial-clean eval entries (not rd_only/RED/unknown)."""
    if bool(entry.metadata.get("rd_only")):
        return False
    if entry.dataset is None or not entry.dataset.strip():
        return False
    info = lookup_dataset_license(entry.dataset)
    if info is None:
        return False
    return (
        info.tier is LicenseTier.GREEN
        and info.commercial_allowed
        and not info.is_non_commercial
        and not info.is_share_alike
    )


def _validate_and_classify_degrade_specs(
    degrade_specs: Sequence[tuple[str, Path]],
    output_dir: Path,
    *,
    allow_rd_only_degrade: bool,
) -> list[tuple[str, Path, Path, Literal["clean", "rd_only"]]]:
    """Validate source manifests and route clean vs rd_only outputs strictly apart."""
    if degrade_specs:
        _reject_symlink_ancestors(output_dir, "output_dir")
    validated: list[tuple[str, Path, Path, Literal["clean", "rd_only"]]] = []
    for suite, src_path in degrade_specs:
        _reject_symlink_ancestors(src_path, f"--degrade-manifest {suite!r} source")
        lst = os.lstat(src_path)
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError(
                f"--degrade-manifest {suite!r} source must be a regular file: {src_path}"
            )
        src_resolved = src_path.resolve()
        entries = list(read_manifest_jsonl(src_resolved, allowed_root=src_resolved.parent))
        clean_count = 0
        rd_only_count = 0
        for entry in entries:
            if _is_clean_eval_entry(entry):
                clean_count += 1
            else:
                rd_only_count += 1
        if clean_count > 0 and rd_only_count > 0:
            raise ValueError(
                f"--degrade-manifest {suite!r} ({src_path}) mixes clean ({clean_count}) and "
                f"rd_only/non-clean ({rd_only_count}) entries; separate them into distinct "
                "manifests."
            )
        if rd_only_count > 0:
            if not allow_rd_only_degrade:
                raise ValueError(
                    f"--degrade-manifest {suite!r} ({src_path}) contains rd_only/non-clean "
                    "entries; pass --allow-rd-only-degrade to route output under "
                    f"rd_only/{suite}/ (never clean/)."
                )
            bucket: Literal["clean", "rd_only"] = "rd_only"
            out_manifest = output_dir / "rd_only" / suite / f"telephony_8k_{suite}.jsonl"
        else:
            bucket = "clean"
            out_manifest = output_dir / "clean" / f"telephony_8k_{suite}.jsonl"
        _reject_symlink_ancestors(out_manifest, f"--degrade-manifest {suite!r} output")
        if src_resolved == out_manifest.resolve():
            raise ValueError(
                f"--degrade-manifest {suite!r} source manifest equals output path: {out_manifest}"
            )
        validated.append((suite, src_resolved, out_manifest, bucket))
    return validated


def _cmd_data_prepare_telephony_eval(args: argparse.Namespace) -> int:
    output_dir = Path(cast(str, args.output))
    degrade_specs = _parse_degrade_manifest_args(cast(list[str] | None, args.degrade_manifest))
    skip_hf_suite = cast(bool, args.skip_hf_suite)
    if skip_hf_suite and not degrade_specs:
        raise ValueError("--skip-hf-suite requires at least one --degrade-manifest SUITE=PATH.")

    max_samples = cast(int, args.max_samples)
    min_duration = cast(float, args.min_duration)
    max_duration = cast(float, args.max_duration)
    if isinstance(max_samples, bool) or max_samples <= 0:
        raise ValueError(f"--max-samples must be a positive integer, got {max_samples}")
    if isinstance(min_duration, bool) or not math.isfinite(min_duration) or min_duration <= 0.0:
        raise ValueError(f"--min-duration must be a finite number > 0, got {min_duration!r}")
    if (
        isinstance(max_duration, bool)
        or not math.isfinite(max_duration)
        or max_duration < min_duration
    ):
        raise ValueError(
            f"--max-duration must be finite and >= --min-duration ({min_duration}), "
            f"got {max_duration!r}"
        )

    codec = cast(str, args.codec)
    snr_db = cast(float, args.snr_db)
    seed = cast(int, args.seed)
    allow_rd_only_degrade = cast(bool, args.allow_rd_only_degrade)
    tele_cfg = AudioAugmentConfig.telephony_eval_preset(codec=codec, snr_db=snr_db)
    validated_degrade_specs = _validate_and_classify_degrade_specs(
        degrade_specs,
        output_dir,
        allow_rd_only_degrade=allow_rd_only_degrade,
    )

    if skip_hf_suite:
        payload: dict[str, Any] = {
            "output_dir": str(output_dir.resolve()),
            "skip_hf_suite": True,
            "include_rd_only_calls": cast(bool, args.include_rd_only_calls),
            "clean_manifests": {},
            "rd_only_manifests": {},
            "split_stats": [],
        }
    else:
        summary = prepare_telephony_eval_suite(
            output_dir,
            include_rd_only_calls=cast(bool, args.include_rd_only_calls),
            max_samples=max_samples,
            min_duration_s=min_duration,
            max_duration_s=max_duration,
            seed=seed,
        )
        payload = summary.to_dict()

    degraded_manifests: dict[str, Any] = {}
    degraded_rd_only_manifests: dict[str, Any] = {}
    for suite, src_path, out_manifest, bucket in validated_degrade_specs:
        suite_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{suite}".encode()).digest()[:8],
            "big",
        )
        suite_rng = random.Random(suite_seed)  # noqa: S311

        def _degrade(
            samples: Any,
            sr: int,
            _rng: random.Random = suite_rng,
            _cfg: AudioAugmentConfig = tele_cfg,
        ) -> Any:
            return augment_waveform(samples, sr, _cfg, rng=_rng)

        result = build_degraded_telephony_manifest(
            src_path,
            out_manifest,
            degrade_fn=_degrade,
            dataset_tag=f"quraq/telephony_8k_{suite}",
        )
        if bucket == "rd_only":
            degraded_rd_only_manifests[suite] = result
        else:
            degraded_manifests[suite] = result

    payload["degraded_manifests"] = degraded_manifests
    payload["degraded_rd_only_manifests"] = degraded_rd_only_manifests
    _print_json(payload)
    return 0


def _cmd_data_stitch_long(args: argparse.Namespace) -> int:
    stitch_cfg = LongStitchConfig(
        target_hours=cast(float, args.target_hours),
        min_target_s=cast(float, args.min_target_s),
        max_target_s=cast(float, args.max_target_s),
        pause_ms_min=cast(int, args.pause_ms_min),
        pause_ms_max=cast(int, args.pause_ms_max),
        same_speaker_only=not cast(bool, args.no_same_speaker_only),
        allow_unknown_speaker_fallback=cast(bool, args.allow_unknown_speaker_fallback),
        policy_mode=PolicyMode(cast(str, args.policy)),
        seed=cast(int, args.seed),
    )
    summary = stitch_long_form_utterances(
        Path(cast(str, args.source_manifest)),
        Path(cast(str, args.output)),
        audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
        config=stitch_cfg,
    )
    _print_json(summary.to_dict())
    return 0


def _build_audio_augment_config(
    augment_prob: float,
    augment_preset: AugmentPreset,
    max_duration_s: float,
) -> AudioAugmentConfig:
    if (
        isinstance(max_duration_s, bool)
        or not isinstance(max_duration_s, (int, float))
        or not math.isfinite(float(max_duration_s))
        or float(max_duration_s) < 0.01
    ):
        raise ValueError(
            f"--max-duration must be a finite number >= 0.01 seconds, got {max_duration_s!r}."
        )
    if augment_preset == "robust_telephony":
        return replace(
            AudioAugmentConfig.training_robust_preset(prob=augment_prob),
            max_output_duration_s=float(max_duration_s),
        )
    if augment_preset == "default":
        return AudioAugmentConfig(
            prob=augment_prob,
            max_output_duration_s=float(max_duration_s),
        )
    raise ValueError(
        f"Invalid augment_preset {augment_preset!r}; expected 'default' or 'robust_telephony'."
    )


def _cmd_eval(args: argparse.Namespace) -> int:
    train_speakers: set[str] | None = None
    if args.train_speakers is not None:
        train_speakers = _load_speaker_set(Path(cast(str, args.train_speakers)))

    report = evaluate_jsonl(
        Path(cast(str, args.input)),
        train_speakers=train_speakers,
        fail_on_speaker_leak=not cast(bool, args.allow_speaker_leak),
    )
    out_format = cast(Literal["markdown", "json"], args.format)
    if out_format == "json":
        print(format_json_report(report))
    else:
        print(format_markdown_report(report, title=cast(str, args.title)))
    return 0


def _cmd_data_validate_mix(args: argparse.Namespace) -> int:
    report = load_and_validate_mix_yaml(Path(cast(str, args.config)))
    out_format = cast(Literal["text", "json"], args.format)
    if out_format == "json":
        payload = {
            "passed": report.passed,
            "policy_mode": report.policy_mode.value,
            "total_weight": report.total_weight,
            "synthetic_weight": report.synthetic_weight,
            "checked_datasets": list(report.checked_datasets),
            "checked_models": list(report.checked_models),
            "violations": [asdict(v) for v in report.violations],
            "warnings": [asdict(w) for w in report.warnings],
        }
        _print_json(payload)
    else:
        status = "PASS" if report.passed else "FAIL"
        print(
            f"[{status}] policy={report.policy_mode.value} "
            f"total_weight={report.total_weight:.4f} "
            f"synthetic_weight={report.synthetic_weight:.4f}"
        )
        for warning in report.warnings:
            print(f"  WARN  [{warning.code}] {warning.subject}: {warning.message}")
        for violation in report.violations:
            print(f"  ERROR [{violation.code}] {violation.subject}: {violation.message}")
    return 0 if report.passed else 1


def _cmd_data_check_model(args: argparse.Namespace) -> int:
    policy_mode = PolicyMode(cast(str, args.policy))
    report = validate_base_model(
        cast(str, args.model_id),
        policy_mode=policy_mode,
        require_non_sanctioned=not cast(bool, args.allow_sanctioned),
    )
    status = "PASS" if report.passed else "FAIL"
    print(f"[{status}] model={args.model_id} policy={policy_mode.value}")
    for warning in report.warnings:
        print(f"  WARN  [{warning.code}] {warning.subject}: {warning.message}")
    for violation in report.violations:
        print(f"  ERROR [{violation.code}] {violation.subject}: {violation.message}")
    return 0 if report.passed else 1


def _cmd_data_segment(args: argparse.Namespace) -> int:
    max_duration = cast(float, args.max_duration)
    min_duration = cast(float, args.min_duration)
    tier3_min_split = (
        cast(float, args.tier3_min_split)
        if args.tier3_min_split is not None
        else min(20.0, max_duration * 0.75)
    )
    seg_cfg = SegmenterConfig(
        max_duration_s=max_duration,
        min_duration_s=min_duration,
        tier3_min_split_s=tier3_min_split,
    )
    entries = list(read_manifest_jsonl(Path(cast(str, args.input))))
    output_entries: list[AudioManifestEntry] = []
    cs_boundaries_skipped = 0
    cs_boundaries_broken = 0
    for entry in entries:
        res = resegment_entry_with_report(entry, config=seg_cfg)
        output_entries.extend(res.segments)
        cs_boundaries_skipped += res.cs_boundaries_skipped
        cs_boundaries_broken += res.cs_boundaries_broken

    write_manifest_jsonl(output_entries, Path(cast(str, args.output)))
    summary = {
        "input_entries": len(entries),
        "output_segments": len(output_entries),
        "cs_boundaries_skipped": cs_boundaries_skipped,
        "cs_boundaries_broken": cs_boundaries_broken,
    }
    _print_json(summary)
    return 0


def _cmd_data_audit_aralas(args: argparse.Namespace) -> int:
    batch_size = cast(int, args.batch_size)
    if batch_size <= 0:
        raise ValueError(f"--batch-size must be a positive integer, got {batch_size}")

    entries = list(read_manifest_jsonl(Path(cast(str, args.input))))
    report = audit_aralas_corpus(entries, batch_size=batch_size)
    payload = {
        "total_records": report.total_records,
        "total_duration_h": round(report.total_duration_s / 3600.0, 4),
        "split_counts": dict(report.split_counts),
        "speaker_overlap": {
            "unique_speakers_total": report.speaker_overlap.unique_speakers_total,
            "excess_split_occurrences": report.speaker_overlap.excess_split_occurrences,
            "unique_multi_split_speakers": report.speaker_overlap.unique_multi_split_speakers,
            "algebra_verified": report.speaker_overlap.verify_algebra(),
            "leaked_eval_speakers": list(report.speaker_overlap.leaked_eval_speakers),
        },
        "duration_percentiles": asdict(report.duration_percentiles),
        "batch_size": report.batch_size,
        "padding_waste_pct": report.padding_waste_pct,
        "worst_batch_padding_waste_pct": report.worst_batch_padding_waste_pct,
        "language_counts": dict(report.language_counts),
        "switch_point_counts": dict(report.switch_point_counts),
        "total_switch_points": report.total_switch_points,
        "morph_type_counts": dict(report.morph_type_counts),
    }
    _print_json(payload)
    return 0


def _cmd_data_prepare_eval(args: argparse.Namespace) -> int:
    fleurs_configs = cast(list[str], args.fleurs_configs)
    summary = prepare_eval_suite(
        Path(cast(str, args.output)),
        include_rd_only_aralas=cast(bool, args.include_rd_only_aralas),
        fleurs_configs=tuple(fleurs_configs),
        max_samples_per_split=cast(int | None, args.max_samples),
        max_segment_duration_s=cast(float, args.max_segment_duration),
    )
    _print_json(summary.to_dict())
    return 0


def _cmd_data_prepare_train(args: argparse.Namespace) -> int:
    sources_raw = cast(list[str] | None, args.sources)
    summary = prepare_clean_train_corpus(
        Path(cast(str, args.output)),
        Path(cast(str, args.mix_config)),
        sources=tuple(sources_raw) if sources_raw is not None else None,
        max_hours_per_source=cast(float | None, args.max_hours_per_source),
        max_samples_per_source=cast(int | None, args.max_samples_per_source),
        max_val_hours_per_source=cast(float | None, args.max_val_hours_per_source),
        max_val_samples_per_source=cast(int | None, args.max_val_samples_per_source),
        min_duration_s=cast(float, args.min_duration),
        max_duration_s=cast(float, args.max_duration),
        val_ratio=cast(float, args.val_ratio),
        normalize_canon_b=not cast(bool, args.no_canon_b),
    )
    _print_json(summary.to_dict())
    return 0


def _cmd_data_synth_splices(args: argparse.Namespace) -> int:
    splice_cfg = SpliceSynthConfig(
        target_cs_hours=cast(float, args.target_cs_hours),
        monolingual_control_ratio=cast(float, args.mono_ratio),
        seed=cast(int, args.seed),
    )
    summary = synthesize_clean_room_splices(
        Path(cast(str, args.source_manifest)),
        Path(cast(str, args.output)),
        audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
        config=splice_cfg,
        policy_mode=PolicyMode(cast(str, args.policy)),
    )
    _print_json(summary.to_dict())
    return 0


def _build_roundtrip_asr_verifier(
    backend_name: str,
    model_id: str,
    *,
    device: str,
    output_dir: Path,
) -> tuple[Any, Callable[[Path], str]]:
    """Construct a lazy-loading ASR backend and WAV roundtrip verifier callable."""
    asr_backend: Any
    if backend_name == "qwen3_asr":
        asr_backend = Qwen3ASRBackend(
            model_id,
            device=device,
            batch_size=1,
            audio_root=output_dir,
        )
    elif backend_name == "whisper":
        asr_backend = WhisperBackend(
            model_id,
            device=device,
            batch_size=1,
            audio_root=output_dir,
        )
    elif backend_name == "salm":
        asr_backend = QuraqSALMBackend(
            model_id,
            device=device,
            batch_size=1,
            audio_root=output_dir,
        )
    elif backend_name == "stream":
        asr_backend = QuraqStreamBackend(
            model_id,
            device=device,
            batch_size=1,
            audio_root=output_dir,
        )
    else:
        allowed = ", ".join(sorted(_VALID_CALL_BACKENDS))
        raise ValueError(
            f"Invalid --asr-verifier-backend {backend_name!r}; expected one of {allowed}."
        )

    def _transcribe_wav(wav_path: Path) -> str:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
        except (wave.Error, EOFError) as exc:
            try:
                sf = importlib.import_module("soundfile")
            except ImportError as sf_imp_exc:
                raise ValueError(
                    f"Unable to read synthesized audio {wav_path}: {exc}"
                ) from sf_imp_exc
            try:
                info = sf.info(str(wav_path))
                sr = int(info.samplerate)
                n_frames = int(info.frames)
            except Exception as sf_exc:
                raise ValueError(
                    f"Unable to read synthesized audio {wav_path}: {sf_exc}"
                ) from sf_exc
        if sr <= 0 or n_frames <= 0:
            raise ValueError(f"Synthesized WAV {wav_path} has non-positive duration.")
        seg = AudioSegmentSpec(
            sample_id=wav_path.stem,
            audio_path=wav_path,
            offset_s=0.0,
            duration_s=n_frames / float(sr),
            sample_rate_hz=sr,
            ref_text="",
            speaker_id=None,
            dataset=None,
            words=(),
        )
        results = asr_backend.transcribe_batch([seg])
        if not results:
            return ""
        return str(results[0][0])

    return asr_backend, _transcribe_wav


def _cmd_data_synth_tts_cs(args: argparse.Namespace) -> int:
    verifier_backend_name = cast(str | None, args.asr_verifier_backend)
    verifier_model = cast(str | None, args.asr_verifier_model)
    max_cer_arg = cast(float | None, args.max_cer)

    if (verifier_backend_name is None) != (verifier_model is None):
        raise ValueError(
            "--asr-verifier-backend and --asr-verifier-model must be provided together."
        )
    if verifier_model is not None and not verifier_model.strip():
        raise ValueError("--asr-verifier-model must be a non-empty model ID or checkpoint path.")
    if max_cer_arg is not None and (
        isinstance(max_cer_arg, bool)
        or not isinstance(max_cer_arg, (int, float))
        or not math.isfinite(max_cer_arg)
        or max_cer_arg < 0.0
        or max_cer_arg > 1.0
    ):
        raise ValueError(f"--max-cer must be a finite float in [0.0, 1.0], got {max_cer_arg!r}.")

    output_dir = Path(cast(str, args.output))
    verifier_backend: Any = None
    roundtrip_asr_fn: Callable[[Path], str] | None = None

    if verifier_backend_name is not None and verifier_model is not None:
        verifier_backend, roundtrip_asr_fn = _build_roundtrip_asr_verifier(
            verifier_backend_name,
            verifier_model.strip(),
            device=cast(str, args.device),
            output_dir=output_dir,
        )
    elif max_cer_arg is not None:
        print(
            "warning: --max-cer has no effect without --asr-verifier-backend and "
            "--asr-verifier-model; roundtrip CER verification is skipped",
            file=sys.stderr,
        )

    max_cer = 0.20 if max_cer_arg is None else max_cer_arg

    utterances = generate_hybrid_cs_utterances(
        count=cast(int, args.count),
        seed=cast(int, args.seed),
    )
    backend = Qwen3TTSBackend(
        model_path=cast(str, args.tts_model),
        device=cast(str, args.device),
    )
    try:
        summary = synthesize_tts_hybrid_cs(
            utterances,
            Path(cast(str, args.ref_manifest)),
            output_dir,
            synthesizer=backend,
            audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
            roundtrip_asr_fn=roundtrip_asr_fn,
            max_roundtrip_cer=max_cer,
            seed=cast(int, args.seed),
            policy_mode=PolicyMode(cast(str, args.policy)),
        )
    finally:
        if verifier_backend is not None:
            unload = getattr(verifier_backend, "unload", None)
            if callable(unload):
                with contextlib.suppress(Exception):
                    unload()
    _print_json(summary.to_dict())
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    train_speakers: set[str] | None = None
    if args.train_speakers is not None:
        train_speakers = _load_speaker_set(Path(cast(str, args.train_speakers)))

    devices_raw = cast(list[str] | None, args.devices)
    summary = evaluate_manifest_multi_gpu(
        Path(cast(str, args.manifest)),
        backend=cast(BackendName, args.backend),
        model_id=cast(str, args.model),
        output_dir=Path(cast(str, args.output)),
        devices=tuple(devices_raw) if devices_raw is not None else None,
        batch_size=cast(int, args.batch_size),
        max_new_tokens=cast(int, args.max_new_tokens),
        language=cast(str | None, args.language),
        context=cast(str, args.context),
        audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
        train_speakers=train_speakers,
        fail_on_speaker_leak=not cast(bool, args.allow_speaker_leak),
        max_samples=cast(int | None, args.max_samples),
        title=cast(str | None, args.title),
    )
    out_format = cast(Literal["markdown", "json"], args.format)
    if out_format == "json":
        payload = {
            "model_id": summary.model_id,
            "backend": summary.backend,
            "manifest_path": summary.manifest_path,
            "num_samples": summary.num_samples,
            "total_audio_s": summary.total_audio_s,
            "wall_time_s": summary.wall_time_s,
            "rtfx": summary.rtfx,
            "num_devices": summary.num_devices,
            "predictions_path": summary.predictions_path,
            "report_json_path": summary.report_json_path,
            "report_md_path": summary.report_md_path,
            "eval_report": report_to_dict(summary.eval_report),
        }
        _print_json(payload)
    else:
        print(format_benchmark_leaderboard([summary]))
    return 0


class _PicklableWaveformAugmenter:
    """Spawn-safe picklable waveform augmentation hook for SALM and Stream DataLoaders."""

    def __init__(self, config: AudioAugmentConfig, base_seed: int = 42) -> None:
        self._config = config
        self._base_seed = base_seed
        self._rng: random.Random | None = None
        self._pid: int = -1

    def __getstate__(self) -> dict[str, Any]:
        return {"_config": self._config, "_base_seed": self._base_seed}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._config = state["_config"]
        self._base_seed = state["_base_seed"]
        self._rng = None
        self._pid = -1

    def __call__(self, samples: Any, sample_rate: int) -> Any:
        pid = os.getpid()
        if self._rng is None or self._pid != pid:
            raw_rank = os.environ.get("RANK", "0").strip()
            try:
                rank = int(raw_rank) if raw_rank else 0
            except ValueError:
                rank = 0
            self._rng = random.Random(self._base_seed + rank * 10_007 + pid)  # noqa: S311
            self._pid = pid
        return augment_waveform(samples, sample_rate, self._config, rng=self._rng)


def _cmd_train_run_qwen3_asr(args: argparse.Namespace) -> int:
    cfg = Qwen3ASRRunConfig(
        train_manifest=Path(cast(str, args.train_manifest)),
        output_dir=Path(cast(str, args.output)),
        val_manifest=Path(cast(str, args.val_manifest)) if args.val_manifest is not None else None,
        base_model=cast(str, args.base_model),
        data_mix_config=(
            Path(cast(str, args.data_mix_config)) if args.data_mix_config is not None else None
        ),
        policy_mode=PolicyMode(cast(str, args.policy)),
        audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
        val_audio_root=(
            Path(cast(str, args.val_audio_root)) if args.val_audio_root is not None else None
        ),
        max_epochs=cast(int, args.max_epochs),
        max_steps=cast(int | None, args.max_steps),
        max_batch_duration_s=cast(float, args.max_batch_duration),
        max_batch_size=cast(int, args.max_batch_size),
        grad_accum_steps=cast(int, args.grad_accum),
        learning_rate=cast(float, args.lr),
        audio_tower_lr_scale=cast(float, args.audio_tower_lr_scale),
        weight_decay=cast(float, args.weight_decay),
        warmup_steps=cast(int, args.warmup_steps),
        min_lr_ratio=cast(float, args.min_lr_ratio),
        max_grad_norm=cast(float, args.max_grad_norm),
        freeze_audio_tower=cast(bool, args.freeze_audio_tower),
        gradient_checkpointing=not cast(bool, args.no_grad_ckpt),
        attn_implementation=cast(AttnImplementation, args.attn_impl),
        audio_attn_implementation=cast(AttnImplementation, args.audio_attn_impl),
        resume_from=Path(cast(str, args.resume_from)) if args.resume_from is not None else None,
        switch_boundary_lambda=cast(float, args.switch_lambda),
        intra_word_hybrid_lambda=cast(float, args.intra_word_lambda),
        cs_language_tag=cast(str, args.cs_language_tag),
        speed_perturb_prob=cast(float, args.speed_perturb_prob),
        telephony_bandlimit_prob=cast(float, args.telephony_prob),
        augment_prob=cast(float, args.augment_prob),
        augment_preset=cast(AugmentPreset, args.augment_preset),
        spec_augment_prob=cast(float, args.spec_augment_prob),
        log_every_steps=cast(int, args.log_every),
        eval_every_steps=cast(int, args.eval_every),
        save_every_steps=cast(int, args.save_every),
        min_audio_duration_s=cast(float, args.min_duration),
        max_audio_duration_s=cast(float, args.max_duration),
        num_workers=cast(int, args.num_workers),
        seed=cast(int, args.seed),
        context_prompt=cast(str, args.context_prompt),
        use_lora=cast(bool, args.use_lora),
        lora_rank=cast(int, args.lora_rank),
        lora_alpha=cast(int, args.lora_alpha),
    )
    result = run_qwen3_asr_training(cfg)
    if _is_rank_zero():
        payload = {
            "output_dir": str(result.output_dir),
            "final_checkpoint_dir": str(result.final_checkpoint_dir),
            "best_checkpoint_dir": (
                str(result.best_checkpoint_dir) if result.best_checkpoint_dir is not None else None
            ),
            "global_steps": result.global_steps,
            "skipped_steps": result.skipped_steps,
            "epochs_completed": result.epochs_completed,
            "train_samples": result.train_samples,
            "val_samples": result.val_samples,
            "final_train_loss": result.final_train_loss,
            "best_val_loss": result.best_val_loss,
            "world_size": result.world_size,
            "metrics_path": str(result.metrics_path),
        }
        _print_json(payload)
    return 0


def _cmd_train_run_salm(args: argparse.Namespace) -> int:
    aug_prob = cast(float, args.augment_prob)
    aug_preset = cast(AugmentPreset, args.augment_preset)
    aug_cfg = _build_audio_augment_config(
        aug_prob,
        aug_preset,
        cast(float, args.max_duration),
    )
    augment_fn = (
        _PicklableWaveformAugmenter(aug_cfg, base_seed=cast(int, args.seed))
        if aug_cfg.prob > 0.0
        else None
    )
    cfg = SALMTrainConfig(
        train_manifest=Path(cast(str, args.train_manifest)),
        output_dir=Path(cast(str, args.output)),
        val_manifest=Path(cast(str, args.val_manifest)) if args.val_manifest is not None else None,
        data_mix_config=(
            Path(cast(str, args.data_mix_config)) if args.data_mix_config is not None else None
        ),
        audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
        val_audio_root=(
            Path(cast(str, args.val_audio_root)) if args.val_audio_root is not None else None
        ),
        encoder_repo=cast(str, args.encoder_repo),
        llm_repo=cast(str, args.llm_repo),
        resume_from=Path(cast(str, args.resume_from)) if args.resume_from is not None else None,
        stage=cast(SALMStage, args.stage),
        freeze_encoder=cast(bool, args.freeze_encoder),
        epochs=cast(int, args.epochs),
        max_steps=cast(int | None, args.max_steps),
        batch_size=cast(int, args.batch_size),
        grad_accum_steps=cast(int, args.grad_accum),
        learning_rate=cast(float, args.lr),
        encoder_lr=cast(float, args.encoder_lr),
        projector_lr=cast(float, args.projector_lr),
        warmup_ratio=cast(float, args.warmup_ratio),
        weight_decay=cast(float, args.weight_decay),
        max_grad_norm=cast(float, args.max_grad_norm),
        min_audio_s=cast(float, args.min_duration),
        max_audio_s=cast(float, args.max_duration),
        max_text_tokens=cast(int, args.max_text_tokens),
        use_lora=not cast(bool, args.no_lora),
        lora_rank=cast(int, args.lora_rank),
        lora_alpha=cast(int, args.lora_alpha),
        chunked_ce_chunk_size=cast(int, args.chunked_ce_chunk_size),
        gradient_checkpointing=not cast(bool, args.no_grad_ckpt),
        attn_implementation=cast(AttnImplementation, args.attn_impl),
        cs_switch_lambda=cast(float, args.switch_lambda),
        cs_intra_word_lambda=cast(float, args.intra_word_lambda),
        num_workers=cast(int, args.num_workers),
        eval_every_steps=cast(int, args.eval_every),
        save_every_steps=cast(int, args.save_every),
        log_every_steps=cast(int, args.log_every),
        seed=cast(int, args.seed),
        policy_mode=PolicyMode(cast(str, args.policy)),
    )
    result = run_salm_training(cfg, augment_fn=augment_fn)
    if _is_rank_zero():
        payload = {
            "output_dir": str(result.output_dir),
            "final_checkpoint_dir": str(result.final_checkpoint_dir),
            "best_checkpoint_dir": (
                str(result.best_checkpoint_dir) if result.best_checkpoint_dir is not None else None
            ),
            "stage": result.stage,
            "global_steps": result.global_steps,
            "skipped_steps": result.skipped_steps,
            "epochs_completed": result.epochs_completed,
            "train_samples": result.train_samples,
            "val_samples": result.val_samples,
            "final_train_loss": result.final_train_loss,
            "best_val_loss": result.best_val_loss,
            "world_size": result.world_size,
            "metrics_path": str(result.metrics_path),
        }
        _print_json(payload)
    return 0


def _resolve_stream_augment_preset(
    raw_preset: str,
    augment_prob: float,
) -> StreamAugmentPreset:
    if raw_preset == "default":
        return "mild" if augment_prob > 0.0 else "none"
    if raw_preset in ("none", "mild", "robust_telephony"):
        return raw_preset
    raise ValueError(
        f"Invalid stream augment preset {raw_preset!r}; "
        "expected none, mild, default, or robust_telephony."
    )


def _cmd_train_run_stream(args: argparse.Namespace) -> int:
    max_dur = cast(float, args.max_duration)
    if not math.isfinite(max_dur) or max_dur < 0.01:
        raise ValueError(f"--max-duration must be finite and >= 0.01, got {max_dur!r}.")
    aug_prob = cast(float, args.augment_prob)
    aug_preset = _resolve_stream_augment_preset(cast(str, args.augment_preset), aug_prob)
    cfg = StreamTrainConfig(
        train_manifest=Path(cast(str, args.train_manifest)),
        output_dir=Path(cast(str, args.output)),
        val_manifest=Path(cast(str, args.val_manifest)) if args.val_manifest is not None else None,
        base_model_repo=cast(str, args.base_model),
        spm_model_path=Path(cast(str, args.spm_model)) if args.spm_model is not None else None,
        resume_from=Path(cast(str, args.resume_from)) if args.resume_from is not None else None,
        data_mix_config=(
            Path(cast(str, args.data_mix_config)) if args.data_mix_config is not None else None
        ),
        policy_mode=PolicyMode(cast(str, args.policy)),
        audio_root=Path(cast(str, args.audio_root)) if args.audio_root is not None else None,
        val_audio_root=(
            Path(cast(str, args.val_audio_root)) if args.val_audio_root is not None else None
        ),
        vocab_size=cast(int, args.vocab_size),
        convert_bn_to_ln=not cast(bool, args.no_bn_to_ln),
        max_epochs=cast(int, args.max_epochs),
        max_steps=cast(int | None, args.max_steps),
        batch_size=cast(int, args.batch_size),
        grad_accum_steps=cast(int, args.grad_accum),
        learning_rate=cast(float, args.lr),
        ctc_head_lr_scale=cast(float, args.ctc_head_lr_scale),
        weight_decay=cast(float, args.weight_decay),
        warmup_steps=cast(int, args.warmup_steps),
        max_grad_norm=cast(float, args.max_grad_norm),
        freeze_encoder_steps=cast(int, args.freeze_encoder_steps),
        spec_augment=not cast(bool, args.no_spec_augment),
        augment_preset=aug_preset,
        augment_prob=aug_prob,
        min_audio_duration_s=cast(float, args.min_duration),
        max_audio_duration_s=cast(float, args.max_duration),
        log_every_steps=cast(int, args.log_every),
        eval_every_steps=cast(int, args.eval_every),
        save_every_steps=cast(int, args.save_every),
        num_workers=cast(int, args.num_workers),
        seed=cast(int, args.seed),
    )
    summary = train_quraq_stream(cfg)
    if _is_rank_zero():
        _print_json(summary)
    return 0


def _reject_non_finite_json(token: str) -> Any:
    raise NativeToolError(f"Non-finite JSON constant in native tool output: {token!r}")


def _sanitize_cli_stderr(raw: str | None, *, max_chars: int = 500) -> str:
    if not raw:
        return ""
    cleaned = "".join(
        " " if ((ord(ch) < 0x20 and ch not in ("\n", "\t")) or (0x7F <= ord(ch) <= 0x9F)) else ch
        for ch in raw
    )
    return cleaned.strip()[:max_chars]


def _cmd_native_info(_args: argparse.Namespace) -> int:
    _print_json(native_capabilities())
    return 0


def _cmd_native_bench(args: argparse.Namespace) -> int:
    num_pairs = args.pairs
    tokens_per_seq = args.tokens_per_seq
    seed = args.seed
    dataprep_files = args.dataprep_files
    threads = args.threads
    decode_samples = args.decode_samples
    dedup_audio = args.dedup_audio

    if (
        isinstance(dataprep_files, bool)
        or not isinstance(dataprep_files, int)
        or dataprep_files < 0
        or dataprep_files > 100_000
    ):
        raise ValueError(
            f"--dataprep-files must be an integer in [0, 100000], got {dataprep_files!r}."
        )
    if threads is not None and (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or threads < 1
        or threads > MAX_AUDIT_THREADS
    ):
        raise ValueError(
            f"--threads must be an integer in [1, {MAX_AUDIT_THREADS}], got {threads!r}."
        )
    if not isinstance(decode_samples, bool):
        raise ValueError(f"--decode-samples must be a boolean, got {decode_samples!r}.")
    if not isinstance(dedup_audio, bool):
        raise ValueError(f"--dedup-audio must be a boolean, got {dedup_audio!r}.")

    align_bench = benchmark_alignment_vs_python(
        num_pairs=num_pairs,
        tokens_per_seq=tokens_per_seq,
        seed=seed,
    )
    payload: dict[str, Any] = {"alignment": align_bench}

    if dataprep_files > 0:
        dataprep_bin = find_native_binary("quraq-dataprep")
        if dataprep_bin is None:
            payload["dataprep"] = {
                "available": False,
                "binary": None,
                "reason": (
                    "quraq-dataprep binary not found; "
                    "build with `cargo build --workspace --release`."
                ),
            }
        else:
            cmd = [str(dataprep_bin), "bench", f"--num-files={dataprep_files}"]
            if threads is not None:
                cmd.append(f"--threads={threads}")
            if decode_samples:
                cmd.append("--decode-samples")
            if dedup_audio:
                cmd.append("--dedup-audio")
            try:
                proc = subprocess.run(  # noqa: S603
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="strict",
                    timeout=120.0,
                    check=False,
                    shell=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise NativeToolError("quraq-dataprep bench timed out after 120s.") from exc
            except OSError as exc:
                raise NativeToolError(f"Failed to execute quraq-dataprep bench: {exc}") from exc
            if proc.returncode != 0:
                stderr_snippet = _sanitize_cli_stderr(proc.stderr)
                raise NativeToolError(
                    f"quraq-dataprep bench exited with code {proc.returncode}: {stderr_snippet}"
                )
            if len(proc.stdout.encode("utf-8")) > MAX_NATIVE_STDOUT_BYTES:
                raise NativeToolError("quraq-dataprep bench stdout exceeded size limit.")
            try:
                parsed = json.loads(proc.stdout, parse_constant=_reject_non_finite_json)
            except json.JSONDecodeError as exc:
                raise NativeToolError(
                    f"quraq-dataprep bench returned malformed JSON: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise NativeToolError("quraq-dataprep bench must return a JSON object.")
            payload["dataprep"] = {
                **parsed,
                "available": True,
                "binary": str(dataprep_bin),
            }

    _print_json(payload)
    return 0


def _cmd_itn(args: argparse.Namespace) -> int:
    text = cast(str, args.text)
    langs = tuple(cast(list[str], args.languages))
    cfg = ITNConfig(
        languages=langs,
        min_standalone_value=cast(int, args.min_standalone),
    )
    print(apply_itn(text, config=cfg))
    return 0


def _cmd_data_apply_itn(args: argparse.Namespace) -> int:
    langs = tuple(cast(list[str], args.languages))
    cfg = ITNConfig(
        languages=langs,
        min_standalone_value=cast(int, args.min_standalone),
    )
    raw_ds = cast(list[str] | None, args.datasets)
    target_ds = frozenset(raw_ds) if raw_ds else None
    stats = apply_itn_to_manifest_file(
        Path(cast(str, args.input)),
        Path(cast(str, args.output)),
        target_datasets=target_ds,
        config=cfg,
    )
    _print_json(stats)
    return 0


def _cmd_export_onnx_stream(args: argparse.Namespace) -> int:
    cfg = OnnxExportConfig(
        checkpoint_dir=Path(cast(str, args.checkpoint)),
        output_dir=Path(cast(str, args.output)),
        opset_version=cast(int, args.opset),
        quantize_int8=cast(bool, args.quantize_int8),
        verify_parity=not cast(bool, args.no_verify_parity),
        max_parity_abs_diff=cast(float, args.max_parity_abs_diff),
    )
    res = export_quraq_stream_onnx(cfg)
    _print_json(res.to_dict())
    return 0


def _cmd_eval_cascade(args: argparse.Namespace) -> int:
    manifest_path = Path(cast(str, args.manifest))
    gateway_url = cast(str, args.gateway_url)
    audio_root = Path(cast(str, args.audio_root)) if args.audio_root is not None else None
    modes = cast(list[str], args.modes)
    if not modes:
        raise ValueError("--modes must contain at least one mode (stream, auto, flagship).")
    out_fmt = cast(str, args.format)
    if out_fmt not in ("markdown", "json"):
        raise ValueError(f"--format must be 'markdown' or 'json', got {out_fmt!r}.")
    unique_modes: list[Literal["stream", "auto", "flagship"]] = []
    for mode_name in dict.fromkeys(modes):
        if mode_name not in ("stream", "auto", "flagship"):
            raise ValueError(
                f"Invalid cascade mode {mode_name!r}; expected stream, auto, flagship."
            )
        unique_modes.append(mode_name)

    api_key_env = cast(str | None, args.api_key_env)
    api_key: str | None = None
    if api_key_env is not None:
        env_name = api_key_env.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name):
            raise ValueError(
                "--api-key-env must be a valid environment variable name "
                "matching [A-Za-z_][A-Za-z0-9_]* (never pass a raw secret)."
            )
        api_key = os.environ.get(env_name)
        if api_key is None or not api_key.strip():
            raise ValueError(f"Environment variable {env_name!r} is unset or empty.")

    reports: dict[str, dict[str, Any]] = {}
    for mode_name in unique_modes:
        reports[mode_name] = evaluate_cascade_e2e(
            manifest_path,
            gateway_url=gateway_url,
            cascade_mode=mode_name,
            audio_root=audio_root,
            api_key=api_key,
            clean_speech=cast(bool, args.clean_speech),
            timeout_s=cast(float, args.timeout),
            max_samples=cast(int | None, args.max_samples),
        )

    if out_fmt == "json":
        _print_json(reports)
    else:
        print(format_cascade_comparison_markdown(reports))
    return 0


def _parse_benchmark_kv_args(items: Sequence[str] | None) -> dict[str, Path]:
    reports: dict[str, Path] = {}
    if not items:
        return reports
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--benchmark entry must have format SUITE=PATH, got {raw!r}")
        suite, path_str = raw.split("=", 1)
        suite = suite.strip()
        path_str = path_str.strip()
        if not suite or not path_str:
            raise ValueError(f"--benchmark entry must have non-empty SUITE and PATH, got {raw!r}")
        if suite in reports:
            raise ValueError(f"Duplicate --benchmark suite name: {suite!r}")
        reports[suite] = Path(path_str)
    return reports


def _cmd_release_package_hf(args: argparse.Namespace) -> int:
    do_upload = cast(bool, args.upload)
    is_private = cast(bool, args.private)
    is_dry_run = cast(bool, args.dry_run)
    if (is_private or is_dry_run) and not do_upload:
        raise ValueError("--private and --dry-run require --upload.")
    spec = HFReleaseSpec(
        repo_id=cast(str, args.repo_id),
        model_name=cast(str, args.model_name),
        architecture_track=cast(ArchitectureTrack, args.track),
        base_model=cast(str, args.base_model),
        license_spdx=cast(LicenseSPDX, args.license),
        checkpoint_dir=Path(cast(str, args.checkpoint)),
        output_dir=Path(cast(str, args.output)),
        benchmark_reports=_parse_benchmark_kv_args(cast(list[str] | None, args.benchmark)),
        training_datasets=tuple(cast(list[str], args.train_datasets)),
        eval_only_datasets=tuple(cast(list[str], args.eval_only_datasets or [])),
        training_hours=cast(float | None, args.training_hours),
        version=cast(str, args.version),
        copy_weights=cast(bool, args.copy_weights),
        model_card=Path(cast(str, args.model_card)) if args.model_card is not None else None,
    )
    summary = package_hf_release(spec)
    if do_upload:
        upload_res = upload_release_to_hf(
            spec.output_dir,
            spec.repo_id,
            private=is_private,
            dry_run=is_dry_run,
        )
        summary = {**summary, "upload": upload_res}
    _print_json(summary)
    return 0


def _cmd_release_audit(args: argparse.Namespace) -> int:
    violations = audit_release_directory_for_leaks(Path(cast(str, args.release_dir)))
    payload = {
        "release_dir": str(args.release_dir),
        "clean": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }
    _print_json(payload)
    return 0 if not violations else 1


def _cmd_train_validate(args: argparse.Namespace) -> int:
    cfg = load_training_config(Path(cast(str, args.config)))
    errors = validate_training_config(cfg)
    if errors:
        print(f"[FAIL] {cfg.name}: {len(errors)} validation error(s)")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"[PASS] recipe={cfg.name} arch={cfg.architecture} gpus={cfg.cluster.gpus_per_node}")
    return 0


def _cmd_train_plan(args: argparse.Namespace) -> int:
    cfg = load_training_config(Path(cast(str, args.config)))
    errors = validate_training_config(cfg)
    if errors:
        print(f"[FAIL] {cfg.name}: {len(errors)} validation error(s)")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(generate_launch_plan(cfg))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``quraq`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="quraq",
        description=(
            "Quraq — Trilingual KK/RU/EN code-switching STT orthography, "
            "clean-room data pipeline, evaluation, and training planner."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # quraq normalize
    p_norm = subparsers.add_parser(
        "normalize",
        help="Normalize KK/RU/EN text under Canon B (Mixed-Script) or TTS front-end.",
    )
    p_norm.add_argument("text", help="Input utterance to normalize.")
    p_norm.add_argument(
        "--mode",
        choices=("mixed", "cyrillic"),
        default=None,
        help="Output orthography mode (default: mixed).",
    )
    p_norm.add_argument(
        "--tts-frontend",
        action="store_true",
        help="Emit spoken Cyrillicized TTS front-end form instead of ASR target.",
    )
    p_norm.add_argument("--lowercase", action="store_true", help="Lowercase output text.")
    p_norm.add_argument(
        "--strip-punct", action="store_true", help="Remove punctuation from output."
    )
    p_norm.add_argument(
        "--clean-speech",
        action="store_true",
        help="Apply Clean Speech disfluency and artifact cleaning before normalization.",
    )
    p_norm.set_defaults(handler=_cmd_normalize)

    # quraq clean-speech
    p_cs = subparsers.add_parser(
        "clean-speech",
        help="Remove KK/RU/EN vocalized fillers, stutters, and ASR punctuation artifacts.",
    )
    p_cs.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Input utterance text (omit when using --stdin).",
    )
    p_cs.add_argument(
        "--stdin",
        action="store_true",
        help="Read input text from stdin instead of the positional text argument.",
    )
    p_cs.add_argument(
        "--no-fillers",
        action="store_true",
        help="Keep vocalized hesitation fillers (disable filler removal).",
    )
    p_cs.add_argument(
        "--no-stutters",
        action="store_true",
        help="Keep immediate repeated word stutters (disable stutter collapse).",
    )
    p_cs.add_argument(
        "--no-punctuation",
        action="store_true",
        help="Keep original punctuation and spacing (disable punctuation hygiene).",
    )
    p_cs.add_argument(
        "--no-case",
        action="store_true",
        help="Keep original casing (disable sentence-start capitalization).",
    )
    p_cs.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    p_cs.set_defaults(handler=_cmd_clean_speech)

    # quraq eval
    p_eval = subparsers.add_parser(
        "eval",
        help="Run dual-mode (Strict + Script-Agnostic) CS evaluation on JSONL.",
    )
    p_eval.add_argument("--input", required=True, help="Path to evaluation JSONL file.")
    p_eval.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format (default: markdown).",
    )
    p_eval.add_argument(
        "--title",
        default="Quraq Evaluation Report",
        help="Markdown report heading.",
    )
    p_eval.add_argument(
        "--train-speakers",
        default=None,
        help="Optional newline-delimited training speaker IDs file for leakage check.",
    )
    p_eval.add_argument(
        "--allow-speaker-leak",
        action="store_true",
        help="Do not fail if eval speakers overlap with --train-speakers.",
    )
    p_eval.set_defaults(handler=_cmd_eval)

    # quraq eval-calls
    p_ecalls = subparsers.add_parser(
        "eval-calls",
        help="Run stereo-aware VAD segmentation and side-by-side multi-model call evaluation.",
    )
    p_ecalls.add_argument(
        "--input",
        required=True,
        help="Path to a single call audio file or directory of call recordings.",
    )
    p_ecalls.add_argument(
        "--model",
        required=True,
        action="append",
        help="Repeatable model spec in NAME=BACKEND:MODEL_ID format.",
    )
    p_ecalls.add_argument(
        "--output",
        required=True,
        help="Output directory for staged segments and comparison reports.",
    )
    p_ecalls.add_argument(
        "--no-split-stereo",
        action="store_true",
        help="Downmix stereo calls to mono instead of splitting left/right channels.",
    )
    p_ecalls.add_argument(
        "--references",
        default=None,
        help="Optional strict RFC 8259 JSON mapping call ID/stem/filename to reference text.",
    )
    p_ecalls.add_argument("--device", default="cuda:0")
    p_ecalls.add_argument("--batch-size", type=int, default=16)
    p_ecalls.add_argument("--max-new-tokens", type=int, default=512)
    p_ecalls.add_argument(
        "--language",
        default=None,
        help="Optional forced language; omit for auto-LID code-switching.",
    )
    p_ecalls.add_argument("--context", default="", help="Optional ASR prompt context / hotwords.")
    p_ecalls.add_argument("--vad-threshold-db", type=float, default=-38.0)
    p_ecalls.add_argument("--max-segment-s", type=float, default=25.0)
    p_ecalls.add_argument("--min-speech-s", type=float, default=0.4)
    p_ecalls.add_argument("--min-silence-s", type=float, default=0.45)
    p_ecalls.add_argument("--pad-ms", type=float, default=150.0)
    p_ecalls.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Stdout report format (default: markdown).",
    )
    p_ecalls.set_defaults(handler=_cmd_eval_calls)

    # quraq data ...
    p_data = subparsers.add_parser(
        "data",
        help="Clean-room license gate, segmentation, and Aralas diagnostics.",
    )
    data_sub = p_data.add_subparsers(dest="data_command", required=True)

    p_mix = data_sub.add_parser(
        "validate-mix",
        help="Audit a data-mix YAML config against Clean-Room license rules.",
    )
    p_mix.add_argument("config", help="Path to data mix YAML file.")
    p_mix.add_argument("--format", choices=("text", "json"), default="text")
    p_mix.set_defaults(handler=_cmd_data_validate_mix)

    p_model = data_sub.add_parser(
        "check-model",
        help="Check a base model ID against license and non-sanctioned rules.",
    )
    p_model.add_argument("model_id", help="Hugging Face or canonical model identifier.")
    p_model.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_model.add_argument(
        "--allow-sanctioned",
        action="store_true",
        help="Disable non-sanctioned vendor screening check.",
    )
    p_model.set_defaults(handler=_cmd_data_check_model)

    p_seg = data_sub.add_parser(
        "segment",
        help="Re-segment long audio manifest entries <= max_duration preserving CS pairs.",
    )
    p_seg.add_argument("--input", required=True, help="Input JSONL manifest path.")
    p_seg.add_argument("--output", required=True, help="Output JSONL manifest path.")
    p_seg.add_argument("--max-duration", type=float, default=28.0)
    p_seg.add_argument("--min-duration", type=float, default=2.0)
    p_seg.add_argument(
        "--tier3-min-split",
        type=float,
        default=None,
        help="Tier-3 fallback window lower bound in seconds (default: min(20.0, 0.75 * max)).",
    )
    p_seg.set_defaults(handler=_cmd_data_segment)

    p_audit = data_sub.add_parser(
        "audit-aralas",
        help="Run speaker-overlap, duration, padding-waste, and CS diagnostics on JSONL.",
    )
    p_audit.add_argument("--input", required=True, help="Input JSONL manifest path.")
    p_audit.add_argument("--batch-size", type=int, default=32)
    p_audit.set_defaults(handler=_cmd_data_audit_aralas)

    p_prep_eval = data_sub.add_parser(
        "prepare-eval",
        help="Prepare clean HF evaluation manifests (Tim2190, FLEURS) and optional rd_only Aralas.",
    )
    p_prep_eval.add_argument("--output", required=True, help="Output evaluation directory.")
    p_prep_eval.add_argument(
        "--include-rd-only-aralas",
        action="store_true",
        help="Also build segregated rd_only/aralas/ speaker-disjoint eval manifests.",
    )
    p_prep_eval.add_argument(
        "--fleurs-configs",
        nargs="*",
        default=["kk_kz", "ru_ru", "en_us"],
        help="FLEURS language configs to ingest (default: kk_kz ru_ru en_us; pass empty to skip).",
    )
    p_prep_eval.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help=(
            "Optional cap on evaluation samples per split (never truncates Aralas train/dev audit)."
        ),
    )
    p_prep_eval.add_argument(
        "--max-segment-duration",
        type=float,
        default=28.0,
        help="Max segment duration in seconds for Aralas re-segmentation (default: 28.0).",
    )
    p_prep_eval.set_defaults(handler=_cmd_data_prepare_eval)

    p_prep_train = data_sub.add_parser(
        "prepare-train",
        help="Prepare Clean-Room Tier-1 HF training manifests with fail-closed license gating.",
    )
    p_prep_train.add_argument("--output", required=True, help="Output training corpus directory.")
    p_prep_train.add_argument(
        "--mix-config",
        required=True,
        help="Path to Clean-Room data mix YAML (must pass commercial_clean gate).",
    )
    p_prep_train.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional subset of authorized train dataset IDs to ingest.",
    )
    p_prep_train.add_argument(
        "--max-hours-per-source",
        type=float,
        default=None,
        help="Optional cap on training audio hours per source.",
    )
    p_prep_train.add_argument(
        "--max-samples-per-source",
        type=int,
        default=None,
        help="Optional cap on training utterances per source.",
    )
    p_prep_train.add_argument(
        "--max-val-hours-per-source",
        type=float,
        default=None,
        help="Optional cap on native validation audio hours per source.",
    )
    p_prep_train.add_argument(
        "--max-val-samples-per-source",
        type=int,
        default=None,
        help="Optional cap on native validation utterances per source.",
    )
    p_prep_train.add_argument("--min-duration", type=float, default=0.5)
    p_prep_train.add_argument("--max-duration", type=float, default=28.0)
    p_prep_train.add_argument("--val-ratio", type=float, default=0.01)
    p_prep_train.add_argument(
        "--no-canon-b",
        action="store_true",
        help="Disable Canon B Mixed-Script normalization on training transcripts.",
    )
    p_prep_train.set_defaults(handler=_cmd_data_prepare_train)

    p_synth_sp = data_sub.add_parser(
        "synth-splices",
        help="Synthesize Clean-Room clause-boundary CS splices with >= 1:1 monolingual controls.",
    )
    p_synth_sp.add_argument("--source-manifest", required=True, help="Clean-Room donor JSONL.")
    p_synth_sp.add_argument("--output", required=True, help="Output directory for splices.")
    p_synth_sp.add_argument("--audio-root", default=None)
    p_synth_sp.add_argument("--target-cs-hours", type=float, default=25.0)
    p_synth_sp.add_argument("--mono-ratio", type=float, default=1.0)
    p_synth_sp.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_synth_sp.add_argument("--seed", type=int, default=42)
    p_synth_sp.set_defaults(handler=_cmd_data_synth_splices)

    p_synth_tts = data_sub.add_parser(
        "synth-tts-cs",
        help="Synthesize Clean-Room dual-text intra-word hybrid CS utterances via Qwen3-TTS.",
    )
    p_synth_tts.add_argument("--ref-manifest", required=True, help="Clean-Room voice donor JSONL.")
    p_synth_tts.add_argument("--output", required=True, help="Output directory for TTS CS clips.")
    p_synth_tts.add_argument("--audio-root", default=None)
    p_synth_tts.add_argument("--count", type=int, default=5000)
    p_synth_tts.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    p_synth_tts.add_argument("--device", default="cuda:0")
    p_synth_tts.add_argument(
        "--max-cer",
        type=float,
        default=None,
        help=(
            "Max script-agnostic roundtrip CER when --asr-verifier-backend and "
            "--asr-verifier-model are set (default: 0.20)."
        ),
    )
    p_synth_tts.add_argument(
        "--asr-verifier-backend",
        choices=("qwen3_asr", "whisper", "salm", "stream"),
        default=None,
        help="Optional ASR backend for roundtrip CER verification of synthesized clips.",
    )
    p_synth_tts.add_argument(
        "--asr-verifier-model",
        default=None,
        help="Model repo ID or local checkpoint path for --asr-verifier-backend.",
    )
    p_synth_tts.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_synth_tts.add_argument("--seed", type=int, default=42)
    p_synth_tts.set_defaults(handler=_cmd_data_synth_tts_cs)

    p_prep_tel = data_sub.add_parser(
        "prepare-telephony-eval",
        help="Prepare noisy-device/telephony eval suite and optional degraded 8 kHz manifests.",
    )
    p_prep_tel.add_argument("--output", required=True, help="Output evaluation directory.")
    p_prep_tel.add_argument(
        "--include-rd-only-calls",
        action="store_true",
        help="Also ingest segregated rd_only/open_stt_calls/ real phone-call eval.",
    )
    p_prep_tel.add_argument("--max-samples", type=int, default=500)
    p_prep_tel.add_argument("--min-duration", type=float, default=1.0)
    p_prep_tel.add_argument("--max-duration", type=float, default=28.0)
    p_prep_tel.add_argument("--seed", type=int, default=42)
    p_prep_tel.add_argument(
        "--degrade-manifest",
        action="append",
        default=[],
        help="Optional repeatable SUITE=PATH manifest to degrade with the 8 kHz telephony preset.",
    )
    p_prep_tel.add_argument(
        "--allow-rd-only-degrade",
        action="store_true",
        help=(
            "Allow degrading rd_only/RED --degrade-manifest inputs into segregated "
            "rd_only/<suite>/ (never clean/)."
        ),
    )
    p_prep_tel.add_argument(
        "--skip-hf-suite",
        action="store_true",
        help="Only run --degrade-manifest without downloading HF datasets.",
    )
    p_prep_tel.add_argument(
        "--codec",
        choices=("g711_ulaw", "g711_alaw", "gsm_narrowband"),
        default="g711_ulaw",
    )
    p_prep_tel.add_argument("--snr-db", type=float, default=16.0)
    p_prep_tel.set_defaults(handler=_cmd_data_prepare_telephony_eval)

    p_stitch = data_sub.add_parser(
        "stitch-long",
        help="Stitch short Clean-Room utterances into natural 12-26 s long-form training clips.",
    )
    p_stitch.add_argument("--source-manifest", required=True, help="Clean-Room donor JSONL.")
    p_stitch.add_argument("--output", required=True, help="Output directory for stitched clips.")
    p_stitch.add_argument("--audio-root", default=None)
    p_stitch.add_argument("--target-hours", type=float, default=40.0)
    p_stitch.add_argument("--min-target-s", type=float, default=12.0)
    p_stitch.add_argument("--max-target-s", type=float, default=26.0)
    p_stitch.add_argument("--pause-ms-min", type=int, default=250)
    p_stitch.add_argument("--pause-ms-max", type=int, default=750)
    p_stitch.add_argument("--no-same-speaker-only", action="store_true")
    p_stitch.add_argument("--allow-unknown-speaker-fallback", action="store_true")
    p_stitch.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_stitch.add_argument("--seed", type=int, default=42)
    p_stitch.set_defaults(handler=_cmd_data_stitch_long)

    p_ditn = data_sub.add_parser(
        "apply-itn",
        help="Apply conservative RU/KK/EN ITN to a JSONL manifest atomically.",
    )
    p_ditn.add_argument("--input", required=True, help="Input JSONL manifest path.")
    p_ditn.add_argument("--output", required=True, help="Output JSONL manifest path.")
    p_ditn.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset of dataset IDs to transform (default: all rows).",
    )
    p_ditn.add_argument(
        "--languages",
        nargs="+",
        choices=("ru", "kk", "en"),
        default=["ru", "kk", "en"],
    )
    p_ditn.add_argument("--min-standalone", type=int, default=10)
    p_ditn.set_defaults(handler=_cmd_data_apply_itn)

    # quraq benchmark
    p_bench = subparsers.add_parser(
        "benchmark",
        help="Run multi-GPU BF16 ASR inference and dual-mode CS evaluation on a JSONL manifest.",
    )
    p_bench.add_argument("--manifest", required=True, help="Input AudioManifestEntry JSONL path.")
    p_bench.add_argument("--model", required=True, help="HF model repo ID or local checkpoint dir.")
    p_bench.add_argument(
        "--output", required=True, help="Output directory for predictions/reports."
    )
    p_bench.add_argument(
        "--backend",
        choices=("qwen3_asr", "whisper", "salm", "stream"),
        default="qwen3_asr",
        help="Inference backend (default: qwen3_asr).",
    )
    p_bench.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Explicit device list (e.g. cuda:0 cuda:1); defaults to all CUDA GPUs.",
    )
    p_bench.add_argument("--batch-size", type=int, default=16)
    p_bench.add_argument("--max-new-tokens", type=int, default=512)
    p_bench.add_argument(
        "--language",
        default=None,
        help="Optional forced language; omit for auto-LID code-switching.",
    )
    p_bench.add_argument("--context", default="", help="Optional ASR prompt context / hotwords.")
    p_bench.add_argument(
        "--audio-root", default=None, help="Override allowed root for audio paths."
    )
    p_bench.add_argument(
        "--train-speakers",
        default=None,
        help="Optional newline-delimited training speaker IDs file for fail-fast leakage check.",
    )
    p_bench.add_argument(
        "--allow-speaker-leak",
        action="store_true",
        help="Do not fail if eval speakers overlap with --train-speakers.",
    )
    p_bench.add_argument("--max-samples", type=int, default=None)
    p_bench.add_argument("--title", default=None, help="Optional Markdown report heading.")
    p_bench.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Stdout summary format (default: markdown).",
    )
    p_bench.set_defaults(handler=_cmd_benchmark)

    # quraq train ...
    p_train = subparsers.add_parser(
        "train",
        help="Validate training recipes, plan launches, and run Qwen3-ASR DDP training.",
    )
    train_sub = p_train.add_subparsers(dest="train_command", required=True)

    p_tval = train_sub.add_parser("validate", help="Validate a training recipe YAML.")
    p_tval.add_argument("config", help="Path to training recipe YAML.")
    p_tval.set_defaults(handler=_cmd_train_validate)

    p_tplan = train_sub.add_parser(
        "plan",
        help="Validate a training recipe YAML and print its launch plan.",
    )
    p_tplan.add_argument("config", help="Path to training recipe YAML.")
    p_tplan.set_defaults(handler=_cmd_train_plan)

    p_trun = train_sub.add_parser(
        "run-qwen3-asr",
        help="Run single-GPU or torchrun DDP BF16 fine-tuning for Qwen3-ASR.",
    )
    p_trun.add_argument("--train-manifest", required=True, help="Training JSONL manifest path.")
    p_trun.add_argument("--output", required=True, help="Output checkpoint and metrics directory.")
    p_trun.add_argument("--val-manifest", default=None, help="Optional validation JSONL manifest.")
    p_trun.add_argument("--base-model", default="Qwen/Qwen3-ASR-1.7B")
    p_trun.add_argument("--data-mix-config", default=None)
    p_trun.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_trun.add_argument("--audio-root", default=None)
    p_trun.add_argument("--val-audio-root", default=None)
    p_trun.add_argument("--max-epochs", type=int, default=3)
    p_trun.add_argument("--max-steps", type=int, default=None)
    p_trun.add_argument("--max-batch-duration", type=float, default=120.0)
    p_trun.add_argument("--max-batch-size", type=int, default=16)
    p_trun.add_argument("--grad-accum", type=int, default=2)
    p_trun.add_argument("--lr", type=float, default=1.5e-4)
    p_trun.add_argument("--audio-tower-lr-scale", type=float, default=0.25)
    p_trun.add_argument("--weight-decay", type=float, default=0.01)
    p_trun.add_argument("--warmup-steps", type=int, default=200)
    p_trun.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_trun.add_argument("--max-grad-norm", type=float, default=1.0)
    p_trun.add_argument("--freeze-audio-tower", action="store_true")
    p_trun.add_argument("--no-grad-ckpt", action="store_true")
    p_trun.add_argument(
        "--attn-impl",
        choices=("sdpa", "flash_attention_2", "eager"),
        default="sdpa",
    )
    p_trun.add_argument(
        "--audio-attn-impl",
        choices=("eager", "sdpa", "flash_attention_2"),
        default="eager",
        help="Attention backend for audio_tower (default: eager to prevent BF16 SDPA NaN grads).",
    )
    p_trun.add_argument(
        "--resume-from",
        default=None,
        help="Optional local checkpoint directory to resume/continually train from.",
    )
    p_trun.add_argument("--switch-lambda", type=float, default=2.0)
    p_trun.add_argument("--intra-word-lambda", type=float, default=3.0)
    p_trun.add_argument("--cs-language-tag", default="Kazakh")
    p_trun.add_argument("--speed-perturb-prob", type=float, default=0.0)
    p_trun.add_argument("--telephony-prob", type=float, default=0.0)
    p_trun.add_argument(
        "--augment-prob",
        type=float,
        default=0.0,
        help="Probability of applying waveform robustness augmentation on train clips.",
    )
    p_trun.add_argument(
        "--augment-preset",
        choices=("default", "robust_telephony"),
        default="default",
        help="Waveform augmentation preset used when --augment-prob > 0 (default: default).",
    )
    p_trun.add_argument(
        "--spec-augment-prob",
        type=float,
        default=0.0,
        help="Probability of applying SpecAugment masking on train mel features.",
    )
    p_trun.add_argument("--log-every", type=int, default=10)
    p_trun.add_argument("--eval-every", type=int, default=250)
    p_trun.add_argument("--save-every", type=int, default=500)
    p_trun.add_argument("--min-duration", type=float, default=0.5)
    p_trun.add_argument("--max-duration", type=float, default=28.0)
    p_trun.add_argument("--num-workers", type=int, default=4)
    p_trun.add_argument("--seed", type=int, default=42)
    p_trun.add_argument("--context-prompt", default="")
    p_trun.add_argument("--use-lora", action="store_true")
    p_trun.add_argument("--lora-rank", type=int, default=64)
    p_trun.add_argument("--lora-alpha", type=int, default=128)
    p_trun.set_defaults(handler=_cmd_train_run_qwen3_asr)

    p_tsalm = train_sub.add_parser(
        "run-salm",
        help="Run single-GPU or torchrun DDP BF16 training for Quraq-SALM (Whisper + Qwen3.5).",
    )
    p_tsalm.add_argument("--train-manifest", required=True)
    p_tsalm.add_argument("--output", required=True)
    p_tsalm.add_argument("--val-manifest", default=None)
    p_tsalm.add_argument("--data-mix-config", default=None)
    p_tsalm.add_argument("--audio-root", default=None)
    p_tsalm.add_argument("--val-audio-root", default=None)
    p_tsalm.add_argument("--encoder-repo", default="openai/whisper-large-v3-turbo")
    p_tsalm.add_argument("--llm-repo", default="issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer")
    p_tsalm.add_argument("--resume-from", default=None)
    p_tsalm.add_argument(
        "--stage",
        choices=("projector_warmup", "joint_finetune"),
        default="joint_finetune",
    )
    p_tsalm.add_argument("--freeze-encoder", action="store_true")
    p_tsalm.add_argument("--epochs", type=int, default=3)
    p_tsalm.add_argument("--max-steps", type=int, default=None)
    p_tsalm.add_argument("--batch-size", type=int, default=8)
    p_tsalm.add_argument("--grad-accum", type=int, default=4)
    p_tsalm.add_argument("--lr", type=float, default=1e-4)
    p_tsalm.add_argument("--encoder-lr", type=float, default=2e-5)
    p_tsalm.add_argument("--projector-lr", type=float, default=5e-4)
    p_tsalm.add_argument("--warmup-ratio", type=float, default=0.05)
    p_tsalm.add_argument("--weight-decay", type=float, default=0.01)
    p_tsalm.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tsalm.add_argument("--min-duration", type=float, default=0.5)
    p_tsalm.add_argument("--max-duration", type=float, default=28.0)
    p_tsalm.add_argument("--max-text-tokens", type=int, default=256)
    p_tsalm.add_argument("--no-lora", action="store_true")
    p_tsalm.add_argument("--lora-rank", type=int, default=64)
    p_tsalm.add_argument("--lora-alpha", type=int, default=128)
    p_tsalm.add_argument("--chunked-ce-chunk-size", type=int, default=1024)
    p_tsalm.add_argument("--no-grad-ckpt", action="store_true")
    p_tsalm.add_argument(
        "--attn-impl",
        choices=("sdpa", "flash_attention_2", "eager"),
        default="sdpa",
    )
    p_tsalm.add_argument("--switch-lambda", type=float, default=2.0)
    p_tsalm.add_argument("--intra-word-lambda", type=float, default=3.0)
    p_tsalm.add_argument("--augment-prob", type=float, default=0.0)
    p_tsalm.add_argument(
        "--augment-preset",
        choices=("default", "robust_telephony"),
        default="default",
        help="Waveform augmentation preset used when --augment-prob > 0 (default: default).",
    )
    p_tsalm.add_argument("--num-workers", type=int, default=4)
    p_tsalm.add_argument("--eval-every", type=int, default=250)
    p_tsalm.add_argument("--save-every", type=int, default=500)
    p_tsalm.add_argument("--log-every", type=int, default=10)
    p_tsalm.add_argument("--seed", type=int, default=42)
    p_tsalm.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_tsalm.set_defaults(handler=_cmd_train_run_salm)

    p_tstream = train_sub.add_parser(
        "run-stream",
        help="Run single-GPU or torchrun DDP BF16 CTC training for Quraq-Stream-0.6B (Parakeet).",
    )
    p_tstream.add_argument("--train-manifest", required=True)
    p_tstream.add_argument("--output", required=True)
    p_tstream.add_argument("--val-manifest", default=None)
    p_tstream.add_argument("--base-model", default="nvidia/parakeet-tdt-0.6b-v3")
    p_tstream.add_argument("--spm-model", default=None)
    p_tstream.add_argument("--resume-from", default=None)
    p_tstream.add_argument("--data-mix-config", default=None)
    p_tstream.add_argument("--audio-root", default=None)
    p_tstream.add_argument("--val-audio-root", default=None)
    p_tstream.add_argument("--vocab-size", type=int, default=4096)
    p_tstream.add_argument("--no-bn-to-ln", action="store_true")
    p_tstream.add_argument("--max-epochs", type=int, default=10)
    p_tstream.add_argument("--max-steps", type=int, default=None)
    p_tstream.add_argument("--batch-size", type=int, default=16)
    p_tstream.add_argument("--grad-accum", type=int, default=1)
    p_tstream.add_argument("--lr", type=float, default=3e-4)
    p_tstream.add_argument("--ctc-head-lr-scale", type=float, default=5.0)
    p_tstream.add_argument("--weight-decay", type=float, default=0.01)
    p_tstream.add_argument("--warmup-steps", type=int, default=500)
    p_tstream.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tstream.add_argument("--freeze-encoder-steps", type=int, default=0)
    p_tstream.add_argument("--no-spec-augment", action="store_true")
    p_tstream.add_argument("--augment-prob", type=float, default=0.0)
    p_tstream.add_argument(
        "--augment-preset",
        choices=("none", "mild", "default", "robust_telephony"),
        default="default",
        help=(
            "Waveform augmentation preset for streaming CTC training "
            "(none, mild, robust_telephony; 'default' maps to 'mild' when --augment-prob > 0)."
        ),
    )
    p_tstream.add_argument("--min-duration", type=float, default=0.5)
    p_tstream.add_argument("--max-duration", type=float, default=28.0)
    p_tstream.add_argument("--log-every", type=int, default=10)
    p_tstream.add_argument("--eval-every", type=int, default=250)
    p_tstream.add_argument("--save-every", type=int, default=500)
    p_tstream.add_argument("--num-workers", type=int, default=4)
    p_tstream.add_argument("--seed", type=int, default=42)
    p_tstream.add_argument(
        "--policy",
        choices=("commercial_clean", "commercial_closed", "open_sa", "rd_only"),
        default="commercial_clean",
    )
    p_tstream.set_defaults(handler=_cmd_train_run_stream)

    # quraq release ...
    p_rel = subparsers.add_parser(
        "release",
        help="Package and audit Clean-Room Hugging Face model releases.",
    )
    rel_sub = p_rel.add_subparsers(dest="release_command", required=True)

    p_pkg = rel_sub.add_parser(
        "package-hf",
        help="Stage a Clean-Room HF release directory with Model Card, LICENSE, and SHA256SUMS.",
    )
    p_pkg.add_argument("--repo-id", required=True)
    p_pkg.add_argument("--model-name", required=True)
    p_pkg.add_argument("--track", choices=("qwen3_asr", "salm", "stream"), required=True)
    p_pkg.add_argument("--base-model", required=True)
    p_pkg.add_argument("--license", choices=("apache-2.0", "cc-by-4.0"), required=True)
    p_pkg.add_argument("--checkpoint", required=True)
    p_pkg.add_argument("--output", required=True)
    p_pkg.add_argument(
        "--benchmark",
        action="append",
        default=[],
        help="Verified benchmark report in SUITE=PATH/TO/report.json format (repeatable).",
    )
    p_pkg.add_argument("--train-datasets", nargs="+", required=True)
    p_pkg.add_argument("--eval-only-datasets", nargs="*", default=[])
    p_pkg.add_argument("--training-hours", type=float, default=None)
    p_pkg.add_argument("--version", default="1.0.0")
    p_pkg.add_argument(
        "--copy-weights",
        action="store_true",
        help="Copy model weight files instead of hardlinking.",
    )
    p_pkg.add_argument(
        "--upload",
        action="store_true",
        help="Upload staged release folder to Hugging Face Hub after leak audit.",
    )
    p_pkg.add_argument(
        "--private",
        action="store_true",
        help="Create/upload Hugging Face repository as private (requires --upload).",
    )
    p_pkg.add_argument(
        "--model-card",
        default=None,
        metavar="FILE",
        help="Use this UTF-8 Markdown file (with YAML frontmatter) as README.md "
        "instead of the generated model card.",
    )
    p_pkg.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate upload preconditions without network calls (requires --upload).",
    )
    p_pkg.set_defaults(handler=_cmd_release_package_hf)

    p_raud = rel_sub.add_parser(
        "audit",
        help="Run fail-closed IP, secret, and Clean-Room leak audit on a release directory.",
    )
    p_raud.add_argument("release_dir", help="Staged Hugging Face release directory to audit.")
    p_raud.set_defaults(handler=_cmd_release_audit)

    # quraq native ...
    p_nat = subparsers.add_parser(
        "native",
        help=(
            "Inspect and benchmark optional Rust native binaries "
            "(quraq-text, quraq-dataprep, quraq-serve)."
        ),
    )
    nat_sub = p_nat.add_subparsers(dest="native_command", required=True)

    p_nat_info = nat_sub.add_parser(
        "info",
        help="Print discovered Rust native binary availability and paths as JSON.",
    )
    p_nat_info.set_defaults(handler=_cmd_native_info)

    p_nat_bench = nat_sub.add_parser(
        "bench",
        help=(
            "Benchmark Rust native alignment (with exact parity check) "
            "and optional dataprep throughput."
        ),
    )
    p_nat_bench.add_argument(
        "--pairs", type=int, default=200, help="Alignment pair count (default: 200)."
    )
    p_nat_bench.add_argument(
        "--tokens-per-seq",
        type=int,
        default=120,
        help="Reference token length per synthetic pair (default: 120).",
    )
    p_nat_bench.add_argument("--seed", type=int, default=42)
    p_nat_bench.add_argument(
        "--dataprep-files",
        type=int,
        default=0,
        help="Optional synthetic WAV count to benchmark with quraq-dataprep (default: 0 = skip).",
    )
    p_nat_bench.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional Rayon thread count for quraq-dataprep bench (1..128).",
    )
    p_nat_bench.add_argument(
        "--decode-samples",
        action="store_true",
        help="Decode full PCM waveforms during quraq-dataprep bench.",
    )
    p_nat_bench.add_argument(
        "--dedup-audio",
        action="store_true",
        help="Compute SHA-256 audio hashes during quraq-dataprep bench.",
    )
    p_nat_bench.set_defaults(handler=_cmd_native_bench)

    # quraq itn
    p_itn = subparsers.add_parser(
        "itn",
        help="Apply conservative homograph-safe RU/KK/EN Inverse Text Normalization.",
    )
    p_itn.add_argument("text", help="Input utterance text.")
    p_itn.add_argument(
        "--languages",
        nargs="+",
        choices=("ru", "kk", "en"),
        default=["ru", "kk", "en"],
    )
    p_itn.add_argument("--min-standalone", type=int, default=10)
    p_itn.set_defaults(handler=_cmd_itn)

    # quraq export ...
    p_exp = subparsers.add_parser(
        "export",
        help="Export Quraq models to production inference formats (ONNX).",
    )
    exp_sub = p_exp.add_subparsers(dest="export_command", required=True)

    p_exp_onnx = exp_sub.add_parser(
        "onnx-stream",
        help="Export a Quraq-Stream-0.6B checkpoint to ONNX with optional INT8 and parity check.",
    )
    p_exp_onnx.add_argument("--checkpoint", required=True, help="Input Quraq-Stream checkpoint.")
    p_exp_onnx.add_argument("--output", required=True, help="Output ONNX bundle directory.")
    p_exp_onnx.add_argument("--opset", type=int, default=17)
    p_exp_onnx.add_argument("--quantize-int8", action="store_true")
    p_exp_onnx.add_argument("--no-verify-parity", action="store_true")
    p_exp_onnx.add_argument("--max-parity-abs-diff", type=float, default=1e-2)
    p_exp_onnx.set_defaults(handler=_cmd_export_onnx_stream)

    # quraq eval-cascade
    p_ecas = subparsers.add_parser(
        "eval-cascade",
        help="Benchmark a live quraq-serve Dual-Engine Cascade gateway (stream/auto/flagship).",
    )
    p_ecas.add_argument("--manifest", required=True, help="Input AudioManifestEntry JSONL path.")
    p_ecas.add_argument("--gateway-url", required=True, help="Live quraq-serve base URL.")
    p_ecas.add_argument("--audio-root", default=None)
    p_ecas.add_argument(
        "--modes",
        nargs="+",
        choices=("stream", "auto", "flagship"),
        default=["stream", "auto", "flagship"],
    )
    p_ecas.add_argument(
        "--api-key-env",
        default=None,
        help="Optional environment variable name holding Bearer token (never pass raw secrets).",
    )
    p_ecas.add_argument("--timeout", type=float, default=60.0)
    p_ecas.add_argument("--max-samples", type=int, default=None)
    p_ecas.add_argument(
        "--clean-speech",
        action="store_true",
        help="Enable Clean Speech disfluency cleaning on gateway transcriptions.",
    )
    p_ecas.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_ecas.set_defaults(handler=_cmd_eval_cascade)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``quraq`` CLI."""
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = args.handler
    try:
        return int(handler(args))
    except (
        ValueError,
        OSError,
        ImportError,
        RuntimeError,
        yaml.YAMLError,
        RecursionError,
        ManifestValidationError,
        SegmentationError,
        TrainingGateError,
        CleanRoomGateError,
        NativeToolError,
        ServeBridgeError,
        ReleaseValidationError,
        ReleaseSecurityError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
