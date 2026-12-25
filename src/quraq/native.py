"""Native Rust acceleration bridge with automatic pure-Python fallback.

Discovers optional precompiled Quraq Rust workspace binaries (``quraq-text``,
``quraq-dataprep``, ``quraq-serve``) via ``QURAQ_NATIVE_BIN_DIR``, repo-local
``target/release/``, or ``PATH`` without introducing mandatory compiled build
dependencies for pure-Python installations.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import shutil
import stat
import subprocess  # noqa: S404
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Any, Literal

from quraq.eval.alignment import (
    DEFAULT_MAX_DP_CELLS,
    DEFAULT_MAX_TOKENS,
    AlignmentResult,
    EditOp,
    EditOpType,
    align_sequences,
)

LOGGER = logging.getLogger(__name__)

NativeBinaryName = Literal["quraq-text", "quraq-dataprep", "quraq-serve"]

NATIVE_BINARIES: tuple[NativeBinaryName, ...] = (
    "quraq-text",
    "quraq-dataprep",
    "quraq-serve",
)

NATIVE_BIN_DIR_ENV: str = "QURAQ_NATIVE_BIN_DIR"
MIN_NATIVE_SINGLE_TOKENS: int = 64
DEFAULT_ALIGN_TIMEOUT_S: float = 30.0
DEFAULT_ALIGN_BATCH_TIMEOUT_S: float = 60.0
DEFAULT_AUDIT_TIMEOUT_S: float = 600.0
MAX_NATIVE_STDIN_BYTES: int = 16 * 1024 * 1024  # 16 MiB (matches quraq-text)
MAX_NATIVE_STDOUT_BYTES: int = 64 * 1024 * 1024  # 64 MiB stdout memory cap
MAX_ALIGN_BATCH_CHUNK_BYTES: int = 2 * 1024 * 1024  # 2 MiB JSONL sub-batch cap
MAX_AUDIT_THREADS: int = 128
_MAX_NATIVE_JSON_U63: int = (1 << 63) - 1
_MAX_NATIVE_U32: int = (1 << 32) - 1
_MAX_NATIVE_STDERR_BYTES: int = 64 * 1024  # 64 KiB stderr memory cap
_PIPE_READ_CHUNK_BYTES: int = 65_536
_MAX_STDERR_CHARS: int = 1000

_BENCHMARK_VOCAB: tuple[str, ...] = (
    "сәлем",
    "қалайсың",
    "қосымша",
    "жаңалық",
    "жүйе",
    "бағдарлама",
    "әңгіме",
    "өтініш",
    "қызмет",
    "ақпарат",
    "привет",
    "данные",
    "проверка",
    "звонок",
    "сервер",
    "запрос",
    "модель",
    "текст",
    "время",
    "ответ",
    "deploy",
    "stream",
    "latency",
    "token",
    "audio",
    "pipeline",
    "metric",
    "update",
    "status",
    "client",
)


class NativeToolError(RuntimeError):
    """Raised when an invoked native Rust binary is missing, times out, or fails."""


def _is_windows() -> bool:
    return sys.platform == "win32" or os.name == "nt"


def _has_control_chars(value: str) -> bool:
    return "\x00" in value or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _has_traversal_components(raw_path: str) -> bool:
    return ".." in PurePosixPath(raw_path).parts or ".." in PureWindowsPath(raw_path).parts


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed.")


def _loads_strict_json(raw: str, *, context: str) -> Any:
    """Parse JSON strictly, rejecting non-finite constants (``NaN``, ``Infinity``)."""
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise NativeToolError(f"{context} returned invalid JSON: {exc}") from exc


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


def _validate_binary_name(name: object) -> NativeBinaryName:
    if isinstance(name, str) and not _has_control_chars(name):
        if name == "quraq-text":
            return "quraq-text"
        if name == "quraq-dataprep":
            return "quraq-dataprep"
        if name == "quraq-serve":
            return "quraq-serve"
    allowed = ", ".join(NATIVE_BINARIES)
    raise ValueError(f"Unsupported native binary name {name!r}; expected one of {{{allowed}}}.")


def _validate_safe_path_arg(value: Path | str, name: str) -> Path:
    if not isinstance(value, (Path, str)):
        raise ValueError(f"{name} must be a Path or str, got {type(value).__name__}.")
    raw = str(value)
    if not raw.strip():
        raise ValueError(f"{name} must be a non-empty path.")
    if raw != raw.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace.")
    if _has_control_chars(raw):
        raise ValueError(f"{name} must not contain control characters.")
    if raw.startswith("-"):
        raise ValueError(f"{name} must not start with '-' (argument injection guard).")
    if _has_traversal_components(raw):
        raise ValueError(f"{name} must not contain '..' path traversal components.")
    return Path(raw)


def _candidate_filenames(name: NativeBinaryName) -> tuple[str, ...]:
    if _is_windows():
        return (f"{name}.exe",)
    return (name,)


def _is_safe_executable(
    candidate: Path,
    *,
    allowed_root: Path | None = None,
    allow_symlink: bool = False,
) -> bool:
    """Verify ``candidate`` is a safe regular executable file."""
    raw = str(candidate)
    if _has_control_chars(raw):
        return False

    try:
        if not allow_symlink and candidate.is_symlink():
            return False
        st = candidate.stat()
    except OSError:
        return False

    if not stat.S_ISREG(st.st_mode):
        return False

    try:
        resolved_cand = candidate.resolve(strict=True)
    except OSError:
        return False

    if allowed_root is not None:
        try:
            resolved_root = allowed_root.resolve(strict=True)
            if not resolved_cand.is_relative_to(resolved_root):
                return False
        except OSError:
            return False

    if _is_windows():
        if candidate.suffix.lower() != ".exe" or resolved_cand.suffix.lower() != ".exe":
            return False
        return os.access(candidate, os.X_OK)
    return bool(st.st_mode & 0o111) and os.access(candidate, os.X_OK)


def _resolve_env_bin_dir() -> Path | None:
    """Validate and resolve ``QURAQ_NATIVE_BIN_DIR`` fail-safely (absolute dirs only)."""
    raw = os.environ.get(NATIVE_BIN_DIR_ENV)
    if raw is None or not raw.strip():
        return None
    if raw != raw.strip() or _has_control_chars(raw) or _has_traversal_components(raw):
        LOGGER.warning(
            "Ignoring unsafe %s environment variable value (contains control chars, "
            "surrounding whitespace, or '..' path traversal).",
            NATIVE_BIN_DIR_ENV,
        )
        return None
    env_dir = Path(raw)
    if not env_dir.is_absolute():
        LOGGER.warning(
            "Ignoring relative %s environment variable value; an absolute path is required.",
            NATIVE_BIN_DIR_ENV,
        )
        return None
    try:
        if env_dir.is_symlink() or not env_dir.is_dir():
            return None
        return env_dir.resolve(strict=True)
    except OSError:
        return None


def _repo_release_dir() -> Path | None:
    """Return repo-local ``target/release`` only inside an actual Cargo workspace checkout."""
    resolved = Path(__file__).resolve()
    if len(resolved.parents) < 3:
        return None
    repo_root = resolved.parents[2]
    try:
        if not (repo_root / "Cargo.toml").is_file():
            return None
    except OSError:
        return None
    return repo_root / "target" / "release"


def _find_in_windows_path(valid_name: NativeBinaryName) -> Path | None:
    """Scan absolute directories in ``PATH`` on Windows without CWD shadowing.

    Respects ``PATHEXT`` (allowing only ``.exe``) and explicitly skips relative,
    empty, control-character, or traversal entries so a stray ``.\\<name>.exe``
    in the current working directory can never shadow a legitimate binary in ``PATH``.
    """
    raw_pathext = os.environ.get("PATHEXT")
    if raw_pathext is None or not raw_pathext.strip():
        allowed_exts = {".exe"}
    else:
        allowed_exts = {
            ext.strip().lower()
            for ext in raw_pathext.replace(";", os.pathsep).split(os.pathsep)
            if ext.strip()
        }
    if ".exe" not in allowed_exts:
        return None

    raw_path = os.environ.get("PATH", "")
    if not raw_path:
        return None

    exe_name = f"{valid_name}.exe"
    for entry in raw_path.split(os.pathsep):
        cleaned = entry.strip().strip('"')
        if not cleaned or _has_control_chars(cleaned) or _has_traversal_components(cleaned):
            continue
        dir_path = Path(cleaned)
        if not dir_path.is_absolute():
            continue
        try:
            if not dir_path.is_dir():
                continue
        except OSError:
            continue
        candidate = dir_path / exe_name
        if _is_safe_executable(candidate, allow_symlink=True):
            try:
                return candidate.resolve(strict=True)
            except OSError:
                continue
    return None


def find_native_binary(name: NativeBinaryName) -> Path | None:
    """Discover a compiled Quraq native Rust binary safely.

    Search order:
    1. ``QURAQ_NATIVE_BIN_DIR`` environment variable (absolute directory; regular
       non-symlink executable inside the directory, rejecting ``..`` and control chars).
    2. Repo-local ``target/release/<name>[.exe]`` (only when ``Cargo.toml`` exists).
    3. System ``PATH``: on Windows, scans absolute ``PATH`` directories directly
       (respecting ``PATHEXT`` for ``.exe``) so CWD binaries never shadow ``PATH``;
       on POSIX, uses ``shutil.which(name)`` while rejecting relative / unsafe hits.
    """
    valid_name = _validate_binary_name(name)
    filenames = _candidate_filenames(valid_name)

    env_dir = _resolve_env_bin_dir()
    if env_dir is not None:
        for fname in filenames:
            candidate = env_dir / fname
            if _is_safe_executable(candidate, allowed_root=env_dir, allow_symlink=False):
                return candidate.resolve(strict=True)

    release_dir = _repo_release_dir()
    if release_dir is not None and not release_dir.is_symlink() and release_dir.is_dir():
        try:
            resolved_release = release_dir.resolve(strict=True)
        except OSError:
            resolved_release = None
        if resolved_release is not None:
            for fname in filenames:
                candidate = resolved_release / fname
                if _is_safe_executable(
                    candidate, allowed_root=resolved_release, allow_symlink=False
                ):
                    return candidate.resolve(strict=True)

    if _is_windows():
        return _find_in_windows_path(valid_name)

    which_hit = shutil.which(valid_name)
    if (
        which_hit is not None
        and not _has_control_chars(which_hit)
        and not _has_traversal_components(which_hit)
    ):
        candidate = Path(which_hit)
        if candidate.is_absolute() and _is_safe_executable(candidate, allow_symlink=True):
            try:
                return candidate.resolve(strict=True)
            except OSError:
                return None

    return None


def native_capabilities() -> dict[str, Any]:
    """Report availability and resolved paths for all Quraq native Rust binaries."""
    binaries: dict[str, dict[str, Any]] = {}
    for name in NATIVE_BINARIES:
        resolved = find_native_binary(name)
        binaries[name] = {
            "available": resolved is not None,
            "path": str(resolved) if resolved is not None else None,
        }
    return {
        "any_available": any(info["available"] for info in binaries.values()),
        "all_available": all(info["available"] for info in binaries.values()),
        "binaries": binaries,
    }


def _normalize_token_sequence(tokens: Sequence[str], name: str) -> list[str]:
    if isinstance(tokens, (bytes, bytearray)) or not isinstance(tokens, Sequence):
        raise ValueError(f"{name} must be a sequence of strings, got {type(tokens).__name__}.")
    result: list[str] = []
    for idx, item in enumerate(tokens):
        if not isinstance(item, str):
            raise ValueError(f"{name}[{idx}] must be a str, got {type(item).__name__}.")
        result.append(item)
    return result


def _validate_alignment_bounds(
    ref_list: list[str],
    hyp_list: list[str],
    *,
    max_tokens: int,
    max_dp_cells: int,
) -> None:
    m = len(ref_list)
    n = len(hyp_list)
    if m > max_tokens or n > max_tokens:
        raise ValueError(f"Sequence length exceeds max_tokens={max_tokens} (ref={m}, hyp={n})")
    if m > 0 and n > 0 and m * n > max_dp_cells:
        raise ValueError(f"Alignment grid {m}x{n}={m * n} exceeds max_dp_cells={max_dp_cells}")


def _sanitize_stderr(stderr: str) -> str:
    cleaned = "".join(ch if ch >= " " or ch in ("\n", "\t") else " " for ch in stderr).strip()
    if len(cleaned) > _MAX_STDERR_CHARS:
        return cleaned[:_MAX_STDERR_CHARS] + "...(truncated)"
    return cleaned


def _parse_optional_idx(
    value: object,
    name: str,
    *,
    upper_bound: int,
) -> int | None:
    if value is None:
        return None
    idx = _require_strict_int(value, name, min_value=0)
    if idx >= upper_bound:
        raise NativeToolError(f"Native alignment {name}={idx} out of bounds [0, {upper_bound}).")
    return idx


def _parse_alignment_payload(
    payload: Any,
    ref_list: list[str],
    hyp_list: list[str],
) -> AlignmentResult:
    """Strictly validate and convert a native JSON alignment dict to ``AlignmentResult``."""
    if not isinstance(payload, dict):
        raise NativeToolError(
            f"Native alignment output must be a JSON object, got {type(payload).__name__}."
        )

    try:
        hits = _require_strict_int(payload.get("hits"), "hits", min_value=0)
        subs = _require_strict_int(payload.get("substitutions"), "substitutions", min_value=0)
        dels = _require_strict_int(payload.get("deletions"), "deletions", min_value=0)
        ins = _require_strict_int(payload.get("insertions"), "insertions", min_value=0)
        ref_len = _require_strict_int(payload.get("ref_len", len(ref_list)), "ref_len", min_value=0)
        hyp_len = _require_strict_int(payload.get("hyp_len", len(hyp_list)), "hyp_len", min_value=0)
    except ValueError as exc:
        raise NativeToolError(f"Invalid native alignment counts: {exc}") from exc

    if ref_len != len(ref_list) or hyp_len != len(hyp_list):
        raise NativeToolError(
            f"Native alignment lengths ({ref_len}, {hyp_len}) do not match input "
            f"({len(ref_list)}, {len(hyp_list)})."
        )
    if hits + subs + dels != ref_len or hits + subs + ins != hyp_len:
        raise NativeToolError(
            f"Inconsistent native alignment counts: hits={hits}, subs={subs}, dels={dels}, "
            f"ins={ins}, ref_len={ref_len}, hyp_len={hyp_len}."
        )

    raw_ops = payload.get("ops")
    if not isinstance(raw_ops, list):
        raise NativeToolError("Native alignment output is missing 'ops' list.")

    ops: list[EditOp] = []
    expected_ref_idx = 0
    expected_hyp_idx = 0
    op_hits = 0
    op_subs = 0
    op_dels = 0
    op_ins = 0

    for idx, raw_op in enumerate(raw_ops):
        if not isinstance(raw_op, dict):
            raise NativeToolError(f"Native alignment ops[{idx}] must be a JSON object.")
        op_name = raw_op.get("op")
        op_typed: EditOpType
        if op_name == "equal":
            op_typed = "equal"
        elif op_name == "substitute":
            op_typed = "substitute"
        elif op_name == "delete":
            op_typed = "delete"
        elif op_name == "insert":
            op_typed = "insert"
        else:
            raise NativeToolError(f"Native alignment ops[{idx}].op={op_name!r} is invalid.")
        try:
            ref_idx = _parse_optional_idx(
                raw_op.get("ref_idx"), f"ops[{idx}].ref_idx", upper_bound=ref_len
            )
            hyp_idx = _parse_optional_idx(
                raw_op.get("hyp_idx"), f"ops[{idx}].hyp_idx", upper_bound=hyp_len
            )
        except ValueError as exc:
            raise NativeToolError(f"Invalid native alignment op index: {exc}") from exc

        if op_typed == "equal":
            if ref_idx != expected_ref_idx or hyp_idx != expected_hyp_idx:
                raise NativeToolError(
                    f"Native alignment ops[{idx}] (equal) expected indices "
                    f"({expected_ref_idx}, {expected_hyp_idx}), got ({ref_idx}, {hyp_idx})."
                )
            if ref_list[ref_idx] != hyp_list[hyp_idx]:
                raise NativeToolError(
                    f"Native alignment ops[{idx}] (equal) has unequal tokens "
                    f"{ref_list[ref_idx]!r} != {hyp_list[hyp_idx]!r}."
                )
            expected_ref_idx += 1
            expected_hyp_idx += 1
            op_hits += 1
        elif op_typed == "substitute":
            if ref_idx != expected_ref_idx or hyp_idx != expected_hyp_idx:
                raise NativeToolError(
                    f"Native alignment ops[{idx}] (substitute) expected indices "
                    f"({expected_ref_idx}, {expected_hyp_idx}), got ({ref_idx}, {hyp_idx})."
                )
            if ref_list[ref_idx] == hyp_list[hyp_idx]:
                raise NativeToolError(
                    f"Native alignment ops[{idx}] (substitute) has identical tokens "
                    f"{ref_list[ref_idx]!r}."
                )
            expected_ref_idx += 1
            expected_hyp_idx += 1
            op_subs += 1
        elif op_typed == "delete":
            if ref_idx != expected_ref_idx or hyp_idx is not None:
                raise NativeToolError(
                    f"Native alignment ops[{idx}] (delete) expected indices "
                    f"({expected_ref_idx}, None), got ({ref_idx}, {hyp_idx})."
                )
            expected_ref_idx += 1
            op_dels += 1
        else:
            if ref_idx is not None or hyp_idx != expected_hyp_idx:
                raise NativeToolError(
                    f"Native alignment ops[{idx}] (insert) expected indices "
                    f"(None, {expected_hyp_idx}), got ({ref_idx}, {hyp_idx})."
                )
            expected_hyp_idx += 1
            op_ins += 1

        exp_ref_tok = ref_list[ref_idx] if ref_idx is not None else None
        exp_hyp_tok = hyp_list[hyp_idx] if hyp_idx is not None else None

        if "ref_token" in raw_op:
            provided_ref_tok = raw_op["ref_token"]
            if provided_ref_tok != exp_ref_tok:
                raise NativeToolError(
                    f"Native alignment ops[{idx}].ref_token={provided_ref_tok!r} "
                    f"does not match expected {exp_ref_tok!r}."
                )
        if "hyp_token" in raw_op:
            provided_hyp_tok = raw_op["hyp_token"]
            if provided_hyp_tok != exp_hyp_tok:
                raise NativeToolError(
                    f"Native alignment ops[{idx}].hyp_token={provided_hyp_tok!r} "
                    f"does not match expected {exp_hyp_tok!r}."
                )

        ops.append(EditOp(op_typed, ref_idx, hyp_idx, exp_ref_tok, exp_hyp_tok))

    if expected_ref_idx != ref_len or expected_hyp_idx != hyp_len:
        raise NativeToolError(
            f"Native alignment ops traversed ({expected_ref_idx}, {expected_hyp_idx}) "
            f"tokens, expected ({ref_len}, {hyp_len})."
        )
    if (op_hits, op_subs, op_dels, op_ins) != (hits, subs, dels, ins):
        raise NativeToolError(
            f"Native alignment op counts ({op_hits}, {op_subs}, {op_dels}, {op_ins}) "
            f"do not match summary ({hits}, {subs}, {dels}, {ins})."
        )

    return AlignmentResult(
        hits=hits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_len=ref_len,
        hyp_len=hyp_len,
        ops=ops,
    )


def _close_stream_quietly(stream: IO[bytes] | None) -> None:
    if stream is None:
        return
    with contextlib.suppress(OSError):
        stream.close()


def _kill_and_reap(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=5.0)


def _run_native_subprocess(
    cmd: list[str],
    *,
    stdin_text: str | None,
    timeout_s: float,
    tool_label: str,
) -> str:
    """Execute a validated native binary with bounded streaming pipes (never ``shell=True``)."""
    stdin_bytes: bytes | None = None
    if stdin_text is not None:
        stdin_bytes = stdin_text.encode("utf-8")
        if len(stdin_bytes) > MAX_NATIVE_STDIN_BYTES:
            raise NativeToolError(
                f"Native stdin payload size ({len(stdin_bytes)} bytes) exceeds "
                f"MAX_NATIVE_STDIN_BYTES={MAX_NATIVE_STDIN_BYTES}."
            )

    try:
        proc: subprocess.Popen[bytes] = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise NativeToolError(f"Failed to execute {tool_label}: {exc}") from exc

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_overflow = False
    stdout_bytes_seen = 0

    def _write_stdin(pipe: IO[bytes], data: bytes) -> None:
        try:
            view = memoryview(data)
            for offset in range(0, len(view), _PIPE_READ_CHUNK_BYTES):
                pipe.write(view[offset : offset + _PIPE_READ_CHUNK_BYTES])
            pipe.flush()
        except OSError:
            pass
        finally:
            _close_stream_quietly(pipe)

    def _read_stdout(pipe: IO[bytes]) -> None:
        nonlocal stdout_overflow, stdout_bytes_seen
        max_bytes = MAX_NATIVE_STDOUT_BYTES
        try:
            while True:
                remaining = (max_bytes + 1) - stdout_bytes_seen
                read_size = min(_PIPE_READ_CHUNK_BYTES, max(1, remaining))
                chunk = pipe.read(read_size)
                if not chunk:
                    break
                stdout_bytes_seen += len(chunk)
                if stdout_bytes_seen > max_bytes:
                    stdout_overflow = True
                    with contextlib.suppress(OSError):
                        proc.kill()
                    break
                stdout_buf.extend(chunk)
        except OSError:
            pass
        finally:
            _close_stream_quietly(pipe)

    def _read_stderr(pipe: IO[bytes]) -> None:
        try:
            while True:
                chunk = pipe.read(_PIPE_READ_CHUNK_BYTES)
                if not chunk:
                    break
                room = _MAX_NATIVE_STDERR_BYTES - len(stderr_buf)
                if room > 0:
                    stderr_buf.extend(chunk[:room])
        except OSError:
            pass
        finally:
            _close_stream_quietly(pipe)

    threads: list[threading.Thread] = []
    try:
        if stdin_bytes is not None and proc.stdin is not None:
            t_in = threading.Thread(
                target=_write_stdin, args=(proc.stdin, stdin_bytes), daemon=True
            )
            t_in.start()
            threads.append(t_in)
        if proc.stdout is not None:
            t_out = threading.Thread(target=_read_stdout, args=(proc.stdout,), daemon=True)
            t_out.start()
            threads.append(t_out)
        if proc.stderr is not None:
            t_err = threading.Thread(target=_read_stderr, args=(proc.stderr,), daemon=True)
            t_err.start()
            threads.append(t_err)

        returncode = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        _kill_and_reap(proc)
        for thread in threads:
            thread.join(timeout=1.0)
        raise NativeToolError(f"{tool_label} timed out after {timeout_s:g}s.") from exc
    except BaseException:
        _kill_and_reap(proc)
        for thread in threads:
            thread.join(timeout=1.0)
        raise

    for thread in threads:
        thread.join(timeout=5.0)

    if stdout_overflow:
        raise NativeToolError(
            f"{tool_label} stdout size ({stdout_bytes_seen} bytes) exceeds "
            f"MAX_NATIVE_STDOUT_BYTES={MAX_NATIVE_STDOUT_BYTES}."
        )

    if returncode != 0:
        err_text = bytes(stderr_buf).decode("utf-8", errors="replace")
        err_detail = _sanitize_stderr(err_text)
        suffix = f": {err_detail}" if err_detail else ""
        raise NativeToolError(f"{tool_label} failed with exit code {returncode}{suffix}")

    try:
        return bytes(stdout_buf).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NativeToolError(f"{tool_label} emitted non-UTF-8 stdout: {exc}") from exc


def align_sequences_fast(
    ref: Sequence[str],
    hyp: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_dp_cells: int = DEFAULT_MAX_DP_CELLS,
    prefer_native: bool = True,
    timeout_s: float = DEFAULT_ALIGN_TIMEOUT_S,
    min_native_tokens: int = MIN_NATIVE_SINGLE_TOKENS,
    fallback_on_error: bool = False,
) -> AlignmentResult:
    """Compute optimal Levenshtein alignment using ``quraq-text`` when beneficial, else Python.

    For tiny single sequences (``max(len(ref), len(hyp)) < min_native_tokens``) or empty
    sequences, pure-Python ``align_sequences`` avoids subprocess-spawn overhead. Use
    :func:`align_batch_fast` to amortize a single native invocation across many pairs.
    """
    max_tok = _require_strict_int(max_tokens, "max_tokens", min_value=0)
    max_cells = _require_strict_int(max_dp_cells, "max_dp_cells", min_value=0)
    _require_bool(prefer_native, "prefer_native")
    _require_bool(fallback_on_error, "fallback_on_error")
    timeout = _require_finite_float(timeout_s, "timeout_s", min_value=0.0, strict_min=True)
    min_tok = _require_strict_int(min_native_tokens, "min_native_tokens", min_value=0)

    ref_list = _normalize_token_sequence(ref, "ref")
    hyp_list = _normalize_token_sequence(hyp, "hyp")
    _validate_alignment_bounds(ref_list, hyp_list, max_tokens=max_tok, max_dp_cells=max_cells)

    if (
        not prefer_native
        or len(ref_list) == 0
        or len(hyp_list) == 0
        or max(len(ref_list), len(hyp_list)) < min_tok
    ):
        return align_sequences(ref_list, hyp_list, max_tokens=max_tok, max_dp_cells=max_cells)

    binary = find_native_binary("quraq-text")
    if binary is None:
        return align_sequences(ref_list, hyp_list, max_tokens=max_tok, max_dp_cells=max_cells)

    payload = json.dumps(
        {
            "ref": ref_list,
            "hyp": hyp_list,
            "max_tokens": min(max_tok, _MAX_NATIVE_JSON_U63),
            "max_dp_cells": min(max_cells, _MAX_NATIVE_JSON_U63),
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    try:
        stdout = _run_native_subprocess(
            [str(binary), "align", "--stdin-json"],
            stdin_text=payload,
            timeout_s=timeout,
            tool_label="quraq-text align",
        )
        parsed = _loads_strict_json(stdout, context="quraq-text align")
        return _parse_alignment_payload(parsed, ref_list, hyp_list)
    except NativeToolError:
        if not fallback_on_error:
            raise
        LOGGER.warning("quraq-text align failed; falling back to pure-Python align_sequences.")
        return align_sequences(ref_list, hyp_list, max_tokens=max_tok, max_dp_cells=max_cells)


def align_batch_fast(
    pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_dp_cells: int = DEFAULT_MAX_DP_CELLS,
    prefer_native: bool = True,
    timeout_s: float = DEFAULT_ALIGN_BATCH_TIMEOUT_S,
    fallback_on_error: bool = False,
) -> list[AlignmentResult]:
    """Align a batch of ``(ref, hyp)`` token sequences in ONE native ``quraq-text`` call.

    Falls back seamlessly to pure-Python :func:`quraq.eval.alignment.align_sequences`
    when ``quraq-text`` is unavailable or ``prefer_native=False``.
    """
    max_tok = _require_strict_int(max_tokens, "max_tokens", min_value=0)
    max_cells = _require_strict_int(max_dp_cells, "max_dp_cells", min_value=0)
    _require_bool(prefer_native, "prefer_native")
    _require_bool(fallback_on_error, "fallback_on_error")
    timeout = _require_finite_float(timeout_s, "timeout_s", min_value=0.0, strict_min=True)

    if isinstance(pairs, (str, bytes, bytearray)) or not isinstance(pairs, Sequence):
        raise ValueError(
            f"pairs must be a sequence of (ref, hyp) pairs, got {type(pairs).__name__}."
        )

    normalized_pairs: list[tuple[list[str], list[str]]] = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"pairs[{idx}] must be a 2-tuple of (ref, hyp).")
        ref_list = _normalize_token_sequence(pair[0], f"pairs[{idx}][0]")
        hyp_list = _normalize_token_sequence(pair[1], f"pairs[{idx}][1]")
        _validate_alignment_bounds(ref_list, hyp_list, max_tokens=max_tok, max_dp_cells=max_cells)
        normalized_pairs.append((ref_list, hyp_list))

    if not normalized_pairs:
        return []

    binary = find_native_binary("quraq-text") if prefer_native else None
    if binary is None:
        return [
            align_sequences(r, h, max_tokens=max_tok, max_dp_cells=max_cells)
            for r, h in normalized_pairs
        ]

    wire_max_tok = min(max_tok, _MAX_NATIVE_JSON_U63)
    wire_max_cells = min(max_cells, _MAX_NATIVE_JSON_U63)

    # Chunk large batches into <= MAX_ALIGN_BATCH_CHUNK_BYTES (2 MiB) JSONL payloads so
    # corpus-scale evaluations never hit the 16 MiB stdin or 64 MiB stdout cap.
    chunks: list[tuple[list[tuple[list[str], list[str]]], list[str]]] = []
    cur_pairs: list[tuple[list[str], list[str]]] = []
    cur_lines: list[str] = []
    cur_bytes = 0

    for r, h in normalized_pairs:
        line = json.dumps(
            {
                "ref": r,
                "hyp": h,
                "max_tokens": wire_max_tok,
                "max_dp_cells": wire_max_cells,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        line_bytes = len(line.encode("utf-8")) + 1  # account for trailing '\n'
        if cur_lines and cur_bytes + line_bytes > MAX_ALIGN_BATCH_CHUNK_BYTES:
            chunks.append((cur_pairs, cur_lines))
            cur_pairs = []
            cur_lines = []
            cur_bytes = 0
        cur_pairs.append((r, h))
        cur_lines.append(line)
        cur_bytes += line_bytes

    if cur_lines:
        chunks.append((cur_pairs, cur_lines))

    deadline = time.monotonic() + timeout
    try:
        results: list[AlignmentResult] = []
        for chunk_pairs, chunk_lines in chunks:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise NativeToolError(f"quraq-text align-batch timed out after {timeout:g}s.")
            stdin_payload = "\n".join(chunk_lines) + "\n"
            stdout = _run_native_subprocess(
                [str(binary), "align-batch", "--stdin-jsonl"],
                stdin_text=stdin_payload,
                timeout_s=remaining,
                tool_label="quraq-text align-batch",
            )
            raw_lines = [line for line in stdout.splitlines() if line.strip()]
            parsed_items: list[Any]
            if len(raw_lines) == 1 and raw_lines[0].lstrip().startswith("["):
                loaded = _loads_strict_json(raw_lines[0], context="quraq-text align-batch")
                if not isinstance(loaded, list):
                    raise NativeToolError("quraq-text align-batch returned non-list JSON array.")
                parsed_items = loaded
            else:
                parsed_items = [
                    _loads_strict_json(line, context=f"quraq-text align-batch (line {line_idx})")
                    for line_idx, line in enumerate(raw_lines)
                ]

            if len(parsed_items) != len(chunk_pairs):
                raise NativeToolError(
                    f"quraq-text align-batch returned {len(parsed_items)} results "
                    f"for {len(chunk_pairs)} input pairs."
                )

            results.extend(
                _parse_alignment_payload(item, r, h)
                for item, (r, h) in zip(parsed_items, chunk_pairs, strict=True)
            )
        return results
    except NativeToolError:
        if not fallback_on_error:
            raise
        LOGGER.warning("quraq-text align-batch failed; falling back to pure-Python alignment.")
        return [
            align_sequences(r, h, max_tokens=max_tok, max_dp_cells=max_cells)
            for r, h in normalized_pairs
        ]


def audit_manifest_native(
    manifest_path: Path | str,
    audio_root: Path | str,
    *,
    exclude_manifests: Sequence[Path | str] = (),
    out_manifest: Path | str | None = None,
    min_duration_s: float | None = None,
    max_duration_s: float | None = None,
    required_sample_rate_hz: int | None = None,
    decode_samples: bool = False,
    max_clipped_ratio: float | None = None,
    dedup_audio: bool = False,
    dedup_text: bool = False,
    threads: int | None = None,
    timeout_s: float = DEFAULT_AUDIT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run native Rust ``quraq-dataprep audit`` safely and return its parsed JSON report.

    Raises:
        ValueError: If any path or flag argument is invalid.
        FileNotFoundError: If ``manifest_path``, ``audio_root``, or an excluded manifest is missing.
        NativeToolError: (subclass of ``RuntimeError``) If ``quraq-dataprep`` is missing,
            times out, exits non-zero, or emits malformed JSON.
    """
    manifest_p = _validate_safe_path_arg(manifest_path, "manifest_path")
    audio_root_p = _validate_safe_path_arg(audio_root, "audio_root")
    _require_bool(decode_samples, "decode_samples")
    _require_bool(dedup_audio, "dedup_audio")
    _require_bool(dedup_text, "dedup_text")
    timeout = _require_finite_float(timeout_s, "timeout_s", min_value=0.0, strict_min=True)

    min_dur_val: float | None = (
        _require_finite_float(min_duration_s, "min_duration_s", min_value=0.0)
        if min_duration_s is not None
        else None
    )
    max_dur_val: float | None = (
        _require_finite_float(max_duration_s, "max_duration_s", min_value=0.0, strict_min=True)
        if max_duration_s is not None
        else None
    )
    if min_dur_val is not None and max_dur_val is not None and min_dur_val > max_dur_val:
        raise ValueError(
            f"min_duration_s ({min_dur_val}) must be <= max_duration_s ({max_dur_val})."
        )

    req_sr_val: int | None = (
        _require_strict_int(
            required_sample_rate_hz,
            "required_sample_rate_hz",
            min_value=1,
            max_value=_MAX_NATIVE_U32,
        )
        if required_sample_rate_hz is not None
        else None
    )
    max_clip_val: float | None = (
        _require_finite_float(
            max_clipped_ratio,
            "max_clipped_ratio",
            min_value=0.0,
            max_value=1.0,
        )
        if max_clipped_ratio is not None
        else None
    )

    if threads is not None:
        threads_val: int | None = _require_strict_int(
            threads, "threads", min_value=1, max_value=MAX_AUDIT_THREADS
        )
    else:
        threads_val = None

    if isinstance(exclude_manifests, (str, bytes, bytearray)) or not isinstance(
        exclude_manifests, Sequence
    ):
        raise ValueError("exclude_manifests must be a sequence of Path/str.")
    exclude_paths = [
        _validate_safe_path_arg(item, f"exclude_manifests[{idx}]")
        for idx, item in enumerate(exclude_manifests)
    ]
    out_manifest_p = (
        _validate_safe_path_arg(out_manifest, "out_manifest") if out_manifest is not None else None
    )

    if not manifest_p.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_p}")
    if not audio_root_p.is_dir():
        raise FileNotFoundError(f"Audio root directory not found: {audio_root_p}")
    for excl in exclude_paths:
        if not excl.is_file():
            raise FileNotFoundError(f"Excluded manifest file not found: {excl}")

    manifest_resolved = manifest_p.resolve(strict=True)
    audio_root_resolved = audio_root_p.resolve(strict=True)
    exclude_resolved = [excl.resolve(strict=True) for excl in exclude_paths]

    out_manifest_resolved: Path | None = None
    if out_manifest_p is not None:
        if out_manifest_p.is_symlink():
            raise ValueError(f"out_manifest must not be a symlink: {out_manifest_p}")
        if out_manifest_p.is_dir():
            raise ValueError(f"out_manifest must not be a directory: {out_manifest_p}")
        out_manifest_resolved = out_manifest_p.resolve(strict=False)

    binary = find_native_binary("quraq-dataprep")
    if binary is None:
        raise NativeToolError(
            "Native binary 'quraq-dataprep' was not found. Build it with "
            "'cargo build --release --bin quraq-dataprep' or set QURAQ_NATIVE_BIN_DIR."
        )

    cmd: list[str] = [
        str(binary),
        "audit",
        f"--manifest={manifest_resolved}",
        f"--audio-root={audio_root_resolved}",
    ]
    for excl in exclude_resolved:
        cmd.append(f"--exclude-manifest={excl}")
    if out_manifest_resolved is not None:
        cmd.append(f"--out-manifest={out_manifest_resolved}")
    if min_dur_val is not None:
        cmd.append(f"--min-duration-s={min_dur_val}")
    if max_dur_val is not None:
        cmd.append(f"--max-duration-s={max_dur_val}")
    if req_sr_val is not None:
        cmd.append(f"--required-sample-rate-hz={req_sr_val}")
    if decode_samples:
        cmd.append("--decode-samples")
    if max_clip_val is not None:
        cmd.append(f"--max-clipped-ratio={max_clip_val}")
    if dedup_audio:
        cmd.append("--dedup-audio")
    if dedup_text:
        cmd.append("--dedup-text")
    if threads_val is not None:
        cmd.append(f"--threads={threads_val}")

    stdout = _run_native_subprocess(
        cmd,
        stdin_text=None,
        timeout_s=timeout,
        tool_label="quraq-dataprep audit",
    )
    report = _loads_strict_json(stdout, context="quraq-dataprep audit")
    if not isinstance(report, dict):
        raise NativeToolError(
            f"quraq-dataprep audit must return a JSON object, got {type(report).__name__}."
        )
    return report


def _generate_synthetic_alignment_pairs(
    num_pairs: int,
    tokens_per_seq: int,
    seed: int,
) -> list[tuple[list[str], list[str]]]:
    rng = random.Random(seed)  # noqa: S311
    vocab_len = len(_BENCHMARK_VOCAB)
    pairs: list[tuple[list[str], list[str]]] = []
    for _ in range(num_pairs):
        ref = [_BENCHMARK_VOCAB[rng.randrange(vocab_len)] for _ in range(tokens_per_seq)]
        hyp: list[str] = []
        for tok in ref:
            draw = rng.random()
            if draw < 0.08:
                # Substitute
                hyp.append(_BENCHMARK_VOCAB[rng.randrange(vocab_len)])
            elif draw < 0.12:
                # Delete
                continue
            elif draw < 0.16:
                # Insert + keep
                hyp.append(_BENCHMARK_VOCAB[rng.randrange(vocab_len)])
                hyp.append(tok)
            else:
                hyp.append(tok)
        pairs.append((ref, hyp))
    return pairs


def benchmark_alignment_vs_python(
    num_pairs: int = 200,
    tokens_per_seq: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark pure-Python ``align_sequences`` against native ``align_batch_fast``.

    Generates deterministic trilingual KK/RU/EN token pairs with synthetic edits,
    measures wall-clock timings, verifies exact alignment parity, and returns a
    JSON-serializable summary (cleanly reporting ``native_available: False`` when
    ``quraq-text`` has not been built).
    """
    n_pairs = _require_strict_int(num_pairs, "num_pairs", min_value=1, max_value=100_000)
    n_toks = _require_strict_int(
        tokens_per_seq,
        "tokens_per_seq",
        min_value=1,
        max_value=DEFAULT_MAX_TOKENS // 2,
    )
    seed_val = _require_strict_int(seed, "seed")
    if 2 * n_toks * n_toks > DEFAULT_MAX_DP_CELLS:
        raise ValueError(
            f"Worst-case alignment grid 2 * tokens_per_seq^2 ({2 * n_toks * n_toks}) exceeds "
            f"DEFAULT_MAX_DP_CELLS={DEFAULT_MAX_DP_CELLS}."
        )

    pairs = _generate_synthetic_alignment_pairs(n_pairs, n_toks, seed_val)

    t0 = time.perf_counter()
    py_results = [align_sequences(ref, hyp) for ref, hyp in pairs]
    py_elapsed_s = time.perf_counter() - t0

    native_bin = find_native_binary("quraq-text")
    if native_bin is None:
        return {
            "num_pairs": n_pairs,
            "tokens_per_seq": n_toks,
            "seed": seed_val,
            "python_seconds": round(py_elapsed_s, 6),
            "python_ms": round(py_elapsed_s * 1000.0, 3),
            "native_available": False,
            "native_binary": None,
            "native_seconds": None,
            "native_ms": None,
            "speedup": None,
            "parity_exact": None,
        }

    t1 = time.perf_counter()
    native_results = align_batch_fast(pairs, prefer_native=True)
    native_elapsed_s = time.perf_counter() - t1

    parity_exact = len(native_results) == len(py_results) and all(
        nr.hits == pr.hits
        and nr.substitutions == pr.substitutions
        and nr.deletions == pr.deletions
        and nr.insertions == pr.insertions
        and nr.ref_len == pr.ref_len
        and nr.hyp_len == pr.hyp_len
        and nr.ops == pr.ops
        for nr, pr in zip(native_results, py_results, strict=True)
    )
    speedup = py_elapsed_s / max(native_elapsed_s, 1e-9)

    return {
        "num_pairs": n_pairs,
        "tokens_per_seq": n_toks,
        "seed": seed_val,
        "python_seconds": round(py_elapsed_s, 6),
        "python_ms": round(py_elapsed_s * 1000.0, 3),
        "native_available": True,
        "native_binary": str(native_bin),
        "native_seconds": round(native_elapsed_s, 6),
        "native_ms": round(native_elapsed_s * 1000.0, 3),
        "speedup": round(speedup, 3),
        "parity_exact": parity_exact,
    }


__all__ = [
    "DEFAULT_ALIGN_BATCH_TIMEOUT_S",
    "DEFAULT_ALIGN_TIMEOUT_S",
    "DEFAULT_AUDIT_TIMEOUT_S",
    "MAX_ALIGN_BATCH_CHUNK_BYTES",
    "MAX_AUDIT_THREADS",
    "MAX_NATIVE_STDIN_BYTES",
    "MAX_NATIVE_STDOUT_BYTES",
    "MIN_NATIVE_SINGLE_TOKENS",
    "NATIVE_BINARIES",
    "NATIVE_BIN_DIR_ENV",
    "NativeBinaryName",
    "NativeToolError",
    "align_batch_fast",
    "align_sequences_fast",
    "audit_manifest_native",
    "benchmark_alignment_vs_python",
    "find_native_binary",
    "native_capabilities",
]
