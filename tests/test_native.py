"""Unit tests for quraq.native Rust acceleration bridge and pure-Python fallbacks."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from quraq import native
from quraq.eval.alignment import AlignmentResult, align_sequences
from quraq.native import (
    MAX_ALIGN_BATCH_CHUNK_BYTES,
    MAX_AUDIT_THREADS,
    MAX_NATIVE_STDIN_BYTES,
    MAX_NATIVE_STDOUT_BYTES,
    NATIVE_BIN_DIR_ENV,
    NATIVE_BINARIES,
    NativeToolError,
    align_batch_fast,
    align_sequences_fast,
    audit_manifest_native,
    benchmark_alignment_vs_python,
    find_native_binary,
    native_capabilities,
)


def _create_dummy_executable(directory: Path, name: str) -> Path:
    filename = f"{name}.exe" if (sys.platform == "win32" or os.name == "nt") else name
    path = directory / filename
    path.write_bytes(b"#!/bin/sh\nexit 0\n")
    if not (sys.platform == "win32" or os.name == "nt"):
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _alignment_to_native_json(
    aln: AlignmentResult, *, include_tokens: bool = True
) -> dict[str, Any]:
    ops_payload: list[dict[str, Any]] = []
    for op in aln.ops:
        entry: dict[str, Any] = {
            "op": op.op,
            "ref_idx": op.ref_idx,
            "hyp_idx": op.hyp_idx,
        }
        if include_tokens:
            entry["ref_token"] = op.ref_token
            entry["hyp_token"] = op.hyp_token
        ops_payload.append(entry)
    return {
        "hits": aln.hits,
        "substitutions": aln.substitutions,
        "deletions": aln.deletions,
        "insertions": aln.insertions,
        "ref_len": aln.ref_len,
        "hyp_len": aln.hyp_len,
        "ops": ops_payload,
    }


def _isolate_no_native_binaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(NATIVE_BIN_DIR_ENV, raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(native, "_repo_release_dir", lambda: tmp_path / "empty_target_release")
    monkeypatch.setattr(native.shutil, "which", lambda _name: None)


class _RecordingStdinPipe(io.BytesIO):
    """Writable in-memory stdin pipe that triggers a callback when closed."""

    def __init__(self, on_close: Callable[[bytes], None]) -> None:
        super().__init__()
        self._on_close = on_close
        self._notified = False

    def close(self) -> None:
        if not self._notified:
            self._notified = True
            self._on_close(self.getvalue())
        super().close()


class _FakePopen:
    """Deterministic in-memory stand-in for ``subprocess.Popen[bytes]``."""

    def __init__(
        self,
        cmd: list[str],
        *,
        returncode: int = 0,
        stdout_bytes: bytes = b"",
        stderr_bytes: bytes = b"",
        stdout_stream: Any | None = None,
        timeout_on_wait: bool = False,
        on_stdin: Callable[[list[str], bytes], tuple[int, bytes, bytes]] | None = None,
        **kwargs: Any,
    ) -> None:
        assert kwargs.get("shell") is not True
        self.cmd = cmd
        self.kwargs = kwargs
        self.returncode = returncode
        self.timeout_on_wait = timeout_on_wait
        self.killed = False
        self.wait_timeout: float | None = None
        self.captured_stdin = b""
        self._on_stdin = on_stdin
        self._stdout_ready = on_stdin is None
        self._stdout_data = stdout_bytes
        self._stderr_data = stderr_bytes
        self._stdout_stream_override = stdout_stream
        self._done_event = native.threading.Event()
        if self._stdout_ready:
            self._done_event.set()

        if kwargs.get("stdin") == subprocess.PIPE:
            self.stdin: Any = _RecordingStdinPipe(self._handle_stdin_closed)
        else:
            self.stdin = None

        self.stdout: Any = self._make_stdout()
        self.stderr: Any = self._make_stderr()

    def _handle_stdin_closed(self, data: bytes) -> None:
        self.captured_stdin = data
        if self._on_stdin is not None:
            rc, out_b, err_b = self._on_stdin(self.cmd, data)
            self.returncode = rc
            self._stdout_data = out_b
            self._stderr_data = err_b
        self._done_event.set()

    def _make_stdout(self) -> Any:
        if self._stdout_stream_override is not None:
            return self._stdout_stream_override

        parent = self

        class _WaitingStdout:
            def __init__(self) -> None:
                self._buf: io.BytesIO | None = None

            def read(self, n: int = -1) -> bytes:
                if self._buf is None:
                    parent._done_event.wait(timeout=5.0)
                    self._buf = io.BytesIO(parent._stdout_data)
                return self._buf.read(n)

            def close(self) -> None:
                if self._buf is not None:
                    self._buf.close()

        return _WaitingStdout()

    def _make_stderr(self) -> Any:
        parent = self

        class _WaitingStderr:
            def __init__(self) -> None:
                self._buf: io.BytesIO | None = None

            def read(self, n: int = -1) -> bytes:
                if self._buf is None:
                    parent._done_event.wait(timeout=5.0)
                    self._buf = io.BytesIO(parent._stderr_data)
                return self._buf.read(n)

            def close(self) -> None:
                if self._buf is not None:
                    self._buf.close()

        return _WaitingStderr()

    def wait(self, timeout: float | None = None) -> int:
        self.wait_timeout = timeout
        if self.timeout_on_wait and not self.killed:
            raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=timeout or 0.0)
        self._done_event.wait(timeout=5.0)
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self._done_event.set()


def _patch_popen_static(
    monkeypatch: pytest.MonkeyPatch,
    *,
    returncode: int = 0,
    stdout: str | bytes = "",
    stderr: str | bytes = "",
    timeout_on_wait: bool = False,
    captured: dict[str, Any] | None = None,
) -> None:
    out_b = stdout.encode("utf-8") if isinstance(stdout, str) else stdout
    err_b = stderr.encode("utf-8") if isinstance(stderr, str) else stderr

    def _factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        proc = _FakePopen(
            cmd,
            returncode=returncode,
            stdout_bytes=out_b,
            stderr_bytes=err_b,
            timeout_on_wait=timeout_on_wait,
            **kwargs,
        )
        if captured is not None:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            captured["proc"] = proc
        return proc

    monkeypatch.setattr(native.subprocess, "Popen", _factory)


class TestNativeBinaryDiscovery:
    def test_invalid_binary_names_rejected(self) -> None:
        for bad_name in ("", "rm", "../quraq-text", "quraq-text\n", "quraq-text\x00", 123, None):
            with pytest.raises(ValueError, match="Unsupported native binary name"):
                find_native_binary(bad_name)  # type: ignore[arg-type]

    def test_missing_binaries_return_none_and_capabilities(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)
        for name in NATIVE_BINARIES:
            assert find_native_binary(name) is None

        caps = native_capabilities()
        assert caps["any_available"] is False
        assert caps["all_available"] is False
        assert set(caps["binaries"].keys()) == set(NATIVE_BINARIES)
        for name in NATIVE_BINARIES:
            assert caps["binaries"][name] == {"available": False, "path": None}

    def test_env_dir_precedence_over_release_and_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_dir = tmp_path / "env_bins"
        rel_dir = tmp_path / "target" / "release"
        path_dir = tmp_path / "sys_bin"
        env_dir.mkdir(parents=True)
        rel_dir.mkdir(parents=True)
        path_dir.mkdir(parents=True)

        env_bin = _create_dummy_executable(env_dir, "quraq-text")
        rel_bin = _create_dummy_executable(rel_dir, "quraq-dataprep")
        path_bin = _create_dummy_executable(path_dir, "quraq-serve")
        # Also place quraq-text in release dir to verify env takes priority.
        _create_dummy_executable(rel_dir, "quraq-text")

        monkeypatch.setenv(NATIVE_BIN_DIR_ENV, str(env_dir))
        monkeypatch.setenv("PATH", str(path_dir))
        monkeypatch.setenv("PATHEXT", ".EXE")
        monkeypatch.setattr(native, "_repo_release_dir", lambda: rel_dir)
        monkeypatch.setattr(
            native.shutil,
            "which",
            lambda name: str(path_bin) if name == "quraq-serve" else None,
        )

        assert find_native_binary("quraq-text") == env_bin.resolve()
        assert find_native_binary("quraq-dataprep") == rel_bin.resolve()
        assert find_native_binary("quraq-serve") == path_bin.resolve()

        caps = native_capabilities()
        assert caps["any_available"] is True
        assert caps["all_available"] is True
        assert caps["binaries"]["quraq-text"]["available"] is True
        assert caps["binaries"]["quraq-text"]["path"] == str(env_bin.resolve())

    def test_env_bin_dir_rejects_relative_traversal_control_chars_whitespace_and_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)

        bins = tmp_path / "bins"
        bins.mkdir()
        _create_dummy_executable(bins, "quraq-text")
        sub = tmp_path / "sub"
        sub.mkdir()

        monkeypatch.chdir(tmp_path)
        for unsafe_val in (
            "bins",
            f".{os.sep}bins",
            f"{sub}{os.sep}..{os.sep}bins",
            f"{bins}\n",
            f"{bins}\x7f",
            f"  {bins}  ",
            str(tmp_path / "does_not_exist"),
        ):
            monkeypatch.setenv(NATIVE_BIN_DIR_ENV, unsafe_val)
            assert find_native_binary("quraq-text") is None

        with monkeypatch.context() as ctx:
            ctx.setattr(native.os, "environ", {NATIVE_BIN_DIR_ENV: f"{bins}\x00"})
            assert find_native_binary("quraq-text") is None

        dir_clash = tmp_path / "dir_clash"
        dir_clash.mkdir()
        fname = "quraq-text.exe" if (sys.platform == "win32" or os.name == "nt") else "quraq-text"
        (dir_clash / fname).mkdir()
        monkeypatch.setenv(NATIVE_BIN_DIR_ENV, str(dir_clash))
        assert find_native_binary("quraq-text") is None

    def test_env_bin_dir_rejects_symlinked_executable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)
        real_dir = tmp_path / "real"
        link_dir = tmp_path / "link_bins"
        real_dir.mkdir()
        link_dir.mkdir()
        real_bin = _create_dummy_executable(real_dir, "quraq-text")
        link_target = link_dir / real_bin.name
        try:
            link_target.symlink_to(real_bin)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges on this Windows host.")

        monkeypatch.setenv(NATIVE_BIN_DIR_ENV, str(link_dir))
        assert find_native_binary("quraq-text") is None

    def test_windows_path_ignores_cwd_shadow_and_rejects_non_exe_shims(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)

        # 1. CWD contains a decoy .\quraq-text.exe while PATH has a real absolute binary.
        cwd_dir = tmp_path / "cwd"
        cwd_dir.mkdir()
        decoy_cwd_exe = cwd_dir / "quraq-text.exe"
        decoy_cwd_exe.write_bytes(b"MZ_DECOY")

        real_path_dir = tmp_path / "real_path_bin"
        real_path_dir.mkdir()
        real_exe = real_path_dir / "quraq-text.exe"
        real_exe.write_bytes(b"MZ_REAL")

        monkeypatch.chdir(cwd_dir)
        monkeypatch.setattr(native, "_is_windows", lambda: True)
        monkeypatch.setattr(native.os, "access", lambda _p, _m: True)
        monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
        # Include relative "." ahead of real_path_dir in PATH: relative "." MUST be skipped,
        # and real_exe in real_path_dir MUST be found without CWD shadowing!
        monkeypatch.setenv("PATH", f".{os.pathsep}{real_path_dir}")
        monkeypatch.setattr(
            native.shutil,
            "which",
            lambda _n: (_ for _ in ()).throw(AssertionError("shutil.which must not run on Win")),
        )
        assert find_native_binary("quraq-text") == real_exe.resolve()

        # 2. If only relative "." is on PATH, decoy in CWD is ignored -> None.
        monkeypatch.setenv("PATH", ".")
        assert find_native_binary("quraq-text") is None

        # 3. On Windows, .bat / .cmd / extensionless files in PATH MUST be rejected.
        bad_dir = tmp_path / "bad_win_bins"
        bad_dir.mkdir()
        for bad_name in ("quraq-text", "quraq-text.bat", "quraq-text.cmd"):
            (bad_dir / bad_name).write_bytes(b"@echo off\n")
        monkeypatch.setenv("PATH", str(bad_dir))
        assert find_native_binary("quraq-text") is None

        # 4. PATHEXT without .EXE returns None even when real_exe exists.
        monkeypatch.setenv("PATH", str(real_path_dir))
        monkeypatch.setenv("PATHEXT", ".BAT;.CMD")
        assert find_native_binary("quraq-text") is None

        # 5. Extensionless file in QURAQ_NATIVE_BIN_DIR is rejected on Windows.
        monkeypatch.setenv("PATHEXT", ".EXE")
        monkeypatch.setenv("PATH", "")
        monkeypatch.setenv(NATIVE_BIN_DIR_ENV, str(bad_dir))
        assert find_native_binary("quraq-text") is None

        # 6. Non-executable file (os.access(..., X_OK) == False) rejected.
        (bad_dir / "quraq-text.exe").write_bytes(b"MZ")
        monkeypatch.setattr(native.os, "access", lambda _p, _m: False)
        assert find_native_binary("quraq-text") is None

        # 7. On POSIX, a regular file lacking mode execute bits (0o111) is rejected.
        monkeypatch.setattr(native, "_is_windows", lambda: False)
        monkeypatch.setattr(native.shutil, "which", lambda _n: None)
        monkeypatch.setattr(native.os, "access", lambda _p, _m: True)
        posix_file = bad_dir / "quraq-text"
        orig_stat = Path.stat

        def _fake_nonexec_stat(self: Path, **kwargs: Any) -> Any:
            real_st = orig_stat(self, **kwargs)
            if self == posix_file:
                return os.stat_result(
                    (
                        stat.S_IFREG | 0o644,
                        real_st.st_ino,
                        real_st.st_dev,
                        real_st.st_nlink,
                        real_st.st_uid,
                        real_st.st_gid,
                        real_st.st_size,
                        real_st.st_atime,
                        real_st.st_mtime,
                        real_st.st_ctime,
                    )
                )
            return real_st

        monkeypatch.setattr(Path, "stat", _fake_nonexec_stat)
        assert find_native_binary("quraq-text") is None

    def test_repo_release_dir_guards_wheel_and_shallow_installs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_pkg = tmp_path / "site-packages" / "quraq" / "native.py"
        fake_pkg.parent.mkdir(parents=True)
        fake_pkg.write_text("", encoding="utf-8")
        stray_rel = tmp_path / "target" / "release"
        stray_rel.mkdir(parents=True)
        _create_dummy_executable(stray_rel, "quraq-text")

        monkeypatch.setattr(native, "__file__", str(fake_pkg))
        assert native._repo_release_dir() is None

        monkeypatch.setattr(native, "__file__", str(Path(tmp_path.anchor) / "native.py"))
        assert native._repo_release_dir() is None

        monkeypatch.delenv(NATIVE_BIN_DIR_ENV, raising=False)
        monkeypatch.setenv("PATH", "")
        monkeypatch.setattr(native.shutil, "which", lambda _name: None)
        assert find_native_binary("quraq-text") is None


class TestNativeAlignmentBridge:
    def test_missing_binary_falls_back_to_pure_python_exact_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)
        ref = ["сәлем", "қалайсың", "deploy", "жаңалық", "сервер"] * 20
        hyp = ["сәлем", "жақсы", "deploy", "сервер", "extra"] * 20

        expected = align_sequences(ref, hyp)
        got = align_sequences_fast(ref, hyp, prefer_native=True)
        assert got == expected

        pairs = [
            ([], []),
            (["сәлем"], []),
            ([], ["привет"]),
            (["сәлем", "әлем"], ["сәлем", "мир", "today"]),
            (ref, hyp),
        ]
        batch_got = align_batch_fast(pairs, prefer_native=True)
        batch_expected = [align_sequences(r, h) for r, h in pairs]
        assert batch_got == batch_expected

    def test_small_sequence_and_prefer_native_false_skip_subprocess(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)
        spawn_calls: list[Any] = []

        def _forbid_popen(*args: Any, **kwargs: Any) -> Any:
            spawn_calls.append((args, kwargs))
            raise AssertionError("subprocess.Popen should not be called")

        monkeypatch.setattr(native.subprocess, "Popen", _forbid_popen)

        tiny_ref = ["сәлем", "дос"]
        tiny_hyp = ["сәлем", "брат"]
        assert align_sequences_fast(tiny_ref, tiny_hyp) == align_sequences(tiny_ref, tiny_hyp)
        assert spawn_calls == []

        long_ref = [f"w{i}" for i in range(80)]
        long_hyp = [f"w{i}" if i % 5 else "sub" for i in range(80)]
        assert align_sequences_fast(long_ref, long_hyp, prefer_native=False) == align_sequences(
            long_ref, long_hyp
        )
        assert align_batch_fast([(long_ref, long_hyp)], prefer_native=False) == [
            align_sequences(long_ref, long_hyp)
        ]
        assert align_batch_fast([], prefer_native=True) == []
        assert spawn_calls == []

    def test_align_sequences_fast_mocked_native_json_parity_and_u63_clamp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(
            native,
            "find_native_binary",
            lambda name: fake_bin if name == "quraq-text" else None,
        )

        ref = ["сәлем", "қалайсың", "deploy", "сервер"] * 20
        hyp = ["сәлем", "жақсы", "deploy", "сервер", "ok"] * 16
        expected = align_sequences(ref, hyp)
        captured: dict[str, Any] = {}

        def _on_stdin(cmd: list[str], stdin_bytes: bytes) -> tuple[int, bytes, bytes]:
            captured["cmd"] = cmd
            req = json.loads(stdin_bytes.decode("utf-8"))
            assert req["ref"] == ref
            assert req["hyp"] == hyp
            assert req["max_tokens"] == (1 << 63) - 1
            assert req["max_dp_cells"] == (1 << 63) - 1
            out = json.dumps(_alignment_to_native_json(expected), ensure_ascii=False).encode(
                "utf-8"
            )
            return 0, out, b""

        monkeypatch.setattr(
            native.subprocess,
            "Popen",
            lambda cmd, **kw: _FakePopen(cmd, on_stdin=_on_stdin, **kw),
        )
        got = align_sequences_fast(
            ref,
            hyp,
            max_tokens=10**30,
            max_dp_cells=10**30,
            prefer_native=True,
        )
        assert got == expected
        assert captured["cmd"] == [str(fake_bin), "align", "--stdin-json"]

    def test_align_batch_fast_single_subprocess_and_automatic_chunking(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert MAX_ALIGN_BATCH_CHUNK_BYTES == 2 * 1024 * 1024
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)

        pairs = [
            (["сәлем", "әлем"], ["сәлем", "әлем"]),
            (["қазақ", "тілі", "stream"], ["қазақ", "text", "stream", "v2"]),
            (["a", "b", "c"], ["a", "c"]),
        ]
        expected = [align_sequences(r, h) for r, h in pairs]
        call_count = 0

        def _on_stdin(cmd: list[str], stdin_bytes: bytes) -> tuple[int, bytes, bytes]:
            nonlocal call_count
            call_count += 1
            assert cmd == [str(fake_bin), "align-batch", "--stdin-jsonl"]
            in_lines = [line for line in stdin_bytes.decode("utf-8").splitlines() if line.strip()]
            out_lines = [
                json.dumps(
                    _alignment_to_native_json(
                        align_sequences(json.loads(line)["ref"], json.loads(line)["hyp"]),
                        include_tokens=False,
                    ),
                    ensure_ascii=False,
                )
                for line in in_lines
            ]
            return 0, ("\n".join(out_lines) + "\n").encode("utf-8"), b""

        monkeypatch.setattr(
            native.subprocess,
            "Popen",
            lambda cmd, **kw: _FakePopen(cmd, on_stdin=_on_stdin, **kw),
        )
        got = align_batch_fast(pairs, prefer_native=True)
        assert call_count == 1
        assert got == expected

        # Force chunking into multiple sub-batches via a tight chunk byte cap.
        call_count = 0
        chunk_sizes: list[int] = []
        many_pairs = [(["token"] * 12, ["token"] * 10 + [f"edit_{i}"]) for i in range(10)]
        many_expected = [align_sequences(r, h) for r, h in many_pairs]

        def _on_chunk_stdin(cmd: list[str], stdin_bytes: bytes) -> tuple[int, bytes, bytes]:
            nonlocal call_count
            call_count += 1
            chunk_sizes.append(len(stdin_bytes))
            return _on_stdin(cmd, stdin_bytes)

        monkeypatch.setattr(native, "MAX_ALIGN_BATCH_CHUNK_BYTES", 512)
        monkeypatch.setattr(
            native.subprocess,
            "Popen",
            lambda cmd, **kw: _FakePopen(cmd, on_stdin=_on_chunk_stdin, **kw),
        )
        chunked_got = align_batch_fast(many_pairs, prefer_native=True)
        assert call_count > 1
        assert all(sz <= 512 for sz in chunk_sizes)
        assert chunked_got == many_expected

        # Shared batch deadline: verify decreasing per-chunk timeout and timeout expiry error.
        clock = [100.0]

        def _fake_monotonic() -> float:
            return clock[0]

        observed_timeouts: list[float] = []

        def _on_timed_chunk(cmd: list[str], stdin_bytes: bytes) -> tuple[int, bytes, bytes]:
            clock[0] += 0.4
            return _on_stdin(cmd, stdin_bytes)

        def _spawn_timed(cmd: list[str], **kw: Any) -> _FakePopen:
            proc = _FakePopen(cmd, on_stdin=_on_timed_chunk, **kw)
            orig_wait = proc.wait

            def _record_wait(timeout: float | None = None) -> int:
                if timeout is not None:
                    observed_timeouts.append(timeout)
                return orig_wait(timeout=timeout)

            proc.wait = _record_wait  # type: ignore[method-assign]
            return proc

        monkeypatch.setattr(native.time, "monotonic", _fake_monotonic)
        monkeypatch.setattr(native.subprocess, "Popen", _spawn_timed)

        # With generous timeout=10.0, each chunk receives strictly decreasing remaining time.
        assert align_batch_fast(many_pairs, timeout_s=10.0, prefer_native=True) == many_expected
        assert len(observed_timeouts) > 1
        assert all(
            observed_timeouts[i] > observed_timeouts[i + 1]
            for i in range(len(observed_timeouts) - 1)
        )

        # With tight timeout=0.5, clock advances past deadline before later chunks run.
        clock[0] = 200.0
        with pytest.raises(NativeToolError, match="timed out after 0.5s"):
            align_batch_fast(many_pairs, timeout_s=0.5, prefer_native=True)

    def test_align_timeout_nonzero_malformed_nonutf8_nonfinite_and_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)
        ref = [f"t{i}" for i in range(70)]
        hyp = [f"t{i}" if i % 7 else "x" for i in range(70)]
        expected = align_sequences(ref, hyp)

        # 1. TimeoutExpired -> NativeToolError (subclass of RuntimeError) & child killed.
        cap: dict[str, Any] = {}
        _patch_popen_static(monkeypatch, timeout_on_wait=True, captured=cap)
        with pytest.raises(NativeToolError, match="timed out"):
            align_sequences_fast(ref, hyp, timeout_s=1.5)
        assert cap["proc"].killed is True
        with pytest.raises(RuntimeError, match="timed out"):
            align_batch_fast([(ref, hyp)], timeout_s=1.5)

        assert align_sequences_fast(ref, hyp, fallback_on_error=True) == expected
        assert align_batch_fast([(ref, hyp)], fallback_on_error=True) == [expected]

        # 2. Non-zero exit code with invalid UTF-8 stderr -> NativeToolError (no UnicodeDecodeError)
        _patch_popen_static(
            monkeypatch,
            returncode=2,
            stdout=b"",
            stderr=b"invalid flag\x00\xff\xfeboom",
        )
        with pytest.raises(NativeToolError, match="exit code 2"):
            align_sequences_fast(ref, hyp)

        # 3. Non-UTF-8 stdout -> NativeToolError (and clean fallback when fallback_on_error=True)
        _patch_popen_static(monkeypatch, returncode=0, stdout=b"\xff\xfe\x80", stderr=b"")
        with pytest.raises(NativeToolError, match="non-UTF-8 stdout"):
            align_sequences_fast(ref, hyp)
        assert align_sequences_fast(ref, hyp, fallback_on_error=True) == expected
        assert align_batch_fast([(ref, hyp)], fallback_on_error=True) == [expected]

        # 4. Malformed JSON -> NativeToolError
        _patch_popen_static(monkeypatch, returncode=0, stdout="{bad-json")
        with pytest.raises(NativeToolError, match="invalid JSON"):
            align_sequences_fast(ref, hyp)

        # 5. Non-finite JSON constants (NaN / Infinity) rejected strictly!
        for nonfinite_json in (
            '{"hits": NaN, "substitutions": 0, "deletions": 0, "insertions": 0, "ops": []}',
            '{"hits": Infinity, "substitutions": 0, "deletions": 0, "insertions": 0, "ops": []}',
        ):
            _patch_popen_static(monkeypatch, returncode=0, stdout=nonfinite_json)
            with pytest.raises(NativeToolError, match="Non-finite JSON constant"):
                align_sequences_fast(ref, hyp)

        # 6. Wrong batch length -> NativeToolError
        one_line = json.dumps(_alignment_to_native_json(expected))
        _patch_popen_static(monkeypatch, returncode=0, stdout=one_line + "\n")
        with pytest.raises(NativeToolError, match="returned 1 results for 2 input pairs"):
            align_batch_fast([(ref, hyp), (ref, hyp)])

    def test_parse_alignment_payload_enforces_strict_op_structural_invariants(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)

        def _run_with_payload(
            pair: tuple[list[str], list[str]], payload: dict[str, Any], match_re: str
        ) -> None:
            _patch_popen_static(monkeypatch, returncode=0, stdout=json.dumps(payload))
            with pytest.raises(NativeToolError, match=match_re):
                align_batch_fast([pair])

        _run_with_payload(
            (["a", "b"], ["a", "b"]),
            {
                "hits": 2,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "ref_len": 2,
                "hyp_len": 2,
                "ops": [
                    {"op": "equal", "ref_idx": 1, "hyp_idx": 1},
                    {"op": "equal", "ref_idx": 0, "hyp_idx": 0},
                ],
            },
            r"expected indices \(0, 0\)",
        )
        _run_with_payload(
            (["a"], ["b"]),
            {
                "hits": 1,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "ref_len": 1,
                "hyp_len": 1,
                "ops": [{"op": "equal", "ref_idx": 0, "hyp_idx": 0}],
            },
            "unequal tokens",
        )
        _run_with_payload(
            (["a"], ["a"]),
            {
                "hits": 0,
                "substitutions": 1,
                "deletions": 0,
                "insertions": 0,
                "ref_len": 1,
                "hyp_len": 1,
                "ops": [{"op": "substitute", "ref_idx": 0, "hyp_idx": 0}],
            },
            "identical tokens",
        )
        _run_with_payload(
            (["a"], ["a"]),
            {
                "hits": 1,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "ref_len": 1,
                "hyp_len": 1,
                "ops": [
                    {
                        "op": "equal",
                        "ref_idx": 0,
                        "hyp_idx": 0,
                        "ref_token": "spoofed",
                        "hyp_token": "a",
                    }
                ],
            },
            "ref_token",
        )
        _run_with_payload(
            (["a"], []),
            {
                "hits": 0,
                "substitutions": 0,
                "deletions": 1,
                "insertions": 0,
                "ref_len": 1,
                "hyp_len": 0,
                "ops": [
                    {
                        "op": "delete",
                        "ref_idx": 0,
                        "hyp_idx": None,
                        "ref_token": "a",
                        "hyp_token": "ghost",
                    }
                ],
            },
            "hyp_token",
        )
        _run_with_payload(
            (["a"], ["b"]),
            {
                "hits": 1,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "ref_len": 1,
                "hyp_len": 1,
                "ops": [{"op": "substitute", "ref_idx": 0, "hyp_idx": 0}],
            },
            "op counts .* do not match summary",
        )
        _run_with_payload(
            (["a"], ["a"]),
            {
                "hits": 1,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "ref_len": 1,
                "hyp_len": 1,
                "ops": [],
            },
            "traversed",
        )

    def test_stdin_and_streaming_stdout_byte_caps_raise_native_tool_error_and_kill_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert MAX_NATIVE_STDIN_BYTES == 16 * 1024 * 1024
        assert MAX_NATIVE_STDOUT_BYTES == 64 * 1024 * 1024

        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)

        # 1. Stdin cap exceeded raises NativeToolError BEFORE spawning subprocess,
        # allowing fallback_on_error=True to fall back cleanly to pure Python!
        monkeypatch.setattr(native, "MAX_NATIVE_STDIN_BYTES", 64)
        monkeypatch.setattr(
            native.subprocess,
            "Popen",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not spawn")),
        )
        pair = (["word"] * 20, ["word"] * 20)
        with pytest.raises(NativeToolError, match="MAX_NATIVE_STDIN_BYTES"):
            align_batch_fast([pair])
        assert align_batch_fast([pair], fallback_on_error=True) == [
            align_sequences(pair[0], pair[1])
        ]

        # 2. Streaming stdout cap stops reading early, kills the child, and raises NativeToolError.
        monkeypatch.setattr(native, "MAX_NATIVE_STDIN_BYTES", 1024 * 1024)
        monkeypatch.setattr(native, "MAX_NATIVE_STDOUT_BYTES", 32)

        class _InfiniteStdout:
            def __init__(self) -> None:
                self.bytes_served = 0

            def read(self, n: int = -1) -> bytes:
                size = 16 if n <= 0 else min(n, 16)
                self.bytes_served += size
                return b"A" * size

            def close(self) -> None:
                pass

        stream = _InfiniteStdout()
        created: dict[str, Any] = {}

        def _spawn_flood(cmd: list[str], **kw: Any) -> _FakePopen:
            proc = _FakePopen(cmd, stdout_stream=stream, **kw)
            created["proc"] = proc
            return proc

        monkeypatch.setattr(native.subprocess, "Popen", _spawn_flood)
        with pytest.raises(NativeToolError, match="MAX_NATIVE_STDOUT_BYTES"):
            align_batch_fast([(["a"], ["a"])])
        assert created["proc"].killed is True
        assert stream.bytes_served <= 64

    def test_alignment_dos_guards_enforced_before_subprocess(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)
        monkeypatch.setattr(
            native.subprocess,
            "Popen",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not spawn")),
        )
        with pytest.raises(ValueError, match="max_tokens"):
            align_sequences_fast(["a"] * 10, ["a"] * 10, max_tokens=5)
        with pytest.raises(ValueError, match="max_dp_cells"):
            align_sequences_fast(["a"] * 10, ["a"] * 10, max_dp_cells=50)
        with pytest.raises(ValueError, match="max_tokens"):
            align_batch_fast([(["a"] * 10, ["a"] * 10)], max_tokens=5)


class TestNativeManifestAudit:
    def test_missing_binary_raises_runtime_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)
        manifest = tmp_path / "train.jsonl"
        manifest.write_text("{}\n", encoding="utf-8")
        audio_root = tmp_path / "audio"
        audio_root.mkdir()

        with pytest.raises(RuntimeError, match="quraq-dataprep"):
            audit_manifest_native(manifest, audio_root)

    def test_argument_validation_injection_guards_and_full_flag_forwarding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-dataprep"
        monkeypatch.setattr(
            native,
            "find_native_binary",
            lambda name: fake_bin if name == "quraq-dataprep" else None,
        )

        manifest = tmp_path / "train.jsonl"
        excl = tmp_path / "eval.jsonl"
        manifest.write_text("{}\n", encoding="utf-8")
        excl.write_text("{}\n", encoding="utf-8")
        audio_root = tmp_path / "audio"
        audio_root.mkdir()
        out_manifest = tmp_path / "clean.jsonl"
        out_dir_clash = tmp_path / "out_is_dir"
        out_dir_clash.mkdir()

        # Leading-dash argument injection guards
        with pytest.raises(ValueError, match="must not start with '-'"):
            audit_manifest_native("--help", audio_root)
        with pytest.raises(ValueError, match="must not start with '-'"):
            audit_manifest_native(manifest, "--version")
        with pytest.raises(ValueError, match="must not start with '-'"):
            audit_manifest_native(manifest, audio_root, out_manifest="-out.jsonl")
        with pytest.raises(ValueError, match="must not start with '-'"):
            audit_manifest_native(manifest, audio_root, exclude_manifests=["-excl.jsonl"])

        with pytest.raises(ValueError, match="must not be a directory"):
            audit_manifest_native(manifest, audio_root, out_manifest=out_dir_clash)

        out_symlink = tmp_path / "out_link.jsonl"
        try:
            out_symlink.symlink_to(manifest)
        except OSError:
            pass
        else:
            with pytest.raises(ValueError, match="must not be a symlink"):
                audit_manifest_native(manifest, audio_root, out_manifest=out_symlink)

        # Validation errors for paths, threads, and newly exposed audit flags
        with pytest.raises(ValueError, match=r"\.\."):
            audit_manifest_native("../escape.jsonl", audio_root)
        with pytest.raises(ValueError, match="control characters"):
            audit_manifest_native("bad\npath.jsonl", audio_root)
        with pytest.raises(ValueError, match="threads"):
            audit_manifest_native(manifest, audio_root, threads=0)
        with pytest.raises(ValueError, match="threads"):
            audit_manifest_native(manifest, audio_root, threads=MAX_AUDIT_THREADS + 1)
        with pytest.raises(ValueError, match="threads"):
            audit_manifest_native(manifest, audio_root, threads=True)
        with pytest.raises(ValueError, match="min_duration_s"):
            audit_manifest_native(manifest, audio_root, min_duration_s=-0.1)
        with pytest.raises(ValueError, match="max_duration_s"):
            audit_manifest_native(manifest, audio_root, max_duration_s=0.0)
        with pytest.raises(ValueError, match="must be <= max_duration_s"):
            audit_manifest_native(manifest, audio_root, min_duration_s=10.0, max_duration_s=5.0)
        with pytest.raises(ValueError, match="required_sample_rate_hz"):
            audit_manifest_native(manifest, audio_root, required_sample_rate_hz=0)
        with pytest.raises(ValueError, match="max_clipped_ratio"):
            audit_manifest_native(manifest, audio_root, max_clipped_ratio=1.5)
        with pytest.raises(ValueError, match="dedup_text"):
            audit_manifest_native(manifest, audio_root, dedup_text="yes")  # type: ignore[arg-type]
        with pytest.raises(FileNotFoundError, match="Manifest file not found"):
            audit_manifest_native(tmp_path / "missing.jsonl", audio_root)
        with pytest.raises(FileNotFoundError, match="Audio root directory not found"):
            audit_manifest_native(manifest, tmp_path / "missing_audio")

        expected_report = {
            "total_input": 100,
            "total_kept": 98,
            "total_dropped": 2,
        }
        seen: dict[str, Any] = {}
        _patch_popen_static(
            monkeypatch,
            returncode=0,
            stdout=json.dumps(expected_report),
            captured=seen,
        )

        report = audit_manifest_native(
            manifest,
            audio_root,
            exclude_manifests=[excl],
            out_manifest=out_manifest,
            min_duration_s=0.5,
            max_duration_s=25.0,
            required_sample_rate_hz=16000,
            decode_samples=True,
            max_clipped_ratio=0.02,
            dedup_audio=True,
            dedup_text=True,
            threads=4,
            timeout_s=120.0,
        )
        assert report == expected_report
        assert seen["cmd"] == [
            str(fake_bin),
            "audit",
            f"--manifest={manifest.resolve()}",
            f"--audio-root={audio_root.resolve()}",
            f"--exclude-manifest={excl.resolve()}",
            f"--out-manifest={out_manifest.resolve(strict=False)}",
            "--min-duration-s=0.5",
            "--max-duration-s=25.0",
            "--required-sample-rate-hz=16000",
            "--decode-samples",
            "--max-clipped-ratio=0.02",
            "--dedup-audio",
            "--dedup-text",
            "--threads=4",
        ]
        assert seen["proc"].wait_timeout == pytest.approx(120.0)

    def test_audit_nonzero_timeout_nonfinite_and_invalid_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-dataprep"
        monkeypatch.setattr(native, "find_native_binary", lambda _name: fake_bin)
        manifest = tmp_path / "train.jsonl"
        manifest.write_text("{}\n", encoding="utf-8")
        audio_root = tmp_path / "audio"
        audio_root.mkdir()

        _patch_popen_static(monkeypatch, returncode=1, stdout="", stderr="corrupt header")
        with pytest.raises(NativeToolError, match="exit code 1"):
            audit_manifest_native(manifest, audio_root)

        _patch_popen_static(monkeypatch, timeout_on_wait=True)
        with pytest.raises(NativeToolError, match="timed out"):
            audit_manifest_native(manifest, audio_root, timeout_s=2.0)

        _patch_popen_static(monkeypatch, returncode=0, stdout="[1, 2]")
        with pytest.raises(NativeToolError, match="JSON object"):
            audit_manifest_native(manifest, audio_root)

        _patch_popen_static(monkeypatch, returncode=0, stdout='{"score": NaN}')
        with pytest.raises(NativeToolError, match="Non-finite JSON constant"):
            audit_manifest_native(manifest, audio_root)


class TestBenchmarkAlignmentVsPython:
    def test_benchmark_without_native_binary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _isolate_no_native_binaries(monkeypatch, tmp_path)
        res = benchmark_alignment_vs_python(num_pairs=10, tokens_per_seq=20, seed=42)
        assert res["num_pairs"] == 10
        assert res["tokens_per_seq"] == 20
        assert res["seed"] == 42
        assert res["python_seconds"] >= 0.0
        assert res["python_ms"] >= 0.0
        assert res["native_available"] is False
        assert res["native_binary"] is None
        assert res["native_seconds"] is None
        assert res["native_ms"] is None
        assert res["speedup"] is None
        assert res["parity_exact"] is None
        assert json.loads(json.dumps(res, allow_nan=False)) == res

    def test_benchmark_with_mocked_native_binary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin = tmp_path / "quraq-text"
        monkeypatch.setattr(
            native,
            "find_native_binary",
            lambda name: fake_bin if name == "quraq-text" else None,
        )

        def _on_stdin(_cmd: list[str], stdin_bytes: bytes) -> tuple[int, bytes, bytes]:
            lines = [line for line in stdin_bytes.decode("utf-8").splitlines() if line.strip()]
            out_lines: list[str] = []
            for line in lines:
                req = json.loads(line)
                aln = align_sequences(req["ref"], req["hyp"])
                out_lines.append(json.dumps(_alignment_to_native_json(aln), ensure_ascii=False))
            return 0, ("\n".join(out_lines) + "\n").encode("utf-8"), b""

        monkeypatch.setattr(
            native.subprocess,
            "Popen",
            lambda cmd, **kw: _FakePopen(cmd, on_stdin=_on_stdin, **kw),
        )
        res = benchmark_alignment_vs_python(num_pairs=8, tokens_per_seq=15, seed=7)
        assert res["native_available"] is True
        assert res["native_binary"] == str(fake_bin)
        assert res["native_seconds"] is not None and res["native_seconds"] >= 0.0
        assert res["native_ms"] is not None and res["native_ms"] >= 0.0
        assert res["speedup"] is not None and res["speedup"] > 0.0
        assert res["parity_exact"] is True
        assert json.loads(json.dumps(res, allow_nan=False)) == res

    def test_benchmark_invalid_arguments_and_worst_case_dp_overflow_rejected(self) -> None:
        with pytest.raises(ValueError, match="num_pairs"):
            benchmark_alignment_vs_python(num_pairs=0)
        with pytest.raises(ValueError, match="tokens_per_seq"):
            benchmark_alignment_vs_python(tokens_per_seq=-5)
        with pytest.raises(ValueError, match="DEFAULT_MAX_DP_CELLS"):
            benchmark_alignment_vs_python(tokens_per_seq=4000)
        with pytest.raises(ValueError, match="seed"):
            benchmark_alignment_vs_python(seed=True)  # type: ignore[arg-type]
