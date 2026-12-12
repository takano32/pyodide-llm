"""T1688: Resilience, boundary, and malformed-input unit tests for pyodide_llm/__main__.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import pyodide_llm.__main__ as main_mod
from pyodide_llm.__main__ import (
    EXIT_INTERRUPTED,
    MAX_ARG_LENGTH,
    MAX_ARGV_COUNT,
    MAX_EXIT_CODE,
    MIN_EXIT_CODE,
    normalize_exit_code,
    run,
    validate_argv,
)

ROOT = Path(__file__).resolve().parents[2]


class _HugeFakeArgv(list[str]):
    """Lightweight sequence reporting an extreme length without allocating memory."""

    def __init__(self, reported_len: int) -> None:
        super().__init__()
        self._reported_len = reported_len

    def __len__(self) -> int:
        return self._reported_len


class TestValidateArgv:
    def test_valid_sequences_and_sys_argv_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert validate_argv([]) == []
        assert validate_argv(("--help",)) == ["--help"]
        assert validate_argv(["chat", "--prompt", "hello"]) == ["chat", "--prompt", "hello"]

        monkeypatch.setattr(sys, "argv", ["pyodide_llm", "catalog", "--json"])
        assert validate_argv(None) == ["catalog", "--json"]

        boundary_arg = "x" * MAX_ARG_LENGTH
        assert validate_argv([boundary_arg]) == [boundary_arg]

    @pytest.mark.parametrize("bad_argv", ["--help", b"--help", bytearray(b"x"), 123, {"a": 1}])
    def test_rejects_non_sequence_or_bare_string_argv(self, bad_argv: Any) -> None:
        with pytest.raises(TypeError, match="argv must be a sequence of str"):
            validate_argv(bad_argv)

    @pytest.mark.parametrize("bad_elem", [None, 123, b"chat", ["chat"], True])
    def test_rejects_non_string_elements(self, bad_elem: Any) -> None:
        with pytest.raises(TypeError, match="argv\\[1\\] must be str"):
            validate_argv(["chat", bad_elem])

    def test_rejects_nul_bytes_and_memory_bounds(self) -> None:
        with pytest.raises(ValueError, match="NUL bytes"):
            validate_argv(["chat", "--prompt", "hi\x00there"])
        with pytest.raises(ValueError, match="exceeds maximum"):
            validate_argv(["x" * (MAX_ARG_LENGTH + 1)])
        with pytest.raises(ValueError, match="exceeds maximum"):
            validate_argv(_HugeFakeArgv(MAX_ARGV_COUNT + 1))


class TestNormalizeExitCode:
    def test_valid_exit_code_boundaries(self) -> None:
        assert normalize_exit_code(MIN_EXIT_CODE) == 0
        assert normalize_exit_code(1) == 1
        assert normalize_exit_code(EXIT_INTERRUPTED) == 130
        assert normalize_exit_code(MAX_EXIT_CODE) == 255

    @pytest.mark.parametrize("bad_type", [None, True, False, "0", 0.0, [0]])
    def test_rejects_non_int_exit_codes(self, bad_type: Any) -> None:
        with pytest.raises(TypeError, match="exit code must be int"):
            normalize_exit_code(bad_type)

    @pytest.mark.parametrize("out_of_range", [-1, -128, 256, 999999])
    def test_rejects_out_of_range_exit_codes(self, out_of_range: int) -> None:
        with pytest.raises(ValueError, match="out of range"):
            normalize_exit_code(out_of_range)


class TestRunAndEntrypoint:
    def test_run_delegates_and_normalizes_exit_code(self) -> None:
        seen: list[list[str]] = []

        def _fake_main(args: Any) -> int:
            seen.append(list(args))
            return 0

        assert run(["catalog", "--json"], entrypoint=_fake_main) == 0
        assert seen == [["catalog", "--json"]]

    def test_run_handles_keyboard_interrupt_and_broken_pipe(self) -> None:
        def _raise_kbd(_args: Any) -> int:
            raise KeyboardInterrupt

        def _raise_pipe(_args: Any) -> int:
            raise BrokenPipeError

        assert run([], entrypoint=_raise_kbd) == EXIT_INTERRUPTED
        assert run([], entrypoint=_raise_pipe) == 0

    def test_run_rejects_non_callable_and_bad_return_code(self) -> None:
        with pytest.raises(TypeError, match="entrypoint must be callable"):
            run([], entrypoint="not-callable")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="out of range"):
            run([], entrypoint=lambda _args: 300)
        with pytest.raises(TypeError, match="exit code must be int"):
            run([], entrypoint=lambda _args: True)  # type: ignore[arg-type, return-value]

    def test_python_m_pyodide_llm_help_and_exports(self) -> None:
        for name in main_mod.__all__:
            assert hasattr(main_mod, name)

        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "src" / "python")]),
        }
        proc = subprocess.run(
            [sys.executable, "-m", "pyodide_llm", "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0
        assert "pyodide_llm" in proc.stdout
