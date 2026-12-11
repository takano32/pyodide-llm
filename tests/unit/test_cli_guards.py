# T1690: Unit regression tests for pyodide_llm/cli.py argument guards, exit codes, and stream handling.
from __future__ import annotations

import io
import json

import pytest

from pyodide_llm.cli import (
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    build_parser,
    main,
)


class TestCliGuards:
    def test_help_writes_to_custom_stdout_and_exits_ok(self):
        out, err = io.StringIO(), io.StringIO()
        code = main(["--help"], stdout=out, stderr=err)
        assert code == EXIT_OK
        assert "python -m pyodide_llm" in out.getvalue()
        assert err.getvalue() == ""

    def test_unknown_command_writes_to_custom_stderr(self):
        out, err = io.StringIO(), io.StringIO()
        code = main(["nonexistent-subcmd"], stdout=out, stderr=err)
        assert code == EXIT_USAGE_ERROR
        assert "invalid choice" in err.getvalue()

    @pytest.mark.parametrize(
        "argv",
        [
            ["chat", "-m", "m.bin", "--max-tokens", "0", "--json"],
            ["chat", "-m", "m.bin", "--temperature", "-0.5", "--json"],
            ["chat", "-m", "m.bin", "--temperature", "nan", "--json"],
            ["chat", "-m", "m.bin", "--top-p", "1.5", "--json"],
            ["chat", "-m", "m.bin", "--top-k", "-1", "--json"],
            ["chat", "-m", "m.bin", "--min-p", "-0.1", "--json"],
            ["chat", "-m", "m.bin", "--repetition-penalty", "0", "--json"],
            ["chat", "-m", "m.bin", "--presence-penalty", "-1", "--json"],
            ["chat", "-m", "m.bin", "--frequency-penalty", "inf", "--json"],
            ["translate", "-m", "m.bin", "--src-vocab", "v.spm", "--beam-size", "0", "--json"],
            ["translate", "-m", "m.bin", "--src-vocab", "v.spm", "--max-length", "0", "--json"],
            ["convert", "-i", "in.gguf", "-o", "out", "--max-seq-len", "0", "--json"],
            ["eval", "-m", "m.bin", "--max-tokens", "0", "--json"],
            ["mcp", "list-tools", "--server", "echo hi", "--timeout", "0", "--json"],
            ["mcp", "list-tools", "--server", "echo hi", "--timeout", "nan", "--json"],
        ],
    )
    def test_invalid_numeric_flags_fail_fast_before_model_load(self, argv):
        called = False

        def fail_loader(*_a, **_kw):
            nonlocal called
            called = True
            raise AssertionError("loader should not be called")

        out, err = io.StringIO(), io.StringIO()
        code = main(argv, stdout=out, stderr=err, model_loader=fail_loader, translator_loader=fail_loader)
        assert code == EXIT_USAGE_ERROR
        assert called is False
        payload = json.loads(out.getvalue())
        assert payload["ok"] is False
        assert payload["code"] == EXIT_USAGE_ERROR

    def test_file_not_found_and_runtime_error_exit_codes(self, tmp_path):
        def raise_fnf(*_a, **_kw):
            raise FileNotFoundError("missing.bin")

        def raise_boom(*_a, **_kw):
            raise RuntimeError("boom")

        out1, err1 = io.StringIO(), io.StringIO()
        assert (
            main(
                ["chat", "-m", str(tmp_path / "missing.bin"), "-p", "hi", "--json"],
                stdout=out1,
                stderr=err1,
                model_loader=raise_fnf,
            )
            == EXIT_NOT_FOUND
        )
        assert json.loads(out1.getvalue())["code"] == EXIT_NOT_FOUND

        model_file = tmp_path / "m.bin"
        tok_file = tmp_path / "m.tokenizer.bin"
        model_file.write_bytes(b"0")
        tok_file.write_bytes(b"0")
        out2, err2 = io.StringIO(), io.StringIO()
        assert (
            main(
                ["chat", "-m", str(model_file), "-t", str(tok_file), "-p", "hi"],
                stdout=out2,
                stderr=err2,
                model_loader=raise_boom,
            )
            == EXIT_RUNTIME_ERROR
        )
        assert "boom" in err2.getvalue()

    def test_build_parser_exposes_all_subcommands(self):
        parser = build_parser()
        for cmd in ("chat", "translate", "convert", "eval", "mcp", "catalog"):
            args = parser.parse_args(
                [cmd, "-m", "m.bin"]
                if cmd in ("chat", "eval")
                else [cmd, "-m", "m.bin", "--src-vocab", "v.spm"]
                if cmd == "translate"
                else [cmd, "-i", "in.gguf", "-o", "out"]
                if cmd == "convert"
                else [cmd, "list-tools", "--server", "cmd"]
                if cmd == "mcp"
                else [cmd]
            )
            assert args.command == cmd
