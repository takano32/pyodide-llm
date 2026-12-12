"""T1700: CLI exit code conventions (0=ok, 2=usage/args, 1=runtime) and JSON stdout consistency."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pyodide_llm.__main__ import run
from pyodide_llm.cli import (
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    main,
)

ROOT = Path(__file__).resolve().parents[2]


def _run_cli_subprocess(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "src" / "python")]),
    }
    return subprocess.run(
        [sys.executable, "-m", "pyodide_llm", *args],
        input=input_text,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _touch_dummy_model(tmp_path: Path) -> tuple[Path, Path]:
    model_path = tmp_path / "dummy.bin"
    tok_path = tmp_path / "dummy.tokenizer.bin"
    model_path.write_bytes(b"not-a-valid-checkpoint")
    tok_path.write_bytes(b"not-a-valid-tokenizer")
    return model_path, tok_path


class _StubModel:
    """Minimal stub matching pyodide_llm.api.Model for deterministic CLI chat tests."""

    def __init__(self) -> None:
        self.inner = SimpleNamespace(stats={"tokens": 2})

    def stream(self, prompt: str, **_kwargs: Any) -> Iterator[str]:
        yield "echo:"
        yield prompt


class TestExitCodeZeroSuccess:
    def test_help_exits_zero_with_clean_stderr(self) -> None:
        proc = _run_cli_subprocess("--help")
        assert proc.returncode == EXIT_OK == 0
        assert "pyodide_llm" in proc.stdout
        assert proc.stderr == ""

    def test_subcommand_help_exits_zero(self) -> None:
        for subcmd in ("chat", "catalog", "convert", "eval", "translate", "mcp"):
            proc = _run_cli_subprocess(subcmd, "--help")
            assert proc.returncode == 0
            assert proc.stderr == ""

    def test_catalog_success_exits_zero_and_emits_valid_json(self, tmp_path: Path) -> None:
        catalog_file = tmp_path / "models.json"
        catalog_file.write_text(
            json.dumps(
                {
                    "models": [
                        {"id": "qwen-test", "family": "qwen", "name": "Qwen Test", "arch": "qwen2"},
                        {"id": "llama-test", "family": "llama", "name": "Llama Test", "arch": "llama"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        proc = _run_cli_subprocess("catalog", "--catalog", str(catalog_file), "--json", "--search", "qwen")
        assert proc.returncode == 0
        assert proc.stderr == ""
        payload = json.loads(proc.stdout)
        assert isinstance(payload, dict)
        assert payload["ok"] is True
        assert payload["count"] == 1
        assert payload["models"][0]["id"] == "qwen-test"

    def test_chat_json_success_exits_zero_and_stdout_is_pure_json(self, tmp_path: Path) -> None:
        model_path, tok_path = _touch_dummy_model(tmp_path)
        stdout = io.StringIO()
        stderr = io.StringIO()

        def _fake_loader(*_args: Any, **_kwargs: Any) -> _StubModel:
            return _StubModel()

        rc = main(
            [
                "chat",
                "--model",
                str(model_path),
                "--tokenizer",
                str(tok_path),
                "--prompt",
                "hello",
                "--json",
                "--no-kernel",
            ],
            stdout=stdout,
            stderr=stderr,
            model_loader=_fake_loader,  # type: ignore[arg-type]
        )
        assert rc == 0
        assert stderr.getvalue() == ""
        payload = json.loads(stdout.getvalue())
        assert payload["ok"] is True
        assert payload["command"] == "chat"
        assert payload["output"] == "echo:hello"
        assert payload["stats"] == {"tokens": 2}


class TestExitCodeTwoUsageErrors:
    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["--unknown-flag"],
            ["unknown-subcommand"],
            ["chat", "--unknown-flag"],
            ["translate"],  # missing required --model and --src-vocab
            ["convert", "--input", "in.gguf"],  # missing required --output
            ["eval"],  # missing required --model
        ],
    )
    def test_argparse_usage_errors_exit_two_on_stderr(self, argv: list[str]) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = main(argv, stdout=stdout, stderr=stderr)
        assert rc == EXIT_USAGE_ERROR == 2
        assert stdout.getvalue() == ""
        assert stderr.getvalue().strip() != ""

    def test_subprocess_unknown_flag_exits_two(self) -> None:
        proc = _run_cli_subprocess("catalog", "--definitely-not-a-flag")
        assert proc.returncode == 2
        assert proc.stdout == ""
        assert "unrecognized arguments" in proc.stderr

    @pytest.mark.parametrize(
        "argv",
        [
            ["chat", "--no-kernel"],  # missing --model or --gguf
            ["chat", "--model", "a.bin", "--gguf", "b.gguf", "--no-kernel"],  # mutually exclusive
            ["chat", "--model", "a.bin", "--max-tokens", "0", "--no-kernel"],
            ["chat", "--model", "a.bin", "--temperature", "-1", "--no-kernel"],
            ["chat", "--model", "a.bin", "--top-p", "1.5", "--no-kernel"],
            ["eval", "--model", "a.bin", "--max-tokens", "-5", "--no-kernel"],
        ],
    )
    def test_semantic_arg_validation_errors_exit_two_and_json_mode(self, argv: list[str]) -> None:
        # Text mode: error goes strictly to stderr, stdout stays empty
        stdout_text = io.StringIO()
        stderr_text = io.StringIO()
        rc_text = main(argv, stdout=stdout_text, stderr=stderr_text)
        assert rc_text == 2
        assert stdout_text.getvalue() == ""
        assert "error:" in stderr_text.getvalue()

        # JSON mode: structured error JSON on stdout, stderr stays empty
        stdout_json = io.StringIO()
        stderr_json = io.StringIO()
        rc_json = main([*argv, "--json"], stdout=stdout_json, stderr=stderr_json)
        assert rc_json == 2
        assert stderr_json.getvalue() == ""
        payload = json.loads(stdout_json.getvalue())
        assert payload["ok"] is False
        assert payload["code"] == 2
        assert isinstance(payload["error"], str) and payload["error"]


class TestExitCodeOneRuntimeErrors:
    def test_runtime_exception_exits_one_with_error_on_stderr(self, tmp_path: Path) -> None:
        model_path, tok_path = _touch_dummy_model(tmp_path)
        stdout = io.StringIO()
        stderr = io.StringIO()

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("inference kernel crashed")

        rc = main(
            [
                "chat",
                "--model",
                str(model_path),
                "--tokenizer",
                str(tok_path),
                "--prompt",
                "hi",
                "--no-kernel",
            ],
            stdout=stdout,
            stderr=stderr,
            model_loader=_boom,
        )
        assert rc == EXIT_RUNTIME_ERROR == 1
        assert stdout.getvalue() == ""
        assert "inference kernel crashed" in stderr.getvalue()

    def test_runtime_exception_in_json_mode_exits_one_with_parseable_stdout(self, tmp_path: Path) -> None:
        model_path, tok_path = _touch_dummy_model(tmp_path)
        stdout = io.StringIO()
        stderr = io.StringIO()

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("OOM during KV allocation")

        rc = main(
            [
                "chat",
                "--model",
                str(model_path),
                "--tokenizer",
                str(tok_path),
                "--prompt",
                "hi",
                "--json",
                "--no-kernel",
            ],
            stdout=stdout,
            stderr=stderr,
            model_loader=_boom,
        )
        assert rc == 1
        assert stderr.getvalue() == ""
        payload = json.loads(stdout.getvalue())
        assert payload == {"ok": False, "error": "OOM during KV allocation", "code": 1}

    def test_subprocess_corrupt_checkpoint_exits_one_and_preserves_json_stdout(self, tmp_path: Path) -> None:
        model_path, tok_path = _touch_dummy_model(tmp_path)

        proc_text = _run_cli_subprocess(
            "chat",
            "--model",
            str(model_path),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "hi",
            "--no-kernel",
        )
        assert proc_text.returncode == 1
        assert proc_text.stdout == ""
        assert "error:" in proc_text.stderr

        proc_json = _run_cli_subprocess(
            "chat",
            "--model",
            str(model_path),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "hi",
            "--json",
            "--no-kernel",
        )
        assert proc_json.returncode == 1
        assert proc_json.stderr == ""
        payload = json.loads(proc_json.stdout)
        assert payload["ok"] is False
        assert payload["code"] == 1
        assert isinstance(payload["error"], str) and payload["error"]

    def test_missing_model_path_reports_nonzero_and_valid_json(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.bin"
        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = main(
            ["chat", "--model", str(missing), "--prompt", "hi", "--json", "--no-kernel"],
            stdout=stdout,
            stderr=stderr,
        )
        assert rc == EXIT_NOT_FOUND
        assert stderr.getvalue() == ""
        payload = json.loads(stdout.getvalue())
        assert payload["ok"] is False
        assert payload["code"] == EXIT_NOT_FOUND

    def test_main_run_wrapper_propagates_standard_exit_codes(self) -> None:
        assert run(["--help"], entrypoint=lambda _argv: EXIT_OK) == 0
        assert run(["chat"], entrypoint=lambda _argv: EXIT_RUNTIME_ERROR) == 1
        assert run(["--bad"], entrypoint=lambda _argv: EXIT_USAGE_ERROR) == 2
