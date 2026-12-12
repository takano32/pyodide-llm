"""T1691: Resilience, edge-case, abnormal-input, and boundary unit tests for pyodide_llm/mcp.py."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pytest

from pyodide_llm.mcp import (
    MAX_ARGV_LENGTH,
    MAX_PATH_LENGTH,
    McpServer,
    build_mcp_parser,
    create_server_from_args,
    main,
)


def _ns(**overrides: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "model": None,
        "tokenizer": None,
        "translator_model": None,
        "src_vocab": None,
        "tgt_vocab": None,
        "shortlist": None,
        "kernel": None,
        "no_kernel": True,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


class TestCreateServerFromArgsResilience:
    def test_valid_empty_args_creates_mcp_server(self) -> None:
        server = create_server_from_args(_ns())
        assert isinstance(server, McpServer)

    @pytest.mark.parametrize("bad_args", [None, {}, [], "bad", 42])
    def test_non_namespace_args_rejected(self, bad_args: Any) -> None:
        with pytest.raises(TypeError, match="Namespace"):
            create_server_from_args(bad_args)

    def test_non_bool_no_kernel_rejected(self) -> None:
        with pytest.raises(TypeError, match="no_kernel"):
            create_server_from_args(_ns(no_kernel="yes"))

    @pytest.mark.parametrize("flag", ["model", "tokenizer", "translator_model", "src_vocab", "tgt_vocab", "shortlist", "kernel"])
    def test_empty_nul_and_oversized_paths_rejected(self, flag: str) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            create_server_from_args(_ns(**{flag: "   "}))
        with pytest.raises(ValueError, match="NUL byte"):
            create_server_from_args(_ns(**{flag: "foo\x00bar"}))
        with pytest.raises(ValueError, match="maximum path length"):
            create_server_from_args(_ns(**{flag: "a" * (MAX_PATH_LENGTH + 1)}))
        with pytest.raises(TypeError, match="path string or None"):
            create_server_from_args(_ns(**{flag: 12345}))

    def test_dangling_flag_combinations_rejected(self) -> None:
        with pytest.raises(ValueError, match="--tokenizer requires --model"):
            create_server_from_args(_ns(tokenizer="tok.bin"))
        with pytest.raises(ValueError, match="require --translator-model"):
            create_server_from_args(_ns(src_vocab="vocab.spm"))
        with pytest.raises(ValueError, match="require --translator-model"):
            create_server_from_args(_ns(tgt_vocab="vocab.spm"))
        with pytest.raises(ValueError, match="require --translator-model"):
            create_server_from_args(_ns(shortlist="short.bin"))
        with pytest.raises(ValueError, match="--src-vocab is required"):
            create_server_from_args(_ns(translator_model="marian.bin"))

    def test_missing_or_directory_translator_files_raise_expected_errors(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.bin"
        vocab = tmp_path / "vocab.spm"
        vocab.write_bytes(b"v")
        with pytest.raises(FileNotFoundError, match="--translator-model"):
            create_server_from_args(_ns(translator_model=str(missing), src_vocab=str(vocab)))

        as_dir = tmp_path / "dir_not_file"
        as_dir.mkdir()
        with pytest.raises(ValueError, match="regular file"):
            create_server_from_args(_ns(translator_model=str(as_dir), src_vocab=str(vocab)))


class TestMainResilience:
    def test_normal_stdio_jsonrpc_round_trip(self) -> None:
        req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        stdin = io.StringIO(req)
        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = main(["--no-kernel"], stdin=stdin, stdout=stdout, stderr=stderr)
        assert rc == 0
        assert stderr.getvalue() == ""
        resp = json.loads(stdout.getvalue().strip())
        assert resp["id"] == 1
        assert "result" in resp

    def test_invalid_streams_and_argv_types_raise_type_error(self) -> None:
        with pytest.raises(TypeError, match="stderr"):
            main([], stderr=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="stdout"):
            main([], stdout=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="stdin"):
            main([], stdin=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="argv"):
            main("--no-kernel")  # type: ignore[arg-type]

    def test_argv_boundary_and_malformed_entries_return_exit_2(self) -> None:
        err = io.StringIO()
        rc_long = main(["--no-kernel"] * (MAX_ARGV_LENGTH + 1), stderr=err)
        assert rc_long == 2
        assert "exceeds limit" in err.getvalue()

        err2 = io.StringIO()
        rc_non_str = main([123], stderr=err2)  # type: ignore[list-item]
        assert rc_non_str == 2
        assert "must be strings" in err2.getvalue()

        err3 = io.StringIO()
        rc_nul = main(["--model", "bad\x00.bin"], stderr=err3)
        assert rc_nul == 2
        assert "NUL byte" in err3.getvalue()

    def test_missing_model_returns_exit_3_and_invalid_combo_returns_exit_2(self, tmp_path: Path) -> None:
        err_missing = io.StringIO()
        rc_missing = main(["--no-kernel", "--model", str(tmp_path / "missing.bin")], stderr=err_missing)
        assert rc_missing == 3
        assert "error:" in err_missing.getvalue()

        err_bad = io.StringIO()
        rc_bad = main(["--no-kernel", "--tokenizer", "orphan.bin"], stderr=err_bad)
        assert rc_bad == 2
        assert "--tokenizer requires --model" in err_bad.getvalue()

    def test_parser_builds_expected_defaults(self) -> None:
        parser = build_mcp_parser()
        parsed = parser.parse_args([])
        assert parsed.model is None
        assert parsed.translator_model is None
        assert parsed.no_kernel is False
