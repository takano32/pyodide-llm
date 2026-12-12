"""T1491: Unit tests for CLI UX improvements: catalog --search, --json output, and GGUF validation."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

from pyodide_llm.api import Model
from pyodide_llm.cli import (
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_USAGE_ERROR,
    main,
)


class _DummyInner:
    stats = {"tokens": 2, "tokens_per_second": 25.0}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []


class _FakeModel(Model):
    def __init__(self, reply: str = "gguf ok") -> None:
        super().__init__(_DummyInner())
        self._reply = reply

    def stream(self, prompt: str = "", **kwargs: Any):
        self._inner.calls.append({"prompt": prompt, **kwargs})
        yield self._reply


def _write_minimal_gguf(path: Path) -> None:
    key = b"general.name"
    val = b"tiny"
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, 1)
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)
    buf += struct.pack("<Q", len(val)) + val
    path.write_bytes(bytes(buf))


def _write_sample_catalog(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "tiny-lm",
                        "name": "SB Intuitions tiny-lm 29M",
                        "family": "tiny-lm",
                        "architecture": "llama",
                    },
                    {
                        "id": "hf-qwen3-0.6b",
                        "name": "Qwen3 0.6B Instruct",
                        "family": "qwen3",
                        "architecture": "qwen3",
                    },
                    {
                        "id": "gemma-3-270m",
                        "name": "Gemma 3 270M IT",
                        "family": "gemma3",
                        "architecture": "gemma3",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_catalog_search_filters_by_id_family_and_name_case_insensitively(tmp_path: Path) -> None:
    cat = _write_sample_catalog(tmp_path / "models.json")

    # Match by family (mixed case)
    out_family = io.StringIO()
    rc = main(["catalog", "--catalog", str(cat), "--search", "GEMMA3", "--json", "--no-kernel"], stdout=out_family)
    assert rc == EXIT_OK
    payload_family = json.loads(out_family.getvalue())
    assert payload_family["ok"] is True
    assert payload_family["command"] == "catalog"
    assert payload_family["query"] == "GEMMA3"
    assert payload_family["count"] == 1
    assert payload_family["models"] == [
        {"id": "gemma-3-270m", "name": "Gemma 3 270M IT", "family": "gemma3", "arch": "gemma3"}
    ]

    # Match by name substring
    out_name = io.StringIO()
    rc_name = main(["catalog", "--catalog", str(cat), "--search", "intuitions", "--json", "--no-kernel"], stdout=out_name)
    assert rc_name == EXIT_OK
    payload_name = json.loads(out_name.getvalue())
    assert [m["id"] for m in payload_name["models"]] == ["tiny-lm"]

    # Match by id substring using global --json before subcommand
    out_id = io.StringIO()
    rc_id = main(["--json", "catalog", "--catalog", str(cat), "--search", "HF-QWEN3", "--no-kernel"], stdout=out_id)
    assert rc_id == EXIT_OK
    payload_id = json.loads(out_id.getvalue())
    assert [m["id"] for m in payload_id["models"]] == ["hf-qwen3-0.6b"]

    # Text output without --json includes id, family, and name
    out_text = io.StringIO()
    rc_text = main(["catalog", "--catalog", str(cat), "--search", "qwen3", "--no-kernel"], stdout=out_text)
    assert rc_text == EXIT_OK
    assert "hf-qwen3-0.6b\tqwen3\tQwen3 0.6B Instruct\n" == out_text.getvalue()


def test_catalog_default_repo_models_json_and_corrupt_json_handling(tmp_path: Path) -> None:
    # Default repo catalog/models.json resolves without --catalog
    out = io.StringIO()
    err = io.StringIO()
    rc = main(["catalog", "--search", "tiny-lm", "--json", "--no-kernel"], stdout=out, stderr=err)
    assert rc == EXIT_OK
    assert err.getvalue() == ""
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["count"] >= 1
    assert any(m["id"] == "tiny-lm" for m in payload["models"])

    # Corrupt catalog JSON returns EXIT_USAGE_ERROR with structured JSON error
    bad_cat = tmp_path / "broken.json"
    bad_cat.write_text("{not-json", encoding="utf-8")
    out_bad = io.StringIO()
    rc_bad = main(["catalog", "--catalog", str(bad_cat), "--json", "--no-kernel"], stdout=out_bad)
    assert rc_bad == EXIT_USAGE_ERROR
    err_payload = json.loads(out_bad.getvalue())
    assert err_payload["ok"] is False
    assert err_payload["code"] == EXIT_USAGE_ERROR
    assert "Invalid catalog JSON" in err_payload["error"]


def test_chat_gguf_quick_inference_success_and_json_output(tmp_path: Path) -> None:
    gguf = tmp_path / "tiny.gguf"
    _write_minimal_gguf(gguf)
    loaded: list[tuple[Any, Any]] = []

    def _loader(model_path: Any, tok_path: Any) -> Model:
        loaded.append((model_path, tok_path))
        return _FakeModel("quick gguf answer")

    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["chat", "--gguf", str(gguf), "-p", "hello", "--json", "--no-kernel"],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        model_loader=_loader,
    )
    assert rc == EXIT_OK
    assert err.getvalue() == ""
    assert loaded == [(gguf, None)]
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["command"] == "chat"
    assert payload["format"] == "gguf"
    assert payload["model"] == str(gguf)
    assert payload["prompt"] == "hello"
    assert payload["output"] == "quick gguf answer"

    # Also works when passing .gguf directly to --model/-m
    out_m = io.StringIO()
    rc_m = main(
        ["chat", "-m", str(gguf), "-p", "hi", "--no-kernel"],
        stdin=io.StringIO(""),
        stdout=out_m,
        stderr=io.StringIO(),
        model_loader=_loader,
    )
    assert rc_m == EXIT_OK
    assert out_m.getvalue() == "quick gguf answer\n"


def test_chat_gguf_validation_errors_and_exit_codes(tmp_path: Path) -> None:
    # 1. Missing GGUF file -> EXIT_NOT_FOUND (text & json)
    missing = tmp_path / "missing.gguf"
    err_missing = io.StringIO()
    rc_missing = main(["chat", "--gguf", str(missing), "-p", "hi", "--no-kernel"], stdout=io.StringIO(), stderr=err_missing)
    assert rc_missing == EXIT_NOT_FOUND
    assert "GGUF model file not found" in err_missing.getvalue()

    out_missing_json = io.StringIO()
    rc_missing_json = main(
        ["chat", "--gguf", str(missing), "-p", "hi", "--json", "--no-kernel"],
        stdout=out_missing_json,
        stderr=io.StringIO(),
    )
    assert rc_missing_json == EXIT_NOT_FOUND
    missing_payload = json.loads(out_missing_json.getvalue())
    assert missing_payload["ok"] is False
    assert missing_payload["code"] == EXIT_NOT_FOUND

    # 2. Empty (0-byte) GGUF file -> EXIT_USAGE_ERROR
    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"")
    err_empty = io.StringIO()
    rc_empty = main(["chat", "--gguf", str(empty), "-p", "hi", "--no-kernel"], stdout=io.StringIO(), stderr=err_empty)
    assert rc_empty == EXIT_USAGE_ERROR
    assert "empty" in err_empty.getvalue().lower()

    # 3. Invalid GGUF magic header -> EXIT_USAGE_ERROR (json)
    bad = tmp_path / "corrupt.gguf"
    bad.write_bytes(b"NOT_A_GGUF_FILE")
    out_bad = io.StringIO()
    rc_bad = main(
        ["chat", "--gguf", str(bad), "-p", "hi", "--json", "--no-kernel"],
        stdout=out_bad,
        stderr=io.StringIO(),
    )
    assert rc_bad == EXIT_USAGE_ERROR
    bad_payload = json.loads(out_bad.getvalue())
    assert bad_payload["ok"] is False
    assert bad_payload["code"] == EXIT_USAGE_ERROR
    assert "magic header" in bad_payload["error"]

    # 4. Directory passed as --gguf -> EXIT_USAGE_ERROR
    gguf_dir = tmp_path / "dir.gguf"
    gguf_dir.mkdir()
    err_dir = io.StringIO()
    rc_dir = main(["chat", "--gguf", str(gguf_dir), "-p", "hi", "--no-kernel"], stdout=io.StringIO(), stderr=err_dir)
    assert rc_dir == EXIT_USAGE_ERROR
    assert "not a regular file" in err_dir.getvalue()

    # 5. Neither --model nor --gguf, and both --model and --gguf -> EXIT_USAGE_ERROR
    err_none = io.StringIO()
    assert main(["chat", "-p", "hi", "--no-kernel"], stdout=io.StringIO(), stderr=err_none) == EXIT_USAGE_ERROR
    assert "--model" in err_none.getvalue() and "--gguf" in err_none.getvalue()

    err_both = io.StringIO()
    assert (
        main(["chat", "-m", "a.bin", "--gguf", str(bad), "-p", "hi", "--no-kernel"], stdout=io.StringIO(), stderr=err_both)
        == EXIT_USAGE_ERROR
    )
    assert "not both" in err_both.getvalue()


def test_convert_gguf_rejects_empty_and_invalid_files_cleanly(tmp_path: Path) -> None:
    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"")
    out_empty = io.StringIO()
    rc_empty = main(
        ["convert", "-i", str(empty), "-o", str(tmp_path / "out"), "--json", "--no-kernel"],
        stdout=out_empty,
        stderr=io.StringIO(),
    )
    assert rc_empty == EXIT_USAGE_ERROR
    payload = json.loads(out_empty.getvalue())
    assert payload["ok"] is False
    assert payload["code"] == EXIT_USAGE_ERROR
    assert "empty" in payload["error"].lower()
