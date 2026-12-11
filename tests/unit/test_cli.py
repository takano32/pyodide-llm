"""T935.3: Unit tests for `python -m pyodide_llm` unified CLI.

Covers:
- T935.3.1: chat, translate, convert, eval subcommands
- T935.3.2: stdin pipe batch processing and `--json` output schema
- T935.3.3: invalid arguments, missing models/files, non-zero exit codes, and error messages
- T935.1.4: simdkernel.so auto-detection and pure-NumPy fallback
"""
from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from pyodide_llm.api import Model, TranslatorSession
from pyodide_llm.cli import (
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_USAGE_ERROR,
    detect_simdkernel,
    main,
)


class _DummyInnerModel:
    vocab_size = 6
    seq_len = 32
    bos = 0
    add_bos = True
    stop_tokens = frozenset()
    specials: dict[str, int] = {}
    stats = {"tokens": 3, "tokens_per_second": 42.0}

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []


class _FakeModel(Model):
    def __init__(self, reply: str = "hello world") -> None:
        super().__init__(_DummyInnerModel())
        self._reply = reply

    def stream(self, prompt: str = "", **kwargs: Any):
        self._inner.calls.append({"prompt": prompt, **kwargs})
        for part in self._reply.split(" "):
            yield part + " "


class _FakeTranslator(TranslatorSession):
    def __init__(self) -> None:
        self._inner = None

    def translate(self, text: str, *, beam_size: int = 1, max_length: int | None = None) -> str:
        return f"JA:{text}"


def _write_dummy_pair(tmp_path: Path) -> tuple[Path, Path]:
    ckpt = tmp_path / "model.bin"
    tok = tmp_path / "model.tokenizer.bin"
    ckpt.write_bytes(b"ckpt")
    tok.write_bytes(b"tok")
    return ckpt, tok


def _write_minimal_gguf(path: Path) -> None:
    # Minimal valid GGUF v3 header: magic, version=3, n_tensors=0, n_kv=1 ("general.name" = "tiny")
    key = b"general.name"
    val = b"tiny"
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    buf += struct.pack("<Q", len(val)) + val
    path.write_bytes(bytes(buf))


# ------------------------------------------------------------------ T935.1.4: kernel detection
def test_detect_simdkernel_falls_back_to_numpy(tmp_path: Path):
    info_disabled = detect_simdkernel(disable=True)
    assert info_disabled == {"backend": "numpy", "kernel_path": None, "kernels": None}

    missing = tmp_path / "nonexistent.so"
    info_missing = detect_simdkernel(explicit=missing)
    assert info_missing["backend"] == "numpy"
    assert info_missing["kernel_path"] is None


# ------------------------------------------------------------------ T935.3.1 & T935.3.2: chat
def test_cli_chat_prompt_and_json_output(tmp_path: Path):
    ckpt, tok = _write_dummy_pair(tmp_path)
    out = io.StringIO()
    err = io.StringIO()
    fake = _FakeModel("alpha beta")
    code = main(
        ["chat", "-m", str(ckpt), "-t", str(tok), "-p", "hi", "--max-tokens", "16", "--stop", "END", "--json"],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        model_loader=lambda *_a, **_k: fake,
    )
    assert code == EXIT_OK
    assert err.getvalue() == ""
    data = json.loads(out.getvalue())
    assert data["ok"] is True
    assert data["command"] == "chat"
    assert data["backend"] == "numpy"
    assert data["prompt"] == "hi"
    assert data["output"] == "alpha beta "
    assert isinstance(data["stats"], dict)
    assert fake.inner.calls[0]["stop"] == ["END"]


def test_cli_chat_stdin_pipe_and_sibling_tokenizer_autodiscovery(tmp_path: Path):
    ckpt, _tok = _write_dummy_pair(tmp_path)
    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["chat", "-m", str(ckpt)],
        stdin=io.StringIO("piped prompt\n"),
        stdout=out,
        stderr=err,
        model_loader=lambda *_a, **_k: _FakeModel("streamed reply"),
    )
    assert code == EXIT_OK
    assert "streamed reply" in out.getvalue()


# ------------------------------------------------------------------ T935.3.1 & T935.3.2: translate
def test_cli_translate_batch_stdin_pipe_and_json(tmp_path: Path):
    m = tmp_path / "en-ja.bin"
    v = tmp_path / "spm.model"
    m.write_bytes(b"m")
    v.write_bytes(b"v")

    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["translate", "-m", str(m), "--src-vocab", str(v), "--batch", "--json"],
        stdin=io.StringIO("Hello\n\nGood morning\n"),
        stdout=out,
        stderr=err,
        translator_loader=lambda *_a, **_k: _FakeTranslator(),
    )
    assert code == EXIT_OK
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["command"] == "translate"
    assert payload["count"] == 2
    assert payload["items"] == [
        {"source": "Hello", "translation": "JA:Hello"},
        {"source": "Good morning", "translation": "JA:Good morning"},
    ]


# ------------------------------------------------------------------ T935.3.1: convert
def test_cli_convert_gguf_inspection_and_json(tmp_path: Path):
    gguf = tmp_path / "tiny.gguf"
    _write_minimal_gguf(gguf)
    out_prefix = tmp_path / "out" / "tiny"

    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["convert", "-i", str(gguf), "-o", str(out_prefix), "--json"],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
    )
    assert code == EXIT_OK
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["command"] == "convert"
    assert payload["format"] == "gguf"
    assert payload["tensor_count"] == 0
    assert Path(payload["output"]).is_file()


# ------------------------------------------------------------------ T935.3.1 & T935.3.2: eval
def test_cli_eval_jsonl_stdin_pipe_and_json(tmp_path: Path, monkeypatch):
    ckpt, tok = _write_dummy_pair(tmp_path)

    def _fake_eval(inner, record, **kwargs):
        return {"text": json.dumps({"ok": True, "state": record["state"]}), "schema_valid": True}

    monkeypatch.setattr("pyodide_llm.cli.evaluate_decision", _fake_eval)

    jsonl = '{"state": "case-1"}\n{"state": "case-2"}\n'
    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["eval", "-m", str(ckpt), "-t", str(tok), "-i", "-", "--head", "grammar", "--json"],
        stdin=io.StringIO(jsonl),
        stdout=out,
        stderr=err,
        model_loader=lambda *_a, **_k: _FakeModel(),
    )
    assert code == EXIT_OK
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["command"] == "eval"
    assert payload["total"] == 2
    assert payload["valid"] == 2
    assert len(payload["results"]) == 2


# ------------------------------------------------------------------ T935.3.3: error paths & exit codes
def test_cli_missing_model_returns_not_found_exit_code(tmp_path: Path):
    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["chat", "-m", str(tmp_path / "missing.bin"), "-p", "hi"],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
    )
    assert code == EXIT_NOT_FOUND
    assert "not found" in err.getvalue().lower()

    # Same error in --json mode
    out_json = io.StringIO()
    code_json = main(
        ["chat", "-m", str(tmp_path / "missing.bin"), "-p", "hi", "--json"],
        stdin=io.StringIO(""),
        stdout=out_json,
        stderr=io.StringIO(),
    )
    assert code_json == EXIT_NOT_FOUND
    err_payload = json.loads(out_json.getvalue())
    assert err_payload["ok"] is False
    assert err_payload["code"] == EXIT_NOT_FOUND


def test_cli_invalid_arguments_returns_usage_exit_code():
    code = main(["--unknown-flag-xyz"])
    assert code == EXIT_USAGE_ERROR


def test_python_m_pyodide_llm_help_subprocess():
    repo_root = Path(__file__).resolve().parent.parent.parent
    env = {"PYTHONPATH": f"{repo_root / 'src'}:{repo_root / 'src' / 'python'}"}
    proc = subprocess.run(
        [sys.executable, "-m", "pyodide_llm", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "chat" in proc.stdout and "translate" in proc.stdout and "convert" in proc.stdout and "eval" in proc.stdout


def test_cli_catalog_subcommand_and_split_modules(tmp_path: Path) -> None:
    """T1481: Verify catalog subcommand (--json, --filter, missing file) and modular command layout."""
    from pyodide_llm.commands import catalog_cmd, chat, convert, eval_cmd, mcp_cmd

    assert callable(chat._cmd_chat)
    assert callable(convert._cmd_convert)
    assert callable(eval_cmd._cmd_eval)
    assert callable(mcp_cmd._cmd_mcp)
    assert callable(catalog_cmd._cmd_catalog)

    cat = tmp_path / "models.json"
    cat.write_text(
        json.dumps(
            {
                "models": [
                    {"id": "tiny-lm", "name": "Tiny LM", "arch": "llama"},
                    {"id": "qwen3-4b", "name": "Qwen3 4B", "arch": "qwen3"},
                ]
            }
        ),
        encoding="utf-8",
    )
    out = io.StringIO()
    err = io.StringIO()
    rc = main(["catalog", "--catalog", str(cat), "--filter", "qwen", "--json", "--no-kernel"], stdout=out, stderr=err)
    assert rc == EXIT_OK
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["count"] == 1
    assert payload["models"][0]["id"] == "qwen3-4b"

    out_missing = io.StringIO()
    err_missing = io.StringIO()
    rc_missing = main(
        ["catalog", "--catalog", str(tmp_path / "nope.json"), "--no-kernel"],
        stdout=out_missing,
        stderr=err_missing,
    )
    assert rc_missing == EXIT_NOT_FOUND
    assert "Catalog file not found" in err_missing.getvalue()
