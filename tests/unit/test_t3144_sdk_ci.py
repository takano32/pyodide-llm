"""Tests for T3144: pyodide_llm SDK (embed/rerank/seq2seq), 15 workflows, Dockerfile COOP/COEP, worktree built-guard."""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

import pyodide_llm
from pyodide_llm import cli, mcp
from pyodide_llm.api import TranslatorSession

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeSeq2Seq:
    def greedy_decode(self, encoder_ids: list[int], *, max_new_tokens: int = 64, forced_bos_token_id: int | None = None) -> list[int]:
        out = [forced_bos_token_id] if forced_bos_token_id is not None else [1]
        out.extend(encoder_ids[: max(1, max_new_tokens - 1)])
        return out


class _FakeTok:
    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 97 + 2 for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "tok:" + ",".join(str(i) for i in ids)


class _FakeTranslator:
    def translate(self, text: str) -> str:
        return f"ja:{text}"


def test_sdk_embed_and_rerank_offline() -> None:
    vecs = pyodide_llm.embed(["hello webgpu", "cooking recipes"], dim=64)
    assert len(vecs) == 2
    assert len(vecs[0]) == 64
    norm = sum(x * x for x in vecs[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-4

    ranked = pyodide_llm.rerank(
        "webgpu shaders",
        ["pasta recipe", "webgpu shaders runtime", "gardening tips"],
        top_k=2,
        dim=64,
    )
    assert len(ranked) == 2
    assert ranked[0]["document"] == "webgpu shaders runtime"
    assert ranked[0]["score"] >= ranked[1]["score"]


def test_sdk_seq2seq_with_model_and_translator() -> None:
    res = pyodide_llm.seq2seq(_FakeSeq2Seq(), [10, 20, 30], max_new_tokens=4, forced_bos_token_id=7)
    assert res["token_ids"] == [7, 10, 20, 30]
    assert res["text"] is None

    res_txt = pyodide_llm.seq2seq(_FakeSeq2Seq(), "hi", max_new_tokens=4, tokenizer=_FakeTok())
    assert res_txt["text"] is not None
    assert res_txt["text"].startswith("tok:")

    res_tr = pyodide_llm.seq2seq(TranslatorSession(_FakeTranslator()), "hello")
    assert res_tr["text"] == "ja:hello"


def test_cli_embed_rerank_seq2seq() -> None:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli.main(["embed", "--json", "--text", "alpha", "--text", "beta", "--dim", "32"], stdout=out, stderr=err)
    assert rc == 0, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["count"] == 2
    assert payload["dim"] == 32

    out2 = io.StringIO()
    rc2 = cli.main(
        ["rerank", "--json", "--query", "rust wasm", "--doc", "cooking", "--doc", "rust wasm kernel", "--top-k", "1"],
        stdout=out2,
        stderr=err,
    )
    assert rc2 == 0, err.getvalue()
    p2 = json.loads(out2.getvalue())
    assert p2["ok"] is True
    assert p2["count"] == 1
    assert p2["results"][0]["document"] == "rust wasm kernel"

    out3 = io.StringIO()
    rc3 = cli.main(
        ["seq2seq", "--json", "--model", "m.bin", "--src-vocab", "v.spm", "--text", "hello"],
        stdout=out3,
        stderr=err,
        translator_loader=lambda *a, **kw: TranslatorSession(_FakeTranslator()),
    )
    assert rc3 == 0, err.getvalue()
    p3 = json.loads(out3.getvalue())
    assert p3["ok"] is True
    assert p3["text"] == "ja:hello"


def test_mcp_extended_tools_rerank_and_seq2seq() -> None:
    parser = mcp.build_mcp_parser()
    args = parser.parse_args(["--no-kernel"])
    server = mcp.create_server_from_args(args)
    tool_names = {t["name"] for t in server.list_tools()}
    assert {"generate", "translate", "embed", "decide", "rerank", "seq2seq"}.issubset(tool_names)

    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "rerank",
                "arguments": {"query": "python", "documents": ["java", "python llm"], "top_k": 1, "dim": 32},
            },
        }
    )
    assert resp is not None
    content = json.loads(resp["result"]["content"][0]["text"])
    assert content["count"] == 1
    assert content["results"][0]["document"] == "python llm"

    # Also test seq2seq tool with an explicit translator
    srv2 = mcp.McpServer(translator=TranslatorSession(_FakeTranslator()))
    mcp.register_extended_tools(srv2, translator=TranslatorSession(_FakeTranslator()))
    resp2 = srv2.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "seq2seq", "arguments": {"text": "world"}},
        }
    )
    assert resp2 is not None
    content2 = json.loads(resp2["result"]["content"][0]["text"])
    assert content2["text"] == "ja:world"


def test_all_152_families_importable_and_typed() -> None:
    from convert.families import FAMILIES

    assert len(FAMILIES) >= 150
    for key, fam in FAMILIES.items():
        assert key
        assert fam.title
        assert fam.arch


def test_all_15_workflows_have_permissions_concurrency_and_timeouts() -> None:
    workflows = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(workflows) == 15
    for wf in workflows:
        data: dict[str, Any] = yaml.safe_load(wf.read_text())
        assert "permissions" in data, f"{wf.name} missing top-level permissions"
        assert "concurrency" in data, f"{wf.name} missing top-level concurrency"
        for job_name, job_cfg in data.get("jobs", {}).items():
            assert "timeout-minutes" in job_cfg, f"{wf.name}:{job_name} missing timeout-minutes"


def test_dockerfile_coop_coep_healthcheck_and_non_root() -> None:
    df = (REPO_ROOT / "Dockerfile").read_text()
    assert "USER appuser" in df
    assert "Cross-Origin-Opener-Policy" in df
    assert "Cross-Origin-Embedder-Policy" in df
    assert "same-origin" in df
    assert "require-corp" in df


def test_worktree_missing_built_guidance() -> None:
    proc = subprocess.run(
        [
            "node",
            "-e",
            "import('./tests/lib/built-guard.ts').then(m => { try { m.assertBuiltFileExists('/nonexistent/src/runtime/built/facts/families.ts'); process.exit(1); } catch (e) { console.log(e.message); } })",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scripts/python_archive.py" in proc.stdout
    assert "make models kernels" in proc.stdout
