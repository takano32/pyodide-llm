"""T3148.3.1: Pure-Python SDK packaging, MCP 6-tool JSON-RPC error cases,
worktree src/runtime/built/ guidance consistency, and top-25 frequent-file regression audit.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml
from engine.mcp_protocol import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_MODEL_NOT_LOADED,
    ERR_PARSE_ERROR,
    ERR_TOOL_NOT_FOUND,
    ERR_TOOL_VALIDATION,
)

from pyodide_llm import mcp
from tests.lib.built_guard import (
    BUILT_RECOVERY_COMMANDS,
    assert_built_dir_exists,
    assert_built_file_exists,
    format_missing_built_message,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
CONFLICT_MARKER_RE = re.compile(r"^(?:<<<<<<< |>>>>>>> )", re.MULTILINE)
EXPECTED_MCP_TOOLS = frozenset({"generate", "translate", "embed", "decide", "rerank", "seq2seq"})


def _build_wheel(out_dir: Path) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        *(["--no-build-isolation"] if importlib.util.find_spec("setuptools") is not None else []),
        "--no-deps",
        "--no-cache-dir",
        str(REPO_ROOT),
        "-w",
        str(out_dir),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        shutil.rmtree(REPO_ROOT / "build", ignore_errors=True)
        for egg in (REPO_ROOT / "src" / "python").glob("*.egg-info"):
            shutil.rmtree(egg, ignore_errors=True)
        for egg in REPO_ROOT.glob("*.egg-info"):
            shutil.rmtree(egg, ignore_errors=True)
    assert res.returncode == 0, f"pip wheel failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    wheels = list(out_dir.glob("pyodide_llm-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
    return wheels[0]


def _make_unloaded_server() -> mcp.McpServer:
    args = mcp.build_mcp_parser().parse_args(["--no-kernel"])
    return mcp.create_server_from_args(args)


# ---------------------------------------------------------------------------
# 1. pyproject.toml automatic package discovery & wheel packaging completeness
# ---------------------------------------------------------------------------


def test_pyproject_uses_automatic_package_discovery_and_unpinned_deps() -> None:
    data = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    setuptools_cfg = data["tool"]["setuptools"]

    # Automatic discovery via [tool.setuptools.packages.find], not a hardcoded list.
    packages_cfg = setuptools_cfg.get("packages")
    assert isinstance(packages_cfg, dict) and "find" in packages_cfg, (
        "pyproject.toml must use [tool.setuptools.packages.find] automatic discovery"
    )
    find_cfg = packages_cfg["find"]
    assert "src" in find_cfg.get("where", [])
    assert "src/python" in find_cfg.get("where", [])
    assert find_cfg.get("namespaces") is False

    # Never pin exact dependency versions (==).
    for dep in data["project"].get("dependencies", []):
        assert "==" not in dep, f"Exact dependency pin forbidden: {dep}"
    for req in data["build-system"].get("requires", []):
        assert "==" not in req, f"Exact build dependency pin forbidden: {req}"


def test_wheel_packages_all_pyodide_llm_modules_and_discovered_subpackages(tmp_path: Path) -> None:
    whl = _build_wheel(tmp_path)
    assert whl.name.endswith("-py3-none-any.whl")

    expected_sdk_files = {
        f"pyodide_llm/{p.relative_to(REPO_ROOT / 'src' / 'pyodide_llm').as_posix()}"
        for p in (REPO_ROOT / "src" / "pyodide_llm").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and (p.suffix == ".py" or p.name == "py.typed")
    }
    assert len(expected_sdk_files) >= 12, f"Expected >= 12 SDK files (11 .py + py.typed), got {len(expected_sdk_files)}"

    with zipfile.ZipFile(whl) as zf:
        names = set(zf.namelist())
        missing_sdk = sorted(expected_sdk_files - names)
        assert missing_sdk == [], f"Wheel missing pyodide_llm files: {missing_sdk}"

        for subpkg_init in (
            "pyodide_llm/__init__.py",
            "pyodide_llm/commands/__init__.py",
            "engine/__init__.py",
            "convert/__init__.py",
            "convert/families/__init__.py",
            "benchmark/__init__.py",
            "gpu/__init__.py",
            "ui/__init__.py",
            "llm.py",
            "llama2_convert.py",
        ):
            assert subpkg_init in names, f"Wheel missing discovered package/module: {subpkg_init}"

        meta_entries = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(meta_entries) == 1
        meta_text = zf.read(meta_entries[0]).decode("utf-8")
        assert "Name: pyodide-llm" in meta_text
        assert "Requires-Dist: numpy>=1.24" in meta_text
        assert "==" not in "\n".join(line for line in meta_text.splitlines() if line.startswith("Requires-Dist:"))


# ---------------------------------------------------------------------------
# 2. MCP 6 tools JSON-RPC 2.0 protocol & parameter error/edge cases
# ---------------------------------------------------------------------------


def test_mcp_exposes_all_six_tools() -> None:
    server = _make_unloaded_server()
    names = {t["name"] for t in server.list_tools()}
    assert EXPECTED_MCP_TOOLS.issubset(names), f"Missing MCP tools: {EXPECTED_MCP_TOOLS - names}"


@pytest.mark.parametrize(
    ("message", "expected_code"),
    [
        ("not-a-dict", ERR_INVALID_REQUEST),
        ({"jsonrpc": "1.0", "id": 1, "method": "ping"}, ERR_INVALID_REQUEST),
        ({"jsonrpc": "2.0", "id": 1}, ERR_INVALID_REQUEST),
        ({"jsonrpc": "2.0", "id": 1, "method": ""}, ERR_INVALID_REQUEST),
        ({"jsonrpc": "2.0", "id": 1, "method": 42}, ERR_INVALID_REQUEST),
        ({"jsonrpc": "2.0", "id": True, "method": "ping"}, ERR_INVALID_REQUEST),
        ({"jsonrpc": "2.0", "id": [1], "method": "ping"}, ERR_INVALID_REQUEST),
        ({"jsonrpc": "2.0", "id": 2, "method": "nonexistent/method"}, ERR_METHOD_NOT_FOUND),
        ({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": ["bad"]}, ERR_INVALID_PARAMS),
        ({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {}}, ERR_INVALID_PARAMS),
        ({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "   "}}, ERR_INVALID_PARAMS),
        ({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": 123}}, ERR_INVALID_PARAMS),
        ({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "unknown_tool"}}, ERR_TOOL_NOT_FOUND),
        (
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "embed", "arguments": ["bad"]}},
            ERR_TOOL_VALIDATION,
        ),
    ],
)
def test_mcp_jsonrpc_protocol_error_cases(message: Any, expected_code: int) -> None:
    server = _make_unloaded_server()
    resp = server.handle_message(message)
    assert resp is not None
    assert resp["jsonrpc"] == "2.0"
    assert "error" in resp
    assert resp["error"]["code"] == expected_code


def test_mcp_stdio_bad_json_and_oversized_payload() -> None:
    server = _make_unloaded_server()
    bad_ndjson = "{not valid json}\n"
    out = io.StringIO()
    rc = server.serve_stdio(stdin=io.StringIO(bad_ndjson), stdout=out)
    assert rc == 0
    resp = json.loads(out.getvalue().strip())
    assert resp["error"]["code"] == ERR_PARSE_ERROR

    # Content-Length framed malformed JSON
    raw_body = b'{"jsonrpc": "2.0", "id": 1,'
    framed = f"Content-Length: {len(raw_body)}\r\n\r\n{raw_body.decode('ascii')}"
    out_framed = io.StringIO()
    rc2 = server.serve_stdio(stdin=io.StringIO(framed), stdout=out_framed)
    assert rc2 == 0
    header, _, body = out_framed.getvalue().partition("\r\n\r\n")
    assert header.startswith("Content-Length:")
    resp2 = json.loads(body)
    assert resp2["error"]["code"] == ERR_PARSE_ERROR

    # Oversized payload rejected with ERR_INVALID_REQUEST
    big_line = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping", "params": {"pad": "x" * 256}}) + "\n"
    out_big = io.StringIO()
    rc3 = server.serve_stdio(stdin=io.StringIO(big_line), stdout=out_big, max_request_bytes=64)
    assert rc3 == 0
    resp3 = json.loads(out_big.getvalue().strip())
    assert resp3["error"]["code"] == ERR_INVALID_REQUEST
    assert resp3["error"]["data"]["type"] == "PAYLOAD_TOO_LARGE"


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_code"),
    [
        # generate
        ("generate", {}, ERR_TOOL_VALIDATION),
        ("generate", {"prompt": 123}, ERR_TOOL_VALIDATION),
        ("generate", {"prompt": "hi", "max_tokens": 0}, ERR_TOOL_VALIDATION),
        ("generate", {"prompt": "hi", "max_tokens": True}, ERR_TOOL_VALIDATION),
        ("generate", {"prompt": "hi", "unexpected": 1}, ERR_TOOL_VALIDATION),
        ("generate", {"prompt": "hi"}, ERR_MODEL_NOT_LOADED),
        # translate
        ("translate", {}, ERR_TOOL_VALIDATION),
        ("translate", {"text": 999}, ERR_TOOL_VALIDATION),
        ("translate", {"text": "hi", "beam_size": 0}, ERR_TOOL_VALIDATION),
        ("translate", {"text": "hi", "beam_size": False}, ERR_TOOL_VALIDATION),
        ("translate", {"text": "hi", "unexpected": 1}, ERR_TOOL_VALIDATION),
        ("translate", {"text": "hi"}, ERR_MODEL_NOT_LOADED),
        # embed
        ("embed", {}, ERR_TOOL_VALIDATION),
        ("embed", {"text": 42}, ERR_TOOL_VALIDATION),
        ("embed", {"texts": "not-a-list"}, ERR_TOOL_VALIDATION),
        ("embed", {"texts": [1, 2]}, ERR_TOOL_VALIDATION),
        ("embed", {"text": "hi", "dim": 0}, ERR_TOOL_VALIDATION),
        ("embed", {"text": "hi", "dim": True}, ERR_TOOL_VALIDATION),
        ("embed", {"text": "hi", "unexpected": 1}, ERR_TOOL_VALIDATION),
        # decide
        ("decide", {}, ERR_TOOL_VALIDATION),
        ("decide", {"record": "not-an-object"}, ERR_TOOL_VALIDATION),
        ("decide", {"record": {}, "max_tokens": 0}, ERR_TOOL_VALIDATION),
        ("decide", {"record": {}, "max_tokens": True}, ERR_TOOL_VALIDATION),
        ("decide", {"record": {}, "unexpected": 1}, ERR_TOOL_VALIDATION),
        ("decide", {"record": {"state": "x", "questions": []}}, ERR_MODEL_NOT_LOADED),
        # rerank
        ("rerank", {}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q"}, ERR_TOOL_VALIDATION),
        ("rerank", {"documents": ["a"]}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": 123, "documents": ["a"]}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q", "documents": "not-a-list"}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q", "documents": [123]}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q", "documents": ["a"], "top_k": 0}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q", "documents": ["a"], "top_k": True}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q", "documents": ["a"], "dim": 0}, ERR_TOOL_VALIDATION),
        ("rerank", {"query": "q", "documents": ["a"], "unexpected": 1}, ERR_TOOL_VALIDATION),
        # seq2seq
        ("seq2seq", {}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"text": 123}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"token_ids": "not-a-list"}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"token_ids": [1, "bad"]}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"token_ids": [True]}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"text": "hi", "max_new_tokens": 0}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"text": "hi", "max_new_tokens": True}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"text": "hi", "forced_bos_token_id": False}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"text": "hi", "unexpected": 1}, ERR_TOOL_VALIDATION),
        ("seq2seq", {"text": "hi"}, ERR_MODEL_NOT_LOADED),
    ],
)
def test_mcp_all_six_tools_error_and_edge_cases(
    tool_name: str,
    arguments: dict[str, Any],
    expected_code: int,
) -> None:
    server = _make_unloaded_server()
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
    )
    assert resp is not None
    assert "error" in resp, f"Expected error for {tool_name}({arguments}), got {resp}"
    assert resp["error"]["code"] == expected_code


# ---------------------------------------------------------------------------
# 3. Worktree src/runtime/built/ missing-artifact guidance consistency
# ---------------------------------------------------------------------------


def test_worktree_built_guard_ts_and_python_guidance_exact_parity(tmp_path: Path) -> None:
    missing_file = tmp_path / "src" / "runtime" / "built" / "simdkernel_plain.wasm"
    missing_dir = tmp_path / "src" / "runtime" / "built"

    rel_file = str(missing_file.relative_to(REPO_ROOT))
    rel_dir = str(missing_dir.relative_to(REPO_ROOT))
    py_msg = format_missing_built_message(rel_file)
    for cmd in BUILT_RECOVERY_COMMANDS:
        assert cmd in py_msg
    assert "src/runtime/built/" in py_msg

    with pytest.raises(FileNotFoundError) as file_exc:
        assert_built_file_exists(missing_file)
    assert str(file_exc.value) == py_msg

    with pytest.raises(FileNotFoundError) as dir_exc:
        assert_built_dir_exists(missing_dir)
    assert str(dir_exc.value) == format_missing_built_message(rel_dir)

    # Verify exact byte-for-byte parity with tests/lib/built-guard.ts
    node_script = (
        "import('./tests/lib/built-guard.ts').then(m => {"
        f"const target = {json.dumps(str(missing_file))};"
        "try { m.assertBuiltFileExists(target); process.exit(1); }"
        "catch (e) { process.stdout.write(e.message); }"
        "})"
    )
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == py_msg


def test_key_ts_checks_use_unified_built_guard() -> None:
    guarded_files = (
        "tests/checks/docs-check.ts",
        "tests/checks/wasm64-pointer-lint-check.ts",
        "tests/contracts/rwkv7-check.ts",
        "tests/contracts/kernel-exports-parity-check.ts",
        "tests/gpu/gpu-fallback-e2e-check.ts",
    )
    for rel in guarded_files:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "../lib/built-guard.ts" in text, f"{rel} must import ../lib/built-guard.ts"
        assert "assertBuiltFileExists" in text or "assertBuiltDirExists" in text, (
            f"{rel} must invoke assertBuiltFileExists or assertBuiltDirExists"
        )


# ---------------------------------------------------------------------------
# 4. Top-25 most frequently modified files regression audit
# ---------------------------------------------------------------------------


def _top_frequent_code_files(limit: int = 25) -> list[str]:
    proc = subprocess.run(
        ["git", "log", "--pretty=format:", "--name-only", "-n", "500"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    excluded = {"TASKS.md", "CHANGELOG.md", "docs/tasks/README.md"}
    counts: Counter[str] = Counter()
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            rel = line.strip()
            if not rel or rel in excluded:
                continue
            if (REPO_ROOT / rel).is_file():
                counts[rel] += 1
    return [rel for rel, _ in counts.most_common(limit)]


def test_top_25_frequent_files_regression_audit() -> None:
    top_files = _top_frequent_code_files(limit=25)
    assert len(top_files) == 25, f"Expected 25 frequent tracked files, got {len(top_files)}"

    for rel in top_files:
        path = REPO_ROOT / rel
        text = path.read_text(encoding="utf-8")
        assert text.strip(), f"Top-25 file is unexpectedly empty: {rel}"
        assert not CONFLICT_MARKER_RE.search(text), f"Unresolved conflict marker in top-25 file: {rel}"
        assert not path.with_suffix(path.suffix + ".orig").exists(), f"Leftover .orig backup for {rel}"
        assert not path.with_suffix(path.suffix + ".rej").exists(), f"Leftover .rej backup for {rel}"

        if path.suffix == ".py":
            ast.parse(text, filename=rel)
        elif path.suffix == ".json":
            json.loads(text)
        elif path.suffix in {".yml", ".yaml"}:
            parsed = yaml.safe_load(text)
            assert parsed is not None, f"Empty YAML in top-25 file: {rel}"
