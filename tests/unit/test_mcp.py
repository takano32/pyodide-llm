"""T964.3: Contract tests for pyodide-llm MCP stdio server, external MCP client, and T944 adapter."""
from __future__ import annotations

import io
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from engine.mcp_client import (
    McpOriginError,
    McpPermissionError,
    McpRemoteError,
    McpResponseTooLargeError,
    McpSecurityPolicy,
    McpStdioClient,
    McpTimeoutError,
    McpToolAdapter,
    redact_sensitive_fields,
    validate_cors_headers,
    validate_mcp_endpoint_url,
)
from engine.mcp_server import (
    ERR_METHOD_NOT_FOUND,
    ERR_MODEL_NOT_LOADED,
    ERR_PARSE_ERROR,
    ERR_REQUEST_CANCELLED,
    ERR_TOOL_NOT_FOUND,
    ERR_TOOL_VALIDATION,
    MCP_PROTOCOL_VERSION,
    McpServer,
)
from engine.tool_calling import ToolCall, ToolRegistry, run_tool_loop

from pyodide_llm.cli import EXIT_OK
from pyodide_llm.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _python_env() -> dict[str, str]:
    py_paths = [str(REPO_ROOT / "src"), str(REPO_ROOT / "src" / "python")]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        py_paths.append(existing)
    return {**os.environ, "PYTHONPATH": os.pathsep.join(py_paths)}


# ------------------------------------------------------------------ T964.3.1: MCP server contract tests


def test_mcp_server_initialize_list_and_call_all_builtin_tools() -> None:
    server = McpServer(
        generate_fn=lambda **kw: f"gen:{kw['prompt']}:{kw['max_tokens']}",
        translate_fn=lambda **kw: f"ja:{kw['text']}",
        decide_fn=lambda **kw: {"head": kw["head_kind"], "valid": True, "record": kw["record"]},
    )

    # 1. initialize
    init_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {}},
        }
    )
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert init_resp["result"]["serverInfo"]["name"] == "pyodide-llm"
    assert "tools" in init_resp["result"]["capabilities"]

    # notifications/initialized returns None
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) is None

    # 2. tools/list registers generate, translate, embed, decide with JSON Schemas
    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tools = {t["name"]: t for t in list_resp["result"]["tools"]}
    assert set(tools.keys()) == {"generate", "translate", "embed", "decide"}
    for name, spec in tools.items():
        assert spec["inputSchema"]["type"] == "object", name

    # 3. tools/call roundtrips for all 4 tools
    gen_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "generate", "arguments": {"prompt": "hello", "max_tokens": 16}},
        }
    )
    assert gen_resp is not None
    assert gen_resp["result"]["structuredContent"] == {"text": "gen:hello:16"}

    tr_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "translate", "arguments": {"text": "good morning"}},
        }
    )
    assert tr_resp is not None
    assert tr_resp["result"]["structuredContent"] == {"translation": "ja:good morning"}

    emb_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "embed", "arguments": {"text": "ローカル推論", "dim": 32}},
        }
    )
    assert emb_resp is not None
    emb_sc = emb_resp["result"]["structuredContent"]
    assert emb_sc["count"] == 1
    assert emb_sc["dim"] == 32
    assert len(emb_sc["embeddings"][0]) == 32

    dec_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "decide", "arguments": {"record": {"id": 1}, "head_kind": "grammar"}},
        }
    )
    assert dec_resp is not None
    assert dec_resp["result"]["structuredContent"]["valid"] is True


def test_mcp_server_cancellation_and_structured_error_codes() -> None:
    server = McpServer()  # no model/translator loaded

    # Pre-cancel request id 99 via notification
    assert (
        server.handle_message(
            {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 99, "reason": "user aborted"},
            }
        )
        is None
    )
    cancelled_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "embed", "arguments": {"text": "should not run"}},
        }
    )
    assert cancelled_resp is not None
    assert cancelled_resp["error"]["code"] == ERR_REQUEST_CANCELLED
    assert cancelled_resp["error"]["data"]["type"] == "REQUEST_CANCELLED"
    assert cancelled_resp["error"]["data"]["reason"] == "user aborted"

    # Unknown method -> -32601
    bad_method = server.handle_message({"jsonrpc": "2.0", "id": 10, "method": "resources/unknown"})
    assert bad_method is not None
    assert bad_method["error"]["code"] == ERR_METHOD_NOT_FOUND

    # Unknown tool -> -32001
    bad_tool = server.handle_message(
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    )
    assert bad_tool is not None
    assert bad_tool["error"]["code"] == ERR_TOOL_NOT_FOUND

    # Schema validation error -> -32002 (missing required 'prompt')
    bad_args = server.handle_message(
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "generate", "arguments": {}}}
    )
    assert bad_args is not None
    assert bad_args["error"]["code"] == ERR_TOOL_VALIDATION
    assert bad_args["error"]["data"]["type"] == "TOOL_VALIDATION_ERROR"

    # Model not loaded -> -32004
    no_model = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "generate", "arguments": {"prompt": "hi"}},
        }
    )
    assert no_model is not None
    assert no_model["error"]["code"] == ERR_MODEL_NOT_LOADED
    assert no_model["error"]["data"]["type"] == "MODEL_NOT_LOADED"


def test_mcp_server_stdio_loop_handles_ndjson_and_parse_error() -> None:
    server = McpServer()
    requests = "\n".join(
        [
            "{not-valid-json",
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "embed", "arguments": {"text": "abc", "dim": 16}}}),
        ]
    ) + "\n"
    out = io.StringIO()
    rc = server.serve_stdio(stdin=io.StringIO(requests), stdout=out)
    assert rc == 0
    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["error"]["code"] == ERR_PARSE_ERROR
    assert lines[1]["result"] == {}
    assert lines[2]["result"]["structuredContent"]["dim"] == 16


# ------------------------------------------------------------------ T964.3.2: Subprocess MCP client, timeout, whitelist & T944 adapter


def _write_mock_mcp_server(tmp_path: Path) -> Path:
    script = tmp_path / "mock_mcp_server.py"
    script.write_text(
        textwrap.dedent(
            """\
            import json
            import sys
            import time

            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if "id" not in msg:
                    continue
                req_id = msg["id"]
                method = msg.get("method")
                params = msg.get("params") or {}
                if method == "initialize":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-mcp", "version": "0.1"},
                        },
                    }
                elif method == "tools/list":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "echo",
                                    "description": "Echo a message back.",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"message": {"type": "string"}},
                                        "required": ["message"],
                                    },
                                },
                                {
                                    "name": "slow_op",
                                    "description": "Sleep for requested seconds.",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"delay": {"type": "number"}},
                                        "required": ["delay"],
                                    },
                                },
                                {
                                    "name": "danger_delete",
                                    "description": "Should remain blocked by whitelist.",
                                    "inputSchema": {"type": "object", "properties": {}},
                                },
                            ]
                        },
                    }
                elif method == "tools/call":
                    name = params.get("name")
                    args = params.get("arguments") or {}
                    if name == "echo":
                        resp = {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": json.dumps({"echoed": args.get("message", "")})}],
                                "structuredContent": {"echoed": args.get("message", "")},
                                "isError": False,
                            },
                        }
                    elif name == "slow_op":
                        time.sleep(float(args.get("delay", 0.5)))
                        resp = {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {"content": [{"type": "text", "text": "done"}], "isError": False},
                        }
                    else:
                        resp = {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32001, "message": f"Unknown tool: {name}"},
                        }
                else:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown method: {method}"},
                    }
                sys.stdout.write(json.dumps(resp) + "\\n")
                sys.stdout.flush()
            """
        ),
        encoding="utf-8",
    )
    return script


def test_mcp_client_subprocess_roundtrip_whitelist_confirm_and_timeout(tmp_path: Path) -> None:
    mock_script = _write_mock_mcp_server(tmp_path)
    approvals: list[tuple[str, dict[str, Any]]] = []

    def _confirm(tool_name: str, tool_args: dict[str, Any]) -> bool:
        approvals.append((tool_name, tool_args))
        return tool_args.get("message") != "deny-me"

    policy = McpSecurityPolicy.from_names(
        ["echo", "slow_op"],
        confirm_before_call=True,
        confirm_callback=_confirm,
    )

    with McpStdioClient([sys.executable, str(mock_script)], policy=policy, timeout_sec=5.0) as client:
        assert client.is_running
        assert client.server_info == {"name": "mock-mcp", "version": "0.1"}

        # Whitelisted tool succeeds when confirmed
        res = client.call_tool("echo", {"message": "hello-mcp"})
        assert res["structuredContent"] == {"echoed": "hello-mcp"}
        assert approvals == [("echo", {"message": "hello-mcp"})]

        # Denied by confirmation callback
        with pytest.raises(McpPermissionError, match="denied by user confirmation"):
            client.call_tool("echo", {"message": "deny-me"})

        # Blocked by whitelist (danger_delete not in allowed_tools)
        with pytest.raises(McpPermissionError, match="not in the allowed tools whitelist"):
            client.call_tool("danger_delete", {})

        # Per-call timeout raises McpTimeoutError cleanly
        with pytest.raises(McpTimeoutError, match="timed out"):
            client.call_tool("slow_op", {"delay": 1.0}, timeout_sec=0.15)

    assert not client.is_running


def test_mcp_tool_adapter_bridges_into_t944_tool_registry_and_loop(tmp_path: Path) -> None:
    mock_script = _write_mock_mcp_server(tmp_path)
    policy = McpSecurityPolicy.from_names(["echo"])

    with McpStdioClient([sys.executable, str(mock_script)], policy=policy, timeout_sec=5.0) as client:
        registry = ToolRegistry()
        adapter = McpToolAdapter(client, name_prefix="ext_")
        registered = adapter.register_into(registry)

        # Only whitelisted tool `echo` is registered as `ext_echo`
        assert [t.name for t in registered] == ["ext_echo"]
        assert registry.get("ext_danger_delete") is None

        # Direct ToolRegistry.execute dispatch
        exec_res = registry.execute(ToolCall(id="c1", name="ext_echo", arguments={"message": "via-t944"}))
        assert exec_res.ok is True
        assert exec_res.output == {"echoed": "via-t944"}

        # Full T944 run_tool_loop integration
        turns = iter(
            [
                '<tool_call>{"name": "ext_echo", "arguments": {"message": "loop-ok"}}</tool_call>',
                "Echo result received: loop-ok",
            ]
        )
        loop_out = run_tool_loop(
            lambda _msgs: next(turns),
            [{"role": "user", "content": "Echo loop-ok"}],
            registry,
            family="qwen",
        )
        assert loop_out["stopped_reason"] == "completed"
        assert "loop-ok" in loop_out["final_text"]
        assert loop_out["trace"][0]["ok"] is True


def test_python_m_pyodide_llm_mcp_live_subprocess_and_cli_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", _python_env()["PYTHONPATH"])
    # Connect McpStdioClient directly to `python -m pyodide_llm.mcp`
    policy = McpSecurityPolicy.from_names(["embed", "generate"])
    with McpStdioClient(
        [sys.executable, "-m", "pyodide_llm.mcp", "--no-kernel"],
        env=_python_env(),
        policy=policy,
        timeout_sec=10.0,
    ) as client:
        tools = client.list_tools()
        assert {t["name"] for t in tools} == {"generate", "translate", "embed", "decide", "rerank", "seq2seq"}

        emb = client.call_tool("embed", {"text": "MCP end-to-end", "dim": 16})
        assert emb["structuredContent"]["dim"] == 16
        assert emb["structuredContent"]["count"] == 1

        # Calling generate without --model returns structured McpRemoteError (-32004)
        with pytest.raises(McpRemoteError) as exc_info:
            client.call_tool("generate", {"prompt": "test"})
        assert exc_info.value.code == ERR_MODEL_NOT_LOADED

    # CLI `mcp call` subcommand with --confirm approval via stdin
    out = io.StringIO()
    err = io.StringIO()
    server_cmd = f"{sys.executable} -m pyodide_llm.mcp --no-kernel"
    rc = cli_main(
        [
            "mcp",
            "call",
            "--server",
            server_cmd,
            "--allow-tool",
            "embed",
            "--confirm",
            "--tool",
            "embed",
            "--args",
            '{"text": "cli-ok", "dim": 16}',
            "--json",
            "--no-kernel",
        ],
        stdin=io.StringIO("y\n"),
        stdout=out,
        stderr=err,
    )
    assert rc == EXIT_OK, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["ok"] is True
    assert payload["tool"] == "embed"
    assert payload["result"]["structuredContent"]["dim"] == 16


# ------------------------------------------------------------------ T1269: CORS / timeout / response size / confirmation security tests


def test_mcp_endpoint_url_and_cors_validation() -> None:
    assert validate_mcp_endpoint_url("https://mcp.example.com/sse") == "https://mcp.example.com"
    assert validate_mcp_endpoint_url("http://localhost:8765/mcp") == "http://localhost:8765"
    assert validate_mcp_endpoint_url("http://127.0.0.1:8080/mcp") == "http://127.0.0.1:8080"

    # Reject insecure non-localhost HTTP, dangerous schemes, embedded creds, SSRF, control chars
    for bad_url in (
        "",
        "http://evil.example.com/mcp",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://user:secret@mcp.example.com/mcp",
        "https://169.254.169.254/latest/meta-data",
        "https://mcp.example.com/mcp\r\nX-Injected: 1",
    ):
        with pytest.raises(McpOriginError):
            validate_mcp_endpoint_url(bad_url)

    # Allowed origins allowlist
    assert (
        validate_mcp_endpoint_url(
            "https://mcp.example.com:443/v1",
            allowed_origins=["https://mcp.example.com"],
        )
        == "https://mcp.example.com"
    )
    with pytest.raises(McpOriginError, match="not in allowed_origins"):
        validate_mcp_endpoint_url("https://other.example.com/v1", allowed_origins=["https://mcp.example.com"])

    # CORS headers verification
    assert validate_cors_headers({"Access-Control-Allow-Origin": "*"}, "https://app.local") is True
    assert (
        validate_cors_headers(
            {"Access-Control-Allow-Origin": "https://app.local", "Access-Control-Allow-Credentials": "true"},
            "https://app.local",
            with_credentials=True,
        )
        is True
    )
    with pytest.raises(McpOriginError, match="missing Access-Control-Allow-Origin"):
        validate_cors_headers({}, "https://app.local")
    with pytest.raises(McpOriginError, match="Wildcard"):
        validate_cors_headers({"Access-Control-Allow-Origin": "*"}, "https://app.local", with_credentials=True)
    with pytest.raises(McpOriginError, match="Wildcard"):
        validate_cors_headers(
            {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Credentials": "true"},
            "https://app.local",
        )
    with pytest.raises(McpOriginError, match="mismatch"):
        validate_cors_headers({"Access-Control-Allow-Origin": "https://other.local"}, "https://app.local")


def test_mcp_confirmation_redaction_and_fail_closed_callback() -> None:
    payload = McpSecurityPolicy.build_confirmation_request(
        "remote_fetch",
        {
            "url": "https://api.example.com/data",
            "api_key": "sk-secret-value",
            "headers": {"Authorization": "Bearer super-secret", "X-Trace": "ok"},
            "body": "x" * 400,
        },
        server_origin="https://mcp.example.com",
    )
    assert payload["tool"] == "remote_fetch"
    assert payload["server_origin"] == "https://mcp.example.com"
    preview = payload["arguments_preview"]
    assert preview["api_key"] == "[REDACTED]"
    assert preview["headers"]["Authorization"] == "[REDACTED]"
    assert preview["headers"]["X-Trace"] == "ok"
    assert preview["body"].endswith("(+144 chars)")
    assert redact_sensitive_fields({"password": "pw"}) == {"password": "[REDACTED]"}

    # Confirm callback throwing an exception must fail closed as McpPermissionError
    def _exploding_confirm(_name: str, _args: dict[str, Any]) -> bool:
        raise RuntimeError("dialog crashed")

    policy = McpSecurityPolicy.from_names(["echo"], confirm_before_call=True, confirm_callback=_exploding_confirm)
    with pytest.raises(McpPermissionError, match="Confirmation callback failed"):
        policy.authorize_call("echo", {"message": "hi"})


def test_mcp_client_rejects_oversized_response_and_invalid_bounds(tmp_path: Path) -> None:
    huge_server = tmp_path / "huge_mcp_server.py"
    huge_server.write_text(
        textwrap.dedent(
            """\
            import json
            import sys

            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if "id" not in msg:
                    continue
                req_id = msg["id"]
                method = msg.get("method")
                if method == "initialize":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "huge", "version": "1"}},
                    }
                else:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": "A" * 8192}], "isError": False},
                    }
                sys.stdout.write(json.dumps(resp) + "\\n")
                sys.stdout.flush()
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        McpStdioClient([sys.executable, str(huge_server)], timeout_sec=0)
    with pytest.raises(ValueError):
        McpStdioClient([sys.executable, str(huge_server)], timeout_sec=9999)
    with pytest.raises(ValueError):
        McpStdioClient([sys.executable, str(huge_server)], max_response_bytes=16)

    policy = McpSecurityPolicy.from_names(["dump"])
    with McpStdioClient(
        [sys.executable, str(huge_server)],
        policy=policy,
        timeout_sec=5.0,
        max_response_bytes=1024,
    ) as client:
        with pytest.raises(McpResponseTooLargeError, match="max_response_bytes"):
            client.call_tool("dump", {})


def test_mcp_server_rejects_oversized_stdio_request() -> None:
    server = McpServer()
    oversized = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "embed", "arguments": {"text": "Z" * 2048}}}
    ) + "\n"
    out = io.StringIO()
    rc = server.serve_stdio(stdin=io.StringIO(oversized), stdout=out, max_request_bytes=256)
    assert rc == 0
    resp = json.loads(out.getvalue().strip())
    assert resp["error"]["data"]["type"] == "PAYLOAD_TOO_LARGE"
