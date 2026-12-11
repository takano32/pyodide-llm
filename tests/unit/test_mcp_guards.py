"""tests/unit/test_mcp_guards.py (T1644):
Unit test coverage, malformed JSON-RPC guards, unhashable id protection, bounded cancel-id
memory cap, and stdio payload-size limits for `src/python/engine/mcp_server.py`.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.mcp_protocol import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_TOOL_EXECUTION,
    ERR_TOOL_NOT_FOUND,
    ERR_TOOL_VALIDATION,
    McpTool,
)
from engine.mcp_server import MAX_CANCELLED_IDS, McpServer


def test_unhashable_id_and_invalid_jsonrpc_requests():
    srv = McpServer(register_defaults=False)

    # Non-dict / wrong jsonrpc / missing method
    r0 = srv.handle_message("not-a-dict")  # type: ignore[arg-type]
    assert r0 is not None and r0["error"]["code"] == ERR_INVALID_REQUEST

    r1 = srv.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})
    assert r1 is not None and r1["error"]["code"] == ERR_INVALID_REQUEST

    r2 = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": ""})
    assert r2 is not None and r2["error"]["code"] == ERR_INVALID_REQUEST

    # Unhashable id (list, dict) or bool must return INVALID_REQUEST without TypeError
    for bad_id in ([1, 2], {"a": 1}, True):
        resp = srv.handle_message({"jsonrpc": "2.0", "id": bad_id, "method": "ping"})
        assert resp is not None and resp["error"]["code"] == ERR_INVALID_REQUEST

    # Non-object params on request vs notification
    r_params = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": [1, 2]})
    assert r_params is not None and r_params["error"]["code"] == ERR_INVALID_PARAMS
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized", "params": [1]}) is None

    # Unknown method
    r_unk = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "unknown/method"})
    assert r_unk is not None and r_unk["error"]["code"] == ERR_METHOD_NOT_FOUND


def test_cancelled_ids_bounded_memory_and_unhashable_cancel_ignored():
    srv = McpServer(register_defaults=False)

    # Unhashable requestId in cancel notification must not crash
    srv.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": ["bad"]}})
    srv.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": {"k": 1}}})
    assert len(srv._cancelled_ids) == 0

    # Flood > MAX_CANCELLED_IDS distinct cancel notifications; map must stay bounded
    for i in range(MAX_CANCELLED_IDS + 200):
        srv.cancel_request(f"req-{i}", "timeout")
    assert len(srv._cancelled_ids) == MAX_CANCELLED_IDS
    # Most recent id is retained, earliest was evicted
    assert f"req-{MAX_CANCELLED_IDS + 199}" in srv._cancelled_ids
    assert "req-0" not in srv._cancelled_ids


def test_tools_call_validation_and_execution_errors():
    srv = McpServer(register_defaults=False)

    def _boom(_args: dict) -> dict:
        raise RuntimeError("tool crashed")

    srv.register_tool(
        McpTool(
            name="strict_tool",
            description="test",
            input_schema={
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
                "additionalProperties": False,
            },
            handler=_boom,
        )
    )

    with pytest.raises(ValueError, match="non-empty string"):
        srv.register_tool(McpTool(name="", description="x", input_schema={"type": "object"}, handler=_boom))

    # Missing tool name
    r1 = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "   "}})
    assert r1 is not None and r1["error"]["code"] == ERR_INVALID_PARAMS

    # Unknown tool
    r2 = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nope"}})
    assert r2 is not None and r2["error"]["code"] == ERR_TOOL_NOT_FOUND

    # Non-object arguments
    r3 = srv.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "strict_tool", "arguments": [1]}}
    )
    assert r3 is not None and r3["error"]["code"] == ERR_TOOL_VALIDATION

    # Schema mismatch
    r4 = srv.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "strict_tool", "arguments": {"count": "bad"}}}
    )
    assert r4 is not None and r4["error"]["code"] == ERR_TOOL_VALIDATION

    # Execution exception wrapped cleanly as ERR_TOOL_EXECUTION
    r5 = srv.handle_message(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "strict_tool", "arguments": {"count": 1}}}
    )
    assert r5 is not None and r5["error"]["code"] == ERR_TOOL_EXECUTION


def test_serve_stdio_oversized_payload_and_parse_error_recovery():
    srv = McpServer(register_defaults=False)
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"blob": "x" * 200}}),
        "{not-json",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
    ]
    stdin = io.StringIO("\n".join(lines) + "\n")
    stdout = io.StringIO()
    rc = srv.serve_stdio(stdin=stdin, stdout=stdout, max_request_bytes=128)
    assert rc == 0

    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(responses) == 3
    assert responses[0]["error"]["code"] == ERR_INVALID_REQUEST
    assert responses[1]["error"]["code"] == ERR_PARSE_ERROR
    assert responses[2] == {"jsonrpc": "2.0", "id": 2, "result": {}}
