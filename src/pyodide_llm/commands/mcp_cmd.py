"""MCP CLI subcommand handler (T1481)."""
from __future__ import annotations

import argparse
import json
import shlex
from typing import IO, Any, cast

from engine.mcp_client import McpSecurityPolicy, McpStdioClient

from pyodide_llm.commands import (
    EXIT_OK,
)
from pyodide_llm.commands import (
    emit_json as _emit_json,
)

__all__ = ["_cmd_mcp", "cmd_mcp"]


def cmd_mcp(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    stderr: IO[str],
) -> int:
    server_cmd = shlex.split(args.server)
    if not server_cmd:
        raise ValueError("--server command must not be empty")

    def _confirm(tool_name: str, tool_args: dict[str, Any]) -> bool:
        stderr.write(
            f"Allow MCP tool '{tool_name}' with arguments {json.dumps(tool_args, ensure_ascii=False)}? [y/N]: "
        )
        stderr.flush()
        answer = stdin.readline().strip().lower()
        return answer in ("y", "yes")

    policy = McpSecurityPolicy.from_names(
        args.allow_tool,
        allow_all=bool(args.allow_all_tools),
        confirm_before_call=bool(args.confirm),
        confirm_callback=_confirm if args.confirm else None,
    )

    with McpStdioClient(server_cmd, timeout_sec=args.timeout, policy=policy) as client:
        if args.mcp_action == "list-tools":
            tools = client.list_tools(filter_by_policy=bool(args.allow_tool and not args.allow_all_tools))
            payload: dict[str, Any] = {
                "ok": True,
                "command": "mcp",
                "action": "list-tools",
                "backend": kernel_info["backend"],
                "tools": tools,
            }
            if args.as_json:
                _emit_json(payload, stdout)
            else:
                for tool in tools:
                    stdout.write(f"{tool['name']}: {tool.get('description', '')}\n")
            return EXIT_OK

        if not args.tool:
            raise ValueError("--tool is required when mcp_action is 'call'")
        parsed_args: Any = json.loads(args.args)
        if not isinstance(parsed_args, dict):
            raise ValueError("--args must decode to a JSON object")
        result = client.call_tool(args.tool, cast(dict[str, Any], parsed_args), timeout_sec=args.timeout)
        payload = {
            "ok": True,
            "command": "mcp",
            "action": "call",
            "backend": kernel_info["backend"],
            "tool": args.tool,
            "result": result,
        }
        if args.as_json:
            _emit_json(payload, stdout)
        else:
            stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        return EXIT_OK


_cmd_mcp = cmd_mcp
