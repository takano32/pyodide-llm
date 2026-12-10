"""T964.2: External MCP stdio client, T944 ToolRegistry adapter, and security policy.

Connects to external MCP servers over stdio subprocesses, manages process lifecycle
and per-call timeouts (emitting `notifications/cancelled` on timeout), enforces an
explicit allowed-tool whitelist and optional pre-execution confirmation callback, and
adapts discovered MCP tools into `engine.tool_calling.ToolDefinition` / `ToolRegistry`.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.mcp_server import JSONRPC_VERSION, MCP_PROTOCOL_VERSION
from engine.tool_calling import ToolDefinition, ToolRegistry


class McpClientError(Exception):
    """Base error raised by the MCP stdio client."""


class McpRemoteError(McpClientError):
    """Raised when the remote MCP server returns a JSON-RPC error response."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"MCP error {code}: {message}")
        self.code = int(code)
        self.remote_message = str(message)
        self.data = data


class McpTimeoutError(McpClientError, TimeoutError):
    """Raised when an MCP request exceeds its configured timeout."""


class McpPermissionError(McpClientError, PermissionError):
    """Raised when a tool call is blocked by whitelist or user confirmation policy."""


@dataclass(frozen=True)
class McpSecurityPolicy:
    """Security boundary for calling external MCP tools (T964.2.3).

    By default (`allow_all=False` and empty `allowed_tools`), no external tool is
    permitted to execute until explicitly listed in `allowed_tools`.
    """

    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    allow_all: bool = False
    confirm_before_call: bool = False
    confirm_callback: Callable[[str, dict[str, Any]], bool] | None = None

    @classmethod
    def from_names(
        cls,
        allowed_tools: Iterable[str] = (),
        *,
        allow_all: bool = False,
        confirm_before_call: bool = False,
        confirm_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> McpSecurityPolicy:
        cleaned = frozenset(name.strip() for name in allowed_tools if str(name).strip())
        return cls(
            allowed_tools=cleaned,
            allow_all=allow_all,
            confirm_before_call=confirm_before_call,
            confirm_callback=confirm_callback,
        )

    def is_allowed(self, tool_name: str) -> bool:
        if self.allow_all:
            return True
        return tool_name in self.allowed_tools

    def authorize_call(self, tool_name: str, arguments: dict[str, Any]) -> None:
        if not self.is_allowed(tool_name):
            raise McpPermissionError(
                f"MCP tool '{tool_name}' is not in the allowed tools whitelist "
                f"(allowed: {sorted(self.allowed_tools)})."
            )
        if self.confirm_before_call:
            if self.confirm_callback is None:
                raise McpPermissionError(
                    f"MCP tool '{tool_name}' requires confirmation but no confirm_callback was provided."
                )
            approved = bool(self.confirm_callback(tool_name, arguments))
            if not approved:
                raise McpPermissionError(f"Execution of MCP tool '{tool_name}' was denied by user confirmation.")


class McpStdioClient:
    """Lifecycle-managed JSON-RPC 2.0 over stdio client for an external MCP server (T964.2.1)."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        timeout_sec: float = 15.0,
        client_name: str = "pyodide-llm-cli",
        client_version: str = "0.1.0",
        policy: McpSecurityPolicy | None = None,
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty sequence of arguments.")
        self.command = [str(part) for part in command]
        self.cwd = str(cwd) if cwd is not None else None
        self.env = dict(env) if env is not None else None
        self.timeout_sec = float(timeout_sec)
        self.client_name = client_name
        self.client_version = client_version
        self.policy = policy if policy is not None else McpSecurityPolicy()

        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[Any, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 0
        self._closed = False
        self._server_info: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def server_info(self) -> dict[str, Any] | None:
        return self._server_info

    def start(self) -> None:
        if self.is_running:
            return
        self._closed = False
        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=self.cwd,
            env=merged_env,
        )
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="mcp-stdio-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                line = proc.stdout.readline()
                if line == "":
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.lower().startswith("content-length:"):
                    try:
                        length = int(stripped.split(":", 1)[1].strip())
                    except ValueError:
                        continue
                    while True:
                        hdr = proc.stdout.readline()
                        if hdr == "" or hdr in ("\r\n", "\n"):
                            break
                    raw = proc.stdout.read(length)
                else:
                    raw = stripped
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg:
                    req_id = msg["id"]
                    with self._pending_lock:
                        q = self._pending.get(req_id)
                    if q is not None:
                        q.put(msg)
        finally:
            # Unblock any waiting callers if the subprocess exited unexpectedly
            eof_sentinel = {
                "jsonrpc": JSONRPC_VERSION,
                "error": {"code": -32099, "message": "MCP server process closed stdout"},
            }
            with self._pending_lock:
                for q in self._pending.values():
                    q.put(eof_sentinel)

    def _send_raw(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise McpClientError("MCP server subprocess is not running.")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except BrokenPipeError as exc:
                raise McpClientError("MCP server subprocess stdin pipe broke.") from exc

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            payload["params"] = params
        self._send_raw(payload)

    def send_cancel(self, request_id: Any, reason: str = "timeout") -> None:
        try:
            self.notify("notifications/cancelled", {"requestId": request_id, "reason": reason})
        except McpClientError:
            pass

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        if not self.is_running:
            self.start()
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = q

        payload: dict[str, Any] = {
            "jsonrpc": JSONRPC_VERSION,
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        effective_timeout = self.timeout_sec if timeout_sec is None else float(timeout_sec)
        try:
            self._send_raw(payload)
            try:
                resp = q.get(timeout=effective_timeout)
            except queue.Empty as exc:
                self.send_cancel(req_id, reason=f"client timeout after {effective_timeout:.2f}s")
                raise McpTimeoutError(
                    f"MCP request '{method}' (id={req_id}) timed out after {effective_timeout:.2f}s."
                ) from exc
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if "error" in resp:
            err = resp["error"]
            raise McpRemoteError(
                int(err.get("code", -32603)),
                str(err.get("message", "Unknown MCP error")),
                data=err.get("data"),
            )
        result = resp.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def initialize(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        result = self.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
            timeout_sec=timeout_sec,
        )
        self._server_info = result.get("serverInfo") if isinstance(result.get("serverInfo"), dict) else None
        self.notify("notifications/initialized", {})
        return result

    def list_tools(
        self,
        *,
        filter_by_policy: bool = False,
        timeout_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        result = self.request("tools/list", {}, timeout_sec=timeout_sec)
        raw_tools = result.get("tools", [])
        tools = [t for t in raw_tools if isinstance(t, dict) and isinstance(t.get("name"), str)]
        if filter_by_policy:
            return [t for t in tools if self.policy.is_allowed(str(t["name"]))]
        return tools

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments) if arguments is not None else {}
        self.policy.authorize_call(name, args)
        return self.request(
            "tools/call",
            {"name": name, "arguments": args},
            timeout_sec=timeout_sec,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None and not pipe.closed:
                    pipe.close()
            except OSError:
                pass
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)

    def __enter__(self) -> McpStdioClient:
        self.start()
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ------------------------------------------------------------------ T944 Tool Calling adapter (T964.2.2)


def _extract_mcp_result(result: dict[str, Any]) -> Any:
    """Convert an MCP `tools/call` response into a concise Tool Calling output value."""
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    content = result.get("content")
    if isinstance(content, list):
        texts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        if len(texts) == 1:
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError:
                return texts[0]
        if texts:
            return "\n".join(texts)
    return result


def mcp_tool_to_tool_definition(
    tool_spec: dict[str, Any],
    call_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
    *,
    name_prefix: str = "",
) -> ToolDefinition:
    """Convert an MCP tool descriptor into an `engine.tool_calling.ToolDefinition` (T964.2.2)."""
    remote_name = str(tool_spec.get("name", "")).strip()
    if not remote_name:
        raise ValueError("MCP tool spec must include a non-empty 'name'.")
    local_name = f"{name_prefix}{remote_name}" if name_prefix else remote_name
    description = str(tool_spec.get("description", ""))
    input_schema = tool_spec.get("inputSchema")
    parameters = (
        dict(input_schema)
        if isinstance(input_schema, dict)
        else {"type": "object", "properties": {}}
    )
    parameters.setdefault("type", "object")

    def _handler(**kwargs: Any) -> Any:
        raw_result = call_fn(remote_name, kwargs)
        if raw_result.get("isError"):
            raise McpClientError(str(_extract_mcp_result(raw_result)))
        return _extract_mcp_result(raw_result)

    return ToolDefinition(
        name=local_name,
        description=description,
        parameters=parameters,
        handler=_handler,
    )


class McpToolAdapter:
    """Discovers allowed external MCP tools and registers them into a T944 `ToolRegistry`."""

    def __init__(
        self,
        client: McpStdioClient,
        *,
        name_prefix: str = "",
        timeout_sec: float | None = None,
    ) -> None:
        self.client = client
        self.name_prefix = name_prefix
        self.timeout_sec = timeout_sec

    def discover_tool_definitions(self) -> list[ToolDefinition]:
        """List remote tools permitted by `client.policy` and adapt them to `ToolDefinition`."""
        specs = self.client.list_tools(filter_by_policy=True, timeout_sec=self.timeout_sec)

        def _dispatch(remote_name: str, args: dict[str, Any]) -> dict[str, Any]:
            return self.client.call_tool(remote_name, args, timeout_sec=self.timeout_sec)

        return [
            mcp_tool_to_tool_definition(spec, _dispatch, name_prefix=self.name_prefix)
            for spec in specs
        ]

    def register_into(self, registry: ToolRegistry) -> list[ToolDefinition]:
        """Register all permitted MCP tools into an existing `ToolRegistry`."""
        definitions = self.discover_tool_definitions()
        for tool_def in definitions:
            registry.register(tool_def)
        return definitions
