"""T1199: MCP JSON-RPC 2.0 protocol types, error codes, cancellation tokens, and stdio framing."""
from __future__ import annotations

import inspect
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import IO, Any

JSONRPC_VERSION = "2.0"
MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "pyodide-llm"
SERVER_VERSION = "0.1.0"

# Standard JSON-RPC 2.0 error codes
ERR_PARSE_ERROR = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL_ERROR = -32603

# MCP / server-defined structured error codes
ERR_REQUEST_CANCELLED = -32800
ERR_TOOL_NOT_FOUND = -32001
ERR_TOOL_VALIDATION = -32002
ERR_TOOL_EXECUTION = -32003
ERR_MODEL_NOT_LOADED = -32004
ERR_TOOL_TIMEOUT = -32005


class McpError(Exception):
    """Structured JSON-RPC / MCP error with machine-readable code and metadata."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        error_type: str = "MCP_ERROR",
        data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.error_type = error_type
        self.data = dict(data) if data is not None else {}

    def to_jsonrpc_error(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.error_type, **self.data}
        return {
            "code": self.code,
            "message": self.message,
            "data": payload,
        }


class McpCancelledError(McpError):
    """Raised when a request is cancelled via `notifications/cancelled`."""

    def __init__(self, request_id: Any, reason: str | None = None) -> None:
        detail = f"Request {request_id!r} was cancelled"
        if reason:
            detail = f"{detail}: {reason}"
        super().__init__(
            ERR_REQUEST_CANCELLED,
            detail,
            error_type="REQUEST_CANCELLED",
            data={"request_id": request_id, "reason": reason or ""},
        )


@dataclass
class CancelToken:
    """Thread-safe cancellation token passed to MCP tool handlers."""

    request_id: Any
    _event: threading.Event = field(default_factory=threading.Event)
    reason: str | None = None

    def cancel(self, reason: str | None = None) -> None:
        if reason is not None:
            self.reason = reason
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise McpCancelledError(self.request_id, self.reason)


@dataclass(frozen=True)
class McpTool:
    """Registered MCP tool definition and Python handler."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


# ------------------------------------------------------------------ Built-in tool schemas (T964.1.2)

GENERATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "description": "Input prompt text."},
        "max_tokens": {"type": "integer", "minimum": 1, "maximum": 8192},
        "temperature": {"type": "number", "minimum": 0.0, "maximum": 4.0},
        "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "top_k": {"type": "integer", "minimum": 0},
        "seed": {"type": "integer"},
        "json_schema": {"type": "object"},
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

TRANSLATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Source text to translate."},
        "beam_size": {"type": "integer", "minimum": 1, "maximum": 16},
        "max_length": {"type": "integer", "minimum": 1, "maximum": 4096},
        "source_lang": {"type": "string"},
        "target_lang": {"type": "string"},
    },
    "required": ["text"],
    "additionalProperties": False,
}

EMBED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Single input text to embed."},
        "texts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Batch of input texts to embed.",
        },
        "dim": {"type": "integer", "minimum": 8, "maximum": 4096},
        "normalize": {"type": "boolean"},
    },
    "additionalProperties": False,
}

DECIDE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "record": {"type": "object", "description": "Decision evaluation record."},
        "head_kind": {"type": "string", "enum": ["grammar", "joint", "pointer"]},
        "json_schema": {"type": "object"},
        "max_tokens": {"type": "integer", "minimum": 1, "maximum": 2048},
    },
    "required": ["record"],
    "additionalProperties": False,
}


def call_with_optional_cancel(handler: Callable[..., Any], arguments: dict[str, Any], token: CancelToken) -> Any:
    """Invoke handler, passing `cancel_token` only if the handler accepts it."""
    sig = inspect.signature(handler)
    accepts_token = "cancel_token" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_token:
        return handler(**arguments, cancel_token=token)
    return handler(**arguments)



def read_stdio_message(stream: IO[str]) -> tuple[str | None, bool]:
    """Read either a newline-delimited JSON message or a Content-Length framed message."""
    line = stream.readline()
    if line == "":
        return None, False
    stripped = line.strip()
    if stripped.lower().startswith("content-length:"):
        try:
            length = int(stripped.split(":", 1)[1].strip())
        except ValueError:
            return stripped, False
        # Drain headers until blank line
        while True:
            hdr = stream.readline()
            if hdr == "" or hdr in ("\r\n", "\n"):
                break
        body = stream.read(length)
        return body, True
    return line, False


def write_stdio_message(stream: IO[str], payload: dict[str, Any], *, framed: bool = False) -> None:
    encoded = json.dumps(payload, ensure_ascii=False)
    if framed:
        byte_len = len(encoded.encode("utf-8"))
        stream.write(f"Content-Length: {byte_len}\r\n\r\n{encoded}")
    else:
        stream.write(encoded + "\n")
    stream.flush()

_call_with_optional_cancel = call_with_optional_cancel
_read_stdio_message = read_stdio_message
_write_stdio_message = write_stdio_message
