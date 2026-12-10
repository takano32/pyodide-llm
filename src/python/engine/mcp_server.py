"""T964.1: Lightweight JSON-RPC 2.0 over stdio Model Context Protocol (MCP) server.

Exposes local pyodide-llm inference, translation, embedding, and structured decision
tools (`generate`, `translate`, `embed`, `decide`) with JSON Schema input validation,
`notifications/cancelled` cancellation tracking, and structured JSON-RPC error codes.
"""
from __future__ import annotations

import inspect
import json
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import IO, Any

from engine.decide import evaluate_decision
from engine.embeddings import extract_model_embedding, hash_embed
from engine.grammar import validate_json_value
from engine.sampler import Sampling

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


def _call_with_optional_cancel(handler: Callable[..., Any], arguments: dict[str, Any], token: CancelToken) -> Any:
    """Invoke handler, passing `cancel_token` only if the handler accepts it."""
    sig = inspect.signature(handler)
    accepts_token = "cancel_token" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_token:
        return handler(**arguments, cancel_token=token)
    return handler(**arguments)


class McpServer:
    """JSON-RPC 2.0 over stdio MCP server for pyodide-llm (T964.1)."""

    def __init__(
        self,
        *,
        name: str = SERVER_NAME,
        version: str = SERVER_VERSION,
        protocol_version: str = MCP_PROTOCOL_VERSION,
        model: Any | None = None,
        translator: Any | None = None,
        generate_fn: Callable[..., str] | None = None,
        translate_fn: Callable[..., str] | None = None,
        embed_fn: Callable[..., list[float] | list[list[float]]] | None = None,
        decide_fn: Callable[..., dict[str, Any]] | None = None,
        register_defaults: bool = True,
    ) -> None:
        self.name = name
        self.version = version
        self.protocol_version = protocol_version
        self._model = model
        self._translator = translator
        self._generate_fn = generate_fn
        self._translate_fn = translate_fn
        self._embed_fn = embed_fn
        self._decide_fn = decide_fn
        self._tools: dict[str, McpTool] = {}
        self._lock = threading.Lock()
        self._cancelled_ids: dict[Any, str] = {}
        self._inflight: dict[Any, CancelToken] = {}
        self._initialized = False

        if register_defaults:
            self._register_builtin_tools()

    def register_tool(self, tool: McpTool) -> None:
        if not tool.name or not isinstance(tool.name, str):
            raise ValueError("MCP tool name must be a non-empty string.")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        return [tool.to_mcp_dict() for tool in self._tools.values()]

    def _register_builtin_tools(self) -> None:
        self.register_tool(
            McpTool(
                name="generate",
                description="Generate text using the local pyodide-llm model.",
                input_schema=GENERATE_SCHEMA,
                handler=self._tool_generate,
            )
        )
        self.register_tool(
            McpTool(
                name="translate",
                description="Translate text locally using a Marian translation model.",
                input_schema=TRANSLATE_SCHEMA,
                handler=self._tool_translate,
            )
        )
        self.register_tool(
            McpTool(
                name="embed",
                description="Compute L2-normalized local text embeddings.",
                input_schema=EMBED_SCHEMA,
                handler=self._tool_embed,
            )
        )
        self.register_tool(
            McpTool(
                name="decide",
                description="Evaluate a structured decision record with JSON Schema constraints.",
                input_schema=DECIDE_SCHEMA,
                handler=self._tool_decide,
            )
        )

    # ------------------------------------------------------------------ Built-in tool handlers

    def _tool_generate(
        self,
        *,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 0,
        seed: int | None = None,
        json_schema: dict[str, Any] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if self._generate_fn is not None:
            text = self._generate_fn(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                json_schema=json_schema,
            )
            return {"text": str(text)}
        if self._model is None:
            raise McpError(
                ERR_MODEL_NOT_LOADED,
                "No LLM model is loaded on this MCP server (start with --model PATH).",
                error_type="MODEL_NOT_LOADED",
                data={"tool": "generate"},
            )
        stream_fn: Any = getattr(self._model, "stream", None)
        if callable(stream_fn):
            chunks: list[str] = []
            stream_iter: Any = stream_fn(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                topp=top_p,
                top_k=top_k,
                seed=seed,
                json_schema=json_schema,
            )
            for chunk in stream_iter:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                chunks.append(str(chunk))
            return {"text": "".join(chunks)}
        text = self._model.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            topp=top_p,
            top_k=top_k,
            seed=seed,
            json_schema=json_schema,
        )
        return {"text": str(text)}

    def _tool_translate(
        self,
        *,
        text: str,
        beam_size: int = 1,
        max_length: int | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if self._translate_fn is not None:
            out = self._translate_fn(
                text=text,
                beam_size=beam_size,
                max_length=max_length,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return {"translation": str(out)}
        if self._translator is None:
            raise McpError(
                ERR_MODEL_NOT_LOADED,
                "No translation model is loaded on this MCP server (start with --translator-model PATH).",
                error_type="MODEL_NOT_LOADED",
                data={"tool": "translate"},
            )
        out = self._translator.translate(text, beam_size=beam_size, max_length=max_length)
        return {"translation": str(out)}

    def _tool_embed(
        self,
        *,
        text: str | None = None,
        texts: list[str] | None = None,
        dim: int = 256,
        normalize: bool = True,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if text is None and texts is None:
            raise McpError(
                ERR_TOOL_VALIDATION,
                "Either 'text' or 'texts' must be provided for embed.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "embed"},
            )
        batch = list(texts) if texts is not None else [str(text)]
        if self._embed_fn is not None:
            vectors = self._embed_fn(batch, dim=dim, normalize=normalize)
            return {"embeddings": vectors, "count": len(batch)}

        inner = getattr(self._model, "inner", self._model)
        tokenizer = getattr(self._model, "tokenizer", None)
        vectors_out: list[list[float]] = []
        for item in batch:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if (
                inner is not None
                and tokenizer is not None
                and hasattr(tokenizer, "encode")
                and (
                    hasattr(inner, "encode_hidden")
                    or hasattr(inner, "hidden_states")
                    or hasattr(inner, "embed_tokens")
                )
            ):
                ids = tokenizer.encode(item)
                vec = extract_model_embedding(inner, ids, normalize=normalize)
            else:
                vec = hash_embed(item, dim=dim)
            vectors_out.append([float(v) for v in vec.tolist()])

        return {
            "embeddings": vectors_out,
            "dim": len(vectors_out[0]) if vectors_out else dim,
            "count": len(vectors_out),
        }

    def _tool_decide(
        self,
        *,
        record: dict[str, Any],
        head_kind: str = "grammar",
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 64,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if self._decide_fn is not None:
            return dict(
                self._decide_fn(
                    record=record,
                    head_kind=head_kind,
                    json_schema=json_schema,
                    max_tokens=max_tokens,
                )
            )
        if self._model is None:
            raise McpError(
                ERR_MODEL_NOT_LOADED,
                "No LLM model is loaded on this MCP server (start with --model PATH).",
                error_type="MODEL_NOT_LOADED",
                data={"tool": "decide"},
            )
        inner = getattr(self._model, "inner", self._model)
        return dict(
            evaluate_decision(
                inner,
                record,
                head_kind=head_kind,
                enforce_schema=True,
                json_schema=json_schema,
                sampling=Sampling(temperature=0.0),
                max_tokens=max_tokens,
            )
        )

    # ------------------------------------------------------------------ JSON-RPC 2.0 dispatch

    def cancel_request(self, request_id: Any, reason: str | None = None) -> None:
        with self._lock:
            self._cancelled_ids[request_id] = reason or ""
            token = self._inflight.get(request_id)
            if token is not None:
                token.cancel(reason)

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single decoded JSON-RPC 2.0 request or notification.

        Returns a JSON-RPC response dict for requests (with `id`), or `None` for notifications.
        """
        if not isinstance(message, dict) or message.get("jsonrpc") != JSONRPC_VERSION:
            return self._error_response(
                message.get("id") if isinstance(message, dict) else None,
                McpError(ERR_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.", error_type="INVALID_REQUEST"),
            )

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return self._error_response(
                message.get("id"),
                McpError(ERR_INVALID_REQUEST, "Missing or invalid 'method' field.", error_type="INVALID_REQUEST"),
            )

        has_id = "id" in message
        req_id = message.get("id")
        params = message.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if not has_id:
                return None
            return self._error_response(
                req_id,
                McpError(ERR_INVALID_PARAMS, "'params' must be a JSON object.", error_type="INVALID_PARAMS"),
            )

        # Notifications (no id)
        if not has_id:
            self._handle_notification(method, params)
            return None

        # Pre-cancelled check
        with self._lock:
            if req_id in self._cancelled_ids:
                reason = self._cancelled_ids.pop(req_id)
                return self._error_response(req_id, McpCancelledError(req_id, reason or None))
            token = CancelToken(request_id=req_id)
            self._inflight[req_id] = token

        try:
            result = self._dispatch_request(method, params, token)
            token.raise_if_cancelled()
            return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}
        except McpError as exc:
            return self._error_response(req_id, exc)
        except Exception as exc:
            return self._error_response(
                req_id,
                McpError(
                    ERR_INTERNAL_ERROR,
                    f"Internal server error: {exc}",
                    error_type="INTERNAL_ERROR",
                    data={"exception": type(exc).__name__},
                ),
            )
        finally:
            with self._lock:
                self._inflight.pop(req_id, None)

    def _handle_notification(self, method: str, params: dict[str, Any]) -> None:
        if method == "notifications/initialized":
            self._initialized = True
        elif method == "notifications/cancelled":
            req_id = params.get("requestId")
            reason = params.get("reason")
            if req_id is not None:
                self.cancel_request(req_id, str(reason) if reason is not None else None)

    def _dispatch_request(self, method: str, params: dict[str, Any], token: CancelToken) -> dict[str, Any]:
        if method == "initialize":
            client_proto = params.get("protocolVersion")
            negotiated = str(client_proto) if isinstance(client_proto, str) and client_proto else self.protocol_version
            return {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
            }

        if method == "ping":
            return {}

        if method == "tools/list":
            return {"tools": self.list_tools()}

        if method == "tools/call":
            return self._handle_tools_call(params, token)

        raise McpError(
            ERR_METHOD_NOT_FOUND,
            f"Method not found: {method}",
            error_type="METHOD_NOT_FOUND",
            data={"method": method},
        )

    def _handle_tools_call(self, params: dict[str, Any], token: CancelToken) -> dict[str, Any]:
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise McpError(
                ERR_INVALID_PARAMS,
                "tools/call requires a non-empty string 'name'.",
                error_type="INVALID_PARAMS",
            )
        tool = self._tools.get(tool_name)
        if tool is None:
            raise McpError(
                ERR_TOOL_NOT_FOUND,
                f"Unknown tool: {tool_name}",
                error_type="TOOL_NOT_FOUND",
                data={"tool": tool_name},
            )

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise McpError(
                ERR_TOOL_VALIDATION,
                "Tool 'arguments' must be a JSON object.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": tool_name},
            )

        valid, errors = validate_json_value(arguments, tool.input_schema)
        if not valid:
            raise McpError(
                ERR_TOOL_VALIDATION,
                f"Invalid arguments for tool '{tool_name}': {'; '.join(errors)}",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": tool_name, "validation_errors": errors},
            )

        token.raise_if_cancelled()
        try:
            output = _call_with_optional_cancel(tool.handler, arguments, token)
        except McpError:
            raise
        except Exception as exc:
            raise McpError(
                ERR_TOOL_EXECUTION,
                f"Tool '{tool_name}' execution failed: {exc}",
                error_type="TOOL_EXECUTION_ERROR",
                data={"tool": tool_name, "exception": type(exc).__name__},
            ) from exc

        token.raise_if_cancelled()
        text_repr = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        response: dict[str, Any] = {
            "content": [{"type": "text", "text": text_repr}],
            "isError": False,
        }
        if isinstance(output, dict):
            response["structuredContent"] = output
        return response

    @staticmethod
    def _error_response(req_id: Any, err: McpError) -> dict[str, Any]:
        return {
            "jsonrpc": JSONRPC_VERSION,
            "id": req_id,
            "error": err.to_jsonrpc_error(),
        }

    # ------------------------------------------------------------------ stdio transport loop (T964.1.1)

    def serve_stdio(
        self,
        stdin: IO[str] | None = None,
        stdout: IO[str] | None = None,
    ) -> int:
        """Run the blocking JSON-RPC 2.0 stdio loop until EOF."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout

        while True:
            raw, framed = _read_stdio_message(in_stream)
            if raw is None:
                break
            if not raw.strip():
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                err_resp = self._error_response(
                    None,
                    McpError(
                        ERR_PARSE_ERROR,
                        f"JSON parse error: {exc.msg}",
                        error_type="PARSE_ERROR",
                        data={"pos": exc.pos},
                    ),
                )
                _write_stdio_message(out_stream, err_resp, framed=framed)
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                _write_stdio_message(out_stream, resp, framed=framed)
        return 0


def _read_stdio_message(stream: IO[str]) -> tuple[str | None, bool]:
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


def _write_stdio_message(stream: IO[str], payload: dict[str, Any], *, framed: bool = False) -> None:
    encoded = json.dumps(payload, ensure_ascii=False)
    if framed:
        byte_len = len(encoded.encode("utf-8"))
        stream.write(f"Content-Length: {byte_len}\r\n\r\n{encoded}")
    else:
        stream.write(encoded + "\n")
    stream.flush()
