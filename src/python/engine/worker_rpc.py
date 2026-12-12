"""T971.3, T1685: Canonical Python RPC controller for src/runtime/worker.ts.

Routes incoming ToWorker messages, validates command shapes, enforces
load/generation epoch guards, and emits structured FromWorker response plans.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from engine.worker_state import LoadLifecycle

ALLOWED_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "load",
        "generate",
        "stop",
        "reset",
        "threads",
        "switches",
        "benchmark",
    }
)
MAX_MODEL_ID_LEN: Final[int] = 256
MAX_MESSAGE_KEYS: Final[int] = 128
MAX_ERROR_TEXT_LEN: Final[int] = 256
MAX_THREADS: Final[int] = 1024

RpcResponse = dict[str, Any]
RpcHandler = Callable[[Mapping[str, Any], int], RpcResponse]

__all__: Final[tuple[str, ...]] = (
    "ALLOWED_COMMANDS",
    "MAX_ERROR_TEXT_LEN",
    "MAX_MESSAGE_KEYS",
    "MAX_MODEL_ID_LEN",
    "MAX_THREADS",
    "RpcHandler",
    "RpcResponse",
    "WorkerRpcController",
)


def _error_response(message: str) -> RpcResponse:
    return {"type": "error", "message": message[:MAX_ERROR_TEXT_LEN]}


def _sanitize_model_id(model: object) -> str:
    if not isinstance(model, Mapping):
        return "unknown"
    raw_id = model.get("id")
    if raw_id is None or isinstance(raw_id, bool):
        return "unknown"
    text = str(raw_id).replace("\x00", "").strip()
    if not text:
        return "unknown"
    return text[:MAX_MODEL_ID_LEN]


def _validate_optional_generate_params(message: Mapping[str, Any]) -> str | None:
    if "max_tokens" in message and message["max_tokens"] is not None:
        raw_max = message["max_tokens"]
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 0:
            return f"invalid max_tokens: {raw_max!r}"
    if "temperature" in message and message["temperature"] is not None:
        raw_temp = message["temperature"]
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            return f"invalid temperature: {raw_temp!r}"
        temp = float(raw_temp)
        if not math.isfinite(temp) or temp < 0.0:
            return f"invalid temperature: {raw_temp!r}"
    if "top_p" in message and message["top_p"] is not None:
        raw_top_p = message["top_p"]
        if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
            return f"invalid top_p: {raw_top_p!r}"
        top_p = float(raw_top_p)
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            return f"invalid top_p: {raw_top_p!r}"
    return None


def _validate_optional_threads_param(message: Mapping[str, Any]) -> str | None:
    if "threads" in message and message["threads"] is not None:
        raw_threads = message["threads"]
        if isinstance(raw_threads, bool) or not isinstance(raw_threads, int) or raw_threads < 1 or raw_threads > MAX_THREADS:
            return f"invalid threads count: {raw_threads!r}"
    return None


def _validate_handler_response(response: object, command: str) -> RpcResponse:
    if not isinstance(response, dict):
        raise TypeError(f"worker RPC handler for {command!r} must return dict, got {type(response).__name__}")
    return response


@dataclass
class WorkerRpcController:
    """Deterministic Worker RPC dispatcher backed by LoadLifecycle."""

    lifecycle: LoadLifecycle = field(default_factory=LoadLifecycle)
    handlers: dict[str, RpcHandler] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.lifecycle, LoadLifecycle):
            raise TypeError(f"lifecycle must be LoadLifecycle, got {type(self.lifecycle).__name__}")
        if not isinstance(self.handlers, dict):
            raise TypeError(f"handlers must be dict, got {type(self.handlers).__name__}")
        for cmd, handler in self.handlers.items():
            if not isinstance(cmd, str) or cmd not in ALLOWED_COMMANDS:
                raise ValueError(f"Unsupported worker RPC command: {cmd!r}")
            if not callable(handler):
                raise TypeError(f"worker RPC handler for {cmd!r} must be callable")

    def register(self, command: str, handler: RpcHandler) -> None:
        if not isinstance(command, str):
            raise TypeError(f"worker RPC command must be str, got {type(command).__name__}")
        if command not in ALLOWED_COMMANDS:
            raise ValueError(f"Unsupported worker RPC command: {command}")
        if not callable(handler):
            raise TypeError(f"worker RPC handler for {command!r} must be callable")
        self.handlers[command] = handler

    def dispatch(self, message: Mapping[str, Any]) -> RpcResponse:
        if not isinstance(message, Mapping):
            return _error_response(f"invalid worker message: expected mapping, got {type(message).__name__}")
        if len(message) > MAX_MESSAGE_KEYS:
            return _error_response(f"worker message exceeds MAX_MESSAGE_KEYS ({MAX_MESSAGE_KEYS})")

        cmd = message.get("type")
        if not isinstance(cmd, str) or cmd not in ALLOWED_COMMANDS:
            snippet = str(cmd)[:MAX_ERROR_TEXT_LEN]
            return _error_response(f"unknown worker command: {snippet!r}")

        if cmd == "stop":
            epoch = self.lifecycle.cancel()
            return {"type": "stopped", "epoch": epoch}

        if cmd == "load":
            model_id = _sanitize_model_id(message.get("model"))
            epoch = self.lifecycle.begin_load(model_id)
            handler = self.handlers.get("load")
            if handler is None:
                return {"type": "status", "load": epoch, "text": f"queued load {model_id}"}
            return _validate_handler_response(handler(message, epoch), cmd)

        if cmd == "generate":
            if self.lifecycle.state != "ready":
                return _error_response(f"cannot generate in state {self.lifecycle.state}")
            param_err = _validate_optional_generate_params(message)
            if param_err is not None:
                return _error_response(param_err)
            epoch = self.lifecycle.epoch
            self.lifecycle.mark_generating(epoch)
            handler = self.handlers.get("generate")
            if handler is None:
                self.lifecycle.finish_generating(epoch)
                return {"type": "done", "epoch": epoch}
            try:
                return _validate_handler_response(handler(message, epoch), cmd)
            finally:
                self.lifecycle.finish_generating(epoch)

        if cmd == "threads":
            threads_err = _validate_optional_threads_param(message)
            if threads_err is not None:
                return _error_response(threads_err)

        handler = self.handlers.get(cmd)
        if handler is None:
            return {"type": "ack", "command": cmd, "epoch": self.lifecycle.epoch}
        return _validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
