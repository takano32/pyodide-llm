"""T971.3: Canonical Python RPC controller for src/runtime/worker.ts.

Routes incoming ToWorker messages, validates command shapes, enforces
load/generation epoch guards, and emits structured FromWorker response plans.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from engine.worker_state import LoadLifecycle

ALLOWED_COMMANDS = frozenset({
    "load",
    "generate",
    "stop",
    "reset",
    "threads",
    "switches",
    "benchmark",
})


@dataclass
class WorkerRpcController:
    """Deterministic Worker RPC dispatcher backed by LoadLifecycle."""

    lifecycle: LoadLifecycle = field(default_factory=LoadLifecycle)
    handlers: dict[str, Callable[[Mapping[str, Any], int], dict[str, Any]]] = field(default_factory=dict)

    def register(self, command: str, handler: Callable[[Mapping[str, Any], int], dict[str, Any]]) -> None:
        if command not in ALLOWED_COMMANDS:
            raise ValueError(f"Unsupported worker RPC command: {command}")
        self.handlers[command] = handler

    def dispatch(self, message: Mapping[str, Any]) -> dict[str, Any]:
        cmd = message.get("type")
        if not isinstance(cmd, str) or cmd not in ALLOWED_COMMANDS:
            return {"type": "error", "message": f"unknown worker command: {cmd!r}"}

        if cmd == "stop":
            epoch = self.lifecycle.cancel()
            return {"type": "stopped", "epoch": epoch}

        if cmd == "load":
            model = message.get("model")
            model_id = str(model.get("id", "unknown")) if isinstance(model, Mapping) else "unknown"
            epoch = self.lifecycle.begin_load(model_id)
            handler = self.handlers.get("load")
            if handler is None:
                return {"type": "status", "load": epoch, "text": f"queued load {model_id}"}
            return handler(message, epoch)

        if cmd == "generate":
            if self.lifecycle.state != "ready":
                return {"type": "error", "message": f"cannot generate in state {self.lifecycle.state}"}
            epoch = self.lifecycle.epoch
            self.lifecycle.mark_generating(epoch)
            handler = self.handlers.get("generate")
            if handler is None:
                self.lifecycle.finish_generating(epoch)
                return {"type": "done", "epoch": epoch}
            try:
                return handler(message, epoch)
            finally:
                self.lifecycle.finish_generating(epoch)

        handler = self.handlers.get(cmd)
        if handler is None:
            return {"type": "ack", "command": cmd, "epoch": self.lifecycle.epoch}
        return handler(message, self.lifecycle.epoch)
