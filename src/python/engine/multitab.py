"""engine/multitab.py (T943.1.1): Python canonical contract for multi-tab locks & tab sync events.

Defines the canonical lock naming scheme (opfs-write:<model_id>, opfs-gc, active-inference),
BroadcastChannel event schema, and a reference LockCoordinator for testing contention,
waiting, timeouts, and non-Web-Locks fallback semantics.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

LOCK_PREFIX = "pyodide-llm:"
OPFS_WRITE_PREFIX = f"{LOCK_PREFIX}opfs-write:"
OPFS_GC_LOCK = f"{LOCK_PREFIX}opfs-gc"
ACTIVE_INFERENCE_LOCK = f"{LOCK_PREFIX}active-inference"

BROADCAST_CHANNEL_NAME = "pyodide-llm:tabs"

TAB_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "model-saved",
        "model-deleted",
        "history-updated",
        "inference-active",
        "inference-idle",
        "unload-request",
        "unload-ack",
    }
)

_SAFE_MODEL_RE = re.compile(r"[^A-Za-z0-9._:/-]+")


def opfs_write_lock_name(model_id: str) -> str:
    """Return canonical exclusive lock name for writing or deleting an OPFS model entry."""
    cleaned = _SAFE_MODEL_RE.sub("_", model_id.strip())
    if not cleaned:
        raise ValueError("model_id must be a non-empty string")
    return f"{OPFS_WRITE_PREFIX}{cleaned}"


def parse_lock_name(lock_name: str) -> dict[str, str]:
    """Parse a canonical lock name into its kind and optional model_id."""
    if lock_name == OPFS_GC_LOCK:
        return {"kind": "opfs-gc"}
    if lock_name == ACTIVE_INFERENCE_LOCK:
        return {"kind": "active-inference"}
    if lock_name.startswith(OPFS_WRITE_PREFIX):
        model_id = lock_name[len(OPFS_WRITE_PREFIX) :]
        if model_id:
            return {"kind": "opfs-write", "model_id": model_id}
    raise ValueError(f"Unknown or malformed lock name: {lock_name!r}")


def make_tab_event(
    event_type: str,
    *,
    tab_id: str,
    model_id: str | None = None,
    target_tab_id: str | None = None,
    request_id: str | None = None,
    ok: bool | None = None,
    payload: dict[str, Any] | None = None,
    timestamp_ms: int | None = None,
) -> dict[str, Any]:
    """Construct a canonical BroadcastChannel event message."""
    if event_type not in TAB_EVENT_TYPES:
        raise ValueError(f"Unsupported tab event type: {event_type!r}")
    if not tab_id.strip():
        raise ValueError("tab_id must be non-empty")

    event: dict[str, Any] = {
        "type": event_type,
        "tabId": tab_id.strip(),
        "ts": int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms),
    }
    if model_id is not None:
        event["modelId"] = model_id
    if target_tab_id is not None:
        event["targetTabId"] = target_tab_id
    if request_id is not None:
        event["requestId"] = request_id
    if ok is not None:
        event["ok"] = bool(ok)
    if payload:
        event["payload"] = dict(payload)
    return event


def validate_tab_event(event: Any) -> tuple[bool, list[str]]:
    """Validate a decoded BroadcastChannel event against the canonical contract."""
    errors: list[str] = []
    if not isinstance(event, dict):
        return False, ["Event must be a JSON object"]

    ev_type = event.get("type")
    if not isinstance(ev_type, str) or ev_type not in TAB_EVENT_TYPES:
        errors.append(f"Invalid event type: {ev_type!r}")

    tab_id = event.get("tabId")
    if not isinstance(tab_id, str) or not tab_id.strip():
        errors.append("Missing non-empty string 'tabId'")

    ts = event.get("ts")
    if not isinstance(ts, int) or ts < 0:
        errors.append("Missing non-negative integer 'ts'")

    if ev_type in ("model-saved", "model-deleted", "inference-active", "inference-idle"):
        mid = event.get("modelId")
        if not isinstance(mid, str) or not mid.strip():
            errors.append(f"Event {ev_type!r} requires non-empty string 'modelId'")

    if ev_type in ("unload-request", "unload-ack"):
        req_id = event.get("requestId")
        if not isinstance(req_id, str) or not req_id.strip():
            errors.append(f"Event {ev_type!r} requires non-empty string 'requestId'")

    return len(errors) == 0, errors


@dataclass
class LockLease:
    """Active exclusive lock lease held in LockCoordinator."""

    name: str
    owner: str
    acquired_at: float


class LockTimeoutError(TimeoutError):
    """Raised when an exclusive lock cannot be acquired within timeout_sec."""


class LockCoordinator:
    """Reference exclusive lock coordinator with timeout & contention semantics."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._leases: dict[str, LockLease] = {}

    def _get_lock(self, name: str) -> threading.Lock:
        with self._guard:
            lk = self._locks.get(name)
            if lk is None:
                lk = threading.Lock()
                self._locks[name] = lk
            return lk

    def active_owner(self, name: str) -> str | None:
        with self._guard:
            lease = self._leases.get(name)
            return lease.owner if lease is not None else None

    def run_exclusive(
        self,
        name: str,
        owner: str,
        fn: Callable[[], Any],
        *,
        timeout_sec: float = 5.0,
    ) -> Any:
        """Acquire exclusive lock for `name`, run `fn`, and release cleanly."""
        parse_lock_name(name)
        lk = self._get_lock(name)
        acquired = lk.acquire(timeout=max(0.001, timeout_sec))
        if not acquired:
            raise LockTimeoutError(
                f"Timed out waiting for lock {name!r} after {timeout_sec:.3f}s"
            )
        try:
            with self._guard:
                self._leases[name] = LockLease(
                    name=name, owner=owner, acquired_at=time.monotonic()
                )
            return fn()
        finally:
            with self._guard:
                self._leases.pop(name, None)
            lk.release()
