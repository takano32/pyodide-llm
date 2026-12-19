"""engine/multitab.py (T943.1.1): Python canonical contract for multi-tab locks & tab sync events.

Defines the canonical lock naming scheme (opfs-write:<model_id>, opfs-gc, active-inference),
BroadcastChannel event schema, and a reference LockCoordinator for testing contention,
waiting, timeouts, and non-Web-Locks fallback semantics.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, cast

__all__ = [
    "ACTIVE_INFERENCE_LOCK",
    "BROADCAST_CHANNEL_NAME",
    "LOCK_PREFIX",
    "MAX_IDENTIFIER_LEN",
    "MAX_LOCK_ENTRIES",
    "MAX_PAYLOAD_DEPTH",
    "MAX_PAYLOAD_KEYS",
    "MAX_SEEN_EVENTS",
    "MAX_TRACKED_ENTRIES",
    "OPFS_GC_LOCK",
    "OPFS_WRITE_PREFIX",
    "TAB_EVENT_TYPES",
    "LockCoordinator",
    "LockLease",
    "LockTimeoutError",
    "TabProtocolStateMachine",
    "make_tab_event",
    "opfs_write_lock_name",
    "parse_lock_name",
    "validate_tab_event",
]

LOCK_PREFIX: str = "pyodide-llm:"
OPFS_WRITE_PREFIX: str = f"{LOCK_PREFIX}opfs-write:"
OPFS_GC_LOCK: str = f"{LOCK_PREFIX}opfs-gc"
ACTIVE_INFERENCE_LOCK: str = f"{LOCK_PREFIX}active-inference"

BROADCAST_CHANNEL_NAME: str = "pyodide-llm:tabs"

MAX_IDENTIFIER_LEN: int = 256
MAX_LOCK_ENTRIES: int = 1024
MAX_PAYLOAD_KEYS: int = 64
MAX_PAYLOAD_DEPTH: int = 8
MAX_SEEN_EVENTS: int = 10_000
MAX_TRACKED_ENTRIES: int = 4096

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

_SAFE_MODEL_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9._:/-]+")
_T = TypeVar("_T")


def _validate_non_empty_str(
    value: object,
    name: str,
    *,
    max_length: int = MAX_IDENTIFIER_LEN,
) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL bytes")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    if len(stripped) > max_length:
        raise ValueError(f"{name} exceeds maximum length of {max_length} characters")
    return stripped


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_timeout_sec(value: object, name: str = "timeout_sec") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return result


def _check_payload_value(value: object, *, depth: int, path: str, errors: list[str]) -> None:
    if depth > MAX_PAYLOAD_DEPTH:
        errors.append(f"Payload nesting depth exceeds {MAX_PAYLOAD_DEPTH} at {path}")
        return
    if value is None or isinstance(value, (bool, int, str)):
        if isinstance(value, str) and "\x00" in value:
            errors.append(f"Payload string at {path} must not contain NUL bytes")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            errors.append(f"Payload float at {path} must be finite, got {value!r}")
        return
    if isinstance(value, dict):
        value_dict = cast(dict[Any, Any], value)
        if len(value_dict) > MAX_PAYLOAD_KEYS:
            errors.append(f"Payload mapping at {path} exceeds {MAX_PAYLOAD_KEYS} keys")
            return
        for k, v in value_dict.items():
            if not isinstance(k, str) or not k:
                errors.append(f"Payload keys at {path} must be non-empty strings")
                return
            _check_payload_value(v, depth=depth + 1, path=f"{path}.{k}", errors=errors)
        return
    if isinstance(value, (list, tuple)):
        value_seq = cast(list[Any] | tuple[Any, ...], value)
        if len(value_seq) > MAX_PAYLOAD_KEYS:
            errors.append(f"Payload sequence at {path} exceeds {MAX_PAYLOAD_KEYS} items")
            return
        for idx, item in enumerate(value_seq):
            _check_payload_value(item, depth=depth + 1, path=f"{path}[{idx}]", errors=errors)
        return
    errors.append(f"Unsupported payload value type at {path}: {type(value).__name__}")


def opfs_write_lock_name(model_id: str) -> str:
    """Return canonical exclusive lock name for writing or deleting an OPFS model entry."""
    stripped = _validate_non_empty_str(model_id, "model_id")
    cleaned = _SAFE_MODEL_RE.sub("_", stripped)
    if not cleaned:
        raise ValueError("model_id must be a non-empty string")
    return f"{OPFS_WRITE_PREFIX}{cleaned}"


def parse_lock_name(lock_name: str) -> dict[str, str]:
    """Parse a canonical lock name into its kind and optional model_id."""
    if not isinstance(cast(object, lock_name), str):
        raise TypeError(f"lock_name must be a string, got {type(lock_name).__name__}")
    if "\x00" in lock_name:
        raise ValueError(f"Unknown or malformed lock name: {lock_name!r}")
    if lock_name == OPFS_GC_LOCK:
        return {"kind": "opfs-gc"}
    if lock_name == ACTIVE_INFERENCE_LOCK:
        return {"kind": "active-inference"}
    if lock_name.startswith(OPFS_WRITE_PREFIX):
        model_id = lock_name[len(OPFS_WRITE_PREFIX) :]
        if (
            model_id
            and len(model_id) <= MAX_IDENTIFIER_LEN
            and _SAFE_MODEL_RE.search(model_id) is None
        ):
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
    if not isinstance(cast(object, event_type), str):
        raise TypeError(f"event_type must be a string, got {type(event_type).__name__}")
    if event_type not in TAB_EVENT_TYPES:
        raise ValueError(f"Unsupported tab event type: {event_type!r}")
    clean_tab_id = _validate_non_empty_str(tab_id, "tab_id")

    ts = (
        int(time.time() * 1000)
        if timestamp_ms is None
        else _validate_non_negative_int(timestamp_ms, "timestamp_ms")
    )

    event: dict[str, Any] = {
        "type": event_type,
        "tabId": clean_tab_id,
        "ts": ts,
    }
    if model_id is not None:
        event["modelId"] = _validate_non_empty_str(model_id, "model_id")
    if target_tab_id is not None:
        event["targetTabId"] = _validate_non_empty_str(target_tab_id, "target_tab_id")
    if request_id is not None:
        event["requestId"] = _validate_non_empty_str(request_id, "request_id")
    if ok is not None:
        event["ok"] = _validate_bool(ok, "ok")
    if payload is not None:
        if not isinstance(cast(object, payload), dict):
            raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
        payload_errors: list[str] = []
        _check_payload_value(payload, depth=0, path="payload", errors=payload_errors)
        if payload_errors:
            raise ValueError("; ".join(payload_errors))
        if payload:
            event["payload"] = dict(payload)
    return event


def validate_tab_event(event: Any) -> tuple[bool, list[str]]:
    """Validate a decoded BroadcastChannel event against the canonical contract."""
    errors: list[str] = []
    if not isinstance(event, dict):
        return False, ["Event must be a JSON object"]
    ev = cast(dict[str, Any], event)

    ev_type = ev.get("type")
    if not isinstance(ev_type, str) or ev_type not in TAB_EVENT_TYPES:
        errors.append(f"Invalid event type: {ev_type!r}")

    tab_id = ev.get("tabId")
    if (
        not isinstance(tab_id, str)
        or "\x00" in tab_id
        or not tab_id.strip()
        or len(tab_id.strip()) > MAX_IDENTIFIER_LEN
    ):
        errors.append("Missing non-empty string 'tabId'")

    ts = ev.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
        errors.append("Missing non-negative integer 'ts'")

    if ev_type in ("model-saved", "model-deleted", "inference-active", "inference-idle"):
        mid = ev.get("modelId")
        if (
            not isinstance(mid, str)
            or "\x00" in mid
            or not mid.strip()
            or len(mid.strip()) > MAX_IDENTIFIER_LEN
        ):
            errors.append(f"Event {ev_type!r} requires non-empty string 'modelId'")
    elif "modelId" in ev and ev["modelId"] is not None:
        mid = ev["modelId"]
        if (
            not isinstance(mid, str)
            or "\x00" in mid
            or not mid.strip()
            or len(mid.strip()) > MAX_IDENTIFIER_LEN
        ):
            errors.append("Optional 'modelId' must be a non-empty string")

    if ev_type in ("unload-request", "unload-ack"):
        req_id = ev.get("requestId")
        if (
            not isinstance(req_id, str)
            or "\x00" in req_id
            or not req_id.strip()
            or len(req_id.strip()) > MAX_IDENTIFIER_LEN
        ):
            errors.append(f"Event {ev_type!r} requires non-empty string 'requestId'")
    elif "requestId" in ev and ev["requestId"] is not None:
        req_id = ev["requestId"]
        if (
            not isinstance(req_id, str)
            or "\x00" in req_id
            or not req_id.strip()
            or len(req_id.strip()) > MAX_IDENTIFIER_LEN
        ):
            errors.append("Optional 'requestId' must be a non-empty string")

    if "targetTabId" in ev and ev["targetTabId"] is not None:
        target_id = ev["targetTabId"]
        if (
            not isinstance(target_id, str)
            or "\x00" in target_id
            or not target_id.strip()
            or len(target_id.strip()) > MAX_IDENTIFIER_LEN
        ):
            errors.append("Optional 'targetTabId' must be a non-empty string")

    if "ok" in ev and ev["ok"] is not None and not isinstance(ev["ok"], bool):
        errors.append("Optional 'ok' must be a boolean")

    if "payload" in ev and ev["payload"] is not None:
        payload = ev["payload"]
        if not isinstance(payload, dict):
            errors.append("Optional 'payload' must be a JSON object")
        else:
            _check_payload_value(cast(dict[str, Any], payload), depth=0, path="payload", errors=errors)

    return len(errors) == 0, errors


@dataclass
class LockLease:
    """Active exclusive lock lease held in LockCoordinator."""

    name: str
    owner: str
    acquired_at: float

    def __post_init__(self) -> None:
        parse_lock_name(self.name)
        self.owner = _validate_non_empty_str(self.owner, "owner")
        raw_acq = cast(object, self.acquired_at)
        if isinstance(raw_acq, bool) or not isinstance(raw_acq, (int, float)):
            raise TypeError(
                f"acquired_at must be a finite number, got {type(self.acquired_at).__name__}"
            )
        acquired = float(self.acquired_at)
        if not math.isfinite(acquired) or acquired < 0.0:
            raise ValueError(f"acquired_at must be finite and >= 0, got {self.acquired_at!r}")
        self.acquired_at = acquired


class LockTimeoutError(TimeoutError):
    """Raised when an exclusive lock cannot be acquired within timeout_sec."""


class LockCoordinator:
    """Reference exclusive lock coordinator with timeout & contention semantics."""

    def __init__(self, *, max_locks: int = MAX_LOCK_ENTRIES) -> None:
        self._max_locks: int = _validate_positive_int(max_locks, "max_locks")
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._leases: dict[str, LockLease] = {}

    @property
    def lock_count(self) -> int:
        with self._guard:
            return len(self._locks)

    def _get_lock(self, name: str) -> threading.Lock:
        with self._guard:
            lk = self._locks.get(name)
            if lk is None:
                if len(self._locks) >= self._max_locks:
                    idle_names = [
                        k
                        for k, lock_obj in self._locks.items()
                        if k not in self._leases and not lock_obj.locked()
                    ]
                    for idle_name in idle_names:
                        del self._locks[idle_name]
                if len(self._locks) >= self._max_locks:
                    raise RuntimeError(
                        f"LockCoordinator reached max_locks capacity ({self._max_locks})"
                    )
                lk = threading.Lock()
                self._locks[name] = lk
            return lk

    def active_owner(self, name: str) -> str | None:
        if not isinstance(cast(object, name), str):
            raise TypeError(f"name must be a string, got {type(name).__name__}")
        with self._guard:
            lease = self._leases.get(name)
            return lease.owner if lease is not None else None

    def run_exclusive(
        self,
        name: str,
        owner: str,
        fn: Callable[[], _T],
        *,
        timeout_sec: float = 5.0,
    ) -> _T:
        """Acquire exclusive lock for `name`, run `fn`, and release cleanly."""
        parse_lock_name(name)
        clean_owner = _validate_non_empty_str(owner, "owner")
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}")
        timeout = _validate_timeout_sec(timeout_sec, "timeout_sec")

        lk = self._get_lock(name)
        acquired = lk.acquire(timeout=max(0.001, timeout))
        if not acquired:
            raise LockTimeoutError(
                f"Timed out waiting for lock {name!r} after {timeout:.3f}s"
            )
        try:
            with self._guard:
                self._leases[name] = LockLease(
                    name=name, owner=clean_owner, acquired_at=time.monotonic()
                )
            return fn()
        finally:
            with self._guard:
                self._leases.pop(name, None)
            lk.release()


class TabProtocolStateMachine:
    """T1312: Idempotent, out-of-order-resilient multi-tab arbitration state machine."""

    def __init__(
        self,
        self_tab_id: str,
        *,
        max_seen_events: int = MAX_SEEN_EVENTS,
        max_tracked_entries: int = MAX_TRACKED_ENTRIES,
    ) -> None:
        self.self_tab_id: str = _validate_non_empty_str(self_tab_id, "self_tab_id")
        self._max_seen_events: int = _validate_positive_int(max_seen_events, "max_seen_events")
        self._max_tracked_entries: int = _validate_positive_int(
            max_tracked_entries, "max_tracked_entries"
        )
        self._guard = threading.Lock()
        self._seen_events: OrderedDict[tuple[str, str, int, str], None] = OrderedDict()
        self._tab_lease_ts: OrderedDict[str, int] = OrderedDict()
        self._active_leases: dict[str, dict[str, Any]] = {}
        self._model_ts: OrderedDict[str, int] = OrderedDict()
        self._saved_models: set[str] = set()
        self._pending_unloads: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._settled_unloads: OrderedDict[str, bool] = OrderedDict()

    @property
    def active_leases(self) -> dict[str, dict[str, Any]]:
        with self._guard:
            return {k: dict(v) for k, v in self._active_leases.items()}

    @property
    def saved_models(self) -> frozenset[str]:
        with self._guard:
            return frozenset(self._saved_models)

    @property
    def pending_unloads(self) -> dict[str, dict[str, Any]]:
        with self._guard:
            return {k: dict(v) for k, v in self._pending_unloads.items()}

    def _record_seen(self, dedupe_key: tuple[str, str, int, str]) -> bool:
        if dedupe_key in self._seen_events:
            return False
        if len(self._seen_events) >= self._max_seen_events:
            self._seen_events.popitem(last=False)
        self._seen_events[dedupe_key] = None
        return True

    def _set_bounded(self, mapping: OrderedDict[str, Any], key: str, value: Any) -> str | None:
        evicted: str | None = None
        if key in mapping:
            mapping.move_to_end(key)
        elif len(mapping) >= self._max_tracked_entries:
            evicted, _ = mapping.popitem(last=False)
        mapping[key] = value
        return evicted

    def apply_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Apply a BroadcastChannel event idempotently, guarding against duplicates and reordering."""
        ok, errors = validate_tab_event(event)
        if not ok:
            return {"applied": False, "reason": "invalid", "errors": errors}

        ev_type = str(event["type"])
        tab_id = str(event["tabId"]).strip()
        ts = int(event["ts"])
        req_id = str(event.get("requestId") or "").strip()

        dedupe_key = (ev_type, tab_id, ts, req_id)
        with self._guard:
            if not self._record_seen(dedupe_key):
                return {"applied": False, "reason": "duplicate"}

            if tab_id == self.self_tab_id and ev_type != "unload-request":
                return {"applied": False, "reason": "self_event"}

            if ev_type in ("inference-active", "inference-idle"):
                prev_ts = self._tab_lease_ts.get(tab_id, -1)
                if ts < prev_ts:
                    return {"applied": False, "reason": "stale_order"}
                evicted_tab = self._set_bounded(self._tab_lease_ts, tab_id, ts)
                if evicted_tab is not None:
                    self._active_leases.pop(evicted_tab, None)
                if ev_type == "inference-active":
                    self._active_leases[tab_id] = {
                        "tabId": tab_id,
                        "modelId": str(event["modelId"]).strip(),
                        "ts": ts,
                    }
                else:
                    self._active_leases.pop(tab_id, None)
                return {"applied": True, "reason": "ok"}

            if ev_type in ("model-saved", "model-deleted"):
                model_id = str(event["modelId"]).strip()
                prev_ts = self._model_ts.get(model_id, -1)
                if ts < prev_ts:
                    return {"applied": False, "reason": "stale_order"}
                evicted_model = self._set_bounded(self._model_ts, model_id, ts)
                if evicted_model is not None:
                    self._saved_models.discard(evicted_model)
                if ev_type == "model-saved":
                    self._saved_models.add(model_id)
                else:
                    self._saved_models.discard(model_id)
                return {"applied": True, "reason": "ok"}

            if ev_type == "unload-request":
                if req_id in self._pending_unloads or req_id in self._settled_unloads:
                    return {"applied": False, "reason": "duplicate_request"}
                self._set_bounded(
                    self._pending_unloads,
                    req_id,
                    {
                        "fromTabId": tab_id,
                        "targetTabId": str(event.get("targetTabId") or "").strip(),
                        "ts": ts,
                    },
                )
                return {"applied": True, "reason": "ok"}

            if ev_type == "unload-ack":
                if req_id in self._settled_unloads:
                    return {"applied": False, "reason": "already_settled"}
                pending = self._pending_unloads.pop(req_id, None)
                if pending is None:
                    return {"applied": False, "reason": "unknown_request"}
                ack_ok = bool(event.get("ok", False))
                self._set_bounded(self._settled_unloads, req_id, ack_ok)
                if ack_ok:
                    prev_ts = self._tab_lease_ts.get(tab_id, -1)
                    if ts >= prev_ts:
                        evicted_tab = self._set_bounded(self._tab_lease_ts, tab_id, ts)
                        if evicted_tab is not None:
                            self._active_leases.pop(evicted_tab, None)
                        self._active_leases.pop(tab_id, None)
                return {"applied": True, "reason": "ok", "ok": ack_ok}

            return {"applied": True, "reason": "ok"}
