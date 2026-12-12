"""Resilience and boundary unit tests for src/python/engine/multitab.py (T1653)."""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.multitab import (
    ACTIVE_INFERENCE_LOCK,
    MAX_IDENTIFIER_LEN,
    MAX_PAYLOAD_DEPTH,
    MAX_PAYLOAD_KEYS,
    OPFS_GC_LOCK,
    OPFS_WRITE_PREFIX,
    LockCoordinator,
    LockLease,
    LockTimeoutError,
    TabProtocolStateMachine,
    make_tab_event,
    opfs_write_lock_name,
    parse_lock_name,
    validate_tab_event,
)


def test_lock_name_validation_and_malformed_inputs() -> None:
    lock = opfs_write_lock_name("  org/model-v1.0:q4  ")
    assert lock == f"{OPFS_WRITE_PREFIX}org/model-v1.0:q4"
    assert parse_lock_name(lock) == {"kind": "opfs-write", "model_id": "org/model-v1.0:q4"}
    assert parse_lock_name(OPFS_GC_LOCK) == {"kind": "opfs-gc"}
    assert parse_lock_name(ACTIVE_INFERENCE_LOCK) == {"kind": "active-inference"}

    for bad_type in (None, 123, ["m1"], True):
        with pytest.raises(TypeError):
            opfs_write_lock_name(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            parse_lock_name(bad_type)  # type: ignore[arg-type]

    for bad_id in ("", "   ", "bad\x00id", "a" * (MAX_IDENTIFIER_LEN + 1)):
        with pytest.raises(ValueError):
            opfs_write_lock_name(bad_id)

    for bad_lock in (
        "",
        OPFS_WRITE_PREFIX,
        f"{OPFS_WRITE_PREFIX}   ",
        f"{OPFS_WRITE_PREFIX}model with space",
        f"{OPFS_WRITE_PREFIX}model\nnewline",
        f"{OPFS_WRITE_PREFIX}model\x00nul",
        f"{OPFS_WRITE_PREFIX}{'x' * (MAX_IDENTIFIER_LEN + 1)}",
        f" {OPFS_GC_LOCK} ",
    ):
        with pytest.raises(ValueError):
            parse_lock_name(bad_lock)


def test_make_tab_event_guards_and_payload_boundaries() -> None:
    ev = make_tab_event(
        "history-updated",
        tab_id=" tab-1 ",
        payload={"count": 3, "nested": {"ratio": 0.5, "tags": ["a", "b"]}},
        timestamp_ms=0,
    )
    assert ev["tabId"] == "tab-1"
    assert ev["ts"] == 0
    assert validate_tab_event(ev) == (True, [])

    # Empty dict payload is accepted and omitted (backward-compatible)
    ev_empty_payload = make_tab_event("history-updated", tab_id="tab-1", payload={}, timestamp_ms=10)
    assert "payload" not in ev_empty_payload

    with pytest.raises(TypeError):
        make_tab_event(123, tab_id="tab-1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_tab_event("not-a-real-event", tab_id="tab-1")
    with pytest.raises(TypeError):
        make_tab_event("history-updated", tab_id=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_tab_event("history-updated", tab_id="tab\x001")
    with pytest.raises(ValueError):
        make_tab_event("history-updated", tab_id="t" * (MAX_IDENTIFIER_LEN + 1))

    # Timestamp guards: bool, float, negative
    for bad_ts in (True, False, 1.5, "100"):
        with pytest.raises(TypeError):
            make_tab_event("history-updated", tab_id="tab-1", timestamp_ms=bad_ts)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        make_tab_event("history-updated", tab_id="tab-1", timestamp_ms=-1)

    # Strict bool guard on `ok`
    for bad_ok in ("false", 1, 0):
        with pytest.raises(TypeError):
            make_tab_event("unload-ack", tab_id="tab-1", request_id="r1", ok=bad_ok)  # type: ignore[arg-type]

    # Optional string field guards
    with pytest.raises(ValueError):
        make_tab_event("model-saved", tab_id="tab-1", model_id="   ")
    with pytest.raises(ValueError):
        make_tab_event("unload-request", tab_id="tab-1", request_id="req\x001")
    with pytest.raises(TypeError):
        make_tab_event("unload-request", tab_id="tab-1", target_tab_id=42)  # type: ignore[arg-type]

    # Payload guards: non-dict, NaN/Inf, NUL, too many keys, too deep, unsupported type
    with pytest.raises(TypeError):
        make_tab_event("history-updated", tab_id="tab-1", payload=["bad"])  # type: ignore[arg-type]
    for non_finite in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            make_tab_event("history-updated", tab_id="tab-1", payload={"score": non_finite})
    with pytest.raises(ValueError, match="NUL"):
        make_tab_event("history-updated", tab_id="tab-1", payload={"msg": "a\x00b"})
    with pytest.raises(ValueError, match="keys"):
        make_tab_event(
            "history-updated",
            tab_id="tab-1",
            payload={f"k{i}": i for i in range(MAX_PAYLOAD_KEYS + 1)},
        )
    deep: dict[str, object] = {"leaf": 1}
    for _ in range(MAX_PAYLOAD_DEPTH + 1):
        deep = {"next": deep}
    with pytest.raises(ValueError, match="depth"):
        make_tab_event("history-updated", tab_id="tab-1", payload=deep)
    with pytest.raises(ValueError, match="Unsupported payload"):
        make_tab_event("history-updated", tab_id="tab-1", payload={"obj": object()})


def test_validate_tab_event_catches_corrupted_fields() -> None:
    for non_dict in (None, [], "json", 42):
        ok, errs = validate_tab_event(non_dict)
        assert ok is False
        assert errs == ["Event must be a JSON object"]

    # Boolean ts must NOT sneak past isinstance(ts, int)
    ok_bool_ts, errs_bool_ts = validate_tab_event({"type": "history-updated", "tabId": "t1", "ts": True})
    assert ok_bool_ts is False
    assert any("'ts'" in e for e in errs_bool_ts)

    # Non-boolean ok and NaN payload
    ok_bad_opt, errs_bad_opt = validate_tab_event(
        {
            "type": "unload-ack",
            "tabId": "t1",
            "ts": 100,
            "requestId": "req-1",
            "ok": "true",
            "targetTabId": "   ",
            "payload": {"v": float("nan")},
        }
    )
    assert ok_bad_opt is False
    assert any("'ok'" in e for e in errs_bad_opt)
    assert any("'targetTabId'" in e for e in errs_bad_opt)
    assert any("finite" in e for e in errs_bad_opt)

    # Non-dict payload
    ok_bad_payload, errs_bad_payload = validate_tab_event(
        {"type": "history-updated", "tabId": "t1", "ts": 10, "payload": "not-a-dict"}
    )
    assert ok_bad_payload is False
    assert any("'payload'" in e for e in errs_bad_payload)


def test_lock_lease_and_coordinator_guards_and_capacity() -> None:
    lease = LockLease(name=OPFS_GC_LOCK, owner=" tab-a ", acquired_at=12.5)
    assert lease.owner == "tab-a"
    assert lease.acquired_at == 12.5

    with pytest.raises(ValueError):
        LockLease(name="invalid-lock", owner="tab-a", acquired_at=1.0)
    with pytest.raises(ValueError):
        LockLease(name=OPFS_GC_LOCK, owner="   ", acquired_at=1.0)
    for bad_acq in (True, "1.0"):
        with pytest.raises(TypeError):
            LockLease(name=OPFS_GC_LOCK, owner="tab-a", acquired_at=bad_acq)  # type: ignore[arg-type]
    for bad_acq_val in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            LockLease(name=OPFS_GC_LOCK, owner="tab-a", acquired_at=bad_acq_val)

    # LockCoordinator constructor & argument guards
    for bad_max in (True, "2", 2.5):
        with pytest.raises(TypeError):
            LockCoordinator(max_locks=bad_max)  # type: ignore[arg-type]
    for bad_max_val in (0, -5):
        with pytest.raises(ValueError):
            LockCoordinator(max_locks=bad_max_val)

    coord = LockCoordinator(max_locks=2)
    with pytest.raises(TypeError):
        coord.active_owner(123)  # type: ignore[arg-type]
    assert coord.active_owner(OPFS_GC_LOCK) is None

    with pytest.raises(ValueError):
        coord.run_exclusive(OPFS_GC_LOCK, "   ", lambda: 1)
    with pytest.raises(TypeError):
        coord.run_exclusive(OPFS_GC_LOCK, "tab-a", "not-callable")  # type: ignore[arg-type]
    for bad_timeout in (True, "1.0"):
        with pytest.raises(TypeError):
            coord.run_exclusive(OPFS_GC_LOCK, "tab-a", lambda: 1, timeout_sec=bad_timeout)  # type: ignore[arg-type]
    for bad_timeout_val in (0.0, -1.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            coord.run_exclusive(OPFS_GC_LOCK, "tab-a", lambda: 1, timeout_sec=bad_timeout_val)

    # Idle locks are pruned so sequential unique lock names do not exhaust max_locks=2
    for i in range(6):
        lock_name = opfs_write_lock_name(f"model-{i}")
        assert coord.run_exclusive(lock_name, "tab-a", lambda i=i: i, timeout_sec=0.5) == i
    assert coord.lock_count <= 2

    # When max_locks=2 locks are simultaneously held, acquiring a 3rd distinct lock raises RuntimeError
    entered_1 = threading.Event()
    entered_2 = threading.Event()
    release = threading.Event()

    def hold(lock_name: str, entered: threading.Event) -> None:
        def work() -> None:
            entered.set()
            release.wait(timeout=2.0)

        coord.run_exclusive(lock_name, "holder", work, timeout_sec=1.0)

    t1 = threading.Thread(target=hold, args=(OPFS_GC_LOCK, entered_1))
    t2 = threading.Thread(target=hold, args=(ACTIVE_INFERENCE_LOCK, entered_2))
    t1.start()
    t2.start()
    try:
        assert entered_1.wait(timeout=1.0)
        assert entered_2.wait(timeout=1.0)
        with pytest.raises(RuntimeError, match="max_locks"):
            coord.run_exclusive(opfs_write_lock_name("overflow-model"), "tab-c", lambda: None, timeout_sec=0.1)
        with pytest.raises(LockTimeoutError):
            coord.run_exclusive(OPFS_GC_LOCK, "tab-d", lambda: None, timeout_sec=0.02)
    finally:
        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)


def test_state_machine_guards_unload_refusal_and_bounded_memory() -> None:
    for bad_id in (123, None):
        with pytest.raises(TypeError):
            TabProtocolStateMachine(bad_id)  # type: ignore[arg-type]
    for bad_id_val in ("", "   ", "tab\x001", "x" * (MAX_IDENTIFIER_LEN + 1)):
        with pytest.raises(ValueError):
            TabProtocolStateMachine(bad_id_val)
    with pytest.raises(ValueError):
        TabProtocolStateMachine("tab-self", max_seen_events=0)
    with pytest.raises(TypeError):
        TabProtocolStateMachine("tab-self", max_tracked_entries=True)

    sm = TabProtocolStateMachine("tab-self", max_seen_events=4, max_tracked_entries=3)

    # Non-dict event is rejected cleanly
    invalid_res = sm.apply_event("corrupted")  # type: ignore[arg-type]
    assert invalid_res["applied"] is False
    assert invalid_res["reason"] == "invalid"

    # Unload refusal (ok=False) preserves remote active lease and settles request
    assert sm.apply_event(
        make_tab_event("inference-active", tab_id="tab-r", model_id="m1", timestamp_ms=100)
    )["applied"] is True
    assert sm.apply_event(
        make_tab_event("unload-request", tab_id="tab-self", target_tab_id="tab-r", request_id="req-refuse", timestamp_ms=110)
    )["applied"] is True
    ack_refuse = sm.apply_event(
        make_tab_event("unload-ack", tab_id="tab-r", target_tab_id="tab-self", request_id="req-refuse", ok=False, timestamp_ms=120)
    )
    assert ack_refuse == {"applied": True, "reason": "ok", "ok": False}
    assert "tab-r" in sm.active_leases
    assert sm.pending_unloads == {}

    # Bounded tracking caps active leases and saved models to max_tracked_entries=3
    for idx in range(6):
        sm.apply_event(
            make_tab_event("inference-active", tab_id=f"tab-{idx}", model_id=f"m-{idx}", timestamp_ms=200 + idx)
        )
        sm.apply_event(
            make_tab_event("model-saved", tab_id=f"tab-{idx}", model_id=f"m-{idx}", timestamp_ms=300 + idx)
        )
    assert len(sm.active_leases) <= 3
    assert len(sm.saved_models) <= 3

    # History-updated event applies once and deduplicates on immediate repeat
    hist = make_tab_event("history-updated", tab_id="tab-h", timestamp_ms=500)
    assert sm.apply_event(hist) == {"applied": True, "reason": "ok"}
    assert sm.apply_event(hist) == {"applied": False, "reason": "duplicate"}


def test_state_machine_thread_safety_under_concurrent_events() -> None:
    sm = TabProtocolStateMachine("tab-self", max_seen_events=100, max_tracked_entries=50)
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for step in range(25):
                ev = make_tab_event(
                    "inference-active" if step % 2 == 0 else "inference-idle",
                    tab_id=f"tab-{worker_id}",
                    model_id=f"model-{worker_id}",
                    timestamp_ms=1000 + step,
                )
                sm.apply_event(ev)
        except Exception as exc:  # pragma: no cover - failure capture
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert errors == []
    # Final step (24) is even -> inference-active for all 4 workers
    assert set(sm.active_leases.keys()) == {"tab-0", "tab-1", "tab-2", "tab-3"}
