"""Tests for T1312: Exhaustive unit tests for multitab.py arbitration state machine."""

from __future__ import annotations

import threading
import time

import pytest
from engine.multitab import (
    LockCoordinator,
    LockTimeoutError,
    TabProtocolStateMachine,
    make_tab_event,
    opfs_write_lock_name,
)


def test_out_of_order_and_duplicate_inference_events_are_idempotent() -> None:
    sm = TabProtocolStateMachine("tab-local")

    ev_idle_new = make_tab_event("inference-idle", tab_id="tab-a", model_id="m1", timestamp_ms=2000)
    ev_active_old = make_tab_event("inference-active", tab_id="tab-a", model_id="m1", timestamp_ms=1000)
    ev_active_newer = make_tab_event("inference-active", tab_id="tab-a", model_id="m2", timestamp_ms=3000)

    # Newer idle arrives first; stale older active must NOT resurrect the lease
    assert sm.apply_event(ev_idle_new)["applied"] is True
    res_stale = sm.apply_event(ev_active_old)
    assert res_stale == {"applied": False, "reason": "stale_order"}
    assert sm.active_leases == {}

    # Newer active applies; exact duplicate is ignored idempotently
    assert sm.apply_event(ev_active_newer)["applied"] is True
    assert sm.active_leases["tab-a"]["modelId"] == "m2"
    assert sm.apply_event(ev_active_newer) == {"applied": False, "reason": "duplicate"}


def test_model_saved_and_deleted_out_of_order_reconciliation() -> None:
    sm = TabProtocolStateMachine("tab-local")

    ev_del = make_tab_event("model-deleted", tab_id="tab-b", model_id="qwen-0.8b", timestamp_ms=5000)
    ev_save_old = make_tab_event("model-saved", tab_id="tab-b", model_id="qwen-0.8b", timestamp_ms=4000)
    ev_save_new = make_tab_event("model-saved", tab_id="tab-b", model_id="qwen-0.8b", timestamp_ms=6000)

    assert sm.apply_event(ev_del)["applied"] is True
    assert "qwen-0.8b" not in sm.saved_models
    assert sm.apply_event(ev_save_old) == {"applied": False, "reason": "stale_order"}
    assert "qwen-0.8b" not in sm.saved_models
    assert sm.apply_event(ev_save_new)["applied"] is True
    assert "qwen-0.8b" in sm.saved_models


def test_unload_request_ack_handshake_idempotency_and_unknown_ack() -> None:
    sm = TabProtocolStateMachine("tab-b")
    sm.apply_event(make_tab_event("inference-active", tab_id="tab-a", model_id="gemma-27b", timestamp_ms=1000))
    assert "tab-a" in sm.active_leases

    # Out-of-order ack before request is safely rejected
    orphan_ack = make_tab_event("unload-ack", tab_id="tab-a", target_tab_id="tab-b", request_id="req-99", ok=True, timestamp_ms=1100)
    assert sm.apply_event(orphan_ack) == {"applied": False, "reason": "unknown_request"}

    # Normal request -> ack clears remote lease
    req = make_tab_event("unload-request", tab_id="tab-b", target_tab_id="tab-a", request_id="req-1", timestamp_ms=1200)
    assert sm.apply_event(req)["applied"] is True
    # Duplicate request with same requestId at different ts is rejected
    req_dup = make_tab_event("unload-request", tab_id="tab-b", target_tab_id="tab-a", request_id="req-1", timestamp_ms=1205)
    assert sm.apply_event(req_dup) == {"applied": False, "reason": "duplicate_request"}

    ack = make_tab_event("unload-ack", tab_id="tab-a", target_tab_id="tab-b", request_id="req-1", ok=True, timestamp_ms=1300)
    assert sm.apply_event(ack)["applied"] is True
    assert sm.active_leases == {}

    # Second ack for already-settled requestId is rejected
    ack2 = make_tab_event("unload-ack", tab_id="tab-a", target_tab_id="tab-b", request_id="req-1", ok=True, timestamp_ms=1350)
    assert sm.apply_event(ack2) == {"applied": False, "reason": "already_settled"}


def test_self_events_and_invalid_events_rejected() -> None:
    sm = TabProtocolStateMachine("tab-self")
    self_ev = make_tab_event("inference-active", tab_id="tab-self", model_id="m1", timestamp_ms=100)
    assert sm.apply_event(self_ev) == {"applied": False, "reason": "self_event"}

    bad = sm.apply_event({"type": "unknown", "tabId": "", "ts": -1})
    assert bad["applied"] is False
    assert bad["reason"] == "invalid"


def test_lock_coordinator_contention_timeout_and_exception_release() -> None:
    coord = LockCoordinator()
    lock_name = opfs_write_lock_name("qwen/0.8b")
    entered = threading.Event()
    release_gate = threading.Event()

    def holder() -> None:
        def work() -> None:
            entered.set()
            release_gate.wait(timeout=2.0)

        coord.run_exclusive(lock_name, "tab-a", work, timeout_sec=1.0)

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=1.0)
    assert coord.active_owner(lock_name) == "tab-a"

    with pytest.raises(LockTimeoutError):
        coord.run_exclusive(lock_name, "tab-b", lambda: "never", timeout_sec=0.05)

    release_gate.set()
    t.join(timeout=2.0)
    assert coord.active_owner(lock_name) is None

    # Exception inside critical section still releases lock cleanly
    with pytest.raises(RuntimeError, match="boom"):
        coord.run_exclusive(lock_name, "tab-b", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert coord.active_owner(lock_name) is None
    assert coord.run_exclusive(lock_name, "tab-c", lambda: f"ok:{int(time.time() > 0)}") == "ok:1"
