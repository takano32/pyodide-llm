"""Unit tests for engine/multitab.py (T943.3.1)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.multitab import (
    ACTIVE_INFERENCE_LOCK,
    OPFS_GC_LOCK,
    LockCoordinator,
    LockTimeoutError,
    make_tab_event,
    opfs_write_lock_name,
    parse_lock_name,
    validate_tab_event,
)


def test_lock_naming_and_parsing():
    name = opfs_write_lock_name("Qwen/Qwen2.5-0.5B Instruct")
    assert name == "pyodide-llm:opfs-write:Qwen/Qwen2.5-0.5B_Instruct"
    assert parse_lock_name(name) == {
        "kind": "opfs-write",
        "model_id": "Qwen/Qwen2.5-0.5B_Instruct",
    }
    assert parse_lock_name(OPFS_GC_LOCK) == {"kind": "opfs-gc"}
    assert parse_lock_name(ACTIVE_INFERENCE_LOCK) == {"kind": "active-inference"}

    with pytest.raises(ValueError, match="non-empty"):
        opfs_write_lock_name("   ")
    with pytest.raises(ValueError, match="Unknown"):
        parse_lock_name("invalid:lock")


def test_tab_event_contract_validation():
    ev = make_tab_event("model-saved", tab_id="tab-a", model_id="gemma-3-1b")
    ok, errs = validate_tab_event(ev)
    assert ok is True and errs == []

    unload = make_tab_event(
        "unload-request", tab_id="tab-b", target_tab_id="tab-a", request_id="req-1"
    )
    ok_u, errs_u = validate_tab_event(unload)
    assert ok_u is True and errs_u == []

    bad_ok, bad_errs = validate_tab_event({"type": "model-saved", "tabId": "t1", "ts": 100})
    assert bad_ok is False
    assert any("modelId" in e for e in bad_errs)


def test_lock_coordinator_contention_wait_and_timeout():
    coord = LockCoordinator()
    lock = opfs_write_lock_name("model-x")
    entered = threading.Event()
    release_first = threading.Event()
    order: list[str] = []

    def holder() -> None:
        def work() -> None:
            order.append("holder-start")
            entered.set()
            release_first.wait(timeout=2.0)
            order.append("holder-end")

        coord.run_exclusive(lock, "tab-1", work, timeout_sec=1.0)

    t1 = threading.Thread(target=holder)
    t1.start()
    assert entered.wait(timeout=1.0)
    assert coord.active_owner(lock) == "tab-1"

    # Second caller with short timeout must raise LockTimeoutError
    with pytest.raises(LockTimeoutError):
        coord.run_exclusive(lock, "tab-2", lambda: None, timeout_sec=0.05)

    # Third caller waits until holder releases, then acquires cleanly
    def waiter() -> None:
        coord.run_exclusive(lock, "tab-3", lambda: order.append("waiter-ran"), timeout_sec=1.0)

    t3 = threading.Thread(target=waiter)
    t3.start()
    time.sleep(0.03)
    release_first.set()
    t1.join(timeout=2.0)
    t3.join(timeout=2.0)

    assert order == ["holder-start", "holder-end", "waiter-ran"]
    assert coord.active_owner(lock) is None
