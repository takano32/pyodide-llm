"""T1202: 1,000-call JS<->Python FFI PyProxy.destroy() zero-leak stress tests for `engine/ffi_bridge.py`."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from engine.ffi_bridge import ProxyScope, as_zero_copy_array, proxy_scope


class _TrackedPyProxy:
    """Simulated Pyodide PyProxy tracking live handle counts and double-destroy safety."""

    live_count: int = 0

    def __init__(self, label: str, *, fail_on_destroy: bool = False) -> None:
        self.label = label
        self.destroyed = False
        self.destroy_calls = 0
        self._fail_on_destroy = fail_on_destroy
        _TrackedPyProxy.live_count += 1

    def destroy(self) -> None:
        self.destroy_calls += 1
        if self.destroyed:
            raise AssertionError(f"double destroy on {self.label}")
        self.destroyed = True
        _TrackedPyProxy.live_count -= 1
        if self._fail_on_destroy:
            raise RuntimeError(f"simulated destroy failure on {self.label}")


def test_ffi_bridge_1000_consecutive_calls_zero_pyproxy_leaks() -> None:
    """T1202: 1,000 consecutive JS<->Python boundary calls (normal, early-release, nested, exception) leak 0 handles."""
    _TrackedPyProxy.live_count = 0
    tracemalloc.start()
    try:
        for i in range(1000):
            if i % 5 == 0:
                # Exception inside scope must still destroy all tracked proxies
                p1: _TrackedPyProxy | None = None
                p2: _TrackedPyProxy | None = None
                with pytest.raises(ValueError, match="boom"):
                    with proxy_scope(strict=True) as scope:
                        p1 = scope.track(_TrackedPyProxy(f"exc-{i}-a"), "a")
                        p2 = scope.track(_TrackedPyProxy(f"exc-{i}-b"), "b")
                        assert not p1.destroyed and not p2.destroyed
                        raise ValueError("boom")
                assert p1 is not None and p2 is not None and p1.destroyed and p2.destroyed
            elif i % 3 == 0:
                # Nested scopes + early manual release
                with proxy_scope(strict=True) as outer:
                    po = outer.track(_TrackedPyProxy(f"outer-{i}"), "outer")
                    with proxy_scope(strict=True) as inner:
                        pi = inner.track(_TrackedPyProxy(f"inner-{i}"), "inner")
                        inner.release(pi)
                        inner.release(pi)  # idempotent second release must not double-destroy
                        assert pi.destroy_calls == 1
                    assert not po.destroyed
                assert po.destroyed
            else:
                # Standard call with zero-copy view + 3 tracked proxies
                buf = bytearray(64)
                view = as_zero_copy_array(buf, np.float32)
                view[0] = float(i)
                with proxy_scope(strict=True) as scope:
                    proxies = [scope.track(_TrackedPyProxy(f"call-{i}-{k}"), f"p{k}") for k in range(3)]
                for p in proxies:
                    assert p.destroyed and p.destroy_calls == 1
                assert np.frombuffer(buf, dtype=np.float32)[0] == float(i)

        assert _TrackedPyProxy.live_count == 0
        current_bytes, _ = tracemalloc.get_traced_memory()
        assert current_bytes < 4 * 1024 * 1024, f"unexpected memory retention after 1000 FFI calls: {current_bytes} B"
    finally:
        tracemalloc.stop()


def test_ffi_bridge_release_all_destroys_remaining_proxies_on_destroy_error() -> None:
    """T1202: A failing .destroy() on one proxy must NOT leak earlier proxies in the same ProxyScope."""
    _TrackedPyProxy.live_count = 0
    p1 = _TrackedPyProxy("first")
    p2 = _TrackedPyProxy("failing-middle", fail_on_destroy=True)
    p3 = _TrackedPyProxy("last")

    scope = ProxyScope(strict=True)
    scope.track(p1, "first")
    scope.track(p2, "middle")
    scope.track(p3, "last")

    with pytest.raises(RuntimeError, match="simulated destroy failure"):
        scope.release_all()

    assert p1.destroyed and p2.destroyed and p3.destroyed
    assert _TrackedPyProxy.live_count == 0
    assert scope.report().leaked_count == 0


def test_as_zero_copy_array_alignment_and_zero_copy_mutation() -> None:
    """Verify zero-copy aliasing across dtypes and explicit error on misaligned byte lengths."""
    raw = bytearray(16)
    f32 = as_zero_copy_array(raw, np.float32)
    u8 = as_zero_copy_array(raw, np.uint8)
    f32[:] = [1.5, -2.25, 3.0, 4.5]
    assert np.shares_memory(f32, u8)
    assert np.array_equal(np.frombuffer(raw, dtype=np.float32), f32)

    with pytest.raises(ValueError, match="not a multiple of itemsize"):
        as_zero_copy_array(bytearray(10), np.float32)
