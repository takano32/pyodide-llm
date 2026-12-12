"""T1622: Resilience, boundary, and memory-safety unit tests for engine.ffi_bridge."""
from __future__ import annotations

import numpy as np
import pytest
from engine.ffi_bridge import ProxyLeakReport, ProxyScope, as_zero_copy_array, proxy_scope


class _FakeProxy:
    def __init__(self, name: str, *, fail_msg: str | None = None, log: list[str] | None = None) -> None:
        self.name = name
        self.fail_msg = fail_msg
        self.destroy_calls = 0
        self._log = log

    def destroy(self) -> None:
        self.destroy_calls += 1
        if self._log is not None:
            self._log.append(self.name)
        if self.fail_msg is not None:
            raise RuntimeError(self.fail_msg)


def test_as_zero_copy_array_normal_empty_readonly_and_multidim() -> None:
    # Empty buffers return empty 1D views of requested dtype
    empty_f32 = as_zero_copy_array(b"", np.float32)
    assert empty_f32.shape == (0,)
    assert empty_f32.dtype == np.float32

    empty_u8 = as_zero_copy_array(bytearray(), np.uint8)
    assert empty_u8.shape == (0,)
    assert empty_u8.dtype == np.uint8

    # Read-only bytes produce a read-only zero-copy view
    ro = as_zero_copy_array(np.array([1.0, 2.0], dtype=np.float32).tobytes(), np.float32)
    assert ro.flags.writeable is False
    np.testing.assert_array_equal(ro, np.array([1.0, 2.0], dtype=np.float32))

    # 2D C-contiguous ndarray wraps as 1D zero-copy byte/typed view
    mat = np.arange(6, dtype=np.int32).reshape(2, 3)
    view = as_zero_copy_array(mat, np.int32)
    assert np.shares_memory(mat, view)
    view[5] = 99
    assert mat[1, 2] == 99


def test_as_zero_copy_array_rejects_invalid_buffers_and_dtypes() -> None:
    # None and non-buffer objects
    for bad_buf in (None, 123, "hello", {"a": 1}):
        with pytest.raises(TypeError):
            as_zero_copy_array(bad_buf, np.uint8)

    # Released memoryview
    mv = memoryview(bytearray(8))
    mv.release()
    with pytest.raises(ValueError, match="released"):
        as_zero_copy_array(mv, np.float32)

    # Non-contiguous memoryview
    non_contig = np.arange(12, dtype=np.float32)[::2]
    with pytest.raises(TypeError):
        as_zero_copy_array(memoryview(non_contig), np.float32)

    # Misaligned length
    with pytest.raises(ValueError, match="not a multiple of itemsize"):
        as_zero_copy_array(bytearray(5), np.float32)

    # Object dtype and zero-itemsize dtypes
    with pytest.raises(ValueError, match="Object dtype"):
        as_zero_copy_array(bytearray(8), object)
    for zero_dt in ("S0", bytes, str):
        with pytest.raises(ValueError, match="positive itemsize"):
            as_zero_copy_array(bytearray(8), zero_dt)


def test_proxy_scope_lifecycle_dedup_and_untracked_release() -> None:
    order: list[str] = []
    p1 = _FakeProxy("p1", log=order)
    p2 = _FakeProxy("p2", log=order)
    plain = object()

    with proxy_scope(strict=True) as scope:
        assert scope.track(p1, "first") is p1
        # Duplicate track of live proxy is deduplicated
        assert scope.track(p1, "first-dup") is p1
        scope.track(p2, "   ")  # blank label normalizes to "proxy"
        scope.track(plain, "plain")

        rep = scope.report()
        assert rep.acquired == 3
        assert rep.released == 0
        assert rep.leaked_count == 3
        assert rep.leaked_labels == ["first", "proxy", "plain"]

        # Releasing an untracked proxy destroys it without corrupting report counts
        untracked = _FakeProxy("untracked", log=order)
        scope.release(untracked)
        assert untracked.destroy_calls == 1
        assert scope.report().released == 0
        assert scope.report().acquired == 3

        # Releasing None is a safe no-op
        scope.release(None)

        # Re-tracking an already released proxy raises ValueError
        scope.release(p1)
        assert p1.destroy_calls == 1
        with pytest.raises(ValueError, match="already released"):
            scope.track(p1, "first")

    # Remaining tracked proxies destroyed in LIFO order
    assert order == ["untracked", "p1", "p2"]
    assert p1.destroy_calls == 1
    assert p2.destroy_calls == 1


def test_proxy_scope_guards_max_tracked_and_error_aggregation() -> None:
    for bad_strict in (1, "yes", None):
        with pytest.raises(ValueError, match="strict"):
            ProxyScope(strict=bad_strict)  # type: ignore[arg-type]

    for bad_max in (0, -5, True, "10"):
        with pytest.raises(ValueError, match="max_tracked"):
            ProxyScope(max_tracked=bad_max)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Cannot track None"):
        ProxyScope().track(None)

    # Resource boundary: max_tracked enforced
    with proxy_scope(max_tracked=2) as bounded:
        bounded.track(_FakeProxy("a"), "a")
        bounded.track(_FakeProxy("b"), "b")
        with pytest.raises(RuntimeError, match="tracking limit"):
            bounded.track(_FakeProxy("c"), "c")

    # Multiple destroy errors: all proxies still attempted, first error raised
    order: list[str] = []
    a = _FakeProxy("a", fail_msg="err-a", log=order)
    b = _FakeProxy("b", log=order)
    c = _FakeProxy("c", fail_msg="err-c", log=order)
    scope = ProxyScope()
    scope.track(a, "a")
    scope.track(b, "b")
    scope.track(c, "c")
    with pytest.raises(RuntimeError, match="err-c"):
        scope.release_all()
    assert order == ["c", "b", "a"]
    assert scope.report() == ProxyLeakReport(acquired=3, released=3, leaked_labels=[])
