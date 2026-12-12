# T1693: Zero-copy large binary transfer (memoryview / as_zero_copy_array / buffer views) verification.
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from engine.ffi_bridge import ProxyScope, as_zero_copy_array, proxy_scope


class _DummyProxy:
    def __init__(self, *, fail_on_destroy: bool = False) -> None:
        self.destroyed = 0
        self._fail = fail_on_destroy

    def destroy(self) -> None:
        self.destroyed += 1
        if self._fail:
            raise RuntimeError("destroy failed")


class TestZeroCopyBinaryTransfer:
    def test_large_bytearray_and_memoryview_zero_copy_pointer_and_allocation(self):
        n_bytes = 8 * 1024 * 1024  # 8 MiB
        raw = bytearray(n_bytes)
        mv = memoryview(raw)

        tracemalloc.start()
        try:
            _, before_peak = tracemalloc.get_traced_memory()
            arr_u8 = as_zero_copy_array(mv, np.uint8)
            arr_f32 = as_zero_copy_array(mv, np.float32)
            _, after_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # Zero bulk copy: peak Python allocation must stay tiny compared to 8 MiB payload
        assert (after_peak - before_peak) < 256 * 1024
        assert arr_u8.nbytes == n_bytes
        assert arr_f32.nbytes == n_bytes
        assert arr_u8.ctypes.data == arr_f32.ctypes.data
        assert np.shares_memory(arr_u8, arr_f32)

        # In-place mutation visibility proves true shared backing buffer
        arr_f32[0] = 3.5
        arr_f32[-1] = -2.25
        re_read = np.frombuffer(raw, dtype=np.float32)
        assert re_read[0] == pytest.approx(3.5)
        assert re_read[-1] == pytest.approx(-2.25)

    def test_sliced_memoryview_preserves_zero_copy_offset(self):
        base = np.arange(1024, dtype=np.float32)
        sub_mv = memoryview(base).cast("B")[16:64]  # floats [4..16)
        view = as_zero_copy_array(sub_mv, np.float32)
        assert np.shares_memory(base, view)
        assert view.shape == (12,)
        assert view[0] == pytest.approx(4.0)
        view[0] = 999.0
        assert base[4] == pytest.approx(999.0)

    def test_unaligned_size_and_non_contiguous_rejected(self):
        with pytest.raises(ValueError, match="not a multiple of itemsize"):
            as_zero_copy_array(bytearray(7), np.float32)

        non_contig = np.arange(16, dtype=np.float32)[::2]
        with pytest.raises(TypeError):
            as_zero_copy_array(memoryview(non_contig), np.float32)

    def test_proxy_scope_releases_all_even_on_exception(self):
        p1, p2 = _DummyProxy(), _DummyProxy()
        with pytest.raises(ValueError, match="boom"):
            with proxy_scope() as scope:
                scope.track(p1, "first")
                scope.track(p2, "second")
                raise ValueError("boom")
        assert p1.destroyed == 1
        assert p2.destroyed == 1

    def test_proxy_scope_release_all_continues_after_destroy_error(self):
        p1 = _DummyProxy()
        p2 = _DummyProxy(fail_on_destroy=True)
        scope = ProxyScope()
        scope.track(p1, "first")
        scope.track(p2, "second")
        with pytest.raises(RuntimeError, match="destroy failed"):
            scope.release_all()
        assert p2.destroyed == 1
        assert p1.destroyed == 1
        assert scope.report().leaked_count == 0
