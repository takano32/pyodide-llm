"""T1656: Resilience, type-guard, and memory-boundary tests for engine.packing."""
from __future__ import annotations

from typing import Any

import engine.packing as packing
import numpy as np
import pytest
from engine.packing import (
    BINARY_GROUP,
    NOT_BINARY,
    NOT_TERNARY,
    TERNARY_GROUP,
    binary,
    group32,
    halves_of,
    pack6,
    pack_binary,
    pack_ternary,
    quantize,
    quantize6,
    six,
    ternary,
    unpack6,
    unpack_binary,
    unpack_ternary,
    unpacked6,
)


class TestGroup32:
    @pytest.mark.parametrize(
        ("length", "expected"),
        [
            (1, 1),
            (2, 2),
            (3, 1),
            (4, 4),
            (6, 2),
            (8, 8),
            (12, 4),
            (16, 16),
            (24, 8),
            (32, 32),
            (48, 16),
            (64, 32),
            (4096, 32),
            (np.int64(96), 32),
        ],
    )
    def test_valid_lengths(self, length: Any, expected: int) -> None:
        assert group32(length) == expected

    @pytest.mark.parametrize("bad", [0, -1, -32])
    def test_rejects_non_positive(self, bad: int) -> None:
        with pytest.raises(ValueError, match="> 0"):
            group32(bad)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), np.float64("nan")])
    def test_rejects_nonfinite(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="finite"):
            group32(bad)

    @pytest.mark.parametrize("bad", [True, False, 32.0, 1.5, "32", None, [32]])
    def test_rejects_wrong_types(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="positive int"):
            group32(bad)


class TestQuantizeInt8:
    def test_normal_paths_including_list_and_odd_width(self) -> None:
        # Python list input (no .shape attribute on input)
        q_list, s_list = quantize([[1.0, -1.0, 0.5, -0.5]])
        assert q_list.shape == (1, 4) and q_list.dtype == np.int8
        assert s_list.shape == (1,) and s_list.dtype == np.float32

        # All zeros -> zero scales, zero ints, no warnings
        q_zero, s_zero = quantize(np.zeros((2, 32), dtype=np.float32))
        assert np.all(q_zero == 0) and np.all(s_zero == 0.0)

        # Odd width -> group size 1
        q_odd, s_odd = quantize(np.array([[3.0, -2.0, 0.0]], dtype=np.float32))
        assert q_odd.shape == (3, 1) and s_odd.shape == (3,)

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_nan_and_inf(self, bad_val: float) -> None:
        arr = np.zeros((1, 32), dtype=np.float32)
        arr[0, 5] = bad_val
        with pytest.raises(ValueError, match="finite"):
            quantize(arr)

    def test_rejects_float64_overflow_to_float32_inf(self) -> None:
        arr = np.full((1, 32), 1e300, dtype=np.float64)
        with pytest.raises(ValueError, match="finite"):
            quantize(arr)

    def test_rejects_empty_scalar_and_bad_types(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            quantize(np.empty((0, 32), dtype=np.float32))
        with pytest.raises(ValueError, match="dimension"):
            quantize(np.float32(1.0))
        for bad in (None, "123", b"123", {"a": 1}, np.array([True] * 32), np.array([1 + 2j] * 32)):
            with pytest.raises(TypeError):
                quantize(bad)  # type: ignore[arg-type]


class TestInt6Packing:
    def test_roundtrip_all_64_valid_values_and_six_pipeline(self) -> None:
        vals = (np.arange(-32, 32, dtype=np.int8) * 4).astype(np.int8)
        packed = pack6(vals)
        assert packed.shape == (2, 24) and packed.dtype == np.uint8
        np.testing.assert_array_equal(unpack6(packed).reshape(-1), vals)
        np.testing.assert_array_equal(unpacked6(packed), vals)

        f32 = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(2, 32)
        p6, s6 = six(f32)
        assert p6.shape == (2, 24) and s6.shape == (2,)
        q6, s6_ref = quantize6(f32)
        np.testing.assert_array_equal(unpack6(p6), q6)
        np.testing.assert_array_equal(s6, s6_ref)

    def test_empty_pack6_and_unpack6_preserve_shapes(self) -> None:
        ep = pack6(np.empty((0,), dtype=np.int8))
        assert ep.shape == (0, 24) and ep.dtype == np.uint8
        eu = unpack6(np.empty((0,), dtype=np.uint8))
        assert eu.shape == (0, 32) and eu.dtype == np.int8
        ef = unpacked6(np.empty((0,), dtype=np.uint8))
        assert ef.shape == (0,) and ef.dtype == np.int8

    def test_pack6_rejects_non_multiples_of_4_and_bad_shapes(self) -> None:
        bad = np.zeros(32, dtype=np.int8)
        bad[7] = 2
        with pytest.raises(ValueError, match="multiples of 4"):
            pack6(bad)
        with pytest.raises(ValueError, match="multiple of 32"):
            pack6(np.zeros(31, dtype=np.int8))
        with pytest.raises(ValueError, match=r"\[-128, 124\]"):
            pack6(np.full(32, 128, dtype=np.int32))
        with pytest.raises(TypeError, match="integer dtype"):
            pack6(np.zeros(32, dtype=np.float32))
        with pytest.raises(ValueError, match="finite"):
            pack6(np.full(32, np.nan, dtype=np.float32))

    def test_unpack6_and_quantize6_guards(self) -> None:
        with pytest.raises(ValueError, match="multiple of 24"):
            unpack6(np.zeros(23, dtype=np.uint8))
        with pytest.raises(ValueError, match=r"\[0, 255\]"):
            unpack6(np.full(24, 256, dtype=np.int32))
        with pytest.raises(ValueError, match="multiple of 32"):
            quantize6(np.zeros(30, dtype=np.float32))
        with pytest.raises(ValueError, match="empty"):
            quantize6(np.empty((0, 32), dtype=np.float32))
        with pytest.raises(ValueError, match="finite"):
            six(np.full(32, np.inf, dtype=np.float32))


class TestTernaryAndHalves:
    def test_roundtrip_and_empty_handling(self) -> None:
        vals = np.array([-1, 0, 1, -1] * 32, dtype=np.int8)
        packed = pack_ternary(vals)
        assert packed.shape == (32,) and packed.dtype == np.uint8
        np.testing.assert_array_equal(unpack_ternary(packed), vals)

        # Empty pack/unpack/halves_of succeed cleanly
        assert pack_ternary(np.empty((0,), dtype=np.int8)).shape == (0,)
        assert unpack_ternary(np.empty((0,), dtype=np.uint8)).shape == (0,)
        eh = halves_of(np.empty((0,), dtype=np.float32))
        assert eh.shape == (0,) and eh.dtype == np.float16
        # Scalar halves_of
        sh = halves_of(np.float32(0.5))
        assert sh.dtype == np.float16 and float(sh) == 0.5

    def test_pack_ternary_rejects_out_of_range_and_bad_sizes(self) -> None:
        with pytest.raises(ValueError, match=r"\{-1, 0, 1\}"):
            pack_ternary(np.array([-1, 0, 1, 2], dtype=np.int8))
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            pack_ternary(np.array([-2, 0, 1, 0], dtype=np.int32))
        with pytest.raises(ValueError, match="multiple of 4"):
            pack_ternary(np.array([-1, 0, 1], dtype=np.int8))
        with pytest.raises(TypeError, match="integer dtype"):
            pack_ternary(np.array([True, False, True, False]))

    def test_ternary_and_halves_of_reject_invalid_and_nonfinite(self) -> None:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            arr = np.zeros(TERNARY_GROUP, dtype=np.float32)
            arr[0] = bad_val
            with pytest.raises(ValueError, match=NOT_TERNARY[:24]):
                ternary(arr)
            with pytest.raises(ValueError, match=NOT_TERNARY[:24]):
                halves_of(np.array([bad_val], dtype=np.float32))

        with pytest.raises(ValueError, match="multiple of 128"):
            ternary(np.zeros(TERNARY_GROUP - 1, dtype=np.float32))
        with pytest.raises(ValueError, match="empty"):
            ternary(np.empty((0, TERNARY_GROUP), dtype=np.float32))


class TestBinaryPacking:
    def test_roundtrip_and_empty_handling(self) -> None:
        signs = np.where(np.arange(BINARY_GROUP) % 3 == 0, -1, 1).astype(np.int8)
        packed = pack_binary(signs)
        assert packed.shape == (1, 16) and packed.dtype == np.uint8
        np.testing.assert_array_equal(unpack_binary(packed), signs)

        assert pack_binary(np.empty((0,), dtype=np.int8)).shape == (0, 16)
        assert unpack_binary(np.empty((0,), dtype=np.uint8)).shape == (0,)

        # All-zero group is accepted by binary()
        bp, bs = binary(np.zeros((1, BINARY_GROUP), dtype=np.float32))
        assert bp.shape == (1, 16) and float(bs[0]) == 0.0

    def test_pack_binary_and_binary_guards(self) -> None:
        with_zero = np.ones(BINARY_GROUP, dtype=np.int8)
        with_zero[10] = 0
        with pytest.raises(ValueError, match=r"\{-1, 1\}"):
            pack_binary(with_zero)

        with pytest.raises(ValueError, match="multiple of 128"):
            pack_binary(np.ones(64, dtype=np.int8))
        with pytest.raises(ValueError, match="multiple of 16"):
            unpack_binary(np.zeros(15, dtype=np.uint8))

        # Zero inside a non-zero group is not binary
        mixed = np.full(BINARY_GROUP, 0.5, dtype=np.float32)
        mixed[0] = 0.0
        with pytest.raises(ValueError, match=NOT_BINARY[:24]):
            binary(mixed)

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            arr = np.full(BINARY_GROUP, 0.5, dtype=np.float32)
            arr[1] = bad_val
            with pytest.raises(ValueError, match=NOT_BINARY[:24]):
                binary(arr)

        with pytest.raises(ValueError, match="empty"):
            binary(np.empty((0, BINARY_GROUP), dtype=np.float32))
        with pytest.raises(ValueError, match="multiple of 128"):
            binary(np.ones(64, dtype=np.float32))


class TestMemoryBoundaries:
    def test_max_packing_elements_enforced_across_pack_and_unpack(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(packing, "MAX_PACKING_ELEMENTS", 128)

        # Within limit
        quantize(np.zeros(128, dtype=np.float32))
        unpack_ternary(np.zeros(32, dtype=np.uint8))  # 32 * 4 = 128
        unpack_binary(np.zeros(16, dtype=np.uint8))  # 16 * 8 = 128

        # Exceeds limit
        with pytest.raises(ValueError, match="MAX_PACKING_ELEMENTS"):
            quantize(np.zeros(129, dtype=np.float32))
        with pytest.raises(ValueError, match="MAX_PACKING_ELEMENTS"):
            unpack_ternary(np.zeros(33, dtype=np.uint8))  # 33 * 4 = 132 > 128
        with pytest.raises(ValueError, match="MAX_PACKING_ELEMENTS"):
            unpack_binary(np.zeros(32, dtype=np.uint8))  # 32 * 8 = 256 > 128
        with pytest.raises(ValueError, match="MAX_PACKING_ELEMENTS"):
            unpack6(np.zeros(72, dtype=np.uint8))  # 72 * 2 = 144 > 128
