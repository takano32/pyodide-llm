"""T1542: Resilience and boundary unit tests for convert.mxfp4."""
from __future__ import annotations

import numpy as np
import pytest
from convert.mxfp4 import (
    FP4_E2M1_LUT,
    MXFP4_BLOCK,
    MXFP4_BYTES,
    dequantize_mxfp4_interleaved,
    dequantize_mxfp4_split,
    e8m0_to_float32,
    pack_mxfp4_interleaved,
    quantize_mxfp4,
)


def test_e8m0_to_float32_boundaries_and_empty() -> None:
    exponents = np.array([0, 1, 126, 127, 128, 254, 255], dtype=np.uint8)
    decoded = e8m0_to_float32(exponents)
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(
        decoded,
        np.array([2.0**-127, 2.0**-126, 0.5, 1.0, 2.0, 2.0**127, 0.0], dtype=np.float32),
    )

    # 0-D scalar and empty arrays
    assert float(e8m0_to_float32(np.uint8(127))) == 1.0
    empty = e8m0_to_float32(np.empty((2, 0), dtype=np.uint8))
    assert empty.shape == (2, 0)
    assert empty.dtype == np.float32


@pytest.mark.parametrize(
    "bad_exponents",
    [
        np.array([-1], dtype=np.int32),
        np.array([256], dtype=np.int32),
        np.array([1.5], dtype=np.float32),
        np.array([float("nan")], dtype=np.float32),
        np.array([True, False], dtype=np.bool_),
        np.array(["127"]),
    ],
)
def test_e8m0_to_float32_rejects_invalid_dtypes_and_ranges(bad_exponents: np.ndarray) -> None:
    with pytest.raises(ValueError, match="E8M0"):
        e8m0_to_float32(bad_exponents)


def test_quantize_and_interleaved_round_trip_and_extremes() -> None:
    # Exact representable E2M1 values across two blocks (64 elements)
    exact_block = np.concatenate([FP4_E2M1_LUT, FP4_E2M1_LUT]).astype(np.float32)
    arr = np.stack([exact_block, exact_block * np.float32(0.25), np.zeros(MXFP4_BLOCK, dtype=np.float32)])
    blocks, scales = quantize_mxfp4(arr)
    assert blocks.shape == (3, 16)
    assert scales.shape == (3, 1)

    decoded_split = dequantize_mxfp4_split(blocks, scales)
    assert decoded_split.shape == arr.shape
    np.testing.assert_allclose(decoded_split, arr, atol=0.0, rtol=0.0)

    raw = pack_mxfp4_interleaved(arr)
    assert len(raw) == 3 * MXFP4_BYTES
    decoded_interleaved = dequantize_mxfp4_interleaved(raw)
    np.testing.assert_allclose(decoded_interleaved.reshape(arr.shape), arr, atol=0.0, rtol=0.0)

    # Extreme finite magnitudes (tiny subnormal-adjacent and very large finite values)
    tiny = np.full(MXFP4_BLOCK, np.float32(2.0**-126), dtype=np.float32)
    large = np.full(MXFP4_BLOCK, np.float32(1e38), dtype=np.float32)
    for extreme in (tiny, large):
        b, s = quantize_mxfp4(extreme)
        out = dequantize_mxfp4_split(b, s)
        assert out.shape == extreme.shape
        assert np.all(np.isfinite(out))


def test_quantize_and_pack_handle_empty_aligned_arrays() -> None:
    empty_rows = np.empty((0, MXFP4_BLOCK), dtype=np.float32)
    b1, s1 = quantize_mxfp4(empty_rows)
    assert b1.shape == (0, 16)
    assert s1.shape == (0, 1)
    assert pack_mxfp4_interleaved(empty_rows) == b""

    empty_cols = np.empty((2, 0), dtype=np.float32)
    b2, s2 = quantize_mxfp4(empty_cols)
    assert b2.shape == (2, 0)
    assert s2.shape == (2, 0)
    assert pack_mxfp4_interleaved(empty_cols) == b""


@pytest.mark.parametrize(
    "bad_input",
    [
        np.float32(1.0),  # 0-D scalar
        np.zeros(1, dtype=np.float32),
        np.zeros(31, dtype=np.float32),
        np.zeros((2, 33), dtype=np.float32),
        np.array([float("nan")] + [0.0] * 31, dtype=np.float32),
        np.array([float("inf")] + [0.0] * 31, dtype=np.float32),
        np.array([float("-inf")] + [0.0] * 31, dtype=np.float32),
        np.full(32, 1e40, dtype=np.float64),  # overflows float32 to inf
        np.zeros(32, dtype=np.bool_),
        np.zeros(32, dtype=np.complex64),
        np.array(["1.0"] * 32),
    ],
)
def test_quantize_mxfp4_rejects_malformed_inputs(bad_input: np.ndarray) -> None:
    with pytest.raises(ValueError, match="MXFP4"):
        quantize_mxfp4(bad_input)


def test_dequantize_mxfp4_split_layouts_scale_255_and_validation() -> None:
    # Scale 255 encodes zero regardless of packed nibbles
    blocks = np.full((2, 16), 0xFF, dtype=np.uint8)
    scales = np.full((2, 1), 255, dtype=np.uint8)
    zeros = dequantize_mxfp4_split(blocks, scales)
    assert zeros.shape == (2, 32)
    np.testing.assert_array_equal(zeros, np.zeros((2, 32), dtype=np.float32))

    # Per-block layout (n_blocks, 16) with (n_blocks,) scales is also accepted
    per_block = dequantize_mxfp4_split(np.full((2, 16), 0x22, dtype=np.uint8), np.full((2,), 127, dtype=np.uint8))
    assert per_block.shape == (64,)
    np.testing.assert_array_equal(per_block, np.ones(64, dtype=np.float32))

    # Empty split arrays
    empty_out = dequantize_mxfp4_split(np.empty((0, 16), dtype=np.uint8), np.empty((0, 1), dtype=np.uint8))
    assert empty_out.shape == (0, 32)

    # Reject 0-D, mismatched leading dims, misaligned payload, and invalid dtypes
    for bad_blocks, bad_scales in (
        (np.uint8(0), np.array([127], dtype=np.uint8)),
        (np.zeros(16, dtype=np.uint8), np.uint8(127)),
        (np.zeros((2, 16), dtype=np.uint8), np.zeros((3, 1), dtype=np.uint8)),
        (np.zeros((1, 15), dtype=np.uint8), np.zeros((1, 1), dtype=np.uint8)),
        (np.zeros((1, 17), dtype=np.uint8), np.zeros((1, 1), dtype=np.uint8)),
        (np.zeros((1, 16), dtype=np.float32), np.zeros((1, 1), dtype=np.uint8)),
        (np.zeros((1, 16), dtype=np.uint8), np.array([[-1]], dtype=np.int32)),
    ):
        with pytest.raises(ValueError, match="MXFP4"):
            dequantize_mxfp4_split(bad_blocks, bad_scales)


def test_dequantize_mxfp4_interleaved_buffer_types_and_corruption() -> None:
    arr = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
    raw = pack_mxfp4_interleaved(arr)

    expected = dequantize_mxfp4_interleaved(raw)
    np.testing.assert_array_equal(dequantize_mxfp4_interleaved(bytearray(raw)), expected)
    np.testing.assert_array_equal(dequantize_mxfp4_interleaved(memoryview(raw)), expected)
    np.testing.assert_array_equal(dequantize_mxfp4_interleaved(np.frombuffer(raw, dtype=np.uint8)), expected)

    # Empty buffer returns empty 1D float32 array
    empty = dequantize_mxfp4_interleaved(b"")
    assert empty.shape == (0,)
    assert empty.dtype == np.float32

    # Truncated / misaligned lengths raise ValueError
    for bad_len in (1, 16, 18, 33):
        with pytest.raises(ValueError, match=f"multiple of {MXFP4_BYTES}"):
            dequantize_mxfp4_interleaved(b"\x7f" * bad_len)

    # Non-buffer objects raise TypeError
    for bad_obj in (None, 123, "not-bytes"):
        with pytest.raises(TypeError, match="MXFP4 interleaved input"):
            dequantize_mxfp4_interleaved(bad_obj)  # type: ignore[arg-type]

    # Invalid ndarray dtype raises ValueError
    with pytest.raises(ValueError, match="MXFP4"):
        dequantize_mxfp4_interleaved(np.zeros(MXFP4_BYTES, dtype=np.float32))  # type: ignore[arg-type]
