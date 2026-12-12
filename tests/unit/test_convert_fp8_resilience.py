"""Unit tests for T1533: convert.fp8 strict typing, boundary guards, and malformed-input resilience."""

from __future__ import annotations

import numpy as np
import pytest
from convert.fp8 import (
    FP8_E4M3_LUT,
    FP8_E5M2_LUT,
    decode_fp8_e4m3,
    decode_fp8_e5m2,
    dequantize_fp8_e4m3,
    dequantize_fp8_e5m2,
    encode_fp8_e4m3,
    encode_fp8_e5m2,
    pack_q4_0_blocks,
    stream_repack_fp8,
)


def test_luts_are_readonly_and_decode_guards_malformed_inputs() -> None:
    assert FP8_E4M3_LUT.flags.writeable is False
    assert FP8_E5M2_LUT.flags.writeable is False
    with pytest.raises(ValueError):
        FP8_E4M3_LUT[0] = 1.0
    with pytest.raises(ValueError):
        FP8_E5M2_LUT[0] = 1.0

    # Empty buffer decodes cleanly
    assert decode_fp8_e4m3(b"").shape == (0,)
    assert decode_fp8_e5m2(bytearray()).shape == (0,)

    for bad in (None, 123, "abc", np.array(["a"], dtype=object)):
        with pytest.raises(ValueError):
            decode_fp8_e4m3(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            decode_fp8_e5m2(bad)  # type: ignore[arg-type]


def test_encode_handles_empty_and_rejects_non_finite_or_malformed_inputs() -> None:
    empty = np.empty((0, 4), dtype=np.float32)
    assert encode_fp8_e4m3(empty).shape == (0, 4)
    assert encode_fp8_e5m2(empty).shape == (0, 4)

    for bad in (
        np.array([1.0, np.nan], dtype=np.float32),
        np.array([1.0, np.inf], dtype=np.float32),
        np.array([-np.inf], dtype=np.float32),
        None,
        True,
        "not-numeric",
        np.array([True, False]),
    ):
        with pytest.raises(ValueError):
            encode_fp8_e4m3(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            encode_fp8_e5m2(bad)  # type: ignore[arg-type]


def test_dequantize_guards_weights_scales_block_size_and_overflow() -> None:
    valid_w = encode_fp8_e4m3(np.ones((4, 4), dtype=np.float32))
    out = dequantize_fp8_e4m3(valid_w, 0.5)
    np.testing.assert_allclose(out, np.full((4, 4), 0.5, dtype=np.float32))

    # Missing, boolean, non-numeric, empty, or non-finite scales
    for bad_scale in (None, True, "1.0", np.array([], dtype=np.float32), np.nan, np.inf):
        with pytest.raises(ValueError):
            dequantize_fp8_e4m3(valid_w, bad_scale)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dequantize_fp8_e5m2(valid_w, bad_scale)  # type: ignore[arg-type]

    # Malformed weight dtypes or out-of-range uint8 codes
    for bad_w in (
        None,
        "weights",
        True,
        np.array([0.5, 1.0], dtype=np.float32),
        np.array([-1, 0], dtype=np.int32),
        np.array([0, 256], dtype=np.int32),
        np.array([True, False]),
    ):
        with pytest.raises(ValueError):
            dequantize_fp8_e4m3(bad_w, 1.0)  # type: ignore[arg-type]

    # Malformed block_size (including booleans and wrong arity)
    for bad_bs in ((0, 128), (-1, 128), (True, 128), (128,), "12", None):
        with pytest.raises(ValueError):
            dequantize_fp8_e4m3(valid_w, 1.0, block_size=bad_bs)  # type: ignore[arg-type]

    # Dequantization overflow to Inf is rejected
    max_e4m3 = np.array([[0x7E]], dtype=np.uint8)  # 448.0
    with pytest.raises(ValueError, match="overflowed"):
        dequantize_fp8_e4m3(max_e4m3, np.float32(1e38))

    max_e5m2 = np.array([[0x7B]], dtype=np.uint8)  # 57344.0
    with pytest.raises(ValueError, match="overflowed"):
        dequantize_fp8_e5m2(max_e5m2, np.float32(1e36))


def test_pack_q4_0_blocks_guards_boundaries_and_overflow() -> None:
    # Empty 2D array with valid last dim multiple of 32 returns empty bytes
    assert pack_q4_0_blocks(np.empty((0, 32), dtype=np.float32)) == b""

    # Valid all-zeros block packs into 18 bytes without division-by-zero
    packed_zero = pack_q4_0_blocks(np.zeros((1, 32), dtype=np.float32))
    assert len(packed_zero) == 18

    # 0D scalar, non-multiple of 32, non-finite inputs, and float16 scale overflow
    with pytest.raises(ValueError, match="at least 1D"):
        pack_q4_0_blocks(np.float32(1.0))
    with pytest.raises(ValueError, match="multiple of 32"):
        pack_q4_0_blocks(np.zeros((2, 30), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        pack_q4_0_blocks(np.full((1, 32), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        pack_q4_0_blocks(np.full((1, 32), np.inf, dtype=np.float32))
    with pytest.raises(ValueError, match="overflowed float16"):
        pack_q4_0_blocks(np.full((1, 32), 1e6, dtype=np.float32))


def test_stream_repack_fp8_validates_eagerly_before_iteration() -> None:
    valid_w = encode_fp8_e4m3(np.ones((4, 32), dtype=np.float32))

    # Validation happens immediately on call, not deferred to next()
    with pytest.raises(ValueError, match="missing"):
        stream_repack_fp8(valid_w, None)
    with pytest.raises(ValueError, match="2D"):
        stream_repack_fp8(np.zeros((32,), dtype=np.uint8), 1.0)
    with pytest.raises(ValueError, match="Unsupported"):
        stream_repack_fp8(valid_w, 1.0, target="invalid_fmt")
    for bad_chunk in (0, -4, True, "16"):
        with pytest.raises(ValueError, match="row_chunk"):
            stream_repack_fp8(valid_w, 1.0, row_chunk=bad_chunk)  # type: ignore[arg-type]

    # Empty 0-row matrix with valid scalar scale yields no chunks cleanly
    empty_w = np.empty((0, 32), dtype=np.uint8)
    assert list(stream_repack_fp8(empty_w, 1.0, target="float32")) == []

    # Valid streaming repack still works across targets
    chunks = list(stream_repack_fp8(valid_w, 0.25, target="q4_0", row_chunk=2))
    assert len(chunks) == 2
    assert all(isinstance(c, bytes) and len(c) == 36 for c in chunks)
