"""Unit tests for T1654: engine.ngram_ple strict typing, boundary guards, and buffer-bounds resilience."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from engine.ngram_ple import (
    MAX_NGRAM_N,
    MAX_PLE_BUCKETS,
    MAX_PLE_DIM,
    apply_ngram_ple,
    dequantize_ple_row,
    ngram_bucket,
    ple_row_stride,
    quantize_ple_table,
)


def test_ngram_bucket_determinism_padding_and_guards() -> None:
    # Empty token history pads with zeros deterministically
    b_empty = ngram_bucket([], n=3, buckets=64)
    b_zeros = ngram_bucket([0, 0, 0], n=3, buckets=64)
    assert b_empty == b_zeros
    assert 0 <= b_empty < 64

    # Accepts numpy integer token IDs
    assert ngram_bucket([np.int64(1), np.int32(2)], n=2, buckets=32) == ngram_bucket([1, 2], n=2, buckets=32)

    for bad_n in (0, -1, True, MAX_NGRAM_N + 1, "3"):
        with pytest.raises(ValueError, match="Invalid n-gram"):
            ngram_bucket([1, 2], n=bad_n, buckets=16)  # type: ignore[arg-type]

    for bad_buckets in (0, -4, True, MAX_PLE_BUCKETS + 1, "16"):
        with pytest.raises(ValueError, match="Invalid n-gram"):
            ngram_bucket([1, 2], n=2, buckets=bad_buckets)  # type: ignore[arg-type]

    for bad_prime in (0, -7, True):
        with pytest.raises(ValueError, match="prime"):
            ngram_bucket([1, 2], n=2, buckets=16, prime=bad_prime)  # type: ignore[arg-type]

    for bad_tokens in ("123", b"\x01\x02", None, 42):
        with pytest.raises(TypeError, match="tokens"):
            ngram_bucket(bad_tokens, n=2, buckets=16)  # type: ignore[arg-type]

    for bad_elem in ([1, True], [1, "2"], [1, 1.5], [1, None]):
        with pytest.raises(ValueError, match="Token ID"):
            ngram_bucket(bad_elem, n=2, buckets=16)  # type: ignore[arg-type]


def test_ple_row_stride_and_quantize_table_boundaries() -> None:
    assert ple_row_stride(0, "int8") == 4
    assert ple_row_stride(0, "int4") == 4
    assert ple_row_stride(7, "int8") == 11
    assert ple_row_stride(7, "int4") == 8

    for bad_dim in (-1, True, MAX_PLE_DIM + 1, "8"):
        with pytest.raises(ValueError, match="dim"):
            ple_row_stride(bad_dim, "int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported PLE"):
        ple_row_stride(8, "float16")

    # Empty 0-bucket and 0-dim tables pack cleanly
    packed_0, stride_0 = quantize_ple_table(np.empty((0, 8), dtype=np.float32), quant="int8")
    assert packed_0 == b"" and stride_0 == 12
    packed_zdim, stride_zdim = quantize_ple_table(np.empty((2, 0), dtype=np.float32), quant="int4")
    assert len(packed_zdim) == 8 and stride_zdim == 4

    # Non-2D, non-finite, and malformed table inputs rejected
    with pytest.raises(ValueError, match="2D PLE table"):
        quantize_ple_table(np.zeros((8,), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        quantize_ple_table(np.array([[1.0, np.nan]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        quantize_ple_table(np.array([[1.0, np.inf]], dtype=np.float32))
    with pytest.raises(ValueError):
        quantize_ple_table(None)  # type: ignore[arg-type]


def test_dequantize_ple_row_guards_truncation_corrupt_scale_and_overflow() -> None:
    # Odd dim int4 roundtrip works cleanly
    tbl = np.array([[0.5, -1.0, 0.25, 0.0, 1.5]], dtype=np.float32)
    packed, stride = quantize_ple_table(tbl, quant="int4")
    row = dequantize_ple_row(packed[:stride], dim=5, quant="int4")
    np.testing.assert_allclose(row, tbl[0], atol=0.35)

    # Zero-dim row decodes cleanly
    zero_row = dequantize_ple_row(struct.pack("<f", 1.0), dim=0, quant="int8")
    assert zero_row.shape == (0,)

    # Non-bytes buffer rejected
    with pytest.raises(TypeError, match="bytes-like"):
        dequantize_ple_row("not-bytes", dim=4)  # type: ignore[arg-type]

    # Truncated buffer rejected cleanly
    with pytest.raises(ValueError, match="too short"):
        dequantize_ple_row(b"\x00\x00", dim=4, quant="int8")

    # Corrupted NaN, Inf, and negative scales rejected
    for bad_scale in (float("nan"), float("inf"), -1.0):
        corrupt = struct.pack("<f", bad_scale) + b"\x01\x02\x03\x04"
        with pytest.raises(ValueError, match="Corrupted PLE row scale"):
            dequantize_ple_row(corrupt, dim=4, quant="int8")

    # Overflow during dequantization rejected
    overflow_row = struct.pack("<f", 1e38) + bytes([127, 0, 0, 0])
    with pytest.raises(ValueError, match="overflowed"):
        dequantize_ple_row(overflow_row, dim=4, quant="int8")


def test_apply_ngram_ple_buffer_bounds_and_shape_guards() -> None:
    rng = np.random.default_rng(1654)
    buckets, dim = 8, 6
    table = rng.normal(0.0, 0.5, size=(buckets, dim)).astype(np.float32)
    packed, stride = quantize_ple_table(table, quant="int8")
    hidden = np.ones((dim,), dtype=np.float32)

    out = apply_ngram_ple(hidden, [10, 20, 30], packed, stride, n=3, buckets=buckets, dim=dim, quant="int8")
    assert out.shape == (dim,)
    assert np.all(np.isfinite(out))

    # Undersized row_stride, buffer out-of-bounds, mismatched hidden dim, and non-finite hidden
    with pytest.raises(ValueError, match="row_stride"):
        apply_ngram_ple(hidden, [1, 2], packed, stride - 1, n=2, buckets=buckets, dim=dim)
    with pytest.raises(ValueError, match="row_stride"):
        apply_ngram_ple(hidden, [1, 2], packed, True, n=2, buckets=buckets, dim=dim)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out of bounds"):
        apply_ngram_ple(hidden, [1, 2], packed[:stride], stride, n=2, buckets=buckets, dim=dim)
    with pytest.raises(ValueError, match="last dimension"):
        apply_ngram_ple(np.ones((dim + 2,), dtype=np.float32), [1, 2], packed, stride, n=2, buckets=buckets, dim=dim)
    with pytest.raises(ValueError, match="non-finite"):
        apply_ngram_ple(np.full((dim,), np.nan, dtype=np.float32), [1, 2], packed, stride, n=2, buckets=buckets, dim=dim)
    with pytest.raises(TypeError, match="bytes-like"):
        apply_ngram_ple(hidden, [1, 2], None, stride, n=2, buckets=buckets, dim=dim)  # type: ignore[arg-type]
