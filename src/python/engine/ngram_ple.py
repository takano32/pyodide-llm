"""T839.1 / T1654: N-gram Embedding (PLE) deterministic hashing, Q4/Q8 table packing, and NumPy reference."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

DEFAULT_PRIME: Final[int] = 1_000_003
VALID_PLE_QUANTS: Final[frozenset[str]] = frozenset({"int8", "int4"})
MAX_PLE_DIM: Final[int] = 65_536
MAX_PLE_BUCKETS: Final[int] = 16_777_216
MAX_NGRAM_N: Final[int] = 64

PleQuant = Literal["int8", "int4"]

__all__ = [
    "DEFAULT_PRIME",
    "MAX_NGRAM_N",
    "MAX_PLE_BUCKETS",
    "MAX_PLE_DIM",
    "PleQuant",
    "VALID_PLE_QUANTS",
    "apply_ngram_ple",
    "dequantize_ple_row",
    "ngram_bucket",
    "ple_row_stride",
    "quantize_ple_table",
]


def _is_valid_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _as_numeric_f32(values: object, name: str) -> npt.NDArray[np.float32]:
    if values is None or isinstance(values, (bool, str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be a numeric array-like, got {type(values).__name__}.")
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{name} must have numeric dtype, got {arr.dtype}.")
    return arr.astype(np.float32, copy=False)


def _as_buffer(data: object, name: str) -> memoryview:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be bytes-like, got {type(data).__name__}.")
    return memoryview(data)


def ngram_bucket(tokens: Sequence[int], n: int, buckets: int, prime: int = DEFAULT_PRIME) -> int:
    """Deterministic polynomial rolling hash over the last `n` tokens, mapped to [0, buckets)."""
    if not _is_valid_int(n) or n < 1 or n > MAX_NGRAM_N:
        raise ValueError(f"Invalid n-gram parameters: n={n!r}, buckets={buckets!r}")
    if not _is_valid_int(buckets) or buckets < 1 or buckets > MAX_PLE_BUCKETS:
        raise ValueError(f"Invalid n-gram parameters: n={n!r}, buckets={buckets!r}")
    if not _is_valid_int(prime) or prime < 1:
        raise ValueError(f"Invalid n-gram prime: {prime!r}")
    if not isinstance(tokens, Sequence) or isinstance(tokens, (str, bytes, bytearray)):
        raise TypeError(f"tokens must be a sequence of integers, got {type(tokens).__name__}.")

    n_int = int(n)
    buckets_int = int(buckets)
    prime_int = int(prime)
    tail = tokens[-n_int:]
    coerced: list[int] = []
    for tok in tail:
        if not _is_valid_int(tok):
            raise ValueError(f"Token ID must be an integer, got {tok!r}.")
        coerced.append(int(tok))

    window = ([0] * max(0, n_int - len(coerced))) + coerced
    h = 0
    for tok in window:
        h = (h * prime_int + (tok & 0xFFFFFFFF) + 1) % buckets_int
    return int(h)


def ple_row_stride(dim: int, quant: str = "int8") -> int:
    """Byte stride of one quantized PLE row: 4-byte f32 scale + quantized payload."""
    if not _is_valid_int(dim) or dim < 0 or dim > MAX_PLE_DIM:
        raise ValueError(f"PLE dim must be an integer in [0, {MAX_PLE_DIM}], got {dim!r}.")
    dim_int = int(dim)
    if quant == "int8":
        return 4 + dim_int
    if quant == "int4":
        return 4 + (dim_int + 1) // 2
    raise ValueError(f"Unsupported PLE quantization: {quant!r}")


def quantize_ple_table(table: npt.ArrayLike, quant: str = "int8") -> tuple[bytes, int]:
    """Pack a [buckets, dim] float32 table into compact per-row quantized bytes for OPFS storage."""
    arr = _as_numeric_f32(table, "PLE table")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D PLE table, got shape {arr.shape}")
    buckets, dim = arr.shape
    if buckets > MAX_PLE_BUCKETS:
        raise ValueError(f"PLE buckets {buckets} exceeds MAX_PLE_BUCKETS ({MAX_PLE_BUCKETS}).")
    stride = ple_row_stride(dim, quant)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("PLE table contains non-finite values (NaN/Inf).")
    out = bytearray(buckets * stride)
    for b in range(buckets):
        row = arr[b]
        max_abs = float(np.max(np.abs(row))) if dim > 0 else 0.0
        off = b * stride
        if quant == "int8":
            scale = max_abs / 127.0 if max_abs > 0.0 else 0.0
            struct.pack_into("<f", out, off, scale)
            q = (
                np.clip(np.round(row / scale), -127, 127).astype(np.int8)
                if scale > 0.0
                else np.zeros(dim, dtype=np.int8)
            )
            out[off + 4 : off + 4 + dim] = q.tobytes()
        elif quant == "int4":
            scale = max_abs / 7.0 if max_abs > 0.0 else 0.0
            struct.pack_into("<f", out, off, scale)
            q = (
                np.clip(np.round(row / scale), -8, 7).astype(np.int8)
                if scale > 0.0
                else np.zeros(dim, dtype=np.int8)
            )
            # Pack two signed int4 values (offset by +8 -> [0..15]) per byte: low nibble even, high nibble odd
            packed_len = (dim + 1) // 2
            for i in range(packed_len):
                lo = int(q[2 * i]) + 8
                hi = (int(q[2 * i + 1]) + 8) if (2 * i + 1) < dim else 8
                out[off + 4 + i] = (lo & 0xF) | ((hi & 0xF) << 4)
        else:
            raise ValueError(f"Unsupported PLE quantization: {quant!r}")
    return bytes(out), stride


def dequantize_ple_row(
    row_bytes: bytes | bytearray | memoryview,
    dim: int,
    quant: str = "int8",
) -> npt.NDArray[np.float32]:
    """Decode one quantized PLE row back into float32 [dim]."""
    buf = _as_buffer(row_bytes, "row_bytes")
    expected_stride = ple_row_stride(dim, quant)
    if len(buf) < expected_stride:
        raise ValueError(f"PLE row buffer too short: expected at least {expected_stride} bytes, got {len(buf)}.")
    (scale,) = struct.unpack_from("<f", buf, 0)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"Corrupted PLE row scale: {scale!r}.")
    dim_int = int(dim)
    if dim_int == 0:
        return np.empty(0, dtype=np.float32)
    if quant == "int8":
        q = np.frombuffer(buf, dtype=np.int8, count=dim_int, offset=4).astype(np.float32)
        with np.errstate(over="ignore"):
            out = (q * np.float32(scale)).astype(np.float32)
    elif quant == "int4":
        raw = np.frombuffer(buf, dtype=np.uint8, count=(dim_int + 1) // 2, offset=4)
        out = np.empty(dim_int, dtype=np.float32)
        s = np.float32(scale)
        with np.errstate(over="ignore"):
            for i in range(dim_int):
                byte = int(raw[i >> 1])
                nib = (byte & 0xF) if (i & 1) == 0 else ((byte >> 4) & 0xF)
                out[i] = np.float32(nib - 8) * s
    else:
        raise ValueError(f"Unsupported PLE quantization: {quant!r}")
    if not np.all(np.isfinite(out)):
        raise ValueError("PLE row dequantization overflowed to non-finite values.")
    return out


def apply_ngram_ple(
    hidden: npt.ArrayLike,
    tokens: Sequence[int],
    packed: bytes | bytearray | memoryview,
    row_stride: int,
    *,
    n: int,
    buckets: int,
    dim: int,
    quant: str = "int8",
) -> npt.NDArray[np.float32]:
    """Look up the N-gram PLE row for `tokens`, dequantize it, and add it to `hidden`."""
    buf = _as_buffer(packed, "packed")
    expected_stride = ple_row_stride(dim, quant)
    if not _is_valid_int(row_stride) or int(row_stride) < expected_stride:
        raise ValueError(
            f"row_stride must be an integer >= {expected_stride}, got {row_stride!r}."
        )
    stride_int = int(row_stride)
    h_arr = _as_numeric_f32(hidden, "hidden")
    if h_arr.ndim == 0 or h_arr.shape[-1] != int(dim):
        raise ValueError(f"hidden last dimension must equal dim ({dim}), got shape {h_arr.shape}.")
    if h_arr.size > 0 and not np.all(np.isfinite(h_arr)):
        raise ValueError("hidden contains non-finite values (NaN/Inf).")

    bucket = ngram_bucket(tokens, n=n, buckets=buckets)
    start = bucket * stride_int
    end = start + stride_int
    if end > len(buf):
        raise ValueError(
            f"PLE buffer out of bounds: bucket {bucket} requires bytes [{start}, {end}), buffer length is {len(buf)}."
        )
    row = dequantize_ple_row(buf[start:end], dim=dim, quant=quant)
    with np.errstate(over="ignore"):
        out = (h_arr + row).astype(np.float32)
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError("apply_ngram_ple addition overflowed to non-finite values.")
    return out
