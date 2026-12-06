"""T839.1: N-gram Embedding (PLE) deterministic hashing, Q4/Q8 table packing, and NumPy reference."""

import struct

import numpy as np

DEFAULT_PRIME = 1_000_003


def ngram_bucket(tokens: list[int], n: int, buckets: int, prime: int = DEFAULT_PRIME) -> int:
    """Deterministic polynomial rolling hash over the last `n` tokens, mapped to [0, buckets)."""
    if n < 1 or buckets < 1:
        raise ValueError(f"Invalid n-gram parameters: n={n}, buckets={buckets}")
    window = ([0] * max(0, n - len(tokens))) + [int(t) for t in tokens[-n:]]
    h = 0
    for tok in window:
        h = (h * prime + (tok & 0xFFFFFFFF) + 1) % buckets
    return int(h)


def ple_row_stride(dim: int, quant: str = "int8") -> int:
    """Byte stride of one quantized PLE row: 4-byte f32 scale + quantized payload."""
    if quant == "int8":
        return 4 + dim
    if quant == "int4":
        return 4 + (dim + 1) // 2
    raise ValueError(f"Unsupported PLE quantization: {quant!r}")


def quantize_ple_table(table: np.ndarray, quant: str = "int8") -> tuple[bytes, int]:
    """Pack a [buckets, dim] float32 table into compact per-row quantized bytes for OPFS storage."""
    arr = np.asarray(table, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D PLE table, got shape {arr.shape}")
    buckets, dim = arr.shape
    stride = ple_row_stride(dim, quant)
    out = bytearray(buckets * stride)
    for b in range(buckets):
        row = arr[b]
        max_abs = float(np.max(np.abs(row))) if dim > 0 else 0.0
        off = b * stride
        if quant == "int8":
            scale = max_abs / 127.0 if max_abs > 0.0 else 0.0
            struct.pack_into("<f", out, off, scale)
            q = np.clip(np.round(row / scale), -127, 127).astype(np.int8) if scale > 0.0 else np.zeros(dim, dtype=np.int8)
            out[off + 4 : off + 4 + dim] = q.tobytes()
        elif quant == "int4":
            scale = max_abs / 7.0 if max_abs > 0.0 else 0.0
            struct.pack_into("<f", out, off, scale)
            q = np.clip(np.round(row / scale), -8, 7).astype(np.int8) if scale > 0.0 else np.zeros(dim, dtype=np.int8)
            # Pack two signed int4 values (offset by +8 -> [0..15]) per byte: low nibble even, high nibble odd
            packed_len = (dim + 1) // 2
            for i in range(packed_len):
                lo = int(q[2 * i]) + 8
                hi = (int(q[2 * i + 1]) + 8) if (2 * i + 1) < dim else 8
                out[off + 4 + i] = (lo & 0xF) | ((hi & 0xF) << 4)
        else:
            raise ValueError(f"Unsupported PLE quantization: {quant!r}")
    return bytes(out), stride


def dequantize_ple_row(row_bytes: bytes, dim: int, quant: str = "int8") -> np.ndarray:
    """Decode one quantized PLE row back into float32 [dim]."""
    (scale,) = struct.unpack_from("<f", row_bytes, 0)
    if quant == "int8":
        q = np.frombuffer(row_bytes, dtype=np.int8, count=dim, offset=4).astype(np.float32)
        return (q * np.float32(scale)).astype(np.float32)
    if quant == "int4":
        raw = np.frombuffer(row_bytes, dtype=np.uint8, count=(dim + 1) // 2, offset=4)
        out = np.empty(dim, dtype=np.float32)
        s = np.float32(scale)
        for i in range(dim):
            byte = int(raw[i >> 1])
            nib = (byte & 0xF) if (i & 1) == 0 else ((byte >> 4) & 0xF)
            out[i] = np.float32(nib - 8) * s
        return out
    raise ValueError(f"Unsupported PLE quantization: {quant!r}")


def apply_ngram_ple(
    hidden: np.ndarray,
    tokens: list[int],
    packed: bytes,
    row_stride: int,
    *,
    n: int,
    buckets: int,
    dim: int,
    quant: str = "int8",
) -> np.ndarray:
    """Look up the N-gram PLE row for `tokens`, dequantize it, and add it to `hidden`."""
    bucket = ngram_bucket(tokens, n=n, buckets=buckets)
    start = bucket * row_stride
    row = dequantize_ple_row(packed[start : start + row_stride], dim=dim, quant=quant)
    return (np.asarray(hidden, dtype=np.float32) + row).astype(np.float32)
