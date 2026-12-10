"""T956.2: AWQ and GPTQ 4-bit int32-packed safetensors unpacker, dequantizer, and repacker.

Supports:
- AWQ 4-bit (GEMM pack order [0, 2, 4, 6, 1, 3, 5, 7], arbitrary group_size e.g. 128/64)
- GPTQ 4-bit (sequential order [0..7], qzeros + 1 offset, arbitrary group_size e.g. 128/64, optional desc_act g_idx)
- Streaming repack into int8, mxfp4, q4_0, float16, or float32
"""
from __future__ import annotations

import numpy as np
from engine.packing import quantize as quantize_int8

from convert.fp8 import pack_q4_0_blocks
from convert.mxfp4 import pack_mxfp4_interleaved

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
SUPPORTED_BITS = (4,)


def _check_bits(bits: int) -> None:
    if isinstance(bits, bool) or bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported quantization bit width {bits!r}; only 4-bit AWQ/GPTQ is supported.")


def _check_required(name: str, arr: np.ndarray | None) -> np.ndarray:
    if arr is None:
        raise ValueError(f"Missing required quantized tensor: {name}.")
    out = np.asarray(arr)
    if out.size == 0:
        raise ValueError(f"Quantized tensor {name} is empty.")
    return out


def unpack_awq_int32(packed: np.ndarray) -> np.ndarray:
    """Unpack AWQ int32 array `(R, C // 8)` into uint8 4-bit values `(R, C)` using AWQ_ORDER."""
    p = np.asarray(packed, dtype=np.int32).view(np.uint32)
    if p.ndim != 2:
        raise ValueError(f"AWQ packed tensor must be 2D, got shape {p.shape}.")
    rows, cols_packed = p.shape
    out = np.empty((rows, cols_packed, 8), dtype=np.uint8)
    for logical_idx, nibble_pos in enumerate(AWQ_ORDER):
        out[:, :, logical_idx] = ((p >> np.uint32(4 * nibble_pos)) & np.uint32(0x0F)).astype(np.uint8)
    return out.reshape(rows, cols_packed * 8)


def pack_awq_int32(values_u4: np.ndarray) -> np.ndarray:
    """Pack uint8 4-bit values `(R, C)` (C multiple of 8) into AWQ int32 `(R, C // 8)`."""
    v = np.asarray(values_u4, dtype=np.uint8)
    if v.ndim != 2 or v.shape[1] % 8 != 0:
        raise ValueError(f"AWQ values must be 2D with columns divisible by 8, got shape {v.shape}.")
    rows, cols = v.shape
    grouped = (v & np.uint8(0x0F)).reshape(rows, cols // 8, 8).astype(np.uint32)
    packed = np.zeros((rows, cols // 8), dtype=np.uint32)
    for logical_idx, nibble_pos in enumerate(AWQ_ORDER):
        packed |= grouped[:, :, logical_idx] << np.uint32(4 * nibble_pos)
    return packed.view(np.int32)


def dequantize_awq_4bit(
    qweight: np.ndarray | None,
    qzeros: np.ndarray | None,
    scales: np.ndarray | None,
    *,
    group_size: int = 128,
    bits: int = 4,
    transpose: bool = True,
) -> np.ndarray:
    """Dequantize AWQ 4-bit `(qweight, qzeros, scales)` into float32.

    By default returns `(out_features, in_features)` matching linear layer weight layout (`transpose=True`).
    """
    _check_bits(bits)
    qw = _check_required("qweight", qweight)
    qz = _check_required("qzeros", qzeros)
    sc = _check_required("scales", scales).astype(np.float32, copy=False)
    if not np.all(np.isfinite(sc)):
        raise ValueError("AWQ scales contain non-finite values.")
    if group_size <= 0:
        raise ValueError(f"AWQ group_size must be positive, got {group_size}.")

    w_u4 = unpack_awq_int32(qw)  # (in_features, out_features)
    z_u4 = unpack_awq_int32(qz)  # (n_groups, out_features)
    in_features, out_features = w_u4.shape
    if in_features % group_size != 0:
        raise ValueError(f"AWQ in_features ({in_features}) must be divisible by group_size ({group_size}).")
    n_groups = in_features // group_size
    if z_u4.shape != (n_groups, out_features):
        raise ValueError(f"AWQ qzeros unpacked shape {z_u4.shape} does not match {(n_groups, out_features)}.")
    if sc.shape != (n_groups, out_features):
        raise ValueError(f"AWQ scales shape {sc.shape} does not match {(n_groups, out_features)}.")

    w_grouped = w_u4.reshape(n_groups, group_size, out_features).astype(np.float32)
    deq = (w_grouped - z_u4[:, None, :].astype(np.float32)) * sc[:, None, :]
    mat = deq.reshape(in_features, out_features)
    return np.ascontiguousarray(mat.T if transpose else mat, dtype=np.float32)


def unpack_gptq_qweight(qweight: np.ndarray) -> np.ndarray:
    """Unpack GPTQ int32 qweight `(in_features // 8, out_features)` into uint8 `(in_features, out_features)`."""
    p = np.asarray(qweight, dtype=np.int32).view(np.uint32)
    if p.ndim != 2:
        raise ValueError(f"GPTQ qweight must be 2D, got shape {p.shape}.")
    rows_packed, out_features = p.shape
    out = np.empty((rows_packed, 8, out_features), dtype=np.uint8)
    for k in range(8):
        out[:, k, :] = ((p >> np.uint32(4 * k)) & np.uint32(0x0F)).astype(np.uint8)
    return out.reshape(rows_packed * 8, out_features)


def pack_gptq_qweight(values_u4: np.ndarray) -> np.ndarray:
    """Pack uint8 4-bit `(in_features, out_features)` into GPTQ int32 `(in_features // 8, out_features)`."""
    v = np.asarray(values_u4, dtype=np.uint8)
    if v.ndim != 2 or v.shape[0] % 8 != 0:
        raise ValueError(f"GPTQ values must be 2D with rows divisible by 8, got shape {v.shape}.")
    in_features, out_features = v.shape
    grouped = (v & np.uint8(0x0F)).reshape(in_features // 8, 8, out_features).astype(np.uint32)
    packed = np.zeros((in_features // 8, out_features), dtype=np.uint32)
    for k in range(8):
        packed |= grouped[:, k, :] << np.uint32(4 * k)
    return packed.view(np.int32)


def unpack_gptq_qzeros(qzeros: np.ndarray, *, zero_offset: int = 1) -> np.ndarray:
    """Unpack GPTQ int32 qzeros `(n_groups, out_features // 8)` into uint8 `(n_groups, out_features)`."""
    p = np.asarray(qzeros, dtype=np.int32).view(np.uint32)
    if p.ndim != 2:
        raise ValueError(f"GPTQ qzeros must be 2D, got shape {p.shape}.")
    n_groups, cols_packed = p.shape
    out = np.empty((n_groups, cols_packed, 8), dtype=np.uint8)
    for k in range(8):
        out[:, :, k] = ((p >> np.uint32(4 * k)) & np.uint32(0x0F)).astype(np.uint8) + np.uint8(zero_offset)
    return out.reshape(n_groups, cols_packed * 8)


def pack_gptq_qzeros(zeros: np.ndarray, *, zero_offset: int = 1) -> np.ndarray:
    """Pack uint8 zero-points `(n_groups, out_features)` into GPTQ int32 `(n_groups, out_features // 8)`."""
    z = np.asarray(zeros, dtype=np.int32)
    if z.ndim != 2 or z.shape[1] % 8 != 0:
        raise ValueError(f"GPTQ zeros must be 2D with columns divisible by 8, got shape {z.shape}.")
    n_groups, out_features = z.shape
    stored = ((z - zero_offset) & 0x0F).reshape(n_groups, out_features // 8, 8).astype(np.uint32)
    packed = np.zeros((n_groups, out_features // 8), dtype=np.uint32)
    for k in range(8):
        packed |= stored[:, :, k] << np.uint32(4 * k)
    return packed.view(np.int32)


def dequantize_gptq_4bit(
    qweight: np.ndarray | None,
    qzeros: np.ndarray | None,
    scales: np.ndarray | None,
    *,
    group_size: int = 128,
    g_idx: np.ndarray | None = None,
    bits: int = 4,
    zero_offset: int = 1,
    transpose: bool = True,
) -> np.ndarray:
    """Dequantize GPTQ 4-bit `(qweight, qzeros, scales, optional g_idx)` into float32.

    Handles both standard sequential groups (`g_idx=None`) and `desc_act` permuted group indices (`g_idx`).
    Returns `(out_features, in_features)` when `transpose=True` (default).
    """
    _check_bits(bits)
    qw = _check_required("qweight", qweight)
    qz = _check_required("qzeros", qzeros)
    sc = _check_required("scales", scales).astype(np.float32, copy=False)
    if not np.all(np.isfinite(sc)):
        raise ValueError("GPTQ scales contain non-finite values.")
    if group_size <= 0:
        raise ValueError(f"GPTQ group_size must be positive, got {group_size}.")

    w_u4 = unpack_gptq_qweight(qw)  # (in_features, out_features)
    z_u4 = unpack_gptq_qzeros(qz, zero_offset=zero_offset)  # (n_groups, out_features)
    in_features, out_features = w_u4.shape
    if in_features % group_size != 0:
        raise ValueError(f"GPTQ in_features ({in_features}) must be divisible by group_size ({group_size}).")
    n_groups = in_features // group_size
    if z_u4.shape != (n_groups, out_features):
        raise ValueError(f"GPTQ qzeros unpacked shape {z_u4.shape} does not match {(n_groups, out_features)}.")
    if sc.shape != (n_groups, out_features):
        raise ValueError(f"GPTQ scales shape {sc.shape} does not match {(n_groups, out_features)}.")

    if g_idx is not None:
        g = np.asarray(g_idx, dtype=np.int64)
        if g.shape != (in_features,):
            raise ValueError(f"GPTQ g_idx shape {g.shape} does not match in_features ({in_features},).")
        if np.any(g < 0) or np.any(g >= n_groups):
            raise ValueError(f"GPTQ g_idx values must be in [0, {n_groups - 1}].")
        row_zeros = z_u4[g].astype(np.float32)
        row_scales = sc[g]
        mat = (w_u4.astype(np.float32) - row_zeros) * row_scales
    else:
        w_grouped = w_u4.reshape(n_groups, group_size, out_features).astype(np.float32)
        mat = ((w_grouped - z_u4[:, None, :].astype(np.float32)) * sc[:, None, :]).reshape(in_features, out_features)

    return np.ascontiguousarray(mat.T if transpose else mat, dtype=np.float32)


def repack_weight_matrix(weight_f32: np.ndarray, *, target: str = "int8") -> bytes | tuple[np.ndarray, np.ndarray]:
    """Repack a dequantized 2D float32 weight matrix into int8, mxfp4, q4_0, float16, or float32."""
    w = np.asarray(weight_f32, dtype=np.float32)
    if target == "int8":
        return quantize_int8(w)
    if target == "mxfp4":
        return pack_mxfp4_interleaved(w)
    if target in ("q4_0", "q4_k"):
        return pack_q4_0_blocks(w)
    if target == "float16":
        return w.astype(np.float16).tobytes()
    if target == "float32":
        return w.astype(np.float32).tobytes()
    raise ValueError(f"Unsupported repack target {target!r}.")
