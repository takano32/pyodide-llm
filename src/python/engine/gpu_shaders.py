"""T972.1: Canonical Python WGSL bundle verifier & CPU references for KV-Q8_0 and MLX4.

Reads static .wgsl sources deterministically (matching scripts/build_wgsl.py)
and provides exact Python/NumPy CPU reference implementations for kv-q8-0 and mlx4
quantization/dequantization without touching shaders/engine.ts key order.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

KV_Q8_0_BLOCK = 32
MLX4_DEFAULT_GROUP = 64


def load_static_wgsl_catalog(wgsl_dir: Path) -> list[tuple[str, str]]:
    """Load all static .wgsl files in deterministic sorted order."""
    entries: list[tuple[str, str]] = []
    for path in sorted(wgsl_dir.glob("*.wgsl")):
        entries.append((path.stem, path.read_text(encoding="utf-8")))
    return entries


def wgsl_catalog_digest(entries: Sequence[tuple[str, str]]) -> str:
    """Order-sensitive SHA-256 digest of (name, wgsl_source) pairs."""
    h = hashlib.sha256()
    for name, src in entries:
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(src.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def quantize_kv_q8_0_cpu(values: np.ndarray, block_size: int = KV_Q8_0_BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-block int8 quantization matching shaders/kv-q8-0.ts."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size % block_size != 0:
        raise ValueError(f"KV Q8_0 length {arr.size} must be a multiple of {block_size}")
    blocks = arr.reshape(-1, block_size)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float16)
    inv = np.where(scales.astype(np.float32) > 0.0, 1.0 / scales.astype(np.float32), 0.0)
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    return q.reshape(-1), scales


def dequantize_kv_q8_0_cpu(q: np.ndarray, scales: np.ndarray, block_size: int = KV_Q8_0_BLOCK) -> np.ndarray:
    """Dequantize KV Q8_0 blocks back to float32."""
    q_arr = np.asarray(q, dtype=np.int8).reshape(-1, block_size)
    sc = np.asarray(scales, dtype=np.float16).astype(np.float32)[:, None]
    return (q_arr.astype(np.float32) * sc).reshape(-1)


def dequantize_mlx4_cpu(
    packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int = MLX4_DEFAULT_GROUP,
) -> np.ndarray:
    """Affine 4-bit group dequantization (w = q * scale + bias) matching shaders/mlx4.ts."""
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    lo = (raw & 0x0F).astype(np.float32)
    hi = ((raw >> 4) & 0x0F).astype(np.float32)
    unpacked = np.empty(raw.size * 2, dtype=np.float32)
    unpacked[0::2] = lo
    unpacked[1::2] = hi
    groups = unpacked.reshape(-1, group_size)
    sc = np.asarray(scales, dtype=np.float32)[:, None]
    bi = np.asarray(biases, dtype=np.float32)[:, None]
    return (groups * sc + bi).reshape(-1)
