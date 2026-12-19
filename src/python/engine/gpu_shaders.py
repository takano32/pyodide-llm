"""T972.1 / T1628: Canonical Python WGSL bundle verifier & CPU references for KV-Q8_0 and MLX4.

Reads static .wgsl sources deterministically (matching scripts/build_wgsl.py)
and provides exact Python/NumPy CPU reference implementations for kv-q8-0 and mlx4
quantization/dequantization without touching shaders/engine.ts key order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, TypeGuard, cast

import numpy as np
import numpy.typing as npt

KV_Q8_0_BLOCK: Final[int] = 32
MLX4_DEFAULT_GROUP: Final[int] = 64
MAX_WGSL_FILE_BYTES: Final[int] = 4 * 1024 * 1024  # 4 MiB per static WGSL source file

__all__ = [
    "KV_Q8_0_BLOCK",
    "MAX_WGSL_FILE_BYTES",
    "MLX4_DEFAULT_GROUP",
    "dequantize_kv_q8_0_cpu",
    "dequantize_mlx4_cpu",
    "load_static_wgsl_catalog",
    "quantize_kv_q8_0_cpu",
    "wgsl_catalog_digest",
]


def _is_valid_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_int(value: object, name: str) -> int:
    if not _is_valid_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _as_numeric_f32(values: object, name: str) -> npt.NDArray[np.float32]:
    if values is None or isinstance(values, (bool, str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be a numeric array-like, got {type(cast(object, values)).__name__}.")
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{name} must have numeric dtype, got {arr.dtype}.")
    return arr.astype(np.float32, copy=False)


def _as_int_range(values: object, name: str, lo: int, hi: int, target_dtype: npt.DTypeLike) -> npt.NDArray[Any]:
    if values is None or isinstance(values, (bool, str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be an integer array-like, got {type(cast(object, values)).__name__}.")
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {arr.dtype}.")
    if arr.size > 0 and (int(np.min(arr)) < lo or int(np.max(arr)) > hi):
        raise ValueError(f"{name} values must be within [{lo}, {hi}].")
    return arr.astype(target_dtype, copy=False)


def load_static_wgsl_catalog(wgsl_dir: Path | str) -> list[tuple[str, str]]:
    """Load all static .wgsl files in deterministic sorted order."""
    raw_wgsl_dir = cast(object, wgsl_dir)
    if not isinstance(raw_wgsl_dir, (Path, str)):
        raise TypeError(f"wgsl_dir must be a Path or str, got {type(wgsl_dir).__name__}.")
    root = Path(wgsl_dir)
    if not root.exists():
        raise FileNotFoundError(f"WGSL directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"WGSL path is not a directory: {root}")

    entries: list[tuple[str, str]] = []
    for path in sorted(root.glob("*.wgsl")):
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_WGSL_FILE_BYTES:
            raise ValueError(
                f"WGSL file {path.name!r} exceeds MAX_WGSL_FILE_BYTES ({size} > {MAX_WGSL_FILE_BYTES})."
            )
        try:
            source = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"WGSL file {path.name!r} is not valid UTF-8.") from exc
        entries.append((path.stem, source))
    return entries


def wgsl_catalog_digest(entries: Sequence[tuple[str, str]]) -> str:
    """Order-sensitive SHA-256 digest of (name, wgsl_source) pairs."""
    raw_entries = cast(object, entries)
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes, bytearray)):
        raise TypeError(f"entries must be a sequence of (name, source) pairs, got {type(entries).__name__}.")
    h = hashlib.sha256()
    for item in entries:
        raw_item = cast(object, item)
        if (
            not isinstance(raw_item, Sequence)
            or isinstance(raw_item, (str, bytes, bytearray))
            or len(item) != 2
        ):
            raise ValueError(f"Each catalog entry must be a (name, source) pair, got {item!r}.")
        name, src = item[0], item[1]
        raw_name = cast(object, name)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"WGSL entry name must be a non-empty string, got {name!r}.")
        raw_src = cast(object, src)
        if not isinstance(raw_src, str):
            raise ValueError(f"WGSL entry source for {name!r} must be a string, got {type(src).__name__}.")
        if "\x00" in name or "\x00" in src:
            raise ValueError(f"WGSL entry {name!r} must not contain NUL bytes.")
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(src.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def quantize_kv_q8_0_cpu(
    values: npt.ArrayLike,
    block_size: int = KV_Q8_0_BLOCK,
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float16]]:
    """Symmetric per-block int8 quantization matching shaders/kv-q8-0.ts."""
    bs = _validate_positive_int(block_size, "block_size")
    arr = _as_numeric_f32(values, "KV Q8_0 values").reshape(-1)
    if arr.size % bs != 0:
        raise ValueError(f"KV Q8_0 length {arr.size} must be a multiple of {bs}")
    if arr.size == 0:
        return np.empty((0,), dtype=np.int8), np.empty((0,), dtype=np.float16)
    if not np.all(np.isfinite(arr)):
        raise ValueError("KV Q8_0 values contain non-finite entries (NaN/Inf).")
    blocks = arr.reshape(-1, bs)
    max_abs = np.max(np.abs(blocks), axis=1)
    with np.errstate(over="ignore"):
        scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    if not np.all(np.isfinite(scales_f32)):
        raise ValueError("KV Q8_0 block scale overflowed float16 range.")
    inv = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0.0)
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    return q.reshape(-1), scales


def dequantize_kv_q8_0_cpu(
    q: npt.ArrayLike,
    scales: npt.ArrayLike,
    block_size: int = KV_Q8_0_BLOCK,
) -> npt.NDArray[np.float32]:
    """Dequantize KV Q8_0 blocks back to float32."""
    bs = _validate_positive_int(block_size, "block_size")
    q_flat = _as_int_range(q, "KV Q8_0 q", -128, 127, np.int8).reshape(-1)
    if q_flat.size % bs != 0:
        raise ValueError(f"KV Q8_0 length {q_flat.size} must be a multiple of {bs}")
    n_blocks = q_flat.size // bs
    sc_f32 = _as_numeric_f32(scales, "KV Q8_0 scales").reshape(-1)
    if sc_f32.size != n_blocks:
        raise ValueError(f"KV Q8_0 scales length {sc_f32.size} does not match block count {n_blocks}.")
    if n_blocks == 0:
        return np.empty((0,), dtype=np.float32)
    if not np.all(np.isfinite(sc_f32)):
        raise ValueError("KV Q8_0 scales contain non-finite values (NaN/Inf).")
    with np.errstate(over="ignore"):
        sc = sc_f32.astype(np.float16).astype(np.float32)[:, None]
        if not np.all(np.isfinite(sc)):
            raise ValueError("KV Q8_0 scales overflowed float16 range.")
        out = (q_flat.reshape(-1, bs).astype(np.float32) * sc).reshape(-1)
    if not np.all(np.isfinite(out)):
        raise ValueError("KV Q8_0 dequantization overflowed to non-finite values.")
    return out


def dequantize_mlx4_cpu(
    packed: npt.ArrayLike,
    scales: npt.ArrayLike,
    biases: npt.ArrayLike,
    group_size: int = MLX4_DEFAULT_GROUP,
) -> npt.NDArray[np.float32]:
    """Affine 4-bit group dequantization (w = q * scale + bias) matching shaders/mlx4.ts."""
    gs = _validate_positive_int(group_size, "group_size")
    if gs % 2 != 0:
        raise ValueError(f"MLX4 group_size must be an even positive integer, got {gs}.")
    raw = _as_int_range(packed, "MLX4 packed", 0, 255, np.uint8).reshape(-1)
    n_vals = raw.size * 2
    if n_vals % gs != 0:
        raise ValueError(f"MLX4 unpacked length {n_vals} must be a multiple of group_size {gs}.")
    n_groups = n_vals // gs
    sc_flat = _as_numeric_f32(scales, "MLX4 scales").reshape(-1)
    bi_flat = _as_numeric_f32(biases, "MLX4 biases").reshape(-1)
    if sc_flat.size != n_groups or bi_flat.size != n_groups:
        raise ValueError(
            f"MLX4 scales ({sc_flat.size}) and biases ({bi_flat.size}) must match group count {n_groups}."
        )
    if n_groups == 0:
        return np.empty((0,), dtype=np.float32)
    if not np.all(np.isfinite(sc_flat)) or not np.all(np.isfinite(bi_flat)):
        raise ValueError("MLX4 scales and biases must be finite.")
    lo = (raw & 0x0F).astype(np.float32)
    hi = ((raw >> 4) & 0x0F).astype(np.float32)
    unpacked = np.empty(n_vals, dtype=np.float32)
    unpacked[0::2] = lo
    unpacked[1::2] = hi
    groups = unpacked.reshape(-1, gs)
    with np.errstate(over="ignore"):
        out = (groups * sc_flat[:, None] + bi_flat[:, None]).reshape(-1)
    if not np.all(np.isfinite(out)):
        raise ValueError("MLX4 dequantization overflowed to non-finite values.")
    return out
