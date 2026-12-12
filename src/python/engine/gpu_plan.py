"""T972.2 / T1627: Canonical Python WebGPU load-time planning & float64 CPU references.

Provides float64 numerical references (matching src/runtime/gpu/reference.ts),
vision patch grid planning, and pipeline/layout selection linked to
engine.gpu_layouts (T951.1.1).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.gpu_layouts import layout_catalog_json

__all__ = [
    "plan_vision_patches",
    "reference_layer_norm_f64",
    "reference_matvec_f64",
    "reference_rms_norm_f64",
    "reference_softmax_f64",
    "select_gpu_pipelines",
]


def _as_finite_f64(value: ArrayLike, name: str, *, ndim: int | None = None) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {arr.ndim}D with shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def _validate_positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a positive finite number")
    numeric = float(value)
    if numeric <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return numeric


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def reference_rms_norm_f64(x: ArrayLike, weight: ArrayLike, eps: float = 1e-5) -> NDArray[np.float64]:
    """Float64 RMSNorm reference for WebGPU shader verification."""
    xf = _as_finite_f64(x, "x")
    wf = _as_finite_f64(weight, "weight")
    eps_f = _validate_positive_finite(eps, "eps")
    if xf.shape != wf.shape:
        raise ValueError(f"Shape mismatch: x {xf.shape} != weight {wf.shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        mean_sq = float(np.mean(xf * xf))
    if not math.isfinite(mean_sq):
        raise ValueError("Input magnitude overflows float64 RMSNorm computation")
    inv = 1.0 / math.sqrt(mean_sq + eps_f)
    out = xf * inv * wf
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("RMSNorm output overflowed float64 range")
    return out


def reference_layer_norm_f64(
    x: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike | None = None,
    eps: float = 1e-5,
) -> NDArray[np.float64]:
    """Float64 LayerNorm reference for WebGPU shader verification."""
    xf = _as_finite_f64(x, "x")
    wf = _as_finite_f64(weight, "weight")
    eps_f = _validate_positive_finite(eps, "eps")
    if xf.shape != wf.shape:
        raise ValueError(f"Shape mismatch: x {xf.shape} != weight {wf.shape}")
    bf: NDArray[np.float64] | None = None
    if bias is not None:
        bf = _as_finite_f64(bias, "bias")
        if bf.shape != xf.shape:
            raise ValueError(f"Shape mismatch: x {xf.shape} != bias {bf.shape}")
    mean = float(np.mean(xf))
    with np.errstate(over="ignore", invalid="ignore"):
        centered = xf - mean
        var = float(np.mean(centered * centered))
    if not math.isfinite(var):
        raise ValueError("Input magnitude overflows float64 LayerNorm computation")
    out = centered / math.sqrt(var + eps_f) * wf
    if bf is not None:
        out = out + bf
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("LayerNorm output overflowed float64 range")
    return out


def reference_matvec_f64(weight: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Float64 matrix-vector multiply reference."""
    wf = _as_finite_f64(weight, "weight", ndim=2)
    xf = _as_finite_f64(x, "x", ndim=1)
    if wf.shape[1] != xf.shape[0]:
        raise ValueError(f"Inner dimension mismatch: weight {wf.shape} cannot multiply x {xf.shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(wf @ xf, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Matrix-vector product overflowed float64 range")
    return out


def reference_softmax_f64(x: ArrayLike) -> NDArray[np.float64]:
    """Numerically stable float64 softmax reference."""
    xf = _as_finite_f64(x, "x")
    shifted = xf - float(np.max(xf))
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("Softmax normalization denominator is non-finite or non-positive")
    return np.asarray(exps / denom, dtype=np.float64)


def plan_vision_patches(
    *,
    width: int,
    height: int,
    patch_size: int,
    merge_size: int = 1,
    max_patches: int | None = None,
) -> dict[str, int]:
    """Compute ViT patch grid dimensions and merged visual token count."""
    w = _validate_positive_int(width, "width")
    h = _validate_positive_int(height, "height")
    p = _validate_positive_int(patch_size, "patch_size")
    m = _validate_positive_int(merge_size, "merge_size")
    limit = _validate_positive_int(max_patches, "max_patches") if max_patches is not None else None

    grid_w = max(1, w // p)
    grid_h = max(1, h // p)
    raw_patches = grid_w * grid_h
    if limit is not None and raw_patches > limit:
        raise ValueError(f"Patch count {raw_patches} ({grid_w}x{grid_h}) exceeds max_patches limit {limit}")
    merged_tokens = max(1, (grid_w // m) * (grid_h // m))
    return {
        "grid_w": grid_w,
        "grid_h": grid_h,
        "raw_patches": raw_patches,
        "merged_tokens": merged_tokens,
    }


def select_gpu_pipelines(
    *,
    dp4a: bool,
    subgroups: bool,
    moe: bool = False,
    sparse_attn: bool = False,
    mxfp4: bool = False,
) -> dict[str, Any]:
    """Select canonical pipeline families and bind-group layout keys from T951.1.1 SSOT."""
    use_dp4a = _validate_bool(dp4a, "dp4a")
    use_subgroups = _validate_bool(subgroups, "subgroups")
    use_moe = _validate_bool(moe, "moe")
    use_sparse = _validate_bool(sparse_attn, "sparse_attn")
    use_mxfp4 = _validate_bool(mxfp4, "mxfp4")

    layouts = {str(entry["name"]): entry for entry in layout_catalog_json()}
    selected = ["rmsnorm", "rope", "flash_vec", "sample"]
    selected.append("fused_dp4a_matvec" if use_dp4a else "fused_matvec")
    if use_moe:
        selected.append("moe_router_topk")
    if use_sparse:
        selected.append("sparse_flash_attn")
    if use_mxfp4:
        selected.append("mxfp4_matvec")
    return {
        "pipelines": selected,
        "subgroups": use_subgroups,
        "layout_keys": sorted(layouts.keys()),
    }
