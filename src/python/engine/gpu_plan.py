"""T972.2: Canonical Python WebGPU load-time planning & float64 CPU references.

Provides float64 numerical references (matching src/runtime/gpu/reference.ts),
vision patch grid planning, and pipeline/layout selection linked to
engine.gpu_layouts (T951.1.1).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from engine.gpu_layouts import layout_catalog_json


def reference_rms_norm_f64(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Float64 RMSNorm reference for WebGPU shader verification."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    inv = 1.0 / math.sqrt(float(np.mean(xf * xf)) + eps)
    return xf * inv * wf


def reference_layer_norm_f64(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Float64 LayerNorm reference for WebGPU shader verification."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    mean = float(np.mean(xf))
    var = float(np.mean((xf - mean) ** 2))
    out = (xf - mean) / math.sqrt(var + eps) * wf
    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float64)
    return out


def reference_matvec_f64(weight: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Float64 matrix-vector multiply reference."""
    return np.asarray(weight, dtype=np.float64) @ np.asarray(x, dtype=np.float64)


def reference_softmax_f64(x: np.ndarray) -> np.ndarray:
    """Numerically stable float64 softmax reference."""
    xf = np.asarray(x, dtype=np.float64)
    shifted = xf - float(np.max(xf))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def plan_vision_patches(
    *,
    width: int,
    height: int,
    patch_size: int,
    merge_size: int = 1,
) -> dict[str, int]:
    """Compute ViT patch grid dimensions and merged visual token count."""
    if patch_size <= 0 or merge_size <= 0:
        raise ValueError("patch_size and merge_size must be positive")
    grid_w = max(1, width // patch_size)
    grid_h = max(1, height // patch_size)
    raw_patches = grid_w * grid_h
    merged_tokens = max(1, (grid_w // merge_size) * (grid_h // merge_size))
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
    layouts = {str(entry["name"]): entry for entry in layout_catalog_json()}
    selected = ["rmsnorm", "rope", "flash_vec", "sample"]
    selected.append("fused_dp4a_matvec" if dp4a else "fused_matvec")
    if moe:
        selected.append("moe_router_topk")
    if sparse_attn:
        selected.append("sparse_flash_attn")
    if mxfp4:
        selected.append("mxfp4_matvec")
    return {
        "pipelines": selected,
        "subgroups": bool(subgroups),
        "layout_keys": sorted(layouts.keys()),
    }
