"""Shared NumPy reference primitives for Pyodide-LLM reference and parity tests.

Centralizes numerically stable float64-accumulated reference building blocks reused
across `tests/gpu/gpu_answers.py` and `tests/reference/reference_*.py` so formulas
and RoPE/head-order conventions stay single-sourced with zero Torch dependency.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]
IntArray = NDArray[np.intp]

_INV_SQRT_2: float = 0.7071067811865476
_SQRT_2_OVER_PI: float = 0.7978845608028654
_TANH_CLAMP: float = 9.010913


def sigmoid(x: ArrayLike, *, clip: float | None = None) -> Float64Array:
    """Elementwise sigmoid in float64, optionally clamping input to [-clip, clip]."""
    arr = np.asarray(x, dtype=np.float64)
    if clip is not None:
        arr = np.clip(arr, -clip, clip)
    return 1.0 / (1.0 + np.exp(-arr))


def silu(x: ArrayLike) -> Float64Array:
    """Elementwise SiLU (Swish): x * sigmoid(x) in float64."""
    arr = np.asarray(x, dtype=np.float64)
    return arr / (1.0 + np.exp(-arr))


def gelu_tanh(x: ArrayLike, *, clamp: float = _TANH_CLAMP) -> Float64Array:
    """Tanh-approximated GELU matching WGSL `glu.wgsl` (argument clamped)."""
    arr = np.asarray(x, dtype=np.float64)
    inner = np.clip(_SQRT_2_OVER_PI * (arr + 0.044715 * arr**3), -clamp, clamp)
    return 0.5 * arr * (1.0 + np.tanh(inner))


def gelu_erf(x: ArrayLike) -> Float64Array:
    """Exact GELU using Abramowitz & Stegun 7.1.26 erf, matching WGSL `glu.wgsl`."""
    arr = np.asarray(x, dtype=np.float64)
    z = np.abs(arr) * _INV_SQRT_2
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (
        (
            (
                ((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                - 0.284496736
            )
            * t
            + 0.254829592
        )
        * t
        * np.exp(-z * z)
    )
    return 0.5 * arr * (1.0 + np.sign(arr) * y)


def swiglu_activation(gate: ArrayLike, up: ArrayLike) -> Float64Array:
    """Gated FFN SwiGLU activation: silu(gate) * up in float64."""
    return silu(gate) * np.asarray(up, dtype=np.float64)


def geglu_tanh_activation(gate: ArrayLike, up: ArrayLike) -> Float64Array:
    """Gated FFN GeGLU (tanh approximation) activation: gelu_tanh(gate) * up."""
    return gelu_tanh(gate) * np.asarray(up, dtype=np.float64)


def geglu_erf_activation(gate: ArrayLike, up: ArrayLike) -> Float64Array:
    """Gated FFN GeGLU (erf) activation: gelu_erf(gate) * up."""
    return gelu_erf(gate) * np.asarray(up, dtype=np.float64)


GLU_ACTIVATIONS: dict[str, Callable[[ArrayLike], Float64Array]] = {
    "swiglu": silu,
    "geglu": gelu_tanh,
    "geglu_erf": gelu_erf,
}


def rmsnorm(
    x: ArrayLike,
    weight: ArrayLike,
    eps: float = 1e-6,
    *,
    as_float32: bool = False,
) -> NDArray[np.floating]:
    """RMSNorm along the last axis with float64 mean-square reduction."""
    rows = np.asarray(x, dtype=np.float32 if as_float32 else np.float64)
    w = np.asarray(weight, dtype=np.float32 if as_float32 else np.float64)
    mean_sq = np.mean(rows.astype(np.float64) ** 2, axis=-1, keepdims=True)
    scale = 1.0 / np.sqrt(mean_sq + eps)
    if as_float32:
        return (w * (scale.astype(np.float32) * rows)).astype(np.float32)
    return (w * (scale * rows)).astype(np.float64)


def layernorm(
    x: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    eps: float = 1e-5,
    *,
    as_float32: bool = False,
) -> NDArray[np.floating]:
    """LayerNorm along the last axis with float64 mean/variance reduction."""
    rows = np.asarray(x, dtype=np.float32 if as_float32 else np.float64)
    w = np.asarray(weight, dtype=np.float32 if as_float32 else np.float64)
    b = np.asarray(bias, dtype=np.float32 if as_float32 else np.float64)
    mean = np.mean(rows.astype(np.float64), axis=-1, keepdims=True)
    if as_float32:
        mean_f32 = mean.astype(np.float32)
        centered = rows - mean_f32
        var = np.mean(centered.astype(np.float64) ** 2, axis=-1, keepdims=True)
        inv = (1.0 / np.sqrt(var + eps)).astype(np.float32)
        return (w * (inv * centered) + b).astype(np.float32)
    centered = rows - mean
    var = np.mean(centered**2, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    return (w * (inv * centered) + b).astype(np.float64)


def softmax(scores: ArrayLike, *, axis: int = -1) -> Float64Array:
    """Numerically stable max-shifted softmax in float64."""
    arr = np.asarray(scores, dtype=np.float64)
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=axis, keepdims=True)


def causal_gqa_attention(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    *,
    heads: int,
    kv_heads: int,
    scale: float,
    window: int = 0,
    pos: int = 0,
) -> Float64Array:
    """Causal grouped-query attention (GQA) with optional sliding window.

    Args:
        q: Query tensor shaped `[tokens, heads * head_dim]` or `[tokens, heads, head_dim]`.
        k: Key cache tensor shaped `[positions, kv_heads * head_dim]` or `[positions, kv_heads, head_dim]`.
        v: Value cache tensor shaped matching `k`.
        heads: Number of query heads.
        kv_heads: Number of key/value heads (must divide `heads`).
        scale: Attention logit scale factor (typically `1 / sqrt(head_dim)`).
        window: Sliding window length (`0` disables windowing).
        pos: Absolute starting position of `q[0]` in the KV cache.

    Returns:
        Output tensor shaped `[tokens, heads * head_dim]` in float64.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    tokens = q_arr.shape[0]
    head_dim = q_arr.size // (tokens * heads)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    q_flat = q_arr.reshape(tokens, q_dim)
    k_flat = k_arr.reshape(-1, kv_dim)
    v_flat = v_arr.reshape(-1, kv_dim)
    group = heads // kv_heads

    out = np.zeros((tokens, q_dim), dtype=np.float64)
    for t in range(tokens):
        seen = pos + t + 1
        first = max(0, seen - window) if window else 0
        for h in range(heads):
            kv_start = (h // group) * head_dim
            kv_end = kv_start + head_dim
            row = q_flat[t, h * head_dim : (h + 1) * head_dim]
            scores = np.full(seen, -np.inf, dtype=np.float64)
            scores[first:] = k_flat[first:seen, kv_start:kv_end] @ (row * scale)
            weights = softmax(scores)
            out[t, h * head_dim : (h + 1) * head_dim] = weights @ v_flat[:seen, kv_start:kv_end]
    return out


def bidirectional_mha_attention(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    *,
    scale: float | None = None,
) -> Float64Array:
    """Bidirectional multi-head scaled dot-product attention.

    Expects `q`, `k`, `v` shaped `[heads, seq_len, head_dim]`.
    """
    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    if scale is None:
        scale = 1.0 / math.sqrt(qf.shape[-1])
    scores = np.matmul(qf, kf.transpose(0, 2, 1)) * scale
    weights = softmax(scores, axis=-1)
    return np.matmul(weights, vf)


def hf_interleaved_order(size: int) -> IntArray:
    """Index array mapping engine interleaved pairs into Hugging Face split-half order."""
    return np.concatenate([np.arange(0, size, 2), np.arange(1, size, 2)])


def deinterleave_pairs(x: ArrayLike) -> NDArray[np.floating]:
    """Convert interleaved RoPE pairs `(..., size)` into split-half order `[even..., odd...]`."""
    arr = np.asarray(x)
    *prefix, size = arr.shape
    paired = arr.reshape(*prefix, size // 2, 2)
    return np.concatenate([paired[..., 0], paired[..., 1]], axis=-1)


def rotate_interleaved_pairs(
    rows: ArrayLike,
    cos: ArrayLike,
    sin: ArrayLike,
    head_size: int,
    turned: int | None = None,
) -> Float64Array:
    """Apply forward RoPE rotation to the first `turned` elements of each head in pairs."""
    src = np.asarray(rows, dtype=np.float64)
    out = src.copy()
    cos_arr = np.asarray(cos, dtype=np.float64)
    sin_arr = np.asarray(sin, dtype=np.float64)
    limit = head_size if turned is None else min(turned, head_size)
    for at in range(0, len(src), head_size):
        for i in range(0, limit, 2):
            c = cos_arr[i // 2]
            s = sin_arr[i // 2]
            v0 = src[at + i]
            v1 = src[at + i + 1]
            out[at + i] = v0 * c - v1 * s
            out[at + i + 1] = v0 * s + v1 * c
    return out


def unrotate_interleaved_pairs(
    keys: ArrayLike,
    first: int,
    cos: ArrayLike,
    sin: ArrayLike,
) -> NDArray[np.floating]:
    """Invert RoPE on keys `[heads, positions, head_size]` from position `first` onward."""
    arr = np.asarray(keys)
    cos_arr = np.asarray(cos)
    sin_arr = np.asarray(sin)
    count = arr.shape[1]
    c = cos_arr[first : first + count][None]
    s = sin_arr[first : first + count][None]
    y0 = arr[..., 0::2]
    y1 = arr[..., 1::2]
    square = c * c + s * s
    out = np.empty_like(arr)
    out[..., 0::2] = (y0 * c + y1 * s) / square
    out[..., 1::2] = (y1 * c - y0 * s) / square
    return out


def dequant_grouped(
    codes: ArrayLike,
    scales: ArrayLike,
    group_size: int,
    *,
    dtype: np.dtype[np.floating] | type[np.floating] = np.float64,
    axis: int = -1,
) -> NDArray[np.floating]:
    """Multiply quantized codes by per-group scales repeated along `axis`."""
    c = np.asarray(codes, dtype=dtype)
    s = np.asarray(scales, dtype=dtype)
    return c * np.repeat(s, group_size, axis=axis)


def relative_l2_distance(a: ArrayLike, b: ArrayLike) -> float:
    """Relative L2 norm distance: `||a - b||_2 / max(||b||_2, 1e-30)`."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(arr_a - arr_b) / max(float(np.linalg.norm(arr_b)), 1e-30))


def check_allclose(
    actual: ArrayLike,
    expected: ArrayLike,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> tuple[bool, float, float]:
    """Compare two arrays and return `(ok, max_abs_diff, max_rel_diff)`."""
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape:
        return False, float("inf"), float("inf")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False, float("inf"), float("inf")
    abs_diff = np.abs(a - b)
    max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
    max_rel = relative_l2_distance(a, b)
    ok = bool(np.allclose(a, b, rtol=rtol, atol=atol))
    return ok, max_abs, max_rel


def assert_allclose(
    actual: ArrayLike,
    expected: ArrayLike,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    name: str = "tensor",
) -> None:
    """Assert two arrays match within `(rtol, atol)` with clear diagnostics."""
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError(f"{name}: shape mismatch {a.shape} != {b.shape}")
    ok, max_abs, max_rel = check_allclose(a, b, rtol=rtol, atol=atol)
    if not ok:
        raise AssertionError(
            f"{name}: mismatch (max_abs={max_abs:.3e}, rel_l2={max_rel:.3e}, "
            f"rtol={rtol:.1e}, atol={atol:.1e})"
        )
