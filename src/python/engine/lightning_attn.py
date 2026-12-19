"""T3069: Pure-NumPy Lightning Attention (MiniMax-01 / M1) linear-attention decay helper.

Implements the recurrent single-token decode step and equivalent causal chunked prefill
for Lightning Attention-2 with per-head exponential decay slopes:

    S_t = exp(-slope_h) * S_{t-1} + k_t @ v_t^T
    o_t = (q_t @ S_t) * scale

Reference: MiniMax-01 / Lightning Attention-2 (Qin et al., 2024/2025).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

Float32Array = NDArray[np.float32]
_einsum: Callable[..., NDArray[Any]] = cast(Any, np).einsum

__all__ = (
    "LightningAttnState",
    "compute_lightning_decay_slopes",
    "lightning_attn_prefill",
    "lightning_attn_step",
)


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _as_finite_f32(value: ArrayLike, name: str) -> Float32Array:
    arr = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


@dataclass(frozen=True)
class LightningAttnState:
    """Recurrent KV state for a single Lightning Attention layer."""

    kv: Float32Array  # shape: (n_heads, d_k, d_v)

    @classmethod
    def zeros(cls, n_heads: int, d_k: int, d_v: int) -> LightningAttnState:
        h = _require_positive_int(n_heads, "n_heads")
        dk = _require_positive_int(d_k, "d_k")
        dv = _require_positive_int(d_v, "d_v")
        return cls(kv=np.zeros((h, dk, dv), dtype=np.float32))


def compute_lightning_decay_slopes(
    n_heads: int,
    *,
    layer_idx: int = 0,
    num_layers: int = 1,
) -> Float32Array:
    """Compute per-head exponential decay slopes for Lightning Attention.

    Uses the MiniMax-01 / Lightning Attention-2 schedule:
        base_h = 2 ** (-8 * (h + 1) / n_heads)
        layer_scale = 1 - layer_idx / num_layers  (in (0, 1])
        slope_h = base_h * layer_scale
    """
    h = _require_positive_int(n_heads, "n_heads")
    idx = _require_non_negative_int(layer_idx, "layer_idx")
    total = _require_positive_int(num_layers, "num_layers")
    if idx >= total:
        raise ValueError(f"layer_idx ({idx}) must be < num_layers ({total})")

    head_indices = np.arange(1, h + 1, dtype=np.float64)
    base = np.power(2.0, -8.0 * head_indices / float(h))
    layer_scale = 1.0 - float(idx) / float(total)
    slopes = (base * layer_scale).astype(np.float32)
    return np.ascontiguousarray(slopes, dtype=np.float32)


def _validate_slopes(slopes: ArrayLike, n_heads: int) -> Float32Array:
    arr = _as_finite_f32(slopes, "slopes")
    if arr.ndim != 1 or arr.shape[0] != n_heads:
        raise ValueError(f"slopes must have shape ({n_heads},), got {arr.shape}")
    if np.any(arr < 0.0):
        raise ValueError("slopes must be non-negative")
    return arr


def _resolve_scale(scale: float | None, d_k: int) -> float:
    if scale is None:
        return 1.0 / math.sqrt(float(d_k))
    raw_scale = cast(object, scale)
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)) or not math.isfinite(raw_scale):
        raise ValueError(f"scale must be a finite number, got {scale!r}")
    return float(scale)


def lightning_attn_step(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    state: LightningAttnState | None,
    slopes: ArrayLike,
    *,
    scale: float | None = None,
) -> tuple[Float32Array, LightningAttnState]:
    """Advance Lightning Attention by a single token.

    Args:
        q: Query vector, shape `(n_heads, d_k)`.
        k: Key vector, shape `(n_heads, d_k)`.
        v: Value vector, shape `(n_heads, d_v)`.
        state: Previous recurrent state, or `None` to start from zeros.
        slopes: Non-negative per-head decay slopes, shape `(n_heads,)`.
        scale: Optional attention scale (defaults to `1 / sqrt(d_k)`).

    Returns:
        `(output, new_state)` where `output` has shape `(n_heads, d_v)`.
    """
    q_arr = _as_finite_f32(q, "q")
    k_arr = _as_finite_f32(k, "k")
    v_arr = _as_finite_f32(v, "v")

    if q_arr.ndim != 2 or k_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(
            f"q, k, v must be 2D (n_heads, dim), got {q_arr.shape}, {k_arr.shape}, {v_arr.shape}"
        )
    n_heads, d_k = q_arr.shape
    if k_arr.shape != (n_heads, d_k):
        raise ValueError(f"k shape {k_arr.shape} does not match q shape {q_arr.shape}")
    if v_arr.shape[0] != n_heads:
        raise ValueError(f"v n_heads {v_arr.shape[0]} does not match q n_heads {n_heads}")
    d_v = v_arr.shape[1]

    slope_arr = _validate_slopes(slopes, n_heads)
    s_val = np.float32(_resolve_scale(scale, d_k))

    if state is None:
        prev_kv = np.zeros((n_heads, d_k, d_v), dtype=np.float32)
    else:
        prev_kv = _as_finite_f32(state.kv, "state.kv")
        if prev_kv.shape != (n_heads, d_k, d_v):
            raise ValueError(
                f"state.kv shape {prev_kv.shape} does not match expected {(n_heads, d_k, d_v)}"
            )

    decay = np.exp(-slope_arr, dtype=np.float32).reshape(n_heads, 1, 1)
    new_kv = decay * prev_kv + k_arr[:, :, None] * v_arr[:, None, :]
    out = _einsum("hd,hdv->hv", q_arr, new_kv) * s_val
    return np.ascontiguousarray(out, dtype=np.float32), LightningAttnState(
        kv=np.ascontiguousarray(new_kv, dtype=np.float32)
    )


def lightning_attn_prefill(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    slopes: ArrayLike,
    *,
    initial_state: LightningAttnState | None = None,
    chunk_size: int = 32,
    scale: float | None = None,
) -> tuple[Float32Array, LightningAttnState]:
    """Chunked causal prefill for Lightning Attention.

    Mathematically equivalent to applying `lightning_attn_step` sequentially for
    each token in `0..seq_len-1`.

    Args:
        q: Queries, shape `(seq_len, n_heads, d_k)`.
        k: Keys, shape `(seq_len, n_heads, d_k)`.
        v: Values, shape `(seq_len, n_heads, d_v)`.
        slopes: Non-negative per-head decay slopes, shape `(n_heads,)`.
        initial_state: Optional starting recurrent state.
        chunk_size: Number of tokens per parallel intra-chunk block.
        scale: Optional attention scale (defaults to `1 / sqrt(d_k)`).

    Returns:
        `(outputs, final_state)` where `outputs` has shape `(seq_len, n_heads, d_v)`.
    """
    q_arr = _as_finite_f32(q, "q")
    k_arr = _as_finite_f32(k, "k")
    v_arr = _as_finite_f32(v, "v")
    csize = _require_positive_int(chunk_size, "chunk_size")

    if q_arr.ndim != 3 or k_arr.ndim != 3 or v_arr.ndim != 3:
        raise ValueError(
            f"q, k, v must be 3D (seq_len, n_heads, dim), got {q_arr.shape}, {k_arr.shape}, {v_arr.shape}"
        )
    seq_len, n_heads, d_k = q_arr.shape
    if k_arr.shape != (seq_len, n_heads, d_k):
        raise ValueError(f"k shape {k_arr.shape} does not match q shape {q_arr.shape}")
    if v_arr.shape[:2] != (seq_len, n_heads):
        raise ValueError(f"v leading shape {v_arr.shape[:2]} does not match {(seq_len, n_heads)}")
    d_v = v_arr.shape[2]

    slope_arr = _validate_slopes(slopes, n_heads)
    s_val = np.float32(_resolve_scale(scale, d_k))

    if initial_state is None:
        kv = np.zeros((n_heads, d_k, d_v), dtype=np.float32)
    else:
        kv = _as_finite_f32(initial_state.kv, "initial_state.kv").copy()
        if kv.shape != (n_heads, d_k, d_v):
            raise ValueError(
                f"initial_state.kv shape {kv.shape} does not match expected {(n_heads, d_k, d_v)}"
            )

    out = np.empty((seq_len, n_heads, d_v), dtype=np.float32)
    # Use float64 inside decay exponentials for numerical parity with repeated step decay
    slope_f64 = slope_arr.astype(np.float64)

    for start in range(0, seq_len, csize):
        end = min(start + csize, seq_len)
        blk = end - start

        qb = q_arr[start:end]  # (blk, H, d_k)
        kb = k_arr[start:end]  # (blk, H, d_k)
        vb = v_arr[start:end]  # (blk, H, d_v)

        positions = np.arange(blk, dtype=np.float64)  # 0..blk-1
        # Inter-chunk contribution from prior state: pos+1 decay steps
        inter_decay = np.exp(-slope_f64[:, None] * (positions[None, :] + 1.0)).astype(np.float32)
        # (blk, H, d_k) @ (H, d_k, d_v) -> (blk, H, d_v)
        inter_out = _einsum("thd,hdv->thv", qb, kv) * inter_decay.T[:, :, None]

        # Intra-chunk causal decay matrix M[h, i, j] = exp(-slope_h * (i - j)) for i >= j
        diff = positions[:, None] - positions[None, :]  # (blk, blk)
        causal_mask = diff >= 0.0
        safe_diff = np.where(causal_mask, diff, 0.0)
        decay_mat = np.where(
            causal_mask[None, :, :],
            np.exp(-slope_f64[:, None, None] * safe_diff[None, :, :]),
            0.0,
        ).astype(np.float32)  # (H, blk, blk)

        scores = _einsum("ihd,jhd->hij", qb, kb) * decay_mat  # (H, blk, blk)
        intra_out = _einsum("hij,jhv->ihv", scores, vb)  # (blk, H, d_v)

        out[start:end] = (inter_out + intra_out) * s_val

        # Update recurrent KV state to the end of this chunk
        kv_decay = np.exp(-slope_f64 * float(blk)).astype(np.float32).reshape(n_heads, 1, 1)
        tail_decay = np.exp(-slope_f64[:, None] * (float(blk) - 1.0 - positions[None, :])).astype(
            np.float32
        )  # (H, blk)
        weighted_k = kb * tail_decay.T[:, :, None]  # (blk, H, d_k)
        kv = kv_decay * kv + _einsum("thd,thv->hdv", weighted_k, vb)

    return out, LightningAttnState(kv=np.ascontiguousarray(kv, dtype=np.float32))
