"""T838.1 / T1624: NumPy reference implementation for Gated Residuals (multi-stream rank-256 residual mix)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

Float32Array = NDArray[np.float32]

MAX_STREAMS: Final[int] = 64
MAX_RANK: Final[int] = 4096
MAX_DIM: Final[int] = 131_072
MAX_ELEMENTS: Final[int] = 64 * 1024 * 1024

__all__ = [
    "MAX_DIM",
    "MAX_ELEMENTS",
    "MAX_RANK",
    "MAX_STREAMS",
    "compute_residual_gates",
    "gated_residual_read",
    "gated_residual_write",
    "hyper_connection_combine",
    "hyper_connection_mix",
]


def _as_finite_f32(raw: ArrayLike | None, label: str, *, ndim: int) -> Float32Array:
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{label} must be a numeric array, got {type(raw).__name__}")
    arr = np.asarray(raw)
    if arr.dtype == object or arr.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"{label} must have a numeric dtype, got {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{label} must be {ndim}D, got shape {arr.shape}")
    if arr.size == 0 or any(dim <= 0 for dim in arr.shape):
        raise ValueError(f"{label} must be non-empty, got shape {arr.shape}")
    if arr.size > MAX_ELEMENTS:
        raise ValueError(f"{label} element count ({arr.size}) exceeds maximum ({MAX_ELEMENTS})")
    f32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(f32)):
        raise ValueError(f"{label} contains non-finite (NaN/Inf) values")
    return f32


def _check_stream_dim_bounds(s_cnt: int, dim: int, rank: int | None = None) -> None:
    if s_cnt > MAX_STREAMS:
        raise ValueError(f"stream count ({s_cnt}) exceeds maximum ({MAX_STREAMS})")
    if dim > MAX_DIM:
        raise ValueError(f"hidden dim ({dim}) exceeds maximum ({MAX_DIM})")
    if rank is not None and rank > MAX_RANK:
        raise ValueError(f"gate rank ({rank}) exceeds maximum ({MAX_RANK})")


def _sigmoid(x: Float32Array) -> Float32Array:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def compute_residual_gates(
    streams: ArrayLike,
    w_down: ArrayLike,
    w_read: ArrayLike,
    w_write: ArrayLike,
    w_mix: ArrayLike,
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Compute low-rank residual gates (alpha_read, beta_write, mix_matrix) from `streams` [S, D].

    - `w_down`: [R, D] down-projection from stream mean to rank R (e.g. 256)
    - `w_read`: [S, R] read-gate weights -> alpha_read [S]
    - `w_write`: [S, R] write-gate weights -> beta_write [S]
    - `w_mix`: [S * S, R] stream-mix weights -> mix_matrix [S, S] (row-normalized softmax)
    """
    streams_f32 = _as_finite_f32(streams, "streams", ndim=2)
    w_down_f32 = _as_finite_f32(w_down, "w_down", ndim=2)
    w_read_f32 = _as_finite_f32(w_read, "w_read", ndim=2)
    w_write_f32 = _as_finite_f32(w_write, "w_write", ndim=2)
    w_mix_f32 = _as_finite_f32(w_mix, "w_mix", ndim=2)

    s_cnt, dim = streams_f32.shape
    rank, w_down_dim = w_down_f32.shape
    _check_stream_dim_bounds(s_cnt, dim, rank)

    if w_down_dim != dim:
        raise ValueError(f"w_down shape {w_down_f32.shape} incompatible with streams dim {dim}")
    if w_read_f32.shape != (s_cnt, rank):
        raise ValueError(f"w_read shape {w_read_f32.shape} != expected {(s_cnt, rank)}")
    if w_write_f32.shape != (s_cnt, rank):
        raise ValueError(f"w_write shape {w_write_f32.shape} != expected {(s_cnt, rank)}")
    if w_mix_f32.shape != (s_cnt * s_cnt, rank):
        raise ValueError(f"w_mix shape {w_mix_f32.shape} != expected {(s_cnt * s_cnt, rank)}")

    mean_stream = streams_f32.mean(axis=0, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        h = (w_down_f32 @ mean_stream).astype(np.float32)
    if not np.all(np.isfinite(h)):
        raise ValueError("down-projection overflowed to non-finite values")
    alpha = _sigmoid((w_read_f32 @ h).astype(np.float32))
    beta = _sigmoid((w_write_f32 @ h).astype(np.float32))
    raw_mix = (w_mix_f32 @ h).astype(np.float32).reshape(s_cnt, s_cnt)
    if not np.all(np.isfinite(raw_mix)):
        raise ValueError("mix projection overflowed to non-finite values")
    # Row-normalized softmax mix weights for stability
    shifted = raw_mix - raw_mix.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    mix = (exps / exps.sum(axis=1, keepdims=True)).astype(np.float32)
    return alpha, beta, mix


def gated_residual_read(streams: ArrayLike, alpha: ArrayLike) -> Float32Array:
    """Collapse `streams` [S, D] into single sublayer input [D] using read gate `alpha` [S]."""
    streams_f32 = _as_finite_f32(streams, "streams", ndim=2)
    alpha_f32 = _as_finite_f32(alpha, "alpha", ndim=1)
    s_cnt, dim = streams_f32.shape
    _check_stream_dim_bounds(s_cnt, dim)
    if alpha_f32.shape != (s_cnt,):
        raise ValueError(f"alpha shape {alpha_f32.shape} != expected {(s_cnt,)}")
    out = (alpha_f32[:, None] * streams_f32).sum(axis=0).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("gated_residual_read overflowed to non-finite values")
    return out


def gated_residual_write(
    streams: ArrayLike,
    sublayer_out: ArrayLike,
    beta: ArrayLike,
    mix: ArrayLike,
) -> Float32Array:
    """Mix `streams` [S, D] by `mix` [S, S] and add gated `sublayer_out` [D] weighted by `beta` [S]."""
    streams_f32 = _as_finite_f32(streams, "streams", ndim=2)
    sub_f32 = _as_finite_f32(sublayer_out, "sublayer_out", ndim=1)
    beta_f32 = _as_finite_f32(beta, "beta", ndim=1)
    mix_f32 = _as_finite_f32(mix, "mix", ndim=2)

    s_cnt, dim = streams_f32.shape
    _check_stream_dim_bounds(s_cnt, dim)
    if sub_f32.shape != (dim,):
        raise ValueError(f"sublayer_out shape {sub_f32.shape} != expected {(dim,)}")
    if beta_f32.shape != (s_cnt,):
        raise ValueError(f"beta shape {beta_f32.shape} != expected {(s_cnt,)}")
    if mix_f32.shape != (s_cnt, s_cnt):
        raise ValueError(f"mix shape {mix_f32.shape} != expected {(s_cnt, s_cnt)}")

    mixed = mix_f32 @ streams_f32
    out = (mixed + beta_f32[:, None] * sub_f32[None, :]).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("gated_residual_write overflowed to non-finite values")
    return out


def _silu(x: Float32Array) -> Float32Array:
    return (x * _sigmoid(x)).astype(np.float32)


def hyper_connection_mix(
    streams: ArrayLike,
    hc_norm: ArrayLike,
    hc_down_inject: ArrayLike,
    hc_up: ArrayLike,
    eps: float = 1e-6,
) -> tuple[Float32Array, Float32Array | None]:
    """T3009.2: Qwen4 4-stream low-rank Hyper-Connection mix (replaces RMSNorm / output_norm).

    - `streams`: [S, D] multi-stream residual state
    - `hc_norm`: [S * D] per-stream RMSNorm weights
    - `hc_down_inject`: [R + S, S * D] fused down+inject (per-layer) or [R, S * D] down-only (output_hc)
    - `hc_up`: [S * D, R] low-rank gate up-projection
    Returns `(mixed [D], inject [S] | None)` where:
      - `normed[s] = rmsnorm(streams[s], hc_norm[s*D:(s+1)*D], eps)`
      - `down_inject = (hc_down_inject @ normed.reshape(-1)) / S`
      - `down = down_inject[:R]`, `inject = 2 * sigmoid(down_inject[R:])` (if `R + S` rows)
      - `gate = sigmoid(hc_up @ silu(down)).reshape(S, D)`
      - `mixed = mean_s(gate[s] * normed[s])`
    """
    streams_f32 = _as_finite_f32(streams, "streams", ndim=2)
    norm_f32 = _as_finite_f32(hc_norm, "hc_norm", ndim=1)
    down_f32 = _as_finite_f32(hc_down_inject, "hc_down_inject", ndim=2)
    up_f32 = _as_finite_f32(hc_up, "hc_up", ndim=2)
    if isinstance(eps, bool) or not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")

    s_cnt, dim = streams_f32.shape
    hc_dim = s_cnt * dim
    if norm_f32.shape != (hc_dim,):
        raise ValueError(f"hc_norm shape {norm_f32.shape} != expected {(hc_dim,)}")
    if up_f32.shape[0] != hc_dim:
        raise ValueError(f"hc_up rows ({up_f32.shape[0]}) != expected {hc_dim}")
    rank = up_f32.shape[1]
    _check_stream_dim_bounds(s_cnt, dim, rank)
    if down_f32.shape[1] != hc_dim:
        raise ValueError(f"hc_down_inject cols ({down_f32.shape[1]}) != expected {hc_dim}")
    if down_f32.shape[0] == rank + s_cnt:
        has_inject = True
    elif down_f32.shape[0] == rank:
        has_inject = False
    else:
        raise ValueError(
            f"hc_down_inject rows ({down_f32.shape[0]}) must equal rank ({rank}) or rank + streams ({rank + s_cnt})"
        )

    eps_f32 = np.float32(eps)
    inv_rms = (1.0 / np.sqrt(np.mean(streams_f32 * streams_f32, axis=1, keepdims=True) + eps_f32)).astype(np.float32)
    normed = (streams_f32 * inv_rms * norm_f32.reshape(s_cnt, dim)).astype(np.float32)
    flat_normed = normed.reshape(-1)

    inv_s = np.float32(1.0 / s_cnt)
    di = ((down_f32 @ flat_normed) * inv_s).astype(np.float32)
    if not np.all(np.isfinite(di)):
        raise ValueError("hyper_connection_mix down_inject overflowed to non-finite values")
    down_h = di[:rank]
    inject = (np.float32(2.0) * _sigmoid(di[rank:])).astype(np.float32) if has_inject else None

    gate_logits = (up_f32 @ _silu(down_h)).astype(np.float32)
    if not np.all(np.isfinite(gate_logits)):
        raise ValueError("hyper_connection_mix up projection overflowed to non-finite values")
    gate = _sigmoid(gate_logits).reshape(s_cnt, dim)
    mixed = (gate * normed).mean(axis=0, dtype=np.float32)
    if not np.all(np.isfinite(mixed)):
        raise ValueError("hyper_connection_mix output overflowed to non-finite values")
    return mixed, inject


def hyper_connection_combine(
    streams: ArrayLike,
    sublayer_out: ArrayLike,
    inject: ArrayLike,
) -> Float32Array:
    """T3009.2: Inject `sublayer_out` [D] into `streams` [S, D] via per-stream `inject` [S]."""
    streams_f32 = _as_finite_f32(streams, "streams", ndim=2)
    sub_f32 = _as_finite_f32(sublayer_out, "sublayer_out", ndim=1)
    inject_f32 = _as_finite_f32(inject, "inject", ndim=1)
    s_cnt, dim = streams_f32.shape
    _check_stream_dim_bounds(s_cnt, dim)
    if sub_f32.shape != (dim,):
        raise ValueError(f"sublayer_out shape {sub_f32.shape} != expected {(dim,)}")
    if inject_f32.shape != (s_cnt,):
        raise ValueError(f"inject shape {inject_f32.shape} != expected {(s_cnt,)}")
    out = (streams_f32 + inject_f32[:, None] * sub_f32[None, :]).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("hyper_connection_combine overflowed to non-finite values")
    return out
