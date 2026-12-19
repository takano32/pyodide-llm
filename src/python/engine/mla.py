"""T957.1.2 & T957.1.3 (hardened in T1645): DeepSeek Multi-Head Latent Attention (MLA) compressed KV cache and NumPy reference."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

CacheDType = Literal["float32", "float16"]
_einsum: Callable[..., NDArray[Any]] = cast(Any, np).einsum


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return numeric


@dataclass(frozen=True)
class MlaConfig:
    """Configuration for a DeepSeek Multi-Head Latent Attention (MLA) layer."""

    dim: int
    n_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    q_lora_rank: int | None = None
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 4096

    def __post_init__(self) -> None:
        _require_int(self.dim, "dim", min_value=1)
        _require_int(self.n_heads, "n_heads", min_value=1)
        _require_int(self.kv_lora_rank, "kv_lora_rank", min_value=1)
        _require_int(self.qk_nope_head_dim, "qk_nope_head_dim", min_value=1)
        rope_dim = _require_int(self.qk_rope_head_dim, "qk_rope_head_dim", min_value=2)
        if rope_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be even, got {rope_dim}")
        _require_int(self.v_head_dim, "v_head_dim", min_value=1)
        if self.q_lora_rank is not None:
            _require_int(self.q_lora_rank, "q_lora_rank", min_value=1)
        _require_positive_float(self.rope_theta, "rope_theta")
        _require_positive_float(self.rms_norm_eps, "rms_norm_eps")
        _require_int(self.max_seq_len, "max_seq_len", min_value=1)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def compressed_slot_dim(self) -> int:
        """Per-token cached latent width: kv_lora_rank + qk_rope_head_dim."""
        return self.kv_lora_rank + self.qk_rope_head_dim


def rms_norm(x: ArrayLike, weight: ArrayLike, eps: float = 1e-6) -> NDArray[np.float32]:
    eps_val = _require_positive_float(eps, "eps")
    arr = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] == 0:
        raise ValueError(f"rms_norm input must be at least 1D with positive last dim, got shape {arr.shape}")
    if w.ndim != 1 or w.shape[0] != arr.shape[-1]:
        raise ValueError(f"rms_norm weight shape {w.shape} does not match input last dim {arr.shape[-1]}")
    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(w)):
        raise ValueError("rms_norm inputs must contain only finite values")
    inv = np.float32(1.0) / np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps_val))
    return (arr * inv * w).astype(np.float32, copy=False)


def apply_decoupled_rope(x: ArrayLike, pos: int, *, theta: float = 10000.0) -> NDArray[np.float32]:
    """Apply NeoX/DeepSeek interleaved-pair decoupled RoPE to the last axis (even length d_rope)."""
    p = _require_int(pos, "pos", min_value=0)
    theta_val = _require_positive_float(theta, "theta")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("Decoupled RoPE input must be at least 1-dimensional")
    d = arr.shape[-1]
    if d <= 0 or d % 2 != 0:
        raise ValueError(f"Decoupled RoPE requires a positive even dimension, got {d}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Decoupled RoPE input must contain only finite values")
    freqs = 1.0 / (theta_val ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    angles = float(p) * freqs
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)

    x_even = arr[..., 0::2]
    x_odd = arr[..., 1::2]
    out = np.empty_like(arr, dtype=np.float32)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


class MlaCompressedKvCache:
    """Compressed latent KV cache storing `[c_kv || k_rope]` per token (T957.1.2).

    Memory layout: `(n_layers, max_seq_len, kv_lora_rank + qk_rope_head_dim)` in fp16 or fp32.
    Because `c_kv` and `k_rope` are shared across all attention heads, memory scales with
    `kv_lora_rank + qk_rope_head_dim` instead of `2 * n_kv_heads * head_dim`.
    """

    def __init__(
        self,
        n_layers: int,
        max_seq_len: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        *,
        dtype: CacheDType = "float32",
    ) -> None:
        n_l = _require_int(n_layers, "n_layers", min_value=1)
        m_seq = _require_int(max_seq_len, "max_seq_len", min_value=1)
        kv_rank = _require_int(kv_lora_rank, "kv_lora_rank", min_value=1)
        rope_dim = _require_int(qk_rope_head_dim, "qk_rope_head_dim", min_value=1)
        if dtype not in ("float32", "float16"):
            raise ValueError(f"Unsupported MLA cache dtype: {dtype!r}")
        self.n_layers = n_l
        self.max_seq_len = m_seq
        self.kv_lora_rank = kv_rank
        self.qk_rope_head_dim = rope_dim
        self.slot_dim = self.kv_lora_rank + self.qk_rope_head_dim
        if dtype == "float16":
            self.dtype: type[np.float16] | type[np.float32] = np.float16
            self._buf: NDArray[np.float16] | NDArray[np.float32] = np.zeros(
                (self.n_layers, self.max_seq_len, self.slot_dim),
                dtype=np.float16,
            )
        else:
            self.dtype = np.float32
            self._buf = np.zeros(
                (self.n_layers, self.max_seq_len, self.slot_dim),
                dtype=np.float32,
            )

    def reset(self) -> None:
        self._buf.fill(0)

    def update(self, layer: int, pos: int, c_kv: ArrayLike, k_rope: ArrayLike) -> None:
        layer_idx = _require_int(layer, "layer")
        pos_idx = _require_int(pos, "pos")
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer {layer_idx} out of range [0, {self.n_layers})")
        if not (0 <= pos_idx < self.max_seq_len):
            raise IndexError(f"pos {pos_idx} out of range [0, {self.max_seq_len})")
        c_f32 = np.asarray(c_kv, dtype=np.float32)
        k_f32 = np.asarray(k_rope, dtype=np.float32)
        if c_f32.size != self.kv_lora_rank:
            raise ValueError(f"c_kv size {c_f32.size} does not match kv_lora_rank {self.kv_lora_rank}")
        if k_f32.size != self.qk_rope_head_dim:
            raise ValueError(f"k_rope size {k_f32.size} does not match qk_rope_head_dim {self.qk_rope_head_dim}")
        if not np.all(np.isfinite(c_f32)) or not np.all(np.isfinite(k_f32)):
            raise ValueError("MLA cache update values must be finite")
        with np.errstate(over="ignore"):
            c_vec = c_f32.astype(self.dtype, copy=False).reshape(self.kv_lora_rank)
            k_vec = k_f32.astype(self.dtype, copy=False).reshape(self.qk_rope_head_dim)
        if not np.all(np.isfinite(c_vec)) or not np.all(np.isfinite(k_vec)):
            raise ValueError(f"MLA cache update values overflow {self.dtype.__name__}")
        self._buf[layer_idx, pos_idx, : self.kv_lora_rank] = c_vec
        self._buf[layer_idx, pos_idx, self.kv_lora_rank :] = k_vec

    def read(self, layer: int, length: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Return `(c_kv[0:length], k_rope[0:length])` as float32 views/arrays."""
        layer_idx = _require_int(layer, "layer")
        read_len = _require_int(length, "length")
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer {layer_idx} out of range [0, {self.n_layers})")
        if not (0 <= read_len <= self.max_seq_len):
            raise IndexError(f"length {read_len} out of range [0, {self.max_seq_len}]")
        sl = self._buf[layer_idx, :read_len, :].astype(np.float32, copy=False)
        return sl[:, : self.kv_lora_rank], sl[:, self.kv_lora_rank :]

    def memory_bytes(self) -> int:
        return int(self._buf.nbytes)

    def gqa_baseline_bytes(self, n_kv_heads: int, head_dim: int) -> int:
        heads = _require_int(n_kv_heads, "n_kv_heads", min_value=0)
        h_dim = _require_int(head_dim, "head_dim", min_value=0)
        elem_bytes = int(np.dtype(self.dtype).itemsize)
        return int(self.n_layers * self.max_seq_len * 2 * heads * h_dim * elem_bytes)

    def compression_ratio(self, n_kv_heads: int, head_dim: int) -> float:
        """Return `(1 - mla_bytes / gqa_bytes)` memory reduction ratio in (-inf, 1)."""
        base = self.gqa_baseline_bytes(n_kv_heads, head_dim)
        if base <= 0:
            return 0.0
        return 1.0 - (self.memory_bytes() / float(base))


def _softmax(scores: NDArray[np.float32]) -> NDArray[np.float32]:
    m = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - m)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)


def _require_weight(weights: Mapping[str, NDArray[np.float32]], key: str, expected_shape: tuple[int, ...]) -> NDArray[np.float32]:
    if key not in weights:
        raise ValueError(f"Missing required MLA weight: {key!r}")
    w = np.asarray(weights[key], dtype=np.float32)
    if w.shape != expected_shape:
        raise ValueError(f"MLA weight {key!r} shape {w.shape} does not match expected {expected_shape}")
    return w


def mla_forward_step(
    x: ArrayLike,
    pos: int,
    layer: int,
    cfg: MlaConfig,
    weights: Mapping[str, NDArray[np.float32]],
    cache: MlaCompressedKvCache,
    *,
    absorbed: bool = False,
) -> NDArray[np.float32]:
    """Single-token NumPy reference forward step for DeepSeek MLA (T957.1.3).

    Supports both:
    - `absorbed=False`: expands cached `c_kv` through `w_uk` and `w_uv` per head.
    - `absorbed=True`: absorbs `w_uk` into `q_nope` (`q_absorbed = q_nope @ w_uk`) so attention
      scores are computed directly against compressed `c_kv` before projecting through `w_uv`.
    """
    pos_idx = _require_int(pos, "pos", min_value=0)
    layer_idx = _require_int(layer, "layer", min_value=0)
    if cache.kv_lora_rank != cfg.kv_lora_rank or cache.qk_rope_head_dim != cfg.qk_rope_head_dim:
        raise ValueError(
            f"MLA cache dims ({cache.kv_lora_rank}, {cache.qk_rope_head_dim}) do not match "
            f"config ({cfg.kv_lora_rank}, {cfg.qk_rope_head_dim})"
        )
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.size != cfg.dim:
        raise ValueError(f"MLA input size {x_arr.size} does not match cfg.dim {cfg.dim}")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("MLA input x must contain only finite values")
    x_vec = x_arr.reshape(cfg.dim)

    # 1. Query projection -> split into (q_nope, q_rope)
    q_total = cfg.n_heads * cfg.qk_head_dim
    if cfg.q_lora_rank is not None:
        w_dq = _require_weight(weights, "w_dq", (cfg.q_lora_rank, cfg.dim))
        q_a_norm = _require_weight(weights, "q_a_norm", (cfg.q_lora_rank,))
        w_uq = _require_weight(weights, "w_uq", (q_total, cfg.q_lora_rank))
        c_q = rms_norm(w_dq @ x_vec, q_a_norm, eps=cfg.rms_norm_eps)
        q_full = w_uq @ c_q
    else:
        w_q = _require_weight(weights, "w_q", (q_total, cfg.dim))
        q_full = w_q @ x_vec
    q_heads = q_full.reshape(cfg.n_heads, cfg.qk_head_dim)
    q_nope = q_heads[:, : cfg.qk_nope_head_dim]
    q_rope = apply_decoupled_rope(q_heads[:, cfg.qk_nope_head_dim :], pos_idx, theta=cfg.rope_theta)

    # 2. Compressed KV latent + decoupled k_rope -> cache update
    w_dkv = _require_weight(weights, "w_dkv", (cfg.kv_lora_rank, cfg.dim))
    kv_a_norm = _require_weight(weights, "kv_a_norm", (cfg.kv_lora_rank,))
    w_kr = _require_weight(weights, "w_kr", (cfg.qk_rope_head_dim, cfg.dim))
    c_kv_now = rms_norm(w_dkv @ x_vec, kv_a_norm, eps=cfg.rms_norm_eps)
    k_rope_now = apply_decoupled_rope(w_kr @ x_vec, pos_idx, theta=cfg.rope_theta)
    cache.update(layer_idx, pos_idx, c_kv_now, k_rope_now)

    # 3. Read compressed history [0..pos]
    c_kv_all, k_rope_all = cache.read(layer_idx, pos_idx + 1)  # (T, d_c), (T, d_rope)
    w_uk = _require_weight(weights, "w_uk", (cfg.n_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank))
    w_uv = _require_weight(weights, "w_uv", (cfg.n_heads, cfg.v_head_dim, cfg.kv_lora_rank))
    w_o = _require_weight(weights, "w_o", (cfg.dim, cfg.n_heads * cfg.v_head_dim))
    scale = np.float32(1.0 / math.sqrt(float(cfg.qk_head_dim)))

    # Decoupled RoPE score contribution: (H, T)
    rope_scores = q_rope @ k_rope_all.T

    if absorbed:
        # Absorb W_UK into q_nope: q_abs[h] = q_nope[h] @ W_UK[h] -> (H, d_c)
        q_abs = _einsum("hd,hdc->hc", q_nope, w_uk, optimize=True)
        nope_scores = q_abs @ c_kv_all.T  # (H, T)
        attn_weights = _softmax(np.asarray((nope_scores + rope_scores) * scale, dtype=np.float32))  # (H, T)
        latent_ctx = attn_weights @ c_kv_all  # (H, d_c)
        head_out = _einsum("hc,hvc->hv", latent_ctx, w_uv, optimize=True)  # (H, d_v)
    else:
        # Explicit expansion of compressed latent c_kv -> (H, T, d_nope) and (H, T, d_v)
        k_nope_all = _einsum("tc,hdc->htd", c_kv_all, w_uk, optimize=True)
        v_all = _einsum("tc,hvc->htv", c_kv_all, w_uv, optimize=True)
        nope_scores = _einsum("hd,htd->ht", q_nope, k_nope_all, optimize=True)
        attn_weights = _softmax(np.asarray((nope_scores + rope_scores) * scale, dtype=np.float32))  # (H, T)
        head_out = _einsum("ht,htv->hv", attn_weights, v_all, optimize=True)  # (H, d_v)

    concat = head_out.reshape(cfg.n_heads * cfg.v_head_dim)
    return (w_o @ concat).astype(np.float32)


__all__ = [
    "CacheDType",
    "MlaCompressedKvCache",
    "MlaConfig",
    "apply_decoupled_rope",
    "mla_forward_step",
    "rms_norm",
]
