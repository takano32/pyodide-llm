"""T957.1.2 & T957.1.3: DeepSeek Multi-Head Latent Attention (MLA) compressed KV cache and NumPy reference."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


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

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def compressed_slot_dim(self) -> int:
        """Per-token cached latent width: kv_lora_rank + qk_rope_head_dim."""
        return self.kv_lora_rank + self.qk_rope_head_dim


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps))
    return (arr * inv * w).astype(np.float32, copy=False)


def apply_decoupled_rope(x: np.ndarray, pos: int, *, theta: float = 10000.0) -> np.ndarray:
    """Apply NeoX/DeepSeek interleaved-pair decoupled RoPE to the last axis (even length d_rope)."""
    arr = np.asarray(x, dtype=np.float32)
    d = arr.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"Decoupled RoPE requires even dimension, got {d}")
    freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    angles = float(pos) * freqs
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
        dtype: str = "float32",
    ) -> None:
        if n_layers <= 0 or max_seq_len <= 0 or kv_lora_rank <= 0 or qk_rope_head_dim <= 0:
            raise ValueError("MlaCompressedKvCache dimensions must all be positive.")
        if dtype not in ("float32", "float16"):
            raise ValueError(f"Unsupported MLA cache dtype: {dtype!r}")
        self.n_layers = int(n_layers)
        self.max_seq_len = int(max_seq_len)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.slot_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.dtype = np.float16 if dtype == "float16" else np.float32
        self._buf = np.zeros((self.n_layers, self.max_seq_len, self.slot_dim), dtype=self.dtype)

    def reset(self) -> None:
        self._buf.fill(0)

    def update(self, layer: int, pos: int, c_kv: np.ndarray, k_rope: np.ndarray) -> None:
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        if not (0 <= pos < self.max_seq_len):
            raise IndexError(f"pos {pos} out of range [0, {self.max_seq_len})")
        c_vec = np.asarray(c_kv, dtype=self.dtype).reshape(self.kv_lora_rank)
        k_vec = np.asarray(k_rope, dtype=self.dtype).reshape(self.qk_rope_head_dim)
        self._buf[layer, pos, : self.kv_lora_rank] = c_vec
        self._buf[layer, pos, self.kv_lora_rank :] = k_vec

    def read(self, layer: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(c_kv[0:length], k_rope[0:length])` as float32 views/arrays."""
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        if not (0 <= length <= self.max_seq_len):
            raise IndexError(f"length {length} out of range [0, {self.max_seq_len}]")
        sl = self._buf[layer, :length, :].astype(np.float32, copy=False)
        return sl[:, : self.kv_lora_rank], sl[:, self.kv_lora_rank :]

    def memory_bytes(self) -> int:
        return int(self._buf.nbytes)

    def gqa_baseline_bytes(self, n_kv_heads: int, head_dim: int) -> int:
        elem_bytes = int(np.dtype(self.dtype).itemsize)
        return int(self.n_layers * self.max_seq_len * 2 * n_kv_heads * head_dim * elem_bytes)

    def compression_ratio(self, n_kv_heads: int, head_dim: int) -> float:
        """Return `(1 - mla_bytes / gqa_bytes)` memory reduction ratio in (-inf, 1)."""
        base = self.gqa_baseline_bytes(n_kv_heads, head_dim)
        if base <= 0:
            return 0.0
        return 1.0 - (self.memory_bytes() / float(base))


def _softmax(scores: np.ndarray) -> np.ndarray:
    m = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - m)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(np.float32)


def mla_forward_step(
    x: np.ndarray,
    pos: int,
    layer: int,
    cfg: MlaConfig,
    weights: Mapping[str, np.ndarray],
    cache: MlaCompressedKvCache,
    *,
    absorbed: bool = False,
) -> np.ndarray:
    """Single-token NumPy reference forward step for DeepSeek MLA (T957.1.3).

    Supports both:
    - `absorbed=False`: expands cached `c_kv` through `w_uk` and `w_uv` per head.
    - `absorbed=True`: absorbs `w_uk` into `q_nope` (`q_absorbed = q_nope @ w_uk`) so attention
      scores are computed directly against compressed `c_kv` before projecting through `w_uv`.
    """
    x_vec = np.asarray(x, dtype=np.float32).reshape(cfg.dim)

    # 1. Query projection -> split into (q_nope, q_rope)
    if cfg.q_lora_rank is not None:
        c_q = rms_norm(weights["w_dq"] @ x_vec, weights["q_a_norm"], eps=cfg.rms_norm_eps)
        q_full = weights["w_uq"] @ c_q
    else:
        q_full = weights["w_q"] @ x_vec
    q_heads = q_full.reshape(cfg.n_heads, cfg.qk_head_dim)
    q_nope = q_heads[:, : cfg.qk_nope_head_dim]
    q_rope = apply_decoupled_rope(q_heads[:, cfg.qk_nope_head_dim :], pos, theta=cfg.rope_theta)

    # 2. Compressed KV latent + decoupled k_rope -> cache update
    c_kv_now = rms_norm(weights["w_dkv"] @ x_vec, weights["kv_a_norm"], eps=cfg.rms_norm_eps)
    k_rope_now = apply_decoupled_rope(weights["w_kr"] @ x_vec, pos, theta=cfg.rope_theta)
    cache.update(layer, pos, c_kv_now, k_rope_now)

    # 3. Read compressed history [0..pos]
    c_kv_all, k_rope_all = cache.read(layer, pos + 1)  # (T, d_c), (T, d_rope)
    w_uk = weights["w_uk"]  # (H, d_nope, d_c)
    w_uv = weights["w_uv"]  # (H, d_v, d_c)
    scale = np.float32(1.0 / math.sqrt(float(cfg.qk_head_dim)))

    # Decoupled RoPE score contribution: (H, T)
    rope_scores = q_rope @ k_rope_all.T

    if absorbed:
        # Absorb W_UK into q_nope: q_abs[h] = q_nope[h] @ W_UK[h] -> (H, d_c)
        q_abs = np.einsum("hd,hdc->hc", q_nope, w_uk, optimize=True)
        nope_scores = q_abs @ c_kv_all.T  # (H, T)
        attn_weights = _softmax((nope_scores + rope_scores) * scale)  # (H, T)
        latent_ctx = attn_weights @ c_kv_all  # (H, d_c)
        head_out = np.einsum("hc,hvc->hv", latent_ctx, w_uv, optimize=True)  # (H, d_v)
    else:
        # Explicit expansion of compressed latent c_kv -> (H, T, d_nope) and (H, T, d_v)
        k_nope_all = np.einsum("tc,hdc->htd", c_kv_all, w_uk, optimize=True)
        v_all = np.einsum("tc,hvc->htv", c_kv_all, w_uv, optimize=True)
        nope_scores = np.einsum("hd,htd->ht", q_nope, k_nope_all, optimize=True)
        attn_weights = _softmax((nope_scores + rope_scores) * scale)  # (H, T)
        head_out = np.einsum("ht,htv->hv", attn_weights, v_all, optimize=True)  # (H, d_v)

    concat = head_out.reshape(cfg.n_heads * cfg.v_head_dim)
    return (weights["w_o"] @ concat).astype(np.float32)
