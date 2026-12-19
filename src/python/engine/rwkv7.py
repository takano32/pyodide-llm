"""T961.1 & T961.2.3: RWKV-7 (Goose) constant-memory O(1) RNN NumPy reference engine.

Implements:
- Time-Mixing with Generalized Delta Rule state update:
    S_t = S_{t-1} * diag(w) - (S_{t-1} @ kk) outer (kk * a) + v outer k_tilde
    y_t = S_t @ r
- Channel-Mixing with token shift and squared ReLU FFN
- Constant-size O(1) `Rwkv7State` container with zero KV cache growth
- Binary state snapshot save/restore hooks (`snapshot()`, `restore()`, `to_bytes()`, `from_bytes()`)
- T3160.2.2: Unified O(1) `family_kind` / `state_bytes()` and chunked sequence helpers
"""
from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from engine.layers import RMS_EPS, layernorm, relu2

_SNAPSHOT_MAGIC = b"RWKV7SNP"
_SNAPSHOT_VERSION = 1
_DECAY_SCALE = np.float32(-0.6065306597)  # -exp(-0.5)


def _sigmoid(x: NDArray[Any]) -> NDArray[Any]:
    x = np.asarray(x, dtype=np.float32)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-x, np.float32(-80.0), np.float32(80.0))))


def _layernorm_2d(
    xs: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any],
    eps: float = RMS_EPS,
) -> NDArray[Any]:
    arr = np.asarray(xs, dtype=np.float32)
    centered = arr - arr.mean(axis=1, keepdims=True)
    var = np.mean(centered * centered, axis=1, keepdims=True)
    normed = centered / np.sqrt(var + np.float32(eps))
    return (normed * np.asarray(weight, dtype=np.float32)[None, :] + np.asarray(bias, dtype=np.float32)[None, :]).astype(
        np.float32
    )


def _group_norm_heads(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any], n_heads: int, eps: float = 64e-5) -> NDArray[Any]:
    heads = x.reshape(n_heads, -1)
    mean = heads.mean(axis=1, keepdims=True)
    centered = heads - mean
    var = (centered * centered).mean(axis=1, keepdims=True)
    normed = (centered / np.sqrt(var + np.float32(eps))).reshape(-1)
    return (normed * weight + bias).astype(np.float32)


def _group_norm_heads_2d(
    xs: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any],
    n_heads: int,
    eps: float = 64e-5,
) -> NDArray[Any]:
    seq_len = xs.shape[0]
    heads = xs.reshape(seq_len, n_heads, -1)
    mean = heads.mean(axis=2, keepdims=True)
    centered = heads - mean
    var = (centered * centered).mean(axis=2, keepdims=True)
    normed = (centered / np.sqrt(var + np.float32(eps))).reshape(seq_len, -1)
    return (normed * np.asarray(weight, dtype=np.float32)[None, :] + np.asarray(bias, dtype=np.float32)[None, :]).astype(
        np.float32
    )


@dataclass(frozen=True)
class Rwkv7Config:
    dim: int
    n_layers: int
    n_heads: int
    head_dim: int
    vocab_size: int
    ffn_dim: int
    decay_lora: int
    a_lora: int
    g_lora: int
    layer_norm_eps: float = 1e-5
    group_norm_eps: float = 64e-5

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> Rwkv7Config:
        return cls(
            dim=int(cfg["dim"]),
            n_layers=int(cfg["n_layers"]),
            n_heads=int(cfg["n_heads"]),
            head_dim=int(cfg["head_dim"]),
            vocab_size=int(cfg.get("vocab_size", 0)),
            ffn_dim=int(cfg["ffn_dim"]),
            decay_lora=int(cfg["decay_lora"]),
            a_lora=int(cfg["a_lora"]),
            g_lora=int(cfg["g_lora"]),
            layer_norm_eps=float(cfg.get("layer_norm_eps", 1e-5)),
            group_norm_eps=float(cfg.get("group_norm_eps", 64e-5)),
        )

    @property
    def state_bytes(self) -> int:
        return self.n_layers * (2 * self.dim + self.n_heads * self.head_dim * self.head_dim) * 4


@dataclass(frozen=True)
class Rwkv7Snapshot:
    """Immutable snapshot of an RWKV-7 recurrent state at a specific token position."""

    pos: int
    att_x_prev: NDArray[Any]
    wkv_state: NDArray[Any]
    ffn_x_prev: NDArray[Any]

    def to_bytes(self) -> bytes:
        n_layers, n_heads, head_dim, _ = self.wkv_state.shape
        dim = self.att_x_prev.shape[1]
        header = struct.pack("<8sIIIII", _SNAPSHOT_MAGIC, _SNAPSHOT_VERSION, self.pos, n_layers, dim, n_heads)
        sub = struct.pack("<I", head_dim)
        return (
            header
            + sub
            + np.ascontiguousarray(self.att_x_prev, dtype=np.float32).tobytes()
            + np.ascontiguousarray(self.wkv_state, dtype=np.float32).tobytes()
            + np.ascontiguousarray(self.ffn_x_prev, dtype=np.float32).tobytes()
        )

    @classmethod
    def from_bytes(cls, blob: bytes) -> Rwkv7Snapshot:
        header_size = struct.calcsize("<8sIIIII") + struct.calcsize("<I")
        if len(blob) < header_size:
            raise ValueError("RWKV-7 snapshot buffer too short")
        magic, version, pos, n_layers, dim, n_heads = struct.unpack_from("<8sIIIII", blob, 0)
        if magic != _SNAPSHOT_MAGIC or version != _SNAPSHOT_VERSION:
            raise ValueError(f"Invalid RWKV-7 snapshot header: magic={magic!r}, version={version}")
        (head_dim,) = struct.unpack_from("<I", blob, struct.calcsize("<8sIIIII"))
        offset = header_size
        att_n = n_layers * dim
        wkv_n = n_layers * n_heads * head_dim * head_dim
        ffn_n = n_layers * dim
        expected = offset + (att_n + wkv_n + ffn_n) * 4
        if len(blob) != expected:
            raise ValueError(f"RWKV-7 snapshot byte length {len(blob)} != expected {expected}")

        att = np.frombuffer(blob, dtype=np.float32, count=att_n, offset=offset).reshape(n_layers, dim).copy()
        offset += att_n * 4
        wkv = (
            np.frombuffer(blob, dtype=np.float32, count=wkv_n, offset=offset)
            .reshape(n_layers, n_heads, head_dim, head_dim)
            .copy()
        )
        offset += wkv_n * 4
        ffn = np.frombuffer(blob, dtype=np.float32, count=ffn_n, offset=offset).reshape(n_layers, dim).copy()
        return cls(pos=int(pos), att_x_prev=att, wkv_state=wkv, ffn_x_prev=ffn)


class Rwkv7State:
    """Constant-size O(1) recurrent state for RWKV-7 (Goose). Zero KV cache growth."""

    family_kind: Final[str] = "rwkv7"

    def __init__(self, n_layers: int, dim: int, n_heads: int, head_dim: int) -> None:
        self.n_layers = int(n_layers)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.pos = 0
        self.att_x_prev = np.zeros((self.n_layers, self.dim), dtype=np.float32)
        self.wkv_state = np.zeros((self.n_layers, self.n_heads, self.head_dim, self.head_dim), dtype=np.float32)
        self.ffn_x_prev = np.zeros((self.n_layers, self.dim), dtype=np.float32)

    @property
    def kv_cache_bytes(self) -> int:
        return 0

    @property
    def memory_bytes(self) -> int:
        return int(self.att_x_prev.nbytes + self.wkv_state.nbytes + self.ffn_x_prev.nbytes)

    def state_bytes(self) -> int:
        """T3160.2.2: Unified O(1) recurrent state footprint in bytes."""
        return self.memory_bytes

    def reset(self) -> None:
        self.pos = 0
        self.att_x_prev.fill(0.0)
        self.wkv_state.fill(0.0)
        self.ffn_x_prev.fill(0.0)

    def snapshot(self) -> Rwkv7Snapshot:
        return Rwkv7Snapshot(
            pos=self.pos,
            att_x_prev=self.att_x_prev.copy(),
            wkv_state=self.wkv_state.copy(),
            ffn_x_prev=self.ffn_x_prev.copy(),
        )

    def restore(self, snap: Rwkv7Snapshot) -> None:
        if (
            snap.att_x_prev.shape != self.att_x_prev.shape
            or snap.wkv_state.shape != self.wkv_state.shape
            or snap.ffn_x_prev.shape != self.ffn_x_prev.shape
        ):
            raise ValueError("RWKV-7 snapshot shape mismatch")
        self.pos = int(snap.pos)
        self.att_x_prev[...] = snap.att_x_prev
        self.wkv_state[...] = snap.wkv_state
        self.ffn_x_prev[...] = snap.ffn_x_prev


def rwkv7_wkv_step(
    state: NDArray[Any],
    r: NDArray[Any],
    w: NDArray[Any],
    k: NDArray[Any],
    v: NDArray[Any],
    kk: NDArray[Any],
    a: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Generalized Delta Rule WKV step per head (T961.1.2).

    Args:
        state: `(n_heads, head_dim, head_dim)` float32 state S_{t-1}
        r, w, k, v, kk, a: `(n_heads, head_dim)` float32 vectors

    Returns:
        `(y, next_state)` where `y` is `(n_heads, head_dim)` and `next_state` is `(n_heads, head_dim, head_dim)`.
    """
    n_heads, head_dim = r.shape
    next_state = np.empty_like(state, dtype=np.float32)
    y = np.empty((n_heads, head_dim), dtype=np.float32)
    for h in range(n_heads):
        s_prev = state[h]  # (N, N)
        # sa[i] = sum_j S[i, j] * kk[j]
        sa = s_prev @ kk[h]  # (N,)
        # S_t[i, j] = S_{t-1}[i, j] * w[j] - sa[i] * (kk[j] * a[j]) + v[i] * k[j]
        s_new = (
            s_prev * w[h][None, :]
            - sa[:, None] * (kk[h] * a[h])[None, :]
            + v[h][:, None] * k[h][None, :]
        ).astype(np.float32)
        next_state[h] = s_new
        y[h] = (s_new @ r[h]).astype(np.float32)
    return y, next_state


def rwkv7_time_mix_step(
    x: NDArray[Any],
    layer_idx: int,
    cfg: Rwkv7Config,
    w: Mapping[str, NDArray[Any]],
    state: Rwkv7State,
) -> NDArray[Any]:
    """RWKV-7 Time-Mixing block with token shift, low-rank decay/ICL/gate, and Generalized Delta Rule."""
    xn = layernorm(x, w["ln1_w"], w["ln1_b"]).astype(np.float32)
    dx = state.att_x_prev[layer_idx] - xn
    state.att_x_prev[layer_idx] = xn

    xr = xn + dx * w["x_r"]
    xw = xn + dx * w["x_w"]
    xk = xn + dx * w["x_k"]
    xv = xn + dx * w["x_v"]
    xa = xn + dx * w["x_a"]
    xg = xn + dx * w["x_g"]

    r = (w["w_r"] @ xr).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)
    k = (w["w_k"] @ xk).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)
    v = (w["w_v"] @ xv).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)

    w_raw = w["w0"] + (w["w2"] @ np.tanh(w["w1"] @ xw))
    decay = np.exp(_DECAY_SCALE * _sigmoid(w_raw)).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)

    a_raw = w["a0"] + (w["a2"] @ (w["a1"] @ xa))
    a = _sigmoid(a_raw).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)

    g = (w["g2"] @ _sigmoid(w["g1"] @ xg)).astype(np.float32)

    kk_raw = np.asarray((k.reshape(-1) * w["k_k"]).reshape(cfg.n_heads, cfg.head_dim), dtype=np.float32)
    kk_sq = np.asarray(np.sum(kk_raw * kk_raw, axis=-1, keepdims=True), dtype=np.float32)
    kk = np.asarray(kk_raw / np.sqrt(kk_sq + np.float32(1e-12)), dtype=np.float32)

    k_a = w["k_a"].reshape(cfg.n_heads, cfg.head_dim)
    k_tilde = (k * (np.float32(1.0) + (a - np.float32(1.0)) * k_a)).astype(np.float32)

    y, next_s = rwkv7_wkv_step(state.wkv_state[layer_idx], r, decay, k_tilde, v, kk, a)
    state.wkv_state[layer_idx] = next_s

    # Per-head residual bonus ((r * k_tilde * r_k).sum(-1) * v)
    bonus_prod: NDArray[Any] = np.asarray(r * k_tilde * w["r_k"], dtype=np.float32)
    bonus_sum: NDArray[Any] = np.asarray(np.sum(bonus_prod, axis=-1, keepdims=True), dtype=np.float32)
    bonus = np.asarray(bonus_sum * v, dtype=np.float32)
    y_norm = _group_norm_heads(y.reshape(-1), w["ln_x_w"], w["ln_x_b"], cfg.n_heads, eps=cfg.group_norm_eps)
    y_combined = np.asarray((y_norm + bonus.reshape(-1)) * g, dtype=np.float32)
    return np.asarray(x + (w["w_o"] @ y_combined), dtype=np.float32)


def rwkv7_time_mix_sequence(
    xs: NDArray[Any],
    layer_idx: int,
    cfg: Rwkv7Config,
    w: Mapping[str, NDArray[Any]],
    state: Rwkv7State,
    *,
    chunk_size: int = 64,
) -> NDArray[Any]:
    """T3160.2.2: Chunked RWKV-7 Time-Mixing over `(seq_len, dim)` updating `state` in place."""
    if isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    arr = np.asarray(xs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != cfg.dim:
        raise ValueError(f"Expected xs of shape (seq_len, {cfg.dim}), got {arr.shape}")
    seq_len = arr.shape[0]
    if seq_len == 0:
        return np.empty((0, cfg.dim), dtype=np.float32)

    out = np.empty((seq_len, cfg.dim), dtype=np.float32)
    w_r_t = np.asarray(w["w_r"], dtype=np.float32).T
    w_k_t = np.asarray(w["w_k"], dtype=np.float32).T
    w_v_t = np.asarray(w["w_v"], dtype=np.float32).T
    w1_t = np.asarray(w["w1"], dtype=np.float32).T
    w2_t = np.asarray(w["w2"], dtype=np.float32).T
    a1_t = np.asarray(w["a1"], dtype=np.float32).T
    a2_t = np.asarray(w["a2"], dtype=np.float32).T
    g1_t = np.asarray(w["g1"], dtype=np.float32).T
    g2_t = np.asarray(w["g2"], dtype=np.float32).T
    w_o_t = np.asarray(w["w_o"], dtype=np.float32).T
    w0 = np.asarray(w["w0"], dtype=np.float32)[None, :]
    a0 = np.asarray(w["a0"], dtype=np.float32)[None, :]
    k_k = np.asarray(w["k_k"], dtype=np.float32)[None, :]
    k_a = np.asarray(w["k_a"], dtype=np.float32).reshape(1, cfg.n_heads, cfg.head_dim)
    r_k = np.asarray(w["r_k"], dtype=np.float32)[None, :, :]

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        clen = end - start
        chunk = arr[start:end]
        xn = _layernorm_2d(chunk, w["ln1_w"], w["ln1_b"])

        prev_row = state.att_x_prev[layer_idx][None, :]
        x_prev = np.concatenate([prev_row, xn[:-1]], axis=0) if clen > 1 else prev_row
        dx = x_prev - xn
        state.att_x_prev[layer_idx] = xn[-1]

        xr = xn + dx * w["x_r"][None, :]
        xw = xn + dx * w["x_w"][None, :]
        xk = xn + dx * w["x_k"][None, :]
        xv = xn + dx * w["x_v"][None, :]
        xa = xn + dx * w["x_a"][None, :]
        xg = xn + dx * w["x_g"][None, :]

        r = (xr @ w_r_t).reshape(clen, cfg.n_heads, cfg.head_dim).astype(np.float32)
        k = (xk @ w_k_t).reshape(clen, cfg.n_heads, cfg.head_dim).astype(np.float32)
        v = (xv @ w_v_t).reshape(clen, cfg.n_heads, cfg.head_dim).astype(np.float32)

        w_raw = w0 + (np.tanh(xw @ w1_t) @ w2_t)
        decay = np.exp(_DECAY_SCALE * _sigmoid(w_raw)).reshape(clen, cfg.n_heads, cfg.head_dim).astype(np.float32)

        a_raw = a0 + ((xa @ a1_t) @ a2_t)
        a = _sigmoid(a_raw).reshape(clen, cfg.n_heads, cfg.head_dim).astype(np.float32)

        g = (_sigmoid(xg @ g1_t) @ g2_t).astype(np.float32)

        kk_raw = (k.reshape(clen, -1) * k_k).reshape(clen, cfg.n_heads, cfg.head_dim)
        kk = (kk_raw / np.sqrt(np.sum(kk_raw * kk_raw, axis=-1, keepdims=True) + np.float32(1e-12))).astype(np.float32)
        k_tilde = (k * (np.float32(1.0) + (a - np.float32(1.0)) * k_a)).astype(np.float32)

        cur_s = state.wkv_state[layer_idx]
        y_c = np.empty((clen, cfg.n_heads, cfg.head_dim), dtype=np.float32)
        for t in range(clen):
            y_t, cur_s = rwkv7_wkv_step(cur_s, r[t], decay[t], k_tilde[t], v[t], kk[t], a[t])
            y_c[t] = y_t
        state.wkv_state[layer_idx] = cur_s

        bonus = np.sum(r * k_tilde * r_k, axis=-1, keepdims=True) * v
        y_norm = _group_norm_heads_2d(y_c.reshape(clen, -1), w["ln_x_w"], w["ln_x_b"], cfg.n_heads, eps=cfg.group_norm_eps)
        y_combined = (y_norm + bonus.reshape(clen, -1)) * g
        out[start:end] = (chunk + (y_combined @ w_o_t)).astype(np.float32)

    return out


def rwkv7_channel_mix_step(
    x: NDArray[Any],
    layer_idx: int,
    w: Mapping[str, NDArray[Any]],
    state: Rwkv7State,
) -> NDArray[Any]:
    """RWKV-7 Channel-Mixing block (token shift + squared ReLU FFN)."""
    xn = layernorm(x, w["ln2_w"], w["ln2_b"]).astype(np.float32)
    xk = xn + (state.ffn_x_prev[layer_idx] - xn) * w["ffn_x_k"]
    state.ffn_x_prev[layer_idx] = xn
    hidden = relu2(w["ffn_key"] @ xk)
    return (x + (w["ffn_value"] @ hidden)).astype(np.float32)


def rwkv7_channel_mix_sequence(
    xs: NDArray[Any],
    layer_idx: int,
    w: Mapping[str, NDArray[Any]],
    state: Rwkv7State,
    *,
    chunk_size: int = 64,
) -> NDArray[Any]:
    """T3160.2.2: Chunked RWKV-7 Channel-Mixing over `(seq_len, dim)` updating `state` in place."""
    if isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    arr = np.asarray(xs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != state.dim:
        raise ValueError(f"Expected xs of shape (seq_len, {state.dim}), got {arr.shape}")
    seq_len = arr.shape[0]
    if seq_len == 0:
        return np.empty((0, state.dim), dtype=np.float32)

    out = np.empty((seq_len, state.dim), dtype=np.float32)
    ffn_key_t = np.asarray(w["ffn_key"], dtype=np.float32).T
    ffn_val_t = np.asarray(w["ffn_value"], dtype=np.float32).T
    ffn_x_k = np.asarray(w["ffn_x_k"], dtype=np.float32)[None, :]

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        clen = end - start
        chunk = arr[start:end]
        xn = _layernorm_2d(chunk, w["ln2_w"], w["ln2_b"])
        prev_row = state.ffn_x_prev[layer_idx][None, :]
        x_prev = np.concatenate([prev_row, xn[:-1]], axis=0) if clen > 1 else prev_row
        xk = xn + (x_prev - xn) * ffn_x_k
        state.ffn_x_prev[layer_idx] = xn[-1]
        hidden = relu2(xk @ ffn_key_t)
        out[start:end] = (chunk + (hidden @ ffn_val_t)).astype(np.float32)

    return out


def rwkv7_forward_step(
    token_id: int,
    cfg: Rwkv7Config,
    model_weights: Mapping[str, Any],
    state: Rwkv7State,
) -> NDArray[Any]:
    """Run one RWKV-7 forward step with O(1) constant memory."""
    x = np.asarray(model_weights["embed_tokens"][int(token_id)], dtype=np.float32).copy()
    for layer_idx in range(cfg.n_layers):
        lw = model_weights["layers"][layer_idx]
        x = rwkv7_time_mix_step(x, layer_idx, cfg, lw, state)
        x = rwkv7_channel_mix_step(x, layer_idx, lw, state)
    state.pos += 1
    x_out = layernorm(x, model_weights["ln_out_w"], model_weights["ln_out_b"]).astype(np.float32)
    return (model_weights["head"] @ x_out).astype(np.float32)


def rwkv7_forward_sequence(
    token_ids: Sequence[int] | NDArray[Any],
    cfg: Rwkv7Config,
    model_weights: Mapping[str, Any],
    state: Rwkv7State,
    *,
    chunk_size: int = 64,
) -> NDArray[Any]:
    """T3160.2.2: Run a token sequence through RWKV-7 using chunked execution with O(1) state."""
    ids = [int(t) for t in token_ids]
    seq_len = len(ids)
    if seq_len == 0:
        return np.empty((0, cfg.vocab_size), dtype=np.float32)
    embed = np.asarray(model_weights["embed_tokens"], dtype=np.float32)
    x = embed[ids].copy()
    for layer_idx in range(cfg.n_layers):
        lw = model_weights["layers"][layer_idx]
        x = rwkv7_time_mix_sequence(x, layer_idx, cfg, lw, state, chunk_size=chunk_size)
        x = rwkv7_channel_mix_sequence(x, layer_idx, lw, state, chunk_size=chunk_size)
    state.pos += seq_len
    x_out = _layernorm_2d(x, model_weights["ln_out_w"], model_weights["ln_out_b"])
    head_t = np.asarray(model_weights["head"], dtype=np.float32).T
    return (x_out @ head_t).astype(np.float32)
