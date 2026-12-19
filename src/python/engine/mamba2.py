"""T3068: Pure-NumPy Mamba2 SSD (Structured State Space Duality) single-step & prefill kernel.

Supports hybrid SSM / Mamba2 architectures (Falcon-H1, Nemotron-H, Jamba, Bamba, Granite 4.0 Hybrid):
- Constant-memory O(1) `Mamba2State` holding `conv_state` and `ssm_state`
- Binary snapshot/restore (`Mamba2Snapshot`, `snapshot()`, `restore()`, `to_bytes()`, `from_bytes()`)
- Depthwise causal `conv1d` with SiLU activation
- Discretization with `dt_bias`, `A_log` (`A = -exp(A_log)`), and skip connection `D`
- Gated / Group RMSNorm (`norm_before_gate=True/False`)
- Single-token decode (`mamba2_step`) and chunked SSD prefill (`mamba2_prefill`)
"""
from __future__ import annotations

import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

_np_any: Any = np
_EINSUM: Callable[..., NDArray[Any]] = _np_any.einsum

_SNAPSHOT_MAGIC = b"MAMBA2SP"
_SNAPSHOT_VERSION = 1


def silu(x: NDArray[Any]) -> NDArray[Any]:
    """Elementwise SiLU / Swish activation in float32."""
    x_f32 = np.asarray(x, dtype=np.float32)
    return x_f32 / (np.float32(1.0) + np.exp(np.clip(-x_f32, np.float32(-80.0), np.float32(80.0))))


def softplus(x: NDArray[Any]) -> NDArray[Any]:
    """Numerically stable softplus: log(1 + exp(x)) in float32."""
    x_f32 = np.asarray(x, dtype=np.float32)
    # Use log1p(exp(-|x|)) + max(x, 0) for full float32 stability.
    return np.maximum(x_f32, np.float32(0.0)) + np.log1p(np.exp(-np.abs(x_f32)))


def group_rmsnorm(
    x: NDArray[Any],
    weight: NDArray[Any],
    n_groups: int,
    eps: float = 1e-5,
) -> NDArray[Any]:
    """Group RMSNorm over the last axis (supports `(d_inner,)` or `(seq_len, d_inner)`)."""
    arr = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32).reshape(-1)
    d_inner = w.shape[0]
    if n_groups <= 0 or d_inner % n_groups != 0:
        raise ValueError(f"d_inner ({d_inner}) must be divisible by positive n_groups ({n_groups})")
    group_size = d_inner // n_groups
    orig_shape = arr.shape
    flat = arr.reshape(-1, n_groups, group_size)
    rms = np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True) + np.float32(eps))
    normed = (flat / rms).reshape(-1, d_inner) * w[None, :]
    return normed.reshape(orig_shape).astype(np.float32)


def gated_group_rmsnorm(
    y: NDArray[Any],
    gate: NDArray[Any],
    weight: NDArray[Any],
    n_groups: int,
    eps: float = 1e-5,
    *,
    norm_before_gate: bool = False,
) -> NDArray[Any]:
    """Gated Group RMSNorm matching Mamba2's `RMSNormGated`."""
    g = silu(gate)
    if norm_before_gate:
        return (group_rmsnorm(y, weight, n_groups, eps=eps) * g).astype(np.float32)
    return group_rmsnorm(np.asarray(y, dtype=np.float32) * g, weight, n_groups, eps=eps)


@dataclass(frozen=True)
class Mamba2Config:
    """Dimensions and hyperparameters for a Mamba2 SSD layer stack."""

    d_model: int
    n_heads: int
    head_dim: int
    state_size: int
    n_groups: int = 1
    conv_kernel: int = 4
    n_layers: int = 1
    rms_norm_eps: float = 1e-5
    norm_before_gate: bool = False
    chunk_size: int = 64
    dt_limit: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("d_model", "n_heads", "head_dim", "state_size", "n_groups", "conv_kernel", "n_layers", "chunk_size"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if self.n_heads % self.n_groups != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_groups ({self.n_groups})")
        if self.d_inner % self.n_groups != 0:
            raise ValueError(f"d_inner ({self.d_inner}) must be divisible by n_groups ({self.n_groups})")
        if self.rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps!r}")

    @property
    def d_inner(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def conv_dim(self) -> int:
        return self.d_inner + 2 * self.n_groups * self.state_size

    @property
    def conv_state_len(self) -> int:
        return max(0, self.conv_kernel - 1)

    @property
    def state_bytes_per_layer(self) -> int:
        conv_elems = self.conv_state_len * self.conv_dim
        ssm_elems = self.n_heads * self.head_dim * self.state_size
        return (conv_elems + ssm_elems) * 4

    @property
    def state_bytes(self) -> int:
        return self.n_layers * self.state_bytes_per_layer

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> Mamba2Config:
        d_model = int(cfg.get("d_model", cfg.get("hidden_size", 0)))
        n_heads = int(cfg.get("n_heads", cfg.get("mamba_n_heads", cfg.get("mamba_num_heads", 0))))
        head_dim = int(cfg.get("head_dim", cfg.get("mamba_d_head", cfg.get("mamba_head_dim", 0))))
        state_size = int(cfg.get("state_size", cfg.get("mamba_d_state", cfg.get("ssm_state_size", 128))))
        n_groups = int(cfg.get("n_groups", cfg.get("mamba_n_groups", cfg.get("n_ssm_groups", 1))))
        conv_kernel = int(cfg.get("conv_kernel", cfg.get("mamba_d_conv", cfg.get("mamba_conv_kernel", 4))))
        n_layers = int(cfg.get("n_layers", cfg.get("num_hidden_layers", 1)))
        rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
        norm_before_gate = bool(cfg.get("norm_before_gate", False))
        chunk_size = int(cfg.get("chunk_size", cfg.get("mamba_chunk_size", 64)))
        raw_limit = cfg.get("dt_limit")
        dt_limit = (float(raw_limit[0]), float(raw_limit[1])) if raw_limit is not None else None
        return cls(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            state_size=state_size,
            n_groups=n_groups,
            conv_kernel=conv_kernel,
            n_layers=n_layers,
            rms_norm_eps=rms_norm_eps,
            norm_before_gate=norm_before_gate,
            chunk_size=chunk_size,
            dt_limit=dt_limit,
        )


@dataclass(frozen=True)
class Mamba2Snapshot:
    """Immutable snapshot of a Mamba2 layer or stack state."""

    pos: int
    conv_state: NDArray[Any]
    ssm_state: NDArray[Any]

    def to_bytes(self) -> bytes:
        n_layers, conv_state_len, conv_dim = self.conv_state.shape
        _, n_heads, head_dim, state_size = self.ssm_state.shape
        header = struct.pack(
            "<8sIIIIIIII",
            _SNAPSHOT_MAGIC,
            _SNAPSHOT_VERSION,
            self.pos,
            n_layers,
            conv_state_len,
            conv_dim,
            n_heads,
            head_dim,
            state_size,
        )
        return (
            header
            + np.ascontiguousarray(self.conv_state, dtype=np.float32).tobytes()
            + np.ascontiguousarray(self.ssm_state, dtype=np.float32).tobytes()
        )

    @classmethod
    def from_bytes(cls, blob: bytes) -> Mamba2Snapshot:
        header_fmt = "<8sIIIIIIII"
        header_size = struct.calcsize(header_fmt)
        if len(blob) < header_size:
            raise ValueError("Mamba2 snapshot buffer too short")
        (
            magic,
            version,
            pos,
            n_layers,
            conv_state_len,
            conv_dim,
            n_heads,
            head_dim,
            state_size,
        ) = struct.unpack_from(header_fmt, blob, 0)
        if magic != _SNAPSHOT_MAGIC or version != _SNAPSHOT_VERSION:
            raise ValueError(f"Invalid Mamba2 snapshot header: magic={magic!r}, version={version}")
        conv_n = n_layers * conv_state_len * conv_dim
        ssm_n = n_layers * n_heads * head_dim * state_size
        expected = header_size + (conv_n + ssm_n) * 4
        if len(blob) != expected:
            raise ValueError(f"Mamba2 snapshot byte length {len(blob)} != expected {expected}")
        conv_state = (
            np.frombuffer(blob, dtype=np.float32, count=conv_n, offset=header_size)
            .reshape(n_layers, conv_state_len, conv_dim)
            .copy()
        )
        ssm_state = (
            np.frombuffer(blob, dtype=np.float32, count=ssm_n, offset=header_size + conv_n * 4)
            .reshape(n_layers, n_heads, head_dim, state_size)
            .copy()
        )
        return cls(pos=int(pos), conv_state=conv_state, ssm_state=ssm_state)


class Mamba2State:
    """Mutable constant-size O(1) recurrent state container for Mamba2 SSD layers."""

    family_kind: Final[str] = "mamba2"

    def __init__(self, cfg: Mamba2Config) -> None:
        self.cfg = cfg
        self.pos = 0
        self.conv_state = np.zeros((cfg.n_layers, cfg.conv_state_len, cfg.conv_dim), dtype=np.float32)
        self.ssm_state = np.zeros((cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.state_size), dtype=np.float32)

    @property
    def kv_cache_bytes(self) -> int:
        return 0

    @property
    def memory_bytes(self) -> int:
        return int(self.conv_state.nbytes + self.ssm_state.nbytes)

    def state_bytes(self) -> int:
        """T3160.2.2: Unified O(1) recurrent state footprint in bytes."""
        return self.memory_bytes

    def reset(self) -> None:
        self.pos = 0
        self.conv_state.fill(0.0)
        self.ssm_state.fill(0.0)

    def snapshot(self) -> Mamba2Snapshot:
        return Mamba2Snapshot(
            pos=self.pos,
            conv_state=self.conv_state.copy(),
            ssm_state=self.ssm_state.copy(),
        )

    def restore(self, snap: Mamba2Snapshot) -> None:
        if snap.conv_state.shape != self.conv_state.shape or snap.ssm_state.shape != self.ssm_state.shape:
            raise ValueError(
                f"Mamba2 snapshot shape mismatch: "
                f"conv {snap.conv_state.shape} != {self.conv_state.shape}, "
                f"ssm {snap.ssm_state.shape} != {self.ssm_state.shape}"
            )
        self.pos = int(snap.pos)
        self.conv_state[...] = snap.conv_state
        self.ssm_state[...] = snap.ssm_state


def _conv1d_step(
    x_bc: NDArray[Any],
    conv_state: NDArray[Any],
    conv_weight: NDArray[Any],
    conv_bias: NDArray[Any] | None,
) -> NDArray[Any]:
    """Apply one step of causal depthwise conv1d, updating `conv_state` in place."""
    w = np.asarray(conv_weight, dtype=np.float32)
    if w.ndim == 3 and w.shape[1] == 1:
        # Hugging Face format: (conv_dim, 1, conv_kernel) -> (conv_kernel, conv_dim)
        w = w[:, 0, :].T
    elif w.shape[1] != x_bc.shape[0] and w.shape[0] == x_bc.shape[0]:
        w = w.T
    k_minus_1 = conv_state.shape[0]
    if k_minus_1 > 0:
        out = (w[:-1] * conv_state).sum(axis=0) + w[-1] * x_bc
        if k_minus_1 > 1:
            conv_state[:-1] = conv_state[1:]
        conv_state[-1] = x_bc
    else:
        out = w[-1] * x_bc
    if conv_bias is not None:
        out = out + np.asarray(conv_bias, dtype=np.float32)
    return out.astype(np.float32)


def _conv1d_prefill(
    x_bc_seq: NDArray[Any],
    conv_state: NDArray[Any],
    conv_weight: NDArray[Any],
    conv_bias: NDArray[Any] | None,
) -> NDArray[Any]:
    """Apply causal depthwise conv1d over `(seq_len, conv_dim)`, updating `conv_state` in place."""
    seq_len, conv_dim = x_bc_seq.shape
    w = np.asarray(conv_weight, dtype=np.float32)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :].T
    elif w.shape[1] != conv_dim and w.shape[0] == conv_dim:
        w = w.T
    kernel = w.shape[0]
    k_minus_1 = conv_state.shape[0]
    if seq_len == 0:
        return np.empty((0, conv_dim), dtype=np.float32)
    padded = np.concatenate([conv_state, x_bc_seq], axis=0) if k_minus_1 > 0 else x_bc_seq
    out = np.zeros((seq_len, conv_dim), dtype=np.float32)
    for k in range(kernel):
        out += padded[k : k + seq_len] * w[k][None, :]
    if conv_bias is not None:
        out += np.asarray(conv_bias, dtype=np.float32)[None, :]
    if k_minus_1 > 0:
        conv_state[...] = padded[-k_minus_1:]
    return out


def _compute_dt_and_a(
    dt: NDArray[Any],
    dt_bias: NDArray[Any],
    a_log: NDArray[Any],
    dt_limit: tuple[float, float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Compute discretized `dt_soft` and continuous decay `A = -exp(A_log)`."""
    dt_soft = softplus(np.asarray(dt, dtype=np.float32) + np.asarray(dt_bias, dtype=np.float32))
    if dt_limit is not None:
        lo, hi = dt_limit
        dt_soft = np.clip(dt_soft, np.float32(lo), np.float32(hi))
    a = -np.exp(np.asarray(a_log, dtype=np.float32))
    return dt_soft, a


def _ssd_step_core(
    x_t: NDArray[Any],
    b_t: NDArray[Any],
    c_t: NDArray[Any],
    dt_soft: NDArray[Any],
    a: NDArray[Any],
    d_skip: NDArray[Any],
    ssm_state: NDArray[Any],
) -> NDArray[Any]:
    """Single-step Mamba2 SSM update, modifying `ssm_state` `(H, P, N)` in place."""
    d_a = np.exp(a * dt_soft)  # (H,)
    # x_t: (H, P), b_t: (H, N), c_t: (H, N)
    ssm_state *= d_a[:, None, None]
    ssm_state += (dt_soft[:, None] * x_t)[:, :, None] * b_t[:, None, :]
    y = _EINSUM("hpn,hn->hp", ssm_state, c_t)
    d_arr = np.asarray(d_skip, dtype=np.float32)
    if d_arr.ndim == 1:
        y = y + d_arr[:, None] * x_t
    else:
        y = y + d_arr * x_t
    return y.astype(np.float32)


def _ssd_prefill_chunked(
    x_seq: NDArray[Any],
    b_seq: NDArray[Any],
    c_seq: NDArray[Any],
    dt_seq: NDArray[Any],
    a: NDArray[Any],
    d_skip: NDArray[Any],
    ssm_state: NDArray[Any],
    chunk_size: int,
) -> NDArray[Any]:
    """Chunked SSD prefill matching `_ssd_step_core` step-by-step, updating `ssm_state` in place."""
    seq_len, n_heads, head_dim = x_seq.shape
    y_out = np.empty((seq_len, n_heads, head_dim), dtype=np.float32)
    d_arr = np.asarray(d_skip, dtype=np.float32)
    d_bcast = d_arr[None, :, None] if d_arr.ndim == 1 else d_arr[None, :, :]

    # Work in float64 for chunk cumulative log-decay differences to keep parity tight.
    a_f64 = np.asarray(a, dtype=np.float64)
    state_f64 = np.asarray(ssm_state, dtype=np.float64)

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        clen = end - start

        x_c = np.asarray(x_seq[start:end], dtype=np.float64)  # (C, H, P)
        b_c = np.asarray(b_seq[start:end], dtype=np.float64)  # (C, H, N)
        c_c = np.asarray(c_seq[start:end], dtype=np.float64)  # (C, H, N)
        dt_c = np.asarray(dt_seq[start:end], dtype=np.float64)  # (C, H)

        log_da = dt_c * a_f64[None, :]  # (C, H), <= 0
        cs = np.cumsum(log_da, axis=0)  # (C, H)

        # Scaled input: dt * x -> (C, H, P)
        dx_c = dt_c[:, :, None] * x_c

        # 1. Intra-chunk diagonal term: L[i, j, h] = exp(cs[i, h] - cs[j, h]) for i >= j
        tril = np.tril(np.ones((clen, clen), dtype=np.bool_))
        diff = cs[:, None, :] - cs[None, :, :]  # (C, C, H)
        l_mat = np.where(tril[:, :, None], np.exp(np.minimum(diff, 0.0)), 0.0)
        cb = _EINSUM("ihn,jhn->ijh", c_c, b_c)  # (C, C, H)
        y_diag = _EINSUM("ijh,ijh,jhp->ihp", l_mat, cb, dx_c)

        # 2. Inter-chunk state-to-output term
        decay_from_start = np.exp(cs)  # (C, H)
        y_off = _EINSUM("hpn,ihn->ihp", state_f64, c_c) * decay_from_start[:, :, None]

        y_out[start:end] = (y_diag + y_off).astype(np.float32)

        # 3. State update for end of chunk
        decay_end = np.exp(cs[-1])  # (H,)
        decay_to_end = np.exp(np.minimum(cs[-1][None, :] - cs, 0.0))  # (C, H)
        state_f64 *= decay_end[:, None, None]
        state_f64 += _EINSUM("jh,jhp,jhn->hpn", decay_to_end, dx_c, b_c)

    ssm_state[...] = state_f64.astype(np.float32)
    y_out += (d_bcast * x_seq).astype(np.float32)
    return y_out


def mamba2_step(
    x_hidden: NDArray[Any],
    weights: Mapping[str, NDArray[Any]],
    cfg: Mamba2Config,
    state: Mamba2State,
    layer_idx: int = 0,
) -> NDArray[Any]:
    """Run one token through a Mamba2 SSD layer, updating `state` in place."""
    x = np.asarray(x_hidden, dtype=np.float32)
    proj = np.asarray(weights["in_proj"], dtype=np.float32) @ x
    in_proj_bias = weights.get("in_proj_bias")
    if in_proj_bias is not None:
        proj = proj + np.asarray(in_proj_bias, dtype=np.float32)

    d_inner = cfg.d_inner
    conv_dim = cfg.conv_dim
    z = proj[:d_inner]
    x_bc = proj[d_inner : d_inner + conv_dim]
    dt = proj[d_inner + conv_dim : d_inner + conv_dim + cfg.n_heads]

    conv_out = _conv1d_step(
        x_bc,
        state.conv_state[layer_idx],
        weights["conv1d_weight"],
        weights.get("conv1d_bias"),
    )
    x_bc_act = silu(conv_out)

    gn = cfg.n_groups * cfg.state_size
    x_t = x_bc_act[:d_inner].reshape(cfg.n_heads, cfg.head_dim)
    b_g = x_bc_act[d_inner : d_inner + gn].reshape(cfg.n_groups, cfg.state_size)
    c_g = x_bc_act[d_inner + gn : d_inner + 2 * gn].reshape(cfg.n_groups, cfg.state_size)

    repeat = cfg.n_heads // cfg.n_groups
    b_h = np.repeat(b_g, repeat, axis=0)
    c_h = np.repeat(c_g, repeat, axis=0)

    dt_soft, a = _compute_dt_and_a(dt, weights["dt_bias"], weights["A_log"], cfg.dt_limit)
    y = _ssd_step_core(x_t, b_h, c_h, dt_soft, a, weights["D"], state.ssm_state[layer_idx])
    y_norm = gated_group_rmsnorm(
        y.reshape(-1),
        z,
        weights["norm_weight"],
        cfg.n_groups,
        eps=cfg.rms_norm_eps,
        norm_before_gate=cfg.norm_before_gate,
    )
    out = np.asarray(weights["out_proj"], dtype=np.float32) @ y_norm
    out_proj_bias = weights.get("out_proj_bias")
    if out_proj_bias is not None:
        out = out + np.asarray(out_proj_bias, dtype=np.float32)
    return out.astype(np.float32)


def mamba2_prefill(
    x_seq: NDArray[Any],
    weights: Mapping[str, NDArray[Any]],
    cfg: Mamba2Config,
    state: Mamba2State,
    layer_idx: int = 0,
    *,
    chunk_size: int | None = None,
) -> NDArray[Any]:
    """Run a `(seq_len, d_model)` sequence through a Mamba2 SSD layer using chunked SSD."""
    xs = np.asarray(x_seq, dtype=np.float32)
    if xs.ndim != 2 or xs.shape[1] != cfg.d_model:
        raise ValueError(f"Expected x_seq of shape (seq_len, {cfg.d_model}), got {xs.shape}")
    resolved_chunk = cfg.chunk_size if chunk_size is None else int(chunk_size)
    if isinstance(chunk_size, bool) or resolved_chunk <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    seq_len = xs.shape[0]
    if seq_len == 0:
        return np.empty((0, cfg.d_model), dtype=np.float32)

    proj = xs @ np.asarray(weights["in_proj"], dtype=np.float32).T
    in_proj_bias = weights.get("in_proj_bias")
    if in_proj_bias is not None:
        proj = proj + np.asarray(in_proj_bias, dtype=np.float32)[None, :]

    d_inner = cfg.d_inner
    conv_dim = cfg.conv_dim
    z = proj[:, :d_inner]
    x_bc = proj[:, d_inner : d_inner + conv_dim]
    dt = proj[:, d_inner + conv_dim : d_inner + conv_dim + cfg.n_heads]

    conv_out = _conv1d_prefill(
        x_bc,
        state.conv_state[layer_idx],
        weights["conv1d_weight"],
        weights.get("conv1d_bias"),
    )
    x_bc_act = silu(conv_out)

    gn = cfg.n_groups * cfg.state_size
    x_h = x_bc_act[:, :d_inner].reshape(seq_len, cfg.n_heads, cfg.head_dim)
    b_g = x_bc_act[:, d_inner : d_inner + gn].reshape(seq_len, cfg.n_groups, cfg.state_size)
    c_g = x_bc_act[:, d_inner + gn : d_inner + 2 * gn].reshape(seq_len, cfg.n_groups, cfg.state_size)

    repeat = cfg.n_heads // cfg.n_groups
    b_h = np.repeat(b_g, repeat, axis=1)
    c_h = np.repeat(c_g, repeat, axis=1)

    dt_soft, a = _compute_dt_and_a(dt, weights["dt_bias"], weights["A_log"], cfg.dt_limit)
    y = _ssd_prefill_chunked(
        x_h,
        b_h,
        c_h,
        dt_soft,
        a,
        weights["D"],
        state.ssm_state[layer_idx],
        chunk_size=resolved_chunk,
    )
    y_norm = gated_group_rmsnorm(
        y.reshape(seq_len, d_inner),
        z,
        weights["norm_weight"],
        cfg.n_groups,
        eps=cfg.rms_norm_eps,
        norm_before_gate=cfg.norm_before_gate,
    )
    out = y_norm @ np.asarray(weights["out_proj"], dtype=np.float32).T
    out_proj_bias = weights.get("out_proj_bias")
    if out_proj_bias is not None:
        out = out + np.asarray(out_proj_bias, dtype=np.float32)[None, :]
    return out.astype(np.float32)


__all__ = [
    "Mamba2Config",
    "Mamba2Snapshot",
    "Mamba2State",
    "gated_group_rmsnorm",
    "group_rmsnorm",
    "mamba2_prefill",
    "mamba2_step",
    "silu",
    "softplus",
]
