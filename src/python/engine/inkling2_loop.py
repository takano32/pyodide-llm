"""Inkling-2-Mini (``inkling2_loop``) looped MoE transformer reference engine (T3179.2).

Implements the exact forward pass and GGUF metadata/tensor conventions of
``thinkingmachines/Inkling-2-Mini`` (as standardized in ``llama.cpp``
``src/models/inkling2.cpp`` and ``src/models/inkling2-loop.cpp``):

- Looped Transformer core: ``n_phys`` physical layers (24) with ``[core_start, core_end)``
  executed ``n_passes`` times (3 passes -> 48 logical cache slots), sharing physical weights
  while keeping independent KV and short-convolution states per logical slot.
- Cross-pass loop controllers (``pass >= 1``): low-rank (``gate_rank = 64``) gated residual
  ``(1 - forget) * cur + gain * msg`` driven by attention-over-depth ``msg_query`` over the
  previous pass's residual bank.
- Block Attention Residuals (``attn_res_block_size = 6``): learned depth-mixing queries over
  RMS-normalized prior block outputs and current state.
- Causal short convolutions (``n_conv = 4``) on K, V, attention output, and FFN output, plus
  input-dependent per-head dynamic taps on full-attention K/V.
- RoPE-free Attention with learned relative-position bias (``d_rel = 16``), Q/K/R L2 norm
  clipping, parameter-free V RMSNorm, log-scaled full-attention positions ``tau``, per-query
  sink logits, and sigmoid output gate.
- Sparse MoE (128 experts / top-8) with sigmoid router + bias + ``route_scale`` and
  soft-capped SiTU activation (``situ_beta``, ``situ_linear_beta``).
- Final logit softcapping (``30.0``) and unpadded vocabulary slicing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

LOOP_CTRL_Q = 0
LOOP_CTRL_K = 1
LOOP_CTRL_V = 2
LOOP_CTRL_FFN = 3
LOOP_CTRL_COUNT = 4


@dataclass(frozen=True)
class Inkling2LoopConfig:
    """Hyperparameters for ``inkling2_loop`` (or non-looped ``inkling2``)."""

    n_embd: int
    n_phys: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_vocab_padded: int
    n_vocab_unpadded: int
    n_expert: int
    n_expert_used: int
    n_ff_exp: int
    is_swa: tuple[bool, ...]
    swa_window: int = 1024
    n_relative: int = 16
    n_relative_extent: int = 1024
    f_relative_clip: float = 8.0
    f_qk_clip: float = 22.627416997969522
    n_log_scale_floor: int = 8192
    f_log_scale_alpha: float = 0.1
    f_norm_rms_eps: float = 1e-6
    n_shortconv_l_cache: int = 4
    attn_res_block_size: int = 6
    situ_beta: float = 4.0
    situ_linear_beta: float = 25.0
    expert_weights_scale: float = 8.0
    f_final_logit_softcapping: float = 30.0
    core_start: int = 0
    core_end: int = 0
    n_passes: int = 1
    gate_rank: int = 0
    varying: bool = False

    def __post_init__(self) -> None:
        if len(self.is_swa) != self.n_phys:
            raise ValueError(
                f"is_swa length ({len(self.is_swa)}) must equal n_phys ({self.n_phys})"
            )
        if self.n_vocab_unpadded <= 0 or self.n_vocab_unpadded > self.n_vocab_padded:
            raise ValueError("invalid vocab_size / vocab_size_unpadded")
        if self.n_head <= 0 or self.n_head_kv <= 0 or self.n_head % self.n_head_kv != 0:
            raise ValueError("invalid n_head / n_head_kv")
        if self.n_shortconv_l_cache < 2 or self.n_shortconv_l_cache > 64:
            raise ValueError("n_shortconv_l_cache must be in [2, 64]")
        if self.attn_res_block_size <= 0:
            raise ValueError("attn_res_block_size must be positive")
        if self.n_passes > 1:
            if (
                self.gate_rank <= 0
                or self.core_start <= 0
                or self.core_start >= self.core_end
                or self.core_end > self.n_phys
                or self.core_start % self.attn_res_block_size != 0
                or self.core_end % self.attn_res_block_size != 0
            ):
                raise ValueError("invalid inkling2_loop core/pass/block configuration")

    @property
    def n_slots(self) -> int:
        if self.n_passes <= 1:
            return self.n_phys
        return self.n_phys + (self.n_passes - 1) * (self.core_end - self.core_start)

    @property
    def n_kv_dim(self) -> int:
        return self.n_head_kv * self.head_dim

    def layer_phys(self, slot: int) -> int:
        if slot < self.n_phys:
            return slot
        span = self.core_end - self.core_start
        return self.core_start + (slot - self.n_phys) % span

    def cache_slot(self, ip: int, pass_idx: int) -> int:
        if pass_idx == 0:
            return ip
        return self.n_phys + (pass_idx - 1) * (self.core_end - self.core_start) + (ip - self.core_start)

    def slot_is_swa(self, slot: int) -> bool:
        return self.is_swa[self.layer_phys(slot)]

    @classmethod
    def from_gguf_metadata(cls, meta: Mapping[str, Any]) -> Inkling2LoopConfig:
        """Parse ``inkling2_loop`` or ``inkling2`` GGUF metadata dictionary."""
        arch = str(meta.get("general.architecture", "inkling2_loop")).strip().lower()
        prefix = arch if f"{arch}.embedding_length" in meta else "inkling2_loop"
        if f"{prefix}.embedding_length" not in meta and "inkling2.embedding_length" in meta:
            prefix = "inkling2"

        def req(key: str) -> Any:
            full = f"{prefix}.{key}"
            if full not in meta:
                raise KeyError(f"missing GGUF metadata key: {full}")
            return meta[full]

        def opt(key: str, default: Any) -> Any:
            return meta.get(f"{prefix}.{key}", default)

        n_phys = int(req("block_count"))
        raw_swa = req("attention.sliding_window_pattern")
        is_swa = tuple(bool(x) for x in raw_swa)
        n_ff_raw: Any = req("expert_feed_forward_length")
        if isinstance(n_ff_raw, (list, tuple)):
            ff_seq = cast(list[int], list(cast(list[Any], n_ff_raw)))
            n_ff_exp = int(ff_seq[0])
        else:
            n_ff_exp = int(n_ff_raw)

        n_passes = int(opt("loop.count", 1))
        core_start = int(opt("loop.start", 0))
        core_end = int(opt("loop.end", 0))
        gate_rank = int(opt("loop.gate_rank", 0))
        varying = bool(opt("loop.varying", False))

        return cls(
            n_embd=int(req("embedding_length")),
            n_phys=n_phys,
            n_head=int(req("attention.head_count")),
            n_head_kv=int(req("attention.head_count_kv")),
            head_dim=int(req("attention.key_length")),
            n_vocab_padded=int(req("vocab_size")),
            n_vocab_unpadded=int(req("vocab_size_unpadded")),
            n_expert=int(req("expert_count")),
            n_expert_used=int(req("expert_used_count")),
            n_ff_exp=n_ff_exp,
            is_swa=is_swa,
            swa_window=int(req("attention.sliding_window")),
            n_relative=int(req("attention.relative_length")),
            n_relative_extent=int(req("attention.relative_extent")),
            f_relative_clip=float(req("attention.relative_clip")),
            f_qk_clip=float(req("attention.qk_clip")),
            n_log_scale_floor=int(req("attention.log_scale_floor")),
            f_log_scale_alpha=float(req("attention.log_scale_alpha")),
            f_norm_rms_eps=float(req("attention.layer_norm_rms_epsilon")),
            n_shortconv_l_cache=int(req("shortconv.l_cache")),
            attn_res_block_size=int(req("attn_res.block_size")),
            situ_beta=float(req("activation.situ_beta")),
            situ_linear_beta=float(req("activation.situ_linear_beta")),
            expert_weights_scale=float(opt("expert_weights_scale", 1.0)),
            f_final_logit_softcapping=float(opt("final_logit_softcapping", 0.0)),
            core_start=core_start,
            core_end=core_end,
            n_passes=n_passes,
            gate_rank=gate_rank,
            varying=varying,
        )


@dataclass
class Inkling2LayerWeights:
    """Weights for one physical layer ``ip`` in ``[0, n_phys)``."""

    wq: FloatArray  # [n_head * head_dim, n_embd]
    wk: FloatArray  # [n_head_kv * head_dim, n_embd]
    wv: FloatArray  # [n_head_kv * head_dim, n_embd]
    wo: FloatArray  # [n_embd, n_head * head_dim]
    wqkv_gate: FloatArray  # [n_head * head_dim, n_embd]
    attn_q_clip: FloatArray  # [n_head, head_dim]
    attn_sink_proj: FloatArray  # [n_head, n_embd]
    attn_rel: FloatArray  # [n_head * n_relative, n_embd]
    attn_rel_bias: FloatArray  # [n_extent, n_relative]
    attn_rel_clip: FloatArray  # [n_head, n_relative]
    attn_k_conv: FloatArray  # [n_kv_dim, n_conv]
    attn_v_conv: FloatArray  # [n_kv_dim, n_conv]
    attn_post_conv: FloatArray  # [n_embd, n_conv]
    ffn_post_conv: FloatArray  # [n_embd, n_conv]
    ffn_res_query: FloatArray  # [1, n_embd]
    ffn_norm: FloatArray  # [n_embd]
    ffn_gate_inp: FloatArray  # [n_expert, n_embd]
    ffn_gate_up_exps: FloatArray  # [n_expert, 2 * n_ff_exp, n_embd]
    ffn_down_exps: FloatArray  # [n_expert, n_embd, n_ff_exp]
    attn_norm: FloatArray | None = None  # [n_embd] (SWA layers)
    attn_q_inp_norm: FloatArray | None = None  # [n_embd] (full-attention layers)
    attn_k_inp_norm: FloatArray | None = None  # [n_embd] (full-attention layers)
    attn_v_inp_norm: FloatArray | None = None  # [n_embd] (full-attention layers)
    attn_k_conv_proj: FloatArray | None = None  # [n_head_kv * n_conv, n_embd] (full layers)
    attn_v_conv_proj: FloatArray | None = None  # [n_head_kv * n_conv, n_embd] (full layers)
    attn_res_query: FloatArray | None = None  # [1 or 3, n_embd] (layers ip > 0)
    ffn_exp_probs_b: FloatArray | None = None  # [n_expert]


@dataclass
class Inkling2LoopControllerWeights:
    """Cross-pass controller weights for one looped physical core layer."""

    msg_query: FloatArray  # [4, n_embd]
    ctrl_down: tuple[FloatArray, FloatArray, FloatArray, FloatArray]  # each [gate_rank, 2 * n_embd]
    ctrl_gain: tuple[FloatArray, FloatArray, FloatArray, FloatArray]  # each [n_embd, gate_rank]
    ctrl_forget: tuple[FloatArray, FloatArray, FloatArray, FloatArray]  # each [n_embd, gate_rank]


@dataclass
class Inkling2LoopWeights:
    """Complete model weights for ``inkling2_loop``."""

    tok_embd: FloatArray  # [n_vocab_padded, n_embd]
    tok_norm: FloatArray  # [n_embd]
    output: FloatArray  # [n_vocab_padded, n_embd]
    output_norm: FloatArray  # [n_embd]
    output_res_query: FloatArray  # [1, n_embd]
    layers: tuple[Inkling2LayerWeights, ...]
    loop_layers: tuple[Inkling2LoopControllerWeights, ...] = ()


@dataclass
class Inkling2SlotCache:
    """Per-logical-slot KV and short-convolution state."""

    k_cache: FloatArray  # [max_len, n_head_kv, head_dim]
    v_cache: FloatArray  # [max_len, n_head_kv, head_dim]
    conv_k: FloatArray  # [n_conv - 1, n_kv_dim]
    conv_v: FloatArray  # [n_conv - 1, n_kv_dim]
    conv_attn: FloatArray  # [n_conv - 1, n_embd]
    conv_ffn: FloatArray  # [n_conv - 1, n_embd]


def _empty_slots() -> list[Inkling2SlotCache]:
    return []


@dataclass
class Inkling2LoopCache:
    """Full 48-slot recurrent + KV cache for ``inkling2_loop``."""

    config: Inkling2LoopConfig
    max_seq_len: int
    pos: int = 0
    slots: list[Inkling2SlotCache] = field(default_factory=lambda: _empty_slots())

    def __post_init__(self) -> None:
        if not self.slots:
            n_hist = self.config.n_shortconv_l_cache - 1
            for _ in range(self.config.n_slots):
                self.slots.append(
                    Inkling2SlotCache(
                        k_cache=np.zeros(
                            (self.max_seq_len, self.config.n_head_kv, self.config.head_dim),
                            dtype=np.float32,
                        ),
                        v_cache=np.zeros(
                            (self.max_seq_len, self.config.n_head_kv, self.config.head_dim),
                            dtype=np.float32,
                        ),
                        conv_k=np.zeros((n_hist, self.config.n_kv_dim), dtype=np.float32),
                        conv_v=np.zeros((n_hist, self.config.n_kv_dim), dtype=np.float32),
                        conv_attn=np.zeros((n_hist, self.config.n_embd), dtype=np.float32),
                        conv_ffn=np.zeros((n_hist, self.config.n_embd), dtype=np.float32),
                    )
                )


def rms_norm(x: FloatArray, weight: FloatArray | None, eps: float) -> FloatArray:
    """RMS normalization along the last axis."""
    sq = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.asarray(1.0 / np.sqrt(sq + np.float32(eps)), dtype=np.float32)
    out = np.asarray(x * inv, dtype=np.float32)
    if weight is not None:
        out = np.asarray(out * weight, dtype=np.float32)
    return out


def l2_clip(x: FloatArray, scale: FloatArray | None, threshold: float) -> FloatArray:
    """Apply optional per-channel scale, then clip each vector's L2 norm to ``threshold``."""
    cur = np.asarray(x * scale, dtype=np.float32) if scale is not None else x
    norm = np.sqrt(np.sum(cur * cur, axis=-1, keepdims=True, dtype=np.float32))
    denom = np.maximum(norm, np.float32(threshold))
    return np.asarray(cur * (np.float32(threshold) / denom), dtype=np.float32)


def attn_res_mix(
    blocks: list[FloatArray],
    cur: FloatArray,
    query: FloatArray,
    eps: float = 1e-6,
) -> FloatArray:
    """Attention-over-depth residual mixing: returns ``[n_queries, T, n_embd]``."""
    # Match llama.cpp ordering: [norm(b_{n-1}), ..., norm(b_0), norm(cur)]
    ordered: list[FloatArray] = [rms_norm(b, None, eps) for b in reversed(blocks)]
    ordered.append(rms_norm(cur, None, eps))
    # states: [T, S, D]
    states = np.stack(ordered, axis=1).astype(np.float32, copy=False)
    n_embd = cur.shape[-1]
    inv_sqrt = np.float32(1.0 / math.sqrt(float(n_embd)))
    # query: [Q, D], states: [T, S, D] -> scores: [T, Q, S]
    scores = np.asarray(
        np.matmul(query[None, :, :], np.swapaxes(states, 1, 2)), dtype=np.float32
    ) * inv_sqrt
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores, dtype=np.float32)
    probs = probs / np.sum(probs, axis=-1, keepdims=True, dtype=np.float32)
    # probs: [T, Q, S] @ states: [T, S, D] -> [T, Q, D] -> transpose to [Q, T, D]
    mixed = np.swapaxes(np.asarray(np.matmul(probs, states), dtype=np.float32), 0, 1)
    return np.asarray(mixed, dtype=np.float32)


def causal_short_conv(
    cur: FloatArray,
    weight: FloatArray,
    state: FloatArray,
    dynamic: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Causal short convolution with residual and optional per-head dynamic taps.

    ``cur``: ``[T, C]``, ``weight``: ``[C, n_conv]``, ``state``: ``[n_conv - 1, C]``,
    ``dynamic`` (optional): ``[T, n_heads, n_conv]``.
    Returns ``(out [T, C], new_state [n_conv - 1, C])``.
    """
    t_len, n_ch = cur.shape
    n_conv = weight.shape[1]
    n_hist = n_conv - 1
    # x: [n_hist + T, C]
    x = np.concatenate([state, cur], axis=0).astype(np.float32, copy=False)
    new_state = np.asarray(x[-n_hist:, :].copy(), dtype=np.float32)

    out = np.zeros((t_len, n_ch), dtype=np.float32)
    # llama.cpp ggml_ssm_conv aligns weight[:, 0] with oldest tap (lag = n_conv - 1)
    # and weight[:, n_conv - 1] with current token (lag = 0).
    for k in range(n_conv):
        window = x[k : k + t_len, :]
        out = out + window * weight[:, k][None, :]

    if dynamic is not None:
        n_heads = dynamic.shape[1]
        head_ch = n_ch // n_heads
        for lag in range(n_conv):
            # llama.cpp: tap index `lag` multiplies x shifted by `n_conv - 1 - lag`
            start_idx = n_conv - 1 - lag
            win = x[start_idx : start_idx + t_len, :].reshape(t_len, n_heads, head_ch)
            tap = dynamic[:, :, lag : lag + 1]
            out = out + (win * tap).reshape(t_len, n_ch)

    scale = np.float32(1.0 / math.sqrt(float((2 if dynamic is not None else 1) * n_conv + 1)))
    out = np.asarray((cur + out) * scale, dtype=np.float32)
    return out, new_state


def loop_control(
    cur: FloatArray,
    message: FloatArray,
    ctrl_down: FloatArray,
    ctrl_gain: FloatArray,
    ctrl_forget: FloatArray,
    eps: float = 1e-6,
) -> FloatArray:
    """Mix cross-pass message into looped layer input: ``(1 - forget) * cur + gain * message``."""
    gate_in = np.concatenate(
        [rms_norm(cur, None, eps), rms_norm(message, None, eps)],
        axis=-1,
    )
    hidden = np.asarray(gate_in @ ctrl_down.T, dtype=np.float32)
    gain = np.tanh(np.asarray(hidden @ ctrl_gain.T, dtype=np.float32))
    forget = np.tanh(np.asarray(hidden @ ctrl_forget.T, dtype=np.float32))
    return np.asarray((cur - forget * cur) + gain * message, dtype=np.float32)


def situ_activation(
    gate: FloatArray,
    up: FloatArray,
    beta: float,
    linear_beta: float,
) -> FloatArray:
    """Soft-capped SiTU activation: ``silu(cap(gate, beta)) * cap(up, linear_beta)``."""
    g_cap = np.asarray(np.float32(beta) * np.tanh(gate / np.float32(beta)), dtype=np.float32)
    u_cap = np.asarray(
        np.float32(linear_beta) * np.tanh(up / np.float32(linear_beta)),
        dtype=np.float32,
    )
    sig = np.asarray(1.0 / (1.0 + np.exp(-g_cap, dtype=np.float32)), dtype=np.float32)
    return np.asarray((g_cap * sig) * u_cap, dtype=np.float32)


def situ_moe_ffn(
    x: FloatArray,
    layer: Inkling2LayerWeights,
    cfg: Inkling2LoopConfig,
) -> FloatArray:
    """Sparse MoE FFN with sigmoid router, optional routing bias, and SiTU activation."""
    t_len, n_embd = x.shape
    logits = np.asarray(x @ layer.ffn_gate_inp.T, dtype=np.float32)
    probs = np.asarray(1.0 / (1.0 + np.exp(-logits, dtype=np.float32)), dtype=np.float32)
    selection_scores = (
        np.asarray(probs + layer.ffn_exp_probs_b[None, :], dtype=np.float32)
        if layer.ffn_exp_probs_b is not None
        else probs
    )
    k = cfg.n_expert_used
    out = np.zeros((t_len, n_embd), dtype=np.float32)
    for t in range(t_len):
        row_sel = selection_scores[t]
        top_idx = np.argpartition(row_sel, -k)[-k:]
        # deterministic descending sort for reproducibility
        top_idx = top_idx[np.argsort(-row_sel[top_idx])]
        weights = probs[t, top_idx]
        w_sum = float(np.sum(weights, dtype=np.float32))
        weights = weights / np.float32(max(w_sum, 1e-20))
        weights = weights * np.float32(cfg.expert_weights_scale)
        xt = x[t]
        acc = np.zeros((n_embd,), dtype=np.float32)
        for idx_pos in range(k):
            e = int(top_idx[idx_pos])
            gu = np.asarray(layer.ffn_gate_up_exps[e] @ xt, dtype=np.float32)
            gate = gu[: cfg.n_ff_exp]
            up = gu[cfg.n_ff_exp :]
            act = situ_activation(gate, up, cfg.situ_beta, cfg.situ_linear_beta)
            down = np.asarray(layer.ffn_down_exps[e] @ act, dtype=np.float32)
            acc = acc + down * np.float32(weights[idx_pos])
        out[t] = acc
    return out


def _compute_log_scale_tau(positions: IntArray, floor: int, alpha: float) -> FloatArray:
    pos_f = positions.astype(np.float32) + np.float32(1.0)
    ratio = np.maximum(pos_f / np.float32(floor), np.float32(1.0))
    return np.asarray(np.float32(1.0) + np.float32(alpha) * np.log(ratio), dtype=np.float32)


def _inkling2_prepare_qkv_inputs(
    cur: FloatArray,
    blocks: list[FloatArray],
    is_swa: bool,
    cfg: Inkling2LoopConfig,
    layer: Inkling2LayerWeights,
    messages: FloatArray | None = None,
    loop_ctrl: Inkling2LoopControllerWeights | None = None,
) -> list[FloatArray]:
    # 1. Attention Residual mixing (layers ip > 0)
    if layer.attn_res_query is not None:
        mixed = attn_res_mix(blocks, cur, layer.attn_res_query, cfg.f_norm_rms_eps)
        if is_swa:
            inputs = [mixed[0], mixed[0], mixed[0]]
        else:
            inputs = [mixed[0], mixed[1], mixed[2]]
    else:
        inputs = [cur, cur, cur]

    # 2. Cross-pass loop control on Q/K/V inputs
    if messages is not None and loop_ctrl is not None:
        for j in range(3):
            inputs[j] = loop_control(
                inputs[j],
                messages[LOOP_CTRL_Q + j],
                loop_ctrl.ctrl_down[LOOP_CTRL_Q + j],
                loop_ctrl.ctrl_gain[LOOP_CTRL_Q + j],
                loop_ctrl.ctrl_forget[LOOP_CTRL_Q + j],
                cfg.f_norm_rms_eps,
            )

    # 3. Pre-attention RMSNorm
    if is_swa:
        if messages is not None:
            return [rms_norm(inp, layer.attn_norm, cfg.f_norm_rms_eps) for inp in inputs]
        norm0 = rms_norm(inputs[0], layer.attn_norm, cfg.f_norm_rms_eps)
        return [norm0, norm0, norm0]
    return [
        rms_norm(inputs[0], layer.attn_q_inp_norm, cfg.f_norm_rms_eps),
        rms_norm(inputs[1], layer.attn_k_inp_norm, cfg.f_norm_rms_eps),
        rms_norm(inputs[2], layer.attn_v_inp_norm, cfg.f_norm_rms_eps),
    ]


def _inkling2_attention_sublayer(
    inputs: list[FloatArray],
    is_swa: bool,
    positions: IntArray,
    tau: FloatArray,
    cfg: Inkling2LoopConfig,
    layer: Inkling2LayerWeights,
    cache_slot: Inkling2SlotCache,
) -> FloatArray:
    t_len = inputs[0].shape[0]

    # 4. Q, K, V, R projections + short convolutions
    q_proj = np.asarray(inputs[0] @ layer.wq.T, dtype=np.float32)
    k_lin = np.asarray(inputs[1] @ layer.wk.T, dtype=np.float32)
    v_lin = np.asarray(inputs[2] @ layer.wv.T, dtype=np.float32)

    k_dyn: FloatArray | None = None
    v_dyn: FloatArray | None = None
    if not is_swa and layer.attn_k_conv_proj is not None and layer.attn_v_conv_proj is not None:
        k_dyn = np.asarray(inputs[1] @ layer.attn_k_conv_proj.T, dtype=np.float32).reshape(
            t_len, cfg.n_head_kv, cfg.n_shortconv_l_cache
        )
        v_dyn = np.asarray(inputs[2] @ layer.attn_v_conv_proj.T, dtype=np.float32).reshape(
            t_len, cfg.n_head_kv, cfg.n_shortconv_l_cache
        )

    k_conv, cache_slot.conv_k = causal_short_conv(k_lin, layer.attn_k_conv, cache_slot.conv_k, k_dyn)
    v_conv, cache_slot.conv_v = causal_short_conv(v_lin, layer.attn_v_conv, cache_slot.conv_v, v_dyn)
    r_proj = np.asarray(inputs[0] @ layer.attn_rel.T, dtype=np.float32)

    q_cur = l2_clip(
        q_proj.reshape(t_len, cfg.n_head, cfg.head_dim),
        layer.attn_q_clip[None, :, :],
        cfg.f_qk_clip,
    )
    k_cur = l2_clip(
        k_conv.reshape(t_len, cfg.n_head_kv, cfg.head_dim),
        None,
        cfg.f_qk_clip,
    )
    v_cur = rms_norm(
        v_conv.reshape(t_len, cfg.n_head_kv, cfg.head_dim),
        None,
        cfg.f_norm_rms_eps,
    )
    r_cur = l2_clip(
        r_proj.reshape(t_len, cfg.n_head, cfg.n_relative),
        layer.attn_rel_clip[None, :, :],
        cfg.f_relative_clip,
    )

    if not is_swa:
        tau_b = tau[:, None, None]
        q_cur = np.asarray(q_cur * tau_b, dtype=np.float32)
        r_cur = np.asarray(r_cur * tau_b, dtype=np.float32)

    # Write K/V into slot cache at `positions`
    for idx in range(t_len):
        p = int(positions[idx])
        cache_slot.k_cache[p] = k_cur[idx]
        cache_slot.v_cache[p] = v_cur[idx]

    # 5. Relative-position bias + per-query sink logit attention
    sinks = np.asarray(inputs[0] @ layer.attn_sink_proj.T, dtype=np.float32)  # [T, n_head]
    # Pad attn_rel_bias with one zero row for distances >= n_extent
    n_extent = layer.attn_rel_bias.shape[0]
    padded_rel = np.concatenate(
        [layer.attn_rel_bias, np.zeros((1, cfg.n_relative), dtype=np.float32)],
        axis=0,
    )
    # r_cur: [T, n_head, d_rel], padded_rel.T: [d_rel, n_extent + 1] -> [T, n_head, n_extent + 1]
    bias_table = (
        np.asarray(np.matmul(r_cur, padded_rel.T), dtype=np.float32) - sinks[:, :, None]
    )

    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(cfg.head_dim)))
    kv_group = cfg.n_head // cfg.n_head_kv
    attn_out = np.zeros((t_len, cfg.n_head, cfg.head_dim), dtype=np.float32)

    for idx in range(t_len):
        pos_q = int(positions[idx])
        k_start = max(0, pos_q - cfg.swa_window + 1) if is_swa else 0
        k_end = pos_q + 1
        k_slice = cache_slot.k_cache[k_start:k_end]  # [L, n_head_kv, head_dim]
        v_slice = cache_slot.v_cache[k_start:k_end]  # [L, n_head_kv, head_dim]
        dists = np.minimum(pos_q - np.arange(k_start, k_end, dtype=np.int64), n_extent)

        for h in range(cfg.n_head):
            h_kv = h // kv_group
            scores = (
                np.asarray(k_slice[:, h_kv, :] @ q_cur[idx, h, :], dtype=np.float32) * inv_sqrt_d
            )
            scores = scores + bias_table[idx, h, dists]
            # Per-query zero sink: exp(s) / (exp(0) + sum(exp(s)))
            max_s = max(float(np.max(scores)), 0.0)
            exp_s = np.exp(scores - np.float32(max_s), dtype=np.float32)
            sink_term = math.exp(-max_s)
            probs = exp_s / np.float32(float(np.sum(exp_s, dtype=np.float32)) + sink_term)
            attn_out[idx, h, :] = np.asarray(probs @ v_slice[:, h_kv, :], dtype=np.float32)

    # 6. Output sigmoid gate + W_o + post-attention short conv
    gate_act = np.asarray(
        1.0 / (1.0 + np.exp(-np.asarray(inputs[0] @ layer.wqkv_gate.T, dtype=np.float32))),
        dtype=np.float32,
    )
    gated = attn_out.reshape(t_len, cfg.n_head * cfg.head_dim) * gate_act
    o_proj = np.asarray(gated @ layer.wo.T, dtype=np.float32)
    attn_conv, cache_slot.conv_attn = causal_short_conv(
        o_proj, layer.attn_post_conv, cache_slot.conv_attn
    )
    return attn_conv


def _inkling2_layer_forward(
    slot: int,
    ip: int,
    cur: FloatArray,
    blocks: list[FloatArray],
    positions: IntArray,
    tau: FloatArray,
    cfg: Inkling2LoopConfig,
    layer: Inkling2LayerWeights,
    cache_slot: Inkling2SlotCache,
    messages: FloatArray | None = None,
    loop_ctrl: Inkling2LoopControllerWeights | None = None,
) -> FloatArray:
    del slot
    is_swa = cfg.is_swa[ip]
    inp_sa = cur

    inputs = _inkling2_prepare_qkv_inputs(cur, blocks, is_swa, cfg, layer, messages, loop_ctrl)
    attn_conv = _inkling2_attention_sublayer(inputs, is_swa, positions, tau, cfg, layer, cache_slot)

    # 7. Residual block boundary check (uses physical layer index ip)
    if ip % cfg.attn_res_block_size == 0:
        blocks.append(inp_sa)
        ffn_inp = attn_conv
    else:
        ffn_inp = np.asarray(inp_sa + attn_conv, dtype=np.float32)

    # 8. MoE FFN with Attn Residual + optional loop controller + post-FFN short conv
    ffn_mixed = attn_res_mix(blocks, ffn_inp, layer.ffn_res_query, cfg.f_norm_rms_eps)[0]
    if messages is not None and loop_ctrl is not None:
        ffn_mixed = loop_control(
            ffn_mixed,
            messages[LOOP_CTRL_FFN],
            loop_ctrl.ctrl_down[LOOP_CTRL_FFN],
            loop_ctrl.ctrl_gain[LOOP_CTRL_FFN],
            loop_ctrl.ctrl_forget[LOOP_CTRL_FFN],
            cfg.f_norm_rms_eps,
        )
    ffn_normed = rms_norm(ffn_mixed, layer.ffn_norm, cfg.f_norm_rms_eps)
    moe_out = situ_moe_ffn(ffn_normed, layer, cfg)
    ffn_conv, cache_slot.conv_ffn = causal_short_conv(
        moe_out, layer.ffn_post_conv, cache_slot.conv_ffn
    )
    return np.asarray(ffn_inp + ffn_conv, dtype=np.float32)


def inkling2_loop_forward(
    token_ids: list[int] | IntArray,
    weights: Inkling2LoopWeights,
    cache: Inkling2LoopCache,
) -> FloatArray:
    """Run ``inkling2_loop`` forward pass for one or more tokens, returning unpadded logits ``[T, V_unpadded]``."""
    cfg = cache.config
    ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    t_len = int(ids.shape[0])
    if cache.pos + t_len > cache.max_seq_len:
        raise ValueError(
            f"sequence length {cache.pos + t_len} exceeds cache max_seq_len {cache.max_seq_len}"
        )

    positions = np.arange(cache.pos, cache.pos + t_len, dtype=np.int64)
    tau = _compute_log_scale_tau(positions, cfg.n_log_scale_floor, cfg.f_log_scale_alpha)

    cur = rms_norm(
        np.asarray(weights.tok_embd[ids], dtype=np.float32),
        weights.tok_norm,
        cfg.f_norm_rms_eps,
    )
    blocks: list[FloatArray] = []

    if cfg.n_passes <= 1:
        for il in range(cfg.n_phys):
            cur = _inkling2_layer_forward(
                slot=il,
                ip=il,
                cur=cur,
                blocks=blocks,
                positions=positions,
                tau=tau,
                cfg=cfg,
                layer=weights.layers[il],
                cache_slot=cache.slots[il],
            )
    else:
        # Prelude: 0 .. core_start - 1
        for il in range(cfg.core_start):
            cur = _inkling2_layer_forward(
                slot=il,
                ip=il,
                cur=cur,
                blocks=blocks,
                positions=positions,
                tau=tau,
                cfg=cfg,
                layer=weights.layers[il],
                cache_slot=cache.slots[il],
            )

        prelude = cur
        prelude_blocks = list(blocks)

        # Looped core passes
        for pass_idx in range(cfg.n_passes):
            bank: list[FloatArray] = []
            bank_out: FloatArray | None = None
            if pass_idx > 0:
                bank = blocks[len(prelude_blocks) + 1 :]
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)

            for ip in range(cfg.core_start, cfg.core_end):
                slot = cfg.cache_slot(ip, pass_idx)
                if pass_idx == 0:
                    cur = _inkling2_layer_forward(
                        slot=slot,
                        ip=ip,
                        cur=cur,
                        blocks=blocks,
                        positions=positions,
                        tau=tau,
                        cfg=cfg,
                        layer=weights.layers[ip],
                        cache_slot=cache.slots[slot],
                    )
                else:
                    loop_ctrl = weights.loop_layers[ip - cfg.core_start]
                    if bank_out is None:
                        raise ValueError("loop pass > 0 requires previous pass bank_out")
                    messages = attn_res_mix(bank, bank_out, loop_ctrl.msg_query, cfg.f_norm_rms_eps)
                    cur = _inkling2_layer_forward(
                        slot=slot,
                        ip=ip,
                        cur=cur,
                        blocks=blocks,
                        positions=positions,
                        tau=tau,
                        cfg=cfg,
                        layer=weights.layers[ip],
                        cache_slot=cache.slots[slot],
                        messages=messages,
                        loop_ctrl=loop_ctrl,
                    )

        # Epilogue: core_end .. n_phys - 1
        for il in range(cfg.core_end, cfg.n_phys):
            cur = _inkling2_layer_forward(
                slot=il,
                ip=il,
                cur=cur,
                blocks=blocks,
                positions=positions,
                tau=tau,
                cfg=cfg,
                layer=weights.layers[il],
                cache_slot=cache.slots[il],
            )

    cache.pos += t_len

    # Output Attn Residual + norm + lm_head + softcap + unpadded vocab slice
    out_mixed = attn_res_mix(blocks, cur, weights.output_res_query, cfg.f_norm_rms_eps)[0]
    out_normed = rms_norm(out_mixed, weights.output_norm, cfg.f_norm_rms_eps)
    logits = np.asarray(out_normed @ weights.output.T, dtype=np.float32)
    if cfg.f_final_logit_softcapping != 0.0:
        cap = np.float32(cfg.f_final_logit_softcapping)
        logits = np.asarray(cap * np.tanh(logits / cap), dtype=np.float32)
    return np.asarray(logits[:, : cfg.n_vocab_unpadded], dtype=np.float32)


def expected_inkling2_loop_tensor_names(cfg: Inkling2LoopConfig) -> list[str]:
    """Return canonical GGUF tensor names expected for an ``inkling2_loop`` checkpoint."""
    names = [
        "token_embd.weight",
        "token_embd_norm.weight",
        "output.weight",
        "output_norm.weight",
        "output_res_query.weight",
    ]
    for i in range(cfg.n_phys):
        p = f"blk.{i}"
        names.extend(
            [
                f"{p}.attn_q.weight",
                f"{p}.attn_k.weight",
                f"{p}.attn_v.weight",
                f"{p}.attn_output.weight",
                f"{p}.attn_gate.weight",
                f"{p}.attn_q_clip.weight",
                f"{p}.attn_sink_proj.weight",
                f"{p}.attn_rel.weight",
                f"{p}.attn_rel_bias.weight",
                f"{p}.attn_rel_clip.weight",
                f"{p}.attn_k_conv.weight",
                f"{p}.attn_v_conv.weight",
                f"{p}.attn_post_conv.weight",
                f"{p}.ffn_post_conv.weight",
                f"{p}.ffn_res_query.weight",
                f"{p}.ffn_norm.weight",
                f"{p}.ffn_gate_inp.weight",
                f"{p}.ffn_gate_up_exps.weight",
                f"{p}.ffn_down_exps.weight",
            ]
        )
        if cfg.is_swa[i]:
            names.append(f"{p}.attn_norm.weight")
        else:
            names.extend(
                [
                    f"{p}.attn_q_inp_norm.weight",
                    f"{p}.attn_k_inp_norm.weight",
                    f"{p}.attn_v_inp_norm.weight",
                    f"{p}.attn_k_conv_proj.weight",
                    f"{p}.attn_v_conv_proj.weight",
                ]
            )
        if i > 0:
            names.append(f"{p}.attn_res_query.weight")
    if cfg.n_passes > 1:
        for i in range(cfg.core_start, cfg.core_end):
            p = f"blk.{i}"
            names.append(f"{p}.loop_msg_query.weight")
            for kind in ("q", "k", "v", "ffn"):
                names.extend(
                    [
                        f"{p}.loop_{kind}_ctrl_down.weight",
                        f"{p}.loop_{kind}_ctrl_gain.weight",
                        f"{p}.loop_{kind}_ctrl_forget.weight",
                    ]
                )
    return names




@dataclass(frozen=True)
class Inkling2SlotStep:
    """One logical execution step in the WebGPU / WASM hot-path schedule (T3179.3.1)."""

    step_idx: int
    slot: int
    phys_layer: int
    pass_idx: int
    is_swa: bool
    swa_window: int
    uses_loop_ctrl: bool
    is_block_boundary: bool


def build_inkling2_loop_schedule(cfg: Inkling2LoopConfig) -> tuple[Inkling2SlotStep, ...]:
    """Build deterministic logical-slot execution order for WebGPU / WASM dispatch.

    For ``Inkling-2-Mini`` (24 physical layers, ``core_start=6, core_end=18, n_passes=3``),
    this yields 48 steps: 6 prologue (pass 0), 36 core (3 passes x 12 physical layers sharing
    weights with distinct cache slots), and 6 epilogue (pass 0).
    """
    steps: list[Inkling2SlotStep] = []

    def _append(slot: int, ip: int, pass_idx: int, uses_loop_ctrl: bool) -> None:
        is_swa = cfg.is_swa[ip]
        steps.append(
            Inkling2SlotStep(
                step_idx=len(steps),
                slot=slot,
                phys_layer=ip,
                pass_idx=pass_idx,
                is_swa=is_swa,
                swa_window=cfg.swa_window if is_swa else 0,
                uses_loop_ctrl=uses_loop_ctrl,
                is_block_boundary=((ip + 1) % cfg.attn_res_block_size == 0),
            )
        )

    if cfg.n_passes <= 1:
        for il in range(cfg.n_phys):
            _append(slot=il, ip=il, pass_idx=0, uses_loop_ctrl=False)
        return tuple(steps)

    for il in range(cfg.core_start):
        _append(slot=il, ip=il, pass_idx=0, uses_loop_ctrl=False)
    for p in range(cfg.n_passes):
        for ip in range(cfg.core_start, cfg.core_end):
            _append(slot=cfg.cache_slot(ip, p), ip=ip, pass_idx=p, uses_loop_ctrl=(p >= 1))
    for il in range(cfg.core_end, cfg.n_phys):
        _append(slot=il, ip=il, pass_idx=0, uses_loop_ctrl=False)
    return tuple(steps)


def plan_inkling2_loop_memory(
    cfg: Inkling2LoopConfig,
    *,
    max_seq_len: int,
    kv_bytes_per_elem: int = 2,
) -> dict[str, int]:
    """Compute exact WebGPU / WASM KV-cache and short-conv state bytes across all logical slots.

    Accounts for the hybrid SWA-1024 + global full-attention split across looped slots
    (e.g., 8 full-attention slots + 40 SWA-1024 slots for ``Inkling-2-Mini``).
    """
    if isinstance(max_seq_len, bool) or max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be a positive int, got {max_seq_len!r}")
    if isinstance(kv_bytes_per_elem, bool) or kv_bytes_per_elem not in (1, 2, 4):
        raise ValueError(f"kv_bytes_per_elem must be 1, 2, or 4, got {kv_bytes_per_elem!r}")

    schedule = build_inkling2_loop_schedule(cfg)
    swa_slots = sum(1 for s in schedule if s.is_swa)
    full_attn_slots = len(schedule) - swa_slots
    kv_dim = cfg.n_kv_dim
    eff_swa = min(max_seq_len, cfg.swa_window)

    full_kv_bytes = full_attn_slots * 2 * max_seq_len * kv_dim * kv_bytes_per_elem
    swa_kv_bytes = swa_slots * 2 * eff_swa * kv_dim * kv_bytes_per_elem
    kv_total_bytes = full_kv_bytes + swa_kv_bytes
    naive_full_kv_bytes = len(schedule) * 2 * max_seq_len * kv_dim * kv_bytes_per_elem

    # Per-slot f32 causal short-conv state: (n_conv - 1) rows for K, V, attn_post, ffn_post.
    conv_hist = cfg.n_shortconv_l_cache - 1
    shortconv_state_bytes = len(schedule) * conv_hist * (2 * kv_dim + 2 * cfg.n_embd) * 4

    # Activation scratch: residual bank + q/k/v + MoE active expert hidden + logits.
    scratch_bytes = 4 * (
        4 * cfg.n_embd
        + 2 * cfg.n_head * cfg.head_dim
        + 3 * cfg.n_ff_exp
        + cfg.n_vocab_unpadded
    )

    return {
        "n_phys": cfg.n_phys,
        "n_slots": len(schedule),
        "full_attn_slots": full_attn_slots,
        "swa_slots": swa_slots,
        "full_kv_bytes": full_kv_bytes,
        "swa_kv_bytes": swa_kv_bytes,
        "kv_total_bytes": kv_total_bytes,
        "naive_full_kv_bytes": naive_full_kv_bytes,
        "shortconv_state_bytes": shortconv_state_bytes,
        "scratch_bytes": scratch_bytes,
        "total_cache_bytes": kv_total_bytes + shortconv_state_bytes,
        "total_runtime_bytes": kv_total_bytes + shortconv_state_bytes + scratch_bytes,
    }


def plan_inkling2_loop_runtime(
    cfg: Inkling2LoopConfig,
    *,
    model_bytes: int,
    max_seq_len: int,
    max_buffer_size: int,
    max_storage_binding: int,
    vram_budget: int,
    kv_bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Produce a combined load-time WebGPU / WASM execution plan for ``inkling2_loop``."""
    from engine.forward_plan import plan_gpu_fit

    schedule = build_inkling2_loop_schedule(cfg)
    memory = plan_inkling2_loop_memory(
        cfg,
        max_seq_len=max_seq_len,
        kv_bytes_per_elem=kv_bytes_per_elem,
    )
    gpu_fit = plan_gpu_fit(
        model_bytes=model_bytes,
        kv_bytes=memory["total_cache_bytes"],
        max_buffer_size=max_buffer_size,
        max_storage_binding=max_storage_binding,
        vram_budget=vram_budget,
    )
    return {
        "arch": "inkling2_loop" if cfg.n_passes > 1 else "inkling2",
        "schedule_len": len(schedule),
        "n_phys": cfg.n_phys,
        "n_passes": cfg.n_passes,
        "memory": memory,
        "gpu_fit": gpu_fit,
        "schedule": [
            {
                "step": s.step_idx,
                "slot": s.slot,
                "phys": s.phys_layer,
                "pass": s.pass_idx,
                "swa": s.is_swa,
                "window": s.swa_window,
                "loop_ctrl": s.uses_loop_ctrl,
                "block_end": s.is_block_boundary,
            }
            for s in schedule
        ],
    }


__all__ = [
    "LOOP_CTRL_COUNT",
    "LOOP_CTRL_FFN",
    "LOOP_CTRL_K",
    "LOOP_CTRL_Q",
    "LOOP_CTRL_V",
    "Inkling2LayerWeights",
    "Inkling2LoopCache",
    "Inkling2LoopConfig",
    "Inkling2LoopControllerWeights",
    "Inkling2LoopWeights",
    "Inkling2SlotCache",
    "Inkling2SlotStep",
    "build_inkling2_loop_schedule",
    "plan_inkling2_loop_memory",
    "plan_inkling2_loop_runtime",
    "attn_res_mix",
    "causal_short_conv",
    "expected_inkling2_loop_tensor_names",
    "inkling2_loop_forward",
    "l2_clip",
    "loop_control",
    "rms_norm",
    "situ_activation",
    "situ_moe_ffn",
]
