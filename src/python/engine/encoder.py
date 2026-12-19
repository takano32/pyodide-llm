"""engine/encoder.py (T3075): Pure-NumPy bidirectional encoder forward pass & pooling.

Supports four bidirectional encoder architectures with non-causal (``is_causal=False``)
multi-head self-attention:
- ``bert``: learned positional + token-type embeddings, post-norm LayerNorm, GELU FFN.
- ``nomic-bert``: RoPE, pre-norm LayerNorm, SwiGLU FFN.
- ``modernbert``: RoPE, pre-norm RMSNorm, GeGLU FFN, alternating local/global bidirectional attention.
- ``xlm-roberta``: learned positional embeddings with padding_idx offset, post-norm LayerNorm, GELU FFN.

Pooling modes: ``cls``, ``mean``, and ``last_token``, with optional L2 normalization.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from engine.embeddings import cosine_similarity, l2_normalize, mean_pool

EncoderArch = Literal["bert", "nomic-bert", "modernbert", "xlm-roberta"]
PoolingMode = Literal["cls", "mean", "last_token"]

SUPPORTED_ENCODER_ARCHS: tuple[EncoderArch, ...] = (
    "bert",
    "nomic-bert",
    "modernbert",
    "xlm-roberta",
)
SUPPORTED_POOLING_MODES: tuple[PoolingMode, ...] = ("cls", "mean", "last_token")

_MASK_VALUE: float = -1e9

__all__ = [
    "SUPPORTED_ENCODER_ARCHS",
    "SUPPORTED_POOLING_MODES",
    "BidirectionalEncoder",
    "EncoderArch",
    "EncoderConfig",
    "EncoderLayerWeights",
    "EncoderWeights",
    "PoolingMode",
    "apply_rope",
    "build_bidirectional_attention_mask",
    "cls_pool",
    "gelu",
    "last_token_pool",
    "layer_norm",
    "multi_head_attention",
    "pool_hidden_states",
    "rank_by_cosine",
    "rms_norm",
    "silu",
    "softmax",
]


def _require_finite(arr: NDArray[Any], label: str) -> None:
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values (NaN/Inf).")


def gelu(x: NDArray[Any]) -> NDArray[Any]:
    """Approximate GELU activation (tanh formulation) in float32."""
    x64 = np.asarray(x, dtype=np.float64)
    c = np.sqrt(2.0 / np.pi)
    out = 0.5 * x64 * (1.0 + np.tanh(c * (x64 + 0.044715 * (x64 * x64 * x64))))
    return out.astype(np.float32)


def silu(x: NDArray[Any]) -> NDArray[Any]:
    """SiLU / Swish activation in float32."""
    x64 = np.asarray(x, dtype=np.float64)
    clipped = np.clip(x64, -80.0, 80.0)
    return (x64 / (1.0 + np.exp(-clipped))).astype(np.float32)


def softmax(x: NDArray[Any], axis: int = -1) -> NDArray[Any]:
    """Numerically stable softmax along ``axis`` in float32."""
    x64 = np.asarray(x, dtype=np.float64)
    shifted = x64 - np.max(x64, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return (exp_x / np.maximum(denom, 1e-30)).astype(np.float32)


def layer_norm(
    x: NDArray[Any],
    weight: NDArray[Any] | None = None,
    bias: NDArray[Any] | None = None,
    *,
    eps: float = 1e-5,
) -> NDArray[Any]:
    """Layer normalization over the last dimension."""
    x64 = np.asarray(x, dtype=np.float64)
    mean = x64.mean(axis=-1, keepdims=True)
    var = ((x64 - mean) ** 2).mean(axis=-1, keepdims=True)
    normed = (x64 - mean) / np.sqrt(var + float(eps))
    if weight is not None:
        normed = normed * np.asarray(weight, dtype=np.float64)
    if bias is not None:
        normed = normed + np.asarray(bias, dtype=np.float64)
    return normed.astype(np.float32)


def rms_norm(
    x: NDArray[Any],
    weight: NDArray[Any] | None = None,
    *,
    eps: float = 1e-5,
) -> NDArray[Any]:
    """RMS normalization over the last dimension."""
    x64 = np.asarray(x, dtype=np.float64)
    rms = np.sqrt((x64 * x64).mean(axis=-1, keepdims=True) + float(eps))
    normed = x64 / rms
    if weight is not None:
        normed = normed * np.asarray(weight, dtype=np.float64)
    return normed.astype(np.float32)


def apply_rope(
    x: NDArray[Any],
    *,
    rope_theta: float = 10_000.0,
    positions: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """Apply Rotary Position Embeddings (RoPE) to ``x`` of shape ``(B, H, S, D)``.

    ``D`` must be even.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"apply_rope expects 4D tensor (batch, heads, seq, head_dim), got {arr.shape}")
    _, _, seq_len, head_dim = arr.shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    if positions is None:
        pos = np.arange(seq_len, dtype=np.float64)[None, :]
    else:
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim == 1:
            pos = pos[None, :]
        if pos.ndim != 2 or pos.shape[1] != seq_len:
            raise ValueError(f"positions must have shape (seq,) or (batch, seq), got {pos.shape}")

    half = head_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, half, dtype=np.float64) / float(half)))
    angles = pos[:, None, :, None] * inv_freq[None, None, None, :]  # (B|1, 1, S, half)
    cos = np.cos(angles)
    sin = np.sin(angles)

    x1 = arr[..., :half].astype(np.float64)
    x2 = arr[..., half:].astype(np.float64)
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


def build_bidirectional_attention_mask(
    attention_mask: NDArray[Any] | None,
    seq_len: int,
    *,
    batch_size: int = 1,
    is_causal: bool = False,
    sliding_window: int | None = None,
) -> NDArray[Any]:
    """Build additive attention bias of shape ``(batch, 1, seq_len, seq_len)``.

    Allowed positions receive ``0.0`` and masked positions receive ``-1e9``.
    When ``is_causal=False`` (default), attention is bidirectional and symmetric
    across all unmasked tokens (and within ``sliding_window`` if set).
    """
    if seq_len < 0 or batch_size < 0:
        raise ValueError("batch_size and seq_len must be non-negative.")

    allowed = np.ones((batch_size, seq_len, seq_len), dtype=np.bool_)

    if sliding_window is not None:
        if sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {sliding_window}")
        idx = np.arange(seq_len)
        dist = np.abs(idx[:, None] - idx[None, :])
        half_win = sliding_window // 2
        if is_causal:
            win_mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < sliding_window)
        else:
            win_mask = dist <= half_win
        allowed &= win_mask[None, :, :]
    elif is_causal:
        causal = np.tril(np.ones((seq_len, seq_len), dtype=np.bool_))
        allowed &= causal[None, :, :]

    if attention_mask is not None:
        raw = np.asarray(attention_mask)
        if raw.ndim == 1:
            if raw.shape[0] != seq_len:
                raise ValueError(f"attention_mask length {raw.shape[0]} != seq_len {seq_len}")
            valid = np.broadcast_to((raw > 0)[None, :], (batch_size, seq_len))
        elif raw.ndim == 2:
            if raw.shape != (batch_size, seq_len):
                raise ValueError(f"attention_mask shape {raw.shape} != ({batch_size}, {seq_len})")
            valid = raw > 0
        else:
            raise ValueError(f"attention_mask must be 1D or 2D, got shape {raw.shape}")
        # Key mask: mask out padded keys.
        allowed &= valid[:, None, :]

    bias = np.where(allowed, 0.0, _MASK_VALUE).astype(np.float32)
    return bias[:, None, :, :]


def multi_head_attention(
    hidden_states: NDArray[Any],
    w_q: NDArray[Any],
    w_k: NDArray[Any],
    w_v: NDArray[Any],
    w_o: NDArray[Any],
    *,
    num_heads: int,
    b_q: NDArray[Any] | None = None,
    b_k: NDArray[Any] | None = None,
    b_v: NDArray[Any] | None = None,
    b_o: NDArray[Any] | None = None,
    attention_mask: NDArray[Any] | None = None,
    is_causal: bool = False,
    use_rope: bool = False,
    rope_theta: float = 10_000.0,
    sliding_window: int | None = None,
    positions: NDArray[Any] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Multi-head self-attention returning ``(output, attn_weights)``.

    Uses non-causal bidirectional attention when ``is_causal=False`` (default).
    Linear weights follow PyTorch ``(out_features, in_features)`` convention.
    """
    hs = np.asarray(hidden_states, dtype=np.float32)
    _require_finite(hs, "hidden_states")
    if hs.ndim != 3:
        raise ValueError(f"multi_head_attention expects 3D (B, S, D), got {hs.shape}")
    batch, seq_len, hidden_size = hs.shape
    if num_heads <= 0 or hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
    head_dim = hidden_size // num_heads

    q = hs @ np.asarray(w_q, dtype=np.float32).T
    k = hs @ np.asarray(w_k, dtype=np.float32).T
    v = hs @ np.asarray(w_v, dtype=np.float32).T
    if b_q is not None:
        q = q + np.asarray(b_q, dtype=np.float32)
    if b_k is not None:
        k = k + np.asarray(b_k, dtype=np.float32)
    if b_v is not None:
        v = v + np.asarray(b_v, dtype=np.float32)

    q = q.reshape(batch, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    k = k.reshape(batch, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)
    v = v.reshape(batch, seq_len, num_heads, head_dim).transpose(0, 2, 1, 3)

    if use_rope:
        q = apply_rope(q, rope_theta=rope_theta, positions=positions)
        k = apply_rope(k, rope_theta=rope_theta, positions=positions)

    scale = 1.0 / np.sqrt(float(head_dim))
    scores = (q.astype(np.float64) @ k.astype(np.float64).transpose(0, 1, 3, 2)) * scale

    bias = build_bidirectional_attention_mask(
        attention_mask,
        seq_len,
        batch_size=batch,
        is_causal=is_causal,
        sliding_window=sliding_window,
    )
    scores = scores + bias.astype(np.float64)
    attn = softmax(scores.astype(np.float32), axis=-1)

    ctx = attn.astype(np.float64) @ v.astype(np.float64)
    ctx = ctx.transpose(0, 2, 1, 3).reshape(batch, seq_len, hidden_size).astype(np.float32)
    out = ctx @ np.asarray(w_o, dtype=np.float32).T
    if b_o is not None:
        out = out + np.asarray(b_o, dtype=np.float32)
    return out.astype(np.float32), attn


def cls_pool(
    hidden_states: NDArray[Any],
    attention_mask: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """Extract the first token (``[CLS]`` / ``<s>``) hidden state."""
    hs = np.asarray(hidden_states, dtype=np.float32)
    _require_finite(hs, "hidden_states")
    if hs.ndim == 2:
        if hs.shape[0] == 0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        if attention_mask is not None:
            mask = np.asarray(attention_mask)
            if mask.size == 0 or float(np.sum(mask > 0)) == 0.0:
                return np.zeros((hs.shape[1],), dtype=np.float32)
        return hs[0].copy()
    if hs.ndim == 3:
        if hs.shape[1] == 0:
            return np.zeros((hs.shape[0], hs.shape[2]), dtype=np.float32)
        out = hs[:, 0, :].copy()
        if attention_mask is not None:
            mask = np.asarray(attention_mask)
            if mask.ndim != 2 or mask.shape[:2] != hs.shape[:2]:
                raise ValueError(f"attention_mask shape {mask.shape} != {hs.shape[:2]}")
            empty = np.sum(mask > 0, axis=1) == 0
            if np.any(empty):
                out[empty] = 0.0
        return out
    raise ValueError(f"cls_pool expects 2D or 3D hidden_states, got shape {hs.shape}")


def last_token_pool(
    hidden_states: NDArray[Any],
    attention_mask: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """Extract the last non-padding token hidden state (supports right- and left-padding)."""
    hs = np.asarray(hidden_states, dtype=np.float32)
    _require_finite(hs, "hidden_states")
    if hs.ndim == 2:
        if hs.shape[0] == 0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        if attention_mask is None:
            return hs[-1].copy()
        mask = np.asarray(attention_mask)
        if mask.ndim != 1 or mask.shape[0] != hs.shape[0]:
            raise ValueError(f"attention_mask shape {mask.shape} != ({hs.shape[0]},)")
        valid_idx = np.flatnonzero(mask > 0)
        if valid_idx.size == 0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        return hs[int(valid_idx[-1])].copy()
    if hs.ndim == 3:
        batch, seq_len, hidden_size = hs.shape
        if seq_len == 0:
            return np.zeros((batch, hidden_size), dtype=np.float32)
        if attention_mask is None:
            return hs[:, -1, :].copy()
        mask = np.asarray(attention_mask)
        if mask.ndim != 2 or mask.shape != (batch, seq_len):
            raise ValueError(f"attention_mask shape {mask.shape} != ({batch}, {seq_len})")
        out = np.zeros((batch, hidden_size), dtype=np.float32)
        for b in range(batch):
            valid_idx = np.flatnonzero(mask[b] > 0)
            if valid_idx.size > 0:
                out[b] = hs[b, int(valid_idx[-1])]
        return out
    raise ValueError(f"last_token_pool expects 2D or 3D hidden_states, got shape {hs.shape}")


def pool_hidden_states(
    hidden_states: NDArray[Any],
    *,
    pooling: PoolingMode = "mean",
    attention_mask: NDArray[Any] | None = None,
    normalize: bool = True,
) -> NDArray[Any]:
    """Pool token hidden states using ``cls``, ``mean``, or ``last_token`` and optionally L2-normalize."""
    if pooling == "cls":
        pooled = cls_pool(hidden_states, attention_mask=attention_mask)
    elif pooling == "mean":
        pooled = mean_pool(hidden_states, attention_mask=attention_mask)
    elif pooling == "last_token":
        pooled = last_token_pool(hidden_states, attention_mask=attention_mask)
    else:
        raise ValueError(f"Unsupported pooling mode {pooling!r}; expected one of {SUPPORTED_POOLING_MODES}")
    return l2_normalize(pooled) if normalize else pooled


@dataclass(frozen=True)
class EncoderConfig:
    """Configuration for a bidirectional encoder model."""

    arch: EncoderArch = "bert"
    vocab_size: int = 32_000
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    intermediate_size: int = 128
    max_position_embeddings: int = 512
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    local_attention_window: int = 128
    global_attn_every_n_layers: int = 3
    pooling: PoolingMode = "mean"
    normalize: bool = True
    padding_idx: int = 1
    type_vocab_size: int = 2

    def __post_init__(self) -> None:
        if self.arch not in SUPPORTED_ENCODER_ARCHS:
            raise ValueError(f"Unsupported encoder arch {self.arch!r}; expected one of {SUPPORTED_ENCODER_ARCHS}")
        if self.pooling not in SUPPORTED_POOLING_MODES:
            raise ValueError(f"Unsupported pooling mode {self.pooling!r}; expected one of {SUPPORTED_POOLING_MODES}")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.hidden_size <= 0 or self.num_heads <= 0 or self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be positive and divisible by num_heads")
        if self.num_layers < 0:
            raise ValueError("num_layers must be non-negative")
        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")
        if self.max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be positive")
        if self.local_attention_window <= 0:
            raise ValueError("local_attention_window must be positive")
        if self.global_attn_every_n_layers <= 0:
            raise ValueError("global_attn_every_n_layers must be positive")
        if self.arch in ("nomic-bert", "modernbert") and (self.hidden_size // self.num_heads) % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE architecture {self.arch!r}")

    def is_global_layer(self, layer_idx: int) -> bool:
        """Return whether ``layer_idx`` uses global bidirectional attention."""
        if self.arch != "modernbert":
            return True
        return (layer_idx % self.global_attn_every_n_layers) == 0


@dataclass
class EncoderLayerWeights:
    """Weights for a single bidirectional transformer encoder layer."""

    w_q: NDArray[Any]
    w_k: NDArray[Any]
    w_v: NDArray[Any]
    w_o: NDArray[Any]
    w_up: NDArray[Any]
    w_down: NDArray[Any]
    norm1_weight: NDArray[Any]
    norm2_weight: NDArray[Any]
    b_q: NDArray[Any] | None = None
    b_k: NDArray[Any] | None = None
    b_v: NDArray[Any] | None = None
    b_o: NDArray[Any] | None = None
    w_gate: NDArray[Any] | None = None
    b_up: NDArray[Any] | None = None
    b_down: NDArray[Any] | None = None
    norm1_bias: NDArray[Any] | None = None
    norm2_bias: NDArray[Any] | None = None


@dataclass
class EncoderWeights:
    """Full parameter container for ``BidirectionalEncoder``."""

    word_embeddings: NDArray[Any]
    layers: list[EncoderLayerWeights]
    position_embeddings: NDArray[Any] | None = None
    token_type_embeddings: NDArray[Any] | None = None
    emb_norm_weight: NDArray[Any] | None = None
    emb_norm_bias: NDArray[Any] | None = None
    final_norm_weight: NDArray[Any] | None = None
    final_norm_bias: NDArray[Any] | None = None


class BidirectionalEncoder:
    """Pure-NumPy bidirectional encoder supporting BERT, Nomic-BERT, ModernBERT, and XLM-RoBERTa."""

    def __init__(self, config: EncoderConfig, weights: EncoderWeights) -> None:
        self.config = config
        self.weights = weights
        if len(weights.layers) != config.num_layers:
            raise ValueError(f"Expected {config.num_layers} layer weights, got {len(weights.layers)}")

    @classmethod
    def from_random(cls, config: EncoderConfig, *, seed: int = 0) -> BidirectionalEncoder:
        """Construct a deterministically initialized encoder for testing and smoke checks."""
        rng = np.random.default_rng(seed)
        d = config.hidden_size
        inter = config.intermediate_size
        scale = 0.02

        word_emb = rng.normal(0.0, scale, size=(config.vocab_size, d)).astype(np.float32)
        pos_emb: NDArray[Any] | None = None
        type_emb: NDArray[Any] | None = None
        if config.arch in ("bert", "xlm-roberta"):
            pos_emb = rng.normal(0.0, scale, size=(config.max_position_embeddings, d)).astype(np.float32)
        if config.arch == "bert":
            type_emb = rng.normal(0.0, scale, size=(config.type_vocab_size, d)).astype(np.float32)

        use_gated = config.arch in ("nomic-bert", "modernbert")
        use_bias = config.arch in ("bert", "xlm-roberta")

        layers: list[EncoderLayerWeights] = [
            EncoderLayerWeights(
                w_q=rng.normal(0.0, scale, size=(d, d)).astype(np.float32),
                w_k=rng.normal(0.0, scale, size=(d, d)).astype(np.float32),
                w_v=rng.normal(0.0, scale, size=(d, d)).astype(np.float32),
                w_o=rng.normal(0.0, scale, size=(d, d)).astype(np.float32),
                b_q=np.zeros((d,), dtype=np.float32) if use_bias else None,
                b_k=np.zeros((d,), dtype=np.float32) if use_bias else None,
                b_v=np.zeros((d,), dtype=np.float32) if use_bias else None,
                b_o=np.zeros((d,), dtype=np.float32) if use_bias else None,
                w_gate=rng.normal(0.0, scale, size=(inter, d)).astype(np.float32) if use_gated else None,
                w_up=rng.normal(0.0, scale, size=(inter, d)).astype(np.float32),
                w_down=rng.normal(0.0, scale, size=(d, inter)).astype(np.float32),
                b_up=np.zeros((inter,), dtype=np.float32) if use_bias else None,
                b_down=np.zeros((d,), dtype=np.float32) if use_bias else None,
                norm1_weight=np.ones((d,), dtype=np.float32),
                norm1_bias=np.zeros((d,), dtype=np.float32) if config.arch != "modernbert" else None,
                norm2_weight=np.ones((d,), dtype=np.float32),
                norm2_bias=np.zeros((d,), dtype=np.float32) if config.arch != "modernbert" else None,
            )
            for _ in range(config.num_layers)
        ]

        emb_norm_w = np.ones((d,), dtype=np.float32)
        emb_norm_b = np.zeros((d,), dtype=np.float32) if config.arch != "modernbert" else None
        final_norm_w = np.ones((d,), dtype=np.float32) if config.arch in ("nomic-bert", "modernbert") else None
        final_norm_b = np.zeros((d,), dtype=np.float32) if config.arch == "nomic-bert" else None

        weights = EncoderWeights(
            word_embeddings=word_emb,
            layers=layers,
            position_embeddings=pos_emb,
            token_type_embeddings=type_emb,
            emb_norm_weight=emb_norm_w,
            emb_norm_bias=emb_norm_b,
            final_norm_weight=final_norm_w,
            final_norm_bias=final_norm_b,
        )
        return cls(config, weights)

    def _norm(self, x: NDArray[Any], weight: NDArray[Any] | None, bias: NDArray[Any] | None) -> NDArray[Any]:
        if self.config.arch == "modernbert":
            return rms_norm(x, weight, eps=self.config.layer_norm_eps)
        return layer_norm(x, weight, bias, eps=self.config.layer_norm_eps)

    def _embed(
        self,
        input_ids: NDArray[Any],
        token_type_ids: NDArray[Any] | None,
    ) -> NDArray[Any]:
        batch, seq_len = input_ids.shape
        if np.any(input_ids < 0) or np.any(input_ids >= self.weights.word_embeddings.shape[0]):
            raise ValueError("input_ids contain out-of-range token IDs.")

        x = self.weights.word_embeddings[input_ids].astype(np.float32)

        if self.weights.position_embeddings is not None:
            if self.config.arch == "xlm-roberta":
                # XLM-RoBERTa shifts non-padding position IDs past padding_idx.
                mask = (input_ids != self.config.padding_idx).astype(np.int64)
                pos_ids = np.cumsum(mask, axis=1) * mask + self.config.padding_idx
            else:
                pos_ids = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, :], (batch, seq_len))
            max_pos = self.weights.position_embeddings.shape[0]
            if np.any(pos_ids >= max_pos):
                raise ValueError(f"Position ID exceeds max_position_embeddings ({max_pos}).")
            x = x + self.weights.position_embeddings[pos_ids].astype(np.float32)

        if self.weights.token_type_embeddings is not None:
            if token_type_ids is None:
                tt = np.zeros((batch, seq_len), dtype=np.int64)
            else:
                tt = np.asarray(token_type_ids, dtype=np.int64)
                if tt.shape != (batch, seq_len):
                    raise ValueError(f"token_type_ids shape {tt.shape} != ({batch}, {seq_len})")
            x = x + self.weights.token_type_embeddings[tt].astype(np.float32)

        if self.weights.emb_norm_weight is not None:
            x = self._norm(x, self.weights.emb_norm_weight, self.weights.emb_norm_bias)
        return x

    def _ffn(self, x: NDArray[Any], lw: EncoderLayerWeights) -> NDArray[Any]:
        up = x @ lw.w_up.T
        if lw.b_up is not None:
            up = up + lw.b_up
        if self.config.arch == "nomic-bert":
            if lw.w_gate is None:
                raise ValueError("nomic-bert layer requires w_gate for SwiGLU.")
            gate = silu(x @ lw.w_gate.T)
            act = gate * up
        elif self.config.arch == "modernbert":
            if lw.w_gate is None:
                raise ValueError("modernbert layer requires w_gate for GeGLU.")
            gate = gelu(x @ lw.w_gate.T)
            act = gate * up
        else:
            act = gelu(up)
        out = act @ lw.w_down.T
        if lw.b_down is not None:
            out = out + lw.b_down
        return out.astype(np.float32)

    def forward(
        self,
        input_ids: Sequence[int] | Sequence[Sequence[int]] | NDArray[Any],
        *,
        attention_mask: NDArray[Any] | None = None,
        token_type_ids: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        """Run bidirectional encoder forward pass and return token hidden states.

        Returns ``(seq_len, hidden_size)`` for 1D input or ``(batch, seq_len, hidden_size)`` for 2D input.
        """
        raw_ids = np.asarray(input_ids, dtype=np.int64)
        single = raw_ids.ndim == 1
        if single:
            ids = raw_ids[None, :]
            mask = None if attention_mask is None else np.asarray(attention_mask)[None, :]
            tt = None if token_type_ids is None else np.asarray(token_type_ids)[None, :]
        elif raw_ids.ndim == 2:
            ids = raw_ids
            mask = None if attention_mask is None else np.asarray(attention_mask)
            tt = None if token_type_ids is None else np.asarray(token_type_ids)
        else:
            raise ValueError(f"input_ids must be 1D or 2D, got shape {raw_ids.shape}")

        x = self._embed(ids, tt)
        use_rope = self.config.arch in ("nomic-bert", "modernbert")
        pre_norm = self.config.arch in ("nomic-bert", "modernbert")

        for layer_idx, lw in enumerate(self.weights.layers):
            sliding_window = None if self.config.is_global_layer(layer_idx) else self.config.local_attention_window
            if pre_norm:
                h = self._norm(x, lw.norm1_weight, lw.norm1_bias)
                attn_out, _ = multi_head_attention(
                    h,
                    lw.w_q,
                    lw.w_k,
                    lw.w_v,
                    lw.w_o,
                    num_heads=self.config.num_heads,
                    b_q=lw.b_q,
                    b_k=lw.b_k,
                    b_v=lw.b_v,
                    b_o=lw.b_o,
                    attention_mask=mask,
                    is_causal=False,
                    use_rope=use_rope,
                    rope_theta=self.config.rope_theta,
                    sliding_window=sliding_window,
                )
                x = x + attn_out
                x = x + self._ffn(self._norm(x, lw.norm2_weight, lw.norm2_bias), lw)
            else:
                attn_out, _ = multi_head_attention(
                    x,
                    lw.w_q,
                    lw.w_k,
                    lw.w_v,
                    lw.w_o,
                    num_heads=self.config.num_heads,
                    b_q=lw.b_q,
                    b_k=lw.b_k,
                    b_v=lw.b_v,
                    b_o=lw.b_o,
                    attention_mask=mask,
                    is_causal=False,
                    use_rope=use_rope,
                    rope_theta=self.config.rope_theta,
                    sliding_window=sliding_window,
                )
                x = self._norm(x + attn_out, lw.norm1_weight, lw.norm1_bias)
                x = self._norm(x + self._ffn(x, lw), lw.norm2_weight, lw.norm2_bias)

        if self.weights.final_norm_weight is not None:
            x = self._norm(x, self.weights.final_norm_weight, self.weights.final_norm_bias)

        return x[0] if single else x

    def encode(
        self,
        input_ids: Sequence[int] | Sequence[Sequence[int]] | NDArray[Any],
        *,
        attention_mask: NDArray[Any] | None = None,
        token_type_ids: NDArray[Any] | None = None,
        pooling: PoolingMode | None = None,
        normalize: bool | None = None,
    ) -> NDArray[Any]:
        """Encode token IDs into pooled (and optionally L2-normalized) embedding vector(s)."""
        hidden = self.forward(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        return pool_hidden_states(
            hidden,
            pooling=self.config.pooling if pooling is None else pooling,
            attention_mask=attention_mask,
            normalize=self.config.normalize if normalize is None else normalize,
        )


def rank_by_cosine(
    query_embedding: NDArray[Any],
    doc_embeddings: NDArray[Any],
    *,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """Rank document embeddings by descending cosine similarity to ``query_embedding``."""
    sims = cosine_similarity(query_embedding, doc_embeddings)
    order = np.argsort(-sims, kind="stable")
    if top_k is not None:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        order = order[:top_k]
    return [(int(idx), float(sims[idx])) for idx in order]
