"""Shared pure-NumPy Seq2Seq primitives, architecture aliases, and KV caches."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

F = np.float32
EPS_RMS = 1e-6
EPS_LN = 1e-5

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "t5",
    "flan-t5",
    "mt5",
    "bart",
    "nllb",
    "m2m_100",
    "marian",
)

_ARCH_ALIASES: dict[str, str] = {
    "t5": "t5",
    "flan-t5": "t5",
    "flan_t5": "t5",
    "mt5": "t5",
    "bart": "bart",
    "mbart": "bart",
    "nllb": "nllb",
    "nllb-200": "nllb",
    "m2m_100": "nllb",
    "m2m100": "nllb",
    "marian": "marian",
}


def normalize_architecture(model_type: str) -> str:
    """Map a model_type or family name to its canonical Seq2Seq family."""
    key = model_type.strip().lower()
    if key not in _ARCH_ALIASES:
        supported = ", ".join(SUPPORTED_ARCHITECTURES)
        raise ValueError(f"Unsupported Seq2Seq architecture {model_type!r} (expected one of: {supported}).")
    return _ARCH_ALIASES[key]


def rms_norm(x: NDArray[Any], weight: NDArray[Any], eps: float = EPS_RMS) -> NDArray[Any]:
    """Bias-free RMSNorm over the last axis: ``x * rsqrt(mean(x^2) + eps) * weight``."""
    xf = np.asarray(x, dtype=F)
    wf = np.asarray(weight, dtype=F)
    variance = np.mean(xf * xf, axis=-1, keepdims=True, dtype=F)
    inv_rms = F(1.0) / np.sqrt(variance + F(eps))
    return (xf * inv_rms * wf).astype(F, copy=False)


def layer_norm(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any] | None = None,
    eps: float = EPS_LN,
) -> NDArray[Any]:
    """Standard LayerNorm over the last axis in float32."""
    xf = np.asarray(x, dtype=F)
    wf = np.asarray(weight, dtype=F)
    mean = np.mean(xf, axis=-1, keepdims=True, dtype=F)
    centered = xf - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True, dtype=F)
    normed = centered / np.sqrt(variance + F(eps))
    out = normed * wf
    if bias is not None:
        out = out + np.asarray(bias, dtype=F)
    return out.astype(F, copy=False)


def softmax(x: NDArray[Any], axis: int = -1) -> NDArray[Any]:
    """Numerically stable softmax in float32."""
    xf = np.asarray(x, dtype=F)
    shifted = xf - np.max(xf, axis=axis, keepdims=True)
    exps = np.exp(shifted).astype(F, copy=False)
    denom = np.sum(exps, axis=axis, keepdims=True, dtype=F)
    return (exps / denom).astype(F, copy=False)


def relu(x: NDArray[Any]) -> NDArray[Any]:
    return np.maximum(np.asarray(x, dtype=F), F(0.0))


def gelu(x: NDArray[Any]) -> NDArray[Any]:
    """GELU (tanh approximation) in pure NumPy float32."""
    xf = np.asarray(x, dtype=F)
    c = F(np.sqrt(2.0 / np.pi))
    inner = c * (xf + F(0.044715) * xf * xf * xf)
    return (F(0.5) * xf * (F(1.0) + np.tanh(inner))).astype(F, copy=False)


def silu(x: NDArray[Any]) -> NDArray[Any]:
    xf = np.asarray(x, dtype=F)
    return (xf / (F(1.0) + np.exp(-xf))).astype(F, copy=False)


def linear(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any] | None = None) -> NDArray[Any]:
    """Matrix multiply ``x @ weight.T + bias`` in float32 (PyTorch Linear convention)."""
    out = np.asarray(x, dtype=F) @ np.asarray(weight, dtype=F).T
    if bias is not None:
        out = out + np.asarray(bias, dtype=F)
    return out.astype(F, copy=False)


def activation_fn(name: str) -> Callable[[NDArray[Any]], NDArray[Any]]:
    key = name.strip().lower()
    if key == "relu":
        return relu
    if key in ("gelu", "gelu_new", "gelu_pytorch_tanh"):
        return gelu
    if key in ("silu", "swish"):
        return silu
    raise ValueError(f"Unsupported activation function {name!r}.")


def split_heads(x: NDArray[Any], num_heads: int, head_dim: int) -> NDArray[Any]:
    """Reshape ``[seq, num_heads * head_dim]`` -> ``[num_heads, seq, head_dim]``."""
    seq = x.shape[0]
    return x.reshape(seq, num_heads, head_dim).transpose(1, 0, 2)


def merge_heads(x: NDArray[Any]) -> NDArray[Any]:
    """Reshape ``[num_heads, seq, head_dim]`` -> ``[seq, num_heads * head_dim]``."""
    num_heads, seq, head_dim = x.shape
    return x.transpose(1, 0, 2).reshape(seq, num_heads * head_dim)


def causal_mask(query_length: int, key_length: int, query_offset: int = 0) -> NDArray[Any]:
    """Return additive causal mask ``[1, query_length, key_length]`` with ``-inf`` above diagonal."""
    q_pos = np.arange(query_offset, query_offset + query_length, dtype=np.int64)[:, None]
    k_pos = np.arange(key_length, dtype=np.int64)[None, :]
    masked = k_pos > q_pos
    out = np.zeros((1, query_length, key_length), dtype=F)
    out[0, masked] = -np.inf
    return out


def multi_head_attention(
    q: NDArray[Any],
    k: NDArray[Any],
    v: NDArray[Any],
    num_heads: int,
    head_dim: int,
    *,
    scale: float,
    bias: NDArray[Any] | None = None,
) -> NDArray[Any]:
    qh = split_heads(q, num_heads, head_dim)
    kh = split_heads(k, num_heads, head_dim)
    vh = split_heads(v, num_heads, head_dim)
    scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * F(scale)
    if bias is not None:
        scores = scores + np.asarray(bias, dtype=F)
    weights = softmax(scores, axis=-1)
    context = np.matmul(weights, vh)
    return merge_heads(context).astype(F, copy=False)


class CrossAttentionKVCache:
    """Per-layer cached Cross-Attention ``(K, V)`` projections of encoder outputs.

    The layout ``list[tuple[NDArray[Any], NDArray[Any]]]`` matches
    ``engine.translation.Context.layers`` so Marian and generic Seq2Seq models
    can share the same encoder-to-decoder handoff contract.
    """

    def __init__(self, layers: Sequence[tuple[NDArray[Any], NDArray[Any]]] | None = None) -> None:
        self._layers: dict[int, tuple[NDArray[Any], NDArray[Any]]] = {}
        if layers is not None:
            for idx, (k, v) in enumerate(layers):
                self._layers[idx] = (np.asarray(k, dtype=F), np.asarray(v, dtype=F))

    @classmethod
    def from_marian_context(cls, context: Any) -> CrossAttentionKVCache:
        """Wrap an ``engine.translation.Context`` (or any object with ``.layers``)."""
        layers = getattr(context, "layers", None)
        if layers is None:
            raise TypeError("context must have a 'layers' attribute holding (K, V) pairs.")
        return cls(layers)

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def __len__(self) -> int:
        return len(self._layers)

    def __contains__(self, layer_idx: object) -> bool:
        return layer_idx in self._layers

    def get(self, layer_idx: int) -> tuple[NDArray[Any], NDArray[Any]] | None:
        return self._layers.get(layer_idx)

    def set(self, layer_idx: int, keys: NDArray[Any], values: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
        pair = (np.asarray(keys, dtype=F), np.asarray(values, dtype=F))
        self._layers[layer_idx] = pair
        return pair

    def get_or_compute(
        self,
        layer_idx: int,
        encoder_hidden: NDArray[Any],
        k_proj: Callable[[NDArray[Any]], NDArray[Any]],
        v_proj: Callable[[NDArray[Any]], NDArray[Any]],
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Return cached ``(K, V)`` for ``layer_idx`` or compute and store them once."""
        cached = self._layers.get(layer_idx)
        if cached is not None:
            return cached
        keys = np.asarray(k_proj(encoder_hidden), dtype=F)
        values = np.asarray(v_proj(encoder_hidden), dtype=F)
        self._layers[layer_idx] = (keys, values)
        return keys, values

    def as_marian_layers(self) -> list[tuple[NDArray[Any], NDArray[Any]]]:
        """Return contiguous list of ``(K, V)`` tuples matching ``Context.layers``."""
        if not self._layers:
            return []
        max_idx = max(self._layers)
        result: list[tuple[NDArray[Any], NDArray[Any]]] = []
        for idx in range(max_idx + 1):
            if idx not in self._layers:
                raise KeyError(f"CrossAttentionKVCache is missing layer {idx}.")
            result.append(self._layers[idx])
        return result

    def reset(self) -> None:
        self._layers.clear()


class SelfAttentionKVCache:
    """Per-layer incremental self-attention ``(K, V)`` cache for autoregressive decoding."""

    def __init__(self) -> None:
        self._layers: dict[int, tuple[NDArray[Any], NDArray[Any]]] = {}

    def append(self, layer_idx: int, keys: NDArray[Any], values: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
        k_new = np.asarray(keys, dtype=F)
        v_new = np.asarray(values, dtype=F)
        cached = self._layers.get(layer_idx)
        if cached is None:
            pair = (k_new, v_new)
        else:
            pair = (
                np.concatenate([cached[0], k_new], axis=0),
                np.concatenate([cached[1], v_new], axis=0),
            )
        self._layers[layer_idx] = pair
        return pair

    def get(self, layer_idx: int) -> tuple[NDArray[Any], NDArray[Any]] | None:
        return self._layers.get(layer_idx)

    def reset(self) -> None:
        self._layers.clear()
