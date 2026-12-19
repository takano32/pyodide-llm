"""T845.1.2 / T1619: NumPy reference implementation for Amazon Ergo MoE extensions.

Covers:
- Sigmoid routing with selection-only bias (`router_bias`) and `routed_scaling_factor`
- Per-expert post-MLP RMSNorm
- Layer-conditional Dense MLP (e.g., layer 0 dense, layers 1..N-1 MoE)
- Squared ReLU (`relu2`) expert MLP activation
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Final, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "MAX_ERGO_DIM",
    "MAX_ERGO_ELEMENTS",
    "MAX_ERGO_EXPERTS",
    "ergo_double_norm_sublayer",
    "ergo_moe_layer",
    "ergo_per_dim_residual_add",
    "ergo_route",
    "relu2",
]

MAX_ERGO_DIM: Final[int] = 1_048_576
MAX_ERGO_EXPERTS: Final[int] = 65_536
MAX_ERGO_ELEMENTS: Final[int] = 64 * 1024 * 1024


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_finite_float(value: object, name: str, *, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    val = float(cast(Any, value))
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}.")
    return val


def _as_finite_f32(
    value: Any,
    name: str,
    *,
    ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
    max_elements: int | None = None,
) -> NDArray[Any]:
    if value is None:
        raise ValueError(f"{name} must not be None.")
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise TypeError(f"{name} must have numeric dtype, got {arr.dtype}.")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}.")
    limit = MAX_ERGO_ELEMENTS if max_elements is None else max_elements
    if arr.size > limit:
        raise MemoryError(f"{name} exceeds memory bound ({arr.size} > {limit} elements).")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected {expected_shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf).")
    with np.errstate(over="ignore"):
        out = arr.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} overflowed float32 range.")
    return out


def _rms_norm(x: NDArray[Any], weight: NDArray[Any], eps: float = 1e-6) -> NDArray[Any]:
    eps_f = _validate_finite_float(eps, "eps", strictly_positive=True)
    xf = _as_finite_f32(x, "x", ndim=1)
    wf = _as_finite_f32(weight, "weight", ndim=1, expected_shape=xf.shape)
    xf64 = xf.astype(np.float64)
    ss = float(np.mean(xf64 * xf64)) + eps_f
    inv = np.float64(1.0 / math.sqrt(ss))
    with np.errstate(over="ignore"):
        out = (xf64 * inv * wf.astype(np.float64)).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("RMSNorm output overflowed float32 range.")
    return out


def _sigmoid(x: NDArray[Any]) -> NDArray[Any]:
    xf = _as_finite_f32(x, "x")
    clipped = np.clip(xf, np.float32(-60.0), np.float32(60.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-clipped))).astype(np.float32)


def relu2(x: NDArray[Any]) -> NDArray[Any]:
    xf = _as_finite_f32(x, "x")
    r = np.maximum(xf, np.float32(0.0))
    with np.errstate(over="ignore"):
        out = (r * r).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("relu2 output overflowed float32 range.")
    return out


def ergo_route(
    logits: NDArray[Any],
    top_k: int,
    *,
    router: str = "sigmoid",
    bias: NDArray[Any] | None = None,
    norm_topk: bool = True,
    scaling_factor: float = 1.0,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Route one token's logits [E] to Top-K (indices, weights).

    When `router == "sigmoid"`, `bias` (if given) shifts only the selection score,
    while returned weights come from the unbiased sigmoid probabilities, optionally
    renormalized (`norm_topk`) and multiplied by `scaling_factor`.
    """
    lg = _as_finite_f32(logits, "logits", ndim=1)
    num_experts = int(lg.shape[0])
    if num_experts > MAX_ERGO_EXPERTS:
        raise ValueError(f"Number of experts ({num_experts}) exceeds MAX_ERGO_EXPERTS ({MAX_ERGO_EXPERTS}).")
    if not _is_positive_int(top_k):
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) cannot exceed number of experts ({num_experts}).")
    scale_f = _validate_finite_float(scaling_factor, "scaling_factor")

    probs: NDArray[np.float32]
    if router == "sigmoid":
        probs = _sigmoid(lg)
    elif router == "softmax":
        shifted = lg - np.max(lg)
        exps = np.asarray(np.exp(shifted), dtype=np.float32)
        probs = np.asarray(exps / np.float32(np.sum(exps)), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported router kind: {router!r}")

    sel_scores: NDArray[np.float32]
    if bias is not None:
        bias_f = _as_finite_f32(bias, "bias", ndim=1, expected_shape=lg.shape)
        sel_scores = np.asarray(probs + bias_f, dtype=np.float32)
    else:
        sel_scores = probs

    order: NDArray[np.int32] = np.argsort(-sel_scores, kind="stable")[:top_k].astype(np.int32)
    weights: NDArray[np.float32] = np.asarray(probs[order], dtype=np.float32).copy()
    if norm_topk:
        denom = float(np.sum(weights))
        if denom > 0.0:
            weights = np.asarray(weights / np.float32(denom), dtype=np.float32)
    if scale_f != 1.0:
        with np.errstate(over="ignore"):
            weights = np.asarray(weights * np.float32(scale_f), dtype=np.float32)
        if not bool(np.all(np.isfinite(weights))):
            raise ValueError("ergo_route scaling_factor overflowed float32 range.")
    return order, weights


def ergo_moe_layer(
    x: NDArray[Any],
    layer_idx: int,
    *,
    dense_layers: Sequence[int] = (0,),
    dense_mlp: Callable[[NDArray[Any]], NDArray[Any]] | None = None,
    router_w: NDArray[Any] | None = None,
    router_bias: NDArray[Any] | None = None,
    expert_w1: NDArray[Any] | None = None,
    expert_w2: NDArray[Any] | None = None,
    expert_w3: NDArray[Any] | None = None,
    expert_norms: NDArray[Any] | None = None,
    shared_mlp: Callable[[NDArray[Any]], NDArray[Any]] | None = None,
    top_k: int = 8,
    router: str = "sigmoid",
    norm_topk: bool = True,
    scaling_factor: float = 1.0,
    eps: float = 1e-6,
) -> NDArray[Any]:
    """Compute one Ergo FFN layer: Dense MLP on `dense_layers`, otherwise Sigmoid Sparse MoE with per-expert RMSNorm."""
    if not _is_non_negative_int(layer_idx):
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}.")
    _validate_finite_float(eps, "eps", strictly_positive=True)
    xf = _as_finite_f32(x, "x", ndim=1)
    dim = int(xf.shape[0])
    if dim > MAX_ERGO_DIM:
        raise ValueError(f"Input dimension ({dim}) exceeds MAX_ERGO_DIM ({MAX_ERGO_DIM}).")

    if layer_idx in dense_layers:
        if dense_mlp is None:
            raise ValueError(f"Layer {layer_idx} is in dense_layers but dense_mlp is None.")
        if not callable(dense_mlp):
            raise TypeError(f"dense_mlp must be callable, got {type(dense_mlp).__name__}.")
        return _as_finite_f32(dense_mlp(xf), "dense_mlp output", ndim=1, expected_shape=xf.shape)

    if router_w is None or expert_w1 is None or expert_w2 is None or expert_w3 is None:
        raise ValueError("MoE layer requires router_w and expert_w1/w2/w3.")

    rw = _as_finite_f32(router_w, "router_w", ndim=2)
    num_experts, r_dim = int(rw.shape[0]), int(rw.shape[1])
    if num_experts > MAX_ERGO_EXPERTS:
        raise ValueError(f"router_w experts ({num_experts}) exceeds MAX_ERGO_EXPERTS ({MAX_ERGO_EXPERTS}).")
    if r_dim != dim:
        raise ValueError(f"router_w shape {rw.shape} incompatible with input dim {dim}.")

    w1 = _as_finite_f32(expert_w1, "expert_w1", ndim=3)
    if w1.shape[0] != num_experts or w1.shape[2] != dim:
        raise ValueError(f"expert_w1 shape {w1.shape} incompatible with ({num_experts}, hidden_dim, {dim}).")
    hidden_dim = int(w1.shape[1])
    if hidden_dim > MAX_ERGO_DIM:
        raise ValueError(f"expert_w1 hidden_dim ({hidden_dim}) exceeds MAX_ERGO_DIM ({MAX_ERGO_DIM}).")

    w3 = _as_finite_f32(expert_w3, "expert_w3", ndim=3, expected_shape=(num_experts, hidden_dim, dim))
    w2 = _as_finite_f32(expert_w2, "expert_w2", ndim=3, expected_shape=(num_experts, dim, hidden_dim))
    norms = (
        _as_finite_f32(expert_norms, "expert_norms", ndim=2, expected_shape=(num_experts, dim))
        if expert_norms is not None
        else None
    )

    with np.errstate(over="ignore"):
        logits = (rw @ xf).astype(np.float32)
    if not bool(np.all(np.isfinite(logits))):
        raise ValueError("Router logits overflowed float32 range.")

    order, weights = ergo_route(
        logits,
        top_k,
        router=router,
        bias=router_bias,
        norm_topk=norm_topk,
        scaling_factor=scaling_factor,
    )
    out = np.zeros_like(xf, dtype=np.float32)
    for eid, w in zip(order, weights, strict=True):
        idx = int(eid)
        with np.errstate(over="ignore"):
            h = relu2(w1[idx] @ xf) * (w3[idx] @ xf)
            e_out = (w2[idx] @ h).astype(np.float32)
        if not bool(np.all(np.isfinite(e_out))):
            raise ValueError(f"Expert {idx} output overflowed float32 range.")
        if norms is not None:
            e_out = _rms_norm(e_out, norms[idx], eps)
        out = out + np.float32(w) * e_out
    if shared_mlp is not None:
        if not callable(shared_mlp):
            raise TypeError(f"shared_mlp must be callable, got {type(shared_mlp).__name__}.")
        out = out + _as_finite_f32(shared_mlp(xf), "shared_mlp output", ndim=1, expected_shape=xf.shape)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("ergo_moe_layer output overflowed float32 range.")
    return out.astype(np.float32)


def ergo_per_dim_residual_add(
    residual: NDArray[Any],
    sublayer_out: NDArray[Any],
    norm_out: NDArray[Any],
    gate: NDArray[Any],
    *,
    eps: float = 1e-6,
    use_sigmoid: bool = True,
) -> NDArray[Any]:
    """T845.2.1: Post-sublayer RMSNorm + per-dim learned gate addition to FP32 residual stream."""
    res_f = _as_finite_f32(residual, "residual", ndim=1)
    if int(res_f.shape[0]) > MAX_ERGO_DIM:
        raise ValueError(f"Residual dimension ({res_f.shape[0]}) exceeds MAX_ERGO_DIM ({MAX_ERGO_DIM}).")
    sub_f = _as_finite_f32(sublayer_out, "sublayer_out", ndim=1, expected_shape=res_f.shape)
    norm_f = _as_finite_f32(norm_out, "norm_out", ndim=1, expected_shape=res_f.shape)
    gate_f = _as_finite_f32(gate, "gate", ndim=1, expected_shape=res_f.shape)
    y_norm = _rms_norm(sub_f, norm_f, eps)
    g = _sigmoid(gate_f) if use_sigmoid else gate_f
    with np.errstate(over="ignore"):
        out = (res_f + g * y_norm).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("ergo_per_dim_residual_add output overflowed float32 range.")
    return out


def ergo_double_norm_sublayer(
    residual: NDArray[Any],
    sublayer_fn: Callable[[NDArray[Any]], NDArray[Any]],
    norm_in: NDArray[Any],
    norm_out: NDArray[Any],
    gate: NDArray[Any],
    *,
    eps: float = 1e-6,
    use_sigmoid: bool = True,
) -> NDArray[Any]:
    """T845.2.1: Pre-RMSNorm -> sublayer -> Post-RMSNorm -> per-dim gated residual add."""
    if not callable(sublayer_fn):
        raise TypeError(f"sublayer_fn must be callable, got {type(sublayer_fn).__name__}.")
    res_f = _as_finite_f32(residual, "residual", ndim=1)
    norm_in_f = _as_finite_f32(norm_in, "norm_in", ndim=1, expected_shape=res_f.shape)
    x_in = _rms_norm(res_f, norm_in_f, eps)
    y = sublayer_fn(x_in)
    return ergo_per_dim_residual_add(res_f, y, norm_out, gate, eps=eps, use_sigmoid=use_sigmoid)
