"""T845.1.2: NumPy reference implementation for Amazon Ergo MoE extensions.

Covers:
- Sigmoid routing with selection-only bias (`router_bias`) and `routed_scaling_factor`
- Per-expert post-MLP RMSNorm
- Layer-conditional Dense MLP (e.g., layer 0 dense, layers 1..N-1 MoE)
- Squared ReLU (`relu2`) expert MLP activation
"""

from collections.abc import Callable, Sequence

import numpy as np


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    ss = float(np.mean(xf * xf)) + float(eps)
    return (xf * np.float32(1.0 / np.sqrt(ss)) * weight.astype(np.float32, copy=False)).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float32, copy=False), -60.0, 60.0)))).astype(np.float32)


def relu2(x: np.ndarray) -> np.ndarray:
    r = np.maximum(x.astype(np.float32, copy=False), np.float32(0.0))
    return (r * r).astype(np.float32)


def ergo_route(
    logits: np.ndarray,
    top_k: int,
    *,
    router: str = "sigmoid",
    bias: np.ndarray | None = None,
    norm_topk: bool = True,
    scaling_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Route one token's logits [E] to Top-K (indices, weights).

    When `router == "sigmoid"`, `bias` (if given) shifts only the selection score,
    while returned weights come from the unbiased sigmoid probabilities, optionally
    renormalized (`norm_topk`) and multiplied by `scaling_factor`.
    """
    lg = np.asarray(logits, dtype=np.float32)
    if router == "sigmoid":
        probs = _sigmoid(lg)
    elif router == "softmax":
        shifted = lg - np.max(lg)
        exps = np.exp(shifted)
        probs = (exps / np.sum(exps)).astype(np.float32)
    else:
        raise ValueError(f"Unsupported router kind: {router!r}")

    sel_scores = (probs + np.asarray(bias, dtype=np.float32)) if bias is not None else probs
    order = np.argsort(-sel_scores, kind="stable")[:top_k].astype(np.int32)
    weights = probs[order].astype(np.float32, copy=True)
    if norm_topk:
        denom = float(np.sum(weights))
        if denom > 0.0:
            weights = (weights / np.float32(denom)).astype(np.float32)
    if scaling_factor != 1.0:
        weights = (weights * np.float32(scaling_factor)).astype(np.float32)
    return order, weights


def ergo_moe_layer(
    x: np.ndarray,
    layer_idx: int,
    *,
    dense_layers: Sequence[int] = (0,),
    dense_mlp: Callable[[np.ndarray], np.ndarray] | None = None,
    router_w: np.ndarray | None = None,
    router_bias: np.ndarray | None = None,
    expert_w1: np.ndarray | None = None,
    expert_w2: np.ndarray | None = None,
    expert_w3: np.ndarray | None = None,
    expert_norms: np.ndarray | None = None,
    shared_mlp: Callable[[np.ndarray], np.ndarray] | None = None,
    top_k: int = 8,
    router: str = "sigmoid",
    norm_topk: bool = True,
    scaling_factor: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute one Ergo FFN layer: Dense MLP on `dense_layers`, otherwise Sigmoid Sparse MoE with per-expert RMSNorm."""
    xf = np.asarray(x, dtype=np.float32)
    if layer_idx in dense_layers:
        if dense_mlp is None:
            raise ValueError(f"Layer {layer_idx} is in dense_layers but dense_mlp is None.")
        return np.asarray(dense_mlp(xf), dtype=np.float32)

    if router_w is None or expert_w1 is None or expert_w2 is None or expert_w3 is None:
        raise ValueError("MoE layer requires router_w and expert_w1/w2/w3.")

    logits = (router_w.astype(np.float32) @ xf).astype(np.float32)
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
        h = relu2(expert_w1[idx].astype(np.float32) @ xf) * (expert_w3[idx].astype(np.float32) @ xf)
        e_out = (expert_w2[idx].astype(np.float32) @ h).astype(np.float32)
        if expert_norms is not None:
            e_out = _rms_norm(e_out, expert_norms[idx], eps)
        out = out + np.float32(w) * e_out
    if shared_mlp is not None:
        out = out + np.asarray(shared_mlp(xf), dtype=np.float32)
    return out.astype(np.float32)


def ergo_per_dim_residual_add(
    residual: np.ndarray,
    sublayer_out: np.ndarray,
    norm_out: np.ndarray,
    gate: np.ndarray,
    *,
    eps: float = 1e-6,
    use_sigmoid: bool = True,
) -> np.ndarray:
    """T845.2.1: Post-sublayer RMSNorm + per-dim learned gate addition to FP32 residual stream."""
    y_norm = _rms_norm(sublayer_out, norm_out, eps)
    g = _sigmoid(gate) if use_sigmoid else np.asarray(gate, dtype=np.float32)
    return (np.asarray(residual, dtype=np.float32) + g * y_norm).astype(np.float32)


def ergo_double_norm_sublayer(
    residual: np.ndarray,
    sublayer_fn: Callable[[np.ndarray], np.ndarray],
    norm_in: np.ndarray,
    norm_out: np.ndarray,
    gate: np.ndarray,
    *,
    eps: float = 1e-6,
    use_sigmoid: bool = True,
) -> np.ndarray:
    """T845.2.1: Pre-RMSNorm -> sublayer -> Post-RMSNorm -> per-dim gated residual add."""
    x_in = _rms_norm(residual, norm_in, eps)
    y = sublayer_fn(x_in)
    return ergo_per_dim_residual_add(residual, y, norm_out, gate, eps=eps, use_sigmoid=use_sigmoid)
