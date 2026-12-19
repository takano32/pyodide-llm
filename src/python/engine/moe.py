"""Mixture-of-Experts (MoE) engine foundation (T338, T1652: Qwen3.5-MoE / Agents-A1 35B-A3B, T3067: DeepSeek-V3).

Provides Top-K softmax/sigmoid routing (including DeepSeek-V3 selection-only bias,
group-limited Top-K, and routed_scaling_factor), SwiGLU expert FFN, and an LRU-bounded
OnDemandExpertStore so large sparse MoE models can page expert weights in from
storage (e.g. OPFS) while keeping only a small working set of active experts in memory.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

from engine.layers import GPT_OSS_SWIGLU_ALPHA, gpt_oss_swiglu

__all__ = [
    "MAX_RESIDENT_EXPERTS",
    "MoELayer",
    "OnDemandExpertStore",
    "SwiGLUExpert",
    "shared_routed_moe_forward",
    "silu",
    "topk_route",
]

RouterAct = Literal["softmax", "sigmoid"]
_VALID_ROUTER_ACTS: tuple[str, ...] = ("softmax", "sigmoid")
MAX_RESIDENT_EXPERTS: int = 4096


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_routed_scaling_factor(value: float) -> float:
    raw_val: object = cast(object, value)
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, np.integer, np.floating)):
        raise ValueError(f"routed_scaling_factor must be a positive finite float, got {value!r}")
    scale = float(value)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"routed_scaling_factor must be a positive finite float, got {value!r}")
    return scale


def _validate_group_params(
    n_experts: int,
    n_group: int | None,
    topk_group: int | None,
) -> tuple[int | None, int | None]:
    if n_group is None and topk_group is None:
        return None, None
    if n_group is None or not _is_positive_int(n_group):
        raise ValueError(f"n_group must be a positive integer when group routing is used, got {n_group!r}")
    if topk_group is None or not _is_positive_int(topk_group):
        raise ValueError(f"topk_group must be a positive integer when group routing is used, got {topk_group!r}")
    if n_experts % n_group != 0:
        raise ValueError(f"n_experts ({n_experts}) must be divisible by n_group ({n_group})")
    if topk_group > n_group:
        raise ValueError(f"topk_group ({topk_group}) must be <= n_group ({n_group})")
    return n_group, topk_group


def _require_f32_array(
    arr: object,
    name: str,
    *,
    ndim: int | None = None,
    allow_empty: bool = False,
) -> NDArray[Any]:
    try:
        out = np.asarray(arr, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float32 ndarray: {exc}") from exc
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}")
    if not allow_empty and out.size == 0:
        raise ValueError(f"{name} must not be empty, got shape {out.shape}")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def _expert_nbytes(expert: object) -> int:
    total = 0
    for attr in ("w1", "w2", "w3", "b1", "b2", "b3"):
        arr = getattr(expert, attr, None)
        if isinstance(arr, np.ndarray):
            total += int(arr.nbytes)
    return total


def silu(x: NDArray[Any]) -> NDArray[Any]:
    arr = _require_f32_array(x, "x", allow_empty=True)
    return arr / (np.float32(1.0) + np.exp(np.clip(-arr, np.float32(-80.0), np.float32(80.0))))


def _sigmoid(x: NDArray[Any]) -> NDArray[Any]:
    arr = _require_f32_array(x, "x", allow_empty=True)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-arr, np.float32(-80.0), np.float32(80.0))))


def _group_mask_scores(
    scores: NDArray[Any],
    n_group: int,
    topk_group: int,
    *,
    sum_top2: bool,
) -> NDArray[Any]:
    """Mask expert selection scores to keep only experts belonging to the top-k groups."""
    n_experts = scores.shape[0]
    group_size = n_experts // n_group
    grouped = scores.reshape(n_group, group_size)
    if sum_top2 and group_size >= 2:
        top2 = np.partition(grouped, -2, axis=1)[:, -2:]
        group_scores = np.sum(top2, axis=1)
    else:
        group_scores = np.max(grouped, axis=1)
    top_groups = np.argsort(-group_scores, kind="stable")[:topk_group]
    masked: NDArray[Any] = np.full((n_group, group_size), np.float32(-np.inf), dtype=np.float32)
    masked[top_groups] = grouped[top_groups]
    return np.asarray(masked.reshape(n_experts), dtype=np.float32)


def topk_route(
    x: NDArray[Any],
    router_weight: NDArray[Any],
    top_k: int = 8,
    norm_topk_prob: bool = True,
    router_act: str = "softmax",
    router_bias: NDArray[Any] | None = None,
    *,
    routed_scaling_factor: float = 1.0,
    n_group: int | None = None,
    topk_group: int | None = None,
    selection_bias: bool = False,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Compute Top-K expert indices and routing weights for hidden vector x (D,).

    Supports:
    - `router_act="softmax"` (Qwen3/Mixtral)
    - `router_act="sigmoid"` (Llama 4)
    - DeepSeek-V3 auxiliary-loss-free sigmoid routing via `selection_bias=True`
      (applies `router_bias` / `e_score_correction_bias` strictly to selection scores
      while returning weights from unbiased `sigmoid(logits)`), optional group-limited
      routing (`n_group`, `topk_group`), and `routed_scaling_factor`.
    """
    if not _is_positive_int(top_k):
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    if not isinstance(cast(object, router_act), str) or router_act not in _VALID_ROUTER_ACTS:
        raise ValueError(f"router_act must be one of {_VALID_ROUTER_ACTS}, got {router_act!r}")
    scale = _validate_routed_scaling_factor(routed_scaling_factor)

    x_arr = _require_f32_array(x, "x", ndim=1)
    rw_arr = _require_f32_array(router_weight, "router_weight", ndim=2)  # (n_experts, D)
    if rw_arr.shape[1] != x_arr.shape[0]:
        raise ValueError(
            f"router_weight input dim ({rw_arr.shape[1]}) does not match x dim ({x_arr.shape[0]})"
        )
    n_experts = rw_arr.shape[0]
    ng, tkg = _validate_group_params(n_experts, n_group, topk_group)

    logits = rw_arr @ x_arr
    rb_arr: NDArray[Any] | None = None
    if router_bias is not None:
        rb_arr = _require_f32_array(router_bias, "router_bias", ndim=1)
        if rb_arr.shape[0] != n_experts:
            raise ValueError(
                f"router_bias length ({rb_arr.shape[0]}) does not match router_weight experts ({n_experts})"
            )
        if not selection_bias:
            logits = logits + rb_arr
    if not np.all(np.isfinite(logits)):
        raise ValueError("router logits overflowed to NaN or Inf")
    k = min(top_k, n_experts)

    if router_act == "sigmoid":
        if selection_bias or ng is not None:
            probs = _sigmoid(logits)
            sel_scores = (probs + rb_arr) if (selection_bias and rb_arr is not None) else probs
            if ng is not None and tkg is not None:
                sel_scores = _group_mask_scores(
                    sel_scores,
                    ng,
                    tkg,
                    sum_top2=(selection_bias and rb_arr is not None),
                )
            order = np.argsort(-sel_scores, kind="stable")[:k]
            weights = probs[order].astype(np.float32, copy=True)
        else:
            order = np.argsort(-logits, kind="stable")[:k]
            weights = _sigmoid(logits[order]).astype(np.float32, copy=True)
    else:
        shifted = logits - np.max(logits)
        ex = np.asarray(np.exp(shifted), dtype=np.float32)
        probs = np.asarray(ex / np.float32(np.sum(ex)), dtype=np.float32)
        sel_scores: NDArray[np.float32] = (
            np.asarray(probs + rb_arr, dtype=np.float32) if (selection_bias and rb_arr is not None) else probs
        )
        if ng is not None and tkg is not None:
            sel_scores = _group_mask_scores(sel_scores, ng, tkg, sum_top2=False)
        order = np.argsort(-sel_scores, kind="stable")[:k]
        weights = np.asarray(probs[order], dtype=np.float32).copy()

    weights_f32: NDArray[np.float32] = np.asarray(weights, dtype=np.float32)
    if norm_topk_prob:
        denom = float(np.sum(weights_f32))
        if denom > 0.0:
            weights_f32 = np.asarray(weights_f32 / np.float32(denom), dtype=np.float32)
    if scale != 1.0:
        weights_f32 = np.asarray(weights_f32 * np.float32(scale), dtype=np.float32)
    return order.astype(np.int64), weights_f32


@dataclass
class SwiGLUExpert:
    """Single SwiGLU expert with optional additive biases and clipped gpt-oss SwiGLU."""

    w1: NDArray[Any]  # (H, D) gate
    w2: NDArray[Any]  # (D, H) down
    w3: NDArray[Any]  # (H, D) up
    b1: NDArray[Any] | None = None  # (H,) gate bias
    b2: NDArray[Any] | None = None  # (D,) down bias
    b3: NDArray[Any] | None = None  # (H,) up bias
    swiglu_limit: float | None = None
    swiglu_alpha: float = GPT_OSS_SWIGLU_ALPHA

    def __post_init__(self) -> None:
        self.w1 = _require_f32_array(self.w1, "w1", ndim=2)
        self.w2 = _require_f32_array(self.w2, "w2", ndim=2)
        self.w3 = _require_f32_array(self.w3, "w3", ndim=2)
        h_dim, d_dim = self.w1.shape
        if self.w3.shape != (h_dim, d_dim):
            raise ValueError(f"w3 shape {self.w3.shape} must match w1 shape {self.w1.shape}")
        if self.w2.shape != (d_dim, h_dim):
            raise ValueError(f"w2 shape {self.w2.shape} must be {(d_dim, h_dim)}")
        if self.b1 is not None:
            self.b1 = _require_f32_array(self.b1, "b1", ndim=1)
            if self.b1.shape != (h_dim,):
                raise ValueError(f"b1 shape {self.b1.shape} must be {(h_dim,)}")
        if self.b2 is not None:
            self.b2 = _require_f32_array(self.b2, "b2", ndim=1)
            if self.b2.shape != (d_dim,):
                raise ValueError(f"b2 shape {self.b2.shape} must be {(d_dim,)}")
        if self.b3 is not None:
            self.b3 = _require_f32_array(self.b3, "b3", ndim=1)
            if self.b3.shape != (h_dim,):
                raise ValueError(f"b3 shape {self.b3.shape} must be {(h_dim,)}")
        if self.swiglu_limit is not None:
            if isinstance(self.swiglu_limit, bool) or not math.isfinite(float(self.swiglu_limit)) or float(self.swiglu_limit) <= 0.0:
                raise ValueError(f"swiglu_limit must be a positive finite float, got {self.swiglu_limit!r}")
            self.swiglu_limit = float(self.swiglu_limit)
        if isinstance(self.swiglu_alpha, bool) or not math.isfinite(float(self.swiglu_alpha)) or float(self.swiglu_alpha) <= 0.0:
            raise ValueError(f"swiglu_alpha must be a positive finite float, got {self.swiglu_alpha!r}")
        self.swiglu_alpha = float(self.swiglu_alpha)

    def __call__(self, x: NDArray[Any]) -> NDArray[Any]:
        x_arr = _require_f32_array(x, "x", ndim=1)
        if x_arr.shape[0] != self.w1.shape[1]:
            raise ValueError(f"x dim ({x_arr.shape[0]}) does not match expert input dim ({self.w1.shape[1]})")
        gate = self.w1 @ x_arr
        up = self.w3 @ x_arr
        if self.b1 is not None:
            gate = gate + self.b1
        if self.b3 is not None:
            up = up + self.b3
        if self.swiglu_limit is not None:
            hidden = gpt_oss_swiglu(gate, up, limit=self.swiglu_limit, alpha=self.swiglu_alpha)
        else:
            hidden = silu(gate) * up
        out = (self.w2 @ hidden).astype(np.float32, copy=False)
        if self.b2 is not None:
            out = (out + self.b2).astype(np.float32, copy=False)
        if not np.all(np.isfinite(out)):
            raise ValueError("SwiGLUExpert output overflowed to NaN or Inf")
        return out


class OnDemandExpertStore:
    """LRU cache of SwiGLU experts loaded on demand (e.g. from OPFS or sharded files)."""

    def __init__(
        self,
        loader: Callable[[int], SwiGLUExpert],
        max_resident: int = 16,
        *,
        max_bytes: int | None = None,
    ) -> None:
        if not callable(loader):
            raise TypeError(f"loader must be callable, got {type(loader).__name__}")
        if not _is_positive_int(max_resident) or max_resident > MAX_RESIDENT_EXPERTS:
            raise ValueError(f"max_resident must be an integer in [1, {MAX_RESIDENT_EXPERTS}], got {max_resident!r}")
        if max_bytes is not None and not _is_positive_int(max_bytes):
            raise ValueError(f"max_bytes must be a positive integer or None, got {max_bytes!r}")
        self._loader = loader
        self.max_resident = max_resident
        self.max_bytes = max_bytes
        self._cache: OrderedDict[int, SwiGLUExpert] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, expert_id: int) -> SwiGLUExpert:
        if not _is_non_negative_int(expert_id):
            raise ValueError(f"expert_id must be a non-negative integer, got {expert_id!r}")
        eid = expert_id
        if eid in self._cache:
            self.hits += 1
            self._cache.move_to_end(eid)
            return self._cache[eid]
        self.misses += 1
        expert = self._loader(eid)
        if not callable(expert):
            raise TypeError(f"Expert loader for id {eid} returned non-callable {type(expert).__name__}")
        expert_bytes = _expert_nbytes(expert)
        if self.max_bytes is not None and expert_bytes > self.max_bytes:
            raise ValueError(
                f"Expert {eid} size ({expert_bytes} bytes) exceeds store max_bytes ({self.max_bytes} bytes)"
            )
        self._cache[eid] = expert
        while len(self._cache) > self.max_resident or (
            self.max_bytes is not None and self.resident_bytes > self.max_bytes and len(self._cache) > 1
        ):
            self._cache.popitem(last=False)
            self.evictions += 1
        return expert

    @property
    def resident(self) -> int:
        return len(self._cache)

    @property
    def resident_bytes(self) -> int:
        return sum(_expert_nbytes(exp) for exp in self._cache.values())


class MoELayer:
    """Sparse Top-K Mixture-of-Experts FFN with optional shared expert and group-limited routing."""

    def __init__(
        self,
        router_weight: NDArray[Any],
        store: OnDemandExpertStore,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        shared_expert: SwiGLUExpert | None = None,
        shared_gate_weight: NDArray[Any] | None = None,
        router_bias: NDArray[Any] | None = None,
        *,
        router_act: str = "softmax",
        routed_scaling_factor: float = 1.0,
        n_group: int | None = None,
        topk_group: int | None = None,
        selection_bias: bool = False,
    ) -> None:
        self.router_weight = _require_f32_array(router_weight, "router_weight", ndim=2)
        if cast(object, store) is None or not callable(getattr(store, "get", None)):
            raise TypeError("store must provide a callable 'get' method")
        if not _is_positive_int(top_k):
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        if not isinstance(cast(object, router_act), str) or router_act not in _VALID_ROUTER_ACTS:
            raise ValueError(f"router_act must be one of {_VALID_ROUTER_ACTS}, got {router_act!r}")
        if shared_expert is not None and not callable(shared_expert):
            raise TypeError(f"shared_expert must be callable or None, got {type(shared_expert).__name__}")
        self.routed_scaling_factor = _validate_routed_scaling_factor(routed_scaling_factor)
        self.n_group, self.topk_group = _validate_group_params(
            self.router_weight.shape[0], n_group, topk_group
        )
        self.router_act = router_act
        self.selection_bias = bool(selection_bias)
        self.store = store
        self.top_k = top_k
        self.norm_topk_prob = bool(norm_topk_prob)
        self.shared_expert = shared_expert
        if shared_gate_weight is None:
            self.shared_gate_weight: NDArray[Any] | None = None
        else:
            gate_w = _require_f32_array(shared_gate_weight, "shared_gate_weight", ndim=1)
            if gate_w.shape[0] != self.router_weight.shape[1]:
                raise ValueError(
                    f"shared_gate_weight dim ({gate_w.shape[0]}) does not match model dim ({self.router_weight.shape[1]})"
                )
            self.shared_gate_weight = gate_w
        if router_bias is None:
            self.router_bias: NDArray[Any] | None = None
        else:
            rb = _require_f32_array(router_bias, "router_bias", ndim=1)
            if rb.shape[0] != self.router_weight.shape[0]:
                raise ValueError(
                    f"router_bias length ({rb.shape[0]}) does not match experts ({self.router_weight.shape[0]})"
                )
            self.router_bias = rb

    def __call__(self, x: NDArray[Any]) -> NDArray[Any]:
        x_arr = _require_f32_array(x, "x", ndim=1)
        indices, weights = topk_route(
            x_arr,
            self.router_weight,
            self.top_k,
            self.norm_topk_prob,
            router_act=self.router_act,
            router_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            n_group=self.n_group,
            topk_group=self.topk_group,
            selection_bias=self.selection_bias,
        )
        out = np.zeros_like(x_arr, dtype=np.float32)
        for eid, w in zip(indices, weights, strict=False):
            out += np.float32(w) * self.store.get(int(eid))(x_arr)
        if self.shared_expert is not None:
            shared_out = self.shared_expert(x_arr)
            if self.shared_gate_weight is not None:
                gate = np.float32(1.0) / (
                    np.float32(1.0)
                    + np.exp(np.clip(-np.dot(self.shared_gate_weight, x_arr), np.float32(-80.0), np.float32(80.0)))
                )
                shared_out = gate * shared_out
            out += shared_out
        return out


def shared_routed_moe_forward(
    x: NDArray[Any],
    router_weight: NDArray[Any],
    expert_w1: NDArray[Any],
    expert_w2: NDArray[Any],
    expert_w3: NDArray[Any],
    *,
    top_k: int = 1,
    shared_w1: NDArray[Any] | None = None,
    shared_w2: NDArray[Any] | None = None,
    shared_w3: NDArray[Any] | None = None,
    shared_gate_weight: NDArray[Any] | None = None,
    router_act: str = "sigmoid",
    norm_topk_prob: bool = False,
    router_bias: NDArray[Any] | None = None,
    routed_scaling_factor: float = 1.0,
    n_group: int | None = None,
    topk_group: int | None = None,
    selection_bias: bool = False,
    expert_b1: NDArray[Any] | None = None,
    expert_b2: NDArray[Any] | None = None,
    expert_b3: NDArray[Any] | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float = GPT_OSS_SWIGLU_ALPHA,
) -> NDArray[Any]:
    """T960.2.3: Combine Shared Expert output and Top-K Routed MoE output (`shared(x) + sum_k w_k * expert_k(x)`)."""
    x_arr = _require_f32_array(x, "x", ndim=1)
    rw_arr = _require_f32_array(router_weight, "router_weight", ndim=2)
    ew1 = _require_f32_array(expert_w1, "expert_w1", ndim=3)
    ew2 = _require_f32_array(expert_w2, "expert_w2", ndim=3)
    ew3 = _require_f32_array(expert_w3, "expert_w3", ndim=3)

    n_experts, d_dim = rw_arr.shape
    if x_arr.shape[0] != d_dim:
        raise ValueError(f"x dim ({x_arr.shape[0]}) does not match router_weight dim ({d_dim})")
    h_dim = ew1.shape[1]
    if ew1.shape != (n_experts, h_dim, d_dim):
        raise ValueError(f"expert_w1 shape {ew1.shape} does not match expected {(n_experts, h_dim, d_dim)}")
    if ew3.shape != (n_experts, h_dim, d_dim):
        raise ValueError(f"expert_w3 shape {ew3.shape} does not match expected {(n_experts, h_dim, d_dim)}")
    if ew2.shape != (n_experts, d_dim, h_dim):
        raise ValueError(f"expert_w2 shape {ew2.shape} does not match expected {(n_experts, d_dim, h_dim)}")

    shared_present = [w is not None for w in (shared_w1, shared_w2, shared_w3)]
    if any(shared_present) and not all(shared_present):
        raise ValueError("shared_w1, shared_w2, and shared_w3 must either all be provided or all be None")

    eb1 = _require_f32_array(expert_b1, "expert_b1", ndim=2) if expert_b1 is not None else None
    eb2 = _require_f32_array(expert_b2, "expert_b2", ndim=2) if expert_b2 is not None else None
    eb3 = _require_f32_array(expert_b3, "expert_b3", ndim=2) if expert_b3 is not None else None
    if eb1 is not None and eb1.shape != (n_experts, h_dim):
        raise ValueError(f"expert_b1 shape {eb1.shape} does not match expected {(n_experts, h_dim)}")
    if eb2 is not None and eb2.shape != (n_experts, d_dim):
        raise ValueError(f"expert_b2 shape {eb2.shape} does not match expected {(n_experts, d_dim)}")
    if eb3 is not None and eb3.shape != (n_experts, h_dim):
        raise ValueError(f"expert_b3 shape {eb3.shape} does not match expected {(n_experts, h_dim)}")

    indices, weights = topk_route(
        x_arr,
        rw_arr,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        router_act=router_act,
        router_bias=router_bias,
        routed_scaling_factor=routed_scaling_factor,
        n_group=n_group,
        topk_group=topk_group,
        selection_bias=selection_bias,
    )
    out = np.zeros_like(x_arr, dtype=np.float32)
    for eid, weight in zip(indices, weights, strict=False):
        idx = int(eid)
        gate_v = ew1[idx] @ x_arr
        up_v = ew3[idx] @ x_arr
        if eb1 is not None:
            gate_v = gate_v + eb1[idx]
        if eb3 is not None:
            up_v = up_v + eb3[idx]
        if swiglu_limit is not None:
            hidden_v = gpt_oss_swiglu(gate_v, up_v, limit=swiglu_limit, alpha=swiglu_alpha)
        else:
            hidden_v = silu(gate_v) * up_v
        routed = ew2[idx] @ hidden_v
        if eb2 is not None:
            routed = routed + eb2[idx]
        out += np.float32(weight) * routed.astype(np.float32)
    if all(shared_present):
        sw1 = _require_f32_array(shared_w1, "shared_w1", ndim=2)
        sw2 = _require_f32_array(shared_w2, "shared_w2", ndim=2)
        sw3 = _require_f32_array(shared_w3, "shared_w3", ndim=2)
        sh_dim = sw1.shape[0]
        if sw1.shape != (sh_dim, d_dim) or sw3.shape != (sh_dim, d_dim) or sw2.shape != (d_dim, sh_dim):
            raise ValueError(
                f"Incompatible shared expert shapes: w1={sw1.shape}, w2={sw2.shape}, w3={sw3.shape} for dim={d_dim}"
            )
        shared_out = sw2 @ (silu(sw1 @ x_arr) * (sw3 @ x_arr))
        if shared_gate_weight is not None:
            sg_w = _require_f32_array(shared_gate_weight, "shared_gate_weight", ndim=1)
            if sg_w.shape != (d_dim,):
                raise ValueError(f"shared_gate_weight shape {sg_w.shape} does not match expected {(d_dim,)}")
            gate = _sigmoid(np.asarray(np.dot(sg_w, x_arr), dtype=np.float32))
            shared_out = gate * shared_out
        out += shared_out.astype(np.float32)
    return out.astype(np.float32)
