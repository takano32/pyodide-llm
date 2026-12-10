"""Mixture-of-Experts (MoE) engine foundation (T338: Qwen3.5-MoE / Agents-A1 35B-A3B).

Provides Top-K softmax routing, SwiGLU expert FFN, and an LRU-bounded OnDemandExpertStore
so large sparse MoE models can page expert weights in from storage (e.g. OPFS) while
keeping only a small working set of active experts in memory.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.float32(1.0) + np.exp(np.clip(-x, np.float32(-80.0), np.float32(80.0))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-x, np.float32(-80.0), np.float32(80.0))))


def topk_route(
    x: np.ndarray,
    router_weight: np.ndarray,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    router_act: str = "softmax",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Top-K expert indices and routing weights for hidden vector x (D,).

    Supports `router_act="softmax"` (Qwen3/Mixtral) and `router_act="sigmoid"` (Llama 4).
    """
    x = np.asarray(x, dtype=np.float32)
    router_weight = np.asarray(router_weight, dtype=np.float32)  # (n_experts, D)
    logits = router_weight @ x
    k = min(int(top_k), logits.shape[0])

    if router_act == "sigmoid":
        order = np.argsort(-logits, kind="stable")[:k]
        weights = _sigmoid(logits[order]).astype(np.float32, copy=True)
    else:
        shifted = logits - np.max(logits)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex)
        order = np.argsort(-probs, kind="stable")[:k]
        weights = probs[order].astype(np.float32, copy=True)

    if norm_topk_prob:
        denom = float(np.sum(weights))
        if denom > 0.0:
            weights /= np.float32(denom)
    return order.astype(np.int64), weights


@dataclass
class SwiGLUExpert:
    """Single SwiGLU expert: w2 @ (silu(w1 @ x) * (w3 @ x))."""

    w1: np.ndarray  # (H, D) gate
    w2: np.ndarray  # (D, H) down
    w3: np.ndarray  # (H, D) up

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (self.w2 @ (silu(self.w1 @ x) * (self.w3 @ x))).astype(np.float32, copy=False)


class OnDemandExpertStore:
    """LRU cache of SwiGLU experts loaded on demand (e.g. from OPFS or sharded files)."""

    def __init__(self, loader: Callable[[int], SwiGLUExpert], max_resident: int = 16) -> None:
        if max_resident < 1:
            raise ValueError("max_resident must be >= 1")
        self._loader = loader
        self.max_resident = int(max_resident)
        self._cache: OrderedDict[int, SwiGLUExpert] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, expert_id: int) -> SwiGLUExpert:
        eid = int(expert_id)
        if eid in self._cache:
            self.hits += 1
            self._cache.move_to_end(eid)
            return self._cache[eid]
        self.misses += 1
        expert = self._loader(eid)
        self._cache[eid] = expert
        if len(self._cache) > self.max_resident:
            self._cache.popitem(last=False)
            self.evictions += 1
        return expert

    @property
    def resident(self) -> int:
        return len(self._cache)


class MoELayer:
    """Sparse Top-K Mixture-of-Experts FFN with optional shared expert."""

    def __init__(
        self,
        router_weight: np.ndarray,
        store: OnDemandExpertStore,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        shared_expert: SwiGLUExpert | None = None,
        shared_gate_weight: np.ndarray | None = None,
    ) -> None:
        self.router_weight = np.asarray(router_weight, dtype=np.float32)
        self.store = store
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.shared_expert = shared_expert
        self.shared_gate_weight = (
            None if shared_gate_weight is None else np.asarray(shared_gate_weight, dtype=np.float32)
        )

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        indices, weights = topk_route(x, self.router_weight, self.top_k, self.norm_topk_prob)
        out = np.zeros_like(x, dtype=np.float32)
        for eid, w in zip(indices, weights, strict=False):
            out += np.float32(w) * self.store.get(int(eid))(x)
        if self.shared_expert is not None:
            shared_out = self.shared_expert(x)
            if self.shared_gate_weight is not None:
                gate = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-np.dot(self.shared_gate_weight, x), np.float32(-80.0), np.float32(80.0))))
                shared_out = gate * shared_out
            out += shared_out
        return out


def shared_routed_moe_forward(
    x: np.ndarray,
    router_weight: np.ndarray,
    expert_w1: np.ndarray,
    expert_w2: np.ndarray,
    expert_w3: np.ndarray,
    *,
    top_k: int = 1,
    shared_w1: np.ndarray | None = None,
    shared_w2: np.ndarray | None = None,
    shared_w3: np.ndarray | None = None,
    router_act: str = "sigmoid",
    norm_topk_prob: bool = False,
) -> np.ndarray:
    """T960.2.3: Combine Shared Expert output and Top-K Routed MoE output (`shared(x) + sum_k w_k * expert_k(x)`)."""
    x_arr = np.asarray(x, dtype=np.float32)
    indices, weights = topk_route(
        x_arr,
        router_weight,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        router_act=router_act,
    )
    out = np.zeros_like(x_arr, dtype=np.float32)
    for eid, weight in zip(indices, weights, strict=False):
        idx = int(eid)
        routed = expert_w2[idx] @ (silu(expert_w1[idx] @ x_arr) * (expert_w3[idx] @ x_arr))
        out += np.float32(weight) * routed.astype(np.float32)
    if shared_w1 is not None and shared_w2 is not None and shared_w3 is not None:
        shared_out = shared_w2 @ (silu(shared_w1 @ x_arr) * (shared_w3 @ x_arr))
        out += shared_out.astype(np.float32)
    return out.astype(np.float32)
