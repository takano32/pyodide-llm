"""Tests for T338 MoE engine foundation (Top-K routing, SwiGLU experts, LRU on-demand store)."""

from __future__ import annotations

import numpy as np

from engine.moe import MoELayer, OnDemandExpertStore, SwiGLUExpert, silu, topk_route


def test_moe_layer_matches_dense_reference_and_evicts_lru() -> None:
    rng = np.random.default_rng(338)
    n_experts, dim, hidden, top_k = 16, 12, 24, 4
    router_w = rng.normal(0.0, 0.4, (n_experts, dim)).astype(np.float32)
    experts = [
        SwiGLUExpert(
            w1=rng.normal(0.0, 0.2, (hidden, dim)).astype(np.float32),
            w2=rng.normal(0.0, 0.2, (dim, hidden)).astype(np.float32),
            w3=rng.normal(0.0, 0.2, (hidden, dim)).astype(np.float32),
        )
        for _ in range(n_experts)
    ]
    shared = SwiGLUExpert(
        w1=rng.normal(0.0, 0.2, (hidden, dim)).astype(np.float32),
        w2=rng.normal(0.0, 0.2, (dim, hidden)).astype(np.float32),
        w3=rng.normal(0.0, 0.2, (hidden, dim)).astype(np.float32),
    )
    shared_gate = rng.normal(0.0, 0.2, (dim,)).astype(np.float32)

    store = OnDemandExpertStore(lambda i: experts[i], max_resident=6)
    moe = MoELayer(router_w, store, top_k=top_k, norm_topk_prob=True, shared_expert=shared, shared_gate_weight=shared_gate)

    for _step in range(5):
        x = rng.normal(0.0, 1.0, (dim,)).astype(np.float32)
        got = moe(x)

        # Independent reference
        idx, weights = topk_route(x, router_w, top_k=top_k, norm_topk_prob=True)
        assert idx.shape == (top_k,)
        assert abs(float(np.sum(weights)) - 1.0) < 1e-5
        ref = np.zeros(dim, dtype=np.float32)
        for e, w in zip(idx, weights, strict=False):
            ex = experts[int(e)]
            ref += w * (ex.w2 @ (silu(ex.w1 @ x) * (ex.w3 @ x)))
        g = 1.0 / (1.0 + np.exp(-float(np.dot(shared_gate, x))))
        ref += np.float32(g) * (shared.w2 @ (silu(shared.w1 @ x) * (shared.w3 @ x)))

        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        assert store.resident <= 6

    assert store.misses > 0
    assert store.evictions > 0
