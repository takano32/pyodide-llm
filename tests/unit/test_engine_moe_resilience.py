"""T1652: Resilience, edge-case, NaN/Inf, and memory-boundary unit tests for engine/moe.py."""

from __future__ import annotations

import numpy as np
import pytest
from engine.moe import (
    MAX_RESIDENT_EXPERTS,
    MoELayer,
    OnDemandExpertStore,
    SwiGLUExpert,
    shared_routed_moe_forward,
    silu,
    topk_route,
)


def _make_expert(d: int = 4, h: int = 6, scale: float = 0.1) -> SwiGLUExpert:
    return SwiGLUExpert(
        w1=np.full((h, d), scale, dtype=np.float32),
        w2=np.full((d, h), scale, dtype=np.float32),
        w3=np.full((h, d), scale, dtype=np.float32),
    )


class TestSiluAndTopkRouteResilience:
    def test_silu_normal_empty_and_nan_inf_guards(self) -> None:
        assert silu(np.array([], dtype=np.float32)).shape == (0,)
        vals = silu(np.array([-1000.0, 0.0, 1000.0], dtype=np.float32))
        assert np.all(np.isfinite(vals))
        assert vals[1] == pytest.approx(0.0)
        with pytest.raises(ValueError, match="NaN or Inf"):
            silu(np.array([1.0, np.nan], dtype=np.float32))
        with pytest.raises(ValueError, match="NaN or Inf"):
            silu(np.array([np.inf], dtype=np.float32))

    def test_topk_route_valid_and_clamped_top_k(self) -> None:
        x = np.array([1.0, -0.5, 0.25, 0.5], dtype=np.float32)
        rw = np.eye(3, 4, dtype=np.float32)
        idx, weights = topk_route(x, rw, top_k=10, norm_topk_prob=True, router_act="softmax")
        assert idx.shape == (3,)
        assert float(np.sum(weights)) == pytest.approx(1.0, rel=1e-5)

        idx_s, w_s = topk_route(x, rw, top_k=2, norm_topk_prob=False, router_act="sigmoid")
        assert idx_s.shape == (2,)
        assert np.all((w_s > 0.0) & (w_s < 1.0))

    @pytest.mark.parametrize("bad_k", [0, -1, True, False, 1.5, "2"])
    def test_topk_route_rejects_invalid_top_k(self, bad_k: object) -> None:
        x = np.ones(4, dtype=np.float32)
        rw = np.ones((3, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="top_k"):
            topk_route(x, rw, top_k=bad_k)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_act", ["", "relu", "softmx", None, 123])
    def test_topk_route_rejects_invalid_router_act(self, bad_act: object) -> None:
        x = np.ones(4, dtype=np.float32)
        rw = np.ones((3, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="router_act"):
            topk_route(x, rw, top_k=1, router_act=bad_act)  # type: ignore[arg-type]

    def test_topk_route_rejects_bad_shapes_empty_and_nan_inf(self) -> None:
        with pytest.raises(ValueError, match="must be 1D"):
            topk_route(np.ones((2, 4), dtype=np.float32), np.ones((3, 4), dtype=np.float32), top_k=1)
        with pytest.raises(ValueError, match="must be 2D"):
            topk_route(np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32), top_k=1)
        with pytest.raises(ValueError, match="must not be empty"):
            topk_route(np.ones(0, dtype=np.float32), np.ones((3, 0), dtype=np.float32), top_k=1)
        with pytest.raises(ValueError, match="does not match"):
            topk_route(np.ones(4, dtype=np.float32), np.ones((3, 5), dtype=np.float32), top_k=1)
        with pytest.raises(ValueError, match="NaN or Inf"):
            topk_route(np.array([1.0, np.nan, 0.0, 0.0], dtype=np.float32), np.ones((3, 4), dtype=np.float32), top_k=1)
        with pytest.raises(ValueError, match="NaN or Inf"):
            topk_route(np.ones(4, dtype=np.float32), np.full((3, 4), np.inf, dtype=np.float32), top_k=1)


class TestSwiGLUExpertAndStoreResilience:
    def test_swiglu_expert_shape_and_nan_guards(self) -> None:
        with pytest.raises(ValueError, match="w3 shape"):
            SwiGLUExpert(np.ones((6, 4)), np.ones((4, 6)), np.ones((5, 4)))
        with pytest.raises(ValueError, match="w2 shape"):
            SwiGLUExpert(np.ones((6, 4)), np.ones((5, 6)), np.ones((6, 4)))
        with pytest.raises(ValueError, match="NaN or Inf"):
            SwiGLUExpert(np.full((6, 4), np.nan), np.ones((4, 6)), np.ones((6, 4)))
        exp = _make_expert(4, 6)
        with pytest.raises(ValueError, match="does not match"):
            exp(np.ones(5, dtype=np.float32))

    def test_store_validation_and_memory_byte_budget_eviction(self) -> None:
        with pytest.raises(TypeError, match="loader must be callable"):
            OnDemandExpertStore("not-callable")  # type: ignore[arg-type]
        for bad_max in (0, -1, True, MAX_RESIDENT_EXPERTS + 1):
            with pytest.raises(ValueError, match="max_resident"):
                OnDemandExpertStore(lambda _i: _make_expert(), max_resident=bad_max)
        with pytest.raises(ValueError, match="max_bytes"):
            OnDemandExpertStore(lambda _i: _make_expert(), max_resident=4, max_bytes=0)

        # Each expert(4, 6) has 3 * (4 * 6) * 4 bytes = 288 bytes
        single_bytes = 3 * 4 * 6 * 4
        store = OnDemandExpertStore(lambda _i: _make_expert(4, 6), max_resident=16, max_bytes=single_bytes * 2)
        store.get(0)
        store.get(1)
        assert store.resident == 2
        assert store.resident_bytes == single_bytes * 2
        assert store.evictions == 0
        store.get(2)
        assert store.resident == 2
        assert store.resident_bytes <= single_bytes * 2
        assert store.evictions == 1

        # Single expert larger than max_bytes is rejected explicitly
        tiny_store = OnDemandExpertStore(lambda _i: _make_expert(4, 6), max_resident=4, max_bytes=single_bytes - 1)
        with pytest.raises(ValueError, match="exceeds store max_bytes"):
            tiny_store.get(0)

    def test_store_rejects_bad_expert_id_and_non_callable_loader_result(self) -> None:
        store = OnDemandExpertStore(lambda _i: _make_expert())
        for bad_id in (-1, True, "0", 1.5):
            with pytest.raises(ValueError, match="expert_id"):
                store.get(bad_id)  # type: ignore[arg-type]

        bad_store = OnDemandExpertStore(lambda _i: "not-callable")  # type: ignore[arg-type,return-value]
        with pytest.raises(TypeError, match="non-callable"):
            bad_store.get(0)


class TestMoELayerAndSharedRoutedForwardResilience:
    def test_moe_layer_guards_and_shared_gate(self) -> None:
        store = OnDemandExpertStore(lambda _i: _make_expert(4, 6))
        rw = np.eye(2, 4, dtype=np.float32)
        with pytest.raises(TypeError, match="store"):
            MoELayer(rw, None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_k"):
            MoELayer(rw, store, top_k=0)
        with pytest.raises(ValueError, match="shared_gate_weight dim"):
            MoELayer(rw, store, top_k=1, shared_expert=_make_expert(4, 6), shared_gate_weight=np.ones(3))

        layer = MoELayer(rw, store, top_k=1, shared_expert=_make_expert(4, 6), shared_gate_weight=np.ones(4))
        out = layer(np.ones(4, dtype=np.float32))
        assert out.shape == (4,)
        assert np.all(np.isfinite(out))

    def test_shared_routed_moe_forward_guards_and_parity(self) -> None:
        x = np.array([1.0, 0.5, -0.5, 0.25], dtype=np.float32)
        rw = np.eye(2, 4, dtype=np.float32)
        ew1 = np.full((2, 6, 4), 0.1, dtype=np.float32)
        ew2 = np.full((2, 4, 6), 0.1, dtype=np.float32)
        ew3 = np.full((2, 6, 4), 0.1, dtype=np.float32)
        sw1 = np.full((5, 4), 0.2, dtype=np.float32)
        sw2 = np.full((4, 5), 0.2, dtype=np.float32)
        sw3 = np.full((5, 4), 0.2, dtype=np.float32)

        out = shared_routed_moe_forward(x, rw, ew1, ew2, ew3, top_k=1, shared_w1=sw1, shared_w2=sw2, shared_w3=sw3)
        assert out.shape == (4,)
        assert np.all(np.isfinite(out))

        # Partial shared weights rejected
        with pytest.raises(ValueError, match="either all be provided or all be None"):
            shared_routed_moe_forward(x, rw, ew1, ew2, ew3, top_k=1, shared_w1=sw1)

        # Mismatched expert count or hidden dim rejected
        with pytest.raises(ValueError, match="expert_w1 shape"):
            shared_routed_moe_forward(x, rw, np.ones((3, 6, 4), dtype=np.float32), ew2, ew3)
        with pytest.raises(ValueError, match="Incompatible shared expert shapes"):
            shared_routed_moe_forward(x, rw, ew1, ew2, ew3, shared_w1=sw1, shared_w2=np.ones((4, 9)), shared_w3=sw3)
