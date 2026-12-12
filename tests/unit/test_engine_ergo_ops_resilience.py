"""T1619: Resilience, boundary, NaN/Inf, shape-mismatch, and memory-bound unit tests for engine.ergo_ops."""

from __future__ import annotations

import numpy as np
import pytest
from engine import ergo_ops
from engine.ergo_ops import (
    MAX_ERGO_DIM,
    MAX_ERGO_ELEMENTS,
    MAX_ERGO_EXPERTS,
    ergo_double_norm_sublayer,
    ergo_moe_layer,
    ergo_per_dim_residual_add,
    ergo_route,
    relu2,
)


def _make_moe_weights(
    dim: int = 8,
    hidden_dim: int = 12,
    num_experts: int = 4,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "router_w": rng.normal(0.0, 0.2, size=(num_experts, dim)).astype(np.float32),
        "router_bias": rng.normal(0.0, 0.1, size=(num_experts,)).astype(np.float32),
        "expert_w1": rng.normal(0.0, 0.2, size=(num_experts, hidden_dim, dim)).astype(np.float32),
        "expert_w2": rng.normal(0.0, 0.2, size=(num_experts, dim, hidden_dim)).astype(np.float32),
        "expert_w3": rng.normal(0.0, 0.2, size=(num_experts, hidden_dim, dim)).astype(np.float32),
        "expert_norms": np.ones((num_experts, dim), dtype=np.float32),
    }


def test_relu2_valid_and_invalid_inputs() -> None:
    x = np.array([-3.0, -0.0, 0.0, 2.0, 3.5], dtype=np.float32)
    np.testing.assert_allclose(relu2(x), np.array([0.0, 0.0, 0.0, 4.0, 12.25], dtype=np.float32))

    for bad in (None, np.array([], dtype=np.float32), np.array([np.nan], dtype=np.float32), np.array([np.inf], dtype=np.float32)):
        with pytest.raises(ValueError):
            relu2(bad)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="numeric dtype"):
        relu2(np.array([True, False]))

    with pytest.raises(ValueError, match="overflowed float32"):
        relu2(np.array([1e20], dtype=np.float32))


def test_ergo_route_valid_sigmoid_softmax_and_guards() -> None:
    logits = np.array([1000.0, 999.0, 998.0, 997.0], dtype=np.float32)
    order, weights = ergo_route(logits, top_k=2, router="softmax", norm_topk=True, scaling_factor=2.5)
    assert order.tolist() == [0, 1]
    assert float(np.sum(weights)) == pytest.approx(2.5, rel=1e-6)

    # Bias affects selection order only, not weight values
    sig_logits = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    bias = np.array([10.0, 0.0, 0.0, 0.0], dtype=np.float32)
    order_b, weights_b = ergo_route(sig_logits, top_k=2, router="sigmoid", bias=bias, norm_topk=False)
    assert order_b.tolist() == [0, 3]
    expected_w0 = 1.0 / (1.0 + np.exp(-0.1))
    assert float(weights_b[0]) == pytest.approx(expected_w0, rel=1e-6)

    # Invalid inputs
    with pytest.raises(ValueError, match="non-empty"):
        ergo_route(np.array([], dtype=np.float32), top_k=1)
    with pytest.raises(ValueError, match="1D"):
        ergo_route(np.zeros((2, 2), dtype=np.float32), top_k=1)
    with pytest.raises(ValueError, match="non-finite"):
        ergo_route(np.array([0.0, np.nan], dtype=np.float32), top_k=1)
    for bad_k in (0, -1, True, 5):
        with pytest.raises(ValueError, match="top_k"):
            ergo_route(sig_logits, top_k=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported router kind"):
        ergo_route(sig_logits, top_k=2, router="linear")
    with pytest.raises(ValueError, match="expected"):
        ergo_route(sig_logits, top_k=2, bias=np.zeros((3,), dtype=np.float32))
    with pytest.raises(ValueError, match="scaling_factor"):
        ergo_route(sig_logits, top_k=2, scaling_factor=float("nan"))
    with pytest.raises(TypeError, match="scaling_factor"):
        ergo_route(sig_logits, top_k=2, scaling_factor=True)  # type: ignore[arg-type]


def test_ergo_moe_layer_dense_and_moe_resilience() -> None:
    w = _make_moe_weights(dim=8, hidden_dim=12, num_experts=4)
    x = np.linspace(-0.5, 0.5, 8, dtype=np.float32)

    # Valid dense and MoE paths
    dense_out = ergo_moe_layer(x, layer_idx=0, dense_layers=(0,), dense_mlp=lambda v: v * 2.0)
    np.testing.assert_allclose(dense_out, x * 2.0)

    moe_out = ergo_moe_layer(
        x,
        layer_idx=1,
        dense_layers=(0,),
        top_k=2,
        shared_mlp=lambda v: v * 0.5,
        **w,
    )
    assert moe_out.shape == (8,)
    assert moe_out.dtype == np.float32
    assert bool(np.all(np.isfinite(moe_out)))

    # Bad layer_idx and eps
    for bad_idx in (-1, True, "1"):
        with pytest.raises(ValueError, match="layer_idx"):
            ergo_moe_layer(x, layer_idx=bad_idx, **w)  # type: ignore[arg-type]
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            ergo_moe_layer(x, layer_idx=1, top_k=2, eps=bad_eps, **w)

    # Dense layer guards
    with pytest.raises(ValueError, match="dense_mlp is None"):
        ergo_moe_layer(x, layer_idx=0, dense_layers=(0,))
    with pytest.raises(TypeError, match="callable"):
        ergo_moe_layer(x, layer_idx=0, dense_layers=(0,), dense_mlp=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected"):
        ergo_moe_layer(x, layer_idx=0, dense_layers=(0,), dense_mlp=lambda _v: np.zeros((4,), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        ergo_moe_layer(x, layer_idx=0, dense_layers=(0,), dense_mlp=lambda v: np.full_like(v, np.nan))

    # Missing weights
    with pytest.raises(ValueError, match="requires router_w"):
        ergo_moe_layer(x, layer_idx=1, top_k=2)

    # Shape mismatches on router_w, expert_w1/w2/w3, expert_norms
    with pytest.raises(ValueError, match="router_w"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, **{**w, "router_w": np.zeros((4, 6), dtype=np.float32)})
    with pytest.raises(ValueError, match="expert_w1"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, **{**w, "expert_w1": np.zeros((3, 12, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="expert_w3"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, **{**w, "expert_w3": np.zeros((4, 10, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="expert_w2"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, **{**w, "expert_w2": np.zeros((4, 7, 12), dtype=np.float32)})
    with pytest.raises(ValueError, match="expert_norms"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, **{**w, "expert_norms": np.ones((4, 6), dtype=np.float32)})

    # Non-finite input / shared_mlp output
    bad_x = x.copy()
    bad_x[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ergo_moe_layer(bad_x, layer_idx=1, top_k=2, **w)
    with pytest.raises(TypeError, match="shared_mlp"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, shared_mlp="not_callable", **w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shared_mlp output"):
        ergo_moe_layer(x, layer_idx=1, top_k=2, shared_mlp=lambda _v: np.zeros((3,), dtype=np.float32), **w)


def test_ergo_residual_and_double_norm_resilience() -> None:
    res = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    sub = np.array([1e20, -1e20, 1e20, -1e20], dtype=np.float32)  # large magnitude: float64 RMSNorm avoids inf
    norm_in = np.ones((4,), dtype=np.float32)
    norm_out = np.ones((4,), dtype=np.float32)
    gate = np.zeros((4,), dtype=np.float32)

    out_sig = ergo_per_dim_residual_add(res, sub, norm_out, gate, use_sigmoid=True)
    assert out_sig.shape == (4,)
    assert bool(np.all(np.isfinite(out_sig)))
    # sigmoid(0) = 0.5, rmsnorm([+1e20, -1e20, +1e20, -1e20]) = [+1, -1, +1, -1]
    np.testing.assert_allclose(out_sig, res + 0.5 * np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32), rtol=1e-5)

    out_lin = ergo_per_dim_residual_add(res, np.ones((4,), dtype=np.float32), norm_out, np.full((4,), 2.0, dtype=np.float32), use_sigmoid=False)
    np.testing.assert_allclose(out_lin, res + 2.0, rtol=1e-5, atol=1e-5)

    dbl = ergo_double_norm_sublayer(res, lambda v: v * 2.0, norm_in, norm_out, gate)
    assert dbl.shape == (4,) and bool(np.all(np.isfinite(dbl)))

    # Mismatched shapes, NaN, bad eps, non-callable sublayer
    with pytest.raises(ValueError, match="expected"):
        ergo_per_dim_residual_add(res, np.ones((3,), dtype=np.float32), norm_out, gate)
    with pytest.raises(ValueError, match="expected"):
        ergo_per_dim_residual_add(res, sub, np.ones((3,), dtype=np.float32), gate)
    with pytest.raises(ValueError, match="expected"):
        ergo_per_dim_residual_add(res, sub, norm_out, np.ones((3,), dtype=np.float32))
    with pytest.raises(ValueError, match="eps"):
        ergo_per_dim_residual_add(res, sub, norm_out, gate, eps=0.0)
    with pytest.raises(TypeError, match="sublayer_fn"):
        ergo_double_norm_sublayer(res, None, norm_in, norm_out, gate)  # type: ignore[arg-type]


def test_memory_and_extreme_dimension_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MAX_ERGO_ELEMENTS, MAX_ERGO_DIM, and MAX_ERGO_EXPERTS ceilings reject oversized inputs cleanly."""
    assert MAX_ERGO_DIM > 0 and MAX_ERGO_EXPERTS > 0 and MAX_ERGO_ELEMENTS > 0

    monkeypatch.setattr(ergo_ops, "MAX_ERGO_EXPERTS", 4)
    with pytest.raises(ValueError, match="MAX_ERGO_EXPERTS"):
        ergo_route(np.zeros((5,), dtype=np.float32), top_k=1)

    monkeypatch.setattr(ergo_ops, "MAX_ERGO_DIM", 4)
    with pytest.raises(ValueError, match="MAX_ERGO_DIM"):
        ergo_per_dim_residual_add(
            np.zeros((5,), dtype=np.float32),
            np.zeros((5,), dtype=np.float32),
            np.ones((5,), dtype=np.float32),
            np.zeros((5,), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="MAX_ERGO_DIM"):
        ergo_moe_layer(np.zeros((5,), dtype=np.float32), layer_idx=0, dense_layers=(0,), dense_mlp=lambda v: v)

    monkeypatch.setattr(ergo_ops, "MAX_ERGO_ELEMENTS", 16)
    with pytest.raises(MemoryError, match="memory bound"):
        relu2(np.zeros((17,), dtype=np.float32))
