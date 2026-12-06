"""T845.1.1 & T845.1.2 unit tests for Amazon Ergo MoE contract extensions and NumPy reference."""

import numpy as np
import pytest
from engine.ergo_ops import ergo_moe_layer, ergo_route, relu2
from engine.layout import form_of, moe_form
from engine.layouts import Dims
from engine.plan import forward_plan


def test_moe_form_ergo_fields():
    base = moe_form({"experts": 8, "top_k": 2, "expert_dim": 32})
    assert base == {"experts": 8, "top_k": 2, "shared": 0, "expert_dim": 32, "shared_dim": 0, "norm_topk": True}

    ergo = moe_form({
        "experts": 256,
        "top_k": 8,
        "shared": 1,
        "expert_dim": 1024,
        "shared_dim": 2048,
        "norm_topk": True,
        "router": "sigmoid",
        "routed_scaling_factor": 2.5,
        "expert_norm": True,
        "dense_layers": [0],
    })
    assert ergo is not None
    assert ergo["router"] == "sigmoid"
    assert ergo["routed_scaling_factor"] == pytest.approx(2.5)
    assert ergo["expert_norm"] is True
    assert ergo["dense_layers"] == [0]

    with pytest.raises(ValueError):
        moe_form({"experts": 8, "top_k": 2, "expert_dim": 32, "router": "invalid"})
    with pytest.raises(ValueError):
        moe_form({"experts": 8, "top_k": 2, "expert_dim": 32, "routed_scaling_factor": 0.0})

    header = (32, 64, 2, 4, 2, 64, 32)
    dims = Dims(header, form_of({"moe": ergo}))
    plan = forward_plan(dims, "float32", lambda _off, n: b"\x00" * n, int8=False, kv_start=32)
    assert plan["moe"] == ergo


def test_ergo_sigmoid_routing_bias_only_affects_selection():
    logits = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    bias = np.array([0.0, 0.1, 5.0, 2.0], dtype=np.float32)
    order, weights = ergo_route(logits, top_k=2, router="sigmoid", bias=bias, norm_topk=True, scaling_factor=2.0)
    assert order.tolist() == [2, 3]
    # Because logits are identical (0.0 -> sigmoid 0.5), unbiased normalized weights are [0.5, 0.5] * 2.0 = [1.0, 1.0]
    assert np.allclose(weights, [1.0, 1.0], atol=1e-6)


def test_ergo_moe_layer_dense_vs_sparse_and_expert_norm():
    rng = np.random.default_rng(7)
    dim, e_dim, n_exp = 16, 24, 4
    x = rng.standard_normal((dim,), dtype=np.float32)
    dense_w = rng.standard_normal((dim, dim), dtype=np.float32) * 0.1
    dense_out = ergo_moe_layer(x, layer_idx=0, dense_layers=[0], dense_mlp=lambda v: dense_w @ v)
    assert np.allclose(dense_out, dense_w @ x, atol=1e-6)

    router_w = rng.standard_normal((n_exp, dim), dtype=np.float32) * 0.2
    router_bias = np.array([0.0, 0.5, -0.2, 0.3], dtype=np.float32)
    w1 = rng.standard_normal((n_exp, e_dim, dim), dtype=np.float32) * 0.1
    w2 = rng.standard_normal((n_exp, dim, e_dim), dtype=np.float32) * 0.1
    w3 = rng.standard_normal((n_exp, e_dim, dim), dtype=np.float32) * 0.1
    enorms = np.ones((n_exp, dim), dtype=np.float32) * 1.1
    shared_w = rng.standard_normal((dim, dim), dtype=np.float32) * 0.05

    y = ergo_moe_layer(
        x,
        layer_idx=1,
        dense_layers=[0],
        router_w=router_w,
        router_bias=router_bias,
        expert_w1=w1,
        expert_w2=w2,
        expert_w3=w3,
        expert_norms=enorms,
        shared_mlp=lambda v: shared_w @ v,
        top_k=2,
        router="sigmoid",
        norm_topk=True,
        scaling_factor=1.5,
    )
    assert y.shape == (dim,)
    assert np.all(np.isfinite(y))
    assert np.all(relu2(np.array([-2.0, 0.0, 3.0], dtype=np.float32)) == np.array([0.0, 0.0, 9.0], dtype=np.float32))


def test_ergo_double_norm_and_per_dim_gate():
    from engine.ergo_ops import ergo_double_norm_sublayer

    rng = np.random.default_rng(19)
    dim = 16
    res = rng.standard_normal((dim,), dtype=np.float32)
    w = rng.standard_normal((dim, dim), dtype=np.float32) * 0.1
    n_in = np.ones((dim,), dtype=np.float32)
    n_out = np.ones((dim,), dtype=np.float32) * 1.2
    gate = np.zeros((dim,), dtype=np.float32)  # sigmoid(0) = 0.5
    out = ergo_double_norm_sublayer(res, lambda v: w @ v, n_in, n_out, gate, eps=1e-6, use_sigmoid=True)
    assert out.shape == (dim,)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
