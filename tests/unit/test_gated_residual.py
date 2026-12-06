"""T838.1 unit tests for Gated Residuals (4-stream rank-256 residual mix) contract and NumPy reference."""

import numpy as np
import pytest
from engine.gated_residual import compute_residual_gates, gated_residual_read, gated_residual_write
from engine.layout import FORM, form_of, gated_residual_form
from engine.layouts import Dims
from engine.plan import forward_plan


def test_gated_residual_form_validation():
    assert "gated_residual" in FORM
    assert FORM["gated_residual"] is None
    gr = gated_residual_form({"streams": 4, "rank": 256})
    assert gr == {"streams": 4, "rank": 256}
    assert gated_residual_form(None) is None
    with pytest.raises(ValueError):
        gated_residual_form({"streams": 1, "rank": 256})
    with pytest.raises(ValueError):
        gated_residual_form({"streams": 4, "rank": 0})


def test_gated_residual_plan_propagation():
    header = (32, 64, 2, 4, 2, 64, 32)
    gr = {"streams": 4, "rank": 16}
    dims = Dims(header, form_of({"gated_residual": gr}))
    assert dims.gated_residual == gr
    plan = forward_plan(dims, "float32", lambda _off, n: b"\x00" * n, int8=False, kv_start=32)
    assert plan["gated_residual"] == gr


def test_gated_residual_math_invariants():
    rng = np.random.default_rng(7)
    s_cnt, dim, rank = 4, 32, 16
    streams = rng.standard_normal((s_cnt, dim), dtype=np.float32)
    sub_out = rng.standard_normal((dim,), dtype=np.float32)
    w_down = rng.standard_normal((rank, dim), dtype=np.float32) * 0.1
    w_read = rng.standard_normal((s_cnt, rank), dtype=np.float32) * 0.1
    w_write = rng.standard_normal((s_cnt, rank), dtype=np.float32) * 0.1
    w_mix = rng.standard_normal((s_cnt * s_cnt, rank), dtype=np.float32) * 0.1

    alpha, beta, mix = compute_residual_gates(streams, w_down, w_read, w_write, w_mix)
    assert alpha.shape == (s_cnt,)
    assert beta.shape == (s_cnt,)
    assert mix.shape == (s_cnt, s_cnt)
    assert np.all((alpha > 0.0) & (alpha < 1.0))
    assert np.all((beta > 0.0) & (beta < 1.0))
    assert np.allclose(mix.sum(axis=1), 1.0, atol=1e-6)

    x_in = gated_residual_read(streams, alpha)
    assert x_in.shape == (dim,)
    streams_next = gated_residual_write(streams, sub_out, beta, mix)
    assert streams_next.shape == (s_cnt, dim)
    assert np.all(np.isfinite(streams_next))
