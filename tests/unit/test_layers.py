"""tests/unit/test_layers.py (T1637):
Unit test coverage, numerical stability, involution invariants, and boundary guards
for `src/python/engine/layers.py`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.layers import (
    apply_irope,
    chunked_attention_bounds,
    chunked_attention_mask,
    delta_rule,
    gelu,
    gelu_erf,
    hadamard,
    head_norm,
    l2_heads,
    layernorm,
    llama4_attention_step,
    nope_temperature_scale,
    partial_rope,
    relu2,
    rmsnorm,
    rope,
    rope_frequencies,
    rope_magnitude,
    rotate,
    rotated_form,
    sign_bits,
    silu,
    softplus,
    unrotate,
)


def test_norms_zero_vector_stability_and_exact_scaling():
    w = np.ones(8, dtype=np.float32) * 2.0
    b = np.full(8, 0.5, dtype=np.float32)

    z = np.zeros(8, dtype=np.float32)
    assert np.all(rmsnorm(z, w) == 0.0)
    assert np.all(np.isfinite(rmsnorm(z, w)))
    np.testing.assert_allclose(layernorm(z, w, b), b, atol=1e-6)

    # Constant vector x = c -> rmsnorm(x, w) ≈ w * sign(c) for eps << c^2
    x = np.full(8, 3.0, dtype=np.float32)
    np.testing.assert_allclose(rmsnorm(x, w, eps=1e-6), w, atol=1e-4)

    # head_norm normalizes each head independently
    h2 = np.concatenate([np.full(4, 2.0, dtype=np.float32), np.full(4, -5.0, dtype=np.float32)])
    hn = head_norm(h2, np.ones(4, dtype=np.float32), eps=1e-6)
    np.testing.assert_allclose(hn[:4], 1.0, atol=1e-4)
    np.testing.assert_allclose(hn[4:], -1.0, atol=1e-4)


def test_activations_accuracy_and_extreme_value_stability():
    xs = np.array([-100.0, -20.0, -3.0, -0.5, 0.0, 0.5, 3.0, 20.0, 100.0], dtype=np.float32)

    g_tanh = gelu(xs)
    g_exact = gelu_erf(xs)
    assert np.all(np.isfinite(g_tanh))
    assert np.all(np.isfinite(g_exact))
    assert g_exact[4] == 0.0
    # Verify Abramowitz & Stegun gelu_erf matches math.erf within 1e-5 across moderate range
    for val in (-3.0, -0.5, 0.0, 0.5, 3.0):
        ref = 0.5 * val * (1.0 + math.erf(val / math.sqrt(2.0)))
        got = float(gelu_erf(np.array([val], dtype=np.float32))[0])
        assert abs(got - ref) < 1e-5

    sp = softplus(xs)
    assert np.all(np.isfinite(sp))
    assert sp[-1] == 100.0  # linear past 20
    assert sp[0] >= 0.0

    r2 = relu2(np.array([-4.0, 0.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(r2, np.array([0.0, 0.0, 9.0], dtype=np.float32))

    s = silu(np.array([0.0, 1.0], dtype=np.float32))
    assert s[0] == 0.0 and math.isclose(float(s[1]), 1.0 / (1.0 + math.exp(-1.0)), rel_tol=1e-5)


def test_l2_heads_and_delta_rule_in_place_update():
    x = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)
    normed = l2_heads(x, 2)
    assert normed.shape == (2, 2)
    np.testing.assert_allclose(normed[0], [0.6, 0.8], atol=1e-5)
    np.testing.assert_allclose(normed[1], [0.0, 0.0], atol=1e-6)

    state = np.ones((2, 3, 4), dtype=np.float32)
    q = np.ones((2, 3), dtype=np.float32)
    k = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    v = np.full((2, 4), 2.0, dtype=np.float32)
    # Decay=0 resets old state, beta=1 writes outer(k, v)
    out = delta_rule(state, q, k, v, beta=np.ones(2, dtype=np.float32), decay=np.zeros(2, dtype=np.float32))
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out, v, atol=1e-6)


def test_hadamard_rotate_unrotate_and_rotated_form_guards():
    rng = np.random.default_rng(1637)
    x = rng.normal(size=(3, 16)).astype(np.float32)
    # Hadamard is its own inverse
    np.testing.assert_allclose(hadamard(hadamard(x, 8), 8), x, atol=1e-5)

    signs = np.where(rng.integers(0, 2, size=16) == 0, 1.0, -1.0).astype(np.float32)
    np.testing.assert_allclose(unrotate(rotate(x, signs, 8), signs, 8), x, atol=1e-5)

    # rotated_form roundtrip via sign_bits
    form = rotated_form({"block": 8, "signs": {"16": sign_bits(signs)}}, widths=(16,))
    assert form is not None and form["block"] == 8
    np.testing.assert_array_equal(form["signs"][16], signs)
    assert rotated_form(None) is None

    # Guards: non-power-of-two block, bad width, missing width
    with pytest.raises(ValueError, match="power of two"):
        hadamard(x, 6)
    with pytest.raises(ValueError, match="power of two"):
        rotated_form({"block": 6, "signs": {}})
    with pytest.raises(ValueError, match="whole blocks"):
        rotated_form({"block": 8, "signs": {"12": "0000"}})
    with pytest.raises(ValueError, match="no signs for an input"):
        rotated_form({"block": 8, "signs": {"16": sign_bits(signs)}}, widths=(32,))


def test_rope_partial_rope_frequencies_and_magnitude_variants():
    x = np.array([[1.0, 0.0, 0.0, 1.0, 5.0, 6.0]], dtype=np.float32)
    cos = np.array([0.0, 1.0], dtype=np.float32)
    sin = np.array([1.0, 0.0], dtype=np.float32)
    # partial_rope rotates first 4 dims and leaves trailing [5.0, 6.0] untouched
    turned = partial_rope(x, cos, sin, rotary=4)
    np.testing.assert_allclose(turned[0, :4], [0.0, 1.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(turned[0, 4:], [5.0, 6.0])
    # Full rope matches
    np.testing.assert_allclose(rope(x[:, :4], cos, sin), turned[:, :4], atol=1e-6)

    base = rope_frequencies(8, 10000.0)
    assert base.shape == (4,)
    np.testing.assert_allclose(rope_frequencies(8, 10000.0, {"rope_type": "linear", "factor": 2.0}), base / 2.0)
    np.testing.assert_allclose(
        rope_frequencies(8, 10000.0, {"rope_type": "longrope", "short_factor": [1.0, 2.0, 2.0, 4.0]}),
        base / np.array([1.0, 2.0, 2.0, 4.0]),
    )
    yarn_f = rope_frequencies(8, 10000.0, {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 2048})
    assert yarn_f.shape == (4,) and np.all(np.isfinite(yarn_f))
    llama3_f = rope_frequencies(
        8,
        500000.0,
        {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
    )
    assert llama3_f.shape == (4,) and np.all(np.isfinite(llama3_f))

    # rope_magnitude
    assert rope_magnitude(None) == 1.0
    assert rope_magnitude({"rope_type": "longrope", "attention_factor": 1.19}) == 1.19
    assert rope_magnitude({"rope_type": "yarn", "factor": 4.0}) > 1.0
    assert rope_magnitude({"rope_type": "yarn", "factor": 4.0, "attention_factor": 1.25}) == 1.25

    # Guards: bad longrope length & unsupported kind
    with pytest.raises(ValueError, match="longrope"):
        rope_frequencies(8, 10000.0, {"rope_type": "longrope", "short_factor": [1.0, 2.0]})
    with pytest.raises(ValueError, match="not supported"):
        rope_frequencies(8, 10000.0, {"rope_type": "unknown_xyz"})


def test_llama4_irope_and_chunked_attention_bounds_and_isolation():
    assert nope_temperature_scale(0) == 1.0
    assert nope_temperature_scale(8192) > 1.0

    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    cos = np.array([0.0, 0.0], dtype=np.float32)
    sin = np.array([1.0, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(apply_irope(x, cos, sin, is_nope=True), x)

    assert chunked_attention_bounds(0, 4) == (0, 1)
    assert chunked_attention_bounds(3, 4) == (0, 4)
    assert chunked_attention_bounds(4, 4) == (4, 5)
    assert chunked_attention_bounds(7, 4) == (4, 8)

    with pytest.raises(ValueError, match="positive"):
        chunked_attention_bounds(0, 0)
    with pytest.raises(ValueError, match="non-negative"):
        chunked_attention_bounds(-1, 4)
    with pytest.raises(ValueError, match="positive"):
        chunked_attention_mask(4, 0)

    mask = chunked_attention_mask(6, 3)
    assert mask.shape == (6, 6)
    # Position 4 (chunk 1) attends to 3,4 but NOT 0,1,2 or 5
    assert list(mask[4]) == [False, False, False, True, True, False]

    # llama4_attention_step: RoPE chunked layer ignores chunk 0 values at pos=4
    k_cache = np.ones((6, 1, 4), dtype=np.float32)
    v_cache = np.zeros((6, 1, 4), dtype=np.float32)
    v_cache[:3] = 100.0  # chunk 0
    v_cache[3:] = 1.0  # chunk 1
    q = np.ones((2, 4), dtype=np.float32)
    out_local = llama4_attention_step(q, k_cache, v_cache, pos=4, is_nope=False, chunk_size=3)
    np.testing.assert_allclose(out_local, 1.0, atol=1e-5)
    out_global = llama4_attention_step(q, k_cache, v_cache, pos=4, is_nope=True, chunk_size=3)
    assert float(out_global.mean()) > 50.0  # attends across chunk 0 (100.0) and chunk 1 (1.0)
