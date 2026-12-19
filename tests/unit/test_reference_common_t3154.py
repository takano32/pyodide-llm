"""In-process unit tests for shared NumPy reference primitives (T3154.2.3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import reference_common as rc


def test_activations_match_formulas() -> None:
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=np.float64)
    up = np.array([2.0, -1.5, 4.0, 0.5, -2.0], dtype=np.float64)

    np.testing.assert_allclose(rc.sigmoid(x), 1.0 / (1.0 + np.exp(-x)), rtol=1e-12)
    np.testing.assert_allclose(rc.sigmoid([100.0, -100.0], clip=10.0), [1.0 / (1.0 + math.exp(-10.0)), 1.0 / (1.0 + math.exp(10.0))], rtol=1e-12)
    np.testing.assert_allclose(rc.silu(x), x * rc.sigmoid(x), rtol=1e-12)
    np.testing.assert_allclose(rc.swiglu_activation(x, up), rc.silu(x) * up, rtol=1e-12)
    np.testing.assert_allclose(rc.geglu_tanh_activation(x, up), rc.gelu_tanh(x) * up, rtol=1e-12)
    np.testing.assert_allclose(rc.geglu_erf_activation(x, up), rc.gelu_erf(x) * up, rtol=1e-12)
    # gelu_tanh and gelu_erf agree closely across moderate range
    np.testing.assert_allclose(rc.gelu_tanh(x), rc.gelu_erf(x), rtol=1e-3, atol=1e-3)
    assert set(rc.GLU_ACTIVATIONS) == {"swiglu", "geglu", "geglu_erf"}


def test_rmsnorm_and_layernorm_f64_and_f32() -> None:
    rng = np.random.default_rng(3154)
    x = rng.normal(size=(3, 8)).astype(np.float32)
    w = (1.0 + 0.1 * rng.normal(size=8)).astype(np.float32)
    b = (0.05 * rng.normal(size=8)).astype(np.float32)

    rms_f64 = rc.rmsnorm(x, w, eps=1e-6)
    assert rms_f64.dtype == np.float64
    expected_rms = x.astype(np.float64) * w.astype(np.float64) / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6)
    rc.assert_allclose(rms_f64, expected_rms, rtol=1e-12, atol=1e-12, name="rmsnorm_f64")

    rms_f32 = rc.rmsnorm(x, w, eps=1e-6, as_float32=True)
    assert rms_f32.dtype == np.float32
    rc.assert_allclose(rms_f32, expected_rms, rtol=1e-6, atol=1e-6, name="rmsnorm_f32")

    ln_f64 = rc.layernorm(x, w, b, eps=1e-5)
    assert ln_f64.dtype == np.float64
    mean = np.mean(x.astype(np.float64), axis=-1, keepdims=True)
    var = np.mean((x.astype(np.float64) - mean) ** 2, axis=-1, keepdims=True)
    expected_ln = (x.astype(np.float64) - mean) / np.sqrt(var + 1e-5) * w.astype(np.float64) + b.astype(np.float64)
    rc.assert_allclose(ln_f64, expected_ln, rtol=1e-12, atol=1e-12, name="layernorm_f64")

    ln_f32 = rc.layernorm(x, w, b, eps=1e-5, as_float32=True)
    assert ln_f32.dtype == np.float32
    rc.assert_allclose(ln_f32, expected_ln, rtol=1e-6, atol=1e-6, name="layernorm_f32")


def test_softmax_numerical_stability() -> None:
    logits = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -1000.0, -1000.0]], dtype=np.float64)
    probs = rc.softmax(logits, axis=-1)
    assert np.all(np.isfinite(probs))
    rc.assert_allclose(probs.sum(axis=-1), [1.0, 1.0], rtol=1e-12, atol=1e-12, name="softmax_sum")
    rc.assert_allclose(probs[1], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], rtol=1e-12, atol=1e-12, name="softmax_uniform")


def test_causal_gqa_and_bidirectional_mha_attention() -> None:
    rng = np.random.default_rng(7)
    heads, kv_heads, head_dim = 4, 2, 8
    total_pos, tokens, pos = 6, 3, 2
    scale = 1.0 / math.sqrt(head_dim)
    q = rng.normal(size=(tokens, heads * head_dim))
    k = rng.normal(size=(total_pos, kv_heads * head_dim))
    v = rng.normal(size=(total_pos, kv_heads * head_dim))

    out_full = rc.causal_gqa_attention(q, k, v, heads=heads, kv_heads=kv_heads, scale=scale, window=0, pos=pos)
    assert out_full.shape == (tokens, heads * head_dim)
    # Token 0 at pos=2 sees positions [0, 1, 2]; modifying pos 3..5 must not affect it
    k_future = k.copy()
    v_future = v.copy()
    k_future[3:] += 50.0
    v_future[3:] -= 50.0
    out_future = rc.causal_gqa_attention(q, k_future, v_future, heads=heads, kv_heads=kv_heads, scale=scale, window=0, pos=pos)
    rc.assert_allclose(out_full[0], out_future[0], rtol=1e-12, atol=1e-12, name="causal_mask")

    # Sliding window=2 at pos=2 means token 0 only attends [1, 2], so pos 0 is masked out
    k_old = k.copy()
    v_old = v.copy()
    k_old[0] += 100.0
    v_old[0] -= 100.0
    out_win_a = rc.causal_gqa_attention(q, k, v, heads=heads, kv_heads=kv_heads, scale=scale, window=2, pos=pos)
    out_win_b = rc.causal_gqa_attention(q, k_old, v_old, heads=heads, kv_heads=kv_heads, scale=scale, window=2, pos=pos)
    rc.assert_allclose(out_win_a[0], out_win_b[0], rtol=1e-12, atol=1e-12, name="sliding_window")

    qb = rng.normal(size=(heads, 4, head_dim))
    kb = rng.normal(size=(heads, 4, head_dim))
    vb = rng.normal(size=(heads, 4, head_dim))
    out_bi = rc.bidirectional_mha_attention(qb, kb, vb)
    assert out_bi.shape == (heads, 4, head_dim)
    assert np.all(np.isfinite(out_bi))


def test_rope_order_and_rotation_roundtrip() -> None:
    size = 8
    order = rc.hf_interleaved_order(size)
    assert order.tolist() == [0, 2, 4, 6, 1, 3, 5, 7]

    rng = np.random.default_rng(42)
    arr = rng.normal(size=(2, 3, size))
    rc.assert_allclose(rc.deinterleave_pairs(arr), arr[..., order], rtol=1e-12, atol=1e-12, name="deinterleave_pairs")

    angles = rng.uniform(-1.0, 1.0, size=(3, size // 2))
    cos, sin = np.cos(angles), np.sin(angles)
    # Rotate each position with forward helper, then invert with unrotate_interleaved_pairs
    rotated = np.empty_like(arr)
    for p in range(3):
        for h in range(2):
            rotated[h, p] = rc.rotate_interleaved_pairs(arr[h, p], cos[p], sin[p], size)
    recovered = rc.unrotate_interleaved_pairs(rotated, 0, cos, sin)
    rc.assert_allclose(recovered, arr, rtol=1e-12, atol=1e-12, name="rope_roundtrip")

    # Partial rotation leaves tail untouched
    partial = rc.rotate_interleaved_pairs(arr[0, 0], cos[0], sin[0], size, turned=4)
    rc.assert_allclose(partial[4:], arr[0, 0, 4:], rtol=0.0, atol=0.0, name="rope_partial_tail")


def test_dequant_grouped_and_tolerance_helpers() -> None:
    codes = np.array([[1, -2, 3, 4], [-1, 0, 2, -3]], dtype=np.int8)
    scales = np.array([[0.5, 2.0], [1.0, -0.25]], dtype=np.float32)
    got = rc.dequant_grouped(codes, scales, group_size=2)
    expected = np.array([[0.5, -1.0, 6.0, 8.0], [-1.0, 0.0, -0.5, 0.75]], dtype=np.float64)
    rc.assert_allclose(got, expected, rtol=1e-12, atol=1e-12, name="dequant_grouped")

    ok, max_abs, rel = rc.check_allclose([1.0, 2.0], [1.0, 2.0 + 1e-7], rtol=1e-5, atol=1e-6)
    assert ok and max_abs == pytest.approx(1e-7) and rel > 0.0

    ok_nan, max_abs_nan, _ = rc.check_allclose([float("nan")], [1.0])
    assert not ok_nan and math.isinf(max_abs_nan)

    with pytest.raises(AssertionError, match="shape mismatch"):
        rc.assert_allclose([1.0, 2.0], [1.0], name="bad_shape")

    with pytest.raises(AssertionError, match="mismatch"):
        rc.assert_allclose([1.0, 2.0], [1.0, 3.0], rtol=1e-5, atol=1e-6, name="bad_val")


def test_refactored_reference_modules_import_cleanly() -> None:
    import format_check
    import reference_gemma4
    import reference_llama
    import reference_plamo3
    import reference_qwen35

    from tests.gpu import gpu_answers

    assert reference_plamo3.hf_order is rc.hf_interleaved_order
    assert reference_plamo3.unturned is rc.unrotate_interleaved_pairs
    assert gpu_answers.GLUS is rc.GLU_ACTIVATIONS
    assert gpu_answers.gelu_erf is rc.gelu_erf
    assert callable(reference_gemma4.hf_interleaved_order)
    assert callable(reference_qwen35.hf_interleaved_order)
    assert callable(reference_llama.deinterleave_pairs)
    assert callable(format_check.same_ids)
