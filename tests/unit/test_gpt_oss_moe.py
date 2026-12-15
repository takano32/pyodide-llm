"""T3007.2: Unit tests for gpt-oss MoE extensions (router bias, expert biases, clipped SwiGLU, expert index)."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from engine.expert_index import (
    MOE_EXPERT_BIAS_TENSORS,
    ExpertCache,
    build_expert_index,
    deserialize_expert_index,
    serialize_expert_index,
)
from engine.layers import GPT_OSS_SWIGLU_ALPHA, gpt_oss_swiglu, rmsnorm
from engine.layout import Dims, moe_form
from engine.model import Llama
from engine.moe import MoELayer, OnDemandExpertStore, SwiGLUExpert, shared_routed_moe_forward, topk_route


def test_moe_form_gpt_oss_fields_and_validation() -> None:
    base = moe_form({"experts": 4, "top_k": 2, "expert_dim": 16})
    assert base is not None
    assert "router_bias" not in base
    assert "expert_bias" not in base
    assert "swiglu_limit" not in base
    assert "swiglu_alpha" not in base

    ext = moe_form(
        {
            "experts": 4,
            "top_k": 2,
            "expert_dim": 16,
            "router_bias": True,
            "expert_bias": True,
            "swiglu_limit": 7.0,
            "swiglu_alpha": 1.702,
        }
    )
    assert ext is not None
    assert ext["router_bias"] is True
    assert ext["expert_bias"] is True
    assert ext["swiglu_limit"] == 7.0
    assert ext["swiglu_alpha"] == 1.702

    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="swiglu_limit"):
            moe_form({"experts": 4, "top_k": 2, "expert_dim": 16, "swiglu_limit": bad})
        with pytest.raises(ValueError, match="swiglu_alpha"):
            moe_form({"experts": 4, "top_k": 2, "expert_dim": 16, "swiglu_alpha": bad})


def test_layout_defs_emits_optional_moe_bias_rows() -> None:
    header = (32, 64, 2, 4, 2, 64, 16)
    base_dims = Dims(header, {"arch": "llama", "moe": {"experts": 4, "top_k": 2, "expert_dim": 16}})
    base_names = {r.name for r in base_dims.rows()}
    assert "moe_router_bias" not in base_names
    assert not (set(MOE_EXPERT_BIAS_TENSORS) & base_names)

    bias_dims = Dims(
        header,
        {
            "arch": "llama",
            "moe": {"experts": 4, "top_k": 2, "expert_dim": 16, "router_bias": True, "expert_bias": True},
        },
    )
    by_name = {r.name: r for r in bias_dims.rows()}
    assert by_name["moe_router_bias"].shape == (2, 4)
    assert by_name["moe_b1"].shape == (2, 4, 16)
    assert by_name["moe_b2"].shape == (2, 4, 32)
    assert by_name["moe_b3"].shape == (2, 4, 16)


def test_expert_index_with_and_without_expert_biases() -> None:
    header = (32, 64, 2, 4, 2, 64, 16)
    no_bias_rows = Dims(header, {"arch": "llama", "moe": {"experts": 4, "top_k": 2, "expert_dim": 16}}).rows()
    idx_plain = build_expert_index(no_bias_rows, "float32")
    assert all(s.b1 is None and s.b2 is None and s.b3 is None for s in idx_plain.slots)
    raw_plain = serialize_expert_index(idx_plain)
    assert '"b1"' not in raw_plain
    assert deserialize_expert_index(raw_plain) == idx_plain

    bias_rows = Dims(
        header,
        {
            "arch": "llama",
            "moe": {"experts": 4, "top_k": 2, "expert_dim": 16, "router_bias": True, "expert_bias": True},
        },
    ).rows()
    idx_bias = build_expert_index(bias_rows, "float32")
    assert idx_bias.expert_bytes > idx_plain.expert_bytes
    for slot in idx_bias.slots:
        assert slot.b1 is not None and slot.b1.bytes == 16 * 4
        assert slot.b2 is not None and slot.b2.bytes == 32 * 4
        assert slot.b3 is not None and slot.b3.bytes == 16 * 4
    roundtrip = deserialize_expert_index(serialize_expert_index(idx_bias))
    assert roundtrip == idx_bias

    # ExpertCache.fetch reads w1, w2, w3 + b1, b2, b3
    backing = bytes(i % 251 for i in range(idx_bias.total_bytes))
    cache = ExpertCache(idx_bias, capacity_slots=2, reader=lambda off, sz: backing[off : off + sz])
    payload = cache.fetch(1, 2)
    slot = next(s for s in idx_bias.slots if s.layer == 1 and s.expert == 2)
    assert len(payload) == slot.total_bytes
    assert cache.telemetry().read_ops == 6

    # Partial bias rows rejected
    partial_rows = [r for r in bias_rows if r.name != "moe_b3"]
    with pytest.raises(ValueError, match="Incomplete MoE expert bias"):
        build_expert_index(partial_rows, "float32")


def test_gpt_oss_swiglu_clipping_and_offset() -> None:
    limit = 7.0
    alpha = GPT_OSS_SWIGLU_ALPHA
    gate = np.array([-20.0, -7.0, 0.0, 3.0, 7.0, 15.0], dtype=np.float32)
    up = np.array([-12.0, -7.0, 0.0, 2.5, 7.0, 20.0], dtype=np.float32)
    got = gpt_oss_swiglu(gate, up, limit=limit, alpha=alpha)

    expected = []
    for g, u in zip(gate.tolist(), up.tolist(), strict=True):
        gc = min(g, limit)  # upper-only clip on gate; negative values remain unclipped
        uc = max(-limit, min(limit, u))
        sig = 1.0 / (1.0 + math.exp(-alpha * gc))
        expected.append((uc + 1.0) * gc * sig)
    np.testing.assert_allclose(got, np.array(expected, dtype=np.float32), rtol=1e-6, atol=1e-6)

    # Specifically verify:
    # 1) gate > limit clips identically to gate == limit
    g_hi = gpt_oss_swiglu(np.array([15.0], dtype=np.float32), np.array([1.0], dtype=np.float32), limit=7.0)
    g_at = gpt_oss_swiglu(np.array([7.0], dtype=np.float32), np.array([1.0], dtype=np.float32), limit=7.0)
    np.testing.assert_allclose(g_hi, g_at, atol=1e-6)
    # 2) gate < -limit is NOT clipped to -limit
    g_neg_far = gpt_oss_swiglu(np.array([-12.0], dtype=np.float32), np.array([1.0], dtype=np.float32), limit=7.0)
    g_neg_lim = gpt_oss_swiglu(np.array([-7.0], dtype=np.float32), np.array([1.0], dtype=np.float32), limit=7.0)
    assert not np.allclose(g_neg_far, g_neg_lim)
    # 3) +1.0 offset yields non-zero output when up == 0.0 and gate > 0
    zero_up = gpt_oss_swiglu(np.array([2.0], dtype=np.float32), np.array([0.0], dtype=np.float32), limit=7.0)
    assert float(zero_up[0]) == pytest.approx(2.0 / (1.0 + math.exp(-1.702 * 2.0)), abs=1e-6)


def test_router_bias_and_expert_biases_in_moe_helpers() -> None:
    x = np.array([1.0, -0.5, 0.25, 0.75], dtype=np.float32)
    rw = np.zeros((4, 4), dtype=np.float32)
    bias = np.array([0.1, 3.0, -2.0, 2.0], dtype=np.float32)
    idx, w = topk_route(x, rw, top_k=2, norm_topk_prob=True, router_bias=bias)
    assert idx.tolist() == [1, 3]
    p1 = math.exp(3.0)
    p3 = math.exp(2.0)
    np.testing.assert_allclose(w, np.array([p1 / (p1 + p3), p3 / (p1 + p3)], dtype=np.float32), atol=1e-6)

    rng = np.random.default_rng(7)
    w1 = rng.standard_normal((6, 4)).astype(np.float32) * 0.2
    w2 = rng.standard_normal((4, 6)).astype(np.float32) * 0.2
    w3 = rng.standard_normal((6, 4)).astype(np.float32) * 0.2
    b1 = rng.standard_normal((6,)).astype(np.float32) * 0.5
    b2 = rng.standard_normal((4,)).astype(np.float32) * 0.5
    b3 = rng.standard_normal((6,)).astype(np.float32) * 0.5

    exp = SwiGLUExpert(w1, w2, w3, b1=b1, b2=b2, b3=b3, swiglu_limit=7.0)
    out = exp(x)
    ref = w2 @ gpt_oss_swiglu(w1 @ x + b1, w3 @ x + b3, limit=7.0) + b2
    np.testing.assert_allclose(out, ref, atol=1e-5)

    store = OnDemandExpertStore(lambda _eid: exp, max_resident=4)
    layer = MoELayer(rw, store, top_k=2, norm_topk_prob=True, router_bias=bias)
    np.testing.assert_allclose(layer(x), ref, atol=1e-5)

    ew1 = np.stack([w1] * 4)
    ew2 = np.stack([w2] * 4)
    ew3 = np.stack([w3] * 4)
    eb1 = np.stack([b1] * 4)
    eb2 = np.stack([b2] * 4)
    eb3 = np.stack([b3] * 4)
    sr_out = shared_routed_moe_forward(
        x,
        rw,
        ew1,
        ew2,
        ew3,
        top_k=2,
        router_act="softmax",
        norm_topk_prob=True,
        router_bias=bias,
        expert_b1=eb1,
        expert_b2=eb2,
        expert_b3=eb3,
        swiglu_limit=7.0,
    )
    np.testing.assert_allclose(sr_out, ref, atol=1e-5)


def test_llama_forward_gpt_oss_moe_end_to_end() -> None:
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 16, 32, 1, 2, 2, 32, 16
    moe_cfg = {
        "experts": 4,
        "top_k": 2,
        "shared": 0,
        "expert_dim": 12,
        "shared_dim": 0,
        "norm_topk": True,
        "router_bias": True,
        "expert_bias": True,
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
    }
    header = (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
    dims = Dims(header, {"arch": "llama", "moe": moe_cfg})
    rng = np.random.default_rng(3007)
    chunks = [struct.pack("7i", *header)]
    for row in dims.rows():
        if row.name.startswith("rms_"):
            arr = np.ones(row.shape, dtype=np.float32)
        elif row.name == "moe_router_bias":
            arr = np.array([[0.2, 5.0, -1.0, 3.0]], dtype=np.float32)
        elif row.name in ("moe_b1", "moe_b2", "moe_b3"):
            arr = (rng.standard_normal(row.shape) * 0.4).astype(np.float32)
        elif row.name == "moe_w1":
            # Include large values to exercise swiglu_limit clipping
            arr = (rng.standard_normal(row.shape) * 2.5).astype(np.float32)
        elif row.name == "moe_w3":
            arr = (rng.standard_normal(row.shape) * 2.5).astype(np.float32)
        else:
            arr = (rng.standard_normal(row.shape) * 0.15).astype(np.float32)
        chunks.append(arr.tobytes())
    buf = bytearray(b"".join(chunks))

    tok_buf = struct.pack("<I", 4) + b"".join(struct.pack("<fi", 0.0, len(f"t{i}".encode())) + f"t{i}".encode() for i in range(vocab_size))
    model = Llama(buf, tok_buf, dtype="float32", moe=moe_cfg)
    assert model.moe_router_bias is not None
    assert model.moe_b1 is not None and model.moe_b2 is not None and model.moe_b3 is not None

    hidden = model.forward(3, 0, need_logits=False, return_hidden=True)
    assert hidden is not None
    assert np.all(np.isfinite(hidden))

    # Zero out attention weights so residual before FFN == token embedding, verifying exact FFN math
    model.wq[...] = 0.0
    model.wk[...] = 0.0
    model.wv[...] = 0.0
    model.wo[...] = 0.0
    x0 = model.token_embedding_table[5].copy()
    got_hidden = model.forward(5, 0, need_logits=False, return_hidden=True)

    xb = rmsnorm(x0, model.rms_ffn_weight[0], model.rms_norm_eps)
    idx, weights = topk_route(xb, model.moe_router[0], top_k=2, norm_topk_prob=True, router_bias=model.moe_router_bias[0])
    ffn_out = np.zeros_like(x0)
    for eid, w in zip(idx, weights, strict=True):
        e = int(eid)
        g = model.moe_w1[0, e] @ xb + model.moe_b1[0, e]
        u = model.moe_w3[0, e] @ xb + model.moe_b3[0, e]
        eh = gpt_oss_swiglu(g, u, limit=7.0, alpha=1.702)
        ffn_out += np.float32(w) * (model.moe_w2[0, e] @ eh + model.moe_b2[0, e])
    expected_hidden = rmsnorm(x0 + ffn_out, model.rms_final_weight, model.rms_norm_eps)
    np.testing.assert_allclose(got_hidden, expected_hidden, rtol=1e-5, atol=1e-5)
