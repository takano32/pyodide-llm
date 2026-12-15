"""Unit tests for T3009.2 Qwen4 4-stream Hyper-Connections and shared-expert gate."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from engine.gated_residual import hyper_connection_combine, hyper_connection_mix
from engine.layers import rmsnorm
from engine.layout import Dims, gated_residual_form, moe_form
from engine.model import Llama
from engine.moe import shared_routed_moe_forward


def _build_tokenizer(vocab_size: int) -> bytes:
    out = [struct.pack("<i", 4)]
    for i in range(vocab_size):
        piece = f"t{i}".encode()
        out.append(struct.pack("<fi", float(-i), len(piece)))
        out.append(piece)
    return b"".join(out)


def _build_checkpoint(header: tuple[int, ...], form: dict, rng: np.random.Generator) -> bytes:
    """Serialize a deterministic float32 checkpoint matching Dims(header, form).rows()."""
    dims = Dims(header, form)
    parts = [struct.pack("7i", *header)]
    for row in dims.rows():
        n = int(np.prod(row.shape))
        if "norm" in row.name:
            arr = (1.0 + 0.05 * rng.standard_normal(n)).astype(np.float32)
        else:
            arr = (0.05 * rng.standard_normal(n)).astype(np.float32)
        parts.append(arr.tobytes())
    return b"".join(parts)


def test_forms_validation_and_backward_compat():
    # Default gated_residual omits hyper_connections key for backward compatibility
    gr_default = gated_residual_form({"streams": 4, "rank": 16})
    assert gr_default == {"streams": 4, "rank": 16}
    assert "hyper_connections" not in gr_default

    gr_hc = gated_residual_form({"streams": 4, "rank": 16, "hyper_connections": True})
    assert gr_hc == {"streams": 4, "rank": 16, "hyper_connections": True}

    with pytest.raises(ValueError, match="hyper_connections"):
        gated_residual_form({"streams": 4, "rank": 16, "hyper_connections": "yes"})

    moe_sg = moe_form({"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 16, "shared_dim": 16, "shared_gate": True})
    assert moe_sg is not None
    assert moe_sg["shared_gate"] is True

    moe_no_sg = moe_form({"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 16, "shared_dim": 16})
    assert moe_no_sg is not None
    assert "shared_gate" not in moe_no_sg

    with pytest.raises(ValueError, match="shared_gate"):
        moe_form({"experts": 4, "top_k": 2, "shared": 0, "expert_dim": 16, "shared_gate": True})


def test_layout_replaces_standard_norms_for_hyper_connections_only():
    header = (16, 32, 2, 4, 2, -64, 32)
    hc_form = {
        "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 16, "shared_dim": 16, "shared_gate": True},
        "gated_residual": {"streams": 4, "rank": 8, "hyper_connections": True},
    }
    hc_rows = {r.name: r.shape for r in Dims(header, hc_form).rows()}

    # Standard RMSNorms must not be required when hyper_connections is enabled
    assert "rms_att_weight" not in hc_rows
    assert "rms_ffn_weight" not in hc_rows
    assert "rms_final_weight" not in hc_rows

    # Hyper-Connections + shared expert gate slots must be present with exact shapes
    assert hc_rows["hc_attn_norm"] == (2, 64)
    assert hc_rows["hc_attn_down_inject"] == (2, 12, 64)
    assert hc_rows["hc_attn_up"] == (2, 64, 8)
    assert hc_rows["hc_ffn_norm"] == (2, 64)
    assert hc_rows["hc_ffn_down_inject"] == (2, 12, 64)
    assert hc_rows["hc_ffn_up"] == (2, 64, 8)
    assert hc_rows["output_hc_norm"] == (64,)
    assert hc_rows["output_hc_down"] == (8, 64)
    assert hc_rows["output_hc_up"] == (64, 8)
    assert hc_rows["moe_shared_gate"] == (2, 16)

    # Non-HC gated_residual and plain models remain untouched
    legacy_rows = {r.name for r in Dims(header, {"gated_residual": {"streams": 4, "rank": 8}}).rows()}
    assert {"rms_att_weight", "rms_ffn_weight", "rms_final_weight"} <= legacy_rows
    assert "hc_attn_norm" not in legacy_rows
    assert "output_hc_norm" not in legacy_rows


def test_hyper_connection_mix_and_combine_math():
    streams = np.array([[1.0, 2.0, -1.0, 0.5], [0.5, -0.5, 1.5, 2.0]], dtype=np.float32)  # (S=2, D=4)
    norm_w = np.ones(8, dtype=np.float32)
    down_zero = np.zeros((3 + 2, 8), dtype=np.float32)  # R=3, S=2
    up_zero = np.zeros((8, 3), dtype=np.float32)

    mixed, inject = hyper_connection_mix(streams, norm_w, down_zero, up_zero, eps=1e-6)
    assert inject is not None
    # Zero down/up -> silu(0)=0 -> gate=sigmoid(0)=0.5, inject=2*sigmoid(0)=1.0
    expected_normed = np.stack([rmsnorm(streams[0], norm_w[:4], 1e-6), rmsnorm(streams[1], norm_w[4:], 1e-6)])
    np.testing.assert_allclose(mixed, 0.5 * expected_normed.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(inject, np.array([1.0, 1.0], dtype=np.float32), atol=1e-6)

    # Output collapse (no inject rows)
    out_mixed, out_inject = hyper_connection_mix(streams, norm_w, np.zeros((3, 8), dtype=np.float32), up_zero, eps=1e-6)
    assert out_inject is None
    np.testing.assert_allclose(out_mixed, mixed, atol=1e-6)

    # Combine adds inject[s] * sublayer_out to each stream
    sub = np.array([0.25, -0.5, 1.0, 0.75], dtype=np.float32)
    inj = np.array([0.5, 1.5], dtype=np.float32)
    updated = hyper_connection_combine(streams, sub, inj)
    np.testing.assert_allclose(updated[0], streams[0] + 0.5 * sub, atol=1e-6)
    np.testing.assert_allclose(updated[1], streams[1] + 1.5 * sub, atol=1e-6)


def test_shared_routed_moe_forward_with_shared_gate():
    rng = np.random.default_rng(7)
    dim, h_dim, s_dim, n_experts = 8, 12, 10, 4
    x = rng.standard_normal(dim).astype(np.float32)
    router_w = rng.standard_normal((n_experts, dim)).astype(np.float32) * 0.2
    w1 = rng.standard_normal((n_experts, h_dim, dim)).astype(np.float32) * 0.2
    w2 = rng.standard_normal((n_experts, dim, h_dim)).astype(np.float32) * 0.2
    w3 = rng.standard_normal((n_experts, h_dim, dim)).astype(np.float32) * 0.2
    sw1 = rng.standard_normal((s_dim, dim)).astype(np.float32) * 0.2
    sw2 = rng.standard_normal((dim, s_dim)).astype(np.float32) * 0.2
    sw3 = rng.standard_normal((s_dim, dim)).astype(np.float32) * 0.2
    sgate = rng.standard_normal(dim).astype(np.float32) * 0.5

    out_routed = shared_routed_moe_forward(x, router_w, w1, w2, w3, top_k=2)
    out_ungated = shared_routed_moe_forward(x, router_w, w1, w2, w3, top_k=2, shared_w1=sw1, shared_w2=sw2, shared_w3=sw3)
    out_gated = shared_routed_moe_forward(
        x, router_w, w1, w2, w3, top_k=2, shared_w1=sw1, shared_w2=sw2, shared_w3=sw3, shared_gate_weight=sgate
    )

    shared_delta = out_ungated - out_routed
    gate_val = 1.0 / (1.0 + np.exp(-float(np.dot(sgate, x))))
    np.testing.assert_allclose(out_gated, out_routed + gate_val * shared_delta, atol=1e-5)


def test_llama_cpu_forward_with_hyper_connections_and_shared_gate():
    rng = np.random.default_rng(42)
    header = (16, 32, 2, 4, 2, -64, 32)
    form = {
        "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 16, "shared_dim": 16, "shared_gate": True},
        "gated_residual": {"streams": 4, "rank": 8, "hyper_connections": True},
    }
    blob = _build_checkpoint(header, form, rng)
    model = Llama(blob, _build_tokenizer(64), dtype="float32", **form)

    assert model.rms_att_weight is None
    assert model.rms_ffn_weight is None
    assert model.rms_final_weight is None
    assert model.hc_attn_norm is not None
    assert model.output_hc_norm is not None
    assert model.moe_shared_gate is not None

    hidden0 = model.forward(3, 0, need_logits=False, return_hidden=True)
    logits0 = model.forward(3, 0, need_logits=True)
    assert hidden0.shape == (16,)
    assert logits0.shape == (64,)
    assert np.all(np.isfinite(hidden0))
    assert np.all(np.isfinite(logits0))
    # Logits must equal wcls @ output_hc_collapsed_hidden
    np.testing.assert_allclose(logits0, model.wcls @ hidden0, atol=1e-5)

    # Multi-step KV cache forward
    logits1 = model.forward(7, 1, need_logits=True)
    assert logits1.shape == (64,)
    assert np.all(np.isfinite(logits1))


def test_qwen35_hybrid_cpu_forward_with_hyper_connections_and_shared_gate():
    rng = np.random.default_rng(123)
    header = (16, 32, 4, 4, 2, -64, 32)
    form = {
        "arch": "qwen35",
        "head_dim": 4,
        "linear": {"every": 4, "key_heads": 2, "value_heads": 4, "key_dim": 4, "value_dim": 4, "conv": 2},
        "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 16, "shared_dim": 16, "shared_gate": True},
        "gated_residual": {"streams": 4, "rank": 8, "hyper_connections": True},
    }
    blob = _build_checkpoint(header, form, rng)
    model = Llama(blob, _build_tokenizer(64), dtype="float32", **form)

    logits0 = model.forward(1, 0, need_logits=True)
    logits1 = model.forward(5, 1, need_logits=True)
    assert logits0.shape == (64,)
    assert logits1.shape == (64,)
    assert np.all(np.isfinite(logits0))
    assert np.all(np.isfinite(logits1))
