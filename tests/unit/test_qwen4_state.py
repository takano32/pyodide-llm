"""T3014 unit tests for Qwen4 state management, metadata-sparse GGUF inference, and sparse_attn compatibility."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from convert.conversion import Conversion
from convert.families import resolve_gguf_arch
from convert.families.qwen4 import qwen4_gguf_config
from engine.kv_snapshot import can_reuse_prefix, non_rewindable_reason, truncate_kv_cache
from engine.model import Llama
from engine.sparse_attn import aggregate_key_blocks, select_sparse_blocks, sparse_attention

from tests.unit.test_qwen4_e2e import _build_full_qwen4_gguf


def _load_full_qwen4_model(*, seed: int = 42) -> tuple[Llama, dict[str, Any]]:
    blob, meta = _build_full_qwen4_gguf(seed=seed)
    conv = Conversion.from_gguf(blob, dtype="float32", max_seq_len=32)
    conv.feed(blob[conv.stream.position :])
    conv.finish()
    ckpt = bytes(conv.stream.out)
    tok_bytes = bytes(conv.tokenizer)
    llama_opts = {k: v for k, v in conv.options.items() if k not in ("dtype", "chat_template", "chat_format")}
    model = Llama(ckpt, tok_bytes, **llama_opts)
    return model, meta


def test_qwen4_snapshot_restore_bit_exact_with_ple_and_sparse_attn():
    """Bit-exact snapshot_state() -> step -> restore_state() -> re-step parity (max logit drift == 0.0)."""
    model, _meta = _load_full_qwen4_model(seed=42)
    assert model.ple_conv_state is not None
    assert model.indexer_k_cache is not None

    # Prefill 3 tokens so delta_state, conv_state, ple_conv_state, indexer_k_cache, and _forward_tokens are all non-trivial
    for pos, tok in enumerate((1, 2, 3)):
        model.forward(tok, pos)
    assert model._forward_tokens == [1, 2, 3]
    assert np.any(model.ple_conv_state != 0.0)
    assert np.any(model.indexer_k_cache[:, :3] != 0.0)

    snap = model.snapshot_state()
    assert snap["ple_conv_state"] is not None
    assert snap["indexer_k_cache"] is not None
    assert snap["forward_tokens"] == [1, 2, 3]

    # Reference branch A: step tokens (4, 5, 6)
    ref_logits = [model.forward(tok, 3 + i).copy() for i, tok in enumerate((4, 5, 6))]
    assert model._forward_tokens == [1, 2, 3, 4, 5, 6]

    # Restore and take a diverging branch B: step tokens (7, 8, 9, 10)
    assert model.restore_state(snap) == 3
    assert model._forward_tokens == [1, 2, 3]
    for i, tok in enumerate((7, 8, 9, 10)):
        model.forward(tok, 3 + i)
    assert model._forward_tokens == [1, 2, 3, 7, 8, 9, 10]

    # Restore again from the same snapshot and re-run branch A -> bit-exact 0.0 drift
    assert model.restore_state(snap) == 3
    assert model._forward_tokens == [1, 2, 3]
    re_logits = [model.forward(tok, 3 + i).copy() for i, tok in enumerate((4, 5, 6))]
    for step_idx, (ref, got) in enumerate(zip(ref_logits, re_logits, strict=True)):
        max_drift = float(np.max(np.abs(ref - got)))
        assert max_drift == 0.0, f"step {step_idx} logit drift {max_drift} != 0.0"

    # Guard mismatched ple_conv_state / indexer_k_cache shapes in restore_state
    bad_ple = {**snap, "ple_conv_state": np.zeros((1, 1, 1), dtype=np.float32)}
    with pytest.raises(ValueError, match="ple_conv_state"):
        model.restore_state(bad_ple)
    bad_idx = {**snap, "indexer_k_cache": np.zeros((1, 1, 1), dtype=np.float32)}
    with pytest.raises(ValueError, match="indexer_k_cache"):
        model.restore_state(bad_idx)


def test_non_rewindable_reason_for_ple_conv_state():
    """non_rewindable_reason() returns a clear non-None reason when ple_conv_state is present."""
    # Even without linear/conv stateful layers, ple_conv_state makes a model non-rewindable
    stub = SimpleNamespace(
        external_forward=None,
        stateful=None,
        ple_conv_state=np.zeros((1, 3, 16), dtype=np.float32),
        local=None,
        layers=[{"kind": "attention", "window": 0}],
        key_cache=np.zeros((1, 1, 8, 4), dtype=np.float32),
        value_cache=np.zeros((1, 1, 8, 4), dtype=np.float32),
    )
    reason = non_rewindable_reason(stub)
    assert reason is not None
    assert "ple_conv_state" in reason
    assert can_reuse_prefix(stub) is False

    # Removing ple_conv_state makes the same attention-only stub rewindable
    stub.ple_conv_state = None
    assert non_rewindable_reason(stub) is None
    assert can_reuse_prefix(stub) is True


def test_reset_state_and_truncate_kv_zero_qwen4_states():
    """reset_state() / truncate_kv(0) zeroes ple_conv_state, indexer_k_cache, and clears _forward_tokens;
    truncate_kv(pos) zeroes indexer_k_cache[:, pos:] and truncates _forward_tokens to [:pos]."""
    model, _meta = _load_full_qwen4_model(seed=13)
    for pos, tok in enumerate((1, 2, 3, 4)):
        model.forward(tok, pos)
    model._kv_tokens = [1, 2, 3, 4]

    assert model._forward_tokens == [1, 2, 3, 4]
    assert np.any(model.ple_conv_state != 0.0)
    assert np.any(model.indexer_k_cache[:, :4] != 0.0)

    # Partial truncation to pos=2 zeroes indexer_k_cache[:, 2:] and truncates _forward_tokens to [:2]
    prefix_k_before = model.indexer_k_cache[:, :2].copy()
    assert model.truncate_kv(2) == 2
    assert model._forward_tokens == [1, 2]
    assert np.array_equal(model.indexer_k_cache[:, :2], prefix_k_before)
    assert np.all(model.indexer_k_cache[:, 2:] == 0.0)

    # Full reset_state() / truncate_kv(0) zeroes ple_conv_state, indexer_k_cache, recurrent states, and _forward_tokens
    model.reset_state()
    assert model._forward_tokens == []
    assert model._kv_tokens == []
    assert np.all(model.ple_conv_state == 0.0)
    assert np.all(model.indexer_k_cache == 0.0)
    for name in model.states:
        assert np.all(getattr(model, name) == 0.0)
    assert model.state_at == 0

    # Also verify truncate_kv_cache directly on a stub
    stub = SimpleNamespace(
        external_forward=None,
        key_cache=np.ones((1, 1, 8, 4), dtype=np.float32),
        value_cache=np.ones((1, 1, 8, 4), dtype=np.float32),
        indexer_k_cache=np.ones((1, 8, 4), dtype=np.float32),
        ple_conv_state=np.ones((1, 3, 8), dtype=np.float32),
        states=(),
        _kv_tokens=[10, 11, 12, 13],
        _forward_tokens=[10, 11, 12, 13],
    )
    assert truncate_kv_cache(stub, 0) == 0
    assert stub._forward_tokens == []
    assert np.all(stub.indexer_k_cache == 0.0)
    assert np.all(stub.ple_conv_state == 0.0)


def test_metadata_sparse_qwen4_gguf_config_infers_sparse_attn_and_hc():
    """qwen4_gguf_config infers sparse_attn (weights=True) and hyper_connections from tensor shapes without metadata."""
    base_meta: dict[str, Any] = {
        "embedding_length": 64,
        "feed_forward_length": 128,
        "block_count": 4,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 16,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "context_length": 128,
        "rope.freq_base": 10000.0,
        "rope.dimension_count": 8,
        "full_attention_interval": 4,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 8,
        "ssm.group_count": 2,
        "ssm.time_step_rank": 4,
        "ssm.inner_size": 32,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": 32,
        "expert_shared_feed_forward_length": 32,
    }

    def key(name: str, default: Any = None) -> Any:
        return base_meta.get(name, default)

    # No hyper_connection.* or attention.indexer.* or sparse_attn.* metadata keys at all;
    # only blk.0.hc_attn_norm.weight + blk.0.hc_attn_up.weight (no output_hc_norm.weight)
    # and blk.3.indexer.q_proj.weight + blk.3.indexer.k_proj.weight.
    tensors = {
        "blk.0.hc_attn_norm.weight": {"shape": (256,)},  # 4 streams * hidden_size 64
        "blk.0.hc_attn_up.weight": {"shape": (256, 32)},  # rank 32
        "blk.3.indexer.q_proj.weight": {"shape": (48, 64)},  # 3 index_heads * index_dim 16
        "blk.3.indexer.k_proj.weight": {"shape": (16, 64)},  # index_dim 16
    }

    cfg = qwen4_gguf_config(key, tensors)
    assert cfg["gated_residual"] == {"streams": 4, "rank": 32, "hyper_connections": True}
    assert cfg["sparse_attn"] == {
        "index_heads": 3,
        "index_dim": 16,
        "block_size": 4,
        "top_blocks": 2048,
        "weights": True,
    }

    # Verify GGUF_ARCH_ALIASES resolves "qwen4" -> "qwen4exp"
    assert resolve_gguf_arch("qwen4") == "qwen4exp"
    assert resolve_gguf_arch("qwen4_moe") == "qwen4exp"


def test_sparse_attention_score_softcap_and_attn_sinks():
    """sparse_attention() matches dense attention when score_softcap and/or attn_sinks are enabled."""
    rng = np.random.default_rng(123)
    n_heads, n_kv_heads, head_size, seq_len = 8, 2, 16, 20
    kv_mul = n_heads // n_kv_heads
    pos = 15
    q = rng.standard_normal((n_heads, head_size)).astype(np.float32)
    keys = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
    values = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
    k_idx = rng.standard_normal((seq_len, 8)).astype(np.float32)
    q_idx = rng.standard_normal((2, 8)).astype(np.float32)
    sinks = rng.standard_normal((n_heads,)).astype(np.float32) * 0.5
    cap = 10.0

    k_blocks = aggregate_key_blocks(k_idx, pos, block_size=4)
    selected = select_sparse_blocks(q_idx, k_blocks, top_blocks=16)

    # Dense reference with both score_softcap and attn_sinks
    k_d = keys[:, : pos + 1, :]
    v_d = values[:, : pos + 1, :]
    att = (q.reshape(n_kv_heads, kv_mul, head_size) @ k_d.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(head_size))
    att = (np.float32(cap) * np.tanh(att / np.float32(cap))).astype(np.float32)
    sinks_g = sinks.reshape(n_kv_heads, kv_mul, 1)
    max_score = np.maximum(att.max(axis=-1, keepdims=True), sinks_g)
    att = np.exp(att - max_score)
    att /= att.sum(axis=-1, keepdims=True) + np.exp(sinks_g - max_score)
    dense_out = (att @ v_d).reshape(n_heads * head_size).astype(np.float32)

    sparse_out = sparse_attention(
        q,
        keys,
        values,
        selected,
        pos,
        block_size=4,
        score_softcap=cap,
        attn_sinks=sinks,
    )
    np.testing.assert_allclose(sparse_out, dense_out, atol=1e-5, rtol=1e-5)

    # Validation guards
    with pytest.raises(ValueError, match="score_softcap"):
        sparse_attention(q, keys, values, selected, pos, block_size=4, score_softcap=-1.0)
    with pytest.raises(ValueError, match="attn_sinks"):
        sparse_attention(q, keys, values, selected, pos, block_size=4, attn_sinks=np.zeros((n_heads - 1,), dtype=np.float32))


def test_sliding_window_layer_still_populates_indexer_k_cache():
    """On a sliding-window layer with sparse_attn weights, indexer_k_cache stays populated for pos >= window."""
    model, _meta = _load_full_qwen4_model(seed=77)
    # Mark the attending layer (layer 3) as a sliding-window layer with window=2
    att_layer = next(f for f in model.layers if f["kind"] == "attention")
    att_layer["window"] = 2

    for pos, tok in enumerate((1, 2, 3, 4, 5)):
        logits = model.forward(tok, pos)
        assert np.all(np.isfinite(logits))

    # Even for pos >= window (positions 2, 3, 4), indexer_k_cache[0, pos] must be populated (non-zero)
    for pos in range(5):
        assert np.any(model.indexer_k_cache[0, pos] != 0.0), f"indexer_k_cache unpopulated at pos={pos}"
