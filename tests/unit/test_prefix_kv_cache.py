"""T910.3.1 & T910.3.2: unit tests for multi-turn prefix KV reuse, truncate(pos),
non-rewindable layer safety fallback, and versioned KV snapshot serialization."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from engine.kv_cache import (
    KVCache,
    KvSnapshotMismatchError,
    can_reuse_prefix,
    compute_prefix_hash,
    deserialize_kv_snapshot,
    longest_common_prefix,
    non_rewindable_reason,
    parse_kv_snapshot_header,
)
from llm import Llama


def _make_model(seq_len: int = 128, n_layers: int = 2, dim: int = 32, n_heads: int = 4, n_kv_heads: int = 2) -> Llama:
    config, weights = synthetic_weights(
        dim=dim,
        hidden_dim=dim * 2,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=320,
        seq_len=seq_len,
    )
    checkpoint = pack_checkpoint(config, weights)
    tokenizer = pack_tokenizer(tiny_vocab(config["vocab_size"]))
    return Llama(checkpoint, tokenizer)


def test_longest_common_prefix_and_kv_cache_truncate() -> None:
    assert longest_common_prefix([1, 2, 3, 4], [1, 2, 3, 5]) == 3
    assert longest_common_prefix([1, 2, 3, 4], [1, 2, 3, 4], max_reuse=3) == 3
    assert longest_common_prefix([], [1, 2]) == 0
    assert longest_common_prefix([9, 8], [1, 2]) == 0

    for mode in ("fp32", "fp16", "q8_0"):
        cache = KVCache(n_layers=2, n_kv_heads=2, head_size=32, seq_len=32, mode=mode)
        rng = np.random.default_rng(7)
        for pos in range(6):
            for layer in range(2):
                cache.write(layer, pos, rng.standard_normal((2, 32), dtype=np.float32), rng.standard_normal((2, 32), dtype=np.float32))
        cache.truncate(3)
        for layer in range(2):
            k_kept, v_kept = cache.read(layer, 0, 3)
            k_tail, v_tail = cache.read(layer, 3, 6)
            assert np.any(k_kept != 0.0)
            assert np.any(v_kept != 0.0)
            assert np.all(k_tail == 0.0)
            assert np.all(v_tail == 0.0)


def test_multiturn_and_edited_resend_match_full_prefill() -> None:
    """T910.3.1: multi-turn continuation and edited-message resend produce exact same output as full prefill."""
    model_cached = _make_model(seq_len=128)
    model_fresh = _make_model(seq_len=128)

    turn1 = [5, 7, 9, 11, 13, 15, 17, 19]
    out1_cached = "".join(model_cached.generate(turn1, steps=20, seed=42, temperature=0.0, echo=False))
    out1_fresh = "".join(model_fresh.generate(turn1, steps=20, seed=42, temperature=0.0, echo=False, prefix_cache=False))
    assert out1_cached == out1_fresh
    assert model_cached.stats["prefix_reused_tokens"] == 0

    # Turn 2: extend turn1 (multi-turn conversation sharing BOS + turn1)
    turn2 = [*turn1, 21, 23, 25, 27]
    calls_cached = 0
    orig_forward = model_cached.forward

    def counting_forward(*args, **kwargs):
        nonlocal calls_cached
        calls_cached += 1
        return orig_forward(*args, **kwargs)

    model_cached.forward = counting_forward
    out2_cached = "".join(model_cached.generate(turn2, steps=24, seed=42, temperature=0.0, echo=True))
    out2_fresh = "".join(model_fresh.generate(turn2, steps=24, seed=42, temperature=0.0, echo=True, prefix_cache=False))
    assert out2_cached == out2_fresh
    # BOS + 8 tokens of turn1 = 9 positions reused from turn1 KV cache
    assert model_cached.stats["prefix_reused_tokens"] == 1 + len(turn1)
    # Only the remaining 4 suffix prompt tokens + decode steps should invoke forward()
    assert calls_cached < 24 - len(turn1)

    # Turn 3: edited resend — diverge mid-way through turn1 (keep first 4 tokens, edit from index 4)
    edited = [5, 7, 9, 11, 30, 31, 32]
    calls_cached = 0
    out3_cached = "".join(model_cached.generate(edited, steps=20, seed=99, temperature=0.0, echo=False))
    out3_fresh = "".join(model_fresh.generate(edited, steps=20, seed=99, temperature=0.0, echo=False, prefix_cache=False))
    assert out3_cached == out3_fresh
    # BOS + first 4 matching tokens = 5 reused; stale positions >= 5 were truncated before prefill
    assert model_cached.stats["prefix_reused_tokens"] == 5
    assert calls_cached < 20 - 4


def test_non_rewindable_layers_auto_fallback_to_full_prefill() -> None:
    """T910.3.2: stateful (Delta Rule / short conv) and sliding-window models automatically fall back to full prefill."""
    # Case 1: Stateful layer (e.g., linear_attention / Delta Rule)
    m_stateful = _make_model(seq_len=64)
    m_stateful.stateful = "linear_attention"
    assert not can_reuse_prefix(m_stateful)
    assert non_rewindable_reason(m_stateful) == "stateful_layer:linear_attention"

    prompt_a = [5, 7, 9, 11, 13]
    prompt_b = [5, 7, 9, 11, 13, 15, 17]
    list(m_stateful.generate(prompt_a, steps=14, seed=7, temperature=0.0, echo=False))
    assert m_stateful._kv_tokens == []

    forward_calls = 0
    orig_fwd = m_stateful.forward

    def count_fwd(*args, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        return orig_fwd(*args, **kwargs)

    m_stateful.forward = count_fwd
    out_b = "".join(m_stateful.generate(prompt_b, steps=14, seed=7, temperature=0.0, echo=False))
    assert m_stateful.stats["prefix_reused_tokens"] == 0
    assert forward_calls >= len(prompt_b)  # full prefill executed

    # Verify output matches clean reference
    m_ref = _make_model(seq_len=64)
    out_ref = "".join(m_ref.generate(prompt_b, steps=14, seed=7, temperature=0.0, echo=False, prefix_cache=False))
    assert out_b == out_ref

    # Case 2: Sliding window layer (window > 0)
    m_window = _make_model(seq_len=64)
    m_window.layers = tuple({**facts, "window": 16} if i == 0 else facts for i, facts in enumerate(m_window.layers))
    assert not can_reuse_prefix(m_window)
    assert non_rewindable_reason(m_window) == "sliding_window_layer"
    list(m_window.generate(prompt_a, steps=14, seed=7, temperature=0.0, echo=False))
    list(m_window.generate(prompt_b, steps=14, seed=7, temperature=0.0, echo=False))
    assert m_window.stats["prefix_reused_tokens"] == 0

    # Case 3: Non-attention layer kind (e.g., mamba / short_conv)
    m_conv = _make_model(seq_len=64)
    m_conv.layers = tuple({**facts, "kind": "short_conv"} if i == 0 else facts for i, facts in enumerate(m_conv.layers))
    assert not can_reuse_prefix(m_conv)
    assert non_rewindable_reason(m_conv) == "non_attention_layer:short_conv"


@pytest.mark.parametrize("mode", ["fp32", "fp16", "q8_0"])
def test_kv_snapshot_roundtrip_and_version_validation(mode: str) -> None:
    """T910.2.1: KV snapshot serializes/deserializes cleanly and rejects version/hash mismatches."""
    model_src = _make_model(seq_len=128)
    model_dst = _make_model(seq_len=128)
    model_ref = _make_model(seq_len=128)

    system_prompt = [5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
    # Populate KV cache on source model for system_prompt
    list(model_src.generate(system_prompt, steps=len(system_prompt) + 2, seed=1, temperature=0.0, echo=False))
    prefix_len = 1 + len(system_prompt)  # BOS + system_prompt
    blob = model_src.export_kv_snapshot(
        model_version="v1.0.0",
        tokenizer_hash="tok_abc123",
        mode=mode,
        n_tokens=prefix_len,
    )
    header, _ = parse_kv_snapshot_header(blob)
    assert header["model_version"] == "v1.0.0"
    assert header["tokenizer_hash"] == "tok_abc123"
    assert header["n_tokens"] == prefix_len
    assert header["prefix_hash"] == compute_prefix_hash(model_src._kv_tokens[:prefix_len])

    # Version / tokenizer mismatch must be rejected
    with pytest.raises(KvSnapshotMismatchError):
        model_dst.load_kv_snapshot(blob, expected_model_version="v2.0.0", expected_tokenizer_hash="tok_abc123")
    with pytest.raises(KvSnapshotMismatchError):
        model_dst.load_kv_snapshot(blob, expected_model_version="v1.0.0", expected_tokenizer_hash="tok_new999")

    # Valid restore into fresh model_dst
    restored = model_dst.load_kv_snapshot(blob, expected_model_version="v1.0.0", expected_tokenizer_hash="tok_abc123")
    assert len(restored) == prefix_len

    # Continue with user turn appended to system_prompt
    full_prompt = [*system_prompt, 25, 27, 29]
    out_restored = "".join(model_dst.generate(full_prompt, steps=24, seed=42, temperature=0.0, echo=False))
    out_ref = "".join(model_ref.generate(full_prompt, steps=24, seed=42, temperature=0.0, echo=False, prefix_cache=False))
    assert model_dst.stats["prefix_reused_tokens"] == prefix_len
    if mode == "fp32":
        assert out_restored == out_ref
    else:
        # fp16 and q8_0 snapshot roundtrip preserves logits closely (check deserialized tensor accuracy)
        _, k_dec, v_dec = deserialize_kv_snapshot(blob)
        max_k_err = max(
            float(np.max(np.abs(k_dec[i] - model_src.key_cache[i, :, :prefix_len, :])))
            for i in range(len(k_dec))
        )
        max_v_err = max(
            float(np.max(np.abs(v_dec[i] - model_src.value_cache[i, :, :prefix_len, :])))
            for i in range(len(v_dec))
        )
        tol = 5e-3 if mode == "fp16" else 5e-2
        assert max_k_err < tol and max_v_err < tol
