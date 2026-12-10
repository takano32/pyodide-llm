"""T911.3.1 & T911.3.2: pytest verification for Llama.forward_many_logits(),
SpeculativeDecoder(k=4) batch verification parity on real Llama models, and
acceptance-rate (alpha = 0.50 / 0.70 / 0.85) throughput & memory evaluation."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from engine.speculative import (
    SPECULATIVE_PAIR_PROFILES,
    SpeculativeDecoder,
    estimate_batch_speculative_speedup,
)
from llm import Llama


def _make_llama(seed_offset: int = 0, n_layers: int = 2, seq_len: int = 128) -> Llama:
    config, weights = synthetic_weights(
        dim=32,
        hidden_dim=64,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=320,
        seq_len=seq_len,
    )
    if seed_offset != 0:
        rng = np.random.default_rng(seed_offset)
        weights = {k: (v + rng.normal(0.0, 0.01, size=v.shape).astype(v.dtype)) for k, v in weights.items()}
    return Llama(pack_checkpoint(config, weights), pack_tokenizer(tiny_vocab(config["vocab_size"])))


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_llama_forward_many_logits_matches_sequential(batch_size: int) -> None:
    """T911.2.1 & T911.2.2: Llama.forward_many_logits matches sequential forward() across batch 1, 4, 16."""
    m_batch = _make_llama()
    m_seq = _make_llama()
    tokens = [1] + [5 + (i % 30) for i in range(batch_size)]

    batch_logits = m_batch.forward_many_logits(tokens, 0)
    assert batch_logits.shape == (len(tokens), m_batch.vocab_size)
    for i, tok in enumerate(tokens):
        seq_logits = np.asarray(m_seq.forward(tok, i), dtype=np.float32)
        assert np.allclose(batch_logits[i], seq_logits, atol=1e-6, rtol=1e-6)


def test_speculative_k4_batch_verify_exact_match_on_llama() -> None:
    """T911.3.1: SpeculativeDecoder(k=4) uses forward_many_logits() and matches target-alone greedy output exactly."""
    # Identical draft/target (alpha=1.0) and perturbed draft (partial acceptance + KV rewind)
    for perturb in (0, 123):
        draft = _make_llama(seed_offset=perturb)
        target = _make_llama(seed_offset=0)
        ref = _make_llama(seed_offset=0)

        prompt = [1, 5, 7, 9, 11, 13]
        max_new = 16

        dec = SpeculativeDecoder(draft, target, k=4)
        spec_tokens = dec.generate(prompt, max_new_tokens=max_new, temperature=0.0)

        # Standalone target greedy reference
        pos = 0
        for tok in prompt[:-1]:
            ref.forward(tok, pos)
            pos += 1
        cur = prompt[-1]
        ref_tokens: list[int] = []
        for _ in range(max_new):
            logits = np.asarray(ref.forward(cur, pos), dtype=np.float32)
            nxt = int(np.argmax(logits))
            ref_tokens.append(nxt)
            cur = nxt
            pos += 1

        assert spec_tokens == ref_tokens
        assert dec.stats.verify_batch_calls == dec.stats.rounds
        assert dec.stats.verify_sequential_calls == 0
        if perturb == 0:
            assert dec.stats.acceptance_rate == 1.0


def test_speculative_alpha_and_pair_evaluation() -> None:
    """T911.3.2: verify effective tok/s speedup across alpha = 0.50 / 0.70 / 0.85 and draft/target pairs."""
    alphas = (0.50, 0.70, 0.85)
    for pair in SPECULATIVE_PAIR_PROFILES:
        speedups = [
            estimate_batch_speculative_speedup(alpha, k=4, draft_to_target_speed=pair.draft_to_target_speed)
            for alpha in alphas
        ]
        # Monotonically increasing with acceptance rate alpha
        assert speedups[0] < speedups[1] < speedups[2]
        # Memory overhead matches T880/T911 browser footprint analysis (> 14% overhead, > 3.8 GB total)
        assert pair.total_mb > 3800.0
        assert pair.memory_overhead_pct > 14.0
        # At alpha=0.50 even with batch verification, speedup is near/below 1.0x
        assert speedups[0] < 1.1
        # At alpha=0.85 batch verification achieves clear speedup (> 1.4x)
        assert speedups[2] > 1.4
