"""Unit tests for T3178.1 draft-free n-gram speculative decoding (`ngram-map-k` / `ngram-mod`)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from engine.ngram_speculative import (
    CombinedNgramProposer,
    NgramMapK,
    NgramModProposer,
    NgramSpecConfig,
    NgramSpeculativeDecoder,
)


class _DeterministicTargetModel:
    """Deterministic toy target model with KV-cache state and batch verify support."""

    def __init__(self, vocab_size: int, script: Sequence[int], *, support_batch: bool = True) -> None:
        self.vocab_size = vocab_size
        self._script = list(script)
        self._support_batch = support_batch
        self.kv_tokens: list[int] = []
        self.rewind_calls: list[int] = []
        self.batch_calls = 0

    def _logits_for(self, token: int, pos: int) -> np.ndarray:
        logits = np.full(self.vocab_size, -5.0, dtype=np.float32)
        if pos < len(self._script):
            nxt = self._script[pos]
        else:
            nxt = (token * 7 + pos * 3 + 1) % self.vocab_size
        logits[nxt] = 10.0
        logits[(nxt + 1) % self.vocab_size] = 8.0
        return logits

    def forward(self, token: int, pos: int) -> np.ndarray:
        if pos == len(self.kv_tokens):
            self.kv_tokens.append(int(token))
        elif pos < len(self.kv_tokens):
            self.kv_tokens[pos] = int(token)
        else:
            raise AssertionError(f"Non-contiguous forward pos={pos}, kv_len={len(self.kv_tokens)}")
        return self._logits_for(int(token), pos)

    def forward_many_logits(self, tokens: Sequence[int], start_pos: int) -> list[np.ndarray]:
        if not self._support_batch:
            raise AttributeError("batch disabled")
        self.batch_calls += 1
        return [self.forward(int(tok), start_pos + i) for i, tok in enumerate(tokens)]

    def truncate_kv_cache(self, pos: int) -> None:
        self.rewind_calls.append(pos)
        del self.kv_tokens[pos:]


def _run_autoregressive_greedy(
    model: _DeterministicTargetModel,
    prompt: Sequence[int],
    max_new_tokens: int,
    stop_tokens: set[int] | None = None,
) -> list[int]:
    stops = stop_tokens or set()
    pos = 0
    for tok in prompt[:-1]:
        model.forward(int(tok), pos)
        pos += 1
    cur = int(prompt[-1])
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model.forward(cur, pos)
        nxt = int(np.argmax(logits))
        out.append(nxt)
        pos += 1
        cur = nxt
        if nxt in stops:
            break
    return out


def test_config_validation() -> None:
    cfg = NgramSpecConfig()
    assert cfg.mode == "ngram-map-k,ngram-mod"
    assert (cfg.n_match, cfg.n_min, cfg.n_max) == (4, 4, 16)

    with pytest.raises(ValueError):
        NgramSpecConfig(n_match=0)
    with pytest.raises(ValueError):
        NgramSpecConfig(n_min=8, n_max=4)
    with pytest.raises(ValueError):
        NgramSpecConfig(max_map_entries=0)


def test_ngram_map_k_propose_and_lru_bound() -> None:
    prompt = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4]
    proposer = NgramMapK(n_match=4, n_min=4, n_max=8, max_entries=32)
    proposer.observe(prompt)
    draft = proposer.propose(prompt, max_draft=8)
    assert draft == [10, 11, 12, 13, 14, 15, 1, 2]

    bounded = NgramMapK(n_match=4, n_min=4, n_max=8, max_entries=4)
    bounded.observe(prompt)
    assert len(bounded) == 4


def test_ngram_mod_reverse_scan_picks_most_recent() -> None:
    proposer = NgramModProposer(n_match=4, n_min=4, n_max=6)
    ctx = [1, 2, 3, 4, 20, 21, 22, 23, 99, 1, 2, 3, 4, 30, 31, 32, 33, 34, 88, 1, 2, 3, 4]
    draft = proposer.propose(ctx, max_draft=6)
    assert draft == [30, 31, 32, 33, 34, 88]


@pytest.mark.parametrize("mode", ["ngram-map-k", "ngram-mod", "ngram-map-k,ngram-mod"])
def test_greedy_exact_parity_with_repetitive_summary_workload(mode: str) -> None:
    clause = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    prompt = [1, 2, 3, *clause, 4, 5, 6, 10, 11, 12, 13]
    script = [0] * (len(prompt) - 1) + [14, 15, 16, 17, 18, 19, 20, 21, 40, 41, 42, 10, 11, 12, 13, 14, 15, 16, 17, 50]

    ref_model = _DeterministicTargetModel(64, script)
    ref_out = _run_autoregressive_greedy(ref_model, prompt, max_new_tokens=20)

    spec_model = _DeterministicTargetModel(64, script)
    cfg = NgramSpecConfig(mode=mode, n_match=4, n_min=4, n_max=16)  # type: ignore[arg-type]
    dec = NgramSpeculativeDecoder(spec_model, cfg)
    spec_out = dec.generate(prompt, max_new_tokens=20, temperature=0.0)

    assert spec_out == ref_out
    assert dec.stats.propose_hits >= 1
    assert dec.stats.accepted >= 8
    assert dec.stats.verify_batch_calls >= 1
    assert dec.stats.tokens_per_round > 1.5
    assert spec_model.kv_tokens == ref_model.kv_tokens


def test_greedy_parity_with_partial_rejection_and_stop_token() -> None:
    prompt = [5, 6, 7, 8, 20, 21, 22, 23, 24, 25, 5, 6, 7, 8]
    script = [0] * (len(prompt) - 1) + [20, 21, 29, 30, 31]

    ref_model = _DeterministicTargetModel(64, script)
    ref_out = _run_autoregressive_greedy(ref_model, prompt, max_new_tokens=10, stop_tokens={29})

    spec_model = _DeterministicTargetModel(64, script)
    dec = NgramSpeculativeDecoder(spec_model, NgramSpecConfig(n_match=4, n_min=4, n_max=8))
    spec_out = dec.generate(prompt, max_new_tokens=10, temperature=0.0, stop_tokens={29})

    assert spec_out == ref_out == [20, 21, 29]
    assert dec.stats.accepted == 2
    assert spec_model.kv_tokens == ref_model.kv_tokens


def test_stochastic_verification_preserves_valid_tokens_and_stats() -> None:
    prompt = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4]
    script = [0] * (len(prompt) - 1) + [10, 11, 12, 13, 14, 15, 16, 17]
    spec_model = _DeterministicTargetModel(32, script)
    dec = NgramSpeculativeDecoder(spec_model, NgramSpecConfig(n_match=4, n_min=4, n_max=8))
    out = dec.generate(prompt, max_new_tokens=8, temperature=0.8, rng=np.random.default_rng(42))
    assert len(out) == 8
    assert all(0 <= t < 32 for t in out)
    assert dec.stats.emitted == 8


def test_combined_proposer_falls_back_to_mod_when_map_misses() -> None:
    cfg = NgramSpecConfig(mode="ngram-map-k,ngram-mod", n_match=4, n_min=4, n_max=8, max_map_entries=2)
    proposer = CombinedNgramProposer(cfg)
    ctx = [1, 2, 3, 4, 50, 51, 52, 53, 60, 61, 62, 63, 70, 71, 72, 73, 1, 2, 3, 4]
    proposer.observe(ctx)
    assert proposer.map_k is not None
    assert proposer.map_k.propose(ctx, 8) == []
    assert proposer.propose(ctx, 8) == [50, 51, 52, 53, 60, 61, 62, 63]
