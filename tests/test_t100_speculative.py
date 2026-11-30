"""Tests for T100 speculative decoding (greedy exact match & rejection sampling invariance)."""

from __future__ import annotations

import numpy as np

from engine.speculative import SpeculativeDecoder


class _ToyLM:
    """Deterministic position-dependent toy LM with optional batched verification."""

    def __init__(self, table: np.ndarray, batched: bool = True) -> None:
        self.table = np.asarray(table, dtype=np.float32)  # (max_pos, vocab)
        self.batched = batched
        self.batch_calls = 0

    def forward(self, token: int, pos: int) -> np.ndarray:
        row = self.table[pos % self.table.shape[0]].copy()
        row[(token + pos) % row.shape[0]] += 0.25
        return row

    def forward_many_logits(self, tokens, pos: int):
        if not self.batched:
            raise AssertionError("should not call batch")
        self.batch_calls += 1
        return [self.forward(int(t), pos + i) for i, t in enumerate(tokens)]


def _greedy_reference(model: _ToyLM, prompt: list[int], steps: int, stops: set[int]) -> list[int]:
    pos = 0
    for tok in prompt[:-1]:
        model.forward(tok, pos)
        pos += 1
    cur = prompt[-1]
    out: list[int] = []
    for _ in range(steps):
        nxt = int(np.argmax(model.forward(cur, pos)))
        out.append(nxt)
        if nxt in stops:
            break
        cur = nxt
        pos += 1
    return out


def test_greedy_exact_match_across_agreement_levels() -> None:
    rng = np.random.default_rng(100)
    target_table = rng.normal(0.0, 2.0, (64, 16)).astype(np.float32)
    # 1) Identical draft (100% acceptance + bonus token every round)
    # 2) Noisy draft (partial acceptance)
    # 3) Negated draft (0% acceptance)
    for noise_mode, draft_table in [
        ("identical", target_table.copy()),
        ("noisy", target_table + rng.normal(0.0, 1.5, target_table.shape).astype(np.float32)),
        ("opposite", -target_table),
    ]:
        target = _ToyLM(target_table, batched=True)
        draft = _ToyLM(draft_table, batched=True)
        dec = SpeculativeDecoder(draft, target, k=4)
        got = dec.generate([1, 3, 5], max_new_tokens=20, temperature=0.0, stop_tokens={15})
        want = _greedy_reference(_ToyLM(target_table), [1, 3, 5], 20, {15})
        assert got == want, f"mismatch for {noise_mode}: {got} != {want}"
        assert target.batch_calls > 0
        if noise_mode == "identical":
            assert dec.stats.acceptance_rate == 1.0
        elif noise_mode == "opposite":
            assert dec.stats.acceptance_rate < 0.25


def test_stochastic_rejection_sampling_matches_target_distribution() -> None:
    # Single-step distribution check: P(emitted = v) must equal softmax(target_logits)[v]
    target_logits = np.array([1.2, -0.3, 0.5, 2.0], dtype=np.float32)
    draft_logits = np.array([0.1, 1.5, -0.2, 0.4], dtype=np.float32)

    class _ConstLM:
        def __init__(self, logits: np.ndarray) -> None:
            self.logits = logits

        def forward(self, token: int, pos: int) -> np.ndarray:
            return self.logits

    rng = np.random.default_rng(42)
    counts = np.zeros(4, dtype=np.float64)
    n_trials = 4000
    dec = SpeculativeDecoder(_ConstLM(draft_logits), _ConstLM(target_logits), k=1)
    for _ in range(n_trials):
        tok = dec.generate([0], max_new_tokens=1, temperature=1.0, rng=rng)[0]
        counts[tok] += 1.0
    empirical = counts / n_trials
    ex = np.exp(target_logits - np.max(target_logits))
    expected = ex / np.sum(ex)
    np.testing.assert_allclose(empirical, expected, atol=0.025)
