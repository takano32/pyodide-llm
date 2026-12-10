"""Speculative decoding (T100, T911.3): draft model proposes k tokens, target model verifies in batch.

Supports both exact greedy verification (bit-for-bit identical token sequence to running
the target model alone) and exact stochastic rejection sampling (Leviathan et al. 2023 /
Chen et al. 2023), using target.forward_many_logits(tokens, pos) when available and
rewinding KV caches cleanly via truncate_kv_cache() on rejection.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from engine.kv_cache import can_reuse_prefix, truncate_kv_cache


class LanguageModel(Protocol):
    def forward(self, token: int, pos: int) -> np.ndarray: ...


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    ex = np.exp(scaled)
    return ex / np.sum(ex)


def _verify_batch(target: LanguageModel, tokens: Sequence[int], start_pos: int) -> tuple[list[np.ndarray], bool]:
    """Verify `[cur_token, *draft_tokens]` via `forward_many_logits` when available.

    Returns `(logits_rows, used_batch_api)`.
    """
    batch_fn: Callable[[Sequence[int], int], Sequence[np.ndarray]] | None = getattr(
        target, "forward_many_logits", None
    )
    if batch_fn is not None:
        return [np.asarray(row, dtype=np.float32) for row in batch_fn(tokens, start_pos)], True
    return [np.asarray(target.forward(int(tok), start_pos + i), dtype=np.float32) for i, tok in enumerate(tokens)], False


def _rewind_if_supported(model: LanguageModel, pos: int) -> None:
    if can_reuse_prefix(model):
        truncate_kv_cache(model, pos)


@dataclass
class SpeculativeStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    verify_batch_calls: int = 0
    verify_sequential_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.drafted) if self.drafted > 0 else 0.0


@dataclass(frozen=True)
class SpeculativePairProfile:
    """Memory and speed profile of a browser-candidate draft/target pair (T880/T911.3.2)."""

    name: str
    draft_mb: float
    target_mb: float
    draft_to_target_speed: float

    @property
    def total_mb(self) -> float:
        return self.draft_mb + self.target_mb

    @property
    def memory_overhead_pct(self) -> float:
        return (self.draft_mb / self.target_mb) * 100.0 if self.target_mb > 0 else 0.0


SPECULATIVE_PAIR_PROFILES: tuple[SpeculativePairProfile, ...] = (
    SpeculativePairProfile("Qwen2.5 0.5B + 3B", draft_mb=530.0, target_mb=3338.0, draft_to_target_speed=5.0),
    SpeculativePairProfile("Qwen3 0.6B + 4B", draft_mb=640.0, target_mb=4291.0, draft_to_target_speed=5.5),
    SpeculativePairProfile("Llama 3.2 1B + 3B", draft_mb=1336.0, target_mb=3432.0, draft_to_target_speed=2.8),
)


def expected_tokens_per_round(alpha: float, k: int = 4) -> float:
    """Expected emitted tokens per speculative round under i.i.d. acceptance rate `alpha` (Leviathan et al. 2023)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if abs(1.0 - alpha) < 1e-9:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def estimate_batch_speculative_speedup(
    alpha: float,
    *,
    k: int = 4,
    draft_to_target_speed: float = 5.0,
    batch_verify_cost_ratio: float = 1.15,
) -> float:
    """Estimate effective tok/s speedup over target-alone decoding with `forward_many_logits(k+1)` batch verify.

    Round latency (in units of 1 target decode step) = `k / draft_to_target_speed + batch_verify_cost_ratio`.
    """
    if draft_to_target_speed <= 0.0 or batch_verify_cost_ratio <= 0.0:
        raise ValueError("speed and verify cost ratios must be positive")
    emitted = expected_tokens_per_round(alpha, k=k)
    round_cost = (k / draft_to_target_speed) + batch_verify_cost_ratio
    return emitted / round_cost


class SpeculativeDecoder:
    """Draft-and-verify speculative decoder for compatible-vocabulary models."""

    def __init__(self, draft: LanguageModel, target: LanguageModel, k: int = 4) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.draft = draft
        self.target = target
        self.k = int(k)
        self.stats = SpeculativeStats()

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        stop_tokens: Iterable[int] = (),
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if max_new_tokens <= 0:
            return []

        stops = {int(t) for t in stop_tokens}
        gen = rng if rng is not None else np.random.default_rng(0)

        # Prefill both models on prompt[:-1]; keep last prompt token as current input.
        pos = 0
        for tok in prompt_tokens[:-1]:
            self.draft.forward(int(tok), pos)
            self.target.forward(int(tok), pos)
            pos += 1

        cur_token = int(prompt_tokens[-1])
        emitted: list[int] = []

        while len(emitted) < max_new_tokens:
            self.stats.rounds += 1
            step_k = min(self.k, max_new_tokens - len(emitted))

            # 1. Draft proposes step_k tokens from cur_token at pos.
            draft_tokens: list[int] = []
            draft_probs: list[np.ndarray] = []
            d_tok = cur_token
            for i in range(step_k):
                d_logits = np.asarray(self.draft.forward(d_tok, pos + i), dtype=np.float32)
                if temperature <= 0.0:
                    nxt = int(np.argmax(d_logits))
                    draft_tokens.append(nxt)
                else:
                    p_d = _softmax(d_logits, temperature)
                    nxt = int(gen.choice(p_d.shape[0], p=p_d))
                    draft_tokens.append(nxt)
                    draft_probs.append(p_d)
                d_tok = nxt
                if nxt in stops:
                    break

            self.stats.drafted += len(draft_tokens)

            # 2. Target verifies [cur_token, *draft_tokens] in one batch -> len(draft_tokens) + 1 logit rows.
            verify_inputs = [cur_token, *draft_tokens]
            target_logits_list, used_batch = _verify_batch(self.target, verify_inputs, pos)
            if used_batch:
                self.stats.verify_batch_calls += 1
            else:
                self.stats.verify_sequential_calls += len(verify_inputs)

            # 3. Accept prefix + emit correction or bonus token.
            accepted_here = 0
            stopped = False
            for i, d_next in enumerate(draft_tokens):
                t_logits = target_logits_list[i]
                if temperature <= 0.0:
                    t_next = int(np.argmax(t_logits))
                    if t_next == d_next:
                        accepted_here += 1
                        emitted.append(d_next)
                        self.stats.accepted += 1
                        self.stats.emitted += 1
                        if d_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                            break
                    else:
                        emitted.append(t_next)
                        self.stats.emitted += 1
                        pos += accepted_here + 1
                        _rewind_if_supported(self.target, pos)
                        _rewind_if_supported(self.draft, pos)
                        cur_token = t_next
                        if t_next in stops:
                            stopped = True
                        break
                else:
                    p_t = _softmax(t_logits, temperature)
                    p_d = draft_probs[i]
                    ratio = float(p_t[d_next]) / max(float(p_d[d_next]), 1e-12)
                    if float(gen.random()) < min(1.0, ratio):
                        accepted_here += 1
                        emitted.append(d_next)
                        self.stats.accepted += 1
                        self.stats.emitted += 1
                        if d_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                            break
                    else:
                        residual = np.maximum(0.0, p_t - p_d)
                        r_sum = float(residual.sum())
                        dist = (residual / r_sum) if r_sum > 1e-12 else p_t
                        t_next = int(gen.choice(dist.shape[0], p=dist))
                        emitted.append(t_next)
                        self.stats.emitted += 1
                        pos += accepted_here + 1
                        _rewind_if_supported(self.target, pos)
                        _rewind_if_supported(self.draft, pos)
                        cur_token = t_next
                        if t_next in stops:
                            stopped = True
                        break
            else:
                # All draft tokens accepted: emit bonus token from target_logits_list[len(draft_tokens)]
                if not stopped and len(emitted) < max_new_tokens:
                    bonus_logits = target_logits_list[len(draft_tokens)]
                    if temperature <= 0.0:
                        bonus = int(np.argmax(bonus_logits))
                    else:
                        p_b = _softmax(bonus_logits, temperature)
                        bonus = int(gen.choice(p_b.shape[0], p=p_b))
                    emitted.append(bonus)
                    self.stats.emitted += 1
                    # Advance draft on the last accepted draft token so KV stays aligned
                    self.draft.forward(draft_tokens[-1], pos + len(draft_tokens))
                    pos += len(draft_tokens) + 1
                    cur_token = bonus
                    if bonus in stops:
                        stopped = True

            if stopped:
                break

        return emitted
