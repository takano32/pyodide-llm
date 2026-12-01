"""Speculative decoding (T100): draft model proposes k tokens, target model verifies in batch.

Supports both exact greedy verification (bit-for-bit identical token sequence to running
the target model alone) and exact stochastic rejection sampling (Leviathan et al. 2023 /
Chen et al. 2023), using target.forward_many_logits(tokens, pos) when available.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class LanguageModel(Protocol):
    def forward(self, token: int, pos: int) -> np.ndarray: ...


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    ex = np.exp(scaled)
    return ex / np.sum(ex)


def _verify_batch(target: LanguageModel, tokens: Sequence[int], start_pos: int) -> list[np.ndarray]:
    batch_fn: Callable[[Sequence[int], int], Sequence[np.ndarray]] | None = getattr(
        target, "forward_many_logits", None
    )
    if batch_fn is not None:
        return [np.asarray(row, dtype=np.float32) for row in batch_fn(tokens, start_pos)]
    return [np.asarray(target.forward(int(tok), start_pos + i), dtype=np.float32) for i, tok in enumerate(tokens)]


@dataclass
class SpeculativeStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.drafted) if self.drafted > 0 else 0.0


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

        stops = set(int(t) for t in stop_tokens)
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

            # 2. Target verifies [cur_token, *draft_tokens] in one batch -> step_k + 1 logit rows.
            verify_inputs = [cur_token, *draft_tokens]
            target_logits_list = _verify_batch(self.target, verify_inputs, pos)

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
                        cur_token = t_next
                        # Sync draft KV on the accepted prefix (already processed) + rejected step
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
                        cur_token = t_next
                        if t_next in stops:
                            stopped = True
                        break
            else:
                # All step_k draft tokens accepted: emit bonus token from target_logits_list[step_k]
                if not stopped and len(emitted) < max_new_tokens:
                    bonus_logits = target_logits_list[step_k]
                    if temperature <= 0.0:
                        bonus = int(np.argmax(bonus_logits))
                    else:
                        p_b = _softmax(bonus_logits, temperature)
                        bonus = int(gen.choice(p_b.shape[0], p=p_b))
                    emitted.append(bonus)
                    self.stats.emitted += 1
                    # Advance draft on the last accepted draft token so KV stays aligned
                    self.draft.forward(draft_tokens[-1], pos + step_k)
                    pos += step_k + 1
                    cur_token = bonus
                    if bonus in stops:
                        stopped = True

            if stopped:
                break

        return emitted
