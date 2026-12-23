"""Draft-free n-gram speculative decoding (`ngram-map-k` / `ngram-mod`) (T3178.1).

Mirrors llama.cpp's `--spec-type ngram-map-k,ngram-mod` with configurable
`n_match`, `n_min`, and `n_max` (default `4`, `4`, `16`), requiring zero extra
draft-model weights (`+0 B`) while accelerating repetitive workloads such as
summarization, tool-calling, and code editing.

Verification is mathematically exact:
- Greedy (`temperature <= 0`): bit-for-bit identical token stream to target-alone
  autoregressive decoding.
- Stochastic (`temperature > 0`): exact speculative rejection sampling for a
  deterministic point-mass draft proposal `q(x) = 1[x == d_next]`, preserving
  the exact target marginal distribution `p_t`.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from engine.kv_cache import can_reuse_prefix, truncate_kv_cache
from engine.speculative import LanguageModel

NgramSpecMode = Literal["ngram-mod", "ngram-map-k", "ngram-map-k,ngram-mod"]


def _softmax(logits: NDArray[Any], temperature: float) -> NDArray[Any]:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    ex = np.exp(scaled)
    return ex / np.sum(ex)


def _verify_batch(target: LanguageModel, tokens: Sequence[int], start_pos: int) -> tuple[list[NDArray[Any]], bool]:
    """Verify `[cur_token, *draft_tokens]` via `forward_many_logits` when available."""
    batch_fn: Callable[[Sequence[int], int], Sequence[NDArray[Any]]] | None = getattr(
        target, "forward_many_logits", None
    )
    if batch_fn is not None:
        return [np.asarray(row, dtype=np.float32) for row in batch_fn(tokens, start_pos)], True
    return [np.asarray(target.forward(int(tok), start_pos + i), dtype=np.float32) for i, tok in enumerate(tokens)], False


def _rewind_kv(target: LanguageModel, pos: int) -> None:
    """Rewind KV cache to `pos` on rejection or early stop."""
    direct_fn: Callable[[int], None] | None = getattr(target, "truncate_kv_cache", None)
    if direct_fn is not None:
        direct_fn(pos)
        return
    if can_reuse_prefix(target):
        truncate_kv_cache(target, pos)


@dataclass(frozen=True)
class NgramSpecConfig:
    """Configuration for draft-free n-gram speculative decoding."""

    mode: NgramSpecMode = "ngram-map-k,ngram-mod"
    n_match: int = 4
    n_min: int = 4
    n_max: int = 16
    max_map_entries: int = 16384

    def __post_init__(self) -> None:
        if self.mode not in ("ngram-mod", "ngram-map-k", "ngram-map-k,ngram-mod"):
            raise ValueError(f"Unsupported ngram spec mode: {self.mode!r}")
        if self.n_match < 1:
            raise ValueError(f"n_match must be >= 1, got {self.n_match}")
        if self.n_min < 1:
            raise ValueError(f"n_min must be >= 1, got {self.n_min}")
        if self.n_max < self.n_min:
            raise ValueError(f"n_max ({self.n_max}) must be >= n_min ({self.n_min})")
        if self.max_map_entries < 1:
            raise ValueError(f"max_map_entries must be >= 1, got {self.max_map_entries}")


@dataclass
class NgramSpeculativeStats:
    """Runtime telemetry for n-gram speculative decoding."""

    rounds: int = 0
    propose_hits: int = 0
    propose_misses: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    verify_batch_calls: int = 0
    verify_sequential_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.drafted) if self.drafted > 0 else 0.0

    @property
    def tokens_per_round(self) -> float:
        return (self.emitted / self.rounds) if self.rounds > 0 else 0.0


class NgramMapK:
    """Bounded O(1) hash-map n-gram proposer (`ngram-map-k`).

    Maps each `n_match`-token tuple seen in the prompt/output history to its most
    recently observed continuation (up to `n_max` tokens).
    """

    def __init__(self, n_match: int = 4, n_min: int = 4, n_max: int = 16, max_entries: int = 16384) -> None:
        if n_match < 1 or n_min < 1 or n_max < n_min or max_entries < 1:
            raise ValueError("Invalid NgramMapK parameters")
        self.n_match = int(n_match)
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.max_entries = int(max_entries)
        self._table: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._table)

    def clear(self) -> None:
        self._table.clear()

    def observe(self, tokens: Sequence[int], *, start_index: int = 0) -> None:
        """Index n-grams whose continuation starts at or after `start_index`."""
        total = len(tokens)
        if total <= self.n_match:
            return
        first_i = max(0, start_index - self.n_match - self.n_max)
        last_i = total - self.n_match - 1
        for i in range(first_i, last_i + 1):
            key = tuple(int(t) for t in tokens[i : i + self.n_match])
            cont_end = min(total, i + self.n_match + self.n_max)
            cont = tuple(int(t) for t in tokens[i + self.n_match : cont_end])
            if not cont:
                continue
            self._table[key] = cont
            self._table.move_to_end(key)
            if len(self._table) > self.max_entries:
                self._table.popitem(last=False)

    def propose(self, context: Sequence[int], max_draft: int) -> list[int]:
        """Return up to `min(max_draft, n_max)` drafted tokens if key matches."""
        if max_draft <= 0 or len(context) < self.n_match:
            return []
        key = tuple(int(t) for t in context[-self.n_match :])
        cont = self._table.get(key)
        if cont is None:
            return []
        limit = min(max_draft, self.n_max)
        req_min = min(self.n_min, limit)
        if len(cont) < req_min:
            return []
        return list(cont[:limit])


class NgramModProposer:
    """Zero-memory reverse-scan suffix matcher (`ngram-mod`).

    Searches backwards in `context` for the most recent occurrence of the trailing
    `n_match` tokens and returns the subsequent tokens up to `n_max`.
    """

    def __init__(self, n_match: int = 4, n_min: int = 4, n_max: int = 16) -> None:
        if n_match < 1 or n_min < 1 or n_max < n_min:
            raise ValueError("Invalid NgramModProposer parameters")
        self.n_match = int(n_match)
        self.n_min = int(n_min)
        self.n_max = int(n_max)

    def propose(self, context: Sequence[int], max_draft: int) -> list[int]:
        total = len(context)
        if max_draft <= 0 or total <= self.n_match:
            return []
        limit = min(max_draft, self.n_max)
        req_min = min(self.n_min, limit)
        needle = [int(t) for t in context[-self.n_match :]]
        max_start = total - self.n_match - req_min
        if max_start < 0:
            return []
        last_tok = needle[-1]
        for i in range(max_start, -1, -1):
            if int(context[i + self.n_match - 1]) != last_tok:
                continue
            matched = True
            for j in range(self.n_match - 1):
                if int(context[i + j]) != needle[j]:
                    matched = False
                    break
            if matched:
                cont_start = i + self.n_match
                cont_end = min(total - self.n_match, cont_start + limit)
                if cont_end - cont_start < req_min:
                    cont_end = min(total, cont_start + limit)
                if cont_end - cont_start >= req_min:
                    return [int(t) for t in context[cont_start:cont_end]]
        return []


class CombinedNgramProposer:
    """Combines `ngram-map-k` (O(1) hash map) and `ngram-mod` (reverse suffix scan)."""

    def __init__(self, config: NgramSpecConfig = NgramSpecConfig()) -> None:
        self.config = config
        self.map_k: NgramMapK | None = (
            NgramMapK(
                n_match=config.n_match,
                n_min=config.n_min,
                n_max=config.n_max,
                max_entries=config.max_map_entries,
            )
            if "ngram-map-k" in config.mode
            else None
        )
        self.mod: NgramModProposer | None = (
            NgramModProposer(
                n_match=config.n_match,
                n_min=config.n_min,
                n_max=config.n_max,
            )
            if "ngram-mod" in config.mode
            else None
        )

    def observe(self, tokens: Sequence[int], *, start_index: int = 0) -> None:
        if self.map_k is not None:
            self.map_k.observe(tokens, start_index=start_index)

    def propose(self, context: Sequence[int], max_draft: int) -> list[int]:
        if self.map_k is not None:
            draft = self.map_k.propose(context, max_draft)
            if draft:
                return draft
        if self.mod is not None:
            return self.mod.propose(context, max_draft)
        return []


def _sample_residual_without(
    probs: NDArray[Any],
    excluded_token: int,
    rng: np.random.Generator,
) -> int:
    """Sample from `(p_t(x) - p_t(d)*1[x==d]) / (1 - p_t(d))` with safe fallback."""
    residual = np.array(probs, dtype=np.float64, copy=True)
    if 0 <= excluded_token < residual.shape[0]:
        residual[excluded_token] = 0.0
    total = float(np.sum(residual))
    if total <= 1e-12:
        return int(np.argmax(probs))
    residual /= total
    return int(cast(Any, rng.choice(residual.shape[0], p=residual)))


class NgramSpeculativeDecoder:
    """Draft-free n-gram speculative decoder with exact target verification."""

    def __init__(self, target: LanguageModel, config: NgramSpecConfig = NgramSpecConfig()) -> None:
        self.target = target
        self.config = config
        self.proposer = CombinedNgramProposer(config)
        self.stats = NgramSpeculativeStats()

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

        context: list[int] = [int(t) for t in prompt_tokens]
        self.proposer.observe(context, start_index=0)

        pos = 0
        for tok in context[:-1]:
            self.target.forward(tok, pos)
            pos += 1

        cur_token = context[-1]
        emitted: list[int] = []

        while len(emitted) < max_new_tokens:
            self.stats.rounds += 1
            remaining = max_new_tokens - len(emitted)
            max_draft = min(self.config.n_max, remaining)
            draft_tokens = self.proposer.propose(context, max_draft)

            if not draft_tokens:
                self.stats.propose_misses += 1
                t_logits = np.asarray(self.target.forward(cur_token, pos), dtype=np.float32)
                self.stats.verify_sequential_calls += 1
                if temperature <= 0.0:
                    nxt = int(np.argmax(t_logits))
                else:
                    p_t = _softmax(t_logits, temperature)
                    nxt = int(cast(Any, gen.choice(p_t.shape[0], p=p_t)))
                emitted.append(nxt)
                self.stats.emitted += 1
                prev_len = len(context)
                context.append(nxt)
                self.proposer.observe(context, start_index=prev_len)
                pos += 1
                cur_token = nxt
                if nxt in stops:
                    break
                continue

            self.stats.propose_hits += 1
            self.stats.drafted += len(draft_tokens)

            verify_inputs = [cur_token, *draft_tokens]
            target_logits_list, used_batch = _verify_batch(self.target, verify_inputs, pos)
            if used_batch:
                self.stats.verify_batch_calls += 1
            else:
                self.stats.verify_sequential_calls += len(verify_inputs)

            accepted_here = 0
            stopped = False
            rejected = False
            prev_len = len(context)

            for i, d_next in enumerate(draft_tokens):
                t_logits = target_logits_list[i]
                if temperature <= 0.0:
                    t_next = int(np.argmax(t_logits))
                    if t_next == d_next:
                        accepted_here += 1
                        emitted.append(d_next)
                        context.append(d_next)
                        self.stats.accepted += 1
                        self.stats.emitted += 1
                        if d_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                            break
                    else:
                        emitted.append(t_next)
                        context.append(t_next)
                        self.stats.emitted += 1
                        cur_token = t_next
                        rejected = True
                        if t_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                        break
                else:
                    p_t = _softmax(t_logits, temperature)
                    p_accept = float(p_t[d_next]) if 0 <= d_next < p_t.shape[0] else 0.0
                    if float(gen.random()) < p_accept:
                        accepted_here += 1
                        emitted.append(d_next)
                        context.append(d_next)
                        self.stats.accepted += 1
                        self.stats.emitted += 1
                        if d_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                            break
                    else:
                        corr = _sample_residual_without(p_t, d_next, gen)
                        emitted.append(corr)
                        context.append(corr)
                        self.stats.emitted += 1
                        cur_token = corr
                        rejected = True
                        if corr in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                        break

            if not stopped and not rejected:
                bonus_logits = target_logits_list[len(draft_tokens)]
                if temperature <= 0.0:
                    bonus = int(np.argmax(bonus_logits))
                else:
                    p_b = _softmax(bonus_logits, temperature)
                    bonus = int(cast(Any, gen.choice(p_b.shape[0], p=p_b)))
                emitted.append(bonus)
                context.append(bonus)
                self.stats.emitted += 1
                cur_token = bonus
                if bonus in stops:
                    stopped = True

            # Number of input tokens actually consumed by target in this round:
            # - If rejected after `accepted_here` drafts: cur_token + accepted_here drafts = accepted_here + 1.
            # - If stopped early after `accepted_here` drafts: accepted_here (when stopped on draft) or accepted_here + 1.
            if rejected:
                pos += accepted_here + 1
                _rewind_kv(self.target, pos)
            elif stopped:
                consumed = accepted_here if accepted_here > 0 and len(emitted) >= max_new_tokens else accepted_here + 1
                pos += consumed
                if consumed < len(verify_inputs):
                    _rewind_kv(self.target, pos)
            else:
                pos += len(verify_inputs)

            self.proposer.observe(context, start_index=prev_len)
            if stopped:
                break

        return emitted[:max_new_tokens]
