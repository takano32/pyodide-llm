"""Speculative decoding (T100, T911.3): draft model proposes k tokens, target model verifies in batch.

Supports both exact greedy verification (bit-for-bit identical token sequence to running
the target model alone) and exact stochastic rejection sampling (Leviathan et al. 2023 /
Chen et al. 2023), using target.forward_many_logits(tokens, pos) when available and
rewinding KV caches cleanly via truncate_kv_cache() on rejection.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from engine.kv_cache import can_reuse_prefix, truncate_kv_cache


class LanguageModel(Protocol):
    def forward(self, token: int, pos: int) -> NDArray[Any]: ...


def _softmax(logits: NDArray[Any], temperature: float) -> NDArray[Any]:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    ex = np.exp(scaled)
    return ex / np.sum(ex)


def _verify_batch(target: LanguageModel, tokens: Sequence[int], start_pos: int) -> tuple[list[NDArray[Any]], bool]:
    """Verify `[cur_token, *draft_tokens]` via `forward_many_logits` when available.

    Returns `(logits_rows, used_batch_api)`.
    """
    batch_fn: Callable[[Sequence[int], int], Sequence[NDArray[Any]]] | None = getattr(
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
            draft_probs: list[NDArray[Any]] = []
            d_tok = cur_token
            for i in range(step_k):
                d_logits = np.asarray(self.draft.forward(d_tok, pos + i), dtype=np.float32)
                if temperature <= 0.0:
                    nxt = int(np.argmax(d_logits))
                    draft_tokens.append(nxt)
                else:
                    p_d = _softmax(d_logits, temperature)
                    nxt = int(cast(Any, gen.choice(p_d.shape[0], p=p_d)))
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
                        t_next = int(cast(Any, gen.choice(dist.shape[0], p=dist)))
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
                        bonus = int(cast(Any, gen.choice(p_b.shape[0], p=p_b)))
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


# ---------------------------------------------------------------------------
# T3138.3.3: Self-speculative decoding (EAGLE / Medusa multi-head + tree/chain)
# ---------------------------------------------------------------------------


def _log_softmax(logits: NDArray[Any]) -> NDArray[Any]:
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = arr - np.max(arr)
    return shifted - np.log(np.sum(np.exp(shifted)))


@dataclass(frozen=True)
class DraftTreeNode:
    """One node in a speculative draft tree (node 0 is root ``cur_token``)."""

    token: int
    parent: int | None
    depth: int
    score: float = 0.0


class DraftTree:
    """Candidate token tree (or chain) rooted at ``cur_token`` for tree/chain verification."""

    def __init__(self, root_token: int) -> None:
        self.nodes: list[DraftTreeNode] = [DraftTreeNode(token=int(root_token), parent=None, depth=0, score=0.0)]

    def add_child(self, parent_idx: int, token: int, score: float = 0.0) -> int:
        if not (0 <= parent_idx < len(self.nodes)):
            raise IndexError(f"parent_idx {parent_idx} out of range [0, {len(self.nodes)})")
        parent = self.nodes[parent_idx]
        idx = len(self.nodes)
        self.nodes.append(
            DraftTreeNode(token=int(token), parent=parent_idx, depth=parent.depth + 1, score=float(score))
        )
        return idx

    @classmethod
    def from_chain(cls, root_token: int, draft_tokens: Sequence[int]) -> DraftTree:
        tree = cls(root_token)
        parent = 0
        for tok in draft_tokens:
            parent = tree.add_child(parent, int(tok), score=0.0)
        return tree

    @classmethod
    def from_head_candidates(
        cls,
        root_token: int,
        head_candidates: Sequence[Sequence[tuple[int, float]]],
        *,
        max_nodes: int = 32,
    ) -> DraftTree:
        """Build a score-pruned Medusa/EAGLE draft tree from per-depth ``(token, log_prob)`` lists."""
        if max_nodes < 2:
            raise ValueError(f"max_nodes must be >= 2, got {max_nodes}")
        tree = cls(root_token)
        frontier: list[tuple[int, float]] = [(0, 0.0)]
        for level in head_candidates:
            if not level or len(tree.nodes) >= max_nodes:
                break
            expanded: list[tuple[float, int, int]] = []
            for parent_idx, parent_score in frontier:
                for tok, score in level:
                    expanded.append((parent_score + float(score), parent_idx, int(tok)))
            expanded.sort(key=lambda item: item[0], reverse=True)
            next_frontier: list[tuple[int, float]] = []
            for cum_score, parent_idx, tok in expanded:
                if len(tree.nodes) >= max_nodes:
                    break
                child_idx = tree.add_child(parent_idx, tok, score=cum_score)
                next_frontier.append((child_idx, cum_score))
            frontier = next_frontier
        return tree

    def paths(self) -> list[list[int]]:
        """Return all root-to-leaf node index paths (each starts with 0)."""
        has_child = {node.parent for node in self.nodes if node.parent is not None}
        leaves = [i for i in range(len(self.nodes)) if i not in has_child]
        result: list[list[int]] = []
        for leaf in leaves:
            path: list[int] = []
            cur: int | None = leaf
            while cur is not None:
                path.append(cur)
                cur = self.nodes[cur].parent
            path.reverse()
            result.append(path)
        return result

    def draft_tokens_for_path(self, path: Sequence[int]) -> list[int]:
        return [self.nodes[idx].token for idx in path[1:]]

    @property
    def num_draft_nodes(self) -> int:
        return max(0, len(self.nodes) - 1)


class MedusaDraftHead:
    """Medusa-style parallel multi-head self-speculative drafter projecting hidden states to K future tokens."""

    def __init__(self, heads: Sequence[NDArray[Any] | Callable[[NDArray[Any]], NDArray[Any]]]) -> None:
        if not heads:
            raise ValueError("MedusaDraftHead requires at least 1 draft head")
        self.heads = list(heads)

    @property
    def num_heads(self) -> int:
        return len(self.heads)

    def _head_logits(self, head: NDArray[Any] | Callable[[NDArray[Any]], NDArray[Any]], hidden: NDArray[Any]) -> NDArray[Any]:
        if callable(head):
            return np.asarray(head(hidden), dtype=np.float32).reshape(-1)
        return (np.asarray(head, dtype=np.float32) @ hidden).astype(np.float32, copy=False)

    def propose(self, hidden_state: NDArray[Any], *, top_k: int = 1) -> list[list[tuple[int, float]]]:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        h = np.asarray(hidden_state, dtype=np.float32).reshape(-1)
        out: list[list[tuple[int, float]]] = []
        for head in self.heads:
            logits = self._head_logits(head, h)
            logp = _log_softmax(logits)
            k = min(int(top_k), int(logp.size))
            order = np.argsort(-logp, kind="stable")[:k]
            out.append([(int(tok), float(logp[int(tok)])) for tok in order])
        return out

    def propose_tree(
        self,
        root_token: int,
        hidden_state: NDArray[Any],
        *,
        top_k: int = 2,
        max_nodes: int = 16,
    ) -> DraftTree:
        return DraftTree.from_head_candidates(
            root_token,
            self.propose(hidden_state, top_k=top_k),
            max_nodes=max_nodes,
        )


class EagleDraftHead:
    """EAGLE-style autoregressive feature+token draft head operating on target hidden states."""

    def __init__(
        self,
        fc_weight: NDArray[Any],
        lm_head: NDArray[Any],
        embed_table: NDArray[Any],
        *,
        default_depth: int = 4,
    ) -> None:
        if default_depth < 1:
            raise ValueError(f"default_depth must be >= 1, got {default_depth}")
        self.fc_weight = np.asarray(fc_weight, dtype=np.float32)
        self.lm_head = np.asarray(lm_head, dtype=np.float32)
        self.embed_table = np.asarray(embed_table, dtype=np.float32)
        self.default_depth = int(default_depth)

    def step(self, hidden_state: NDArray[Any], token_id: int) -> tuple[NDArray[Any], NDArray[Any]]:
        h = np.asarray(hidden_state, dtype=np.float32).reshape(-1)
        emb = self.embed_table[int(token_id)].reshape(-1)
        fused = np.concatenate([h, emb], axis=0)
        next_h = np.tanh(self.fc_weight @ fused).astype(np.float32)
        logits = (self.lm_head @ next_h).astype(np.float32)
        return next_h, logits

    def propose_chain(self, hidden_state: NDArray[Any], cur_token: int, *, depth: int | None = None) -> list[int]:
        steps = self.default_depth if depth is None else int(depth)
        h = np.asarray(hidden_state, dtype=np.float32).reshape(-1)
        tok = int(cur_token)
        draft: list[int] = []
        for _ in range(steps):
            h, logits = self.step(h, tok)
            tok = int(np.argmax(logits))
            draft.append(tok)
        return draft

    def propose_tree(
        self,
        root_token: int,
        hidden_state: NDArray[Any],
        *,
        depth: int | None = None,
        branch_factor: int = 2,
        max_nodes: int = 16,
    ) -> DraftTree:
        steps = self.default_depth if depth is None else int(depth)
        tree = DraftTree(root_token)
        frontier: list[tuple[int, NDArray[Any], int, float]] = [
            (0, np.asarray(hidden_state, dtype=np.float32).reshape(-1), int(root_token), 0.0)
        ]
        for _ in range(steps):
            if len(tree.nodes) >= max_nodes or not frontier:
                break
            candidates: list[tuple[float, int, NDArray[Any], int]] = []
            for parent_idx, h_state, tok, parent_score in frontier:
                next_h, logits = self.step(h_state, tok)
                logp = _log_softmax(logits)
                k = min(int(branch_factor), int(logp.size))
                order = np.argsort(-logp, kind="stable")[:k]
                candidates.extend(
                    (parent_score + float(logp[int(child_tok)]), parent_idx, next_h, int(child_tok))
                    for child_tok in order
                )
            candidates.sort(key=lambda item: item[0], reverse=True)
            next_frontier: list[tuple[int, NDArray[Any], int, float]] = []
            for cum_score, parent_idx, next_h, child_tok in candidates:
                if len(tree.nodes) >= max_nodes:
                    break
                child_idx = tree.add_child(parent_idx, child_tok, score=cum_score)
                next_frontier.append((child_idx, next_h, child_tok, cum_score))
            frontier = next_frontier
        return tree


@dataclass(frozen=True)
class TreeVerifyResult:
    """Outcome of verifying a draft chain or draft tree against the target model."""

    accepted_tokens: list[int]
    bonus_token: int
    accepted_path_indices: list[int]
    drafted_count: int
    accepted_count: int
    nodes_verified: int


@dataclass
class SelfSpeculativeStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    tree_nodes_verified: int = 0
    verify_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.drafted) if self.drafted > 0 else 0.0

    @property
    def mean_accepted_length(self) -> float:
        return (self.accepted / self.rounds) if self.rounds > 0 else 0.0


def verify_draft_chain(
    target: LanguageModel,
    cur_token: int,
    draft_tokens: Sequence[int],
    start_pos: int,
) -> TreeVerifyResult:
    """Verify a linear chain of draft tokens greedily against ``target``, rewinding KV on mismatch."""
    verify_inputs = [int(cur_token), *(int(t) for t in draft_tokens)]
    logits_rows, _ = _verify_batch(target, verify_inputs, start_pos)
    accepted: list[int] = []
    path_indices: list[int] = [0]
    bonus: int | None = None
    for i, d_tok in enumerate(draft_tokens):
        t_next = int(np.argmax(logits_rows[i]))
        if t_next == int(d_tok):
            accepted.append(t_next)
            path_indices.append(i + 1)
        else:
            bonus = t_next
            _rewind_if_supported(target, start_pos + len(accepted) + 1)
            break
    if bonus is None:
        bonus = int(np.argmax(logits_rows[len(draft_tokens)]))
    return TreeVerifyResult(
        accepted_tokens=accepted,
        bonus_token=bonus,
        accepted_path_indices=path_indices,
        drafted_count=len(draft_tokens),
        accepted_count=len(accepted),
        nodes_verified=len(draft_tokens),
    )


def verify_draft_tree(
    target: LanguageModel,
    tree: DraftTree,
    start_pos: int,
) -> TreeVerifyResult:
    """Verify a ``DraftTree`` greedily against ``target``, selecting the longest accepted branch."""
    paths = tree.paths()
    if not paths or (len(paths) == 1 and len(paths[0]) == 1):
        logits = np.asarray(target.forward(tree.nodes[0].token, start_pos), dtype=np.float32)
        return TreeVerifyResult(
            accepted_tokens=[],
            bonus_token=int(np.argmax(logits)),
            accepted_path_indices=[0],
            drafted_count=0,
            accepted_count=0,
            nodes_verified=0,
        )

    best_accepted: list[int] = []
    best_bonus: int = 0
    best_path: list[int] = [0]
    best_score: float = -float("inf")
    verified_nodes: set[int] = set()

    for path in paths:
        draft_toks = tree.draft_tokens_for_path(path)
        _rewind_if_supported(target, start_pos)
        verify_inputs = [tree.nodes[0].token, *draft_toks]
        logits_rows, _ = _verify_batch(target, verify_inputs, start_pos)
        verified_nodes.update(path[1:])
        acc: list[int] = []
        acc_path: list[int] = [0]
        bonus: int | None = None
        for i, d_tok in enumerate(draft_toks):
            t_next = int(np.argmax(logits_rows[i]))
            if t_next == d_tok:
                acc.append(t_next)
                acc_path.append(path[i + 1])
            else:
                bonus = t_next
                break
        if bonus is None:
            bonus = int(np.argmax(logits_rows[len(draft_toks)]))
        leaf_score = tree.nodes[acc_path[-1]].score
        if (len(acc) > len(best_accepted)) or (len(acc) == len(best_accepted) and leaf_score > best_score):
            best_accepted = acc
            best_bonus = bonus
            best_path = acc_path
            best_score = leaf_score

    # Replay the winning accepted prefix so target KV cache is aligned at start_pos + len(best_accepted) + 1.
    _rewind_if_supported(target, start_pos)
    replay_inputs = [tree.nodes[0].token, *best_accepted]
    _verify_batch(target, replay_inputs, start_pos)

    return TreeVerifyResult(
        accepted_tokens=best_accepted,
        bonus_token=best_bonus,
        accepted_path_indices=best_path,
        drafted_count=tree.num_draft_nodes,
        accepted_count=len(best_accepted),
        nodes_verified=len(verified_nodes),
    )


class SelfSpeculativeDecoder:
    """Single-model EAGLE/Medusa self-speculative decoder with chain and tree verification."""

    def __init__(
        self,
        target: LanguageModel,
        draft_head: MedusaDraftHead | EagleDraftHead,
        *,
        mode: Literal["chain", "tree"] = "tree",
        top_k: int = 2,
        max_tree_nodes: int = 16,
        draft_depth: int | None = None,
    ) -> None:
        if mode not in ("chain", "tree"):
            raise ValueError(f"mode must be 'chain' or 'tree', got {mode!r}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.target = target
        self.draft_head = draft_head
        self.mode: Literal["chain", "tree"] = mode
        self.top_k = int(top_k)
        self.max_tree_nodes = int(max_tree_nodes)
        self.draft_depth = draft_depth
        self.stats = SelfSpeculativeStats()

    def _target_hidden(self, token: int, pos: int) -> NDArray[Any]:
        hidden_fn: Any = getattr(self.target, "hidden_state", None)
        if callable(hidden_fn):
            return np.asarray(hidden_fn(int(token), pos), dtype=np.float32).reshape(-1)
        try:
            forward_fn: Any = self.target.forward
            out = forward_fn(int(token), pos, return_hidden=True)
            _rewind_if_supported(self.target, pos)
            return np.asarray(out, dtype=np.float32).reshape(-1)
        except TypeError:
            logits = np.asarray(self.target.forward(int(token), pos), dtype=np.float32).reshape(-1)
            _rewind_if_supported(self.target, pos)
            return logits

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        *,
        stop_tokens: Iterable[int] = (),
    ) -> list[int]:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if max_new_tokens <= 0:
            return []

        stops = {int(t) for t in stop_tokens}
        pos = 0
        for tok in prompt_tokens[:-1]:
            self.target.forward(int(tok), pos)
            pos += 1

        cur_token = int(prompt_tokens[-1])
        emitted: list[int] = []

        while len(emitted) < max_new_tokens:
            self.stats.rounds += 1
            remaining = max_new_tokens - len(emitted)
            hidden = self._target_hidden(cur_token, pos)

            if self.mode == "chain":
                if isinstance(self.draft_head, MedusaDraftHead):
                    per_head = self.draft_head.propose(hidden, top_k=1)
                    chain = [cands[0][0] for cands in per_head[:remaining]]
                else:
                    depth = min(remaining, self.draft_depth or self.draft_head.default_depth)
                    chain = self.draft_head.propose_chain(hidden, cur_token, depth=depth)
                res = verify_draft_chain(self.target, cur_token, chain, pos)
            else:
                if isinstance(self.draft_head, MedusaDraftHead):
                    per_head = self.draft_head.propose(hidden, top_k=self.top_k)[:remaining]
                    tree = DraftTree.from_head_candidates(cur_token, per_head, max_nodes=self.max_tree_nodes)
                else:
                    depth = min(remaining, self.draft_depth or self.draft_head.default_depth)
                    tree = self.draft_head.propose_tree(
                        cur_token,
                        hidden,
                        depth=depth,
                        branch_factor=self.top_k,
                        max_nodes=self.max_tree_nodes,
                    )
                res = verify_draft_tree(self.target, tree, pos)

            self.stats.verify_calls += 1
            self.stats.drafted += res.drafted_count
            self.stats.accepted += res.accepted_count
            self.stats.tree_nodes_verified += res.nodes_verified

            stopped = False
            for tok in res.accepted_tokens:
                emitted.append(tok)
                self.stats.emitted += 1
                if tok in stops or len(emitted) >= max_new_tokens:
                    stopped = True
                    break
            if not stopped and len(emitted) < max_new_tokens:
                emitted.append(res.bonus_token)
                self.stats.emitted += 1
                if res.bonus_token in stops or len(emitted) >= max_new_tokens:
                    stopped = True
            pos += res.accepted_count + 1
            cur_token = res.bonus_token
            if stopped:
                break

        return emitted


# ---------------------------------------------------------------------------
# T3160.2.3: Draftless multi-token self-speculative benchmark & BW evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BandwidthModelConfig:
    """Memory-traffic parameters for comparing self-speculative vs AR decoding."""

    model_weight_bytes: int
    draft_head_bytes: int = 0
    kv_bytes_per_token: int = 0
    prompt_len: int = 0
    batch_verify_read_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.model_weight_bytes <= 0:
            raise ValueError(f"model_weight_bytes must be > 0, got {self.model_weight_bytes}")
        if self.draft_head_bytes < 0:
            raise ValueError(f"draft_head_bytes must be >= 0, got {self.draft_head_bytes}")
        if self.kv_bytes_per_token < 0:
            raise ValueError(f"kv_bytes_per_token must be >= 0, got {self.kv_bytes_per_token}")
        if self.prompt_len < 0:
            raise ValueError(f"prompt_len must be >= 0, got {self.prompt_len}")
        if self.batch_verify_read_factor <= 0.0:
            raise ValueError(f"batch_verify_read_factor must be > 0, got {self.batch_verify_read_factor}")


@dataclass(frozen=True)
class BandwidthEfficiencyMetrics:
    """Theoretical and measured memory-bandwidth amplification vs 1-tok/pass baseline."""

    baseline_passes: int
    speculative_rounds: int
    baseline_bytes_read: float
    speculative_bytes_read: float
    measured_bw_amplification: float
    theoretical_tokens_per_round: float
    theoretical_bw_amplification: float
    bytes_per_emitted_token_baseline: float
    bytes_per_emitted_token_speculative: float
    weight_bytes_saved_ratio: float


@dataclass(frozen=True)
class SelfSpeculativeBenchmarkResult:
    """Result of one deterministic draftless self-speculative benchmark run."""

    label: str
    mode: Literal["chain", "tree"]
    draft_width: int
    prompt_tokens: tuple[int, ...]
    emitted_tokens: tuple[int, ...]
    baseline_tokens: tuple[int, ...]
    greedy_exact_match: bool
    rounds: int
    drafted: int
    accepted: int
    emitted: int
    tree_nodes_verified: int
    verify_calls: int
    acceptance_rate: float
    mean_accepted_tokens_per_step: float
    mean_emitted_tokens_per_round: float
    tokens_per_verify_pass: float
    baseline_ms: float
    speculative_ms: float
    speedup_wall_clock: float
    bandwidth: BandwidthEfficiencyMetrics


def evaluate_self_speculative_bandwidth(
    *,
    emitted_tokens: int,
    rounds: int,
    acceptance_rate: float,
    draft_width: int,
    config: BandwidthModelConfig,
) -> BandwidthEfficiencyMetrics:
    """Compute theoretical and measured memory-bandwidth amplification vs AR 1-tok/pass."""
    if emitted_tokens < 0:
        raise ValueError(f"emitted_tokens must be >= 0, got {emitted_tokens}")
    if rounds < 0:
        raise ValueError(f"rounds must be >= 0, got {rounds}")
    if draft_width < 1:
        raise ValueError(f"draft_width must be >= 1, got {draft_width}")
    clamped_alpha = min(1.0, max(0.0, float(acceptance_rate)))

    theo_tok_per_round = expected_tokens_per_round(clamped_alpha, k=draft_width)
    weight_bytes = float(config.model_weight_bytes)
    head_bytes = float(config.draft_head_bytes)
    kv_per_tok = float(config.kv_bytes_per_token)
    prompt_len = float(config.prompt_len)
    verify_read_factor = float(config.batch_verify_read_factor)

    avg_ctx_len = prompt_len + (max(0, emitted_tokens - 1) * 0.5)
    baseline_bytes_per_step = weight_bytes + avg_ctx_len * kv_per_tok
    spec_bytes_per_round = verify_read_factor * weight_bytes + head_bytes + avg_ctx_len * kv_per_tok

    baseline_bytes_total = float(emitted_tokens) * baseline_bytes_per_step
    spec_bytes_total = float(rounds) * spec_bytes_per_round

    measured_amp = (baseline_bytes_total / spec_bytes_total) if spec_bytes_total > 0.0 else 0.0
    theoretical_amp = (theo_tok_per_round * baseline_bytes_per_step) / spec_bytes_per_round
    bpt_base = (baseline_bytes_total / emitted_tokens) if emitted_tokens > 0 else 0.0
    bpt_spec = (spec_bytes_total / emitted_tokens) if emitted_tokens > 0 else 0.0
    saved_ratio = (1.0 - (spec_bytes_total / baseline_bytes_total)) if baseline_bytes_total > 0.0 else 0.0

    return BandwidthEfficiencyMetrics(
        baseline_passes=int(emitted_tokens),
        speculative_rounds=int(rounds),
        baseline_bytes_read=baseline_bytes_total,
        speculative_bytes_read=spec_bytes_total,
        measured_bw_amplification=measured_amp,
        theoretical_tokens_per_round=theo_tok_per_round,
        theoretical_bw_amplification=theoretical_amp,
        bytes_per_emitted_token_baseline=bpt_base,
        bytes_per_emitted_token_speculative=bpt_spec,
        weight_bytes_saved_ratio=saved_ratio,
    )


def run_autoregressive_greedy(
    target: LanguageModel,
    prompt_tokens: Sequence[int],
    max_new_tokens: int,
    *,
    stop_tokens: Iterable[int] = (),
) -> tuple[list[int], float]:
    """Run 1-token-per-pass greedy decoding on ``target`` and return ``(tokens, elapsed_ms)``."""
    if not prompt_tokens:
        raise ValueError("prompt_tokens must be non-empty")
    if max_new_tokens <= 0:
        return [], 0.0

    stops = {int(t) for t in stop_tokens}
    t0 = time.perf_counter()
    pos = 0
    for tok in prompt_tokens[:-1]:
        target.forward(int(tok), pos)
        pos += 1
    cur = int(prompt_tokens[-1])
    emitted: list[int] = []
    for _ in range(max_new_tokens):
        logits = np.asarray(target.forward(cur, pos), dtype=np.float32)
        nxt = int(np.argmax(logits))
        emitted.append(nxt)
        cur = nxt
        pos += 1
        if nxt in stops:
            break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return emitted, elapsed_ms


def _infer_draft_width(
    draft_head: MedusaDraftHead | EagleDraftHead,
    draft_depth: int | None,
) -> int:
    if isinstance(draft_head, MedusaDraftHead):
        return max(1, draft_head.num_heads)
    if draft_depth is not None:
        return max(1, int(draft_depth))
    return max(1, draft_head.default_depth)


def benchmark_self_speculative(
    target_factory: Callable[[], LanguageModel],
    draft_head: MedusaDraftHead | EagleDraftHead,
    prompt_tokens: Sequence[int],
    max_new_tokens: int,
    *,
    bandwidth_config: BandwidthModelConfig | None = None,
    mode: Literal["chain", "tree"] = "tree",
    top_k: int = 2,
    max_tree_nodes: int = 16,
    draft_depth: int | None = None,
    stop_tokens: Iterable[int] = (),
    label: str = "self-speculative",
) -> SelfSpeculativeBenchmarkResult:
    """Benchmark draftless self-speculative decoding against an AR greedy baseline."""
    stops = tuple(int(t) for t in stop_tokens)
    prompt_tuple = tuple(int(t) for t in prompt_tokens)
    base_tokens, base_ms = run_autoregressive_greedy(
        target_factory(),
        prompt_tuple,
        max_new_tokens,
        stop_tokens=stops,
    )

    decoder = SelfSpeculativeDecoder(
        target_factory(),
        draft_head,
        mode=mode,
        top_k=top_k,
        max_tree_nodes=max_tree_nodes,
        draft_depth=draft_depth,
    )
    t0 = time.perf_counter()
    spec_tokens = decoder.generate(prompt_tuple, max_new_tokens, stop_tokens=stops)
    spec_ms = (time.perf_counter() - t0) * 1000.0

    stats = decoder.stats
    width = _infer_draft_width(draft_head, draft_depth)
    bw_cfg = (
        bandwidth_config
        if bandwidth_config is not None
        else BandwidthModelConfig(model_weight_bytes=1, prompt_len=len(prompt_tuple))
    )
    bw = evaluate_self_speculative_bandwidth(
        emitted_tokens=stats.emitted,
        rounds=stats.rounds,
        acceptance_rate=stats.acceptance_rate,
        draft_width=width,
        config=bw_cfg,
    )
    mean_emitted = (stats.emitted / stats.rounds) if stats.rounds > 0 else 0.0
    toks_per_verify = (stats.emitted / stats.verify_calls) if stats.verify_calls > 0 else 0.0
    wall_speedup = (base_ms / spec_ms) if spec_ms > 0.0 else 0.0

    return SelfSpeculativeBenchmarkResult(
        label=label,
        mode=mode,
        draft_width=width,
        prompt_tokens=prompt_tuple,
        emitted_tokens=tuple(spec_tokens),
        baseline_tokens=tuple(base_tokens),
        greedy_exact_match=(spec_tokens == base_tokens),
        rounds=stats.rounds,
        drafted=stats.drafted,
        accepted=stats.accepted,
        emitted=stats.emitted,
        tree_nodes_verified=stats.tree_nodes_verified,
        verify_calls=stats.verify_calls,
        acceptance_rate=stats.acceptance_rate,
        mean_accepted_tokens_per_step=stats.mean_accepted_length,
        mean_emitted_tokens_per_round=mean_emitted,
        tokens_per_verify_pass=toks_per_verify,
        baseline_ms=base_ms,
        speculative_ms=spec_ms,
        speedup_wall_clock=wall_speedup,
        bandwidth=bw,
    )


def compare_self_speculative_modes(
    target_factory: Callable[[], LanguageModel],
    draft_head: MedusaDraftHead | EagleDraftHead,
    prompt_tokens: Sequence[int],
    max_new_tokens: int,
    *,
    bandwidth_config: BandwidthModelConfig | None = None,
    modes: Sequence[Literal["chain", "tree"]] = ("chain", "tree"),
    top_k: int = 2,
    max_tree_nodes: int = 16,
    draft_depth: int | None = None,
    stop_tokens: Iterable[int] = (),
    label_prefix: str = "self-spec",
) -> list[SelfSpeculativeBenchmarkResult]:
    """Run deterministic self-speculative benchmarks across modes for side-by-side comparison."""
    return [
        benchmark_self_speculative(
            target_factory,
            draft_head,
            prompt_tokens,
            max_new_tokens,
            bandwidth_config=bandwidth_config,
            mode=mode,
            top_k=top_k,
            max_tree_nodes=max_tree_nodes,
            draft_depth=draft_depth,
            stop_tokens=stop_tokens,
            label=f"{label_prefix}:{mode}",
        )
        for mode in modes
    ]


def format_self_speculative_report(results: Sequence[SelfSpeculativeBenchmarkResult]) -> str:
    """Format self-speculative benchmark results as a compact markdown table."""
    lines = [
        "| Label | Mode | Match | Rounds | AccRate | MeanAcc/Step | Emit/Round | BW Amp (Meas) | BW Amp (Theo) | Saved |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {res.label} | {res.mode} | {'OK' if res.greedy_exact_match else 'DIFF'} "
        f"| {res.rounds} | {res.acceptance_rate:.3f} | {res.mean_accepted_tokens_per_step:.3f} "
        f"| {res.mean_emitted_tokens_per_round:.3f} | {res.bandwidth.measured_bw_amplification:.3f}x "
        f"| {res.bandwidth.theoretical_bw_amplification:.3f}x | {res.bandwidth.weight_bytes_saved_ratio * 100.0:.1f}% |"
        for res in results
    )
    return "\n".join(lines)

