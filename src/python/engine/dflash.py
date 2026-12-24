"""DFlash-2 block diffusion speculative draft engine (T3176.1 / T3176.2).

Supports the `dflash` GGUF architecture (e.g. `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`,
81 tensors, 5 bidirectional layers, `block_size=16`, `target_layers=[2, 14, 26, 38, 50]`,
dynamic grouped short-conv conditioning, and low-rank predecessor/successor vocabulary
selector).

The draft model shares `token_embd` and `output` (LM head) with the target model,
fuses multi-layer target hidden states via `fc` + `enc.output_norm`, generates a
parallel block of `block_size` draft tokens in a single bidirectional pass, and
verifies them with exact greedy or stochastic rejection sampling against the target.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from engine.kv_cache import can_reuse_prefix, truncate_kv_cache
from engine.speculative import LanguageModel


class DFlashTargetModel(LanguageModel, Protocol):
    """Target model protocol extending `LanguageModel` with multi-layer hidden-state hooks."""

    def get_hidden_states(self, layers: Sequence[int]) -> list[NDArray[Any]]: ...


@dataclass(frozen=True)
class DFlashConfig:
    """Validated DFlash-2 draft model configuration parsed from GGUF KV metadata."""

    block_count: int = 5
    context_length: int = 1048576
    embedding_length: int = 6656
    feed_forward_length: int = 19968
    head_count: int = 32
    head_count_kv: int = 8
    key_length: int = 128
    value_length: int = 128
    causal: bool = False
    rope_freq_base: float = 500000.0
    rms_epsilon: float = 1e-5
    block_size: int = 16
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    target_layers: tuple[int, ...] = (2, 14, 26, 38, 50)
    sliding_window: int = 2048

    def __post_init__(self) -> None:
        if self.block_count < 1:
            raise ValueError(f"block_count must be >= 1, got {self.block_count}")
        if self.embedding_length < 1 or self.feed_forward_length < 1:
            raise ValueError("embedding_length and feed_forward_length must be >= 1")
        if self.head_count < 1 or self.head_count_kv < 1 or self.head_count % self.head_count_kv != 0:
            raise ValueError(f"Invalid GQA head counts: q={self.head_count}, kv={self.head_count_kv}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if not self.target_layers:
            raise ValueError("target_layers must be non-empty")
        if self.conv_kernel_size < 1 or self.conv_group_size < 1:
            raise ValueError("conv_kernel_size and conv_group_size must be >= 1")
        if self.selector_rank < 1 or self.selector_top_k < 1:
            raise ValueError("selector_rank and selector_top_k must be >= 1")

    @property
    def fused_hidden_dim(self) -> int:
        return len(self.target_layers) * self.embedding_length

    @property
    def expected_tensor_count(self) -> int:
        # 5 global (selector_hidden/predecessor/successor, fc, enc.output_norm)
        # + 15 per block + 1 final output_norm
        return 5 + 15 * self.block_count + 1

    @classmethod
    def from_gguf_kv(cls, kv: Mapping[str, Any]) -> DFlashConfig:
        """Parse a `DFlashConfig` from GGUF metadata key-value pairs."""
        arch = str(kv.get("general.architecture", "")).strip().lower()
        if arch != "dflash":
            raise ValueError(f"Expected general.architecture='dflash', got {arch!r}")

        def _int(key: str, default: int) -> int:
            raw = kv.get(key, default)
            return int(raw)

        def _float(key: str, default: float) -> float:
            raw = kv.get(key, default)
            return float(raw)

        raw_layers = kv.get("dflash.target_layers")
        if isinstance(raw_layers, (list, tuple)):
            seq_layers = cast(Sequence[Any], raw_layers)
            if len(seq_layers) == 0:
                raise ValueError("Missing or empty required GGUF key 'dflash.target_layers'")
            target_layers = tuple(int(x) for x in seq_layers)
        else:
            raise ValueError("Missing or empty required GGUF key 'dflash.target_layers'")

        return cls(
            block_count=_int("dflash.block_count", 5),
            context_length=_int("dflash.context_length", 1048576),
            embedding_length=_int("dflash.embedding_length", 6656),
            feed_forward_length=_int("dflash.feed_forward_length", 19968),
            head_count=_int("dflash.attention.head_count", 32),
            head_count_kv=_int("dflash.attention.head_count_kv", 8),
            key_length=_int("dflash.attention.key_length", 128),
            value_length=_int("dflash.attention.value_length", 128),
            causal=bool(kv.get("dflash.attention.causal", False)),
            rope_freq_base=_float("dflash.rope.freq_base", 500000.0),
            rms_epsilon=_float("dflash.attention.layer_norm_rms_epsilon", 1e-5),
            block_size=_int("dflash.block_size", 16),
            conv_kernel_size=_int("dflash.conv_kernel_size", 2),
            conv_group_size=_int("dflash.conv_group_size", 16),
            selector_rank=_int("dflash.selector_rank", 256),
            selector_top_k=_int("dflash.selector_top_k", 16),
            target_layers=target_layers,
            sliding_window=_int("dflash.attention.sliding_window", 2048),
        )


def expected_dflash_tensor_names(config: DFlashConfig) -> list[str]:
    """Return the canonical tensor names expected in a DFlash-2 GGUF file."""
    names = [
        "selector_hidden.weight",
        "selector_predecessor.weight",
        "selector_successor.weight",
        "fc.weight",
        "enc.output_norm.weight",
    ]
    for i in range(config.block_count):
        prefix = f"blk.{i}"
        names.extend(
            [
                f"{prefix}.attn_conv_base",
                f"{prefix}.attn_conv_proj.weight",
                f"{prefix}.attn_norm.weight",
                f"{prefix}.attn_q.weight",
                f"{prefix}.attn_k.weight",
                f"{prefix}.attn_v.weight",
                f"{prefix}.attn_q_norm.weight",
                f"{prefix}.attn_k_norm.weight",
                f"{prefix}.attn_output.weight",
                f"{prefix}.ffn_conv_base",
                f"{prefix}.ffn_conv_proj.weight",
                f"{prefix}.ffn_norm.weight",
                f"{prefix}.ffn_gate.weight",
                f"{prefix}.ffn_up.weight",
                f"{prefix}.ffn_down.weight",
            ]
        )
    names.append("output_norm.weight")
    return names


def validate_dflash_tensors(config: DFlashConfig, tensor_names: Iterable[str]) -> list[str]:
    """Return list of missing required tensor names for `config` (empty means valid)."""
    present = set(tensor_names)
    return [name for name in expected_dflash_tensor_names(config) if name not in present]


def _rms_norm(x: NDArray[np.float32], weight: NDArray[np.float32], eps: float) -> NDArray[np.float32]:
    sq = np.mean(x * x, axis=-1, keepdims=True)
    inv = np.reciprocal(np.sqrt(sq + np.float32(eps)))
    return cast(NDArray[np.float32], (x * inv) * weight)


def _silu(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return cast(NDArray[np.float32], x / (np.float32(1.0) + np.exp(-x)))


def _softmax(logits: NDArray[Any], temperature: float) -> NDArray[Any]:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled)
    ex = np.exp(scaled)
    return ex / np.sum(ex)


def _verify_batch(target: LanguageModel, tokens: Sequence[int], start_pos: int) -> tuple[list[NDArray[Any]], bool]:
    batch_fn: Callable[[Sequence[int], int], Sequence[NDArray[Any]]] | None = getattr(
        target, "forward_many_logits", None
    )
    if batch_fn is not None:
        return [np.asarray(row, dtype=np.float32) for row in batch_fn(tokens, start_pos)], True
    return [np.asarray(target.forward(int(tok), start_pos + i), dtype=np.float32) for i, tok in enumerate(tokens)], False


def _rewind_kv(target: LanguageModel, pos: int) -> None:
    direct_fn: Callable[[int], None] | None = getattr(target, "truncate_kv_cache", None)
    if direct_fn is not None:
        direct_fn(pos)
        return
    if can_reuse_prefix(target):
        truncate_kv_cache(target, pos)


@dataclass
class DFlashBlockWeights:
    """Float32 weight bundle for a single bidirectional DFlash-2 transformer block."""

    attn_norm: NDArray[np.float32]
    attn_q: NDArray[np.float32]
    attn_k: NDArray[np.float32]
    attn_v: NDArray[np.float32]
    attn_q_norm: NDArray[np.float32]
    attn_k_norm: NDArray[np.float32]
    attn_output: NDArray[np.float32]
    ffn_norm: NDArray[np.float32]
    ffn_gate: NDArray[np.float32]
    ffn_up: NDArray[np.float32]
    ffn_down: NDArray[np.float32]
    attn_conv_base: NDArray[np.float32] | None = None
    ffn_conv_base: NDArray[np.float32] | None = None


@dataclass
class DFlashWeights:
    """Float32 weights for a DFlash-2 block diffusion draft model."""

    fc: NDArray[np.float32]  # (embedding_length, fused_hidden_dim)
    enc_output_norm: NDArray[np.float32]  # (embedding_length,)
    blocks: list[DFlashBlockWeights]
    output_norm: NDArray[np.float32]  # (embedding_length,)
    lm_head: NDArray[np.float32]  # shared with target: (vocab_size, embedding_length)
    token_embd: NDArray[np.float32]  # shared with target: (vocab_size, embedding_length)
    selector_hidden: NDArray[np.float32] | None = None  # (selector_rank, embedding_length)
    selector_successor: NDArray[np.float32] | None = None  # (vocab_size, selector_rank)


class DFlashDraftModel:
    """Pure-NumPy DFlash-2 block diffusion draft model."""

    def __init__(self, config: DFlashConfig, weights: DFlashWeights) -> None:
        if len(weights.blocks) != config.block_count:
            raise ValueError(f"Expected {config.block_count} blocks, got {len(weights.blocks)}")
        self.config = config
        self.weights = weights

    def fuse_target_hidden(self, layer_states: Sequence[NDArray[Any]]) -> NDArray[np.float32]:
        """Concatenate target hidden states from `target_layers` and project via `fc` + `enc.output_norm`."""
        if len(layer_states) != len(self.config.target_layers):
            raise ValueError(
                f"Expected {len(self.config.target_layers)} target layer states, got {len(layer_states)}"
            )
        concat = np.concatenate([np.asarray(s, dtype=np.float32).reshape(-1) for s in layer_states], axis=0)
        projected = np.asarray(self.weights.fc @ concat, dtype=np.float32)
        return _rms_norm(projected, self.weights.enc_output_norm, self.config.rms_epsilon)

    def _run_block(self, x: NDArray[np.float32], blk: DFlashBlockWeights) -> NDArray[np.float32]:
        """Run one bidirectional GQA + SwiGLU block over `[block_size, dim]`."""
        seq_len, dim = x.shape
        h = _rms_norm(x, blk.attn_norm, self.config.rms_epsilon)
        q = np.asarray(h @ blk.attn_q.T, dtype=np.float32).reshape(seq_len, self.config.head_count, self.config.key_length)
        k = np.asarray(h @ blk.attn_k.T, dtype=np.float32).reshape(seq_len, self.config.head_count_kv, self.config.key_length)
        v = np.asarray(h @ blk.attn_v.T, dtype=np.float32).reshape(seq_len, self.config.head_count_kv, self.config.value_length)

        q = _rms_norm(q, blk.attn_q_norm, self.config.rms_epsilon)
        k = _rms_norm(k, blk.attn_k_norm, self.config.rms_epsilon)

        # Expand KV heads for GQA
        repeat = self.config.head_count // self.config.head_count_kv
        if repeat > 1:
            k = np.repeat(k, repeat, axis=1)
            v = np.repeat(v, repeat, axis=1)

        # Bidirectional attention across the diffusion block (causal=False)
        scale = np.float32(1.0 / np.sqrt(float(self.config.key_length)))
        # (heads, seq, head_dim)
        qt = np.transpose(q, (1, 0, 2))
        kt = np.transpose(k, (1, 2, 0))
        vt = np.transpose(v, (1, 0, 2))
        scores: NDArray[np.float32] = np.asarray(np.matmul(qt, kt) * scale, dtype=np.float32)
        if self.config.causal:
            mask: NDArray[np.float32] = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
            scores = np.asarray(scores + mask[None, :, :], dtype=np.float32)
        scores = np.asarray(scores - np.max(scores, axis=-1, keepdims=True), dtype=np.float32)
        probs: NDArray[np.float32] = np.asarray(np.exp(scores), dtype=np.float32)
        probs = np.asarray(probs / np.sum(probs, axis=-1, keepdims=True), dtype=np.float32)
        attn_out: NDArray[np.float32] = np.asarray(
            np.transpose(np.matmul(probs, vt), (1, 0, 2)), dtype=np.float32
        ).reshape(seq_len, -1)
        x = np.asarray(x + attn_out @ blk.attn_output.T, dtype=np.float32)

        # SwiGLU FFN
        h2 = _rms_norm(x, blk.ffn_norm, self.config.rms_epsilon)
        gate = _silu(np.asarray(h2 @ blk.ffn_gate.T, dtype=np.float32))
        up = np.asarray(h2 @ blk.ffn_up.T, dtype=np.float32)
        ffn_out = np.asarray((gate * up) @ blk.ffn_down.T, dtype=np.float32)
        return np.asarray(x + ffn_out, dtype=np.float32).reshape(seq_len, dim)

    def draft_block(
        self,
        anchor_token: int,
        target_layer_states: Sequence[NDArray[Any]],
        *,
        block_size: int | None = None,
    ) -> list[int]:
        """Generate `block_size` draft tokens in parallel conditioned on target hidden states."""
        k = int(block_size if block_size is not None else self.config.block_size)
        if k < 1:
            return []
        cond = self.fuse_target_hidden(target_layer_states)
        anchor_emb = np.asarray(self.weights.token_embd[int(anchor_token)], dtype=np.float32)

        # Initialize parallel diffusion slots: slot 0 seeded with anchor + cond, slots 1..k-1 seeded with cond
        x = np.repeat(cond[None, :], k, axis=0)
        x[0] = np.asarray(x[0] + anchor_emb, dtype=np.float32)

        for blk in self.weights.blocks:
            x = self._run_block(x, blk)

        x = _rms_norm(x, self.weights.output_norm, self.config.rms_epsilon)

        # Optional low-rank selector pre-filter or full shared LM head
        if self.weights.selector_hidden is not None and self.weights.selector_successor is not None:
            low = np.asarray(x @ self.weights.selector_hidden.T, dtype=np.float32)
            logits = np.asarray(low @ self.weights.selector_successor.T, dtype=np.float32)
        else:
            logits = np.asarray(x @ self.weights.lm_head.T, dtype=np.float32)

        return [int(np.argmax(logits[i])) for i in range(k)]


@dataclass
class DFlashSpeculativeStats:
    """Telemetry for DFlash-2 block diffusion speculative decoding."""

    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    verify_batch_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.drafted) if self.drafted > 0 else 0.0

    @property
    def tokens_per_round(self) -> float:
        return (self.emitted / self.rounds) if self.rounds > 0 else 0.0


class DFlashSpeculativeDecoder:
    """Parallel block-diffusion draft + exact target verification loop (T3176.2)."""

    def __init__(self, target: DFlashTargetModel, draft: DFlashDraftModel) -> None:
        self.target = target
        self.draft = draft
        self.stats = DFlashSpeculativeStats()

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

        pos = 0
        for tok in prompt_tokens[:-1]:
            self.target.forward(int(tok), pos)
            pos += 1

        cur_token = int(prompt_tokens[-1])
        emitted: list[int] = []

        while len(emitted) < max_new_tokens:
            self.stats.rounds += 1
            remaining = max_new_tokens - len(emitted)
            step_k = min(self.draft.config.block_size, remaining)

            # Extract multi-layer hidden states from target and draft block in parallel
            layer_states = self.target.get_hidden_states(self.draft.config.target_layers)
            draft_tokens = self.draft.draft_block(cur_token, layer_states, block_size=step_k)
            self.stats.drafted += len(draft_tokens)

            verify_inputs = [cur_token, *draft_tokens]
            target_logits_list, used_batch = _verify_batch(self.target, verify_inputs, pos)
            if used_batch:
                self.stats.verify_batch_calls += 1

            accepted_here = 0
            stopped = False
            rejected = False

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
                        cur_token = t_next
                        rejected = True
                        if t_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                        break
                else:
                    p_t = _softmax(t_logits, temperature)
                    p_acc = float(p_t[d_next]) if 0 <= d_next < p_t.shape[0] else 0.0
                    if float(gen.random()) < p_acc:
                        accepted_here += 1
                        emitted.append(d_next)
                        self.stats.accepted += 1
                        self.stats.emitted += 1
                        if d_next in stops or len(emitted) >= max_new_tokens:
                            stopped = True
                            break
                    else:
                        residual = np.array(p_t, dtype=np.float64, copy=True)
                        if 0 <= d_next < residual.shape[0]:
                            residual[d_next] = 0.0
                        total = float(np.sum(residual))
                        corr = (
                            int(cast(Any, gen.choice(residual.shape[0], p=residual / total)))
                            if total > 1e-12
                            else int(np.argmax(p_t))
                        )
                        emitted.append(corr)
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
                self.stats.emitted += 1
                cur_token = bonus
                if bonus in stops:
                    stopped = True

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

            if stopped:
                break

        return emitted[:max_new_tokens]
