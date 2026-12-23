"""Unit tests for T3176.1 / T3176.2 DFlash-2 block diffusion draft engine."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from engine.dflash import (
    DFlashBlockWeights,
    DFlashConfig,
    DFlashDraftModel,
    DFlashSpeculativeDecoder,
    DFlashWeights,
    expected_dflash_tensor_names,
    validate_dflash_tensors,
)


def _real_muse_glimmer_dflash_kv() -> dict[str, object]:
    """Exact metadata keys observed in `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`."""
    return {
        "general.architecture": "dflash",
        "general.size_label": "2.8B",
        "dflash.block_count": 5,
        "dflash.context_length": 1048576,
        "dflash.embedding_length": 6656,
        "dflash.feed_forward_length": 19968,
        "dflash.attention.head_count": 32,
        "dflash.attention.head_count_kv": 8,
        "dflash.attention.causal": False,
        "dflash.rope.freq_base": 500000.0,
        "dflash.attention.layer_norm_rms_epsilon": 1e-5,
        "dflash.attention.key_length": 128,
        "dflash.attention.value_length": 128,
        "dflash.block_size": 16,
        "dflash.conv_kernel_size": 2,
        "dflash.conv_group_size": 16,
        "dflash.selector_rank": 256,
        "dflash.selector_top_k": 16,
        "dflash.target_layers": [2, 14, 26, 38, 50],
        "dflash.attention.sliding_window": 2048,
    }


def _make_tiny_dflash(vocab: int = 32, dim: int = 16, block_size: int = 4) -> DFlashDraftModel:
    rng = np.random.default_rng(7)
    cfg = DFlashConfig(
        block_count=2,
        embedding_length=dim,
        feed_forward_length=dim * 2,
        head_count=4,
        head_count_kv=2,
        key_length=dim // 4,
        value_length=dim // 4,
        causal=False,
        block_size=block_size,
        target_layers=(1, 3),
        selector_rank=8,
        selector_top_k=4,
    )
    blocks = [
        DFlashBlockWeights(
            attn_norm=np.ones(dim, dtype=np.float32),
            attn_q=rng.normal(0, 0.05, (cfg.head_count * cfg.key_length, dim)).astype(np.float32),
            attn_k=rng.normal(0, 0.05, (cfg.head_count_kv * cfg.key_length, dim)).astype(np.float32),
            attn_v=rng.normal(0, 0.05, (cfg.head_count_kv * cfg.value_length, dim)).astype(np.float32),
            attn_q_norm=np.ones(cfg.key_length, dtype=np.float32),
            attn_k_norm=np.ones(cfg.key_length, dtype=np.float32),
            attn_output=rng.normal(0, 0.05, (dim, cfg.head_count * cfg.value_length)).astype(np.float32),
            ffn_norm=np.ones(dim, dtype=np.float32),
            ffn_gate=rng.normal(0, 0.05, (cfg.feed_forward_length, dim)).astype(np.float32),
            ffn_up=rng.normal(0, 0.05, (cfg.feed_forward_length, dim)).astype(np.float32),
            ffn_down=rng.normal(0, 0.05, (dim, cfg.feed_forward_length)).astype(np.float32),
        )
        for _ in range(cfg.block_count)
    ]
    weights = DFlashWeights(
        fc=rng.normal(0, 0.05, (dim, cfg.fused_hidden_dim)).astype(np.float32),
        enc_output_norm=np.ones(dim, dtype=np.float32),
        blocks=blocks,
        output_norm=np.ones(dim, dtype=np.float32),
        lm_head=rng.normal(0, 0.1, (vocab, dim)).astype(np.float32),
        token_embd=rng.normal(0, 0.1, (vocab, dim)).astype(np.float32),
    )
    return DFlashDraftModel(cfg, weights)


class _ToyDFlashTarget:
    def __init__(self, vocab: int, dim: int, script: Sequence[int]) -> None:
        self.vocab = vocab
        self.dim = dim
        self._script = list(script)
        self.kv_tokens: list[int] = []
        self.batch_calls = 0

    def forward(self, token: int, pos: int) -> np.ndarray:
        if pos == len(self.kv_tokens):
            self.kv_tokens.append(int(token))
        elif pos < len(self.kv_tokens):
            self.kv_tokens[pos] = int(token)
        else:
            raise AssertionError(f"Non-contiguous pos={pos}, kv_len={len(self.kv_tokens)}")
        logits = np.full(self.vocab, -4.0, dtype=np.float32)
        nxt = self._script[pos] if pos < len(self._script) else (token * 5 + pos + 1) % self.vocab
        logits[nxt] = 9.0
        return logits

    def forward_many_logits(self, tokens: Sequence[int], start_pos: int) -> list[np.ndarray]:
        self.batch_calls += 1
        return [self.forward(int(t), start_pos + i) for i, t in enumerate(tokens)]

    def truncate_kv_cache(self, pos: int) -> None:
        del self.kv_tokens[pos:]

    def get_hidden_states(self, layers: Sequence[int]) -> list[np.ndarray]:
        return [np.full(self.dim, float(layer + 1) * 0.1, dtype=np.float32) for layer in layers]


def test_parse_real_muse_glimmer_dflash_gguf_metadata() -> None:
    cfg = DFlashConfig.from_gguf_kv(_real_muse_glimmer_dflash_kv())
    assert cfg.block_count == 5
    assert cfg.embedding_length == 6656
    assert cfg.fused_hidden_dim == 33280
    assert cfg.block_size == 16
    assert cfg.target_layers == (2, 14, 26, 38, 50)
    assert cfg.causal is False
    assert cfg.expected_tensor_count == 81

    names = expected_dflash_tensor_names(cfg)
    assert len(names) == 81
    assert validate_dflash_tensors(cfg, names) == []
    assert validate_dflash_tensors(cfg, names[:-1]) == ["output_norm.weight"]

    with pytest.raises(ValueError):
        DFlashConfig.from_gguf_kv({"general.architecture": "llama"})


def test_dflash_draft_block_and_greedy_exact_parity() -> None:
    draft = _make_tiny_dflash(vocab=32, dim=16, block_size=4)
    prompt = [1, 2, 3, 4]
    script = [0, 0, 0, 10, 11, 12, 13, 14, 15, 16, 17, 18]

    # Reference autoregressive greedy
    ref_target = _ToyDFlashTarget(32, 16, script)
    pos = 0
    for tok in prompt[:-1]:
        ref_target.forward(tok, pos)
        pos += 1
    cur = prompt[-1]
    ref_out = []
    for _ in range(9):
        nxt = int(np.argmax(ref_target.forward(cur, pos)))
        ref_out.append(nxt)
        pos += 1
        cur = nxt

    spec_target = _ToyDFlashTarget(32, 16, script)
    dec = DFlashSpeculativeDecoder(spec_target, draft)
    spec_out = dec.generate(prompt, max_new_tokens=9, temperature=0.0)

    assert spec_out == ref_out
    assert dec.stats.rounds >= 1
    assert dec.stats.verify_batch_calls >= 1
    assert spec_target.kv_tokens == ref_target.kv_tokens


def test_dflash_selector_head_produces_valid_block_tokens() -> None:
    draft = _make_tiny_dflash(vocab=32, dim=16, block_size=6)
    rng = np.random.default_rng(11)
    draft.weights.selector_hidden = rng.normal(0, 0.1, (8, 16)).astype(np.float32)
    draft.weights.selector_successor = rng.normal(0, 0.1, (32, 8)).astype(np.float32)
    states = [np.ones(16, dtype=np.float32), np.full(16, 0.5, dtype=np.float32)]
    toks = draft.draft_block(3, states)
    assert len(toks) == 6
    assert all(0 <= t < 32 for t in toks)
