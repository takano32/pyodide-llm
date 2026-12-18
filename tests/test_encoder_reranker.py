"""Unit tests for engine.encoder and engine.reranker (T3075)."""

from __future__ import annotations

import numpy as np
import pytest
from engine.encoder import (
    SUPPORTED_ENCODER_ARCHS,
    BidirectionalEncoder,
    EncoderConfig,
    apply_rope,
    build_bidirectional_attention_mask,
    cls_pool,
    last_token_pool,
    multi_head_attention,
    pool_hidden_states,
    rank_by_cosine,
)
from engine.reranker import (
    CrossEncoderReranker,
    Qwen3Reranker,
    format_qwen3_reranker_prompt,
    qwen3_reranker_score,
    rerank_by_cosine,
)


def test_bidirectional_attention_mask_symmetry_and_padding() -> None:
    # No padding: bidirectional mask is all zeros and perfectly symmetric.
    bias = build_bidirectional_attention_mask(None, seq_len=5, batch_size=2, is_causal=False)
    assert bias.shape == (2, 1, 5, 5)
    assert np.all(bias == 0.0)
    assert np.allclose(bias, bias.transpose(0, 1, 3, 2))

    # Padding mask: valid key columns are 0.0, padded key columns are masked negative.
    pad_mask = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=np.int64)
    padded_bias = build_bidirectional_attention_mask(pad_mask, seq_len=5, batch_size=2, is_causal=False)
    assert np.all(padded_bias[0, 0, :, :3] == 0.0)
    assert np.all(padded_bias[0, 0, :, 3:] < -1e6)
    assert np.all(padded_bias[1, 0, :, :4] == 0.0)
    assert np.all(padded_bias[1, 0, :, 4:] < -1e6)

    # Bidirectional sliding window is symmetric around the diagonal.
    win_bias = build_bidirectional_attention_mask(None, seq_len=6, batch_size=1, is_causal=False, sliding_window=2)
    assert np.allclose(win_bias, win_bias.transpose(0, 1, 3, 2))
    assert win_bias[0, 0, 0, 1] == 0.0
    assert win_bias[0, 0, 0, 2] < -1e6
    assert win_bias[0, 0, 2, 1] == 0.0
    assert win_bias[0, 0, 2, 3] == 0.0

    # Causal mask strictly blocks future tokens.
    causal_bias = build_bidirectional_attention_mask(None, seq_len=4, batch_size=1, is_causal=True)
    assert np.all(np.tril(causal_bias[0, 0]) == 0.0)
    assert np.all(causal_bias[0, 0][np.triu_indices(4, k=1)] < -1e6)


def test_bidirectional_attention_allows_future_token_influence() -> None:
    rng = np.random.default_rng(7)
    d = 16
    hs = rng.normal(0.0, 0.2, size=(1, 4, d)).astype(np.float32)
    hs_mod = hs.copy()
    hs_mod[0, 3, :] += 5.0  # Perturb last token only.

    w_q = rng.normal(0.0, 0.2, size=(d, d)).astype(np.float32)
    w_k = rng.normal(0.0, 0.2, size=(d, d)).astype(np.float32)
    w_v = rng.normal(0.0, 0.2, size=(d, d)).astype(np.float32)
    w_o = rng.normal(0.0, 0.2, size=(d, d)).astype(np.float32)

    out_bi_a, attn_bi = multi_head_attention(hs, w_q, w_k, w_v, w_o, num_heads=4, is_causal=False)
    out_bi_b, _ = multi_head_attention(hs_mod, w_q, w_k, w_v, w_o, num_heads=4, is_causal=False)
    # Token 0 sees token 3 under bidirectional attention.
    assert not np.allclose(out_bi_a[0, 0], out_bi_b[0, 0])
    assert np.all(attn_bi[0, :, 0, 3] > 0.0)

    out_c_a, attn_c = multi_head_attention(hs, w_q, w_k, w_v, w_o, num_heads=4, is_causal=True)
    out_c_b, _ = multi_head_attention(hs_mod, w_q, w_k, w_v, w_o, num_heads=4, is_causal=True)
    # Token 0 is unchanged when token 3 changes under causal attention.
    assert np.allclose(out_c_a[0, 0], out_c_b[0, 0], atol=1e-6)
    assert np.allclose(attn_c[0, :, 0, 3], 0.0, atol=1e-7)


def test_apply_rope_preserves_norms() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, size=(2, 4, 6, 8)).astype(np.float32)
    y = apply_rope(x, rope_theta=10_000.0)
    assert y.shape == x.shape
    np.testing.assert_allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch", SUPPORTED_ENCODER_ARCHS)
def test_encoder_forward_and_encode_all_archs(arch: str) -> None:
    cfg = EncoderConfig(
        arch=arch,  # type: ignore[arg-type]
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_heads=4,
        intermediate_size=32,
        max_position_embeddings=32,
        local_attention_window=4,
        global_attn_every_n_layers=2,
        pooling="mean",
        normalize=True,
    )
    encoder = BidirectionalEncoder.from_random(cfg, seed=42)

    input_ids = np.array([[2, 5, 9, 12, 1], [3, 7, 11, 1, 1]], dtype=np.int64)
    mask = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=np.int64)

    hidden = encoder.forward(input_ids, attention_mask=mask)
    assert hidden.shape == (2, 5, 16)
    assert np.all(np.isfinite(hidden))

    emb = encoder.encode(input_ids, attention_mask=mask)
    assert emb.shape == (2, 16)
    norms = np.linalg.norm(emb, axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5, atol=1e-5)

    # 1D input returns 1D pooled vector.
    emb_single = encoder.encode([2, 5, 9])
    assert emb_single.shape == (16,)
    np.testing.assert_allclose(np.linalg.norm(emb_single), 1.0, rtol=1e-5, atol=1e-5)


def test_modernbert_alternating_local_global_schedule() -> None:
    cfg = EncoderConfig(
        arch="modernbert",
        vocab_size=64,
        hidden_size=16,
        num_layers=6,
        num_heads=4,
        intermediate_size=32,
        local_attention_window=4,
        global_attn_every_n_layers=3,
    )
    assert [cfg.is_global_layer(i) for i in range(6)] == [True, False, False, True, False, False]

    bert_cfg = EncoderConfig(arch="bert", vocab_size=64, hidden_size=16, num_layers=3, num_heads=4, intermediate_size=32)
    assert all(bert_cfg.is_global_layer(i) for i in range(3))


def test_pooling_modes() -> None:
    hs = np.array(
        [
            [[10.0, 0.0], [2.0, 4.0], [0.0, 6.0], [99.0, 99.0]],  # right-padded
            [[99.0, 99.0], [1.0, 2.0], [3.0, 6.0], [5.0, 10.0]],  # left-padded
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 1, 0], [0, 1, 1, 1]], dtype=np.int64)

    cls = cls_pool(hs, attention_mask=mask)
    np.testing.assert_allclose(cls[0], [10.0, 0.0])
    np.testing.assert_allclose(cls[1], [99.0, 99.0])

    mean = pool_hidden_states(hs, pooling="mean", attention_mask=mask, normalize=False)
    np.testing.assert_allclose(mean[0], [4.0, 10.0 / 3.0], rtol=1e-5)
    np.testing.assert_allclose(mean[1], [3.0, 6.0], rtol=1e-5)

    last = last_token_pool(hs, attention_mask=mask)
    np.testing.assert_allclose(last[0], [0.0, 6.0])
    np.testing.assert_allclose(last[1], [5.0, 10.0])

    # All-zero mask yields zero vectors without NaN.
    zero_mask = np.zeros((2, 4), dtype=np.int64)
    np.testing.assert_allclose(cls_pool(hs, attention_mask=zero_mask), 0.0)
    np.testing.assert_allclose(last_token_pool(hs, attention_mask=zero_mask), 0.0)
    np.testing.assert_allclose(pool_hidden_states(hs, pooling="mean", attention_mask=zero_mask), 0.0)


def test_cosine_similarity_ranking() -> None:
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    docs = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    ranked = rank_by_cosine(query, docs, top_k=3)
    assert [idx for idx, _ in ranked] == [3, 1, 0]
    np.testing.assert_allclose(ranked[0][1], 1.0, atol=1e-6)

    ranked_docs = rerank_by_cosine(query, docs, texts=["ortho", "close", "opp", "exact"], top_k=2)
    assert [r.index for r in ranked_docs] == [3, 1]
    assert [r.text for r in ranked_docs] == ["exact", "close"]


def test_cross_encoder_reranker() -> None:
    cfg = EncoderConfig(
        arch="bert",
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        intermediate_size=32,
        pooling="cls",
    )
    encoder = BidirectionalEncoder.from_random(cfg, seed=1)
    reranker = CrossEncoderReranker.from_random(encoder, seed=2)

    pairs = np.array([[2, 10, 3, 20, 3], [2, 10, 3, 25, 3], [2, 10, 3, 30, 3]], dtype=np.int64)
    logits = reranker.score_logits(pairs)
    probs = reranker.score(pairs, apply_sigmoid=True)
    assert logits.shape == (3,)
    assert probs.shape == (3,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    ranked = reranker.rerank(pairs, texts=["doc-a", "doc-b", "doc-c"])
    assert len(ranked) == 3
    assert ranked[0].score >= ranked[1].score >= ranked[2].score
    assert {r.text for r in ranked} == {"doc-a", "doc-b", "doc-c"}
    assert all(r.logit is not None for r in ranked)


def test_qwen3_reranker_yes_no_scoring() -> None:
    yes_id, no_id = 3, 7
    logits = np.zeros((4, 16), dtype=np.float32)
    logits[0, yes_id], logits[0, no_id] = 1.0, 1.0  # tie -> 0.5
    logits[1, yes_id], logits[1, no_id] = 5.0, 0.0  # high relevance
    logits[2, yes_id], logits[2, no_id] = -2.0, 3.0  # low relevance
    logits[3, yes_id], logits[3, no_id] = 500.0, -500.0  # extreme positive, stable

    scores = qwen3_reranker_score(logits, yes_id, no_id)
    assert scores.shape == (4,)
    np.testing.assert_allclose(scores[0], 0.5, atol=1e-6)
    assert scores[1] > 0.99
    assert scores[2] < 0.01
    np.testing.assert_allclose(scores[3], 1.0, atol=1e-6)

    prompt = format_qwen3_reranker_prompt("What is Pyodide?", "Pyodide runs Python in WebAssembly.")
    assert "<Instruct>:" in prompt
    assert "<Query>: What is Pyodide?" in prompt
    assert "<Document>: Pyodide runs Python in WebAssembly." in prompt

    reranker = Qwen3Reranker(
        yes_token_id=yes_id,
        no_token_id=no_id,
        logit_fn=lambda ids: logits[ids[0]],
    )
    ranked = reranker.rerank([[0], [1], [2]], texts=["tie", "best", "worst"])
    assert [r.index for r in ranked] == [1, 0, 2]
    assert [r.text for r in ranked] == ["best", "tie", "worst"]


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported encoder arch"):
        EncoderConfig(arch="unknown")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="head_dim must be even"):
        EncoderConfig(arch="nomic-bert", hidden_size=12, num_heads=4)

    with pytest.raises(ValueError, match="distinct"):
        Qwen3Reranker(yes_token_id=5, no_token_id=5)

    with pytest.raises(ValueError, match="out of range"):
        qwen3_reranker_score(np.zeros((8,), dtype=np.float32), yes_token_id=10, no_token_id=0)
