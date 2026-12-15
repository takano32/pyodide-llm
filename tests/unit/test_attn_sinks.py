"""T3007.1: Unit tests for learned per-head attention sinks (checkpoint layout & Python CPU forward)."""

import math
import struct

import numpy as np
import pytest
from engine.layout import FORM, VECTOR, tensor_rows
from engine.model import Llama


def _make_tokenizer(vocab_size: int = 32) -> bytes:
    """Minimal valid llama2.c tokenizer.bin for synthetic unit tests."""
    return struct.pack("<I", 4) + b"".join(struct.pack("<fi", 0.0, 1) + b"a" for _ in range(vocab_size))


def _make_checkpoint(
    *,
    arch: str = "llama",
    dim: int = 16,
    hidden_dim: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 32,
    seq_len: int = 16,
    attn_sinks: np.ndarray | None = None,
    seed: int = 42,
) -> bytearray:
    """Build a minimal synthetic float32 checkpoint with optional attn_sinks."""
    rng = np.random.default_rng(seed)
    header = (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
    form = {**FORM, "arch": arch, "attn_sinks": attn_sinks is not None}
    rows = tensor_rows(header, form)
    parts = [struct.pack("<7i", *header)]
    for row in rows:
        if row.name == "attn_sinks":
            assert attn_sinks is not None
            arr = attn_sinks.astype(np.float32)
            assert arr.shape == row.shape
        elif row.name in (
            "rms_att_weight",
            "rms_ffn_weight",
            "rms_final_weight",
            "rms_att_post_weight",
            "rms_ffn_post_weight",
            "freq_cis_real",
        ):
            arr = np.ones(row.shape, dtype=np.float32)
        elif row.name == "freq_cis_imag":
            arr = np.zeros(row.shape, dtype=np.float32)
        else:
            arr = (rng.standard_normal(row.shape) * 0.25).astype(np.float32)
        parts.append(arr.tobytes())
    return bytearray(b"".join(parts))


def _reference_attention_with_sinks(
    q: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    sinks: np.ndarray | None,
    *,
    window: int = 0,
    softcap: float = 0.0,
) -> np.ndarray:
    """Float64 reference for multi-head / GQA attention with optional learned sinks."""
    n_kv_heads, kv_mul, head_size = q.shape
    seq_len = keys.shape[1]
    first = max(0, seq_len - window) if window else 0
    k = keys[:, first:seq_len, :].astype(np.float64)
    v = values[:, first:seq_len, :].astype(np.float64)
    qf = q.astype(np.float64)
    scores = (qf @ k.transpose(0, 2, 1)) / math.sqrt(head_size)
    if softcap > 0.0:
        scores = softcap * np.tanh(scores / softcap)
    if sinks is not None:
        s = sinks.astype(np.float64).reshape(n_kv_heads, kv_mul, 1)
        m = np.maximum(scores.max(axis=-1, keepdims=True), s)
        exp_scores = np.exp(scores - m)
        denom = exp_scores.sum(axis=-1, keepdims=True) + np.exp(s - m)
        weights = exp_scores / denom
    else:
        m = scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores - m)
        weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
    return (weights @ v).reshape(-1).astype(np.float32)


def test_layout_includes_attn_sinks_row_only_when_enabled() -> None:
    header = (16, 32, 2, 4, 2, 32, 16)
    rows_plain = tensor_rows(header, FORM)
    assert all(r.name != "attn_sinks" for r in rows_plain)

    rows_sinks = tensor_rows(header, {**FORM, "attn_sinks": True})
    sink_rows = [r for r in rows_sinks if r.name == "attn_sinks"]
    assert len(sink_rows) == 1
    assert sink_rows[0].role == VECTOR
    assert sink_rows[0].shape == (2, 4)


def test_very_negative_sinks_match_no_sink_model() -> None:
    n_layers, n_heads = 2, 4
    tok_bin = _make_tokenizer()
    ckpt_plain = _make_checkpoint(n_layers=n_layers, n_heads=n_heads, attn_sinks=None, seed=7)
    very_neg = np.full((n_layers, n_heads), -1000.0, dtype=np.float32)
    ckpt_neg = _make_checkpoint(n_layers=n_layers, n_heads=n_heads, attn_sinks=very_neg, seed=7)

    m_plain = Llama(ckpt_plain, tok_bin, dtype="float32")
    m_neg = Llama(ckpt_neg, tok_bin, dtype="float32", attn_sinks=True)

    for pos, tok in enumerate([1, 5, 12, 3, 9]):
        logits_plain = m_plain.forward(tok, pos)
        logits_neg = m_neg.forward(tok, pos)
        np.testing.assert_allclose(logits_neg, logits_plain, rtol=1e-5, atol=1e-6)


def test_large_positive_sinks_shrink_attention_output_toward_zero() -> None:
    dim, n_layers, n_heads, n_kv_heads = 16, 1, 4, 2
    sinks = np.full((n_layers, n_heads), 60.0, dtype=np.float32)
    ckpt = _make_checkpoint(
        dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, attn_sinks=sinks, seed=11
    )
    model = Llama(ckpt, _make_tokenizer(), dtype="float32", attn_sinks=True)
    # Zero out FFN weights so residual + attention output alone determines hidden state.
    model.w1[...] = 0.0
    model.w2[...] = 0.0
    model.w3[...] = 0.0

    # With sink=+60, attention weights vanish and attended output ~ 0, so hidden state stays equal to embedding.
    tok = 4
    logits = model.forward(tok, 0)
    assert np.all(np.isfinite(logits))
    expected_x = model.token_embedding_table[tok].copy()
    normed = expected_x / np.sqrt(np.mean(expected_x ** 2) + 1e-5)
    expected_logits = model.token_embedding_table @ normed
    np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("score_softcap", [0.0, 20.0])
def test_python_cpu_forward_exact_parity_with_sinks(score_softcap: float) -> None:
    dim, n_layers, n_heads, n_kv_heads = 16, 1, 4, 2
    head_size = dim // n_heads
    rng = np.random.default_rng(123)
    sinks = rng.uniform(-3.0, 4.0, size=(n_layers, n_heads)).astype(np.float32)
    ckpt = _make_checkpoint(
        dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, attn_sinks=sinks, seed=19
    )
    model = Llama(
        ckpt,
        _make_tokenizer(),
        dtype="float32",
        attn_sinks=True,
        score_softcap=score_softcap,
    )
    # Use identity wo and zero FFN so final pre-norm hidden state is x_embed + ref_attended.
    model.wo[0] = np.eye(dim, dtype=np.float32)
    model.w1[...] = 0.0
    model.w2[...] = 0.0
    model.w3[...] = 0.0

    tokens = [2, 7, 1, 14, 6, 9]
    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
        assert np.all(np.isfinite(logits))

        x0 = model.token_embedding_table[tok].astype(np.float32)
        xb = x0 / np.sqrt(np.mean(x0 ** 2) + 1e-5)
        q = (model.wq[0] @ xb).reshape(n_kv_heads, n_heads // n_kv_heads, head_size)
        ref_att = _reference_attention_with_sinks(
            q,
            model.key_cache[0][:, : pos + 1, :],
            model.value_cache[0][:, : pos + 1, :],
            sinks[0],
            softcap=score_softcap,
        )
        expected_x = x0 + ref_att
        normed = expected_x / np.sqrt(np.mean(expected_x ** 2) + 1e-5)
        expected_logits = model.token_embedding_table @ normed
        np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-5)


def test_python_cpu_forward_sliding_window_with_sinks() -> None:
    dim, n_layers, n_heads, n_kv_heads = 16, 1, 4, 2
    head_size = dim // n_heads
    window = 3
    rng = np.random.default_rng(456)
    sinks = rng.uniform(-2.0, 5.0, size=(n_layers, n_heads)).astype(np.float32)
    ckpt = _make_checkpoint(
        arch="gemma2",
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        attn_sinks=sinks,
        seed=23,
    )
    local = {"layers": [0], "window": window, "rope_theta": 10000.0}
    model = Llama(
        ckpt,
        _make_tokenizer(),
        dtype="float32",
        arch="gemma2",
        attn_sinks=True,
        local=local,
        score_softcap=30.0,
    )
    # Zero post-norm scales? gemma2 applies rmsnorm(attended, rms_att_post_weight[0], eps)
    # Keep identity wo and zero FFN so we can verify exact parity including post-norm + embedding scale.
    model.wo[0] = np.eye(dim, dtype=np.float32)
    model.w1[...] = 0.0
    model.w2[...] = 0.0
    model.w3[...] = 0.0

    tokens = [3, 8, 2, 11, 5, 13]
    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
        assert np.all(np.isfinite(logits))

        # Recompute exact float64 reference for the gemma2 layer with window=3 and score_softcap=30.
        from engine.modelforward import turned_heads

        eps = model.rms_norm_eps
        x0 = model.embedding(tok)
        xb = x0 / np.sqrt(np.mean(x0 ** 2) + eps)
        qv = (model.wq[0] @ xb).astype(np.float32)
        assert model.local_cis is not None
        cos, sin = model.local_cis[0][pos], model.local_cis[1][pos]
        q = turned_heads(qv, cos, sin, model.layers[0], model.partly).reshape(
            n_kv_heads, n_heads // n_kv_heads, head_size
        )

        ref_att = _reference_attention_with_sinks(
            q,
            model.key_cache[0][:, : pos + 1, :],
            model.value_cache[0][:, : pos + 1, :],
            sinks[0],
            window=window,
            softcap=30.0,
        )
        post_att = ref_att / np.sqrt(np.mean(ref_att ** 2) + eps)
        expected_x = x0 + post_att
        normed = expected_x / np.sqrt(np.mean(expected_x ** 2) + eps)
        expected_logits = model.token_embedding_table @ normed
        np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-4)
