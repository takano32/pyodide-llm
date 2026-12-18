"""Unit tests for generic pure-NumPy Seq2Seq engine helpers (T3076)."""

from __future__ import annotations

import numpy as np
import pytest
from engine.seq2seq import (
    BartAttentionWeights,
    BartDecoderLayerWeights,
    BartEncoderLayerWeights,
    BartModel,
    CrossAttentionKVCache,
    LinearWeights,
    NormWeights,
    SelfAttentionKVCache,
    Seq2SeqConfig,
    T5AttentionWeights,
    T5Config,
    T5DecoderLayerWeights,
    T5EncoderLayerWeights,
    T5FFNWeights,
    T5Model,
    normalize_architecture,
    resolve_forced_bos_token_id,
    rms_norm,
    sinusoidal_position_embeddings,
    t5_relative_position_bias,
    t5_relative_position_bucket,
)
from engine.translation import Context

F = np.float32


def _make_t5(rng: np.random.Generator, *, is_gated_act: bool = False, activation: str = "relu") -> T5Model:
    cfg = T5Config(
        vocab_size=32,
        d_model=16,
        d_kv=8,
        d_ff=24,
        num_heads=2,
        num_layers=2,
        num_decoder_layers=2,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=128,
        is_gated_act=is_gated_act,
        activation=activation,
        decoder_start_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    inner = cfg.num_heads * cfg.d_kv

    def rand_w(out_dim: int, in_dim: int) -> np.ndarray:
        return (rng.standard_normal((out_dim, in_dim)) * 0.1).astype(F)

    def make_attn(with_bias: bool) -> T5AttentionWeights:
        rel = (rng.standard_normal((cfg.relative_attention_num_buckets, cfg.num_heads)) * 0.1).astype(F) if with_bias else None
        return T5AttentionWeights(
            q=rand_w(inner, cfg.d_model),
            k=rand_w(inner, cfg.d_model),
            v=rand_w(inner, cfg.d_model),
            o=rand_w(cfg.d_model, inner),
            relative_attention_bias=rel,
        )

    def make_ffn() -> T5FFNWeights:
        return T5FFNWeights(
            wi_0=rand_w(cfg.d_ff, cfg.d_model),
            wi_1=rand_w(cfg.d_ff, cfg.d_model) if is_gated_act else None,
            wo=rand_w(cfg.d_model, cfg.d_ff),
        )

    enc_layers = [
        T5EncoderLayerWeights(
            self_attn_norm=np.ones(cfg.d_model, dtype=F) + (rng.standard_normal(cfg.d_model) * 0.05).astype(F),
            self_attn=make_attn(with_bias=(i == 0)),
            ffn_norm=np.ones(cfg.d_model, dtype=F) + (rng.standard_normal(cfg.d_model) * 0.05).astype(F),
            ffn=make_ffn(),
        )
        for i in range(cfg.num_layers)
    ]
    dec_layers = [
        T5DecoderLayerWeights(
            self_attn_norm=np.ones(cfg.d_model, dtype=F) + (rng.standard_normal(cfg.d_model) * 0.05).astype(F),
            self_attn=make_attn(with_bias=(i == 0)),
            cross_attn_norm=np.ones(cfg.d_model, dtype=F) + (rng.standard_normal(cfg.d_model) * 0.05).astype(F),
            cross_attn=make_attn(with_bias=False),
            ffn_norm=np.ones(cfg.d_model, dtype=F) + (rng.standard_normal(cfg.d_model) * 0.05).astype(F),
            ffn=make_ffn(),
        )
        for i in range(cfg.dec_layers)
    ]
    emb = (rng.standard_normal((cfg.vocab_size, cfg.d_model)) * 0.1).astype(F)
    return T5Model(
        cfg,
        emb,
        enc_layers,
        np.ones(cfg.d_model, dtype=F),
        dec_layers,
        np.ones(cfg.d_model, dtype=F),
    )


def _make_bart_or_nllb(
    rng: np.random.Generator,
    *,
    arch: str,
    normalize_before: bool,
    scale_embedding: bool,
    activation: str,
    sinusoidal: bool,
    forced_bos_token_id: int | None = None,
    lang_code_to_id: dict[str, int] | None = None,
) -> BartModel:
    cfg = Seq2SeqConfig(
        arch=arch,
        vocab_size=40,
        d_model=16,
        encoder_ffn_dim=24,
        decoder_ffn_dim=24,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_layers=2,
        decoder_layers=2,
        max_position_embeddings=32,
        scale_embedding=scale_embedding,
        normalize_before=normalize_before,
        activation=activation,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
        forced_bos_token_id=forced_bos_token_id,
        lang_code_to_id=lang_code_to_id or {},
    )

    def lin(out_dim: int, in_dim: int) -> LinearWeights:
        return LinearWeights(
            weight=(rng.standard_normal((out_dim, in_dim)) * 0.1).astype(F),
            bias=(rng.standard_normal(out_dim) * 0.01).astype(F),
        )

    def norm() -> NormWeights:
        return NormWeights(
            weight=np.ones(cfg.d_model, dtype=F) + (rng.standard_normal(cfg.d_model) * 0.05).astype(F),
            bias=(rng.standard_normal(cfg.d_model) * 0.01).astype(F),
        )

    def attn() -> BartAttentionWeights:
        return BartAttentionWeights(
            q=lin(cfg.d_model, cfg.d_model),
            k=lin(cfg.d_model, cfg.d_model),
            v=lin(cfg.d_model, cfg.d_model),
            o=lin(cfg.d_model, cfg.d_model),
        )

    enc_layers = [
        BartEncoderLayerWeights(
            self_attn=attn(),
            self_attn_norm=norm(),
            fc1=lin(cfg.encoder_ffn_dim, cfg.d_model),
            fc2=lin(cfg.d_model, cfg.encoder_ffn_dim),
            ffn_norm=norm(),
        )
        for _ in range(cfg.encoder_layers)
    ]
    dec_layers = [
        BartDecoderLayerWeights(
            self_attn=attn(),
            self_attn_norm=norm(),
            cross_attn=attn(),
            cross_attn_norm=norm(),
            fc1=lin(cfg.decoder_ffn_dim, cfg.d_model),
            fc2=lin(cfg.d_model, cfg.decoder_ffn_dim),
            ffn_norm=norm(),
        )
        for _ in range(cfg.decoder_layers)
    ]
    emb = (rng.standard_normal((cfg.vocab_size, cfg.d_model)) * 0.1).astype(F)
    if sinusoidal:
        pos_enc = sinusoidal_position_embeddings(cfg.max_position_embeddings + 2, cfg.d_model, padding_idx=cfg.pad_token_id)
        pos_dec = pos_enc
    else:
        pos_enc = (rng.standard_normal((cfg.max_position_embeddings + 2, cfg.d_model)) * 0.02).astype(F)
        pos_dec = (rng.standard_normal((cfg.max_position_embeddings + 2, cfg.d_model)) * 0.02).astype(F)

    final_norm = norm() if normalize_before else None
    return BartModel(
        cfg,
        emb,
        pos_enc,
        pos_dec,
        enc_layers,
        dec_layers,
        encoder_final_norm=final_norm,
        decoder_final_norm=norm() if normalize_before else None,
        final_logits_bias=(rng.standard_normal(cfg.vocab_size) * 0.01).astype(F),
    )


def test_normalize_architecture_aliases() -> None:
    assert normalize_architecture("t5") == "t5"
    assert normalize_architecture("Flan-T5") == "t5"
    assert normalize_architecture("mT5") == "t5"
    assert normalize_architecture("bart") == "bart"
    assert normalize_architecture("m2m_100") == "nllb"
    assert normalize_architecture("nllb-200") == "nllb"
    assert normalize_architecture("marian") == "marian"
    with pytest.raises(ValueError, match="Unsupported Seq2Seq architecture"):
        normalize_architecture("unknown_arch")


def test_t5_relative_position_bucket_boundaries() -> None:
    # Unidirectional (causal decoder): num_buckets=32, max_exact=16
    rel_causal = np.array([-200, -128, -16, -15, -1, 0, 1, 50], dtype=np.int64)
    got_causal = t5_relative_position_bucket(rel_causal, bidirectional=False, num_buckets=32, max_distance=128)
    assert got_causal[5] == 0
    # Future positions are clamped to 0 in causal mode.
    assert got_causal[6] == 0
    assert got_causal[7] == 0
    # Small exact range.
    assert got_causal[4] == 1
    assert got_causal[3] == 15
    # Log-spaced range starts at max_exact=16 and caps at num_buckets-1=31.
    assert got_causal[2] == 16
    assert got_causal[1] == 31
    assert got_causal[0] == 31

    # Bidirectional (encoder): half buckets = 16, max_exact = 8
    rel_bi = np.array([-200, -8, -1, 0, 1, 8, 200], dtype=np.int64)
    got_bi = t5_relative_position_bucket(rel_bi, bidirectional=True, num_buckets=32, max_distance=128)
    assert got_bi[3] == 0
    assert got_bi[2] == 1
    assert got_bi[1] == 8
    assert got_bi[0] == 15
    # Positive half shifted by +16.
    assert got_bi[4] == 17
    assert got_bi[5] == 24
    assert got_bi[6] == 31

    with pytest.raises(ValueError, match="num_buckets"):
        t5_relative_position_bucket(np.array([0]), num_buckets=0)
    with pytest.raises(ValueError, match="max_distance"):
        t5_relative_position_bucket(np.array([0]), max_distance=0)


def test_t5_relative_position_bias_shape_and_offset() -> None:
    rng = np.random.default_rng(7)
    bias_table = rng.standard_normal((32, 4)).astype(F)
    full = t5_relative_position_bias(5, 5, bias_table, bidirectional=False)
    assert full.shape == (4, 5, 5)
    for pos in range(5):
        step = t5_relative_position_bias(1, pos + 1, bias_table, bidirectional=False, query_offset=pos)
        np.testing.assert_allclose(step[:, 0, :], full[:, pos, : pos + 1], atol=1e-6)


def test_rms_norm_is_bias_free_and_unit_rms() -> None:
    x = np.array([[3.0, 4.0], [-1.0, 2.0]], dtype=F)
    w = np.ones(2, dtype=F)
    y = rms_norm(x, w)
    rms = np.sqrt(np.mean(y * y, axis=-1))
    np.testing.assert_allclose(rms, np.ones(2, dtype=F), atol=1e-5)


@pytest.mark.parametrize("is_gated_act,activation", [(False, "relu"), (True, "gelu")])
def test_t5_encode_decode_numerical_equivalence(is_gated_act: bool, activation: str) -> None:
    rng = np.random.default_rng(123 if not is_gated_act else 456)
    model = _make_t5(rng, is_gated_act=is_gated_act, activation=activation)
    src_ids = [3, 7, 11, 5, 1]
    dec_ids = [0, 4, 9, 2, 12]

    enc = model.encode(src_ids)
    cross_cache = model.build_cross_cache(enc)
    full_logits, full_hidden = model.decode_sequence(dec_ids, cross_cache)

    self_cache = SelfAttentionKVCache()
    step_logits = []
    step_hidden = []
    for pos, tok in enumerate(dec_ids):
        lg, hd = model.decode_step(tok, pos, cross_cache, self_cache)
        step_logits.append(lg)
        step_hidden.append(hd)

    np.testing.assert_allclose(np.stack(step_hidden), full_hidden, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.stack(step_logits), full_logits, rtol=1e-5, atol=1e-5)

    out = model.greedy_decode(src_ids, max_new_tokens=5)
    assert len(out) <= 5
    assert all(0 <= t < model.config.vocab_size for t in out)


def test_bart_encode_decode_numerical_equivalence() -> None:
    rng = np.random.default_rng(2026)
    model = _make_bart_or_nllb(
        rng,
        arch="bart",
        normalize_before=False,
        scale_embedding=False,
        activation="gelu",
        sinusoidal=False,
    )
    src_ids = [0, 5, 9, 13, 2]
    dec_ids = [2, 0, 7, 14, 3]

    enc = model.encode(src_ids)
    cross_cache = model.build_cross_cache(enc)
    full_logits, full_hidden = model.decode_sequence(dec_ids, cross_cache)

    self_cache = SelfAttentionKVCache()
    step_logits = []
    step_hidden = []
    for pos, tok in enumerate(dec_ids):
        lg, hd = model.decode_step(tok, pos, cross_cache, self_cache)
        step_logits.append(lg)
        step_hidden.append(hd)

    np.testing.assert_allclose(np.stack(step_hidden), full_hidden, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.stack(step_logits), full_logits, rtol=1e-5, atol=1e-5)


def test_nllb_encode_decode_equivalence_and_forced_bos() -> None:
    rng = np.random.default_rng(3076)
    lang_map = {"eng_Latn": 35, "jpn_Jpan": 36, "fra_Latn": 37}
    model = _make_bart_or_nllb(
        rng,
        arch="m2m_100",
        normalize_before=True,
        scale_embedding=True,
        activation="relu",
        sinusoidal=True,
        forced_bos_token_id=35,
        lang_code_to_id=lang_map,
    )
    src_ids = [35, 6, 10, 15, 2]
    dec_ids = [2, 36, 8, 12]

    enc = model.encode(src_ids)
    cross_cache = model.build_cross_cache(enc)
    full_logits, full_hidden = model.decode_sequence(dec_ids, cross_cache)

    self_cache = SelfAttentionKVCache()
    step_logits = []
    step_hidden = []
    for pos, tok in enumerate(dec_ids):
        lg, hd = model.decode_step(tok, pos, cross_cache, self_cache)
        step_logits.append(lg)
        step_hidden.append(hd)

    np.testing.assert_allclose(np.stack(step_hidden), full_hidden, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.stack(step_logits), full_logits, rtol=1e-5, atol=1e-5)

    # Default forced BOS from config.
    assert resolve_forced_bos_token_id(model.config) == 35
    out_default = model.greedy_decode(src_ids, max_new_tokens=4)
    assert out_default[0] == 35

    # Language-code override.
    assert resolve_forced_bos_token_id(model.config, lang="jpn_Jpan") == 36
    out_ja = model.greedy_decode(src_ids, max_new_tokens=4, lang="jpn_Jpan")
    assert out_ja[0] == 36

    with pytest.raises(ValueError, match="Unknown target language code"):
        resolve_forced_bos_token_id(model.config, lang="zzz_Zzzz")


def test_cross_attention_kv_cache_and_marian_compat() -> None:
    enc = np.ones((4, 8), dtype=F)
    calls = {"k": 0, "v": 0}

    def k_proj(x: np.ndarray) -> np.ndarray:
        calls["k"] += 1
        return x * F(2.0)

    def v_proj(x: np.ndarray) -> np.ndarray:
        calls["v"] += 1
        return x * F(3.0)

    cache = CrossAttentionKVCache()
    k1, v1 = cache.get_or_compute(0, enc, k_proj, v_proj)
    k2, v2 = cache.get_or_compute(0, enc, k_proj, v_proj)
    assert calls == {"k": 1, "v": 1}
    assert k1 is k2 and v1 is v2

    layers = cache.as_marian_layers()
    ctx = Context(layers=layers, output=lambda x: x, words=None)
    wrapped = CrossAttentionKVCache.from_marian_context(ctx)
    assert len(wrapped) == 1
    assert 0 in wrapped
    np.testing.assert_array_equal(wrapped.get(0)[0], k1)
    np.testing.assert_array_equal(wrapped.get(0)[1], v1)

    cache.reset()
    assert len(cache) == 0
