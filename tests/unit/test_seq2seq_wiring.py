"""T3085: Synthetic E2E integration tests for Seq2Seq wiring in modelsetup and worker_rpc."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from engine.modelsetup import (
    MAX_CACHE_ELEMENTS,
    STATEFUL_LAYERS,
    is_seq2seq_arch,
    reset_seq2seq_caches,
    seq2seq_cross_caches,
    seq2seq_forced_bos_token_id,
)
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
    sinusoidal_position_embeddings,
)
from engine.worker_rpc import WorkerRpcController

F = np.float32


def _make_tiny_t5(rng: np.random.Generator, *, is_gated_act: bool = True, activation: str = "gelu") -> T5Model:
    cfg = T5Config(
        vocab_size=32,
        d_model=16,
        d_kv=8,
        d_ff=24,
        num_heads=2,
        num_layers=2,
        num_decoder_layers=2,
        relative_attention_num_buckets=16,
        relative_attention_max_distance=64,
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
        rel = (
            (rng.standard_normal((cfg.relative_attention_num_buckets, cfg.num_heads)) * 0.1).astype(F)
            if with_bias
            else None
        )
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
            self_attn_norm=np.ones(cfg.d_model, dtype=F),
            self_attn=make_attn(with_bias=(i == 0)),
            ffn_norm=np.ones(cfg.d_model, dtype=F),
            ffn=make_ffn(),
        )
        for i in range(cfg.num_layers)
    ]
    dec_layers = [
        T5DecoderLayerWeights(
            self_attn_norm=np.ones(cfg.d_model, dtype=F),
            self_attn=make_attn(with_bias=(i == 0)),
            cross_attn_norm=np.ones(cfg.d_model, dtype=F),
            cross_attn=make_attn(with_bias=False),
            ffn_norm=np.ones(cfg.d_model, dtype=F),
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


def _make_tiny_bart_or_nllb(
    rng: np.random.Generator,
    *,
    arch: str = "nllb",
    normalize_before: bool = True,
    scale_embedding: bool = True,
    sinusoidal: bool = True,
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
        activation="relu" if arch == "nllb" else "gelu",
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
            weight=np.ones(cfg.d_model, dtype=F),
            bias=np.zeros(cfg.d_model, dtype=F),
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
        pos_enc = sinusoidal_position_embeddings(
            cfg.max_position_embeddings + 2, cfg.d_model, padding_idx=cfg.pad_token_id
        )
        pos_dec = pos_enc
    else:
        pos_enc = (rng.standard_normal((cfg.max_position_embeddings + 2, cfg.d_model)) * 0.02).astype(F)
        pos_dec = (rng.standard_normal((cfg.max_position_embeddings + 2, cfg.d_model)) * 0.02).astype(F)

    return BartModel(
        cfg,
        emb,
        pos_enc,
        pos_dec,
        enc_layers,
        dec_layers,
        encoder_final_norm=norm() if normalize_before else None,
        decoder_final_norm=norm() if normalize_before else None,
        final_logits_bias=(rng.standard_normal(cfg.vocab_size) * 0.01).astype(F),
    )


class TestModelsetupSeq2SeqWiring:
    def test_is_seq2seq_arch_and_stateful_layers_unchanged(self) -> None:
        for arch in ("t5", "Flan-T5", "mt5", "bart", "mbart", "nllb", "m2m_100", "marian"):
            assert is_seq2seq_arch(arch) is True
        for non_s2s in ("llama", "qwen2", "gemma", "", "  ", None):
            assert is_seq2seq_arch(non_s2s) is False
        assert set(STATEFUL_LAYERS) == {"linear", "convolution"}

    def test_seq2seq_cross_caches_allocation_and_reset(self) -> None:
        t5_caches = seq2seq_cross_caches({"arch": "flan-t5", "num_heads": 4, "d_kv": 8}, layers=3, src_len=12)
        assert isinstance(t5_caches["cross_cache"], CrossAttentionKVCache)
        assert isinstance(t5_caches["self_cache"], SelfAttentionKVCache)
        assert len(t5_caches["cross_cache"]) == 0
        assert t5_caches["cross_k"].shape == (3, 12, 32)
        assert t5_caches["cross_v"].shape == (3, 12, 32)
        assert t5_caches["cross_k"].dtype == np.float32

        # Populate caches and backing buffers, then verify reset_seq2seq_caches clears everything.
        t5_caches["cross_cache"].set(0, np.ones((4, 32), dtype=F), np.ones((4, 32), dtype=F))
        t5_caches["self_cache"].append(0, np.ones((1, 32), dtype=F), np.ones((1, 32), dtype=F))
        t5_caches["cross_k"].fill(3.5)
        t5_caches["cross_v"].fill(-2.0)

        reset_seq2seq_caches(t5_caches)
        assert len(t5_caches["cross_cache"]) == 0
        assert t5_caches["self_cache"].get(0) is None
        assert np.all(t5_caches["cross_k"] == 0.0)
        assert np.all(t5_caches["cross_v"] == 0.0)

        # BART/NLLB style using d_model + decoder_attention_heads
        bart_caches = seq2seq_cross_caches(
            {"model_type": "nllb", "d_model": 16, "decoder_attention_heads": 2}, layers=2, src_len=8
        )
        assert bart_caches["cross_k"].shape == (2, 8, 16)

    def test_seq2seq_cross_caches_guards(self) -> None:
        with pytest.raises(TypeError, match="seq2seq must be a mapping"):
            seq2seq_cross_caches("bad", layers=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported Seq2Seq architecture"):
            seq2seq_cross_caches({"arch": "llama", "d_model": 16}, layers=2)
        with pytest.raises(KeyError, match="missing required width keys"):
            seq2seq_cross_caches({"arch": "t5"}, layers=2)
        with pytest.raises(ValueError, match="divisible"):
            seq2seq_cross_caches({"arch": "bart", "d_model": 15, "decoder_attention_heads": 4}, layers=2)
        with pytest.raises(ValueError, match="exceeds maximum"):
            seq2seq_cross_caches({"kv_dim": 1024}, layers=1024, src_len=MAX_CACHE_ELEMENTS)
        with pytest.raises(TypeError, match="caches must be a mapping or cache object"):
            reset_seq2seq_caches(123)

    def test_seq2seq_forced_bos_token_id_resolution(self) -> None:
        cfg = Seq2SeqConfig(
            arch="nllb",
            vocab_size=40,
            d_model=16,
            encoder_ffn_dim=24,
            decoder_ffn_dim=24,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_layers=1,
            decoder_layers=1,
            forced_bos_token_id=7,
            lang_code_to_id={"eng_Latn": 11, "jpn_Jpan": 22},
        )
        assert seq2seq_forced_bos_token_id(cfg) == 7
        assert seq2seq_forced_bos_token_id(cfg, lang="jpn_Jpan") == 22
        assert seq2seq_forced_bos_token_id(cfg, lang="jpn_Jpan", forced_bos_token_id=33) == 33
        assert seq2seq_forced_bos_token_id({"forced_bos_token_id": 5}) == 5
        assert seq2seq_forced_bos_token_id({"lang_code_to_id": {"fr": 9}}, lang="fr") == 9
        with pytest.raises(ValueError, match="Unknown target language code"):
            seq2seq_forced_bos_token_id(cfg, lang="deu_Latn")
        with pytest.raises(ValueError, match="forced_bos_token_id must be >= 0"):
            seq2seq_forced_bos_token_id(cfg, forced_bos_token_id=-1)


class TestWorkerRpcSeq2SeqWiring:
    def test_decoder_only_default_behavior_unchanged_without_seq2seq(self) -> None:
        rpc = WorkerRpcController()
        rpc.dispatch({"type": "load", "model": {"id": "llama-tiny"}})
        rpc.lifecycle.mark_ready(1)

        gen = rpc.dispatch({"type": "generate", "max_tokens": 8})
        assert gen == {"type": "done", "epoch": 1}
        assert rpc.lifecycle.state == "ready"
        assert rpc.seq2seq_model is None
        assert rpc.seq2seq_cross_cache is None

        ack = rpc.dispatch({"type": "reset"})
        assert ack == {"type": "ack", "command": "reset", "epoch": 1}

    def test_t5_encode_decode_loop_and_cross_cache_persistence_and_reset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rng = np.random.default_rng(101)
        model = _make_tiny_t5(rng)
        src_ids = [3, 7, 11, 5, 1]
        expected = model.greedy_decode(src_ids, max_new_tokens=6)

        rpc = WorkerRpcController()
        rpc.attach_seq2seq_model(model)
        rpc.dispatch({"type": "load", "model": {"id": "flan-t5-tiny"}})
        rpc.lifecycle.mark_ready(1)

        encode_calls = 0
        orig_encode = model.encode

        def counted_encode(ids: Any) -> np.ndarray:
            nonlocal encode_calls
            encode_calls += 1
            return orig_encode(ids)

        monkeypatch.setattr(model, "encode", counted_encode)

        # 1. Initial generate encodes source once and populates Cross-Attention KV cache.
        res1 = rpc.dispatch({"type": "generate", "input_ids": src_ids, "max_tokens": 6})
        assert res1["type"] == "done"
        assert res1["epoch"] == 1
        assert res1["token_ids"] == expected
        assert res1["forced_bos_token_id"] is None
        assert res1["cross_cache_layers"] == model.config.dec_layers
        assert res1["reused_cross_cache"] is False
        assert encode_calls == 1
        assert rpc.lifecycle.state == "ready"
        assert rpc.seq2seq_cross_cache is not None
        assert len(rpc.seq2seq_cross_cache) == model.config.dec_layers

        # 2. Second generate with reuse_cross_cache=True skips encode() and matches output exactly.
        res2 = rpc.dispatch({"type": "generate", "max_tokens": 6, "reuse_cross_cache": True})
        assert res2["type"] == "done"
        assert res2["token_ids"] == expected
        assert res2["reused_cross_cache"] is True
        assert encode_calls == 1
        assert rpc.lifecycle.state == "ready"

        # 3. Reset clears Cross-Attention and Self-Attention KV caches.
        reset_res = rpc.dispatch({"type": "reset"})
        assert reset_res == {"type": "ack", "command": "reset", "epoch": 1}
        assert len(rpc.seq2seq_cross_cache) == 0
        assert rpc.seq2seq_self_cache is not None
        assert rpc.seq2seq_self_cache.get(0) is None
        assert rpc.seq2seq_encoder_hidden is None

        # 4. Reusing cross cache after reset without input_ids returns a structured error and restores ready state.
        err = rpc.dispatch({"type": "generate", "max_tokens": 6, "reuse_cross_cache": True})
        assert err["type"] == "error"
        assert "input_ids" in err["message"]
        assert rpc.lifecycle.state == "ready"

    def test_nllb_and_bart_forced_bos_token_id_control(self) -> None:
        rng = np.random.default_rng(202)
        lang_map = {"eng_Latn": 31, "jpn_Jpan": 35}
        nllb = _make_tiny_bart_or_nllb(
            rng,
            arch="nllb",
            normalize_before=True,
            scale_embedding=True,
            sinusoidal=True,
            forced_bos_token_id=31,
            lang_code_to_id=lang_map,
        )
        src_ids = [5, 8, 12, 2]
        expected_jpn = nllb.greedy_decode(src_ids, max_new_tokens=5, lang="jpn_Jpan")
        expected_eng = nllb.greedy_decode(src_ids, max_new_tokens=5, lang="eng_Latn")
        assert expected_jpn[0] == 35
        assert expected_eng[0] == 31

        rpc = WorkerRpcController()
        rpc.attach_seq2seq_model(nllb)
        rpc.dispatch({"type": "load", "model": {"id": "nllb-200-tiny"}})
        rpc.lifecycle.mark_ready(1)

        res_jpn = rpc.dispatch({"type": "generate", "input_ids": src_ids, "max_tokens": 5, "lang": "jpn_Jpan"})
        assert res_jpn["type"] == "done"
        assert res_jpn["forced_bos_token_id"] == 35
        assert res_jpn["token_ids"] == expected_jpn

        res_eng = rpc.dispatch(
            {"type": "generate", "input_ids": src_ids, "max_tokens": 5, "target_lang": "eng_Latn"}
        )
        assert res_eng["type"] == "done"
        assert res_eng["forced_bos_token_id"] == 31
        assert res_eng["token_ids"] == expected_eng

        # Explicit forced_bos_token_id override takes precedence over config default / lang.
        res_override = rpc.dispatch(
            {"type": "generate", "input_ids": src_ids, "max_tokens": 4, "forced_bos_token_id": 19}
        )
        assert res_override["type"] == "done"
        assert res_override["forced_bos_token_id"] == 19
        assert res_override["token_ids"][0] == 19

        # Unknown lang and invalid forced_bos_token_id return structured errors without wedging lifecycle.
        err_lang = rpc.dispatch({"type": "generate", "input_ids": src_ids, "lang": "unknown_Latn"})
        assert err_lang["type"] == "error"
        assert "Unknown target language code" in err_lang["message"]
        assert rpc.lifecycle.state == "ready"

        err_bos = rpc.dispatch({"type": "generate", "input_ids": src_ids, "forced_bos_token_id": -3})
        assert err_bos["type"] == "error"
        assert "forced_bos_token_id" in err_bos["message"]
        assert rpc.lifecycle.state == "ready"

        # Loading a new model clears stale cross-attention cache.
        assert rpc.seq2seq_cross_cache is not None and len(rpc.seq2seq_cross_cache) > 0
        rpc.dispatch({"type": "load", "model": {"id": "bart-tiny"}})
        assert len(rpc.seq2seq_cross_cache) == 0

    def test_custom_generate_handler_receives_seq2seq_caches_and_forced_bos(self) -> None:
        rng = np.random.default_rng(303)
        bart = _make_tiny_bart_or_nllb(
            rng,
            arch="bart",
            normalize_before=False,
            scale_embedding=False,
            sinusoidal=False,
            forced_bos_token_id=0,
        )
        rpc = WorkerRpcController()
        rpc.attach_seq2seq_model(bart)
        rpc.dispatch({"type": "load", "model": {"id": "bart-base-tiny"}})
        rpc.lifecycle.mark_ready(1)

        seen: dict[str, Any] = {}

        def custom_generate(msg: Mapping[str, Any], epoch: int) -> dict[str, Any]:
            seen["keys"] = set(msg.keys())
            seen["forced_bos"] = msg["forced_bos_token_id"]
            cross_cache = msg["seq2seq_cross_cache"]
            self_cache = msg["seq2seq_self_cache"]
            assert isinstance(cross_cache, CrossAttentionKVCache)
            assert isinstance(self_cache, SelfAttentionKVCache)
            assert len(cross_cache) == bart.config.decoder_layers
            logits, _ = bart.decode_step(bart.config.decoder_start_token_id, 0, cross_cache, self_cache)
            return {"type": "done", "epoch": epoch, "logits_shape": list(logits.shape)}

        rpc.register("generate", custom_generate)
        caller_msg = {"type": "generate", "input_ids": [0, 4, 9, 2], "max_tokens": 4}
        res = rpc.dispatch(caller_msg)
        assert res == {"type": "done", "epoch": 1, "logits_shape": [bart.config.vocab_size]}
        assert seen["forced_bos"] == 0
        # Caller message dict must not be mutated.
        assert "seq2seq_cross_cache" not in caller_msg
        assert "forced_bos_token_id" not in caller_msg
