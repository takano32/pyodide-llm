"""T3138.1: End-to-end wiring and state-reset regression tests for MLA, Llama 4, and RWKV-7
in `engine.modelsetup` and `engine.modelforward`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine import layers
from engine.llama4 import Llama4Config, Llama4KvCache, llama4_forward_step
from engine.mla import MlaCompressedKvCache, MlaConfig, mla_forward_step
from engine.modelforward import _LlamaForwardMixin
from engine.modelsetup import (
    MAX_CACHE_ELEMENTS,
    STATEFUL_LAYERS,
    llama4_caches,
    mla_caches,
    rwkv7_states,
)
from engine.plan import ATTENTION
from engine.rwkv7 import Rwkv7Config, Rwkv7Snapshot, Rwkv7State, rwkv7_forward_step


def _base_mixin_attrs(
    model: Any,
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    vocab_size: int,
    layer_norm: bool = False,
    rms_norm_eps: float = 1e-5,
    seed: int = 3138,
) -> np.random.Generator:
    rng = np.random.default_rng(seed)
    model.dim = dim
    model.n_layers = n_layers
    model.n_heads = n_heads
    model.n_kv_heads = n_kv_heads
    model.head_size = head_size
    model.seq_len = seq_len
    model.rms_norm_eps = rms_norm_eps
    model.layer_norm = layer_norm
    model.gated_ffn = True
    model.activation = layers.silu
    model.stateful = None
    model.partly = False
    model.turned = lambda x: x
    model.rotated = None
    model.positions = None
    model.per_layer_table = None
    model.gated_residual = None
    model.hc_attn_norm = None
    model.parallel_residual = False
    model.clip_qkv = 0.0
    model.value_norm = False
    model.sparse_attn = None
    model.indexer_q = None
    model.indexer_k = None
    model.indexer_k_cache = None
    model.score_softcap = 0.0
    model.attn_sinks = None
    model.wg = None
    model.head_gate = None
    model.rms_att_sub_weight = None
    model.rms_att_post_weight = None
    model.rms_ffn_sub_weight = None
    model.rms_ffn_post_weight = None
    model.bo = None
    model.bq = None
    model.bk = None
    model.bv = None
    model.b1 = None
    model.b2 = None
    model.ln_att_bias = None
    model.ln_ffn_bias = None
    model.ln_final_bias = None
    model.moe = None
    model.ngram_ple = None
    model.ngram_ple_table = None
    model.ple_conv_state = None
    model._ple_layer_map = {}
    model._forward_tokens = []
    model.layer_scale = None
    model.logit_scale = 1.0
    model.softcap = 0.0
    model.local_cis = None
    model.q_norm = None
    model.k_norm = None
    model.token_embedding_table = (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32)
    model.embedding = lambda tok: model.token_embedding_table[int(tok)].copy()
    return rng


def _make_layer_facts(
    n_layers: int,
    *,
    kind: str,
    head_size: int,
    n_kv_heads: int,
    rope: bool = True,
) -> list[dict[str, Any]]:
    return [
        {
            "kind": kind,
            "place": i,
            "wide": False,
            "double": False,
            "stack": i,
            "ffn": i,
            "head": head_size,
            "kept": i,
            "reads": i,
            "local": False,
            "window": 0,
            "kv_heads": n_kv_heads,
            "rope": rope,
        }
        for i in range(n_layers)
    ]


# ---------------------------------------------------------------------------
# T3138.1.1: DeepSeek MLA wiring tests
# ---------------------------------------------------------------------------


def _make_mla_layer_weights(cfg: MlaConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    q_total = cfg.n_heads * cfg.qk_head_dim
    weights: dict[str, np.ndarray] = {
        "w_dkv": (rng.standard_normal((cfg.kv_lora_rank, cfg.dim)) * 0.15).astype(np.float32),
        "kv_a_norm": (rng.standard_normal((cfg.kv_lora_rank,)) * 0.1 + 1.0).astype(np.float32),
        "w_kr": (rng.standard_normal((cfg.qk_rope_head_dim, cfg.dim)) * 0.15).astype(np.float32),
        "w_uk": (rng.standard_normal((cfg.n_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank)) * 0.15).astype(np.float32),
        "w_uv": (rng.standard_normal((cfg.n_heads, cfg.v_head_dim, cfg.kv_lora_rank)) * 0.15).astype(np.float32),
        "w_o": (rng.standard_normal((cfg.dim, cfg.n_heads * cfg.v_head_dim)) * 0.15).astype(np.float32),
    }
    if cfg.q_lora_rank is not None:
        weights["w_dq"] = (rng.standard_normal((cfg.q_lora_rank, cfg.dim)) * 0.15).astype(np.float32)
        weights["q_a_norm"] = (rng.standard_normal((cfg.q_lora_rank,)) * 0.1 + 1.0).astype(np.float32)
        weights["w_uq"] = (rng.standard_normal((q_total, cfg.q_lora_rank)) * 0.15).astype(np.float32)
    else:
        weights["w_q"] = (rng.standard_normal((q_total, cfg.dim)) * 0.15).astype(np.float32)
    return weights


class _MiniMlaModel(_LlamaForwardMixin):
    def __init__(
        self,
        cfg: MlaConfig,
        *,
        n_layers: int = 2,
        hidden_dim: int = 12,
        vocab_size: int = 10,
        absorbed: bool = False,
        allocate_cache: bool = True,
        use_dict_cfg: bool = True,
        seed: int = 31381,
    ) -> None:
        rng = _base_mixin_attrs(
            self,
            dim=cfg.dim,
            n_layers=n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_heads,
            head_size=cfg.qk_head_dim,
            seq_len=cfg.max_seq_len,
            vocab_size=vocab_size,
            rms_norm_eps=cfg.rms_norm_eps,
            seed=seed,
        )
        self.key_cache = None
        self.value_cache = None
        self.freq_cis_real = None
        self.freq_cis_imag = None

        self.rms_att_weight = (rng.standard_normal((n_layers, cfg.dim)) * 0.1 + 1.0).astype(np.float32)
        self.rms_ffn_weight = (rng.standard_normal((n_layers, cfg.dim)) * 0.1 + 1.0).astype(np.float32)
        self.rms_final_weight = (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32)
        self.w1 = (rng.standard_normal((n_layers, hidden_dim, cfg.dim)) * 0.15).astype(np.float32)
        self.w2 = (rng.standard_normal((n_layers, cfg.dim, hidden_dim)) * 0.15).astype(np.float32)
        self.w3 = (rng.standard_normal((n_layers, hidden_dim, cfg.dim)) * 0.15).astype(np.float32)
        self.wcls = (rng.standard_normal((vocab_size, cfg.dim)) * 0.15).astype(np.float32)

        self.layers = _make_layer_facts(n_layers, kind="mla", head_size=cfg.qk_head_dim, n_kv_heads=cfg.n_heads)
        self.mla_weights = [_make_mla_layer_weights(cfg, rng) for _ in range(n_layers)]
        if use_dict_cfg:
            self.mla: Any = {
                "dim": cfg.dim,
                "n_heads": cfg.n_heads,
                "kv_lora_rank": cfg.kv_lora_rank,
                "qk_nope_head_dim": cfg.qk_nope_head_dim,
                "qk_rope_head_dim": cfg.qk_rope_head_dim,
                "v_head_dim": cfg.v_head_dim,
                "q_lora_rank": cfg.q_lora_rank,
                "rope_theta": cfg.rope_theta,
                "rms_norm_eps": cfg.rms_norm_eps,
                "max_seq_len": cfg.max_seq_len,
                "absorbed": absorbed,
                "layers": list(range(n_layers)),
            }
        else:
            self.mla = cfg
            self.mla_absorbed = absorbed

        self.mla_cache = mla_caches(self.mla, n_layers, max_seq_len=cfg.max_seq_len)["mla_cache"] if allocate_cache else None


def test_mla_caches_allocation_and_validation() -> None:
    assert set(STATEFUL_LAYERS) == {"linear", "convolution"}

    out = mla_caches({"kv_lora_rank": 8, "qk_rope_head_dim": 4, "max_seq_len": 32}, layers=2, dtype="float16")
    cache = out["mla_cache"]
    assert isinstance(cache, MlaCompressedKvCache)
    assert cache.n_layers == 2
    assert cache.max_seq_len == 32
    assert cache.slot_dim == 12
    assert cache.dtype is np.float16

    cfg = MlaConfig(dim=16, n_heads=2, kv_lora_rank=6, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, max_seq_len=16)
    out2 = mla_caches(cfg, layers=3)
    assert out2["mla_cache"].n_layers == 3
    assert out2["mla_cache"].max_seq_len == 16
    assert out2["mla_cache"].dtype is np.float32

    with pytest.raises(TypeError, match="mapping"):
        mla_caches(["bad"], 1)  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="kv_lora_rank"):
        mla_caches({"qk_rope_head_dim": 4}, 1)
    with pytest.raises(ValueError, match="even"):
        mla_caches({"kv_lora_rank": 4, "qk_rope_head_dim": 3}, 1)
    with pytest.raises(ValueError, match="Unsupported MLA cache dtype"):
        mla_caches({"kv_lora_rank": 4, "qk_rope_head_dim": 4}, 1, dtype="int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exceeds maximum"):
        mla_caches({"kv_lora_rank": 1024, "qk_rope_head_dim": 1024}, layers=1, max_seq_len=MAX_CACHE_ELEMENTS)


@pytest.mark.parametrize("q_lora_rank", [None, 6])
def test_mla_end_to_end_parity_absorbed_and_reset(q_lora_rank: int | None) -> None:
    cfg = MlaConfig(
        dim=16,
        n_heads=2,
        kv_lora_rank=6,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        q_lora_rank=q_lora_rank,
        max_seq_len=16,
    )
    model_exp = _MiniMlaModel(cfg, n_layers=2, absorbed=False, allocate_cache=True, seed=31381)
    model_abs = _MiniMlaModel(cfg, n_layers=2, absorbed=True, allocate_cache=False, use_dict_cfg=False, seed=31381)

    tokens = [1, 4, 2, 7]
    ref_cache = MlaCompressedKvCache(2, cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
    first_pass_logits: list[np.ndarray] = []

    for pos, tok in enumerate(tokens):
        logits_exp = model_exp.forward(tok, pos)
        logits_abs = model_abs.forward(tok, pos)
        assert isinstance(model_abs.mla_cache, MlaCompressedKvCache)

        # Reference step using mla_forward_step directly
        x = model_exp.embedding(tok)
        for layer_idx in range(2):
            xb = layers.rmsnorm(x, model_exp.rms_att_weight[layer_idx], cfg.rms_norm_eps)
            attn_out = mla_forward_step(xb, pos, layer_idx, cfg, model_exp.mla_weights[layer_idx], ref_cache, absorbed=False)
            x = x + attn_out
            xf = layers.rmsnorm(x, model_exp.rms_ffn_weight[layer_idx], cfg.rms_norm_eps)
            x = x + (model_exp.w2[layer_idx] @ (layers.silu(model_exp.w1[layer_idx] @ xf) * (model_exp.w3[layer_idx] @ xf)))
        ref_logits = model_exp.wcls @ layers.rmsnorm(x, model_exp.rms_final_weight, cfg.rms_norm_eps)

        np.testing.assert_allclose(logits_exp, ref_logits, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(logits_abs, logits_exp, rtol=1e-5, atol=1e-5)
        first_pass_logits.append(logits_exp.copy())

    # State reset at pos == 0 must reproduce identical logits
    for pos, tok in enumerate(tokens):
        replay = model_exp.forward(tok, pos)
        np.testing.assert_allclose(replay, first_pass_logits[pos], rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# T3138.1.2: Llama 4 wiring tests
# ---------------------------------------------------------------------------


def _make_llama4_model_weights(cfg: Llama4Config, rng: np.random.Generator) -> dict[str, Any]:
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    layer_list: list[dict[str, np.ndarray]] = []
    for layer_idx in range(cfg.n_layers):
        lw: dict[str, np.ndarray] = {
            "att_norm": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
            "wq": (rng.standard_normal((q_dim, cfg.dim)) * 0.15).astype(np.float32),
            "wk": (rng.standard_normal((kv_dim, cfg.dim)) * 0.15).astype(np.float32),
            "wv": (rng.standard_normal((kv_dim, cfg.dim)) * 0.15).astype(np.float32),
            "wo": (rng.standard_normal((cfg.dim, q_dim)) * 0.15).astype(np.float32),
            "ffn_norm": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
        }
        if cfg.moe_layers[layer_idx]:
            lw["router_weight"] = (rng.standard_normal((cfg.n_experts, cfg.dim)) * 0.15).astype(np.float32)
            lw["expert_w1"] = (rng.standard_normal((cfg.n_experts, cfg.expert_dim, cfg.dim)) * 0.12).astype(np.float32)
            lw["expert_w2"] = (rng.standard_normal((cfg.n_experts, cfg.dim, cfg.expert_dim)) * 0.12).astype(np.float32)
            lw["expert_w3"] = (rng.standard_normal((cfg.n_experts, cfg.expert_dim, cfg.dim)) * 0.12).astype(np.float32)
            lw["shared_w1"] = (rng.standard_normal((cfg.shared_dim, cfg.dim)) * 0.12).astype(np.float32)
            lw["shared_w2"] = (rng.standard_normal((cfg.dim, cfg.shared_dim)) * 0.12).astype(np.float32)
            lw["shared_w3"] = (rng.standard_normal((cfg.shared_dim, cfg.dim)) * 0.12).astype(np.float32)
        else:
            lw["w1"] = (rng.standard_normal((cfg.dense_dim, cfg.dim)) * 0.12).astype(np.float32)
            lw["w2"] = (rng.standard_normal((cfg.dim, cfg.dense_dim)) * 0.12).astype(np.float32)
            lw["w3"] = (rng.standard_normal((cfg.dense_dim, cfg.dim)) * 0.12).astype(np.float32)
        layer_list.append(lw)
    return {
        "embed_tokens": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.2).astype(np.float32),
        "layers": layer_list,
        "final_norm": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
        "lm_head": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.15).astype(np.float32),
    }


class _MiniLlama4Model(_LlamaForwardMixin):
    def __init__(
        self,
        cfg: Llama4Config,
        weights: dict[str, Any],
        *,
        allocate_cache: bool = True,
        use_dict_cfg: bool = False,
    ) -> None:
        _base_mixin_attrs(
            self,
            dim=cfg.dim,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_size=cfg.head_dim,
            seq_len=cfg.max_seq_len,
            vocab_size=cfg.vocab_size,
            rms_norm_eps=cfg.rms_norm_eps,
            seed=31382,
        )
        self.key_cache = None
        self.value_cache = None
        self.freq_cis_real = None
        self.freq_cis_imag = None
        self.token_embedding_table = weights["embed_tokens"]
        self.embedding = lambda tok: self.token_embedding_table[int(tok)].copy()
        self.rms_final_weight = weights["final_norm"]
        self.wcls = weights["lm_head"]
        self.layers = _make_layer_facts(cfg.n_layers, kind="llama4", head_size=cfg.head_dim, n_kv_heads=cfg.n_kv_heads)
        self.llama4: Any = (
            {
                "dim": cfg.dim,
                "n_layers": cfg.n_layers,
                "n_heads": cfg.n_heads,
                "n_kv_heads": cfg.n_kv_heads,
                "head_dim": cfg.head_dim,
                "vocab_size": cfg.vocab_size,
                "max_seq_len": cfg.max_seq_len,
                "rope_theta": cfg.rope_theta,
                "rms_norm_eps": cfg.rms_norm_eps,
                "attention_chunk_size": cfg.attention_chunk_size,
                "nope_layers": cfg.nope_layers,
                "use_temperature_tuning": cfg.use_temperature_tuning,
                "floor_scale": cfg.floor_scale,
                "attn_scale": cfg.attn_scale,
                "use_qk_norm": cfg.use_qk_norm,
                "n_experts": cfg.n_experts,
                "top_k": cfg.top_k,
                "expert_dim": cfg.expert_dim,
                "shared_dim": cfg.shared_dim,
                "dense_dim": cfg.dense_dim,
                "moe_layers": cfg.moe_layers,
                "router_act": cfg.router_act,
                "norm_topk_prob": cfg.norm_topk_prob,
            }
            if use_dict_cfg
            else cfg
        )
        self.llama4_weights = weights["layers"]
        self.llama4_cache = llama4_caches(cfg)["llama4_cache"] if allocate_cache else None


def test_llama4_caches_allocation_and_validation() -> None:
    out = llama4_caches({"n_layers": 2, "num_key_value_heads": 2, "head_dim": 8, "max_seq_len": 16})
    cache = out["llama4_cache"]
    assert isinstance(cache, Llama4KvCache)
    assert cache.k.shape == (2, 16, 2, 8)
    assert cache.v.shape == (2, 16, 2, 8)

    with pytest.raises(TypeError, match="mapping"):
        llama4_caches(["bad"])  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="n_kv_heads"):
        llama4_caches({"n_layers": 2, "head_dim": 8})
    with pytest.raises(ValueError, match="even"):
        llama4_caches({"n_layers": 2, "n_kv_heads": 2, "head_dim": 7})
    with pytest.raises(ValueError, match="exceeds maximum"):
        llama4_caches({"n_layers": 4, "n_kv_heads": 8, "head_dim": 64, "max_seq_len": MAX_CACHE_ELEMENTS})


def test_llama4_end_to_end_parity_and_state_reset() -> None:
    cfg = Llama4Config(
        dim=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        vocab_size=12,
        max_seq_len=16,
        attention_chunk_size=2,
        nope_layers=(False, True),
        use_temperature_tuning=True,
        floor_scale=2.0,
        attn_scale=0.25,
        use_qk_norm=True,
        n_experts=4,
        top_k=2,
        expert_dim=8,
        shared_dim=8,
        dense_dim=12,
        moe_layers=(True, False),
    )
    rng = np.random.default_rng(31382)
    weights = _make_llama4_model_weights(cfg, rng)

    model = _MiniLlama4Model(cfg, weights, allocate_cache=True)
    model_lazy = _MiniLlama4Model(cfg, weights, allocate_cache=False, use_dict_cfg=True)
    ref_cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)

    tokens = [0, 3, 5, 2, 8]  # crosses attention_chunk_size=2 twice
    first_pass: list[np.ndarray] = []
    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
        logits_lazy = model_lazy.forward(tok, pos)
        ref_logits = llama4_forward_step(tok, pos, cfg, weights, ref_cache)
        np.testing.assert_allclose(logits, ref_logits, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(logits_lazy, ref_logits, rtol=1e-6, atol=1e-6)
        first_pass.append(logits.copy())

    assert isinstance(model_lazy.llama4_cache, Llama4KvCache)

    # Reset at pos == 0 must reproduce identical logits
    for pos, tok in enumerate(tokens):
        replay = model.forward(tok, pos)
        np.testing.assert_allclose(replay, first_pass[pos], rtol=0.0, atol=0.0)


def test_llama4_attention_only_irope_and_temperature_scaling() -> None:
    """Verify Llama 4 iRoPE, chunked local attention, and temperature scaling on standard ATTENTION weights."""
    dim, n_heads, n_kv_heads, head_size, hidden_dim, seq_len, vocab_size = 8, 2, 2, 4, 8, 8, 6

    def _build(use_temperature_tuning: bool) -> _LlamaForwardMixin:
        m = _LlamaForwardMixin()
        rng = _base_mixin_attrs(
            m,
            dim=dim,
            n_layers=2,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_size=head_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            seed=31389,
        )
        m.rms_att_weight = np.ones((2, dim), dtype=np.float32)
        m.rms_ffn_weight = np.ones((2, dim), dtype=np.float32)
        m.rms_final_weight = np.ones((dim,), dtype=np.float32)
        m.wq = (rng.standard_normal((2, dim, dim)) * 0.2).astype(np.float32)
        m.wk = (rng.standard_normal((2, dim, dim)) * 0.2).astype(np.float32)
        m.wv = (rng.standard_normal((2, dim, dim)) * 0.2).astype(np.float32)
        m.wo = (rng.standard_normal((2, dim, dim)) * 0.2).astype(np.float32)
        m.w1 = (rng.standard_normal((2, hidden_dim, dim)) * 0.15).astype(np.float32)
        m.w2 = (rng.standard_normal((2, dim, hidden_dim)) * 0.15).astype(np.float32)
        m.w3 = (rng.standard_normal((2, hidden_dim, dim)) * 0.15).astype(np.float32)
        m.wcls = (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32)
        freqs = layers.rope_frequencies(head_size, 500000.0)
        angles = np.arange(seq_len, dtype=np.float64)[:, None] * freqs[None, :]
        m.freq_cis_real = np.cos(angles).astype(np.float32)
        m.freq_cis_imag = np.sin(angles).astype(np.float32)
        m.key_cache = np.zeros((2, n_kv_heads, seq_len, head_size), dtype=np.float32)
        m.value_cache = np.zeros_like(m.key_cache)
        m.layers = _make_layer_facts(2, kind=ATTENTION, head_size=head_size, n_kv_heads=n_kv_heads, rope=True)
        m.llama4 = {
            "nope_layers": (False, True),
            "attention_chunk_size": 2,
            "use_temperature_tuning": use_temperature_tuning,
            "floor_scale": 1.0,
            "attn_scale": 0.5,
            "use_qk_norm": True,
        }
        return m

    m_tuned = _build(True)
    m_plain = _build(False)
    for pos, tok in enumerate([1, 2, 3, 4]):
        out_tuned = m_tuned.forward(tok, pos)
        out_plain = m_plain.forward(tok, pos)
        assert np.all(np.isfinite(out_tuned))
        if pos >= 2:
            # At pos >= floor_scale, NoPE temperature scaling visibly changes logits
            assert not np.allclose(out_tuned, out_plain, atol=1e-5)


# ---------------------------------------------------------------------------
# T3138.1.3: RWKV-7 Goose wiring tests
# ---------------------------------------------------------------------------


def _make_rwkv7_model_weights(cfg: Rwkv7Config, rng: np.random.Generator) -> dict[str, Any]:
    layer_list: list[dict[str, np.ndarray]] = [
        {
            "ln1_w": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
            "ln1_b": (rng.standard_normal((cfg.dim,)) * 0.05).astype(np.float32),
            "x_r": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "x_w": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "x_k": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "x_v": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "x_a": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "x_g": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "w_r": (rng.standard_normal((cfg.dim, cfg.dim)) * 0.15).astype(np.float32),
            "w_k": (rng.standard_normal((cfg.dim, cfg.dim)) * 0.15).astype(np.float32),
            "w_v": (rng.standard_normal((cfg.dim, cfg.dim)) * 0.15).astype(np.float32),
            "w0": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "w1": (rng.standard_normal((cfg.decay_lora, cfg.dim)) * 0.15).astype(np.float32),
            "w2": (rng.standard_normal((cfg.dim, cfg.decay_lora)) * 0.15).astype(np.float32),
            "a0": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "a1": (rng.standard_normal((cfg.a_lora, cfg.dim)) * 0.15).astype(np.float32),
            "a2": (rng.standard_normal((cfg.dim, cfg.a_lora)) * 0.15).astype(np.float32),
            "g1": (rng.standard_normal((cfg.g_lora, cfg.dim)) * 0.15).astype(np.float32),
            "g2": (rng.standard_normal((cfg.dim, cfg.g_lora)) * 0.15).astype(np.float32),
            "k_k": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
            "k_a": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
            "r_k": (rng.standard_normal((cfg.n_heads, cfg.head_dim)) * 0.1).astype(np.float32),
            "ln_x_w": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
            "ln_x_b": (rng.standard_normal((cfg.dim,)) * 0.05).astype(np.float32),
            "w_o": (rng.standard_normal((cfg.dim, cfg.dim)) * 0.15).astype(np.float32),
            "ln2_w": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
            "ln2_b": (rng.standard_normal((cfg.dim,)) * 0.05).astype(np.float32),
            "ffn_x_k": (rng.standard_normal((cfg.dim,)) * 0.1).astype(np.float32),
            "ffn_key": (rng.standard_normal((cfg.ffn_dim, cfg.dim)) * 0.15).astype(np.float32),
            "ffn_value": (rng.standard_normal((cfg.dim, cfg.ffn_dim)) * 0.15).astype(np.float32),
        }
        for _ in range(cfg.n_layers)
    ]
    return {
        "embed_tokens": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.2).astype(np.float32),
        "layers": layer_list,
        "ln_out_w": (rng.standard_normal((cfg.dim,)) * 0.1 + 1.0).astype(np.float32),
        "ln_out_b": (rng.standard_normal((cfg.dim,)) * 0.05).astype(np.float32),
        "head": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.15).astype(np.float32),
    }


class _MiniRwkv7Model(_LlamaForwardMixin):
    def __init__(
        self,
        cfg: Rwkv7Config,
        weights: dict[str, Any],
        *,
        allocate_state: bool = True,
        use_dict_cfg: bool = False,
    ) -> None:
        _base_mixin_attrs(
            self,
            dim=cfg.dim,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_heads,
            head_size=cfg.head_dim,
            seq_len=32,
            vocab_size=cfg.vocab_size,
            layer_norm=True,
            rms_norm_eps=cfg.layer_norm_eps,
            seed=31383,
        )
        self.key_cache = None
        self.value_cache = None
        self.freq_cis_real = None
        self.freq_cis_imag = None
        self.token_embedding_table = weights["embed_tokens"]
        self.embedding = lambda tok: self.token_embedding_table[int(tok)].copy()
        self.rms_final_weight = weights["ln_out_w"]
        self.ln_final_bias = weights["ln_out_b"]
        self.wcls = weights["head"]
        self.layers = _make_layer_facts(cfg.n_layers, kind="rwkv7", head_size=cfg.head_dim, n_kv_heads=cfg.n_heads, rope=False)
        self.rwkv7: Any = (
            {
                "dim": cfg.dim,
                "n_layers": cfg.n_layers,
                "n_heads": cfg.n_heads,
                "head_dim": cfg.head_dim,
                "vocab_size": cfg.vocab_size,
                "ffn_dim": cfg.ffn_dim,
                "decay_lora": cfg.decay_lora,
                "a_lora": cfg.a_lora,
                "g_lora": cfg.g_lora,
                "layer_norm_eps": cfg.layer_norm_eps,
                "group_norm_eps": cfg.group_norm_eps,
                "layers": list(range(cfg.n_layers)),
            }
            if use_dict_cfg
            else cfg
        )
        self.rwkv7_weights = weights["layers"]
        if allocate_state:
            st = rwkv7_states(cfg, cfg.n_layers, cfg.dim)
            self.rwkv7_state = st["rwkv7_state"]
            self.rwkv7_att_x_prev = st["rwkv7_att_x_prev"]
            self.rwkv7_wkv_state = st["rwkv7_wkv_state"]
            self.rwkv7_ffn_x_prev = st["rwkv7_ffn_x_prev"]
        else:
            self.rwkv7_state = None


def test_rwkv7_states_allocation_and_validation() -> None:
    st = rwkv7_states({"n_heads": 2, "head_dim": 4}, layers=3, dim=8)
    state = st["rwkv7_state"]
    assert isinstance(state, Rwkv7State)
    assert state.kv_cache_bytes == 0
    assert st["rwkv7_att_x_prev"] is state.att_x_prev
    assert st["rwkv7_wkv_state"] is state.wkv_state
    assert st["rwkv7_ffn_x_prev"] is state.ffn_x_prev
    assert state.wkv_state.shape == (3, 2, 4, 4)

    with pytest.raises(TypeError, match="mapping"):
        rwkv7_states(["bad"], 1, 8)  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="head_dim"):
        rwkv7_states({"n_heads": 2}, 1, 8)
    with pytest.raises(ValueError, match="must match dim"):
        rwkv7_states({"n_heads": 2, "head_dim": 4}, 1, 16)
    with pytest.raises(ValueError, match="exceeds maximum"):
        rwkv7_states({"n_heads": 1024, "head_dim": 1024}, layers=2, dim=1024 * 1024)


def test_rwkv7_end_to_end_parity_o1_state_snapshot_and_reset() -> None:
    cfg = Rwkv7Config(
        dim=8,
        n_layers=2,
        n_heads=2,
        head_dim=4,
        vocab_size=10,
        ffn_dim=16,
        decay_lora=4,
        a_lora=4,
        g_lora=4,
    )
    rng = np.random.default_rng(31383)
    weights = _make_rwkv7_model_weights(cfg, rng)

    model = _MiniRwkv7Model(cfg, weights, allocate_state=True)
    model_lazy = _MiniRwkv7Model(cfg, weights, allocate_state=False, use_dict_cfg=True)
    ref_state = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)

    tokens = [2, 5, 1, 7, 3]
    first_pass: list[np.ndarray] = []
    initial_bytes = model.rwkv7_state.memory_bytes
    snap_bytes: bytes | None = None

    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
        logits_lazy = model_lazy.forward(tok, pos)
        ref_logits = rwkv7_forward_step(tok, cfg, weights, ref_state)

        np.testing.assert_allclose(logits, ref_logits, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(logits_lazy, ref_logits, rtol=1e-6, atol=1e-6)
        assert model.rwkv7_state.pos == pos + 1
        assert model.rwkv7_state.kv_cache_bytes == 0
        assert model.rwkv7_state.memory_bytes == initial_bytes
        first_pass.append(logits.copy())
        if pos == 1:
            snap_bytes = model.rwkv7_state.snapshot().to_bytes()

    assert isinstance(model_lazy.rwkv7_state, Rwkv7State)
    assert snap_bytes is not None

    # Restore snapshot at pos=2 and continue from token index 2
    model.rwkv7_state.restore(Rwkv7Snapshot.from_bytes(snap_bytes))
    for pos in range(2, len(tokens)):
        resumed = model.forward(tokens[pos], pos)
        np.testing.assert_allclose(resumed, first_pass[pos], rtol=1e-6, atol=1e-6)

    # Full reset at pos == 0 must reproduce identical logits
    for pos, tok in enumerate(tokens):
        replay = model.forward(tok, pos)
        np.testing.assert_allclose(replay, first_pass[pos], rtol=0.0, atol=0.0)
