"""Comprehensive unit tests for T3138.3.1, T3138.3.2, and T3138.3.3.

Covers:
- T3138.3.1: Unified hybrid linear-attention / SSM runtime abstraction
  (Mamba-2, Gated DeltaNet, RWKV-7, LFM3 short-conv) and wiring with modelsetup/modelforward.
- T3138.3.2: Sparse MoE + MLA OPFS streaming offload, LRU expert residency cache,
  router-predicted prefetch queue, memory budget enforcement, and MLA latent KV sizing.
- T3138.3.3:
  * EAGLE / Medusa self-speculative decoding with chain and tree verification
  * T314 pos-0 KV / conv / recurrent cache re-evaluation invariant checks
  * T3132 quick_gelu activation in ops / classic_ops / layers / modelforward dispatch
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.classic_ops import QUICK_GELU_SCALE
from engine.classic_ops import quick_gelu as classic_quick_gelu
from engine.kv_cache import (
    KVCache,
    check_pos0_invariants,
    reset_pos0_state,
    verify_pos0_reevaluation,
)
from engine.layers import quick_gelu as layers_quick_gelu
from engine.layout import QUICK_GELU
from engine.mamba2 import Mamba2Config
from engine.mla import MlaConfig
from engine.modelforward import _LlamaForwardMixin
from engine.modelsetup import build_stateful_runtime
from engine.moe_offload import (
    LruExpertResidencyCache,
    MlaLatentKvSizer,
    OpfsMoeOffloadRuntime,
    RouterPrefetchQueue,
)
from engine.ops import quick_gelu, resolve_activation
from engine.rwkv7 import Rwkv7Config
from engine.speculative import (
    DraftTree,
    EagleDraftHead,
    MedusaDraftHead,
    SelfSpeculativeDecoder,
    verify_draft_chain,
    verify_draft_tree,
)
from engine.stateful_runtime import (
    DEFAULT_STATEFUL_REGISTRY,
    STATEFUL_KIND_GATED_DELTANET,
    STATEFUL_KIND_LFM3_SHORT_CONV,
    STATEFUL_KIND_MAMBA2,
    STATEFUL_KIND_RWKV7,
    GatedDeltaNetStatefulLayer,
    HybridStatefulRuntime,
    Lfm3ShortConvStatefulLayer,
    Mamba2StatefulLayer,
    Rwkv7StatefulLayer,
    StatefulLayerRegistry,
    create_stateful_layer,
)

# ---------------------------------------------------------------------------
# Helpers for synthetic weights and toy models
# ---------------------------------------------------------------------------


def _make_mamba2_weights(cfg: Mamba2Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    in_dim = cfg.d_inner + cfg.conv_dim + cfg.n_heads
    return {
        "in_proj": (rng.standard_normal((in_dim, cfg.d_model)) * 0.1).astype(np.float32),
        "conv1d_weight": (rng.standard_normal((cfg.conv_dim, cfg.conv_kernel)) * 0.1).astype(np.float32),
        "conv1d_bias": np.zeros(cfg.conv_dim, dtype=np.float32),
        "dt_bias": np.zeros(cfg.n_heads, dtype=np.float32),
        "A_log": np.full(cfg.n_heads, -1.0, dtype=np.float32),
        "D": np.ones(cfg.n_heads, dtype=np.float32),
        "norm_weight": np.ones(cfg.d_inner, dtype=np.float32),
        "out_proj": (rng.standard_normal((cfg.d_model, cfg.d_inner)) * 0.1).astype(np.float32),
    }


def _make_deltanet_weights(cfg: dict[str, Any], dim: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    kh, vh, kd, vd, conv = cfg["key_heads"], cfg["value_heads"], cfg["key_dim"], cfg["value_dim"], cfg["conv"]
    keys = kh * kd
    vals = vh * vd
    qkv = 2 * keys + vals
    return {
        "wqkv": (rng.standard_normal((qkv, dim)) * 0.1).astype(np.float32),
        "conv": (rng.standard_normal((conv, qkv)) * 0.1).astype(np.float32),
        "wb": (rng.standard_normal((vh, dim)) * 0.1).astype(np.float32),
        "wa": (rng.standard_normal((vh, dim)) * 0.1).astype(np.float32),
        "dt_bias": np.zeros(vh, dtype=np.float32),
        "decay": np.full(vh, -0.5, dtype=np.float32),
        "delta_norm": np.ones(vd, dtype=np.float32),
        "wz": (rng.standard_normal((vals, dim)) * 0.1).astype(np.float32),
        "wout": (rng.standard_normal((dim, vals)) * 0.1).astype(np.float32),
    }


def _make_rwkv7_weights(cfg: Rwkv7Config, rng: np.random.Generator) -> dict[str, np.ndarray]:
    d = cfg.dim
    return {
        "ln1_w": np.ones(d, dtype=np.float32),
        "ln1_b": np.zeros(d, dtype=np.float32),
        "x_r": np.full(d, 0.5, dtype=np.float32),
        "x_w": np.full(d, 0.5, dtype=np.float32),
        "x_k": np.full(d, 0.5, dtype=np.float32),
        "x_v": np.full(d, 0.5, dtype=np.float32),
        "x_a": np.full(d, 0.5, dtype=np.float32),
        "x_g": np.full(d, 0.5, dtype=np.float32),
        "w_r": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
        "w_k": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
        "w_v": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
        "w_o": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
        "w0": np.full(d, -1.0, dtype=np.float32),
        "w1": (rng.standard_normal((cfg.decay_lora, d)) * 0.1).astype(np.float32),
        "w2": (rng.standard_normal((d, cfg.decay_lora)) * 0.1).astype(np.float32),
        "a0": np.zeros(d, dtype=np.float32),
        "a1": (rng.standard_normal((cfg.a_lora, d)) * 0.1).astype(np.float32),
        "a2": (rng.standard_normal((d, cfg.a_lora)) * 0.1).astype(np.float32),
        "g1": (rng.standard_normal((cfg.g_lora, d)) * 0.1).astype(np.float32),
        "g2": (rng.standard_normal((d, cfg.g_lora)) * 0.1).astype(np.float32),
        "k_k": np.ones(d, dtype=np.float32),
        "k_a": np.ones(d, dtype=np.float32),
        "r_k": np.zeros((cfg.n_heads, cfg.head_dim), dtype=np.float32),
        "ln_x_w": np.ones(d, dtype=np.float32),
        "ln_x_b": np.zeros(d, dtype=np.float32),
    }


def _make_lfm3_weights(dim: int, taps: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "win": (rng.standard_normal((3 * dim, dim)) * 0.1).astype(np.float32),
        "conv": (rng.standard_normal((taps, dim)) * 0.1).astype(np.float32),
        "wout": (rng.standard_normal((dim, dim)) * 0.1).astype(np.float32),
    }


class _ToyQuickGeluModel(_LlamaForwardMixin):
    """Minimal _LlamaForwardMixin harness for testing quick_gelu dispatch, stateful_runtime, and T314 pos-0."""

    def __init__(self, *, activation: str = "quick_gelu", dim: int = 8, hidden_dim: int = 12, vocab: int = 16) -> None:
        rng = np.random.default_rng(42)
        self.dim = dim
        self.n_layers = 1
        self.n_heads = 2
        self.n_kv_heads = 2
        self.seq_len = 16
        self.vocab_size = vocab
        self.rms_norm_eps = 1e-5
        self.layer_norm = False
        self.gated_ffn = True
        self.activation = activation
        self.partly = False
        self.stateful = None
        self.states: tuple[str, ...] = ()
        self.state_at = 0
        self.local_cis = None
        self.freq_cis_real = np.ones((self.seq_len, dim // 4), dtype=np.float32)
        self.freq_cis_imag = np.zeros((self.seq_len, dim // 4), dtype=np.float32)
        self.positions = None
        self.rotated = None
        self.per_layer_table = None
        self.gated_residual = None
        self.ngram_ple = None
        self.ngram_ple_table = None
        self.ple_conv_state = None
        self.layer_scale = None
        self.logit_scale = 1.0
        self.softcap = 0.0
        self.parallel_residual = False
        self.moe = None
        self.sparse_attn = None
        self.attn_sinks = None
        self.clip_qkv = 0.0
        self.value_norm = False
        self.bq = self.bk = self.bv = self.bo = None
        self.b1 = self.b2 = None
        self.wg = self.head_gate = None
        self.q_norm = self.k_norm = None
        self.rms_att_sub_weight = self.rms_att_post_weight = None
        self.rms_ffn_sub_weight = self.rms_ffn_post_weight = None
        self.ln_att_bias = self.ln_ffn_bias = self.ln_final_bias = None
        self.alibi_slopes = None
        self.attn_scale = None
        self.attn_softcap = 0.0
        self.score_softcap = 0.0
        self.window = 0
        self.layers = [
            {
                "kind": "attention",
                "place": 0,
                "stack": 0,
                "kept": 0,
                "reads": 0,
                "kv": 0,
                "head": dim // 2,
                "kv_heads": 2,
                "rope": False,
                "local": False,
                "window": 0,
                "wide": False,
                "double": False,
                "ffn": 0,
            }
        ]
        self.emb = (rng.standard_normal((vocab, dim)) * 0.2).astype(np.float32)
        self.rms_att_weight = np.ones((1, dim), dtype=np.float32)
        self.rms_ffn_weight = np.ones((1, dim), dtype=np.float32)
        self.rms_final_weight = np.ones(dim, dtype=np.float32)
        self.wq = (rng.standard_normal((1, dim, dim)) * 0.1).astype(np.float32)
        self.wk = (rng.standard_normal((1, dim, dim)) * 0.1).astype(np.float32)
        self.wv = (rng.standard_normal((1, dim, dim)) * 0.1).astype(np.float32)
        self.wo = (rng.standard_normal((1, dim, dim)) * 0.1).astype(np.float32)
        self.w1 = (rng.standard_normal((1, hidden_dim, dim)) * 0.2).astype(np.float32)
        self.w2 = (rng.standard_normal((1, dim, hidden_dim)) * 0.2).astype(np.float32)
        self.w3 = (rng.standard_normal((1, hidden_dim, dim)) * 0.2).astype(np.float32)
        self.wcls = (rng.standard_normal((vocab, dim)) * 0.2).astype(np.float32)
        self.key_cache = np.zeros((1, 2, self.seq_len, dim // 2), dtype=np.float32)
        self.value_cache = np.zeros((1, 2, self.seq_len, dim // 2), dtype=np.float32)
        self.turned = lambda v: v
        self.stateful_runtime: HybridStatefulRuntime | None = None

    def embedding(self, token: int, table: np.ndarray | None = None) -> np.ndarray:
        tbl = self.emb if table is None else table
        return tbl[int(token)].copy()


class _ToySpecTarget:
    """Deterministic toy target model with KV cache rewind and hidden states for self-speculative tests."""

    def __init__(self, vocab: int = 8, dim: int = 8, seq_len: int = 32) -> None:
        rng = np.random.default_rng(7)
        self.vocab = vocab
        self.dim = dim
        self.seq_len = seq_len
        self.stateful = None
        self.key_cache = np.zeros((1, 1, seq_len, dim), dtype=np.float32)
        self.value_cache = np.zeros((1, 1, seq_len, dim), dtype=np.float32)
        self.emb = (rng.standard_normal((vocab, dim)) * 0.5).astype(np.float32)
        self.wcls = (rng.standard_normal((vocab, dim)) * 0.5).astype(np.float32)

    def _compute_hidden(self, token: int, pos: int) -> np.ndarray:
        h = self.emb[int(token)].copy()
        if pos > 0:
            prev = self.key_cache[0, 0, :pos].mean(axis=0)
            h = np.tanh(h + 0.35 * prev).astype(np.float32)
        else:
            h = np.tanh(h).astype(np.float32)
        return h

    def forward(self, token: int, pos: int, *, return_hidden: bool = False) -> np.ndarray:
        h = self._compute_hidden(token, pos)
        self.key_cache[0, 0, pos] = h
        self.value_cache[0, 0, pos] = h
        if return_hidden:
            return h
        return (self.wcls @ h).astype(np.float32)

    def forward_many_logits(self, tokens: list[int], start_pos: int) -> list[np.ndarray]:
        return [self.forward(tok, start_pos + i) for i, tok in enumerate(tokens)]


# ---------------------------------------------------------------------------
# T3138.3.1 Tests: Unified Hybrid Stateful Runtime Abstraction
# ---------------------------------------------------------------------------


def test_stateful_registry_canonical_and_aliases() -> None:
    expected = (
        STATEFUL_KIND_GATED_DELTANET,
        STATEFUL_KIND_LFM3_SHORT_CONV,
        STATEFUL_KIND_MAMBA2,
        STATEFUL_KIND_RWKV7,
    )
    assert DEFAULT_STATEFUL_REGISTRY.kinds() == expected
    assert DEFAULT_STATEFUL_REGISTRY.resolve("mamba-2") is Mamba2StatefulLayer
    assert DEFAULT_STATEFUL_REGISTRY.resolve("linear") is GatedDeltaNetStatefulLayer
    assert DEFAULT_STATEFUL_REGISTRY.resolve("deltanet") is GatedDeltaNetStatefulLayer
    assert DEFAULT_STATEFUL_REGISTRY.resolve("rwkv-7") is Rwkv7StatefulLayer
    assert DEFAULT_STATEFUL_REGISTRY.resolve("convolution") is Lfm3ShortConvStatefulLayer
    assert DEFAULT_STATEFUL_REGISTRY.resolve("lfm3") is Lfm3ShortConvStatefulLayer

    with pytest.raises(KeyError):
        DEFAULT_STATEFUL_REGISTRY.resolve("nonexistent_ssm")

    custom = StatefulLayerRegistry()
    custom.register("my_ssm", Lfm3ShortConvStatefulLayer, aliases=("custom_conv",))
    assert custom.resolve("custom_conv") is Lfm3ShortConvStatefulLayer


def test_all_four_stateful_layers_step_reset_bytes_and_snapshot() -> None:
    rng = np.random.default_rng(123)
    dim = 8
    x0 = rng.standard_normal(dim).astype(np.float32)
    x1 = rng.standard_normal(dim).astype(np.float32)

    # 1. Mamba-2
    m_cfg = Mamba2Config(d_model=dim, n_layers=2, n_heads=2, head_dim=4, state_size=4, n_groups=1, conv_kernel=3)
    m_layer = create_stateful_layer("mamba2", m_cfg)
    mw = _make_mamba2_weights(m_cfg, rng)
    initial_bytes = m_layer.state_bytes()
    assert initial_bytes > 0
    assert m_layer.is_zeroed()
    y0_l0 = m_layer.step(0, x0, mw, pos=0)
    y0_l1 = m_layer.step(1, y0_l0, mw, pos=0)
    assert y0_l1.shape == (dim,)
    assert m_layer.pos == 1
    assert m_layer.state_bytes() == initial_bytes  # O(1) constant state
    snap = m_layer.snapshot()
    y1_l0 = m_layer.step(0, x1, mw, pos=1)
    y1_l1 = m_layer.step(1, y1_l0, mw, pos=1)
    assert m_layer.pos == 2
    m_layer.restore(snap)
    assert m_layer.pos == 1
    y1_replay = m_layer.step(1, m_layer.step(0, x1, mw, pos=1), mw, pos=1)
    np.testing.assert_allclose(y1_l1, y1_replay, atol=1e-6)
    with pytest.raises(ValueError):
        m_layer.step(0, x0, mw, pos=5)
    m_layer.reset()
    assert m_layer.is_zeroed()

    # 2. Gated DeltaNet
    d_cfg = {"key_heads": 2, "value_heads": 2, "key_dim": 4, "value_dim": 4, "conv": 3, "norm_gate": "sigmoid"}
    d_layer = create_stateful_layer("linear", d_cfg, n_layers=1, dim=dim)
    dw = _make_deltanet_weights(d_cfg, dim, rng)
    assert d_layer.state_bytes() > 0
    d_out0 = d_layer.step(0, x0, dw, pos=0)
    d_out1 = d_layer.step(0, x1, dw, pos=1)
    assert d_out0.shape == (dim,) and d_out1.shape == (dim,)
    assert not d_layer.is_zeroed()
    d_out0_again = d_layer.step(0, x0, dw, pos=0)  # pos=0 resets state
    np.testing.assert_allclose(d_out0, d_out0_again, atol=1e-6)

    # 3. RWKV-7
    r_cfg = Rwkv7Config(dim=dim, n_layers=1, n_heads=2, head_dim=4, vocab_size=16, ffn_dim=16, decay_lora=4, a_lora=4, g_lora=4)
    r_layer = create_stateful_layer("rwkv7", r_cfg)
    rw = _make_rwkv7_weights(r_cfg, rng)
    r_out0 = r_layer.step(0, x0, rw, pos=0)
    assert r_out0.shape == (dim,)
    assert r_layer.state_bytes() > 0
    r_layer.reset()
    assert r_layer.is_zeroed()

    # 4. LFM3 short-conv
    l_cfg = {"taps": 3}
    l_layer = create_stateful_layer("lfm3_short_conv", l_cfg, n_layers=1, dim=dim)
    lw = _make_lfm3_weights(dim, taps=3, rng=rng)
    l_out0 = l_layer.step(0, x0, lw, pos=0)
    l_out1 = l_layer.step(0, x1, lw, pos=1)
    assert l_out0.shape == (dim,) and l_out1.shape == (dim,)
    assert l_layer.state_bytes() == (3 - 1) * dim * 4
    l_out0_repeat = l_layer.step(0, x0, lw, pos=0)
    np.testing.assert_allclose(l_out0, l_out0_repeat, atol=1e-6)


def test_build_stateful_runtime_and_modelforward_wiring() -> None:
    rng = np.random.default_rng(99)
    dim = 8
    rt = build_stateful_runtime(
        {
            "mamba2": {"n_heads": 2, "head_dim": 4, "state_size": 4, "conv_kernel": 3},
            "convolution": {"taps": 3},
        },
        dim=dim,
        n_layers=1,
    )
    assert isinstance(rt, HybridStatefulRuntime)
    assert "mamba2" in rt and "lfm3_short_conv" in rt
    assert rt.state_bytes() > 0
    assert rt.is_zeroed()

    lw = _make_lfm3_weights(dim, taps=3, rng=rng)
    rt.step("lfm3_short_conv", 0, rng.standard_normal(dim).astype(np.float32), lw, pos=0)
    assert not rt.is_zeroed()

    model = _ToyQuickGeluModel(dim=dim)
    model.stateful_runtime = rt
    assert model.stateful_runtime_bytes() == rt.state_bytes()
    # Running pos=0 on model must automatically reset stateful_runtime
    model.forward(1, 0)
    assert rt.is_zeroed()


# ---------------------------------------------------------------------------
# T3138.3.2 Tests: Sparse MoE + MLA OPFS Offload & Active-Expert Prefetch
# ---------------------------------------------------------------------------


def test_mla_latent_kv_sizer_compression_and_budget() -> None:
    cfg = MlaConfig(
        dim=512,
        n_heads=16,
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        max_seq_len=2048,
    )
    sizer = MlaLatentKvSizer.from_config(cfg, n_layers=12, dtype="float16")
    rep = sizer.report(seq_len=1024, n_kv_heads=16, head_dim=48)
    assert rep.mla_bytes == 12 * 1024 * (64 + 16) * 2
    assert rep.gqa_baseline_bytes == 12 * 1024 * 2 * 16 * 48 * 2
    assert rep.compression_ratio > 0.90
    assert rep.bytes_saved == rep.gqa_baseline_bytes - rep.mla_bytes
    assert sizer.max_seq_len_for_budget(rep.mla_bytes) == 1024

    q8_sizer = MlaLatentKvSizer(12, 64, 16, dtype="q8_0")
    assert q8_sizer.mla_bytes(1024) < rep.mla_bytes


def test_lru_expert_residency_cache_eviction_pinning_and_budget() -> None:
    cache = LruExpertResidencyCache(budget_bytes=300)
    cache.put(0, 0, "e0", 100)
    cache.put(0, 1, "e1", 100)
    cache.put(0, 2, "e2", 100)
    assert cache.used_bytes == 300
    # Touch (0, 0) so (0, 1) becomes LRU
    assert cache.get(0, 0) == "e0"
    evicted = cache.put(0, 3, "e3", 100)
    assert evicted == [(0, 1)]
    assert not cache.contains(0, 1)
    assert cache.contains(0, 0) and cache.contains(0, 3)
    assert cache.evictions == 1

    # Pinning prevents eviction
    cache.clear()
    cache.put(0, 0, "pinned0", 200, pinned=True)
    cache.put(0, 1, "unpinned1", 100, pinned=False)
    evicted2 = cache.put(0, 2, "e2", 100)
    assert evicted2 == [(0, 1)]
    assert cache.contains(0, 0)
    with pytest.raises(MemoryError):
        cache.put(0, 3, "too_big_for_remaining", 150)
    with pytest.raises(MemoryError):
        cache.put(0, 4, "too_big_total", 350)


def test_opfs_moe_offload_runtime_prefetch_and_budget_enforcement() -> None:
    sizer = MlaLatentKvSizer(n_layers=2, kv_lora_rank=32, qk_rope_head_dim=16, dtype="float16")
    mla_b = sizer.mla_bytes(seq_len=64)  # 2 * 64 * 48 * 2 = 12,288 B
    expert_sz = 4096
    total_budget = mla_b + 3 * expert_sz  # room for exactly 3 resident experts

    load_log: list[tuple[int, int]] = []

    def fake_opfs_loader(layer_idx: int, expert_idx: int) -> tuple[np.ndarray, int]:
        load_log.append((layer_idx, expert_idx))
        return np.full(expert_sz // 4, float(layer_idx * 100 + expert_idx), dtype=np.float32), expert_sz

    rt = OpfsMoeOffloadRuntime(
        total_budget_bytes=total_budget,
        mla_sizer=sizer,
        seq_len=64,
        loader=fake_opfs_loader,
    )
    plan = rt.plan(expert_size_bytes=expert_sz, top_k=2)
    assert plan.mla_kv_bytes == mla_b
    assert plan.max_resident_experts == 3
    assert plan.fits_active_topk

    # Predict active experts for layer 0 (experts 2 and 5 have highest logits; 1 is prefetch_extra)
    logits = np.array([0.1, 1.5, 4.0, -1.0, 0.2, 3.0], dtype=np.float32)
    preds = rt.predict_and_enqueue(0, logits, top_k=2, prefetch_extra=1)
    assert [eid for eid, _ in preds] == [2, 5, 1]
    loaded = rt.drain_prefetch()
    assert loaded == [(0, 2), (0, 5), (0, 1)]
    assert rt.total_resident_bytes() <= total_budget

    # Acquiring prefetched experts should hit cache without additional OPFS reads
    reads_before = rt.opfs_reads
    w2 = rt.acquire_expert(0, 2)
    w5 = rt.acquire_expert(0, 5)
    assert float(w2[0]) == 2.0 and float(w5[0]) == 5.0
    assert rt.opfs_reads == reads_before
    assert rt.cache.prefetch_hits == 2

    # Acquiring uncached expert streams on demand and evicts LRU within budget
    w3 = rt.acquire_expert(0, 3)
    assert float(w3[0]) == 3.0
    assert rt.opfs_reads == reads_before + 1
    assert rt.total_resident_bytes() <= total_budget

    # Budget too small for MLA KV raises MemoryError
    with pytest.raises(MemoryError):
        OpfsMoeOffloadRuntime(total_budget_bytes=mla_b - 1, mla_sizer=sizer, seq_len=64)

    # Queue overflow drops lowest-scored item
    q = RouterPrefetchQueue(max_queue_size=2)
    assert q.enqueue(0, 0, 0.2)
    assert q.enqueue(0, 1, 0.8)
    assert q.enqueue(0, 2, 0.5)
    assert q.dropped_overflow == 1
    assert q.pop_next().expert_idx == 1  # type: ignore[union-attr]
    assert q.pop_next().expert_idx == 2  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# T3138.3.3 Tests: Self-Speculative Decoding (EAGLE / Medusa), T314, T3132
# ---------------------------------------------------------------------------


def test_self_speculative_medusa_chain_and_tree_match_greedy_target() -> None:
    prompt = [1, 3, 2]
    max_new = 8

    # Reference greedy target-alone output
    ref_target = _ToySpecTarget()
    pos = 0
    for tok in prompt[:-1]:
        ref_target.forward(tok, pos)
        pos += 1
    cur = prompt[-1]
    expected: list[int] = []
    for _ in range(max_new):
        logits = ref_target.forward(cur, pos)
        nxt = int(np.argmax(logits))
        expected.append(nxt)
        cur = nxt
        pos += 1

    # Medusa heads: head 0 matches target's wcls, head 1 is noisy -> partial acceptance
    medusa_heads = MedusaDraftHead([ref_target.wcls, np.roll(ref_target.wcls, 1, axis=0)])

    # Chain mode
    chain_target = _ToySpecTarget()
    chain_dec = SelfSpeculativeDecoder(chain_target, medusa_heads, mode="chain", top_k=1)
    chain_out = chain_dec.generate(prompt, max_new)
    assert chain_out == expected
    assert chain_dec.stats.accepted >= 1
    assert chain_dec.stats.emitted == max_new

    # Tree mode
    tree_target = _ToySpecTarget()
    tree_dec = SelfSpeculativeDecoder(tree_target, medusa_heads, mode="tree", top_k=2, max_tree_nodes=12)
    tree_out = tree_dec.generate(prompt, max_new)
    assert tree_out == expected
    assert tree_dec.stats.accepted >= chain_dec.stats.accepted
    assert tree_dec.stats.tree_nodes_verified > 0


def test_self_speculative_eagle_chain_and_tree_match_greedy_target() -> None:
    rng = np.random.default_rng(11)
    prompt = [2, 0]
    max_new = 6

    ref_target = _ToySpecTarget()
    pos = 0
    for tok in prompt[:-1]:
        ref_target.forward(tok, pos)
        pos += 1
    cur = prompt[-1]
    expected: list[int] = []
    for _ in range(max_new):
        nxt = int(np.argmax(ref_target.forward(cur, pos)))
        expected.append(nxt)
        cur = nxt
        pos += 1

    fc = (rng.standard_normal((ref_target.dim, 2 * ref_target.dim)) * 0.2).astype(np.float32)
    eagle = EagleDraftHead(fc, ref_target.wcls, ref_target.emb, default_depth=3)

    t_chain = _ToySpecTarget()
    dec_chain = SelfSpeculativeDecoder(t_chain, eagle, mode="chain", draft_depth=3)
    assert dec_chain.generate(prompt, max_new) == expected

    t_tree = _ToySpecTarget()
    dec_tree = SelfSpeculativeDecoder(t_tree, eagle, mode="tree", top_k=2, max_tree_nodes=10, draft_depth=3)
    assert dec_tree.generate(prompt, max_new) == expected
    assert dec_tree.stats.rounds >= 1

    # Direct verify_draft_chain and verify_draft_tree checks
    t_direct = _ToySpecTarget()
    first_tok = int(np.argmax(t_direct.forward(1, 0)))
    reset_pos0_state(t_direct)
    tree = DraftTree.from_head_candidates(1, [[(first_tok, -0.1), ((first_tok + 1) % 8, -0.5)]], max_nodes=8)
    vres = verify_draft_tree(t_direct, tree, 0)
    assert vres.accepted_tokens == [first_tok]
    reset_pos0_state(t_direct)
    cres = verify_draft_chain(t_direct, 1, [first_tok], 0)
    assert cres.accepted_tokens == [first_tok]


def test_t314_pos0_kv_and_conv_cache_invariants() -> None:
    # 1. KVCache modes (fp16, q8_0)
    for mode in ("fp16", "q8_0"):
        kv = KVCache(n_layers=2, n_kv_heads=2, head_size=32, seq_len=8, mode=mode)  # type: ignore[arg-type]
        assert check_pos0_invariants(kv).ok
        k = np.ones((2, 32), dtype=np.float32)
        v = np.full((2, 32), 2.0, dtype=np.float32)
        kv.write(0, 0, k, v)
        assert not check_pos0_invariants(kv, expect_post_pos0=False).ok
        assert check_pos0_invariants(kv, expect_post_pos0=True).ok
        kv.write(0, 1, k, v)
        assert not check_pos0_invariants(kv, expect_post_pos0=True).ok
        reset_pos0_state(kv)
        assert check_pos0_invariants(kv).ok

    # 2. Full model re-evaluation at pos=0 after warmup tokens
    model = _ToyQuickGeluModel(activation="quick_gelu")
    model.conv_state = np.ones((1, 2, model.dim), dtype=np.float32)
    assert not model.check_pos0_invariants().ok
    model.reset_stateful_runtime()
    assert model.check_pos0_invariants().ok

    matched, max_diff = verify_pos0_reevaluation(model, token=3, warmup_tokens=(4, 5, 6), atol=1e-6)
    assert matched, f"pos-0 re-evaluation diverged: max_diff={max_diff}"
    assert max_diff == pytest.approx(0.0, abs=1e-6)


def test_t3132_quick_gelu_numerics_and_modelforward_dispatch() -> None:
    xs = np.array([-100.0, -5.0, -1.0, 0.0, 1.0, 5.0, 100.0], dtype=np.float32)
    out = quick_gelu(xs)
    assert out.dtype == np.float32
    assert bool(np.all(np.isfinite(out)))

    # Reference formula x * sigmoid(1.702 * x)
    x64 = xs.astype(np.float64)
    expected = (x64 / (1.0 + np.exp(np.clip(-QUICK_GELU_SCALE * x64, -80.0, 80.0)))).astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(out, classic_quick_gelu(xs))
    np.testing.assert_array_equal(out, layers_quick_gelu(xs))
    assert QUICK_GELU == "quick_gelu"
    assert resolve_activation("quick_gelu") is classic_quick_gelu

    # Verify dispatch in _LlamaForwardMixin.forward() differs from silu and matches quick_gelu callable
    m_str = _ToyQuickGeluModel(activation="quick_gelu")
    m_fn = _ToyQuickGeluModel(activation="silu")
    m_fn.activation = quick_gelu  # type: ignore[assignment]
    m_silu = _ToyQuickGeluModel(activation="silu")

    logits_str = m_str.forward(2, 0)
    logits_fn = m_fn.forward(2, 0)
    logits_silu = m_silu.forward(2, 0)
    np.testing.assert_allclose(logits_str, logits_fn, atol=1e-6)
    assert not np.allclose(logits_str, logits_silu, atol=1e-5)
