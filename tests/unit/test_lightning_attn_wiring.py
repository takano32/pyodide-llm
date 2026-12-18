"""T3083: Integration unit tests verifying lightning_attn wiring in engine.modelsetup and engine.modelforward."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine import layers
from engine.lightning_attn import (
    LightningAttnState,
    compute_lightning_decay_slopes,
    lightning_attn_prefill,
    lightning_attn_step,
)
from engine.modelforward import _LlamaForwardMixin
from engine.modelsetup import MAX_STATE_ELEMENTS, STATEFUL_LAYERS, lightning_attn_states
from engine.plan import ATTENTION


class _MiniLightningModel(_LlamaForwardMixin):
    """Minimal _LlamaForwardMixin harness for testing Lightning Attention wiring without checkpoint I/O."""

    def __init__(
        self,
        *,
        n_layers: int = 1,
        n_heads: int = 4,
        n_kv_heads: int = 4,
        head_size: int = 4,
        hidden_dim: int = 8,
        seq_len: int = 16,
        vocab_size: int = 8,
        layer_kinds: tuple[str, ...] | None = None,
        lightning_attn: dict[str, Any] | None = None,
        lightning_slopes: np.ndarray | None = None,
        allocate_state: bool = True,
        seed: int = 3083,
    ) -> None:
        rng = np.random.default_rng(seed)
        dim = n_heads * head_size
        kv_dim = n_kv_heads * head_size

        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_size = head_size
        self.seq_len = seq_len
        self.rms_norm_eps = 1e-5
        self.layer_norm = False
        self.gated_ffn = True
        self.activation = layers.silu
        self.stateful = None
        self.partly = False
        self.turned = lambda x: x
        self.rotated = None
        self.positions = None
        self.per_layer_table = None
        self.gated_residual = None
        self.hc_attn_norm = None
        self.parallel_residual = False
        self.clip_qkv = 0.0
        self.value_norm = False
        self.sparse_attn = None
        self.indexer_q = None
        self.indexer_k = None
        self.indexer_k_cache = None
        self.score_softcap = 0.0
        self.attn_sinks = None
        self.wg = None
        self.head_gate = None
        self.rms_att_sub_weight = None
        self.rms_att_post_weight = None
        self.rms_ffn_sub_weight = None
        self.rms_ffn_post_weight = None
        self.bo = None
        self.bq = None
        self.bk = None
        self.bv = None
        self.b1 = None
        self.b2 = None
        self.ln_att_bias = None
        self.ln_ffn_bias = None
        self.ln_final_bias = None
        self.moe = None
        self.ngram_ple = None
        self.ngram_ple_table = None
        self.ple_conv_state = None
        self._ple_layer_map: dict[int, int] = {}
        self._forward_tokens: list[int] = []
        self.layer_scale = None
        self.logit_scale = 1.0
        self.softcap = 0.0
        self.local_cis = None
        self.q_norm = None
        self.k_norm = None

        self.token_embedding_table = (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32)
        self.embedding = lambda tok: self.token_embedding_table[int(tok)].copy()
        self.freq_cis_real = np.ones((seq_len, head_size // 2), dtype=np.float32)
        self.freq_cis_imag = np.zeros((seq_len, head_size // 2), dtype=np.float32)

        self.rms_att_weight = np.ones((n_layers, dim), dtype=np.float32)
        self.rms_ffn_weight = np.ones((n_layers, dim), dtype=np.float32)
        self.rms_final_weight = np.ones((dim,), dtype=np.float32)

        self.wq = (rng.standard_normal((n_layers, dim, dim)) * 0.15).astype(np.float32)
        self.wk = (rng.standard_normal((n_layers, kv_dim, dim)) * 0.15).astype(np.float32)
        self.wv = (rng.standard_normal((n_layers, kv_dim, dim)) * 0.15).astype(np.float32)
        self.wo = (rng.standard_normal((n_layers, dim, dim)) * 0.15).astype(np.float32)

        self.w1 = (rng.standard_normal((n_layers, hidden_dim, dim)) * 0.15).astype(np.float32)
        self.w2 = (rng.standard_normal((n_layers, dim, hidden_dim)) * 0.15).astype(np.float32)
        self.w3 = (rng.standard_normal((n_layers, hidden_dim, dim)) * 0.15).astype(np.float32)
        self.wcls = (rng.standard_normal((vocab_size, dim)) * 0.15).astype(np.float32)

        kinds = layer_kinds if layer_kinds is not None else tuple(ATTENTION for _ in range(n_layers))
        self.layers = []
        counts: dict[str, int] = {}
        for l_idx, kind in enumerate(kinds):
            place = counts.get(kind, 0)
            counts[kind] = place + 1
            self.layers.append(
                {
                    "kind": kind,
                    "place": place,
                    "wide": False,
                    "double": False,
                    "stack": l_idx,
                    "ffn": l_idx,
                    "head": head_size,
                    "kept": l_idx,
                    "reads": l_idx,
                    "local": False,
                    "window": 0,
                    "kv_heads": n_kv_heads,
                    "rope": False,
                }
            )

        self.key_cache = np.zeros((n_layers, n_kv_heads, seq_len, head_size), dtype=np.float32)
        self.value_cache = np.zeros_like(self.key_cache)

        self.lightning_attn = lightning_attn
        self.lightning_slopes = lightning_slopes
        if lightning_attn is not None and allocate_state:
            n_slots = len(lightning_attn.get("layers", ())) or n_layers
            alloc = lightning_attn_states(
                {"n_heads": n_heads, "d_k": head_size, "d_v": head_size},
                n_slots,
                dim,
            )
            self.lightning_state = alloc["lightning_state"]
        else:
            self.lightning_state = None


def test_lightning_attn_states_allocation_and_validation() -> None:
    st = lightning_attn_states({"n_heads": 4, "d_k": 8, "d_v": 6}, 3, 32)
    assert set(st) == {"lightning_state"}
    assert st["lightning_state"].shape == (3, 4, 8, 6)
    assert st["lightning_state"].dtype == np.float32
    assert not st["lightning_state"].any()

    # Existing STATEFUL_LAYERS contract must remain intact
    assert set(STATEFUL_LAYERS) == {"linear", "convolution"}

    with pytest.raises(KeyError, match="d_v"):
        lightning_attn_states({"n_heads": 4, "d_k": 8}, 1, 32)
    with pytest.raises(ValueError, match="n_heads"):
        lightning_attn_states({"n_heads": 0, "d_k": 8, "d_v": 8}, 1, 32)
    with pytest.raises(ValueError, match="exceeds maximum"):
        lightning_attn_states({"n_heads": MAX_STATE_ELEMENTS, "d_k": 2, "d_v": 2}, 1, 32)


def test_default_forward_unchanged_without_lightning_attn() -> None:
    m_plain = _MiniLightningModel(lightning_attn=None, allocate_state=False)
    m_unset = _MiniLightningModel(lightning_attn=None, allocate_state=False)
    delattr(m_unset, "lightning_attn")
    delattr(m_unset, "lightning_state")

    tokens = [1, 4, 2, 7]
    for pos, tok in enumerate(tokens):
        out_plain = m_plain.forward(tok, pos)
        out_unset = m_unset.forward(tok, pos)
        np.testing.assert_array_equal(out_plain, out_unset)


def test_forward_matches_lightning_attn_step_and_resets_at_pos_zero() -> None:
    n_heads, head_size = 4, 4
    dim = n_heads * head_size
    cfg = {"n_heads": n_heads, "d_k": head_size, "d_v": head_size, "layers": (0,)}
    model = _MiniLightningModel(
        n_layers=1,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        head_size=head_size,
        layer_kinds=("lightning_attn",),
        lightning_attn=cfg,
    )
    slopes = compute_lightning_decay_slopes(n_heads, layer_idx=0, num_layers=1)

    tokens = [2, 5, 1, 6, 3]
    ref_state: LightningAttnState | None = None
    first_pass_logits: list[np.ndarray] = []

    for pos, tok in enumerate(tokens):
        x = model.embedding(tok)
        xb = layers.rmsnorm(x, model.rms_att_weight[0], model.rms_norm_eps)
        q = (model.wq[0] @ xb).reshape(n_heads, head_size)
        k = (model.wk[0] @ xb).reshape(n_heads, head_size)
        v = (model.wv[0] @ xb).reshape(n_heads, head_size)
        ref_out, ref_state = lightning_attn_step(q, k, v, ref_state, slopes)
        ref_att = model.wo[0] @ ref_out.reshape(-1)
        x_mid = x + ref_att
        xb_ffn = layers.rmsnorm(x_mid, model.rms_ffn_weight[0], model.rms_norm_eps)
        ffn_out = model.w2[0] @ (layers.silu(model.w1[0] @ xb_ffn) * (model.w3[0] @ xb_ffn))
        ref_logits = model.wcls @ layers.rmsnorm(x_mid + ffn_out, model.rms_final_weight, model.rms_norm_eps)

        got_logits = model.forward(tok, pos)
        first_pass_logits.append(got_logits.copy())
        assert model.lightning_state is not None
        assert ref_state is not None
        np.testing.assert_allclose(got_logits, ref_logits, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(model.lightning_state[0], ref_state.kv, rtol=1e-5, atol=1e-6)

    # Confirm state mutated away from zero
    assert model.lightning_state is not None
    assert np.any(model.lightning_state[0] != 0.0)

    # Replay from pos=0 must reset state and reproduce identical logits
    for pos, tok in enumerate(tokens):
        replay_logits = model.forward(tok, pos)
        np.testing.assert_array_equal(replay_logits, first_pass_logits[pos])

    # Confirm dim matches expected
    assert model.dim == dim


def test_prefill_then_decode_state_persistence_matches_reference() -> None:
    rng = np.random.default_rng(77)
    n_heads, d_k, d_v = 4, 4, 4
    prompt_len, decode_len = 7, 4
    total_len = prompt_len + decode_len

    q = rng.standard_normal((total_len, n_heads, d_k), dtype=np.float32) * 0.3
    k = rng.standard_normal((total_len, n_heads, d_k), dtype=np.float32) * 0.3
    v = rng.standard_normal((total_len, n_heads, d_v), dtype=np.float32) * 0.3
    slopes = compute_lightning_decay_slopes(n_heads, layer_idx=1, num_layers=3)

    cfg = {"n_heads": n_heads, "d_k": d_k, "d_v": d_v, "layers": (1,)}
    model = _MiniLightningModel(
        n_layers=3,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        head_size=d_k,
        layer_kinds=(ATTENTION, "lightning_attn", ATTENTION),
        lightning_attn=cfg,
        lightning_slopes=slopes,
    )

    # Reference: chunked prefill over the full sequence
    ref_prefill_out, ref_final_state = lightning_attn_prefill(
        q[:prompt_len], k[:prompt_len], v[:prompt_len], slopes, chunk_size=3
    )
    got_prefill_out, got_prefill_state = model.lightning_attention_prefill(
        0, q[:prompt_len], k[:prompt_len], v[:prompt_len], layer_idx=1, chunk_size=3
    )
    np.testing.assert_allclose(got_prefill_out, ref_prefill_out, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_prefill_state.kv, ref_final_state.kv, rtol=1e-5, atol=1e-6)
    assert model.lightning_state is not None
    np.testing.assert_allclose(model.lightning_state[0], ref_final_state.kv, rtol=1e-5, atol=1e-6)

    # Continue decoding token-by-token from persisted state
    ref_state = ref_final_state
    for t in range(prompt_len, total_len):
        ref_t, ref_state = lightning_attn_step(q[t], k[t], v[t], ref_state, slopes)
        got_t, got_state = model.lightning_attention_prefill(
            0, q[t : t + 1], k[t : t + 1], v[t : t + 1], layer_idx=1, chunk_size=1
        )
        np.testing.assert_allclose(got_t[0], ref_t, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(got_state.kv, ref_state.kv, rtol=1e-5, atol=1e-6)


def test_gqa_and_attention_fact_config_dispatch_and_lazy_state_alloc() -> None:
    n_heads, n_kv_heads, head_size = 4, 2, 4
    # Layers configured via lightning_attn['layers'] on standard ATTENTION facts, with lazy allocation
    cfg = {"n_heads": n_heads, "d_k": head_size, "d_v": head_size, "layers": (1,)}
    model = _MiniLightningModel(
        n_layers=2,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_size=head_size,
        layer_kinds=(ATTENTION, ATTENTION),
        lightning_attn=cfg,
        allocate_state=False,
    )
    assert model.lightning_state is None
    logits0 = model.forward(1, 0)
    assert model.lightning_state is not None
    assert model.lightning_state.shape == (2, n_heads, head_size, head_size)
    assert np.isfinite(logits0).all()

    logits1 = model.forward(3, 1)
    assert np.isfinite(logits1).all()
    assert not np.any(model.lightning_state[0])
    assert np.any(model.lightning_state[1] != 0.0)
