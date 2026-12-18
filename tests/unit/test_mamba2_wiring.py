"""T3084: Integration unit tests verifying mamba2 wiring in engine.modelsetup and engine.modelforward."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine import layers
from engine.mamba2 import (
    Mamba2Config,
    Mamba2State,
    mamba2_prefill,
    mamba2_step,
)
from engine.modelforward import _LlamaForwardMixin
from engine.modelsetup import MAX_STATE_ELEMENTS, STATEFUL_LAYERS, mamba2_states
from engine.plan import ATTENTION


def _make_mamba2_weights(
    cfg: Mamba2Config,
    *,
    seed: int = 3084,
    with_bias: bool = True,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d_inner = cfg.d_inner
    conv_dim = cfg.conv_dim
    in_proj_dim = d_inner + conv_dim + cfg.n_heads
    weights: dict[str, np.ndarray] = {
        "in_proj": (rng.standard_normal((in_proj_dim, cfg.d_model)) * 0.1).astype(np.float32),
        "conv1d_weight": (rng.standard_normal((conv_dim, 1, cfg.conv_kernel)) * 0.15).astype(np.float32),
        "dt_bias": (rng.standard_normal((cfg.n_heads,)) * 0.1 - 1.0).astype(np.float32),
        "A_log": (rng.standard_normal((cfg.n_heads,)) * 0.2 - 0.5).astype(np.float32),
        "D": (rng.standard_normal((cfg.n_heads,)) * 0.2 + 1.0).astype(np.float32),
        "norm_weight": (rng.standard_normal((d_inner,)) * 0.1 + 1.0).astype(np.float32),
        "out_proj": (rng.standard_normal((cfg.d_model, d_inner)) * 0.1).astype(np.float32),
    }
    if with_bias:
        weights["in_proj_bias"] = (rng.standard_normal((in_proj_dim,)) * 0.05).astype(np.float32)
        weights["conv1d_bias"] = (rng.standard_normal((conv_dim,)) * 0.05).astype(np.float32)
        weights["out_proj_bias"] = (rng.standard_normal((cfg.d_model,)) * 0.05).astype(np.float32)
    return weights


class _MiniMamba2Model(_LlamaForwardMixin):
    """Minimal _LlamaForwardMixin harness for testing Mamba2 hybrid wiring without checkpoint I/O."""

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
        mamba2: dict[str, Any] | Mamba2Config | None = None,
        mamba2_weights: Any = None,
        allocate_state: bool = True,
        seed: int = 3084,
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

        kinds = layer_kinds if layer_kinds is not None else (ATTENTION,) * n_layers
        assert len(kinds) == n_layers
        self.layers: list[dict[str, Any]] = []
        attn_place = 0
        mamba_place = 0
        for l_idx, kind in enumerate(kinds):
            if kind == ATTENTION:
                place = attn_place
                attn_place += 1
            else:
                place = mamba_place
                mamba_place += 1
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

        self.mamba2 = mamba2
        self.mamba2_weights = mamba2_weights
        self.mamba2_conv_state = None
        self.mamba2_ssm_state = None
        if allocate_state and mamba2 is not None:
            if isinstance(mamba2, Mamba2Config):
                alloc_cfg = {
                    "n_heads": mamba2.n_heads,
                    "head_dim": mamba2.head_dim,
                    "state_size": mamba2.state_size,
                    "n_groups": mamba2.n_groups,
                    "conv_kernel": mamba2.conv_kernel,
                }
                n_slots = mamba2.n_layers
            else:
                alloc_cfg = mamba2
                n_slots = len(mamba2["layers"]) if "layers" in mamba2 else max(mamba_place, 1)
            states = mamba2_states(alloc_cfg, n_slots, dim)
            self.mamba2_conv_state = states["mamba2_conv_state"]
            self.mamba2_ssm_state = states["mamba2_ssm_state"]


def test_mamba2_states_allocation_and_validation() -> None:
    assert set(STATEFUL_LAYERS) == {"linear", "convolution"}

    # Canonical keys
    states = mamba2_states(
        {"n_heads": 4, "head_dim": 8, "state_size": 16, "n_groups": 2, "conv_kernel": 4},
        layers=3,
        dim=32,
    )
    assert set(states) == {"mamba2_conv_state", "mamba2_ssm_state"}
    assert states["mamba2_conv_state"].shape == (3, 3, 32 + 2 * 2 * 16)
    assert states["mamba2_ssm_state"].shape == (3, 4, 8, 16)
    assert states["mamba2_conv_state"].dtype == np.float32
    assert states["mamba2_ssm_state"].dtype == np.float32
    assert np.all(states["mamba2_conv_state"] == 0.0)
    assert np.all(states["mamba2_ssm_state"] == 0.0)

    # HF/GGUF alias keys
    alias_states = mamba2_states(
        {"mamba_n_heads": 2, "mamba_d_head": 4, "ssm_state_size": 8, "mamba_n_groups": 1, "mamba_d_conv": 3},
        layers=2,
        dim=8,
    )
    assert alias_states["mamba2_conv_state"].shape == (2, 2, 8 + 16)
    assert alias_states["mamba2_ssm_state"].shape == (2, 2, 4, 8)

    with pytest.raises(TypeError, match="mapping"):
        mamba2_states(["bad"], 1, 16)  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="state_size"):
        mamba2_states({"n_heads": 2, "head_dim": 4}, 1, 8)
    with pytest.raises(ValueError, match="divisible"):
        mamba2_states({"n_heads": 3, "head_dim": 4, "state_size": 8, "n_groups": 2}, 1, 12)
    with pytest.raises(ValueError, match="exceeds maximum"):
        mamba2_states(
            {"n_heads": 1024, "head_dim": 1024, "state_size": MAX_STATE_ELEMENTS},
            layers=1,
            dim=16,
        )


def test_default_attention_forward_unchanged_without_mamba2() -> None:
    model = _MiniMamba2Model(n_layers=2, mamba2=None, seed=101)
    logits = model.forward(1, 0)
    assert logits.shape == (8,)
    assert np.all(np.isfinite(logits))
    assert model.mamba2_conv_state is None
    assert model.mamba2_ssm_state is None


def test_mamba2_kind_forward_parity_and_pos0_reset() -> None:
    cfg = Mamba2Config(
        d_model=16,
        n_heads=4,
        head_dim=4,
        state_size=8,
        n_groups=2,
        conv_kernel=4,
        n_layers=1,
        norm_before_gate=True,
    )
    weights = _make_mamba2_weights(cfg, seed=77, with_bias=True)
    model = _MiniMamba2Model(
        n_layers=1,
        n_heads=4,
        head_size=4,
        layer_kinds=("mamba2",),
        mamba2=cfg,
        mamba2_weights=[weights],
        allocate_state=True,
        seed=77,
    )
    ref_state = Mamba2State(cfg)
    tokens = [2, 5, 1, 3]

    first_run_logits = []
    for pos, tok in enumerate(tokens):
        x = model.embedding(tok)
        xb = layers.rmsnorm(x, model.rms_att_weight[0], model.rms_norm_eps)
        ref_att = mamba2_step(xb, weights, cfg, ref_state, layer_idx=0)
        x_after_att = x + ref_att
        xb_ffn = layers.rmsnorm(x_after_att, model.rms_ffn_weight[0], model.rms_norm_eps)
        ffn = model.w2[0] @ (layers.silu(model.w1[0] @ xb_ffn) * (model.w3[0] @ xb_ffn))
        ref_logits = model.wcls @ layers.rmsnorm(x_after_att + ffn, model.rms_final_weight, model.rms_norm_eps)

        got_logits = model.forward(tok, pos)
        first_run_logits.append(got_logits.copy())
        np.testing.assert_allclose(got_logits, ref_logits, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(model.mamba2_conv_state[0], ref_state.conv_state[0], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(model.mamba2_ssm_state[0], ref_state.ssm_state[0], rtol=1e-6, atol=1e-6)

    # State is non-zero after tokens, then resets cleanly at pos == 0.
    assert np.any(model.mamba2_ssm_state != 0.0)
    second_run_logits = [model.forward(tok, pos).copy() for pos, tok in enumerate(tokens)]
    for l1, l2 in zip(first_run_logits, second_run_logits, strict=True):
        np.testing.assert_allclose(l1, l2, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "pattern,mamba_layers",
    [
        # Falcon-H1 / Bamba style alternating Attention + Mamba2
        ((ATTENTION, "mamba2", ATTENTION, "mamba2"), (1, 3)),
        # Nemotron-H / Jamba style SSM-heavy mixed stack
        (("mamba2", "mamba2", ATTENTION, "mamba2"), (0, 1, 3)),
    ],
)
def test_hybrid_mixed_layer_forward_and_lazy_allocation(
    pattern: tuple[str, ...],
    mamba_layers: tuple[int, ...],
) -> None:
    cfg_dict = {
        "d_model": 16,
        "n_heads": 4,
        "head_dim": 4,
        "state_size": 8,
        "n_groups": 2,
        "conv_kernel": 4,
        "norm_before_gate": False,
        "layers": mamba_layers,
    }
    ref_cfg = Mamba2Config.from_dict({**cfg_dict, "n_layers": len(mamba_layers)})
    weight_map = {
        layer_idx: _make_mamba2_weights(ref_cfg, seed=400 + layer_idx, with_bias=(layer_idx % 2 == 0))
        for layer_idx in mamba_layers
    }

    # Test mixed-layer dispatch with kind=ATTENTION overridden by mamba2["layers"] + lazy allocation
    model = _MiniMamba2Model(
        n_layers=len(pattern),
        n_heads=4,
        head_size=4,
        layer_kinds=(ATTENTION,) * len(pattern),
        mamba2=cfg_dict,
        mamba2_weights=weight_map,
        allocate_state=False,
        seed=500,
    )
    assert model.mamba2_conv_state is None
    assert model.mamba2_ssm_state is None

    tokens = [0, 3, 7, 2]
    run1 = [model.forward(tok, pos).copy() for pos, tok in enumerate(tokens)]
    assert model.mamba2_conv_state is not None
    assert model.mamba2_ssm_state is not None
    assert model.mamba2_conv_state.shape == (len(mamba_layers), ref_cfg.conv_state_len, ref_cfg.conv_dim)
    assert model.mamba2_ssm_state.shape == (len(mamba_layers), ref_cfg.n_heads, ref_cfg.head_dim, ref_cfg.state_size)
    assert all(np.all(np.isfinite(out)) for out in run1)
    assert np.any(model.mamba2_ssm_state != 0.0)

    # Reset at pos == 0 reproduces identical hybrid logits.
    run2 = [model.forward(tok, pos).copy() for pos, tok in enumerate(tokens)]
    for l1, l2 in zip(run1, run2, strict=True):
        np.testing.assert_allclose(l1, l2, rtol=1e-6, atol=1e-6)


def test_mamba2_prefill_then_decode_state_persistence() -> None:
    cfg = Mamba2Config(
        d_model=16,
        n_heads=4,
        head_dim=4,
        state_size=8,
        n_groups=2,
        conv_kernel=4,
        n_layers=2,
        chunk_size=3,
    )
    weights = _make_mamba2_weights(cfg, seed=88, with_bias=True)
    model = _MiniMamba2Model(
        n_layers=2,
        n_heads=4,
        head_size=4,
        layer_kinds=("mamba2", "mamba2"),
        mamba2=cfg,
        mamba2_weights=[weights, weights],
        allocate_state=True,
        seed=88,
    )

    rng = np.random.default_rng(123)
    x_seq = rng.standard_normal((9, 16)).astype(np.float32) * 0.3

    # Reference: chunked prefill on [0:5] then step decode on [5:9]
    ref_state = Mamba2State(cfg)
    ref_pre = mamba2_prefill(x_seq[:5], weights, cfg, ref_state, layer_idx=1)
    ref_dec = np.stack([mamba2_step(x_seq[t], weights, cfg, ref_state, layer_idx=1) for t in range(5, 9)])

    # Model mixin: prefill then decode on persistent buffers
    got_pre, view = model.mamba2_layer_prefill(1, x_seq[:5])
    got_dec = np.stack([model.mamba2_layer(1, x_seq[t]) for t in range(5, 9)])

    np.testing.assert_allclose(got_pre, ref_pre, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got_dec, ref_dec, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(view.conv_state[1], ref_state.conv_state[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(view.ssm_state[1], ref_state.ssm_state[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(model.mamba2_conv_state[1], ref_state.conv_state[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(model.mamba2_ssm_state[1], ref_state.ssm_state[1], rtol=1e-6, atol=1e-6)
