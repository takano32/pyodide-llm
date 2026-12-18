"""T3068: Unit tests for Mamba2 SSD kernel and hybrid SSM family definitions."""
from __future__ import annotations

import numpy as np
import pytest
from convert.families import FAMILIES, GGUF, KNOWN_ARCHITECTURES, resolve_gguf_arch
from convert.families.hybrid_ssm import (
    HYBRID_SSM_SPECS,
    extract_hybrid_ssm_config,
    normalize_hybrid_ssm_config,
)
from engine.mamba2 import (
    Mamba2Config,
    Mamba2Snapshot,
    Mamba2State,
    gated_group_rmsnorm,
    group_rmsnorm,
    mamba2_prefill,
    mamba2_step,
)


def _make_mamba2_weights(
    cfg: Mamba2Config,
    seed: int = 42,
    *,
    hf_conv_shape: bool = True,
    with_bias: bool = True,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    proj_dim = cfg.d_inner + cfg.conv_dim + cfg.n_heads
    scale = 0.15
    if hf_conv_shape:
        conv_w = rng.normal(0.0, scale, size=(cfg.conv_dim, 1, cfg.conv_kernel)).astype(np.float32)
    else:
        conv_w = rng.normal(0.0, scale, size=(cfg.conv_kernel, cfg.conv_dim)).astype(np.float32)
    weights: dict[str, np.ndarray] = {
        "in_proj": rng.normal(0.0, scale, size=(proj_dim, cfg.d_model)).astype(np.float32),
        "conv1d_weight": conv_w,
        "dt_bias": rng.normal(-0.5, 0.2, size=(cfg.n_heads,)).astype(np.float32),
        "A_log": rng.uniform(-2.0, 0.5, size=(cfg.n_heads,)).astype(np.float32),
        "D": rng.normal(1.0, 0.1, size=(cfg.n_heads,)).astype(np.float32),
        "norm_weight": rng.normal(1.0, 0.1, size=(cfg.d_inner,)).astype(np.float32),
        "out_proj": rng.normal(0.0, scale, size=(cfg.d_model, cfg.d_inner)).astype(np.float32),
    }
    if with_bias:
        weights["in_proj_bias"] = rng.normal(0.0, 0.05, size=(proj_dim,)).astype(np.float32)
        weights["conv1d_bias"] = rng.normal(0.0, 0.05, size=(cfg.conv_dim,)).astype(np.float32)
        weights["out_proj_bias"] = rng.normal(0.0, 0.05, size=(cfg.d_model,)).astype(np.float32)
    return weights


@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize("hf_conv_shape", [True, False])
def test_prefill_matches_single_step(norm_before_gate: bool, n_groups: int, hf_conv_shape: bool) -> None:
    cfg = Mamba2Config(
        d_model=16,
        n_heads=4,
        head_dim=8,
        state_size=6,
        n_groups=n_groups,
        conv_kernel=4,
        n_layers=2,
        norm_before_gate=norm_before_gate,
        chunk_size=5,
    )
    rng = np.random.default_rng(123)
    weights = _make_mamba2_weights(cfg, seed=7, hf_conv_shape=hf_conv_shape, with_bias=True)
    x_seq = rng.normal(0.0, 0.5, size=(13, cfg.d_model)).astype(np.float32)

    state_step = Mamba2State(cfg)
    y_step = np.stack([mamba2_step(x_seq[t], weights, cfg, state_step, layer_idx=1) for t in range(x_seq.shape[0])])

    state_prefill = Mamba2State(cfg)
    y_prefill = mamba2_prefill(x_seq, weights, cfg, state_prefill, layer_idx=1)

    np.testing.assert_allclose(y_prefill, y_step, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(state_prefill.conv_state, state_step.conv_state, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(state_prefill.ssm_state, state_step.ssm_state, rtol=1e-4, atol=1e-4)


def test_prefill_then_decode_continuation() -> None:
    cfg = Mamba2Config(
        d_model=12,
        n_heads=4,
        head_dim=6,
        state_size=4,
        n_groups=2,
        conv_kernel=3,
        chunk_size=4,
        dt_limit=(0.01, 2.0),
    )
    rng = np.random.default_rng(99)
    weights = _make_mamba2_weights(cfg, seed=99, with_bias=False)
    x_seq = rng.normal(0.0, 0.4, size=(11, cfg.d_model)).astype(np.float32)

    # Full single-step reference
    ref_state = Mamba2State(cfg)
    ref_out = np.stack([mamba2_step(x_seq[t], weights, cfg, ref_state) for t in range(11)])

    # Prefill first 7 tokens, then decode remaining 4 step-by-step
    hyb_state = Mamba2State(cfg)
    pre_out = mamba2_prefill(x_seq[:7], weights, cfg, hyb_state)
    dec_out = np.stack([mamba2_step(x_seq[t], weights, cfg, hyb_state) for t in range(7, 11)])
    hyb_out = np.concatenate([pre_out, dec_out], axis=0)

    np.testing.assert_allclose(hyb_out, ref_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(hyb_state.conv_state, ref_state.conv_state, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(hyb_state.ssm_state, ref_state.ssm_state, rtol=1e-4, atol=1e-4)


def test_state_snapshot_restore_and_binary_roundtrip() -> None:
    cfg = Mamba2Config(d_model=8, n_heads=2, head_dim=4, state_size=4, n_groups=1, conv_kernel=3, n_layers=2)
    rng = np.random.default_rng(5)
    weights = _make_mamba2_weights(cfg, seed=5)
    x_seq = rng.normal(0.0, 0.6, size=(8, cfg.d_model)).astype(np.float32)

    state = Mamba2State(cfg)
    assert state.kv_cache_bytes == 0
    assert state.memory_bytes == cfg.state_bytes

    mamba2_prefill(x_seq[:4], weights, cfg, state, layer_idx=0)
    state.pos = 4

    snap = state.snapshot()
    blob = snap.to_bytes()
    restored_snap = Mamba2Snapshot.from_bytes(blob)

    # Advance original state and record output
    expected = np.stack([mamba2_step(x_seq[t], weights, cfg, state, layer_idx=0) for t in range(4, 8)])

    # Restore from binary snapshot into fresh state and verify identical continuation
    state2 = Mamba2State(cfg)
    state2.restore(restored_snap)
    assert state2.pos == 4
    actual = np.stack([mamba2_step(x_seq[t], weights, cfg, state2, layer_idx=0) for t in range(4, 8)])
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    # Reset clears state completely
    state2.reset()
    assert state2.pos == 0
    assert float(np.abs(state2.conv_state).sum()) == 0.0
    assert float(np.abs(state2.ssm_state).sum()) == 0.0


def test_snapshot_validation_errors() -> None:
    cfg = Mamba2Config(d_model=8, n_heads=2, head_dim=4, state_size=4)
    state = Mamba2State(cfg)
    blob = state.snapshot().to_bytes()

    with pytest.raises(ValueError, match="too short"):
        Mamba2Snapshot.from_bytes(b"short")
    with pytest.raises(ValueError, match="Invalid Mamba2 snapshot header"):
        Mamba2Snapshot.from_bytes(b"BADMAGIC" + blob[8:])
    with pytest.raises(ValueError, match="byte length"):
        Mamba2Snapshot.from_bytes(blob[:-4])

    other_cfg = Mamba2Config(d_model=8, n_heads=2, head_dim=4, state_size=8)
    other_state = Mamba2State(other_cfg)
    with pytest.raises(ValueError, match="shape mismatch"):
        other_state.restore(state.snapshot())


def test_group_rmsnorm_and_gated_variants() -> None:
    rng = np.random.default_rng(11)
    y = rng.normal(0.0, 1.0, size=(3, 16)).astype(np.float32)
    z = rng.normal(0.0, 1.0, size=(3, 16)).astype(np.float32)
    w = np.ones((16,), dtype=np.float32)

    normed = group_rmsnorm(y, w, n_groups=4, eps=1e-5)
    assert normed.shape == y.shape
    # Each group should have unit RMS (up to eps)
    rms = np.sqrt(np.mean(normed.reshape(3, 4, 4) ** 2, axis=-1))
    np.testing.assert_allclose(rms, np.ones_like(rms), rtol=1e-3, atol=1e-3)

    out_before = gated_group_rmsnorm(y, z, w, n_groups=4, norm_before_gate=True)
    out_after = gated_group_rmsnorm(y, z, w, n_groups=4, norm_before_gate=False)
    assert out_before.shape == y.shape
    assert out_after.shape == y.shape
    assert not np.allclose(out_before, out_after)


@pytest.mark.parametrize(
    ("model_type", "arch_name", "gguf_arch", "extra_cfg"),
    [
        ("falcon_h1", "FalconH1ForCausalLM", "falcon_h1", {"mamba_n_heads": 8, "mamba_d_head": 16}),
        (
            "nemotron_h",
            "NemotronHForCausalLM",
            "nemotron_h",
            {"mamba_num_heads": 8, "mamba_head_dim": 16, "hybrid_override_pattern": "M-M*"},
        ),
        (
            "jamba",
            "JambaForCausalLM",
            "jamba",
            {"mamba_n_heads": 8, "mamba_d_head": 16, "attn_layer_period": 2, "attn_layer_offset": 1},
        ),
        (
            "bamba",
            "BambaForCausalLM",
            "bamba",
            {"mamba_n_heads": 8, "mamba_d_head": 16, "attn_layer_indices": [3]},
        ),
        (
            "granite_moe_hybrid",
            "GraniteMoeHybridForCausalLM",
            "granitemoehybrid",
            {"mamba_n_heads": 8, "mamba_d_head": 16, "layer_types": ["mamba", "attention", "mamba", "mamba"]},
        ),
    ],
)
def test_hybrid_ssm_family_registration_and_normalization(
    model_type: str,
    arch_name: str,
    gguf_arch: str,
    extra_cfg: dict[str, object],
) -> None:
    assert model_type in FAMILIES
    assert KNOWN_ARCHITECTURES[arch_name] == model_type
    assert GGUF[gguf_arch][0] == model_type
    assert resolve_gguf_arch(gguf_arch) == gguf_arch
    assert model_type in HYBRID_SSM_SPECS

    raw_cfg: dict[str, object] = {
        "model_type": model_type,
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "mamba_d_state": 32,
        "mamba_n_groups": 2,
        "mamba_d_conv": 4,
        **extra_cfg,
    }
    norm = normalize_hybrid_ssm_config(raw_cfg)
    assert norm == extract_hybrid_ssm_config(raw_cfg)
    assert norm["model_type"] == model_type
    assert norm["gguf_arch"] == gguf_arch
    assert norm["d_inner"] == 128
    assert norm["conv_dim"] == 128 + 2 * 2 * 32
    assert len(norm["layer_types"]) == 4
    assert norm["n_ssm_layers"] >= 1
    assert norm["n_attn_layers"] >= 1
    assert "in_proj" in norm["hf_ssm_tensors"]
    assert "conv1d_weight" in norm["gguf_ssm_tensors"]
    assert norm["ssm_state_bytes_per_layer"] > 0

    # Round-trip through Mamba2Config.from_dict
    m2_cfg = Mamba2Config.from_dict(norm)
    assert m2_cfg.d_inner == 128
    assert m2_cfg.state_size == 32
    assert m2_cfg.n_groups == 2


def test_hybrid_ssm_aliases_and_invalid_configs() -> None:
    assert resolve_gguf_arch("falcon-h1") == "falcon_h1"
    assert resolve_gguf_arch("nemotron-h") == "nemotron_h"
    assert resolve_gguf_arch("granite-4-hybrid") == "granitemoehybrid"

    with pytest.raises(ValueError, match="unknown hybrid SSM"):
        normalize_hybrid_ssm_config({"model_type": "unknown_ssm"})
    with pytest.raises(ValueError, match="divisible"):
        normalize_hybrid_ssm_config(
            {
                "model_type": "bamba",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "mamba_n_heads": 3,
                "mamba_d_head": 16,
                "mamba_n_groups": 2,
            }
        )
