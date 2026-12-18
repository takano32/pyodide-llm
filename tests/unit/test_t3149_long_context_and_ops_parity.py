"""T3149.2.2: Long-context positional stability, classic_ops extreme-input parity,
and SSM/Mamba2/RWKV-7 multi-step state invariants.

Verifies:
1. Numerical stability (zero NaN/Inf, bounded error) across 4K and 8K positional
   RoPE, YaRN, NoPE (iRoPE), and ALiBi frequencies/biases.
2. All `classic_ops` / `ops` activations (`relu2`, `xielu`, `quick_gelu`, `gelu`,
   `gelu_erf`, `silu`, plus `softplus` and `gpt_oss_swiglu`) on extreme finite inputs
   (`-50..50`, subnormals, signed zeros) produce finite outputs with zero `RuntimeWarning`.
3. SSM (`delta_rule`, `lightning_attn`), Mamba2, and RWKV-7 state update invariants
   (shape preservation, O(1) memory, finite state and outputs across multi-step recurrence).
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/python"))

from engine import classic_ops, layers, lightning_attn, mamba2, ops, rwkv7

# ---------------------------------------------------------------------------
# 1. 4K / 8K RoPE, YaRN, NoPE, and ALiBi numerical stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scaling",
    [
        None,
        {"rope_type": "linear", "factor": 2.0},
        {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
        {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        {
            "rope_type": "yarn",
            "factor": 8.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.5,
            "truncate": False,
        },
        {
            "rope_type": "longrope",
            "short_factor": [1.0 + 0.05 * i for i in range(32)],
            "attention_factor": 1.19,
        },
    ],
)
def test_4k_8k_rope_and_yarn_numerical_stability(scaling: dict[str, Any] | None) -> None:
    width = 64
    theta = 500000.0
    freqs = layers.rope_frequencies(width, theta, scaling)
    assert freqs.shape == (width // 2,)
    assert np.all(np.isfinite(freqs))
    assert np.all(freqs > 0.0)

    mag = layers.rope_magnitude(scaling)
    assert math.isfinite(mag) and mag > 0.0

    rng = np.random.default_rng(3149)
    vec = rng.standard_normal((4, width)).astype(np.float32)
    vec64 = vec.astype(np.float64)

    for pos in (4095, 4096, 8191, 8192):
        angles64 = float(pos) * freqs.astype(np.float64)
        cos64 = np.cos(angles64)
        sin64 = np.sin(angles64)
        cos32 = cos64.astype(np.float32)
        sin32 = sin64.astype(np.float32)

        assert np.all(np.isfinite(cos32)) and np.all(np.isfinite(sin32))
        unit_err = float(np.max(np.abs(cos32 * cos32 + sin32 * sin32 - 1.0)))
        assert unit_err < 1e-5, f"Unit-circle drift {unit_err} at pos={pos}"

        rot32 = layers.rope(vec, cos32, sin32)
        assert rot32.shape == vec.shape
        assert np.all(np.isfinite(rot32))

        # Norm preservation under orthogonal rotation
        np.testing.assert_allclose(
            np.linalg.norm(rot32, axis=-1),
            np.linalg.norm(vec, axis=-1),
            rtol=1e-5,
            atol=1e-5,
        )

        # Bounded error against float64 reference rotation
        pairs64 = vec64.reshape(-1, width // 2, 2)
        ref64 = np.empty_like(pairs64)
        ref64[..., 0] = pairs64[..., 0] * cos64 - pairs64[..., 1] * sin64
        ref64[..., 1] = pairs64[..., 0] * sin64 + pairs64[..., 1] * cos64
        np.testing.assert_allclose(rot32, ref64.reshape(-1, width), rtol=1e-4, atol=1e-4)

        # Magnitude-scaled YaRN/LongRoPE tables remain finite and scale norm by mag
        scaled_rot = layers.rope(vec, (cos64 * mag).astype(np.float32), (sin64 * mag).astype(np.float32))
        assert np.all(np.isfinite(scaled_rot))
        np.testing.assert_allclose(
            np.linalg.norm(scaled_rot, axis=-1),
            np.linalg.norm(vec, axis=-1) * mag,
            rtol=1e-4,
            atol=1e-4,
        )


def test_4k_8k_nope_and_alibi_numerical_stability() -> None:
    rng = np.random.default_rng(31490)
    vec = rng.standard_normal((4, 64)).astype(np.float32)
    freqs = layers.rope_frequencies(64, 500000.0)

    # NoPE bypasses rotation bit-for-bit at 4K and 8K
    for pos in (4096, 8192):
        angles = float(pos) * freqs
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        nope_out = layers.apply_irope(vec, cos, sin, is_nope=True)
        np.testing.assert_array_equal(nope_out.view(np.uint32), vec.view(np.uint32))

        start, end = layers.chunked_attention_bounds(pos, chunk_size=8192)
        assert 0 <= start < end == pos + 1

    # NoPE temperature scaling across 0..16K is finite, monotonic, and matches closed form
    positions = (0, 1024, 4095, 4096, 8191, 8192, 16384)
    scales = [layers.nope_temperature_scale(p, floor_scale=8192.0, attn_scale=0.1) for p in positions]
    assert all(math.isfinite(s) and s >= 1.0 for s in scales)
    assert scales == sorted(scales)
    for p, s in zip(positions, scales, strict=True):
        expected = math.log(math.floor((float(p) + 1.0) / 8192.0) + 1.0) * 0.1 + 1.0
        assert s == pytest.approx(expected, rel=1e-6, abs=1e-7)

    # ALiBi slopes and 4K/8K causal biases across power-of-2 and non-power-of-2 head counts
    for n_heads in (8, 12, 16, 32):
        slopes = classic_ops.alibi_slopes(n_heads)
        assert slopes.shape == (n_heads,)
        assert slopes.dtype == np.float32
        assert np.all(np.isfinite(slopes))
        assert np.all((slopes > 0.0) & (slopes < 1.0))

        for offset in (0, 4096, 8192):
            seq_len = 32
            bias = classic_ops.alibi_bias(n_heads, seq_len, causal=True, offset=offset)
            assert bias.shape == (n_heads, seq_len, seq_len)
            assert bias.dtype == np.float32
            assert not np.any(np.isnan(bias))

            q_pos = np.arange(offset, offset + seq_len, dtype=np.float64)[:, None]
            k_pos = np.arange(seq_len, dtype=np.float64)[None, :]
            valid = k_pos <= q_pos
            valid_mask = np.broadcast_to(valid[None, :, :], bias.shape)
            assert np.all(np.isfinite(bias[valid_mask]))
            assert np.all(bias[valid_mask] <= 0.0)

            ref64 = slopes.astype(np.float64)[:, None, None] * (k_pos - q_pos)[None, :, :]
            np.testing.assert_allclose(bias[valid_mask], ref64[valid_mask], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. All classic_ops / ops activations on extreme finite inputs (-50..50, subnormals, zeros)
# ---------------------------------------------------------------------------


def _extreme_finite_inputs() -> np.ndarray:
    finfo = np.finfo(np.float32)
    smallest_subnormal = np.nextafter(np.float32(0.0), np.float32(1.0))
    special = np.array(
        [
            -50.0,
            -40.0,
            -25.0,
            -10.0,
            -1.0,
            -1e-6,
            -float(finfo.tiny),
            -1e-40,
            -float(smallest_subnormal),
            -0.0,
            0.0,
            float(smallest_subnormal),
            1e-40,
            float(finfo.tiny),
            1e-6,
            1.0,
            10.0,
            25.0,
            40.0,
            50.0,
        ],
        dtype=np.float32,
    )
    grid = np.linspace(-50.0, 50.0, 201, dtype=np.float32)
    return np.concatenate([special, grid])


@pytest.mark.parametrize("act_name", sorted(ops.ACTIVATIONS))
def test_classic_ops_activations_extreme_finite_inputs_zero_warnings(act_name: str) -> None:
    x = _extreme_finite_inputs()
    fn = ops.resolve_activation(act_name)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = fn(x)

    assert isinstance(out, np.ndarray)
    assert out.shape == x.shape
    assert np.all(np.isfinite(out)), f"{act_name} produced non-finite values on extreme finite inputs"

    # Zero-input sanity
    zero_out = fn(np.array([-0.0, 0.0], dtype=np.float32))
    assert np.all(np.isfinite(zero_out))
    if act_name != "xielu":
        np.testing.assert_allclose(zero_out, np.zeros(2, dtype=np.float32), atol=1e-6)
    if act_name == "relu2":
        assert np.all(out >= 0.0)
        assert np.all(out[x <= 0.0] == 0.0)


def test_auxiliary_activations_extreme_finite_inputs_zero_warnings() -> None:
    x = _extreme_finite_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sp = layers.softplus(x)
        swiglu = layers.gpt_oss_swiglu(x, -x)
        xielu_custom = ops.resolve_activation(
            "xielu",
            xielu_params={"alpha_p": 0.5, "alpha_n": 1.2, "beta": 0.25, "eps": -1e-5},
        )(x)

    for name, arr in (("softplus", sp), ("gpt_oss_swiglu", swiglu), ("xielu_custom", xielu_custom)):
        assert arr.shape == x.shape, f"{name} changed shape"
        assert np.all(np.isfinite(arr)), f"{name} produced non-finite values"
    assert np.all(sp >= 0.0)


# ---------------------------------------------------------------------------
# 3. SSM / Mamba2 / RWKV-7 multi-step state update invariants
# ---------------------------------------------------------------------------


def test_mamba2_multistep_state_invariants_and_prefill_parity() -> None:
    rng = np.random.default_rng(31491)
    cfg = mamba2.Mamba2Config(
        d_model=16,
        n_heads=2,
        head_dim=4,
        state_size=4,
        n_groups=1,
        conv_kernel=3,
        n_layers=2,
    )
    d_inner = cfg.d_inner
    conv_dim = cfg.conv_dim
    in_proj_dim = d_inner + conv_dim + cfg.n_heads
    weights = {
        "in_proj": (rng.standard_normal((in_proj_dim, cfg.d_model)) * 0.1).astype(np.float32),
        "conv1d_weight": (rng.standard_normal((conv_dim, cfg.conv_kernel)) * 0.1).astype(np.float32),
        "conv1d_bias": (rng.standard_normal((conv_dim,)) * 0.05).astype(np.float32),
        "dt_bias": np.zeros((cfg.n_heads,), dtype=np.float32),
        "A_log": np.full((cfg.n_heads,), -1.0, dtype=np.float32),
        "D": np.ones((cfg.n_heads,), dtype=np.float32),
        "norm_weight": np.ones((d_inner,), dtype=np.float32),
        "out_proj": (rng.standard_normal((cfg.d_model, d_inner)) * 0.1).astype(np.float32),
    }

    steps = 32
    x_seq = (rng.standard_normal((steps, cfg.d_model)) * 0.25).astype(np.float32)

    state_step = mamba2.Mamba2State(cfg)
    expected_conv_shape = (cfg.n_layers, cfg.conv_state_len, cfg.conv_dim)
    expected_ssm_shape = (cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.state_size)
    assert state_step.conv_state.shape == expected_conv_shape
    assert state_step.ssm_state.shape == expected_ssm_shape

    step_outputs: list[np.ndarray] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for t in range(steps):
            y_t = mamba2.mamba2_step(x_seq[t], weights, cfg, state_step, layer_idx=0)
            assert y_t.shape == (cfg.d_model,)
            assert np.all(np.isfinite(y_t))
            assert state_step.conv_state.shape == expected_conv_shape
            assert state_step.ssm_state.shape == expected_ssm_shape
            assert np.all(np.isfinite(state_step.conv_state))
            assert np.all(np.isfinite(state_step.ssm_state))
            step_outputs.append(y_t)

    state_prefill = mamba2.Mamba2State(cfg)
    y_prefill = mamba2.mamba2_prefill(x_seq, weights, cfg, state_prefill, layer_idx=0)
    assert y_prefill.shape == (steps, cfg.d_model)
    assert np.all(np.isfinite(y_prefill))
    np.testing.assert_allclose(np.stack(step_outputs, axis=0), y_prefill, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(state_step.conv_state, state_prefill.conv_state, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(state_step.ssm_state, state_prefill.ssm_state, rtol=1e-4, atol=1e-4)


def test_ssm_delta_rule_and_lightning_attn_multistep_state_invariants() -> None:
    rng = np.random.default_rng(31492)
    steps = 32

    # 1. Gated DeltaNet recurrent state update (engine.layers.delta_rule)
    n_heads, key_dim, value_dim = 4, 8, 8
    delta_state = np.zeros((n_heads, key_dim, value_dim), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for _ in range(steps):
            q = (rng.standard_normal((n_heads, key_dim)) * 0.2).astype(np.float32)
            k = (rng.standard_normal((n_heads, key_dim)) * 0.2).astype(np.float32)
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-6))
            v = (rng.standard_normal((n_heads, value_dim)) * 0.2).astype(np.float32)
            beta = np.full((n_heads,), 0.25, dtype=np.float32)
            decay = np.full((n_heads,), -0.1, dtype=np.float32)
            out = layers.delta_rule(delta_state, q, k, v, beta, decay)
            assert out.shape == (n_heads, value_dim)
            assert delta_state.shape == (n_heads, key_dim, value_dim)
            assert np.all(np.isfinite(out))
            assert np.all(np.isfinite(delta_state))

    # 2. Lightning Attention multi-step recurrence
    head_dim = 8
    slopes = lightning_attn.compute_lightning_decay_slopes(n_heads)
    la_state: lightning_attn.LightningAttnState | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for _ in range(steps):
            qt = (rng.standard_normal((n_heads, head_dim)) * 0.2).astype(np.float32)
            kt = (rng.standard_normal((n_heads, head_dim)) * 0.2).astype(np.float32)
            vt = (rng.standard_normal((n_heads, head_dim)) * 0.2).astype(np.float32)
            yt, la_state = lightning_attn.lightning_attn_step(qt, kt, vt, la_state, slopes)
            assert yt.shape == (n_heads, head_dim)
            assert la_state is not None and la_state.kv.shape == (n_heads, head_dim, head_dim)
            assert np.all(np.isfinite(yt))
            assert np.all(np.isfinite(la_state.kv))


def test_rwkv7_multistep_state_invariants_and_snapshot_roundtrip() -> None:
    rng = np.random.default_rng(31493)
    cfg = rwkv7.Rwkv7Config(
        dim=8,
        n_layers=2,
        n_heads=2,
        head_dim=4,
        vocab_size=16,
        ffn_dim=16,
        decay_lora=4,
        a_lora=4,
        g_lora=4,
    )

    def _rand(shape: tuple[int, ...], scale: float = 0.1) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    layer_weights = [
        {
            "ln1_w": np.ones((cfg.dim,), dtype=np.float32),
            "ln1_b": np.zeros((cfg.dim,), dtype=np.float32),
            "x_r": _rand((cfg.dim,), 0.2),
            "x_w": _rand((cfg.dim,), 0.2),
            "x_k": _rand((cfg.dim,), 0.2),
            "x_v": _rand((cfg.dim,), 0.2),
            "x_a": _rand((cfg.dim,), 0.2),
            "x_g": _rand((cfg.dim,), 0.2),
            "w_r": _rand((cfg.dim, cfg.dim)),
            "w_k": _rand((cfg.dim, cfg.dim)),
            "w_v": _rand((cfg.dim, cfg.dim)),
            "w_o": _rand((cfg.dim, cfg.dim)),
            "w0": np.zeros((cfg.dim,), dtype=np.float32),
            "w1": _rand((cfg.decay_lora, cfg.dim)),
            "w2": _rand((cfg.dim, cfg.decay_lora)),
            "a0": np.zeros((cfg.dim,), dtype=np.float32),
            "a1": _rand((cfg.a_lora, cfg.dim)),
            "a2": _rand((cfg.dim, cfg.a_lora)),
            "g1": _rand((cfg.g_lora, cfg.dim)),
            "g2": _rand((cfg.dim, cfg.g_lora)),
            "k_k": np.ones((cfg.dim,), dtype=np.float32),
            "k_a": np.full((cfg.dim,), 0.5, dtype=np.float32),
            "r_k": _rand((cfg.n_heads, cfg.head_dim), 0.1),
            "ln_x_w": np.ones((cfg.dim,), dtype=np.float32),
            "ln_x_b": np.zeros((cfg.dim,), dtype=np.float32),
            "ln2_w": np.ones((cfg.dim,), dtype=np.float32),
            "ln2_b": np.zeros((cfg.dim,), dtype=np.float32),
            "ffn_x_k": _rand((cfg.dim,), 0.2),
            "ffn_key": _rand((cfg.ffn_dim, cfg.dim)),
            "ffn_value": _rand((cfg.dim, cfg.ffn_dim)),
        }
        for _ in range(cfg.n_layers)
    ]
    model_weights: dict[str, Any] = {
        "embed_tokens": _rand((cfg.vocab_size, cfg.dim), 0.2),
        "layers": layer_weights,
        "ln_out_w": np.ones((cfg.dim,), dtype=np.float32),
        "ln_out_b": np.zeros((cfg.dim,), dtype=np.float32),
        "head": _rand((cfg.vocab_size, cfg.dim), 0.1),
    }

    state = rwkv7.Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)
    initial_mem = state.memory_bytes
    assert initial_mem == cfg.state_bytes
    assert state.kv_cache_bytes == 0

    expected_att_shape = (cfg.n_layers, cfg.dim)
    expected_wkv_shape = (cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.head_dim)
    expected_ffn_shape = (cfg.n_layers, cfg.dim)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for step in range(32):
            tok = step % cfg.vocab_size
            logits = rwkv7.rwkv7_forward_step(tok, cfg, model_weights, state)
            assert logits.shape == (cfg.vocab_size,)
            assert logits.dtype == np.float32
            assert np.all(np.isfinite(logits))
            assert state.pos == step + 1
            assert state.memory_bytes == initial_mem
            assert state.kv_cache_bytes == 0
            assert state.att_x_prev.shape == expected_att_shape
            assert state.wkv_state.shape == expected_wkv_shape
            assert state.ffn_x_prev.shape == expected_ffn_shape
            assert np.all(np.isfinite(state.att_x_prev))
            assert np.all(np.isfinite(state.wkv_state))
            assert np.all(np.isfinite(state.ffn_x_prev))

    # Binary snapshot round-trip preserves exact next-step logits
    blob = state.snapshot().to_bytes()
    restored_snap = rwkv7.Rwkv7Snapshot.from_bytes(blob)
    next_logits_ref = rwkv7.rwkv7_forward_step(3, cfg, model_weights, state)

    state.reset()
    state.restore(restored_snap)
    next_logits_restored = rwkv7.rwkv7_forward_step(3, cfg, model_weights, state)
    np.testing.assert_array_equal(next_logits_restored.view(np.uint32), next_logits_ref.view(np.uint32))
