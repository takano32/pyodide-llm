"""T3160.2.2: Unified O(1) recurrent state-update & long-context parity tests.

Verifies across Mamba-2, RWKV-7, and LFM3:
1. Unified `RecurrentStateStep` protocol and `RecurrentStateSpec` contract.
2. Strictly constant O(1) state memory footprint across 64, 512, and 2048 steps.
3. Tight numerical parity between single-token `step()` and chunked `step_sequence()`
   over long sequences (including non-power-of-two chunk sizes).
4. Python <-> TypeScript `src/runtime/shaders/stateful.ts` WGSL binding, parameter,
   workgroup size, and family metadata parity.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from engine.mamba2 import Mamba2Config
from engine.rwkv7 import Rwkv7Config, Rwkv7State, rwkv7_forward_sequence, rwkv7_forward_step
from engine.stateful_runtime import (
    DEFAULT_STATEFUL_REGISTRY,
    RECURRENT_FAMILIES,
    HybridStatefulRuntime,
    Lfm3ShortConvStatefulLayer,
    Mamba2StatefulLayer,
    RecurrentStateSpec,
    RecurrentStateStep,
    Rwkv7StatefulLayer,
    create_stateful_layer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STATEFUL_TS_PATH = REPO_ROOT / "src" / "runtime" / "shaders" / "stateful.ts"
WKV7_WGSL_PATH = REPO_ROOT / "src" / "runtime" / "shaders" / "wgsl" / "wkv7_step.wgsl"


def _make_mamba2_weights(cfg: Mamba2Config, seed: int = 11) -> dict[str, np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    d_inner = cfg.d_inner
    conv_dim = cfg.conv_dim
    proj_dim = d_inner + conv_dim + cfg.n_heads
    return {
        "in_proj": (rng.standard_normal((proj_dim, cfg.d_model)) * 0.12).astype(np.float32),
        "in_proj_bias": (rng.standard_normal((proj_dim,)) * 0.02).astype(np.float32),
        "conv1d_weight": (rng.standard_normal((cfg.conv_kernel, conv_dim)) * 0.15).astype(np.float32),
        "conv1d_bias": (rng.standard_normal((conv_dim,)) * 0.01).astype(np.float32),
        "dt_bias": (rng.uniform(-1.5, -0.3, size=(cfg.n_heads,))).astype(np.float32),
        "A_log": (rng.uniform(-0.8, 0.2, size=(cfg.n_heads,))).astype(np.float32),
        "D": (rng.uniform(0.1, 0.6, size=(cfg.n_heads,))).astype(np.float32),
        "norm_weight": (rng.uniform(0.8, 1.2, size=(d_inner,))).astype(np.float32),
        "out_proj": (rng.standard_normal((cfg.d_model, d_inner)) * 0.12).astype(np.float32),
        "out_proj_bias": (rng.standard_normal((cfg.d_model,)) * 0.01).astype(np.float32),
    }


def _make_rwkv7_layer_weights(cfg: Rwkv7Config, seed: int = 22) -> dict[str, np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    d = cfg.dim
    return {
        "ln1_w": np.ones(d, dtype=np.float32),
        "ln1_b": np.zeros(d, dtype=np.float32),
        "x_r": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "x_w": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "x_k": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "x_v": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "x_a": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "x_g": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "w_r": (rng.standard_normal((d, d)) * 0.12).astype(np.float32),
        "w_k": (rng.standard_normal((d, d)) * 0.12).astype(np.float32),
        "w_v": (rng.standard_normal((d, d)) * 0.12).astype(np.float32),
        "w_o": (rng.standard_normal((d, d)) * 0.12).astype(np.float32),
        "w0": rng.uniform(-1.0, 0.2, size=(d,)).astype(np.float32),
        "w1": (rng.standard_normal((cfg.decay_lora, d)) * 0.12).astype(np.float32),
        "w2": (rng.standard_normal((d, cfg.decay_lora)) * 0.12).astype(np.float32),
        "a0": rng.uniform(-0.5, 0.5, size=(d,)).astype(np.float32),
        "a1": (rng.standard_normal((cfg.a_lora, d)) * 0.12).astype(np.float32),
        "a2": (rng.standard_normal((d, cfg.a_lora)) * 0.12).astype(np.float32),
        "g1": (rng.standard_normal((cfg.g_lora, d)) * 0.12).astype(np.float32),
        "g2": (rng.standard_normal((d, cfg.g_lora)) * 0.12).astype(np.float32),
        "k_k": rng.uniform(0.5, 1.2, size=(d,)).astype(np.float32),
        "k_a": rng.uniform(0.2, 0.8, size=(d,)).astype(np.float32),
        "r_k": (rng.standard_normal((cfg.n_heads, cfg.head_dim)) * 0.1).astype(np.float32),
        "ln_x_w": np.ones(d, dtype=np.float32),
        "ln_x_b": np.zeros(d, dtype=np.float32),
        "ln2_w": np.ones(d, dtype=np.float32),
        "ln2_b": np.zeros(d, dtype=np.float32),
        "ffn_x_k": rng.uniform(0.1, 0.9, size=(d,)).astype(np.float32),
        "ffn_key": (rng.standard_normal((cfg.ffn_dim, d)) * 0.12).astype(np.float32),
        "ffn_value": (rng.standard_normal((d, cfg.ffn_dim)) * 0.12).astype(np.float32),
    }


def _make_lfm3_weights(dim: int, taps: int, seed: int = 33) -> dict[str, np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    return {
        "win": (rng.standard_normal((3 * dim, dim)) * 0.15).astype(np.float32),
        "conv": (rng.standard_normal((taps, dim)) * 0.25).astype(np.float32),
        "wout": (rng.standard_normal((dim, dim)) * 0.15).astype(np.float32),
    }


def test_unified_protocol_and_state_specs() -> None:
    mamba = Mamba2StatefulLayer(
        Mamba2Config(d_model=16, n_heads=4, head_dim=4, state_size=8, n_groups=2, conv_kernel=4, n_layers=2)
    )
    rwkv = Rwkv7StatefulLayer(
        Rwkv7Config(dim=16, n_layers=2, n_heads=4, head_dim=4, vocab_size=32, ffn_dim=32, decay_lora=4, a_lora=4, g_lora=4)
    )
    lfm3 = Lfm3ShortConvStatefulLayer({"dim": 16, "taps": 3, "n_layers": 2})

    layers: list[RecurrentStateStep] = [mamba, rwkv, lfm3]
    seen_families: list[str] = []
    for layer in layers:
        assert isinstance(layer, RecurrentStateStep)
        spec = layer.state_spec()
        assert isinstance(spec, RecurrentStateSpec)
        assert spec.family_kind == layer.family_kind
        assert spec.total_state_bytes == layer.state_bytes()
        assert spec.state_bytes_per_layer * spec.n_layers == spec.total_state_bytes
        assert spec.kv_cache_bytes == 0
        assert spec.workgroup_size == 64
        assert spec.params_u32_len == 4
        assert len(spec.params_u32) == 4
        seen_families.append(layer.family_kind)

    assert tuple(seen_families) == RECURRENT_FAMILIES

    # Verify registry alias creation for all three families
    for alias, expected in (("mamba2", "mamba2"), ("rwkv7", "rwkv7"), ("lfm3", "lfm3")):
        cfg_map: dict[str, Any] = {
            "mamba2": {"d_model": 16, "n_heads": 4, "head_dim": 4, "state_size": 8, "n_groups": 2, "conv_kernel": 4},
            "rwkv7": {"dim": 16, "n_heads": 4, "head_dim": 4, "ffn_dim": 32},
            "lfm3": {"dim": 16, "taps": 3},
        }[expected]
        created = create_stateful_layer(alias, cfg_map, n_layers=2, registry=DEFAULT_STATEFUL_REGISTRY)
        assert isinstance(created, RecurrentStateStep)
        assert created.family_kind == expected


@pytest.mark.parametrize("seq_len", [64, 512, 2048])
def test_o1_constant_state_memory_across_long_contexts(seq_len: int) -> None:
    rng = np.random.default_rng(100 + seq_len)

    mamba_cfg = Mamba2Config(d_model=8, n_heads=2, head_dim=4, state_size=4, n_groups=1, conv_kernel=4, n_layers=1)
    mamba = Mamba2StatefulLayer(mamba_cfg)
    mamba_w = _make_mamba2_weights(mamba_cfg, seed=101)
    mamba_expected_bytes = mamba.state_bytes()
    assert mamba.state.kv_cache_bytes == 0

    rwkv_cfg = Rwkv7Config(dim=8, n_layers=1, n_heads=2, head_dim=4, vocab_size=16, ffn_dim=16, decay_lora=4, a_lora=4, g_lora=4)
    rwkv = Rwkv7StatefulLayer(rwkv_cfg)
    rwkv_lw = _make_rwkv7_layer_weights(rwkv_cfg, seed=102)
    rwkv_w = {"att": rwkv_lw, "ffn": rwkv_lw}
    rwkv_expected_bytes = rwkv.state_bytes()
    assert rwkv.state.kv_cache_bytes == 0

    lfm3 = Lfm3ShortConvStatefulLayer({"dim": 8, "taps": 4, "n_layers": 1})
    lfm3_w = _make_lfm3_weights(dim=8, taps=4, seed=103)
    lfm3_expected_bytes = lfm3.state_bytes()

    rt = HybridStatefulRuntime({"mamba2": mamba, "rwkv7": rwkv, "lfm3": lfm3})
    total_before = rt.state_bytes()

    xs = (rng.standard_normal((seq_len, 8)) * 0.25).astype(np.float32)
    y_m = rt.step_sequence("mamba2", 0, xs, mamba_w, start_pos=0, chunk_size=64)
    y_r = rt.step_sequence("rwkv7", 0, xs, rwkv_w, start_pos=0, chunk_size=64)
    y_l = rt.step_sequence("lfm3", 0, xs, lfm3_w, start_pos=0, chunk_size=64)

    assert y_m.shape == (seq_len, 8)
    assert y_r.shape == (seq_len, 8)
    assert y_l.shape == (seq_len, 8)
    assert np.all(np.isfinite(y_m))
    assert np.all(np.isfinite(y_r))
    assert np.all(np.isfinite(y_l))

    # Strictly constant O(1) memory regardless of whether seq_len is 64, 512, or 2048
    assert mamba.state_bytes() == mamba_expected_bytes == mamba_cfg.state_bytes
    assert rwkv.state_bytes() == rwkv_expected_bytes == rwkv_cfg.state_bytes
    assert lfm3.state_bytes() == lfm3_expected_bytes == (4 - 1) * 8 * 4
    assert rt.state_bytes() == total_before
    assert mamba.pos == seq_len
    assert rwkv.pos == seq_len
    assert lfm3.pos == seq_len

    # Verify reset restores zeroed O(1) state
    rt.reset()
    assert rt.is_zeroed()
    assert rt.state_bytes() == total_before


@pytest.mark.parametrize("seq_len,chunk_size", [(64, 16), (512, 37), (2048, 64)])
def test_mamba2_long_context_step_vs_chunked_parity(seq_len: int, chunk_size: int) -> None:
    rng = np.random.default_rng(2026 + seq_len)
    cfg = Mamba2Config(
        d_model=12,
        n_heads=4,
        head_dim=4,
        state_size=8,
        n_groups=2,
        conv_kernel=4,
        n_layers=1,
        chunk_size=chunk_size,
    )
    weights = _make_mamba2_weights(cfg, seed=201)
    xs = (rng.standard_normal((seq_len, cfg.d_model)) * 0.2).astype(np.float32)

    layer_single = Mamba2StatefulLayer(cfg)
    outs_single = np.stack(
        [layer_single.step(0, xs[t], weights, pos=t) for t in range(seq_len)],
        axis=0,
    )

    layer_chunked = Mamba2StatefulLayer(cfg)
    outs_chunked = layer_chunked.step_sequence(0, xs, weights, start_pos=0, chunk_size=chunk_size)

    assert outs_single.shape == outs_chunked.shape
    np.testing.assert_allclose(outs_chunked, outs_single, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(layer_chunked.state.conv_state, layer_single.state.conv_state, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(layer_chunked.state.ssm_state, layer_single.state.ssm_state, rtol=1e-4, atol=2e-4)
    assert layer_chunked.pos == layer_single.pos == seq_len
    assert layer_chunked.state_bytes() == layer_single.state_bytes()


@pytest.mark.parametrize("seq_len,chunk_size", [(64, 16), (512, 37), (2048, 64)])
def test_rwkv7_long_context_step_vs_chunked_parity(seq_len: int, chunk_size: int) -> None:
    rng = np.random.default_rng(3026 + seq_len)
    cfg = Rwkv7Config(
        dim=8,
        n_layers=1,
        n_heads=2,
        head_dim=4,
        vocab_size=16,
        ffn_dim=16,
        decay_lora=4,
        a_lora=4,
        g_lora=4,
    )
    lw = _make_rwkv7_layer_weights(cfg, seed=301)
    weights = {"att": lw, "ffn": lw}
    xs = (rng.standard_normal((seq_len, cfg.dim)) * 0.25).astype(np.float32)

    layer_single = Rwkv7StatefulLayer(cfg)
    outs_single = np.stack(
        [layer_single.step(0, xs[t], weights, pos=t) for t in range(seq_len)],
        axis=0,
    )

    layer_chunked = Rwkv7StatefulLayer(cfg)
    outs_chunked = layer_chunked.step_sequence(0, xs, weights, start_pos=0, chunk_size=chunk_size)

    assert outs_single.shape == outs_chunked.shape
    np.testing.assert_allclose(outs_chunked, outs_single, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(layer_chunked.state.att_x_prev, layer_single.state.att_x_prev, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(layer_chunked.state.wkv_state, layer_single.state.wkv_state, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(layer_chunked.state.ffn_x_prev, layer_single.state.ffn_x_prev, rtol=1e-5, atol=1e-5)
    assert layer_chunked.pos == layer_single.pos == seq_len
    assert layer_chunked.state_bytes() == layer_single.state_bytes()


def test_rwkv7_forward_sequence_matches_forward_step() -> None:
    rng = np.random.default_rng(3099)
    cfg = Rwkv7Config(
        dim=8,
        n_layers=2,
        n_heads=2,
        head_dim=4,
        vocab_size=12,
        ffn_dim=16,
        decay_lora=4,
        a_lora=4,
        g_lora=4,
    )
    model_weights = {
        "embed_tokens": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.2).astype(np.float32),
        "layers": [_make_rwkv7_layer_weights(cfg, seed=310 + i) for i in range(cfg.n_layers)],
        "ln_out_w": np.ones(cfg.dim, dtype=np.float32),
        "ln_out_b": np.zeros(cfg.dim, dtype=np.float32),
        "head": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.15).astype(np.float32),
    }
    tokens = [int(t) for t in rng.integers(0, cfg.vocab_size, size=128)]

    s_single = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)
    logits_single = np.stack([rwkv7_forward_step(tok, cfg, model_weights, s_single) for tok in tokens], axis=0)

    s_seq = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)
    logits_seq = rwkv7_forward_sequence(tokens, cfg, model_weights, s_seq, chunk_size=29)

    np.testing.assert_allclose(logits_seq, logits_single, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(s_seq.wkv_state, s_single.wkv_state, rtol=1e-4, atol=2e-4)
    assert s_seq.pos == s_single.pos == len(tokens)
    assert s_seq.state_bytes() == s_single.state_bytes() == cfg.state_bytes


@pytest.mark.parametrize("seq_len,chunk_size", [(64, 16), (512, 37), (2048, 64)])
def test_lfm3_long_context_step_vs_chunked_parity(seq_len: int, chunk_size: int) -> None:
    rng = np.random.default_rng(4026 + seq_len)
    dim = 12
    taps = 4
    weights = _make_lfm3_weights(dim=dim, taps=taps, seed=401)
    xs = (rng.standard_normal((seq_len, dim)) * 0.3).astype(np.float32)

    layer_single = Lfm3ShortConvStatefulLayer({"dim": dim, "taps": taps, "n_layers": 1})
    outs_single = np.stack(
        [layer_single.step(0, xs[t], weights, pos=t) for t in range(seq_len)],
        axis=0,
    )

    layer_chunked = Lfm3ShortConvStatefulLayer({"dim": dim, "taps": taps, "n_layers": 1})
    outs_chunked = layer_chunked.step_sequence(0, xs, weights, start_pos=0, chunk_size=chunk_size)

    assert outs_single.shape == outs_chunked.shape
    np.testing.assert_allclose(outs_chunked, outs_single, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(layer_chunked.conv_state, layer_single.conv_state, rtol=1e-5, atol=1e-5)
    assert layer_chunked.pos == layer_single.pos == seq_len
    assert layer_chunked.state_bytes() == layer_single.state_bytes()


def test_python_ts_stateful_wgsl_parity() -> None:
    ts_src = STATEFUL_TS_PATH.read_text(encoding="utf-8")
    wkv7_wgsl = WKV7_WGSL_PATH.read_text(encoding="utf-8")

    # Extract WGSL snippets from stateful.ts
    def _extract_export_wgsl(name: str) -> str:
        m = re.search(rf"export const {name} = /\* wgsl \*/ `([^`]+)`;", ts_src, re.DOTALL)
        assert m is not None, f"Missing WGSL export {name} in stateful.ts"
        return m.group(1)

    shader_sources: dict[str, str] = {
        "MAMBA2_STEP": _extract_export_wgsl("MAMBA2_STEP"),
        "SHORT_CONV": _extract_export_wgsl("SHORT_CONV"),
        "CONV_STATE": _extract_export_wgsl("CONV_STATE"),
        "WKV7_STEP": wkv7_wgsl,
    }

    layers: list[RecurrentStateStep] = [
        Mamba2StatefulLayer(
            Mamba2Config(d_model=16, n_heads=4, head_dim=4, state_size=8, n_groups=2, conv_kernel=4, n_layers=1)
        ),
        Rwkv7StatefulLayer(
            Rwkv7Config(dim=16, n_layers=1, n_heads=4, head_dim=4, vocab_size=32, ffn_dim=32, decay_lora=4, a_lora=4, g_lora=4)
        ),
        Lfm3ShortConvStatefulLayer({"dim": 16, "taps": 3, "n_layers": 1}),
    ]

    for layer in layers:
        spec = layer.state_spec()
        wgsl = shader_sources[spec.shader_key]

        # Check @workgroup_size(64)
        wg_match = re.search(r"@workgroup_size\((\d+)\)", wgsl)
        assert wg_match is not None
        assert int(wg_match.group(1)) == spec.workgroup_size

        # Check exact @binding(...) count matches Python spec
        bindings = [int(b) for b in re.findall(r"@binding\((\d+)\)", wgsl)]
        assert bindings == list(range(spec.binding_count))
        assert spec.state_binding in bindings

        # Check TS RECURRENT_STATE_SPECS declares matching family metadata
        assert f'familyKind: "{spec.family_kind}"' in ts_src
        assert f'shaderKey: "{spec.shader_key}"' in ts_src
        assert f"bindingCount: {spec.binding_count}" in ts_src
        assert f"stateBinding: {spec.state_binding}" in ts_src
        assert f"workgroupSize: {spec.workgroup_size}" in ts_src
        assert f"paramsU32Len: {spec.params_u32_len}" in ts_src
        if spec.state_shader_key is not None:
            assert spec.state_shader_key in shader_sources
            assert f'stateShaderKey: "{spec.state_shader_key}"' in ts_src
