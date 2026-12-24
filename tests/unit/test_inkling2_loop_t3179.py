"""Unit tests for Inkling-2-Mini (inkling2_loop) reference engine (T3179.2)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from engine.inkling2_loop import (
    Inkling2LayerWeights,
    Inkling2LoopCache,
    Inkling2LoopConfig,
    Inkling2LoopControllerWeights,
    Inkling2LoopWeights,
    attn_res_mix,
    build_inkling2_loop_schedule,
    causal_short_conv,
    expected_inkling2_loop_tensor_names,
    inkling2_loop_forward,
    l2_clip,
    loop_control,
    plan_inkling2_loop_memory,
    plan_inkling2_loop_runtime,
    situ_activation,
)
from numpy.typing import NDArray


def _rand(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.08) -> NDArray[np.float32]:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _make_tiny_config() -> Inkling2LoopConfig:
    # 6 physical layers, attn_res_block_size=2, core=[2, 4) with 3 passes -> 6 + 2*2 = 10 slots
    # Layer 1, 3, 5 are full attention; 0, 2, 4 are SWA
    return Inkling2LoopConfig(
        n_embd=16,
        n_phys=6,
        n_head=4,
        n_head_kv=2,
        head_dim=4,
        n_vocab_padded=32,
        n_vocab_unpadded=28,
        n_expert=6,
        n_expert_used=2,
        n_ff_exp=8,
        is_swa=(True, False, True, False, True, False),
        swa_window=4,
        n_relative=4,
        n_relative_extent=8,
        f_relative_clip=8.0,
        f_qk_clip=10.0,
        n_log_scale_floor=2,
        f_log_scale_alpha=0.1,
        f_norm_rms_eps=1e-6,
        n_shortconv_l_cache=4,
        attn_res_block_size=2,
        situ_beta=4.0,
        situ_linear_beta=25.0,
        expert_weights_scale=2.0,
        f_final_logit_softcapping=30.0,
        core_start=2,
        core_end=4,
        n_passes=3,
        gate_rank=4,
    )


def _make_tiny_weights(cfg: Inkling2LoopConfig, seed: int = 42) -> Inkling2LoopWeights:
    rng = np.random.default_rng(seed)
    layers: list[Inkling2LayerWeights] = []
    for ip in range(cfg.n_phys):
        is_swa = cfg.is_swa[ip]
        n_extent = cfg.swa_window if is_swa else cfg.n_relative_extent
        layers.append(
            Inkling2LayerWeights(
                wq=_rand(rng, (cfg.n_head * cfg.head_dim, cfg.n_embd)),
                wk=_rand(rng, (cfg.n_kv_dim, cfg.n_embd)),
                wv=_rand(rng, (cfg.n_kv_dim, cfg.n_embd)),
                wo=_rand(rng, (cfg.n_embd, cfg.n_head * cfg.head_dim)),
                wqkv_gate=_rand(rng, (cfg.n_head * cfg.head_dim, cfg.n_embd)),
                attn_q_clip=np.ones((cfg.n_head, cfg.head_dim), dtype=np.float32),
                attn_sink_proj=_rand(rng, (cfg.n_head, cfg.n_embd)),
                attn_rel=_rand(rng, (cfg.n_head * cfg.n_relative, cfg.n_embd)),
                attn_rel_bias=_rand(rng, (n_extent, cfg.n_relative)),
                attn_rel_clip=np.ones((cfg.n_head, cfg.n_relative), dtype=np.float32),
                attn_k_conv=_rand(rng, (cfg.n_kv_dim, cfg.n_shortconv_l_cache)),
                attn_v_conv=_rand(rng, (cfg.n_kv_dim, cfg.n_shortconv_l_cache)),
                attn_post_conv=_rand(rng, (cfg.n_embd, cfg.n_shortconv_l_cache)),
                ffn_post_conv=_rand(rng, (cfg.n_embd, cfg.n_shortconv_l_cache)),
                ffn_res_query=_rand(rng, (1, cfg.n_embd)),
                ffn_norm=np.ones((cfg.n_embd,), dtype=np.float32),
                ffn_gate_inp=_rand(rng, (cfg.n_expert, cfg.n_embd)),
                ffn_exp_probs_b=_rand(rng, (cfg.n_expert,), scale=0.02),
                ffn_gate_up_exps=_rand(rng, (cfg.n_expert, 2 * cfg.n_ff_exp, cfg.n_embd)),
                ffn_down_exps=_rand(rng, (cfg.n_expert, cfg.n_embd, cfg.n_ff_exp)),
                attn_norm=np.ones((cfg.n_embd,), dtype=np.float32) if is_swa else None,
                attn_q_inp_norm=None if is_swa else np.ones((cfg.n_embd,), dtype=np.float32),
                attn_k_inp_norm=None if is_swa else np.ones((cfg.n_embd,), dtype=np.float32),
                attn_v_inp_norm=None if is_swa else np.ones((cfg.n_embd,), dtype=np.float32),
                attn_k_conv_proj=None
                if is_swa
                else _rand(rng, (cfg.n_head_kv * cfg.n_shortconv_l_cache, cfg.n_embd)),
                attn_v_conv_proj=None
                if is_swa
                else _rand(rng, (cfg.n_head_kv * cfg.n_shortconv_l_cache, cfg.n_embd)),
                attn_res_query=None
                if ip == 0
                else _rand(rng, (1 if is_swa else 3, cfg.n_embd)),
            )
        )

    loop_layers: list[Inkling2LoopControllerWeights] = [
        Inkling2LoopControllerWeights(
            msg_query=_rand(rng, (4, cfg.n_embd)),
            ctrl_down=(
                _rand(rng, (cfg.gate_rank, 2 * cfg.n_embd)),
                _rand(rng, (cfg.gate_rank, 2 * cfg.n_embd)),
                _rand(rng, (cfg.gate_rank, 2 * cfg.n_embd)),
                _rand(rng, (cfg.gate_rank, 2 * cfg.n_embd)),
            ),
            ctrl_gain=(
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
            ),
            ctrl_forget=(
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
                _rand(rng, (cfg.n_embd, cfg.gate_rank)),
            ),
        )
        for _ in range(cfg.core_start, cfg.core_end)
    ]

    return Inkling2LoopWeights(
        tok_embd=_rand(rng, (cfg.n_vocab_padded, cfg.n_embd)),
        tok_norm=np.ones((cfg.n_embd,), dtype=np.float32),
        output=_rand(rng, (cfg.n_vocab_padded, cfg.n_embd)),
        output_norm=np.ones((cfg.n_embd,), dtype=np.float32),
        output_res_query=_rand(rng, (1, cfg.n_embd)),
        layers=tuple(layers),
        loop_layers=tuple(loop_layers),
    )


def test_gguf_metadata_parsing_matches_inkling2_mini() -> None:
    meta = {
        "general.architecture": "inkling2_loop",
        "inkling2_loop.embedding_length": 2304,
        "inkling2_loop.block_count": 24,
        "inkling2_loop.attention.head_count": 24,
        "inkling2_loop.attention.head_count_kv": 8,
        "inkling2_loop.attention.key_length": 128,
        "inkling2_loop.vocab_size": 201024,
        "inkling2_loop.vocab_size_unpadded": 200058,
        "inkling2_loop.expert_count": 128,
        "inkling2_loop.expert_used_count": 8,
        "inkling2_loop.expert_feed_forward_length": 1152,
        "inkling2_loop.attention.sliding_window": 1024,
        "inkling2_loop.attention.sliding_window_pattern": [
            i not in (5, 11, 17, 23) for i in range(24)
        ],
        "inkling2_loop.attention.relative_length": 16,
        "inkling2_loop.attention.relative_extent": 1024,
        "inkling2_loop.attention.relative_clip": 8.0,
        "inkling2_loop.attention.qk_clip": 22.627417,
        "inkling2_loop.attention.log_scale_floor": 8192,
        "inkling2_loop.attention.log_scale_alpha": 0.1,
        "inkling2_loop.attention.layer_norm_rms_epsilon": 1e-6,
        "inkling2_loop.shortconv.l_cache": 4,
        "inkling2_loop.attn_res.block_size": 6,
        "inkling2_loop.activation.situ_beta": 4.0,
        "inkling2_loop.activation.situ_linear_beta": 25.0,
        "inkling2_loop.expert_weights_scale": 8.0,
        "inkling2_loop.final_logit_softcapping": 30.0,
        "inkling2_loop.loop.start": 6,
        "inkling2_loop.loop.end": 18,
        "inkling2_loop.loop.count": 3,
        "inkling2_loop.loop.gate_rank": 64,
    }
    cfg = Inkling2LoopConfig.from_gguf_metadata(meta)
    assert cfg.n_phys == 24
    assert cfg.n_slots == 48
    assert cfg.layer_phys(24) == 6
    assert cfg.layer_phys(35) == 17
    assert cfg.layer_phys(36) == 6
    assert cfg.layer_phys(47) == 17
    assert sum(1 for s in range(cfg.n_slots) if not cfg.slot_is_swa(s)) == 8
    tensor_names = expected_inkling2_loop_tensor_names(cfg)
    assert "blk.6.loop_msg_query.weight" in tensor_names
    assert "blk.17.loop_ffn_ctrl_forget.weight" in tensor_names
    assert "blk.5.attn_q_inp_norm.weight" in tensor_names
    assert "blk.0.attn_norm.weight" in tensor_names


def test_l2_clip_and_situ_bounds() -> None:
    x = np.array([[30.0, 40.0], [3.0, 4.0]], dtype=np.float32)
    clipped = l2_clip(x, None, 10.0)
    norms = np.linalg.norm(clipped, axis=-1)
    assert np.allclose(norms, [10.0, 5.0], atol=1e-5)

    gate = np.array([100.0, -100.0], dtype=np.float32)
    up = np.array([200.0, 200.0], dtype=np.float32)
    out = situ_activation(gate, up, beta=4.0, linear_beta=25.0)
    assert np.all(np.isfinite(out))
    assert float(out[0]) < 4.0 * 25.0


def test_prefill_matches_step_by_step_decode() -> None:
    cfg = _make_tiny_config()
    weights = _make_tiny_weights(cfg, seed=123)
    tokens = [1, 5, 12, 3, 27, 8]

    # Full-sequence prefill
    cache_full = Inkling2LoopCache(cfg, max_seq_len=16)
    logits_full = inkling2_loop_forward(tokens, weights, cache_full)
    assert logits_full.shape == (len(tokens), cfg.n_vocab_unpadded)
    assert np.all(np.isfinite(logits_full))
    assert float(np.max(np.abs(logits_full))) <= cfg.f_final_logit_softcapping + 1e-5

    # Token-by-token autoregressive decode (verifies KV + SWA + 48-slot conv states)
    cache_step = Inkling2LoopCache(cfg, max_seq_len=16)
    step_outputs: list[NDArray[np.float32]] = [
        inkling2_loop_forward([tok], weights, cache_step) for tok in tokens
    ]
    logits_step = np.concatenate(step_outputs, axis=0)

    assert np.allclose(logits_full, logits_step, atol=1e-4, rtol=1e-4)


def test_causal_short_conv_streaming_equivalence() -> None:
    rng = np.random.default_rng(7)
    t_len, n_ch, n_conv, n_heads = 5, 8, 4, 2
    cur = _rand(rng, (t_len, n_ch), scale=0.5)
    weight = _rand(rng, (n_ch, n_conv), scale=0.3)
    dyn = _rand(rng, (t_len, n_heads, n_conv), scale=0.2)

    out_full, state_full = causal_short_conv(cur, weight, np.zeros((n_conv - 1, n_ch), dtype=np.float32), dyn)
    state = np.zeros((n_conv - 1, n_ch), dtype=np.float32)
    outs = []
    for t in range(t_len):
        o, state = causal_short_conv(cur[t : t + 1], weight, state, dyn[t : t + 1])
        outs.append(o)
    out_step = np.concatenate(outs, axis=0)
    assert np.allclose(out_full, out_step, atol=1e-5)
    assert np.allclose(state_full, state, atol=1e-5)


def test_attn_res_mix_and_loop_control_shapes() -> None:
    rng = np.random.default_rng(9)
    b0 = _rand(rng, (3, 16))
    cur = _rand(rng, (3, 16))
    q = _rand(rng, (3, 16))
    mixed = attn_res_mix([b0], cur, q)
    assert mixed.shape == (3, 3, 16)

    out = loop_control(
        cur,
        mixed[0],
        _rand(rng, (4, 32)),
        _rand(rng, (16, 4)),
        _rand(rng, (16, 4)),
    )
    assert out.shape == (3, 16)
    assert np.all(np.isfinite(out))


def test_cache_overflow_raises() -> None:
    cfg = _make_tiny_config()
    weights = _make_tiny_weights(cfg, seed=1)
    cache = Inkling2LoopCache(cfg, max_seq_len=3)
    with pytest.raises(ValueError, match="exceeds cache max_seq_len"):
        inkling2_loop_forward([1, 2, 3, 4], weights, cache)


def test_inkling2_loop_schedule_and_hybrid_kv_memory_plan() -> None:
    """T3179.3.1: Verify 48-slot WebGPU/WASM execution schedule and 8-full + 40-SWA KV budget."""
    meta = {
        "general.architecture": "inkling2_loop",
        "inkling2_loop.embedding_length": 2304,
        "inkling2_loop.block_count": 24,
        "inkling2_loop.attention.head_count": 24,
        "inkling2_loop.attention.head_count_kv": 8,
        "inkling2_loop.attention.key_length": 128,
        "inkling2_loop.vocab_size": 201024,
        "inkling2_loop.vocab_size_unpadded": 200058,
        "inkling2_loop.expert_count": 128,
        "inkling2_loop.expert_used_count": 8,
        "inkling2_loop.expert_feed_forward_length": 1152,
        "inkling2_loop.attention.sliding_window_pattern": [
            i not in (5, 11, 17, 23) for i in range(24)
        ],
        "inkling2_loop.attention.sliding_window": 1024,
        "inkling2_loop.attention.relative_length": 16,
        "inkling2_loop.attention.relative_extent": 1024,
        "inkling2_loop.attention.relative_clip": 8.0,
        "inkling2_loop.attention.qk_clip": 22.627417,
        "inkling2_loop.attention.log_scale_floor": 8192,
        "inkling2_loop.attention.log_scale_alpha": 0.1,
        "inkling2_loop.attention.layer_norm_rms_epsilon": 1e-6,
        "inkling2_loop.shortconv.l_cache": 4,
        "inkling2_loop.attn_res.block_size": 6,
        "inkling2_loop.activation.situ_beta": 4.0,
        "inkling2_loop.activation.situ_linear_beta": 25.0,
        "inkling2_loop.expert_weights_scale": 8.0,
        "inkling2_loop.final_logit_softcapping": 30.0,
        "inkling2_loop.loop.count": 3,
        "inkling2_loop.loop.start": 6,
        "inkling2_loop.loop.end": 18,
        "inkling2_loop.loop.gate_rank": 64,
    }
    cfg = Inkling2LoopConfig.from_gguf_metadata(meta)
    schedule = build_inkling2_loop_schedule(cfg)

    assert len(schedule) == 48
    # All 48 logical slots are unique and cover 0..47
    assert sorted(s.slot for s in schedule) == list(range(48))
    # Prologue (0..5), 3 core passes (6..17 x 3), Epilogue (18..23)
    assert [s.phys_layer for s in schedule[:6]] == list(range(6))
    assert [s.phys_layer for s in schedule[6:18]] == list(range(6, 18))
    assert [s.phys_layer for s in schedule[18:30]] == list(range(6, 18))
    assert [s.phys_layer for s in schedule[30:42]] == list(range(6, 18))
    assert [s.phys_layer for s in schedule[42:]] == list(range(18, 24))
    # Loop controllers active only on pass >= 1 (steps 18..41)
    assert all(not s.uses_loop_ctrl for s in schedule[:18])
    assert all(s.uses_loop_ctrl for s in schedule[18:42])
    assert all(not s.uses_loop_ctrl for s in schedule[42:])

    # At 131,072 context with fp16 KV: 8 full slots + 40 SWA-1024 slots saves >5x vs 48 full slots
    mem = plan_inkling2_loop_memory(cfg, max_seq_len=131072, kv_bytes_per_elem=2)
    assert mem["n_slots"] == 48
    assert mem["full_attn_slots"] == 8
    assert mem["swa_slots"] == 40
    assert mem["kv_total_bytes"] < mem["naive_full_kv_bytes"] // 5
    assert mem["shortconv_state_bytes"] > 0

    # Runtime plan classifies GPU fit cleanly
    plan_alone = plan_inkling2_loop_runtime(
        cfg,
        model_bytes=8_665_091_680,
        max_seq_len=4096,
        max_buffer_size=12 * 1024**3,
        max_storage_binding=1024**3,
        vram_budget=12 * 1024**3,
    )
    assert plan_alone["arch"] == "inkling2_loop"
    assert plan_alone["schedule_len"] == 48
    assert plan_alone["gpu_fit"]["mode"] == "gpu-alone"

    plan_hybrid = plan_inkling2_loop_runtime(
        cfg,
        model_bytes=12_576_098_272,
        max_seq_len=4096,
        max_buffer_size=8 * 1024**3,
        max_storage_binding=512 * 1024**2,
        vram_budget=4 * 1024**3,
    )
    assert plan_hybrid["gpu_fit"]["mode"] == "gpu-hybrid"


def test_inkling2_non_looped_schedule_and_validation() -> None:
    cfg = replace(_make_tiny_config(), n_passes=1, core_start=0, core_end=0, gate_rank=0)
    schedule = build_inkling2_loop_schedule(cfg)
    assert len(schedule) == cfg.n_phys
    assert all(s.pass_idx == 0 and not s.uses_loop_ctrl for s in schedule)

    with pytest.raises(ValueError, match="max_seq_len"):
        plan_inkling2_loop_memory(cfg, max_seq_len=0)
    with pytest.raises(ValueError, match="kv_bytes_per_elem"):
        plan_inkling2_loop_memory(cfg, max_seq_len=16, kv_bytes_per_elem=3)
