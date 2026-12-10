"""T960.3.1: Unit & synthetic checkpoint tests for Llama 4 (iRoPE, Chunked Attention, Shared+Routed MoE)."""
from __future__ import annotations

import numpy as np
from convert.families import FAMILIES
from convert.families.llama4 import (
    LLAMA4,
    convert_llama4_checkpoint,
    convert_llama4_layer_weights,
    extract_llama4_config,
)
from engine.layers import (
    apply_irope,
    chunked_attention_bounds,
    chunked_attention_mask,
    llama4_attention_step,
    nope_temperature_scale,
)
from engine.llama4 import Llama4Config, Llama4KvCache, llama4_forward_step, llama4_layer_forward_step
from engine.moe import shared_routed_moe_forward, silu, topk_route


def _make_synthetic_llama4(
    *,
    seed: int = 42,
    fused_gate_up: bool = False,
    interleave_moe_step: int = 1,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    dim = 16
    n_layers = 4
    n_heads = 4
    n_kv_heads = 2
    head_dim = 4
    vocab_size = 24
    n_experts = 4
    expert_dim = 8
    shared_dim = 8
    dense_dim = 12

    config: dict[str, object] = {
        "model_type": "llama4_text",
        "hidden_size": dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_position_embeddings": 32,
        "rope_theta": 500000.0,
        "rms_norm_eps": 1e-5,
        "attention_chunk_size": 3,
        "no_rope_layer_interval": 4,  # layer 3 is NoPE global; layers 0,1,2 are RoPE chunked
        "attn_temperature_tuning": True,
        "floor_scale": 2.0,
        "attn_scale": 0.15,
        "use_qk_norm": False,
        "num_local_experts": n_experts,
        "num_experts_per_tok": 2,
        "intermediate_size": expert_dim,
        "intermediate_size_mlp": dense_dim,
        "shared_expert_intermediate_size": shared_dim,
        "interleave_moe_layer_step": interleave_moe_step,
        "router_act": "sigmoid",
        "norm_topk_prob": False,
    }

    def rand(*shape: int, scale: float = 0.2) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rand(vocab_size, dim, scale=0.3),
        "model.norm.weight": (1.0 + rand(dim, scale=0.05)).astype(np.float32),
        "lm_head.weight": rand(vocab_size, dim, scale=0.2),
    }

    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[f"{p}input_layernorm.weight"] = (1.0 + rand(dim, scale=0.05)).astype(np.float32)
        tensors[f"{p}post_attention_layernorm.weight"] = (1.0 + rand(dim, scale=0.05)).astype(np.float32)
        tensors[f"{p}self_attn.q_proj.weight"] = rand(n_heads * head_dim, dim)
        tensors[f"{p}self_attn.k_proj.weight"] = rand(n_kv_heads * head_dim, dim)
        tensors[f"{p}self_attn.v_proj.weight"] = rand(n_kv_heads * head_dim, dim)
        tensors[f"{p}self_attn.o_proj.weight"] = rand(dim, n_heads * head_dim)

        is_moe = (l + 1) % interleave_moe_step == 0
        if is_moe:
            tensors[f"{p}feed_forward.router.weight"] = rand(n_experts, dim, scale=0.5)
            if fused_gate_up:
                gate_up = rand(n_experts, dim, 2 * expert_dim)
                down = rand(n_experts, expert_dim, dim)
                tensors[f"{p}feed_forward.experts.gate_up_proj"] = gate_up
                tensors[f"{p}feed_forward.experts.down_proj"] = down
            else:
                for e in range(n_experts):
                    tensors[f"{p}feed_forward.experts.{e}.gate_proj.weight"] = rand(expert_dim, dim)
                    tensors[f"{p}feed_forward.experts.{e}.down_proj.weight"] = rand(dim, expert_dim)
                    tensors[f"{p}feed_forward.experts.{e}.up_proj.weight"] = rand(expert_dim, dim)
            tensors[f"{p}feed_forward.shared_expert.gate_proj.weight"] = rand(shared_dim, dim)
            tensors[f"{p}feed_forward.shared_expert.down_proj.weight"] = rand(dim, shared_dim)
            tensors[f"{p}feed_forward.shared_expert.up_proj.weight"] = rand(shared_dim, dim)
        else:
            tensors[f"{p}feed_forward.gate_proj.weight"] = rand(dense_dim, dim)
            tensors[f"{p}feed_forward.down_proj.weight"] = rand(dim, dense_dim)
            tensors[f"{p}feed_forward.up_proj.weight"] = rand(dense_dim, dim)

    return config, tensors


def test_llama4_family_registration_and_irope_config() -> None:
    assert FAMILIES["llama4_text"] is LLAMA4
    assert LLAMA4.title == "Llama 4"
    assert LLAMA4.gguf == "llama4"

    config, _ = _make_synthetic_llama4()
    parsed = extract_llama4_config(config)
    assert parsed["nope_layers"] == [False, False, False, True]
    assert parsed["attention_chunk_size"] == 3
    assert parsed["moe_layers"] == [True, True, True, True]

    # Explicit HF no_rope_layers (0 = NoPE, 1 = RoPE)
    explicit = {**config, "no_rope_layers": [0, 1, 0, 1]}
    assert extract_llama4_config(explicit)["nope_layers"] == [True, False, True, False]


def test_nope_bypass_temperature_scaling_and_chunked_mask() -> None:
    # 1. RoPE bypass on NoPE layers
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    cos = np.array([0.0, 0.0], dtype=np.float32)
    sin = np.array([1.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(apply_irope(x, cos, sin, is_nope=True), x)
    rotated = apply_irope(x, cos, sin, is_nope=False)
    assert not np.allclose(rotated, x)

    # 2. Long-context temperature scaling on NoPE layers
    t0 = nope_temperature_scale(0, floor_scale=8192.0, attn_scale=0.1)
    t_mid = nope_temperature_scale(8191, floor_scale=8192.0, attn_scale=0.1)
    t_far = nope_temperature_scale(32767, floor_scale=8192.0, attn_scale=0.1)
    assert t0 == 1.0
    assert t_mid > t0
    assert t_far > t_mid

    # 3. Chunked Local Attention bounds and causal block-diagonal mask
    assert chunked_attention_bounds(0, 3) == (0, 1)
    assert chunked_attention_bounds(2, 3) == (0, 3)
    assert chunked_attention_bounds(3, 3) == (3, 4)
    assert chunked_attention_bounds(5, 3) == (3, 6)

    mask = chunked_attention_mask(6, 3)
    expected = np.array([
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1],
    ], dtype=bool)
    np.testing.assert_array_equal(mask, expected)

    # 4. Chunked attention ignores KV cache from earlier chunks, while NoPE attends globally
    rng = np.random.default_rng(7)
    q = rng.standard_normal((2, 4)).astype(np.float32)
    k_cache = rng.standard_normal((8, 2, 4)).astype(np.float32)
    v_cache = rng.standard_normal((8, 2, 4)).astype(np.float32)

    out_local_a = llama4_attention_step(q, k_cache, v_cache, pos=4, is_nope=False, chunk_size=3)
    out_nope_a = llama4_attention_step(q, k_cache, v_cache, pos=4, is_nope=True, chunk_size=3, floor_scale=2.0)

    k_mut = k_cache.copy()
    v_mut = v_cache.copy()
    v_mut[:3] += 50.0  # mutate previous chunk [0, 1, 2]
    out_local_b = llama4_attention_step(q, k_mut, v_mut, pos=4, is_nope=False, chunk_size=3)
    out_nope_b = llama4_attention_step(q, k_mut, v_mut, pos=4, is_nope=True, chunk_size=3, floor_scale=2.0)

    np.testing.assert_allclose(out_local_a, out_local_b, atol=1e-7)
    assert np.max(np.abs(out_nope_a - out_nope_b)) > 1.0


def test_shared_plus_routed_moe_sum_path() -> None:
    rng = np.random.default_rng(11)
    dim, n_experts, expert_dim, shared_dim = 12, 4, 6, 8
    x = rng.standard_normal(dim).astype(np.float32)
    router = rng.standard_normal((n_experts, dim)).astype(np.float32)
    ew1 = rng.standard_normal((n_experts, expert_dim, dim)).astype(np.float32) * 0.2
    ew2 = rng.standard_normal((n_experts, dim, expert_dim)).astype(np.float32) * 0.2
    ew3 = rng.standard_normal((n_experts, expert_dim, dim)).astype(np.float32) * 0.2
    sw1 = rng.standard_normal((shared_dim, dim)).astype(np.float32) * 0.2
    sw2 = rng.standard_normal((dim, shared_dim)).astype(np.float32) * 0.2
    sw3 = rng.standard_normal((shared_dim, dim)).astype(np.float32) * 0.2

    combined = shared_routed_moe_forward(
        x, router, ew1, ew2, ew3, top_k=2, shared_w1=sw1, shared_w2=sw2, shared_w3=sw3,
        router_act="sigmoid", norm_topk_prob=False,
    )
    ids, weights = topk_route(x, router, top_k=2, norm_topk_prob=False, router_act="sigmoid")
    routed_ref = sum(
        np.float32(w) * (ew2[int(i)] @ (silu(ew1[int(i)] @ x) * (ew3[int(i)] @ x)))
        for i, w in zip(ids, weights, strict=False)
    )
    shared_ref = sw2 @ (silu(sw1 @ x) * (sw3 @ x))
    np.testing.assert_allclose(combined, routed_ref + shared_ref, atol=1e-6)


def test_synthetic_llama4_conversion_and_forward_pass() -> None:
    # Test both split experts and fused gate_up_proj + interleaved dense/MoE
    for fused, step in ((False, 1), (True, 2)):
        config, tensors = _make_synthetic_llama4(seed=99, fused_gate_up=fused, interleave_moe_step=step)
        cfg_dict, weights = convert_llama4_checkpoint(config, tensors)
        cfg = Llama4Config.from_dict(cfg_dict)
        cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)

        logits_seq = []
        for pos, tok in enumerate((1, 5, 12, 3, 7)):
            logits = llama4_forward_step(tok, pos, cfg, weights, cache)
            assert logits.shape == (cfg.vocab_size,)
            assert np.all(np.isfinite(logits))
            logits_seq.append(logits)

        # Verify layer 0 (RoPE chunked) and layer 3 (NoPE global) both ran cleanly
        assert weights["layers"][0]["is_nope"] is False
        assert weights["layers"][0]["chunk_size"] == 3
        assert weights["layers"][3]["is_nope"] is True
        assert weights["layers"][3]["chunk_size"] is None

        # Verify single-layer helper matches full path structure
        layer0_direct = convert_llama4_layer_weights(tensors, cfg_dict, layer_idx=0)
        cache2 = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
        y0 = llama4_layer_forward_step(weights["embed_tokens"][1], 0, 0, cfg, layer0_direct, cache2)
        assert y0.shape == (cfg.dim,)
        assert np.all(np.isfinite(y0))
