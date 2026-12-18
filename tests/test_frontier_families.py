"""T3069: Unit tests for emerging frontier LLM converter families and Lightning Attention."""

from __future__ import annotations

import numpy as np
import pytest
from convert.families import (
    FAMILIES,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.frontier import (
    convert_ernie45_moe_weights,
    convert_moonlight_layer_weights,
    extract_ernie45_config,
    extract_hunyuan_config,
    extract_minimax_config,
    extract_moonlight_config,
    extract_seed_oss_config,
    resolve_hunyuan_cla_map,
    resolve_minimax_attn_types,
)
from engine.lightning_attn import (
    LightningAttnState,
    compute_lightning_decay_slopes,
    lightning_attn_prefill,
    lightning_attn_step,
)
from llama2_convert import normalize

FRONTIER_MODEL_TYPES = (
    "moonlight",
    "kimi_vl",
    "ernie4_5",
    "ernie4_5_moe",
    "seed_oss",
    "hunyuan",
    "minimax",
)


def test_frontier_registry_entries():
    for model_type in FRONTIER_MODEL_TYPES:
        assert model_type in FAMILIES
        assert family_of({"model_type": model_type}) is FAMILIES[model_type]

    assert KNOWN_ARCHITECTURES["MoonlightForCausalLM"] == "moonlight"
    assert KNOWN_ARCHITECTURES["KimiVLForConditionalGeneration"] == "kimi_vl"
    assert KNOWN_ARCHITECTURES["Ernie4_5_ForCausalLM"] == "ernie4_5"
    assert KNOWN_ARCHITECTURES["Ernie4_5_MoeForCausalLM"] == "ernie4_5_moe"
    assert KNOWN_ARCHITECTURES["SeedOssForCausalLM"] == "seed_oss"
    assert KNOWN_ARCHITECTURES["HunYuanDenseV1ForCausalLM"] == "hunyuan"
    assert KNOWN_ARCHITECTURES["HunYuanMoEV1ForCausalLM"] == "hunyuan"
    assert KNOWN_ARCHITECTURES["MiniMaxText01ForCausalLM"] == "minimax"
    assert KNOWN_ARCHITECTURES["MiniMaxM1ForCausalLM"] == "minimax"

    assert resolve_gguf_arch("kimi-vl") == "moonlight"
    assert resolve_gguf_arch("ernie-4.5") == "ernie4_5"
    assert resolve_gguf_arch("ernie4.5-moe") == "ernie4_5-moe"
    assert resolve_gguf_arch("seed-oss") == "seed_oss"
    assert resolve_gguf_arch("hunyuan-moe") == "hunyuan"
    assert resolve_gguf_arch("minimax-01") == "minimax"
    assert resolve_gguf_arch("minimax-m1") == "minimax"
    assert "minimax-m1" in GGUF_ARCH_ALIASES


def test_moonlight_and_kimi_vl_config_and_weights():
    base_mla = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 6,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "n_routed_experts": 16,
        "n_shared_experts": 2,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 64,
        "max_position_embeddings": 4096,
    }
    kimi = {"model_type": "kimi_vl", "text_config": base_mla}
    normed = normalize(kimi)
    assert normed["model_type"] == "moonlight"
    assert normed["num_experts"] == 16
    assert normed["num_shared_experts"] == 2
    assert normed["rope_theta"] == 50000.0

    cfg = extract_moonlight_config(normed)
    assert cfg["kv_lora_rank"] == 8
    assert cfg["n_routed_experts"] == 16
    assert cfg["n_shared_experts"] == 2

    rng = np.random.default_rng(42)
    hf_tensors = {
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": rng.standard_normal((12, 32), dtype=np.float32),
        "model.layers.0.self_attn.kv_a_layernorm.weight": np.ones((8,), dtype=np.float32),
        "model.layers.0.self_attn.kv_b_proj.weight": rng.standard_normal((4 * 14, 8), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((4 * 10, 32), dtype=np.float32),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((32, 4 * 8), dtype=np.float32),
        "model.layers.0.mlp.gate.weight": rng.standard_normal((16, 32), dtype=np.float32),
    }
    converted = convert_moonlight_layer_weights(hf_tensors, normed, layer_idx=0)
    assert converted["w_dkv"].shape == (8, 32)
    assert converted["w_kr"].shape == (4, 32)
    assert converted["w_uk"].shape == (4, 6, 8)
    assert converted["w_uv"].shape == (4, 8, 8)
    assert converted["moe_router"].shape == (16, 32)


def test_ernie45_config_and_moe_mapping():
    raw = {
        "model_type": "ernie4_5_moe",
        "hidden_size": 64,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_hidden_layers": 12,
        "use_bias": True,
        "moe_num_experts": 64,
        "moe_k": 8,
        "moe_num_shared_experts": 1,
        "moe_intermediate_size": 32,
        "moe_layer_start_index": 2,
        "moe_layer_interval": 2,
    }
    normed = normalize(raw)
    assert normed["attention_bias"] is True
    assert normed["num_experts"] == 64
    assert normed["num_experts_per_tok"] == 8
    assert normed["rope_theta"] == 500000.0

    cfg = extract_ernie45_config(raw)
    assert cfg["moe_num_experts"] == 64
    assert cfg["moe_layer_start_index"] == 2
    assert cfg["moe_layer_interval"] == 2

    rng = np.random.default_rng(7)
    gguf_tensors = {
        "blk.3.ffn_gate_inp.weight": rng.standard_normal((64, 64), dtype=np.float32),
        "blk.3.exp_probs_b.bias": np.zeros((64,), dtype=np.float32),
        "blk.3.ffn_gate_shexp.weight": rng.standard_normal((32, 64), dtype=np.float32),
        "blk.3.ffn_down_shexp.weight": rng.standard_normal((64, 32), dtype=np.float32),
        "blk.3.ffn_up_shexp.weight": rng.standard_normal((32, 64), dtype=np.float32),
    }
    mapped = convert_ernie45_moe_weights(gguf_tensors, layer_idx=3)
    assert set(mapped) == {
        "moe_router",
        "moe_router_bias",
        "moe_shared_w1",
        "moe_shared_w2",
        "moe_shared_w3",
    }


def test_seed_oss_config_normalization():
    raw = {
        "model_type": "seed_oss",
        "hidden_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_hidden_layers": 4,
        "attention_bias": True,
        "attention_out_bias": False,
    }
    normed = normalize(raw)
    assert normed["rope_theta"] == 10000000.0
    cfg = extract_seed_oss_config(raw)
    assert cfg["head_dim"] == 16
    assert cfg["attention_bias"] is True
    assert cfg["attention_out_bias"] is False


def test_hunyuan_cla_map_and_config():
    raw = {
        "model_type": "hunyuan",
        "hidden_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_hidden_layers": 6,
        "use_cla": True,
        "cla_share_factor": 2,
        "num_experts": 16,
        "moe_topk": [2] * 6,
        "num_shared_expert": [1] * 6,
        "use_qk_norm": True,
    }
    normed = normalize(raw)
    assert normed["num_experts_per_tok"] == 2
    assert normed["num_shared_experts"] == 1
    assert resolve_hunyuan_cla_map(raw) == [0, 0, 2, 2, 4, 4]
    assert resolve_hunyuan_cla_map({**raw, "use_cla": False}) == [0, 1, 2, 3, 4, 5]

    cfg = extract_hunyuan_config(raw)
    assert cfg["cla_kv_sources"] == [0, 0, 2, 2, 4, 4]
    assert cfg["use_qk_norm"] is True


def test_minimax_config_and_attn_schedule():
    raw = {
        "model_type": "minimax",
        "hidden_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "num_hidden_layers": 16,
        "num_local_experts": 32,
        "num_experts_per_tok": 2,
        "rotary_dim": 8,
    }
    normed = normalize(raw)
    assert normed["num_experts"] == 32
    types = resolve_minimax_attn_types(raw)
    assert len(types) == 16
    assert types.count("full") == 2
    assert types[7] == "full" and types[15] == "full"
    assert types[0] == "lightning"

    explicit = {**raw, "num_hidden_layers": 4, "attn_type_list": [0, 0, 1, 0]}
    assert resolve_minimax_attn_types(explicit) == ["lightning", "lightning", "full", "lightning"]

    cfg = extract_minimax_config(raw)
    assert cfg["lightning_block_size"] == 256
    assert cfg["num_experts"] == 32


@pytest.mark.parametrize("chunk_size", [1, 4, 7, 32])
def test_lightning_attn_prefill_matches_step(chunk_size: int):
    rng = np.random.default_rng(123)
    seq_len, n_heads, d_k, d_v = 19, 4, 8, 6
    q = rng.standard_normal((seq_len, n_heads, d_k), dtype=np.float32)
    k = rng.standard_normal((seq_len, n_heads, d_k), dtype=np.float32)
    v = rng.standard_normal((seq_len, n_heads, d_v), dtype=np.float32)
    slopes = compute_lightning_decay_slopes(n_heads, layer_idx=2, num_layers=12)
    init = LightningAttnState(kv=rng.standard_normal((n_heads, d_k, d_v), dtype=np.float32) * 0.1)

    prefill_out, prefill_state = lightning_attn_prefill(
        q, k, v, slopes, initial_state=init, chunk_size=chunk_size
    )

    state = init
    step_outputs = []
    for t in range(seq_len):
        out_t, state = lightning_attn_step(q[t], k[t], v[t], state, slopes)
        step_outputs.append(out_t)
    step_out = np.stack(step_outputs, axis=0)

    np.testing.assert_allclose(prefill_out, step_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(prefill_state.kv, state.kv, rtol=1e-5, atol=1e-5)


def test_lightning_attn_validation():
    with pytest.raises(ValueError, match="layer_idx"):
        compute_lightning_decay_slopes(4, layer_idx=4, num_layers=4)
    with pytest.raises(ValueError, match="non-negative"):
        lightning_attn_step(
            np.zeros((2, 4), dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
            None,
            np.array([0.1, -0.2], dtype=np.float32),
        )
