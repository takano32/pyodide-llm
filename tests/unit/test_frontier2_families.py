"""T3100: Unit tests for wave-2 2025-2026 frontier LLM converter families."""

from __future__ import annotations

import numpy as np
import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    KNOWN_ARCHITECTURES,
    resolve_gguf_arch,
)
from convert.families.frontier2 import (
    BAILING_MOE,
    COHERE3,
    DOTS1,
    GLM4_5,
    GROK,
    KIMI_K2,
    QWEN3_NEXT,
    STEP3,
    convert_bailing_moe_weights,
    convert_dots1_weights,
    convert_grok_layer_weights,
    convert_kimi_k2_layer_weights,
    convert_qwen3_next_layer_weights,
    extract_bailing_moe_config,
    extract_cohere3_config,
    extract_dots1_config,
    extract_glm4_5_config,
    extract_grok_config,
    extract_kimi_k2_config,
    extract_qwen3_next_config,
    extract_step3_config,
    resolve_cohere3_layer_types,
    resolve_qwen3_next_layer_types,
    step3_before,
)

BASE: dict[str, object] = {
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 8,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 1024,
}


def _gguf_reader(values: dict[str, object]):
    def _read(name: str, default: object = None) -> object:
        return values.get(name, default)

    return _read


def test_registry_and_gguf_mapping() -> None:
    expected = {
        "qwen3_next": (QWEN3_NEXT, "Qwen3-Next", "qwen3next"),
        "kimi_k2": (KIMI_K2, "Kimi K2", "kimi_k2"),
        "glm4_5": (GLM4_5, "GLM-4.5", "glm4_5"),
        "bailing_moe": (BAILING_MOE, "Bailing MoE", "bailingmoe"),
        "step3": (STEP3, "Step-3", "step3"),
        "dots1": (DOTS1, "dots.llm1", "dots1"),
        "grok": (GROK, "Grok", "grok"),
        "cohere3": (COHERE3, "Cohere3", "cohere3"),
    }
    for model_type, (family, title, gguf_arch) in expected.items():
        assert FAMILIES[model_type] is family
        assert family.title == title
        assert family.gguf == gguf_arch
        assert GGUF[gguf_arch] == (model_type, family)


@pytest.mark.parametrize(
    ("hf_arch", "model_type"),
    [
        ("Qwen3NextForCausalLM", "qwen3_next"),
        ("KimiK2ForCausalLM", "kimi_k2"),
        ("Glm4_5ForCausalLM", "glm4_5"),
        ("Glm4_5MoeForCausalLM", "glm4_5"),
        ("BailingMoeForCausalLM", "bailing_moe"),
        ("BailingMoeV2ForCausalLM", "bailing_moe"),
        ("Step3ForCausalLM", "step3"),
        ("Step3VLForConditionalGeneration", "step3"),
        ("Dots1ForCausalLM", "dots1"),
        ("Grok1ModelForCausalLM", "grok"),
        ("GrokForCausalLM", "grok"),
        ("Cohere3ForCausalLM", "cohere3"),
    ],
)
def test_known_architectures_mapping(hf_arch: str, model_type: str) -> None:
    assert KNOWN_ARCHITECTURES[hf_arch] == model_type


@pytest.mark.parametrize(
    ("alias", "expected_gguf"),
    [
        ("qwen3-next", "qwen3next"),
        ("qwen3_next", "qwen3next"),
        ("qwen3.next", "qwen3next"),
        ("kimi-k2", "kimi_k2"),
        ("kimi2", "kimi_k2"),
        ("glm-4.5", "glm4_5"),
        ("glm45", "glm4_5"),
        ("glm4_5", "glm4_5"),
        ("bailing_moe", "bailingmoe"),
        ("bailing-moe", "bailingmoe"),
        ("bailingmoe2", "bailingmoe"),
        ("ling", "bailingmoe"),
        ("step-3", "step3"),
        ("step3_vl", "step3"),
        ("dots.llm1", "dots1"),
        ("dots-1", "dots1"),
        ("dots_1", "dots1"),
        ("grok-1", "grok"),
        ("grok1", "grok"),
        ("grok-2", "grok"),
        ("grok2", "grok"),
        ("cohere-3", "cohere3"),
        ("command-a-v2", "cohere3"),
        # Preserve pre-existing aliases asserted by existing tests
        ("command-a", "cohere2"),
        ("glm4.5", "glm4moe"),
    ],
)
def test_gguf_arch_aliases(alias: str, expected_gguf: str) -> None:
    assert resolve_gguf_arch(alias) == expected_gguf


def test_qwen3_next_config_and_layer_types() -> None:
    cfg = extract_qwen3_next_config(
        {
            **BASE,
            "n_routed_experts": 512,
            "num_experts_per_tok": 10,
            "n_shared_experts": 1,
            "moe_intermediate_size": 512,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
        }
    )
    assert cfg["n_routed_experts"] == 512
    assert cfg["num_experts_per_tok"] == 10
    assert cfg["n_shared_experts"] == 1
    assert cfg["partial_rotary_factor"] == pytest.approx(0.25)
    assert cfg["layer_types"] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    explicit = resolve_qwen3_next_layer_types(
        {"num_hidden_layers": 3, "layer_types": ["full", "linear", "full_attention"]}
    )
    assert explicit == ["full_attention", "linear_attention", "full_attention"]


def test_qwen3_next_tensor_mapping_hf_and_gguf() -> None:
    w = np.ones((4, 4), dtype=np.float32)
    hf_out = convert_qwen3_next_layer_weights(
        {
            "model.layers.1.self_attn.q_norm.weight": w,
            "model.layers.1.self_attn.k_norm.weight": w,
            "model.layers.1.linear_attn.in_proj_qkvz.weight": w,
            "model.layers.1.linear_attn.out_proj.weight": w,
            "model.layers.1.linear_attn.conv1d.weight": w,
            "model.layers.1.linear_attn.A_log": w,
            "model.layers.1.linear_attn.dt_bias": w,
            "model.layers.1.mlp.gate.weight": w,
            "model.layers.1.mlp.shared_expert_gate.weight": w,
        },
        layer_idx=1,
    )
    assert set(hf_out) == {
        "q_norm",
        "k_norm",
        "linear_qkv",
        "linear_out",
        "linear_conv1d",
        "linear_a_log",
        "linear_dt_bias",
        "moe_router",
        "moe_shared_gate",
    }

    gguf_out = convert_qwen3_next_layer_weights(
        {
            "blk.0.attn_qkv.weight": w,
            "blk.0.ssm_out.weight": w,
            "blk.0.ffn_gate_inp.weight": w,
        },
        layer_idx=0,
    )
    assert set(gguf_out) == {"linear_qkv", "linear_out", "moe_router"}


def test_kimi_k2_config_and_weights() -> None:
    raw = {
        **BASE,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
    }
    cfg = extract_kimi_k2_config(raw)
    assert cfg["kv_lora_rank"] == 512
    assert cfg["q_lora_rank"] == 1536
    assert cfg["n_routed_experts"] == 384
    assert cfg["routed_scaling_factor"] == pytest.approx(2.827)

    small = {
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "kv_lora_rank": 16,
        "q_lora_rank": 12,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
    }
    out = convert_kimi_k2_layer_weights(
        {
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": np.ones((16 + 4, 32), dtype=np.float32),
            "model.layers.0.self_attn.kv_a_layernorm.weight": np.ones((16,), dtype=np.float32),
            "model.layers.0.self_attn.kv_b_proj.weight": np.ones((2 * (8 + 8), 16), dtype=np.float32),
            "model.layers.0.self_attn.q_a_proj.weight": np.ones((12, 32), dtype=np.float32),
            "model.layers.0.self_attn.q_a_layernorm.weight": np.ones((12,), dtype=np.float32),
            "model.layers.0.self_attn.q_b_proj.weight": np.ones((2 * (8 + 4), 12), dtype=np.float32),
            "model.layers.0.self_attn.o_proj.weight": np.ones((32, 2 * 8), dtype=np.float32),
            "model.layers.0.mlp.gate.weight": np.ones((4, 32), dtype=np.float32),
            "model.layers.0.mlp.gate.e_score_correction_bias": np.zeros((4,), dtype=np.float32),
        },
        small,
        layer_idx=0,
    )
    assert out["w_dkv"].shape == (16, 32)
    assert out["w_kr"].shape == (4, 32)
    assert "moe_router" in out
    assert "moe_router_bias" in out


def test_glm4_5_and_dots1_and_bailing_moe_configs() -> None:
    glm_cfg = extract_glm4_5_config({**BASE, "n_routed_experts": 128, "num_experts_per_tok": 8})
    assert glm_cfg["partial_rotary_factor"] == pytest.approx(0.5)
    assert glm_cfg["n_routed_experts"] == 128

    dots_cfg = extract_dots1_config({**BASE, "n_routed_experts": 128, "n_shared_experts": 2, "n_group": 8})
    assert dots_cfg["n_routed_experts"] == 128
    assert dots_cfg["n_shared_experts"] == 2
    assert dots_cfg["n_group"] == 8

    bailing_cfg = extract_bailing_moe_config({**BASE, "use_qkv_bias": True, "n_routed_experts": 64})
    assert bailing_cfg["use_qkv_bias"] is True
    assert bailing_cfg["n_routed_experts"] == 64

    w = np.ones((4, 4), dtype=np.float32)
    assert set(
        convert_bailing_moe_weights(
            {
                "model.layers.0.attention.query_key_value.weight": w,
                "model.layers.0.attention.dense.weight": w,
                "model.layers.0.attention.query_layernorm.weight": w,
                "model.layers.0.attention.key_layernorm.weight": w,
                "model.layers.0.mlp.gate.weight": w,
            }
        )
    ) == {"qkv", "wo", "q_norm", "k_norm", "moe_router"}

    assert set(
        convert_dots1_weights(
            {
                "blk.0.attn_q_norm.weight": w,
                "blk.0.attn_k_norm.weight": w,
                "blk.0.ffn_gate_inp.weight": w,
            }
        )
    ) == {"q_norm", "k_norm", "moe_router"}


def test_step3_multimodal_lift_and_config() -> None:
    lifted = step3_before(
        {
            "model_type": "step3_vl",
            "text_config": {**BASE, "moe_num_experts": 48, "moe_top_k": 3},
        }
    )
    assert lifted["model_type"] == "step3"
    assert lifted["num_experts"] == 48
    assert lifted["num_experts_per_tok"] == 3

    cfg = extract_step3_config(lifted)
    assert cfg["n_routed_experts"] == 48
    assert cfg["num_experts_per_tok"] == 3


def test_grok_config_and_weights() -> None:
    cfg = extract_grok_config({**BASE, "num_local_experts": 8, "num_experts_per_tok": 2, "max_attn_value": 25.0})
    assert cfg["n_routed_experts"] == 8
    assert cfg["max_attn_value"] == pytest.approx(25.0)
    assert cfg["embedding_multiplier_scale"] > 1.0

    w = np.ones((4, 4), dtype=np.float32)
    out = convert_grok_layer_weights(
        {
            "model.layers.0.post_attention_layernorm.weight": w,
            "model.layers.0.post_feedforward_layernorm.weight": w,
            "model.layers.0.block_sparse_moe.gate.weight": w,
        }
    )
    assert set(out) == {"post_attn_norm", "post_ffn_norm", "moe_router"}


def test_cohere3_config_and_layer_types() -> None:
    cfg = extract_cohere3_config({**BASE, "logit_scale": 0.0625, "sliding_window_pattern": 4})
    assert cfg["use_parallel_residual"] is True
    assert cfg["logit_scale"] == pytest.approx(0.0625)
    assert cfg["layer_types"] == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert resolve_cohere3_layer_types({"num_hidden_layers": 2, "layer_types": ["global", "sliding"]}) == [
        "full_attention",
        "sliding_attention",
    ]


def test_gguf_config_readers() -> None:
    base_meta = {
        "block_count": 4,
        "embedding_length": 128,
        "feed_forward_length": 256,
        "attention.head_count": 8,
        "attention.head_count_kv": 2,
        "attention.key_length": 16,
        "context_length": 512,
        "expert_count": 16,
        "expert_used_count": 2,
    }
    reader = _gguf_reader(
        {
            **base_meta,
            "full_attention_interval": 4,
            "ssm.conv_kernel": 4,
            "attention.kv_lora_rank": 64,
            "attention.q_lora_rank": 32,
            "expert_weights_scale": 2.5,
            "leading_dense_block_count": 1,
            "attention.clamp_kqv": 30.0,
            "logit_scale": 0.5,
            "attention.sliding_window": 2048,
            "attention.sliding_window_pattern": 4,
        }
    )
    assert QWEN3_NEXT.gguf_config is not None
    assert KIMI_K2.gguf_config is not None
    assert GLM4_5.gguf_config is not None
    assert GROK.gguf_config is not None
    assert COHERE3.gguf_config is not None
    assert QWEN3_NEXT.gguf_config(reader, {})["full_attention_interval"] == 4
    assert KIMI_K2.gguf_config(reader, {})["routed_scaling_factor"] == pytest.approx(2.5)
    assert GLM4_5.gguf_config(reader, {})["first_k_dense_replace"] == 1
    assert GROK.gguf_config(reader, {})["max_attn_value"] == pytest.approx(30.0)
    c3 = COHERE3.gguf_config(reader, {})
    assert c3["logit_scale"] == pytest.approx(0.5)
    assert c3["sliding_window"] == 2048


def test_error_handling() -> None:
    with pytest.raises(ValueError, match="not a mapping"):
        extract_qwen3_next_config("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        extract_glm4_5_config({**BASE, "hidden_size": True})
    with pytest.raises(ValueError, match=">= 1"):
        extract_dots1_config({**BASE, "num_hidden_layers": 0})
    with pytest.raises(ValueError, match="finite and > 0"):
        extract_cohere3_config({**BASE, "logit_scale": float("nan")})
    with pytest.raises(ValueError, match="max_attn_value"):
        extract_grok_config({**BASE, "max_attn_value": -1.0})
    with pytest.raises(ValueError, match="non-finite"):
        convert_dots1_weights({"blk.0.attn_q_norm.weight": np.array([1.0, float("inf")], dtype=np.float32)})
