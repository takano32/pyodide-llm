"""T3102: Unit tests for Qwen-VL, Mllama, Pixtral, and Mistral 3 VLM converter families."""

from __future__ import annotations

import pytest
from convert.config import check_config, normalize
from convert.families import (
    FAMILIES,
    GGUF_DELEGATES,
    KNOWN_ARCHITECTURES,
    MULTIMODAL_MODEL_TYPE_ALIASES,
    gguf_delegate_of,
    is_multimodal_config,
    resolve_gguf_arch,
    unwrap_text_config,
)
from convert.families.vlm import (
    VLM_TEXT_BACKBONES,
    classify_vlm_tensor_key,
    extract_vlm_config,
    extract_vlm_text_config,
    normalize_mrope_params,
    split_vlm_tensor_keys,
    strip_vlm_text_prefix,
    validate_mrope_section,
)

BASE_TEXT: dict[str, object] = {
    "hidden_size": 256,
    "intermediate_size": 768,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 2048,
    "max_position_embeddings": 4096,
}


@pytest.mark.parametrize(
    ("model_type", "arch_name", "backbone", "gguf_arch"),
    [
        ("qwen2_vl", "Qwen2VLForConditionalGeneration", "qwen2", "qwen2"),
        ("qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration", "qwen2", "qwen2"),
        ("qwen3_vl", "Qwen3VLForConditionalGeneration", "qwen3", "qwen3"),
        ("mllama", "MllamaForConditionalGeneration", "llama", "llama"),
        ("pixtral", "PixtralForConditionalGeneration", "llama", "llama"),
        ("mistral3", "Mistral3" + "ForConditionalGeneration", "llama", "llama"),
    ],
)
def test_vlm_registry_and_delegates(
    model_type: str,
    arch_name: str,
    backbone: str,
    gguf_arch: str,
) -> None:
    assert model_type in FAMILIES
    family = FAMILIES[model_type]
    assert family.renamed is True
    assert family.gguf is None
    assert KNOWN_ARCHITECTURES[arch_name] == model_type
    assert GGUF_DELEGATES[model_type] == backbone
    assert gguf_delegate_of(model_type) == backbone
    assert resolve_gguf_arch(model_type) == gguf_arch
    assert MULTIMODAL_MODEL_TYPE_ALIASES[model_type] == backbone
    assert VLM_TEXT_BACKBONES[model_type] == backbone


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("qwen2_vl", "qwen2"),
        ("qwen2-vl", "qwen2"),
        ("qwen2_5_vl", "qwen2"),
        ("qwen2.5_vl", "qwen2"),
        ("qwen2.5-vl", "qwen2"),
        ("qwen3_vl", "qwen3"),
        ("qwen3-vl", "qwen3"),
        ("mllama", "llama"),
        ("pixtral", "llama"),
        ("mistral3", "llama"),
    ],
)
def test_vlm_gguf_arch_aliases(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


def test_nested_qwen_vl_config_normalization_and_check() -> None:
    raw = {
        "model_type": "qwen2_5_vl",
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "tie_word_embeddings": True,
        "vision_config": {"depth": 32, "hidden_size": 1280},
        "text_config": {
            **BASE_TEXT,
            "rope_scaling": {
                "rope_type": "mrope",
                "mrope_section": [4, 6, 6],
                "mrope_interleaved": True,
            },
        },
    }
    assert is_multimodal_config(raw)
    norm = normalize(raw)
    assert norm["model_type"] == "qwen2"
    assert norm["bos_token_id"] == 151643
    assert norm["eos_token_id"] == 151645
    assert norm["tie_word_embeddings"] is True
    assert norm["mrope_section"] == [4, 6, 6]
    assert norm["mrope_interleaved"] is True
    assert "rope_scaling" not in norm
    check_config(norm)
    assert normalize(norm) == norm

    info = extract_vlm_config(raw)
    assert info["text_backbone"] == "qwen2"
    assert info["has_vision_config"] is True
    assert info["vision_config"] == {"depth": 32, "hidden_size": 1280}
    assert info["mrope_section"] == [4, 6, 6]


def test_nested_qwen3_vl_rope_parameters_normalization() -> None:
    raw = {
        "model_type": "qwen3_vl",
        "text_config": {
            **BASE_TEXT,
            "head_dim": 64,
            "rope_parameters": {
                "rope_type": "mrope",
                "rope_theta": 1000000.0,
                "mrope_section": [8, 12, 12],
                "mrope_interleaved": True,
            },
        },
    }
    norm = normalize(raw)
    assert norm["model_type"] == "qwen3"
    assert norm["rope_theta"] == 1000000.0
    assert norm["mrope_section"] == [8, 12, 12]
    assert "rope_scaling" not in norm
    check_config(norm)


def test_mllama_and_mistral_vlm_nested_configs() -> None:
    mllama_raw = {
        "model_type": "mllama",
        "eos_token_id": 128009,
        "vision_config": {"num_hidden_layers": 32},
        "text_config": {
            **BASE_TEXT,
            "cross_attention_layers": [3, 8, 13],
        },
    }
    info = extract_vlm_config(mllama_raw)
    assert info["text_backbone"] == "llama"
    assert info["cross_attention_layers"] == [3, 8, 13]
    norm_mllama = normalize(mllama_raw)
    assert norm_mllama["model_type"] == "llama"
    assert norm_mllama["eos_token_id"] == 128009
    check_config(norm_mllama)

    for mtype in ("pixtral", "mistral3"):
        raw = {
            "model_type": mtype,
            "vision_config": {"patch_size": 16},
            "text_config": {
                **BASE_TEXT,
                "sliding_window": 1024,
            },
        }
        norm = normalize(raw)
        assert norm["model_type"] == "llama"
        assert norm["max_position_embeddings"] == 1024
        check_config(norm)
        assert unwrap_text_config(raw)["model_type"] == "llama"


def test_tensor_prefix_classification_and_stripping() -> None:
    keys = [
        "visual.blocks.0.attn.qkv.weight",
        "vision_tower.encoder.layers.0.self_attn.q_proj.weight",
        "model.multi_modal_projector.linear_1.weight",
        "mm.input_projection.weight",
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.3.cross_attn.q_proj.weight",
        "language_model.model.layers.3.cross_attn_attn_gate",
        "model.layers.1.mlp.gate_proj.weight",
        "lm_head.weight",
        "some_other_tensor.weight",
    ]
    split = split_vlm_tensor_keys(keys)
    assert len(split["vision"]) == 4
    assert len(split["cross_attn"]) == 2
    assert len(split["text"]) == 3
    assert split["unknown"] == ["some_other_tensor.weight"]

    assert classify_vlm_tensor_key("") == "unknown"
    assert classify_vlm_tensor_key("model.visual.patch_embed.proj.weight") == "vision"
    assert classify_vlm_tensor_key("model.language_model.layers.0.self_attn.k_proj.weight") == "text"

    assert (
        strip_vlm_text_prefix("language_model.model.layers.0.self_attn.q_proj.weight")
        == "model.layers.0.self_attn.q_proj.weight"
    )
    assert (
        strip_vlm_text_prefix("model.language_model.layers.0.self_attn.q_proj.weight")
        == "model.layers.0.self_attn.q_proj.weight"
    )
    assert strip_vlm_text_prefix("language_model.lm_head.weight") == "lm_head.weight"
    assert strip_vlm_text_prefix("llm.layers.2.mlp.up_proj.weight") == "model.layers.2.mlp.up_proj.weight"
    assert strip_vlm_text_prefix("model.norm.weight") == "model.norm.weight"


def test_mrope_validation_rules() -> None:
    assert validate_mrope_section([16, 24, 24], head_dim=128) == (16, 24, 24)
    assert validate_mrope_section((4, 6, 6), head_dim=32) == (4, 6, 6)
    assert validate_mrope_section([8, 12, 12]) == (8, 12, 12)

    with pytest.raises(ValueError, match="list of 3"):
        validate_mrope_section("16,24,24")
    with pytest.raises(ValueError, match="exactly 3"):
        validate_mrope_section([16, 24])
    with pytest.raises(ValueError, match="positive integers"):
        validate_mrope_section([16, 0, 24])
    with pytest.raises(ValueError, match="positive integers"):
        validate_mrope_section([True, 16, 16])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="does not match head_dim"):
        validate_mrope_section([4, 4, 4], head_dim=64)
    with pytest.raises(ValueError, match="positive even integer"):
        validate_mrope_section([4, 4, 4], head_dim=25)
    with pytest.raises(ValueError, match="mrope_interleaved must be a boolean"):
        normalize_mrope_params({"mrope_interleaved": "yes"})
    with pytest.raises(ValueError, match="not a JSON object"):
        extract_vlm_text_config("invalid")  # type: ignore[arg-type]
