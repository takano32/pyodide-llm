"""T3103: Unit tests for 13 open VLM and Any-to-Any converter families."""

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
from convert.families.vlm_open import (
    ANY_TO_ANY_FAMILIES,
    AUDIO_CAPABLE_VLM_FAMILIES,
    VLM_OPEN_TEXT_BACKBONES,
    classify_open_vlm_tensor_key,
    extract_open_vlm_config,
    extract_open_vlm_text_config,
    normalize_vlm_resolution_config,
    split_open_vlm_tensor_keys,
    strip_open_vlm_text_prefix,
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
        ("llava", "LlavaForConditionalGeneration", "llama", "llama"),
        ("llava_next", "LlavaNextForConditionalGeneration", "llama", "llama"),
        ("internvl", "InternVLChatModel", "qwen2", "qwen2"),
        ("smolvlm", "SmolVLMForConditionalGeneration", "llama", "llama"),
        ("idefics3", "Idefics3ForConditionalGeneration", "llama", "llama"),
        ("paligemma", "PaliGemmaForConditionalGeneration", "gemma", "gemma"),
        ("gemma3n", "Gemma3nForConditionalGeneration", "gemma3_text", "gemma3"),
        ("aya_vision", "AyaVisionForConditionalGeneration", "cohere2", "cohere2"),
        ("molmo", "MolmoForCausalLM", "olmo", "olmo"),
        ("florence2", "Florence2ForConditionalGeneration", "bart", "bart"),
        ("janus", "MultiModalityCausalLM", "llama", "llama"),
        ("chameleon", "ChameleonForConditionalGeneration", "llama", "llama"),
        ("emu3", "Emu3ForConditionalGeneration", "llama", "llama"),
    ],
)
def test_vlm_open_registry_and_delegates(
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
    assert VLM_OPEN_TEXT_BACKBONES[model_type] == backbone


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("llava", "llama"),
        ("llava-1.5", "llama"),
        ("llava_next", "llama"),
        ("llava-next", "llama"),
        ("llava-1.6", "llama"),
        ("llava_onevision", "llama"),
        ("internvl", "qwen2"),
        ("internvl2.5", "qwen2"),
        ("internvl3", "qwen2"),
        ("smolvlm", "llama"),
        ("smolvlm2", "llama"),
        ("idefics3", "llama"),
        ("idefics-3", "llama"),
        ("paligemma", "gemma"),
        ("paligemma2", "gemma"),
        ("gemma3n", "gemma3"),
        ("gemma-3n", "gemma3"),
        ("aya_vision", "cohere2"),
        ("aya-vision", "cohere2"),
        ("molmo", "olmo"),
        ("molmo-7b", "olmo"),
        ("florence2", "bart"),
        ("florence-2", "bart"),
        ("janus", "llama"),
        ("janus-pro", "llama"),
        ("chameleon", "llama"),
        ("emu3", "llama"),
        ("emu-3", "llama"),
    ],
)
def test_vlm_open_gguf_arch_aliases(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


def test_llava_and_llava_next_config_normalization() -> None:
    llava_raw = {
        "model_type": "llava",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "image_token_index": 32000,
        "vision_config": {"image_size": 336, "patch_size": 14},
        "text_config": {**BASE_TEXT, "model_type": "mistral", "sliding_window": 1024},
    }
    assert is_multimodal_config(llava_raw)
    norm_llava = normalize(llava_raw)
    assert norm_llava["model_type"] == "llama"
    assert norm_llava["max_position_embeddings"] == 1024
    assert norm_llava["bos_token_id"] == 1
    check_config(norm_llava)
    assert normalize(norm_llava) == norm_llava

    next_raw = {
        "model_type": "llava_next",
        "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672]],
        "vision_config": {"image_size": 336, "patch_size": 14},
        "text_config": {**BASE_TEXT, "model_type": "qwen2"},
    }
    info = extract_open_vlm_config(next_raw)
    assert info["text_backbone"] == "qwen2"
    assert info["modality_mode"] == "vision_language"
    assert info["resolution"]["image_grid_pinpoints"] == [[336, 672], [672, 336], [672, 672]]
    assert info["resolution"]["image_size"] == [336, 336]
    assert info["resolution"]["patch_size"] == 14
    norm_next = normalize(next_raw)
    assert norm_next["model_type"] == "qwen2"
    check_config(norm_next)


def test_internvl_dynamic_resolution_and_llm_config() -> None:
    raw = {
        "model_type": "internvl",
        "force_image_size": 448,
        "dynamic_image_size": True,
        "min_dynamic_patch": 1,
        "max_dynamic_patch": 12,
        "downsample_ratio": 0.5,
        "vision_config": {"image_size": 448, "patch_size": 14},
        "llm_config": {**BASE_TEXT},
    }
    info = extract_open_vlm_config(raw)
    assert info["text_backbone"] == "qwen2"
    assert info["resolution"]["image_size"] == [448, 448]
    assert info["resolution"]["dynamic_image_size"] is True
    assert info["resolution"]["min_dynamic_patch"] == 1
    assert info["resolution"]["max_dynamic_patch"] == 12
    assert info["resolution"]["scale_factor"] == 0.5
    norm = normalize(raw)
    assert norm["model_type"] == "qwen2"
    check_config(norm)

    internlm_raw = {
        "model_type": "internvl",
        "llm_config": {**BASE_TEXT, "model_type": "internlm2"},
    }
    assert normalize(internlm_raw)["model_type"] == "internlm2"


def test_smolvlm_idefics3_paligemma_and_aya_vision_configs() -> None:
    for mtype in ("smolvlm", "idefics3"):
        raw = {
            "model_type": mtype,
            "scale_factor": 3,
            "image_token_id": 49153,
            "vision_config": {"image_size": 384, "patch_size": 14},
            "text_config": {**BASE_TEXT},
        }
        info = extract_open_vlm_config(raw)
        assert info["text_backbone"] == "llama"
        assert info["resolution"]["scale_factor"] == 3.0
        assert info["resolution"]["image_token_index"] == 49153
        norm = normalize(raw)
        assert norm["model_type"] == "llama"
        check_config(norm)

    pali_raw = {
        "model_type": "paligemma",
        "image_token_index": 257152,
        "projection_dim": 2048,
        "vision_config": {"image_size": 224, "patch_size": 14},
        "text_config": {**BASE_TEXT},
    }
    pali_info = extract_open_vlm_config(pali_raw)
    assert pali_info["text_backbone"] == "gemma"
    assert pali_info["resolution"]["projection_dim"] == 2048
    norm_pali = normalize(pali_raw)
    assert norm_pali["model_type"] == "gemma"
    check_config(norm_pali)

    pali2_raw = {
        "model_type": "paligemma",
        "text_config": {**BASE_TEXT, "model_type": "gemma2", "head_dim": 32, "sliding_window": 512, "rope_theta": 10000.0, "query_pre_attn_scalar": 32},
    }
    norm_pali2 = normalize(pali2_raw)
    assert norm_pali2["model_type"] == "gemma2"
    check_config(norm_pali2)

    aya_raw = {
        "model_type": "aya_vision",
        "downsample_factor": 2,
        "vision_config": {"image_size": 364, "patch_size": 14},
        "text_config": {**BASE_TEXT},
    }
    aya_info = extract_open_vlm_config(aya_raw)
    assert aya_info["text_backbone"] == "cohere2"
    assert aya_info["resolution"]["scale_factor"] == 2.0
    norm_aya = normalize(aya_raw)
    assert norm_aya["model_type"] == "cohere2"
    check_config(norm_aya)


def test_gemma3n_audio_vision_language_config() -> None:
    raw = {
        "model_type": "gemma3n",
        "bos_token_id": 2,
        "eos_token_id": 1,
        "vision_config": {"image_size": 512, "patch_size": 16},
        "audio_config": {"hidden_size": 1536, "num_hidden_layers": 12},
        "text_config": {
            **BASE_TEXT,
            "head_dim": 32,
            "sliding_window": 512,
        },
    }
    assert "gemma3n" in AUDIO_CAPABLE_VLM_FAMILIES
    info = extract_open_vlm_config(raw)
    assert info["modality_mode"] == "audio_vision_language"
    assert info["text_backbone"] == "gemma3_text"
    assert info["has_vision_config"] is True
    assert info["has_audio_config"] is True
    norm = normalize(raw)
    assert norm["model_type"] == "gemma3_text"
    assert norm["bos_token_id"] == 2
    check_config(norm)
    assert unwrap_text_config(raw)["model_type"] == "gemma3_text"


def test_molmo_and_florence2_field_alias_normalization() -> None:
    molmo_raw = {
        "model_type": "molmo",
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 8,
        "n_kv_heads": 2,
        "mlp_hidden_size": 768,
        "vocab_size": 2048,
        "max_sequence_length": 4096,
        "vision_backbone_config": {"image_size": [336, 336], "patch_size": 14},
    }
    molmo_info = extract_open_vlm_config(molmo_raw)
    assert molmo_info["text_backbone"] == "olmo"
    assert molmo_info["has_vision_config"] is True
    assert molmo_info["resolution"]["image_size"] == [336, 336]
    norm_molmo = normalize(molmo_raw)
    assert norm_molmo["model_type"] == "olmo"
    assert norm_molmo["hidden_size"] == 256
    assert norm_molmo["num_hidden_layers"] == 4
    check_config(norm_molmo)

    florence_raw = {
        "model_type": "florence2",
        "projection_dim": 1024,
        "vision_config": {"image_size": {"height": 768, "width": 768}},
        "text_config": {
            "d_model": 256,
            "decoder_layers": 4,
            "decoder_attention_heads": 8,
            "decoder_ffn_dim": 768,
            "vocab_size": 2048,
            "max_position_embeddings": 1024,
        },
    }
    flor_info = extract_open_vlm_config(florence_raw)
    assert flor_info["text_backbone"] == "bart"
    assert flor_info["resolution"]["image_size"] == [768, 768]
    assert flor_info["resolution"]["projection_dim"] == 1024
    norm_flor = normalize(florence_raw)
    assert norm_flor["model_type"] == "bart"
    assert norm_flor["hidden_size"] == 256
    assert norm_flor["intermediate_size"] == 768
    check_config(norm_flor)


@pytest.mark.parametrize(
    ("model_type", "vq_field", "vocab_key", "vocab_val"),
    [
        ("janus", "gen_vision_config", "image_vocab_size", 16384),
        ("chameleon", "vq_config", "num_embeddings", 8192),
        ("emu3", "vision_tokenizer_config", "codebook_size", 32768),
    ],
)
def test_any_to_any_families_config_normalization(
    model_type: str,
    vq_field: str,
    vocab_key: str,
    vocab_val: int,
) -> None:
    assert model_type in ANY_TO_ANY_FAMILIES
    raw = {
        "model_type": model_type,
        "bos_token_id": 1,
        "eos_token_id": 2,
        vq_field: {vocab_key: vocab_val},
        "text_config": {**BASE_TEXT},
    }
    info = extract_open_vlm_config(raw)
    assert info["modality_mode"] == "any_to_any"
    assert info["text_backbone"] == "llama"
    assert info["has_vq_config"] is True
    assert info["resolution"]["discrete_vocab_size"] == vocab_val
    norm = normalize(raw)
    assert norm["model_type"] == "llama"
    assert norm["bos_token_id"] == 1
    check_config(norm)


def test_open_vlm_tensor_classification_and_prefix_stripping() -> None:
    keys = [
        # Vision towers & projectors
        "vision_tower.encoder.layers.0.self_attn.q_proj.weight",
        "model.connector.modality_projection.proj.weight",
        "mlp1.0.weight",
        "model.vision_backbone.image_vit.blocks.0.weight",
        "image_projection.weight",
        "aligner.layers.0.weight",
        # Audio tower (Gemma 3n)
        "audio_tower.conformer.0.weight",
        "model.embed_audio.embedding_projection.weight",
        # Discrete visual tokenizers & generation branches (Janus / Chameleon / Emu3)
        "model.vqmodel.quantize.embedding.weight",
        "vision_tokenizer.encoder.conv_in.weight",
        "gen_vision_model.decoder.conv_out.weight",
        "gen_head.output_mlp_projector.weight",
        "gen_embed.weight",
        # Text backbones
        "language_model.model.layers.0.self_attn.q_proj.weight",
        "llm.layers.1.mlp.gate_proj.weight",
        "model.transformer.blocks.0.attn.weight",
        "decoder.layers.0.self_attn.q_proj.weight",
        "lm_head.weight",
        # Unknown
        "misc_auxiliary_buffer",
    ]
    split = split_open_vlm_tensor_keys(keys)
    assert len(split["vision"]) == 6
    assert len(split["audio"]) == 2
    assert len(split["discrete_token"]) == 5
    assert len(split["text"]) == 5
    assert split["unknown"] == ["misc_auxiliary_buffer"]

    assert classify_open_vlm_tensor_key("") == "unknown"
    assert classify_open_vlm_tensor_key("model.vq_model.quantize.weight") == "discrete_token"
    assert classify_open_vlm_tensor_key("model.audio_model.layers.0.weight") == "audio"

    assert (
        strip_open_vlm_text_prefix("language_model.model.layers.0.self_attn.q_proj.weight")
        == "model.layers.0.self_attn.q_proj.weight"
    )
    assert (
        strip_open_vlm_text_prefix("model.text_model.layers.2.mlp.up_proj.weight")
        == "model.layers.2.mlp.up_proj.weight"
    )
    assert (
        strip_open_vlm_text_prefix("model.transformer.layers.0.self_attn.v_proj.weight")
        == "model.layers.0.self_attn.v_proj.weight"
    )
    assert strip_open_vlm_text_prefix("language_model.lm_head.weight") == "lm_head.weight"
    assert strip_open_vlm_text_prefix("language_model.decoder.layers.0.weight") == "decoder.layers.0.weight"
    assert strip_open_vlm_text_prefix("llm.layers.0.mlp.down_proj.weight") == "model.layers.0.mlp.down_proj.weight"


def test_open_vlm_resolution_and_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="not a JSON object"):
        extract_open_vlm_text_config("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a JSON object"):
        normalize_vlm_resolution_config(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="image_size must be"):
        normalize_vlm_resolution_config({"image_size": -1})
    with pytest.raises(ValueError, match="image_size must be"):
        normalize_vlm_resolution_config({"image_size": [336]})
    with pytest.raises(ValueError, match="patch_size must be"):
        normalize_vlm_resolution_config({"patch_size": 0})
    with pytest.raises(ValueError, match="non-empty list"):
        normalize_vlm_resolution_config({"image_grid_pinpoints": []})
    with pytest.raises(ValueError, match="pair of positive ints"):
        normalize_vlm_resolution_config({"image_grid_pinpoints": [[336, 0]]})
    with pytest.raises(ValueError, match="cannot exceed"):
        normalize_vlm_resolution_config({"min_dynamic_patch": 8, "max_dynamic_patch": 4})
    with pytest.raises(ValueError, match="dynamic_image_size must be a boolean"):
        normalize_vlm_resolution_config({"dynamic_image_size": "true"})
    with pytest.raises(ValueError, match="downsample_ratio must be a positive number"):
        normalize_vlm_resolution_config({"downsample_ratio": 0})
    with pytest.raises(ValueError, match="image_token_index must be a non-negative integer"):
        normalize_vlm_resolution_config({"image_token_index": -5})
    with pytest.raises(ValueError, match="projection_dim must be a positive integer"):
        normalize_vlm_resolution_config({"projection_dim": False})
    with pytest.raises(ValueError, match="codebook_size must be a positive integer"):
        normalize_vlm_resolution_config({"codebook_size": 0})
    with pytest.raises(ValueError, match="num_embeddings must be a positive integer"):
        normalize_vlm_resolution_config({"vq_config": {"num_embeddings": -10}})
