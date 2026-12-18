"""T3104: Unit tests for standalone vision encoder conversion families."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.vision import (
    DEFAULT_DINOV2_IMAGE_SIZE,
    DEFAULT_DINOV2_PATCH_SIZE,
    DEFAULT_SIGLIP2_PATCH_SIZE,
    DEFAULT_SIGLIP_IMAGE_SIZE,
    DEFAULT_SIGLIP_PATCH_SIZE,
    DEFAULT_VISION_NORM_EPS,
    DEFAULT_VISION_ROPE_THETA,
    VISION_FAMILY_SPECS,
    normalize_vision_config,
    vision_gguf_metadata,
    vision_tensor_map,
)

ALL_VISION_TYPES = ("siglip", "siglip2", "dinov2")


def _base_config(model_type: str, **overrides: object) -> dict[str, object]:
    image_size = 518 if model_type == "dinov2" else 384
    patch_size = 16 if model_type == "siglip2" else 14
    cfg: dict[str, object] = {
        "model_type": model_type,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "image_size": image_size,
        "patch_size": patch_size,
    }
    cfg.update(overrides)
    return cfg


def test_all_3_vision_families_registered() -> None:
    assert set(VISION_FAMILY_SPECS) == set(ALL_VISION_TYPES)
    for model_type in ALL_VISION_TYPES:
        assert model_type in FAMILIES
        spec = VISION_FAMILY_SPECS[model_type]
        fam = family_of({"model_type": model_type})
        assert fam is FAMILIES[model_type]
        assert fam.title == spec.title
        assert fam.gguf == spec.gguf_arch
        assert GGUF[spec.gguf_arch] == (model_type, fam)
        assert KNOWN_ARCHITECTURES[spec.hf_architecture] == model_type


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("siglip", "siglip"),
        ("siglip_vision_model", "siglip"),
        ("siglip-vision", "siglip"),
        ("siglip2", "siglip2"),
        ("siglip2_vision_model", "siglip2"),
        ("siglip-2", "siglip2"),
        ("siglip2-vision", "siglip2"),
        ("dinov2", "dinov2"),
        ("dino-v2", "dinov2"),
        ("dino_v2", "dinov2"),
    ],
)
def test_vision_gguf_aliases_resolve(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


@pytest.mark.parametrize("model_type", ALL_VISION_TYPES)
def test_normalize_vision_config_defaults(model_type: str) -> None:
    spec = VISION_FAMILY_SPECS[model_type]
    norm = normalize_vision_config(_base_config(model_type))
    assert norm["model_type"] == model_type
    assert norm["title"] == spec.title
    assert norm["gguf_arch"] == spec.gguf_arch
    assert norm["pos_encoding"] == spec.pos_encoding
    assert norm["norm_kind"] == spec.norm_kind
    assert norm["pre_norm"] is spec.pre_norm
    assert norm["head_dim"] == 64
    assert norm["pooling"] == spec.default_pooling
    assert norm["has_cls_token"] is spec.has_cls_token
    assert norm["has_register_tokens"] is spec.has_register_tokens
    assert norm["has_layer_scale"] is spec.has_layer_scale
    assert norm["has_map_head"] is spec.has_map_head
    assert norm["layer_norm_eps"] == DEFAULT_VISION_NORM_EPS


def test_normalize_vision_config_specific_and_wrapped() -> None:
    siglip = normalize_vision_config(
        {
            "model_type": "siglip",
            "vision_config": {
                "model_type": "siglip_vision_model",
                "hidden_size": 1152,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "intermediate_size": 4304,
            },
        }
    )
    assert siglip["model_type"] == "siglip"
    assert siglip["image_size"] == DEFAULT_SIGLIP_IMAGE_SIZE
    assert siglip["patch_size"] == DEFAULT_SIGLIP_PATCH_SIZE
    assert siglip["grid_size"] == 27
    assert siglip["num_patches"] == 27 * 27
    assert siglip["head_dim"] == 72
    assert siglip["has_map_head"] is True
    assert siglip["has_cls_token"] is False

    siglip2 = normalize_vision_config(_base_config("siglip2", image_size=256))
    assert siglip2["pos_encoding"] == "rope_2d"
    assert siglip2["patch_size"] == DEFAULT_SIGLIP2_PATCH_SIZE
    assert siglip2["grid_size"] == 16
    assert siglip2["num_patches"] == 256
    assert siglip2["num_positions"] == 256
    assert siglip2["rope_theta"] == DEFAULT_VISION_ROPE_THETA
    assert siglip2["metadata"]["supports_naflex"] is True

    dinov2 = normalize_vision_config(_base_config("dinov2", num_register_tokens=4))
    assert dinov2["image_size"] == DEFAULT_DINOV2_IMAGE_SIZE
    assert dinov2["patch_size"] == DEFAULT_DINOV2_PATCH_SIZE
    assert dinov2["grid_size"] == 37
    assert dinov2["num_patches"] == 37 * 37
    assert dinov2["num_register_tokens"] == 4
    assert dinov2["num_positions"] == 37 * 37 + 1 + 4
    assert dinov2["has_cls_token"] is True
    assert dinov2["has_layer_scale"] is True


@pytest.mark.parametrize("model_type", ALL_VISION_TYPES)
def test_vision_tensor_map_formats_layers(model_type: str) -> None:
    hf, gguf = vision_tensor_map(model_type, 2)
    assert set(hf) == set(VISION_FAMILY_SPECS[model_type].hf_tensors)
    assert set(gguf) == set(VISION_FAMILY_SPECS[model_type].gguf_tensors)
    assert all("{i}" not in name for name in hf.values())
    assert all("{i}" not in name for name in gguf.values())
    assert any(name.startswith("v.blk.2.") for name in gguf.values())
    assert gguf["patch_embed_weight"] == "v.patch_embd.weight"
    assert gguf["position_embeddings"] == "v.position_embd.weight"

    if model_type in ("siglip", "siglip2"):
        assert hf["patch_embed_weight"] == "vision_model.embeddings.patch_embedding.weight"
        assert hf["q_proj"] == "vision_model.encoder.layers.2.self_attn.q_proj.weight"
        assert hf["head_probe"] == "vision_model.head.probe"
        assert gguf["head_probe"] == "v.head.probe"
    elif model_type == "dinov2":
        assert hf["patch_embed_weight"] == "embeddings.patch_embeddings.projection.weight"
        assert hf["cls_token"] == "embeddings.cls_token"
        assert hf["register_tokens"] == "embeddings.register_tokens"
        assert hf["ls1_weight"] == "encoder.layer.2.layer_scale1.lambda1"
        assert gguf["cls_token"] == "v.class_embd"
        assert gguf["register_tokens"] == "v.register_tokens"
        assert gguf["ls1_weight"] == "v.blk.2.ls1.weight"


def test_vision_gguf_metadata() -> None:
    meta_s = vision_gguf_metadata("siglip", _base_config("siglip"))
    assert meta_s["general.architecture"] == "siglip"
    assert meta_s["clip.projector_type"] == "siglip"
    assert meta_s["clip.vision.image_size"] == 384
    assert meta_s["clip.vision.patch_size"] == 14
    assert meta_s["has_map_head"] is True

    meta_s2 = vision_gguf_metadata("siglip2", _base_config("siglip2", rope_theta=50000.0))
    assert meta_s2["general.architecture"] == "siglip2"
    assert meta_s2["clip.vision.rope.freq_base"] == 50000.0
    assert meta_s2["supports_naflex"] is True

    meta_d = vision_gguf_metadata("dinov2", _base_config("dinov2"))
    assert meta_d["general.architecture"] == "dinov2"
    assert meta_d["has_cls_token"] is True
    assert meta_d["has_layer_scale"] is True


def test_invalid_vision_configs_and_args_rejected() -> None:
    with pytest.raises(TypeError, match="mapping"):
        normalize_vision_config("not-a-dict")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="string model_type"):
        normalize_vision_config({"hidden_size": 768})

    with pytest.raises(ValueError, match="unknown vision model_type"):
        normalize_vision_config(_base_config("bert"))

    with pytest.raises(ValueError, match="positive integer hidden_size"):
        normalize_vision_config(_base_config("siglip", hidden_size=0))

    with pytest.raises(ValueError, match="divisible by num_attention_heads"):
        normalize_vision_config(_base_config("siglip", hidden_size=100, num_attention_heads=12))

    with pytest.raises(ValueError, match="even for 2D RoPE"):
        normalize_vision_config(_base_config("siglip2", hidden_size=12, num_attention_heads=4))

    with pytest.raises(ValueError, match="must not exceed image_size"):
        normalize_vision_config(_base_config("dinov2", image_size=12, patch_size=14))

    with pytest.raises(ValueError, match="layer_norm_eps"):
        normalize_vision_config(_base_config("siglip", layer_norm_eps=-1e-6))

    with pytest.raises(ValueError, match="rope_theta"):
        normalize_vision_config(_base_config("siglip2", rope_theta=float("nan")))

    with pytest.raises(ValueError, match="unsupported pooling"):
        normalize_vision_config(_base_config("dinov2", pooling="max"))

    with pytest.raises(ValueError, match="non-negative integer"):
        vision_tensor_map("siglip", -1)

    with pytest.raises(ValueError, match="non-negative integer"):
        vision_tensor_map("siglip", True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown vision model_type"):
        vision_tensor_map("unknown", 0)

    with pytest.raises(ValueError, match="unknown vision model_type"):
        vision_gguf_metadata("unknown")
