"""T3104: Standalone vision encoder conversion family definitions.

Covers 3 standalone vision encoder architectures:
- `siglip` (SigLIP, `SiglipModel` / `SiglipVisionModel`, GGUF `"siglip"`)
- `siglip2` (SigLIP 2, `Siglip2Model` / `Siglip2VisionModel`, GGUF `"siglip2"`)
- `dinov2` (DINOv2, `Dinov2Model` / `Dinov2Backbone`, GGUF `"dinov2"`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from convert.families.family import Family, finite, refuse
from convert.families.llama import LLAMA

DEFAULT_VISION_NORM_EPS: Final[float] = 1e-6
DEFAULT_VISION_IMAGE_SIZE: Final[int] = 224
DEFAULT_SIGLIP_IMAGE_SIZE: Final[int] = 384
DEFAULT_SIGLIP_PATCH_SIZE: Final[int] = 14
DEFAULT_SIGLIP2_PATCH_SIZE: Final[int] = 16
DEFAULT_DINOV2_IMAGE_SIZE: Final[int] = 518
DEFAULT_DINOV2_PATCH_SIZE: Final[int] = 14
DEFAULT_VISION_NUM_CHANNELS: Final[int] = 3
DEFAULT_VISION_ROPE_THETA: Final[float] = 10000.0

SUPPORTED_VISION_POS_ENCODINGS: Final[tuple[str, ...]] = (
    "learned_2d",
    "rope_2d",
)
SUPPORTED_VISION_POOLING: Final[tuple[str, ...]] = (
    "map",
    "cls",
    "mean",
    "none",
)


@dataclass(frozen=True)
class VisionFamilySpec:
    """Safetensors/GGUF mapping specification for a standalone vision encoder family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    pos_encoding: str
    activation: str
    norm_kind: str
    pre_norm: bool
    has_cls_token: bool
    has_register_tokens: bool
    has_layer_scale: bool
    has_map_head: bool
    has_bias: bool
    default_pooling: str
    default_image_size: int
    default_patch_size: int
    default_num_channels: int
    default_norm_eps: float
    default_rope_theta: float | None
    layer_prefix: str
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    gguf_metadata_keys: Mapping[str, Any] = field(default_factory=dict)


def _siglip_hf_map(prefix: str = "vision_model.") -> dict[str, str]:
    layer = f"{prefix}encoder.layers.{{i}}."
    return {
        "patch_embed_weight": f"{prefix}embeddings.patch_embedding.weight",
        "patch_embed_bias": f"{prefix}embeddings.patch_embedding.bias",
        "position_embeddings": f"{prefix}embeddings.position_embedding.weight",
        "norm1_weight": f"{layer}layer_norm1.weight",
        "norm1_bias": f"{layer}layer_norm1.bias",
        "q_proj": f"{layer}self_attn.q_proj.weight",
        "q_bias": f"{layer}self_attn.q_proj.bias",
        "k_proj": f"{layer}self_attn.k_proj.weight",
        "k_bias": f"{layer}self_attn.k_proj.bias",
        "v_proj": f"{layer}self_attn.v_proj.weight",
        "v_bias": f"{layer}self_attn.v_proj.bias",
        "o_proj": f"{layer}self_attn.out_proj.weight",
        "o_bias": f"{layer}self_attn.out_proj.bias",
        "norm2_weight": f"{layer}layer_norm2.weight",
        "norm2_bias": f"{layer}layer_norm2.bias",
        "up_proj": f"{layer}mlp.fc1.weight",
        "up_bias": f"{layer}mlp.fc1.bias",
        "down_proj": f"{layer}mlp.fc2.weight",
        "down_bias": f"{layer}mlp.fc2.bias",
        "post_norm_weight": f"{prefix}post_layernorm.weight",
        "post_norm_bias": f"{prefix}post_layernorm.bias",
        "head_probe": f"{prefix}head.probe",
        "head_norm_weight": f"{prefix}head.layernorm.weight",
        "head_norm_bias": f"{prefix}head.layernorm.bias",
        "head_mlp_fc1_weight": f"{prefix}head.mlp.fc1.weight",
        "head_mlp_fc1_bias": f"{prefix}head.mlp.fc1.bias",
        "head_mlp_fc2_weight": f"{prefix}head.mlp.fc2.weight",
        "head_mlp_fc2_bias": f"{prefix}head.mlp.fc2.bias",
    }


def _vision_gguf_map(
    *,
    has_pos_embed: bool = True,
    has_cls_token: bool = False,
    has_register_tokens: bool = False,
    has_layer_scale: bool = False,
    has_map_head: bool = False,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    mapping: dict[str, str] = {
        "patch_embed_weight": "v.patch_embd.weight",
        "patch_embed_bias": "v.patch_embd.bias",
        "norm1_weight": "v.blk.{i}.ln1.weight",
        "norm1_bias": "v.blk.{i}.ln1.bias",
        "q_proj": "v.blk.{i}.attn_q.weight",
        "q_bias": "v.blk.{i}.attn_q.bias",
        "k_proj": "v.blk.{i}.attn_k.weight",
        "k_bias": "v.blk.{i}.attn_k.bias",
        "v_proj": "v.blk.{i}.attn_v.weight",
        "v_bias": "v.blk.{i}.attn_v.bias",
        "o_proj": "v.blk.{i}.attn_out.weight",
        "o_bias": "v.blk.{i}.attn_out.bias",
        "norm2_weight": "v.blk.{i}.ln2.weight",
        "norm2_bias": "v.blk.{i}.ln2.bias",
        "up_proj": "v.blk.{i}.ffn_up.weight",
        "up_bias": "v.blk.{i}.ffn_up.bias",
        "down_proj": "v.blk.{i}.ffn_down.weight",
        "down_bias": "v.blk.{i}.ffn_down.bias",
        "post_norm_weight": "v.post_ln.weight",
        "post_norm_bias": "v.post_ln.bias",
    }
    if has_pos_embed:
        mapping["position_embeddings"] = "v.position_embd.weight"
    if has_cls_token:
        mapping["cls_token"] = "v.class_embd"
    if has_register_tokens:
        mapping["register_tokens"] = "v.register_tokens"
    if has_layer_scale:
        mapping["ls1_weight"] = "v.blk.{i}.ls1.weight"
        mapping["ls2_weight"] = "v.blk.{i}.ls2.weight"
    if has_map_head:
        mapping.update(
            {
                "head_probe": "v.head.probe",
                "head_norm_weight": "v.head.ln.weight",
                "head_norm_bias": "v.head.ln.bias",
                "head_mlp_fc1_weight": "v.head.mlp.fc1.weight",
                "head_mlp_fc1_bias": "v.head.mlp.fc1.bias",
                "head_mlp_fc2_weight": "v.head.mlp.fc2.weight",
                "head_mlp_fc2_bias": "v.head.mlp.fc2.bias",
            }
        )
    if extra:
        mapping.update(extra)
    return mapping


def _dinov2_hf_map() -> dict[str, str]:
    layer = "encoder.layer.{i}."
    return {
        "cls_token": "embeddings.cls_token",
        "position_embeddings": "embeddings.position_embeddings",
        "register_tokens": "embeddings.register_tokens",
        "patch_embed_weight": "embeddings.patch_embeddings.projection.weight",
        "patch_embed_bias": "embeddings.patch_embeddings.projection.bias",
        "norm1_weight": f"{layer}norm1.weight",
        "norm1_bias": f"{layer}norm1.bias",
        "q_proj": f"{layer}attention.attention.query.weight",
        "q_bias": f"{layer}attention.attention.query.bias",
        "k_proj": f"{layer}attention.attention.key.weight",
        "k_bias": f"{layer}attention.attention.key.bias",
        "v_proj": f"{layer}attention.attention.value.weight",
        "v_bias": f"{layer}attention.attention.value.bias",
        "o_proj": f"{layer}attention.output.dense.weight",
        "o_bias": f"{layer}attention.output.dense.bias",
        "ls1_weight": f"{layer}layer_scale1.lambda1",
        "norm2_weight": f"{layer}norm2.weight",
        "norm2_bias": f"{layer}norm2.bias",
        "up_proj": f"{layer}mlp.fc1.weight",
        "up_bias": f"{layer}mlp.fc1.bias",
        "down_proj": f"{layer}mlp.fc2.weight",
        "down_bias": f"{layer}mlp.fc2.bias",
        "ls2_weight": f"{layer}layer_scale2.lambda1",
        "post_norm_weight": "layernorm.weight",
        "post_norm_bias": "layernorm.bias",
    }


VISION_FAMILY_SPECS: Final[dict[str, VisionFamilySpec]] = {
    "siglip": VisionFamilySpec(
        model_type="siglip",
        title="SigLIP",
        hf_architecture="SiglipVisionModel",
        gguf_arch="siglip",
        pos_encoding="learned_2d",
        activation="gelu_pytorch_tanh",
        norm_kind="layernorm",
        pre_norm=True,
        has_cls_token=False,
        has_register_tokens=False,
        has_layer_scale=False,
        has_map_head=True,
        has_bias=True,
        default_pooling="map",
        default_image_size=DEFAULT_SIGLIP_IMAGE_SIZE,
        default_patch_size=DEFAULT_SIGLIP_PATCH_SIZE,
        default_num_channels=DEFAULT_VISION_NUM_CHANNELS,
        default_norm_eps=DEFAULT_VISION_NORM_EPS,
        default_rope_theta=None,
        layer_prefix="vision_model.encoder.layers.{i}.",
        hf_tensors=_siglip_hf_map(),
        gguf_tensors=_vision_gguf_map(
            has_pos_embed=True,
            has_cls_token=False,
            has_register_tokens=False,
            has_layer_scale=False,
            has_map_head=True,
        ),
        gguf_metadata_keys={
            "projector_type": "clip.projector_type",
            "image_size": "clip.vision.image_size",
            "patch_size": "clip.vision.patch_size",
            "embedding_length": "clip.vision.embedding_length",
            "block_count": "clip.vision.block_count",
            "head_count": "clip.vision.attention.head_count",
            "feed_forward_length": "clip.vision.feed_forward_length",
            "layer_norm_epsilon": "clip.vision.attention.layer_norm_epsilon",
            "pos_encoding": "learned_2d",
        },
    ),
    "siglip2": VisionFamilySpec(
        model_type="siglip2",
        title="SigLIP 2",
        hf_architecture="Siglip2VisionModel",
        gguf_arch="siglip2",
        pos_encoding="rope_2d",
        activation="gelu_pytorch_tanh",
        norm_kind="layernorm",
        pre_norm=True,
        has_cls_token=False,
        has_register_tokens=False,
        has_layer_scale=False,
        has_map_head=True,
        has_bias=True,
        default_pooling="map",
        default_image_size=DEFAULT_SIGLIP_IMAGE_SIZE,
        default_patch_size=DEFAULT_SIGLIP2_PATCH_SIZE,
        default_num_channels=DEFAULT_VISION_NUM_CHANNELS,
        default_norm_eps=DEFAULT_VISION_NORM_EPS,
        default_rope_theta=DEFAULT_VISION_ROPE_THETA,
        layer_prefix="vision_model.encoder.layers.{i}.",
        hf_tensors=_siglip_hf_map(),
        gguf_tensors=_vision_gguf_map(
            has_pos_embed=True,
            has_cls_token=False,
            has_register_tokens=False,
            has_layer_scale=False,
            has_map_head=True,
        ),
        gguf_metadata_keys={
            "projector_type": "clip.projector_type",
            "image_size": "clip.vision.image_size",
            "patch_size": "clip.vision.patch_size",
            "embedding_length": "clip.vision.embedding_length",
            "block_count": "clip.vision.block_count",
            "head_count": "clip.vision.attention.head_count",
            "feed_forward_length": "clip.vision.feed_forward_length",
            "layer_norm_epsilon": "clip.vision.attention.layer_norm_epsilon",
            "rope_freq_base": "clip.vision.rope.freq_base",
            "pos_encoding": "rope_2d",
            "supports_naflex": True,
        },
    ),
    "dinov2": VisionFamilySpec(
        model_type="dinov2",
        title="DINOv2",
        hf_architecture="Dinov2Model",
        gguf_arch="dinov2",
        pos_encoding="learned_2d",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=True,
        has_cls_token=True,
        has_register_tokens=True,
        has_layer_scale=True,
        has_map_head=False,
        has_bias=True,
        default_pooling="cls",
        default_image_size=DEFAULT_DINOV2_IMAGE_SIZE,
        default_patch_size=DEFAULT_DINOV2_PATCH_SIZE,
        default_num_channels=DEFAULT_VISION_NUM_CHANNELS,
        default_norm_eps=DEFAULT_VISION_NORM_EPS,
        default_rope_theta=None,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors=_dinov2_hf_map(),
        gguf_tensors=_vision_gguf_map(
            has_pos_embed=True,
            has_cls_token=True,
            has_register_tokens=True,
            has_layer_scale=True,
            has_map_head=False,
        ),
        gguf_metadata_keys={
            "projector_type": "clip.projector_type",
            "image_size": "clip.vision.image_size",
            "patch_size": "clip.vision.patch_size",
            "embedding_length": "clip.vision.embedding_length",
            "block_count": "clip.vision.block_count",
            "head_count": "clip.vision.attention.head_count",
            "feed_forward_length": "clip.vision.feed_forward_length",
            "layer_norm_epsilon": "clip.vision.attention.layer_norm_epsilon",
            "has_cls_token": True,
            "pos_encoding": "learned_2d",
        },
    ),
}

SIGLIP: Final[Family] = LLAMA._replace(title="SigLIP", gguf="siglip")
SIGLIP2: Final[Family] = LLAMA._replace(title="SigLIP 2", gguf="siglip2")
DINOV2: Final[Family] = LLAMA._replace(title="DINOv2", gguf="dinov2")

_VISION_MODEL_TYPE_ALIASES: Final[dict[str, str]] = {
    "siglip_vision_model": "siglip",
    "siglip2_vision_model": "siglip2",
    "dinov2_with_registers": "dinov2",
}


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _require_non_neg_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        refuse(f"{model_type} requires non-negative integer {name}, got {value!r}")
    return value


def _unwrap_vision_config(config: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    raw_type = config.get("model_type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        refuse(f"vision config requires string model_type, got {raw_type!r}")
    top_type = raw_type.strip()
    canonical = _VISION_MODEL_TYPE_ALIASES.get(top_type, top_type)
    nested = config.get("vision_config")
    if isinstance(nested, Mapping):
        nested_type = nested.get("model_type")
        if isinstance(nested_type, str) and nested_type.strip():
            nt = nested_type.strip()
            canonical = _VISION_MODEL_TYPE_ALIASES.get(nt, canonical)
        return canonical, nested
    return canonical, config


def normalize_vision_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a standalone vision encoder HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    model_type, src = _unwrap_vision_config(config)
    if model_type not in VISION_FAMILY_SPECS:
        refuse(f"unknown vision model_type {model_type!r}; expected one of {sorted(VISION_FAMILY_SPECS)}")
    spec = VISION_FAMILY_SPECS[model_type]

    hidden_size = _require_pos_int(
        _lookup_first(src, ("hidden_size", "dim", "d_model", "embed_dim")),
        "hidden_size",
        model_type,
    )
    num_layers = _require_pos_int(
        _lookup_first(src, ("num_hidden_layers", "num_layers", "depth")),
        "num_hidden_layers",
        model_type,
    )
    num_heads = _require_pos_int(
        _lookup_first(src, ("num_attention_heads", "num_heads")),
        "num_attention_heads",
        model_type,
    )
    if hidden_size % num_heads != 0:
        refuse(
            f"{model_type} hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads})"
        )
    head_dim = hidden_size // num_heads
    if spec.pos_encoding == "rope_2d" and head_dim % 2 != 0:
        refuse(f"{model_type} head_dim ({head_dim}) must be even for 2D RoPE")

    inter_raw = _lookup_first(src, ("intermediate_size", "mlp_dim"))
    if inter_raw is None:
        mlp_ratio = _lookup_first(src, ("mlp_ratio",), 4.0)
        if not finite(mlp_ratio) or float(mlp_ratio) <= 0.0:
            refuse(f"{model_type} mlp_ratio must be a positive finite number, got {mlp_ratio!r}")
        intermediate_size = max(1, int(round(hidden_size * float(mlp_ratio))))
    else:
        intermediate_size = _require_pos_int(inter_raw, "intermediate_size", model_type)

    image_size = _require_pos_int(
        _lookup_first(src, ("image_size",), spec.default_image_size),
        "image_size",
        model_type,
    )
    patch_size = _require_pos_int(
        _lookup_first(src, ("patch_size",), spec.default_patch_size),
        "patch_size",
        model_type,
    )
    if patch_size > image_size:
        refuse(f"{model_type} patch_size ({patch_size}) must not exceed image_size ({image_size})")
    grid_size = image_size // patch_size
    num_patches = grid_size * grid_size

    num_channels = _require_pos_int(
        _lookup_first(src, ("num_channels", "in_chans"), spec.default_num_channels),
        "num_channels",
        model_type,
    )

    eps_raw = _lookup_first(
        src,
        ("layer_norm_eps", "norm_eps", "layer_norm_epsilon"),
        spec.default_norm_eps,
    )
    if not finite(eps_raw) or float(eps_raw) <= 0.0:
        refuse(f"{model_type} layer_norm_eps must be a positive finite number, got {eps_raw!r}")
    layer_norm_eps = float(eps_raw)

    rope_theta: float | None = spec.default_rope_theta
    if spec.pos_encoding == "rope_2d":
        theta_raw = _lookup_first(
            src,
            ("rope_theta", "rotary_emb_base"),
            spec.default_rope_theta or DEFAULT_VISION_ROPE_THETA,
        )
        if not finite(theta_raw) or float(theta_raw) <= 0.0:
            refuse(f"{model_type} rope_theta must be a positive finite number, got {theta_raw!r}")
        rope_theta = float(theta_raw)

    num_register_tokens = 0
    if spec.has_register_tokens:
        num_register_tokens = _require_non_neg_int(
            _lookup_first(src, ("num_register_tokens",), 0),
            "num_register_tokens",
            model_type,
        )

    pooling_raw = _lookup_first(src, ("pooling", "pooling_mode"), spec.default_pooling)
    if not isinstance(pooling_raw, str) or pooling_raw not in SUPPORTED_VISION_POOLING:
        refuse(
            f"{model_type} unsupported pooling {pooling_raw!r}; expected one of {SUPPORTED_VISION_POOLING}"
        )

    activation = _lookup_first(src, ("hidden_act", "activation"), spec.activation)
    if not isinstance(activation, str) or not activation.strip():
        activation = spec.activation

    num_positions = num_patches + (1 if spec.has_cls_token else 0) + num_register_tokens

    metadata: dict[str, Any] = {
        "pos_encoding": spec.pos_encoding,
        "pooling": pooling_raw,
        "grid_size": grid_size,
        "num_patches": num_patches,
        "num_positions": num_positions,
        "has_cls_token": spec.has_cls_token,
        "has_register_tokens": spec.has_register_tokens,
        "num_register_tokens": num_register_tokens,
        "has_layer_scale": spec.has_layer_scale,
        "has_map_head": spec.has_map_head,
        "supports_naflex": bool(spec.gguf_metadata_keys.get("supports_naflex", False)),
        "gguf_metadata_keys": dict(spec.gguf_metadata_keys),
    }

    return {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "pos_encoding": spec.pos_encoding,
        "activation": activation,
        "norm_kind": spec.norm_kind,
        "pre_norm": spec.pre_norm,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "image_size": image_size,
        "patch_size": patch_size,
        "grid_size": grid_size,
        "num_patches": num_patches,
        "num_channels": num_channels,
        "num_positions": num_positions,
        "num_register_tokens": num_register_tokens,
        "layer_norm_eps": layer_norm_eps,
        "rope_theta": rope_theta,
        "pooling": pooling_raw,
        "has_cls_token": spec.has_cls_token,
        "has_register_tokens": spec.has_register_tokens,
        "has_layer_scale": spec.has_layer_scale,
        "has_map_head": spec.has_map_head,
        "has_bias": spec.has_bias,
        "metadata": metadata,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }


def vision_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    if model_type not in VISION_FAMILY_SPECS:
        refuse(f"unknown vision model_type {model_type!r}; expected one of {sorted(VISION_FAMILY_SPECS)}")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = VISION_FAMILY_SPECS[model_type]
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


def vision_gguf_metadata(
    model_type: str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return GGUF conversion metadata for a standalone vision encoder family."""
    if model_type not in VISION_FAMILY_SPECS:
        refuse(f"unknown vision model_type {model_type!r}; expected one of {sorted(VISION_FAMILY_SPECS)}")
    spec = VISION_FAMILY_SPECS[model_type]
    meta: dict[str, Any] = {
        "general.architecture": spec.gguf_arch,
        "clip.projector_type": spec.gguf_arch,
        "pos_encoding": spec.pos_encoding,
        "has_cls_token": spec.has_cls_token,
        "has_register_tokens": spec.has_register_tokens,
        "has_layer_scale": spec.has_layer_scale,
        "has_map_head": spec.has_map_head,
        "supports_naflex": bool(spec.gguf_metadata_keys.get("supports_naflex", False)),
    }
    if config is not None:
        norm = normalize_vision_config({"model_type": model_type, **config})
        meta.update(
            {
                "clip.vision.image_size": norm["image_size"],
                "clip.vision.patch_size": norm["patch_size"],
                "clip.vision.embedding_length": norm["hidden_size"],
                "clip.vision.block_count": norm["num_hidden_layers"],
                "clip.vision.attention.head_count": norm["num_attention_heads"],
                "clip.vision.feed_forward_length": norm["intermediate_size"],
                "clip.vision.attention.layer_norm_epsilon": norm["layer_norm_eps"],
            }
        )
        if norm["rope_theta"] is not None:
            meta["clip.vision.rope.freq_base"] = norm["rope_theta"]
    return meta


__all__ = [
    "DEFAULT_DINOV2_IMAGE_SIZE",
    "DEFAULT_DINOV2_PATCH_SIZE",
    "DEFAULT_SIGLIP2_PATCH_SIZE",
    "DEFAULT_SIGLIP_IMAGE_SIZE",
    "DEFAULT_SIGLIP_PATCH_SIZE",
    "DEFAULT_VISION_IMAGE_SIZE",
    "DEFAULT_VISION_NORM_EPS",
    "DEFAULT_VISION_NUM_CHANNELS",
    "DEFAULT_VISION_ROPE_THETA",
    "DINOV2",
    "SIGLIP",
    "SIGLIP2",
    "SUPPORTED_VISION_POOLING",
    "SUPPORTED_VISION_POS_ENCODINGS",
    "VISION_FAMILY_SPECS",
    "VisionFamilySpec",
    "normalize_vision_config",
    "vision_gguf_metadata",
    "vision_tensor_map",
]
