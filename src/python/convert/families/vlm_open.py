"""T3103: Open Vision-Language Model (VLM) & Any-to-Any converter families (Wave 2).

Covers 13 open VLM / multimodal / Any-to-Any families:
- `llava` / `llava_next`: LLaVA / LLaVA-NeXT / LLaVA-OneVision (Llama/Qwen2 text backbone + ViT + AnyRes pinpoints).
- `internvl`: InternVL / InternVL2 / InternVL2.5 / InternVL3 (Qwen2/InternLM2/Llama backbone + InternViT + dynamic patches).
- `smolvlm` / `idefics3`: SmolVLM / Idefics3 (Llama/SmolLM2 backbone + SigLIP + pixel-shuffle connector).
- `paligemma`: PaliGemma / PaliGemma 2 (Gemma/Gemma2 backbone + SigLIP + multimodal projector).
- `gemma3n`: Gemma 3n (Gemma 3 MatFormer text backbone + MobileNetV5 vision tower + audio tower).
- `aya_vision`: Aya Vision (Cohere2 text backbone + SigLIP + downsample projector).
- `molmo`: Molmo (OLMo/Qwen2/Llama backbone + vision_backbone + 2D pooling projector).
- `florence2`: Florence-2 (BART encoder-decoder text backbone + DaViT vision tower).
- `janus`: Janus / Janus-Pro (Llama/DeepSeek text backbone + decoupled understanding & generation visual branches).
- `chameleon`: Chameleon (Llama-like early-fusion discrete-token backbone + VQ-VAE `vqmodel`).
- `emu3`: Emu3 (Llama-like unified autoregressive discrete-token backbone + vision tokenizer).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, TypeGuard, cast

from convert.families.classic import GEMMA
from convert.families.cohere import COHERE2
from convert.families.family import Family, refuse
from convert.families.gemma2 import GEMMA2
from convert.families.gemma3 import GEMMA3
from convert.families.llama import LLAMA, windowed
from convert.families.seq2seq import BART

__all__ = (
    "ANY_TO_ANY_FAMILIES",
    "AUDIO_CAPABLE_VLM_FAMILIES",
    "AYA_VISION",
    "CHAMELEON",
    "EMU3",
    "FLORENCE2",
    "GEMMA3N",
    "IDEFICS3",
    "INTERNVL",
    "JANUS",
    "LLAVA",
    "LLAVA_NEXT",
    "MOLMO",
    "OPEN_VLM_AUDIO_PREFIXES",
    "OPEN_VLM_DISCRETE_TOKEN_PREFIXES",
    "OPEN_VLM_TEXT_PREFIXES",
    "OPEN_VLM_VISION_PREFIXES",
    "PALIGEMMA",
    "SMOLVLM",
    "VLM_OPEN_TEXT_BACKBONES",
    "classify_open_vlm_tensor_key",
    "extract_open_vlm_config",
    "extract_open_vlm_text_config",
    "normalize_vlm_resolution_config",
    "split_open_vlm_tensor_keys",
    "strip_open_vlm_text_prefix",
)

OpenVlmTensorKind = Literal["vision", "audio", "discrete_token", "text", "unknown"]
ModalityMode = Literal["vision_language", "audio_vision_language", "any_to_any"]

_OPEN_VLM_TEXT_CONFIG_KEYS: tuple[str, ...] = ("text_config", "llm_config", "language_config")
_OPEN_VLM_VISION_CONFIG_KEYS: tuple[str, ...] = (
    "vision_config",
    "visual_config",
    "image_encoder_config",
    "vision_backbone_config",
)
_OPEN_VLM_AUDIO_CONFIG_KEYS: tuple[str, ...] = ("audio_config",)
_OPEN_VLM_VQ_CONFIG_KEYS: tuple[str, ...] = (
    "vq_config",
    "vision_tokenizer_config",
    "gen_vision_config",
)
_OPEN_VLM_INHERITED_KEYS: tuple[str, ...] = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "tie_word_embeddings",
)

_SUPPORTED_NESTED_TEXT_BACKBONES: frozenset[str] = frozenset(
    {
        "llama",
        "qwen2",
        "qwen3",
        "gemma",
        "gemma2",
        "gemma3_text",
        "cohere",
        "cohere2",
        "olmo",
        "olmo2",
        "internlm2",
        "bart",
    }
)

VLM_OPEN_TEXT_BACKBONES: dict[str, str] = {
    "llava": "llama",
    "llava_next": "llama",
    "internvl": "qwen2",
    "smolvlm": "llama",
    "idefics3": "llama",
    "paligemma": "gemma",
    "gemma3n": "gemma3_text",
    "aya_vision": "cohere2",
    "molmo": "olmo",
    "florence2": "bart",
    "janus": "llama",
    "chameleon": "llama",
    "emu3": "llama",
}

ANY_TO_ANY_FAMILIES: frozenset[str] = frozenset({"janus", "chameleon", "emu3"})
AUDIO_CAPABLE_VLM_FAMILIES: frozenset[str] = frozenset({"gemma3n"})

OPEN_VLM_DISCRETE_TOKEN_PREFIXES: tuple[str, ...] = (
    "vqmodel.",
    "model.vqmodel.",
    "vq_model.",
    "model.vq_model.",
    "vision_tokenizer.",
    "model.vision_tokenizer.",
    "visual_tokenizer.",
    "image_tokenizer.",
    "gen_vision_model.",
    "gen_aligner.",
    "gen_head.",
    "gen_embed.",
    "codebook.",
    "quantize.",
)

OPEN_VLM_AUDIO_PREFIXES: tuple[str, ...] = (
    "audio_tower.",
    "model.audio_tower.",
    "audio_model.",
    "model.audio_model.",
    "embed_audio.",
    "model.embed_audio.",
)

OPEN_VLM_VISION_PREFIXES: tuple[str, ...] = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "vision_backbone.",
    "vision.",
    "multi_modal_projector.",
    "mm_projector.",
    "projector.",
    "vision_proj.",
    "connector.",
    "modality_projection.",
    "mlp1.",
    "aligner.",
    "image_vit.",
    "image_projector.",
    "image_pooling_2d.",
    "image_projection.",
    "image_pos_embed.",
    "visual_temporal_embed.",
    "embed_vision.",
    "model.visual.",
    "model.vision_tower.",
    "model.vision_model.",
    "model.vision_backbone.",
    "model.multi_modal_projector.",
    "model.connector.",
    "model.modality_projection.",
    "model.embed_vision.",
    "mm.",
    "mmproj.",
    "v.",
)

OPEN_VLM_TEXT_PREFIXES: tuple[str, ...] = (
    "language_model.",
    "model.language_model.",
    "llm.",
    "text_model.",
    "model.text_model.",
    "transformer.",
    "model.transformer.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
    "layers.",
    "embed_tokens.",
    "norm.",
    "encoder.",
    "decoder.",
    "shared.",
)


def _is_positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0


def classify_open_vlm_tensor_key(key: str) -> OpenVlmTensorKind:
    """Classify an open VLM / Any-to-Any tensor key into discrete_token, audio, vision, text, or unknown."""
    if not isinstance(cast(object, key), str) or not key:
        return "unknown"
    if key.startswith(OPEN_VLM_DISCRETE_TOKEN_PREFIXES):
        return "discrete_token"
    if key.startswith(OPEN_VLM_AUDIO_PREFIXES):
        return "audio"
    if key.startswith(OPEN_VLM_VISION_PREFIXES):
        return "vision"
    if key.startswith(OPEN_VLM_TEXT_PREFIXES):
        return "text"
    return "unknown"


def split_open_vlm_tensor_keys(keys: Iterable[str]) -> dict[OpenVlmTensorKind, list[str]]:
    """Partition open VLM tensor keys into `text`, `vision`, `audio`, `discrete_token`, and `unknown` lists."""
    grouped: dict[OpenVlmTensorKind, list[str]] = {
        "text": [],
        "vision": [],
        "audio": [],
        "discrete_token": [],
        "unknown": [],
    }
    for key in keys:
        grouped[classify_open_vlm_tensor_key(key)].append(key)
    return grouped


def strip_open_vlm_text_prefix(key: str) -> str:
    """Normalize a nested open VLM text-backbone tensor key to canonical Hugging Face `model.*` naming."""
    if not isinstance(cast(object, key), str):
        return key
    for prefix in (
        "language_model.model.",
        "llm.model.",
        "text_model.model.",
        "model.language_model.",
        "model.text_model.",
        "model.transformer.",
    ):
        if key.startswith(prefix):
            return "model." + key[len(prefix) :]
    for prefix in ("language_model.", "llm.", "text_model.", "transformer."):
        if key.startswith(prefix):
            rest = key[len(prefix) :]
            if rest.startswith(("lm_head.", "model.", "encoder.", "decoder.", "shared.")):
                return rest
            return "model." + rest
    return key


def _parse_image_size(raw: Any) -> tuple[int, int] | None:
    if raw is None:
        return None
    if _is_positive_int(raw):
        return (raw, raw)
    if isinstance(raw, (list, tuple)):
        raw_seq = cast(list[Any] | tuple[Any, ...], raw)
        if len(raw_seq) == 2 and all(_is_positive_int(x) for x in raw_seq):
            return (int(raw_seq[0]), int(raw_seq[1]))
    if isinstance(raw, Mapping):
        raw_map = cast(Mapping[str, Any], raw)
        h = raw_map.get("height")
        w = raw_map.get("width")
        if _is_positive_int(h) and _is_positive_int(w):
            return (int(h), int(w))
        longest = raw_map.get("longest_edge")
        if _is_positive_int(longest):
            return (int(longest), int(longest))
    refuse(f"image_size must be a positive integer or [height, width] pair, got {raw!r}")


def _parse_grid_pinpoints(raw: Any) -> list[list[int]]:
    if not isinstance(raw, (list, tuple)):
        refuse(f"image_grid_pinpoints must be a non-empty list of [height, width] pairs, got {raw!r}")
    raw_seq = cast(list[Any] | tuple[Any, ...], raw)
    if len(raw_seq) == 0:
        refuse(f"image_grid_pinpoints must be a non-empty list of [height, width] pairs, got {raw!r}")
    parsed: list[list[int]] = []
    for item in raw_seq:
        if not isinstance(item, (list, tuple)):
            refuse(f"each image_grid_pinpoints entry must be a [height, width] pair of positive ints, got {item!r}")
        item_seq = cast(list[Any] | tuple[Any, ...], item)
        if not (len(item_seq) == 2 and all(_is_positive_int(x) for x in item_seq)):
            refuse(f"each image_grid_pinpoints entry must be a [height, width] pair of positive ints, got {item!r}")
        parsed.append([int(item_seq[0]), int(item_seq[1])])
    return parsed


def _first_mapping(config: Mapping[str, Any], keys: tuple[str, ...]) -> Mapping[str, Any] | None:
    for key in keys:
        candidate = config.get(key)
        if isinstance(candidate, Mapping):
            return cast(Mapping[str, Any], candidate)
    return None


def normalize_vlm_resolution_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate resolution, tiling, projection, and discrete-token metadata from a VLM config."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")

    raw_model_type = config.get("model_type")
    vision_cfg = _first_mapping(config, _OPEN_VLM_VISION_CONFIG_KEYS)
    vq_cfg = _first_mapping(config, _OPEN_VLM_VQ_CONFIG_KEYS)

    raw_image_size = config.get("force_image_size")
    if raw_image_size is None:
        raw_image_size = config.get("image_size")
    if raw_image_size is None and vision_cfg is not None:
        raw_image_size = vision_cfg.get("image_size", vision_cfg.get("size"))
    image_size = _parse_image_size(raw_image_size)

    raw_patch_size = config.get("patch_size")
    if raw_patch_size is None and vision_cfg is not None:
        raw_patch_size = vision_cfg.get("patch_size")
    if raw_patch_size is not None and not _is_positive_int(raw_patch_size):
        refuse(f"patch_size must be a positive integer, got {raw_patch_size!r}")

    pinpoints: list[list[int]] | None = None
    if "image_grid_pinpoints" in config and config["image_grid_pinpoints"] is not None:
        pinpoints = _parse_grid_pinpoints(config["image_grid_pinpoints"])

    min_patch = config.get("min_dynamic_patch")
    max_patch = config.get("max_dynamic_patch")
    if min_patch is not None and not _is_positive_int(min_patch):
        refuse(f"min_dynamic_patch must be a positive integer, got {min_patch!r}")
    if max_patch is not None and not _is_positive_int(max_patch):
        refuse(f"max_dynamic_patch must be a positive integer, got {max_patch!r}")
    if min_patch is not None and max_patch is not None and min_patch > max_patch:
        refuse(f"min_dynamic_patch ({min_patch}) cannot exceed max_dynamic_patch ({max_patch})")

    dynamic_image_size = config.get("dynamic_image_size")
    if dynamic_image_size is not None and not isinstance(dynamic_image_size, bool):
        refuse(f"dynamic_image_size must be a boolean, got {dynamic_image_size!r}")

    scale_factor: float | None = None
    for scale_key in ("downsample_ratio", "downsample_factor", "scale_factor"):
        raw_scale = config.get(scale_key)
        if raw_scale is not None:
            if not _is_positive_number(raw_scale):
                refuse(f"{scale_key} must be a positive number, got {raw_scale!r}")
            scale_factor = float(raw_scale)
            break

    image_token_index: int | None = None
    for tok_key in ("image_token_index", "image_token_id"):
        raw_tok = config.get(tok_key)
        if raw_tok is not None:
            if not _is_non_negative_int(raw_tok):
                refuse(f"{tok_key} must be a non-negative integer, got {raw_tok!r}")
            image_token_index = raw_tok
            break

    projection_dim = config.get("projection_dim")
    if projection_dim is not None and not _is_positive_int(projection_dim):
        refuse(f"projection_dim must be a positive integer, got {projection_dim!r}")

    discrete_vocab_size: int | None = None
    for vq_key in ("image_vocab_size", "vision_vocab_size", "codebook_size", "vq_vocab_size"):
        raw_vq = config.get(vq_key)
        if raw_vq is None and vq_cfg is not None:
            raw_vq = vq_cfg.get(vq_key)
        if raw_vq is not None:
            if not _is_positive_int(raw_vq):
                refuse(f"{vq_key} must be a positive integer, got {raw_vq!r}")
            discrete_vocab_size = raw_vq
            break
    if discrete_vocab_size is None and vq_cfg is not None:
        raw_num_emb = vq_cfg.get("num_embeddings")
        if raw_num_emb is not None:
            if not _is_positive_int(raw_num_emb):
                refuse(f"vq_config.num_embeddings must be a positive integer, got {raw_num_emb!r}")
            discrete_vocab_size = raw_num_emb

    modality_mode: ModalityMode
    if isinstance(raw_model_type, str) and raw_model_type in ANY_TO_ANY_FAMILIES:
        modality_mode = "any_to_any"
    elif isinstance(raw_model_type, str) and raw_model_type in AUDIO_CAPABLE_VLM_FAMILIES:
        modality_mode = "audio_vision_language"
    else:
        modality_mode = "vision_language"

    return {
        "modality_mode": modality_mode,
        "image_size": list(image_size) if image_size is not None else None,
        "patch_size": raw_patch_size,
        "image_grid_pinpoints": pinpoints,
        "min_dynamic_patch": min_patch,
        "max_dynamic_patch": max_patch,
        "dynamic_image_size": dynamic_image_size,
        "scale_factor": scale_factor,
        "image_token_index": image_token_index,
        "projection_dim": projection_dim,
        "discrete_vocab_size": discrete_vocab_size,
    }


def _apply_bart_field_aliases(merged: dict[str, Any]) -> None:
    if "hidden_size" not in merged and "d_model" in merged:
        merged["hidden_size"] = merged["d_model"]
    if "num_hidden_layers" not in merged:
        if "decoder_layers" in merged:
            merged["num_hidden_layers"] = merged["decoder_layers"]
        elif "encoder_layers" in merged:
            merged["num_hidden_layers"] = merged["encoder_layers"]
    if "num_attention_heads" not in merged:
        if "decoder_attention_heads" in merged:
            merged["num_attention_heads"] = merged["decoder_attention_heads"]
        elif "encoder_attention_heads" in merged:
            merged["num_attention_heads"] = merged["encoder_attention_heads"]
    if "intermediate_size" not in merged:
        if "decoder_ffn_dim" in merged:
            merged["intermediate_size"] = merged["decoder_ffn_dim"]
        elif "encoder_ffn_dim" in merged:
            merged["intermediate_size"] = merged["encoder_ffn_dim"]


def _apply_molmo_field_aliases(merged: dict[str, Any]) -> None:
    alias_pairs = (
        ("d_model", "hidden_size"),
        ("n_layers", "num_hidden_layers"),
        ("n_heads", "num_attention_heads"),
        ("n_kv_heads", "num_key_value_heads"),
        ("mlp_hidden_size", "intermediate_size"),
        ("max_sequence_length", "max_position_embeddings"),
    )
    for src, dst in alias_pairs:
        if dst not in merged and src in merged:
            merged[dst] = merged[src]


def extract_open_vlm_text_config(
    config: Mapping[str, Any],
    *,
    target_model_type: str | None = None,
    preserve_nested_backbone: bool = False,
) -> dict[str, Any]:
    """Extract and normalize the text backbone config from an open VLM / Any-to-Any composite config.json."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")

    # Validate resolution/tiling/discrete-token metadata upfront so malformed VLM configs fail clearly.
    normalize_vlm_resolution_config(config)

    raw_model_type = config.get("model_type")
    nested = _first_mapping(config, _OPEN_VLM_TEXT_CONFIG_KEYS)

    merged: dict[str, Any] = dict(nested) if nested is not None else dict(config)
    if nested is not None:
        for inherited in _OPEN_VLM_INHERITED_KEYS:
            if inherited in config and inherited not in merged:
                merged[inherited] = config[inherited]

    if raw_model_type == "florence2":
        _apply_bart_field_aliases(merged)
    elif raw_model_type == "molmo":
        _apply_molmo_field_aliases(merged)

    nested_type = nested.get("model_type") if nested is not None else None
    apply_window = False
    resolved_type: str | None = None
    if preserve_nested_backbone and isinstance(nested_type, str):
        if nested_type == "mistral":
            resolved_type = "llama"
            apply_window = True
        elif nested_type in _SUPPORTED_NESTED_TEXT_BACKBONES:
            resolved_type = nested_type

    if resolved_type is None:
        if target_model_type is not None:
            resolved_type = target_model_type
        elif isinstance(raw_model_type, str):
            resolved_type = VLM_OPEN_TEXT_BACKBONES.get(raw_model_type)

    if resolved_type is not None:
        merged["model_type"] = resolved_type

    if apply_window:
        merged = windowed(merged)
    return merged


def extract_open_vlm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a structured descriptor with extracted text/vision/audio/VQ configs and normalized resolution info."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")

    raw_model_type = config.get("model_type")
    normalized_type = (
        raw_model_type.strip().lower().replace("-", "_") if isinstance(raw_model_type, str) else None
    )
    if normalized_type == "internvl_chat":
        normalized_type = "internvl"
    resolution = normalize_vlm_resolution_config(config)
    preserve_nested = normalized_type in ("llava", "llava_next", "internvl", "paligemma", "molmo")
    default_backbone = VLM_OPEN_TEXT_BACKBONES.get(normalized_type) if normalized_type is not None else None
    text_cfg = extract_open_vlm_text_config(
        config,
        target_model_type=default_backbone,
        preserve_nested_backbone=preserve_nested,
    )

    vision_cfg = _first_mapping(config, _OPEN_VLM_VISION_CONFIG_KEYS)
    audio_cfg = _first_mapping(config, _OPEN_VLM_AUDIO_CONFIG_KEYS)
    vq_cfg = _first_mapping(config, _OPEN_VLM_VQ_CONFIG_KEYS)

    return {
        "model_type": raw_model_type,
        "modality_mode": resolution["modality_mode"],
        "text_backbone": text_cfg.get("model_type"),
        "text_config": text_cfg,
        "vision_config": dict(vision_cfg) if vision_cfg is not None else None,
        "has_vision_config": vision_cfg is not None,
        "audio_config": dict(audio_cfg) if audio_cfg is not None else None,
        "has_audio_config": audio_cfg is not None,
        "vq_config": dict(vq_cfg) if vq_cfg is not None else None,
        "has_vq_config": vq_cfg is not None,
        "resolution": resolution,
    }


def _llava_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama", preserve_nested_backbone=True)


def _llava_next_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama", preserve_nested_backbone=True)


def _internvl_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="qwen2", preserve_nested_backbone=True)


def _smolvlm_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama")


def _idefics3_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama")


def _paligemma_before(config: Mapping[str, Any]) -> dict[str, Any]:
    extracted = extract_open_vlm_text_config(config, target_model_type="gemma", preserve_nested_backbone=True)
    if extracted.get("model_type") == "gemma2":
        return GEMMA2.before(extracted)
    return extracted


def _gemma3n_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return GEMMA3.before(extract_open_vlm_text_config(config, target_model_type="gemma3_text"))


def _aya_vision_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return COHERE2.before(extract_open_vlm_text_config(config, target_model_type="cohere2"))


def _molmo_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="olmo", preserve_nested_backbone=True)


def _florence2_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="bart")


def _janus_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama")


def _chameleon_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama")


def _emu3_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_open_vlm_text_config(config, target_model_type="llama")


LLAVA: Family = LLAMA._replace(
    title="LLaVA",
    renamed=True,
    before=_llava_before,
    gguf=None,
)
LLAVA_NEXT: Family = LLAMA._replace(
    title="LLaVA-NeXT",
    renamed=True,
    before=_llava_next_before,
    gguf=None,
)
INTERNVL: Family = LLAMA._replace(
    title="InternVL",
    renamed=True,
    before=_internvl_before,
    gguf=None,
)
SMOLVLM: Family = LLAMA._replace(
    title="SmolVLM",
    renamed=True,
    before=_smolvlm_before,
    gguf=None,
)
IDEFICS3: Family = LLAMA._replace(
    title="Idefics3",
    renamed=True,
    before=_idefics3_before,
    gguf=None,
)
PALIGEMMA: Family = GEMMA._replace(
    title="PaliGemma",
    renamed=True,
    before=_paligemma_before,
    gguf=None,
)
GEMMA3N: Family = GEMMA3._replace(
    title="Gemma 3n",
    renamed=True,
    before=_gemma3n_before,
    gguf=None,
)
AYA_VISION: Family = LLAMA._replace(
    title="Aya Vision",
    renamed=True,
    before=_aya_vision_before,
    gguf=None,
)
MOLMO: Family = LLAMA._replace(
    title="Molmo",
    renamed=True,
    before=_molmo_before,
    gguf=None,
)
FLORENCE2: Family = BART._replace(
    title="Florence-2",
    renamed=True,
    before=_florence2_before,
    gguf=None,
)
JANUS: Family = LLAMA._replace(
    title="Janus",
    renamed=True,
    before=_janus_before,
    gguf=None,
)
CHAMELEON: Family = LLAMA._replace(
    title="Chameleon",
    renamed=True,
    before=_chameleon_before,
    gguf=None,
)
EMU3: Family = LLAMA._replace(
    title="Emu3",
    renamed=True,
    before=_emu3_before,
    gguf=None,
)
