"""T3102: Vision-Language Model (VLM) converter families.

Covers:
- `qwen2_vl` / `qwen2_5_vl`: Qwen2-VL / Qwen2.5-VL (Qwen2 text backbone + MRoPE + ViT tower).
- `qwen3_vl`: Qwen3-VL (Qwen3 text backbone with QK-norm + MRoPE + ViT tower).
- `mllama`: Meta Llama 3.2 Vision (Llama text backbone + cross-attention layers + vision tower).
- `pixtral` / `mistral3`: Mistral Pixtral / Mistral 3 (Mistral/Llama text backbone + vision tower).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, cast

from convert.families.family import Family, head_size, refuse
from convert.families.llama import LLAMA, QWEN2, QWEN3, windowed

__all__ = (
    "CROSS_ATTENTION_MARKERS",
    "MISTRAL3",
    "MLLAMA",
    "MROPE_REQUIRED_SECTIONS",
    "PIXTRAL",
    "QWEN2_5_VL",
    "QWEN2_VL",
    "QWEN3_VL",
    "TEXT_BACKBONE_PREFIXES",
    "VISION_TOWER_PREFIXES",
    "VLM_TEXT_BACKBONES",
    "classify_vlm_tensor_key",
    "extract_vlm_config",
    "extract_vlm_text_config",
    "normalize_mrope_params",
    "split_vlm_tensor_keys",
    "strip_vlm_text_prefix",
    "validate_mrope_section",
)

TensorKind = Literal["vision", "cross_attn", "text", "unknown"]

_VLM_TEXT_CONFIG_KEYS: tuple[str, ...] = ("text_config", "llm_config", "language_config")
_VLM_VISION_CONFIG_KEYS: tuple[str, ...] = ("vision_config", "visual_config", "image_encoder_config")
_VLM_INHERITED_KEYS: tuple[str, ...] = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "tie_word_embeddings",
)

MROPE_REQUIRED_SECTIONS = 3

VISION_TOWER_PREFIXES: tuple[str, ...] = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "multi_modal_projector.",
    "projector.",
    "mm_projector.",
    "vision_proj.",
    "model.visual.",
    "model.vision_tower.",
    "model.vision_model.",
    "model.multi_modal_projector.",
    "vision.",
    "mm.",
    "mmproj.",
    "v.",
)

CROSS_ATTENTION_MARKERS: tuple[str, ...] = (
    ".cross_attn.",
    ".cross_attn_attn_gate",
    ".cross_attn_mlp_gate",
)

TEXT_BACKBONE_PREFIXES: tuple[str, ...] = (
    "language_model.",
    "model.language_model.",
    "llm.",
    "text_model.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
    "layers.",
    "embed_tokens.",
    "norm.",
)

VLM_TEXT_BACKBONES: dict[str, str] = {
    "qwen2_vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen3_vl": "qwen3",
    "mllama": "llama",
    "pixtral": "llama",
    "mistral3": "llama",
}


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _try_head_dim(config: Mapping[str, Any]) -> int | None:
    raw_hd = config.get("head_dim")
    if _is_positive_int(raw_hd):
        return raw_hd
    hidden = config.get("hidden_size")
    heads = config.get("num_attention_heads")
    if (
        isinstance(hidden, int)
        and not isinstance(hidden, bool)
        and hidden > 0
        and isinstance(heads, int)
        and not isinstance(heads, bool)
        and heads > 0
        and hidden % heads == 0
    ):
        return head_size(config)
    return None


def classify_vlm_tensor_key(key: str) -> TensorKind:
    """Classify a VLM checkpoint tensor or metadata key into vision, cross_attn, text, or unknown."""
    if not isinstance(cast(object, key), str) or not key:
        return "unknown"
    if any(marker in key for marker in CROSS_ATTENTION_MARKERS):
        return "cross_attn"
    if key.startswith(VISION_TOWER_PREFIXES):
        return "vision"
    if key.startswith(TEXT_BACKBONE_PREFIXES):
        return "text"
    return "unknown"


def split_vlm_tensor_keys(keys: Iterable[str]) -> dict[TensorKind, list[str]]:
    """Partition VLM tensor keys into `text`, `vision`, `cross_attn`, and `unknown` lists."""
    grouped: dict[TensorKind, list[str]] = {
        "text": [],
        "vision": [],
        "cross_attn": [],
        "unknown": [],
    }
    for key in keys:
        grouped[classify_vlm_tensor_key(key)].append(key)
    return grouped


def strip_vlm_text_prefix(key: str) -> str:
    """Normalize a nested VLM text-backbone tensor name to canonical Hugging Face `model.*` naming."""
    if not isinstance(cast(object, key), str):
        return key
    for prefix in ("language_model.model.", "llm.model.", "text_model.model.", "model.language_model."):
        if key.startswith(prefix):
            return "model." + key[len(prefix) :]
    for prefix in ("language_model.", "llm.", "text_model."):
        if key.startswith(prefix):
            rest = key[len(prefix) :]
            if rest.startswith(("lm_head.", "model.")):
                return rest
            return "model." + rest
    return key


def validate_mrope_section(mrope_section: Any, head_dim: int | None = None) -> tuple[int, ...]:
    """Validate Qwen-VL Multimodal RoPE `mrope_section` (T, H, W) integers.

    Each entry must be a positive integer. When `head_dim` is supplied and positive,
    `sum(mrope_section) * 2` must equal `head_dim` (because RoPE operates on pairs).
    """
    if not isinstance(mrope_section, (list, tuple)):
        refuse(f"mrope_section must be a list of {MROPE_REQUIRED_SECTIONS} positive integers, got {mrope_section!r}")
    mrope_seq = cast(list[Any] | tuple[Any, ...], mrope_section)
    if len(mrope_seq) != MROPE_REQUIRED_SECTIONS:
        refuse(
            f"mrope_section must contain exactly {MROPE_REQUIRED_SECTIONS} sections (T, H, W), "
            f"got {len(mrope_seq)}"
        )
    sections: list[int] = []
    for item in mrope_seq:
        if not _is_positive_int(item):
            refuse(f"mrope_section entries must be positive integers, got {mrope_section!r}")
        sections.append(item)
    if head_dim is not None:
        if not _is_positive_int(head_dim) or head_dim % 2 != 0:
            refuse(f"head_dim must be a positive even integer for MRoPE validation, got {head_dim!r}")
        total = sum(sections) * 2
        if total != head_dim:
            refuse(
                f"mrope_section {sections} sums to {sum(sections)} pairs ({total} dims), "
                f"which does not match head_dim={head_dim}"
            )
    return tuple(sections)


def _extract_mrope_fields(config: Mapping[str, Any]) -> tuple[tuple[int, ...] | None, bool | None]:
    raw_section: Any = config.get("mrope_section")
    raw_interleaved: Any = config.get("mrope_interleaved")
    for container_key in ("rope_scaling", "rope_parameters"):
        container = config.get(container_key)
        if isinstance(container, Mapping):
            container_map = cast(Mapping[str, Any], container)
            if raw_section is None and "mrope_section" in container_map:
                raw_section = container_map["mrope_section"]
            if raw_interleaved is None and "mrope_interleaved" in container_map:
                raw_interleaved = container_map["mrope_interleaved"]
    if raw_interleaved is not None and not isinstance(raw_interleaved, bool):
        refuse(f"mrope_interleaved must be a boolean, got {raw_interleaved!r}")
    if raw_section is None:
        return None, raw_interleaved
    return validate_mrope_section(raw_section, head_dim=_try_head_dim(config)), raw_interleaved


def normalize_mrope_params(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize MRoPE metadata for text-backbone conversion.

    Strips `mrope_section`, `mrope_interleaved`, and `rope_type='mrope'` from `rope_scaling` /
    `rope_parameters` so the downstream text backbone sees standard 1D RoPE parameters, while
    preserving `mrope_section` as a validated top-level list if it was specified.
    """
    if not isinstance(cast(object, config), Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")
    out = dict(config)
    sections, interleaved = _extract_mrope_fields(out)

    for container_key in ("rope_scaling", "rope_parameters"):
        container = out.get(container_key)
        if not isinstance(container, Mapping):
            continue
        container_map = cast(Mapping[str, Any], container)
        rope_kind = container_map.get("rope_type", container_map.get("type"))
        has_mrope_keys = "mrope_section" in container_map or "mrope_interleaved" in container_map
        if rope_kind != "mrope" and not has_mrope_keys:
            continue
        cleaned: dict[str, Any] = {
            k: v
            for k, v in container_map.items()
            if k not in ("mrope_section", "mrope_interleaved")
        }
        if rope_kind == "mrope":
            cleaned.pop("rope_type", None)
            cleaned.pop("type", None)
        if cleaned:
            out[container_key] = cleaned
        else:
            out.pop(container_key, None)

    if sections is not None:
        out["mrope_section"] = list(sections)
    if interleaved is not None:
        out["mrope_interleaved"] = interleaved
    return out


def extract_vlm_text_config(
    config: Mapping[str, Any],
    *,
    target_model_type: str | None = None,
    apply_window: bool = False,
) -> dict[str, Any]:
    """Extract and normalize the text backbone config from a VLM composite config.json."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")
    raw_model_type = config.get("model_type")
    nested: Mapping[str, Any] | None = None
    for key in _VLM_TEXT_CONFIG_KEYS:
        candidate = config.get(key)
        if isinstance(candidate, Mapping):
            nested = cast(Mapping[str, Any], candidate)
            break

    merged: dict[str, Any] = dict(nested) if nested is not None else dict(config)
    if nested is not None:
        for inherited in _VLM_INHERITED_KEYS:
            if inherited in config and inherited not in merged:
                merged[inherited] = config[inherited]

    merged = normalize_mrope_params(merged)

    if target_model_type is None and isinstance(raw_model_type, str):
        target_model_type = VLM_TEXT_BACKBONES.get(raw_model_type)
    if target_model_type is not None:
        merged["model_type"] = target_model_type

    if apply_window:
        merged = windowed(merged)
    return merged


def extract_vlm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a structured VLM descriptor containing extracted text/vision configs and MRoPE info."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")
    raw_model_type = config.get("model_type")
    backbone = VLM_TEXT_BACKBONES.get(raw_model_type) if isinstance(raw_model_type, str) else None
    text_cfg = extract_vlm_text_config(
        config,
        target_model_type=backbone,
        apply_window=raw_model_type in ("pixtral", "mistral3"),
    )
    vision_cfg: dict[str, Any] | None = None
    for key in _VLM_VISION_CONFIG_KEYS:
        candidate = config.get(key)
        if isinstance(candidate, Mapping):
            vision_cfg = dict(cast(Mapping[str, Any], candidate))
            break

    raw_cross = text_cfg.get("cross_attention_layers")
    cross_layers: list[int] = (
        [int(i) for i in cast(list[Any] | tuple[Any, ...], raw_cross) if isinstance(i, int) and not isinstance(i, bool) and i >= 0]
        if isinstance(raw_cross, (list, tuple))
        else []
    )
    return {
        "model_type": raw_model_type,
        "text_backbone": backbone,
        "text_config": text_cfg,
        "vision_config": vision_cfg,
        "has_vision_config": vision_cfg is not None,
        "mrope_section": text_cfg.get("mrope_section"),
        "mrope_interleaved": text_cfg.get("mrope_interleaved"),
        "cross_attention_layers": cross_layers,
    }


def _qwen2_vl_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_vlm_text_config(config, target_model_type="qwen2")


def _qwen3_vl_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_vlm_text_config(config, target_model_type="qwen3")


def _mllama_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_vlm_text_config(config, target_model_type="llama")


def _mistral_vlm_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return extract_vlm_text_config(config, target_model_type="llama", apply_window=True)


QWEN2_VL: Family = QWEN2._replace(
    title="Qwen2-VL",
    renamed=True,
    before=_qwen2_vl_before,
    gguf=None,
)
QWEN2_5_VL: Family = QWEN2._replace(
    title="Qwen2.5-VL",
    renamed=True,
    before=_qwen2_vl_before,
    gguf=None,
)
QWEN3_VL: Family = QWEN3._replace(
    title="Qwen3-VL",
    renamed=True,
    before=_qwen3_vl_before,
    gguf=None,
)
MLLAMA: Family = LLAMA._replace(
    title="Llama 3.2 Vision",
    renamed=True,
    before=_mllama_before,
    gguf=None,
)
PIXTRAL: Family = LLAMA._replace(
    title="Pixtral",
    renamed=True,
    before=_mistral_vlm_before,
    gguf=None,
)
MISTRAL3: Family = LLAMA._replace(
    title="Mistral 3",
    renamed=True,
    before=_mistral_vlm_before,
    gguf=None,
)
