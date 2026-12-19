# The families of models the converter takes (T359), by config.json's model_type: the one table the shared flow
# (convert/config.py, plan.py, gguf.py, conversion.py) looks a model up in. A new family is a record here (Family, in
# family.py) and nothing in those files: one that is a Llama but for a number or two is LLAMA._replace(...) in
# llama.py, as a Granite and a SmolLM3 are.
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from engine.layout import layout_of

from convert.families.aliases import (
    GGUF_ARCH_ALIASES,
    GGUF_DELEGATES,
    MODEL_TYPE_ALIASES,
    MULTIMODAL_MODEL_TYPE_ALIASES,
    TEXT_CONFIG_KEYS,
    gguf_delegate_of,
    is_multimodal_config,
    normalize_model_type,
    resolve_gguf_arch,
    resolve_gguf_family,
    unwrap_text_config,
)
from convert.families.family import Family
from convert.families.llama import LLAMA
from convert.families.registry import (
    FAMILIES,
    GGUF,
    LAYOUTS,
    by_gguf,
    named,
    titles,
)
from convert.families.suggestions import (
    KNOWN_ARCHITECTURES,
    ArchitectureSuggestion,
    extract_architectures,
    format_unknown_architecture_warning,
    suggest_family_for_architecture,
)

__all__ = [
    "ArchitectureSuggestion",
    "FAMILIES",
    "Family",
    "GGUF",
    "GGUF_ARCH_ALIASES",
    "GGUF_DELEGATES",
    "KNOWN_ARCHITECTURES",
    "LAYOUTS",
    "MODEL_TYPE_ALIASES",
    "MULTIMODAL_MODEL_TYPE_ALIASES",
    "TEXT_CONFIG_KEYS",
    "by_gguf",
    "extract_architectures",
    "family_of",
    "format_unknown_architecture_warning",
    "gguf_delegate_of",
    "is_multimodal_config",
    "named",
    "normalize_model_type",
    "of_layout",
    "resolve_gguf_arch",
    "resolve_gguf_family",
    "suggest_family_for_architecture",
    "titles",
    "unwrap_text_config",
]


def family_of(config: Mapping[str, Any]) -> Family:
    """The family of a config.json, by its model_type. One of no family the converter knows is read as a Llama here
    (as its layout and the forward pass read an unknown arch) and refused by check_config()."""
    canonical = normalize_model_type(config.get("model_type"))
    return FAMILIES[canonical] if canonical is not None else LLAMA


def of_layout(arch: str) -> Family:
    """The family that stands for a layout, for what is asked of a form alone (conversion_plan(), name_prefix()). T393:
    a name that is no layout's is refused in the engine's words (layout_of()), as every other way in refuses it, not
    read as a Llama."""
    layout_of(arch)
    return LAYOUTS[arch] if arch in LAYOUTS else FAMILIES[arch]
