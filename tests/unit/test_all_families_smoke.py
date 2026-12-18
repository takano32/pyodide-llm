"""T3125: Dynamic all-families synthetic config.json, safetensors, and GGUF smoke test matrix.

Iterates dynamically over every entry registered in `convert.families.FAMILIES` (no hardcoded
family count) so newly added families are covered automatically.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable
from typing import Any

import pytest
from convert.config import check_config, load_config_json, normalize
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    GGUF_DELEGATES,
    KNOWN_ARCHITECTURES,
    family_of,
    format_unknown_architecture_warning,
    gguf_delegate_of,
    normalize_model_type,
    of_layout,
    resolve_gguf_arch,
)
from convert.families.family import Family
from convert.gguf_mapping import gguf_model
from convert.sources import Safetensors
from engine.layout_core import TABLE
from engine.layouts import LAYOUTS, Dims, Layout, layout_of, tensor_rows

BASE_CONFIG: dict[str, Any] = {
    "hidden_size": 256,
    "intermediate_size": 768,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 2048,
    "max_position_embeddings": 4096,
}

_LINEAR_SPEC: dict[str, int] = {
    "every": 4,
    "key_heads": 2,
    "value_heads": 4,
    "key_dim": 64,
    "value_dim": 128,
    "conv": 4,
}

# Minimal valid (header, form, rotary) per engine layout architecture.
_ARCH_SPECS: dict[str, tuple[list[int], dict[str, Any], int | tuple[int, ...]]] = {
    "llama": ([256, 768, 4, 4, 2, -2048, 320], {"bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "gpt2": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "gpt2"}, 0),
    "neox": ([256, 1024, 3, 8, 8, -2048, 320], {"arch": "neox"}, 8),
    "qwen35": (
        [256, 768, 8, 4, 2, -2048, 320],
        {"arch": "qwen35", "head_dim": 128, "linear": _LINEAR_SPEC},
        32,
    ),
    "lfm2": (
        [256, 768, 8, 8, 4, -2048, 320],
        {"arch": "lfm2", "convolution": {"layers": "ccaccaca", "taps": 3}},
        0,
    ),
    "gemma3": ([256, 768, 6, 4, 1, -2048, 320], {"arch": "gemma3", "head_dim": 128}, 0),
    "gemma4": (
        [256, 768, 6, 4, 1, -2048, 320],
        {
            "arch": "gemma4",
            "head_dim": 128,
            "wide": {"layers": [2, 5], "head_dim": 256},
            "double": [4, 5],
            "kv_shared": {"layers": [4, 5], "from": [3, 2]},
            "per_layer": 16,
        },
        0,
    ),
    "spark": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "spark", "head_dim": 128}, (128, 128, 128, 32)),
    "plamo3": ([256, 768, 8, 4, 1, -2048, 320], {"arch": "plamo3", "head_dim": 128}, 0),
    "gemma2": ([256, 768, 6, 4, 2, -2048, 320], {"arch": "gemma2", "head_dim": 128}, 0),
    "bitnet": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "bitnet", "head_dim": 128}, 0),
    "phi3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "phi3"}, 48),
    "stablelm": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "stablelm", "bias": True, "qk_norm": True}, 16),
    "lfm3": (
        [256, 768, 8, 8, 4, -2048, 320],
        {"arch": "lfm3", "qk_norm": True, "convolution": {"layers": "ccaccaca", "taps": 3}},
        16,
    ),
    "gpt_oss": (
        [256, 256, 4, 4, 2, -2048, 320],
        {
            "arch": "gpt_oss",
            "bias": True,
            "head_dim": 64,
            "attn_sinks": True,
            "moe": {
                "experts": 4,
                "top_k": 2,
                "shared": 0,
                "expert_dim": 256,
                "shared_dim": 0,
                "norm_topk": True,
                "router_bias": True,
                "expert_bias": True,
                "swiglu_limit": 7.0,
            },
        },
        0,
    ),
    "cohere": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "cohere", "bias": True, "qk_norm": True, "head_dim": 64}, 0),
    "glm4": (
        [256, 768, 4, 4, 2, -2048, 320],
        {"arch": "glm4", "bias": True, "qk_norm": True, "post_norm": True, "head_dim": 64},
        32,
    ),
    "exaone4": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "exaone4", "head_dim": 64}, 0),
    "olmo": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "olmo", "head_dim": 64}, 0),
    "olmo2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "olmo2", "head_dim": 64}, 0),
    "olmoe": (
        [256, 768, 4, 4, 2, -2048, 320],
        {"arch": "olmoe", "head_dim": 64, "moe": {"experts": 4, "top_k": 2, "expert_dim": 128, "norm_topk": False}},
        0,
    ),
    # T3079 / T3137.1.1: 9 dedicated layouts
    "cohere2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "cohere2", "bias": True, "qk_norm": True, "head_dim": 64}, 0),
    "glm4_moe": (
        [256, 768, 4, 4, 2, -2048, 320],
        {"arch": "glm4_moe", "bias": True, "qk_norm": True, "post_norm": True, "head_dim": 64},
        32,
    ),
    "exaone": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "exaone", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "deepseek_v2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "deepseek_v2", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "deepseek_v3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "deepseek_v3", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "llama4_text": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "llama4_text", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "rwkv7": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "rwkv7"}, 0),
    "internlm2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "internlm2", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "internlm3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "internlm3", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    # T3080 / T3137.1.1: 12 dedicated layouts
    "falcon_h1": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "falcon_h1", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "nemotron_h": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "nemotron_h", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "jamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "jamba", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "bamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "bamba", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "granite_moe_hybrid": (
        [256, 768, 4, 4, 2, -2048, 320],
        {"arch": "granite_moe_hybrid", "bias": False, "qk_norm": False, "head_dim": 64},
        0,
    ),
    "moonlight": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "moonlight", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "kimi_vl": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "kimi_vl", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "ernie4_5": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "ernie4_5", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "ernie4_5_moe": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "ernie4_5_moe", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "seed_oss": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "seed_oss", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "hunyuan": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "hunyuan", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "minimax": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "minimax", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    # T3081 / T3137.1.1: 11 dedicated layouts
    "gemma": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "gemma", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "falcon": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "falcon"}, 0),
    "starcoder2": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "starcoder2"}, 0),
    "baichuan": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "baichuan", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "mpt": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "mpt"}, 0),
    "bloom": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "bloom"}, 0),
    "opt": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "opt"}, 0),
    "arcee": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "arcee", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "apertus": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "apertus", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "dbrx": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "dbrx", "bias": True, "qk_norm": True}, 0),
    "arctic": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "arctic", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    # T3137.1.2: 22 dedicated layouts (SSM/recurrent 7, frontier2 8, classic_extra 7)
    "mamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "mamba", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "mamba2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "mamba2", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "falcon_mamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "falcon_mamba", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "zamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "zamba", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "zamba2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "zamba2", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "recurrent_gemma": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "recurrent_gemma", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "rwkv6": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "rwkv6"}, 0),
    "qwen3_next": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "qwen3_next", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "kimi_k2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "kimi_k2", "bias": False, "qk_norm": False, "head_dim": 64}, 32),
    "glm4_5": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "glm4_5", "bias": True, "qk_norm": True, "post_norm": True, "head_dim": 64}, 32),
    "bailing_moe": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "bailing_moe", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "step3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "step3", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "dots1": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "dots1", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "grok": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "grok", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "cohere3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "cohere3", "bias": True, "qk_norm": True, "head_dim": 64}, 0),
    "phi": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "phi"}, 16),
    "phi2": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "phi2"}, 16),
    "plamo2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "plamo2", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "xverse": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "xverse", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
    "persimmon": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "persimmon"}, 16),
    "codegen": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "codegen"}, 16),
    "granite_hybrid": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "granite_hybrid", "bias": False, "qk_norm": False, "head_dim": 64}, 0),
}

ALL_MODEL_TYPES: tuple[str, ...] = tuple(FAMILIES.keys())
LAYOUT_MODEL_TYPES: tuple[str, ...] = tuple(mtype for mtype in FAMILIES if mtype in LAYOUTS)


def _memory_reader(blob: bytes) -> Callable[[int, int], memoryview]:
    view = memoryview(blob)
    return lambda offset, length: view[offset : offset + length]


def _synthetic_config_for_family(model_type: str, family: Family) -> dict[str, Any]:
    cfg: dict[str, Any] = {**BASE_CONFIG, "model_type": model_type}
    if layout_of(family.arch).local:
        cfg["sliding_window"] = 512
        cfg["layer_types"] = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    return cfg


def _synthetic_form_for_family(
    model_type: str,
    family: Family,
) -> tuple[list[int], dict[str, Any], int | tuple[int, ...]]:
    header, base_form, rotary = _ARCH_SPECS.get(family.arch, _ARCH_SPECS["llama"])
    form = dict(base_form)
    if "moe" in family.form and "moe" not in form:
        shared = 0 if model_type == "mixtral" else 1
        form["moe"] = {
            "experts": 4,
            "top_k": 2,
            "shared": shared,
            "expert_dim": 64,
            "shared_dim": 64 if shared else 0,
            "norm_topk": True,
        }
    if "sparse_attn" in family.form:
        form["sparse_attn"] = {
            "index_heads": 4,
            "index_dim": 32,
            "block_size": 4,
            "top_blocks": 4,
            "weights": True,
        }
    if "ngram_ple" in family.form:
        form["ngram_ple"] = {
            "n": 3,
            "buckets": 64,
            "dim": 256,
            "embed_dim": 32,
            "target_layer": 1,
            "layers": [1],
            "conv_kernel": 3,
            "quant": "int8",
            "weights": True,
        }
    return header, form, rotary


def _minimal_gguf_payload(gguf_arch: str, family: Family) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    def key(name: str) -> str:
        return f"{gguf_arch}.{name}"

    metadata: dict[str, Any] = {
        "general.architecture": gguf_arch,
        key("block_count"): 4,
        key("embedding_length"): 64,
        key("attention.head_count"): 8,
        key("attention.head_count_kv"): [0, 0, 2, 2] if gguf_arch == "lfm2" else 2,
        key("feed_forward_length"): 128,
        key("context_length"): 256,
        key("attention.key_length"): 8,
        key("ssm.time_step_rank"): 4,
        key("ssm.group_count"): 2,
        key("ssm.state_size"): 4,
        key("ssm.inner_size"): 16,
        key("ssm.conv_kernel"): 4,
        key("full_attention_interval"): 4,
    }
    names, _, layers = family.gguf_names
    tensors: dict[str, dict[str, Any]] = {
        name: {"type": 0, "shape": [64, 8], "offset": 0} for name in names
    }
    for name in layers:
        parts = ("",) if "." in name else ("", ".weight", ".bias")
        for part in parts:
            tensors[f"blk.0.{name}{part}"] = {"type": 0, "shape": [64, 8], "offset": 0}
    return metadata, tensors


def test_registry_is_non_empty_and_well_typed() -> None:
    assert len(FAMILIES) > 0
    for model_type, family in FAMILIES.items():
        assert isinstance(model_type, str) and model_type.strip() == model_type
        assert isinstance(family, Family)
        assert isinstance(family.title, str) and family.title.strip()
        assert isinstance(family.classifier, str) and family.classifier.strip()


@pytest.mark.parametrize("model_type", ALL_MODEL_TYPES)
def test_synthetic_config_normalization_and_family_resolution(model_type: str) -> None:
    family = FAMILIES[model_type]
    raw_json = json.dumps(_synthetic_config_for_family(model_type, family))
    parsed = load_config_json(raw_json)
    assert family_of(parsed) is family

    normalized = normalize(parsed)
    assert isinstance(normalized, dict)
    assert normalize(normalized) == normalized

    resolved_family = family_of(normalized)
    assert isinstance(resolved_family, Family)

    scale = resolved_family.scale(normalized)
    assert isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0
    assert isinstance(resolved_family.options(normalized), dict)

    if family.renamed:
        inner = {k: v for k, v in _synthetic_config_for_family(model_type, family).items() if k != "model_type"}
        wrapped = load_config_json(json.dumps({"model_type": model_type, "text_config": inner}))
        unwrapped = normalize(wrapped)
        assert isinstance(unwrapped, dict)
        assert normalize(unwrapped) == unwrapped


@pytest.mark.parametrize("model_type", ALL_MODEL_TYPES)
def test_family_arch_resolves_to_valid_layout(model_type: str) -> None:
    family = FAMILIES[model_type]
    assert isinstance(family.arch, str) and family.arch in LAYOUTS
    layout = layout_of(family.arch)
    assert isinstance(layout, Layout)
    assert callable(layout.rows)
    assert isinstance(of_layout(family.arch), Family)


@pytest.mark.parametrize("model_type", LAYOUT_MODEL_TYPES)
def test_model_type_in_engine_layouts_resolves(model_type: str) -> None:
    layout = layout_of(model_type)
    assert isinstance(layout, Layout)
    assert callable(layout.rows)
    assert isinstance(of_layout(model_type), Family)


@pytest.mark.parametrize("model_type", ALL_MODEL_TYPES)
def test_gguf_table_delegate_and_minimal_gguf_smoke(model_type: str) -> None:
    family = FAMILIES[model_type]
    if family.gguf is not None:
        assert family.gguf in GGUF
        assert GGUF[family.gguf] == (model_type, family)
        assert resolve_gguf_arch(family.gguf) == family.gguf
        assert resolve_gguf_arch(family.gguf.upper()) == family.gguf
        assert gguf_delegate_of(model_type) is None

        assert isinstance(family.gguf_names, tuple) and len(family.gguf_names) == 3
        assert callable(family.gguf_config)

        metadata, tensors = _minimal_gguf_payload(family.gguf, family)
        header, gguf_cfg = gguf_model(metadata, tensors, 0)
        assert isinstance(header, dict) and len(header) > 0
        assert isinstance(gguf_cfg, dict) and gguf_cfg.get("model_type") == model_type
    else:
        assert model_type in GGUF_DELEGATES
        target = gguf_delegate_of(model_type)
        assert target is not None and target in FAMILIES
        target_gguf = FAMILIES[target].gguf
        assert target_gguf is not None and target_gguf in GGUF
        assert resolve_gguf_arch(model_type) == target_gguf


def test_gguf_aliases_and_known_architectures_reference_valid_entries() -> None:
    for alias, gguf_key in GGUF_ARCH_ALIASES.items():
        assert gguf_key in GGUF, f"GGUF alias {alias!r} points to missing GGUF key {gguf_key!r}"
        assert resolve_gguf_arch(alias) == gguf_key

    for arch_name, model_type in KNOWN_ARCHITECTURES.items():
        assert model_type in FAMILIES, f"KNOWN_ARCHITECTURES[{arch_name!r}] points to unknown {model_type!r}"


@pytest.mark.parametrize("model_type", ALL_MODEL_TYPES)
def test_minimal_safetensors_header_and_sources_sanity(model_type: str) -> None:
    family = FAMILIES[model_type]
    header, form, rotary = _synthetic_form_for_family(model_type, family)
    rows = tensor_rows(header, form)
    dims = Dims(header, form)
    sources = family.sources(dims, "", rotary)

    wanted = {row.name for row in rows if row.role != TABLE}
    assert wanted <= set(sources), f"{model_type}: missing layout rows {sorted(wanted - set(sources))}"

    st_header: dict[str, dict[str, Any]] = {}
    offset = 0
    for row in rows:
        if row.role == TABLE:
            continue
        name_tpl, transform = sources[row.name]
        assert isinstance(name_tpl, str) and name_tpl
        assert transform is None or isinstance(transform, tuple) or callable(transform)
        tensor_name = name_tpl.format(0) if row.per else name_tpl
        if tensor_name not in st_header:
            st_header[tensor_name] = {"dtype": "F32", "shape": [2, 2], "data_offsets": [offset, offset + 16]}
            offset += 16

    header_bytes = json.dumps(st_header).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * offset)
    st = Safetensors(_memory_reader(blob))
    assert set(st.tensors) == set(st_header)
    assert isinstance(family.prefix(st), str)
    assert isinstance(family.found(st), dict)


def test_error_messages_and_unknown_architecture_warning_health() -> None:
    # Known architecture produces no warning
    assert format_unknown_architecture_warning({"architectures": ["LlamaForCausalLM"]}) is None
    assert format_unknown_architecture_warning({}) is None

    # Close unknown architecture yields actionable suggestion
    close_warning = format_unknown_architecture_warning({"architectures": ["LlamaForCausalLMv2"]})
    assert close_warning is not None
    assert "LlamaForCausalLMv2" in close_warning
    assert "closest supported match" in close_warning

    # Completely unrelated architecture reports no close match
    far_warning = format_unknown_architecture_warning({"architectures": ["XyzzyQuux9999Network"]})
    assert far_warning is not None
    assert "XyzzyQuux9999Network" in far_warning
    assert "no close supported family match found" in far_warning

    # Malformed architectures field reports explicit format issue
    malformed_warning = format_unknown_architecture_warning({"architectures": []})
    assert malformed_warning is not None
    assert "empty list" in malformed_warning

    # Unknown and missing model_type refusals
    with pytest.raises(ValueError, match="This model cannot be converted: it is a completely_unknown_model_xyz"):
        check_config(normalize({**BASE_CONFIG, "model_type": "completely_unknown_model_xyz"}))
    with pytest.raises(ValueError, match="This model cannot be converted: it is a model of unknown type"):
        check_config(normalize(dict(BASE_CONFIG)))

    # Unknown layout_of / of_layout refusals
    with pytest.raises(ValueError, match="There is no architecture called 'nonexistent_layout_xyz'"):
        layout_of("nonexistent_layout_xyz")
    with pytest.raises(ValueError, match="There is no architecture called None"):
        layout_of(None)
    with pytest.raises(ValueError, match="There is no architecture called 'nonexistent_layout_xyz'"):
        of_layout("nonexistent_layout_xyz")

    # Unknown GGUF architecture refusal
    with pytest.raises(ValueError, match="This GGUF holds a nonexistent_gguf_arch_xyz"):
        gguf_model({"general.architecture": "nonexistent_gguf_arch_xyz"}, {}, 0)


@pytest.mark.parametrize(
    ("raw_model_type", "expected_canonical", "expected_after_normalize"),
    [
        ("xlm-roberta", "xlm_roberta", "xlm_roberta"),
        ("XLM-RoBERTa", "xlm_roberta", "xlm_roberta"),
        ("deberta-v2", "deberta_v2", "deberta_v2"),
        ("DeBERTa-v2", "deberta_v2", "deberta_v2"),
        ("deberta-v3", "deberta_v2", "deberta_v2"),
        ("glm", "glm4", "glm4"),
        ("GLM", "glm4", "glm4"),
        ("internvl_chat", "internvl", "qwen2"),
        ("InternVL-Chat", "internvl", "qwen2"),
        ("bge-m3", "bge_m3", "bge_m3"),
        ("nomic-bert", "nomic_bert", "nomic_bert"),
        ("gpt-neox", "gpt_neox", "gpt_neox"),
        ("gpt-oss", "gpt_oss", "gpt_oss"),
    ],
)
def test_model_type_normalization_aliases_and_variants(
    raw_model_type: str,
    expected_canonical: str,
    expected_after_normalize: str,
) -> None:
    assert normalize_model_type(raw_model_type) == expected_canonical
    cfg = {**BASE_CONFIG, "model_type": raw_model_type}
    if expected_canonical == "gpt_neox":
        cfg["num_key_value_heads"] = cfg["num_attention_heads"]
        cfg["rotary_pct"] = 0.25
    elif expected_canonical == "gpt_oss":
        cfg["num_local_experts"] = 4
        cfg["num_experts_per_tok"] = 2
        cfg["sliding_window"] = 512
        cfg["layer_types"] = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    assert family_of(cfg) is FAMILIES[expected_canonical]
    norm = normalize(cfg)
    assert norm["model_type"] == expected_after_normalize
    assert normalize(norm) == norm
    check_config(norm)


def test_model_type_hyphen_and_case_variants_across_all_families() -> None:
    for model_type, family in FAMILIES.items():
        hyphen_upper = model_type.replace("_", "-").upper()
        assert normalize_model_type(hyphen_upper) == model_type
        assert normalize_model_type(f"  {hyphen_upper}  ") == model_type
        assert family_of({"model_type": hyphen_upper}) is family


def test_internvl_chat_unwraps_llm_config() -> None:
    wrapped = {
        "model_type": "internvl_chat",
        "llm_config": {**BASE_CONFIG, "model_type": "Qwen2"},
        "vision_config": {"hidden_size": 1024},
    }
    norm = normalize(wrapped)
    assert norm["model_type"] == "qwen2"
    check_config(norm)


def test_all_dedicated_layouts_are_referenced_by_their_families() -> None:
    t3079_to_t3081 = (
        "cohere2",
        "glm4_moe",
        "exaone",
        "deepseek_v2",
        "deepseek_v3",
        "llama4_text",
        "rwkv7",
        "internlm2",
        "internlm3",
        "falcon_h1",
        "nemotron_h",
        "jamba",
        "bamba",
        "granite_moe_hybrid",
        "moonlight",
        "kimi_vl",
        "ernie4_5",
        "ernie4_5_moe",
        "seed_oss",
        "hunyuan",
        "minimax",
        "gemma",
        "falcon",
        "starcoder2",
        "baichuan",
        "mpt",
        "bloom",
        "opt",
        "arcee",
        "apertus",
        "dbrx",
        "arctic",
    )
    t3137_1_2 = (
        "mamba",
        "mamba2",
        "falcon_mamba",
        "zamba",
        "zamba2",
        "recurrent_gemma",
        "rwkv6",
        "qwen3_next",
        "kimi_k2",
        "glm4_5",
        "bailing_moe",
        "step3",
        "dots1",
        "grok",
        "cohere3",
        "phi",
        "phi2",
        "plamo2",
        "xverse",
        "persimmon",
        "codegen",
        "granite_hybrid",
    )
    assert len(t3079_to_t3081) == 32
    assert len(t3137_1_2) == 22
    for model_type in (*t3079_to_t3081, *t3137_1_2):
        assert FAMILIES[model_type].arch == model_type
        assert model_type in LAYOUTS
