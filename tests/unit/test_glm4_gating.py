"""Unit tests for GLM-4 MoE `expert_gating_func` normalization and diagnostics (T3128)."""

from __future__ import annotations

from typing import Any

import pytest
from convert.families.glm4 import (
    _parse_gating_func,
    glm4_moe_from_config,
    glm4_moe_gguf_config,
)


def _base_moe_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "glm4_moe",
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 1024,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "shared_expert_intermediate_size": 64,
    }
    cfg.update(overrides)
    return cfg


def _make_gguf_reader(overrides: dict[str, Any]) -> Any:
    meta: dict[str, Any] = {
        "block_count": 2,
        "context_length": 512,
        "embedding_length": 128,
        "feed_forward_length": 256,
        "expert_feed_forward_length": 64,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_shared_count": 1,
        "expert_shared_feed_forward_length": 64,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 32,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "rope.freq_base": 10000.0,
        "rope.dimension_count": 16,
    }
    meta.update(overrides)

    def key(name: str, default: Any = None) -> Any:
        return meta.get(name, default)

    return key


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "sigmoid"),
        (1, "softmax"),
        (2, "sigmoid"),
        ("1", "softmax"),
        ("2", "sigmoid"),
        ("  1  ", "softmax"),
        ("  2\t", "sigmoid"),
        ("+1", "softmax"),
        ("+2", "sigmoid"),
    ],
)
def test_parse_gating_func_numeric_and_default(raw: Any, expected: str) -> None:
    assert _parse_gating_func(raw) == expected


def test_parse_gating_func_custom_default() -> None:
    assert _parse_gating_func(None, default="softmax") == "softmax"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("softmax", "softmax"),
        ("SOFTMAX", "softmax"),
        ("  SoftMax  ", "softmax"),
        ("sigmoid", "sigmoid"),
        ("SIGMOID", "sigmoid"),
        ("\tSigMoid\n", "sigmoid"),
        ("LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX", "softmax"),
        ("llama_expert_gating_func_type_sigmoid", "sigmoid"),
        ("llama-expert-gating-func-type-softmax", "softmax"),
        ("Llama-Expert-Gating-Func-Type-Sigmoid", "sigmoid"),
        ("gating_func_type_softmax", "softmax"),
        ("GATING_FUNC_TYPE_SIGMOID", "sigmoid"),
        ("gating-func-type-softmax", "softmax"),
    ],
)
def test_parse_gating_func_string_aliases_and_case_normalization(raw: str, expected: str) -> None:
    assert _parse_gating_func(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected_fragment"),
    [
        (0, "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE"),
        ("0", "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE"),
        ("none", "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE"),
        ("LLAMA_EXPERT_GATING_FUNC_TYPE_NONE", "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE"),
        ("gating-func-type-none", "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE"),
        (3, "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"),
        ("3", "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"),
        ("softmax_weight", "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"),
        ("SOFTMAX-WEIGHT", "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"),
        ("LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT", "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"),
        ("gating_func_type_softmax_weight", "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"),
    ],
)
def test_parse_gating_func_rejects_known_unsupported_llama_cpp_codes(
    raw: Any,
    expected_fragment: str,
) -> None:
    with pytest.raises(ValueError, match=expected_fragment) as exc_info:
        _parse_gating_func(raw)
    message = str(exc_info.value)
    assert "expert_gating_func" in message
    assert "softmax" in message
    assert "sigmoid" in message


@pytest.mark.parametrize(
    "raw",
    [
        -1,
        4,
        99,
        "-1",
        "99",
        "",
        "   ",
        "relu",
        "sigmoid_sqrt",
        True,
        False,
        1.5,
        [],
        {},
    ],
)
def test_parse_gating_func_rejects_invalid_values(raw: Any) -> None:
    with pytest.raises(ValueError, match=r"not supported"):
        _parse_gating_func(raw)


def test_glm4_moe_gguf_config_normalizes_gating_aliases() -> None:
    cfg_softmax = glm4_moe_gguf_config(
        _make_gguf_reader({"expert_gating_func": "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX"}),
        {},
    )
    assert cfg_softmax["router_type"] == "softmax"

    cfg_sigmoid = glm4_moe_gguf_config(_make_gguf_reader({"expert_gating_func": 2}), {})
    assert cfg_sigmoid["router_type"] == "sigmoid"

    with pytest.raises(ValueError, match="LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT"):
        glm4_moe_gguf_config(_make_gguf_reader({"expert_gating_func": 3}), {})


def test_glm4_moe_from_config_normalizes_router_and_scoring_func() -> None:
    form = glm4_moe_from_config(_base_moe_config(scoring_func="SOFTMAX"))
    assert form["router"] == "softmax"

    form_alias = glm4_moe_from_config(_base_moe_config(router_type="gating-func-type-sigmoid"))
    assert form_alias["router"] == "sigmoid"

    with pytest.raises(ValueError, match="LLAMA_EXPERT_GATING_FUNC_TYPE_NONE"):
        glm4_moe_from_config(_base_moe_config(router_type=0))
