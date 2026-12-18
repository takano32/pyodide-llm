"""Unit tests for Gemma 4 bidirectional attention flag normalization (T3134)."""

from __future__ import annotations

import pytest
from convert.families.gemma4 import (
    bidirectional_attention_span,
    gemma4_config,
    normalize_bidirectional_attention,
)
from llama2_convert import check_config, normalize


def _e2b(**overrides):
    base = {
        "model_type": "gemma4_text",
        "hidden_size": 1536,
        "intermediate_size": 6144,
        "num_hidden_layers": 35,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "global_head_dim": 512,
        "vocab_size": 262144,
        "max_position_embeddings": 131072,
        "sliding_window": 512,
        "num_kv_shared_layers": 20,
        "use_double_wide_mlp": True,
        "hidden_size_per_layer_input": 256,
        "layer_types": ["full_attention" if layer % 5 == 4 else "sliding_attention" for layer in range(35)],
        "rope_parameters": {
            "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, False),
        (False, False),
        ("vision", "vision"),
        (True, "all"),
        ("all", "all"),
    ],
)
def test_normalize_bidirectional_attention_valid(raw, expected):
    assert normalize_bidirectional_attention(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        0,
        1,
        "",
        "full",
        "causal",
        "both",
        "unknown",
        ["vision"],
        {"mode": "vision"},
    ],
)
def test_normalize_bidirectional_attention_invalid_refused(raw):
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        normalize_bidirectional_attention(raw)


@pytest.mark.parametrize(
    ("raw", "expected_mode", "expected_span"),
    [
        (None, False, None),
        (False, False, None),
        ("vision", "vision", {"mode": "vision", "text_backbone": "causal", "image_tokens": True}),
        (True, "all", {"mode": "all", "text_backbone": "causal", "image_tokens": True}),
        ("all", "all", {"mode": "all", "text_backbone": "causal", "image_tokens": True}),
    ],
)
def test_gemma4_config_normalization_and_span_metadata(raw, expected_mode, expected_span):
    cfg = _e2b(use_bidirectional_attention=raw)
    once = gemma4_config(cfg)
    twice = gemma4_config(once)
    assert once["use_bidirectional_attention"] == expected_mode
    assert twice["use_bidirectional_attention"] == expected_mode
    assert bidirectional_attention_span(cfg) == expected_span
    check_config(normalize(cfg))


@pytest.mark.parametrize("raw", [0, 1, "bad_mode", "", ["vision"]])
def test_check_config_rejects_invalid_bidirectional_attention(raw):
    cfg = _e2b(use_bidirectional_attention=raw)
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        check_config(normalize(cfg))


def test_whole_model_preserves_bidirectional_span_metadata():
    whole = {
        "model_type": "gemma4",
        "text_config": _e2b(use_bidirectional_attention=True),
    }
    normalized = normalize(whole)
    check_config(normalized)
    assert normalized["use_bidirectional_attention"] == "all"
    assert bidirectional_attention_span(normalized) == {
        "mode": "all",
        "text_backbone": "causal",
        "image_tokens": True,
    }
