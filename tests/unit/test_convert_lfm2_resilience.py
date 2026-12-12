"""Unit tests for T1518: convert/families/lfm2.py strict types, boundary guards, and malformed-input resilience."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.families.lfm2 import (
    convolution,
    lfm2_agrees,
    lfm2_check,
    lfm2_config,
    lfm2_gguf_config,
    lfm2_gguf_marks,
    lfm2_sources,
)


def _valid_raw_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "lfm2",
        "hidden_size": 128,
        "block_ff_dim": 384,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 256,
        "max_position_embeddings": 128,
        "full_attn_idxs": [1, 3],
        "conv_L_cache": 3,
        "norm_eps": 1e-5,
    }
    cfg.update(overrides)
    return cfg


def _make_gguf_key(meta: dict[str, Any]) -> Any:
    def _key(name: str, default: Any = None) -> Any:
        return meta.get(name, default)

    return _key


def _valid_gguf_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "embedding_length": 128,
        "feed_forward_length": 256,
        "block_count": 4,
        "attention.head_count": 4,
        "attention.head_count_kv": [0, 2, 0, 2],
        "context_length": 128,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "rope.freq_base": 1000000.0,
        "shortconv.l_cache": 3,
    }
    meta.update(overrides)
    return meta


def test_lfm2_config_normalization_and_idempotence() -> None:
    raw = _valid_raw_config(block_ff_dim=6656, rope_parameters={"rope_theta": 500000.0}, tie_embedding=False)
    norm = lfm2_config(raw)
    assert norm["intermediate_size"] == 4608
    assert norm["layer_types"] == ["conv", "full_attention", "conv", "full_attention"]
    assert norm["rope_theta"] == 500000.0
    assert norm["tie_word_embeddings"] is False
    assert norm["block_auto_adjust_ff_dim"] is False
    # Idempotence: applying lfm2_config twice returns the same config
    assert lfm2_config(norm) == norm


@pytest.mark.parametrize("bad_cfg", [None, [], "invalid", 123])
def test_lfm2_functions_reject_non_mapping_config(bad_cfg: Any) -> None:
    with pytest.raises(TypeError, match="mapping"):
        lfm2_config(bad_cfg)
    with pytest.raises(TypeError, match="mapping"):
        convolution(bad_cfg)
    with pytest.raises(TypeError, match="mapping"):
        lfm2_check(bad_cfg)
    with pytest.raises(TypeError, match="mapping"):
        lfm2_gguf_marks(bad_cfg)
    with pytest.raises(TypeError, match="mapping"):
        lfm2_agrees(bad_cfg, _valid_raw_config())
    with pytest.raises(TypeError, match="mapping"):
        lfm2_agrees(_valid_raw_config(), bad_cfg)


@pytest.mark.parametrize(
    "overrides,pattern",
    [
        ({"num_hidden_layers": -1}, "num_hidden_layers"),
        ({"full_attn_idxs": 1}, "full_attn_idxs"),
        ({"full_attn_idxs": "01"}, "full_attn_idxs"),
        ({"full_attn_idxs": [True, 1]}, "full_attn_idxs"),
        ({"full_attn_idxs": [-1, 1]}, "out of range"),
        ({"full_attn_idxs": [1, 4]}, "out of range"),
        ({"block_ff_dim": 0}, "FFN dimension"),
        ({"block_ff_dim": -64}, "FFN dimension"),
        ({"block_ffn_dim_multiplier": 0.0}, "block_ffn_dim_multiplier"),
        ({"block_ffn_dim_multiplier": -1.0}, "block_ffn_dim_multiplier"),
        ({"block_ffn_dim_multiplier": float("nan")}, "block_ffn_dim_multiplier"),
        ({"block_ffn_dim_multiplier": float("inf")}, "block_ffn_dim_multiplier"),
        ({"block_ffn_dim_multiplier": True}, "block_ffn_dim_multiplier"),
        ({"block_ffn_dim_multiplier": "1.5"}, "block_ffn_dim_multiplier"),
        ({"block_multiple_of": 0}, "block_multiple_of"),
        ({"block_multiple_of": -16}, "block_multiple_of"),
        ({"block_multiple_of": True}, "block_multiple_of"),
        ({"block_multiple_of": None}, "block_multiple_of"),
    ],
)
def test_lfm2_config_rejects_malformed_parameters(overrides: dict[str, Any], pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        lfm2_config(_valid_raw_config(**overrides))


def test_convolution_boundaries_and_malformed_inputs() -> None:
    norm = lfm2_config(_valid_raw_config(conv_L_cache=2))
    assert convolution(norm) == {"layers": "caca", "taps": 2}

    # Unhashable layer_types item should raise ValueError (not TypeError)
    with pytest.raises(ValueError, match="convolution layers and attention layers"):
        convolution({**norm, "layer_types": ["conv", {"bad": 1}, "conv", "full_attention"]})

    # Boolean num_hidden_layers rejected even when length matches int(True) == 1
    with pytest.raises(ValueError, match="convolution layers and attention layers"):
        convolution({"num_hidden_layers": True, "layer_types": ["conv"]})

    # Unknown layer kind and mismatched length rejected
    with pytest.raises(ValueError, match="convolution layers and attention layers"):
        convolution({**norm, "layer_types": ["conv", "linear", "conv", "full_attention"]})
    with pytest.raises(ValueError, match="convolution layers and attention layers"):
        convolution({**norm, "layer_types": ["conv", "full_attention"]})

    # Invalid conv_L_cache boundary values
    for bad_taps in (1, 0, -3, True, 2.5, "3"):
        with pytest.raises(ValueError, match="conv_L_cache"):
            convolution({**norm, "conv_L_cache": bad_taps})


def test_lfm2_check_enforces_conv_bias_and_minimum_layer_counts() -> None:
    norm = lfm2_config(_valid_raw_config())
    lfm2_check(norm)

    with pytest.raises(ValueError, match="biases"):
        lfm2_check({**norm, "conv_bias": True})

    with pytest.raises(ValueError, match="fewer than two"):
        lfm2_check({**norm, "layer_types": ["conv", "full_attention", "full_attention", "full_attention"]})

    with pytest.raises(ValueError, match="fewer than two"):
        lfm2_check({**norm, "layer_types": ["conv", "conv", "conv", "full_attention"]})


def test_lfm2_sources_valid_and_invalid_dims() -> None:
    sources = lfm2_sources(SimpleNamespace(n_heads=8, n_kv_heads=2), "model.", None)
    assert sources["wq"] == ("model.layers.{}.self_attn.q_proj.weight", ("permute", 8))
    assert sources["wk"] == ("model.layers.{}.self_attn.k_proj.weight", ("permute", 2))
    assert sources["conv"] == ("model.layers.{}.conv.conv.weight", ("taps",))

    for bad_dims in (
        SimpleNamespace(n_heads=0, n_kv_heads=2),
        SimpleNamespace(n_heads=True, n_kv_heads=2),
        SimpleNamespace(n_heads=8, n_kv_heads=-2),
        SimpleNamespace(n_heads=8, n_kv_heads=False),
        SimpleNamespace(n_heads=8),
    ):
        with pytest.raises(ValueError, match="Invalid n_"):
            lfm2_sources(bad_dims, "model.", None)  # type: ignore[arg-type]


def test_lfm2_gguf_config_valid_and_corrupted_metadata() -> None:
    tensors = {"token_embd.weight": SimpleNamespace(shape=(256, 128))}
    cfg = lfm2_gguf_config(_make_gguf_key(_valid_gguf_meta()), tensors)
    assert cfg["num_key_value_heads"] == 2
    assert cfg["layer_types"] == ["conv", "full_attention", "conv", "full_attention"]
    assert cfg["conv_L_cache"] == 3
    assert cfg["rope_theta"] == 1000000.0

    # Non-callable key accessor
    with pytest.raises(TypeError, match="callable"):
        lfm2_gguf_config("not-callable", tensors)  # type: ignore[arg-type]

    # Corrupted attention.head_count_kv variants
    for bad_meta in (
        _valid_gguf_meta(**{"attention.head_count_kv": [0, 2]}),  # length != block_count
        _valid_gguf_meta(**{"attention.head_count_kv": [0, -2, 0, -2]}),  # negative kv heads
        _valid_gguf_meta(**{"attention.head_count_kv": [False, True, False, True]}),  # bools
        _valid_gguf_meta(**{"attention.head_count_kv": [0, {"x": 1}, 0, 2]}),  # unhashable
        _valid_gguf_meta(**{"attention.head_count_kv": [0, 0, 0, 0]}),  # no attention layers
        _valid_gguf_meta(**{"attention.head_count_kv": [0, 2, 0, 4]}),  # heterogeneous kv heads
    ):
        with pytest.raises(ValueError):
            lfm2_gguf_config(_make_gguf_key(bad_meta), tensors)

    # Corrupted rope.freq_base variants
    for bad_theta in (0.0, -1000.0, float("nan"), float("inf"), True, "1e6"):
        with pytest.raises(ValueError, match="rope.freq_base"):
            lfm2_gguf_config(_make_gguf_key(_valid_gguf_meta(**{"rope.freq_base": bad_theta})), tensors)

    # Corrupted shortconv.l_cache variants
    for bad_cache in (1, 0, -2, True, "3"):
        with pytest.raises(ValueError, match="shortconv.l_cache"):
            lfm2_gguf_config(_make_gguf_key(_valid_gguf_meta(**{"shortconv.l_cache": bad_cache})), tensors)


def test_lfm2_gguf_marks_and_agrees() -> None:
    norm = lfm2_config(_valid_raw_config())
    assert lfm2_gguf_marks(norm) == {"shortconv.conv.weight": {"axis": 1}}
    agreements = lfm2_agrees(norm, norm)
    assert agreements == [
        ("convolution layers", {"layers": "caca", "taps": 3}, {"layers": "caca", "taps": 3}),
        ("size of the FFN", norm["intermediate_size"], norm["intermediate_size"]),
    ]
