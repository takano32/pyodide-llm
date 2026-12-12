"""Unit tests for T1519: convert.families.lfm3 strict typing, boundary guards, and malformed-input resilience."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from convert.families.lfm3 import (
    LFM3,
    LOCAL_THETA,
    PART,
    THETA,
    lfm3_check,
    lfm3_config,
    lfm3_convolution,
    lfm3_options,
    lfm3_rotary,
    lfm3_sources,
    lfm3_table,
)


def _valid_lfm3_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "lfm3",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 1024,
        "max_position_embeddings": 512,
        "layer_types": ["conv", "sliding_attention", "conv", "full_attention"],
        "conv_L_cache": 3,
        "sliding_window": 128,
        "use_sandwich_norm": True,
        "conv_bias": False,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_theta": 10_000.0, "partial_rotary_factor": 1.0},
        },
        "norm_eps": 1e-6,
    }
    cfg.update(overrides)
    return cfg


def test_lfm3_config_normalizes_and_guards_malformed_inputs() -> None:
    cfg = _valid_lfm3_config()
    normed = lfm3_config(cfg)
    assert normed["rope_theta"] == 1_000_000.0
    assert normed["rope_proportion"] == 0.5
    assert normed["rope_local_base_freq"] == 10_000.0
    assert normed["local_rotary_pct"] == 1.0
    assert normed["rms_norm_eps"] == 1e-6
    assert normed["tie_word_embeddings"] is True

    # Non-mapping rope_parameters entries fall back cleanly without AttributeError
    malformed_rope = _valid_lfm3_config(
        rope_parameters={"full_attention": "corrupt", "sliding_attention": 123}
    )
    recovered = lfm3_config(malformed_rope)
    assert recovered["rope_theta"] == THETA
    assert recovered["rope_proportion"] == PART
    assert recovered["rope_local_base_freq"] == LOCAL_THETA
    assert recovered["local_rotary_pct"] == PART

    for bad in (None, "not-a-dict", [], 42):
        with pytest.raises(ValueError, match="not a mapping"):
            lfm3_config(bad)  # type: ignore[arg-type]


def test_lfm3_convolution_guards_malformed_layer_types_and_taps() -> None:
    assert lfm3_convolution(_valid_lfm3_config()) == {"layers": "caca", "taps": 3}

    # Unhashable layer_types entries, bool num_hidden_layers, empty/mismatched lists, bad taps
    bad_configs = [
        _valid_lfm3_config(layer_types=[{"bad": 1}, "conv", "conv", "full_attention"]),
        _valid_lfm3_config(layer_types=["conv", "unknown", "conv", "full_attention"]),
        _valid_lfm3_config(layer_types=["conv"], num_hidden_layers=True),
        _valid_lfm3_config(layer_types=[], num_hidden_layers=0),
        _valid_lfm3_config(layer_types="caca"),
        _valid_lfm3_config(conv_L_cache=1),
        _valid_lfm3_config(conv_L_cache=True),
        _valid_lfm3_config(conv_L_cache="7"),
    ]
    for cfg in bad_configs:
        with pytest.raises(ValueError):
            lfm3_convolution(cfg)

    with pytest.raises(ValueError, match="not a mapping"):
        lfm3_convolution(None)  # type: ignore[arg-type]


def test_lfm3_rotary_and_options_boundary_guards() -> None:
    normed = lfm3_config(_valid_lfm3_config())
    assert lfm3_rotary(normed) == 16
    opts = lfm3_options(normed)
    assert opts["rotary"] == 16
    assert opts["local"]["layers"] == [1]

    for bad_prop in (0, -0.5, 1.5, float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(ValueError, match="rope_proportion"):
            lfm3_rotary({**normed, "rope_proportion": bad_prop})

    for bad_head_dim in (0, -16, 15, True):
        with pytest.raises(ValueError, match="head_dim"):
            lfm3_rotary({**normed, "head_dim": bad_head_dim})


def test_lfm3_check_rejects_boolean_and_non_finite_rope_parameters() -> None:
    normed = lfm3_config(_valid_lfm3_config())
    lfm3_check(normed)  # valid passes

    # Booleans and non-finite numbers must be refused instead of coercing (e.g. True == 1.0)
    bad_cases = [
        {**normed, "rope_theta": float("inf")},
        {**normed, "rope_theta": float("nan")},
        {**normed, "rope_theta": True},
        {**normed, "rope_proportion": True},
        {**normed, "rope_proportion": float("inf")},
        {**normed, "rope_proportion": 0.01},  # rotary < 2 for head_dim=32
        {**normed, "rope_local_base_freq": float("inf")},
        {**normed, "local_rotary_pct": True},
        {**normed, "local_rotary_pct": 0.5},
        {**normed, "sliding_window": True},
        {**normed, "sliding_window": 0},
        {**normed, "conv_bias": True},
        {**normed, "use_sandwich_norm": False},
    ]
    for cfg in bad_cases:
        with pytest.raises(ValueError):
            lfm3_check(cfg)


def test_lfm3_sources_validates_head_dims() -> None:
    dims = SimpleNamespace(n_heads=8, n_kv_heads=4)
    sources = lfm3_sources(dims, "", 16)
    assert sources["wq"] == ("model.layers.{}.self_attn.q_proj.weight", ("permute", 8))
    assert sources["wk"] == ("model.layers.{}.self_attn.k_proj.weight", ("permute", 4))
    assert sources["conv"] == ("model.layers.{}.conv.conv.weight", ("taps",))

    for bad_dims in (
        SimpleNamespace(n_heads=0, n_kv_heads=4),
        SimpleNamespace(n_heads=8, n_kv_heads=-1),
        SimpleNamespace(n_heads=True, n_kv_heads=4),
        SimpleNamespace(n_heads=8),
    ):
        with pytest.raises(ValueError, match="n_heads"):
            lfm3_sources(bad_dims, "", 16)  # type: ignore[arg-type]


def test_lfm3_table_validates_header_which_and_theta() -> None:
    normed = lfm3_config(_valid_lfm3_config())
    header = [128, 256, 4, 4, 2, -1024, 16]

    cos_tbl = lfm3_table(normed, header, 0)
    sin_tbl = lfm3_table(normed, header, 1)
    assert cos_tbl.shape == (16, 16)
    assert sin_tbl.shape == (16, 16)
    assert np.all(np.isfinite(cos_tbl))
    assert np.all(np.isfinite(sin_tbl))
    # Unrotated half (cols 8..15) stays zero for partial_rotary_factor=0.5
    assert np.all(cos_tbl[:, 8:] == 0.0)
    assert np.all(sin_tbl[:, 8:] == 0.0)
    assert LFM3.arch == "lfm3"

    for bad_which in (-1, 2, True, False, "0"):
        with pytest.raises(ValueError, match="which"):
            lfm3_table(normed, header, bad_which)  # type: ignore[arg-type]

    for bad_header in ("1234567", [1, 2, 3], [128, 256, 4, 4, 2, -1024, 0], [128, 256, 4, 4, 2, -1024, True]):
        with pytest.raises(ValueError, match="header"):
            lfm3_table(normed, bad_header, 0)  # type: ignore[arg-type]

    for bad_theta in (None, 0, -10.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="rope_theta"):
            lfm3_table({**normed, "rope_theta": bad_theta}, header, 0)
