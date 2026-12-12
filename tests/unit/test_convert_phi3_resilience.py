"""Resilience tests for src/python/convert/families/phi3.py (T1524):
boundary values, malformed configs, longrope math edge cases, invalid sources dims, and corrupted layer tensors."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from convert.families.phi3 import (
    PHI3,
    phi3_check,
    phi3_config,
    phi3_longrope,
    phi3_sources,
    phi3_windowed,
    validate_phi3_layer_tensors,
)
from made_up import phi3_model


def _valid_phi3_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "phi3",
        "hidden_act": "silu",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "partial_rotary_factor": 0.75,
        "rotary_pct": 0.75,
        "attention_bias": False,
        "mlp_bias": False,
        "lm_head_bias": False,
    }
    cfg.update(overrides)
    return cfg


def _valid_longrope_config(**overrides: Any) -> dict[str, Any]:
    cfg = _valid_phi3_config(
        max_position_embeddings=64,
        original_max_position_embeddings=16,
        rope_scaling={
            "rope_type": "longrope",
            "short_factor": [1.0, 1.5, 2.0],  # head_dim=8, rotary_pct=0.75 -> rotary_dim=6 -> 3 pairs
            "attention_factor": math.sqrt(1.5),
            "original_max_position_embeddings": 16,
        },
    )
    cfg.update(overrides)
    return cfg


def test_phi3_config_defaults_and_idempotence() -> None:
    assert phi3_config({"hidden_size": 32})["rotary_pct"] == 1.0
    assert phi3_config({"partial_rotary_factor": None})["rotary_pct"] == 1.0
    assert phi3_config({"rotary_pct": None, "partial_rotary_factor": 0.75})["rotary_pct"] == 0.75
    once = phi3_config({"partial_rotary_factor": 0.75})
    assert phi3_config(once) == once


@pytest.mark.parametrize("bad", [None, [], "phi3", 42])
def test_non_mapping_configs_rejected(bad: Any) -> None:
    for fn in (phi3_config, phi3_windowed, phi3_longrope, phi3_check):
        with pytest.raises(ValueError, match="not a mapping"):
            fn(bad)


def test_phi3_windowed_boundary_guards() -> None:
    cut = phi3_windowed({"max_position_embeddings": 4096, "sliding_window": 2047})
    assert cut["max_position_embeddings"] == 2047

    # Bool window/context or non-positive window must not corrupt max_position_embeddings
    assert phi3_windowed({"max_position_embeddings": 4096, "sliding_window": True})["max_position_embeddings"] == 4096
    assert phi3_windowed({"max_position_embeddings": True, "sliding_window": 2047})["max_position_embeddings"] is True
    assert phi3_windowed({"max_position_embeddings": 4096, "sliding_window": 0})["max_position_embeddings"] == 4096
    assert phi3_windowed({"max_position_embeddings": 4096, "sliding_window": -10})["max_position_embeddings"] == 4096


def test_phi3_longrope_guards_against_log_zero_and_bad_factors() -> None:
    # original == 1 with factor > 1 must not raise ZeroDivisionError; leaves attention_factor None for phi3_check
    cfg_orig_one = _valid_phi3_config(
        max_position_embeddings=16,
        original_max_position_embeddings=1,
        rope_scaling={"type": "longrope", "short_factor": [1.0, 1.0, 1.0]},
    )
    out_one = phi3_longrope(cfg_orig_one)
    assert out_one["rope_scaling"]["attention_factor"] is None
    with pytest.raises(ValueError, match="no attention factor"):
        phi3_check(out_one)

    # 0 < original < 1 with factor > 1 must not raise math domain error
    cfg_frac = _valid_phi3_config(
        max_position_embeddings=16,
        original_max_position_embeddings=0.5,
        rope_scaling={"type": "longrope", "short_factor": [1.0, 1.0, 1.0]},
    )
    out_frac = phi3_longrope(cfg_frac)
    assert out_frac["rope_scaling"]["attention_factor"] is None

    # Explicit non-positive / NaN factor must not silently fall back to context / original
    for bad_factor in (0, 0.0, -2.0, float("nan"), float("inf"), False):
        cfg_bad = _valid_phi3_config(
            max_position_embeddings=64,
            original_max_position_embeddings=16,
            rope_scaling={"type": "longrope", "short_factor": [1.0, 1.0, 1.0], "factor": bad_factor},
        )
        out_bad = phi3_longrope(cfg_bad)
        assert out_bad["rope_scaling"]["attention_factor"] is None

    # factor <= 1 yields attention_factor == 1.0
    cfg_le1 = _valid_phi3_config(
        max_position_embeddings=16,
        original_max_position_embeddings=16,
        rope_scaling={"type": "longrope", "short_factor": [1.0, 1.0, 1.0]},
    )
    out_le1 = phi3_longrope(cfg_le1)
    assert out_le1["rope_scaling"]["attention_factor"] == 1.0
    phi3_check(out_le1)

    # rope_parameters stays synchronized and idempotent
    cfg_rp = _valid_phi3_config(
        max_position_embeddings=64,
        original_max_position_embeddings=16,
        rope_scaling={"type": "longrope", "short_factor": [1.0, 1.0, 1.0]},
        rope_parameters={"rope_type": "longrope", "rope_theta": 10000.0},
    )
    first = phi3_longrope(cfg_rp)
    assert first["rope_parameters"]["attention_factor"] == math.sqrt(1 + math.log(4) / math.log(16))
    assert phi3_longrope(first) == first


@pytest.mark.parametrize(
    ("overrides", "expected_msg"),
    [
        ({"hidden_act": "gelu"}, "activation"),
        ({"attention_bias": True}, "biases"),
        ({"mlp_bias": True}, "biases"),
        ({"lm_head_bias": True}, "biases"),
        ({"sliding_window": 0}, "sliding_window"),
        ({"sliding_window": -1}, "sliding_window"),
        ({"sliding_window": True}, "sliding_window"),
        ({"sliding_window": 12.5}, "sliding_window"),
        ({"rotary_pct": 0.0}, "partial_rotary_factor"),
        ({"rotary_pct": -0.25}, "partial_rotary_factor"),
        ({"rotary_pct": 1.25}, "partial_rotary_factor"),
        ({"rotary_pct": float("nan")}, "partial_rotary_factor"),
        ({"rotary_pct": float("inf")}, "partial_rotary_factor"),
        ({"rotary_pct": True}, "partial_rotary_factor"),
        ({"rope_scaling": ["longrope"]}, "rope_scaling is not a mapping"),
    ],
)
def test_phi3_check_rejects_malformed_fields(overrides: dict[str, Any], expected_msg: str) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        phi3_check(_valid_phi3_config(**overrides))


@pytest.mark.parametrize(
    ("scaling_patch", "expected_msg"),
    [
        ({"short_factor": [1.0, 1.0]}, "short factor for every pair"),
        ({"short_factor": [1.0, 0.0, 1.0]}, "short factor for every pair"),
        ({"short_factor": [1.0, float("nan"), 1.0]}, "short factor for every pair"),
        ({"short_factor": [1.0, True, 1.0]}, "short factor for every pair"),
        ({"short_factor": "bad"}, "short factor for every pair"),
        ({"attention_factor": 0.0}, "no attention factor"),
        ({"attention_factor": -1.0}, "no attention factor"),
        ({"attention_factor": float("nan")}, "no attention factor"),
        ({"attention_factor": None}, "no attention factor"),
        ({"original_max_position_embeddings": 0}, "no original context"),
        ({"original_max_position_embeddings": None}, "no original context"),
    ],
)
def test_phi3_check_rejects_malformed_longrope(scaling_patch: dict[str, Any], expected_msg: str) -> None:
    cfg = _valid_longrope_config()
    cfg["rope_scaling"] = {**cfg["rope_scaling"], **scaling_patch}
    with pytest.raises(ValueError, match=expected_msg):
        phi3_check(cfg)


def test_phi3_check_rejects_longrope_with_invalid_rotary_dims() -> None:
    cfg_zero_pairs = _valid_longrope_config(hidden_size=16, num_attention_heads=4, rotary_pct=0.25)
    with pytest.raises(ValueError, match="no rotary pairs"):
        phi3_check(cfg_zero_pairs)

    cfg_missing_dims = {
        "hidden_act": "silu",
        "rope_scaling": {"rope_type": "longrope", "short_factor": [1.0], "attention_factor": 1.0, "original_max_position_embeddings": 16},
    }
    with pytest.raises(ValueError, match="rotary dimensions are invalid"):
        phi3_check(cfg_missing_dims)


def test_phi3_sources_guards_and_layout() -> None:
    dims = SimpleNamespace(q_dim=32, kv_dim=16, hidden_dim=64, n_heads=4, n_kv_heads=2)
    sources = phi3_sources(dims, "", 6)
    assert sources["wq"] == (
        "model.layers.{}.self_attn.qkv_proj.weight",
        (("rows", 0, 32, 64), ("heads", 1, 0, 4, 6)),
    )
    assert sources["wk"] == (
        "model.layers.{}.self_attn.qkv_proj.weight",
        (("rows", 32, 48, 64), ("heads", 1, 0, 2, 6)),
    )
    assert sources["wv"] == ("model.layers.{}.self_attn.qkv_proj.weight", ("rows", 48, 64, 64))
    assert sources["w1"] == ("model.layers.{}.mlp.gate_up_proj.weight", ("rows", 0, 64, 128))
    assert sources["w3"] == ("model.layers.{}.mlp.gate_up_proj.weight", ("rows", 64, 128, 128))

    with pytest.raises(TypeError, match="prefix must be a str"):
        phi3_sources(dims, None, 6)  # type: ignore[arg-type]
    for bad_rotary in (-2, 3, True, "6"):
        with pytest.raises(ValueError, match="non-negative even integer"):
            phi3_sources(dims, "", bad_rotary)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot exceed head_dim"):
        phi3_sources(dims, "", 10)
    with pytest.raises(TypeError, match="must define kv_dim"):
        phi3_sources(SimpleNamespace(q_dim=32, hidden_dim=64, n_heads=4, n_kv_heads=2), "", 6)
    with pytest.raises(ValueError, match="positive integer"):
        phi3_sources(SimpleNamespace(q_dim=0, kv_dim=16, hidden_dim=64, n_heads=4, n_kv_heads=2), "", 0)
    with pytest.raises(ValueError, match="divisible by head counts"):
        phi3_sources(SimpleNamespace(q_dim=30, kv_dim=16, hidden_dim=64, n_heads=4, n_kv_heads=2), "", 4)


def test_validate_phi3_layer_tensors_accepts_valid_and_rejects_corruptions() -> None:
    tensors, config = phi3_model(layers=2)
    dim = config["hidden_size"]
    head_dim = dim // config["num_attention_heads"]
    q_dim = config["num_attention_heads"] * head_dim
    kv_dim = config["num_key_value_heads"] * head_dim
    hidden_dim = config["intermediate_size"]

    for layer in range(config["num_hidden_layers"]):
        validate_phi3_layer_tensors(tensors, layer, dim=dim, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)

    with pytest.raises(TypeError, match="must be a mapping"):
        validate_phi3_layer_tensors(None, 0, dim=dim, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        validate_phi3_layer_tensors(tensors, -1, dim=dim, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)
    with pytest.raises(ValueError, match="positive integer"):
        validate_phi3_layer_tensors(tensors, 0, dim=0, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)

    # Missing fused tensor
    missing_qkv = {k: v for k, v in tensors.items() if k != "model.layers.0.self_attn.qkv_proj.weight"}
    with pytest.raises(ValueError, match="Missing Phi-3 layer tensor"):
        validate_phi3_layer_tensors(missing_qkv, 0, dim=dim, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)

    # Wrong shape on fused gate_up_proj
    bad_shape = {**tensors, "model.layers.1.mlp.gate_up_proj.weight": np.zeros((hidden_dim, dim), dtype=np.float32)}
    with pytest.raises(ValueError, match="has shape"):
        validate_phi3_layer_tensors(bad_shape, 1, dim=dim, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)

    # Non-numeric dtype
    bad_dtype = {**tensors, "model.layers.0.input_layernorm.weight": np.ones((dim,), dtype=np.bool_)}
    with pytest.raises(ValueError, match="must be numeric"):
        validate_phi3_layer_tensors(bad_dtype, 0, dim=dim, q_dim=q_dim, kv_dim=kv_dim, hidden_dim=hidden_dim)

    # Non-finite values
    nan_qkv = tensors["model.layers.0.self_attn.qkv_proj.weight"].copy()
    nan_qkv[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_phi3_layer_tensors(
            {**tensors, "model.layers.0.self_attn.qkv_proj.weight": nan_qkv},
            0,
            dim=dim,
            q_dim=q_dim,
            kv_dim=kv_dim,
            hidden_dim=hidden_dim,
        )


def test_phi3_family_metadata_backward_compatibility() -> None:
    assert PHI3.title == "Phi-3"
    assert PHI3.arch == "phi3"
    assert PHI3.scaled is True
    assert PHI3.scalings == ("longrope",)
    assert PHI3.before is phi3_config
    assert PHI3.after is phi3_windowed
