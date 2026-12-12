"""Resilience tests for src/python/convert/families/bitnet.py (T1510):
boundary values, malformed configs, corrupted ternary weights/scales, invalid shapes, and missing tensors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from convert.families.bitnet import (
    BITNET,
    LAYER_NORMS,
    PACKED,
    bitnet_check,
    bitnet_kinds,
    bitnet_sources,
    unpack_ternary_weights,
    validate_bitnet_layer_tensors,
    validate_packed_weights,
    validate_weight_scale,
)
from convert.plan import planes_of
from made_up import bitnet_model, bitnet_pack


def _valid_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "bitnet",
        "hidden_act": "relu2",
        "attention_bias": False,
        "mlp_bias": False,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "quantization_config": {
            "quant_method": "bitnet",
            "linear_class": "autobitlinear",
            "quantization_mode": "offline",
            "use_rms_norm": False,
        },
    }
    cfg.update(overrides)
    return cfg


def test_bitnet_check_accepts_minimal_and_valid_configs() -> None:
    bitnet_check(_valid_config())
    bitnet_check(_valid_config(head_dim=None))
    bitnet_check(
        {
            "hidden_act": "relu2",
            "quantization_config": {
                "quant_method": "bitnet",
                "linear_class": "autobitlinear",
                "quantization_mode": "offline",
            },
        }
    )


@pytest.mark.parametrize("bad_config", [None, [], "bitnet", 123])
def test_bitnet_check_rejects_non_mapping_config(bad_config: Any) -> None:
    with pytest.raises(ValueError, match="not a mapping"):
        bitnet_check(bad_config)


@pytest.mark.parametrize(
    ("overrides", "expected_msg"),
    [
        ({"hidden_act": "silu"}, "its activation is silu, not relu2"),
        ({"hidden_act": None}, "its activation is None, not relu2"),
        ({"attention_bias": True}, "its layers have biases"),
        ({"mlp_bias": True}, "its layers have biases"),
        (
            {
                "quantization_config": {
                    "quant_method": "bitnet",
                    "linear_class": "autobitlinear",
                    "quantization_mode": "online",
                }
            },
            "This is the 16-bit copy of BitNet; this page reads the ternary one (microsoft/bitnet-b1.58-2B-4T).",
        ),
        (
            {
                "quantization_config": {
                    "quant_method": "bitnet",
                    "linear_class": "bitlinear",
                    "quantization_mode": "offline",
                }
            },
            "not the ternary ones",
        ),
        (
            {
                "quantization_config": {
                    "quant_method": "bitnet",
                    "linear_class": "autobitlinear",
                    "use_rms_norm": True,
                }
            },
            "not the ternary ones",
        ),
        ({"quantization_config": None}, "not the ternary ones"),
        ({"quantization_config": ["bitnet"]}, "not the ternary ones"),
    ],
)
def test_bitnet_check_refuses_unsupported_variants(overrides: dict[str, Any], expected_msg: str) -> None:
    with pytest.raises(ValueError, match=expected_msg.replace("(", r"\(").replace(")", r"\)")):
        bitnet_check(_valid_config(**overrides))


@pytest.mark.parametrize(
    ("overrides", "expected_msg"),
    [
        ({"hidden_size": 0}, "hidden_size"),
        ({"hidden_size": -16}, "hidden_size"),
        ({"hidden_size": True}, "hidden_size"),
        ({"hidden_size": 30}, "divisible by 4"),
        ({"intermediate_size": 0}, "intermediate_size"),
        ({"intermediate_size": 14}, "divisible by 4"),
        ({"num_hidden_layers": 0}, "num_hidden_layers"),
        ({"num_hidden_layers": False}, "num_hidden_layers"),
        ({"num_attention_heads": 0}, "num_attention_heads"),
        ({"num_key_value_heads": 0}, "num_key_value_heads"),
        ({"num_attention_heads": 4, "num_key_value_heads": 3}, "divisible by num_key_value_heads"),
        ({"num_attention_heads": 2, "num_key_value_heads": 4}, "divisible by num_key_value_heads"),
        ({"head_dim": 0}, "head_dim"),
        ({"head_dim": True}, "head_dim"),
        ({"hidden_size": 36, "num_attention_heads": 8, "head_dim": None}, "divisible by num_attention_heads"),
        ({"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 2}, "key/value projection rows"),
        ({"num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 2}, "query projection rows"),
    ],
)
def test_bitnet_check_rejects_malformed_or_unaligned_dimensions(overrides: dict[str, Any], expected_msg: str) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        bitnet_check(_valid_config(**overrides))


def test_bitnet_sources_guards_and_transforms() -> None:
    dims = SimpleNamespace(n_heads=4, n_kv_heads=2)
    sources = bitnet_sources(dims, "", 0)
    for absent in ("bq", "bk", "bv", "q_norm", "k_norm"):
        assert absent not in sources
    assert sources["rms_att_sub_weight"] == ("model.layers.{}.self_attn.attn_sub_norm.weight", None)
    assert sources["rms_ffn_sub_weight"] == ("model.layers.{}.mlp.ffn_sub_norm.weight", None)

    wq_name, wq_fn = sources["wq"]
    assert wq_name == "model.layers.{}.self_attn.q_proj.weight"
    assert callable(wq_fn)
    assert wq_fn(3) == (("planes",), ("by", "model.layers.3.self_attn.q_proj.weight_scale"), ("permute", 4))

    w1_name, w1_fn = sources["w1"]
    assert w1_name == "model.layers.{}.mlp.gate_proj.weight"
    assert callable(w1_fn)
    assert w1_fn(0) == (("planes",), ("by", "model.layers.0.mlp.gate_proj.weight_scale"))

    for bad_layer in (-1, True, "0"):
        with pytest.raises(ValueError, match="non-negative integer"):
            wq_fn(bad_layer)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="prefix must be a str"):
        bitnet_sources(dims, None, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rotary dimension"):
        bitnet_sources(dims, "", -2)
    with pytest.raises(ValueError, match="rotary dimension"):
        bitnet_sources(dims, "", True)
    with pytest.raises(TypeError, match="n_heads and n_kv_heads"):
        bitnet_sources(SimpleNamespace(n_heads=4), "", 0)
    with pytest.raises(ValueError, match="head counts must be positive"):
        bitnet_sources(SimpleNamespace(n_heads=0, n_kv_heads=1), "", 0)
    with pytest.raises(ValueError, match="head counts must be positive"):
        bitnet_sources(SimpleNamespace(n_heads=4, n_kv_heads=True), "", 0)


def test_validate_and_unpack_ternary_weights_roundtrip() -> None:
    rng = np.random.default_rng(7)
    values = rng.integers(-1, 2, size=(16, 8)).astype(np.int8)
    packed = bitnet_pack(values)
    validated = validate_packed_weights(packed, expected_shape=(16, 8), name="test.weight")
    assert validated.dtype == np.uint8
    assert validated.shape == (4, 8)

    scale = np.array([0.375], dtype=np.float32)
    unpacked = unpack_ternary_weights(packed, scale, expected_shape=(16, 8), name="test.weight")
    expected = planes_of(packed, ("planes",), 0) * np.float32(0.375)
    assert unpacked.dtype == np.float32
    assert np.array_equal(unpacked, expected)


@pytest.mark.parametrize("plane", [0, 1, 2, 3])
def test_validate_packed_weights_rejects_corrupted_code_3_in_any_plane(plane: int) -> None:
    valid_zero = np.full((2, 4), 0b01010101, dtype=np.uint8)
    corrupted = valid_zero.copy()
    corrupted[1, 2] = np.uint8((int(corrupted[1, 2]) & ~(3 << (2 * plane))) | (3 << (2 * plane)))
    with pytest.raises(ValueError, match=f"invalid ternary code 3 in plane {plane}"):
        validate_packed_weights(corrupted, name="corrupt.weight")


@pytest.mark.parametrize(
    ("bad_packed", "expected_shape", "expected_msg"),
    [
        (None, None, "is missing"),
        (np.zeros((2, 4), dtype=np.float32), None, "must have dtype uint8"),
        (np.zeros((2, 4), dtype=np.int8), None, "must have dtype uint8"),
        (np.zeros((8,), dtype=np.uint8), None, "must be 2D"),
        (np.zeros((1, 2, 4), dtype=np.uint8), None, "must be 2D"),
        (np.zeros((0, 4), dtype=np.uint8), None, "must be non-empty"),
        (np.zeros((2, 0), dtype=np.uint8), None, "must be non-empty"),
        (np.zeros((2, 4), dtype=np.uint8), (6, 4), "divisible by 4"),
        (np.zeros((2, 4), dtype=np.uint8), (12, 4), "expected \\(3, 4\\)"),
        (np.zeros((2, 4), dtype=np.uint8), (0, 4), "pair of positive ints"),
    ],
)
def test_validate_packed_weights_rejects_invalid_shapes_and_dtypes(
    bad_packed: Any,
    expected_shape: tuple[int, int] | None,
    expected_msg: str,
) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        validate_packed_weights(bad_packed, expected_shape=expected_shape, name="bad.weight")


@pytest.mark.parametrize("good_scale", [0.25, 1, np.float32(2.5), np.array(0.5), np.array([1.25], dtype=np.float32)])
def test_validate_weight_scale_accepts_valid_positive_scalars(good_scale: Any) -> None:
    val = validate_weight_scale(good_scale)
    assert val > 0.0


@pytest.mark.parametrize(
    ("bad_scale", "expected_msg"),
    [
        (None, "is missing"),
        (True, "not bool"),
        (np.array([True]), "must be numeric"),
        ("0.5", "must be numeric"),
        (0.0, "must be positive"),
        (-0.5, "must be positive"),
        (float("nan"), "must be finite"),
        (float("inf"), "must be finite"),
        (float("-inf"), "must be finite"),
        (np.array([], dtype=np.float32), "exactly one scalar"),
        (np.array([0.5, 0.5], dtype=np.float32), "exactly one scalar"),
        (np.array([[0.5]], dtype=np.float32), "exactly one scalar"),
    ],
)
def test_validate_weight_scale_rejects_malformed_scales(bad_scale: Any, expected_msg: str) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        validate_weight_scale(bad_scale, name="bad.weight_scale")


def test_validate_bitnet_layer_tensors_accepts_valid_model_and_rejects_corruptions() -> None:
    tensors, _, config = bitnet_model(layers=2)
    head_dim = config["head_dim"]
    expected_shapes = {
        "wq": (config["num_attention_heads"] * head_dim, config["hidden_size"]),
        "wk": (config["num_key_value_heads"] * head_dim, config["hidden_size"]),
        "wv": (config["num_key_value_heads"] * head_dim, config["hidden_size"]),
        "wo": (config["hidden_size"], config["num_attention_heads"] * head_dim),
        "w1": (config["intermediate_size"], config["hidden_size"]),
        "w2": (config["hidden_size"], config["intermediate_size"]),
        "w3": (config["intermediate_size"], config["hidden_size"]),
    }

    for layer in range(config["num_hidden_layers"]):
        validate_bitnet_layer_tensors(tensors, layer, expected_shapes=expected_shapes)

    with pytest.raises(TypeError, match="must be a mapping"):
        validate_bitnet_layer_tensors(None, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        validate_bitnet_layer_tensors(tensors, -1)

    # Missing norm
    missing_norm = {k: v for k, v in tensors.items() if k != f"model.layers.0.{LAYER_NORMS[0]}"}
    with pytest.raises(ValueError, match="Missing BitNet layer norm tensor"):
        validate_bitnet_layer_tensors(missing_norm, 0)

    # Non-finite norm
    bad_norm = {**tensors, f"model.layers.0.{LAYER_NORMS[2]}": np.array([1.0, np.nan], dtype=np.float32)}
    with pytest.raises(ValueError, match="non-finite"):
        validate_bitnet_layer_tensors(bad_norm, 0)

    # Missing packed weight
    missing_weight = {k: v for k, v in tensors.items() if k != "model.layers.1.mlp.gate_proj.weight"}
    with pytest.raises(ValueError, match="Missing BitNet weight tensor"):
        validate_bitnet_layer_tensors(missing_weight, 1)

    # Missing scale
    missing_scale = {k: v for k, v in tensors.items() if k != "model.layers.1.mlp.up_proj.weight_scale"}
    with pytest.raises(ValueError, match="Missing BitNet scale tensor"):
        validate_bitnet_layer_tensors(missing_scale, 1)

    # Corrupted ternary code in layer weight
    bad_weight = tensors["model.layers.0.self_attn.v_proj.weight"].copy()
    bad_weight[0, 0] = np.uint8(0xFF)
    with pytest.raises(ValueError, match="invalid ternary code 3"):
        validate_bitnet_layer_tensors({**tensors, "model.layers.0.self_attn.v_proj.weight": bad_weight}, 0)

    # Corrupted scale (zero)
    with pytest.raises(ValueError, match="must be positive"):
        validate_bitnet_layer_tensors(
            {**tensors, "model.layers.0.self_attn.o_proj.weight_scale": np.array([0.0], dtype=np.float32)},
            0,
        )

    # Mismatched expected shape
    wrong_shapes = {**expected_shapes, "w2": (config["hidden_size"] + 4, config["intermediate_size"])}
    with pytest.raises(ValueError, match="has shape"):
        validate_bitnet_layer_tensors(tensors, 0, expected_shapes=wrong_shapes)


def test_bitnet_family_metadata_and_kinds_backward_compatibility() -> None:
    assert BITNET.title == "BitNet"
    assert BITNET.arch == "bitnet"
    assert BITNET.free_heads is True
    assert BITNET.scaled is True
    kinds = bitnet_kinds(_valid_config())
    assert kinds == dict.fromkeys(PACKED, "ternary")
    assert BITNET.form["kinds"](_valid_config()) == kinds
