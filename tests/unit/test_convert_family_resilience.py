"""T1513: Resilience and boundary unit tests for convert.families.family."""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from convert.families.family import (
    Family,
    f32,
    finite,
    head_size,
    nothing,
    positive,
    refuse,
    rotary_dim,
    same,
    yarn,
)


def test_refuse_formats_reason_and_handles_empty_or_non_string() -> None:
    with pytest.raises(ValueError, match=r"^This model cannot be converted: bad heads\.$"):
        refuse("bad heads")

    for bad in ("", "   ", None, 123):
        with pytest.raises(ValueError, match=r"^This model cannot be converted: invalid configuration\.$"):
            refuse(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "is_finite", "is_positive"),
    [
        (0, True, False),
        (0.0, True, False),
        (-1, True, False),
        (-0.001, True, False),
        (1, True, True),
        (3.5, True, True),
        (True, False, False),
        (False, False, False),
        (float("nan"), False, False),
        (float("inf"), False, False),
        (float("-inf"), False, False),
        ("1.0", False, False),
        (None, False, False),
        ([], False, False),
    ],
)
def test_finite_and_positive_reject_booleans_non_finite_and_non_numeric(
    value: object,
    is_finite: bool,
    is_positive: bool,
) -> None:
    assert finite(value) is is_finite
    assert positive(value) is is_positive


def test_head_size_valid_and_null_fallback() -> None:
    assert head_size({"head_dim": 128, "hidden_size": 1024, "num_attention_heads": 16}) == 128
    assert head_size({"head_dim": None, "hidden_size": 1024, "num_attention_heads": 16}) == 64
    assert head_size({"hidden_size": 768, "num_attention_heads": 12}) == 64
    assert head_size(MappingProxyType({"hidden_size": 512, "num_attention_heads": 8})) == 64


@pytest.mark.parametrize(
    "bad_config",
    [
        None,
        [],
        "not-a-dict",
        {"head_dim": 0, "hidden_size": 512, "num_attention_heads": 8},
        {"head_dim": -64, "hidden_size": 512, "num_attention_heads": 8},
        {"head_dim": True, "hidden_size": 512, "num_attention_heads": 8},
        {"head_dim": 64.5, "hidden_size": 512, "num_attention_heads": 8},
        {"head_dim": "64", "hidden_size": 512, "num_attention_heads": 8},
        {"hidden_size": 0, "num_attention_heads": 8},
        {"hidden_size": -512, "num_attention_heads": 8},
        {"hidden_size": 512, "num_attention_heads": 0},
        {"hidden_size": 512, "num_attention_heads": -4},
        {"hidden_size": 512, "num_attention_heads": True},
        {"hidden_size": 512},
        {"num_attention_heads": 8},
        {"hidden_size": 4, "num_attention_heads": 8},
    ],
)
def test_head_size_refuses_malformed_configs(bad_config: Any) -> None:
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        head_size(bad_config)


def test_rotary_dim_valid_boundaries_and_rounding() -> None:
    base = {"hidden_size": 512, "num_attention_heads": 8}  # head_size = 64
    assert rotary_dim(base) == 64
    assert rotary_dim({**base, "rotary_pct": None}) == 64
    assert rotary_dim({**base, "rotary_pct": 1.0}) == 64
    assert rotary_dim({**base, "rotary_pct": 0.0}) == 0
    assert rotary_dim({**base, "rotary_pct": 0.25}) == 16
    # Odd integer product rounds down to even
    assert rotary_dim({"head_dim": 10, "rotary_pct": 0.5}) == 4


@pytest.mark.parametrize(
    "bad_config",
    [
        None,
        {"head_dim": 64, "rotary_pct": -0.1},
        {"head_dim": 64, "rotary_pct": 1.1},
        {"head_dim": 64, "rotary_pct": float("nan")},
        {"head_dim": 64, "rotary_pct": float("inf")},
        {"head_dim": 64, "rotary_pct": True},
        {"head_dim": 64, "rotary_pct": "0.5"},
    ],
)
def test_rotary_dim_refuses_malformed_rotary_pct(bad_config: Any) -> None:
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        rotary_dim(bad_config)


def test_yarn_extracts_parameters_and_rejects_malformed_scaling() -> None:
    assert yarn({}) is None
    assert yarn({"rope_scaling": None}) is None
    assert yarn({"rope_scaling": {"rope_type": "linear", "factor": 2.0}}) is None
    assert yarn(
        {"rope_scaling": {"rope_type": "yarn", "factor": 4.0, "beta_fast": 32, "unused": None}}
    ) == {"factor": 4.0, "beta_fast": 32}
    assert yarn({"rope_scaling": {"type": "yarn", "factor": 2.0}}) == {"factor": 2.0}

    for bad in (None, {"rope_scaling": "yarn"}, {"rope_scaling": 123}, {"rope_scaling": ["yarn"]}):
        with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
            yarn(bad)  # type: ignore[arg-type]


def test_f32_valid_and_malformed_inputs() -> None:
    assert f32(0) == 0.0
    assert math.isclose(f32(10000.0), 10000.0)
    assert math.isclose(f32(np.float64(0.1)), float(np.float32(0.1)))
    assert f32(np.int32(42)) == 42.0

    for bad in (True, False, None, "1.0", float("nan"), float("inf"), float("-inf"), 1e39, -1e39):
        with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
            f32(bad)  # type: ignore[arg-type]


def test_family_defaults_helpers_and_layout_properties() -> None:
    cfg = {"hidden_size": 64}
    assert same(cfg) is cfg
    assert nothing(cfg) == {}

    fam = Family(
        title="Test Llama",
        arch="llama",
        sources=lambda d, p, r: {},
        check=lambda c: None,
    )
    assert fam.prefix(None) == ""
    assert fam.scale(cfg) == 1.0
    assert fam.agrees({}, cfg) == []
    assert fam.found(None) == {}
    assert fam.options(cfg) == {}
    assert fam.scalings == ("llama3", "linear", "yarn")
    assert fam.fixed_context is False
    assert isinstance(fam.rotatable, bool)
    assert fam.rms_norm is True
    assert fam.partly is False

    # Default form mapping is read-only
    with pytest.raises(TypeError):
        fam.form["x"] = lambda c: c  # type: ignore[index]

    replaced = fam._replace(title="Renamed", free_heads=True)
    assert replaced.title == "Renamed"
    assert replaced.free_heads is True
