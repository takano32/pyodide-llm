"""T1522: Resilience, boundary-value, and malformed-input tests for convert.families.local."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.families.local import (
    FULL,
    SLIDING,
    by_kind,
    local,
    local_agrees,
    local_check,
    local_options,
    rope_type,
    scaling_of,
    without_rope,
)


def _valid_local_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "num_hidden_layers": 4,
        "layer_types": [SLIDING, SLIDING, FULL, SLIDING],
        "sliding_window": 512,
        "rope_theta": 1_000_000.0,
        "rope_local_base_freq": 10_000.0,
    }
    cfg.update(overrides)
    return cfg


class TestMalformedRootInputs:
    @pytest.mark.parametrize("bad_cfg", [None, [], "bad", 42, True])
    def test_non_mapping_config_rejected_across_entrypoints(self, bad_cfg: Any) -> None:
        with pytest.raises(ValueError, match="not a JSON object"):
            by_kind(bad_cfg)
        with pytest.raises(ValueError, match="not a JSON object"):
            scaling_of(bad_cfg, lambda _k: {})
        with pytest.raises(ValueError, match="not a JSON object"):
            without_rope(bad_cfg)
        with pytest.raises(ValueError, match="not a JSON object"):
            local(bad_cfg)
        with pytest.raises(ValueError, match="not a JSON object"):
            local_options(bad_cfg)
        with pytest.raises(ValueError, match="not a JSON object"):
            local_check(bad_cfg)
        with pytest.raises(ValueError, match="not a JSON object"):
            local_agrees(bad_cfg, _valid_local_cfg())
        with pytest.raises(ValueError, match="not a JSON object"):
            local_agrees(_valid_local_cfg(), bad_cfg)


class TestByKindAndRopeType:
    def test_by_kind_handles_malformed_rope_parameters_and_non_str_keys(self) -> None:
        for bad_rp in (None, "invalid", [1, 2], 99):
            of = by_kind({"rope_parameters": bad_rp})
            assert of(FULL) == {}
            assert of(SLIDING) == {}

        of = by_kind({"rope_parameters": {FULL: "not-a-dict", SLIDING: {"rope_theta": 10000.0}}})
        assert of(FULL) == {}
        assert of(SLIDING) == {"rope_theta": 10000.0}
        # Non-string / unhashable lookup keys safely return {}
        assert of(None) == {}  # type: ignore[arg-type]
        assert of(["bad"]) == {}  # type: ignore[arg-type]

    def test_by_kind_rejects_malformed_unsaid_and_protects_from_mutation(self) -> None:
        with pytest.raises(ValueError, match="default rope_parameters"):
            by_kind({}, unsaid="bad")  # type: ignore[arg-type]

        defaults = {FULL: {"rope_theta": 50000.0}}
        of = by_kind({}, unsaid=defaults)
        got = of(FULL)
        got["rope_theta"] = 1.0
        assert defaults[FULL]["rope_theta"] == 50000.0

    def test_rope_type_handles_non_mapping_and_fallbacks(self) -> None:
        assert rope_type(None) == "default"
        assert rope_type("bad") == "default"  # type: ignore[arg-type]
        assert rope_type(123) == "default"  # type: ignore[arg-type]
        assert rope_type({}) == "default"
        assert rope_type({"type": "linear"}) == "linear"
        assert rope_type({"rope_type": "yarn", "type": "linear"}) == "yarn"
        assert rope_type({"rope_type": None, "type": "linear"}) is None


class TestScalingOfAndWithoutRope:
    def test_scaling_of_guards_callbacks_and_unhashable_rope_type(self) -> None:
        with pytest.raises(ValueError, match="not callable"):
            scaling_of({}, "not-callable")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="not a mapping"):
            scaling_of({}, lambda _k: {}, plain=["default"])  # type: ignore[arg-type]

        # Non-mapping returned by `of` degrades gracefully to {}
        assert scaling_of({"rope_scaling": {"rope_type": "linear"}}, lambda _k: None) == {  # type: ignore[arg-type,return-value]
            "rope_type": "linear"
        }

        # Unhashable rope_type against a set of plain kinds does not raise TypeError
        unhashable_entry = {"rope_type": ["weird"]}
        res = scaling_of({}, lambda k: unhashable_entry if k == FULL else {}, plain={FULL: {"default"}})
        assert res == unhashable_entry

    def test_without_rope_strips_only_rope_keys_on_readonly_mapping(self) -> None:
        frozen = MappingProxyType(
            {"model_type": "gemma3_text", "rope_parameters": {"a": 1}, "rope_scaling": {"type": "linear"}}
        )
        assert without_rope(frozen) == {"model_type": "gemma3_text"}


class TestLocalAndLocalOptions:
    @pytest.mark.parametrize("bad_types", [None, "sliding_attention", 4, {"0": SLIDING}])
    def test_local_rejects_malformed_layer_types(self, bad_types: Any) -> None:
        with pytest.raises(ValueError, match="layer_types"):
            local(_valid_local_cfg(layer_types=bad_types))

    def test_local_returns_none_when_no_sliding_layers(self) -> None:
        cfg = _valid_local_cfg(layer_types=[FULL, FULL, FULL, FULL], sliding_window=None, rope_local_base_freq=None)
        assert local(cfg) is None
        assert local_options(cfg) == {}

    @pytest.mark.parametrize("bad_win", [None, 0, -16, True, False, 128.5, "512"])
    def test_local_rejects_invalid_sliding_window(self, bad_win: Any) -> None:
        with pytest.raises(ValueError, match="sliding_window"):
            local(_valid_local_cfg(sliding_window=bad_win))

    @pytest.mark.parametrize("bad_freq", [None, 0, -10000.0, math.nan, math.inf, -math.inf, True, False, "10000"])
    def test_local_rejects_invalid_rope_local_base_freq(self, bad_freq: Any) -> None:
        with pytest.raises(ValueError, match="rope_local_base_freq"):
            local(_valid_local_cfg(rope_local_base_freq=bad_freq))

    def test_local_and_local_agrees_happy_path(self) -> None:
        cfg = MappingProxyType(_valid_local_cfg())
        spec = local(cfg)
        assert spec == {"layers": [0, 1, 3], "window": 512, "rope_theta": 10_000.0}
        assert local_options(cfg) == {"local": spec}
        label, left, right = local_agrees(cfg, cfg)
        assert label == "sliding-attention layers"
        assert left == right


class TestLocalCheck:
    def test_valid_config_passes(self) -> None:
        local_check(_valid_local_cfg())

    def test_rejects_unhashable_elements_in_layer_types_without_type_error(self) -> None:
        cfg = _valid_local_cfg(num_hidden_layers=2, layer_types=[SLIDING, {"bad": 1}])
        with pytest.raises(ValueError, match="sliding-attention"):
            local_check(cfg)

        cfg2 = _valid_local_cfg(num_hidden_layers=2, layer_types=[[SLIDING], FULL])
        with pytest.raises(ValueError, match="sliding-attention"):
            local_check(cfg2)

    @pytest.mark.parametrize("bad_layers", [None, 0, -4, True, False, "4"])
    def test_rejects_invalid_num_hidden_layers(self, bad_layers: Any) -> None:
        cfg = _valid_local_cfg(num_hidden_layers=bad_layers, layer_types=[SLIDING])
        with pytest.raises(ValueError, match="sliding-attention"):
            local_check(cfg)

    def test_rejects_non_callable_rope_predicate(self) -> None:
        with pytest.raises(ValueError, match="not callable"):
            local_check(_valid_local_cfg(), rope="not-callable")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_theta", [None, 0, -1.0, math.nan, math.inf, True, "10000"])
    def test_rejects_invalid_rope_bases(self, bad_theta: Any) -> None:
        with pytest.raises(ValueError, match="base of RoPE"):
            local_check(_valid_local_cfg(rope_theta=bad_theta))
        with pytest.raises(ValueError, match="base of RoPE"):
            local_check(_valid_local_cfg(rope_local_base_freq=bad_theta))
