"""T1512: Resilience, boundary, and malformed-input unit tests for convert.families.ergo."""

from __future__ import annotations

import math
from typing import Any

import pytest
from convert.families import ergo as ergo_mod
from convert.families.ergo import (
    ERGO,
    MAX_ERGO_LAYERS,
    MAX_ERGO_SLIDING_WINDOW,
    ergo_gguf_config,
    ergo_moe_from_config,
    ergo_options,
)


def _valid_moe_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 128,
        "num_shared_experts": 1,
        "norm_topk_prob": True,
    }
    cfg.update(overrides)
    return cfg


class TestErgoDescriptorAndHappyPaths:
    def test_ergo_family_descriptor_wiring(self) -> None:
        assert ERGO.title == "Ergo"
        assert ERGO.gguf == "ergo"
        assert ERGO.form["moe"] is ergo_moe_from_config
        assert ERGO.options is ergo_options
        assert ERGO.gguf_config is ergo_gguf_config

    def test_ergo_moe_from_config_defaults_and_overrides(self) -> None:
        default_out = ergo_moe_from_config(_valid_moe_config())
        assert default_out is not None
        assert default_out["router"] == "sigmoid"
        assert default_out["routed_scaling_factor"] == pytest.approx(1.0)
        assert default_out["expert_norm"] is True
        assert default_out["dense_layers"] == [0]

        custom_out = ergo_moe_from_config(
            _valid_moe_config(
                router_type="softmax",
                routed_scaling_factor=2.5,
                expert_norm=False,
                dense_layers=[0, 2, 4],
            )
        )
        assert custom_out is not None
        assert custom_out["router"] == "softmax"
        assert custom_out["routed_scaling_factor"] == pytest.approx(2.5)
        assert custom_out["expert_norm"] is False
        assert custom_out["dense_layers"] == [0, 2, 4]

    def test_ergo_moe_from_config_first_k_dense_replace(self) -> None:
        out_zero = ergo_moe_from_config(_valid_moe_config(first_k_dense_replace=0))
        assert out_zero is not None
        assert out_zero["dense_layers"] == []

        out_neg = ergo_moe_from_config(_valid_moe_config(first_k_dense_replace=-2))
        assert out_neg is not None
        assert out_neg["dense_layers"] == []

        out_three = ergo_moe_from_config(_valid_moe_config(first_k_dense_replace=3))
        assert out_three is not None
        assert out_three["dense_layers"] == [0, 1, 2]

    def test_ergo_options_valid_and_boundary_cases(self) -> None:
        assert ergo_options({"num_hidden_layers": 8, "global_attention_interval": 4, "sliding_window": 512}) == {
            "unturned": [3, 7],
            "local": {"layers": [0, 1, 2, 4, 5, 6], "window": 512},
        }
        assert ergo_options({}) == {}
        assert ergo_options({"num_hidden_layers": 0}) == {}
        assert ergo_options({"num_hidden_layers": 4, "global_attention_interval": 1}) == {}
        assert ergo_options({"num_hidden_layers": 4, "global_attention_interval": 4, "sliding_window": 0}) == {
            "unturned": [3],
        }
        # Numeric strings remain backward-compatible.
        assert ergo_options({"num_hidden_layers": "4", "global_attention_interval": "2", "sliding_window": "128"}) == {
            "unturned": [1, 3],
            "local": {"layers": [0, 2], "window": 128},
        }

    def test_ergo_gguf_config_happy_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ergo_mod, "moe_gguf_config", lambda _k, _t: {"num_experts": 8})
        meta: dict[str, Any] = {
            "expert_gating_func": "sigmoid",
            "expert_weights_scale": 1.75,
            "leading_dense_block_count": 2,
            "global_attention_interval": 4,
            "attention.sliding_window": 512,
        }

        def lookup(name: str, default: Any = None) -> Any:
            return meta.get(name, default)

        cfg = ergo_gguf_config(lookup, {})
        assert cfg["router_type"] == "sigmoid"
        assert cfg["routed_scaling_factor"] == pytest.approx(1.75)
        assert cfg["expert_norm"] is True
        assert cfg["first_k_dense_replace"] == 2
        assert cfg["global_attention_interval"] == 4
        assert cfg["sliding_window"] == 512


class TestErgoMalformedInputsAndGuards:
    @pytest.mark.parametrize("bad_config", [None, [], "bad", 42, 3.14])
    def test_rejects_non_mapping_config(self, bad_config: Any) -> None:
        with pytest.raises(TypeError, match="expected a mapping"):
            ergo_moe_from_config(bad_config)
        with pytest.raises(TypeError, match="expected a mapping"):
            ergo_options(bad_config)

    @pytest.mark.parametrize("bad_router", ["", "   ", 123, True, []])
    def test_rejects_malformed_router_type(self, bad_router: Any) -> None:
        with pytest.raises(ValueError, match="router_type"):
            ergo_moe_from_config(_valid_moe_config(router_type=bad_router))

    @pytest.mark.parametrize(
        "bad_scale",
        [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "abc", "", []],
    )
    def test_rejects_invalid_routed_scaling_factor(self, bad_scale: Any) -> None:
        with pytest.raises(ValueError, match="routed_scaling_factor"):
            ergo_moe_from_config(_valid_moe_config(routed_scaling_factor=bad_scale))

    @pytest.mark.parametrize("bad_norm", ["true", 2, -1, [], {}])
    def test_rejects_invalid_expert_norm(self, bad_norm: Any) -> None:
        with pytest.raises(ValueError, match="expert_norm"):
            ergo_moe_from_config(_valid_moe_config(expert_norm=bad_norm))

    @pytest.mark.parametrize(
        "bad_dense",
        [
            "01",
            b"01",
            {"0": 1},
            42,
            [-1],
            [None],
            [True],
            ["not-an-int"],
            [1.5],
            [MAX_ERGO_LAYERS + 1],
        ],
    )
    def test_rejects_malformed_dense_layers(self, bad_dense: Any) -> None:
        with pytest.raises(ValueError, match="dense_layers"):
            ergo_moe_from_config(_valid_moe_config(dense_layers=bad_dense))

    def test_rejects_oversized_first_k_dense_replace(self) -> None:
        with pytest.raises(ValueError, match="first_k_dense_replace"):
            ergo_moe_from_config(_valid_moe_config(first_k_dense_replace=MAX_ERGO_LAYERS + 1))

    @pytest.mark.parametrize(
        ("field", "bad_val"),
        [
            ("num_hidden_layers", -1),
            ("num_hidden_layers", True),
            ("num_hidden_layers", 1.5),
            ("num_hidden_layers", math.nan),
            ("num_hidden_layers", "bad"),
            ("num_hidden_layers", MAX_ERGO_LAYERS + 1),
            ("global_attention_interval", -4),
            ("global_attention_interval", False),
            ("global_attention_interval", MAX_ERGO_LAYERS + 1),
            ("sliding_window", -1),
            ("sliding_window", True),
            ("sliding_window", MAX_ERGO_SLIDING_WINDOW + 1),
        ],
    )
    def test_ergo_options_rejects_invalid_bounds_and_types(self, field: str, bad_val: Any) -> None:
        with pytest.raises(ValueError, match=field):
            ergo_options({field: bad_val})

    def test_ergo_gguf_config_rejects_non_callable_key(self) -> None:
        with pytest.raises(TypeError, match="callable"):
            ergo_gguf_config("not_callable", {})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("bad_meta", "match"),
        [
            ({"expert_gating_func": "   "}, "expert_gating_func"),
            ({"expert_weights_scale": float("nan")}, "expert_weights_scale"),
            ({"expert_weights_scale": -0.5}, "expert_weights_scale"),
            ({"leading_dense_block_count": -1}, "leading_dense_block_count"),
            ({"leading_dense_block_count": MAX_ERGO_LAYERS + 1}, "leading_dense_block_count"),
            ({"global_attention_interval": -2}, "global_attention_interval"),
            ({"attention.sliding_window": -10}, "attention.sliding_window"),
        ],
    )
    def test_ergo_gguf_config_rejects_corrupted_metadata(
        self,
        monkeypatch: pytest.MonkeyPatch,
        bad_meta: dict[str, Any],
        match: str,
    ) -> None:
        monkeypatch.setattr(ergo_mod, "moe_gguf_config", lambda _k, _t: {"num_experts": 8})

        def lookup(name: str, default: Any = None) -> Any:
            return bad_meta.get(name, default)

        with pytest.raises(ValueError, match=match):
            ergo_gguf_config(lookup, {})
