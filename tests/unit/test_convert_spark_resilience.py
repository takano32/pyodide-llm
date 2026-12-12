"""T1530: Resilience and boundary-guard unit tests for convert/families/spark.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from convert.families.local import FULL, SLIDING
from convert.families.spark import (
    THETA,
    spark_agrees,
    spark_check,
    spark_config,
    spark_gguf_config,
    spark_sources,
    turns,
)


def _valid_spark_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "head_dim": 16,
        "num_hidden_layers": 2,
        "layer_types": [SLIDING, FULL],
        "sliding_window": 32,
        "rope_theta": 100000.0,
        "rope_local_base_freq": 10000.0,
        "rotary_pct": 0.25,
        "local_rotary_pct": 1.0,
        "hidden_act": "gelu",
        "headwise_attn_output_gate": True,
        "gate_attn_act_mode": "sigmoid",
    }
    cfg.update(overrides)
    return cfg


def _kv_getter(data: dict[str, Any]):
    def get(name: str, default: Any = None) -> Any:
        return data.get(name, default)

    return get


class TestSparkConfigAndTurnsResilience:
    def test_spark_config_rejects_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            spark_config(["bad"])  # type: ignore[arg-type]

    def test_spark_config_handles_non_mapping_rope_entries(self) -> None:
        cfg = spark_config({"rope_parameters": {FULL: "corrupted", SLIDING: 123}})
        assert cfg["rope_theta"] == THETA
        assert cfg["rope_local_base_freq"] == THETA
        assert cfg["rotary_pct"] == 1.0
        assert cfg["local_rotary_pct"] == 1.0

    def test_turns_rejects_malformed_inputs(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            turns(None)  # type: ignore[arg-type]
        for bad_head_dim in (0, -8, True, "16"):
            with pytest.raises(ValueError, match="Invalid head_dim"):
                turns(_valid_spark_cfg(head_dim=bad_head_dim))
        with pytest.raises(ValueError, match="Invalid attention dimensions"):
            turns(_valid_spark_cfg(head_dim=None, hidden_size=2, num_attention_heads=8))
        for bad_pct in (None, -0.5, 1.5, float("nan"), float("inf"), True, "0.25"):
            with pytest.raises(ValueError, match="Invalid rotary_pct"):
                turns(_valid_spark_cfg(rotary_pct=bad_pct))
        for bad_layers in (None, [], "sliding_attention", 42):
            with pytest.raises(ValueError, match="layer_types"):
                turns(_valid_spark_cfg(layer_types=bad_layers))


class TestSparkCheckResilience:
    def test_spark_check_rejects_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            spark_check("bad")  # type: ignore[arg-type]

    def test_spark_check_refuses_bool_local_rotary_pct_and_corrupted_dims(self) -> None:
        # True == 1.0 in Python; must be rejected
        with pytest.raises(ValueError, match="RoPE"):
            spark_check(_valid_spark_cfg(local_rotary_pct=True))
        with pytest.raises(ValueError, match="RoPE"):
            spark_check(_valid_spark_cfg(rotary_pct=0.05))
        with pytest.raises(ValueError, match="RoPE"):
            spark_check(_valid_spark_cfg(head_dim=0))
        with pytest.raises(ValueError, match="not gelu"):
            spark_check(_valid_spark_cfg(hidden_act="silu"))
        with pytest.raises(ValueError, match="biases"):
            spark_check(_valid_spark_cfg(attention_bias=True))
        with pytest.raises(ValueError, match="sigmoid"):
            spark_check(_valid_spark_cfg(headwise_attn_output_gate=False))


class TestSparkSourcesResilience:
    def _dims(self, **overrides: Any) -> SimpleNamespace:
        base = {"q_dim": 64, "kv_dim": 32, "n_heads": 4, "n_kv_heads": 2, "head_size": 16}
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_rejects_invalid_prefix_dims_and_rotary(self) -> None:
        with pytest.raises(TypeError, match="prefix must be a str"):
            spark_sources(self._dims(), 123, 0)  # type: ignore[arg-type]
        for field in ("q_dim", "kv_dim", "n_heads", "n_kv_heads", "head_size"):
            with pytest.raises(ValueError, match=f"d.{field}"):
                spark_sources(self._dims(**{field: 0}), "", 0)
            with pytest.raises(ValueError, match=f"d.{field}"):
                spark_sources(self._dims(**{field: True}), "", 0)
        for bad_rotary in (-1, True, "4", (), (16, -2), (16, True)):
            with pytest.raises(ValueError, match="rotary"):
                spark_sources(self._dims(), "", bad_rotary)  # type: ignore[arg-type]

    def test_rotary_tuple_layer_index_bounds_guard(self) -> None:
        sources = spark_sources(self._dims(), "", (16, 4))
        wq_fn = sources["wq"][1]
        assert wq_fn(0)[1][-1] == 16
        assert wq_fn(1)[1][-1] == 4
        with pytest.raises(IndexError, match="out of range"):
            wq_fn(2)
        with pytest.raises(IndexError, match="out of range"):
            wq_fn(-1)


class TestSparkGgufAndAgreesResilience:
    def test_gguf_config_rejects_invalid_callable_and_tensors(self) -> None:
        with pytest.raises(TypeError, match="key must be callable"):
            spark_gguf_config("bad", set())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="non-string container"):
            spark_gguf_config(_kv_getter({}), "output.weight")  # type: ignore[arg-type]

    def test_gguf_config_guards_corrupted_values(self) -> None:
        base = {
            "embedding_length": 64,
            "attention.head_count": 4,
            "attention.head_count_kv": 2,
            "attention.key_length": 16,
            "feed_forward_length": 128,
            "block_count": 2,
            "context_length": 512,
        }
        with pytest.raises(ValueError, match="block_count"):
            spark_gguf_config(_kv_getter({**base, "block_count": -2}), set())
        for bad_freq in (0, -10.0, float("nan"), float("inf"), True, "10000"):
            with pytest.raises(ValueError, match="rope.freq_base_swa"):
                spark_gguf_config(_kv_getter({**base, "rope.freq_base_swa": bad_freq}), set())
        for bad_count in (-1, True, "4", 2.5):
            with pytest.raises(ValueError, match="rope.dimension_count"):
                spark_gguf_config(_kv_getter({**base, "rope.dimension_count": bad_count}), set())
            with pytest.raises(ValueError, match="rope.dimension_count_swa"):
                spark_gguf_config(_kv_getter({**base, "rope.dimension_count_swa": bad_count}), set())

        # None defaults fall back safely
        cfg = spark_gguf_config(
            _kv_getter({**base, "rope.freq_base_swa": None, "rope.dimension_count": None, "rope.dimension_count_swa": None}),
            set(),
        )
        assert cfg["rope_local_base_freq"] == THETA
        assert cfg["rotary_pct"] == 1.0
        assert cfg["local_rotary_pct"] == 1.0

    def test_spark_agrees_guards_non_mappings(self) -> None:
        with pytest.raises(TypeError, match="own must be a mapping"):
            spark_agrees(None, _valid_spark_cfg())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="config must be a mapping"):
            spark_agrees(_valid_spark_cfg(), None)  # type: ignore[arg-type]
