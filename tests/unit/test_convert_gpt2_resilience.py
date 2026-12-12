"""T1517: Resilience and boundary-guard unit tests for convert/families/gpt2.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from convert.families.gpt2 import (
    NEOX,
    gpt2_check,
    gpt2_gguf_config,
    gpt2_gguf_marks,
    gpt2_names,
    gpt2_prefix,
    gpt2_sources,
    layer_norm_agrees,
    neox_agrees,
    neox_check,
    neox_gguf_config,
    neox_gguf_marks,
    neox_names,
    neox_sources,
)


def _kv_getter(data: dict[str, Any]):
    def get(name: str, default: Any = None) -> Any:
        return data.get(name, default)

    return get


class TestPrefixAndSourcesResilience:
    def test_gpt2_prefix_valid_and_invalid(self) -> None:
        assert gpt2_prefix({"wte.weight"}) == ""
        assert gpt2_prefix({"transformer.wte.weight"}) == "transformer."
        for bad in (None, 42, "wte.weight", b"wte.weight"):
            with pytest.raises(TypeError, match="non-string container"):
                gpt2_prefix(bad)  # type: ignore[arg-type]

    def test_gpt2_sources_rejects_non_str_prefix(self) -> None:
        with pytest.raises(TypeError, match="prefix must be a str"):
            gpt2_sources(SimpleNamespace(n_heads=4), 123, 0)  # type: ignore[arg-type]

    def test_neox_sources_validates_prefix_heads_and_rotary(self) -> None:
        with pytest.raises(TypeError, match="prefix must be a str"):
            neox_sources(SimpleNamespace(n_heads=4), None, 4)  # type: ignore[arg-type]
        for bad_heads in (None, 0, -2, True, "4"):
            with pytest.raises(ValueError, match="d.n_heads"):
                neox_sources(SimpleNamespace(n_heads=bad_heads), "", 4)
        for bad_rotary in (-1, True, "4", 1.5):
            with pytest.raises(ValueError, match="rotary"):
                neox_sources(SimpleNamespace(n_heads=4), "", bad_rotary)  # type: ignore[arg-type]


class TestNamesAndChecksResilience:
    def test_gpt2_names_rejects_non_mapping_and_guards_non_int_dim(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            gpt2_names(["not-a-dict"])  # type: ignore[arg-type]
        # String or bool n_embd must not multiply into a string or 4
        assert gpt2_names({"n_embd": "768"})["intermediate_size"] is None
        assert gpt2_names({"n_embd": True})["intermediate_size"] is None
        assert gpt2_names({"n_embd": -16})["intermediate_size"] is None
        assert gpt2_names({"n_embd": 64})["intermediate_size"] == 256

    def test_neox_names_handles_none_fields_and_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            neox_names("bad")  # type: ignore[arg-type]
        normalized = neox_names({"rotary_emb_base": None, "rope_theta": None, "rotary_pct": None, "partial_rotary_factor": None})
        assert normalized["rope_theta"] == 10000.0
        assert normalized["rotary_pct"] == 0.25

    def test_gpt2_check_guards_malformed_config(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            gpt2_check(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="only GELU is supported"):
            gpt2_check({"activation_function": "silu", "num_attention_heads": 4})
        for bad_heads in (None, 0, -4, True, "4"):
            with pytest.raises(ValueError, match="num_attention_heads"):
                gpt2_check({"num_attention_heads": bad_heads})
        with pytest.raises(ValueError, match="grouped-query attention"):
            gpt2_check({"num_attention_heads": 4, "num_key_value_heads": 2})
        with pytest.raises(ValueError, match="grouped-query attention"):
            gpt2_check({"num_attention_heads": 1, "num_key_value_heads": True})

    def test_neox_check_guards_malformed_and_boundary_values(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            neox_check(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="only GELU is supported"):
            neox_check({"hidden_act": "relu", "hidden_size": 64, "num_attention_heads": 4})
        with pytest.raises(ValueError, match="num_attention_heads"):
            neox_check({"hidden_size": 64, "num_attention_heads": 0})
        with pytest.raises(ValueError, match="Invalid attention dimensions"):
            neox_check({"hidden_size": 2, "num_attention_heads": 8, "rotary_pct": 0.25})
        for bad_pct in (-0.1, 1.5, float("nan"), float("inf"), True, "0.25"):
            with pytest.raises(ValueError, match="Invalid rotary_pct"):
                neox_check({"hidden_size": 64, "num_attention_heads": 4, "rotary_pct": bad_pct})
        with pytest.raises(ValueError, match="rotates none of each head"):
            neox_check({"hidden_size": 64, "num_attention_heads": 4, "rotary_pct": 0.0})


class TestGgufAndAgreesResilience:
    def test_gguf_config_rejects_bad_callable_or_tensors(self) -> None:
        with pytest.raises(TypeError, match="key must be callable"):
            gpt2_gguf_config("not-callable", set())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="non-string container"):
            gpt2_gguf_config(_kv_getter({}), "output.weight")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="key must be callable"):
            neox_gguf_config(None, set())  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="non-string container"):
            neox_gguf_config(_kv_getter({}), "output.weight")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_freq", [0, -1000.0, float("nan"), float("inf"), True, "10000"])
    def test_neox_gguf_config_rejects_corrupted_freq_base(self, bad_freq: Any) -> None:
        get = _kv_getter({"embedding_length": 64, "attention.head_count": 4, "rope.freq_base": bad_freq})
        with pytest.raises(ValueError, match="rope.freq_base"):
            neox_gguf_config(get, set())

    def test_neox_gguf_config_guards_zero_head_dim_and_bad_rotary_count(self) -> None:
        # dim < heads would cause ZeroDivisionError without guard
        with pytest.raises(ValueError, match="Invalid GGUF dimensions"):
            neox_gguf_config(_kv_getter({"embedding_length": 2, "attention.head_count": 8}), set())
        for bad_count in (-2, True, "4", 2.5):
            with pytest.raises(ValueError, match="rope.dimension_count"):
                neox_gguf_config(
                    _kv_getter({"embedding_length": 64, "attention.head_count": 4, "rope.dimension_count": bad_count}),
                    set(),
                )
        # Missing/None freq_base and parallel residual fall back cleanly
        cfg = neox_gguf_config(
            _kv_getter({"embedding_length": 64, "attention.head_count": 4, "rope.freq_base": None, "rope.dimension_count": 4, "use_parallel_residual": None}),
            set(),
        )
        assert cfg["rotary_emb_base"] == 10000.0
        assert cfg["rotary_pct"] == 0.25
        assert cfg["use_parallel_residual"] is True
        assert cfg["tie_word_embeddings"] is True

    def test_gguf_marks_guards(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            gpt2_gguf_marks(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="config must be a mapping"):
            neox_gguf_marks([])  # type: ignore[arg-type]
        for bad_heads in (None, 0, -1, True, "8"):
            with pytest.raises(ValueError, match="num_attention_heads"):
                neox_gguf_marks({"num_attention_heads": bad_heads})

    def test_layer_norm_and_neox_agrees_and_options_guards(self) -> None:
        with pytest.raises(TypeError, match="own must be a mapping"):
            layer_norm_agrees(None, {})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="config must be a mapping"):
            layer_norm_agrees({}, None)  # type: ignore[arg-type]
        for bad_eps in (0, -1e-5, float("nan"), float("inf"), True, "1e-5"):
            with pytest.raises(ValueError, match="Invalid LayerNorm epsilon"):
                layer_norm_agrees({"layer_norm_eps": bad_eps}, {})
        # None epsilon falls back to 1e-5 cleanly
        assert layer_norm_agrees({"layer_norm_eps": None}, {"layer_norm_epsilon": None})[0][1:] == (
            pytest.approx(1e-5, rel=1e-6),
            pytest.approx(1e-5, rel=1e-6),
        )
        with pytest.raises(ValueError, match="Invalid attention dimensions"):
            neox_agrees({"hidden_size": 0, "num_attention_heads": 4}, {"hidden_size": 64, "num_attention_heads": 4})
        assert NEOX.options({"use_parallel_residual": None}) == {"parallel_residual": True}
        with pytest.raises(TypeError, match="config must be a mapping"):
            NEOX.options("bad")
