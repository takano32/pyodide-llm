"""Resilience, boundary, and malformed-input unit tests for convert/families/gemma3.py (T1515)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from convert.families.gemma3 import (
    DEFAULT_HEAD_DIM,
    GEMMA3,
    GEMMA3_NORMS,
    GEMMA3_WHOLE,
    LOCAL_THETA,
    MAX_LAYERS,
    THETA,
    gemma3_agrees,
    gemma3_check,
    gemma3_config,
    gemma3_gguf_config,
    gemma3_gguf_marks,
    gemma3_prefix,
    gemma3_scale,
    gemma3_sources,
    language_model,
    linear_scaling,
)
from convert.families.local import FULL, SLIDING


def _valid_config(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model_type": "gemma3_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 512,
        "max_position_embeddings": 128,
        "sliding_window": 4,
        "layer_types": [SLIDING, SLIDING, FULL, SLIDING],
        "rope_theta": THETA,
        "rope_local_base_freq": LOCAL_THETA,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    }
    base.update(overrides)
    return base


def _gguf_key(values: dict[str, Any]):
    def _lookup(name: str, default: Any = None) -> Any:
        return values.get(name, default)

    return _lookup


def _valid_gguf_values(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "block_count": 4,
        "embedding_length": 32,
        "feed_forward_length": 64,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 8,
        "context_length": 128,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.sliding_window": 4,
        "attention.sliding_window_pattern": 2,
        "rope.freq_base": THETA,
        "rope.freq_base_swa": LOCAL_THETA,
    }
    base.update(overrides)
    return base


class TestLanguageModelAndConfig:
    def test_language_model_extracts_text_config_and_inherits_top_level_tokens(self) -> None:
        whole = {
            "model_type": "gemma3",
            "bos_token_id": 2,
            "eos_token_id": 106,
            "tie_word_embeddings": False,
            "text_config": {"hidden_size": 64, "eos_token_id": 1},
        }
        out = language_model(whole)
        assert out["model_type"] == "gemma3_text"
        assert out["hidden_size"] == 64
        assert out["bos_token_id"] == 2
        assert out["eos_token_id"] == 1  # text_config wins over outer
        assert out["tie_word_embeddings"] is False

    def test_language_model_without_text_config_returns_config_unchanged(self) -> None:
        cfg = {"model_type": "gemma3", "hidden_size": 32}
        assert language_model(cfg) is cfg

    @pytest.mark.parametrize("bad", [None, 123, "gemma3", ["a"]])
    def test_language_model_rejects_non_mapping(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            language_model(bad)

    def test_gemma3_config_defaults_and_idempotence(self) -> None:
        raw = {"num_hidden_layers": 6, "sliding_window_pattern": 3}
        first = gemma3_config(raw)
        assert first["layer_types"] == [SLIDING, SLIDING, FULL, SLIDING, SLIDING, FULL]
        assert first["rope_theta"] == THETA
        assert first["rope_local_base_freq"] == LOCAL_THETA
        assert first["head_dim"] == DEFAULT_HEAD_DIM
        assert first["tie_word_embeddings"] is True
        assert first["rms_norm_eps"] == 1e-6
        assert gemma3_config(first) == first

    @pytest.mark.parametrize("bad_layers", [True, False, -1, MAX_LAYERS + 1, "6"])
    def test_gemma3_config_ignores_invalid_layer_counts_without_oom(self, bad_layers: Any) -> None:
        out = gemma3_config({"num_hidden_layers": bad_layers})
        assert out["layer_types"] is None

    @pytest.mark.parametrize("bad_pattern", [0, -2, True, False, "6"])
    def test_gemma3_config_ignores_invalid_sliding_pattern(self, bad_pattern: Any) -> None:
        out = gemma3_config({"num_hidden_layers": 4, "sliding_window_pattern": bad_pattern})
        assert out["layer_types"] is None

    def test_gemma3_config_preserves_explicit_zero_head_dim_instead_of_silently_defaulting(self) -> None:
        out = gemma3_config({"head_dim": 0})
        assert out["head_dim"] == 0
        out_none = gemma3_config({"head_dim": None})
        assert out_none["head_dim"] == DEFAULT_HEAD_DIM

    def test_gemma3_config_rejects_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            gemma3_config("not-a-dict")  # type: ignore[arg-type]


class TestGemma3Check:
    def test_valid_config_passes(self) -> None:
        gemma3_check(_valid_config())
        gemma3_check(_valid_config(rope_scaling={"rope_type": "linear", "factor": 8.0}))

    def test_rejects_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            gemma3_check(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_scaling", ["linear", [8.0], 8])
    def test_rejects_malformed_rope_scaling_type(self, bad_scaling: Any) -> None:
        with pytest.raises(ValueError, match="not a mapping"):
            gemma3_check(_valid_config(rope_scaling=bad_scaling))

    def test_rejects_unsupported_rope_scaling_kind_and_local_scaling(self) -> None:
        with pytest.raises(ValueError, match="RoPE scaling of the yarn kind"):
            gemma3_check(_valid_config(rope_scaling={"rope_type": "yarn", "factor": 2.0}))
        with pytest.raises(ValueError, match="sliding-attention layers"):
            gemma3_check(_valid_config(local_rope_scaling={"rope_type": "linear", "factor": 2.0}))

    @pytest.mark.parametrize("bad_scalar", [True, False, 0, -4, None, float("nan"), float("inf"), "8"])
    def test_rejects_invalid_query_pre_attn_scalar(self, bad_scalar: Any) -> None:
        with pytest.raises(ValueError, match="query_pre_attn_scalar"):
            gemma3_check(_valid_config(query_pre_attn_scalar=bad_scalar))

    def test_accepts_custom_query_pre_attn_scalar_and_computes_scale(self) -> None:
        gemma3_check(_valid_config(head_dim=128, query_pre_attn_scalar=168))
        assert gemma3_scale(_valid_config(head_dim=128, query_pre_attn_scalar=168)) == pytest.approx(math.sqrt(128 / 168))
        assert gemma3_scale(_valid_config(head_dim=128, query_pre_attn_scalar=128)) == 1.0
        assert gemma3_scale(_valid_config(head_dim=128)) == 1.0
        for bad in (0, -1, None, True, float("nan"), "168"):
            with pytest.raises(ValueError, match="query_pre_attn_scalar"):
                gemma3_scale(_valid_config(head_dim=128, query_pre_attn_scalar=bad))

    def test_rejects_missing_or_zero_head_size(self) -> None:
        with pytest.raises(ValueError, match="num_attention_heads must be a positive integer"):
            gemma3_check(_valid_config(head_dim=None, num_attention_heads=0))
        missing_hidden = _valid_config(head_dim=None)
        del missing_hidden["hidden_size"]
        with pytest.raises(ValueError, match="cannot be determined|hidden_size"):
            gemma3_check(missing_hidden)
        with pytest.raises(ValueError, match="positive"):
            gemma3_check(_valid_config(head_dim=0, hidden_size=0, num_attention_heads=4))


class TestPrefixAndSources:
    def test_gemma3_prefix_variants_and_non_container_guard(self) -> None:
        assert gemma3_prefix({"language_model.model.embed_tokens.weight"}) == "language_model.model."
        assert gemma3_prefix({"model.language_model.embed_tokens.weight"}) == "model.language_model."
        assert gemma3_prefix({"model.embed_tokens.weight"}) == "model."
        assert gemma3_prefix(set()) == "model."
        with pytest.raises(TypeError, match="container of tensor names"):
            gemma3_prefix(None)  # type: ignore[arg-type]

    def test_gemma3_sources_normal_shared_and_unshared(self) -> None:
        dims_shared = SimpleNamespace(dim=16, n_heads=4, n_kv_heads=2, shared=True)
        src = gemma3_sources(dims_shared, "model.", 0)
        assert src["token_embedding_table"] == ("model.embed_tokens.weight", ("scale", 4.0))
        assert src["rms_final_weight"] == ("model.norm.weight", (("one",), ("scale", 0.25)))

        dims_unshared = SimpleNamespace(dim=16, n_heads=4, n_kv_heads=2, shared=False)
        src_unshared = gemma3_sources(dims_unshared, "model.language_model.", 0)
        assert src_unshared["rms_final_weight"] == ("model.language_model.norm.weight", ("one",))

    @pytest.mark.parametrize("bad_dim", [0, -16, float("nan"), float("inf"), True, "16"])
    def test_gemma3_sources_rejects_invalid_dim(self, bad_dim: Any) -> None:
        dims = SimpleNamespace(dim=bad_dim, n_heads=4, n_kv_heads=2, shared=True)
        with pytest.raises(ValueError, match="d.dim must be a positive finite number"):
            gemma3_sources(dims, "model.", 0)

    @pytest.mark.parametrize("bad_heads", [0, -1, True, 2.5, "4"])
    def test_gemma3_sources_rejects_invalid_head_counts(self, bad_heads: Any) -> None:
        with pytest.raises(ValueError, match="d.n_heads must be a positive int"):
            gemma3_sources(SimpleNamespace(dim=16, n_heads=bad_heads, n_kv_heads=2, shared=True), "model.", 0)
        with pytest.raises(ValueError, match="d.n_kv_heads must be a positive int"):
            gemma3_sources(SimpleNamespace(dim=16, n_heads=4, n_kv_heads=bad_heads, shared=True), "model.", 0)

    def test_gemma3_sources_rejects_non_string_prefix(self) -> None:
        dims = SimpleNamespace(dim=16, n_heads=4, n_kv_heads=2, shared=True)
        with pytest.raises(TypeError, match="prefix must be str"):
            gemma3_sources(dims, None, 0)  # type: ignore[arg-type]


class TestGgufAndAgreement:
    def test_gemma3_gguf_config_normal_and_list_pattern(self) -> None:
        cfg = gemma3_gguf_config(_gguf_key(_valid_gguf_values()), {})
        assert cfg["layer_types"] == [SLIDING, FULL, SLIDING, FULL]
        assert cfg["hidden_activation"] == "gelu_pytorch_tanh"
        assert "hidden_act" not in cfg
        assert cfg["rope_theta"] == THETA
        assert cfg["rope_local_base_freq"] == LOCAL_THETA

        assert cfg["query_pre_attn_scalar"] == 8

        cfg_list = gemma3_gguf_config(
            _gguf_key(_valid_gguf_values(**{"attention.sliding_window_pattern": [True, False, True]})),
            {},
        )
        assert cfg_list["layer_types"] == [SLIDING, FULL, SLIDING]

        cfg_27b = gemma3_gguf_config(
            _gguf_key(_valid_gguf_values(
                block_count=62,
                embedding_length=5376,
                **{"attention.head_count": 32, "attention.head_count_kv": 16, "attention.key_length": 128},
            )),
            {},
        )
        assert cfg_27b["head_dim"] == 128
        assert cfg_27b["query_pre_attn_scalar"] == 168

        with pytest.raises(ValueError, match="62-layer query_pre_attn_scalar"):
            gemma3_gguf_config(
                _gguf_key(_valid_gguf_values(block_count=62, embedding_length=0)),
                {},
            )

    def test_gemma3_gguf_config_rejects_non_callable_key(self) -> None:
        with pytest.raises(TypeError, match="key must be callable"):
            gemma3_gguf_config("not-callable", {})  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_pattern", [0, -3, True, "6", None])
    def test_gemma3_gguf_config_rejects_corrupted_sliding_pattern(self, bad_pattern: Any) -> None:
        vals = _valid_gguf_values(**{"attention.sliding_window_pattern": bad_pattern})
        with pytest.raises(ValueError, match="sliding_window_pattern"):
            gemma3_gguf_config(_gguf_key(vals), {})

    @pytest.mark.parametrize("bad_layers", [-1, True, MAX_LAYERS + 1, "4"])
    def test_gemma3_gguf_config_rejects_corrupted_block_count(self, bad_layers: Any) -> None:
        vals = _valid_gguf_values(block_count=bad_layers)
        with pytest.raises(ValueError, match="block_count"):
            gemma3_gguf_config(_gguf_key(vals), {})

    @pytest.mark.parametrize("bad_freq", [0.0, -10.0, float("nan"), float("inf"), None, "bad", True])
    def test_gemma3_gguf_config_rejects_corrupted_rope_frequencies(self, bad_freq: Any) -> None:
        with pytest.raises(ValueError, match="rope.freq_base"):
            gemma3_gguf_config(_gguf_key(_valid_gguf_values(**{"rope.freq_base": bad_freq})), {})
        with pytest.raises(ValueError, match="rope.freq_base_swa"):
            gemma3_gguf_config(_gguf_key(_valid_gguf_values(**{"rope.freq_base_swa": bad_freq})), {})

    def test_gemma3_gguf_marks_and_family_records(self) -> None:
        marks = gemma3_gguf_marks({})
        assert set(marks) == set(GEMMA3_NORMS)
        assert all(v == {"done": "one"} for v in marks.values())
        with pytest.raises(TypeError, match="config must be a mapping"):
            gemma3_gguf_marks(None)  # type: ignore[arg-type]

        assert GEMMA3.arch == "gemma3"
        assert GEMMA3_WHOLE.renamed is True
        assert GEMMA3_WHOLE.gguf is None

    def test_linear_scaling_and_agrees_guards(self) -> None:
        assert linear_scaling({}) is None
        assert linear_scaling({"rope_scaling": {"rope_type": "linear", "factor": 8.0}}) == ("linear", 8.0)

        with pytest.raises(TypeError, match="config must be a mapping"):
            linear_scaling(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="not a mapping"):
            linear_scaling({"rope_scaling": "linear"})
        for bad_factor in (None, "8", math.nan, math.inf, True):
            with pytest.raises(ValueError, match="not a finite number"):
                linear_scaling({"rope_scaling": {"rope_type": "linear", "factor": bad_factor}})

        cfg = _valid_config()
        agreements = gemma3_agrees(cfg, cfg)
        assert len(agreements) == 3
        with pytest.raises(TypeError, match="own must be a mapping"):
            gemma3_agrees(None, cfg)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="config must be a mapping"):
            gemma3_agrees(cfg, None)  # type: ignore[arg-type]
