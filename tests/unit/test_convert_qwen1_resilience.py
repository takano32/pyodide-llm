"""T1526: Resilience, boundary, and malformed-input unit tests for convert.families.qwen1."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from convert.families import qwen1 as qwen1_mod
from convert.families.qwen1 import (
    QWEN1,
    qwen1_check,
    qwen1_config,
    qwen1_gguf_config,
    qwen1_sources,
)


def _valid_qwen1_raw_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "qwen",
        "vocab_size": 151936,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "layer_norm_epsilon": 1e-6,
        "rotary_emb_base": 10000.0,
        "seq_length": 4096,
        "no_bias": True,
        "rotary_pct": 1.0,
    }
    cfg.update(overrides)
    return cfg


class TestQwen1DescriptorAndHappyPaths:
    def test_descriptor_wiring(self) -> None:
        assert QWEN1.title == "Qwen"
        assert QWEN1.gguf == "qwen"
        assert QWEN1.before is qwen1_config
        assert QWEN1.check is qwen1_check
        assert QWEN1.sources is qwen1_sources
        assert QWEN1.gguf_config is qwen1_gguf_config
        assert QWEN1.form["bias"]({}) is True

    def test_qwen1_config_normalizes_and_is_idempotent(self) -> None:
        raw = _valid_qwen1_raw_config()
        once = qwen1_config(raw)
        assert once["intermediate_size"] == 64
        assert once["qwen1_half_ffn"] is False
        assert once["num_key_value_heads"] == 4
        assert once["rms_norm_eps"] == pytest.approx(1e-6)
        assert once["rope_theta"] == pytest.approx(10000.0)
        assert once["max_position_embeddings"] == 4096
        assert once["tie_word_embeddings"] is False
        assert once["eos_token_id"] == 151643

        twice = qwen1_config(once)
        assert twice == once

    def test_qwen1_config_defaults_and_list_eos_token_id(self) -> None:
        minimal = qwen1_config({"num_attention_heads": 8, "eos_token_id": [151643, 151645]})
        assert minimal["intermediate_size"] is None
        assert minimal["num_key_value_heads"] == 8
        assert minimal["rms_norm_eps"] == pytest.approx(1e-6)
        assert minimal["rope_theta"] == pytest.approx(10000.0)
        assert minimal["max_position_embeddings"] == 8192
        assert minimal["eos_token_id"] == [151643, 151645]

    def test_qwen1_check_accepts_valid_and_refuses_unsupported_features(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(qwen1_mod, "check", lambda _cfg: None)
        qwen1_check(qwen1_config(_valid_qwen1_raw_config()))

        with pytest.raises(ValueError, match="biases"):
            qwen1_check(qwen1_config(_valid_qwen1_raw_config(no_bias=False)))

        with pytest.raises(ValueError, match="RoPE"):
            qwen1_check(qwen1_config(_valid_qwen1_raw_config(rotary_pct=0.5)))

    def test_qwen1_sources_layout_and_slices(self) -> None:
        dims = SimpleNamespace(q_dim=64, kv_dim=32, n_heads=4, n_kv_heads=2)
        sources = qwen1_sources(dims, "transformer.", None)
        assert sources["token_embedding_table"] == ("transformer.wte.weight", None)
        assert sources["wq"] == ("transformer.h.{}.attn.c_attn.weight", (("rows", 0, 64, 128), ("permute", 4)))
        assert sources["wk"] == ("transformer.h.{}.attn.c_attn.weight", (("rows", 64, 96, 128), ("permute", 2)))
        assert sources["wv"] == ("transformer.h.{}.attn.c_attn.weight", ("rows", 96, 128, 128))
        assert sources["w1"] == ("transformer.h.{}.mlp.w2.weight", None)
        assert sources["w2"] == ("transformer.h.{}.mlp.c_proj.weight", None)
        assert sources["w3"] == ("transformer.h.{}.mlp.w1.weight", None)
        assert sources["wcls"] == ("lm_head.weight", None)

    def test_qwen1_gguf_config_happy_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(qwen1_mod, "gguf_config", lambda _k, _t: {"hidden_size": 64})
        cfg = qwen1_gguf_config(lambda _name, default=None: default, {})
        assert cfg == {
            "hidden_size": 64,
            "qwen1_half_ffn": False,
            "no_bias": True,
            "rotary_pct": 1.0,
        }


class TestQwen1MalformedInputsAndGuards:
    @pytest.mark.parametrize("bad_config", [None, [], "bad", 42])
    def test_rejects_non_mapping_config(self, bad_config: Any) -> None:
        with pytest.raises(TypeError, match="expected a mapping"):
            qwen1_config(bad_config)
        with pytest.raises(TypeError, match="expected a mapping"):
            qwen1_check(bad_config)

    @pytest.mark.parametrize("bad_inter", [0, 1, -16, True, False, 1.5, "abc", []])
    def test_rejects_invalid_intermediate_size(self, bad_inter: Any) -> None:
        with pytest.raises(ValueError, match="intermediate_size"):
            qwen1_config(_valid_qwen1_raw_config(intermediate_size=bad_inter))

    @pytest.mark.parametrize("field", ["qwen1_half_ffn", "tie_word_embeddings"])
    @pytest.mark.parametrize("bad_bool", ["true", 2, -1, []])
    def test_rejects_invalid_boolean_fields(self, field: str, bad_bool: Any) -> None:
        with pytest.raises(ValueError, match=field):
            qwen1_config(_valid_qwen1_raw_config(**{field: bad_bool}))

    @pytest.mark.parametrize("field", ["layer_norm_epsilon", "rotary_emb_base"])
    @pytest.mark.parametrize("bad_float", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, "bad"])
    def test_rejects_invalid_positive_floats(self, field: str, bad_float: Any) -> None:
        with pytest.raises(ValueError):
            qwen1_config(_valid_qwen1_raw_config(**{field: bad_float}))

    @pytest.mark.parametrize("field", ["seq_length", "num_attention_heads", "num_key_value_heads"])
    @pytest.mark.parametrize("bad_int", [0, -4, True, 1.5, "bad"])
    def test_rejects_invalid_positive_ints(self, field: str, bad_int: Any) -> None:
        with pytest.raises(ValueError):
            qwen1_config(_valid_qwen1_raw_config(**{field: bad_int}))

    @pytest.mark.parametrize("bad_eos", [-1, True, [], [1, -2], [True], "151643", {}])
    def test_rejects_invalid_eos_token_id(self, bad_eos: Any) -> None:
        with pytest.raises(ValueError, match="eos_token_id"):
            qwen1_config(_valid_qwen1_raw_config(eos_token_id=bad_eos))

    @pytest.mark.parametrize("bad_rotary", [float("nan"), float("inf"), True, "bad"])
    def test_qwen1_check_rejects_corrupted_rotary_pct(
        self, monkeypatch: pytest.MonkeyPatch, bad_rotary: Any
    ) -> None:
        monkeypatch.setattr(qwen1_mod, "check", lambda _cfg: None)
        with pytest.raises(ValueError, match="rotary_pct"):
            qwen1_check({"no_bias": True, "rotary_pct": bad_rotary})

    def test_qwen1_check_rejects_non_bool_no_bias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(qwen1_mod, "check", lambda _cfg: None)
        with pytest.raises(ValueError, match="no_bias"):
            qwen1_check({"no_bias": "false", "rotary_pct": 1.0})

    def test_qwen1_sources_rejects_missing_or_invalid_dims(self) -> None:
        with pytest.raises(TypeError, match="missing required attribute"):
            qwen1_sources(SimpleNamespace(q_dim=64), "", None)  # type: ignore[arg-type]

        for attr in ("q_dim", "kv_dim", "n_heads", "n_kv_heads"):
            for bad in (0, -4, True, "4"):
                kwargs: dict[str, Any] = {"q_dim": 64, "kv_dim": 32, "n_heads": 4, "n_kv_heads": 2}
                kwargs[attr] = bad
                with pytest.raises(ValueError, match=f"dims.{attr}"):
                    qwen1_sources(SimpleNamespace(**kwargs), "", None)

    def test_qwen1_gguf_config_rejects_invalid_key_or_corrupted_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(TypeError, match="callable"):
            qwen1_gguf_config("not_callable", {})  # type: ignore[arg-type]

        monkeypatch.setattr(qwen1_mod, "gguf_config", lambda _k, _t: "corrupted")
        with pytest.raises(TypeError, match="expected dict"):
            qwen1_gguf_config(lambda _name, default=None: default, {})
