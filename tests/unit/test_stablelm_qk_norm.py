"""Unit tests for T3126: StableLM per-head QK LayerNorm support (use_qk_norm / qk_layernorm)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.families.stablelm import (
    STABLELM,
    stablelm_agrees,
    stablelm_check,
    stablelm_gguf_config,
    stablelm_names,
    stablelm_sources,
)


def _valid_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "stablelm",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 256,
        "max_position_embeddings": 128,
        "partial_rotary_factor": 0.25,
        "layer_norm_eps": 1e-5,
        "hidden_act": "silu",
        "use_parallel_residual": False,
    }
    cfg.update(overrides)
    return cfg


def _make_gguf_key(meta: dict[str, Any]) -> Any:
    def _key(name: str, default: Any = None) -> Any:
        return meta.get(name, default)

    return _key


def _valid_gguf_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "embedding_length": 128,
        "feed_forward_length": 256,
        "block_count": 2,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "context_length": 128,
        "rope.freq_base": 10000.0,
        "rope.dimension_count": 8,
        "use_parallel_residual": False,
        "attention.layer_norm_epsilon": 1e-5,
    }
    meta.update(overrides)
    return meta


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, False),
        ({"use_qk_norm": False}, False),
        ({"qk_layernorm": False}, False),
        ({"use_qk_norm": True}, True),
        ({"qk_layernorm": True}, True),
        ({"use_qk_norm": False, "qk_layernorm": True}, True),
        ({"use_qk_norm": True, "qk_layernorm": False}, True),
    ],
)
def test_stablelm_names_and_check_qk_norm_flags(overrides: dict[str, Any], expected: bool) -> None:
    norm = stablelm_names(_valid_config(**overrides))
    assert norm["use_qk_norm"] is expected
    assert norm["rotary_pct"] == 0.25
    assert norm["rms_norm_eps"] == 1e-5
    stablelm_check(norm)


def test_stablelm_sources_include_qk_norm_and_preserve_existing_entries() -> None:
    sources = stablelm_sources(SimpleNamespace(n_heads=8, n_kv_heads=2), "", 16)
    assert sources["q_norm"] == ("model.layers.{}.self_attn.q_norm.weight", ("heads", 1, 0, 1, 16))
    assert sources["k_norm"] == ("model.layers.{}.self_attn.k_norm.weight", ("heads", 1, 0, 1, 16))
    assert sources["wq"] == ("model.layers.{}.self_attn.q_proj.weight", ("heads", 1, 0, 8, 16))
    assert sources["wk"] == ("model.layers.{}.self_attn.k_proj.weight", ("heads", 1, 0, 2, 16))
    assert sources["bq"] == ("model.layers.{}.self_attn.q_proj.bias", ("heads", 1, 0, 8, 16))
    assert sources["bk"] == ("model.layers.{}.self_attn.k_proj.bias", ("heads", 1, 0, 2, 16))
    assert sources["bv"] == ("model.layers.{}.self_attn.v_proj.bias", None)

    assert STABLELM.gguf_names is not None
    _, _, layer_map = STABLELM.gguf_names
    assert layer_map["attn_q_norm"] == "self_attn.q_norm"
    assert layer_map["attn_k_norm"] == "self_attn.k_norm"


def test_stablelm_found_detects_qk_norm_and_bias_independently() -> None:
    assert STABLELM.found is not None
    assert STABLELM.found({}) == {"bias": False, "qk_norm": False}
    assert STABLELM.found({"model.layers.0.self_attn.q_proj.bias": object()}) == {"bias": True, "qk_norm": False}
    assert STABLELM.found({"model.layers.0.self_attn.q_norm.weight": object()}) == {"bias": False, "qk_norm": True}
    assert STABLELM.found(
        {
            "model.layers.0.self_attn.q_proj.bias": object(),
            "model.layers.0.self_attn.q_norm.weight": object(),
        }
    ) == {"bias": True, "qk_norm": True}


def test_stablelm_gguf_config_and_agrees_for_qk_norm() -> None:
    key = _make_gguf_key(_valid_gguf_meta())
    cfg_no_norm = stablelm_gguf_config(key, {"token_embd.weight": object()})
    cfg_with_norm = stablelm_gguf_config(
        key,
        {"token_embd.weight": object(), "blk.0.attn_q_norm.weight": object()},
    )
    assert cfg_no_norm["use_qk_norm"] is False
    assert cfg_with_norm["use_qk_norm"] is True

    ref_on = stablelm_names(_valid_config(use_qk_norm=True))
    ref_alias = stablelm_names(_valid_config(qk_layernorm=True))
    ref_off = stablelm_names(_valid_config(use_qk_norm=False))

    assert ("QK LayerNorm", True, True) in stablelm_agrees(cfg_with_norm, ref_on)
    assert ("QK LayerNorm", True, True) in stablelm_agrees(cfg_with_norm, ref_alias)
    assert ("QK LayerNorm", False, False) in stablelm_agrees(cfg_no_norm, ref_off)
    assert ("QK LayerNorm", False, True) in stablelm_agrees(cfg_no_norm, ref_on)


@pytest.mark.parametrize("field", ["use_qk_norm", "qk_layernorm"])
@pytest.mark.parametrize("bad_value", [1, 0, "true", [], {}])
def test_stablelm_invalid_qk_norm_flag_rejected(field: str, bad_value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        stablelm_names(_valid_config(**{field: bad_value}))
    with pytest.raises(ValueError, match=field):
        stablelm_check(_valid_config(**{field: bad_value}))


def test_stablelm_invalid_dims_and_config_still_rejected() -> None:
    with pytest.raises(ValueError, match="not silu"):
        stablelm_check(stablelm_names(_valid_config(use_qk_norm=True, hidden_act="gelu")))
    with pytest.raises(ValueError, match="rotates none"):
        stablelm_check(stablelm_names(_valid_config(use_qk_norm=True, rotary_pct=0.0)))
    with pytest.raises(ValueError, match="Invalid n_heads"):
        stablelm_sources(SimpleNamespace(n_heads=0, n_kv_heads=2), "", 8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid rotary dim"):
        stablelm_sources(SimpleNamespace(n_heads=4, n_kv_heads=2), "", -2)
