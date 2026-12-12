"""Unit tests for T1531: convert/families/stablelm.py strict types, boundary guards, and malformed-input resilience."""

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
        "use_parallel_residual": True,
        "attention.layer_norm_epsilon": 1e-5,
    }
    meta.update(overrides)
    return meta


@pytest.mark.parametrize("bad_cfg", [None, [], "invalid", 123])
def test_stablelm_functions_reject_non_mapping_config(bad_cfg: Any) -> None:
    with pytest.raises(TypeError, match="mapping"):
        stablelm_names(bad_cfg)
    with pytest.raises(TypeError, match="mapping"):
        stablelm_check(bad_cfg)
    with pytest.raises(TypeError, match="mapping"):
        stablelm_agrees(bad_cfg, _valid_config())
    with pytest.raises(TypeError, match="mapping"):
        stablelm_agrees(_valid_config(), bad_cfg)
    assert STABLELM.options is not None
    with pytest.raises(TypeError, match="mapping"):
        STABLELM.options(bad_cfg)


def test_stablelm_names_defaults_and_malformed_values() -> None:
    norm = stablelm_names(_valid_config())
    assert norm["rotary_pct"] == 0.25
    assert norm["rms_norm_eps"] == 1e-5
    assert norm["tie_word_embeddings"] is False

    # Boundary rotary_pct values (0.0 and 1.0) are accepted by stablelm_names
    assert stablelm_names(_valid_config(rotary_pct=0.0))["rotary_pct"] == 0.0
    assert stablelm_names(_valid_config(rotary_pct=1.0))["rotary_pct"] == 1.0

    # Invalid rotary_pct / partial_rotary_factor rejected
    for bad_rotary in (-0.1, 1.1, float("nan"), float("inf"), True, "0.25"):
        with pytest.raises(ValueError, match="rotary_pct"):
            stablelm_names(_valid_config(rotary_pct=bad_rotary))

    # Invalid layer_norm_eps rejected
    for bad_eps in (0.0, -1e-5, float("nan"), float("inf"), True, "1e-5"):
        with pytest.raises(ValueError, match="layer_norm_eps"):
            stablelm_names(_valid_config(layer_norm_eps=bad_eps))


def test_stablelm_check_refusals_and_valid_config() -> None:
    norm = stablelm_names(_valid_config())
    stablelm_check(norm)

    with pytest.raises(ValueError, match="not silu"):
        stablelm_check({**norm, "hidden_act": "gelu"})

    with pytest.raises(ValueError, match="QK LayerNorm"):
        stablelm_check({**norm, "use_qk_norm": True})
    with pytest.raises(ValueError, match="QK LayerNorm"):
        stablelm_check({**norm, "qk_layernorm": True})

    with pytest.raises(ValueError, match="rotates none"):
        stablelm_check(stablelm_names(_valid_config(rotary_pct=0.0)))


def test_stablelm_sources_valid_and_invalid_dims() -> None:
    sources = stablelm_sources(SimpleNamespace(n_heads=8, n_kv_heads=2), "", 16)
    assert sources["wq"] == ("model.layers.{}.self_attn.q_proj.weight", ("heads", 1, 0, 8, 16))
    assert sources["wk"] == ("model.layers.{}.self_attn.k_proj.weight", ("heads", 1, 0, 2, 16))
    assert sources["bq"] == ("model.layers.{}.self_attn.q_proj.bias", ("heads", 1, 0, 8, 16))

    for bad_dims in (
        SimpleNamespace(n_heads=0, n_kv_heads=2),
        SimpleNamespace(n_heads=True, n_kv_heads=2),
        SimpleNamespace(n_heads=8, n_kv_heads=-1),
        SimpleNamespace(n_heads=8, n_kv_heads=False),
        SimpleNamespace(n_heads=8),
    ):
        with pytest.raises(ValueError, match="Invalid n_"):
            stablelm_sources(bad_dims, "", 16)  # type: ignore[arg-type]

    for bad_rotary in (-2, True, "16", 4.5):
        with pytest.raises(ValueError, match="Invalid rotary dim"):
            stablelm_sources(SimpleNamespace(n_heads=4, n_kv_heads=2), "", bad_rotary)  # type: ignore[arg-type]


def test_stablelm_gguf_config_valid_and_corrupted_metadata() -> None:
    tensors: dict[str, Any] = {"token_embd.weight": object()}
    cfg = stablelm_gguf_config(_make_gguf_key(_valid_gguf_meta()), tensors)
    assert cfg["hidden_size"] == 128
    assert cfg["partial_rotary_factor"] == pytest.approx(0.25)
    assert cfg["use_parallel_residual"] is True
    assert cfg["tie_word_embeddings"] is True

    # Untied when output.weight is present
    cfg_untied = stablelm_gguf_config(_make_gguf_key(_valid_gguf_meta()), {**tensors, "output.weight": object()})
    assert cfg_untied["tie_word_embeddings"] is False

    # Missing dim/heads yields partial_rotary_factor=None without ZeroDivisionError
    cfg_missing = stablelm_gguf_config(
        _make_gguf_key(_valid_gguf_meta(**{"embedding_length": None, "attention.head_count": None})),
        tensors,
    )
    assert cfg_missing["partial_rotary_factor"] is None

    # Non-callable key or non-mapping tensors
    with pytest.raises(TypeError, match="callable"):
        stablelm_gguf_config("bad", tensors)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        stablelm_gguf_config(_make_gguf_key(_valid_gguf_meta()), ["not-a-dict"])  # type: ignore[arg-type]

    # Corrupted dimensions / head_count / head_count_kv / rope.dimension_count
    for bad_meta, pattern in [
        (_valid_gguf_meta(embedding_length=0), "embedding_length"),
        (_valid_gguf_meta(embedding_length=-128), "embedding_length"),
        (_valid_gguf_meta(embedding_length=True), "embedding_length"),
        (_valid_gguf_meta(**{"attention.head_count": 0}), "head_count"),
        (_valid_gguf_meta(**{"attention.head_count": -4}), "head_count"),
        (_valid_gguf_meta(**{"attention.head_count_kv": 0}), "head_count_kv"),
        (_valid_gguf_meta(**{"embedding_length": 4, "attention.head_count": 8}), "divisible"),
        (_valid_gguf_meta(**{"embedding_length": 130, "attention.head_count": 4}), "divisible"),
        (_valid_gguf_meta(**{"rope.dimension_count": -1}), "rope.dimension_count"),
        (_valid_gguf_meta(**{"rope.dimension_count": 33}), "rope.dimension_count"),
        (_valid_gguf_meta(**{"rope.dimension_count": True}), "rope.dimension_count"),
        (_valid_gguf_meta(**{"rope.freq_base": 0.0}), "rope.freq_base"),
        (_valid_gguf_meta(**{"rope.freq_base": float("nan")}), "rope.freq_base"),
        (_valid_gguf_meta(**{"rope.freq_base": True}), "rope.freq_base"),
        (_valid_gguf_meta(**{"attention.layer_norm_epsilon": 0.0}), "layer_norm_epsilon"),
        (_valid_gguf_meta(**{"attention.layer_norm_epsilon": float("inf")}), "layer_norm_epsilon"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            stablelm_gguf_config(_make_gguf_key(bad_meta), tensors)


def test_stablelm_agrees_and_family_options() -> None:
    norm = stablelm_names(_valid_config(use_parallel_residual=True))
    agreements = stablelm_agrees(norm, norm)
    assert any(label == "number of rotated values of a head" and a == b == 8 for label, a, b in agreements)
    assert ("parallel residual", True, True) in agreements
    assert STABLELM.options is not None
    assert STABLELM.options(norm) == {"parallel_residual": True}
