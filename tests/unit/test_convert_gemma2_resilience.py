"""tests/unit/test_convert_gemma2_resilience.py (T1514): Resilience & boundary tests for convert.families.gemma2."""

from __future__ import annotations

import math
from typing import Any

import pytest
from convert.families.gemma2 import (
    HEAD,
    LOGITS_CAP,
    MAX_LAYERS,
    SCORES_CAP,
    THETA,
    WINDOW,
    gemma2_after,
    gemma2_agrees,
    gemma2_check,
    gemma2_config,
    gemma2_gguf_config,
    gemma2_gguf_marks,
    gemma2_options,
    gemma2_scale,
    gemma2_sources,
)


def _valid_config(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model_type": "gemma2",
        "num_hidden_layers": 4,
        "hidden_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sliding_window": 4096,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_bias": False,
        "query_pre_attn_scalar": 128,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("bad_cfg", [None, "not-a-dict", 123, ["a", "b"]])
def test_non_mapping_configs_are_rejected(bad_cfg: Any) -> None:
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_config(bad_cfg)
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_after(bad_cfg)
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_check(bad_cfg)
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_scale(bad_cfg)
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_options(bad_cfg)
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_gguf_marks(bad_cfg)
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_agrees(bad_cfg, _valid_config())
    with pytest.raises(ValueError, match="not a mapping"):
        gemma2_agrees(_valid_config(), bad_cfg)


def test_gemma2_config_defaults_and_layer_bounds() -> None:
    cfg = gemma2_config({"num_hidden_layers": 4})
    assert cfg["layer_types"] == ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    assert cfg["sliding_window"] == WINDOW
    assert cfg["head_dim"] == HEAD
    assert cfg["query_pre_attn_scalar"] == HEAD
    assert cfg["attn_logit_softcapping"] == SCORES_CAP
    assert cfg["final_logit_softcapping"] == LOGITS_CAP
    assert gemma2_after(cfg)["rope_local_base_freq"] == THETA

    # bool or negative num_hidden_layers must not silently synthesize layer_types
    assert gemma2_config({"num_hidden_layers": True})["layer_types"] is None
    assert gemma2_config({"num_hidden_layers": -3})["layer_types"] is None

    # Excessive layer count is refused before allocating a huge list
    with pytest.raises(ValueError, match="too many layers"):
        gemma2_config({"num_hidden_layers": MAX_LAYERS + 1})


def test_gemma2_check_accepts_valid_normalized_config() -> None:
    cfg = gemma2_after(gemma2_config(_valid_config()))
    gemma2_check(cfg)


@pytest.mark.parametrize("bad_act", ["silu", "gelu", None, 42, True])
def test_gemma2_check_rejects_invalid_activation(bad_act: Any) -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(hidden_activation=bad_act)))
    with pytest.raises(ValueError, match="not gelu_pytorch_tanh"):
        gemma2_check(cfg)


@pytest.mark.parametrize("bad_bias", [True, 1, "yes"])
def test_gemma2_check_rejects_attention_bias(bad_bias: Any) -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(attention_bias=bad_bias)))
    with pytest.raises(ValueError, match="biases"):
        gemma2_check(cfg)


@pytest.mark.parametrize("bad_head_dim", [0, -16, True, 128.5, "128"])
def test_gemma2_check_rejects_invalid_head_dim(bad_head_dim: Any) -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(head_dim=bad_head_dim)))
    with pytest.raises(ValueError, match="head_dim"):
        gemma2_check(cfg)


@pytest.mark.parametrize("bad_eps", [0, -1e-6, float("nan"), float("inf"), True, "1e-6"])
def test_gemma2_check_rejects_invalid_rms_norm_eps(bad_eps: Any) -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(rms_norm_eps=bad_eps)))
    with pytest.raises(ValueError, match="rms_norm_eps"):
        gemma2_check(cfg)


@pytest.mark.parametrize("field", ["attn_logit_softcapping", "final_logit_softcapping"])
@pytest.mark.parametrize("bad_val", [0, -5.0, float("nan"), float("inf"), float("-inf"), True, "50"])
def test_gemma2_check_rejects_invalid_softcaps(field: str, bad_val: Any) -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(**{field: bad_val})))
    with pytest.raises(ValueError, match=field):
        gemma2_check(cfg)


@pytest.mark.parametrize("bad_scalar", [None, 0, -224, float("nan"), float("inf"), True, "224"])
def test_gemma2_check_rejects_invalid_query_pre_attn_scalar(bad_scalar: Any) -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(query_pre_attn_scalar=bad_scalar)))
    with pytest.raises(ValueError, match="query_pre_attn_scalar"):
        gemma2_check(cfg)


def test_gemma2_scale_valid_and_malformed_inputs() -> None:
    assert gemma2_scale({}) == pytest.approx(1.0)
    assert gemma2_scale({"head_dim": 256, "query_pre_attn_scalar": 224}) == pytest.approx(math.sqrt(256 / 224))

    for bad in (0, -1, float("nan"), float("inf"), True, "256"):
        with pytest.raises(ValueError, match="head_dim"):
            gemma2_scale({"head_dim": bad, "query_pre_attn_scalar": 256})
        with pytest.raises(ValueError, match="query_pre_attn_scalar"):
            gemma2_scale({"head_dim": 256, "query_pre_attn_scalar": bad})


def test_gemma2_options_valid_and_malformed_softcaps() -> None:
    cfg = gemma2_after(gemma2_config(_valid_config(attn_logit_softcapping=None, final_logit_softcapping=None)))
    opts = gemma2_options(cfg)
    assert "softcap" not in opts
    assert "score_softcap" not in opts

    for field in ("attn_logit_softcapping", "final_logit_softcapping"):
        for bad in (0, -10.0, float("nan"), float("inf"), True, "30"):
            bad_cfg = gemma2_after(gemma2_config(_valid_config(**{field: bad})))
            with pytest.raises(ValueError, match=field):
                gemma2_options(bad_cfg)


@pytest.mark.parametrize("bad_prefix", [None, 123, ["model."]])
def test_gemma2_sources_rejects_non_string_prefix(bad_prefix: Any) -> None:
    with pytest.raises(ValueError, match="prefix"):
        gemma2_sources(object(), bad_prefix, 0)


@pytest.mark.parametrize("bad_rotary", [-1, True, 1.5, "64"])
def test_gemma2_sources_rejects_invalid_rotary(bad_rotary: Any) -> None:
    with pytest.raises(ValueError, match="rotary"):
        gemma2_sources(object(), "model.", bad_rotary)


def test_gemma2_gguf_config_rejects_corrupted_metadata() -> None:
    with pytest.raises(ValueError, match="not callable"):
        gemma2_gguf_config("not-callable", {})  # type: ignore[arg-type]

    def _make_key(overrides: dict[str, Any]):
        meta: dict[str, Any] = {
            "block_count": 4,
            "embedding_length": 512,
            "attention.head_count": 4,
            "attention.head_count_kv": 2,
            "feed_forward_length": 1024,
            "context_length": 4096,
            "rope.freq_base": 10000.0,
            "attention.layer_norm_rms_epsilon": 1e-6,
            "attention.key_length": 128,
            "attention.sliding_window": 4096,
        }
        meta.update(overrides)
        return lambda name, default=None: meta.get(name, default)

    for bad_layers in (-1, True, MAX_LAYERS + 1, "4"):
        with pytest.raises(ValueError, match="block_count"):
            gemma2_gguf_config(_make_key({"block_count": bad_layers}), {})

    # 46-layer 27B path must guard against zero/invalid num_attention_heads
    with pytest.raises(ValueError, match="query_pre_attn_scalar"):
        gemma2_gguf_config(_make_key({"block_count": 46, "attention.head_count": 0}), {})
