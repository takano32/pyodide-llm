"""T1527: Resilience and boundary unit tests for convert.families.qwen35."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from convert.families.qwen35 import (
    QWEN35_NORMS,
    QWEN35_TILED,
    defaults,
    language_model,
    linear,
    qwen35_agrees,
    qwen35_check,
    qwen35_gguf_config,
    qwen35_gguf_marks,
    qwen35_own,
    qwen35_prefix,
    qwen35_sources,
)


def _valid_qwen35_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "qwen3_5_text",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "vocab_size": 32000,
        "max_position_embeddings": 4096,
        "head_dim": 128,
        "rotary_pct": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "full_attention_interval": 4,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
    }
    cfg.update(overrides)
    return cfg


def test_linear_valid_and_inferred_interval() -> None:
    cfg = _valid_qwen35_config()
    assert linear(cfg) == {
        "every": 4,
        "key_heads": 4,
        "value_heads": 8,
        "key_dim": 64,
        "value_dim": 64,
        "conv": 4,
    }

    inferred = _valid_qwen35_config(
        full_attention_interval=None,
        num_hidden_layers=6,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    assert linear(inferred)["every"] == 3


@pytest.mark.parametrize(
    "bad_config",
    [
        None,
        [],
        {"full_attention_interval": 1},
        {"full_attention_interval": 0},
        {"full_attention_interval": -4},
        {"full_attention_interval": True},
        {"linear_num_key_heads": 0},
        {"linear_num_value_heads": -8},
        {"linear_key_head_dim": True},
        {"linear_conv_kernel_dim": "4"},
        {"full_attention_interval": 4, "layer_types": ["linear_attention"] * 4, "num_hidden_layers": None},
        {"full_attention_interval": 4, "layer_types": ["linear_attention"] * 4, "num_hidden_layers": True},
        {"full_attention_interval": 4, "layer_types": "linear_attention", "num_hidden_layers": 4},
        {"full_attention_interval": 4, "layer_types": ["full_attention"] * 4, "num_hidden_layers": 4},
    ],
)
def test_linear_rejects_malformed_configs(bad_config: Any) -> None:
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        linear(bad_config)


def test_language_model_unwraps_text_config_and_guards_bos() -> None:
    vlm = {"model_type": "qwen3_5", "text_config": {"hidden_size": 1024, "eos_token_id": [248044, 248045]}}
    unwrapped = language_model(vlm)
    assert unwrapped["model_type"] == "qwen3_5_text"
    assert unwrapped["bos_token_id"] == 248044

    # Bool or negative eos_token_id must not become bos_token_id
    bool_eos = language_model({"model_type": "qwen3_5", "text_config": {"eos_token_id": True}})
    assert "bos_token_id" not in bool_eos
    neg_eos = language_model({"model_type": "qwen3_5", "text_config": {"eos_token_id": -1}})
    assert "bos_token_id" not in neg_eos

    # Missing or non-mapping text_config returns original config unchanged
    plain = {"model_type": "qwen3_5"}
    assert language_model(plain) is plain

    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        language_model(None)  # type: ignore[arg-type]


def test_defaults_handles_missing_and_null_fields() -> None:
    assert defaults({}) == {"rotary_pct": 0.25, "head_dim": 256}
    assert defaults({"rotary_pct": None, "partial_rotary_factor": 0.5, "head_dim": None}) == {
        "rotary_pct": 0.5,
        "partial_rotary_factor": 0.5,
        "head_dim": 256,
    }
    assert defaults({"rotary_pct": None, "partial_rotary_factor": None}) == {
        "rotary_pct": 0.25,
        "partial_rotary_factor": None,
        "head_dim": 256,
    }

    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        defaults("bad")  # type: ignore[arg-type]


def test_qwen35_check_accepts_valid_and_rejects_boundary_violations() -> None:
    qwen35_check(_valid_qwen35_config())
    qwen35_check(_valid_qwen35_config(output_gate_type="swish"))
    qwen35_check(_valid_qwen35_config(output_gate_type=None))

    for bad in (
        None,
        _valid_qwen35_config(num_hidden_layers=3, full_attention_interval=4),
        _valid_qwen35_config(rotary_pct=0.0),
        _valid_qwen35_config(mlp_only_layers=[0]),
        _valid_qwen35_config(attn_output_gate=False),
        _valid_qwen35_config(output_gate_type="gelu"),
    ):
        with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
            qwen35_check(bad)  # type: ignore[arg-type]


def test_qwen35_prefix_and_sources_guards() -> None:
    assert qwen35_prefix({"model.language_model.embed_tokens.weight"}) == "model.language_model."
    assert qwen35_prefix({"model.embed_tokens.weight"}) == "model."
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_prefix(123)  # type: ignore[arg-type]

    dims = SimpleNamespace(n_heads=8, n_kv_heads=2)
    sources = qwen35_sources(dims, "model.", 32)
    assert sources["wq"] == ("model.layers.{}.self_attn.q_proj.weight", ("heads", 2, 0, 8, 32))
    assert sources["wk"] == ("model.layers.{}.self_attn.k_proj.weight", ("heads", 1, 0, 2, 32))

    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_sources(dims, 42, 32)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_sources(dims, "model.", -2)
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_sources(dims, "model.", True)
    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_sources(SimpleNamespace(n_heads=0, n_kv_heads=2), "model.", 32)


def test_qwen35_own_valid_and_invalid() -> None:
    assert qwen35_own("in_proj_qkv.weight") == "attn_qkv.weight"
    assert qwen35_own("dt_bias") == "ssm_dt.bias"
    assert qwen35_own("A_log") == "ssm_a"

    for bad in ("", "unknown.weight", "unknown", None, 123):
        with pytest.raises(KeyError):
            qwen35_own(bad)  # type: ignore[arg-type]


def test_qwen35_gguf_config_valid_and_malformed_metadata() -> None:
    base_meta: dict[str, Any] = {
        "embedding_length": 1024,
        "feed_forward_length": 3072,
        "block_count": 8,
        "attention.head_count": 8,
        "attention.head_count_kv": 2,
        "context_length": 4096,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "rope.freq_base": 10000.0,
        "attention.key_length": 128,
        "rope.dimension_count": 32,
        "full_attention_interval": 4,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 64,
        "ssm.group_count": 4,
        "ssm.time_step_rank": 8,
        "ssm.inner_size": 512,
    }
    tensors = {"token_embd.weight": SimpleNamespace(shape=(32000, 1024))}

    def make_key(overrides: dict[str, Any] | None = None):
        meta = {**base_meta, **(overrides or {})}
        return lambda name, default=None: meta.get(name, default)

    cfg = qwen35_gguf_config(make_key(), tensors)
    assert cfg["linear_value_head_dim"] == 64
    assert cfg["rotary_pct"] == 0.25

    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_gguf_config("not-callable", tensors)  # type: ignore[arg-type]

    for bad_overrides in (
        {"attention.key_length": 0},
        {"attention.key_length": True},
        {"ssm.time_step_rank": 0},
        {"ssm.inner_size": -64},
        {"ssm.inner_size": 500, "ssm.time_step_rank": 8},
        {"rope.dimension_count": -1},
        {"rope.dimension_count": 256},
        {"rope.dimension_count": True},
    ):
        with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
            qwen35_gguf_config(make_key(bad_overrides), tensors)

    with pytest.raises(ValueError, match=r"value heads to .* key heads"):
        qwen35_gguf_config(make_key({"ssm.group_count": 3, "ssm.time_step_rank": 8, "ssm.inner_size": 512}), tensors)


def test_qwen35_gguf_marks_and_agrees() -> None:
    untiled = qwen35_gguf_marks(_valid_qwen35_config(linear_num_key_heads=8, linear_num_value_heads=8))
    for norm in QWEN35_NORMS:
        assert untiled[norm] == {"done": "one"}
    assert "tiled" not in untiled["ssm_a"]

    tiled = qwen35_gguf_marks(_valid_qwen35_config(linear_num_key_heads=4, linear_num_value_heads=8))
    for part in QWEN35_TILED:
        assert "tiled" in tiled[qwen35_own(part)]

    with pytest.raises(ValueError, match=r"^This model cannot be converted:"):
        qwen35_gguf_marks(_valid_qwen35_config(linear_num_key_heads=3, linear_num_value_heads=8))

    cfg = _valid_qwen35_config()
    agrees = qwen35_agrees(cfg, cfg)
    assert len(agrees) == 2
    assert agrees[0][1] == agrees[0][2] == 32
    assert agrees[1][1] == agrees[1][2]
