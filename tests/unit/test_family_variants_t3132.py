"""T3132: activation and bias variant validation for gemma2, gpt2/neox, and internlm2."""

from __future__ import annotations

from typing import Any

import pytest
from convert.families.gemma2 import gemma2_after, gemma2_check, gemma2_config
from convert.families.gpt2 import gpt2_check, neox_check
from convert.families.internlm2 import internlm2_check


def _gemma2_cfg(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model_type": "gemma2",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "query_pre_attn_scalar": 64,
        "sliding_window": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
    }
    base.update(overrides)
    return gemma2_after(gemma2_config(base))


def _gpt2_cfg(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"num_attention_heads": 4}
    base.update(overrides)
    return base


def _neox_cfg(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "rotary_pct": 0.25,
    }
    base.update(overrides)
    return base


def _internlm2_cfg(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"hidden_act": "silu"}
    base.update(overrides)
    return base


@pytest.mark.parametrize("activation", ["gelu_pytorch_tanh", "gelu_new", "gelu_fast"])
def test_gemma2_allows_tanh_gelu_variants(activation: str) -> None:
    gemma2_check(_gemma2_cfg(hidden_activation=activation))


@pytest.mark.parametrize("activation", ["gelu_pytorch_tanh", "gelu_new", "gelu_fast"])
def test_gemma2_allows_hidden_act_fallback_for_tanh_gelu(activation: str) -> None:
    gemma2_check(_gemma2_cfg(hidden_act=activation))


@pytest.mark.parametrize(
    "bad_act",
    ["gelu", "quick_gelu", "silu", "relu", None, 42, True, ["gelu_pytorch_tanh"]],
)
def test_gemma2_refuses_unsupported_activations(bad_act: Any) -> None:
    with pytest.raises(ValueError, match="not gelu_pytorch_tanh"):
        gemma2_check(_gemma2_cfg(hidden_activation=bad_act))


def test_gemma2_refuses_unsupported_hidden_act_fallback() -> None:
    with pytest.raises(ValueError, match="not gelu_pytorch_tanh"):
        gemma2_check(_gemma2_cfg(hidden_act="gelu"))


@pytest.mark.parametrize("bias_key", ["attention_bias", "mlp_bias"])
@pytest.mark.parametrize("bad_value", [True, 1, "yes"])
def test_gemma2_refuses_biases(bias_key: str, bad_value: Any) -> None:
    with pytest.raises(ValueError, match="biases"):
        gemma2_check(_gemma2_cfg(**{bias_key: bad_value}))


@pytest.mark.parametrize("bias_key", ["attention_bias", "mlp_bias"])
@pytest.mark.parametrize("ok_value", [False, None])
def test_gemma2_allows_absent_or_false_biases(bias_key: str, ok_value: Any) -> None:
    gemma2_check(_gemma2_cfg(**{bias_key: ok_value}))


@pytest.mark.parametrize("activation", ["gelu_new", "gelu", "gelu_pytorch_tanh", "gelu_fast"])
def test_gpt2_allows_gelu_variants(activation: str) -> None:
    gpt2_check(_gpt2_cfg(activation_function=activation))


@pytest.mark.parametrize("bad_act", ["quick_gelu", "silu", "relu", None, 42, []])
def test_gpt2_refuses_unsupported_activations(bad_act: Any) -> None:
    with pytest.raises(ValueError, match="only GELU is supported"):
        gpt2_check(_gpt2_cfg(activation_function=bad_act))


@pytest.mark.parametrize("activation", ["gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh"])
def test_neox_allows_gelu_variants(activation: str) -> None:
    neox_check(_neox_cfg(hidden_act=activation))


@pytest.mark.parametrize("bad_act", ["quick_gelu", "silu", "relu", None, 42, []])
def test_neox_refuses_unsupported_activations(bad_act: Any) -> None:
    with pytest.raises(ValueError, match="only GELU is supported"):
        neox_check(_neox_cfg(hidden_act=bad_act))


@pytest.mark.parametrize("bias", [True, False, None])
@pytest.mark.parametrize("attn_bias", [True, False, None])
def test_internlm2_allows_optional_attention_bias(bias: bool | None, attn_bias: bool | None) -> None:
    internlm2_check(_internlm2_cfg(bias=bias, attention_bias=attn_bias, mlp_bias=False))


@pytest.mark.parametrize("bias_key", ["bias", "attention_bias"])
@pytest.mark.parametrize("bad_value", [1, "yes", []])
def test_internlm2_refuses_non_bool_attention_bias(bias_key: str, bad_value: Any) -> None:
    with pytest.raises(ValueError, match=f"{bias_key}.*not a boolean"):
        internlm2_check(_internlm2_cfg(**{bias_key: bad_value}))


@pytest.mark.parametrize("bad_mlp_bias", [True, 1, "yes"])
def test_internlm2_refuses_mlp_bias(bad_mlp_bias: Any) -> None:
    with pytest.raises(ValueError, match="biases"):
        internlm2_check(_internlm2_cfg(bias=True, mlp_bias=bad_mlp_bias))


@pytest.mark.parametrize("bad_act", ["gelu", "gelu_new", "quick_gelu", "relu", None])
def test_internlm2_refuses_non_silu_activation(bad_act: Any) -> None:
    with pytest.raises(ValueError, match="not silu"):
        internlm2_check(_internlm2_cfg(hidden_act=bad_act))
