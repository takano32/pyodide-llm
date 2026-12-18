"""T3079: Unit tests for engine/layout.py LAYOUTS extension 1:
cohere2, glm4_moe, exaone, deepseek_v2, deepseek_v3, llama4_text, rwkv7, internlm2, internlm3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.forward_plan import architecture_of, sizes_of_form
from engine.layout import (
    EVERY,
    LAYOUTS,
    PARTLY,
    RELU2,
    SILU,
    TABLE,
    WHOLE,
    Dims,
    Layout,
    file_size,
    layout_of,
    local_layers,
    placed,
    stateful_form,
    suited,
    tensor_rows,
    unturned_layers,
)

EXT1_ARCHS: tuple[str, ...] = (
    "cohere2",
    "glm4_moe",
    "exaone",
    "deepseek_v2",
    "deepseek_v3",
    "llama4_text",
    "rwkv7",
    "internlm2",
    "internlm3",
)

EXISTING_ARCHS: tuple[str, ...] = (
    "llama",
    "gpt2",
    "neox",
    "qwen35",
    "lfm2",
    "gemma3",
    "gemma4",
    "spark",
    "plamo3",
    "gemma2",
    "bitnet",
    "phi3",
    "stablelm",
    "lfm3",
    "gpt_oss",
    "cohere",
    "glm4",
    "exaone4",
    "olmo",
    "olmo2",
    "olmoe",
)

EXPECTED_FACTS: dict[str, dict[str, object]] = {
    "cohere2": {
        "rows": "cohere",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": True,
        "gated_ffn": True,
        "rotatable": False,
        "unturned": True,
        "activation": SILU,
        "local": True,
        "value_norm": False,
        "wide": False,
    },
    "glm4_moe": {
        "rows": "glm4",
        "stateful": None,
        "rope": PARTLY,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "exaone": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "deepseek_v2": {
        "rows": "llama",
        "stateful": None,
        "rope": PARTLY,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "deepseek_v3": {
        "rows": "llama",
        "stateful": None,
        "rope": PARTLY,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "llama4_text": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": True,
        "value_norm": False,
        "wide": False,
    },
    "rwkv7": {
        "rows": "gpt2",
        "stateful": None,
        "rope": None,
        "yarn_magnitude": False,
        "layer_norm": True,
        "gated_ffn": False,
        "rotatable": False,
        "unturned": False,
        "activation": RELU2,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "internlm2": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "internlm3": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
}

HEADER = [64, 128, 4, 4, 2, 320, 48]

FORMS: dict[str, dict[str, object]] = {
    "cohere2": {"arch": "cohere2", "qk_norm": True},
    "glm4_moe": {
        "arch": "glm4_moe",
        "bias": True,
        "post_norm": True,
        "qk_norm": True,
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "router": "sigmoid",
            "routed_scaling_factor": 1.0,
        },
    },
    "exaone": {"arch": "exaone"},
    "deepseek_v2": {
        "arch": "deepseek_v2",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
        },
    },
    "deepseek_v3": {
        "arch": "deepseek_v3",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "router": "sigmoid",
            "routed_scaling_factor": 2.5,
        },
    },
    "llama4_text": {
        "arch": "llama4_text",
        "qk_norm": True,
        "moe": {
            "experts": 4,
            "top_k": 1,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "router": "sigmoid",
        },
    },
    "rwkv7": {"arch": "rwkv7"},
    "internlm2": {"arch": "internlm2", "bias": True},
    "internlm3": {"arch": "internlm3"},
}


def test_all_ext1_and_existing_architectures_registered() -> None:
    for arch in EXISTING_ARCHS:
        assert arch in LAYOUTS
    for arch in EXT1_ARCHS:
        assert arch in LAYOUTS
        layout = layout_of(arch)
        assert layout is LAYOUTS[arch]
        assert isinstance(layout, Layout)
    assert len(LAYOUTS) >= len(EXISTING_ARCHS) + len(EXT1_ARCHS)


@pytest.mark.parametrize("arch", EXT1_ARCHS)
def test_layout_of_exact_facts(arch: str) -> None:
    layout = layout_of(arch)
    actual = {
        **layout._asdict(),
        "rows": layout.rows.__name__,
        "stateful": layout.stateful.name if layout.stateful is not None else None,
    }
    assert actual == EXPECTED_FACTS[arch]


def test_family_equivalences_and_distinctions() -> None:
    assert layout_of("cohere2") == layout_of("cohere")
    assert layout_of("glm4_moe") == layout_of("glm4")
    assert layout_of("exaone") == layout_of("llama")
    assert layout_of("internlm2") == layout_of("llama")
    assert layout_of("internlm3") == layout_of("llama")
    assert layout_of("deepseek_v2") == layout_of("deepseek_v3")
    assert layout_of("deepseek_v2").rope == PARTLY
    assert layout_of("llama4_text").local is True
    assert layout_of("llama4_text").unturned is True
    assert layout_of("rwkv7").rope is None
    assert layout_of("rwkv7").layer_norm is True
    assert layout_of("rwkv7").gated_ffn is False
    assert layout_of("rwkv7").activation == RELU2


@pytest.mark.parametrize("arch", EXT1_ARCHS)
def test_dims_rows_placement_and_file_size(arch: str) -> None:
    form = FORMS[arch]
    dims = Dims(HEADER, form)
    rows = tensor_rows(HEADER, form)
    assert dims.arch == arch
    assert dims.layout is layout_of(arch)
    assert dims.layers(EVERY) == list(range(HEADER[2]))

    names = [row.name for row in rows]
    assert len(names) == len(set(names))

    layout = layout_of(arch)
    has_rope_table = any(row.role == TABLE for row in rows)
    assert has_rope_table == (layout.rope is not None)
    assert ("positions" in names) == (layout.rope is None)

    for dtype in ("float32", "float16", "int8"):
        places = placed(rows, dtype)
        assert len(places) == len(rows)
        cursor = 28
        for place in places:
            assert place.offset == cursor
            cursor += place.size
        assert cursor == file_size(rows, dtype)
        assert suited(rows, dtype)


def test_family_specific_tensor_rows() -> None:
    # cohere2: single bias-free LayerNorm (no rms_ffn_weight), optional q_norm/k_norm
    cohere2_names = {row.name for row in tensor_rows(HEADER, FORMS["cohere2"])}
    assert {"rms_att_weight", "q_norm", "k_norm", "w1", "w2", "w3"} <= cohere2_names
    assert "rms_ffn_weight" not in cohere2_names
    assert not (cohere2_names & {"ln_att_bias", "ln_ffn_bias", "ln_final_bias"})

    # glm4_moe: MoE router + routed & shared experts + post-norms + QKV bias + QK-norm
    glm4_moe_names = {row.name for row in tensor_rows(HEADER, FORMS["glm4_moe"])}
    assert {
        "moe_router",
        "moe_w1",
        "moe_w2",
        "moe_w3",
        "moe_shared_w1",
        "moe_shared_w2",
        "moe_shared_w3",
        "rms_att_post_weight",
        "rms_ffn_post_weight",
        "bq",
        "bk",
        "bv",
        "q_norm",
        "k_norm",
    } <= glm4_moe_names
    assert not (glm4_moe_names & {"w1", "w2", "w3"})

    # deepseek_v2 / deepseek_v3 / llama4_text: Sparse MoE + shared expert tensors
    for arch in ("deepseek_v2", "deepseek_v3", "llama4_text"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"moe_router", "moe_w1", "moe_w2", "moe_w3", "moe_shared_w1", "moe_shared_w2", "moe_shared_w3"} <= names
        assert not (names & {"w1", "w2", "w3"})

    # rwkv7: LayerNorm biases + non-gated 2-matrix FFN (w1/w2, no w3), no RoPE tables
    rwkv7_names = {row.name for row in tensor_rows(HEADER, FORMS["rwkv7"])}
    assert {"ln_att_bias", "ln_ffn_bias", "ln_final_bias", "w1", "w2"} <= rwkv7_names
    assert "w3" not in rwkv7_names
    assert not (rwkv7_names & {"freq_cis_real", "freq_cis_imag"})

    # internlm2: optional QKV biases
    internlm2_names = {row.name for row in tensor_rows(HEADER, FORMS["internlm2"])}
    assert {"bq", "bk", "bv", "w1", "w2", "w3"} <= internlm2_names


@pytest.mark.parametrize("arch", EXT1_ARCHS)
def test_local_and_unturned_layer_rules(arch: str) -> None:
    layout = layout_of(arch)
    local_cfg = {"layers": [0, 1, 2], "window": 128, "rope_theta": 10000.0}
    if layout.local:
        assert local_layers(arch, 4, local_cfg) == {
            "layers": (0, 1, 2),
            "window": 128,
            "rope_theta": 10000.0,
        }
    else:
        with pytest.raises(ValueError, match="local layers"):
            local_layers(arch, 4, local_cfg)

    if layout.unturned:
        assert unturned_layers(arch, 4, [3]) == (3,)
    else:
        with pytest.raises(ValueError, match="layers RoPE leaves alone"):
            unturned_layers(arch, 4, [3])


@pytest.mark.parametrize("arch", EXT1_ARCHS)
def test_stateful_form_rejects_foreign_stateful_keys(arch: str) -> None:
    linear = {"every": 2, "key_heads": 2, "value_heads": 4, "key_dim": 16, "value_dim": 32, "conv": 4}
    with pytest.raises(ValueError, match="keep a state"):
        stateful_form(arch, {"linear": linear, "convolution": None}, 4)


@pytest.mark.parametrize("arch", EXT1_ARCHS)
def test_forward_plan_integration(arch: str) -> None:
    spec = architecture_of(arch)
    layout = layout_of(arch)
    assert spec["rope"] == (layout.rope is not None)
    assert spec["gatedFfn"] == layout.gated_ffn
    assert spec["layerNorm"] == layout.layer_norm
    assert spec["activation"] == layout.activation
    assert spec["local"] == layout.local

    sizes = sizes_of_form(HEADER, FORMS[arch])
    assert sizes["arch"] == arch
    assert sizes["dim"] == HEADER[0]
    assert sizes["layers"] == HEADER[2]


def test_unknown_architecture_error_lists_ext1() -> None:
    with pytest.raises(ValueError) as exc_info:
        layout_of("nonexistent_arch_t3079")
    msg = str(exc_info.value)
    for arch in EXT1_ARCHS:
        assert arch in msg
