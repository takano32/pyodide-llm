"""T3080: Unit tests for engine/layout.py LAYOUTS extension 2:
Hybrid SSM (falcon_h1, nemotron_h, jamba, bamba, granite_moe_hybrid)
and Frontier (moonlight, kimi_vl, ernie4_5, ernie4_5_moe, seed_oss, hunyuan, minimax).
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

HYBRID_SSM_ARCHS: tuple[str, ...] = (
    "falcon_h1",
    "nemotron_h",
    "jamba",
    "bamba",
    "granite_moe_hybrid",
)

FRONTIER_ARCHS: tuple[str, ...] = (
    "moonlight",
    "kimi_vl",
    "ernie4_5",
    "ernie4_5_moe",
    "seed_oss",
    "hunyuan",
    "minimax",
)

EXT2_ARCHS: tuple[str, ...] = (*HYBRID_SSM_ARCHS, *FRONTIER_ARCHS)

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

_LLAMA_FACTS: dict[str, object] = {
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
}

EXPECTED_FACTS: dict[str, dict[str, object]] = {
    "falcon_h1": {**_LLAMA_FACTS},
    "nemotron_h": {**_LLAMA_FACTS, "activation": RELU2},
    "jamba": {**_LLAMA_FACTS},
    "bamba": {**_LLAMA_FACTS, "rope": PARTLY},
    "granite_moe_hybrid": {**_LLAMA_FACTS},
    "moonlight": {**_LLAMA_FACTS, "rope": PARTLY},
    "kimi_vl": {**_LLAMA_FACTS, "rope": PARTLY},
    "ernie4_5": {**_LLAMA_FACTS},
    "ernie4_5_moe": {**_LLAMA_FACTS},
    "seed_oss": {**_LLAMA_FACTS},
    "hunyuan": {**_LLAMA_FACTS},
    "minimax": {**_LLAMA_FACTS, "rope": PARTLY},
}

HEADER = [64, 128, 4, 4, 2, 320, 48]

FORMS: dict[str, dict[str, object]] = {
    "falcon_h1": {"arch": "falcon_h1"},
    "nemotron_h": {
        "arch": "nemotron_h",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "expert_dim": 64,
        },
    },
    "jamba": {
        "arch": "jamba",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "expert_dim": 64,
        },
    },
    "bamba": {"arch": "bamba"},
    "granite_moe_hybrid": {
        "arch": "granite_moe_hybrid",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
        },
    },
    "moonlight": {
        "arch": "moonlight",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "router": "sigmoid",
            "routed_scaling_factor": 2.446,
        },
    },
    "kimi_vl": {
        "arch": "kimi_vl",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "router": "sigmoid",
        },
    },
    "ernie4_5": {"arch": "ernie4_5", "bias": True},
    "ernie4_5_moe": {
        "arch": "ernie4_5_moe",
        "bias": True,
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "router_bias": True,
        },
    },
    "seed_oss": {"arch": "seed_oss", "bias": True},
    "hunyuan": {
        "arch": "hunyuan",
        "qk_norm": True,
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
        },
    },
    "minimax": {
        "arch": "minimax",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "expert_dim": 64,
        },
    },
}


def test_all_ext2_and_existing_architectures_registered() -> None:
    for arch in EXISTING_ARCHS:
        assert arch in LAYOUTS
    for arch in EXT2_ARCHS:
        assert arch in LAYOUTS
        layout = layout_of(arch)
        assert layout is LAYOUTS[arch]
        assert isinstance(layout, Layout)
    assert len(LAYOUTS) >= len(EXISTING_ARCHS) + len(EXT2_ARCHS)


@pytest.mark.parametrize("arch", EXT2_ARCHS)
def test_layout_of_exact_facts(arch: str) -> None:
    layout = layout_of(arch)
    actual = {
        **layout._asdict(),
        "rows": layout.rows.__name__,
        "stateful": layout.stateful.name if layout.stateful is not None else None,
    }
    assert actual == EXPECTED_FACTS[arch]


def test_family_equivalences_and_distinctions() -> None:
    for arch in ("falcon_h1", "jamba", "granite_moe_hybrid", "ernie4_5", "ernie4_5_moe", "seed_oss", "hunyuan"):
        assert layout_of(arch) == layout_of("llama")
    assert layout_of("nemotron_h").activation == RELU2
    assert layout_of("nemotron_h").gated_ffn is True
    assert layout_of("nemotron_h").rope == WHOLE
    for arch in ("bamba", "moonlight", "kimi_vl", "minimax"):
        assert layout_of(arch).rope == PARTLY
        assert layout_of(arch).yarn_magnitude is True
    assert layout_of("kimi_vl") == layout_of("moonlight")
    assert layout_of("ernie4_5_moe") == layout_of("ernie4_5")


@pytest.mark.parametrize("arch", EXT2_ARCHS)
def test_dims_rows_placement_and_file_size(arch: str) -> None:
    form = FORMS[arch]
    dims = Dims(HEADER, form)
    rows = tensor_rows(HEADER, form)
    assert dims.arch == arch
    assert dims.layout is layout_of(arch)
    assert dims.layers(EVERY) == list(range(HEADER[2]))

    names = [row.name for row in rows]
    assert len(names) == len(set(names))

    has_rope_table = any(row.role == TABLE for row in rows)
    assert has_rope_table is True
    assert "positions" not in names

    for dtype in ("float32", "float16", "int8"):
        places = placed(rows, dtype)
        assert len(places) == len(rows)
        cursor = 28
        for place in places:
            assert place.offset == cursor
            cursor += place.size
        assert cursor == file_size(rows, dtype)
        assert suited(rows, dtype)


def test_hybrid_ssm_tensor_rows() -> None:
    # Dense hybrid SSMs: falcon_h1, bamba
    for arch in ("falcon_h1", "bamba"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"rms_att_weight", "wq", "wk", "wv", "wo", "rms_ffn_weight", "w1", "w2", "w3"} <= names
        assert "moe_router" not in names

    # Routed MoE hybrid SSMs without shared experts: nemotron_h, jamba
    for arch in ("nemotron_h", "jamba"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"moe_router", "moe_w1", "moe_w2", "moe_w3"} <= names
        assert not (names & {"w1", "w2", "w3", "moe_shared_w1"})

    # Granite 4.0 Hybrid: routed + shared experts
    granite_names = {row.name for row in tensor_rows(HEADER, FORMS["granite_moe_hybrid"])}
    assert {"moe_router", "moe_w1", "moe_w2", "moe_w3", "moe_shared_w1", "moe_shared_w2", "moe_shared_w3"} <= granite_names
    assert not (granite_names & {"w1", "w2", "w3"})


def test_frontier_tensor_rows() -> None:
    # Moonlight / Kimi-VL: MLA + Sparse MoE + shared experts
    for arch in ("moonlight", "kimi_vl"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"moe_router", "moe_w1", "moe_w2", "moe_w3", "moe_shared_w1", "moe_shared_w2", "moe_shared_w3"} <= names
        assert not (names & {"w1", "w2", "w3"})

    # ERNIE 4.5 dense & Seed-OSS: optional QKV biases + dense SwiGLU
    for arch in ("ernie4_5", "seed_oss"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"bq", "bk", "bv", "w1", "w2", "w3"} <= names
        assert "bo" not in names

    # ERNIE 4.5 MoE: router bias + shared experts + QKV biases
    ernie_moe_names = {row.name for row in tensor_rows(HEADER, FORMS["ernie4_5_moe"])}
    assert {
        "bq",
        "bk",
        "bv",
        "moe_router",
        "moe_router_bias",
        "moe_w1",
        "moe_w2",
        "moe_w3",
        "moe_shared_w1",
        "moe_shared_w2",
        "moe_shared_w3",
    } <= ernie_moe_names
    assert not (ernie_moe_names & {"w1", "w2", "w3"})

    # Hunyuan: optional QK-norm + Sparse MoE + shared experts
    hunyuan_names = {row.name for row in tensor_rows(HEADER, FORMS["hunyuan"])}
    assert {"q_norm", "k_norm", "moe_router", "moe_w1", "moe_w2", "moe_w3", "moe_shared_w1"} <= hunyuan_names
    assert not (hunyuan_names & {"w1", "w2", "w3"})

    # MiniMax: Sparse MoE without shared experts
    minimax_names = {row.name for row in tensor_rows(HEADER, FORMS["minimax"])}
    assert {"moe_router", "moe_w1", "moe_w2", "moe_w3"} <= minimax_names
    assert not (minimax_names & {"w1", "w2", "w3", "moe_shared_w1"})


@pytest.mark.parametrize("arch", EXT2_ARCHS)
def test_local_and_unturned_layer_rules(arch: str) -> None:
    local_cfg = {"layers": [0, 1, 2], "window": 128, "rope_theta": 10000.0}
    with pytest.raises(ValueError, match="local layers"):
        local_layers(arch, 4, local_cfg)

    assert unturned_layers(arch, 4, [0, 2]) == (0, 2)
    with pytest.raises(ValueError, match="layers RoPE leaves alone"):
        unturned_layers(arch, 4, [4])


@pytest.mark.parametrize("arch", EXT2_ARCHS)
def test_stateful_form_validation_and_error_paths(arch: str) -> None:
    assert stateful_form(arch, {"linear": None, "convolution": None}, 4) is None

    linear = {"every": 2, "key_heads": 2, "value_heads": 4, "key_dim": 16, "value_dim": 32, "conv": 4}
    with pytest.raises(ValueError, match="keep a state"):
        stateful_form(arch, {"linear": linear, "convolution": None}, 4)

    conv = {"layers": "ccac", "taps": 3}
    with pytest.raises(ValueError, match="keep a state"):
        stateful_form(arch, {"linear": None, "convolution": conv}, 4)


@pytest.mark.parametrize("arch", EXT2_ARCHS)
def test_wide_and_kv_shared_rejected_for_ext2(arch: str) -> None:
    with pytest.raises(ValueError, match="another width"):
        Dims(HEADER, {"arch": arch, "wide": {"layers": [1], "head_dim": 32}})
    with pytest.raises(ValueError, match="keys and values"):
        Dims(HEADER, {"arch": arch, "kv_shared": {"layers": [2], "from": [0]}})


def test_invalid_moe_form_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid MoE"):
        Dims(HEADER, {"arch": "moonlight", "moe": {"experts": 1, "top_k": 1, "expert_dim": 64}})
    with pytest.raises(ValueError, match="shared"):
        Dims(HEADER, {"arch": "granite_moe_hybrid", "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 0}})


@pytest.mark.parametrize("arch", EXT2_ARCHS)
def test_forward_plan_integration(arch: str) -> None:
    spec = architecture_of(arch)
    layout = layout_of(arch)
    assert spec["rope"] is True
    assert spec["gatedFfn"] == layout.gated_ffn
    assert spec["layerNorm"] == layout.layer_norm
    assert spec["activation"] == layout.activation
    assert spec["local"] == layout.local

    sizes = sizes_of_form(HEADER, FORMS[arch])
    assert sizes["arch"] == arch
    assert sizes["dim"] == HEADER[0]
    assert sizes["layers"] == HEADER[2]


def test_unknown_architecture_error_lists_ext2() -> None:
    with pytest.raises(ValueError) as exc_info:
        layout_of("nonexistent_arch_t3080")
    msg = str(exc_info.value)
    for arch in EXT2_ARCHS:
        assert arch in msg
