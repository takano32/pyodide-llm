"""T3081: Unit tests for engine/layout.py LAYOUTS extension 3 (classic/code):
gemma, falcon, starcoder2, baichuan, mpt, bloom, opt, arcee, apertus, dbrx, arctic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.forward_plan import architecture_of, sizes_of_form
from engine.layout import (
    EVERY,
    GELU,
    LAYOUTS,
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

EXT3_ARCHS: tuple[str, ...] = (
    "gemma",
    "falcon",
    "starcoder2",
    "baichuan",
    "mpt",
    "bloom",
    "opt",
    "arcee",
    "apertus",
    "dbrx",
    "arctic",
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

EXPECTED_FACTS: dict[str, dict[str, object]] = {
    "gemma": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": GELU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "falcon": {
        "rows": "gpt2",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": False,
        "layer_norm": True,
        "gated_ffn": False,
        "rotatable": False,
        "unturned": False,
        "activation": GELU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "starcoder2": {
        "rows": "gpt2",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": False,
        "layer_norm": True,
        "gated_ffn": False,
        "rotatable": False,
        "unturned": False,
        "activation": GELU,
        "local": True,
        "value_norm": False,
        "wide": False,
    },
    "baichuan": {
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
    "mpt": {
        "rows": "gpt2",
        "stateful": None,
        "rope": None,
        "yarn_magnitude": False,
        "layer_norm": True,
        "gated_ffn": False,
        "rotatable": False,
        "unturned": False,
        "activation": GELU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "bloom": {
        "rows": "gpt2",
        "stateful": None,
        "rope": None,
        "yarn_magnitude": False,
        "layer_norm": True,
        "gated_ffn": False,
        "rotatable": False,
        "unturned": False,
        "activation": GELU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "opt": {
        "rows": "gpt2",
        "stateful": None,
        "rope": None,
        "yarn_magnitude": False,
        "layer_norm": True,
        "gated_ffn": False,
        "rotatable": False,
        "unturned": False,
        "activation": "relu",
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "arcee": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": RELU2,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "apertus": {
        "rows": "llama",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": False,
        "gated_ffn": True,
        "rotatable": True,
        "unturned": True,
        "activation": "xielu",
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "dbrx": {
        "rows": "stablelm",
        "stateful": None,
        "rope": WHOLE,
        "yarn_magnitude": True,
        "layer_norm": True,
        "gated_ffn": True,
        "rotatable": False,
        "unturned": False,
        "activation": SILU,
        "local": False,
        "value_norm": False,
        "wide": False,
    },
    "arctic": {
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
    "gemma": {"arch": "gemma"},
    "falcon": {"arch": "falcon"},
    "starcoder2": {"arch": "starcoder2"},
    "baichuan": {"arch": "baichuan"},
    "mpt": {"arch": "mpt"},
    "bloom": {"arch": "bloom"},
    "opt": {"arch": "opt"},
    "arcee": {"arch": "arcee"},
    "apertus": {"arch": "apertus", "qk_norm": True},
    "dbrx": {
        "arch": "dbrx",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "expert_dim": 64,
        },
    },
    "arctic": {
        "arch": "arctic",
        "moe": {
            "experts": 4,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
        },
    },
}


def test_all_ext3_and_existing_architectures_registered() -> None:
    for arch in EXISTING_ARCHS:
        assert arch in LAYOUTS
    for arch in EXT3_ARCHS:
        assert arch in LAYOUTS
        layout = layout_of(arch)
        assert layout is LAYOUTS[arch]
        assert isinstance(layout, Layout)
    assert len(LAYOUTS) >= len(EXISTING_ARCHS) + len(EXT3_ARCHS)


@pytest.mark.parametrize("arch", EXT3_ARCHS)
def test_layout_of_exact_facts(arch: str) -> None:
    layout = layout_of(arch)
    actual = {
        **layout._asdict(),
        "rows": layout.rows.__name__,
        "stateful": layout.stateful.name if layout.stateful is not None else None,
    }
    assert actual == EXPECTED_FACTS[arch]


def test_family_equivalences_and_distinctions() -> None:
    # Gemma v1: GeGLU (GELU) on Llama rows (no post-norms like Gemma 2/3)
    assert layout_of("gemma").activation == GELU
    assert layout_of("gemma").gated_ffn is True
    assert layout_of("gemma").layer_norm is False
    assert layout_of("gemma").rows is layout_of("llama").rows

    # Falcon & StarCoder2: LayerNorm + non-gated GELU FFN + full RoPE; StarCoder2 adds sliding-window local
    assert layout_of("falcon").rope == WHOLE
    assert layout_of("falcon").layer_norm is True
    assert layout_of("falcon").gated_ffn is False
    assert layout_of("falcon").local is False
    assert layout_of("starcoder2") == layout_of("falcon")._replace(local=True)

    # MPT & BLOOM: ALiBi (no RoPE) + LayerNorm + non-gated GELU FFN
    assert layout_of("mpt") == layout_of("gpt2")
    assert layout_of("bloom") == layout_of("gpt2")
    assert layout_of("mpt").rope is None
    assert layout_of("bloom").rope is None

    # OPT: learned positional embeddings (no RoPE) + LayerNorm + non-gated ReLU FFN
    assert layout_of("opt").rope is None
    assert layout_of("opt").layer_norm is True
    assert layout_of("opt").gated_ffn is False
    assert layout_of("opt").activation == "relu"

    # Baichuan: RMSNorm + SwiGLU + unturned support for ALiBi 13B layers
    assert layout_of("baichuan") == layout_of("llama")
    assert layout_of("baichuan").unturned is True

    # Arcee (ReLU^2) & Apertus (xIELU)
    assert layout_of("arcee").activation == RELU2
    assert layout_of("apertus").activation == "xielu"
    assert layout_of("arcee").gated_ffn is True
    assert layout_of("apertus").gated_ffn is True

    # DBRX (LayerNorm + gated SwiGLU MoE + full RoPE) & Arctic (RMSNorm + gated SwiGLU MoE)
    assert layout_of("dbrx").layer_norm is True
    assert layout_of("dbrx").gated_ffn is True
    assert layout_of("dbrx").rope == WHOLE
    assert layout_of("arctic") == layout_of("llama")


@pytest.mark.parametrize("arch", EXT3_ARCHS)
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
    # falcon & starcoder2: LayerNorm biases + non-gated 2-matrix FFN + RoPE tables (no positions)
    for arch in ("falcon", "starcoder2"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"ln_att_bias", "ln_ffn_bias", "ln_final_bias", "w1", "b1", "w2", "b2", "freq_cis_real", "freq_cis_imag"} <= names
        assert "w3" not in names
        assert "positions" not in names

    # mpt, bloom, opt: no RoPE tables, LayerNorm biases, non-gated 2-matrix FFN
    for arch in ("mpt", "bloom", "opt"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"positions", "ln_att_bias", "ln_ffn_bias", "ln_final_bias", "w1", "b1", "w2", "b2"} <= names
        assert "w3" not in names
        assert not (names & {"freq_cis_real", "freq_cis_imag"})

    # gemma, baichuan, arcee: RMSNorm + gated 3-matrix FFN + RoPE tables
    for arch in ("gemma", "baichuan", "arcee"):
        names = {row.name for row in tensor_rows(HEADER, FORMS[arch])}
        assert {"rms_att_weight", "rms_ffn_weight", "w1", "w2", "w3", "freq_cis_real", "freq_cis_imag"} <= names
        assert not (names & {"ln_att_bias", "ln_ffn_bias", "ln_final_bias"})

    # apertus: RMSNorm + QK-Norm (q_norm, k_norm) + gated FFN + RoPE tables
    apertus_names = {row.name for row in tensor_rows(HEADER, FORMS["apertus"])}
    assert {"rms_att_weight", "q_norm", "k_norm", "w1", "w2", "w3", "freq_cis_real", "freq_cis_imag"} <= apertus_names

    # dbrx: LayerNorm biases + Sparse MoE (routed experts, no dense w1/w2/w3) + RoPE tables
    dbrx_names = {row.name for row in tensor_rows(HEADER, FORMS["dbrx"])}
    assert {"ln_att_bias", "ln_ffn_bias", "ln_final_bias", "moe_router", "moe_w1", "moe_w2", "moe_w3"} <= dbrx_names
    assert not (dbrx_names & {"w1", "w2", "w3"})

    # arctic: RMSNorm + Sparse MoE + shared/residual MLP experts
    arctic_names = {row.name for row in tensor_rows(HEADER, FORMS["arctic"])}
    assert {
        "rms_att_weight",
        "moe_router",
        "moe_w1",
        "moe_w2",
        "moe_w3",
        "moe_shared_w1",
        "moe_shared_w2",
        "moe_shared_w3",
    } <= arctic_names
    assert not (arctic_names & {"w1", "w2", "w3"})


@pytest.mark.parametrize("arch", EXT3_ARCHS)
def test_local_and_unturned_layer_rules(arch: str) -> None:
    layout = layout_of(arch)
    local_cfg = {"layers": [0, 1, 2], "window": 128, "rope_theta": 100000.0}
    if layout.local:
        assert local_layers(arch, 4, local_cfg) == {
            "layers": (0, 1, 2),
            "window": 128,
            "rope_theta": 100000.0,
        }
    else:
        with pytest.raises(ValueError, match="local layers"):
            local_layers(arch, 4, local_cfg)

    if layout.unturned:
        assert unturned_layers(arch, 4, [0, 1, 2, 3]) == (0, 1, 2, 3)
    else:
        with pytest.raises(ValueError, match="layers RoPE leaves alone"):
            unturned_layers(arch, 4, [3])


@pytest.mark.parametrize("arch", EXT3_ARCHS)
def test_stateful_form_rejects_foreign_stateful_keys(arch: str) -> None:
    linear = {"every": 2, "key_heads": 2, "value_heads": 4, "key_dim": 16, "value_dim": 32, "conv": 4}
    with pytest.raises(ValueError, match="keep a state"):
        stateful_form(arch, {"linear": linear, "convolution": None}, 4)


@pytest.mark.parametrize("arch", EXT3_ARCHS)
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


def test_unknown_architecture_error_lists_ext3() -> None:
    with pytest.raises(ValueError) as exc_info:
        layout_of("nonexistent_arch_t3081")
    msg = str(exc_info.value)
    for arch in EXT3_ARCHS:
        assert arch in msg
