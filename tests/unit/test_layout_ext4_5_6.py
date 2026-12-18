"""T3137.1.2: Unit tests for engine/layouts.py 22 new dedicated LAYOUTS:
- Pure SSM / recurrent (7): mamba, mamba2, falcon_mamba, zamba, zamba2, recurrent_gemma, rwkv6
- Frontier wave 2 (8): qwen3_next, kimi_k2, glm4_5, bailing_moe, step3, dots1, grok, cohere3
- Classic complement (7): phi, phi2, plamo2, xverse, persimmon, codegen, granite_hybrid
"""

from __future__ import annotations

import pytest
from engine.forward_plan import architecture_of, sizes_of_form
from engine.layout import (
    EVERY,
    GELU,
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

SSM_RECURRENT_ARCHS: tuple[str, ...] = (
    "mamba",
    "mamba2",
    "falcon_mamba",
    "zamba",
    "zamba2",
    "recurrent_gemma",
    "rwkv6",
)

FRONTIER2_ARCHS: tuple[str, ...] = (
    "qwen3_next",
    "kimi_k2",
    "glm4_5",
    "bailing_moe",
    "step3",
    "dots1",
    "grok",
    "cohere3",
)

CLASSIC_EXTRA_ARCHS: tuple[str, ...] = (
    "phi",
    "phi2",
    "plamo2",
    "xverse",
    "persimmon",
    "codegen",
    "granite_hybrid",
)

ALL_EXT_ARCHS: tuple[str, ...] = (
    *SSM_RECURRENT_ARCHS,
    *FRONTIER2_ARCHS,
    *CLASSIC_EXTRA_ARCHS,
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

_MAMBA_FACTS: dict[str, object] = {
    **_LLAMA_FACTS,
    "rope": None,
    "yarn_magnitude": False,
    "rotatable": False,
    "unturned": False,
}

_GPT2_PARTLY_GELU: dict[str, object] = {
    "rows": "gpt2",
    "stateful": None,
    "rope": PARTLY,
    "yarn_magnitude": False,
    "layer_norm": True,
    "gated_ffn": False,
    "rotatable": False,
    "unturned": False,
    "activation": GELU,
    "local": False,
    "value_norm": False,
    "wide": False,
}

EXPECTED_FACTS: dict[str, dict[str, object]] = {
    # Pure SSM / recurrent (7)
    "mamba": _MAMBA_FACTS,
    "mamba2": _MAMBA_FACTS,
    "falcon_mamba": _MAMBA_FACTS,
    "zamba": {**_LLAMA_FACTS, "activation": GELU},
    "zamba2": _LLAMA_FACTS,
    "recurrent_gemma": {**_LLAMA_FACTS, "rope": PARTLY, "activation": GELU, "local": True},
    "rwkv6": {**_GPT2_PARTLY_GELU, "rope": None, "activation": RELU2},
    # Frontier wave 2 (8)
    "qwen3_next": {**_LLAMA_FACTS, "rope": PARTLY},
    "kimi_k2": {**_LLAMA_FACTS, "rope": PARTLY},
    "glm4_5": {**_LLAMA_FACTS, "rows": "glm4", "rope": PARTLY},
    "bailing_moe": _LLAMA_FACTS,
    "step3": _LLAMA_FACTS,
    "dots1": _LLAMA_FACTS,
    "grok": {**_LLAMA_FACTS, "activation": GELU},
    "cohere3": {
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
    # Classic complement (7)
    "phi": _GPT2_PARTLY_GELU,
    "phi2": _GPT2_PARTLY_GELU,
    "plamo2": _LLAMA_FACTS,
    "xverse": _LLAMA_FACTS,
    "persimmon": {**_GPT2_PARTLY_GELU, "activation": RELU2},
    "codegen": _GPT2_PARTLY_GELU,
    "granite_hybrid": _LLAMA_FACTS,
}

HEADER = [64, 128, 4, 4, 2, 320, 48]

FORMS: dict[str, dict[str, object]] = {
    arch: {"arch": arch, "post_norm": True, "bias": True, "qk_norm": True}
    if arch == "glm4_5"
    else ({"arch": arch, "bias": True, "qk_norm": True} if arch == "cohere3" else {"arch": arch})
    for arch in ALL_EXT_ARCHS
}


def test_all_22_new_layouts_registered() -> None:
    assert len(ALL_EXT_ARCHS) == 22
    assert len(set(ALL_EXT_ARCHS)) == 22
    for arch in ALL_EXT_ARCHS:
        assert arch in LAYOUTS
        layout = layout_of(arch)
        assert layout is LAYOUTS[arch]
        assert isinstance(layout, Layout)
    assert len(LAYOUTS) >= 75


@pytest.mark.parametrize("arch", ALL_EXT_ARCHS)
def test_layout_of_exact_facts(arch: str) -> None:
    layout = layout_of(arch)
    actual = {
        **layout._asdict(),
        "rows": layout.rows.__name__,
        "stateful": layout.stateful.name if layout.stateful is not None else None,
    }
    assert actual == EXPECTED_FACTS[arch]


def test_family_equivalences_and_distinctions() -> None:
    # Pure SSM: no RoPE, RMSNorm, gated FFN
    for arch in ("mamba", "mamba2", "falcon_mamba"):
        assert layout_of(arch) == layout_of("mamba")
        assert layout_of(arch).rope is None
        assert layout_of(arch).layer_norm is False

    # Zamba (GeGLU) vs Zamba2 (SwiGLU)
    assert layout_of("zamba").activation == GELU
    assert layout_of("zamba2").activation == SILU

    # RecurrentGemma: partial RoPE + GeGLU + sliding-window local
    rg = layout_of("recurrent_gemma")
    assert rg.rope == PARTLY and rg.activation == GELU and rg.local is True

    # RWKV-6 matches RWKV-7 (LayerNorm, ReLU^2, no RoPE)
    assert layout_of("rwkv6") == layout_of("rwkv7")

    # Frontier 2: partial RoPE for Qwen3-Next, Kimi K2, GLM-4.5; GeGLU for Grok; Cohere3 == Cohere2
    assert layout_of("qwen3_next").rope == PARTLY
    assert layout_of("kimi_k2") == layout_of("deepseek_v3")
    assert layout_of("glm4_5") == layout_of("glm4_moe")
    assert layout_of("grok").activation == GELU
    assert layout_of("cohere3") == layout_of("cohere2")

    # Classic extra: Phi / Phi-2 / CodeGen (GELU) vs Persimmon (ReLU^2), all GPT-2 rows + partial RoPE
    assert layout_of("phi") == layout_of("phi2") == layout_of("codegen")
    assert layout_of("persimmon") == layout_of("phi")._replace(activation=RELU2)
    for arch in ("plamo2", "xverse", "granite_hybrid"):
        assert layout_of(arch) == layout_of("llama")


@pytest.mark.parametrize("arch", ALL_EXT_ARCHS)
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
    if layout.rows.__name__ == "gpt2":
        assert has_rope_table == (layout.rope is not None)
        assert ("positions" in names) == (layout.rope is None)
    else:
        assert has_rope_table == (LAYOUTS[arch].rope is not None)

    for dtype in ("float32", "float16", "int8"):
        places = placed(rows, dtype)
        assert len(places) == len(rows)
        cursor = 28
        for place in places:
            assert place.offset == cursor
            cursor += place.size
        assert cursor == file_size(rows, dtype)
        assert suited(rows, dtype)


@pytest.mark.parametrize("arch", ALL_EXT_ARCHS)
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


@pytest.mark.parametrize("arch", ALL_EXT_ARCHS)
def test_stateful_form_rejects_foreign_stateful_keys(arch: str) -> None:
    linear = {"every": 2, "key_heads": 2, "value_heads": 4, "key_dim": 16, "value_dim": 32, "conv": 4}
    with pytest.raises(ValueError, match="keep a state"):
        stateful_form(arch, {"linear": linear, "convolution": None}, 4)


@pytest.mark.parametrize("arch", ALL_EXT_ARCHS)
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


def test_unknown_architecture_error_lists_all_22_new_layouts() -> None:
    with pytest.raises(ValueError) as exc_info:
        layout_of("nonexistent_arch_t3137")
    msg = str(exc_info.value)
    for arch in ALL_EXT_ARCHS:
        assert arch in msg
