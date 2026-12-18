"""T3148.1.1: Python <-> TypeScript contract sync tests for layout_defs, layout_core, form.ts, and plan.ts."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from engine.dtypes import DTYPES
from engine.layout_core import (
    FORM,
    convolution_form,
    gated_residual_form,
    linear_form,
    moe_form,
    ngram_ple_form,
    sparse_attn_form,
)
from engine.layout_defs import ACTIVATIONS, GELU, GELU_ERF, QUICK_GELU, RELU, RELU2, SILU, XIELU
from engine.layouts import LAYOUTS

ROOT = Path(__file__).resolve().parents[2]
FORM_TS = ROOT / "src/runtime/contracts/form.ts"
PLAN_TS = ROOT / "src/runtime/contracts/plan.ts"


def _ts_union_literals(path: Path, type_name: str) -> set[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"export\s+type\s+{re.escape(type_name)}\s*=\s*([^;]+);", text, re.S)
    assert match is not None, f"Could not find union type {type_name} in {path}"
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def _ts_object_keys(path: Path, type_name: str) -> set[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"export\s+type\s+{re.escape(type_name)}\s*=\s*\{{", text)
    assert match is not None, f"Could not find object type {type_name} in {path}"
    # Extract the balanced `{ ... }` body and keep only depth-1 (top-level) characters.
    depth = 1
    top_chars: list[str] = []
    i = match.end()
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        elif depth == 1:
            top_chars.append(ch)
        i += 1
    assert depth == 0, f"Unclosed object type {type_name} in {path}"
    top = "".join(top_chars)
    return set(re.findall(r"(?:^|[;\n])\s*([A-Za-z_]\w*)\??\s*:", top))


def test_activations_parity_between_layout_defs_layouts_and_plan_ts() -> None:
    expected = {SILU, GELU, GELU_ERF, RELU2, QUICK_GELU, RELU, XIELU}
    assert set(ACTIVATIONS) == expected
    assert len(ACTIVATIONS) == len(expected)
    for arch, layout in LAYOUTS.items():
        assert layout.activation in expected, f"LAYOUTS[{arch!r}] uses undeclared activation {layout.activation!r}"
    ts_activations = _ts_union_literals(PLAN_TS, "Activation")
    assert ts_activations == expected


def test_form_ts_top_level_and_subform_keys_match_python() -> None:
    assert _ts_object_keys(FORM_TS, "Form") == set(FORM.keys())
    assert _ts_union_literals(FORM_TS, "Arch") == set(LAYOUTS.keys())
    assert _ts_union_literals(FORM_TS, "Dtype") == set(DTYPES.keys())

    linear = linear_form(
        {"every": 4, "key_heads": 2, "value_heads": 4, "key_dim": 64, "value_dim": 64, "conv": 4, "norm_gate": "sigmoid"},
        n_layers=8,
    )
    assert linear is not None
    assert _ts_object_keys(FORM_TS, "Linear") == set(linear.keys())

    conv = convolution_form({"layers": "caca", "taps": 3}, n_layers=4)
    assert conv is not None
    assert _ts_object_keys(FORM_TS, "Convolution") == set(conv.keys())

    moe = moe_form(
        {
            "experts": 8,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "norm_topk": True,
            "router": "sigmoid",
            "routed_scaling_factor": 2.5,
            "expert_norm": True,
            "dense_layers": [0],
            "router_bias": True,
            "expert_bias": True,
            "swiglu_limit": 7.0,
            "swiglu_alpha": 1.702,
            "shared_gate": True,
            "n_group": 4,
            "topk_group": 2,
            "selection_bias": True,
        }
    )
    assert moe is not None
    assert _ts_object_keys(FORM_TS, "Moe") == set(moe.keys())

    sa = sparse_attn_form({"index_heads": 4, "index_dim": 32, "block_size": 4, "top_blocks": 16, "weights": True})
    assert sa is not None
    assert _ts_object_keys(FORM_TS, "SparseAttn") == set(sa.keys())

    gr = gated_residual_form({"streams": 4, "rank": 128, "hyper_connections": True})
    assert gr is not None
    assert _ts_object_keys(FORM_TS, "GatedResidual") == set(gr.keys())

    ple = ngram_ple_form(
        {
            "n": 3,
            "buckets": 32,
            "dim": 64,
            "target_layer": 1,
            "quant": "int8",
            "weights": True,
            "layers": [1],
            "conv_kernel": 4,
            "embed_dim": 32,
            "proj_dim": 32,
            "heads_per_ngram": 2,
            "head_vocab_sizes": [16, 16],
            "head_offsets": [0, 16],
            "layer_multipliers": [1],
        }
    )
    assert ple is not None
    assert _ts_object_keys(FORM_TS, "NgramPle") == set(ple.keys())


def test_moe_form_group_routing_and_selection_bias_validation() -> None:
    base = {"experts": 8, "top_k": 2, "shared": 0, "expert_dim": 64, "shared_dim": 0, "norm_topk": True}
    parsed = moe_form({**base, "n_group": 4, "topk_group": 2, "selection_bias": True})
    assert parsed is not None
    assert parsed["n_group"] == 4
    assert parsed["topk_group"] == 2
    assert parsed["selection_bias"] is True

    for bad in (
        {**base, "n_group": 0},
        {**base, "n_group": 3},  # 8 % 3 != 0
        {**base, "n_group": True},
        {**base, "n_group": 4, "topk_group": 0},
        {**base, "n_group": 4, "topk_group": 5},
        {**base, "n_group": 4, "topk_group": False},
    ):
        with pytest.raises(ValueError):
            moe_form(bad)
