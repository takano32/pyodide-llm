"""T3130: Generalized Gemma 4 validation tests.

Covers backward compatibility with E2B/E4B, arbitrary layer counts and
``layer_types`` distributions, MoE/variant configs, KV-sharing patterns,
per-layer embeddings (PLE), and invalid shape/consistency rejection.
"""
import pytest
from llama2_convert import check_config, checkpoint_form, normalize
from test_gemma4 import E2B, refusal

E4B = {
    **E2B,
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_hidden_layers": 42,
    "num_key_value_heads": 2,
    "num_kv_shared_layers": 18,
    "use_double_wide_mlp": False,
    "hidden_size_per_layer_input": 0,
    "layer_types": [
        "full_attention" if layer % 6 == 5 else "sliding_attention"
        for layer in range(42)
    ],
}


def _make_config(**overrides):
    return {**E2B, **overrides}


def test_e2b_and_e4b_backward_compatibility():
    """E2B and E4B configs pass validation and preserve exact checkpoint form."""
    e2b_norm = normalize({**E2B, "hidden_size_per_layer_input": 0})
    check_config(e2b_norm)
    e2b_form = checkpoint_form(e2b_norm, {})
    assert e2b_form["head_dim"] == 256
    assert e2b_form["wide"] == {"layers": list(range(4, 35, 5)), "head_dim": 512}
    assert e2b_form["double"] == list(range(15, 35))
    assert e2b_form["kv_shared"] == {
        "layers": list(range(15, 35)),
        "from": [14 if layer % 5 == 4 else 13 for layer in range(15, 35)],
    }

    e4b_norm = normalize(E4B)
    check_config(e4b_norm)
    e4b_form = checkpoint_form(e4b_norm, {})
    assert e4b_form["double"] is None
    assert e4b_form["kv_shared"] == {
        "layers": list(range(24, 42)),
        "from": [23 if layer % 6 == 5 else 22 for layer in range(24, 42)],
    }


@pytest.mark.parametrize(
    "layers,stride",
    [
        (8, 4),
        (12, 3),
        (24, 6),
        (30, 5),
        (60, 6),
    ],
)
def test_arbitrary_layer_counts_and_patterns(layers: int, stride: int):
    """Arbitrary layer counts and full/sliding patterns pass general validation."""
    kinds = [
        "full_attention" if (i + 1) % stride == 0 else "sliding_attention"
        for i in range(layers)
    ]
    cfg = _make_config(
        num_hidden_layers=layers,
        layer_types=kinds,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        hidden_size_per_layer_input=0,
    )
    norm = normalize(cfg)
    check_config(norm)
    form = checkpoint_form(norm, {})
    expected_full = [i for i, k in enumerate(kinds) if k == "full_attention"]
    assert form["wide"] == {"layers": expected_full, "head_dim": 512}
    assert form["kv_shared"] is None
    assert form["double"] is None


def test_uniform_head_dim_allows_single_full_layer():
    """When head_dim == global_head_dim, no wide stack exists so any pattern is valid."""
    cfg = _make_config(
        num_hidden_layers=10,
        layer_types=["sliding_attention"] * 10,  # last layer becomes full_attention
        head_dim=256,
        global_head_dim=256,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        hidden_size_per_layer_input=0,
    )
    norm = normalize(cfg)
    check_config(norm)
    assert checkpoint_form(norm, {})["wide"] is None


def test_all_full_attention_arbitrary_depth():
    """All-full-attention Gemma 4 variant validates cleanly at arbitrary depth."""
    cfg = _make_config(
        num_hidden_layers=16,
        layer_types=["full_attention"] * 16,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        hidden_size_per_layer_input=0,
    )
    norm = normalize(cfg)
    check_config(norm)
    assert checkpoint_form(norm, {})["wide"] == {"layers": list(range(16)), "head_dim": 512}


def test_moe_variant_configs_accepted():
    """Valid MoE Gemma 4 configs are accepted after removing E2B/E4B-only refusal."""
    cfg = _make_config(
        num_hidden_layers=30,
        layer_types=[
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
            for i in range(30)
        ],
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        hidden_size_per_layer_input=0,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
    )
    check_config(normalize(cfg))


def test_31b_style_variant_accepted():
    """Gemma 4 31B-style config (60 layers, different global KV heads, k_eq_v) passes."""
    cfg = _make_config(
        hidden_size=5376,
        intermediate_size=21504,
        num_hidden_layers=60,
        num_attention_heads=32,
        num_key_value_heads=16,
        num_global_key_value_heads=4,
        attention_k_eq_v=True,
        head_dim=256,
        global_head_dim=512,
        sliding_window=1024,
        num_kv_shared_layers=0,
        use_double_wide_mlp=False,
        hidden_size_per_layer_input=0,
        layer_types=[
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
            for i in range(60)
        ],
    )
    norm = normalize(cfg)
    check_config(norm)
    wide = checkpoint_form(norm, {})["wide"]
    assert wide["kv_heads"] == 4
    assert wide["k_eq_v"] is True
    assert len(wide["layers"]) == 10


def test_generalized_kv_sharing_patterns():
    """Arbitrary KV-sharing counts map each shared layer to the last prior layer of its kind."""
    kinds = [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ]
    cfg = _make_config(
        num_hidden_layers=len(kinds),
        layer_types=kinds,
        num_kv_shared_layers=4,
        use_double_wide_mlp=True,
        hidden_size_per_layer_input=0,
    )
    norm = normalize(cfg)
    check_config(norm)
    form = checkpoint_form(norm, {})
    assert form["kv_shared"] == {
        "layers": [4, 5, 6, 7],
        "from": [2, 2, 3, 3],
    }
    assert form["double"] == [4, 5, 6, 7]


@pytest.mark.parametrize("ple_dim", [0, 128, 256, 512])
def test_per_layer_embedding_widths(ple_dim: int):
    """Per-layer embedding validation supports arbitrary non-negative widths."""
    cfg = _make_config(
        hidden_size_per_layer_input=ple_dim,
        vocab_size_per_layer_input=E2B["vocab_size"],
    )
    norm = normalize(cfg)
    check_config(norm)
    assert checkpoint_form(norm, {})["per_layer"] == ple_dim


@pytest.mark.parametrize(
    "override,expected_substr",
    [
        # Invalid MoE metadata
        ({"enable_moe_block": True, "num_experts": 0}, "MoE configuration is inconsistent"),
        ({"enable_moe_block": True, "num_experts": -4}, "MoE configuration is inconsistent"),
        ({"enable_moe_block": True, "num_experts": True}, "MoE configuration is inconsistent"),
        ({"enable_moe_block": True, "num_experts": 8, "top_k_experts": 9}, "MoE configuration is inconsistent"),
        ({"enable_moe_block": True, "top_k_experts": 0}, "MoE configuration is inconsistent"),
        ({"enable_moe_block": True, "moe_intermediate_size": -1}, "MoE configuration is inconsistent"),
        # Invalid head_dim / global_head_dim
        ({"head_dim": 255}, "invalid head_dim"),
        ({"head_dim": -16}, "invalid head_dim"),
        ({"head_dim": True}, "invalid head_dim"),
        ({"global_head_dim": 511}, "divide the hidden size"),
        ({"global_head_dim": -32}, "no usable base of RoPE"),
        ({"global_head_dim": True}, "no usable base of RoPE"),
        # Invalid global KV heads
        ({"num_global_key_value_heads": 0}, "divide the hidden size"),
        ({"num_global_key_value_heads": 3}, "divide the hidden size"),
        ({"num_global_key_value_heads": True}, "divide the hidden size"),
        # Invalid KV sharing
        ({"num_kv_shared_layers": -1}, "layers it has not"),
        ({"num_kv_shared_layers": 35}, "layers it has not"),
        ({"num_kv_shared_layers": True}, "layers it has not"),
        # Single-layer double-wide FFN stack
        (
            {
                "num_hidden_layers": 6,
                "layer_types": ["sliding_attention", "full_attention"] * 3,
                "num_kv_shared_layers": 1,
                "use_double_wide_mlp": True,
                "hidden_size_per_layer_input": 0,
            },
            "fewer than two layers of each width",
        ),
        # Invalid PLE
        ({"hidden_size_per_layer_input": -8}, "embedding for every layer"),
        ({"hidden_size_per_layer_input": True}, "embedding for every layer"),
        ({"hidden_size_per_layer_input": 256, "vocab_size_per_layer_input": 1000}, "embedding for every layer"),
        # T3134: invalid bidirectional attention values are rejected
        ({"use_bidirectional_attention": "invalid"}, "use_bidirectional_attention"),
        ({"use_bidirectional_attention": 1}, "use_bidirectional_attention"),
    ],
)
def test_invalid_shapes_are_refused(override: dict, expected_substr: str):
    """Inconsistent shapes and unsupported bidirectional attention are rejected."""
    msg = refusal(_make_config(**override))
    assert expected_substr in msg, f"expected {expected_substr!r} in {msg!r}"
