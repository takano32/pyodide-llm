"""T1194: Conversion & inference scaling consistency audit across Gemma 2/3/4, PLaMo 3, BitNet, and Granite."""
from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import gemma3_model, naive_gemma3_logits, naive_gemma4_logits
from convert.families.llama import GRANITE, granite_scale
from convert.families.plamo3 import PLAMO3_NORMS, plamo3_gguf_marks
from made_up import bitnet_model, gemma2_model, gemma4_model, plamo3_model
from test_bitnet import conversion as bitnet_conversion
from test_bitnet import engine as bitnet_engine
from test_bitnet import naive_bitnet_logits
from test_gemma2 import engine as gemma2_engine
from test_gemma2 import read as gemma2_read
from test_gemma3 import engine as gemma3_engine
from test_gemma4 import engine as gemma4_engine
from test_plamo3 import engine as plamo3_engine
from test_plamo3 import naive_plamo3_logits

TOKENS = [1, 4, 7, 11]


@pytest.mark.parametrize("shared", [True, False])
def test_gemma3_embedding_and_final_norm_scaling_consistency(shared: bool) -> None:
    """Gemma 3 folds sqrt(dim) into embedding and cancels 1/sqrt(dim) in rms_final_weight iff shared=True."""
    tensors, hf_cfg = gemma3_model(shared=shared, seed=101)
    scale = math.sqrt(hf_cfg["hidden_size"])
    model, _ = gemma3_engine(tensors, hf_cfg, dtype="float32")

    np.testing.assert_allclose(
        model.token_embedding_table,
        tensors["model.embed_tokens.weight"].astype(np.float32) * scale,
        rtol=1e-5,
        atol=1e-5,
    )
    expected_final = (1.0 + tensors["model.norm.weight"].astype(np.float32)) * (1.0 / scale if shared else 1.0)
    np.testing.assert_allclose(model.rms_final_weight, expected_final, rtol=1e-5, atol=1e-5)

    got = model.forward_many_logits(TOKENS, pos=0)
    want = np.stack(naive_gemma3_logits(tensors, hf_cfg, TOKENS), axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_gemma2_embedding_and_query_pre_attn_scalar_consistency() -> None:
    """Gemma 2 applies sqrt(dim) embedding scaling and query_pre_attn_scalar without double-scaling."""
    tensors, hf_cfg = gemma2_model(seed=102)
    scale = math.sqrt(hf_cfg["hidden_size"])
    model = gemma2_engine(tensors, hf_cfg, dtype="float32")

    np.testing.assert_allclose(
        model.token_embedding_table,
        tensors["model.embed_tokens.weight"].astype(np.float32) * scale,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        model.rms_final_weight,
        (1.0 + tensors["model.norm.weight"].astype(np.float32)) / scale,
        rtol=1e-5,
        atol=1e-5,
    )

    got = model.forward_many_logits(TOKENS, pos=0)
    want = np.stack(naive_gemma3_logits(tensors, gemma2_read(hf_cfg), TOKENS), axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_gemma4_embedding_and_layer_scale_applied_exactly_once() -> None:
    """Gemma 4 applies sqrt(dim) embedding scale, 1/sqrt(dim) final norm cancel, and per-layer layer_scale once."""
    tensors, hf_cfg = gemma4_model(seed=103)
    for layer_idx in range(hf_cfg["num_hidden_layers"]):
        key = f"model.layers.{layer_idx}.layer_scalar"
        if key in tensors:
            tensors[key] = np.array([0.75 + 0.15 * layer_idx], dtype=np.float32)

    scale = math.sqrt(hf_cfg["hidden_size"])
    model, _ = gemma4_engine(tensors, hf_cfg, dtype="float32")

    np.testing.assert_allclose(
        model.token_embedding_table,
        tensors["model.embed_tokens.weight"].astype(np.float32) * scale,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        model.rms_final_weight,
        tensors["model.norm.weight"].astype(np.float32) / scale,
        rtol=1e-5,
        atol=1e-5,
    )

    got = model.forward_many_logits(TOKENS, pos=0)
    want = np.stack(naive_gemma4_logits(tensors, hf_cfg, TOKENS), axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_plamo3_norm_offsets_and_gguf_done_marks_prevent_double_offset() -> None:
    """PLaMo 3 applies (1+w) and residual post-norm offsets once in HF and marks them 'done' in GGUF."""
    tensors, hf_cfg = plamo3_model(seed=104)
    marks = plamo3_gguf_marks(hf_cfg)
    for name in PLAMO3_NORMS:
        assert marks[name] == {"done": "one"}
    assert marks["post_attention_norm"] == {"done": "plus"}
    assert marks["post_ffw_norm"] == {"done": "plus"}

    model, _ = plamo3_engine(tensors, hf_cfg, dtype="float32")
    # Embedding is unscaled for PLaMo 3
    np.testing.assert_allclose(
        model.token_embedding_table,
        tensors["model.embed_tokens.weight"].astype(np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    got = model.forward_many_logits(TOKENS, pos=0)
    want = np.stack(naive_plamo3_logits(tensors, hf_cfg, TOKENS), axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_bitnet_per_matrix_weight_scale_consistency() -> None:
    """BitNet applies each ternary matrix's weight_scale once without dropping or double-applying it."""
    tensors, _, hf_cfg = bitnet_model(seed=105)
    model = bitnet_engine(bitnet_conversion(tensors, hf_cfg, dtype="float32"))
    np.testing.assert_allclose(
        model.token_embedding_table,
        tensors["model.embed_tokens.weight"].astype(np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    got = model.forward_many_logits(TOKENS, pos=0)
    want = np.stack(naive_bitnet_logits(tensors, hf_cfg, TOKENS), axis=0)
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4)


def test_granite_attention_multiplier_and_non_unit_multiplier_refusal() -> None:
    """Granite folds attention_multiplier * sqrt(head_dim) into wq and explicitly refuses non-unit multipliers."""
    cfg = {
        "model_type": "granite",
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "attention_multiplier": 0.125,
    }
    assert math.isclose(granite_scale(cfg), 0.125 * math.sqrt(16), rel_tol=1e-6)

    for bad_key in ("embedding_multiplier", "residual_multiplier", "logits_scaling"):
        bad_cfg = {
            "model_type": "granite",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 320,
            "hidden_act": "silu",
            bad_key: 1.5,
        }
        with pytest.raises(ValueError, match=bad_key):
            GRANITE.check(bad_cfg)
