"""T1189: Verify mixed Q/K/V/O bias combinations (`bq`/`bk`/`bv`/`bo`) across engine forward paths."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from llama2_convert import Safetensors, checkpoint_form, normalize, rotary_dim
from llm import Llama
from made_up import hugging_face, qwen2, synthetic_weights
from test_convert import converted, reader, safetensors_file
from test_gpt2 import gpt2_model
from test_gpt2 import reference as gpt2_reference
from test_stablelm import reference as stablelm_reference
from test_stablelm import stablelm_model

TOKENS = [1, 3, 7, 11]


def test_qkv_bias_only_stablelm_matches_float64_reference() -> None:
    """StableLM with q/k/v bias (and no o_bias) matches exact float64 reference."""
    tensors, hf_cfg = stablelm_model(rotary_pct=0.25, qkv_bias=True, parallel=False, seed=42)
    source = Safetensors(reader(safetensors_file(tensors)))
    raw_bin = converted(source, hf_cfg, dtype="float32")
    form = checkpoint_form(normalize(hf_cfg), source)
    model = Llama(raw_bin, pack_tokenizer(tiny_vocab(320)), dtype="float32", kernels=None, rotary=rotary_dim(normalize(hf_cfg)), **form)

    assert model.bq is not None and model.bk is not None and model.bv is not None
    assert model.bo is None

    got = model.forward_many_logits(TOKENS, pos=0)
    ref = np.stack(stablelm_reference(tensors, hf_cfg, TOKENS), axis=0)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_full_qkv_and_o_bias_gpt2_matches_float64_reference() -> None:
    """GPT-2 with q/k/v/o biases matches exact float64 reference."""
    tensors, hf_cfg = gpt2_model(seed=43, shared=True)
    source = Safetensors(reader(safetensors_file(tensors)))
    raw_bin = converted(source, hf_cfg, dtype="float32")
    form = checkpoint_form(normalize(hf_cfg), source)
    model = Llama(raw_bin, pack_tokenizer(tiny_vocab(320)), dtype="float32", kernels=None, **form)

    assert model.bq is not None and model.bk is not None and model.bv is not None
    assert model.bo is not None

    got = model.forward_many_logits(TOKENS, pos=0)
    ref = np.stack(gpt2_reference(tensors, TOKENS, shared=True), axis=0)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("use_q", "use_k", "use_v", "use_o"),
    [
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
        (True, False, True, True),
        (False, True, True, False),
    ],
)
def test_asymmetric_partial_qkv_o_bias_changes_logits_and_matches_zero_padded_equivalent(
    use_q: bool,
    use_k: bool,
    use_v: bool,
    use_o: bool,
) -> None:
    """Asymmetric combinations of bq/bk/bv/bo must match an explicit all-4-bias model with zeros for omitted terms."""
    cfg, weights = synthetic_weights(
        dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=320, seq_len=16, shared=True, seed=99,
    )
    tensors, hf_cfg = hugging_face(cfg, weights, shared=True)
    source = Safetensors(reader(safetensors_file(tensors)))
    raw_bin = converted(source, hf_cfg, dtype="float32")
    form = checkpoint_form(normalize(hf_cfg), source)
    tok = pack_tokenizer(tiny_vocab(320))

    rng = np.random.default_rng(1234)
    bq_val = (rng.standard_normal((2, 32)) * 0.4).astype(np.float32)
    bk_val = (rng.standard_normal((2, 16)) * 0.4).astype(np.float32)
    bv_val = (rng.standard_normal((2, 16)) * 0.4).astype(np.float32)
    bo_val = (rng.standard_normal((2, 32)) * 0.4).astype(np.float32)

    # Baseline without any bias
    base_model = Llama(raw_bin, tok, dtype="float32", kernels=None, **form)
    base_logits = base_model.forward_many_logits(TOKENS, pos=0)

    # Partial-bias model (some attributes set, others remain None)
    partial_model = Llama(raw_bin, tok, dtype="float32", kernels=None, **form)
    partial_model.bq = bq_val if use_q else None
    partial_model.bk = bk_val if use_k else None
    partial_model.bv = bv_val if use_v else None
    partial_model.bo = bo_val if use_o else None
    partial_logits = partial_model.forward_many_logits(TOKENS, pos=0)

    # Reference model with all 4 biases populated (zeros for disabled biases)
    ref_model = Llama(raw_bin, tok, dtype="float32", kernels=None, **form)
    ref_model.bq = bq_val if use_q else np.zeros_like(bq_val)
    ref_model.bk = bk_val if use_k else np.zeros_like(bk_val)
    ref_model.bv = bv_val if use_v else np.zeros_like(bv_val)
    ref_model.bo = bo_val if use_o else np.zeros_like(bo_val)
    ref_logits = ref_model.forward_many_logits(TOKENS, pos=0)

    np.testing.assert_allclose(partial_logits, ref_logits, atol=1e-5, rtol=1e-5)
    assert float(np.max(np.abs(partial_logits - base_logits))) > 1e-3, (
        "Enabling bias must visibly affect output logits (no silent bias drop)"
    )


def test_qwen2_qkv_bias_without_o_bias_deterministic_reset() -> None:
    cfg, weights = synthetic_weights(
        dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=320, seq_len=16, shared=True, seed=55,
    )
    tensors, hf_cfg = qwen2(cfg, weights, shared=True, seed=55)
    source = Safetensors(reader(safetensors_file(tensors)))
    raw_bin = converted(source, hf_cfg, dtype="float32")
    form = checkpoint_form(normalize(hf_cfg), source)
    model = Llama(raw_bin, pack_tokenizer(tiny_vocab(320)), dtype="float32", kernels=None, **form)

    assert model.bq is not None and model.bk is not None and model.bv is not None
    assert model.bo is None
    first = model.forward_many_logits(TOKENS, pos=0)
    model.reset_state()
    second = model.forward_many_logits(TOKENS, pos=0)
    np.testing.assert_allclose(second, first, atol=1e-5, rtol=1e-5)
