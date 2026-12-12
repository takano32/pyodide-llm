"""T1185: End-to-end smoke matrix across 18 model families.

For each model family:
  1. Synthesize tiny deterministic HF weights + config.json (zero network downloads).
  2. Convert to `.bin` via the production converter.
  3. Load via `engine.model.Llama` and run a multi-token forward pass.
  4. Verify all logits are finite and non-degenerate.
  5. Reset full model state via `model.reset_state()` (KV cache + recurrent/hybrid states).
  6. Re-run the exact same token sequence and assert deterministic logit equality.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from llama2_convert import Safetensors, checkpoint_form, normalize
from llm import Llama
from made_up import (
    bitnet_model,
    gemma2_model,
    gemma3_model,
    gemma4_model,
    hugging_face,
    lfm2_model,
    phi3_model,
    plamo3_model,
    qwen2,
    qwen3,
    qwen35_model,
    spark_model,
    synthetic_weights,
)
from test_convert import converted, reader, safetensors_file
from test_gpt2 import gpt2_model
from test_neox import neox_model
from test_stablelm import stablelm_model

TOKENS = [1, 2, 3, 4]


def _make_llama_variant(model_type: str, extra_config: dict | None = None, seed: int = 1):
    cfg, weights = synthetic_weights(
        dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=320, seq_len=24, shared=True, seed=seed,
    )
    tensors, hf_cfg = hugging_face(cfg, weights, shared=True)
    hf_cfg["model_type"] = model_type
    if extra_config:
        hf_cfg.update(extra_config)
    return tensors, hf_cfg


def _build_family(family: str):
    if family == "llama":
        return _make_llama_variant("llama", seed=1)
    if family == "mistral":
        return _make_llama_variant("mistral", {"sliding_window": 8}, seed=2)
    if family == "granite":
        return _make_llama_variant(
            "granite",
            {
                "embedding_multiplier": 1.0,
                "residual_multiplier": 1.0,
                "logits_scaling": 1.0,
                "attention_multiplier": 0.125,
            },
            seed=3,
        )
    if family == "smollm3":
        return _make_llama_variant("smollm3", {"no_rope_layers": [0, 1]}, seed=4)
    if family == "qwen2":
        cfg, weights = synthetic_weights(
            dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
            vocab_size=320, seq_len=24, shared=True, seed=5,
        )
        return qwen2(cfg, weights, shared=True, seed=5)
    if family == "qwen3":
        cfg, weights = synthetic_weights(
            dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
            vocab_size=320, seq_len=24, shared=True, seed=6,
        )
        return qwen3(cfg, weights, shared=True, seed=6)
    if family == "qwen3_5_text":
        return qwen35_model(
            dim=32, hidden_dim=64, n_layers=4, every=2, n_heads=4, n_kv_heads=2,
            head_dim=8, rotary=0.5, key_heads=2, value_heads=4, key_dim=8, value_dim=8,
            conv=4, vocab_size=320, seq_len=24, shared=True, seed=7,
        )
    if family == "lfm2":
        return lfm2_model(
            dim=32, block_ff_dim=64, kinds="caca",
            n_heads=4, n_kv_heads=2, taps=3, vocab_size=320, seq_len=24,
            shared=True, seed=8,
        )
    if family == "gemma2":
        return gemma2_model(
            dim=32, hidden_dim=64, kinds=("sliding_attention", "full_attention"),
            n_heads=4, n_kv_heads=2, head_dim=8, window=8, vocab_size=320,
            seq_len=24, shared=True, seed=9,
        )
    if family == "gemma3_text":
        return gemma3_model(
            dim=32, hidden_dim=64, kinds=("sliding_attention", "full_attention"),
            n_heads=4, n_kv_heads=2, head_dim=8, window=8, vocab_size=320,
            seq_len=24, shared=True, seed=10,
        )
    if family == "gemma4_text":
        return gemma4_model(
            dim=32, hidden_dim=64, kinds="sslssl",
            n_heads=4, n_kv_heads=1, head_dim=16, wide_head=32, window=4,
            vocab_size=320, seq_len=24, shared=True,
        )
    if family == "spark2_5":
        return spark_model(
            dim=32, hidden_dim=64, kinds=("sliding_attention", "full_attention"),
            n_heads=4, n_kv_heads=2, head_dim=8, window=8, vocab_size=320,
            seq_len=24, shared=True, seed=12,
        )
    if family == "plamo3":
        return plamo3_model(
            dim=32, hidden_dim=64, layers=4, pattern=4,
            n_heads=4, n_kv_heads=1, head_dim=32, window=4, vocab_size=320,
            seq_len=24, shared=True, seed=13,
        )
    if family == "bitnet":
        tensors, _truth, hf_cfg = bitnet_model(
            dim=128, hidden_dim=256, layers=2, n_heads=4, n_kv_heads=2,
            head_dim=64, vocab_size=320, seq_len=24, shared=True, seed=14,
        )
        return tensors, hf_cfg
    if family == "phi3":
        return phi3_model(
            dim=32, hidden_dim=64, layers=2, n_heads=4, n_kv_heads=2,
            vocab_size=320, seq_len=24, shared=True, seed=15,
        )
    if family == "stablelm":
        return stablelm_model(rotary_pct=0.25, qkv_bias=True, parallel=False, seed=16)
    if family == "gpt2":
        return gpt2_model(seed=17, shared=True)
    if family == "gpt_neox":
        return neox_model(rotary_pct=0.25, parallel=True, seed=18)
    raise ValueError(f"unknown family: {family}")


EIGHTEEN_FAMILIES = [
    "llama",
    "mistral",
    "granite",
    "smollm3",
    "qwen2",
    "qwen3",
    "qwen3_5_text",
    "lfm2",
    "gemma2",
    "gemma3_text",
    "gemma4_text",
    "spark2_5",
    "plamo3",
    "bitnet",
    "phi3",
    "stablelm",
    "gpt2",
    "gpt_neox",
]


@pytest.mark.parametrize("family", EIGHTEEN_FAMILIES)
def test_family_e2e_convert_infer_reset_reinfer(family: str) -> None:
    """Every one of the 18 model families converts, infers, resets cleanly, and reproduces identical logits."""
    tensors, hf_cfg = _build_family(family)
    source = Safetensors(reader(safetensors_file(tensors)))
    dtype = "float32"
    raw_bin = converted(source, hf_cfg, dtype=dtype)
    form = checkpoint_form(normalize(hf_cfg), source)
    raw_tok = pack_tokenizer(tiny_vocab(320))
    model = Llama(raw_bin, raw_tok, dtype=dtype, kernels=None, **form)

    first = model.forward_many_logits(TOKENS, pos=0)
    assert first.shape == (len(TOKENS), 320), f"{family}: unexpected logits shape {first.shape}"
    assert np.all(np.isfinite(first)), f"{family}: non-finite logits on first pass"
    assert float(np.max(np.abs(first))) > 0.0, f"{family}: degenerate all-zero logits"

    # Hybrid / stateful models must actually mutate their recurrent state during forward
    if model.states:
        assert any(float(np.max(np.abs(getattr(model, s)))) > 0.0 for s in model.states), (
            f"{family}: expected recurrent states {model.states} to be populated after forward"
        )

    model.reset_state()

    if model.states:
        for s in model.states:
            assert float(np.max(np.abs(getattr(model, s)))) == 0.0, (
                f"{family}: recurrent state {s} was not zeroed by reset_state()"
            )
        assert getattr(model, "state_at", 0) == 0

    second = model.forward_many_logits(TOKENS, pos=0)
    assert second.shape == first.shape
    assert np.all(np.isfinite(second)), f"{family}: non-finite logits on second pass"
    np.testing.assert_allclose(
        second, first, atol=1e-5, rtol=1e-5,
        err_msg=f"{family}: logits diverged after reset_state() + re-inference",
    )


def test_eighteen_families_count() -> None:
    assert len(EIGHTEEN_FAMILIES) == 18
    assert len(set(EIGHTEEN_FAMILIES)) == 18
