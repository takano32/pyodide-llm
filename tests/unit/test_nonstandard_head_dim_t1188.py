"""T1188: Verify non-standard `head_dim` values (72, 112, 70, decoupled 36) end-to-end on CPU/NumPy engine."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from llama2_convert import Safetensors, checkpoint_form, normalize
from llm import Llama
from made_up import hugging_face, synthetic_weights
from test_convert import converted, reader, safetensors_file


@pytest.mark.parametrize(
    ("dim", "n_heads", "n_kv_heads", "head_dim"),
    [
        (144, 2, 2, 72),   # non-standard multiple of 4 (head_dim=72)
        (224, 2, 1, 112),  # non-standard multiple of 4 with GQA (head_dim=112)
        (140, 2, 2, 70),   # even, non-multiple of 4 (CPU must handle cleanly; GPU falls back)
        (64, 2, 1, 36),    # decoupled head_dim != dim // n_heads (head_dim=36)
    ],
)
def test_nonstandard_head_dim_convert_infer_and_reset(
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> None:
    cfg, weights = synthetic_weights(
        dim=dim,
        hidden_dim=dim * 2,
        n_layers=2,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=320,
        seq_len=16,
        shared=True,
        seed=head_dim,
        head_size=head_dim,
    )
    tensors, hf_cfg = hugging_face(cfg, weights, shared=True)
    hf_cfg["head_dim"] = head_dim
    source = Safetensors(reader(safetensors_file(tensors)))
    raw_bin = converted(source, hf_cfg, dtype="float32")
    form = checkpoint_form(normalize(hf_cfg), source)
    raw_tok = pack_tokenizer(tiny_vocab(320))

    model = Llama(raw_bin, raw_tok, dtype="float32", kernels=None, **form)
    assert model.head_size == head_dim

    tokens = [1, 5, 9, 13]
    first = model.forward_many_logits(tokens, pos=0)
    assert first.shape == (len(tokens), 320)
    assert np.all(np.isfinite(first))
    assert float(np.max(np.abs(first))) > 0.0

    model.reset_state()
    second = model.forward_many_logits(tokens, pos=0)
    np.testing.assert_allclose(second, first, atol=1e-5, rtol=1e-5)
