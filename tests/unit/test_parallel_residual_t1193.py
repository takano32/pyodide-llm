"""T1193: Verify Parallel Residual (Attention + FFN reading pre-attention x) numerical accuracy."""
from __future__ import annotations

import numpy as np
from conftest import pack_tokenizer, tiny_vocab
from llama2_convert import Safetensors, normalize, rotary_dim
from llm import Llama
from test_convert import converted, reader, safetensors_file
from test_stablelm import reference as stablelm_reference
from test_stablelm import stablelm_model

TOKENS = [1, 5, 9, 13, 4]


def test_parallel_residual_stablelm_matches_float64_and_differs_from_sequential() -> None:
    """Parallel residual (FFN reads pre-attention x) must match float64 reference and differ from sequential."""
    tensors, hf_cfg = stablelm_model(rotary_pct=0.25, qkv_bias=True, parallel=True, seed=71)
    ckpt = converted(Safetensors(reader(safetensors_file(tensors))), hf_cfg, "float32")
    tok = pack_tokenizer(tiny_vocab(320))
    rot = rotary_dim(normalize(hf_cfg))

    par_model = Llama(ckpt, tok, arch="stablelm", bias=True, rotary=rot, parallel_residual=True)
    seq_model = Llama(ckpt, tok, arch="stablelm", bias=True, rotary=rot, parallel_residual=False)

    want_par = np.stack(stablelm_reference(tensors, hf_cfg, TOKENS), axis=0)
    got_par = par_model.forward_many_logits(TOKENS, pos=0)
    got_seq = seq_model.forward_many_logits(TOKENS, pos=0)

    np.testing.assert_allclose(got_par, want_par, rtol=1e-4, atol=1e-4)
    assert float(np.max(np.abs(got_par - got_seq))) > 1e-2, (
        "Parallel residual must read pre-attention input x0 rather than post-attention x0 + o"
    )

    # Reset and re-run determinism
    par_model.reset_state()
    got_par_2 = par_model.forward_many_logits(TOKENS, pos=0)
    np.testing.assert_allclose(got_par_2, got_par, rtol=1e-6, atol=1e-6)
