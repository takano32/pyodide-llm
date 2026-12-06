"""T844.1 & T844.2: Tests for Qwen4 ViT (mmproj) vision encoder and text+image multimodal generation."""

import numpy as np
import pytest
from conftest import pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from engine.mmproj import SUPPORTED_PROJECTORS, generate_with_image, load_mmproj
from llm import Llama

from tests.unit.test_t284 import _make_mmproj_gguf


@pytest.mark.parametrize("projector", ["qwen3vl_merger", "qwen35vl_merger", "qwen4vl_merger", "qwen4exp_merger"])
def test_qwen4_mmproj_projectors_encode(projector: str):
    assert projector in SUPPORTED_PROJECTORS
    gguf_bytes = _make_mmproj_gguf(proj_dim=16, projector_type=projector)
    vision = load_mmproj(gguf_bytes)
    assert vision.projector_type == projector
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    embs = vision.encode(rgb)
    assert embs.ndim == 2
    assert embs.shape[1] == 16
    assert np.all(np.isfinite(embs))


@pytest.mark.parametrize("projector", ["qwen4vl_merger", "qwen4exp_merger"])
def test_qwen4_text_and_image_generation(projector: str):
    dim = 16
    config, weights = synthetic_weights(dim=dim, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=32, vocab_size=320, seq_len=128)
    model = Llama(pack_checkpoint(config, weights), pack_tokenizer(tiny_vocab(config["vocab_size"])))
    gguf_bytes = _make_mmproj_gguf(proj_dim=dim, projector_type=projector)
    rgba = np.full((16, 16, 4), 200, dtype=np.uint8).tobytes()
    prompt = "<|im_start|>user\nDescribe this image.<|im_end|>\n<|im_start|>assistant\n"
    pieces = list(generate_with_image(model, prompt, rgba, 16, 16, gguf_bytes, steps=4, temperature=0.0))
    assert isinstance(pieces, list)
    assert model.stats["prompt_tokens"] >= 5
    assert model.stats["sampled"] <= 4
    assert model.stats["tokens"] == model.stats["prompt_tokens"] + model.stats["sampled"]
