"""Unit tests for T1587: unified fast tiny-model conversion fixture (vocab=256, layers=1, hidden=32)."""

from __future__ import annotations

import struct
import time
from pathlib import Path

import convert_hf
import numpy as np
import pytest
from llm import Llama, check_tokenizer, checkpoint_dtype
from tiny_convert_fixture import (
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_NUM_LAYERS,
    DEFAULT_VOCAB_SIZE,
    TinyModelSpec,
    convert_tiny_model,
    create_tiny_hf_model,
)


def test_default_tiny_fixture_geometry_and_determinism(tmp_path: Path) -> None:
    fx_a = create_tiny_hf_model(tmp_path, dirname="run_a")
    fx_b = create_tiny_hf_model(tmp_path, dirname="run_b")

    assert fx_a.spec.vocab_size == DEFAULT_VOCAB_SIZE == 256
    assert fx_a.spec.num_hidden_layers == DEFAULT_NUM_LAYERS == 1
    assert fx_a.spec.hidden_size == DEFAULT_HIDDEN_SIZE == 32

    assert fx_a.config == fx_b.config
    assert fx_a.weights_path.read_bytes() == fx_b.weights_path.read_bytes()
    assert fx_a.tokenizer_path.read_bytes() == fx_b.tokenizer_path.read_bytes()

    # Verify key tensor shapes
    assert fx_a.tensors["model.embed_tokens.weight"].shape == (256, 32)
    assert fx_a.tensors["model.layers.0.self_attn.q_proj.weight"].shape == (32, 32)
    assert fx_a.tensors["model.layers.0.self_attn.k_proj.weight"].shape == (32, 32)
    assert fx_a.tensors["model.layers.0.mlp.gate_proj.weight"].shape == (64, 32)
    assert fx_a.tensors["model.layers.0.mlp.down_proj.weight"].shape == (32, 64)
    assert "lm_head.weight" not in fx_a.tensors
    assert len(fx_a.tokenizer["model"]["vocab"]) == 256


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_tiny_fixture_end_to_end_conversion_speed_and_validity(
    tmp_path: Path, dtype: str
) -> None:
    t0 = time.perf_counter()
    fx = create_tiny_hf_model(tmp_path)
    out_bin, tok_bin = convert_tiny_model(fx, tmp_path / "out", dtype=dtype)  # type: ignore[arg-type]
    elapsed = time.perf_counter() - t0

    # Fast smoke guarantee: tiny model generation + conversion finishes well under 2 seconds
    assert elapsed < 2.0

    raw = out_bin.read_bytes()
    header = struct.unpack_from("<7i", raw, 0)
    assert header[0] == 32  # dim
    assert header[1] == 64  # hidden_dim
    assert header[2] == 1  # n_layers
    assert header[3] == 4  # n_heads
    assert header[4] == 4  # n_kv_heads
    assert abs(header[5]) == 256  # vocab_size (positive = shared/tied)
    assert header[5] > 0
    assert header[6] == 64  # seq_len
    assert checkpoint_dtype(header, len(raw)) == dtype

    tok_raw = tok_bin.read_bytes()
    check_tokenizer(tok_raw, header)

    # Dry-run predicted size matches actual output size
    report = convert_hf.dry_run(fx.model_dir, dtype=dtype, max_seq_len=64)
    assert report["output_bytes"] == len(raw)

    # Converted float32 checkpoint executes cleanly in the Llama engine
    if dtype == "float32":
        model = Llama(raw, tok_raw, tokenizer_kind="unigram")
        generated = list(model.generate(" t0 t1", steps=4))
        assert len(generated) > 0


def test_tiny_fixture_custom_overrides_gqa_untied_and_half_precision(tmp_path: Path) -> None:
    spec = TinyModelSpec(
        vocab_size=256,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        seed=42,
        safetensors_dtype="BF16",
    )
    fx = create_tiny_hf_model(
        tmp_path,
        spec,
        dirname="custom_gqa",
        config_overrides={"rope_theta": 500000.0},
    )
    assert fx.config["rope_theta"] == 500000.0
    assert fx.tensors["model.layers.0.self_attn.k_proj.weight"].shape == (16, 32)
    assert fx.tensors["lm_head.weight"].shape == (256, 32)

    out_bin, tok_bin = convert_tiny_model(fx, tmp_path / "out_gqa", dtype="float32", max_seq_len=32)
    raw = out_bin.read_bytes()
    header = struct.unpack_from("<7i", raw, 0)
    assert header == (32, 48, 2, 4, 2, -256, 32)
    check_tokenizer(tok_bin.read_bytes(), header)

    # Different seed produces different weights
    fx_other = create_tiny_hf_model(
        tmp_path,
        TinyModelSpec(seed=999),
        dirname="other_seed",
    )
    assert not np.array_equal(
        fx_other.tensors["model.embed_tokens.weight"],
        create_tiny_hf_model(tmp_path, dirname="default_seed").tensors["model.embed_tokens.weight"],
    )


def test_tiny_model_spec_validation_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        TinyModelSpec(vocab_size=2)
    with pytest.raises(ValueError, match="num_hidden_layers"):
        TinyModelSpec(num_hidden_layers=0)
    with pytest.raises(ValueError, match="divisible"):
        TinyModelSpec(hidden_size=30, num_attention_heads=4)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        TinyModelSpec(num_attention_heads=4, num_key_value_heads=3)
    with pytest.raises(ValueError, match="head_dim"):
        TinyModelSpec(hidden_size=12, num_attention_heads=4)
    with pytest.raises(ValueError, match="safetensors_dtype"):
        TinyModelSpec(safetensors_dtype="INT8")  # type: ignore[arg-type]
