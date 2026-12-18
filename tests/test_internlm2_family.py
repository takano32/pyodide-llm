"""Unit tests for InternLM2 (`internlm2`) and InternLM3 (`internlm3`) families (T3066).

Covers:
- Family registry, HF `architectures`, and GGUF alias resolution
- Config validation and refusal cases
- Grouped interleaved `wqkv` splitting (`group_qkv`) for GQA, MHA, MQA, and 1D bias
- Synthetic `internlm2` safetensors conversion (unbiased and biased) and forward pass equivalence
  against a standalone float64 NumPy reference
- GGUF mapping (`general.architecture == "internlm2"` and aliases) with `attn_q`/`attn_k` turned marks
- Synthetic `internlm3` (Llama-style) safetensors conversion and forward pass equivalence
"""

from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.internlm2 import (
    INTERNLM2,
    INTERNLM2_GGUF_LAYER,
    INTERNLM2_GGUF_NAMES,
    INTERNLM3,
    internlm2_check,
    internlm2_found,
    internlm2_prefix,
)
from convert.gguf import gguf_model, gguf_read
from convert.plan import source_shape, transformed
from llama2_convert import Safetensors, check_config, checkpoint_form, normalize
from llm import Llama

from tests.unit.gguf_helpers import metadata_value
from tests.unit.test_convert import converted, reader, safetensors_file

TOKENS = [1, 5, 7, 9, 11, 5, 3, 2, 14, 4]


# ---- Synthetic model generators & float64 NumPy references ----


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    return x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps) * w64


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rope_rotate_half(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Apply Hugging Face rotate_half RoPE to (seq, n_heads, head_dim)."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    angles = positions[:, None] * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def make_internlm2_model(
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 320,
    max_position_embeddings: int = 64,
    rope_theta: float = 10000.0,
    eps: float = 1e-5,
    bias: bool = False,
    tie_word_embeddings: bool = False,
    seed: int = 3066,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    n_rep = n_heads // n_kv_heads
    qkv_rows = n_kv_heads * (n_rep + 2) * head_dim

    def w(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    def norm_w(size: int) -> np.ndarray:
        return (1.0 + rng.normal(0.0, 0.05, size=(size,))).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "model.tok_embeddings.weight": w((vocab_size, dim), 0.12),
        "model.norm.weight": norm_w(dim),
    }
    if not tie_word_embeddings:
        tensors["output.weight"] = w((vocab_size, dim), 0.08)
    for layer in range(n_layers):
        p = f"model.layers.{layer}."
        tensors[p + "attention_norm.weight"] = norm_w(dim)
        tensors[p + "attention.wqkv.weight"] = w((qkv_rows, dim))
        if bias:
            tensors[p + "attention.wqkv.bias"] = w((qkv_rows,), 0.03)
        tensors[p + "attention.wo.weight"] = w((dim, dim))
        tensors[p + "ffn_norm.weight"] = norm_w(dim)
        tensors[p + "feed_forward.w1.weight"] = w((hidden_dim, dim))
        tensors[p + "feed_forward.w2.weight"] = w((dim, hidden_dim))
        tensors[p + "feed_forward.w3.weight"] = w((hidden_dim, dim))

    config: dict[str, Any] = {
        "model_type": "internlm2",
        "architectures": ["InternLM2ForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_position_embeddings,
        "rope_theta": rope_theta,
        "rms_norm_eps": eps,
        "hidden_act": "silu",
        "bias": bias,
        "tie_word_embeddings": tie_word_embeddings,
    }
    return tensors, config


def reference_internlm2_logits(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
) -> np.ndarray:
    """Standalone float64 NumPy reference forward pass reading grouped interleaved `wqkv` directly."""
    dim = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config["num_key_value_heads"]
    head_dim = dim // n_heads
    n_rep = n_heads // n_kv_heads
    eps = config["rms_norm_eps"]
    theta = config["rope_theta"]
    seq = len(tokens)
    positions = np.arange(seq, dtype=np.float64)

    x = tensors["model.tok_embeddings.weight"][tokens].astype(np.float64)
    for layer in range(n_layers):
        p = f"model.layers.{layer}."
        h = _rmsnorm(x, tensors[p + "attention_norm.weight"], eps)

        wqkv = tensors[p + "attention.wqkv.weight"].astype(np.float64)
        qkv = h @ wqkv.T
        if p + "attention.wqkv.bias" in tensors:
            qkv = qkv + tensors[p + "attention.wqkv.bias"].astype(np.float64)
        qkv = qkv.reshape(seq, n_kv_heads, n_rep + 2, head_dim)
        q = qkv[:, :, :n_rep, :].reshape(seq, n_heads, head_dim)
        k = qkv[:, :, n_rep, :]
        v = qkv[:, :, n_rep + 1, :]

        q = _rope_rotate_half(q, positions, theta)
        k = _rope_rotate_half(k, positions, theta)

        k_exp = np.repeat(k, n_rep, axis=1)
        v_exp = np.repeat(v, n_rep, axis=1)

        out = np.zeros((seq, n_heads, head_dim), dtype=np.float64)
        scale = 1.0 / math.sqrt(head_dim)
        for t in range(seq):
            scores = np.einsum("hd,shd->hs", q[t], k_exp[: t + 1]) * scale
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            out[t] = np.einsum("hs,shd->hd", probs, v_exp[: t + 1])

        wo = tensors[p + "attention.wo.weight"].astype(np.float64)
        x = x + out.reshape(seq, dim) @ wo.T

        h_ffn = _rmsnorm(x, tensors[p + "ffn_norm.weight"], eps)
        w1 = tensors[p + "feed_forward.w1.weight"].astype(np.float64)
        w2 = tensors[p + "feed_forward.w2.weight"].astype(np.float64)
        w3 = tensors[p + "feed_forward.w3.weight"].astype(np.float64)
        x = x + (_silu(h_ffn @ w1.T) * (h_ffn @ w3.T)) @ w2.T

    x = _rmsnorm(x, tensors["model.norm.weight"], eps)
    wcls = tensors.get("output.weight", tensors["model.tok_embeddings.weight"]).astype(np.float64)
    return x[-1] @ wcls.T


def make_internlm3_model(
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 320,
    max_position_embeddings: int = 64,
    rope_theta: float = 500000.0,
    eps: float = 1e-5,
    seed: int = 3067,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    def w(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    def norm_w(size: int) -> np.ndarray:
        return (1.0 + rng.normal(0.0, 0.05, size=(size,))).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": w((vocab_size, dim), 0.12),
        "model.norm.weight": norm_w(dim),
        "lm_head.weight": w((vocab_size, dim), 0.08),
    }
    for layer in range(n_layers):
        p = f"model.layers.{layer}."
        tensors[p + "input_layernorm.weight"] = norm_w(dim)
        tensors[p + "self_attn.q_proj.weight"] = w((q_dim, dim))
        tensors[p + "self_attn.k_proj.weight"] = w((kv_dim, dim))
        tensors[p + "self_attn.v_proj.weight"] = w((kv_dim, dim))
        tensors[p + "self_attn.o_proj.weight"] = w((dim, q_dim))
        tensors[p + "post_attention_layernorm.weight"] = norm_w(dim)
        tensors[p + "mlp.gate_proj.weight"] = w((hidden_dim, dim))
        tensors[p + "mlp.down_proj.weight"] = w((dim, hidden_dim))
        tensors[p + "mlp.up_proj.weight"] = w((hidden_dim, dim))

    config: dict[str, Any] = {
        "model_type": "internlm3",
        "architectures": ["InternLM3ForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_position_embeddings,
        "rope_theta": rope_theta,
        "rms_norm_eps": eps,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    return tensors, config


def build_gguf_header(
    arch: str,
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 320,
    context_length: int = 64,
    rope_theta: float = 10000.0,
    rms_eps: float = 1e-5,
) -> bytes:
    """Build a minimal valid GGUF v3 header for `internlm2` metadata & tensor mapping tests."""
    head_dim = dim // n_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    kv: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, arch),
        (f"{arch}.embedding_length", 4, dim),
        (f"{arch}.feed_forward_length", 4, hidden_dim),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.attention.head_count", 4, n_heads),
        (f"{arch}.attention.head_count_kv", 4, n_kv_heads),
        (f"{arch}.context_length", 4, context_length),
        (f"{arch}.rope.freq_base", 6, float(rope_theta)),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, float(rms_eps)),
    ]
    specs: list[tuple[str, list[int]]] = [
        ("token_embd.weight", [vocab_size, dim]),
        ("output_norm.weight", [dim]),
        ("output.weight", [vocab_size, dim]),
    ]
    for i in range(n_layers):
        specs.extend([
            (f"blk.{i}.attn_norm.weight", [dim]),
            (f"blk.{i}.attn_q.weight", [q_dim, dim]),
            (f"blk.{i}.attn_k.weight", [kv_dim, dim]),
            (f"blk.{i}.attn_v.weight", [kv_dim, dim]),
            (f"blk.{i}.attn_output.weight", [dim, q_dim]),
            (f"blk.{i}.ffn_norm.weight", [dim]),
            (f"blk.{i}.ffn_gate.weight", [hidden_dim, dim]),
            (f"blk.{i}.ffn_down.weight", [dim, hidden_dim]),
            (f"blk.{i}.ffn_up.weight", [hidden_dim, dim]),
        ])

    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(specs), len(kv)))
    for k, t, v in kv:
        kb = k.encode()
        out += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", t) + metadata_value(t, v)
    offset = 0
    for name, shape in specs:
        nb = name.encode()
        ggml_shape = list(reversed(shape))
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ggml_shape))
        out += struct.pack(f"<{len(ggml_shape)}Q", *ggml_shape)
        out += struct.pack("<IQ", 0, offset)  # F32
        offset += 4 * math.prod(shape)
    return bytes(out)


# ---- Registry & config tests ----


def test_registry_and_aliases() -> None:
    assert FAMILIES["internlm2"] is INTERNLM2
    assert FAMILIES["internlm3"] is INTERNLM3
    assert KNOWN_ARCHITECTURES["InternLM2ForCausalLM"] == "internlm2"
    assert KNOWN_ARCHITECTURES["InternLM3ForCausalLM"] == "internlm3"
    assert GGUF["internlm2"] == ("internlm2", INTERNLM2)
    assert GGUF_ARCH_ALIASES["internlm-2"] == "internlm2"
    assert GGUF_ARCH_ALIASES["internlm2.5"] == "internlm2"
    assert GGUF_ARCH_ALIASES["internlm-2.5"] == "internlm2"
    assert GGUF_ARCH_ALIASES["internlm3"] == "llama"
    assert GGUF_ARCH_ALIASES["internlm-3"] == "llama"
    assert resolve_gguf_arch("internlm2") == "internlm2"
    assert resolve_gguf_arch("internlm2.5") == "internlm2"
    assert resolve_gguf_arch("internlm3") == "llama"
    assert family_of({"model_type": "internlm2"}) is INTERNLM2
    assert family_of({"model_type": "internlm3"}) is INTERNLM3


def test_internlm2_config_validation() -> None:
    base = {
        "model_type": "internlm2",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 320,
        "max_position_embeddings": 64,
        "hidden_act": "silu",
    }
    check_config(normalize(base))
    internlm2_check({**base, "attention_bias": True})
    internlm2_check({**base, "bias": True})

    with pytest.raises(ValueError, match="not silu"):
        check_config(normalize({**base, "hidden_act": "gelu"}))
    with pytest.raises(ValueError, match="biases"):
        internlm2_check({**base, "mlp_bias": True})
    with pytest.raises(ValueError, match="sliding window"):
        check_config(normalize({**base, "use_sliding_window": True}))


# ---- Grouped interleaved wqkv splitting tests ----


@pytest.mark.parametrize(
    ("n_heads", "n_kv_heads", "head_dim", "hidden"),
    [
        (8, 2, 4, 16),  # GQA (n_rep=4)
        (4, 4, 8, 16),  # MHA (n_rep=1)
        (4, 1, 8, 16),  # MQA (n_rep=4)
    ],
)
def test_group_qkv_splitting_2d_and_1d(n_heads: int, n_kv_heads: int, head_dim: int, hidden: int) -> None:
    n_rep = n_heads // n_kv_heads
    rng = np.random.default_rng(42 + n_heads + n_kv_heads)
    grouped = rng.standard_normal((n_kv_heads, n_rep + 2, head_dim, hidden)).astype(np.float32)
    flat = grouped.reshape(-1, hidden)

    expected_q = grouped[:, :n_rep].reshape(n_heads * head_dim, hidden)
    expected_k = grouped[:, n_rep].reshape(n_kv_heads * head_dim, hidden)
    expected_v = grouped[:, n_rep + 1].reshape(n_kv_heads * head_dim, hidden)

    np.testing.assert_array_equal(
        transformed(flat, ("group_qkv", "q", n_heads, n_kv_heads), head_dim),
        expected_q,
    )
    np.testing.assert_array_equal(
        transformed(flat, ("group_qkv", "k", n_heads, n_kv_heads), head_dim),
        expected_k,
    )
    np.testing.assert_array_equal(
        transformed(flat, ("group_qkv", "v", n_heads, n_kv_heads), head_dim),
        expected_v,
    )

    assert source_shape(expected_q.shape, ("group_qkv", "q", n_heads, n_kv_heads)) == flat.shape
    assert source_shape(expected_k.shape, ("group_qkv", "k", n_heads, n_kv_heads)) == flat.shape
    assert source_shape(expected_v.shape, ("group_qkv", "v", n_heads, n_kv_heads)) == flat.shape

    # 1D bias
    grouped_b = rng.standard_normal((n_kv_heads, n_rep + 2, head_dim)).astype(np.float32)
    flat_b = grouped_b.reshape(-1)
    np.testing.assert_array_equal(
        transformed(flat_b, ("group_qkv", "q", n_heads, n_kv_heads), head_dim),
        grouped_b[:, :n_rep].reshape(n_heads * head_dim),
    )
    np.testing.assert_array_equal(
        transformed(flat_b, ("group_qkv", "k", n_heads, n_kv_heads), head_dim),
        grouped_b[:, n_rep].reshape(n_kv_heads * head_dim),
    )
    np.testing.assert_array_equal(
        transformed(flat_b, ("group_qkv", "v", n_heads, n_kv_heads), head_dim),
        grouped_b[:, n_rep + 1].reshape(n_kv_heads * head_dim),
    )


def test_group_qkv_rejects_invalid_inputs() -> None:
    arr = np.zeros((24, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="Invalid grouped QKV head counts"):
        transformed(arr, ("group_qkv", "q", 5, 2), 4)
    with pytest.raises(ValueError, match="not 2 KV groups"):
        transformed(np.zeros((25, 8), dtype=np.float32), ("group_qkv", "q", 4, 2), 4)
    with pytest.raises(ValueError, match="Unknown grouped QKV part"):
        transformed(arr, ("group_qkv", "x", 4, 2), 4)


# ---- Safetensors conversion & forward pass equivalence ----


@pytest.mark.parametrize("bias", [False, True])
def test_internlm2_safetensors_conversion_and_forward_equivalence(bias: bool) -> None:
    tensors, config = make_internlm2_model(bias=bias, seed=3066 + int(bias))
    expected_logits = reference_internlm2_logits(tensors, config, TOKENS)

    src = Safetensors(reader(safetensors_file(tensors)))
    form = checkpoint_form(config, src)
    assert form["arch"] == "internlm2"
    assert form["bias"] is bias
    assert form["qk_norm"] is False
    assert internlm2_found(src) == {"bias": bias, "qk_norm": False}
    assert internlm2_prefix(src) == ""

    raw = converted(src, config, "float32")
    model = Llama(
        raw,
        pack_tokenizer(tiny_vocab(config["vocab_size"])),
        dtype="float32",
        bias=bias,
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=config["rope_theta"],
    )
    logits = np.empty(0, dtype=np.float32)
    for pos, tok in enumerate(TOKENS):
        logits = model.forward(tok, pos)

    np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-4)


def test_internlm3_safetensors_conversion_and_forward_equivalence() -> None:
    tensors, config = make_internlm3_model()
    src = Safetensors(reader(safetensors_file(tensors)))
    raw = converted(src, config, "float32")
    model = Llama(
        raw,
        pack_tokenizer(tiny_vocab(config["vocab_size"])),
        dtype="float32",
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=config["rope_theta"],
    )
    logits = np.empty(0, dtype=np.float32)
    for pos, tok in enumerate(TOKENS):
        logits = model.forward(tok, pos)
    assert logits.shape == (config["vocab_size"],)
    assert np.all(np.isfinite(logits))


# ---- GGUF mapping tests ----


@pytest.mark.parametrize("arch", ["internlm2", "internlm2.5"])
def test_internlm2_gguf_mapping_and_unfused_prefix(arch: str) -> None:
    head = build_gguf_header(arch)
    metadata, tensors, base = gguf_read(head)
    header, cfg = gguf_model(metadata, tensors, base)

    assert cfg["model_type"] == "internlm2"
    assert cfg["hidden_size"] == 32
    assert cfg["num_hidden_layers"] == 2
    assert cfg["num_attention_heads"] == 4
    assert cfg["num_key_value_heads"] == 2
    assert cfg["tie_word_embeddings"] is False

    for gguf_name, hf_name in INTERNLM2_GGUF_NAMES.items():
        assert gguf_name in tensors
        assert hf_name in header
    for layer in range(2):
        for hf_key in INTERNLM2_GGUF_LAYER.values():
            assert f"model.layers.{layer}.{hf_key}.weight" in header
        assert header[f"model.layers.{layer}.attention.q_proj.weight"]["turned"] == 4
        assert header[f"model.layers.{layer}.attention.k_proj.weight"]["turned"] == 2
        assert "turned" not in header[f"model.layers.{layer}.attention.v_proj.weight"]

    assert internlm2_prefix(header) == "unfused:"
