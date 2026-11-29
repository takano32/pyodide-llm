"""T332: Gemma 4 12B (model_type: gemma4_unified / gemma4_unified_text) with
num_global_key_value_heads != num_key_value_heads, attention_k_eq_v=True (no v_proj on full-attention layers),
and use_bidirectional_attention='vision'. Verifies conversion and NumPy forward pass against an independent
float64 reference."""
import json
import math
import struct

import numpy as np
import pytest

import llama2_convert
from conftest import pack_tokenizer, tiny_vocab
from llama2_convert import check_config, checkpoint_size, normalize
from llama2_numpy import Llama
from test_convert import safetensors_file
from test_gguf import unigram


def _rmsnorm(x, w, eps):
    x = x.astype(np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w.astype(np.float64)


def _gelu(x):
    x = x.astype(np.float64)
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rope(x, pos, head_dim, theta, proportion=1.0):
    rot = int(proportion * head_dim) // 2 * 2
    inv_freq = np.zeros(head_dim // 2, dtype=np.float64)
    inv_freq[:rot // 2] = 1.0 / (theta ** (np.arange(0, rot, 2, dtype=np.float64) / head_dim))
    freqs = pos * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb), np.sin(emb)
    return x * cos + _rotate_half(x) * sin


def reference_gemma4_unified(tensors, text_cfg, tokens, prefix="model.language_model."):
    """Independent float64 reference for Gemma 4 unified (k_eq_v + num_global_key_value_heads)."""
    dim = text_cfg["hidden_size"]
    n_layers = text_cfg["num_hidden_layers"]
    n_heads = text_cfg["num_attention_heads"]
    eps = text_cfg["rms_norm_eps"]
    layer_types = text_cfg["layer_types"]
    window = text_cfg["sliding_window"]
    softcap = text_cfg.get("final_logit_softcapping")

    emb = tensors[f"{prefix}embed_tokens.weight"].astype(np.float64)
    final_norm = tensors[f"{prefix}norm.weight"].astype(np.float64)
    wcls = emb if text_cfg.get("tie_word_embeddings", True) else tensors["lm_head.weight"].astype(np.float64)

    seq = len(tokens)
    x = emb[tokens] * math.sqrt(dim)  # (seq, dim)

    for l in range(n_layers):
        full = layer_types[l] == "full_attention"
        head_dim = text_cfg["global_head_dim"] if full else text_cfg["head_dim"]
        kv_heads = text_cfg["num_global_key_value_heads"] if full else text_cfg["num_key_value_heads"]
        k_eq_v = full and bool(text_cfg.get("attention_k_eq_v"))
        rp = text_cfg["rope_parameters"]["full_attention" if full else "sliding_attention"]
        theta = rp["rope_theta"]
        prop = rp.get("partial_rotary_factor", 1.0)

        p = f"{prefix}layers.{l}."
        h = _rmsnorm(x, tensors[p + "input_layernorm.weight"], eps)

        q = (h @ tensors[p + "self_attn.q_proj.weight"].astype(np.float64).T).reshape(seq, n_heads, head_dim)
        k_raw = (h @ tensors[p + "self_attn.k_proj.weight"].astype(np.float64).T).reshape(seq, kv_heads, head_dim)
        if k_eq_v:
            v_raw = k_raw.copy()
        else:
            v_raw = (h @ tensors[p + "self_attn.v_proj.weight"].astype(np.float64).T).reshape(seq, kv_heads, head_dim)

        q = _rmsnorm(q, tensors[p + "self_attn.q_norm.weight"], eps)
        k = _rmsnorm(k_raw, tensors[p + "self_attn.k_norm.weight"], eps)
        v = _rmsnorm(v_raw, np.ones(head_dim, dtype=np.float64), eps)

        q_rot = np.stack([_apply_rope(q[t], t, head_dim, theta, prop) for t in range(seq)])
        k_rot = np.stack([_apply_rope(k[t], t, head_dim, theta, prop) for t in range(seq)])

        rep = n_heads // kv_heads
        k_exp = np.repeat(k_rot, rep, axis=1)  # (seq, n_heads, head_dim)
        v_exp = np.repeat(v, rep, axis=1)

        out = np.zeros((seq, n_heads, head_dim), dtype=np.float64)
        for t in range(seq):
            first = 0 if full else max(0, t + 1 - window)
            # Gemma 4 attention scaling is 1.0 (unscaled dot product)
            scores = np.einsum("hd,shd->hs", q_rot[t], k_exp[first:t + 1])
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            out[t] = np.einsum("hs,shd->hd", probs, v_exp[first:t + 1])

        att = out.reshape(seq, n_heads * head_dim) @ tensors[p + "self_attn.o_proj.weight"].astype(np.float64).T
        x = x + _rmsnorm(att, tensors[p + "post_attention_layernorm.weight"], eps)

        h2 = _rmsnorm(x, tensors[p + "pre_feedforward_layernorm.weight"], eps)
        gate = _gelu(h2 @ tensors[p + "mlp.gate_proj.weight"].astype(np.float64).T)
        up = h2 @ tensors[p + "mlp.up_proj.weight"].astype(np.float64).T
        ffn = (gate * up) @ tensors[p + "mlp.down_proj.weight"].astype(np.float64).T
        x = x + _rmsnorm(ffn, tensors[p + "post_feedforward_layernorm.weight"], eps)
        x = x * tensors[p + "layer_scalar"].astype(np.float64)

    logits = _rmsnorm(x, final_norm, eps) @ wcls.T
    if softcap:
        logits = softcap * np.tanh(logits / softcap)
    return logits.astype(np.float32)


def make_gemma4_12b_tiny(seed=42, whole=True):
    rng = np.random.default_rng(seed)
    dim, hidden, vocab, seq_len = 64, 128, 320, 32
    n_heads, kv_heads, global_kv_heads = 4, 2, 1
    head_dim, global_head_dim = 16, 32
    layer_types = ["sliding_attention", "sliding_attention", "full_attention",
                   "sliding_attention", "sliding_attention", "full_attention"]
    text_cfg = {
        "model_type": "gemma4_unified_text",
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "num_global_key_value_heads": global_kv_heads,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "attention_k_eq_v": True,
        "attention_bias": False,
        "enable_moe_block": False,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "use_double_wide_mlp": False,
        "use_bidirectional_attention": "vision",
        "vocab_size": vocab,
        "max_position_embeddings": seq_len,
        "sliding_window": 4,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "tie_word_embeddings": True,
        "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    }
    config = {"model_type": "gemma4_unified", "architectures": ["Gemma4UnifiedForConditionalGeneration"],
              "text_config": text_cfg} if whole else text_cfg
    prefix = "model.language_model." if whole else "model."
    w = lambda *shape: (rng.standard_normal(shape) * 0.1).astype(np.float32)
    n = lambda *shape: (1.0 + rng.standard_normal(shape) * 0.1).astype(np.float32)
    tensors = {
        f"{prefix}embed_tokens.weight": w(vocab, dim),
        f"{prefix}norm.weight": n(dim),
    }
    for l, kind in enumerate(layer_types):
        full = kind == "full_attention"
        hd = global_head_dim if full else head_dim
        kvh = global_kv_heads if full else kv_heads
        p = f"{prefix}layers.{l}."
        tensors[p + "input_layernorm.weight"] = n(dim)
        tensors[p + "post_attention_layernorm.weight"] = n(dim)
        tensors[p + "pre_feedforward_layernorm.weight"] = n(dim)
        tensors[p + "post_feedforward_layernorm.weight"] = n(dim)
        tensors[p + "self_attn.q_proj.weight"] = w(n_heads * hd, dim)
        tensors[p + "self_attn.k_proj.weight"] = w(kvh * hd, dim)
        if not full:
            # full-attention layers have NO v_proj when attention_k_eq_v=True
            tensors[p + "self_attn.v_proj.weight"] = w(kvh * hd, dim)
        tensors[p + "self_attn.o_proj.weight"] = w(dim, n_heads * hd)
        tensors[p + "self_attn.q_norm.weight"] = n(hd)
        tensors[p + "self_attn.k_norm.weight"] = n(hd)
        tensors[p + "mlp.gate_proj.weight"] = w(hidden, dim)
        tensors[p + "mlp.up_proj.weight"] = w(hidden, dim)
        tensors[p + "mlp.down_proj.weight"] = w(dim, hidden)
        tensors[p + "layer_scalar"] = np.array([0.85 + 0.05 * l], dtype=np.float32)
    return tensors, config, text_cfg, prefix


@pytest.mark.parametrize("whole", [True, False])
def test_gemma4_unified_float32_matches_reference(whole):
    tensors, config, text_cfg, prefix = make_gemma4_12b_tiny(whole=whole)
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    made = llama2_convert.Conversion(
        file[8:8 + size].decode(), 8 + size, json.dumps(config),
        unigram(text_cfg["vocab_size"]), "tokenizer.json",
        dtype="float32", max_seq_len=text_cfg["max_position_embeddings"], start=8 + size,
    )
    made.stream.feed(file[8 + size:])
    made.stream.finish()

    assert made.options["arch"] == "gemma4"
    assert made.options["wide"] == {"layers": [2, 5], "head_dim": 32, "kv_heads": 1, "k_eq_v": True}
    assert checkpoint_size(made.stream.header, "float32", made.options) == len(made.stream.out)

    passed_keys = ("dtype", "arch", "bias", "head_dim", "local", "rope_theta", "rms_norm_eps",
                   "rotary", "softcap", "wide", "double", "kv_shared", "per_layer")
    passed = {k: v for k, v in made.options.items() if k in passed_keys}
    llama = Llama(bytes(made.stream.out), pack_tokenizer(tiny_vocab(text_cfg["vocab_size"])), **passed)

    tokens = [1, 7, 19, 42, 3, 15, 88]
    want = reference_gemma4_unified(tensors, text_cfg, tokens, prefix=prefix)
    for pos, tok in enumerate(tokens):
        got = llama.forward(tok, pos)
        assert np.abs(got - want[pos]).max() < 1e-4, f"pos={pos} max_diff={np.abs(got - want[pos]).max()}"


def test_gemma4_unified_int8_close():
    tensors, config, text_cfg, prefix = make_gemma4_12b_tiny(whole=True)
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    made = llama2_convert.Conversion(
        file[8:8 + size].decode(), 8 + size, json.dumps(config),
        unigram(text_cfg["vocab_size"]), "tokenizer.json",
        dtype="int8", max_seq_len=text_cfg["max_position_embeddings"], start=8 + size,
    )
    made.stream.feed(file[8 + size:])
    made.stream.finish()

    passed_keys = ("dtype", "arch", "bias", "head_dim", "local", "rope_theta", "rms_norm_eps",
                   "rotary", "softcap", "wide", "double", "kv_shared", "per_layer")
    passed = {k: v for k, v in made.options.items() if k in passed_keys}
    llama = Llama(bytes(made.stream.out), pack_tokenizer(tiny_vocab(text_cfg["vocab_size"])), **passed)

    tokens = [1, 7, 19, 42, 3]
    want = reference_gemma4_unified(tensors, text_cfg, tokens, prefix=prefix)
    for pos, tok in enumerate(tokens):
        got = llama.forward(tok, pos)
        assert np.abs(got - want[pos]).max() < 0.2, f"pos={pos} max_diff={np.abs(got - want[pos]).max()}"


def test_real_gemma4_12b_config_accepted():
    """Exact config.json text_config of google/gemma-4-12b-it passes check_config."""
    cfg_12b = {
        "model_type": "gemma4_unified",
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "attention_bias": False,
            "enable_moe_block": False,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "use_bidirectional_attention": "vision",
            "vocab_size": 262144,
            "max_position_embeddings": 262144,
            "sliding_window": 1024,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "layer_types": ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(48)],
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        },
    }
    norm = normalize(cfg_12b)
    check_config(norm)
