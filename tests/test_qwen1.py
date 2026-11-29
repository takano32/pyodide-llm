"""T618: Qwen v1 (rinna/nekomata-7b) converter family and qwen.tiktoken reader."""
import base64
import math

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from test_convert import converted, reader, safetensors_file

from convert.vocabulary import vocabulary_of
from engine.tokenizer import Tokenizer
from llama2_convert import Safetensors, check_config, checkpoint_form, normalize
from llama2_numpy import Llama


def _rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _qwen1_reference(weights, cfg, tokens):
    """Independent float64 forward pass following rinna/nekomata-7b modeling_qwen.py (QWenLMHeadModel)."""
    n_heads = cfg["num_attention_heads"]
    head_dim = cfg["hidden_size"] // n_heads
    eps = cfg["layer_norm_epsilon"]
    theta = float(cfg["rotary_emb_base"])
    T = len(tokens)

    embed = weights["transformer.wte.weight"].astype(np.float64)
    h = np.array([embed[t] for t in tokens], dtype=np.float64)
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))

    for l in range(cfg["num_hidden_layers"]):
        p = f"transformer.h.{l}."
        xn = _rmsnorm(h, weights[p + "ln_1.weight"].astype(np.float64), eps)
        qkv = xn @ weights[p + "attn.c_attn.weight"].astype(np.float64).T + weights[p + "attn.c_attn.bias"].astype(np.float64)
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(T, n_heads, head_dim)
        k = k.reshape(T, n_heads, head_dim)
        v = v.reshape(T, n_heads, head_dim)
        for t in range(T):
            freqs = t * inv_freq
            emb = np.concatenate([freqs, freqs], axis=-1)
            cos, sin = np.cos(emb), np.sin(emb)
            q[t] = q[t] * cos + _rotate_half(q[t]) * sin
            k[t] = k[t] * cos + _rotate_half(k[t]) * sin
        out = np.zeros_like(q)
        scale = 1.0 / math.sqrt(head_dim)
        for t in range(T):
            for hd in range(n_heads):
                scores = (k[:t + 1, hd] @ q[t, hd]) * scale
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                out[t, hd] = scores @ v[:t + 1, hd]
        attn_out = out.reshape(T, -1) @ weights[p + "attn.c_proj.weight"].astype(np.float64).T
        h = h + attn_out

        fn = _rmsnorm(h, weights[p + "ln_2.weight"].astype(np.float64), eps)
        a1 = fn @ weights[p + "mlp.w1.weight"].astype(np.float64).T
        a2 = fn @ weights[p + "mlp.w2.weight"].astype(np.float64).T
        silu_a2 = a2 / (1.0 + np.exp(-a2))
        mlp_out = (a1 * silu_a2) @ weights[p + "mlp.c_proj.weight"].astype(np.float64).T
        h = h + mlp_out

    h = _rmsnorm(h, weights["transformer.ln_f.weight"].astype(np.float64), eps)
    return h @ weights["lm_head.weight"].astype(np.float64).T


def _tiny_qwen1_config():
    return {
        "model_type": "qwen",
        "architectures": ["QWenLMHeadModel"],
        "vocab_size": 320,
        "hidden_size": 32,
        "intermediate_size": 128,  # halved to 64 inside QWenMLP
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "layer_norm_epsilon": 1e-6,
        "rotary_emb_base": 10000,
        "rotary_pct": 1.0,
        "seq_length": 64,
        "no_bias": True,
        "tie_word_embeddings": False,
    }


def _make_qwen1_weights(cfg, seed=7):
    rng = np.random.default_rng(seed)
    dim = cfg["hidden_size"]
    ff = cfg["intermediate_size"] // 2
    vocab = cfg["vocab_size"]
    w = {
        "transformer.wte.weight": rng.normal(0, 0.2, (vocab, dim)).astype(np.float32),
        "transformer.ln_f.weight": rng.uniform(0.8, 1.2, (dim,)).astype(np.float32),
        "lm_head.weight": rng.normal(0, 0.2, (vocab, dim)).astype(np.float32),
    }
    for l in range(cfg["num_hidden_layers"]):
        p = f"transformer.h.{l}."
        w[p + "ln_1.weight"] = rng.uniform(0.8, 1.2, (dim,)).astype(np.float32)
        w[p + "ln_2.weight"] = rng.uniform(0.8, 1.2, (dim,)).astype(np.float32)
        w[p + "attn.c_attn.weight"] = rng.normal(0, 0.1, (3 * dim, dim)).astype(np.float32)
        w[p + "attn.c_attn.bias"] = rng.normal(0, 0.05, (3 * dim,)).astype(np.float32)
        w[p + "attn.c_proj.weight"] = rng.normal(0, 0.1, (dim, dim)).astype(np.float32)
        w[p + "mlp.w1.weight"] = rng.normal(0, 0.1, (ff, dim)).astype(np.float32)
        w[p + "mlp.w2.weight"] = rng.normal(0, 0.1, (ff, dim)).astype(np.float32)
        w[p + "mlp.c_proj.weight"] = rng.normal(0, 0.1, (dim, ff)).astype(np.float32)
    return w


def test_qwen1_forward_matches_reference():
    cfg = _tiny_qwen1_config()
    weights = _make_qwen1_weights(cfg)
    blob = safetensors_file(weights)

    normed = normalize(cfg)
    assert normed["intermediate_size"] == 64
    # Idempotent normalization ("twice is once")
    assert normalize(normed)["intermediate_size"] == 64
    check_config(normed)
    form = checkpoint_form(normed, Safetensors(reader(blob)))
    assert form["arch"] == "llama"
    assert form["bias"] is True

    ckpt = converted(Safetensors(reader(blob)), cfg, dtype="float32", max_seq_len=32)
    model = Llama(ckpt, pack_tokenizer(tiny_vocab(cfg["vocab_size"])),
                  **form, rms_norm_eps=normed["rms_norm_eps"], rope_theta=normed["rope_theta"])
    tokens = [1, 12, 45, 7, 29]
    ref = _qwen1_reference(weights, cfg, tokens)
    for pos, tok in enumerate(tokens):
        got = model.forward(tok, pos)
        assert np.allclose(got, ref[pos], rtol=1e-4, atol=1e-4)


def test_qwen_tiktoken_reader_and_bpe_roundtrip():
    # Build a valid minimal tiktoken vocabulary covering all 256 bytes + a few merged tokens
    lines = []
    for b in range(256):
        lines.append(f"{base64.b64encode(bytes([b])).decode('ascii')} {b}")
    merges = [b"he", b"ll", b"hel", b"hell", b"hello", b" w", b" wo", b" wor", b" worl", b" world"]
    for i, m in enumerate(merges, start=256):
        lines.append(f"{base64.b64encode(m).decode('ascii')} {i}")
    data = ("\n".join(lines) + "\n").encode("utf-8")

    vocab_size = 256 + len(merges) + 10
    v = vocabulary_of(data, "qwen.tiktoken", vocab_size)
    assert v.options["tokenizer_kind"] == "bytebpe"
    assert v.options["pretokenizer"] == "qwen"
    assert "<|endoftext|>" in v.specials
    assert "<|im_start|>" in v.specials
    assert "<|im_end|>" in v.specials

    tok = Tokenizer(v.tokenizer, vocab_size, kind=v.options["tokenizer_kind"], pretokenizer=v.options["pretokenizer"])
    ids = tok.encode("hello world", specials=v.specials)
    # "hello" (rank 260) and " world" (rank 265) should merge cleanly
    assert ids == [260, 265]
    decoded = b"".join(tok.decode(0, t) for t in ids).decode("utf-8")
    assert decoded == "hello world"

    # Special tokens encode to their exact IDs right after the ranked BPE tokens
    special_ids = tok.encode("<|im_start|>hello<|im_end|>", specials=v.specials)
    assert special_ids == [256 + len(merges) + 1, 260, 256 + len(merges) + 2]
