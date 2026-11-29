"""T619: LFM3 (LiquidAI/LFM3-1.7B) layout, converter, and forward-pass parity against a float64 reference."""
import math

import numpy as np
import pytest
from test_convert import converted, reader, safetensors_file

from conftest import pack_tokenizer, tiny_vocab
from convert.families.lfm3 import lfm3_options
from llama2_convert import Safetensors, check_config, checkpoint_form, normalize
from llama2_numpy import Llama


def _rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _lfm3_rope(pos, head_dim, theta, partial=1.0):
    angles = int(partial * head_dim) // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, 2 * angles, 2, dtype=np.float64) / head_dim))
    inv_freq = np.concatenate([inv_freq, np.zeros(head_dim // 2 - angles, dtype=np.float64)])
    freqs = pos * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb), np.sin(emb)


def _lfm3_reference(weights, cfg, tokens):
    """Independent float64 forward pass following LiquidAI/LFM3-1.7B modeling_lfm3.py."""
    dim = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["norm_eps"]
    taps = cfg["conv_L_cache"]
    window = cfg["sliding_window"]
    layer_types = cfg["layer_types"]
    rp = cfg["rope_parameters"]
    full_theta = rp["full_attention"]["rope_theta"]
    full_part = rp["full_attention"]["partial_rotary_factor"]
    local_theta = rp["sliding_attention"]["rope_theta"]

    embed = weights["model.embed_tokens.weight"].astype(np.float64)
    T = len(tokens)
    h = np.array([embed[t] for t in tokens], dtype=np.float64)  # (T, dim)

    for l, kind in enumerate(layer_types):
        p = f"model.layers.{l}."
        xn = _rmsnorm(h, weights[p + "operator_norm.weight"].astype(np.float64), eps)
        if kind == "conv":
            in_proj = xn @ weights[p + "conv.in_proj.weight"].astype(np.float64).T  # (T, 3*dim)
            B, C, X = np.split(in_proj, 3, axis=-1)
            bx = B * X  # (T, dim)
            kernel = weights[p + "conv.conv.weight"].astype(np.float64)[:, 0, :]  # (dim, taps)
            conv_out = np.zeros_like(bx)
            for t in range(T):
                for k in range(taps):
                    src = t - (taps - 1 - k)
                    if src >= 0:
                        conv_out[t] += bx[src] * kernel[:, k]
            op_out = (C * conv_out) @ weights[p + "conv.out_proj.weight"].astype(np.float64).T
        else:
            q = (xn @ weights[p + "self_attn.q_proj.weight"].astype(np.float64).T).reshape(T, n_heads, head_dim)
            k = (xn @ weights[p + "self_attn.k_proj.weight"].astype(np.float64).T).reshape(T, n_kv, head_dim)
            v = (xn @ weights[p + "self_attn.v_proj.weight"].astype(np.float64).T).reshape(T, n_kv, head_dim)
            q = _rmsnorm(q, weights[p + "self_attn.q_norm.weight"].astype(np.float64), eps)
            k = _rmsnorm(k, weights[p + "self_attn.k_norm.weight"].astype(np.float64), eps)
            theta = local_theta if kind == "sliding_attention" else full_theta
            part = 1.0 if kind == "sliding_attention" else full_part
            for t in range(T):
                cos, sin = _lfm3_rope(t, head_dim, theta, part)
                q[t] = q[t] * cos + _rotate_half(q[t]) * sin
                k[t] = k[t] * cos + _rotate_half(k[t]) * sin
            group = n_heads // n_kv
            out = np.zeros((T, n_heads, head_dim), dtype=np.float64)
            scale = 1.0 / math.sqrt(head_dim)
            for t in range(T):
                start = max(0, t - window + 1) if kind == "sliding_attention" else 0
                for hd in range(n_heads):
                    kv_h = hd // group
                    scores = (k[start:t + 1, kv_h] @ q[t, hd]) * scale
                    scores = np.exp(scores - scores.max())
                    scores /= scores.sum()
                    out[t, hd] = scores @ v[start:t + 1, kv_h]
            gate = 1.0 / (1.0 + np.exp(-(xn @ weights[p + "self_attn.gate_proj.weight"].astype(np.float64).T)))
            out = (out * gate[:, :, None]).reshape(T, n_heads * head_dim)
            op_out = out @ weights[p + "self_attn.o_proj.weight"].astype(np.float64).T

        op_out = _rmsnorm(op_out, weights[p + "post_operator_norm.weight"].astype(np.float64), eps)
        h = h + op_out

        fn = _rmsnorm(h, weights[p + "ffn_norm.weight"].astype(np.float64), eps)
        w1 = fn @ weights[p + "feed_forward.w1.weight"].astype(np.float64).T
        w3 = fn @ weights[p + "feed_forward.w3.weight"].astype(np.float64).T
        silu = w1 / (1.0 + np.exp(-w1))
        ffn_out = (silu * w3) @ weights[p + "feed_forward.w2.weight"].astype(np.float64).T
        ffn_out = _rmsnorm(ffn_out, weights[p + "post_ffn_norm.weight"].astype(np.float64), eps)
        h = h + ffn_out

    h = _rmsnorm(h, weights["model.embedding_norm.weight"].astype(np.float64), eps)
    return h @ embed.T


def _make_lfm3_weights(cfg, seed=42):
    rng = np.random.default_rng(seed)
    dim = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    taps = cfg["conv_L_cache"]
    w = {
        "model.embed_tokens.weight": rng.normal(0, 0.2, (vocab, dim)).astype(np.float32),
        "model.embedding_norm.weight": rng.uniform(0.8, 1.2, (dim,)).astype(np.float32),
    }
    for l, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{l}."
        w[p + "operator_norm.weight"] = rng.uniform(0.8, 1.2, (dim,)).astype(np.float32)
        w[p + "post_operator_norm.weight"] = rng.uniform(0.8, 1.2, (dim,)).astype(np.float32)
        w[p + "ffn_norm.weight"] = rng.uniform(0.8, 1.2, (dim,)).astype(np.float32)
        w[p + "post_ffn_norm.weight"] = rng.uniform(0.8, 1.2, (dim,)).astype(np.float32)
        w[p + "feed_forward.w1.weight"] = rng.normal(0, 0.1, (inter, dim)).astype(np.float32)
        w[p + "feed_forward.w2.weight"] = rng.normal(0, 0.1, (dim, inter)).astype(np.float32)
        w[p + "feed_forward.w3.weight"] = rng.normal(0, 0.1, (inter, dim)).astype(np.float32)
        if kind == "conv":
            w[p + "conv.in_proj.weight"] = rng.normal(0, 0.1, (3 * dim, dim)).astype(np.float32)
            w[p + "conv.conv.weight"] = rng.normal(0, 0.1, (dim, 1, taps)).astype(np.float32)
            w[p + "conv.out_proj.weight"] = rng.normal(0, 0.1, (dim, dim)).astype(np.float32)
        else:
            w[p + "self_attn.q_proj.weight"] = rng.normal(0, 0.1, (n_heads * head_dim, dim)).astype(np.float32)
            w[p + "self_attn.k_proj.weight"] = rng.normal(0, 0.1, (n_kv * head_dim, dim)).astype(np.float32)
            w[p + "self_attn.v_proj.weight"] = rng.normal(0, 0.1, (n_kv * head_dim, dim)).astype(np.float32)
            w[p + "self_attn.o_proj.weight"] = rng.normal(0, 0.1, (dim, n_heads * head_dim)).astype(np.float32)
            w[p + "self_attn.gate_proj.weight"] = rng.normal(0, 0.1, (n_heads, dim)).astype(np.float32)
            w[p + "self_attn.q_norm.weight"] = rng.uniform(0.8, 1.2, (head_dim,)).astype(np.float32)
            w[p + "self_attn.k_norm.weight"] = rng.uniform(0.8, 1.2, (head_dim,)).astype(np.float32)
    return w


def _tiny_lfm3_config():
    return {
        "model_type": "lfm3",
        "architectures": ["Lfm3ForCausalLM"],
        "vocab_size": 320,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "conv_L_cache": 5,
        "conv_bias": False,
        "norm_eps": 1e-5,
        "max_position_embeddings": 32,
        "sliding_window": 3,
        "tie_word_embeddings": True,
        "use_sandwich_norm": True,
        "layer_types": ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"],
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    }


def test_lfm3_forward_matches_reference():
    cfg = _tiny_lfm3_config()
    weights = _make_lfm3_weights(cfg)
    blob = safetensors_file(weights)

    normed = normalize(cfg)
    check_config(normed)
    form = checkpoint_form(normed, Safetensors(reader(blob)))
    assert form["arch"] == "lfm3"
    assert form["convolution"] == {"layers": "cacaca", "taps": 5}

    for dtype in ("float32", "int8"):
        src = Safetensors(reader(blob))
        ckpt = converted(src, cfg, dtype=dtype, max_seq_len=16)
        opts = lfm3_options(normed)
        assert opts["rotary"] == 4
        assert opts["local"] == {"layers": [3], "window": 3, "rope_theta": 10000.0}

        model = Llama(ckpt, pack_tokenizer(tiny_vocab(cfg["vocab_size"])),
                      dtype=dtype, **form, **opts, rms_norm_eps=normed["rms_norm_eps"], rope_theta=normed["rope_theta"])
        tokens = [1, 7, 15, 3, 22, 9]  # > sliding_window (3) and > conv_L_cache (5)
        ref = _lfm3_reference(weights, cfg, tokens)
        for pos, tok in enumerate(tokens):
            got = model.forward(tok, pos)
            tol = 1e-4 if dtype == "float32" else 0.4
            assert np.max(np.abs(got - ref[pos])) < tol, f"dtype={dtype} pos={pos} maxdiff={np.max(np.abs(got - ref[pos]))}"
            if dtype == "float32":
                assert int(np.argmax(got)) == int(np.argmax(ref[pos]))


def test_lfm3_refusals():
    cfg = _tiny_lfm3_config()
    with pytest.raises(ValueError, match="biases"):
        check_config(normalize({**cfg, "conv_bias": True}))
    with pytest.raises(ValueError, match="sandwich"):
        check_config(normalize({**cfg, "use_sandwich_norm": False}))
    with pytest.raises(ValueError, match="sliding_window"):
        check_config(normalize({**cfg, "sliding_window": 0}))
