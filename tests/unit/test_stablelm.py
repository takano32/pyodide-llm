"""T616: StableLM (Japanese StableLM 3B 4E1T, StableLM 2): LayerNorm, partial RoPE, SwiGLU, optional q/k/v biases and
parallel residual."""
import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from test_convert import converted, reader, safetensors_file

from llama2_convert import Safetensors, normalize, rotary_dim
from llm import Llama

DIM, HEADS, KV_HEADS, LAYERS, HIDDEN, VOCAB, POSITIONS = 32, 4, 2, 2, 64, 320, 24
HEAD = DIM // HEADS


def stablelm_model(rotary_pct=0.25, qkv_bias=False, parallel=False, seed=0):
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.25).astype(np.float32)
    kv_dim = KV_HEADS * HEAD
    tensors = {
        "model.embed_tokens.weight": normal(VOCAB, DIM),
        "lm_head.weight": normal(VOCAB, DIM),
        "model.norm.weight": (1.0 + normal(DIM) * 0.1).astype(np.float32),
        "model.norm.bias": normal(DIM),
    }
    for l in range(LAYERS):
        p = f"model.layers.{l}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            tensors[p + norm + ".weight"] = (1.0 + normal(DIM) * 0.1).astype(np.float32)
            tensors[p + norm + ".bias"] = normal(DIM)
        tensors[p + "self_attn.q_proj.weight"] = normal(DIM, DIM)
        tensors[p + "self_attn.k_proj.weight"] = normal(kv_dim, DIM)
        tensors[p + "self_attn.v_proj.weight"] = normal(kv_dim, DIM)
        tensors[p + "self_attn.o_proj.weight"] = normal(DIM, DIM)
        if qkv_bias:
            tensors[p + "self_attn.q_proj.bias"] = normal(DIM)
            tensors[p + "self_attn.k_proj.bias"] = normal(kv_dim)
            tensors[p + "self_attn.v_proj.bias"] = normal(kv_dim)
        tensors[p + "mlp.gate_proj.weight"] = normal(HIDDEN, DIM)
        tensors[p + "mlp.up_proj.weight"] = normal(HIDDEN, DIM)
        tensors[p + "mlp.down_proj.weight"] = normal(DIM, HIDDEN)
    config = {
        "model_type": "stablelm", "hidden_size": DIM, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
        "num_hidden_layers": LAYERS, "intermediate_size": HIDDEN, "max_position_embeddings": POSITIONS, "vocab_size": VOCAB,
        "partial_rotary_factor": rotary_pct, "rope_theta": 10000.0, "layer_norm_eps": 1e-5,
        "use_parallel_residual": parallel, "hidden_act": "silu", "tie_word_embeddings": False,
    }
    return tensors, config


def reference(tensors, config, tokens):
    rot = rotary_dim(normalize(config))
    parallel = config["use_parallel_residual"]
    ln = lambda v, w, b: w * (v - v.mean()) / np.sqrt(((v - v.mean()) ** 2).mean() + 1e-5) + b
    silu = lambda v: v / (1.0 + np.exp(-v))
    wide = {k: v.astype(np.float64) for k, v in tensors.items()}
    inv = 1.0 / 10000.0 ** (np.arange(0, rot, 2, dtype=np.float64) / rot)

    def rotate(vec, pos):
        angles = pos * inv
        c, s = np.cos(angles), np.sin(angles)
        out = vec.copy()
        half = rot // 2
        out[:half] = vec[:half] * c - vec[half:rot] * s
        out[half:rot] = vec[half:rot] * c + vec[:half] * s
        return out

    x = [wide["model.embed_tokens.weight"][t] for t in tokens]
    for l in range(LAYERS):
        p = f"model.layers.{l}."
        xn = [ln(v, wide[p + "input_layernorm.weight"], wide[p + "input_layernorm.bias"]) for v in x]
        qb = wide.get(p + "self_attn.q_proj.bias", 0.0)
        kb = wide.get(p + "self_attn.k_proj.bias", 0.0)
        vb = wide.get(p + "self_attn.v_proj.bias", 0.0)
        q = [np.concatenate([rotate((v @ wide[p + "self_attn.q_proj.weight"].T + qb)[h * HEAD:(h + 1) * HEAD], pos) for h in range(HEADS)]) for pos, v in enumerate(xn)]
        k = [np.concatenate([rotate((v @ wide[p + "self_attn.k_proj.weight"].T + kb)[h * HEAD:(h + 1) * HEAD], pos) for h in range(KV_HEADS)]) for pos, v in enumerate(xn)]
        v_all = [v @ wide[p + "self_attn.v_proj.weight"].T + vb for v in xn]
        ratio = HEADS // KV_HEADS
        for pos in range(len(tokens)):
            att = np.zeros(DIM)
            for h in range(HEADS):
                kh = h // ratio
                qh_v = q[pos][h * HEAD:(h + 1) * HEAD]
                scores = np.array([qh_v @ k[t][kh * HEAD:(kh + 1) * HEAD] / np.sqrt(HEAD) for t in range(pos + 1)])
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                att[h * HEAD:(h + 1) * HEAD] = sum(scores[t] * v_all[t][kh * HEAD:(kh + 1) * HEAD] for t in range(pos + 1))
            o = att @ wide[p + "self_attn.o_proj.weight"].T
            src = x[pos] if parallel else x[pos] + o
            fn = ln(src, wide[p + "post_attention_layernorm.weight"], wide[p + "post_attention_layernorm.bias"])
            h_ffn = (silu(fn @ wide[p + "mlp.gate_proj.weight"].T) * (fn @ wide[p + "mlp.up_proj.weight"].T)) @ wide[p + "mlp.down_proj.weight"].T
            x[pos] = x[pos] + o + h_ffn
    return [wide["lm_head.weight"] @ ln(v, wide["model.norm.weight"], wide["model.norm.bias"]) for v in x]


@pytest.mark.parametrize("qkv_bias, parallel", [(False, False), (True, False), (False, True)])
def test_stablelm_converts_and_runs_like_transformers(qkv_bias, parallel):
    tensors, config = stablelm_model(0.25, qkv_bias, parallel)
    file = safetensors_file(tensors)
    ckpt = converted(Safetensors(reader(file)), config, "float32")
    llama = Llama(ckpt, pack_tokenizer(tiny_vocab(VOCAB)), arch="stablelm", bias=qkv_bias,
                  rotary=rotary_dim(normalize(config)), parallel_residual=parallel)
    tokens = [1, 5, 9, 13, 4]
    want = reference(tensors, config, tokens)
    for pos, tok in enumerate(tokens):
        assert np.allclose(llama.forward(tok, pos), want[pos], rtol=1e-4, atol=1e-4)
