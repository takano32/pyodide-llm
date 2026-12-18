"""T3063: Cohere / Command-R (`cohere`) and Command-R7B / Command-A (`cohere2`) family tests.

Covers:
- Family registration (`FAMILIES`, `KNOWN_ARCHITECTURES`, `GGUF`, `GGUF_ARCH_ALIASES`)
- Config normalization, defaults, options, and validation refusals
- Synthetic safetensors conversion + NumPy reference forward pass verification for:
  - `cohere` (parallel Attention+MLP, bias-free LayerNorm, optional per-head QK LayerNorm, `logit_scale`, tied/untied)
  - `cohere2` (sliding-window local RoPE + global NoPE layers with sequence length > window)
- Synthetic GGUF (`command-r` and `cohere2`) conversion, metadata agreement, and forward pass verification
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_UNIT_DIR = str(Path(__file__).resolve().parent / "unit")
if _UNIT_DIR not in sys.path:
    sys.path.insert(0, _UNIT_DIR)

from conftest import pack_tokenizer, tiny_vocab
from convert.families import FAMILIES, GGUF, KNOWN_ARCHITECTURES, resolve_gguf_arch
from llama2_convert import Safetensors, check_config, gguf_model, gguf_read, normalize
from llm import Llama
from test_convert import converted, reader, safetensors_file
from test_gguf import metadata_value, unigram, with_original

DIM, HEADS, KV_HEADS, LAYERS, HIDDEN, VOCAB, POSITIONS = 32, 4, 2, 4, 64, 320, 24
HEAD = DIM // HEADS


def _make_cohere_model(
    *,
    model_type: str = "cohere",
    qk_norm: bool = False,
    qkv_bias: bool = False,
    tied: bool = True,
    logit_scale: float = 0.0625,
    layer_norm_eps: float = 1e-5,
    sliding_window: int = 3,
    sliding_window_pattern: int = 4,
    seed: int = 7,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.25).astype(np.float32)
    kv_dim = KV_HEADS * HEAD

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": normal(VOCAB, DIM),
        "model.norm.weight": (1.0 + normal(DIM) * 0.1).astype(np.float32),
    }
    if not tied:
        tensors["lm_head.weight"] = normal(VOCAB, DIM)

    for layer in range(LAYERS):
        p = f"model.layers.{layer}."
        tensors[p + "input_layernorm.weight"] = (1.0 + normal(DIM) * 0.1).astype(np.float32)
        tensors[p + "self_attn.q_proj.weight"] = normal(DIM, DIM)
        tensors[p + "self_attn.k_proj.weight"] = normal(kv_dim, DIM)
        tensors[p + "self_attn.v_proj.weight"] = normal(kv_dim, DIM)
        tensors[p + "self_attn.o_proj.weight"] = normal(DIM, DIM)
        if qkv_bias:
            tensors[p + "self_attn.q_proj.bias"] = normal(DIM)
            tensors[p + "self_attn.k_proj.bias"] = normal(kv_dim)
            tensors[p + "self_attn.v_proj.bias"] = normal(kv_dim)
        if qk_norm:
            tensors[p + "self_attn.q_norm.weight"] = (1.0 + normal(HEAD) * 0.1).astype(np.float32)
            tensors[p + "self_attn.k_norm.weight"] = (1.0 + normal(HEAD) * 0.1).astype(np.float32)
        tensors[p + "mlp.gate_proj.weight"] = normal(HIDDEN, DIM)
        tensors[p + "mlp.up_proj.weight"] = normal(HIDDEN, DIM)
        tensors[p + "mlp.down_proj.weight"] = normal(DIM, HIDDEN)

    config: dict[str, Any] = {
        "model_type": model_type,
        "architectures": ["Cohere2ForCausalLM" if model_type == "cohere2" else "CohereForCausalLM"],
        "hidden_size": DIM,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "num_hidden_layers": LAYERS,
        "intermediate_size": HIDDEN,
        "max_position_embeddings": POSITIONS,
        "vocab_size": VOCAB,
        "rope_theta": 10000.0,
        "layer_norm_eps": layer_norm_eps,
        "logit_scale": logit_scale,
        "use_qk_norm": qk_norm,
        "attention_bias": qkv_bias,
        "hidden_act": "silu",
        "tie_word_embeddings": tied,
    }
    if model_type == "cohere2":
        config["sliding_window"] = sliding_window
        config["sliding_window_pattern"] = sliding_window_pattern
    return tensors, config


def _cohere_reference(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Independent float64 reference for Cohere & Cohere2 (parallel residual, bias-free LN, interleaved RoPE)."""
    norm_cfg = normalize(config)
    eps = float(norm_cfg["layer_norm_eps"])
    logit_scale = float(norm_cfg["logit_scale"])
    theta = float(norm_cfg["rope_theta"])
    is_cohere2 = norm_cfg["model_type"] == "cohere2"
    layer_types = norm_cfg.get("layer_types") if is_cohere2 else None
    window = int(norm_cfg.get("sliding_window", 0)) if is_cohere2 else 0

    def ln_no_bias(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        c = v - v.mean()
        return w * c / np.sqrt((c * c).mean() + eps)

    def silu(v: np.ndarray) -> np.ndarray:
        return v / (1.0 + np.exp(-v))

    wide = {k: v.astype(np.float64) for k, v in tensors.items()}
    inv = 1.0 / (theta ** (np.arange(0, HEAD, 2, dtype=np.float64) / HEAD))

    def rope_interleaved(vec: np.ndarray, pos: int) -> np.ndarray:
        angles = pos * inv
        c, s = np.cos(angles), np.sin(angles)
        out = vec.copy()
        out[0::2] = vec[0::2] * c - vec[1::2] * s
        out[1::2] = vec[0::2] * s + vec[1::2] * c
        return out

    x = [wide["model.embed_tokens.weight"][t].copy() for t in tokens]
    ratio = HEADS // KV_HEADS

    for layer in range(LAYERS):
        p = f"model.layers.{layer}."
        xn = [ln_no_bias(v, wide[p + "input_layernorm.weight"]) for v in x]
        qb = wide.get(p + "self_attn.q_proj.bias", 0.0)
        kb = wide.get(p + "self_attn.k_proj.bias", 0.0)
        vb = wide.get(p + "self_attn.v_proj.bias", 0.0)
        q_nw = wide.get(p + "self_attn.q_norm.weight")
        k_nw = wide.get(p + "self_attn.k_norm.weight")

        is_global_nope = is_cohere2 and layer_types is not None and layer_types[layer] == "full_attention"
        is_sliding = is_cohere2 and layer_types is not None and layer_types[layer] == "sliding_attention"

        q_list: list[np.ndarray] = []
        k_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        for pos, v in enumerate(xn):
            qv = v @ wide[p + "self_attn.q_proj.weight"].T + qb
            kv = v @ wide[p + "self_attn.k_proj.weight"].T + kb
            vv = v @ wide[p + "self_attn.v_proj.weight"].T + vb

            q_heads = []
            for h in range(HEADS):
                qh = qv[h * HEAD : (h + 1) * HEAD]
                if q_nw is not None:
                    qh = ln_no_bias(qh, q_nw)
                if not is_global_nope:
                    qh = rope_interleaved(qh, pos)
                q_heads.append(qh)
            k_heads = []
            for h in range(KV_HEADS):
                kh = kv[h * HEAD : (h + 1) * HEAD]
                if k_nw is not None:
                    kh = ln_no_bias(kh, k_nw)
                if not is_global_nope:
                    kh = rope_interleaved(kh, pos)
                k_heads.append(kh)
            q_list.append(np.concatenate(q_heads))
            k_list.append(np.concatenate(k_heads))
            v_list.append(vv)

        for pos in range(len(tokens)):
            start = max(0, pos + 1 - window) if is_sliding else 0
            att = np.zeros(DIM, dtype=np.float64)
            for h in range(HEADS):
                kh_idx = h // ratio
                qh_v = q_list[pos][h * HEAD : (h + 1) * HEAD]
                scores = np.array(
                    [qh_v @ k_list[t][kh_idx * HEAD : (kh_idx + 1) * HEAD] / np.sqrt(HEAD) for t in range(start, pos + 1)]
                )
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                att[h * HEAD : (h + 1) * HEAD] = sum(
                    scores[idx] * v_list[t][kh_idx * HEAD : (kh_idx + 1) * HEAD]
                    for idx, t in enumerate(range(start, pos + 1))
                )
            attn_out = att @ wide[p + "self_attn.o_proj.weight"].T
            fn = xn[pos]
            mlp_out = (
                silu(fn @ wide[p + "mlp.gate_proj.weight"].T) * (fn @ wide[p + "mlp.up_proj.weight"].T)
            ) @ wide[p + "mlp.down_proj.weight"].T
            x[pos] = x[pos] + attn_out + mlp_out

    wcls = wide["model.embed_tokens.weight"] if config["tie_word_embeddings"] else wide["lm_head.weight"]
    hiddens = [ln_no_bias(v, wide["model.norm.weight"]) for v in x]
    logits = [(wcls @ h) * logit_scale for h in hiddens]
    return logits, hiddens


def _build_cohere_gguf(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
) -> bytes:
    """Build a synthetic GGUF v3 file for `command-r` (`cohere`) or `cohere2`."""
    arch = "cohere2" if config["model_type"] == "cohere2" else "command-r"
    top_map = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    layer_map = {
        "input_layernorm": "attn_norm",
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "self_attn.q_norm": "attn_q_norm",
        "self_attn.k_norm": "attn_k_norm",
        "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down",
    }

    stored: dict[str, tuple[bytes, int, tuple[int, ...]]] = {}
    for name, arr in tensors.items():
        if name in top_map:
            gname = top_map[name]
        else:
            parts = name.split(".")
            layer_idx = parts[2]
            suffix = parts[-1]
            stem = ".".join(parts[3:-1])
            gname = f"blk.{layer_idx}.{layer_map[stem]}.{suffix}"
        stored[gname] = (arr.astype(np.float32).tobytes(), 0, tuple(arr.shape))

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, config["num_hidden_layers"]),
        (f"{arch}.context_length", 4, config["max_position_embeddings"]),
        (f"{arch}.embedding_length", 4, config["hidden_size"]),
        (f"{arch}.feed_forward_length", 4, config["intermediate_size"]),
        (f"{arch}.attention.head_count", 4, config["num_attention_heads"]),
        (f"{arch}.attention.head_count_kv", 4, config["num_key_value_heads"]),
        (f"{arch}.attention.layer_norm_epsilon", 6, float(config["layer_norm_eps"])),
        (f"{arch}.rope.freq_base", 6, float(config["rope_theta"])),
        (f"{arch}.logit_scale", 6, float(config["logit_scale"])),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "default"),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
    ]
    if arch == "cohere2":
        metadata.append((f"{arch}.attention.sliding_window", 4, int(config["sliding_window"])))
        metadata.append((f"{arch}.attention.sliding_window_pattern", 4, int(config["sliding_window_pattern"])))

    string = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    tokens = [f"w{i}" for i in range(config["vocab_size"])]
    out = [b"GGUF", struct.pack("<IQQ", 3, len(stored), len(metadata) + 3)]
    for k, kind, val in metadata:
        out.append(string(k) + struct.pack("<I", kind))
        out.append(metadata_value(kind, val))
    out.append(string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(string, tokens)))
    out.append(
        string("tokenizer.ggml.token_type")
        + struct.pack("<IIQ", 9, 5, len(tokens))
        + struct.pack(f"<{len(tokens)}i", *[1] * len(tokens))
    )
    out.append(string("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, 0))

    blobs: list[bytes] = []
    offset = 0
    for gname, (blob, ggml_type, shape) in stored.items():
        out.append(
            string(gname)
            + struct.pack("<I", len(shape))
            + struct.pack(f"<{len(shape)}Q", *reversed(shape))
            + struct.pack("<IQ", ggml_type, offset)
        )
        aligned = blob + b"\0" * (-len(blob) % 32)
        blobs.append(aligned)
        offset += len(aligned)
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    return head + b"".join(blobs)


def _convert_gguf_bytes(raw: bytes, config: dict[str, Any], dtype: str = "float32") -> tuple[bytes, dict[str, Any]]:
    vocab = unigram(config["vocab_size"])
    conv = with_original(raw, config, vocab, "tokenizer.json", dtype)
    return bytes(conv.checkpoint), dict(conv.options)


def test_cohere_and_cohere2_registration_and_aliases():
    assert "cohere" in FAMILIES
    assert "cohere2" in FAMILIES
    assert KNOWN_ARCHITECTURES["CohereForCausalLM"] == "cohere"
    assert KNOWN_ARCHITECTURES["Cohere2ForCausalLM"] == "cohere2"
    assert GGUF["command-r"][0] == "cohere"
    assert GGUF["cohere2"][0] == "cohere2"
    assert resolve_gguf_arch("command-r") == "command-r"
    assert resolve_gguf_arch("command_r") == "command-r"
    assert resolve_gguf_arch("cohere") == "command-r"
    assert resolve_gguf_arch("cohere2") == "cohere2"
    assert resolve_gguf_arch("command-a") == "cohere2"
    assert resolve_gguf_arch("command-r7b") == "cohere2"


def test_cohere_config_normalization_and_validation():
    _, cfg1 = _make_cohere_model(model_type="cohere", logit_scale=0.0625)
    norm1 = normalize(cfg1)
    assert normalize(norm1) == norm1
    check_config(norm1)
    assert FAMILIES["cohere"].options(norm1) == {"parallel_residual": True, "logit_scale": 0.0625}

    _, cfg2 = _make_cohere_model(model_type="cohere2", sliding_window=4, sliding_window_pattern=4, logit_scale=0.125)
    norm2 = normalize(cfg2)
    assert normalize(norm2) == norm2
    check_config(norm2)
    assert norm2["layer_types"] == ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    opts2 = FAMILIES["cohere2"].options(norm2)
    assert opts2["parallel_residual"] is True
    assert opts2["logit_scale"] == 0.125
    assert opts2["unturned"] == [3]
    assert opts2["local"] == {"layers": [0, 1, 2], "window": 4, "rope_theta": 10000.0}

    with pytest.raises(ValueError, match="silu"):
        check_config(normalize({**cfg1, "hidden_act": "gelu"}))
    with pytest.raises(ValueError, match="MLP layers have biases"):
        check_config(normalize({**cfg1, "mlp_bias": True}))
    with pytest.raises(ValueError, match="logit_scale"):
        check_config(normalize({**cfg1, "logit_scale": 0.0}))
    with pytest.raises(ValueError, match="sliding_window_pattern"):
        check_config(normalize({**cfg2, "sliding_window_pattern": 0}))


@pytest.mark.parametrize(
    "qk_norm, tied, logit_scale, eps",
    [
        (False, True, 0.0625, 1e-5),
        (True, True, 0.0625, 1e-5),
        (True, False, 0.125, 1e-6),
        (False, False, 1.0, 1e-5),
    ],
)
def test_cohere_safetensors_conversion_and_forward_matches_reference(qk_norm, tied, logit_scale, eps):
    tensors, config = _make_cohere_model(
        model_type="cohere",
        qk_norm=qk_norm,
        tied=tied,
        logit_scale=logit_scale,
        layer_norm_eps=eps,
    )
    file = safetensors_file(tensors)
    ckpt = converted(Safetensors(reader(file)), config, "float32")
    opts = FAMILIES["cohere"].options(normalize(config))
    llama = Llama(
        ckpt,
        pack_tokenizer(tiny_vocab(VOCAB)),
        arch="cohere",
        qk_norm=qk_norm,
        **opts,
    )
    tokens = [1, 5, 9, 13, 4]
    want_logits, want_hiddens = _cohere_reference(tensors, config, tokens)
    for pos, tok in enumerate(tokens):
        got = llama.forward(tok, pos)
        assert np.allclose(got, want_logits[pos], rtol=1e-4, atol=1e-4)

    # hidden_states() must remain unscaled by logit_scale
    got_hiddens = llama.hidden_states(tokens)
    assert np.allclose(got_hiddens, np.stack(want_hiddens), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("qk_norm", [False, True])
def test_cohere2_safetensors_sliding_window_and_global_nope_forward(qk_norm):
    tensors, config = _make_cohere_model(
        model_type="cohere2",
        qk_norm=qk_norm,
        tied=True,
        logit_scale=0.0625,
        sliding_window=3,
        sliding_window_pattern=4,
        seed=11,
    )
    file = safetensors_file(tensors)
    ckpt = converted(Safetensors(reader(file)), config, "float32")
    opts = FAMILIES["cohere2"].options(normalize(config))
    llama = Llama(
        ckpt,
        pack_tokenizer(tiny_vocab(VOCAB)),
        arch="cohere",
        qk_norm=qk_norm,
        **opts,
    )
    # 6 tokens > sliding_window (3), exercising sliding truncation on layers 0..2 and global NoPE on layer 3
    tokens = [2, 7, 15, 21, 3, 9]
    want_logits, _ = _cohere_reference(tensors, config, tokens)
    for pos, tok in enumerate(tokens):
        got = llama.forward(tok, pos)
        assert np.allclose(got, want_logits[pos], rtol=1e-4, atol=1e-4)


def test_cohere_gguf_conversion_and_forward_matches_reference():
    tensors, config = _make_cohere_model(
        model_type="cohere",
        qk_norm=True,
        tied=True,
        logit_scale=0.0625,
        seed=19,
    )
    raw_gguf = _build_cohere_gguf(tensors, config)
    meta, gguf_tensors, base = gguf_read(raw_gguf)
    _, gguf_cfg = gguf_model(meta, gguf_tensors, base)
    assert gguf_cfg["model_type"] == "cohere"
    assert np.isclose(gguf_cfg["logit_scale"], 0.0625)

    ckpt, opts = _convert_gguf_bytes(raw_gguf, config, dtype="float32")
    assert opts["arch"] == "cohere"
    assert opts["qk_norm"] is True
    assert opts["parallel_residual"] is True
    assert np.isclose(opts["logit_scale"], 0.0625)

    llama = Llama(
        ckpt,
        pack_tokenizer(tiny_vocab(VOCAB)),
        arch=opts["arch"],
        bias=opts["bias"],
        qk_norm=opts["qk_norm"],
        parallel_residual=opts["parallel_residual"],
        logit_scale=opts["logit_scale"],
        rope_theta=opts["rope_theta"],
    )
    tokens = [1, 4, 8, 12]
    want_logits, _ = _cohere_reference(tensors, config, tokens)
    for pos, tok in enumerate(tokens):
        assert np.allclose(llama.forward(tok, pos), want_logits[pos], rtol=1e-4, atol=1e-4)


def test_cohere2_gguf_conversion_and_forward_matches_reference():
    tensors, config = _make_cohere_model(
        model_type="cohere2",
        qk_norm=False,
        tied=False,
        logit_scale=0.125,
        sliding_window=3,
        sliding_window_pattern=4,
        seed=23,
    )
    raw_gguf = _build_cohere_gguf(tensors, config)
    meta, gguf_tensors, base = gguf_read(raw_gguf)
    _, gguf_cfg = gguf_model(meta, gguf_tensors, base)
    assert gguf_cfg["model_type"] == "cohere2"
    assert gguf_cfg["layer_types"] == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]

    ckpt, opts = _convert_gguf_bytes(raw_gguf, config, dtype="float32")
    assert opts["arch"] == "cohere2"
    assert opts["parallel_residual"] is True
    assert np.isclose(opts["logit_scale"], 0.125)
    assert opts["unturned"] == [3]
    assert opts["local"] == {"layers": [0, 1, 2], "window": 3, "rope_theta": 10000.0}

    llama = Llama(
        ckpt,
        pack_tokenizer(tiny_vocab(VOCAB)),
        arch=opts["arch"],
        bias=opts["bias"],
        parallel_residual=opts["parallel_residual"],
        logit_scale=opts["logit_scale"],
        local=opts["local"],
        unturned=opts["unturned"],
        rope_theta=opts["rope_theta"],
    )
    tokens = [3, 6, 11, 17, 2, 14]
    want_logits, _ = _cohere_reference(tensors, config, tokens)
    for pos, tok in enumerate(tokens):
        assert np.allclose(llama.forward(tok, pos), want_logits[pos], rtol=1e-4, atol=1e-4)


def test_cohere_gguf_agrees_checks():
    _, cfg1 = _make_cohere_model(model_type="cohere", logit_scale=0.0625)
    norm1 = normalize(cfg1)
    pairs1 = FAMILIES["cohere"].agrees(norm1, norm1)
    assert all(left == right for _, left, right in pairs1)

    diff1 = normalize({**cfg1, "logit_scale": 0.125})
    pairs1_diff = {label: (left, right) for label, left, right in FAMILIES["cohere"].agrees(norm1, diff1)}
    assert pairs1_diff["logit scale"][0] != pairs1_diff["logit scale"][1]

    _, cfg2 = _make_cohere_model(model_type="cohere2", sliding_window=3, sliding_window_pattern=4)
    norm2 = normalize(cfg2)
    pairs2 = FAMILIES["cohere2"].agrees(norm2, norm2)
    assert all(left == right for _, left, right in pairs2)
