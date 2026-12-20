"""T3166: Unit and numerical-parity tests for Meta Muse Glimmer 1.5 (`muse_glimmer` / GGUF `muse-glimmer`)."""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from convert.config import check_config, normalize
from convert.conversion import Conversion
from convert.families import FAMILIES, GGUF, family_of
from convert.families.muse_glimmer import (
    MUSE_GLIMMER,
    MUSE_GLIMMER_WHOLE,
    muse_glimmer_agrees,
    muse_glimmer_before,
    muse_glimmer_check,
    muse_glimmer_gguf_config,
    muse_glimmer_gguf_marks,
    muse_glimmer_language_model,
    muse_glimmer_options,
    muse_glimmer_unturned,
)
from convert.plan import transformed
from engine.layout import LAYOUTS, tensor_rows
from engine.model import Llama


def _tiny_text_config(*, tied: bool = False) -> dict[str, Any]:
    return {
        "model_type": "muse_glimmer_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "hidden_activation": "silu",
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-5,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "sliding_window": 4,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "tie_word_embeddings": tied,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }


def _tiny_vlm_config(*, tied: bool = True) -> dict[str, Any]:
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "tie_word_embeddings": tied,
        "text_config": _tiny_text_config(tied=tied),
        "vision_config": {"model_type": "muse_glimmer_vision", "hidden_size": 32},
    }


def _minimal_tokenizer_json(vocab_size: int = 64) -> bytes:
    vocab = {f"t{i}": i for i in range(vocab_size)}
    vocab["t"] = 3
    vocab["0"] = 4
    vocab["<|begin_of_text|>"] = 1
    vocab["<|end_of_text|>"] = 2
    payload = {
        "version": "1.0",
        "added_tokens": [
            {"id": 1, "content": "<|begin_of_text|>", "special": True},
            {"id": 2, "content": "<|end_of_text|>", "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab, "merges": [["t", "0"]]},
    }
    return json.dumps(payload).encode("utf-8")


def _build_safetensors(tensors: dict[str, np.ndarray]) -> tuple[str, int, bytes]:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = f32.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    body = b"".join(chunks)
    return hdr_bytes.decode("utf-8"), 8 + len(hdr_bytes), body


def _make_weights(cfg: dict[str, Any], seed: int = 7, *, prefix: str = "model.", tied: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg["hidden_size"]
    h = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    v = cfg["vocab_size"]
    q_dim = nh * hd
    kv_dim = nkv * hd

    def mat(r: int, c: int) -> np.ndarray:
        return (rng.standard_normal((r, c)) * 0.05).astype(np.float32)

    def vec(n: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal((n,)) * scale).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        prefix + "embed_tokens.weight": mat(v, d),
        prefix + "norm.weight": (1.0 + vec(d, 0.05)).astype(np.float32),
    }
    if not tied:
        tensors["lm_head.weight"] = mat(v, d)
    for i in range(cfg["num_hidden_layers"]):
        lp = f"{prefix}layers.{i}."
        tensors[lp + "input_layernorm.weight"] = vec(d)
        tensors[lp + "post_attention_layernorm.weight"] = vec(d)
        tensors[lp + "pre_feedforward_layernorm.weight"] = vec(d)
        tensors[lp + "post_feedforward_layernorm.weight"] = vec(d)
        tensors[lp + "self_attn.q_proj.weight"] = mat(q_dim, d)
        tensors[lp + "self_attn.gate_proj.weight"] = mat(q_dim, d)
        tensors[lp + "self_attn.k_proj.weight"] = mat(kv_dim, d)
        tensors[lp + "self_attn.v_proj.weight"] = mat(kv_dim, d)
        tensors[lp + "self_attn.o_proj.weight"] = mat(d, q_dim)
        tensors[lp + "mlp.gate_proj.weight"] = mat(h, d)
        tensors[lp + "mlp.up_proj.weight"] = mat(h, d)
        tensors[lp + "mlp.down_proj.weight"] = mat(d, h)
    return tensors


def _ref_forward(cfg: dict[str, Any], tensors: dict[str, np.ndarray], tokens: list[int], prefix: str = "model.") -> np.ndarray:
    """Independent NumPy port of Hugging Face modeling_muse_glimmer.py."""
    eps = float(cfg["rms_norm_eps"])
    post_eps = float(cfg.get("post_norm_eps", eps))
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    theta = float(cfg["rope_parameters"]["rope_theta"])
    win = int(cfg["sliding_window"])
    qk_scale = float(cfg["qk_scale_factor"])

    def rmsnorm(x: np.ndarray, w: np.ndarray | None, e: float) -> np.ndarray:
        x32 = x.astype(np.float32)
        ms = np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(e)
        out = x32 * np.power(ms, -0.5)
        return (out * w.astype(np.float32) if w is not None else out).astype(np.float32)

    def rotate_half(x: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)

    emb = tensors[prefix + "embed_tokens.weight"]
    h = rmsnorm(emb[tokens], None, eps)
    t_len = h.shape[0]
    inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    freqs = np.arange(t_len, dtype=np.float32)[:, None] * inv_freq[None, :]
    emb_f = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb_f)[None, :, :]
    sin = np.sin(emb_f)[None, :, :]

    for i in range(cfg["num_hidden_layers"]):
        lp = f"{prefix}layers.{i}."
        res = h
        hn = rmsnorm(h, 1.0 + tensors[lp + "input_layernorm.weight"], eps)
        q = (hn @ tensors[lp + "self_attn.q_proj.weight"].T).reshape(t_len, nh, hd).transpose(1, 0, 2)
        k = (hn @ tensors[lp + "self_attn.k_proj.weight"].T).reshape(t_len, nkv, hd).transpose(1, 0, 2)
        v = (hn @ tensors[lp + "self_attn.v_proj.weight"].T).reshape(t_len, nkv, hd).transpose(1, 0, 2)
        q = rmsnorm(q, None, eps) * np.float32(qk_scale)
        k = rmsnorm(k, None, eps)
        if cfg["layer_rope_theta"][i]:
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
        rep = nh // nkv
        k_rep = np.repeat(k, rep, axis=0)
        v_rep = np.repeat(v, rep, axis=0)
        scores = np.matmul(q, k_rep.transpose(0, 2, 1)) * (hd**-0.5)
        is_sliding = cfg["layer_types"][i] == "sliding_attention"
        mask = np.zeros((t_len, t_len), dtype=np.float32)
        for r in range(t_len):
            for c in range(t_len):
                if c > r or (is_sliding and (r - c) >= win):
                    mask[r, c] = -1e9
        scores = scores + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.matmul(probs, v_rep).transpose(1, 0, 2).reshape(t_len, nh * hd)
        gate = hn @ tensors[lp + "self_attn.gate_proj.weight"].T
        attn_out = attn_out * (1.0 / (1.0 + np.exp(-gate)))
        attn_out = attn_out @ tensors[lp + "self_attn.o_proj.weight"].T
        attn_out = rmsnorm(attn_out, 1.0 + tensors[lp + "post_attention_layernorm.weight"], post_eps)
        h = res + attn_out

        res = h
        hn = rmsnorm(h, 1.0 + tensors[lp + "pre_feedforward_layernorm.weight"], eps)
        g = hn @ tensors[lp + "mlp.gate_proj.weight"].T
        u = hn @ tensors[lp + "mlp.up_proj.weight"].T
        ffn = ((g / (1.0 + np.exp(-g))) * u) @ tensors[lp + "mlp.down_proj.weight"].T
        ffn = rmsnorm(ffn, 1.0 + tensors[lp + "post_feedforward_layernorm.weight"], post_eps)
        h = res + ffn

    h = rmsnorm(h, tensors[prefix + "norm.weight"], eps)
    wcls = tensors.get("lm_head.weight", emb)
    logits = (h @ wcls.T) * np.float32(cfg["output_multiplier"])
    cap = np.float32(cfg["final_logit_softcapping"])
    return np.tanh(logits / cap) * cap


def _build_synthetic_gguf(cfg: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str = "model.") -> bytes:
    """Build a minimal valid GGUF v3 binary for `muse-glimmer` matching llama.cpp conventions."""
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    v = cfg["vocab_size"]

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_str(k: str, val: str) -> bytes:
        return pack_str(k) + struct.pack("<I", 8) + pack_str(val)

    def kv_u32(k: str, val: int) -> bytes:
        return pack_str(k) + struct.pack("<I", 4) + struct.pack("<I", val)

    def kv_f32(k: str, val: float) -> bytes:
        return pack_str(k) + struct.pack("<I", 6) + struct.pack("<f", val)

    def kv_arr_str(k: str, vals: list[str]) -> bytes:
        return pack_str(k) + struct.pack("<IIIQ", 9, 8, 0, len(vals))[:16]  # replaced below

    def kv_array(k: str, elem_type: int, payload: bytes, count: int) -> bytes:
        return pack_str(k) + struct.pack("<IIQ", 9, elem_type, count) + payload

    tokens_list = [f"t{i}" for i in range(v)]
    tokens_list[1] = "<|begin_of_text|>"
    tokens_list[2] = "<|end_of_text|>"
    tokens_list[3] = "t"
    tokens_list[4] = "0"
    tok_types = [1] * v
    tok_types[1] = 3
    tok_types[2] = 3

    kvs = [
        kv_str("general.architecture", "muse-glimmer"),
        kv_u32("muse-glimmer.block_count", cfg["num_hidden_layers"]),
        kv_u32("muse-glimmer.context_length", cfg["max_position_embeddings"]),
        kv_u32("muse-glimmer.embedding_length", cfg["hidden_size"]),
        kv_u32("muse-glimmer.feed_forward_length", cfg["intermediate_size"]),
        kv_u32("muse-glimmer.attention.head_count", nh),
        kv_u32("muse-glimmer.attention.head_count_kv", nkv),
        kv_u32("muse-glimmer.attention.key_length", hd),
        kv_u32("muse-glimmer.attention.value_length", hd),
        kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"]),
        kv_u32("muse-glimmer.attention.sliding_window", cfg["sliding_window"]),
        kv_u32("muse-glimmer.attention.sliding_window_pattern", 4),
        kv_f32("muse-glimmer.rope.freq_base", cfg["rope_parameters"]["rope_theta"]),
        kv_f32("muse-glimmer.rope.freq_base_swa", cfg["rope_parameters"]["rope_theta"]),
        kv_f32("muse-glimmer.logit_scale", cfg["output_multiplier"]),
        kv_f32("muse-glimmer.final_logit_softcapping", cfg["final_logit_softcapping"]),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "inkling2"),
        kv_u32("tokenizer.ggml.bos_token_id", 1),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
        kv_array("tokenizer.ggml.tokens", 8, b"".join(pack_str(t) for t in tokens_list), v),
        kv_array("tokenizer.ggml.token_type", 5, struct.pack(f"<{v}i", *tok_types), v),
        kv_array("tokenizer.ggml.merges", 8, pack_str("t 0"), 1),
    ]

    # Map HF weights to llama.cpp GGUF tensors (with +1 folded into 4 centered norms,
    # permute_heads applied to attn_q/attn_k for LLAMA_ROPE_TYPE_NORM, and synthesized q_norm/k_norm).
    gguf_tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", tensors[prefix + "embed_tokens.weight"]),
        ("output_norm.weight", tensors[prefix + "norm.weight"]),
        ("output.weight", tensors.get("lm_head.weight", tensors[prefix + "embed_tokens.weight"])),
    ]
    for i in range(cfg["num_hidden_layers"]):
        lp = f"{prefix}layers.{i}."
        gguf_tensors.extend([
            (f"blk.{i}.attn_norm.weight", tensors[lp + "input_layernorm.weight"] + np.float32(1.0)),
            (f"blk.{i}.post_attention_norm.weight", tensors[lp + "post_attention_layernorm.weight"] + np.float32(1.0)),
            (f"blk.{i}.ffn_norm.weight", tensors[lp + "pre_feedforward_layernorm.weight"] + np.float32(1.0)),
            (f"blk.{i}.post_ffw_norm.weight", tensors[lp + "post_feedforward_layernorm.weight"] + np.float32(1.0)),
            (f"blk.{i}.attn_q.weight", transformed(tensors[lp + "self_attn.q_proj.weight"], ("permute", nh), hd)),
            (f"blk.{i}.attn_k.weight", transformed(tensors[lp + "self_attn.k_proj.weight"], ("permute", nkv), hd)),
            (f"blk.{i}.attn_v.weight", tensors[lp + "self_attn.v_proj.weight"]),
            (f"blk.{i}.attn_output.weight", tensors[lp + "self_attn.o_proj.weight"]),
            (f"blk.{i}.attn_gate.weight", tensors[lp + "self_attn.gate_proj.weight"]),
            (f"blk.{i}.attn_q_norm.weight", np.full((hd,), np.float32(cfg["qk_scale_factor"]), dtype=np.float32)),
            (f"blk.{i}.attn_k_norm.weight", np.ones((hd,), dtype=np.float32)),
            (f"blk.{i}.ffn_gate.weight", tensors[lp + "mlp.gate_proj.weight"]),
            (f"blk.{i}.ffn_up.weight", tensors[lp + "mlp.up_proj.weight"]),
            (f"blk.{i}.ffn_down.weight", tensors[lp + "mlp.down_proj.weight"]),
        ])

    align = 32
    t_infos = []
    t_blobs = []
    rel_off = 0
    for name, arr in gguf_tensors:
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = f32.tobytes()
        # GGUF stores dims in reverse (ne[0] = inner dim)
        dims = list(reversed(f32.shape))
        t_infos.append(
            pack_str(name)
            + struct.pack("<I", len(dims))
            + struct.pack(f"<{len(dims)}Q", *dims)
            + struct.pack("<IQ", 0, rel_off)  # type=0 (F32)
        )
        t_blobs.append(raw)
        rel_off += len(raw)
        pad = (-rel_off) % align
        if pad:
            t_blobs.append(b"\x00" * pad)
            rel_off += pad

    head = b"GGUF" + struct.pack("<IQQ", 3, len(gguf_tensors), len(kvs)) + b"".join(kvs) + b"".join(t_infos)
    pad = (-len(head)) % align
    return head + (b"\x00" * pad) + b"".join(t_blobs)


def test_muse_glimmer_registration_and_layout() -> None:
    assert "muse_glimmer_text" in FAMILIES
    assert "muse_glimmer" in FAMILIES
    assert "muse-glimmer" in GGUF
    assert FAMILIES["muse_glimmer_text"] is MUSE_GLIMMER
    assert FAMILIES["muse_glimmer"] is MUSE_GLIMMER_WHOLE
    assert "muse_glimmer" in LAYOUTS
    assert LAYOUTS["muse_glimmer"].local is True
    assert LAYOUTS["muse_glimmer"].unturned is True

    rows = tensor_rows((32, 64, 4, 4, 2, -64, 16), {"arch": "muse_glimmer", "head_dim": 8})
    names = [r.name for r in rows]
    for required in ("token_embedding_table", "rms_att_weight", "wq", "wg", "wk", "wv", "wo", "q_norm", "k_norm",
                     "rms_att_post_weight", "rms_ffn_weight", "w1", "w2", "w3", "rms_ffn_post_weight",
                     "rms_final_weight", "wcls"):
        assert required in names


def test_muse_glimmer_config_normalization_and_validation() -> None:
    vlm = _tiny_vlm_config(tied=True)
    unwrapped = muse_glimmer_language_model(vlm)
    assert unwrapped["model_type"] == "muse_glimmer_text"
    norm = normalize(vlm)
    assert norm["model_type"] == "muse_glimmer_text"
    assert norm["tie_word_embeddings"] is False
    assert norm["rope_theta"] == 500000.0
    assert norm["rope_local_base_freq"] == 500000.0
    # Idempotency
    assert muse_glimmer_before(norm) == norm
    check_config(norm)
    assert family_of(norm) is MUSE_GLIMMER
    assert muse_glimmer_unturned(norm) == [3]

    opts = muse_glimmer_options(norm)
    assert opts["local"] == {"layers": [0, 1, 2], "window": 4, "rope_theta": 500000.0}
    assert opts["unturned"] == [3]
    assert opts["softcap"] == 20.0

    # Validation refusals
    bad = dict(norm, hidden_activation="gelu")
    with pytest.raises(ValueError, match="silu"):
        muse_glimmer_check(bad)
    with pytest.raises(ValueError, match="biases"):
        muse_glimmer_check(dict(norm, attention_bias=True))
    with pytest.raises(ValueError, match="qk_scale_factor"):
        muse_glimmer_check(dict(norm, qk_scale_factor=0.0))
    with pytest.raises(ValueError, match="output_multiplier"):
        muse_glimmer_check(dict(norm, output_multiplier=-1.0))


def test_muse_glimmer_gguf_metadata_and_marks() -> None:
    meta = {
        "block_count": 4,
        "context_length": 128,
        "embedding_length": 32,
        "feed_forward_length": 64,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 8,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.sliding_window": 4,
        "attention.sliding_window_pattern": 4,
        "rope.freq_base": 500000.0,
        "rope.freq_base_swa": 500000.0,
        "logit_scale": 0.196116135,
        "final_logit_softcapping": 20.0,
    }
    cfg = muse_glimmer_gguf_config(lambda k, d=None: meta.get(k, d), {})
    assert cfg["layer_types"] == ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    assert cfg["layer_rope_theta"] == [500000.0, 500000.0, 500000.0, 0]
    assert cfg["final_logit_softcapping"] == 20.0

    marks = muse_glimmer_gguf_marks(cfg)
    assert marks["attn_q.weight"] == {"turned": 4}
    assert marks["attn_k.weight"] == {"turned": 2}
    for norm_name in ("attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"):
        assert marks[norm_name] == {"done": "one"}
    assert "output_norm.weight" not in marks

    agrees = muse_glimmer_agrees(cfg, normalize(_tiny_text_config()))
    for label, left, right in agrees:
        assert left == right, f"Mismatch on {label}: {left!r} != {right!r}"


@pytest.mark.parametrize("tied,prefix", [(False, "model."), (True, "model.language_model.")])
def test_muse_glimmer_safetensors_forward_parity(tied: bool, prefix: str) -> None:
    cfg = _tiny_vlm_config(tied=tied) if prefix.startswith("model.language_model.") else _tiny_text_config(tied=tied)
    text_cfg = cfg["text_config"] if "text_config" in cfg else cfg
    tensors = _make_weights(text_cfg, seed=11 if tied else 7, prefix=prefix, tied=tied)
    hdr_text, base, body = _build_safetensors(tensors)

    conv = Conversion(
        hdr_text, base, json.dumps(cfg), _minimal_tokenizer_json(text_cfg["vocab_size"]),
        "tokenizer.json", dtype="float32", max_seq_len=16, start=base,
    )
    conv.feed(body)
    conv.finish()

    opts = {k: v for k, v in conv.options.items() if k != "template"}
    model = Llama(bytes(conv.checkpoint), bytes(conv.tokenizer), kernels=None, **opts)
    tokens = [1, 5, 12, 23, 31, 7]  # > sliding_window=4 to exercise SWA masking + global NoPE layer!
    ours = np.stack([np.asarray(model.forward(tok, pos), dtype=np.float32).copy() for pos, tok in enumerate(tokens)])
    ref = _ref_forward(text_cfg, tensors, tokens, prefix=prefix)

    max_diff = float(np.max(np.abs(ours - ref)))
    assert max_diff < 5e-5, f"max_abs_diff={max_diff} too large"
    assert np.array_equal(np.argmax(ours, axis=-1), np.argmax(ref, axis=-1))


def test_muse_glimmer_gguf_matches_safetensors_logits() -> None:
    cfg = _tiny_text_config(tied=False)
    tensors = _make_weights(cfg, seed=19, prefix="model.", tied=False)
    hdr_text, base, body = _build_safetensors(tensors)

    conv_st = Conversion(
        hdr_text, base, json.dumps(cfg), _minimal_tokenizer_json(cfg["vocab_size"]),
        "tokenizer.json", dtype="float32", max_seq_len=16, start=base,
    )
    conv_st.feed(body)
    conv_st.finish()

    gguf_bytes = _build_synthetic_gguf(cfg, tensors, prefix="model.")
    conv_gguf = Conversion.from_gguf(gguf_bytes, dtype="float32", max_seq_len=16, blocks=False)
    conv_gguf.feed(gguf_bytes[conv_gguf.base:])
    conv_gguf.finish()

    m_st = Llama(bytes(conv_st.checkpoint), bytes(conv_st.tokenizer), kernels=None,
                 **{k: v for k, v in conv_st.options.items() if k != "template"})
    m_gg = Llama(bytes(conv_gguf.checkpoint), bytes(conv_gguf.tokenizer), kernels=None,
                 **{k: v for k, v in conv_gguf.options.items() if k != "template"})

    tokens = [1, 4, 9, 17, 25, 3]
    out_st = np.stack([np.asarray(m_st.forward(tok, pos), dtype=np.float32).copy() for pos, tok in enumerate(tokens)])
    out_gg = np.stack([np.asarray(m_gg.forward(tok, pos), dtype=np.float32).copy() for pos, tok in enumerate(tokens)])
    max_diff = float(np.max(np.abs(out_st - out_gg)))
    assert max_diff < 1e-6, f"GGUF vs Safetensors max_abs_diff={max_diff}"
    assert np.array_equal(np.argmax(out_st, axis=-1), np.argmax(out_gg, axis=-1))
