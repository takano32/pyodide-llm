"""T3064: Comprehensive unit tests for OLMo / OLMo 2 / OLMo 3 / OLMoE (`olmo` / `olmo2` / `olmoe`) families.

Covers:
- Family registry, HF `architectures` mapping, GGUF `general.architecture` & aliases, and config validation.
- Synthetic `olmo` (non-parametric LayerNorm, optional `clip_qkv`, SwiGLU, RoPE) safetensors & GGUF conversion + forward pass.
- Synthetic `olmo2` (Post-Norm RMSNorm + full-width QK-Norm, SwiGLU, RoPE) safetensors & GGUF conversion + forward pass.
- Synthetic `olmoe` (64-expert Top-8 Sparse MoE + full-width QK-Norm + Pre-Norm RMSNorm, SwiGLU, RoPE) safetensors (split & fused) & GGUF conversion + forward pass.
- Exact numerical equivalence against independent Hugging Face-order NumPy reference implementations.
"""
from __future__ import annotations

import json
import math
import struct
from typing import Any

import numpy as np
import pytest
from convert.config import check_config, normalize
from convert.conversion import Conversion
from convert.families import FAMILIES, GGUF, KNOWN_ARCHITECTURES, family_of, resolve_gguf_arch
from convert.gguf import gguf_agrees, gguf_model, gguf_read
from engine.model import Llama

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGML_F32 = 0


def _tiny_bytebpe_tokenizer(vocab_size: int) -> bytes:
    vocab = {f"t{i}": i for i in range(vocab_size - 1)}
    vocab["t0t1"] = vocab_size - 1
    tok = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
        "added_tokens": [],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
    }
    return json.dumps(tok).encode("utf-8")


def _safetensors_bytes(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, Any] = {}
    body = bytearray()
    for name, arr in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr_f32.tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr_f32.shape),
            "data_offsets": [start, len(body)],
        }
    head_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(head_bytes)) + head_bytes + bytes(body)


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv(key: str, value_type: int, value: Any) -> bytes:
    out = _gguf_str(key) + struct.pack("<I", value_type)
    if value_type == 4:  # uint32
        return out + struct.pack("<I", int(value))
    if value_type == 6:  # float32
        return out + struct.pack("<f", float(value))
    if value_type == 7:  # bool
        return out + struct.pack("<?", bool(value))
    if value_type == 8:  # string
        return out + _gguf_str(str(value))
    if value_type == 9:  # array (elem_type, items)
        elem_type, items = value
        body = bytearray(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            if elem_type == 4:
                body += struct.pack("<I", int(item))
            elif elem_type == 5:
                body += struct.pack("<i", int(item))
            elif elem_type == 6:
                body += struct.pack("<f", float(item))
            elif elem_type == 8:
                body += _gguf_str(str(item))
            else:
                raise ValueError(f"Unsupported array elem_type {elem_type}")
        return out + bytes(body)
    raise ValueError(f"Unsupported GGUF metadata type {value_type}")


def _build_gguf(
    metadata: list[tuple[str, int, Any]],
    tensors: list[tuple[str, np.ndarray]],
    vocab_size: int,
) -> bytes:
    full_meta = list(metadata) + [
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "gpt-2"),
        ("tokenizer.ggml.tokens", 9, (8, [f"t{i}" for i in range(vocab_size - 1)] + ["t0t1"])),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, ["t0 t1"])),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
    ]
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(full_meta))
    for k, vtype, val in full_meta:
        buf += _gguf_kv(k, vtype, val)

    data = bytearray()
    for name, arr in tensors:
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if len(data) % GGUF_ALIGN:
            data += b"\x00" * (GGUF_ALIGN - (len(data) % GGUF_ALIGN))
        offset = len(data)
        data += arr_f32.tobytes()
        # GGUF stores dimensions in reversed (ggml ne0, ne1, ...) order
        ggml_dims = list(reversed(arr_f32.shape))
        buf += _gguf_str(name)
        buf += struct.pack("<I", len(ggml_dims))
        for d in ggml_dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", GGML_F32, offset)

    if len(buf) % GGUF_ALIGN:
        buf += b"\x00" * (GGUF_ALIGN - (len(buf) % GGUF_ALIGN))
    buf += data
    return bytes(buf)


def _convert_safetensors(tensors: dict[str, np.ndarray], config: dict[str, Any], max_seq_len: int = 32) -> Conversion:
    raw = _safetensors_bytes(tensors)
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_text = raw[8 : 8 + header_len].decode("utf-8")
    base = 8 + header_len
    conv = Conversion(
        header_text,
        base,
        json.dumps(config),
        _tiny_bytebpe_tokenizer(config["vocab_size"]),
        "tokenizer.json",
        dtype="float32",
        max_seq_len=max_seq_len,
        start=base,
    )
    conv.feed(raw[base:])
    conv.finish()
    return conv


def _convert_gguf(gguf_bytes: bytes, max_seq_len: int = 32) -> Conversion:
    conv = Conversion.from_gguf(gguf_bytes, dtype="float32", max_seq_len=max_seq_len)
    conv.feed(gguf_bytes[conv.base:])
    conv.finish()
    return conv


def _load_model(conv: Conversion) -> Llama:
    opts = {k: v for k, v in conv.options.items() if k != "template"}
    return Llama(bytes(conv.checkpoint), bytes(conv.tokenizer), kernels=None, **opts)


# ---- Independent Hugging Face-order NumPy reference implementations ----

def _hf_rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _hf_apply_rope(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    """Apply HF rotate_half RoPE to (n_heads, head_dim) float32 array at position `pos`."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = pos * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb).astype(np.float32)
    sin = np.sin(emb).astype(np.float32)
    return (x * cos + _hf_rotate_half(x) * sin).astype(np.float32)


def _ref_layernorm_noparam(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean()
    centred = x - mean
    return (centred / np.sqrt(np.mean(centred * centred) + np.float32(eps))).astype(np.float32)


def _ref_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return (weight * x / np.sqrt(np.mean(x * x) + np.float32(eps))).astype(np.float32)


def _ref_silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def _ref_gqa_step(
    q: np.ndarray,
    k_cache: list[np.ndarray],
    v_cache: list[np.ndarray],
    k_cur: np.ndarray,
    v_cur: np.ndarray,
) -> np.ndarray:
    k_cache.append(k_cur)
    v_cache.append(v_cur)
    keys = np.stack(k_cache, axis=1)  # (n_kv_heads, seq, head_dim)
    vals = np.stack(v_cache, axis=1)
    n_heads, head_dim = q.shape
    n_kv_heads = keys.shape[0]
    group = n_heads // n_kv_heads
    out = np.empty((n_heads, head_dim), dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(head_dim))
    for h in range(n_heads):
        kv_h = h // group
        scores = (keys[kv_h] @ q[h]) * scale
        scores = scores - np.max(scores)
        probs = np.exp(scores)
        probs /= np.sum(probs)
        out[h] = probs @ vals[kv_h]
    return out.reshape(-1)


def _ref_olmo_forward(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
) -> np.ndarray:
    dim = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    head_dim = config.get("head_dim") or (dim // n_heads)
    theta = float(config.get("rope_theta", 10000.0))
    clip_qkv = config.get("clip_qkv")
    k_caches: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    v_caches: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    logits = np.zeros(config["vocab_size"], dtype=np.float32)
    for pos, tok in enumerate(tokens):
        x = tensors["model.embed_tokens.weight"][tok].astype(np.float32).copy()
        for l in range(n_layers):
            p = f"model.layers.{l}."
            h = _ref_layernorm_noparam(x)
            q = tensors[p + "self_attn.q_proj.weight"] @ h
            k = tensors[p + "self_attn.k_proj.weight"] @ h
            v = tensors[p + "self_attn.v_proj.weight"] @ h
            if clip_qkv is not None:
                c = np.float32(clip_qkv)
                q = np.clip(q, -c, c)
                k = np.clip(k, -c, c)
                v = np.clip(v, -c, c)
            q_h = _hf_apply_rope(q.reshape(n_heads, head_dim), pos, theta)
            k_h = _hf_apply_rope(k.reshape(n_kv_heads, head_dim), pos, theta)
            v_h = v.reshape(n_kv_heads, head_dim)
            attn_out = _ref_gqa_step(q_h, k_caches[l], v_caches[l], k_h, v_h)
            x = x + (tensors[p + "self_attn.o_proj.weight"] @ attn_out)

            hf = _ref_layernorm_noparam(x)
            gate = tensors[p + "mlp.gate_proj.weight"] @ hf
            up = tensors[p + "mlp.up_proj.weight"] @ hf
            x = x + (tensors[p + "mlp.down_proj.weight"] @ (_ref_silu(gate) * up))
        x = _ref_layernorm_noparam(x)
        wcls = tensors.get("lm_head.weight", tensors["model.embed_tokens.weight"])
        logits = (wcls @ x).astype(np.float32)
    return logits


def _ref_olmo2_forward(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
) -> np.ndarray:
    dim = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    head_dim = config.get("head_dim") or (dim // n_heads)
    theta = float(config.get("rope_theta", 500000.0))
    eps = float(config.get("rms_norm_eps", 1e-6))
    k_caches: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    v_caches: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    logits = np.zeros(config["vocab_size"], dtype=np.float32)
    for pos, tok in enumerate(tokens):
        x = tensors["model.embed_tokens.weight"][tok].astype(np.float32).copy()
        for l in range(n_layers):
            p = f"model.layers.{l}."
            # Post-Norm: NO pre-attention norm; QK-Norm is full-width (q_dim / kv_dim)
            q = _ref_rmsnorm(tensors[p + "self_attn.q_proj.weight"] @ x, tensors[p + "self_attn.q_norm.weight"], eps)
            k = _ref_rmsnorm(tensors[p + "self_attn.k_proj.weight"] @ x, tensors[p + "self_attn.k_norm.weight"], eps)
            v = tensors[p + "self_attn.v_proj.weight"] @ x
            q_h = _hf_apply_rope(q.reshape(n_heads, head_dim), pos, theta)
            k_h = _hf_apply_rope(k.reshape(n_kv_heads, head_dim), pos, theta)
            v_h = v.reshape(n_kv_heads, head_dim)
            attn_out = tensors[p + "self_attn.o_proj.weight"] @ _ref_gqa_step(q_h, k_caches[l], v_caches[l], k_h, v_h)
            attn_out = _ref_rmsnorm(attn_out, tensors[p + "post_attention_layernorm.weight"], eps)
            x = x + attn_out

            # Post-Norm: NO pre-FFN norm
            gate = tensors[p + "mlp.gate_proj.weight"] @ x
            up = tensors[p + "mlp.up_proj.weight"] @ x
            ffn_out = tensors[p + "mlp.down_proj.weight"] @ (_ref_silu(gate) * up)
            ffn_out = _ref_rmsnorm(ffn_out, tensors[p + "post_feedforward_layernorm.weight"], eps)
            x = x + ffn_out
        x = _ref_rmsnorm(x, tensors["model.norm.weight"], eps)
        wcls = tensors.get("lm_head.weight", tensors["model.embed_tokens.weight"])
        logits = (wcls @ x).astype(np.float32)
    return logits


def _ref_olmoe_forward(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
    *,
    split_experts: bool = True,
) -> np.ndarray:
    dim = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    head_dim = config.get("head_dim") or (dim // n_heads)
    theta = float(config.get("rope_theta", 10000.0))
    eps = float(config.get("rms_norm_eps", 1e-5))
    top_k = int(config["num_experts_per_tok"])
    norm_topk = bool(config.get("norm_topk_prob", False))
    clip_qkv = config.get("clip_qkv")
    k_caches: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    v_caches: list[list[np.ndarray]] = [[] for _ in range(n_layers)]

    logits = np.zeros(config["vocab_size"], dtype=np.float32)
    for pos, tok in enumerate(tokens):
        x = tensors["model.embed_tokens.weight"][tok].astype(np.float32).copy()
        for l in range(n_layers):
            p = f"model.layers.{l}."
            h = _ref_rmsnorm(x, tensors[p + "input_layernorm.weight"], eps)
            q = tensors[p + "self_attn.q_proj.weight"] @ h
            k = tensors[p + "self_attn.k_proj.weight"] @ h
            v = tensors[p + "self_attn.v_proj.weight"] @ h
            if clip_qkv is not None:
                c = np.float32(clip_qkv)
                q = np.clip(q, -c, c)
                k = np.clip(k, -c, c)
                v = np.clip(v, -c, c)
            q = _ref_rmsnorm(q, tensors[p + "self_attn.q_norm.weight"], eps)
            k = _ref_rmsnorm(k, tensors[p + "self_attn.k_norm.weight"], eps)
            q_h = _hf_apply_rope(q.reshape(n_heads, head_dim), pos, theta)
            k_h = _hf_apply_rope(k.reshape(n_kv_heads, head_dim), pos, theta)
            v_h = v.reshape(n_kv_heads, head_dim)
            attn_out = tensors[p + "self_attn.o_proj.weight"] @ _ref_gqa_step(q_h, k_caches[l], v_caches[l], k_h, v_h)
            x = x + attn_out

            hf = _ref_rmsnorm(x, tensors[p + "post_attention_layernorm.weight"], eps)
            router_logits = tensors[p + "mlp.gate.weight"] @ hf
            shifted = router_logits - np.max(router_logits)
            probs = np.exp(shifted)
            probs /= np.sum(probs)
            order = np.argsort(-probs, kind="stable")[:top_k]
            weights = probs[order].astype(np.float32, copy=True)
            if norm_topk:
                weights /= np.sum(weights)
            moe_out = np.zeros_like(x, dtype=np.float32)
            for eid, w in zip(order, weights, strict=True):
                e = int(eid)
                if split_experts:
                    w1 = tensors[p + f"mlp.experts.{e}.gate_proj.weight"]
                    w2 = tensors[p + f"mlp.experts.{e}.down_proj.weight"]
                    w3 = tensors[p + f"mlp.experts.{e}.up_proj.weight"]
                else:
                    w1 = tensors[p + "mlp.experts.gate_proj.weight"][e]
                    w2 = tensors[p + "mlp.experts.down_proj.weight"][e]
                    w3 = tensors[p + "mlp.experts.up_proj.weight"][e]
                moe_out += np.float32(w) * (w2 @ (_ref_silu(w1 @ hf) * (w3 @ hf)))
            x = x + moe_out
        x = _ref_rmsnorm(x, tensors["model.norm.weight"], eps)
        wcls = tensors.get("lm_head.weight", tensors["model.embed_tokens.weight"])
        logits = (wcls @ x).astype(np.float32)
    return logits


# ---- 1. Registry & Config Validation Tests ----

def test_olmo_family_registration_and_aliases() -> None:
    assert "olmo" in FAMILIES
    assert "olmo2" in FAMILIES
    assert "olmoe" in FAMILIES
    assert "olmo" in GGUF and GGUF["olmo"][0] == "olmo"
    assert "olmo2" in GGUF and GGUF["olmo2"][0] == "olmo2"
    assert "olmoe" in GGUF and GGUF["olmoe"][0] == "olmoe"

    assert KNOWN_ARCHITECTURES["OlmoForCausalLM"] == "olmo"
    assert KNOWN_ARCHITECTURES["Olmo2ForCausalLM"] == "olmo2"
    assert KNOWN_ARCHITECTURES["Olmo3ForCausalLM"] == "olmo2"
    assert KNOWN_ARCHITECTURES["OlmoeForCausalLM"] == "olmoe"

    assert resolve_gguf_arch("olmo") == "olmo"
    assert resolve_gguf_arch("olmo1") == "olmo"
    assert resolve_gguf_arch("olmo2") == "olmo2"
    assert resolve_gguf_arch("olmo-2") == "olmo2"
    assert resolve_gguf_arch("olmo3") == "olmo2"
    assert resolve_gguf_arch("olmo-3") == "olmo2"
    assert resolve_gguf_arch("olmoe") == "olmoe"
    assert resolve_gguf_arch("olmoe-1b-7b") == "olmoe"

    assert family_of({"model_type": "olmo"}).arch == "olmo"
    assert family_of({"model_type": "olmo2"}).arch == "olmo2"
    assert family_of({"model_type": "olmoe"}).arch == "olmoe"


def test_olmo_config_defaults_and_validation() -> None:
    olmo2_norm = normalize({
        "model_type": "olmo2",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "vocab_size": 64,
        "max_position_embeddings": 32,
    })
    assert olmo2_norm["rms_norm_eps"] == pytest.approx(1e-6)
    check_config(olmo2_norm)

    olmoe_norm = normalize({
        "model_type": "olmoe",
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "vocab_size": 64,
        "max_position_embeddings": 32,
    })
    assert olmoe_norm["num_experts"] == 64
    assert olmoe_norm["num_experts_per_tok"] == 8
    assert olmoe_norm["norm_topk_prob"] is False
    check_config(olmoe_norm)

    for bad_clip in (0.0, -1.0, True, float("nan"), float("inf"), "8.0"):
        bad_cfg = {
            "model_type": "olmo",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 64,
            "max_position_embeddings": 32,
            "clip_qkv": bad_clip,
        }
        with pytest.raises(ValueError, match="clip_qkv"):
            check_config(normalize(bad_cfg))

    with pytest.raises(ValueError, match="silu"):
        check_config(normalize({
            "model_type": "olmo2",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 64,
            "max_position_embeddings": 32,
            "hidden_act": "gelu",
        }))


# ---- 2. OLMo 1 (non-parametric LayerNorm + optional clip_qkv) ----

def _make_olmo_weights(
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 48,
    scale: float = 0.25,
    seed: int = 30641,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, dim)) * scale).astype(np.float32),
        "lm_head.weight": (rng.standard_normal((vocab_size, dim)) * scale).astype(np.float32),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = (rng.standard_normal((dim, dim)) * scale).astype(np.float32)
        tensors[p + "self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * scale).astype(np.float32)
        tensors[p + "self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * scale).astype(np.float32)
        tensors[p + "self_attn.o_proj.weight"] = (rng.standard_normal((dim, dim)) * scale).astype(np.float32)
        tensors[p + "mlp.gate_proj.weight"] = (rng.standard_normal((hidden_dim, dim)) * scale).astype(np.float32)
        tensors[p + "mlp.up_proj.weight"] = (rng.standard_normal((hidden_dim, dim)) * scale).astype(np.float32)
        tensors[p + "mlp.down_proj.weight"] = (rng.standard_normal((dim, hidden_dim)) * scale).astype(np.float32)
    return tensors


@pytest.mark.parametrize("clip_qkv", [None, 0.5])
def test_olmo_safetensors_and_gguf_forward_match_reference(clip_qkv: float | None) -> None:
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 32, 64, 2, 4, 2, 48, 32
    tensors = _make_olmo_weights(
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
        scale=0.6,
    )
    config: dict[str, Any] = {
        "model_type": "olmo",
        "architectures": ["OlmoForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if clip_qkv is not None:
        config["clip_qkv"] = clip_qkv

    # Safetensors conversion & forward
    conv_st = _convert_safetensors(tensors, config, max_seq_len=seq_len)
    assert conv_st.options["arch"] == "olmo"
    if clip_qkv is not None:
        assert conv_st.options["clip_qkv"] == pytest.approx(clip_qkv)
    else:
        assert "clip_qkv" not in conv_st.options

    model_st = _load_model(conv_st)
    tokens = [1, 5, 12]
    logits_st = None
    for pos, tok in enumerate(tokens):
        logits_st = model_st.forward(tok, pos)
    assert logits_st is not None and np.all(np.isfinite(logits_st))

    expected = _ref_olmo_forward(tensors, config, tokens)
    np.testing.assert_allclose(logits_st, expected, rtol=1e-4, atol=1e-4)

    # GGUF conversion & forward (same weights -> identical logits)
    meta: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "olmo"),
        ("olmo.block_count", 4, n_layers),
        ("olmo.context_length", 4, seq_len),
        ("olmo.embedding_length", 4, dim),
        ("olmo.feed_forward_length", 4, hidden_dim),
        ("olmo.attention.head_count", 4, n_heads),
        ("olmo.attention.head_count_kv", 4, n_kv_heads),
        ("olmo.rope.freq_base", 6, 10000.0),
    ]
    if clip_qkv is not None:
        meta.append(("olmo.attention.clamp_kqv", 6, clip_qkv))

    gguf_tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", tensors["model.embed_tokens.weight"]),
        ("output.weight", tensors["lm_head.weight"]),
    ]
    for l in range(n_layers):
        p = f"model.layers.{l}."
        gp = f"blk.{l}."
        gguf_tensors.extend([
            (gp + "attn_q.weight", tensors[p + "self_attn.q_proj.weight"]),
            (gp + "attn_k.weight", tensors[p + "self_attn.k_proj.weight"]),
            (gp + "attn_v.weight", tensors[p + "self_attn.v_proj.weight"]),
            (gp + "attn_output.weight", tensors[p + "self_attn.o_proj.weight"]),
            (gp + "ffn_gate.weight", tensors[p + "mlp.gate_proj.weight"]),
            (gp + "ffn_up.weight", tensors[p + "mlp.up_proj.weight"]),
            (gp + "ffn_down.weight", tensors[p + "mlp.down_proj.weight"]),
        ])
    gguf_bytes = _build_gguf(meta, gguf_tensors, vocab_size)
    metadata, g_tensors, base = gguf_read(gguf_bytes)
    _, own_cfg = gguf_model(metadata, g_tensors, base)
    gguf_agrees(own_cfg, config)

    conv_gguf = _convert_gguf(gguf_bytes, max_seq_len=seq_len)
    model_gguf = _load_model(conv_gguf)
    logits_gguf = None
    for pos, tok in enumerate(tokens):
        logits_gguf = model_gguf.forward(tok, pos)
    assert logits_gguf is not None
    np.testing.assert_allclose(logits_gguf, logits_st, rtol=1e-5, atol=1e-5)


def test_olmo_clip_qkv_changes_logits_and_gguf_mismatch_refused() -> None:
    tensors = _make_olmo_weights(scale=1.2, seed=99)
    base_cfg: dict[str, Any] = {
        "model_type": "olmo",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 48,
        "max_position_embeddings": 32,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    m_unclipped = _load_model(_convert_safetensors(tensors, base_cfg))
    m_clipped = _load_model(_convert_safetensors(tensors, {**base_cfg, "clip_qkv": 0.25}))
    out_u = m_unclipped.forward(1, 0)
    out_c = m_clipped.forward(1, 0)
    assert not np.allclose(out_u, out_c, atol=1e-3)

    # GGUF agreement catches clip_qkv mismatch
    with pytest.raises(ValueError, match="QKV clip threshold"):
        gguf_agrees({**base_cfg, "clip_qkv": 8.0}, {**base_cfg, "clip_qkv": 4.0})


# ---- 3. OLMo 2 / OLMo 3 (Post-Norm RMSNorm + Full-Width QK-Norm) ----

def _make_olmo2_weights(
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 48,
    seed: int = 30642,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32),
        "model.norm.weight": (1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float32),
        "lm_head.weight": (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "self_attn.q_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.o_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.2).astype(np.float32)
        # Non-uniform full-width QK-Norm weights verify exact permutation alignment!
        tensors[p + "self_attn.q_norm.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.25).astype(np.float32)
        tensors[p + "self_attn.k_norm.weight"] = (1.0 + rng.standard_normal((kv_dim,)) * 0.25).astype(np.float32)
        tensors[p + "post_attention_layernorm.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.15).astype(np.float32)
        tensors[p + "mlp.gate_proj.weight"] = (rng.standard_normal((hidden_dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "mlp.up_proj.weight"] = (rng.standard_normal((hidden_dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "mlp.down_proj.weight"] = (rng.standard_normal((dim, hidden_dim)) * 0.2).astype(np.float32)
        tensors[p + "post_feedforward_layernorm.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.15).astype(np.float32)
    return tensors


def test_olmo2_safetensors_and_gguf_forward_match_reference() -> None:
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 32, 64, 2, 4, 2, 48, 32
    tensors = _make_olmo2_weights(
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
    )
    config: dict[str, Any] = {
        "model_type": "olmo2",
        "architectures": ["Olmo2ForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "rope_theta": 500000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    conv_st = _convert_safetensors(tensors, config, max_seq_len=seq_len)
    assert conv_st.options["arch"] == "olmo2"
    assert conv_st.options["rms_norm_eps"] == pytest.approx(1e-6)

    model_st = _load_model(conv_st)
    assert model_st.rms_att_weight is None
    assert model_st.rms_ffn_weight is None
    assert model_st.rms_att_post_weight is not None
    assert model_st.rms_ffn_post_weight is not None
    assert model_st.q_norm.shape == (n_layers, dim)
    assert model_st.k_norm.shape == (n_layers, n_kv_heads * (dim // n_heads))

    tokens = [1, 7, 19, 3]
    logits_st = None
    for pos, tok in enumerate(tokens):
        logits_st = model_st.forward(tok, pos)
    assert logits_st is not None and np.all(np.isfinite(logits_st))

    expected = _ref_olmo2_forward(tensors, config, tokens)
    np.testing.assert_allclose(logits_st, expected, rtol=1e-4, atol=1e-4)

    # GGUF conversion & forward
    meta: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "olmo2"),
        ("olmo2.block_count", 4, n_layers),
        ("olmo2.context_length", 4, seq_len),
        ("olmo2.embedding_length", 4, dim),
        ("olmo2.feed_forward_length", 4, hidden_dim),
        ("olmo2.attention.head_count", 4, n_heads),
        ("olmo2.attention.head_count_kv", 4, n_kv_heads),
        ("olmo2.attention.layer_norm_rms_epsilon", 6, 1e-6),
        ("olmo2.rope.freq_base", 6, 500000.0),
    ]
    gguf_tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", tensors["model.embed_tokens.weight"]),
        ("output_norm.weight", tensors["model.norm.weight"]),
        ("output.weight", tensors["lm_head.weight"]),
    ]
    for l in range(n_layers):
        p = f"model.layers.{l}."
        gp = f"blk.{l}."
        gguf_tensors.extend([
            (gp + "attn_q.weight", tensors[p + "self_attn.q_proj.weight"]),
            (gp + "attn_k.weight", tensors[p + "self_attn.k_proj.weight"]),
            (gp + "attn_v.weight", tensors[p + "self_attn.v_proj.weight"]),
            (gp + "attn_output.weight", tensors[p + "self_attn.o_proj.weight"]),
            (gp + "attn_q_norm.weight", tensors[p + "self_attn.q_norm.weight"]),
            (gp + "attn_k_norm.weight", tensors[p + "self_attn.k_norm.weight"]),
            (gp + "post_attention_norm.weight", tensors[p + "post_attention_layernorm.weight"]),
            (gp + "ffn_gate.weight", tensors[p + "mlp.gate_proj.weight"]),
            (gp + "ffn_up.weight", tensors[p + "mlp.up_proj.weight"]),
            (gp + "ffn_down.weight", tensors[p + "mlp.down_proj.weight"]),
            (gp + "post_ffw_norm.weight", tensors[p + "post_feedforward_layernorm.weight"]),
        ])
    gguf_bytes = _build_gguf(meta, gguf_tensors, vocab_size)
    metadata, g_tensors, base = gguf_read(gguf_bytes)
    _, own_cfg = gguf_model(metadata, g_tensors, base)
    gguf_agrees(own_cfg, config)

    conv_gguf = _convert_gguf(gguf_bytes, max_seq_len=seq_len)
    model_gguf = _load_model(conv_gguf)
    logits_gguf = None
    for pos, tok in enumerate(tokens):
        logits_gguf = model_gguf.forward(tok, pos)
    assert logits_gguf is not None
    np.testing.assert_allclose(logits_gguf, logits_st, rtol=1e-5, atol=1e-5)


# ---- 4. OLMoE (64-expert Top-8 Sparse MoE + Full-Width QK-Norm) ----

def _make_olmoe_weights(
    *,
    dim: int = 32,
    expert_dim: int = 16,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    n_experts: int = 8,
    vocab_size: int = 48,
    split_experts: bool = True,
    seed: int = 30643,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32),
        "model.norm.weight": (1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float32),
        "lm_head.weight": (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float32)
        tensors[p + "post_attention_layernorm.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float32)
        tensors[p + "self_attn.q_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.o_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.q_norm.weight"] = (1.0 + rng.standard_normal((dim,)) * 0.2).astype(np.float32)
        tensors[p + "self_attn.k_norm.weight"] = (1.0 + rng.standard_normal((kv_dim,)) * 0.2).astype(np.float32)
        tensors[p + "mlp.gate.weight"] = (rng.standard_normal((n_experts, dim)) * 0.3).astype(np.float32)
        w1 = (rng.standard_normal((n_experts, expert_dim, dim)) * 0.15).astype(np.float32)
        w2 = (rng.standard_normal((n_experts, dim, expert_dim)) * 0.15).astype(np.float32)
        w3 = (rng.standard_normal((n_experts, expert_dim, dim)) * 0.15).astype(np.float32)
        if split_experts:
            for e in range(n_experts):
                ep = p + f"mlp.experts.{e}."
                tensors[ep + "gate_proj.weight"] = w1[e]
                tensors[ep + "down_proj.weight"] = w2[e]
                tensors[ep + "up_proj.weight"] = w3[e]
        else:
            ep = p + "mlp.experts."
            tensors[ep + "gate_proj.weight"] = w1
            tensors[ep + "down_proj.weight"] = w2
            tensors[ep + "up_proj.weight"] = w3
    return tensors


@pytest.mark.parametrize("split_experts,norm_topk", [(True, False), (False, True)])
def test_olmoe_safetensors_forward_match_reference(split_experts: bool, norm_topk: bool) -> None:
    dim, expert_dim, n_layers, n_heads, n_kv_heads, n_experts, top_k, vocab_size, seq_len = (
        32, 16, 2, 4, 2, 8, 3, 48, 32
    )
    tensors = _make_olmoe_weights(
        dim=dim,
        expert_dim=expert_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_experts=n_experts,
        vocab_size=vocab_size,
        split_experts=split_experts,
    )
    config: dict[str, Any] = {
        "model_type": "olmoe",
        "architectures": ["OlmoeForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": expert_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": norm_topk,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    conv = _convert_safetensors(tensors, config, max_seq_len=seq_len)
    assert conv.options["arch"] == "olmoe"
    assert conv.options["moe"]["experts"] == n_experts
    assert conv.options["moe"]["top_k"] == top_k
    assert conv.options["moe"]["norm_topk"] is norm_topk

    model = _load_model(conv)
    tokens = [1, 4, 11]
    logits = None
    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
    assert logits is not None and np.all(np.isfinite(logits))

    expected = _ref_olmoe_forward(tensors, config, tokens, split_experts=split_experts)
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)


def test_olmoe_64_expert_top8_gguf_and_safetensors_match() -> None:
    """Verify full OLMoE 64-expert Top-8 configuration across both safetensors and GGUF."""
    dim, expert_dim, n_layers, n_heads, n_kv_heads, n_experts, top_k, vocab_size, seq_len = (
        16, 8, 1, 4, 4, 64, 8, 32, 16
    )
    tensors = _make_olmoe_weights(
        dim=dim,
        expert_dim=expert_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_experts=n_experts,
        vocab_size=vocab_size,
        split_experts=False,
        seed=30644,
    )
    config: dict[str, Any] = {
        "model_type": "olmoe",
        "architectures": ["OlmoeForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": expert_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "num_experts": n_experts,
        "num_experts_per_tok": top_k,
        "norm_topk_prob": False,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    conv_st = _convert_safetensors(tensors, config, max_seq_len=seq_len)
    model_st = _load_model(conv_st)
    tokens = [1, 9]
    logits_st = None
    for pos, tok in enumerate(tokens):
        logits_st = model_st.forward(tok, pos)
    assert logits_st is not None and np.all(np.isfinite(logits_st))

    expected = _ref_olmoe_forward(tensors, config, tokens, split_experts=False)
    np.testing.assert_allclose(logits_st, expected, rtol=1e-4, atol=1e-4)

    # GGUF with general.architecture == "olmoe" (64 experts, top-8)
    meta: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "olmoe"),
        ("olmoe.block_count", 4, n_layers),
        ("olmoe.context_length", 4, seq_len),
        ("olmoe.embedding_length", 4, dim),
        ("olmoe.feed_forward_length", 4, expert_dim),
        ("olmoe.expert_feed_forward_length", 4, expert_dim),
        ("olmoe.expert_count", 4, n_experts),
        ("olmoe.expert_used_count", 4, top_k),
        ("olmoe.attention.head_count", 4, n_heads),
        ("olmoe.attention.head_count_kv", 4, n_kv_heads),
        ("olmoe.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("olmoe.rope.freq_base", 6, 10000.0),
    ]
    gguf_tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", tensors["model.embed_tokens.weight"]),
        ("output_norm.weight", tensors["model.norm.weight"]),
        ("output.weight", tensors["lm_head.weight"]),
        ("blk.0.attn_norm.weight", tensors["model.layers.0.input_layernorm.weight"]),
        ("blk.0.ffn_norm.weight", tensors["model.layers.0.post_attention_layernorm.weight"]),
        ("blk.0.attn_q.weight", tensors["model.layers.0.self_attn.q_proj.weight"]),
        ("blk.0.attn_k.weight", tensors["model.layers.0.self_attn.k_proj.weight"]),
        ("blk.0.attn_v.weight", tensors["model.layers.0.self_attn.v_proj.weight"]),
        ("blk.0.attn_output.weight", tensors["model.layers.0.self_attn.o_proj.weight"]),
        ("blk.0.attn_q_norm.weight", tensors["model.layers.0.self_attn.q_norm.weight"]),
        ("blk.0.attn_k_norm.weight", tensors["model.layers.0.self_attn.k_norm.weight"]),
        ("blk.0.ffn_gate_inp.weight", tensors["model.layers.0.mlp.gate.weight"]),
        ("blk.0.ffn_gate_exps.weight", tensors["model.layers.0.mlp.experts.gate_proj.weight"]),
        ("blk.0.ffn_up_exps.weight", tensors["model.layers.0.mlp.experts.up_proj.weight"]),
        ("blk.0.ffn_down_exps.weight", tensors["model.layers.0.mlp.experts.down_proj.weight"]),
    ]
    gguf_bytes = _build_gguf(meta, gguf_tensors, vocab_size)
    metadata, g_tensors, base = gguf_read(gguf_bytes)
    _, own_cfg = gguf_model(metadata, g_tensors, base)
    gguf_agrees(own_cfg, config)

    conv_gguf = _convert_gguf(gguf_bytes, max_seq_len=seq_len)
    assert conv_gguf.options["arch"] == "olmoe"
    assert conv_gguf.options["moe"]["experts"] == 64
    assert conv_gguf.options["moe"]["top_k"] == 8
    assert conv_gguf.options["moe"]["norm_topk"] is False

    model_gguf = _load_model(conv_gguf)
    logits_gguf = None
    for pos, tok in enumerate(tokens):
        logits_gguf = model_gguf.forward(tok, pos)
    assert logits_gguf is not None
    np.testing.assert_allclose(logits_gguf, logits_st, rtol=1e-5, atol=1e-5)
