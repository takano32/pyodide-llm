"""T3062: Unit tests for GLM-4 / ChatGLM / GLM-4 MoE (`glm4`, `chatglm`, `glm4_moe`) families.

Covers:
- Family registration, layout facts, Hugging Face `architectures`, and GGUF aliases (`glm4` / `glm4moe`)
- Config normalization and validation (partial RoPE, legacy `chatglm` aliases, MoE sigmoid router)
- Synthetic `glm4` safetensors & GGUF conversion + exact numerical forward pass verification
- Synthetic `chatglm` legacy safetensors conversion + forward pass verification
- Synthetic `glm4_moe` safetensors (split & fused, plural & singular shared expert) & GGUF conversion
  + exact numerical forward pass verification (partial RoPE + QKV bias + QK-norm + sigmoid MoE + shared expert)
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
from convert.gguf import gguf_agrees, gguf_model, gguf_read, gguf_weights
from engine.layout import LAYOUTS, PARTLY, SILU, tensor_rows
from engine.model import Llama

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGML_F32 = 0
GGML_Q8_0 = 8


# ---- Synthetic binary helpers (safetensors, tokenizer, GGUF v3)

def _safetensors_bytes(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, Any] = {}
    body = bytearray()
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype=np.float32)
        start = len(body)
        raw = data.tobytes()
        body += raw
        header[name] = {"dtype": "F32", "shape": list(data.shape), "data_offsets": [start, len(body)]}
    header_bytes = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body)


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


def _pack_q8_0(arr: np.ndarray) -> bytes:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    scales = np.max(np.abs(flat), axis=1) / np.float32(127.0)
    scales_f16 = scales.astype(np.float16)
    safe = np.where(scales_f16 == 0, np.float32(1.0), scales_f16.astype(np.float32))
    quants = np.clip(np.round(flat / safe[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    for s, q in zip(scales_f16, quants, strict=True):
        out += s.tobytes() + q.tobytes()
    return bytes(out)


def _assemble_gguf(
    metadata: list[tuple[str, int, Any]],
    tensor_entries: list[tuple[str, tuple[int, ...], int, bytes]],
) -> bytes:
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensor_entries), len(metadata))
    for k, vt, v in metadata:
        header += _gguf_kv(k, vt, v)

    offsets: list[int] = []
    data = bytearray()
    for _, _, _, payload in tensor_entries:
        pad = (-len(data)) % GGUF_ALIGN
        if pad:
            data += b"\x00" * pad
        offsets.append(len(data))
        data += payload

    for (name, shape, ggml_type, _), off in zip(tensor_entries, offsets, strict=True):
        dims_gguf = list(reversed(shape))
        header += _gguf_str(name)
        header += struct.pack("<I", len(dims_gguf))
        for d in dims_gguf:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ggml_type, off)

    head_pad = (-len(header)) % GGUF_ALIGN
    if head_pad:
        header += b"\x00" * head_pad
    return bytes(header) + bytes(data)


# ---- Independent NumPy reference forward pass for GLM-4 & GLM-4 MoE

def _ref_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x64 * x64) + np.float32(eps))
    return (x64 / rms * weight.astype(np.float32)).astype(np.float32)


def _ref_partial_rope_hf(heads: np.ndarray, pos: int, rotary: int, theta: float) -> np.ndarray:
    """Apply Hugging Face `rotate_half` partial RoPE to the first `rotary` dims of each head."""
    n_heads, head_dim = heads.shape
    freqs = 1.0 / (theta ** (np.arange(0, rotary, 2, dtype=np.float64) / rotary))
    angles = pos * freqs
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    out = heads.astype(np.float32, copy=True)
    x1 = out[:, : rotary // 2].copy()
    x2 = out[:, rotary // 2 : rotary].copy()
    out[:, : rotary // 2] = x1 * cos - x2 * sin
    out[:, rotary // 2 : rotary] = x2 * cos + x1 * sin
    return out


def _ref_silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(np.float32)


def _ref_sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(np.float32)


def _ref_glm4_forward(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
    *,
    is_moe: bool = False,
    split_experts: bool = True,
    shared_plural: bool = False,
) -> np.ndarray:
    """Direct reference implementation of GLM-4 / GLM-4 MoE forward pass on HF tensors."""
    dim = config["hidden_size"]
    n_layers = config["num_hidden_layers"]
    n_heads = config["num_attention_heads"]
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    head_dim = config.get("head_dim") or (dim // n_heads)
    rotary = int(head_dim * config.get("partial_rotary_factor", 0.5)) // 2 * 2
    theta = float(config.get("rope_theta", 10000.0))
    eps = float(config.get("rms_norm_eps", 1e-5))
    kv_mul = n_heads // n_kv_heads

    k_cache = np.zeros((n_layers, n_kv_heads, len(tokens), head_dim), dtype=np.float32)
    v_cache = np.zeros((n_layers, n_kv_heads, len(tokens), head_dim), dtype=np.float32)
    logits = np.zeros((config["vocab_size"],), dtype=np.float32)

    for pos, tok in enumerate(tokens):
        x = tensors["model.embed_tokens.weight"][tok].astype(np.float32, copy=True)
        for l in range(n_layers):
            p = f"model.layers.{l}."
            xb = _ref_rmsnorm(x, tensors[p + "input_layernorm.weight"], eps)
            q = tensors[p + "self_attn.q_proj.weight"] @ xb
            k = tensors[p + "self_attn.k_proj.weight"] @ xb
            v = tensors[p + "self_attn.v_proj.weight"] @ xb
            if (p + "self_attn.q_proj.bias") in tensors:
                q = q + tensors[p + "self_attn.q_proj.bias"]
                k = k + tensors[p + "self_attn.k_proj.bias"]
                v = v + tensors[p + "self_attn.v_proj.bias"]
            q_h = q.reshape(n_heads, head_dim)
            k_h = k.reshape(n_kv_heads, head_dim)
            v_h = v.reshape(n_kv_heads, head_dim)
            if (p + "self_attn.q_norm.weight") in tensors:
                qn = tensors[p + "self_attn.q_norm.weight"]
                kn = tensors[p + "self_attn.k_norm.weight"]
                q_h = np.stack([_ref_rmsnorm(q_h[h], qn, eps) for h in range(n_heads)])
                k_h = np.stack([_ref_rmsnorm(k_h[h], kn, eps) for h in range(n_kv_heads)])
            q_h = _ref_partial_rope_hf(q_h, pos, rotary, theta)
            k_h = _ref_partial_rope_hf(k_h, pos, rotary, theta)
            k_cache[l, :, pos] = k_h
            v_cache[l, :, pos] = v_h

            att_out = np.zeros((n_heads, head_dim), dtype=np.float32)
            for h in range(n_heads):
                kv_h = h // kv_mul
                scores = (q_h[h] @ k_cache[l, kv_h, : pos + 1].T) / math.sqrt(head_dim)
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs = probs / np.sum(probs)
                att_out[h] = probs @ v_cache[l, kv_h, : pos + 1]
            o = tensors[p + "self_attn.o_proj.weight"] @ att_out.reshape(-1)
            if (p + "post_self_attn_layernorm.weight") in tensors:
                o = _ref_rmsnorm(o, tensors[p + "post_self_attn_layernorm.weight"], eps)
            x = x + o

            xb = _ref_rmsnorm(x, tensors[p + "post_attention_layernorm.weight"], eps)
            if is_moe:
                router_w = tensors[p + "mlp.gate.weight"]
                logits_e = router_w @ xb
                top_k = config["num_experts_per_tok"]
                router_kind = config.get("scoring_func", config.get("router_type", "sigmoid"))
                if router_kind == "sigmoid":
                    scores = _ref_sigmoid(logits_e)
                else:
                    shifted = logits_e - np.max(logits_e)
                    ex = np.exp(shifted)
                    scores = ex / np.sum(ex)
                order = np.argsort(-scores, kind="stable")[:top_k]
                weights = scores[order].astype(np.float32, copy=True)
                if config.get("norm_topk_prob", True):
                    weights /= np.float32(np.sum(weights))
                scale = float(config.get("routed_scaling_factor", 1.0))
                if scale != 1.0:
                    weights *= np.float32(scale)
                ffn_out = np.zeros_like(x)
                for eid, w in zip(order, weights, strict=True):
                    e = int(eid)
                    if split_experts:
                        ep = p + f"mlp.experts.{e}."
                        w1, w2, w3 = tensors[ep + "gate_proj.weight"], tensors[ep + "down_proj.weight"], tensors[ep + "up_proj.weight"]
                    else:
                        w1 = tensors[p + "mlp.experts.gate_proj.weight"][e]
                        w2 = tensors[p + "mlp.experts.down_proj.weight"][e]
                        w3 = tensors[p + "mlp.experts.up_proj.weight"][e]
                    ffn_out += w * (w2 @ (_ref_silu(w1 @ xb) * (w3 @ xb)))
                shared_attr = "shared_experts" if shared_plural else "shared_expert"
                sp = p + f"mlp.{shared_attr}."
                if (sp + "gate_proj.weight") in tensors:
                    sw1, sw2, sw3 = tensors[sp + "gate_proj.weight"], tensors[sp + "down_proj.weight"], tensors[sp + "up_proj.weight"]
                    ffn_out += sw2 @ (_ref_silu(sw1 @ xb) * (sw3 @ xb))
            else:
                w1 = tensors[p + "mlp.gate_proj.weight"]
                w2 = tensors[p + "mlp.down_proj.weight"]
                w3 = tensors[p + "mlp.up_proj.weight"]
                ffn_out = w2 @ (_ref_silu(w1 @ xb) * (w3 @ xb))
            if (p + "post_mlp_layernorm.weight") in tensors:
                ffn_out = _ref_rmsnorm(ffn_out, tensors[p + "post_mlp_layernorm.weight"], eps)
            x = x + ffn_out

        final_h = _ref_rmsnorm(x, tensors["model.norm.weight"], eps)
        wcls = tensors["model.embed_tokens.weight"] if config.get("tie_word_embeddings") else tensors["lm_head.weight"]
        logits = (wcls @ final_h).astype(np.float32)
    return logits


# ---- Synthetic model builders

def _build_glm4_tensors(
    *,
    dim: int = 64,
    hidden_dim: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 64,
    with_bias: bool = True,
    with_post_norm: bool = True,
    seed: int = 30621,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    rand = lambda shape, s=0.12: (rng.standard_normal(shape) * s).astype(np.float32)
    norm_w = lambda size: (1.0 + rng.standard_normal((size,)) * 0.1).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rand((vocab_size, dim)),
        "model.norm.weight": norm_w(dim),
        "lm_head.weight": rand((vocab_size, dim)),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = norm_w(dim)
        tensors[p + "self_attn.q_proj.weight"] = rand((q_dim, dim))
        tensors[p + "self_attn.k_proj.weight"] = rand((kv_dim, dim))
        tensors[p + "self_attn.v_proj.weight"] = rand((kv_dim, dim))
        tensors[p + "self_attn.o_proj.weight"] = rand((dim, q_dim))
        if with_bias:
            tensors[p + "self_attn.q_proj.bias"] = rand((q_dim,), 0.05)
            tensors[p + "self_attn.k_proj.bias"] = rand((kv_dim,), 0.05)
            tensors[p + "self_attn.v_proj.bias"] = rand((kv_dim,), 0.05)
        if with_post_norm:
            tensors[p + "post_self_attn_layernorm.weight"] = norm_w(dim)
            tensors[p + "post_mlp_layernorm.weight"] = norm_w(dim)
        tensors[p + "post_attention_layernorm.weight"] = norm_w(dim)
        tensors[p + "mlp.gate_proj.weight"] = rand((hidden_dim, dim))
        tensors[p + "mlp.down_proj.weight"] = rand((dim, hidden_dim))
        tensors[p + "mlp.up_proj.weight"] = rand((hidden_dim, dim))
    return tensors


def _build_glm4_moe_tensors(
    *,
    dim: int = 64,
    expert_dim: int = 64,
    shared_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 64,
    n_experts: int = 4,
    split_experts: bool = True,
    shared_plural: bool = True,
    with_bias: bool = True,
    with_qk_norm: bool = True,
    with_post_norm: bool = False,
    seed: int = 30622,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    rand = lambda shape, s=0.12: (rng.standard_normal(shape) * s).astype(np.float32)
    norm_w = lambda size: (1.0 + rng.standard_normal((size,)) * 0.1).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rand((vocab_size, dim)),
        "model.norm.weight": norm_w(dim),
        "lm_head.weight": rand((vocab_size, dim)),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = norm_w(dim)
        tensors[p + "self_attn.q_proj.weight"] = rand((q_dim, dim))
        tensors[p + "self_attn.k_proj.weight"] = rand((kv_dim, dim))
        tensors[p + "self_attn.v_proj.weight"] = rand((kv_dim, dim))
        tensors[p + "self_attn.o_proj.weight"] = rand((dim, q_dim))
        if with_bias:
            tensors[p + "self_attn.q_proj.bias"] = rand((q_dim,), 0.05)
            tensors[p + "self_attn.k_proj.bias"] = rand((kv_dim,), 0.05)
            tensors[p + "self_attn.v_proj.bias"] = rand((kv_dim,), 0.05)
        if with_qk_norm:
            tensors[p + "self_attn.q_norm.weight"] = norm_w(head_dim)
            tensors[p + "self_attn.k_norm.weight"] = norm_w(head_dim)
        if with_post_norm:
            tensors[p + "post_self_attn_layernorm.weight"] = norm_w(dim)
            tensors[p + "post_mlp_layernorm.weight"] = norm_w(dim)
        tensors[p + "post_attention_layernorm.weight"] = norm_w(dim)
        tensors[p + "mlp.gate.weight"] = rand((n_experts, dim), 0.25)
        if split_experts:
            for e in range(n_experts):
                ep = p + f"mlp.experts.{e}."
                tensors[ep + "gate_proj.weight"] = rand((expert_dim, dim))
                tensors[ep + "down_proj.weight"] = rand((dim, expert_dim))
                tensors[ep + "up_proj.weight"] = rand((expert_dim, dim))
        else:
            ep = p + "mlp.experts."
            tensors[ep + "gate_proj.weight"] = rand((n_experts, expert_dim, dim))
            tensors[ep + "down_proj.weight"] = rand((n_experts, dim, expert_dim))
            tensors[ep + "up_proj.weight"] = rand((n_experts, expert_dim, dim))
        if shared_dim > 0:
            shared_attr = "shared_experts" if shared_plural else "shared_expert"
            sp = p + f"mlp.{shared_attr}."
            tensors[sp + "gate_proj.weight"] = rand((shared_dim, dim))
            tensors[sp + "down_proj.weight"] = rand((dim, shared_dim))
            tensors[sp + "up_proj.weight"] = rand((shared_dim, dim))
    return tensors


# ---- 1. Registration, layout, and alias tests

def test_glm4_family_registration_and_aliases() -> None:
    assert "glm4" in FAMILIES
    assert "chatglm" in FAMILIES
    assert "glm4_moe" in FAMILIES

    assert FAMILIES["glm4"].title == "GLM-4"
    assert FAMILIES["glm4"].arch == "glm4"
    assert FAMILIES["glm4"].gguf == "glm4"
    assert FAMILIES["glm4"].partly is True

    assert FAMILIES["chatglm"].renamed is True
    assert FAMILIES["chatglm"].arch == "glm4"
    assert FAMILIES["chatglm"].gguf is None

    assert FAMILIES["glm4_moe"].title == "GLM-4 MoE"
    assert FAMILIES["glm4_moe"].arch == "glm4_moe"
    assert FAMILIES["glm4_moe"].gguf == "glm4moe"
    assert FAMILIES["glm4_moe"].partly is True

    assert GGUF["glm4"] == ("glm4", FAMILIES["glm4"])
    assert GGUF["glm4moe"] == ("glm4_moe", FAMILIES["glm4_moe"])

    assert KNOWN_ARCHITECTURES["Glm4ForCausalLM"] == "glm4"
    assert KNOWN_ARCHITECTURES["ChatGLMModel"] == "chatglm"
    assert KNOWN_ARCHITECTURES["ChatGLMForConditionalGeneration"] == "chatglm"
    assert KNOWN_ARCHITECTURES["Glm4MoeForCausalLM"] == "glm4_moe"

    assert resolve_gguf_arch("glm4") == "glm4"
    assert resolve_gguf_arch("chatglm") == "glm4"
    assert resolve_gguf_arch("glm-4") == "glm4"
    assert resolve_gguf_arch("glm4moe") == "glm4moe"
    assert resolve_gguf_arch("glm4_moe") == "glm4moe"
    assert resolve_gguf_arch("glm-4-moe") == "glm4moe"
    assert resolve_gguf_arch("glm4.5") == "glm4moe"

    assert family_of({"model_type": "glm4"}) is FAMILIES["glm4"]
    assert family_of({"model_type": "chatglm"}) is FAMILIES["chatglm"]
    assert family_of({"model_type": "glm4_moe"}) is FAMILIES["glm4_moe"]

    layout = LAYOUTS["glm4"]
    assert layout.rope == PARTLY
    assert layout.activation == SILU
    assert layout.gated_ffn is True
    assert layout.layer_norm is False

    # Layout rows with and without post_norm
    rows_post = {r.name for r in tensor_rows((64, 128, 2, 4, 2, -64, 32), {"arch": "glm4", "bias": True, "post_norm": True})}
    assert {"bq", "bk", "bv", "rms_att_post_weight", "rms_ffn_post_weight"} <= rows_post
    rows_plain = {r.name for r in tensor_rows((64, 128, 2, 4, 2, -64, 32), {"arch": "glm4"})}
    assert not ({"bq", "rms_att_post_weight", "rms_ffn_post_weight"} & rows_plain)


# ---- 2. Config normalization & validation tests

def test_glm4_config_normalization_and_validation() -> None:
    cfg = normalize({
        "model_type": "glm4",
        "architectures": ["Glm4ForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 32,
        "attention_bias": True,
    })
    assert cfg["rotary_pct"] == pytest.approx(0.5)
    assert cfg["rms_norm_eps"] == pytest.approx(1e-5)
    check_config(cfg)

    # Idempotence
    assert normalize(cfg) == cfg

    # Invalid partial_rotary_factor refused
    with pytest.raises(ValueError, match="partial_rotary_factor"):
        check_config(normalize({**cfg, "rotary_pct": 1.5}))
    with pytest.raises(ValueError, match="partial_rotary_factor"):
        check_config(normalize({**cfg, "rotary_pct": 0.0}))

    # Non-SiLU activation refused
    with pytest.raises(ValueError, match="silu"):
        check_config(normalize({**cfg, "hidden_act": "gelu"}))


def test_chatglm_legacy_config_alias_normalization() -> None:
    legacy = {
        "model_type": "chatglm",
        "architectures": ["ChatGLMForConditionalGeneration"],
        "hidden_size": 64,
        "ffn_hidden_size": 128,
        "num_layers": 2,
        "num_attention_heads": 4,
        "multi_query_group_num": 2,
        "kv_channels": 16,
        "padded_vocab_size": 64,
        "seq_length": 32,
        "layernorm_epsilon": 1e-5,
        "add_qkv_bias": True,
        "rope_ratio": 50.0,
    }
    # Raw unnormalized chatglm is refused because renamed=True
    with pytest.raises(ValueError, match="chatglm"):
        check_config(legacy)

    norm = normalize(legacy)
    assert norm["model_type"] == "glm4"
    assert norm["num_hidden_layers"] == 2
    assert norm["intermediate_size"] == 128
    assert norm["num_key_value_heads"] == 2
    assert norm["vocab_size"] == 64
    assert norm["max_position_embeddings"] == 32
    assert norm["head_dim"] == 16
    assert norm["attention_bias"] is True
    assert norm["rope_theta"] == pytest.approx(500000.0)
    assert norm["rotary_pct"] == pytest.approx(0.5)
    check_config(norm)


def test_glm4_moe_config_normalization_and_validation() -> None:
    cfg = normalize({
        "model_type": "glm4_moe",
        "architectures": ["Glm4MoeForCausalLM"],
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "max_position_embeddings": 32,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "routed_scaling_factor": 1.5,
        "scoring_func": "sigmoid",
        "partial_rotary_factor": 0.5,
    })
    check_config(cfg)
    assert cfg["num_experts"] == 4
    assert cfg["num_shared_experts"] == 1
    assert cfg["shared_expert_intermediate_size"] == 64
    assert cfg["intermediate_size"] == 64
    moe = FAMILIES["glm4_moe"].form["moe"](cfg)
    assert moe["router"] == "sigmoid"
    assert moe["routed_scaling_factor"] == pytest.approx(1.5)
    assert moe["shared"] == 1
    assert moe["shared_dim"] == 64

    with pytest.raises(ValueError, match="router"):
        check_config(normalize({**cfg, "router_type": "tanh"}))
    with pytest.raises(ValueError, match="routed_scaling_factor"):
        check_config(normalize({**cfg, "routed_scaling_factor": 0.0}))


# ---- 3. Dense GLM-4 safetensors conversion + exact forward pass verification

@pytest.mark.parametrize("with_bias,with_post_norm", [(True, True), (False, False)])
def test_glm4_safetensors_conversion_and_exact_forward(with_bias: bool, with_post_norm: bool) -> None:
    vocab_size = 64
    tensors = _build_glm4_tensors(
        vocab_size=vocab_size,
        with_bias=with_bias,
        with_post_norm=with_post_norm,
    )
    raw = _safetensors_bytes(tensors)
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_text = raw[8 : 8 + header_len].decode("utf-8")
    base = 8 + header_len

    config = {
        "model_type": "glm4",
        "architectures": ["Glm4ForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": vocab_size,
        "max_position_embeddings": 32,
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "attention_bias": with_bias,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    conv = Conversion(
        header_text,
        base,
        json.dumps(config),
        _tiny_bytebpe_tokenizer(vocab_size),
        "tokenizer.json",
        dtype="float32",
        max_seq_len=16,
    )
    conv.feed(raw)
    conv.finish()

    assert conv.options["arch"] == "glm4"
    assert conv.options["rotary"] == 8
    assert conv.options.get("bias", False) is with_bias
    assert conv.options.get("post_norm", False) is with_post_norm

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    tokens = [1, 5, 12]
    logits = None
    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
    assert logits is not None
    assert logits.shape == (vocab_size,)
    assert np.all(np.isfinite(logits))

    expected = _ref_glm4_forward(tensors, config, tokens, is_moe=False)
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)


def test_chatglm_legacy_safetensors_conversion_and_forward() -> None:
    vocab_size = 64
    tensors = _build_glm4_tensors(vocab_size=vocab_size, with_bias=True, with_post_norm=True, seed=30623)
    raw = _safetensors_bytes(tensors)
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_text = raw[8 : 8 + header_len].decode("utf-8")
    base = 8 + header_len

    legacy_config = {
        "model_type": "chatglm",
        "hidden_size": 64,
        "ffn_hidden_size": 128,
        "num_layers": 2,
        "num_attention_heads": 4,
        "multi_query_group_num": 2,
        "kv_channels": 16,
        "padded_vocab_size": vocab_size,
        "seq_length": 32,
        "layernorm_epsilon": 1e-5,
        "add_qkv_bias": True,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    conv = Conversion(
        header_text,
        base,
        json.dumps(legacy_config),
        _tiny_bytebpe_tokenizer(vocab_size),
        "tokenizer.json",
        dtype="float32",
        max_seq_len=16,
    )
    conv.feed(raw)
    conv.finish()
    assert conv.options["arch"] == "glm4"
    assert conv.options["rotary"] == 8
    assert conv.options["bias"] is True
    assert conv.options["post_norm"] is True

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    logits = model.forward(1, 0)
    assert logits.shape == (vocab_size,)
    assert np.all(np.isfinite(logits))


# ---- 4. Dense GLM-4 GGUF (`general.architecture = "glm4"`) conversion + forward pass

def _build_glm4_gguf(
    *,
    dim: int = 64,
    hidden_dim: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 64,
    seq_len: int = 32,
    rotary_dim_val: int = 8,
    seed: int = 30624,
) -> tuple[bytes, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    rand = lambda shape, s=0.12: (rng.standard_normal(shape) * s).astype(np.float32)

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "glm4"),
        ("glm4.block_count", 4, n_layers),
        ("glm4.context_length", 4, seq_len),
        ("glm4.embedding_length", 4, dim),
        ("glm4.feed_forward_length", 4, hidden_dim),
        ("glm4.attention.head_count", 4, n_heads),
        ("glm4.attention.head_count_kv", 4, n_kv_heads),
        ("glm4.attention.key_length", 4, head_dim),
        ("glm4.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("glm4.rope.freq_base", 6, 10000.0),
        ("glm4.rope.dimension_count", 4, rotary_dim_val),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "gpt-2"),
        ("tokenizer.ggml.tokens", 9, (8, [f"w{i}" for i in range(vocab_size - 1)] + ["w0w1"])),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, ["w0 w1"])),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
    ]

    entries: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add(name: str, arr: np.ndarray, gtype: int = GGML_F32) -> None:
        payload = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if gtype == GGML_F32 else _pack_q8_0(arr)
        entries.append((name, tuple(arr.shape), gtype, payload))

    add("token_embd.weight", rand((vocab_size, dim)), GGML_Q8_0)
    add("output_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
    add("output.weight", rand((vocab_size, dim)), GGML_Q8_0)

    for l in range(n_layers):
        p = f"blk.{l}."
        add(p + "attn_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "post_attention_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "ffn_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "post_ffw_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "attn_q.weight", rand((q_dim, dim)), GGML_Q8_0)
        add(p + "attn_q.bias", rand((q_dim,), 0.05), GGML_F32)
        add(p + "attn_k.weight", rand((kv_dim, dim)), GGML_Q8_0)
        add(p + "attn_k.bias", rand((kv_dim,), 0.05), GGML_F32)
        add(p + "attn_v.weight", rand((kv_dim, dim)), GGML_Q8_0)
        add(p + "attn_v.bias", rand((kv_dim,), 0.05), GGML_F32)
        add(p + "attn_output.weight", rand((dim, q_dim)), GGML_Q8_0)
        add(p + "ffn_gate.weight", rand((hidden_dim, dim)), GGML_Q8_0)
        add(p + "ffn_up.weight", rand((hidden_dim, dim)), GGML_Q8_0)
        add(p + "ffn_down.weight", rand((dim, hidden_dim)), GGML_Q8_0)

    hf_config = {
        "model_type": "glm4",
        "architectures": ["Glm4ForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "partial_rotary_factor": rotary_dim_val / head_dim,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "attention_bias": True,
        "tie_word_embeddings": False,
    }
    return _assemble_gguf(metadata, entries), hf_config


def test_glm4_gguf_conversion_and_forward() -> None:
    raw, hf_config = _build_glm4_gguf()
    metadata, tensors, base = gguf_read(raw)
    header, own_config = gguf_model(metadata, tensors, base)

    assert own_config["model_type"] == "glm4"
    assert own_config["rotary_pct"] == pytest.approx(0.5)
    assert own_config["attention_bias"] is True

    # gguf_agrees succeeds on matching config and fails on mismatched partial_rotary_factor
    gguf_agrees(own_config, hf_config)
    with pytest.raises(ValueError, match="rotary width"):
        gguf_agrees(own_config, {**hf_config, "partial_rotary_factor": 1.0})

    gguf_header, gguf_base = gguf_weights(raw, json.dumps(hf_config))
    conv = Conversion(
        gguf_header,
        gguf_base,
        json.dumps(own_config),
        _tiny_bytebpe_tokenizer(hf_config["vocab_size"]),
        "tokenizer.json",
        dtype="int8",
        max_seq_len=16,
    )
    conv.feed(raw)
    conv.finish()

    assert conv.options["arch"] == "glm4"
    assert conv.options["rotary"] == 8
    assert conv.options["bias"] is True
    assert conv.options["post_norm"] is True

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    logits0 = model.forward(1, 0)
    logits1 = model.forward(3, 1)
    assert logits0.shape == (hf_config["vocab_size"],)
    assert np.all(np.isfinite(logits0))
    assert np.all(np.isfinite(logits1))


# ---- 5. GLM-4 MoE safetensors conversion + exact forward pass verification

@pytest.mark.parametrize(
    "split_experts,shared_plural,with_post_norm",
    [(True, True, False), (False, False, True)],
)
def test_glm4_moe_safetensors_conversion_and_exact_forward(
    split_experts: bool,
    shared_plural: bool,
    with_post_norm: bool,
) -> None:
    vocab_size = 64
    tensors = _build_glm4_moe_tensors(
        vocab_size=vocab_size,
        split_experts=split_experts,
        shared_plural=shared_plural,
        with_bias=True,
        with_qk_norm=True,
        with_post_norm=with_post_norm,
    )
    raw = _safetensors_bytes(tensors)
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_text = raw[8 : 8 + header_len].decode("utf-8")
    base = 8 + header_len

    config = {
        "model_type": "glm4_moe",
        "architectures": ["Glm4MoeForCausalLM"],
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": vocab_size,
        "max_position_embeddings": 32,
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "attention_bias": True,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    conv = Conversion(
        header_text,
        base,
        json.dumps(config),
        _tiny_bytebpe_tokenizer(vocab_size),
        "tokenizer.json",
        dtype="float32",
        max_seq_len=16,
    )
    conv.feed(raw)
    conv.finish()

    assert conv.options["arch"] == "glm4_moe"
    assert conv.options["rotary"] == 8
    assert conv.options["bias"] is True
    assert conv.options["qk_norm"] is True
    assert conv.options.get("post_norm", False) is with_post_norm
    assert conv.options["moe"]["experts"] == 4
    assert conv.options["moe"]["top_k"] == 2
    assert conv.options["moe"]["shared"] == 1
    assert conv.options["moe"]["router"] == "sigmoid"
    assert conv.options["moe"]["routed_scaling_factor"] == pytest.approx(1.5)

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    tokens = [1, 7, 19]
    logits = None
    for pos, tok in enumerate(tokens):
        logits = model.forward(tok, pos)
    assert logits is not None
    assert logits.shape == (vocab_size,)
    assert np.all(np.isfinite(logits))

    expected = _ref_glm4_forward(
        tensors,
        config,
        tokens,
        is_moe=True,
        split_experts=split_experts,
        shared_plural=shared_plural,
    )
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)

    # Confirm sigmoid routing actually differs from softmax routing on the same weights
    expected_softmax = _ref_glm4_forward(
        tensors,
        {**config, "scoring_func": "softmax"},
        tokens,
        is_moe=True,
        split_experts=split_experts,
        shared_plural=shared_plural,
    )
    assert not np.allclose(logits, expected_softmax, atol=1e-4)


# ---- 6. GLM-4 MoE GGUF (`general.architecture = "glm4moe"`) conversion + forward pass

def _build_glm4_moe_gguf(
    *,
    dim: int = 64,
    expert_dim: int = 64,
    shared_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 64,
    seq_len: int = 32,
    n_experts: int = 4,
    top_k: int = 2,
    rotary_dim_val: int = 8,
    seed: int = 30625,
) -> tuple[bytes, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    rand = lambda shape, s=0.12: (rng.standard_normal(shape) * s).astype(np.float32)

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "glm4moe"),
        ("glm4moe.block_count", 4, n_layers),
        ("glm4moe.context_length", 4, seq_len),
        ("glm4moe.embedding_length", 4, dim),
        ("glm4moe.feed_forward_length", 4, expert_dim),
        ("glm4moe.expert_feed_forward_length", 4, expert_dim),
        ("glm4moe.expert_count", 4, n_experts),
        ("glm4moe.expert_used_count", 4, top_k),
        ("glm4moe.expert_shared_count", 4, 1),
        ("glm4moe.expert_shared_feed_forward_length", 4, shared_dim),
        ("glm4moe.expert_weights_norm", 7, True),
        ("glm4moe.expert_gating_func", 4, 2),  # sigmoid
        ("glm4moe.expert_weights_scale", 6, 1.5),
        ("glm4moe.attention.head_count", 4, n_heads),
        ("glm4moe.attention.head_count_kv", 4, n_kv_heads),
        ("glm4moe.attention.key_length", 4, head_dim),
        ("glm4moe.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("glm4moe.rope.freq_base", 6, 10000.0),
        ("glm4moe.rope.dimension_count", 4, rotary_dim_val),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "gpt-2"),
        ("tokenizer.ggml.tokens", 9, (8, [f"w{i}" for i in range(vocab_size - 1)] + ["w0w1"])),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, ["w0 w1"])),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
    ]

    entries: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add(name: str, arr: np.ndarray, gtype: int = GGML_F32) -> None:
        payload = np.ascontiguousarray(arr, dtype=np.float32).tobytes() if gtype == GGML_F32 else _pack_q8_0(arr)
        entries.append((name, tuple(arr.shape), gtype, payload))

    add("token_embd.weight", rand((vocab_size, dim)), GGML_Q8_0)
    add("output_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
    add("output.weight", rand((vocab_size, dim)), GGML_Q8_0)

    for l in range(n_layers):
        p = f"blk.{l}."
        add(p + "attn_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "ffn_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "attn_q.weight", rand((q_dim, dim)), GGML_Q8_0)
        add(p + "attn_q.bias", rand((q_dim,), 0.05), GGML_F32)
        add(p + "attn_k.weight", rand((kv_dim, dim)), GGML_Q8_0)
        add(p + "attn_k.bias", rand((kv_dim,), 0.05), GGML_F32)
        add(p + "attn_v.weight", rand((kv_dim, dim)), GGML_Q8_0)
        add(p + "attn_v.bias", rand((kv_dim,), 0.05), GGML_F32)
        add(p + "attn_output.weight", rand((dim, q_dim)), GGML_Q8_0)
        add(p + "attn_q_norm.weight", np.ones((head_dim,), dtype=np.float32), GGML_F32)
        add(p + "attn_k_norm.weight", np.ones((head_dim,), dtype=np.float32), GGML_F32)
        add(p + "ffn_gate_inp.weight", rand((n_experts, dim), 0.2), GGML_F32)
        add(p + "ffn_gate_exps.weight", rand((n_experts, expert_dim, dim)), GGML_Q8_0)
        add(p + "ffn_up_exps.weight", rand((n_experts, expert_dim, dim)), GGML_Q8_0)
        add(p + "ffn_down_exps.weight", rand((n_experts, dim, expert_dim)), GGML_Q8_0)
        add(p + "ffn_gate_shexp.weight", rand((shared_dim, dim)), GGML_Q8_0)
        add(p + "ffn_up_shexp.weight", rand((shared_dim, dim)), GGML_Q8_0)
        add(p + "ffn_down_shexp.weight", rand((dim, shared_dim)), GGML_Q8_0)

    hf_config = {
        "model_type": "glm4_moe",
        "architectures": ["Glm4MoeForCausalLM"],
        "hidden_size": dim,
        "moe_intermediate_size": expert_dim,
        "shared_expert_intermediate_size": shared_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "partial_rotary_factor": rotary_dim_val / head_dim,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "attention_bias": True,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "n_shared_experts": 1,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "tie_word_embeddings": False,
    }
    return _assemble_gguf(metadata, entries), hf_config


def test_glm4_moe_gguf_conversion_and_forward() -> None:
    raw, hf_config = _build_glm4_moe_gguf()
    metadata, tensors, base = gguf_read(raw)
    header, own_config = gguf_model(metadata, tensors, base)

    assert own_config["model_type"] == "glm4_moe"
    assert own_config["router_type"] == "sigmoid"
    assert own_config["routed_scaling_factor"] == pytest.approx(1.5)
    assert own_config["rotary_pct"] == pytest.approx(0.5)
    assert own_config["num_experts"] == 4
    assert own_config["num_experts_per_tok"] == 2
    assert own_config["num_shared_experts"] == 1

    gguf_agrees(own_config, hf_config)

    gguf_header, gguf_base = gguf_weights(raw, json.dumps(hf_config))
    conv = Conversion(
        gguf_header,
        gguf_base,
        json.dumps(own_config),
        _tiny_bytebpe_tokenizer(hf_config["vocab_size"]),
        "tokenizer.json",
        dtype="int8",
        max_seq_len=16,
    )
    conv.feed(raw)
    conv.finish()

    assert conv.options["arch"] == "glm4_moe"
    assert conv.options["rotary"] == 8
    assert conv.options["bias"] is True
    assert conv.options["qk_norm"] is True
    assert conv.options["moe"]["router"] == "sigmoid"
    assert conv.options["moe"]["routed_scaling_factor"] == pytest.approx(1.5)
    assert conv.options["moe"]["shared"] == 1

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    logits0 = model.forward(1, 0)
    logits1 = model.forward(4, 1)
    assert logits0.shape == (hf_config["vocab_size"],)
    assert np.all(np.isfinite(logits0))
    assert np.all(np.isfinite(logits1))
