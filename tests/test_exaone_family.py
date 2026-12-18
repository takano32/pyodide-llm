"""Comprehensive unit tests for EXAONE 3.0/3.5 (`exaone`) and EXAONE 4.0 (`exaone4`) families (T3065).

Covers:
- Family registry, HF `architectures`, and GGUF alias resolution
- Config normalization, validation, and refusal cases for `exaone` and `exaone4`
- Synthetic `exaone` (GPT-2-style `transformer.h.*` + RMSNorm + SwiGLU + RoPE) safetensors & GGUF
  conversion and forward pass verification against a float64 reference
- Synthetic `exaone4` (Llama-style + pure Post-Norm RMSNorm + QK-Norm + hybrid sliding-window/global NoPE)
  safetensors & GGUF conversion and forward pass verification against a float64 reference matching
  `transformers`' `modeling_exaone4.py`
"""
from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from convert.families import FAMILIES, GGUF, KNOWN_ARCHITECTURES, family_of, resolve_gguf_arch
from convert.families.exaone import (
    EXAONE,
    EXAONE4,
    EXAONE4_GGUF_LAYER,
    EXAONE4_GGUF_NAMES,
    EXAONE_GGUF_LAYER,
    EXAONE_GGUF_NAMES,
    exaone4_unturned,
)
from convert.families.local import FULL, SLIDING
from convert.gguf import gguf_agrees, gguf_model, gguf_read
from llama2_convert import Conversion, Safetensors, check_config, checkpoint_form, normalize
from llm import LAYOUTS, SILU, WHOLE, Llama, checkpoint_dtype, tensor_rows

from tests.unit.gguf_helpers import metadata_value
from tests.unit.test_convert import converted, reader, safetensors_file

TOKENS = [1, 5, 7, 9, 11, 5, 3, 2, 14, 4]


# ---- Synthetic model generators & float64 references ----


def make_exaone_model(
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int | None = None,
    vocab_size: int = 320,
    max_position_embeddings: int = 64,
    rope_theta: float = 1000000.0,
    eps: float = 1e-5,
    shared: bool = False,
    rope_scaling: dict[str, Any] | None = None,
    seed: int = 3065,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    hdim = head_dim if head_dim is not None else dim // n_heads
    q_dim = n_heads * hdim
    kv_dim = n_kv_heads * hdim

    def w(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    def norm_w(size: int) -> np.ndarray:
        return (1.0 + rng.normal(0.0, 0.05, size=(size,))).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "transformer.wte.weight": w((vocab_size, dim), 0.12),
        "transformer.ln_f.weight": norm_w(dim),
    }
    if not shared:
        tensors["lm_head.weight"] = w((vocab_size, dim), 0.08)
    for layer in range(n_layers):
        p = f"transformer.h.{layer}."
        tensors[p + "ln_1.weight"] = norm_w(dim)
        tensors[p + "attn.attention.q_proj.weight"] = w((q_dim, dim))
        tensors[p + "attn.attention.k_proj.weight"] = w((kv_dim, dim))
        tensors[p + "attn.attention.v_proj.weight"] = w((kv_dim, dim))
        tensors[p + "attn.attention.out_proj.weight"] = w((dim, q_dim))
        tensors[p + "ln_2.weight"] = norm_w(dim)
        tensors[p + "mlp.c_fc_0.weight"] = w((hidden_dim, dim))
        tensors[p + "mlp.c_fc_1.weight"] = w((hidden_dim, dim))
        tensors[p + "mlp.c_proj.weight"] = w((dim, hidden_dim))

    config: dict[str, Any] = {
        "model_type": "exaone",
        "architectures": ["ExaoneForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_position_embeddings,
        "rope_theta": rope_theta,
        "layer_norm_epsilon": eps,
        "activation_function": "silu",
        "tie_word_embeddings": shared,
    }
    if head_dim is not None:
        config["head_dim"] = head_dim
    if rope_scaling is not None:
        config["rope_scaling"] = rope_scaling
    return tensors, config


def make_exaone4_model(
    *,
    dim: int = 32,
    hidden_dim: int = 64,
    n_layers: int = 4,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int | None = None,
    vocab_size: int = 320,
    max_position_embeddings: int = 64,
    rope_theta: float = 1000000.0,
    eps: float = 1e-5,
    shared: bool = False,
    sliding_window: int | None = 4,
    sliding_window_pattern: int | str | None = 4,
    layer_types: list[str] | None = None,
    seed: int = 4065,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    hdim = head_dim if head_dim is not None else dim // n_heads
    q_dim = n_heads * hdim
    kv_dim = n_kv_heads * hdim

    def w(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float32)

    def norm_w(size: int) -> np.ndarray:
        return (1.0 + rng.normal(0.0, 0.05, size=(size,))).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": w((vocab_size, dim), 0.12),
        "model.norm.weight": norm_w(dim),
    }
    if not shared:
        tensors["lm_head.weight"] = w((vocab_size, dim), 0.08)
    for layer in range(n_layers):
        p = f"model.layers.{layer}."
        tensors[p + "self_attn.q_proj.weight"] = w((q_dim, dim))
        tensors[p + "self_attn.k_proj.weight"] = w((kv_dim, dim))
        tensors[p + "self_attn.v_proj.weight"] = w((kv_dim, dim))
        tensors[p + "self_attn.o_proj.weight"] = w((dim, q_dim))
        tensors[p + "self_attn.q_norm.weight"] = norm_w(hdim)
        tensors[p + "self_attn.k_norm.weight"] = norm_w(hdim)
        tensors[p + "post_attention_layernorm.weight"] = norm_w(dim)
        tensors[p + "mlp.gate_proj.weight"] = w((hidden_dim, dim))
        tensors[p + "mlp.up_proj.weight"] = w((hidden_dim, dim))
        tensors[p + "mlp.down_proj.weight"] = w((dim, hidden_dim))
        tensors[p + "post_feedforward_layernorm.weight"] = norm_w(dim)

    config: dict[str, Any] = {
        "model_type": "exaone4",
        "architectures": ["Exaone4ForCausalLM"],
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
        "tie_word_embeddings": shared,
        "sliding_window": sliding_window,
    }
    if sliding_window_pattern is not None:
        config["sliding_window_pattern"] = sliding_window_pattern
    if layer_types is not None:
        config["layer_types"] = layer_types
    if head_dim is not None:
        config["head_dim"] = head_dim
    return tensors, config


def _rmsnorm(v: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return weight * (v / math.sqrt(float(v @ v) / len(v) + eps))


def _silu(v: np.ndarray) -> np.ndarray:
    return v / (1.0 + np.exp(-v))


def _rotate_half(head: np.ndarray, pos: int, inv_freq: np.ndarray) -> np.ndarray:
    angles = np.concatenate([pos * inv_freq, pos * inv_freq])
    cos, sin = np.cos(angles), np.sin(angles)
    half = len(head) // 2
    return head * cos + np.concatenate([-head[half:], head[:half]]) * sin


def naive_exaone_logits(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
) -> list[np.ndarray]:
    """Float64 reference forward pass for EXAONE 3.0/3.5."""
    wide = {name: np.asarray(t, dtype=np.float64) for name, t in tensors.items()}
    cfg = normalize(config)
    eps = float(cfg["rms_norm_eps"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    size = int(cfg.get("head_dim") or cfg["hidden_size"] // heads)
    base = float(cfg["rope_theta"])
    inv_freq = 1.0 / (base ** (np.arange(0, size, 2, dtype=np.float64) / size))

    x = [wide["transformer.wte.weight"][tok].copy() for tok in tokens]
    for layer in range(int(cfg["num_hidden_layers"])):
        p = f"transformer.h.{layer}."
        normed = [_rmsnorm(v, wide[p + "ln_1.weight"], eps) for v in x]
        qs, ks, vs = [], [], []
        for pos, v in enumerate(normed):
            q = (wide[p + "attn.attention.q_proj.weight"] @ v).reshape(heads, size)
            k = (wide[p + "attn.attention.k_proj.weight"] @ v).reshape(kv_heads, size)
            val = (wide[p + "attn.attention.v_proj.weight"] @ v).reshape(kv_heads, size)
            qs.append([_rotate_half(q[h], pos, inv_freq) for h in range(heads)])
            ks.append([_rotate_half(k[h], pos, inv_freq) for h in range(kv_heads)])
            vs.append(val)
        for pos in range(len(tokens)):
            attended = np.zeros((heads, size), dtype=np.float64)
            for h in range(heads):
                kv = h // (heads // kv_heads)
                scores = np.array([qs[pos][h] @ ks[t][kv] / math.sqrt(size) for t in range(pos + 1)])
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                attended[h] = sum(scores[t] * vs[t][kv] for t in range(pos + 1))
            x[pos] = x[pos] + wide[p + "attn.attention.out_proj.weight"] @ attended.reshape(-1)
            xn = _rmsnorm(x[pos], wide[p + "ln_2.weight"], eps)
            gate = wide[p + "mlp.c_fc_0.weight"] @ xn
            up = wide[p + "mlp.c_fc_1.weight"] @ xn
            x[pos] = x[pos] + wide[p + "mlp.c_proj.weight"] @ (_silu(gate) * up)
    cls_w = wide["lm_head.weight"] if "lm_head.weight" in wide else wide["transformer.wte.weight"]
    return [cls_w @ _rmsnorm(v, wide["transformer.ln_f.weight"], eps) for v in x]


def naive_exaone4_logits(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    tokens: list[int],
) -> list[np.ndarray]:
    """Float64 reference forward pass for EXAONE 4.0 matching `modeling_exaone4.py`."""
    wide = {name: np.asarray(t, dtype=np.float64) for name, t in tensors.items()}
    cfg = normalize(config)
    eps = float(cfg["rms_norm_eps"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg["num_key_value_heads"])
    size = int(cfg.get("head_dim") or cfg["hidden_size"] // heads)
    base = float(cfg["rope_theta"])
    window = cfg.get("sliding_window")
    layer_types = cfg["layer_types"]
    inv_freq = 1.0 / (base ** (np.arange(0, size, 2, dtype=np.float64) / size))

    x = [wide["model.embed_tokens.weight"][tok].copy() for tok in tokens]
    for layer in range(int(cfg["num_hidden_layers"])):
        p = f"model.layers.{layer}."
        is_sliding = layer_types[layer] == SLIDING
        use_rope = (window is None) or is_sliding
        qs, ks, vs = [], [], []
        for pos, v in enumerate(x):
            # Pure Post-Norm: NO pre-attention RMSNorm!
            q = (wide[p + "self_attn.q_proj.weight"] @ v).reshape(heads, size)
            k = (wide[p + "self_attn.k_proj.weight"] @ v).reshape(kv_heads, size)
            val = (wide[p + "self_attn.v_proj.weight"] @ v).reshape(kv_heads, size)
            q_n = [_rmsnorm(q[h], wide[p + "self_attn.q_norm.weight"], eps) for h in range(heads)]
            k_n = [_rmsnorm(k[h], wide[p + "self_attn.k_norm.weight"], eps) for h in range(kv_heads)]
            if use_rope:
                q_n = [_rotate_half(qh, pos, inv_freq) for qh in q_n]
                k_n = [_rotate_half(kh, pos, inv_freq) for kh in k_n]
            qs.append(q_n)
            ks.append(k_n)
            vs.append(val)
        for pos in range(len(tokens)):
            seen = [t for t in range(pos + 1) if (not is_sliding) or (window is None) or (t > pos - window)]
            attended = np.zeros((heads, size), dtype=np.float64)
            for h in range(heads):
                kv = h // (heads // kv_heads)
                scores = np.array([qs[pos][h] @ ks[t][kv] / math.sqrt(size) for t in seen])
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                attended[h] = sum(score * vs[t][kv] for score, t in zip(scores, seen, strict=False))
            attn_out = wide[p + "self_attn.o_proj.weight"] @ attended.reshape(-1)
            x[pos] = x[pos] + _rmsnorm(attn_out, wide[p + "post_attention_layernorm.weight"], eps)
            # Pure Post-Norm MLP: NO pre-FFN RMSNorm!
            gate = wide[p + "mlp.gate_proj.weight"] @ x[pos]
            up = wide[p + "mlp.up_proj.weight"] @ x[pos]
            mlp_out = wide[p + "mlp.down_proj.weight"] @ (_silu(gate) * up)
            x[pos] = x[pos] + _rmsnorm(mlp_out, wide[p + "post_feedforward_layernorm.weight"], eps)
    cls_w = wide["lm_head.weight"] if "lm_head.weight" in wide else wide["model.embed_tokens.weight"]
    return [cls_w @ _rmsnorm(v, wide["model.norm.weight"], eps) for v in x]


def _options_of(config: dict[str, Any]) -> dict[str, Any]:
    cfg = normalize(config)
    family = family_of(cfg)
    form = checkpoint_form(cfg, {})
    opts: dict[str, Any] = {
        "arch": family.arch,
        "head_dim": form["head_dim"],
        "rope_theta": cfg["rope_theta"],
        "rms_norm_eps": cfg["rms_norm_eps"],
        **family.options(cfg),
    }
    if "rope_scaling" in cfg:
        opts["rope_scaling"] = cfg["rope_scaling"]
    return opts


def _pack_raw_gguf(
    meta: dict[str, Any],
    gguf_tensors: dict[str, np.ndarray],
    vocab_size: int,
) -> bytes:
    """Serialize a minimal GGUF v3 binary with F32 tensors and dummy GPT-2 tokenizer metadata."""
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    entries: list[tuple[str, int, Any]] = []
    for k, v in meta.items():
        if isinstance(v, bool):
            entries.append((k, 7, v))
        elif isinstance(v, int):
            entries.append((k, 4, v))
        elif isinstance(v, float):
            entries.append((k, 6, v))
        elif isinstance(v, str):
            entries.append((k, 8, v))
        elif isinstance(v, list):
            if v and isinstance(v[0], bool):
                entries.append((k, 9, (7, v)))
            elif v and isinstance(v[0], int):
                entries.append((k, 9, (4, v)))
            elif v and isinstance(v[0], str):
                entries.append((k, 9, (8, v)))
            else:
                raise TypeError(f"Unsupported GGUF list metadata for {k}: {v!r}")
        else:
            raise TypeError(f"Unsupported GGUF metadata type for {k}: {type(v)}")

    tokens = [f"w{i}" for i in range(vocab_size)]
    entries.extend([
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "gpt-2"),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, [])),
    ])

    out: list[bytes] = [b"GGUF", struct.pack("<IQQ", 3, len(gguf_tensors), len(entries))]
    for key, kind, value in entries:
        out.append(_str(key) + struct.pack("<I", kind) + metadata_value(kind, value))

    blobs: list[bytes] = []
    offset = 0
    for name, arr in gguf_tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        dims = tuple(reversed(f32.shape))
        out.append(_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 0, offset))
        raw = f32.tobytes()
        padded = raw + b"\0" * (-len(raw) % 32)
        blobs.append(padded)
        offset += len(padded)

    header = b"".join(out)
    header += b"\0" * (-len(header) % 32)
    return header + b"".join(blobs)


def _convert_gguf(raw_gguf: bytes, dtype: str = "float32") -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    metadata, tensors, base = gguf_read(raw_gguf)
    _, own_cfg = gguf_model(metadata, tensors, base)
    conv = Conversion.from_gguf(raw_gguf, dtype=dtype, max_seq_len=1 << 20)
    conv.feed(raw_gguf[conv.base:])
    conv.finish()
    return bytes(conv.checkpoint), own_cfg, conv.options


def _build_exaone_gguf(tensors: dict[str, np.ndarray], config: dict[str, Any]) -> bytes:
    cfg = normalize(config)
    n_layers = int(cfg["num_hidden_layers"])
    head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"])
    meta: dict[str, Any] = {
        "general.architecture": "exaone",
        "exaone.embedding_length": int(cfg["hidden_size"]),
        "exaone.feed_forward_length": int(cfg["intermediate_size"]),
        "exaone.block_count": n_layers,
        "exaone.attention.head_count": int(cfg["num_attention_heads"]),
        "exaone.attention.head_count_kv": int(cfg["num_key_value_heads"]),
        "exaone.context_length": int(cfg["max_position_embeddings"]),
        "exaone.rope.freq_base": float(cfg["rope_theta"]),
        "exaone.attention.key_length": head_dim,
        "exaone.attention.layer_norm_rms_epsilon": float(cfg["rms_norm_eps"]),
    }
    gguf_tensors: dict[str, np.ndarray] = {}
    for gname, hfname in EXAONE_GGUF_NAMES.items():
        if hfname in tensors:
            gguf_tensors[gname] = tensors[hfname]
    for layer in range(n_layers):
        for gpart, hfpart in EXAONE_GGUF_LAYER.items():
            hfname = f"transformer.h.{layer}.{hfpart}.weight"
            if hfname in tensors:
                gguf_tensors[f"blk.{layer}.{gpart}.weight"] = tensors[hfname]
    return _pack_raw_gguf(meta, gguf_tensors, int(cfg['vocab_size']))


def _build_exaone4_gguf(
    tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    *,
    pattern_as_bool_list: bool = True,
) -> bytes:
    cfg = normalize(config)
    n_layers = int(cfg["num_hidden_layers"])
    head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"])
    meta: dict[str, Any] = {
        "general.architecture": "exaone4",
        "exaone4.embedding_length": int(cfg["hidden_size"]),
        "exaone4.feed_forward_length": int(cfg["intermediate_size"]),
        "exaone4.block_count": n_layers,
        "exaone4.attention.head_count": int(cfg["num_attention_heads"]),
        "exaone4.attention.head_count_kv": int(cfg["num_key_value_heads"]),
        "exaone4.context_length": int(cfg["max_position_embeddings"]),
        "exaone4.rope.freq_base": float(cfg["rope_theta"]),
        "exaone4.attention.key_length": head_dim,
        "exaone4.attention.layer_norm_rms_epsilon": float(cfg["rms_norm_eps"]),
    }
    window = cfg.get("sliding_window")
    if window is not None:
        meta["exaone4.attention.sliding_window"] = int(window)
        if pattern_as_bool_list:
            meta["exaone4.attention.sliding_window_pattern"] = [t == SLIDING for t in cfg["layer_types"]]
        elif isinstance(config.get("sliding_window_pattern"), int):
            meta["exaone4.attention.sliding_window_pattern"] = int(config["sliding_window_pattern"])
    gguf_tensors: dict[str, np.ndarray] = {}
    for gname, hfname in EXAONE4_GGUF_NAMES.items():
        if hfname in tensors:
            gguf_tensors[gname] = tensors[hfname]
    for layer in range(n_layers):
        for gpart, hfpart in EXAONE4_GGUF_LAYER.items():
            hfname = f"model.layers.{layer}.{hfpart}.weight"
            if hfname in tensors:
                gguf_tensors[f"blk.{layer}.{gpart}.weight"] = tensors[hfname]
    return _pack_raw_gguf(meta, gguf_tensors, int(cfg['vocab_size']))


# ---- Registry & layout tests ----


def test_exaone_and_exaone4_registry_and_aliases() -> None:
    assert FAMILIES["exaone"] is EXAONE
    assert FAMILIES["exaone4"] is EXAONE4
    assert GGUF["exaone"] == ("exaone", EXAONE)
    assert GGUF["exaone4"] == ("exaone4", EXAONE4)
    assert KNOWN_ARCHITECTURES["ExaoneForCausalLM"] == "exaone"
    assert KNOWN_ARCHITECTURES["Exaone4ForCausalLM"] == "exaone4"
    for alias in ("exaone", "exaone3", "exaone3.5", "exaone-3.5"):
        assert resolve_gguf_arch(alias) == "exaone"
    for alias in ("exaone4", "exaone-4", "exaone4.0"):
        assert resolve_gguf_arch(alias) == "exaone4"


def test_exaone4_layout_has_post_norms_only() -> None:
    layout = LAYOUTS["exaone4"]
    assert layout.activation == SILU
    assert layout.rope == WHOLE
    assert layout.local is True
    assert layout.unturned is True
    assert layout.yarn_magnitude is True
    rows = tensor_rows([32, 64, 4, 4, 2, -64, 64], {"arch": "exaone4"})
    names = {row.name for row in rows}
    assert "rms_att_weight" not in names
    assert "rms_ffn_weight" not in names
    assert {"rms_att_post_weight", "rms_ffn_post_weight", "q_norm", "k_norm", "rms_final_weight"} <= names


# ---- EXAONE 3.0 / 3.5 (`exaone`) tests ----


def test_exaone_config_normalization_and_validation() -> None:
    _, raw = make_exaone_model()
    norm = normalize(raw)
    assert norm["num_hidden_layers"] == 2
    assert norm["rms_norm_eps"] == 1e-5
    assert norm["hidden_act"] == "silu"
    assert norm["tie_word_embeddings"] is False
    assert normalize(norm) == norm  # idempotent
    check_config(norm)

    with pytest.raises(ValueError, match="not silu"):
        check_config(normalize({**raw, "activation_function": "gelu"}))
    with pytest.raises(ValueError, match="biases"):
        check_config(normalize({**raw, "attention_bias": True}))


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"shared": True},
        {"n_kv_heads": 4},
        {"head_dim": 16, "dim": 32, "n_heads": 4, "n_kv_heads": 2},
        {"eps": 1e-6, "rope_theta": 500000.0},
    ],
)
def test_exaone_safetensors_conversion_and_forward_matches_reference(kwargs: dict[str, Any]) -> None:
    tensors, config = make_exaone_model(**kwargs)
    checkpoint = converted(Safetensors(reader(safetensors_file(tensors))), config, "float32")
    opts = _options_of(config)
    header = struct.unpack_from("<7i", checkpoint, 0)
    assert checkpoint_dtype(header, len(checkpoint), opts) == "float32"
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), dtype="float32", **opts)
    want = naive_exaone_logits(tensors, config, TOKENS)
    for pos, tok in enumerate(TOKENS):
        got = model.forward(tok, pos)
        assert np.allclose(got, want[pos], rtol=2e-4, atol=2e-4), f"mismatch at pos={pos}"


@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_exaone_quantized_conversion_runs(dtype: str) -> None:
    tensors, config = make_exaone_model()
    checkpoint = converted(Safetensors(reader(safetensors_file(tensors))), config, dtype)
    opts = _options_of(config)
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), dtype=dtype, **opts)
    want = naive_exaone_logits(tensors, config, TOKENS[:4])
    for pos, tok in enumerate(TOKENS[:4]):
        got = model.forward(tok, pos)
        assert got.shape == (config["vocab_size"],)
        assert np.all(np.isfinite(got))
        tol = 5e-3 if dtype == "float16" else 0.15
        assert np.allclose(got, want[pos], rtol=tol, atol=tol)


def test_exaone_gguf_conversion_and_forward_matches_reference() -> None:
    tensors, config = make_exaone_model(shared=False)
    raw_gguf = _build_exaone_gguf(tensors, config)
    checkpoint, gguf_cfg, opts = _convert_gguf(raw_gguf, "float32")
    assert gguf_cfg["model_type"] == "exaone"
    gguf_agrees(gguf_cfg, normalize(config))
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), **opts)
    want = naive_exaone_logits(tensors, config, TOKENS)
    for pos, tok in enumerate(TOKENS):
        got = model.forward(tok, pos)
        assert np.allclose(got, want[pos], rtol=2e-4, atol=2e-4), f"GGUF mismatch at pos={pos}"


# ---- EXAONE 4.0 (`exaone4`) tests ----


def test_exaone4_config_normalization_patterns_and_refusals() -> None:
    # 1. All-full (EXAONE-4.0-1.2B style: sliding_window=None)
    _, cfg_full = make_exaone4_model(n_layers=4, sliding_window=None, sliding_window_pattern=None)
    norm_full = normalize(cfg_full)
    check_config(norm_full)
    assert norm_full["layer_types"] == [FULL, FULL, FULL, FULL]
    assert EXAONE4.options(norm_full) == {}
    assert exaone4_unturned(norm_full) == []

    # 2. Hybrid int pattern=4 (EXAONE-4.0-32B style)
    _, cfg_int = make_exaone4_model(n_layers=4, sliding_window=4, sliding_window_pattern=4)
    norm_int = normalize(cfg_int)
    check_config(norm_int)
    assert norm_int["layer_types"] == [SLIDING, SLIDING, SLIDING, FULL]
    opts_int = EXAONE4.options(norm_int)
    assert opts_int["local"] == {"layers": [0, 1, 2], "window": 4, "rope_theta": 1000000.0}
    assert opts_int["unturned"] == [3]

    # 3. Hybrid string pattern "LLLG" and "LGLG" (final layer always FULL)
    _, cfg_str = make_exaone4_model(n_layers=5, sliding_window=3, sliding_window_pattern="LLLG")
    norm_str = normalize(cfg_str)
    check_config(norm_str)
    assert norm_str["layer_types"] == [SLIDING, SLIDING, SLIDING, FULL, FULL]
    assert EXAONE4.options(norm_str)["unturned"] == [3, 4]

    # 4. Refusals
    with pytest.raises(ValueError, match="not silu"):
        check_config(normalize({**cfg_int, "hidden_act": "gelu"}))
    with pytest.raises(ValueError, match="biases"):
        check_config(normalize({**cfg_int, "mlp_bias": True}))
    with pytest.raises(ValueError, match="sliding_window_pattern"):
        normalize({**cfg_int, "sliding_window_pattern": "LXG"})
    with pytest.raises(ValueError, match="sliding_window"):
        check_config(normalize({**cfg_int, "sliding_window": 0}))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sliding_window": None, "sliding_window_pattern": None},  # all-full (1.2B style)
        {"sliding_window": None, "sliding_window_pattern": None, "shared": True},
        {"sliding_window": 4, "sliding_window_pattern": 4},  # hybrid LLLG (32B style)
        {"sliding_window": 2, "sliding_window_pattern": "LGLG"},  # alternating + tight window
        {"sliding_window": 3, "sliding_window_pattern": 2, "head_dim": 16, "dim": 32, "n_heads": 4, "n_kv_heads": 2},
        {"sliding_window": 3, "layer_types": [SLIDING, FULL, SLIDING, FULL], "sliding_window_pattern": None},
    ],
)
def test_exaone4_safetensors_conversion_and_forward_matches_reference(kwargs: dict[str, Any]) -> None:
    tensors, config = make_exaone4_model(**kwargs)
    checkpoint = converted(Safetensors(reader(safetensors_file(tensors))), config, "float32")
    opts = _options_of(config)
    header = struct.unpack_from("<7i", checkpoint, 0)
    assert checkpoint_dtype(header, len(checkpoint), opts) == "float32"
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), dtype="float32", **opts)
    want = naive_exaone4_logits(tensors, config, TOKENS)
    for pos, tok in enumerate(TOKENS):
        got = model.forward(tok, pos)
        assert np.allclose(got, want[pos], rtol=2e-4, atol=2e-4), f"mismatch at pos={pos}"


@pytest.mark.parametrize(
    "tensor_suffix",
    [
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "post_attention_layernorm.weight",
        "post_feedforward_layernorm.weight",
    ],
)
def test_exaone4_post_norm_and_qk_norm_weights_affect_forward(tensor_suffix: str) -> None:
    tensors, config = make_exaone4_model(sliding_window=3, sliding_window_pattern=4)
    target = f"model.layers.0.{tensor_suffix}"
    perturbed = {**tensors, target: (tensors[target] * np.float32(1.7) + np.float32(0.1)).astype(np.float32)}
    before = naive_exaone4_logits(tensors, config, TOKENS[:5])
    want = naive_exaone4_logits(perturbed, config, TOKENS[:5])
    assert not np.allclose(want[-1], before[-1], rtol=1e-3, atol=1e-3)

    checkpoint = converted(Safetensors(reader(safetensors_file(perturbed))), config, "float32")
    opts = _options_of(config)
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), dtype="float32", **opts)
    for pos, tok in enumerate(TOKENS[:5]):
        assert np.allclose(model.forward(tok, pos), want[pos], rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_exaone4_quantized_conversion_makes_tables_and_runs(dtype: str) -> None:
    tensors, config = make_exaone4_model(sliding_window=3, sliding_window_pattern=4)
    checkpoint = converted(Safetensors(reader(safetensors_file(tensors))), config, dtype)
    opts = _options_of(config)
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), dtype=dtype, **opts)
    assert model.local_cis is not None
    assert model.unturned == (3,)
    want = naive_exaone4_logits(tensors, config, TOKENS[:5])
    for pos, tok in enumerate(TOKENS[:5]):
        got = model.forward(tok, pos)
        assert np.all(np.isfinite(got))
        tol = 5e-3 if dtype == "float16" else 0.2
        assert np.allclose(got, want[pos], rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "kwargs, pattern_as_bool_list",
    [
        ({"sliding_window": None, "sliding_window_pattern": None}, True),
        ({"sliding_window": 3, "sliding_window_pattern": 4}, True),
        ({"sliding_window": 3, "sliding_window_pattern": 4}, False),
    ],
)
def test_exaone4_gguf_conversion_and_forward_matches_reference(
    kwargs: dict[str, Any],
    pattern_as_bool_list: bool,
) -> None:
    tensors, config = make_exaone4_model(**kwargs)
    raw_gguf = _build_exaone4_gguf(tensors, config, pattern_as_bool_list=pattern_as_bool_list)
    checkpoint, gguf_cfg, opts = _convert_gguf(raw_gguf, "float32")
    assert gguf_cfg["model_type"] == "exaone4"
    gguf_agrees(gguf_cfg, normalize(config))
    model = Llama(checkpoint, pack_tokenizer(tiny_vocab(config["vocab_size"])), **opts)
    want = naive_exaone4_logits(tensors, config, TOKENS)
    for pos, tok in enumerate(TOKENS):
        got = model.forward(tok, pos)
        assert np.allclose(got, want[pos], rtol=2e-4, atol=2e-4), f"GGUF mismatch at pos={pos}"


def test_exaone4_gguf_agrees_catches_sliding_window_mismatch() -> None:
    tensors, config = make_exaone4_model(sliding_window=4, sliding_window_pattern=4)
    raw_gguf = _build_exaone4_gguf(tensors, config, pattern_as_bool_list=True)
    metadata, gguf_tensors, base = gguf_read(raw_gguf)
    _, gguf_cfg = gguf_model(metadata, gguf_tensors, base)
    other = normalize({**config, "sliding_window": 8})
    with pytest.raises(ValueError, match="sliding-attention"):
        gguf_agrees(gguf_cfg, other)
