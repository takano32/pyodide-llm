"""T3057: Unit and contract tests for Phi-3 / Phi-4 GGUF mapping and config.json architecture agreement.

Covers:
- Native `general.architecture = "phi3"` GGUF conversion (fused `attn_qkv` + fused `ffn_up`, unfused `ffn_gate`/`ffn_up`,
  unfused `attn_q`/`attn_k`/`attn_v`, partial rotary `rope.dimension_count`, sliding window, tied/untied embeddings,
  standalone `Conversion.from_gguf`, `gguf_weights` with HF `config.json`, and kept-blocks mode).
- `llama`-exported Phi-4 GGUF (`general.architecture = "llama"` paired with HF `config.json` `model_type = "phi3"`,
  like `unsloth/phi-4-GGUF` + `microsoft/phi-4`) conversion and exact logit parity with `naive_phi3_logits`.
- `gguf_agrees` validation for `phi3` ↔ `phi3` and `llama` ↔ `phi3`, including mismatch refusals.
- GGUF architecture aliases (`phi3`, `phi-3`, `phi4`, `phi-4`) and boundary guards.
"""
from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable
from typing import Any

import llama2_convert
import numpy as np
import pytest
from convert.config import normalize
from convert.families import GGUF, resolve_gguf_arch
from convert.families.phi3 import (
    PHI3,
    PHI3_GGUF_LAYER,
    phi3_agrees,
    phi3_gguf_config,
    phi3_prefix,
)
from convert.gguf_header import gguf_read
from convert.gguf_mapping import gguf_model, gguf_weights
from convert.gguf_validate import COMPATIBLE_GGUF_ARCHITECTURES, gguf_agrees
from llama2_convert import Conversion
from llm import Llama
from made_up import phi3_model, safetensors_file, unigram
from test_superblocks import blocks_of

TOKENS = [1, 5, 7, 9, 11, 5, 300, 2, 17, 4, 40, 41]


def _q8_0_blocks(values: np.ndarray) -> tuple[bytes, np.ndarray]:
    groups = values.reshape(-1, 32).astype(np.float32)
    d = np.abs(groups).max(axis=1) / np.float32(127)
    scales = d.astype(np.float16)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d > 0)
        scaled = groups * inverse[:, None]
        ints = np.where(scales[:, None] > 0, np.sign(scaled) * np.floor(np.abs(scaled) + 0.5), 0).astype(np.int8)
    blob = np.concatenate([scales.view(np.uint8).reshape(-1, 2), ints.view(np.uint8)], axis=1).tobytes()
    rounded = (ints.astype(np.float32) * scales.astype(np.float32)[:, None]).reshape(values.shape)
    return blob, rounded


def _metadata_value(kind: int, value: Any) -> bytes:
    if kind == 8:
        encoded = value.encode()
        return struct.pack("<Q", len(encoded)) + encoded
    if kind == 9:
        item, values = value
        return struct.pack("<IQ", item, len(values)) + b"".join(_metadata_value(item, one) for one in values)
    return struct.pack({4: "<I", 5: "<i", 6: "<f", 7: "<?"}[kind], value)


def _turn(w: np.ndarray, heads: int) -> np.ndarray:
    """llama.cpp's Llama head interleaving (HF rotate_half -> adjacent pairs)."""
    rows = w.shape[0] // heads
    return w.reshape(heads, 2, rows // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _build_gguf(
    gguf_tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    *,
    arch: str,
    more: list[tuple[str, int, Any]] | None = None,
    bos: int = 1,
    eos: int = 2,
    matrices: tuple[Callable[[np.ndarray], tuple[bytes, np.ndarray]], int] = (_q8_0_blocks, 8),
) -> tuple[bytes, dict[str, np.ndarray]]:
    """Build a synthetic GGUF v3 binary from GGUF-named tensors (matrices encoder for 2D, F32 for 1D)."""
    vocab_size = config["vocab_size"]
    tokens = [f"w{i}" for i in range(vocab_size)]
    kinds = [1] * vocab_size
    scores = [-float(i) for i in range(vocab_size)]

    def pack_str(text: str) -> bytes:
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, config["num_hidden_layers"]),
        (f"{arch}.context_length", 4, config["max_position_embeddings"]),
        (f"{arch}.embedding_length", 4, config["hidden_size"]),
        (f"{arch}.feed_forward_length", 4, config["intermediate_size"]),
        (f"{arch}.attention.head_count", 4, config["num_attention_heads"]),
        (f"{arch}.attention.head_count_kv", 4, config["num_key_value_heads"]),
        (f"{arch}.rope.freq_base", 6, float(config.get("rope_theta", 10000.0))),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, float(config.get("rms_norm_eps", 1e-5))),
        ("tokenizer.ggml.model", 8, "llama"),
        ("tokenizer.ggml.bos_token_id", 4, bos),
        ("tokenizer.ggml.eos_token_id", 4, eos),
        *(more or []),
    ]

    out = [b"GGUF", struct.pack("<IQQ", 3, len(gguf_tensors), len(metadata) + 3)]
    for k, kind, val in metadata:
        out.append(pack_str(k) + struct.pack("<I", kind))
        out.append(_metadata_value(kind, val))
    out.append(pack_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(pack_str, tokens)))
    out.append(pack_str("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *kinds))
    out.append(pack_str("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, len(scores)) + struct.pack(f"<{len(scores)}f", *scores))

    held: dict[str, np.ndarray] = {}
    blobs: list[bytes] = []
    offset = 0
    encode_matrix, matrix_type = matrices
    for name, tensor in gguf_tensors.items():
        arr = np.asarray(tensor, dtype=np.float32)
        if arr.ndim == 2:
            blob, rounded = encode_matrix(arr)
            type_ = matrix_type
            held[name] = rounded
        else:
            blob = arr.tobytes()
            type_ = 0  # F32
            held[name] = arr
        out.append(
            pack_str(name)
            + struct.pack("<I", arr.ndim)
            + struct.pack(f"<{arr.ndim}Q", *reversed(arr.shape))
            + struct.pack("<IQ", type_, offset)
        )
        padded = blob + b"\0" * (-len(blob) % 32)
        blobs.append(padded)
        offset += len(padded)

    head = b"".join(out)
    pad = b"\0" * (-len(head) % 32)
    return head + pad + b"".join(blobs), held


def _phi3_hf_to_gguf(
    hf_tensors: dict[str, np.ndarray],
    config: dict[str, Any],
    *,
    arch: str = "phi3",
    unfused_qkv: bool = False,
    unfused_ffn: bool = False,
    turn_qk: bool = False,
    matrices: tuple[Callable[[np.ndarray], tuple[bytes, np.ndarray]], int] = (_q8_0_blocks, 8),
) -> tuple[bytes, dict[str, np.ndarray]]:
    """Convert synthetic HF Phi-3 tensors into a native `phi3` or `llama`-exported GGUF file.

    Returns `(gguf_bytes, reconstructed_hf_tensors)` where `reconstructed_hf_tensors` reflect Q8_0 rounding
    so bit-exact / float64-reference parity checks can compare against the exact quantized weights.
    """
    n_heads = config["num_attention_heads"]
    n_kv_heads = config["num_key_value_heads"]
    head_dim = config["hidden_size"] // n_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    ffn = config["intermediate_size"]

    gguf_tensors: dict[str, np.ndarray] = {
        "token_embd.weight": hf_tensors["model.embed_tokens.weight"],
        "output_norm.weight": hf_tensors["model.norm.weight"],
    }
    if "lm_head.weight" in hf_tensors:
        gguf_tensors["output.weight"] = hf_tensors["lm_head.weight"]

    for layer in range(config["num_hidden_layers"]):
        hf_p = f"model.layers.{layer}."
        g_p = f"blk.{layer}."
        gguf_tensors[g_p + "attn_norm.weight"] = hf_tensors[hf_p + "input_layernorm.weight"]
        gguf_tensors[g_p + "attn_output.weight"] = hf_tensors[hf_p + "self_attn.o_proj.weight"]
        gguf_tensors[g_p + "ffn_norm.weight"] = hf_tensors[hf_p + "post_attention_layernorm.weight"]
        gguf_tensors[g_p + "ffn_down.weight"] = hf_tensors[hf_p + "mlp.down_proj.weight"]

        qkv = hf_tensors[hf_p + "self_attn.qkv_proj.weight"]
        if unfused_qkv:
            wq = qkv[:q_dim]
            wk = qkv[q_dim : q_dim + kv_dim]
            wv = qkv[q_dim + kv_dim :]
            if turn_qk:
                wq = _turn(wq, n_heads)
                wk = _turn(wk, n_kv_heads)
            gguf_tensors[g_p + "attn_q.weight"] = wq
            gguf_tensors[g_p + "attn_k.weight"] = wk
            gguf_tensors[g_p + "attn_v.weight"] = wv
        else:
            gguf_tensors[g_p + "attn_qkv.weight"] = qkv

        gate_up = hf_tensors[hf_p + "mlp.gate_up_proj.weight"]
        if unfused_ffn:
            gguf_tensors[g_p + "ffn_gate.weight"] = gate_up[:ffn]
            gguf_tensors[g_p + "ffn_up.weight"] = gate_up[ffn:]
        else:
            gguf_tensors[g_p + "ffn_up.weight"] = gate_up

    more: list[tuple[str, int, Any]] = []
    if arch == "phi3":
        partial = config.get("partial_rotary_factor")
        if partial is not None:
            more.append(("phi3.rope.dimension_count", 4, int(head_dim * partial)))
        window = config.get("sliding_window")
        if isinstance(window, int) and window > 0:
            more.append(("phi3.attention.sliding_window", 4, window))
        orig_ctx = config.get("original_max_position_embeddings")
        if isinstance(orig_ctx, int) and orig_ctx > 0:
            more.append(("phi3.rope.scaling.original_context_length", 4, orig_ctx))

    raw, held = _build_gguf(gguf_tensors, config, arch=arch, more=more, matrices=matrices)

    # Reconstruct equivalent fused HF tensors from held (Q8_0-rounded) GGUF tensors for exact reference comparison
    recon: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": held["token_embd.weight"],
        "model.norm.weight": held["output_norm.weight"],
    }
    if "output.weight" in held:
        recon["lm_head.weight"] = held["output.weight"]
    for layer in range(config["num_hidden_layers"]):
        hf_p = f"model.layers.{layer}."
        g_p = f"blk.{layer}."
        recon[hf_p + "input_layernorm.weight"] = held[g_p + "attn_norm.weight"]
        recon[hf_p + "self_attn.o_proj.weight"] = held[g_p + "attn_output.weight"]
        recon[hf_p + "post_attention_layernorm.weight"] = held[g_p + "ffn_norm.weight"]
        recon[hf_p + "mlp.down_proj.weight"] = held[g_p + "ffn_down.weight"]
        if unfused_qkv:
            wq = held[g_p + "attn_q.weight"]
            wk = held[g_p + "attn_k.weight"]
            wv = held[g_p + "attn_v.weight"]
            if turn_qk:
                # Undo turn to get HF rotate_half order
                wq = wq.reshape(n_heads, head_dim // 2, 2, -1).transpose(0, 2, 1, 3).reshape(wq.shape)
                wk = wk.reshape(n_kv_heads, head_dim // 2, 2, -1).transpose(0, 2, 1, 3).reshape(wk.shape)
            recon[hf_p + "self_attn.qkv_proj.weight"] = np.concatenate([wq, wk, wv], axis=0)
        else:
            recon[hf_p + "self_attn.qkv_proj.weight"] = held[g_p + "attn_qkv.weight"]
        if unfused_ffn:
            recon[hf_p + "mlp.gate_up_proj.weight"] = np.concatenate(
                [held[g_p + "ffn_gate.weight"], held[g_p + "ffn_up.weight"]], axis=0
            )
        else:
            recon[hf_p + "mlp.gate_up_proj.weight"] = held[g_p + "ffn_up.weight"]
    return raw, recon


def _naive_phi3_logits(tensors: dict[str, np.ndarray], config: dict[str, Any], tokens: list[int]) -> list[np.ndarray]:
    wide = {name: np.asarray(tensor, dtype=np.float64) for name, tensor in tensors.items()}
    eps = config["rms_norm_eps"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    size = config["hidden_size"] // heads
    ffn = config["intermediate_size"]
    rot = int(size * config.get("partial_rotary_factor", 1.0))
    inverse = 1.0 / config["rope_theta"] ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
    magnitude = 1.0
    scaling = config.get("rope_scaling") or {}
    if scaling.get("type", scaling.get("rope_type")) == "longrope":
        original = config.get("original_max_position_embeddings") or scaling["original_max_position_embeddings"]
        factor = scaling.get("factor") or config["max_position_embeddings"] / original
        magnitude = scaling.get("attention_factor") or (
            1.0 if factor <= 1 else math.sqrt(1 + math.log(factor) / math.log(original))
        )
        inverse = inverse / np.asarray(scaling["short_factor"], dtype=np.float64)

    def norm(v: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return weight * (v / math.sqrt(float(v @ v) / len(v) + eps))

    def silu(v: np.ndarray) -> np.ndarray:
        return v / (1.0 + np.exp(-v))

    def rotate(head: np.ndarray, pos: int) -> np.ndarray:
        angles = np.concatenate([pos * inverse] * 2)
        cos, sin = np.cos(angles) * magnitude, np.sin(angles) * magnitude
        part = head[:rot]
        turned = part * cos + np.concatenate([-part[rot // 2 :], part[: rot // 2]]) * sin
        return np.concatenate([turned, head[rot:]])

    x = [wide["model.embed_tokens.weight"][token] for token in tokens]
    q_dim, kv_dim = heads * size, kv_heads * size
    for layer in range(config["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        queries, ks, vs = [], [], []
        for pos, v in enumerate(x):
            qkv = wide[p + "self_attn.qkv_proj.weight"] @ norm(v, wide[p + "input_layernorm.weight"])
            q, k = qkv[:q_dim].reshape(heads, size), qkv[q_dim : q_dim + kv_dim].reshape(kv_heads, size)
            queries.append([rotate(q[h], pos) for h in range(heads)])
            ks.append([rotate(k[h], pos) for h in range(kv_heads)])
            vs.append(qkv[q_dim + kv_dim :].reshape(kv_heads, size))
        for pos in range(len(tokens)):
            attended = np.zeros((heads, size))
            for h in range(heads):
                kv = h // (heads // kv_heads)
                scores = np.array([queries[pos][h] @ ks[t][kv] / math.sqrt(size) for t in range(pos + 1)])
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                attended[h] = sum(score * vs[t][kv] for score, t in zip(scores, range(pos + 1), strict=False))
            x[pos] = x[pos] + wide[p + "self_attn.o_proj.weight"] @ attended.reshape(-1)
            gate_up = wide[p + "mlp.gate_up_proj.weight"] @ norm(x[pos], wide[p + "post_attention_layernorm.weight"])
            x[pos] = x[pos] + wide[p + "mlp.down_proj.weight"] @ (silu(gate_up[:ffn]) * gate_up[ffn:])
    classifier = wide["lm_head.weight"] if "lm_head.weight" in wide else wide["model.embed_tokens.weight"]
    return [classifier @ norm(v, wide["model.norm.weight"]) for v in x]


def _feed_gguf_standalone(raw: bytes, dtype: str = "float32", blocks: bool = False) -> Conversion:
    conv = Conversion.from_gguf(raw, dtype=dtype, max_seq_len=1 << 20, blocks=blocks)
    conv.feed(raw[conv.base :])
    conv.finish()
    return conv


def _feed_gguf_with_original(
    raw: bytes,
    config: dict[str, Any],
    dtype: str = "float32",
    blocks: bool = False,
) -> Conversion:
    header, base = gguf_weights(raw, json.dumps(config))
    vocab = unigram(config["vocab_size"])
    conv = Conversion(
        header,
        base,
        json.dumps(config),
        vocab,
        "tokenizer.json",
        dtype=dtype,
        max_seq_len=1 << 20,
        start=base,
        blocks=blocks,
    )
    conv.feed(raw[base:])
    conv.finish()
    return conv


def _safetensors_conversion(tensors: dict[str, np.ndarray], config: dict[str, Any], dtype: str = "float32") -> Conversion:
    raw = safetensors_file(tensors)
    size = struct.unpack("<Q", raw[:8])[0]
    vocab = unigram(config["vocab_size"])
    conv = Conversion(
        raw[8 : 8 + size].decode(),
        8 + size,
        json.dumps(config),
        vocab,
        "tokenizer.json",
        dtype=dtype,
        max_seq_len=1 << 20,
        start=8 + size,
    )
    conv.feed(raw[8 + size :])
    conv.finish()
    return conv


# ---- 1. Registration and aliases


def test_phi3_gguf_family_registration_and_aliases() -> None:
    assert PHI3.gguf == "phi3"
    assert GGUF["phi3"] == ("phi3", PHI3)
    assert set(PHI3_GGUF_LAYER) == {"attn_norm", "attn_qkv", "attn_output", "ffn_norm", "ffn_up", "ffn_down"}
    for alias in ("phi3", "PHI3", "phi-3", "phi4", "phi-4"):
        assert resolve_gguf_arch(alias) == "phi3"
    assert ("llama", "phi3") in COMPATIBLE_GGUF_ARCHITECTURES


# ---- 2. Native phi3 GGUF conversion (fused, unfused, partial rotary, sliding window, tied/untied, kept blocks)


@pytest.mark.parametrize("dtype", ["float32", "int8"])
@pytest.mark.parametrize(
    "case, kwargs",
    [
        ("full-rotary-untied", {"rotary": 1.0, "shared": False}),
        ("partial-rotary-0.75-tied", {"rotary": 0.75, "shared": True}),
        ("sliding-window", {"rotary": 1.0, "window": 16, "seq_len": 32}),
    ],
)
def test_native_phi3_gguf_fused_converts_and_matches_reference(case: str, kwargs: dict[str, Any], dtype: str) -> None:
    tensors, config = phi3_model(**kwargs)
    raw, recon = _phi3_hf_to_gguf(tensors, config, arch="phi3")
    conv = _feed_gguf_standalone(raw, dtype=dtype)
    expected = _safetensors_conversion(recon, config, dtype=dtype)
    assert bytes(conv.checkpoint) == bytes(expected.checkpoint)
    assert conv.options["arch"] == "phi3"
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    assert conv.options["rotary"] == int(head_dim * config.get("partial_rotary_factor", 1.0))
    if dtype == "float32":
        opts = {k: v for k, v in conv.options.items() if k != "template"}
        model = Llama(bytes(conv.checkpoint), conv.tokenizer, **opts)
        want = _naive_phi3_logits(recon, config, TOKENS)
        for pos, token in enumerate(TOKENS):
            assert np.allclose(model.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4), (case, pos)


@pytest.mark.parametrize("unfused_qkv, unfused_ffn", [(False, True), (True, False), (True, True)])
def test_native_phi3_gguf_unfused_variants_convert_and_match_reference(unfused_qkv: bool, unfused_ffn: bool) -> None:
    tensors, config = phi3_model(rotary=0.75, shared=False)
    raw, recon = _phi3_hf_to_gguf(
        tensors, config, arch="phi3", unfused_qkv=unfused_qkv, unfused_ffn=unfused_ffn, turn_qk=False
    )
    metadata, gguf_tensors, base = gguf_read(raw)
    header, own = gguf_model(metadata, gguf_tensors, base)
    assert own["model_type"] == "phi3"
    if unfused_ffn:
        assert "model.layers.0.mlp.gate_proj.weight" in header
        assert "model.layers.0.mlp.up_proj.weight" in header
        assert "model.layers.0.mlp.gate_up_proj.weight" not in header
    if unfused_qkv:
        assert "model.layers.0.self_attn.q_proj.weight" in header
        assert "model.layers.0.self_attn.k_proj.weight" in header
        assert "model.layers.0.self_attn.v_proj.weight" in header
        assert "model.layers.0.self_attn.qkv_proj.weight" not in header

    conv = _feed_gguf_standalone(raw, dtype="float32")
    expected = _safetensors_conversion(recon, config, dtype="float32")
    assert bytes(conv.checkpoint) == bytes(expected.checkpoint)
    opts = {k: v for k, v in conv.options.items() if k != "template"}
    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **opts)
    want = _naive_phi3_logits(recon, config, TOKENS)
    for pos, token in enumerate(TOKENS):
        assert np.allclose(model.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4), pos


def test_native_phi3_gguf_with_original_longrope_config() -> None:
    short = [1.0, 1.3, 1.7, 2.0, 3.1, 4.2]
    long = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    tensors, config = phi3_model(
        rotary=0.75,
        seq_len=64,
        original=16,
        scaling={"type": "longrope", "short_factor": short, "long_factor": long},
    )
    raw, recon = _phi3_hf_to_gguf(tensors, config, arch="phi3")
    conv = _feed_gguf_with_original(raw, config, dtype="float32")
    expected = _safetensors_conversion(recon, config, dtype="float32")
    assert bytes(conv.checkpoint) == bytes(expected.checkpoint)
    assert conv.options == expected.options
    opts = {k: v for k, v in conv.options.items() if k != "template"}
    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **opts)
    want = _naive_phi3_logits(recon, config, TOKENS)
    for pos, token in enumerate(TOKENS):
        assert np.allclose(model.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4), pos


def test_native_phi3_gguf_kept_blocks_mode() -> None:
    tensors, config = phi3_model(dim=256, hidden_dim=256, n_heads=8, n_kv_heads=4, rotary=0.75, shared=False)
    raw, recon = _phi3_hf_to_gguf(tensors, config, arch="phi3", matrices=blocks_of("Q4_K"))
    conv = _feed_gguf_standalone(raw, dtype="int8", blocks=True)
    assert conv.options["arch"] == "phi3"
    assert conv.options.get("kinds") is not None
    opts = {k: v for k, v in conv.options.items() if k != "template"}
    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **opts)
    want = _naive_phi3_logits(recon, config, TOKENS[:6])
    for pos, token in enumerate(TOKENS[:6]):
        assert np.allclose(model.forward(token, pos), want[pos], rtol=2e-3, atol=2e-3), pos


# ---- 3. llama-exported Phi-4 GGUF (like unsloth/phi-4-GGUF) + HF phi3 config.json


@pytest.mark.parametrize("dtype", ["float32", "int8"])
@pytest.mark.parametrize("shared", [False, True])
def test_llama_arch_phi4_gguf_with_hf_phi3_config_converts_and_matches_reference(dtype: str, shared: bool) -> None:
    """Unsloth's phi-4-GGUF exports general.architecture='llama' with unfused & turned q/k + unfused gate/up,
    while microsoft/phi-4's config.json has model_type='phi3' (partial_rotary_factor=1.0)."""
    tensors, config = phi3_model(rotary=1.0, shared=shared, theta=250000.0, eps=1e-5)
    raw, recon = _phi3_hf_to_gguf(
        tensors, config, arch="llama", unfused_qkv=True, unfused_ffn=True, turn_qk=True
    )
    conv = _feed_gguf_with_original(raw, config, dtype=dtype)
    expected = _safetensors_conversion(recon, config, dtype=dtype)
    assert bytes(conv.checkpoint) == bytes(expected.checkpoint)
    assert conv.options == expected.options
    assert conv.options["arch"] == "phi3"
    if dtype == "float32":
        opts = {k: v for k, v in conv.options.items() if k != "template"}
        model = Llama(bytes(conv.checkpoint), conv.tokenizer, **opts)
        want = _naive_phi3_logits(recon, config, TOKENS)
        for pos, token in enumerate(TOKENS):
            assert np.allclose(model.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4), pos


def test_llama_arch_phi4_gguf_kept_blocks_mode() -> None:
    tensors, config = phi3_model(dim=256, hidden_dim=256, n_heads=8, n_kv_heads=4, rotary=1.0, shared=False, theta=250000.0, eps=1e-5)
    raw, recon = _phi3_hf_to_gguf(
        tensors, config, arch="llama", unfused_qkv=True, unfused_ffn=True, turn_qk=True, matrices=blocks_of("Q4_K")
    )
    conv = _feed_gguf_with_original(raw, config, dtype="int8", blocks=True)
    assert conv.options["arch"] == "phi3"
    assert conv.options.get("kinds") is not None
    opts = {k: v for k, v in conv.options.items() if k != "template"}
    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **opts)
    want = _naive_phi3_logits(recon, config, TOKENS[:6])
    for pos, token in enumerate(TOKENS[:6]):
        assert np.allclose(model.forward(token, pos), want[pos], rtol=2e-3, atol=2e-3), pos


# ---- 4. gguf_agrees validation contracts


def _phi4_14b_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """Representative unsloth/phi-4-GGUF (llama) own config and microsoft/phi-4 (phi3) HF config."""
    own_llama = {
        "model_type": "llama",
        "hidden_size": 5120,
        "intermediate_size": 17920,
        "num_hidden_layers": 40,
        "num_attention_heads": 40,
        "num_key_value_heads": 10,
        "max_position_embeddings": 16384,
        "rope_theta": 250000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "head_dim": 128,
    }
    hf_phi4 = {
        "model_type": "phi3",
        "hidden_size": 5120,
        "intermediate_size": 17920,
        "num_hidden_layers": 40,
        "num_attention_heads": 40,
        "num_key_value_heads": 10,
        "max_position_embeddings": 16384,
        "original_max_position_embeddings": 16384,
        "partial_rotary_factor": 1.0,
        "rope_theta": 250000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
        "vocab_size": 100352,
    }
    return normalize(own_llama), normalize(hf_phi4)


def test_gguf_agrees_accepts_llama_gguf_with_phi4_phi3_config() -> None:
    own, cfg = _phi4_14b_pair()
    gguf_agrees(own, cfg)


def test_gguf_agrees_accepts_phi3_gguf_with_phi3_config() -> None:
    _, cfg = _phi4_14b_pair()
    own_phi3 = normalize({**cfg, "partial_rotary_factor": 0.75})
    cfg_partial = normalize({**cfg, "partial_rotary_factor": 0.75})
    gguf_agrees(own_phi3, cfg_partial)


@pytest.mark.parametrize(
    "patch, expected_msg",
    [
        ({"hidden_size": 4096}, "hidden size"),
        ({"intermediate_size": 14336}, "intermediate size"),
        ({"num_hidden_layers": 32}, "number of layers"),
        ({"num_attention_heads": 32}, "number of heads"),
        ({"num_key_value_heads": 8}, "number of key-value heads"),
        ({"rope_theta": 10000.0}, "RoPE theta"),
        ({"rms_norm_eps": 1e-6}, "RMSNorm epsilon"),
        ({"partial_rotary_factor": 0.75, "rotary_pct": 0.75}, "number of rotated values of a head"),
    ],
)
def test_gguf_agrees_rejects_mismatched_llama_gguf_with_phi3_config(
    patch: dict[str, Any], expected_msg: str
) -> None:
    own, cfg = _phi4_14b_pair()
    with pytest.raises(ValueError, match=expected_msg):
        gguf_agrees(own, {**cfg, **patch})


def test_gguf_agrees_rejects_tied_llama_gguf_with_untied_phi3_config() -> None:
    own, cfg = _phi4_14b_pair()
    with pytest.raises(ValueError, match="classifier of its own"):
        gguf_agrees({**own, "tie_word_embeddings": True}, {**cfg, "tie_word_embeddings": False})


def test_gguf_agrees_rejects_reverse_phi3_gguf_with_llama_config() -> None:
    own_llama, hf_phi4 = _phi4_14b_pair()
    with pytest.raises(ValueError, match="architecture"):
        gguf_agrees(hf_phi4, own_llama)


def test_gguf_agrees_rejects_phi3_gguf_with_mismatched_rotary_dim() -> None:
    _, cfg = _phi4_14b_pair()
    own_phi3 = normalize({**cfg, "partial_rotary_factor": 1.0, "rotary_pct": None})
    cfg_partial = normalize({**cfg, "partial_rotary_factor": 0.75, "rotary_pct": None})
    with pytest.raises(ValueError, match="number of rotated values of a head"):
        gguf_agrees(own_phi3, cfg_partial)


# ---- 5. Boundary guards for phi3_gguf_config, phi3_prefix, and phi3_agrees


def test_phi3_gguf_config_and_prefix_guards() -> None:
    with pytest.raises(TypeError, match="callable"):
        phi3_gguf_config("not-callable", {})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        phi3_gguf_config(lambda k, d=None: d, [])  # type: ignore[arg-type]

    meta = {
        "embedding_length": 64,
        "feed_forward_length": 128,
        "block_count": 2,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "context_length": 2048,
        "rope.freq_base": 10000.0,
        "attention.layer_norm_rms_epsilon": 1e-5,
    }
    for bad_rot in (0, -4, 32, True):
        bad_meta = {**meta, "rope.dimension_count": bad_rot}
        with pytest.raises(ValueError, match="rope.dimension_count"):
            phi3_gguf_config(lambda k, d=None, m=bad_meta: m.get(k, d), {"output.weight": {}})

    assert phi3_prefix(None) == ""
    assert phi3_prefix({"model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.mlp.gate_up_proj.weight"}) == ""
    assert phi3_prefix({"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_up_proj.weight"}) == "unfused:qkv"
    assert phi3_prefix({"model.layers.0.self_attn.qkv_proj.weight", "model.layers.0.mlp.gate_proj.weight"}) == "unfused:ffn"
    assert phi3_prefix({"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"}) == "unfused:qkv,ffn"

    # phi3_agrees gracefully returns empty list when dims are missing rather than raising KeyError
    assert phi3_agrees({}, {}) == []
    assert llama2_convert.gguf_agrees is gguf_agrees
