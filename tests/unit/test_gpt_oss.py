"""T3007.4: Unit tests for OpenAI gpt-oss (`gpt_oss` / GGUF `gpt-oss`) family, GGUF mapping, and MXFP4 roundtrip."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from convert.config import check_config, normalize
from convert.conversion import Conversion
from convert.families import FAMILIES, GGUF, KNOWN_ARCHITECTURES, family_of, resolve_gguf_arch
from convert.gguf import gguf_agrees, gguf_model, gguf_read, gguf_weights
from convert.mxfp4 import pack_mxfp4_interleaved
from engine.model import Llama

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
GGML_F32 = 0
GGML_Q8_0 = 8
GGML_MXFP4 = 39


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
    """Pack float32 array whose last dim is a multiple of 32 into GGML Q8_0 blocks (2-byte f16 scale + 32 int8)."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    scales = np.max(np.abs(flat), axis=1) / np.float32(127.0)
    scales_f16 = scales.astype(np.float16)
    safe = np.where(scales_f16 == 0, np.float32(1.0), scales_f16.astype(np.float32))
    quants = np.clip(np.round(flat / safe[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    for s, q in zip(scales_f16, quants, strict=True):
        out += s.tobytes() + q.tobytes()
    return bytes(out)


def _build_synthetic_gpt_oss_gguf(
    *,
    dim: int = 64,
    expert_dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    vocab_size: int = 64,
    seq_len: int = 64,
    n_experts: int = 4,
    top_k: int = 2,
    sliding_window: int = 16,
    swiglu_limit: float = 7.0,
    expert_ggml_type: int = GGML_MXFP4,
    norm_tensor_name: str = "post_attention_norm",
    use_yarn: bool = True,
    seed: int = 30074,
) -> tuple[bytes, dict[str, Any]]:
    """Build a complete synthetic GGUF v3 file with `general.architecture == "gpt-oss"` and matching HF config."""
    rng = np.random.default_rng(seed)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "gpt-oss"),
        ("gpt-oss.block_count", 4, n_layers),
        ("gpt-oss.context_length", 4, seq_len),
        ("gpt-oss.embedding_length", 4, dim),
        ("gpt-oss.feed_forward_length", 4, expert_dim),
        ("gpt-oss.expert_feed_forward_length", 4, expert_dim),
        ("gpt-oss.expert_count", 4, n_experts),
        ("gpt-oss.expert_used_count", 4, top_k),
        ("gpt-oss.attention.head_count", 4, n_heads),
        ("gpt-oss.attention.head_count_kv", 4, n_kv_heads),
        ("gpt-oss.attention.key_length", 4, head_dim),
        ("gpt-oss.attention.value_length", 4, head_dim),
        ("gpt-oss.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("gpt-oss.attention.sliding_window", 4, sliding_window),
        ("gpt-oss.rope.freq_base", 6, 150000.0),
        ("gpt-oss.ffn.swiglu_limit", 6, swiglu_limit),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "gpt-2"),
        ("tokenizer.ggml.tokens", 9, (8, [f"w{i}" for i in range(vocab_size - 1)] + ["w0w1"])),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, ["w0 w1"])),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
    ]
    if use_yarn:
        metadata.extend([
            ("gpt-oss.rope.scaling.type", 8, "yarn"),
            ("gpt-oss.rope.scaling.factor", 6, 4.0),
            ("gpt-oss.rope.scaling.original_context_length", 4, seq_len // 4),
            ("gpt-oss.rope.scaling.yarn_beta_fast", 6, 32.0),
            ("gpt-oss.rope.scaling.yarn_beta_slow", 6, 1.0),
        ])

    def _rand(shape: tuple[int, ...], scale: float = 0.15) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def _encode_tensor(arr: np.ndarray, ggml_type: int) -> bytes:
        if ggml_type == GGML_F32:
            return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        if ggml_type == GGML_Q8_0:
            return _pack_q8_0(arr)
        if ggml_type == GGML_MXFP4:
            return pack_mxfp4_interleaved(arr)
        raise ValueError(f"Unsupported ggml_type {ggml_type}")

    # Collect (name, shape_row_major, ggml_type, payload_bytes)
    tensor_entries: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add(name: str, arr: np.ndarray, ggml_type: int = GGML_F32) -> None:
        tensor_entries.append((name, tuple(arr.shape), ggml_type, _encode_tensor(arr, ggml_type)))

    add("token_embd.weight", _rand((vocab_size, dim)), GGML_Q8_0)
    add("output_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
    add("output.weight", _rand((vocab_size, dim)), GGML_Q8_0)

    for layer in range(n_layers):
        p = f"blk.{layer}."
        add(p + "attn_norm.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + f"{norm_tensor_name}.weight", np.ones((dim,), dtype=np.float32), GGML_F32)
        add(p + "attn_q.weight", _rand((q_dim, dim)), GGML_Q8_0)
        add(p + "attn_q.bias", _rand((q_dim,), 0.05), GGML_F32)
        add(p + "attn_k.weight", _rand((kv_dim, dim)), GGML_Q8_0)
        add(p + "attn_k.bias", _rand((kv_dim,), 0.05), GGML_F32)
        add(p + "attn_v.weight", _rand((kv_dim, dim)), GGML_Q8_0)
        add(p + "attn_v.bias", _rand((kv_dim,), 0.05), GGML_F32)
        add(p + "attn_output.weight", _rand((dim, q_dim)), GGML_Q8_0)
        add(p + "attn_output.bias", _rand((dim,), 0.05), GGML_F32)
        add(p + "attn_sinks.weight", rng.uniform(-1.0, 1.5, size=(n_heads,)).astype(np.float32), GGML_F32)
        add(p + "ffn_gate_inp.weight", _rand((n_experts, dim)), GGML_F32)
        add(p + "ffn_gate_inp.bias", _rand((n_experts,), 0.05), GGML_F32)
        add(p + "ffn_gate_exps.weight", _rand((n_experts, expert_dim, dim)), expert_ggml_type)
        add(p + "ffn_gate_exps.bias", _rand((n_experts, expert_dim), 0.05), GGML_F32)
        add(p + "ffn_up_exps.weight", _rand((n_experts, expert_dim, dim)), expert_ggml_type)
        add(p + "ffn_up_exps.bias", _rand((n_experts, expert_dim), 0.05), GGML_F32)
        add(p + "ffn_down_exps.weight", _rand((n_experts, dim, expert_dim)), expert_ggml_type)
        add(p + "ffn_down_exps.bias", _rand((n_experts, dim), 0.05), GGML_F32)

    # Assemble GGUF v3 binary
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
        # GGUF stores dimensions in reverse (innermost first)
        dims_gguf = list(reversed(shape))
        header += _gguf_str(name)
        header += struct.pack("<I", len(dims_gguf))
        for d in dims_gguf:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ggml_type, off)

    head_pad = (-len(header)) % GGUF_ALIGN
    if head_pad:
        header += b"\x00" * head_pad

    hf_config: dict[str, Any] = {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "hidden_size": dim,
        "intermediate_size": expert_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_position_embeddings": seq_len,
        "attention_bias": True,
        "num_local_experts": n_experts,
        "experts_per_token": top_k,
        "swiglu_limit": swiglu_limit,
        "sliding_window": sliding_window,
        "layer_types": ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(n_layers)],
        "rms_norm_eps": 1e-5,
        "rope_theta": 150000.0,
        "tie_word_embeddings": False,
    }
    if use_yarn:
        hf_config["rope_scaling"] = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": seq_len // 4,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": False,
        }

    return bytes(header) + bytes(data), hf_config


def test_gpt_oss_family_registration_and_aliases() -> None:
    assert "gpt_oss" in FAMILIES
    assert FAMILIES["gpt_oss"].title == "gpt-oss"
    assert FAMILIES["gpt_oss"].arch == "gpt_oss"
    assert FAMILIES["gpt_oss"].gguf == "gpt-oss"
    assert "gpt-oss" in GGUF
    assert GGUF["gpt-oss"][0] == "gpt_oss"
    assert KNOWN_ARCHITECTURES["GptOssForCausalLM"] == "gpt_oss"
    assert resolve_gguf_arch("gpt-oss") == "gpt-oss"
    assert resolve_gguf_arch("gpt_oss") == "gpt-oss"
    assert resolve_gguf_arch("gptoss") == "gpt-oss"
    assert family_of({"model_type": "gpt_oss"}) is FAMILIES["gpt_oss"]


def test_gpt_oss_20b_hf_config_normalization_and_validation() -> None:
    """Validate real `openai/gpt-oss-20b` config.json shape, YaRN, MoE, and alternating sliding window."""
    cfg_20b: dict[str, Any] = {
        "model_type": "gpt_oss",
        "architectures": ["GptOssForCausalLM"],
        "num_hidden_layers": 24,
        "hidden_size": 2880,
        "intermediate_size": 2880,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": 201088,
        "max_position_embeddings": 131072,
        "attention_bias": True,
        "num_local_experts": 32,
        "experts_per_token": 4,
        "swiglu_limit": 7.0,
        "sliding_window": 128,
        "layer_types": ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(24)],
        "rms_norm_eps": 1e-5,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": False,
        },
        "tie_word_embeddings": False,
    }
    norm = normalize(cfg_20b)
    assert normalize(norm) == norm  # idempotent
    check_config(norm)

    family = family_of(norm)
    moe = family.form["moe"](norm)
    assert moe["experts"] == 32
    assert moe["top_k"] == 4
    assert moe["expert_dim"] == 2880
    assert moe["router_bias"] is True
    assert moe["expert_bias"] is True
    assert moe["swiglu_limit"] == 7.0
    assert family.form["attn_sinks"](norm) is True

    opts = family.options(norm)
    assert opts["local"] == {
        "layers": list(range(0, 24, 2)),
        "window": 128,
        "rope_theta": 150000.0,
    }


def test_gpt_oss_gguf_metadata_and_tensor_mapping_complete() -> None:
    raw, hf_config = _build_synthetic_gpt_oss_gguf(n_layers=2, expert_ggml_type=GGML_MXFP4)
    metadata, tensors, base = gguf_read(raw)
    # 3 global + 2 * 19 per-layer = 41 tensors
    assert len(tensors) == 3 + 2 * 19

    header, own = gguf_model(metadata, tensors, base, file_size=len(raw))
    # Every single GGUF tensor must be mapped (zero unmapped tensors)
    mapped_count = sum(1 for k in header if k != "__metadata__")
    assert mapped_count == len(tensors)

    assert own["model_type"] == "gpt_oss"
    assert own["num_experts"] == 4
    assert own["num_experts_per_tok"] == 2
    assert own["moe_intermediate_size"] == 64
    assert own["sliding_window"] == 16
    assert own["swiglu_limit"] == 7.0
    assert own["attn_sinks"] is True
    assert own["layer_types"] == ["sliding_attention", "full_attention"]
    assert own["rope_scaling"]["type"] == "yarn"
    assert own["rope_scaling"]["truncate"] is False

    # Verify all critical tensor names and MXFP4 dtype
    assert header["model.layers.0.self_attn.sinks"]["shape"] == [4]
    assert header["model.layers.0.self_attn.o_proj.bias"]["shape"] == [64]
    assert header["model.layers.0.post_attention_layernorm.weight"]["shape"] == [64]
    assert header["model.layers.0.mlp.gate.bias"]["shape"] == [4]
    assert header["model.layers.0.mlp.experts.gate_proj.weight"]["dtype"] == "MXFP4"
    assert header["model.layers.0.mlp.experts.up_proj.weight"]["dtype"] == "MXFP4"
    assert header["model.layers.0.mlp.experts.down_proj.weight"]["dtype"] == "MXFP4"
    assert header["model.layers.0.mlp.experts.gate_proj.bias"]["shape"] == [4, 64]

    # Verify gguf_agrees and gguf_weights succeed against matching HF config.json
    gguf_agrees(normalize(own), normalize(hf_config))
    weights_header_json, weights_base = gguf_weights(raw, json.dumps(hf_config), file_size=len(raw))
    assert weights_base == base
    assert len(json.loads(weights_header_json)) == len(tensors)


@pytest.mark.parametrize("norm_name", ["post_attention_norm", "ffn_norm"])
def test_gpt_oss_gguf_conversion_and_forward_roundtrip(norm_name: str) -> None:
    """End-to-end Conversion.from_gguf -> Llama.forward() with both widened float32 and kept MXFP4 blocks."""
    raw, _ = _build_synthetic_gpt_oss_gguf(
        n_layers=2,
        expert_ggml_type=GGML_MXFP4,
        norm_tensor_name=norm_name,
    )

    # 1. Widened float32 reference conversion (blocks=False)
    conv_f32 = Conversion.from_gguf(raw, dtype="float32", max_seq_len=32, blocks=False)
    conv_f32.feed(raw[conv_f32.base :])
    conv_f32.finish()

    opts_f32 = conv_f32.options
    assert opts_f32["arch"] == "gpt_oss"
    assert opts_f32["bias"] is True
    assert opts_f32["attn_sinks"] is True
    assert opts_f32["moe"]["experts"] == 4
    assert opts_f32["moe"]["top_k"] == 2
    assert opts_f32["moe"]["router_bias"] is True
    assert opts_f32["moe"]["expert_bias"] is True
    assert opts_f32["moe"]["swiglu_limit"] == 7.0
    assert opts_f32["local"] == {"layers": [0], "window": 16, "rope_theta": 150000.0}

    llama_opts_f32 = {k: v for k, v in opts_f32.items() if k != "template"}
    model_f32 = Llama(bytes(conv_f32.checkpoint), bytes(conv_f32.tokenizer), **llama_opts_f32)
    assert model_f32.bo is not None
    assert model_f32.attn_sinks is not None
    assert model_f32.moe_router_bias is not None
    assert model_f32.moe_b1 is not None and model_f32.moe_b2 is not None and model_f32.moe_b3 is not None

    logits_f32 = [model_f32.forward(tok, pos).copy() for pos, tok in enumerate((1, 5, 12))]
    for lg in logits_f32:
        assert lg.shape == (64,)
        assert np.all(np.isfinite(lg))

    # 2. Native kept blocks conversion (blocks=True): MXFP4 expert weights stay MXFP4 natively
    conv_kept = Conversion.from_gguf(raw, dtype="int8", max_seq_len=32, blocks=True)
    conv_kept.feed(raw[conv_kept.base :])
    conv_kept.finish()

    opts_kept = conv_kept.options
    assert opts_kept["arch"] == "gpt_oss"
    assert opts_kept["attn_sinks"] is True
    assert opts_kept["kinds"]["moe_w1"] == "MXFP4"
    assert opts_kept["kinds"]["moe_w2"] == "MXFP4"
    assert opts_kept["kinds"]["moe_w3"] == "MXFP4"

    llama_opts_kept = {k: v for k, v in opts_kept.items() if k != "template"}
    model_kept = Llama(bytes(conv_kept.checkpoint), bytes(conv_kept.tokenizer), **llama_opts_kept)
    logits_kept = [model_kept.forward(tok, pos).copy() for pos, tok in enumerate((1, 5, 12))]

    # Kept Q8_0 + MXFP4 forward must match widened float32 forward tightly
    for lg_f32, lg_kept in zip(logits_f32, logits_kept, strict=True):
        assert np.all(np.isfinite(lg_kept))
        np.testing.assert_allclose(lg_kept, lg_f32, rtol=1e-4, atol=1e-4)


def test_gpt_oss_gguf_dense_quantized_roundtrip() -> None:
    """Verify Q8_0 expert weights convert and run through Llama.forward() cleanly too."""
    raw, _ = _build_synthetic_gpt_oss_gguf(n_layers=2, expert_ggml_type=GGML_Q8_0, use_yarn=False)
    conv = Conversion.from_gguf(raw, dtype="int8", max_seq_len=32, blocks=False)
    conv.feed(raw[conv.base :])
    conv.finish()

    llama_opts = {k: v for k, v in conv.options.items() if k != "template"}
    model = Llama(bytes(conv.checkpoint), bytes(conv.tokenizer), **llama_opts)
    logits = model.forward(1, 0)
    assert logits.shape == (64,)
    assert np.all(np.isfinite(logits))


def test_hf_gpt_oss_20b_q4_not_in_unconvertible() -> None:
    """Verify `hf-gpt-oss-20b-q4` has been removed from UNCONVERTIBLE in tests/eval/format_check.py."""
    source = Path(__file__).resolve().parents[1] / "eval" / "format_check.py"
    text = source.read_text(encoding="utf-8")
    assert '"hf-gpt-oss-20b-q4"' not in text
