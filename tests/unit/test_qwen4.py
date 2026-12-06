"""T841.1 unit tests for Qwen4 (`qwen4exp`) family registration and safe MTP tensor skipping."""

import struct

import numpy as np
from convert.conversion import Conversion
from convert.families import FAMILIES, GGUF
from convert.families.qwen4 import is_mtp_tensor
from convert.gguf import gguf_model, gguf_read


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, vtype: int, payload: bytes) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<I", vtype) + payload


def _build_qwen4exp_gguf(include_mtp: bool = True) -> bytes:
    """Build a minimal synthetic `qwen4exp` GGUF with 4 layers (3 DeltaNet + 1 full attn) and optional MTP tensors."""
    dim = 32
    vocab = 16
    n_layers = 8
    n_heads = 4
    n_kv = 2
    head_dim = 8
    experts = 4
    top_k = 2
    expert_dim = 16
    shared_dim = 16
    conv_k = 4
    key_heads = 2
    val_heads = 2
    key_dim = 8
    val_dim = 8
    kv_dim = n_kv * head_dim
    q_dim = n_heads * head_dim
    qkv_lin = 2 * key_heads * key_dim + val_heads * val_dim

    kv_items = [
        _pack_kv("general.architecture", 8, _pack_gguf_str("qwen4exp")),
        _pack_kv("qwen4exp.embedding_length", 4, struct.pack("<I", dim)),
        _pack_kv("qwen4exp.feed_forward_length", 4, struct.pack("<I", expert_dim)),
        _pack_kv("qwen4exp.block_count", 4, struct.pack("<I", n_layers)),
        _pack_kv("qwen4exp.attention.head_count", 4, struct.pack("<I", n_heads)),
        _pack_kv("qwen4exp.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        _pack_kv("qwen4exp.attention.key_length", 4, struct.pack("<I", head_dim)),
        _pack_kv("qwen4exp.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _pack_kv("qwen4exp.context_length", 4, struct.pack("<I", 64)),
        _pack_kv("qwen4exp.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        _pack_kv("qwen4exp.rope.dimension_count", 4, struct.pack("<I", head_dim // 2)),
        _pack_kv("qwen4exp.full_attention_interval", 4, struct.pack("<I", 4)),
        _pack_kv("qwen4exp.ssm.conv_kernel", 4, struct.pack("<I", conv_k)),
        _pack_kv("qwen4exp.ssm.state_size", 4, struct.pack("<I", key_dim)),
        _pack_kv("qwen4exp.ssm.group_count", 4, struct.pack("<I", key_heads)),
        _pack_kv("qwen4exp.ssm.time_step_rank", 4, struct.pack("<I", val_heads)),
        _pack_kv("qwen4exp.ssm.inner_size", 4, struct.pack("<I", val_heads * val_dim)),
        _pack_kv("qwen4exp.expert_count", 4, struct.pack("<I", experts)),
        _pack_kv("qwen4exp.expert_used_count", 4, struct.pack("<I", top_k)),
        _pack_kv("qwen4exp.expert_feed_forward_length", 4, struct.pack("<I", expert_dim)),
        _pack_kv("qwen4exp.expert_shared_feed_forward_length", 4, struct.pack("<I", shared_dim)),
        _pack_kv("tokenizer.ggml.model", 8, _pack_gguf_str("gpt2")),
        _pack_kv("tokenizer.ggml.pre", 8, _pack_gguf_str("qwen2")),
        _pack_kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, vocab) + b"".join(_pack_gguf_str(f"t{i}") for i in range(vocab))),
        _pack_kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
        _pack_kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        _pack_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]

    rng = np.random.default_rng(7)
    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_f32(name: str, shape: tuple[int, ...]):
        arr = (rng.standard_normal(shape, dtype=np.float32) * 0.05).astype(np.float32)
        tensors.append((name, 0, shape, arr.tobytes()))

    add_f32("token_embd.weight", (vocab, dim))
    add_f32("output_norm.weight", (dim,))
    add_f32("output.weight", (vocab, dim))

    for i in range(n_layers):
        p = f"blk.{i}."
        add_f32(p + "attn_norm.weight", (dim,))
        add_f32(p + "post_attention_norm.weight", (dim,))
        if (i + 1) % 4 == 0:
            add_f32(p + "attn_q.weight", (2 * q_dim, dim))
            add_f32(p + "attn_k.weight", (kv_dim, dim))
            add_f32(p + "attn_v.weight", (kv_dim, dim))
            add_f32(p + "attn_output.weight", (dim, q_dim))
            add_f32(p + "attn_q_norm.weight", (head_dim,))
            add_f32(p + "attn_k_norm.weight", (head_dim,))
        else:
            add_f32(p + "attn_qkv.weight", (qkv_lin, dim))
            add_f32(p + "attn_gate.weight", (val_heads * val_dim, dim))
            add_f32(p + "ssm_conv1d.weight", (qkv_lin, conv_k))
            add_f32(p + "ssm_dt.bias", (val_heads,))
            add_f32(p + "ssm_a", (val_heads,))
            add_f32(p + "ssm_beta.weight", (val_heads, dim))
            add_f32(p + "ssm_alpha.weight", (val_heads, dim))
            add_f32(p + "ssm_norm.weight", (val_dim,))
            add_f32(p + "ssm_out.weight", (dim, val_heads * val_dim))
        add_f32(p + "ffn_gate_inp.weight", (experts, dim))
        add_f32(p + "ffn_gate_exps.weight", (experts, expert_dim, dim))
        add_f32(p + "ffn_down_exps.weight", (experts, dim, expert_dim))
        add_f32(p + "ffn_up_exps.weight", (experts, expert_dim, dim))
        add_f32(p + "ffn_gate_shexp.weight", (shared_dim, dim))
        add_f32(p + "ffn_down_shexp.weight", (dim, shared_dim))
        add_f32(p + "ffn_up_shexp.weight", (shared_dim, dim))

    if include_mtp:
        # Include MTP tensors, including one with an unknown/unsupported ggml type (99), to prove safe skip
        tensors.append(("mtp.norm.weight", 0, (dim,), np.zeros(dim, dtype=np.float32).tobytes()))
        tensors.append(("blk.0.mtp_proj.weight", 99, (dim, dim), b"\x00" * 32))
        tensors.append(("nextn.eh_proj.weight", 99, (dim, dim), b"\x00" * 32))

    # Build binary GGUF
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for kv in kv_items:
        header += kv

    offset = 0
    for name, gtype, shape, payload in tensors:
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(shape))
        for d in reversed(shape):
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gtype, offset)
        offset += (len(payload) + 31) // 32 * 32

    pad = (32 - len(header) % 32) % 32
    header += b"\x00" * pad

    body = bytearray()
    for _, _, _, payload in tensors:
        body += payload
        rem = (32 - len(payload) % 32) % 32
        body += b"\x00" * rem

    return bytes(header + body)


def test_is_mtp_tensor():
    assert is_mtp_tensor("mtp.norm.weight")
    assert is_mtp_tensor("model.mtp.0.weight")
    assert is_mtp_tensor("blk.0.mtp_proj.weight")
    assert is_mtp_tensor("blk.3.mtp.norm.weight")
    assert is_mtp_tensor("nextn.eh_proj.weight")
    assert is_mtp_tensor("blk.1.nextn_proj.weight")
    assert not is_mtp_tensor("blk.0.ffn_gate_exps.weight")
    assert not is_mtp_tensor("token_embd.weight")


def test_qwen4exp_registered():
    assert "qwen4exp_text" in FAMILIES
    assert "qwen4exp" in FAMILIES
    assert "qwen4exp" in GGUF
    assert GGUF["qwen4exp"][0] == "qwen4exp_text"


def test_qwen4exp_gguf_skips_mtp_tensors():
    blob = _build_qwen4exp_gguf(include_mtp=True)
    metadata, tensors, base = gguf_read(blob)
    assert "mtp.norm.weight" in tensors
    assert "blk.0.mtp_proj.weight" in tensors

    header, cfg = gguf_model(metadata, tensors, base)
    assert cfg["model_type"] == "qwen4exp_text"
    assert not any("mtp" in k or "nextn" in k for k in header)

    conv = Conversion.from_gguf(blob, dtype="float32")
    assert conv.options["moe"]["experts"] == 4
    assert conv.options["moe"]["top_k"] == 2
    assert conv.options["moe"]["shared"] == 1
    assert conv.stream is not None
    conv.stream.feed(blob[base:])
    assert conv.stream.done == conv.stream.total
