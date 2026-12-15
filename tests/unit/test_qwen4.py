"""T841.1, T3009.1 unit tests for Qwen4 (`qwen4exp` / `qwen4_moe`) converter foundation."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from convert.config import normalize
from convert.conversion import Conversion
from convert.families import FAMILIES, GGUF, KNOWN_ARCHITECTURES, resolve_gguf_arch
from convert.families.qwen4 import is_mtp_tensor, qwen4_gguf_config
from convert.gguf import gguf_model, gguf_read, gguf_weights


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, vtype: int, payload: bytes) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<I", vtype) + payload


def _pack_i32_array(values: list[int]) -> bytes:
    return struct.pack("<IQ", 5, len(values)) + struct.pack(f"<{len(values)}i", *values)


def _pack_u64_array(values: list[int]) -> bytes:
    return struct.pack("<IQ", 10, len(values)) + struct.pack(f"<{len(values)}Q", *values)


def _build_qwen4exp_gguf(
    *,
    include_mtp: bool = True,
    nextn_layers: int = 0,
    fused_linear_attn: bool = False,
    key_heads: int = 2,
    val_heads: int = 2,
    real_qwen4_meta: bool = False,
    seed: int = 7,
) -> bytes:
    """Build a minimal synthetic `qwen4exp` GGUF with 8 main layers (6 DeltaNet + 2 full attn) and optional MTP/fused tensors."""
    dim = 32
    vocab = 16
    n_layers = 8
    block_count = n_layers + nextn_layers
    n_heads = 4
    n_kv = 2
    head_dim = 8
    experts = 4
    top_k = 2
    expert_dim = 16
    shared_dim = 16
    conv_k = 4
    key_dim = 8
    val_dim = 8
    kv_dim = n_kv * head_dim
    q_dim = n_heads * head_dim
    qkv_lin = 2 * key_heads * key_dim + val_heads * val_dim
    z_lin = val_heads * val_dim

    kv_items = [
        _pack_kv("general.architecture", 8, _pack_gguf_str("qwen4exp")),
        _pack_kv("qwen4exp.embedding_length", 4, struct.pack("<I", dim)),
        _pack_kv("qwen4exp.feed_forward_length", 4, struct.pack("<I", expert_dim)),
        _pack_kv("qwen4exp.block_count", 4, struct.pack("<I", block_count)),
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

    if nextn_layers > 0:
        kv_items.append(_pack_kv("qwen4exp.nextn_predict_layers", 4, struct.pack("<I", nextn_layers)))

    if real_qwen4_meta:
        kv_items.extend([
            _pack_kv("qwen4exp.attention.indexer.head_count", 4, struct.pack("<I", 4)),
            _pack_kv("qwen4exp.attention.indexer.key_length", 4, struct.pack("<I", 128)),
            _pack_kv("qwen4exp.attention.indexer.top_k", 4, struct.pack("<I", 2048)),
            _pack_kv("qwen4exp.attention.compress_ratios", 9, _pack_i32_array([0, 0, 0, 4, 0, 0, 0, 4])),
            _pack_kv("qwen4exp.hyper_connection.count", 4, struct.pack("<I", 4)),
            _pack_kv("qwen4exp.hyper_connection.low_rank", 4, struct.pack("<I", 256)),
            _pack_kv("qwen4exp.embedding_length_per_layer_input", 4, struct.pack("<I", 128)),
            _pack_kv("qwen4exp.ple.layers", 9, _pack_i32_array([1])),
            _pack_kv("qwen4exp.ple.ngram_size", 4, struct.pack("<I", 3)),
            _pack_kv("qwen4exp.ple.conv_kernel", 4, struct.pack("<I", 4)),
            _pack_kv("qwen4exp.ple.heads_per_ngram", 4, struct.pack("<I", 8)),
            _pack_kv("qwen4exp.ple.head_vocab_sizes", 9, _pack_i32_array([10000019, 10000079])),
            _pack_kv("qwen4exp.ple.head_offsets", 9, _pack_i32_array([0, 10000019])),
            _pack_kv("qwen4exp.ple.layer_multipliers", 9, _pack_u64_array([23703573157769, 20109073645365])),
            _pack_kv("qwen4exp.ple.eos_token_id", 4, struct.pack("<I", 2)),
            _pack_kv("qwen4exp.ple.image_token_id", 4, struct.pack("<I", 15)),
        ])

    rng = np.random.default_rng(seed)
    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def gen_f32(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape, dtype=np.float32) * 0.05).astype(np.float32)

    def add_arr(name: str, arr: np.ndarray) -> None:
        tensors.append((name, 0, tuple(arr.shape), arr.tobytes()))

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        add_arr(name, gen_f32(shape))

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
            qkv_arr = gen_f32((qkv_lin, dim))
            gate_arr = gen_f32((z_lin, dim))
            beta_arr = gen_f32((val_heads, dim))
            alpha_arr = gen_f32((val_heads, dim))
            if fused_linear_attn:
                add_arr(p + "attn_qkv_gate.weight", np.concatenate([qkv_arr, gate_arr], axis=0))
                add_arr(p + "ssm_beta_alpha.weight", np.concatenate([beta_arr, alpha_arr], axis=0))
            else:
                add_arr(p + "attn_qkv.weight", qkv_arr)
                add_arr(p + "attn_gate.weight", gate_arr)
                add_arr(p + "ssm_beta.weight", beta_arr)
                add_arr(p + "ssm_alpha.weight", alpha_arr)
            add_f32(p + "ssm_conv1d.weight", (qkv_lin, conv_k))
            add_f32(p + "ssm_dt.bias", (val_heads,))
            add_f32(p + "ssm_a", (val_heads,))
            add_f32(p + "ssm_norm.weight", (val_dim,))
            add_f32(p + "ssm_out.weight", (dim, val_heads * val_dim))
        add_f32(p + "ffn_gate_inp.weight", (experts, dim))
        add_f32(p + "ffn_gate_exps.weight", (experts, expert_dim, dim))
        add_f32(p + "ffn_down_exps.weight", (experts, dim, expert_dim))
        add_f32(p + "ffn_up_exps.weight", (experts, expert_dim, dim))
        add_f32(p + "ffn_gate_shexp.weight", (shared_dim, dim))
        add_f32(p + "ffn_down_shexp.weight", (dim, shared_dim))
        add_f32(p + "ffn_up_shexp.weight", (shared_dim, dim))

    if nextn_layers > 0:
        for extra in range(nextn_layers):
            blk = n_layers + extra
            # Include both dot-separated nextn.* and standard blk.<N>.* tensors (including unsupported ggml type 99)
            tensors.append((f"blk.{blk}.nextn.eh_proj.weight", 99, (dim, dim), b"\x00" * 32))
            tensors.append((f"blk.{blk}.nextn.enorm.weight", 0, (dim,), np.zeros(dim, dtype=np.float32).tobytes()))
            tensors.append((f"blk.{blk}.attn_q.weight", 99, (2 * q_dim, dim), b"\x00" * 32))
            tensors.append((f"blk.{blk}.ffn_gate_exps.weight", 0, (experts, expert_dim, dim), np.zeros((experts, expert_dim, dim), dtype=np.float32).tobytes()))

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
    assert is_mtp_tensor("blk.40.nextn.eh_proj.weight")
    assert is_mtp_tensor("blk.40.nextn.enorm.weight")
    assert is_mtp_tensor("blk.40.attn_q.weight", num_hidden_layers=40)
    assert is_mtp_tensor("blk.41.ffn_gate_exps.weight", num_hidden_layers=40)
    assert not is_mtp_tensor("blk.39.attn_q.weight", num_hidden_layers=40)
    assert not is_mtp_tensor("blk.40.attn_q.weight")
    assert not is_mtp_tensor("blk.0.ffn_gate_exps.weight")
    assert not is_mtp_tensor("token_embd.weight")


def test_qwen4exp_and_qwen4_moe_registered():
    assert "qwen4exp_text" in FAMILIES
    assert "qwen4exp" in FAMILIES
    assert "qwen4_moe_text" in FAMILIES
    assert "qwen4_moe" in FAMILIES
    assert "qwen4exp" in GGUF
    assert GGUF["qwen4exp"][0] == "qwen4exp_text"
    assert resolve_gguf_arch("qwen4_moe") == "qwen4exp"
    assert resolve_gguf_arch("qwen4_moe_text") == "qwen4exp"
    assert KNOWN_ARCHITECTURES["Qwen4MoeForConditionalGeneration"] == "qwen4_moe"
    assert KNOWN_ARCHITECTURES["Qwen4MoeForCausalLM"] == "qwen4_moe_text"


def test_qwen4_moe_text_config_unwrapping_and_gguf_agrees():
    blob = _build_qwen4exp_gguf(include_mtp=True, nextn_layers=1, fused_linear_attn=True, key_heads=2, val_heads=4, real_qwen4_meta=True)
    hf_config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 32,
            "num_hidden_layers": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "vocab_size": 16,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "tie_word_embeddings": False,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "rope_type": "default",
            },
        },
    }

    norm = normalize(hf_config)
    assert norm["model_type"] == "qwen4exp_text"
    assert norm["num_hidden_layers"] == 8
    assert norm["rope_theta"] == 10000.0
    assert norm["rotary_pct"] == 0.5

    norm_text = normalize(hf_config["text_config"])
    assert norm_text["model_type"] == "qwen4exp_text"

    norm_exp = normalize({**hf_config, "model_type": "qwen4exp"})
    assert norm_exp["model_type"] == "qwen4exp_text"

    # gguf_weights() runs gguf_model() + gguf_agrees(normalize(own), normalize(original))
    header_json, base = gguf_weights(blob, json.dumps(hf_config), file_size=len(blob))
    header = json.loads(header_json)
    assert base > 0
    assert "model.layers.0.linear_attn.in_proj_qkv.weight" in header
    assert "model.layers.0.linear_attn.in_proj_z.weight" in header
    assert "model.layers.0.linear_attn.in_proj_b.weight" in header
    assert "model.layers.0.linear_attn.in_proj_a.weight" in header
    assert not any(k.startswith("model.layers.8.") for k in header)


def test_qwen4exp_real_metadata_schema_and_nextn_layer_count():
    blob = _build_qwen4exp_gguf(include_mtp=True, nextn_layers=1, real_qwen4_meta=True)
    metadata, tensors, base = gguf_read(blob)
    assert metadata["qwen4exp.block_count"] == 9
    assert metadata["qwen4exp.nextn_predict_layers"] == 1
    assert "blk.8.nextn.eh_proj.weight" in tensors
    assert "blk.8.attn_q.weight" in tensors

    header, cfg = gguf_model(metadata, tensors, base, file_size=len(blob))
    assert cfg["model_type"] == "qwen4exp_text"
    assert cfg["num_hidden_layers"] == 8
    assert cfg["mtp_num_hidden_layers"] == 1
    assert cfg["sparse_attn"] == {"index_heads": 4, "index_dim": 128, "block_size": 4, "top_blocks": 2048}
    assert cfg["gated_residual"] == {"streams": 4, "rank": 256}
    assert cfg["ple"] == {
        "ngram_size": 3,
        "layers": [1],
        "conv_kernel": 4,
        "heads_per_ngram": 8,
        "embed_dim": 128,
        "head_vocab_sizes": [10000019, 10000079],
        "head_offsets": [0, 10000019],
        "layer_multipliers": [23703573157769, 20109073645365],
        "eos_token_id": 2,
        "image_token_id": 15,
    }
    assert not any(k.startswith("model.layers.8.") or "mtp" in k or "nextn" in k for k in header)

    conv = Conversion.from_gguf(blob, dtype="float32")
    assert conv.stream is not None
    conv.stream.feed(blob[base:])
    assert conv.stream.done == conv.stream.total


def test_qwen4exp_rejects_block_count_le_nextn():
    meta: dict[str, Any] = {
        "block_count": 1,
        "nextn_predict_layers": 1,
        "embedding_length": 32,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "feed_forward_length": 16,
        "context_length": 64,
        "rope.freq_base": 10000.0,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.key_length": 8,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": 16,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 8,
        "ssm.group_count": 2,
        "ssm.time_step_rank": 2,
        "ssm.inner_size": 16,
        "full_attention_interval": 4,
    }
    with pytest.raises(ValueError, match="block_count"):
        qwen4_gguf_config(lambda k, d=None: meta.get(k, d), {})


@pytest.mark.parametrize(("key_heads", "val_heads"), [(2, 2), (2, 4)])
def test_qwen4exp_fused_linear_attn_split_matches_unfused_bit_exact(key_heads: int, val_heads: int):
    unfused_blob = _build_qwen4exp_gguf(
        include_mtp=False,
        nextn_layers=0,
        fused_linear_attn=False,
        key_heads=key_heads,
        val_heads=val_heads,
        seed=42,
    )
    fused_blob = _build_qwen4exp_gguf(
        include_mtp=True,
        nextn_layers=1,
        fused_linear_attn=True,
        key_heads=key_heads,
        val_heads=val_heads,
        real_qwen4_meta=True,
        seed=42,
    )

    meta_f, tensors_f, base_f = gguf_read(fused_blob)
    header_f, _ = gguf_model(meta_f, tensors_f, base_f, file_size=len(fused_blob))
    qkv_entry = header_f["model.layers.0.linear_attn.in_proj_qkv.weight"]
    z_entry = header_f["model.layers.0.linear_attn.in_proj_z.weight"]
    b_entry = header_f["model.layers.0.linear_attn.in_proj_b.weight"]
    a_entry = header_f["model.layers.0.linear_attn.in_proj_a.weight"]

    qkv_rows = 2 * key_heads * 8 + val_heads * 8
    z_rows = val_heads * 8
    assert qkv_entry["shape"] == [qkv_rows, 32]
    assert z_entry["shape"] == [z_rows, 32]
    assert qkv_entry["data_offsets"][1] == z_entry["data_offsets"][0]
    assert b_entry["shape"] == [val_heads, 32]
    assert a_entry["shape"] == [val_heads, 32]
    assert b_entry["data_offsets"][1] == a_entry["data_offsets"][0]
    if val_heads > key_heads:
        assert "tiled" in qkv_entry and "tiled" in z_entry
        assert "tiled" in b_entry and "tiled" in a_entry
    else:
        assert "tiled" not in qkv_entry and "tiled" not in z_entry

    conv_u = Conversion.from_gguf(unfused_blob, dtype="float32")
    assert conv_u.stream is not None
    conv_u.stream.feed(unfused_blob[conv_u.base :])
    assert conv_u.stream.done == conv_u.stream.total

    conv_f = Conversion.from_gguf(fused_blob, dtype="float32")
    assert conv_f.stream is not None
    conv_f.stream.feed(fused_blob[conv_f.base :])
    assert conv_f.stream.done == conv_f.stream.total

    assert bytes(conv_f.stream.out) == bytes(conv_u.stream.out)


def test_qwen4exp_fused_linear_attn_rejects_bad_row_count():
    blob = _build_qwen4exp_gguf(fused_linear_attn=True, key_heads=2, val_heads=2)
    metadata, tensors, base = gguf_read(blob)
    bad_tensors = dict(tensors)
    bad_tensors["blk.0.attn_qkv_gate.weight"] = {**tensors["blk.0.attn_qkv_gate.weight"], "shape": [10, 32]}
    with pytest.raises(ValueError, match="attn_qkv_gate.weight"):
        gguf_model(metadata, bad_tensors, base)

    bad_tensors2 = dict(tensors)
    bad_tensors2["blk.0.ssm_beta_alpha.weight"] = {**tensors["blk.0.ssm_beta_alpha.weight"], "shape": [6, 32]}
    with pytest.raises(ValueError, match="ssm_beta_alpha.weight"):
        gguf_model(metadata, bad_tensors2, base)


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
