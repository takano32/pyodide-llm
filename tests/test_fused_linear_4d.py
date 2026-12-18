"""T3059 unit tests for 4D/3D fused linear-attention GGUF tensors and OCR/multimodal layer-count handling."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from convert.config import normalize
from convert.conversion import Conversion
from convert.gguf import gguf_agrees, gguf_model, gguf_read, gguf_weights
from convert.gguf_mapping import _normalize_fused_2d_shape
from convert.stream import Kept, Stream


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, vtype: int, payload: bytes) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<I", vtype) + payload


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Pack float32 array (last dim multiple of 32) into GGML Q8_0 blocks (2-byte f16 scale + 32 int8)."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    scales = np.max(np.abs(flat), axis=1) / 127.0
    scales_safe = np.where(scales == 0.0, 1.0, scales)
    qs = np.clip(np.round(flat / scales_safe[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    for s, q in zip(scales.astype(np.float16), qs, strict=True):
        out += struct.pack("<e", float(s))
        out += q.tobytes()
    return bytes(out)


def _build_qwen35_gguf(
    *,
    num_layers: int = 4,
    extra_blocks: int = 0,
    nextn_layers: int | None = None,
    fused_prefix_dims: tuple[int, ...] | None = None,
    key_heads: int = 2,
    val_heads: int = 4,
    dim: int = 32,
    ffn_dim: int = 64,
    vocab: int = 64,
    q8_0_fused: bool = False,
    seed: int = 17,
) -> tuple[bytes, dict[str, Any]]:
    """Build a minimal valid Qwen3.5 GGUF binary and matching HF `qwen3_5` (VL/OCR) config.json."""
    rng = np.random.default_rng(seed)
    n_heads = 2
    n_kv_heads = 2
    head_dim = 16
    rotary_dim = 4
    key_dim = 8
    val_dim = 8
    conv_k = 4
    full_interval = 4
    total_blocks = num_layers + extra_blocks

    kv_items = [
        _pack_kv("general.architecture", 8, _pack_gguf_str("qwen35")),
        _pack_kv("general.alignment", 4, struct.pack("<I", 32)),
        _pack_kv("qwen35.block_count", 4, struct.pack("<I", total_blocks)),
        _pack_kv("qwen35.context_length", 4, struct.pack("<I", 256)),
        _pack_kv("qwen35.embedding_length", 4, struct.pack("<I", dim)),
        _pack_kv("qwen35.feed_forward_length", 4, struct.pack("<I", ffn_dim)),
        _pack_kv("qwen35.attention.head_count", 4, struct.pack("<I", n_heads)),
        _pack_kv("qwen35.attention.head_count_kv", 4, struct.pack("<I", n_kv_heads)),
        _pack_kv("qwen35.attention.key_length", 4, struct.pack("<I", head_dim)),
        _pack_kv("qwen35.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _pack_kv("qwen35.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        _pack_kv("qwen35.rope.dimension_count", 4, struct.pack("<I", rotary_dim)),
        _pack_kv("qwen35.full_attention_interval", 4, struct.pack("<I", full_interval)),
        _pack_kv("qwen35.ssm.conv_kernel", 4, struct.pack("<I", conv_k)),
        _pack_kv("qwen35.ssm.state_size", 4, struct.pack("<I", key_dim)),
        _pack_kv("qwen35.ssm.group_count", 4, struct.pack("<I", key_heads)),
        _pack_kv("qwen35.ssm.time_step_rank", 4, struct.pack("<I", val_heads)),
        _pack_kv("qwen35.ssm.inner_size", 4, struct.pack("<I", val_heads * val_dim)),
        _pack_kv("tokenizer.ggml.model", 8, _pack_gguf_str("gpt2")),
        _pack_kv("tokenizer.ggml.pre", 8, _pack_gguf_str("qwen2")),
        _pack_kv(
            "tokenizer.ggml.tokens",
            9,
            struct.pack("<IQ", 8, vocab) + b"".join(_pack_gguf_str(f"tok{i}") for i in range(vocab)),
        ),
        _pack_kv(
            "tokenizer.ggml.token_type",
            9,
            struct.pack("<IQ", 5, vocab) + struct.pack(f"<{vocab}i", *([1] * vocab)),
        ),
        _pack_kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
        _pack_kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        _pack_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]
    if nextn_layers is not None:
        kv_items.append(_pack_kv("qwen35.nextn_predict_layers", 4, struct.pack("<I", nextn_layers)))

    tensors_list: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, arr: np.ndarray, shape_override: tuple[int, ...] | None = None) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors_list.append((name, shape_override or a.shape, 0, a.tobytes()))

    def add_fused(name: str, arr: np.ndarray, shape_override: tuple[int, ...]) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if q8_0_fused:
            tensors_list.append((name, shape_override, 8, _quantize_q8_0(a)))
        else:
            tensors_list.append((name, shape_override, 0, a.tobytes()))

    def rand(shape: tuple[int, ...]) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32) * 0.05

    add_f32("token_embd.weight", rand((vocab, dim)))
    add_f32("output_norm.weight", np.ones((dim,), dtype=np.float32))
    add_f32("output.weight", rand((vocab, dim)))

    qkv_rows = 2 * key_heads * key_dim + val_heads * val_dim
    z_rows = val_heads * val_dim

    for layer_idx in range(total_blocks):
        p = f"blk.{layer_idx}."
        add_f32(p + "attn_norm.weight", np.ones((dim,), dtype=np.float32))
        add_f32(p + "post_attention_norm.weight", np.ones((dim,), dtype=np.float32))
        if (layer_idx + 1) % full_interval == 0:
            add_f32(p + "attn_q.weight", rand((2 * n_heads * head_dim, dim)))
            add_f32(p + "attn_k.weight", rand((n_kv_heads * head_dim, dim)))
            add_f32(p + "attn_v.weight", rand((n_kv_heads * head_dim, dim)))
            add_f32(p + "attn_output.weight", rand((dim, n_heads * head_dim)))
            add_f32(p + "attn_q_norm.weight", np.ones((head_dim,), dtype=np.float32))
            add_f32(p + "attn_k_norm.weight", np.ones((head_dim,), dtype=np.float32))
        else:
            qkv_arr = rand((qkv_rows, dim))
            gate_arr = rand((z_rows, dim))
            beta_arr = rand((val_heads, dim))
            alpha_arr = rand((val_heads, dim))
            if fused_prefix_dims is not None:
                fused_qkv_gate = np.concatenate([qkv_arr, gate_arr], axis=0)
                fused_beta_alpha = np.concatenate([beta_arr, alpha_arr], axis=0)
                add_fused(
                    p + "attn_qkv_gate.weight",
                    fused_qkv_gate,
                    (*fused_prefix_dims, qkv_rows + z_rows, dim),
                )
                add_fused(
                    p + "ssm_beta_alpha.weight",
                    fused_beta_alpha,
                    (*fused_prefix_dims, 2 * val_heads, dim),
                )
            else:
                if q8_0_fused:
                    add_fused(p + "attn_qkv.weight", qkv_arr, (qkv_rows, dim))
                    add_fused(p + "attn_gate.weight", gate_arr, (z_rows, dim))
                    add_fused(p + "ssm_beta.weight", beta_arr, (val_heads, dim))
                    add_fused(p + "ssm_alpha.weight", alpha_arr, (val_heads, dim))
                else:
                    add_f32(p + "attn_qkv.weight", qkv_arr)
                    add_f32(p + "attn_gate.weight", gate_arr)
                    add_f32(p + "ssm_beta.weight", beta_arr)
                    add_f32(p + "ssm_alpha.weight", alpha_arr)
            add_f32(p + "ssm_conv1d.weight", rand((qkv_rows, conv_k)))
            add_f32(p + "ssm_dt.bias", rand((val_heads,)))
            add_f32(p + "ssm_a", -np.abs(rand((val_heads,))) - 0.1)
            add_f32(p + "ssm_norm.weight", np.ones((val_dim,), dtype=np.float32))
            add_f32(p + "ssm_out.weight", rand((dim, val_heads * val_dim)))
        add_f32(p + "ffn_gate.weight", rand((ffn_dim, dim)))
        add_f32(p + "ffn_up.weight", rand((ffn_dim, dim)))
        add_f32(p + "ffn_down.weight", rand((dim, ffn_dim)))

    alignment = 32
    offset = 0
    tensor_infos = bytearray()
    data_blob = bytearray()
    for name, shape, ggml_type, raw in tensors_list:
        pad = (alignment - (offset % alignment)) % alignment
        offset += pad
        data_blob += b"\x00" * pad
        gguf_dims = list(reversed(shape))
        tensor_infos += _pack_gguf_str(name)
        tensor_infos += struct.pack("<I", len(gguf_dims))
        for d in gguf_dims:
            tensor_infos += struct.pack("<Q", d)
        tensor_infos += struct.pack("<I", ggml_type)
        tensor_infos += struct.pack("<Q", offset)
        data_blob += raw
        offset += len(raw)

    header = bytearray(b"GGUF")
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors_list))
    header += struct.pack("<Q", len(kv_items))
    for item in kv_items:
        header += item
    header += tensor_infos
    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad_hdr

    hf_config: dict[str, Any] = {
        "model_type": "qwen3_5",
        "vision_config": {"model_type": "qwen3_5_vision", "depth": 12},
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": dim,
            "intermediate_size": ffn_dim,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": rotary_dim / head_dim,
            "full_attention_interval": full_interval,
            "linear_conv_kernel_dim": conv_k,
            "linear_key_head_dim": key_dim,
            "linear_value_head_dim": val_dim,
            "linear_num_key_heads": key_heads,
            "linear_num_value_heads": val_heads,
            "tie_word_embeddings": False,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    }
    return bytes(header + data_blob), hf_config


# ---- 1. Unit tests for _normalize_fused_2d_shape


@pytest.mark.parametrize(
    "raw_shape, expected",
    [
        ([8192, 1024], [8192, 1024]),
        ([1, 8192, 1024], [8192, 1024]),
        ([1, 1, 8192, 1024], [8192, 1024]),
        ([1, 1, 1, 64, 32], [64, 32]),
        ((1, 1, 128, 64), [128, 64]),
    ],
)
def test_normalize_fused_2d_shape_squeezes_leading_singletons(raw_shape: Any, expected: list[int]) -> None:
    assert _normalize_fused_2d_shape("blk.0.attn_qkv_gate.weight", raw_shape) == expected


@pytest.mark.parametrize(
    "bad_shape",
    [
        [],
        [8192],
        [2, 8192, 1024],
        [1, 2, 8192, 1024],
        [2, 1, 8192, 1024],
        [2, 2, 8192, 1024],
        [8192, 1024, 1],
        [True, 8192, 1024],
    ],
)
def test_normalize_fused_2d_shape_rejects_invalid_shapes(bad_shape: list[Any]) -> None:
    with pytest.raises(ValueError, match="expected a 2D matrix for fused linear-attention split"):
        _normalize_fused_2d_shape("blk.0.attn_qkv_gate.weight", bad_shape)


# ---- 2. End-to-end 4D / 3D fused linear-attention splitting & streaming


@pytest.mark.parametrize("prefix_dims", [(1, 1), (1,), ()])
@pytest.mark.parametrize("key_heads, val_heads", [(2, 2), (2, 4)])
def test_fused_linear_attn_4d_and_3d_bit_exact_conversion(
    prefix_dims: tuple[int, ...],
    key_heads: int,
    val_heads: int,
) -> None:
    unfused_blob, hf_config = _build_qwen35_gguf(
        fused_prefix_dims=None,
        key_heads=key_heads,
        val_heads=val_heads,
        seed=99,
    )
    fused_blob, _ = _build_qwen35_gguf(
        fused_prefix_dims=prefix_dims,
        key_heads=key_heads,
        val_heads=val_heads,
        seed=99,
    )

    meta_f, tensors_f, base_f = gguf_read(fused_blob)
    expected_qkv_gate_rows = 2 * key_heads * 8 + 2 * val_heads * 8
    assert tensors_f["blk.0.attn_qkv_gate.weight"]["shape"] == [*prefix_dims, expected_qkv_gate_rows, 32]
    assert tensors_f["blk.0.ssm_beta_alpha.weight"]["shape"] == [*prefix_dims, 2 * val_heads, 32]

    header_f, _ = gguf_model(meta_f, tensors_f, base_f, file_size=len(fused_blob))
    qkv_rows = 2 * key_heads * 8 + val_heads * 8
    z_rows = val_heads * 8
    assert header_f["model.layers.0.linear_attn.in_proj_qkv.weight"]["shape"] == [qkv_rows, 32]
    assert header_f["model.layers.0.linear_attn.in_proj_z.weight"]["shape"] == [z_rows, 32]
    assert (
        header_f["model.layers.0.linear_attn.in_proj_qkv.weight"]["data_offsets"][1]
        == header_f["model.layers.0.linear_attn.in_proj_z.weight"]["data_offsets"][0]
    )
    assert header_f["model.layers.0.linear_attn.in_proj_b.weight"]["shape"] == [val_heads, 32]
    assert header_f["model.layers.0.linear_attn.in_proj_a.weight"]["shape"] == [val_heads, 32]
    assert (
        header_f["model.layers.0.linear_attn.in_proj_b.weight"]["data_offsets"][1]
        == header_f["model.layers.0.linear_attn.in_proj_a.weight"]["data_offsets"][0]
    )

    # Full gguf_weights + Stream conversion must match unfused 2D GGUF bit-for-bit
    hdr_u_json, base_u = gguf_weights(unfused_blob, json.dumps(hf_config), file_size=len(unfused_blob))
    hdr_f_json, base_f2 = gguf_weights(fused_blob, json.dumps(hf_config), file_size=len(fused_blob))
    stream_u = Stream(json.loads(hdr_u_json), base_u, hf_config, "float32", 64)
    stream_u.feed(unfused_blob)
    stream_u.finish()

    stream_f = Stream(json.loads(hdr_f_json), base_f2, hf_config, "float32", 64)
    stream_f.feed(fused_blob)
    stream_f.finish()

    assert bytes(stream_f.out) == bytes(stream_u.out)


def test_fused_linear_attn_4d_q8_0_stream_and_kept_bit_exact() -> None:
    unfused_blob, hf_config = _build_qwen35_gguf(
        fused_prefix_dims=None,
        key_heads=2,
        val_heads=4,
        q8_0_fused=True,
        seed=123,
    )
    fused_blob, _ = _build_qwen35_gguf(
        fused_prefix_dims=(1, 1),
        key_heads=2,
        val_heads=4,
        q8_0_fused=True,
        seed=123,
    )

    hdr_u_json, base_u = gguf_weights(unfused_blob, json.dumps(hf_config), file_size=len(unfused_blob))
    hdr_f_json, base_f = gguf_weights(fused_blob, json.dumps(hf_config), file_size=len(fused_blob))

    for stream_cls in (Stream, Kept):
        su = stream_cls(json.loads(hdr_u_json), base_u, hf_config, "int8", 64)
        su.feed(unfused_blob)
        su.finish()

        sf = stream_cls(json.loads(hdr_f_json), base_f, hf_config, "int8", 64)
        sf.feed(fused_blob)
        sf.finish()

        assert bytes(sf.out) == bytes(su.out)


# ---- 3. Invalid 3D / 4D non-singleton rejection in gguf_model


@pytest.mark.parametrize(
    "tensor_name, bad_shape, expected_err",
    [
        ("blk.0.attn_qkv_gate.weight", [2, 96, 32], "expected a 2D matrix"),
        ("blk.0.attn_qkv_gate.weight", [1, 2, 96, 32], "expected a 2D matrix"),
        ("blk.0.ssm_beta_alpha.weight", [2, 1, 8, 32], "expected a 2D matrix"),
        ("blk.0.attn_qkv_gate.weight", [1, 1, 80, 32], "has 80 rows, expected"),
        ("blk.0.ssm_beta_alpha.weight", [1, 1, 6, 32], "has 6 rows, expected"),
    ],
)
def test_fused_linear_attn_rejects_non_singleton_higher_dims_and_bad_rows(
    tensor_name: str,
    bad_shape: list[int],
    expected_err: str,
) -> None:
    blob, _ = _build_qwen35_gguf(fused_prefix_dims=(1, 1), key_heads=2, val_heads=4)
    meta, tensors, base = gguf_read(blob)
    mutated = dict(tensors)
    mutated[tensor_name] = {**tensors[tensor_name], "shape": bad_shape}
    with pytest.raises(ValueError, match=expected_err):
        gguf_model(meta, mutated, base)


# ---- 4. OCR / multimodal-derived layer-count handling


def _make_normalized_qwen35(num_layers: int, **extra: Any) -> dict[str, Any]:
    return normalize(
        {
            "model_type": "qwen3_5_text",
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "tie_word_embeddings": True,
            **extra,
        }
    )


def _make_normalized_llama(num_layers: int, **extra: Any) -> dict[str, Any]:
    return normalize(
        {
            "model_type": "llama",
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "vocab_size": 32000,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": False,
            **extra,
        }
    )


def test_ocr_qwen35_gguf_agrees_with_single_extra_trailing_block_25_vs_24() -> None:
    own_25 = _make_normalized_qwen35(25)
    cfg_24 = _make_normalized_qwen35(24)
    # Stockmark-OCR Q8_0 case: 25 blocks in GGUF vs 24 layers in config.json
    gguf_agrees(own_25, cfg_24)


def test_ocr_qwen35_extra_block_e2e_gguf_weights_and_stream() -> None:
    """5-block GGUF (4 text + 1 trailing auxiliary block) + 4D fused linear attn converts cleanly to 4-layer config."""
    blob_4, hf_config = _build_qwen35_gguf(
        num_layers=4,
        extra_blocks=0,
        fused_prefix_dims=None,
        seed=77,
    )
    blob_5, _ = _build_qwen35_gguf(
        num_layers=4,
        extra_blocks=1,
        fused_prefix_dims=(1, 1),
        seed=77,
    )

    hdr_4_json, base_4 = gguf_weights(blob_4, json.dumps(hf_config), file_size=len(blob_4))
    hdr_5_json, base_5 = gguf_weights(blob_5, json.dumps(hf_config), file_size=len(blob_5))

    s4 = Stream(json.loads(hdr_4_json), base_4, hf_config, "float32", 64)
    s4.feed(blob_4)
    s4.finish()

    s5 = Stream(json.loads(hdr_5_json), base_5, hf_config, "float32", 64)
    s5.feed(blob_5)
    s5.finish()

    assert bytes(s5.out) == bytes(s4.out)


def test_qwen35_gguf_explicit_nextn_predict_layers_subtracts_and_skips_mtp() -> None:
    blob, hf_config = _build_qwen35_gguf(
        num_layers=4,
        extra_blocks=1,
        nextn_layers=1,
        fused_prefix_dims=(1, 1),
        seed=55,
    )
    meta, tensors, base = gguf_read(blob)
    header, own = gguf_model(meta, tensors, base, file_size=len(blob))
    assert own["num_hidden_layers"] == 4
    assert own["mtp_num_hidden_layers"] == 1
    assert not any(k.startswith("model.layers.4.") for k in header)

    hdr_json, base2 = gguf_weights(blob, json.dumps(hf_config), file_size=len(blob))
    stream = Stream(json.loads(hdr_json), base2, hf_config, "float32", 64)
    stream.feed(blob)
    stream.finish()

    conv = Conversion.from_gguf(blob, dtype="float32")
    assert conv.stream is not None
    conv.stream.feed(blob[conv.base :])
    conv.stream.finish()


def test_gguf_agrees_accepts_explicit_mtp_offset_in_config_json() -> None:
    own_25 = _make_normalized_llama(25)
    cfg_24_mtp = _make_normalized_llama(24, mtp_num_hidden_layers=1)
    gguf_agrees(own_25, cfg_24_mtp)

    own_26 = _make_normalized_llama(26)
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(own_26, cfg_24_mtp)


def test_gguf_agrees_still_rejects_genuinely_mismatched_layer_counts() -> None:
    # Fewer blocks in GGUF than config.json (even off by 1) is always rejected
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(_make_normalized_qwen35(23), _make_normalized_qwen35(24))

    # More than +1 extra block without explicit mtp_num_hidden_layers is rejected
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(_make_normalized_qwen35(26), _make_normalized_qwen35(24))

    # Plain text architectures (llama) remain strictly exact even for 25 vs 24
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(_make_normalized_llama(25), _make_normalized_llama(24))
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(_make_normalized_llama(2), _make_normalized_llama(1))

    # Other architectural mismatches on qwen3_5_text are still strictly rejected even when layers are 25 vs 24
    with pytest.raises(ValueError, match="number of heads"):
        gguf_agrees(_make_normalized_qwen35(25, num_attention_heads=16), _make_normalized_qwen35(24))
    with pytest.raises(ValueError, match="RoPE theta"):
        gguf_agrees(_make_normalized_qwen35(25, rope_theta=500000.0), _make_normalized_qwen35(24))
