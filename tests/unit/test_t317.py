"""T317: Tests for MLX 4-bit affine (group_size=64) dequantization, name mapping, and safetensors reader."""
import json
import struct
import numpy as np
import pytest

from convert.mlx import (
    MlxSafetensorsReader,
    dequantize_mlx_affine,
    mlx_to_hf_name,
    normalize_mlx_tensor,
    quantize_mlx_affine,
)


def _pack_safetensors(tensors: dict[str, tuple[str, np.ndarray]]) -> bytes:
    header = {}
    blob = bytearray()
    for name, (dtype, arr) in tensors.items():
        if dtype == "BF16":
            raw = (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        elif dtype == "F16":
            raw = arr.astype(np.float16).tobytes()
        elif dtype == "F32":
            raw = arr.astype(np.float32).tobytes()
        elif dtype == "U32":
            raw = arr.astype(np.uint32).tobytes()
        else:
            raise AssertionError(dtype)
        start = len(blob)
        blob.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [start, len(blob)]}
    hdr = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(blob)


def test_mlx_affine_4bit_roundtrip_and_lsb_order():
    rng = np.random.default_rng(317)
    mat = rng.uniform(-2.0, 3.0, size=(8, 128)).astype(np.float32)
    packed, scales, biases = quantize_mlx_affine(mat, group_size=64, bits=4)
    assert packed.shape == (8, 16)
    assert scales.shape == (8, 2)
    assert biases.shape == (8, 2)

    restored = dequantize_mlx_affine(packed, scales, biases, group_size=64, bits=4)
    assert restored.shape == mat.shape
    # 4-bit uniform quantization max error <= step/2 = span / 30
    max_err = np.abs(restored - mat).max()
    assert max_err < 0.25

    # Verify LSB-first nibble extraction explicitly
    w = np.array([[0x76543210] * 8], dtype=np.uint32)  # 64 elements: 0,1,2,3,4,5,6,7 repeated
    out = dequantize_mlx_affine(w, np.array([[2.0]], np.float32), np.array([[-1.0]], np.float32), group_size=64, bits=4)
    np.testing.assert_allclose(out[0, :8], np.arange(8, dtype=np.float32) * 2.0 - 1.0)


def test_mlx_name_and_conv1d_normalization():
    assert mlx_to_hf_name("language_model.model.layers.0.linear_attn.conv1d.weight") == "model.layers.0.linear_attn.conv1d.weight"
    assert mlx_to_hf_name("language_model.lm_head.weight") == "lm_head.weight"
    assert mlx_to_hf_name("vision_tower.pos_embed.weight") == "vision_tower.pos_embed.weight"

    conv_mlx = np.arange(32, dtype=np.float32).reshape(8, 4, 1)
    conv_hf = normalize_mlx_tensor("model.layers.0.linear_attn.conv1d.weight", conv_mlx)
    assert conv_hf.shape == (8, 1, 4)
    np.testing.assert_array_equal(conv_hf[:, 0, :], conv_mlx[:, :, 0])


def test_mlx_safetensors_reader_end_to_end():
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((4, 64), dtype=np.float32)
    packed, scales, biases = quantize_mlx_affine(mat, group_size=64, bits=4)
    conv = rng.standard_normal((8, 4, 1), dtype=np.float32)
    norm = np.ones((64,), dtype=np.float32)

    raw = _pack_safetensors({
        "language_model.model.layers.0.mlp.down_proj.weight": ("U32", packed),
        "language_model.model.layers.0.mlp.down_proj.scales": ("BF16", scales),
        "language_model.model.layers.0.mlp.down_proj.biases": ("BF16", biases),
        "language_model.model.layers.0.linear_attn.conv1d.weight": ("BF16", conv),
        "language_model.model.layers.0.input_layernorm.weight": ("F16", norm),
    })
    reader = MlxSafetensorsReader(raw, group_size=64, bits=4)
    assert "model.layers.0.mlp.down_proj.weight" in reader
    got = reader.read("model.layers.0.mlp.down_proj.weight")
    assert got.shape == (4, 64)
    assert np.all(np.isfinite(got))
    got_conv = reader.read("model.layers.0.linear_attn.conv1d.weight")
    assert got_conv.shape == (8, 1, 4)
    got_norm = reader.read("model.layers.0.input_layernorm.weight")
    np.testing.assert_allclose(got_norm, norm, atol=1e-3)
