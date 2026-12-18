"""T956.3: Numerical parity and error-handling tests for FP8 E4M3 and AWQ / GPTQ 4-bit conversion.

Covers:
- T956.3.1: FP8 E4M3 per-tensor and 128x128 block dequantization & streaming repack (int8 / MXFP4 / Q4_0)
- T956.3.2: Synthetic AWQ / GPTQ 4-bit (g128, g64, desc_act g_idx) dequantization, matmul parity, and repack
- T956.3.3: Explicit ValueError on unsupported bit widths, missing scales/qzeros, and malformed configs
"""
from __future__ import annotations

import numpy as np
import pytest
from convert.awq_gptq import (
    dequantize_awq,
    dequantize_awq_4bit,
    dequantize_gptq,
    dequantize_gptq_4bit,
    pack_awq_int32,
    pack_gptq_qweight,
    pack_gptq_qzeros,
    repack_weight_matrix,
    unpack_awq_int32,
    unpack_gptq_qweight,
    unpack_gptq_qzeros,
)
from convert.fp8 import (
    decode_fp8_e4m3,
    dequantize_fp8_e4m3,
    encode_fp8_e4m3,
    stream_repack_fp8,
)
from convert.mxfp4 import dequantize_mxfp4_interleaved
from convert.readers import SOURCES, dequantize_quantized_tensor, detect_quantization_config, q4_0


# ------------------------------------------------------------------ T956.3.1: FP8 E4M3
def test_fp8_e4m3_per_tensor_and_128x128_block_parity():
    rng = np.random.default_rng(7)
    # Per-tensor scalar scale
    raw_vals = rng.uniform(-2.0, 2.0, size=(32, 64)).astype(np.float32)
    scale = np.float32(0.05)
    w_u8 = encode_fp8_e4m3(raw_vals / scale)
    expected = decode_fp8_e4m3(w_u8) * scale
    got = dequantize_fp8_e4m3(w_u8, np.array([scale], dtype=np.float32))
    assert np.allclose(got, expected, atol=1e-6)
    assert "F8_E4M3" in SOURCES

    # 128x128 block scale on a 256x256 matrix (2x2 blocks)
    mat = rng.normal(0.0, 1.0, size=(256, 256)).astype(np.float32)
    block_scales = np.array([[0.02, 0.04], [0.03, 0.05]], dtype=np.float32)
    expanded = np.repeat(np.repeat(block_scales, 128, axis=0), 128, axis=1)
    w_block_u8 = encode_fp8_e4m3(mat / expanded)
    expected_block = decode_fp8_e4m3(w_block_u8) * expanded
    got_block = dequantize_fp8_e4m3(w_block_u8, block_scales, block_size=(128, 128))
    assert got_block.shape == (256, 256)
    assert np.allclose(got_block, expected_block, atol=1e-6)


def test_fp8_streaming_repack_int8_mxfp4_q4():
    rng = np.random.default_rng(11)
    w_u8 = encode_fp8_e4m3(rng.uniform(-4.0, 4.0, size=(128, 64)).astype(np.float32))
    scale = np.array([[0.25]], dtype=np.float32)
    ref = dequantize_fp8_e4m3(w_u8, scale, block_size=(128, 128))

    # Streaming repack -> int8
    int8_chunks = list(stream_repack_fp8(w_u8, scale, target="int8", row_chunk=64))
    assert len(int8_chunks) == 1  # aligned to block_size=128
    q_i8, q_s = int8_chunks[0]
    assert isinstance(q_i8, np.ndarray) and isinstance(q_s, np.ndarray)
    recon_i8 = (q_i8.reshape(128, 2, 32).astype(np.float32) * q_s.reshape(128, 2, 1)).reshape(128, 64)
    assert np.allclose(recon_i8, ref, atol=0.05)

    # Streaming repack -> MXFP4
    mxfp4_bytes = b"".join(chunk for chunk in stream_repack_fp8(w_u8, scale, target="mxfp4") if isinstance(chunk, bytes))
    recon_mxfp4 = dequantize_mxfp4_interleaved(mxfp4_bytes).reshape(128, 64)
    assert np.corrcoef(recon_mxfp4.ravel(), ref.ravel())[0, 1] > 0.98

    # Streaming repack -> Q4_0 / Q4_K
    q4_bytes = b"".join(chunk for chunk in stream_repack_fp8(w_u8, scale, target="q4_0") if isinstance(chunk, bytes))
    recon_q4 = q4_0(np.frombuffer(q4_bytes, dtype=np.uint8).reshape(-1, 18)).reshape(128, 64)
    assert np.corrcoef(recon_q4.ravel(), ref.ravel())[0, 1] > 0.98


# ------------------------------------------------------------------ T956.3.2: AWQ & GPTQ 4-bit
@pytest.mark.parametrize("group_size", [128, 64])
def test_awq_4bit_dequant_and_matmul_parity(group_size: int):
    rng = np.random.default_rng(19 + group_size)
    in_f, out_f = 128, 64
    n_groups = in_f // group_size
    w_u4 = rng.integers(0, 16, size=(in_f, out_f), dtype=np.uint8)
    z_u4 = rng.integers(0, 16, size=(n_groups, out_f), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.2, size=(n_groups, out_f)).astype(np.float16)

    qweight = pack_awq_int32(w_u4)
    qzeros = pack_awq_int32(z_u4)

    expected = ((w_u4.reshape(n_groups, group_size, out_f).astype(np.float32) - z_u4[:, None, :]) * scales[:, None, :].astype(np.float32)).reshape(in_f, out_f).T
    got = dequantize_awq_4bit(qweight, qzeros, scales, group_size=group_size)
    assert got.shape == (out_f, in_f)
    assert np.allclose(got, expected, atol=1e-6)

    # Inference matmul parity
    x = rng.normal(0.0, 1.0, size=(in_f,)).astype(np.float32)
    assert np.allclose(got @ x, expected @ x, atol=1e-4)

    # Repack to int8
    packed = repack_weight_matrix(got, target="int8")
    assert isinstance(packed, tuple)


@pytest.mark.parametrize("group_size", [128, 64])
@pytest.mark.parametrize("desc_act", [False, True])
def test_gptq_4bit_dequant_with_and_without_desc_act(group_size: int, desc_act: bool):
    rng = np.random.default_rng(31 + group_size + int(desc_act))
    in_f, out_f = 128, 64
    n_groups = in_f // group_size
    w_u4 = rng.integers(0, 16, size=(in_f, out_f), dtype=np.uint8)
    zeros = rng.integers(1, 16, size=(n_groups, out_f), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.2, size=(n_groups, out_f)).astype(np.float16)

    qweight = pack_gptq_qweight(w_u4)
    qzeros = pack_gptq_qzeros(zeros, zero_offset=1)
    g_idx = rng.integers(0, n_groups, size=(in_f,), dtype=np.int32) if desc_act else None

    if g_idx is not None:
        expected = ((w_u4.astype(np.float32) - zeros[g_idx].astype(np.float32)) * scales[g_idx].astype(np.float32)).T
    else:
        expected = ((w_u4.reshape(n_groups, group_size, out_f).astype(np.float32) - zeros[:, None, :]) * scales[:, None, :].astype(np.float32)).reshape(in_f, out_f).T

    got = dequantize_gptq_4bit(qweight, qzeros, scales, group_size=group_size, g_idx=g_idx)
    assert got.shape == (out_f, in_f)
    assert np.allclose(got, expected, atol=1e-6)

    # readers.py auto-detection + dispatch hook
    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": group_size, "desc_act": desc_act}}
    )
    assert qinfo is not None and qinfo["method"] == "gptq"
    tensors = {"layers.0.qweight": qweight, "layers.0.qzeros": qzeros, "layers.0.scales": scales}
    if g_idx is not None:
        tensors["layers.0.g_idx"] = g_idx
    dispatched = dequantize_quantized_tensor("layers.0", tensors, qinfo)
    assert np.allclose(dispatched, expected, atol=1e-6)


# ------------------------------------------------------------------ T956.3.3: explicit errors
def test_unsupported_bits_and_missing_scales_raise_explicit_errors():
    with pytest.raises(ValueError, match="Unsupported quantization bit width"):
        dequantize_awq_4bit(np.zeros((8, 1), dtype=np.int32), np.zeros((1, 1), dtype=np.int32), np.ones((1, 8), dtype=np.float16), bits=5)

    with pytest.raises(ValueError, match="Unsupported quantization bit width"):
        dequantize_gptq_4bit(np.zeros((1, 8), dtype=np.int32), np.zeros((1, 1), dtype=np.int32), np.ones((1, 8), dtype=np.float16), bits=6)

    with pytest.raises(ValueError, match="Missing required quantized tensor: scales"):
        dequantize_awq_4bit(np.zeros((8, 1), dtype=np.int32), np.zeros((1, 1), dtype=np.int32), None)

    with pytest.raises(ValueError, match="weight_scale_inv is missing"):
        dequantize_fp8_e4m3(np.zeros((4, 4), dtype=np.uint8), None)

    with pytest.raises(ValueError, match="Unsupported AWQ bit width"):
        detect_quantization_config({"quantization_config": {"quant_method": "awq", "bits": 5, "group_size": 128}})

    with pytest.raises(ValueError, match="Missing FP8 weight_scale_inv"):
        fp8_info = detect_quantization_config({"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}})
        assert fp8_info is not None
        dequantize_quantized_tensor("layers.0", {"layers.0.weight": np.zeros((4, 4), dtype=np.uint8)}, fp8_info)


# ------------------------------------------------------------------ T3137.2.3: AWQ & GPTQ 2/3/8-bit
@pytest.mark.parametrize("bits", [2, 3, 8])
@pytest.mark.parametrize("sym", [False, True])
def test_awq_non_4bit_pack_unpack_and_dequantize(bits: int, sym: bool):
    rng = np.random.default_rng(31370 + bits + (100 if sym else 0))
    in_f, out_f, group_size = 32, 32, 16
    n_groups = in_f // group_size
    max_q = (1 << bits) - 1

    w_q = rng.integers(0, max_q + 1, size=(in_f, out_f), dtype=np.uint8)
    z_q = rng.integers(0, max_q + 1, size=(n_groups, out_f), dtype=np.uint8)
    scales = rng.uniform(0.05, 0.5, size=(n_groups, out_f)).astype(np.float16)

    qweight = pack_awq_int32(w_q, bits=bits)
    assert np.array_equal(unpack_awq_int32(qweight, bits=bits), w_q)

    qzeros = None if sym else pack_awq_int32(z_q, bits=bits)
    if qzeros is not None:
        assert np.array_equal(unpack_awq_int32(qzeros, bits=bits), z_q)

    if sym:
        zp_ref = np.full((n_groups, 1, out_f), float(1 << (bits - 1)), dtype=np.float32)
    else:
        zp_ref = z_q[:, None, :].astype(np.float32)
    expected = (
        (w_q.reshape(n_groups, group_size, out_f).astype(np.float32) - zp_ref)
        * scales[:, None, :].astype(np.float32)
    ).reshape(in_f, out_f).T

    got = dequantize_awq(qweight, qzeros, scales, group_size=group_size, bits=bits, sym=sym)
    assert got.shape == (out_f, in_f)
    assert np.allclose(got, expected, atol=1e-6)

    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": "awq", "bits": bits, "group_size": group_size, "sym": sym}}
    )
    assert qinfo is not None and qinfo["method"] == "awq" and qinfo["bits"] == bits
    tensors = {"layers.0.qweight": qweight, "layers.0.scales": scales}
    if qzeros is not None:
        tensors["layers.0.qzeros"] = qzeros
    dispatched = dequantize_quantized_tensor("layers.0", tensors, qinfo)
    assert np.allclose(dispatched, expected, atol=1e-6)


@pytest.mark.parametrize("bits", [2, 3, 8])
@pytest.mark.parametrize("desc_act", [False, True])
def test_gptq_non_4bit_pack_unpack_and_dequantize(bits: int, desc_act: bool):
    rng = np.random.default_rng(31380 + bits + (100 if desc_act else 0))
    in_f, out_f, group_size = 32, 32, 16
    n_groups = in_f // group_size
    max_q = (1 << bits) - 1

    w_q = rng.integers(0, max_q + 1, size=(in_f, out_f), dtype=np.uint8)
    zeros = rng.integers(1, max_q + 1, size=(n_groups, out_f), dtype=np.uint8)
    scales = rng.uniform(0.05, 0.5, size=(n_groups, out_f)).astype(np.float16)

    qweight = pack_gptq_qweight(w_q, bits=bits)
    qzeros = pack_gptq_qzeros(zeros, bits=bits, zero_offset=1)
    assert np.array_equal(unpack_gptq_qweight(qweight, bits=bits), w_q)
    assert np.array_equal(unpack_gptq_qzeros(qzeros, bits=bits, zero_offset=1), zeros)

    if desc_act:
        g_idx = rng.integers(0, n_groups, size=(in_f,), dtype=np.int32)
        expected = ((w_q.astype(np.float32) - zeros[g_idx].astype(np.float32)) * scales[g_idx].astype(np.float32)).T
    else:
        g_idx = None
        expected = (
            (w_q.reshape(n_groups, group_size, out_f).astype(np.float32) - zeros[:, None, :].astype(np.float32))
            * scales[:, None, :].astype(np.float32)
        ).reshape(in_f, out_f).T

    got = dequantize_gptq(qweight, qzeros, scales, group_size=group_size, g_idx=g_idx, bits=bits)
    assert got.shape == (out_f, in_f)
    assert np.allclose(got, expected, atol=1e-6)

    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": "gptq", "bits": bits, "group_size": group_size, "desc_act": desc_act}}
    )
    assert qinfo is not None and qinfo["method"] == "gptq" and qinfo["bits"] == bits
    tensors = {"layers.0.qweight": qweight, "layers.0.qzeros": qzeros, "layers.0.scales": scales}
    if g_idx is not None:
        tensors["layers.0.g_idx"] = g_idx
    dispatched = dequantize_quantized_tensor("layers.0", tensors, qinfo)
    assert np.allclose(dispatched, expected, atol=1e-6)
