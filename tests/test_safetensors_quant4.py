"""T3072: Unit tests for MXFP4 safetensors, NVFP4, bitsandbytes NF4/FP4, HQQ, and EXL2/unknown errors."""
from __future__ import annotations

import numpy as np
import pytest
from convert.fp8 import decode_fp8_e4m3, encode_fp8_e4m3
from convert.mxfp4 import FP4_E2M1_LUT, quantize_mxfp4
from convert.quant_formats import (
    BNB_FP4_LUT,
    BNB_NF4_LUT,
    dequantize_bnb_4bit,
    dequantize_bnb_8bit,
    dequantize_hqq,
    dequantize_mxfp4_safetensors,
    dequantize_nvfp4,
    unpack_hqq_weights,
)
from convert.readers import dequantize_quantized_tensor, detect_quantization_config


def _pack_nibbles_low_high(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.uint8)
    return (c[..., 0::2] | (c[..., 1::2] << np.uint8(4))).astype(np.uint8)


def _pack_nibbles_high_low(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.uint8).reshape(-1)
    return ((c[0::2] << np.uint8(4)) | c[1::2]).astype(np.uint8)


def _pack_2bit_msb(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.uint8)
    return (
        (c[..., 0::4] << np.uint8(6))
        | (c[..., 1::4] << np.uint8(4))
        | (c[..., 2::4] << np.uint8(2))
        | c[..., 3::4]
    ).astype(np.uint8)


def test_mxfp4_safetensors_dequant_and_dispatch():
    rng = np.random.default_rng(3072)
    weights = rng.normal(0.0, 1.5, size=(4, 64)).astype(np.float32)
    blocks, scales = quantize_mxfp4(weights)

    got = dequantize_mxfp4_safetensors(blocks, scales)
    assert got.shape == weights.shape
    assert got.dtype == np.float32
    assert np.all(np.isfinite(got))
    # E2M1 has coarse steps; confirm close correlation and bounded relative error
    assert np.corrcoef(weights.ravel(), got.ravel())[0, 1] > 0.96

    qinfo = detect_quantization_config({"quantization_config": {"quant_method": "mxfp4", "block_size": 32}})
    assert qinfo == {"method": "mxfp4", "fmt": "e2m1", "scale_fmt": "e8m0", "block_size": 32}

    dispatched = dequantize_quantized_tensor(
        "layers.0.mlp.down_proj",
        {"layers.0.mlp.down_proj.blocks": blocks, "layers.0.mlp.down_proj.scales": scales},
        qinfo,
    )
    assert np.array_equal(dispatched, got)

    with pytest.raises(ValueError, match="Unsupported MXFP4 block_size"):
        dequantize_mxfp4_safetensors(blocks, scales, block_size=16)


def test_nvfp4_dequant_and_dispatch():
    # 2 rows x 32 cols -> group_size=16 -> 2 groups per row
    codes = np.arange(64, dtype=np.uint8).reshape(2, 32) % 16
    packed = _pack_nibbles_low_high(codes)
    raw_block_scales = np.array([[0.5, 1.25], [2.0, 0.75]], dtype=np.float32)
    block_scales_u8 = encode_fp8_e4m3(raw_block_scales)
    global_scale = np.float32(0.125)

    expected_scales = decode_fp8_e4m3(block_scales_u8) * global_scale
    expected = (FP4_E2M1_LUT[codes].reshape(2, 2, 16) * expected_scales[..., None]).reshape(2, 32)

    got = dequantize_nvfp4(packed, block_scales_u8, global_scale, group_size=16)
    assert got.shape == (2, 32)
    assert got.dtype == np.float32
    assert np.allclose(got, expected, atol=1e-6)

    qinfo = detect_quantization_config({"quantization_config": {"quant_method": "nvfp4", "group_size": 16}})
    assert qinfo == {"method": "nvfp4", "fmt": "e2m1", "scale_fmt": "e4m3", "group_size": 16}

    modelopt_info = detect_quantization_config(
        {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}}
    )
    assert modelopt_info == qinfo

    dispatched = dequantize_quantized_tensor(
        "layers.0.self_attn.q_proj",
        {
            "layers.0.self_attn.q_proj.weight_packed": packed,
            "layers.0.self_attn.q_proj.weight_scale": block_scales_u8,
            "layers.0.self_attn.q_proj.weight_scale_2": np.array([global_scale], dtype=np.float32),
        },
        qinfo,
    )
    assert np.array_equal(dispatched, got)

    # NaN E4M3 code (0x7F) must raise ValueError
    bad_scales = block_scales_u8.copy()
    bad_scales[0, 0] = 0x7F
    with pytest.raises(ValueError, match="NaN FP8 E4M3FN"):
        dequantize_nvfp4(packed, bad_scales, global_scale, group_size=16)


@pytest.mark.parametrize("qtype,lut", [("nf4", BNB_NF4_LUT), ("fp4", BNB_FP4_LUT)])
def test_bnb_4bit_single_and_double_quant(qtype: str, lut: np.ndarray):
    n_elem = 128
    blocksize = 64
    codes = (np.arange(n_elem, dtype=np.uint8) * 7) % 16
    packed = _pack_nibbles_high_low(codes)
    absmax = np.array([0.5, 1.75], dtype=np.float32)

    expected = (lut[codes] * np.repeat(absmax, blocksize)).reshape(8, 16)
    got = dequantize_bnb_4bit(packed, absmax, quant_type=qtype, blocksize=blocksize, shape=(8, 16))
    assert got.shape == (8, 16)
    assert got.dtype == np.float32
    assert np.allclose(got, expected, atol=1e-6)

    # Double quantization with quant_state
    nested_map = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    absmax_u8 = np.array([10, 200], dtype=np.uint8)
    nested_absmax = np.array([2.5], dtype=np.float32)
    nested_offset = np.float32(0.125)
    resolved_absmax = nested_map[absmax_u8] * nested_absmax[0] + nested_offset
    expected_dq = (lut[codes] * np.repeat(resolved_absmax, blocksize)).astype(np.float32)

    qinfo = detect_quantization_config(
        {
            "quantization_config": {
                "quant_method": "bitsandbytes",
                "load_in_4bit": True,
                "bnb_4bit_quant_type": qtype,
                "bnb_4bit_blocksize": blocksize,
                "bnb_4bit_use_double_quant": True,
            }
        }
    )
    assert qinfo is not None and qinfo["method"] == "bitsandbytes" and qinfo["quant_type"] == qtype

    dispatched = dequantize_quantized_tensor(
        "layers.0.mlp.up_proj",
        {
            "layers.0.mlp.up_proj.weight": packed,
            "layers.0.mlp.up_proj.weight.absmax": absmax_u8,
            "layers.0.mlp.up_proj.weight.nested_absmax": nested_absmax,
            "layers.0.mlp.up_proj.weight.nested_quant_map": nested_map,
            "layers.0.mlp.up_proj.weight.nested_offset": np.array(nested_offset, dtype=np.float32),
        },
        qinfo,
    )
    assert np.allclose(dispatched, expected_dq, atol=1e-6)


@pytest.mark.parametrize("nbits", [2, 4, 8])
def test_hqq_dequant_2_4_8_bit(nbits: int):
    rng = np.random.default_rng(100 + nbits)
    max_val = (1 << nbits) - 1
    q = rng.integers(0, max_val + 1, size=(4, 16), dtype=np.uint8)
    if nbits == 8:
        packed = q
    elif nbits == 4:
        packed = _pack_nibbles_high_low(q).reshape(4, 8)
    else:
        packed = _pack_2bit_msb(q)

    assert np.array_equal(unpack_hqq_weights(packed, nbits), q)

    scale = np.array([[0.25], [0.5], [0.125], [1.0]], dtype=np.float32)
    zero = np.array([[1.0], [0.5], [0.0], [2.0]], dtype=np.float32)
    expected = (q.astype(np.float32) - zero) * scale

    got = dequantize_hqq(packed, scale, zero, nbits=nbits)
    assert got.shape == q.shape
    assert np.allclose(got, expected, atol=1e-6)

    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": "hqq", "nbits": nbits, "group_size": 16}}
    )
    assert qinfo is not None and qinfo["method"] == "hqq" and qinfo["nbits"] == nbits
    dispatched = dequantize_quantized_tensor(
        "layers.0.linear",
        {"layers.0.linear.W_q": packed, "layers.0.linear.scale": scale, "layers.0.linear.zero": zero},
        qinfo,
    )
    assert np.allclose(dispatched, expected, atol=1e-6)


def test_exl2_and_unknown_quant_method_raise_clear_errors():
    with pytest.raises(ValueError, match="EXL2/ExLlamaV2"):
        detect_quantization_config({"quantization_config": {"quant_method": "exl2"}})

    with pytest.raises(ValueError, match="EXL2/ExLlamaV2"):
        dequantize_quantized_tensor("layers.0", {}, {"method": "exllamav2"})

    with pytest.raises(ValueError, match="Unsupported quantization method 'mystery_q'"):
        detect_quantization_config({"quantization_config": {"quant_method": "mystery_q"}})

    with pytest.raises(ValueError, match="cannot enable both load_in_4bit and load_in_8bit"):
        detect_quantization_config(
            {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True, "load_in_8bit": True}}
        )

    with pytest.raises(ValueError, match="Unsupported HQQ nbits"):
        detect_quantization_config({"quantization_config": {"quant_method": "hqq", "nbits": 3}})

    # Unquantized config stays None and existing FP8/AWQ/GPTQ paths stay intact
    assert detect_quantization_config({}) is None
    assert detect_quantization_config({"quantization_config": {"quant_method": "fp8"}}) == {
        "method": "fp8",
        "fmt": "e4m3",
        "block_size": (128, 128),
    }
    awq_info = detect_quantization_config({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}})
    assert awq_info is not None and awq_info["method"] == "awq"


def test_bnb_8bit_llm_int8_dequantize_and_dispatch():
    rng = np.random.default_rng(313723)
    w_i8 = rng.integers(-127, 128, size=(6, 16), dtype=np.int8)
    scb = np.array([0.5, 1.25, 2.0, 0.75, 1.5, 0.25], dtype=np.float32)
    expected = (w_i8.astype(np.float32) * (scb[:, None] / np.float32(127.0))).astype(np.float32)

    got_1d = dequantize_bnb_8bit(w_i8, scb)
    assert got_1d.shape == (6, 16)
    assert got_1d.dtype == np.float32
    assert np.allclose(got_1d, expected, atol=1e-6)

    got_2d = dequantize_bnb_8bit(w_i8, scb.reshape(6, 1))
    assert np.array_equal(got_2d, got_1d)

    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": "bitsandbytes", "load_in_8bit": True, "llm_int8_threshold": 6.0}}
    )
    assert qinfo == {"method": "bitsandbytes", "bits": 8, "quant_type": "int8", "llm_int8_threshold": 6.0, "has_fp16_weights": False}

    for scb_key in ("layers.0.linear.SCB", "layers.0.linear.weight.SCB", "layers.0.linear.weight_scales"):
        dispatched = dequantize_quantized_tensor(
            "layers.0.linear",
            {"layers.0.linear.weight": w_i8, scb_key: scb},
            qinfo,
        )
        assert np.allclose(dispatched, expected, atol=1e-6)

    # Validation errors
    with pytest.raises(ValueError, match="SCB shape"):
        dequantize_bnb_8bit(w_i8, np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError, match="Missing bitsandbytes 8-bit SCB"):
        dequantize_quantized_tensor("layers.0.linear", {"layers.0.linear.weight": w_i8}, qinfo)
    with pytest.raises(ValueError, match="llm_int8_threshold"):
        detect_quantization_config(
            {"quantization_config": {"quant_method": "bitsandbytes", "load_in_8bit": True, "llm_int8_threshold": -1.0}}
        )
