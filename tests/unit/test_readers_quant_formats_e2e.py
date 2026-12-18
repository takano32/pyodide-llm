"""T3093: E2E integration tests for `convert.readers` x `convert.quant_formats`.

Builds real in-memory safetensors binary blobs (8-byte LE header length + JSON header
+ raw payload), parses and validates them via `convert.readers`, dispatches through
`detect_quantization_config` and `dequantize_quantized_tensor`, and checks standardized
error diagnostics for unsupported formats (EXL2, AQLM, QuIP#, unknown).
"""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from convert.awq_gptq import dequantize_awq, dequantize_gptq, pack_awq_int32, pack_gptq_qweight, pack_gptq_qzeros
from convert.fp8 import encode_fp8_e4m3
from convert.mxfp4 import pack_mxfp4_interleaved, quantize_mxfp4
from convert.quant_formats import (
    BNB_FP4_LUT,
    BNB_NF4_LUT,
    SUPPORTED_QUANT_METHODS,
    dequantize_bnb_4bit,
    dequantize_bnb_8bit,
    dequantize_hqq,
    dequantize_mxfp4_safetensors,
    dequantize_nvfp4,
)
from convert.readers import (
    check_safetensors_header_size,
    dequantize_quantized_tensor,
    detect_quantization_config,
    source_of,
    validate_safetensors_header,
)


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


def _build_safetensors(
    entries: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> bytes:
    """Serialize tensors `(dtype, shape, raw_bytes)` into a valid safetensors binary blob."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in entries.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def _load_safetensors_via_readers(blob: bytes) -> dict[str, np.ndarray]:
    """Parse and validate a safetensors blob using `convert.readers` entry points."""
    assert len(blob) >= 8
    header_len = struct.unpack("<Q", blob[:8])[0]
    check_safetensors_header_size(header_len, file_size=len(blob))
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    validate_safetensors_header(header_len, header, file_size=len(blob))
    payload = memoryview(blob)[8 + header_len :]
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        src = source_of(name, info["dtype"])
        # Preserve read-only buffer semantics matching mmap / HTTP Range slices.
        arr = src.read(payload[start:end])
        tensors[name] = arr.reshape(tuple(info["shape"]))
    return tensors


def test_e2e_mxfp4_split_and_interleaved_via_readers():
    rng = np.random.default_rng(3093)
    weights = rng.normal(0.0, 1.25, size=(4, 64)).astype(np.float32)
    blocks, scales = quantize_mxfp4(weights)
    prefix = "model.layers.0.mlp.down_proj"

    blob = _build_safetensors(
        {
            f"{prefix}.blocks": ("U8", list(blocks.shape), blocks.tobytes()),
            f"{prefix}.scales": ("U8", list(scales.shape), scales.tobytes()),
        },
        metadata={"format": "pt"},
    )
    tensors = _load_safetensors_via_readers(blob)
    assert not tensors[f"{prefix}.blocks"].flags.writeable

    qinfo = detect_quantization_config({"quantization_config": {"quant_method": "mxfp4", "block_size": 32}})
    assert qinfo == {"method": "mxfp4", "fmt": "e2m1", "scale_fmt": "e8m0", "block_size": 32}

    got = dequantize_quantized_tensor(prefix, tensors, qinfo)
    ref = dequantize_mxfp4_safetensors(blocks, scales)
    assert np.array_equal(got, ref)
    assert got.dtype == np.float32

    # Interleaved GGUF/readers SOURCES["MXFP4"] path must agree bit-for-bit.
    interleaved = pack_mxfp4_interleaved(weights)
    interleaved_f32 = source_of(prefix, "MXFP4").read(interleaved).reshape(weights.shape)
    assert np.array_equal(interleaved_f32, got)


@pytest.mark.parametrize(
    "qcfg",
    [
        {"quant_method": "nvfp4", "group_size": 16},
        {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
    ],
)
def test_e2e_nvfp4_via_readers(qcfg: dict[str, Any]):
    codes = np.arange(64, dtype=np.uint8).reshape(2, 32) % 16
    packed = _pack_nibbles_low_high(codes)
    raw_scales = np.array([[0.5, 1.5], [1.0, 0.25]], dtype=np.float32)
    block_scales_u8 = encode_fp8_e4m3(raw_scales)
    global_scale = np.float32(0.125)
    prefix = "model.layers.0.self_attn.q_proj"

    blob = _build_safetensors(
        {
            f"{prefix}.weight_packed": ("U8", list(packed.shape), packed.tobytes()),
            f"{prefix}.weight_scale": ("U8", list(block_scales_u8.shape), block_scales_u8.tobytes()),
            f"{prefix}.weight_scale_2": ("F32", [], global_scale.tobytes()),
        }
    )
    tensors = _load_safetensors_via_readers(blob)
    assert tensors[f"{prefix}.weight_scale_2"].shape == ()

    qinfo = detect_quantization_config({"quantization_config": qcfg})
    assert qinfo == {"method": "nvfp4", "fmt": "e2m1", "scale_fmt": "e4m3", "group_size": 16}

    got = dequantize_quantized_tensor(prefix, tensors, qinfo)
    ref = dequantize_nvfp4(packed, block_scales_u8, global_scale, group_size=16)
    assert np.array_equal(got, ref)
    assert got.dtype == np.float32


@pytest.mark.parametrize("qtype,lut", [("nf4", BNB_NF4_LUT), ("fp4", BNB_FP4_LUT)])
def test_e2e_bnb_4bit_single_and_double_quant_via_readers(qtype: str, lut: np.ndarray):
    n_elem = 128
    blocksize = 64
    codes = (np.arange(n_elem, dtype=np.uint8) * 5 + 3) % 16
    packed = _pack_nibbles_high_low(codes)
    absmax = np.array([0.75, 1.5], dtype=np.float32)
    prefix = "model.layers.1.mlp.gate_proj"

    # Single quantization through real safetensors buffer
    blob_single = _build_safetensors(
        {
            f"{prefix}.weight": ("U8", list(packed.shape), packed.tobytes()),
            f"{prefix}.weight.absmax": ("F32", list(absmax.shape), absmax.tobytes()),
        }
    )
    tensors_single = _load_safetensors_via_readers(blob_single)
    qinfo_single = detect_quantization_config(
        {
            "quantization_config": {
                "quant_method": "bitsandbytes",
                "load_in_4bit": True,
                "bnb_4bit_quant_type": qtype,
                "bnb_4bit_blocksize": blocksize,
            }
        }
    )
    assert qinfo_single is not None
    got_single = dequantize_quantized_tensor(prefix, tensors_single, qinfo_single)
    ref_single = dequantize_bnb_4bit(packed, absmax, quant_type=qtype, blocksize=blocksize)
    assert np.array_equal(got_single, ref_single)

    # Double quantization with 0-d nested_offset scalar tensor
    nested_map = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    absmax_u8 = np.array([16, 224], dtype=np.uint8)
    nested_absmax = np.array([2.0], dtype=np.float32)
    nested_offset = np.float32(0.0625)
    expected_scales = nested_map[absmax_u8] * nested_absmax[0] + nested_offset
    expected_dq = (lut[codes] * np.repeat(expected_scales, blocksize)).astype(np.float32)

    blob_dq = _build_safetensors(
        {
            f"{prefix}.weight": ("U8", list(packed.shape), packed.tobytes()),
            f"{prefix}.weight.absmax": ("U8", list(absmax_u8.shape), absmax_u8.tobytes()),
            f"{prefix}.weight.nested_absmax": ("F32", list(nested_absmax.shape), nested_absmax.tobytes()),
            f"{prefix}.weight.nested_quant_map": ("F32", list(nested_map.shape), nested_map.tobytes()),
            f"{prefix}.weight.nested_offset": ("F32", [], nested_offset.tobytes()),
        }
    )
    tensors_dq = _load_safetensors_via_readers(blob_dq)
    qinfo_dq = detect_quantization_config(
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
    assert qinfo_dq is not None and qinfo_dq["double_quant"] is True
    got_dq = dequantize_quantized_tensor(prefix, tensors_dq, qinfo_dq)
    assert np.allclose(got_dq, expected_dq, atol=1e-6)


@pytest.mark.parametrize("nbits", [2, 4, 8])
def test_e2e_hqq_2_4_8_bit_via_readers(nbits: int):
    rng = np.random.default_rng(3093 + nbits)
    max_val = (1 << nbits) - 1
    q = rng.integers(0, max_val + 1, size=(4, 16), dtype=np.uint8)
    if nbits == 8:
        packed = q
    elif nbits == 4:
        packed = _pack_nibbles_high_low(q).reshape(4, 8)
    else:
        packed = _pack_2bit_msb(q)

    scale = np.array([[0.25], [0.5], [0.125], [1.0]], dtype=np.float32)
    zero = np.array([[1.0], [0.5], [0.0], [2.0]], dtype=np.float32)
    prefix = "model.layers.2.self_attn.v_proj"

    blob = _build_safetensors(
        {
            f"{prefix}.W_q": ("U8", list(packed.shape), packed.tobytes()),
            f"{prefix}.scale": ("F32", list(scale.shape), scale.tobytes()),
            f"{prefix}.zero": ("F32", list(zero.shape), zero.tobytes()),
        }
    )
    tensors = _load_safetensors_via_readers(blob)
    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": "hqq", "nbits": nbits, "group_size": 16}}
    )
    assert qinfo is not None and qinfo["method"] == "hqq" and qinfo["nbits"] == nbits

    got = dequantize_quantized_tensor(prefix, tensors, qinfo)
    ref = dequantize_hqq(packed, scale, zero, nbits=nbits, group_size=16)
    assert np.array_equal(got, ref)
    assert got.dtype == np.float32


@pytest.mark.parametrize(
    "raw_method,expected_fragment",
    [
        ("exl2", "EXL2/ExLlamaV2 variable-bit safetensors is not supported"),
        ("EXL2", "EXL2/ExLlamaV2 variable-bit safetensors is not supported"),
        ("exllama", "EXL2/ExLlamaV2 variable-bit safetensors is not supported"),
        ("exllamav2", "EXL2/ExLlamaV2 variable-bit safetensors is not supported"),
        ("aqlm", "AQLM additive codebook quantization is not supported"),
        ("AQLM", "AQLM additive codebook quantization is not supported"),
        ("quip", "QuIP# Hadamard/lattice codebook quantization is not supported"),
        ("quip#", "QuIP# Hadamard/lattice codebook quantization is not supported"),
        ("QuIP#", "QuIP# Hadamard/lattice codebook quantization is not supported"),
        ("quip_sharp", "QuIP# Hadamard/lattice codebook quantization is not supported"),
        ("quip-sharp", "QuIP# Hadamard/lattice codebook quantization is not supported"),
        ("quipsharp", "QuIP# Hadamard/lattice codebook quantization is not supported"),
        ("mystery_q", "unknown format"),
        ("smoothquant", "unknown format"),
    ],
)
def test_standardized_unsupported_quant_diagnostics(raw_method: str, expected_fragment: str):
    supported_csv = ", ".join(SUPPORTED_QUANT_METHODS)
    norm = raw_method.strip().lower()

    with pytest.raises(ValueError) as exc_detect:
        detect_quantization_config({"quantization_config": {"quant_method": raw_method}})
    msg_detect = str(exc_detect.value)
    assert f"Unsupported quantization method {norm!r}" in msg_detect
    assert expected_fragment in msg_detect
    assert supported_csv in msg_detect

    with pytest.raises(ValueError) as exc_deq:
        dequantize_quantized_tensor("model.layers.0", {}, {"method": raw_method})
    msg_deq = str(exc_deq.value)
    assert msg_deq == msg_detect


def test_missing_method_and_invalid_safetensors_header_diagnostics():
    supported_csv = ", ".join(SUPPORTED_QUANT_METHODS)
    with pytest.raises(ValueError, match=supported_csv):
        detect_quantization_config({"quantization_config": {"bits": 4}})
    with pytest.raises(ValueError, match=supported_csv):
        dequantize_quantized_tensor("model.layers.0", {}, {})

    # Truncated safetensors payload must fail header validation
    header = {"w": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}}
    hb = json.dumps(header).encode("utf-8")
    truncated = struct.pack("<Q", len(hb)) + hb + b"\x00" * 8
    with pytest.raises(ValueError, match="exceeds payload size"):
        _load_safetensors_via_readers(truncated)

    # Unsupported safetensors dtype must fail source_of
    with pytest.raises(ValueError, match="is not read"):
        source_of("w", "I4")


@pytest.mark.parametrize(
    "quant_info,match",
    [
        ({"method": "mxfp4"}, "Missing MXFP4 blocks tensor"),
        ({"method": "nvfp4"}, "Missing NVFP4 packed weight tensor"),
        ({"method": "bitsandbytes"}, "Missing bitsandbytes packed weight tensor"),
        ({"method": "hqq"}, "Missing HQQ packed weight tensor"),
    ],
)
def test_missing_companion_tensors_raise_explicit_errors(quant_info: dict[str, Any], match: str):
    with pytest.raises(ValueError, match=match):
        dequantize_quantized_tensor("model.layers.0.proj", {}, quant_info)


def test_e2e_bnb_8bit_via_readers():
    rng = np.random.default_rng(313708)
    w_i8 = rng.integers(-127, 128, size=(8, 16), dtype=np.int8)
    scb = rng.uniform(0.25, 2.5, size=(8,)).astype(np.float32)
    prefix = "model.layers.0.self_attn.o_proj"

    blob = _build_safetensors(
        {
            f"{prefix}.weight": ("I8", list(w_i8.shape), w_i8.tobytes()),
            f"{prefix}.SCB": ("F32", list(scb.shape), scb.tobytes()),
        }
    )
    tensors = _load_safetensors_via_readers(blob)
    assert tensors[f"{prefix}.weight"].dtype == np.int8

    qinfo = detect_quantization_config({"quantization_config": {"quant_method": "bitsandbytes", "load_in_8bit": True}})
    assert qinfo is not None and qinfo["method"] == "bitsandbytes" and qinfo["bits"] == 8

    got = dequantize_quantized_tensor(prefix, tensors, qinfo)
    ref = dequantize_bnb_8bit(w_i8, scb)
    assert np.array_equal(got, ref)
    assert got.dtype == np.float32


@pytest.mark.parametrize("method", ["awq", "gptq"])
@pytest.mark.parametrize("bits", [2, 3, 8])
def test_e2e_awq_gptq_non_4bit_via_readers(method: str, bits: int):
    rng = np.random.default_rng(313720 + bits + (0 if method == "awq" else 50))
    in_f, out_f, group_size = 32, 32, 16
    n_groups = in_f // group_size
    max_q = (1 << bits) - 1
    prefix = f"model.layers.0.mlp.{method}_{bits}b"

    w_q = rng.integers(0, max_q + 1, size=(in_f, out_f), dtype=np.uint8)
    scales = rng.uniform(0.1, 0.5, size=(n_groups, out_f)).astype(np.float16)

    if method == "awq":
        z_q = rng.integers(0, max_q + 1, size=(n_groups, out_f), dtype=np.uint8)
        qweight = pack_awq_int32(w_q, bits=bits)
        qzeros = pack_awq_int32(z_q, bits=bits)
        ref = dequantize_awq(qweight, qzeros, scales, group_size=group_size, bits=bits)
    else:
        z_q = rng.integers(1, max_q + 1, size=(n_groups, out_f), dtype=np.uint8)
        qweight = pack_gptq_qweight(w_q, bits=bits)
        qzeros = pack_gptq_qzeros(z_q, bits=bits, zero_offset=1)
        ref = dequantize_gptq(qweight, qzeros, scales, group_size=group_size, bits=bits)

    blob = _build_safetensors(
        {
            f"{prefix}.qweight": ("I32", list(qweight.shape), qweight.tobytes()),
            f"{prefix}.qzeros": ("I32", list(qzeros.shape), qzeros.tobytes()),
            f"{prefix}.scales": ("F16", list(scales.shape), scales.tobytes()),
        }
    )
    tensors = _load_safetensors_via_readers(blob)
    assert tensors[f"{prefix}.qweight"].dtype == np.int32

    qinfo = detect_quantization_config(
        {"quantization_config": {"quant_method": method, "bits": bits, "group_size": group_size}}
    )
    assert qinfo is not None and qinfo["method"] == method and qinfo["bits"] == bits
    got = dequantize_quantized_tensor(prefix, tensors, qinfo)
    assert np.allclose(got, ref, atol=1e-6)
