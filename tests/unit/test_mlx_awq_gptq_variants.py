"""T3111: Comprehensive variant & hardening tests for MLX 4/8-bit affine and AWQ/GPTQ 4-bit."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.awq_gptq import (
    dequantize_awq_4bit,
    dequantize_gptq_4bit,
    pack_awq_int32,
    pack_gptq_qweight,
    pack_gptq_qzeros,
    repack_weight_matrix,
    unpack_awq_int32,
    unpack_gptq_qweight,
    unpack_gptq_qzeros,
)
from convert.mlx import (
    MlxSafetensorsReader,
    dequantize_mlx_affine,
    is_mlx_quantized,
    quantize_mlx_affine,
    resolve_mlx_quant_params,
)


def _build_safetensors(tensors: dict[str, tuple[np.ndarray, str]]) -> bytes:
    header: dict[str, dict[str, object]] = {}
    body = bytearray()
    for name, (arr, dtype) in tensors.items():
        if dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype == "BF16":
            u32 = np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)
            raw = (u32 >> np.uint32(16)).astype("<u2").tobytes()
        elif dtype == "U32":
            raw = np.ascontiguousarray(arr, dtype="<u4").tobytes()
        elif dtype == "I32":
            raw = np.ascontiguousarray(arr, dtype="<i4").tobytes()
        else:
            raise ValueError(f"Unsupported test dtype {dtype}")
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [start, start + len(raw)]}
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(body)


# ------------------------------------------------------------------ MLX 4-bit / 8-bit affine
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_mlx_affine_numerical_accuracy_and_constant_groups(bits: int, group_size: int) -> None:
    rng = np.random.default_rng(3111 + bits * 10 + group_size)
    mat = rng.uniform(-2.0, 2.0, size=(8, 256)).astype(np.float32)
    # Include a constant group to confirm zero-span handling stays finite and exact.
    mat[0, :group_size] = 0.375

    packed, scales, biases = quantize_mlx_affine(mat, group_size=group_size, bits=bits)
    rec = dequantize_mlx_affine(packed, scales, biases, group_size=group_size, bits=bits)

    assert rec.dtype == np.float32
    assert rec.shape == mat.shape
    np.testing.assert_allclose(rec[0, :group_size], 0.375, atol=1e-6)
    max_step = float(np.max(scales)) * 0.51 + 1e-5
    assert float(np.max(np.abs(mat - rec))) <= max_step


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_mlx_affine_exact_reference_from_reader_i32(bits: int, group_size: int) -> None:
    rng = np.random.default_rng(4111 + bits * 10 + group_size)
    mat = rng.normal(0.0, 1.0, size=(2, 4, 128)).astype(np.float32)
    packed, scales, biases = quantize_mlx_affine(mat, group_size=group_size, bits=bits)
    ref = dequantize_mlx_affine(packed, scales, biases, group_size=group_size, bits=bits)

    raw = _build_safetensors(
        {
            "language_model.model.layers.0.proj.weight": (packed.view(np.int32), "I32"),
            "language_model.model.layers.0.proj.scales": (scales, "F32"),
            "language_model.model.layers.0.proj.biases": (biases, "F32"),
        }
    )
    reader = MlxSafetensorsReader(raw, group_size=group_size, bits=bits)
    got = reader.read("model.layers.0.proj.weight")
    np.testing.assert_allclose(got, ref, atol=1e-6)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_mlx_rejects_non_finite_scales_and_biases(bad_val: float) -> None:
    packed, scales, biases = quantize_mlx_affine(np.ones((2, 64), dtype=np.float32), group_size=64, bits=4)

    bad_s = scales.copy()
    bad_s[0, 0] = bad_val
    with pytest.raises(ValueError, match="scales must contain only finite values"):
        dequantize_mlx_affine(packed, bad_s, biases, group_size=64, bits=4)

    bad_b = biases.copy()
    bad_b[1, 0] = bad_val
    with pytest.raises(ValueError, match="biases must contain only finite values"):
        dequantize_mlx_affine(packed, scales, bad_b, group_size=64, bits=4)


def test_mlx_validation_and_overflow_rejection() -> None:
    packed, scales, biases = quantize_mlx_affine(np.ones((2, 64), dtype=np.float32), group_size=64, bits=4)

    with pytest.raises(ValueError, match="must not be None"):
        dequantize_mlx_affine(None, scales, biases)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be None"):
        dequantize_mlx_affine(packed, None, biases)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be None"):
        dequantize_mlx_affine(packed, scales, None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="integer dtype"):
        dequantize_mlx_affine(packed.astype(np.float32), scales, biases)
    with pytest.raises(ValueError, match="empty tensor"):
        dequantize_mlx_affine(np.empty((2, 0), dtype=np.uint32), np.empty((2, 0), dtype=np.float32), np.empty((2, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="real numeric dtype"):
        dequantize_mlx_affine(packed, np.ones_like(scales, dtype=np.bool_), biases)

    # Overflow during dequantization (finite scale * q exceeds float32)
    packed_max = np.full((1, 8), 0xFFFFFFFF, dtype=np.uint32)
    huge_s = np.full((1, 1), 1e38, dtype=np.float32)
    zero_b = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite values"):
        dequantize_mlx_affine(packed_max, huge_s, zero_b, group_size=64, bits=4)

    # Overflow during quantization (max - min exceeds float32)
    extreme = np.zeros((1, 64), dtype=np.float32)
    extreme[0, 0] = -3e38
    extreme[0, 1] = 3e38
    with pytest.raises(ValueError, match="scale range overflow"):
        quantize_mlx_affine(extreme, group_size=64, bits=4)

    # Config validation
    with pytest.raises(ValueError, match="boolean"):
        resolve_mlx_quant_params({"quantization": {"bits": True, "group_size": 64}})
    with pytest.raises(ValueError, match="Invalid MLX group_size"):
        resolve_mlx_quant_params({"quantization": {"bits": 4, "group_size": 30}})
    assert is_mlx_quantized(
        {"quantization": {"bits": 4, "group_size": 30}},
        {
            "w.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [0, 64]},
            "w.scales": {"dtype": "F16", "shape": [2, 1], "data_offsets": [64, 68]},
            "w.biases": {"dtype": "F16", "shape": [2, 1], "data_offsets": [68, 72]},
        },
    ) is False


# ------------------------------------------------------------------ AWQ / GPTQ variants
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("sym", [False, True])
def test_awq_sym_and_asym_across_group_sizes(group_size: int, sym: bool) -> None:
    rng = np.random.default_rng(5111 + group_size + int(sym))
    in_f, out_f = 256, 32
    n_groups = in_f // group_size
    w_u4 = rng.integers(0, 16, size=(in_f, out_f), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.2, size=(n_groups, out_f)).astype(np.float16)
    qw = pack_awq_int32(w_u4)

    if sym:
        z_ref = np.full((n_groups, out_f), 8, dtype=np.uint8)
        got = dequantize_awq_4bit(qw, None, scales, group_size=group_size, sym=True)
        got_explicit = dequantize_awq_4bit(qw, pack_awq_int32(z_ref), scales, group_size=group_size, sym=True)
        np.testing.assert_allclose(got, got_explicit, atol=1e-6)
    else:
        z_ref = rng.integers(0, 16, size=(n_groups, out_f), dtype=np.uint8)
        got = dequantize_awq_4bit(qw, pack_awq_int32(z_ref), scales, group_size=group_size, sym=False)

    expected = (
        (w_u4.reshape(n_groups, group_size, out_f).astype(np.float32) - z_ref[:, None, :].astype(np.float32))
        * scales[:, None, :].astype(np.float32)
    ).reshape(in_f, out_f).T
    np.testing.assert_allclose(got, expected, atol=1e-6)
    assert np.array_equal(unpack_awq_int32(qw), w_u4)


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("desc_act", [False, True])
def test_gptq_sym_asym_desc_act_across_group_sizes(group_size: int, sym: bool, desc_act: bool) -> None:
    rng = np.random.default_rng(6111 + group_size + int(sym) * 2 + int(desc_act))
    in_f, out_f = 256, 32
    n_groups = in_f // group_size
    w_u4 = rng.integers(0, 16, size=(in_f, out_f), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.25, size=(n_groups, out_f)).astype(np.float16)
    qw = pack_gptq_qweight(w_u4)
    g_idx = rng.permutation(np.repeat(np.arange(n_groups, dtype=np.int32), group_size)) if desc_act else None

    if sym:
        zeros = np.full((n_groups, out_f), 8, dtype=np.uint8)
        got = dequantize_gptq_4bit(qw, None, scales, group_size=group_size, g_idx=g_idx, sym=True, desc_act=desc_act)
        qz = pack_gptq_qzeros(zeros, zero_offset=1)
        got_explicit = dequantize_gptq_4bit(qw, qz, scales, group_size=group_size, g_idx=g_idx, sym=True, desc_act=desc_act)
        np.testing.assert_allclose(got, got_explicit, atol=1e-6)
        assert np.array_equal(unpack_gptq_qzeros(qz, zero_offset=1), zeros)
    else:
        zeros = rng.integers(1, 16, size=(n_groups, out_f), dtype=np.uint8)
        qz = pack_gptq_qzeros(zeros, zero_offset=1)
        got = dequantize_gptq_4bit(qw, qz, scales, group_size=group_size, g_idx=g_idx, sym=False, desc_act=desc_act)

    if g_idx is not None:
        expected = ((w_u4.astype(np.float32) - zeros[g_idx].astype(np.float32)) * scales[g_idx].astype(np.float32)).T
    else:
        expected = (
            (w_u4.reshape(n_groups, group_size, out_f).astype(np.float32) - zeros[:, None, :].astype(np.float32))
            * scales[:, None, :].astype(np.float32)
        ).reshape(in_f, out_f).T

    np.testing.assert_allclose(got, expected, atol=1e-6)
    assert np.array_equal(unpack_gptq_qweight(qw), w_u4)


def test_awq_gptq_invalid_metadata_and_dtype_validation() -> None:
    awq_qw = pack_awq_int32(np.zeros((64, 16), dtype=np.uint8))
    awq_qz = pack_awq_int32(np.zeros((2, 16), dtype=np.uint8))
    gptq_qw = pack_gptq_qweight(np.zeros((64, 16), dtype=np.uint8))
    gptq_qz = pack_gptq_qzeros(np.full((2, 16), 8, dtype=np.uint8), zero_offset=1)
    sc = np.ones((2, 16), dtype=np.float32)

    # Missing qzeros allowed only when sym=True
    with pytest.raises(ValueError, match="Missing required quantized tensor: qzeros"):
        dequantize_awq_4bit(awq_qw, None, sc, group_size=32, sym=False)
    with pytest.raises(ValueError, match="Missing required quantized tensor: qzeros"):
        dequantize_gptq_4bit(gptq_qw, None, sc, group_size=32, sym=False)

    # desc_act=True requires g_idx
    with pytest.raises(ValueError, match="desc_act=True requires g_idx"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, sc, group_size=32, desc_act=True, g_idx=None)

    # Non-bool sym / desc_act
    with pytest.raises(ValueError, match="AWQ sym must be a boolean"):
        dequantize_awq_4bit(awq_qw, awq_qz, sc, group_size=32, sym=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="GPTQ sym must be a boolean"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, sc, group_size=32, sym="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="GPTQ desc_act must be a boolean"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, sc, group_size=32, desc_act=1)  # type: ignore[arg-type]

    # Invalid group_size / zero_offset
    with pytest.raises(ValueError, match="group_size must be a positive integer"):
        dequantize_awq_4bit(awq_qw, awq_qz, sc, group_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size must be a positive integer"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, sc, group_size=0)
    with pytest.raises(ValueError, match="zero_offset must be an integer"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, sc, group_size=32, zero_offset=-1)
    with pytest.raises(ValueError, match="zero_offset must be an integer"):
        unpack_gptq_qzeros(gptq_qz, zero_offset=True)  # type: ignore[arg-type]

    # Invalid dtypes
    with pytest.raises(ValueError, match="integer dtype"):
        dequantize_awq_4bit(awq_qw.astype(np.float32), awq_qz, sc, group_size=32)
    with pytest.raises(ValueError, match="integer dtype"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, sc, group_size=32, g_idx=np.zeros((64,), dtype=np.float32))
    with pytest.raises(ValueError, match="real numeric dtype"):
        dequantize_gptq_4bit(gptq_qw, gptq_qz, np.ones_like(sc, dtype=np.bool_), group_size=32)

    # Non-finite overflow on output
    awq_qw_max = pack_awq_int32(np.full((64, 16), 15, dtype=np.uint8))
    huge_sc = np.full((2, 16), 1e38, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite values"):
        dequantize_awq_4bit(awq_qw_max, awq_qz, huge_sc, group_size=32)

    # Repack validation
    with pytest.raises(ValueError, match="non-empty 2D"):
        repack_weight_matrix(np.zeros((16,), dtype=np.float32), target="float16")
    with pytest.raises(ValueError, match="non-finite"):
        bad = np.zeros((4, 32), dtype=np.float32)
        bad[0, 0] = np.inf
        repack_weight_matrix(bad, target="float32")
