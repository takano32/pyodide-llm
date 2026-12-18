"""Unit tests for OCP FP8 E5M2 LUT, dtype-parameterized helpers, and mixed E4M3FN/E5M2 tensors (T3118)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from convert.fp8 import (
    FP8_E4M3_LUT,
    FP8_E4M3_MAX,
    FP8_E5M2_LUT,
    FP8_E5M2_MAX,
    decode_fp8,
    decode_fp8_e4m3,
    decode_fp8_e5m2,
    dequantize_fp8,
    dequantize_fp8_e4m3,
    dequantize_fp8_e5m2,
    encode_fp8,
    encode_fp8_e5m2,
    normalize_fp8_dtype,
    stream_repack_fp8,
)


def _reference_e5m2_value(code: int) -> float:
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 2) & 0x1F
    mant = code & 0x03
    if exp == 0x1F:
        return math.copysign(math.inf, sign) if mant == 0 else math.nan
    if exp == 0:
        return math.copysign((2.0**-14) * (mant / 4.0), sign)
    return sign * (2.0 ** (exp - 15)) * (1.0 + mant / 4.0)


def test_fp8_e5m2_lut_all_256_codes_exact() -> None:
    assert FP8_E5M2_LUT.shape == (256,)
    assert FP8_E5M2_LUT.dtype == np.float32
    assert FP8_E5M2_LUT.flags.writeable is False

    finite_count = 0
    inf_count = 0
    nan_count = 0

    for code in range(256):
        got = float(FP8_E5M2_LUT[code])
        exp = _reference_e5m2_value(code)
        if math.isnan(exp):
            assert math.isnan(got), f"code 0x{code:02X} expected NaN, got {got!r}"
            nan_count += 1
        elif math.isinf(exp):
            assert math.isinf(got) and math.copysign(1.0, got) == math.copysign(1.0, exp), (
                f"code 0x{code:02X} expected {exp!r}, got {got!r}"
            )
            inf_count += 1
        else:
            assert got == exp, f"code 0x{code:02X} expected {exp!r}, got {got!r}"
            assert math.copysign(1.0, got) == math.copysign(1.0, exp), (
                f"code 0x{code:02X} sign mismatch: expected {exp!r}, got {got!r}"
            )
            finite_count += 1

    assert finite_count == 248
    assert inf_count == 2
    assert nan_count == 6
    assert FP8_E5M2_LUT[0x00] == 0.0 and not np.signbit(FP8_E5M2_LUT[0x00])
    assert FP8_E5M2_LUT[0x80] == 0.0 and np.signbit(FP8_E5M2_LUT[0x80])
    assert FP8_E5M2_LUT[0x01] == np.float32(2.0**-16)
    assert FP8_E5M2_LUT[0x03] == np.float32(3.0 * (2.0**-16))
    assert FP8_E5M2_LUT[0x04] == np.float32(2.0**-14)
    assert FP8_E5M2_LUT[0x7B] == np.float32(FP8_E5M2_MAX) == np.float32(57344.0)
    assert FP8_E5M2_LUT[0xFB] == np.float32(-57344.0)
    assert np.isposinf(FP8_E5M2_LUT[0x7C])
    assert np.isneginf(FP8_E5M2_LUT[0xFC])
    for nan_code in (0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF):
        assert np.isnan(FP8_E5M2_LUT[nan_code])


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("e5m2", "e5m2"),
        ("float8_e5m2", "e5m2"),
        ("F8_E5M2", "e5m2"),
        ("fp8_e5m2", "e5m2"),
        ("e4m3", "e4m3fn"),
        ("e4m3fn", "e4m3fn"),
        ("float8_e4m3fn", "e4m3fn"),
        ("FP8_E4M3FN", "e4m3fn"),
    ],
)
def test_normalize_fp8_dtype_aliases(alias: str, expected: str) -> None:
    assert normalize_fp8_dtype(alias) == expected


def test_normalize_fp8_dtype_rejects_invalid() -> None:
    for bad in ("", "fp16", "e3m4", "int8", None):
        with pytest.raises(ValueError, match="Unsupported FP8 dtype"):
            normalize_fp8_dtype(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype", ["e5m2", "float8_e5m2"])
def test_fp8_e5m2_dequant_per_tensor_per_row_and_2d_block(dtype: str) -> None:
    rng = np.random.default_rng(3118)
    shape = (200, 192)
    br, bc = 128, 128
    vals = rng.normal(0.0, 2.5, size=shape).astype(np.float32)

    codes = encode_fp8(vals, dtype=dtype)
    np.testing.assert_array_equal(codes, encode_fp8_e5m2(vals))
    decoded = decode_fp8(codes, dtype=dtype)
    np.testing.assert_array_equal(decoded, decode_fp8_e5m2(codes))

    # Per-tensor scalar scale
    scalar = np.float32(0.125)
    got_scalar = dequantize_fp8(codes, scalar, dtype=dtype)
    np.testing.assert_allclose(got_scalar, dequantize_fp8_e5m2(codes, scalar), rtol=1e-6, atol=1e-7)

    # Per-row scaling: (rows,) and (rows, 1)
    row_scales = rng.uniform(0.05, 0.5, size=(shape[0],)).astype(np.float32)
    np.testing.assert_allclose(
        dequantize_fp8(codes, row_scales, dtype=dtype),
        decoded * row_scales[:, None],
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        dequantize_fp8(codes, row_scales[:, None], dtype=dtype),
        decoded * row_scales[:, None],
        rtol=1e-6,
        atol=1e-7,
    )

    # 2D block scaling with non-multiple tail shape (200x192 with 128x128 blocks -> 2x2 grid)
    gr, gc = (shape[0] + br - 1) // br, (shape[1] + bc - 1) // bc
    block_scales = rng.uniform(0.02, 0.4, size=(gr, gc)).astype(np.float32)
    expanded = np.repeat(np.repeat(block_scales, br, axis=0), bc, axis=1)[: shape[0], : shape[1]]
    got_block = dequantize_fp8(codes, block_scales, dtype=dtype, block_size=(br, bc))
    np.testing.assert_allclose(got_block, decoded * expanded, rtol=1e-6, atol=1e-7)


def test_mixed_e4m3fn_and_e5m2_tensors_and_stream_repack() -> None:
    rng = np.random.default_rng(3119)
    specs = [
        ("layer0.weight", "float8_e4m3fn", (128, 64), (1, 1)),
        ("layer1.weight", "e5m2", (192, 128), (2, 1)),
        ("layer2.weight", "e4m3fn", (128, 128), (1, 1)),
        ("layer3.weight", "float8_e5m2", (64, 64), (1, 1)),
    ]

    for _name, dtype, shape, grid in specs:
        vals = rng.normal(0.0, 1.5, size=shape).astype(np.float32)
        codes = encode_fp8(vals, dtype=dtype)
        scales = rng.uniform(0.05, 0.25, size=grid).astype(np.float32)
        got = dequantize_fp8(codes, scales, dtype=dtype, block_size=(128, 128))
        expected = (
            dequantize_fp8_e5m2(codes, scales, block_size=(128, 128))
            if normalize_fp8_dtype(dtype) == "e5m2"
            else dequantize_fp8_e4m3(codes, scales, block_size=(128, 128))
        )
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-7)

        streamed = b"".join(
            chunk
            for chunk in stream_repack_fp8(
                codes, scales, target="float32", block_size=(128, 128), row_chunk=64, dtype=dtype
            )
            if isinstance(chunk, bytes)
        )
        np.testing.assert_allclose(
            np.frombuffer(streamed, dtype=np.float32).reshape(shape), expected, atol=1e-7
        )

    # Confirm E4M3FN LUT remains untouched and distinct from E5M2
    assert FP8_E4M3_LUT[0x7E] == np.float32(FP8_E4M3_MAX) == np.float32(448.0)
    assert np.isnan(FP8_E4M3_LUT[0x7F]) and np.isnan(FP8_E4M3_LUT[0xFF])
    assert decode_fp8(np.array([0x7B], dtype=np.uint8), dtype="e5m2")[0] == np.float32(57344.0)
    assert decode_fp8_e4m3(np.array([0x7E], dtype=np.uint8))[0] == np.float32(448.0)
