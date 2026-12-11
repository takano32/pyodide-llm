"""tests/unit/test_fp8_comprehensive.py (T1126):
Comprehensive verification of OCP FP8 E4M3FN and E5M2 lookup tables, special values (subnormals,
max finite, Inf/NaN), per-tensor, per-row, and 2D block scaling (including DeepSeek 128x128 and
non-multiple tail shapes), plus streaming repack parity.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.fp8 import (
    FP8_E4M3_LUT,
    FP8_E5M2_LUT,
    decode_fp8_e4m3,
    decode_fp8_e5m2,
    dequantize_fp8_e4m3,
    dequantize_fp8_e5m2,
    encode_fp8_e4m3,
    encode_fp8_e5m2,
    stream_repack_fp8,
)


def test_e4m3fn_and_e5m2_special_code_points():
    # E4M3FN: 0x00=+0, 0x80=-0, 0x01=2^-9 (min subnormal), 0x7E=448.0 (max finite), 0x7F/0xFF=NaN
    assert FP8_E4M3_LUT[0x00] == 0.0
    assert FP8_E4M3_LUT[0x01] == pytest.approx(2.0**-9)
    assert FP8_E4M3_LUT[0x7E] == pytest.approx(448.0)
    assert FP8_E4M3_LUT[0xFE] == pytest.approx(-448.0)
    assert np.isnan(FP8_E4M3_LUT[0x7F]) and np.isnan(FP8_E4M3_LUT[0xFF])
    assert int(np.sum(np.isfinite(FP8_E4M3_LUT))) == 254

    # E5M2: 0x00=+0, 0x01=2^-16 (min subnormal), 0x7B=57344.0 (max finite), 0x7C=+Inf, 0xFC=-Inf, 0x7D..0x7F/0xFD..0xFF=NaN
    assert FP8_E5M2_LUT[0x00] == 0.0
    assert FP8_E5M2_LUT[0x01] == pytest.approx(2.0**-16)
    assert FP8_E5M2_LUT[0x7B] == pytest.approx(57344.0)
    assert FP8_E5M2_LUT[0xFB] == pytest.approx(-57344.0)
    assert np.isposinf(FP8_E5M2_LUT[0x7C]) and np.isneginf(FP8_E5M2_LUT[0xFC])
    for code in (0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF):
        assert np.isnan(FP8_E5M2_LUT[code])
    assert int(np.sum(np.isfinite(FP8_E5M2_LUT))) == 248


@pytest.mark.parametrize("shape", [(128, 128), (256, 256), (200, 192)])
@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_fp8_128x128_deepseek_block_scaling_and_non_aligned_tails(shape: tuple[int, int], fmt: str):
    rng = np.random.default_rng(77 + shape[0] + (0 if fmt == "e4m3" else 1))
    rows, cols = shape
    br, bc = 128, 128
    gr, gc = (rows + br - 1) // br, (cols + bc - 1) // bc
    scales = rng.uniform(0.01, 0.5, size=(gr, gc)).astype(np.float32)

    encode = encode_fp8_e4m3 if fmt == "e4m3" else encode_fp8_e5m2
    decode = decode_fp8_e4m3 if fmt == "e4m3" else decode_fp8_e5m2
    dequant = dequantize_fp8_e4m3 if fmt == "e4m3" else dequantize_fp8_e5m2

    raw_vals = rng.normal(0.0, 2.0, size=shape).astype(np.float32)
    codes = encode(raw_vals)
    got = dequant(codes, scales, block_size=(br, bc))

    expected_scale = np.repeat(np.repeat(scales, br, axis=0), bc, axis=1)[:rows, :cols]
    expected = decode(codes) * expected_scale
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_fp8_per_tensor_and_per_row_scaling(fmt: str):
    rng = np.random.default_rng(88 + (0 if fmt == "e4m3" else 1))
    shape = (64, 96)
    encode = encode_fp8_e4m3 if fmt == "e4m3" else encode_fp8_e5m2
    decode = decode_fp8_e4m3 if fmt == "e4m3" else decode_fp8_e5m2
    dequant = dequantize_fp8_e4m3 if fmt == "e4m3" else dequantize_fp8_e5m2

    codes = encode(rng.normal(0.0, 1.5, size=shape).astype(np.float32))
    # Per-tensor scalar scale
    scalar = np.float32(0.125)
    np.testing.assert_allclose(dequant(codes, scalar), decode(codes) * scalar, rtol=1e-6, atol=1e-7)
    # Per-row (rows,) and (rows, 1)
    row_scales = rng.uniform(0.05, 0.4, size=(shape[0],)).astype(np.float32)
    np.testing.assert_allclose(dequant(codes, row_scales), decode(codes) * row_scales[:, None], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        dequant(codes, row_scales[:, None]), decode(codes) * row_scales[:, None], rtol=1e-6, atol=1e-7
    )


def test_fp8_stream_repack_parity_and_error_guards():
    rng = np.random.default_rng(99)
    codes = encode_fp8_e4m3(rng.normal(0.0, 1.0, size=(200, 128)).astype(np.float32))
    scales = rng.uniform(0.05, 0.25, size=(2, 1)).astype(np.float32)
    full = dequantize_fp8_e4m3(codes, scales, block_size=(128, 128))
    streamed = b"".join(stream_repack_fp8(codes, scales, target="float32", block_size=(128, 128), row_chunk=64))
    np.testing.assert_allclose(np.frombuffer(streamed, dtype=np.float32).reshape(200, 128), full, atol=1e-7)

    # Error guards for NaN/Inf codes and mismatched block grids
    with pytest.raises(ValueError, match="NaN codes"):
        dequantize_fp8_e4m3(np.array([[0x7F]], dtype=np.uint8), 1.0)
    with pytest.raises(ValueError, match="non-finite codes"):
        dequantize_fp8_e5m2(np.array([[0x7C]], dtype=np.uint8), 1.0)
    with pytest.raises(ValueError, match="does not match expected block grid"):
        dequantize_fp8_e4m3(codes, np.ones((2, 2), dtype=np.float32), block_size=(64, 64))
    with pytest.raises(ValueError, match="non-finite values"):
        dequantize_fp8_e4m3(codes, np.array([[np.nan], [1.0]], dtype=np.float32), block_size=(128, 128))
