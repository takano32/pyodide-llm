"""T845.3 unit tests for MXFP4 (FP4 E2M1 + E8M0) decoding, readers.py registration, and stream conversion."""

import numpy as np
from convert.mxfp4 import (
    FP4_E2M1_LUT,
    dequantize_mxfp4_interleaved,
    dequantize_mxfp4_split,
    e8m0_to_float32,
    pack_mxfp4_interleaved,
    quantize_mxfp4,
)
from convert.readers import GGUF_TENSORS, SOURCES
from engine.packing import quantize


def test_e8m0_and_lut_values():
    assert FP4_E2M1_LUT[0] == 0.0
    assert FP4_E2M1_LUT[7] == 6.0
    assert FP4_E2M1_LUT[15] == -6.0
    exps = e8m0_to_float32(np.array([0, 120, 127, 130, 255], dtype=np.uint8))
    assert np.isclose(exps[0], 2.0**-127, rtol=1e-6)
    assert np.isclose(exps[1], 2.0**-7, rtol=1e-6)
    assert exps[2] == 1.0
    assert exps[3] == 8.0
    assert exps[4] == 0.0


def test_mxfp4_split_and_interleaved_roundtrip():
    rng = np.random.default_rng(845)
    x = (rng.standard_normal((4, 64), dtype=np.float32) * 0.5).astype(np.float32)

    blocks, scales = quantize_mxfp4(x)
    assert blocks.shape == (4, 32)
    assert scales.shape == (4, 2)
    dec_split = dequantize_mxfp4_split(blocks, scales)
    assert dec_split.shape == x.shape

    raw = pack_mxfp4_interleaved(x)
    assert len(raw) == (x.size // 32) * 17
    dec_inter = dequantize_mxfp4_interleaved(raw).reshape(x.shape)
    assert np.array_equal(dec_split, dec_inter)

    # Relative L2 error for 4-bit MXFP4 on Gaussian weights should be small (~8-15%)
    rel_err = float(np.linalg.norm(dec_split - x) / np.linalg.norm(x))
    assert rel_err < 0.2


def test_mxfp4_registered_in_readers_and_stream_to_int8():
    assert "MXFP4" in SOURCES
    assert SOURCES["MXFP4"].values == 32
    assert SOURCES["MXFP4"].size == 17
    assert GGUF_TENSORS[39] == "MXFP4"

    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 64), dtype=np.float32)
    raw = pack_mxfp4_interleaved(x)
    widened = SOURCES["MXFP4"].read(raw).reshape(8, 64)
    q_int8, q_scales = quantize(widened)
    reconstructed = (q_int8.reshape(-1, 32).astype(np.float32) * q_scales.reshape(-1, 1)).reshape(8, 64)
    # Re-quantizing widened MXFP4 into int8 preserves MXFP4 values tightly
    assert np.allclose(reconstructed, widened, atol=0.05)


def test_mxfp4_superblocks_fixture_digest():
    """Verify tests/fixtures/superblocks.json['mxfp4'] matches 64-bit NumPy reader digest for smoke.ts."""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent / "lib"))
    import superblock_cases

    fixture = json.loads((Path(__file__).parent.parent / "fixtures" / "superblocks.json").read_text())
    src = SOURCES["MXFP4"]
    got = superblock_cases.digest(src.read(superblock_cases.blocks("MXFP4", src.size)))
    assert fixture["mxfp4"] == {"MXFP4": got}


def test_mxfp4_all_256_e8m0_exponents_and_all_16_e2m1_levels():
    import pytest

    all_e = np.arange(256, dtype=np.uint8)
    decoded = e8m0_to_float32(all_e)
    assert decoded[0] == np.float32(2.0**-127)
    assert decoded[255] == np.float32(0.0)
    for e in range(1, 255):
        assert decoded[e] == np.float32(2.0 ** (e - 127))

    # All 16 E2M1 levels in a single 32-element block (repeated twice) round-trip exactly at scale=1.0
    block = np.tile(FP4_E2M1_LUT, 2).reshape(1, 32)
    b, s = quantize_mxfp4(block)
    assert s[0, 0] == 127
    got = dequantize_mxfp4_split(b, s)
    np.testing.assert_array_equal(got, block)

    # Error guards for non-finite inputs and non-multiple-of-32 shapes
    with pytest.raises(ValueError, match="multiple of 32"):
        quantize_mxfp4(np.zeros((1, 30), dtype=np.float32))
    bad = np.zeros((1, 32), dtype=np.float32)
    bad[0, 5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        quantize_mxfp4(bad)


def test_mxfp4_zero_blocks_subnormals_and_clipping_boundaries():
    # Zero blocks (+0.0, -0.0) and e8m0=255 sentinel decode cleanly to 0.0 without NaN
    zeros = np.zeros((3, 32), dtype=np.float32)
    zeros[1] = -0.0
    b, s = quantize_mxfp4(zeros)
    assert np.all(s == 0)
    assert np.all(dequantize_mxfp4_split(b, s) == 0.0)

    sentinel_dec = dequantize_mxfp4_split(np.full((1, 16), 0x7F, dtype=np.uint8), np.array([[255]], dtype=np.uint8))
    assert np.all(sentinel_dec == 0.0) and np.all(np.isfinite(sentinel_dec))

    # Ultra-small subnormal block stays finite with e8m0=0
    tiny = np.full((1, 32), 2.0**-127, dtype=np.float32)
    b_t, s_t = quantize_mxfp4(tiny)
    assert s_t[0, 0] == 0
    dec_t = dequantize_mxfp4_split(b_t, s_t)
    assert np.all(np.isfinite(dec_t))
    np.testing.assert_allclose(dec_t, tiny, rtol=1e-6)

    # Large finite block near upper E8M0 range stays finite and preserves sign + clipping ceiling
    big = np.zeros((1, 32), dtype=np.float32)
    big[0, 0] = 1.0e37
    big[0, 1] = -1.0e37
    big[0, 2] = 5.0e36
    b_big, s_big = quantize_mxfp4(big)
    dec_big = dequantize_mxfp4_split(b_big, s_big)
    assert np.all(np.isfinite(dec_big))
    assert dec_big[0, 0] > 0 and dec_big[0, 1] < 0
    assert np.isclose(dec_big[0, 0], -dec_big[0, 1])
