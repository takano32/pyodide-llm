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
