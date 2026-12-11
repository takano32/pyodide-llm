"""tests/unit/test_quant_k_iq_blocks.py (T1553+):
Dedicated unit & reference-parity tests for K-quant, legacy block-32, and i-quant decoders
in `convert/superblocks.py` and `convert/readers.py`.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.readers import SOURCES
from convert.superblocks import AT_ONCE, SUPERBLOCKS, q2_k


def _ref_q2_k_block(block: bytes) -> np.ndarray:
    """Independent scalar reference matching llama.cpp `dequantize_row_q2_K`."""
    assert len(block) == 84
    scales = block[0:16]
    qs = block[16:80]
    d = float(np.frombuffer(block[80:82], dtype="<f2")[0])
    dmin = float(np.frombuffer(block[82:84], dtype="<f2")[0])
    out = np.empty(256, dtype=np.float32)
    is_idx = 0
    out_idx = 0
    for half in range(2):
        q_off = half * 32
        for shift in (0, 2, 4, 6):
            for l_grp in range(2):
                sc = scales[is_idx] & 0x0F
                m = (scales[is_idx] >> 4) & 0x0F
                is_idx += 1
                dl = np.float32(d) * np.float32(sc)
                ml = np.float32(dmin) * np.float32(m)
                base = q_off + l_grp * 16
                for i in range(16):
                    q_val = (qs[base + i] >> shift) & 0x03
                    out[out_idx] = dl * np.float32(q_val) - ml
                    out_idx += 1
    return out


# ---------------------------------------------------------------------------
# T1553: Q2_K superblock boundaries & zero-scale / zero-dmin NaN defense
# ---------------------------------------------------------------------------


def test_t1553_q2_k_matches_scalar_reference_across_superblocks():
    rng = np.random.default_rng(1553)
    n_blocks = 5
    raw = bytearray()
    expected = []
    for _ in range(n_blocks):
        blk = bytearray(rng.integers(0, 256, size=84, dtype=np.uint8).tobytes())
        # Finite f16 scales d and dmin
        blk[80:82] = struct.pack("<e", float(rng.uniform(-2.0, 2.0)))
        blk[82:84] = struct.pack("<e", float(rng.uniform(0.0, 1.5)))
        raw.extend(blk)
        expected.append(_ref_q2_k_block(bytes(blk)))

    got = SOURCES["Q2_K"].read(bytes(raw))
    ref = np.concatenate(expected)
    assert got.dtype == np.float32
    assert got.shape == (n_blocks * 256,)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-6)


def test_t1553_q2_k_zero_scale_subnormal_and_max_f16_never_produce_nan():
    # Case 1: all-zero block (d=0, dmin=0, scales=0)
    zero_blk = bytes(84)
    out_zero = SOURCES["Q2_K"].read(zero_blk)
    assert out_zero.shape == (256,)
    assert np.all(np.isfinite(out_zero))
    assert np.all(out_zero == 0.0)

    # Case 2: d=0, non-zero dmin and scales (tests minimum-only path with zero scale)
    blk_zero_d = bytearray(84)
    blk_zero_d[0:16] = bytes([0xF0] * 16)  # sc=0, m=15
    blk_zero_d[16:80] = bytes([0xFF] * 64)
    blk_zero_d[80:82] = struct.pack("<e", 0.0)
    blk_zero_d[82:84] = struct.pack("<e", 0.25)
    out_zero_d = SOURCES["Q2_K"].read(bytes(blk_zero_d))
    assert np.all(np.isfinite(out_zero_d))
    np.testing.assert_allclose(out_zero_d, np.full(256, -3.75, dtype=np.float32), atol=1e-6)

    # Case 3: smallest positive f16 subnormal (0x0001) and largest finite f16 (0x7bff = 65504.0)
    for d_bits, dmin_bits in ((0x0001, 0x0001), (0x7BFF, 0x7BFF), (0x0400, 0x0000)):
        blk = bytearray(84)
        blk[0:16] = bytes([0xFF] * 16)
        blk[16:80] = bytes([0xAA] * 64)
        blk[80:82] = struct.pack("<H", d_bits)
        blk[82:84] = struct.pack("<H", dmin_bits)
        out = SOURCES["Q2_K"].read(bytes(blk))
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out, _ref_q2_k_block(bytes(blk)), rtol=1e-6, atol=1e-12)


def test_t1553_q2_k_chunk_boundary_empty_and_truncated_input():
    # Empty buffer returns empty float32 array
    empty = SOURCES["Q2_K"].read(b"")
    assert empty.dtype == np.float32 and empty.shape == (0,)

    # Truncated / non-multiple of 84 bytes raises ValueError
    for bad_len in (1, 42, 83, 85, 167):
        with pytest.raises(ValueError):
            SOURCES["Q2_K"].read(bytes(bad_len))

    # Crosses AT_ONCE chunk boundary (AT_ONCE + 3 blocks)
    n_blocks = AT_ONCE + 3
    blk = bytearray(84)
    blk[0:16] = bytes([0x12] * 16)  # sc=2, m=1
    blk[16:80] = bytes([0xE4] * 64)  # q = 0,1,2,3 across shifts
    blk[80:82] = struct.pack("<e", 0.5)
    blk[82:84] = struct.pack("<e", 0.25)
    raw = bytes(blk) * n_blocks
    out = SOURCES["Q2_K"].read(raw)
    assert out.shape == (n_blocks * 256,)
    ref_one = _ref_q2_k_block(bytes(blk))
    np.testing.assert_array_equal(out[:256], ref_one)
    np.testing.assert_array_equal(out[-256:], ref_one)
    # Direct q2_k helper matches reader wrapper
    assert SUPERBLOCKS["Q2_K"][1] == 84
    np.testing.assert_array_equal(q2_k(np.frombuffer(bytes(blk), dtype=np.uint8).reshape(1, 84)).reshape(-1), ref_one)
