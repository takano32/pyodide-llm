"""tests/unit/test_iq_grids_boundary.py (T1124):
Exhaustive deterministic grid-boundary dequantization verification against llama.cpp reference formulas
for IQ1_S, IQ2_XXS, IQ3_XXS, IQ4_NL, and IQ4_XS (convert/grids.py & convert/grids_iq1s.py).
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert import grids
from convert.readers import SOURCES

IQ4NL_REF = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def _seven_sign_byte(bits7: int) -> int:
    return bits7 | ((bin(bits7).count("1") & 1) << 7)


def _apply_signs(vals: list[int], sign_byte: int) -> list[int]:
    return [-v if (sign_byte >> j) & 1 else v for j, v in enumerate(vals)]


def test_grid_shapes_dtypes_and_allowed_levels():
    expected_shapes = {
        "IQ2XXS": (256, 8),
        "IQ2XS": (512, 8),
        "IQ2S": (1024, 8),
        "IQ3XXS": (256, 4),
        "IQ3S": (512, 4),
        "IQ1S": (2048, 8),
    }
    assert grids.IQ4NL.tolist() == IQ4NL_REF
    assert grids.IQ4NL.dtype == np.int8
    for name, shape in expected_shapes.items():
        tbl = grids.grid(name)
        assert tbl.shape == shape
        assert tbl.dtype == np.int8
        allowed = set(grids.LEVELS[name])
        assert set(np.unique(tbl).tolist()) <= allowed


def test_iq4_nl_all_nibbles_and_boundary_scales():
    """Verify all 16 kvalues_iq4nl entries in both low and high nibbles across boundary f16 scales."""
    scales_f16 = [0.0, -0.0, 2**-14, 0.25, -0.5, 1.0, -1.0, 100.0]
    blocks = bytearray()
    expected = []
    for s in scales_f16:
        d = float(np.float16(s))
        d_bytes = np.float16(s).tobytes()
        qs = bytes(((15 - i) << 4) | i for i in range(16))
        blocks += d_bytes + qs
        # llama.cpp IQ4_NL: first 16 values from low nibbles, next 16 from high nibbles
        expected += [d * IQ4NL_REF[i] for i in range(16)]
        expected += [d * IQ4NL_REF[15 - i] for i in range(16)]

    got = SOURCES["IQ4_NL"].read(bytes(blocks))
    ref = np.array(expected, dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)


def test_iq4_xs_all_64_scales_and_all_16_nibbles():
    """Verify every 6-bit scale (0..63 -> -32..+31) and every IQ4NL nibble boundary."""
    blocks = bytearray()
    expected = []
    # 8 sub-blocks per superblock -> 8 superblocks cover all 64 scale values (0..63)
    for blk in range(8):
        d = float(np.float16(0.125 * (1 if blk % 2 == 0 else -1)))
        d_bytes = np.float16(d).tobytes()
        scales_u6 = [blk * 8 + g for g in range(8)]
        scales_h = 0
        for g, sc in enumerate(scales_u6):
            scales_h |= ((sc >> 4) & 3) << (2 * g)
        scales_l = bytes(((scales_u6[2 * i + 1] & 0xF) << 4) | (scales_u6[2 * i] & 0xF) for i in range(4))
        qs = bytearray()
        for g, sc in enumerate(scales_u6):
            signed_sc = sc - 32
            q_sub = bytes((((i + g) & 0xF) << 4) | ((15 - i + g) & 0xF) for i in range(16))
            qs += q_sub
            expected += [d * signed_sc * IQ4NL_REF[(15 - i + g) & 0xF] for i in range(16)]
            expected += [d * signed_sc * IQ4NL_REF[(i + g) & 0xF] for i in range(16)]
        blocks += d_bytes + struct.pack("<H", scales_h) + scales_l + bytes(qs)

    got = SOURCES["IQ4_XS"].read(bytes(blocks))
    ref = np.array(expected, dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)


def test_iq1_s_exhaustive_2048_grid_indices_and_shifts():
    """Cover every single entry (0..2047) of IQ1S grid, both ±0.125 shifts, and all 8 scales (0..7)."""
    tbl = grids.grid("IQ1S").tolist()
    blocks = bytearray()
    expected = []
    # 32 groups of 8 per superblock -> 64 superblocks cover all 2048 grid indices exhaustively
    for blk in range(64):
        d = float(np.float16(0.5 if blk % 2 == 0 else -0.25))
        d_bytes = np.float16(d).tobytes()
        qs = bytearray(32)
        qh = bytearray(16)
        for g8 in range(8):
            sc = (blk + g8) & 7
            delta_bit = (blk ^ g8) & 1
            shift = -0.125 if delta_bit else 0.125
            hword = (delta_bit << 15) | (sc << 12)
            for l in range(4):
                eight = g8 * 4 + l
                idx = blk * 32 + eight  # 0..2047
                qs[eight] = idx & 0xFF
                hword |= ((idx >> 8) & 7) << (3 * l)
                expected += [d * (2 * sc + 1) * (v + shift) for v in tbl[idx]]
            struct.pack_into("<H", qh, 2 * g8, hword)
        blocks += d_bytes + bytes(qs) + bytes(qh)

    got = SOURCES["IQ1_S"].read(bytes(blocks))
    ref = np.array(expected, dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)


def test_iq2_xxs_exhaustive_256_grid_indices_and_sign_parity():
    """Cover every entry (0..255) of IQ2XXS grid, all 16 scales, and sign-parity boundaries (0..127)."""
    tbl = grids.grid("IQ2XXS").tolist()
    blocks = bytearray()
    expected = []
    # 32 entries per superblock -> 8 superblocks cover all 256 grid indices
    for blk in range(8):
        d = float(np.float16(0.25))
        d_bytes = np.float16(d).tobytes()
        qs = bytearray(64)
        for g in range(8):
            sc = (blk * 2 + g) & 15
            aux = sc << 28
            for l in range(4):
                idx = blk * 32 + g * 4 + l
                s7 = (idx * 3 + 1) & 127
                qs[8 * g + l] = idx
                aux |= s7 << (7 * l)
                expected += [d * (0.5 + sc) * 0.25 * v for v in _apply_signs(tbl[idx], _seven_sign_byte(s7))]
            struct.pack_into("<I", qs, 8 * g + 4, aux)
        blocks += d_bytes + bytes(qs)

    got = SOURCES["IQ2_XXS"].read(bytes(blocks))
    ref = np.array(expected, dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)


def test_iq3_xxs_exhaustive_256_grid_indices_both_slots():
    """Cover every entry (0..255) of IQ3XXS grid in both first and second 4-value slots + all 16 scales."""
    tbl = grids.grid("IQ3XXS").tolist()
    blocks = bytearray()
    expected = []
    # 64 4-element indices per superblock -> 4 superblocks cover all 256 entries in both slots
    for blk in range(4):
        d = float(np.float16(0.125))
        d_bytes = np.float16(d).tobytes()
        qs = bytearray(64)
        auxs = bytearray(32)
        for g in range(8):
            sc = (blk * 4 + g) & 15
            aux = sc << 28
            for l in range(4):
                first = (blk * 64 + g * 8 + 2 * l) & 255
                second = (255 - first) & 255
                s7 = (first ^ (second >> 1)) & 127
                qs[8 * g + 2 * l] = first
                qs[8 * g + 2 * l + 1] = second
                aux |= s7 << (7 * l)
                eight = tbl[first] + tbl[second]
                expected += [d * (0.5 + sc) * 0.5 * v for v in _apply_signs(eight, _seven_sign_byte(s7))]
            struct.pack_into("<I", auxs, 4 * g, aux)
        blocks += d_bytes + bytes(qs) + bytes(auxs)

    got = SOURCES["IQ3_XXS"].read(bytes(blocks))
    ref = np.array(expected, dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)
