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


# ---------------------------------------------------------------------------
# T1554: Q3_K sign-bit expansion & hmask / 6-bit scale Python reference parity
# ---------------------------------------------------------------------------


def _ref_q3_k_block(block: bytes) -> np.ndarray:
    """Independent scalar reference matching llama.cpp `dequantize_row_q3_K`."""
    assert len(block) == 110
    hmask = block[0:32]
    qs = block[32:96]
    raw_scales = block[96:108]
    d = np.float32(np.frombuffer(block[108:110], dtype="<f2")[0])

    scales = [0] * 16
    for j in range(8):
        scales[j] = raw_scales[j] & 0x0F
        scales[j + 8] = (raw_scales[j] >> 4) & 0x0F
    for k in range(4):
        for j in range(4):
            scales[4 * k + j] |= ((raw_scales[8 + j] >> (2 * k)) & 0x03) << 4

    out = np.empty(256, dtype=np.float32)
    is_idx = 0
    out_idx = 0
    for half in range(2):
        q_off = half * 32
        for j in range(4):
            shift = 2 * j
            m_bit = 1 << (4 * half + j)
            for l_grp in range(2):
                dl = d * np.float32(scales[is_idx] - 32)
                is_idx += 1
                base = l_grp * 16
                for i in range(16):
                    q_val = (qs[q_off + base + i] >> shift) & 0x03
                    if not (hmask[base + i] & m_bit):
                        q_val -= 4
                    out[out_idx] = dl * np.float32(q_val)
                    out_idx += 1
    return out


def test_t1554_q3_k_matches_scalar_reference_and_scale_sign_boundaries():
    rng = np.random.default_rng(1554)
    n_blocks = 6
    raw = bytearray()
    expected = []
    for _ in range(n_blocks):
        blk = bytearray(rng.integers(0, 256, size=110, dtype=np.uint8).tobytes())
        blk[108:110] = struct.pack("<e", float(rng.uniform(-1.5, 1.5)))
        raw.extend(blk)
        expected.append(_ref_q3_k_block(bytes(blk)))

    got = SOURCES["Q3_K"].read(bytes(raw))
    ref = np.concatenate(expected)
    assert got.dtype == np.float32
    assert got.shape == (n_blocks * 256,)
    np.testing.assert_array_equal(got, ref)

    # Boundary scales: s=0 (-32), s=32 (0), s=63 (+31) with d=1.0
    blk = bytearray(110)
    blk[0:32] = bytes([0xFF] * 32)  # all hmask bits set -> q in 0..3
    blk[32:96] = bytes([0x55] * 64)  # every 2-bit q == 1
    # Group 0: s=0, Group 1: s=32 (low=0, high=2), Group 2: s=63 (low=15, high=3)
    blk[96 + 0] = 0x00
    blk[96 + 1] = 0x00
    blk[96 + 2] = 0x0F
    blk[96 + 8 + 1] = 0x02  # group 1 high bits = 2 -> 32
    blk[96 + 8 + 2] = 0x03  # group 2 high bits = 3 -> 48 + 15 = 63
    blk[108:110] = struct.pack("<e", 1.0)
    out = SOURCES["Q3_K"].read(bytes(blk))
    np.testing.assert_allclose(out[0:16], -32.0)
    np.testing.assert_allclose(out[16:32], 0.0)
    np.testing.assert_allclose(out[32:48], 31.0)


def test_t1554_q3_k_hmask_single_bit_toggle_targets_exact_weight():
    base_blk = bytearray(110)
    # Set all 16 group scales to s = 33 (so s - 32 = +1): low=1 in both nibbles, high=2 in all 2-bit slots
    base_blk[96:104] = bytes([0x11] * 8)
    base_blk[104:108] = bytes([0xAA] * 4)
    base_blk[108:110] = struct.pack("<e", 1.0)
    base_out = SOURCES["Q3_K"].read(bytes(base_blk))
    # With hmask=0 and qs=0, every weight is 1.0 * (0 - 4) = -4.0
    np.testing.assert_array_equal(base_out, np.full(256, -4.0, dtype=np.float32))

    # Flip a sample of (byte_idx, bit_idx) in hmask and verify exact single-weight delta (+4.0)
    for byte_idx in (0, 15, 16, 31):
        for bit_idx in range(8):
            mod = bytearray(base_blk)
            mod[byte_idx] = 1 << bit_idx
            mod_out = SOURCES["Q3_K"].read(bytes(mod))
            diff = mod_out - base_out
            changed = np.flatnonzero(diff != 0.0)
            expected_pos = bit_idx * 32 + byte_idx
            assert list(changed) == [expected_pos]
            assert diff[expected_pos] == 4.0

    # Non-multiple of 110 bytes raises ValueError
    with pytest.raises(ValueError):
        SOURCES["Q3_K"].read(bytes(109))


# ---------------------------------------------------------------------------
# T1555: Q4_0 / Q4_1 min offset & IEEE f16 scale precision verification
# ---------------------------------------------------------------------------


def test_t1555_q4_0_and_q4_1_nibble_layout_and_min_offset():
    # Low nibbles = 0..15 (weights 0..15), high nibbles = 15..0 (weights 16..31)
    qs = bytes((i | ((15 - i) << 4)) for i in range(16))

    # Q4_0: d * (q - 8)
    d = np.float16(0.125)
    raw_q4_0 = struct.pack("<e", float(d)) + qs
    got_q4_0 = SOURCES["Q4_0"].read(raw_q4_0)
    expected_q = np.array([*range(16), *range(15, -1, -1)], dtype=np.float32)
    ref_q4_0 = np.float32(d) * (expected_q - np.float32(8.0))
    assert got_q4_0.dtype == np.float32
    np.testing.assert_array_equal(got_q4_0, ref_q4_0)

    # Q4_1: d * q + m (including negative min offset and d=0 pure offset)
    for d_val, m_val in ((0.25, -1.5), (0.0, -3.25), (0.0625, 0.0), (-0.5, 2.5)):
        d16, m16 = np.float16(d_val), np.float16(m_val)
        raw_q4_1 = struct.pack("<ee", float(d16), float(m16)) + qs
        got_q4_1 = SOURCES["Q4_1"].read(raw_q4_1)
        ref_q4_1 = np.float32(d16) * expected_q + np.float32(m16)
        assert np.all(np.isfinite(got_q4_1))
        np.testing.assert_array_equal(got_q4_1, ref_q4_1)


def test_t1555_q4_0_and_q4_1_ieee_f16_scale_sweep_and_truncation():
    qs = bytes((i * 17) & 0xFF for i in range(16))
    expected_q = np.array([*(b & 0x0F for b in qs), *((b >> 4) & 0x0F for b in qs)], dtype=np.float32)

    # IEEE 754 float16 bit patterns: +0, -0, min subnormal, max subnormal, min normal, 1.0, -1.0, max finite
    f16_patterns = (0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF)
    for bits in f16_patterns:
        d_f32 = np.frombuffer(struct.pack("<H", bits), dtype="<f2").astype(np.float32)[0]
        raw_0 = struct.pack("<H", bits) + qs
        out_0 = SOURCES["Q4_0"].read(raw_0)
        assert np.all(np.isfinite(out_0))
        np.testing.assert_array_equal(out_0, d_f32 * (expected_q - np.float32(8.0)))

        raw_1 = struct.pack("<HH", bits, 0x3800) + qs  # m = 0.5
        out_1 = SOURCES["Q4_1"].read(raw_1)
        assert np.all(np.isfinite(out_1))
        np.testing.assert_array_equal(out_1, d_f32 * expected_q + np.float32(0.5))

    with pytest.raises(ValueError):
        SOURCES["Q4_0"].read(bytes(17))
    with pytest.raises(ValueError):
        SOURCES["Q4_1"].read(bytes(19))


# ---------------------------------------------------------------------------
# T1556: Q5_0 / Q5_1 5th-bit pack restoration & non-32-multiple guard
# ---------------------------------------------------------------------------


def test_t1556_q5_0_and_q5_1_fifth_bit_restoration_all_32_positions():
    # Encode weights 0..31 (low 4 bits in qs, 5th bit in qh bit j)
    qs = bytes((i | ((i & 0x0F) << 4)) for i in range(16))
    # Weights 0..15 have 5th bit 0; weights 16..31 have 5th bit 1 -> qh = 0xFFFF0000
    qh = struct.pack("<I", 0xFFFF0000)
    d = np.float16(0.5)
    m = np.float16(-2.0)

    out_q5_0 = SOURCES["Q5_0"].read(struct.pack("<e", float(d)) + qh + qs)
    ref_q5_0 = np.float32(d) * (np.arange(32, dtype=np.float32) - np.float32(16.0))
    np.testing.assert_array_equal(out_q5_0, ref_q5_0)

    out_q5_1 = SOURCES["Q5_1"].read(struct.pack("<ee", float(d), float(m)) + qh + qs)
    ref_q5_1 = np.float32(d) * np.arange(32, dtype=np.float32) + np.float32(m)
    np.testing.assert_array_equal(out_q5_1, ref_q5_1)

    # Single-bit sweep across all 32 bits of qh
    zero_qs = bytes(16)
    for j in range(32):
        qh_j = struct.pack("<I", 1 << j)
        got0 = SOURCES["Q5_0"].read(struct.pack("<e", 1.0) + qh_j + zero_qs)
        expected0 = np.full(32, -16.0, dtype=np.float32)
        expected0[j] = 0.0
        np.testing.assert_array_equal(got0, expected0)

        got1 = SOURCES["Q5_1"].read(struct.pack("<ee", 1.0, 0.25) + qh_j + zero_qs)
        expected1 = np.full(32, 0.25, dtype=np.float32)
        expected1[j] = 16.25
        np.testing.assert_array_equal(got1, expected1)


def test_t1556_q5_0_and_q5_1_reject_non_32_multiple_and_truncated_blocks():
    from convert.gguf import gguf_model

    meta = {
        "general.architecture": "llama",
        "llama.block_count": 1,
        "llama.embedding_length": 30,
        "llama.feed_forward_length": 64,
        "llama.attention.head_count": 2,
        "llama.attention.head_count_kv": 2,
        "llama.context_length": 128,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
    }
    for ggml_type, name in ((6, "Q5_0"), (7, "Q5_1")):
        tensors = {"token_embd.weight": {"type": ggml_type, "shape": [8, 30], "offset": 0}}
        with pytest.raises(ValueError, match=f"{name}.*not a multiple of 32"):
            gguf_model(meta, tensors, base=64)

    with pytest.raises(ValueError):
        SOURCES["Q5_0"].read(bytes(21))
    with pytest.raises(ValueError):
        SOURCES["Q5_1"].read(bytes(23))


# ---------------------------------------------------------------------------
# T1557: Q5_K 6-bit scale expansion & llama.cpp reference parity (err < 1e-4)
# ---------------------------------------------------------------------------


def _ref_get_scale_min_k4(j: int, q: bytes) -> tuple[int, int]:
    """Exact mirror of llama.cpp `get_scale_min_k4`."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def _ref_q5_k_block(block: bytes) -> np.ndarray:
    """Independent scalar reference matching llama.cpp `dequantize_row_q5_K`."""
    assert len(block) == 176
    d = np.float32(np.frombuffer(block[0:2], dtype="<f2")[0])
    dmin = np.float32(np.frombuffer(block[2:4], dtype="<f2")[0])
    scales = block[4:16]
    qh = block[16:48]
    qs = block[48:176]

    out = np.empty(256, dtype=np.float32)
    is_idx = 0
    u1, u2 = 1, 2
    out_idx = 0
    for chunk in range(4):
        sc1, m1 = _ref_get_scale_min_k4(is_idx, scales)
        sc2, m2 = _ref_get_scale_min_k4(is_idx + 1, scales)
        is_idx += 2
        d1, min1 = d * np.float32(sc1), dmin * np.float32(m1)
        d2, min2 = d * np.float32(sc2), dmin * np.float32(m2)
        q_off = chunk * 32
        for l_idx in range(32):
            hi1 = 16 if (qh[l_idx] & u1) else 0
            out[out_idx + l_idx] = d1 * np.float32((qs[q_off + l_idx] & 0x0F) + hi1) - min1
        for l_idx in range(32):
            hi2 = 16 if (qh[l_idx] & u2) else 0
            out[out_idx + 32 + l_idx] = d2 * np.float32((qs[q_off + l_idx] >> 4) + hi2) - min2
        out_idx += 64
        u1 <<= 2
        u2 <<= 2
    return out


def test_t1557_q5_k_six_bit_scales_roundtrip_and_llama_cpp_parity():
    from convert.superblocks import pack_six_bit_scales, six_bit_scales

    # Exhaustive 6-bit (0..63) roundtrip across all 8 (sc, m) slots
    rng = np.random.default_rng(1557)
    sc_in = rng.integers(0, 64, size=(64, 8), dtype=np.uint8)
    m_in = rng.integers(0, 64, size=(64, 8), dtype=np.uint8)
    sc_in[0] = np.array([0, 1, 15, 16, 31, 32, 48, 63], dtype=np.uint8)
    m_in[0] = np.array([63, 48, 32, 31, 16, 15, 1, 0], dtype=np.uint8)
    packed = pack_six_bit_scales(sc_in, m_in)
    sc_out, m_out = six_bit_scales(packed)
    np.testing.assert_array_equal(sc_out, sc_in)
    np.testing.assert_array_equal(m_out, m_in)

    # Multi-superblock parity against independent llama.cpp scalar reference (< 1e-4; exact float32)
    n_blocks = 8
    raw = bytearray()
    expected = []
    for _ in range(n_blocks):
        blk = bytearray(rng.integers(0, 256, size=176, dtype=np.uint8).tobytes())
        blk[0:2] = struct.pack("<e", float(rng.uniform(-1.0, 1.0)))
        blk[2:4] = struct.pack("<e", float(rng.uniform(0.0, 1.0)))
        raw.extend(blk)
        expected.append(_ref_q5_k_block(bytes(blk)))

    got = SOURCES["Q5_K"].read(bytes(raw))
    ref = np.concatenate(expected)
    assert got.dtype == np.float32
    assert got.shape == (n_blocks * 256,)
    max_err = float(np.max(np.abs(got - ref)))
    assert max_err < 1e-4
    np.testing.assert_array_equal(got, ref)

    with pytest.raises(ValueError):
        SOURCES["Q5_K"].read(bytes(175))


# ---------------------------------------------------------------------------
# T1558: Q8_0 / Q8_1 symmetric rounding, max clipping & unsupported Q8_1 guard
# ---------------------------------------------------------------------------


def test_t1558_q8_0_decode_roundtrip_clipping_and_q8_1_refusal():
    from convert.gguf import gguf_model
    from convert.superblocks import quantize_int8_imatrix
    from engine.packing import quantize

    # 1. Q8_0 exact decode across full int8 range (-128..127) and multiple scales
    vals_a = np.arange(-128, -96, dtype=np.int8)
    vals_b = np.arange(96, 128, dtype=np.int8)
    d_a, d_b = np.float16(0.03125), np.float16(0.25)
    raw = struct.pack("<e", float(d_a)) + vals_a.tobytes() + struct.pack("<e", float(d_b)) + vals_b.tobytes()
    got = SOURCES["Q8_0"].read(raw)
    ref = np.concatenate([vals_a.astype(np.float32) * np.float32(d_a), vals_b.astype(np.float32) * np.float32(d_b)])
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, ref)

    # 2. Symmetric quantization rounding & [-127, 127] max clipping (never emits -128)
    w = np.linspace(-10.0, 10.0, 32, dtype=np.float32).reshape(1, 32)
    q, s = quantize(w)
    assert q.dtype == np.int8
    assert int(q.min()) >= -127 and int(q.max()) <= 127
    # Symmetric: q[i] == -q[31 - i]
    np.testing.assert_array_equal(q[0], -q[0, ::-1])
    # All-zero group produces zero scale and zero int8 (no NaN)
    q0, s0 = quantize(np.zeros((1, 32), dtype=np.float32))
    assert float(s0[0]) == 0.0 and np.all(q0 == 0)

    # 3. Asymmetric-outlier input with imatrix-weighted int8 clips strictly within [-127, 127]
    asym = np.concatenate([np.full(31, 0.1, dtype=np.float32), np.array([-50.0], dtype=np.float32)]).reshape(1, 32)
    imp = np.concatenate([np.full(31, 100.0, dtype=np.float32), np.array([1.0], dtype=np.float32)])
    q_im, s_im = quantize_int8_imatrix(asym, imp)
    assert int(q_im.min()) >= -127 and int(q_im.max()) <= 127
    assert np.all(np.isfinite(s_im))

    # 4. Q8_1 (ggml type 9) is supported (T3071) while truly unsupported types (e.g. type 24 / I8) are refused
    meta = {
        "general.architecture": "llama",
        "llama.block_count": 1,
        "llama.embedding_length": 32,
        "llama.feed_forward_length": 64,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 4,
        "llama.context_length": 128,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
    }
    q8_1_header, _ = gguf_model(meta, {"token_embd.weight": {"type": 9, "shape": [8, 32], "offset": 0}}, base=64)
    assert q8_1_header["model.embed_tokens.weight"]["dtype"] == "Q8_1"
    with pytest.raises(ValueError, match="ggml type 24, which is not read"):
        gguf_model(meta, {"token_embd.weight": {"type": 24, "shape": [8, 32], "offset": 0}}, base=64)

    with pytest.raises(ValueError):
        SOURCES["Q8_0"].read(bytes(33))


# ---------------------------------------------------------------------------
# T1559: IQ2_XS / IQ2_S codebook index bounds & reference table parity
# ---------------------------------------------------------------------------


def _ref_iq2_xs_block(block: bytes, iq2xs_grid: np.ndarray) -> np.ndarray:
    """Independent scalar reference matching llama.cpp `dequantize_row_iq2_xs`."""
    assert len(block) == 74
    d = np.float32(np.frombuffer(block[0:2], dtype="<f2")[0])
    qs = np.frombuffer(block[2:66], dtype="<u2")
    scales = block[66:74]
    out = np.empty(256, dtype=np.float32)
    for ib32 in range(8):
        s_lo = np.float32(0.5 + (scales[ib32] & 0x0F)) * np.float32(0.25) * d
        s_hi = np.float32(0.5 + (scales[ib32] >> 4)) * np.float32(0.25) * d
        for l_idx in range(4):
            w = int(qs[ib32 * 4 + l_idx])
            g_idx = w & 511
            sign7 = w >> 9
            sign8 = sign7 | ((bin(sign7).count("1") & 1) << 7)
            sc = s_lo if l_idx < 2 else s_hi
            base = ib32 * 32 + l_idx * 8
            for j in range(8):
                sgn = np.float32(-1.0) if (sign8 & (1 << j)) else np.float32(1.0)
                out[base + j] = sc * np.float32(iq2xs_grid[g_idx, j]) * sgn
    return out


def _ref_iq2_s_block(block: bytes, iq2s_grid: np.ndarray) -> np.ndarray:
    """Independent scalar reference matching llama.cpp `dequantize_row_iq2_s`."""
    assert len(block) == 82
    d = np.float32(np.frombuffer(block[0:2], dtype="<f2")[0])
    qs = block[2:34]
    sign_bytes = block[34:66]
    qh = block[66:74]
    scales = block[74:82]
    out = np.empty(256, dtype=np.float32)
    for ib32 in range(8):
        s_lo = np.float32(0.5 + (scales[ib32] & 0x0F)) * np.float32(0.25) * d
        s_hi = np.float32(0.5 + (scales[ib32] >> 4)) * np.float32(0.25) * d
        for l_idx in range(4):
            g_idx = qs[ib32 * 4 + l_idx] | (((qh[ib32] >> (2 * l_idx)) & 0x03) << 8)
            sgn_byte = sign_bytes[ib32 * 4 + l_idx]
            sc = s_lo if l_idx < 2 else s_hi
            base = ib32 * 32 + l_idx * 8
            for j in range(8):
                sgn = np.float32(-1.0) if (sgn_byte & (1 << j)) else np.float32(1.0)
                out[base + j] = sc * np.float32(iq2s_grid[g_idx, j]) * sgn
    return out


def test_t1559_iq2_xs_and_iq2_s_codebook_bounds_and_reference_parity():
    from convert.grids import grid
    from convert.superblocks import SEVEN

    g_xs = grid("IQ2XS")
    g_s = grid("IQ2S")
    assert g_xs.shape == (512, 8)
    assert g_s.shape == (1024, 8)
    # SEVEN parity table must have even number of set bits for all 128 entries
    assert len(SEVEN) == 128
    assert all(bin(int(v)).count("1") % 2 == 0 for v in SEVEN)

    rng = np.random.default_rng(1559)

    # IQ2_XS: boundary indices (0, 511) + random superblocks
    xs_blocks = bytearray()
    xs_expected = []
    # Boundary block: alternating min index 0 and max index 511 with extreme sign7 (0 and 127)
    b_xs = bytearray(74)
    b_xs[0:2] = struct.pack("<e", 0.5)
    words_xs = [((0 if i % 2 == 0 else 127) << 9) | (0 if i % 2 == 0 else 511) for i in range(32)]
    b_xs[2:66] = struct.pack("<32H", *words_xs)
    b_xs[66:74] = bytes([0xF0, 0x0F] * 4)
    xs_blocks.extend(b_xs)
    xs_expected.append(_ref_iq2_xs_block(bytes(b_xs), g_xs))
    for _ in range(4):
        blk = bytearray(rng.integers(0, 256, size=74, dtype=np.uint8).tobytes())
        blk[0:2] = struct.pack("<e", float(rng.uniform(-2.0, 2.0)))
        xs_blocks.extend(blk)
        xs_expected.append(_ref_iq2_xs_block(bytes(blk), g_xs))
    got_xs = SOURCES["IQ2_XS"].read(bytes(xs_blocks))
    np.testing.assert_allclose(got_xs, np.concatenate(xs_expected), rtol=0.0, atol=1e-6)

    # IQ2_S: boundary 10-bit indices (0, 255, 256, 511, 512, 1023) + random superblocks
    s_blocks = bytearray()
    s_expected = []
    b_s = bytearray(82)
    b_s[0:2] = struct.pack("<e", 0.25)
    boundary_indices = [0, 255, 256, 511, 512, 767, 768, 1023] * 4
    for i, idx_val in enumerate(boundary_indices):
        b_s[2 + i] = idx_val & 0xFF
        b_s[66 + (i // 4)] |= ((idx_val >> 8) & 0x03) << (2 * (i % 4))
    b_s[34:66] = bytes([0xAA, 0x55] * 16)
    b_s[74:82] = bytes([0xF0, 0x0F] * 4)
    s_blocks.extend(b_s)
    s_expected.append(_ref_iq2_s_block(bytes(b_s), g_s))
    for _ in range(4):
        blk = bytearray(rng.integers(0, 256, size=82, dtype=np.uint8).tobytes())
        blk[0:2] = struct.pack("<e", float(rng.uniform(-2.0, 2.0)))
        s_blocks.extend(blk)
        s_expected.append(_ref_iq2_s_block(bytes(blk), g_s))
    got_s = SOURCES["IQ2_S"].read(bytes(s_blocks))
    np.testing.assert_allclose(got_s, np.concatenate(s_expected), rtol=0.0, atol=1e-6)

    with pytest.raises(ValueError):
        SOURCES["IQ2_XS"].read(bytes(73))
    with pytest.raises(ValueError):
        SOURCES["IQ2_S"].read(bytes(81))


# ---------------------------------------------------------------------------
# T1560: IQ3_S sign grid & superblock compound scale parity
# ---------------------------------------------------------------------------


def _ref_iq3_s_block(block: bytes, iq3s_grid: np.ndarray) -> np.ndarray:
    """Independent scalar reference matching llama.cpp `dequantize_row_iq3_s`."""
    assert len(block) == 110
    d = np.float32(np.frombuffer(block[0:2], dtype="<f2")[0])
    qs = block[2:66]
    qh = block[66:74]
    sign_bytes = block[74:106]
    scales = block[106:110]
    out = np.empty(256, dtype=np.float32)
    for ib32 in range(8):
        s_byte = scales[ib32 // 2]
        s_nib = (s_byte & 0x0F) if (ib32 % 2 == 0) else (s_byte >> 4)
        sc = d * np.float32(2 * s_nib + 1)
        for l_idx in range(4):
            idx0 = qs[ib32 * 8 + 2 * l_idx] | (((qh[ib32] >> (2 * l_idx)) & 1) << 8)
            idx1 = qs[ib32 * 8 + 2 * l_idx + 1] | (((qh[ib32] >> (2 * l_idx + 1)) & 1) << 8)
            g8 = np.concatenate([iq3s_grid[idx0], iq3s_grid[idx1]]).astype(np.float32)
            sgn_byte = sign_bytes[ib32 * 4 + l_idx]
            base = ib32 * 32 + l_idx * 8
            for j in range(8):
                sgn = np.float32(-1.0) if (sgn_byte & (1 << j)) else np.float32(1.0)
                out[base + j] = sc * g8[j] * sgn
    return out


def test_t1560_iq3_s_sign_grid_compound_scale_and_reference_parity():
    from convert.grids import grid

    g_3s = grid("IQ3S")
    assert g_3s.shape == (512, 4)

    rng = np.random.default_rng(1560)
    raw = bytearray()
    expected = []

    # Boundary block: 9-bit indices (0, 255, 256, 511), all scale nibbles 0..15 across 2 blocks
    for blk_idx in range(2):
        blk = bytearray(110)
        blk[0:2] = struct.pack("<e", 0.125 * (blk_idx + 1))
        idxs = [0, 255, 256, 511] * 16
        for k, idx_val in enumerate(idxs):
            blk[2 + k] = idx_val & 0xFF
            if idx_val & 0x100:
                blk[66 + (k // 8)] |= 1 << (k % 8)
        blk[74:106] = bytes([(i * 37 + blk_idx) & 0xFF for i in range(32)])
        # Scales cover nibbles 0..7 in blk 0 and 8..15 in blk 1
        base_nib = blk_idx * 8
        blk[106:110] = bytes([(base_nib + 2 * i) | ((base_nib + 2 * i + 1) << 4) for i in range(4)])
        raw.extend(blk)
        expected.append(_ref_iq3_s_block(bytes(blk), g_3s))

    for _ in range(4):
        blk = bytearray(rng.integers(0, 256, size=110, dtype=np.uint8).tobytes())
        blk[0:2] = struct.pack("<e", float(rng.uniform(-1.5, 1.5)))
        raw.extend(blk)
        expected.append(_ref_iq3_s_block(bytes(blk), g_3s))

    got = SOURCES["IQ3_S"].read(bytes(raw))
    ref = np.concatenate(expected)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, ref)

    # Sign-grid single-bit flip negates exact target weight and preserves all others
    pos_blk = bytearray(110)
    pos_blk[0:2] = struct.pack("<e", 1.0)
    pos_blk[2:66] = bytes([1] * 64)  # non-zero grid entry
    pos_out = SOURCES["IQ3_S"].read(bytes(pos_blk))
    for s_byte_idx in (0, 15, 31):
        for bit in (0, 3, 7):
            mod = bytearray(pos_blk)
            mod[74 + s_byte_idx] = 1 << bit
            mod_out = SOURCES["IQ3_S"].read(bytes(mod))
            target = s_byte_idx * 8 + bit
            assert mod_out[target] == -pos_out[target]
            mask = np.ones(256, dtype=bool)
            mask[target] = False
            np.testing.assert_array_equal(mod_out[mask], pos_out[mask])

    with pytest.raises(ValueError):
        SOURCES["IQ3_S"].read(bytes(109))
