"""T1589: IEEE-754 round-to-nearest-even (banker's rounding) consistency verification across
Python `round()`, NumPy `np.rint`/`np.round`, `float16` casting, subnormals, negative zero,
and `src/python/convert/` quantization paths."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from convert.fp8 import pack_q4_0_blocks
from convert.mlx import quantize_mlx_affine
from convert.superblocks import (
    pack_q5_k,
    pack_q6_k,
    pack_q8_k,
    q5_k,
    q6_k,
    q8_k,
    quantize_int6_imatrix,
    quantize_int8_imatrix,
    quantize_q4_k_imatrix,
)
from convert.vocabulary import _quantize_embedding_block
from engine.packing import quantize as pack_int8
from engine.packing import quantize6 as pack_int6
from engine.packing import unpack6

EXACT_HALFWAY_TIES: tuple[float, ...] = (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5)
EXPECTED_EVEN_TIES: tuple[int, ...] = (-4, -2, -2, 0, 0, 2, 2, 4)


def test_python_round_and_numpy_rint_round_agree_on_halfway_ties() -> None:
    """Python `round()`, NumPy `np.rint`, and `np.round` must all implement IEEE-754 round-to-nearest-even."""
    py_rounded = tuple(round(x) for x in EXACT_HALFWAY_TIES)
    assert py_rounded == EXPECTED_EVEN_TIES

    for dtype in (np.float32, np.float64):
        arr = np.array(EXACT_HALFWAY_TIES, dtype=dtype)
        rint_out = tuple(int(v) for v in np.rint(arr))
        round_out = tuple(int(v) for v in np.round(arr))
        assert rint_out == EXPECTED_EVEN_TIES
        assert round_out == EXPECTED_EVEN_TIES


def test_float16_tie_to_even_normal_and_subnormal_boundaries() -> None:
    """Verify IEEE-754 binary16 round-to-nearest-even at normal ULP and subnormal boundaries."""
    # In [1.0, 2.0), float16 ULP = 2^-10, half-ULP = 2^-11.
    ulp = 2.0**-10
    half_ulp = 2.0**-11
    cases = [
        (1.0 + half_ulp, 1.0),  # tie between even (LSB=0) and odd (LSB=1) -> even
        (1.0 + ulp + half_ulp, 1.0 + 2.0 * ulp),  # tie between odd (1) and even (2) -> even
        (1.0 + 2.0 * ulp + half_ulp, 1.0 + 2.0 * ulp),  # tie between even (2) and odd (3) -> even
        (-(1.0 + half_ulp), -1.0),
        (-(1.0 + ulp + half_ulp), -(1.0 + 2.0 * ulp)),
    ]
    for src, want in cases:
        for src_dtype in (np.float32, np.float64):
            got = np.asarray(src, dtype=src_dtype).astype(np.float16)
            assert float(got) == want, f"float16({src}) from {src_dtype}: got {float(got)}, want {want}"

    # Float16 subnormals: smallest positive subnormal = 2^-24, half-step = 2^-25.
    sub_ulp = 2.0**-24
    half_sub = 2.0**-25
    sub_cases = [
        (half_sub, 0.0),  # tie between 0 (even) and 1*2^-24 (odd) -> 0
        (3.0 * half_sub, 2.0 * sub_ulp),  # tie between 1 (odd) and 2 (even) -> 2*2^-24
        (5.0 * half_sub, 2.0 * sub_ulp),  # tie between 2 (even) and 3 (odd) -> 2*2^-24
        (7.0 * half_sub, 4.0 * sub_ulp),  # tie between 3 (odd) and 4 (even) -> 4*2^-24
        (-half_sub, -0.0),
        (-3.0 * half_sub, -2.0 * sub_ulp),
    ]
    for src, want in sub_cases:
        got_f16 = np.float32(src).astype(np.float16)
        assert float(got_f16) == want
        assert math.copysign(1.0, float(got_f16)) == math.copysign(1.0, want)


def test_negative_zero_preservation_and_integer_conversion() -> None:
    """`-0.0` and `-0.5` round to `-0.0` in float, preserve sign bit in float16, and cast cleanly to integer 0."""
    neg_half = np.float32(-0.5)
    rinted = np.rint(neg_half)
    assert float(rinted) == 0.0
    assert math.copysign(1.0, float(rinted)) == -1.0
    assert int(rinted.astype(np.int8)) == 0
    assert int(rinted.astype(np.uint8)) == 0

    neg_zero_f16 = np.float32(-0.0).astype(np.float16)
    assert int(neg_zero_f16.view(np.uint16)) == 0x8000
    assert float(neg_zero_f16) == 0.0
    assert math.copysign(1.0, float(neg_zero_f16)) == -1.0


def test_pack_q8_k_exact_halfway_ties_and_negative_zero() -> None:
    """`pack_q8_k` uses exact `d=1.0` when `amax=127.0`, locking round-to-nearest-even on ties."""
    block = np.zeros((256,), dtype=np.float32)
    block[0] = 127.0  # forces d = 127.0 / 127.0 = 1.0 exactly
    block[1 : 1 + len(EXACT_HALFWAY_TIES)] = EXACT_HALFWAY_TIES
    block[16] = -0.0

    packed = pack_q8_k(block)
    qs = packed[0, 4:260].view(np.int8)
    assert int(qs[0]) == 127
    assert tuple(int(v) for v in qs[1 : 1 + len(EXACT_HALFWAY_TIES)]) == EXPECTED_EVEN_TIES
    assert int(qs[16]) == 0

    deq = q8_k(packed).reshape(-1)
    assert tuple(float(v) for v in deq[1 : 1 + len(EXACT_HALFWAY_TIES)]) == tuple(float(v) for v in EXPECTED_EVEN_TIES)

    # All -0.0 block produces zero weights and zero scale with no NaN/Inf
    neg_zero_packed = pack_q8_k(np.full((256,), -0.0, dtype=np.float32))
    assert np.all(q8_k(neg_zero_packed) == 0.0)


def test_pack_q6_k_exact_halfway_ties_and_negative_zero() -> None:
    """`pack_q6_k` applies `np.rint` with exact `eff_scale=1.0` on group 1."""
    block = np.zeros((256,), dtype=np.float32)
    # Group 0 sets superblock scale d = (31 * 127) / 31 / 127 = 1.0 exact in float16
    block[0] = np.float32(31.0 * 127.0)
    # Group 1 (indices 16..31) has max=31.0 -> g_scale=1.0 -> sc=1 -> eff_scale=1.0 exact
    block[16] = 31.0
    block[17 : 17 + len(EXACT_HALFWAY_TIES)] = EXACT_HALFWAY_TIES
    block[25] = -0.0

    packed = pack_q6_k(block)
    deq = q6_k(packed).reshape(-1)
    assert float(deq[16]) == 31.0
    assert tuple(float(v) for v in deq[17 : 17 + len(EXACT_HALFWAY_TIES)]) == tuple(float(v) for v in EXPECTED_EVEN_TIES)
    assert float(deq[25]) == 0.0

    neg_zero_deq = q6_k(pack_q6_k(np.full((256,), -0.0, dtype=np.float32)))
    assert np.all(neg_zero_deq == 0.0)


def test_pack_q5_k_exact_halfway_ties_and_negative_zero() -> None:
    """`pack_q5_k` applies `np.rint` with exact `eff_scale=1.0, eff_min=0.0` on non-negative ties."""
    pos_ties = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)
    want_even = (0.0, 2.0, 2.0, 4.0, 4.0, 6.0)

    block = np.zeros((256,), dtype=np.float32)
    # Group 0 sets superblock scale d = (31 * 63) / 31 / 63 = 1.0 exact in float16
    block[0] = np.float32(31.0 * 63.0)
    # Group 1 (indices 32..63) has w_min=0, w_max=31 -> scale=1.0 -> sc=1 -> eff_scale=1.0 exact
    block[32] = 31.0
    block[33 : 33 + len(pos_ties)] = pos_ties

    packed = pack_q5_k(block)
    deq = q5_k(packed).reshape(-1)
    assert float(deq[32]) == 31.0
    assert tuple(float(v) for v in deq[33 : 33 + len(pos_ties)]) == want_even

    neg_zero_deq = q5_k(pack_q5_k(np.full((256,), -0.0, dtype=np.float32)))
    assert np.all(neg_zero_deq == 0.0)


def test_engine_packing_and_imatrix_quantizers_tie_to_even() -> None:
    """`engine.packing.quantize`, `quantize6`, and `superblocks.quantize_int{6,8}_imatrix` round ties to even."""
    row_i8 = np.zeros((32,), dtype=np.float32)
    row_i8[0] = 127.0
    row_i8[1 : 1 + len(EXACT_HALFWAY_TIES)] = EXACT_HALFWAY_TIES

    q8, s8 = pack_int8(row_i8)
    assert float(s8[0]) == 1.0
    assert tuple(int(v) for v in q8.reshape(-1)[1 : 1 + len(EXACT_HALFWAY_TIES)]) == EXPECTED_EVEN_TIES

    q8_im, _ = quantize_int8_imatrix(row_i8, scale_factors=(1.0,))
    assert tuple(int(v) for v in q8_im[0, 1 : 1 + len(EXACT_HALFWAY_TIES)]) == EXPECTED_EVEN_TIES

    row_i6 = np.zeros((32,), dtype=np.float32)
    row_i6[0] = 31.0
    row_i6[1 : 1 + len(EXACT_HALFWAY_TIES)] = EXACT_HALFWAY_TIES

    q6_packed, s6 = pack_int6(row_i6)
    q6_vals = q6_packed.reshape(-1) // 4
    assert float(s6[0]) == 0.25  # scale / 4.0
    assert tuple(int(v) for v in q6_vals[1 : 1 + len(EXACT_HALFWAY_TIES)]) == EXPECTED_EVEN_TIES

    q6_im_packed, _ = quantize_int6_imatrix(row_i6, scale_factors=(1.0,))
    q6_im_vals = unpack6(q6_im_packed).reshape(-1) // 4
    assert tuple(int(v) for v in q6_im_vals[1 : 1 + len(EXACT_HALFWAY_TIES)]) == EXPECTED_EVEN_TIES


def test_fp8_q4_0_mlx_affine_and_embedding_quantizers_tie_to_even() -> None:
    """`fp8.pack_q4_0_blocks`, `mlx.quantize_mlx_affine`, and `vocabulary._quantize_embedding_block` round ties to even."""
    # Q4_0 block: amax = 7.0 -> scale = 1.0 exact in float16 -> q = rint(x) + 8
    blk_q4 = np.zeros((1, 32), dtype=np.float32)
    blk_q4[0, 0] = 7.0
    blk_q4[0, 1 : 1 + len(EXACT_HALFWAY_TIES)] = EXACT_HALFWAY_TIES
    raw_q4 = pack_q4_0_blocks(blk_q4)
    # First 2 bytes are float16 scale (1.0), next 16 bytes are low/high nibbles (low = cols 0..15)
    assert float(np.frombuffer(raw_q4[:2], dtype=np.float16)[0]) == 1.0
    nibbles_lo = np.frombuffer(raw_q4[2:18], dtype=np.uint8) & np.uint8(0x0F)
    got_q4 = tuple(int(v) - 8 for v in nibbles_lo[1 : 1 + len(EXACT_HALFWAY_TIES)])
    assert got_q4 == EXPECTED_EVEN_TIES

    # MLX 4-bit affine: min=0.0, max=15.0 -> scale=1.0, bias=0.0 -> q = round(x)
    pos_ties = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5)
    want_even = (0, 2, 2, 4, 4, 6)
    mlx_w = np.zeros((1, 32), dtype=np.float32)
    mlx_w[0, 0] = 15.0
    mlx_w[0, 1 : 1 + len(pos_ties)] = pos_ties
    packed_mlx, scales_mlx, biases_mlx = quantize_mlx_affine(mlx_w, group_size=32, bits=4)
    assert float(scales_mlx[0, 0]) == 1.0
    assert float(biases_mlx[0, 0]) == 0.0
    first_word = int(packed_mlx[0, 0])
    got_mlx = tuple((first_word >> (4 * i)) & 0xF for i in range(1, 1 + len(pos_ties)))
    assert got_mlx == want_even

    # Embedding int8 block: amax=127.0 -> scale=1.0 -> q = rint(x)
    emb = np.zeros((1, 32), dtype=np.float32)
    emb[0, 0] = 127.0
    emb[0, 1 : 1 + len(EXACT_HALFWAY_TIES)] = EXACT_HALFWAY_TIES
    q_emb, s_emb = _quantize_embedding_block(emb, bits=8, group_size=32)
    assert float(s_emb[0, 0]) == 1.0
    assert tuple(int(v) for v in q_emb[0, 1 : 1 + len(EXACT_HALFWAY_TIES)]) == EXPECTED_EVEN_TIES


@pytest.mark.parametrize("subnormal_val", [np.float32(2.0**-149), np.float32(-(2.0**-149)), np.float32(2.0**-127)])
def test_superblock_quantizers_handle_float32_subnormals_deterministically(subnormal_val: np.float32) -> None:
    """Subnormal float32 inputs never overflow `1/d` or produce NaN/Inf across Q4_K/Q5_K/Q6_K/Q8_K quantizers."""
    block = np.zeros((256,), dtype=np.float32)
    block[0] = subnormal_val
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for packer in (quantize_q4_k_imatrix, pack_q5_k, pack_q6_k, pack_q8_k):
            out = packer(block)
            assert out.dtype == np.uint8
            assert out.shape[0] == 1
            assert np.all(np.isfinite(out.astype(np.float32)))

    # Specifically verify pack_q8_k preserves zero entries when d is subnormal (no 0 * inf -> NaN)
    packed_q8 = pack_q8_k(block)
    qs = packed_q8[0, 4:260].view(np.int8)
    assert np.all(qs[1:] == 0)
