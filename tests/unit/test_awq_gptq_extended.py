"""tests/unit/test_awq_gptq_extended.py (T1125):
Comprehensive tests for AWQ / GPTQ 4-bit conversion across group_size=(32, 64, 128),
desc_act=True (act-order) permutations, zero_offset=(0, 1), repack targets, and error boundaries.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.awq_gptq import (
    dequantize_awq_4bit,
    dequantize_gptq_4bit,
    pack_awq_int32,
    pack_gptq_qweight,
    pack_gptq_qzeros,
    repack_weight_matrix,
    unpack_awq_int32,
    unpack_gptq_qweight,
)


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_group_sizes_32_64_128_and_repack_targets(group_size: int):
    rng = np.random.default_rng(100 + group_size)
    in_f, out_f = 256, 64
    n_groups = in_f // group_size
    w_u4 = rng.integers(0, 16, size=(in_f, out_f), dtype=np.uint8)
    z_u4 = rng.integers(0, 16, size=(n_groups, out_f), dtype=np.uint8)
    scales = rng.uniform(0.005, 0.25, size=(n_groups, out_f)).astype(np.float16)

    qw = pack_awq_int32(w_u4)
    qz = pack_awq_int32(z_u4)
    assert np.array_equal(unpack_awq_int32(qw), w_u4)

    expected = (
        (w_u4.reshape(n_groups, group_size, out_f).astype(np.float32) - z_u4[:, None, :].astype(np.float32))
        * scales[:, None, :].astype(np.float32)
    ).reshape(in_f, out_f)

    got_t = dequantize_awq_4bit(qw, qz, scales, group_size=group_size, transpose=True)
    got_nt = dequantize_awq_4bit(qw, qz, scales, group_size=group_size, transpose=False)
    np.testing.assert_allclose(got_t, expected.T, atol=1e-6)
    np.testing.assert_allclose(got_nt, expected, atol=1e-6)

    # Verify all supported repack targets succeed with expected types/sizes
    q8_q, q8_s = repack_weight_matrix(got_t, target="int8")
    assert q8_q.size == out_f * in_f and q8_s.size == (out_f * in_f) // 32
    mxfp4_bytes = repack_weight_matrix(got_t, target="mxfp4")
    assert isinstance(mxfp4_bytes, (bytes, bytearray)) and len(mxfp4_bytes) == (out_f * in_f // 32) * 17
    q4_bytes = repack_weight_matrix(got_t, target="q4_0")
    assert isinstance(q4_bytes, (bytes, bytearray)) and len(q4_bytes) == (out_f * in_f // 32) * 18
    f16_bytes = repack_weight_matrix(got_t, target="float16")
    assert isinstance(f16_bytes, (bytes, bytearray)) and len(f16_bytes) == out_f * in_f * 2
    f32_bytes = repack_weight_matrix(got_t, target="float32")
    assert isinstance(f32_bytes, (bytes, bytearray)) and len(f32_bytes) == out_f * in_f * 4


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("zero_offset", [0, 1])
def test_gptq_desc_act_permutation_all_group_sizes(group_size: int, zero_offset: int):
    rng = np.random.default_rng(200 + group_size + zero_offset)
    in_f, out_f = 256, 64
    n_groups = in_f // group_size
    w_u4 = rng.integers(0, 16, size=(in_f, out_f), dtype=np.uint8)
    zeros = rng.integers(zero_offset, 16, size=(n_groups, out_f), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.3, size=(n_groups, out_f)).astype(np.float16)

    qw = pack_gptq_qweight(w_u4)
    qz = pack_gptq_qzeros(zeros, zero_offset=zero_offset)
    assert np.array_equal(unpack_gptq_qweight(qw), w_u4)

    # Realistic act-order permutation: every group appears exactly group_size times, randomly shuffled
    g_idx = rng.permutation(np.repeat(np.arange(n_groups, dtype=np.int32), group_size))

    expected = ((w_u4.astype(np.float32) - zeros[g_idx].astype(np.float32)) * scales[g_idx].astype(np.float32)).T
    got = dequantize_gptq_4bit(qw, qz, scales, group_size=group_size, g_idx=g_idx, zero_offset=zero_offset)
    np.testing.assert_allclose(got, expected, atol=1e-6)

    # Confirm non-trivial permutation actually differs from sequential g_idx=None
    seq = dequantize_gptq_4bit(qw, qz, scales, group_size=group_size, g_idx=None, zero_offset=zero_offset)
    assert not np.allclose(got, seq)

    # Matmul parity
    x = rng.normal(0.0, 1.0, size=(in_f,)).astype(np.float32)
    np.testing.assert_allclose(got @ x, expected @ x, atol=1e-4)


def test_awq_gptq_boundary_validation_errors():
    qw = pack_gptq_qweight(np.zeros((64, 16), dtype=np.uint8))
    qz = pack_gptq_qzeros(np.ones((2, 16), dtype=np.uint8), zero_offset=1)
    sc = np.ones((2, 16), dtype=np.float16)

    with pytest.raises(ValueError, match="g_idx values must be in"):
        dequantize_gptq_4bit(qw, qz, sc, group_size=32, g_idx=np.full((64,), 2, dtype=np.int32))
    with pytest.raises(ValueError, match="g_idx values must be in"):
        dequantize_gptq_4bit(qw, qz, sc, group_size=32, g_idx=np.full((64,), -1, dtype=np.int32))
    with pytest.raises(ValueError, match="g_idx shape"):
        dequantize_gptq_4bit(qw, qz, sc, group_size=32, g_idx=np.zeros((32,), dtype=np.int32))
    with pytest.raises(ValueError, match="non-finite"):
        bad_sc = sc.copy()
        bad_sc[0, 0] = np.nan
        dequantize_gptq_4bit(qw, qz, bad_sc, group_size=32)
    with pytest.raises(ValueError, match="divisible by group_size"):
        dequantize_gptq_4bit(qw, qz, sc, group_size=48)
    with pytest.raises(ValueError, match="Unsupported repack target"):
        repack_weight_matrix(np.zeros((16, 64), dtype=np.float32), target="unknown_fmt")
