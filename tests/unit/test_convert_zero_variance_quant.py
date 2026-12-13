from collections.abc import Iterator

"""T1590: Zero-variance (all-zero, constant, subnormal, mixed-zero) quantization resilience tests.

Verifies that every quantization, packing, dequantization, and weight-statistics routine in
`src/python/convert/` (and underlying `engine.packing`) produces:
- zero NaN / zero Inf
- zero ZeroDivisionError and zero RuntimeWarning (divide by zero / invalid value)
- exact zero reconstruction on all-zero blocks and accurate reconstruction on constant/mixed blocks
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pytest
from convert.awq_gptq import (
    dequantize_awq_4bit,
    dequantize_gptq_4bit,
    pack_awq_int32,
    pack_gptq_qweight,
    pack_gptq_qzeros,
    repack_weight_matrix,
)
from convert.fp8 import (
    decode_fp8_e4m3,
    decode_fp8_e5m2,
    dequantize_fp8_e4m3,
    dequantize_fp8_e5m2,
    encode_fp8_e4m3,
    encode_fp8_e5m2,
    pack_q4_0_blocks,
    stream_repack_fp8,
)
from convert.imatrix import (
    quantize_binary_imatrix,
    quantize_ternary_imatrix,
    weighted_quantization_mse,
)
from convert.mlx import dequantize_mlx_affine, quantize_mlx_affine
from convert.mxfp4 import (
    dequantize_mxfp4_interleaved,
    dequantize_mxfp4_split,
    pack_mxfp4_interleaved,
    quantize_mxfp4,
)
from convert.superblocks import (
    iq1_m,
    iq1_s,
    iq2_s,
    iq2_xs,
    iq2_xxs,
    iq3_s,
    iq3_xxs,
    iq4_xs,
    pack_q5_k,
    pack_q6_k,
    pack_q8_k,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    q8_k,
    quantize_int6_imatrix,
    quantize_int8_imatrix,
    quantize_q4_k_imatrix,
)
from convert.weight_stats import (
    analyze_packed_binary,
    analyze_packed_ternary,
    format_weight_distribution_log,
)
from engine.packing import (
    binary,
    pack6,
    quantize,
    quantize6,
    ternary,
    unpack6,
    unpack_binary,
    unpack_ternary,
)

SUBNORMAL_F32 = np.float32(np.finfo(np.float32).smallest_subnormal)


def _tensor_cases() -> dict[str, np.ndarray]:
    return {
        "all_zero": np.zeros((2, 256), dtype=np.float32),
        "const_pos": np.full((2, 256), 1.5, dtype=np.float32),
        "const_neg": np.full((2, 256), -0.75, dtype=np.float32),
        "subnormal": np.full((2, 256), SUBNORMAL_F32, dtype=np.float32),
        "mixed_zero_nonzero": np.vstack(
            [
                np.zeros((1, 256), dtype=np.float32),
                np.linspace(-1.0, 1.0, 256, dtype=np.float32)[None, :],
            ]
        ),
    }


def _decode_q4_0_blocks(raw: bytes) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scales = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)
    nib = blocks[:, 2:]
    lo = (nib & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    hi = ((nib >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    q = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return q * scales


@pytest.fixture(autouse=True)
def _strict_runtime_warnings() -> Iterator[None]:
    """Fail immediately on any NumPy divide-by-zero / invalid / overflow RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# ---------------------------------------------------------------------------
# engine.packing: int8, int6, ternary, binary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name", list(_tensor_cases().keys()))
def test_engine_int8_and_int6_zero_variance(case_name: str) -> None:
    arr = _tensor_cases()[case_name]

    q8, s8 = quantize(arr)
    assert np.all(np.isfinite(s8))
    recon8 = q8.astype(np.float32) * s8[:, None]
    assert np.all(np.isfinite(recon8))
    if case_name == "all_zero":
        assert np.all(recon8 == 0.0)
    elif case_name == "mixed_zero_nonzero":
        assert np.all(recon8[:8] == 0.0)

    q6, s6 = quantize6(arr)
    assert np.all(np.isfinite(s6))
    unpacked6 = unpack6(pack6(q6))
    np.testing.assert_array_equal(unpacked6, q6)
    recon6 = unpacked6.astype(np.float32) * s6[:, None]
    assert np.all(np.isfinite(recon6))
    if case_name == "all_zero":
        assert np.all(recon6 == 0.0)
    elif case_name == "mixed_zero_nonzero":
        assert np.all(recon6[:8] == 0.0)


def test_engine_ternary_and_binary_zero_and_constant_blocks() -> None:
    z = np.zeros((2, 256), dtype=np.float32)
    const_t = np.full((2, 256), 0.5, dtype=np.float32)
    mixed_t = np.vstack(
        [
            np.zeros((1, 256), dtype=np.float32),
            np.tile(np.array([-0.5, 0.0, 0.5, 0.0], dtype=np.float32), 64)[None, :],
        ]
    )
    mixed_b = np.vstack(
        [
            np.zeros((1, 256), dtype=np.float32),
            np.tile(np.array([-0.5, 0.5], dtype=np.float32), 128)[None, :],
        ]
    )

    for arr in (z, const_t, mixed_t):
        pt, st = ternary(arr)
        assert np.all(np.isfinite(st))
        ut = unpack_ternary(pt).reshape(-1, 128).astype(np.float32) * st[:, None]
        assert np.all(np.isfinite(ut))
        if arr is z:
            assert np.all(ut == 0.0)

    for arr in (z, const_t, mixed_b):
        pb, sb = binary(arr)
        assert np.all(np.isfinite(sb))
        ub = unpack_binary(pb).reshape(-1, 128).astype(np.float32) * sb[:, None]
        assert np.all(np.isfinite(ub))
        if arr is z:
            assert np.all(ub == 0.0)


# ---------------------------------------------------------------------------
# convert.mxfp4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name", list(_tensor_cases().keys()))
def test_mxfp4_zero_variance_split_and_interleaved(case_name: str) -> None:
    arr = _tensor_cases()[case_name]
    blocks, scales = quantize_mxfp4(arr)
    recon_split = dequantize_mxfp4_split(blocks, scales)
    recon_inter = dequantize_mxfp4_interleaved(pack_mxfp4_interleaved(arr)).reshape(arr.shape)

    assert np.all(np.isfinite(recon_split))
    assert np.all(np.isfinite(recon_inter))
    np.testing.assert_array_equal(recon_split, recon_inter)

    if case_name == "all_zero":
        assert np.all(recon_split == 0.0)
    elif case_name in ("const_pos", "const_neg"):
        np.testing.assert_allclose(recon_split, arr, atol=1e-6)
    elif case_name == "mixed_zero_nonzero":
        assert np.all(recon_split[0] == 0.0)
        assert np.max(np.abs(recon_split[1] - arr[1])) < 0.25


# ---------------------------------------------------------------------------
# convert.fp8 (E4M3, E5M2, Q4_0, stream_repack_fp8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name", list(_tensor_cases().keys()))
def test_fp8_and_q4_0_zero_variance(case_name: str) -> None:
    arr = _tensor_cases()[case_name]

    dec_e4 = decode_fp8_e4m3(encode_fp8_e4m3(arr))
    dec_e5 = decode_fp8_e5m2(encode_fp8_e5m2(arr))
    assert np.all(np.isfinite(dec_e4))
    assert np.all(np.isfinite(dec_e5))
    if case_name == "all_zero":
        assert np.all(dec_e4 == 0.0)
        assert np.all(dec_e5 == 0.0)
    elif case_name in ("const_pos", "const_neg"):
        np.testing.assert_allclose(dec_e4, arr, atol=1e-6)
        np.testing.assert_allclose(dec_e5, arr, atol=1e-6)

    q4_bytes = pack_q4_0_blocks(arr)
    q4_recon = _decode_q4_0_blocks(q4_bytes).reshape(arr.shape)
    assert np.all(np.isfinite(q4_recon))
    if case_name == "all_zero":
        assert np.all(q4_recon == 0.0)
    elif case_name == "mixed_zero_nonzero":
        assert np.all(q4_recon[0] == 0.0)


@pytest.mark.parametrize("target", ["int8", "mxfp4", "q4_0", "float16", "float32"])
def test_fp8_dequantize_and_stream_repack_with_zero_weights_and_zero_scales(target: str) -> None:
    w_zero = np.zeros((4, 64), dtype=np.uint8)
    s_zero = np.zeros((1, 1), dtype=np.float32)

    out_e4 = dequantize_fp8_e4m3(w_zero, s_zero, block_size=(4, 64))
    out_e5 = dequantize_fp8_e5m2(w_zero, s_zero, block_size=(4, 64))
    assert np.all(out_e4 == 0.0)
    assert np.all(out_e5 == 0.0)

    chunks = list(stream_repack_fp8(w_zero, s_zero, target=target, block_size=(4, 64), row_chunk=4))
    assert len(chunks) == 1
    if target == "int8":
        q, s = chunks[0]
        assert np.all(q == 0) and np.all(s == 0.0)
    elif target == "q4_0":
        assert np.all(_decode_q4_0_blocks(chunks[0]) == 0.0)
    elif target == "mxfp4":
        assert np.all(dequantize_mxfp4_interleaved(chunks[0]) == 0.0)
    elif target == "float16":
        assert np.all(np.frombuffer(chunks[0], dtype=np.float16) == 0.0)
    else:
        assert np.all(np.frombuffer(chunks[0], dtype=np.float32) == 0.0)


# ---------------------------------------------------------------------------
# convert.mlx (2-bit, 4-bit, 8-bit affine)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("case_name", list(_tensor_cases().keys()))
def test_mlx_affine_zero_variance(bits: int, case_name: str) -> None:
    arr = _tensor_cases()[case_name]
    packed, scales, biases = quantize_mlx_affine(arr, group_size=64, bits=bits)
    assert np.all(np.isfinite(scales))
    assert np.all(np.isfinite(biases))
    recon = dequantize_mlx_affine(packed, scales, biases, group_size=64, bits=bits)
    assert np.all(np.isfinite(recon))

    if case_name == "all_zero":
        assert np.all(recon == 0.0)
    elif case_name in ("const_pos", "const_neg"):
        np.testing.assert_allclose(recon, arr, atol=1e-6)
    elif case_name == "mixed_zero_nonzero":
        assert np.all(recon[0] == 0.0)


# ---------------------------------------------------------------------------
# convert.superblocks: Q4_K / int6 / int8 imatrix, Q5_K / Q6_K / Q8_K packers,
# and all 14 GGUF superblock decoders on all-zero byte blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name", list(_tensor_cases().keys()))
@pytest.mark.parametrize("zero_importance", [False, True])
def test_superblocks_packers_zero_variance_and_zero_importance(
    case_name: str,
    zero_importance: bool,
) -> None:
    arr = _tensor_cases()[case_name]
    imp = np.zeros((256,), dtype=np.float32) if zero_importance else None

    recon_q4 = q4_k(quantize_q4_k_imatrix(arr, imp)).reshape(arr.shape)
    assert np.all(np.isfinite(recon_q4))

    p6, s6 = quantize_int6_imatrix(arr, imp)
    recon_i6 = (unpack6(p6).astype(np.float32) * s6[:, None]).reshape(arr.shape)
    assert np.all(np.isfinite(s6)) and np.all(np.isfinite(recon_i6))

    q8, s8 = quantize_int8_imatrix(arr, imp)
    recon_i8 = (q8.astype(np.float32) * s8[:, None]).reshape(arr.shape)
    assert np.all(np.isfinite(s8)) and np.all(np.isfinite(recon_i8))

    recon_q5 = q5_k(pack_q5_k(arr)).reshape(arr.shape)
    recon_q6 = q6_k(pack_q6_k(arr)).reshape(arr.shape)
    recon_q8 = q8_k(pack_q8_k(arr)).reshape(arr.shape)
    assert np.all(np.isfinite(recon_q5))
    assert np.all(np.isfinite(recon_q6))
    assert np.all(np.isfinite(recon_q8))

    if case_name == "all_zero":
        assert np.all(recon_q4 == 0.0)
        assert np.all(recon_i6 == 0.0)
        assert np.all(recon_i8 == 0.0)
        assert np.all(recon_q5 == 0.0)
        assert np.all(recon_q6 == 0.0)
        assert np.all(recon_q8 == 0.0)
    elif case_name == "mixed_zero_nonzero":
        assert np.all(recon_q4[0] == 0.0)
        assert np.all(recon_i6[0] == 0.0)
        assert np.all(recon_i8[0] == 0.0)
        assert np.all(recon_q5[0] == 0.0)
        assert np.all(recon_q6[0] == 0.0)
        assert np.all(recon_q8[0] == 0.0)


@pytest.mark.parametrize(
    ("decoder", "block_bytes"),
    [
        (q2_k, 84),
        (q3_k, 110),
        (q4_k, 144),
        (q5_k, 176),
        (q6_k, 210),
        (q8_k, 292),
        (iq2_xxs, 66),
        (iq2_xs, 74),
        (iq2_s, 82),
        (iq3_xxs, 98),
        (iq3_s, 110),
        (iq1_s, 50),
        (iq1_m, 56),
        (iq4_xs, 136),
    ],
)
def test_all_superblock_decoders_on_all_zero_bytes(
    decoder: Callable[[np.ndarray], np.ndarray],
    block_bytes: int,
) -> None:
    raw = np.zeros((2, block_bytes), dtype=np.uint8)
    out = decoder(raw)
    assert out.size == 2 * 256
    assert np.all(np.isfinite(out))
    assert np.all(out == 0.0)


# ---------------------------------------------------------------------------
# convert.imatrix: ternary, binary, weighted MSE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name", list(_tensor_cases().keys()))
@pytest.mark.parametrize("zero_importance", [False, True])
def test_imatrix_ternary_binary_and_mse_zero_variance(
    case_name: str,
    zero_importance: bool,
) -> None:
    arr = _tensor_cases()[case_name]
    imp = np.zeros((256,), dtype=np.float32) if zero_importance else None

    pt, st = quantize_ternary_imatrix(arr, imp)
    assert np.all(np.isfinite(st))
    ut = (unpack_ternary(pt).reshape(-1, 128).astype(np.float32) * st[:, None]).reshape(arr.shape)
    assert np.all(np.isfinite(ut))

    pb, sb = quantize_binary_imatrix(arr, imp)
    assert np.all(np.isfinite(sb))
    ub = (unpack_binary(pb).reshape(-1, 128).astype(np.float32) * sb[:, None]).reshape(arr.shape)
    assert np.all(np.isfinite(ub))

    mse = weighted_quantization_mse(arr, ut, imp)
    assert np.isfinite(mse) and mse >= 0.0

    if case_name == "all_zero":
        assert np.all(ut == 0.0)
        assert np.all(ub == 0.0)
        assert mse == 0.0
    elif case_name == "mixed_zero_nonzero":
        assert np.all(ut[0] == 0.0)
        assert np.all(ub[0] == 0.0)


# ---------------------------------------------------------------------------
# convert.awq_gptq: AWQ, GPTQ, repack_weight_matrix
# ---------------------------------------------------------------------------


def test_awq_and_gptq_zero_scales_and_repack_zero_variance() -> None:
    # AWQ 4-bit: 32 in_features x 32 out_features, group_size=32
    qw_awq = pack_awq_int32(np.zeros((32, 32), dtype=np.uint8))
    qz_awq = pack_awq_int32(np.zeros((1, 32), dtype=np.uint8))
    sc_zero = np.zeros((1, 32), dtype=np.float32)
    out_awq = dequantize_awq_4bit(qw_awq, qz_awq, sc_zero, group_size=32)
    assert np.all(np.isfinite(out_awq)) and np.all(out_awq == 0.0)

    # GPTQ 4-bit: 32 in_features x 32 out_features, group_size=32
    qw_gptq = pack_gptq_qweight(np.zeros((32, 32), dtype=np.uint8))
    qz_gptq = pack_gptq_qzeros(np.zeros((1, 32), dtype=np.uint8), zero_offset=0)
    out_gptq = dequantize_gptq_4bit(qw_gptq, qz_gptq, sc_zero, group_size=32, zero_offset=0)
    assert np.all(np.isfinite(out_gptq)) and np.all(out_gptq == 0.0)

    # repack_weight_matrix across targets on all-zero and constant tensors
    for mat in (np.zeros((4, 64), dtype=np.float32), np.full((4, 64), 1.25, dtype=np.float32)):
        q8, s8 = repack_weight_matrix(mat, target="int8")
        assert np.all(np.isfinite(s8))
        mx = repack_weight_matrix(mat, target="mxfp4")
        assert np.all(np.isfinite(dequantize_mxfp4_interleaved(mx)))
        q4 = repack_weight_matrix(mat, target="q4_0")
        assert np.all(np.isfinite(_decode_q4_0_blocks(q4)))


# ---------------------------------------------------------------------------
# convert.weight_stats: all-zero, empty, and constant-sign diagnostics
# ---------------------------------------------------------------------------


def test_weight_stats_zero_variance_and_empty_tensors() -> None:
    pt_zero, st_zero = ternary(np.zeros((2, 256), dtype=np.float32))
    stats_t = analyze_packed_ternary(pt_zero, st_zero, tensor_name="zero_t")
    assert stats_t.zero_ratio == 1.0
    assert stats_t.zero_scale_count == stats_t.scale_count
    assert stats_t.non_finite_scale_count == 0
    assert "all_zero_scales" in stats_t.warnings
    assert "collapsed_zero_distribution" in stats_t.warnings
    assert not stats_t.healthy
    assert "zero_t" in format_weight_distribution_log(stats_t)
    assert stats_t.to_dict()["scales"]["mean"] == 0.0

    pb_zero, sb_zero = binary(np.zeros((2, 256), dtype=np.float32))
    stats_b = analyze_packed_binary(pb_zero, sb_zero, tensor_name="zero_b")
    assert stats_b.zero_scale_count == stats_b.scale_count
    assert stats_b.non_finite_scale_count == 0
    assert "all_zero_scales" in stats_b.warnings
    assert "zero_b" in format_weight_distribution_log(stats_b)

    # Empty tensors must not trigger ZeroDivisionError
    empty_t = analyze_packed_ternary(np.zeros((0,), dtype=np.uint8), np.zeros((0,), dtype=np.float32))
    assert empty_t.total_weights == 0
    assert empty_t.scale_mean == 0.0
    assert "empty_tensor" in empty_t.warnings
