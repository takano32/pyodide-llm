"""T1897: Automated numerical parity table across all 7 quantized weight formats.

Covers `int8`, `int6`, `Q4_K`, `Q6_K`, `ternary`, `binary`, and `MXFP4`, comparing
project quantizer/dequantizer implementations against independent canonical bit-level
reference dequantizers and generating a structured parity report table:
    {"format", "max_abs_err", "rmse", "tolerance", "passed"}.
"""
from __future__ import annotations

import math
from typing import TypedDict

import numpy as np
import pytest
from convert.mxfp4 import (
    dequantize_mxfp4_interleaved,
    dequantize_mxfp4_split,
    pack_mxfp4_interleaved,
    quantize_mxfp4,
)
from convert.superblocks import (
    SUPERBLOCKS,
    pack_q6_k,
    q4_k,
    q6_k,
    quantize_q4_k_imatrix,
)
from engine.packing import (
    BINARY_GROUP,
    TERNARY_GROUP,
    binary,
    group32,
    quantize,
    six,
    ternary,
    unpack6,
    unpack_binary,
    unpack_ternary,
)
from numpy.typing import NDArray

EXPECTED_FORMATS: tuple[str, ...] = (
    "int8",
    "int6",
    "Q4_K",
    "Q6_K",
    "ternary",
    "binary",
    "MXFP4",
)

_FP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


class ParityEntry(TypedDict):
    format: str
    max_abs_err: float
    rmse: float
    tolerance: float
    passed: bool


def _parity_entry(
    fmt: str,
    actual: NDArray[np.float32],
    reference: NDArray[np.float32],
    tolerance: float,
) -> ParityEntry:
    diff = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    max_abs_err = float(np.max(diff)) if diff.size > 0 else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size > 0 else 0.0
    passed = (
        math.isfinite(max_abs_err)
        and math.isfinite(rmse)
        and max_abs_err <= tolerance
    )
    return {
        "format": fmt,
        "max_abs_err": max_abs_err,
        "rmse": rmse,
        "tolerance": tolerance,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Independent canonical bit-level reference dequantizers (one per format)
# ---------------------------------------------------------------------------


def _ref_dequant_int8(
    q_int8: NDArray[np.int8], scales: NDArray[np.float32], shape: tuple[int, ...]
) -> NDArray[np.float32]:
    gsize = group32(shape[-1])
    out = np.empty((q_int8.shape[0], gsize), dtype=np.float32)
    for g in range(q_int8.shape[0]):
        s = np.float32(scales[g])
        for j in range(gsize):
            out[g, j] = np.float32(int(q_int8[g, j])) * s
    return out.reshape(shape)


def _ref_dequant_int6(
    packed: NDArray[np.uint8], scales: NDArray[np.float32], shape: tuple[int, ...]
) -> NDArray[np.float32]:
    blocks = packed.reshape(-1, 24)
    out = np.empty((blocks.shape[0], 32), dtype=np.float32)
    for g in range(blocks.shape[0]):
        b = blocks[g]
        s = np.float32(scales[g])
        for j in range(32):
            low = (int(b[j]) & 0x0F) if j < 16 else ((int(b[j - 16]) >> 4) & 0x0F)
            hi = (int(b[16 + (j % 8)]) >> (2 * (j // 8))) & 0x03
            u6 = low | (hi << 4)
            u8 = (u6 << 2) & 0xFF
            signed_val = u8 - 256 if u8 >= 128 else u8
            out[g, j] = np.float32(signed_val) * s
    return out.reshape(shape)


def _ref_dequant_q4_k(blocks: NDArray[np.uint8], shape: tuple[int, ...]) -> NDArray[np.float32]:
    blks = blocks.reshape(-1, 144)
    out = np.empty((blks.shape[0], 256), dtype=np.float32)
    for bi in range(blks.shape[0]):
        b = blks[bi]
        d = np.float32(np.frombuffer(b[0:2].tobytes(), dtype="<f2")[0])
        dmin = np.float32(np.frombuffer(b[2:4].tobytes(), dtype="<f2")[0])
        s = b[4:16]
        qs = b[16:144]
        sc = [0] * 8
        mn = [0] * 8
        for j in range(4):
            sc[j] = int(s[j]) & 63
            mn[j] = int(s[j + 4]) & 63
        for j in range(4, 8):
            sc[j] = (int(s[j + 4]) & 0x0F) | ((int(s[j - 4]) >> 6) << 4)
            mn[j] = (int(s[j + 4]) >> 4) | ((int(s[j]) >> 6) << 4)
        idx = 0
        for chunk in range(4):
            d1 = d * np.float32(sc[2 * chunk])
            m1 = dmin * np.float32(mn[2 * chunk])
            d2 = d * np.float32(sc[2 * chunk + 1])
            m2 = dmin * np.float32(mn[2 * chunk + 1])
            base = chunk * 32
            for l_idx in range(32):
                out[bi, idx + l_idx] = d1 * np.float32(int(qs[base + l_idx]) & 0x0F) - m1
            for l_idx in range(32):
                out[bi, idx + 32 + l_idx] = d2 * np.float32(int(qs[base + l_idx]) >> 4) - m2
            idx += 64
    return out.reshape(shape)


def _ref_dequant_q6_k(blocks: NDArray[np.uint8], shape: tuple[int, ...]) -> NDArray[np.float32]:
    blks = blocks.reshape(-1, 210)
    out = np.empty((blks.shape[0], 256), dtype=np.float32)
    for bi in range(blks.shape[0]):
        b = blks[bi]
        ql = b[0:128]
        qh = b[128:192]
        sc_raw = b[192:208].view(np.int8)
        d = np.float32(np.frombuffer(b[208:210].tobytes(), dtype="<f2")[0])
        for half in range(2):
            ql_off = half * 64
            qh_off = half * 32
            sc_off = half * 8
            y_off = half * 128
            for l_idx in range(32):
                is_idx = l_idx // 16
                q1 = ((int(ql[ql_off + l_idx]) & 0x0F) | (((int(qh[qh_off + l_idx]) >> 0) & 3) << 4)) - 32
                q2 = ((int(ql[ql_off + l_idx + 32]) & 0x0F) | (((int(qh[qh_off + l_idx]) >> 2) & 3) << 4)) - 32
                q3 = ((int(ql[ql_off + l_idx]) >> 4) | (((int(qh[qh_off + l_idx]) >> 4) & 3) << 4)) - 32
                q4 = ((int(ql[ql_off + l_idx + 32]) >> 4) | (((int(qh[qh_off + l_idx]) >> 6) & 3) << 4)) - 32
                out[bi, y_off + l_idx + 0] = d * np.float32(int(sc_raw[sc_off + is_idx + 0])) * np.float32(q1)
                out[bi, y_off + l_idx + 32] = d * np.float32(int(sc_raw[sc_off + is_idx + 2])) * np.float32(q2)
                out[bi, y_off + l_idx + 64] = d * np.float32(int(sc_raw[sc_off + is_idx + 4])) * np.float32(q3)
                out[bi, y_off + l_idx + 96] = d * np.float32(int(sc_raw[sc_off + is_idx + 6])) * np.float32(q4)
    return out.reshape(shape)


def _ref_dequant_ternary(
    packed: NDArray[np.uint8], scales_f16: NDArray[np.float16], shape: tuple[int, ...]
) -> NDArray[np.float32]:
    blks = packed.reshape(-1, TERNARY_GROUP // 4)
    out = np.empty((blks.shape[0], TERNARY_GROUP), dtype=np.float32)
    for g in range(blks.shape[0]):
        s = np.float32(scales_f16[g])
        for j in range(TERNARY_GROUP):
            code = (int(blks[g, j // 4]) >> (2 * (j % 4))) & 0x03
            out[g, j] = np.float32(code - 1) * s
    return out.reshape(shape)


def _ref_dequant_binary(
    packed: NDArray[np.uint8], scales_f16: NDArray[np.float16], shape: tuple[int, ...]
) -> NDArray[np.float32]:
    blks = packed.reshape(-1, BINARY_GROUP // 8)
    out = np.empty((blks.shape[0], BINARY_GROUP), dtype=np.float32)
    for g in range(blks.shape[0]):
        s = np.float32(scales_f16[g])
        for h in range(2):
            for c in range(16):
                byte_val = int(blks[g, c])
                for p in range(4):
                    bit = (byte_val >> (4 * h + p)) & 1
                    sign = 1.0 if bit else -1.0
                    out[g, 64 * h + 4 * c + p] = np.float32(sign) * s
    return out.reshape(shape)


def _ref_dequant_mxfp4(
    blocks: NDArray[np.uint8], scales: NDArray[np.uint8], shape: tuple[int, ...]
) -> NDArray[np.float32]:
    b_flat = blocks.reshape(-1, 16)
    s_flat = scales.reshape(-1)
    out = np.empty((b_flat.shape[0], 32), dtype=np.float32)
    for g in range(b_flat.shape[0]):
        e = int(s_flat[g])
        if e == 255:
            scale = np.float32(0.0)
        elif e == 0:
            scale = np.float32(2.0**-127)
        else:
            scale = np.float32(math.ldexp(1.0, e - 127))
        for k in range(16):
            byte_val = int(b_flat[g, k])
            out[g, 2 * k] = np.float32(_FP4_E2M1_TABLE[byte_val & 0x0F]) * scale
            out[g, 2 * k + 1] = np.float32(_FP4_E2M1_TABLE[(byte_val >> 4) & 0x0F]) * scale
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Parity table builders
# ---------------------------------------------------------------------------


def _make_weight_fixtures(
    seed: int = 1897,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    rng = np.random.default_rng(seed)
    # 2 rows x 256 cols -> 2 superblocks (Q4_K/Q6_K), 16 groups of 32 (int8/int6/MXFP4), 4 groups of 128 (ternary/binary)
    dense = rng.normal(0.0, 0.85, size=(2, 256)).astype(np.float32)
    dense[1, 192:224] = 0.0  # Include an all-zero 32-element group to cover zero-scale edges

    # Exact float16-scaled ternary weights (-1, 0, +1) * scale_f16
    t_scales = np.array([0.5, 1.25, 0.0, 0.1875], dtype=np.float16).astype(np.float32)
    t_signs = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(4, TERNARY_GROUP))
    w_ternary = (t_signs.astype(np.float32) * t_scales[:, None]).reshape(2, 256).astype(np.float32)

    # Exact float16-scaled binary weights (-1, +1) * scale_f16 (including an all-zero group)
    b_scales = np.array([0.75, 2.5, 0.0, 0.3125], dtype=np.float16).astype(np.float32)
    b_signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(4, BINARY_GROUP))
    w_binary = (b_signs.astype(np.float32) * b_scales[:, None]).reshape(2, 256).astype(np.float32)

    return dense, w_ternary, w_binary


def build_dequant_parity_table(seed: int = 1897) -> list[ParityEntry]:
    """Build dequantization parity report comparing project decoders vs canonical reference math."""
    dense, w_ternary, w_binary = _make_weight_fixtures(seed)
    shape = dense.shape
    entries: list[ParityEntry] = []

    # 1. int8
    q8, s8 = quantize(dense)
    actual_int8 = (q8.astype(np.float32) * s8[:, None]).reshape(shape)
    ref_int8 = _ref_dequant_int8(q8, s8, shape)
    entries.append(_parity_entry("int8", actual_int8, ref_int8, tolerance=1e-6))

    # 2. int6
    p6, s6 = six(dense)
    actual_int6 = (unpack6(p6).astype(np.float32) * s6[:, None]).reshape(shape)
    ref_int6 = _ref_dequant_int6(p6, s6, shape)
    entries.append(_parity_entry("int6", actual_int6, ref_int6, tolerance=1e-6))

    # 3. Q4_K
    q4_blocks = quantize_q4_k_imatrix(dense)
    actual_q4 = q4_k(q4_blocks).reshape(shape)
    ref_q4 = _ref_dequant_q4_k(q4_blocks, shape)
    entries.append(_parity_entry("Q4_K", actual_q4, ref_q4, tolerance=1e-6))

    # 4. Q6_K
    q6_blocks = pack_q6_k(dense)
    actual_q6 = q6_k(q6_blocks).reshape(shape)
    ref_q6 = _ref_dequant_q6_k(q6_blocks, shape)
    entries.append(_parity_entry("Q6_K", actual_q6, ref_q6, tolerance=1e-6))

    # 5. ternary
    p_tern, s_tern = ternary(w_ternary)
    actual_tern = (
        unpack_ternary(p_tern).reshape(-1, TERNARY_GROUP).astype(np.float32)
        * s_tern.astype(np.float32)[:, None]
    ).reshape(shape)
    ref_tern = _ref_dequant_ternary(p_tern, s_tern, shape)
    entries.append(_parity_entry("ternary", actual_tern, ref_tern, tolerance=0.0))

    # 6. binary
    p_bin, s_bin = binary(w_binary)
    actual_bin = (
        unpack_binary(p_bin).reshape(-1, BINARY_GROUP).astype(np.float32)
        * s_bin.astype(np.float32)[:, None]
    ).reshape(shape)
    ref_bin = _ref_dequant_binary(p_bin, s_bin, shape)
    entries.append(_parity_entry("binary", actual_bin, ref_bin, tolerance=0.0))

    # 7. MXFP4
    mx_blocks, mx_scales = quantize_mxfp4(dense)
    actual_mxfp4 = dequantize_mxfp4_split(mx_blocks, mx_scales)
    ref_mxfp4 = _ref_dequant_mxfp4(mx_blocks, mx_scales, shape)
    entries.append(_parity_entry("MXFP4", actual_mxfp4, ref_mxfp4, tolerance=1e-6))

    return entries


def build_roundtrip_parity_table(seed: int = 1897) -> list[ParityEntry]:
    """Build quantize->dequantize roundtrip error report against original float32 weights."""
    dense, w_ternary, w_binary = _make_weight_fixtures(seed)
    shape = dense.shape

    q8, s8 = quantize(dense)
    rec_int8 = (q8.astype(np.float32) * s8[:, None]).reshape(shape)

    p6, s6 = six(dense)
    rec_int6 = (unpack6(p6).astype(np.float32) * s6[:, None]).reshape(shape)

    rec_q4 = q4_k(quantize_q4_k_imatrix(dense)).reshape(shape)
    rec_q6 = q6_k(pack_q6_k(dense)).reshape(shape)

    p_tern, s_tern = ternary(w_ternary)
    rec_tern = (
        unpack_ternary(p_tern).reshape(-1, TERNARY_GROUP).astype(np.float32)
        * s_tern.astype(np.float32)[:, None]
    ).reshape(shape)

    p_bin, s_bin = binary(w_binary)
    rec_bin = (
        unpack_binary(p_bin).reshape(-1, BINARY_GROUP).astype(np.float32)
        * s_bin.astype(np.float32)[:, None]
    ).reshape(shape)

    mx_blocks, mx_scales = quantize_mxfp4(dense)
    rec_mxfp4 = dequantize_mxfp4_split(mx_blocks, mx_scales)

    return [
        _parity_entry("int8", rec_int8, dense, tolerance=0.02),
        _parity_entry("int6", rec_int6, dense, tolerance=0.08),
        _parity_entry("Q4_K", rec_q4, dense, tolerance=0.40),
        _parity_entry("Q6_K", rec_q6, dense, tolerance=0.08),
        _parity_entry("ternary", rec_tern, w_ternary, tolerance=0.0),
        _parity_entry("binary", rec_bin, w_binary, tolerance=0.0),
        _parity_entry("MXFP4", rec_mxfp4, dense, tolerance=0.75),
    ]


# ---------------------------------------------------------------------------
# Pytest test suite
# ---------------------------------------------------------------------------


def test_dequant_parity_table_covers_all_seven_formats_and_schema() -> None:
    table = build_dequant_parity_table()
    assert tuple(row["format"] for row in table) == EXPECTED_FORMATS
    required_keys = {"format", "max_abs_err", "rmse", "tolerance", "passed"}
    for row in table:
        assert set(row.keys()) == required_keys
        assert math.isfinite(row["max_abs_err"])
        assert math.isfinite(row["rmse"])
        assert row["max_abs_err"] >= 0.0
        assert row["rmse"] >= 0.0
        assert row["tolerance"] >= 0.0
        assert row["passed"] is True, f"Dequant parity failed for {row}"


@pytest.mark.parametrize("fmt", EXPECTED_FORMATS)
def test_canonical_dequant_parity_per_format(fmt: str) -> None:
    by_fmt = {row["format"]: row for row in build_dequant_parity_table()}
    row = by_fmt[fmt]
    assert row["passed"] is True, f"{fmt}: max_abs_err={row['max_abs_err']} > tol={row['tolerance']}"
    assert row["max_abs_err"] <= row["tolerance"]
    assert row["rmse"] <= row["tolerance"]


@pytest.mark.parametrize("fmt", EXPECTED_FORMATS)
def test_roundtrip_quant_dequant_accuracy_per_format(fmt: str) -> None:
    by_fmt = {row["format"]: row for row in build_roundtrip_parity_table()}
    row = by_fmt[fmt]
    assert row["passed"] is True, f"{fmt}: roundtrip max_abs_err={row['max_abs_err']} > tol={row['tolerance']}"
    assert row["rmse"] <= row["tolerance"]


def test_superblock_stream_and_mxfp4_interleaved_parity() -> None:
    dense, _, _ = _make_weight_fixtures(seed=2026)

    # Q4_K & Q6_K byte-stream SUPERBLOCKS readers match direct block decoders identically
    q4_blocks = quantize_q4_k_imatrix(dense)
    q4_direct = q4_k(q4_blocks).reshape(-1)
    q4_stream = SUPERBLOCKS["Q4_K"][2](q4_blocks.tobytes())
    assert np.array_equal(q4_direct, q4_stream)

    q6_blocks = pack_q6_k(dense)
    q6_direct = q6_k(q6_blocks).reshape(-1)
    q6_stream = SUPERBLOCKS["Q6_K"][2](q6_blocks.tobytes())
    assert np.array_equal(q6_direct, q6_stream)

    # MXFP4 interleaved (17 B/block) matches split decoder identically
    mx_blocks, mx_scales = quantize_mxfp4(dense)
    mx_split = dequantize_mxfp4_split(mx_blocks, mx_scales).reshape(-1)
    mx_interleaved = dequantize_mxfp4_interleaved(pack_mxfp4_interleaved(dense))
    assert np.array_equal(mx_split, mx_interleaved)


def test_all_zero_tensor_parity_across_all_formats() -> None:
    zeros = np.zeros((1, 256), dtype=np.float32)

    q8, s8 = quantize(zeros)
    assert np.all((q8.astype(np.float32) * s8[:, None]) == 0.0)

    p6, s6 = six(zeros)
    assert np.all((unpack6(p6).astype(np.float32) * s6[:, None]) == 0.0)

    assert np.all(q4_k(quantize_q4_k_imatrix(zeros)) == 0.0)
    assert np.all(q6_k(pack_q6_k(zeros)) == 0.0)

    pt, st = ternary(zeros)
    assert np.all((unpack_ternary(pt).reshape(-1, TERNARY_GROUP).astype(np.float32) * st.astype(np.float32)[:, None]) == 0.0)

    pb, sb = binary(zeros)
    assert np.all((unpack_binary(pb).reshape(-1, BINARY_GROUP).astype(np.float32) * sb.astype(np.float32)[:, None]) == 0.0)

    mb, ms = quantize_mxfp4(zeros)
    assert np.all(dequantize_mxfp4_split(mb, ms) == 0.0)


def test_parity_table_is_deterministic() -> None:
    assert build_dequant_parity_table(seed=1897) == build_dequant_parity_table(seed=1897)
    assert build_roundtrip_parity_table(seed=1897) == build_roundtrip_parity_table(seed=1897)
