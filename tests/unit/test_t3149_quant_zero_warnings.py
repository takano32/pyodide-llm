"""T3149.2.1: Zero-RuntimeWarning regression suite for Q8_K, MLX, and AWQ/GPTQ
overflow/boundary dequantization, plus exhaustive 34-SOURCES count & finite/Inf/NaN
boundary checks.
"""

from __future__ import annotations

import struct
import warnings

import numpy as np
import pytest
from convert.awq_gptq import (
    dequantize_awq_4bit,
    dequantize_gptq_4bit,
    pack_awq_int32,
    pack_gptq_qweight,
    pack_gptq_qzeros,
)
from convert.mlx import dequantize_mlx_affine, quantize_mlx_affine
from convert.readers import GGUF_TENSORS, SOURCES, source_of
from convert.superblocks import q8_k

INTEGER_STORAGE_TYPES: frozenset[str] = frozenset({"U8", "I8", "I32"})
F16_ONE = 0x3C00
F16_QNAN = 0x7E00
F16_POS_INF = 0x7C00
F16_NEG_INF = 0xFC00
BF16_ONE = 0x3F80
BF16_QNAN = 0x7FC0
BF16_POS_INF = 0x7F80
BF16_NEG_INF = 0xFF80

F16_SCALE_OFFSETS: dict[str, tuple[int, ...]] = {
    "Q8_0": (0,),
    "PQ2_0": (0,),
    "PTQ1_0": (26,),
    "Q1_0": (0,),
    "Q2_K": (80, 82),
    "Q3_K": (108,),
    "Q4_K": (0, 2),
    "Q5_K": (0, 2),
    "Q6_K": (208,),
    "IQ2_XXS": (0,),
    "IQ2_XS": (0,),
    "IQ3_XXS": (0,),
    "IQ1_S": (0,),
    "IQ3_S": (0,),
    "IQ2_S": (0,),
    "IQ4_XS": (0,),
    "TQ1_0": (52,),
    "TQ2_0": (64,),
    "Q4_0": (0,),
    "Q4_1": (0, 2),
    "Q5_0": (0,),
    "Q5_1": (0, 2),
    "Q8_1": (0,),
    "IQ4_NL": (0,),
}


def _assert_no_runtime_warnings(caught: list[warnings.WarningMessage]) -> None:
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, [f"{w.filename}:{w.lineno}: {w.message}" for w in runtime_warnings]


def _set_iq1_m_f16(buf: bytearray, block_offset: int, f16_bits: int) -> None:
    for word in range(4):
        idx = block_offset + 49 + 2 * word
        nibble = (f16_bits >> (4 * word)) & 0x0F
        buf[idx] = (buf[idx] & 0x0F) | (nibble << 4)


def _make_finite_block(name: str) -> bytes:
    src = SOURCES[name]
    if name == "F32":
        return struct.pack("<f", 1.25)
    if name == "F16":
        return struct.pack("<H", F16_ONE)
    if name == "BF16":
        return struct.pack("<H", BF16_ONE)
    if name == "F8_E4M3":
        return bytes([0x38])
    if name in INTEGER_STORAGE_TYPES:
        return bytes([7] * src.size)
    if name == "MXFP4":
        buf = bytearray([0x22] * src.size)
        buf[0] = 127
        return bytes(buf)

    buf = bytearray([0x11] * src.size)
    if name == "Q8_K":
        struct.pack_into("<f", buf, 0, 1.0)
    elif name == "IQ1_M":
        _set_iq1_m_f16(buf, 0, F16_ONE)
    else:
        for off in F16_SCALE_OFFSETS[name]:
            struct.pack_into("<H", buf, off, F16_ONE)
    return bytes(buf)


# ---------------------------------------------------------------------------
# 1. Zero-RuntimeWarning regressions for Q8_K, MLX, and AWQ/GPTQ
# ---------------------------------------------------------------------------


def test_q8_k_random_and_boundary_dequant_zero_runtime_warnings() -> None:
    source = SOURCES["Q8_K"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for blocks in (1, 3, 257):
            raw = np.random.default_rng(blocks).integers(0, 243, blocks * source.size, dtype=np.uint8).tobytes()
            vals = source.read(raw)
            assert vals.shape == (blocks * source.values,)
            assert vals.dtype == np.float32

        # Explicit float32 overflow, +Inf, -Inf, and NaN boundary blocks.
        for scale, q_val, check in (
            (1e38, 127, lambda out: np.all(np.isposinf(out))),
            (-1e38, 127, lambda out: np.all(np.isneginf(out))),
            (float("inf"), 1, lambda out: np.all(np.isposinf(out))),
            (float("-inf"), 1, lambda out: np.all(np.isneginf(out))),
            (float("inf"), 0, lambda out: np.all(np.isnan(out))),
            (float("nan"), 1, lambda out: np.all(np.isnan(out))),
        ):
            block = bytearray(292)
            struct.pack_into("<f", block, 0, scale)
            block[4:260] = bytes([q_val & 0xFF] * 256)
            out = q8_k(np.frombuffer(block, dtype=np.uint8).reshape(1, 292))
            assert out.shape == (1, 256)
            assert out.dtype == np.float32
            assert check(out)
    _assert_no_runtime_warnings(caught)


def test_mlx_overflow_and_nonfinite_rejection_zero_runtime_warnings() -> None:
    packed_max = np.full((1, 8), 0xFFFFFFFF, dtype=np.uint32)
    huge_s = np.full((1, 1), 1e38, dtype=np.float32)
    zero_b = np.zeros((1, 1), dtype=np.float32)

    extreme = np.zeros((1, 64), dtype=np.float32)
    extreme[0, 0] = -3e38
    extreme[0, 1] = 3e38

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="non-finite values"):
            dequantize_mlx_affine(packed_max, huge_s, zero_b, group_size=64, bits=4)

        with pytest.raises(ValueError, match="scale range overflow"):
            quantize_mlx_affine(extreme, group_size=64, bits=4)

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_s = np.full((1, 1), bad_val, dtype=np.float32)
            with pytest.raises(ValueError, match="finite"):
                dequantize_mlx_affine(packed_max, bad_s, zero_b, group_size=64, bits=4)
            bad_mat = np.zeros((1, 64), dtype=np.float32)
            bad_mat[0, 0] = bad_val
            with pytest.raises(ValueError, match="non-finite"):
                quantize_mlx_affine(bad_mat, group_size=64, bits=4)
    _assert_no_runtime_warnings(caught)


def test_awq_gptq_overflow_and_nonfinite_validation_zero_runtime_warnings() -> None:
    awq_qw_max = pack_awq_int32(np.full((64, 16), 15, dtype=np.uint8))
    awq_qz = pack_awq_int32(np.zeros((2, 16), dtype=np.uint8))
    gptq_qw_max = pack_gptq_qweight(np.full((64, 16), 15, dtype=np.uint8))
    gptq_qz = pack_gptq_qzeros(np.full((2, 16), 1, dtype=np.uint8), zero_offset=1)
    huge_sc = np.full((2, 16), 1e38, dtype=np.float32)
    g_idx = np.repeat(np.arange(2, dtype=np.int32), 32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="non-finite values"):
            dequantize_awq_4bit(awq_qw_max, awq_qz, huge_sc, group_size=32)

        with pytest.raises(ValueError, match="non-finite values"):
            dequantize_gptq_4bit(gptq_qw_max, gptq_qz, huge_sc, group_size=32)

        with pytest.raises(ValueError, match="non-finite values"):
            dequantize_gptq_4bit(gptq_qw_max, gptq_qz, huge_sc, group_size=32, g_idx=g_idx)

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_sc = np.full((2, 16), bad_val, dtype=np.float32)
            with pytest.raises(ValueError, match="non-finite"):
                dequantize_awq_4bit(awq_qw_max, awq_qz, bad_sc, group_size=32)
            with pytest.raises(ValueError, match="non-finite"):
                dequantize_gptq_4bit(gptq_qw_max, gptq_qz, bad_sc, group_size=32)
    _assert_no_runtime_warnings(caught)


# ---------------------------------------------------------------------------
# 2. Exhaustive 34-SOURCES count & finite / Inf / NaN boundary checks
# ---------------------------------------------------------------------------


def test_sources_exhaustive_count_and_gguf_mapping() -> None:
    assert len(SOURCES) == 34, f"Expected 34 SOURCES entries, got {len(SOURCES)}: {sorted(SOURCES)}"
    for name, src in SOURCES.items():
        assert src.name == name
        assert src.values >= 1
        assert src.size >= 1
        assert callable(src.read)
        assert source_of("w", name) is src
        if src.ggml is not None:
            assert GGUF_TENSORS[src.ggml] == name


@pytest.mark.parametrize("name", list(SOURCES))
def test_all_34_sources_finite_block_zero_runtime_warnings(name: str) -> None:
    src = SOURCES[name]
    raw = _make_finite_block(name)
    assert len(raw) == src.size
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        vals = src.read(raw)
    _assert_no_runtime_warnings(caught)
    assert vals.shape == (src.values,)
    if name in INTEGER_STORAGE_TYPES:
        assert np.issubdtype(vals.dtype, np.integer)
    else:
        assert np.all(np.isfinite(vals))


@pytest.mark.parametrize("name", ["F32", "F16", "BF16", "Q8_K", "Q4_0", "Q4_K", "Q6_K", "IQ1_M", "TQ1_0", "TQ2_0"])
@pytest.mark.parametrize("kind", ["nan", "+inf", "-inf"])
def test_sources_nonfinite_boundary_propagation(name: str, kind: str) -> None:
    src = SOURCES[name]
    if name == "F32":
        raw = struct.pack("<f", {"nan": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}[kind])
    elif name == "F16":
        raw = struct.pack("<H", {"nan": F16_QNAN, "+inf": F16_POS_INF, "-inf": F16_NEG_INF}[kind])
    elif name == "BF16":
        raw = struct.pack("<H", {"nan": BF16_QNAN, "+inf": BF16_POS_INF, "-inf": BF16_NEG_INF}[kind])
    elif name == "Q8_K":
        buf = bytearray(_make_finite_block("Q8_K"))
        buf[4:260] = bytes([1] * 256)
        struct.pack_into("<f", buf, 0, {"nan": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}[kind])
        raw = bytes(buf)
    elif name == "IQ1_M":
        buf = bytearray(_make_finite_block("IQ1_M"))
        _set_iq1_m_f16(buf, 0, {"nan": F16_QNAN, "+inf": F16_POS_INF, "-inf": F16_NEG_INF}[kind])
        raw = bytes(buf)
    else:
        buf = bytearray(_make_finite_block(name))
        offsets = F16_SCALE_OFFSETS[name]
        f16_bits = {"nan": F16_QNAN, "+inf": F16_POS_INF, "-inf": F16_NEG_INF}[kind]
        if kind == "nan":
            for off in offsets:
                struct.pack_into("<H", buf, off, F16_QNAN)
        else:
            struct.pack_into("<H", buf, offsets[0], f16_bits)
            for sec_off in offsets[1:]:
                struct.pack_into("<H", buf, sec_off, 0x0000)
            if name == "Q4_K":
                buf[4:16] = bytes([0x01] * 12)
                buf[16:] = bytes([0x11] * (src.size - 16))
            elif name == "Q6_K":
                buf[192:208] = bytes([1] * 16)
                buf[0:128] = bytes([0x00] * 128)
            elif name == "TQ1_0":
                buf[0:52] = bytes([0xFF] * 52)
            elif name == "TQ2_0":
                buf[0:64] = bytes([0xAA] * 64)
        raw = bytes(buf)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with np.errstate(invalid="ignore"):
            vals = src.read(raw)
    _assert_no_runtime_warnings(caught)
    assert vals.shape == (src.values,)
    if kind == "nan":
        assert np.any(np.isnan(vals))
    else:
        assert np.any(np.isinf(vals))
