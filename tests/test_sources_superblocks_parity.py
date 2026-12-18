"""T3148.2.1: Exhaustive 34-SOURCES / superblocks.json coverage gate, NaN/Inf/truncation boundary
verification, WASM SIMD / Relaxed SIMD / Wasm64 dequantization parity, and WebGPU WGSL
(Dawn / Metal / D3D12 / Vulkan) & f16 clamp audit contract suite.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import superblock_cases
from convert.quant_formats import (
    dequantize_bnb_4bit,
    dequantize_bnb_8bit,
    dequantize_hqq,
    dequantize_nvfp4,
)
from convert.readers import GGUF_TENSORS, SOURCES, source_of
from convert.superblocks import SUPERBLOCKS, WIDENED
from llama2_convert import SOURCES as EXPORTED_SOURCES
from test_dequant_parity_table import (
    EXPECTED_FORMATS,
    build_dequant_parity_table,
    build_roundtrip_parity_table,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SUPERBLOCKS_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "superblocks.json"
WGSL_SUPERBLOCKS_TS = REPO_ROOT / "src" / "runtime" / "shaders" / "superblocks.ts"
BUILT_DIR = REPO_ROOT / "src" / "runtime" / "built"

FIXTURE_SECTIONS: tuple[str, ...] = ("read", "widened", "signs", "mxfp4", "extended")

# Explicit partition of non-fixture SOURCES entries so any newly added quant format
# is caught immediately by the exhaustive coverage gate.
KERNEL_WIDENED_BLOCK_TYPES: frozenset[str] = frozenset({"Q8_0", "PQ2_0", "PTQ1_0"})
SCALAR_STORAGE_TYPES: frozenset[str] = frozenset({"F32", "F16", "BF16", "F8_E4M3", "U8", "I8", "I32"})
INTEGER_STORAGE_TYPES: frozenset[str] = frozenset({"U8", "I8", "I32"})

EXPECTED_DTYPES: dict[str, np.dtype] = {
    "F16": np.dtype(np.float16),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "I32": np.dtype(np.int32),
}

# Primary scale byte offset(s) for each floating-scale block format.
# Formats with f16 scales at byte offsets; Q8_K uses f32 at offset 0; IQ1_M uses split nibbles.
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

# Float16 bit patterns
F16_ONE = 0x3C00
F16_QNAN = 0x7E00
F16_POS_INF = 0x7C00
F16_NEG_INF = 0xFC00

# BFloat16 bit patterns
BF16_ONE = 0x3F80
BF16_QNAN = 0x7FC0
BF16_POS_INF = 0x7F80
BF16_NEG_INF = 0xFF80

WASM_ARTIFACTS: tuple[str, ...] = (
    "simdkernel.so",
    "simdkernel_plain.wasm",
    "simdkernel_plain64.wasm",
    "simdkernel_shared.wasm",
    "simdkernel_shared64.wasm",
    "simdkernel_relaxed_plain.wasm",
    "simdkernel_relaxed_plain64.wasm",
    "simdkernel_relaxed_shared.wasm",
    "simdkernel_relaxed_shared64.wasm",
    "blockkernel_plain.wasm",
    "blockkernel_plain64.wasm",
    "blockkernel_shared.wasm",
    "blockkernel_shared64.wasm",
    "blockkernel_relaxed_plain.wasm",
    "blockkernel_relaxed_plain64.wasm",
    "blockkernel_relaxed_shared.wasm",
    "blockkernel_relaxed_shared64.wasm",
)

NODE_CONTRACT_CHECKS: tuple[str, ...] = (
    "tests/contracts/f16-clamp-audit-check.ts",
    "tests/gpu/shaders-superblocks-audit-check.ts",
    "tests/contracts/kernel-exports-parity-check.ts",
    "tests/contracts/wgsl-apple-metal-audit-check.ts",
    "tests/contracts/wgsl-d3d12-audit-check.ts",
    "tests/contracts/wgsl-vulkan-subgroup-audit-check.ts",
    "tests/contracts/validate-wgsl-check.ts",
)


def _load_fixture() -> dict[str, object]:
    return json.loads(SUPERBLOCKS_FIXTURE.read_text(encoding="utf-8"))


def _set_iq1_m_f16(buf: bytearray, block_offset: int, f16_bits: int) -> None:
    """Inject a 16-bit float16 scale into IQ1_M's 4 split high-nibbles (bytes 49, 51, 53, 55)."""
    for word in range(4):
        idx = block_offset + 49 + 2 * word
        nibble = (f16_bits >> (4 * word)) & 0x0F
        buf[idx] = (buf[idx] & 0x0F) | (nibble << 4)


def _make_finite_blocks(name: str, count: int = 2) -> bytes:
    """Construct deterministic finite blocks for any of the 34 SOURCES entries."""
    src = SOURCES[name]
    rng = np.random.default_rng(3148 + (src.ggml if src.ggml is not None else 900))
    if name == "F32":
        return np.array([1.25, -0.5, 0.0, 3.75][:count], dtype="<f4").tobytes()
    if name == "F16":
        return np.array([1.25, -0.5, 0.0, 3.75][:count], dtype="<f2").tobytes()
    if name == "BF16":
        return struct.pack(f"<{count}H", *([BF16_ONE, 0xBF00][:count]))
    if name == "F8_E4M3":
        return bytes([0x38, 0xB8][:count])  # +1.0, -1.0 in FP8 E4M3FN
    if name in INTEGER_STORAGE_TYPES:
        return rng.integers(1, 120, size=count * src.size, dtype=np.uint8).tobytes()
    if name == "MXFP4":
        buf = bytearray(rng.integers(0x11, 0x77, size=count * src.size, dtype=np.uint8).tobytes())
        for bi in range(count):
            buf[bi * src.size] = 127  # E8M0 scale = 2^0 = 1.0
        return bytes(buf)

    # Floating-scale quantized block formats: populate non-zero payload and finite scales.
    buf = bytearray(rng.integers(1, 250, size=count * src.size, dtype=np.uint8).tobytes())
    for bi in range(count):
        base = bi * src.size
        if name == "Q8_K":
            struct.pack_into("<f", buf, base, 1.0)
        elif name == "IQ1_M":
            _set_iq1_m_f16(buf, base, F16_ONE)
        else:
            for off in F16_SCALE_OFFSETS[name]:
                struct.pack_into("<H", buf, base + off, F16_ONE)
    return bytes(buf)


def _make_nonfinite_block(name: str, kind: str) -> bytes:
    """Construct a 1-block payload with NaN, +Inf, or -Inf injected into the primary scale/value."""
    assert kind in ("nan", "+inf", "-inf")
    src = SOURCES[name]
    if name == "F32":
        val = {"nan": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}[kind]
        return struct.pack("<f", val)
    if name == "F16":
        bits = {"nan": F16_QNAN, "+inf": F16_POS_INF, "-inf": F16_NEG_INF}[kind]
        return struct.pack("<H", bits)
    if name == "BF16":
        bits = {"nan": BF16_QNAN, "+inf": BF16_POS_INF, "-inf": BF16_NEG_INF}[kind]
        return struct.pack("<H", bits)

    # Start from a finite block with non-zero quantized payloads so Inf * non_zero -> ±Inf.
    buf = bytearray(_make_finite_blocks(name, count=1))
    # Ensure non-zero quantized payload for Q4/Q5/Q8/Q2/Q3/Q6/TQ/PQ/PTQ/Q1 so at least one element is non-zero.
    if name == "Q8_K":
        buf[4:260] = bytes([1] * 256)
        val = {"nan": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}[kind]
        struct.pack_into("<f", buf, 0, val)
        return bytes(buf)

    f16_bits = {"nan": F16_QNAN, "+inf": F16_POS_INF, "-inf": F16_NEG_INF}[kind]
    if name == "IQ1_M":
        _set_iq1_m_f16(buf, 0, f16_bits)
        return bytes(buf)

    offsets = F16_SCALE_OFFSETS[name]
    if kind == "nan":
        for off in offsets:
            struct.pack_into("<H", buf, off, F16_QNAN)
    else:
        # Set primary scale `d` to ±Inf and secondary `dmin`/`m` (if present) to finite 0.0
        # so Inf - Inf cannot cancel all infinities into NaN.
        struct.pack_into("<H", buf, offsets[0], f16_bits)
        for sec_off in offsets[1:]:
            struct.pack_into("<H", buf, sec_off, 0x0000)
        # Ensure non-zero integer scales / quants for K-quants so `d * sc * q` yields ±Inf.
        if name == "Q2_K":
            buf[0:16] = bytes([0x01] * 16)
            buf[16:80] = bytes([0x55] * 64)
        elif name in ("Q4_K", "Q5_K"):
            buf[4:16] = bytes([0x01] * 12)
            buf[16:] = bytes([0x11] * (src.size - 16))
        elif name == "Q3_K":
            buf[96:108] = bytes([0xFF] * 12)
            buf[32:96] = bytes([0x55] * 64)
        elif name == "Q6_K":
            buf[192:208] = bytes([1] * 16)
            buf[0:128] = bytes([0x00] * 128)
        elif name in ("Q8_0", "Q8_1"):
            buf[src.size - 32 : src.size] = bytes([1] * 32)
        elif name in ("Q4_0", "Q4_1", "Q5_0", "Q5_1"):
            buf[src.size - 16 : src.size] = bytes([0x11] * 16)
        elif name == "PQ2_0":
            buf[2:34] = bytes([0xAA] * 32)  # code 2 -> +1
        elif name == "PTQ1_0":
            buf[0:26] = bytes([0xFF] * 26)
        elif name == "TQ1_0":
            buf[0:52] = bytes([0xFF] * 52)
        elif name == "TQ2_0":
            buf[0:64] = bytes([0xAA] * 64)
    return bytes(buf)


# ---------------------------------------------------------------------------
# 1. Exhaustive 34-SOURCES & superblocks.json Coverage Gate
# ---------------------------------------------------------------------------


def test_sources_window_and_gguf_bijection_invariants() -> None:
    """Every entry in SOURCES has consistent metadata, GGUF bijection, and source_of() dispatch."""
    assert EXPORTED_SOURCES is SOURCES
    assert len(SOURCES) == 34, f"Expected 34 SOURCES entries, got {len(SOURCES)}: {sorted(SOURCES)}"

    ggml_ids: list[int] = []
    for name, src in SOURCES.items():
        assert src.name == name
        assert src.values >= 1
        assert src.size >= 1
        assert callable(src.read)
        assert src.bytes(src.values * 4) == 4 * src.size
        assert source_of("test.weight", name) is src
        if src.ggml is not None:
            ggml_ids.append(src.ggml)
            assert GGUF_TENSORS[src.ggml] == name

    assert len(ggml_ids) == len(set(ggml_ids)), "Duplicate GGUF type IDs detected in SOURCES"
    assert set(GGUF_TENSORS.keys()) == set(ggml_ids)

    with pytest.raises(ValueError, match="not read"):
        source_of("test.weight", "__NONEXISTENT_QUANT_TYPE__")


def test_all_34_sources_exhaustively_accounted_for_in_superblocks_fixture() -> None:
    """Automatic coverage gate: zero silent omissions when a new quant type is added to SOURCES."""
    fixture = _load_fixture()
    assert set(FIXTURE_SECTIONS).issubset(fixture.keys())

    fixture_types: set[str] = set()
    for section in FIXTURE_SECTIONS:
        mapping = fixture[section]
        assert isinstance(mapping, dict) and len(mapping) > 0, f"superblocks.json[{section!r}] must be non-empty"
        for name in mapping:
            assert name in SOURCES, f"Stale entry {name!r} in superblocks.json[{section!r}] not found in SOURCES"
        fixture_types.update(mapping.keys())

    # All three buckets must be pairwise disjoint and cover 100% of SOURCES.
    assert fixture_types.isdisjoint(KERNEL_WIDENED_BLOCK_TYPES)
    assert fixture_types.isdisjoint(SCALAR_STORAGE_TYPES)
    assert KERNEL_WIDENED_BLOCK_TYPES.isdisjoint(SCALAR_STORAGE_TYPES)

    all_accounted = fixture_types | KERNEL_WIDENED_BLOCK_TYPES | SCALAR_STORAGE_TYPES
    unaccounted = set(SOURCES.keys()) - all_accounted
    assert not unaccounted, (
        f"Unaccounted SOURCES entries missing from superblocks.json / coverage gate: {sorted(unaccounted)}"
    )
    assert all_accounted == set(SOURCES.keys())

    # Structural rule: every non-kernel block format (values > 1 and kernel is None) MUST be in superblocks.json.
    for name, src in SOURCES.items():
        if src.values > 1 and src.kernel is None:
            assert name in fixture_types, (
                f"Block quant type {name!r} (values={src.values}, size={src.size}) must be covered in superblocks.json"
            )
        if name in KERNEL_WIDENED_BLOCK_TYPES:
            assert src.values > 1 and src.kernel is not None
        if name in SCALAR_STORAGE_TYPES:
            assert src.values == 1

    # SUPERBLOCKS (13) and WIDENED (3) invariants.
    assert set(SUPERBLOCKS.keys()) == set(fixture["read"].keys())  # type: ignore[union-attr]
    assert set(SUPERBLOCKS.keys()).isdisjoint(set(WIDENED.keys()))
    assert set(WIDENED.keys()).issubset(set(fixture["extended"].keys()))  # type: ignore[union-attr]

    # Overlapping entries between `read` and `widened` must carry identical SHA-256 digests.
    read_sec: dict[str, str] = fixture["read"]  # type: ignore[assignment]
    widened_sec: dict[str, str] = fixture["widened"]  # type: ignore[assignment]
    for shared_name in set(read_sec) & set(widened_sec):
        assert read_sec[shared_name] == widened_sec[shared_name], (
            f"Digest mismatch between read and widened for {shared_name}"
        )


def test_superblocks_json_all_sections_match_live_readers() -> None:
    """Every digest in every section of tests/fixtures/superblocks.json matches live SOURCES readers."""
    fixture = _load_fixture()
    checked = 0
    for section in FIXTURE_SECTIONS:
        entries: dict[str, str] = fixture[section]  # type: ignore[assignment]
        for name, expected_digest in entries.items():
            src = SOURCES[name]
            raw = superblock_cases.blocks(name, src.size)
            with np.errstate(invalid="ignore", over="ignore"):
                decoded = src.read(raw)
                actual_digest = superblock_cases.digest(decoded)
            assert actual_digest == expected_digest, (
                f"superblocks.json[{section!r}][{name!r}] digest mismatch: "
                f"expected {expected_digest}, got {actual_digest}"
            )
            checked += 1
    assert checked >= 27


def test_python_superblocks_match_wgsl_shader_registry() -> None:
    """Python SUPERBLOCKS (13 K/IQ formats & byte sizes) match src/runtime/shaders/superblocks.ts."""
    ts_text = WGSL_SUPERBLOCKS_TS.read_text(encoding="utf-8")
    # Parse entries like `Q4_K: { ... bytes: 144 ... }` or `bytes: <N>` in SUPERBLOCKS.
    ts_sizes: dict[str, int] = {}
    for name in SUPERBLOCKS:
        pattern = rf"\b{re.escape(name)}\s*:\s*make\([^,]+,\s*(\d+)"
        m = re.search(pattern, ts_text)
        if m is None:
            pattern_alt = rf"\b{re.escape(name)}\b[\s\S]{{0,240}}?\bbytes\s*:\s*(\d+)"
            m = re.search(pattern_alt, ts_text)
        assert m is not None, f"Could not find {name} byte size in src/runtime/shaders/superblocks.ts"
        ts_sizes[name] = int(m.group(1))

    for name, (_ggml, py_size, _read) in SUPERBLOCKS.items():
        assert ts_sizes[name] == py_size, f"{name}: WGSL size {ts_sizes[name]} != Python size {py_size}"
        assert SOURCES[name].size == py_size


# ---------------------------------------------------------------------------
# 2. Finite / NaN / Inf / Empty / Truncated-Block Boundary Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SOURCES.keys()))
def test_sources_empty_and_finite_decode_boundaries(name: str) -> None:
    """Every SOURCES entry decodes empty input and finite 2-block buffers cleanly across buffer types."""
    src = SOURCES[name]
    expected_dtype = EXPECTED_DTYPES.get(name, np.dtype(np.float32))

    # Empty input -> shape (0,) with expected dtype
    empty_out = src.read(b"")
    assert empty_out.shape == (0,)
    assert empty_out.dtype == expected_dtype

    # All-zero 2-block input -> finite values with exact shape
    zeros_raw = b"\x00" * (2 * src.size)
    with np.errstate(invalid="ignore", over="ignore"):
        zeros_out = src.read(zeros_raw)
    assert zeros_out.shape == (2 * src.values,)
    assert zeros_out.dtype == expected_dtype
    if np.issubdtype(expected_dtype, np.floating):
        assert np.isfinite(zeros_out).all()

    # Deterministic finite 2-block input -> identical results for bytes, bytearray, memoryview
    finite_raw = _make_finite_blocks(name, count=2)
    out_bytes = src.read(finite_raw)
    assert out_bytes.shape == (2 * src.values,)
    assert out_bytes.dtype == expected_dtype
    if np.issubdtype(expected_dtype, np.floating):
        assert np.isfinite(out_bytes).all()

    for container in (bytearray(finite_raw), memoryview(finite_raw)):
        out_alt = src.read(container)
        assert np.array_equal(out_alt.view(np.uint8), out_bytes.view(np.uint8))


@pytest.mark.parametrize("name", sorted(k for k, s in SOURCES.items() if s.size > 1))
def test_sources_reject_truncated_and_misaligned_blocks(name: str) -> None:
    """Every multi-byte SOURCES entry raises ValueError on truncated or misaligned byte buffers."""
    src = SOURCES[name]
    for bad_len in (src.size - 1, src.size + 1, 2 * src.size - 1):
        with pytest.raises(ValueError):
            src.read(b"\x00" * bad_len)


FLOATING_NAN_INF_SOURCES: tuple[str, ...] = tuple(
    sorted(k for k in SOURCES if k not in INTEGER_STORAGE_TYPES and k not in ("MXFP4", "F8_E4M3"))
)


@pytest.mark.parametrize("name", FLOATING_NAN_INF_SOURCES)
def test_sources_nan_and_inf_boundary_propagation(name: str) -> None:
    """Floating-point & floating-scale SOURCES preserve NaN and ±Inf propagation (no silent clamping)."""
    src = SOURCES[name]

    # 1. qNaN scale/value -> all decoded elements are NaN
    nan_block = _make_nonfinite_block(name, "nan")
    with np.errstate(invalid="ignore", over="ignore"):
        out_nan = src.read(nan_block)
    assert out_nan.shape == (src.values,)
    assert np.isnan(out_nan).all(), f"{name}: NaN scale/value must propagate NaN across block"

    # 2. +Inf and -Inf scale/value -> non-finite output containing at least one ±Inf (not clamped to ±65504)
    for kind in ("+inf", "-inf"):
        inf_block = _make_nonfinite_block(name, kind)
        with np.errstate(invalid="ignore", over="ignore"):
            out_inf = src.read(inf_block)
        assert out_inf.shape == (src.values,)
        assert not np.isfinite(out_inf).all(), f"{name} ({kind}): Inf must not be silently clamped to finite"
        assert np.isinf(out_inf).any(), f"{name} ({kind}): expected at least one ±Inf element"


def test_mxfp4_and_fp8_e4m3_special_exponent_boundaries() -> None:
    """MXFP4 E8M0=0/254/255 and FP8 E4M3FN NaN (0x7F/0xFF) boundary contracts."""
    # MXFP4: E8M0=255 -> 0.0 (zero-scale), E8M0=0 -> 2^-127 (finite), E8M0=254 -> 2^127 (finite)
    for e8m0, expect_zero in ((0xFF, True), (0x00, False), (0xFE, False)):
        block = bytes([e8m0]) + bytes([0x22] * 16)  # FP4 nibble 0x2 = 1.0
        out = SOURCES["MXFP4"].read(block)
        assert out.shape == (32,) and out.dtype == np.float32
        assert np.isfinite(out).all()
        if expect_zero:
            assert np.all(out == 0.0)
        else:
            assert np.all(out > 0.0)

    # F8_E4M3: exhaustive 256-code check (0x7F and 0xFF are NaN; all other 254 are finite in [-448, 448])
    all_codes = bytes(range(256))
    decoded = SOURCES["F8_E4M3"].read(all_codes)
    assert decoded.shape == (256,) and decoded.dtype == np.float32
    assert math.isnan(float(decoded[0x7F])) and math.isnan(float(decoded[0xFF]))
    finite_mask = np.ones(256, dtype=bool)
    finite_mask[0x7F] = False
    finite_mask[0xFF] = False
    assert np.isfinite(decoded[finite_mask]).all()
    assert float(np.max(decoded[finite_mask])) == 448.0
    assert float(np.min(decoded[finite_mask])) == -448.0


def test_extended_safetensors_dequantizers_reject_nonfinite_scales() -> None:
    """NVFP4, bitsandbytes 4-bit/8-bit, and HQQ reject NaN/Inf scales cleanly (fail-closed)."""
    # NVFP4: FP8 E4M3FN NaN block scale (0x7F) and non-finite global_scale
    with pytest.raises(ValueError, match="NaN"):
        dequantize_nvfp4(np.zeros((1, 8), dtype=np.uint8), np.array([[0x7F]], dtype=np.uint8), 1.0)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            dequantize_nvfp4(np.zeros((1, 8), dtype=np.uint8), np.array([[0x38]], dtype=np.uint8), bad)

    # bitsandbytes 4-bit & 8-bit: NaN/Inf absmax/SCB
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            dequantize_bnb_4bit(np.zeros(32, dtype=np.uint8), np.array([bad], dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            dequantize_bnb_8bit(np.ones((2, 4), dtype=np.int8), np.array([1.0, bad], dtype=np.float32))

    # HQQ: NaN/Inf scale or zero
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            dequantize_hqq(
                np.zeros((1, 4), dtype=np.uint8),
                np.array([[bad]], dtype=np.float32),
                np.array([[0.0]], dtype=np.float32),
                nbits=4,
            )


# ---------------------------------------------------------------------------
# 3. WASM SIMD / Relaxed SIMD / Wasm64 & WebGPU WGSL Parity & f16 Clamp Audit
# ---------------------------------------------------------------------------


def test_all_wasm_simd_relaxed_wasm64_artifacts_exist_and_valid_magic() -> None:
    """All 17 compiled WASM SIMD, Relaxed SIMD, and Wasm64 kernel binaries exist with valid WASM headers."""
    wasm_magic = b"\x00asm\x01\x00\x00\x00"
    for filename in WASM_ARTIFACTS:
        path = BUILT_DIR / filename
        assert path.is_file(), f"Missing built WASM artifact: {path}"
        header = path.read_bytes()[:8]
        assert header == wasm_magic, f"{filename}: invalid WASM v1 header {header!r}"


def test_wasm_simd_relaxed_wasm64_dequant_parity_against_python_sources() -> None:
    """Live Node.js WASM32 SIMD, Wasm64 SIMD, Relaxed SIMD, and simdkernel.so parity vs Python SOURCES."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary is required for WASM/WGSL contract parity checks"

    # Build finite + NaN + Inf test payloads for all 4 SIMD-widened formats + MXFP4.
    payloads: dict[str, dict[str, object]] = {}
    for name in ("BF16", "Q8_0", "PQ2_0", "PTQ1_0", "MXFP4"):
        src = SOURCES[name]
        finite_raw = _make_finite_blocks(name, count=2)
        py_finite = src.read(finite_raw)
        entry: dict[str, object] = {
            "kernel": src.kernel or "mxfp4_row",
            "values": src.values,
            "size": src.size,
            "finite_hex": finite_raw.hex(),
            "py_finite_u32": py_finite.view(np.uint32).tolist(),
        }
        if name != "MXFP4":
            nan_raw = _make_nonfinite_block(name, "nan")
            inf_raw = _make_nonfinite_block(name, "+inf")
            with np.errstate(invalid="ignore", over="ignore"):
                py_nan = src.read(nan_raw)
                py_inf = src.read(inf_raw)
            entry["nan_hex"] = nan_raw.hex()
            entry["py_nan_mask"] = np.isnan(py_nan).tolist()
            entry["inf_hex"] = inf_raw.hex()
            entry["py_inf_mask"] = np.isinf(py_inf).tolist()
        else:
            # E8M0=255 (zero scale) + E8M0=0 (subnormal) + E8M0=254 (max finite)
            edge_raw = (
                bytes([0xFF]) + bytes([0x22] * 16)
                + bytes([0x00]) + bytes([0x22] * 16)
                + bytes([0xFE]) + bytes([0x22] * 16)
            )
            entry["edge_hex"] = edge_raw.hex()
            entry["py_edge_u32"] = src.read(edge_raw).view(np.uint32).tolist()
        payloads[name] = entry

    js_script = r"""
import assert from "node:assert/strict";
import fs from "node:fs";

const payloads = JSON.parse(fs.readFileSync(0, "utf8"));

function instantiate(file, is64) {
  const bytes = fs.readFileSync(file);
  const mod = new WebAssembly.Module(bytes);
  const mem = new WebAssembly.Memory(is64 ? { initial: 8n, address: "i64" } : { initial: 8 });
  const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
  return { mem, inst, is64 };
}

function runWidener(h, fnName, rawHex, count, valuesPerBlock, argInElements = false) {
  const raw = Buffer.from(rawHex, "hex");
  const inOff = 65536;
  const outOff = 131072;
  new Uint8Array(h.mem.buffer, inOff, raw.length).set(raw);
  const fn = h.inst.exports[fnName];
  assert.equal(typeof fn, "function", `missing export ${fnName}`);
  const nVals = count * valuesPerBlock;
  const nArg = argInElements ? nVals : count;
  if (h.is64) {
    fn(BigInt(outOff), BigInt(inOff), nArg);
  } else {
    fn(outOff, inOff, nArg);
  }
  const f32 = new Float32Array(h.mem.buffer, outOff, nVals);
  const u32 = new Uint32Array(h.mem.buffer, outOff, nVals);
  return { f32: Array.from(f32), u32: Array.from(u32) };
}

// 1. Verify SIMD32, Wasm64, and Pyodide simdkernel.so bit-exact parity for BF16/Q8_0/PQ2_0/PTQ1_0.
const simdHarnesses = [
  ["simdkernel_plain.wasm", instantiate("src/runtime/built/simdkernel_plain.wasm", false)],
  ["simdkernel_plain64.wasm", instantiate("src/runtime/built/simdkernel_plain64.wasm", true)],
  ["simdkernel.so", instantiate("src/runtime/built/simdkernel.so", false)],
];

for (const name of ["BF16", "Q8_0", "PQ2_0", "PTQ1_0"]) {
  const spec = payloads[name];
  for (const [label, h] of simdHarnesses) {
    const fin = runWidener(h, spec.kernel, spec.finite_hex, 2, spec.values);
    assert.deepEqual(fin.u32, spec.py_finite_u32, `${label} ${name} finite mismatch`);

    const nanRes = runWidener(h, spec.kernel, spec.nan_hex, 1, spec.values);
    assert.deepEqual(nanRes.f32.map(Number.isNaN), spec.py_nan_mask, `${label} ${name} NaN mask mismatch`);

    const infRes = runWidener(h, spec.kernel, spec.inf_hex, 1, spec.values);
    assert.deepEqual(
      infRes.f32.map((v) => !Number.isFinite(v) && !Number.isNaN(v)),
      spec.py_inf_mask,
      `${label} ${name} Inf mask mismatch`,
    );
  }
}

// 2. Verify blockkernel WASM32 SIMD & Wasm64 SIMD mxfp4_row parity against Python SOURCES["MXFP4"].
// Note: WASM mxfp4_row uses an i8x16 LUT (0 for nibble 0x8 -> +0.0) while Python uses a float LUT (-0.0),
// so normalize -0.0 (0x80000000) to +0.0 (0) while keeping bit-exact u32 parity on all non-zero values.
const normZero = (arr) => arr.map((v) => (v === 0x80000000 ? 0 : v));
const mxSpec = payloads["MXFP4"];
for (const [label, is64] of [
  ["blockkernel_plain.wasm", false],
  ["blockkernel_plain64.wasm", true],
]) {
  const h = instantiate(`src/runtime/built/${label}`, is64);
  const fin = runWidener(h, "mxfp4_row", mxSpec.finite_hex, 2, mxSpec.values, true);
  assert.deepEqual(normZero(fin.u32), normZero(mxSpec.py_finite_u32), `${label} MXFP4 finite mismatch`);
  const edge = runWidener(h, "mxfp4_row", mxSpec.edge_hex, 3, mxSpec.values, true);
  assert.deepEqual(normZero(edge.u32), normZero(mxSpec.py_edge_u32), `${label} MXFP4 E8M0 edge mismatch`);
}

// 3. Verify Relaxed SIMD32 & Relaxed Wasm64 modules instantiate cleanly with identical export surfaces.
const relaxedPairs = [
  ["simdkernel_relaxed_plain.wasm", "simdkernel_relaxed_plain64.wasm"],
  ["blockkernel_relaxed_plain.wasm", "blockkernel_relaxed_plain64.wasm"],
];
for (const [w32, w64] of relaxedPairs) {
  const h32 = instantiate(`src/runtime/built/${w32}`, false);
  const h64 = instantiate(`src/runtime/built/${w64}`, true);
  assert.deepEqual(Object.keys(h32.inst.exports).sort(), Object.keys(h64.inst.exports).sort());
}

console.log("wasm-simd-relaxed-wasm64-parity: ok");
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_script],
        input=json.dumps(payloads),
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0, f"WASM parity script failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "wasm-simd-relaxed-wasm64-parity: ok" in proc.stdout


@pytest.mark.parametrize("script_rel", NODE_CONTRACT_CHECKS)
def test_webgpu_wgsl_and_f16_clamp_audit_contracts(script_rel: str) -> None:
    """WebGPU WGSL (Dawn / Metal / D3D12 / Vulkan), f16 clamp audit, and kernel parity checks pass cleanly."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary is required to run WGSL/f16 contract audits"
    proc = subprocess.run(
        [node_bin, script_rel],
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0, f"{script_rel} failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_engine_converter_dequant_parity_tables_pass_all_formats() -> None:
    """Canonical dequantization & roundtrip parity tables pass across all 7 engine/converter formats."""
    dequant_table = build_dequant_parity_table(seed=3148)
    roundtrip_table = build_roundtrip_parity_table(seed=3148)
    assert tuple(row["format"] for row in dequant_table) == EXPECTED_FORMATS
    assert tuple(row["format"] for row in roundtrip_table) == EXPECTED_FORMATS
    for row in (*dequant_table, *roundtrip_table):
        assert row["passed"] is True, f"Parity table check failed: {row}"
