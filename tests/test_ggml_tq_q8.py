"""T3071: Exact bit-level dequantization and GGUF dispatch tests for TQ1_0, TQ2_0, Q8_1, and Q8_K."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from convert.gguf import gguf_model
from convert.readers import GGUF_TENSORS, SOURCES, q8_1, source_of
from convert.superblocks import AT_ONCE, WIDENED, pack_q8_k, q8_k, tq1_0, tq2_0

# ---------------------------------------------------------------------------
# Independent scalar references matching upstream llama.cpp (ggml-quants.c)
# ---------------------------------------------------------------------------

_POW3 = (1, 3, 9, 27, 81, 243)


def _ref_dequant_tq1_0_block(block: bytes) -> np.ndarray:
    """Scalar reference matching upstream llama.cpp `dequantize_row_tq1_0`."""
    assert len(block) == 54
    d = np.float32(np.frombuffer(block[52:54], dtype="<f2")[0])
    qs = block[:48]
    qh = block[48:52]
    out = np.empty(256, dtype=np.float32)
    idx = 0
    # First 32 bytes of qs: 5 trits per byte (160 values)
    for n in range(5):
        p = _POW3[n]
        for m in range(32):
            q = (qs[m] * p) & 0xFF
            xi = (q * 3) >> 8
            out[idx] = np.float32(xi - 1) * d
            idx += 1
    # Remaining 16 bytes of qs: 5 trits per byte (80 values)
    for n in range(5):
        p = _POW3[n]
        for m in range(16):
            q = (qs[32 + m] * p) & 0xFF
            xi = (q * 3) >> 8
            out[idx] = np.float32(xi - 1) * d
            idx += 1
    # 4 bytes of qh: 4 trits per byte (16 values)
    for n in range(4):
        p = _POW3[n]
        for m in range(4):
            q = (qh[m] * p) & 0xFF
            xi = (q * 3) >> 8
            out[idx] = np.float32(xi - 1) * d
            idx += 1
    assert idx == 256
    return out


def _ref_dequant_tq2_0_block(block: bytes) -> np.ndarray:
    """Scalar reference matching upstream llama.cpp `dequantize_row_tq2_0`."""
    assert len(block) == 66
    d = np.float32(np.frombuffer(block[64:66], dtype="<f2")[0])
    qs = block[:64]
    out = np.empty(256, dtype=np.float32)
    idx = 0
    for j in (0, 32):
        for l_idx in range(4):
            shift = l_idx * 2
            for m in range(32):
                q = (qs[j + m] >> shift) & 3
                out[idx] = np.float32(q - 1) * d
                idx += 1
    assert idx == 256
    return out


def _ref_dequant_q8_1_block(block: bytes) -> np.ndarray:
    """Scalar reference matching upstream llama.cpp `block_q8_1` (d f16, s f16, qs[32] i8)."""
    assert len(block) == 36
    d = np.float32(np.frombuffer(block[0:2], dtype="<f2")[0])
    qs = np.frombuffer(block[4:36], dtype=np.int8)
    return np.array([d * np.float32(int(v)) for v in qs], dtype=np.float32)


def _ref_dequant_q8_k_block(block: bytes) -> np.ndarray:
    """Scalar reference matching upstream llama.cpp `dequantize_row_q8_K`."""
    assert len(block) == 292
    d = np.float32(np.frombuffer(block[0:4], dtype="<f4")[0])
    qs = np.frombuffer(block[4:260], dtype=np.int8)
    return np.array([d * np.float32(int(v)) for v in qs], dtype=np.float32)


def _pack_tq1_0_trits(trits: np.ndarray, d_f16: float) -> bytes:
    """Pack a 256-element ternary vector in {-1, 0, +1} into a 54-byte TQ1_0 block."""
    assert trits.shape == (256,)
    digits = (trits + 1).astype(np.int32)
    assert np.all((digits >= 0) & (digits <= 2))

    def pack_group(vals: np.ndarray, n_digits: int, width: int) -> bytes:
        # vals has shape (n_digits, width); digit 0 is most significant
        acc = np.zeros(width, dtype=np.int32)
        for k in range(n_digits):
            acc = acc * 3 + vals[k]
        denom = 3**n_digits
        return ((acc * 256 + denom - 1) // denom).astype(np.uint8).tobytes()

    qs0 = pack_group(digits[:160].reshape(5, 32), 5, 32)
    qs1 = pack_group(digits[160:240].reshape(5, 16), 5, 16)
    qh = pack_group(digits[240:256].reshape(4, 4), 4, 4)
    return qs0 + qs1 + qh + struct.pack("<e", float(np.float16(d_f16)))


def _pack_tq2_0_trits(trits: np.ndarray, d_f16: float) -> bytes:
    """Pack a 256-element ternary vector in {-1, 0, +1} into a 66-byte TQ2_0 block."""
    assert trits.shape == (256,)
    codes = (trits + 1).astype(np.uint8)
    assert np.all((codes >= 0) & (codes <= 2))
    qs = bytearray(64)
    for half in range(2):
        for l_idx in range(4):
            base = half * 128 + l_idx * 32
            for m in range(32):
                qs[half * 32 + m] |= int(codes[base + m]) << (l_idx * 2)
    return bytes(qs) + struct.pack("<e", float(np.float16(d_f16)))


# ---------------------------------------------------------------------------
# Registration & metadata contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "ggml_id", "block_values", "block_bytes", "in_widened"),
    [
        ("TQ1_0", 34, 256, 54, True),
        ("TQ2_0", 35, 256, 66, True),
        ("Q8_1", 9, 32, 36, False),
        ("Q8_K", 15, 256, 292, True),
    ],
)
def test_registry_and_gguf_lookup(
    name: str,
    ggml_id: int,
    block_values: int,
    block_bytes: int,
    in_widened: bool,
) -> None:
    assert name in SOURCES
    src = SOURCES[name]
    assert src.name == name
    assert src.ggml == ggml_id
    assert src.values == block_values
    assert src.size == block_bytes
    assert src.kernel is None
    assert GGUF_TENSORS[ggml_id] == name
    assert source_of("layer.weight", name) is src
    assert src.bytes(4 * block_values) == 4 * block_bytes
    if in_widened:
        assert name in WIDENED
        assert WIDENED[name][0] == ggml_id
        assert WIDENED[name][1] == block_bytes
        assert src.read is WIDENED[name][2]
    else:
        assert name not in WIDENED


# ---------------------------------------------------------------------------
# TQ1_0 (ggml type 34)
# ---------------------------------------------------------------------------


def test_tq1_0_zeros_extremes_and_all_byte_values() -> None:
    # 1. All-zero block (d = +0.0, all bytes 0 -> trits -1, -1 * +0.0 = -0.0)
    zero_blk = bytes(54)
    got_zero = SOURCES["TQ1_0"].read(zero_blk)
    ref_zero = _ref_dequant_tq1_0_block(zero_blk)
    assert got_zero.dtype == np.float32 and got_zero.shape == (256,)
    assert np.array_equal(got_zero.view(np.uint32), ref_zero.view(np.uint32))

    # 2. Signed-zero scale (-0.0) and all-zero ternary values (trit=0 everywhere)
    all_zero_trits = _pack_tq1_0_trits(np.zeros(256, dtype=np.int8), -0.0)
    got_neg0 = SOURCES["TQ1_0"].read(all_zero_trits)
    ref_neg0 = _ref_dequant_tq1_0_block(all_zero_trits)
    assert np.array_equal(got_neg0.view(np.uint32), ref_neg0.view(np.uint32))

    # 3. Extremes: all -1, all +1, negative/subnormal/max float16 scales
    for scale in (1.0, -1.0, 0.03125, float(np.float16(2**-24)), 65504.0, -65504.0):
        for val in (-1, 0, 1):
            trits = np.full(256, val, dtype=np.int8)
            blk = _pack_tq1_0_trits(trits, scale)
            got = SOURCES["TQ1_0"].read(blk)
            ref = _ref_dequant_tq1_0_block(blk)
            assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))
            expected = np.full(256, np.float32(val) * np.float32(np.float16(scale)), dtype=np.float32)
            assert np.array_equal(got.view(np.uint32), expected.view(np.uint32))

    # 4. Exhaustive 0..255 byte sweep (including bytes 243..255 above 3^5 - 1)
    # 6 blocks * 52 packed bytes = 312 > 256, covers every byte value in qs and qh
    rng = np.random.default_rng(307101)
    blocks = np.zeros((6, 54), dtype=np.uint8)
    all_bytes = np.arange(256, dtype=np.uint8)
    flat_payload = np.resize(all_bytes, 6 * 52).reshape(6, 52)
    blocks[:, :52] = flat_payload
    scales = np.array([0.25, -0.5, 1.5, 0.0078125, -3.25, 0.0], dtype="<f2")
    blocks[:, 52:54] = scales.view(np.uint8).reshape(6, 2)

    got = SOURCES["TQ1_0"].read(blocks.tobytes())
    ref = np.concatenate([_ref_dequant_tq1_0_block(bytes(b)) for b in blocks])
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))

    # 5. Mixed ternary pattern roundtrip across multi-block rows
    trits_multi = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(5, 256))
    scales_multi = [0.125, -0.375, 2.5, -0.0625, 0.75]
    raw_multi = b"".join(_pack_tq1_0_trits(trits_multi[i], scales_multi[i]) for i in range(5))
    got_multi = SOURCES["TQ1_0"].read(raw_multi).reshape(5, 256)
    for i in range(5):
        expected_row = trits_multi[i].astype(np.float32) * np.float32(np.float16(scales_multi[i]))
        assert np.array_equal(got_multi[i].view(np.uint32), expected_row.view(np.uint32))


# ---------------------------------------------------------------------------
# TQ2_0 (ggml type 35)
# ---------------------------------------------------------------------------


def test_tq2_0_zeros_extremes_strided_layout_and_all_codes() -> None:
    # 1. Zero block & signed-zero scale
    for raw_d in (struct.pack("<e", 0.0), struct.pack("<e", -0.0)):
        blk = bytes(64) + raw_d
        got = SOURCES["TQ2_0"].read(blk)
        ref = _ref_dequant_tq2_0_block(blk)
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))

    # 2. All four 2-bit codes: 0 -> -1, 1 -> 0, 2 -> +1, 3 -> +2
    for fill_byte, expected_q in ((0x00, -1), (0x55, 0), (0xAA, 1), (0xFF, 2)):
        blk = bytes([fill_byte] * 64) + struct.pack("<e", 0.5)
        got = SOURCES["TQ2_0"].read(blk)
        ref = _ref_dequant_tq2_0_block(blk)
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))
        assert np.all(got == np.float32(expected_q * 0.5))

    # 3. Single-position impulse test verifying exact strided layout (not byte-interleaved)
    for pos in (0, 1, 31, 32, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 255):
        trits = np.zeros(256, dtype=np.int8)
        trits[pos] = 1
        blk = _pack_tq2_0_trits(trits, 1.5)
        got = SOURCES["TQ2_0"].read(blk)
        ref = _ref_dequant_tq2_0_block(blk)
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))
        assert got[pos] == np.float32(1.5)
        assert np.count_nonzero(got) == 1

    # 4. Random multi-block bit-exact parity against scalar C reference
    rng = np.random.default_rng(307102)
    blocks = rng.integers(0, 256, size=(12, 66), dtype=np.uint8)
    scales = np.array(
        [0.0, -0.0, 1.0, -1.0, 0.03125, -0.125, 65504.0, -65504.0, float(np.float16(2**-24)), 3.5, -7.25, 0.0009765625],
        dtype="<f2",
    )
    blocks[:, 64:66] = scales.view(np.uint8).reshape(12, 2)
    got = SOURCES["TQ2_0"].read(blocks.tobytes())
    ref = np.concatenate([_ref_dequant_tq2_0_block(bytes(b)) for b in blocks])
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


# ---------------------------------------------------------------------------
# Q8_1 (ggml type 9)
# ---------------------------------------------------------------------------


def test_q8_1_zeros_extremes_ignores_s_and_multi_block() -> None:
    # 1. Full int8 range (-128..127) across 8 blocks with non-zero arbitrary `s` field
    rng = np.random.default_rng(307103)
    blocks = bytearray()
    scales = [0.0, -0.0, 0.03125, -0.25, 1.0, -2.5, float(np.float16(2**-24)), 64.0]
    for i, d_val in enumerate(scales):
        qs = np.arange(-128 + i * 32, -128 + (i + 1) * 32, dtype=np.int8)
        # Deliberately set `s` to an arbitrary non-zero float16 to verify `s` is never added to weights
        s_val = float(np.float16(123.5 - i * 17.25))
        blocks += struct.pack("<ee", float(np.float16(d_val)), s_val) + qs.tobytes()

    raw = bytes(blocks)
    got = SOURCES["Q8_1"].read(raw)
    ref = np.concatenate([_ref_dequant_q8_1_block(raw[i * 36 : (i + 1) * 36]) for i in range(len(scales))])
    assert got.dtype == np.float32 and got.shape == (len(scales) * 32,)
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))

    # 2. Direct q8_1(blocks) helper matches SOURCES["Q8_1"].read
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36)
    assert np.array_equal(q8_1(arr).reshape(-1).view(np.uint32), got.view(np.uint32))

    # 3. Random multi-block rows
    rand_blocks = rng.integers(0, 256, size=(16, 36), dtype=np.uint8)
    rand_scales = rng.uniform(-4.0, 4.0, size=16).astype("<f2")
    rand_blocks[:, 0:2] = rand_scales.view(np.uint8).reshape(16, 2)
    got_r = SOURCES["Q8_1"].read(rand_blocks.tobytes())
    ref_r = np.concatenate([_ref_dequant_q8_1_block(bytes(b)) for b in rand_blocks])
    assert np.array_equal(got_r.view(np.uint32), ref_r.view(np.uint32))


# ---------------------------------------------------------------------------
# Q8_K (ggml type 15)
# ---------------------------------------------------------------------------


def test_q8_k_zeros_extremes_bsums_ignored_and_pack_roundtrip() -> None:
    # 1. Exact int8 range (-128..127) with various float32 scales and arbitrary bsums
    scales = [0.0, -0.0, 1.0, -1.0, 1e-6, 3.1415927, -42.5, float(np.float32(2**-149))]
    raw = bytearray()
    for i, d_val in enumerate(scales):
        qs = np.roll(np.arange(-128, 128, dtype=np.int8), i * 17)
        # Deliberately put arbitrary int16 values in bsums[16] to confirm dequantization depends only on d and qs
        bsums = np.arange(-1000 + i * 16, -1000 + (i + 1) * 16, dtype="<i2")
        raw += struct.pack("<f", d_val) + qs.tobytes() + bsums.tobytes()

    raw_bytes = bytes(raw)
    got = SOURCES["Q8_K"].read(raw_bytes)
    ref = np.concatenate([_ref_dequant_q8_k_block(raw_bytes[i * 292 : (i + 1) * 292]) for i in range(len(scales))])
    assert got.dtype == np.float32 and got.shape == (len(scales) * 256,)
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))

    # 2. Direct q8_k() and pack_q8_k() roundtrip consistency
    rng = np.random.default_rng(307104)
    w = rng.uniform(-2.0, 2.0, size=(3, 512)).astype(np.float32)
    packed = pack_q8_k(w)
    assert packed.shape == (6, 292)
    got_stream = SOURCES["Q8_K"].read(packed.tobytes()).reshape(3, 512)
    got_direct = q8_k(packed).reshape(3, 512)
    assert np.array_equal(got_stream.view(np.uint32), got_direct.view(np.uint32))
    assert np.max(np.abs(got_stream - w)) < 0.02


# ---------------------------------------------------------------------------
# Buffer types, chunking (> AT_ONCE), empty input, and error guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["TQ1_0", "TQ2_0", "Q8_1", "Q8_K"])
def test_buffer_variants_empty_and_truncated_input_guards(name: str) -> None:
    src = SOURCES[name]
    assert src.read(b"").shape == (0,)
    assert src.read(b"").dtype == np.float32

    rng = np.random.default_rng(307105 + (src.ggml or 0))
    raw = rng.integers(0, 200, size=3 * src.size, dtype=np.uint8).tobytes()
    base = src.read(raw)
    assert base.shape == (3 * src.values,)
    for buf in (bytearray(raw), memoryview(raw)):
        got = src.read(buf)
        assert np.array_equal(got.view(np.uint32), base.view(np.uint32))

    for bad_len in (1, src.size - 1, src.size + 1, 2 * src.size - 1):
        with pytest.raises(ValueError):
            src.read(bytes(bad_len))


def test_direct_shape_validation_for_superblock_decoders() -> None:
    for fn, bad_cols in ((tq1_0, 53), (tq2_0, 65), (q8_k, 291)):
        with pytest.raises(ValueError):
            fn(np.zeros((1, bad_cols), dtype=np.uint8))


def test_tq1_0_tq2_0_q8_k_chunked_batch_boundary_parity() -> None:
    """Verify reader() batching across AT_ONCE produces identical bits to single-block decoding."""
    n_blocks = AT_ONCE + 3
    for name, fn in (("TQ1_0", tq1_0), ("TQ2_0", tq2_0), ("Q8_K", q8_k)):
        size = SOURCES[name].size
        blocks = np.zeros((n_blocks, size), dtype=np.uint8)
        # Set distinct non-zero scale on first and last blocks to catch off-by-one chunking
        if name == "Q8_K":
            blocks[0, 0:4] = np.frombuffer(struct.pack("<f", 0.25), dtype=np.uint8)
            blocks[0, 4:260] = 3
            blocks[-1, 0:4] = np.frombuffer(struct.pack("<f", -0.5), dtype=np.uint8)
            blocks[-1, 4:260] = 7
        else:
            d_off = size - 2
            blocks[0, d_off : d_off + 2] = np.frombuffer(struct.pack("<e", 0.25), dtype=np.uint8)
            blocks[-1, d_off : d_off + 2] = np.frombuffer(struct.pack("<e", -0.5), dtype=np.uint8)
        got = SOURCES[name].read(blocks.tobytes()).reshape(n_blocks, 256)
        assert np.array_equal(got[0].view(np.uint32), fn(blocks[:1]).reshape(-1).view(np.uint32))
        assert np.array_equal(got[-1].view(np.uint32), fn(blocks[-1:]).reshape(-1).view(np.uint32))


# ---------------------------------------------------------------------------
# GGUF reader dispatch & end-to-end conversion pipeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "ggml_id", "in_dim"),
    [
        ("TQ1_0", 34, 256),
        ("TQ2_0", 35, 256),
        ("Q8_1", 9, 32),
        ("Q8_K", 15, 256),
    ],
)
def test_gguf_model_dispatch_and_alignment(name: str, ggml_id: int, in_dim: int) -> None:
    meta = {
        "general.architecture": "llama",
        "llama.block_count": 1,
        "llama.embedding_length": in_dim,
        "llama.feed_forward_length": in_dim * 2,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 4,
        "llama.context_length": 128,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
    }
    rows = 8
    header, _ = gguf_model(meta, {"token_embd.weight": {"type": ggml_id, "shape": [rows, in_dim], "offset": 0}}, base=64)
    entry = header["model.embed_tokens.weight"]
    assert entry["dtype"] == name
    assert entry["shape"] == [rows, in_dim]
    expected_bytes = SOURCES[name].bytes(math.prod([rows, in_dim]))
    assert entry["data_offsets"] == [0, expected_bytes]

    # Misaligned row width must be refused cleanly
    bad_dim = in_dim // 2
    with pytest.raises(ValueError, match=f"multiple of {SOURCES[name].values}"):
        gguf_model(meta, {"token_embd.weight": {"type": ggml_id, "shape": [rows, bad_dim], "offset": 0}}, base=64)


@pytest.mark.parametrize("kind", ["TQ1_0", "TQ2_0", "Q8_1", "Q8_K"])
def test_end_to_end_gguf_conversion_pipeline(kind: str) -> None:
    """Build a synthetic GGUF with weight matrices stored as TQ1_0/TQ2_0/Q8_1/Q8_K and convert end-to-end."""
    import sys
    from pathlib import Path

    unit_dir = str(Path(__file__).resolve().parent / "unit")
    if unit_dir not in sys.path:
        sys.path.insert(0, unit_dir)

    from convert.sources import Safetensors
    from gguf_helpers import fed, gguf_file
    from made_up import hugging_face, synthetic_weights
    from test_convert import converted, safetensors_file
    from test_convert import reader as st_reader

    dim = 256
    hidden_dim = 256
    config, weights = synthetic_weights(dim=dim, hidden_dim=hidden_dim, n_heads=4, n_kv_heads=4, vocab_size=32)
    tensors, published = hugging_face(config, weights, True)

    src = SOURCES[kind]
    rng = np.random.default_rng(307110 + (src.ggml or 0))

    def make_blocks(values: np.ndarray) -> tuple[bytes, np.ndarray]:
        n_blocks = values.size // src.values
        if kind == "TQ1_0":
            trits = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_blocks, 256))
            raw = b"".join(_pack_tq1_0_trits(trits[i], 0.0625) for i in range(n_blocks))
        elif kind == "TQ2_0":
            trits = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_blocks, 256))
            raw = b"".join(_pack_tq2_0_trits(trits[i], 0.0625) for i in range(n_blocks))
        elif kind == "Q8_1":
            blks = bytearray()
            for _ in range(n_blocks):
                qs = rng.integers(-64, 64, size=32, dtype=np.int8)
                d_val = np.float16(0.015625)
                s_val = np.float16(float(d_val) * int(qs.sum()))
                blks += struct.pack("<ee", float(d_val), float(s_val)) + qs.tobytes()
            raw = bytes(blks)
        else:  # Q8_K
            raw = pack_q8_k(values.astype(np.float32)).tobytes()
        return raw, src.read(raw).reshape(values.shape)

    raw_gguf, expected_tensors = gguf_file(
        tensors,
        published,
        config["vocab_size"],
        matrices=(make_blocks, src.ggml),
    )
    conversion = fed(raw_gguf, "float32")
    expected_ckpt = converted(Safetensors(st_reader(safetensors_file(expected_tensors))), published, "float32")
    assert bytes(conversion.checkpoint) == expected_ckpt
