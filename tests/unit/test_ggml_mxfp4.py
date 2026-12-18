"""T3097: Unit tests for GGML MXFP4 (type 39) block decoding in superblocks.py and repack diagnostics in gguf.py."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from conftest import synthetic_weights
from convert.gguf import REPACKED_GGML_TYPES, gguf_model, gguf_read
from convert.mxfp4 import (
    FP4_E2M1_LUT,
    MXFP4_BLOCK,
    MXFP4_BYTES,
    dequantize_mxfp4_interleaved,
    e8m0_to_float32,
    pack_mxfp4_interleaved,
)
from convert.readers import GGUF_TENSORS, SOURCES
from convert.superblocks import (
    AT_ONCE,
    MXFP4_BLOCK_BYTES,
    MXFP4_BLOCK_ELEMENTS,
    MXFP4_TYPE_ID,
    SUPERBLOCKS,
    WIDENED,
    mxfp4,
    read_mxfp4,
)
from gguf_helpers import gguf_file
from made_up import hugging_face


def test_mxfp4_constants_and_registry_invariants() -> None:
    assert MXFP4_TYPE_ID == 39
    assert MXFP4_BLOCK_ELEMENTS == MXFP4_BLOCK == 32
    assert MXFP4_BLOCK_BYTES == MXFP4_BYTES == 17
    assert GGUF_TENSORS[39] == "MXFP4"
    assert SOURCES["MXFP4"].ggml == 39
    assert SOURCES["MXFP4"].values == 32
    assert SOURCES["MXFP4"].size == 17
    # MXFP4 is a 32-element block type, not a 256-element superblock.
    assert "MXFP4" not in SUPERBLOCKS
    assert "MXFP4" not in WIDENED


def test_mxfp4_all_16_e2m1_nibble_codes_and_sign_bits() -> None:
    # Pack codes 0..15 into bytes 0..7 (low=even, high=odd) and repeat for 16..31.
    payload = np.array([(2 * i) | ((2 * i + 1) << 4) for i in range(8)] * 2, dtype=np.uint8)
    block = np.empty((1, 17), dtype=np.uint8)
    block[0, 0] = 0x7F  # E8M0 bias 127 => scale 2^0 = 1.0
    block[0, 1:] = payload

    got = mxfp4(block)
    assert got.shape == (1, 32)
    assert got.dtype == np.float32

    expected = np.array(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        * 2,
        dtype=np.float32,
    )
    np.testing.assert_array_equal(got[0], expected)
    # Verify +0.0 vs -0.0 sign bit preservation.
    assert np.signbit(got[0, 0]) == np.False_
    assert np.signbit(got[0, 8]) == np.True_
    np.testing.assert_array_equal(got[0, :16], FP4_E2M1_LUT)


def test_mxfp4_ue8m0_exponent_scaling_and_edge_values() -> None:
    exponents = np.arange(256, dtype=np.uint8)
    blocks = np.empty((256, 17), dtype=np.uint8)
    blocks[:, 0] = exponents
    # Alternating +1.0 (0x2) and -6.0 (0xF) in every nibble byte.
    blocks[:, 1:] = 0xF2

    got = mxfp4(blocks)
    assert got.shape == (256, 32)

    # 0x00 -> subnormal floor 2^-127
    assert got[0, 0] == np.float32(2.0**-127)
    assert got[0, 1] == np.float32(-6.0 * (2.0**-127))
    assert np.all(np.isfinite(got[0]))

    # 0x01 -> 2^-126
    assert got[1, 0] == np.float32(2.0**-126)
    assert got[1, 1] == np.float32(-6.0 * (2.0**-126))

    # 0x7F -> 2^0 = 1.0
    assert got[0x7F, 0] == np.float32(1.0)
    assert got[0x7F, 1] == np.float32(-6.0)

    # 0xFE -> 2^127 (finite scale; 1.0 * 2^127 is finite, -6.0 * 2^127 overflows float32 to -inf)
    assert got[0xFE, 0] == np.float32(2.0**127)
    assert np.isinf(got[0xFE, 1]) and got[0xFE, 1] < 0

    # 0xFF -> sentinel masked to 0.0 (no NaN)
    assert np.all(got[0xFF] == 0.0)
    assert np.all(np.isfinite(got[0xFF]))

    # Parity across all 256 exponents with convert.mxfp4.e8m0_to_float32
    expected_scales = e8m0_to_float32(exponents)
    np.testing.assert_array_equal(got[:, 0], expected_scales)


def test_mxfp4_multiblock_chunking_and_reader_parity() -> None:
    rng = np.random.default_rng(3097)
    # Span past AT_ONCE chunk boundary to exercise read_mxfp4 chunk loop.
    n_blocks = AT_ONCE + 3
    raw = rng.integers(0, 256, size=(n_blocks, 17), dtype=np.uint8)
    raw_bytes = raw.tobytes()

    via_superblocks = read_mxfp4(raw_bytes)
    via_mxfp4 = dequantize_mxfp4_interleaved(raw_bytes)
    via_source = SOURCES["MXFP4"].read(raw_bytes)

    assert via_superblocks.shape == (n_blocks * 32,)
    assert via_superblocks.dtype == np.float32
    np.testing.assert_array_equal(via_superblocks, via_mxfp4)
    np.testing.assert_array_equal(via_superblocks, via_source)

    # Empty buffer returns empty float32 array.
    empty = read_mxfp4(b"")
    assert empty.shape == (0,)
    assert empty.dtype == np.float32
    empty_2d = mxfp4(np.empty((0, 17), dtype=np.uint8))
    assert empty_2d.shape == (0, 32)
    assert empty_2d.dtype == np.float32


def test_mxfp4_roundtrip_pack_and_invalid_buffers() -> None:
    rng = np.random.default_rng(30971)
    weights = rng.standard_normal((4, 96)).astype(np.float32) * 0.5
    packed = pack_mxfp4_interleaved(weights)
    decoded = read_mxfp4(packed).reshape(4, 96)
    rel_err = float(np.linalg.norm(decoded - weights) / np.linalg.norm(weights))
    assert rel_err < 0.2

    for bad_len in (1, 16, 18, 33, 17 * 3 + 5):
        with pytest.raises(ValueError, match="not a multiple of block size 17"):
            read_mxfp4(bytes(bad_len))

    with pytest.raises(ValueError, match="uint8"):
        mxfp4(np.zeros((1, 17), dtype=np.float32))

    with pytest.raises(ValueError, match=r"\(n_blocks, 17\)"):
        mxfp4(np.zeros((1, 16), dtype=np.uint8))

    with pytest.raises(ValueError, match=r"\(n_blocks, 17\)"):
        mxfp4(np.zeros((17,), dtype=np.uint8))


@pytest.mark.parametrize(
    ("ggml_id", "expected_name"),
    [
        (31, "Q4_0_4_4"),
        (32, "Q4_0_4_8"),
        (33, "Q4_0_8_8"),
    ],
)
def test_gguf_repacked_type_diagnostics(ggml_id: int, expected_name: str) -> None:
    assert REPACKED_GGML_TYPES[ggml_id] == expected_name
    config, weights = synthetic_weights()
    tensors, published = hugging_face(config, weights, True)
    file, _ = gguf_file(tensors, published, config["vocab_size"])

    at = file.index(b"token_embd.weight") + len(b"token_embd.weight") + 4 + 16
    patched = bytearray(file)
    patched[at:at + 4] = struct.pack("<I", ggml_id)

    metadata, found, base = gguf_read(bytes(patched))
    with pytest.raises(ValueError, match=rf"ggml type {ggml_id} \({expected_name}\).*repacked ARM/AVX"):
        gguf_model(metadata, found, base)


def test_gguf_mxfp4_type_39_maps_cleanly() -> None:
    config, weights = synthetic_weights()
    tensors, published = hugging_face(config, weights, True)
    file, _ = gguf_file(tensors, published, config["vocab_size"])

    at = file.index(b"token_embd.weight") + len(b"token_embd.weight") + 4 + 16
    patched = bytearray(file)
    patched[at:at + 4] = struct.pack("<I", 39)

    metadata, found, base = gguf_read(bytes(patched))
    header, _ = gguf_model(metadata, found, base)
    emb = header["model.embed_tokens.weight"]
    assert emb["dtype"] == "MXFP4"
    start, end = emb["data_offsets"]
    n_elems = int(np.prod(emb["shape"]))
    assert end - start == (n_elems // 32) * 17
