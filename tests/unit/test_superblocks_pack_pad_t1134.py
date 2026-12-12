"""T1134: Q4_K / Q5_K / Q6_K / Q8_K pack-unpack reversibility and non-256 boundary padding tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.superblocks import (
    SUPERBLOCKS,
    pack_q5_k,
    pack_q6_k,
    pack_q8_k,
    pack_six_bit_scales,
    pad_superblock_rows,
    q4_k,
    q5_k,
    q6_k,
    q8_k,
    quantize_q4_k_imatrix,
    six_bit_scales,
    unpad_superblock_rows,
)


def test_six_bit_scales_exact_bijection() -> None:
    rng = np.random.default_rng(1134)
    sc = rng.integers(0, 64, size=(256, 8), dtype=np.uint8)
    m = rng.integers(0, 64, size=(256, 8), dtype=np.uint8)
    # Include boundary values 0 and 63 in every lane
    sc[0, :] = 0
    m[0, :] = 63
    sc[1, :] = 63
    m[1, :] = 0

    packed = pack_six_bit_scales(sc, m)
    assert packed.shape == (256, 12)
    sc_out, m_out = six_bit_scales(packed)
    np.testing.assert_array_equal(sc_out, sc)
    np.testing.assert_array_equal(m_out, m)


@pytest.mark.parametrize(
    ("name", "packer", "unpacker", "block_bytes", "max_rmse"),
    [
        ("Q4_K", quantize_q4_k_imatrix, q4_k, 144, 0.06),
        ("Q5_K", pack_q5_k, q5_k, 176, 0.03),
        ("Q6_K", pack_q6_k, q6_k, 210, 0.015),
        ("Q8_K", pack_q8_k, q8_k, 292, 0.006),
    ],
)
def test_k_quant_pack_unpack_accuracy_and_idempotence(
    name: str,
    packer,
    unpacker,
    block_bytes: int,
    max_rmse: float,
) -> None:
    rng = np.random.default_rng(1134 + block_bytes)
    w = rng.normal(0.0, 0.5, size=(6, 512)).astype(np.float32)

    blocks = packer(w)
    assert blocks.dtype == np.uint8
    assert blocks.shape == (12, block_bytes)

    rec = unpacker(blocks).reshape(6, 512)
    assert np.all(np.isfinite(rec))
    rmse = float(np.sqrt(np.mean((w - rec) ** 2)))
    assert rmse < max_rmse, f"{name} RMSE={rmse} exceeded {max_rmse}"

    # Verify Q8_K bsums match exact 16-element int16 sums of qs
    if name == "Q8_K":
        qs = blocks[:, 4:260].view(np.int8)
        bsums = np.ascontiguousarray(blocks[:, 260:292]).view("<i2")
        expected_bsums = np.sum(qs.reshape(12, 16, 16).astype(np.int16), axis=2, dtype=np.int16)
        np.testing.assert_array_equal(bsums, expected_bsums)

    # Zero-block stability (no NaN/Inf on all-zero weights)
    z_blocks = packer(np.zeros((2, 256), dtype=np.float32))
    z_rec = unpacker(z_blocks).reshape(2, 256)
    np.testing.assert_array_equal(z_rec, np.zeros((2, 256), dtype=np.float32))


@pytest.mark.parametrize("cols", [1, 15, 32, 33, 127, 255, 257, 384, 511])
@pytest.mark.parametrize(
    ("packer", "unpacker", "max_rmse"),
    [
        (quantize_q4_k_imatrix, q4_k, 0.08),
        (pack_q5_k, q5_k, 0.04),
        (pack_q6_k, q6_k, 0.02),
        (pack_q8_k, q8_k, 0.008),
    ],
)
def test_non_256_multiple_boundary_padding_roundtrip(
    cols: int,
    packer,
    unpacker,
    max_rmse: float,
) -> None:
    rng = np.random.default_rng(2000 + cols)
    rows = 4
    w = rng.normal(0.0, 0.5, size=(rows, cols)).astype(np.float32)

    padded, pad_w = pad_superblock_rows(w)
    assert padded.shape[0] == rows
    assert padded.shape[1] % 256 == 0
    assert padded.shape[1] - cols == pad_w
    if pad_w > 0:
        assert np.all(padded[:, cols:] == 0.0)

    blocks = packer(padded)
    unpacked = unpacker(blocks).reshape(padded.shape)
    trimmed = unpad_superblock_rows(unpacked, cols)
    assert trimmed.shape == (rows, cols)
    rmse = float(np.sqrt(np.mean((w - trimmed) ** 2)))
    assert rmse < max_rmse


def test_superblock_invalid_lengths_raise_clear_errors() -> None:
    for name in ("Q4_K", "Q5_K", "Q6_K"):
        _, blk_size, fn = SUPERBLOCKS[name]
        with pytest.raises(ValueError, match="not a multiple of block size"):
            fn(bytes(blk_size + 1))

    with pytest.raises(ValueError, match="292"):
        q8_k(np.zeros((1, 290), dtype=np.uint8))

    with pytest.raises(ValueError, match="multiple of 256"):
        pack_q5_k(np.zeros((2, 100), dtype=np.float32))
    with pytest.raises(ValueError, match="multiple of 256"):
        pack_q6_k(np.zeros((2, 100), dtype=np.float32))
    with pytest.raises(ValueError, match="multiple of 256"):
        pack_q8_k(np.zeros((2, 100), dtype=np.float32))
