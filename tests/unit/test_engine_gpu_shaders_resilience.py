"""Unit tests for T1628: engine.gpu_shaders strict typing, boundary guards, and malformed-input resilience."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from engine.gpu_shaders import (
    KV_Q8_0_BLOCK,
    MAX_WGSL_FILE_BYTES,
    MLX4_DEFAULT_GROUP,
    dequantize_kv_q8_0_cpu,
    dequantize_mlx4_cpu,
    load_static_wgsl_catalog,
    quantize_kv_q8_0_cpu,
    wgsl_catalog_digest,
)


def test_load_static_wgsl_catalog_normal_and_error_guards(tmp_path: Path) -> None:
    (tmp_path / "b_kernel.wgsl").write_text("@compute fn b() {}", encoding="utf-8")
    (tmp_path / "a_kernel.wgsl").write_text("@compute fn a() {}", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("not wgsl", encoding="utf-8")
    (tmp_path / "subdir.wgsl").mkdir()  # directory with .wgsl suffix must be skipped

    entries = load_static_wgsl_catalog(tmp_path)
    assert entries == [("a_kernel", "@compute fn a() {}"), ("b_kernel", "@compute fn b() {}")]
    assert wgsl_catalog_digest(entries) == wgsl_catalog_digest(entries)
    assert wgsl_catalog_digest(entries) != wgsl_catalog_digest(list(reversed(entries)))

    with pytest.raises(TypeError):
        load_static_wgsl_catalog(123)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        load_static_wgsl_catalog(tmp_path / "missing_dir")
    with pytest.raises(NotADirectoryError):
        load_static_wgsl_catalog(tmp_path / "a_kernel.wgsl")

    # Invalid UTF-8 WGSL file is rejected
    bad_utf8_dir = tmp_path / "bad_utf8"
    bad_utf8_dir.mkdir()
    (bad_utf8_dir / "corrupt.wgsl").write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ValueError, match="valid UTF-8"):
        load_static_wgsl_catalog(bad_utf8_dir)

    # Oversized WGSL file exceeds MAX_WGSL_FILE_BYTES
    huge_dir = tmp_path / "huge"
    huge_dir.mkdir()
    huge_file = huge_dir / "huge.wgsl"
    with huge_file.open("wb") as fh:
        fh.seek(MAX_WGSL_FILE_BYTES)
        fh.write(b"x")
    with pytest.raises(ValueError, match="MAX_WGSL_FILE_BYTES"):
        load_static_wgsl_catalog(huge_dir)


def test_wgsl_catalog_digest_guards_malformed_entries_and_nul_bytes() -> None:
    assert len(wgsl_catalog_digest([])) == 64

    for bad_seq in (None, "ab", b"ab", 42):
        with pytest.raises(TypeError):
            wgsl_catalog_digest(bad_seq)  # type: ignore[arg-type]

    for bad_entries in (
        [("only_one",)],
        [("", "fn f() {}")],
        [("   ", "fn f() {}")],
        [("k", 123)],
        [("bad\x00name", "fn f() {}")],
        [("good_name", "fn f() {\x00}")],
    ):
        with pytest.raises(ValueError):
            wgsl_catalog_digest(bad_entries)  # type: ignore[arg-type]


def test_kv_q8_0_roundtrip_empty_zeros_and_boundary_guards() -> None:
    # Empty input returns empty arrays cleanly
    q_empty, s_empty = quantize_kv_q8_0_cpu(np.empty((0,), dtype=np.float32))
    assert q_empty.shape == (0,) and q_empty.dtype == np.int8
    assert s_empty.shape == (0,) and s_empty.dtype == np.float16
    assert dequantize_kv_q8_0_cpu(q_empty, s_empty).shape == (0,)

    # All-zeros block quantizes cleanly without warnings
    zeros = np.zeros((KV_Q8_0_BLOCK,), dtype=np.float32)
    q_z, s_z = quantize_kv_q8_0_cpu(zeros)
    np.testing.assert_array_equal(dequantize_kv_q8_0_cpu(q_z, s_z), zeros)

    # Normal roundtrip parity
    rng = np.random.default_rng(1628)
    vals = rng.normal(0.0, 2.0, size=(2 * KV_Q8_0_BLOCK,)).astype(np.float32)
    q, sc = quantize_kv_q8_0_cpu(vals)
    reconstructed = dequantize_kv_q8_0_cpu(q, sc)
    np.testing.assert_allclose(reconstructed, vals, atol=0.1)

    # Invalid block_size, length mismatch, non-finite inputs, float16 scale overflow
    for bad_bs in (0, -32, True, "32"):
        with pytest.raises(ValueError, match="block_size"):
            quantize_kv_q8_0_cpu(vals, block_size=bad_bs)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="block_size"):
            dequantize_kv_q8_0_cpu(q, sc, block_size=bad_bs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="multiple of"):
        quantize_kv_q8_0_cpu(np.zeros((KV_Q8_0_BLOCK + 1,), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        quantize_kv_q8_0_cpu(np.full((KV_Q8_0_BLOCK,), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        quantize_kv_q8_0_cpu(np.full((KV_Q8_0_BLOCK,), np.inf, dtype=np.float32))
    with pytest.raises(ValueError, match="overflowed float16"):
        quantize_kv_q8_0_cpu(np.full((KV_Q8_0_BLOCK,), 1e8, dtype=np.float32))

    # Dequantize malformed q / scales
    with pytest.raises(ValueError, match="within"):
        dequantize_kv_q8_0_cpu(np.full((KV_Q8_0_BLOCK,), 200, dtype=np.int32), np.ones((1,), dtype=np.float16))
    with pytest.raises(ValueError, match="scales length"):
        dequantize_kv_q8_0_cpu(q, np.ones((1,), dtype=np.float16))
    with pytest.raises(ValueError, match="non-finite"):
        dequantize_kv_q8_0_cpu(q, np.array([1.0, np.nan], dtype=np.float32))


def test_mlx4_dequantize_normal_empty_and_boundary_guards() -> None:
    assert dequantize_mlx4_cpu(
        np.empty((0,), dtype=np.uint8),
        np.empty((0,), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
    ).shape == (0,)

    # 32 packed bytes = 64 nibbles = 1 group of MLX4_DEFAULT_GROUP
    packed = np.full((MLX4_DEFAULT_GROUP // 2,), 0x21, dtype=np.uint8)  # lo=1, hi=2
    out = dequantize_mlx4_cpu(packed, np.array([2.0], dtype=np.float32), np.array([0.5], dtype=np.float32))
    assert out.shape == (MLX4_DEFAULT_GROUP,)
    assert out[0] == pytest.approx(2.5)
    assert out[1] == pytest.approx(4.5)

    for bad_gs in (0, -4, 3, True):
        with pytest.raises(ValueError, match="group_size"):
            dequantize_mlx4_cpu(packed, [1.0], [0.0], group_size=bad_gs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="multiple of group_size"):
        dequantize_mlx4_cpu(np.zeros((1,), dtype=np.uint8), [1.0], [0.0], group_size=MLX4_DEFAULT_GROUP)
    with pytest.raises(ValueError, match="within"):
        dequantize_mlx4_cpu(np.full((32,), 300, dtype=np.int32), [1.0], [0.0])
    with pytest.raises(ValueError, match="match group count"):
        dequantize_mlx4_cpu(packed, [1.0, 2.0], [0.0])
    with pytest.raises(ValueError, match="finite"):
        dequantize_mlx4_cpu(packed, [np.nan], [0.0])
    with pytest.raises(ValueError, match="overflowed"):
        dequantize_mlx4_cpu(packed, [np.float32(3e38)], [np.float32(0.0)])

    for bad_input in (None, "raw", True):
        with pytest.raises(ValueError):
            quantize_kv_q8_0_cpu(bad_input)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dequantize_mlx4_cpu(bad_input, [1.0], [0.0])  # type: ignore[arg-type]
