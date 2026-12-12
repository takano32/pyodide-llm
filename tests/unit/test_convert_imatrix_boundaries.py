"""T1598: Boundary & corruption tests for GGUF-format, text-format, and legacy binary imatrix parsers."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.imatrix import (
    ImatrixData,
    ImatrixEntry,
    parse_imatrix_text,
    read_imatrix,
    read_imatrix_gguf,
    resolve_importance,
    write_imatrix,
)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_gguf_imatrix(
    tensors: list[tuple[str, int, list[int], bytes]],
    metadata: list[tuple[str, int, bytes]] | None = None,
    *,
    version: int = 3,
    alignment: int = 32,
    truncate_data_bytes: int = 0,
) -> bytes:
    """Build a minimal deterministic GGUF v2/v3 imatrix binary buffer."""
    meta = metadata or []
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", version, len(tensors), len(meta)))
    for key, val_type, val_bytes in meta:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", val_type))
        buf.extend(val_bytes)

    # Compute tensor data offsets aligned to `alignment`
    data_chunks = bytearray()
    for name, ggml_type, shape, payload in tensors:
        pad = (-len(data_chunks)) % alignment
        data_chunks.extend(b"\x00" * pad)
        offset = len(data_chunks)
        data_chunks.extend(payload)

        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(shape)))
        for dim in reversed(shape):
            buf.extend(struct.pack("<Q", dim))
        buf.extend(struct.pack("<IQ", ggml_type, offset))

    header_pad = (-len(buf)) % alignment
    buf.extend(b"\x00" * header_pad)
    if truncate_data_bytes > 0:
        buf.extend(data_chunks[:-truncate_data_bytes])
    else:
        buf.extend(data_chunks)
    return bytes(buf)


def _build_legacy_binary_entry(name_bytes: bytes, ncall: int, values: np.ndarray) -> bytes:
    vals = np.ascontiguousarray(values, dtype="<f4").reshape(-1)
    return (
        struct.pack("<i", len(name_bytes))
        + name_bytes
        + struct.pack("<ii", ncall, int(vals.size))
        + vals.tobytes()
    )


class TestGgufImatrixBoundaries:
    def test_valid_gguf_imatrix_in_sum2_and_counts_roundtrip(self, tmp_path: Path) -> None:
        sum2_q = np.array([4.0, 8.0, 12.0, 16.0], dtype="<f4")
        cnt_q = np.array([4.0], dtype="<f4")
        sum2_k = np.array([2.0, 6.0, 10.0, 14.0], dtype="<f4")
        cnt_k = np.array([2], dtype="<i4")

        raw = _build_gguf_imatrix(
            tensors=[
                ("blk.0.attn_q.weight.in_sum2", 0, [4], sum2_q.tobytes()),
                ("blk.0.attn_q.weight.counts", 0, [1], cnt_q.tobytes()),
                ("blk.0.attn_k.weight.in_sum2", 0, [4], sum2_k.tobytes()),
                ("blk.0.attn_k.weight.counts", 26, [1], cnt_k.tobytes()),
            ],
            metadata=[
                ("imatrix.dataset", 8, _pack_gguf_str("ja_code_calib.txt")),
                ("imatrix.chunk_count", 4, struct.pack("<I", 4)),
            ],
        )
        gguf_path = tmp_path / "calib.imatrix.gguf"
        gguf_path.write_bytes(raw)

        loaded = read_imatrix(gguf_path)
        assert len(loaded) == 2
        assert loaded.dataset_name == "ja_code_calib.txt"
        assert loaded.last_call == 4
        np.testing.assert_allclose(loaded.entries["blk.0.attn_q.weight"].mean_sq, [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(loaded.entries["blk.0.attn_k.weight"].mean_sq, [1.0, 3.0, 5.0, 7.0])

        # Cross-naming resolution works from HF and legacy names
        vec, matched = resolve_importance(loaded, "model.layers.0.self_attn.q_proj.weight", 4)
        assert matched is True
        np.testing.assert_allclose(vec, [1.0, 2.0, 3.0, 4.0])

    def test_valid_gguf_imatrix_direct_f32_tensors(self) -> None:
        raw = _build_gguf_imatrix(
            tensors=[("blk.1.ffn_down.weight", 0, [4], np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4").tobytes())],
            metadata=[("imatrix.chunk_count", 4, struct.pack("<I", 2))],
        )
        loaded = read_imatrix_gguf(raw)
        assert len(loaded) == 1
        assert loaded.entries["blk.1.ffn_down.weight"].ncall == 2
        np.testing.assert_allclose(loaded.entries["blk.1.ffn_down.weight"].mean_sq, [0.5, 1.0, 1.5, 2.0])

    def test_truncated_gguf_header_and_payload_rejected(self) -> None:
        with pytest.raises(ValueError, match="Truncated GGUF"):
            read_imatrix(b"GGUF\x03\x00\x00\x00")

        raw = _build_gguf_imatrix(
            tensors=[("blk.0.attn_q.weight.in_sum2", 0, [8], np.ones(8, dtype="<f4").tobytes())],
            truncate_data_bytes=4,
        )
        with pytest.raises(ValueError, match="Truncated GGUF"):
            read_imatrix(raw)

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf, -0.5])
    def test_gguf_non_finite_or_negative_importance_rejected(self, bad_val: float) -> None:
        vals = np.array([1.0, bad_val, 3.0, 4.0], dtype="<f4")
        raw = _build_gguf_imatrix(
            tensors=[("blk.0.attn_q.weight.in_sum2", 0, [4], vals.tobytes())],
        )
        with pytest.raises(ValueError, match="Invalid .imatrix values"):
            read_imatrix(raw)

    def test_gguf_unsupported_dtype_empty_and_bad_counts_rejected(self) -> None:
        # F16 (ggml_type=1) is unsupported for imatrix sum2
        raw_f16 = _build_gguf_imatrix(
            tensors=[("blk.0.attn_q.weight.in_sum2", 1, [4], np.ones(4, dtype="<f2").tobytes())],
        )
        with pytest.raises(ValueError, match="Unsupported GGUF"):
            read_imatrix(raw_f16)

        # 0 tensors
        raw_empty = _build_gguf_imatrix(tensors=[])
        with pytest.raises(ValueError, match="no importance tensors"):
            read_imatrix(raw_empty)

        # Negative counts
        raw_neg_cnt = _build_gguf_imatrix(
            tensors=[
                ("blk.0.attn_q.weight.in_sum2", 0, [4], np.ones(4, dtype="<f4").tobytes()),
                ("blk.0.attn_q.weight.counts", 0, [1], np.array([-3.0], dtype="<f4").tobytes()),
            ],
        )
        with pytest.raises(ValueError, match="Negative GGUF .imatrix count"):
            read_imatrix(raw_neg_cnt)


class TestTextImatrixBoundaries:
    def test_valid_space_and_colon_text_formats(self, tmp_path: Path) -> None:
        text_space = (
            "# dataset: wiki_ja_code.txt\n"
            "# last_call: 16\n"
            "\n"
            "blk.0.attn_q.weight 8 8.0 16.0 24.0 32.0\n"
            "model.layers.0.mlp.down_proj.weight 4 4.0 8.0 12.0 16.0\n"
        )
        txt_path = tmp_path / "calib.imatrix.txt"
        txt_path.write_text(text_space, encoding="utf-8")

        loaded = read_imatrix(txt_path)
        assert len(loaded) == 2
        assert loaded.dataset_name == "wiki_ja_code.txt"
        assert loaded.last_call == 16
        np.testing.assert_allclose(loaded.entries["blk.0.attn_q.weight"].mean_sq, [1.0, 2.0, 3.0, 4.0])

        text_colon = "blk.0.attn_k.weight: 1.5, 2.5, 3.5, 4.5\n"
        loaded_colon = read_imatrix(text_colon.encode("utf-8"))
        assert len(loaded_colon) == 1
        assert loaded_colon.entries["blk.0.attn_k.weight"].ncall == 1
        np.testing.assert_allclose(loaded_colon.entries["blk.0.attn_k.weight"].mean_sq, [1.5, 2.5, 3.5, 4.5])

    @pytest.mark.parametrize(
        "bad_text",
        [
            "",
            "   \n# only comments\n\n",
            "blk.0.attn_q.weight 4\n",  # missing values
            "blk.0.attn_q.weight: \n",  # colon with no values
            "blk.0.attn_q.weight -2 1.0 2.0\n",  # negative ncall
            "blk.0.attn_q.weight abc 1.0 2.0\n",  # non-int ncall
            "blk.0.attn_q.weight 2 1.0 not_a_float\n",
            "blk.0.attn_q.weight 2 1.0 NaN\n",
            "blk.0.attn_q.weight 2 1.0 Inf\n",
            "blk.0.attn_q.weight 2 1.0 -Inf\n",
            "blk.0.attn_q.weight 2 1.0 -0.01\n",
            "# last_call: -5\nblk.0.attn_q.weight 1 1.0\n",
            "blk.0.attn_q.weight 2 1.0 2.0\nblk.0.attn_q.weight 2 3.0 4.0\n",  # duplicate tensor
        ],
    )
    def test_malformed_text_imatrix_rejected(self, bad_text: str) -> None:
        with pytest.raises(ValueError):
            parse_imatrix_text(bad_text)


class TestLegacyBinaryImatrixBoundaries:
    @pytest.mark.parametrize(
        "bad_buf",
        [
            b"",
            b"\x01\x02",
            struct.pack("<i", -1),
            struct.pack("<i", 1_000_001),  # huge entry count
            struct.pack("<i", 1),  # truncated before name_len
            struct.pack("<ii", 1, 0),  # zero name_len
            struct.pack("<ii", 1, 50) + b"abc",  # truncated name
        ],
    )
    def test_truncated_or_invalid_header_rejected(self, bad_buf: bytes) -> None:
        with pytest.raises(ValueError):
            read_imatrix(bad_buf)

    def test_invalid_utf8_name_and_dataset_rejected(self) -> None:
        bad_name_buf = struct.pack("<i", 1) + _build_legacy_binary_entry(b"\xff\xfe", 2, np.ones(4, dtype="<f4"))
        with pytest.raises(ValueError, match="UTF-8"):
            read_imatrix(bad_name_buf)

        good_entry = _build_legacy_binary_entry(b"blk.0.attn_q.weight", 2, np.ones(4, dtype="<f4"))
        bad_ds_buf = struct.pack("<i", 1) + good_entry + struct.pack("<ii", 2, 2) + b"\xff\xfe"
        with pytest.raises(ValueError, match="UTF-8"):
            read_imatrix(bad_ds_buf)

    def test_duplicate_entries_and_non_finite_or_negative_values_rejected(self) -> None:
        entry = _build_legacy_binary_entry(b"blk.0.attn_q.weight", 2, np.ones(4, dtype="<f4"))
        dup_buf = struct.pack("<i", 2) + entry + entry
        with pytest.raises(ValueError, match="Duplicate"):
            read_imatrix(dup_buf)

        for bad_val in (np.nan, np.inf, -np.inf, -1.0):
            vals = np.array([1.0, bad_val, 2.0, 3.0], dtype="<f4")
            buf = struct.pack("<i", 1) + _build_legacy_binary_entry(b"blk.0.attn_q.weight", 2, vals)
            with pytest.raises(ValueError, match="Invalid .imatrix values"):
                read_imatrix(buf)

    def test_truncated_footer_rejected_and_valid_roundtrip_preserved(self, tmp_path: Path) -> None:
        entry = _build_legacy_binary_entry(b"blk.0.attn_q.weight", 2, np.ones(4, dtype="<f4"))
        trunc_footer = struct.pack("<i", 1) + entry + b"\x02\x00\x00"
        with pytest.raises(ValueError, match="footer"):
            read_imatrix(trunc_footer)

        # Valid write -> read roundtrip still works identically
        data = ImatrixData(
            entries={"blk.0.attn_q.weight": ImatrixEntry("blk.0.attn_q.weight", 4, np.array([4.0, 8.0], dtype=np.float32))},
            last_call=4,
            dataset_name="calib.txt",
        )
        p = tmp_path / "valid.imatrix"
        write_imatrix(p, data)
        loaded = read_imatrix(p)
        assert loaded.dataset_name == "calib.txt"
        assert loaded.last_call == 4
        np.testing.assert_allclose(loaded.entries["blk.0.attn_q.weight"].mean_sq, [1.0, 2.0])


def test_resolve_importance_safe_fallback_boundaries() -> None:
    data = ImatrixData(
        entries={"blk.0.attn_q.weight": ImatrixEntry("blk.0.attn_q.weight", 2, np.zeros(4, dtype=np.float32))}
    )
    # Missing layer, wrong channel length, and all-zero vector all fall back to uniform
    for name, dim in [("blk.99.attn_q.weight", 4), ("blk.0.attn_q.weight", 8), ("blk.0.attn_q.weight", 4)]:
        vec, matched = resolve_importance(data, name, dim, fallback_weight=2.0)
        assert matched is False
        np.testing.assert_allclose(vec, np.full(dim, 2.0, dtype=np.float32))
