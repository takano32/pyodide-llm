"""Unit tests for T3098: split-GGUF metadata parsing, filename validation, and multi-shard header merging."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.gguf_header import gguf_read
from convert.gguf_split import (
    MAX_GGUF_SPLIT_COUNT,
    SplitMetadata,
    expected_split_filenames,
    locate_tensor,
    merge_split_gguf_headers,
    parse_split_filename,
    parse_split_metadata,
    read_split_gguf_headers,
    validate_split_filenames,
)


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_gguf_header(
    *,
    version: int = 3,
    kv: list[tuple[str, int, bytes]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
) -> bytes:
    kv_entries = kv or []
    tensor_entries = tensors or []
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensor_entries), len(kv_entries))
    for key, kind, payload in kv_entries:
        buf += _pack_str(key) + struct.pack("<I", kind) + payload
    for name, dims, ggml_type, offset in tensor_entries:
        buf += _pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, offset)
    return bytes(buf)


def _split_kv(
    split_no: int,
    split_count: int,
    *,
    tensors_count: int | None = None,
    arch: str = "llama",
) -> list[tuple[str, int, bytes]]:
    kv = [
        ("general.architecture", 8, _pack_str(arch)),
        ("split.no", 2, struct.pack("<H", split_no)),
        ("split.count", 2, struct.pack("<H", split_count)),
    ]
    if tensors_count is not None:
        kv.append(("split.tensors.count", 5, struct.pack("<i", tensors_count)))
    return kv


def test_parse_split_filename_valid_and_non_split():
    assert parse_split_filename("model.gguf") is None
    assert parse_split_filename("model-Q4_K_M.gguf") is None
    assert parse_split_filename("model-part1of2.gguf") is None

    parsed = parse_split_filename("dir/Qwen3-30B-Q4_K_M-00002-of-00003.gguf")
    assert parsed is not None
    assert parsed.prefix == "dir/Qwen3-30B-Q4_K_M"
    assert parsed.shard_no == 2
    assert parsed.split_count == 3
    assert parsed.filename == "dir/Qwen3-30B-Q4_K_M-00002-of-00003.gguf"

    upper = parse_split_filename("model-00001-of-00002.GGUF")
    assert upper is not None
    assert upper.shard_no == 1
    assert upper.split_count == 2


def test_parse_split_filename_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="prefix is empty"):
        parse_split_filename("   -00001-of-00002.gguf")
    with pytest.raises(ValueError, match="shard count 0"):
        parse_split_filename("model-00001-of-00000.gguf")
    with pytest.raises(ValueError, match="shard count"):
        parse_split_filename(f"model-00001-of-{MAX_GGUF_SPLIT_COUNT + 1:05d}.gguf")
    with pytest.raises(ValueError, match="shard number 0"):
        parse_split_filename("model-00000-of-00002.gguf")
    with pytest.raises(ValueError, match="shard number 3"):
        parse_split_filename("model-00003-of-00002.gguf")
    with pytest.raises(ValueError, match="Invalid GGUF filename"):
        parse_split_filename("model-00001-of-00002.gguf\n")


def test_expected_and_validate_split_filenames():
    names = expected_split_filenames("m-00002-of-00003.gguf")
    assert names == [
        "m-00001-of-00003.gguf",
        "m-00002-of-00003.gguf",
        "m-00003-of-00003.gguf",
    ]
    assert validate_split_filenames(names) == names
    assert validate_split_filenames([names[2], names[0], names[1]], require_order=False) == names

    with pytest.raises(ValueError, match="does not match split GGUF pattern"):
        expected_split_filenames("single.gguf")
    with pytest.raises(ValueError, match="Missing split GGUF shard"):
        validate_split_filenames([names[0], names[2]])
    with pytest.raises(ValueError, match="Out-of-order"):
        validate_split_filenames([names[1], names[0], names[2]])
    with pytest.raises(ValueError, match="Mismatched split GGUF prefix"):
        validate_split_filenames(["a-00001-of-00002.gguf", "b-00002-of-00002.gguf"])
    with pytest.raises(ValueError, match="Mismatched split GGUF shard count"):
        validate_split_filenames(["a-00001-of-00002.gguf", "a-00002-of-00003.gguf"])
    with pytest.raises(ValueError, match="Duplicate split GGUF shard number"):
        validate_split_filenames(["a-00001-of-00002.gguf", "a-00001-of-00002.gguf"])


def test_parse_split_metadata_cases():
    assert parse_split_metadata({"general.architecture": "llama"}) is None
    assert parse_split_metadata({"split.no": 1, "split.count": 3, "split.tensors.count": 42}) == SplitMetadata(
        split_no=1,
        split_count=3,
        tensors_count=42,
    )
    assert parse_split_metadata({"split.no": 0, "split.count": 2}) == SplitMetadata(
        split_no=0,
        split_count=2,
        tensors_count=None,
    )

    with pytest.raises(ValueError, match="missing split.count"):
        parse_split_metadata({"split.no": 0})
    with pytest.raises(ValueError, match="missing split.no"):
        parse_split_metadata({"split.count": 2})
    with pytest.raises(ValueError, match="expected integer"):
        parse_split_metadata({"split.no": True, "split.count": 2})
    with pytest.raises(ValueError, match="split.count value 0"):
        parse_split_metadata({"split.no": 0, "split.count": 0})
    with pytest.raises(ValueError, match="split.no value 2"):
        parse_split_metadata({"split.no": 2, "split.count": 2})
    with pytest.raises(ValueError, match="split.tensors.count value -1"):
        parse_split_metadata({"split.no": 0, "split.count": 2, "split.tensors.count": -1})


def test_single_file_gguf_unchanged():
    raw = _build_gguf_header(
        kv=[("general.architecture", 8, _pack_str("llama"))],
        tensors=[("token_embd.weight", (32, 16), 0, 128)],
    )
    meta, tensors, base = gguf_read(raw)
    merged = read_split_gguf_headers([raw], filenames=["single.gguf"])
    assert merged.split_count == 1
    assert merged.tensors_count == 1
    assert merged.metadata == meta
    assert locate_tensor(merged, "token_embd.weight") == (0, 128)
    entry = merged.tensors["token_embd.weight"]
    assert entry.data_base == base
    assert entry.file_offset == base + 128
    assert entry.shape == tensors["token_embd.weight"]["shape"]
    assert entry.filename == "single.gguf"


def test_two_shard_merge_and_tensor_lookup():
    s0 = _build_gguf_header(
        kv=_split_kv(0, 2, tensors_count=3),
        tensors=[
            ("token_embd.weight", (32, 16), 0, 0),
            ("blk.0.attn_q.weight", (16, 16), 0, 2048),
        ],
    )
    s1 = _build_gguf_header(
        kv=_split_kv(1, 2, tensors_count=3),
        tensors=[("output.weight", (32, 16), 0, 64)],
    )
    names = ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf"]
    merged = read_split_gguf_headers([s0, s1], filenames=names)

    assert merged.split_count == 2
    assert merged.tensors_count == 3
    assert len(merged.shards) == 2
    assert locate_tensor(merged, "token_embd.weight") == (0, 0)
    assert locate_tensor(merged, "blk.0.attn_q.weight") == (0, 2048)
    assert locate_tensor(merged, "output.weight") == (1, 64)
    assert merged.tensors["output.weight"].filename == names[1]
    assert merged.tensors["output.weight"].file_offset == merged.shards[1].data_base + 64


def test_three_shard_out_of_order_handling():
    s0 = _build_gguf_header(kv=_split_kv(0, 3, tensors_count=3), tensors=[("t0", (8,), 0, 0)])
    s1 = _build_gguf_header(kv=_split_kv(1, 3, tensors_count=3), tensors=[("t1", (8,), 0, 32)])
    s2 = _build_gguf_header(kv=_split_kv(2, 3, tensors_count=3), tensors=[("t2", (8,), 0, 64)])
    names = [
        "m-00001-of-00003.gguf",
        "m-00002-of-00003.gguf",
        "m-00003-of-00003.gguf",
    ]

    with pytest.raises(ValueError, match="Out-of-order"):
        read_split_gguf_headers([s0, s2, s1], filenames=[names[0], names[2], names[1]])

    merged = read_split_gguf_headers([s0, s2, s1], filenames=[names[0], names[2], names[1]], require_order=False)
    assert merged.split_count == 3
    assert merged.tensors_count == 3
    assert locate_tensor(merged, "t0") == (0, 0)
    assert locate_tensor(merged, "t1") == (1, 32)
    assert locate_tensor(merged, "t2") == (2, 64)


def test_split_errors_missing_mismatched_and_duplicate_tensors():
    s0 = _build_gguf_header(kv=_split_kv(0, 3), tensors=[("t0", (8,), 0, 0)])
    s1_bad_count = _build_gguf_header(kv=_split_kv(1, 2), tensors=[("t1", (8,), 0, 0)])
    s2 = _build_gguf_header(kv=_split_kv(2, 3), tensors=[("t2", (8,), 0, 0)])

    # Missing shard
    with pytest.raises(ValueError, match="Missing split GGUF shard"):
        read_split_gguf_headers([s0, s2])

    # Mismatched split.count across shards
    with pytest.raises(ValueError, match="Mismatched split.count"):
        read_split_gguf_headers([s0, s1_bad_count, s2])

    # Metadata vs filename count mismatch
    s0_2 = _build_gguf_header(kv=_split_kv(0, 2), tensors=[("t0", (8,), 0, 0)])
    s1_2 = _build_gguf_header(kv=_split_kv(1, 2), tensors=[("t1", (8,), 0, 0)])
    with pytest.raises(ValueError, match="does not match filename count"):
        read_split_gguf_headers(
            [s0, s1_2],
            filenames=["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"],
        )

    # Metadata vs filename shard number mismatch
    with pytest.raises(ValueError, match="does not match filename shard number"):
        read_split_gguf_headers(
            [s1_2, s0_2],
            filenames=["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"],
        )

    # Duplicate tensor name across shards
    s1_dup = _build_gguf_header(kv=_split_kv(1, 2), tensors=[("t0", (8,), 0, 0)])
    with pytest.raises(ValueError, match="Duplicate tensor 't0' across split GGUF shards 0 and 1"):
        read_split_gguf_headers([s0_2, s1_dup])

    # split.tensors.count mismatch
    s0_tc = _build_gguf_header(kv=_split_kv(0, 2, tensors_count=5), tensors=[("t0", (8,), 0, 0)])
    s1_tc = _build_gguf_header(kv=_split_kv(1, 2, tensors_count=5), tensors=[("t1", (8,), 0, 0)])
    with pytest.raises(ValueError, match="split.tensors.count=5"):
        read_split_gguf_headers([s0_tc, s1_tc])

    # Empty input & header/filename length mismatch
    with pytest.raises(ValueError, match="empty"):
        merge_split_gguf_headers([])
    with pytest.raises(ValueError, match="Mismatched shard count"):
        read_split_gguf_headers([s0_2], filenames=["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"])
