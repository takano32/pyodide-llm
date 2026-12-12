"""tests/unit/test_checkpoint_manifest_t1153.py (T1153): Unit tests for SHA-256 chunked manifest
generation, corruption detection, and scripts/convert_hf.py --manifest / --verify-manifest CLI.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import convert_hf
import numpy as np
import pytest
from convert.manifest import DEFAULT_CHUNK_SIZE, build_manifest, verify_manifest, write_manifest


def test_build_and_verify_manifest_detects_single_corrupted_chunk(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.bin"
    tok = tmp_path / "model.tokenizer.bin"
    # 3 chunks of 1024 bytes + partial 4th chunk (256 bytes)
    ckpt.write_bytes(bytes(range(256)) * 13)
    tok.write_bytes(b"tokenizer-payload-bytes")

    mpath = tmp_path / "model.manifest.json"
    manifest = write_manifest([ckpt, tok], mpath, chunk_size=1024)
    assert manifest["schema_version"] == 1
    assert manifest["chunk_size"] == 1024
    assert len(manifest["files"]["model.bin"]["chunks"]) == 4

    ok_res = verify_manifest(mpath)
    assert ok_res["ok"] is True
    assert ok_res["checked_files"] == 2
    assert ok_res["checked_chunks"] == 5
    assert ok_res["corrupted_chunks"] == []
    assert ok_res["errors"] == []

    # Flip 1 byte in chunk index 2 (offset 2048..3072)
    raw = bytearray(ckpt.read_bytes())
    raw[2100] ^= 0xFF
    ckpt.write_bytes(bytes(raw))

    bad_res = verify_manifest(mpath)
    assert bad_res["ok"] is False
    assert len(bad_res["corrupted_chunks"]) == 1
    damaged = bad_res["corrupted_chunks"][0]
    assert damaged["file"] == "model.bin"
    assert damaged["index"] == 2
    assert damaged["offset"] == 2048
    assert damaged["length"] == 1024
    assert damaged["expected"] != damaged["actual"]


def test_verify_manifest_detects_missing_file_and_truncation(tmp_path: Path) -> None:
    f1 = tmp_path / "a.bin"
    f1.write_bytes(b"0123456789abcdef" * 4)
    mpath = tmp_path / "a.manifest.json"
    write_manifest([f1], mpath, chunk_size=32)

    # Truncate
    f1.write_bytes(b"0123456789")
    res_trunc = verify_manifest(mpath)
    assert res_trunc["ok"] is False
    assert any("size mismatch" in e for e in res_trunc["errors"])
    assert len(res_trunc["corrupted_chunks"]) == 2

    # Delete
    f1.unlink()
    res_missing = verify_manifest(mpath)
    assert res_missing["ok"] is False
    assert any("missing file: a.bin" in e for e in res_missing["errors"])


def test_manifest_invalid_chunk_size_raises(tmp_path: Path) -> None:
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        build_manifest([f], chunk_size=0)
    assert DEFAULT_CHUNK_SIZE == 8 * 1024 * 1024


def test_convert_hf_cli_verify_manifest_json_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "ckpt.bin"
    f.write_bytes(struct.pack("<7i", 32, 64, 1, 4, 4, 64, 128) + np.zeros(128, dtype=np.float32).tobytes())
    mpath = tmp_path / "ckpt.manifest.json"
    write_manifest([f], mpath, chunk_size=256)

    rc_ok = convert_hf.main(["--verify-manifest", str(mpath), "--json"])
    assert rc_ok == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok["ok"] is True

    # Corrupt 1 byte
    data = bytearray(f.read_bytes())
    data[-1] ^= 0x01
    f.write_bytes(bytes(data))

    rc_bad = convert_hf.main(["--verify-manifest", str(mpath), "--json"])
    assert rc_bad == 1
    payload_bad = json.loads(capsys.readouterr().out)
    assert payload_bad["ok"] is False
    assert len(payload_bad["corrupted_chunks"]) == 1
