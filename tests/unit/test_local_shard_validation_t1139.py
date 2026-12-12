"""T1139: LocalFolderSource shard-missing & model.safetensors.index.json mismatch detection tests."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.sources import BlobStreamSource, LocalFolderSource, validate_local_shards


def _make_st(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, object] = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [start, start + len(raw)]}
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(body)


def _blob(raw: bytes) -> BlobStreamSource:
    return BlobStreamSource(raw)


def test_detects_missing_numbered_shards_without_index_json() -> None:
    s1 = _make_st({"w0": np.ones((2, 2), dtype=np.float32)})
    s3 = _make_st({"w2": np.ones((2, 2), dtype=np.float32)})
    cfg = b'{"model_type":"llama"}'

    with pytest.raises(ValueError, match=r"model-00002-of-00003\.safetensors"):
        LocalFolderSource(
            {
                "my-model/config.json": _blob(cfg),
                "my-model/model-00001-of-00003.safetensors": _blob(s1),
                "my-model/model-00003-of-00003.safetensors": _blob(s3),
            }
        )


def test_detects_missing_shards_and_malformed_index_json() -> None:
    s1 = _make_st({"w0": np.ones((2, 2), dtype=np.float32)})
    cfg = b'{"model_type":"llama"}'

    # index.json references missing shard 2
    idx_missing = json.dumps(
        {
            "weight_map": {
                "w0": "model-00001-of-00002.safetensors",
                "w1": "model-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    with pytest.raises(ValueError, match=r"Missing safetensors shard.*model-00002-of-00002\.safetensors"):
        LocalFolderSource(
            {
                "dir/config.json": _blob(cfg),
                "dir/model.safetensors.index.json": _blob(idx_missing),
                "dir/model-00001-of-00002.safetensors": _blob(s1),
            }
        )

    # Corrupted JSON in index.json
    with pytest.raises(ValueError, match="Invalid model.safetensors.index.json"):
        validate_local_shards(["dir/model-00001-of-00001.safetensors"], b"{not-json")

    # Empty weight_map
    with pytest.raises(ValueError, match="weight_map"):
        validate_local_shards(["dir/model-00001-of-00001.safetensors"], b'{"weight_map":{}}')


def test_detects_tensor_mismatch_between_index_json_and_shard_headers() -> None:
    s1 = _make_st({"w0": np.ones((2, 2), dtype=np.float32)})
    s2 = _make_st({"w1": np.ones((2, 2), dtype=np.float32)})
    cfg = b'{"model_type":"llama"}'

    # Valid complete folder succeeds
    idx_ok = json.dumps(
        {
            "weight_map": {
                "w0": "model-00001-of-00002.safetensors",
                "w1": "model-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    src = LocalFolderSource(
        {
            "dir/config.json": _blob(cfg),
            "dir/model.safetensors.index.json": _blob(idx_ok),
            "dir/model-00001-of-00002.safetensors": _blob(s1),
            "dir/model-00002-of-00002.safetensors": _blob(s2),
        }
    )
    shards = src.open_safetensors()
    assert "w0" in shards and "w1" in shards

    # Mismatch: index.json claims w1 is in shard 1 (actually in shard 2)
    idx_bad = json.dumps(
        {
            "weight_map": {
                "w0": "model-00001-of-00002.safetensors",
                "w1": "model-00001-of-00002.safetensors",
                "w2": "model-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    src_bad = LocalFolderSource(
        {
            "dir/config.json": _blob(cfg),
            "dir/model.safetensors.index.json": _blob(idx_bad),
            "dir/model-00001-of-00002.safetensors": _blob(s1),
            "dir/model-00002-of-00002.safetensors": _blob(s2),
        }
    )
    with pytest.raises(ValueError, match="mismatch"):
        src_bad.open_safetensors()
