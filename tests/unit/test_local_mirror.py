"""tests/unit/test_local_mirror.py (T948.3.1, T948.3.2):
Unit tests for local .gguf / sharded HF folder streaming sources and HF mirror URL validation.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from convert.hf_mirror import (
    DEFAULT_HF_ENDPOINT,
    is_custom_mirror,
    resolve_hf_url,
    validate_hf_endpoint,
)
from convert.sources import BlobStreamSource, LocalFolderSource


def _make_safetensors_bytes(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, object] = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    header_bytes = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body)


class _FakeBrowserBlob:
    """Minimal browser File/Blob proxy exposing .size and .slice(start, end)."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.size = len(data)

    def slice(self, start: int, end: int) -> bytes:
        return self._data[start:end]


class TestLocalSources:
    def test_blob_stream_source_reads_and_chunks_gguf(self) -> None:
        gguf_bytes = b"GGUF" + bytes(range(256))
        src = BlobStreamSource(_FakeBrowserBlob(gguf_bytes), name="tiny.gguf", chunk_size=64)
        assert src.size == len(gguf_bytes)
        assert src.read(0, 4) == b"GGUF"
        chunks = list(src.iter_chunks())
        assert len(chunks) == 5
        rebuilt = b"".join(chunk for _, chunk in chunks)
        assert rebuilt == gguf_bytes

        folder = LocalFolderSource({"tiny.gguf": src})
        assert folder.mode == "gguf"
        assert folder.primary_files == ["tiny.gguf"]
        assert folder.total_bytes == len(gguf_bytes)

    def test_sharded_hf_folder_stream_conversion(self) -> None:
        w0 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        w1 = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        s0 = _make_safetensors_bytes({"layer0.weight": w0})
        s1 = _make_safetensors_bytes({"layer1.weight": w1})

        folder = LocalFolderSource(
            {
                "my-model/config.json": BlobStreamSource(b'{"model_type":"llama"}', name="config.json"),
                "my-model/tokenizer.json": BlobStreamSource(b"{}", name="tokenizer.json"),
                "my-model/model-00001-of-00002.safetensors": BlobStreamSource(_FakeBrowserBlob(s0)),
                "my-model/model-00002-of-00002.safetensors": BlobStreamSource(_FakeBrowserBlob(s1)),
            }
        )
        assert folder.mode == "hf_safetensors"
        assert len(folder.primary_files) == 2
        assert folder.config_file == "my-model/config.json"
        assert folder.tokenizer_file == "my-model/tokenizer.json"

        shards = folder.open_safetensors()
        assert "layer0.weight" in shards
        assert "layer1.weight" in shards
        np.testing.assert_allclose(shards.rows("layer0.weight", 0, 2), w0)
        np.testing.assert_allclose(shards.rows("layer1.weight", 0, 2), w1)

    def test_missing_config_or_model_files_raises(self) -> None:
        with pytest.raises(ValueError, match="config.json"):
            LocalFolderSource({"model.safetensors": BlobStreamSource(b"1234")})
        with pytest.raises(ValueError, match="No .gguf or .safetensors"):
            LocalFolderSource({"README.md": BlobStreamSource(b"hello")})


class TestHfMirror:
    def test_default_and_allowed_endpoints(self) -> None:
        assert validate_hf_endpoint(None) == DEFAULT_HF_ENDPOINT
        assert validate_hf_endpoint("   ") == DEFAULT_HF_ENDPOINT
        assert not is_custom_mirror(None)
        assert not is_custom_mirror("https://huggingface.co/")

        assert validate_hf_endpoint("https://hf-mirror.com/") == "https://hf-mirror.com"
        assert is_custom_mirror("https://hf-mirror.com")
        assert validate_hf_endpoint("http://localhost:8080/hf/") == "http://localhost:8080/hf"
        assert validate_hf_endpoint("http://127.0.0.1:9000") == "http://127.0.0.1:9000"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/plain,hello",
            "ftp://mirror.example.com",
            "http://evil.example.com",
            "https://user:pass@hf-mirror.com",
            "https://hf-mirror.com?token=secret",
            "https://hf-mirror.com#frag",
            "not-a-url",
        ],
    )
    def test_disallowed_schemes_and_urls_rejected(self, bad_url: str) -> None:
        with pytest.raises(ValueError):
            validate_hf_endpoint(bad_url)

    def test_resolve_hf_url_and_traversal_rejection(self) -> None:
        url = resolve_hf_url(
            "Qwen/Qwen2.5-0.5B",
            "model.safetensors",
            revision="main",
            endpoint="https://hf-mirror.com/",
        )
        assert url == "https://hf-mirror.com/Qwen/Qwen2.5-0.5B/resolve/main/model.safetensors"

        with pytest.raises(ValueError):
            resolve_hf_url("../escape", "model.safetensors")
        with pytest.raises(ValueError):
            resolve_hf_url("org/model", "../../secret.bin")
