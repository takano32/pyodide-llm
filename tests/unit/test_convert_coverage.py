"""tests/unit/test_convert_coverage.py (T946.2.1):
Targeted unit tests for under-covered convert/ modules (mlx.py, sources.py).
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np
import pytest
from convert.mlx import (
    MlxSafetensorsReader,
    dequantize_mlx_affine,
    is_mlx_quantized,
    mlx_to_hf_name,
    mlx_to_safetensors_bytes,
    normalize_mlx_tensor,
    quantize_mlx_affine,
)
from convert.sources import BlobStreamSource, Safetensors, header_rotated


def _pack_st(tensors: dict[str, tuple[str, np.ndarray]]) -> bytes:
    header: dict[str, object] = {}
    body = bytearray()
    for name, (dtype_name, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype_name,
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(body)


class TestMlxConversion:
    @pytest.mark.parametrize("bits", [2, 4, 8])
    def test_quantize_and_dequantize_roundtrip(self, bits: int) -> None:
        rng = np.random.default_rng(42)
        mat = rng.uniform(-2.0, 2.0, size=(4, 64)).astype(np.float32)
        w_u32, scales, biases = quantize_mlx_affine(mat, group_size=64, bits=bits)
        deq = dequantize_mlx_affine(w_u32, scales, biases, group_size=64, bits=bits)
        assert deq.shape == mat.shape
        tol = 0.8 if bits == 2 else (0.2 if bits == 4 else 0.03)
        np.testing.assert_allclose(deq, mat, atol=tol)

    def test_invalid_bit_width_and_group_size_raise(self) -> None:
        mat = np.zeros((2, 64), dtype=np.float32)
        with pytest.raises(ValueError, match="bit width"):
            quantize_mlx_affine(mat, bits=3)
        with pytest.raises(ValueError, match="multiple of group_size"):
            quantize_mlx_affine(np.zeros((2, 48), dtype=np.float32), group_size=64, bits=4)
        with pytest.raises(ValueError, match="bit width"):
            dequantize_mlx_affine(np.zeros((2, 8), dtype=np.uint32), np.ones((2, 1)), np.zeros((2, 1)), bits=5)
        with pytest.raises(ValueError, match="multiple of group_size"):
            dequantize_mlx_affine(
                np.zeros((2, 6), dtype=np.uint32), np.ones((2, 1)), np.zeros((2, 1)), group_size=64, bits=4
            )

    def test_name_and_conv1d_normalization(self) -> None:
        assert mlx_to_hf_name("language_model.model.norm.weight") == "model.norm.weight"
        assert mlx_to_hf_name("model.norm.weight") == "model.norm.weight"

        conv = np.arange(12, dtype=np.float32).reshape(4, 3, 1)
        out = normalize_mlx_tensor("model.layers.0.conv1d.weight", conv)
        assert out.shape == (4, 1, 3)
        unchanged = normalize_mlx_tensor("model.layers.0.proj.weight", conv)
        assert unchanged.shape == (4, 3, 1)

    def test_mlx_safetensors_reader_and_export(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.uniform(-1.0, 1.0, size=(2, 64)).astype(np.float32)
        w_u32, scales, biases = quantize_mlx_affine(mat, group_size=64, bits=4)
        bf16_u16 = (scales.view(np.uint32) >> 16).astype(np.uint16)
        raw = _pack_st(
            {
                "language_model.model.layers.0.proj.weight": ("U32", w_u32),
                "language_model.model.layers.0.proj.scales": ("BF16", bf16_u16),
                "language_model.model.layers.0.proj.biases": ("F16", biases.astype(np.float16)),
                "language_model.model.norm.weight": ("F32", np.ones((64,), dtype=np.float32)),
            }
        )
        reader = MlxSafetensorsReader(raw, group_size=64, bits=4)
        assert "model.layers.0.proj.weight" in reader
        assert set(reader.keys()) == {"model.layers.0.proj.weight", "model.norm.weight"}
        assert len(list(reader)) == 2
        proj = reader.read("model.layers.0.proj.weight")
        assert proj.shape == (2, 64)
        np.testing.assert_allclose(proj, mat, atol=0.15)

        assert is_mlx_quantized({"quantization": {"bits": 4, "group_size": 64}}, reader.header)
        assert is_mlx_quantized(None, reader.header)
        assert not is_mlx_quantized(None, None)
        assert not is_mlx_quantized(None, {"model.norm.weight": {}})

        exported = mlx_to_safetensors_bytes(raw, group_size=64, bits=4)
        st = Safetensors(BlobStreamSource(exported).read)
        assert "model.layers.0.proj.weight" in st
        assert st.shape("model.layers.0.proj.weight") == (2, 64)


class TestSourcesEdgeCases:
    def test_blob_stream_from_bytesio_and_invalid_type(self) -> None:
        buf = io.BytesIO(b"abcdefghij")
        src = BlobStreamSource(buf, name="buf.bin", chunk_size=4)
        assert src.size == 10
        assert src.read(2, 4) == b"cdef"
        assert src.read(10, 4) == b""
        assert b"".join(c for _, c in src.iter_chunks()) == b"abcdefghij"

        with pytest.raises(TypeError):
            BlobStreamSource(12345)

    def test_invalid_rotated_metadata_raises(self) -> None:
        with pytest.raises(ValueError, match="rotated basis"):
            header_rotated({"__metadata__": {"rotated": "not-json"}})
