"""T1541: Deterministic resilience, boundary, and corrupted-data unit tests for convert.mlx."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from convert.mlx import (
    MAX_SAFETENSORS_HEADER_BYTES,
    MlxSafetensorsReader,
    dequantize_mlx_affine,
    is_mlx_quantized,
    mlx_to_hf_name,
    mlx_to_safetensors_bytes,
    normalize_mlx_tensor,
    quantize_mlx_affine,
    resolve_mlx_quant_params,
)


def _pack_safetensors(header: dict[str, Any], payload: bytes = b"") -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


class TestQuantizeDequantizeResilience:
    @pytest.mark.parametrize(("bits", "group_size"), [(2, 32), (4, 64), (8, 32)])
    def test_roundtrip_all_supported_bit_widths_and_constant_groups(self, bits: int, group_size: int) -> None:
        rng = np.random.default_rng(1541 + bits)
        mat = rng.uniform(-1.0, 1.0, size=(3, group_size * 2)).astype(np.float32)
        mat[1, :group_size] = 0.0  # Constant zero group (span == 0)
        mat[2, group_size:] = 3.25  # Constant non-zero group (span == 0)

        w_u32, scales, biases = quantize_mlx_affine(mat, group_size=group_size, bits=bits)
        restored = dequantize_mlx_affine(w_u32, scales, biases, group_size=group_size, bits=bits)

        assert restored.dtype == np.float32
        assert restored.shape == mat.shape
        np.testing.assert_allclose(restored[1, :group_size], 0.0, atol=1e-6)
        np.testing.assert_allclose(restored[2, group_size:], 3.25, atol=1e-5)
        max_step = 2.0 / ((1 << bits) - 1)
        assert float(np.max(np.abs(restored - mat))) <= max_step + 1e-4

    @pytest.mark.parametrize("bad_bits", [0, 1, 3, 6, 16, -4, True, False])
    def test_rejects_invalid_bit_width(self, bad_bits: Any) -> None:
        mat = np.zeros((2, 64), dtype=np.float32)
        with pytest.raises(ValueError, match="Unsupported MLX bit width"):
            quantize_mlx_affine(mat, group_size=64, bits=bad_bits)
        w = np.zeros((2, 8), dtype=np.uint32)
        sb = np.ones((2, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="Unsupported MLX bit width"):
            dequantize_mlx_affine(w, sb, sb, group_size=64, bits=bad_bits)

    @pytest.mark.parametrize("bad_group", [0, -64, True, False])
    def test_rejects_non_positive_or_bool_group_size(self, bad_group: Any) -> None:
        mat = np.zeros((2, 64), dtype=np.float32)
        with pytest.raises(ValueError, match="group_size must be positive"):
            quantize_mlx_affine(mat, group_size=bad_group, bits=4)
        w = np.zeros((2, 8), dtype=np.uint32)
        sb = np.ones((2, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="group_size must be positive"):
            dequantize_mlx_affine(w, sb, sb, group_size=bad_group, bits=4)

    def test_rejects_empty_scalar_nonfinite_and_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="at least 1 dimension"):
            quantize_mlx_affine(np.array(1.0, dtype=np.float32), group_size=64, bits=4)
        with pytest.raises(ValueError, match="empty tensor"):
            quantize_mlx_affine(np.zeros((0, 64), dtype=np.float32), group_size=64, bits=4)
        with pytest.raises(ValueError, match="empty tensor"):
            quantize_mlx_affine(np.zeros((2, 0), dtype=np.float32), group_size=64, bits=4)
        with pytest.raises(ValueError, match="multiple of 8"):
            quantize_mlx_affine(np.zeros((2, 12), dtype=np.float32), group_size=12, bits=4)
        with pytest.raises(ValueError, match="multiple of group_size"):
            quantize_mlx_affine(np.zeros((2, 48), dtype=np.float32), group_size=64, bits=4)

        nan_mat = np.zeros((2, 64), dtype=np.float32)
        nan_mat[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            quantize_mlx_affine(nan_mat, group_size=64, bits=4)

        inf_mat = np.zeros((2, 64), dtype=np.float32)
        inf_mat[0, 0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            quantize_mlx_affine(inf_mat, group_size=64, bits=4)

        with pytest.raises(ValueError, match="at least 1 dimension"):
            dequantize_mlx_affine(np.array(0, dtype=np.uint32), np.array(1.0), np.array(0.0), group_size=8, bits=4)

        w = np.zeros((2, 8), dtype=np.uint32)
        good_sb = np.ones((2, 1), dtype=np.float32)
        bad_nan = np.array([[np.nan], [1.0]], dtype=np.float32)
        with pytest.raises(ValueError, match="scales must contain only finite"):
            dequantize_mlx_affine(w, bad_nan, good_sb, group_size=64, bits=4)
        with pytest.raises(ValueError, match="biases must contain only finite"):
            dequantize_mlx_affine(w, good_sb, bad_nan, group_size=64, bits=4)
        with pytest.raises(ValueError, match="scales shape"):
            dequantize_mlx_affine(w, np.ones((2, 2), dtype=np.float32), good_sb, group_size=64, bits=4)
        with pytest.raises(ValueError, match="biases shape"):
            dequantize_mlx_affine(w, good_sb, np.ones((2, 2), dtype=np.float32), group_size=64, bits=4)


class TestNameAndTensorNormalization:
    def test_mlx_to_hf_name_and_type_guard(self) -> None:
        assert mlx_to_hf_name("language_model.model.layers.0.weight") == "model.layers.0.weight"
        assert mlx_to_hf_name("model.embed_tokens.weight") == "model.embed_tokens.weight"
        assert mlx_to_hf_name("") == ""
        with pytest.raises(TypeError, match="expected str"):
            mlx_to_hf_name(123)  # type: ignore[arg-type]

    def test_normalize_mlx_tensor_conv1d_and_guards(self) -> None:
        conv = np.arange(12, dtype=np.float32).reshape(4, 3, 1)
        out = normalize_mlx_tensor("model.layers.0.conv1d.weight", conv)
        assert out.shape == (4, 1, 3)
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(out, conv.transpose(0, 2, 1))

        already_hf = np.arange(12, dtype=np.float32).reshape(4, 1, 3)
        assert normalize_mlx_tensor("model.layers.0.conv1d.weight", already_hf) is already_hf

        with pytest.raises(TypeError, match="expected str"):
            normalize_mlx_tensor(None, conv)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="expected numpy.ndarray"):
            normalize_mlx_tensor("conv1d.weight", [1, 2, 3])  # type: ignore[arg-type]


class TestMlxSafetensorsReaderCorruptedPayloads:
    def test_rejects_non_bytes_and_truncated_headers(self) -> None:
        with pytest.raises(TypeError, match="bytes-like"):
            MlxSafetensorsReader("not-bytes")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="fewer than 8"):
            MlxSafetensorsReader(b"")
        with pytest.raises(ValueError, match="fewer than 8"):
            MlxSafetensorsReader(b"\x01\x02\x03")
        with pytest.raises(ValueError, match="Invalid MLX safetensors header length"):
            MlxSafetensorsReader(struct.pack("<Q", 0))
        with pytest.raises(ValueError, match="Invalid MLX safetensors header length"):
            MlxSafetensorsReader(struct.pack("<Q", 999) + b"{}")
        with pytest.raises(ValueError, match="Invalid MLX safetensors header length"):
            MlxSafetensorsReader(struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}")

    def test_rejects_corrupted_utf8_json_and_schema(self) -> None:
        bad_utf8 = b"\xff\xfe\xfd"
        with pytest.raises(ValueError, match="Invalid MLX safetensors JSON header"):
            MlxSafetensorsReader(struct.pack("<Q", len(bad_utf8)) + bad_utf8)

        bad_json = b"{not valid json"
        with pytest.raises(ValueError, match="Invalid MLX safetensors JSON header"):
            MlxSafetensorsReader(struct.pack("<Q", len(bad_json)) + bad_json)

        list_json = b"[]"
        with pytest.raises(ValueError, match="expected JSON object"):
            MlxSafetensorsReader(struct.pack("<Q", len(list_json)) + list_json)

        with pytest.raises(ValueError, match="expected object"):
            MlxSafetensorsReader(_pack_safetensors({"bad_entry": 123}))

    @pytest.mark.parametrize(
        ("entry", "payload", "match"),
        [
            ({"dtype": "F32", "shape": [2]}, b"\x00" * 8, "Missing required"),
            ({"dtype": "F32", "shape": [2], "data_offsets": [0]}, b"\x00" * 8, "data_offsets"),
            ({"dtype": "F32", "shape": [2], "data_offsets": [-1, 8]}, b"\x00" * 8, "Out-of-bounds"),
            ({"dtype": "F32", "shape": [2], "data_offsets": [8, 4]}, b"\x00" * 8, "Out-of-bounds"),
            ({"dtype": "F32", "shape": [2], "data_offsets": [0, 16]}, b"\x00" * 8, "Out-of-bounds"),
            ({"dtype": "I8", "shape": [2], "data_offsets": [0, 2]}, b"\x00" * 2, "Unsupported MLX safetensors dtype"),
            ({"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}, b"\x00" * 8, "shape dimension"),
            ({"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}, b"\x00" * 4, "shape dimension"),
            ({"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}, b"\x00" * 8, "byte length mismatch"),
        ],
    )
    def test_read_rejects_corrupted_tensor_metadata_and_offsets(
        self, entry: dict[str, Any], payload: bytes, match: str
    ) -> None:
        reader = MlxSafetensorsReader(_pack_safetensors({"t": entry}, payload))
        with pytest.raises(ValueError, match=match):
            reader.read("t")

    def test_reader_handles_missing_key_and_bf16_f16_i32_dtypes(self) -> None:
        f16 = np.array([1.5, -2.0], dtype=np.float16).tobytes()
        bf16_u16 = (np.array([3.0, -4.0], dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        i32 = np.array([1, 2], dtype=np.int32).tobytes()
        payload = f16 + bf16_u16 + i32
        header = {
            "__metadata__": {"format": "mlx"},
            "language_model.a": {"dtype": "F16", "shape": [2], "data_offsets": [0, len(f16)]},
            "b": {"dtype": "BF16", "shape": [2], "data_offsets": [len(f16), len(f16) + len(bf16_u16)]},
            "c": {"dtype": "I32", "shape": [2], "data_offsets": [len(f16) + len(bf16_u16), len(payload)]},
        }
        reader = MlxSafetensorsReader(_pack_safetensors(header, payload))
        assert reader.keys() == ["a", "b", "c"]
        assert "a" in reader
        assert 123 not in reader  # Non-str __contains__ returns False safely
        np.testing.assert_allclose(reader.read("a"), [1.5, -2.0])
        np.testing.assert_allclose(reader.read("b"), [3.0, -4.0])
        np.testing.assert_array_equal(reader.read("c"), np.array([1, 2], dtype=np.uint32))
        with pytest.raises(KeyError):
            reader.read("does_not_exist")


class TestConfigResolversAndBytesConversion:
    def test_resolve_mlx_quant_params_valid_and_invalid(self) -> None:
        assert resolve_mlx_quant_params(None) == (4, 64)
        assert resolve_mlx_quant_params({}) == (4, 64)
        assert resolve_mlx_quant_params({"quantization": {"bits": 8, "group_size": 32}}) == (8, 32)
        assert resolve_mlx_quant_params({"quantization_config": {"bits": 2, "group_size": 64}}) == (2, 64)

        with pytest.raises(TypeError, match="expected mapping or None"):
            resolve_mlx_quant_params("bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boolean"):
            resolve_mlx_quant_params({"quantization": {"bits": True, "group_size": 64}})
        with pytest.raises(ValueError, match="Unsupported MLX bit width"):
            resolve_mlx_quant_params({"quantization": {"bits": 3, "group_size": 64}})
        with pytest.raises(ValueError, match="Invalid MLX group_size"):
            resolve_mlx_quant_params({"quantization": {"bits": 4, "group_size": 12}})

    def test_is_mlx_quantized_handles_corrupted_inputs_safely(self) -> None:
        valid_header = {"layer.weight": {}, "layer.scales": {}, "layer.biases": {}}
        assert is_mlx_quantized(None, None) is False
        assert is_mlx_quantized(None, {}) is False
        assert is_mlx_quantized(None, valid_header) is True
        assert is_mlx_quantized({"quantization": {"bits": "bad"}}, valid_header) is False
        assert is_mlx_quantized({"quantization": {"bits": True}}, valid_header) is False
        assert is_mlx_quantized({"quantization": {"bits": 4, "group_size": 0}}, valid_header) is False
        assert is_mlx_quantized(None, {123: {}, "a.weight": {}}) is False  # type: ignore[dict-item]

    def test_mlx_to_safetensors_bytes_end_to_end(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.uniform(-0.5, 0.5, size=(2, 64)).astype(np.float32)
        w_u32, scales, biases = quantize_mlx_affine(mat, group_size=64, bits=4)
        w_bytes, s_bytes, b_bytes = w_u32.tobytes(), scales.tobytes(), biases.tobytes()
        payload = w_bytes + s_bytes + b_bytes
        raw = _pack_safetensors(
            {
                "language_model.proj.weight": {"dtype": "U32", "shape": list(w_u32.shape), "data_offsets": [0, len(w_bytes)]},
                "language_model.proj.scales": {
                    "dtype": "F32",
                    "shape": list(scales.shape),
                    "data_offsets": [len(w_bytes), len(w_bytes) + len(s_bytes)],
                },
                "language_model.proj.biases": {
                    "dtype": "F32",
                    "shape": list(biases.shape),
                    "data_offsets": [len(w_bytes) + len(s_bytes), len(payload)],
                },
            },
            payload,
        )
        out_bytes = mlx_to_safetensors_bytes(raw, group_size=64, bits=4)
        out_reader = MlxSafetensorsReader(out_bytes)
        assert out_reader.keys() == ["proj.weight"]
        restored = out_reader.read("proj.weight")
        assert restored.shape == (2, 64)
        assert restored.dtype == np.float32
        np.testing.assert_allclose(restored, mat, atol=0.1)
