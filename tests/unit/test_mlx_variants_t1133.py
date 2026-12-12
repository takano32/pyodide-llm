"""T1133: MLX 4-bit / 8-bit / group_size variation tests and catalog routing verification."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.mlx import (
    MlxSafetensorsReader,
    dequantize_mlx_affine,
    is_mlx_quantized,
    mlx_to_safetensors_bytes,
    quantize_mlx_affine,
    resolve_mlx_quant_params,
)


def _pack_mlx_safetensors(
    tensors: dict[str, tuple[np.ndarray, str]],
) -> bytes:
    header: dict[str, dict] = {}
    body = bytearray()
    for name, (arr, dtype) in tensors.items():
        if dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype == "BF16":
            u32 = np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)
            raw = (u32 >> np.uint32(16)).astype("<u2").tobytes()
        elif dtype == "U32":
            raw = np.ascontiguousarray(arr, dtype="<u4").tobytes()
        else:
            raise ValueError(f"Unsupported test dtype {dtype}")
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [start, start + len(raw)]}
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(body)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("sb_dtype", ["F32", "F16", "BF16"])
def test_mlx_bits_and_group_size_roundtrip_and_safetensors_export(
    bits: int,
    group_size: int,
    sb_dtype: str,
) -> None:
    rng = np.random.default_rng(1133 + bits * 100 + group_size)
    mat = rng.uniform(-1.5, 1.5, size=(12, 256)).astype(np.float32)

    packed, scales, biases = quantize_mlx_affine(mat, group_size=group_size, bits=bits)
    assert packed.shape == (12, 256 // (32 // bits))
    assert scales.shape == (12, 256 // group_size)
    assert biases.shape == (12, 256 // group_size)

    rec = dequantize_mlx_affine(packed, scales, biases, group_size=group_size, bits=bits)
    max_step = float(np.max(scales)) * 0.51 + 1e-5
    max_err = float(np.max(np.abs(mat - rec)))
    assert max_err <= max_step
    if bits == 8:
        assert max_err < 0.02

    # Full safetensors roundtrip with language_model. prefix stripping and conv1d transpose
    conv_mlx = rng.normal(0.0, 0.2, size=(8, 4, 1)).astype(np.float32)
    raw = _pack_mlx_safetensors(
        {
            "language_model.model.layers.0.self_attn.q_proj.weight": (packed, "U32"),
            "language_model.model.layers.0.self_attn.q_proj.scales": (scales, sb_dtype),
            "language_model.model.layers.0.self_attn.q_proj.biases": (biases, sb_dtype),
            "language_model.model.layers.0.conv1d.weight": (conv_mlx, "F32"),
        }
    )

    plain_bytes = mlx_to_safetensors_bytes(raw, group_size=group_size, bits=bits)
    hlen = struct.unpack("<Q", plain_bytes[:8])[0]
    plain_hdr = json.loads(plain_bytes[8 : 8 + hlen].decode("utf-8"))
    assert "model.layers.0.self_attn.q_proj.weight" in plain_hdr
    assert "model.layers.0.self_attn.q_proj.scales" not in plain_hdr
    assert plain_hdr["model.layers.0.self_attn.q_proj.weight"]["shape"] == [12, 256]
    assert plain_hdr["model.layers.0.conv1d.weight"]["shape"] == [8, 1, 4]


def test_mlx_config_detection_and_quantization_config_support() -> None:
    hdr = {
        "model.layers.0.mlp.down_proj.weight": {"dtype": "U32", "shape": [8, 16], "data_offsets": [0, 512]},
        "model.layers.0.mlp.down_proj.scales": {"dtype": "F16", "shape": [8, 2], "data_offsets": [512, 544]},
        "model.layers.0.mlp.down_proj.biases": {"dtype": "F16", "shape": [8, 2], "data_offsets": [544, 576]},
    }
    cfg_q = {"quantization": {"bits": 8, "group_size": 128}}
    cfg_qc = {"quantization_config": {"bits": 4, "group_size": 32}}
    assert is_mlx_quantized(cfg_q, hdr) is True
    assert is_mlx_quantized(cfg_qc, hdr) is True
    assert resolve_mlx_quant_params(cfg_q) == (8, 128)
    assert resolve_mlx_quant_params(cfg_qc) == (4, 32)
    assert resolve_mlx_quant_params(None) == (4, 64)

    # Non-MLX header (no scales/biases)
    assert is_mlx_quantized(cfg_q, {"model.embed_tokens.weight": {"dtype": "F16"}}) is False


def test_mlx_validation_errors_and_catalog_routing() -> None:
    mat = np.ones((4, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="group_size must be positive"):
        quantize_mlx_affine(mat, group_size=0, bits=4)
    with pytest.raises(ValueError, match="Unsupported MLX bit width"):
        quantize_mlx_affine(mat, group_size=64, bits=3)
    with pytest.raises(ValueError, match="non-finite"):
        bad = mat.copy()
        bad[0, 0] = np.nan
        quantize_mlx_affine(bad, group_size=64, bits=4)

    packed, scales, biases = quantize_mlx_affine(mat, group_size=64, bits=4)
    with pytest.raises(ValueError, match="scales shape"):
        dequantize_mlx_affine(packed, scales, biases, group_size=32, bits=4)

    with pytest.raises(ValueError, match="Truncated MLX safetensors"):
        MlxSafetensorsReader(b"123")

    # Catalog & converter routing checks
    decide_tsx = (ROOT / "src" / "page" / "decide.tsx").read_text(encoding="utf-8")
    assert "mlx-community/" in decide_tsx
    conduct_py = (ROOT / "src" / "python" / "convert" / "conduct.py").read_text(encoding="utf-8")
    assert "resolve_mlx_quant_params" in conduct_py
