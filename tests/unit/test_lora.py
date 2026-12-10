"""Unit tests for src/python/convert/lora.py (T937.3.1, T937.3.2)."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from convert.lora import (
    LoraError,
    merge_lora_weight,
    merge_lora_weights,
    parse_adapter_config,
    quantize_merged_weight,
)


def _encode_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = f32.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def test_lora_merge_matches_fp32_reference_and_requantizes() -> None:
    rng = np.random.default_rng(7)
    base_q = rng.normal(0.0, 0.5, size=(8, 128)).astype(np.float32)
    base_k = rng.normal(0.0, 0.5, size=(8, 128)).astype(np.float32)
    lora_a = rng.normal(0.0, 0.2, size=(4, 128)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.2, size=(8, 4)).astype(np.float32)

    cfg = parse_adapter_config(
        json.dumps({"r": 4, "lora_alpha": 16, "target_modules": ["q_proj"]})
    )
    st_bytes = _encode_safetensors(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": lora_a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": lora_b,
        }
    )

    merged = merge_lora_weights(
        {
            "layers.0.self_attn.q_proj.weight": base_q,
            "layers.0.self_attn.k_proj.weight": base_k,
        },
        st_bytes,
        cfg,
    )

    expected_q = base_q + np.float32(16.0 / 4.0) * (lora_b @ lora_a)
    assert np.allclose(merged["layers.0.self_attn.q_proj.weight"], expected_q, atol=1e-6)
    assert np.array_equal(merged["layers.0.self_attn.k_proj.weight"], base_k)

    # Re-quantization pipeline check (int8, int6, ternary)
    for dt in ("int8", "int6", "ternary"):
        packed, scales = quantize_merged_weight(merged["layers.0.self_attn.q_proj.weight"], dtype=dt)
        assert packed.size > 0
        assert scales.size > 0


def test_lora_rejects_invalid_rank_shape_and_target_modules() -> None:
    with pytest.raises(LoraError, match="rank"):
        parse_adapter_config({"r": 0, "lora_alpha": 8, "target_modules": ["q_proj"]})

    with pytest.raises(LoraError, match="rank"):
        parse_adapter_config({"r": True, "lora_alpha": 8, "target_modules": ["q_proj"]})

    with pytest.raises(LoraError, match="target_modules"):
        parse_adapter_config({"r": 4, "lora_alpha": 8, "target_modules": []})

    base = np.zeros((8, 16), dtype=np.float32)
    bad_a = np.zeros((4, 12), dtype=np.float32)  # wrong in_dim (12 vs 16)
    bad_b = np.zeros((8, 4), dtype=np.float32)
    with pytest.raises(LoraError, match="Shape mismatch"):
        merge_lora_weight(base, bad_a, bad_b, r=4, lora_alpha=8.0)

    # Unlisted target module rejection
    cfg = parse_adapter_config({"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]})
    st_bytes = _encode_safetensors(
        {
            "layers.0.self_attn.v_proj.lora_A.weight": np.ones((2, 16), dtype=np.float32),
            "layers.0.self_attn.v_proj.lora_B.weight": np.ones((8, 2), dtype=np.float32),
        }
    )
    with pytest.raises(LoraError, match="target_modules"):
        merge_lora_weights({"layers.0.self_attn.v_proj.weight": base}, st_bytes, cfg)
