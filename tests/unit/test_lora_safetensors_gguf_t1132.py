"""T1132: Safetensors & GGUF LoRA rank mismatch, alpha scaling, and merge precision tests."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.lora import (
    LoraError,
    merge_gguf_lora_weights,
    merge_lora_weight,
    merge_lora_weights,
    parse_adapter_config,
    read_gguf_lora_tensors,
)


def _build_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, object] = {}
    body = bytearray()
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4")
        start = len(body)
        raw = a.tobytes()
        body.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [start, start + len(raw)],
        }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_gguf_lora(
    tensors: dict[str, tuple[np.ndarray, int]],
    metadata: dict[str, tuple[int, object]],
    *,
    alignment: int = 32,
) -> bytes:
    """Build a minimal GGUF v3 binary with typed metadata and F32/F16/BF16 tensors."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    # Metadata value types: 6=FLOAT32, 8=STRING, 4=UINT32
    for key, (vtype, val) in metadata.items():
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:
            buf.extend(_pack_gguf_str(str(val)))
        elif vtype == 6:
            buf.extend(struct.pack("<f", float(val)))
        elif vtype == 4:
            buf.extend(struct.pack("<I", int(val)))
        else:
            raise ValueError(f"Unsupported test meta type {vtype}")

    data = bytearray()
    for name, (arr, ggml_type) in tensors.items():
        # Align each tensor payload to alignment
        pad = (-len(data)) % alignment
        data.extend(b"\x00" * pad)
        offset = len(data)

        if ggml_type == 0:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif ggml_type == 1:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif ggml_type == 30:
            u32 = np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)
            raw = (u32 >> np.uint32(16)).astype("<u2").tobytes()
        else:
            raise ValueError(f"Unsupported test ggml_type {ggml_type}")
        data.extend(raw)

        # GGUF stores dims reversed (ne[0]=cols, ne[1]=rows)
        dims = list(reversed(arr.shape))
        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", ggml_type, offset))

    hdr_pad = (-len(buf)) % alignment
    buf.extend(b"\x00" * hdr_pad)
    buf.extend(data)
    return bytes(buf)


def test_safetensors_vs_gguf_lora_merge_exact_parity_and_fp64_precision() -> None:
    rng = np.random.default_rng(1132)
    base_w = rng.normal(0.0, 0.4, size=(32, 64)).astype(np.float32)
    rank = 8
    alpha = 24.0
    lora_a = rng.normal(0.0, 0.1, size=(rank, 64)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.1, size=(32, rank)).astype(np.float32)

    st_bytes = _build_safetensors(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": lora_a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": lora_b,
        }
    )
    cfg = parse_adapter_config(
        {"r": rank, "lora_alpha": alpha, "target_modules": ["q_proj"], "use_rslora": False}
    )
    merged_st = merge_lora_weights(
        {"layers.0.self_attn.q_proj.weight": base_w},
        st_bytes,
        cfg,
    )["layers.0.self_attn.q_proj.weight"]

    gguf_bytes = _build_gguf_lora(
        {
            "blk.0.attn_q.weight.lora_a": (lora_a, 0),
            "blk.0.attn_q.weight.lora_b": (lora_b, 0),
        },
        {
            "general.type": (8, "adapter"),
            "adapter.type": (8, "lora"),
            "adapter.lora.alpha": (6, alpha),
        },
    )
    merged_gguf = merge_gguf_lora_weights(
        {"blk.0.attn_q.weight": base_w},
        gguf_bytes,
        expected_r=rank,
    )["blk.0.attn_q.weight"]

    ref = (
        base_w.astype(np.float64)
        + (alpha / float(rank)) * (lora_b.astype(np.float64) @ lora_a.astype(np.float64))
    ).astype(np.float32)

    # Bit-exact parity between Safetensors, GGUF F32, and FP64 reference
    np.testing.assert_array_equal(merged_st, merged_gguf)
    np.testing.assert_array_equal(merged_st, ref)


def test_rslora_and_gguf_scale_factor_and_f16_bf16_dtypes() -> None:
    rng = np.random.default_rng(77)
    base_w = rng.normal(0.0, 0.25, size=(16, 32)).astype(np.float32)
    rank = 16
    alpha = 32.0
    lora_a = rng.normal(0.0, 0.05, size=(rank, 32)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.05, size=(16, rank)).astype(np.float32)

    # RS-LoRA uses alpha / sqrt(r) instead of alpha / r
    merged_rs = merge_lora_weight(base_w, lora_a, lora_b, r=rank, lora_alpha=alpha, use_rslora=True)
    ref_rs = (
        base_w.astype(np.float64)
        + (alpha / math.sqrt(rank)) * (lora_b.astype(np.float64) @ lora_a.astype(np.float64))
    ).astype(np.float32)
    np.testing.assert_allclose(merged_rs, ref_rs, atol=1e-6)

    # GGUF with F16 lora_a, BF16 lora_b, and scale=0.5
    gguf_mixed = _build_gguf_lora(
        {
            "blk.0.ffn_gate.weight.lora_a": (lora_a, 1),   # F16
            "blk.0.ffn_gate.weight.lora_b": (lora_b, 30),  # BF16
        },
        {
            "general.type": (8, "adapter"),
            "adapter.type": (8, "lora"),
            "adapter.lora.alpha": (6, alpha),
        },
    )
    merged_scaled = merge_gguf_lora_weights(
        {"blk.0.ffn_gate.weight": base_w},
        gguf_mixed,
        scale=0.5,
    )["blk.0.ffn_gate.weight"]

    ref_scaled = (
        base_w.astype(np.float64)
        + (0.5 * alpha / float(rank)) * (lora_b.astype(np.float64) @ lora_a.astype(np.float64))
    ).astype(np.float32)
    # F16/BF16 quantization introduces small rounding error (< 2e-3)
    np.testing.assert_allclose(merged_scaled, ref_scaled, atol=2e-3)


def test_rank_mismatch_and_invalid_gguf_and_nonfinite_errors() -> None:
    base_w = np.zeros((16, 32), dtype=np.float32)
    a_r4 = np.ones((4, 32), dtype=np.float32)
    b_r8 = np.ones((16, 8), dtype=np.float32)

    # Inner rank mismatch A(4, 32) vs B(16, 8)
    with pytest.raises(LoraError, match="inner rank mismatch"):
        merge_lora_weight(base_w, a_r4, b_r8, r=4, lora_alpha=8.0)

    # Non-finite rejection
    a_bad = np.ones((4, 32), dtype=np.float32)
    a_bad[0, 0] = np.nan
    b_r4 = np.ones((16, 4), dtype=np.float32)
    with pytest.raises(LoraError, match="Non-finite"):
        merge_lora_weight(base_w, a_bad, b_r4, r=4, lora_alpha=8.0)

    # GGUF rank mismatch between lora_a and lora_b
    gguf_mismatch = _build_gguf_lora(
        {
            "blk.0.attn_q.weight.lora_a": (a_r4, 0),
            "blk.0.attn_q.weight.lora_b": (b_r8, 0),
        },
        {"general.type": (8, "adapter"), "adapter.type": (8, "lora"), "adapter.lora.alpha": (6, 8.0)},
    )
    with pytest.raises(LoraError, match="rank mismatch"):
        merge_gguf_lora_weights({"blk.0.attn_q.weight": base_w}, gguf_mismatch)

    # GGUF expected_r mismatch
    gguf_r4 = _build_gguf_lora(
        {
            "blk.0.attn_q.weight.lora_a": (a_r4, 0),
            "blk.0.attn_q.weight.lora_b": (b_r4, 0),
        },
        {"general.type": (8, "adapter"), "adapter.type": (8, "lora"), "adapter.lora.alpha": (6, 8.0)},
    )
    with pytest.raises(LoraError, match="expected r=8, got 4"):
        merge_gguf_lora_weights({"blk.0.attn_q.weight": base_w}, gguf_r4, expected_r=8)

    # GGUF non-adapter file rejected
    gguf_not_adapter = _build_gguf_lora(
        {"blk.0.attn_q.weight.lora_a": (a_r4, 0), "blk.0.attn_q.weight.lora_b": (b_r4, 0)},
        {"general.type": (8, "model")},
    )
    with pytest.raises(LoraError, match="not an adapter"):
        read_gguf_lora_tensors(gguf_not_adapter)

    # GGUF missing alpha without override rejected
    gguf_no_alpha = _build_gguf_lora(
        {"blk.0.attn_q.weight.lora_a": (a_r4, 0), "blk.0.attn_q.weight.lora_b": (b_r4, 0)},
        {"general.type": (8, "adapter"), "adapter.type": (8, "lora")},
    )
    with pytest.raises(LoraError, match="missing adapter.lora.alpha"):
        merge_gguf_lora_weights({"blk.0.attn_q.weight": base_w}, gguf_no_alpha)
