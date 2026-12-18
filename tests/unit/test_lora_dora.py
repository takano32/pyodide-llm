"""Unit tests for LoRA/DoRA adapter merging, RS-LoRA scaling, key normalization, and error validation (T3110)."""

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
    lora_scaling,
    merge_dora_weight,
    merge_gguf_lora_weights,
    merge_lora_weight,
    merge_lora_weights,
    normalize_adapter_key,
    parse_adapter_config,
    read_gguf_adapter_tensors,
    read_lora_adapter_tensors,
)


def _encode_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, object] = {}
    body = bytearray()
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        start = len(body)
        raw = f32.tobytes()
        body.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(f32.shape),
            "data_offsets": [start, start + len(raw)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_gguf_adapter(
    tensors: dict[str, tuple[np.ndarray, int]],
    metadata: dict[str, tuple[int, object]],
    *,
    alignment: int = 32,
) -> bytes:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    for key, (vtype, val) in metadata.items():
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:
            buf.extend(_pack_gguf_str(str(val)))
        elif vtype == 6:
            buf.extend(struct.pack("<f", float(val)))
        else:
            raise ValueError(f"Unsupported test meta type {vtype}")

    data = bytearray()
    for name, (arr, ggml_type) in tensors.items():
        pad = (-len(data)) % alignment
        data.extend(b"\x00" * pad)
        offset = len(data)
        if ggml_type == 0:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif ggml_type == 1:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            raise ValueError(f"Unsupported test ggml_type {ggml_type}")
        data.extend(raw)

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


def test_lora_scaling_standard_and_rslora() -> None:
    assert lora_scaling(8, 16.0) == pytest.approx(2.0)
    assert lora_scaling(16, 32.0, use_rslora=True) == pytest.approx(32.0 / math.sqrt(16))

    with pytest.raises(LoraError, match="Invalid rank"):
        lora_scaling(0, 8.0)
    with pytest.raises(LoraError, match="Invalid rank"):
        lora_scaling(True, 8.0)
    with pytest.raises(LoraError, match="Invalid lora_alpha"):
        lora_scaling(4, float("nan"))
    with pytest.raises(LoraError, match="Invalid lora_alpha"):
        lora_scaling(4, -2.0)


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("base_model.model.layers.0.self_attn.q_proj.lora_A.weight", ("layers.0.self_attn.q_proj", "lora_a")),
        ("base_model.model.layers.0.self_attn.q_proj.lora_B.weight", ("layers.0.self_attn.q_proj", "lora_b")),
        ("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight", ("layers.0.self_attn.q_proj", "lora_a")),
        ("base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight", ("layers.0.self_attn.q_proj", "lora_b")),
        (
            "base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector",
            ("layers.0.self_attn.q_proj", "dora_magnitude"),
        ),
        (
            "base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector.default.weight",
            ("layers.0.self_attn.q_proj", "dora_magnitude"),
        ),
        ("layers.1.mlp.up_proj.lora_magnitude_vector.weight", ("layers.1.mlp.up_proj", "dora_magnitude")),
        ("blk.0.attn_q.weight.lora_a", ("blk.0.attn_q.weight", "lora_a")),
        ("blk.0.attn_q.weight.lora_b", ("blk.0.attn_q.weight", "lora_b")),
        ("blk.0.attn_q.weight.dora_scale", ("blk.0.attn_q.weight", "dora_magnitude")),
        ("layers.0.self_attn.q_proj.weight", ("", "")),
    ],
)
def test_normalize_adapter_key_variants(raw_name: str, expected: tuple[str, str]) -> None:
    assert normalize_adapter_key(raw_name) == expected


def test_lora_and_rslora_merge_numerical_accuracy() -> None:
    rng = np.random.default_rng(3110)
    base_w = rng.normal(0.0, 0.3, size=(16, 32)).astype(np.float32)
    rank = 8
    alpha = 20.0
    lora_a = rng.normal(0.0, 0.1, size=(rank, 32)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.1, size=(16, rank)).astype(np.float32)

    merged_lora = merge_lora_weight(base_w, lora_a, lora_b, r=rank, lora_alpha=alpha, use_rslora=False)
    ref_lora = (
        base_w.astype(np.float64)
        + (alpha / rank) * (lora_b.astype(np.float64) @ lora_a.astype(np.float64))
    ).astype(np.float32)
    np.testing.assert_array_equal(merged_lora, ref_lora)

    merged_rs = merge_lora_weight(base_w, lora_a, lora_b, r=rank, lora_alpha=alpha, use_rslora=True)
    ref_rs = (
        base_w.astype(np.float64)
        + (alpha / math.sqrt(rank)) * (lora_b.astype(np.float64) @ lora_a.astype(np.float64))
    ).astype(np.float32)
    np.testing.assert_array_equal(merged_rs, ref_rs)


def test_dora_merge_numerical_accuracy_and_identity() -> None:
    rng = np.random.default_rng(2026)
    base_w = rng.normal(0.0, 0.5, size=(12, 24)).astype(np.float32)
    rank = 4
    alpha = 12.0
    lora_a = rng.normal(0.0, 0.15, size=(rank, 24)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.15, size=(12, rank)).astype(np.float32)
    mag = np.linalg.norm(base_w, ord=2, axis=1).astype(np.float32) * 1.15

    merged = merge_dora_weight(
        base_w,
        lora_a,
        lora_b,
        mag,
        r=rank,
        lora_alpha=alpha,
        use_rslora=False,
    )
    combined = base_w.astype(np.float64) + (alpha / rank) * (
        lora_b.astype(np.float64) @ lora_a.astype(np.float64)
    )
    norms = np.linalg.norm(combined, ord=2, axis=1, keepdims=True)
    ref = (mag.astype(np.float64)[:, None] * (combined / norms)).astype(np.float32)
    np.testing.assert_array_equal(merged, ref)
    # Row-wise norms of merged weight must match magnitude vector closely
    np.testing.assert_allclose(np.linalg.norm(merged, ord=2, axis=1), mag, rtol=1e-6, atol=1e-6)

    # Identity property: zero lora_b and m == ||W||_2 returns W unchanged
    orig_mag = np.linalg.norm(base_w.astype(np.float64), ord=2, axis=1).astype(np.float32)
    zero_b = np.zeros_like(lora_b)
    identity = merge_dora_weight(base_w, lora_a, zero_b, orig_mag, r=rank, lora_alpha=alpha)
    np.testing.assert_allclose(identity, base_w, atol=1e-6)


def test_dora_fan_in_fan_out_and_rslora() -> None:
    rng = np.random.default_rng(99)
    # Transposed layout (in_features, out_features)
    base_w = rng.normal(0.0, 0.4, size=(20, 10)).astype(np.float32)
    rank = 4
    alpha = 16.0
    lora_a = rng.normal(0.0, 0.1, size=(rank, 20)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.1, size=(10, rank)).astype(np.float32)
    mag = np.full((10,), 2.5, dtype=np.float32)

    merged = merge_dora_weight(
        base_w,
        lora_a,
        lora_b,
        mag,
        r=rank,
        lora_alpha=alpha,
        fan_in_fan_out=True,
        use_rslora=True,
    )
    delta_t = (lora_b.astype(np.float64) @ lora_a.astype(np.float64)).T
    combined = base_w.astype(np.float64) + (alpha / math.sqrt(rank)) * delta_t
    col_norms = np.linalg.norm(combined, ord=2, axis=0, keepdims=True)
    ref = (mag.astype(np.float64)[None, :] * (combined / col_norms)).astype(np.float32)
    np.testing.assert_array_equal(merged, ref)


def test_dora_safetensors_and_named_adapter_merge() -> None:
    rng = np.random.default_rng(123)
    base_q = rng.normal(0.0, 0.25, size=(8, 16)).astype(np.float32)
    lora_a = rng.normal(0.0, 0.08, size=(2, 16)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.08, size=(8, 2)).astype(np.float32)
    mag = np.linspace(0.5, 1.5, num=8, dtype=np.float32)

    st_bytes = _encode_safetensors(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": lora_a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": lora_b,
            "base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector.default.weight": mag,
        }
    )
    cfg = parse_adapter_config(
        {
            "r": 2,
            "lora_alpha": 8,
            "target_modules": ["q_proj"],
            "use_dora": True,
            "use_rslora": True,
        }
    )
    assert cfg.use_dora is True

    pairs = read_lora_adapter_tensors(st_bytes)
    assert "layers.0.self_attn.q_proj" in pairs
    assert pairs["layers.0.self_attn.q_proj"].magnitude_vector is not None

    merged = merge_lora_weights({"layers.0.self_attn.q_proj.weight": base_q}, st_bytes, cfg)
    ref = merge_dora_weight(base_q, lora_a, lora_b, mag, r=2, lora_alpha=8.0, use_rslora=True)
    np.testing.assert_array_equal(merged["layers.0.self_attn.q_proj.weight"], ref)

    # use_dora=False rejects unexpected magnitude vector
    cfg_no_dora = parse_adapter_config({"r": 2, "lora_alpha": 8, "target_modules": ["q_proj"]})
    with pytest.raises(LoraError, match="use_dora=False"):
        merge_lora_weights({"layers.0.self_attn.q_proj.weight": base_q}, st_bytes, cfg_no_dora)

    # use_dora=True rejects missing magnitude vector
    st_lora_only = _encode_safetensors(
        {
            "layers.0.self_attn.q_proj.lora_A.weight": lora_a,
            "layers.0.self_attn.q_proj.lora_B.weight": lora_b,
        }
    )
    with pytest.raises(LoraError, match="lora_magnitude_vector is missing"):
        merge_lora_weights({"layers.0.self_attn.q_proj.weight": base_q}, st_lora_only, cfg)


def test_gguf_dora_merge_and_target_module_validation() -> None:
    rng = np.random.default_rng(42)
    base_w = rng.normal(0.0, 0.3, size=(8, 16)).astype(np.float32)
    lora_a = rng.normal(0.0, 0.1, size=(4, 16)).astype(np.float32)
    lora_b = rng.normal(0.0, 0.1, size=(8, 4)).astype(np.float32)
    mag = np.full((8,), 1.25, dtype=np.float32)

    gguf_bytes = _build_gguf_adapter(
        {
            "blk.0.attn_q.weight.lora_a": (lora_a, 0),
            "blk.0.attn_q.weight.lora_b": (lora_b, 0),
            "blk.0.attn_q.weight.dora_scale": (mag, 0),
        },
        {
            "general.type": (8, "adapter"),
            "adapter.type": (8, "dora"),
            "adapter.lora.alpha": (6, 16.0),
        },
    )
    pairs, alpha = read_gguf_adapter_tensors(gguf_bytes)
    assert alpha == pytest.approx(16.0)
    assert pairs["blk.0.attn_q.weight"].magnitude_vector is not None

    merged = merge_gguf_lora_weights(
        {"blk.0.attn_q.weight": base_w},
        gguf_bytes,
        expected_r=4,
        target_modules=["attn_q"],
    )
    ref = merge_dora_weight(base_w, lora_a, lora_b, mag, r=4, lora_alpha=16.0)
    np.testing.assert_array_equal(merged["blk.0.attn_q.weight"], ref)

    with pytest.raises(LoraError, match="target_modules"):
        merge_gguf_lora_weights(
            {"blk.0.attn_q.weight": base_w},
            gguf_bytes,
            target_modules=["attn_v"],
        )


def test_error_validation_ranks_shapes_duplicates_and_zero_norm() -> None:
    with pytest.raises(LoraError, match="use_dora must be a boolean"):
        parse_adapter_config({"r": 4, "lora_alpha": 8, "target_modules": ["q_proj"], "use_dora": "yes"})

    base_w = np.ones((4, 8), dtype=np.float32)
    lora_a = np.ones((2, 8), dtype=np.float32)
    lora_b = np.ones((4, 2), dtype=np.float32)

    # Wrong rank passed
    with pytest.raises(LoraError, match="rank mismatch"):
        merge_lora_weight(base_w, lora_a, lora_b, r=4, lora_alpha=8.0)

    # Wrong magnitude vector shape
    with pytest.raises(LoraError, match="magnitude_vector shape mismatch"):
        merge_dora_weight(base_w, lora_a, lora_b, np.ones((5,), dtype=np.float32), r=2, lora_alpha=8.0)

    # Non-1D magnitude vector
    with pytest.raises(LoraError, match="1D DoRA magnitude_vector"):
        merge_dora_weight(base_w, lora_a, lora_b, np.ones((4, 1), dtype=np.float32), r=2, lora_alpha=8.0)

    # Non-finite magnitude vector
    bad_mag = np.array([1.0, float("inf"), 1.0, 1.0], dtype=np.float32)
    with pytest.raises(LoraError, match="Non-finite"):
        merge_dora_weight(base_w, lora_a, lora_b, bad_mag, r=2, lora_alpha=8.0)

    # Zero row norm triggers explicit error instead of NaN
    zero_w = np.zeros((4, 8), dtype=np.float32)
    zero_b = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(LoraError, match="Zero norm"):
        merge_dora_weight(zero_w, lora_a, zero_b, np.ones((4,), dtype=np.float32), r=2, lora_alpha=8.0)

    # Duplicate normalized keys in safetensors rejected
    st_dup = _encode_safetensors(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": lora_a,
            "layers.0.q_proj.lora_A.weight": lora_a,
            "layers.0.q_proj.lora_B.weight": lora_b,
        }
    )
    with pytest.raises(LoraError, match="Duplicate normalized lora_A"):
        read_lora_adapter_tensors(st_dup)

    # Orphan magnitude vector rejected
    st_orphan = _encode_safetensors(
        {
            "layers.0.q_proj.lora_A.weight": lora_a,
            "layers.0.q_proj.lora_B.weight": lora_b,
            "layers.0.k_proj.lora_magnitude_vector": np.ones((4,), dtype=np.float32),
        }
    )
    with pytest.raises(LoraError, match="Orphan DoRA magnitude"):
        read_lora_adapter_tensors(st_orphan)
