"""Unit tests for mmproj patch budget estimation and EXIF rotation/resize (T922.3.1)."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from engine.mmproj import (
    apply_exif_orientation,
    estimate_patch_budget,
    parse_jpeg_exif_orientation,
    resize_with_exif,
)


def _make_jpeg_with_exif_orientation(orientation: int, *, little_endian: bool = True) -> bytes:
    """Build a minimal valid JPEG containing an APP1 Exif Orientation tag."""
    bo = "<" if little_endian else ">"
    endian_marker = b"II" if little_endian else b"MM"
    # TIFF header (8 bytes) + IFD count (2 bytes) + 1 entry (12 bytes) + next IFD (4 bytes)
    tiff = (
        endian_marker
        + struct.pack(f"{bo}HI", 42, 8)
        + struct.pack(f"{bo}H", 1)
        + struct.pack(f"{bo}HHIHH", 0x0112, 3, 1, orientation, 0)
        + struct.pack(f"{bo}I", 0)
    )
    app1_payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload
    return b"\xff\xd8" + app1 + b"\xff\xd9"


def test_estimate_patch_budget_matches_grid_math() -> None:
    # 768x768 with patch_size=16, merge_size=2 -> grid 48x48, merged tokens 24*24 = 576
    b = estimate_patch_budget(768, 768)
    assert b["resized_width"] == 768
    assert b["resized_height"] == 768
    assert b["grid_h"] == 48
    assert b["grid_w"] == 48
    assert b["patches"] == 2304
    assert b["tokens"] == 576
    assert b["estimated_memory_mb"] > 0

    # High-res iPhone photo (4032x3024) scales down so max side <= 768
    iphone = estimate_patch_budget(4032, 3024, max_size=768)
    assert iphone["resized_width"] == 768
    assert iphone["resized_height"] == 576
    assert iphone["tokens"] == (768 // 32) * (576 // 32)

    with pytest.raises(ValueError):
        estimate_patch_budget(0, 100)


def test_parse_jpeg_exif_orientation_and_resize() -> None:
    for orient in range(1, 9):
        raw_le = _make_jpeg_with_exif_orientation(orient, little_endian=True)
        raw_be = _make_jpeg_with_exif_orientation(orient, little_endian=False)
        assert parse_jpeg_exif_orientation(raw_le) == orient
        assert parse_jpeg_exif_orientation(raw_be) == orient

    # Non-JPEG returns 1 safely
    assert parse_jpeg_exif_orientation(b"\x89PNG\r\n\x1a\n") == 1

    # Orientation 6 (90 deg CW): (2, 4, 3) -> (4, 2, 3)
    img = np.zeros((2, 4, 3), dtype=np.float32)
    img[0, 0] = [1.0, 0.0, 0.0]  # top-left pixel
    rot6 = apply_exif_orientation(img, 6)
    assert rot6.shape == (4, 2, 3)
    assert np.allclose(rot6[0, 1], [1.0, 0.0, 0.0])  # moved to top-right

    # High-res portrait photo with EXIF 6 downscales to max_side=256
    big = np.zeros((600, 1200, 3), dtype=np.float32)
    resized = resize_with_exif(big, orientation=6, max_side=256)
    assert resized.shape == (256, 128, 3)


def test_t1233_mobile_vision_limits_and_batch_budget() -> None:
    import pytest
    from engine.mmproj import mobile_vision_limits, plan_vision_batch_budget

    l4 = mobile_vision_limits(4)
    l8 = mobile_vision_limits(8)
    l16 = mobile_vision_limits(16)
    assert l4["max_side"] == 512 and l4["memory_ceiling_mb"] == 32.0
    assert l8["max_side"] == 640 and l8["memory_ceiling_mb"] == 64.0
    assert l16["max_side"] == 768 and l16["memory_ceiling_mb"] == 160.0
    with pytest.raises(ValueError, match="positive"):
        mobile_vision_limits(0)

    # Empty batch
    empty = plan_vision_batch_budget([], device_memory_gb=4)
    assert empty["fits"] is True and empty["total_tokens"] == 0 and empty["reason"] == "empty"

    # Too many images rejected cleanly
    over = plan_vision_batch_budget([(1024, 1024)] * 5, device_memory_gb=8, max_images=4)
    assert over["fits"] is False and "too_many_images" in over["reason"]

    # 4 high-res photos on 4GB mobile device auto-downscale to fit 32MB & 768 tokens
    plan4 = plan_vision_batch_budget([(4032, 3024)] * 4, device_memory_gb=4)
    assert plan4["fits"] is True
    assert plan4["downscaled"] is True
    assert plan4["effective_max_size"] < 512
    assert plan4["total_memory_mb"] <= 32.0
    assert plan4["total_tokens"] <= 768

    # 4 high-res photos on 8GB mobile device get higher budget than 4GB
    plan8 = plan_vision_batch_budget([(4032, 3024)] * 4, device_memory_gb=8)
    assert plan8["fits"] is True
    assert plan8["total_memory_mb"] <= 64.0
    assert plan8["effective_max_size"] >= plan4["effective_max_size"]

    # Desktop (16GB) fits 4 photos with even larger resolution
    plan16 = plan_vision_batch_budget([(4032, 3024)] * 4, device_memory_gb=16)
    assert plan16["fits"] is True
    assert plan16["total_memory_mb"] <= 160.0
    assert plan16["effective_max_size"] >= plan8["effective_max_size"]


def test_t1234_unsupported_model_vision_guard_and_guidance() -> None:
    import pytest
    from engine.mmproj import (
        generate_with_embeddings,
        generate_with_image,
        generate_with_video,
        validate_vision_capability,
    )

    class TextOnlyModel:
        pass

    class VisionModel:
        def forward_embeddings(self, embs, pos=0, need_logits=True):
            return None

    cap_text = validate_vision_capability(TextOnlyModel(), mmproj_bytes=b"abc")
    assert cap_text["supported"] is False
    assert cap_text["reason"] == "model_lacks_vision_embeddings"
    assert "text-only" in str(cap_text["guidance"])

    cap_missing = validate_vision_capability(VisionModel(), mmproj_bytes=b"")
    assert cap_missing["supported"] is False
    assert cap_missing["reason"] == "missing_mmproj"
    assert "mmproj" in str(cap_missing["guidance"])

    cap_proj = validate_vision_capability(VisionModel(), mmproj_bytes=b"abc", projector_type="unknown_proj")
    assert cap_proj["supported"] is False
    assert cap_proj["reason"] == "unsupported_projector_type"
    assert "qwen3vl_merger" in str(cap_proj["guidance"])

    cap_ok = validate_vision_capability(VisionModel(), mmproj_bytes=b"abc", projector_type="qwen3vl_merger")
    assert cap_ok == {"supported": True, "reason": "ok", "guidance": ""}

    # Entrypoints raise clear ValueError instead of crashing with AttributeError / struct.error
    with pytest.raises(ValueError, match="text-only"):
        list(generate_with_image(TextOnlyModel(), "hi", b"\x00" * 16, 2, 2, b"abc"))
    with pytest.raises(ValueError, match="mmproj"):
        list(generate_with_video(VisionModel(), "hi", [b"\x00" * 16], 2, 2, None))
    with pytest.raises(ValueError, match="text-only"):
        list(generate_with_embeddings(TextOnlyModel(), "hi", b"\x00" * 16, 1, 4))
