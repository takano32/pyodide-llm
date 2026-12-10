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
