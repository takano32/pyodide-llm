"""tests/unit/test_engine_mmproj_budget_resilience.py (T1647): Resilience & boundary tests for engine.mmproj_budget."""

from __future__ import annotations

import numpy as np
import pytest
from engine.mmproj_budget import (
    MAX_EXIF_BYTES,
    MAX_IMAGE_DIM,
    apply_exif_orientation,
    classify_pdf_ingest_mode,
    estimate_patch_budget,
    mobile_vision_limits,
    parse_jpeg_exif_orientation,
    plan_ocr_tile_grid,
    plan_vision_batch_budget,
    resize_with_exif,
    resolve_vision_preset,
)


def test_estimate_patch_budget_valid_and_invalid_bounds() -> None:
    res = estimate_patch_budget(640, 480)
    assert res["resized_width"] > 0 and res["resized_height"] > 0
    assert res["tokens"] > 0 and res["estimated_memory_mb"] > 0

    for bad_kwargs in (
        {"width": 0, "height": 100},
        {"width": -10, "height": 100},
        {"width": True, "height": 100},
        {"width": MAX_IMAGE_DIM + 1, "height": 100},
        {"width": 100, "height": 0},
        {"width": 100, "height": 100, "patch_size": 0},
        {"width": 100, "height": 100, "merge_size": -1},
        {"width": 100, "height": 100, "max_size": 0},
        {"width": 100, "height": 100, "hidden_dim": 0},
        {"width": 100, "height": 100, "hidden_dim": True},
    ):
        with pytest.raises(ValueError):
            estimate_patch_budget(**bad_kwargs)  # type: ignore[arg-type]


def test_parse_jpeg_exif_orientation_corrupted_and_non_bytes() -> None:
    assert parse_jpeg_exif_orientation(b"") == 1
    assert parse_jpeg_exif_orientation(b"not-a-jpeg") == 1
    assert parse_jpeg_exif_orientation(b"\xff\xd8\xff\xd9") == 1  # SOI + EOI
    # Truncated APP1 segment length
    assert parse_jpeg_exif_orientation(b"\xff\xd8\xff\xe1\x00\xffExif\x00\x00II") == 1
    # Corrupt IFD offset < 8
    bad_ifd = b"\xff\xd8\xff\xe1\x00\x16Exif\x00\x00II\x2a\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    assert parse_jpeg_exif_orientation(bad_ifd) == 1
    # Corrupt huge IFD entry count does not hang
    huge_count = b"\xff\xd8\xff\xe1\x00\x18Exif\x00\x00II\x2a\x00\x08\x00\x00\x00\xff\xff\x00\x00\x00\x00"
    assert parse_jpeg_exif_orientation(huge_count) == 1

    for bad_input in (None, "jpeg", 123):
        with pytest.raises(TypeError, match="bytes-like"):
            parse_jpeg_exif_orientation(bad_input)  # type: ignore[arg-type]

    assert MAX_EXIF_BYTES > 0


def test_apply_exif_orientation_and_resize_with_exif_guards() -> None:
    img = np.zeros((10, 20, 3), dtype=np.float32)
    for ori in range(1, 9):
        out = apply_exif_orientation(img, ori)
        assert out.ndim == 3
        if ori in (5, 6, 7, 8):
            assert out.shape == (20, 10, 3)
        else:
            assert out.shape == (10, 20, 3)

    resized = resize_with_exif(img, orientation=6, max_side=10)
    assert resized.shape == (10, 5, 3)

    with pytest.raises(ValueError, match="3D"):
        apply_exif_orientation(np.zeros((10, 10), dtype=np.float32), 1)
    with pytest.raises(ValueError, match="positive"):
        apply_exif_orientation(np.zeros((0, 10, 3), dtype=np.float32), 1)
    with pytest.raises(ValueError, match="orientation"):
        apply_exif_orientation(img, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_side"):
        resize_with_exif(img, max_side=0)


def test_mobile_vision_limits_tiers_and_nan_inf_guards() -> None:
    assert mobile_vision_limits(None)["memory_ceiling_mb"] == 160.0
    assert mobile_vision_limits(4.0)["memory_ceiling_mb"] == 32.0
    assert mobile_vision_limits(8.0)["memory_ceiling_mb"] == 64.0
    assert mobile_vision_limits(16.0)["memory_ceiling_mb"] == 160.0

    for bad_mem in (0.0, -4.0, float("nan"), float("inf"), float("-inf"), True, "8"):
        with pytest.raises(ValueError, match="device_memory_gb"):
            mobile_vision_limits(bad_mem)  # type: ignore[arg-type]


def test_plan_vision_batch_budget_edge_cases_and_large_factor() -> None:
    empty = plan_vision_batch_budget([])
    assert empty["fits"] is True and empty["reason"] == "empty"

    too_many = plan_vision_batch_budget([(512, 512)] * 5, max_images=4)
    assert too_many["fits"] is False and "too_many_images" in too_many["reason"]

    # Large patch_size * merge_size where factor*4 > start_max_side must not hit AssertionError
    large_factor = plan_vision_batch_budget([(512, 512)], device_memory_gb=4.0, patch_size=64, merge_size=4)
    assert "fits" in large_factor and len(large_factor["per_image"]) == 1

    with pytest.raises(ValueError, match="images"):
        plan_vision_batch_budget("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair"):
        plan_vision_batch_budget([(512,)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="width"):
        plan_vision_batch_budget([(0, 512)])
    with pytest.raises(ValueError, match="max_images"):
        plan_vision_batch_budget([], max_images=0)


def test_resolve_vision_preset_and_plan_ocr_tile_grid_guards() -> None:
    assert resolve_vision_preset("balanced")["name"] == "balanced"
    with pytest.raises(ValueError, match="Unknown vision preset"):
        resolve_vision_preset("nonexistent")
    with pytest.raises(ValueError, match="Unknown vision preset"):
        resolve_vision_preset(123)  # type: ignore[arg-type]

    grid = plan_ocr_tile_grid(1600, 2400, preset="ocr_document", device_memory_gb=8.0)
    assert grid["tile_count"] >= 1
    assert len(grid["boxes"]) == grid["tile_count"]

    with pytest.raises(ValueError, match="width"):
        plan_ocr_tile_grid(0, 1000)
    with pytest.raises(ValueError, match="device_memory_gb"):
        plan_ocr_tile_grid(1000, 1000, device_memory_gb=float("nan"))


def test_classify_pdf_ingest_mode_normal_and_malformed() -> None:
    scanned = classify_pdf_ingest_mode("   \n\t ", page_count=2, has_vision_model=True)
    assert scanned["selected_mode"] == "vision" and scanned["is_scanned"] is True

    text_pdf = classify_pdf_ingest_mode("A" * 100, page_count=2, has_vision_model=False)
    assert text_pdf["selected_mode"] == "rag" and text_pdf["is_scanned"] is False

    for bad_kwargs in (
        {"extracted_text": None},
        {"extracted_text": "hello", "page_count": 0},
        {"extracted_text": "hello", "page_count": True},
        {"extracted_text": "hello", "min_chars_per_page": 0},
        {"extracted_text": "hello", "has_vision_model": 1},
        {"extracted_text": "hello", "preferred_mode": "invalid"},
        {"extracted_text": "hello", "preferred_mode": 123},
    ):
        with pytest.raises(ValueError):
            classify_pdf_ingest_mode(**bad_kwargs)  # type: ignore[arg-type]
