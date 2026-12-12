"""T1251: Unit tests for OCR high-resolution tile priority presets in engine.mmproj_budget."""

from __future__ import annotations

import pytest
from engine.mmproj_budget import (
    VISION_RESOLUTION_PRESETS,
    plan_ocr_tile_grid,
    resolve_vision_preset,
)


def test_resolve_vision_preset_catalog_and_errors() -> None:
    assert set(VISION_RESOLUTION_PRESETS) == {"balanced", "ocr_document", "ocr_code"}
    doc = resolve_vision_preset("ocr_document")
    code = resolve_vision_preset("ocr_code")
    assert doc["max_tiles"] == 4
    assert code["max_tiles"] == 6
    assert doc["tile_overlap_px"] == 32
    with pytest.raises(ValueError, match="Unknown vision preset"):
        resolve_vision_preset("ultra_bogus")


def test_ocr_tile_grid_adapts_to_receipt_document_and_code_aspects() -> None:
    # Tall receipt (600 x 2400) -> vertical column stack
    receipt = plan_ocr_tile_grid(600, 2400, preset="ocr_document", device_memory_gb=16.0)
    cols, rows = receipt["grid"]
    assert rows > cols
    assert receipt["tile_count"] == cols * rows <= 4
    assert receipt["fits"] is True
    # Bounding boxes cover full height and overlap between adjacent vertical tiles
    boxes = receipt["boxes"]
    assert boxes[0][1] == 0
    assert boxes[-1][3] == 2400
    if rows > 1:
        assert boxes[1][1] < boxes[0][3]

    # Wide code screenshot (2560 x 1440) -> horizontal-biased grid with up to 6 tiles
    code = plan_ocr_tile_grid(2560, 1440, preset="ocr_code", device_memory_gb=16.0)
    c_cols, c_rows = code["grid"]
    assert c_cols >= c_rows
    assert 2 <= code["tile_count"] <= 6
    assert code["fits"] is True
    assert code["total_memory_mb"] <= code["memory_ceiling_mb"]

    # Balanced preset stays single tile
    bal = plan_ocr_tile_grid(1200, 900, preset="balanced", device_memory_gb=16.0)
    assert bal["grid"] == (1, 1)
    assert bal["boxes"] == [(0, 0, 1200, 900)]


def test_ocr_tile_grid_respects_mobile_ram_ceiling_and_validates_dims() -> None:
    mob = plan_ocr_tile_grid(2000, 2000, preset="ocr_code", device_memory_gb=4.0)
    assert mob["tile_count"] <= 2
    assert mob["fits"] is True
    assert mob["total_memory_mb"] <= mob["memory_ceiling_mb"]

    with pytest.raises(ValueError):
        plan_ocr_tile_grid(0, 100)
    with pytest.raises(ValueError):
        plan_ocr_tile_grid(100, -5)
