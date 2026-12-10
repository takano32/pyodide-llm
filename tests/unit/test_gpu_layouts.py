"""Unit tests for src/python/engine/gpu_layouts.py (T951.1.1, T951.1.3)."""

from __future__ import annotations

from pathlib import Path
import re

from engine.gpu_layouts import (
    LAYOUT_BY_SIGNATURE,
    PIPELINE_LAYOUT_CATALOG,
    extract_wgsl_bindings,
    group0_layout_signature,
    layout_catalog_json,
)

ROOT = Path(__file__).resolve().parents[2]
WGSL_DIR = ROOT / "src" / "runtime" / "shaders" / "wgsl"


def test_catalog_signatures_are_unique_and_non_empty() -> None:
    sigs = [spec.signature for spec in PIPELINE_LAYOUT_CATALOG]
    assert len(sigs) == len(set(sigs))
    assert len(LAYOUT_BY_SIGNATURE) == len(PIPELINE_LAYOUT_CATALOG)
    assert "0:r|1:r|2:rw|3:u" in LAYOUT_BY_SIGNATURE


def test_extract_wgsl_bindings_strips_comments_and_sorts() -> None:
    shader = """
    // @group(0) @binding(9) var<uniform> fake: u32;
    /* @group(1) @binding(0) var<storage, read> ignored: array<f32>; */
    @group(0) @binding(3) var<uniform> params: vec4<u32>;
    @group(0) @binding(0) var<storage, read> x: array<f32>;
    @group(0) @binding(2) var<storage, read_write> out: array<f32>;
    @group(0) @binding(1) var<storage, read> w: array<f32>;
    """
    grouped = extract_wgsl_bindings(shader)
    assert list(grouped.keys()) == [0]
    assert [b.binding for b in grouped[0]] == [0, 1, 2, 3]
    assert group0_layout_signature(shader) == "0:r|1:r|2:rw|3:u"


def test_non_zero_group_returns_none_for_group0_signature() -> None:
    shader = """
    @group(0) @binding(0) var<storage, read> a: array<f32>;
    @group(1) @binding(0) var<uniform> p: vec4<u32>;
    """
    assert group0_layout_signature(shader) is None


def test_static_wgsl_files_parse_cleanly() -> None:
    wgsl_files = sorted(WGSL_DIR.glob("*.wgsl"))
    assert len(wgsl_files) >= 10
    parsed_count = 0
    for path in wgsl_files:
        sig = group0_layout_signature(path.read_text(encoding="utf-8"))
        if sig is not None:
            parsed_count += 1
            assert re.match(r"^\d+:(u|r|rw)(\|\d+:(u|r|rw))*$", sig)
    assert parsed_count > 0


def test_layout_catalog_json_shape() -> None:
    rows = layout_catalog_json()
    assert len(rows) == len(PIPELINE_LAYOUT_CATALOG)
    for row in rows:
        assert isinstance(row["name"], str)
        assert isinstance(row["signature"], str)
        assert isinstance(row["bindings"], list)


def test_auto_layout_inventory_in_runtime_gpu() -> None:
    """T951.1.3: Only vision.ts (sync constructor) and pipeline-cache.ts (fallback) may retain layout: 'auto'."""
    gpu_dir = ROOT / "src" / "runtime" / "gpu"
    auto_files = sorted(
        p.name
        for p in gpu_dir.glob("*.ts")
        if re.search(r'layout\s*:\s*"auto"', p.read_text(encoding="utf-8"))
    )
    assert auto_files == ["vision.ts"]
