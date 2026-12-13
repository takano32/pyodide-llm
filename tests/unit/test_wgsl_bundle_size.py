"""Unit tests for T1899: WGSL bundle-size monitoring, diffing, and freshness/budget checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_wgsl import (
    BUNDLE_PATH,
    DEFAULT_MAX_WGSL_BUNDLE_BYTES,
    WGSL_DIR,
    check_wgsl_bundle_freshness,
    diff_wgsl_bundle_sizes,
    measure_wgsl_bundle_sizes,
    render_wgsl_bundle,
)


def test_real_repo_wgsl_bundle_is_fresh_and_within_budget() -> None:
    result = check_wgsl_bundle_freshness(WGSL_DIR, BUNDLE_PATH)
    assert result.ok is True
    assert result.is_fresh is True
    assert result.within_budget is True
    assert result.byte_delta == 0
    assert result.errors == ()
    assert result.actual_bundle_bytes == result.report.bundle_total_bytes
    assert result.report.module_count > 0
    assert result.report.bundle_total_bytes <= DEFAULT_MAX_WGSL_BUNDLE_BYTES


def test_measure_wgsl_bundle_sizes_reports_per_module_and_totals() -> None:
    report = measure_wgsl_bundle_sizes(WGSL_DIR)
    assert report.module_count == len(report.module_bytes)
    assert report.module_count >= 1
    assert report.source_total_bytes == sum(report.module_bytes.values())
    assert report.bundle_total_bytes > report.source_total_bytes
    assert all(size > 0 for size in report.module_bytes.values())
    assert "subgroup" in report.module_bytes
    assert "kv_q8_0_attn" in report.module_bytes


def test_detects_stale_and_missing_bundle_on_temp_copy(tmp_path: Path) -> None:
    wgsl_dir = tmp_path / "wgsl"
    wgsl_dir.mkdir()
    (wgsl_dir / "alpha.wgsl").write_text("// alpha\nfn alpha() {}\n", encoding="utf-8")
    (wgsl_dir / "beta.wgsl").write_text("// beta\nfn beta() {}\n", encoding="utf-8")

    bundle_path = tmp_path / "wgsl-bundle.ts"

    # Missing bundle is reported as stale with positive byte delta
    missing = check_wgsl_bundle_freshness(wgsl_dir, bundle_path)
    assert missing.ok is False
    assert missing.is_fresh is False
    assert missing.actual_bundle_bytes == 0
    assert missing.byte_delta == missing.report.bundle_total_bytes
    assert any("does not exist" in err for err in missing.errors)

    # Writing exact rendered bundle makes it fresh
    _, rendered = render_wgsl_bundle(wgsl_dir)
    bundle_path.write_text(rendered, encoding="utf-8")
    fresh = check_wgsl_bundle_freshness(wgsl_dir, bundle_path)
    assert fresh.ok is True
    assert fresh.is_fresh is True
    assert fresh.byte_delta == 0
    assert fresh.errors == ()

    # Modifying a .wgsl source without rebuilding triggers stale-bundle detection
    (wgsl_dir / "alpha.wgsl").write_text("// alpha v2\nfn alpha() { let x = 1u; }\n", encoding="utf-8")
    stale = check_wgsl_bundle_freshness(wgsl_dir, bundle_path)
    assert stale.ok is False
    assert stale.is_fresh is False
    assert stale.within_budget is True
    assert stale.byte_delta > 0
    assert any("out of sync" in err for err in stale.errors)


def test_detects_size_budget_exceeded_and_validates_budget_param(tmp_path: Path) -> None:
    wgsl_dir = tmp_path / "wgsl"
    wgsl_dir.mkdir()
    (wgsl_dir / "mod.wgsl").write_text("fn f() -> f32 { return 1.0; }\n", encoding="utf-8")
    bundle_path = tmp_path / "wgsl-bundle.ts"
    _, rendered = render_wgsl_bundle(wgsl_dir)
    bundle_path.write_text(rendered, encoding="utf-8")

    exact_size = len(rendered.encode("utf-8"))

    # Exact budget passes
    at_limit = check_wgsl_bundle_freshness(wgsl_dir, bundle_path, max_total_bytes=exact_size)
    assert at_limit.ok is True
    assert at_limit.within_budget is True

    # 1 byte below exact size fails budget check even though bundle is fresh
    over_limit = check_wgsl_bundle_freshness(wgsl_dir, bundle_path, max_total_bytes=exact_size - 1)
    assert over_limit.ok is False
    assert over_limit.is_fresh is True
    assert over_limit.within_budget is False
    assert any("exceeds budget" in err for err in over_limit.errors)

    # Disabling budget with None succeeds
    unlimited = check_wgsl_bundle_freshness(wgsl_dir, bundle_path, max_total_bytes=None)
    assert unlimited.ok is True
    assert unlimited.within_budget is True
    assert unlimited.max_total_bytes is None

    # Invalid budget values raise ValueError
    with pytest.raises(ValueError, match="non-negative int"):
        check_wgsl_bundle_freshness(wgsl_dir, bundle_path, max_total_bytes=-1)
    with pytest.raises(ValueError, match="non-negative int"):
        check_wgsl_bundle_freshness(wgsl_dir, bundle_path, max_total_bytes=True)


def test_diff_wgsl_bundle_sizes_tracks_added_removed_and_changed_modules(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    (dir_a / "same.wgsl").write_text("fn same() {}\n", encoding="utf-8")
    (dir_a / "grown.wgsl").write_text("fn g() {}\n", encoding="utf-8")
    (dir_a / "removed.wgsl").write_text("fn r() {}\n", encoding="utf-8")

    (dir_b / "same.wgsl").write_text("fn same() {}\n", encoding="utf-8")
    (dir_b / "grown.wgsl").write_text("fn g() { let a = 1u; }\n", encoding="utf-8")
    (dir_b / "added.wgsl").write_text("fn add() {}\n", encoding="utf-8")

    before = measure_wgsl_bundle_sizes(dir_a)
    after = measure_wgsl_bundle_sizes(dir_b)
    deltas = diff_wgsl_bundle_sizes(before, after)

    assert "same" not in deltas
    assert deltas["grown"] == after.module_bytes["grown"] - before.module_bytes["grown"]
    assert deltas["grown"] > 0
    assert deltas["added"] == after.module_bytes["added"]
    assert deltas["removed"] == -before.module_bytes["removed"]


def test_missing_wgsl_dir_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        measure_wgsl_bundle_sizes(tmp_path / "nonexistent")
