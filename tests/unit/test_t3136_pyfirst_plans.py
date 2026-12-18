"""T3136.2 & T3136.3: Unit tests for Python-first benchmark/UI/OPFS/GPU placement planners."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import python_archive
from benchmark.tables_spec import (
    SECTIONS,
    build_static_tables_spec,
    collect_warnings,
    format_summary_rows,
    serialize_tables_spec,
    validate_float64_parity,
)
from engine.benchmark_tables import export_benchmark_table_specs, summarize_benchmark_runs
from engine.gpu_placement import plan_model_placement
from engine.gpufit import (
    SAFARI_GPU_TABLE_BUDGET_RATIO,
    SAFARI_SINGLE_BUFFER_RATIO,
    safari_single_buffer_limit_bytes,
    safari_table_budget_bytes,
    safari_tables_fit,
)
from engine.ui_opfs_plan import format_bytes_human
from engine.ui_opfs_plan import plan_opfs_eviction as engine_plan_opfs_eviction
from gpu.placement_plan import (
    WASM_PAGE_BYTES,
    WASM_PAGES_32,
    WASM_PAGES_64,
    plan_gpu_placement,
    plan_layer_split,
    ring_positions,
    wasm_pages_for_bytes,
)
from ui.opfs_plan import (
    build_opfs_storage_plan,
    plan_opfs_eviction,
    plan_shard_fetch_order,
    plan_worker_rpc_retry,
)
from ui.panel_formatters import (
    build_panel_view_model,
    format_branch_summary,
    format_bytes,
    format_context_meter,
    format_diagnostics_badge,
    format_duration_ms,
    format_preset_card,
    format_tok_per_sec,
)


def test_benchmark_table_specs_and_summary() -> None:
    specs = export_benchmark_table_specs()
    assert len(specs) == 4
    assert {s["id"] for s in specs} == {"cpu", "gpu", "storage", "model"}

    summary = summarize_benchmark_runs([{"ms": 12.0}, {"ms": 4.0}, {"ms": 8.0}])
    assert summary == {"count": 3.0, "min_ms": 4.0, "median_ms": 8.0, "max_ms": 12.0}

    static_spec = build_static_tables_spec()
    assert static_spec["schema_version"] == 1
    assert tuple(static_spec["sections"]) == SECTIONS
    assert serialize_tables_spec() == serialize_tables_spec()
    assert json.loads(serialize_tables_spec(indent=2)) == static_spec

    rows = format_summary_rows(
        {
            "cpu": {"status": "ok", "headline": "12.4 tok/s"},
            "gpu": {"status": "wrong", "said": ["max abs err 0.5"]},
        }
    )
    assert [r["section"] for r in rows] == ["cpu", "gpu"]
    assert rows[0]["headline"] == "12.4 tok/s"
    assert rows[1]["shown"] == "WRONG"

    warnings = collect_warnings({"gpu": {"status": "wrong", "said": ["mismatch"]}, "storage": {"status": "error"}})
    assert warnings == ["GPU: mismatch", "Storage: failed"]

    ok_parity = validate_float64_parity([1.0, 2.0, 3.0], [1.0, 2.00001, 3.0])
    assert ok_parity["ok"] is True
    bad_parity = validate_float64_parity([1.0, float("nan")], [1.0, 2.0])
    assert bad_parity["ok"] is False
    assert bad_parity["nan_count"] == 1


def test_ui_formatters_and_opfs_eviction_plan() -> None:
    assert format_bytes_human(512) == "512 B"
    assert format_bytes_human(2048) == "2.0 KiB"
    assert format_bytes_human(3 * 1024**3) == "3.0 GiB"
    assert format_bytes(1536) == "1.5 KiB"
    assert format_duration_ms(450) == "450 ms"
    assert format_duration_ms(2500) == "2.50 s"
    assert format_duration_ms(125_000) == "2m 5.0s"
    assert format_tok_per_sec(100, 2000) == "50.0 tok/s"

    meter_warn = format_context_meter(800, 1000)
    assert meter_warn["level"] == "warn"
    assert format_context_meter(950, 1000)["level"] == "critical"

    branches = format_branch_summary([{"id": "b1", "title": "<script>x</script>", "turns": 3}], active_id="b1")
    assert branches[0]["active"] is True
    assert "<script>" not in branches[0]["title"]

    card = format_preset_card({"name": "Creative", "temperature": 5.0, "top_p": -1.0, "max_tokens": 256})
    assert card["temperature"] == 2.0
    assert card["top_p"] == 0.0

    badge = format_diagnostics_badge("webgpu", 1024**3, throttled=True)
    assert badge["severity"] == "warn"
    assert badge["memory_label"] == "1.0 GiB"

    vm = build_panel_view_model("history", status="busy", items=[{"id": "1"}], error="<b>err</b>")
    assert vm["visible"] is True
    assert vm["busy"] is True
    assert "<b>" not in str(vm["error"])

    plan = engine_plan_opfs_eviction(
        [
            {"id": "pinned", "bytes": 400, "last_used_ms": 1, "pinned": True},
            {"id": "old", "bytes": 500, "last_used_ms": 10},
            {"id": "new", "bytes": 300, "last_used_ms": 20},
        ],
        quota_bytes=1000,
        required_bytes=400,
    )
    assert plan["fits"] is True
    assert plan["evict_ids"] == ["old", "new"]
    assert plan["freed_bytes"] == 800


def test_worker_rpc_and_opfs_storage_plan() -> None:
    fetch = plan_shard_fetch_order(
        [
            {"name": "weights-02.bin", "bytes": 400, "priority": 0},
            {"name": "header.bin", "bytes": 100, "priority": 10},
            {"name": "weights-01.bin", "bytes": 200, "priority": 0},
            {"name": "cached.bin", "bytes": 50, "priority": 5},
        ],
        cached_names=["cached.bin"],
        max_concurrency=2,
    )
    assert fetch["cached_count"] == 1
    assert fetch["pending_count"] == 3
    assert fetch["batches"] == [["header.bin", "weights-01.bin"], ["weights-02.bin"]]

    evict = plan_opfs_eviction(
        [
            {"id": "keep", "bytes": 300, "last_used_ms": 1},
            {"id": "stale", "bytes": 400, "last_used_ms": 5},
            {"id": "recent", "bytes": 200, "last_used_ms": 50},
        ],
        required_bytes=350,
        quota_bytes=1000,
        reserve_ratio=0.10,
        pinned_ids=["keep"],
    )
    assert evict["fits"] is True
    assert evict["evict_ids"] == ["stale"]

    assert plan_worker_rpc_retry(0, error_kind="runtime") == {
        "retry": True,
        "delay_ms": 250,
        "reason": "retryable:runtime",
    }
    assert plan_worker_rpc_retry(0, error_kind="memory")["retry"] is False
    assert plan_worker_rpc_retry(3, error_kind="runtime", max_attempts=3)["retry"] is False

    unified = build_opfs_storage_plan(
        entries=[{"id": "stale", "bytes": 400, "last_used_ms": 5}],
        shards=[{"name": "a.bin", "bytes": 200}],
        quota_bytes=1000,
    )
    assert unified["can_proceed"] is True
    assert unified["fetch"]["pending_bytes"] == 200


def test_gpu_placement_plan_parity_with_gpufit_and_memory() -> None:
    cpu_plan = plan_model_placement(weight_bytes=100_000, kv_bytes=10_000, device_memory_gib=16, has_webgpu=False)
    assert cpu_plan["backend"] == "cpu"
    assert cpu_plan["reason"] == "no_webgpu"

    mobile_plan = plan_model_placement(
        weight_bytes=500 * 1024**2,
        kv_bytes=64 * 1024**2,
        device_memory_gib=4.0,
        has_webgpu=True,
    )
    assert mobile_plan["backend"] == "webgpu"
    assert mobile_plan["gpu_alone"] is True

    desktop_plan = plan_model_placement(
        weight_bytes=500 * 1024**2,
        kv_bytes=64 * 1024**2,
        device_memory_gib=32.0,
        has_webgpu=True,
    )
    assert desktop_plan["backend"] == "webgpu"
    assert desktop_plan["gpu_alone"] is False

    # memory.ts parity: ringPositions & 32/64-bit WASM page limits
    assert ring_positions(512, 4096) == 2 * (512 + 16)
    assert ring_positions(512, 1024) == 0
    assert wasm_pages_for_bytes(WASM_PAGES_32 * WASM_PAGE_BYTES, memory64=False)["fits"] is True
    assert wasm_pages_for_bytes(WASM_PAGES_32 * WASM_PAGE_BYTES + 1, memory64=False)["fits"] is False
    assert wasm_pages_for_bytes(WASM_PAGES_32 * WASM_PAGE_BYTES + 1, memory64=True)["fits"] is True
    assert wasm_pages_for_bytes(WASM_PAGES_64 * WASM_PAGE_BYTES + 1, memory64=True)["fits"] is False

    split = plan_layer_split(n_layers=32, bytes_per_layer=10_000_000, available_gpu_bytes=200_000_000, overhead_bytes=50_000_000)
    assert split["gpu_layers"] == 15
    assert split["cpu_layers"] == 17
    assert split["all_on_gpu"] is False

    # gpufit.py Safari parity (device_memory=None bounded by max_buffer_size safety ratios)
    max_buf = 683 * 1024 * 1024
    expected_budget = safari_table_budget_bytes(max_buf, safety_ratio=SAFARI_GPU_TABLE_BUDGET_RATIO)
    expected_single = safari_single_buffer_limit_bytes(max_buf, single_buffer_ratio=SAFARI_SINGLE_BUFFER_RATIO)

    small_safari = plan_gpu_placement(
        layers_bytes=100 * 1024 * 1024,
        table_bytes=120 * 1024 * 1024,
        max_buffer_size=max_buf,
        device_memory=None,
        shared_classifier=True,
    )
    assert small_safari["safari_budget_bytes"] == expected_budget
    assert small_safari["safari_single_limit_bytes"] == expected_single
    assert small_safari["tables_on_gpu"] is safari_tables_fit(
        small_safari["full_gpu_bytes_total"],
        120 * 1024 * 1024,
        max_buffer_size=max_buf,
        device_memory=None,
        shared_classifier=True,
    )
    assert small_safari["mode"] == "gpu_dual"

    oversized_safari = plan_gpu_placement(
        layers_bytes=400 * 1024 * 1024,
        table_bytes=200 * 1024 * 1024,
        max_buffer_size=max_buf,
        device_memory=None,
        shared_classifier=True,
    )
    assert oversized_safari["tables_on_gpu"] is False
    assert oversized_safari["tokens_unfit_reason"] == "classifierRoom"
    assert oversized_safari["mode"] == "gpu_layers_only"

    no_sab = plan_gpu_placement(layers_bytes=1000, table_bytes=1000, shared_memory=False, cross_origin_isolated=False)
    assert no_sab["mode"] == "cpu_only"
    assert no_sab["layers_unfit_reason"] == "notIsolated"


def test_python_archive_audit_routes_new_packages_within_budgets() -> None:
    buckets = python_archive.feature_names(REPO_ROOT / "src" / "python")
    assert "benchmark/tables_spec.py" in buckets["benchmark"]
    assert "ui/panel_formatters.py" in buckets["ui"]
    assert "ui/opfs_plan.py" in buckets["ui"]
    assert "gpu/placement_plan.py" in buckets["gpu"]

    report = python_archive.audit_archives(REPO_ROOT / "src" / "python")
    assert report["ok"] is True, f"Archive audit violations: {report['violations']}"
    with pytest.raises(ValueError):
        plan_layer_split(n_layers=-1, bytes_per_layer=10, available_gpu_bytes=100)
