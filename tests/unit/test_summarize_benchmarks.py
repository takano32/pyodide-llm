"""Unit tests for scripts/summarize_benchmarks.py (T926)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import summarize_benchmarks as sb


def _sample_quick() -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "exportedAt": "2026-12-10T10:00:00Z",
        "deviceKey": "ios-safari-apple-gpu-4c",
        "deviceLabel": "iPhone Safari (quick)",
        "mode": "quick",
        "environment": {"threads": 4, "memory": None},
        "adapter": {"adapter": "Apple GPU", "maxBufferSize": 716177408},
        "nextgen": {"ratios": {"mxfp4": 1.71, "moe": 1.3, "sparse": 0.1, "vit": 0.5}},
        "results": {
            "cpu": {
                "data": {
                    "threads": [
                        {"threads": 1, "tok_s": 119.3, "gb_s": 25.1},
                        {"threads": 4, "tok_s": 125.9, "gb_s": 26.5, "prefill_ms_tok": 2.45},
                    ]
                }
            },
            "gpu": {"data": {"layerDecodeMs": 3.19, "layerDecodeGbPerSec": 21.4}},
        },
    }


def _sample_all_cpu_only() -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "exportedAt": "2026-12-09T12:00:00Z",
        "deviceKey": "linux-chrome-cpu-8c-16gb",
        "mode": "all",
        "environment": {"threads": 8, "memory": 16},
        "adapter": None,
        "nextgen": None,
        "results": {
            "cpu": {"data": {"decodeTokPerSec": 48.2, "decodeGbPerSec": 10.2}},
        },
    }


def test_load_and_render_mixed_quick_and_all_with_missing_fields(tmp_path: Path) -> None:
    (tmp_path / "2026-12-10-ios.json").write_text(
        json.dumps(_sample_quick()), encoding="utf-8"
    )
    (tmp_path / "2026-12-09-linux.json").write_text(
        json.dumps(_sample_all_cpu_only()), encoding="utf-8"
    )

    summaries = sb.load_benchmarks(tmp_path)
    assert len(summaries) == 2
    assert summaries[0].date == "2026-12-10"
    assert summaries[0].mode == "quick"
    assert summaries[0].cpu_decode_tok_s == 125.9
    assert summaries[0].gpu_decode_ms == 3.19
    assert summaries[0].nextgen_mxfp4_ratio == 1.71

    assert summaries[1].date == "2026-12-09"
    assert summaries[1].mode == "all"
    assert summaries[1].gpu_decode_ms is None
    assert summaries[1].nextgen_mxfp4_ratio is None

    md = sb.render_markdown(summaries)
    assert "iPhone Safari (quick)" in md
    assert "`quick`" in md
    assert "125.9 tok/s / 26.5 GB/s" in md
    assert "MXFP4 1.71×, MoE 1.30×, Sparse 0.10×, ViT 0.50×" in md
    assert "linux-chrome-cpu-8c-16gb" in md
    assert "| — |" in md


def test_validate_rejects_invalid_schema() -> None:
    with pytest.raises(ValueError, match="schemaVersion"):
        sb.validate_benchmark_payload({"schemaVersion": 2})
    with pytest.raises(ValueError, match="deviceKey"):
        sb.validate_benchmark_payload(
            {
                "schemaVersion": 1,
                "deviceKey": "",
                "exportedAt": "2026-12-10",
                "environment": {},
                "results": {},
            }
        )


def test_check_detects_table_drift_with_nonzero_exit(tmp_path: Path) -> None:
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    (bench_dir / "2026-12-10-ios.json").write_text(
        json.dumps(_sample_quick()), encoding="utf-8"
    )
    doc = tmp_path / "performance.md"
    doc.write_text(
        "# Perf\n\n"
        f"{sb.START_MARKER}\n"
        "stale table\n"
        f"{sb.END_MARKER}\n",
        encoding="utf-8",
    )

    assert sb.main(["--bench-dir", str(bench_dir), "--doc", str(doc), "--check"]) == 1
    assert sb.main(["--bench-dir", str(bench_dir), "--doc", str(doc), "--write"]) == 0
    assert sb.main(["--bench-dir", str(bench_dir), "--doc", str(doc), "--check"]) == 0

    # Introduce intentional drift
    drifted = doc.read_text(encoding="utf-8").replace("125.9", "999.9")
    doc.write_text(drifted, encoding="utf-8")
    assert sb.main(["--bench-dir", str(bench_dir), "--doc", str(doc), "--check"]) == 1


def test_repo_benchmarks_and_performance_doc_in_sync() -> None:
    summaries = sb.load_benchmarks(sb.DEFAULT_BENCH_DIR)
    assert len(summaries) >= 2
    assert sb.main(["--check"]) == 0


def test_xiaomi_13t_pro_windows_macos_cross_platform_comparison(tmp_path: Path) -> None:
    """T1438: Auto-detect Android Xiaomi 13T Pro, Windows, and macOS archives and render comparison."""
    from scripts import build_benchmark_tables as bbt

    xiaomi = {
        "schemaVersion": 1,
        "exportedAt": "2026-12-11T09:00:00Z",
        "deviceKey": "android-chrome-immortalis-g715-8c-12gb",
        "mode": "quick",
        "environment": {
            "userAgent": "Mozilla/5.0 (Linux; Android 15; 23078PND5G) AppleWebKit/537.36 Chrome/135.0.0.0 Mobile Safari/537.36",
            "threads": 8,
            "memory": 12,
        },
        "adapter": {"adapter": "ARM Immortalis-G715 MC11", "maxBufferSize": 536870912},
        "nextgen": {
            "rows": [
                {"kernel": "mxfp4", "cpuMs": 20.0, "gpuMs": 10.0},
                {"kernel": "ergo-moe", "cpuMs": 15.0, "gpuMs": 10.0},
                {"kernel": "sparse-attn", "cpuMs": 8.0, "gpuMs": 16.0},
                {"kernel": "vit", "cpuMs": 12.0, "gpuMs": 6.0},
            ]
        },
        "results": {
            "cpu": {"data": {"rows": [{"threads": 8, "msPerToken": 12.5, "GBps": 16.8, "promptMsPerToken": 3.2}]}},
            "gpu": {"data": {"layerDecodeMs": 4.2, "layerDecodeGbPerSec": 18.5}},
        },
    }
    windows = {
        "schemaVersion": 1,
        "exportedAt": "2026-12-11T08:00:00Z",
        "deviceKey": "windows-chrome-rtx-4070-16c-32gb",
        "deviceLabel": "Windows 11 RTX 4070",
        "mode": "all",
        "environment": {"userAgent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/135.0", "threads": 16, "memory": 32},
        "adapter": {"adapter": "NVIDIA GeForce RTX 4070", "maxBufferSize": 4294967296},
        "nextgen": {"ratios": {"mxfp4": 6.2, "moe": 4.1, "sparse": 2.4, "vit": 5.0}},
        "results": {
            "cpu": {"data": {"decodeTokPerSec": 95.0, "decodeGbPerSec": 20.1}},
            "gpu": {"data": {"layerDecodeMs": 0.45, "layerDecodeGbPerSec": 220.0}},
        },
    }
    macos = {
        "schemaVersion": 1,
        "exportedAt": "2026-12-11T07:00:00Z",
        "deviceKey": "macos-safari-apple-m3-max-14c-36gb",
        "deviceLabel": "macOS M3 Max Safari",
        "mode": "all",
        "environment": {"userAgent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 15_2) Safari/605.1", "threads": 14, "memory": 36},
        "adapter": {"adapter": "Apple M3 Max", "maxBufferSize": 4294967296},
        "nextgen": {"ratios": {"mxfp4": 4.8, "moe": 3.5, "sparse": 1.9, "vit": 3.2}},
        "results": {
            "cpu": {"data": {"decodeTokPerSec": 140.0, "decodeGbPerSec": 32.0}},
            "gpu": {"data": {"layerDecodeMs": 0.62, "layerDecodeGbPerSec": 180.0}},
        },
    }
    (tmp_path / "2026-12-11-xiaomi-13t-pro.json").write_text(json.dumps(xiaomi), encoding="utf-8")
    (tmp_path / "2026-12-11-windows-rtx4070.json").write_text(json.dumps(windows), encoding="utf-8")
    (tmp_path / "2026-12-11-macos-m3max.json").write_text(json.dumps(macos), encoding="utf-8")

    summaries = sb.load_benchmarks(tmp_path)
    by_platform = {s.platform: s for s in summaries}
    assert set(by_platform.keys()) == {"Android", "Windows", "macOS"}
    assert by_platform["Android"].device_label == "Android Xiaomi 13T Pro"
    assert by_platform["Android"].cpu_decode_tok_s == pytest.approx(80.0)
    assert by_platform["Android"].nextgen_mxfp4_ratio == pytest.approx(2.0)
    assert by_platform["Android"].nextgen_vit_ratio == pytest.approx(2.0)

    comp_md = sb.render_platform_comparison(summaries)
    assert "| Android | Android Xiaomi 13T Pro |" in comp_md
    assert "| Windows | Windows 11 RTX 4070 |" in comp_md
    assert "| macOS | macOS M3 Max Safari |" in comp_md

    payload = bbt.build_platform_comparison_table(tmp_path)
    assert payload["archiveCount"] == 3
    assert set(payload["platforms"].keys()) == {"Android", "Windows", "macOS"}
    assert "Android Xiaomi 13T Pro" in str(payload["comparisonMarkdown"])
