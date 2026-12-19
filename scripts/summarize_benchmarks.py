#!/usr/bin/env python3
"""Aggregate multi-device /benchmark/ JSON exports and sync docs/performance.md (T926)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCH_DIR = REPO_ROOT / "docs" / "notes" / "benchmarks"
DEFAULT_DOC_PATH = REPO_ROOT / "docs" / "performance.md"
START_MARKER = "<!-- BENCHMARK_TABLE_START -->"
END_MARKER = "<!-- BENCHMARK_TABLE_END -->"


@dataclass(frozen=True)
class BenchmarkSummary:
    file_name: str
    date: str
    device_key: str
    device_label: str
    mode: str
    threads: int | None
    memory_gb: float | None
    adapter_name: str
    max_buffer_mib: float | None
    cpu_decode_tok_s: float | None
    cpu_decode_gb_s: float | None
    cpu_prefill_ms_tok: float | None
    gpu_decode_ms: float | None
    gpu_decode_gb_s: float | None
    gpu_prefill_ms_tok: float | None
    nextgen_mxfp4_ratio: float | None
    nextgen_moe_ratio: float | None
    nextgen_sparse_ratio: float | None
    nextgen_vit_ratio: float | None
    platform: str = "Other"


def _as_dict(val: Any) -> dict[str, Any] | None:
    return cast(dict[str, Any], val) if isinstance(val, dict) else None


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return None




PLATFORM_ORDER: tuple[str, ...] = (
    "Android",
    "iOS",
    "Windows",
    "macOS",
    "ChromeOS",
    "Linux",
    "Other",
)


def infer_platform(
    device_key: str,
    user_agent: str = "",
    adapter_name: str = "",
) -> str:
    """Classify a benchmark archive into a canonical OS platform (T1438)."""
    key = device_key.lower()
    ua = user_agent.lower()
    adapter = adapter_name.lower()
    if key.startswith("android-") or "android" in ua or "23078pnd5g" in ua or "immortalis-g715" in adapter:
        return "Android"
    if key.startswith("ios-") or "iphone" in ua or "ipad" in ua:
        return "iOS"
    if key.startswith("windows-") or "windows nt" in ua:
        return "Windows"
    if key.startswith("macos-") or "mac os x" in ua or "macintosh" in ua:
        return "macOS"
    if key.startswith("chromeos-") or "cros" in ua:
        return "ChromeOS"
    if key.startswith("linux-") or "linux" in ua:
        return "Linux"
    return "Other"


def infer_device_label(
    device_key: str,
    user_agent: str = "",
    adapter_name: str = "",
    explicit_label: str | None = None,
) -> str:
    """Return a human-readable device label, recognizing Xiaomi 13T Pro / Windows / macOS."""
    if explicit_label and explicit_label.strip():
        return explicit_label.strip()
    haystack = f"{device_key} {user_agent} {adapter_name}".lower()
    if any(tok in haystack for tok in ("23078pnd5g", "xiaomi 13t pro", "xiaomi-13t-pro", "dimensity 9200", "immortalis-g715")):
        return "Android Xiaomi 13T Pro"
    return device_key


def validate_benchmark_payload(data: Any, *, source: str = "<input>") -> dict[str, Any]:
    """Validate common schema fields of a /benchmark/ JSON export."""
    payload = _as_dict(data)
    if payload is None:
        raise ValueError(f"{source}: top-level JSON must be an object")
    schema_version = payload.get("schemaVersion")
    if schema_version != 1:
        raise ValueError(f"{source}: unsupported schemaVersion={schema_version!r} (expected 1)")
    device_key = payload.get("deviceKey")
    if not isinstance(device_key, str) or not device_key.strip():
        raise ValueError(f"{source}: missing or empty 'deviceKey'")
    exported_at = payload.get("exportedAt")
    if not isinstance(exported_at, str) or len(exported_at) < 10:
        raise ValueError(f"{source}: missing or invalid 'exportedAt'")
    env = payload.get("environment")
    if not isinstance(env, dict):
        raise ValueError(f"{source}: missing 'environment' object")
    results = payload.get("results")
    if not isinstance(results, dict):
        raise ValueError(f"{source}: missing 'results' object")
    return payload


def _extract_cpu_metrics(
    results: dict[str, Any],
) -> tuple[float | None, float | None, float | None]:
    cpu = _as_dict(results.get("cpu"))
    if cpu is None:
        return None, None, None
    data = _as_dict(cpu.get("data")) or cpu
    rows = data.get("threads") or data.get("rows")
    best_tok_s: float | None = None
    best_gb_s: float | None = None
    best_prefill: float | None = None
    if isinstance(rows, list):
        for raw_row in cast(list[Any], rows):
            row = _as_dict(raw_row)
            if row is None:
                continue
            tok_s = _as_float(row.get("tok_s") or row.get("tokPerSec") or row.get("toks"))
            if tok_s is None:
                ms_per_tok = _as_float(row.get("msPerToken"))
                if ms_per_tok is not None and ms_per_tok > 0:
                    tok_s = round(1000.0 / ms_per_tok, 2)
            gb_s = _as_float(row.get("gb_s") or row.get("gbPerSec") or row.get("GBps"))
            prefill = _as_float(
                row.get("prefill_ms_tok")
                or row.get("prefillMsPerTok")
                or row.get("promptMsPerToken")
            )
            if tok_s is not None and (best_tok_s is None or tok_s > best_tok_s):
                best_tok_s = tok_s
                best_gb_s = gb_s
            if prefill is not None and (best_prefill is None or prefill < best_prefill):
                best_prefill = prefill
    if best_tok_s is None:
        best_tok_s = _as_float(data.get("decodeTokPerSec") or data.get("decode_tok_s"))
    if best_gb_s is None:
        best_gb_s = _as_float(data.get("decodeGbPerSec") or data.get("decode_gb_s"))
    if best_prefill is None:
        best_prefill = _as_float(data.get("prefillMsPerTok") or data.get("prefill_ms_tok"))
    return best_tok_s, best_gb_s, best_prefill


def _extract_gpu_metrics(
    results: dict[str, Any],
) -> tuple[float | None, float | None, float | None]:
    gpu = _as_dict(results.get("gpu"))
    if gpu is None:
        return None, None, None
    data = _as_dict(gpu.get("data")) or gpu
    decode_ms = _as_float(data.get("layerDecodeMs") or data.get("decode_ms"))
    decode_gb_s = _as_float(data.get("layerDecodeGbPerSec") or data.get("decode_gb_s"))
    prefill_ms = _as_float(data.get("prefillMsPerTok") or data.get("prefill_ms_tok"))
    return decode_ms, decode_gb_s, prefill_ms


def _extract_nextgen_ratios(
    payload: dict[str, Any],
) -> tuple[float | None, float | None, float | None, float | None]:
    ng = _as_dict(payload.get("nextgen"))
    if ng is None:
        results = _as_dict(payload.get("results"))
        ng_sec = _as_dict(results.get("nextgen")) if results is not None else None
        if ng_sec is not None:
            ng = _as_dict(ng_sec.get("data")) or ng_sec
    if ng is None:
        return None, None, None, None
    ratios = _as_dict(ng.get("ratios")) or ng
    mxfp4 = _as_float(ratios.get("mxfp4"))
    moe = _as_float(ratios.get("moe") or ratios.get("ergoMoe"))
    sparse = _as_float(ratios.get("sparse") or ratios.get("sparseAttention"))
    vit = _as_float(ratios.get("vit"))
    rows = ng.get("rows")
    if isinstance(rows, list):
        for raw_row in cast(list[Any], rows):
            row = _as_dict(raw_row)
            if row is None:
                continue
            kernel = str(row.get("kernel") or "").lower()
            ratio = _as_float(row.get("speedup"))
            if ratio is None:
                cpu_ms = _as_float(row.get("cpuMs"))
                gpu_ms = _as_float(row.get("gpuMs"))
                if cpu_ms is not None and gpu_ms is not None and gpu_ms > 0:
                    ratio = round(cpu_ms / gpu_ms, 2)
            if ratio is None:
                continue
            if kernel == "mxfp4" and mxfp4 is None:
                mxfp4 = ratio
            elif kernel in ("ergo-moe", "moe") and moe is None:
                moe = ratio
            elif kernel in ("sparse-attn", "sparse") and sparse is None:
                sparse = ratio
            elif kernel == "vit" and vit is None:
                vit = ratio
    return mxfp4, moe, sparse, vit


def normalize_benchmark(data: dict[str, Any], *, file_name: str) -> BenchmarkSummary:
    """Normalize a validated benchmark JSON object into a BenchmarkSummary."""
    validated = validate_benchmark_payload(data, source=file_name)
    env = validated["environment"]
    adapter = _as_dict(validated.get("adapter")) or {}
    results = validated["results"]

    date = str(validated["exportedAt"])[:10]
    device_key = str(validated["deviceKey"])
    user_agent = str(env.get("userAgent") or "")
    adapter_raw = str(adapter.get("adapter") or "")
    explicit_label = validated.get("deviceLabel") or env.get("label")
    device_label = infer_device_label(
        device_key,
        user_agent=user_agent,
        adapter_name=adapter_raw,
        explicit_label=str(explicit_label) if explicit_label else None,
    )
    platform = infer_platform(
        device_key,
        user_agent=user_agent,
        adapter_name=adapter_raw,
    )
    mode = str(validated.get("mode") or env.get("mode") or "all")
    threads = _as_int(env.get("threads"))
    memory_gb = _as_float(env.get("memory"))
    adapter_name = str(adapter.get("adapter") or "CPU only")
    max_buf_bytes = _as_float(adapter.get("maxBufferSize"))
    max_buffer_mib = (
        round(max_buf_bytes / (1024 * 1024), 1)
        if max_buf_bytes is not None
        else _as_float(adapter.get("maxBufferMiB"))
    )

    cpu_tok_s, cpu_gb_s, cpu_prefill = _extract_cpu_metrics(results)
    gpu_ms, gpu_gb_s, gpu_prefill = _extract_gpu_metrics(results)
    mxfp4_r, moe_r, sparse_r, vit_r = _extract_nextgen_ratios(validated)

    return BenchmarkSummary(
        file_name=file_name,
        date=date,
        device_key=device_key,
        device_label=device_label,
        mode=mode,
        threads=threads,
        memory_gb=memory_gb,
        adapter_name=adapter_name,
        max_buffer_mib=max_buffer_mib,
        cpu_decode_tok_s=cpu_tok_s,
        cpu_decode_gb_s=cpu_gb_s,
        cpu_prefill_ms_tok=cpu_prefill,
        gpu_decode_ms=gpu_ms,
        gpu_decode_gb_s=gpu_gb_s,
        gpu_prefill_ms_tok=gpu_prefill,
        nextgen_mxfp4_ratio=mxfp4_r,
        nextgen_moe_ratio=moe_r,
        nextgen_sparse_ratio=sparse_r,
        nextgen_vit_ratio=vit_r,
        platform=platform,
    )


def load_benchmarks(bench_dir: Path) -> list[BenchmarkSummary]:
    """Load, validate, and deterministically sort all *.json files in bench_dir."""
    if not bench_dir.exists():
        return []
    summaries: list[BenchmarkSummary] = []
    for path in sorted(bench_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        summaries.append(normalize_benchmark(raw, file_name=path.name))
    summaries.sort(key=lambda s: (s.date, s.device_key, s.file_name), reverse=True)
    return summaries


def _fmt_num(val: float | None, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def _fmt_pair(
    first: float | None,
    first_unit: str,
    second: float | None,
    second_unit: str,
    digits: int = 1,
) -> str:
    if first is None and second is None:
        return "—"
    parts: list[str] = []
    if first is not None:
        parts.append(f"{first:.{digits}f} {first_unit}")
    if second is not None:
        parts.append(f"{second:.1f} {second_unit}")
    return " / ".join(parts)


def _fmt_nextgen(s: BenchmarkSummary) -> str:
    items = [
        ("MXFP4", s.nextgen_mxfp4_ratio),
        ("MoE", s.nextgen_moe_ratio),
        ("Sparse", s.nextgen_sparse_ratio),
        ("ViT", s.nextgen_vit_ratio),
    ]
    present = [f"{name} {val:.2f}×" for name, val in items if val is not None]
    return ", ".join(present) if present else "—"


def render_markdown(summaries: list[BenchmarkSummary]) -> str:
    """Render deterministic Markdown comparison table for docs/performance.md."""
    lines = [
        "| Date | Device | Mode | CPU Decode | CPU Prefill | GPU 1L Decode | GPU Prefill | Next-gen (GPU÷CPU) | Archive |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        cpu_dec = _fmt_pair(s.cpu_decode_tok_s, "tok/s", s.cpu_decode_gb_s, "GB/s", digits=1)
        cpu_pre = _fmt_num(s.cpu_prefill_ms_tok, " ms/tok", digits=2)
        gpu_dec = _fmt_pair(s.gpu_decode_ms, "ms", s.gpu_decode_gb_s, "GB/s", digits=2)
        gpu_pre = _fmt_num(s.gpu_prefill_ms_tok, " ms/tok", digits=2)
        ng = _fmt_nextgen(s)
        link = f"[{s.file_name}](notes/benchmarks/{s.file_name})"
        lines.append(
            f"| {s.date} | {s.device_label} | `{s.mode}` | {cpu_dec} | {cpu_pre} | {gpu_dec} | {gpu_pre} | {ng} | {link} |"
        )
    if not summaries:
        lines.append("| — | (no benchmark JSON archives yet) | — | — | — | — | — | — | — |")
    return "\n".join(lines)




def render_platform_comparison(summaries: list[BenchmarkSummary]) -> str:
    """Render a cross-platform comparison table (latest run per deviceKey, grouped by platform; T1438)."""
    latest_by_device: dict[str, BenchmarkSummary] = {}
    for s in summaries:
        if s.device_key not in latest_by_device:
            latest_by_device[s.device_key] = s

    rank = {p: i for i, p in enumerate(PLATFORM_ORDER)}
    ordered = sorted(
        latest_by_device.values(),
        key=lambda s: (rank.get(s.platform, len(PLATFORM_ORDER)), s.device_label.lower(), s.device_key),
    )

    lines = [
        "| Platform | Device | GPU Adapter | Threads / RAM | CPU Decode | GPU 1L Decode | Next-gen (GPU÷CPU) | Date |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in ordered:
        hw_parts: list[str] = []
        if s.threads is not None:
            hw_parts.append(f"{s.threads}c")
        if s.memory_gb is not None:
            hw_parts.append(f"{s.memory_gb:g} GB")
        hw = " / ".join(hw_parts) if hw_parts else "—"
        cpu_dec = _fmt_pair(s.cpu_decode_tok_s, "tok/s", s.cpu_decode_gb_s, "GB/s", digits=1)
        gpu_dec = _fmt_pair(s.gpu_decode_ms, "ms", s.gpu_decode_gb_s, "GB/s", digits=2)
        ng = _fmt_nextgen(s)
        lines.append(
            f"| {s.platform} | {s.device_label} | {s.adapter_name} | {hw} | {cpu_dec} | {gpu_dec} | {ng} | {s.date} |"
        )
    if not ordered:
        lines.append("| — | (no device archives) | — | — | — | — | — | — |")
    return "\n".join(lines)


def sync_markdown_file(doc_path: Path, table_md: str, *, check: bool) -> bool:
    """Update or check the auto-generated marker block inside doc_path.

    Returns True when up-to-date (or updated in write mode), False on drift in check mode.
    """
    text = doc_path.read_text(encoding="utf-8")
    start_idx = text.find(START_MARKER)
    end_idx = text.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"{doc_path}: missing {START_MARKER} ... {END_MARKER} marker block"
        )
    replacement = f"{START_MARKER}\n{table_md}\n{END_MARKER}"
    updated = text[:start_idx] + replacement + text[end_idx + len(END_MARKER) :]
    if check:
        return updated == text
    doc_path.write_text(updated, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate docs/notes/benchmarks/*.json and sync docs/performance.md"
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=DEFAULT_BENCH_DIR,
        help="Directory containing benchmark *.json archives",
    )
    parser.add_argument(
        "--doc",
        type=Path,
        default=DEFAULT_DOC_PATH,
        help="Markdown file containing BENCHMARK_TABLE markers",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if docs/performance.md is out of sync",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write the generated comparison table into --doc",
    )
    parser.add_argument(
        "--platform-comparison",
        action="store_true",
        help="Print cross-platform (Android Xiaomi 13T Pro / Windows / macOS / iOS) comparison table",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print generated Markdown table to stdout",
    )
    args = parser.parse_args(argv)

    summaries = load_benchmarks(args.bench_dir)
    table_md = render_markdown(summaries)

    if args.platform_comparison:
        print(render_platform_comparison(summaries))
        if not args.write and not args.check:
            return 0

    if args.stdout:
        print(table_md)

    if args.check:
        ok = sync_markdown_file(args.doc, table_md, check=True)
        if not ok:
            print(
                f"summarize_benchmarks: DRIFT detected in {args.doc}; "
                "run `python3 scripts/summarize_benchmarks.py --write`",
                file=sys.stderr,
            )
            return 1
        print(f"summarize_benchmarks: ok ({len(summaries)} benchmark archive(s) in sync)")
        return 0

    if args.write or not args.stdout:
        sync_markdown_file(args.doc, table_md, check=False)
        print(f"summarize_benchmarks: updated {args.doc} ({len(summaries)} archive(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
