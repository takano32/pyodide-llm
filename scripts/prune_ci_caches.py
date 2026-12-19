#!/usr/bin/env python3
"""GitHub Actions cache pruning helper for the 10 GiB repo cap (T1410).

Identifies obsolete `models-v1-` / `models-v2-` (and unversioned legacy `models-`)
caches plus oldest excess entries above a configurable soft ceiling (default 8 GiB),
and deletes them via `gh api` when `--apply` is specified.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, cast

OBSOLETE_PREFIXES: tuple[str, ...] = (
    "models-v1-",
    "models-v2-",
    "models-Linux-",
    "models-macOS-",
    "models-Windows-",
)
DEFAULT_SOFT_CAP_BYTES = 8 * 1024**3  # 8 GiB soft cap under GitHub's 10 GiB hard limit
GITHUB_HARD_CAP_BYTES = 10 * 1024**3


@dataclass(frozen=True)
class CacheEntry:
    cache_id: int
    key: str
    size_in_bytes: int
    last_accessed_at: str
    created_at: str


@dataclass(frozen=True)
class PrunePlan:
    to_delete: tuple[CacheEntry, ...]
    to_keep: tuple[CacheEntry, ...]
    total_before_bytes: int
    reclaimed_bytes: int
    total_after_bytes: int


def _family_prefix(key: str) -> str:
    parts = key.split("-")
    if len(parts) >= 2 and parts[1].startswith("v") and parts[1][1:].isdigit():
        return f"{parts[0]}-{parts[1]}-"
    return f"{parts[0]}-"


def plan_cache_pruning(
    entries: list[CacheEntry],
    *,
    obsolete_prefixes: tuple[str, ...] = OBSOLETE_PREFIXES,
    soft_cap_bytes: int = DEFAULT_SOFT_CAP_BYTES,
    min_keep_per_family: int = 1,
) -> PrunePlan:
    """Select obsolete and oldest excess cache entries to delete."""
    to_delete: list[CacheEntry] = []
    remaining: list[CacheEntry] = []

    for entry in entries:
        if entry.key.startswith(obsolete_prefixes):
            to_delete.append(entry)
        else:
            remaining.append(entry)

    # Sort remaining oldest-accessed first for soft-cap eviction
    remaining.sort(key=lambda e: (e.last_accessed_at, e.created_at, e.cache_id))
    family_counts: dict[str, int] = {}
    for entry in remaining:
        fam = _family_prefix(entry.key)
        family_counts[fam] = family_counts.get(fam, 0) + 1

    kept: list[CacheEntry] = []
    running_total = sum(e.size_in_bytes for e in remaining)
    for entry in remaining:
        fam = _family_prefix(entry.key)
        if running_total > soft_cap_bytes and family_counts[fam] > min_keep_per_family:
            to_delete.append(entry)
            family_counts[fam] -= 1
            running_total -= entry.size_in_bytes
        else:
            kept.append(entry)

    total_before = sum(e.size_in_bytes for e in entries)
    reclaimed = sum(e.size_in_bytes for e in to_delete)
    return PrunePlan(
        to_delete=tuple(to_delete),
        to_keep=tuple(kept),
        total_before_bytes=total_before,
        reclaimed_bytes=reclaimed,
        total_after_bytes=total_before - reclaimed,
    )


def _fmt_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


def format_prune_plan_markdown(plan: PrunePlan, *, applied: bool = False) -> str:
    mode = "APPLIED" if applied else "DRY-RUN"
    lines = [
        f"## GitHub Actions Cache Prune Plan ({mode})",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total before | {_fmt_mib(plan.total_before_bytes)} |",
        f"| Reclaimed ({len(plan.to_delete)} entries) | {_fmt_mib(plan.reclaimed_bytes)} |",
        f"| Remaining ({len(plan.to_keep)} entries) | {_fmt_mib(plan.total_after_bytes)} |",
        f"| GitHub hard limit | {_fmt_mib(GITHUB_HARD_CAP_BYTES)} |",
    ]
    if plan.to_delete:
        lines.extend(["", "| Cache ID | Key | Size | Last Accessed |", "| ---: | --- | ---: | --- |"])
        lines.extend(f"| {e.cache_id} | `{e.key}` | {_fmt_mib(e.size_in_bytes)} | {e.last_accessed_at} |" for e in plan.to_delete)
    return "\n".join(lines) + "\n"


def _fetch_caches(repo: str) -> list[CacheEntry]:
    proc = subprocess.run(
        ["gh", "api", f"repos/{repo}/actions/caches?per_page=100", "--paginate"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload: Any = json.loads(proc.stdout)
    raw_list: list[dict[str, Any]] = (
        cast(list[dict[str, Any]], cast(dict[str, Any], payload).get("actions_caches", []))
        if isinstance(payload, dict)
        else []
    )
    return [
        CacheEntry(
            cache_id=int(item["id"]),
            key=str(item["key"]),
            size_in_bytes=int(item.get("size_in_bytes", 0)),
            last_accessed_at=str(item.get("last_accessed_at", "")),
            created_at=str(item.get("created_at", "")),
        )
        for item in raw_list
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune obsolete GitHub Actions caches (T1410).")
    parser.add_argument("--repo", default="{owner}/{repo}", help="GitHub owner/repo")
    parser.add_argument("--soft-cap-gib", type=float, default=8.0, help="Soft cap in GiB (default: 8.0)")
    parser.add_argument("--apply", action="store_true", help="Actually delete selected caches via gh api")
    args = parser.parse_args(argv)

    entries = _fetch_caches(args.repo)
    plan = plan_cache_pruning(entries, soft_cap_bytes=int(args.soft_cap_gib * (1024**3)))
    if args.apply:
        for entry in plan.to_delete:
            subprocess.run(
                ["gh", "api", "-X", "DELETE", f"repos/{args.repo}/actions/caches/{entry.cache_id}"],
                check=True,
            )
    sys.stdout.write(format_prune_plan_markdown(plan, applied=args.apply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
