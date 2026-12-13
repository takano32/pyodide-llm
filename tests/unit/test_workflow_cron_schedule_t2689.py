"""T2689: Audit nightly and weekly cron schedules across .github/workflows/*.yml
for valid 5-field UTC cron syntax, avoidance of :00 top-of-hour congestion,
no duplicate (minute, hour) collisions, and minimum staggering separation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

if str(ROOT / "scripts" / "ci") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import check_workflows

_FIELD_BOUNDS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day_of_month", 1, 31),
    ("month", 1, 12),
    ("day_of_week", 0, 7),
)
_ATOM_RE = re.compile(r"^(\*|\d+(?:-\d+)?)(?:/(\d+))?$")


def _validate_cron_field(field: str, name: str, lo: int, hi: int) -> None:
    parts = field.split(",")
    assert parts, f"Empty cron {name} field"
    for part in parts:
        match = _ATOM_RE.match(part)
        assert match is not None, f"Invalid cron {name} token: {part!r}"
        base, step_str = match.group(1), match.group(2)
        if step_str is not None:
            step = int(step_str)
            assert step > 0, f"Cron {name} step must be > 0: {part!r}"
        if base != "*":
            if "-" in base:
                start_s, end_s = base.split("-", 1)
                start, end = int(start_s), int(end_s)
                assert lo <= start <= end <= hi, f"Cron {name} range out of bounds [{lo}..{hi}]: {part!r}"
            else:
                val = int(base)
                assert lo <= val <= hi, f"Cron {name} value out of bounds [{lo}..{hi}]: {part!r}"


def _collect_schedules() -> list[tuple[str, str]]:
    schedules: list[tuple[str, str]] = []
    for wf_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        triggers: Any = data.get("on") if "on" in data else data.get(True)
        if not isinstance(triggers, dict) or "schedule" not in triggers:
            continue
        entries = triggers["schedule"]
        assert isinstance(entries, list) and entries, f"{wf_path.name}: schedule must be a non-empty list"
        for entry in entries:
            assert isinstance(entry, dict) and isinstance(entry.get("cron"), str), (
                f"{wf_path.name}: each schedule item must have a string 'cron'"
            )
            schedules.append((wf_path.name, entry["cron"].strip()))
    return schedules


def test_all_workflow_crons_are_valid_5_field_utc_expressions() -> None:
    schedules = _collect_schedules()
    assert len(schedules) >= 5, f"Expected at least 5 scheduled workflows, found {len(schedules)}"

    for wf_name, expr in schedules:
        fields = expr.split()
        assert len(fields) == 5, f"{wf_name}: cron must have 5 fields, got {expr!r}"
        for field_val, (field_name, lo, hi) in zip(fields, _FIELD_BOUNDS, strict=True):
            _validate_cron_field(field_val, f"{wf_name}.{field_name}", lo, hi)


def test_scheduled_workflows_avoid_top_of_hour_congestion() -> None:
    schedules = _collect_schedules()
    for wf_name, expr in schedules:
        minute_field = expr.split()[0]
        assert minute_field.isdigit(), f"{wf_name}: expected pinned integer minute, got {minute_field!r}"
        minute = int(minute_field)
        assert minute != 0, f"{wf_name}: avoid :00 top-of-hour GitHub Actions congestion ({expr!r})"


def test_no_duplicate_minute_hour_collisions_across_workflows() -> None:
    schedules = _collect_schedules()
    seen: dict[tuple[int, int], str] = {}
    for wf_name, expr in schedules:
        minute_s, hour_s, *_ = expr.split()
        assert minute_s.isdigit() and hour_s.isdigit(), f"{wf_name}: expected pinned minute/hour, got {expr!r}"
        slot = (int(minute_s), int(hour_s))
        assert slot not in seen, (
            f"Duplicate cron (minute, hour) slot {slot} between {seen[slot]} and {wf_name}"
        )
        seen[slot] = wf_name


def test_same_day_schedules_are_staggered_by_at_least_15_minutes() -> None:
    schedules = _collect_schedules()
    # Expand each schedule into (weekday, minutes_since_midnight) for days 0..6
    by_day: dict[int, list[tuple[int, str, str]]] = {d: [] for d in range(7)}
    for wf_name, expr in schedules:
        minute_s, hour_s, _dom, _mon, dow_s = expr.split()
        total_min = int(hour_s) * 60 + int(minute_s)
        days = range(7) if dow_s == "*" else [int(d) % 7 for d in dow_s.split(",")]
        for day in days:
            by_day[day].append((total_min, wf_name, expr))

    for day, items in by_day.items():
        items.sort()
        for (m1, wf1, e1), (m2, wf2, e2) in zip(items, items[1:], strict=False):
            gap = m2 - m1
            assert gap >= 15, (
                f"Day {day}: {wf1} ({e1}) and {wf2} ({e2}) are only {gap} min apart (< 15 min)"
            )


def test_workflows_directory_passes_strict_audit() -> None:
    counts = check_workflows.audit_workflows(WORKFLOWS_DIR, strict=True)
    assert len(counts) >= 15
