#!/usr/bin/env python3
"""One-command local preflight verification gate (T1408, T3154.1.1).

Runs the 9 core pre-push verification gates in order with per-step timing
and a final summary table:
  1. types              (`npm run types`)
  2. silent-check       (`node tests/checks/silent-check.ts`)
  3. workflows-check    (`npm exec -- node tests/checks/workflows-check.ts`)
  4. ledger             (`python3 tests/ledger.py --check && python3 scripts/gen_changelog.py --check`)
  5. task-ledger-check  (`node tests/contracts/task-ledger-check.ts`)
  6. python-ts-boundary (`python3 -m pytest tests/unit/test_python_ts_boundary.py tests/unit/test_python_ts_boundary_audit_t2697.py -q`)
  7. validate_wgsl      (`python3 scripts/validate_wgsl.py`)
  8. build              (`npm run build`)
  9. dist-check         (`npm exec -- node tests/checks/dist-check.ts`)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GateStep:
    name: str
    commands: tuple[tuple[str, ...], ...]


DEFAULT_STEPS: tuple[GateStep, ...] = (
    GateStep("types", (("npm", "run", "types"),)),
    GateStep("silent-check", (("node", "tests/checks/silent-check.ts"),)),
    GateStep("workflows-check", (("npm", "exec", "--", "node", "tests/checks/workflows-check.ts"),)),
    GateStep(
        "ledger",
        (
            (sys.executable, "tests/ledger.py", "--check"),
            (sys.executable, "scripts/gen_changelog.py", "--check"),
        ),
    ),
    GateStep("task-ledger-check", (("node", "tests/contracts/task-ledger-check.ts"),)),
    GateStep(
        "python-ts-boundary",
        (
            (
                sys.executable,
                "-m",
                "pytest",
                "tests/unit/test_python_ts_boundary.py",
                "tests/unit/test_python_ts_boundary_audit_t2697.py",
                "-q",
            ),
        ),
    ),
    GateStep("validate_wgsl", ((sys.executable, "scripts/validate_wgsl.py"),)),
    GateStep("build", (("npm", "run", "build"),)),
    GateStep("dist-check", (("npm", "exec", "--", "node", "tests/checks/dist-check.ts"),)),
)


@dataclass(frozen=True)
class StepResult:
    name: str
    ok: bool
    elapsed_s: float
    returncode: int


def select_steps(
    only: list[str] | None = None,
    skip: list[str] | None = None,
) -> list[GateStep]:
    """Filter DEFAULT_STEPS by --only and --skip step names."""
    valid = {s.name for s in DEFAULT_STEPS}
    only_set = set(only or [])
    skip_set = set(skip or [])
    unknown = (only_set | skip_set) - valid
    if unknown:
        raise ValueError(f"Unknown preflight step(s): {', '.join(sorted(unknown))}")
    steps = [s for s in DEFAULT_STEPS if (not only_set or s.name in only_set) and s.name not in skip_set]
    return steps


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    extra_bins = [
        str(REPO_ROOT / ".tmp" / "node26" / "bin"),
        str(REPO_ROOT / ".venv" / "bin"),
    ]
    existing = [p for p in extra_bins if Path(p).is_dir()]
    if existing:
        env["PATH"] = os.pathsep.join([*existing, env.get("PATH", "")])
    return env


def run_step(step: GateStep, *, cwd: Path = REPO_ROOT, dry_run: bool = False) -> StepResult:
    t0 = time.perf_counter()
    if dry_run:
        return StepResult(step.name, True, 0.0, 0)
    env = _build_env()
    for cmd in step.commands:
        proc = subprocess.run(cmd, cwd=cwd, env=env)
        if proc.returncode != 0:
            return StepResult(step.name, False, round(time.perf_counter() - t0, 2), proc.returncode)
    return StepResult(step.name, True, round(time.perf_counter() - t0, 2), 0)


def format_results_table(results: list[StepResult]) -> str:
    lines = ["", "| Step | Status | Elapsed |", "| --- | --- | ---: |"]
    for res in results:
        status = "PASS" if res.ok else f"FAIL (exit {res.returncode})"
        lines.append(f"| {res.name} | {status} | {res.elapsed_s:.2f}s |")
    total = sum(r.elapsed_s for r in results)
    overall = "PASS" if all(r.ok for r in results) else "FAIL"
    lines.append(f"| **Total** | **{overall}** | **{total:.2f}s** |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local preflight verification gates.")
    parser.add_argument("--only", action="append", default=[], help="Run only named step(s)")
    parser.add_argument("--skip", action="append", default=[], help="Skip named step(s)")
    parser.add_argument("--dry-run", action="store_true", help="Print selected steps without executing")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")
    parser.add_argument("--keep-going", action="store_true", help="Continue running remaining steps after a failure")
    args = parser.parse_args(argv)

    try:
        steps = select_steps(only=args.only, skip=args.skip)
    except ValueError as exc:
        print(f"preflight: {exc}", file=sys.stderr)
        return 2

    results: list[StepResult] = []
    for step in steps:
        if not args.as_json:
            print(f"==> preflight: {step.name}")
        res = run_step(step, dry_run=args.dry_run)
        results.append(res)
        if not res.ok and not args.keep_going:
            break

    if args.as_json:
        print(json.dumps({"ok": all(r.ok for r in results), "steps": [asdict(r) for r in results]}, indent=2))
    else:
        print(format_results_table(results))

    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
