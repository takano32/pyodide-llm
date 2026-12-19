"""Unit tests for T3154.1.1 preflight_check.py gate registration and failure propagation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import scripts.preflight_check as preflight


def test_fast_preflight_gates_registered_in_default_steps() -> None:
    by_name = {step.name: step for step in preflight.DEFAULT_STEPS}

    assert "python-ts-boundary" in by_name
    boundary_cmd = by_name["python-ts-boundary"].commands[0]
    assert boundary_cmd[1:] == (
        "-m",
        "pytest",
        "tests/unit/test_python_ts_boundary.py",
        "tests/unit/test_python_ts_boundary_audit_t2697.py",
        "-q",
    )

    assert "task-ledger-check" in by_name
    assert by_name["task-ledger-check"].commands == (
        ("node", "tests/contracts/task-ledger-check.ts"),
    )

    assert "silent-check" in by_name
    assert by_name["silent-check"].commands == (
        ("node", "tests/checks/silent-check.ts"),
    )


def test_run_step_propagates_nonzero_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run(cmd: tuple[str, ...], **kwargs: Any) -> SimpleNamespace:
        calls.append(tuple(cmd))
        rc = 2 if len(calls) == 1 else 0
        return SimpleNamespace(args=cmd, returncode=rc)

    monkeypatch.setattr(preflight, "subprocess", SimpleNamespace(run=fake_run))

    step = preflight.GateStep(
        "ledger",
        (
            ("python3", "tests/ledger.py", "--check"),
            ("python3", "scripts/gen_changelog.py", "--check"),
        ),
    )
    res = preflight.run_step(step, cwd=Path("."))
    assert res.ok is False
    assert res.returncode == 2
    assert len(calls) == 1


def test_main_stops_on_first_failure_by_default(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    executed: list[tuple[str, ...]] = []

    def fake_run(cmd: tuple[str, ...], **kwargs: Any) -> SimpleNamespace:
        executed.append(tuple(cmd))
        rc = 1 if any("task-ledger-check.ts" in arg for arg in cmd) else 0
        return SimpleNamespace(args=cmd, returncode=rc)

    monkeypatch.setattr(preflight, "subprocess", SimpleNamespace(run=fake_run))

    rc = preflight.main(
        [
            "--only",
            "silent-check",
            "--only",
            "task-ledger-check",
            "--only",
            "python-ts-boundary",
            "--json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert [s["name"] for s in payload["steps"]] == ["silent-check", "task-ledger-check"]
    assert payload["steps"][0]["ok"] is True
    assert payload["steps"][1]["ok"] is False
    assert payload["steps"][1]["returncode"] == 1
    assert len(executed) == 2


def test_main_keep_going_runs_remaining_gates_and_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    executed: list[tuple[str, ...]] = []

    def fake_run(cmd: tuple[str, ...], **kwargs: Any) -> SimpleNamespace:
        executed.append(tuple(cmd))
        rc = 3 if any("silent-check.ts" in arg for arg in cmd) else 0
        return SimpleNamespace(args=cmd, returncode=rc)

    monkeypatch.setattr(preflight, "subprocess", SimpleNamespace(run=fake_run))

    rc = preflight.main(
        [
            "--only",
            "silent-check",
            "--only",
            "task-ledger-check",
            "--only",
            "python-ts-boundary",
            "--keep-going",
            "--json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert [s["name"] for s in payload["steps"]] == [
        "silent-check",
        "task-ledger-check",
        "python-ts-boundary",
    ]
    assert [s["ok"] for s in payload["steps"]] == [False, True, True]
    assert payload["steps"][0]["returncode"] == 3
    assert len(executed) == 3


def test_main_all_passing_returns_zero_and_unknown_step_returns_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_run(cmd: tuple[str, ...], **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(args=cmd, returncode=0)

    monkeypatch.setattr(preflight, "subprocess", SimpleNamespace(run=fake_run))

    rc = preflight.main(["--only", "python-ts-boundary", "--only", "task-ledger-check", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert [s["name"] for s in payload["steps"]] == ["task-ledger-check", "python-ts-boundary"]

    bad_rc = preflight.main(["--only", "does-not-exist"])
    assert bad_rc == 2
    assert "Unknown preflight step" in capsys.readouterr().err
