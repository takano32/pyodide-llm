"""tests/unit/test_locale_timezone_t2686.py (T2686): Verify locale and timezone independence across core Python/JS scripts and utilities."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _installed_locales() -> set[str]:
    locale_bin = shutil.which("locale")
    if not locale_bin:
        return set()
    proc = subprocess.run([locale_bin, "-a"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return set()
    return {line.strip().lower() for line in proc.stdout.splitlines() if line.strip()}


def _build_env(
    *,
    lc_all: str,
    tz: str,
    strict_ascii_python: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    env["LC_ALL"] = lc_all
    env["LANG"] = lc_all
    env["TZ"] = tz
    if strict_ascii_python:
        env["PYTHONCOERCECLOCALE"] = "0"
        env["PYTHONUTF8"] = "0"
    else:
        env.pop("PYTHONCOERCECLOCALE", None)
        env.pop("PYTHONUTF8", None)
    return env


def _locale_tz_profiles() -> list[tuple[str, dict[str, str]]]:
    profiles: list[tuple[str, dict[str, str]]] = [
        ("C+UTC+strict-ascii", _build_env(lc_all="C", tz="UTC", strict_ascii_python=True)),
        ("C.UTF-8+Asia/Tokyo", _build_env(lc_all="C.UTF-8", tz="Asia/Tokyo")),
    ]
    installed = _installed_locales()
    if "ja_jp.utf8" in installed or "ja_jp.utf-8" in installed:
        profiles.append(("ja_JP.UTF-8+Asia/Tokyo", _build_env(lc_all="ja_JP.UTF-8", tz="Asia/Tokyo")))
    return profiles


def _run_cmd(cmd: list[str], env: dict[str, str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


@pytest.mark.parametrize(
    "script_args",
    [
        ["scripts/python_facts.py", "--check"],
        ["scripts/gen_changelog.py", "--check"],
        ["tests/ledger.py", "--check"],
        ["scripts/verify_catalog.py"],
        ["scripts/build_catalog_split.py", "--check"],
    ],
    ids=[
        "python_facts",
        "gen_changelog",
        "ledger",
        "verify_catalog",
        "build_catalog_split",
    ],
)
def test_core_python_checks_are_locale_and_timezone_independent(script_args: list[str]) -> None:
    cmd = [sys.executable, *script_args]
    outputs: dict[str, tuple[int, str, str]] = {}
    for label, env in _locale_tz_profiles():
        outputs[label] = _run_cmd(cmd, env)

    baseline_label, baseline_result = next(iter(outputs.items()))
    rc, stdout, stderr = baseline_result
    assert rc == 0, f"{script_args} failed under {baseline_label}: stderr={stderr!r}"
    assert stdout.strip() != "", f"{script_args} produced empty stdout under {baseline_label}"

    for label, result in outputs.items():
        assert result == baseline_result, (
            f"{script_args} output drifted between {baseline_label} and {label}: "
            f"{baseline_result!r} != {result!r}"
        )


def test_build_models_facts_json_is_locale_and_timezone_independent() -> None:
    cmd = [sys.executable, "scripts/build_models_facts.py", "--json"]
    outputs: list[tuple[str, tuple[int, str, str]]] = [
        (label, _run_cmd(cmd, env)) for label, env in _locale_tz_profiles()
    ]
    baseline_label, (rc0, out0, err0) = outputs[0]
    assert rc0 == 0, f"build_models_facts --json failed under {baseline_label}: {err0}"
    parsed = json.loads(out0)
    assert parsed["totalModels"] > 100
    assert parsed["japaneseCount"] > 0

    for label, result in outputs[1:]:
        assert result == (rc0, out0, err0), f"build_models_facts --json drifted under {label}"


def test_utf8_file_reading_and_sorting_are_deterministic_under_strict_c_locale(
    tmp_path: Path,
) -> None:
    sample_files = {
        "z_ja.txt": "日本語テスト\n",
        "A_ascii.txt": "ASCII line\n",
        "a_lower.txt": "lowercase line\n",
        "01_digits.txt": "数字 123\n",
    }
    for name, content in sample_files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")

    probe = (
        "import json, sys; from pathlib import Path; "
        "root = Path(sys.argv[1]); "
        "items = [(p.name, p.read_text(encoding='utf-8')) for p in sorted(root.iterdir(), key=lambda p: p.name)]; "
        "print(json.dumps(items, ensure_ascii=True))"
    )
    results = [
        (label, _run_cmd([sys.executable, "-c", probe, str(tmp_path)], env))
        for label, env in _locale_tz_profiles()
    ]

    baseline_label, (rc0, out0, err0) = results[0]
    assert rc0 == 0, f"UTF-8 probe failed under {baseline_label}: {err0}"
    decoded = json.loads(out0)
    assert [name for name, _ in decoded] == [
        "01_digits.txt",
        "A_ascii.txt",
        "a_lower.txt",
        "z_ja.txt",
    ]
    for label, result in results[1:]:
        assert result == (rc0, out0, err0), f"UTF-8 read/sort drifted under {label}"


def test_node_catalog_and_prompt_utilities_respect_locale_and_timezone() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available in PATH")

    js_probe = (
        'import { PICKER_MODELS } from "./src/models/picker-meta.ts"; '
        'import { entryOf } from "./src/models/listed.ts"; '
        'import { memoryWarning } from "./src/models/memory.ts"; '
        'import { filled } from "./src/models/filled.ts"; '
        'const fixed = new Date("2026-06-15T20:00:00Z"); '
        'const m = entryOf("hf-qwen3-30b-a3b-q2"); '
        "console.log(JSON.stringify({"
        "  count: PICKER_MODELS.length,"
        "  firstFive: PICKER_MODELS.slice(0, 5).map((x) => x.id),"
        "  warn: m ? memoryWarning(m, 8, true) : null,"
        '  promptOnly: filled("User: {prompt}", "こんにちは"),'
        '  formattedDate: filled("{date:%Y-%m-%d}", "", fixed),'
        "}));"
    )

    rc_utc, out_utc, err_utc = _run_cmd(
        [node_bin, "-e", js_probe],
        _build_env(lc_all="C", tz="UTC"),
    )
    rc_jst, out_jst, err_jst = _run_cmd(
        [node_bin, "-e", js_probe],
        _build_env(lc_all="C.UTF-8", tz="Asia/Tokyo"),
    )

    assert rc_utc == 0, f"node probe failed under C+UTC: {err_utc}"
    assert rc_jst == 0, f"node probe failed under C.UTF-8+Asia/Tokyo: {err_jst}"

    data_utc = json.loads(out_utc)
    data_jst = json.loads(out_jst)

    # Catalog ordering, count, memory warning formatting, and UTF-8 prompt rendering are locale/TZ-independent
    assert data_utc["count"] == data_jst["count"] > 100
    assert data_utc["firstFive"] == data_jst["firstFive"]
    assert data_utc["warn"] == data_jst["warn"]
    assert "12,400 MB" in data_utc["warn"]
    assert data_utc["promptOnly"] == data_jst["promptOnly"] == "User: こんにちは"

    # Explicit {date:%Y-%m-%d} template expansion reflects the active timezone boundary deterministically
    assert data_utc["formattedDate"] == "2026-06-15"
    assert data_jst["formattedDate"] == "2026-06-16"
