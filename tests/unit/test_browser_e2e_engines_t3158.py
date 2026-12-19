"""Unit contract tests for 3-engine (--browser chromium|firefox|webkit) E2E scripts (T3158.3.1, T3158.3.2)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BROWSER_ENGINE_HELPER = ROOT / "tests" / "lib" / "browser-engine.ts"
TARGET_SCRIPTS = (
    # T3158.3.1
    "tests/browser/coi-off-in-browser.ts",
    "tests/browser/offline-in-browser.ts",
    "tests/browser/history-in-browser.ts",
    "tests/browser/multitab-e2e.ts",
    "tests/browser/weblock-crash-release-e2e.ts",
    # T3158.3.2
    "tests/browser/branches-templates-e2e.ts",
    "tests/browser/decide-e2e.ts",
    "tests/browser/i18n-shortcuts-e2e.ts",
    "tests/browser/local-mirror-e2e.ts",
    "tests/browser/multimodal-ux-e2e.ts",
)
REQUIRED_ENGINES = ("chromium", "firefox", "webkit")


def test_browser_engine_helper_defines_all_three_engines() -> None:
    assert BROWSER_ENGINE_HELPER.is_file(), f"missing helper: {BROWSER_ENGINE_HELPER}"
    text = BROWSER_ENGINE_HELPER.read_text(encoding="utf-8")
    assert "--browser" in text
    for engine in REQUIRED_ENGINES:
        assert f"playwright.{engine}" in text, f"helper must dispatch playwright.{engine}"
    assert "parseBrowserTargets" in text
    assert "launchOptionsFor" in text


@pytest.mark.parametrize("rel_path", TARGET_SCRIPTS)
def test_target_e2e_script_supports_three_engines_without_hardcoded_chromium_launch(rel_path: str) -> None:
    path = ROOT / rel_path
    assert path.is_file(), f"missing E2E script: {rel_path}"
    text = path.read_text(encoding="utf-8")

    assert "--browser" in text, f"{rel_path} must document/support --browser"
    for engine in REQUIRED_ENGINES:
        assert engine in text, f"{rel_path} must reference {engine}"
    assert "parseBrowserTargets" in text, f"{rel_path} must parse --browser via parseBrowserTargets"
    assert "target.browserType.launch" in text, f"{rel_path} must launch via target.browserType"

    # Must not hardcode unconditional chromium.launch / chromium.launchPersistentContext
    assert not re.search(r"\bplaywright\.chromium\.launch(?:PersistentContext)?\s*\(", text), (
        f"{rel_path} must not hardcode playwright.chromium.launch*"
    )
    assert not re.search(r"\bchromium\.launch(?:PersistentContext)?\s*\(", text), (
        f"{rel_path} must not hardcode chromium.launch*"
    )


def test_ts_strict_hygiene_no_any_non_null_or_casts() -> None:
    files = [*TARGET_SCRIPTS, "tests/lib/browser-engine.ts"]
    script = f"""
import fs from "node:fs";
import {{ anys, lookedAway }} from "./tests/types.ts";
const files = {json.dumps(files)};
const results = files.map((file) => {{
  const text = fs.readFileSync(file, "utf8");
  return {{ file, ...anys(text, file), ...lookedAway(text) }};
}});
console.log(JSON.stringify(results));
"""
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    rows = json.loads(proc.stdout)
    for row in rows:
        assert row["any"] == 0, f"{row['file']} must have 0 `any`, got {row['any']}"
        assert row["off"] == 0, f"{row['file']} must have 0 @ts-expect-error/@ts-ignore, got {row['off']}"
        assert row["sure"] == 0, f"{row['file']} must have 0 non-null assertions (!), got {row['sure']}"
        assert row["cast"] == 0, f"{row['file']} must have 0 type casts (as T), got {row['cast']}"


def test_parse_browser_targets_cli_behavior() -> None:
    script = """
import { launchOptionsFor, parseBrowserTargets } from "./tests/lib/browser-engine.ts";
const cases = {
  defaultArg: parseBrowserTargets([]).map((t) => ({ name: t.name, engine: t.engine })),
  flagFirefox: parseBrowserTargets(["--browser", "firefox"], { chromiumArgs: ["--enable-unsafe-webgpu"] }).map((t) => ({
    name: t.name,
    engine: t.engine,
    args: launchOptionsFor(t).args ?? [],
  })),
  eqWebkit: parseBrowserTargets(["--browser=webkit"], { chromiumArgs: ["--enable-unsafe-webgpu"] }).map((t) => ({
    name: t.name,
    engine: t.engine,
    args: launchOptionsFor(t).args ?? [],
  })),
  flagChromium: parseBrowserTargets(["--browser", "chromium"], { chromiumArgs: ["--enable-unsafe-webgpu"] }).map((t) => ({
    name: t.name,
    engine: t.engine,
    args: launchOptionsFor(t).args ?? [],
  })),
  allEngines: parseBrowserTargets(["--browser", "all"]).map((t) => t.engine),
  positional: parseBrowserTargets(["webkit"]).map((t) => t.engine),
};
let rejectedInvalid = false;
try {
  parseBrowserTargets(["--browser", "invalid-engine"]);
} catch (err) {
  rejectedInvalid = err instanceof Error && /Unsupported --browser/.test(err.message);
}
console.log(JSON.stringify({ ...cases, rejectedInvalid }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module"],
        input=script,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["defaultArg"] == [{"name": "chromium", "engine": "chromium"}]
    assert data["flagFirefox"] == [{"name": "firefox", "engine": "firefox", "args": []}]
    assert data["eqWebkit"] == [{"name": "webkit", "engine": "webkit", "args": []}]
    assert data["flagChromium"] == [
        {"name": "chromium", "engine": "chromium", "args": ["--enable-unsafe-webgpu"]}
    ]
    assert data["allEngines"] == ["chromium", "firefox", "webkit"]
    assert data["positional"] == ["webkit"]
    assert data["rejectedInvalid"] is True
