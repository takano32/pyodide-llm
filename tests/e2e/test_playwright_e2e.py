"""T976.2: Playwright Python browser E2E suite (chromium / firefox / webkit)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.e2e.harness import BROWSERS, browser_launch_options, serve_coi_directory

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_browser_launch_matrix_config(browser_name: str) -> None:
    opts = browser_launch_options(browser_name, webgpu=(browser_name == "chromium"))
    assert opts["headless"] is True
    if browser_name == "chromium":
        assert "--enable-unsafe-webgpu" in opts["args"]


def test_playwright_smoke_page_if_installed(tmp_path: Path) -> None:
    pw = pytest.importorskip("playwright.sync_api")
    (tmp_path / "index.html").write_text("<!doctype html><title>pyodide-llm-e2e</title><h1>ok</h1>", encoding="utf-8")
    with serve_coi_directory(tmp_path) as base_url:
        with pw.sync_playwright() as p:
            try:
                browser = p.chromium.launch(**browser_launch_options("chromium"))
            except Exception as exc:  # pragma: no cover - headless sandbox without browser binary
                pytest.skip(f"Playwright chromium binary unavailable: {exc}")
                return
            try:
                page = browser.new_page()
                page.goto(base_url)
                assert page.title() == "pyodide-llm-e2e"
                assert page.evaluate("window.crossOriginIsolated") is True
            finally:
                browser.close()
