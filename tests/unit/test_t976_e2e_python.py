"""T976 verification: COI server headers, 3-browser matrix, and GPU step harness."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from tests.e2e.harness import BROWSERS, browser_launch_options, serve_coi_directory, verify_gpu_check_steps


def test_t976_1_coi_server_and_gpu_step_harness(tmp_path: Path) -> None:
    (tmp_path / "probe.txt").write_text("coi-ok", encoding="utf-8")
    with serve_coi_directory(tmp_path) as url:
        with urllib.request.urlopen(f"{url}/probe.txt", timeout=5) as resp:
            assert resp.status == 200
            assert resp.read().decode("utf-8") == "coi-ok"
            assert resp.headers.get("Cross-Origin-Opener-Policy") == "same-origin"
            assert resp.headers.get("Cross-Origin-Embedder-Policy") == "require-corp"

    ref = np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float32)
    ok = verify_gpu_check_steps([ref + 1e-5, ref - 1e-5], [ref, ref], tolerance=1e-3)
    assert ok["ok"] is True and ok["steps"] == 2
    bad = verify_gpu_check_steps([ref + 0.5], [ref], tolerance=1e-3)
    assert bad["ok"] is False


def test_t976_3_three_browser_ci_matrix() -> None:
    assert BROWSERS == ("chromium", "firefox", "webkit")
    for b in BROWSERS:
        cfg = browser_launch_options(b, webgpu=True)
        assert cfg["headless"] is True
