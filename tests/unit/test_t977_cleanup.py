"""T977 verification: retired npm runtime dependencies and experimental webnn.ts cleanup."""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t977_1_unused_runtime_npm_deps_removed() -> None:
    pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    deps = pkg.get("dependencies", {})
    for removed in ("valibot", "fflate", "@huggingface/jinja"):
        assert removed not in deps, f"Retired npm dependency still listed: {removed}"


def test_t977_2_webnn_prototype_retired() -> None:
    assert not (REPO_ROOT / "src/runtime/webnn.ts").exists()
    assert not (REPO_ROOT / "tests/contracts/webnn-check.ts").exists()
