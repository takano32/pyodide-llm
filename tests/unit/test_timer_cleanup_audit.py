"""Static timer management & cancellation leak audit for setInterval/setTimeout (T1430)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

SET_INTERVAL_RE = re.compile(r"\b(?:window\.|globalThis\.)?setInterval\s*\(")
CLEAR_INTERVAL_RE = re.compile(r"\b(?:window\.|globalThis\.)?clearInterval\s*\(")
SET_TIMEOUT_RE = re.compile(r"\b(?:window\.|globalThis\.)?setTimeout\s*\(")
CLEAR_TIMEOUT_RE = re.compile(r"\b(?:window\.|globalThis\.)?clearTimeout\s*\(")

# Legacy one-shot delay / short UI feedback modules without explicit clearTimeout; never grow this set.
ALLOWED_ONE_SHOT_TIMEOUT_FILES: frozenset[str] = frozenset(
    {
        "src/benchmark/page-memory.ts",
        "src/models/catalog-cache.ts",
        "src/page/components/HistoryDrawer.tsx",
        "src/page/hf-mirror.ts",
        "src/page/rag-panel.ts",
        "src/runtime/forward/aloneplan.ts",
        "src/runtime/forward/paths.ts",
    }
)


def test_every_set_interval_has_clear_interval() -> None:
    unpaired: list[str] = []
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or path.suffix not in (".ts", ".tsx") or "built" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if SET_INTERVAL_RE.search(text) and not CLEAR_INTERVAL_RE.search(text):
            unpaired.append(path.relative_to(ROOT).as_posix())
    assert unpaired == [], f"Files calling setInterval without clearInterval: {unpaired}"


def test_no_new_unpaired_set_timeout_files() -> None:
    unexpected: list[str] = []
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or path.suffix not in (".ts", ".tsx") or "built" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if SET_TIMEOUT_RE.search(text) and not CLEAR_TIMEOUT_RE.search(text):
            rel = path.relative_to(ROOT).as_posix()
            if rel not in ALLOWED_ONE_SHOT_TIMEOUT_FILES:
                unexpected.append(rel)
    assert unexpected == [], (
        "New files using setTimeout should pair it with clearTimeout to prevent timer leaks/races: "
        f"{unexpected}"
    )


def test_draw_ts_clears_copy_feedback_timers() -> None:
    text = (SRC / "page" / "draw.ts").read_text(encoding="utf-8")
    assert "window.clearTimeout(copyResetTimer)" in text
    assert "clearTimeout(mdCopyTimer)" in text
