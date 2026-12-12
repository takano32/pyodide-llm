"""Static leak-audit gate for global addEventListener cleanup / AbortController (T1429)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

GLOBAL_ADD_RE = re.compile(r"\b(?:window|document)\.addEventListener\s*\(")
CLEANUP_RE = re.compile(r"\b(?:removeEventListener|AbortController)\b|\bsignal\s*:|\bonce\s*:\s*true\b")

# Legacy page-lifetime singletons permitted without explicit teardown; never expand this set.
ALLOWED_PAGE_LIFETIME_LISTENERS: frozenset[str] = frozenset(
    {
        "src/benchmark/wake.ts",
        "src/page/audio.ts",
        "src/page/image.ts",
    }
)


def audit_global_event_listeners(src_root: Path = SRC) -> dict[str, list[str]]:
    """Return managed and unmanaged files registering window/document event listeners."""
    managed: list[str] = []
    unmanaged: list[str] = []
    for path in sorted(src_root.rglob("*")):
        if not path.is_file() or path.suffix not in (".ts", ".tsx") or "built" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if not GLOBAL_ADD_RE.search(text):
            continue
        rel = path.relative_to(ROOT).as_posix()
        if CLEANUP_RE.search(text):
            managed.append(rel)
        else:
            unmanaged.append(rel)
    return {"managed": managed, "unmanaged": unmanaged}


def test_no_new_unmanaged_global_event_listeners() -> None:
    report = audit_global_event_listeners()
    unexpected = [p for p in report["unmanaged"] if p not in ALLOWED_PAGE_LIFETIME_LISTENERS]
    assert unexpected == [], (
        "Global window/document addEventListener must use AbortController ({ signal }), "
        "{ once: true }, or removeEventListener cleanup: "
        f"{unexpected}"
    )


def test_shortcuts_uses_abort_controller_cleanup() -> None:
    text = (SRC / "page" / "shortcuts.ts").read_text(encoding="utf-8")
    assert "new AbortController()" in text
    assert "{ signal }" in text
    assert "return () => ac.abort();" in text
