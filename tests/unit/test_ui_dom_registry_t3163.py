"""Regression and ratchet tests for T3163.2.2:
- Zero orphaned DOM IDs in index.html (4 removed: reasoning-row, json-schema-section,
  system-template-bar, image-attach).
- Typed DOM registry in src/page/dom-registry.ts with instanceof guards and strict TS
  (0 any, 0 !, 0 as casts) and tight ratchet ceiling on raw getElementById in src/page/.
- Line-count ceilings for split src/page/decide.tsx and src/page/components/ModelPicker.tsx.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX_HTML = ROOT / "index.html"
PAGE_DIR = ROOT / "src" / "page"
DOM_REGISTRY = PAGE_DIR / "dom-registry.ts"
DECIDE_TSX = PAGE_DIR / "decide.tsx"
DECIDE_STATE_TS = PAGE_DIR / "decide-state.ts"
MODEL_PICKER_TSX = PAGE_DIR / "components" / "ModelPicker.tsx"
MODEL_PICKER_STATE_TS = PAGE_DIR / "components" / "model-picker-state.ts"
MODEL_PICKER_CATALOG_TS = PAGE_DIR / "components" / "model-picker-catalog.ts"
MODEL_PICKER_KEYBOARD_TS = PAGE_DIR / "components" / "model-picker-keyboard.ts"

# Tight ratchet ceiling for raw .getElementById( calls in src/page/ (down from 195 before T3163.2.2).
MAX_RAW_GET_ELEMENT_BY_ID_IN_PAGE = 53
MIN_DOM_REGISTRY_CONSUMERS = 20

# Line-count ceilings after splitting decide.tsx (583 -> 274) and ModelPicker.tsx (547 -> 235).
MAX_DECIDE_TSX_LINES = 300
MAX_DECIDE_STATE_LINES = 300
MAX_MODEL_PICKER_TSX_LINES = 300
MAX_MODEL_PICKER_STATE_LINES = 300
MAX_MODEL_PICKER_CATALOG_LINES = 200
MAX_MODEL_PICKER_KEYBOARD_LINES = 150

REMOVED_ORPHAN_IDS: tuple[str, ...] = (
    "reasoning-row",
    "json-schema-section",
    "system-template-bar",
    "image-attach",
)

_ID_ATTR_RE = re.compile(r'\bid="([^"]+)"')
_INTERNAL_REF_ATTRS = ("for", "popovertarget", "aria-controls", "aria-labelledby", "aria-describedby")
_SKIP_DIRS = frozenset({".git", "node_modules", "dist", ".venv", ".tmp", "__pycache__", ".pytest_cache"})


def _collect_reference_corpus() -> str:
    chunks: list[str] = []
    for base in (ROOT / "src", ROOT / "tests"):
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if path.is_file() and path.suffix in {".ts", ".tsx", ".js", ".mjs", ".css", ".py", ".html"}:
                chunks.append(path.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(chunks)


def _count_raw_get_element_by_id_calls(path: Path) -> int:
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        code = line.split("//", 1)[0]
        count += len(re.findall(r"\.getElementById\s*\(", code))
    return count


def test_index_html_has_zero_orphaned_dom_ids() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    ids = _ID_ATTR_RE.findall(html)
    duplicates = sorted(k for k, v in Counter(ids).items() if v > 1)
    assert duplicates == [], f"Duplicate DOM IDs in index.html: {duplicates}"

    for removed in REMOVED_ORPHAN_IDS:
        assert f'id="{removed}"' not in html, f"Removed orphaned ID {removed!r} reappeared in index.html"

    internal_refs: set[str] = set()
    for attr in _INTERNAL_REF_ATTRS:
        for match in re.finditer(rf'\b{attr}="([^"]+)"', html):
            internal_refs.update(match.group(1).split())

    corpus = _collect_reference_corpus()
    orphans: list[str] = []
    for dom_id in ids:
        if dom_id in internal_refs:
            continue
        pat = re.compile(rf'(?:["\'`#=\s]|^){re.escape(dom_id)}(?:["\'`\s,.:;)\]}}]|$)')
        if not pat.search(corpus):
            orphans.append(dom_id)

    assert orphans == [], f"Orphaned DOM IDs detected in index.html ({len(orphans)}): {orphans}"


def test_dom_registry_exists_and_uses_strict_instanceof_guards() -> None:
    assert DOM_REGISTRY.is_file(), "src/page/dom-registry.ts must exist"
    src = DOM_REGISTRY.read_text(encoding="utf-8")
    assert "export interface DomElementMap" in src
    assert "export type DomId = keyof DomElementMap;" in src
    assert "export function getDomElement<" in src
    assert "export function getDynamicElement(" in src
    assert "instanceof HTMLElement" in src
    assert "instanceof HTMLInputElement" in src
    assert "instanceof HTMLSelectElement" in src
    assert "instanceof HTMLTextAreaElement" in src
    assert "instanceof HTMLButtonElement" in src
    assert not re.search(r":\s*any\b|\bas\s+any\b", src), "dom-registry.ts must not use any"
    assert not re.search(r"@ts-ignore|@ts-expect-error", src), "dom-registry.ts must not suppress TS checks"
    assert not re.search(r"\bas\s+(?!const\b)[A-Za-z_]", src), "dom-registry.ts must not use `as` casts"
    assert _count_raw_get_element_by_id_calls(DOM_REGISTRY) == 1


def test_raw_get_element_by_id_ratchet_in_src_page() -> None:
    total = 0
    consumers = 0
    for path in sorted(PAGE_DIR.rglob("*.ts*")):
        if not path.is_file():
            continue
        total += _count_raw_get_element_by_id_calls(path)
        if path != DOM_REGISTRY and 'dom-registry.ts"' in path.read_text(encoding="utf-8"):
            consumers += 1

    assert total <= MAX_RAW_GET_ELEMENT_BY_ID_IN_PAGE, (
        f"Raw .getElementById() calls in src/page/ grew above {MAX_RAW_GET_ELEMENT_BY_ID_IN_PAGE} to {total}"
    )
    assert consumers >= MIN_DOM_REGISTRY_CONSUMERS, (
        f"Expected at least {MIN_DOM_REGISTRY_CONSUMERS} src/page/ modules importing dom-registry.ts, got {consumers}"
    )


def test_decide_and_model_picker_line_ceilings() -> None:
    ceilings = (
        (DECIDE_TSX, MAX_DECIDE_TSX_LINES),
        (DECIDE_STATE_TS, MAX_DECIDE_STATE_LINES),
        (MODEL_PICKER_TSX, MAX_MODEL_PICKER_TSX_LINES),
        (MODEL_PICKER_STATE_TS, MAX_MODEL_PICKER_STATE_LINES),
        (MODEL_PICKER_CATALOG_TS, MAX_MODEL_PICKER_CATALOG_LINES),
        (MODEL_PICKER_KEYBOARD_TS, MAX_MODEL_PICKER_KEYBOARD_LINES),
    )
    for path, limit in ceilings:
        assert path.is_file(), f"Missing split module: {path.relative_to(ROOT)}"
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= limit, (
            f"{path.relative_to(ROOT)} has {line_count} lines (ceiling: {limit})"
        )
