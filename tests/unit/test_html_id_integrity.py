"""HTML id <-> JS getElementById / CSS #id cross-integrity check (T1433)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HTML_PAGES = (
    ROOT / "index.html",
    ROOT / "benchmark" / "index.html",
    ROOT / "decide" / "index.html",
)
STYLES_DIR = ROOT / "src" / "styles"
SRC_DIR = ROOT / "src"

HTML_ID_RE = re.compile(r'\bid="([^"]+)"')
DYN_ID_PATTERNS = (
    re.compile(r'\.id\s*=\s*["\']([A-Za-z0-9_-]+)["\']'),
    re.compile(r'\bid=["\']([A-Za-z0-9_-]+)["\']'),
    re.compile(r'setAttribute\(\s*["\']id["\']\s*,\s*["\']([A-Za-z0-9_-]+)["\']'),
)
GET_BY_ID_RE = re.compile(r'getElementById\(\s*["\']([A-Za-z0-9_-]+)["\']\s*\)')
COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
CSS_ID_SEL_RE = re.compile(r"(?<![A-Za-z0-9_-])#([A-Za-z][A-Za-z0-9_-]*)")

# Optional fallback IDs probed alongside primary IDs (e.g. `getElementById("stop") ?? getElementById("run")`)
ALLOWED_OPTIONAL_FALLBACK_IDS: frozenset[str] = frozenset(
    {
        "clear",
        "max-tokens",
        "messages",
        "repeat-penalty",
        "send",
        "stop",
        "system",
        "top-k",
        "top-p",
    
    "json-schema-sample",
    "json-schema-infer-btn",
}
)


def collect_known_ids(html_pages: tuple[Path, ...] = HTML_PAGES, src_dir: Path = SRC_DIR) -> set[str]:
    known: set[str] = set()
    for page in html_pages:
        if page.is_file():
            known.update(HTML_ID_RE.findall(page.read_text(encoding="utf-8")))
    for ts_file in src_dir.rglob("*.ts*"):
        if "built" in ts_file.parts:
            continue
        text = ts_file.read_text(encoding="utf-8", errors="replace")
        for pat in DYN_ID_PATTERNS:
            known.update(pat.findall(text))
    return known


def find_duplicate_html_ids(html_pages: tuple[Path, ...] = HTML_PAGES) -> list[str]:
    dups: list[str] = []
    for page in html_pages:
        if not page.is_file():
            continue
        counts = Counter(HTML_ID_RE.findall(page.read_text(encoding="utf-8")))
        for id_name, count in sorted(counts.items()):
            if count > 1:
                dups.append(f"{page.name}: duplicate id='{id_name}' ({count}x)")
    return dups


def find_missing_css_id_selectors(styles_dir: Path = STYLES_DIR, known_ids: set[str] | None = None) -> list[str]:
    known = collect_known_ids() if known_ids is None else known_ids
    missing: list[str] = []
    for css_file in sorted(styles_dir.rglob("*.css")):
        cleaned = COMMENT_RE.sub("", css_file.read_text(encoding="utf-8"))
        for line_no, line in enumerate(cleaned.splitlines(), 1):
            if ":" in line and "{" not in line:
                continue
            sel_part = line.split("{", 1)[0]
            missing.extend(
                f"{css_file.name}:{line_no}: #{id_name}"
                for id_name in CSS_ID_SEL_RE.findall(sel_part)
                if id_name not in known
            )
    return missing


def find_missing_js_id_refs(src_dir: Path = SRC_DIR, known_ids: set[str] | None = None) -> list[str]:
    known = collect_known_ids(src_dir=src_dir) if known_ids is None else known_ids
    missing: list[str] = []
    for sub in ("page", "benchmark"):
        base = src_dir / sub
        if not base.exists():
            continue
        for ts_file in sorted(base.rglob("*.ts*")):
            text = ts_file.read_text(encoding="utf-8", errors="replace")
            missing.extend(
                f"{ts_file.name}: getElementById('{id_name}')"
                for id_name in sorted(set(GET_BY_ID_RE.findall(text)))
                if id_name not in known and id_name not in ALLOWED_OPTIONAL_FALLBACK_IDS
            )
    return missing


def test_no_duplicate_html_ids() -> None:
    assert find_duplicate_html_ids() == []


def test_all_css_id_selectors_exist() -> None:
    assert find_missing_css_id_selectors() == []


def test_all_js_get_element_by_id_refs_exist() -> None:
    assert find_missing_js_id_refs() == []


def test_html_id_integrity_detectors_catch_broken_cases(tmp_path: Path) -> None:
    html = tmp_path / "index.html"
    html.write_text('<div id="app"></div><div id="app"></div>', encoding="utf-8")
    assert find_duplicate_html_ids((html,)) == ["index.html: duplicate id='app' (2x)"]

    css_dir = tmp_path / "styles"
    css_dir.mkdir()
    (css_dir / "a.css").write_text("#missing-panel { display: block; }\n", encoding="utf-8")
    assert find_missing_css_id_selectors(css_dir, known_ids={"app"}) == ["a.css:1: #missing-panel"]

    src_dir = tmp_path / "src"
    (src_dir / "page").mkdir(parents=True)
    (src_dir / "page" / "p.ts").write_text('document.getElementById("ghost-el");\n', encoding="utf-8")
    assert find_missing_js_id_refs(src_dir, known_ids={"app"}) == ["p.ts: getElementById('ghost-el')"]
