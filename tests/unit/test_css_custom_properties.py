"""Static CSS custom property checker detecting undefined var(--...) references and typos (T1432)."""

from __future__ import annotations

import difflib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STYLES_DIR = ROOT / "src" / "styles"
SRC_DIR = ROOT / "src"

COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
DEF_RE = re.compile(r"(--[A-Za-z0-9_-]+)\s*:")
VAR_RE = re.compile(r"var\(\s*(--[A-Za-z0-9_-]+)(?:\s*,\s*[^)]+)?\)")
JS_SET_PROP_RE = re.compile(r"""setProperty\(\s*['"](--[A-Za-z0-9_-]+)['"]""")


def collect_defined_properties(styles_dir: Path = STYLES_DIR, src_dir: Path = SRC_DIR) -> set[str]:
    defined: set[str] = set()
    for css_file in sorted(styles_dir.rglob("*.css")):
        cleaned = COMMENT_RE.sub("", css_file.read_text(encoding="utf-8"))
        defined.update(DEF_RE.findall(cleaned))
    for ts_file in sorted(src_dir.rglob("*.ts*")):
        if "built" in ts_file.parts:
            continue
        defined.update(JS_SET_PROP_RE.findall(ts_file.read_text(encoding="utf-8", errors="replace")))
    return defined


def find_undefined_css_vars(
    styles_dir: Path = STYLES_DIR,
    defined: set[str] | None = None,
    *,
    base_root: Path = ROOT,
) -> list[str]:
    known = collect_defined_properties(styles_dir) if defined is None else defined
    known_sorted = sorted(known)
    issues: list[str] = []
    for css_file in sorted(styles_dir.rglob("*.css")):
        cleaned = COMMENT_RE.sub("", css_file.read_text(encoding="utf-8"))
        for match in VAR_RE.finditer(cleaned):
            name = match.group(1)
            if name not in known:
                line_no = cleaned[: match.start()].count("\n") + 1
                rel = css_file.relative_to(base_root).as_posix()
                suggestions = difflib.get_close_matches(name, known_sorted, n=2, cutoff=0.6)
                hint = f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""
                issues.append(f"{rel}:{line_no}: undefined CSS custom property {name}{hint}")
    return issues


def test_all_css_custom_properties_are_defined() -> None:
    issues = find_undefined_css_vars()
    assert issues == [], "Undefined CSS custom properties found:\n" + "\n".join(issues)


def test_undefined_css_var_checker_suggests_close_spelling(tmp_path: Path) -> None:
    (tmp_path / "tokens.css").write_text(":root { --border: #ccc; --accent: #2563eb; }\n", encoding="utf-8")
    (tmp_path / "app.css").write_text(".box { border-color: var(--boder); }\n", encoding="utf-8")
    defined = collect_defined_properties(tmp_path, tmp_path)
    issues = find_undefined_css_vars(tmp_path, defined=defined, base_root=tmp_path)
    assert len(issues) == 1
    assert "--boder" in issues[0]
    assert "did you mean --border" in issues[0]
