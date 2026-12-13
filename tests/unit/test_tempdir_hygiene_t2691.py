"""T2691: Automated hygiene tests verifying tests/ isolate temporary files via tmp_path / tempfile / os.tmpdir()."""
from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = REPO_ROOT / "tests"

TRACKED_WRITE_PREFIXES = ("src/", "docs/", "catalog/", "scripts/", ".github/", "/tmp/")
ALLOWED_ROOT_TMP_NAMES = frozenset({".tmp"})
_REPO_ROOT_NAMES = frozenset({"REPO_ROOT", "ROOT", "PROJECT_ROOT"})

_PY_TEMP_INDICATORS = frozenset(
    {
        "tmp_path",
        "tmp_path_factory",
        "tempfile",
        "TemporaryDirectory",
        "NamedTemporaryFile",
        "mkdtemp",
        "mkstemp",
        "gettempdir",
    }
)

_PY_WRITE_METHODS = frozenset({"write_text", "write_bytes", "mkdir"})
_PY_WRITE_MODES = ("w", "a", "x")

_TS_WRITE_RE = re.compile(
    r"\bfs\.(?:writeFileSync|writeFile|appendFileSync|appendFile|mkdirSync|mkdtempSync|createWriteStream)\s*\("
    r"|\b(?:writeFileSync|writeFile|appendFileSync|appendFile|mkdirSync|mkdtempSync|createWriteStream)\s*\("
)
_TS_TMPDIR_RE = re.compile(r"\b(?:os\.tmpdir|tmpdir)\s*\(|\b['\"]\.tmp(?:/|['\"])")
_TS_CLEANUP_RE = re.compile(r"\b(?:rmSync|rmdirSync|unlinkSync|fs\.rm|afterEach|afterAll|finally)\b")
_TS_HARDCODED_WRITE_RE = re.compile(
    r"""(?:writeFileSync|writeFile|appendFileSync|appendFile|mkdirSync|createWriteStream)\s*\(\s*"""
    r"""(?:path\.(?:join|resolve)\s*\([^)]*?)?['"](?:src/|docs/|catalog/|scripts/|\.github/|/tmp/)"""
)
_TS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_TS_LINE_COMMENT_RE = re.compile(r"//[^\n]*")


def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    checks = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
    for check in checks:
        if (
            isinstance(check, ast.Compare)
            and isinstance(check.left, ast.Name)
            and check.left.id == "__name__"
            and len(check.ops) == 1
            and isinstance(check.ops[0], ast.Eq)
            and len(check.comparators) == 1
            and isinstance(check.comparators[0], ast.Constant)
            and check.comparators[0].value == "__main__"
        ):
            return True
    return False


def _iter_non_main_nodes(tree: ast.Module) -> list[ast.AST]:
    """Return AST nodes excluding `if __name__ == '__main__':` fixture-regeneration blocks."""
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = [stmt for stmt in tree.body if not _is_main_guard(stmt)]
    while stack:
        current = stack.pop()
        nodes.append(current)
        stack.extend(child for child in ast.iter_child_nodes(current) if not _is_main_guard(child))
    return nodes


def _extract_string_constants(node: ast.AST) -> list[str]:
    return [
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    ]


def _is_direct_or_repo_rooted(expr: ast.AST) -> bool:
    """Return True if a path expression is a literal, `Path(...)`, or rooted at `REPO_ROOT`/`Path.cwd()`."""
    cur = expr
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
        cur = cur.left
    if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
        return True
    if isinstance(cur, ast.Name):
        return cur.id in _REPO_ROOT_NAMES
    if isinstance(cur, ast.Call):
        func = cur.func
        if isinstance(func, ast.Name) and func.id == "Path":
            return True
        if isinstance(func, ast.Attribute) and func.attr == "cwd":
            return True
    return False


def _is_write_mode_open(call: ast.Call) -> bool:
    func = call.func
    is_open = (isinstance(func, ast.Name) and func.id == "open") or (
        isinstance(func, ast.Attribute) and func.attr == "open"
    )
    if not is_open:
        return False
    mode_node: ast.AST | None = None
    if len(call.args) >= 2:
        mode_node = call.args[1]
    else:
        for kw in call.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
                break
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return any(flag in mode_node.value for flag in _PY_WRITE_MODES)
    return False


def _node_has_temp_indicator(node: ast.AST) -> bool:
    return (
        (isinstance(node, ast.Name) and node.id in _PY_TEMP_INDICATORS)
        or (isinstance(node, ast.arg) and node.arg in _PY_TEMP_INDICATORS)
        or (isinstance(node, ast.Import) and any(alias.name == "tempfile" for alias in node.names))
        or (isinstance(node, ast.ImportFrom) and node.module == "tempfile")
    )


def inspect_python_test_source(source: str, filename: str = "<memory>") -> list[str]:
    """Return a list of tempdir-hygiene violations for a Python test file."""
    tree = ast.parse(source, filename=filename)
    nodes = _iter_non_main_nodes(tree)
    has_temp_isolation = any(_node_has_temp_indicator(node) for node in nodes)

    write_calls: list[ast.Call] = []
    violations: list[str] = []

    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_method_write = isinstance(func, ast.Attribute) and func.attr in _PY_WRITE_METHODS
        is_open_write = _is_write_mode_open(node)
        if not (is_method_write or is_open_write):
            continue

        write_calls.append(node)

        # Inspect path target expression (receiver for Path.write_*/mkdir, arg[0] for open())
        target_expr: ast.AST | None = None
        if is_method_write and isinstance(func, ast.Attribute):
            target_expr = func.value
        elif is_open_write:
            if isinstance(func, ast.Attribute):
                target_expr = func.value
            elif node.args:
                target_expr = node.args[0]

        if target_expr is not None and _is_direct_or_repo_rooted(target_expr):
            violations.extend(
                f"{filename}:L{node.lineno}: hardcoded write target {literal!r}"
                for literal in _extract_string_constants(target_expr)
                if literal.startswith(TRACKED_WRITE_PREFIXES)
            )

    if write_calls and not has_temp_isolation:
        lines = ", ".join(str(c.lineno) for c in write_calls[:5])
        violations.append(
            f"{filename}: performs filesystem writes (line(s) {lines}) without tmp_path or tempfile"
        )

    return violations


def inspect_ts_test_source(source: str, filename: str = "<memory>") -> list[str]:
    """Return a list of tempdir-hygiene violations for a TypeScript test file."""
    stripped = _TS_LINE_COMMENT_RE.sub("", _TS_BLOCK_COMMENT_RE.sub("", source))
    violations: list[str] = []

    for match in _TS_HARDCODED_WRITE_RE.finditer(stripped):
        line_no = stripped.count("\n", 0, match.start()) + 1
        violations.append(f"{filename}:L{line_no}: hardcoded write into tracked dir or /tmp/")

    if _TS_WRITE_RE.search(stripped):
        if not _TS_TMPDIR_RE.search(stripped):
            violations.append(
                f"{filename}: performs fs writes without os.tmpdir() / tmpdir() or .tmp/"
            )
        if not _TS_CLEANUP_RE.search(stripped):
            violations.append(
                f"{filename}: performs fs writes without cleanup (rmSync / afterEach / finally)"
            )

    return violations


def test_all_python_tests_follow_tempdir_hygiene() -> None:
    py_tests = sorted(
        p
        for p in TESTS_DIR.rglob("*.py")
        if (p.name.startswith("test_") or p.name.endswith("_test.py")) and p.resolve() != Path(__file__).resolve()
    )
    assert len(py_tests) > 0

    all_violations: list[str] = []
    for path in py_tests:
        rel = str(path.relative_to(REPO_ROOT))
        all_violations.extend(inspect_python_test_source(path.read_text(encoding="utf-8"), rel))

    assert all_violations == [], "Python tempdir hygiene violations:\n" + "\n".join(all_violations)


def test_all_typescript_tests_follow_tempdir_hygiene() -> None:
    ts_tests = sorted(
        p
        for p in TESTS_DIR.rglob("*.ts")
        if ".test." in p.name or p.name.endswith(".spec.ts")
    )
    assert len(ts_tests) > 0

    all_violations: list[str] = []
    for path in ts_tests:
        rel = str(path.relative_to(REPO_ROOT))
        all_violations.extend(inspect_ts_test_source(path.read_text(encoding="utf-8"), rel))

    assert all_violations == [], "TypeScript tempdir hygiene violations:\n" + "\n".join(all_violations)


def test_repo_root_contains_no_stray_temp_artifacts() -> None:
    stray = [
        p.name
        for p in REPO_ROOT.iterdir()
        if p.name not in ALLOWED_ROOT_TMP_NAMES
        and (p.name.endswith(".tmp") or p.name.startswith(("tmp_", "temp_")))
    ]
    assert stray == [], f"Stray temp files/dirs in repo root: {stray}"


def test_hygiene_inspectors_catch_synthetic_violations() -> None:
    bad_py_no_tmp = """
from pathlib import Path
def test_bad():
    Path("stray_output.txt").write_text("oops")
"""
    assert inspect_python_test_source(bad_py_no_tmp, "bad_no_tmp.py")

    bad_py_tracked = """
from pathlib import Path
def test_bad(tmp_path: Path):
    Path("src/leaked.ts").write_text("oops")
"""
    tracked_hits = inspect_python_test_source(bad_py_tracked, "bad_tracked.py")
    assert any("src/leaked.ts" in msg for msg in tracked_hits)

    bad_py_repo_root = """
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
def test_bad(tmp_path: Path):
    (REPO_ROOT / "docs/leaked.md").write_text("oops")
"""
    root_hits = inspect_python_test_source(bad_py_repo_root, "bad_root.py")
    assert any("docs/leaked.md" in msg for msg in root_hits)

    good_py_tmp_subdir = """
from pathlib import Path
def test_ok(tmp_path: Path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "src/page/sample.ts").write_text("ok")
"""
    assert inspect_python_test_source(good_py_tmp_subdir, "good_tmp_sub.py") == []

    good_py_main_only = """
from pathlib import Path
FIXTURE = Path("tests/fixtures/sample.json")
def test_ok():
    assert FIXTURE.name == "sample.json"
if __name__ == "__main__":
    FIXTURE.write_text("{}")
"""
    assert inspect_python_test_source(good_py_main_only, "good_main.py") == []

    bad_ts_no_tmpdir = """
import fs from "node:fs";
fs.writeFileSync("stray.json", "{}");
"""
    ts_hits = inspect_ts_test_source(bad_ts_no_tmpdir, "bad.test.ts")
    assert len(ts_hits) == 2

    bad_ts_tracked = """
import fs from "node:fs";
import os from "node:os";
afterEach(() => { fs.rmSync(os.tmpdir(), { recursive: true }); });
fs.writeFileSync("docs/leak.md", "oops");
"""
    ts_tracked_hits = inspect_ts_test_source(bad_ts_tracked, "bad_tracked.test.ts")
    assert any("hardcoded write" in msg for msg in ts_tracked_hits)
