"""T3155.1.1–T3155.1.3: Unit tests for AST docstring stripping, comment/blank-line stripping,
unwired module exclusion, and >=15% archive headroom enforcement in python_archive.py."""

from __future__ import annotations

import ast
import io
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_PYTHON = REPO_ROOT / "src" / "python"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import python_archive as pa


def test_strip_docstrings_removes_module_class_function_and_async_docstrings() -> None:
    source = (
        '"""Module docstring.\n\nDetails here.\n"""\n'
        "from __future__ import annotations\n\n"
        "class Greeter:\n"
        '    """Class docstring."""\n'
        "    def __init__(self, prefix: str) -> None:\n"
        '        """Init docstring."""\n'
        "        self.prefix = prefix\n\n"
        "    def greet(self, name: str) -> str:\n"
        '        """Return greeting."""\n'
        '        return f"{self.prefix} {name}"\n\n'
        "async def async_add(a: int, b: int) -> int:\n"
        '    """Add two integers asynchronously."""\n'
        "    return a + b\n"
    )
    stripped = pa.strip_docstrings(source)
    assert "Module docstring" not in stripped
    assert "Class docstring" not in stripped
    assert "Init docstring" not in stripped
    assert "Return greeting" not in stripped
    assert "Add two integers" not in stripped
    assert pa._estimate_docstring_bytes(stripped) == 0

    ns: dict[str, object] = {}
    exec(compile(stripped, "<test>", "exec"), ns)
    assert ns.get("__doc__") is None
    greeter_cls = ns["Greeter"]
    assert callable(greeter_cls)
    assert greeter_cls.__doc__ is None
    g = greeter_cls("Hello")
    assert g.greet("World") == "Hello World"  # type: ignore[attr-defined]


def test_strip_docstrings_replaces_sole_body_docstrings_with_pass() -> None:
    source = (
        '"""Only module docstring."""\n'
        "class EmptyClass:\n"
        '    """Only class docstring."""\n\n'
        "def empty_fn() -> None:\n"
        '    """Only fn docstring."""\n\n'
        "async def empty_async() -> None:\n"
        '    """Only async docstring."""\n\n'
        'def inline_fn() -> None: """Inline sole docstring."""\n'
    )
    stripped = pa.strip_docstrings(source)
    assert pa._estimate_docstring_bytes(stripped) == 0
    ns: dict[str, object] = {}
    exec(compile(stripped, "<sole>", "exec"), ns)
    assert "EmptyClass" in ns
    assert callable(ns["empty_fn"])
    assert ns["empty_fn"]() is None
    assert callable(ns["inline_fn"])
    assert ns["inline_fn"]() is None

    # Module containing only a docstring strips to empty valid Python.
    assert pa.strip_docstrings('"""just a module doc"""\n').strip() == ""


def test_strip_docstrings_preserves_non_docstring_strings_and_values() -> None:
    source = (
        "#!/usr/bin/env python3\n"
        "# -*- coding: utf-8 -*-\n"
        '"""Module doc to remove."""\n'
        'TEMPLATE = """\n'
        "Line 1\n"
        "Line 2\n"
        '"""\n'
        "LOG: list[str] = []\n\n"
        "def record() -> str:\n"
        '    LOG.append("called")\n'
        '    return "ok"\n\n'
        "def with_fstring_first() -> int:\n"
        '    f"{record()}"\n'
        "    return 1\n\n"
        "def with_bytes_first() -> bytes:\n"
        '    b"not a docstring"\n'
        '    return b"done"\n\n'
        "def with_second_string() -> str:\n"
        "    x = 1\n"
        '    """standalone non-first string expression"""\n'
        '    return f"{x}"\n'
    )
    stripped = pa.strip_docstrings(source)
    assert stripped.startswith("#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n")
    assert "Module doc to remove" not in stripped
    assert "Line 1\nLine 2" in stripped
    assert 'b"not a docstring"' in stripped
    assert '"""standalone non-first string expression"""' in stripped

    ns: dict[str, object] = {}
    exec(compile(stripped, "<preserve>", "exec"), ns)
    assert ns["TEMPLATE"] == "\nLine 1\nLine 2\n"
    assert ns["with_fstring_first"]() == 1  # type: ignore[operator]
    assert ns["LOG"] == ["called"]
    assert ns["with_bytes_first"]() == b"done"  # type: ignore[operator]
    assert ns["with_second_string"]() == "1"  # type: ignore[operator]


def test_strip_docstrings_handles_parenthesized_semicolon_and_unicode() -> None:
    source = (
        '"""日本語モジュールドキュメント"""; VALUE = 7\n'
        "def fn() -> int:\n"
        "    (\n"
        '        "part one "\n'
        '        "part two"\n'
        "    )\n"
        "    return VALUE\n"
    )
    stripped = pa.strip_docstrings(source)
    assert "日本語" not in stripped
    assert "part one" not in stripped
    assert pa._estimate_docstring_bytes(stripped) == 0
    ns: dict[str, object] = {}
    exec(compile(stripped, "<edge>", "exec"), ns)
    assert ns["VALUE"] == 7
    assert ns["fn"]() == 7  # type: ignore[operator]


def test_strip_comments_and_blanks_preserves_strings_and_ast_equivalence() -> None:
    source = (
        "# top-level comment\n"
        "\n"
        'URL = "https://example.com/#anchor"  # trailing comment\n'
        'BLOCK = """\n'
        "# keep hash in multiline string\n"
        "\n"
        "line after blank\n"
        '"""\n'
        "\n"
        "def compute(x: int) -> int:\n"
        "    # inside function\n"
        "    return x + 1  # inline\n"
    )
    cleaned = pa.strip_comments_and_blanks(source)
    assert "top-level comment" not in cleaned
    assert "trailing comment" not in cleaned
    assert "inside function" not in cleaned
    assert "inline" not in cleaned
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(cleaned))

    ns: dict[str, object] = {}
    exec(compile(cleaned, "<comments>", "exec"), ns)
    assert ns["URL"] == "https://example.com/#anchor"
    assert ns["BLOCK"] == "\n# keep hash in multiline string\n\nline after blank\n"
    assert ns["compute"](41) == 42  # type: ignore[operator]


def test_strip_docstrings_valid_python_for_all_src_python_files() -> None:
    py_files = sorted(
        p for p in SRC_PYTHON.rglob("*.py") if "__pycache__" not in p.parts and p.is_file()
    )
    assert len(py_files) > 150
    for path in py_files:
        original = path.read_text(encoding="utf-8")
        stripped = pa.strip_docstrings(original)
        cleaned = pa.strip_comments_and_blanks(stripped)
        compile(cleaned, str(path), "exec")
        assert ast.dump(ast.parse(stripped)) == ast.dump(ast.parse(cleaned)), (
            f"Comment/blank stripping altered AST in {path}"
        )
        assert pa._estimate_docstring_bytes(cleaned) == 0, f"Docstring remained in {path}"
        # Verify on-disk source is untouched
        assert path.read_text(encoding="utf-8") == original


def test_built_archives_within_budgets_zero_docstrings_and_all_members_compile(tmp_path: Path) -> None:
    report = pa.audit_archives(SRC_PYTHON)
    assert report["ok"] is True, f"Audit violations: {report['violations']}"
    for group in ("main", "features"):
        rows = report[group]
        assert isinstance(rows, list)
        for row in rows:
            assert row["within_budget"] is True
            assert row["forbidden_files"] == []
            assert row["docstring_bytes"] == 0, f"Unstripped docstrings in {row['name']}"

    # Build main and feature archives into tmp_path and compile every .py member inside each ZIP.
    for archive_name, (window, package) in pa.ARCHIVES.items():
        data = pa.archive(SRC_PYTHON, window, package)
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            assert zf.testzip() is None
            for member in zf.namelist():
                if member.endswith(".py"):
                    src_text = zf.read(member).decode("utf-8")
                    compile(src_text, f"{archive_name}:{member}", "exec")
                    assert pa._estimate_docstring_bytes(src_text) == 0

    feature_zips = pa.build_feature_archives(SRC_PYTHON, tmp_path / "features")
    for archive_name, data in feature_zips.items():
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            assert zf.testzip() is None
            for member in zf.namelist():
                if member.endswith(".py"):
                    src_text = zf.read(member).decode("utf-8")
                    compile(src_text, f"{archive_name}:{member}", "exec")
                    assert pa._estimate_docstring_bytes(src_text) == 0


def test_all_archives_meet_minimum_15_percent_headroom() -> None:
    """T3155.1.3: Every archive in audit_archives() must maintain >= 15.0% headroom below its byte budget."""
    report = pa.audit_archives(SRC_PYTHON)
    assert report["ok"] is True, f"Audit violations: {report['violations']}"

    seen: list[str] = []
    for group in ("main", "features"):
        rows = report[group]
        assert isinstance(rows, list)
        for row in rows:
            budget = int(row["budget_bytes"])
            compressed = int(row["compressed_bytes"])
            assert budget > 0
            headroom = (budget - compressed) / budget
            seen.append(f"[{group}] {row['name']}")
            assert headroom >= 0.15, (
                f"[{group}] {row['name']} headroom {headroom * 100:.2f}% < 15.0% "
                f"({compressed:,} / {budget:,} B)"
            )

    assert len(seen) == 7, f"Expected 7 audited archives, got {len(seen)}: {seen}"


def test_unwired_14_modules_excluded_from_main_archives_and_unreferenced_in_src() -> None:
    assert len(pa.UNWIRED_MODULE_CLASSIFICATION) == 13
    assert len(pa.ARCHIVE_EXCLUDED_MODULES) == 13

    engine_names = set(pa.names(SRC_PYTHON, "llm.py", "engine"))
    converter_names = set(pa.names(SRC_PYTHON, "llama2_convert.py", "convert"))

    for rel, kind in pa.UNWIRED_MODULE_CLASSIFICATION.items():
        assert kind in {"excluded", "on_demand"}
        assert (SRC_PYTHON / rel).is_file(), f"Missing classified module: {rel}"
        if rel.startswith("engine/"):
            assert rel not in engine_names, f"Unwired module leaked into engine.zip: {rel}"
        elif rel.startswith("convert/"):
            assert rel not in converter_names, f"Unwired module leaked into converter.zip: {rel}"

    # Verify none of the 14 excluded modules is imported by any runtime Python or TS/JS source file.
    py_scan_roots = [SRC_PYTHON, REPO_ROOT / "src" / "pyodide_llm", REPO_ROOT / "scripts"]
    imported_modules: set[str] = set()
    for root in py_scan_roots:
        for p in root.rglob("*.py"):
            if "__pycache__" in p.parts or not p.is_file():
                continue
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_modules.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_modules.add(node.module)
                    for alias in node.names:
                        imported_modules.add(f"{node.module}.{alias.name}")

    ts_files = [
        p
        for p in (REPO_ROOT / "src").rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and "built" not in p.parts
        and p.suffix in {".ts", ".tsx", ".js", ".mjs", ".astro"}
    ]
    ts_corpus = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in ts_files)

    for rel in pa.ARCHIVE_EXCLUDED_MODULES:
        mod = rel[:-3].replace("/", ".")
        assert mod not in imported_modules, f"Excluded module {mod} is actually imported in Python!"
        assert not re.search(rf"\b{re.escape(mod)}\b", ts_corpus), (
            f"Excluded module {mod} is referenced in src/ TS/JS!"
        )
