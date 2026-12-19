"""tests/unit/test_python_hygiene_t3159.py (T3158.4.2, T3159.3.1, T3159.3.2):
AST hygiene guards for silent exception handlers, UTF-8 text-mode open() calls,
and src/ lint/type suppression count ratchets.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCEPT_SCAN_DIRS = (
    ROOT / "src" / "python",
    ROOT / "src" / "pyodide_llm",
    ROOT / "scripts",
)
UTF8_OPEN_TARGET_FILES = (
    ROOT / "src" / "python" / "convert" / "checkpoint.py",
    ROOT / "src" / "python" / "convert" / "manifest.py",
    ROOT / "scripts" / "check_hf_links.py",
)

_TEXT_MODE_CHARS = frozenset({"r", "w", "a", "x", "t", "+"})
SRC_SUPPRESSION_DIRS = (
    ROOT / "src" / "python",
    ROOT / "src" / "pyodide_llm",
)
_SUPPRESSION_PATTERNS: dict[str, re.Pattern[str]] = {
    "noqa": re.compile(r"#\s*noqa\b", re.IGNORECASE),
    "pyright_ignore": re.compile(r"#\s*pyright:\s*ignore\b", re.IGNORECASE),
    "type_ignore": re.compile(r"#\s*type:\s*ignore\b", re.IGNORECASE),
}
# Verified T3159.3.2 upper-bound ceilings across src/python/ + src/pyodide_llm/.
# Lower these ceilings whenever suppressions are removed; never raise them.
SUPPRESSION_CEILINGS: dict[str, int] = {
    "noqa": 0,
    "pyright_ignore": 20,
    "type_ignore": 0,
}


def _find_silent_excepts(source: str, filename: str) -> list[str]:
    tree = ast.parse(source, filename=filename)
    findings: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            findings.append(f"{filename}:{node.lineno}: bare `except:` handler")
        elif (
            isinstance(node.type, ast.Name)
            and node.type.id == "Exception"
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Pass)
        ):
            findings.append(f"{filename}:{node.lineno}: silent `except Exception: pass` handler")
    return findings


def _extract_mode_arg(call: ast.Call, *, mode_pos: int) -> str | None:
    for kw in call.keywords:
        if kw.arg == "mode":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value.value
            return None
    if len(call.args) > mode_pos:
        arg = call.args[mode_pos]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def _has_encoding_arg(call: ast.Call, *, encoding_pos: int) -> bool:
    if any(kw.arg == "encoding" for kw in call.keywords):
        return True
    return len(call.args) > encoding_pos


def _is_path_open_call(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "open":
        return False
    # Exclude os.open(...) and urllib OpenerDirector.open(req, timeout=...)
    if isinstance(call.func.value, ast.Name) and call.func.value.id in ("os", "_OPENER", "sink"):
        return False
    if isinstance(call.func.value, ast.Call) and isinstance(call.func.value.func, ast.Name):
        if call.func.value.func.id == "Path":
            return True
    mode = _extract_mode_arg(call, mode_pos=0)
    return mode is not None and set(mode).issubset(_TEXT_MODE_CHARS | {"b", "U"})


def _find_unencoded_text_opens(source: str, filename: str) -> list[str]:
    tree = ast.parse(source, filename=filename)
    findings: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "open":
            mode = _extract_mode_arg(node, mode_pos=1)
            if mode is not None and "b" in mode:
                continue
            if not _has_encoding_arg(node, encoding_pos=3):
                findings.append(f"{filename}:{node.lineno}: text-mode open() without encoding=")
        elif _is_path_open_call(node):
            mode = _extract_mode_arg(node, mode_pos=0)
            if mode is not None and "b" in mode:
                continue
            if not _has_encoding_arg(node, encoding_pos=2):
                findings.append(f"{filename}:{node.lineno}: text-mode Path.open() without encoding=")
    return findings


def test_zero_bare_except_and_silent_except_exception_pass() -> None:
    """Assert 0 bare `except:` and 0 `except Exception: pass` across src/python, src/pyodide_llm, scripts."""
    violations: list[str] = []
    for directory in EXCEPT_SCAN_DIRS:
        assert directory.is_dir(), f"Expected directory to exist: {directory}"
        for py_file in sorted(directory.rglob("*.py")):
            rel = str(py_file.relative_to(ROOT))
            violations.extend(_find_silent_excepts(py_file.read_text(encoding="utf-8"), rel))
    assert not violations, "Found forbidden silent exception handlers:\n" + "\n".join(violations)


def test_zero_text_mode_open_without_encoding() -> None:
    """Assert 0 text-mode open() calls without encoding= in checkpoint.py, manifest.py, check_hf_links.py."""
    violations: list[str] = []
    for py_file in UTF8_OPEN_TARGET_FILES:
        assert py_file.is_file(), f"Expected file to exist: {py_file}"
        rel = str(py_file.relative_to(ROOT))
        violations.extend(_find_unencoded_text_opens(py_file.read_text(encoding="utf-8"), rel))
    assert not violations, "Found text-mode open() calls missing encoding=:\n" + "\n".join(violations)


def _find_suppressions(source: str, filename: str) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {key: [] for key in _SUPPRESSION_PATTERNS}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        for key, pattern in _SUPPRESSION_PATTERNS.items():
            if pattern.search(tok.string):
                hits[key].append(f"{filename}:{tok.start[0]}: {tok.string.strip()}")
    return hits


def test_src_suppression_count_ratchet() -> None:
    """Assert # noqa, # pyright: ignore, and # type: ignore counts across src/ never exceed ratchet ceilings."""
    totals: dict[str, list[str]] = {key: [] for key in _SUPPRESSION_PATTERNS}
    for directory in SRC_SUPPRESSION_DIRS:
        assert directory.is_dir(), f"Expected directory to exist: {directory}"
        for py_file in sorted(directory.rglob("*.py")):
            rel = str(py_file.relative_to(ROOT))
            file_hits = _find_suppressions(py_file.read_text(encoding="utf-8"), rel)
            for key, entries in file_hits.items():
                totals[key].extend(entries)

    for key, ceiling in SUPPRESSION_CEILINGS.items():
        actual = len(totals[key])
        assert actual <= ceiling, (
            f"Suppression ratchet exceeded for {key}: found {actual} > ceiling {ceiling}:\n"
            + "\n".join(totals[key])
        )


def test_hygiene_detectors_catch_synthetic_violations() -> None:
    """Verify the AST detectors catch violations and allow compliant patterns."""
    bad_except = "try:\n    x = 1\nexcept:\n    pass\ntry:\n    y = 2\nexcept Exception:\n    pass\n"
    assert len(_find_silent_excepts(bad_except, "synthetic.py")) == 2

    good_except = "try:\n    x = 1\nexcept (TypeError, KeyError, ValueError, LookupError):\n    pass\n"
    assert _find_silent_excepts(good_except, "synthetic.py") == []

    bad_open = 'open("a.txt")\nopen("b.txt", "w")\nPath("c.txt").open("a")\n'
    assert len(_find_unencoded_text_opens(bad_open, "synthetic.py")) == 3

    good_open = (
        'open("a.bin", "wb")\n'
        'open("b.txt", "r", encoding="utf-8")\n'
        'Path("c.bin").open("rb")\n'
        'Path("d.txt").open("a", encoding="utf-8")\n'
    )
    assert _find_unencoded_text_opens(good_open, "synthetic.py") == []

    sample_suppressions = (
        'x = 1  # noqa: F401\n'
        'y = 2  # pyright: ignore[reportUnknownVariableType]\n'
        'z = 3  # type: ignore[assignment]\n'
        's = "# noqa: F401 # pyright: ignore # type: ignore"\n'
    )
    found = _find_suppressions(sample_suppressions, "synthetic.py")
    assert {k: len(v) for k, v in found.items()} == {
        "noqa": 1,
        "pyright_ignore": 1,
        "type_ignore": 1,
    }
