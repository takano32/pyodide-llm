"""T1204: Python 3.12 / 3.13 / 3.14 multi-version compatibility audit (removed stdlib, ruff targets, pyright matrix)."""
from __future__ import annotations

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Standard-library modules removed in Python 3.12 / 3.13 (PEP 594 / PEP 632)
REMOVED_STDLIB_312_314 = frozenset(
    {
        "aifc",
        "audioop",
        "cgi",
        "cgitb",
        "chunk",
        "crypt",
        "distutils",
        "imghdr",
        "imp",
        "mailcap",
        "msilib",
        "nis",
        "nntplib",
        "ossaudiodev",
        "pipes",
        "sndhdr",
        "spwd",
        "sunau",
        "telnetlib",
        "uu",
        "xdrlib",
    }
)


def test_no_removed_stdlib_imports_for_python_312_314() -> None:
    """All Python sources under src/python and src/pyodide_llm must avoid PEP 594/632 removed stdlib modules."""
    offenders: list[str] = []
    for base in (ROOT / "src" / "python", ROOT / "src" / "pyodide_llm"):
        for py in sorted(base.rglob("*.py")):
            tree = ast.parse(py.read_text("utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in REMOVED_STDLIB_312_314:
                            offenders.append(f"{py.relative_to(ROOT)}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in REMOVED_STDLIB_312_314:
                        offenders.append(f"{py.relative_to(ROOT)}:{node.lineno} from {node.module}")
    assert offenders == [], f"Removed stdlib modules referenced: {offenders}"


@pytest.mark.parametrize("target", ["py312", "py313", "py314"])
def test_ruff_passes_for_python_312_to_314(target: str) -> None:
    """ruff lint must pass cleanly targeting Python 3.12, 3.13, and 3.14."""
    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        pytest.skip("ruff not installed in PATH")
    proc = subprocess.run(
        [ruff_bin, "check", "--target-version", target, "src/python", "src/pyodide_llm", "scripts"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ruff --target-version {target} failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.parametrize("py_ver", ["3.12", "3.13", "3.14"])
def test_pyright_passes_for_python_312_to_314(py_ver: str) -> None:
    """pyright strict/standard typecheck must pass with 0 errors targeting Python 3.12, 3.13, and 3.14."""
    pyright_bin = shutil.which("pyright")
    if pyright_bin is None:
        pytest.skip("pyright not installed in PATH")
    proc = subprocess.run(
        [pyright_bin, "--pythonversion", py_ver, "src/python", "src/pyodide_llm", "scripts"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pyright --pythonversion {py_ver} failed:\n{proc.stdout}\n{proc.stderr}"
