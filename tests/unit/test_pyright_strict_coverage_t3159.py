"""T3159.1.2: Ratchet [tool.pyright] strict coverage across src/python/.

Ensures strict-mode coverage under src/python/ (especially engine/ and convert/)
cannot regress, that every listed entry exists on disk, and that there are no
duplicate entries.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

# Ratchet floors (T3159.1.2): only increase as additional modules reach strict-clean.
MIN_SRC_PYTHON_STRICT_ENTRIES = 205
MIN_ENGINE_STRICT_ENTRIES = 116
MIN_CONVERT_STRICT_ENTRIES = 80


def _load_pyright_strict_entries() -> list[str]:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    entries = data["tool"]["pyright"]["strict"]
    assert isinstance(entries, list)
    return [str(item) for item in entries]


def test_pyright_strict_src_python_coverage_ratchet() -> None:
    entries = _load_pyright_strict_entries()
    src_python_entries = [e for e in entries if e.startswith("src/python/")]
    engine_entries = [e for e in src_python_entries if e.startswith("src/python/engine/")]
    convert_entries = [e for e in src_python_entries if e.startswith("src/python/convert/")]

    assert len(src_python_entries) >= MIN_SRC_PYTHON_STRICT_ENTRIES, (
        f"[tool.pyright] strict has {len(src_python_entries)} src/python/ entries, "
        f"expected >= {MIN_SRC_PYTHON_STRICT_ENTRIES}."
    )
    assert len(engine_entries) >= MIN_ENGINE_STRICT_ENTRIES, (
        f"[tool.pyright] strict has {len(engine_entries)} src/python/engine/ entries, "
        f"expected >= {MIN_ENGINE_STRICT_ENTRIES}."
    )
    assert len(convert_entries) >= MIN_CONVERT_STRICT_ENTRIES, (
        f"[tool.pyright] strict has {len(convert_entries)} src/python/convert/ entries, "
        f"expected >= {MIN_CONVERT_STRICT_ENTRIES}."
    )


def test_pyright_strict_src_python_entries_exist_and_unique() -> None:
    entries = _load_pyright_strict_entries()
    src_python_entries = [e for e in entries if e.startswith("src/python/")]

    duplicates = sorted({e for e in src_python_entries if src_python_entries.count(e) > 1})
    assert not duplicates, f"Duplicate src/python/ entries in [tool.pyright] strict: {duplicates}"

    missing = [e for e in src_python_entries if not (REPO_ROOT / e).exists()]
    assert not missing, f"Missing files listed in [tool.pyright] strict: {missing}"
def test_pyright_strict_src_python_100_percent_coverage() -> None:
    """Assert 0 non-strict Python modules remain under src/python/ (100% strict coverage)."""
    strict_set = {e for e in _load_pyright_strict_entries() if e.startswith("src/python/")}
    disk_modules = sorted(
        path.relative_to(REPO_ROOT).as_posix() for path in (REPO_ROOT / "src" / "python").rglob("*.py")
    )
    non_strict = [mod for mod in disk_modules if mod not in strict_set]
    assert not non_strict, f"Non-strict src/python/ modules remaining ({len(non_strict)}): {non_strict}"
