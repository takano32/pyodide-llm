"""Public API (__all__) & private naming consistency tests for src/python/ (T1431)."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_SRC = ROOT / "src" / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))


def _modules_with_all() -> list[tuple[Path, str, list[str]]]:
    found: list[tuple[Path, str, list[str]]] = []
    for path in sorted(PYTHON_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                        names = [
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
                        rel = path.relative_to(PYTHON_SRC).with_suffix("")
                        mod_name = ".".join(rel.parts[:-1] if rel.parts[-1] == "__init__" else rel.parts)
                        found.append((path, mod_name, names))
    return found


def test_all_declarations_have_no_duplicates_no_private_leaks_and_resolve() -> None:
    entries = _modules_with_all()
    assert len(entries) >= 15, f"Expected >= 15 modules declaring __all__, got {len(entries)}"
    for path, mod_name, names in entries:
        assert len(names) == len(set(names)), f"{path}: duplicate entries in __all__"
        private_leaks = [n for n in names if n.startswith("_") and not (n.startswith("__") and n.endswith("__"))]
        assert private_leaks == [], f"{path}: private symbols leaked in __all__: {private_leaks}"
        mod = importlib.import_module(mod_name)
        missing = [n for n in names if not hasattr(mod, n)]
        assert missing == [], f"{mod_name}: __all__ lists undefined symbols: {missing}"


def test_core_modules_export_explicit_all() -> None:
    for mod_name in ("engine.tokenizer", "engine.translating", "convert.template"):
        mod = importlib.import_module(mod_name)
        exported = getattr(mod, "__all__", None)
        assert isinstance(exported, list) and len(exported) > 0, f"{mod_name} must define non-empty __all__"
