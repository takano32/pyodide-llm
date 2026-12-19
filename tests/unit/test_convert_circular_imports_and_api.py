"""Static AST circular-import detection, layering guards, and public API boundary tests for src/python/convert/ (T1600)."""

from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
PYTHON_SRC = ROOT / "src" / "python"
CONVERT_DIR = PYTHON_SRC / "convert"

if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

import convert

# Explicitly allowed non-stdlib top-level roots for src/python/convert/.
ALLOWED_EXTERNAL_ROOTS: frozenset[str] = frozenset({"convert", "engine", "jinja2", "numpy"})

# Forbidden upper/peer layers that src/python/convert/ must never depend on.
FORBIDDEN_LAYER_ROOTS: frozenset[str] = frozenset(
    {
        "aiohttp",
        "django",
        "fastapi",
        "flask",
        "llama2_convert",
        "llm",
        "playwright",
        "pyodide_llm",
        "scripts",
        "starlette",
        "tests",
        "tkinter",
        "tornado",
        "uvicorn",
        "webbrowser",
    }
)


def _discover_convert_modules() -> dict[str, Path]:
    """Return mapping of canonical dotted module name -> file path for all .py files under src/python/convert/."""
    modules: dict[str, Path] = {}
    for path in sorted(CONVERT_DIR.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PYTHON_SRC).with_suffix("")
        parts = rel.parts[:-1] if rel.parts[-1] == "__init__" else rel.parts
        mod_name = ".".join(parts)
        modules[mod_name] = path
    return modules


def _discover_disk_top_submodules() -> set[str]:
    """Return immediate module stems and subpackage names on disk under src/python/convert/."""
    found: set[str] = set()
    for entry in CONVERT_DIR.iterdir():
        if entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py" and not entry.name.startswith("_"):
            found.add(entry.stem)
        elif entry.is_dir() and (entry / "__init__.py").is_file():
            found.add(entry.name)
    return found


def _is_type_checking_guard(test: ast.expr) -> bool:
    """Return True if an `if` condition is `TYPE_CHECKING` or `typing.TYPE_CHECKING`."""
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _resolve_relative_base(module_name: str, is_package: bool, level: int, module: str | None) -> str:
    """Resolve a relative import (level >= 1) to its absolute dotted module/package base."""
    package_parts = module_name.split(".") if is_package else module_name.split(".")[:-1]
    ascend = level - 1
    if ascend > len(package_parts):
        return ""
    anchor = package_parts[: len(package_parts) - ascend]
    if module:
        return ".".join([*anchor, *module.split(".")])
    return ".".join(anchor)


def _extract_module_imports(
    path: Path,
    module_name: str,
    known_modules: set[str],
    *,
    include_local: bool,
) -> tuple[set[str], set[str], list[str]]:
    """Parse AST imports from `path` (skipping `if TYPE_CHECKING:` blocks).

    Returns:
        internal_edges: Known `convert*` modules imported by `module_name`.
        external_roots: Top-level roots of all imported modules (for layering checks).
        wildcard_imports: Descriptions of any `from ... import *` statements found.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    is_package = path.name == "__init__.py"
    internal_edges: set[str] = set()
    external_roots: set[str] = set()
    wildcard_imports: list[str] = []

    def _record_target(target: str) -> None:
        if not target:
            return
        root = target.split(".", 1)[0]
        external_roots.add(root)
        if target in known_modules:
            internal_edges.add(target)

    def _visit_stmts(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, ast.If):
                if _is_type_checking_guard(node.test):
                    _visit_stmts(node.orelse)
                else:
                    _visit_stmts(node.body)
                    _visit_stmts(node.orelse)
                continue

            if isinstance(node, ast.Import):
                for alias in node.names:
                    _record_target(alias.name)
                continue

            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = _resolve_relative_base(module_name, is_package, node.level, node.module)
                else:
                    base = node.module or ""

                if base:
                    _record_target(base)

                for alias in node.names:
                    if alias.name == "*":
                        wildcard_imports.append(f"{module_name}:{node.lineno}: from {base or '.'} import *")
                        continue
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    if candidate in known_modules:
                        internal_edges.add(candidate)
                continue

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if include_local:
                    _visit_stmts(node.body)
                continue

            if isinstance(node, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                _visit_stmts(node.body)
                if hasattr(node, "orelse"):
                    _visit_stmts(node.orelse)
                continue

            if isinstance(node, ast.Try):
                _visit_stmts(node.body)
                for handler in node.handlers:
                    _visit_stmts(handler.body)
                _visit_stmts(node.orelse)
                _visit_stmts(node.finalbody)

    _visit_stmts(tree.body)
    return internal_edges, external_roots, wildcard_imports


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return sorted strongly connected components representing cycles (size > 1 or self-loop) via Tarjan's algorithm."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(graph.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                component.append(w)
                if w == node:
                    break
            component.sort()
            if len(component) > 1 or (len(component) == 1 and component[0] in graph.get(component[0], ())):
                cycles.append(component)

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)

    cycles.sort()
    return cycles


def _build_import_graph(*, include_local: bool) -> tuple[dict[str, set[str]], dict[str, set[str]], list[str]]:
    modules = _discover_convert_modules()
    known = set(modules)
    graph: dict[str, set[str]] = {}
    externals: dict[str, set[str]] = {}
    wildcards: list[str] = []

    for mod_name, path in modules.items():
        edges, ext_roots, wcs = _extract_module_imports(path, mod_name, known, include_local=include_local)
        graph[mod_name] = edges
        externals[mod_name] = ext_roots
        wildcards.extend(wcs)

    return graph, externals, wildcards


def _extract_static_all_definitions() -> list[tuple[Path, str]]:
    """Return (path, module_name) for every module under src/python/convert/ that declares __all__."""
    found: list[tuple[Path, str]] = []
    for mod_name, path in _discover_convert_modules().items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        has_all = False
        for node in tree.body:
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                    has_all = True
                    break
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
                has_all = True
                break
        if has_all:
            found.append((path, mod_name))
    return found


class TestCycleDetectorSelfCheck:
    """Verify the Tarjan cycle detector catches synthetic cycles and accepts DAGs."""

    def test_detects_two_node_and_three_node_cycles(self) -> None:
        graph = {
            "a": {"b"},
            "b": {"a"},
            "c": {"d"},
            "d": {"e"},
            "e": {"c"},
            "leaf": set(),
        }
        assert _find_cycles(graph) == [["a", "b"], ["c", "d", "e"]]

    def test_detects_self_import_cycle(self) -> None:
        graph = {"a": {"a"}, "b": {"a"}}
        assert _find_cycles(graph) == [["a"]]

    def test_accepts_acyclic_dag(self) -> None:
        graph = {"a": {"b", "c"}, "b": {"d"}, "c": {"d"}, "d": set()}
        assert _find_cycles(graph) == []


class TestStaticImportGraphAndCycles:
    """Enforce zero circular imports across all modules under src/python/convert/."""

    def test_discovers_all_convert_and_family_modules(self) -> None:
        modules = _discover_convert_modules()
        assert "convert" in modules
        assert "convert.families" in modules
        family_mods = [m for m in modules if m.startswith("convert.families.")]
        assert len(family_mods) >= 20, f"Expected >= 20 family modules, got {len(family_mods)}"

    def test_zero_top_level_circular_imports(self) -> None:
        graph, _, _ = _build_import_graph(include_local=False)
        cycles = _find_cycles(graph)
        assert cycles == [], f"Circular top-level imports detected in src/python/convert/: {cycles}"

    def test_zero_runtime_circular_imports_including_local_imports(self) -> None:
        graph, _, _ = _build_import_graph(include_local=True)
        cycles = _find_cycles(graph)
        assert cycles == [], f"Circular runtime imports (including local imports) detected: {cycles}"

    def test_zero_self_imports(self) -> None:
        graph, _, _ = _build_import_graph(include_local=True)
        self_imports = sorted(mod for mod, edges in graph.items() if mod in edges)
        assert self_imports == [], f"Self-imports detected: {self_imports}"

    def test_zero_wildcard_imports(self) -> None:
        _, _, wildcards = _build_import_graph(include_local=True)
        assert wildcards == [], f"Wildcard imports forbidden in src/python/convert/: {wildcards}"


class TestLayeringAndForbiddenDependencies:
    """Verify src/python/convert/ stays isolated from upper CLI/UI/server/test layers."""

    def test_no_forbidden_layer_imports(self) -> None:
        _, externals, _ = _build_import_graph(include_local=True)
        violations: dict[str, list[str]] = {}
        for mod_name, roots in externals.items():
            bad = sorted(roots & FORBIDDEN_LAYER_ROOTS)
            if bad:
                violations[mod_name] = bad
        assert violations == {}, f"Forbidden layer dependencies found: {violations}"

    def test_only_stdlib_and_allowed_external_roots(self) -> None:
        _, externals, _ = _build_import_graph(include_local=True)
        allowed = set(sys.stdlib_module_names) | set(ALLOWED_EXTERNAL_ROOTS)
        unexpected: dict[str, list[str]] = {}
        for mod_name, roots in externals.items():
            bad = sorted(r for r in roots if r not in allowed)
            if bad:
                unexpected[mod_name] = bad
        assert unexpected == {}, f"Unexpected external dependency roots in src/python/convert/: {unexpected}"

    def test_no_http_server_submodule_import(self) -> None:
        """Ensure no module imports http.server (UI/dev-server boundary)."""
        violations: list[str] = []
        for mod_name, path in _discover_convert_modules().items():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    violations.extend(
                        mod_name
                        for alias in node.names
                        if alias.name == "http.server" or alias.name.startswith("http.server.")
                    )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "http.server" or node.module.startswith("http.server."):
                        violations.append(mod_name)
        assert violations == [], f"Forbidden http.server imports: {violations}"


class TestPublicAPIBoundaries:
    """Verify __all__ declarations, SUBMODULES registry parity, and lazy-loading contract."""

    def test_convert_root_all_and_submodules_match_disk(self) -> None:
        disk_top = _discover_disk_top_submodules()
        assert isinstance(convert.SUBMODULES, frozenset)
        assert convert.SUBMODULES == disk_top, (
            f"SUBMODULES drift: missing={sorted(disk_top - convert.SUBMODULES)}, "
            f"extra={sorted(convert.SUBMODULES - disk_top)}"
        )
        assert convert.available_submodules() == tuple(sorted(disk_top))

        assert isinstance(convert.__all__, (list, tuple))
        assert len(convert.__all__) == len(set(convert.__all__))
        for sym in convert.__all__:
            assert not sym.startswith("_"), f"Private symbol leaked in convert.__all__: {sym}"
            assert hasattr(convert, sym), f"convert.__all__ lists missing symbol: {sym}"

    def test_all_declared_dunder_all_exports_resolve_cleanly(self) -> None:
        entries = _extract_static_all_definitions()
        assert len(entries) >= 4, f"Expected >= 4 convert modules declaring __all__, got {len(entries)}"
        for path, mod_name in entries:
            mod = importlib.import_module(mod_name)
            exported = getattr(mod, "__all__", None)
            assert isinstance(exported, (list, tuple)), f"{path}: __all__ must be a list or tuple"
            assert all(isinstance(name, str) for name in exported), f"{path}: __all__ must contain only str"
            assert len(exported) == len(set(exported)), f"{path}: duplicate entries in __all__"
            private_leaks = [n for n in exported if n.startswith("_")]
            assert private_leaks == [], f"{path}: private symbols leaked in __all__: {private_leaks}"
            missing = [n for n in exported if not hasattr(mod, n)]
            assert missing == [], f"{mod_name}: __all__ lists undefined symbols: {missing}"

    def test_load_submodule_succeeds_for_every_registered_submodule(self) -> None:
        for name in convert.available_submodules():
            mod = convert.load_submodule(name)
            assert isinstance(mod, ModuleType)
            assert mod.__name__ == f"convert.{name}"


class TestFreshSubprocessIsolatedImports:
    """Verify clean isolated imports in fresh Python interpreters (no hidden import-order dependencies)."""

    @staticmethod
    def _subprocess_env() -> dict[str, str]:
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PYTHON_SRC}{os.pathsep}{existing}" if existing else str(PYTHON_SRC)
        return env

    def test_import_convert_is_lazy_in_fresh_subprocess(self) -> None:
        code = (
            "import json, sys, convert; "
            "loaded = sorted(m for m in sys.modules if m.startswith('convert.')); "
            "heavy = sorted(m for m in ('numpy', 'jinja2') if m in sys.modules); "
            "print(json.dumps({'loaded': loaded, 'heavy': heavy}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=self._subprocess_env(),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"Fresh `import convert` failed: {proc.stderr}"

        payload = json.loads(proc.stdout.strip())
        assert payload["loaded"] == [], f"`import convert` eagerly loaded submodules: {payload['loaded']}"
        assert payload["heavy"] == [], f"`import convert` eagerly loaded heavy deps: {payload['heavy']}"

    def test_every_convert_module_imports_cleanly_in_isolation(self) -> None:
        modules = sorted(_discover_convert_modules())
        env = self._subprocess_env()

        def _check(mod_name: str) -> tuple[str, int, str]:
            proc = subprocess.run(
                [sys.executable, "-c", f"import importlib; importlib.import_module({mod_name!r})"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return mod_name, proc.returncode, proc.stderr.strip()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_check, modules))

        failures = [(m, rc, err) for m, rc, err in results if rc != 0]
        assert failures == [], f"Isolated subprocess import failures: {failures}"
