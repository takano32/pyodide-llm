"""Foundation tests for T967: 5-way reproducible ZIP split, zero-copy FFI/PyProxy leak guard, and circular/lazy import gate."""

from __future__ import annotations

import ast
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import python_archive
from engine.ffi_bridge import ProxyScope, as_zero_copy_array, proxy_scope

# --- T967.1: 5-way reproducible functional archive split ---

def test_five_way_feature_split_covers_all_python_files_without_overlap() -> None:
    src_py = ROOT / "src" / "python"
    buckets = python_archive.feature_names(src_py)
    assert tuple(buckets.keys()) == ("core", "converter", "gpu", "benchmark", "ui")

    all_from_buckets = [f for files in buckets.values() for f in files]
    assert len(all_from_buckets) == len(set(all_from_buckets)), "Overlap across feature buckets"

    actual = sorted(
        p.relative_to(src_py).as_posix()
        for p in src_py.rglob("*.py")
        if "__pycache__" not in p.parts and p.is_file()
    )
    assert sorted(all_from_buckets) == actual
    assert len(buckets["core"]) > 0
    assert len(buckets["converter"]) > 0
    assert len(buckets["gpu"]) > 0
    assert len(buckets["ui"]) > 0


def test_five_way_feature_archives_are_reproducible_and_core_is_smaller(tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    z1 = python_archive.build_feature_archives(ROOT / "src" / "python", out1)
    z2 = python_archive.build_feature_archives(ROOT / "src" / "python", out2)
    assert z1.keys() == z2.keys()
    for name in z1:
        assert z1[name] == z2[name], f"{name} is not byte-reproducible"
        with zipfile.ZipFile(out1 / name, "r") as zf:
            for info in zf.infolist():
                assert info.date_time == (1980, 1, 1, 0, 0, 0)

    full_engine = python_archive.archive(ROOT / "src" / "python", "llm.py", "engine")
    assert len(z1["core.zip"]) < len(full_engine)


# --- T967.2: Zero-copy memoryview <-> NumPy & PyProxy leak guard ---

def test_as_zero_copy_array_shares_underlying_memory() -> None:
    raw = bytearray(4 * 4)
    mv = memoryview(raw)
    arr = as_zero_copy_array(mv, np.float32)
    assert arr.shape == (4,)
    assert np.shares_memory(arr, np.frombuffer(raw, dtype=np.uint8))
    arr[0] = 3.5
    assert np.frombuffer(raw, dtype=np.float32)[0] == pytest.approx(3.5)


def test_as_zero_copy_array_rejects_misaligned_length() -> None:
    with pytest.raises(ValueError):
        as_zero_copy_array(bytearray(3), np.float32)


def test_proxy_scope_releases_on_normal_and_exception_exit() -> None:
    destroyed: list[str] = []

    class FakeProxy:
        def __init__(self, name: str) -> None:
            self.name = name

        def destroy(self) -> None:
            destroyed.append(self.name)

    with proxy_scope() as scope:
        scope.track(FakeProxy("a"), "a")
        scope.track(FakeProxy("b"), "b")
        assert scope.report().leaked_count == 2
    assert destroyed == ["b", "a"]

    destroyed.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with ProxyScope() as scope:
            scope.track(FakeProxy("c"), "c")
            raise RuntimeError("boom")
    assert destroyed == ["c"]


# --- T967.3: Circular import prohibition gate ---

def _extract_internal_imports(py_file: Path, pkg_name: str) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    deps: set[str] = set()
    # Only top-level module imports (lazy imports inside functions/methods are allowed!)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(f"{pkg_name}."):
                    deps.add(alias.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:
                deps.add(node.module.split(".")[0])
            elif node.level == 0 and node.module and node.module.startswith(f"{pkg_name}."):
                deps.add(node.module.split(".")[1])
    return deps


def test_no_top_level_circular_imports_in_python_packages() -> None:
    for pkg in ("engine", "convert"):
        pkg_dir = ROOT / "src" / "python" / pkg
        modules = {p.stem: p for p in pkg_dir.glob("*.py") if p.stem != "__init__"}
        graph = {
            mod: (_extract_internal_imports(path, pkg) & set(modules.keys())) - {mod}
            for mod, path in modules.items()
        }
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        cycles: list[list[str]] = []

        def dfs(
            u: str,
            stack: list[str],
            _state: dict[str, int] = state,
            _graph: dict[str, set[str]] = graph,
            _cycles: list[list[str]] = cycles,
        ) -> None:
            _state[u] = 1
            for v in sorted(_graph.get(u, ())):
                st = _state.get(v, 0)
                if st == 1:
                    idx = stack.index(v)
                    _cycles.append(stack[idx:] + [v])
                elif st == 0:
                    dfs(v, stack + [v], _state, _graph, _cycles)
            _state[u] = 2

        for mod in sorted(modules):
            if state.get(mod, 0) == 0:
                dfs(mod, [mod])

        legacy_allowed = {
            ("layout", "layouts", "layout"),
            ("layout", "layouts", "layout_defs", "layout"),
        } if pkg == "engine" else set()
        unexpected = [c for c in cycles if tuple(c) not in legacy_allowed]
        assert unexpected == [], f"New top-level circular imports in {pkg}/: {unexpected}"
