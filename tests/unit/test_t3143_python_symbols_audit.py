"""T3143.1.2: Comprehensive automated public-symbol, import, hygiene, and boundary audit for `src/python/**/*.py`."""

from __future__ import annotations

import ast
import importlib
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PYTHON = REPO_ROOT / "src" / "python"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"

if str(SRC_PYTHON) not in sys.path:
    sys.path.insert(0, str(SRC_PYTHON))


@dataclass(frozen=True)
class ModuleAuditRecord:
    """AST-extracted inventory for a single `src/python` module."""

    module_name: str
    path: Path
    public_defs: tuple[str, ...]
    public_classes: tuple[str, ...]
    public_methods: int
    documented_top_level: int
    annotated_defs: int
    empty_docstrings: tuple[str, ...]
    duplicate_symbols: tuple[tuple[str, int], ...]
    top_level_imports: frozenset[str]


def _module_name_for(path: Path) -> str:
    rel = path.relative_to(SRC_PYTHON)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        return ".".join(parts[:-1])
    return ".".join(parts)


def _discover_python_files() -> list[Path]:
    return sorted(p for p in SRC_PYTHON.rglob("*.py") if "__pycache__" not in p.parts)


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _scan_all_modules() -> dict[str, ModuleAuditRecord]:
    py_files = _discover_python_files()
    mod_to_path = {_module_name_for(p): p for p in py_files}
    known_mods = set(mod_to_path)
    records: dict[str, ModuleAuditRecord] = {}

    for mod_name, path in sorted(mod_to_path.items()):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        public_defs: list[str] = []
        public_classes: list[str] = []
        public_methods = 0
        documented = 0
        annotated_defs = 0
        empty_docstrings: list[str] = []
        duplicates: list[tuple[str, int]] = []
        seen_names: set[str] = set()
        imports: set[str] = set()

        for stmt in tree.body:
            if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name in known_mods and alias.name != mod_name:
                        imports.add(alias.name)
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                if stmt.module in known_mods and stmt.module != mod_name:
                    imports.add(stmt.module)
                for alias in stmt.names:
                    candidate = f"{stmt.module}.{alias.name}"
                    if candidate in known_mods and candidate != mod_name:
                        imports.add(candidate)

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                if node.name in seen_names:
                    duplicates.append((node.name, node.lineno))
                seen_names.add(node.name)
                public_defs.append(node.name)
                raw_doc = ast.get_docstring(node, clean=False)
                if raw_doc is not None:
                    if not raw_doc.strip():
                        empty_docstrings.append(f"{mod_name}.{node.name}")
                    else:
                        documented += 1
                has_annot = node.returns is not None or any(
                    arg.annotation is not None
                    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                )
                if has_annot:
                    annotated_defs += 1
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                if node.name in seen_names:
                    duplicates.append((node.name, node.lineno))
                seen_names.add(node.name)
                public_classes.append(node.name)
                raw_doc = ast.get_docstring(node, clean=False)
                if raw_doc is not None:
                    if not raw_doc.strip():
                        empty_docstrings.append(f"{mod_name}.{node.name}")
                    else:
                        documented += 1
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                        public_methods += 1

        records[mod_name] = ModuleAuditRecord(
            module_name=mod_name,
            path=path,
            public_defs=tuple(public_defs),
            public_classes=tuple(public_classes),
            public_methods=public_methods,
            documented_top_level=documented,
            annotated_defs=annotated_defs,
            empty_docstrings=tuple(empty_docstrings),
            duplicate_symbols=tuple(duplicates),
            top_level_imports=frozenset(imports),
        )

    return records


AUDIT_RECORDS: dict[str, ModuleAuditRecord] = _scan_all_modules()


def _find_import_cycles(records: dict[str, ModuleAuditRecord]) -> list[list[str]]:
    """Tarjan strongly-connected-components cycle detector over top-level module imports."""
    index_counter = [0]
    stack: list[str] = []
    lowlink: dict[str, int] = {}
    index: dict[str, int] = {}
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(vertex: str) -> None:
        index[vertex] = index_counter[0]
        lowlink[vertex] = index_counter[0]
        index_counter[0] += 1
        stack.append(vertex)
        on_stack.add(vertex)

        for neighbor in sorted(records[vertex].top_level_imports):
            if neighbor not in index:
                strongconnect(neighbor)
                lowlink[vertex] = min(lowlink[vertex], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[vertex] = min(lowlink[vertex], index[neighbor])

        if lowlink[vertex] == index[vertex]:
            scc: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                scc.append(member)
                if member == vertex:
                    break
            if len(scc) > 1:
                cycles.append(sorted(scc))

    for mod_name in sorted(records):
        if mod_name not in index:
            strongconnect(mod_name)

    return cycles


# ---------------------------------------------------------------------------
# 1. AST Inventory, Syntax, and Structural Hygiene Tests
# ---------------------------------------------------------------------------


def test_ast_inventory_covers_all_python_modules_and_symbols() -> None:
    """AST scan covers all 190+ modules and 1,600+ top-level public def/class symbols."""
    assert len(AUDIT_RECORDS) >= 190, f"Expected >= 190 Python modules, found {len(AUDIT_RECORDS)}"
    total_defs = sum(len(r.public_defs) for r in AUDIT_RECORDS.values())
    total_classes = sum(len(r.public_classes) for r in AUDIT_RECORDS.values())
    total_top_level = total_defs + total_classes
    total_methods = sum(r.public_methods for r in AUDIT_RECORDS.values())

    assert total_top_level >= 1600, f"Expected >= 1,600 public def/class symbols, found {total_top_level}"
    assert total_defs >= 1300
    assert total_classes >= 250
    assert total_top_level + total_methods >= 2100


def test_zero_duplicate_public_definitions_and_zero_empty_docstrings() -> None:
    """No module defines duplicate top-level public symbols or whitespace-only docstrings."""
    all_dups = [
        (rec.module_name, sym, lineno)
        for rec in AUDIT_RECORDS.values()
        for sym, lineno in rec.duplicate_symbols
    ]
    assert not all_dups, f"Duplicate top-level public definitions found: {all_dups}"

    all_empty_docs = [doc for rec in AUDIT_RECORDS.values() for doc in rec.empty_docstrings]
    assert not all_empty_docs, f"Empty/whitespace docstrings found: {all_empty_docs}"


def test_zero_top_level_circular_imports() -> None:
    """Static top-level import graph across all `src/python/**/*.py` modules is acyclic."""
    cycles = _find_import_cycles(AUDIT_RECORDS)
    assert not cycles, f"Top-level circular imports detected: {cycles}"


def test_docstrings_and_annotations_hygiene_thresholds() -> None:
    """Public docstring coverage and function type-annotation coverage stay above strict floors."""
    total_defs = sum(len(r.public_defs) for r in AUDIT_RECORDS.values())
    total_classes = sum(len(r.public_classes) for r in AUDIT_RECORDS.values())
    total_top = total_defs + total_classes
    documented = sum(r.documented_top_level for r in AUDIT_RECORDS.values())
    annotated = sum(r.annotated_defs for r in AUDIT_RECORDS.values())

    doc_ratio = documented / total_top
    annot_ratio = annotated / total_defs

    assert doc_ratio >= 0.88, f"Public docstring coverage regressed: {doc_ratio:.1%} ({documented}/{total_top})"
    assert annot_ratio >= 0.70, f"Public def annotation coverage regressed: {annot_ratio:.1%} ({annotated}/{total_defs})"


def test_pyright_strict_config_paths_exist_and_are_well_annotated() -> None:
    """Every `src/python/...` path in `[tool.pyright] strict` exists and maintains high annotation hygiene."""
    config = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    strict_entries: list[str] = config["tool"]["pyright"]["strict"]
    src_python_strict = [entry for entry in strict_entries if entry.startswith("src/python/")]

    assert len(src_python_strict) >= 30, f"Expected >= 30 strict src/python modules, got {len(src_python_strict)}"
    missing = [entry for entry in strict_entries if not (REPO_ROOT / entry).is_file()]
    assert not missing, f"Missing files in [tool.pyright] strict: {missing}"

    strict_defs = 0
    strict_annotated = 0
    for entry in src_python_strict:
        mod_name = _module_name_for(REPO_ROOT / entry)
        rec = AUDIT_RECORDS[mod_name]
        strict_defs += len(rec.public_defs)
        strict_annotated += rec.annotated_defs

    assert strict_defs > 0
    strict_ratio = strict_annotated / strict_defs
    assert strict_ratio >= 0.90, f"Strict module annotation ratio regressed: {strict_ratio:.1%}"


# ---------------------------------------------------------------------------
# 2. Full Dynamic Importability & Symbol-Table Integrity
# ---------------------------------------------------------------------------


def test_all_python_modules_import_cleanly_and_expose_declared_symbols() -> None:
    """Every `src/python/**/*.py` module imports cleanly, satisfies `__all__`, and exposes AST public symbols."""
    import_errors: list[tuple[str, str]] = []
    all_errors: list[tuple[str, list[str]]] = []
    symbol_errors: list[tuple[str, list[str]]] = []

    for mod_name, rec in AUDIT_RECORDS.items():
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # pragma: no cover - failure reporting path
            import_errors.append((mod_name, f"{type(exc).__name__}: {exc}"))
            continue

        declared_all = getattr(mod, "__all__", None)
        if declared_all is not None:
            missing_all = [name for name in declared_all if not hasattr(mod, name)]
            if missing_all:
                all_errors.append((mod_name, missing_all))

        missing_syms = [sym for sym in (*rec.public_defs, *rec.public_classes) if not hasattr(mod, sym)]
        if missing_syms:
            symbol_errors.append((mod_name, missing_syms))

    assert not import_errors, f"Module import failures: {import_errors}"
    assert not all_errors, f"__all__ export mismatches: {all_errors}"
    assert not symbol_errors, f"AST public symbols missing at runtime: {symbol_errors}"


def test_package_lazy_submodule_registries_resolve() -> None:
    """`convert.SUBMODULES` and `engine.SUBMODULES` lazy registries resolve every listed module."""
    import convert
    import engine

    assert len(convert.SUBMODULES) >= 20
    assert len(engine.SUBMODULES) >= 80
    for name in convert.SUBMODULES:
        assert getattr(convert, name) is importlib.import_module(f"convert.{name}")
    for name in engine.SUBMODULES:
        assert getattr(engine, name) is importlib.import_module(f"engine.{name}")


# ---------------------------------------------------------------------------
# 3. Boundary-Input Safety Checks on Key Core APIs
# ---------------------------------------------------------------------------


def test_boundary_safety_package_submodule_validators() -> None:
    """Package submodule validators reject empty, non-str, traversal, and overlong names."""
    import convert
    import engine

    for validator in (convert.validate_submodule_name, engine.validate_submodule_name):
        with pytest.raises(TypeError):
            validator(123)  # type: ignore[arg-type]
        for bad in ("", "   ", "../evil", "a/b", "a\x00b", "x" * 256):
            with pytest.raises(ValueError):
                validator(bad)


def test_boundary_safety_convert_core_apis() -> None:
    """Core converter utilities reject malformed, out-of-range, and wrong-type boundary inputs."""
    from convert.gguf_split import parse_split_filename
    from convert.grids_iq1s import lookup_iq1s_entry, validate_iq1s_indices
    from convert.mxfp4 import dequantize_mxfp4_interleaved, mxfp4_matvec_interleaved
    from convert.version import parse_manifest_converter_version

    # gguf_split
    assert parse_split_filename("plain-model.gguf") is None
    for bad_name in ("", "a\x00b.gguf", "a\nb.gguf", "model-00000-of-00002.gguf", "model-00003-of-00002.gguf"):
        with pytest.raises(ValueError):
            parse_split_filename(bad_name)

    # converter version
    assert parse_manifest_converter_version({}) is None
    with pytest.raises(TypeError):
        parse_manifest_converter_version("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        parse_manifest_converter_version({"converter": True})
    with pytest.raises((TypeError, ValueError)):
        parse_manifest_converter_version({"converter": -1})

    # IQ1_S grid bounds
    assert len(lookup_iq1s_entry(0)) == 8
    with pytest.raises(TypeError):
        lookup_iq1s_entry(True)
    with pytest.raises(IndexError):
        lookup_iq1s_entry(-1)
    with pytest.raises(IndexError):
        lookup_iq1s_entry(2048)
    with pytest.raises(ValueError):
        validate_iq1s_indices(None)
    with pytest.raises(ValueError):
        validate_iq1s_indices([])
    with pytest.raises(TypeError):
        validate_iq1s_indices(np.array([0.5], dtype=np.float32))

    # MXFP4 dequantize & matvec bounds
    assert dequantize_mxfp4_interleaved(b"").shape == (0,)
    with pytest.raises(TypeError):
        dequantize_mxfp4_interleaved("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dequantize_mxfp4_interleaved(b"\x00" * 5)
    with pytest.raises(ValueError):
        mxfp4_matvec_interleaved(b"\x00" * 17, np.zeros(32, dtype=np.float32), (1,))
    with pytest.raises(ValueError):
        mxfp4_matvec_interleaved(b"\x00" * 17, np.zeros(32, dtype=np.float32), (1, 1, 32), expert=5)


def test_boundary_safety_engine_core_apis() -> None:
    """Core engine utilities reject NaN/Inf, invalid shapes, out-of-bounds params, and bad types."""
    from engine.gated_residual import compute_residual_gates, hyper_connection_mix
    from engine.mmproj import validate_vision_capability
    from engine.packing import pack_binary, quantize
    from engine.repetition import longest_periodic_span
    from engine.stateful_runtime import DEFAULT_STATEFUL_REGISTRY
    from engine.structured_doc_glossary import parse_glossary
    from engine.structured_doc_types import detect_format
    from engine.thermal import ThermalController

    # packing
    with pytest.raises(TypeError):
        quantize(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        quantize(np.array([np.nan, 1.0], dtype=np.float32))
    with pytest.raises(ValueError):
        pack_binary(np.array([np.inf, 0.0], dtype=np.float32))

    # gated_residual
    with pytest.raises(TypeError):
        compute_residual_gates(None, np.zeros((2, 2), dtype=np.float32))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hyper_connection_mix(
            np.array([[np.nan, 0.0]], dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            np.ones((1, 1), dtype=np.float32),
            np.ones((1, 1), dtype=np.float32),
        )

    # repetition
    assert longest_periodic_span([]) == 0
    with pytest.raises(TypeError):
        longest_periodic_span("not-tokens")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        longest_periodic_span([True, 1])  # type: ignore[list-item]

    # thermal
    with pytest.raises(ValueError):
        ThermalController(initial_batch=0)
    with pytest.raises(ValueError):
        ThermalController(throttle_ratio=float("nan"))
    with pytest.raises(ValueError):
        ThermalController(throttle_ratio=0.9, recover_ratio=0.5)

    # stateful_runtime registry
    with pytest.raises(KeyError):
        DEFAULT_STATEFUL_REGISTRY.resolve("nonexistent-layer-kind")

    # structured_doc_types & glossary
    assert isinstance(detect_format(""), str)
    assert parse_glossary("") == []
    assert parse_glossary("   \n\n  ") == []

    # mmproj capability guard on non-vision model
    class _DummyModel:
        pass

    cap: dict[str, Any] = validate_vision_capability(_DummyModel(), require_mmproj=True)
    assert cap["supported"] is False
