"""Resilience, boundary, and public API contract tests for src/python/engine/__init__.py (T1601)."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import engine
import pytest

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = ROOT / "src" / "python" / "engine"


def _discover_disk_submodules() -> set[str]:
    found: set[str] = set()
    for entry in ENGINE_DIR.iterdir():
        if entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py":
            found.add(entry.stem)
        elif entry.is_dir() and (entry / "__init__.py").is_file():
            found.add(entry.name)
    return found


class TestPublicExportsAndRegistry:
    def test_all_exports_exist_and_match_contract(self) -> None:
        expected = {
            "MAX_SUBMODULE_NAME_LEN",
            "SUBMODULES",
            "available_submodules",
            "load_submodule",
            "validate_submodule_name",
        }
        assert set(engine.__all__) == expected
        for name in engine.__all__:
            assert hasattr(engine, name)

    def test_submodules_registry_matches_filesystem(self) -> None:
        disk_submodules = _discover_disk_submodules()
        assert isinstance(engine.SUBMODULES, frozenset)
        assert engine.SUBMODULES == disk_submodules

    def test_available_submodules_is_sorted_immutable_tuple(self) -> None:
        available = engine.available_submodules()
        assert isinstance(available, tuple)
        assert available == tuple(sorted(engine.SUBMODULES))
        assert len(available) == len(engine.SUBMODULES)

    def test_dir_lists_public_api_and_submodules(self) -> None:
        names = dir(engine)
        assert names == sorted(names)
        for export in engine.__all__:
            assert export in names
        for sub in ("dtypes", "layout", "model", "sampler", "tokenizer"):
            assert sub in names


class TestNormalPaths:
    def test_validate_submodule_name_accepts_valid_identifiers_and_exact_length_boundary(self) -> None:
        assert engine.validate_submodule_name("dtypes") == "dtypes"
        assert engine.validate_submodule_name("kv_cache") == "kv_cache"
        boundary_name = "a" * engine.MAX_SUBMODULE_NAME_LEN
        assert engine.validate_submodule_name(boundary_name) == boundary_name

    def test_load_submodule_returns_module(self) -> None:
        mod = engine.load_submodule("dtypes")
        assert isinstance(mod, ModuleType)
        assert mod.__name__ == "engine.dtypes"

    def test_lazy_attribute_access_and_from_import_compatibility(self) -> None:
        mod = engine.__getattr__("dtypes")
        assert isinstance(mod, ModuleType)
        assert mod.__name__ == "engine.dtypes"

        from engine import dtypes as imported_dtypes

        assert imported_dtypes is mod


class TestBoundaryAndMalformedInputGuards:
    @pytest.mark.parametrize("bad_name", [None, 123, 3.14, b"dtypes", ["dtypes"], {"name": "dtypes"}])
    def test_validate_and_load_reject_non_str(self, bad_name: Any) -> None:
        with pytest.raises(TypeError, match="must be str"):
            engine.validate_submodule_name(bad_name)
        with pytest.raises(TypeError, match="must be str"):
            engine.load_submodule(bad_name)

    @pytest.mark.parametrize("bad_name", ["", " ", "\t\n"])
    def test_rejects_empty_or_whitespace_only(self, bad_name: str) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            engine.validate_submodule_name(bad_name)

    @pytest.mark.parametrize("bad_name", [" dtypes", "dtypes ", "\tdtypes\n"])
    def test_rejects_leading_or_trailing_whitespace(self, bad_name: str) -> None:
        with pytest.raises(ValueError, match="leading or trailing whitespace"):
            engine.validate_submodule_name(bad_name)

    @pytest.mark.parametrize("length", [engine.MAX_SUBMODULE_NAME_LEN + 1, 100_000])
    def test_rejects_overlong_and_extreme_length_names(self, length: int) -> None:
        oversized = "a" * length
        with pytest.raises(ValueError, match="exceeds maximum length"):
            engine.validate_submodule_name(oversized)
        with pytest.raises(ValueError, match="exceeds maximum length"):
            engine.load_submodule(oversized)

    def test_rejects_nul_bytes(self) -> None:
        with pytest.raises(ValueError, match="NUL bytes"):
            engine.validate_submodule_name("dtypes\x00evil")

    @pytest.mark.parametrize("path_like", ["../llm", "a/b", "a\\b", "engine.dtypes", "."])
    def test_rejects_path_and_dotted_names(self, path_like: str) -> None:
        with pytest.raises(ValueError, match="single module identifier"):
            engine.validate_submodule_name(path_like)

    @pytest.mark.parametrize("private_name", ["_private", "__init__", "__builtins__"])
    def test_rejects_private_and_dunder_names(self, private_name: str) -> None:
        with pytest.raises(ValueError, match="private or dunder"):
            engine.validate_submodule_name(private_name)

    @pytest.mark.parametrize("invalid_ident", ["123abc", "foo-bar", "import", "class", "αβγ", "foo bar"])
    def test_rejects_non_ascii_keywords_and_invalid_identifiers(self, invalid_ident: str) -> None:
        with pytest.raises(ValueError, match="valid ASCII Python identifier"):
            engine.validate_submodule_name(invalid_ident)

    def test_unknown_submodule_raises_module_not_found_and_attribute_error(self) -> None:
        unknown = "nonexistent_engine_submodule"
        with pytest.raises(ModuleNotFoundError, match="unknown engine submodule"):
            engine.load_submodule(unknown)
        with pytest.raises(AttributeError, match="has no attribute"):
            engine.__getattr__(unknown)

    def test_getattr_rejects_non_str(self) -> None:
        with pytest.raises(TypeError, match="attribute name must be str"):
            engine.__getattr__(42)  # type: ignore[arg-type]
