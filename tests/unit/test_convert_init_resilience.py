"""Resilience, boundary, and public API contract tests for src/python/convert/__init__.py (T1501)."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import convert
import pytest

ROOT = Path(__file__).resolve().parents[2]
CONVERT_DIR = ROOT / "src" / "python" / "convert"


def _discover_disk_submodules() -> set[str]:
    found: set[str] = set()
    for entry in CONVERT_DIR.iterdir():
        if entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py" and not entry.name.startswith("_"):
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
        assert set(convert.__all__) == expected
        for name in convert.__all__:
            assert hasattr(convert, name)

    def test_submodules_registry_matches_filesystem(self) -> None:
        disk_submodules = _discover_disk_submodules()
        assert isinstance(convert.SUBMODULES, frozenset)
        assert convert.SUBMODULES == disk_submodules

    def test_available_submodules_is_sorted_immutable_tuple(self) -> None:
        available = convert.available_submodules()
        assert isinstance(available, tuple)
        assert available == tuple(sorted(convert.SUBMODULES))
        assert len(available) == len(convert.SUBMODULES)

    def test_dir_lists_public_api_and_submodules(self) -> None:
        names = dir(convert)
        assert names == sorted(names)
        for export in convert.__all__:
            assert export in names
        for sub in ("version", "config", "families", "gguf", "stream"):
            assert sub in names


class TestNormalPaths:
    def test_validate_submodule_name_accepts_valid_identifiers(self) -> None:
        assert convert.validate_submodule_name("version") == "version"
        assert convert.validate_submodule_name("gguf_header") == "gguf_header"
        boundary_name = "a" * convert.MAX_SUBMODULE_NAME_LEN
        assert convert.validate_submodule_name(boundary_name) == boundary_name

    def test_load_submodule_returns_module(self) -> None:
        mod = convert.load_submodule("version")
        assert isinstance(mod, ModuleType)
        assert mod.__name__ == "convert.version"

    def test_lazy_attribute_access_and_from_import_compatibility(self) -> None:
        mod = convert.__getattr__("version")
        assert isinstance(mod, ModuleType)
        assert mod.__name__ == "convert.version"

        from convert import version as imported_version

        assert imported_version is mod

    def test_reimport_convert_is_idempotent(self) -> None:
        reloaded = importlib.import_module("convert")
        assert reloaded is convert


class TestBoundaryAndMalformedInputs:
    @pytest.mark.parametrize("bad_input", [None, 0, 123, 3.14, b"version", ["version"], {"name": "version"}])
    def test_validate_rejects_non_string_types(self, bad_input: Any) -> None:
        with pytest.raises(TypeError, match="must be str"):
            convert.validate_submodule_name(bad_input)

    @pytest.mark.parametrize(
        "malformed",
        [
            "",
            "   ",
            "\t\n",
            " version",
            "version ",
            "a" * (convert.MAX_SUBMODULE_NAME_LEN + 1),
            "version\x00",
            "\x00version",
            "../llm",
            "families/llama",
            "families\\llama",
            "version.py",
            "families.llama",
            "__init__",
            "_private",
            "123invalid",
            "bad-hyphen",
            "bad space",
            "class",
            "import",
            "日本語",
            "v\u00e9rsion",
        ],
    )
    def test_validate_rejects_malformed_or_corrupted_names(self, malformed: str) -> None:
        with pytest.raises(ValueError):
            convert.validate_submodule_name(malformed)

    def test_load_submodule_rejects_unknown_valid_identifier(self) -> None:
        with pytest.raises(ModuleNotFoundError, match="unknown convert submodule 'nonexistent_module'"):
            convert.load_submodule("nonexistent_module")

    def test_load_submodule_propagates_validation_errors(self) -> None:
        with pytest.raises(TypeError):
            convert.load_submodule(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            convert.load_submodule("../engine")
        with pytest.raises(ValueError):
            convert.load_submodule("__init__")

    def test_getattr_rejects_unknown_and_non_string_attributes(self) -> None:
        with pytest.raises(AttributeError, match="has no attribute 'definitely_missing'"):
            _ = convert.definitely_missing  # type: ignore[attr-defined]
        with pytest.raises(AttributeError, match="has no attribute '__nonexistent__'"):
            convert.__getattr__("__nonexistent__")
        with pytest.raises(TypeError, match="attribute name must be str"):
            convert.__getattr__(123)  # type: ignore[arg-type]
