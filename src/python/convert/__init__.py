"""The parts of the converter (T347). ``src/python/llama2_convert.py`` is the window: import from there.

Provides strict lazy submodule resolution and input validation for the ``convert`` package (T1501).
"""

from __future__ import annotations

import importlib
import keyword
from types import ModuleType
from typing import Final

MAX_SUBMODULE_NAME_LEN: Final[int] = 64

SUBMODULES: Final[frozenset[str]] = frozenset(
    {
        "awq_gptq",
        "beginning",
        "checkpoint",
        "conduct",
        "conduct_sources",
        "config",
        "conversion",
        "families",
        "fp8",
        "gguf",
        "gguf_header",
        "gguf_mapping",
        "gguf_split",
        "gguf_tokenizer",
        "gguf_validate",
        "grids",
        "grids_iq1s",
        "hf_mirror",
        "imatrix",
        "imatrix_io",
        "imatrix_profiles",
        "lora",
        "manifest",
        "mlx",
        "mxfp4",
        "plan",
        "profile",
        "quant_formats",
        "readers",
        "sources",
        "stream",
        "superblocks",
        "template",
        "tokenizer",
        "tokenizer_sp",
        "version",
        "vocabulary",
        "weight_stats",
    }
)

__all__: Final[tuple[str, ...]] = (
    "MAX_SUBMODULE_NAME_LEN",
    "SUBMODULES",
    "available_submodules",
    "load_submodule",
    "validate_submodule_name",
)


def validate_submodule_name(name: str) -> str:
    """Validate that ``name`` is a safe, well-formed public ``convert`` submodule identifier."""
    if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"convert submodule name must be str, got {type(name).__name__}")
    if not name or not name.strip():
        raise ValueError("convert submodule name must not be empty")
    if len(name) > MAX_SUBMODULE_NAME_LEN:
        raise ValueError(
            f"convert submodule name exceeds maximum length ({len(name)} > {MAX_SUBMODULE_NAME_LEN})"
        )
    if name != name.strip():
        raise ValueError(f"convert submodule name must not have leading or trailing whitespace: {name!r}")
    if "\x00" in name:
        raise ValueError("convert submodule name must not contain NUL bytes")
    if "/" in name or "\\" in name or "." in name:
        raise ValueError(f"convert submodule name must be a single module identifier, not a path: {name!r}")
    if name.startswith("_"):
        raise ValueError(f"convert submodule name must not be private or dunder: {name!r}")
    if not name.isascii() or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"convert submodule name is not a valid ASCII Python identifier: {name!r}")
    return name


def available_submodules() -> tuple[str, ...]:
    """Return the sorted tuple of registered ``convert`` submodule names."""
    return tuple(sorted(SUBMODULES))


def load_submodule(name: str) -> ModuleType:
    """Validate and lazily import a registered ``convert`` submodule by name."""
    validated = validate_submodule_name(name)
    if validated not in SUBMODULES:
        raise ModuleNotFoundError(
            f"unknown convert submodule {validated!r}",
            name=f"{__name__}.{validated}",
        )
    return importlib.import_module(f"{__name__}.{validated}")


def __getattr__(name: str) -> ModuleType:
    """Lazily resolve registered ``convert`` submodules on attribute access (PEP 562)."""
    if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"attribute name must be str, got {type(name).__name__}")
    if name in SUBMODULES:
        return load_submodule(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose both package-level helpers and registered submodules for introspection."""
    return sorted(set(globals()) | set(SUBMODULES))
