"""T3161.1.2: Verify line-count ceilings, re-export compatibility, and zero circular imports for split convert modules."""

from __future__ import annotations

import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONVERT_DIR = ROOT / "src" / "python" / "convert"

LINE_CEILING = 750

SPLIT_MODULES: dict[str, tuple[str, ...]] = {
    "families/__init__.py": (
        "families/__init__.py",
        "families/registry.py",
        "families/aliases.py",
        "families/suggestions.py",
    ),
    "imatrix.py": (
        "imatrix.py",
        "imatrix_io.py",
        "imatrix_profiles.py",
    ),
}

EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "convert.families": (
        "ArchitectureSuggestion",
        "FAMILIES",
        "Family",
        "GGUF",
        "GGUF_ARCH_ALIASES",
        "GGUF_DELEGATES",
        "KNOWN_ARCHITECTURES",
        "LAYOUTS",
        "MODEL_TYPE_ALIASES",
        "MULTIMODAL_MODEL_TYPE_ALIASES",
        "TEXT_CONFIG_KEYS",
        "by_gguf",
        "extract_architectures",
        "family_of",
        "format_unknown_architecture_warning",
        "gguf_delegate_of",
        "is_multimodal_config",
        "named",
        "normalize_model_type",
        "of_layout",
        "resolve_gguf_arch",
        "resolve_gguf_family",
        "suggest_family_for_architecture",
        "titles",
        "unwrap_text_config",
    ),
    "convert.imatrix": (
        "DEFAULT_JA_CODE_CORPUS",
        "ImatrixCollector",
        "ImatrixData",
        "ImatrixEntry",
        "MIXED_PRECISION_PLAN_VERSION",
        "MIXED_PRECISION_PROFILES",
        "MixedPrecisionProfile",
        "SUPPORTED_MIXED_PRECISION_DTYPES",
        "build_mixed_precision_plan",
        "canonicalize_layer_name",
        "classify_calibration_domains",
        "evaluate_imatrix_shift",
        "get_mixed_precision_profile",
        "layer_sensitivity_score",
        "merge_imatrix",
        "parse_imatrix_text",
        "quantize_binary_imatrix",
        "quantize_ternary_imatrix",
        "read_imatrix",
        "read_imatrix_gguf",
        "read_mixed_precision_plan",
        "resolve_importance",
        "resolve_layer_precision",
        "summarize_imatrix",
        "validate_mixed_precision_plan",
        "weighted_quantization_mse",
        "write_imatrix",
        "write_mixed_precision_plan",
    ),
}


def test_split_modules_under_line_ceiling() -> None:
    for entry, group in SPLIT_MODULES.items():
        for rel_path in group:
            path = CONVERT_DIR / rel_path
            if not path.is_file():
                raise AssertionError(f"Missing split module for {entry}: {path}")
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count >= LINE_CEILING:
                raise AssertionError(f"{rel_path} has {line_count} lines (ceiling < {LINE_CEILING})")


def test_reexports_preserved() -> None:
    for mod_name, symbols in EXPECTED_EXPORTS.items():
        mod = importlib.import_module(mod_name)
        for sym in symbols:
            if not hasattr(mod, sym):
                raise AssertionError(f"{mod_name} missing re-export: {sym}")


def test_submodules_import_without_cycles() -> None:
    for mod_name in (
        "convert.families.registry",
        "convert.families.aliases",
        "convert.families.suggestions",
        "convert.families",
        "convert.imatrix_io",
        "convert.imatrix_profiles",
        "convert.imatrix",
    ):
        mod = importlib.import_module(mod_name)
        if mod is None:
            raise AssertionError(f"Failed to import {mod_name}")


def test_no_suppressions_or_runtime_asserts_in_split_modules() -> None:
    forbidden = ("# noqa", "# type: ignore", "# pyright: ignore")
    for group in SPLIT_MODULES.values():
        for rel_path in group:
            text = (CONVERT_DIR / rel_path).read_text(encoding="utf-8")
            for marker in forbidden:
                if marker in text:
                    raise AssertionError(f"Forbidden suppression {marker!r} found in {rel_path}")
            for lineno, line in enumerate(text.splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("assert "):
                    raise AssertionError(f"Runtime assert found in {rel_path}:{lineno}")
