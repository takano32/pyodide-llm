#!/usr/bin/env python3
"""scripts/export_catalog.py (T790.1 / T2614 / T3136.1.1): exports MODELS, GROUPS, LICENSES,
NOTICES, LICENSE_TEXTS, DEFAULT_MODEL, and FORMER_IDS from the generated split catalog
(catalog/generated/{index,recipes}.json) into declarative catalog/models.json with 1-to-1 parity.

Usage:
  python3 scripts/export_catalog.py [--output <path>] [--help]
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
INDEX_PATH = ROOT / "catalog" / "generated" / "index.json"
RECIPES_PATH = ROOT / "catalog" / "generated" / "recipes.json"

USAGE = (
    "Usage: python3 scripts/export_catalog.py [--output <path>] [--help]\n\n"
    "Options:\n"
    "  -o, --output <path>  Destination JSON path (default: catalog/models.json)\n"
    "  -h, --help           Show this help message\n"
)


@dataclass(frozen=True)
class CliOptions:
    help: bool
    output_path: Path


def parse_cli_args(argv: list[str] | tuple[str, ...]) -> CliOptions:
    """Parse and validate CLI arguments without mutating process state."""
    help_flag = False
    output_path = CATALOG_PATH

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            help_flag = True
            i += 1
            continue
        if arg in ("-o", "--output"):
            if i + 1 >= len(argv):
                raise ValueError(f"Missing value for {arg}")
            nxt = argv[i + 1]
            if nxt.strip() == "" or nxt.startswith("-"):
                raise ValueError(f"Missing value for {arg}")
            output_path = Path(nxt).resolve()
            i += 2
            continue
        if arg.startswith("--output="):
            value = arg[len("--output=") :]
            if value.strip() == "":
                raise ValueError("Missing value for --output")
            output_path = Path(value).resolve()
            i += 1
            continue
        raise ValueError(f"Unknown argument: {arg}")

    return CliOptions(help=help_flag, output_path=output_path)


def strip_undefined(value: Any) -> Any:
    """Recursively strip None values from dicts (parity with TS stripUndefined)."""
    if isinstance(value, list):
        return [strip_undefined(item) for item in cast(list[Any], value)]
    if isinstance(value, dict):
        return {k: strip_undefined(v) for k, v in cast(dict[Any, Any], value).items() if v is not None}
    return value


def build_catalog_document(
    index_path: Path = INDEX_PATH,
    recipes_path: Path = RECIPES_PATH,
) -> dict[str, Any]:
    """Reconstruct the full declarative catalog document from split catalog artifacts."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_catalog_split

    index = json.loads(index_path.read_text(encoding="utf-8"))
    recipes = json.loads(recipes_path.read_text(encoding="utf-8"))
    return strip_undefined(build_catalog_split.reconstruct_catalog(index, recipes, "./schema.json"))


def export_catalog(target_path: Path | str = CATALOG_PATH) -> dict[str, Any]:
    """Export the catalog JSON to target_path and return a deterministic summary."""
    raw_target = str(target_path)
    if raw_target.strip() == "":
        raise ValueError("Output path must not be empty")
    dest = Path(raw_target)
    if dest.exists() and dest.is_dir():
        raise ValueError(f"Output path is a directory: {dest}")

    catalog = build_catalog_document()
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"
    dest.write_text(text, encoding="utf-8")

    hf_count = sum(1 for entry in catalog["models"] if entry.get("group") == "hf")
    return {
        "targetPath": str(dest),
        "bytes": len(text.encode("utf-8")),
        "totalModels": len(catalog["models"]),
        "hfModels": hf_count,
        "licenses": len(catalog["licenses"]),
        "groups": len(catalog["groups"]),
    }


def run_cli(argv: list[str] | tuple[str, ...]) -> int:
    try:
        options = parse_cli_args(argv)
        if options.help:
            sys.stdout.write(USAGE)
            return 0
        summary = export_catalog(options.output_path)
        display_target = os.path.relpath(summary["targetPath"], ROOT) or summary["targetPath"]
        print(
            f"export_catalog: wrote {summary['totalModels']} models ({summary['hfModels']} hf), "
            f"{summary['groups']} groups, {summary['licenses']} licenses "
            f"({summary['bytes']} bytes) -> {display_target}"
        )
        return 0
    except Exception as exc:
        print(f"export_catalog: error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return run_cli(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    raise SystemExit(main())
