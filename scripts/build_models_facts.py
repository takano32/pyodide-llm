#!/usr/bin/env python3
"""scripts/build_models_facts.py (T968.3, T2604): Python SSOT model-picker metadata & family facts builder.

Derives normalized model-picker summary facts (family counts, tags, Japanese/thinking/vision flags,
and license keys) directly from `catalog/models.json` so `src/models/` can consume build-time
Python-generated data instead of duplicating classification logic in TypeScript.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"


def build_models_facts(catalog_path: Path = CATALOG_PATH) -> dict[str, Any]:
    path = Path(catalog_path)
    if not path.is_file():
        raise FileNotFoundError(f"Catalog file not found: {path}")
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in catalog {path}: {exc}") from exc

    if not isinstance(catalog, dict):
        raise ValueError(f"Catalog root must be a JSON object: {path}")
    catalog_dict = cast(dict[str, Any], catalog)

    raw_models = catalog_dict.get("models", [])
    if not isinstance(raw_models, list):
        raise ValueError(f"Catalog 'models' must be a JSON array: {path}")
    models = cast(list[Any], raw_models)

    raw_licenses = catalog_dict.get("licenses", {})
    if not isinstance(raw_licenses, dict):
        raise ValueError(f"Catalog 'licenses' must be a JSON object: {path}")
    licenses = cast(dict[Any, Any], raw_licenses)

    by_group: dict[str, int] = {}
    japanese_count = 0
    thinking_count = 0
    vision_count = 0
    for idx, raw_m in enumerate(models):
        if not isinstance(raw_m, dict):
            raise ValueError(f"Catalog model entry at index {idx} must be a JSON object: {path}")
        m = cast(dict[str, Any], raw_m)
        grp = m.get("group") or "site"
        if not isinstance(grp, str):
            raise ValueError(f"Catalog model group at index {idx} must be a string: {path}")
        by_group[grp] = by_group.get(grp, 0) + 1
        if m.get("japanese"):
            japanese_count += 1
        if m.get("thinks"):
            thinking_count += 1
        raw_hf = m.get("hf")
        if isinstance(raw_hf, dict) and cast(dict[str, Any], raw_hf).get("mmproj"):
            vision_count += 1

    return {
        "version": catalog_dict.get("version", 1),
        "defaultModel": catalog_dict.get("defaultModel"),
        "totalModels": len(models),
        "byGroup": dict(sorted(by_group.items())),
        "japaneseCount": japanese_count,
        "thinkingCount": thinking_count,
        "visionCount": vision_count,
        "licenseKeys": sorted(str(k) for k in licenses),
    }


def serialize_models_facts(facts: dict[str, Any]) -> str:
    return json.dumps(facts, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic model-picker summary facts from catalog/models.json.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Path to catalog models.json (default: catalog/models.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to write deterministic JSON facts.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that --output matches the freshly generated JSON without writing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print deterministic JSON facts to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.check and args.output is None:
        parser.error("--check requires --output")

    try:
        facts = build_models_facts(args.catalog)
    except (FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
        print(f"build_models_facts: error: {exc}", file=sys.stderr)
        return 1

    serialized = serialize_models_facts(facts)

    if args.output is not None:
        out_path: Path = args.output
        if args.check:
            if not out_path.is_file():
                print(f"build_models_facts: drift: missing output file {out_path}", file=sys.stderr)
                return 1
            existing = out_path.read_text(encoding="utf-8")
            if existing != serialized:
                print(f"build_models_facts: drift: {out_path} is out of date", file=sys.stderr)
                return 1
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not out_path.is_file() or out_path.read_text(encoding="utf-8") != serialized:
                out_path.write_text(serialized, encoding="utf-8")

    if args.json:
        sys.stdout.write(serialized)
    else:
        print(
            f"build_models_facts: ok ({facts['totalModels']} models; "
            f"ja={facts['japaneseCount']}, think={facts['thinkingCount']}, vision={facts['visionCount']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
