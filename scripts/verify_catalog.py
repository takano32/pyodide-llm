#!/usr/bin/env python3
"""scripts/verify_catalog.py (T968.1, T1414, T1492): Python SSOT catalog schema & semantic verifier.

Validates `catalog/models.json` against `catalog/schema.json` and enforces all semantic
invariants (unique model IDs, `defaultModel`, `formerIds`, license coverage for all referenced
repos, `shares` referential integrity, quantization dtype allowlist, positive finite sizes,
and optional `family`/`arch` non-empty strings).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _verify_catalog_schema import (
    validate_against_schema as validate_against_schema,
)
from _verify_catalog_semantics import (
    NON_HF_EXEMPT_IDS as NON_HF_EXEMPT_IDS,
)
from _verify_catalog_semantics import (
    PINNED_REV_RE as PINNED_REV_RE,
)
from _verify_catalog_semantics import (
    PLACEHOLDER_VALUES as PLACEHOLDER_VALUES,
)
from _verify_catalog_semantics import (
    VALID_DTYPES as VALID_DTYPES,
)
from _verify_catalog_semantics import (
    VALID_GROUPS as VALID_GROUPS,
)
from _verify_catalog_semantics import (
    VALID_TASKS as VALID_TASKS,
)
from _verify_catalog_semantics import (
    validate_catalog_licenses_and_attributions as validate_catalog_licenses_and_attributions,
)
from _verify_catalog_semantics import (
    validate_catalog_semantics as validate_catalog_semantics,
)
from _verify_catalog_semantics import (
    validate_model_license_and_attribution as validate_model_license_and_attribution,
)

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
SCHEMA_PATH = ROOT / "catalog" / "schema.json"


def verify_catalog(catalog_path: Path = CATALOG_PATH, schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    """Validate `catalog/models.json` against schema and semantic invariants."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    schema_errors, _ = validate_against_schema(schema, schema, catalog)
    if schema_errors:
        sample = "\n".join(schema_errors[:20])
        raise AssertionError(f"catalog/models.json failed schema validation:\n{sample}")

    semantic_errors = validate_catalog_semantics(catalog)
    if semantic_errors:
        sample = "\n".join(semantic_errors[:20])
        raise AssertionError(f"catalog/models.json failed semantic validation:\n{sample}")

    return {
        "totalModels": len(catalog["models"]),
        "defaultModel": catalog["defaultModel"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate catalog/models.json against catalog/schema.json and semantic invariants."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CATALOG_PATH,
        help="Path to catalog JSON file (default: catalog/models.json)",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=SCHEMA_PATH,
        help="Path to catalog JSON Schema file (default: catalog/schema.json)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable deterministic JSON output",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = verify_catalog(catalog_path=args.catalog, schema_path=args.schema)
    except (OSError, json.JSONDecodeError, ValueError, AssertionError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, sort_keys=True))
        else:
            print(f"verify_catalog: error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        payload = {"ok": True, "totalModels": res["totalModels"], "defaultModel": res["defaultModel"]}
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(f"verify_catalog: ok ({res['totalModels']} models, default={res['defaultModel']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
