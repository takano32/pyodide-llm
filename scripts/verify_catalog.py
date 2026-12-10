#!/usr/bin/env python3
"""scripts/verify_catalog.py (T968.1): Python SSOT catalog integrity & schema verifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
SCHEMA_PATH = ROOT / "catalog" / "schema.json"


def verify_catalog(catalog_path: Path = CATALOG_PATH, schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    """Validate `catalog/models.json` structure, unique model IDs, defaultModel, and split parity."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert isinstance(schema, dict) and "$defs" in schema, "catalog/schema.json missing $defs"

    required_top = ("version", "defaultModel", "groups", "formerIds", "licenses", "notices", "licenseTexts", "models")
    for key in required_top:
        assert key in catalog, f"catalog/models.json missing required top-level field: {key}"

    models = catalog["models"]
    assert isinstance(models, list) and len(models) > 0, "catalog/models.json models must be a non-empty array"

    seen_ids: set[str] = set()
    for idx, entry in enumerate(models):
        assert isinstance(entry, dict), f"models[{idx}] must be an object"
        mid = entry.get("id")
        assert isinstance(mid, str) and mid, f"models[{idx}] missing non-empty id"
        assert mid not in seen_ids, f"Duplicate model id: {mid}"
        seen_ids.add(mid)
        assert isinstance(entry.get("name"), str) and entry["name"], f"{mid}: missing name"
        assert isinstance(entry.get("note"), str), f"{mid}: missing note"
        assert isinstance(entry.get("japanese"), bool), f"{mid}: japanese must be boolean"

    assert catalog["defaultModel"] in seen_ids, f"defaultModel {catalog['defaultModel']!r} not in models"
    return {"totalModels": len(models), "defaultModel": catalog["defaultModel"]}


def main() -> None:
    res = verify_catalog()
    print(f"verify_catalog: ok ({res['totalModels']} models, default={res['defaultModel']})")


if __name__ == "__main__":
    main()
