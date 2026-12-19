#!/usr/bin/env python3
"""scripts/build_catalog_split.py (T968.1, T968.3, T1141): Python SSOT catalog split generator.

Reads `catalog/models.json` and emits byte-identical:
  - `catalog/generated/index.json`
  - `catalog/generated/recipes.json`
Verifies lossless round-trip reconstruction and size budget (<50% of minified catalog).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
GENERATED_DIR = ROOT / "catalog" / "generated"
INDEX_PATH = GENERATED_DIR / "index.json"
RECIPES_PATH = GENERATED_DIR / "recipes.json"


DEVICE_CLASS_IPHONE_SE_MAX = 700_000_000
DEVICE_CLASS_ANDROID_8GB_MAX = 2_600_000_000


def derive_device_class(download_bytes: int | float) -> str:
    """Classify a catalog entry into a recommended device tier (T1156)."""
    size = int(download_bytes)
    if size <= DEVICE_CLASS_IPHONE_SE_MAX:
        return "iphone-se"
    if size <= DEVICE_CLASS_ANDROID_8GB_MAX:
        return "android-8gb"
    return "desktop-gpu"


def derive_tags(entry: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    if entry.get("japanese"):
        tags.append("japanese")
    if entry.get("thinks"):
        tags.append("thinking")
    raw_hf = entry.get("hf")
    hf: dict[str, Any] | None = cast(dict[str, Any], raw_hf) if isinstance(raw_hf, dict) else None
    if hf is not None and hf.get("mmproj"):
        tags.append("vision")
    if entry.get("translation") or entry.get("pfml"):
        tags.append("translation")
    if hf is not None and isinstance(hf.get("weights"), str) and str(hf["weights"]).lower().endswith(".gguf"):
        tags.append("gguf")
    if entry.get("weights") in ("ternary", "binary"):
        tags.append(entry["weights"])
    return tags


def split_catalog(catalog: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    index_models: list[dict[str, Any]] = []
    recipe_map: dict[str, dict[str, Any]] = {}

    for entry in catalog["models"]:
        group = entry.get("group") or "site"
        thinking = bool(entry.get("thinks"))
        raw_hf = entry.get("hf")
        hf: dict[str, Any] | None = cast(dict[str, Any], raw_hf) if isinstance(raw_hf, dict) else None
        vision = bool(hf is not None and hf.get("mmproj"))
        dl = entry.get("download")
        download = dl if isinstance(dl, (int, float)) and not isinstance(dl, bool) else int(entry.get("bytes", 0))

        index_models.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "group": group,
                "japanese": entry["japanese"],
                "thinking": thinking,
                "vision": vision,
                "download": download,
                "note": entry["note"],
                "tags": derive_tags(entry),
                "deviceClass": derive_device_class(download),
            }
        )

        recipe: dict[str, Any] = {}
        for key, value in entry.items():
            if key in ("id", "name", "note", "japanese"):
                continue
            if key == "group" and value != "site":
                continue
            if key == "thinks" and value is True:
                continue
            if key == "download" and "hf" in entry:
                continue
            recipe[key] = value
        recipe_map[entry["id"]] = recipe

    index = {
        "version": catalog["version"],
        "defaultModel": catalog["defaultModel"],
        "groups": catalog["groups"],
        "formerIds": catalog["formerIds"],
        "models": index_models,
    }
    recipes = {
        "version": catalog["version"],
        "licenses": catalog["licenses"],
        "notices": catalog["notices"],
        "licenseTexts": catalog["licenseTexts"],
        "recipes": recipe_map,
    }
    return index, recipes


def reconstruct_catalog(
    index: dict[str, Any],
    recipes: dict[str, Any],
    schema_ref: str = "./schema.json",
) -> dict[str, Any]:
    models: list[dict[str, Any]] = []
    for item in index["models"]:
        recipe = recipes["recipes"].get(item["id"])
        if recipe is None:
            raise AssertionError(f'Missing recipe for model id "{item["id"]}"')
        entry = {
            **recipe,
            "id": item["id"],
            "name": item["name"],
            "note": item["note"],
            "japanese": item["japanese"],
        }
        if item["group"] != "site":
            entry["group"] = item["group"]
        if item["thinking"] and "thinks" not in recipe:
            entry["thinks"] = True
        if "hf" in recipe and "download" not in recipe:
            entry["download"] = item["download"]
        models.append(entry)

    return {
        "$schema": schema_ref,
        "version": index["version"],
        "defaultModel": index["defaultModel"],
        "groups": index["groups"],
        "formerIds": index["formerIds"],
        "licenses": recipes["licenses"],
        "notices": recipes["notices"],
        "licenseTexts": recipes["licenseTexts"],
        "models": models,
    }


def _dump_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def build_catalog_split(
    catalog_path: Path = CATALOG_PATH,
    index_path: Path = INDEX_PATH,
    recipes_path: Path = RECIPES_PATH,
    check_only: bool = False,
) -> dict[str, Any]:
    raw_catalog = catalog_path.read_text(encoding="utf-8")
    catalog = json.loads(raw_catalog)
    index, recipes = split_catalog(catalog)

    index_json = _dump_compact(index)
    recipes_json = _dump_compact(recipes)

    if check_only:
        existing_index = index_path.read_text(encoding="utf-8") if index_path.is_file() else ""
        existing_recipes = recipes_path.read_text(encoding="utf-8") if recipes_path.is_file() else ""
        if existing_index != index_json or existing_recipes != recipes_json:
            raise SystemExit(
                "catalog/generated/{index,recipes}.json is out of sync with catalog/models.json; "
                "run `python3 scripts/build_catalog_split.py`"
            )
    else:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        recipes_path.parent.mkdir(parents=True, exist_ok=True)
        if not index_path.is_file() or index_path.read_text(encoding="utf-8") != index_json:
            index_path.write_text(index_json, encoding="utf-8")
        if not recipes_path.is_file() or recipes_path.read_text(encoding="utf-8") != recipes_json:
            recipes_path.write_text(recipes_json, encoding="utf-8")

    reconstructed = reconstruct_catalog(
        json.loads(index_path.read_text(encoding="utf-8")),
        json.loads(recipes_path.read_text(encoding="utf-8")),
        catalog.get("$schema", "./schema.json"),
    )
    if reconstructed != catalog:
        raise AssertionError("Split catalog did not round-trip losslessly")

    catalog_bytes = len(raw_catalog.encode("utf-8"))
    catalog_min_bytes = len(json.dumps(catalog, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    index_bytes = len(index_json.encode("utf-8"))
    recipes_bytes = len(recipes_json.encode("utf-8"))
    if index_bytes >= catalog_min_bytes * 0.5:
        raise AssertionError(f"Expected index.json ({index_bytes} B) < 50% of minified catalog ({catalog_min_bytes} B)")

    return {
        "totalModels": len(index["models"]),
        "catalogBytes": catalog_bytes,
        "catalogMinifiedBytes": catalog_min_bytes,
        "indexBytes": index_bytes,
        "recipesBytes": recipes_bytes,
    }


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    if any(a in ("-h", "--help") for a in args):
        print("Usage: python3 scripts/build_catalog_split.py [--check] [--help]")
        return
    unknown = [a for a in args if a not in ("--check",)]
    if unknown:
        print(f"ERROR: unknown option(s): {' '.join(unknown)}", file=sys.stderr)
        raise SystemExit(2)
    check_only = "--check" in args
    stats = build_catalog_split(check_only=check_only)
    pct_full = stats["indexBytes"] / stats["catalogBytes"] * 100
    pct_min = stats["indexBytes"] / stats["catalogMinifiedBytes"] * 100
    suffix = ", verified 0 drift" if check_only else ""
    print(
        f"build_catalog_split: ok ({stats['totalModels']} models; index.json={stats['indexBytes']} B = "
        f"{pct_full:.1f}% of catalog/models.json [{stats['catalogBytes']} B], "
        f"{pct_min:.1f}% of minified [{stats['catalogMinifiedBytes']} B]; "
        f"recipes.json={stats['recipesBytes']} B; lossless round-trip verified{suffix})"
    )


if __name__ == "__main__":
    main()
