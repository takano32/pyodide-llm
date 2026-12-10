#!/usr/bin/env python3
"""scripts/build_models_facts.py (T968.3): Python SSOT model-picker metadata & family facts builder.

Derives normalized model-picker summary facts (family counts, tags, Japanese/thinking/vision flags,
and license keys) directly from `catalog/models.json` so `src/models/` can consume build-time
Python-generated data instead of duplicating classification logic in TypeScript.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"


def build_models_facts(catalog_path: Path = CATALOG_PATH) -> dict[str, Any]:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    models = catalog.get("models", [])
    by_group: dict[str, int] = {}
    japanese_count = 0
    thinking_count = 0
    vision_count = 0
    for m in models:
        grp = m.get("group") or "site"
        by_group[grp] = by_group.get(grp, 0) + 1
        if m.get("japanese"):
            japanese_count += 1
        if m.get("thinks"):
            thinking_count += 1
        hf = m.get("hf")
        if isinstance(hf, dict) and hf.get("mmproj"):
            vision_count += 1
    return {
        "version": catalog.get("version", 1),
        "defaultModel": catalog.get("defaultModel"),
        "totalModels": len(models),
        "byGroup": dict(sorted(by_group.items())),
        "japaneseCount": japanese_count,
        "thinkingCount": thinking_count,
        "visionCount": vision_count,
        "licenseKeys": sorted(catalog.get("licenses", {}).keys()),
    }


def main() -> None:
    facts = build_models_facts()
    print(
        f"build_models_facts: ok ({facts['totalModels']} models; "
        f"ja={facts['japaneseCount']}, think={facts['thinkingCount']}, vision={facts['visionCount']})"
    )


if __name__ == "__main__":
    main()
