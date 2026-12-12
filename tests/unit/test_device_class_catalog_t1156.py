"""tests/unit/test_device_class_catalog_t1156.py (T1156): Unit and contract tests verifying
recommended device class metadata (`iphone-se` / `android-8gb` / `desktop-gpu`) across
`catalog/generated/index.json` and `src/models/picker-meta.ts`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_catalog_split


def test_derive_device_class_boundaries() -> None:
    assert build_catalog_split.derive_device_class(0) == "iphone-se"
    assert build_catalog_split.derive_device_class(700_000_000) == "iphone-se"
    assert build_catalog_split.derive_device_class(700_000_001) == "android-8gb"
    assert build_catalog_split.derive_device_class(2_600_000_000) == "android-8gb"
    assert build_catalog_split.derive_device_class(2_600_000_001) == "desktop-gpu"


def test_generated_index_carries_valid_device_class_for_all_models() -> None:
    index = json.loads((ROOT / "catalog" / "generated" / "index.json").read_text(encoding="utf-8"))
    models = index["models"]
    assert len(models) > 0
    seen_classes: set[str] = set()
    for entry in models:
        dc = entry.get("deviceClass")
        assert dc in ("iphone-se", "android-8gb", "desktop-gpu"), f"Invalid deviceClass on {entry['id']}: {dc}"
        assert dc == build_catalog_split.derive_device_class(entry["download"])
        seen_classes.add(dc)
    assert seen_classes == {"iphone-se", "android-8gb", "desktop-gpu"}


def test_picker_meta_and_components_match_python_thresholds() -> None:
    pm = (ROOT / "src" / "models" / "picker-meta.ts").read_text(encoding="utf-8")
    assert "700_000_000" in pm
    assert "2_600_000_000" in pm
    assert '"iPhone SE"' in pm
    assert '"Android 8GB"' in pm
    assert '"Desktop GPU"' in pm
    card = (ROOT / "src" / "page" / "components" / "ModelCard.tsx").read_text(encoding="utf-8")
    details = (ROOT / "src" / "page" / "components" / "ModelDetails.tsx").read_text(encoding="utf-8")
    assert "picker-badge-device" in card
    assert "picker-badge-device" in details
