"""tests/unit/test_catalog_metadata_t3156.py (T3156.2.1):
Unit tests for catalog metadata completeness (`group`, `hf`, `download`) and
hardened `scripts/verify_catalog.py` enforcement.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.verify_catalog import (
    CATALOG_PATH,
    NON_HF_EXEMPT_IDS,
    SCHEMA_PATH,
    VALID_GROUPS,
    validate_against_schema,
    validate_catalog_semantics,
    verify_catalog,
)


def _load_catalog() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def _load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _first_hf_index(catalog: dict[str, Any]) -> int:
    for idx, entry in enumerate(catalog["models"]):
        if entry.get("group") == "hf":
            return idx
    raise AssertionError("No group='hf' entry found in catalog")


def test_live_catalog_passes_and_has_no_unexplained_metadata_gaps() -> None:
    catalog = _load_catalog()
    res = verify_catalog()
    assert res["totalModels"] == len(catalog["models"])

    missing_group = [m["id"] for m in catalog["models"] if "group" not in m]
    assert missing_group == [], f"Entries missing explicit group: {missing_group}"

    for entry in catalog["models"]:
        assert entry["group"] in VALID_GROUPS

    non_hf_ids = {m["id"] for m in catalog["models"] if "hf" not in m or "download" not in m}
    assert non_hf_ids == NON_HF_EXEMPT_IDS


@pytest.mark.parametrize("bad_group", [None, "", "unknown", "local", 123])
def test_missing_or_invalid_group_rejected_by_semantics_and_schema(bad_group: Any) -> None:
    catalog = _load_catalog()
    schema = _load_schema()
    hf_idx = _first_hf_index(catalog)

    for target_idx in (0, hf_idx):
        mut = copy.deepcopy(catalog)
        entry = mut["models"][target_idx]
        mid = entry["id"]
        if bad_group is None:
            del entry["group"]
        else:
            entry["group"] = bad_group

        sem_errs = validate_catalog_semantics(mut)
        assert any(f"{mid}.group:" in e for e in sem_errs), (
            f"Expected semantic error for {mid} with group={bad_group!r}, got {sem_errs}"
        )

        schema_errs, _ = validate_against_schema(
            schema, schema["$defs"]["Entry"], entry, f"$.models[{mid}]"
        )
        assert schema_errs, f"Expected schema error for {mid} with group={bad_group!r}"


def test_missing_hf_on_non_exempt_entry_is_rejected() -> None:
    catalog = _load_catalog()
    hf_idx = _first_hf_index(catalog)
    mut = copy.deepcopy(catalog)
    entry = mut["models"][hf_idx]
    mid = entry["id"]
    del entry["hf"]

    sem_errs = validate_catalog_semantics(mut)
    assert any(f"{mid}.hf:" in e for e in sem_errs), f"Expected missing hf error for {mid}, got {sem_errs}"


def test_missing_or_invalid_download_on_non_exempt_entry_is_rejected() -> None:
    catalog = _load_catalog()
    hf_idx = _first_hf_index(catalog)

    for bad_download in (None, 0, -100, True):
        mut = copy.deepcopy(catalog)
        entry = mut["models"][hf_idx]
        mid = entry["id"]
        if bad_download is None:
            del entry["download"]
        else:
            entry["download"] = bad_download

        sem_errs = validate_catalog_semantics(mut)
        assert any(f"{mid}.download:" in e for e in sem_errs), (
            f"Expected download error for {mid} with download={bad_download!r}, got {sem_errs}"
        )


def test_non_allowlisted_site_entry_missing_hf_and_download_is_rejected() -> None:
    catalog = _load_catalog()
    mut = copy.deepcopy(catalog)
    cloned = copy.deepcopy(mut["models"][0])
    cloned["id"] = "unlisted-site-model-t3156"
    cloned["name"] = "Unlisted Site Model T3156"
    cloned["group"] = "site"
    mut["models"].append(cloned)

    sem_errs = validate_catalog_semantics(mut)
    assert any("unlisted-site-model-t3156.hf:" in e for e in sem_errs)
    assert any("unlisted-site-model-t3156.download:" in e for e in sem_errs)


def test_allowlisted_entry_cannot_claim_hf_group_without_hf_and_download() -> None:
    catalog = _load_catalog()
    schema = _load_schema()
    mut = copy.deepcopy(catalog)
    entry = mut["models"][0]
    assert entry["id"] in NON_HF_EXEMPT_IDS
    entry["group"] = "hf"

    sem_errs = validate_catalog_semantics(mut)
    assert any(f"{entry['id']}.hf:" in e for e in sem_errs)
    assert any(f"{entry['id']}.download:" in e for e in sem_errs)

    schema_errs, _ = validate_against_schema(
        schema, schema["$defs"]["Entry"], entry, f"$.models[{entry['id']}]"
    )
    assert schema_errs


def test_verify_catalog_end_to_end_rejects_missing_group_and_hf(tmp_path: Path) -> None:
    catalog = _load_catalog()

    missing_group_cat = copy.deepcopy(catalog)
    del missing_group_cat["models"][0]["group"]
    p1 = tmp_path / "missing_group.json"
    p1.write_text(json.dumps(missing_group_cat), encoding="utf-8")
    with pytest.raises(AssertionError, match="failed schema validation"):
        verify_catalog(catalog_path=p1, schema_path=SCHEMA_PATH)

    missing_hf_cat = copy.deepcopy(catalog)
    hf_idx = _first_hf_index(missing_hf_cat)
    del missing_hf_cat["models"][hf_idx]["hf"]
    p2 = tmp_path / "missing_hf.json"
    p2.write_text(json.dumps(missing_hf_cat), encoding="utf-8")
    with pytest.raises(AssertionError, match="failed schema validation"):
        verify_catalog(catalog_path=p2, schema_path=SCHEMA_PATH)
