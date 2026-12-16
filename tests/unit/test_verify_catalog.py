"""tests/unit/test_verify_catalog.py (T2581, T2582): Unit tests for Python catalog SSOT verifier."""

from __future__ import annotations

import copy
import json

from scripts.verify_catalog import CATALOG_PATH, validate_catalog_semantics, verify_catalog


def _load_catalog() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def test_live_catalog_passes_all_invariants() -> None:
    res = verify_catalog()
    assert res["totalModels"] == len(_load_catalog()["models"])
    assert res["totalModels"] >= 2121


def test_missing_structured_fields_are_rejected() -> None:
    cat = _load_catalog()
    first = cat["models"][0]
    for field in ("family", "architecture", "params_b", "context_length"):
        mut = copy.deepcopy(cat)
        del mut["models"][0][field]
        errs = validate_catalog_semantics(mut)
        assert any(f"{first['id']}.{field}" in e for e in errs), f"expected error for missing {field}"


def test_duplicate_name_is_rejected() -> None:
    cat = _load_catalog()
    cat["models"][1]["name"] = cat["models"][0]["name"]
    errs = validate_catalog_semantics(cat)
    assert any("duplicate model display name" in e for e in errs)


def test_unpinned_revision_is_rejected() -> None:
    cat = _load_catalog()
    for m in cat["models"]:
        if isinstance(m.get("hf"), dict):
            m["hf"]["revision"] = "main"
            break
    errs = validate_catalog_semantics(cat)
    assert any("must be 40-char commit SHA" in e for e in errs)


def test_orphaned_license_is_rejected() -> None:
    cat = _load_catalog()
    cat["licenses"]["orphaned-org/unused-repo"] = "MIT"
    errs = validate_catalog_semantics(cat)
    assert any("orphaned license entry" in e for e in errs)


def test_former_id_colliding_with_active_id_is_rejected() -> None:
    cat = _load_catalog()
    active_id = cat["models"][0]["id"]
    cat["formerIds"][active_id] = cat["models"][1]["id"]
    errs = validate_catalog_semantics(cat)
    assert any("deprecated id still active" in e for e in errs)


def test_asymmetric_shares_is_rejected() -> None:
    cat = _load_catalog()
    for m in cat["models"]:
        if isinstance(m.get("shares"), list) and len(m["shares"]) >= 2:
            m["shares"] = [m["shares"][0]]
            break
    errs = validate_catalog_semantics(cat)
    assert any("asymmetric shares group" in e or "at least 2 model ids" in e for e in errs)
