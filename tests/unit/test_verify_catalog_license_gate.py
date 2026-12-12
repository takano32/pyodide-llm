"""tests/unit/test_verify_catalog_license_gate.py (T1492): License & attribution gate tests."""

from __future__ import annotations

import copy
import json

import pytest

from scripts.verify_catalog import (
    CATALOG_PATH,
    validate_catalog_licenses_and_attributions,
    validate_catalog_semantics,
    validate_model_license_and_attribution,
    verify_catalog,
)


def _load_catalog() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def test_valid_inline_license_and_attribution_pass() -> None:
    entry = {
        "id": "demo-inline",
        "license": "Apache License 2.0",
        "attribution": "Built by Example AI",
    }
    assert validate_model_license_and_attribution(entry) == []


def test_valid_inline_license_and_notice_pass() -> None:
    entry = {
        "id": "demo-notice",
        "license": "MIT License",
        "notice": "Includes MIT attribution notice",
    }
    assert validate_model_license_and_attribution(entry) == []


def test_valid_repo_backed_license_and_notice_pass() -> None:
    entry = {
        "id": "demo-repo",
        "source": "example-org/demo-model",
    }
    licenses = {"example-org/demo-model": "Gemma Terms of Use"}
    notices = {"example-org/demo-model": "Gemma is provided under the Gemma Terms of Use"}
    assert validate_model_license_and_attribution(entry, licenses=licenses, notices=notices) == []


def test_missing_license_is_rejected() -> None:
    entry = {
        "id": "no-license",
        "attribution": "Built by Example AI",
    }
    errs = validate_model_license_and_attribution(entry)
    assert any("no-license.license" in e and "missing license type" in e for e in errs)


@pytest.mark.parametrize("bad_license", ["", "   ", None, "TBD", "tbd", "TODO", "unknown", "UNKNOWN", "none", "None"])
def test_empty_or_placeholder_inline_license_is_rejected(bad_license: object) -> None:
    entry = {
        "id": "bad-lic",
        "license": bad_license,
        "attribution": "Built by Example AI",
    }
    errs = validate_model_license_and_attribution(entry)
    assert any("bad-lic.license" in e for e in errs)


@pytest.mark.parametrize("bad_license", ["", "   ", "TBD", "TODO", "unknown", "none"])
def test_empty_or_placeholder_catalog_license_is_rejected(bad_license: str) -> None:
    cat = _load_catalog()
    first_repo = next(iter(cat["licenses"]))
    mut = copy.deepcopy(cat)
    mut["licenses"][first_repo] = bad_license
    errs = validate_catalog_licenses_and_attributions(mut)
    assert any(first_repo in e and "placeholder" in e for e in errs)

    sem_errs = validate_catalog_semantics(mut)
    assert any(first_repo in e and "placeholder" in e for e in sem_errs)


def test_missing_attribution_is_rejected() -> None:
    entry = {
        "id": "no-attr",
        "license": "MIT License",
    }
    errs = validate_model_license_and_attribution(entry)
    assert any("no-attr.attribution" in e and "missing attribution or notice text" in e for e in errs)


@pytest.mark.parametrize("field", ["attribution", "notice"])
@pytest.mark.parametrize("bad_attr", ["", "   ", None, "TBD", "tbd", "TODO", "unknown", "none", "None"])
def test_empty_or_placeholder_inline_attribution_is_rejected(field: str, bad_attr: object) -> None:
    entry = {
        "id": "bad-attr",
        "license": "MIT License",
        "source": "example-org/demo-model",
        field: bad_attr,
    }
    errs = validate_model_license_and_attribution(entry, licenses={"example-org/demo-model": "MIT License"})
    assert any(f"bad-attr.{field}" in e for e in errs)


@pytest.mark.parametrize("bad_notice", ["", "   ", "TBD", "TODO", "unknown", "none"])
def test_empty_or_placeholder_catalog_notice_is_rejected(bad_notice: str) -> None:
    cat = _load_catalog()
    first_notice_repo = next(iter(cat["notices"]))
    mut = copy.deepcopy(cat)
    mut["notices"][first_notice_repo] = bad_notice
    errs = validate_catalog_licenses_and_attributions(mut)
    assert any(first_notice_repo in e and "placeholder" in e for e in errs)

    sem_errs = validate_catalog_semantics(mut)
    assert any(first_notice_repo in e and "placeholder" in e for e in sem_errs)


def test_full_live_catalog_passes_license_gate() -> None:
    cat = _load_catalog()
    assert validate_catalog_licenses_and_attributions(cat) == []
    res = verify_catalog()
    assert res["totalModels"] == len(cat["models"])
