"""Resilience, boundary, and malformed-input unit tests for convert/version.py (T1551)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from convert import version as version_mod
from convert.version import (
    CONVERTER,
    MAX_COMPATIBLE_CONVERTER,
    MIN_COMPATIBLE_CONVERTER,
    check_converter_compat,
    check_manifest_compat,
    parse_manifest_converter_version,
)


class TestConstantsAndExports:
    def test_constants_and_public_exports_invariants(self) -> None:
        assert isinstance(CONVERTER, int) and not isinstance(CONVERTER, bool)
        assert isinstance(MIN_COMPATIBLE_CONVERTER, int) and not isinstance(MIN_COMPATIBLE_CONVERTER, bool)
        assert isinstance(MAX_COMPATIBLE_CONVERTER, int) and not isinstance(MAX_COMPATIBLE_CONVERTER, bool)
        assert MIN_COMPATIBLE_CONVERTER == 1
        assert MIN_COMPATIBLE_CONVERTER <= CONVERTER <= MAX_COMPATIBLE_CONVERTER
        for name in version_mod.__all__:
            assert hasattr(version_mod, name)


class TestCheckConverterCompatBoundaries:
    def test_legacy_none_and_all_historical_versions_are_outdated(self) -> None:
        assert check_converter_compat(None) == (False, "outdated")
        for v in range(MIN_COMPATIBLE_CONVERTER, CONVERTER):
            assert check_converter_compat(v) == (False, "outdated")

    def test_current_and_future_boundary_versions(self) -> None:
        assert check_converter_compat(CONVERTER) == (True, "current")
        assert check_converter_compat(CONVERTER + 1) == (False, "future")
        assert check_converter_compat(MAX_COMPATIBLE_CONVERTER) == (False, "future")

    @pytest.mark.parametrize(
        "bad_version",
        [
            0,
            -1,
            -100,
            -(2**63),
            MAX_COMPATIBLE_CONVERTER + 1,
            2**31,
            2**64,
            True,
            False,
            "",
            "14",
            "current",
            b"14",
            14.0,
            float(CONVERTER),
            math.nan,
            math.inf,
            -math.inf,
            [CONVERTER],
            {"converter": CONVERTER},
        ],
    )
    def test_rejects_malformed_and_extreme_versions(self, bad_version: Any) -> None:
        with pytest.raises(ValueError, match="Invalid checkpoint converter version"):
            check_converter_compat(bad_version)


class TestManifestHelpers:
    def test_parse_and_check_manifest_normal_paths(self) -> None:
        assert parse_manifest_converter_version({}) is None
        assert parse_manifest_converter_version({"converter": None}) is None
        assert parse_manifest_converter_version({"converter": CONVERTER}) == CONVERTER
        assert parse_manifest_converter_version({"converter": MIN_COMPATIBLE_CONVERTER}) == MIN_COMPATIBLE_CONVERTER
        assert parse_manifest_converter_version({"converter": MAX_COMPATIBLE_CONVERTER}) == MAX_COMPATIBLE_CONVERTER

        assert check_manifest_compat({}) == (False, "outdated")
        assert check_manifest_compat({"converter": None}) == (False, "outdated")
        assert check_manifest_compat({"converter": CONVERTER - 1}) == (False, "outdated")
        assert check_manifest_compat({"converter": CONVERTER}) == (True, "current")
        assert check_manifest_compat({"converter": CONVERTER + 1}) == (False, "future")

    @pytest.mark.parametrize("bad_manifest", [None, "", "{}", 14, [14], b"{}"])
    def test_rejects_non_mapping_manifest(self, bad_manifest: Any) -> None:
        with pytest.raises(TypeError, match="manifest must be a mapping"):
            parse_manifest_converter_version(bad_manifest)
        with pytest.raises(TypeError, match="manifest must be a mapping"):
            check_manifest_compat(bad_manifest)

    @pytest.mark.parametrize(
        "bad_value",
        [
            0,
            -5,
            True,
            False,
            "",
            "14",
            14.0,
            math.nan,
            MAX_COMPATIBLE_CONVERTER + 1,
            {"v": 14},
        ],
    )
    def test_rejects_corrupted_manifest_converter_field(self, bad_value: Any) -> None:
        manifest = {"converter": bad_value}
        with pytest.raises(ValueError, match="Invalid checkpoint converter version"):
            parse_manifest_converter_version(manifest)
        with pytest.raises(ValueError, match="Invalid checkpoint converter version"):
            check_manifest_compat(manifest)
