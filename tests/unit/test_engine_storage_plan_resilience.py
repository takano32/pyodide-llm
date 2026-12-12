"""T1672: Resilience, edge-case, NaN/Inf, and boundary unit tests for engine/storage_plan.py."""

from __future__ import annotations

import math
from typing import Any

import pytest
from engine.storage_plan import (
    DEFAULT_PARTIAL_TTL_MS,
    KeptPlacement,
    classify_failure,
    classify_model_source_kind,
    find_expired_partials,
    is_of_this_build,
    plan_kept_placement,
)


class TestKeptPlacementAndBuildUrlResilience:
    def test_kept_placement_validation(self) -> None:
        assert KeptPlacement("opfs", "ok", ("k1",)).backend == "opfs"
        with pytest.raises(ValueError, match="backend"):
            KeptPlacement("indexeddb", "ok")
        with pytest.raises(TypeError, match="reason"):
            KeptPlacement("opfs", 123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="evict_keys"):
            KeptPlacement("opfs", "ok", ["k1"])  # type: ignore[arg-type]

    def test_is_of_this_build_guards_non_str_empty_and_empty_netloc(self) -> None:
        assert is_of_this_build("https://example.com/_astro/app.123.js", "https://example.com") is True
        assert is_of_this_build("https://other.com/_astro/app.123.js", "https://example.com") is False
        assert is_of_this_build("https:///_astro/app.js", "https://") is False
        for bad in (None, "", 123, b"https://example.com/_astro/x.js"):
            assert is_of_this_build(bad, "https://example.com") is False  # type: ignore[arg-type]
            assert is_of_this_build("https://example.com/_astro/x.js", bad) is False  # type: ignore[arg-type]


class TestClassifyFailureResilience:
    def test_handles_non_string_message_bool_status_and_unhashable_kind(self) -> None:
        assert classify_failure(kind="late", message=None)["retryable"] is True  # type: ignore[arg-type]
        assert classify_failure(status=True, message="ok")["kind"] == "runtime"  # type: ignore[arg-type]
        assert classify_failure(status=float("nan"), message="Out of Memory")["kind"] == "memory"  # type: ignore[arg-type]
        assert classify_failure(kind=["bad"], status=503, message="") == {  # type: ignore[arg-type]
            "kind": "cut-short",
            "message": "HTTP 503",
            "retryable": True,
        }
        assert classify_failure(status=404)["kind"] == "refused"
        assert classify_failure(aborted=True)["message"] == "aborted"


class TestPlanKeptPlacementResilience:
    @pytest.mark.parametrize("bad_size", [0, -100, math.nan, math.inf, -math.inf, True, None, "100"])
    def test_invalid_model_bytes_returns_invalid_size(self, bad_size: Any) -> None:
        res = plan_kept_placement(
            model_bytes=bad_size,
            opfs_available=True,
            cache_available=True,
            quota_remaining=1024,
        )
        assert res == KeptPlacement("none", "invalid_size")

    @pytest.mark.parametrize("bad_quota", [math.nan, math.inf, -math.inf, True, None, "100"])
    def test_invalid_quota_remaining_raises_value_error(self, bad_quota: Any) -> None:
        with pytest.raises(ValueError, match="quota_remaining"):
            plan_kept_placement(
                model_bytes=100,
                opfs_available=True,
                cache_available=True,
                quota_remaining=bad_quota,
            )

    def test_invalid_existing_entries_type_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="existing_entries"):
            plan_kept_placement(
                model_bytes=100,
                opfs_available=True,
                cache_available=True,
                quota_remaining=50,
                existing_entries="bad",  # type: ignore[arg-type]
            )

    def test_lru_eviction_tolerates_malformed_nan_and_negative_entries(self) -> None:
        entries: list[Any] = [
            "not-a-dict",
            {"bytes": 500},  # missing key
            {"key": "pinned", "bytes": 1000, "last_used_ms": 1, "pinned": True},
            {"key": "corrupt_bytes", "bytes": -9999, "last_used_ms": float("nan")},
            {"key": "old", "bytes": 400, "last_used_ms": 10},
            {"key": "newer", "bytes": 600, "last_used_ms": 20},
        ]
        res = plan_kept_placement(
            model_bytes=500,
            opfs_available=False,
            cache_available=True,
            quota_remaining=100,
            existing_entries=entries,
        )
        assert res.backend == "cache"
        assert res.reason == "fits_after_lru_eviction"
        assert "pinned" not in res.evict_keys
        assert "old" in res.evict_keys


class TestExpiredPartialsAndSourceKindResilience:
    def test_find_expired_partials_validation_and_malformed_entries(self) -> None:
        with pytest.raises(TypeError, match="partials"):
            find_expired_partials("bad", now_ms=1000)  # type: ignore[arg-type]
        for bad_now in (-1, math.nan, math.inf, True, None):
            with pytest.raises(ValueError, match="now_ms"):
                find_expired_partials([], now_ms=bad_now)  # type: ignore[arg-type]
        for bad_ttl in (-1, math.nan, math.inf, True, None):
            with pytest.raises(ValueError, match="ttl_ms"):
                find_expired_partials([], now_ms=1000, ttl_ms=bad_ttl)  # type: ignore[arg-type]

        partials: list[Any] = [
            "corrupt",
            {"updated_ms": 0},  # missing key
            {"key": "nan_ts", "updated_ms": float("nan")},
            {"key": "fresh", "updated_ms": DEFAULT_PARTIAL_TTL_MS},
            {"key": "stale", "updated_ms": 10},
        ]
        expired = find_expired_partials(partials, now_ms=DEFAULT_PARTIAL_TTL_MS + 100)
        assert expired == ["nan_ts", "stale"]

    def test_classify_model_source_kind_guards_and_branches(self) -> None:
        with pytest.raises(TypeError, match="model must be a mapping"):
            classify_model_source_kind("bad")  # type: ignore[arg-type]
        assert classify_model_source_kind({"translation": True}) == "translation"
        assert classify_model_source_kind({"hf": {"files": ["a.gguf"]}}) == "local-folder"
        assert classify_model_source_kind({"hf": {"repo": "org/model", "files": ["a.gguf"]}}) == "huggingface"
        assert classify_model_source_kind({"files": ["a", "b"]}) == "two-files"
        assert classify_model_source_kind({"urls": ["https://a", "https://b"]}) == "two-urls"
        assert classify_model_source_kind({}) == "site-checkpoint"
