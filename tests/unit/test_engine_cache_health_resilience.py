"""T1608: Resilience, malformed-input, NaN/Inf, and memory-boundary tests for engine/cache_health.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from engine.cache_health import (
    CURRENT_MANIFEST_VERSION,
    ManifestCheckResult,
    plan_opfs_gc,
    repair_checkpoint_store,
    scan_checkpoint_store,
    validate_checkpoint_manifest,
)


class TestValidateCheckpointManifestResilience:
    def test_invalid_arguments_raise_explicit_errors(self) -> None:
        with pytest.raises(ValueError, match="model_id"):
            validate_checkpoint_manifest("", None, {})
        with pytest.raises(TypeError, match="files_by_name"):
            validate_checkpoint_manifest("m1", None, ["not-a-dict"])  # type: ignore[arg-type]
        for bad_ver in (0, -1, True, "1"):
            with pytest.raises(ValueError, match="expected_version"):
                validate_checkpoint_manifest("m1", None, {}, expected_version=bad_ver)  # type: ignore[arg-type]
        for bad_max in (0, -5, True, "100"):
            with pytest.raises(ValueError, match="max_chunks"):
                validate_checkpoint_manifest("m1", None, {}, max_chunks=bad_max)  # type: ignore[arg-type]

    def test_missing_or_empty_manifest_returns_incomplete(self) -> None:
        res = validate_checkpoint_manifest("m1", None, {"chunk.000": 128})
        assert isinstance(res, ManifestCheckResult)
        assert res.status == "incomplete"
        assert res.actual_bytes == 128
        assert res.orphan_files == ["chunk.000"]

        res_empty = validate_checkpoint_manifest("m1", {}, {})
        assert res_empty.status == "incomplete"
        assert res_empty.actual_bytes == 0

    def test_bool_and_wrong_version_rejected_as_version_mismatch(self) -> None:
        # True == 1 in Python; must NOT match version 1
        res = validate_checkpoint_manifest("m1", {"version": True, "chunks": 1}, {"chunk.000": 64})
        assert res.status == "version_mismatch"
        res2 = validate_checkpoint_manifest("m1", {"version": "1", "chunks": 1}, {"chunk.000": 64})
        assert res2.status == "version_mismatch"

    @pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, -1, True, "3", [1]])
    def test_corrupted_chunks_and_total_bytes_return_corrupt_without_crashing(self, bad_val: Any) -> None:
        res_chunks = validate_checkpoint_manifest("m1", {"version": CURRENT_MANIFEST_VERSION, "chunks": bad_val}, {})
        assert res_chunks.status == "corrupt"
        assert "Invalid manifest chunks" in res_chunks.reason

        res_bytes = validate_checkpoint_manifest(
            "m1",
            {"version": CURRENT_MANIFEST_VERSION, "chunks": 1, "total_bytes": bad_val},
            {"chunk.000": 64},
        )
        assert res_bytes.status == "corrupt"
        assert "Invalid manifest total_bytes" in res_bytes.reason

    def test_memory_boundary_rejects_excessive_chunk_count_and_files_list(self) -> None:
        # Huge chunk count must NOT allocate a giant list
        res_huge = validate_checkpoint_manifest(
            "m1",
            {"version": CURRENT_MANIFEST_VERSION, "chunks": 10_000_000_000},
            {},
            max_chunks=100,
        )
        assert res_huge.status == "corrupt"
        assert "exceeding limit 100" in res_huge.reason

        res_files = validate_checkpoint_manifest(
            "m1",
            {"version": CURRENT_MANIFEST_VERSION, "files": [f"c.{i}" for i in range(12)]},
            {},
            max_chunks=10,
        )
        assert res_files.status == "corrupt"
        assert "exceeding limit 10" in res_files.reason

    @pytest.mark.parametrize("bad_files", ["chunk.000", 123, {"chunk.000": 1}])
    def test_non_sequence_manifest_files_returns_corrupt(self, bad_files: Any) -> None:
        res = validate_checkpoint_manifest("m1", {"version": CURRENT_MANIFEST_VERSION, "files": bad_files}, {})
        assert res.status == "corrupt"
        assert "must be a list" in res.reason

    @pytest.mark.parametrize("unsafe_name", ["", ".", "..", "../escape", "sub/chunk.000", "a\\b", "bad\x00name"])
    def test_unsafe_manifest_file_name_or_prefix_returns_corrupt(self, unsafe_name: str) -> None:
        res = validate_checkpoint_manifest("m1", {"version": CURRENT_MANIFEST_VERSION, "files": [unsafe_name]}, {})
        assert res.status == "corrupt"
        assert "unsafe" in res.reason

        res_pref = validate_checkpoint_manifest(
            "m1",
            {"version": CURRENT_MANIFEST_VERSION, "chunks": 1, "prefix": unsafe_name},
            {},
        )
        assert res_pref.status == "corrupt"
        assert "unsafe prefix" in res_pref.reason

    @pytest.mark.parametrize("bad_size", [math.nan, math.inf, -math.inf, -10, True, "64", None])
    def test_corrupted_file_sizes_in_directory_or_manifest_return_corrupt(self, bad_size: Any) -> None:
        manifest = {"version": CURRENT_MANIFEST_VERSION, "chunks": 1, "total_bytes": 64}
        res_dir = validate_checkpoint_manifest("m1", manifest, {"chunk.000": bad_size})
        assert res_dir.status == "corrupt"
        assert "Invalid chunk size" in res_dir.reason

        res_decl = validate_checkpoint_manifest(
            "m1",
            {**manifest, "file_sizes": {"chunk.000": bad_size}},
            {"chunk.000": 64},
        )
        assert res_decl.status == "corrupt"
        assert "Chunk size mismatch" in res_decl.reason

    def test_non_mapping_file_sizes_returns_corrupt(self) -> None:
        res = validate_checkpoint_manifest(
            "m1",
            {"version": CURRENT_MANIFEST_VERSION, "chunks": 1, "file_sizes": [64]},
            {"chunk.000": 64},
        )
        assert res.status == "corrupt"
        assert "must be a mapping" in res.reason


class TestPlanScanAndRepairResilience:
    def test_plan_opfs_gc_guards_malformed_entries_and_nan_sizes(self) -> None:
        with pytest.raises(TypeError, match="model_dirs"):
            plan_opfs_gc(["bad"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="root_files"):
            plan_opfs_gc({}, root_files="bad")  # type: ignore[arg-type]

        plan = plan_opfs_gc(
            {
                "broken_entry": "not-a-dict",  # type: ignore[dict-item]
                "nan_files": {
                    "manifest": {"version": CURRENT_MANIFEST_VERSION, "chunks": 1, "total_bytes": 100},
                    "files": {"chunk.000": 100, "stray.tmp": float("nan")},  # type: ignore[dict-item]
                },
            },
            root_files={"leftover.part": float("inf"), "ok.bin": 50},  # type: ignore[dict-item]
        )
        assert plan["healthy_models"] == ["nan_files"]
        assert len(plan["broken_models"]) == 1
        assert plan["broken_models"][0]["model_id"] == "broken_entry"
        assert "nan_files/stray.tmp" in plan["delete_paths"]
        assert "leftover.part" in plan["delete_paths"]
        assert plan["reclaimable_bytes"] == 0

    def test_scan_checkpoint_store_enforces_manifest_size_boundary_and_dir_check(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="root_dir"):
            scan_checkpoint_store(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_manifest_bytes"):
            scan_checkpoint_store(tmp_path, max_manifest_bytes=0)

        not_a_dir = tmp_path / "file.txt"
        not_a_dir.write_text("hi", encoding="utf-8")
        with pytest.raises(ValueError, match="must be a directory"):
            scan_checkpoint_store(not_a_dir)

        store = tmp_path / "store"
        model_dir = store / "oversized_model"
        model_dir.mkdir(parents=True)
        (model_dir / "chunk.000").write_bytes(b"abcd")
        # Write a valid JSON manifest that exceeds max_manifest_bytes=32
        (model_dir / "manifest.json").write_text(
            json.dumps({"version": 1, "chunks": 1, "total_bytes": 4, "padding": "x" * 100}),
            encoding="utf-8",
        )
        model_dirs, _ = scan_checkpoint_store(store, max_manifest_bytes=32)
        assert model_dirs["oversized_model"]["manifest"] is None

    def test_repair_checkpoint_store_removes_broken_and_preserves_healthy(self, tmp_path: Path) -> None:
        store = tmp_path / "cache"
        good = store / "good-model"
        good.mkdir(parents=True)
        (good / "chunk.000").write_bytes(b"12345678")
        (good / "stray.tmp").write_bytes(b"xx")
        (good / "manifest.json").write_text(
            json.dumps({"version": 1, "chunks": 1, "total_bytes": 8}),
            encoding="utf-8",
        )

        bad = store / "bad-model"
        bad.mkdir(parents=True)
        (bad / "chunk.000").write_bytes(b"1234")
        (bad / "manifest.json").write_text("{corrupt json", encoding="utf-8")

        (store / "orphan.incomplete").write_bytes(b"abc")

        report = repair_checkpoint_store(store)
        assert report["healthy_models"] == ["good-model"]
        assert len(report["broken_models"]) == 1
        assert report["broken_models"][0]["model_id"] == "bad-model"
        assert (good / "chunk.000").exists()
        assert not (good / "stray.tmp").exists()
        assert not bad.exists()
        assert not (store / "orphan.incomplete").exists()
        assert report["reclaimed_bytes"] > 0
