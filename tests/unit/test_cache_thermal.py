"""tests/unit/test_cache_thermal.py (T931.3.2): Unit tests for OPFS cache health & thermal control."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from engine.cache_health import (
    CURRENT_MANIFEST_VERSION,
    plan_opfs_gc,
    repair_checkpoint_store,
    scan_checkpoint_store,
    validate_checkpoint_manifest,
)
from engine.thermal import ThermalController


class TestCacheHealth:
    def test_healthy_manifest_with_stray_orphan(self) -> None:
        manifest = {
            "version": CURRENT_MANIFEST_VERSION,
            "chunks": 2,
            "total_bytes": 300,
            "prefix": "weights",
        }
        files = {
            "manifest.json": 64,
            "weights.000": 100,
            "weights.001": 200,
            "weights.001.tmp": 50,
        }
        res = validate_checkpoint_manifest("m-healthy", manifest, files)
        assert res.status == "healthy"
        assert res.expected_chunks == 2
        assert res.actual_chunks == 2
        assert res.orphan_files == ["weights.001.tmp"]
        assert res.missing_chunks == []

    def test_incomplete_missing_chunk(self) -> None:
        manifest = {
            "version": CURRENT_MANIFEST_VERSION,
            "chunks": 3,
            "total_bytes": 300,
            "prefix": "chunk",
        }
        files = {"manifest.json": 40, "chunk.000": 100, "chunk.001": 100}
        res = validate_checkpoint_manifest("m-inc", manifest, files)
        assert res.status == "incomplete"
        assert res.missing_chunks == ["chunk.002"]

    def test_corrupt_byte_total_mismatch(self) -> None:
        manifest = {
            "version": CURRENT_MANIFEST_VERSION,
            "files": ["a.bin", "b.bin"],
            "total_bytes": 500,
        }
        files = {"a.bin": 200, "b.bin": 250}
        res = validate_checkpoint_manifest("m-corrupt", manifest, files)
        assert res.status == "corrupt"
        assert res.actual_bytes == 450

    def test_version_mismatch_and_missing_manifest(self) -> None:
        r_ver = validate_checkpoint_manifest("m-old", {"version": 99, "chunks": 1}, {"chunk.000": 10})
        assert r_ver.status == "version_mismatch"

        r_none = validate_checkpoint_manifest("m-none", None, {"chunk.000.part": 128})
        assert r_none.status == "incomplete"
        assert r_none.orphan_files == ["chunk.000.part"]

    def test_plan_opfs_gc_mixed_entries(self) -> None:
        plan = plan_opfs_gc(
            {
                "good": {
                    "manifest": {"version": 1, "chunks": 2, "total_bytes": 200},
                    "files": {
                        "manifest.json": 50,
                        "chunk.000": 100,
                        "chunk.001": 100,
                        "stale.part": 30,
                    },
                },
                "interrupted": {
                    "manifest": {"version": 1, "chunks": 2, "total_bytes": 200},
                    "files": {"manifest.json": 50, "chunk.000": 100},
                },
                "no-manifest": {
                    "manifest": None,
                    "files": {"temp.incomplete": 40},
                },
            },
            root_files={"download.tmp": 70, "keep.json": 20},
        )
        assert plan["healthy_models"] == ["good"]
        broken_ids = [b["model_id"] for b in plan["broken_models"]]
        assert broken_ids == ["interrupted", "no-manifest"]
        assert "good/stale.part" in plan["delete_paths"]
        assert "good/chunk.000" not in plan["delete_paths"]
        assert "interrupted/chunk.000" in plan["delete_paths"]
        assert "interrupted/manifest.json" in plan["delete_paths"]
        assert "no-manifest/temp.incomplete" in plan["delete_paths"]
        assert "download.tmp" in plan["delete_paths"]
        assert "keep.json" not in plan["delete_paths"]
        assert plan["reclaimable_bytes"] == 30 + 50 + 100 + 40 + 70

    def test_zero_byte_chunk_and_per_file_size_mismatch(self) -> None:
        r_zero = validate_checkpoint_manifest(
            "m-zero",
            {"version": CURRENT_MANIFEST_VERSION, "chunks": 2, "total_bytes": 100},
            {"chunk.000": 0, "chunk.001": 100},
        )
        assert r_zero.status == "corrupt"
        assert "Zero-byte" in r_zero.reason

        r_size = validate_checkpoint_manifest(
            "m-size",
            {
                "version": CURRENT_MANIFEST_VERSION,
                "files": ["a.bin", "b.bin"],
                "total_bytes": 300,
                "file_sizes": {"a.bin": 150, "b.bin": 150},
            },
            {"a.bin": 100, "b.bin": 200},
        )
        assert r_size.status == "corrupt"
        assert "Chunk size mismatch" in r_size.reason

    def test_filesystem_checkpoint_repair_integration(self, tmp_path: Path) -> None:
        # Healthy model with stray temp file
        good = tmp_path / "healthy-qwen"
        good.mkdir()
        (good / "manifest.json").write_text(
            json.dumps({"version": 1, "chunks": 2, "total_bytes": 10, "file_sizes": {"chunk.000": 4, "chunk.001": 6}}),
            encoding="utf-8",
        )
        (good / "chunk.000").write_bytes(b"1234")
        (good / "chunk.001").write_bytes(b"567890")
        (good / "chunk.001.tmp").write_bytes(b"orphan")

        # Corrupt JSON manifest
        bad_json = tmp_path / "corrupt-manifest"
        bad_json.mkdir()
        (bad_json / "manifest.json").write_text("{broken json", encoding="utf-8")
        (bad_json / "chunk.000").write_bytes(b"abc")

        # Truncated zero-byte chunk
        zero_model = tmp_path / "zero-chunk"
        zero_model.mkdir()
        (zero_model / "manifest.json").write_text(
            json.dumps({"version": 1, "chunks": 1, "total_bytes": 0}),
            encoding="utf-8",
        )
        (zero_model / "chunk.000").write_bytes(b"")

        # Root stray temp/lock files and an unrelated file to preserve
        (tmp_path / "aborted.part").write_bytes(b"12345")
        (tmp_path / "stale.lock").write_bytes(b"1")
        (tmp_path / "keep.txt").write_bytes(b"keep")

        dirs, roots = scan_checkpoint_store(tmp_path)
        assert set(dirs.keys()) == {"healthy-qwen", "corrupt-manifest", "zero-chunk"}
        assert dirs["corrupt-manifest"]["manifest"] is None
        assert "aborted.part" in roots

        outcome = repair_checkpoint_store(tmp_path)
        assert outcome["healthy_models"] == ["healthy-qwen"]
        assert [b["model_id"] for b in outcome["broken_models"]] == ["corrupt-manifest", "zero-chunk"]
        assert outcome["failed_deletes"] == []
        assert outcome["reclaimed_bytes"] > 0

        # Healthy chunks & unrelated root file remain; orphans and broken dirs are gone
        assert (good / "chunk.000").exists()
        assert (good / "chunk.001").exists()
        assert not (good / "chunk.001.tmp").exists()
        assert not bad_json.exists()
        assert not zero_model.exists()
        assert not (tmp_path / "aborted.part").exists()
        assert not (tmp_path / "stale.lock").exists()
        assert (tmp_path / "keep.txt").exists()

        # Second repair pass is idempotent
        second = repair_checkpoint_store(tmp_path)
        assert second["deleted_paths"] == []
        assert second["broken_models"] == []


class TestThermalController:
    def test_throttle_and_gradual_recovery_from_synthetic_latency(self) -> None:
        ctrl = ThermalController(
            initial_threads=4,
            min_threads=1,
            initial_batch=64,
            min_batch=16,
            window=4,
            baseline_window=4,
            throttle_ratio=0.65,
            recover_ratio=0.82,
            sustain_steps=2,
        )

        # Steady baseline: ~20 tok/s (50 ms/token)
        for _ in range(4):
            dec = ctrl.observe_latency_ms(50.0)
            assert dec.state == "nominal"
            assert dec.recommended_threads == 4
            assert dec.recommended_batch == 64

        # Synthetic thermal throttling: ~8 tok/s (125 ms/token -> 0.40x baseline)
        throttled_seen = False
        for _ in range(6):
            dec = ctrl.observe_latency_ms(125.0)
            if dec.state == "throttled":
                throttled_seen = True
                break
        assert throttled_seen
        assert ctrl.threads < 4
        assert ctrl.batch_size < 64

        # Sustained further throttling steps down to min bounds
        for _ in range(6):
            ctrl.observe_latency_ms(140.0)
        assert ctrl.threads == 1
        assert ctrl.batch_size == 16

        # Recovery: ~19 tok/s (52 ms/token -> ~0.96x baseline) steps up gradually
        states_seen: list[str] = []
        for _ in range(12):
            dec = ctrl.observe_latency_ms(52.0)
            states_seen.append(dec.state)
        assert "recovering" in states_seen
        assert ctrl.state == "nominal"
        assert ctrl.threads == 4
        assert ctrl.batch_size == 64

    def test_invalid_bounds_raise(self) -> None:
        with pytest.raises(ValueError):
            ThermalController(initial_threads=2, min_threads=4)
        with pytest.raises(ValueError):
            ThermalController(initial_batch=16, min_batch=32)
        with pytest.raises(ValueError):
            ThermalController(throttle_ratio=0.9, recover_ratio=0.8)
