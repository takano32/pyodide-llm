"""T1591: Deterministic unit tests for collision-free conversion temp naming & atomic checkpoint writes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from convert.checkpoint import (
    atomic_checkpoint_path,
    staging_checkpoint_path,
    write_checkpoint_atomic,
)


class TestStagingCheckpointPathUniqueness:
    def test_same_target_parallel_generation_is_collision_free(self, tmp_path: Path) -> None:
        target = tmp_path / "model.bin"

        def make_path(idx: int) -> Path:
            return staging_checkpoint_path(target, dtype="q4", variant=f"repo-v{idx % 3}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(make_path, range(64)))

        assert len(set(paths)) == 64
        for p in paths:
            assert p.parent == tmp_path
            assert p != target
            assert p.name.startswith(".model.bin.q4.")
            assert p.name.endswith(".tmp")

    def test_same_repo_distinct_quantizations_include_dtype_and_variant_slugs(self, tmp_path: Path) -> None:
        target = tmp_path / "shisa-350m.bin"
        q4 = staging_checkpoint_path(target, dtype="q4", variant="shisa-ai/shisa-350m", token="tok1")
        q8 = staging_checkpoint_path(target, dtype="int8", variant="shisa-ai/shisa-350m", token="tok1")
        f16 = staging_checkpoint_path(target, dtype="float16", variant="shisa-ai/shisa-350m", token="tok1")

        assert len({q4, q8, f16}) == 3
        assert q4.parent == q8.parent == f16.parent == tmp_path
        assert "q4" in q4.name
        assert "int8" in q8.name
        assert "float16" in f16.name

    def test_sanitizes_path_traversal_and_special_characters_in_slugs(self, tmp_path: Path) -> None:
        target = tmp_path / "weights.bin"
        staged = staging_checkpoint_path(
            target,
            dtype="../q4/evil",
            variant="../../org/repo name",
            token="..fixed/tok..",
        )
        assert staged.parent == tmp_path
        assert "/" not in staged.name
        assert ".." not in staged.name

    @pytest.mark.parametrize("bad_target", ["", "   ", ".", ".."])
    def test_rejects_invalid_target_path(self, bad_target: str) -> None:
        with pytest.raises(ValueError, match="Invalid checkpoint target path"):
            staging_checkpoint_path(bad_target)

    def test_rejects_invalid_types_and_empty_slugs(self, tmp_path: Path) -> None:
        target = tmp_path / "weights.bin"
        with pytest.raises(TypeError, match="str or Path"):
            staging_checkpoint_path(123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dtype"):
            staging_checkpoint_path(target, dtype=4)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dtype"):
            staging_checkpoint_path(target, dtype="///...")
        with pytest.raises(ValueError, match="variant"):
            staging_checkpoint_path(target, variant="   ")


class TestAtomicCheckpointWrites:
    def test_parallel_multi_quantization_saves_preserve_all_final_outputs(self, tmp_path: Path) -> None:
        variants: dict[str, bytes] = {
            "q4": b"Q4-PAYLOAD-" + bytes(range(64)),
            "int8": b"INT8-PAYLOAD-" + bytes(range(64, 128)),
            "float16": b"F16-PAYLOAD-" + bytes(range(128, 192)),
            "float32": b"F32-PAYLOAD-" + bytes(range(192, 256)),
        }

        def save_variant(item: tuple[str, bytes]) -> tuple[str, Path]:
            dtype, payload = item
            out_path = tmp_path / f"repo-{dtype}.bin"
            written = write_checkpoint_atomic(out_path, payload, dtype=dtype, variant="org/same-repo")
            return dtype, written

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = dict(pool.map(save_variant, variants.items()))

        for dtype, expected in variants.items():
            assert results[dtype].read_bytes() == expected

        leftover_temps = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert leftover_temps == []

    def test_concurrent_writes_to_same_target_never_collide_or_tear(self, tmp_path: Path) -> None:
        target = tmp_path / "shared.bin"
        payloads = [bytes([i]) * 4096 for i in range(1, 17)]

        def writer(data: bytes) -> None:
            write_checkpoint_atomic(target, data, dtype="q4", variant="same-repo")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(writer, payloads))

        final_bytes = target.read_bytes()
        assert final_bytes in payloads
        assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    def test_failed_conversion_cleans_staging_and_preserves_existing_target(self, tmp_path: Path) -> None:
        target = tmp_path / "existing.bin"
        target.write_bytes(b"ORIGINAL-CHECKPOINT")

        with pytest.raises(RuntimeError, match="simulated conversion failure"):
            with atomic_checkpoint_path(target, dtype="q4", variant="org/repo") as staging:
                assert staging.exists()
                assert staging != target
                staging.write_bytes(b"PARTIAL-CORRUPT-DATA")
                raise RuntimeError("simulated conversion failure")

        assert target.read_bytes() == b"ORIGINAL-CHECKPOINT"
        assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    def test_explicit_token_collision_raises_file_exists_error(self, tmp_path: Path) -> None:
        target = tmp_path / "model.bin"
        with atomic_checkpoint_path(target, dtype="q4", token="fixed-tok") as first_staging:
            assert first_staging.exists()
            with pytest.raises(FileExistsError):
                with atomic_checkpoint_path(target, dtype="q4", token="fixed-tok"):
                    pass
            first_staging.write_bytes(b"OK")
        assert target.read_bytes() == b"OK"

    def test_write_checkpoint_atomic_rejects_non_bytes_payload(self, tmp_path: Path) -> None:
        target = tmp_path / "model.bin"
        bad_payload: Any = "not-bytes"
        with pytest.raises(TypeError, match="bytes-like"):
            write_checkpoint_atomic(target, bad_payload, dtype="q4")
        assert not target.exists()
