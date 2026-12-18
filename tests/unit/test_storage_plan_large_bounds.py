"""T3121: Large-model (>2 GiB / 4 GiB) & WebGPU maxStorageBufferBindingSize boundary tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from engine.storage_plan import (
    DEFAULT_PARTIAL_TTL_MS,
    KeptPlacement,
    cap_kv_max_seq_len,
    classify_failure,
    find_expired_partials,
    kv_bytes_per_token,
    plan_kept_placement,
)

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
TWO_GIB = 2 * GIB
FOUR_GIB = 4 * GIB
EIGHT_GIB = 8 * GIB

ROOT = Path(__file__).resolve().parents[2]


class TestKeptPlacementLargeBounds:
    @pytest.mark.parametrize(
        ("model_bytes", "quota_remaining", "expected_reason"),
        [
            (TWO_GIB - 1, TWO_GIB, "fits_quota"),
            (TWO_GIB, TWO_GIB, "fits_quota"),
            (TWO_GIB + 1, TWO_GIB, "exceeds_quota_even_after_eviction"),
            (FOUR_GIB - 1, FOUR_GIB, "fits_quota"),
            (FOUR_GIB, FOUR_GIB, "fits_quota"),
            (FOUR_GIB + 1, FOUR_GIB, "exceeds_quota_even_after_eviction"),
            (EIGHT_GIB, EIGHT_GIB, "fits_quota"),
            (EIGHT_GIB + 1, EIGHT_GIB, "exceeds_quota_even_after_eviction"),
        ],
    )
    def test_exact_2gib_4gib_8gib_quota_boundaries(
        self,
        model_bytes: int,
        quota_remaining: int,
        expected_reason: str,
    ) -> None:
        res = plan_kept_placement(
            model_bytes=model_bytes,
            opfs_available=True,
            cache_available=True,
            quota_remaining=quota_remaining,
        )
        expected_backend = "opfs" if expected_reason == "fits_quota" else "none"
        assert res == KeptPlacement(expected_backend, expected_reason)

    def test_float_exact_2gib_and_4gib_boundaries(self) -> None:
        assert plan_kept_placement(
            model_bytes=float(TWO_GIB),  # type: ignore[arg-type]
            opfs_available=True,
            cache_available=False,
            quota_remaining=float(TWO_GIB),  # type: ignore[arg-type]
        ) == KeptPlacement("opfs", "fits_quota")
        assert plan_kept_placement(
            model_bytes=float(FOUR_GIB),  # type: ignore[arg-type]
            opfs_available=False,
            cache_available=True,
            quota_remaining=float(FOUR_GIB - 1),  # type: ignore[arg-type]
        ) == KeptPlacement("none", "exceeds_quota_even_after_eviction")

    def test_lru_eviction_across_large_shards_exact_and_short(self) -> None:
        entries = [
            {"key": "pinned-big", "bytes": FOUR_GIB, "last_used_ms": 1, "pinned": True},
            {"key": "shard-0", "bytes": TWO_GIB, "last_used_ms": 10},
            {"key": "shard-1", "bytes": TWO_GIB, "last_used_ms": 20},
            {"key": "shard-2", "bytes": GIB, "last_used_ms": 30},
        ]
        # Exact fit after evicting shard-0 + shard-1 (1 GiB + 4 GiB == 5 GiB)
        exact = plan_kept_placement(
            model_bytes=FOUR_GIB + GIB,
            opfs_available=True,
            cache_available=True,
            quota_remaining=GIB,
            existing_entries=entries,
        )
        assert exact == KeptPlacement("opfs", "fits_after_lru_eviction", ("shard-0", "shard-1"))

        # One byte over forces evicting shard-2 as well
        over = plan_kept_placement(
            model_bytes=FOUR_GIB + GIB + 1,
            opfs_available=True,
            cache_available=True,
            quota_remaining=GIB,
            existing_entries=entries,
        )
        assert over == KeptPlacement(
            "opfs",
            "fits_after_lru_eviction",
            ("shard-0", "shard-1", "shard-2"),
        )

        # Exceeds total unpinned capacity even after evicting everything
        impossible = plan_kept_placement(
            model_bytes=6 * GIB + 1,
            opfs_available=True,
            cache_available=True,
            quota_remaining=GIB,
            existing_entries=entries,
        )
        assert impossible == KeptPlacement("none", "exceeds_quota_even_after_eviction")

    def test_no_storage_backend_returns_none_even_for_large_models(self) -> None:
        assert plan_kept_placement(
            model_bytes=FOUR_GIB + 1,
            opfs_available=False,
            cache_available=False,
            quota_remaining=EIGHT_GIB,
        ) == KeptPlacement("none", "no_storage_backend")


class TestKvCapLargeBounds:
    @pytest.mark.parametrize(
        "binding_limit",
        [128 * MIB, 256 * MIB, GIB, TWO_GIB, FOUR_GIB, EIGHT_GIB],
    )
    def test_exact_binding_limit_and_minus_one_byte(self, binding_limit: int) -> None:
        # 32 layers, 8 kv heads, head_dim 128, fp16 -> 131_072 bytes/token (128 KiB)
        per_token = kv_bytes_per_token(n_layers=32, n_kv_heads=8, head_dim=128, bytes_per_element=2)
        assert per_token == 128 * 1024
        exact_tokens = binding_limit // per_token

        assert (
            cap_kv_max_seq_len(
                exact_tokens + 100,
                binding_limit,
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
                bytes_per_element=2,
                reserve_ratio=0.0,
            )
            == exact_tokens
        )
        assert (
            cap_kv_max_seq_len(
                exact_tokens + 100,
                binding_limit - 1,
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
                bytes_per_element=2,
                reserve_ratio=0.0,
            )
            == exact_tokens - 1
        )
        assert (
            cap_kv_max_seq_len(
                exact_tokens + 100,
                binding_limit + 1,
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
                bytes_per_element=2,
                reserve_ratio=0.0,
            )
            == exact_tokens
        )

    def test_large_model_with_default_reserve_ratio(self) -> None:
        # 80 layers, 8 kv heads, head_dim 128, fp16 -> 327_680 bytes/token (320 KiB)
        per_token = kv_bytes_per_token(n_layers=80, n_kv_heads=8, head_dim=128, bytes_per_element=2)
        assert per_token == 320 * 1024
        budget = FOUR_GIB
        usable = (budget * 3) // 4
        expected = usable // per_token
        assert (
            cap_kv_max_seq_len(
                131_072,
                budget,
                n_layers=80,
                n_kv_heads=8,
                head_dim=128,
                bytes_per_element=2,
                reserve_ratio=0.25,
            )
            == expected
        )

    def test_extreme_low_budget_clamps_to_min_seq_len_and_non_positive_raises(self) -> None:
        assert (
            cap_kv_max_seq_len(
                4096,
                1,
                n_layers=80,
                n_kv_heads=8,
                head_dim=128,
                min_seq_len=16,
            )
            == 16
        )
        with pytest.raises(ValueError, match="available_bytes must be > 0"):
            cap_kv_max_seq_len(
                4096,
                0,
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
            )
        with pytest.raises(ValueError, match="available_bytes must be > 0"):
            cap_kv_max_seq_len(
                4096,
                -FOUR_GIB,
                n_layers=32,
                n_kv_heads=8,
                head_dim=128,
            )


class TestPartialsAndWebGpuGuards:
    def test_expired_partials_exact_ttl_boundary_with_large_epoch_ms(self) -> None:
        now_ms = 1_797_516_207_000  # 2026-12-17 (> 2^31)
        partials = [
            {"key": "at-limit", "updated_ms": now_ms - DEFAULT_PARTIAL_TTL_MS},
            {"key": "one-ms-over", "updated_ms": now_ms - DEFAULT_PARTIAL_TTL_MS - 1},
            {"key": "fresh", "updated_ms": now_ms - 1},
        ]
        assert find_expired_partials(partials, now_ms=now_ms) == ["one-ms-over"]

    @pytest.mark.parametrize(
        "message",
        [
            "WebGPU buffer allocation failed for 4294967296 bytes",
            "Out of memory while binding storage buffer",
            "OOM on device.createBuffer",
        ],
    )
    def test_classify_failure_recognizes_large_buffer_oom(self, message: str) -> None:
        result = classify_failure(message=message)
        assert result == {"kind": "memory", "message": message, "retryable": False}

    def test_gpu_weights_plan_buffer_shards_preserves_explicit_bounds(self) -> None:
        src = (ROOT / "src" / "runtime" / "gpu" / "weights.ts").read_text(encoding="utf-8")
        assert "export function planBufferShards" in src
        assert "const limit = Math.min(maxStorageBufferBindingSize, maxBufferSize);" in src
        assert "if (!Number.isFinite(bytes) || bytes < 1)" in src
        assert "if (rows * n <= bytes) return [[0, rows]];" in src
        assert "if (!step) throw new Error(" in src
        assert "more than a buffer of this GPU" in src
