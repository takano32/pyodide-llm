"""T1795: Boundary and resilience unit tests for KV cache max_seq_len auto-cap."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from engine.storage_plan import cap_kv_max_seq_len, kv_bytes_per_token


def _llama_7b_kwargs(**overrides: Any) -> dict[str, Any]:
    # 32 layers, 8 kv_heads, 128 head_dim -> 2 * 32 * 8 * 128 * 2 = 131_072 bytes/token (128 KiB) in FP16
    base: dict[str, Any] = {
        "n_layers": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "bytes_per_element": 2,
    }
    base.update(overrides)
    return base


class TestKvBytesPerToken:
    def test_exact_per_token_footprint_across_dtypes(self) -> None:
        # 2 * 32 * 8 * 128 * bpe
        assert kv_bytes_per_token(**_llama_7b_kwargs(bytes_per_element=1)) == 65_536
        assert kv_bytes_per_token(**_llama_7b_kwargs(bytes_per_element=2)) == 131_072
        assert kv_bytes_per_token(**_llama_7b_kwargs(bytes_per_element=4)) == 262_144

        # Llama-3 70B FP16: 2 * 80 * 8 * 128 * 2 = 327_680 bytes/token
        assert kv_bytes_per_token(n_layers=80, n_kv_heads=8, head_dim=128, bytes_per_element=2) == 327_680

        # NumPy integral coercion
        assert (
            kv_bytes_per_token(
                n_layers=np.int32(4),  # type: ignore[arg-type]
                n_kv_heads=np.int64(2),  # type: ignore[arg-type]
                head_dim=np.int32(64),  # type: ignore[arg-type]
                bytes_per_element=np.int32(2),  # type: ignore[arg-type]
            )
            == 2048
        )


class TestCapKvMaxSeqLenNormalAndBoundaries:
    def test_never_exceeds_requested_when_memory_is_abundant(self) -> None:
        capped = cap_kv_max_seq_len(
            4096,
            16 * 1024**3,  # 16 GiB
            **_llama_7b_kwargs(),
        )
        assert capped == 4096

    def test_scales_down_with_reserve_ratio_and_element_sizes(self) -> None:
        # Per token: FP16 = 128 KiB, FP32 = 256 KiB, INT8 = 64 KiB
        # Budget = 256 MiB, reserve_ratio = 0.25 -> usable = 192 MiB = 196_608 KiB
        budget = 256 * 1024 * 1024
        cap_fp16 = cap_kv_max_seq_len(100_000, budget, **_llama_7b_kwargs(bytes_per_element=2), reserve_ratio=0.25)
        cap_fp32 = cap_kv_max_seq_len(100_000, budget, **_llama_7b_kwargs(bytes_per_element=4), reserve_ratio=0.25)
        cap_int8 = cap_kv_max_seq_len(100_000, budget, **_llama_7b_kwargs(bytes_per_element=1), reserve_ratio=0.25)

        assert cap_fp16 == 1536
        assert cap_fp32 == 768
        assert cap_int8 == 3072
        assert cap_int8 == 2 * cap_fp16 == 4 * cap_fp32

    def test_exact_boundary_fits_without_float_precision_loss(self) -> None:
        per_token = kv_bytes_per_token(n_layers=1, n_kv_heads=1, head_dim=1, bytes_per_element=1)
        assert per_token == 2

        # reserve_ratio = 0.2 -> usable = 4/5 of budget. For N=500 tokens -> need 1000 usable -> budget = 1250
        assert (
            cap_kv_max_seq_len(
                1000,
                1250,
                n_layers=1,
                n_kv_heads=1,
                head_dim=1,
                bytes_per_element=1,
                reserve_ratio=0.2,
            )
            == 500
        )
        # 1 byte less -> usable = floor(1249 * 4 / 5) = 999 -> 499 tokens
        assert (
            cap_kv_max_seq_len(
                1000,
                1249,
                n_layers=1,
                n_kv_heads=1,
                head_dim=1,
                bytes_per_element=1,
                reserve_ratio=0.2,
            )
            == 499
        )

        # reserve_ratio = 0.0 uses 100% of budget
        assert (
            cap_kv_max_seq_len(
                1000,
                200,
                n_layers=1,
                n_kv_heads=1,
                head_dim=1,
                bytes_per_element=1,
                reserve_ratio=0.0,
            )
            == 100
        )

        # > 2^53 budget retains exact integer precision (no float64 rounding loss)
        huge_tokens = (1 << 55) + 7
        huge_budget = huge_tokens * per_token
        assert (
            cap_kv_max_seq_len(
                huge_tokens + 100,
                huge_budget,
                n_layers=1,
                n_kv_heads=1,
                head_dim=1,
                bytes_per_element=1,
                reserve_ratio=0.0,
            )
            == huge_tokens
        )

    def test_huge_requested_max_seq_len_caps_cleanly(self) -> None:
        # Llama-3 70B FP16 (327_680 B/tok) with 2 GiB budget and 0.25 reserve -> 1.5 GiB usable -> 4915 tokens
        capped = cap_kv_max_seq_len(
            10**12,
            2 * 1024**3,
            n_layers=80,
            n_kv_heads=8,
            head_dim=128,
            bytes_per_element=2,
            reserve_ratio=0.25,
        )
        assert capped == (2 * 1024**3 * 3 // 4) // 327_680 == 4915

    def test_extreme_low_memory_clamps_to_min_seq_len(self) -> None:
        # 1 byte available is far below 131_072 B/token -> clamps to min_seq_len
        assert cap_kv_max_seq_len(4096, 1, **_llama_7b_kwargs()) == 1
        assert cap_kv_max_seq_len(4096, 1, **_llama_7b_kwargs(), min_seq_len=64) == 64
        # When requested == min_seq_len
        assert cap_kv_max_seq_len(32, 1, **_llama_7b_kwargs(), min_seq_len=32) == 32


class TestCapKvMaxSeqLenInvalidInputs:
    @pytest.mark.parametrize("bad_budget", [0, -1, -1024])
    def test_rejects_zero_and_negative_budget(self, bad_budget: int) -> None:
        with pytest.raises(ValueError, match="available_bytes must be > 0"):
            cap_kv_max_seq_len(4096, bad_budget, **_llama_7b_kwargs())

    def test_rejects_min_seq_len_above_requested(self) -> None:
        with pytest.raises(ValueError, match="min_seq_len"):
            cap_kv_max_seq_len(128, 10**9, **_llama_7b_kwargs(), min_seq_len=256)

    @pytest.mark.parametrize(
        "bad_ratio",
        [-0.001, -1.0, 1.0, 1.0001, 2.0, float("nan"), float("inf"), float("-inf")],
    )
    def test_rejects_invalid_reserve_ratio_values(self, bad_ratio: float) -> None:
        with pytest.raises(ValueError, match="reserve_ratio"):
            cap_kv_max_seq_len(4096, 10**9, **_llama_7b_kwargs(), reserve_ratio=bad_ratio)

    @pytest.mark.parametrize("bad_ratio", [True, False, "0.25", None, [0.25]])
    def test_rejects_invalid_reserve_ratio_types(self, bad_ratio: Any) -> None:
        with pytest.raises(TypeError, match="reserve_ratio"):
            cap_kv_max_seq_len(4096, 10**9, **_llama_7b_kwargs(), reserve_ratio=bad_ratio)

    @pytest.mark.parametrize(
        "param",
        ["n_layers", "n_kv_heads", "head_dim", "bytes_per_element", "min_seq_len"],
    )
    @pytest.mark.parametrize("bad_val", [0, -1])
    def test_rejects_non_positive_int_params(self, param: str, bad_val: int) -> None:
        kwargs = _llama_7b_kwargs()
        kwargs[param] = bad_val
        with pytest.raises(ValueError, match="> 0"):
            cap_kv_max_seq_len(4096, 10**9, **kwargs)

    @pytest.mark.parametrize("bad_req", [0, -10])
    def test_rejects_non_positive_requested(self, bad_req: int) -> None:
        with pytest.raises(ValueError, match="> 0"):
            cap_kv_max_seq_len(bad_req, 10**9, **_llama_7b_kwargs())

    @pytest.mark.parametrize("bad_type", [True, False, 1.5, 4.0, "4", None])
    def test_rejects_bool_float_str_none_for_int_fields(self, bad_type: Any) -> None:
        with pytest.raises(TypeError, match="positive int"):
            cap_kv_max_seq_len(bad_type, 10**9, **_llama_7b_kwargs())
        with pytest.raises(TypeError, match="positive int"):
            cap_kv_max_seq_len(4096, bad_type, **_llama_7b_kwargs())
        with pytest.raises(TypeError, match="positive int"):
            cap_kv_max_seq_len(4096, 10**9, **_llama_7b_kwargs(n_layers=bad_type))

    @pytest.mark.parametrize("bad_nonfinite", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_nan_inf_for_int_fields(self, bad_nonfinite: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            cap_kv_max_seq_len(bad_nonfinite, 10**9, **_llama_7b_kwargs())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite"):
            cap_kv_max_seq_len(4096, bad_nonfinite, **_llama_7b_kwargs())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite"):
            cap_kv_max_seq_len(4096, 10**9, **_llama_7b_kwargs(head_dim=bad_nonfinite))
