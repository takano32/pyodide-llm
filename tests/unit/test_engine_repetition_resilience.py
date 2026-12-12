"""T1665: Resilience, boundary, memory-limit, and malformed-input unit tests for engine.repetition."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, overload

import numpy as np
import pytest
from engine.repetition import (
    MAX_PERIOD,
    MAX_TOKENS_LEN,
    MIN_LOOP_SPAN,
    MIN_REPEATS,
    kept,
    least_span,
    longest_periodic_span,
    repeats_in,
)


class _OversizedVirtualSequence(Sequence[int]):
    """O(1)-memory sequence reporting length > MAX_TOKENS_LEN for boundary guard testing."""

    def __init__(self, length: int) -> None:
        self._length = length

    def __len__(self) -> int:
        return self._length

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        if isinstance(index, slice):
            return [0]
        return 0


class TestRepetitionNormalAndBoundaryPaths:
    def test_empty_and_short_sequences_return_zero_span_and_default_least_span(self) -> None:
        for seq in ([], [42], [42, 42], np.array([], dtype=np.int32), (1, 2)):
            assert longest_periodic_span(seq) == 0
            assert least_span(seq) == MIN_LOOP_SPAN

    def test_min_repeats_and_max_period_boundaries(self) -> None:
        assert longest_periodic_span([7, 7]) == 0
        assert longest_periodic_span([7] * MIN_REPEATS) == MIN_REPEATS

        # Period exactly MAX_PERIOD repeated MIN_REPEATS times is detected.
        cycle = list(range(MAX_PERIOD))
        assert longest_periodic_span(cycle * MIN_REPEATS) == MAX_PERIOD * MIN_REPEATS
        assert least_span(cycle * MIN_REPEATS) == max(MIN_LOOP_SPAN, 2 * MAX_PERIOD * MIN_REPEATS)

        # Period MAX_PERIOD + 1 with distinct tokens is beyond MAX_PERIOD.
        too_long_cycle = list(range(MAX_PERIOD + 1))
        assert longest_periodic_span(too_long_cycle * MIN_REPEATS) == 0

    def test_repeats_in_handles_mixed_sequence_types_and_empty_cycle_without_hanging(self) -> None:
        assert repeats_in([1, 2, 1, 2, 1, 2], []) == 0
        assert repeats_in([], [1, 2]) == 0
        assert repeats_in([1], [1, 2]) == 0
        assert repeats_in((1, 2, 1, 2, 3, 1, 2), np.array([1, 2], dtype=np.int32)) == 2
        assert repeats_in(np.array([5, 5, 5, 5], dtype=np.int64), [5]) == 4

    def test_kept_preserves_prompt_repeats_clamps_and_handles_oob_start(self) -> None:
        written = [9, 1, 2, 1, 2, 1, 2, 1, 2]
        assert kept([], written, period=2, start=1) == 3
        assert kept([1, 2, 1, 2, 1, 2], written, period=2, start=1) == 7
        assert kept([1, 2] * 10, written, period=2, start=1) == len(written)
        assert kept([], written, period=2, start=len(written)) == len(written)
        assert kept([], written, period=2, start=len(written) + 5) == len(written)


class TestRepetitionMalformedInputsAndMemoryBounds:
    @pytest.mark.parametrize("bad_seq", ["abc", b"abc", bytearray(b"abc"), None, 123, {"a": 1}])
    def test_rejects_non_token_sequence_types(self, bad_seq: Any) -> None:
        with pytest.raises(TypeError, match="1-D integer token sequence"):
            longest_periodic_span(bad_seq)
        with pytest.raises(TypeError, match="1-D integer token sequence"):
            least_span(bad_seq)
        with pytest.raises(TypeError, match="1-D integer token sequence"):
            repeats_in(bad_seq, [1])
        with pytest.raises(TypeError, match="1-D integer token sequence"):
            repeats_in([1, 1, 1], bad_seq)
        with pytest.raises(TypeError, match="1-D integer token sequence"):
            kept(bad_seq, [1, 1, 1], 1, 0)

    def test_rejects_non_1d_and_non_integer_or_bool_arrays(self) -> None:
        with pytest.raises(ValueError, match="1-D token sequence"):
            longest_periodic_span(np.array(5, dtype=np.int64))
        with pytest.raises(ValueError, match="1-D token sequence"):
            longest_periodic_span(np.zeros((2, 3), dtype=np.int64))
        with pytest.raises(ValueError, match="boolean array"):
            longest_periodic_span(np.array([True, False, True], dtype=np.bool_))
        with pytest.raises(ValueError, match="expected integer dtype"):
            longest_periodic_span(np.array([1.0, float("nan"), 1.0], dtype=np.float32))
        with pytest.raises(ValueError, match="expected integer dtype"):
            longest_periodic_span(np.array([1.0, float("inf"), 1.0], dtype=np.float64))

    @pytest.mark.parametrize("bad_list", [[1, True, 1], [1, 2.5, 1], [1, float("nan"), 1], [1, "2", 1]])
    def test_rejects_invalid_list_elements(self, bad_list: list[Any]) -> None:
        with pytest.raises(ValueError, match="expected integer token ID"):
            longest_periodic_span(bad_list)

    @pytest.mark.parametrize(
        ("period", "start", "match"),
        [
            (0, 0, "period"),
            (-2, 0, "period"),
            (True, 0, "period"),
            (1, -1, "start"),
            (1, False, "start"),
        ],
    )
    def test_kept_rejects_invalid_period_and_start(self, period: Any, start: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            kept([], [1, 1, 1], period, start)

    def test_rejects_sequence_exceeding_max_tokens_len(self) -> None:
        oversized = _OversizedVirtualSequence(MAX_TOKENS_LEN + 1)
        with pytest.raises(ValueError, match=f"MAX_TOKENS_LEN \\({MAX_TOKENS_LEN}\\)"):
            longest_periodic_span(oversized)
        with pytest.raises(ValueError, match=f"MAX_TOKENS_LEN \\({MAX_TOKENS_LEN}\\)"):
            repeats_in(oversized, [1])
