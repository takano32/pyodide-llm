"""Resilience tests for src/python/convert/grids_iq1s.py (T1537):
table integrity, boundary indices, malformed inputs, and corrupted IQ1_S digit payloads."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from convert import grids
from convert.grids_iq1s import (
    _IQ1S,
    IQ1S_ENTRIES,
    IQ1S_EXPECTED_LEN,
    IQ1S_LEVELS,
    IQ1S_WIDTH,
    decode_iq1s_grid,
    lookup_iq1s_entry,
    validate_iq1s_digits,
    validate_iq1s_indices,
)


def test_builtin_iq1s_table_integrity_and_grids_parity() -> None:
    assert len(_IQ1S) == IQ1S_EXPECTED_LEN == IQ1S_ENTRIES * IQ1S_WIDTH == 16384
    assert validate_iq1s_digits(_IQ1S) == _IQ1S

    decoded = decode_iq1s_grid()
    assert decoded.shape == (IQ1S_ENTRIES, IQ1S_WIDTH)
    assert decoded.dtype == np.int8
    assert set(np.unique(decoded).tolist()) == set(IQ1S_LEVELS)

    # Exact parity with convert/grids.py's grid("IQ1S")
    assert np.array_equal(decoded, grids.grid("IQ1S"))

    # Boundary entries: entry 0 is all -1 ("00000000"), entry 2047 is all +1 ("22222222")
    assert lookup_iq1s_entry(0) == (-1, -1, -1, -1, -1, -1, -1, -1)
    assert lookup_iq1s_entry(IQ1S_ENTRIES - 1) == (1, 1, 1, 1, 1, 1, 1, 1)

    # Spot-check every 127th entry plus boundaries against decoded table
    for idx in (*range(0, IQ1S_ENTRIES, 127), IQ1S_ENTRIES - 1):
        assert list(lookup_iq1s_entry(idx)) == decoded[idx].tolist()


def test_decode_custom_small_grid() -> None:
    custom = "01202101"
    arr = decode_iq1s_grid(custom, entries=2, width=4)
    assert arr.dtype == np.int8
    assert arr.tolist() == [[-1, 0, 1, -1], [1, 0, -1, 0]]


@pytest.mark.parametrize("bad_digits", [None, b"0" * IQ1S_EXPECTED_LEN, 12345, ["0"] * IQ1S_EXPECTED_LEN])
def test_validate_iq1s_digits_rejects_non_str(bad_digits: Any) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        validate_iq1s_digits(bad_digits)


@pytest.mark.parametrize("bad_len_digits", ["", "0" * 8, _IQ1S[:-1], _IQ1S + "0"])
def test_validate_iq1s_digits_rejects_wrong_length(bad_len_digits: str) -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        validate_iq1s_digits(bad_len_digits)


@pytest.mark.parametrize("bad_char", ["3", "9", "-", "a", " ", "\n", "\x00"])
def test_validate_iq1s_digits_rejects_corrupted_characters(bad_char: str) -> None:
    corrupted = _IQ1S[:100] + bad_char + _IQ1S[101:]
    with pytest.raises(ValueError, match="invalid character"):
        validate_iq1s_digits(corrupted)
    with pytest.raises(ValueError, match="invalid character"):
        decode_iq1s_grid(corrupted)


@pytest.mark.parametrize(
    ("entries", "width"),
    [(0, 8), (-1, 8), (True, 8), (2048, 0), (2048, -4), (2048, False), ("2048", 8), (2048, 1.5)],
)
def test_validate_iq1s_digits_rejects_invalid_dimensions(entries: Any, width: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        validate_iq1s_digits(_IQ1S, entries=entries, width=width)


@pytest.mark.parametrize("bad_index", [True, False, 0.0, "0", None, [0]])
def test_lookup_iq1s_entry_rejects_non_int_indices(bad_index: Any) -> None:
    with pytest.raises(TypeError, match="must be an int"):
        lookup_iq1s_entry(bad_index)


@pytest.mark.parametrize("oob_index", [-2048, -1, IQ1S_ENTRIES, IQ1S_ENTRIES + 1, 1 << 20])
def test_lookup_iq1s_entry_rejects_out_of_range_indices(oob_index: int) -> None:
    with pytest.raises(IndexError, match="out of range"):
        lookup_iq1s_entry(oob_index)


def test_lookup_iq1s_entry_rejects_corrupted_custom_digits() -> None:
    with pytest.raises(ValueError, match="invalid character"):
        lookup_iq1s_entry(0, digits="3" + _IQ1S[1:])


def test_validate_iq1s_indices_accepts_valid_boundaries() -> None:
    single = validate_iq1s_indices(0)
    assert single.dtype == np.uint16
    assert int(single) == 0

    arr = validate_iq1s_indices(np.array([[0, 1, 1024], [1025, 2046, 2047]], dtype=np.int32))
    assert arr.dtype == np.uint16
    assert arr.shape == (2, 3)
    assert arr[1, 2] == 2047


@pytest.mark.parametrize("bad_empty", [None, [], np.empty((0, 4), dtype=np.int32)])
def test_validate_iq1s_indices_rejects_none_and_empty(bad_empty: Any) -> None:
    with pytest.raises(ValueError):
        validate_iq1s_indices(bad_empty)


@pytest.mark.parametrize("bad_dtype", [True, False, np.array([True, False]), np.array([0.0, 1.0]), np.array(["0"])])
def test_validate_iq1s_indices_rejects_non_integer_dtypes(bad_dtype: Any) -> None:
    with pytest.raises(TypeError):
        validate_iq1s_indices(bad_dtype)


@pytest.mark.parametrize("oob_indices", [-1, IQ1S_ENTRIES, [0, -1], [0, IQ1S_ENTRIES], [2047, 4095]])
def test_validate_iq1s_indices_rejects_out_of_range(oob_indices: Any) -> None:
    with pytest.raises(IndexError, match="out of range"):
        validate_iq1s_indices(oob_indices)
