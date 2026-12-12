"""Unit tests for T1504: convert/checkpoint.py strict types, boundary guards, and corrupted-input resilience."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.checkpoint import (
    HEADER_BYTES,
    INT32_MAX,
    INT32_MIN,
    Writer,
    checkpoint_size,
    read_checkpoint_header,
    validate_checkpoint_buffer,
)

BASE_HEADER = (64, 128, 2, 4, 2, 64, 32)
UNSHARED_HEADER = (64, 128, 2, 4, 2, -64, 32)


class _RecordingSink:
    def __init__(self) -> None:
        self.opened: tuple[int, list[int], str, dict[str, Any]] | None = None
        self.writes: list[tuple[int, bytes]] = []

    def open(self, size: int, header: list[int], dtype: str, form: dict[str, Any]) -> None:
        self.opened = (size, header, dtype, form)

    def write(self, offset: int, raw: np.ndarray[Any, np.dtype[np.uint8]]) -> None:
        self.writes.append((offset, bytes(raw)))


def test_header_validation_accepts_valid_shared_unshared_and_numpy_ints() -> None:
    np_header = [np.int32(v) for v in UNSHARED_HEADER]
    size = checkpoint_size(np_header, "float32")
    assert size == checkpoint_size(UNSHARED_HEADER, "float32")

    buf = bytearray(size)
    writer = Writer(buf, np_header, "float32")
    assert writer.header == UNSHARED_HEADER
    assert writer.size == size

    parsed_header, parsed_size = validate_checkpoint_buffer(buf, "float32")
    assert parsed_header == UNSHARED_HEADER
    assert parsed_size == size


@pytest.mark.parametrize(
    "bad_header",
    [
        (),
        (64, 128, 2, 4, 2, 64),
        (64, 128, 2, 4, 2, 64, 32, 1),
    ],
)
def test_header_wrong_length_rejected(bad_header: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="expected 7 fields"):
        checkpoint_size(bad_header, "float32")


@pytest.mark.parametrize("bad_container", ["1234567", b"1234567", bytearray(7), 123, None])
def test_header_wrong_container_type_rejected(bad_container: Any) -> None:
    with pytest.raises(TypeError, match="7-element integer sequence"):
        checkpoint_size(bad_container, "float32")


@pytest.mark.parametrize(
    "bad_header",
    [
        (True, 128, 2, 4, 2, 64, 32),
        (64, 128.0, 2, 4, 2, 64, 32),
        (64, 128, "2", 4, 2, 64, 32),
        (INT32_MAX + 1, 128, 2, 4, 2, 64, 32),
        (64, 128, 2, 4, 2, INT32_MIN - 1, 32),
    ],
)
def test_header_invalid_field_types_and_int32_overflow_rejected(bad_header: Any) -> None:
    with pytest.raises(ValueError):
        checkpoint_size(bad_header, "float32")


@pytest.mark.parametrize(
    "bad_header,pattern",
    [
        ((0, 128, 2, 4, 2, 64, 32), "non-positive"),
        ((64, -1, 2, 4, 2, 64, 32), "non-positive"),
        ((64, 128, 0, 4, 2, 64, 32), "non-positive"),
        ((64, 128, 2, 0, 2, 64, 32), "non-positive"),
        ((64, 128, 2, 4, -2, 64, 32), "non-positive"),
        ((64, 128, 2, 4, 2, 64, 0), "non-positive"),
        ((64, 128, 2, 4, 2, 0, 32), "vocab_size must be non-zero"),
        ((64, 128, 2, 5, 2, 64, 32), "divisible by n_kv_heads"),
        ((64, 128, 2, 2, 4, 64, 32), "divisible by n_kv_heads"),
    ],
)
def test_header_semantic_invariants_rejected(bad_header: tuple[int, ...], pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        checkpoint_size(bad_header, "float32")

    raw = struct.pack("<7i", *bad_header)
    with pytest.raises(ValueError, match=pattern):
        read_checkpoint_header(raw)


def test_read_checkpoint_header_handles_typed_memoryview_and_rejects_malformed() -> None:
    arr = np.array(BASE_HEADER, dtype="<i4")
    assert read_checkpoint_header(memoryview(arr)) == BASE_HEADER

    for truncated_len in (0, 1, HEADER_BYTES - 1):
        with pytest.raises(ValueError, match="Truncated checkpoint header"):
            read_checkpoint_header(b"\x00" * truncated_len)

    for bad_raw in (None, "not-bytes", 42):
        with pytest.raises(TypeError, match="bytes-like"):
            read_checkpoint_header(bad_raw)  # type: ignore[arg-type]

    non_contiguous = memoryview(bytearray(64))[::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        read_checkpoint_header(non_contiguous)


def test_validate_checkpoint_buffer_rejects_corrupted_length_dtype_and_form() -> None:
    size = checkpoint_size(BASE_HEADER, "int8")
    buf = bytearray(size)
    Writer(buf, BASE_HEADER, "int8")

    # Truncated and oversized payloads
    with pytest.raises(ValueError, match="does not match expected"):
        validate_checkpoint_buffer(bytes(buf[:-1]), "int8")
    with pytest.raises(ValueError, match="does not match expected"):
        validate_checkpoint_buffer(bytes(buf) + b"\x00", "int8")

    # Unknown dtype
    with pytest.raises(ValueError):
        validate_checkpoint_buffer(buf, "float64")

    # Non-mapping form
    with pytest.raises(TypeError, match="form must be a mapping"):
        validate_checkpoint_buffer(buf, "int8", form="bad")  # type: ignore[arg-type]


def test_writer_init_guards_and_sink_contract() -> None:
    size = checkpoint_size(BASE_HEADER, "float32")

    with pytest.raises(ValueError, match="writable output buffer"):
        Writer(None, BASE_HEADER, "float32")

    with pytest.raises(ValueError, match="must be writable"):
        Writer(bytes(size), BASE_HEADER, "float32")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="bytes-like"):
        Writer(12345, BASE_HEADER, "float32")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="does not match expected"):
        Writer(bytearray(size + 4), BASE_HEADER, "float32")

    with pytest.raises(TypeError, match="form must be a mapping"):
        Writer(bytearray(size), BASE_HEADER, "float32", form=["bad"])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="said must be a mapping"):
        Writer(bytearray(size), BASE_HEADER, "float32", said="bad")  # type: ignore[arg-type]

    sink = _RecordingSink()
    writer = Writer(None, BASE_HEADER, "float32", form={"bias": True}, sink=sink, said={"stop": [2]})
    assert writer.out is None
    assert sink.opened is not None
    opened_size, opened_header, opened_dtype, opened_form = sink.opened
    assert opened_size == checkpoint_size(BASE_HEADER, "float32", {"bias": True})
    assert opened_header == list(BASE_HEADER)
    assert opened_dtype == "float32"
    assert opened_form["bias"] is True
    assert opened_form["stop"] == [2]
    assert sink.writes == [(0, struct.pack("<7i", *BASE_HEADER))]


def test_writer_put_bounds_and_index_guards() -> None:
    size = checkpoint_size(BASE_HEADER, "float32")
    buf = bytearray(size)
    writer = Writer(buf, BASE_HEADER, "float32")

    # Exact end-of-buffer boundary write succeeds
    writer.put(size - 4, np.array([1.5], dtype=np.float32))
    assert struct.unpack_from("<f", buf, size - 4)[0] == pytest.approx(1.5)

    # Negative, bool, and out-of-bounds offsets rejected
    with pytest.raises(ValueError, match="non-negative"):
        writer.put(-4, np.zeros(1, dtype=np.float32))
    with pytest.raises(ValueError, match="integer"):
        writer.put(True, np.zeros(1, dtype=np.uint8))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exceeds checkpoint size"):
        writer.put(size - 2, np.zeros(4, dtype=np.uint8))

    # Sink mode also enforces checkpoint size bounds
    sink = _RecordingSink()
    sink_writer = Writer(None, BASE_HEADER, "float32", sink=sink)
    with pytest.raises(ValueError, match="exceeds checkpoint size"):
        sink_writer.put(sink_writer.size, np.zeros(1, dtype=np.uint8))

    # Negative and out-of-range tensor indices rejected
    with pytest.raises(IndexError, match="out of range"):
        writer.write(-1, 0, np.zeros(1, dtype=np.float32))
    with pytest.raises(IndexError, match="out of range"):
        writer.write(len(writer.places), 0, np.zeros(1, dtype=np.float32))
    with pytest.raises(ValueError, match="integer"):
        writer.part(False, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        writer.part(0, -1)


def test_writer_store_and_copy_guards_for_quantized_and_unquantized_tensors() -> None:
    size = checkpoint_size(BASE_HEADER, "int8")
    buf = bytearray(size)
    writer = Writer(buf, BASE_HEADER, "int8")

    # Find a quantized matrix tensor, an unquantized vector tensor, and an omitted table tensor (kind is None)
    quant_idx = next(i for i, p in enumerate(writer.places) if p.kind == "int8")
    vec_idx = next(i for i, p in enumerate(writer.places) if p.kind == "float32")
    omitted_idx = next(i for i, p in enumerate(writer.places) if p.kind is None)

    quant_place = writer.places[quant_idx]
    vec_place = writer.places[vec_idx]

    # Unquantized tensor overflow rejected
    vec_total = int(np.prod(vec_place.row.shape))
    with pytest.raises(ValueError, match="exceeds tensor capacity"):
        writer.write(vec_idx, vec_total - 1, np.zeros(2, dtype=np.float32))

    # Quantized tensor: misaligned `first`, bad row width multiple, and capacity overflow rejected
    row_width = quant_place.row.shape[-1]
    quant_total = int(np.prod(quant_place.row.shape))
    with pytest.raises(ValueError, match="aligned to group size"):
        writer.write(quant_idx, 1, np.zeros(row_width, dtype=np.float32))
    with pytest.raises(ValueError, match="not divisible by tensor row width"):
        writer.write(quant_idx, 0, np.zeros(row_width - 1, dtype=np.float32))
    with pytest.raises(ValueError, match="exceeds tensor capacity"):
        writer.write(quant_idx, quant_total, np.zeros(row_width, dtype=np.float32))

    # Omitted tensor: write() is a no-op, copy() raises ValueError
    writer.write(omitted_idx, 0, np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="no writable single storage kind"):
        writer.copy(omitted_idx, 0, b"\x00\x01")

    # copy(): negative `at` and tensor-region overflow rejected; valid in-bounds copy succeeds
    with pytest.raises(ValueError, match="non-negative"):
        writer.copy(vec_idx, 0, b"\x00\x00\x00\x00", at=-1)
    with pytest.raises(ValueError, match="exceeds tensor byte size"):
        writer.copy(vec_idx, 0, bytes(vec_place.size + 1))
    writer.copy(vec_idx, 0, b"\x01\x02\x03\x04", at=0)
    assert bytes(buf[vec_place.offset : vec_place.offset + 4]) == b"\x01\x02\x03\x04"


def test_writer_layered_stack_bounds_and_valid_write() -> None:
    # Mixed-kind stack where layer 0 is float32 and layer 1 is int8
    form = {"kinds": {"wq": ("float32", "int8")}}
    size = checkpoint_size(BASE_HEADER, "int8", form)
    buf = bytearray(size)
    writer = Writer(buf, BASE_HEADER, "int8", form=form)

    layered_idx = next(i for i, p in enumerate(writer.places) if p.layers)
    layered_place = writer.places[layered_idx]
    layer_elems = int(np.prod(layered_place.row.shape[1:]))
    total_elems = len(layered_place.layers) * layer_elems

    # Valid full write across both layers succeeds
    data = np.linspace(-0.5, 0.5, total_elems, dtype=np.float32)
    writer.write(layered_idx, 0, data)

    # Overflow beyond total layered capacity rejected
    with pytest.raises(ValueError, match="exceeds tensor capacity"):
        writer.write(layered_idx, total_elems - 1, np.zeros(2, dtype=np.float32))

    # part() beyond last layer rejected
    with pytest.raises(ValueError, match="out of range"):
        writer.part(layered_idx, total_elems)
