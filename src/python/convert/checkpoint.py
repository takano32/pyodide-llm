# The checkpoint's format as the converter asks for it: where every tensor is and how many bytes it takes in each dtype
# (engine/layout.py's rows, engine/dtypes.py's kinds), and the Writer that puts the tensors where they belong, a piece
# at a time.
from __future__ import annotations

import itertools
import math
import os
import re
import secrets
import struct
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from engine.dtypes import KINDS, dtype_of
from engine.layout import Place, check_suited, file_size, form_of, placed, tensor_rows

from convert.weight_stats import WeightDistributionStats, analyze_packed_binary, analyze_packed_ternary

HEADER_FIELDS = 7
HEADER_BYTES = 28  # 7 little-endian int32 fields: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

HeaderTuple = tuple[int, int, int, int, int, int, int]
ReadableBuffer = bytes | bytearray | memoryview
WritableBuffer = bytearray | memoryview | np.ndarray[Any, Any]
QuantizeRowsFn = Callable[[np.ndarray[Any, np.dtype[np.float32]], str], tuple[Any, Any]]
WeightStatsCallback = Callable[[WeightDistributionStats], Any]


class CheckpointSink(Protocol):
    def open(self, size: int, header: list[int], dtype: str, form: dict[str, Any]) -> Any: ...
    def write(self, offset: int, raw: np.ndarray[Any, np.dtype[np.uint8]]) -> Any: ...


def _require_int(value: Any, name: str, *, allow_negative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    parsed = int(cast(Any, value))
    if not allow_negative and parsed < 0:
        raise ValueError(f"{name} must be non-negative, got {parsed}")
    return parsed


def _validate_mapping(value: Mapping[str, Any] | None, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(cast(object, value), Mapping):
        raise TypeError(f"{name} must be a mapping or None, got {type(value).__name__}")
    return dict(value)


def _as_byte_view(raw: ReadableBuffer) -> memoryview:
    if isinstance(raw, str):
        raise TypeError("Checkpoint buffer must be bytes-like, not str")
    try:
        view = memoryview(raw)
    except TypeError as exc:
        raise TypeError(f"Checkpoint buffer must be bytes-like, got {type(raw).__name__}") from exc
    if not view.c_contiguous:
        raise ValueError("Checkpoint buffer must be C-contiguous")
    return view.cast("B")


def _validate_header(header: Sequence[int]) -> HeaderTuple:
    if isinstance(header, (str, bytes, bytearray)):
        raise TypeError(f"Checkpoint header must be a 7-element integer sequence, got {type(header).__name__}")
    try:
        raw_items = tuple(header)
    except TypeError as exc:
        raise TypeError(f"Checkpoint header must be a 7-element integer sequence, got {type(header).__name__}") from exc
    if len(raw_items) != HEADER_FIELDS:
        raise ValueError(f"Invalid checkpoint header length: expected {HEADER_FIELDS} fields, got {len(raw_items)}")

    parsed: list[int] = []
    for idx, field in enumerate(raw_items):
        val = _require_int(field, f"header[{idx}]", allow_negative=True)
        if val < INT32_MIN or val > INT32_MAX:
            raise ValueError(
                f"Checkpoint header field header[{idx}]={val} is outside signed 32-bit integer range"
            )
        parsed.append(val)

    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = parsed
    result: HeaderTuple = (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
    if dim <= 0 or hidden_dim <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv_heads <= 0 or seq_len <= 0:
        raise ValueError(f"Invalid non-positive field in checkpoint header: {result}")
    if vocab_size == 0:
        raise ValueError("Invalid checkpoint header: vocab_size must be non-zero")
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"Invalid checkpoint header: n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    return result


def checkpoint_size(header: Sequence[int], dtype: str, form: Mapping[str, Any] | None = None) -> int:
    """The bytes of a checkpoint with this header, dtype and form (FORM: what the rows take besides the header)."""
    validated_header = _validate_header(header)
    validated_form = _validate_mapping(form, "form")
    return int(file_size(tensor_rows(validated_header, validated_form), dtype_of(dtype)))


class Writer:
    """Puts pieces of the tensors of tensor_rows(), in any order, where they belong in the checkpoint buffer."""

    dtype: str
    sink: CheckpointSink | None
    quantize_rows: QuantizeRowsFn | None
    on_weight_stats: WeightStatsCallback | None
    out: np.ndarray[Any, np.dtype[np.uint8]] | None
    size: int
    header: HeaderTuple
    places: list[Place]

    def __init__(
        self,
        out: WritableBuffer | None,
        header: Sequence[int],
        dtype: str,
        form: Mapping[str, Any] | None = None,
        sink: CheckpointSink | None = None,
        quantize_rows: QuantizeRowsFn | None = None,
        said: Mapping[str, Any] | None = None,
        on_weight_stats: WeightStatsCallback | None = None,
    ) -> None:
        """out: a buffer of the checkpoint's size, or None with sink: an object with open(size, header, dtype,
        form) and write(offset, array of bytes), for a checkpoint that lives outside Python (T93: the WebAssembly
        memory of src/runtime/forward.ts, which the header and the rest size, T115). Pyodide's own memory never shrinks,
        so a converted model that went through a Python buffer on its way there would keep taking its size twice.
        form (llm.FORM, see checkpoint_form()): what the file does not say, which lays out its tensors and
        sizes the forward pass besides the header; the sink gets it whole, and with it said: the options of the
        model's family that the converter gives the engine besides (convert/beginning.py's options_of(): T334.3's
        review, a Gemma 2's cap of its scores keeps it off the GPU alone before its weights come) and the stop
        tokens (T681: more than the GPU samples keep it off the GPU alone too), none of which lays out a row."""
        # quantize_rows: the dtypes' packing on the SIMD kernels (llm.kernel_quantizer), the same bytes
        # several times faster, for rows of whole groups of 32; NumPy's (the dtype's pack) for anything else, and
        # where there are no kernels
        validated_header = _validate_header(header)
        validated_form = _validate_mapping(form, "form")
        validated_said = _validate_mapping(said, "said")

        self.dtype = dtype_of(dtype)
        self.sink = sink
        self.quantize_rows = quantize_rows
        self.on_weight_stats = on_weight_stats
        self.header = validated_header

        resolved_form = form_of(validated_form)
        rows = tensor_rows(validated_header, resolved_form)
        check_suited(rows, self.dtype)
        size = int(file_size(rows, self.dtype))
        self.size = size

        if sink is not None:
            self.out = None
            sink.open(size, list(validated_header), self.dtype, {**resolved_form, **(validated_said or {})})
        else:
            if out is None:
                raise ValueError("Writer requires either a writable output buffer 'out' or a 'sink'")
            try:
                buf = np.frombuffer(out, dtype=np.uint8)
            except TypeError as exc:
                raise TypeError(f"Checkpoint output buffer must be bytes-like, got {type(out).__name__}") from exc
            if not buf.flags.writeable:
                raise ValueError("Checkpoint output buffer must be writable")
            if buf.size != size:
                raise ValueError(f"Checkpoint buffer size {buf.size} does not match expected {size} bytes")
            self.out = buf

        self.put(0, np.frombuffer(struct.pack("<7i", *validated_header), dtype=np.uint8))
        # where every row is and how it is stored, by its number in the file
        self.places = placed(rows, self.dtype)

    def _place_at(self, index: int) -> Place:
        idx = _require_int(index, "index", allow_negative=True)
        if idx < 0 or idx >= len(self.places):
            raise IndexError(f"Tensor index {idx} out of range for {len(self.places)} checkpoint tensors")
        return self.places[idx]

    def put(self, offset: int, array: Any) -> None:
        byte_offset = _require_int(offset, "offset")
        raw = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        if byte_offset + raw.size > self.size:
            raise ValueError(
                f"Write at offset {byte_offset} of {raw.size} bytes exceeds checkpoint size {self.size}"
            )
        if self.sink is not None:
            self.sink.write(byte_offset, raw)
        else:
            if self.out is None:
                raise RuntimeError("Writer has neither an output buffer nor a sink")
            self.out[byte_offset : byte_offset + raw.size] = raw

    def write(self, index: int, first: int, values: Any) -> None:
        """values: whole rows of tensor number index, beginning at its element number first. They are stored as the
        row's kind (its place's: engine/layout.py's kind_of()), whatever the file's dtype is: the vectors of a
        quantized file as float32, a row the form gives a kind of its own as that, and a row the file leaves out not
        at all."""
        place = self._place_at(index)
        elem_first = _require_int(first, "first")
        if place.kind is None:
            return
        if place.layers:
            # a stack whose layers are each of a kind (T363): every layer's rows to the layer's own place
            flat = np.asarray(values).reshape(-1)
            each = math.prod(place.row.shape[1:])
            if each <= 0:
                raise ValueError(f"Invalid layer element count {each} for tensor index {index}")
            total_elements = len(place.layers) * each
            if elem_first + flat.size > total_elements:
                raise ValueError(
                    f"Write of {flat.size} elements at offset {elem_first} exceeds tensor capacity {total_elements}"
                )
            done = 0
            while done < flat.size:
                layer, inside = divmod(elem_first + done, each)
                take = min(each - inside, flat.size - done)
                self.store(place.layers[layer], inside, flat[done : done + take])
                done += take
            return
        self.store(place, elem_first, values)

    def part(self, index: int, first: int) -> tuple[Place, int]:
        """(the place of one kind that element number first of tensor number index is in, its number there)."""
        place = self._place_at(index)
        elem_first = _require_int(first, "first")
        if not place.layers:
            return place, elem_first
        each = math.prod(place.row.shape[1:])
        if each <= 0:
            raise ValueError(f"Invalid layer element count {each} for tensor index {index}")
        layer, inside = divmod(elem_first, each)
        if layer >= len(place.layers):
            raise ValueError(
                f"Element offset {elem_first} maps to layer {layer}, out of range for {len(place.layers)} layers"
            )
        return place.layers[layer], inside

    def copy(self, index: int, first: int, raw: Any, at: int = 0) -> None:
        """T363.3: raw, bytes of a tensor as its row's kind stores it (llama.cpp's blocks, whose scales are inside),
        to where they belong: the tensor begins at element number first of tensor number index (a layer of a stack),
        and raw at its byte number at (any number: a piece may end inside a block)."""
        byte_at = _require_int(at, "at")
        place, elem_first = self.part(index, first)
        if not isinstance(place.kind, str) or place.kind not in KINDS:
            raise ValueError(f"Tensor index {index} has no writable single storage kind: {place.kind!r}")
        kind = KINDS[place.kind]
        if kind.group:
            if place.group <= 0:
                raise ValueError(f"Invalid quantization group size {place.group} for kind {kind.name!r}")
            if elem_first % place.group != 0:
                raise ValueError(
                    f"Element offset {elem_first} must be aligned to group size {place.group} for kind {kind.name!r}"
                )
            elem_byte_offset = kind.stored_bytes(elem_first, place.group)[0]
        else:
            elem_byte_offset = elem_first * kind.itemsize
        raw_bytes = np.ascontiguousarray(raw).reshape(-1).view(np.uint8)
        byte_offset = place.offset + elem_byte_offset + byte_at
        if byte_offset + raw_bytes.size > place.offset + place.size:
            raise ValueError(
                f"Raw copy of {raw_bytes.size} bytes at relative offset {byte_offset - place.offset} "
                f"exceeds tensor byte size {place.size}"
            )
        self.put(byte_offset, raw_bytes)

    def store(self, place: Place, first: int, values: Any) -> None:
        """values: whole rows of the tensor at place, of one kind, beginning at its element number first."""
        elem_first = _require_int(first, "first")
        if not isinstance(place.kind, str) or place.kind not in KINDS:
            raise ValueError(f"Invalid storage kind for store(): {place.kind!r}")
        kind = KINDS[place.kind]
        total_elements = math.prod(place.row.shape)
        if not kind.group:
            arr = np.asarray(values).astype(kind.name, copy=False)
            if elem_first + arr.size > total_elements:
                raise ValueError(
                    f"Write of {arr.size} elements at offset {elem_first} exceeds tensor capacity {total_elements}"
                )
            self.put(place.offset + elem_first * kind.itemsize, arr)
            return

        if place.group <= 0:
            raise ValueError(f"Invalid quantization group size {place.group} for kind {kind.name!r}")
        if elem_first % place.group != 0:
            raise ValueError(
                f"Element offset {elem_first} must be aligned to group size {place.group} for kind {kind.name!r}"
            )
        row_width = place.row.shape[-1]
        if row_width <= 0:
            raise ValueError(f"Invalid tensor row width {row_width} for kind {kind.name!r}")

        flat = np.asarray(values, dtype=np.float32)
        if flat.size % row_width != 0:
            raise ValueError(
                f"Value count {flat.size} is not divisible by tensor row width {row_width}"
            )
        if elem_first + flat.size > total_elements:
            raise ValueError(
                f"Write of {flat.size} elements at offset {elem_first} exceeds tensor capacity {total_elements}"
            )
        rows = flat.reshape(-1, row_width)
        # (the kernels pack whole groups of 32 or more: an int8 row of smaller groups is NumPy's. T230: nothing of a
        # ternary row is rounded, the values are ternary already or this raises, on the kernel as in NumPy)
        if self.quantize_rows is not None and place.group % 32 == 0:
            packed, scales = self.quantize_rows(rows, kind.name)
        else:
            if kind.pack is None:
                raise ValueError(f"Storage kind {kind.name!r} does not define a pack function")
            packed, scales = kind.pack(rows)
        self.put(place.offset + kind.stored_bytes(elem_first, place.group)[0], packed)
        scale_arr = np.asarray(scales, dtype=kind.scale_type)
        self.put(place.scales + kind.scale * (elem_first // place.group), scale_arr)
        if self.on_weight_stats is not None and kind.name in ("binary", "ternary"):
            analyzer = analyze_packed_binary if kind.name == "binary" else analyze_packed_ternary
            self.on_weight_stats(analyzer(packed, scale_arr, tensor_name=getattr(place.row, "name", "")))


def read_checkpoint_header(raw: ReadableBuffer) -> HeaderTuple:
    """Unpack and validate the 28-byte `<7i` binary checkpoint header."""
    buf = _as_byte_view(raw)
    if len(buf) < HEADER_BYTES:
        raise ValueError(f"Truncated checkpoint header: expected at least {HEADER_BYTES} bytes, got {len(buf)}")
    header = struct.unpack_from("<7i", buf, 0)
    return _validate_header(header)


def validate_checkpoint_buffer(
    raw: ReadableBuffer,
    dtype: str,
    form: Mapping[str, Any] | None = None,
) -> tuple[HeaderTuple, int]:
    """Validate a binary checkpoint's `<7i` header and exact byte length for `(dtype, form)`."""
    buf = _as_byte_view(raw)
    header = read_checkpoint_header(buf)
    expected = checkpoint_size(header, dtype, form)
    if len(buf) != expected:
        raise ValueError(f"Checkpoint byte length {len(buf)} does not match expected {expected} for dtype={dtype!r}")
    return header, expected
_TEMP_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TEMP_COUNTER = itertools.count(1)
_TEMP_COUNTER_LOCK = threading.Lock()


def _sanitize_temp_slug(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(cast(object, value), str):
        raise TypeError(f"{field} must be a str or None, got {type(value).__name__}")
    cleaned = _TEMP_SLUG_RE.sub("-", value.strip()).strip(".-")
    if not cleaned:
        raise ValueError(f"{field} must contain at least one alphanumeric character, got {value!r}")
    return cleaned[:48]


def _next_temp_seq() -> int:
    with _TEMP_COUNTER_LOCK:
        return next(_TEMP_COUNTER)


def staging_checkpoint_path(
    target: str | Path,
    *,
    dtype: str | None = None,
    variant: str | None = None,
    token: str | None = None,
) -> Path:
    """T1591: Build a collision-free staging temp path in `target`'s directory for parallel/multi-quant conversions."""
    if not isinstance(cast(object, target), (str, Path)):
        raise TypeError(f"target must be str or Path, got {type(target).__name__}")
    final_path = Path(target)
    if not str(target).strip() or not final_path.name or final_path.name in (".", ".."):
        raise ValueError(f"Invalid checkpoint target path: {target!r}")

    parts: list[str] = [f".{final_path.name}"]
    dtype_slug = _sanitize_temp_slug(dtype, field="dtype")
    if dtype_slug is not None:
        parts.append(dtype_slug)
    variant_slug = _sanitize_temp_slug(variant, field="variant")
    if variant_slug is not None:
        parts.append(variant_slug)

    if token is not None:
        token_slug = _sanitize_temp_slug(token, field="token")
        if token_slug is None:
            raise ValueError("Temporary checkpoint token cannot be empty")
        parts.append(token_slug)
    else:
        parts.append(f"p{os.getpid()}")
        parts.append(f"t{threading.get_ident()}")
        parts.append(f"s{_next_temp_seq()}")
        parts.append(secrets.token_hex(6))

    parts.append("tmp")
    return final_path.parent / ".".join(parts)


@contextmanager
def atomic_checkpoint_path(
    target: str | Path,
    *,
    dtype: str | None = None,
    variant: str | None = None,
    token: str | None = None,
) -> Generator[Path, None, None]:
    """T1591: Exclusively reserve a unique staging path and atomically replace `target` on success."""
    final_path = Path(target)
    if not isinstance(cast(object, target), (str, Path)) or not str(target).strip() or not final_path.name or final_path.name in (".", ".."):
        raise ValueError(f"Invalid checkpoint target path: {target!r}")
    final_path.parent.mkdir(parents=True, exist_ok=True)

    staging: Path | None = None
    attempts = 1 if token is not None else 8
    for _ in range(attempts):
        candidate = staging_checkpoint_path(final_path, dtype=dtype, variant=variant, token=token)
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if token is not None:
                raise
            continue
        os.close(fd)
        staging = candidate
        break
    if staging is None:
        raise RuntimeError(f"Failed to allocate unique staging checkpoint path for {final_path}")

    try:
        yield staging
        os.replace(staging, final_path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


def write_checkpoint_atomic(
    target: str | Path,
    payload: ReadableBuffer,
    *,
    dtype: str | None = None,
    variant: str | None = None,
    token: str | None = None,
) -> Path:
    """T1591: Write a checkpoint byte buffer via an exclusive collision-free staging file and atomic replace."""
    view = _as_byte_view(payload)
    final_path = Path(target)
    with atomic_checkpoint_path(final_path, dtype=dtype, variant=variant, token=token) as staging:
        with open(staging, "wb") as fh:
            fh.write(view)
    return final_path
