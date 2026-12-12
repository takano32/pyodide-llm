# The checkpoint's format as the converter asks for it: where every tensor is and how many bytes it takes in each dtype
# (engine/layout.py's rows, engine/dtypes.py's kinds), and the Writer that puts the tensors where they belong, a piece
# at a time.
import math
import struct

import numpy as np
from engine.dtypes import KINDS, dtype_of
from engine.layout import check_suited, file_size, form_of, placed, tensor_rows

from convert.weight_stats import analyze_packed_binary, analyze_packed_ternary


def checkpoint_size(header, dtype, form=None):
    """The bytes of a checkpoint with this header, dtype and form (FORM: what the rows take besides the header)."""
    return file_size(tensor_rows(header, form), dtype_of(dtype))


class Writer:
    """Puts pieces of the tensors of tensor_rows(), in any order, where they belong in the checkpoint buffer."""

    def __init__(self, out, header, dtype, form=None, sink=None, quantize_rows=None, said=None, on_weight_stats=None):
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
        self.dtype, self.sink, self.quantize_rows, self.on_weight_stats = dtype_of(dtype), sink, quantize_rows, on_weight_stats
        form = form_of(form)
        rows = tensor_rows(header, form)
        check_suited(rows, self.dtype)
        size = file_size(rows, self.dtype)
        if sink is not None:
            self.out = None
            sink.open(size, list(header), self.dtype, {**form, **(said or {})})
        else:
            self.out = np.frombuffer(out, dtype=np.uint8)
            if self.out.size != size:
                raise ValueError(f"Checkpoint buffer size {self.out.size} does not match expected {size} bytes")
        self.put(0, np.frombuffer(struct.pack("<7i", *header), dtype=np.uint8))
        # where every row is and how it is stored, by its number in the file
        self.places = placed(rows, self.dtype)

    def put(self, offset, array):
        raw = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        if self.sink is not None:
            self.sink.write(offset, raw)
        else:
            assert self.out is not None
            self.out[offset:offset + raw.size] = raw

    def write(self, index, first, values):
        """values: whole rows of tensor number index, beginning at its element number first. They are stored as the
        row's kind (its place's: engine/layout.py's kind_of()), whatever the file's dtype is: the vectors of a
        quantized file as float32, a row the form gives a kind of its own as that, and a row the file leaves out not
        at all."""
        place = self.places[index]
        if place.kind is None:
            return
        if place.layers:
            # a stack whose layers are each of a kind (T363): every layer's rows to the layer's own place
            values, each, done = np.asarray(values).reshape(-1), math.prod(place.row.shape[1:]), 0
            while done < values.size:
                layer, inside = divmod(first + done, each)
                take = min(each - inside, values.size - done)
                self.store(place.layers[layer], inside, values[done:done + take])
                done += take
            return
        self.store(place, first, values)

    def part(self, index, first):
        """(the place of one kind that element number first of tensor number index is in, its number there)."""
        place = self.places[index]
        if not place.layers:
            return place, first
        layer, inside = divmod(first, math.prod(place.row.shape[1:]))
        return place.layers[layer], inside

    def copy(self, index, first, raw, at=0):
        """T363.3: raw, bytes of a tensor as its row's kind stores it (llama.cpp's blocks, whose scales are inside),
        to where they belong: the tensor begins at element number first of tensor number index (a layer of a stack),
        and raw at its byte number at (any number: a piece may end inside a block)."""
        place, first = self.part(index, first)
        self.put(place.offset + KINDS[place.kind].stored_bytes(first, place.group)[0] + at, raw)

    def store(self, place, first, values):
        """values: whole rows of the tensor at place, of one kind, beginning at its element number first."""
        kind = KINDS[place.kind]
        if not kind.group:
            self.put(place.offset + first * kind.itemsize, np.asarray(values).astype(kind.name, copy=False))
            return
        rows = np.asarray(values, dtype=np.float32).reshape(-1, place.row.shape[-1])
        # (the kernels pack whole groups of 32 or more: an int8 row of smaller groups is NumPy's. T230: nothing of a
        # ternary row is rounded, the values are ternary already or this raises, on the kernel as in NumPy)
        if self.quantize_rows is not None and place.group % 32 == 0:
            packed, scales = self.quantize_rows(rows, kind.name)
        else:
            assert kind.pack is not None
            packed, scales = kind.pack(rows)
        self.put(place.offset + kind.stored_bytes(first, place.group)[0], packed)
        scale_arr = np.asarray(scales, dtype=kind.scale_type)
        self.put(place.scales + kind.scale * (first // place.group), scale_arr)
        if self.on_weight_stats is not None and kind.name in ("binary", "ternary"):
            analyzer = analyze_packed_binary if kind.name == "binary" else analyze_packed_ternary
            self.on_weight_stats(analyzer(packed, scale_arr, tensor_name=getattr(place.row, "name", "")))


HEADER_BYTES = 28  # 7 little-endian int32 fields: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len


def read_checkpoint_header(raw: bytes | bytearray | memoryview) -> tuple[int, int, int, int, int, int, int]:
    """Unpack and validate the 28-byte `<7i` binary checkpoint header."""
    buf = memoryview(raw)
    if len(buf) < HEADER_BYTES:
        raise ValueError(f"Truncated checkpoint header: expected at least {HEADER_BYTES} bytes, got {len(buf)}")
    header = struct.unpack_from("<7i", buf, 0)
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header
    if dim <= 0 or hidden_dim <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv_heads <= 0 or seq_len <= 0:
        raise ValueError(f"Invalid non-positive field in checkpoint header: {header}")
    if vocab_size == 0:
        raise ValueError("Invalid checkpoint header: vocab_size must be non-zero")
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"Invalid checkpoint header: n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
    return header


def validate_checkpoint_buffer(
    raw: bytes | bytearray | memoryview,
    dtype: str,
    form: dict | None = None,
) -> tuple[tuple[int, int, int, int, int, int, int], int]:
    """Validate a binary checkpoint's `<7i` header and exact byte length for `(dtype, form)`."""
    buf = memoryview(raw)
    header = read_checkpoint_header(buf)
    expected = checkpoint_size(header, dtype, form)
    if len(buf) != expected:
        raise ValueError(f"Checkpoint byte length {len(buf)} does not match expected {expected} for dtype={dtype!r}")
    return header, expected
