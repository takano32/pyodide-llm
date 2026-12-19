# The conversion itself: the file fed in its own order, each tensor converted as it arrives and written to its place.
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, cast

import numpy as np
from engine.dtypes import BLOCKS, EITHER, dtype_of
from engine.layout import CLASSIFIER, EMBEDDING, MATRIX, tensor_rows
from engine.proxy import plain
from numpy.typing import NDArray

from convert.checkpoint import Writer, checkpoint_size
from convert.config import check_config, checkpoint_header, head_size, normalize
from convert.families import family_of
from convert.gguf import rope_freqs_agree
from convert.plan import (
    checkpoint_form,
    factors,
    made,
    model_plan,
    resolved,
    source_shape,
    steps_of,
    transform_of,
    transformed,
)
from convert.readers import SOURCES, source_of
from convert.sources import header_rotated

# Pieces of at most this many values are converted at a time: 4 MB as float32. Measured on llm-jp-3-150m, the
# peak is the output plus 14 MB with this, plus 52 MB with pieces four times as large, at the same speed. The default
# of every piece= below: a test gives a smaller one to have a small model's tensors cut in several pieces (T640.11)
PIECE = 1024 * 1024


def convert_weights(source: Any, config: Mapping[str, Any], dtype: str, max_seq_len: int, out: Any, progress: Callable[[int, int], Any] | None = None, quantize_rows: Any = None, piece: int = PIECE) -> tuple[int, ...]:
    """Fill out, a writable buffer of checkpoint_size() bytes, from source (Safetensors or Arrays).

    progress(values done, values in all) is called after every piece. quantize_rows: see Writer. piece: the most
    values converted at a time (PIECE).
    """
    for done, total in convert_pieces(source, config, dtype, max_seq_len, out, quantize_rows, piece):
        if progress:
            progress(done, total)
    return checkpoint_header(config, source, max_seq_len)


def _part_shape(shape: tuple[int, ...], count: int, per: Any = None) -> tuple[int, ...]:
    """Shape of one source tensor feeding a row of shape `shape` split into `count` parts."""
    if count <= 1:
        return shape[1:] if per is not None and len(shape) > 1 and shape[0] == 1 else shape
    if len(shape) > 2 and count == shape[0] * shape[1]:
        return shape[2:]
    return shape[1:]


def piecewise(transform: Any) -> bool:
    """Whether a tensor with this transform goes piece by piece, as it comes: one with none, and (T261) one that is
    multiplied by a number and nothing else, whose every row is the same whatever piece it comes in (a Gemma's
    embedding, a table of 262,144 rows, which would otherwise be held whole in float32). Every other transform is
    given its whole tensor, as before: a tuple of steps too. Which transform is so is its line of TRANSFORMS."""
    return transform is None or not isinstance(transform[0], tuple) and transform_of(transform).piecewise


def convert_pieces(source: Any, config: Mapping[str, Any], dtype: str, max_seq_len: int, out: Any, quantize_rows: Any = None, piece: int = PIECE) -> Iterator[tuple[int, int]]:
    """convert_weights() as a generator that yields (values done, values in all) after every piece: whoever drives
    it can show the progress, let other work in between, and stop half way (the worker of the page does all three)."""
    config = normalize(config)
    check_config(config)
    header = checkpoint_header(config, source, max_seq_len)
    # the size the heads of wq and wk are interleaved by: another size turns rows across heads without a word
    size = head_size(config)
    form = checkpoint_form(config, source)
    writer = Writer(out, header, dtype, form, quantize_rows=quantize_rows)

    plan, shapes = model_plan(config, source, header, form)
    layout_rows = tensor_rows(header, form)
    total, done = sum(math.prod(shape) for shape in shapes), 0
    # (T283: the number of a tensor a transform multiplies by, a tensor of one value)
    def factor(name: str) -> float:
        return number_of(name, source.shape(name) if name in source else None, lambda: source.rows(name, 0, 1))

    for index, (parts, shape) in enumerate(zip(plan, shapes, strict=False)):
        if not isinstance(parts, list):
            # the RoPE tables (left out of an int8 checkpoint): cos, then sin
            writer.write(index, 0, made(config, header, plan, index))
            done += math.prod(shape)
            yield done, total
            continue
        first = 0
        name = ''
        part_list = cast(list[tuple[str, Any]], parts)
        part_shape = _part_shape(shape, len(part_list), layout_rows[index].per)
        for name, transform in part_list:
            found = source.shape(name) if name in source else None
            expected = source_shape(part_shape, transform)
            if found is None or found != expected:
                raise ValueError(f"This model cannot be converted: {name} is {found or 'missing'}, not {expected}.")
            rows = found[0] if len(found) > 1 else 1
            row = math.prod(found) // rows
            # a transform needs the whole tensor (a small one); everything else goes piece by piece
            step = rows if not piecewise(transform) or len(found) == 1 else max(1, piece // row)
            for start in range(0, rows, step):
                stop = min(start + step, rows)
                values = source.rows(name, 0, found[0]) if len(found) == 1 else source.rows(name, start, stop)
                values = transformed(values, resolved(transform, factor), size)
                writer.write(index, first, values)
                first += values.size
                done += values.size
                yield done, total
        if first != math.prod(shape):
            raise ValueError(f"Tensor {name}: wrote {first} elements, expected {math.prod(shape)}")


def number_of(name: str, shape: Sequence[int] | None, read: Callable[[], Any]) -> float:
    """T283: the one number of a tensor of the file a transform multiplies by (a BitNet's scale of a matrix): shape, the
    tensor's (None: the file has it not), read() its values."""
    if shape is None or math.prod(shape) != 1:
        raise ValueError(f"This model cannot be converted: {name} is {shape or 'missing'}, not one number.")
    return float(np.asarray(read(), dtype=np.float32).reshape(-1)[0])


class Stream:
    """The same conversion in the order of the file: feed() takes the bytes of a .safetensors file from its beginning
    to its end, in chunks of any size, and every tensor goes to its place in the checkpoint as soon as its rows are
    there. For a download: reading in the order of the output would mean hundreds of range requests, a second each.

    header: the JSON of the file (its first 8 bytes say how long it is), base: where the tensors begin, start: the
    position in the file of the first byte that feed() will get. out: a buffer of checkpoint_size() bytes, or None
    to have one made (self.out). sink and quantize_rows: see Writer. readers: the readers of the stored types on
    the SIMD kernels, by the type's name (convert/readers.py's kernel_readers(): bfloat16, T123; GGUF's Q8_0, T136; the
    two ternary types, T273), the same float32 as SOURCES' own, which read whatever type has none here. piece: the
    bytes held before a tensor's rows are converted, unless it ends first (PIECE). stops (T681): the tokens the
    answers stop at, where the conversion knows them (convert/beginning.py's): the sink gets them with the form.
    """

    def __init__(self, header: Mapping[str, Any], base: int, config: Mapping[str, Any], dtype: Any, max_seq_len: int, out: Any = None, start: int = 0, sink: Any = None, quantize_rows: Any = None,
                 readers: Mapping[str, Any] | None = None, piece: int = PIECE, stops: Sequence[int] | None = None) -> None:
        config = normalize(config)
        self.readers: dict[str, Any] = dict(readers) if readers else {}
        self.piece: int = piece
        # T385: how each stored type that has a kernel's reader was widened, by its name: "kernel" or "NumPy"
        # (a page's conversion without its reader is only slower, and said nowhere else)
        self.widened: dict[str, str] = {}
        check_config(config)
        self.tensors = {name: info for name, info in header.items() if name != "__metadata__"}
        self.rotated = header_rotated(header)  # T237: what checkpoint_form() asks
        self.header = checkpoint_header(config, self, max_seq_len)
        self.head_size = head_size(config)
        # what lays out the checkpoint and sizes the forward pass that the header does not say (T115, T124, T144):
        # the options say it, and the worker's footprint() reads it
        self.form = self.shaped(config)
        if callable(dtype):
            # T115: chosen once the header is known, from the size each quantized dtype would take (the worker's
            # automatic choice: int8 where the forward pass fits a 32-bit memory, six bits where it does not)
            sizes = {name: self.size(name) for name in EITHER}
            dtype = str(dtype(list(self.header), self.form, sizes))
        self.dtype = dtype_of(dtype)
        if out is None and sink is None:
            out = bytearray(self.size(dtype))
        self.out = out  # None when the checkpoint goes to sink
        # (T334.3's review: the sink gets the family's own options too, convert/beginning.py's options_of() has them
        # last: what the worker asks before a byte comes and the form does not say, a Gemma 2's cap of its scores)
        # (T681: and where the answers stop: the worker keeps a model of more stop tokens than the GPU's sampling holds
        # off the GPU alone, before its weights go there)
        said = {**family_of(config).options(config), **({"stop_tokens": list(stops)} if stops is not None else {})}
        self.writer = Writer(self.out, self.header, dtype, self.form, sink=sink, quantize_rows=quantize_rows, said=said)
        plan, shapes = model_plan(config, self, self.header, self.form)
        layout_rows = tensor_rows(self.header, self.form)
        self.total, self.done = sum(math.prod(shape) for shape in shapes), 0
        wanted: dict[str, list[tuple[int, int, Any]]] = {}
        self.factors: dict[str, float | None] = {}
        for index, (parts, shape) in enumerate(zip(plan, shapes, strict=False)):
            if not isinstance(parts, list):
                self.writer.write(index, 0, made(config, self.header, plan, index))
                self.done += math.prod(shape)
                continue
            first = 0
            part_list = cast(list[tuple[str, Any]], parts)
            part_shape = _part_shape(shape, len(part_list), layout_rows[index].per)
            for name, transform in part_list:
                found = tuple(self.tensors[name]["shape"]) if name in self.tensors else None
                expected = source_shape(part_shape, transform)
                if found != expected:
                    raise ValueError(f"This model cannot be converted: {name} is {found or 'missing'}, not {expected}.")
                source_of(name, self.tensors[name]["dtype"])
                # T283: the tensors it multiplies by, each one number, read as they pass (factor())
                for by in factors(transform):
                    info = self.tensors.get(by)
                    number_of(by, info and tuple(info["shape"]), lambda: [0.0])
                    if info is None:
                        raise ValueError(f"Missing scale factor tensor: {by}")
                    source_of(by, info["dtype"])
                    self.factors.setdefault(by, None)
                # GPT-2's c_attn holds q, k and v in one matrix, so one tensor of the file can feed several
                wanted.setdefault(name, []).append((index, first, transform))
                first += math.prod(part_shape)
        # what to do with each stretch of the file, in the order of the file
        self.steps: list[tuple[int, int, str, Any]] = []
        for name, info in sorted(self.tensors.items(), key=lambda item: int(item[1]["data_offsets"][0])):
            begin, end = info["data_offsets"]
            # T136: a table to check as it passes, not to convert (gguf_weights); T283: a number to multiply by
            target = wanted.get(name) or ("check" if info.get("rope_freqs") else "factor" if name in self.factors else None)
            self.steps.append((base + begin, base + end, name, target))
        self.position: int = start
        self.step: int = 0
        self.pending: bytearray = bytearray()
        self.first: int = 0
        # T137: last completed tensor boundary (step, next_begin, done) for bit-exact conversion resume
        first_begin = self.steps[0][0] if self.steps else start
        self.boundary: tuple[int, int, int] = (0, first_begin, self.done)
        self.config: dict[str, Any] = dict(config)

    def shaped(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return checkpoint_form(config, self)

    def __contains__(self, name: str) -> bool:  # what checkpoint_header() asks
        return name in self.tensors

    def size(self, dtype: str) -> int:
        """The bytes of the checkpoint in that dtype."""
        return checkpoint_size(self.header, dtype, self.form)

    @property
    def state(self) -> dict[str, int]:
        """T137: resumable checkpoint state at the last completed tensor boundary."""
        step, begin, done = self.boundary
        return {
            "step": step,
            "begin": begin,
            "done": done,
            "total": self.total,
            "bytes": self.size(self.dtype),
        }

    def resume(self, step: int, begin: int, done: int, total: int | None = None, bytes: int | None = None) -> int:
        """T137: resume streaming conversion at a verified tensor boundary (step, begin, done).

        Validates total, bytes, step range, and exact byte offset alignment so a mismatched or stale
        progress record is never silently stitched into a checkpoint. Returns the byte offset to fetch from.
        """
        if total is not None and int(total) != self.total:
            raise ValueError(f"Resume total mismatch: recorded {total}, expected {self.total}.")
        expected_bytes = self.size(self.dtype)
        if bytes is not None and int(bytes) != expected_bytes:
            raise ValueError(f"Resume checkpoint size mismatch: recorded {bytes}, expected {expected_bytes}.")
        step = int(step)
        begin = int(begin)
        done = int(done)
        if step < 0 or step > len(self.steps):
            raise ValueError(f"Resume step out of range: {step} not in [0, {len(self.steps)}].")
        expected_begin = self.steps[step][0] if step < len(self.steps) else (self.steps[-1][1] if self.steps else self.position)
        if begin != expected_begin:
            raise ValueError(f"Resume offset mismatch at step {step}: recorded {begin}, expected {expected_begin}.")
        if done < 0 or done > self.total:
            raise ValueError(f"Resume done count out of range: {done} not in [0, {self.total}].")
        self.step = step
        self.position = begin
        self.done = done
        self.pending = bytearray()
        self.first = 0
        self.boundary = (step, begin, done)
        return begin

    def feed(self, data: Any) -> tuple[int, int]:
        """data: the next bytes of the file. Returns (values done, values in all)."""
        data = memoryview(plain(data)).cast("B")
        offset = 0
        while offset < len(data) and self.step < len(self.steps):
            begin, end, name, target = self.steps[self.step]
            here = self.position + offset
            if here < begin:  # the JSON header, padding, or a tensor nobody needs
                offset += min(begin - here, len(data) - offset)
                continue
            take = min(end - here, len(data) - offset)
            if target == "check":
                self.pending += data[offset:offset + take]
                if here + take == end:
                    rope_freqs_agree(np.frombuffer(bytes(self.pending), dtype=np.float32), self.config)
            elif target == "factor":
                self.pending += data[offset:offset + take]
                if here + take == end:
                    info = self.tensors[name]
                    def read(_info: Mapping[str, Any] = info) -> NDArray[Any]:
                        return SOURCES[_info["dtype"]].read(bytes(self.pending))
                    self.factors[name] = number_of(name, tuple(info["shape"]), read)
            elif target is not None:
                self.pending += data[offset:offset + take]
                self.convert(name, target, last=here + take == end)
            offset += take
            if here + take == end:
                self.step, self.pending, self.first = self.step + 1, bytearray(), 0
                next_begin = self.steps[self.step][0] if self.step < len(self.steps) else end
                self.boundary = (self.step, next_begin, self.done)
        self.position += len(data)
        return self.done, self.total

    def convert(self, name: str, targets: list[tuple[int, int, Any]], last: bool) -> None:
        info = self.tensors[name]
        source = SOURCES[info["dtype"]]
        reader = self.readers.get(source.name) or source.read
        if source.kernel:
            self.widened[source.name] = "NumPy" if reader is source.read else "kernel"
        shape = tuple(info["shape"])
        # T136's third stage: a GPT-2's Conv1D matrix, which the GGUF holds as (out, in), is read in that shape
        stored = tuple(reversed(shape)) if info.get("transposed") else shape
        row = source.bytes(math.prod(stored[1:]) if len(stored) > 1 else int(stored[0]) if stored else 0)
        # the head permutation needs its whole matrix (a small one); everything else goes row by row, as it comes.
        # A GGUF's tensor held in another order than Hugging Face's is put back whole too
        again = info.get("turned") or info.get("split") or info.get("transposed") or info.get("tiled")
        whole = any(not piecewise(transform) for _, _, transform in targets) or len(targets) > 1 or bool(again)
        rows = len(self.pending) // row if not whole or last else 0
        if whole and last:
            rows = stored[0] if len(stored) > 1 else 1  # a vector is one row of its own length
        if rows == 0 or (len(self.pending) < self.piece and not last):
            return
        values = reader(bytes(self.pending[:rows * row]))
        del self.pending[:rows * row]
        if len(stored) > 1:
            values = values.reshape(rows, *stored[1:])
        if info.get("transposed"):
            values = values.T  # back to (in, out), which the plan transposes as it does a safetensors' own
        if info.get("turned"):
            # a GGUF of a Llama holds q and k turned already (llama.cpp's convert does what permute_heads does):
            # back to Hugging Face's order, so that the plan below turns them once, like everything else
            values = unturned(values, info["turned"])
        if info.get("split"):
            values = unsplit(values, info["split"])
        if info.get("tiled"):
            values = untiled(values, *info["tiled"])
        for index, first, transform in targets:
            out = transformed(values, resolved(left_to_do(transform, info.get("done")), self.factor), self.head_size)
            self.writer.write(index, first + self.first, out)
            self.done += out.size
            # T285: let the target go before the next is made of the same tensor (a Qwen3.5's q and its gate of one
            # q_proj: a 27B's are 120 MiB each in float32, beside the 240 MiB of the whole)
            del out
        self.first += 0 if whole else values.size

    def factor(self, name: str) -> float:
        """T283: the number a tensor of the file holds that a transform multiplies by, which has passed already."""
        val = self.factors.get(name)
        if val is None:
            raise ValueError(f"This model cannot be converted: {name} comes after the tensor it multiplies.")
        return val

    def finish(self) -> tuple[int, ...]:
        if self.step < len(self.steps) or self.done != self.total:
            raise ValueError("The file ended before all of its tensors were read.")
        return self.header


# ---- T363.3: a GGUF's blocks kept as they are
class Kept(Stream):
    """The same conversion with the tensors a GGUF holds in llama.cpp's blocks left the bytes they are, where they can
    be (kept_form()): the form says the kinds of those rows ("kinds"), and dtype how the others are stored. A row is whole
    blocks, so the rows llama.cpp or the plan move are moved as bytes. Stream itself is as it was, with nothing to ask
    on a piece's way."""

    def __init__(self, *args: Any, **more: Any) -> None:
        super().__init__(*args, **more)
        # the tensors that stay, and for each the rows of the file that each of its rows of the checkpoint is made of
        # (order(); None: one row, in the file's own order)
        self.stay: dict[str, list[NDArray[Any]] | None] = {}
        for _, _, name, targets in self.steps:
            if not isinstance(targets, list):
                continue
            target_list = cast(list[tuple[int, int, Any]], targets)
            stay = [self.writer.part(index, first)[0].kind in BLOCKS for index, first, _ in target_list]
            if not (all(stay) or not any(stay)):
                # (the rows one tensor feeds are kept or widened together)
                raise ValueError(f"Tensor {name}: rows must be kept or widened together")
            if stay[0]:
                info = self.tensors[name]
                orders = [order(info, transform, self.head_size) for _, _, transform in target_list]
                same = len(orders) == 1 and np.array_equal(orders[0], np.arange(held(info)[0]))
                self.stay[name] = None if same else orders

    def shaped(self, config: Mapping[str, Any]) -> dict[str, Any]:
        form = checkpoint_form(config, self)
        return {**form, **kept_form(model_plan(config, self, self.header, form)[0], tensor_rows(self.header, form), self.tensors)}

    def convert(self, name: str, targets: list[tuple[int, int, Any]], last: bool) -> None:
        """A tensor that stays: its bytes to their place. In the file's order as they come, wherever a piece ends; a
        tensor whose rows move, once it is all there."""
        if name not in self.stay:
            return super().convert(name, targets, last)
        info, orders = self.tensors[name], self.stay[name]
        if orders is None:
            (index, first, _), raw, source = targets[0], np.frombuffer(self.pending, dtype=np.uint8), SOURCES[info["dtype"]]
            self.writer.copy(index, first, raw, self.first)
            # (the values of the whole blocks that are there now)
            self.done += source.values * ((self.first + raw.size) // source.size - self.first // source.size)
            self.first, self.pending = self.first + raw.size, bytearray()
        elif last:
            shape = held(info)
            rows = np.frombuffer(self.pending, dtype=np.uint8).reshape(shape[0], -1)
            for (index, first, _), moved in zip(targets, orders, strict=False):
                self.writer.copy(index, first, rows[moved])
                self.done += moved.size * shape[1]


# the roles of the rows a quantized file quantizes: the ones that may stay in a GGUF's blocks
KEPT = (MATRIX, EMBEDDING, CLASSIFIER)


def stays(info: Mapping[str, Any], transform: Any) -> bool:
    """Whether a tensor of the file can be its row's bytes as it is: in llama.cpp's blocks, and reaching the row by
    moves of whole rows alone (a row is whole blocks), with no value changed and nothing transposed. Value heads tiled
    along the columns (a Qwen3.5's ssm_out, by half a block) are no such move: they stay where they are, and the form
    says so (kept_form()'s "tiled"). T636: a GPT-2's Conv1D matrix, which the GGUF holds as (out, in) and the reader
    turns to Hugging Face's (in, out) ("transposed"), is turned back by its one step of the plan, a transpose or one
    of c_attn's parts: its rows are the file's, or a run of them. Which transforms are so are TRANSFORMS' moves_rows
    and turns_back."""
    steps = steps_of(transform)
    if info.get("transposed"):
        return info["dtype"] in BLOCKS and len(steps) == 1 and transform_of(steps[0]).turns_back
    return info["dtype"] in BLOCKS and all(transform_of(step).moves_rows for step in steps)


def held(info: Mapping[str, Any]) -> tuple[int, ...]:
    """The shape a tensor has in the file: the header's, but for one the reader says is transposed."""
    return tuple(reversed(info["shape"])) if info.get("transposed") else tuple(info["shape"])


def kept_form(plan: Sequence[Any], rows: Sequence[Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """What the form says of a conversion that keeps a GGUF's blocks: "kinds", the rows whose tensors all stay
    (stays()) with the type of each (a stack's by its layers, or the one they all are), and "tiled", whether such a
    row's columns are in llama.cpp's order of the value heads. A stack of which one layer cannot stay is widened whole,
    as every row was. plan and rows: the plan and the rows without them, tensors: the header's."""
    kinds: dict[str, Any] = {}
    tiled = False
    for row, parts in zip(rows, plan, strict=False):
        if row.role in KEPT and isinstance(parts, list):
            part_list = cast(list[tuple[str, Any]], parts)
            if all(name in tensors and stays(tensors[name], transform) for name, transform in part_list):
                types = [tensors[name]["dtype"] for name, _ in part_list]
                kinds[row.name] = types[0] if len(set(types)) == 1 else types
                tiled = tiled or any(tensors[name].get("tiled", [0])[-1] == 1 for name, _ in part_list)
    return {"kinds": kinds or None, "tiled": tiled or None}


def order(info: Mapping[str, Any], transform: Any, head_size: int) -> NDArray[Any]:
    """The rows of a tensor of the file, by their numbers there, that its row of the checkpoint is made of, one after
    the other: what convert() does to the values (a GGUF's own order put back, then the plan's transform), done to the
    numbers of the rows. A transposed tensor's numbers are a row of the (in, out) the reader hands on (T636)."""
    rows = np.arange(held(info)[0])
    if info.get("transposed"):
        return transformed(rows[None, :], transform, head_size).ravel()
    if info.get("turned"):
        rows = unturned(rows, info["turned"])
    if info.get("split"):
        rows = unsplit(rows, info["split"])
    if info.get("tiled") and info["tiled"][-1] == 0:
        rows = untiled(rows, *info["tiled"])
    return transformed(rows, transform, head_size)


def left_to_do(transform: Any, done: str | None) -> Any:
    """transform without the step a GGUF's tensor comes with (gguf_model()'s "done", T236: the 1 llama.cpp adds to a
    Qwen3.5's norms, its -exp(A_log)). A tensor said to come with a step the plan does not have for it is refused: the
    table of names and the plan would have drifted apart, and the values would go through changed once too often."""
    if not done:
        return transform
    steps = steps_of(transform)
    left = tuple(step for step in steps if step[0] != done)
    if len(left) != len(steps) - 1:
        raise ValueError(f"A tensor of this GGUF comes with the step {done!r} done, which the conversion has not for it.")
    return left or None


def unturned(w: NDArray[Any], heads: int) -> NDArray[Any]:
    """The inverse of permute_heads: adjacent pairs of each head back to [first halves, second halves]."""
    rows = w.shape[0] // heads
    return w.reshape(heads, rows // 2, 2, -1).transpose(0, 2, 1, 3).reshape(w.shape)


def unsplit(w: NDArray[Any], heads: int) -> NDArray[Any]:
    """GPT-NeoX's query_key_value (or its bias) as llama.cpp stores it, [all of q; all of k; all of v], back to
    Hugging Face's order, q, k and v of the first head, then of the second, ... (T136's third stage)."""
    return w.reshape(3, heads, w.shape[0] // 3 // heads, -1).swapaxes(0, 1).reshape(w.shape)


def untiled(w: NDArray[Any], first: int, key_heads: int, per: int, size: int, axis: int = 0) -> NDArray[Any]:
    """The value heads of a Qwen3.5's linear-attention layer as llama.cpp stores them where a key head has per (more
    than one) of them, back to Hugging Face's order (T245). Hugging Face holds them grouped by their key head: the per
    value heads of key head 0, then those of key head 1, ... llama.cpp writes them tiled, every key head's first value
    head, then every key head's second, ..., so that its broadcast of the key heads over the value heads is a plain
    repeat (conversion/qwen.py's _reorder_v_heads at dcd387a4): the value head at place j * key_heads + h of the GGUF
    is Hugging Face's value head h * per + j. w: the whole tensor. The heads are what it has from first on along axis,
    size entries to a head; what stands before first (q and k in in_proj_qkv and in the convolution's channels) stays."""
    w = np.moveaxis(np.asarray(w), axis, 0)
    if w.shape[0] - first != key_heads * per * size:
        raise ValueError(f"{w.shape[0] - first} are not {key_heads * per} value heads of {size}.")
    heads = w[first:].reshape(per, key_heads, size, *w.shape[1:]).swapaxes(0, 1).reshape(-1, *w.shape[1:])
    return np.moveaxis(np.concatenate([w[:first], heads]), 0, axis)
