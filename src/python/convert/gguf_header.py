# convert/gguf_header.py (T1122): binary GGUF header parser & defensive boundary limits.
import struct


class Incomplete(Exception):
    """The GGUF header goes on past the bytes given: fetch more and try again."""


GGUF_VALUES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

# T924.1.1: explicit boundary limits against malformed / adversarial GGUF headers (DoS / OOM prevention)
MAX_GGUF_STRING_BYTES = 16 * 1024 * 1024
MAX_GGUF_METADATA_ENTRIES = 65_536
MAX_GGUF_TENSORS = 100_000
MAX_GGUF_ARRAY_LEN = 2_000_000
MAX_GGUF_ARRAY_DEPTH = 4
MAX_GGUF_DIMS = 8
MAX_GGUF_DIM = 1 << 30
MAX_GGUF_OFFSET = 1 << 53
MAX_GGUF_ALIGNMENT = 1 << 20


def gguf_read(data):
    """(metadata, tensors, base) from the first bytes of a GGUF file: tensors maps each name to its ggml type,
    its shape (outermost first, as NumPy has it) and its offset from base, where the data begins."""
    data = memoryview(data).cast("B")
    at = 0

    def take(fmt):
        nonlocal at
        size = struct.calcsize(fmt)
        if at + size > len(data):
            raise Incomplete(f"GGUF header truncated at byte {at}: expected {size} more bytes, only {len(data) - at} available.")
        (value,) = struct.unpack_from(fmt, data, at)
        at += size
        return value

    def string():
        nonlocal at
        size = take("<Q")
        if size > MAX_GGUF_STRING_BYTES:
            raise ValueError(f"GGUF string length {size} exceeds limit {MAX_GGUF_STRING_BYTES}.")
        if at + size > len(data):
            raise Incomplete(f"GGUF header truncated at byte {at}: expected {size} more bytes, only {len(data) - at} available.")
        at += size
        return bytes(data[at - size:at]).decode("utf-8", errors="replace")

    def value(kind, depth=0):
        if kind == 8:
            return string()
        if kind == 9:
            if depth >= MAX_GGUF_ARRAY_DEPTH:
                raise ValueError(f"GGUF nested array depth exceeds limit {MAX_GGUF_ARRAY_DEPTH}.")
            item, arr_count = take("<I"), take("<Q")
            if arr_count > MAX_GGUF_ARRAY_LEN:
                raise ValueError(f"GGUF array length {arr_count} exceeds limit {MAX_GGUF_ARRAY_LEN}.")
            return [value(item, depth + 1) for _ in range(arr_count)]
        if kind not in GGUF_VALUES:
            raise ValueError(f"This GGUF file has a value of type {kind}, which is not in the format.")
        return take(GGUF_VALUES[kind])

    if len(data) >= 4 and bytes(data[:4]) != b"GGUF":
        raise ValueError("This is not a GGUF file.")
    take("<I")
    version = take("<I")
    if version not in (2, 3):
        raise ValueError(f"This GGUF file is of version {version}; only 2 and 3 are supported.")
    count, entries = take("<Q"), take("<Q")
    if count > MAX_GGUF_TENSORS:
        raise ValueError(f"GGUF tensor count {count} exceeds limit {MAX_GGUF_TENSORS}.")
    if entries > MAX_GGUF_METADATA_ENTRIES:
        raise ValueError(f"GGUF metadata entry count {entries} exceeds limit {MAX_GGUF_METADATA_ENTRIES}.")
    metadata = {"_gguf_version": version}
    for _ in range(entries):
        key = string()
        metadata[key] = value(take("<I"))
    tensors = {}
    for _ in range(count):
        name = string()
        ndim = take("<I")
        if ndim == 0 or ndim > MAX_GGUF_DIMS:
            raise ValueError(f"GGUF tensor {name!r} has invalid rank {ndim} (must be 1..{MAX_GGUF_DIMS}).")
        dims = []
        for _ in range(ndim):
            dim = take("<Q")
            if dim == 0 or dim > MAX_GGUF_DIM:
                raise ValueError(f"GGUF tensor {name!r} has invalid dimension {dim}.")
            dims.append(dim)
        ggml_type = take("<I")
        offset = take("<Q")
        if offset > MAX_GGUF_OFFSET:
            raise ValueError(f"GGUF tensor {name!r} offset {offset} exceeds limit {MAX_GGUF_OFFSET}.")
        if name in tensors:
            raise ValueError(f"Corrupted GGUF header: duplicate tensor name {name!r}.")
        tensors[name] = {"type": ggml_type, "shape": list(reversed(dims)), "offset": offset}
    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0 or alignment > MAX_GGUF_ALIGNMENT:
        raise ValueError(f"invalid general.alignment: {alignment!r}")
    return metadata, tensors, (at + alignment - 1) // alignment * alignment
