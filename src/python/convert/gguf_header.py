# convert/gguf_header.py (T1122, T1534): binary GGUF header parser & defensive boundary limits.
from __future__ import annotations

import struct
from typing import Any

BufferLike = bytes | bytearray | memoryview


class Incomplete(Exception):
    """The GGUF header goes on past the bytes given: fetch more and try again."""


GGUF_VALUES: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

# T924.1.1: explicit boundary limits against malformed / adversarial GGUF headers (DoS / OOM prevention)
MAX_GGUF_STRING_BYTES: int = 16 * 1024 * 1024
MAX_GGUF_METADATA_ENTRIES: int = 65_536
MAX_GGUF_TENSORS: int = 100_000
MAX_GGUF_ARRAY_LEN: int = 2_000_000
MAX_GGUF_ARRAY_DEPTH: int = 4
MAX_GGUF_DIMS: int = 8
MAX_GGUF_DIM: int = 1 << 30
MAX_GGUF_OFFSET: int = 1 << 53
MAX_GGUF_ALIGNMENT: int = 1 << 20


def gguf_read(data: BufferLike) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    """(metadata, tensors, base) from the first bytes of a GGUF file: tensors maps each name to its ggml type,
    its shape (outermost first, as NumPy has it) and its offset from base, where the data begins."""
    view = memoryview(data).cast("B")
    at = 0

    def take(fmt: str) -> Any:
        nonlocal at
        size = struct.calcsize(fmt)
        if at + size > len(view):
            raise Incomplete(
                f"GGUF header truncated at byte {at}: expected {size} more bytes, only {len(view) - at} available."
            )
        (val,) = struct.unpack_from(fmt, view, at)
        at += size
        return val

    def string() -> str:
        nonlocal at
        size: int = take("<Q")
        if size > MAX_GGUF_STRING_BYTES:
            raise ValueError(f"GGUF string length {size} exceeds limit {MAX_GGUF_STRING_BYTES}.")
        if at + size > len(view):
            raise Incomplete(
                f"GGUF header truncated at byte {at}: expected {size} more bytes, only {len(view) - at} available."
            )
        at += size
        return bytes(view[at - size : at]).decode("utf-8", errors="replace")

    def value(kind: int, depth: int = 0) -> Any:
        if kind == 8:
            return string()
        if kind == 9:
            if depth >= MAX_GGUF_ARRAY_DEPTH:
                raise ValueError(f"GGUF nested array depth exceeds limit {MAX_GGUF_ARRAY_DEPTH}.")
            item: int = take("<I")
            arr_count: int = take("<Q")
            if arr_count > MAX_GGUF_ARRAY_LEN:
                raise ValueError(f"GGUF array length {arr_count} exceeds limit {MAX_GGUF_ARRAY_LEN}.")
            return [value(item, depth + 1) for _ in range(arr_count)]
        if kind not in GGUF_VALUES:
            raise ValueError(f"This GGUF file has a value of type {kind}, which is not in the format.")
        return take(GGUF_VALUES[kind])

    if len(view) >= 4 and bytes(view[:4]) != b"GGUF":
        raise ValueError("This is not a GGUF file.")
    take("<I")
    version: int = take("<I")
    if version not in (2, 3):
        raise ValueError(f"This GGUF file is of version {version}; only 2 and 3 are supported.")
    count: int = take("<Q")
    entries: int = take("<Q")
    if count > MAX_GGUF_TENSORS:
        raise ValueError(f"GGUF tensor count {count} exceeds limit {MAX_GGUF_TENSORS}.")
    if entries > MAX_GGUF_METADATA_ENTRIES:
        raise ValueError(f"GGUF metadata entry count {entries} exceeds limit {MAX_GGUF_METADATA_ENTRIES}.")
    metadata: dict[str, Any] = {"_gguf_version": version}
    for _ in range(entries):
        key = string()
        metadata[key] = value(take("<I"))
    tensors: dict[str, dict[str, Any]] = {}
    for _ in range(count):
        name = string()
        ndim: int = take("<I")
        if ndim == 0 or ndim > MAX_GGUF_DIMS:
            raise ValueError(f"GGUF tensor {name!r} has invalid rank {ndim} (must be 1..{MAX_GGUF_DIMS}).")
        dims: list[int] = []
        for _ in range(ndim):
            dim: int = take("<Q")
            if dim == 0 or dim > MAX_GGUF_DIM:
                raise ValueError(f"GGUF tensor {name!r} has invalid dimension {dim}.")
            dims.append(dim)
        ggml_type: int = take("<I")
        offset: int = take("<Q")
        if offset > MAX_GGUF_OFFSET:
            raise ValueError(f"GGUF tensor {name!r} offset {offset} exceeds limit {MAX_GGUF_OFFSET}.")
        if name in tensors:
            raise ValueError(f"Corrupted GGUF header: duplicate tensor name {name!r}.")
        tensors[name] = {"type": ggml_type, "shape": list(reversed(dims)), "offset": offset}
    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0 or alignment > MAX_GGUF_ALIGNMENT:
        raise ValueError(f"invalid general.alignment: {alignment!r}")
    return metadata, tensors, (at + alignment - 1) // alignment * alignment
