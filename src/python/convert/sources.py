# Where the weights come from: a safetensors file, the shards of one model, arrays in memory. Each gives the same
# header and read(offset, length).
import json
import math
import re
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, cast

from numpy.typing import NDArray

from convert.readers import MAX_SAFETENSORS_HEADER_BYTES, check_safetensors_header_size, source_of

ROTATED = "rotated"  # the key of a header's __metadata__ that says a rotated basis (T237)


def header_rotated(header: Mapping[str, Any]) -> dict[str, Any] | None:
    """T237: the rotated basis a safetensors-like header says its matrices are in (FORM's "rotated": the block and
    the signs of every width, llm.rotated_form), None where it says none. gguf_model() writes it there from
    a GGUF's prism.hadamard.* (gguf_rotated); a file's own __metadata__ holds texts, so it is JSON's text."""
    meta: dict[str, Any] = header.get("__metadata__") or {}
    said: Any = meta.get(ROTATED)
    if said is None:
        return None
    try:
        rotated = json.loads(said)
        return {"block": int(rotated["block"]), "signs": {str(int(width)): str(bits) for width, bits in rotated["signs"].items()}}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError("This file's rotated basis is not said in a way the converter reads.") from None


class Safetensors:
    """The tensors of a .safetensors file behind read(offset, length): a local file, a File of the browser, a URL."""

    read: Callable[[int, int], Any]
    tensors: dict[str, dict[str, Any]]
    rotated: dict[str, Any] | None
    base: int

    def __init__(
        self,
        read: Callable[[int, int], Any],
        *,
        max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
        file_size: int | None = None,
    ) -> None:
        self.read = read
        raw_len = bytes(read(0, 8))
        if len(raw_len) < 8:
            raise ValueError("This is not a safetensors file.")
        (header_size,) = struct.unpack("<Q", raw_len)
        try:
            check_safetensors_header_size(header_size, file_size=file_size, max_bytes=max_header_bytes)
        except ValueError as err:
            raise ValueError(f"This is not a safetensors file. ({err})") from None
        raw_header = bytes(read(8, header_size))
        if len(raw_header) < header_size:
            raise ValueError("This is not a safetensors file. (truncated header)")
        try:
            header = json.loads(raw_header)
            if not isinstance(header, dict):
                raise ValueError("header is not a JSON object")
            header_dict = cast(dict[str, Any], header)
            self.tensors = {name: info for name, info in header_dict.items() if name != "__metadata__"}
        except ValueError:
            raise ValueError("This is not a safetensors file.") from None
        self.rotated = header_rotated(header_dict)
        self.base = 8 + int(header_size)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.tensors[name]["shape"])

    def rows(self, name: str, start: int, stop: int) -> NDArray[Any]:
        """Rows start..stop of a tensor (all of a vector), as its type's reader in SOURCES reads them."""
        info = self.tensors[name]
        stored = source_of(name, info["dtype"])
        shape = self.shape(name)
        row = math.prod(shape[1:])
        begin = self.base + int(info["data_offsets"][0]) + stored.bytes(start * row)
        return stored.read(self.read(begin, stored.bytes((stop - start) * row))).reshape(stop - start, *shape[1:])


class Shards:
    """The tensors of a model split over several .safetensors files (model-00001-of-00002.safetensors, ...), as one
    source: the build's way in (convert_hf.py). Each shard is a Safetensors; a name is looked up in whichever has it."""

    owner: dict[str, Safetensors]
    tensors: dict[str, dict[str, Any]]

    def __init__(self, shards: Iterable[Safetensors]) -> None:
        self.owner = {}
        for shard in shards:
            for name in shard.tensors:
                if name in self.owner:
                    raise ValueError(f"{name} is in two shards of this model.")
                self.owner[name] = shard
        self.tensors = {name: shard.tensors[name] for name, shard in self.owner.items()}

    def __contains__(self, name: str) -> bool:
        return name in self.owner

    def shape(self, name: str) -> tuple[int, ...]:
        return self.owner[name].shape(name)

    def rows(self, name: str, start: int, stop: int) -> NDArray[Any]:
        return self.owner[name].rows(name, start, stop)


def joined_shards(headers: Iterable[str | bytes | bytearray | memoryview]) -> tuple[str, list[int]]:
    """The way in for a model split over several files (T105, from conduct's shards()): the JSON headers of the
    shards (text, or its bytes: Python's values, T640.10), in the order their data will be fed, as the header of one
    file made of their tensor data one after another (base 0). Returns that header (text) and, for every shard, how
    many bytes of data it has: feed each shard from its own base (8 + the length of its header) for that many bytes,
    and Stream sees one file. Nothing of Stream changes."""
    joined: dict[str, dict[str, Any]] = {}
    at = 0
    lengths: list[int] = []
    for text in headers:
        try:
            header = json.loads(bytes(text).decode() if not isinstance(text, str) else text)
        except ValueError:
            raise ValueError("A shard of this model is not a safetensors file.") from None
        tensors: dict[str, dict[str, Any]] = {name: info for name, info in header.items() if name != "__metadata__"}
        length = max((int(info["data_offsets"][1]) for info in tensors.values()), default=0)
        for name, info in tensors.items():
            if name in joined:
                raise ValueError(f"{name} is in two shards of this model.")
            begin, end = info["data_offsets"]
            joined[name] = {**info, "data_offsets": [at + begin, at + end]}
        lengths.append(length)
        at += length
    return json.dumps(joined), lengths


class Arrays:
    """The same interface for tensors that are in memory already (a PyTorch checkpoint, a test)."""

    def __init__(self, tensors: dict[str, NDArray[Any]]) -> None:
        self.tensors = tensors

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.tensors[name].shape)

    def rows(self, name: str, start: int, stop: int) -> NDArray[Any]:
        return self.tensors[name][start:stop]


class BlobStreamSource:
    """T948.1.2: Local File/Blob streaming source exposing read(offset, length) and chunk iteration.

    Accepts raw bytes/bytearray/memoryview, a file-like object with seek/read, or a browser File/Blob
    proxy exposing `.size` and `.slice(start, end)` / `.read(offset, length)`.
    """

    def __init__(self, source: Any, name: str = "", *, chunk_size: int = 1024 * 1024) -> None:
        self._source = source
        self.name = name
        self.chunk_size = max(1, int(chunk_size))
        if isinstance(source, (bytes, bytearray, memoryview)):
            self._size = len(cast(bytes | bytearray | memoryview, source))
        elif hasattr(source, "size"):
            self._size = int(source.size)
        elif hasattr(source, "seek") and hasattr(source, "tell"):
            pos = source.tell()
            source.seek(0, 2)
            self._size = int(source.tell())
            source.seek(pos)
        else:
            raise TypeError("Unsupported local blob/stream source")

    @property
    def size(self) -> int:
        return self._size

    def read(self, offset: int, length: int) -> bytes:
        start = max(0, int(offset))
        end = min(self._size, start + max(0, int(length)))
        if start >= end:
            return b""
        src_bytes: Any = self._source
        if isinstance(self._source, (bytes, bytearray, memoryview)):
            return bytes(src_bytes[start:end])
        if hasattr(self._source, "slice"):
            sliced = self._source.slice(start, end)
            if hasattr(sliced, "to_bytes"):
                return bytes(sliced.to_bytes())
            if hasattr(sliced, "read"):
                return bytes(sliced.read())
            return bytes(sliced)
        self._source.seek(start)
        return bytes(self._source.read(end - start))

    def iter_chunks(self, chunk_size: int | None = None) -> Iterator[tuple[int, bytes]]:
        step = max(1, int(chunk_size or self.chunk_size))
        offset = 0
        while offset < self._size:
            data = self.read(offset, step)
            if not data:
                break
            yield offset, data
            offset += len(data)


_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.safetensors$")


def validate_local_shards(
    st_files: list[str],
    index_bytes: bytes | bytearray | None = None,
) -> tuple[list[str], dict[str, str] | None]:
    """T1139: Validate sharded .safetensors completeness and optional model.safetensors.index.json consistency."""
    by_basename: dict[str, str] = {}
    for path in st_files:
        base = path.rsplit("/", 1)[-1]
        by_basename[base] = path

    weight_map: dict[str, str] | None = None
    if index_bytes is not None:
        try:
            parsed = json.loads(bytes(index_bytes).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid model.safetensors.index.json: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Invalid model.safetensors.index.json: missing non-empty weight_map object")
        parsed_dict = cast(dict[str, Any], parsed)
        if not isinstance(parsed_dict.get("weight_map"), dict) or not parsed_dict["weight_map"]:
            raise ValueError("Invalid model.safetensors.index.json: missing non-empty weight_map object")
        wm = cast(dict[Any, Any], parsed_dict["weight_map"])
        if not all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in wm.items()):
            raise ValueError("Invalid model.safetensors.index.json: weight_map entries must be non-empty strings")
        weight_map = {str(k): str(v).rsplit("/", 1)[-1] for k, v in wm.items()}
        referenced = sorted(set(weight_map.values()))
        missing = [shard for shard in referenced if shard not in by_basename]
        if missing:
            raise ValueError(
                f"Missing safetensors shard(s) referenced by model.safetensors.index.json: {', '.join(missing)}"
            )
        ordered = [by_basename[shard] for shard in referenced]
        return ordered, weight_map

    # No index.json: still detect missing shards from *-00001-of-0000N.safetensors naming
    groups: dict[tuple[str, int], set[int]] = {}
    for base in by_basename:
        m = _SHARD_RE.match(base)
        if m:
            prefix, idx_s, total_s = m.group(1), int(m.group(2)), int(m.group(3))
            if total_s <= 0 or idx_s <= 0 or idx_s > total_s:
                raise ValueError(f"Invalid safetensors shard numbering in {base!r}")
            groups.setdefault((prefix, total_s), set()).add(idx_s)
    for (prefix, total_s), present in groups.items():
        missing_nums = [i for i in range(1, total_s + 1) if i not in present]
        if missing_nums:
            missing_names = [f"{prefix}-{i:05d}-of-{total_s:05d}.safetensors" for i in missing_nums]
            raise ValueError(f"Missing safetensors shard(s) in local folder: {', '.join(missing_names)}")

    return sorted(st_files), None


class LocalFolderSource:
    """T948.1.2 / T1139: Classifies a local .gguf file or HF model folder into a streamable conversion source."""

    def __init__(self, files_by_name: dict[str, BlobStreamSource]) -> None:
        self.files = dict(files_by_name)
        names = sorted(self.files.keys())
        gguf_files = [n for n in names if n.lower().endswith(".gguf")]
        st_files = [n for n in names if n.lower().endswith(".safetensors")]
        self.index_file: str | None = None
        self.weight_map: dict[str, str] | None = None

        if gguf_files:
            self.mode = "gguf"
            self.primary_files = [gguf_files[0]]
            self.config_file: str | None = None
            self.tokenizer_file: str | None = None
        elif st_files:
            self.mode = "hf_safetensors"
            self.config_file = next((n for n in names if n.endswith("config.json")), None)
            self.tokenizer_file = next((n for n in names if n.endswith("tokenizer.json")), None)
            self.index_file = next((n for n in names if n.endswith(".safetensors.index.json")), None)
            if self.config_file is None:
                raise ValueError("HF model folder is missing config.json")
            index_bytes = self.files[self.index_file].read(0, self.files[self.index_file].size) if self.index_file else None
            self.primary_files, self.weight_map = validate_local_shards(st_files, index_bytes)
        else:
            raise ValueError("No .gguf or .safetensors model files found in local selection")

    @property
    def total_bytes(self) -> int:
        return sum(self.files[name].size for name in self.primary_files)

    def open_safetensors(self) -> Safetensors | Shards:
        if self.mode != "hf_safetensors":
            raise ValueError("open_safetensors() is only valid for HF safetensors folders")
        if len(self.primary_files) == 1:
            st = Safetensors(self.files[self.primary_files[0]].read)
            if self.weight_map is not None:
                missing_tensors = sorted(k for k in self.weight_map if k not in st.tensors)
                if missing_tensors:
                    raise ValueError(
                        f"model.safetensors.index.json references tensor(s) absent from shard: {', '.join(missing_tensors[:5])}"
                    )
            return st
        shard_objs = {name.rsplit("/", 1)[-1]: Safetensors(self.files[name].read) for name in self.primary_files}
        if self.weight_map is not None:
            for tensor_name, shard_base in self.weight_map.items():
                st_obj = shard_objs.get(shard_base)
                if st_obj is None or tensor_name not in st_obj.tensors:
                    raise ValueError(
                        f"model.safetensors.index.json mismatch: tensor {tensor_name!r} not found in shard {shard_base!r}"
                    )
        return Shards([shard_objs[name.rsplit("/", 1)[-1]] for name in self.primary_files])
