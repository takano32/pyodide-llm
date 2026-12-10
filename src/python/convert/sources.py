# Where the weights come from: a safetensors file, the shards of one model, arrays in memory. Each gives the same
# header and read(offset, length).
import json
import math
import struct

from convert.readers import source_of

ROTATED = "rotated"  # the key of a header's __metadata__ that says a rotated basis (T237)


def header_rotated(header):
    """T237: the rotated basis a safetensors-like header says its matrices are in (FORM's "rotated": the block and
    the signs of every width, llm.rotated_form), None where it says none. gguf_model() writes it there from
    a GGUF's prism.hadamard.* (gguf_rotated); a file's own __metadata__ holds texts, so it is JSON's text."""
    said = (header.get("__metadata__") or {}).get(ROTATED)
    if said is None:
        return None
    try:
        rotated = json.loads(said)
        return {"block": int(rotated["block"]), "signs": {str(int(width)): str(bits) for width, bits in rotated["signs"].items()}}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError("This file's rotated basis is not said in a way the converter reads.") from None


class Safetensors:
    """The tensors of a .safetensors file behind read(offset, length): a local file, a File of the browser, a URL."""

    def __init__(self, read):
        self.read = read
        (header_size,) = struct.unpack("<Q", bytes(read(0, 8)))
        if not 2 <= header_size <= 100_000_000:
            raise ValueError("This is not a safetensors file.")
        try:
            header = json.loads(bytes(read(8, header_size)))
            self.tensors = {name: info for name, info in header.items() if name != "__metadata__"}
        except ValueError:
            raise ValueError("This is not a safetensors file.") from None
        self.rotated = header_rotated(header)
        self.base = 8 + header_size

    def __contains__(self, name):
        return name in self.tensors

    def shape(self, name):
        return tuple(self.tensors[name]["shape"])

    def rows(self, name, start, stop):
        """Rows start..stop of a tensor (all of a vector), as its type's reader in SOURCES reads them."""
        info = self.tensors[name]
        stored = source_of(name, info["dtype"])
        shape = self.shape(name)
        row = math.prod(shape[1:])
        begin = self.base + info["data_offsets"][0] + stored.bytes(start * row)
        return stored.read(self.read(begin, stored.bytes((stop - start) * row))).reshape(stop - start, *shape[1:])


class Shards:
    """The tensors of a model split over several .safetensors files (model-00001-of-00002.safetensors, ...), as one
    source: the build's way in (convert_hf.py). Each shard is a Safetensors; a name is looked up in whichever has it."""

    def __init__(self, shards):
        self.owner = {}
        for shard in shards:
            for name in shard.tensors:
                if name in self.owner:
                    raise ValueError(f"{name} is in two shards of this model.")
                self.owner[name] = shard
        self.tensors = {name: shard.tensors[name] for name, shard in self.owner.items()}

    def __contains__(self, name):
        return name in self.owner

    def shape(self, name):
        return self.owner[name].shape(name)

    def rows(self, name, start, stop):
        return self.owner[name].rows(name, start, stop)


def joined_shards(headers):
    """The way in for a model split over several files (T105, from conduct's shards()): the JSON headers of the
    shards (text, or its bytes: Python's values, T640.10), in the order their data will be fed, as the header of one
    file made of their tensor data one after another (base 0). Returns that header (text) and, for every shard, how
    many bytes of data it has: feed each shard from its own base (8 + the length of its header) for that many bytes,
    and Stream sees one file. Nothing of Stream changes."""
    joined, at, lengths = {}, 0, []
    for text in headers:
        try:
            header = json.loads(bytes(text).decode() if not isinstance(text, str) else text)
        except ValueError:
            raise ValueError("A shard of this model is not a safetensors file.") from None
        tensors = {name: info for name, info in header.items() if name != "__metadata__"}
        length = max((info["data_offsets"][1] for info in tensors.values()), default=0)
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

    def __init__(self, tensors):
        self.tensors = tensors

    def __contains__(self, name):
        return name in self.tensors

    def shape(self, name):
        return tuple(self.tensors[name].shape)

    def rows(self, name, start, stop):
        return self.tensors[name][start:stop]


class BlobStreamSource:
    """T948.1.2: Local File/Blob streaming source exposing read(offset, length) and chunk iteration.

    Accepts raw bytes/bytearray/memoryview, a file-like object with seek/read, or a browser File/Blob
    proxy exposing `.size` and `.slice(start, end)` / `.read(offset, length)`.
    """

    def __init__(self, source, name: str = "", *, chunk_size: int = 1024 * 1024):
        self._source = source
        self.name = name
        self.chunk_size = max(1, int(chunk_size))
        if isinstance(source, (bytes, bytearray, memoryview)):
            self._size = len(source)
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
        if isinstance(self._source, (bytes, bytearray, memoryview)):
            return bytes(self._source[start:end])
        if hasattr(self._source, "slice"):
            sliced = self._source.slice(start, end)
            if hasattr(sliced, "to_bytes"):
                return bytes(sliced.to_bytes())
            if hasattr(sliced, "read"):
                return bytes(sliced.read())
            return bytes(sliced)
        self._source.seek(start)
        return bytes(self._source.read(end - start))

    def iter_chunks(self, chunk_size: int | None = None):
        step = max(1, int(chunk_size or self.chunk_size))
        offset = 0
        while offset < self._size:
            data = self.read(offset, step)
            if not data:
                break
            yield offset, data
            offset += len(data)


class LocalFolderSource:
    """T948.1.2: Classifies a local .gguf file or HF model folder into a streamable conversion source."""

    def __init__(self, files_by_name: dict[str, BlobStreamSource]):
        self.files = dict(files_by_name)
        names = sorted(self.files.keys())
        gguf_files = [n for n in names if n.lower().endswith(".gguf")]
        st_files = [n for n in names if n.lower().endswith(".safetensors")]

        if gguf_files:
            self.mode = "gguf"
            self.primary_files = [gguf_files[0]]
            self.config_file = None
            self.tokenizer_file = None
        elif st_files:
            self.mode = "hf_safetensors"
            self.primary_files = st_files
            self.config_file = next((n for n in names if n.endswith("config.json")), None)
            self.tokenizer_file = next((n for n in names if n.endswith("tokenizer.json")), None)
            if self.config_file is None:
                raise ValueError("HF model folder is missing config.json")
        else:
            raise ValueError("No .gguf or .safetensors model files found in local selection")

    @property
    def total_bytes(self) -> int:
        return sum(self.files[name].size for name in self.primary_files)

    def open_safetensors(self):
        if self.mode != "hf_safetensors":
            raise ValueError("open_safetensors() is only valid for HF safetensors folders")
        if len(self.primary_files) == 1:
            return Safetensors(self.files[self.primary_files[0]].read)
        return Shards([Safetensors(self.files[name].read) for name in self.primary_files])
