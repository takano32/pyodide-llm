"""T962/T1598: Importance matrix data types, collector, llama.cpp/GGUF/text I/O, and layer name resolution."""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

_HF_LAYER_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.(?:self_attn|attention|mlp|feed_forward)\.([a-z0-9_]+)(?:\.weight)?$"
)
_GGUF_LAYER_RE = re.compile(r"^blk\.(\d+)\.([a-z0-9_]+)(?:\.weight)?$")
_LEGACY_LAYER_RE = re.compile(r"^(wq|wk|wv|wo|w1|w2|w3)\.(\d+)$")

_ROLE_TO_GGUF: dict[str, str] = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
    "wq": "attn_q",
    "wk": "attn_k",
    "wv": "attn_v",
    "wo": "attn_output",
    "w1": "ffn_gate",
    "w2": "ffn_down",
    "w3": "ffn_up",
    "attn_q": "attn_q",
    "attn_k": "attn_k",
    "attn_v": "attn_v",
    "attn_output": "attn_output",
    "ffn_gate": "ffn_gate",
    "ffn_up": "ffn_up",
    "ffn_down": "ffn_down",
}


@dataclass(frozen=True)
class ImatrixEntry:
    """Importance statistics for a single linear layer."""

    name: str
    ncall: int
    values: NDArray[Any]  # float32 1D sum(x^2) as stored in llama.cpp .imatrix

    @property
    def mean_sq(self) -> NDArray[Any]:
        """Return E[x^2] = sum(x^2) / max(ncall, 1) as non-negative float32."""
        denom = np.float32(max(int(self.ncall), 1))
        arr = np.asarray(self.values, dtype=np.float32)
        return np.maximum(arr / denom, np.float32(0.0)).astype(np.float32, copy=False)


def _empty_imatrix_entries() -> dict[str, ImatrixEntry]:
    return {}


@dataclass
class ImatrixData:
    """Parsed or collected collection of per-layer importance vectors."""

    entries: dict[str, ImatrixEntry] = field(default_factory=_empty_imatrix_entries)
    last_call: int = 0
    dataset_name: str = ""

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, name: str) -> ImatrixEntry | None:
        return self.entries.get(name)

    def canonical_index(self) -> dict[str, ImatrixEntry]:
        out: dict[str, ImatrixEntry] = {}
        for name, entry in self.entries.items():
            out[name] = entry
            canon = canonicalize_layer_name(name)
            out.setdefault(canon, entry)
        return out


class ImatrixCollector:
    """Streaming accumulator computing per-channel activation E[x^2] (T962.1.1)."""

    def __init__(self, *, dataset_name: str = "") -> None:
        self.dataset_name = dataset_name
        self._sums: dict[str, NDArray[Any]] = {}
        self._counts: dict[str, int] = {}

    def observe(self, layer_name: str, activations: NDArray[Any]) -> None:
        """Accumulate squared activations over all leading batch/token dimensions."""
        arr = np.asarray(activations, dtype=np.float64)
        if arr.ndim == 0:
            raise ValueError(f"Activations for {layer_name!r} must be at least 1D.")
        if arr.ndim == 1:
            arr = arr[None, :]
        else:
            arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[0] == 0:
            return
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Activations for {layer_name!r} contain non-finite values (NaN/Inf).")
        sq_sum = np.sum(arr * arr, axis=0, dtype=np.float64)
        n_rows = int(arr.shape[0])
        if layer_name not in self._sums:
            self._sums[layer_name] = sq_sum
            self._counts[layer_name] = n_rows
        else:
            if self._sums[layer_name].shape != sq_sum.shape:
                raise ValueError(
                    f"Channel count mismatch for {layer_name!r}: "
                    f"expected {self._sums[layer_name].shape[0]}, got {sq_sum.shape[0]}"
                )
            self._sums[layer_name] += sq_sum
            self._counts[layer_name] += n_rows

    def build(self) -> ImatrixData:
        entries: dict[str, ImatrixEntry] = {}
        max_calls = 0
        for name, sq_sum in self._sums.items():
            ncall = self._counts[name]
            max_calls = max(max_calls, ncall)
            entries[name] = ImatrixEntry(
                name=name,
                ncall=ncall,
                values=sq_sum.astype(np.float32),
            )
        return ImatrixData(entries=entries, last_call=max_calls, dataset_name=self.dataset_name)


# ------------------------------------------------------------------ llama.cpp .imatrix binary I/O (T962.1.2, T1598)

_MAX_IMATRIX_ENTRIES = 1_000_000
_GGML_TYPE_F32 = 0
_GGML_TYPE_I32 = 26


def _validate_importance_values(name: str, values: NDArray[Any]) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Invalid .imatrix values for tensor {name!r}: contains NaN or Inf.")
    if values.size > 0 and float(np.min(values)) < 0.0:
        raise ValueError(f"Invalid .imatrix values for tensor {name!r}: contains negative importance.")


def _looks_like_text_imatrix(raw: bytes) -> bool:
    if not raw or b"\x00" in raw:
        return False
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    for ch in text[:256]:
        if ord(ch) < 32 and ch not in ("\n", "\r", "\t"):
            return False
    return True


def write_imatrix(path: str | Path, data: ImatrixData) -> int:
    """Write an `ImatrixData` table in llama.cpp-compatible binary `.imatrix` format.

    Layout (little-endian):
      int32 n_entries
      repeat n_entries:
        int32 name_len, bytes[name_len] name (UTF-8)
        int32 ncall
        int32 nval
        float32[nval] values  (sum of squared activations)
      int32 m_last_call
      int32 fname_len, bytes[fname_len] dataset_name (UTF-8)
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf.extend(struct.pack("<i", len(data.entries)))
    for name, entry in data.entries.items():
        name_bytes = name.encode("utf-8")
        vals = np.ascontiguousarray(entry.values, dtype="<f4").reshape(-1)
        buf.extend(struct.pack("<i", len(name_bytes)))
        buf.extend(name_bytes)
        buf.extend(struct.pack("<ii", int(entry.ncall), int(vals.size)))
        buf.extend(vals.tobytes())
    ds_bytes = data.dataset_name.encode("utf-8")
    buf.extend(struct.pack("<ii", int(data.last_call), len(ds_bytes)))
    buf.extend(ds_bytes)
    out_path.write_bytes(bytes(buf))
    return len(buf)


def parse_imatrix_text(text: str) -> ImatrixData:
    """T1598: Parse a text-format imatrix payload (`<name>: <v0> <v1> ...` or `<name> <ncall> <v0> <v1> ...`)."""
    if not isinstance(cast(object, text), str):
        raise ValueError(f"Expected text str for imatrix, got {type(text).__name__}.")
    entries: dict[str, ImatrixEntry] = {}
    dataset_name = ""
    last_call = 0

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comment = line[1:].strip()
            if comment.lower().startswith("dataset:"):
                dataset_name = comment.split(":", 1)[1].strip()
            elif comment.lower().startswith("last_call:"):
                raw_lc = comment.split(":", 1)[1].strip()
                try:
                    parsed_lc = int(raw_lc)
                except ValueError as exc:
                    raise ValueError(f"Invalid last_call metadata at line {lineno}: {raw_lc!r}") from exc
                if parsed_lc < 0:
                    raise ValueError(f"Negative last_call metadata at line {lineno}: {parsed_lc}")
                last_call = parsed_lc
            continue

        if ":" in line:
            name_part, values_part = line.split(":", 1)
            name = name_part.strip()
            tokens = [tok for tok in re.split(r"[\s,]+", values_part.strip()) if tok]
            if not name or not tokens:
                raise ValueError(f"Malformed text .imatrix line {lineno}: {raw_line!r}")
            ncall = 1
            val_tokens = tokens
        else:
            tokens = line.split()
            if len(tokens) < 3:
                raise ValueError(f"Malformed text .imatrix line {lineno}: expected `<name> <ncall> <v0> ...`.")
            name = tokens[0]
            try:
                ncall = int(tokens[1])
            except ValueError as exc:
                raise ValueError(f"Invalid ncall at line {lineno} for tensor {name!r}: {tokens[1]!r}") from exc
            if ncall < 0:
                raise ValueError(f"Negative ncall at line {lineno} for tensor {name!r}: {ncall}")
            val_tokens = tokens[2:]

        if name in entries:
            raise ValueError(f"Duplicate tensor entry in text .imatrix at line {lineno}: {name!r}")
        if len(entries) >= _MAX_IMATRIX_ENTRIES:
            raise ValueError(f"Text .imatrix entry count exceeds limit {_MAX_IMATRIX_ENTRIES}.")

        parsed_vals: list[float] = []
        for tok in val_tokens:
            try:
                v = float(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid float token at line {lineno} for tensor {name!r}: {tok!r}") from exc
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Invalid importance value at line {lineno} for tensor {name!r}: {tok!r}")
            parsed_vals.append(v)

        arr = np.asarray(parsed_vals, dtype=np.float32)
        _validate_importance_values(name, arr)
        entries[name] = ImatrixEntry(name=name, ncall=ncall, values=arr)
        last_call = max(last_call, ncall)

    if not entries:
        raise ValueError("Empty text .imatrix: no tensor entries found.")
    return ImatrixData(entries=entries, last_call=last_call, dataset_name=dataset_name)


def read_imatrix_gguf(source: str | Path | bytes | bytearray | memoryview) -> ImatrixData:
    """T1598: Parse a GGUF-format `.imatrix` file (`<name>.in_sum2` + optional `<name>.counts` F32 tensors)."""
    from convert.gguf_header import Incomplete, gguf_read

    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if len(raw) < 4 or not raw.startswith(b"GGUF"):
        raise ValueError("Invalid GGUF .imatrix: missing GGUF magic header.")
    try:
        metadata, tensors, data_base = gguf_read(raw)
    except Incomplete as exc:
        raise ValueError("Truncated GGUF .imatrix header.") from exc

    dataset_name = ""
    raw_ds = metadata.get("imatrix.dataset")
    if isinstance(raw_ds, str):
        dataset_name = raw_ds
    else:
        raw_ds_list = metadata.get("imatrix.datasets")
        if isinstance(raw_ds_list, list) and raw_ds_list and isinstance(raw_ds_list[0], str):
            dataset_name = raw_ds_list[0]

    raw_chunks = metadata.get("imatrix.chunk_count", 0)
    if isinstance(raw_chunks, bool) or not isinstance(raw_chunks, int) or raw_chunks < 0:
        raise ValueError(f"Invalid GGUF imatrix.chunk_count: {raw_chunks!r}")
    last_call = int(raw_chunks)

    sum2_tensors: dict[str, dict[str, Any]] = {}
    count_tensors: dict[str, dict[str, Any]] = {}
    direct_tensors: dict[str, dict[str, Any]] = {}

    for tname, info in tensors.items():
        if tname.endswith(".in_sum2"):
            base = tname[: -len(".in_sum2")]
            if not base:
                raise ValueError(f"Invalid GGUF .imatrix tensor name: {tname!r}")
            sum2_tensors[base] = info
        elif tname.endswith(".counts"):
            base = tname[: -len(".counts")]
            if not base:
                raise ValueError(f"Invalid GGUF .imatrix tensor name: {tname!r}")
            count_tensors[base] = info
        else:
            direct_tensors[tname] = info

    def _read_gguf_tensor(tname: str, info: dict[str, Any], *, allow_i32: bool = False) -> NDArray[Any]:
        ggml_type = info["type"]
        if ggml_type == _GGML_TYPE_F32:
            np_dtype = "<f4"
        elif allow_i32 and ggml_type == _GGML_TYPE_I32:
            np_dtype = "<i4"
        else:
            raise ValueError(f"Unsupported GGUF .imatrix tensor dtype {ggml_type} for {tname!r}.")
        n_elems = math.prod(int(d) for d in info["shape"])
        start = int(data_base) + int(info["offset"])
        nbytes = n_elems * 4
        if start < int(data_base) or start + nbytes > len(raw):
            raise ValueError(f"Truncated GGUF .imatrix tensor payload for {tname!r}.")
        return np.frombuffer(raw, dtype=np_dtype, count=n_elems, offset=start).copy()

    target_map = sum2_tensors if sum2_tensors else direct_tensors
    if not target_map:
        raise ValueError("Invalid GGUF .imatrix: contains no importance tensors.")

    entries: dict[str, ImatrixEntry] = {}
    for base, info in target_map.items():
        vals = _read_gguf_tensor(base, info).astype(np.float32, copy=False).reshape(-1)
        _validate_importance_values(base, vals)
        ncall = max(last_call, 1)
        if base in count_tensors:
            cnt_arr: NDArray[Any] = _read_gguf_tensor(f"{base}.counts", count_tensors[base], allow_i32=True).reshape(-1)
            if cnt_arr.size == 0 or not np.all(np.isfinite(cnt_arr)):
                raise ValueError(f"Invalid GGUF .imatrix counts for {base!r}.")
            cnt_val = float(cnt_arr[0])
            if cnt_val < 0.0:
                raise ValueError(f"Negative GGUF .imatrix count for {base!r}: {cnt_val}")
            ncall = int(round(cnt_val))
        entries[base] = ImatrixEntry(name=base, ncall=ncall, values=vals)
        last_call = max(last_call, ncall)

    return ImatrixData(entries=entries, last_call=last_call, dataset_name=dataset_name)


def read_imatrix(source: str | Path | bytes | bytearray | memoryview) -> ImatrixData:
    """Parse a llama.cpp `.imatrix` file or byte buffer (GGUF, legacy binary, or text format)."""
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = bytes(source)
    if len(raw) == 0:
        raise ValueError("Invalid .imatrix: empty input.")
    if raw.startswith(b"GGUF"):
        return read_imatrix_gguf(raw)
    if _looks_like_text_imatrix(raw):
        return parse_imatrix_text(raw.decode("utf-8"))
    if len(raw) < 4:
        raise ValueError("Invalid .imatrix binary: too short to contain entry count.")

    off = 0
    (n_entries,) = struct.unpack_from("<i", raw, off)
    off += 4
    if n_entries < 0 or n_entries > _MAX_IMATRIX_ENTRIES:
        raise ValueError(f"Invalid .imatrix entry count: {n_entries}")

    entries: dict[str, ImatrixEntry] = {}
    for _ in range(n_entries):
        if off + 4 > len(raw):
            raise ValueError("Truncated .imatrix binary while reading tensor name length.")
        (name_len,) = struct.unpack_from("<i", raw, off)
        off += 4
        if name_len <= 0 or off + name_len > len(raw):
            raise ValueError(f"Invalid .imatrix tensor name length: {name_len}")
        try:
            name = raw[off : off + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in .imatrix tensor name.") from exc
        off += name_len
        if name in entries:
            raise ValueError(f"Duplicate tensor entry in .imatrix binary: {name!r}")

        if off + 8 > len(raw):
            raise ValueError(f"Truncated .imatrix header for tensor {name!r}.")
        ncall, nval = struct.unpack_from("<ii", raw, off)
        off += 8
        if ncall < 0 or nval < 0 or off + nval * 4 > len(raw):
            raise ValueError(f"Invalid .imatrix payload for tensor {name!r} (ncall={ncall}, nval={nval}).")
        values = np.frombuffer(raw, dtype="<f4", count=nval, offset=off).astype(np.float32, copy=True)
        _validate_importance_values(name, values)
        off += nval * 4
        entries[name] = ImatrixEntry(name=name, ncall=int(ncall), values=values)

    last_call = 0
    dataset_name = ""
    if off < len(raw):
        if off + 8 > len(raw):
            raise ValueError("Truncated .imatrix binary footer.")
        last_call, fname_len = struct.unpack_from("<ii", raw, off)
        off += 8
        if last_call < 0 or fname_len < 0 or fname_len > len(raw) - off:
            raise ValueError(f"Invalid .imatrix footer (last_call={last_call}, fname_len={fname_len}).")
        try:
            dataset_name = raw[off : off + fname_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 in .imatrix dataset name.") from exc

    return ImatrixData(entries=entries, last_call=int(last_call), dataset_name=dataset_name)


# ------------------------------------------------------------------ Layer name mapping & fallback (T962.1.3)


def canonicalize_layer_name(name: str) -> str:
    """Normalize HF, GGUF/llama.cpp, and pyodide-llm legacy layer names to canonical GGUF style."""
    clean = name.strip()
    if clean in ("token_embedding_table", "tok_embeddings.weight", "model.embed_tokens.weight", "token_embd.weight"):
        return "token_embd.weight"
    if clean in ("wcls", "lm_head.weight", "output.weight"):
        return "output.weight"

    m = _HF_LAYER_RE.match(clean)
    if m:
        layer_idx, role = m.group(1), m.group(2)
        mapped = _ROLE_TO_GGUF.get(role, role)
        return f"blk.{layer_idx}.{mapped}.weight"

    m = _GGUF_LAYER_RE.match(clean)
    if m:
        layer_idx, role = m.group(1), m.group(2)
        mapped = _ROLE_TO_GGUF.get(role, role)
        return f"blk.{layer_idx}.{mapped}.weight"

    m = _LEGACY_LAYER_RE.match(clean)
    if m:
        role, layer_idx = m.group(1), m.group(2)
        mapped = _ROLE_TO_GGUF.get(role, role)
        return f"blk.{layer_idx}.{mapped}.weight"

    return clean


def resolve_importance(
    imatrix: ImatrixData | Mapping[str, NDArray[Any]] | None,
    tensor_name: str,
    in_features: int,
    *,
    eps: float = 1e-6,
    fallback_weight: float = 1.0,
) -> tuple[NDArray[Any], bool]:
    """Resolve a 1D positive float32 importance vector for `tensor_name` of length `in_features`.

    Returns `(weights, matched)` where `matched=False` indicates a safe uniform fallback was used
    (missing imatrix, missing layer, non-finite values, or channel-length mismatch).
    """
    uniform = np.full((in_features,), np.float32(fallback_weight), dtype=np.float32)
    if imatrix is None or in_features <= 0:
        return uniform, False

    raw_vec: NDArray[Any] | None = None
    if isinstance(imatrix, ImatrixData):
        idx = imatrix.canonical_index()
        entry = idx.get(tensor_name) or idx.get(canonicalize_layer_name(tensor_name))
        if entry is not None:
            raw_vec = entry.mean_sq
    else:
        canon = canonicalize_layer_name(tensor_name)
        if tensor_name in imatrix:
            raw_vec = np.asarray(imatrix[tensor_name], dtype=np.float32)
        else:
            for k, v in imatrix.items():
                if canonicalize_layer_name(k) == canon:
                    raw_vec = np.asarray(v, dtype=np.float32)
                    break

    if raw_vec is None:
        return uniform, False

    vec = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
    if vec.size != in_features:
        return uniform, False
    if not np.all(np.isfinite(vec)):
        return uniform, False
    if float(np.max(vec)) <= 0.0:
        return uniform, False

    # Add a small floor proportional to mean importance so zero-activation channels remain stable
    floor = np.float32(max(eps, float(np.mean(vec)) * 1e-4))
    return np.maximum(vec, floor).astype(np.float32, copy=False), True


def summarize_imatrix(data: ImatrixData) -> dict[str, Any]:
    """Return a compact JSON-serializable summary of an `ImatrixData` object."""
    return {
        "entry_count": len(data.entries),
        "last_call": data.last_call,
        "dataset_name": data.dataset_name,
        "layers": [
            {
                "name": e.name,
                "canonical": canonicalize_layer_name(e.name),
                "ncall": e.ncall,
                "channels": int(e.values.size),
                "mean_e_x2": float(np.mean(e.mean_sq)) if e.values.size else 0.0,
                "max_e_x2": float(np.max(e.mean_sq)) if e.values.size else 0.0,
            }
            for e in data.entries.values()
        ],
    }
