"""T962: Importance matrix (`imatrix`) calibration statistics, llama.cpp parser, and low-bit quantizers.

Provides:
- `ImatrixCollector`: accumulates activation second moments E[x^2] per linear layer.
- `read_imatrix` / `write_imatrix`: reads and writes llama.cpp-compatible `.imatrix` binary files.
- `resolve_importance`: maps layer names across HF / GGUF / pyodide-llm legacy checkpoints with safe
  uniform fallback for missing or shape-mismatched layers.
- `quantize_ternary_imatrix` / `quantize_binary_imatrix`: importance-weighted threshold & scale
  optimization for ternary (PQ2_0) and 1-bit (Q1_0) packed weights.
"""
from __future__ import annotations

import math
import re
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from engine.packing import BINARY_GROUP, TERNARY_GROUP, pack_binary, pack_ternary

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
    values: np.ndarray  # float32 1D sum(x^2) as stored in llama.cpp .imatrix

    @property
    def mean_sq(self) -> np.ndarray:
        """Return E[x^2] = sum(x^2) / max(ncall, 1) as non-negative float32."""
        denom = np.float32(max(int(self.ncall), 1))
        arr = np.asarray(self.values, dtype=np.float32)
        return np.maximum(arr / denom, np.float32(0.0)).astype(np.float32, copy=False)


@dataclass
class ImatrixData:
    """Parsed or collected collection of per-layer importance vectors."""

    entries: dict[str, ImatrixEntry] = field(default_factory=dict)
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
        self._sums: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}

    def observe(self, layer_name: str, activations: np.ndarray) -> None:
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


def _validate_importance_values(name: str, values: np.ndarray) -> None:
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
    if not isinstance(text, str):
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

    def _read_gguf_tensor(tname: str, info: dict[str, Any], *, allow_i32: bool = False) -> np.ndarray:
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
            cnt_arr = _read_gguf_tensor(f"{base}.counts", count_tensors[base], allow_i32=True).reshape(-1)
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
    imatrix: ImatrixData | Mapping[str, np.ndarray] | None,
    tensor_name: str,
    in_features: int,
    *,
    eps: float = 1e-6,
    fallback_weight: float = 1.0,
) -> tuple[np.ndarray, bool]:
    """Resolve a 1D positive float32 importance vector for `tensor_name` of length `in_features`.

    Returns `(weights, matched)` where `matched=False` indicates a safe uniform fallback was used
    (missing imatrix, missing layer, non-finite values, or channel-length mismatch).
    """
    uniform = np.full((in_features,), np.float32(fallback_weight), dtype=np.float32)
    if imatrix is None or in_features <= 0:
        return uniform, False

    raw_vec: np.ndarray | None = None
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


def _broadcast_importance(values: np.ndarray, importance: np.ndarray | None, group_size: int) -> np.ndarray:
    """Broadcast a 1D (K,) or full-shape importance array to match `(n_groups, group_size)`."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be a multiple of {group_size}.")
    if importance is None:
        return np.ones((arr.size // group_size, group_size), dtype=np.float32)
    imp = np.asarray(importance, dtype=np.float32)
    if imp.ndim == 1 and imp.size == arr.shape[-1]:
        imp = np.broadcast_to(imp, arr.shape)
    elif imp.shape != arr.shape:
        raise ValueError(f"importance shape {imp.shape} incompatible with values shape {arr.shape}")
    return np.maximum(imp.reshape(-1, group_size), np.float32(1e-8)).astype(np.float32, copy=False)


# ------------------------------------------------------------------ Ternary & 1-bit imatrix quantizers (T962.2.2)


def quantize_ternary_imatrix(
    values: np.ndarray,
    importance: np.ndarray | None = None,
    *,
    group_size: int = TERNARY_GROUP,
    threshold_factors: Iterable[float] = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 weights into packed ternary (PQ2_0) + float16 scales with imatrix threshold search.

    For each group of `group_size` (default 128) weights, searches deadzone thresholds `tau = factor * scale0`
    and computes the importance-weighted optimal float16 scale:
      alpha* = sum(I_j * w_j * q_j) / sum(I_j * q_j^2)
    minimizing weighted MSE sum(I_j * (w_j - alpha * q_j)^2).
    """
    arr = np.asarray(values, dtype=np.float32)
    groups = arr.reshape(-1, group_size)
    imp = _broadcast_importance(arr, importance, group_size)
    n_groups = groups.shape[0]

    abs_g = np.abs(groups)
    # Initial reference scale: weighted mean absolute value per group
    imp_sum = np.sum(imp, axis=1, keepdims=True)
    ref_scale = np.sum(imp * abs_g, axis=1, keepdims=True) / np.maximum(imp_sum, np.float32(1e-8))

    best_err = np.full((n_groups,), np.inf, dtype=np.float64)
    best_q = np.zeros((n_groups, group_size), dtype=np.int8)
    best_scale = np.zeros((n_groups,), dtype=np.float16)

    for factor in threshold_factors:
        thresh = ref_scale * np.float32(factor)
        q = np.where(abs_g > thresh, np.where(groups >= 0, np.int8(1), np.int8(-1)), np.int8(0)).astype(np.int8)
        qf = q.astype(np.float32)
        num = np.sum(imp * groups * qf, axis=1)
        den = np.sum(imp * (qf * qf), axis=1)
        scale_f32 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        scale_f32 = np.maximum(scale_f32, np.float32(0.0))
        scale_f16 = np.clip(scale_f32, 0.0, 65504.0).astype(np.float16)
        recon = qf * scale_f16.astype(np.float32)[:, None]
        err = np.sum(imp.astype(np.float64) * (groups.astype(np.float64) - recon.astype(np.float64)) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_q[better] = q[better]
            best_scale[better] = scale_f16[better]

    # Alternating Lloyd-Max refinement: for a fixed scale alpha, the exact MSE-optimal deadzone is tau = 0.5 * alpha.
    for _ in range(3):
        thresh = best_scale.astype(np.float32)[:, None] * np.float32(0.5)
        q = np.where(abs_g > thresh, np.where(groups >= 0, np.int8(1), np.int8(-1)), np.int8(0)).astype(np.int8)
        qf = q.astype(np.float32)
        num = np.sum(imp * groups * qf, axis=1)
        den = np.sum(imp * (qf * qf), axis=1)
        scale_f32 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        scale_f32 = np.maximum(scale_f32, np.float32(0.0))
        scale_f16 = np.clip(scale_f32, 0.0, 65504.0).astype(np.float16)
        recon = qf * scale_f16.astype(np.float32)[:, None]
        err = np.sum(imp.astype(np.float64) * (groups.astype(np.float64) - recon.astype(np.float64)) ** 2, axis=1)
        better = err < best_err
        if not np.any(better):
            break
        best_err[better] = err[better]
        best_q[better] = q[better]
        best_scale[better] = scale_f16[better]

    packed = pack_ternary(best_q).reshape(n_groups, group_size // 4)
    return packed, best_scale


def quantize_binary_imatrix(
    values: np.ndarray,
    importance: np.ndarray | None = None,
    *,
    group_size: int = BINARY_GROUP,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 weights into packed 1-bit binary (Q1_0) + float16 scales using imatrix weights.

    Optimal binary signs are s_j = +1 if w_j >= 0 else -1, and the importance-weighted optimal
    group scale minimizing sum(I_j * (w_j - alpha * s_j)^2) is:
      alpha* = sum(I_j * |w_j|) / sum(I_j).
    """
    arr = np.asarray(values, dtype=np.float32)
    groups = arr.reshape(-1, group_size)
    imp = _broadcast_importance(arr, importance, group_size)

    signs = np.where(groups < 0, np.int8(-1), np.int8(1)).astype(np.int8)
    num = np.sum(imp * np.abs(groups), axis=1)
    den = np.sum(imp, axis=1)
    scale_f32 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    scale_f16 = np.clip(scale_f32, 0.0, 65504.0).astype(np.float16)
    packed = pack_binary(signs).reshape(-1, group_size // 8)
    return packed, scale_f16


def weighted_quantization_mse(
    original: np.ndarray,
    reconstructed: np.ndarray,
    importance: np.ndarray | None = None,
) -> float:
    """Compute importance-weighted MSE sum(I_j * (w_j - w_hat_j)^2) / sum(I_j)."""
    orig = np.asarray(original, dtype=np.float64)
    rec = np.asarray(reconstructed, dtype=np.float64)
    diff2 = (orig - rec) ** 2
    if importance is None:
        return float(np.mean(diff2))
    imp = np.asarray(importance, dtype=np.float64)
    if imp.ndim == 1 and orig.ndim >= 2 and imp.size == orig.shape[-1]:
        imp = np.broadcast_to(imp, orig.shape)
    denom = float(np.sum(imp))
    if denom <= 0.0:
        return float(np.mean(diff2))
    return float(np.sum(imp * diff2) / denom)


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


# ------------------------------------------------------------------ Multilingual (JA + Code) calibration (T1131)

_JA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3000-\u303f\uff01-\uff60]")
_CODE_LINE_RE = re.compile(
    r"(?:\b(?:def|class|return|import|from|async|await|const|let|function|interface|struct|fn|impl|pub|match)\b"
    r"|[{}();\[\]]|=>|::|!=|==)"
)

DEFAULT_JA_CODE_CORPUS: tuple[str, ...] = (
    "量子化モデルの品質を保つには、英語だけでなく日本語の自然文と技術文書をバランスよくキャリブレーションに含める必要がある。",
    "東京の電車網は複雑な乗り換え構造を持ち、時刻表の遅延予測には過去の運行履歴と気象データの両方を組み合わせる。",
    "WebAssembly SIMD と WebGPU を組み合わせることで、ブラウザ内でも大規模言語モデルの推論を低遅延で実行できる。",
    "Importance matrix calibration weights each weight channel by its expected squared activation E[x^2] across representative inputs.",
    "Streaming tokenizers must preserve multi-byte UTF-8 boundaries so Japanese characters never split into replacement glyphs.",
    "def quantize_group(w: list[float], imp: list[float]) -> float:\n    num = sum(i * abs(x) for x, i in zip(w, imp))\n    den = sum(imp) or 1.0\n    return num / den",
    "export function clampScore(value: number, lo = 0, hi = 1): number {\n  return Number.isFinite(value) ? Math.min(hi, Math.max(lo, value)) : lo;\n}",
    "pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() }",
)


def classify_calibration_domains(texts: Sequence[str]) -> dict[str, Any]:
    """Measure Japanese / code / Latin prose balance of a calibration corpus."""
    ja_chars = 0
    code_chars = 0
    latin_chars = 0
    non_empty = 0

    for raw in texts:
        text = raw.strip()
        if not text:
            continue
        non_empty += 1
        ja_count = len(_JA_CHAR_RE.findall(text))
        is_code = bool(_CODE_LINE_RE.search(text)) and ja_count < len(text) * 0.25
        if ja_count > 0:
            ja_chars += ja_count
        rem = max(len(text) - ja_count, 0)
        if is_code:
            code_chars += rem
        else:
            latin_chars += rem

    total = ja_chars + code_chars + latin_chars
    if total == 0:
        return {
            "line_count": 0,
            "total_chars": 0,
            "ratios": {"japanese": 0.0, "code": 0.0, "latin_prose": 0.0},
            "warnings": ["empty_corpus"],
        }

    ratios = {
        "japanese": ja_chars / total,
        "code": code_chars / total,
        "latin_prose": latin_chars / total,
    }
    warnings: list[str] = []
    if ratios["japanese"] == 0.0:
        warnings.append("missing_japanese_domain")
    if ratios["code"] == 0.0:
        warnings.append("missing_code_domain")
    for domain, ratio in ratios.items():
        if ratio > 0.85:
            warnings.append(f"domain_imbalance:{domain}")

    return {
        "line_count": non_empty,
        "total_chars": total,
        "ratios": ratios,
        "warnings": warnings,
    }


def merge_imatrix(
    items: Sequence[ImatrixData],
    weights: Sequence[float] | None = None,
    *,
    dataset_name: str = "merged",
) -> ImatrixData:
    """Merge multiple `ImatrixData` tables into a single balanced importance matrix.

    Each layer's merged E[x^2] is the weighted average of constituent `mean_sq` vectors,
    rescaled by the combined `ncall` so `ImatrixEntry.mean_sq` reproduces the target mix.
    """
    if not items:
        raise ValueError("merge_imatrix requires at least one ImatrixData item.")
    if weights is None:
        norm_weights = [1.0 / len(items)] * len(items)
    else:
        if len(weights) != len(items):
            raise ValueError(f"weights length ({len(weights)}) must match items length ({len(items)}).")
        if any(not np.isfinite(w) or w <= 0.0 for w in weights):
            raise ValueError("All merge weights must be finite positive numbers.")
        w_sum = float(sum(weights))
        norm_weights = [float(w) / w_sum for w in weights]

    layer_names: list[str] = []
    seen: set[str] = set()
    for item in items:
        for name in item.entries:
            canon = canonicalize_layer_name(name)
            if canon not in seen:
                seen.add(canon)
                layer_names.append(canon)

    canon_maps = [item.canonical_index() for item in items]
    merged_entries: dict[str, ImatrixEntry] = {}
    max_calls = 0

    for canon in layer_names:
        acc: np.ndarray | None = None
        weight_used = 0.0
        total_ncall = 0
        for cmap, w in zip(canon_maps, norm_weights, strict=True):
            entry = cmap.get(canon)
            if entry is None:
                continue
            vec = entry.mean_sq.astype(np.float64)
            if acc is None:
                acc = vec * w
            else:
                if acc.shape != vec.shape:
                    raise ValueError(
                        f"Channel shape mismatch while merging {canon!r}: {acc.shape} vs {vec.shape}"
                    )
                acc += vec * w
            weight_used += w
            total_ncall += max(int(entry.ncall), 1)

        if acc is None or weight_used <= 0.0:
            continue
        mean_sq = acc / weight_used
        eff_ncall = max(total_ncall, 1)
        max_calls = max(max_calls, eff_ncall)
        merged_entries[canon] = ImatrixEntry(
            name=canon,
            ncall=eff_ncall,
            values=(mean_sq * float(eff_ncall)).astype(np.float32),
        )

    return ImatrixData(entries=merged_entries, last_call=max_calls, dataset_name=dataset_name)


def evaluate_imatrix_shift(
    baseline: ImatrixData,
    target: ImatrixData,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Quantify per-layer channel importance shift between two calibration datasets."""
    base_idx = baseline.canonical_index()
    targ_idx = target.canonical_index()
    shared = sorted({canonicalize_layer_name(k) for k in baseline.entries} & {canonicalize_layer_name(k) for k in target.entries})

    per_layer: list[dict[str, Any]] = []
    cosines: list[float] = []
    l1_shifts: list[float] = []
    overlaps: list[float] = []

    for canon in shared:
        a = base_idx[canon].mean_sq.astype(np.float64)
        b = targ_idx[canon].mean_sq.astype(np.float64)
        if a.shape != b.shape or a.size == 0:
            continue
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        cos = float(np.dot(a, b) / (norm_a * norm_b)) if norm_a > 0.0 and norm_b > 0.0 else 0.0
        pa = a / float(np.sum(a)) if float(np.sum(a)) > 0.0 else np.full_like(a, 1.0 / a.size)
        pb = b / float(np.sum(b)) if float(np.sum(b)) > 0.0 else np.full_like(b, 1.0 / b.size)
        l1 = float(0.5 * np.sum(np.abs(pa - pb)))
        k = min(max(int(top_k), 1), int(a.size))
        top_a = set(np.argsort(a)[-k:].tolist())
        top_b = set(np.argsort(b)[-k:].tolist())
        jaccard = len(top_a & top_b) / len(top_a | top_b)

        cosines.append(cos)
        l1_shifts.append(l1)
        overlaps.append(jaccard)
        per_layer.append(
            {
                "layer": canon,
                "channels": int(a.size),
                "cosine_similarity": cos,
                "tv_distance": l1,
                "top_k_jaccard": jaccard,
            }
        )

    return {
        "shared_layers": len(per_layer),
        "mean_cosine_similarity": float(np.mean(cosines)) if cosines else 0.0,
        "min_cosine_similarity": float(np.min(cosines)) if cosines else 0.0,
        "mean_tv_distance": float(np.mean(l1_shifts)) if l1_shifts else 0.0,
        "mean_top_k_jaccard": float(np.mean(overlaps)) if overlaps else 0.0,
        "layers": per_layer,
    }
