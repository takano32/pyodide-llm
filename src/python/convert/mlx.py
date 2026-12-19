"""T317, T1541, T3111: MLX 4-bit/8-bit affine weight reader and HF tensor adapter.

Supports Apple MLX quantized safetensors checkpoints (e.g. mlx-community/clef-flash-4bit):
- Packed uint32 weights with LSB-first nibbles: q[i] = (word >> (bits * i)) & ((1 << bits) - 1)
- Per-group affine dequantization: w = q * scale + bias (scales/biases in bf16, f16, or f32)
- Tensor name normalization (stripping leading `language_model.` prefix) and conv1d axis transpose
  from MLX `[C, K, 1]` to Hugging Face `[C, 1, K]`.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024
_SUPPORTED_MLX_BITS: frozenset[int] = frozenset({2, 4, 8})
_DTYPE_ITEMSIZE: Mapping[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
}


def _parse_strict_int(value: object, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field}: boolean value is not a valid integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field}: empty string is not a valid integer")
        try:
            return int(stripped, 10)
        except ValueError as exc:
            raise ValueError(f"{field}: invalid integer {value!r}") from exc
    raise ValueError(f"{field}: expected integer, got {type(value).__name__}")


def _validate_quant_params(bits: object, group_size: object, *, require_packing_multiple: bool) -> tuple[int, int]:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _SUPPORTED_MLX_BITS:
        raise ValueError(f"Unsupported MLX bit width: {bits!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size!r}")
    per_word = 32 // bits
    if require_packing_multiple and group_size % per_word != 0:
        raise ValueError(f"group_size ({group_size}) must be a multiple of {per_word} for {bits}-bit packing")
    return bits, group_size


def _as_finite_f32_array(value: object, *, name: str) -> NDArray[Any]:
    if value is None:
        raise ValueError(f"{name} must not be None")
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        raise ValueError(f"{name} must have a real numeric dtype, got {raw.dtype}")
    arr = raw.astype(np.float32, copy=False)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _read_safetensors_array(raw: memoryview, info: Mapping[str, Any]) -> NDArray[Any]:
    if not isinstance(cast(object, info), Mapping):
        raise ValueError(f"Invalid MLX safetensors tensor entry: expected mapping, got {type(info).__name__}")
    for required_key in ("data_offsets", "dtype", "shape"):
        if required_key not in info:
            raise ValueError(f"Missing required MLX safetensors field: {required_key!r}")

    offsets = info["data_offsets"]
    if not isinstance(offsets, Sequence) or isinstance(offsets, (str, bytes, bytearray)):
        raise ValueError(f"Invalid MLX safetensors data_offsets: {offsets!r}")
    offsets_seq = cast(Sequence[Any], offsets)
    if len(offsets_seq) != 2:
        raise ValueError(f"Invalid MLX safetensors data_offsets: {offsets!r}")
    start_raw, end_raw = offsets_seq[0], offsets_seq[1]
    if isinstance(start_raw, bool) or not isinstance(start_raw, int) or isinstance(end_raw, bool) or not isinstance(end_raw, int):
        raise ValueError(f"Invalid MLX safetensors data_offsets types: {offsets!r}")
    if start_raw < 0 or end_raw < start_raw or end_raw > len(raw):
        raise ValueError(f"Out-of-bounds MLX safetensors data_offsets [{start_raw}, {end_raw}] for buffer of {len(raw)} bytes")

    dtype = info["dtype"]
    if not isinstance(dtype, str) or dtype not in _DTYPE_ITEMSIZE:
        raise ValueError(f"Unsupported MLX safetensors dtype: {dtype!r}")

    shape_raw = info["shape"]
    if not isinstance(shape_raw, Sequence) or isinstance(shape_raw, (str, bytes, bytearray)):
        raise ValueError(f"Invalid MLX safetensors shape: {shape_raw!r}")
    dims: list[int] = []
    for dim in cast(Sequence[Any], shape_raw):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"Invalid MLX safetensors shape dimension: {dim!r}")
        dims.append(dim)
    shape = tuple(dims)

    expected_bytes = math.prod(shape) * _DTYPE_ITEMSIZE[dtype]
    chunk = raw[start_raw:end_raw]
    if len(chunk) != expected_bytes:
        raise ValueError(
            f"MLX safetensors byte length mismatch for dtype={dtype} shape={shape}: expected {expected_bytes}, got {len(chunk)}"
        )

    if dtype == "F32":
        return np.frombuffer(chunk, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(chunk, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(chunk, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "U32":
        return np.frombuffer(chunk, dtype=np.uint32).reshape(shape).copy()
    return np.frombuffer(chunk, dtype=np.int32).view(np.uint32).reshape(shape).copy()


def dequantize_mlx_affine(
    weight_u32: NDArray[Any],
    scales: NDArray[Any],
    biases: NDArray[Any],
    *,
    group_size: int = 64,
    bits: int = 4,
) -> NDArray[Any]:
    """Dequantize MLX packed uint32 affine weights to float32: w = q * scale + bias."""
    bits, group_size = _validate_quant_params(bits, group_size, require_packing_multiple=False)
    per_word = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    if cast(object, weight_u32) is None:
        raise ValueError("weight_u32 must not be None")
    raw_w = np.asarray(weight_u32)
    if not np.issubdtype(raw_w.dtype, np.integer):
        raise ValueError(f"weight_u32 must have an integer dtype, got {raw_w.dtype}")
    w = raw_w.astype(np.uint32, copy=False)
    if w.ndim < 1:
        raise ValueError("weight_u32 must have at least 1 dimension")
    if w.size == 0 or w.shape[-1] == 0:
        raise ValueError("Cannot MLX-dequantize an empty tensor")
    s = _as_finite_f32_array(scales, name="scales")
    b = _as_finite_f32_array(biases, name="biases")

    shifts = np.arange(per_word, dtype=np.uint32) * np.uint32(bits)
    # Unpack LSB-first along last dimension: (..., packed_cols, per_word) -> (..., cols)
    unpacked = ((w[..., None] >> shifts) & mask).astype(np.float32)
    out_shape = (*w.shape[:-1], w.shape[-1] * per_word)
    flat = unpacked.reshape(out_shape)
    cols = out_shape[-1]
    if cols % group_size != 0:
        raise ValueError(f"Columns ({cols}) must be a multiple of group_size ({group_size})")
    expected_sb_shape = (*w.shape[:-1], cols // group_size)
    if s.shape != expected_sb_shape:
        raise ValueError(f"scales shape {s.shape} does not match expected {expected_sb_shape} for group_size={group_size}")
    if b.shape != expected_sb_shape:
        raise ValueError(f"biases shape {b.shape} does not match expected {expected_sb_shape} for group_size={group_size}")
    grouped = flat.reshape(*w.shape[:-1], cols // group_size, group_size)
    with np.errstate(over="ignore", invalid="ignore"):
        out = (grouped * s[..., None] + b[..., None]).reshape(out_shape).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("MLX dequantized weights contain non-finite values (NaN/Inf)")
    return out


def quantize_mlx_affine(
    mat: NDArray[Any],
    *,
    group_size: int = 64,
    bits: int = 4,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Quantize a float32 tensor into MLX affine (weight_u32, scales_f32, biases_f32) format."""
    bits, group_size = _validate_quant_params(bits, group_size, require_packing_multiple=True)
    per_word = 32 // bits
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError("mat must have at least 1 dimension")
    if arr.size == 0 or arr.shape[-1] == 0:
        raise ValueError("Cannot MLX-quantize an empty tensor")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot MLX-quantize non-finite weights (NaN/Inf)")
    cols = arr.shape[-1]
    if cols % group_size != 0:
        raise ValueError(f"Columns ({cols}) must be a multiple of group_size ({group_size})")
    qmax = float((1 << bits) - 1)
    grouped = arr.reshape(*arr.shape[:-1], cols // group_size, group_size)
    mins = grouped.min(axis=-1)
    maxs = grouped.max(axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        spans = maxs - mins
        raw_scales = (spans / np.float32(qmax)).astype(np.float32)
    if not np.all(np.isfinite(spans)) or not np.all(np.isfinite(raw_scales)):
        raise ValueError("Cannot MLX-quantize weights: non-finite scale range overflow")
    scales = np.where(raw_scales > 0, raw_scales, np.float32(1.0))
    biases = mins.astype(np.float32)
    rounded: NDArray[np.float32] = np.asarray(np.round((grouped - biases[..., None]) / scales[..., None]), dtype=np.float32)
    q: NDArray[np.uint32] = np.clip(rounded, 0.0, qmax).astype(np.uint32)
    q = q.reshape(*arr.shape[:-1], cols // per_word, per_word)
    shifts = np.arange(per_word, dtype=np.uint32) * np.uint32(bits)
    packed = np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)
    return packed, scales, biases


def mlx_to_hf_name(name: str) -> str:
    """Normalize MLX language-model tensor names to standard Hugging Face names."""
    if not isinstance(cast(object, name), str):
        raise TypeError(f"mlx_to_hf_name: expected str, got {type(name).__name__}")
    if name.startswith("language_model."):
        return name[len("language_model.") :]
    return name


def normalize_mlx_tensor(hf_name: str, arr: NDArray[Any]) -> NDArray[Any]:
    """Adjust MLX-specific tensor layouts (such as conv1d [C, K, 1] -> HF [C, 1, K])."""
    if not isinstance(cast(object, hf_name), str):
        raise TypeError(f"normalize_mlx_tensor: expected str hf_name, got {type(hf_name).__name__}")
    if not isinstance(cast(object, arr), np.ndarray):
        raise TypeError(f"normalize_mlx_tensor: expected numpy.ndarray, got {type(arr).__name__}")
    if hf_name.endswith("conv1d.weight") and arr.ndim == 3 and arr.shape[2] == 1 and arr.shape[1] > 1:
        return np.ascontiguousarray(arr.transpose(0, 2, 1))
    return arr


class MlxSafetensorsReader:
    """Reads an MLX quantized safetensors payload and exposes dequantized HF-named float32 tensors."""

    def __init__(self, raw: bytes | bytearray | memoryview, *, group_size: int = 64, bits: int = 4) -> None:
        self.bits, self.group_size = _validate_quant_params(bits, group_size, require_packing_multiple=True)
        if not isinstance(cast(object, raw), (bytes, bytearray, memoryview)):
            raise TypeError(f"MlxSafetensorsReader: expected bytes-like buffer, got {type(raw).__name__}")
        view = memoryview(raw)
        if len(view) < 8:
            raise ValueError("Truncated MLX safetensors buffer: fewer than 8 header length bytes")
        header_len: int = struct.unpack("<Q", view[:8])[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > len(view):
            raise ValueError(f"Invalid MLX safetensors header length {header_len} for buffer of {len(view)} bytes")
        try:
            parsed = json.loads(bytes(view[8 : 8 + header_len]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid MLX safetensors JSON header: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid MLX safetensors header: expected JSON object, got {type(parsed).__name__}")
        self.header: dict[str, Any] = parsed
        self.data: memoryview = view[8 + header_len :]
        self._by_hf: dict[str, str] = {}
        self._quantized: set[str] = set()
        for key, entry in self.header.items():
            if not isinstance(cast(object, key), str):
                raise ValueError(f"Invalid MLX safetensors header key: {key!r}")
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid MLX safetensors entry for {key!r}: expected object, got {type(entry).__name__}")
            if key.endswith((".scales", ".biases")):
                continue
            hf_key = mlx_to_hf_name(key)
            self._by_hf[hf_key] = key
            if key.endswith(".weight"):
                prefix = key[: -len(".weight")]
                if f"{prefix}.scales" in self.header and f"{prefix}.biases" in self.header:
                    self._quantized.add(hf_key)

    def keys(self) -> list[str]:
        return list(self._by_hf.keys())

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_hf)

    def __contains__(self, hf_name: object) -> bool:
        return isinstance(hf_name, str) and hf_name in self._by_hf

    def read(self, hf_name: str) -> NDArray[Any]:
        mlx_key = self._by_hf[hf_name]
        if hf_name in self._quantized:
            prefix = mlx_key[: -len(".weight")]
            w = _read_safetensors_array(self.data, self.header[mlx_key])
            s = _read_safetensors_array(self.data, self.header[f"{prefix}.scales"])
            b = _read_safetensors_array(self.data, self.header[f"{prefix}.biases"])
            arr = dequantize_mlx_affine(w, s, b, group_size=self.group_size, bits=self.bits)
        else:
            arr = _read_safetensors_array(self.data, self.header[mlx_key])
        return normalize_mlx_tensor(hf_name, arr)


def resolve_mlx_quant_params(config: Mapping[str, Any] | None) -> tuple[int, int]:
    """Extract validated `(bits, group_size)` from MLX `config.json` (`quantization` or `quantization_config`)."""
    if config is not None and not isinstance(cast(object, config), Mapping):
        raise TypeError(f"resolve_mlx_quant_params: expected mapping or None, got {type(config).__name__}")
    q: Mapping[str, Any] = {}
    if isinstance(config, Mapping):
        raw_q = config.get("quantization")
        raw_qc = config.get("quantization_config")
        if isinstance(raw_q, Mapping):
            q = cast(Mapping[str, Any], raw_q)
        elif isinstance(raw_qc, Mapping):
            q = cast(Mapping[str, Any], raw_qc)
    bits_raw = q.get("bits", 4)
    group_raw = q.get("group_size", 64)
    bits = _parse_strict_int(bits_raw, field="bits")
    group_size = _parse_strict_int(group_raw, field="group_size")
    if bits not in _SUPPORTED_MLX_BITS:
        raise ValueError(f"Unsupported MLX bit width in config: {bits}")
    if group_size <= 0 or group_size % (32 // bits) != 0:
        raise ValueError(f"Invalid MLX group_size in config: {group_size} for bits={bits}")
    return bits, group_size


def is_mlx_quantized(config: Mapping[str, Any] | None, header: Mapping[str, Any] | None) -> bool:
    """T698/T1133: detect MLX affine quantized safetensors checkpoints from config.json and header keys."""
    if not isinstance(header, Mapping):
        return False
    has_pairs = any(
        isinstance(cast(object, k), str) and k.endswith(".weight") and f"{k[:-7]}.scales" in header and f"{k[:-7]}.biases" in header
        for k in header
        if k != "__metadata__"
    )
    if not has_pairs:
        return False
    if isinstance(config, Mapping):
        raw_q = config.get("quantization")
        q: Any = cast(Any, raw_q) if isinstance(raw_q, Mapping) else config.get("quantization_config")
        if isinstance(q, Mapping):
            q_map = cast(Mapping[str, Any], q)
            try:
                bits = _parse_strict_int(q_map.get("bits", 4), field="bits")
                group_size = _parse_strict_int(q_map.get("group_size", 64), field="group_size")
            except ValueError:
                return False
            return bits in _SUPPORTED_MLX_BITS and group_size > 0 and group_size % (32 // bits) == 0
    return True


def mlx_to_safetensors_bytes(raw: bytes | bytearray | memoryview, *, group_size: int = 64, bits: int = 4) -> bytes:
    """T698: dequantize an MLX affine safetensors payload into a standard float32 safetensors payload."""
    reader = MlxSafetensorsReader(raw, group_size=group_size, bits=bits)
    header: dict[str, dict[str, Any]] = {}
    chunks: list[bytes] = []
    offset = 0
    for hf_name in reader:
        arr = np.ascontiguousarray(reader.read(hf_name), dtype=np.float32)
        blob = arr.tobytes()
        header[hf_name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        chunks.append(blob)
        offset += len(blob)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
