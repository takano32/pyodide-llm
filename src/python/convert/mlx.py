"""T317: MLX 4-bit affine (group_size=64) weight reader and HF tensor adapter.

Supports Apple MLX quantized safetensors checkpoints (e.g. mlx-community/clef-flash-4bit):
- Packed uint32 weights with LSB-first nibbles: q[i] = (word >> (bits * i)) & ((1 << bits) - 1)
- Per-group affine dequantization: w = q * scale + bias (scales/biases in bf16, f16, or f32)
- Tensor name normalization (stripping leading `language_model.` prefix) and conv1d axis transpose
  from MLX `[C, K, 1]` to Hugging Face `[C, 1, K]`.
"""
from __future__ import annotations

import json
import struct

import numpy as np


def _read_safetensors_array(raw: memoryview, info: dict) -> np.ndarray:
    start, end = info["data_offsets"]
    chunk = raw[start:end]
    dtype = info["dtype"]
    shape = tuple(info["shape"])
    if dtype == "F32":
        return np.frombuffer(chunk, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(chunk, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(chunk, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "U32":
        return np.frombuffer(chunk, dtype=np.uint32).reshape(shape).copy()
    if dtype == "I32":
        return np.frombuffer(chunk, dtype=np.int32).view(np.uint32).reshape(shape).copy()
    raise ValueError(f"Unsupported MLX safetensors dtype: {dtype}")


def dequantize_mlx_affine(
    weight_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> np.ndarray:
    """Dequantize MLX packed uint32 affine weights to float32: w = q * scale + bias."""
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported MLX bit width: {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    per_word = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    w = np.asarray(weight_u32, dtype=np.uint32)
    s = np.asarray(scales, dtype=np.float32)
    b = np.asarray(biases, dtype=np.float32)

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
    return (grouped * s[..., None] + b[..., None]).reshape(out_shape).astype(np.float32, copy=False)


def quantize_mlx_affine(
    mat: np.ndarray,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a float32 tensor into MLX affine (weight_u32, scales_f32, biases_f32) format."""
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported MLX bit width: {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    per_word = 32 // bits
    if group_size % per_word != 0:
        raise ValueError(f"group_size ({group_size}) must be a multiple of {per_word} for {bits}-bit packing")
    arr = np.asarray(mat, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot MLX-quantize non-finite weights (NaN/Inf)")
    cols = arr.shape[-1]
    if cols % group_size != 0:
        raise ValueError(f"Columns ({cols}) must be a multiple of group_size ({group_size})")
    qmax = float((1 << bits) - 1)
    grouped = arr.reshape(*arr.shape[:-1], cols // group_size, group_size)
    mins = grouped.min(axis=-1)
    maxs = grouped.max(axis=-1)
    spans = maxs - mins
    raw_scales = (spans / np.float32(qmax)).astype(np.float32)
    scales = np.where(raw_scales > 0, raw_scales, np.float32(1.0))
    biases = mins.astype(np.float32)
    q = np.clip(np.round((grouped - biases[..., None]) / scales[..., None]), 0, qmax).astype(np.uint32)
    q = q.reshape(*arr.shape[:-1], cols // per_word, per_word)
    shifts = np.arange(per_word, dtype=np.uint32) * np.uint32(bits)
    packed = np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)
    return packed, scales, biases


def mlx_to_hf_name(name: str) -> str:
    """Normalize MLX language-model tensor names to standard Hugging Face names."""
    if name.startswith("language_model."):
        return name[len("language_model."):]
    return name


def normalize_mlx_tensor(hf_name: str, arr: np.ndarray) -> np.ndarray:
    """Adjust MLX-specific tensor layouts (such as conv1d [C, K, 1] -> HF [C, 1, K])."""
    if hf_name.endswith("conv1d.weight") and arr.ndim == 3 and arr.shape[2] == 1 and arr.shape[1] > 1:
        return np.ascontiguousarray(arr.transpose(0, 2, 1))
    return arr


class MlxSafetensorsReader:
    """Reads an MLX quantized safetensors payload and exposes dequantized HF-named float32 tensors."""

    def __init__(self, raw: bytes | bytearray | memoryview, *, group_size: int = 64, bits: int = 4):
        self.group_size = group_size
        self.bits = bits
        view = memoryview(raw)
        if len(view) < 8:
            raise ValueError("Truncated MLX safetensors buffer: fewer than 8 header length bytes")
        header_len = struct.unpack("<Q", view[:8])[0]
        if header_len == 0 or 8 + header_len > len(view):
            raise ValueError(f"Invalid MLX safetensors header length {header_len} for buffer of {len(view)} bytes")
        self.header: dict = json.loads(bytes(view[8 : 8 + header_len]).decode("utf-8"))
        self.data = view[8 + header_len :]
        self._by_hf: dict[str, str] = {}
        self._quantized: set[str] = set()
        for key in self.header:
            if key == "__metadata__":
                continue
            if key.endswith((".scales", ".biases")):
                continue
            hf_key = mlx_to_hf_name(key)
            self._by_hf[hf_key] = key
            if key.endswith(".weight"):
                prefix = key[:-len(".weight")]
                if f"{prefix}.scales" in self.header and f"{prefix}.biases" in self.header:
                    self._quantized.add(hf_key)

    def keys(self) -> list[str]:
        return list(self._by_hf.keys())

    def __iter__(self):
        return iter(self._by_hf)

    def __contains__(self, hf_name: str) -> bool:
        return hf_name in self._by_hf

    def read(self, hf_name: str) -> np.ndarray:
        mlx_key = self._by_hf[hf_name]
        if hf_name in self._quantized:
            prefix = mlx_key[:-len(".weight")]
            w = _read_safetensors_array(self.data, self.header[mlx_key])
            s = _read_safetensors_array(self.data, self.header[f"{prefix}.scales"])
            b = _read_safetensors_array(self.data, self.header[f"{prefix}.biases"])
            arr = dequantize_mlx_affine(w, s, b, group_size=self.group_size, bits=self.bits)
        else:
            arr = _read_safetensors_array(self.data, self.header[mlx_key])
        return normalize_mlx_tensor(hf_name, arr)


def resolve_mlx_quant_params(config: dict | None) -> tuple[int, int]:
    """Extract validated `(bits, group_size)` from MLX `config.json` (`quantization` or `quantization_config`)."""
    q: dict = {}
    if isinstance(config, dict):
        if isinstance(config.get("quantization"), dict):
            q = config["quantization"]
        elif isinstance(config.get("quantization_config"), dict):
            q = config["quantization_config"]
    bits = int(q.get("bits", 4))
    group_size = int(q.get("group_size", 64))
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported MLX bit width in config: {bits}")
    if group_size <= 0 or group_size % (32 // bits) != 0:
        raise ValueError(f"Invalid MLX group_size in config: {group_size} for bits={bits}")
    return bits, group_size


def is_mlx_quantized(config: dict | None, header: dict | None) -> bool:
    """T698/T1133: detect MLX affine quantized safetensors checkpoints from config.json and header keys."""
    if not isinstance(header, dict):
        return False
    has_pairs = any(
        k.endswith(".weight") and f"{k[:-7]}.scales" in header and f"{k[:-7]}.biases" in header
        for k in header
        if k != "__metadata__"
    )
    if not has_pairs:
        return False
    if isinstance(config, dict):
        q = config.get("quantization") if isinstance(config.get("quantization"), dict) else config.get("quantization_config")
        if isinstance(q, dict):
            bits = int(q.get("bits", 4))
            group_size = int(q.get("group_size", 64))
            return bits in (2, 4, 8) and group_size > 0 and group_size % (32 // bits) == 0
    return True


def mlx_to_safetensors_bytes(raw: bytes | bytearray | memoryview, *, group_size: int = 64, bits: int = 4) -> bytes:
    """T698: dequantize an MLX affine safetensors payload into a standard float32 safetensors payload."""
    reader = MlxSafetensorsReader(raw, group_size=group_size, bits=bits)
    header: dict[str, dict] = {}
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
