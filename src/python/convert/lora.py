"""Local LoRA adapter (.safetensors) parsing, FP32 merge, and re-quantization (T937.1)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import engine.packing as _packing
import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.gguf_header import Incomplete, gguf_read
from convert.sources import Safetensors


class LoraError(ValueError):
    """Raised when LoRA adapter config, tensors, or dimensions are invalid."""


class _PackingModule(Protocol):
    def quantize(self, values: NDArray[np.float32]) -> tuple[NDArray[Any], NDArray[Any]]: ...
    def quantize6(self, values: NDArray[np.float32]) -> tuple[NDArray[Any], NDArray[Any]]: ...
    def ternary(self, values: NDArray[np.float32]) -> tuple[NDArray[Any], NDArray[Any]]: ...


class _SafetensorsReader(Protocol):
    tensors: Mapping[str, Any]

    def shape(self, name: str) -> tuple[int, ...]: ...
    def rows(self, name: str, start: int, stop: int) -> ArrayLike: ...


_typed_packing = cast(_PackingModule, _packing)


@dataclass(frozen=True)
class LoraConfig:
    r: int
    lora_alpha: float
    target_modules: tuple[str, ...]
    bias: str = "none"
    fan_in_fan_out: bool = False
    use_rslora: bool = False


def parse_adapter_config(raw: str | bytes | bytearray | Mapping[str, object]) -> LoraConfig:
    """Parse and validate Hugging Face PEFT adapter_config.json."""
    parsed: object
    if isinstance(raw, (str, bytes, bytearray)):
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LoraError(f"Invalid adapter_config.json: {exc.msg}") from exc
    else:
        parsed = raw

    if not isinstance(parsed, Mapping):
        raise LoraError("adapter_config.json must be a JSON object")
    cfg = cast(Mapping[str, object], parsed)

    r_raw = cfg.get("r")
    if isinstance(r_raw, bool) or not isinstance(r_raw, int) or r_raw <= 0:
        raise LoraError(f"Invalid LoRA rank r={r_raw!r}: must be a positive integer")

    alpha_raw = cfg.get("lora_alpha")
    if (
        isinstance(alpha_raw, bool)
        or not isinstance(alpha_raw, (int, float))
        or not math.isfinite(float(alpha_raw))
        or float(alpha_raw) <= 0.0
    ):
        raise LoraError(f"Invalid lora_alpha={alpha_raw!r}: must be a finite positive number")

    targets_raw = cfg.get("target_modules")
    if not isinstance(targets_raw, (list, tuple)) or len(cast(Sequence[object], targets_raw)) == 0:
        raise LoraError("target_modules must be a non-empty list of module names")
    targets: list[str] = []
    for item in cast(Sequence[object], targets_raw):
        if not isinstance(item, str) or not item.strip():
            raise LoraError(f"Invalid target_modules entry: {item!r}")
        targets.append(item.strip())

    bias = cfg.get("bias", "none")
    if not isinstance(bias, str) or bias not in ("none", "all", "lora_only"):
        raise LoraError(f"Unsupported LoRA bias mode: {bias!r}")

    fan_in_fan_out = cfg.get("fan_in_fan_out", False)
    if not isinstance(fan_in_fan_out, bool):
        raise LoraError("fan_in_fan_out must be a boolean")

    use_rslora = cfg.get("use_rslora", False)
    if not isinstance(use_rslora, bool):
        raise LoraError("use_rslora must be a boolean")

    return LoraConfig(
        r=r_raw,
        lora_alpha=float(alpha_raw),
        target_modules=tuple(targets),
        bias=bias,
        fan_in_fan_out=fan_in_fan_out,
        use_rslora=use_rslora,
    )


def _normalize_module_prefix(tensor_name: str, suffix: str) -> str:
    stem = tensor_name[: -len(suffix)]
    if stem.startswith("base_model.model."):
        stem = stem[len("base_model.model.") :]
    return stem


def read_lora_tensors(safetensors_bytes: bytes | bytearray | memoryview) -> dict[str, tuple[NDArray[Any], NDArray[Any]]]:
    """Read paired (lora_A, lora_B) FP32 arrays keyed by normalized base module path."""
    buf = memoryview(safetensors_bytes)

    def _read(offset: int, length: int) -> bytes:
        return bytes(buf[offset : offset + length])

    st = cast(_SafetensorsReader, Safetensors(_read))
    a_map: dict[str, NDArray[Any]] = {}
    b_map: dict[str, NDArray[Any]] = {}

    for name in sorted(st.tensors.keys()):
        shape = st.shape(name)
        if len(shape) != 2:
            continue
        if name.endswith(".lora_A.weight"):
            mod = _normalize_module_prefix(name, ".lora_A.weight")
            a_map[mod] = np.asarray(st.rows(name, 0, shape[0]), dtype=np.float32)
        elif name.endswith(".lora_B.weight"):
            mod = _normalize_module_prefix(name, ".lora_B.weight")
            b_map[mod] = np.asarray(st.rows(name, 0, shape[0]), dtype=np.float32)

    if not a_map and not b_map:
        raise LoraError("No lora_A.weight / lora_B.weight tensors found in safetensors")

    missing_b = sorted(set(a_map) - set(b_map))
    missing_a = sorted(set(b_map) - set(a_map))
    if missing_b or missing_a:
        raise LoraError(f"Unpaired LoRA tensors: missing_B={missing_b}, missing_A={missing_a}")

    return {mod: (a_map[mod], b_map[mod]) for mod in sorted(a_map)}


def merge_lora_weight(
    base_weight: NDArray[Any],
    lora_a: NDArray[Any],
    lora_b: NDArray[Any],
    *,
    r: int,
    lora_alpha: float,
    fan_in_fan_out: bool = False,
    use_rslora: bool = False,
) -> NDArray[Any]:
    """Compute W' = W + scale * (B @ A) with FP64 intermediate accumulation and strict shape checks."""
    if r <= 0:
        raise LoraError(f"Invalid rank r={r}: must be positive")
    if not math.isfinite(lora_alpha) or lora_alpha <= 0.0:
        raise LoraError(f"Invalid lora_alpha={lora_alpha}")

    w = np.asarray(base_weight, dtype=np.float32)
    a = np.asarray(lora_a, dtype=np.float32)
    b = np.asarray(lora_b, dtype=np.float32)

    if w.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise LoraError(f"Expected 2D tensors, got W={w.shape}, A={a.shape}, B={b.shape}")
    if a.shape[0] != b.shape[1]:
        raise LoraError(f"LoRA inner rank mismatch: lora_A.shape[0]={a.shape[0]} != lora_B.shape[1]={b.shape[1]}")
    if a.shape[0] != r:
        raise LoraError(f"lora_A rank mismatch: expected {r}, got {a.shape[0]}")
    if b.shape[1] != r:
        raise LoraError(f"lora_B rank mismatch: expected {r}, got {b.shape[1]}")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise LoraError("Non-finite values (NaN/Inf) detected in base weight or LoRA tensors")

    delta = b.astype(np.float64) @ a.astype(np.float64)
    if fan_in_fan_out:
        delta = delta.T
    if delta.shape != w.shape:
        raise LoraError(f"Shape mismatch merging LoRA delta {delta.shape} into base weight {w.shape}")

    denom = math.sqrt(float(r)) if use_rslora else float(r)
    scale = float(lora_alpha) / denom
    return (w.astype(np.float64) + scale * delta).astype(np.float32, copy=False)


def _matches_target_module(module_path: str, target_modules: tuple[str, ...]) -> bool:
    leaf = module_path.rsplit(".", 1)[-1]
    return any(leaf == target or module_path == target for target in target_modules)


def merge_lora_weights(
    base_weights: Mapping[str, NDArray[Any]],
    lora_bytes: bytes | bytearray | memoryview,
    config: LoraConfig,
) -> dict[str, NDArray[Any]]:
    """Merge all LoRA adapter pairs into base_weights and return updated weight dict."""
    pairs = read_lora_tensors(lora_bytes)
    merged: dict[str, NDArray[Any]] = {
        k: np.asarray(v, dtype=np.float32) for k, v in base_weights.items()
    }

    for mod, (lora_a, lora_b) in pairs.items():
        if not _matches_target_module(mod, config.target_modules):
            raise LoraError(
                f"Adapter module {mod!r} is not listed in target_modules={config.target_modules!r}"
            )
        weight_key = f"{mod}.weight"
        if weight_key not in merged:
            raise LoraError(f"Target base weight {weight_key!r} not found in base model")
        merged[weight_key] = merge_lora_weight(
            merged[weight_key],
            lora_a,
            lora_b,
            r=config.r,
            lora_alpha=config.lora_alpha,
            fan_in_fan_out=config.fan_in_fan_out,
            use_rslora=config.use_rslora,
        )

    return merged


def quantize_merged_weight(weight: NDArray[Any], dtype: str = "int8") -> tuple[NDArray[Any], NDArray[Any]]:
    """Re-quantize a merged 2D FP32 weight matrix via engine.packing (int8/int6/ternary)."""
    w = np.asarray(weight, dtype=np.float32)
    if dtype in ("int8", "q8_0"):
        return _typed_packing.quantize(w)
    if dtype in ("int6", "q6"):
        return _typed_packing.quantize6(w)
    if dtype in ("ternary", "t2"):
        groups = w.reshape(-1, 128)
        abs_mean = np.abs(groups).mean(axis=1, keepdims=True)
        scales = np.where(abs_mean > 0.0, abs_mean, np.float32(1.0)).astype(np.float16).astype(np.float32)
        signs = np.where(groups >= 0.5 * scales, np.float32(1.0), np.where(groups <= -0.5 * scales, np.float32(-1.0), np.float32(0.0)))
        return _typed_packing.ternary((signs * scales).reshape(w.shape))
    raise LoraError(f"Unsupported re-quantization dtype: {dtype!r}")


# ------------------------------------------------------------------ GGUF LoRA adapter support (T1132)

_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_BF16 = 30


def _decode_gguf_tensor_2d(
    buf: memoryview,
    info: Mapping[str, Any],
    data_offset: int,
    name: str,
) -> NDArray[Any]:
    shape = tuple(int(d) for d in info["shape"])
    if len(shape) != 2:
        raise LoraError(f"GGUF LoRA tensor {name!r} must be 2D, got shape {shape}")
    ggml_type = int(info["type"])
    elem_count = shape[0] * shape[1]
    start = data_offset + int(info["offset"])

    if ggml_type == _GGML_TYPE_F32:
        nbytes = elem_count * 4
        if start + nbytes > len(buf):
            raise LoraError(f"Truncated GGUF LoRA tensor {name!r} (need {nbytes} bytes)")
        return np.frombuffer(buf, dtype="<f4", count=elem_count, offset=start).reshape(shape).astype(np.float32, copy=True)
    if ggml_type == _GGML_TYPE_F16:
        nbytes = elem_count * 2
        if start + nbytes > len(buf):
            raise LoraError(f"Truncated GGUF LoRA tensor {name!r} (need {nbytes} bytes)")
        return np.frombuffer(buf, dtype="<f2", count=elem_count, offset=start).reshape(shape).astype(np.float32)
    if ggml_type == _GGML_TYPE_BF16:
        nbytes = elem_count * 2
        if start + nbytes > len(buf):
            raise LoraError(f"Truncated GGUF LoRA tensor {name!r} (need {nbytes} bytes)")
        u16 = np.frombuffer(buf, dtype="<u2", count=elem_count, offset=start).astype(np.uint32)
        return (u16 << np.uint32(16)).view(np.float32).reshape(shape).copy()

    raise LoraError(f"Unsupported GGUF LoRA tensor dtype={ggml_type} for {name!r} (supported: F32/F16/BF16)")


def read_gguf_lora_tensors(
    gguf_bytes: bytes | bytearray | memoryview,
) -> tuple[dict[str, tuple[NDArray[Any], NDArray[Any]]], float | None]:
    """Read paired (lora_a, lora_b) FP32 arrays and optional adapter.lora.alpha from a GGUF LoRA file."""
    buf = memoryview(gguf_bytes)
    try:
        metadata, tensors, data_offset = gguf_read(buf)
    except (Incomplete, ValueError) as exc:
        raise LoraError(f"Invalid GGUF LoRA file: {exc}") from exc

    gen_type = metadata.get("general.type")
    if gen_type is not None and gen_type != "adapter":
        raise LoraError(f"GGUF file general.type={gen_type!r} is not an adapter")
    adapter_type = metadata.get("adapter.type")
    if adapter_type is not None and adapter_type != "lora":
        raise LoraError(f"GGUF adapter.type={adapter_type!r} is not 'lora'")

    alpha_raw = metadata.get("adapter.lora.alpha")
    lora_alpha: float | None = None
    if alpha_raw is not None:
        if (
            isinstance(alpha_raw, bool)
            or not isinstance(alpha_raw, (int, float))
            or not math.isfinite(float(alpha_raw))
            or float(alpha_raw) <= 0.0
        ):
            raise LoraError(f"Invalid GGUF adapter.lora.alpha={alpha_raw!r}")
        lora_alpha = float(alpha_raw)

    a_map: dict[str, NDArray[Any]] = {}
    b_map: dict[str, NDArray[Any]] = {}
    for name in sorted(tensors.keys()):
        if name.endswith(".lora_a"):
            base_key = name[: -len(".lora_a")]
            a_map[base_key] = _decode_gguf_tensor_2d(buf, tensors[name], data_offset, name)
        elif name.endswith(".lora_b"):
            base_key = name[: -len(".lora_b")]
            b_map[base_key] = _decode_gguf_tensor_2d(buf, tensors[name], data_offset, name)

    if not a_map and not b_map:
        raise LoraError("No .lora_a / .lora_b tensors found in GGUF LoRA adapter")

    missing_b = sorted(set(a_map) - set(b_map))
    missing_a = sorted(set(b_map) - set(a_map))
    if missing_b or missing_a:
        raise LoraError(f"Unpaired GGUF LoRA tensors: missing_b={missing_b}, missing_a={missing_a}")

    return {k: (a_map[k], b_map[k]) for k in sorted(a_map)}, lora_alpha


def merge_gguf_lora_weights(
    base_weights: Mapping[str, NDArray[Any]],
    gguf_bytes: bytes | bytearray | memoryview,
    *,
    lora_alpha: float | None = None,
    scale: float = 1.0,
    expected_r: int | None = None,
    use_rslora: bool = False,
) -> dict[str, NDArray[Any]]:
    """Merge a GGUF LoRA adapter into `base_weights` with alpha scaling and rank validation."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise LoraError(f"Invalid LoRA scale={scale}: must be finite positive")
    pairs, meta_alpha = read_gguf_lora_tensors(gguf_bytes)
    eff_alpha = lora_alpha if lora_alpha is not None else meta_alpha
    if eff_alpha is None:
        raise LoraError("GGUF LoRA adapter missing adapter.lora.alpha and no explicit lora_alpha override provided")

    merged: dict[str, NDArray[Any]] = {
        k: np.asarray(v, dtype=np.float32) for k, v in base_weights.items()
    }
    for key, (lora_a, lora_b) in pairs.items():
        if lora_a.shape[0] != lora_b.shape[1]:
            raise LoraError(
                f"GGUF LoRA rank mismatch for {key!r}: lora_a.shape[0]={lora_a.shape[0]} != lora_b.shape[1]={lora_b.shape[1]}"
            )
        pair_r = int(lora_a.shape[0])
        if expected_r is not None and pair_r != expected_r:
            raise LoraError(f"GGUF LoRA rank mismatch for {key!r}: expected r={expected_r}, got {pair_r}")

        weight_key = key if key in merged else f"{key}.weight"
        if weight_key not in merged:
            raise LoraError(f"Target base weight {key!r} not found in base model")
        merged[weight_key] = merge_lora_weight(
            merged[weight_key],
            lora_a,
            lora_b,
            r=pair_r,
            lora_alpha=eff_alpha * scale,
            use_rslora=use_rslora,
        )
    return merged
