"""Local LoRA / DoRA adapter (.safetensors / .gguf) parsing, FP32 merge, and re-quantization (T937.1, T1132, T3110)."""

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
    """Raised when LoRA/DoRA adapter config, tensors, or dimensions are invalid."""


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
    use_dora: bool = False


@dataclass(frozen=True)
class LoraAdapterPair:
    lora_a: NDArray[np.float32]
    lora_b: NDArray[np.float32]
    magnitude_vector: NDArray[np.float32] | None = None


def lora_scaling(r: int, lora_alpha: float, *, use_rslora: bool = False) -> float:
    """Compute LoRA scaling factor: alpha / sqrt(r) for RS-LoRA else alpha / r."""
    if isinstance(r, bool) or r <= 0:
        raise LoraError(f"Invalid rank r={r}: must be positive")
    if isinstance(lora_alpha, bool) or not math.isfinite(lora_alpha) or lora_alpha <= 0.0:
        raise LoraError(f"Invalid lora_alpha={lora_alpha}")
    denom = math.sqrt(float(r)) if use_rslora else float(r)
    return float(lora_alpha) / denom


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

    use_dora = cfg.get("use_dora", False)
    if not isinstance(use_dora, bool):
        raise LoraError("use_dora must be a boolean")

    return LoraConfig(
        r=r_raw,
        lora_alpha=float(alpha_raw),
        target_modules=tuple(targets),
        bias=bias,
        fan_in_fan_out=fan_in_fan_out,
        use_rslora=use_rslora,
        use_dora=use_dora,
    )


def normalize_adapter_key(tensor_name: str) -> tuple[str, str]:
    """Normalize a safetensors/GGUF LoRA or DoRA tensor name into (module_key, role).

    Returns role in {"lora_a", "lora_b", "dora_magnitude"} or ("", "") if unrecognized.
    Strips the Hugging Face PEFT ``base_model.model.`` prefix and optional adapter names
    (e.g., ``.default``) while preserving GGUF ``.weight`` stems for base-weight matching.
    """
    name = tensor_name.removeprefix("base_model.model.")

    # Direct exact suffixes (HF PEFT default & GGUF conventions)
    for suffix, role in (
        (".lora_A.weight", "lora_a"),
        (".lora_B.weight", "lora_b"),
        (".lora_magnitude_vector.weight", "dora_magnitude"),
        (".lora_magnitude_vector", "dora_magnitude"),
        (".dora_scale", "dora_magnitude"),
        (".lora_a", "lora_a"),
        (".lora_b", "lora_b"),
    ):
        if name.endswith(suffix):
            return name[: -len(suffix)], role

    # PEFT named adapter suffixes: <mod>.lora_A.<adapter>.weight, <mod>.lora_magnitude_vector.<adapter>.weight
    parts = name.split(".")
    if len(parts) >= 4 and parts[-1] == "weight":
        marker = parts[-3]
        if marker == "lora_A":
            return ".".join(parts[:-3]), "lora_a"
        if marker == "lora_B":
            return ".".join(parts[:-3]), "lora_b"
        if marker == "lora_magnitude_vector":
            return ".".join(parts[:-3]), "dora_magnitude"
    if len(parts) >= 3 and parts[-2] == "lora_magnitude_vector":
        return ".".join(parts[:-2]), "dora_magnitude"

    return "", ""


def _read_safetensors_1d(st: _SafetensorsReader, name: str, shape: tuple[int, ...]) -> NDArray[np.float32]:
    if len(shape) != 1:
        raise LoraError(f"Expected 1D DoRA magnitude tensor for {name!r}, got shape {shape}")
    arr = np.asarray(st.rows(name, 0, shape[0]), dtype=np.float32).reshape(shape)
    return arr


def read_lora_adapter_tensors(
    safetensors_bytes: bytes | bytearray | memoryview,
) -> dict[str, LoraAdapterPair]:
    """Read paired (lora_A, lora_B) and optional DoRA magnitude_vector FP32 arrays."""
    buf = memoryview(safetensors_bytes)

    def _read(offset: int, length: int) -> bytes:
        return bytes(buf[offset : offset + length])

    st = cast(_SafetensorsReader, Safetensors(_read))
    a_map: dict[str, NDArray[np.float32]] = {}
    b_map: dict[str, NDArray[np.float32]] = {}
    m_map: dict[str, NDArray[np.float32]] = {}

    for name in sorted(st.tensors.keys()):
        mod, role = normalize_adapter_key(name)
        if not role:
            continue
        shape = st.shape(name)
        if role == "dora_magnitude":
            if mod in m_map:
                raise LoraError(f"Duplicate normalized DoRA magnitude tensor for {mod!r}: {name!r}")
            m_map[mod] = _read_safetensors_1d(st, name, shape)
            continue

        if len(shape) != 2:
            raise LoraError(f"Expected 2D LoRA tensor for {name!r}, got shape {shape}")
        arr = np.asarray(st.rows(name, 0, shape[0]), dtype=np.float32)
        if role == "lora_a":
            if mod in a_map:
                raise LoraError(f"Duplicate normalized lora_A tensor for {mod!r}: {name!r}")
            a_map[mod] = arr
        elif role == "lora_b":
            if mod in b_map:
                raise LoraError(f"Duplicate normalized lora_B tensor for {mod!r}: {name!r}")
            b_map[mod] = arr

    if not a_map and not b_map:
        if m_map:
            raise LoraError(f"Orphan DoRA magnitude tensors without LoRA pairs: {sorted(m_map)}")
        raise LoraError("No lora_A.weight / lora_B.weight tensors found in safetensors")

    missing_b = sorted(set(a_map) - set(b_map))
    missing_a = sorted(set(b_map) - set(a_map))
    if missing_b or missing_a:
        raise LoraError(f"Unpaired LoRA tensors: missing_B={missing_b}, missing_A={missing_a}")

    orphan_m = sorted(set(m_map) - set(a_map))
    if orphan_m:
        raise LoraError(f"Orphan DoRA magnitude tensors without LoRA pairs: {orphan_m}")

    pairs: dict[str, LoraAdapterPair] = {}
    for mod in sorted(a_map):
        lora_a = a_map[mod]
        lora_b = b_map[mod]
        if lora_a.shape[0] != lora_b.shape[1]:
            raise LoraError(
                f"LoRA inner rank mismatch for {mod!r}: lora_A.shape[0]={lora_a.shape[0]} != lora_B.shape[1]={lora_b.shape[1]}"
            )
        pairs[mod] = LoraAdapterPair(
            lora_a=lora_a,
            lora_b=lora_b,
            magnitude_vector=m_map.get(mod),
        )
    return pairs


def read_lora_tensors(
    safetensors_bytes: bytes | bytearray | memoryview,
) -> dict[str, tuple[NDArray[Any], NDArray[Any]]]:
    """Read paired (lora_A, lora_B) FP32 arrays keyed by normalized base module path."""
    pairs = read_lora_adapter_tensors(safetensors_bytes)
    return {mod: (pair.lora_a, pair.lora_b) for mod, pair in pairs.items()}


def _compute_lora_delta(
    base_weight: NDArray[Any],
    lora_a: NDArray[Any],
    lora_b: NDArray[Any],
    *,
    r: int,
    lora_alpha: float,
    fan_in_fan_out: bool,
    use_rslora: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate inputs and return (base_w_f64, scaled_delta_f64)."""
    scale = lora_scaling(r, lora_alpha, use_rslora=use_rslora)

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

    return w.astype(np.float64), scale * delta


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
    w64, scaled_delta = _compute_lora_delta(
        base_weight,
        lora_a,
        lora_b,
        r=r,
        lora_alpha=lora_alpha,
        fan_in_fan_out=fan_in_fan_out,
        use_rslora=use_rslora,
    )
    return (w64 + scaled_delta).astype(np.float32, copy=False)


def merge_dora_weight(
    base_weight: NDArray[Any],
    lora_a: NDArray[Any],
    lora_b: NDArray[Any],
    magnitude_vector: NDArray[Any],
    *,
    r: int,
    lora_alpha: float,
    fan_in_fan_out: bool = False,
    use_rslora: bool = False,
) -> NDArray[Any]:
    """Compute DoRA merged weight W' = m * (W + scale * BA) / ||W + scale * BA||_c in FP64.

    For standard PyTorch Linear weights (out_features, in_features), row-wise L2 norm
    is taken along axis=1. For ``fan_in_fan_out=True`` (in_features, out_features),
    column-wise L2 norm is taken along axis=0.
    """
    w64, scaled_delta = _compute_lora_delta(
        base_weight,
        lora_a,
        lora_b,
        r=r,
        lora_alpha=lora_alpha,
        fan_in_fan_out=fan_in_fan_out,
        use_rslora=use_rslora,
    )

    m = np.asarray(magnitude_vector, dtype=np.float32)
    if m.ndim != 1:
        raise LoraError(f"Expected 1D DoRA magnitude_vector, got shape {m.shape}")

    norm_axis = 0 if fan_in_fan_out else 1
    out_dim = w64.shape[1 - norm_axis]
    if m.shape[0] != out_dim:
        raise LoraError(
            f"DoRA magnitude_vector shape mismatch: expected ({out_dim},) for base weight {w64.shape}, got {m.shape}"
        )
    if not np.all(np.isfinite(m)):
        raise LoraError("Non-finite values (NaN/Inf) detected in DoRA magnitude_vector")

    combined = w64 + scaled_delta
    col_norm = np.linalg.norm(combined, ord=2, axis=norm_axis, keepdims=True)
    if np.any(col_norm == 0.0):
        raise LoraError("Zero norm encountered during DoRA weight renormalization")

    m64 = m.astype(np.float64)
    scale_vec = m64[None, :] if fan_in_fan_out else m64[:, None]
    merged = scale_vec * (combined / col_norm)
    return merged.astype(np.float32, copy=False)


def _matches_target_module(module_path: str, target_modules: tuple[str, ...]) -> bool:
    stem = module_path.removesuffix(".weight")
    leaf = stem.rsplit(".", 1)[-1]
    return any(target in (leaf, stem, module_path) for target in target_modules)


def merge_lora_weights(
    base_weights: Mapping[str, NDArray[Any]],
    lora_bytes: bytes | bytearray | memoryview,
    config: LoraConfig,
) -> dict[str, NDArray[Any]]:
    """Merge all LoRA or DoRA adapter pairs into base_weights and return updated weight dict."""
    pairs = read_lora_adapter_tensors(lora_bytes)
    merged: dict[str, NDArray[Any]] = {
        k: np.asarray(v, dtype=np.float32) for k, v in base_weights.items()
    }

    for mod, pair in pairs.items():
        if not _matches_target_module(mod, config.target_modules):
            raise LoraError(
                f"Adapter module {mod!r} is not listed in target_modules={config.target_modules!r}"
            )
        weight_key = mod if mod in merged else f"{mod}.weight"
        if weight_key not in merged:
            raise LoraError(f"Target base weight {weight_key!r} not found in base model")

        if config.use_dora:
            if pair.magnitude_vector is None:
                raise LoraError(
                    f"DoRA enabled (use_dora=True) but lora_magnitude_vector is missing for {mod!r}"
                )
            merged[weight_key] = merge_dora_weight(
                merged[weight_key],
                pair.lora_a,
                pair.lora_b,
                pair.magnitude_vector,
                r=config.r,
                lora_alpha=config.lora_alpha,
                fan_in_fan_out=config.fan_in_fan_out,
                use_rslora=config.use_rslora,
            )
        else:
            if pair.magnitude_vector is not None:
                raise LoraError(
                    f"Found lora_magnitude_vector for {mod!r} but use_dora=False in adapter config"
                )
            merged[weight_key] = merge_lora_weight(
                merged[weight_key],
                pair.lora_a,
                pair.lora_b,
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


# ------------------------------------------------------------------ GGUF LoRA/DoRA adapter support (T1132, T3110)

_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_BF16 = 30


def _decode_gguf_tensor(
    buf: memoryview,
    info: Mapping[str, Any],
    data_offset: int,
    name: str,
    *,
    expected_ndim: int,
) -> NDArray[np.float32]:
    shape = tuple(int(d) for d in info["shape"])
    if len(shape) != expected_ndim:
        raise LoraError(f"GGUF LoRA tensor {name!r} must be {expected_ndim}D, got shape {shape}")
    ggml_type = int(info["type"])
    elem_count = math.prod(shape)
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


def read_gguf_adapter_tensors(
    gguf_bytes: bytes | bytearray | memoryview,
) -> tuple[dict[str, LoraAdapterPair], float | None]:
    """Read paired (lora_a, lora_b, optional magnitude_vector) and adapter.lora.alpha from a GGUF adapter."""
    buf = memoryview(gguf_bytes)
    try:
        metadata, tensors, data_offset = gguf_read(buf)
    except (Incomplete, ValueError) as exc:
        raise LoraError(f"Invalid GGUF LoRA file: {exc}") from exc

    gen_type = metadata.get("general.type")
    if gen_type is not None and gen_type != "adapter":
        raise LoraError(f"GGUF file general.type={gen_type!r} is not an adapter")
    adapter_type = metadata.get("adapter.type")
    if adapter_type is not None and adapter_type not in ("lora", "dora"):
        raise LoraError(f"GGUF adapter.type={adapter_type!r} is not 'lora' or 'dora'")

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

    a_map: dict[str, NDArray[np.float32]] = {}
    b_map: dict[str, NDArray[np.float32]] = {}
    m_map: dict[str, NDArray[np.float32]] = {}
    for name in sorted(tensors.keys()):
        base_key, role = normalize_adapter_key(name)
        if not role:
            continue
        if role == "dora_magnitude":
            if base_key in m_map:
                raise LoraError(f"Duplicate normalized GGUF DoRA magnitude tensor for {base_key!r}: {name!r}")
            m_map[base_key] = _decode_gguf_tensor(buf, tensors[name], data_offset, name, expected_ndim=1)
        elif role == "lora_a":
            if base_key in a_map:
                raise LoraError(f"Duplicate normalized GGUF lora_a tensor for {base_key!r}: {name!r}")
            a_map[base_key] = _decode_gguf_tensor(buf, tensors[name], data_offset, name, expected_ndim=2)
        elif role == "lora_b":
            if base_key in b_map:
                raise LoraError(f"Duplicate normalized GGUF lora_b tensor for {base_key!r}: {name!r}")
            b_map[base_key] = _decode_gguf_tensor(buf, tensors[name], data_offset, name, expected_ndim=2)

    if not a_map and not b_map:
        if m_map:
            raise LoraError(f"Orphan GGUF DoRA magnitude tensors without LoRA pairs: {sorted(m_map)}")
        raise LoraError("No .lora_a / .lora_b tensors found in GGUF LoRA adapter")

    missing_b = sorted(set(a_map) - set(b_map))
    missing_a = sorted(set(b_map) - set(a_map))
    if missing_b or missing_a:
        raise LoraError(f"Unpaired GGUF LoRA tensors: missing_b={missing_b}, missing_a={missing_a}")

    orphan_m = sorted(set(m_map) - set(a_map))
    if orphan_m:
        raise LoraError(f"Orphan GGUF DoRA magnitude tensors without LoRA pairs: {orphan_m}")

    pairs = {
        k: LoraAdapterPair(
            lora_a=a_map[k],
            lora_b=b_map[k],
            magnitude_vector=m_map.get(k),
        )
        for k in sorted(a_map)
    }
    return pairs, lora_alpha


def read_gguf_lora_tensors(
    gguf_bytes: bytes | bytearray | memoryview,
) -> tuple[dict[str, tuple[NDArray[Any], NDArray[Any]]], float | None]:
    """Read paired (lora_a, lora_b) FP32 arrays and optional adapter.lora.alpha from a GGUF LoRA file."""
    pairs, lora_alpha = read_gguf_adapter_tensors(gguf_bytes)
    return {k: (pair.lora_a, pair.lora_b) for k, pair in pairs.items()}, lora_alpha


def merge_gguf_lora_weights(
    base_weights: Mapping[str, NDArray[Any]],
    gguf_bytes: bytes | bytearray | memoryview,
    *,
    lora_alpha: float | None = None,
    scale: float = 1.0,
    expected_r: int | None = None,
    use_rslora: bool = False,
    target_modules: Sequence[str] | None = None,
) -> dict[str, NDArray[Any]]:
    """Merge a GGUF LoRA/DoRA adapter into ``base_weights`` with alpha scaling and rank validation."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise LoraError(f"Invalid LoRA scale={scale}: must be finite positive")
    pairs, meta_alpha = read_gguf_adapter_tensors(gguf_bytes)
    eff_alpha = lora_alpha if lora_alpha is not None else meta_alpha
    if eff_alpha is None:
        raise LoraError("GGUF LoRA adapter missing adapter.lora.alpha and no explicit lora_alpha override provided")

    allowed_targets = tuple(target_modules) if target_modules is not None else None
    merged: dict[str, NDArray[Any]] = {
        k: np.asarray(v, dtype=np.float32) for k, v in base_weights.items()
    }
    for key, pair in pairs.items():
        if allowed_targets is not None and not _matches_target_module(key, allowed_targets):
            raise LoraError(
                f"GGUF adapter module {key!r} is not listed in target_modules={allowed_targets!r}"
            )
        if pair.lora_a.shape[0] != pair.lora_b.shape[1]:
            raise LoraError(
                f"GGUF LoRA rank mismatch for {key!r}: lora_a.shape[0]={pair.lora_a.shape[0]} != lora_b.shape[1]={pair.lora_b.shape[1]}"
            )
        pair_r = int(pair.lora_a.shape[0])
        if expected_r is not None and pair_r != expected_r:
            raise LoraError(f"GGUF LoRA rank mismatch for {key!r}: expected r={expected_r}, got {pair_r}")

        weight_key = key if key in merged else f"{key}.weight"
        if weight_key not in merged:
            raise LoraError(f"Target base weight {key!r} not found in base model")
        if pair.magnitude_vector is not None:
            merged[weight_key] = merge_dora_weight(
                merged[weight_key],
                pair.lora_a,
                pair.lora_b,
                pair.magnitude_vector,
                r=pair_r,
                lora_alpha=eff_alpha * scale,
                use_rslora=use_rslora,
            )
        else:
            merged[weight_key] = merge_lora_weight(
                merged[weight_key],
                pair.lora_a,
                pair.lora_b,
                r=pair_r,
                lora_alpha=eff_alpha * scale,
                use_rslora=use_rslora,
            )
    return merged
