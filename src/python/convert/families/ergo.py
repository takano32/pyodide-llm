"""T845.4.1, T1512: Amazon Ergo (`ergo`) converter family.

Architectural highlights:
- Hybrid Local/Global Attention: every 4th layer attends globally with NoPE; other layers use 512-token local window + RoPE
- Grouped-Query Attention with QK-Norm
- Sparse MoE (256 routed top-8 + 1 shared, squared ReLU, Sigmoid router + selection bias + routed_scaling_factor,
  per-expert RMSNorm, and layer-0 Dense MLP)
- Double RMSNorm + per-dim learned residual gates in FP32
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any, cast

from convert.families.moe import QWEN3_MOE, moe_from_config, moe_gguf_config

MAX_ERGO_LAYERS: int = 10_000
MAX_ERGO_SLIDING_WINDOW: int = 10_000_000


def _require_mapping(config: object, *, caller: str) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise TypeError(f"{caller}: expected a mapping for config, got {type(config).__name__}")
    return cast(Mapping[str, Any], config)


def _parse_int(
    value: object,
    *,
    field: str,
    default: int,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field}: boolean value is not a valid integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field}: empty string is not a valid integer")
        try:
            parsed = int(stripped, 10)
        except ValueError as exc:
            raise ValueError(f"{field}: invalid integer {value!r}") from exc
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field}: non-integral float {value!r}")
        parsed = int(value)
    else:
        raise ValueError(f"{field}: expected integer, got {type(value).__name__}")

    if min_value is not None and parsed < min_value:
        raise ValueError(f"{field}: value {parsed} is below minimum {min_value}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{field}: value {parsed} exceeds maximum {max_value}")
    return parsed


def _parse_positive_float(value: object, *, field: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field}: boolean value is not a valid float")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field}: empty string is not a valid float")
        try:
            parsed = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{field}: invalid float {value!r}") from exc
    else:
        raise ValueError(f"{field}: expected float, got {type(value).__name__}")

    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{field}: must be a finite positive number, got {parsed!r}")
    return parsed


def _parse_bool(value: object, *, field: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{field}: expected boolean, got {type(value).__name__}")


def _parse_router(value: object, *, field: str, default: str = "sigmoid") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected non-empty string, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field}: router name must be non-empty")
    return stripped


def _parse_dense_layers(dense_raw: object, *, first_k_raw: object) -> list[int]:
    if dense_raw is None:
        first_k = _parse_int(
            first_k_raw,
            field="first_k_dense_replace",
            default=1,
            max_value=MAX_ERGO_LAYERS,
        )
        return list(range(max(0, first_k)))
    if isinstance(dense_raw, (str, bytes, bytearray, Mapping)) or not isinstance(dense_raw, Iterable):
        raise ValueError(f"dense_layers: expected sequence of layer indices, got {type(cast(object, dense_raw)).__name__}")
    result: list[int] = []
    for idx, item in enumerate(cast(Iterable[Any], dense_raw)):
        if idx >= MAX_ERGO_LAYERS:
            raise ValueError(f"dense_layers: exceeds maximum length {MAX_ERGO_LAYERS}")
        layer = _parse_int(
            item,
            field=f"dense_layers[{idx}]",
            default=0,
            min_value=0,
            max_value=MAX_ERGO_LAYERS,
        )
        if item is None:
            raise ValueError(f"dense_layers[{idx}]: layer index cannot be None")
        result.append(layer)
    return result


def ergo_moe_from_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract Ergo MoE form parameters (sigmoid routing, scaling factor, per-expert norm, dense_layers)."""
    cfg = _require_mapping(config, caller="ergo_moe_from_config")
    base = moe_from_config(cfg)
    if base is None:
        return None
    out: dict[str, Any] = dict(base)
    out["router"] = _parse_router(cfg.get("router_type"), field="router_type")
    out["routed_scaling_factor"] = _parse_positive_float(
        cfg.get("routed_scaling_factor"),
        field="routed_scaling_factor",
        default=1.0,
    )
    out["expert_norm"] = _parse_bool(cfg.get("expert_norm"), field="expert_norm", default=True)
    out["dense_layers"] = _parse_dense_layers(
        cfg.get("dense_layers"),
        first_k_raw=cfg.get("first_k_dense_replace"),
    )
    return out


def ergo_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return Ergo layer attention options: every Nth layer is global NoPE, others use local sliding window."""
    cfg = _require_mapping(config, caller="ergo_options")
    n_layers = _parse_int(
        cfg.get("num_hidden_layers"),
        field="num_hidden_layers",
        default=0,
        min_value=0,
        max_value=MAX_ERGO_LAYERS,
    )
    every = _parse_int(
        cfg.get("global_attention_interval"),
        field="global_attention_interval",
        default=4,
        min_value=0,
        max_value=MAX_ERGO_LAYERS,
    )
    window = _parse_int(
        cfg.get("sliding_window"),
        field="sliding_window",
        default=512,
        min_value=0,
        max_value=MAX_ERGO_SLIDING_WINDOW,
    )
    out: dict[str, Any] = {}
    if n_layers > 0 and every >= 2:
        unturned = [i for i in range(n_layers) if (i + 1) % every == 0]
        local_layers = [i for i in range(n_layers) if (i + 1) % every != 0]
        if unturned:
            out["unturned"] = unturned
        if local_layers and window > 0:
            out["local"] = {"layers": local_layers, "window": window}
    return out


def ergo_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """Extract normalized Ergo HF config fields from GGUF metadata and tensors."""
    if not callable(key):
        raise TypeError(f"ergo_gguf_config: key lookup must be callable, got {type(key).__name__}")
    cfg: dict[str, Any] = moe_gguf_config(key, tensors)
    cfg["router_type"] = _parse_router(key("expert_gating_func", "sigmoid"), field="expert_gating_func")
    cfg["routed_scaling_factor"] = _parse_positive_float(
        key("expert_weights_scale", 1.0),
        field="expert_weights_scale",
        default=1.0,
    )
    cfg["expert_norm"] = True
    cfg["first_k_dense_replace"] = _parse_int(
        key("leading_dense_block_count", 1),
        field="leading_dense_block_count",
        default=1,
        min_value=0,
        max_value=MAX_ERGO_LAYERS,
    )
    cfg["global_attention_interval"] = _parse_int(
        key("global_attention_interval", 4),
        field="global_attention_interval",
        default=4,
        min_value=0,
        max_value=MAX_ERGO_LAYERS,
    )
    cfg["sliding_window"] = _parse_int(
        key("attention.sliding_window", 512),
        field="attention.sliding_window",
        default=512,
        min_value=0,
        max_value=MAX_ERGO_SLIDING_WINDOW,
    )
    return cfg


ERGO = QWEN3_MOE._replace(
    title="Ergo",
    form={"moe": ergo_moe_from_config},
    options=ergo_options,
    gguf="ergo",
    gguf_config=ergo_gguf_config,
)
