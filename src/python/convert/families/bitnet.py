# A BitNet b1.58 (T283: Microsoft's, transformers' model_type "bitnet"): a Llama whose matrices are ternary, one scale a
# matrix, with a norm in front of wo and one in front of w2 and the square of a ReLU in the gate of its FFN
# (engine/layers.py has the rule, docs/notes/t283-bitnet-2026-11-12.md the model). The file of microsoft/bitnet-b1.58-2B-4T
# (config.json's quantization_config: quantization_mode "offline") holds every matrix packed, four values a byte, and
# its scale beside it, as transformers' AutoBitLinear reads them (integrations/bitnet.py of transformers 5.16.1:
# unpack_weights(), and the output multiplied by weight_scale; the form, no line of it): the converter unpacks them
# ("planes"), multiplies them by their scale ("by") and keeps them ternary whatever the file's dtype (the form's
# "kinds": the values are -1, 0 and 1 times the one scale, which the ternary dtype holds as they are). The embedding,
# which is the classifier too, is a table of bfloat16s, and follows the file's dtype.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from convert.families.family import Family, refuse
from convert.families.llama import GGUF_LAYER, GGUF_NAMES, gguf_turned, llama_sources
from convert.families.llama import gguf_config as llama_gguf_config

# the matrices a BitNet holds packed, by their rows in the layout and their names in the original
PACKED: Final[dict[str, str]] = {
    "wq": "self_attn.q_proj",
    "wk": "self_attn.k_proj",
    "wv": "self_attn.v_proj",
    "wo": "self_attn.o_proj",
    "w1": "mlp.gate_proj",
    "w2": "mlp.down_proj",
    "w3": "mlp.up_proj",
}

LAYER_NORMS: Final[tuple[str, ...]] = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.attn_sub_norm.weight",
    "mlp.ffn_sub_norm.weight",
)

GGUF_BITNET_LAYER: Final[dict[str, str]] = {
    **GGUF_LAYER,
    "attn_sub_norm": "self_attn.attn_sub_norm",
    "ffn_sub_norm": "mlp.ffn_sub_norm",
}

PACKED_VALUES_PER_BYTE: Final[int] = 4

TransformStep = tuple[Any, ...]
LayerTransform = Callable[[int], tuple[TransformStep, ...]]
SourceSpec = tuple[str, TransformStep | LayerTransform | None]


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _require_positive_int(config: Mapping[str, Any], key: str) -> int:
    value = config[key]
    if not _is_positive_int(value):
        refuse(f"its {key} ({value!r}) is not a positive integer")
    return value


def bitnet_check(config: Mapping[str, Any]) -> None:
    """T283: what the engine has not of a BitNet: an activation other than the square of a ReLU, biases, and matrices
    other than a file of transformers' AutoBitLinear holds packed with their scales (quantization_mode "online", the
    bfloat16 weights the model rounds as it runs, is no such file; BitLinear divides by its scale where AutoBitLinear
    multiplies; a norm inside every matrix, use_rms_norm, is none of the published model's)."""
    if not isinstance(cast(object, config), Mapping):
        refuse("its config is not a mapping")
    if config.get("hidden_act") != "relu2":
        refuse(f"its activation is {config.get('hidden_act')}, not relu2")
    if config.get("attention_bias") or config.get("mlp_bias"):
        refuse("its layers have biases")
    said = config.get("quantization_config")
    said_map: Mapping[str, Any] = cast(Mapping[str, Any], said) if isinstance(said, Mapping) else {}
    if (
        said_map.get("quant_method") == "bitnet"
        and said_map.get("linear_class", "bitlinear") == "autobitlinear"
        and said_map.get("quantization_mode") == "online"
        and not said_map.get("use_rms_norm")
    ):
        raise ValueError("This is the 16-bit copy of BitNet; this page reads the ternary one (microsoft/bitnet-b1.58-2B-4T).")
    if (
        said_map.get("quant_method") != "bitnet"
        or said_map.get("linear_class", "bitlinear") != "autobitlinear"
        or said_map.get("quantization_mode", "offline") != "offline"
        or said_map.get("use_rms_norm")
    ):
        refuse("its matrices are not the ternary ones of a file of BitNet's packed weights")

    hidden_size: int | None = None
    if "hidden_size" in config:
        hidden_size = _require_positive_int(config, "hidden_size")
        if hidden_size % PACKED_VALUES_PER_BYTE != 0:
            refuse(f"its hidden_size ({hidden_size}) is not divisible by {PACKED_VALUES_PER_BYTE}")

    if "intermediate_size" in config:
        intermediate_size = _require_positive_int(config, "intermediate_size")
        if intermediate_size % PACKED_VALUES_PER_BYTE != 0:
            refuse(f"its intermediate_size ({intermediate_size}) is not divisible by {PACKED_VALUES_PER_BYTE}")

    if "num_hidden_layers" in config:
        _require_positive_int(config, "num_hidden_layers")

    n_heads: int | None = None
    if "num_attention_heads" in config:
        n_heads = _require_positive_int(config, "num_attention_heads")

    n_kv_heads: int | None = None
    if "num_key_value_heads" in config:
        n_kv_heads = _require_positive_int(config, "num_key_value_heads")

    if n_heads is not None and n_kv_heads is not None:
        if n_kv_heads > n_heads or n_heads % n_kv_heads != 0:
            refuse(f"its num_attention_heads ({n_heads}) is not divisible by num_key_value_heads ({n_kv_heads})")

    head_dim: int | None = None
    if "head_dim" in config and config["head_dim"] is not None:
        head_dim = _require_positive_int(config, "head_dim")
    elif hidden_size is not None and n_heads is not None:
        if hidden_size % n_heads != 0:
            refuse(f"its hidden_size ({hidden_size}) is not divisible by num_attention_heads ({n_heads})")
        head_dim = hidden_size // n_heads

    if head_dim is not None:
        if n_heads is not None and (n_heads * head_dim) % PACKED_VALUES_PER_BYTE != 0:
            refuse(f"its query projection rows ({n_heads * head_dim}) are not divisible by {PACKED_VALUES_PER_BYTE}")
        if n_kv_heads is not None and (n_kv_heads * head_dim) % PACKED_VALUES_PER_BYTE != 0:
            refuse(f"its key/value projection rows ({n_kv_heads * head_dim}) are not divisible by {PACKED_VALUES_PER_BYTE}")


def _packed_layer_transform(at: int, *, name: str, then: TransformStep | None) -> tuple[TransformStep, ...]:
    if not _is_non_negative_int(at):
        raise ValueError(f"BitNet layer index must be a non-negative integer, got {at!r}.")
    steps: list[TransformStep] = [("planes",), ("by", f"model.layers.{at}.{name}.weight_scale")]
    if then is not None:
        steps.append(then)
    return tuple(steps)


def bitnet_sources(d: Any, prefix: str, rotary: int) -> dict[str, SourceSpec]:
    """T283: a Llama's (without the biases and the norms of the heads, which a BitNet has not), the two norms more,
    and every matrix unpacked and multiplied by its scale, then (q and k) interleaved as a Llama's are."""
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"BitNet prefix must be a str, got {type(prefix).__name__}.")
    if not _is_non_negative_int(rotary):
        raise ValueError(f"BitNet rotary dimension must be a non-negative integer, got {rotary!r}.")
    if not hasattr(d, "n_heads") or not hasattr(d, "n_kv_heads"):
        raise TypeError("BitNet layout dimensions object must define n_heads and n_kv_heads.")
    if not _is_positive_int(d.n_heads) or not _is_positive_int(d.n_kv_heads):
        raise ValueError(f"BitNet head counts must be positive integers, got n_heads={d.n_heads!r}, n_kv_heads={d.n_kv_heads!r}.")

    layer = "model.layers.{}."
    sources: dict[str, SourceSpec] = {
        name: source
        for name, source in llama_sources(d, prefix, rotary).items()
        if name not in ("bq", "bk", "bv", "q_norm", "k_norm")
    }
    sources.update(
        {
            "rms_att_sub_weight": (layer + "self_attn.attn_sub_norm.weight", None),
            "rms_ffn_sub_weight": (layer + "mlp.ffn_sub_norm.weight", None),
        }
    )
    for row, name in PACKED.items():
        then = sources[row][1]

        def _make_transform(at: int, *, _name: str = name, _then: Any = then) -> tuple[TransformStep, ...]:
            return _packed_layer_transform(at, name=_name, then=_then)

        sources[row] = (layer + name + ".weight", _make_transform)
    return sources


def validate_packed_weights(
    packed: Any,
    expected_shape: tuple[int, int] | None = None,
    *,
    name: str = "weight",
) -> NDArray[np.uint8]:
    """Validate a 2-bit packed BitNet ternary matrix (4 rows per uint8 byte, codes in {0, 1, 2})."""
    if packed is None:
        raise ValueError(f"BitNet tensor {name} is missing.")
    arr = np.asarray(packed)
    if arr.dtype != np.uint8:
        raise ValueError(f"BitNet packed tensor {name} must have dtype uint8, got {arr.dtype}.")
    if arr.ndim != 2:
        raise ValueError(f"BitNet packed tensor {name} must be 2D, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"BitNet packed tensor {name} must be non-empty, got shape {arr.shape}.")

    for plane in range(PACKED_VALUES_PER_BYTE):
        codes = (arr >> np.uint8(2 * plane)) & np.uint8(3)
        if bool(np.any(codes == 3)):
            raise ValueError(f"BitNet packed tensor {name} contains invalid ternary code 3 in plane {plane}.")

    if expected_shape is not None:
        if (
            not isinstance(cast(object, expected_shape), tuple)
            or len(expected_shape) != 2
            or not _is_positive_int(expected_shape[0])
            or not _is_positive_int(expected_shape[1])
        ):
            raise ValueError(f"BitNet expected_shape for {name} must be a pair of positive ints, got {expected_shape!r}.")
        rows, cols = expected_shape
        if rows % PACKED_VALUES_PER_BYTE != 0:
            raise ValueError(f"BitNet expected rows for {name} ({rows}) must be divisible by {PACKED_VALUES_PER_BYTE}.")
        want_packed = (rows // PACKED_VALUES_PER_BYTE, cols)
        if arr.shape != want_packed:
            raise ValueError(f"BitNet packed tensor {name} has shape {arr.shape}, expected {want_packed} for {expected_shape}.")

    return arr


def validate_weight_scale(scale: Any, *, name: str = "weight_scale") -> float:
    """Validate a BitNet per-matrix weight_scale tensor (single finite positive scalar)."""
    if scale is None:
        raise ValueError(f"BitNet scale {name} is missing.")
    if isinstance(scale, bool):
        raise ValueError(f"BitNet scale {name} must be a real number, not bool.")
    arr = np.asarray(scale)
    if arr.dtype == np.bool_ or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"BitNet scale {name} must be numeric, got dtype {arr.dtype}.")
    if arr.size != 1 or arr.ndim > 1:
        raise ValueError(f"BitNet scale {name} must contain exactly one scalar, got shape {arr.shape}.")
    value = float(arr.reshape(()))
    if not math.isfinite(value):
        raise ValueError(f"BitNet scale {name} must be finite, got {value!r}.")
    if value <= 0.0:
        raise ValueError(f"BitNet scale {name} must be positive, got {value!r}.")
    return value


def unpack_ternary_weights(
    packed: Any,
    scale: Any = 1.0,
    *,
    expected_shape: tuple[int, int] | None = None,
    name: str = "weight",
) -> NDArray[np.float32]:
    """Validate and unpack a 2-bit packed BitNet matrix into float32 values in {-scale, 0, +scale}."""
    arr = validate_packed_weights(packed, expected_shape=expected_shape, name=name)
    scale_value = validate_weight_scale(scale, name=f"{name}_scale")
    unpacked = np.concatenate(
        [((arr >> np.uint8(2 * i)) & np.uint8(3)).astype(np.float32) - np.float32(1.0) for i in range(PACKED_VALUES_PER_BYTE)]
    )
    return unpacked * np.float32(scale_value)


def validate_bitnet_layer_tensors(
    tensors: Mapping[str, Any],
    layer: int,
    *,
    expected_shapes: Mapping[str, tuple[int, int]] | None = None,
) -> None:
    """Validate presence, shapes, dtypes, ternary codes, and scales for all tensors in a BitNet layer."""
    if not isinstance(cast(object, tensors), Mapping):
        raise TypeError(f"BitNet tensors must be a mapping, got {type(tensors).__name__}.")
    if not _is_non_negative_int(layer):
        raise ValueError(f"BitNet layer index must be a non-negative integer, got {layer!r}.")

    prefix = f"model.layers.{layer}."
    for norm_suffix in LAYER_NORMS:
        norm_name = prefix + norm_suffix
        if norm_name not in tensors:
            raise ValueError(f"Missing BitNet layer norm tensor: {norm_name}.")
        norm_arr = np.asarray(tensors[norm_name])
        if norm_arr.ndim != 1 or norm_arr.size == 0:
            raise ValueError(f"BitNet norm tensor {norm_name} must be non-empty 1D, got shape {norm_arr.shape}.")
        if norm_arr.dtype == np.bool_ or not (
            np.issubdtype(norm_arr.dtype, np.floating) or np.issubdtype(norm_arr.dtype, np.integer)
        ):
            raise ValueError(f"BitNet norm tensor {norm_name} must be numeric, got dtype {norm_arr.dtype}.")
        if not bool(np.all(np.isfinite(norm_arr))):
            raise ValueError(f"BitNet norm tensor {norm_name} contains non-finite values.")

    for row, proj in PACKED.items():
        weight_name = f"{prefix}{proj}.weight"
        scale_name = f"{prefix}{proj}.weight_scale"
        if weight_name not in tensors:
            raise ValueError(f"Missing BitNet weight tensor: {weight_name}.")
        if scale_name not in tensors:
            raise ValueError(f"Missing BitNet scale tensor: {scale_name}.")
        want_shape = expected_shapes.get(row) if expected_shapes is not None else None
        validate_packed_weights(tensors[weight_name], expected_shape=want_shape, name=weight_name)
        validate_weight_scale(tensors[scale_name], name=scale_name)


def bitnet_kinds(config: Mapping[str, Any]) -> dict[str, str]:
    """Return the per-matrix storage kind mapping (all packed matrices stay ternary)."""
    return dict.fromkeys(PACKED, "ternary")


def bitnet_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """T3061: Read BitNet b1.58 GGUF metadata into normalized HF config keys (relu2 + offline ternary)."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config = dict(llama_gguf_config(key, tensors))
    config["hidden_act"] = "relu2"
    config["quantization_config"] = {
        "quant_method": "bitnet",
        "linear_class": "autobitlinear",
        "quantization_mode": "offline",
        "use_rms_norm": False,
    }
    return config


BITNET: Final[Family] = Family(
    "BitNet",
    "bitnet",
    bitnet_sources,
    bitnet_check,
    free_heads=True,
    scaled=True,
    form={"kinds": bitnet_kinds},
    gguf="bitnet",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", GGUF_BITNET_LAYER),
    gguf_config=bitnet_gguf_config,
    gguf_marks=gguf_turned,
)
