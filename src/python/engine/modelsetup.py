"""Llama initialization helpers, cache/state factories, and option tables (T739, T1651)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from engine.layers import partial_rope, rope, rotate
from engine.layout import FORM, linear_widths
from engine.llama4 import Llama4Config, Llama4KvCache
from engine.mla import CacheDType, MlaCompressedKvCache, MlaConfig
from engine.plan import ATTENTION, Settings
from engine.rwkv7 import Rwkv7Config, Rwkv7State
from engine.stateful_runtime import (
    DEFAULT_STATEFUL_REGISTRY,
    HybridStatefulRuntime,
    StatefulLayerBase,
    StatefulLayerRegistry,
    create_stateful_layer,
)
from engine.tokenizer import BOS, SETTINGS

Float32Array = NDArray[np.float32]

# The KV cache starts with room for this many positions and doubles when a run gets there: a context of 4096
# tokens is 200 MB of cache for llm-jp-3-150m, which a short text should not have to pay for (and WebAssembly
# never gives memory back)
KV_START: Final[int] = 256

# what T52 can leave out, each of them something that already has a fallback
SWITCHES: Final[tuple[str, ...]] = ("kernels", "int8", "relaxed", "sampler", "kv16")

# T108: how many tokens of a prompt forward_many() takes at once: forward.ts's BATCH. The worker cannot answer a
# message (stop, a new model) while one call runs, and a block of 16 keeps that under a second on a 1.5B model.
# T147: forward.ts says how many it takes (promptBlock: more where the GPU takes the prompt)
PROMPT_BLOCK: Final[int] = 16

# Memory & dimension safety bounds against corrupted checkpoint/config metadata
MAX_LAYERS: Final[int] = 4096
MAX_STATE_ELEMENTS: Final[int] = 128 * 1024 * 1024  # 512 MiB float32
MAX_CACHE_ELEMENTS: Final[int] = 256 * 1024 * 1024  # 1 GiB float32 (keys + values)

__all__ = [
    "KV_START",
    "MADE",
    "MAX_CACHE_ELEMENTS",
    "MAX_LAYERS",
    "MAX_STATE_ELEMENTS",
    "OPTIONS",
    "OWN",
    "PLANNED",
    "PROMPT_BLOCK",
    "DEFAULT_STATEFUL_REGISTRY",
    "HybridStatefulRuntime",
    "STATEFUL_LAYERS",
    "StatefulLayerBase",
    "StatefulLayerRegistry",
    "SWITCHES",
    "backend_text",
    "build_stateful_runtime",
    "create_stateful_layer",
    "convolution_states",
    "is_seq2seq_arch",
    "lightning_attn_states",
    "linear_states",
    "llama4_caches",
    "mamba2_states",
    "mla_caches",
    "numpy_caches",
    "numpy_states",
    "reset_seq2seq_caches",
    "rwkv7_states",
    "seq2seq_cross_caches",
    "seq2seq_forced_bos_token_id",
    "suited",
    "switches",
    "turned_by",
    "turned_heads",
]


def _require_mapping(value: Any, label: str) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[Any, Any], value)


def _strict_int(value: Any, label: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{label} must be <= {max_value}, got {value}")
    return value


def _check_element_budget(elements: int, limit: int, label: str) -> None:
    if elements > limit:
        raise ValueError(f"{label} element count ({elements}) exceeds maximum ({limit})")


# The NumPy forward pass's part of each kind of layer that keeps a state (engine/layout.py's Stateful, by its name):
# the method of Llama that takes a token through one such layer, (a, xb) -> what the layer adds to x, and its states,
# (the kind's numbers, how many such layers, dim) -> {the attribute: the array, zero before the first token}. A model
# has them under those names, and follow() clears them at position 0.
def linear_states(linear: Mapping[str, Any], layers: int, dim: int) -> dict[str, Float32Array]:
    """A matrix for every value head, and the last conv - 1 tokens' q, k and v before the convolution (the oldest
    first): of a size the context does not change."""
    _require_mapping(linear, "linear")
    n_layers = _strict_int(layers, "layers", min_value=0, max_value=MAX_LAYERS)
    _strict_int(dim, "dim", min_value=1)
    for key in ("value_heads", "key_dim", "value_dim", "conv"):
        if key not in linear:
            raise KeyError(f"linear config missing required key {key!r}")
    value_heads = _strict_int(linear["value_heads"], "linear['value_heads']", min_value=1)
    key_dim = _strict_int(linear["key_dim"], "linear['key_dim']", min_value=1)
    value_dim = _strict_int(linear["value_dim"], "linear['value_dim']", min_value=1)
    conv = _strict_int(linear["conv"], "linear['conv']", min_value=1)
    qkv_width = _strict_int(linear_widths(linear)[0], "linear_widths(linear)[0]", min_value=1)

    delta_elems = n_layers * value_heads * key_dim * value_dim
    conv_elems = n_layers * (conv - 1) * qkv_width
    _check_element_budget(delta_elems + conv_elems, MAX_STATE_ELEMENTS, "linear_states")

    return {
        "delta_state": np.zeros((n_layers, value_heads, key_dim, value_dim), dtype=np.float32),
        "conv_state": np.zeros((n_layers, conv - 1, qkv_width), dtype=np.float32),
    }


def convolution_states(convolution: Mapping[str, Any], layers: int, dim: int) -> dict[str, Float32Array]:
    """T260: the last taps - 1 tokens' values before the convolution alone (the oldest first)."""
    _require_mapping(convolution, "convolution")
    n_layers = _strict_int(layers, "layers", min_value=0, max_value=MAX_LAYERS)
    hidden = _strict_int(dim, "dim", min_value=1)
    if "taps" not in convolution:
        raise KeyError("convolution config missing required key 'taps'")
    taps = _strict_int(convolution["taps"], "convolution['taps']", min_value=1)

    conv_elems = n_layers * (taps - 1) * hidden
    _check_element_budget(conv_elems, MAX_STATE_ELEMENTS, "convolution_states")
    return {"conv_state": np.zeros((n_layers, taps - 1, hidden), dtype=np.float32)}


def lightning_attn_states(
    lightning_attn: Mapping[str, Any],
    layers: int,
    dim: int,
) -> dict[str, Float32Array]:
    """T3083: Recurrent KV state `(layers, n_heads, d_k, d_v)` for Lightning Attention layers."""
    _require_mapping(lightning_attn, "lightning_attn")
    n_layers = _strict_int(layers, "layers", min_value=0, max_value=MAX_LAYERS)
    _strict_int(dim, "dim", min_value=1)
    for key in ("n_heads", "d_k", "d_v"):
        if key not in lightning_attn:
            raise KeyError(f"lightning_attn config missing required key {key!r}")
    n_heads = _strict_int(lightning_attn["n_heads"], "lightning_attn['n_heads']", min_value=1)
    d_k = _strict_int(lightning_attn["d_k"], "lightning_attn['d_k']", min_value=1)
    d_v = _strict_int(lightning_attn["d_v"], "lightning_attn['d_v']", min_value=1)

    elems = n_layers * n_heads * d_k * d_v
    _check_element_budget(elems, MAX_STATE_ELEMENTS, "lightning_attn_states")
    return {
        "lightning_state": np.zeros((n_layers, n_heads, d_k, d_v), dtype=np.float32),
    }


def _mamba2_cfg_int(
    mamba2: Mapping[str, Any],
    keys: tuple[str, ...],
    label: str,
    *,
    default: int | None = None,
) -> int:
    for key in keys:
        if key in mamba2:
            return _strict_int(mamba2[key], f"mamba2[{key!r}]", min_value=1)
    if default is not None:
        return default
    raise KeyError(f"mamba2 config missing required key {label!r}")


def mamba2_states(
    mamba2: Mapping[str, Any],
    layers: int,
    dim: int,
) -> dict[str, Float32Array]:
    """T3084: Recurrent conv and SSD states for Mamba2 hybrid SSM layers.

    Returns zero-initialized float32 arrays:
    - ``mamba2_conv_state``: ``(layers, max(0, conv_kernel - 1), conv_dim)``
    - ``mamba2_ssm_state``: ``(layers, n_heads, head_dim, state_size)``
    """
    _require_mapping(mamba2, "mamba2")
    n_layers = _strict_int(layers, "layers", min_value=0, max_value=MAX_LAYERS)
    _strict_int(dim, "dim", min_value=1)
    n_heads = _mamba2_cfg_int(mamba2, ("n_heads", "mamba_n_heads", "mamba_num_heads"), "n_heads")
    head_dim = _mamba2_cfg_int(mamba2, ("head_dim", "mamba_d_head", "mamba_head_dim"), "head_dim")
    state_size = _mamba2_cfg_int(mamba2, ("state_size", "mamba_d_state", "ssm_state_size"), "state_size")
    n_groups = _mamba2_cfg_int(mamba2, ("n_groups", "mamba_n_groups", "n_ssm_groups"), "n_groups", default=1)
    conv_kernel = _mamba2_cfg_int(mamba2, ("conv_kernel", "mamba_d_conv", "mamba_conv_kernel"), "conv_kernel", default=4)
    if n_heads % n_groups != 0:
        raise ValueError(f"mamba2 n_heads ({n_heads}) must be divisible by n_groups ({n_groups})")

    d_inner = n_heads * head_dim
    conv_dim = d_inner + 2 * n_groups * state_size
    conv_state_len = max(0, conv_kernel - 1)
    conv_elems = n_layers * conv_state_len * conv_dim
    ssm_elems = n_layers * n_heads * head_dim * state_size
    _check_element_budget(conv_elems + ssm_elems, MAX_STATE_ELEMENTS, "mamba2_states")
    return {
        "mamba2_conv_state": np.zeros((n_layers, conv_state_len, conv_dim), dtype=np.float32),
        "mamba2_ssm_state": np.zeros((n_layers, n_heads, head_dim, state_size), dtype=np.float32),
    }


def mla_caches(
    mla: Mapping[str, Any] | MlaConfig,
    layers: int,
    max_seq_len: int | None = None,
    *,
    dtype: CacheDType | None = None,
) -> dict[str, Any]:
    """T3138.1.1: Allocate compressed latent KV cache ``MlaCompressedKvCache`` for DeepSeek MLA layers."""
    n_layers = _strict_int(layers, "layers", min_value=1, max_value=MAX_LAYERS)
    if isinstance(mla, MlaConfig):
        kv_lora_rank = mla.kv_lora_rank
        qk_rope_head_dim = mla.qk_rope_head_dim
        seq_len = _strict_int(
            max_seq_len if max_seq_len is not None else mla.max_seq_len,
            "max_seq_len",
            min_value=1,
        )
        raw_dtype: Any = dtype if dtype is not None else "float32"
    else:
        _require_mapping(mla, "mla")
        for key in ("kv_lora_rank", "qk_rope_head_dim"):
            if key not in mla:
                raise KeyError(f"mla config missing required key {key!r}")
        kv_lora_rank = _strict_int(mla["kv_lora_rank"], "mla['kv_lora_rank']", min_value=1)
        qk_rope_head_dim = _strict_int(mla["qk_rope_head_dim"], "mla['qk_rope_head_dim']", min_value=2)
        if qk_rope_head_dim % 2 != 0:
            raise ValueError(f"mla['qk_rope_head_dim'] must be even, got {qk_rope_head_dim}")
        raw_seq = max_seq_len if max_seq_len is not None else mla.get("max_seq_len", KV_START)
        seq_len = _strict_int(raw_seq, "max_seq_len", min_value=1)
        raw_dtype = dtype if dtype is not None else mla.get("cache_dtype", mla.get("dtype", "float32"))

    if raw_dtype not in ("float32", "float16"):
        raise ValueError(f"Unsupported MLA cache dtype: {raw_dtype!r}")
    cache_dtype: CacheDType = raw_dtype
    total_elems = n_layers * seq_len * (kv_lora_rank + qk_rope_head_dim)
    _check_element_budget(total_elems, MAX_CACHE_ELEMENTS, "mla_caches")
    return {
        "mla_cache": MlaCompressedKvCache(
            n_layers,
            seq_len,
            kv_lora_rank,
            qk_rope_head_dim,
            dtype=cache_dtype,
        ),
    }


def llama4_caches(
    llama4: Mapping[str, Any] | Llama4Config,
    layers: int | None = None,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """T3138.1.2: Allocate per-layer GQA KV cache ``Llama4KvCache`` for Llama 4 iRoPE/chunked attention."""
    if isinstance(llama4, Llama4Config):
        n_layers = _strict_int(
            layers if layers is not None else llama4.n_layers,
            "layers",
            min_value=1,
            max_value=MAX_LAYERS,
        )
        seq_len = _strict_int(
            max_seq_len if max_seq_len is not None else llama4.max_seq_len,
            "max_seq_len",
            min_value=1,
        )
        n_kv_heads = llama4.n_kv_heads
        head_dim = llama4.head_dim
    else:
        _require_mapping(llama4, "llama4")
        raw_layers = layers if layers is not None else llama4.get("n_layers")
        if raw_layers is None:
            raise KeyError("llama4 config missing required key 'n_layers'")
        n_layers = _strict_int(raw_layers, "layers", min_value=1, max_value=MAX_LAYERS)
        raw_seq = max_seq_len if max_seq_len is not None else llama4.get("max_seq_len", KV_START)
        seq_len = _strict_int(raw_seq, "max_seq_len", min_value=1)
        if "n_kv_heads" in llama4:
            n_kv_heads = _strict_int(llama4["n_kv_heads"], "llama4['n_kv_heads']", min_value=1)
        elif "num_key_value_heads" in llama4:
            n_kv_heads = _strict_int(llama4["num_key_value_heads"], "llama4['num_key_value_heads']", min_value=1)
        else:
            raise KeyError("llama4 config missing required key 'n_kv_heads'")
        if "head_dim" not in llama4:
            raise KeyError("llama4 config missing required key 'head_dim'")
        head_dim = _strict_int(llama4["head_dim"], "llama4['head_dim']", min_value=2)
        if head_dim % 2 != 0:
            raise ValueError(f"llama4['head_dim'] must be even, got {head_dim}")

    total_elems = 2 * n_layers * seq_len * n_kv_heads * head_dim
    _check_element_budget(total_elems, MAX_CACHE_ELEMENTS, "llama4_caches")
    return {
        "llama4_cache": Llama4KvCache(n_layers, seq_len, n_kv_heads, head_dim),
    }


def rwkv7_states(
    rwkv7: Mapping[str, Any] | Rwkv7Config,
    layers: int,
    dim: int,
) -> dict[str, Any]:
    """T3138.1.3: Allocate O(1) constant-memory recurrent state ``Rwkv7State`` for RWKV-7 Goose layers."""
    n_layers = _strict_int(layers, "layers", min_value=0, max_value=MAX_LAYERS)
    hidden = _strict_int(dim, "dim", min_value=1)
    if isinstance(rwkv7, Rwkv7Config):
        n_heads = _strict_int(rwkv7.n_heads, "rwkv7.n_heads", min_value=1)
        head_dim = _strict_int(rwkv7.head_dim, "rwkv7.head_dim", min_value=1)
    else:
        _require_mapping(rwkv7, "rwkv7")
        for key in ("n_heads", "head_dim"):
            if key not in rwkv7:
                raise KeyError(f"rwkv7 config missing required key {key!r}")
        n_heads = _strict_int(rwkv7["n_heads"], "rwkv7['n_heads']", min_value=1)
        head_dim = _strict_int(rwkv7["head_dim"], "rwkv7['head_dim']", min_value=1)
    if n_heads * head_dim != hidden:
        raise ValueError(f"rwkv7 n_heads * head_dim ({n_heads * head_dim}) must match dim ({hidden})")

    elems = n_layers * (2 * hidden + n_heads * head_dim * head_dim)
    _check_element_budget(elems, MAX_STATE_ELEMENTS, "rwkv7_states")
    state = Rwkv7State(n_layers, hidden, n_heads, head_dim)
    return {
        "rwkv7_state": state,
        "rwkv7_att_x_prev": state.att_x_prev,
        "rwkv7_wkv_state": state.wkv_state,
        "rwkv7_ffn_x_prev": state.ffn_x_prev,
    }


def is_seq2seq_arch(model_type: str | None) -> bool:
    """T3085: Return True if ``model_type`` identifies a supported Seq2Seq architecture."""
    if not isinstance(model_type, str) or not model_type.strip():
        return False
    from engine.seq2seq import normalize_architecture

    try:
        normalize_architecture(model_type)
    except ValueError:
        return False
    return True


def _seq2seq_kv_width(seq2seq: Mapping[str, Any]) -> int:
    if "kv_dim" in seq2seq and seq2seq["kv_dim"] is not None:
        return _strict_int(seq2seq["kv_dim"], "seq2seq['kv_dim']", min_value=1)

    num_heads: int | None = None
    for key in ("decoder_attention_heads", "num_heads"):
        if key in seq2seq and seq2seq[key] is not None:
            num_heads = _strict_int(seq2seq[key], f"seq2seq[{key!r}]", min_value=1)
            break

    head_dim: int | None = None
    for key in ("d_kv", "head_dim", "decoder_head_dim"):
        if key in seq2seq and seq2seq[key] is not None:
            head_dim = _strict_int(seq2seq[key], f"seq2seq[{key!r}]", min_value=1)
            break

    if num_heads is not None and head_dim is not None:
        return num_heads * head_dim

    if "d_model" in seq2seq and seq2seq["d_model"] is not None:
        d_model = _strict_int(seq2seq["d_model"], "seq2seq['d_model']", min_value=1)
        if num_heads is not None and d_model % num_heads != 0:
            raise ValueError(f"seq2seq d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        return d_model

    raise KeyError("seq2seq config missing required width keys ('kv_dim', 'd_model', or 'num_heads'+'d_kv')")


def seq2seq_cross_caches(
    seq2seq: Mapping[str, Any],
    layers: int,
    src_len: int = KV_START,
) -> dict[str, Any]:
    """T3085: Allocate Cross-Attention and Self-Attention KV caches for Seq2Seq decoder layers.

    Returns a dictionary containing:
    - ``cross_cache``: empty ``CrossAttentionKVCache`` ready for encoder-to-decoder handoff
    - ``self_cache``: empty ``SelfAttentionKVCache`` for incremental autoregressive decoding
    - ``cross_k`` / ``cross_v``: zero-initialized ``float32`` backing buffers ``(layers, src_len, kv_width)``
    """
    _require_mapping(seq2seq, "seq2seq")
    n_layers = _strict_int(layers, "layers", min_value=0, max_value=MAX_LAYERS)
    n_src = _strict_int(src_len, "src_len", min_value=1)

    from engine.seq2seq import CrossAttentionKVCache, SelfAttentionKVCache, normalize_architecture

    arch = seq2seq.get("arch") or seq2seq.get("model_type")
    if arch is not None:
        if not isinstance(arch, str):
            raise TypeError(f"seq2seq arch must be str, got {type(arch).__name__}")
        normalize_architecture(arch)

    kv_width = _seq2seq_kv_width(seq2seq)
    total_elems = 2 * n_layers * n_src * kv_width
    _check_element_budget(total_elems, MAX_CACHE_ELEMENTS, "seq2seq_cross_caches")

    cross_k = np.zeros((n_layers, n_src, kv_width), dtype=np.float32)
    cross_v = np.zeros((n_layers, n_src, kv_width), dtype=np.float32)
    return {
        "cross_cache": CrossAttentionKVCache(),
        "self_cache": SelfAttentionKVCache(),
        "cross_k": cross_k,
        "cross_v": cross_v,
    }


def reset_seq2seq_caches(caches: Any) -> None:
    """T3085: Reset Cross-Attention and Self-Attention KV caches and zero backing buffers."""
    if caches is None:
        return
    if isinstance(caches, Mapping):
        cache_map = cast(Mapping[str, Any], caches)
        for key in ("cross_cache", "self_cache"):
            obj: Any = cache_map.get(key)
            if obj is not None and callable(getattr(obj, "reset", None)):
                obj.reset()
        for key in ("cross_k", "cross_v"):
            arr: Any = cache_map.get(key)
            if isinstance(arr, np.ndarray):
                cast(NDArray[Any], arr).fill(0.0)
        return
    reset_fn = getattr(caches, "reset", None)
    if callable(reset_fn):
        reset_fn()
        return
    raise TypeError(f"caches must be a mapping or cache object with reset(), got {type(caches).__name__}")


def seq2seq_forced_bos_token_id(
    config: Any,
    *,
    lang: str | None = None,
    forced_bos_token_id: int | None = None,
) -> int | None:
    """T3085: Resolve forced BOS token ID for T5 / BART / NLLB decoding.

    Precedence:
    1. Explicit ``forced_bos_token_id`` override if provided.
    2. ``Seq2SeqConfig`` language code lookup or config default via ``resolve_forced_bos_token_id``.
    3. Mapping or config attribute lookup for ``lang_code_to_id`` / ``forced_bos_token_id``.
    """
    if forced_bos_token_id is not None:
        return _strict_int(forced_bos_token_id, "forced_bos_token_id", min_value=0)
    if lang is not None and (not isinstance(cast(object, lang), str) or not lang.strip()):
        raise ValueError(f"lang must be a non-empty string, got {lang!r}")

    from engine.seq2seq import Seq2SeqConfig, resolve_forced_bos_token_id

    if isinstance(config, Seq2SeqConfig):
        return resolve_forced_bos_token_id(config, lang=lang)

    if isinstance(config, Mapping):
        cfg_map = cast(Mapping[str, Any], config)
        lang_map: Any = cfg_map.get("lang_code_to_id") or {}
        if lang is not None:
            if not isinstance(lang_map, Mapping) or lang not in lang_map:
                known = ", ".join(sorted(str(k) for k in cast(Mapping[Any, Any], lang_map))) if isinstance(lang_map, Mapping) else ""
                raise ValueError(f"Unknown target language code {lang!r} (known: {known}).")
            return _strict_int(cast(Mapping[Any, Any], lang_map)[lang], f"lang_code_to_id[{lang!r}]", min_value=0)
        cfg_bos: Any = cfg_map.get("forced_bos_token_id")
        if cfg_bos is not None:
            return _strict_int(cfg_bos, "config['forced_bos_token_id']", min_value=0)
        return None

    lang_map = getattr(config, "lang_code_to_id", None)
    if lang is not None:
        if not isinstance(lang_map, Mapping) or lang not in lang_map:
            known = ", ".join(sorted(str(k) for k in cast(Mapping[Any, Any], lang_map))) if isinstance(lang_map, Mapping) else ""
            raise ValueError(f"Unknown target language code {lang!r} (known: {known}).")
        return _strict_int(cast(Mapping[Any, Any], lang_map)[lang], f"lang_code_to_id[{lang!r}]", min_value=0)

    cfg_bos = getattr(config, "forced_bos_token_id", None)
    if cfg_bos is not None:
        return _strict_int(cfg_bos, "config.forced_bos_token_id", min_value=0)
    return None


STATEFUL_LAYERS: Final[dict[str, tuple[str, Callable[[Mapping[str, Any], int, int], dict[str, Float32Array]]]]] = {
    "linear": ("linear_attention", linear_states),
    "convolution": ("short_convolution", convolution_states),
}


def turned_heads(
    v: NDArray[Any],
    cos: NDArray[Any] | None,
    sin: NDArray[Any] | None,
    facts: Mapping[str, Any],
    partly: bool,
) -> NDArray[Any]:
    """q or k of an attending layer as its heads, turned by RoPE as the layer's facts say (layer_facts()): not at all
    (T255: a layer RoPE leaves alone, or a model without RoPE), the first "rotary" values of every head (partly: a
    GPT-NeoX's, T331 a Gemma 4's full-attention layers', T342 a Spark's) or the whole of every head (T261: a local
    layer always)."""
    _require_mapping(facts, "facts")
    if not isinstance(cast(object, v), np.ndarray):
        raise TypeError(f"v must be numpy.ndarray, got {type(v).__name__}")
    if v.size == 0:
        raise ValueError("v must be non-empty")
    if not np.all(np.isfinite(v)):
        raise ValueError("v contains non-finite (NaN/Inf) values")
    head = _strict_int(facts.get("head"), "facts['head']", min_value=1)
    if v.size % head != 0:
        raise ValueError(f"v size ({v.size}) is not divisible by head size ({head})")
    if not facts.get("rope"):
        return v.reshape(-1, head)
    if cos is None or sin is None:
        raise ValueError("cos and sin must be provided when facts['rope'] is enabled")
    if not np.all(np.isfinite(cos)) or not np.all(np.isfinite(sin)):
        raise ValueError("cos and sin must contain only finite values")
    if partly and not facts.get("local"):
        rotary = _strict_int(facts.get("rotary"), "facts['rotary']", min_value=1, max_value=head)
        return partial_rope(v.reshape(-1, head), cos, sin, rotary)
    return rope(v, cos, sin)


# T639.8: the stages of making a Llama, each a function of what it is given (the Dims, the facts of its layers), so
# that each can be tried alone
def switches(disable: Iterable[str]) -> tuple[str, ...]:
    """The optimizations to leave out (T52: SWITCHES' names) as a tuple of str: a ValueError for any other name, so
    that a typo never quietly measures the wrong thing."""
    raw_disable = cast(object, disable)
    if isinstance(raw_disable, (str, bytes, bytearray)) or not isinstance(raw_disable, Iterable):
        raise TypeError(f"disable must be an iterable of switch names, got {type(disable).__name__}")
    names = tuple(str(name) for name in disable)
    unnamed = [name for name in names if name not in SWITCHES]
    if unnamed:
        raise ValueError(f"There is no optimization called {unnamed[0]!r}: {', '.join(SWITCHES)}.")
    return names


def suited(dims: Any, quantized: bool) -> bool:
    """Whether the int8 kernels can take the matrices of a model of these numbers (engine/layout.py's Dims): those of
    a quantized file in groups of 32 only (T229: and a linear-attention layer's output matrix, whose rows are as long
    as its value heads together). Those of a file that is not quantized always."""
    widths = (
        _strict_int(dims.dim, "dims.dim", min_value=1),
        _strict_int(dims.q_dim, "dims.q_dim", min_value=1),
        _strict_int(dims.kv_dim, "dims.kv_dim", min_value=1),
        _strict_int(dims.hidden_dim, "dims.hidden_dim", min_value=1),
    )
    return not quantized or (
        all(width % 32 == 0 for width in widths)
        and (dims.linear is None or linear_widths(dims.linear)[2] % 32 == 0)
    )


def turned_by(rotated: Mapping[str, Any] | None) -> Callable[[NDArray[Any]], NDArray[Any]]:
    """What a model's matrices read their input as (T237): the input itself, or, in a rotated basis (rotated_form()'s),
    the input turned by the signs of its width and the block. Of the signs and the block themselves, not of a model: a
    function that held the model would be a cycle of references, and the weights would then stay until a collection."""
    if rotated is None:
        return lambda v: v
    _require_mapping(rotated, "rotated")
    if "signs" not in rotated or "block" not in rotated:
        raise KeyError("rotated config must contain 'signs' and 'block'")
    signs = _require_mapping(rotated["signs"], "rotated['signs']")
    block = _strict_int(rotated["block"], "rotated['block']", min_value=1)

    def _apply(v: NDArray[Any]) -> NDArray[Any]:
        if v.size not in signs:
            raise KeyError(f"no rotation signs registered for width {v.size}")
        return rotate(v, signs[v.size], block)

    return _apply


def numpy_caches(
    dims: Any,
    layers: Sequence[Mapping[str, Any]],
    kv_start: int = KV_START,
) -> tuple[Any, Any]:
    """The keys and the values the NumPy forward pass keeps of a model (its Dims, its layers' facts: layer_facts()),
    room for KV_START positions to begin with: an array for the layers that attend (the linear-attention layers and the
    convolution layers have none), or T331 one for each, of the size of its heads, where they differ or T330 some read
    another's (None for those)."""
    start = _strict_int(kv_start, "kv_start", min_value=1)
    seq_len = _strict_int(dims.seq_len, "dims.seq_len", min_value=1)
    raw_layers = cast(object, layers)
    if isinstance(raw_layers, (str, bytes, bytearray)) or not isinstance(raw_layers, Iterable):
        raise TypeError(f"layers must be an iterable of layer-fact mappings, got {type(layers).__name__}")
    layer_list = [_require_mapping(facts, f"layers[{idx}]") for idx, facts in enumerate(layers)]
    attending = [facts for facts in layer_list if facts.get("kind") == ATTENTION]
    positions = min(start, seq_len)

    if dims.wide is None and dims.sharing is None:
        n_kv_heads = _strict_int(dims.n_kv_heads, "dims.n_kv_heads", min_value=1)
        head_size = _strict_int(dims.head_size, "dims.head_size", min_value=1)
        total_elems = 2 * len(attending) * n_kv_heads * positions * head_size
        _check_element_budget(total_elems, MAX_CACHE_ELEMENTS, "numpy_caches")
        keys = np.zeros((len(attending), n_kv_heads, positions, head_size), dtype=np.float32)
        return keys, np.zeros_like(keys)

    total_elems = 0
    specs: list[tuple[int, int] | None] = []
    for idx, facts in enumerate(attending):
        kept = _strict_int(facts.get("kept"), f"attending[{idx}]['kept']")
        if kept < 0:
            specs.append(None)
            continue
        kv_heads = _strict_int(facts.get("kv_heads"), f"attending[{idx}]['kv_heads']", min_value=1)
        head = _strict_int(facts.get("head"), f"attending[{idx}]['head']", min_value=1)
        total_elems += 2 * kv_heads * positions * head
        specs.append((kv_heads, head))
    _check_element_budget(total_elems, MAX_CACHE_ELEMENTS, "numpy_caches")

    keys_list = [
        None if spec is None else np.zeros((spec[0], positions, spec[1]), dtype=np.float32)
        for spec in specs
    ]
    return keys_list, [None if each is None else np.zeros_like(each) for each in keys_list]


def numpy_states(dims: Any, layers: Sequence[Mapping[str, Any]]) -> tuple[str | None, dict[str, Float32Array]]:
    """(the name of the reference's step of the layers that keep a state, {the attribute: its state}) of a model (its
    Dims, its layers' facts) as STATEFUL_LAYERS has them; (None, {}) of one whose layers all attend."""
    kind = dims.stateful_kind
    if kind is None:
        return None, {}
    if kind not in STATEFUL_LAYERS:
        raise ValueError(f"Unknown stateful layer kind {kind!r}; expected one of {sorted(STATEFUL_LAYERS)}")
    raw_layers = cast(object, layers)
    if isinstance(raw_layers, (str, bytes, bytearray)) or not isinstance(raw_layers, Iterable):
        raise TypeError(f"layers must be an iterable of layer-fact mappings, got {type(layers).__name__}")
    layer_list = [_require_mapping(facts, f"layers[{idx}]") for idx, facts in enumerate(layers)]
    n_layers = _strict_int(dims.n_layers, "dims.n_layers", min_value=0, max_value=MAX_LAYERS)
    attending = sum(facts.get("kind") == ATTENTION for facts in layer_list)
    stateful_count = n_layers - attending
    if stateful_count < 0:
        raise ValueError(f"attending layer count ({attending}) exceeds dims.n_layers ({n_layers})")
    step, states = STATEFUL_LAYERS[kind]
    return step, states(getattr(dims, kind), stateful_count, dims.dim)


def backend_text(backend: str, disable: Iterable[str], kernels: Any) -> str:
    """What the line under an answer says ran it: the forward pass's backend, then the sampling where it is NumPy's
    though there are kernels (or forward.ts) to sample on, then what was left out (disable: switches()'), since the
    line has to say what the numbers are the numbers of."""
    if not isinstance(cast(object, backend), str):
        raise TypeError(f"backend must be str, got {type(backend).__name__}")
    raw_disable = cast(object, disable)
    if isinstance(raw_disable, (str, bytes, bytearray)) or not isinstance(raw_disable, Iterable):
        raise TypeError(f"disable must be an iterable of switch names, got {type(disable).__name__}")
    disabled = tuple(disable)
    text = backend
    if kernels and "sampler" in disabled:
        text += ", NumPy sampling"
    if disabled:
        text += " (without " + ", ".join(name for name in SWITCHES if name in disabled) + ")"
    return text


# T639.1: what a Llama is given besides its two files, by whose it is, each in one table: the form's (engine/layout.py's
# FORM, read by form_of()), the tokenizer's (engine/tokenizer.py's SETTINGS: the Tokenizer has their defaults), the plan's
# (engine/plan.py's Settings, but for what the Llama makes of the others: MADE) and the Llama's own (OWN). A setting that
# is added is a line of one of them and where it is read; a name that is in none of them is refused
MADE: Final[tuple[str, ...]] = ("int8", "kv_start", "tables", "local_tables")
PLANNED: Final[dict[str, Any]] = {
    name: Settings._field_defaults[name] for name in Settings._fields if name not in MADE and name not in FORM
}
OWN: Final[dict[str, Any]] = {
    "dtype": "float32",
    "rope_theta": 10000.0,
    "rope_scaling": None,
    "bos": BOS,
    "add_bos": True,
    "stop_tokens": (BOS,),
    "specials": (),
    "kernels": None,
    "backend": None,
}
OPTIONS: Final[tuple[str, ...]] = (*FORM, *SETTINGS, *PLANNED, *OWN)


def build_stateful_runtime(
    config: Mapping[str, Any],
    *,
    dim: int | None = None,
    n_layers: int | None = None,
    registry: StatefulLayerRegistry = DEFAULT_STATEFUL_REGISTRY,
) -> HybridStatefulRuntime:
    """T3138.3.1: Build a ``HybridStatefulRuntime`` from model config sections.

    Recognizes ``mamba2``, ``linear`` / ``gated_deltanet``, ``rwkv7``, and
    ``convolution`` / ``lfm3_short_conv`` keys in ``config``.
    """
    _require_mapping(config, "config")
    runtime = HybridStatefulRuntime()
    section_map = (
        ("mamba2", "mamba2"),
        ("gated_deltanet", "gated_deltanet"),
        ("linear", "gated_deltanet"),
        ("rwkv7", "rwkv7"),
        ("lfm3_short_conv", "lfm3_short_conv"),
        ("convolution", "lfm3_short_conv"),
    )
    for key, canonical in section_map:
        sub: Any = config.get(key)
        if sub is None or canonical in runtime:
            continue
        sub_layers = cast(Mapping[str, Any], sub).get("n_layers") if isinstance(sub, Mapping) else getattr(sub, "n_layers", None)
        resolved_layers = n_layers if n_layers is not None else (sub_layers if sub_layers is not None else 1)
        layer = create_stateful_layer(canonical, sub, n_layers=resolved_layers, dim=dim, registry=registry)
        runtime.add(canonical, layer)
    return runtime
