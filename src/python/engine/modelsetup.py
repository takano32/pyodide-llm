"""Llama initialization helpers, cache/state factories, and option tables (T739, T1651)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from engine.layers import partial_rope, rope, rotate
from engine.layout import FORM, linear_widths
from engine.plan import ATTENTION, Settings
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
    "STATEFUL_LAYERS",
    "SWITCHES",
    "backend_text",
    "convolution_states",
    "linear_states",
    "numpy_caches",
    "numpy_states",
    "suited",
    "switches",
    "turned_by",
    "turned_heads",
]


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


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


STATEFUL_LAYERS: Final[dict[str, tuple[str, Callable[[Mapping[str, Any], int, int], dict[str, Float32Array]]]]] = {
    "linear": ("linear_attention", linear_states),
    "convolution": ("short_convolution", convolution_states),
}


def turned_heads(
    v: np.ndarray,
    cos: np.ndarray | None,
    sin: np.ndarray | None,
    facts: Mapping[str, Any],
    partly: bool,
) -> np.ndarray:
    """q or k of an attending layer as its heads, turned by RoPE as the layer's facts say (layer_facts()): not at all
    (T255: a layer RoPE leaves alone, or a model without RoPE), the first "rotary" values of every head (partly: a
    GPT-NeoX's, T331 a Gemma 4's full-attention layers', T342 a Spark's) or the whole of every head (T261: a local
    layer always)."""
    _require_mapping(facts, "facts")
    if not isinstance(v, np.ndarray):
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
    if isinstance(disable, (str, bytes, bytearray)) or not isinstance(disable, Iterable):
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


def turned_by(rotated: Mapping[str, Any] | None) -> Callable[[np.ndarray], np.ndarray]:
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

    def _apply(v: np.ndarray) -> np.ndarray:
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
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Iterable):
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
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Iterable):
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
    if not isinstance(backend, str):
        raise TypeError(f"backend must be str, got {type(backend).__name__}")
    if isinstance(disable, (str, bytes, bytearray)) or not isinstance(disable, Iterable):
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
