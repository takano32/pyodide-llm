# What a family of models is to the converter (T359, hardened in T1513): one record of all that differs between one
# model_type of config.json and another, which convert/config.py, plan.py, gguf.py and conversion.py look up and ask,
# instead of comparing names themselves. And what of a config.json every family reads the same way.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple, NoReturn, TypeGuard, TypeVar, cast

import numpy as np
from engine.layout import PARTLY, layout_of

_T = TypeVar("_T")

ConfigDict = dict[str, Any]
ConfigMapping = Mapping[str, Any]
FormSpecs = Mapping[str, Callable[[ConfigDict], Any]]


def refuse(reason: str) -> NoReturn:
    """ValueError, in words for the visitor: this config.json describes no model the engine can run."""
    raw_reason = cast(object, reason)
    message = raw_reason if isinstance(raw_reason, str) and raw_reason.strip() else "invalid configuration"
    raise ValueError(f"This model cannot be converted: {message}.")


def finite(value: object) -> TypeGuard[int | float]:
    """A number of config.json that is one: an int or a float (not a bool), finite."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def positive(value: object) -> TypeGuard[int | float]:
    """A finite number of config.json above 0."""
    return finite(value) and value > 0


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def head_size(config: ConfigMapping) -> int:
    """The size of an attention head: config.json's head_dim where it says one (Qwen3 0.6B: 128 in a dim of 1024,
    T124), else dim / heads. "head_dim": null says as much as no head_dim at all (cyberagent/CAT-Translate-7b)."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"config must be a mapping, got {type(config).__name__}")
    head_dim = config.get("head_dim")
    if head_dim is not None:
        if not _is_positive_int(head_dim):
            refuse(f"head_dim must be a positive integer, got {head_dim!r}")
        return head_dim
    if config.get("q_lora_rank") is None:
        nope = config.get("qk_nope_head_dim")
        rope = config.get("qk_rope_head_dim")
        if _is_positive_int(nope) and _is_positive_int(rope):
            return nope + rope
    hidden = config.get("hidden_size")
    if not _is_positive_int(hidden):
        refuse(f"hidden_size must be a positive integer, got {hidden!r}")
    heads = config.get("num_attention_heads")
    if not _is_positive_int(heads):
        refuse(f"num_attention_heads must be a positive integer, got {heads!r}")
    size = hidden // heads
    if size <= 0:
        refuse(f"hidden_size ({hidden}) must be at least num_attention_heads ({heads})")
    return size


def rotary_dim(config: ConfigMapping) -> int:
    """How many of each head's values GPT-NeoX rotates (rotary_pct of them, an even number), and Qwen3.5 (T229: its
    partial_rotary_factor, which normalize() gives the same name)."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"config must be a mapping, got {type(config).__name__}")
    raw_pct = config.get("rotary_pct", 1.0)
    pct: object = 1.0 if raw_pct is None else raw_pct
    if not finite(pct) or pct < 0.0 or pct > 1.0:
        refuse(f"rotary_pct must be a finite number in [0, 1], got {raw_pct!r}")
    return int(head_size(config) * float(pct)) // 2 * 2


def yarn(config: ConfigMapping) -> dict[str, Any] | None:
    """What a config.json whose RoPE scaling is yarn says of it besides its kind (T235), else None."""
    if not isinstance(cast(object, config), Mapping):
        refuse(f"config must be a mapping, got {type(config).__name__}")
    scaling = config.get("rope_scaling")
    if scaling is None:
        return None
    if not isinstance(scaling, Mapping):
        refuse(f"rope_scaling must be a mapping or null, got {type(scaling).__name__}")
    scaling_map = cast(Mapping[Any, Any], scaling)
    if scaling_map.get("rope_type", scaling_map.get("type")) != "yarn":
        return None
    return {
        str(key): value
        for key, value in scaling_map.items()
        if key not in ("rope_type", "type") and value is not None
    }


def f32(value: int | float | np.integer[Any] | np.floating[Any]) -> float:
    """A number as a GGUF holds it, for a comparison with config.json's."""
    raw_value = cast(object, value)
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, np.integer, np.floating)):
        refuse(f"expected a finite real number for float32 conversion, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        refuse(f"expected a finite real number for float32 conversion, got {value!r}")
    with np.errstate(over="ignore"):
        narrowed = float(np.float32(numeric))
    if not math.isfinite(narrowed):
        refuse(f"number overflows float32 range: {value!r}")
    return narrowed


def same(config: _T) -> _T:
    return config


def nothing(config: Any) -> dict[str, Any]:
    return {}


def _empty_prefix(source: Any) -> str:
    return ""


def _unit_scale(config: Any) -> float:
    return 1.0


def _no_agrees(own: Any, config: Any) -> list[tuple[str, Any, Any]]:
    return []


class Family(NamedTuple):
    """A family of models, by what the shared flow asks of it. A family that is another but for a few of these is
    that one's record with those replaced (a Granite is LLAMA._replace(...)): no class, and nothing to write for what
    it shares. Where a function is given a config, it is the normalize()d one unless said otherwise."""
    # how a refusal names it
    title: str
    # the layout of its file and its forward pass (engine/layout.py's FORM: "arch")
    arch: str
    # (d, prefix, rotary) -> what each row of the layout is made of, by the row's name: (the Hugging Face tensor's
    # name, with {} for the layer where the row is a stack; the transform, convert/plan.py's transformed(), or (T341)
    # of a stack a function of the layer's number that gives that layer's). d: the layout's Dims, prefix: what prefix()
    # said, rotary: how many values of a head RoPE turns (0 unless partly)
    sources: Callable[..., Any]
    # (config): refuses what the engine has not for this family, after the checks every family has (check_config())
    check: Callable[..., Any]
    # config.json says this model_type and normalize() gives it another (a Mistral is a "llama" from there on):
    # check_config() takes no config under this name
    renamed: bool = False
    # normalize(): before and after the names of RoPE that every family shares are read (rope_parameters). before
    # may give the config another model_type, whose family's after is then the one that runs
    before: Callable[..., Any] = same
    after: Callable[..., Any] = same
    # the keys of the checkpoint's form that only this family says (FORM's "linear", "convolution"), each with the
    # function of the config that makes it
    form: FormSpecs = MappingProxyType({})
    # (source) -> the keys of the checkpoint's form that this family's file says by the tensors it has (T369: a Llama's
    # "bias" and "qk_norm", rows its layout has or has not). A family whose layout always has them, or never, says
    # nothing: its form keeps FORM's value, whatever names its source happens to hold
    found: Callable[..., dict[str, Any]] = nothing
    # (config) -> the engine's options that only this family says, where it says any
    options: Callable[..., dict[str, Any]] = nothing
    # (source) -> what stands in front of its tensors' names, where that depends on the file
    prefix: Callable[..., str] = _empty_prefix
    # (config) -> what the conversion multiplies q by (T253: a Granite's scores)
    scale: Callable[..., float] = _unit_scale
    # the classifier's name in a source, where it has one of its own
    classifier: str = "lm_head.weight"
    # a head may be of another size than dim / heads (q and o are matrices of their own, T124)
    free_heads: bool = False
    # its RoPE may be scaled (the kinds the tables know: Llama 3's, linear, yarn)
    scaled: bool = False
    # (T258) the kinds of RoPE scaling it may have where it is scaled: a Phi-3's longrope alone (transformers' Phi3Config
    # refuses any other), whose numbers its own check() holds
    scalings: tuple[str, ...] = ("llama3", "linear", "yarn")
    # (config) -> how many values of each layer's heads RoPE turns, a number for every layer (a tuple), where the layers
    # differ in it: what sources() is handed as its rotary in place of the one number (T341: a Spark-X2.5's local
    # layers turn the whole head, the others a quarter of it). None: every layer the same
    turns: Callable[..., Any] | None = None
    # ---- a GGUF of it (None: llama.cpp has no architecture of this name; a Mistral's says "llama")
    gguf: str | None = None
    # llama.cpp's names by Hugging Face's: (the tensors outside the layers, where a layer's go, the layer's names)
    gguf_names: Any = None
    # (key, tensors) -> config.json as the GGUF's metadata says it, by the names normalize() reads. key(name,
    # default): the value of "<architecture>.<name>"
    gguf_config: Callable[..., Any] | None = None
    # (config, as gguf_config made it) -> what llama.cpp stores of this family otherwise than Hugging Face (T640.3),
    # as {llama.cpp's name of a tensor: {mark: value}}: a name of gguf_names' outside the layers, or a layer's all
    # after "blk.<layer>." (attn_q.weight, a Qwen3.5's ssm_a). convert/gguf.py's MARKS says what each mark puts in the
    # tensor's entry of the header (gguf_model()). {}: a family whose tensors a GGUF holds as Hugging Face does
    gguf_marks: Callable[..., dict[str, Any]] = nothing
    # (config) -> the rope_freqs table llama.cpp writes of this family's RoPE, where it writes one that is not a Llama
    # 3's scaling (T529: a Gemma 4's proportional RoPE, the pairs that do not turn divided by 1e30). The table is then
    # held to this as it streams past, whether or not the GGUF has the original's config.json beside it
    gguf_rope_freqs: Callable[..., Any] | None = None
    # (config, header, which) -> the cos (which 0) or sin (1) RoPE table of a float32 or float16 file, where the
    # family's is not the one convert/plan.py's rope_table() makes (T331: a Gemma 4's, of its wide heads)
    table: Callable[..., Any] | None = None
    # (own, config) -> what a GGUF and the original's config.json must agree on besides what every family's must
    # (gguf_agrees()), as (what, the GGUF's, the original's): the numbers of this family that no tensor shows
    agrees: Callable[..., list[tuple[str, Any, Any]]] = _no_agrees

    # ---- (T392) what the layout of its forward pass says, read of the engine's table (engine/layout.py's LAYOUTS),
    # which every family of an arch shares: not a second copy here
    @property
    def fixed_context(self) -> bool:
        """The context is the config's whatever is asked for (a table of learned positions has exactly that many rows)."""
        return layout_of(self.arch).rope is None

    @property
    def rotatable(self) -> bool:
        """Its matrices may be in a rotated basis (T237)."""
        return bool(layout_of(self.arch).rotatable)

    @property
    def rms_norm(self) -> bool:
        """Its norms are RMSNorms, whose epsilon the options say where it is not the engine's (T124)."""
        return not layout_of(self.arch).layer_norm

    @property
    def partly(self) -> bool:
        """RoPE turns part of each head only: the options say how much ("rotary"). Not a Gemma 4's proportional RoPE
        (PROPORTIONAL: the engine's Llama.partly counts it too), whose turns are the family's turns()."""
        return bool(layout_of(self.arch).rope == PARTLY)
