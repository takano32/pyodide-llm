# convert/families/local.py (T640.4, T1522): what the families whose layers are of two kinds, some attending a window of
# the last positions and turning by a base of RoPE of their own (engine/layout.py's local_layers()), read of a
# config.json the same way: a Gemma 3, a Gemma 4 and a Spark-X2.5. Each family's own reading (how its config.json lists
# the kinds, what it takes where nothing is said) stays in its module.
from __future__ import annotations

from collections.abc import Callable, Container, Mapping
from typing import Any, cast

from convert.families.family import f32, positive, refuse

# the two kinds of layers, by config.json's names: one that attends a window of the last positions, and one that
# attends them all
SLIDING: str = "sliding_attention"
FULL: str = "full_attention"

ConfigMapping = Mapping[str, Any]
LocalSpec = dict[str, Any]


def _always_true(_config: ConfigMapping) -> bool:
    return True


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _require_mapping(value: Any, label: str = "config.json") -> ConfigMapping:
    if not isinstance(value, Mapping):
        refuse(f"its {label} is not a JSON object (got {type(value).__name__})")
    return cast(Mapping[str, Any], value)


def _in_allowed(value: Any, allowed: Container[Any]) -> bool:
    if isinstance(allowed, (str, bytes, bytearray)):
        return value == allowed
    try:
        return value in allowed
    except TypeError:
        return False


def by_kind(
    config: ConfigMapping,
    unsaid: Mapping[str, Any] | None = None,
) -> Callable[[str], dict[str, Any]]:
    """config.json's rope_parameters as a dict for each kind of layer (transformers 5 writes one so; normalize() would
    read it as one model's, and find no theta there): a function of the kind, {} for a kind it says nothing of.
    unsaid: what to take where the config.json has neither a rope_parameters nor a rope_theta."""
    cfg = _require_mapping(config)
    if unsaid is not None and not isinstance(cast(object, unsaid), Mapping):
        refuse(f"its default rope_parameters is not a mapping (got {type(unsaid).__name__})")
    raw_rope = cfg.get("rope_parameters")
    rope: Mapping[str, Any] = cast(Mapping[str, Any], raw_rope) if isinstance(raw_rope, Mapping) else {}
    if not rope and unsaid and "rope_theta" not in cfg:
        rope = unsaid

    def lookup(kind: str) -> dict[str, Any]:
        if not isinstance(cast(object, kind), str):
            return {}
        entry = rope.get(kind)
        return dict(cast(Mapping[str, Any], entry)) if isinstance(entry, Mapping) else {}

    return lookup


def rope_type(said: Mapping[str, Any] | None) -> Any:
    if not isinstance(said, Mapping):
        return "default"
    return said.get("rope_type", said.get("type", "default"))


def scaling_of(
    config: ConfigMapping,
    of: Callable[[str], Mapping[str, Any]],
    plain: Mapping[str, Container[Any]] | None = None,
) -> Any:
    """The first kind's RoPE (the full-attention layers', then the others') that is not a plain one (plain: the kinds of
    RoPE taken as plain for each kind of layer, "default" where not said), else config.json's rope_scaling: what
    check_config() refuses where it is anything."""
    cfg = _require_mapping(config)
    if not callable(of):
        refuse("its RoPE parameter accessor is not callable")
    if plain is not None and not isinstance(cast(object, plain), Mapping):
        refuse(f"its plain RoPE kinds map is not a mapping (got {type(plain).__name__})")
    plain_map: Mapping[str, Container[Any]] = plain or {}
    for kind in (FULL, SLIDING):
        raw_entry = of(kind)
        entry: Mapping[str, Any] = raw_entry if isinstance(cast(object, raw_entry), Mapping) else {}
        allowed = plain_map.get(kind, ("default",))
        if not isinstance(cast(object, allowed), Container):
            allowed = ("default",)
        if not _in_allowed(rope_type(entry), allowed):
            return {**entry}
    return cfg.get("rope_scaling")


def without_rope(config: ConfigMapping) -> dict[str, Any]:
    """config.json but for the names of RoPE that a family's reading replaces."""
    cfg = _require_mapping(config)
    return {key: value for key, value in cfg.items() if key not in ("rope_parameters", "rope_scaling")}


def local(config: ConfigMapping) -> LocalSpec | None:
    """The engine's option "local" from a (normalized) config.json: the sliding-attention layers, their window and the
    base RoPE turns them by (engine/layout.py's local_layers()). None for a model without any."""
    cfg = _require_mapping(config)
    raw_types = cfg.get("layer_types")
    if not isinstance(raw_types, (list, tuple)):
        refuse("its config.json has no usable layer_types")
    layers = [layer for layer, kind in enumerate(cast(list[Any] | tuple[Any, ...], raw_types)) if kind == SLIDING]
    if not layers:
        return None
    window = cfg.get("sliding_window")
    if not _is_positive_int(window):
        refuse("its config.json has no usable sliding_window")
    freq = cfg.get("rope_local_base_freq")
    if not positive(freq):
        refuse("its config.json has no usable rope_local_base_freq")
    return {"layers": layers, "window": window, "rope_theta": float(freq)}


def local_options(config: ConfigMapping) -> dict[str, LocalSpec]:
    # the file does not say which layers are local ones (only where there are any)
    said = local(config)
    return {"local": said} if said else {}


def local_check(
    config: ConfigMapping,
    rope: Callable[[ConfigMapping], bool] = _always_true,
) -> None:
    """A config.json that does not say its layers, their window or their bases of RoPE (rope: what else of its RoPE
    must hold, asked after the bases are numbers)."""
    cfg = _require_mapping(config)
    if not callable(rope):
        refuse("its RoPE check callback is not callable")
    n_layers = cfg.get("num_hidden_layers")
    kinds = cfg.get("layer_types")
    if (
        not _is_positive_int(n_layers)
        or not isinstance(kinds, list)
        or len(cast(list[Any], kinds)) != n_layers
        or any(kind not in (SLIDING, FULL) for kind in cast(list[Any], kinds))
    ):
        refuse("its layers are not sliding-attention layers and full-attention layers, one kind for every layer")
    window = cfg.get("sliding_window")
    if SLIDING in kinds and not _is_positive_int(window):
        refuse("its config.json has no usable sliding_window")
    if not positive(cfg.get("rope_theta")) or not positive(cfg.get("rope_local_base_freq")) or not rope(cfg):
        refuse("its config.json has no usable base of RoPE")


def local_agrees(
    own: ConfigMapping,
    config: ConfigMapping,
) -> tuple[str, LocalSpec | None, LocalSpec | None]:
    """What a GGUF and the original's config.json must agree on that no tensor shows: which layers are local ones,
    their window and their base (as the GGUF holds a number)."""

    def said(c: ConfigMapping) -> LocalSpec | None:
        loc = local(c)
        return {**loc, "rope_theta": f32(loc["rope_theta"])} if loc else loc

    return ("sliding-attention layers", said(own), said(config))
