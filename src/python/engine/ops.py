"""T3132: Unified activation and math ops facade for ``engine``.

Re-exports core activations (`silu`, `gelu`, `gelu_erf`, `quick_gelu`, `relu2`, `xielu`)
and attention bias helpers (`alibi_slopes`, `alibi_bias`), plus `resolve_activation()`
for string-to-callable dispatch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from numpy.typing import NDArray

from engine.classic_ops import (
    DEFAULT_ALIBI_BIAS_MAX,
    DEFAULT_XIELU_ALPHA_N,
    DEFAULT_XIELU_ALPHA_P,
    DEFAULT_XIELU_BETA,
    DEFAULT_XIELU_EPS,
    QUICK_GELU_SCALE,
    alibi_bias,
    alibi_slopes,
    quick_gelu,
    relu2,
    xielu,
)
from engine.layers import gelu, gelu_erf, silu

__all__ = [
    "ACTIVATIONS",
    "DEFAULT_ALIBI_BIAS_MAX",
    "DEFAULT_XIELU_ALPHA_N",
    "DEFAULT_XIELU_ALPHA_P",
    "DEFAULT_XIELU_BETA",
    "DEFAULT_XIELU_EPS",
    "QUICK_GELU_SCALE",
    "alibi_bias",
    "alibi_slopes",
    "gelu",
    "gelu_erf",
    "quick_gelu",
    "relu2",
    "resolve_activation",
    "silu",
    "xielu",
]

ACTIVATIONS: dict[str, Callable[[Any], NDArray[Any]]] = {
    "silu": silu,
    "swish": silu,
    "gelu": gelu,
    "gelu_new": gelu,
    "gelu_pytorch_tanh": gelu,
    "gelu_erf": gelu_erf,
    "quick_gelu": quick_gelu,
    "relu2": relu2,
    "xielu": xielu,
}


def resolve_activation(
    activation: str | Callable[[Any], NDArray[Any]],
    *,
    xielu_params: Mapping[str, float] | None = None,
) -> Callable[[Any], NDArray[Any]]:
    """Resolve an activation name or callable into a callable float32 activation function."""
    if callable(activation):
        return activation
    key = str(activation).strip().lower()
    if key == "xielu" and xielu_params:
        params = dict(xielu_params)
        return lambda v, _p=params: xielu(v, **_p)
    if key not in ACTIVATIONS:
        known = ", ".join(sorted(ACTIVATIONS))
        raise ValueError(f"Unknown activation {activation!r} (known: {known})")
    return ACTIVATIONS[key]
