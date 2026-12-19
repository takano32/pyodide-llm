"""Shared primitive validation helpers for converter modules.

Kept strictly dependency-free (stdlib only) so both top-level `convert.*`
and `convert.families.*` modules can import it without introducing cycles.
"""

from __future__ import annotations

import math
from typing import TypeGuard

__all__ = [
    "is_finite_number",
    "is_int",
    "is_non_negative_int",
    "is_positive_int",
]


def is_int(value: object) -> TypeGuard[int]:
    """Return True if *value* is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_positive_int(value: object) -> TypeGuard[int]:
    """Return True if *value* is a strictly positive ``int`` (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_non_negative_int(value: object) -> TypeGuard[int]:
    """Return True if *value* is a non-negative ``int`` (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def is_finite_number(value: object) -> TypeGuard[int | float]:
    """Return True if *value* is a finite ``int`` or ``float`` (excluding ``bool``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
