# How the quantized dtypes pack a matrix's rows and unpack them, in NumPy: int8, six bits, ternary and binary. What each of them
# is to a file (its group, its bytes, which of these functions are its own) is engine/dtypes.py's; this file reads
# nothing of the engine.
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is
# derived from two works under the MIT License, whose notice follows: tairov/llama2.py
# (https://github.com/tairov/llama2.py; its LICENSE names no copyright holder) and karpathy/llama2.c
# (https://github.com/karpathy/llama2.c), Copyright (c) 2023 Andrej.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

import math
import numbers
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

MAX_PACKING_ELEMENTS: int = 268_435_456  # 256M elements (~1 GiB float32)
_IntDType = TypeVar("_IntDType", np.int8, np.uint8)

__all__ = [
    "BINARY_GROUP",
    "MAX_PACKING_ELEMENTS",
    "NOT_BINARY",
    "NOT_TERNARY",
    "TERNARY_GROUP",
    "TERNARY_VALUES",
    "binary",
    "group32",
    "halves_of",
    "pack6",
    "pack_binary",
    "pack_ternary",
    "quantize",
    "quantize6",
    "six",
    "ternary",
    "unpack6",
    "unpack_binary",
    "unpack_ternary",
    "unpacked6",
]


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive int, not bool")
    if isinstance(value, numbers.Integral):
        iv = int(value)
    elif isinstance(value, numbers.Real):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be a finite positive integer, got {value!r}")
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}")
    else:
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}")
    if iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _check_element_limit(count: int, name: str) -> None:
    if count > MAX_PACKING_ELEMENTS:
        raise ValueError(
            f"{name} element count ({count}) exceeds MAX_PACKING_ELEMENTS ({MAX_PACKING_ELEMENTS})"
        )


def _as_float32_array(
    values: ArrayLike | None,
    name: str,
    *,
    non_finite_error: str | None = None,
    min_ndim: int = 1,
    require_multiple_of: int | None = None,
    allow_empty: bool = False,
) -> NDArray[np.float32]:
    if values is None or isinstance(values, (str, bytes, bytearray, dict)):
        raise TypeError(f"{name} must be a numeric array, got {type(values).__name__}")
    raw = np.asarray(values)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must have a real numeric dtype, got {raw.dtype}")
    if raw.ndim < min_ndim:
        raise ValueError(f"{name} must have at least {min_ndim} dimension(s), got {raw.ndim}")
    if raw.size == 0 and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    _check_element_limit(raw.size, name)
    with np.errstate(over="ignore"):
        arr: NDArray[np.float32] = raw.astype(np.float32, copy=False)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        if non_finite_error is not None:
            raise ValueError(non_finite_error)
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")
    if require_multiple_of is not None and arr.size % require_multiple_of != 0:
        raise ValueError(f"{name} size ({arr.size}) must be a multiple of {require_multiple_of}")
    return arr


def _as_int_array(
    values: ArrayLike | None,
    name: str,
    *,
    min_val: int,
    max_val: int,
    target_dtype: type[_IntDType],
    require_multiple_of: int | None = None,
    output_scale: int = 1,
    allow_empty: bool = True,
) -> NDArray[_IntDType]:
    if values is None or isinstance(values, (str, bytes, bytearray, dict)):
        raise TypeError(f"{name} must be an integer array, got {type(values).__name__}")
    raw = np.asarray(values)
    if raw.size == 0 and raw.dtype == np.float64 and isinstance(values, (list, tuple)):
        raw = np.empty(raw.shape, dtype=target_dtype)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        if np.issubdtype(raw.dtype, np.floating) and raw.size > 0 and not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} must contain finite integers (no NaN or Inf)")
        raise TypeError(f"{name} must have an integer dtype, got {raw.dtype}")
    if raw.ndim < 1:
        raise ValueError(f"{name} must have at least 1 dimension, got {raw.ndim}")
    if raw.size == 0 and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    _check_element_limit(raw.size * output_scale, name)
    if require_multiple_of is not None and raw.size % require_multiple_of != 0:
        raise ValueError(f"{name} size ({raw.size}) must be a multiple of {require_multiple_of}")
    if raw.size > 0 and raw.dtype != target_dtype:
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < min_val or hi > max_val:
            raise ValueError(f"{name} values must be in [{min_val}, {max_val}], got range [{lo}, {hi}]")
    return raw.astype(target_dtype, copy=False)


# int8 (scripts/quantize.py's): a value is round(x / s) in -127..127 with s the largest |x| of its group over 127, one float32
# scale for every group of a row: 32 values, or the largest power of two below it that divides the row.
def group32(length: int) -> int:
    """The values of a group of an int8 row of this length."""
    n = _require_positive_int(length, "length")
    size = 32
    while n % size:
        size //= 2
    return size


def quantize(values: ArrayLike) -> tuple[NDArray[np.int8], NDArray[np.float32]]:
    """float32 values, whole rows -> (int8 values, float32 scales), one scale per group of the row."""
    arr = _as_float32_array(values, "values", min_ndim=1)
    groups = arr.reshape(-1, group32(arr.shape[-1]))
    scales = (np.abs(groups).max(axis=1) / np.float32(127.0)).astype(np.float32)
    scaled = np.divide(groups, scales[:, None], out=np.zeros_like(groups), where=scales[:, None] > 0)
    return np.clip(np.rint(scaled), -127, 127).astype(np.int8), scales


# T98: int6, six bits a weight. An int6 group is an int8 group whose values are multiples of 4 (-128..124: six
# significant bits) and whose scale is a quarter: the same products as six bits and a whole scale, to the bit (a
# power of two), and everything past the packing is int8. So the kernels widen a group straight into the int8 their
# dot products take, with no offset to take out. A group of 32 takes 24 bytes: the four low bits of the six of
# value j and of value j + 16 share byte j (0..15), and the top two bits of values k, k + 8, k + 16 and k + 24 share
# byte 16 + k (0..7), at bits 0, 2, 4 and 6. Masks and shifts by constants only (kernels/six.ts).


def pack6(values: ArrayLike) -> NDArray[np.uint8]:
    """int8 values that are multiples of 4, groups of 32 (rows of them) -> 24 bytes a group (uint8)."""
    arr = _as_int_array(values, "values", min_val=-128, max_val=124, target_dtype=np.int8, require_multiple_of=32)
    if arr.size > 0 and np.any(arr & 3):
        raise ValueError("pack6 values must be multiples of 4 in [-128, 124]")
    b = (arr.reshape(-1, 32).view(np.uint8) >> 2) & 63  # the six bits
    low = (b[:, :16] & 15) | ((b[:, 16:] & 15) << 4)
    top = b >> 4
    high = top[:, 0:8] | (top[:, 8:16] << 2) | (top[:, 16:24] << 4) | (top[:, 24:32] << 6)
    return np.concatenate([low, high], axis=1).astype(np.uint8, copy=False)


def unpack6(packed: ArrayLike) -> NDArray[np.int8]:
    """24 bytes a group -> the 32 int8 values of it (rows of them), multiples of 4."""
    arr = _as_int_array(
        packed,
        "packed",
        min_val=0,
        max_val=255,
        target_dtype=np.uint8,
        require_multiple_of=24,
        output_scale=2,
    )
    b = arr.reshape(-1, 24)
    low = np.concatenate([b[:, :16] & 15, b[:, :16] >> 4], axis=1)
    top = np.concatenate([(b[:, 16:] >> shift) & 3 for shift in (0, 2, 4, 6)], axis=1)
    return ((low | (top << 4)) << 2).astype(np.uint8).view(np.int8)


def quantize6(values: ArrayLike) -> tuple[NDArray[np.int8], NDArray[np.float32]]:
    """float32 values, whole rows of groups of 32 -> (int8 values, float32 scales) in six bits: v = round(x / s) in
    -32..31 with s = the largest |x| of the group over 31, given as 4 v and s / 4 (see pack6)."""
    arr = _as_float32_array(values, "values", min_ndim=1, require_multiple_of=32)
    groups = arr.reshape(-1, 32)
    scales = (np.abs(groups).max(axis=1) / np.float32(31.0)).astype(np.float32)
    scaled = np.divide(groups, scales[:, None], out=np.zeros_like(groups), where=scales[:, None] > 0)
    six_vals = np.clip(np.rint(scaled), -32, 31).astype(np.int8)
    return (six_vals * 4).astype(np.int8), scales / np.float32(4)


def six(values: ArrayLike) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """float32 values, whole rows of groups of 32 -> (24 bytes a group, float32 scales): quantize6(), packed."""
    quantized, scales = quantize6(values)
    return pack6(quantized), scales


def unpacked6(packed: ArrayLike) -> NDArray[np.int8]:
    """The bytes of an int6 matrix -> its int8 values, one after the other."""
    return unpack6(packed).reshape(-1)


# T230: ternary, two bits a weight. Every weight is -1, 0 or +1 times the scale of its group of 128 along the row (a
# float16 from T533, as the files have it: 34 bytes a group, 36 before): what Prism ML's Ternary Bonsai models are, and how their GGUFs hold them (PQ2_0: two bits a weight;
# PTQ1_0: five weights a byte in base 3). A group takes 32 bytes, in PQ2_0's own order: weight j is the code (weight +
# 1: 0, 1 or 2) in byte j // 4 at bits 2 (j % 4). The kernels multiply the codes as they are (kernels/ternary.ts): a
# shift of sixteen bytes and a mask give every fourth weight of 64, so nothing is widened, and nothing is kept for a
# row besides its weights and scales. The values are exactly the file's (int8 holds 127 times float32(d / 127)).
TERNARY_GROUP: int = 128
# the four weights of every byte, the lowest two bits first
TERNARY_VALUES: NDArray[np.int8] = ((np.arange(256)[:, None] >> (0, 2, 4, 6) & 3) - 1).astype(np.int8)
NOT_TERNARY: str = "These weights are not ternary: a value is neither 0 nor the largest of its group of 128, or its negative."


def pack_ternary(values: ArrayLike) -> NDArray[np.uint8]:
    """int8 values of -1, 0 and 1 -> a byte for every four of them (uint8), the first in the lowest two bits."""
    arr = _as_int_array(values, "values", min_val=-1, max_val=1, target_dtype=np.int8, require_multiple_of=4)
    if arr.size > 0 and (int(arr.min()) < -1 or int(arr.max()) > 1):
        raise ValueError("pack_ternary values must be in {-1, 0, 1}")
    codes = (arr.reshape(-1, 4) + 1).astype(np.uint8)
    return (codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)).astype(np.uint8, copy=False)


def unpack_ternary(packed: ArrayLike) -> NDArray[np.int8]:
    """A byte for every four values -> the int8 values, -1, 0 and 1 (2 for the code a ternary file never has)."""
    arr = _as_int_array(
        packed,
        "packed",
        min_val=0,
        max_val=255,
        target_dtype=np.uint8,
        output_scale=4,
    )
    return TERNARY_VALUES[arr.reshape(-1)].reshape(-1)


def ternary(values: ArrayLike) -> tuple[NDArray[np.uint8], NDArray[np.float16]]:
    """float32 values, whole rows of groups of 128 -> (32 bytes a group, float16 scales): each value's sign, and the
    largest |value| of its group. Nothing is rounded: a value that is neither 0 nor plus or minus that scale is a
    ValueError (the weights of a model that is not ternary, which int8 is for), and so is a scale a float16 does not
    hold (T533: PQ2_0's and PTQ1_0's are float16)."""
    arr = _as_float32_array(
        values,
        "values",
        non_finite_error=NOT_TERNARY,
        min_ndim=1,
        require_multiple_of=TERNARY_GROUP,
    )
    groups = arr.reshape(-1, TERNARY_GROUP)
    scales = np.abs(groups).max(axis=1)
    signs = np.sign(groups)
    if not np.array_equal(signs * scales[:, None], groups):
        raise ValueError(NOT_TERNARY)
    return pack_ternary(signs.astype(np.int8)).reshape(-1, TERNARY_GROUP // 4), halves_of(scales)


def halves_of(scales: ArrayLike) -> NDArray[np.float16]:
    """T533: float32 scales -> the same numbers as float16, or a ValueError (NOT_TERNARY) where one is not a float16's."""
    arr = _as_float32_array(scales, "scales", non_finite_error=NOT_TERNARY, min_ndim=0, allow_empty=True)
    with np.errstate(over="ignore"):
        halves: NDArray[np.float16] = arr.astype(np.float16)
    if not np.array_equal(halves.astype(np.float32), arr):
        raise ValueError(NOT_TERNARY)
    return halves


# T634: binary, one bit a weight. Every weight is -1 or +1 times the scale of its group of 128 along the row (a float16):
# what the 1-bit Bonsai models are, and how their GGUFs hold them (ggml's Q1_0, 18 bytes a group: a float16 and 16 bytes
# of signs), half of what ternary takes for the same weights. A group takes 16 bytes in an order of its own, the one the
# kernels read (kernels/binary.ts): weight 64 h + 4 c + p (h 0 or 1, c 0..15, p 0..3) is bit 4 h + p of byte c, set for
# +1. So a shift and a mask of the sixteen bytes leave the signs of weights 4 c + p of a block of 64 in byte c, the
# planes interleave() lays the activations out in for ternary's kernels, and nothing is widened. The values are exactly
# the file's, as ternary's are: a weight of 0 is refused, but in a group whose scale is 0 (all of it 0, held as +0).
BINARY_GROUP: int = 128
NOT_BINARY: str = "These weights are not binary: a value is not the largest of its group of 128 or its negative."


def pack_binary(values: ArrayLike) -> NDArray[np.uint8]:
    """int8 values of -1 and 1, whole groups of 128 -> 16 bytes a group (uint8), weight 64 h + 4 c + p at bit 4 h + p of
    byte c, set for 1."""
    arr = _as_int_array(
        values,
        "values",
        min_val=-1,
        max_val=1,
        target_dtype=np.int8,
        require_multiple_of=BINARY_GROUP,
    )
    if arr.size > 0 and not np.all((arr == -1) | (arr == 1)):
        raise ValueError("pack_binary values must be strictly in {-1, 1}")
    bits = (arr.reshape(-1, 2, 16, 4) > 0).transpose(0, 2, 1, 3).reshape(-1, 16, 8)
    return np.packbits(bits, axis=-1, bitorder="little").reshape(-1, 16)


def unpack_binary(packed: ArrayLike) -> NDArray[np.int8]:
    """16 bytes a group -> its 128 int8 values, -1 and 1, one after the other."""
    arr = _as_int_array(
        packed,
        "packed",
        min_val=0,
        max_val=255,
        target_dtype=np.uint8,
        require_multiple_of=BINARY_GROUP // 8,
        output_scale=8,
    )
    bits = np.unpackbits(arr.reshape(-1, 16, 1), axis=-1, bitorder="little")
    signs = bits.reshape(-1, 16, 2, 4).transpose(0, 2, 1, 3).reshape(-1).view(np.int8)
    return signs * np.int8(2) - np.int8(1)


def binary(values: ArrayLike) -> tuple[NDArray[np.uint8], NDArray[np.float16]]:
    """float32 values, whole rows of groups of 128 -> (16 bytes a group, float16 scales): each value's sign, and the
    largest |value| of its group. Nothing is rounded: a value that is not plus or minus that scale is a ValueError
    (NOT_BINARY: 0 is one, but where the whole group is), and so is a scale a float16 does not hold."""
    arr = _as_float32_array(
        values,
        "values",
        non_finite_error=NOT_BINARY,
        min_ndim=1,
        require_multiple_of=BINARY_GROUP,
    )
    groups = arr.reshape(-1, BINARY_GROUP)
    scales = np.abs(groups).max(axis=1)
    signs = np.where(groups < 0, np.int8(-1), np.int8(1))
    if not np.array_equal(signs * scales[:, None], groups):
        raise ValueError(NOT_BINARY)
    try:
        return pack_binary(signs), halves_of(scales)
    except ValueError:
        raise ValueError(NOT_BINARY) from None
