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
import numpy as np


# int8 (scripts/quantize.py's): a value is round(x / s) in -127..127 with s the largest |x| of its group over 127, one float32
# scale for every group of a row: 32 values, or the largest power of two below it that divides the row.
def group32(length):
    """The values of a group of an int8 row of this length."""
    size = 32
    while length % size:
        size //= 2
    return size


def quantize(values):
    """float32 values, whole rows -> (int8 values, float32 scales), one scale per group of the row."""
    groups = np.asarray(values, dtype=np.float32).reshape(-1, group32(values.shape[-1]))
    scales = (np.abs(groups).max(axis=1) / np.float32(127.0)).astype(np.float32)
    scaled = np.divide(groups, scales[:, None], out=np.zeros_like(groups), where=scales[:, None] > 0)
    return np.clip(np.rint(scaled), -127, 127).astype(np.int8), scales


# T98: int6, six bits a weight. An int6 group is an int8 group whose values are multiples of 4 (-128..124: six
# significant bits) and whose scale is a quarter: the same products as six bits and a whole scale, to the bit (a
# power of two), and everything past the packing is int8. So the kernels widen a group straight into the int8 their
# dot products take, with no offset to take out. A group of 32 takes 24 bytes: the four low bits of the six of
# value j and of value j + 16 share byte j (0..15), and the top two bits of values k, k + 8, k + 16 and k + 24 share
# byte 16 + k (0..7), at bits 0, 2, 4 and 6. Masks and shifts by constants only (kernels/six.ts).


def pack6(values):
    """int8 values that are multiples of 4, groups of 32 (rows of them) -> 24 bytes a group (uint8)."""
    b = (np.asarray(values, dtype=np.int8).reshape(-1, 32).view(np.uint8) >> 2) & 63  # the six bits
    low = (b[:, :16] & 15) | ((b[:, 16:] & 15) << 4)
    top = b >> 4
    high = top[:, 0:8] | (top[:, 8:16] << 2) | (top[:, 16:24] << 4) | (top[:, 24:32] << 6)
    return np.concatenate([low, high], axis=1)


def unpack6(packed):
    """24 bytes a group -> the 32 int8 values of it (rows of them), multiples of 4."""
    b = np.asarray(packed, dtype=np.uint8).reshape(-1, 24)
    low = np.concatenate([b[:, :16] & 15, b[:, :16] >> 4], axis=1)
    top = np.concatenate([(b[:, 16:] >> shift) & 3 for shift in (0, 2, 4, 6)], axis=1)
    return ((low | (top << 4)) << 2).astype(np.uint8).view(np.int8)


def quantize6(values):
    """float32 values, whole rows of groups of 32 -> (int8 values, float32 scales) in six bits: v = round(x / s) in
    -32..31 with s = the largest |x| of the group over 31, given as 4 v and s / 4 (see pack6)."""
    groups = np.asarray(values, dtype=np.float32).reshape(-1, 32)
    scales = (np.abs(groups).max(axis=1) / np.float32(31.0)).astype(np.float32)
    scaled = np.divide(groups, scales[:, None], out=np.zeros_like(groups), where=scales[:, None] > 0)
    six = np.clip(np.rint(scaled), -32, 31).astype(np.int8)
    return (six * 4).astype(np.int8), scales / np.float32(4)


def six(values):
    """float32 values, whole rows of groups of 32 -> (24 bytes a group, float32 scales): quantize6(), packed."""
    quantized, scales = quantize6(values)
    return pack6(quantized), scales


def unpacked6(packed):
    """The bytes of an int6 matrix -> its int8 values, one after the other."""
    return unpack6(packed).reshape(-1)


# T230: ternary, two bits a weight. Every weight is -1, 0 or +1 times the scale of its group of 128 along the row (a
# float16 from T533, as the files have it: 34 bytes a group, 36 before): what Prism ML's Ternary Bonsai models are, and how their GGUFs hold them (PQ2_0: two bits a weight;
# PTQ1_0: five weights a byte in base 3). A group takes 32 bytes, in PQ2_0's own order: weight j is the code (weight +
# 1: 0, 1 or 2) in byte j // 4 at bits 2 (j % 4). The kernels multiply the codes as they are (kernels/ternary.ts): a
# shift of sixteen bytes and a mask give every fourth weight of 64, so nothing is widened, and nothing is kept for a
# row besides its weights and scales. The values are exactly the file's (int8 holds 127 times float32(d / 127)).
TERNARY_GROUP = 128
# the four weights of every byte, the lowest two bits first
TERNARY_VALUES = ((np.arange(256)[:, None] >> (0, 2, 4, 6) & 3) - 1).astype(np.int8)
NOT_TERNARY = "These weights are not ternary: a value is neither 0 nor the largest of its group of 128, or its negative."


def pack_ternary(values):
    """int8 values of -1, 0 and 1 -> a byte for every four of them (uint8), the first in the lowest two bits."""
    codes = (np.asarray(values, dtype=np.int8).reshape(-1, 4) + 1).astype(np.uint8)
    return codes[:, 0] | codes[:, 1] << 2 | codes[:, 2] << 4 | codes[:, 3] << 6


def unpack_ternary(packed):
    """A byte for every four values -> the int8 values, -1, 0 and 1 (2 for the code a ternary file never has)."""
    return TERNARY_VALUES[np.asarray(packed, dtype=np.uint8).reshape(-1)].reshape(-1)


def ternary(values):
    """float32 values, whole rows of groups of 128 -> (32 bytes a group, float16 scales): each value's sign, and the
    largest |value| of its group. Nothing is rounded: a value that is neither 0 nor plus or minus that scale is a
    ValueError (the weights of a model that is not ternary, which int8 is for), and so is a scale a float16 does not
    hold (T533: PQ2_0's and PTQ1_0's are float16)."""
    groups = np.asarray(values, dtype=np.float32).reshape(-1, TERNARY_GROUP)
    scales = np.abs(groups).max(axis=1)
    signs = np.sign(groups)
    if not np.array_equal(signs * scales[:, None], groups):
        raise ValueError(NOT_TERNARY)
    return pack_ternary(signs.astype(np.int8)).reshape(-1, TERNARY_GROUP // 4), halves_of(scales)


def halves_of(scales):
    """T533: float32 scales -> the same numbers as float16, or a ValueError (NOT_TERNARY) where one is not a float16's."""
    with np.errstate(over="ignore"):
        halves = np.asarray(scales, dtype=np.float32).astype(np.float16)
    if not np.array_equal(halves.astype(np.float32), scales):
        raise ValueError(NOT_TERNARY)
    return halves



# T634: binary, one bit a weight. Every weight is -1 or +1 times the scale of its group of 128 along the row (a float16):
# what the 1-bit Bonsai models are, and how their GGUFs hold them (ggml's Q1_0, 18 bytes a group: a float16 and 16 bytes
# of signs), half of what ternary takes for the same weights. A group takes 16 bytes in an order of its own, the one the
# kernels read (kernels/binary.ts): weight 64 h + 4 c + p (h 0 or 1, c 0..15, p 0..3) is bit 4 h + p of byte c, set for
# +1. So a shift and a mask of the sixteen bytes leave the signs of weights 4 c + p of a block of 64 in byte c, the
# planes interleave() lays the activations out in for ternary's kernels, and nothing is widened. The values are exactly
# the file's, as ternary's are: a weight of 0 is refused, but in a group whose scale is 0 (all of it 0, held as +0).
BINARY_GROUP = 128
NOT_BINARY = "These weights are not binary: a value is not the largest of its group of 128 or its negative."


def pack_binary(values):
    """int8 values of -1 and 1, whole groups of 128 -> 16 bytes a group (uint8), weight 64 h + 4 c + p at bit 4 h + p of
    byte c, set for 1."""
    bits = (np.asarray(values, dtype=np.int8).reshape(-1, 2, 16, 4) > 0).transpose(0, 2, 1, 3).reshape(-1, 16, 8)
    return np.packbits(bits, axis=-1, bitorder="little").reshape(-1, 16)


def unpack_binary(packed):
    """16 bytes a group -> its 128 int8 values, -1 and 1, one after the other."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8).reshape(-1, 16, 1), axis=-1, bitorder="little")
    signs = bits.reshape(-1, 16, 2, 4).transpose(0, 2, 1, 3).reshape(-1).view(np.int8)
    return signs * np.int8(2) - np.int8(1)


def binary(values):
    """float32 values, whole rows of groups of 128 -> (16 bytes a group, float16 scales): each value's sign, and the
    largest |value| of its group. Nothing is rounded: a value that is not plus or minus that scale is a ValueError
    (NOT_BINARY: 0 is one, but where the whole group is), and so is a scale a float16 does not hold."""
    groups = np.asarray(values, dtype=np.float32).reshape(-1, BINARY_GROUP)
    scales = np.abs(groups).max(axis=1)
    signs = np.where(groups < 0, np.int8(-1), np.int8(1))
    if not np.array_equal(signs * scales[:, None], groups):
        raise ValueError(NOT_BINARY)
    try:
        return pack_binary(signs), halves_of(scales)
    except ValueError:
        raise ValueError(NOT_BINARY) from None
