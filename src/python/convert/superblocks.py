# llama.cpp's K- and i-quantized types read to float32 (T362): Q2_K, Q4_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
# IQ3_S and IQ4_XS, the ten a GGUF of Underdog Saluki 27B is made of, and (T505.1) Q3_K, Q5_K and Q6_K, the rest of the K
# types, which a Q4_K_M file has too. Every one of them holds 256 weights to a block (a
# "super-block"), with a float16 scale d of the block and small integer scales of its groups of 16 or 32: a weight is
# d times its group's integer times a small integer of its own, which the i-quantized types look up 8 or 4 at a time in
# a codebook (convert/grids.py) and give a sign.
#
# The forms are those of the block_* structs of ggml/src/ggml-common.h and of the dequantize_row_* functions of
# ggml/src/ggml-quants.c of llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors; no line of them is copied here:
# the readers are NumPy's, written from the forms) at the commit 4413a192410fad1f054e9216114087a3e01527a0 of
# https://github.com/ggml-org/llama.cpp. tests/lib/fork_readers.py holds each reader to that C, to the bit;
# docs/notes/t361-saluki-2026-10-13.md has the forms in a table, and how a real file's rows were held to the original
# model's.
#
# Every product below is exact in float32 (a float16's 11 bits times integers of a few bits), so the order of the
# products does not matter to the value; it is llama.cpp's all the same, which settles the sign of a zero. The one
# rounding is the subtraction of the two K types.
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Buffer

import numpy as np
from numpy.typing import NDArray

from convert.grids import IQ4NL, grid

VALUES = 256  # the weights of a super-block, whatever the type
# how many blocks are read at once: what is in between (the indices, the looked-up values) stays a few megabytes
AT_ONCE = 2048
# the eighth sign of a group of 8 is not stored where the signs take 7 bits: the number of minus signs is even
# (llama.cpp's ksigns_iq2xs, which is this formula)
SEVEN = np.array([i | (bin(i).count("1") & 1) << 7 for i in range(128)], dtype=np.uint8)
BITS = (1 << np.arange(8)).astype(np.uint8)
EIGHTH = np.float32(0.125)  # IQ1's shift of a group's values
SHIFTS = {step: (step * np.arange(4)).astype(np.uint32) for step in (2, 3, 7)}


def halves(raw: NDArray[Any]) -> NDArray[Any]:
    """Little-endian float16 as float32."""
    return np.ascontiguousarray(raw).view("<f2").astype(np.float32)


def words(raw: NDArray[Any], size: int) -> NDArray[Any]:
    """Little-endian unsigned integers of size bytes."""
    return np.ascontiguousarray(raw).view(f"<u{size}")


def signs(held: NDArray[Any]) -> NDArray[Any]:
    """A byte of signs -> its 8 factors: bit j set is a minus for the j-th value."""
    return np.where(held[..., None] & BITS, np.float32(-1), np.float32(1))


def nibbles(held: NDArray[Any]) -> NDArray[Any]:
    """(blocks, n) bytes -> (blocks, 2 n): the low four bits of a byte, then its high four."""
    return np.stack([held & 15, held >> 4], axis=2).reshape(len(held), -1)


def odd(scale: NDArray[Any]) -> NDArray[Any]:
    """2 s + 1 of a group's integer scale s, float32."""
    return (2 * scale.astype(np.int32) + 1).astype(np.float32)


def q2_k(b: NDArray[Any]) -> NDArray[Any]:
    """84 bytes: scales[16], qs[64], d, dmin. A group of 16 has a byte of scales: the low four bits its scale sc, the
    high four its minimum m, and a weight is d sc q - dmin m for its two bits q. The weights are not in the order of
    the bytes: a block is two halves of 128, and of a half's 32 bytes, bits 2 s and 2 s + 1 of byte b are weight
    32 s + b of the half."""
    n = len(b)
    scales, d, least = b[:, :16], halves(b[:, 80:82]), halves(b[:, 82:84])
    q = (b[:, 16:80].reshape(n, 2, 1, 32) >> SHIFTS[2].astype(np.uint8).reshape(1, 1, 4, 1)) & 3
    scale, minimum = d * (scales & 15).astype(np.float32), least * (scales >> 4).astype(np.float32)
    return scale[:, :, None] * q.reshape(n, 16, 16).astype(np.float32) - minimum[:, :, None]


def six_bit_scales(s: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Q4_K's and Q5_K's 12 bytes of scales -> (the scales sc, the minima m) of the eight groups, six bits each: for the
    first four groups the low six bits of bytes j and j + 4; for the last four the low and the high four bits of byte
    j + 4, with the top two bits of bytes j - 4 and j above them."""
    return (np.concatenate([s[:, :4] & 63, (s[:, 8:] & 15) | ((s[:, :4] >> 6) << 4)], axis=1),
            np.concatenate([s[:, 4:8] & 63, (s[:, 8:] >> 4) | ((s[:, 4:8] >> 6) << 4)], axis=1))


def q4_k(b: NDArray[Any]) -> NDArray[Any]:
    """144 bytes: d, dmin, scales[12], qs[128]. Eight groups of 32, each a scale sc and a minimum m of six bits in the
    12 bytes (six_bit_scales). A weight is d sc q - dmin m for its four bits q; of every 32 bytes the low halves are
    32 weights and the high halves the next 32."""
    n = len(b)
    d, least = halves(b[:, :2]), halves(b[:, 2:4])
    sc, m = six_bit_scales(b[:, 4:16])
    q = b[:, 16:].reshape(n, 4, 32)
    q = np.stack([q & 15, q >> 4], axis=2).reshape(n, 8, 32)
    scale, minimum = d * sc.astype(np.float32), least * m.astype(np.float32)
    return scale[:, :, None] * q.astype(np.float32) - minimum[:, :, None]


def seven_bit_signs(aux: NDArray[Any]) -> NDArray[Any]:
    """The signs of four groups of 8 held as four indices of 7 bits in the low 28 bits of a word: (.., 4, 8) factors."""
    return signs(SEVEN[(aux[..., None] >> SHIFTS[7]) & 127])


_IQ2XXS = grid("IQ2XXS")
_IQ2XS = grid("IQ2XS")
_IQ2S = grid("IQ2S")
_IQ3XXS = grid("IQ3XXS")
_IQ3S = grid("IQ3S")
_IQ1S = grid("IQ1S")

def iq2_xxs(b: NDArray[Any], grid: NDArray[Any] = _IQ2XXS) -> NDArray[Any]:
    """66 bytes: d, then 8 bytes for each 32 weights: four indices of 8 bits into the grid, each 8 weights, and a word
    whose low 28 bits are their signs (seven_bit_signs) and whose top four the group's scale s. A weight is
    d (s + 1/2) / 4 times the grid's value, with its sign."""
    n = len(b)
    groups = b[:, 2:].reshape(n, 8, 8)
    aux = words(groups[:, :, 4:], 4).reshape(n, 8)
    scale = halves(b[:, :2]) * (np.float32(0.5) + (aux >> 28).astype(np.float32)) * np.float32(0.25)
    return scale[:, :, None, None] * grid[groups[:, :, :4]].astype(np.float32) * seven_bit_signs(aux)


def halved(d: NDArray[Any], scales: NDArray[Any]) -> NDArray[Any]:
    """IQ2_XS's and IQ2_S's scales: a byte for each 32 weights, the low four bits the scale s of the first 16 and the
    high four of the last 16, as d (s + 1/2) / 4 for each group of 8: (blocks, 32, 1)."""
    scale = d * (np.float32(0.5) + nibbles(scales).astype(np.float32)) * np.float32(0.25)
    return np.repeat(scale, 2, axis=1)[:, :, None]


def iq2_xs(b: NDArray[Any], grid: NDArray[Any] = _IQ2XS) -> NDArray[Any]:
    """74 bytes: d, 32 words of 16 bits, scales[8]. A word is 8 weights: its low 9 bits the index into the grid, its
    high 7 their signs. The scales and the formula: halved() and iq2_xxs."""
    q = words(b[:, 2:66], 2)
    return halved(halves(b[:, :2]), b[:, 66:]) * grid[q & 511].astype(np.float32) * signs(SEVEN[q >> 9])


def iq2_s(b: NDArray[Any], grid: NDArray[Any] = _IQ2S) -> NDArray[Any]:
    """82 bytes: d, qs[32], signs[32], qh[8], scales[8]. 8 weights are an index of 10 bits into the grid, its low 8 in
    qs and its high 2 in qh (a byte for each 32 weights: bits 2 l and 2 l + 1 for the l-th index), and a whole byte of
    signs. The scales and the formula: halved() and iq2_xxs."""
    high = (b[:, 66:74, None].astype(np.uint16) >> SHIFTS[2].astype(np.uint16)) & 3
    index = b[:, 2:34] | (high.reshape(len(b), 32) << 8)
    return halved(halves(b[:, :2]), b[:, 74:]) * grid[index].astype(np.float32) * signs(b[:, 34:66])


def iq3_xxs(b: NDArray[Any], grid: NDArray[Any] = _IQ3XXS) -> NDArray[Any]:
    """98 bytes: d, qs[64], 8 words of 32 bits. A byte of qs is an index into the grid, 4 weights; a word is for 32
    weights, as iq2_xxs's: the signs of its four groups of 8 and the scale s. A weight is d (s + 1/2) / 2 times the
    grid's value, with its sign."""
    n = len(b)
    aux = words(b[:, 66:], 4)
    scale = halves(b[:, :2]) * (np.float32(0.5) + (aux >> 28).astype(np.float32)) * np.float32(0.5)
    return scale[:, :, None, None] * grid[b[:, 2:66]].reshape(n, 8, 4, 8).astype(np.float32) * seven_bit_signs(aux)


def iq3_s(b: NDArray[Any], grid: NDArray[Any] = _IQ3S) -> NDArray[Any]:
    """110 bytes: d, qs[64], qh[8], signs[32], scales[4]. 4 weights are an index of 9 bits into the grid: a byte of
    qs, and above it bit k of the byte of qh of its 32 weights, for the k-th index of them. 8 weights have a byte of
    signs. A byte of scales is for 64 weights: its low four bits the scale s of the first 32, its high four of the
    last. A weight is d (2 s + 1) times the grid's value, with its sign."""
    n = len(b)
    high = (b[:, 66:74, None].astype(np.uint16) >> np.arange(8, dtype=np.uint16)) & 1
    index = b[:, 2:66] | (high.reshape(n, 64) << 8)
    scale = halves(b[:, :2]) * odd(nibbles(b[:, 106:]))
    return scale[:, :, None, None] * grid[index].reshape(n, 8, 4, 8).astype(np.float32) * signs(b[:, 74:106].reshape(n, 8, 4))


def iq1_s(b: NDArray[Any], grid: NDArray[Any] = _IQ1S) -> NDArray[Any]:
    """50 bytes: d, qs[32], 8 words of 16 bits (qh). 8 weights are an index of 11 bits into the grid of -1, 0 and 1:
    a byte of qs and, above it, three bits of the word of its 32 weights (bits 3 l to 3 l + 2 for the l-th index). The
    word's bits 12 to 14 are the scale s of the 32 and its top bit the sign of their shift: a weight is d (2 s + 1)
    times (the grid's value + 1/8), or - 1/8 where the bit is set."""
    n = len(b)
    qh = words(b[:, 34:], 2)
    index = b[:, 2:34].reshape(n, 8, 4) | (((qh[:, :, None] >> SHIFTS[3].astype(np.uint16)) & 7) << 8)
    scale = halves(b[:, :2]) * odd((qh >> 12) & 7)
    shift = np.where(qh & 0x8000, -EIGHTH, EIGHTH)
    return scale[:, :, None, None] * (grid[index].astype(np.float32) + shift[:, :, None, None])


def iq1_m(b: NDArray[Any], grid: NDArray[Any] = _IQ1S) -> NDArray[Any]:
    """56 bytes: qs[32], qh[16], 4 words of 16 bits (scales), and no d of its own: the float16 d is the top four bits
    of the four words, the first word's the lowest. 8 weights are an index of 11 bits into IQ1_S's grid: a byte of qs
    and the low three bits of their four bits of qh (a byte of qh is for 16 weights, its low half the first 8), whose
    fourth bit is the sign of the shift of those 8. A word's low 12 bits are the scales s of its four groups of 16.
    A weight is d (2 s + 1) times (the grid's value +- 1/8)."""
    n = len(b)
    held = words(b[:, 48:], 2)
    d = ((held[:, 0] >> 12) | ((held[:, 1] >> 8) & 0x00f0) | ((held[:, 2] >> 4) & 0x0f00) | (held[:, 3] & 0xf000))
    scale = halves(d.astype("<u2"))[:, None] * odd((held[:, :, None] >> SHIFTS[3].astype(np.uint16)) & 7).reshape(n, 16)
    four = nibbles(b[:, 32:48])
    index = b[:, :32] | ((four.astype(np.uint16) & 7) << 8)
    shift = np.where(four & 8, -EIGHTH, EIGHTH)
    return scale[:, :, None, None] * (grid[index].astype(np.float32) + shift[:, :, None]).reshape(n, 16, 2, 8)


def iq4_xs(b: NDArray[Any]) -> NDArray[Any]:
    """136 bytes: d, a word of 16 bits (scales_h), scales_l[4], qs[128]. Eight groups of 32, each a scale ls of six
    bits: four in scales_l (a byte for two groups, the low half first) and two above them in the word (bits 2 g and
    2 g + 1 for group g). A weight is d (ls - 32) times IQ4NL's value for its four bits; of a group's 16 bytes the low
    halves are its first 16 weights and the high halves its last."""
    n = len(b)
    high = (words(b[:, 2:4], 2).astype(np.int32) >> (2 * np.arange(8, dtype=np.int32))) & 3
    scale = halves(b[:, :2]) * ((nibbles(b[:, 4:8]).astype(np.int32) | (high << 4)) - 32).astype(np.float32)
    q = b[:, 8:].reshape(n, 8, 16)
    return scale[:, :, None] * IQ4NL[np.concatenate([q & 15, q >> 4], axis=2)].astype(np.float32)


# ---- T505.1: the K types that are read and not kept (no kernel multiplies their blocks: WIDENED, below)
def q3_k(b: NDArray[Any]) -> NDArray[Any]:
    """110 bytes: hmask[32], qs[64], scales[12], d. Sixteen groups of 16, each a scale s of six bits: its low four bits
    are a half of one of the first 8 bytes (the low halves are groups 0 to 7, the high halves groups 8 to 15), its high
    two are two bits of one of the last 4 bytes (bits 2 k and 2 k + 1 of byte j for group 4 k + j). A weight is
    d (s - 32) times its three bits less 4: two bits q in qs, laid out as Q2_K's (bits 2 j and 2 j + 1 of byte l of a
    half's 32 are weight 32 j + l of the half), and the third in hmask: bit 4 n + j of byte l, for half n. The value
    is q - 4, or q where the bit is set."""
    n = len(b)
    s = b[:, 96:108]
    high = (s[:, 8:, None] >> SHIFTS[2].astype(np.uint8)) & 3  # (blocks, byte j, k)
    low = np.concatenate([s[:, :8] & 15, s[:, :8] >> 4], axis=1)
    scale = halves(b[:, 108:]) * ((low | (high.transpose(0, 2, 1).reshape(n, 16) << 4)).astype(np.int32) - 32).astype(np.float32)
    q = (b[:, 32:96].reshape(n, 2, 1, 32) >> SHIFTS[2].astype(np.uint8).reshape(1, 1, 4, 1)) & 3
    set_ = (b[:, None, :32] >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)) & 1  # (blocks, bit 4 n + j, byte l)
    value = q.reshape(n, 8, 32).astype(np.int32) - 4 * (1 - set_.astype(np.int32))
    return scale[:, :, None] * value.reshape(n, 16, 16).astype(np.float32)


def q5_k(b: NDArray[Any]) -> NDArray[Any]:
    """176 bytes: d, dmin, scales[12], qh[32], qs[128]. Q4_K with a fifth bit: the scales and the minima are Q4_K's
    (six_bit_scales), the low four bits of a weight are where Q4_K has them, and its fifth is bit g of byte l of qh for
    weight l of group g. A weight is d sc q - dmin m."""
    n = len(b)
    d, least = halves(b[:, :2]), halves(b[:, 2:4])
    sc, m = six_bit_scales(b[:, 4:16])
    q = b[:, 48:].reshape(n, 4, 32)
    q = np.stack([q & 15, q >> 4], axis=2).reshape(n, 8, 32)
    q = q | (((b[:, None, 16:48] >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)) & 1) << 4)
    scale, minimum = d * sc.astype(np.float32), least * m.astype(np.float32)
    return scale[:, :, None] * q.astype(np.float32) - minimum[:, :, None]


def q6_k(b: NDArray[Any]) -> NDArray[Any]:
    """210 bytes: ql[128], qh[64], scales[16], d. Sixteen groups of 16, each a signed byte of scale s. A block is two
    halves of 128 weights, a half four runs of 32: of a half's 64 bytes of ql, the low halves of the first 32 are the
    first run, those of the last 32 the second, and the high halves the third and the fourth; the top two of a weight's
    six bits are bits 2 r and 2 r + 1 of byte l of the half's 32 of qh, for weight l of run r. A weight is
    d s (q - 32)."""
    n = len(b)
    ql, qh = b[:, :128].reshape(n, 2, 2, 32), b[:, 128:192].reshape(n, 2, 1, 32)
    low = np.concatenate([ql & 15, ql >> 4], axis=2)  # (blocks, half, run, 32)
    high = (qh >> SHIFTS[2].astype(np.uint8).reshape(1, 1, 4, 1)) & 3
    q = (low | (high << 4)).astype(np.int32) - 32
    scale = halves(b[:, 208:]) * b[:, 192:208].view(np.int8).astype(np.float32)
    return scale[:, :, None] * q.reshape(n, 16, 16).astype(np.float32)


def reader(size: int, read: Callable[[NDArray[Any]], NDArray[Any]]) -> Callable[[Buffer], NDArray[Any]]:
    """read (blocks of size bytes as (blocks, size) of uint8 -> their weights in any shape, float32) as a reader of
    the bytes of whole blocks: -> float32, 256 for each block. AT_ONCE blocks at a time."""
    def whole(raw: Buffer) -> NDArray[Any]:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8)
        if len(raw_u8) % size != 0:
            raise ValueError(f"{read.__name__}: raw byte length {len(raw_u8)} is not a multiple of block size {size}")
        blocks = raw_u8.reshape(-1, size)
        out = np.empty((len(blocks), VALUES), dtype=np.float32)
        for start in range(0, len(blocks), AT_ONCE):
            out[start:start + AT_ONCE] = read(blocks[start:start + AT_ONCE]).reshape(-1, VALUES)
        return out.reshape(-1)
    whole.__name__, whole.__doc__ = read.__name__, read.__doc__
    return whole


# the type's name in a GGUF -> (its id in ggml, the bytes of a block, the reader). The bytes of a block are the
# engine's to say (engine/dtypes.py's BLOCKS, which lays a checkpoint's rows of these types out, T363), and the
# engine reads such a row with the reader here, by the name.
SUPERBLOCKS = {name: (ggml, size, reader(size, read)) for name, ggml, size, read in (
    ("Q2_K", 10, 84, q2_k), ("Q3_K", 11, 110, q3_k), ("Q4_K", 12, 144, q4_k), ("Q5_K", 13, 176, q5_k),
    ("Q6_K", 14, 210, q6_k), ("IQ2_XXS", 16, 66, iq2_xxs), ("IQ2_XS", 17, 74, iq2_xs),
    ("IQ3_XXS", 18, 98, iq3_xxs), ("IQ1_S", 19, 50, iq1_s), ("IQ3_S", 21, 110, iq3_s),
    ("IQ2_S", 22, 82, iq2_s), ("IQ4_XS", 23, 136, iq4_xs), ("IQ1_M", 29, 56, iq1_m))}
# ---- T3071: widened 256-weight superblocks (read to float32 by converter, not kept as raw GPU/WASM blocks)
def base3_trits(packed: NDArray[Any], digits: int) -> NDArray[Any]:
    """Unpack base-3 digits (0, 1, or 2) from bytes (rows, bytes) -> (rows, digits, bytes).

    Matches both llama.cpp TQ1_0 and Prism ML PTQ1_0: each digit is the high byte
    of three times the running value, and the low byte carries forward.
    """
    left = packed.astype(np.uint16)
    out = np.empty((packed.shape[0], digits, packed.shape[1]), dtype=np.uint8)
    for digit in range(digits):
        left *= 3
        out[:, digit] = left >> 8
        left &= 255
    return out


_base3_trits = base3_trits


def tq1_0(b: Any) -> NDArray[Any]:
    """54 bytes: qs[48], qh[4], d (float16). 256 ternary weights (-d, 0, +d) packed in base 3:
    first 32 bytes hold 5 digits each (160 weights: 32*n + m), next 16 bytes hold 5 digits each
    (80 weights: 160 + 16*n + m), and qh[4] holds 4 digits each (16 weights: 240 + 4*n + m)."""
    b_arr = np.asarray(b, dtype=np.uint8)
    if b_arr.ndim != 2 or b_arr.shape[1] != 54:
        raise ValueError(f"TQ1_0 expects shape (n_blocks, 54), got {b_arr.shape}")
    n = len(b_arr)
    d = halves(b_arr[:, 52:54])
    digits = np.concatenate([
        _base3_trits(b_arr[:, :32], 5).reshape(n, 160),
        _base3_trits(b_arr[:, 32:48], 5).reshape(n, 80),
        _base3_trits(b_arr[:, 48:52], 4).reshape(n, 16),
    ], axis=1)
    return (digits.view(np.int8) - np.int8(1)).astype(np.float32) * d


def tq2_0(b: Any) -> NDArray[Any]:
    """66 bytes: qs[64], d (float16). 256 signed ternary weights (q - 1) * d from 2-bit codes
    {0: -1, 1: 0, 2: +1} (code 3 -> +2 if present). Laid out in two 32-byte halves: for each half,
    bits 2*l..2*l+1 of byte m hold weight 32*l + m."""
    b_arr = np.asarray(b, dtype=np.uint8)
    if b_arr.ndim != 2 or b_arr.shape[1] != 66:
        raise ValueError(f"TQ2_0 expects shape (n_blocks, 66), got {b_arr.shape}")
    n = len(b_arr)
    d = halves(b_arr[:, 64:66])
    q = (b_arr[:, :64].reshape(n, 2, 1, 32) >> SHIFTS[2].astype(np.uint8).reshape(1, 1, 4, 1)) & 3
    return (q.reshape(n, VALUES).astype(np.int8) - np.int8(1)).astype(np.float32) * d


def q8_k(b: Any) -> NDArray[Any]:
    """292 bytes: float32 d (4B), int8 qs[256] (256B), int16 bsums[16] (32B). Weight is d * qs."""
    b_arr = np.asarray(b, dtype=np.uint8)
    if b_arr.ndim != 2 or b_arr.shape[1] != 292:
        raise ValueError(f"Q8_K expects shape (n_blocks, 292), got {b_arr.shape}")
    d = np.ascontiguousarray(b_arr[:, 0:4]).view("<f4")
    qs = b_arr[:, 4:260].view(np.int8).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        return d * qs


# T693.2: Q3_K, Q5_K and Q6_K moved into SUPERBLOCKS (and engine/dtypes.py's BLOCKS) now that the kernels and GPU
# shaders multiply their blocks directly. T3071: Q8_K, TQ1_0, TQ2_0 are read and widened to float32 via WIDENED.
WIDENED = {name: (ggml, size, reader(size, read)) for name, ggml, size, read in (
    ("Q8_K", 15, 292, q8_k),
    ("TQ1_0", 34, 54, tq1_0),
    ("TQ2_0", 35, 66, tq2_0),
)}


# ------------------------------------------------------------------ T962.2.1: imatrix-weighted quantization


def _broadcast_imatrix_groups(values: NDArray[Any], importance: NDArray[Any] | None, group_size: int) -> NDArray[Any]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be a multiple of {group_size}.")
    if importance is None:
        return np.ones((arr.size // group_size, group_size), dtype=np.float32)
    imp = np.asarray(importance, dtype=np.float32)
    if imp.ndim == 1 and imp.size == arr.shape[-1]:
        imp = np.broadcast_to(imp, arr.shape)
    elif imp.shape != arr.shape:
        raise ValueError(f"importance shape {imp.shape} incompatible with values shape {arr.shape}")
    return np.maximum(imp.reshape(-1, group_size), np.float32(1e-8)).astype(np.float32, copy=False)


def pack_six_bit_scales(sc: NDArray[Any], m: NDArray[Any]) -> NDArray[Any]:
    """Inverse of `six_bit_scales`: pack eight 6-bit (sc, m) pairs into 12 bytes per superblock."""
    sc_u = np.clip(np.asarray(sc, dtype=np.int32), 0, 63).astype(np.uint8)
    m_u = np.clip(np.asarray(m, dtype=np.int32), 0, 63).astype(np.uint8)
    n = sc_u.shape[0]
    out = np.empty((n, 12), dtype=np.uint8)
    out[:, :4] = (sc_u[:, :4] & 63) | ((sc_u[:, 4:] >> 4) << 6)
    out[:, 4:8] = (m_u[:, :4] & 63) | ((m_u[:, 4:] >> 4) << 6)
    out[:, 8:12] = (sc_u[:, 4:] & 15) | ((m_u[:, 4:] & 15) << 4)
    return out


def quantize_q4_k_imatrix(
    values: NDArray[Any],
    importance: NDArray[Any] | None = None,
    *,
    scale_factors: tuple[float, ...] = (0.65, 0.75, 0.85, 0.92, 1.0, 1.08),
) -> NDArray[Any]:
    """Quantize float32 weights (multiples of 256) to llama.cpp Q4_K blocks (144 B/block) using imatrix weights.

    Minimizes importance-weighted MSE sum(I_j * (w_j - (scale * q_j - min))^2) per 32-weight subgroup
    and packs exact Q4_K blocks readable by `q4_k(blocks)`.
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % VALUES != 0:
        raise ValueError(f"Q4_K requires last dimension to be a multiple of {VALUES}, got {arr.shape[-1]}")
    groups = arr.reshape(-1, 32)
    imp = _broadcast_imatrix_groups(arr, importance, 32).astype(np.float64)
    g64 = groups.astype(np.float64)
    n_groups = groups.shape[0]

    w_min = np.minimum(np.min(g64, axis=1), 0.0)
    w_max = np.maximum(np.max(g64, axis=1), 0.0)
    base_scale = np.maximum((w_max - w_min) / 15.0, 1e-12)
    base_min = -w_min

    best_err = np.full((n_groups,), np.inf, dtype=np.float64)
    best_scale = base_scale.copy()
    best_min = base_min.copy()

    sum_i = np.sum(imp, axis=1)
    sum_iw = np.sum(imp * g64, axis=1)

    for factor in scale_factors:
        cand_s = base_scale * factor
        # Shift center around weighted mean for tighter clipping on high-importance channels
        w_center = sum_iw / np.maximum(sum_i, 1e-12)
        cand_m = np.maximum(-(w_center - 7.5 * cand_s), 0.0) if factor < 1.0 else base_min
        inv_s = 1.0 / np.maximum(cand_s, 1e-12)
        q = np.clip(np.rint((g64 + cand_m[:, None]) * inv_s[:, None]), 0.0, 15.0)

        # Weighted least-squares refinement for (a, b) in w ≈ a*q + b (with b = -min <= 0, a >= 0)
        sum_iq = np.sum(imp * q, axis=1)
        sum_iq2 = np.sum(imp * q * q, axis=1)
        sum_iwq = np.sum(imp * g64 * q, axis=1)
        det = sum_i * sum_iq2 - sum_iq * sum_iq
        safe = det > 1e-12
        a = np.where(safe, (sum_i * sum_iwq - sum_iq * sum_iw) / np.where(safe, det, 1.0), cand_s)
        b = np.where(safe, (sum_iq2 * sum_iw - sum_iq * sum_iwq) / np.where(safe, det, 1.0), -cand_m)
        a = np.maximum(a, 0.0)
        m_val = np.maximum(-b, 0.0)

        recon = a[:, None] * q - m_val[:, None]
        err = np.sum(imp * (g64 - recon) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_scale[better] = a[better]
            best_min[better] = m_val[better]

    # Pack into 256-weight superblocks (8 groups of 32)
    n_blocks = n_groups // 8
    scales_blk = best_scale.reshape(n_blocks, 8).astype(np.float32)
    mins_blk = best_min.reshape(n_blocks, 8).astype(np.float32)

    d_f16 = np.clip(np.max(scales_blk, axis=1) / np.float32(63.0), 0.0, 65504.0).astype(np.float16)
    dmin_f16 = np.clip(np.max(mins_blk, axis=1) / np.float32(63.0), 0.0, 65504.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]
    dmin_f32 = dmin_f16.astype(np.float32)[:, None]

    sc = np.where(d_f32 > 0, np.clip(np.rint(scales_blk / np.where(d_f32 > 0, d_f32, 1.0)), 0, 63), 0).astype(np.uint8)
    m_q = np.where(dmin_f32 > 0, np.clip(np.rint(mins_blk / np.where(dmin_f32 > 0, dmin_f32, 1.0)), 0, 63), 0).astype(np.uint8)

    eff_scale = (d_f32 * sc.astype(np.float32))[:, :, None]
    eff_min = (dmin_f32 * m_q.astype(np.float32))[:, :, None]
    blk_w = arr.reshape(n_blocks, 8, 32)
    q_final = np.where(
        eff_scale > 0,
        np.clip(np.rint((blk_w + eff_min) / np.where(eff_scale > 0, eff_scale, 1.0)), 0, 15),
        0,
    ).astype(np.uint8)

    qs = np.empty((n_blocks, 4, 32), dtype=np.uint8)
    for k in range(4):
        qs[:, k, :] = (q_final[:, 2 * k, :] & 15) | ((q_final[:, 2 * k + 1, :] & 15) << 4)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d_f16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin_f16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = pack_six_bit_scales(sc, m_q)
    out[:, 16:144] = qs.reshape(n_blocks, 128)
    return out


def quantize_int6_imatrix(
    values: NDArray[Any],
    importance: NDArray[Any] | None = None,
    *,
    scale_factors: tuple[float, ...] = (0.60, 0.70, 0.80, 0.88, 0.94, 1.0, 1.06),
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Importance-weighted int6 quantization (32 values -> 24 packed bytes + float32 scale).

    Returns `(packed_uint8, scales_f32)` compatible with `engine.packing.unpack6`.
    """
    from engine.packing import pack6

    arr = np.asarray(values, dtype=np.float32)
    groups = arr.reshape(-1, 32)
    imp = _broadcast_imatrix_groups(arr, importance, 32).astype(np.float64)
    g64 = groups.astype(np.float64)
    n_groups = groups.shape[0]

    base_scale = np.max(np.abs(g64), axis=1) / 31.0
    best_err = np.full((n_groups,), np.inf, dtype=np.float64)
    best_six = np.zeros((n_groups, 32), dtype=np.int8)
    best_scale = base_scale.astype(np.float32)

    for factor in scale_factors:
        cand_s = base_scale * factor
        inv_s = np.where(cand_s > 1e-12, 1.0 / np.where(cand_s > 1e-12, cand_s, 1.0), 0.0)
        q = np.clip(np.rint(g64 * inv_s[:, None]), -32, 31)
        # Closed-form weighted optimal scale s* = sum(I * w * q) / sum(I * q^2)
        num = np.sum(imp * g64 * q, axis=1)
        den = np.sum(imp * q * q, axis=1)
        opt_s = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), cand_s)
        opt_s = np.maximum(opt_s, 0.0)
        recon = opt_s[:, None] * q
        err = np.sum(imp * (g64 - recon) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_six[better] = q[better].astype(np.int8)
            best_scale[better] = opt_s[better].astype(np.float32)

    packed = pack6((best_six * 4).astype(np.int8))
    return packed, (best_scale / np.float32(4.0)).astype(np.float32)


def quantize_int8_imatrix(
    values: NDArray[Any],
    importance: NDArray[Any] | None = None,
    *,
    scale_factors: tuple[float, ...] = (0.75, 0.85, 0.92, 1.0, 1.05),
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Importance-weighted int8 quantization (group32 -> int8 values + float32 scales)."""
    from engine.packing import group32

    arr = np.asarray(values, dtype=np.float32)
    gsize = group32(arr.shape[-1])
    groups = arr.reshape(-1, gsize)
    imp = _broadcast_imatrix_groups(arr, importance, gsize).astype(np.float64)
    g64 = groups.astype(np.float64)
    n_groups = groups.shape[0]

    base_scale = np.max(np.abs(g64), axis=1) / 127.0
    best_err = np.full((n_groups,), np.inf, dtype=np.float64)
    best_q = np.zeros((n_groups, gsize), dtype=np.int8)
    best_scale = base_scale.astype(np.float32)

    for factor in scale_factors:
        cand_s = base_scale * factor
        inv_s = np.where(cand_s > 1e-12, 1.0 / np.where(cand_s > 1e-12, cand_s, 1.0), 0.0)
        q = np.clip(np.rint(g64 * inv_s[:, None]), -127, 127)
        num = np.sum(imp * g64 * q, axis=1)
        den = np.sum(imp * q * q, axis=1)
        opt_s = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), cand_s)
        opt_s = np.maximum(opt_s, 0.0)
        recon = opt_s[:, None] * q
        err = np.sum(imp * (g64 - recon) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_q[better] = q[better].astype(np.int8)
            best_scale[better] = opt_s[better].astype(np.float32)

    return best_q, best_scale


# ------------------------------------------------------------------ T1134: Q8_K, Q5_K/Q6_K/Q8_K packers & boundary padding


def pad_superblock_rows(values: NDArray[Any], *, block_size: int = VALUES) -> tuple[NDArray[Any], int]:
    """Zero-pad the last dimension of `values` to a multiple of `block_size` (default 256)."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("Superblock padding requires at least a 1D array.")
    cols = arr.shape[-1]
    rem = cols % block_size
    if rem == 0:
        return arr, 0
    pad_w = block_size - rem
    pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, pad_w)]
    return np.pad(arr, pad_spec, mode="constant", constant_values=np.float32(0.0)), pad_w


def unpad_superblock_rows(values: NDArray[Any], original_cols: int) -> NDArray[Any]:
    """Slice the last dimension of a superblock-unpacked array back to `original_cols`."""
    arr = np.asarray(values, dtype=np.float32)
    if original_cols < 0 or original_cols > arr.shape[-1]:
        raise ValueError(f"original_cols={original_cols} out of bounds for last dim {arr.shape[-1]}")
    return arr[..., :original_cols]


def pack_q5_k(values: NDArray[Any]) -> NDArray[Any]:
    """Pack float32 weights (last dim multiple of 256) into llama.cpp Q5_K blocks (176 B/block)."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % VALUES != 0:
        raise ValueError(f"Q5_K requires last dimension to be a multiple of {VALUES}, got {arr.shape[-1]}")
    n_blocks = arr.size // VALUES
    groups = arr.reshape(n_blocks, 8, 32)
    w_min = np.minimum(np.min(groups, axis=2), np.float32(0.0))
    w_max = np.maximum(np.max(groups, axis=2), np.float32(0.0))
    scales_blk = (w_max - w_min) / np.float32(31.0)
    mins_blk = -w_min

    d_f16 = np.clip(np.max(scales_blk, axis=1) / np.float32(63.0), 0.0, 65504.0).astype(np.float16)
    dmin_f16 = np.clip(np.max(mins_blk, axis=1) / np.float32(63.0), 0.0, 65504.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]
    dmin_f32 = dmin_f16.astype(np.float32)[:, None]

    sc = np.where(d_f32 > 0, np.clip(np.rint(scales_blk / np.where(d_f32 > 0, d_f32, 1.0)), 0, 63), 0).astype(np.uint8)
    m_q = np.where(dmin_f32 > 0, np.clip(np.rint(mins_blk / np.where(dmin_f32 > 0, dmin_f32, 1.0)), 0, 63), 0).astype(np.uint8)

    eff_scale = (d_f32 * sc.astype(np.float32))[:, :, None]
    eff_min = (dmin_f32 * m_q.astype(np.float32))[:, :, None]
    q = np.where(
        eff_scale > 0,
        np.clip(np.rint((groups + eff_min) / np.where(eff_scale > 0, eff_scale, 1.0)), 0, 31),
        0,
    ).astype(np.uint8)

    qs = np.empty((n_blocks, 4, 32), dtype=np.uint8)
    for k in range(4):
        qs[:, k, :] = (q[:, 2 * k, :] & 15) | ((q[:, 2 * k + 1, :] & 15) << 4)

    qh = np.zeros((n_blocks, 32), dtype=np.uint8)
    for g in range(8):
        qh |= ((q[:, g, :] >> 4) & 1) << g

    out = np.empty((n_blocks, 176), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d_f16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin_f16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = pack_six_bit_scales(sc, m_q)
    out[:, 16:48] = qh
    out[:, 48:176] = qs.reshape(n_blocks, 128)
    return out


def pack_q6_k(values: NDArray[Any]) -> NDArray[Any]:
    """Pack float32 weights (last dim multiple of 256) into llama.cpp Q6_K blocks (210 B/block)."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % VALUES != 0:
        raise ValueError(f"Q6_K requires last dimension to be a multiple of {VALUES}, got {arr.shape[-1]}")
    n_blocks = arr.size // VALUES
    groups = arr.reshape(n_blocks, 16, 16)
    g_scales = np.max(np.abs(groups), axis=2) / np.float32(31.0)
    d_f16 = np.clip(np.max(g_scales, axis=1) / np.float32(127.0), 0.0, 65504.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]

    sc = np.where(d_f32 > 0, np.clip(np.rint(g_scales / np.where(d_f32 > 0, d_f32, 1.0)), -127, 127), 0).astype(np.int8)
    eff_scale = (d_f32 * sc.astype(np.float32))[:, :, None]
    q_signed = np.where(
        eff_scale != 0,
        np.clip(np.rint(groups / np.where(eff_scale != 0, eff_scale, 1.0)), -32, 31),
        0,
    ).astype(np.int32)
    q_u = (q_signed + 32).astype(np.uint8).reshape(n_blocks, 2, 4, 32)  # (blocks, half, run, 32)

    low = q_u & 15
    high = (q_u >> 4) & 3
    ql = np.empty((n_blocks, 2, 2, 32), dtype=np.uint8)
    ql[:, :, 0, :] = low[:, :, 0, :] | (low[:, :, 2, :] << 4)
    ql[:, :, 1, :] = low[:, :, 1, :] | (low[:, :, 3, :] << 4)

    qh = (
        high[:, :, 0, :]
        | (high[:, :, 1, :] << 2)
        | (high[:, :, 2, :] << 4)
        | (high[:, :, 3, :] << 6)
    ).astype(np.uint8)

    out = np.empty((n_blocks, 210), dtype=np.uint8)
    out[:, 0:128] = ql.reshape(n_blocks, 128)
    out[:, 128:192] = qh.reshape(n_blocks, 64)
    out[:, 192:208] = sc.view(np.uint8)
    out[:, 208:210] = np.ascontiguousarray(d_f16).view(np.uint8).reshape(n_blocks, 2)
    return out


def pack_q8_k(values: NDArray[Any]) -> NDArray[Any]:
    """Pack float32 weights (last dim multiple of 256) into llama.cpp Q8_K blocks (292 B/block)."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % VALUES != 0:
        raise ValueError(f"Q8_K requires last dimension to be a multiple of {VALUES}, got {arr.shape[-1]}")
    n_blocks = arr.size // VALUES
    blks = arr.reshape(n_blocks, VALUES)
    amax = np.max(np.abs(blks), axis=1)
    d = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype("<f4")
    d_col = d.astype(np.float32)[:, None]
    scaled = np.where(d_col > 0.0, blks / np.where(d_col > 0.0, d_col, np.float32(1.0)), np.float32(0.0))
    qs = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    bsums = np.sum(qs.reshape(n_blocks, 16, 16).astype(np.int16), axis=2, dtype=np.int16).astype("<i2")

    out = np.empty((n_blocks, 292), dtype=np.uint8)
    out[:, 0:4] = np.ascontiguousarray(d).view(np.uint8).reshape(n_blocks, 4)
    out[:, 4:260] = qs.view(np.uint8)
    out[:, 260:292] = np.ascontiguousarray(bsums).view(np.uint8).reshape(n_blocks, 32)
    return out


# ------------------------------------------------------------------ T3097: GGML MXFP4 (type 39, 32 weights / 17 bytes)

MXFP4_TYPE_ID = 39
MXFP4_BLOCK_ELEMENTS = 32
MXFP4_BLOCK_BYTES = 17


def mxfp4(b: Any) -> NDArray[Any]:
    """17 bytes: e (uint8 E8M0 shared exponent), qs[16] (packed FP4 E2M1 nibbles).

    Decodes 32 float32 weights per block using the repository's canonical OCP MXFP4
    decoder (`convert.mxfp4.FP4_E2M1_LUT` and `e8m0_to_float32`):
    - byte 0: UE8M0 exponent (`0 -> 2**-127`, `1..254 -> 2**(e - 127)`, `255 -> 0.0`)
    - bytes 1..16: low nibble -> even lane `2*j`, high nibble -> odd lane `2*j + 1`
    """
    from convert.mxfp4 import FP4_E2M1_LUT, e8m0_to_float32

    b_arr = np.asarray(b)
    if b_arr.dtype != np.uint8:
        raise ValueError(f"MXFP4 expects uint8 blocks, got dtype {b_arr.dtype}")
    if b_arr.ndim != 2 or b_arr.shape[1] != MXFP4_BLOCK_BYTES:
        raise ValueError(f"MXFP4 expects shape (n_blocks, {MXFP4_BLOCK_BYTES}), got {b_arr.shape}")
    if b_arr.shape[0] == 0:
        return np.empty((0, MXFP4_BLOCK_ELEMENTS), dtype=np.float32)

    scales = e8m0_to_float32(b_arr[:, 0])[:, None]
    payload = b_arr[:, 1:]
    codes = np.empty((b_arr.shape[0], MXFP4_BLOCK_ELEMENTS), dtype=np.uint8)
    codes[:, 0::2] = payload & np.uint8(0x0F)
    codes[:, 1::2] = (payload >> np.uint8(4)) & np.uint8(0x0F)
    with np.errstate(over="ignore"):
        out = FP4_E2M1_LUT[codes] * scales
    return out.astype(np.float32, copy=False)


def read_mxfp4(raw: Buffer) -> NDArray[Any]:
    """Read raw interleaved GGML MXFP4 (type 39) bytes into a 1D float32 array.

    Validates that the buffer length is a multiple of 17 bytes and processes
    in chunks of `AT_ONCE` blocks to bound peak memory.
    """
    raw_u8 = np.frombuffer(raw, dtype=np.uint8)
    if len(raw_u8) % MXFP4_BLOCK_BYTES != 0:
        raise ValueError(
            f"mxfp4: raw byte length {len(raw_u8)} is not a multiple of block size {MXFP4_BLOCK_BYTES}"
        )
    if len(raw_u8) == 0:
        return np.empty((0,), dtype=np.float32)
    blocks = raw_u8.reshape(-1, MXFP4_BLOCK_BYTES)
    out = np.empty((len(blocks), MXFP4_BLOCK_ELEMENTS), dtype=np.float32)
    for start in range(0, len(blocks), AT_ONCE):
        out[start:start + AT_ONCE] = mxfp4(blocks[start:start + AT_ONCE])
    return out.reshape(-1)
