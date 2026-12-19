# How the weights of a file are read: the types a file stores a tensor in (float32, float16, bfloat16, GGUF's Q8_0, the
# two ternary types and ggml's Q1_0 of signs (T286.1), llama.cpp's K- and i-quantized types that convert/superblocks.py reads, T362, and its older types of
# blocks of 32, T505.1), one entry for each (SOURCES), to float32. A new one is a reader here and its entry (T359): the GGUF's type id, the size of its
# blocks and its reader on the kernels come from the entry (a refusal names no type: T501).
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Protocol, cast

import numpy as np
from engine.kernels import kernel_wideners
from engine.packing import TERNARY_VALUES
from numpy.typing import NDArray

from convert.awq_gptq import SUPPORTED_BITS as AWQ_GPTQ_SUPPORTED_BITS
from convert.awq_gptq import dequantize_awq, dequantize_gptq
from convert.fp8 import decode_fp8_e4m3, dequantize_fp8_e4m3
from convert.grids import IQ4NL
from convert.mxfp4 import dequantize_mxfp4_interleaved
from convert.quant_formats import dequantize_extended_tensor, detect_extended_quantization_config
from convert.superblocks import SUPERBLOCKS, VALUES, WIDENED
from convert.superblocks import base3_trits as base3


def bfloat16(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    # NumPy has no bfloat16, but a bfloat16 is exactly the upper half of a float32: widening is a shift
    wide = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    wide <<= 16
    return wide.view(np.float32)


def q8_0(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """GGUF's Q8_0 (T74): blocks of 32 values, each a float16 scale and 32 int8. The same groups of 32 as this
    project's int8, so quantize() gets the very same int8 back: the scale of a block is its largest value / 127."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    scales = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)
    values = np.ascontiguousarray(blocks[:, 2:]).view(np.int8)
    return (values * scales).reshape(-1)


# the four values of each byte of PQ2_0, the lowest two bits first, as one little-endian word of four int8
PQ2_0_CODES = TERNARY_VALUES.view("<u4").reshape(256)


def pq2_0(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """Prism ML's PQ2_0 (T235: Ternary-Bonsai's GGUFs, ggml type 142): blocks of 128 values, each a float16 scale d
    and 32 bytes of two bits a value, the first value in the lowest bits of the first byte. A value is (code - 1) * d:
    -d, 0 or +d in a ternary model, whose files leave the code 3 (+2 d) unused. The form is that of block_pq2_0 and
    dequantize_row_pq2_0() of the fork of llama.cpp that reads these files (MIT; no line of it is copied):
    https://github.com/PrismML-Eng/llama.cpp/blob/88c4bc60b9c9578f134385be9535e853f2db9b9f/ggml/src/ggml-common.h#L199-L207
    and ggml/src/ggml-quants.c#L494-L511 there.

    The engine's int8 holds a ternary block without loss of its values: quantize() makes every group of 32 of them
    -127, 0 and 127 and a scale of float32(d / 127), so what the forward pass multiplies is 127 * float32(d / 127)
    where the file says d, at most 6e-8 of d away (tests/unit/test_gguf.py tries every float16 scale)."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    scales = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)
    values = PQ2_0_CODES[blocks[:, 2:]].view(np.int8)
    return (values * scales).reshape(-1)


def ptq1_0(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """Prism ML's PTQ1_0 (T230: Ternary Bonsai 2's smaller GGUF, ggml type 143): blocks of 128 ternary values in 28
    bytes, 1.75 bits a value. 24 bytes of five values each in base 3, 2 bytes of four, and a float16 scale d at the end;
    a value is (digit - 1) * d. The values are not in the order of the bytes: the first 16 bytes hold values 16 n + m
    (digit n of byte m), the next 8 bytes values 80 + 8 n + m, the 2 bytes values 120 + 2 n + m. The form is that of
    block_ptq1_0 and dequantize_row_ptq1_0() of the fork of llama.cpp that reads these files (MIT; no line of it is
    copied): ggml/src/ggml-common.h#L209-L220 and ggml/src/ggml-quants.c#L2196-L2285 of
    https://github.com/PrismML-Eng/llama.cpp/tree/88c4bc60b9c9578f134385be9535e853f2db9b9f (upstream's TQ1_0 in
    groups of 128). docs/notes/t228-bonsai-2-2026-10-01.md has how it was held to the F16 file of the same model."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 28)
    scales = np.ascontiguousarray(blocks[:, 26:]).view(np.float16).astype(np.float32)
    digits = np.concatenate([base3(blocks[:, :16], 5).reshape(-1, 80), base3(blocks[:, 16:24], 5).reshape(-1, 40),
                             base3(blocks[:, 24:26], 4).reshape(-1, 8)], axis=1)
    return ((digits.view(np.int8) - np.int8(1)) * scales).reshape(-1)


def q1_0(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """ggml's Q1_0 (T286.1: the 1-bit Bonsai's GGUFs, ggml type 41): blocks of 128 values in 18 bytes, a float16 scale
    d and 16 bytes of one bit a value, value j in bit j % 8 of byte j // 8. A set bit is +d, a clear one -d: every value
    is ternary (no 0), so the engine's ternary holds the block as it is, scale and all. The form is that of block_q1_0
    and dequantize_row_q1_0() of llama.cpp (MIT; no line of it is copied), the same in upstream and in Prism ML's fork:
    ggml/src/ggml-common.h#L180-L185 and ggml/src/ggml-quants.c#L419-L437 of
    https://github.com/PrismML-Eng/llama.cpp/tree/5ea87ddad22541a37053c7ba92b02ec1923617c6"""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    scales = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)
    signs = np.unpackbits(blocks[:, 2:], axis=1, bitorder="little").view(np.int8) * np.int8(2) - np.int8(1)
    return (signs * scales).reshape(-1)


# ---- T505.1: llama.cpp's types of blocks of 32 other than Q8_0, the older ones (a file of Q4_0 ...) and the ones it
# stores a matrix in whose rows are no whole blocks of 256 (src/llama-quant.cpp's tensor_type_fallback(): Q5_0 for
# Q4_K, Q5_1 for Q5_K, Q4_0 for Q2_K and Q3_K, IQ4_NL for the i-quantized types). The forms are those of the block_q*
# structs of ggml/src/ggml-common.h and of the dequantize_row_* functions of ggml/src/ggml-quants.c of llama.cpp (MIT,
# Copyright (c) 2023-2026 The ggml authors; no line of them is copied: the readers are NumPy's, written from the
# forms) at the commit convert/superblocks.py names. tests/lib/fork_readers.py holds each to that C, to the bit. Every
# product is exact in float32 (a float16 times an integer of five bits at most), so the one rounding is the sum.
def of_32(
    size: int,
    read: Callable[[NDArray[Any]], NDArray[Any]],
) -> Callable[[bytes | bytearray | memoryview], NDArray[Any]]:
    """read((blocks, size) of uint8) -> (blocks, 32) float32, as a reader of the bytes of whole blocks."""
    def whole(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8)
        if len(raw_u8) % size != 0:
            raise ValueError(
                f"{read.__name__}: received {len(raw_u8)} bytes, which is not a multiple of block size {size} "
                "(possible truncated HTTP Range response)."
            )
        return read(raw_u8.reshape(-1, size)).astype(np.float32, copy=False).reshape(-1)
    whole.__name__, whole.__doc__ = read.__name__, read.__doc__
    return whole


def half_at(blocks: NDArray[Any], at: int) -> NDArray[Any]:
    """The little-endian float16 at byte at of every block, float32: (blocks, 1)."""
    return np.ascontiguousarray(blocks[:, at:at + 2]).view("<f2").astype(np.float32)


def fours(held: NDArray[Any]) -> NDArray[Any]:
    """(blocks, 16) bytes -> (blocks, 32): their low four bits, then their high four."""
    return np.concatenate([held & 15, held >> 4], axis=1)


def fifth(held: NDArray[Any]) -> NDArray[Any]:
    """Q5's fifth bits: four bytes, a little-endian word whose bit j is weight j's -> (blocks, 32) of 0 and 16."""
    return np.unpackbits(held, axis=1, bitorder="little") << 4


def q4_0(b: NDArray[Any]) -> NDArray[Any]:
    """18 bytes: d, qs[16]. A weight is d (q - 8) for its four bits q: the low halves of the bytes are the first 16
    weights, the high halves the last."""
    return half_at(b, 0) * (fours(b[:, 2:]).astype(np.int8) - np.int8(8))


def q4_1(b: NDArray[Any]) -> NDArray[Any]:
    """20 bytes: d, m, qs[16]. A weight is d q + m for its four bits q, laid out as Q4_0's."""
    return half_at(b, 0) * fours(b[:, 4:]).astype(np.float32) + half_at(b, 2)


def q5_0(b: NDArray[Any]) -> NDArray[Any]:
    """22 bytes: d, qh[4], qs[16]. A weight is d (q - 16) for its five bits q: four as Q4_0's, the fifth bit j of the
    word qh for weight j."""
    return half_at(b, 0) * ((fours(b[:, 6:]) | fifth(b[:, 2:6])).astype(np.int8) - np.int8(16))


def q5_1(b: NDArray[Any]) -> NDArray[Any]:
    """24 bytes: d, m, qh[4], qs[16]. A weight is d q + m for its five bits q, laid out as Q5_0's."""
    return half_at(b, 0) * (fours(b[:, 8:]) | fifth(b[:, 4:8])).astype(np.float32) + half_at(b, 2)


def iq4_nl(b: NDArray[Any]) -> NDArray[Any]:
    """18 bytes: d, qs[16]. A weight is d times IQ4NL's value (convert/grids.py's 16, IQ4_XS's) for its four bits,
    laid out as Q4_0's."""
    return half_at(b, 0) * IQ4NL[fours(b[:, 2:])]


def q8_1(b: NDArray[Any]) -> NDArray[Any]:
    """36 bytes: d (float16), s (float16, d * sum(qs)), qs[32] (int8). A weight is d * qs."""
    return half_at(b, 0) * np.ascontiguousarray(b[:, 4:]).view(np.int8).astype(np.float32)


def float32(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    return np.frombuffer(raw, dtype=np.float32)


def float16(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    return np.frombuffer(raw, dtype=np.float16)


def bytes_of(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """T283: a safetensors' U8, bytes as they are (a BitNet's packed matrices, which the plan unpacks: "planes")."""
    return np.frombuffer(raw, dtype=np.uint8)


def int8_of(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """T3137.2.3: a safetensors' I8 (e.g. bitsandbytes LLM.int8() weights)."""
    return np.frombuffer(raw, dtype=np.int8)


def int32_of(raw: bytes | bytearray | memoryview) -> NDArray[Any]:
    """T3137.2.3: a safetensors' I32 (e.g. AWQ/GPTQ packed qweight/qzeros/g_idx)."""
    return np.frombuffer(raw, dtype=np.int32)


class Source(NamedTuple):
    """A type a file stores a tensor in. name: what a safetensors file calls it, and gguf_model() a GGUF's. ggml: the
    type's id in a GGUF (None: no GGUF's type, T283). A tensor is whole blocks of values values in size bytes (a row is whole blocks too). read(the
    bytes of whole blocks) -> the values, float32 or float16 (T283: U8's, uint8): NumPy's. kernel: the export of the SIMD kernels that
    reads it to the same float32 (kernel(float32 out, blocks in, how many blocks); kernel_readers()), where there is
    one."""
    name: str
    ggml: int | None
    values: int
    size: int
    read: Callable[..., NDArray[Any]]
    kernel: str | None = None

    def bytes(self, count: int) -> int:
        """The bytes count values take (whole blocks of them)."""
        return count // self.values * self.size


# (30 is BF16: Ternary Bonsai 2's two small matrices of the gates. 142 and 143 are PQ2_0 and PTQ1_0 of Prism ML's fork
# of llama.cpp, 41 ggml's Q1_0 (the 1-bit Bonsai's: NumPy's reader alone, T286.1). T362: the ten of convert/superblocks.py, blocks of 256, NumPy's readers alone. T505.1: its other three K
# types, which are read and never kept (WIDENED), and the five of blocks of 32 above. A refusal names none of them
# (T501, the owner's choice: it says the type is not read, and grows with nothing a type is added by). ggml's
# other types are refused: docs/notes/t505-gguf-alone-2026-10-13.md says which and why)
SOURCES: dict[str, Source] = {source.name: source for source in (
    Source("F32", 0, 1, 4, float32),
    Source("F16", 1, 1, 2, float16),
    Source("BF16", 30, 1, 2, bfloat16, "widen_bf16"),
    Source("Q8_0", 8, 32, 34, q8_0, "widen_q8_0"),
    Source("PQ2_0", 142, 128, 34, pq2_0, "widen_pq2_0"),
    Source("PTQ1_0", 143, 128, 28, ptq1_0, "widen_ptq1_0"),
    Source("Q1_0", 41, 128, 18, q1_0),
    *(Source(name, ggml, VALUES, size, read) for name, (ggml, size, read) in SUPERBLOCKS.items()),
    *(Source(name, ggml, VALUES, size, read) for name, (ggml, size, read) in WIDENED.items()),
    Source("Q4_0", 2, 32, 18, of_32(18, q4_0)),
    Source("Q4_1", 3, 32, 20, of_32(20, q4_1)),
    Source("Q5_0", 6, 32, 22, of_32(22, q5_0)),
    Source("Q5_1", 7, 32, 24, of_32(24, q5_1)),
    Source("Q8_1", 9, 32, 36, of_32(36, q8_1)),
    Source("IQ4_NL", 20, 32, 18, of_32(18, iq4_nl)),
    # T845.3: OCP MXFP4 (ggml type 39: 1-byte E8M0 shared exponent + 16-byte FP4 E2M1 nibbles)
    Source("MXFP4", 39, 32, 17, dequantize_mxfp4_interleaved),
    # T283: a safetensors' bytes, which no GGUF stores a tensor in (ggml has no such type)
    # T956.1: OCP FP8 E4M3FN safetensors weights
    Source("F8_E4M3", None, 1, 1, decode_fp8_e4m3),
    Source("U8", None, 1, 1, bytes_of),
    Source("I8", None, 1, 1, int8_of),
    Source("I32", None, 1, 4, int32_of),
)}
# a GGUF's type id -> the name
GGUF_TENSORS: dict[int, str] = {source.ggml: name for name, source in SOURCES.items() if source.ggml is not None}


def source_of(name: str, dtype: str) -> Source:
    """The entry of the type a tensor called name is stored in, or the refusal that says its type is not read."""
    if dtype not in SOURCES:
        raise ValueError(f"{name} is stored as {dtype}, which is not read.")
    return SOURCES[dtype]


# T924.1.1: boundary limits for untrusted safetensors headers (header length, rank, dimension, negative/reversed offsets)
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
PYODIDE_SAFE_HEADER_BYTES = 16 * 1024 * 1024
MAX_TENSOR_DIMS = 8
MAX_TENSOR_DIM = 1 << 30
MAX_TENSOR_ELEMENTS = 1 << 38



def check_safetensors_header_size(
    header_len: int,
    file_size: int | None = None,
    *,
    max_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> int:
    """Validate safetensors 8-byte header length against OOM/corrupt/truncated bounds (T1147)."""
    max_obj: object = cast(object, max_bytes)
    if isinstance(max_obj, bool) or not isinstance(max_obj, int) or max_obj < 2:
        raise ValueError(f"max_bytes must be an int >= 2, got {max_bytes!r}")
    hl_obj: object = cast(object, header_len)
    if isinstance(hl_obj, bool) or not isinstance(hl_obj, int) or hl_obj < 2 or hl_obj > max_obj:
        raise ValueError(
            f"safetensors header length {header_len!r} is out of bounds (allowed: 2..{max_bytes} bytes)."
        )
    if file_size is not None:
        fs_obj: object = cast(object, file_size)
        if isinstance(fs_obj, bool) or not isinstance(fs_obj, int) or fs_obj < 8 or 8 + hl_obj > fs_obj:
            raise ValueError(
                f"safetensors header length {header_len} exceeds file size {file_size}."
            )
    return hl_obj


def validate_safetensors_header(
    header_len: Any,
    header: Any,
    file_size: int | None = None,
) -> dict[str, Any]:
    """Validate safetensors header length, tensor shapes, and data_offsets against overflow/OOM/negative offsets."""
    if not isinstance(header_len, int) or isinstance(header_len, bool) or header_len < 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"safetensors header length {header_len!r} is out of bounds (max {MAX_SAFETENSORS_HEADER_BYTES}).")
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object.")
    header_dict = cast(dict[str, Any], header)
    data_limit = None if file_size is None else file_size - 8 - header_len
    if data_limit is not None and data_limit < 0:
        raise ValueError(f"safetensors header length {header_len} exceeds file size {file_size}.")
    for name, info in header_dict.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"safetensors entry {name!r} must be an object.")
        info_dict = cast(dict[str, Any], info)
        shape = info_dict.get("shape")
        if not isinstance(shape, list) or len(cast(list[Any], shape)) > MAX_TENSOR_DIMS:
            raise ValueError(f"safetensors tensor {name!r} has invalid shape {shape!r}.")
        elements = 1
        for dim in cast(list[Any], shape):
            if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 or dim > MAX_TENSOR_DIM:
                raise ValueError(f"safetensors tensor {name!r} has invalid dimension {dim!r}.")
            elements *= dim
            if elements > MAX_TENSOR_ELEMENTS:
                raise ValueError(f"safetensors tensor {name!r} element count exceeds limit {MAX_TENSOR_ELEMENTS}.")
        offsets = info_dict.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(cast(Sequence[Any], offsets)) != 2:
            raise ValueError(f"safetensors tensor {name!r} has invalid data_offsets {offsets!r}.")
        offsets_seq = cast(Sequence[Any], offsets)
        start, end = offsets_seq[0], offsets_seq[1]
        if (
            not isinstance(start, int) or isinstance(start, bool)
            or not isinstance(end, int) or isinstance(end, bool)
            or start < 0 or end < start
        ):
            raise ValueError(f"safetensors tensor {name!r} has invalid data_offsets [{start!r}, {end!r}].")
        if data_limit is not None and end > data_limit:
            raise ValueError(f"safetensors tensor {name!r} end offset {end} exceeds payload size {data_limit}.")
    return header_dict


def kernel_readers(path: Any) -> dict[str, Callable[..., NDArray[Any]]] | None:
    """The readers of SOURCES that have a kernel, on the SIMD kernels at path (simdkernel.so): {the type's name:
    read}, the same float32 several times faster, for Stream's readers. None where the kernels cannot be loaded."""
    return kernel_wideners(path, [(name, source.kernel, source.values, source.size) for name, source in SOURCES.items()
                                  if source.kernel])


# T956.1.3 & T956.2.3: automatic quantization_config detection and dispatch hooks (FP8 / AWQ / GPTQ)
def detect_quantization_config(config: dict[str, Any]) -> dict[str, Any] | None:
    """Detect FP8, AWQ, or GPTQ quantization settings from a Hugging Face config.json dict.

    Returns a normalized descriptor dict (`method` in {"fp8", "awq", "gptq"}) or None when unquantized.
    Raises ValueError for unsupported bit widths or malformed quantization_config.
    """
    cfg_obj: object = cast(object, config)
    if not isinstance(cfg_obj, dict):
        return None
    qcfg = config.get("quantization_config")
    if not qcfg:
        return None
    if not isinstance(qcfg, dict):
        raise ValueError("quantization_config must be a JSON object.")
    qcfg_dict = cast(dict[str, Any], qcfg)
    method = str(qcfg_dict.get("quant_method", "")).strip().lower()
    if method == "fp8" or str(qcfg_dict.get("fmt", "")).strip().lower() == "e4m3":
        raw_bs = qcfg_dict.get("weight_block_size")
        if raw_bs is None:
            block_size = (128, 128)
        elif isinstance(raw_bs, (list, tuple)) and len(cast(Sequence[Any], raw_bs)) == 2 and all(isinstance(v, int) and v > 0 for v in cast(Sequence[Any], raw_bs)):
            bs_seq = cast(Sequence[int], raw_bs)
            block_size = (int(bs_seq[0]), int(bs_seq[1]))
        else:
            raise ValueError(f"Invalid FP8 weight_block_size: {raw_bs!r}.")
        return {"method": "fp8", "fmt": "e4m3", "block_size": block_size}
    if method in ("awq", "gptq"):
        bits = qcfg_dict.get("bits", 4)
        if isinstance(bits, bool) or not isinstance(bits, int) or bits not in AWQ_GPTQ_SUPPORTED_BITS:
            raise ValueError(
                f"Unsupported {method.upper()} bit width {bits!r}; supported bit widths are {AWQ_GPTQ_SUPPORTED_BITS}."
            )
        group_size = qcfg_dict.get("group_size", 128)
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            raise ValueError(f"Invalid {method.upper()} group_size: {group_size!r}.")
        zero_point = bool(qcfg_dict.get("zero_point", not qcfg_dict.get("sym", False)))
        return {
            "method": method,
            "bits": int(bits),
            "group_size": group_size,
            "desc_act": bool(qcfg_dict.get("desc_act", False)),
            "zero_point": zero_point,
        }
    return detect_extended_quantization_config(qcfg_dict)


def dequantize_quantized_tensor(prefix: str, tensors: dict[str, NDArray[Any]], quant_info: dict[str, Any]) -> NDArray[Any]:
    """Dequantize a linear layer tensor prefix from a safetensors dict using detected quant_info."""
    method = quant_info.get("method")
    if method == "fp8":
        w_key = f"{prefix}.weight" if f"{prefix}.weight" in tensors else prefix
        s_key = f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in tensors else f"{prefix}_scale_inv"
        if w_key not in tensors:
            raise ValueError(f"Missing FP8 weight tensor {w_key!r}.")
        if s_key not in tensors:
            raise ValueError(f"Missing FP8 weight_scale_inv tensor {s_key!r}.")
        return dequantize_fp8_e4m3(tensors[w_key], tensors[s_key], block_size=quant_info.get("block_size", (128, 128)))
    if method == "awq":
        sym = bool(quant_info.get("sym", not quant_info.get("zero_point", True)))
        return dequantize_awq(
            tensors.get(f"{prefix}.qweight"),
            tensors.get(f"{prefix}.qzeros"),
            tensors.get(f"{prefix}.scales"),
            group_size=int(quant_info.get("group_size", 128)),
            bits=int(quant_info.get("bits", 4)),
            sym=sym,
        )
    if method == "gptq":
        sym = bool(quant_info.get("sym", not quant_info.get("zero_point", True)))
        return dequantize_gptq(
            tensors.get(f"{prefix}.qweight"),
            tensors.get(f"{prefix}.qzeros"),
            tensors.get(f"{prefix}.scales"),
            group_size=int(quant_info.get("group_size", 128)),
            g_idx=tensors.get(f"{prefix}.g_idx") if quant_info.get("desc_act") else None,
            bits=int(quant_info.get("bits", 4)),
            sym=sym,
        )
    return dequantize_extended_tensor(prefix, tensors, quant_info)


def diagnose_http_range_error(
    status: int | None,
    error_text: str = "",
    *,
    url: str = "",
) -> dict[str, str]:
    """T1136: Return structured diagnostic message and fallback guidance for HTTP Range / CORS errors."""
    target = url or "remote server"
    lower = error_text.lower()
    if status in (416, 405, 501):
        return {
            "kind": "range_unsupported",
            "message": f"HTTP Range リクエストが拒否されました (HTTP {status}: {target})。",
            "suggestion": "モデルファイルをローカルにダウンロードしてフォルダ読込（ドラッグ＆ドロップ）を利用するか、HTTP 206 Partial Content 対応の Hugging Face ミラーへ切り替えてください。",
        }
    if status == 200 and any(tok in lower for tok in ("content-range", "range", "content-length")):
        return {
            "kind": "range_unsupported",
            "message": f"サーバが HTTP 206 ではなく全量応答 (HTTP 200) を返しました ({target})。",
            "suggestion": "帯域消費を避けるため、ローカルフォルダ読込または Range 対応ミラーの利用を推奨します。",
        }
    if status == 206 and any(tok in lower for tok in ("content-range", "range", "mismatch", "wrong")):
        return {
            "kind": "range_unsupported",
            "message": f"HTTP 206 応答の Content-Range が不正または要求範囲と一致しません ({target}: {error_text})。",
            "suggestion": "Range 対応ミラーへ切り替えるか、モデルファイルをローカルに保存して読み込んでください。",
        }
    if any(tok in lower for tok in ("cors", "access-control", "failed to fetch", "networkerror", "load failed", "content-length")):
        return {
            "kind": "cors",
            "message": f"CORS または Range プリフライト制限により取得できませんでした ({target})。",
            "suggestion": "サーバ側で Access-Control-Allow-Origin と Access-Control-Expose-Headers (Content-Length, Content-Range) を許可するか、ローカルフォルダ読込または CORS 対応ミラーを利用してください。",
        }
    return {
        "kind": "network",
        "message": f"リモート重みの取得に失敗しました ({target}: status={status}, {error_text or 'network error'})。",
        "suggestion": "ネットワーク接続を確認して再試行するか、ローカルに保存したモデルフォルダから読み込んでください。",
    }


DEFAULT_MAX_FALLBACK_BYTES = 64 * 1024 * 1024
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


class HttpRangeError(RuntimeError):
    """Structured error raised when an HTTP Range request fails or hits a fallback guard (T3129)."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        url: str = "",
        diagnosis: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.url = url
        self.diagnosis = diagnosis or diagnose_http_range_error(status, message, url=url)


def parse_content_range(header_value: str | None) -> tuple[int, int, int | None] | None:
    """Parse an HTTP Content-Range header ('bytes start-end/total' or 'bytes start-end/*')."""
    if not header_value:
        return None
    match = _CONTENT_RANGE_RE.match(header_value.strip())
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total_raw = match.group(3)
    total = None if total_raw == "*" else int(total_raw)
    if start < 0 or end < start:
        return None
    if total is not None and end >= total:
        return None
    return start, end, total


def _parse_content_length(header_value: str | None) -> int | None:
    if not header_value:
        return None
    try:
        value = int(header_value.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


class _ReadableHttpResponse(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


def _stream_fallback_range(
    resp: _ReadableHttpResponse,
    *,
    url: str,
    start: int,
    end: int,
    max_bytes: int,
    chunk_size: int = 65536,
) -> bytes:
    """Stream an HTTP 200 response with a strict memory-cap guard to extract [start, end]."""
    expected_len = end - start + 1
    headers: Any = getattr(resp, "headers", {})
    content_length = _parse_content_length(headers.get("Content-Length"))
    if content_length is not None and content_length > max_bytes:
        msg = (
            f"HTTP 200 fallback response Content-Length ({content_length} bytes) "
            f"exceeds memory cap ({max_bytes} bytes) ({url})."
        )
        raise HttpRangeError(
            msg,
            status=200,
            url=url,
            diagnosis={
                "kind": "memory_cap",
                "message": msg,
                "suggestion": "帯域とメモリ保護のため全量フォールバックを中止しました。Range 対応ミラーまたはローカルフォルダ読込を利用してください。",
            },
        )

    buf = bytearray()
    seen = 0
    read_step = max(1, min(chunk_size, max_bytes))
    while len(buf) < expected_len:
        chunk = resp.read(read_step)
        if not chunk:
            break
        chunk_start = seen
        chunk_end = seen + len(chunk) - 1
        seen += len(chunk)

        if chunk_end >= start and chunk_start <= end:
            lo = max(start, chunk_start) - chunk_start
            hi = min(end, chunk_end) - chunk_start + 1
            buf.extend(chunk[lo:hi])

        if len(buf) >= expected_len:
            break
        if seen > max_bytes:
            msg = (
                f"HTTP 200 streaming fallback exceeded memory cap ({max_bytes} bytes) "
                f"before reaching byte {end} ({url})."
            )
            raise HttpRangeError(
                msg,
                status=200,
                url=url,
                diagnosis={
                    "kind": "memory_cap",
                    "message": msg,
                    "suggestion": "Content-Length 未設定の全量応答が上限を超えたため中断しました。Range 対応ミラーまたはローカルフォルダ読込を利用してください。",
                },
            )

    if len(buf) < expected_len:
        detail = f"truncated HTTP 200 streaming fallback: got {len(buf)} of {expected_len} requested bytes"
        diag = diagnose_http_range_error(200, f"missing Content-Range; {detail}", url=url)
        raise HttpRangeError(detail, status=200, url=url, diagnosis=diag)
    return bytes(buf)


def fetch_http_range(
    url: str,
    start: int,
    end: int,
    *,
    allow_streaming_fallback: bool = False,
    max_bytes: int = DEFAULT_MAX_FALLBACK_BYTES,
    timeout: float = 10.0,
    mirror_urls: Sequence[str] = (),
    chunk_size: int = 65536,
) -> bytes:
    """Fetch inclusive byte range [start, end] with explicit Range validation, mirror failover, and memory-cap guards (T3129)."""
    start_obj: object = cast(object, start)
    if isinstance(start_obj, bool) or not isinstance(start_obj, int) or start_obj < 0:
        raise ValueError(f"start must be a non-negative int, got {start!r}")
    end_obj: object = cast(object, end)
    if isinstance(end_obj, bool) or not isinstance(end_obj, int) or end_obj < start_obj:
        raise ValueError(f"end must be an int >= start ({start}), got {end!r}")
    max_obj: object = cast(object, max_bytes)
    if isinstance(max_obj, bool) or not isinstance(max_obj, int) or max_obj < 1:
        raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")

    expected_len = end_obj - start_obj + 1
    if expected_len > max_obj:
        raise ValueError(f"Requested range length {expected_len} exceeds max_bytes {max_bytes}.")

    candidates = [url, *mirror_urls]
    for idx, current_url in enumerate(candidates):
        has_more_mirrors = idx + 1 < len(candidates)
        req = urllib.request.Request(current_url, headers={"Range": f"bytes={start_obj}-{end_obj}"})
        try:
            resp: Any = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            reason = str(exc.reason or exc)
            exc.close()
            diag = diagnose_http_range_error(exc.code, reason, url=current_url)
            if diag["kind"] == "range_unsupported" and has_more_mirrors:
                continue
            raise HttpRangeError(diag["message"], status=exc.code, url=current_url, diagnosis=diag) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            diag = diagnose_http_range_error(None, str(exc), url=current_url)
            raise HttpRangeError(diag["message"], status=None, url=current_url, diagnosis=diag) from exc

        with resp:
            status: int | None = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            headers = resp.headers

            if status == 206:
                content_range = headers.get("Content-Range")
                parsed = parse_content_range(content_range)
                if parsed is None or parsed[0] != start_obj or parsed[1] != end_obj:
                    detail = f"wrong Content-Range {content_range!r} (expected bytes {start_obj}-{end_obj})"
                    diag = diagnose_http_range_error(206, detail, url=current_url)
                    if has_more_mirrors:
                        continue
                    raise HttpRangeError(diag["message"], status=206, url=current_url, diagnosis=diag)

                buf = bytearray()
                read_step = max(1, min(chunk_size, expected_len + 1))
                while len(buf) <= expected_len:
                    chunk = resp.read(read_step)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > expected_len:
                        detail = f"HTTP 206 response exceeded declared range length ({expected_len} bytes)"
                        diag = diagnose_http_range_error(206, f"range mismatch: {detail}", url=current_url)
                        raise HttpRangeError(diag["message"], status=206, url=current_url, diagnosis=diag)
                if len(buf) < expected_len:
                    detail = f"truncated HTTP 206 Range response: got {len(buf)} of {expected_len} bytes"
                    diag = diagnose_http_range_error(206, detail, url=current_url)
                    raise HttpRangeError(diag["message"], status=206, url=current_url, diagnosis=diag)
                return bytes(buf)

            if status == 200:
                if has_more_mirrors:
                    continue
                if not allow_streaming_fallback:
                    missing_cl = _parse_content_length(headers.get("Content-Length")) is None
                    detail = "missing Content-Range header on HTTP 200"
                    if missing_cl:
                        detail += "; missing Content-Length"
                    diag = diagnose_http_range_error(200, detail, url=current_url)
                    raise HttpRangeError(diag["message"], status=200, url=current_url, diagnosis=diag)
                return _stream_fallback_range(
                    resp,
                    url=current_url,
                    start=start_obj,
                    end=end_obj,
                    max_bytes=max_obj,
                    chunk_size=chunk_size,
                )

            diag = diagnose_http_range_error(status, f"unexpected HTTP status {status}", url=current_url)
            raise HttpRangeError(diag["message"], status=status, url=current_url, diagnosis=diag)

    raise AssertionError("unreachable")
