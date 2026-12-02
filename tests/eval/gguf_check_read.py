# gguf_check.py
# The check T74 needs before a GGUF reader is written: a mistake there does not raise, it only makes the text
# worse (the way T72 broke), so what "right" means is fixed first, on a real model, and the reader is held to it.
#
# The GGUF reading here is a reference of its own, written from the format's description and kept apart from
# src/python/llama2_convert.py on purpose: the reader that goes into the page must not share code with what checks it.
#
#   python3 tests/eval/gguf_check.py tensors <model.gguf> <directory of the same model: config.json, model.safetensors
#                                       or its shards and model.safetensors.index.json> [--original-vocabulary]
#       Every tensor of the GGUF against the Hugging Face one: its name, shape and relative error, and for the
#       q and k matrices which order the GGUF holds (Hugging Face's, or turned the way llama.cpp and llama2.c turn
#       them). For Q8_0, also how many int8 values equal what llama2_convert.quantize() makes of the original.
#       The embedding and the classifier also row by row (T136 stage 2), and Llama 3's rope_freqs.weight against
#       the engine's rope_frequencies() of the original's rope_scaling. The metadata against config.json (after
#       normalize()), and the vocabulary against tokenizer.json and tokenizer.model. T145: every tensor also against
#       the nearest of what a GGUF made the usual ways holds (TIGHT), and the rows that pass only against a Q8_0 of
#       the original are listed with their id, piece and norm. --original-vocabulary (stage 2:
#       the page takes the vocabulary from the original) shows a difference in the GGUF's vocabulary without
#       counting it. The last line is the summary as JSON. T136's third stage: GPT-2 (its Conv1D matrices, which
#       llama.cpp turns to (out, in), and its output.weight, a copy of the embedding) and GPT-NeoX (its
#       query_key_value, which llama.cpp splits into all of q, k, then v); the order found is said as for q and k.
#       T250's review: and the order found is a line of the check: a tensor in another order than the one the page's
#       reader puts back (reads_as(): a Llama's and a Granite's q and k turned, GPT-NeoX's query_key_value split, GPT-2's matrices
#       turned to (out, in), a Qwen's q and k as Hugging Face) is a mismatch, whatever its values (a GPT-NeoX GGUF of 2023
#       passed with "as Hugging Face" and was read into nonsense).
#       T235: a PQ2_0 GGUF (Prism ML's ternary blocks of 128) against the float16 safetensors of the same ternary
#       weights (the reference is the original's values, as for an F16 tensor), and yarn's factor and original context
#       against config.json's rope_scaling. Ternary-Bonsai 1.7B's is 8.7e-5 off at its worst tensor, not 0: a block here
#       and there has two magnitudes in the safetensors, 0.5% apart, and the larger one for all its values in the GGUF
#       (blk.0.attn_k.weight: one block of 16384, 63 values).
#       T236: a Qwen3.5 (hybrid attention), whose linear-attention layers llama.cpp names after a state-space model's
#       (ssm_*) and some of whose tensors it changes as it writes them: the norms with the 1 the model adds to them,
#       A_log as -exp(A_log), the convolution without its axis of one (as_llama_cpp_writes()); its metadata's heads,
#       interval and turned part of a head against config.json's. T245: one with more value heads than key heads (the
#       4B and up) must hold its value heads tiled, as llama.cpp writes them (tiled()) and the page reads them: the
#       order found is said for each such tensor, and Hugging Face's order there is a mismatch.
#   python3 tests/eval/gguf_check.py logits <out A> <out B> <text file> [tokens = 300]
#       Two converted checkpoints (the <out> of tests/eval/perplexity_prepare.py) on the same text: the largest logit
#       difference, how often the most likely token agrees, and the perplexity of each. The acceptance of T74 is
#       this between the int8 made from the GGUF and the int8 made from safetensors: top-1 agreement of 99% and
#       perplexity within 0.2% (exit 1 otherwise). That line holds for models whose int8 costs about 0.6% or less
#       (SmolLM2 135M, Pythia 410M): where it costs 1 to 3% (Pythia 70M and 160M, GPT-2), an int8 of the original
#       rounded again as well (its scales made float16) is outside it too (T136's third stage, the review).
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree import python_folder

sys.path.insert(0, python_folder(HERE.parent.parent))

# ------------------------------------------------------------------------------------------- the reference reader
# GGUF v2/v3: "GGUF", version u32, tensor count u64, metadata count u64, the metadata (key, type u32, value), the
# tensor infos (name, n_dims u32, dims u64 innermost first, type u32, offset u64), then the data, aligned to
# general.alignment (32 when absent). Offsets count from the start of the data.
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
F32, F16, Q8_0, BF16 = 0, 1, 8, 30
# T98: the 4- and 5-bit types of the GGUF files that are about int4, read only to measure them (widened to float32)
Q4_0, Q4_1, Q5_0, Q4_K, Q6_K = 2, 3, 6, 12, 14
# T235: the ternary type of Prism ML's fork of llama.cpp (Ternary-Bonsai), which the page reads (llama2_convert.pq2_0)
PQ2_0 = 142
# T230: its other ternary type, five values a byte in base 3 (Ternary Bonsai 2's smaller GGUF; llama2_convert.ptq1_0)
PTQ1_0 = 143
# T286.1: ggml's Q1_0, a sign a value (the 1-bit Bonsai; convert.readers.q1_0)
Q1_0 = 41
TYPE_NAMES = {F32: "F32", F16: "F16", Q8_0: "Q8_0", BF16: "BF16", Q4_0: "Q4_0", Q4_1: "Q4_1", Q5_0: "Q5_0",
              Q4_K: "Q4_K", Q6_K: "Q6_K", PQ2_0: "PQ2_0", PTQ1_0: "PTQ1_0", Q1_0: "Q1_0"}
# bytes per value: a block of 32 values (or a super-block of 256, or PQ2_0's and PTQ1_0's block of 128) and its scales
BYTES = {F32: 4, F16: 2, BF16: 2, Q8_0: 34 / 32, Q4_0: 18 / 32, Q4_1: 20 / 32, Q5_0: 22 / 32, Q4_K: 144 / 256, Q6_K: 210 / 256,
         PQ2_0: 34 / 128, PTQ1_0: 28 / 128, Q1_0: 18 / 128}


def half(raw):
    return raw.copy().view(np.float16).astype(np.float32)


def low_high(qs):
    """16 bytes of 4-bit values per block: the low halves are values 0..15, the high halves 16..31 (ggml's order)."""
    return np.concatenate([qs & 0x0F, qs >> 4], axis=1)


def widen_q4_0(raw):  # a float16 scale, 16 bytes: (q - 8) * d
    blocks = raw.reshape(-1, 18)
    return (low_high(blocks[:, 2:]).astype(np.float32) - 8) * half(blocks[:, :2])


def widen_q4_1(raw):  # a float16 scale and a float16 minimum, 16 bytes: q * d + m
    blocks = raw.reshape(-1, 20)
    return low_high(blocks[:, 4:]).astype(np.float32) * half(blocks[:, :2]) + half(blocks[:, 2:4])


def widen_q5_0(raw):  # a float16 scale, 32 fifth bits (u32), 16 bytes: (q | fifth << 4) - 16, times d
    blocks = raw.reshape(-1, 22)
    fifth = blocks[:, 2:6].copy().view("<u4")
    bits = (fifth >> np.arange(32, dtype=np.uint32)) & 1
    return ((low_high(blocks[:, 6:]) | (bits << 4)).astype(np.float32) - 16) * half(blocks[:, :2])


def widen_q4_k(raw):
    """Super-blocks of 256: float16 d and dmin, 12 bytes of eight 6-bit scales and eight 6-bit minimums, 128 bytes
    of 4-bit values. Sub-block j of 32: value * d * scale[j] - dmin * min[j]; the values go 64 at a time, the low
    halves of 32 bytes first, then their high halves."""
    blocks = raw.reshape(-1, 144)
    d, dmin, packed, qs = half(blocks[:, 0:2]), half(blocks[:, 2:4]), blocks[:, 4:16].astype(np.int32), blocks[:, 16:]
    scales, minimums = np.empty((len(blocks), 8), np.int32), np.empty((len(blocks), 8), np.int32)
    scales[:, :4], minimums[:, :4] = packed[:, 0:4] & 63, packed[:, 4:8] & 63
    scales[:, 4:] = (packed[:, 8:12] & 0x0F) | ((packed[:, 0:4] >> 6) << 4)
    minimums[:, 4:] = (packed[:, 8:12] >> 4) | ((packed[:, 4:8] >> 6) << 4)
    values = qs.reshape(-1, 4, 32)
    values = np.stack([values & 0x0F, values >> 4], axis=2).reshape(-1, 8, 32).astype(np.float32)
    return (values * (d * scales)[:, :, None] - (dmin * minimums)[:, :, None]).reshape(-1, 256)


def widen_q6_k(raw):
    """Super-blocks of 256: 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales (one per 16 values),
    a float16 d. Two halves of 128; in each, value l (0..31) of the four quarters is made of ql[l], ql[l + 32]
    (low and high nibbles) and the four 2-bit fields of qh[l], minus 32."""
    blocks = raw.reshape(-1, 210)
    ql, qh = blocks[:, :128].reshape(-1, 2, 64), blocks[:, 128:192].reshape(-1, 2, 32)
    scales, d = blocks[:, 192:208].copy().view(np.int8).astype(np.float32), half(blocks[:, 208:210])
    quarters = [(ql[:, :, :32] & 0x0F) | (((qh >> 0) & 3) << 4), (ql[:, :, 32:] & 0x0F) | (((qh >> 2) & 3) << 4),
                (ql[:, :, :32] >> 4) | (((qh >> 4) & 3) << 4), (ql[:, :, 32:] >> 4) | (((qh >> 6) & 3) << 4)]
    values = np.stack(quarters, axis=2).astype(np.float32) - 32  # (blocks, half, quarter, 32)
    scale = scales.reshape(-1, 2, 4, 2).repeat(16, axis=3)  # one per 16 values
    return (values * scale * d[:, :, None, None]).reshape(-1, 256)


def widen_pq2_0(raw):
    """Blocks of 128 (ggml-common.h's block_pq2_0 of the fork): a float16 d, then 32 bytes of two bits a value, a
    byte's lowest two bits its first value. (q - 1) * d: -d, 0, +d, and +2 d for the q of 3 a ternary file leaves unused."""
    blocks = raw.reshape(-1, 34)
    codes = (blocks[:, 2:, None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3
    return (codes.reshape(-1, 128).astype(np.float32) - 1) * half(blocks[:, :2])


def widen_ptq1_0(raw):
    """Blocks of 128 in 28 bytes (ggml-common.h's block_ptq1_0 of the fork): 24 bytes of five ternary values each, 2
    bytes of four, then a float16 d. A byte is ceil(256 v / 243) of the number v whose base 3 digits its values are
    (the first the most significant), so v is the byte times 243 over 256, rounded down, and its digits come out by
    division: another way to the same values than the converter's (which takes the high byte of three times the
    byte, digit after digit, as the fork does). The values of a block are not in the order of its bytes: the n-th
    digits of the first 16 bytes are values 16 n .. 16 n + 15, those of the next 8 values 80 + 8 n .., those of the
    last 2 values 120 + 2 n .. (four digits there, the fifth is nothing). (digit - 1) * d."""
    blocks = raw.reshape(-1, 28)
    numbers = (blocks[:, :26].astype(np.int64) * 243) >> 8
    digits = np.stack([numbers // 3 ** (4 - place) % 3 for place in range(5)], axis=1)  # (blocks, digit, byte)
    values = np.concatenate([digits[:, :, :16].reshape(-1, 80), digits[:, :, 16:24].reshape(-1, 40),
                             digits[:, :4, 24:26].reshape(-1, 8)], axis=1)
    return (values.astype(np.float32) - 1) * half(blocks[:, 26:])


def widen_q1_0(raw):
    """Blocks of 128 in 18 bytes (ggml-common.h's block_q1_0): a float16 d, then 16 bytes of a bit a value, value j bit
    j % 8 of byte j // 8 (the bits picked one by one here: the converter's reader unpacks them). +d where set, -d not."""
    blocks = raw.reshape(-1, 18)
    bits = (blocks[:, 2:, None] >> np.arange(8, dtype=np.uint8)) & 1
    return np.where(bits.reshape(-1, 128) == 1, np.float32(1), np.float32(-1)) * half(blocks[:, :2])


WIDEN = {Q4_0: (32, 18, widen_q4_0), Q4_1: (32, 20, widen_q4_1), Q5_0: (32, 22, widen_q5_0),
         Q4_K: (256, 144, widen_q4_k), Q6_K: (256, 210, widen_q6_k), PQ2_0: (128, 34, widen_pq2_0),
         PTQ1_0: (128, 28, widen_ptq1_0), Q1_0: (128, 18, widen_q1_0)}
# T610.5: the other super-blocks of 256 (the i-quants, Q2_K ...) by the converter's readers, which
# tests/lib/fork_readers.py holds to the C they were taken from: a reader that read them wrong would put a tensor in the
# order of 1 from the original, so they measure a GGUF the page keeps in its blocks (llm-jp-3.1 13B's IQ4_XS)
# T671: and the K types the converter reads and widens (Q3_K, Q5_K: a Q2_K or Q3_K_M GGUF of PFN's PLaMo 3 Translate
# holds some of its matrices in them), by its readers too (Q4_K and Q6_K stay this file's own)
from convert.superblocks import SUPERBLOCKS, WIDENED

for _name, (_ggml, _block, _read) in (*SUPERBLOCKS.items(), *WIDENED.items()):
    if _ggml not in WIDEN:
        WIDEN[_ggml], BYTES[_ggml], TYPE_NAMES[_ggml] = (256, _block, _read), _block / 256, _name


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, fmt):
        (value,) = struct.unpack_from(fmt, self.data, self.at)
        self.at += struct.calcsize(fmt)
        return value

    def string(self):
        size = self.take("<Q")
        self.at += size
        return bytes(self.data[self.at - size:self.at]).decode("utf-8", errors="replace")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item, count = self.take("<I"), self.take("<Q")
            return [self.value(item) for _ in range(count)]
        return self.take(SCALARS[kind])


def read_gguf(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    r = Reader(data)
    assert bytes(data[:4]) == b"GGUF", "not a GGUF file"
    r.at = 4
    version, tensors, entries = r.take("<I"), r.take("<Q"), r.take("<Q")
    assert version in (2, 3), f"GGUF version {version}: only 2 and 3 count tensors in 64 bits (1 used 32)"
    metadata = {}
    for _ in range(entries):
        key = r.string()
        metadata[key] = r.value(r.take("<I"))
    infos = {}
    for _ in range(tensors):
        name = r.string()
        dims = [r.take("<Q") for _ in range(r.take("<I"))]
        infos[name] = {"shape": tuple(reversed(dims)), "type": r.take("<I"), "offset": r.take("<Q")}
    alignment = metadata.get("general.alignment", 32)
    base = (r.at + alignment - 1) // alignment * alignment
    return version, metadata, infos, data, base


def tensor(info, data, base, first=0, last=None):
    """float32 values of rows first..last, and for Q8_0 also the int8 values and the float16 scales as stored."""
    shape = info["shape"]
    last = shape[0] if last is None else last
    row = math.prod(shape[1:]) if len(shape) > 1 else shape[0]
    if len(shape) > 1:
        shape = (last - first, *shape[1:])
    count = math.prod(shape)
    size = BYTES.get(info["type"], 0)
    start = base + info["offset"] + int(first * row * size)
    if info["type"] == F32:
        return np.frombuffer(data, np.float32, count, start).reshape(shape), None
    if info["type"] == F16:
        return np.frombuffer(data, np.float16, count, start).astype(np.float32).reshape(shape), None
    if info["type"] == BF16:
        wide = np.frombuffer(data, np.uint16, count, start).astype(np.uint32) << 16
        return wide.view(np.float32).reshape(shape), None
    if info["type"] == Q8_0:
        # blocks of 32: a float16 scale, then 32 int8
        blocks = np.frombuffer(data, np.uint8, count // 32 * 34, start).reshape(-1, 34)
        scales = blocks[:, :2].copy().view(np.float16).reshape(-1)
        values = blocks[:, 2:].copy().view(np.int8)
        return (values * scales.astype(np.float32)[:, None]).reshape(shape), (values, scales)
    if info["type"] in WIDEN:
        values, block_bytes, widen = WIDEN[info["type"]]
        raw = np.frombuffer(data, np.uint8, count // values * block_bytes, start)
        return widen(raw).reshape(shape), None
    raise ValueError(f"type {info['type']} is not one this reads ({', '.join(TYPE_NAMES.values())})")


# ------------------------------------------------------------------------------------------- names and orders
# llama.cpp's names and Hugging Face's, for each architecture: the tensors outside the layers, where a layer's go,
# and the layer's. GPT-2's are openai-community/gpt2's (no "transformer." in front; check_tensors() tries both), and
# its output.weight is the copy of the embedding llama.cpp writes for a GPT-2 (T136's third stage)
NAMES = {
    "llama": ({"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
               "output.weight": "lm_head.weight"}, "model.layers.{}.",
              {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj",
               "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
               "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}),
    "gpt2": ({"token_embd.weight": "wte.weight", "position_embd.weight": "wpe.weight", "output_norm.weight": "ln_f.weight",
              "output_norm.bias": "ln_f.bias", "output.weight": "wte.weight"}, "h.{}.",
             {"attn_norm": "ln_1", "attn_qkv": "attn.c_attn", "attn_output": "attn.c_proj", "ffn_norm": "ln_2",
              "ffn_up": "mlp.c_fc", "ffn_down": "mlp.c_proj"}),
    "gptneox": ({"token_embd.weight": "gpt_neox.embed_in.weight", "output_norm.weight": "gpt_neox.final_layer_norm.weight",
                 "output_norm.bias": "gpt_neox.final_layer_norm.bias", "output.weight": "embed_out.weight"},
                "gpt_neox.layers.{}.",
                {"attn_norm": "input_layernorm", "attn_qkv": "attention.query_key_value", "attn_output": "attention.dense",
                 "ffn_norm": "post_attention_layernorm", "ffn_up": "mlp.dense_h_to_4h", "ffn_down": "mlp.dense_4h_to_h"}),
}
NAMES["qwen2"] = NAMES["llama"]
# T203: a Qwen3's are a Llama's and the norms of each head of q and k
NAMES["qwen3"] = (NAMES["llama"][0], NAMES["llama"][1],
                  {**NAMES["llama"][2], "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"})
# T236: a Qwen3.5's (llama.cpp's conversion/qwen.py and gguf-py's tensor_mapping.py at dcd387a4: the second norm is
# post_attention_norm here, a linear-attention layer's tensors are attn_qkv, attn_gate and ssm_*). The names are those
# of the language model saved alone; the vision-language checkpoint has "model.language_model." (check_tensors() tries
# both)
NAMES["qwen35"] = (NAMES["llama"][0], NAMES["llama"][1],
                   {**NAMES["qwen3"][2], "post_attention_norm": "post_attention_layernorm",
                    "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z",
                    "ssm_alpha": "linear_attn.in_proj_a", "ssm_beta": "linear_attn.in_proj_b",
                    "ssm_conv1d": "linear_attn.conv1d", "ssm_norm": "linear_attn.norm", "ssm_out": "linear_attn.out_proj"})
# and the two whose names llama.cpp changes whole: dt_bias is written as dt_proj.bias, A_log has no ".weight"
WHOLE = {"qwen35": {"ssm_dt.bias": "linear_attn.dt_bias", "ssm_a": "linear_attn.A_log"}}
# T260: an LFM2's (llama.cpp's conversion/lfm2.py and gguf-py's tensor_mapping.py at f1cee994): the last norm, which the
# model calls embedding_norm, is token_embd_norm; a convolution layer's three tensors are shortconv.*; the FFN's w1, w3
# and w2 are the gate, up and down
NAMES["lfm2"] = ({"token_embd.weight": "model.embed_tokens.weight", "token_embd_norm.weight": "model.embedding_norm.weight",
                  "output.weight": "lm_head.weight"}, "model.layers.{}.",
                 {"attn_norm": "operator_norm", "ffn_norm": "ffn_norm", "attn_q": "self_attn.q_proj",
                  "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.out_proj",
                  "attn_q_norm": "self_attn.q_layernorm", "attn_k_norm": "self_attn.k_layernorm",
                  "ffn_gate": "feed_forward.w1", "ffn_up": "feed_forward.w3", "ffn_down": "feed_forward.w2",
                  "shortconv.in_proj": "conv.in_proj", "shortconv.conv": "conv.conv", "shortconv.out_proj": "conv.out_proj"})

# T261.3: a Gemma 3's (llama.cpp's conversion/gemma.py and src/models/gemma3.cpp at 4413a192): the norm behind the
# attention is post_attention_norm and the one behind the FFN post_ffw_norm, and ffn_norm is the one in front of the
# FFN (transformers' pre_feedforward_layernorm, where a Llama's ffn_norm is its post_attention_layernorm). The
# classifier is the embedding (no output.weight). Written out here rather than taken from the converter's family
NAMES["gemma3"] = ({"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
                    "output.weight": "lm_head.weight"}, "model.layers.{}.",
                   {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
                    "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm",
                    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
                    "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
                    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"})
# T343: a Spark-X2.5's (XHToken's own GGUFs, docs/notes/t339-spark-x-2026-10-15.md): q, k and v one matrix as the
# original's (attn_qkv, in Hugging Face's order: nothing turned), the gate of each head attn_gate, the embedding
# model.embedding. The norms are the weights as they are. Written out here rather than taken from the converter's family
NAMES["spark2_5"] = ({"token_embd.weight": "model.embedding.weight", "output_norm.weight": "model.norm.weight",
                      "output.weight": "lm_head.weight"}, "model.layers.{}.",
                     {"attn_norm": "input_layernorm", "attn_qkv": "self_attn.q_k_v_proj", "attn_gate": "self_attn.g_proj",
                      "attn_output": "self_attn.out_proj", "ffn_norm": "post_attention_layernorm",
                      "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"})

# T529: a Gemma 4's (llama.cpp's conversion/gemma.py's Gemma4Model, gguf-py's constants.py and tensor_mapping.py at
# b76b1337): a Gemma 3's, and the embeddings of every layer outside the layers (per_layer_*) and in them (inp_gate, proj,
# post_norm), and the number a layer ends with, whose name llama.cpp changes whole (layer_scalar, written with a
# ".weight"). The names are those of the language model saved alone; the published checkpoint is the whole model's,
# "model.language_model." (original_name() tries both). Written out here rather than taken from the converter's family
NAMES["gemma4"] = ({**NAMES["gemma3"][0], "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
                    "per_layer_model_proj.weight": "model.per_layer_model_projection.weight",
                    "per_layer_proj_norm.weight": "model.per_layer_projection_norm.weight"}, "model.layers.{}.",
                   {**NAMES["gemma3"][2], "inp_gate": "per_layer_input_gate", "proj": "per_layer_projection",
                    "post_norm": "post_per_layer_input_norm"})
WHOLE["gemma4"] = {"layer_output_scale.weight": "layer_scalar"}
# T612.2: a Gemma 2's (llama.cpp's conversion/gemma.py's Gemma2Model): a Gemma 3's names, with no norm of the heads
NAMES["gemma2"] = NAMES["gemma3"]
# T649.4: a PLaMo 3's (llama.cpp's conversion/plamo.py's Plamo3Model, gguf-py's tensor_mapping.py and
# src/models/plamo3.cpp at 67107ac3): q, k and v one matrix as the original's (attn_qkv), the gate and the up of the FFN
# one too (ffn_up: the original's gate_up_proj), the norms behind the attention and the FFN named without a ".weight"
# (post_attention_norm, post_ffw_norm). The layers are model.layers.layers. Written out here rather than taken from the
# converter's family
NAMES["plamo3"] = ({"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
                    "output.weight": "lm_head.weight"}, "model.layers.layers.{}.",
                   {"attn_norm": "pre_mixer_norm", "attn_qkv": "mixer.qkv_proj", "attn_q_norm": "mixer.q_norm",
                    "attn_k_norm": "mixer.k_norm", "attn_output": "mixer.o_proj", "ffn_norm": "pre_mlp_norm",
                    "ffn_up": "mlp.gate_up_proj", "ffn_down": "mlp.down_proj"})
WHOLE["plamo3"] = {"post_attention_norm": "post_mixer_norm.weight", "post_ffw_norm": "post_mlp_norm.weight"}
# what llama.cpp adds to each norm of a PLaMo 3 (Plamo3Model.modify_tensors: the model's offsets), by the original's name
PLAMO3_ADDED = {"post_mixer_norm.weight": 1.0 / 5, "post_mlp_norm.weight": 1.0 / 5 ** 1.5}


def hugging_face_name(name, arch="llama"):
    """blk.3.attn_q.weight -> model.layers.3.self_attn.q_proj.weight (Llama; T74 starts with it). None for a
    tensor Hugging Face has no counterpart of (rope_freqs.weight: llama.cpp's table of Llama 3's RoPE scaling,
    made from config.json's rope_scaling, checked on its own)."""
    fixed, layer, parts = NAMES.get(arch, NAMES["llama"])
    if name in fixed:
        return fixed[name]
    pieces = name.split(".", 2)
    if len(pieces) != 3 or pieces[0] != "blk":
        return None
    _, number, rest = pieces
    if rest in WHOLE.get(arch, {}):
        return f"{layer.format(number)}{WHOLE[arch][rest]}"
    if "." not in rest:
        return None
    tensor, kind = rest.rsplit(".", 1)  # .weight, or .bias (Qwen2's q, k and v)
    return f"{layer.format(number)}{parts[tensor]}.{kind}" if tensor in parts else None


def as_llama_cpp_writes(target, original, arch):
    """What llama.cpp's converter makes of a Qwen3.5's tensor besides quantizing it (T236, conversion/qwen.py's
    Qwen3NextModel.modify_tensors at dcd387a4), and what it is called here: the norms with the 1 the model adds to them
    (all but a linear-attention layer's own), A_log as -exp(A_log), the convolution without its axis of one. Written
    out here rather than taken from llama2_convert.transformed, which is what is being checked. T260: an LFM2's
    convolution comes without its axis of one too (conversion/lfm2.py's modify_tensors), and nothing else of it is
    changed. T261.3: a Gemma 3's norms are written with their 1, as a Qwen3.5's."""
    if arch == "lfm2" and target.endswith(".conv.conv.weight"):
        return original.reshape(original.shape[0], original.shape[-1]), "(channels, taps)"
    if arch in ("gemma3", "gemma2") and target.endswith("norm.weight"):
        # T261.3: a Gemma 3's norms, every one of them (the heads' too), with the 1 the model adds to them (conversion/
        # gemma.py's Gemma3Model.norm_shift: a tensor whose name ends in norm.weight). The embedding is stored as it is
        # (llama.cpp multiplies the row by sqrt(dim) at run time). T612.2: a Gemma 2's as well (Gemma2Model.modify_tensors)
        return original.astype(np.float32) + np.float32(1), "1 + weight"
    if arch == "plamo3" and target.endswith("norm.weight"):
        # T649.4: every norm of a PLaMo 3 with what the model adds to it, 1 but behind the attention and the FFN
        added = next((c for name, c in PLAMO3_ADDED.items() if target.endswith(name)), 1.0)
        return (original.astype(np.float32) + np.float32(added)).astype(np.float32), f"{added:.4g} + weight"
    if arch != "qwen35":
        return original, ""
    if target.endswith(".A_log"):
        return -np.exp(original.astype(np.float32)), "-exp(A_log)"
    if target.endswith(".conv1d.weight"):
        return original.reshape(original.shape[0], original.shape[-1]), "(channels, taps)"
    if target.endswith("norm.weight") and not target.endswith("linear_attn.norm.weight"):
        return original.astype(np.float32) + np.float32(1), "1 + weight"
    return original, ""


# T245: where a Qwen3.5's linear-attention layer has the value heads along an axis of a tensor, by the GGUF's name:
# (whether q and k stand before them, whether a head has linear_value_head_dim entries there or one, the axis). From
# llama.cpp's conversion/qwen.py at dcd387a4, _LinearAttentionVReorderBase.modify_tensors (lines 584 to 633): the rows
# of in_proj_qkv after q and k, the rows of in_proj_z, of in_proj_a and in_proj_b (one to a head), the entries of
# A_log and dt_bias, the convolution's channels after q's and k's, and the columns of out_proj. Not the norm of a value
# head (ssm_norm: one for all the heads). The newest conversion/qwen.py (e358d591, 2026-10-01) is the same file
VALUE_HEADS = {"attn_qkv.weight": (True, True, 0), "attn_gate.weight": (False, True, 0),
               "ssm_alpha.weight": (False, False, 0), "ssm_beta.weight": (False, False, 0),
               "ssm_dt.bias": (False, False, 0), "ssm_a": (False, False, 0),
               "ssm_conv1d.weight": (True, True, 0), "ssm_out.weight": (False, True, 1)}
TILED, UNTILED = "value heads tiled (llama.cpp's order)", "value heads as Hugging Face (not llama.cpp's order)"
# T286.5: a tensor whose value heads are the same in either order (the 1-bit Bonsai 27B's dt_bias or A_log in 18 of its
# 48 linear-attention layers: every value head alike), which no order of the file can be told from, nor
# read wrong by
EITHER = "value heads the same in either order"


def value_heads(name, config):
    """(first, key heads, value heads to a key head, entries to a head, axis) of the value heads in this GGUF tensor
    of a Qwen3.5 with more value heads than key heads, else None (T245)."""
    keys, values = config.get("linear_num_key_heads", 16), config.get("linear_num_value_heads", 32)
    part = name.split(".", 2)[-1] if name.startswith("blk.") else None
    if part not in VALUE_HEADS or values == keys:
        return None
    after_keys, of_a_head, axis = VALUE_HEADS[part]
    return (2 * keys * config.get("linear_key_head_dim", 128) if after_keys else 0, keys, values // keys,
            config.get("linear_value_head_dim", 128) if of_a_head else 1, axis)


def tiled(w, first, keys, per, size, axis):
    """What llama.cpp's converter does to the value heads of a Qwen3.5 whose key heads have per value heads each
    (_reorder_v_heads): Hugging Face holds them grouped, the per value heads of key head 0, then those of key head 1;
    the GGUF holds every key head's first value head, then every key head's second, ... What stands before first along
    the axis (q and k) stays. Written out here rather than taken from llama2_convert.untiled, which is what is being
    checked."""
    w = np.moveaxis(w, axis, 0)
    heads = w[first:].reshape(keys, per, size, *w.shape[1:]).swapaxes(0, 1).reshape(w.shape[0] - first, *w.shape[1:])
    return np.ascontiguousarray(np.moveaxis(np.concatenate([w[:first], heads]), 0, axis))


def turned(w, heads):
    """What llama.cpp's convert_hf_to_gguf.py does to q and k (the same turn as llama2.c's export): the two
    halves of each head, as Hugging Face keeps them for rotate_half, back to adjacent pairs. Written out here
    rather than taken from llama2_convert.permute_heads, which is what is being checked."""
    rows = w.shape[0] // heads
    return w.reshape(heads, 2, rows // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def split(w, heads):
    """What llama.cpp's convert_hf_to_gguf.py does to GPT-NeoX's query_key_value (and its bias): q, k and v of each
    head in turn, as Hugging Face keeps them, to all of q, then all of k, then all of v. Written out here rather than
    taken from llama2_convert.unsplit, which is what is being checked."""
    return w.reshape(heads, 3, w.shape[0] // heads // 3, *w.shape[1:]).swapaxes(0, 1).reshape(w.shape)


TURNED = ("llama", "granite", "smollm3")  # (T255: a SmolLM3 is a Llama to llama.cpp's converter) whose q and k llama.cpp's converter turns, and the reader (gguf_model) turns back


def reads_as(arch, name, conv1d=False):
    """The order the page's reader (llama2_convert.gguf_model) takes this tensor to be in, for the tensors whose order
    GGUF files differ in; None for the others. llama.cpp's converter turns q and k of a Llama and a Granite only (a
    Qwen2's and Qwen3's stay as Hugging Face has them), splits GPT-NeoX's query_key_value into all of q, then k, then v,
    and turns GPT-2's Conv1D matrices to (out, in); the reader puts back exactly those. A GGUF in the other order holds
    the very values (T250's review: mmnga's 2023 GGUF of stockmark's GPT-NeoX keeps query_key_value as Hugging Face
    does, from before llama.cpp split it, and passed every line of the table) and is read into nonsense without a
    word: a line of its own here, not only a note of which order the check found."""
    if name.endswith(("attn_q.weight", "attn_k.weight", "attn_q.bias", "attn_k.bias")):
        return "turned (llama2.c order)" if arch in TURNED else "as Hugging Face"
    if arch == "gptneox" and name.endswith(("attn_qkv.weight", "attn_qkv.bias")):
        return "split (q, k, v)"
    if conv1d:
        return "transposed (out, in)"
    return None


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


# ------------------------------------------------------------------------------------------- the vocabularies
def protobuf(data):
    """(field, value) of one protobuf message, nested messages as bytes: enough of the format for a sentencepiece
    model (again apart from llama2_convert's own reader)."""
    i = 0

    def varint():
        nonlocal i
        value = shift = 0
        while True:
            byte = data[i]
            i += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return value

    while i < len(data):
        key = varint()
        kind = key & 7
        if kind == 0:
            yield key >> 3, varint()
        elif kind in (1, 5):
            i += 8 if kind == 1 else 4
            yield key >> 3, data[i - (8 if kind == 1 else 4):i]
        elif kind == 2:
            size = varint()
            i += size
            yield key >> 3, data[i - size:i]
        else:
            raise ValueError(f"protobuf wire type {kind}")


