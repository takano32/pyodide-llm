"""Static benchmark table/spec generator and float64 parity checks for benchmark.zip (T3136.2.1, T3157.2.1)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

__all__ = [
    "BENCHMARK_CONSTANTS",
    "NAN_READINGS",
    "ROUNDS_SPEC",
    "SECTIONS",
    "SECTION_STATES",
    "SECTION_TITLES",
    "TABLE_COPY",
    "TABLE_SPECS",
    "build_static_tables_spec",
    "collect_warnings",
    "format_summary_rows",
    "serialize_tables_spec",
    "validate_float64_parity",
]

SECTIONS: Final[tuple[str, ...]] = (
    "device",
    "cpu",
    "model",
    "gpu",
    "nextgen",
    "storage",
    "line",
    "memory",
)

SECTION_TITLES: Final[dict[str, str]] = {
    "device": "This browser",
    "cpu": "CPU",
    "model": "Model",
    "gpu": "GPU",
    "nextgen": "Next-gen kernels",
    "storage": "Storage",
    "line": "Line",
    "memory": "Page memory",
}

SECTION_STATES: Final[dict[str, dict[str, str]]] = {
    "ok": {"shown": "done"},
    "none": {"shown": "not in this browser", "said": "found nothing to run on here"},
    "wrong": {"shown": "WRONG", "said": "computed something wrong"},
    "error": {"shown": "failed", "said": "failed"},
}

TABLE_SPECS: Final[dict[str, dict[str, Any]]] = {
    "summary": {
        "section": "summary",
        "columns": ("section", "status", "headline"),
    },
    "cpu": {
        "section": "cpu",
        "columns": ("kernel", "threads", "gflops", "ms"),
    },
    "gpu": {
        "section": "gpu",
        "columns": ("kernel", "packing", "gb_per_s", "ms", "max_abs_err"),
    },
    "layersteps": {
        "section": "gpu",
        "columns": ("step", "ms", "share_pct"),
    },
    "nextgen": {
        "section": "nextgen",
        "columns": ("case", "backend", "ms", "max_abs_err"),
    },
    "storage": {
        "section": "storage",
        "columns": ("backend", "write_mb_s", "read_mb_s", "quota_mb"),
    },
    "memory": {
        "section": "memory",
        "columns": ("metric", "bytes", "limit_bytes"),
    },
    "nan": {
        "section": "gpu",
        "columns": ("check", "nan_count", "inf_count", "status"),
    },
}

BENCHMARK_CONSTANTS: Final[dict[str, Any]] = {
    "cpu_speed_key": "benchmark:cpu",
    "usage_key": "gpu:usage",
    "usage_decay": 0.8,
    "repository": "takano32/pyodide-llm",
    "questions": (
        {"name": "Device", "example": "e.g. Pixel 8, MacBook Air M2, a desktop with a Ryzen 7 7700"},
        {"name": "OS", "example": "e.g. Android 16, macOS 26, Windows 11"},
        {"name": "Browser", "example": "e.g. Chrome 148, Safari 26, Firefox 150"},
    ),
    "report_comment": "<!-- the page's Markdown, as the page wrote it: please leave it as it is -->",
    "report_limit": 7000,
    "too_long": "The results were too long for the link and are on your clipboard: please paste them here.",
    "paste": "The whole report is on your clipboard: please paste it below.",
    "download_mbps": 8.3,
    "bridge_rounds": 2000,
    "mobile_guard_max_buffer_bytes": 1024 * (2**20),
    "path_prompts": (64, 256),
    "path_writes": 64,
    "stopped_while_timed": "a software thread stopped while timed, and one thread went on",
    "no_shared_memory": "no shared memory here",
    "prompt_counts": (1, 16, 64),
    "quick_prompt_counts": (16, 64),
    "mobile_prompt_counts": (16,),
    "quantized_model": "Llama 3.2 1B",
}

ROUNDS_SPEC: Final[dict[str, Any]] = {
    "default": (
        {"name": "everything", "without": ()},
        {"name": "everything, before", "without": ()},
        {"name": "without the kernels", "without": ("kernels",)},
        {"name": "everything, after", "without": ()},
    ),
    "full": (
        {"name": "NumPy only", "without": ("kernels",)},
        {"name": "the kernels, int8 widened", "without": ("int8", "relaxed", "sampler", "kv16")},
        {"name": "int8 kept as int8", "without": ("relaxed", "sampler", "kv16")},
        {"name": "relaxed SIMD", "without": ("sampler", "kv16")},
        {"name": "sampling in the kernel", "without": ("kv16",)},
        {"name": "float16 keys and values", "without": ()},
    ),
    "drift_line": 0.9,
    "severe_drift_line": 0.75,
    "memory_unsaid": (
        "this browser does not say how much memory the device has, and this round widens every weight "
        "to float32 (four bytes a weight: about 1.2 GB in all with llm-jp-3 150M), which took an iPhone's tab down"
    ),
    "header": ("| what ran | tok/s | ready | backend |", "|---|---|---|---|"),
}

_NAN_STREAM: Final[str] = "a NaN or an infinity of a layer reaches the logits, which T219's sampler refuses"
_NAN_ALL_LOW: Final[str] = "T219's sampler refuses logits that are all −Inf"
_NAN_SCALE: Final[str] = (
    "T241: a group's NaN scale times its integer sum (0 where its values are) stays NaN, "
    "and so does the sum it is added to"
)
_NAN_MASKED: Final[str] = "the attention's mask (FLOAT_MIN) and the sampler's −Inf logit weigh 0"
_NAN_SOFTMAX: Final[str] = "the attention carries a NaN or an infinite score through its softmax"
_NAN_FFN: Final[str] = "the FFN carries a gate that is no finite number"
_NAN_BITS: Final[str] = "T219's sampler and T241's quantizing see what is no finite number by its bits"
_NAN_KV: Final[str] = (
    "the CPU refuses keys and values the GPU wrote where a float16 of them is no finite number "
    "(its exponent all ones)"
)
_NAN_KV_READ: Final[str] = "the attention reads the cache's float16 keys and values so"
_NAN_F16: Final[str] = "llama.cpp's f16 tiles of a prompt and the f16 attention carry a NaN"
_NOT_FINITE: Final[tuple[str, ...]] = ("NaN", "+Inf", "−Inf")

NAN_READINGS: Final[dict[str, dict[str, Any]]] = {
    "a NaN loaded and stored": {"wants": ["NaN"], "relied": _NAN_STREAM},
    "+Inf loaded and stored": {"wants": ["+Inf"], "relied": _NAN_STREAM},
    "−Inf loaded and stored": {"wants": ["−Inf"], "relied": _NAN_ALL_LOW},
    "1.5 + NaN": {"wants": ["NaN"], "relied": _NAN_STREAM},
    "NaN × 0": {"wants": ["NaN"], "relied": _NAN_SCALE},
    "+Inf × 0": {"wants": ["NaN"]},
    "NaN × 0 + 1": {"wants": ["NaN"], "relied": _NAN_SCALE},
    "+Inf × 0 + 1": {"wants": ["NaN"], "relied": _NAN_SCALE},
    "fma(NaN, 0, 1)": {"wants": ["NaN"], "relied": _NAN_SCALE},
    "+Inf − +Inf": {"wants": ["NaN"]},
    "exp(NaN)": {"wants": ["NaN"]},
    "exp(+Inf)": {"wants": ["+Inf"]},
    "exp(−Inf)": {"wants": ["0"], "relied": _NAN_MASKED},
    "max(NaN, 1)": {"wants": ["NaN"]},
    "max(1, NaN)": {"wants": ["NaN"]},
    "min(NaN, 1)": {"wants": ["NaN"]},
    "clamp(NaN, −9, 9)": {"wants": ["NaN"]},
    "tanh(NaN)": {"wants": ["NaN"]},
    "SiLU of a NaN gate": {"wants": ["NaN"], "relied": _NAN_FFN},
    "SiLU of a −Inf gate": {"wants": list(_NOT_FINITE), "relied": _NAN_FFN},
    "GEGLU of a NaN gate": {"wants": ["NaN"], "relied": _NAN_FFN},
    "softmax of the scores 1 and NaN": {"wants": ["NaN"], "relied": _NAN_SOFTMAX},
    "softmax of the scores NaN and 1": {"wants": ["NaN"], "relied": _NAN_SOFTMAX},
    "softmax of the scores 1 and +Inf": {"wants": list(_NOT_FINITE), "relied": _NAN_SOFTMAX},
    "online softmax of the blocks 1 and NaN": {"wants": ["NaN"], "relied": _NAN_SOFTMAX},
    "online softmax of the blocks 1 and +Inf": {"wants": list(_NOT_FINITE), "relied": _NAN_SOFTMAX},
    "NaN × 2 found by its bits": {"wants": ["yes"], "relied": _NAN_BITS},
    "+Inf × 2 found by its bits": {"wants": ["yes"], "relied": _NAN_BITS},
    "3e38 × 1 taken by its bits for a finite number": {"wants": ["yes"], "relied": _NAN_BITS},
    "NaN × 2 found by x != x": {"wants": ["yes"]},
    "pack2x16float(NaN)": {"wants": list(_NOT_FINITE), "relied": _NAN_KV},
    "pack2x16float(+Inf)": {"wants": list(_NOT_FINITE), "relied": _NAN_KV},
    "pack2x16float(−Inf)": {"wants": list(_NOT_FINITE), "relied": _NAN_KV},
    "pack2x16float(1e6), past float16's largest": {"wants": ["+Inf"]},
    "unpack2x16float of a float16 NaN": {"wants": ["NaN"], "relied": _NAN_KV_READ},
    "unpack2x16float of a float16 +Inf": {"wants": ["+Inf"], "relied": _NAN_KV_READ},
    "f16(NaN)": {"wants": list(_NOT_FINITE), "relied": _NAN_F16},
    "f16(+Inf)": {"wants": list(_NOT_FINITE), "relied": _NAN_F16},
    "f16(70000), past float16's largest": {"wants": ["+Inf"]},
    "a float16 NaN × 1 in f16": {"wants": ["NaN"], "relied": _NAN_F16},
    "a float16 NaN + 1 in f16": {"wants": ["NaN"], "relied": _NAN_F16},
    "f32 of a float16 NaN": {"wants": ["NaN"], "relied": _NAN_F16},
}

TABLE_COPY: Final[dict[str, Any]] = {
    "cells": {
        "lost_no_ratios": "none: the device was lost, and the times after it are no GPU's",
        "fallback_no_ratios": "none on a fallback adapter: its times are no GPU's",
    },
    "device": {
        "header": ("| feature | here |", "|---|---|"),
        "rows": (
            "logical cores",
            "memory the browser says",
            "WebAssembly SIMD",
            "relaxed SIMD",
            "64-bit memory (models past 4 GB)",
            "cross-origin isolated (software threads)",
            "WebGPU in a worker",
            "private file system, writable in place",
            "storage the browser grants",
        ),
    },
    "memory": {
        "header": ("| held | how it ended |", "|---:|---|"),
        "limit_max": "it held the most one 32-bit WebAssembly memory holds",
        "limit_asked": "it held all it was asked to",
        "hidden_tail": (
            ". A phone ends a hidden page far sooner than one in front, so this is not the limit: "
            "run it again and keep this page in front until it ends."
        ),
        "before_note": "What the page used before it began is not counted.",
    },
    "nextgen": {
        "header": (
            "| kernel | shape | CPU ms | CPU tok/s | CPU GFLOP/s | GPU ms | GPU tok/s | GPU GFLOP/s | GPU ÷ CPU |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ),
        "no_result": "nextgen worker returned no result",
        "cpu_only": "WebGPU unavailable (CPU only)",
    },
    "storage": {
        "no_opfs": "no private file system that a worker can write in place here",
        "line_header": ("| fetched | size | first byte | speed |", "|---|---:|---:|---:|"),
        "paced_header": ("| huggingface.co read no faster than | got | within 10% |", "|---:|---:|---|"),
        "site_label": "this site: a part of the model",
        "hf_label": "huggingface.co: a range of a model",
        "write_rows": (
            "in order, one flush",
            "far apart, one flush",
            "far apart, a flush and a record each piece",
        ),
    },
    "report": {
        "reports_header": (
            "| device | OS | browser | model | logical cores | tok/s | without the kernels | backend | report |",
            "|---|---|---|---|---:|---:|---:|---|---|",
        ),
    },
    "markdown_table": {
        "header": ("| Section | Metric | Value | Notes |", "| --- | --- | ---: | --- |"),
        "missing_value": "—",
        "empty_label": "No benchmark results",
        "decimals": 2,
    },
    "nan": {
        "head": (
            "**NaN and infinities** (T263): each case once on this device, a thread a case, what it made read back as its bits. "
            "The engine sees a value that is no finite number by its bits, never by comparing floats (WGSL lets a device assume there is none), "
            "and its marks hold only where a NaN or an infinity comes through the arithmetic, the stores and the conversions to float16 as one: "
            "a mark that does not hold here says so in its row, and is among the warnings. The rows no mark stands on are there for what this device does: "
            "a device may give either there (max() of a NaN, clamp(), x != x), and they are no warning."
        ),
        "header": ("| case | should make | it made | what stands on it |", "|---|---|---|---|"),
        "mark_none_ieee": "nothing: as IEEE 754 has it",
        "mark_none": "nothing",
    },
    "path": {
        "header": ("| the page | as chosen | CPU only | GPU only | GPU ÷ CPU |", "|---|---|---|---|---|"),
    },
    "ternary": {
        "what": {
            "matrix": "a token's matrix × vector",
            "tile": "a prompt's tile",
            "layer": "a layer of a token",
        },
        "signed": "ternary, the codes made signed (engine)",
        "sums": "ternary, the codes as they are less Σa",
        "table": "ternary, the codes made signed by a table",
        "others": (
            {"name": "ternary, the codes as they are less Σa", "said": "the codes as they are less Σa"},
            {"name": "ternary, the codes made signed by a table", "said": "the codes made signed by a table"},
        ),
        "head_prefix": (
            "**Ternary weights** (T270): Ternary Bonsai's weights, two bits a weight (-1, 0 or +1 times a scale a group of 128), beside int8 on the same shapes. "
            "The GPU multiplies them by the packed int8 dot as the int8 rows do, the codes spread to a byte each as they are read. "
            "Three forms of a token's matrix × vector: the engine's, which makes every code signed as it reads it (an add and an xor a word of 16 codes), "
            "the form Prism ML's llama.cpp and this project's CPU kernel take, which keeps the codes as they are (0, 1 and 2) and takes the vector's sum off the dot (a subtraction a row and group, the sums made as each workgroup loads the vector), "
            "and ONNX Runtime's form for 2-bit weights, which makes the codes signed by a table of 256 words in the workgroup's memory (four reads of the table a word of 16 codes, the table filled as each workgroup starts). "
            "Which is faster depends on the device: the engine takes the first until a report says otherwise. "
            "The engine's form is timed once more at the end of each such table: the two rows' difference is the noise (the order the forms are timed in, the device's drift) that a ratio between the forms is to be read against. "
            "The prompt's tile and the layer are the engine's forms (ORT's DP4A, T175's fused layer) on int8 and on ternary weights. "
            "Each is timed as a submission of 2n of it less one of n, in turn with the other rows of its table, on copies of its weights that make 128 MiB (not from the GPU's caches). "
            "G weights/s counts a multiply-add for each weight and token; GB/s the weights and their scales read"
        ),
        "head_suffix": "; × int8, how many times as fast as the int8 row of the same table and shape.",
        "header": ("| table | shape | form | ms | G weights/s | GB/s | × int8 |", "|---|---|---|---:|---:|---:|---:|"),
    },
    "generate": {
        "header": (
            "| tokens a submission | GPU ms a token | with the sampling in chunks, ms | a submission besides its tokens, ms | of it a token, ms | faster than one a submission |",
            "|---|---:|---:|---:|---:|---:|",
        ),
        "work_desc": (
            "a token's work alone is a submission of 2n tokens less one of n. "
            "A submission besides its tokens: what it costs past their work (submitting, waiting, reading the ids back)."
            " With the sampling in chunks: the same tokens sampled by a workgroup a chunk of the vocabulary"
        ),
    },
    "prompt": {
        "overhead_header": ("| besides the weights | GPU ms |", "|---|---:|"),
        "ceilings_header": ("| ceiling | GPU |", "|---|---:|"),
        "ceilings_intro": "**The device's ceilings** (each a loop of that alone; the multiply-adds in two shapes, the faster shown)",
        "ceilings_fallback": ". A fallback adapter: its ceilings are no GPU's, and the prompt is not held against them",
        "prompt_header": (
            "| shader | tokens at once on the GPU | GPU ms | GPU ms a token | GFLOPS | of the ceiling | GPU ÷ CPU |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ),
        "prompt_desc": (
            ". A tiled shader's name says whose form it takes (llama.cpp's, TensorFlow.js's, ONNX Runtime's) and the rows × tokens of a workgroup's tile. "
            "The batched shader is measured again at the end: a device that slows down as it warms up shows it there. "
            "Of the ceiling: its GFLOPS against the lower of the device's ceiling above for what the shader multiplies with (f32, or the int8 dots) and the buffer's reads at that many tokens. "
        ),
    },
    "cpu": {
        "intro": (
            "In parentheses, the share of this device's ceiling below: a token's reads (with the kernel's corrections) of reading alone with as many threads, "
            "a prompt's G MAC/s (a multiply-add for each weight of the layers and token) of relaxed_dot with its two loads, one thread. "
            "A token reads each weight once, so its bound is reading. A prompt's 16 tokens go through tiles of four rows by four tokens (T159): "
            "for each group of 32 weights a tile loads the four rows' weights once for the four tokens and the four tokens' activations once for the four rows, "
            "32 relaxed_dots on 16 loads of data (and 12 of scales and corrections), where the loop below loads two for each dot. "
            "So a prompt can pass 100% of that loop. Its bound lies between that loop and relaxed_dot on registers alone, "
            "and below the second by the tile's own work: each row, token and group's sum is turned, scaled and added (on arm64, 32 of the 96 vector instructions a tile spends on a group are dots)."
        ),
        "header": (
            "| software threads | ms a token | GB/s | tok/s | ms a token of a prompt, 16 at once | G MAC/s of the prompt |",
            "|---:|---:|---:|---:|---:|---:|",
        ),
        "ceilings_intro": (
            "**Ceilings** (T163): loops of one kind of instruction, each timed as 2n passes less n. "
            "Reading alone reads the model's weights above, a megabyte at a time taken in turn by the threads. "
            "relaxed_dot with its two loads reads 8 KB that stay in the first cache, a weight and an activation for each dot, as the one-token kernel (matmul_q8r) does. "
            "On registers alone it is the instruction's own rate, which no kernel that loads its weights and tokens reaches; a prompt's tiles, with half a load of data for each dot, lie between the two."
        ),
        "ceilings_header": ("| loop | software threads | ceiling |", "|---|---:|---:|"),
        "kernels_desc": (
            ", ternary (two bits a weight and a float16 scale a group of 128, Ternary Bonsai's) beside int8 (a byte a weight and a float32 scale a group of 32). "
            "A token is one pass over the matrix; a prompt's tile takes 16 tokens a pass, each row read once for four tokens. "
            "Each matrix is read from copies of it that make 64 MB in turn, as a token reads its weights once, and each row is timed as the ceilings are (2n passes less n). "
            "G weights/s counts a multiply-add for each weight and token; GB/s the weights and scales read"
        ),
        "kernels_tail": (
            "; × int8, how many times as fast as the int8 kernel beside it. "
            "The last rows turn a vector of Ternary Bonsai 2 27B's rotated basis (T237: the signs, then a Walsh-Hadamard transform of each block), once for each matrix that reads it."
        ),
        "kernels_header": (
            "| kernel | weights | relaxed SIMD | tokens a pass | ms a pass | G weights/s | GB/s | × int8 |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ),
        "not_finite": "**The logits were not finite numbers: the forward pass computed something wrong.**",
        "cut_short": "**A ceiling's loop did not do its work (its checksum or its time): the compiler cut it short, and its number is no ceiling.**",
    },
    "gpu": {
        "matvec_intro": (
            "**An int8 matrix × vector** (a generated token's). A shader's name says whose form it takes and the rows a workgroup takes. "
            "Each is timed as a submission of 2n of it less one of n: what waiting for a submission costs is not in it (a token pays it once, in the table of what it costs besides the weights below), "
            "and each matrix is read from copies of it that make 128 MiB in turn, as a token reads it once, not from the GPU's caches: not to be compared with reports from before T149. "
            "The packed rows take the vector quantized already"
        ),
        "matvec_lost": "No share of the buffer's reads: the device was lost, and the times after it are no GPU's.",
        "token_intro_tail": (
            "Its model is as wide as Llama 3.2 1B; a narrower one such as llm-jp-3 150M runs slower than this says. Above 1× the GPU is faster. "
            "Each number is one run of this page (the same device has differed by more than twice from one run to another)."
        ),
        "token_header": (
            "| a token (weights, dispatches, logits back) | GB | dispatches | GPU ms | GPU tok/s | CPU tok/s (estimate) | GPU ÷ CPU |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ),
        "layer_desc": (
            ": on llama.cpp's matrix × vector, its fourteen steps each a dispatch of its own "
            "(the norm, q, k, v, RoPE and the cache, the attention, o, the residual's add, the norm, gate, up, SwiGLU, down, the add) and the same fused into five "
            "(q, k and v with the norm, RoPE and the cache; the attention; o with the add; gate and up with the norm and SwiGLU; down with the add); "
            "on ONNX Runtime's DP4A, the vector quantized to 8 bits before each matrix, as separate steps (eighteen), fused but for the two norms (eleven), "
            "and fused (nine: the norm with its quantizing, q, k and v with RoPE and the cache, the attention, its quantizing, o with the add, the norm with its quantizing, "
            "gate and up with SwiGLU, its quantizing, down with the add). The forms are timed in turn, each as a submission of 2n layers less one of n, the weights read from copies of them in turn, as the matrix × vector is. "
            "The attention is the prompt's tiles (one row of their four used for a token), in float32 and without subgroups (the engine's own take f16 and subgroups where the device has them: "
            "the table of a token's attention alone, under the steps', has both); the fused forms a token runs are there again with llama.cpp's flash_attn_vec for it "
            "(T224: its decode form, the positions split over more workgroups a head, then reduced; with subgroups where there are), one dispatch more where it takes two parts or more. "
            "GB/s: the layer's weights over its time"
        ),
        "variants_desc": (
            "): Qwen2 adds +2 dispatches (QKV bias + separate RoPE), "
            "Qwen3 adds +3 (Q/K head norms + separate RoPE), and GPT-2 / NeoX adds +8 (LayerNorm, biases, GELU, separate RoPE)."
        ),
    },
    "layersteps": {
        "title": "**Where a layer's time goes**",
        "method_desc": (
            "Each step of a layer alone, as a submission of 2n of its one dispatch less one of n; the four matrices alone (the plain matrix × vector over all of a matrix's rows, "
            "nothing folded into what it writes: what the matrices themselves take); a dispatch of one workgroup that does next to nothing (what a step costs for being a dispatch in a chain); "
            "and the whole layer: all timed in turn, the residual stream written back before every submission. "
        ),
        "chain_desc": (
            "Each step alone, not the layer less that step: a small step is 1 or 2% of a layer, about what a layer's time moves from one pair of submissions to the next, "
            "so the difference of two layers could not tell it; alone it is repeated until a submission takes long enough. What the steps alone leave out is the layer less their sum: "
            "what a chain of different dispatches, each waiting for the one before, costs beyond each on its own. "
            "The fused matrices less the matrices alone is what fusing adds to them: the writes folded in (RoPE and the cache, the residual's add, SwiGLU), in llama.cpp's fused form the norm folded into the read, "
            "and gate with up in one workgroup, which can take less than the two alone (so this can come out less than nothing). "
        ),
        "one_cache": "The attention reads one cache (the positions up to this one) every time, in the GPU's caches as in the layer table.",
        "unsteady_note": "Unsteady: the pairs of a submission of n and of 2n were not about twice each other, so those times are rough.",
        "ts_head": "The whole layer by the GPU's own clock (timestamp-query), a check of the times above",
        "ts_chrome": (
            "The times above are a submission of 2n layers less one of n, by the page's clock; these hold only what runs on the GPU. "
            "Chrome cuts every timestamp down to a multiple of 65.5 µs (its own words say 100 µs; unless its developer features are on), so a layer's time is off by up to that, "
        ),
        "ts_tail": (
            "First to last also holds what comes between two passes; a mean above it says the passes overlapped (one stamped as begun before the one before it ended) and is not the layers' work. "
            "Where these agree with the times above to about 0.1 ms, the times above are the layers' work; where these are well below, the times above hold something besides it (what comes between one layer and the next, or of the submissions)."
        ),
        "attn_head": "**A token's attention alone, by the positions it reads** (T224)",
        "attn_intro": (
            ": Llama 3.2 1B's heads (32 of q on 8 of keys and values, 64 each), a token that reads 128, 1024 and 4096 positions of the cache, "
            "each attention as a submission of 2n of it less one of n, all in turn at a length, each on the next of copies of the cache "
        ),
        "attn_forms": (
            "The prompt's tiles run a workgroup a head at any length and use one row of their four for a token; llama.cpp's flash_attn_vec (its decode form) splits the positions "
            "over more workgroups a head as they grow (up to the least subgroup, or 32 where the lanes of a workgroup stand for one), then a second dispatch reduces the parts. "
        ),
        "attn_two": (
            "The tiles are here twice: in float32 without subgroups, as the layer table and the steps above run them, and as the engine makes them on this device (f16, subgroups), "
            "which is what a token's attention is chosen against, and what the vec rows are read against. "
        ),
        "attn_rereads": " (each of the 4 heads of q that share a head of keys and values reads them again, so what the GPU's caches serve of the rereads can take a share past 100%). ",
        "attn_tail": "The engine times the ones right on the device at 128 and 2048 positions and takes the fastest.",
    },
    "gpusection": {
        "step_names": {
            "check": "the shaders against JavaScript",
            "nan": "NaN and infinities",
            "layer": "a layer of a token",
            "layer_steps": "the steps of a layer",
            "generate": "tokens generated on the GPU",
            "overhead": "what a token costs besides the weights",
            "ceilings": "the device's ceilings",
            "prompt": "a prompt all at once",
            "ternary": "ternary weights",
        },
    },
}


def _to_json_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_to_json_value(item) for item in cast(tuple[Any, ...], value)]
    if isinstance(value, list):
        return [_to_json_value(item) for item in cast(list[Any], value)]
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in cast(dict[Any, Any], value).items()}
    return value


def build_static_tables_spec() -> dict[str, Any]:
    """Return the canonical JSON-serializable static spec for /benchmark/ tables."""
    return {
        "schema_version": 1,
        "sections": list(SECTIONS),
        "titles": dict(SECTION_TITLES),
        "states": {k: dict(v) for k, v in SECTION_STATES.items()},
        "tables": {
            name: {"section": spec["section"], "columns": list(spec["columns"])}
            for name, spec in TABLE_SPECS.items()
        },
        "constants": _to_json_value(BENCHMARK_CONSTANTS),
        "rounds": _to_json_value(ROUNDS_SPEC),
        "nan": {
            "readings": _to_json_value(NAN_READINGS),
            **_to_json_value(TABLE_COPY["nan"]),
        },
        "copy": _to_json_value({k: v for k, v in TABLE_COPY.items() if k != "nan"}),
    }


def serialize_tables_spec(*, indent: int | None = None) -> str:
    """Serialize the static benchmark tables spec to deterministic JSON."""
    return json.dumps(build_static_tables_spec(), ensure_ascii=False, sort_keys=True, indent=indent)


def format_summary_rows(results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Build ordered summary table rows matching src/benchmark/tables/sections.ts."""
    rows: list[dict[str, str]] = []
    for section in SECTIONS:
        entry = results.get(section)
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status", "error"))
        state = SECTION_STATES.get(status, SECTION_STATES["error"])
        headline = str(entry.get("headline") or state["shown"])
        rows.append(
            {
                "section": section,
                "title": SECTION_TITLES[section],
                "status": status,
                "shown": state["shown"],
                "headline": headline,
            }
        )
    return rows


def collect_warnings(results: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Collect section warning lines for wrong/error/none benchmark sections."""
    warnings: list[str] = []
    for section in SECTIONS:
        entry = results.get(section)
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status", ""))
        said = entry.get("said")
        if isinstance(said, Sequence) and not isinstance(said, (str, bytes)):
            said_items = cast(Sequence[Any], said)
            lines = [str(x).strip() for x in said_items if str(x).strip()]
            if lines:
                warnings.extend(f"{SECTION_TITLES[section]}: {line}" for line in lines)
                continue
        if status in ("wrong", "error"):
            fallback = SECTION_STATES[status]["said"]
            warnings.append(f"{SECTION_TITLES[section]}: {fallback}")
    return warnings


def validate_float64_parity(
    actual: Sequence[float],
    expected: Sequence[float],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[str, Any]:
    """Compare benchmark output vectors in float64 and detect NaN/Inf anomalies."""
    if len(actual) != len(expected):
        raise ValueError(f"Length mismatch: actual={len(actual)} expected={len(expected)}")
    nan_count = 0
    inf_count = 0
    max_abs = 0.0
    max_rel = 0.0
    mismatches = 0
    for a_raw, e_raw in zip(actual, expected, strict=True):
        a = float(a_raw)
        e = float(e_raw)
        if math.isnan(a) or math.isnan(e):
            nan_count += 1
            mismatches += 1
            continue
        if math.isinf(a) or math.isinf(e):
            inf_count += 1
            if a != e:
                mismatches += 1
            continue
        diff = abs(a - e)
        if diff > max_abs:
            max_abs = diff
        denom = max(abs(e), 1e-12)
        rel = diff / denom
        if rel > max_rel:
            max_rel = rel
        if diff > atol + rtol * abs(e):
            mismatches += 1
    ok = nan_count == 0 and inf_count == 0 and mismatches == 0
    return {
        "ok": ok,
        "count": len(actual),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "mismatches": mismatches,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
    }
