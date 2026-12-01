# llama2_convert.py
# Hugging Face Llama checkpoint -> what llm.py loads, with nothing but NumPy, one piece of a tensor at a
# time: the weights are read through read(offset, length) and written into a buffer that has its final size from
# the start, float32, float16 or int8. So it never holds more than the output and a few megabytes, which is what
# lets the same code run when the site is built (scripts/convert_hf.py, scripts/quantize.py) and inside the browser, where the
# WebAssembly memory has 32 bits and never shrinks.
#
# This file is the window (T347): the converter is the package convert/ beside it, and the names that something
# outside src/python/ reads (the worker, the build's scripts, the tests, the tools) are imported here, so that
# `import llama2_convert` gives them what it gave. (T391.5: the names nothing outside read are the parts' own now; to
# give one out, import it here.) A name set here is not the one the parts read: to change what the converter does
# (a test's PIECE), set it in the part that reads it.

import json
import math
import re
import struct
import time

import numpy as np
from convert.beginning import Beginning, beginning_and_stops, options_of, turn_head
from convert.checkpoint import Writer, checkpoint_size
from convert.config import check_config, checkpoint_header, head_size, normalize, rotary_dim, yarn
from convert.conversion import Conversion
from convert.families import FAMILIES, family_of
from convert.families.family import Family
from convert.families.llama import has_bias, has_qk_norm
from convert.families.qwen35 import QWEN35_TILED
from convert.gguf import Incomplete, gguf_agrees, gguf_model, gguf_read, gguf_rotated, gguf_tokenizer, gguf_weights
from convert.plan import checkpoint_form, conversion_plan, permute_heads, rope_table, transformed
from convert.readers import (
                          GGUF_TENSORS,
                          SOURCES,
                          Source,
                          base3,
                          bfloat16,
                          kernel_readers,
                          pq2_0,
                          ptq1_0,
                          q8_0,
                          source_of,
)
from convert.sources import ROTATED, Arrays, Safetensors, Shards, joined_shards
from convert.stream import PIECE, Kept, Stream, convert_weights, left_to_do, unsplit, untiled, unturned
from convert.template import DAY, Unsupported, jinja_environment, one_turn, one_turn_template, rendered
from convert.tokenizer import (
                          UNMATCHABLE,
                          prefixed_texts,
                          pretokenizer_name,
                          sentencepiece_charsmap,
                          sentencepiece_options,
                          sentencepiece_pieces,
                          sentencepiece_specials,
                          tokenizer_bin,
                          tokenizer_json_charsmap,
                          tokenizer_json_options,
                          tokenizer_json_pieces,
)
from convert.vocabulary import VOCABULARIES, Vocabulary, described, gguf_vocabulary, vocabulary_of

# the RoPE angles are the engine's, which computes them itself when a file leaves the tables out (int8)
from llm import (
                          DTYPES,
                          EITHER,
                          FORM,
                          QUANTIZED,
                          TERNARY_GROUP,
                          convolution_form,
                          dtype_of,
                          form_of,
                          linear_form,
                          linear_widths,
                          pack6,
                          quantize,
                          quantize6,
                          rope_frequencies,
                          rope_magnitude,
                          rotated_form,
                          rotated_widths,
                          sign_bits,
                          ternary,
)

__all__ = [
    "json",
    "math",
    "re",
    "struct",
    "time",
    "np",
    "DTYPES",
    "EITHER",
    "FORM",
    "QUANTIZED",
    "TERNARY_GROUP",
    "convolution_form",
    "dtype_of",
    "form_of",
    "linear_form",
    "linear_widths",
    "pack6",
    "quantize",
    "quantize6",
    "rope_frequencies",
    "rope_magnitude",
    "rotated_form",
    "rotated_widths",
    "sign_bits",
    "ternary",
    "Writer",
    "checkpoint_size",
    "DAY",
    "Unsupported",
    "jinja_environment",
    "one_turn",
    "one_turn_template",
    "rendered",
    "GGUF_TENSORS",
    "SOURCES",
    "Source",
    "base3",
    "bfloat16",
    "kernel_readers",
    "pq2_0",
    "ptq1_0",
    "q8_0",
    "source_of",
    "Arrays",
    "ROTATED",
    "Safetensors",
    "Shards",
    "joined_shards",
    "FAMILIES",
    "family_of",
    "Family",
    "QWEN35_TILED",
    "check_config",
    "checkpoint_header",
    "head_size",
    "normalize",
    "rotary_dim",
    "yarn",
    "checkpoint_form",
    "conversion_plan",
    "permute_heads",
    "rope_table",
    "transformed",
    "has_bias",
    "has_qk_norm",
    "PIECE",
    "Kept",
    "Stream",
    "convert_weights",
    "left_to_do",
    "unsplit",
    "untiled",
    "unturned",
    "Incomplete",
    "gguf_agrees",
    "gguf_model",
    "gguf_read",
    "gguf_rotated",
    "gguf_tokenizer",
    "gguf_weights",
    "UNMATCHABLE",
    "prefixed_texts",
    "pretokenizer_name",
    "sentencepiece_charsmap",
    "sentencepiece_options",
    "sentencepiece_pieces",
    "sentencepiece_specials",
    "tokenizer_bin",
    "tokenizer_json_charsmap",
    "tokenizer_json_options",
    "tokenizer_json_pieces",
    "Conversion",
    "VOCABULARIES",
    "Vocabulary",
    "described",
    "gguf_vocabulary",
    "vocabulary_of",
    "Beginning",
    "beginning_and_stops",
    "options_of",
    "turn_head",
]
