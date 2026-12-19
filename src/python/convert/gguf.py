# GGUF as a source (T74 / T1122 / T1534 / T3137.2.1): thin facade re-exporting header parsing,
# split-GGUF shard merging, metadata validation, tensor mapping, and tokenizer extraction.
from __future__ import annotations

from typing import Any

# llama.cpp's types of a token (tokenizer.ggml.token_type), which are sentencepiece's of a piece
NORMAL: int = 1
UNKNOWN: int = 2
CONTROL: int = 3
USER_DEFINED: int = 4
UNUSED: int = 5
BYTE: int = 6

import convert.gguf_mapping as _gguf_mapping_mod
import convert.gguf_tokenizer as _gguf_tokenizer_mod
import convert.gguf_validate as _gguf_validate_mod
from convert.gguf_header import (
    GGUF_VALUES as GGUF_VALUES,
)
from convert.gguf_header import (
    MAX_GGUF_ALIGNMENT as MAX_GGUF_ALIGNMENT,
)
from convert.gguf_header import (
    MAX_GGUF_ARRAY_DEPTH as MAX_GGUF_ARRAY_DEPTH,
)
from convert.gguf_header import (
    MAX_GGUF_ARRAY_LEN as MAX_GGUF_ARRAY_LEN,
)
from convert.gguf_header import (
    MAX_GGUF_DIM as MAX_GGUF_DIM,
)
from convert.gguf_header import (
    MAX_GGUF_DIMS as MAX_GGUF_DIMS,
)
from convert.gguf_header import (
    MAX_GGUF_METADATA_ENTRIES as MAX_GGUF_METADATA_ENTRIES,
)
from convert.gguf_header import (
    MAX_GGUF_OFFSET as MAX_GGUF_OFFSET,
)
from convert.gguf_header import (
    MAX_GGUF_STRING_BYTES as MAX_GGUF_STRING_BYTES,
)
from convert.gguf_header import (
    MAX_GGUF_TENSORS as MAX_GGUF_TENSORS,
)
from convert.gguf_header import (
    Incomplete as Incomplete,
)
from convert.gguf_header import (
    gguf_read as gguf_read,
)
from convert.gguf_split import (
    MAX_GGUF_SPLIT_COUNT as MAX_GGUF_SPLIT_COUNT,
)
from convert.gguf_split import (
    SPLIT_GGUF_RE as SPLIT_GGUF_RE,
)
from convert.gguf_split import (
    SPLIT_KEY_COUNT as SPLIT_KEY_COUNT,
)
from convert.gguf_split import (
    SPLIT_KEY_NO as SPLIT_KEY_NO,
)
from convert.gguf_split import (
    SPLIT_KEY_TENSORS_COUNT as SPLIT_KEY_TENSORS_COUNT,
)
from convert.gguf_split import (
    MergedSplitGGUF as MergedSplitGGUF,
)
from convert.gguf_split import (
    SplitFilename as SplitFilename,
)
from convert.gguf_split import (
    SplitMetadata as SplitMetadata,
)
from convert.gguf_split import (
    SplitShardHeader as SplitShardHeader,
)
from convert.gguf_split import (
    SplitTensorEntry as SplitTensorEntry,
)
from convert.gguf_split import (
    expected_split_filenames as expected_split_filenames,
)
from convert.gguf_split import (
    locate_tensor as locate_tensor,
)
from convert.gguf_split import (
    merge_split_gguf_headers as merge_split_gguf_headers,
)
from convert.gguf_split import (
    parse_split_filename as parse_split_filename,
)
from convert.gguf_split import (
    parse_split_metadata as parse_split_metadata,
)
from convert.gguf_split import (
    read_split_gguf_headers as read_split_gguf_headers,
)
from convert.gguf_split import (
    validate_split_filenames as validate_split_filenames,
)
from convert.gguf_validate import (
    GGUF_ROTATED as GGUF_ROTATED,
)
from convert.gguf_validate import (
    NO_TABLE as NO_TABLE,
)
from convert.gguf_validate import (
    attn_factor_taken as attn_factor_taken,
)
from convert.gguf_validate import (
    gguf_agrees as gguf_agrees,
)
from convert.gguf_validate import (
    gguf_rotated as gguf_rotated,
)
from convert.gguf_validate import (
    llama3_scaling as llama3_scaling,
)
from convert.gguf_validate import (
    rope_freqs_agree as rope_freqs_agree,
)
from convert.gguf_validate import (
    rope_freqs_values as rope_freqs_values,
)

_gguf_mapping: Any = _gguf_mapping_mod
MARKS: Any = _gguf_mapping.MARKS
REPACKED_GGML_TYPES: Any = _gguf_mapping.REPACKED_GGML_TYPES
gguf_model: Any = _gguf_mapping.gguf_model
gguf_own: Any = _gguf_mapping.gguf_own
gguf_validate_size: Any = _gguf_mapping.gguf_validate_size
gguf_weights: Any = _gguf_mapping.gguf_weights

_gguf_tokenizer: Any = _gguf_tokenizer_mod
GGUF_IGNORE_MERGES: Any = _gguf_tokenizer.GGUF_IGNORE_MERGES
GGUF_NFC: Any = _gguf_tokenizer.GGUF_NFC
GGUF_PRETOKENIZERS: Any = _gguf_tokenizer.GGUF_PRETOKENIZERS
GGUF_VOCABULARIES: Any = _gguf_tokenizer.GGUF_VOCABULARIES
gguf_bytebpe: Any = _gguf_tokenizer.gguf_bytebpe
gguf_sentencepiece: Any = _gguf_tokenizer.gguf_sentencepiece
gguf_tokenizer: Any = _gguf_tokenizer.gguf_tokenizer
sentencepiece_bpe: Any = _gguf_tokenizer.sentencepiece_bpe

_gguf_validate: Any = _gguf_validate_mod
_agreed_number: Any = _gguf_validate._agreed_number
_agreed_runs: Any = _gguf_validate._agreed_runs
_agreed_words: Any = _gguf_validate._agreed_words
