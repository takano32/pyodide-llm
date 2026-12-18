# GGUF as a source (T74 / T1122 / T1534 / T3137.2.1): thin facade re-exporting header parsing,
# split-GGUF shard merging, metadata validation, tensor mapping, and tokenizer extraction.
from __future__ import annotations

# llama.cpp's types of a token (tokenizer.ggml.token_type), which are sentencepiece's of a piece
NORMAL: int = 1
UNKNOWN: int = 2
CONTROL: int = 3
USER_DEFINED: int = 4
UNUSED: int = 5
BYTE: int = 6

from convert.gguf_header import (  # noqa: F401
    GGUF_VALUES,
    MAX_GGUF_ALIGNMENT,
    MAX_GGUF_ARRAY_DEPTH,
    MAX_GGUF_ARRAY_LEN,
    MAX_GGUF_DIM,
    MAX_GGUF_DIMS,
    MAX_GGUF_METADATA_ENTRIES,
    MAX_GGUF_OFFSET,
    MAX_GGUF_STRING_BYTES,
    MAX_GGUF_TENSORS,
    Incomplete,
    gguf_read,
)
from convert.gguf_mapping import (  # noqa: F401
    MARKS,
    REPACKED_GGML_TYPES,
    gguf_model,
    gguf_own,
    gguf_validate_size,
    gguf_weights,
)
from convert.gguf_split import (  # noqa: F401
    MAX_GGUF_SPLIT_COUNT,
    SPLIT_GGUF_RE,
    SPLIT_KEY_COUNT,
    SPLIT_KEY_NO,
    SPLIT_KEY_TENSORS_COUNT,
    MergedSplitGGUF,
    SplitFilename,
    SplitMetadata,
    SplitShardHeader,
    SplitTensorEntry,
    expected_split_filenames,
    locate_tensor,
    merge_split_gguf_headers,
    parse_split_filename,
    parse_split_metadata,
    read_split_gguf_headers,
    validate_split_filenames,
)
from convert.gguf_tokenizer import (  # noqa: F401
    GGUF_IGNORE_MERGES,
    GGUF_NFC,
    GGUF_PRETOKENIZERS,
    GGUF_VOCABULARIES,
    gguf_bytebpe,
    gguf_sentencepiece,
    gguf_tokenizer,
    sentencepiece_bpe,
)
from convert.gguf_validate import (  # noqa: F401
    GGUF_ROTATED,
    NO_TABLE,
    _agreed_number,
    _agreed_runs,
    _agreed_words,
    attn_factor_taken,
    gguf_agrees,
    gguf_rotated,
    llama3_scaling,
    rope_freqs_agree,
    rope_freqs_values,
)
