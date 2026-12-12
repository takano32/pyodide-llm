"""tests/unit/test_vocabulary_large_embed_t1144.py (T1144): Unit tests for large-vocabulary
(150K-256K: Qwen / Gemma 3-4) embedding memory profiling and bounded-memory chunked quantization.
"""

from __future__ import annotations

import numpy as np
import pytest
from convert.vocabulary import (
    LARGE_VOCAB_THRESHOLD,
    analyze_vocab_embedding,
    dequantize_embedding_chunk,
    quantize_embedding_chunked,
)


def test_analyze_vocab_embedding_qwen_and_gemma_profiles() -> None:
    # Qwen 2.5 / 3: 151,936 vocab x 1024 hidden
    qwen = analyze_vocab_embedding(151_936, 1024, group_size=32, target_chunk_bytes=8 * 1024 * 1024, tied_classifier=True)
    assert qwen.is_large_vocab is True
    assert qwen.vocab_size >= LARGE_VOCAB_THRESHOLD
    assert qwen.recommended_dtype == "int6"
    assert qwen.recommended_chunk_rows * 1024 * 4 <= 8 * 1024 * 1024
    assert qwen.int6_bytes < qwen.int8_bytes < qwen.fp16_bytes < qwen.fp32_bytes
    assert qwen.memory_saving_ratio > 0.5

    # Gemma 3 / 4: 262,144 vocab x 2048 hidden, untied -> recommends int4
    gemma = analyze_vocab_embedding(262_144, 2048, group_size=32, target_chunk_bytes=16 * 1024 * 1024, tied_classifier=False)
    assert gemma.is_large_vocab is True
    assert gemma.recommended_dtype == "int4"
    assert gemma.recommended_chunk_rows * 2048 * 4 <= 16 * 1024 * 1024
    assert gemma.int4_bytes < gemma.fp16_bytes * 0.35

    # Standard 32K vocab -> not large, recommends int8
    llama = analyze_vocab_embedding(32_000, 1024, group_size=32)
    assert llama.is_large_vocab is False
    assert llama.recommended_dtype == "int8"


@pytest.mark.parametrize("bits,min_cos", [(8, 0.9999), (6, 0.999), (4, 0.985)])
def test_quantize_embedding_chunked_roundtrip_accuracy(bits: int, min_cos: float) -> None:
    rng = np.random.default_rng(1144 + bits)
    vocab_size, hidden_size = 512, 128
    table = rng.normal(0.0, 0.05, size=(vocab_size, hidden_size)).astype(np.float32)

    chunks = list(
        quantize_embedding_chunked(
            table,
            vocab_size,
            hidden_size,
            bits=bits,
            group_size=32,
            chunk_rows=100,
        )
    )
    assert len(chunks) == 6
    assert chunks[0][0] == 0 and chunks[-1][1] == vocab_size

    reconstructed = np.vstack([dequantize_embedding_chunk(q, s, bits=bits, group_size=32) for _, _, q, s in chunks])
    assert reconstructed.shape == table.shape

    num = float(np.sum(table * reconstructed))
    den = float(np.linalg.norm(table) * np.linalg.norm(reconstructed))
    cos = num / den
    assert cos >= min_cos


def test_quantize_embedding_chunked_streaming_iter_and_error_guards() -> None:
    rng = np.random.default_rng(42)
    parts = [rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32) for _ in range(3)]
    out = list(quantize_embedding_chunked(iter(parts), 192, 64, bits=4, group_size=32, chunk_rows=32))
    assert len(out) == 6
    assert out[-1][1] == 192
    # Packed 4-bit width is half hidden_size
    assert out[0][2].shape == (32, 32)
    assert out[0][2].dtype == np.uint8

    # Non-finite rejection
    bad = np.zeros((16, 32), dtype=np.float32)
    bad[3, 5] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        list(quantize_embedding_chunked(bad, 16, 32, bits=8, group_size=32))

    # Unsupported bits / invalid vocab_size
    with pytest.raises(ValueError):
        list(quantize_embedding_chunked(np.zeros((8, 32), dtype=np.float32), 8, 32, bits=3))
    with pytest.raises(ValueError):
        analyze_vocab_embedding(0, 64)
