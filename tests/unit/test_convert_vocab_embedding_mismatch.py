"""T1594: Unit tests for tokenizer vocab_size vs embedding row count mismatch & padding safety."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from convert.tokenizer import UNMATCHABLE
from convert.vocabulary import (
    analyze_vocab_embedding,
    dequantize_embedding_chunk,
    json_vocabulary,
    quantize_embedding_chunked,
    vocabulary_of,
)


def _make_bpe_tokenizer_json(
    base_size: int,
    *,
    added_tokens: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a minimal deterministic Hugging Face byte-level BPE tokenizer.json dict."""
    vocab = {f"tok_{i}": i for i in range(base_size)}
    return {
        "version": "1.0",
        "added_tokens": list(added_tokens or []),
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
    }


def _decode_tokenizer_bin(blob: bytes) -> tuple[int, list[tuple[float, bytes]]]:
    """Parse llama2.c tokenizer.bin into (max_token_length, [(score, token_bytes), ...])."""
    (max_len,) = struct.unpack_from("<i", blob, 0)
    offset = 4
    rows: list[tuple[float, bytes]] = []
    while offset < len(blob):
        score, length = struct.unpack_from("<fi", blob, offset)
        offset += 8
        token_bytes = blob[offset : offset + length]
        offset += length
        rows.append((score, token_bytes))
    return max_len, rows


class TestExactMatchAndPaddedRows:
    def test_exact_match_tokenizer_and_embedding_rows(self) -> None:
        tok_dict = _make_bpe_tokenizer_json(
            64,
            added_tokens=[
                {"id": 64, "content": "<|im_start|>", "special": True},
                {"id": 65, "content": "<think>", "special": False},
            ],
        )
        vocab = vocabulary_of(
            json.dumps(tok_dict).encode("utf-8"),
            "tokenizer.json",
            vocab_size=66,
            tokenizer_config={"bos_token": "<|im_start|>"},
        )
        _, rows = _decode_tokenizer_bin(vocab.tokenizer)
        assert len(rows) == 66
        assert vocab.dropped == {}
        assert vocab.specials == ("<|im_start|>",)
        assert vocab.added == ("<think>",)
        assert vocab.bos == 64
        assert rows[64][1] == b"<|im_start|>"
        assert rows[65][1] == b"<think>"

    def test_padded_embedding_rows_qwen_ratio_and_boundary(self) -> None:
        # Mirror Qwen 2.5/3 padding pattern (151,665 real tokens -> 151,936 padded embedding rows, ~0.18% pad)
        # using a fast deterministic scaled size (1000 real tokens -> 1024 padded embedding rows, 2.34% pad).
        tok_dict = _make_bpe_tokenizer_json(
            998,
            added_tokens=[
                {"id": 998, "content": "<|endoftext|>", "special": True},
                {"id": 999, "content": "<|im_end|>", "special": True},
            ],
        )
        embedding_rows = 1024
        vocab = vocabulary_of(
            json.dumps(tok_dict).encode("utf-8"),
            "tokenizer.json",
            vocab_size=embedding_rows,
        )
        _, rows = _decode_tokenizer_bin(vocab.tokenizer)
        assert len(rows) == embedding_rows
        assert vocab.dropped == {}
        assert vocab.specials == ("<|endoftext|>", "<|im_end|>")

        # Real rows remain intact; padded rows [1000..1023] are unmatchable empty bytes.
        assert rows[0][1] == b"tok_0"
        assert rows[999][1] == b"<|im_end|>"
        for pad_idx in range(1000, embedding_rows):
            score, token_bytes = rows[pad_idx]
            assert score == pytest.approx(UNMATCHABLE)
            assert token_bytes == b""

        # Embedding quantization covers all padded embedding rows without OOB or corruption.
        rng = np.random.default_rng(1594)
        table = rng.normal(0.0, 0.05, size=(embedding_rows, 64)).astype(np.float32)
        chunks = list(quantize_embedding_chunked(table, embedding_rows, 64, bits=8, group_size=32, chunk_rows=256))
        assert chunks[0][0] == 0
        assert chunks[-1][1] == embedding_rows
        restored = np.vstack([dequantize_embedding_chunk(q, s, bits=8, group_size=32) for _, _, q, s in chunks])
        assert restored.shape == (embedding_rows, 64)
        assert np.all(np.isfinite(restored))

        # Exact 90% boundary (90 tokenizer pieces for 100 embedding rows) is accepted.
        boundary_tok = _make_bpe_tokenizer_json(90)
        boundary_vocab = json_vocabulary(boundary_tok, 100, {})
        _, boundary_rows = _decode_tokenizer_bin(boundary_vocab.tokenizer)
        assert len(boundary_rows) == 100
        assert all(score == pytest.approx(UNMATCHABLE) and text == b"" for score, text in boundary_rows[90:])

    def test_large_qwen_padded_vocab_profile(self) -> None:
        profile = analyze_vocab_embedding(151_936, 1024, group_size=32, tied_classifier=True)
        assert profile.vocab_size == 151_936
        assert profile.is_large_vocab is True
        assert profile.recommended_dtype == "int6"


class TestAddedTokensAlignmentAndOverflow:
    def test_added_tokens_past_embedding_rows_are_dropped_cleanly(self) -> None:
        # Base vocab fits in 100 rows; added token at 100 & 101 exceed embedding rows (Gemma 3 text-only pattern).
        tok_dict = _make_bpe_tokenizer_json(
            98,
            added_tokens=[
                {"id": 98, "content": "<bos>", "special": True},
                {"id": 99, "content": "<eos>", "special": True},
                {"id": 100, "content": "<image_soft_token>", "special": True},
                {"id": 101, "content": "<extra_non_special>", "special": False},
            ],
        )
        vocab = json_vocabulary(tok_dict, 100, {"bos_token": "<bos>"})
        _, rows = _decode_tokenizer_bin(vocab.tokenizer)
        assert len(rows) == 100
        assert vocab.specials == ("<bos>", "<eos>")
        assert vocab.added == ()
        assert vocab.bos == 98
        assert vocab.dropped == {100: "<image_soft_token>", 101: "<extra_non_special>"}

    def test_malformed_added_token_ids_do_not_leak_or_crash(self) -> None:
        parsed_valid_base = _make_bpe_tokenizer_json(100)
        parsed_valid_base["added_tokens"] = [
            {"id": -1, "content": "<neg>", "special": True},
            {"id": 100, "content": "<past>", "special": True},
            {"id": 99, "content": "tok_99", "special": True},
        ]
        vocab = json_vocabulary(parsed_valid_base, 100, {})
        assert "<neg>" not in vocab.specials
        assert "<past>" not in vocab.specials
        assert vocab.specials == ("tok_99",)


class TestInvalidMismatchGuards:
    def test_rejects_excessive_padding_below_90_percent(self) -> None:
        tok_dict = _make_bpe_tokenizer_json(89)
        with pytest.raises(ValueError, match="do not belong together"):
            json_vocabulary(tok_dict, 100, {})

    def test_rejects_embedding_smaller_than_base_tokenizer_vocab(self) -> None:
        tok_dict = _make_bpe_tokenizer_json(120)
        with pytest.raises(ValueError, match="The tokenizer has 120 pieces, but the model has a vocabulary of 100"):
            json_vocabulary(tok_dict, 100, {})

    @pytest.mark.parametrize("bad_vocab_size", [0, -1, -151_936, True, False, None, "100", 100.0])
    def test_rejects_invalid_vocab_size(self, bad_vocab_size: Any) -> None:
        tok_bytes = json.dumps(_make_bpe_tokenizer_json(16)).encode("utf-8")
        with pytest.raises(ValueError, match="vocab_size must be a positive int"):
            vocabulary_of(tok_bytes, "tokenizer.json", vocab_size=bad_vocab_size)
        with pytest.raises(ValueError, match="vocab_size must be a positive int"):
            json_vocabulary(_make_bpe_tokenizer_json(16), bad_vocab_size, {})

    def test_rejects_embedding_matrix_row_mismatch_in_chunked_quantization(self) -> None:
        # Embedding has fewer rows than expected vocab_size
        too_small = np.zeros((100, 64), dtype=np.float32)
        with pytest.raises(ValueError, match="Embedding shape mismatch"):
            list(quantize_embedding_chunked(too_small, 128, 64, bits=8, group_size=32))

        # Embedding has more rows than expected vocab_size
        too_large = np.zeros((140, 64), dtype=np.float32)
        with pytest.raises(ValueError, match="Embedding shape mismatch"):
            list(quantize_embedding_chunked(too_large, 128, 64, bits=8, group_size=32))

        # Streamed chunks total fewer rows than vocab_size
        stream_short = [np.zeros((32, 64), dtype=np.float32), np.zeros((32, 64), dtype=np.float32)]
        with pytest.raises(ValueError, match="Total streamed embedding rows"):
            list(quantize_embedding_chunked(iter(stream_short), 128, 64, bits=8, group_size=32))

    def test_dequantize_rejects_mismatched_shapes_and_group_sizes(self) -> None:
        q = np.zeros((16, 64), dtype=np.int8)
        scales_wrong_rows = np.ones((8, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="Row count mismatch"):
            dequantize_embedding_chunk(q, scales_wrong_rows, bits=8, group_size=32)

        scales_wrong_groups = np.ones((16, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="scales group count"):
            dequantize_embedding_chunk(q, scales_wrong_groups, bits=8, group_size=32)

        with pytest.raises(ValueError, match="group_size must be a positive int"):
            dequantize_embedding_chunk(q, np.ones((16, 2), dtype=np.float32), bits=8, group_size=0)
