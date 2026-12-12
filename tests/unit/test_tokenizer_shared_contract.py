# tests/unit/test_tokenizer_shared_contract.py (T1380)
from __future__ import annotations

import itertools

from convert.tokenizer import UNMATCHABLE, tokenizer_bin
from engine.pretokenize import charsmap_after, pieces_of
from engine.tokenizer import UNMATCHABLE_WRITE_SCORE, Tokenizer, normalize_piece_spaces


def test_unmatchable_score_invariant_shared_between_convert_and_engine():
    assert UNMATCHABLE == UNMATCHABLE_WRITE_SCORE
    assert Tokenizer.UNMERGED < UNMATCHABLE_WRITE_SCORE < Tokenizer.UNMATCHABLE


def test_normalize_piece_spaces_matches_sentencepiece_and_bytebpe():
    assert normalize_piece_spaces("▁hello", spaces=True) == b" hello"
    assert normalize_piece_spaces("▁hello", spaces=False) == "▁hello".encode()
    assert normalize_piece_spaces("<｜begin▁of▁sentence｜>", spaces=False) == "<｜begin▁of▁sentence｜>".encode()


def test_tokenizer_bin_roundtrip_with_engine_reader():
    pieces = [
        ("<unk>", 0.0, False),
        ("<s>", 0.0, False),
        ("</s>", 0.0, False),
        ("▁hello", -0.5, True),
        ("▁world", -1.0, True),
    ]
    charsmap = b"\x04\x00\x00\x00\x00\x00\x00\x00"
    blob = tokenizer_bin(pieces, len(pieces), spaces=True, charsmap=charsmap)

    parsed = list(itertools.islice(pieces_of(blob), len(pieces)))
    assert len(parsed) == len(pieces)
    assert parsed[0][0] == UNMATCHABLE_WRITE_SCORE
    assert parsed[3][1] == b" hello"
    assert parsed[4][1] == b" world"

    end_offset = parsed[-1][2]
    extracted_cm, _ = charsmap_after(blob, end_offset)
    assert extracted_cm == charsmap

    tok = Tokenizer(blob, len(pieces), kind="bpe")
    assert tok.vocab[3] == b" hello"
    assert tok.scores[0] == UNMATCHABLE_WRITE_SCORE
