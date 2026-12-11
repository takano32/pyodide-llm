"""T1197: Precomputed vocabulary index and incremental grammar token-mask generator."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from engine.grammar import GrammarState, JsonSchemaGrammar


class VocabIndex:
    """Precomputed vocabulary index for fast O(bucket) grammar logit-mask generation."""

    def __init__(self, vocab: Sequence[str], *, eos_token_id: int | None = None) -> None:
        self.vocab = tuple(vocab)
        self.size = len(self.vocab)
        self.eos_token_id = eos_token_id
        self.by_first_char: dict[str, list[tuple[int, str]]] = {}
        self.safe_string_mask = np.zeros(self.size, dtype=np.bool_)
        self.non_safe_string_tokens: list[tuple[int, str]] = []
        self.token_lengths = np.zeros(self.size, dtype=np.int32)

        for tid, text in enumerate(self.vocab):
            if not text:
                continue
            self.token_lengths[tid] = len(text)
            ch0 = text[0]
            bucket = self.by_first_char.get(ch0)
            if bucket is None:
                self.by_first_char[ch0] = [(tid, text)]
            else:
                bucket.append((tid, text))

            is_safe = True
            for ch in text:
                if ch == '"' or ch == "\\" or ord(ch) < 0x20:
                    is_safe = False
                    break
            if is_safe:
                self.safe_string_mask[tid] = True
            else:
                self.non_safe_string_tokens.append((tid, text))


def allowed_token_mask(
    grammar: JsonSchemaGrammar,
    state: GrammarState,
    vocab: VocabIndex | Sequence[str],
    *,
    eos_token_id: int | None = None,
    as_additive: bool = False,
) -> np.ndarray:
    """Build a token mask for the current grammar state.

    Returns:
      - boolean ndarray of shape (vocab_size,) where True = allowed (when as_additive=False)
      - float32 ndarray of shape (vocab_size,) with 0.0 for allowed and -inf for disallowed (when as_additive=True)
    """
    index = vocab if isinstance(vocab, VocabIndex) else VocabIndex(vocab, eos_token_id=eos_token_id)
    eos = index.eos_token_id if eos_token_id is None else eos_token_id

    mask = np.zeros(index.size, dtype=np.bool_)
    if state.is_complete() and eos is not None and 0 <= eos < index.size:
        mask[eos] = True

    remaining_str = grammar._is_pure_string_body(state)
    if remaining_str is not None:
        if remaining_str == -1:
            mask |= index.safe_string_mask
        elif remaining_str > 0:
            mask |= index.safe_string_mask & (index.token_lengths <= remaining_str)
        for tid, text in index.non_safe_string_tokens:
            if not grammar.advance_text(state, text).is_dead():
                mask[tid] = True
    else:
        first_chars = grammar.allowed_first_chars(state)
        if first_chars is None:
            for tid, text in enumerate(index.vocab):
                if text and not grammar.advance_text(state, text).is_dead():
                    mask[tid] = True
        else:
            for ch in first_chars:
                bucket = index.by_first_char.get(ch)
                if not bucket:
                    continue
                after_first = grammar.advance_char(state, ch)
                if after_first.is_dead():
                    continue
                for tid, text in bucket:
                    if len(text) == 1 or not grammar.advance_text(after_first, text[1:]).is_dead():
                        mask[tid] = True

    if as_additive:
        out = np.full(index.size, -np.inf, dtype=np.float32)
        out[mask] = 0.0
        return out
    return mask
