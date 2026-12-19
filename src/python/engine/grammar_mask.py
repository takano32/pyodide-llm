"""T1197 & T1267: Precomputed 2-level prefix vocabulary index, control-char pre-filtering,
and bounded state-mask cache for fast <5ms/tok grammar logit-mask generation on 150K-256K vocabularies."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeVar, cast

import numpy as np
from numpy.typing import NDArray


class GrammarStateLike(Protocol):
    """Minimal immutable grammar state interface required for logit-mask evaluation."""

    def is_complete(self) -> bool: ...
    def is_dead(self) -> bool: ...
    def __hash__(self) -> int: ...


_StateT = TypeVar("_StateT", bound=GrammarStateLike)


class GrammarLike(Protocol[_StateT]):
    """Minimal incremental grammar interface required by ``allowed_token_mask``."""

    def _is_pure_string_body(self, state: _StateT) -> int | None: ...
    def advance_char(self, state: _StateT, ch: str) -> _StateT: ...
    def advance_text(self, state: _StateT, text: str) -> _StateT: ...
    def allowed_first_chars(self, state: _StateT) -> frozenset[str] | None: ...

_MASK_CACHE_LIMIT = 256
_PURE_STRING_BODY_ATTR = "_is_pure_string_body"


class VocabIndex:
    """Precomputed 2-level prefix vocabulary index for O(active-prefix) grammar logit-mask generation."""

    def __init__(self, vocab: Sequence[str], *, eos_token_id: int | None = None) -> None:
        self.vocab = tuple(vocab)
        self.size = len(self.vocab)
        self.eos_token_id = eos_token_id
        self.by_first_char: dict[str, list[tuple[int, str]]] = {}
        # T1267: 2-level prefix index for 150K-256K vocab pruning
        self.single_char_tids: dict[str, list[int]] = {}
        self.by_two_chars: dict[str, dict[str, list[tuple[int, str]]]] = {}
        self.safe_string_mask = np.zeros(self.size, dtype=np.bool_)
        self.non_safe_string_tokens: list[tuple[int, str]] = []
        # Subset of non-safe tokens that can legally appear inside a JSON string body
        # (excludes tokens with raw control chars < 0x20 before any closing quote).
        self.string_body_special_tokens: list[tuple[int, str]] = []
        self.token_lengths = np.zeros(self.size, dtype=np.int32)
        self._mask_cache: OrderedDict[tuple[int, GrammarStateLike, int | None], NDArray[Any]] = OrderedDict()

        for tid, text in enumerate(self.vocab):
            if not text:
                continue
            tlen = len(text)
            self.token_lengths[tid] = tlen
            ch0 = text[0]
            bucket = self.by_first_char.get(ch0)
            if bucket is None:
                self.by_first_char[ch0] = [(tid, text)]
            else:
                bucket.append((tid, text))

            if tlen == 1:
                s_list = self.single_char_tids.get(ch0)
                if s_list is None:
                    self.single_char_tids[ch0] = [tid]
                else:
                    s_list.append(tid)
            else:
                ch1 = text[1]
                sub_map = self.by_two_chars.get(ch0)
                if sub_map is None:
                    self.by_two_chars[ch0] = {ch1: [(tid, text[2:])]}
                else:
                    sub_list = sub_map.get(ch1)
                    if sub_list is None:
                        sub_map[ch1] = [(tid, text[2:])]
                    else:
                        sub_list.append((tid, text[2:]))

            is_safe = True
            has_ctrl_before_quote = False
            saw_quote = False
            for ch in text:
                if ch == '"':
                    is_safe = False
                    saw_quote = True
                elif ch == "\\":
                    is_safe = False
                elif ord(ch) < 0x20:
                    is_safe = False
                    if not saw_quote:
                        has_ctrl_before_quote = True
            if is_safe:
                self.safe_string_mask[tid] = True
            else:
                self.non_safe_string_tokens.append((tid, text))
                if not has_ctrl_before_quote:
                    self.string_body_special_tokens.append((tid, text))

    def clear_cache(self) -> None:
        self._mask_cache.clear()

    def get_cached_mask(self, key: tuple[int, GrammarStateLike, int | None]) -> NDArray[Any] | None:
        cached = self._mask_cache.get(key)
        if cached is not None:
            self._mask_cache.move_to_end(key)
        return cached

    def put_cached_mask(self, key: tuple[int, GrammarStateLike, int | None], mask: NDArray[Any]) -> None:
        self._mask_cache[key] = mask
        if len(self._mask_cache) > _MASK_CACHE_LIMIT:
            self._mask_cache.popitem(last=False)


def _eval_bool_mask(
    grammar: GrammarLike[_StateT],
    state: _StateT,
    index: VocabIndex,
    eos: int | None,
) -> NDArray[Any]:
    mask = np.zeros(index.size, dtype=np.bool_)
    if state.is_complete() and eos is not None and 0 <= eos < index.size:
        mask[eos] = True

    pure_str_fn = cast(Callable[[_StateT], int | None], getattr(grammar, _PURE_STRING_BODY_ATTR))
    remaining_str = pure_str_fn(state)
    if remaining_str is not None:
        if remaining_str == -1:
            mask |= index.safe_string_mask
        elif remaining_str > 0:
            mask |= index.safe_string_mask & (index.token_lengths <= remaining_str)
        # Only inspect non-safe tokens that have no raw control char before any closing quote.
        for tid, text in index.string_body_special_tokens:
            if not grammar.advance_text(state, text).is_dead():
                mask[tid] = True
        return mask

    first_chars = grammar.allowed_first_chars(state)
    if first_chars is None:
        for tid, text in enumerate(index.vocab):
            if text and not grammar.advance_text(state, text).is_dead():
                mask[tid] = True
        return mask

    for ch0 in first_chars:
        after_first = grammar.advance_char(state, ch0)
        if after_first.is_dead():
            continue

        # 1-char tokens starting with ch0 are immediately valid
        singles = index.single_char_tids.get(ch0)
        if singles:
            mask[singles] = True

        sub_map = index.by_two_chars.get(ch0)
        if not sub_map:
            continue

        second_chars = grammar.allowed_first_chars(after_first)
        if second_chars is None:
            # Free string body after ch0 (e.g. ch0 == '"'): check all 2+ char tokens starting with ch0
            for ch1, entries in sub_map.items():
                after_second = grammar.advance_char(after_first, ch1)
                if after_second.is_dead():
                    continue
                for tid, tail in entries:
                    if not tail or not grammar.advance_text(after_second, tail).is_dead():
                        mask[tid] = True
        else:
            # Prune by allowed 2nd character (skips 99%+ of dead tokens on 150K-256K vocabs)
            if len(second_chars) <= len(sub_map):
                for ch1 in second_chars:
                    entries = sub_map.get(ch1)
                    if not entries:
                        continue
                    after_second = grammar.advance_char(after_first, ch1)
                    if after_second.is_dead():
                        continue
                    for tid, tail in entries:
                        if not tail or not grammar.advance_text(after_second, tail).is_dead():
                            mask[tid] = True
            else:
                for ch1, entries in sub_map.items():
                    if ch1 not in second_chars:
                        continue
                    after_second = grammar.advance_char(after_first, ch1)
                    if after_second.is_dead():
                        continue
                    for tid, tail in entries:
                        if not tail or not grammar.advance_text(after_second, tail).is_dead():
                            mask[tid] = True
    return mask


def allowed_token_mask(
    grammar: GrammarLike[_StateT],
    state: _StateT,
    vocab: VocabIndex | Sequence[str],
    *,
    eos_token_id: int | None = None,
    as_additive: bool = False,
    use_cache: bool = True,
) -> NDArray[Any]:
    """Build a token mask for the current grammar state.

    Returns:
      - boolean ndarray of shape (vocab_size,) where True = allowed (when as_additive=False)
      - float32 ndarray of shape (vocab_size,) with 0.0 for allowed and -inf for disallowed (when as_additive=True)
    """
    index = vocab if isinstance(vocab, VocabIndex) else VocabIndex(vocab, eos_token_id=eos_token_id)
    eos = index.eos_token_id if eos_token_id is None else eos_token_id

    cache_key = (id(grammar), state, eos)
    mask: NDArray[Any] | None = None
    if use_cache:
        mask = index.get_cached_mask(cache_key)

    if mask is None:
        mask = _eval_bool_mask(grammar, state, index, eos)
        if use_cache:
            index.put_cached_mask(cache_key, mask)

    if as_additive:
        out = np.full(index.size, -np.inf, dtype=np.float32)
        out[mask] = 0.0
        return out
    return mask.copy() if use_cache else mask
