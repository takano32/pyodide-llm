"""Pure tokenization algorithms and sanitization helpers for engine.tokenizer."""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from engine.pretokenize import PLAMO_UNKNOWN, pretokenize

_PieceT = TypeVar("_PieceT", bytes, str)

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CTRL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CTRL_ALL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def normalize_piece_spaces(text: str, spaces: bool) -> bytes:
    """T1380: Shared SentencePiece U+2581 -> ASCII space normalization + UTF-8 encoding."""
    return (text.replace("\u2581", " ") if spaces else text).encode("utf-8")


def sanitize_decoded_text(text: str, *, keep_whitespace: bool = True) -> str:
    """T1378: Strip NUL, ANSI escape sequences, and unsafe C0/C1 control characters from decoded output."""
    cleaned = _ANSI_CSI_RE.sub("", text)
    pattern = _CTRL_KEEP_WS_RE if keep_whitespace else _CTRL_ALL_RE
    return pattern.sub("", cleaned)


def sanitize_for_log(text: str, max_chars: int = 256) -> str:
    """T1378: Escape all control chars and ANSI sequences for safe diagnostic/console log output."""
    limit = max(1, int(max_chars))
    escaped = _CTRL_ALL_RE.sub(lambda m: f"\\x{ord(m.group(0)):02x}", text)
    if len(escaped) > limit:
        return escaped[: max(1, limit - 3)] + "..."
    return escaped


def merge_bpe_tokens(
    tokens: list[int],
    pieces: list[_PieceT],
    index: Mapping[_PieceT, int],
    scores: Sequence[float],
    floor: float,
) -> list[int]:
    """Merge consecutive token pairs with the highest score above ``floor`` using a lazy heap."""
    count = len(tokens)
    after, before, stamp = list(range(1, count + 1)), list(range(-1, count - 1)), [0] * count
    waiting: list[tuple[float, int, int, int, int, int]] = []

    def pair(k: int, m: int) -> tuple[float, int, int, int, int, int] | None:
        tid = index.get(pieces[k] + pieces[m])
        if tid is not None and scores[tid] > floor:
            return -scores[tid], k, m, stamp[k], stamp[m], tid
        return None

    waiting.extend(joined for k in range(count - 1) if (joined := pair(k, k + 1)))
    heapq.heapify(waiting)
    while waiting:
        _, k, m, stamp_k, stamp_m, tid = heapq.heappop(waiting)
        if stamp[k] != stamp_k or stamp[m] != stamp_m:
            continue
        tokens[k], pieces[k] = tid, pieces[k] + pieces[m]
        stamp[k] += 1
        stamp[m] += 1
        after[k] = after[m]
        if after[k] < count:
            before[after[k]] = k
        for left, right in ((before[k], k), (k, after[k])):
            if left >= 0 and right < count and (joined := pair(left, right)):
                heapq.heappush(waiting, joined)
    merged_tokens: list[int] = []
    k = 0
    while k < count:
        merged_tokens.append(tokens[k])
        k = after[k]
    return merged_tokens


def encode_unigram_dp(
    text: str,
    pieces: Mapping[str, int],
    scores: Sequence[float],
    reach: Mapping[str, int],
    unknown: int | None,
    unknown_score: float,
    byte_tokens: Sequence[int],
) -> list[int]:
    """Viterbi segmentation maximizing total score for SentencePiece Unigram tokenizers."""
    n = len(text)
    best = [0.0] + [-math.inf] * n
    back: list[tuple[int, int | tuple[int, ...]] | None] = [None] * (n + 1)
    for i in range(n):
        here = best[i]
        if here == -math.inf:
            continue
        for j in range(i + 1, min(n, i + reach.get(text[i : i + 2], 1)) + 1):
            tid = pieces.get(text[i:j])
            if tid is not None and here + scores[tid] > best[j]:
                best[j], back[j] = here + scores[tid], (i, tid)
        prev = back[i + 1]
        if prev is None or prev[0] != i:
            score = best[i] + unknown_score
            if score > best[i + 1]:
                spelled: int | tuple[int, ...] = (
                    unknown
                    if unknown is not None
                    else tuple(byte_tokens[byte] for byte in text[i].encode("utf-8"))
                )
                best[i + 1], back[i + 1] = score, (i, spelled)
    rev_tokens: list[int] = []
    j = len(text)
    while j > 0:
        step = back[j]
        if step is None:
            raise RuntimeError(f"Unigram DP backtrack missing entry at position {j}")
        i, ids = step
        if isinstance(ids, int):
            if unknown is None or ids != unknown or not rev_tokens or rev_tokens[-1] != unknown:
                rev_tokens.append(ids)
        else:
            rev_tokens.extend(reversed(ids))
        j = i
    rev_tokens.reverse()
    return rev_tokens


def plamo_dp_search(
    text: str,
    pieces: Mapping[str, int],
    points: Sequence[int],
    reach: Mapping[str, int],
    byte_tokens: Sequence[int],
) -> list[int]:
    """PLaMo backward integer-score Viterbi search over a single stretch of text."""
    n = len(text)
    cost = [0] * (n + 1)
    taken: list[tuple[int, int | None] | None] = [None] * n
    for i in range(n - 1, -1, -1):
        best: int | None = None
        take: tuple[int, int | None] | None = None
        for j in range(min(n, i + reach.get(text[i : i + 2], 1)), i, -1):
            tid = pieces.get(text[i:j])
            if tid is not None and (best is None or cost[j] - points[tid] < best):
                best, take = cost[j] - points[tid], (j - i, tid)
        if best is None or cost[i + 1] + PLAMO_UNKNOWN < best:
            best, take = cost[i + 1] + PLAMO_UNKNOWN, (1, None)
        cost[i], taken[i] = best, take
    tokens: list[int] = []
    i = 0
    while i < n:
        step = taken[i]
        if step is None:
            raise RuntimeError(f"PLaMo DP backtrack missing entry at position {i}")
        length, tid = step
        tokens += [tid] if tid is not None else [byte_tokens[byte] for byte in text[i].encode("utf-8")]
        i += length
    return tokens


def build_byte_trie(
    index: Mapping[bytes, int],
    scores: Sequence[float],
    unmatchable: float,
) -> dict[int, Any]:
    """T3096: Build a raw byte trie (nested dict mapping byte -> child dict, key -1 -> token_id)."""
    trie: dict[int, Any] = {}
    for piece, i in index.items():
        if scores[i] <= unmatchable or not piece:
            continue
        node: dict[int, Any] = trie
        for b in piece:
            nxt: dict[int, Any] | None = node.get(b)
            if nxt is None:
                nxt = {}
                node[b] = nxt
            node = nxt
        node.setdefault(-1, i)
    return trie


def encode_rwkv_trie(
    raw: bytes,
    trie: Mapping[int, Any],
    unknown: int | None,
    byte_tokens: Sequence[int],
) -> list[int]:
    """T3096: RWKV greedy longest-match Trie tokenization over UTF-8 bytes."""
    n = len(raw)
    tokens: list[int] = []
    i = 0
    while i < n:
        node = trie
        last_id: int | None = None
        last_end = i
        j = i
        while j < n:
            nxt = node.get(raw[j])
            if nxt is None:
                break
            node = nxt
            j += 1
            tid: int | None = node.get(-1)
            if tid is not None:
                last_id = tid
                last_end = j
        if last_id is not None:
            tokens.append(last_id)
            i = last_end
        else:
            tokens.append(unknown if unknown is not None else byte_tokens[raw[i]])
            i += 1
    return tokens


def encode_plamo2_dp(
    raw: bytes,
    trie: Mapping[int, Any],
    scores: Sequence[float],
    unknown: int | None,
    unknown_score: float,
    byte_tokens: Sequence[int],
) -> list[int]:
    """T3096: PLaMo2 Byte-Trie Viterbi tokenization over UTF-8 bytes."""
    n = len(raw)
    if n == 0:
        return []
    best = [0.0] * (n + 1)
    taken: list[tuple[int, int] | None] = [None] * n
    for i in range(n - 1, -1, -1):
        node = trie
        cur_best = -math.inf
        cur_take: tuple[int, int] | None = None
        j = i
        while j < n:
            nxt = node.get(raw[j])
            if nxt is None:
                break
            node = nxt
            j += 1
            tid: int | None = node.get(-1)
            if tid is not None:
                cand = best[j] + scores[tid]
                if cand > cur_best:
                    cur_best = cand
                    cur_take = (j, tid)
        fb_score = best[i + 1] + unknown_score
        if cur_take is None or fb_score > cur_best:
            fb_id = unknown if unknown is not None else byte_tokens[raw[i]]
            cur_best = fb_score
            cur_take = (i + 1, fb_id)
        best[i] = cur_best
        taken[i] = cur_take
    tokens: list[int] = []
    i = 0
    while i < n:
        step = taken[i]
        if step is None:
            raise RuntimeError(f"DP backtrack missing entry at position {i}")
        next_i, tid = step
        tokens.append(tid)
        i = next_i
    return tokens


def encode_wordpiece_words(
    text: str,
    pretokenizer_name: str,
    index: Mapping[bytes, int],
    scores: Sequence[float],
    unmatchable: float,
    unknown: int | None,
    prefix: str,
    max_chars: int,
) -> list[int]:
    """WordPiece greedy longest-match encoding (BERT / E5 / MPNet)."""
    tokens: list[int] = []
    for word in pretokenize(text, pretokenizer_name):
        if len(word) > max_chars:
            if unknown is not None:
                tokens.append(unknown)
            continue
        start, is_bad = 0, False
        sub_tokens: list[int] = []
        while start < len(word):
            end, cur_id = len(word), None
            while start < end:
                substr = word[start:end] if start == 0 else prefix + word[start:end]
                idx = index.get(substr.encode("utf-8"))
                if idx is not None and scores[idx] > unmatchable:
                    cur_id = idx
                    break
                end -= 1
            if cur_id is None:
                is_bad = True
                break
            sub_tokens.append(cur_id)
            start = end
        if is_bad:
            if unknown is not None:
                tokens.append(unknown)
        else:
            tokens.extend(sub_tokens)
    return tokens


def encode_wordlevel_words(
    text: str,
    pretokenizer_name: str,
    index: Mapping[bytes, int],
    scores: Sequence[float],
    unmatchable: float,
    unknown: int | None,
) -> list[int]:
    """WordLevel direct dictionary lookup encoding."""
    tokens: list[int] = []
    for word in pretokenize(text, pretokenizer_name):
        idx = index.get(word.encode("utf-8"))
        if idx is not None and scores[idx] > unmatchable:
            tokens.append(idx)
        elif unknown is not None:
            tokens.append(unknown)
    return tokens
