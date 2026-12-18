# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is derived
# from tanakh/plamo-translate-desktop's engine::repetition
# (https://github.com/tanakh/plamo-translate-desktop at 3d69a116c45a8116159f1a405311a59039ec4b95), which is under the
# MIT License (it is under Apache-2.0 too; this is the MIT License's notice), Copyright (c) 2026 Hideyuki Tanaka.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""engine/repetition.py (T667, T1665): what a run that falls into a loop is told by. A small model writing greedily can fall
into a cycle and write the same few tokens until it runs out of room (a translation of a long piece of text does:
engine/document.py). For every period up to MAX_PERIOD, the run of tokens each the same as the one a period before it
is kept, a step for each period and token: generate()'s loop does that itself where it is asked to (loops=True; in one
place of the loop, not a function: T639.12), and a stretch of at least least_span() tokens that repeats a cycle at
least MIN_REPEATS times is a loop. The functions here are called once a run: before it (least_span()) and where it
found a loop (kept()).

The form and the numbers are tanakh/plamo-translate-desktop's engine::repetition (3d69a116; the notice above)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np

# the longest cycle told, in tokens (a longer one runs into the limit of the output), how many times a cycle repeats
# at least to be a loop, and the shortest stretch that is one (in a text that repeats nothing of its own)
MAX_PERIOD: Final[int] = 128
MIN_REPEATS: Final[int] = 3
MIN_LOOP_SPAN: Final[int] = 64
# T1665: Upper bound on sequence length to prevent runaway memory allocation during periodic-span scans.
MAX_TOKENS_LEN: Final[int] = 2_000_000

TokenSequence = Sequence[int] | np.ndarray[Any, Any]


def _require_int(value: object, *, field: str, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field}: expected integer, got {type(value).__name__}")
    parsed = int(value.item()) if isinstance(value, np.integer) else int(value)
    if parsed < min_value:
        raise ValueError(f"{field}: value {parsed} is below minimum {min_value}")
    return parsed


def _as_token_array(tokens: TokenSequence, *, field: str) -> np.ndarray[Any, np.dtype[np.int64]]:
    if isinstance(tokens, (str, bytes, bytearray)):
        raise TypeError(f"{field}: expected a 1-D integer token sequence, got {type(tokens).__name__}")
    if isinstance(tokens, np.ndarray):
        arr = tokens
    elif isinstance(tokens, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance]
        if len(tokens) > MAX_TOKENS_LEN:
            raise ValueError(f"{field}: length {len(tokens)} exceeds MAX_TOKENS_LEN ({MAX_TOKENS_LEN})")
        for idx, item in enumerate(tokens):
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError(f"{field}[{idx}]: expected integer token ID, got {type(item).__name__}")
        arr = np.asarray(tokens, dtype=np.int64)
    else:
        raise TypeError(f"{field}: expected a 1-D integer token sequence, got {type(tokens).__name__}")

    if arr.ndim != 1:
        raise ValueError(f"{field}: expected 1-D token sequence, got shape {arr.shape}")
    if arr.size > MAX_TOKENS_LEN:
        raise ValueError(f"{field}: length {arr.size} exceeds MAX_TOKENS_LEN ({MAX_TOKENS_LEN})")
    if arr.dtype == np.bool_:
        raise ValueError(f"{field}: boolean array is not a valid token sequence")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{field}: expected integer dtype, got {arr.dtype}")
    return arr.astype(np.int64, copy=False)


def _as_token_list(tokens: TokenSequence, *, field: str) -> list[int]:
    return [int(v) for v in _as_token_array(tokens, field=field).tolist()]


def longest_periodic_span(tokens: TokenSequence) -> int:
    """the longest stretch of tokens that repeats a cycle of at most MAX_PERIOD tokens MIN_REPEATS times or more (0:
    none): for each period, the longest run of tokens each the same as the one a period before, with the period
    itself (a run of 2 periods is a stretch of 3)"""
    arr = _as_token_array(tokens, field="tokens")
    if len(arr) < MIN_REPEATS:
        return 0
    longest = 0
    for period in range(1, min(MAX_PERIOD, len(arr) - 1) + 1):
        same = np.concatenate(([0], (arr[period:] == arr[:-period]).astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(same))
        if not len(edges):
            continue
        run = int((edges[1::2] - edges[::2]).max())
        if run >= (MIN_REPEATS - 1) * period:
            longest = max(longest, run + period)
    return longest


def least_span(prompt: TokenSequence) -> int:
    """the shortest stretch that is a loop in what a run writes after prompt: MIN_LOOP_SPAN, or twice the longest the
    prompt repeats itself where that is more (a ruler of dashes, a refrain: text the model copies)"""
    return max(MIN_LOOP_SPAN, 2 * longest_periodic_span(prompt))


def repeats_in(tokens: TokenSequence, cycle: TokenSequence) -> int:
    """the most times cycle comes back to back in tokens"""
    tokens_list = _as_token_list(tokens, field="tokens")
    cycle_list = _as_token_list(cycle, field="cycle")
    period = len(cycle_list)
    if period == 0 or len(tokens_list) < period:
        return 0
    most = 0
    limit = len(tokens_list) - period + 1
    for start in range(limit):
        times = 0
        while tokens_list[start + times * period : start + (times + 1) * period] == cycle_list:
            times += 1
        if times > most:
            most = times
    return most


def kept(prompt: TokenSequence, written: TokenSequence, period: int, start: int) -> int:
    """how many of the tokens written are worth keeping where they end in a loop of period from start: to the end of
    the cycle's first time, or, where the prompt has the same cycle (lines the model copies), as many times as the
    prompt has it"""
    prompt_list = _as_token_list(prompt, field="prompt")
    written_list = _as_token_list(written, field="written")
    safe_period = _require_int(period, field="period", min_value=1)
    safe_start = _require_int(start, field="start", min_value=0)
    if safe_start >= len(written_list):
        return len(written_list)
    cycle = written_list[safe_start : safe_start + safe_period]
    if not cycle:
        return len(written_list)
    return min(safe_start + max(repeats_in(prompt_list, cycle), 1) * safe_period, len(written_list))
