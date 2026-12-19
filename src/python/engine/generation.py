# generate(): the prompt through the model, then a token at a time until a stop token, as pieces of text.
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is
# derived from three works under the MIT License, whose notice follows: tairov/llama2.py
# (https://github.com/tairov/llama2.py; its LICENSE names no copyright holder), karpathy/llama2.c
# (https://github.com/karpathy/llama2.c), Copyright (c) 2023 Andrej, and (T667: the runs of each period that tell a
# loop) tanakh/plamo-translate-desktop's engine::repetition (https://github.com/tanakh/plamo-translate-desktop at
# 3d69a116c45a8116159f1a405311a59039ec4b95; under Apache-2.0 too), Copyright (c) 2026 Hideyuki Tanaka.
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
from __future__ import annotations

import codecs
import time
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from engine.kv_cache import can_reuse_prefix, longest_common_prefix, truncate_kv_cache
from engine.repetition import MAX_PERIOD, MIN_REPEATS, kept, least_span
from engine.sampler import Sampling, StopStringMatcher
from engine.tokenizer import Unreplaced

# T520: the marks of a thought, in the formats of the list that think (Qwen3, Qwen3.5, DeepSeek-R1's distills, Granite
# 4.2, SmolLM3, MiniCPM5, Spark-X...): a token each in their vocabularies.
THOUGHT_OPENS, THOUGHT_CLOSES = "<think>", "</think>"
# T592.1: the marks of every kind of thought, the opening and the closing one. Harmony's (llm-jp-4's thinking forms)
# is its analysis channel, which its format opens (three tokens: no model of the list opens it itself) and its <|end|>
# closes; the answer is the final channel's message after it. T614: PLaMo 3's (PLaMo 3 610M Fin Instruct writes
# them itself after its format's header), three tokens each (<|plamo:begin_, think, :plamo|>): mark_of() finds no one
# token of them, so the engine follows no such thought and its budget closes none. The page folds the same, by the
# text (src/page/thought.ts' MARKS)
THOUGHT_MARKS = ((THOUGHT_OPENS, THOUGHT_CLOSES), ("<|channel|>analysis<|message|>", "<|end|>"),
                 ("<|plamo:begin_think:plamo|>", "<|plamo:end_think:plamo|>"))


def mark_of(model: Any, mark: str) -> int | None:
    """T520: the token of a mark of a thought, where the model's vocabulary has it as one piece (None where it does
    not: a model that does not think, whose text may spell the mark out). Not only where it is among the specials: a
    DeepSeek-R1 distill's entry names other specials, and the model writes the token all the same."""
    try:
        tokens = model.tokenizer.encode(mark, (mark,))
    except KeyError:  # (no such piece: Tokenizer.encode() looks the special up in the vocabulary)
        return None
    return tokens[0] if len(tokens) == 1 else None


def multi_mark(model: Any, mark: str) -> tuple[int, ...] | None:
    """T655: the tuple of tokens of a multi-token thought mark (PLaMo 3's <|plamo:begin_think:plamo|> /
    <|plamo:end_think:plamo|>, three tokens each) when the model's specials contain a part of it and encoding
    round-trips to mark; None otherwise (plain vocabularies that spell <think> out as letters are not matched)."""
    specials = getattr(model, "specials", ())
    if not any(special and special in mark for special in specials):
        return None
    try:
        tokens = model.tokenizer.encode(mark, specials)
    except KeyError:
        return None
    if len(tokens) < 2:
        return None
    text = b"".join(model.tokenizer.decode(model.bos, token, model.bos) for token in tokens).decode("utf-8", "replace")
    return tuple(tokens) if text == mark else None


def thought_marks(model: Any, prompt: str | Sequence[int]) -> tuple[int | tuple[int, ...] | None, int | tuple[int, ...] | None, bool]:
    """T592.1, T655: the token (int) or token tuple of the marks of the thought a run follows (opens: None where the
    model cannot write it itself; closes: None where there is no thought to follow) and whether the prompt opened it:
    the first kind of THOUGHT_MARKS that the prompt ends in the opening mark of (and the model has the closing one of),
    else the first the model may open and close itself (including multi-token marks whose closing mark is multi-token,
    such as PLaMo 3's)."""
    for opening, closing in THOUGHT_MARKS:
        single_open = mark_of(model, opening)
        single_close = mark_of(model, closing)
        closes = single_close if single_close is not None else multi_mark(model, closing)
        if closes is None:
            continue
        opens = single_open if single_open is not None else (multi_mark(model, opening) if single_close is None else None)
        if isinstance(prompt, str):
            opened = prompt.rstrip().endswith(opening)
        else:  # (T666: the ids of a request, which open a thought where they end in its mark's token(s))
            seq = (opens,) if isinstance(opens, int) else opens
            opened = bool(seq) and len(prompt) >= len(seq) and tuple(prompt[-len(seq):]) == seq
        if opened:
            return opens, closes, True
    for opening, closing in THOUGHT_MARKS:
        single_close = mark_of(model, closing)
        closes = single_close if single_close is not None else multi_mark(model, closing)
        if closes is None:
            continue
        opens = mark_of(model, opening) if single_close is not None else (mark_of(model, opening) or multi_mark(model, opening))
        if opens is not None:
            return opens, closes, False
    return None, None, False


def _encode_and_validate_prompt(
    model: Any,
    prompt: str | Sequence[int],
    steps: int,
    thinking: Any,
) -> tuple[list[int], int]:
    prompt_tokens: list[int]
    if isinstance(prompt, str):
        prompt_tokens = (
            model.tokenizer.encode(prompt, model.specials, model.bos if getattr(model, "add_bos", True) else None)
            if prompt
            else []
        )
    else:
        prompt_tokens = [int(token) for token in prompt]
        if not all(0 <= token < model.vocab_size for token in prompt_tokens):
            raise ValueError(f"The prompt has an id that is no token of the vocabulary (0 to {model.vocab_size - 1}).")
    if steps <= 0 or steps > model.seq_len:
        steps = model.seq_len
    if len(prompt_tokens) >= steps:
        raise ValueError(f"The prompt is {len(prompt_tokens)} tokens long, but only {steps - 1} fit.")
    if not (isinstance(thinking, int) and not isinstance(thinking, bool) and thinking >= 0):
        raise ValueError(f"thinking is a number of tokens, 0 or more (not {thinking!r}).")
    return prompt_tokens, steps


def _prepare_prefix_cache(
    model: Any,
    prompt_full: list[int],
    rest: list[int],
    prefix_cache: bool,
) -> int:
    reusable = bool(prefix_cache) and can_reuse_prefix(model)
    prev_tokens = list(getattr(model, "_kv_tokens", ())) if reusable else []
    reused = longest_common_prefix(prev_tokens, prompt_full, max_reuse=len(rest)) if reusable else 0
    if reusable and len(prev_tokens) > reused:
        truncate_kv_cache(model, reused)
    elif not reusable and getattr(model, "_kv_tokens", None):
        model._kv_tokens = []
    return reused


def _sample_next_tokens(
    model: Any,
    token: int,
    pos: int,
    steps: int,
    history: list[int],
    written: list[int],
    draw: Any,
    on_gpu: Any,
    stops: list[int] | None,
    thinking: int,
    inside: bool,
    thought: int | None,
    diagnostics: Any,
) -> tuple[list[int], int]:
    chosen: list[int] | None = None
    kv_len = pos
    if on_gpu is not None:
        many = min(model.token_block(), steps - pos)
        if thinking and inside and thought is not None:
            many = min(many, thinking - thought)
        if many > 0:
            chosen = on_gpu(token, pos, history, many, stops)
            if chosen:
                kv_len = pos + len(chosen)
    if not chosen:
        if draw is None:
            raise RuntimeError("Token sampler draw function is not initialized")
        if diagnostics is None:
            chosen = [draw(model.forward(token, pos), history, written)]
        else:
            step_t0 = time.perf_counter()
            step_logits = model.forward(token, pos)
            chosen = [draw(step_logits, history, written)]
            step_ms = (time.perf_counter() - step_t0) * 1000.0
            tok_id = chosen[0]
            tok_text = bytes(model.tokenizer.decode(token, tok_id, model.bos)).decode("utf-8", "replace")
            def _decode_tok(tid: int, _prev: int = token) -> str:
                return bytes(model.tokenizer.decode(_prev, tid, model.bos)).decode("utf-8", "replace")

            diagnostics.record_token(
                step_logits,
                tok_id,
                step_ms=step_ms,
                text=tok_text,
                token_text_fn=_decode_tok,
            )
        kv_len = pos + 1
    return chosen, kv_len


def _update_thought_state(
    written: list[int],
    inside: bool,
    thought: int | None,
    opens_seq: tuple[int, ...] | None,
    closes_seq: tuple[int, ...] | None,
) -> tuple[bool, int | None]:
    if inside and closes_seq is not None and len(written) >= len(closes_seq) and tuple(written[-len(closes_seq):]) == closes_seq:
        if len(closes_seq) > 1 and thought is not None:
            thought = max(0, thought - (len(closes_seq) - 1))
        return False, thought
    if inside:
        return True, (thought or 0) + 1
    if opens_seq is not None and len(written) >= len(opens_seq) and tuple(written[-len(opens_seq):]) == opens_seq:
        return True, thought or 0
    return inside, thought


def _detect_repetition_loop(
    written: list[int],
    token: int,
    text: str,
    least: int,
    runs: list[int],
    ends: list[int],
    said: int,
    found: tuple[int, int] | None,
) -> tuple[int, tuple[int, int] | None]:
    said += len(text)
    ends.append(said)
    last = len(written) - 1
    for period in range(1, min(MAX_PERIOD, last) + 1):
        same = runs[period - 1] + 1 if written[last - period] == token else 0
        runs[period - 1] = same
        if found is None and same + period >= least and same >= (MIN_REPEATS - 1) * period:
            found = period, last + 1 - same - period
    return said, found


def _flush_final_text(
    utf8: Any,
    unreplaced: Any,
    stop_matcher: StopStringMatcher,
) -> list[str]:
    out: list[str] = []
    text = utf8.decode(b"", final=True)
    if unreplaced is not None:
        text = unreplaced(text, final=True)
    if stop_matcher.active and stop_matcher.matched is None:
        if text:
            emit, hit_stop = stop_matcher.feed(text)
            if emit:
                out.append(emit)
            if not hit_stop:
                rem = stop_matcher.flush()
                if rem:
                    out.append(rem)
        else:
            rem = stop_matcher.flush()
            if rem:
                out.append(rem)
    elif text:
        out.append(text)
    return out


def _record_generation_stats(
    model: Any,
    run: int,
    history: list[int],
    kv_len: int,
    *,
    count: int,
    sampled: int,
    forced: int,
    reused: int,
    start: float,
    sampling_start: float,
    first_token: float | None,
    thought: int | None,
    cut: bool,
    loops: bool,
    loop: int | None,
) -> None:
    if run != model._run:
        return
    if can_reuse_prefix(model):
        model._kv_tokens = history[:kv_len]
    now = time.perf_counter()
    model.stats = {
        "tokens": count,
        "seconds": now - start,
        "tokens_per_second": sampled / (now - sampling_start) if now > sampling_start else 0.0,
        "sampled": sampled,
        "prompt_tokens": forced,
        "prefix_reused_tokens": reused,
        "prompt_seconds": sampling_start - start,
        "prompt_tokens_per_second": forced / (sampling_start - start) if sampling_start > start else 0.0,
        "first_token_seconds": first_token - start if first_token is not None else 0.0,
        "thought": thought,
        "thought_cut": cut,
        **({"loop": loop} if loops else {}),
    }


def _init_sampler_step(model: Any, sampling: Sampling, rng: Any) -> tuple[Any, Any, list[int]]:
    draw = (
        model.sampler.drawing(sampling, rng, model.tokenizer.containing(sampling.dry_sequence_breakers))
        if sampling.dry
        else model.sampler.drawing(sampling, rng)
    )
    on_gpu = model.gpu_steps(sampling, rng) if model.gpu_steps is not None else None
    stops = sorted(model.stop_tokens)
    return draw, on_gpu, stops


def _choose_step_tokens(
    model: Any,
    token: int,
    pos: int,
    steps: int,
    blocks: int,
    fed: list[int],
    rest: list[int],
    history: list[int],
    written: list[int],
    draw: Any,
    on_gpu: Any,
    stops: list[int] | None,
    thinking: int,
    inside: bool,
    thought: int | None,
    closes_seq: tuple[int, ...] | None,
    closing_queue: list[int],
    cut: bool,
    sampling_start: float,
    diagnostics: Any,
) -> tuple[list[int], int, bool, float]:
    if pos < blocks:
        block = fed[pos:pos + model.prompt_block()]
        if model.forward_many is None:
            raise RuntimeError("model.forward_many is required for batched prompt prefill")
        model.forward_many(block, pos)
        return rest[pos:pos + len(block)], pos + len(block), cut, sampling_start
    if pos < len(rest):
        model.forward(token, pos, need_logits=False)
        return [rest[pos]], pos + 1, cut, time.perf_counter()
    if closing_queue or (thinking and inside and thought is not None and thought >= thinking):
        if not closing_queue:
            if closes_seq is None:
                raise RuntimeError("Thinking budget exceeded without a closing token sequence")
            closing_queue.extend(closes_seq)
            cut = True
        if model.forward_many is not None:
            model.forward_many([token], pos)
        else:
            model.forward(token, pos, need_logits=False)
        return [closing_queue.pop(0)], pos + 1, cut, sampling_start
    chosen, kv_len = _sample_next_tokens(
        model, token, pos, steps, history, written, draw, on_gpu, stops, thinking, inside, thought, diagnostics
    )
    return chosen, kv_len, cut, sampling_start


def generate(model: Any, prompt: str | Sequence[int] = "", steps: int = 256, seed: Any = None, echo: bool = True, thinking: int = 0, loops: bool = False, prefix_cache: bool = True, stop: Any = None, diagnostics: Any = None, **settings: Any) -> Iterator[str]:
    """Yield the text piece by piece, as it is generated. prompt: a text, or (T666) the ids of a request after the
    BOS (engine/pfml.py's), which go to the model as they are. echo=False leaves the prompt out of it (an instruction
    wrapped in a template, which nobody wants to read back). settings: how the tokens are drawn, Sampling's by their
    names (temperature, topp, repetition_penalty, top_k, min_p, presence_penalty, and T668's DRY: dry_multiplier and
    the rest), which says what each is and refuses what it cannot be. None of them is read here: the samplers have them.

    thinking (T520): the budget of a thought, in tokens (0: none). A model that has the marks of a thought in its
    vocabulary (mark_of()) is followed in and out of it (the format may open it: a prompt that ends in <think>, or in
    harmony's analysis channel: thought_marks()); once a thought has this many tokens and is still open, the closing
    mark is written in place of the next draws, as llama.cpp's reasoning budget does, and the model goes on to its answer. The stats say how long the thought was (thought: None
    where there was none) and whether the budget closed it (thought_cut).

    loops (T667): end the run where what it wrote falls into a loop (engine/repetition.py: a translation of a long
    text asks for it, engine/document.py; an answer does not, and nothing of it is kept for one). The stats then say
    where (loop: how many characters of the text written are worth keeping, where it ended in a loop; None where it
    did not).

    model: who writes, a Llama (whose generate() this is). Its parts are read off it as a run needs them and not
    handed over once, since a test or a tool may have put another in a part's place after the model was made: the
    tokenizer (with specials, bos, stop_tokens and seq_len), the forward pass (forward(); forward_many() and
    prompt_block() for a prompt's blocks, gpu_steps() and token_block() for steps on the GPU, where there are)
    and the sampler (its drawing()). What the run took is left in its stats."""
    sampling = Sampling(**settings)
    prompt_tokens, steps = _encode_and_validate_prompt(model, prompt, steps, thinking)
    opens, closes, inside = thought_marks(model, prompt)
    opens_seq = (opens,) if isinstance(opens, int) else opens
    closes_seq = (closes,) if isinstance(closes, int) else closes
    thought: int | None = 0 if inside else None
    cut = False
    closing_queue: list[int] = []
    rng = np.random.default_rng(seed)
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
    unreplaced = Unreplaced(model.tokenizer.replaced) if model.tokenizer.replaced else None
    stop_matcher = StopStringMatcher(stop)
    least: int = least_span(prompt_tokens) if loops else 0
    runs: list[int] = [0] * MAX_PERIOD if loops else []
    ends: list[int] = []
    said: int = 0
    found: tuple[int, int] | None = None
    loop: int | None = None

    model._run += 1
    run = model._run
    prepend = getattr(model, "add_bos", True) or not prompt_tokens
    first, rest = (model.bos, prompt_tokens) if prepend else (prompt_tokens[0], prompt_tokens[1:])
    token, count, sampled, forced = first, 0, 0, 0
    history: list[int] = [first]
    written: list[int] = []
    start = sampling_start = time.perf_counter()
    first_token: float | None = None
    reused = kv_len = 0
    try:
        if not prepend:
            forced += 1
            count += 1
            if echo:
                first_text = utf8.decode(model.tokenizer.decode(model.bos, first, model.bos))
                first_text = unreplaced(first_text) if unreplaced is not None else first_text
                if first_text:
                    yield first_text
        reused = _prepare_prefix_cache(model, [first, *rest], rest, prefix_cache)
        fed = [first, *rest[:-1]] if model.forward_many is not None and rest else []
        blocks, pos, kv_len = len(fed), reused, reused
        for p in range(reused):
            next_token = rest[p]
            text = utf8.decode(model.tokenizer.decode(token, next_token, model.bos))
            token = next_token
            history.append(token)
            forced += 1
            count += 1
            if echo:
                text = unreplaced(text) if unreplaced is not None else text
                if text:
                    yield text
        if reused > 0:
            sampling_start = time.perf_counter()
        should_cancel = getattr(model, "should_cancel", None)
        draw = on_gpu = stops = None
        while pos < steps:
            if should_cancel is not None and should_cancel():
                break
            if draw is None and pos >= blocks:
                if blocks:
                    sampling_start = time.perf_counter()
                draw, on_gpu, stops = _init_sampler_step(model, sampling, rng)
            chosen, kv_len, cut, sampling_start = _choose_step_tokens(
                model, token, pos, steps, blocks, fed, rest, history, written,
                draw, on_gpu, stops, thinking, inside, thought, closes_seq, closing_queue,
                cut, sampling_start, diagnostics,
            )
            ended = False
            for next_token in chosen:
                if should_cancel is not None and should_cancel():
                    ended = True
                    break
                drawn = pos >= len(rest)
                if drawn:
                    sampled += 1
                    first_token = time.perf_counter() if first_token is None else first_token
                    if next_token in model.stop_tokens:
                        ended = True
                        break
                text = utf8.decode(model.tokenizer.decode(token, next_token, model.bos))
                token = next_token
                history.append(token)
                if drawn:
                    written.append(token)
                    inside, thought = _update_thought_state(written, inside, thought, opens_seq, closes_seq)
                else:
                    forced += 1
                count += 1
                if echo or drawn:
                    text = unreplaced(text) if unreplaced is not None else text
                    if text:
                        if drawn and stop_matcher.active:
                            emit, hit_stop = stop_matcher.feed(text)
                            if emit:
                                yield emit
                            if hit_stop:
                                ended = True
                                break
                        else:
                            yield text
                pos += 1
                if loops and drawn:
                    said, found = _detect_repetition_loop(written, token, text, least, runs, ends, said, found)
                    if found is not None:
                        ended = True
                        break
            if ended:
                break
        if found is not None:
            loop = ends[kept(prompt_tokens, written, *found) - 1]
        yield from _flush_final_text(utf8, unreplaced, stop_matcher)
    finally:
        _record_generation_stats(
            model, run, history, kv_len,
            count=count, sampled=sampled, forced=forced, reused=reused,
            start=start, sampling_start=sampling_start, first_token=first_token,
            thought=thought, cut=cut, loops=loops, loop=loop,
        )
