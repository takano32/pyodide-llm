# The forward pass outside Python: src/runtime/forward.ts's, over weights in a WebAssembly memory of its own (T93). What
# the page runs; the reference in NumPy is Llama's own (engine/model.py).
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is
# derived from two works under the MIT License, whose notice follows: tairov/llama2.py
# (https://github.com/tairov/llama2.py; its LICENSE names no copyright holder) and karpathy/llama2.c
# (https://github.com/karpathy/llama2.c), Copyright (c) 2023 Andrej.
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

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final, TypeVar

import numpy as np

from engine.proxy import wrap_bridge_error
from engine.sampler import REPETITION_WINDOW

# what an ExternalForward may have for a Llama to run by, in place of the NumPy forward pass and of what a Llama
# has where there is no engine outside (no blocks of a prompt, no steps on the GPU)
STEPS: Final[tuple[str, ...]] = (
    "forward",
    "forward_many",
    "hidden_states",
    "forward_embeddings",
    "prompt_block",
    "gpu_steps",
    "token_block",
)
# the settings forward.ts's generateMany() takes, which are all the GPU's sampler has (shaders/sample.ts): a
# generation with any other (Sampling.beyond()) is the CPU's, step by step. T546: a top-k, min-p and the presence
# penalty too
ON_GPU: Final[tuple[str, ...]] = (
    "temperature",
    "topp",
    "repetition_penalty",
    "top_k",
    "min_p",
    "presence_penalty",
)

# T1621: Defensive memory and step bounds preventing runaway allocations from corrupted plans or inputs.
MAX_VOCAB_SIZE: Final[int] = 10_000_000
MAX_HIDDEN_DIM: Final[int] = 1_048_576
MAX_GPU_STEPS: Final[int] = 1_000_000

_T = TypeVar("_T")


def _require_int(
    value: object,
    *,
    field: str,
    min_value: int = 0,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field}: boolean value is not a valid integer")
    if isinstance(value, np.integer):
        parsed = int(value.item())
    elif isinstance(value, int):
        parsed = value
    elif isinstance(value, (float, np.floating)):
        as_float = float(value.item()) if isinstance(value, np.floating) else float(value)
        if not math.isfinite(as_float) or not as_float.is_integer():
            raise ValueError(f"{field}: non-integral or non-finite float {value!r}")
        parsed = int(as_float)
    else:
        raise ValueError(f"{field}: expected integer, got {type(value).__name__}")
    if parsed < min_value:
        raise ValueError(f"{field}: value {parsed} is below minimum {min_value}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{field}: value {parsed} exceeds maximum {max_value}")
    return parsed


def _require_finite_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field}: expected finite float, got {type(value).__name__}")
    parsed = float(value.item()) if isinstance(value, (np.integer, np.floating)) else float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field}: must be finite, got {parsed!r}")
    return parsed


def _validate_tokens(tokens: Iterable[int], *, field: str = "tokens") -> list[int]:
    if isinstance(tokens, (str, bytes, bytearray)):
        raise TypeError(f"{field}: expected an iterable of token IDs, got {type(tokens).__name__}")
    return [_require_int(tok, field=f"{field}[{idx}]", min_value=0) for idx, tok in enumerate(tokens)]


def _call_external(stage: str, fn: Callable[..., _T], *args: Any) -> _T:
    """Invoke a JS external-engine method and wrap failures as structured BridgeError (T1223)."""
    try:
        return fn(*args)
    except Exception as exc:
        raise wrap_bridge_error(exc, stage=stage) from exc


class ExternalForward:
    """forward() in src/runtime/forward.ts (T93): the engine is made from a plan (engine/plan.py: where every tensor
    is, and the few small arrays Python computes itself), and it writes the logits into one array of Python's, which the
    sampling kernels then read.

    It keeps the JavaScript engine and that array (engine, logits) until release(), and has, of STEPS, forward()
    and whatever else the engine offers. They are closures made here, not methods: a step is one Python call and
    then JavaScript's (it is on the path of every token the page writes)."""

    backend: str
    engine: Any
    logits: np.ndarray[Any, np.dtype[np.float32]] | None
    forward: Callable[..., np.ndarray[Any, np.dtype[np.float32]] | None]
    forward_many: Callable[[Iterable[int], int], Any]
    prompt_block: Callable[[], int]
    hidden_states: Callable[..., np.ndarray[Any, np.dtype[np.float32]]]
    forward_embeddings: Callable[..., np.ndarray[Any, np.dtype[np.float32]] | None]
    gpu_steps: Callable[[Any, Any], Callable[[int, int, Sequence[int], int, Iterable[int]], list[int] | None] | None]
    token_block: Callable[[], int]

    def __init__(self, plan: Mapping[str, Any], external: Any) -> None:
        """plan: forward_plan()'s, which is handed on and not kept (the bytes of its tables would stay in Python for as
        long as the model); external: forward.ts's (Llama's argument), of which start(plan) makes the engine. Nothing
        of a model is read here: a plan and a stand-in for the engine are enough to make one."""
        if not isinstance(plan, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"ExternalForward: plan must be a mapping, got {type(plan).__name__}")
        start_fn = getattr(external, "start", None)
        if not callable(start_fn):
            raise TypeError("ExternalForward: external object must provide a callable start(plan) method")

        vocab_size = _require_int(plan["vocab_size"], field="vocab_size", min_value=1, max_value=MAX_VOCAB_SIZE)
        engine: Any = _call_external("external.start", start_fn, plan)
        self.backend = str(engine.backend)
        logits: np.ndarray[Any, np.dtype[np.float32]] = np.zeros(vocab_size, dtype=np.float32)
        _call_external("external.bind", engine.bind, logits)
        self.engine, self.logits = engine, logits  # keep both alive: JS writes into the array
        released: list[bool] = [False]
        self._released: list[bool] = released
        run = engine.forward

        def _ensure_active() -> None:
            if released[0]:
                raise RuntimeError("ExternalForward has already been released")

        # T108: a prompt's tokens go through the layers several at a time, when forward.ts offers that
        many = getattr(engine, "forwardMany", None)
        if many is not None:
            def _forward_many(tokens: Iterable[int], pos: int) -> Any:
                _ensure_active()
                token_list = _validate_tokens(tokens, field="tokens")
                safe_pos = _require_int(pos, field="pos", min_value=0)
                return _call_external("external.forward_many", many, token_list, safe_pos)

            self.forward_many = _forward_many
            if getattr(engine, "promptBlock", None) is not None:
                def _prompt_block() -> int:
                    _ensure_active()
                    return _require_int(engine.promptBlock, field="promptBlock", min_value=1)

                self.prompt_block = _prompt_block

        hidden = getattr(engine, "forwardHidden", None)
        if hidden is not None:
            dim = _require_int(plan["dim"], field="dim", min_value=1, max_value=MAX_HIDDEN_DIM)

            def _hidden_states(tokens: Iterable[int], pos: int = 0) -> np.ndarray[Any, np.dtype[np.float32]]:
                _ensure_active()
                token_list = _validate_tokens(tokens, field="tokens")
                safe_pos = _require_int(pos, field="pos", min_value=0)
                if not token_list:
                    return np.zeros((0, dim), dtype=np.float32)
                raw_hidden = _call_external("external.hidden_states", hidden, token_list, safe_pos)
                arr = np.asarray(raw_hidden, dtype=np.float32)
                expected = len(token_list) * dim
                if arr.size != expected:
                    raise ValueError(
                        f"hidden_states returned {arr.size} elements, expected {expected} ({len(token_list)} x {dim})"
                    )
                return arr.reshape(len(token_list), dim)

            self.hidden_states = _hidden_states

        embeds_fn = getattr(engine, "forwardEmbeddings", None)
        if embeds_fn is not None:
            dim = _require_int(plan["dim"], field="dim", min_value=1, max_value=MAX_HIDDEN_DIM)

            def _forward_embeddings(
                embeddings: Any,
                pos: int = 0,
                need_logits: bool = False,
            ) -> np.ndarray[Any, np.dtype[np.float32]] | None:
                _ensure_active()
                safe_pos = _require_int(pos, field="pos", min_value=0)
                rows = np.ascontiguousarray(embeddings, dtype=np.float32)
                if rows.ndim != 2 or rows.shape[1] != dim:
                    raise ValueError(f"Expected embeddings of shape (N, {dim}), got {rows.shape}")
                if rows.shape[0] == 0:
                    raise ValueError("Expected non-empty embeddings (N >= 1)")
                if not np.all(np.isfinite(rows)):
                    raise ValueError("Embeddings must contain only finite values (no NaN/Inf)")
                _call_external("external.forward_embeddings", embeds_fn, rows.reshape(-1), safe_pos, bool(need_logits))
                return np.asarray(engine.logits(), dtype=np.float32) if need_logits else None

            self.forward_embeddings = _forward_embeddings

        # T152: the steps of generate() on the GPU, where forward.ts offers that
        on_gpu = getattr(engine, "generateMany", None)
        if on_gpu is not None:
            def gpu_steps(
                sampling: Any,
                rng: Any,
            ) -> Callable[[int, int, Sequence[int], int, Iterable[int]], list[int] | None] | None:
                """many(token, pos, history, count, stops) for one generation: count steps of it on the GPU, by
                sampling and the random numbers of rng, as the tokens sampled (a stop token last) or None where the
                GPU did not take them. None in place of it where the GPU's sampler cannot draw as sampling says."""
                if sampling.beyond(ON_GPU):
                    return None
                temperature = _require_finite_float(sampling.temperature, field="temperature")
                topp = _require_finite_float(sampling.topp, field="topp")
                penalty = _require_finite_float(sampling.repetition_penalty, field="repetition_penalty")
                top_k = _require_int(sampling.top_k, field="top_k", min_value=0)
                min_p = _require_finite_float(sampling.min_p, field="min_p")
                presence = _require_finite_float(sampling.presence_penalty, field="presence_penalty")
                first[0] = None
                said[0] = None

                def many(
                    token: int,
                    pos: int,
                    history: Sequence[int],
                    count: int,
                    stops: Iterable[int],
                ) -> list[int] | None:
                    _ensure_active()
                    safe_token = _require_int(token, field="token", min_value=0)
                    safe_pos = _require_int(pos, field="pos", min_value=0)
                    safe_count = _require_int(count, field="count", min_value=0, max_value=MAX_GPU_STEPS)
                    if safe_count == 0:
                        return []
                    # a number for every step, drawn in the order the CPU draws them (none where greedy);
                    # those of the steps after a stop token go unused
                    randoms = [rng.random() for _ in range(safe_count)] if temperature != 0.0 else []
                    # T546: the history's latest tokens from the first step of the generation on are the sampled ones,
                    # the presence penalty's (generate()'s written: pos is where the history's last token is fed)
                    if first[0] is None:
                        first[0] = safe_pos
                    ids = _call_external(
                        "external.generate_many",
                        on_gpu,
                        safe_token,
                        safe_pos,
                        list(history[-REPETITION_WINDOW:]),
                        len(history),
                        safe_count,
                        temperature,
                        topp,
                        penalty,
                        randoms,
                        list(stops),
                        top_k,
                        min_p,
                        presence,
                        safe_pos - first[0],
                    )
                    return None if ids is None else [int(i) for i in ids]

                return many

            self.gpu_steps = gpu_steps

            def token_block() -> int:
                # T398: what the forward pass of the step before said, where it did (read once); asked of
                # JavaScript after the GPU's steps, and at a generation's first step
                _ensure_active()
                told, said[0] = said[0], None
                return _require_int(engine.tokenBlock, field="tokenBlock", min_value=0) if told is None else told

            self.token_block = token_block

        # T546: the position of the first step of a generation (one that makes logits, on the CPU or asked of the GPU),
        # from which on the history's tokens are sampled ones: gpu_steps() begins a generation with None
        first: list[int | None] = [None]
        # T398: how many steps the GPU takes after the last step on the CPU, as its forward pass answered (None: not
        # said, or read already)
        said: list[int | None] = [None]

        def forward(
            token: int,
            pos: int,
            need_logits: bool = True,
        ) -> np.ndarray[Any, np.dtype[np.float32]] | None:
            _ensure_active()
            safe_token = _require_int(token, field="token", min_value=0)
            safe_pos = _require_int(pos, field="pos", min_value=0)
            try:
                told = run(safe_token, safe_pos, need_logits)
            except Exception as exc:
                raise wrap_bridge_error(exc, stage="external.forward") from exc
            said[0] = None if told is None or not need_logits else _require_int(told, field="tokenBlock", min_value=0)
            if not need_logits:
                return None
            if first[0] is None:
                first[0] = safe_pos
            return logits

        self.forward = forward

    def release(self) -> Any:
        """Lets go of what JavaScript holds for this engine (forward.ts's forward pass and the array it fills). T205:
        what forward.ts answers (a promise, settled once the GPU's worker let go of the device); None the second
        time."""
        self._released[0] = True
        engine, self.engine, self.logits = self.engine, None, None
        return None if engine is None else _call_external("external.release", engine.release)
