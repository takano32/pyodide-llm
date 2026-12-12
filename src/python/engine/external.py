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
import numpy as np

from engine.proxy import wrap_bridge_error
from engine.sampler import REPETITION_WINDOW

# what an ExternalForward may have for a Llama to run by, in place of the NumPy forward pass and of what a Llama
# has where there is no engine outside (no blocks of a prompt, no steps on the GPU)
STEPS = ("forward", "forward_many", "hidden_states", "forward_embeddings", "prompt_block", "gpu_steps", "token_block")
# the settings forward.ts's generateMany() takes, which are all the GPU's sampler has (shaders/sample.ts): a
# generation with any other (Sampling.beyond()) is the CPU's, step by step. T546: a top-k, min-p and the presence
# penalty too
ON_GPU = ("temperature", "topp", "repetition_penalty", "top_k", "min_p", "presence_penalty")



def _call_external(stage: str, fn, *args):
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

    def __init__(self, plan, external):
        """plan: forward_plan()'s, which is handed on and not kept (the bytes of its tables would stay in Python for as
        long as the model); external: forward.ts's (Llama's argument), of which start(plan) makes the engine. Nothing
        of a model is read here: a plan and a stand-in for the engine are enough to make one."""
        engine = _call_external("external.start", external.start, plan)
        self.backend = str(engine.backend)
        logits = np.zeros(plan["vocab_size"], dtype=np.float32)
        _call_external("external.bind", engine.bind, logits)
        self.engine, self.logits = engine, logits  # keep both alive: JS writes into the array
        run = engine.forward
        # T108: a prompt's tokens go through the layers several at a time, when forward.ts offers that
        many = getattr(engine, "forwardMany", None)
        if many is not None:
            self.forward_many = lambda tokens, pos: _call_external("external.forward_many", many, list(tokens), pos)
            if getattr(engine, "promptBlock", None) is not None:
                self.prompt_block = lambda: int(engine.promptBlock)
        hidden = getattr(engine, "forwardHidden", None)
        if hidden is not None:
            dim = int(plan["dim"])
            self.hidden_states = lambda tokens, pos=0: (
                np.zeros((0, dim), dtype=np.float32) if not tokens
                else np.asarray(_call_external("external.hidden_states", hidden, list(tokens), pos), dtype=np.float32).reshape(len(tokens), dim)
            )
        embeds_fn = getattr(engine, "forwardEmbeddings", None)
        if embeds_fn is not None:
            dim = int(plan["dim"])
            def _forward_embeddings(embeddings, pos=0, need_logits=False):
                rows = np.ascontiguousarray(embeddings, dtype=np.float32)
                if rows.ndim != 2 or rows.shape[1] != dim:
                    raise ValueError(f"Expected embeddings of shape (N, {dim}), got {rows.shape}")
                _call_external("external.forward_embeddings", embeds_fn, rows.reshape(-1), pos, need_logits)
                return np.asarray(engine.logits(), dtype=np.float32) if need_logits else None
            self.forward_embeddings = _forward_embeddings
        # T152: the steps of generate() on the GPU, where forward.ts offers that
        on_gpu = getattr(engine, "generateMany", None)
        if on_gpu is not None:
            def gpu_steps(sampling, rng):
                """many(token, pos, history, count, stops) for one generation: count steps of it on the GPU, by
                sampling and the random numbers of rng, as the tokens sampled (a stop token last) or None where the
                GPU did not take them. None in place of it where the GPU's sampler cannot draw as sampling says."""
                if sampling.beyond(ON_GPU):
                    return None
                temperature, topp, penalty = sampling.temperature, sampling.topp, sampling.repetition_penalty
                top_k, min_p, presence = sampling.top_k, sampling.min_p, sampling.presence_penalty
                first[0] = None
                said[0] = None

                def many(token, pos, history, count, stops):
                    # a number for every step, drawn in the order the CPU draws them (none where greedy);
                    # those of the steps after a stop token go unused
                    randoms = [rng.random() for _ in range(count)] if temperature != 0.0 else []
                    # T546: the history's latest tokens from the first step of the generation on are the sampled ones,
                    # the presence penalty's (generate()'s written: pos is where the history's last token is fed)
                    if first[0] is None:
                        first[0] = pos
                    ids = _call_external(
                        "external.generate_many",
                        on_gpu,
                        token,
                        pos,
                        list(history[-REPETITION_WINDOW:]),
                        len(history),
                        count,
                        temperature,
                        topp,
                        penalty,
                        randoms,
                        list(stops),
                        top_k,
                        min_p,
                        presence,
                        pos - first[0],
                    )
                    return None if ids is None else [int(i) for i in ids]

                return many

            self.gpu_steps = gpu_steps

            def token_block():
                # T398: what the forward pass of the step before said, where it did (read once); asked of
                # JavaScript after the GPU's steps, and at a generation's first step
                told, said[0] = said[0], None
                return int(engine.tokenBlock) if told is None else told

            self.token_block = token_block

        # T546: the position of the first step of a generation (one that makes logits, on the CPU or asked of the GPU),
        # from which on the history's tokens are sampled ones: gpu_steps() begins a generation with None
        first: list[int | None] = [None]
        # T398: how many steps the GPU takes after the last step on the CPU, as its forward pass answered (None: not
        # said, or read already)
        said: list[int | None] = [None]

        def forward(token, pos, need_logits=True):
            try:
                told = run(token, pos, need_logits)
            except Exception as exc:
                raise wrap_bridge_error(exc, stage="external.forward") from exc
            said[0] = None if told is None or not need_logits else int(told)
            if not need_logits:
                return None
            if first[0] is None:
                first[0] = pos
            return logits

        self.forward = forward

    def release(self):
        """Lets go of what JavaScript holds for this engine (forward.ts's forward pass and the array it fills). T205:
        what forward.ts answers (a promise, settled once the GPU's worker let go of the device); None the second
        time."""
        engine, self.engine, self.logits = self.engine, None, None
        return None if engine is None else _call_external("external.release", engine.release)
