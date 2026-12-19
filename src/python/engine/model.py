# Llama: a model loaded from a checkpoint, and its forward pass in NumPy (the reference; the page's is forward.ts).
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

import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from engine import generation
from engine.dtypes import QUANTIZED, dtype_of
from engine.external import STEPS, ExternalForward
from engine.kernels import load_kernels
from engine.kv_cache import (
    KvMode,
    can_reuse_prefix,
    deserialize_kv_snapshot,
    non_rewindable_reason,
    serialize_kv_snapshot,
    truncate_kv_cache,
)
from engine.layers import (
    gelu,
    gelu_erf,
    quick_gelu,
    relu2,
    rope_frequencies,
    rope_magnitude,
    rotated_form,
    rotated_widths,
    silu,
)
from engine.layout import (
    ATTENDING,
    GELU,
    GELU_ERF,
    PARTLY,
    PLE_LAYERS,
    PROPORTIONAL,
    QUICK_GELU,
    RELU2,
    Dims,
    file_size,
    form_of,
    local_layers,
    stateful_kinds,
    unturned_layers,
)
from engine.modelforward import LlamaForwardMixin
from engine.modelsetup import (
    KV_START as KV_START,
)
from engine.modelsetup import (
    MADE as MADE,
)
from engine.modelsetup import (
    OPTIONS as OPTIONS,
)
from engine.modelsetup import (
    OWN as OWN,
)
from engine.modelsetup import (
    PLANNED as PLANNED,
)
from engine.modelsetup import (
    PROMPT_BLOCK as PROMPT_BLOCK,
)
from engine.modelsetup import (
    STATEFUL_LAYERS as STATEFUL_LAYERS,
)
from engine.modelsetup import (
    SWITCHES as SWITCHES,
)
from engine.modelsetup import (
    backend_text as backend_text,
)
from engine.modelsetup import (
    convolution_states as convolution_states,
)
from engine.modelsetup import (
    linear_states as linear_states,
)
from engine.modelsetup import (
    numpy_caches as numpy_caches,
)
from engine.modelsetup import (
    numpy_states as numpy_states,
)
from engine.modelsetup import (
    suited as suited,
)
from engine.modelsetup import (
    switches as switches,
)
from engine.modelsetup import (
    turned_by as turned_by,
)
from engine.modelsetup import (
    turned_heads as turned_heads,
)
from engine.plan import Settings, forward_plan, layer_facts
from engine.proxy import plain
from engine.sampler import KernelSampler, NumpySampler
from engine.tensors import local_tables, read_rows, rope_tables
from engine.tokenizer import SETTINGS, Tokenizer

if TYPE_CHECKING:
    from engine.speculative import SpeculativeDecoder
    from engine.tts import VocosCodecDecoder


class Llama(LlamaForwardMixin):
    """A model: what its checkpoint holds, each row an attribute of its name, the tokenizer, and the parts it writes
    with. The forward pass is one of two: the reference in NumPy, which is this class's own (forward() and the
    methods after it, over the rows as arrays and the keys, values and states kept here), or src/runtime/forward.ts's
    (engine/external.py, with external: what the page runs). The sampler is one of two as well (engine/sampler.py):
    NumPy's or the kernels'. generate() (engine/generation.py) writes with whichever the model has.

    The names of the forward pass's steps are attributes here, and that is how it is chosen: the class has the
    reference's (forward, and no blocks or GPU steps), and an instance whose weights are outside has that part's own
    functions under the same names, set once when it is made. The sampler is one attribute, sampler: the class's is
    the reference, an instance with the kernels has its own. A step of generate() then calls the part itself, with no
    call in between. Tests and tools put their own in these places, on a model or on the class.
    """
    # how a model writes (engine/generation.py)
    generate = generation.generate
    # the reference sampler, NumPy's (it keeps nothing, so one is every model's): an instance with the kernels has a
    # KernelSampler in its place. A generation asks it once how it draws (drawing(), by the settings: a Sampling)
    sampler: NumpySampler | KernelSampler = NumpySampler()
    external_forward: Any = None  # the ExternalForward of a model whose weights are outside Python
    _external: Any = None  # (its engine and the array it fills, until release(): tools read the engine off it)
    forward_many: Any = None  # T108: forward.ts's forwardMany(tokens, pos) for a prompt, where there is one
    prompt_block = staticmethod(lambda: PROMPT_BLOCK)  # T147: how many tokens forward_many() takes at once, now
    # T152: gpu_steps(sampling, rng) is, for one generation, what runs count steps of it on forward.ts's generateMany()
    # (the forward pass and the sampling on the GPU, with the random numbers drawn here) and returns the tokens it
    # sampled (a stop token last), or None where it did not (the CPU then takes the step); None itself where the GPU's
    # sampler has not all the settings. token_block(): how many steps it takes at once now, 0 where the CPU is
    # faster (or there is no GPU)
    gpu_steps: Any = None
    token_block = staticmethod(lambda: 0)

    # Weight and layer-state attributes populated dynamically via file_tensors() / stateful setup
    token_embedding_table: Any
    per_layer_projection: Any
    per_layer_norm: Any
    rms_att_weight: Any
    rms_ffn_weight: Any
    rms_final_weight: Any
    w1: Any
    w2: Any
    w3: Any
    wcls: Any
    moe: Any
    moe_router: Any
    moe_router_bias: Any
    moe_w1: Any
    moe_w2: Any
    moe_w3: Any
    moe_b1: Any
    moe_b2: Any
    moe_b3: Any
    moe_shared_w1: Any
    moe_shared_w2: Any
    moe_shared_w3: Any
    moe_shared_gate: Any
    gated_residual: Any
    hc_attn_norm: Any
    hc_attn_down_inject: Any
    hc_attn_up: Any
    hc_ffn_norm: Any
    hc_ffn_down_inject: Any
    hc_ffn_up: Any
    output_hc_norm: Any
    output_hc_down: Any
    output_hc_up: Any
    ple_proj: Any
    ple_gate: Any
    ple_post: Any
    sparse_attn: Any
    indexer_q: Any
    indexer_k: Any
    indexer_q_norm: Any
    indexer_k_norm: Any
    indexer_k_cache: Any
    ngram_ple: Any
    ngram_ple_table: Any
    ple_conv1d: Any
    ple_key: Any
    ple_value: Any
    ple_norm_conv: Any
    ple_norm_key: Any
    ple_norm_query: Any
    ple_conv_state: Any
    _ple_layer_map: dict[int, int]
    _forward_tokens: list[int]
    linear: Any
    wqkv: Any
    wb: Any
    decay: Any
    wa: Any
    dt_bias: Any
    delta_state: Any
    delta_norm: Any
    wz: Any
    wout: Any
    conv: Any
    conv_state: Any
    win: Any
    key_cache: NDArray[Any] | list[NDArray[Any] | None] | None
    value_cache: NDArray[Any] | list[NDArray[Any] | None] | None
    stats: dict[str, Any]
    state_at: int

    def __init__(self, checkpoint: Any, tokenizer: Any, **options: Any) -> None:
        """checkpoint: llama2.c "legacy" format, a 7 int header then the weights. options: the settings below, by
        their names (OPTIONS: the form's, the tokenizer's, the plan's and the Llama's own); any other is refused.

        dtype="float16" and dtype="int8" are this project's smaller variants (convert_hf.py, quantize.py),
        dtype="int6" (T98) is int8 with six bits a value (pack6), dtype="ternary" (T230) two bits a value with a
        scale per group of 128 (pack_ternary): the weights of a ternary model as they are, and dtype="binary" (T634)
        one bit a value with a scale per group of 128 (pack_binary): a 1-bit model's (ggml's Q1_0) as they are.
        arch="neox": GPT-NeoX, which is arch="gpt2" with RoPE over the first rotary values of every head
        (rotary=0 means all of them) and, when parallel_residual is on, the attention and the FFN both reading
        the same x instead of one after the other.
        arch="qwen35" (T229): Qwen3.5's hybrid attention, see the comment on it in engine/layers.py: a Qwen3 of whose layers
        all but every linear["every"]-th are Gated DeltaNet layers with a state in place of keys and values, and whose
        full-attention layers gate their output. linear: the numbers of those layers (FORM's, the file cannot say
        them); rotary and head_dim as below. The state follows the positions: a run begins at position 0, which
        clears it, and goes on one position after the other (forward() refuses any other).
        arch="lfm2" (T260): Liquid AI's LFM2, see the comment on it in engine/layers.py: a Qwen3 some of whose layers
        are convolution layers, which keep the last taps - 1 tokens' values in place of keys and values.
        convolution: which layers those are and their taps (FORM's, the file cannot say them). The state follows the
        positions as a Qwen3.5's does.
        arch="gemma3" (T261): Google's Gemma 3, see the comment on it in engine/layers.py: a Qwen3 that normalizes
        what its attention and its FFN give as well, whose FFN's activation is a GELU, and most of whose layers
        are local ones. local: which those are, the window they attend and the base RoPE turns them by
        (engine/layout.py's local_layers(); the file is the same whichever they are).
        arch="gemma4" (T331): Google's Gemma 4, a Gemma 3 whose norms are of the weight itself (not 1 + it), that
        normalizes each head of v too (without a weight), whose layers end by multiplying the stream by a number of
        their own (layer_scale), and whose full-attention layers turn the first rotary values of a head by the angles
        of its whole width (proportional RoPE). wide: the layers whose heads are of a size of their own (FORM's: the
        full-attention layers' 512), double: those whose FFN is twice as wide (FORM's), softcap: the logits are
        softcap * tanh(logits / softcap) (0: as they are). kv_shared (T330): the layers that read the keys and values of
        a layer before them in place of their own, and which each reads (FORM's). per_layer (T329): the width of the
        input every layer takes of a table of its own, and of a projection of the token's row (FORM's; 0: none).
        arch="spark" (T342): XHToken's Spark-X2.5, see the comment on it in engine/layers.py: a Llama most of whose
        layers are local ones (local, as a Gemma 3's: whole heads turned by a base of their own), the others turning
        the first rotary values of a head (as a GPT-NeoX's), that gates each head of its attention's output by a value
        of its own (head_gate), and whose FFN's activation is the exact GELU.
        arch="gemma2" (T612): Google's Gemma 2, a Gemma 3 without the norms of the heads of q and k, which caps its
        attention's scores (score_softcap: score_softcap * tanh(scores / score_softcap), 0: as they are) and its
        logits (softcap), and one layer of every two of which is a local one.
        arch="plamo3" (T649.2): Preferred Networks' PLaMo 3, a Gemma 3 whose FFN's activation is a Llama's SiLU and
        whose layers that attend all the positions turn by yarn's tables (rope_scaling: their magnitude is in them).
        arch="gpt2": LayerNorm instead of RMSNorm, GELU instead of SwiGLU (and no gate matrix), a learned table
        of positions instead of RoPE, and a bias after every projection. The tensors of the file differ with it,
        so it is engine/layout.py that says what is there.
        bias=True: the checkpoint ends with a bias for q, k and v of every layer, which is added after those
        projections (Qwen2). The legacy header cannot say so, so the caller does, like the tokenizer settings.
        qk_norm=True (T124): after them come the RMSNorm weights of q and k (one head's size each, per layer), and
        every head of q and k is normalized with them before RoPE (Qwen3). The caller says so, like bias.
        head_dim: the size of a head where it is not dim / n_heads (T124: Qwen3 0.6B has 16 heads of 128 in a dim of
        1024): q and the attention's output are then n_heads * head_dim wide. rms_norm_eps: config.json's, the epsilon
        of every RMSNorm (the kernels take it too).
        rotated (T237): the matrices are in a rotated basis (the comment above hadamard()): its block and the signs
        of every width (FORM's, the file cannot say them). The same tensors in the same places: only what they are
        multiplied by changes, and the row of the embedding is turned back.
        unturned (T255): the layers whose q and k RoPE does not turn (SmolLM3: every fourth), where there are any.
        kinds (T359): the rows the file holds in a kind of their own, {the row's name: "int6", ...} (FORM's, the file
        cannot say them): every other row is stored the way dtype stores a row of its role. T363: a list gives each
        layer of a stack one, and llama.cpp's blocks (engine/dtypes.py's BLOCKS) are kinds: NumPy reads them by the
        converter's readers, and forward.ts (external) multiplies by them as they are (T363.5).
        tiled (T363): wout's columns are in llama.cpp's order of the value heads (FORM's), as a GGUF's blocks have them.
        rope_scaling: config.json's, for the RoPE tables the engine makes (int8, float16; T454: a float32 file's too,
        whose own are then not read: engine/tensors.py's rope_tables()); see rope_frequencies(). ignore_merges: a byte-level BPE takes a pre-tokenized piece that is in the vocabulary
        whole (Llama 3). lowercase (T265), prefixed (T308) and spaced (T400): the tokenizer's, see Tokenizer.
        bos starts every sequence; generation ends when the model emits one of stop_tokens.
        kernels is the path of simdkernel.so: the sampling runs on it (penalize, sample). The forward pass on the
        kernels is src/runtime/forward.ts's (external, below); without external, NumPy computes the forward pass.
        disable: the optimizations to leave out, to measure what each one is worth (T52). Only what already has
        a fallback: "kernels" (NumPy does everything), "int8" (the weights are widened to float32 and the
        float32 kernel multiplies them), "relaxed" (matmul_q8 instead of matmul_q8r), "sampler" (NumPy
        samples) and "kv16" (an int8 model keeps its keys and values in float32 on a shared memory too, T110). Anything else is refused, so that a typo never quietly measures the wrong thing.
        external (T93): the weights are not in Python but in a WebAssembly memory of src/runtime/forward.ts, which also
        runs the forward pass. checkpoint is then None, and external has size (of the file), read(offset, length)
        (a few bytes: the header, the final norm) and start(plan), which gets where every tensor is and returns an
        object with forward(token, pos, need_logits, logits) and backend. Python keeps the tokenizer, generate()
        and the sampling. The NumPy forward cannot run on weights it does not have: disable "kernels" without it.
        """
        checkpoint, dims, stored, shared_weights, settings, reading, own, backend_arg = self._init_from_options(checkpoint, options)
        _, rope_theta, rope_scaling, bos, add_bos, stop_tokens, specials, kernels, _ = own.values()
        disable = self.disabled
        arch = self.arch
        self._init_layer_attrs(dims)
        # a dict from Python, or a JavaScript object from the worker
        rope_scaling = plain(rope_scaling)
        self.rope_magnitude = rope_magnitude(rope_scaling)
        # each row as an attribute of its name: where it is, with the weights outside Python (src/runtime/forward.ts
        # reads them, and widens what has to be widened, itself), or an array
        self.file_tensors(checkpoint, self.rows, stored, shared_weights, backend_arg is not None)
        tables = rope_tables(arch, self.seq_len, dims.wide_head or self.head_size, self.rotary, stored, rope_theta,
                             rope_scaling)
        if tables is not None:
            self.freq_cis_real, self.freq_cis_imag = tables
        self.local_cis = local_tables(self.seq_len, self.head_size, self.local["rope_theta"], rope_frequencies)             if self.local else None
        backend = self._init_backend(dims, stored, settings, tables, backend_arg)
        if kernels and "sampler" not in disable:
            self.sampler = KernelSampler(kernels, self.vocab_size)
        self.backend = backend_text(backend, disable, bool(kernels) or backend_arg is not None)
        self.tokenizer = Tokenizer(tokenizer, self.vocab_size, **reading)
        self.bos, self.stop_tokens, self.add_bos = bos, {int(token) for token in stop_tokens}, bool(add_bos)
        self.specials = tuple(str(special) for special in specials)  # see Tokenizer.encode()
        self.stats = {}
        self._run = 0
        self._kv_tokens: list[int] = []

    def _init_from_options(self, checkpoint: Any, options: dict[str, Any]) -> tuple[Any, Any, str, bool, Any, dict[str, Any], dict[str, Any], Any]:
        strange = [name for name in options if name not in OPTIONS]
        if strange:
            raise TypeError(f"Llama.__init__() got an unexpected keyword argument {strange[0]!r}")
        form = form_of(options)
        arch = form["arch"]
        reading = {SETTINGS[name]: value for name, value in options.items() if name in SETTINGS}
        planned = {name: options.get(name, default) for name, default in PLANNED.items()}
        rotary, parallel_residual, unturned, local, softcap, score_softcap, logit_scale, clip_qkv = (planned[name] for name in (
            "rotary", "parallel_residual", "unturned", "local", "softcap", "score_softcap", "logit_scale", "clip_qkv"))
        own = {name: options.get(name, default) for name, default in OWN.items()}
        dtype, _, _, _, _, _, _, kernels, backend_arg = own.values()
        if backend_arg is not None:
            head = backend_arg.read(0, 28)
            checkpoint = bytes(plain(head))
            if "kernels" in tuple(str(name) for name in planned["disable"]):
                raise ValueError("Without the kernels the weights have to be in Python: load them there instead.")
        header = struct.unpack_from("<7i", checkpoint, 0)
        self.disabled = disable = switches(planned["disable"])
        stored = dtype_of(dtype)
        quantized = stored in QUANTIZED
        self.unturned = unturned_layers(arch, header[2], unturned)
        self.local = local_layers(arch, header[2], local)
        dims = Dims(header, form)
        layout = dims.layout
        (self.dim, self.hidden_dim, self.n_layers, self.n_heads, self.n_kv_heads, self.vocab_size, self.seq_len,
         self.head_size, self.q_dim) = (dims.dim, dims.hidden_dim, dims.n_layers, dims.n_heads, dims.n_kv_heads,
                                        dims.vocab_size, dims.seq_len, dims.head_size, dims.q_dim)
        dim, hidden_dim = self.dim, self.hidden_dim
        shared_weights = dims.shared
        for kind in stateful_kinds():
            setattr(self, kind, getattr(dims, kind))
        suitable = suited(dims, quantized)
        own["kernels"] = load_kernels(kernels) if kernels and "kernels" not in disable and             (suitable or backend_arg is not None) else None
        keep_int8 = backend_arg is not None and suitable and quantized and "int8" not in disable

        self.arch, self.parallel_residual = arch, parallel_residual
        self.rotated = rotated_form(form["rotated"], rotated_widths(dim, self.q_dim, hidden_dim, getattr(dims, "linear", None)))
        if self.rotated is not None and not layout.rotatable:
            raise ValueError("A rotated basis is a Llama's, a Qwen's or a Qwen3.5's: no GPT-2, GPT-NeoX or LFM2 has one.")
        self.turned = turned_by(self.rotated)
        self.rms_norm_eps = float(planned["rms_norm_eps"])
        self.rotary = int(rotary) if rotary else self.head_size
        self.slots = dims.slots
        self.wide = dims.wide
        self.tiled = bool(form["tiled"])
        self.softcap = float(softcap or 0.0)
        self.score_softcap = float(score_softcap or 0.0)
        self.logit_scale = float(1.0 if logit_scale is None else logit_scale)
        self.clip_qkv = float(clip_qkv or 0.0)
        settings = Settings(int8=keep_int8, disable=disable, kv_start=KV_START, rotary=self.rotary,
                            parallel_residual=parallel_residual, rms_norm_eps=self.rms_norm_eps, unturned=self.unturned,
                            rotated=self.rotated, tiled=self.tiled, local=self.local, softcap=self.softcap,
                            score_softcap=self.score_softcap, logit_scale=self.logit_scale,
                            clip_qkv=self.clip_qkv, activations=planned["activations"])
        self.layers = layer_facts(dims, settings)
        self.layer_norm, self.gated_ffn = layout.layer_norm, layout.gated_ffn
        self.activation = {GELU: gelu, GELU_ERF: gelu_erf, RELU2: relu2, QUICK_GELU: quick_gelu}.get(layout.activation, silu)
        self.turning, self.partly = layout.rope is not None, layout.rope in (PARTLY, PROPORTIONAL)
        self.value_norm = layout.value_norm
        return checkpoint, dims, stored, shared_weights, settings, reading, own, backend_arg

    def _init_layer_attrs(self, dims: Any) -> None:
        self.stateful, self.states = None, ()
        self.positions = None
        self.q_norm = self.k_norm = self.wg = None
        self.head_gate = None  # T342
        self.attn_sinks = None  # T3007.1
        self.q_norm_wide = self.k_norm_wide = None  # (T331: of the wide layers)
        self.rms_att_post_weight = self.rms_ffn_post_weight = None
        self.rms_att_sub_weight = self.rms_ffn_sub_weight = None  # T283
        self.layer_scale = None  # T331
        self.per_layer_table = self.ple_gate = None  # T329
        self.per_layer = dims.per_layer
        self.rms_att_weight = self.rms_ffn_weight = self.rms_final_weight = None
        self.moe = dims.moe
        self.moe_router = self.moe_router_bias = None
        self.moe_w1 = self.moe_w2 = self.moe_w3 = None
        self.moe_b1 = self.moe_b2 = self.moe_b3 = None
        self.moe_shared_w1 = self.moe_shared_w2 = self.moe_shared_w3 = None
        self.moe_shared_gate = None
        self.gated_residual = dims.gated_residual
        self.hc_attn_norm = self.hc_attn_down_inject = self.hc_attn_up = None
        self.hc_ffn_norm = self.hc_ffn_down_inject = self.hc_ffn_up = None
        self.output_hc_norm = self.output_hc_down = self.output_hc_up = None
        self.sparse_attn = dims.sparse_attn
        self.indexer_q = self.indexer_k = self.indexer_q_norm = self.indexer_k_norm = None
        self.indexer_k_cache = None
        self.ngram_ple = dims.ngram_ple
        self.ngram_ple_table = None
        self.ple_conv1d = self.ple_key = self.ple_value = None
        self.ple_norm_conv = self.ple_norm_key = self.ple_norm_query = None
        self.ple_conv_state = None
        self._ple_layer_map = {}
        self._forward_tokens = []
        self.rows = dims.rows()
        self.ln_att_bias = self.ln_ffn_bias = self.ln_final_bias = None
        self.bq = self.bk = self.bv = self.bo = self.b1 = self.b2 = None
        self.w3 = None

    def _init_backend(self, dims: Any, stored: str, settings: Any, tables: Any, backend_arg: Any) -> str:
        if backend_arg is not None:
            if file_size(self.rows, stored) != int(backend_arg.size):
                raise ValueError(f"The checkpoint has {int(backend_arg.size)} bytes, and its header asks for "
                                 f"{file_size(self.rows, stored)} as {stored}.")
            outside = self.external_forward = ExternalForward(forward_plan(dims, stored, backend_arg.read, settings._replace(
                tables=tables, local_tables=self.local_cis)), backend_arg)
            self._external = (outside.engine, outside.logits)
            for name in STEPS:
                if hasattr(outside, name):
                    setattr(self, name, getattr(outside, name))
            return outside.backend
        self.key_cache, self.value_cache = numpy_caches(dims, self.layers, kv_start=KV_START)
        self.stateful, states = numpy_states(dims, self.layers)
        if self.stateful is not None:
            self.states = tuple(states)
            for name, state in states.items():
                setattr(self, name, state)
            self.state_at = 0
        if self.sparse_attn is not None and self.indexer_q is not None:
            n_att = len(dims.layers(ATTENDING))
            self.indexer_k_cache = np.zeros(
                (n_att, self.seq_len, int(self.sparse_attn["index_dim"])), dtype=np.float32
            )
        if self.ngram_ple is not None and self.ngram_ple_table is not None:
            ple_layers = dims.layers(PLE_LAYERS)
            self._ple_layer_map = {layer: idx for idx, layer in enumerate(ple_layers)}
            conv_k = int(self.ngram_ple.get("conv_kernel", 4))
            ple_dim = (
                int(self.gated_residual["streams"]) * self.dim
                if self.gated_residual and self.gated_residual.get("hyper_connections")
                else self.dim
            )
            self.ple_conv_state = np.zeros(
                (len(ple_layers), max(0, conv_k - 1), ple_dim), dtype=np.float32
            )
        return "NumPy"

    def embedding(self, token: int, table: Any = None) -> NDArray[Any]:
        """A token's row of the embedding (or of another table read a row at a time: T329's), in float32."""
        tbl: Any = self.token_embedding_table if table is None else table
        if isinstance(tbl, tuple):
            values, scales = cast(tuple[Any, Any], tbl)
            return cast(NDArray[Any], (values[token] * scales[token]).reshape(-1))
        return cast(NDArray[Any], tbl[token].astype(np.float32))

    def file_tensors(self, checkpoint: Any, rows: Any, dtype: str, shared_weights: bool, external: bool) -> None:
        """Takes every row of a file of this dtype as an attribute of its name (engine/tensors.py's read_rows()). A
        method, for a model that has its rows from somewhere else to put its own here (tests/reference/reference_27b.py's, over
        a GGUF)."""
        for name, tensor in read_rows(checkpoint, rows, dtype, shared_weights, external).items():
            setattr(self, name, tensor)

    def release(self) -> Any:
        """Let go of what JavaScript holds for this engine (the forward pass of forward.ts and the array it fills).
        The worker calls it before it drops a model (T93). T205: what forward.ts answers (a promise, settled once the
        GPU's worker let go of the device), for the worker to wait on before it reads the next model; else None."""
        self._external = None
        self._kv_tokens = []
        for name in STEPS:
            self.__dict__.pop(name, None)
        return None if self.external_forward is None else self.external_forward.release()

    def can_reuse_prefix(self) -> bool:
        """T910.1.3: whether this model can safely reuse/rewind its KV cache across turns."""
        return can_reuse_prefix(self)

    def non_rewindable_reason(self) -> str | None:
        """T910.1.3: reason string if prefix KV reuse is unsafe on this model, else None."""
        return non_rewindable_reason(self)

    def snapshot_state(self) -> dict[str, Any]:
        """T1165 / T3014: deep-copy attention KV cache, recurrent hybrid states, and Qwen4 PLE/indexer state."""
        if isinstance(self.key_cache, np.ndarray) and isinstance(self.value_cache, np.ndarray):
            kc: Any = self.key_cache.copy()
            vc: Any = self.value_cache.copy()
        elif isinstance(self.key_cache, list) and isinstance(self.value_cache, list):
            kc = [None if arr is None else arr.copy() for arr in self.key_cache]
            vc = [None if arr is None else arr.copy() for arr in self.value_cache]
        else:
            kc = None
            vc = None
        recurrent = {name: getattr(self, name).copy() for name in self.states}
        ple_conv = getattr(self, "ple_conv_state", None)
        idx_cache = getattr(self, "indexer_k_cache", None)
        return {
            "state_at": int(getattr(self, "state_at", 0)),
            "kv_tokens": list(self._kv_tokens),
            "key_cache": kc,
            "value_cache": vc,
            "recurrent": recurrent,
            "ple_conv_state": ple_conv.copy() if isinstance(ple_conv, np.ndarray) else None,
            "indexer_k_cache": idx_cache.copy() if isinstance(idx_cache, np.ndarray) else None,
            "forward_tokens": list(getattr(self, "_forward_tokens", ())),
        }

    def restore_state(self, snapshot: dict[str, Any]) -> int:
        """T1165 / T3014: atomically restore attention KV cache, recurrent hybrid states, and Qwen4 PLE/indexer state."""
        if not isinstance(cast(object, snapshot), dict):
            raise ValueError("hybrid state snapshot must be a dict")
        raw_recurrent = snapshot.get("recurrent")
        if not isinstance(raw_recurrent, dict):
            raise ValueError(f"hybrid state snapshot keys mismatch: expected {tuple(self.states)}")
        recurrent = cast(dict[str, Any], raw_recurrent)
        if set(recurrent.keys()) != set(self.states):
            raise ValueError(f"hybrid state snapshot keys mismatch: expected {tuple(self.states)}")
        for name in self.states:
            cur = getattr(self, name)
            src = recurrent[name]
            if not isinstance(src, np.ndarray) or cast(NDArray[Any], src).shape != cur.shape:
                raise ValueError(f"hybrid state snapshot shape mismatch for {name}")
        cur_ple = getattr(self, "ple_conv_state", None)
        src_ple = snapshot.get("ple_conv_state")
        if isinstance(cur_ple, np.ndarray):
            cur_ple_nd = cast(NDArray[Any], cur_ple)
            if not isinstance(src_ple, np.ndarray) or cast(NDArray[Any], src_ple).shape != cur_ple_nd.shape:
                raise ValueError("hybrid state snapshot ple_conv_state shape mismatch")
        cur_idx = getattr(self, "indexer_k_cache", None)
        src_idx = snapshot.get("indexer_k_cache")
        if isinstance(cur_idx, np.ndarray):
            cur_idx_nd = cast(NDArray[Any], cur_idx)
            if not isinstance(src_idx, np.ndarray) or cast(NDArray[Any], src_idx).shape != cur_idx_nd.shape:
                raise ValueError("hybrid state snapshot indexer_k_cache shape mismatch")
        kc = snapshot.get("key_cache")
        vc = snapshot.get("value_cache")
        if isinstance(self.key_cache, np.ndarray) and isinstance(self.value_cache, np.ndarray):
            if not isinstance(kc, np.ndarray) or not isinstance(vc, np.ndarray):
                raise ValueError("hybrid state snapshot missing dense key/value cache")
            kc_nd = cast(NDArray[Any], kc)
            vc_nd = cast(NDArray[Any], vc)
            if kc_nd.shape[:2] != self.key_cache.shape[:2] or kc_nd.shape[3:] != self.key_cache.shape[3:]:
                raise ValueError("hybrid state snapshot key_cache shape mismatch")
            self.key_cache = kc_nd.copy()
            self.value_cache = vc_nd.copy()
        elif isinstance(self.key_cache, list) and isinstance(self.value_cache, list):
            if not isinstance(kc, list) or not isinstance(vc, list):
                raise ValueError("hybrid state snapshot per-layer KV cache mismatch")
            kc_list = cast(list[NDArray[Any] | None], kc)
            vc_list = cast(list[NDArray[Any] | None], vc)
            if len(kc_list) != len(self.key_cache):
                raise ValueError("hybrid state snapshot per-layer KV cache mismatch")
            self.key_cache = [None if arr is None else arr.copy() for arr in kc_list]
            self.value_cache = [None if arr is None else arr.copy() for arr in vc_list]
        for name in self.states:
            getattr(self, name)[...] = recurrent[name]
        if isinstance(cur_ple, np.ndarray) and isinstance(src_ple, np.ndarray):
            cast(NDArray[Any], cur_ple)[...] = cast(NDArray[Any], src_ple)
        if isinstance(cur_idx, np.ndarray) and isinstance(src_idx, np.ndarray):
            cast(NDArray[Any], cur_idx)[...] = cast(NDArray[Any], src_idx)
        if "forward_tokens" in snapshot or hasattr(self, "_forward_tokens"):
            self._forward_tokens = [int(t) for t in snapshot.get("forward_tokens", ())]
        state_at = int(snapshot.get("state_at", 0))
        if self.states or hasattr(self, "state_at"):
            self.state_at = state_at
        self._kv_tokens = [int(t) for t in snapshot.get("kv_tokens", [])]
        return state_at

    def truncate_kv(self, pos: int) -> int:
        """T910.1.2: rewind KV cache to `pos`, zeroing positions >= pos."""
        return truncate_kv_cache(self, pos)

    def reset_state(self) -> None:
        """T1185: clear attention KV caches and any recurrent hybrid states back to position 0."""
        self.truncate_kv(0)

    def export_kv_snapshot(
        self,
        *,
        model_version: str,
        tokenizer_hash: str,
        mode: KvMode = "fp16",
        n_tokens: int | None = None,
    ) -> bytes:
        """T910.2.1: serialize the active KV prefix `[0, n_tokens)` for OPFS persistence."""
        reason = self.non_rewindable_reason()
        if reason is not None:
            raise ValueError(f"KV snapshot export unsupported for this model: {reason}")
        if self.key_cache is None or self.value_cache is None:
            raise ValueError("KV cache is not initialized for snapshot export")
        tokens = self._kv_tokens if n_tokens is None else self._kv_tokens[:n_tokens]
        return serialize_kv_snapshot(
            self.key_cache,
            self.value_cache,
            tokens,
            model_version=model_version,
            tokenizer_hash=tokenizer_hash,
            mode=mode,
        )

    def load_kv_snapshot(
        self,
        raw: bytes | bytearray | memoryview,
        *,
        expected_model_version: str | None = None,
        expected_tokenizer_hash: str | None = None,
    ) -> list[int]:
        """T910.2.1: validate and restore a serialized KV snapshot into this model's KV cache."""
        reason = self.non_rewindable_reason()
        if reason is not None:
            raise ValueError(f"KV snapshot restore unsupported for this model: {reason}")
        header, keys, values = deserialize_kv_snapshot(
            raw,
            expected_model_version=expected_model_version,
            expected_tokenizer_hash=expected_tokenizer_hash,
        )
        tokens = [int(t) for t in header["tokens"]]
        n_tokens = len(tokens)
        if n_tokens > self.seq_len:
            raise ValueError(f"snapshot n_tokens={n_tokens} exceeds model seq_len={self.seq_len}")
        if isinstance(self.key_cache, np.ndarray) and isinstance(self.value_cache, np.ndarray):
            if len(keys) != self.key_cache.shape[0]:
                raise ValueError(f"snapshot layer count {len(keys)} != model {self.key_cache.shape[0]}")
            if n_tokens > self.key_cache.shape[2]:
                add = n_tokens - self.key_cache.shape[2]
                pad_shape = (*self.key_cache.shape[:2], add, self.key_cache.shape[3])
                self.key_cache = np.concatenate([self.key_cache, np.zeros(pad_shape, dtype=self.key_cache.dtype)], axis=2)
                self.value_cache = np.concatenate([self.value_cache, np.zeros(pad_shape, dtype=self.value_cache.dtype)], axis=2)
            self.key_cache.fill(0)
            self.value_cache.fill(0)
            for idx, (k_layer, v_layer) in enumerate(zip(keys, values, strict=True)):
                if k_layer is None or v_layer is None:
                    raise ValueError(f"unexpected empty layer {idx} in dense KV cache snapshot")
                if n_tokens > 0:
                    self.key_cache[idx, :, :n_tokens, :] = k_layer
                    self.value_cache[idx, :, :n_tokens, :] = v_layer
        elif isinstance(self.key_cache, list) and isinstance(self.value_cache, list):
            if len(keys) != len(self.key_cache):
                raise ValueError(f"snapshot layer count {len(keys)} != model {len(self.key_cache)}")
            for idx, (k_layer, v_layer) in enumerate(zip(keys, values, strict=True)):
                cur_k = self.key_cache[idx]
                cur_v = self.value_cache[idx]
                if cur_k is None or cur_v is None:
                    continue
                if k_layer is None or v_layer is None:
                    raise ValueError(f"missing KV data for attending layer {idx}")
                if n_tokens > cur_k.shape[1]:
                    add = n_tokens - cur_k.shape[1]
                    pad = (cur_k.shape[0], add, cur_k.shape[2])
                    cur_k = np.concatenate([cur_k, np.zeros(pad, dtype=cur_k.dtype)], axis=1)
                    cur_v = np.concatenate([cur_v, np.zeros(pad, dtype=cur_v.dtype)], axis=1)
                    self.key_cache[idx] = cur_k
                    self.value_cache[idx] = cur_v
                cur_k.fill(0)
                cur_v.fill(0)
                if n_tokens > 0:
                    cur_k[:, :n_tokens, :] = k_layer
                    cur_v[:, :n_tokens, :] = v_layer
        self._kv_tokens = tokens
        return list(tokens)

    def decide(self, record: dict[str, Any], *, head_kind: str = "joint", head: Any = None, head_bytes: Any = None, head_config: Any = None, temperature: float = 1.0) -> dict[str, Any]:
        """T698: evaluate a typed decision record via engine.decide (JointSchemaHead or PointerHead)."""
        from engine.decide import evaluate_decision
        return evaluate_decision(
            self, record, head_kind=head_kind, head=head, head_bytes=head_bytes, head_config=head_config, temperature=temperature
        )

    def forward_many_logits(self, tokens: Sequence[int], pos: int) -> NDArray[Any]:
        """T911.1.3/T911.3.1: forward a batch of tokens at `pos..pos+len-1` and return `(len(tokens), vocab_size)` logits."""
        if int(pos) < 0:
            raise ValueError(f"pos must be non-negative, got {pos}")
        seq = [int(t) for t in tokens]
        if not seq:
            return np.zeros((0, self.vocab_size), dtype=np.float32)
        ext = self.external_forward
        ext_engine = ext.engine if ext is not None else None
        if ext_engine is not None and hasattr(ext_engine, "forwardManyLogits"):
            raw = np.asarray(ext_engine.forwardManyLogits(seq, int(pos)), dtype=np.float32)
            return raw.reshape(len(seq), self.vocab_size)
        rows = [np.asarray(self.forward(tok, int(pos) + i), dtype=np.float32).copy() for i, tok in enumerate(seq)]
        return np.stack(rows, axis=0)

    def speculative_generate(self, *args: Any, **kwargs: Any) -> SpeculativeDecoder:
        """T699/T100: speculative decoding using engine.speculative.SpeculativeDecoder."""
        from engine.speculative import SpeculativeDecoder
        return SpeculativeDecoder(self, *args, **kwargs)

    @staticmethod
    def moe_forward(*args: Any, **kwargs: Any) -> tuple[NDArray[Any], NDArray[Any]]:
        """T699/T338: Mixture-of-Experts routing/execution via engine.moe.topk_route."""
        from engine.moe import topk_route
        return topk_route(*args, **kwargs)

    @staticmethod
    def generate_image(*args: Any, **kwargs: Any) -> NDArray[Any]:
        """T700/T121: autoregressive image generation helper via engine.image_gen.cfg_logits."""
        from engine.image_gen import cfg_logits
        return cfg_logits(*args, **kwargs)

    @staticmethod
    def synthesize_speech(*args: Any, **kwargs: Any) -> VocosCodecDecoder:
        """T700/T122: codec LM TTS decoder helper via engine.tts.VocosCodecDecoder."""
        from engine.tts import VocosCodecDecoder
        return VocosCodecDecoder(*args, **kwargs)
