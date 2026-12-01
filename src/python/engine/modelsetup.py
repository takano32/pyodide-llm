# engine/modelsetup.py (T739): Llama initialization helpers, cache/state factories, and option tables split from engine/model.py.
import numpy as np

from engine.layers import partial_rope, rope, rotate
from engine.layout import FORM, linear_widths
from engine.plan import ATTENTION, Settings
from engine.tokenizer import BOS, SETTINGS

# The KV cache starts with room for this many positions and doubles when a run gets there: a context of 4096
# tokens is 200 MB of cache for llm-jp-3-150m, which a short text should not have to pay for (and WebAssembly
# never gives memory back)
KV_START = 256


# what T52 can leave out, each of them something that already has a fallback
SWITCHES = ("kernels", "int8", "relaxed", "sampler", "kv16")


# T108: how many tokens of a prompt forward_many() takes at once: forward.ts's BATCH. The worker cannot answer a
# message (stop, a new model) while one call runs, and a block of 16 keeps that under a second on a 1.5B model.
# T147: forward.ts says how many it takes (promptBlock: more where the GPU takes the prompt)
PROMPT_BLOCK = 16


# The NumPy forward pass's part of each kind of layer that keeps a state (engine/layout.py's Stateful, by its name):
# the method of Llama that takes a token through one such layer, (a, xb) -> what the layer adds to x, and its states,
# (the kind's numbers, how many such layers, dim) -> {the attribute: the array, zero before the first token}. A model
# has them under those names, and follow() clears them at position 0.
def linear_states(linear, layers, dim):
    """A matrix for every value head, and the last conv - 1 tokens' q, k and v before the convolution (the oldest
    first): of a size the context does not change."""
    return {"delta_state": np.zeros((layers, linear["value_heads"], linear["key_dim"], linear["value_dim"]), dtype=np.float32),
            "conv_state": np.zeros((layers, linear["conv"] - 1, linear_widths(linear)[0]), dtype=np.float32)}


def convolution_states(convolution, layers, dim):
    """T260: the last taps - 1 tokens' values before the convolution alone (the oldest first)."""
    return {"conv_state": np.zeros((layers, convolution["taps"] - 1, dim), dtype=np.float32)}


STATEFUL_LAYERS = {"linear": ("linear_attention", linear_states), "convolution": ("short_convolution", convolution_states)}


def turned_heads(v, cos, sin, facts, partly):
    """q or k of an attending layer as its heads, turned by RoPE as the layer's facts say (layer_facts()): not at all
    (T255: a layer RoPE leaves alone, or a model without RoPE), the first "rotary" values of every head (partly: a
    GPT-NeoX's, T331 a Gemma 4's full-attention layers', T342 a Spark's) or the whole of every head (T261: a local
    layer always)."""
    if not facts["rope"]:
        return v.reshape(-1, facts["head"])
    if partly and not facts["local"]:
        return partial_rope(v.reshape(-1, facts["head"]), cos, sin, facts["rotary"])
    return rope(v, cos, sin)


# T639.8: the stages of making a Llama, each a function of what it is given (the Dims, the facts of its layers), so
# that each can be tried alone
def switches(disable):
    """The optimizations to leave out (T52: SWITCHES' names) as a tuple of str: a ValueError for any other name, so
    that a typo never quietly measures the wrong thing."""
    disable = tuple(str(name) for name in disable)
    unnamed = [name for name in disable if name not in SWITCHES]
    if unnamed:
        raise ValueError(f"There is no optimization called {unnamed[0]!r}: {', '.join(SWITCHES)}.")
    return disable


def suited(dims, quantized):
    """Whether the int8 kernels can take the matrices of a model of these numbers (engine/layout.py's Dims): those of
    a quantized file in groups of 32 only (T229: and a linear-attention layer's output matrix, whose rows are as long
    as its value heads together). Those of a file that is not quantized always."""
    return not quantized or (all(width % 32 == 0 for width in (dims.dim, dims.q_dim, dims.kv_dim, dims.hidden_dim))
                             and (dims.linear is None or linear_widths(dims.linear)[2] % 32 == 0))


def turned_by(rotated):
    """What a model's matrices read their input as (T237): the input itself, or, in a rotated basis (rotated_form()'s),
    the input turned by the signs of its width and the block. Of the signs and the block themselves, not of a model: a
    function that held the model would be a cycle of references, and the weights would then stay until a collection."""
    if rotated is None:
        return lambda v: v
    signs, block = rotated["signs"], rotated["block"]
    return lambda v: rotate(v, signs[v.size], block)


def numpy_caches(dims, layers, kv_start=KV_START):
    """The keys and the values the NumPy forward pass keeps of a model (its Dims, its layers' facts: layer_facts()),
    room for KV_START positions to begin with: an array for the layers that attend (the linear-attention layers and the
    convolution layers have none), or T331 one for each, of the size of its heads, where they differ or T330 some read
    another's (None for those)."""
    attending = [facts for facts in layers if facts["kind"] == ATTENTION]
    positions = min(kv_start, dims.seq_len)
    if dims.wide is None and dims.sharing is None:
        keys = np.zeros((len(attending), dims.n_kv_heads, positions, dims.head_size), dtype=np.float32)
        return keys, np.zeros_like(keys)
    keys = [np.zeros((facts["kv_heads"], positions, facts["head"]), dtype=np.float32) if facts["kept"] >= 0 else None
            for facts in attending]
    return keys, [None if each is None else np.zeros_like(each) for each in keys]


def numpy_states(dims, layers):
    """(the name of the reference's step of the layers that keep a state, {the attribute: its state}) of a model (its
    Dims, its layers' facts) as STATEFUL_LAYERS has them; (None, {}) of one whose layers all attend."""
    if dims.stateful_kind is None:
        return None, {}
    step, states = STATEFUL_LAYERS[dims.stateful_kind]
    attending = sum(facts["kind"] == ATTENTION for facts in layers)
    return step, states(getattr(dims, dims.stateful_kind), dims.n_layers - attending, dims.dim)


def backend_text(backend, disable, kernels):
    """What the line under an answer says ran it: the forward pass's backend, then the sampling where it is NumPy's
    though there are kernels (or forward.ts) to sample on, then what was left out (disable: switches()'), since the
    line has to say what the numbers are the numbers of."""
    if kernels and "sampler" in disable:
        backend += ", NumPy sampling"
    if disable:
        backend += " (without " + ", ".join(name for name in SWITCHES if name in disable) + ")"
    return backend


# T639.1: what a Llama is given besides its two files, by whose it is, each in one table: the form's (engine/layout.py's
# FORM, read by form_of()), the tokenizer's (engine/tokenizer.py's SETTINGS: the Tokenizer has their defaults), the plan's
# (engine/plan.py's Settings, but for what the Llama makes of the others: MADE) and the Llama's own (OWN). A setting that
# is added is a line of one of them and where it is read; a name that is in none of them is refused
MADE = ("int8", "kv_start", "tables", "local_tables")
PLANNED = {name: Settings._field_defaults[name] for name in Settings._fields if name not in MADE and name not in FORM}
OWN = {"dtype": "float32", "rope_theta": 10000.0, "rope_scaling": None, "bos": BOS, "add_bos": True, "stop_tokens": (BOS,),
       "specials": (), "kernels": None, "backend": None}
OPTIONS = (*FORM, *SETTINGS, *PLANNED, *OWN)


