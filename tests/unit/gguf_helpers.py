"""Shared GGUF fixture builders split from test_gguf.py (T722)."""
import json
import struct

import llama2_convert
import numpy as np
from conftest import synthetic_weights
from llama2_convert import Conversion, Incomplete
from llm import rope_frequencies
from made_up import unigram  # noqa: F401 (the other tests take it from here)
from test_convert import safetensors_file

NAMES = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
         "lm_head.weight": "output.weight"}

LAYER = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attn_q",
         "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
         "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm"}  # a Qwen3's (T203)

TURNED = ("llama", "granite", "smollm3")  # (T255: a SmolLM3's as well) the architectures whose q and k llama.cpp's convert turns (T253: a Granite's too)

def q8_0_blocks(values):
    """llama.cpp's Q8_0 (ggml-quants.c's quantize_row_q8_0_ref): per 32 values d = largest / 127 in float32, the
    values times 1 / d rounded half away from zero, and d kept as float16; a d under float16's smallest half step
    is kept as 0, and its values read back 0. T145: as llama.cpp rounds, to the bit (it rounded by the float16 d
    before), so that tests/eval/gguf_check.py's nearest reference is 0 off for a GGUF of the original's values."""
    groups = values.reshape(-1, 32).astype(np.float32)
    d = np.abs(groups).max(axis=1) / np.float32(127)
    scales = d.astype(np.float16)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d > 0)
        scaled = groups * inverse[:, None]
        ints = np.where(scales[:, None] > 0, np.sign(scaled) * np.floor(np.abs(scaled) + 0.5), 0).astype(np.int8)
    return np.concatenate([scales.view(np.uint8).reshape(-1, 2), ints.view(np.uint8)], axis=1).tobytes(), \
        (ints.astype(np.float32) * scales.astype(np.float32)[:, None]).reshape(values.shape)

def pq2_0_blocks(values):
    """Prism ML's PQ2_0 (T235) as its fork of llama.cpp writes it (ggml-quants.c's quantize_row_pq2_0_ref): per 128
    values d = the largest, the values over d rounded to -1, 0 or 1 and kept as that plus 1 in two bits, the first value
    in the lowest bits of a byte, after d as float16. And what the block then stands for: (code - 1) * d."""
    groups = values.reshape(-1, 128).astype(np.float32)
    d = np.abs(groups).max(axis=1).astype(np.float16)
    with np.errstate(divide="ignore", invalid="ignore"):
        codes = np.where(d[:, None] > 0, np.rint(groups / d.astype(np.float32)[:, None]), 0).astype(np.int64) + 1
    packed = (codes.reshape(-1, 32, 4) << (0, 2, 4, 6)).sum(axis=2).astype(np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), packed], axis=1).tobytes(), \
        ((codes - 1).astype(np.float32) * d.astype(np.float32)[:, None]).reshape(values.shape)

def metadata_value(kind, value):
    """A GGUF metadata value of a ggml kind: 4 a uint32, 5 an int32, 6 a float32, 7 a bool, 8 a string, and 9 an array,
    given as (the kind of its items, the items)."""
    if kind == 8:
        return struct.pack("<Q", len(value.encode())) + value.encode()
    if kind == 9:
        item, values = value
        return struct.pack("<IQ", item, len(values)) + b"".join(metadata_value(item, one) for one in values)
    return struct.pack({4: "<I", 5: "<i", 6: "<f", 7: "<?"}[kind], value)

def turn(w, heads):
    """What llama.cpp's convert does to q and k of a Llama."""
    rows = w.shape[0] // heads
    return w.reshape(heads, 2, rows // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)

def gguf_name(name):
    if name in NAMES:
        return NAMES[name]
    _, _, layer, *rest = name.split(".")
    return f"blk.{layer}.{LAYER['.'.join(rest[:-1])]}.{rest[-1]}"

def gguf_file(tensors, published, vocab_size, arch="llama", pre="gpt-2", theta=10000.0, more=(), extra=None, bos=1, eos=2,
              matrices=(q8_0_blocks, 8), turned=None, vocabulary=None, first=None):
    """A GGUF v3 of these Hugging Face tensors, and the tensors as the GGUF holds them (Q8_0 rounds).
    more: further metadata (key, GGUF type, value); extra: {GGUF name: float32 values} written as they are
    (rope_freqs.weight). bos, eos: None leaves the token out (unsloth's Qwen3 GGUFs name no BOS). matrices: what makes
    the blocks of a matrix and their ggml type (T235: pq2_0_blocks and 142). turned: whether q and k are turned, as
    llama.cpp turns a Llama's (and a Granite's) and leaves a Qwen2's (the default: arch in TURNED; T250's review: the
    other way round is a GGUF the reader does not read). vocabulary (T505.2): {"model", "tokens", "kinds", "scores"} in
    the place of the byte-level BPE one of pieces w0, w1 ... that are all normal (scores: None for none). pre: None
    leaves the name out. first: {GGUF name: float32 values} written before every other tensor, as llama.cpp's
    converter writes a rope_freqs."""
    turned = arch in TURNED if turned is None else turned
    vocabulary = {"model": "gpt2", "tokens": [f"w{i}" for i in range(vocab_size)], "kinds": [1] * vocab_size, "scores": None,
                  **(vocabulary or {})}
    string = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    heads = {"q_proj": published["num_attention_heads"], "k_proj": published["num_key_value_heads"]}
    metadata = [("general.architecture", 8, arch), (f"{arch}.block_count", 4, published["num_hidden_layers"]),
                (f"{arch}.context_length", 4, published["max_position_embeddings"]),
                (f"{arch}.embedding_length", 4, published["hidden_size"]),
                (f"{arch}.feed_forward_length", 4, published["intermediate_size"]),
                (f"{arch}.attention.head_count", 4, published["num_attention_heads"]),
                (f"{arch}.attention.head_count_kv", 4, published["num_key_value_heads"]),
                (f"{arch}.rope.freq_base", 6, theta), ("tokenizer.ggml.model", 8, vocabulary["model"]),
                *([("tokenizer.ggml.pre", 8, pre)] if pre is not None else []),
                *[(f"tokenizer.ggml.{key}_token_id", 4, id) for key, id in (("bos", bos), ("eos", eos)) if id is not None],
                *more]
    tokens, scores = vocabulary["tokens"], vocabulary["scores"]
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors) + len(extra or {}) + len(first or {}), len(metadata) + 3 + (scores is not None))]
    for key, kind, value in metadata:
        out.append(string(key) + struct.pack("<I", kind))
        out.append(metadata_value(kind, value))
    out.append(string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(string, tokens)))
    out.append(string("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *vocabulary["kinds"]))
    out.append(string("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, 0))
    if scores is not None:
        out.append(string("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, len(scores)) + struct.pack(f"<{len(scores)}f", *scores))
    held, blobs, offset = {}, [], 0
    for name, values in (first or {}).items():
        blob = np.asarray(values, np.float32).tobytes()
        out.append(string(name) + struct.pack("<I", 1) + struct.pack("<Q", len(values)) + struct.pack("<IQ", 0, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    for name, tensor in tensors.items():
        stored = tensor
        kind = next((k for k in heads if f".{k}." in name), None)
        if turned and kind:
            stored = turn(tensor, heads[kind])
        if tensor.ndim == 2:
            blob, rounded = matrices[0](stored)
            held[name] = rounded  # as the GGUF holds it (turned, for q and k of a Llama and of a Granite)
            type_ = matrices[1]
        else:
            blob, type_ = stored.astype(np.float32).tobytes(), 0
            held[name] = stored.astype(np.float32)
        out.append(string(gguf_name(name)) + struct.pack("<I", tensor.ndim) + struct.pack(f"<{tensor.ndim}Q", *reversed(tensor.shape))
                   + struct.pack("<IQ", type_, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    # after every other tensor, as Swallow 8B's GGUF has its rope_freqs
    for name, values in (extra or {}).items():
        blob = np.asarray(values, np.float32).tobytes()
        out.append(string(name) + struct.pack("<I", 1) + struct.pack("<Q", len(values)) + struct.pack("<IQ", 0, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    # the values the GGUF stands for, back in Hugging Face's order: what a safetensors of the same model holds
    same = {}
    for name, values in held.items():
        kind = next((k for k in heads if f".{k}." in name), None)
        same[name] = llama2_convert.unturned(values, heads[kind]) if turned and kind else values
    return head + b"".join(blobs), same

def fed(file, dtype, chunk=4096):
    conversion = None
    for size in (100, 1000, len(file)):
        try:
            conversion = Conversion.from_gguf(file[:size], dtype=dtype, max_seq_len=1 << 20)
            break
        except Incomplete:
            continue
    for start in range(conversion.base, len(file), chunk):
        conversion.feed(file[start:start + chunk])
    conversion.finish()
    return conversion

def with_original(file, published, vocabulary, name, dtype, chunk=4096, **more):
    """What worker.js does for such an item: the GGUF's header made a safetensors one, then the original's files.
    more: what else Conversion() takes (piece)."""
    header, base = llama2_convert.gguf_weights(file, json.dumps(published))
    conversion = Conversion(header, base, json.dumps(published), vocabulary, name, dtype=dtype, max_seq_len=1 << 20,
                            start=base, **more)
    for start in range(base, len(file), chunk):
        conversion.feed(file[start:start + chunk])
    conversion.finish()
    return conversion

def sentencepiece(vocab_size):
    from make_hf_fixture import field
    NORMAL, UNKNOWN, CONTROL = 1, 2, 3
    pieces = [("<unk>", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL)]
    pieces += [(f"▁w{i}", NORMAL) for i in range(vocab_size - len(pieces))]
    model = b"".join(field(1, field(1, text.encode()) + field(2, -float(i)) + field(3, kind)) for i, (text, kind) in enumerate(pieces))
    return model + field(2, field(3, 1)) + field(3, field(1, b"identity"))

EPS = ("llama.attention.layer_norm_rms_epsilon", 6, 1e-5)  # llama.cpp always writes it

LLAMA3 = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 64}

def llama3_table(published):
    width = llama2_convert.head_size(published)
    return rope_frequencies(width, 10000.0) / rope_frequencies(width, 10000.0, LLAMA3)

def qwen3_gguf(head_size, eps=1e-6, bos=1, eos=2, turned=None):
    from test_qwen3 import qwen3
    config, weights = synthetic_weights(n_kv_heads=2, head_size=head_size)
    tensors, published = qwen3(config, weights, True)
    published["rms_norm_eps"] = eps
    # llama.cpp writes the size of a head as the length of a key, whatever it is, and always the epsilon
    more = [("qwen3.attention.key_length", 4, config["head_size"]), ("qwen3.attention.layer_norm_rms_epsilon", 6, eps)]
    file, same = gguf_file(tensors, published, config["vocab_size"], "qwen3", pre="qwen2", more=more, bos=bos, eos=eos,
                           turned=turned)
    return config, published, file, same

YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192}

def bonsai_gguf(yarn=YARN, head_size=0, bos=1, eos=2, also=(), matrices=(pq2_0_blocks, 142), shared=True, theta=1000000.0):
    """A small Qwen3 as Ternary-Bonsai's GGUF has one: PQ2_0 matrices (rows of 128 and 256), F32 norms, and yarn.
    also: further metadata. matrices: the blocks and ggml type of the matrices (T230: tests/unit/test_ternary.py's PTQ1_0).
    shared: the classifier is the embedding (the 1.7B and the 4B), or a matrix of its own (the 8B)."""
    from test_qwen3 import qwen3
    config, weights = synthetic_weights(dim=128, hidden_dim=256, n_kv_heads=2, vocab_size=40, head_size=head_size, shared=shared)
    tensors, published = qwen3(config, weights, shared)
    published = {**published, "rms_norm_eps": 1e-6, "rope_theta": theta, "max_position_embeddings": 32768}
    more = [("qwen3.attention.key_length", 4, config["head_size"]), ("qwen3.attention.layer_norm_rms_epsilon", 6, 1e-6),
            *also]
    if yarn:
        published["rope_scaling"] = yarn
        more += [("qwen3.rope.scaling.type", 8, "yarn"), ("qwen3.rope.scaling.factor", 6, yarn["factor"]),
                 ("qwen3.rope.scaling.original_context_length", 4, yarn["original_max_position_embeddings"])]
    file, same = gguf_file(tensors, published, config["vocab_size"], "qwen3", pre="qwen2", theta=theta, more=more,
                           bos=bos, eos=eos, matrices=matrices)
    return config, published, file, same

BONSAI_SIZES = {"the 1.7B's": {},
                "the 4B's: heads wider than dim / heads, theta 5e6": {"head_size": 64, "theta": 5e6},
                "the 8B's: a classifier of its own, yarn from 16384":
                    {"shared": False, "yarn": {**YARN, "original_max_position_embeddings": 16384}}}

BONSAI_ENTRIES = {"the 1.7B's": "hf-ternary-bonsai-1.7b", "the 4B's: heads wider than dim / heads, theta 5e6": "hf-ternary-bonsai-4b",
                  "the 8B's: a classifier of its own, yarn from 16384": "hf-ternary-bonsai-8b"}

def listed_options():
    """The options of every Hugging Face entry of src/models.ts, by its id."""
    import subprocess
    from pathlib import Path
    script = ("import('./src/models.ts').then(({ MODELS }) => console.log(JSON.stringify(Object.fromEntries("
              "MODELS.filter((m) => m.hf).map((m) => [m.id, m.options ?? {}])))))")
    return json.loads(subprocess.check_output(["node", "-e", script], cwd=Path(__file__).resolve().parent.parent.parent))

def file_without_it():
    return bonsai_gguf()[2]

GPT2_NAMES = {"wte.weight": "token_embd.weight", "wpe.weight": "position_embd.weight", "ln_f.weight": "output_norm.weight",
              "ln_f.bias": "output_norm.bias", "ln_1": "attn_norm", "attn.c_attn": "attn_qkv", "attn.c_proj": "attn_output",
              "ln_2": "ffn_norm", "mlp.c_fc": "ffn_up", "mlp.c_proj": "ffn_down"}

NEOX_NAMES = {"gpt_neox.embed_in.weight": "token_embd.weight", "embed_out.weight": "output.weight",
              "gpt_neox.final_layer_norm.weight": "output_norm.weight", "gpt_neox.final_layer_norm.bias": "output_norm.bias",
              "input_layernorm": "attn_norm", "attention.query_key_value": "attn_qkv", "attention.dense": "attn_output",
              "post_attention_layernorm": "ffn_norm", "mlp.dense_h_to_4h": "ffn_up", "mlp.dense_4h_to_h": "ffn_down"}

CONV1D = ("attn_qkv", "attn_output", "ffn_up", "ffn_down")  # GPT-2's matrices, which llama.cpp stores as (out, in)

def other_gguf(tensors, config, split=True, transposed=True, matrices=(q8_0_blocks, 8)):
    """A GGUF v3 of a GPT-2's or GPT-NeoX's Hugging Face tensors the way llama.cpp writes one (checked on the real
    files by Range, T136's third stage): GPT-2's Conv1D matrices turned to (out, in) and a copy of the embedding as
    output.weight, GPT-NeoX's query_key_value (and its bias) as all of q, then k, then v; Q8_0 matrices (GPT-2's
    positions F32), F32 vectors. Returns the file and, under the Hugging Face names, the values it stands for.
    split=False, transposed=False: those two left as Hugging Face has them, as a GGUF of 2023 has GPT-NeoX's
    query_key_value (stockmark's, T250's review): the same values in an order the reader does not read. matrices:
    what makes a matrix's blocks and their ggml type, as gguf_file()'s (T502: llama.cpp's K-quantized blocks)."""
    string = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    neox = config["model_type"] == "gpt_neox"
    arch = "gptneox" if neox else "gpt2"
    heads = config["num_attention_heads"] if neox else config["n_head"]
    dim = config["hidden_size"] if neox else config["n_embd"]
    metadata = [("general.architecture", 8, arch), (f"{arch}.embedding_length", 4, dim),
                (f"{arch}.attention.head_count", 4, heads), (f"{arch}.attention.layer_norm_epsilon", 6, 1e-5)]
    if neox:
        metadata += [(f"{arch}.block_count", 4, config["num_hidden_layers"]),
                     (f"{arch}.context_length", 4, config["max_position_embeddings"]),
                     (f"{arch}.feed_forward_length", 4, config["intermediate_size"]),
                     (f"{arch}.rope.dimension_count", 4, llama2_convert.rotary_dim(config)),
                     (f"{arch}.use_parallel_residual", 7, config["use_parallel_residual"])]
    else:
        metadata += [(f"{arch}.block_count", 4, config["n_layer"]), (f"{arch}.context_length", 4, config["n_positions"]),
                     (f"{arch}.feed_forward_length", 4, config["n_inner"])]
    names = NEOX_NAMES if neox else GPT2_NAMES
    stored = {}  # GGUF name: (Hugging Face name, the values as the GGUF holds them)
    for name, tensor in tensors.items():
        if name.endswith(("masked_bias", "inv_freq")):
            continue  # nothing llama.cpp writes
        short = name.removeprefix("transformer.")
        if short in names:
            stored[names[short]] = (name, tensor)
            continue
        parts = short.split(".")
        at = 3 if neox else 2  # gpt_neox.layers.N. or h.N.
        layer, what, kind = parts[at - 1], ".".join(parts[at:-1]), parts[-1]
        gguf, value = names[what], tensor
        if not neox and kind == "weight" and gguf in CONV1D and transposed:
            value = tensor.T
        if neox and gguf == "attn_qkv" and split:
            value = tensor.reshape(heads, 3, dim // heads, -1).swapaxes(0, 1).reshape(tensor.shape)
        stored[f"blk.{layer}.{gguf}.{kind}"] = (name, value)
    if not neox:
        stored["output.weight"] = (None, stored["token_embd.weight"][1])
    out = [b"GGUF", struct.pack("<IQQ", 3, len(stored), len(metadata))]
    for key, kind, value in metadata:
        out.append(string(key) + struct.pack("<I", kind))
        out.append(string(value) if kind == 8 else struct.pack({4: "<I", 6: "<f", 7: "<?"}[kind], value))
    blobs, offset, same = [], 0, {}
    for gguf, (name, value) in stored.items():
        if value.ndim == 2 and gguf != "position_embd.weight":
            make, type_ = matrices
            blob, held = make(np.ascontiguousarray(value))
        else:
            blob, held, type_ = np.ascontiguousarray(value, np.float32).tobytes(), value.astype(np.float32), 0
        if name is not None:  # back to the Hugging Face tensor these values stand for
            if not neox and gguf.startswith("blk.") and gguf.endswith(".weight") and gguf.split(".")[2] in CONV1D and transposed:
                held = held.T
            if neox and ".attn_qkv." in gguf and split:
                held = held.reshape(3, heads, dim // heads, -1).swapaxes(0, 1).reshape(held.shape)
            same[name] = np.ascontiguousarray(held)
        out.append(string(gguf) + struct.pack("<I", value.ndim) + struct.pack(f"<{value.ndim}Q", *reversed(value.shape))
                   + struct.pack("<IQ", type_, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    return head + b"".join(blobs), same

def the_other(model):
    from test_gpt2 import gpt2_model
    from test_neox import neox_model
    if model == "gpt2":
        return gpt2_model()
    return neox_model(*{"neox": (0.25, True), "neox-serial": (1.0, False)}[model])

QWEN35_NAMES = {"embed_tokens.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}

QWEN35_LAYER = {**LAYER, "post_attention_layernorm": "post_attention_norm",
                "linear_attn.in_proj_qkv": "attn_qkv", "linear_attn.in_proj_z": "attn_gate",
                "linear_attn.in_proj_a": "ssm_alpha", "linear_attn.in_proj_b": "ssm_beta",
                "linear_attn.conv1d": "ssm_conv1d", "linear_attn.norm": "ssm_norm", "linear_attn.out_proj": "ssm_out"}

QWEN35_WHOLE = {"linear_attn.A_log": "ssm_a", "linear_attn.dt_bias": "ssm_dt.bias"}

QWEN35_VALUE_HEADS = {"linear_attn.in_proj_qkv.weight": (True, True, 0), "linear_attn.in_proj_z.weight": (False, True, 0),
                      "linear_attn.in_proj_a.weight": (False, False, 0), "linear_attn.in_proj_b.weight": (False, False, 0),
                      "linear_attn.dt_bias": (False, False, 0), "linear_attn.A_log": (False, False, 0),
                      "linear_attn.conv1d.weight": (True, True, 0), "linear_attn.out_proj.weight": (False, True, 1)}

QWEN35 = {"dim": 64, "hidden_dim": 128, "n_heads": 4, "n_kv_heads": 2, "head_dim": 32, "key_heads": 2, "value_heads": 2, "key_dim": 16,
              "value_dim": 16, "vocab_size": 40}

def tiled_places(what, text):
    """(the axis, for each place along it the place Hugging Face has that entry at) where llama.cpp writes a tensor of
    a linear-attention layer with its value heads tiled (T245: more value heads than key heads), else None. Hugging
    Face holds the value heads of key head 0, then those of key head 1; llama.cpp every key head's first, then every
    key head's second (conversion/qwen.py's _reorder_v_heads builds the same index for a LoRA's tensors)."""
    keys, values = text["linear_num_key_heads"], text["linear_num_value_heads"]
    if what not in QWEN35_VALUE_HEADS or values == keys:
        return None
    after_keys, of_a_head, axis = QWEN35_VALUE_HEADS[what]
    first = 2 * keys * text["linear_key_head_dim"] if after_keys else 0
    size = text["linear_value_head_dim"] if of_a_head else 1
    heads = np.arange(values * size).reshape(keys, values // keys, size).transpose(1, 0, 2).reshape(-1)
    return axis, np.concatenate([np.arange(first), first + heads])

def qwen35_gguf(more=(), bos=1, eos=2, change=None, fold=None, matrices=None, tile=True, **shape):
    """A GGUF v3 of a small Qwen3.5 the way llama.cpp writes one (as unsloth's Qwen3.5-0.8B Q8_0 is, T236): the
    language model's tensors alone, the norms with the 1 the model adds to them (not a linear-attention layer's own),
    A_log as -exp(A_log) and named ssm_a, dt_bias named ssm_dt.bias, the convolution without its axis of one, q with
    its gate and k as Hugging Face holds them, and where a key head has more value heads than one (the 4B and up, T245)
    the value heads tiled (tiled_places(); tile: False leaves them as Hugging Face has them, which llama.cpp does not);
    Q8_0 matrices (the two small ones of the gates too), F32 vectors and convolution. Returns the config.json, the file, and under the Hugging Face names the values it stands for: the
    matrices as Q8_0 rounds them, everything else as the original has it.
    more: further metadata; change(stored): alters what is written, {GGUF name: [bytes, ggml type, shape]}.
    fold(tensors): the Hugging Face tensors as the file is to hold them (T237: in a rotated basis); matrices: what
    makes a matrix's blocks and their ggml type, where not Q8_0 (as gguf_file's), or what says so for each GGUF name
    (T362: a file whose matrices are of several types)."""
    what = None
    from conftest import qwen35_model
    tensors, config = qwen35_model(**{**QWEN35, **shape})
    if fold:
        tensors = fold(tensors)
    text = config["text_config"]
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."
    stored, same = {}, {}
    for name, tensor in tensors.items():
        if name == "lm_head.weight":
            gguf = "output.weight"
        elif name.startswith(prefix) and not name.startswith("model.visual."):
            short = name[len(prefix):]
            _, layer, *rest = short.split(".")
            what = ".".join(rest)
            gguf = QWEN35_NAMES.get(short) or (f"blk.{layer}.{QWEN35_WHOLE[what]}" if what in QWEN35_WHOLE else
                                               f"blk.{layer}.{QWEN35_LAYER['.'.join(rest[:-1])]}.{rest[-1]}")
        else:
            same[name] = tensor  # the vision model and the look-ahead head: in the original, not in this GGUF
            continue
        value = tensor
        if name.endswith(".A_log"):
            value = -np.exp(tensor.astype(np.float32))
        elif name.endswith(".conv1d.weight"):
            value = tensor.reshape(tensor.shape[0], tensor.shape[-1])
        elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
            value = tensor.astype(np.float32) + np.float32(1)
        places = tiled_places(what, text) if tile and name.startswith(prefix + "layers.") else None
        if places:
            value = value.take(places[1], axis=places[0])
        if value.ndim == 2 and not name.endswith(".conv1d.weight"):
            blocks, block_type = matrices(gguf) if callable(matrices) else matrices or (q8_0_blocks, 8)
            blob, held = blocks(np.ascontiguousarray(value))
            if places:  # the values Q8_0 rounds them to, back at the places Hugging Face has them at
                back = np.empty_like(held)
                back[(slice(None),) * places[0] + (places[1],)] = held
                held = back
            stored[gguf], same[name] = [blob, block_type, value.shape], held
        else:
            stored[gguf], same[name] = [np.ascontiguousarray(value, np.float32).tobytes(), 0, value.shape], tensor
    if change:
        change(stored)
    arch, rope = "qwen35", text["rope_parameters"]
    metadata = [("general.architecture", 8, arch), (f"{arch}.block_count", 4, text["num_hidden_layers"]),
                (f"{arch}.context_length", 4, text["max_position_embeddings"]),
                (f"{arch}.embedding_length", 4, text["hidden_size"]),
                (f"{arch}.feed_forward_length", 4, text["intermediate_size"]),
                (f"{arch}.attention.head_count", 4, text["num_attention_heads"]),
                (f"{arch}.attention.head_count_kv", 4, text["num_key_value_heads"]),
                (f"{arch}.attention.key_length", 4, text["head_dim"]),
                (f"{arch}.attention.layer_norm_rms_epsilon", 6, text["rms_norm_eps"]),
                (f"{arch}.rope.freq_base", 6, float(rope["rope_theta"])),
                (f"{arch}.rope.dimension_count", 4, int(text["head_dim"] * rope["partial_rotary_factor"])),
                (f"{arch}.ssm.conv_kernel", 4, text["linear_conv_kernel_dim"]),
                (f"{arch}.ssm.state_size", 4, text["linear_key_head_dim"]),
                (f"{arch}.ssm.group_count", 4, text["linear_num_key_heads"]),
                (f"{arch}.ssm.time_step_rank", 4, text["linear_num_value_heads"]),
                (f"{arch}.ssm.inner_size", 4, text["linear_value_head_dim"] * text["linear_num_value_heads"]),
                (f"{arch}.full_attention_interval", 4, text["full_attention_interval"]),
                ("tokenizer.ggml.model", 8, "gpt2"), ("tokenizer.ggml.pre", 8, "qwen35"),
                *[(f"tokenizer.ggml.{key}_token_id", 4, id) for key, id in (("bos", bos), ("eos", eos)) if id is not None],
                *more]
    string = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    tokens = [f"w{i}" for i in range(text["vocab_size"])]
    out = [b"GGUF", struct.pack("<IQQ", 3, len(stored), len(metadata) + 3)]
    for key, kind, value in metadata:
        out.append(string(key) + struct.pack("<I", kind))
        out.append(metadata_value(kind, value))
    out.append(string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(string, tokens)))
    out.append(string("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *[1] * len(tokens)))
    out.append(string("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, 0))
    blobs, offset = [], 0
    for gguf, (blob, type_, shape) in stored.items():
        out.append(string(gguf) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
                   + struct.pack("<IQ", type_, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    return config, head + b"".join(blobs), same

def safetensors_conversion(same, config, vocabulary, dtype, **more):
    safetensors = safetensors_file(same)
    size = struct.unpack("<Q", safetensors[:8])[0]
    expected = Conversion(safetensors[8:8 + size].decode(), 8 + size, json.dumps(config), vocabulary, "tokenizer.json",
                          dtype=dtype, max_seq_len=1 << 20, **more)
    expected.feed(safetensors)
    expected.finish()
    return expected

QWEN35_SHAPES = {"every second": {}, "every fourth, the language model alone": {"n_layers": 8, "every": 4, "prefix": "model."},
                 "a classifier of its own, whole heads turn": {"shared": False, "rotary": 1.0, "n_kv_heads": 4, "conv": 2},
                 # T245: more value heads than key heads, which llama.cpp tiles. A value head of whole groups of 32, so
                 # that the columns of the output's matrix move as whole Q8_0 blocks and the int8 is the same too
                 "two value heads to a key head": {"key_heads": 4, "value_heads": 8, "key_dim": 8, "value_dim": 32, "n_layers": 4},
                 "three value heads to a key head (the 27B)": {"value_heads": 6, "value_dim": 32, "key_dim": 16},
                 "three to one, every fourth": {"value_heads": 6, "value_dim": 32, "n_layers": 8, "every": 4, "conv": 3, "prefix": "model."},
                 # T245's review: the heads of the real models, the rest small. The 4B and the 9B have 16 key heads of 128 and 32
                 # value heads of 128 (two to one), the 27B 48 (three to one): offsets of 4096 rows, heads of four Q8_0 blocks, a
                 # convolution of 8192 and 10240 channels. (The two sizes of a head that differ in the other shapes are the same
                 # here, as in every real model: 128 and 128.)
                 "the 4B's heads, two to one (16 of 128 to 32)": {"key_heads": 16, "value_heads": 32, "key_dim": 128, "value_dim": 128, "n_layers": 4},
                 "the 27B's heads, three to one (16 of 128 to 48)": {"key_heads": 16, "value_heads": 48, "key_dim": 128, "value_dim": 128, "n_layers": 4}}

TILED_SHAPES = [name for name in QWEN35_SHAPES if "to a key head" in name or "to one" in name]

