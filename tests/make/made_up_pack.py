# tests/make/made_up_pack.py (T775): checkpoint/tokenizer packing helpers split from made_up.py.
# Made-up models for the tests and their tools, in one place (T357.2). Nothing here reads pytest or conftest.py, so that a
# tool (tests/make_*.py, tests/lib/plan_facts.py) and a Pyodide (tests/gpu/gpu-check.ts, tests/runtime/forward-check.ts) import it as
# it is: whoever imports it has put the engine's Python on sys.path first (tests/tree.py's python_folder()).
#
# The file of the engine: one maker, checkpoint(), which lays a model out by the engine's own rows (engine/layout.py)
# and stores each as the engine's registry of dtypes does (engine/dtypes.py): no order and no shape of a tensor is
# written down here, and what a made-up model's values are is a function of the row (named(), uniform(), drawn()).
#
# What Hugging Face would publish, family by family: the tensors by transformers' names and shapes and the config.json,
# written out by hand. These are the converter's input and the tests' own word of what a published model is: they do
# not read the converter's table of sources (convert/families/), or a mistake there would be in the input too.
import json
import struct
from pathlib import Path

# ------------------------------------------------------------------------------------------- a Llama
from made_up import checkpoint, named, safetensors_file


def header_of(config):
    """The 7 ints of synthetic_weights()'s configuration (a negative vocabulary: a classifier of its own)."""
    return (config["dim"], config["hidden_dim"], config["n_layers"], config["n_heads"], config["n_kv_heads"],
            config["vocab_size"] if config["shared"] else -config["vocab_size"], config["seq_len"])


def settings_of(header):
    """synthetic_weights()'s configuration of a Llama with this header, whose heads fill dim."""
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header
    head_size = dim // n_heads
    return {"dim": dim, "hidden_dim": hidden_dim, "n_layers": n_layers, "n_heads": n_heads, "n_kv_heads": n_kv_heads,
                "vocab_size": abs(vocab_size), "seq_len": seq_len, "head_size": head_size, "q_dim": n_heads * head_size,
                "kv_dim": n_kv_heads * head_size, "shared": vocab_size > 0}


def pack_checkpoint(config, weights):
    """The float32 checkpoint of synthetic_weights()'s weights: llama2.c's file."""
    return checkpoint(header_of(config), {"head_dim": config["head_size"]}, "float32", tensor=named(weights))


# ------------------------------------------------------------------------------------------- tokenizers
def numbered(count):
    """A tokenizer.bin of count pieces <0>, <1>, ...: for a model nobody reads the text of."""
    return pack_tokenizer([(0.0, f"<{i}>".encode()) for i in range(count)])


def unigram(count):
    """A tokenizer.json of count pieces w0, w1, ..., the same."""
    return json.dumps({"added_tokens": [], "model": {"type": "Unigram", "unk_id": 0,
                       "vocab": [[f"w{i}", -float(i)] for i in range(count)]}}).encode()


def pack_tokenizer(pieces):
    """llama2.c's tokenizer.bin: max piece length, then (score, length, bytes) per piece."""
    out = [struct.pack("<i", max(len(text) for _, text in pieces))]
    out += [struct.pack("<fi", score, len(text)) + text for score, text in pieces]
    return b"".join(out)


def tiny_vocab(vocab_size=320):
    """A vocabulary of that many pieces: <unk>, byte fallbacks, then words and characters.

    Byte and control pieces get the unmatchable score convert_hf.py writes, so they never match text directly.
    """
    pieces = [(-1e9, b"<unk>"), (-1e9, b"<s>"), (-1e9, b"</s>")]
    pieces += [(-1e9, b"<0x%02X>" % byte) for byte in range(256)]
    words = [" ", " the", " cat", " s", "a", "t", "o", "n", "e", "h", "c", " a", " o",
             "流", "行", "、", " 流行り", "Ａ", "!", "?", " \n", "\n", " hello", " world",
             " he", "l", "w", "r", "d", " t", "i", "g", "猫", " 猫", "り"]
    for i, word in enumerate(words):
        pieces.append((-float(i) * 0.5, word.encode("utf-8")))
    assert len(pieces) <= vocab_size, "the vocabulary does not fit"
    while len(pieces) < vocab_size:  # padding rows, never matchable
        pieces.append((-1e9, b"<pad%d>" % len(pieces)))
    return pieces[:vocab_size]


# ------------------------------------------------------------------------------------------- a model as files
def files(out, tensors, config, dtype, seq_len, vocab, metadata=None):
    """<out>.bin, <out>.tokenizer.bin and <out>.json (as tests/eval/perplexity_prepare.py writes them) of the model Hugging
    Face would publish as these tensors and this config.json, converted the way the page converts them
    (llama2_convert.Conversion), for the checks of forward.js that take a model by its files. vocab: the pieces of its
    vocabulary. metadata: more of the safetensors header's __metadata__ (T237: a rotated basis)."""
    import llama2_convert  # (here and not above: everything else of this file needs the engine alone)
    file = safetensors_file(tensors, metadata=metadata)
    size = struct.unpack("<Q", file[:8])[0]
    conversion = llama2_convert.Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(config), unigram(vocab),
                                           "tokenizer.json", dtype=dtype, max_seq_len=seq_len, start=8 + size)
    conversion.feed(file[8 + size:])
    conversion.finish()
    Path(f"{out}.bin").write_bytes(bytes(conversion.checkpoint))
    Path(f"{out}.tokenizer.bin").write_bytes(conversion.tokenizer)
    Path(f"{out}.json").write_text(json.dumps(conversion.options))
    print(f"{out}.bin: {len(conversion.checkpoint)} bytes ({dtype}), {json.dumps(conversion.options)}")
