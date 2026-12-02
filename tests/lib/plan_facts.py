# plan_facts.py (T375.2)
# Small made-up models whose architecture is a record of facts (engine/layout.py's LAYOUTS), each as what an engine
# outside Python is handed (the checkpoint and the plan: engine/plan.py's forward_plan(), as Llama(backend=) makes it)
# and what the reference in NumPy answers for a few tokens. tests/contracts/plan-facts-check.ts runs forward.ts on them.
#   python tests/lib/plan_facts.py <the root of a tree> <a folder to write into>     -> the cases, as JSON; the files in the folder
# Beside the five architectures there are, three whose facts are no architecture's pair: every one of the table has
# LayerNorms with GPT-2's FFN or RMSNorms with a gated one, so that an engine that read one fact for the other, or
# the name, would answer right for all five. Their names are none an engine outside Python has heard of.
# T261: and a Gemma 3 (a GELU in the gate of its FFN, norms behind the attention and the FFN, local layers), with three
# that have one of its three each and are Llamas otherwise: only a Gemma has any of them, and it has them all.
# T331.2: and a Gemma 4 (heads of another size in its full-attention layers, turned in part by the whole head's angles,
# an FFN twice as wide in some layers, the heads of v normalized, a number every layer ends with, the logits capped),
# with three Llamas that have one of its facts each: the norm of v, the number of every layer, the cap of the logits.
# T283: and a BitNet b1.58 (the square of a ReLU in the gate, a norm in front of wo and one in front of w2), with two
# Llamas that have one of those each.
import json
import sys
from pathlib import Path

import numpy as np
from engine_plans import External, Handed

TOKENS = [5, 17, 3, 250, 9, 9, 41, 2, 300, 77]
# (a linear-attention layer's numbers: such that a frame sized by its key heads in place of its value heads is a line
# of the cache shorter, and the next token's frame begins inside it)
LINEAR = {"every": 2, "key_heads": 3, "value_heads": 9, "key_dim": 16, "value_dim": 16, "conv": 4}
# (dim, hidden, layers, heads, kv heads, vocab, context): a negative vocabulary is a classifier of its own
GROUPED, FILLED = [64, 128, 4, 4, 2, 320, 48], [64, 128, 3, 4, 4, -320, 48]


def cases(L):
    from engine.layout import RELU2, gpt2
    layouts = L.LAYOUTS
    # RMSNorms with GPT-2's FFN (the file's biases of the norms are read by nobody), and LayerNorms with a gated FFN:
    # a GPT-2's rows and a third matrix. Both with GPT-NeoX's parallel residual, by which the FFN's norm, of either
    # kind, reads the layer's input
    layouts["rms and gelu"] = layouts["gpt2"]._replace(layer_norm=False)
    gated = lambda d: [*gpt2(d), d.stack("w3", L.MATRIX, L.EVERY, d.hidden_dim, d.dim)]
    layouts["layer norms and a gate"] = layouts["neox"]._replace(rows=gated, gated_ffn=True)
    # and a Llama that RoPE turns no layer of, which is no GPT-2 in anything else
    # (T237, a rotated basis: signs for every width the model's matrices read, every seventh of them minus)
    def rotated(header, form):
        q_dim = header[3] * (form.get("head_dim") or header[0] // header[3])
        widths = L.rotated_widths(header[0], q_dim, header[1], L.linear_form(form.get("linear")))
        return {**form, "rotated": {"block": 8, "signs": {str(width): L.sign_bits(np.where(np.arange(width) % 7 == 3, -1.0, 1.0)) for width in widths}}}
    qwen35 = {"arch": "qwen35", "head_dim": 16, "linear": LINEAR}
    # T261: a Llama with a GELU in its gate, one with local layers (a window of 3 of the 10 tokens, another base), and
    # one with the two norms behind, each of the three by itself
    layouts["a gelu in the gate"] = layouts["llama"]._replace(activation=L.GELU)
    layouts["local layers"] = layouts["llama"]._replace(local=True)
    behind = lambda d: [*layouts["llama"].rows(d), d.stack("rms_att_post_weight", L.VECTOR, L.EVERY, d.dim),
                        d.stack("rms_ffn_post_weight", L.VECTOR, L.EVERY, d.dim)]
    layouts["norms behind"] = layouts["llama"]._replace(rows=behind)
    # T331.2: a Llama whose heads of v are normalized, and one whose layers end by a number of their own
    layouts["a norm of v"] = layouts["llama"]._replace(value_norm=True)
    scaled = lambda d: [*layouts["llama"].rows(d), d.stack("layer_scale", L.VECTOR, L.EVERY, 1)]
    layouts["a number of every layer"] = layouts["llama"]._replace(rows=scaled)
    local = {"layers": [0, 1, 3], "window": 3, "rope_theta": 100.0}
    # T341: a Spark-X2.5's two kinds of layers, as a Llama's: local ones that turn their whole heads by a base of their
    # own, the others a part of each head by the angles of that part (GPT-NeoX's, a Qwen3.5's)
    layouts["local layers, turned in part"] = layouts["llama"]._replace(local=True, rope=L.PARTLY)
    # T342: and a Llama with the exact GELU in its gate, which no other has, and one with a gate of each head's output
    layouts["the exact gelu"] = layouts["llama"]._replace(activation=L.GELU_ERF)
    gated = lambda d: L.after(layouts["llama"].rows(d), "wo", d.stack("head_gate", L.MATRIX, L.ATTENDING, d.n_heads, d.dim))
    layouts["a gate of every head"] = layouts["llama"]._replace(rows=gated)
    # T283: and a Llama with the square of a ReLU in its gate, and one with a norm in front of wo and one in front of
    # w2, a BitNet's facts each by itself
    layouts["the square of a relu"] = layouts["llama"]._replace(activation=RELU2)
    subs = lambda d: L.after(L.after(layouts["llama"].rows(d), "wo", d.stack("rms_att_sub_weight", L.VECTOR, L.ATTENDING, d.q_dim)),
                             "w3", d.stack("rms_ffn_sub_weight", L.VECTOR, L.EVERY, d.hidden_dim))
    layouts["norms in front of wo and w2"] = layouts["llama"]._replace(rows=subs)
    return [
        ("llama", GROUPED, {}, {}),
        ("llama, RoPE leaving two layers alone", GROUPED, {}, {"unturned": (1, 3)}),
        ("qwen2 and qwen3", GROUPED, {"bias": True, "qk_norm": True, "head_dim": 32}, {"rms_norm_eps": 1e-6}),
        ("gpt2", FILLED, {"arch": "gpt2"}, {}),
        ("neox", FILLED, {"arch": "neox"}, {"rotary": 4, "parallel_residual": True}),
        ("qwen35", GROUPED, qwen35, {"rotary": 4}),
        ("lfm2", GROUPED, {"arch": "lfm2", "qk_norm": True, "convolution": {"layers": "ccac", "taps": 3}}, {}),
        ("llama, in a rotated basis", GROUPED, rotated(GROUPED, {"head_dim": 32}), {}),
        ("qwen35, in a rotated basis", GROUPED, rotated(GROUPED, qwen35), {"rotary": 4}),
        ("rms and gelu", FILLED, {"arch": "rms and gelu"}, {"parallel_residual": True}),
        ("layer norms and a gate", FILLED, {"arch": "layer norms and a gate"}, {"rotary": 4, "parallel_residual": True}),
        ("llama, RoPE leaving every layer alone", GROUPED, {}, {"unturned": (0, 1, 2, 3)}),
        ("gemma3", [64, 128, 6, 4, 1, 320, 48], {"arch": "gemma3", "head_dim": 32},
         {"local": {"layers": [0, 1, 2, 4, 5], "window": 4, "rope_theta": 100.0}, "rms_norm_eps": 1e-6}),
        ("gemma3, a classifier of its own and no local layer", [64, 128, 3, 4, 2, -320, 48], {"arch": "gemma3"}, {}),
        ("a gelu in the gate", GROUPED, {"arch": "a gelu in the gate"}, {}),
        ("local layers", GROUPED, {"arch": "local layers"}, {"local": local}),
        ("local layers, turned in part", GROUPED, {"arch": "local layers, turned in part", "head_dim": 32},
         {"local": local, "rotary": 8, "rope_theta": 5000.0}),
        # T342: a Spark-X2.5 (three local layers of four, heads of 32 of which RoPE turns 8 in the other, a gate of
        # every head's output, the exact GELU), one whose heads do not fill the width and whose classifier is its own,
        # and the Llamas of one of its facts each
        ("spark", [64, 128, 4, 4, 2, 320, 48], {"arch": "spark", "head_dim": 16},
         {"local": {"layers": [0, 1, 2], "window": 3, "rope_theta": 100.0}, "rotary": 4, "rope_theta": 5000.0, "rms_norm_eps": 1e-6}),
        ("spark, heads wider than the stream and a classifier of its own", [64, 128, 4, 4, 1, -320, 48], {"arch": "spark", "head_dim": 32},
         {"local": {"layers": [1, 2], "window": 4, "rope_theta": 100.0}, "rotary": 8, "rope_theta": 5000.0}),
        ("the exact gelu", GROUPED, {"arch": "the exact gelu"}, {}),
        # T649.2: a PLaMo 3 (a Gemma 3's layers but a SiLU in the gate, and yarn in the layers that attend all)
        ("plamo3", [64, 128, 4, 4, 1, -320, 48], {"arch": "plamo3", "head_dim": 32},
         {"local": {"layers": [0, 1, 2], "window": 3, "rope_theta": 100.0}, "rms_norm_eps": 1e-6,
          "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32}}),
        ("a gate of every head", GROUPED, {"arch": "a gate of every head", "head_dim": 32}, {}),
        ("norms behind", GROUPED, {"arch": "norms behind"}, {}),
        # T331.2: two layers of heads of 32 (the full-attention ones, of which RoPE turns 8 values by the angles of 32),
        # and an FFN twice as wide in the last three
        ("gemma4", [64, 128, 6, 4, 1, 320, 48], {"arch": "gemma4", "head_dim": 16, "wide": {"layers": [2, 5], "head_dim": 32},
                                                "double": [3, 4, 5]},
         {"local": {"layers": [0, 1, 3, 4], "window": 4, "rope_theta": 100.0}, "rotary": 8, "softcap": 30.0, "rms_norm_eps": 1e-6}),
        ("gemma4, a classifier of its own, a key for every head", [64, 128, 4, 4, 4, -320, 48],
         {"arch": "gemma4", "head_dim": 16, "wide": {"layers": [1, 3], "head_dim": 32}},
         {"local": {"layers": [0, 2], "window": 3, "rope_theta": 100.0}, "rotary": 8, "softcap": 5.0}),
        # (a window as long as the context: no ring, so that the blocks of the cache are of two widths, one after the other)
        ("gemma4, the cache's blocks of two widths", [64, 128, 4, 4, 1, 320, 48],
         {"arch": "gemma4", "head_dim": 16, "wide": {"layers": [1, 3], "head_dim": 32}},
         {"local": {"layers": [0, 2], "window": 30, "rope_theta": 100.0}, "rotary": 8, "softcap": 30.0}),
        # T330.2: its last two layers read the keys and values of the last of their width before them (and the first of
        # them has an FFN twice as wide)
        ("gemma4, keys and values shared", [64, 128, 6, 4, 1, 320, 48],
         {"arch": "gemma4", "head_dim": 16, "wide": {"layers": [2, 5], "head_dim": 32}, "double": [4, 5],
          "kv_shared": {"layers": [4, 5], "from": [3, 2]}},
         {"local": {"layers": [0, 1, 3, 4], "window": 4, "rope_theta": 100.0}, "rotary": 8, "softcap": 30.0}),
        # (and one in the middle, which no published model has: then a layer's place in the stacks of k and v is not its
        # place in those of q)
        ("gemma4, a layer in the middle reading another's keys and values", [64, 128, 6, 4, 1, 320, 48],
         {"arch": "gemma4", "head_dim": 16, "wide": {"layers": [2, 5], "head_dim": 32}, "kv_shared": {"layers": [1], "from": [0]}},
         {"local": {"layers": [0, 1, 3, 4], "window": 4, "rope_theta": 100.0}, "rotary": 8, "softcap": 30.0}),
        # T329.2: and an embedding of every layer (of 32 values: the int8 kernels' groups)
        ("gemma4, an embedding of every layer", [64, 128, 6, 4, 1, 320, 48],
         {"arch": "gemma4", "head_dim": 16, "wide": {"layers": [2, 5], "head_dim": 32}, "double": [4, 5],
          "kv_shared": {"layers": [4, 5], "from": [3, 2]}, "per_layer": 32},
         {"local": {"layers": [0, 1, 3, 4], "window": 4, "rope_theta": 100.0}, "rotary": 8, "softcap": 30.0}),
        ("a norm of v", GROUPED, {"arch": "a norm of v"}, {}),
        ("a number of every layer", GROUPED, {"arch": "a number of every layer"}, {}),
        ("llama, its logits capped", GROUPED, {}, {"softcap": 2.0}),
        # T612: a Gemma 2 (a Gemma 3 without the norms of the heads, one local layer of two, its scores and its logits
        # capped), and a Llama whose scores alone are capped (small caps, well into the tanh)
        ("gemma2", [64, 128, 4, 4, 2, 320, 48], {"arch": "gemma2", "head_dim": 32},
         {"local": {"layers": [0, 2], "window": 3, "rope_theta": 100.0}, "softcap": 3.0, "score_softcap": 2.0,
          "rms_norm_eps": 1e-6}),
        ("llama, its scores capped", GROUPED, {}, {"score_softcap": 1.5}),
        # T283: a BitNet b1.58 (heads twice as wide as the stream, so that the norm in front of wo is of another width),
        # and the Llamas of one of its facts each
        ("bitnet", [64, 128, 4, 4, 2, 320, 48], {"arch": "bitnet", "head_dim": 32}, {"rope_theta": 500000.0}),
        ("the square of a relu", GROUPED, {"arch": "the square of a relu"}, {}),
        ("norms in front of wo and w2", GROUPED, {"arch": "norms in front of wo and w2", "head_dim": 32}, {}),
    ]


if __name__ == "__main__":
    tests_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(tests_dir))
    if str(Path(__file__).resolve().parents[1]) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tree import python_folder
    sys.path.insert(0, str(tests_dir / "make"))
    sys.path.insert(0, python_folder(sys.argv[1]))
    import llm as L
    import made_up

    folder, said = sys.argv[2], []
    tokenizer = made_up.pack_tokenizer(made_up.tiny_vocab(320))
    for index, (name, header, form, options) in enumerate(cases(L)):
        checkpoint = made_up.checkpoint(header, form, "float32", tensor=made_up.uniform(6 + index))
        external = External(len(checkpoint), lambda offset, length, cp=checkpoint: cp[offset:offset + length])
        try:
            L.Llama(None, b"", dtype="float32", backend=external, **form, **options)
        except Handed:
            pass
        plan = dict(external.plan)
        derived = {}
        for table, value in plan["derived"].items():
            derived[table] = f"{index}.{table}"
            Path(folder, derived[table]).write_bytes(bytes(value))
        plan["derived"] = derived
        model = L.Llama(checkpoint, tokenizer, dtype="float32", **form, **options)
        logits = np.stack([model.forward(token, pos) for pos, token in enumerate(TOKENS)]).astype(np.float32)
        Path(folder, f"{index}.bin").write_bytes(checkpoint)
        Path(folder, f"{index}.logits").write_bytes(logits.tobytes())
        said.append({"name": name, "plan": plan, "tokens": TOKENS, "checkpoint": f"{index}.bin", "logits": f"{index}.logits",
                     "facts": {"layer_norm": model.layer_norm, "gated_ffn": model.gated_ffn,
                               "activation": L.layout_of(form.get("arch", "llama")).activation,
                               "local": list(model.local["layers"]) if model.local else [], "window": model.local["window"] if model.local else 0}})
    print(json.dumps(said))
