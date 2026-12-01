// Core engine, streaming, and sampling smoke checks split from tests/smoke.ts (T741).
export const CORE_SMOKE_PY = `
import sys
import llm, engine.model

def read(name):
    with open(name, "rb") as f:
        return f.read()

# a float32 model with grouped-query attention and llama2.c's tokenizer: greedy text is deterministic
stories = llm.Llama(read("stories260K.bin"), read("tok512.bin"))
text = "".join(stories.generate("Once upon a time", steps=40))
expected = "Once upon a time, there was a little girl named Lily. She loved to play outside in the park."
assert text.startswith(expected), f"stories260K wrote: {text!r}"

# the default model: converted from Hugging Face, quantized to int8, unigram tokenizer, sampled
tiny = llm.Llama(read("tiny-lm.bin"), read("tiny-lm.tokenizer.bin"), dtype="int8",
                          tokenizer_kind="unigram", stop_tokens=(1, 2))
assert tiny.tokenizer.encode("ＡＢＣ") == tiny.tokenizer.encode("ABC"), "NFKC normalization is off (the map of its sentencepiece model, in tokenizer.bin: T216)"
japanese = "".join(tiny.generate("これからの流行りは", steps=12, temperature=0.7, repetition_penalty=1.3, seed=1))
assert japanese.startswith("これからの流行りは") and len(japanese) > len("これからの流行りは"), f"tiny-lm wrote: {japanese!r}"
assert japanese == "".join(tiny.generate("これからの流行りは", steps=12, temperature=0.7, repetition_penalty=1.3, seed=1)), "a seed must reproduce"

# the SIMD kernels: float32 must write exactly what NumPy writes, int8 computes on the int8 weights
story = "Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine."
numpy15 = llm.Llama(read("stories15M.f32"), read("tokenizer.bin"))
simd15 = kernel_llama(read("stories15M.f32"), read("tokenizer.bin"))
assert simd15.backend.startswith("SIMD"), f"the kernels did not load: {simd15.backend}"
reference = "".join(numpy15.generate("Once upon a time", steps=60))
assert reference.startswith(story), f"stories15M wrote: {reference!r}"
assert "".join(simd15.generate("Once upon a time", steps=60)) == reference, "the kernels and NumPy disagree"
# T520: a thought's budget on the page's forward pass, in Pyodide: the closing mark is written in place of draws once the
# thought (the format opened it) is 5 tokens long, and the page's engine writes what NumPy writes. stories260K has no
# marks of a thought: two words of its vocabulary (one piece each) stand for them
from engine import generation as thought_generation
thought_marks = thought_generation.THOUGHT_MARKS
thought_generation.THOUGHT_MARKS = ((" Lily", " friend"),)
thought_runs = []
for thinker in (stories, kernel_llama(read("stories260K.bin"), read("tok512.bin"))):
    thought_runs.append(("".join(thinker.generate("Once upon a time, there was a little girl named Lily", steps=80, echo=False, thinking=5)),
                         thinker.stats["thought"], thinker.stats["thought_cut"]))
thought_generation.THOUGHT_MARKS = thought_marks
assert thought_runs[0] == thought_runs[1] and thought_runs[0][0].startswith(". She loved to friend") and thought_runs[0][1:] == (5, True), f"the budget of a thought: {thought_runs}"
assert "".join(stories.generate("Once upon a time", steps=40)) == text and stories.stats["thought"] is None, "a run without the marks is not the same"
fast = kernel_llama(read("tiny-lm.bin"), read("tiny-lm.tokenizer.bin"), dtype="int8",
                          tokenizer_kind="unigram", stop_tokens=(1, 2))
assert "int8" in fast.backend and len("".join(fast.generate("これからの流行りは", steps=12, temperature=0.7, seed=1))) > 3
# GPT-2 on the kernels (T65): LayerNorm, GELU and the learned positions must write what NumPy writes
import numpy as np
import llama2_convert
# T129's review: NumPy's integers are 32 bits in Pyodide (wasm32): np.prod((64, 27648, 5120)) wrapped to 469762048, so the
# converter sized a Qwen2.5 32B as 7.87 GB instead of 36.86 GB, the page began a 65 GB download and stopped at 7.8 GB,
# and the refusal of a model past a 64-bit memory (T129 (7)) was never given the size. Sizes and places are Python ints
import math
class Sized:
    def open(self, size, header, dtype, form):
        self.size, self.writes = size, []

    def write(self, offset, array):
        self.writes.append((offset, array.size))
# (where it begins, its shape, whether it is a matrix: True for what int8 quantizes, False for the norm weights, None for the
# RoPE tables) of every tensor a Writer places
tensors_placed = lambda writer: [(place.offset, place.row.shape, {llm.VECTOR: False, llm.TABLE: None}.get(place.row.role, True)) for place in writer.places]
big, big_form = [5120, 27648, 64, 40, 8, -152064, 4096], {"arch": "llama", "bias": True}
for big_dtype, big_bytes in (("int8", 36862578716), ("int6", 28671889436)):
    sized = Sized()
    writer = llama2_convert.Writer(None, big, big_dtype, big_form, sink=sized)
    assert sized.size == big_bytes == llama2_convert.checkpoint_size(big, big_dtype, big_form), \\
        f"a 32B model in {big_dtype} is {sized.size} bytes, not {big_bytes} (NumPy's 32-bit integers?)"
    assert writer.places[-1].offset + writer.places[-1].size == big_bytes, f"its tensors do not end at its size in {big_dtype}"
    # (T233's review: and where the last row of its largest matrix, 9.06e9 values, is written, values and scales: the places the
    # converter's writer computes from the shape, which np.prod put back wrapped and the sizes above did not see)
    largest = max((i for i, (_, _, is_matrix) in enumerate(tensors_placed(writer)) if is_matrix), key=lambda i: math.prod(tensors_placed(writer)[i][1]))
    at, shape, _ = tensors_placed(writer)[largest]
    count, width = math.prod(shape), shape[-1]
    assert count > 2 ** 31, "the 32B has no matrix of more than 2^31 values: this checks nothing"
    sized.writes.clear()
    writer.write(largest, count - width, np.random.default_rng(1).standard_normal(width).astype(np.float32))
    group = 32 if big_dtype == "int6" else llm.group32(width)
    wanted = ([(at + (count - width) * 3 // 4, width * 3 // 4), (at + count * 3 // 4 + 4 * ((count - width) // 32), 4 * (width // 32))] if big_dtype == "int6"
              else [(at + count - width, width), (at + count + 4 * ((count - width) // group), 4 * (width // group))])
    assert sized.writes == wanted, f"the last row of the 32B's largest matrix in {big_dtype} is written at {sized.writes}, not {wanted}"
# T233: Ternary Bonsai 2 27B as the ternary checkpoint the page makes of it, 7.66 GB on a 64-bit memory: its size, where
# its tensors begin, and where the rows of the matrix that lies last in it are written (its values and its scales), all
# past 2^32 and all Python's integers. The header and the form are the real model's (the rotated basis lays out nothing)
import math
class Placed(Sized):
    def open(self, size, header, dtype, form):
        self.size, self.writes = size, []

    def write(self, offset, array):
        self.writes.append((offset, array.size))
bonsai, bonsai_bytes = [5120, 17408, 64, 24, 4, -248320, 4096], 7242233884
bonsai_form = {"arch": "qwen35", "bias": False, "head_dim": 256,
               "linear": {"every": 4, "key_heads": 16, "value_heads": 48, "key_dim": 128, "value_dim": 128, "conv": 4}}
placed = Placed()
writer = llama2_convert.Writer(None, bonsai, "ternary", bonsai_form, sink=placed)
assert placed.size == bonsai_bytes == llama2_convert.checkpoint_size(bonsai, "ternary", bonsai_form), \\
    f"the 27B as ternary is {placed.size} bytes, not {bonsai_bytes}"
ends = [place.offset + place.size for place in writer.places]
assert all(type(offset) is int for offset, _, _ in tensors_placed(writer)), "a tensor's place is no Python integer"
assert [offset for offset, _, _ in tensors_placed(writer)][1:] == ends[:-1] and ends[-1] == bonsai_bytes, "the 27B's tensors do not follow one another to its size"
# two matrices: the one that lies last (the classifier: 1.27e9 values, below 2^31) and the one with the most values (a stack of the
# FFN's matrices of the 64 layers: 5.7e9, past 2^31, which is where NumPy's 32-bit integers in Pyodide wrapped: T233's review put
# np.prod back into the place of a ternary matrix's scales and the classifier alone passed, so this matrix is the check of that line)
matrices = [i for i, (_, _, is_matrix) in enumerate(tensors_placed(writer)) if is_matrix]
last_matrix = max(matrices, key=lambda i: tensors_placed(writer)[i][0])
largest = max(matrices, key=lambda i: (math.prod(tensors_placed(writer)[i][1]), tensors_placed(writer)[i][0]))  # (of two the same size, the later)
assert math.prod(tensors_placed(writer)[largest][1]) > 2 ** 31, "the 27B has no matrix of more than 2^31 values: this checks nothing"
for which, index in (("last", last_matrix), ("largest", largest)):
    at, shape, _ = tensors_placed(writer)[index]
    count, width = math.prod(shape), shape[-1]
    assert at > 2 ** 32 or which == "largest", f"the 27B's last matrix begins at {at}: not past 2^32, so this checks nothing"
    row = np.tile(np.array([0.5, 0.0, -0.5, 0.5], dtype=np.float32), width // 4)
    placed.writes.clear()
    writer.write(index, count - width, row)  # (T533: the scales float16s, 2 bytes a group)
    assert placed.writes == [(at + (count - width) // 4, width // 4), (at + count // 4 + 2 * ((count - width) // 128), 2 * (width // 128))], \\
        f"the last row of the 27B's {which} matrix is written at {placed.writes}"
    assert placed.writes[1][0] + placed.writes[1][1] == ends[index], f"the scales of its {which} matrix do not end where the matrix ends"
    assert placed.writes[1][0] > 2 ** 32, f"the scales of its {which} matrix are written at {placed.writes[1][0]}: not past 2^32"
# T363.2: Underdog Saluki 27B as the page will hold it, its matrices in the blocks of its GGUF, a type to a layer (the
# form's "kinds"; tests/runtime/saluki_form.py has the real file's counts): 7.96 GB whose stacks are laid out a layer at a time.
# The size the note counted, every place a Python integer, the layers of the stacks one after the other past 2^32, and
# the last layer of a stack of more than 2^31 values where plain arithmetic puts it.
import saluki_form
saluki_rows = llm.tensor_rows(saluki_form.HEADER, saluki_form.FORM)
saluki_places = llm.placed(saluki_rows, "int8")
saluki_bytes = llm.file_size(saluki_rows, "int8")
assert saluki_bytes == saluki_form.BYTES + llm.CODEBOOKS == 7956712492 == llama2_convert.checkpoint_size(saluki_form.HEADER, "int8", saluki_form.FORM), \\
    f"Saluki 27B in its blocks is {saluki_bytes} bytes (NumPy's 32-bit integers?)"
assert llm.checkpoint_dtype(saluki_form.HEADER, saluki_bytes, saluki_form.FORM) == "int8"
saluki_at = 28
for place in saluki_places:
    for part in place.parts:
        assert type(part.offset) is int and type(part.size) is int and part.offset == saluki_at, f"{place.row.name} is at {part.offset}, not {saluki_at}"
        saluki_at += part.size
assert saluki_at == saluki_bytes and saluki_places[-1].row.name == "codebooks"
saluki_w3 = next(place for place in saluki_places if place.row.name == "w3")
assert math.prod(saluki_w3.row.shape) > 2 ** 31 and len(saluki_w3.layers) == 64 and saluki_w3.offset > 2 ** 32, "this checks nothing"
saluki_sizes = {"Q2_K": 84, "Q4_K": 144, "IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ3_XXS": 98, "IQ3_S": 110, "IQ1_S": 50, "IQ1_M": 56, "IQ4_XS": 136}
saluki_blocks = 17408 * 5120 // 256
assert [layer.size for layer in saluki_w3.layers] == [saluki_blocks * saluki_sizes[kind] for kind in saluki_form.KINDS["w3"]]
assert saluki_w3.layers[-1].offset == saluki_w3.offset + sum(saluki_blocks * saluki_sizes[kind] for kind in saluki_form.KINDS["w3"][:-1])
assert saluki_w3.size == sum(saluki_blocks * saluki_sizes[kind] for kind in saluki_form.KINDS["w3"])
# (a stack that is one type throughout is sized from all its values at once, 5.7e9 of them)
saluki_one = llm.placed([row._replace(kind="IQ3_S") for row in saluki_rows if row.name == "w3"], "int8")[0]
assert saluki_one.size == 64 * saluki_blocks * 110 > 2 ** 31 and saluki_one.scales == 28 + saluki_one.size and not saluki_one.layers
# T363.3: and the conversion that keeps the blocks, over the header the converter makes of the real file's head
# (saluki_form.header(), its classifier first in the file) and no weights: the form it writes is the one sized above,
# the checkpoint the same bytes, and the file's first bytes, which end inside a block, go where the classifier is, past
# 2^32 (a place NumPy's 32-bit integers would wrap)
saluki_sink = Placed()
saluki_stream = llama2_convert.Kept(saluki_form.header(), 0, saluki_form.CONFIG, "int8", 4096, sink=saluki_sink)
assert saluki_stream.form["kinds"] == saluki_form.KINDS and saluki_stream.form["tiled"] is True, "the conversion keeps other rows than Saluki's matrices"
assert saluki_sink.size == saluki_bytes == saluki_stream.size("int8"), f"Saluki 27B with its blocks kept is {saluki_sink.size} bytes"
assert saluki_sink.writes == [(0, 28), (saluki_bytes - llm.CODEBOOKS, llm.CODEBOOKS)], f"its header and its codebooks are written at {saluki_sink.writes}"
saluki_classifier = saluki_bytes - llm.CODEBOOKS - 248320 * (5120 // 256) * 110
assert saluki_classifier > 2 ** 32, "this checks nothing"
saluki_sink.writes.clear()
saluki_done = saluki_stream.done
saluki_fed = [saluki_stream.feed(bytes(300))[0] - saluki_done, saluki_stream.feed(bytes(100))[0] - saluki_done]
assert saluki_sink.writes == [(saluki_classifier, 300), (saluki_classifier + 300, 100)] and saluki_fed == [512, 768], \
    f"the first bytes of Saluki's classifier are written at {saluki_sink.writes} (values done: {saluki_fed})"
assert all(type(value) is int for value in (saluki_stream.done, saluki_stream.total, *saluki_sink.writes[0])), "a place or a count is no Python integer"
# (the rows llama.cpp or the plan move: q with its gate and k of the 16 layers that attend, q k v and z of the 48 others)
assert sum(orders is not None for orders in saluki_stream.stay.values()) == 2 * 16 + 2 * 48 and len(saluki_stream.stay) == 402
# (and the engine reads a block with the converter's reader, which it asks for when it meets one)
import superblock_cases
for name, kind in llm.BLOCKS.items():
    raw = superblock_cases.blocks(name, kind.block, 8)
    with np.errstate(invalid="ignore"):
        assert superblock_cases.digest(kind.floats(np.frombuffer(raw, dtype=np.uint8), None, 256)) == superblock_cases.digest(llama2_convert.SOURCES[name].read(raw))
dim, hidden, layers, heads, vocab, positions = 32, 64, 2, 4, 320, 16
rng = np.random.default_rng(3)
normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
tensors = {"transformer.wte.weight": normal(vocab, dim), "transformer.wpe.weight": normal(positions, dim),
           "transformer.ln_f.weight": (1.0 + normal(dim) * 0.1).astype(np.float32), "transformer.ln_f.bias": normal(dim)}
for layer in range(layers):
    prefix = f"transformer.h.{layer}."
    for norm in ("ln_1", "ln_2"):
        tensors[prefix + norm + ".weight"] = (1.0 + normal(dim) * 0.1).astype(np.float32)
        tensors[prefix + norm + ".bias"] = normal(dim)
    tensors[prefix + "attn.c_attn.weight"], tensors[prefix + "attn.c_attn.bias"] = normal(dim, 3 * dim), normal(3 * dim)
    tensors[prefix + "attn.c_proj.weight"], tensors[prefix + "attn.c_proj.bias"] = normal(dim, dim), normal(dim)
    tensors[prefix + "mlp.c_fc.weight"], tensors[prefix + "mlp.c_fc.bias"] = normal(dim, hidden), normal(hidden)
    tensors[prefix + "mlp.c_proj.weight"], tensors[prefix + "mlp.c_proj.bias"] = normal(hidden, dim), normal(dim)
gpt2_config = dict(model_type="gpt2", n_embd=dim, n_head=heads, n_layer=layers, n_inner=hidden,
                   n_positions=positions, vocab_size=vocab, activation_function="gelu_new")
source = llama2_convert.Arrays(tensors)
normalized = llama2_convert.normalize(gpt2_config)
header = llama2_convert.checkpoint_header(normalized, source, positions)
gpt2_file = bytearray(llama2_convert.checkpoint_size(header, "float32", {"arch": "gpt2"}))
llama2_convert.convert_weights(source, gpt2_config, "float32", positions, gpt2_file)
gpt2_vocabulary = llama2_convert.tokenizer_bin([("<unk>", 0.0, False)] + [(f"w{i}", -float(i), True) for i in range(vocab - 1)], vocab)
plain = llm.Llama(bytes(gpt2_file), gpt2_vocabulary, arch="gpt2")
quick = kernel_llama(bytes(gpt2_file), gpt2_vocabulary, arch="gpt2")
assert quick.backend.startswith("SIMD"), f"the kernels did not load for GPT-2: {quick.backend}"
for pos, token in enumerate([1, 5, 9, 13]):
    wanted, got = plain.forward(token, pos), quick.forward(token, pos)
    assert np.allclose(wanted, got, rtol=1e-4, atol=1e-4), f"GPT-2 kernels differ at {pos}: {np.abs(wanted - got).max()}"

# GPT-NeoX on the kernels (T72): part of every head rotates, and both branches may read the same x
neox_tensors = {"gpt_neox.embed_in.weight": normal(vocab, dim), "embed_out.weight": normal(vocab, dim),
                "gpt_neox.final_layer_norm.weight": (1.0 + normal(dim) * 0.1).astype(np.float32),
                "gpt_neox.final_layer_norm.bias": normal(dim)}
for layer in range(layers):
    prefix = f"gpt_neox.layers.{layer}."
    for norm in ("input_layernorm", "post_attention_layernorm"):
        neox_tensors[prefix + norm + ".weight"] = (1.0 + normal(dim) * 0.1).astype(np.float32)
        neox_tensors[prefix + norm + ".bias"] = normal(dim)
    neox_tensors[prefix + "attention.query_key_value.weight"] = normal(3 * dim, dim)
    neox_tensors[prefix + "attention.query_key_value.bias"] = normal(3 * dim)
    neox_tensors[prefix + "attention.dense.weight"], neox_tensors[prefix + "attention.dense.bias"] = normal(dim, dim), normal(dim)
    neox_tensors[prefix + "mlp.dense_h_to_4h.weight"], neox_tensors[prefix + "mlp.dense_h_to_4h.bias"] = normal(hidden, dim), normal(hidden)
    neox_tensors[prefix + "mlp.dense_4h_to_h.weight"], neox_tensors[prefix + "mlp.dense_4h_to_h.bias"] = normal(dim, hidden), normal(dim)
for rotary_pct, parallel in ((0.25, True), (1.0, False)):
    neox_config = dict(model_type="gpt_neox", hidden_size=dim, num_attention_heads=heads, num_hidden_layers=layers,
                       intermediate_size=hidden, max_position_embeddings=positions, vocab_size=vocab,
                       rotary_pct=rotary_pct, rotary_emb_base=10000.0, use_parallel_residual=parallel,
                       hidden_act="gelu", tie_word_embeddings=False)
    source = llama2_convert.Arrays(neox_tensors)
    header = llama2_convert.checkpoint_header(llama2_convert.normalize(neox_config), source, positions)
    neox_file = bytearray(llama2_convert.checkpoint_size(header, "float32", {"arch": "neox"}))
    llama2_convert.convert_weights(source, neox_config, "float32", positions, neox_file)
    rotary = llama2_convert.rotary_dim(llama2_convert.normalize(neox_config))
    options = dict(arch="neox", rotary=rotary, parallel_residual=parallel)
    plain = llm.Llama(bytes(neox_file), gpt2_vocabulary, **options)
    quick = kernel_llama(bytes(neox_file), gpt2_vocabulary, **options)
    assert quick.backend.startswith("SIMD"), f"the kernels did not load for GPT-NeoX: {quick.backend}"
    for pos, token in enumerate([1, 5, 9, 13]):
        wanted, got = plain.forward(token, pos), quick.forward(token, pos)
        assert np.allclose(wanted, got, rtol=1e-4, atol=1e-4), \
            f"GPT-NeoX kernels differ (rotary_pct {rotary_pct}, parallel {parallel}) at {pos}: {np.abs(wanted - got).max()}"

# Qwen3 on the kernels (T124): the norms of every head of q and k must write what NumPy writes, in float32; int8
# computes on its own numbers (the activations are quantized too) and must pick mostly the same tokens
def qwen3_model(dim, heads, kv_heads, head_dim, hidden=96, layers=2, vocab=320, positions=24):
    rng = np.random.default_rng(5)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
    near_one = lambda n: (1.0 + normal(n) * 0.3).astype(np.float32)
    tensors = {"model.embed_tokens.weight": normal(vocab, dim), "model.norm.weight": near_one(dim)}
    for layer in range(layers):
        p = f"model.layers.{layer}."
        tensors.update({p + "input_layernorm.weight": near_one(dim), p + "post_attention_layernorm.weight": near_one(dim),
                        p + "self_attn.q_proj.weight": normal(heads * head_dim, dim),
                        p + "self_attn.k_proj.weight": normal(kv_heads * head_dim, dim),
                        p + "self_attn.v_proj.weight": normal(kv_heads * head_dim, dim),
                        p + "self_attn.o_proj.weight": normal(dim, heads * head_dim),
                        p + "self_attn.q_norm.weight": near_one(head_dim), p + "self_attn.k_norm.weight": near_one(head_dim),
                        p + "mlp.gate_proj.weight": normal(hidden, dim), p + "mlp.up_proj.weight": normal(hidden, dim),
                        p + "mlp.down_proj.weight": normal(dim, hidden)})
    config = dict(model_type="qwen3", hidden_size=dim, intermediate_size=hidden, num_hidden_layers=layers,
                  num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim, vocab_size=vocab,
                  max_position_embeddings=positions, rope_theta=10000.0, tie_word_embeddings=True, rms_norm_eps=0.25)
    return tensors, config

qwen3_vocabulary = gpt2_vocabulary
# heads of dim / heads, twice as wide as dim (Qwen3 0.6B), and two thirds as wide
for dim, heads, kv_heads, head_dim in ((64, 4, 2, 16), (64, 4, 2, 32), (96, 2, 1, 32)):
    qwen3_tensors, qwen3_config = qwen3_model(dim, heads, kv_heads, head_dim)
    source = llama2_convert.Arrays(qwen3_tensors)
    header = llama2_convert.checkpoint_header(qwen3_config, source, 24)
    for dtype in ("float32", "int8"):
        qwen3_file = bytearray(llama2_convert.checkpoint_size(header, dtype, {"qk_norm": True, "head_dim": head_dim}))
        llama2_convert.convert_weights(source, qwen3_config, dtype, 24, qwen3_file)
        # an epsilon far from 1e-5, so that a kernel that did not take it would differ (T124)
        shape = dict(dtype=dtype, qk_norm=True, head_dim=head_dim, rms_norm_eps=0.25)
        plain = llm.Llama(bytes(qwen3_file), qwen3_vocabulary, **shape)
        quick = kernel_llama(bytes(qwen3_file), qwen3_vocabulary, **shape)
        assert quick.backend.startswith("SIMD"), f"the kernels did not load for Qwen3: {quick.backend}"
        # T144: int8 on the int8 kernels, not widened to float32 on the way (which the tokens alone would not show)
        assert (dtype == "int8") == ("int8" in quick.backend), f"Qwen3 {dtype} runs as {quick.backend}"
        same = 0
        for pos, token in enumerate([1, 5, 9, 13, 17, 21, 25, 29]):
            wanted, got = plain.forward(token, pos), quick.forward(token, pos)
            same += int(np.argmax(wanted) == np.argmax(got))
            if dtype == "float32":
                assert np.allclose(wanted, got, rtol=1e-4, atol=1e-4), f"Qwen3 kernels differ ({head_dim}) at {pos}: {np.abs(wanted - got).max()}"
        assert same >= 6, f"Qwen3 int8 on the kernels picks other tokens ({same} of 8 the same)"

# the switches of T52: every one of them must leave a path that still works, and float32 must not change
for disable in ((), ("relaxed",), ("sampler",), ("int8", "relaxed", "sampler"), ("kernels",)):
    switched = kernel_llama(read("stories15M.f32"), read("tokenizer.bin"), disable=disable)
    assert "".join(switched.generate("Once upon a time", steps=40)) == reference[:len("".join(switched.generate("Once upon a time", steps=40)))], \
        f"float32 changed with disable={disable}"
    assert ("without " + ", ".join(disable)) in switched.backend if disable else "without" not in switched.backend
    del switched
try:
    llm.Llama(read("stories260K.bin"), read("tok512.bin"), disable=("nonsense",))
    raise AssertionError("a switch that does not exist must be refused")
except ValueError:
    pass

# sampling on the kernels: the token NumPy picks for the same random number, the same penalty, a seed reproduces
import numpy as np
generator = np.random.default_rng(0)
class Fixed:
    def __init__(self, value): self.value = value
    def random(self): return self.value
# (T359.7) a sampler draws by a Sampling, for a generation at a time: one token of the kernels' and of NumPy's by these
# settings, and their penalties alone (greedy after them, which draws no number)
def sample_with(sampler):
    def sample(logits, temperature, topp, rng, top_k=0, min_p=0.0):
        return sampler.drawing(llm.Sampling(temperature=temperature, topp=topp, top_k=top_k, min_p=min_p), rng)(logits, [], [])
    return sample
def penalize_with(sampler):
    def penalize(logits, history, penalty, presence=0.0, written=None):
        sampler.drawing(llm.Sampling(repetition_penalty=penalty, presence_penalty=presence), None)(logits, history, history if written is None else written)
    return penalize
kernel_sample, numpy_sample = sample_with(fast.sampler), sample_with(llm.NumpySampler())
kernel_penalize, numpy_penalize = penalize_with(fast.sampler), penalize_with(llm.NumpySampler())
for spread in (0.5, 2.0, 6.0, 12.0):
    for topp in (0.9, 0.5, 1.0):
        logits = (generator.standard_normal(fast.vocab_size) * spread).astype(np.float32)
        for value in (0.0, generator.random(), 1.0 - 1e-12):
            ours, theirs = kernel_sample(logits, 0.7, topp, Fixed(value)), numpy_sample(logits, 0.7, topp, Fixed(value))
            # rounding may move the border of the nucleus to a neighbour that is just as probable
            assert ours == theirs or abs(logits[ours] - logits[theirs]) < 1e-3, (spread, topp, value, ours, theirs)
lonely = np.full(fast.vocab_size, -100.0, dtype=np.float32)
lonely[123] = 50.0
assert kernel_sample(lonely, 0.7, 0.9, generator) == 123 and 0 <= kernel_sample(np.zeros_like(lonely), 0.7, 0.9, generator) < lonely.size
# T189: the kernel takes the logits four at a time; a vocabulary that is no multiple of 4 ends on the tail, where the
# best token is put
for size in (fast.vocab_size - 1, fast.vocab_size - 3):
    for spread in (2.0, 12.0):
        logits = (generator.standard_normal(size) * spread).astype(np.float32)
        logits[-1] = logits.max() + 0.5
        for topp in (0.9, 1.0):
            for value in (0.0, generator.random(), 1.0 - 1e-12):
                ours, theirs = kernel_sample(logits, 0.7, topp, Fixed(value)), numpy_sample(logits, 0.7, topp, Fixed(value))
                assert ours == theirs or abs(logits[ours] - logits[theirs]) < 1e-3, (size, spread, topp, value, ours, theirs)
# ... and the best logit (the one past the floor) in each lane of each of its four maxima, and in the tail
for size in (fast.vocab_size, fast.vocab_size - 3):
    for where in list(range(40)) + [size - 1 - k for k in range(20)]:
        single = np.full(size, -100.0, dtype=np.float32)
        single[where] = 5.0
        assert kernel_sample(single, 0.7, 0.9, generator) == where, (size, where)
# a maximum left out shows only where exp() overflows (softmax does not care what is taken away from all the logits):
# two tokens far above the rest, drawn with two random numbers that both land on the more probable one (its share is
# 1 / (1 + 1/e) = 0.73). Left out, the two are as probable and 0.6 lands on the second. They are put in every part of
# the maximum that could be left out whole: the first four, the same lane of one of the eight maxima (32 apart, T201:
# positions 4 to 35 are each lane of each once), the fours after the thirty-twos and the tail one at a time (T189's
# review: the pairs only 16 apart from 4 to 35 let the fours after the sixteens and the tail be left out)
for size in (fast.vocab_size, fast.vocab_size - 1, fast.vocab_size - 3):
    for first in list(range(36)) + list(range(size - 40, size - 1)):
        for gap in (1, 4, 16):
            if first + gap >= size:
                continue
            pair = np.zeros(size, dtype=np.float32)
            pair[first], pair[first + gap] = 300.0, 299.0
            for value in (0.3, 0.6):
                assert kernel_sample(pair, 1.0, 0.9, Fixed(value)) == first, (size, first, gap, value)
# T178: a few tokens above the floor and a low top-p (count * topp < 1): llama2.c's cutoff (1 - topp) / (count - 1)
# was above all of them, and the kernel drew a word from outside the vocabulary, NumPy an IndexError. The nucleus is
# the most probable token alone (the others add up to less than 1 - topp)
def few(above):
    logits = np.full(fast.vocab_size, -100.0, dtype=np.float32)
    logits[:above] = [5.0 + 0.1 * k for k in range(above)]
    return logits
for above in (2, 3, 5):
    for topp in (0.05, 0.1, 0.2):
        for temperature in (0.1, 1.0):
            for value in (0.0, 0.5, 1.0 - 1e-12):
                picks = (kernel_sample(few(above), temperature, topp, Fixed(value)),
                         numpy_sample(few(above), temperature, topp, Fixed(value)))
                assert picks == (above - 1, above - 1), (above, topp, temperature, value, picks)
# T195: logits whose largest is no finite number (a NaN anywhere, +inf anywhere, all -inf): the kernel drew index[-1]
# (a word outside the vocabulary, or the last one), NumPy raised an error of its own or drew a token. Both stop with the
# same ValueError now, greedy too, with the NaN or the infinity in each part of the kernel's maximum (the first four,
# the sixteens, the fours after them, the tail one at a time). Some -inf among finite logits is no fault: those tokens
# are not drawn, and the rest draw as before
def refuses(draw, broken, temperature, topp):
    try:
        draw(broken, temperature, topp, Fixed(0.5))
    except ValueError as error:
        return str(error) == llm.NOT_FINITE
    return False
for size in (fast.vocab_size, fast.vocab_size - 1, fast.vocab_size - 3):
    cases = []
    for where in (0, 3, 4, 21, size - 5, size - 1):
        for bad in (np.nan, np.inf):
            broken = (generator.standard_normal(size) * 2.0).astype(np.float32)
            broken[where] = bad
            cases.append((f"{bad} at {where}", broken))
    cases.append(("all -inf", np.full(size, -np.inf, dtype=np.float32)))
    for name, broken in cases:
        for temperature, topp in ((0.7, 0.9), (0.7, 1.0), (1.3, 0.05), (0.0, 0.9)):
            for draw in (kernel_sample, numpy_sample):
                assert refuses(draw, broken, temperature, topp), (size, name, temperature, topp, draw)
    masked = (generator.standard_normal(size) * 2.0).astype(np.float32)
    masked[::7] = -np.inf
    for topp in (0.9, 1.0):
        for value in (0.0, 0.5, 1.0 - 1e-12):
            ours, theirs = kernel_sample(masked, 0.7, topp, Fixed(value)), numpy_sample(masked, 0.7, topp, Fixed(value))
            assert np.isfinite(masked[ours]) and (ours == theirs or abs(masked[ours] - masked[theirs]) < 1e-3), (size, topp, value, ours, theirs)
history = [int(token) for token in generator.integers(0, fast.vocab_size, 100)] + [5, 5, 5]
ours, theirs = logits.copy(), logits.copy()
kernel_penalize(ours, history, 1.3)
numpy_penalize(theirs, history, 1.3)
assert np.allclose(ours, theirs, rtol=1e-6) and not np.array_equal(ours, logits), "the penalty of the kernels is off"
# T359: the two samplers as the parts they are. The model with the kernels has theirs in the reference's places, and
# the kernels' sampler follows a history that grows by a token a step past its window (its ring of the latest tokens,
# written one number a step) as NumPy's does, which reads the history's end every time
assert isinstance(vars(fast)["sampler"], llm.KernelSampler) and isinstance(llm.Llama.sampler, llm.NumpySampler)
in_numpy, on_kernels = llm.NumpySampler(), llm.KernelSampler(llm.load_kernels("simdkernel.so"), fast.vocab_size)
# (the repetition penalty alone: the ring follows the one list; then with a presence penalty over the sampled tokens,
# a second list, as generate() hands the two)
for settings in (llm.Sampling(repetition_penalty=1.3), llm.Sampling(repetition_penalty=1.3, presence_penalty=0.5)):
    kernels_draw, numpy_draw = on_kernels.drawing(settings, None), in_numpy.drawing(settings, None)
    grown, written = [1], []
    for step in range(3 * llm.REPETITION_WINDOW):
        ours, theirs = logits.copy(), logits.copy()
        assert kernels_draw(ours, grown, written) == numpy_draw(theirs, grown, written) == int(np.argmax(theirs))
        assert np.allclose(ours, theirs, rtol=1e-6) and not np.array_equal(ours, logits), f"the kernels' sampler lost the history at step {step}"
        grown.append(int(generator.integers(0, fast.vocab_size)))
        written.append(grown[-1])
# T274: a top-k, a min-p and a presence penalty on the kernels are NumPy's: the same token for the same random number
# (or a neighbour of about the same logit where rounding moves a border), over a vocabulary that ends on the tail too
for size in (fast.vocab_size, fast.vocab_size - 3):
    for spread in (2.0, 6.0):
        narrowing = (generator.standard_normal(size) * spread).astype(np.float32)
        for top_k in (0, 1, 20, 64, size - 1, size + 5):
            for topp in (1.0, 0.5):
                for min_p in (0.0, 0.05, 1.0):
                    for value in (0.0, generator.random(), 1.0 - 1e-12):
                        ours = kernel_sample(narrowing, 0.7, topp, Fixed(value), top_k, min_p)
                        theirs = numpy_sample(narrowing, 0.7, topp, Fixed(value), top_k, min_p)
                        # (or, for the random number just under 1 and a top-k of thousands, two of the tokens past
                        # where the float64 sum stops growing: each less than 1e-11 of the most probable, exp(-25))
                        faint = max(narrowing[ours], narrowing[theirs]) < narrowing.max() - 0.7 * 25
                        assert ours == theirs or abs(narrowing[ours] - narrowing[theirs]) < 1e-3 or faint, (size, spread, top_k, topp, min_p, value, ours, theirs)
# equal logits at the border of a top-k: the lower tokens first (T561: the kernel's partition as NumPy's sort), and the
# same draw as NumPy's of them; twenty equal ones (T561's review), so that the walk's sort partitions them too (it sorts
# more than 12 by quicksort), with no top-k and a nucleus as well
tied = np.full(fast.vocab_size, -30.0, dtype=np.float32)
equal = [(37 * j + 11) % 1900 + 3 for j in range(20)]
tied[equal] = 4.0
tied[[1777, 2]] = 6.0
for top_k in (1, 2, 3, 7, 13, 21, 22, 30):
    for value in (0.0, 0.3, 0.7, 0.95, 1.0 - 1e-12):
        ours = kernel_sample(tied, 1.0, 1.0, Fixed(value), top_k, 0.0)
        assert ours in ([2, 1777] + sorted(equal))[:top_k] and ours == numpy_sample(tied, 1.0, 1.0, Fixed(value), top_k, 0.0), (top_k, value, ours)
for value in np.linspace(0.0, 1.0 - 1e-12, 41):
    assert kernel_sample(tied, 1.0, 0.999, Fixed(value), 0, 0.0) == numpy_sample(tied, 1.0, 0.999, Fixed(value), 0, 0.0), ("a nucleus", value)
ours, theirs = logits.copy(), logits.copy()
kernel_penalize(ours, history, 1.3, 1.5)
numpy_penalize(theirs, history, 1.3, 1.5)
plain = logits.copy()
kernel_penalize(plain, history, 1.3)
window = history[-llm.REPETITION_WINDOW:]
assert np.allclose(ours, theirs, rtol=1e-6) and np.allclose(ours[window], plain[window] - 1.5, rtol=1e-6), "the presence penalty of the kernels is off"
# T668: DRY's penalty on the kernels (kernel/sample.ts's dry()) is NumPy's (engine/sampler.py's dry_penalties()), bit
# for bit: written tokens of few kinds (runs, and boxes inside boxes for the Z-algorithm), breakers among them or none,
# llama.cpp's settings and ones that take every branch (the window of the latest 40, allowed 0, a base the exponent is
# capped for, a base of 1), over a run of steps the written tokens grow by one each (the kernels' buffer of them written
# one number a step, and grown past 256 and 512), then lists read anew
dried = 0
for case in range(24):
    sorts = 2 + case % 6
    breakers = frozenset(generator.choice(8, size=case % 3, replace=False).tolist())
    for settings in (llm.Sampling(dry_multiplier=0.8, dry_penalty_last_n=-1),
                     llm.Sampling(dry_multiplier=1.5, dry_base=2.0, dry_allowed_length=0, dry_penalty_last_n=40),
                     llm.Sampling(dry_multiplier=0.7, dry_base=1e30, dry_allowed_length=1),
                     llm.Sampling(dry_multiplier=0.3, dry_base=1.0, dry_allowed_length=3, dry_penalty_last_n=-1)):
        kernels_draw, numpy_draw = on_kernels.drawing(settings, None, breakers), in_numpy.drawing(settings, None, breakers)
        written = []
        for step in range(600 if case == 0 else 30):
            written.append(int(generator.integers(0, sorts)))
            ours, theirs = logits.copy(), logits.copy()
            assert kernels_draw(ours, [1], written) == numpy_draw(theirs, [1], written)
            assert np.array_equal(ours, theirs), f"T668: DRY on the kernels is not NumPy's ({settings}, {breakers}, {written[-40:]})"
            dried += int(not np.array_equal(ours, logits))
        fresh = generator.integers(0, sorts, size=int(generator.integers(0, 90))).tolist()
        ours, theirs = logits.copy(), logits.copy()
        kernels_draw(ours, [1], fresh)
        numpy_draw(theirs, [1], fresh)
        assert np.array_equal(ours, theirs), "T668: DRY on the kernels is not NumPy's for a list read anew"
assert dried > 1000, f"T668: DRY penalized only {dried} of the steps"
# ... and a whole generation: the same text with DRY on the kernels and with NumPy's sampler, by the breakers of the
# model's tokenizer, and another than without DRY
without_sampler = kernel_llama(read("tiny-lm.bin"), read("tiny-lm.tokenizer.bin"), dtype="int8", tokenizer_kind="unigram",
                               stop_tokens=(1, 2), disable=("sampler",))
dry_settings = dict(steps=120, dry_multiplier=0.8, dry_penalty_last_n=-1)
dry_text = "".join(fast.generate("これからの流行りは", **dry_settings))
assert dry_text == "".join(without_sampler.generate("これからの流行りは", **dry_settings)), "T668: DRY on the kernels writes another text than NumPy's"
assert dry_text != "".join(fast.generate("これからの流行りは", steps=120)), "T668: DRY changed nothing in 120 greedy tokens"
del without_sampler
settings = dict(steps=40, temperature=1.0, topp=0.95, top_k=20, min_p=0.05, presence_penalty=1.5, seed=1)
assert "".join(fast.generate("これからの流行りは", **settings)) == "".join(fast.generate("これからの流行りは", **settings)), "a seed must reproduce with a top-k"
settings = dict(steps=40, temperature=0.7, repetition_penalty=1.3, seed=1)
assert "".join(fast.generate("これからの流行りは", **settings)) == "".join(fast.generate("これからの流行りは", **settings)), "a seed must reproduce on the kernels"
# grouped-query attention, and a head size that is no multiple of 4 (stories3_5M: 26)
# ... and a KV cache that has to grow three times on the way (it starts small and doubles), in both engines
engine.model.KV_START = 8
for checkpoint, vocabulary in [("stories260K.bin", "tok512.bin"), ("stories3_5M-v4k.bin", "tok4096.bin")]:
    plain = llm.Llama(read(checkpoint), read(vocabulary))
    grouped = kernel_llama(read(checkpoint), read(vocabulary))
    assert grouped.backend.startswith("SIMD") and grouped.n_kv_heads < grouped.n_heads
    assert "".join(grouped.generate("Once upon a time", steps=60)) == "".join(plain.generate("Once upon a time", steps=60)), checkpoint
`;
