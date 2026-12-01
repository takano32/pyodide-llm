# gguf_check.py
# The check T74 needs before a GGUF reader is written: a mistake there does not raise, it only makes the text
# worse (the way T72 broke), so what "right" means is fixed first, on a real model, and the reader is held to it.
#
# The GGUF reading here is a reference of its own, written from the format's description and kept apart from
# src/python/llama2_convert.py on purpose: the reader that goes into the page must not share code with what checks it.
#
#   python3 tests/gguf_check.py tensors <model.gguf> <directory of the same model: config.json, model.safetensors
#                                       or its shards and model.safetensors.index.json> [--original-vocabulary]
#       Every tensor of the GGUF against the Hugging Face one: its name, shape and relative error, and for the
#       q and k matrices which order the GGUF holds (Hugging Face's, or turned the way llama.cpp and llama2.c turn
#       them). For Q8_0, also how many int8 values equal what llama2_convert.quantize() makes of the original.
#       The embedding and the classifier also row by row (T136 stage 2), and Llama 3's rope_freqs.weight against
#       the engine's rope_frequencies() of the original's rope_scaling. The metadata against config.json (after
#       normalize()), and the vocabulary against tokenizer.json and tokenizer.model. T145: every tensor also against
#       the nearest of what a GGUF made the usual ways holds (TIGHT), and the rows that pass only against a Q8_0 of
#       the original are listed with their id, piece and norm. --original-vocabulary (stage 2:
#       the page takes the vocabulary from the original) shows a difference in the GGUF's vocabulary without
#       counting it. The last line is the summary as JSON. T136's third stage: GPT-2 (its Conv1D matrices, which
#       llama.cpp turns to (out, in), and its output.weight, a copy of the embedding) and GPT-NeoX (its
#       query_key_value, which llama.cpp splits into all of q, k, then v); the order found is said as for q and k.
#       T250's review: and the order found is a line of the check: a tensor in another order than the one the page's
#       reader puts back (reads_as(): a Llama's and a Granite's q and k turned, GPT-NeoX's query_key_value split, GPT-2's matrices
#       turned to (out, in), a Qwen's q and k as Hugging Face) is a mismatch, whatever its values (a GPT-NeoX GGUF of 2023
#       passed with "as Hugging Face" and was read into nonsense).
#       T235: a PQ2_0 GGUF (Prism ML's ternary blocks of 128) against the float16 safetensors of the same ternary
#       weights (the reference is the original's values, as for an F16 tensor), and yarn's factor and original context
#       against config.json's rope_scaling. Ternary-Bonsai 1.7B's is 8.7e-5 off at its worst tensor, not 0: a block here
#       and there has two magnitudes in the safetensors, 0.5% apart, and the larger one for all its values in the GGUF
#       (blk.0.attn_k.weight: one block of 16384, 63 values).
#       T236: a Qwen3.5 (hybrid attention), whose linear-attention layers llama.cpp names after a state-space model's
#       (ssm_*) and some of whose tensors it changes as it writes them: the norms with the 1 the model adds to them,
#       A_log as -exp(A_log), the convolution without its axis of one (as_llama_cpp_writes()); its metadata's heads,
#       interval and turned part of a head against config.json's. T245: one with more value heads than key heads (the
#       4B and up) must hold its value heads tiled, as llama.cpp writes them (tiled()) and the page reads them: the
#       order found is said for each such tensor, and Hugging Face's order there is a mismatch.
#   python3 tests/gguf_check.py logits <out A> <out B> <text file> [tokens = 300]
#       Two converted checkpoints (the <out> of tests/perplexity_prepare.py) on the same text: the largest logit
#       difference, how often the most likely token agrees, and the perplexity of each. The acceptance of T74 is
#       this between the int8 made from the GGUF and the int8 made from safetensors: top-1 agreement of 99% and
#       perplexity within 0.2% (exit 1 otherwise). That line holds for models whose int8 costs about 0.6% or less
#       (SmolLM2 135M, Pythia 410M): where it costs 1 to 3% (Pythia 70M and 160M, GPT-2), an int8 of the original
#       rounded again as well (its scales made float16) is outside it too (T136's third stage, the review).
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from tree import python_folder

sys.path.insert(0, python_folder(HERE.parent))

# ------------------------------------------------------------------------------------------- the reference reader
# GGUF v2/v3: "GGUF", version u32, tensor count u64, metadata count u64, the metadata (key, type u32, value), the
# tensor infos (name, n_dims u32, dims u64 innermost first, type u32, offset u64), then the data, aligned to
# general.alignment (32 when absent). Offsets count from the start of the data.
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
F32, F16, Q8_0, BF16 = 0, 1, 8, 30
# T98: the 4- and 5-bit types of the GGUF files that are about int4, read only to measure them (widened to float32)
Q4_0, Q4_1, Q5_0, Q4_K, Q6_K = 2, 3, 6, 12, 14
# T235: the ternary type of Prism ML's fork of llama.cpp (Ternary-Bonsai), which the page reads (llama2_convert.pq2_0)
PQ2_0 = 142
# T230: its other ternary type, five values a byte in base 3 (Ternary Bonsai 2's smaller GGUF; llama2_convert.ptq1_0)
PTQ1_0 = 143
# T286.1: ggml's Q1_0, a sign a value (the 1-bit Bonsai; convert.readers.q1_0)
Q1_0 = 41
TYPE_NAMES = {F32: "F32", F16: "F16", Q8_0: "Q8_0", BF16: "BF16", Q4_0: "Q4_0", Q4_1: "Q4_1", Q5_0: "Q5_0",
              Q4_K: "Q4_K", Q6_K: "Q6_K", PQ2_0: "PQ2_0", PTQ1_0: "PTQ1_0", Q1_0: "Q1_0"}
# bytes per value: a block of 32 values (or a super-block of 256, or PQ2_0's and PTQ1_0's block of 128) and its scales
BYTES = {F32: 4, F16: 2, BF16: 2, Q8_0: 34 / 32, Q4_0: 18 / 32, Q4_1: 20 / 32, Q5_0: 22 / 32, Q4_K: 144 / 256, Q6_K: 210 / 256,
         PQ2_0: 34 / 128, PTQ1_0: 28 / 128, Q1_0: 18 / 128}


from gguf_check_read import *


def original_vocabularies(directory):
    """{file name: the pieces by id} of the original's tokenizer.json and tokenizer.model, where they are."""
    found = {}
    path = directory / "tokenizer.json"
    if path.exists():
        parsed = json.loads(path.read_text())
        vocab = parsed["model"]["vocab"]
        # BPE writes {piece: id}, Unigram [[piece, score], ...] in the order of the ids (llm-jp's)
        by_id = dict(enumerate(p for p, _ in vocab)) if isinstance(vocab, list) else {i: p for p, i in vocab.items()}
        by_id.update({t["id"]: t["content"] for t in parsed.get("added_tokens", [])})
        found["tokenizer.json"] = [by_id.get(i) for i in range(max(by_id) + 1)]
    for name in ("tokenizer.model", "spiece.model"):
        if (directory / name).exists():
            pieces = [dict(protobuf(value)).get(1, b"").decode("utf-8")
                      for field, value in protobuf((directory / name).read_bytes()) if field == 1]
            found[name] = pieces
    return found


def compare_vocabulary(metadata, pieces, name, rows):
    """How many ids hold another piece in the GGUF than in the original, and whether the only difference in
    length is llama.cpp's padding: it fills the vocabulary up to the rows of the embedding with pieces of its
    own ([PAD151665] ..., token type 5, unused), where tokenizer.json ends earlier (T136: Qwen2.5's 151665 of
    151936)."""
    tokens = metadata.get("tokenizer.ggml.tokens", [])
    kinds = metadata.get("tokenizer.ggml.token_type", [])
    differ = sum(a != b for a, b in zip(tokens, pieces, strict=False))
    padding = len(tokens) > len(pieces) and len(tokens) == rows and len(kinds) == len(tokens) \
        and all(kind == 5 for kind in kinds[len(pieces):])
    print(f"\nvocabulary: GGUF {len(tokens)} pieces ({metadata.get('tokenizer.ggml.model')}), {name} {len(pieces)}; "
          f"{differ} differ at the same id"
          + (f"; the GGUF's last {len(tokens) - len(pieces)} are its padding (unused) up to vocab_size" if padding else ""))
    return differ + (0 if len(tokens) == len(pieces) or padding else abs(len(tokens) - len(pieces)))


# ------------------------------------------------------------------------------------------- the two checks
BLOCK = 8 << 20  # values; larger tensors are compared in blocks of rows
# T136 stage 2: the embedding and the classifier are held row by row. The error of the whole tensor under 0.02
# let 8 rows of Qwen2.5 0.5B's embedding be swapped (0.0122; 26 rows before it failed), while one wrong row is
# a token that means another. A row of Q8_0 is off by about 0.005 (row_check() says what else passes).
ROW_LINE = 0.05
BY_ROW = ("token_embd.weight", "output.weight")


def q8_0_of(original):
    """What llama.cpp's Q8_0 makes of these values (quantize_row_q8_0_ref): per 32, d = largest / 127, the values
    rounded (half away from zero) times 1/d, and d kept as float16. A row whose values are all below about 7.6e-6
    has a d under float16's smallest step, and comes back as 0 or coarse (llm-jp-3 980M's unused rows, T136)."""
    groups = original.reshape(-1, 32).astype(np.float32)
    d = np.abs(groups).max(axis=1) / 127
    inverse = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
    scaled = groups * inverse[:, None]
    scale = d.astype(np.float16).astype(np.float32)[:, None]
    # a d under float16's half step is stored as 0 and reads back 0 (1/d may have overflowed to inf: inf * 0 is NaN)
    return np.where(scale > 0, np.sign(scaled) * np.floor(np.abs(scaled) + 0.5) * scale, 0).reshape(original.shape)


# T145: a GGUF made from the original holds its values as they are where it keeps them (F32: 0 off) and llama.cpp's
# Q8_0 of them where it quantizes (sarashina2.2's two and llm-jp-3 980M: 0 off, int8 99.999% the same; the review of
# T136's second stage). So each tensor is also held to TIGHT against the nearest of those, where the whole tensor's
# 0.02 lets 4% of noise or a scale of 1.05 through. The base and the instruct model of one family are 8.3e-3 apart at
# their nearest tensor. Should one of the list's GGUFs be past it, the line goes back to what it was (the review).
TIGHT = 1e-3


def references(original, q8_0):
    """What a GGUF made from original the usual ways holds: the values (an F32 or F16 tensor, near enough for F16),
    and for a Q8_0 one llama.cpp's Q8_0 of them, or of them made float16 first (mradermacher's RakutenAI 7B chat)."""
    if not q8_0:
        return [original]
    return [original, q8_0_of(original), q8_0_of(original.astype(np.float16).astype(np.float32))]


def bfloat16_of(values):
    """float32 values rounded to the nearest bfloat16 (ties to even), as float32: what a framework stores of them"""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)


# float16 has no step under 2^-24, so a scale under 2^-14 (blocks whose largest value is under 0.0077) is off the float32
# one by up to 2^-25 absolute, not 2^-11 of itself: 127 of them, at the largest value of the block (T307's review: a
# matrix of weights 0.001 wide was 19 values outside, one 0.0001 wide 17%, from nothing but this)
SMALLEST_STEP = 127 * 2.0 ** -25


def outside_bfloat16(values, original, raw):
    """T307: how many values of a GGUF tensor cannot have come from wider weights the original is the bfloat16 of
    (LFM2.5 230M's GGUF was made from the float32 its maker has; the published safetensors is that rounded). For a
    tensor kept whole (F32), a value whose bfloat16 is not the original's, bit for bit. For a Q8_0 one, a value further
    from the original's than the two roundings allow: Q8_0's half step of its block's scale d (and what the float16 d
    is off the float32 one the values were rounded with: 127 steps of it at most, 2^-11 d each, so the 127 / 1024 d
    taken is twice what a normal d needs, and SMALLEST_STEP covers a d under float16's normal range) plus bfloat16's half step at
    the original's value (2^(e-9) where the value is m 2^e, m in [0.5, 1)). 0 for such a GGUF; weights of another
    model are outside wherever they differ by more than bfloat16's own rounding and Q8_0 rounds the other way, which
    a fine-tune 0.5% away is at thousands of values of every matrix (the unit tests)."""
    if raw is None:
        return int((bfloat16_of(values).view(np.uint32) != np.ascontiguousarray(original, dtype=np.float32).view(np.uint32)).sum())
    theirs = original.astype(np.float64).reshape(-1, 32)
    _, exponent = np.frexp(np.abs(theirs))
    half = np.where(theirs != 0, np.ldexp(1.0, exponent - 9), 0.0)
    step = np.abs(raw[1].astype(np.float64))[:, None]
    off = np.abs(values.astype(np.float64).reshape(-1, 32) - theirs)
    return int((~(off <= step * (0.5 + 127 / 1024) + SMALLEST_STEP + half)).sum())  # (a NaN is outside)


def squares(values, original, raw):
    """[(the difference squared, the reference squared)] against each of references(), summed in float64, to be
    summed further over the blocks of a large tensor. raw: the int8 and the scales of a Q8_0 tensor, else None."""
    wide = values.astype(np.float64)
    return [(float(((wide - reference) ** 2).sum()), float((reference.astype(np.float64) ** 2).sum()))
            for reference in references(original, raw is not None)]


def from_wider(near, outside, stored):
    """T307: whether a tensor is past TIGHT against what a GGUF made from the original holds, and yet has no value
    outside what wider weights of the same model give (outside_bfloat16(), summed over the blocks). Only an original
    stored as bfloat16 has a rounding to allow for. The distance near (nearest()) stays what it is: the line of
    TIGHT is not moved, the tensor is let through by a reading of its own."""
    return stored == "BF16" and outside == 0 and not near <= TIGHT


def original_name(name, arch, hf):
    """The name in the original's safetensors of a GGUF tensor, or None (hugging_face_name() and the spellings of the
    models that have the others)"""
    target = hugging_face_name(name, arch)
    if target is not None and target not in hf and f"transformer.{target}" in hf:
        target = f"transformer.{target}"  # a GPT-2 of the other spelling (rinna's)
    if target is not None and target not in hf and target.replace("model.", "model.language_model.", 1) in hf:
        target = target.replace("model.", "model.language_model.", 1)  # a Qwen3.5 with its vision model (T236)
    if target is not None and target not in hf and f"language_model.{target}" in hf:
        target = f"language_model.{target}"  # a whole Gemma 3 as transformers 4.51 wrote it (T613)
    return target if target in hf else None


def made_from_wider(infos, data, base, hf, arch):
    """T307: whether the GGUF shows it was made from weights wider than the bfloat16 its original is stored in: one
    tensor it keeps whole (F32) that is not the original's but rounds to it, bit for bit. Only then does a Q8_0 tensor
    get the per-value reading of outside_bfloat16() beside the line of TIGHT; a GGUF without such a tensor (every
    other one of the list: made of the bfloat16 itself, its F32 tensors the original's) is held to TIGHT alone, where
    the reading would let a scale 1.003 or a bias of a tenth of a step through a Q8_0 matrix (the review)."""
    for name, info in infos.items():
        target = original_name(name, arch, hf) if info["type"] == F32 else None
        if target is None or hf.tensors[target]["dtype"] != "BF16" or math.prod(info["shape"]) > BLOCK:
            continue
        values, _ = tensor(info, data, base)
        original, _ = as_llama_cpp_writes(target, hf.rows(target, 0, hf.shape(target)[0]).astype(np.float32), arch)
        if values.shape == original.shape and not np.array_equal(values, original) \
                and outside_bfloat16(values, original, None) == 0:
            return True
    return False


def nearest(sums):
    """The relative error against the nearest reference, of squares()."""
    return min(math.sqrt(difference / max(norm, 1e-300)) for difference, norm in sums)


def row_parts(values, original, q8_0):
    """Per row (in float64: a row of 1e-37 squares to nothing in float32): the norm of the difference and of the
    original, and for a Q8_0 tensor the same against q8_0_of(original) and q8_0_of(the original made float16):
    some GGUFs went through a float16 file first (mradermacher's RakutenAI 7B chat, T136), and float16 rounds the
    values under 6.1e-5 more coarsely than bfloat16 holds them."""
    norm = lambda a: np.linalg.norm(a.reshape(len(a), -1).astype(np.float64), axis=1)
    parts = [norm(values - original), norm(original)]
    if q8_0:
        for rounded in (q8_0_of(original), q8_0_of(original.astype(np.float16).astype(np.float32))):
            parts += [norm(values - rounded), norm(rounded)]
    return parts


def row_check(parts):
    """(how many rows are past ROW_LINE, the worst error, its row, up to 16 of the rows past the line as [row, error,
    the row's norm over the median], how many rows are past it against the original but not against its Q8_0, and up
    to 64 of those as [row, error against the original, against the nearest Q8_0, the row's norm over the median]).
    A row's error is against the original, or against llama.cpp's Q8_0 of it where that is nearer (row_parts()): a
    row of values so small that the float16 scale rounds them is the format's rounding, while a row of another
    token is far from all of them. A norm under 1e-3 of the median counts as that (Qwen2.5 7B's unused rows,
    largest value 1.2e-37)."""
    norms = parts[1]
    median = max(float(np.median(norms)), 1e-30)
    floor = 1e-3 * median
    against = np.nan_to_num(parts[0] / np.maximum(norms, floor), nan=np.inf)  # a NaN is past the line
    each = against
    for difference, norm in zip(parts[2::2], parts[3::2], strict=False):
        each = np.fmin(each, difference / np.maximum(norm, floor))  # a reference of NaN (float16 overflow) is no reference
    bad = np.flatnonzero(each > ROW_LINE)
    rounded = np.flatnonzero((against > ROW_LINE) & (each <= ROW_LINE))
    return (len(bad), float(each.max()), int(each.argmax()),
            [[int(i), round(float(each[i]), 4), float(f"{norms[i] / median:.3g}")] for i in bad[:16]],
            len(rounded),
            [[int(i), round(float(against[i]), 4), round(float(each[i]), 4), float(f"{norms[i] / median:.3g}")]
             for i in rounded[:64]])


def large(info, data, base, hf, target, shape, quantize, by_row, head_rows=0, split_heads=0, tile=None, wider=False):
    """relative error, the error against the nearest reference (squares()), whether that is from_wider(), and int8 equality of a large matrix, a
    block of rows at a time; by_row: also the error of each row (row_check()). head_rows: q or k, whose heads of head_rows rows the GGUF may hold turned: the
    blocks are whole heads, and the order is the one of the first block (the order found is returned too).
    split_heads: GPT-NeoX's query_key_value of that many heads, which the GGUF may hold split (split()): the blocks
    are one head's q, k or v, and the original's rows of it are fetched from where Hugging Face keeps them.
    tile: value_heads() of a Qwen3.5's tensor (T245), which the GGUF may hold tiled: along the rows the blocks after q
    and k are one value head's, fetched from where Hugging Face keeps that head; along the columns each block's are
    moved."""
    begin = head = keys = per = None
    rows = max(1, BLOCK // math.prod(shape[1:]))
    if head_rows:
        rows = max(head_rows, rows // head_rows * head_rows)
    size = shape[0] // 3 // split_heads if split_heads else 0
    if split_heads:
        rows = size
    difference = total = same = count = outside = 0
    parts, sums = [], None
    stored = hf.tensors[target]["dtype"] if wider else None  # (made_from_wider())
    order = ""
    blocks = [(first, min(first + rows, shape[0])) for first in range(0, shape[0], rows)]
    if tile and tile[4] == 0:
        begin, keys, per, head, _ = tile
        blocks = [(first, min(first + rows, begin)) for first in range(0, begin, rows)] \
            + [(first, first + head) for first in range(begin, shape[0], head)]
    for first, last in blocks:
        values, raw = tensor(info, data, base, first, last)
        original = hf.rows(target, first, last).reshape(last - first, *shape[1:]).astype(np.float32)
        if tile and tile[4] == 0 and first >= begin:
            # the GGUF's value head j * keys + h is Hugging Face's h * per + j
            j, h = divmod((first - begin) // head, keys)
            source = begin + (h * per + j) * head
            moved = hf.rows(target, source, source + head).reshape(head, *shape[1:]).astype(np.float32)
            if not order and source != first:  # the first and the last head are where they are in either order
                order = TILED if relative(values, moved) < relative(values, original) else UNTILED
            if order == TILED:
                original = moved
        if tile and tile[4] == 1:
            moved = tiled(original, *tile)
            if not order:
                order = TILED if relative(values, moved) < relative(values, original) else UNTILED
            if order == TILED:
                original = moved
        if split_heads:
            part, head = divmod(first // size, split_heads)
            source = (head * 3 + part) * size
            moved = hf.rows(target, source, source + size).reshape(size, *shape[1:]).astype(np.float32)
            if not order and source != first:  # the first head's q is where it is in either order: not that block
                order = "split (q, k, v)" if relative(values, moved) < relative(values, original) else "as Hugging Face"
            if order.startswith("split"):
                original = moved
        if head_rows:
            turn = turned(original, (last - first) // head_rows)
            if not order:
                order = "turned (llama2.c order)" if relative(values, turn) < relative(values, original) else "as Hugging Face"
            if order.startswith("turned"):
                original = turn
        difference += float(((values - original) ** 2).sum())
        total += float((original ** 2).sum())
        block = squares(values, original, raw)
        if stored == "BF16":
            outside += outside_bfloat16(values, original, raw)
        sums = block if sums is None else [(a + c, b + d) for (a, b), (c, d) in zip(sums, block, strict=False)]
        if by_row:
            parts.append(row_parts(values, original, raw is not None))
        if raw is not None:
            ours, _ = quantize(original.reshape(-1, original.shape[-1]))
            same += float((ours.reshape(-1) == raw[0].reshape(-1)).sum())
            count += ours.size
    rowwise = None
    if by_row:
        rowwise = row_check([np.concatenate(column) for column in zip(*parts, strict=False)])
    near = nearest(sums)
    return (math.sqrt(difference / max(total, 1e-30)), near, from_wider(near, outside, stored),
            f"{same / count * 100:.2f}%" if count else "", rowwise, order)


def config_pairs(config, arch="llama"):
    """(GGUF key, config.json name, the value config.json says, counted) of the original's config.json after
    normalize(): what the page reads (CAT-Translate 1.4b writes transformers 5's rope_parameters). The context is
    shown and not counted: a Mistral's sliding window cuts it in normalize(). GPT-2's and GPT-NeoX's (T136's third
    stage): LayerNorm's epsilon, and GPT-NeoX's rotated part of a head and parallel branches, which no tensor says."""
    from llama2_convert import head_size, normalize, rotary_dim

    config = normalize(config)
    heads = config["num_attention_heads"]
    if arch in ("gpt2", "gptneox"):
        pairs = [("block_count", "num_hidden_layers", config.get("num_hidden_layers"), True),
                 ("embedding_length", "hidden_size", config.get("hidden_size"), True),
                 ("feed_forward_length", "intermediate_size", config.get("intermediate_size"), True),
                 ("attention.head_count", "num_attention_heads", heads, True),
                 # transformers' default where config.json says none
                 ("attention.layer_norm_epsilon", "layer_norm_eps",
                  config.get("layer_norm_eps", config.get("layer_norm_epsilon", 1e-5)), True),
                 ("context_length", "max_position_embeddings", config.get("max_position_embeddings"), False)]
        if arch == "gptneox":
            pairs += [("rope.dimension_count", "rotary_pct (as values)", rotary_dim(config), True),
                      ("use_parallel_residual", "use_parallel_residual", config.get("use_parallel_residual", True), True)]
        return pairs, config
    pairs = [("block_count", "num_hidden_layers", config.get("num_hidden_layers"), True),
             ("embedding_length", "hidden_size", config.get("hidden_size"), True),
             ("feed_forward_length", "intermediate_size", config.get("intermediate_size"), True),
             ("attention.head_count", "num_attention_heads", heads, True),
             ("attention.head_count_kv", "num_key_value_heads", config.get("num_key_value_heads", heads), True),
             ("attention.key_length", "head_dim", head_size(config), True),
             ("rope.freq_base", "rope_theta", config.get("rope_theta", 10000.0), True),
             ("attention.layer_norm_rms_epsilon", "rms_norm_eps", config.get("rms_norm_eps"), True),
             ("context_length", "max_position_embeddings", config.get("max_position_embeddings"), False)]
    if arch == "granite":
        # T253: a Granite's four multipliers, which are no tensor (llama.cpp multiplies at run time, and the page's
        # converter puts the scores' into q). transformers' default where config.json names none is 1
        pairs += [(key, name, config.get(name, 1.0), True) for key, name in (
            ("attention.scale", "attention_multiplier"), ("embedding_scale", "embedding_multiplier"),
            ("residual_scale", "residual_multiplier"), ("logit_scale", "logits_scaling"))]
    if arch == "qwen35":
        # T236: which layers attend over all positions, the heads of the others and the taps of their convolution (the
        # tensors show only the products of heads and sizes), and how much of a head turns. The defaults are those of
        # transformers' Qwen3_5TextConfig
        value_heads = config.get("linear_num_value_heads", 32)
        pairs += [("full_attention_interval", "full_attention_interval", config.get("full_attention_interval", 4), True),
                  ("ssm.conv_kernel", "linear_conv_kernel_dim", config.get("linear_conv_kernel_dim", 4), True),
                  ("ssm.state_size", "linear_key_head_dim", config.get("linear_key_head_dim", 128), True),
                  ("ssm.group_count", "linear_num_key_heads", config.get("linear_num_key_heads", 16), True),
                  ("ssm.time_step_rank", "linear_num_value_heads", value_heads, True),
                  ("ssm.inner_size", "linear_value_head_dim * linear_num_value_heads",
                   config.get("linear_value_head_dim", 128) * value_heads, True),
                  ("rope.dimension_count", "partial_rotary_factor (as values)", rotary_dim(config), True)]
    if arch == "lfm2":
        # T260: which layers are convolution layers, which llama.cpp says by the key-value heads of every layer (0 for
        # a convolution layer), and the taps. The FFN's size above is what transformers' Lfm2MLP makes of the config
        # (normalize()), and the tensors' shapes hold it too
        groups = config.get("num_key_value_heads", heads)
        kinds = config.get("layer_types") or []
        pairs[4] = ("attention.head_count_kv", "num_key_value_heads of the attention layers, 0 of the others",
                    [groups if kind == "full_attention" else 0 for kind in kinds], True)
        pairs.append(("shortconv.l_cache", "conv_L_cache", config.get("conv_L_cache", 3), True))
    if arch in ("gemma3", "plamo3"):
        # T261.3: which layers attend a window, the window and their base of RoPE, which are no tensor. llama.cpp
        # writes the layers as attention.sliding_window_pattern, a yes or no a layer (conversion/gemma.py at 4413a192:
        # set_swa_pattern); config.json says layer_types, or a pattern of every sixth layer attending them all
        # (transformers' Gemma3TextConfig, 28034545: the 1B's config.json has the pattern and no list)
        layers = config.get("num_hidden_layers") or 0
        kinds = config.get("layer_types") or [
            "full_attention" if (layer + 1) % config.get("sliding_window_pattern", config.get("_sliding_window_pattern", 6)) == 0
            else "sliding_attention" for layer in range(layers)]
        # (T649.4: a PLaMo 3's GGUF writes the pattern as the number its config.json says, sliding_window_pattern)
        pattern = (("attention.sliding_window_pattern", "sliding_window_pattern", config.get("sliding_window_pattern", 8), True)
                   if arch == "plamo3" else ("attention.sliding_window_pattern", "layer_types (sliding_attention)",
                                             [kind == "sliding_attention" for kind in kinds], True))
        pairs += [pattern,
                  ("attention.sliding_window", "sliding_window", config.get("sliding_window"), True),
                  ("rope.freq_base_swa", "rope_local_base_freq", config.get("rope_local_base_freq", 10000.0), True)]
    if arch == "gemma2":
        # T612.2: the window and the two caps, which are no tensor (Gemma2Model.set_gguf_parameters). Which layers attend
        # the window llama.cpp does not write (every other one from the first, as transformers' Gemma2Config). The
        # defaults are transformers' Gemma2Config's
        pairs += [("attention.sliding_window", "sliding_window", config.get("sliding_window", 4096), True),
                  ("attn_logit_softcapping", "attn_logit_softcapping", config.get("attn_logit_softcapping", 50.0), True),
                  ("final_logit_softcapping", "final_logit_softcapping", config.get("final_logit_softcapping", 30.0), True)]
    if arch == "gemma4":
        # T529: a Gemma 4's (conversion/gemma.py's Gemma4Model.set_gguf_parameters at b76b1337). The heads: key_length is
        # the full-attention layers' (global_head_dim) and key_length_swa the others' (head_dim); the FFN a width a layer
        # where use_double_wide_mlp (twice in the last num_kv_shared_layers), else one; the layers that read another's
        # keys and values, the width of every layer's own input and the cap, which are no tensor; rope.dimension_count
        # the whole of both heads (which pairs turn is the rope_freqs table's, checked with the tensors). The layers'
        # kinds as a list, the window and the two bases as a Gemma 3's. Defaults: transformers' Gemma4TextConfig
        layers, shared = config.get("num_hidden_layers") or 0, config.get("num_kv_shared_layers") or 0
        width, wide = config.get("intermediate_size"), config.get("global_head_dim") or 512
        size = config.get("head_dim") or 256
        widths = ([width if layer < layers - shared else 2 * width for layer in range(layers)]
                  if config.get("use_double_wide_mlp") else width)
        kinds = config.get("layer_types") or []
        pairs = [pair for pair in pairs if pair[0] not in ("feed_forward_length", "attention.key_length")]
        pairs += [("feed_forward_length", "intermediate_size (twice in the layers that share, where use_double_wide_mlp)",
                   widths, True),
                  ("attention.key_length", "global_head_dim", wide, True),
                  ("attention.value_length", "global_head_dim", wide, True),
                  ("attention.key_length_swa", "head_dim", size, True),
                  ("attention.value_length_swa", "head_dim", size, True),
                  ("rope.dimension_count", "global_head_dim", wide, True),
                  ("rope.dimension_count_swa", "head_dim", size, True),
                  ("attention.sliding_window_pattern", "layer_types (sliding_attention)",
                   [kind == "sliding_attention" for kind in kinds], True),
                  ("attention.sliding_window", "sliding_window", config.get("sliding_window"), True),
                  ("rope.freq_base_swa", "rope_local_base_freq", config.get("rope_local_base_freq", 10000.0), True),
                  ("attention.shared_kv_layers", "num_kv_shared_layers", shared, True),
                  ("embedding_length_per_layer_input", "hidden_size_per_layer_input",
                   config.get("hidden_size_per_layer_input") or 0, True),
                  ("final_logit_softcapping", "final_logit_softcapping", config.get("final_logit_softcapping"), True)]
    return pairs, config


def gemma4_rope_factors(config):
    """T529: what llama.cpp writes as a Gemma 4's rope_freqs.weight (conversion/gemma.py's
    Gemma4Model.generate_extra_tensors at b76b1337): a divisor of each pair of the full-attention layers' heads, 1 for
    the int(global_head_dim * partial_rotary_factor / 2) pairs that turn and 1e30 for the others. From the original's
    config.json (normalized: its rope_proportion is the full-attention layers' partial_rotary_factor)."""
    wide = config.get("global_head_dim") or 512
    turned = int(wide * float(config.get("rope_proportion", 0.25)) / 2)
    return np.array([1.0] * turned + [1e30] * (wide // 2 - turned))

GEMMA3_DEFAULTS = {"attention.sliding_window_pattern": lambda layers: [layer % 6 < 5 for layer in range(layers)],
                   "rope.freq_base_swa": lambda layers: 10000.0}
# T598: a Llama's GGUF that writes no base of its RoPE (QuantFactory's sarashina2 7B, of 2024): llama.cpp takes 1e4,
# as the converter does (families/llama.py's gguf_config)
LLAMA_DEFAULTS = {"rope.freq_base": lambda layers: 10000.0}
# T612.2: a Gemma 2's GGUF writes no base of its RoPE (Gemma2Model.set_gguf_parameters): llama.cpp's is 1e4
GEMMA2_DEFAULTS = {"rope.freq_base": lambda layers: 10000.0}

def rope_factors(config, width):
    """What llama.cpp writes as rope_freqs.weight: how many times slower each pair of a head turns under
    config.json's rope_scaling, from the engine's own rope_frequencies() (so the check is that the table the page
    makes is the GGUF's)."""
    from llm import rope_frequencies

    theta = float(config.get("rope_theta", 10000.0))
    return rope_frequencies(width, theta) / rope_frequencies(width, theta, config.get("rope_scaling"))


def check_tensors(gguf_path, directory, original_vocabulary=False):
    """True when the GGUF holds the original's weights. original_vocabulary (T136 stage 2): the page takes the
    vocabulary from the original, so a difference in the GGUF's is shown and not counted. The summary (worst
    error, mismatches, the rope_freqs difference, the vocabulary differences) is printed last as one JSON line."""
    from convert.config import yarn_attention
    from convert.gguf import attn_factor_taken
    from llama2_convert import Safetensors, Shards, quantize, yarn

    version, metadata, infos, data, base = read_gguf(gguf_path)
    raw_config = json.loads((directory / "config.json").read_text())
    index = directory / "model.safetensors.index.json"
    if not (directory / "model.safetensors").exists() and index.exists():
        # a model split over several files (T136: Qwen2.5 3B and 7B): every shard as one source, as scripts/convert_hf.py reads it
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        maps = [np.memmap(directory / name, dtype=np.uint8, mode="r") for name in files]
        hf = Shards([Safetensors(lambda offset, length, data=data: data[offset:offset + length]) for data in maps])
    else:
        hf_data = np.memmap(directory / "model.safetensors", dtype=np.uint8, mode="r")
        hf = Safetensors(lambda offset, length: hf_data[offset:offset + length])
    arch = metadata["general.architecture"]
    print(f"GGUF v{version}, {len(infos)} tensors, architecture {arch}, "
          f"types {sorted({TYPE_NAMES.get(i['type'], i['type']) for i in infos.values()})}")

    print("\n| metadata | GGUF | config.json (normalized) |\n|---|---|---|")
    pairs, config = config_pairs(raw_config, arch)
    mismatched = 0
    for key, name, theirs, counted in pairs:
        ours = metadata.get(f"{arch}.{key}")
        if ours is None and key == "attention.key_length":
            ours = metadata.get(f"{arch}.embedding_length", 0) // metadata.get(f"{arch}.attention.head_count", 1)
        defaulted = ""
        if ours is None and arch == "gemma3" and key in GEMMA3_DEFAULTS:
            # T261.3: what llama.cpp (and the page's reader) takes where a Gemma 3's GGUF says nothing (unsloth's 270M,
            # of August 2025, writes neither): every sixth layer a full-attention one (src/llama-model.cpp's
            # set_swa_pattern(6) at 4413a192), and a base of 1e4 for the others
            ours, defaulted = GEMMA3_DEFAULTS[key](metadata.get(f"{arch}.block_count", 0)), " (not in the GGUF: llama.cpp's default)"
        if ours is None and (arch, key) in (("llama", "rope.freq_base"), ("gemma2", "rope.freq_base")):
            ours, defaulted = {"llama": LLAMA_DEFAULTS, "gemma2": GEMMA2_DEFAULTS}[arch][key](metadata.get(f"{arch}.block_count", 0)), " (not in the GGUF: llama.cpp's default)"
        # the GGUF writes floats as float32: 1e-6 of relative difference is its rounding
        if isinstance(ours, list) or isinstance(theirs, list):
            same = ours == theirs  # an LFM2's key-value heads, a number a layer (T260)
        else:
            same = ours is not None and theirs is not None and math.isclose(float(ours), float(theirs), rel_tol=1e-6)
        mismatched += counted and not same
        note = "" if same else " **differs**" if counted else " (differs, not counted)"
        print(f"| {arch}.{key} | {ours}{defaulted} | {name} = {theirs}{note} |")
    # T235: yarn, where either says it: its factor and original context change every angle, and no tensor shows them
    said = metadata.get(f"{arch}.rope.scaling.type") == "yarn"
    theirs = yarn(config)
    if said or theirs is not None:
        names = {"factor": "factor", "original_context_length": "original_max_position_embeddings",
                 # T532: as families/llama.py reads them (the bounds by transformers' names, the rest by llama.cpp's)
                 "yarn_beta_fast": "beta_fast", "yarn_beta_slow": "beta_slow", "attn_factor": "attn_factor",
                 "yarn_attn_factor": "yarn_attn_factor", "yarn_log_multiplier": "yarn_log_multiplier",
                 "yarn_ext_factor": "yarn_ext_factor",
                 # T649.4: a PLaMo 3's config.json (normalized) says truncate as false, and its GGUF yarn_truncate
                 "yarn_truncate": "truncate"}
        ours = {name: metadata[f"{arch}.rope.scaling.{key}"] for key, name in names.items()
                if metadata.get(f"{arch}.rope.scaling.{key}") is not None} if said else None
        taken = ""
        if ours is not None:
            # T683: as the converter reads it (convert/gguf.py's attn_factor_taken()): a GGUF that says no attn_factor
            # takes the original's (DeepSeek-R1-0528-Qwen3-8B's), and an attn_factor is the attention_factor
            # normalize() makes of it (T259), which is what the original's normalized config.json says
            filled = attn_factor_taken({"rope_scaling": {"rope_type": "yarn", **ours}}, raw_config)["rope_scaling"]
            if "attn_factor" in filled and "attn_factor" not in ours:
                taken = " (attn_factor not in the GGUF: the original's)"
            ours = yarn(yarn_attention({"rope_scaling": filled}))
        same = ours is not None and theirs is not None and set(ours) == set(theirs) \
            and all(math.isclose(float(ours[name]), float(theirs[name]), rel_tol=1e-6) for name in ours)
        mismatched += not same
        print(f"| {arch}.rope.scaling (yarn) | {ours}{taken} | rope_scaling = {theirs}{'' if same else ' **differs**'} |")
    rows = infos["token_embd.weight"]["shape"][0] if "token_embd.weight" in infos else None
    # a GPT-2 always shares its classifier: llama.cpp writes a copy of the embedding as output.weight, which is held
    # to the original's embedding below (T136's third stage)
    tied = "output.weight" not in infos or arch == "gpt2"
    for what, ours, theirs in (("embedding rows", rows, config.get("vocab_size")),
                               ("classifier shared with the embedding", tied, bool(config.get("tie_word_embeddings", False)))):
        mismatched += ours != theirs
        print(f"| {what} | {ours} | {theirs}{'' if ours == theirs else ' **differs**'} |")
    if arch == "qwen35" and config.get("linear_num_value_heads", 32) % config.get("linear_num_key_heads", 16):
        # T245: llama.cpp stores the value heads tiled where a key head has more than one: as many to each, or no order
        mismatched += 1
        print("| value heads to a key head | | not a whole number **differs** |")

    vocab_diffs = {}
    originals = original_vocabularies(directory)
    for name, pieces in originals.items():
        vocab_diffs[name] = compare_vocabulary(metadata, pieces, name, config.get("vocab_size"))
        if original_vocabulary:
            print("(not counted: the page takes the vocabulary from the original)")
        else:
            mismatched += vocab_diffs[name] > 0

    heads, kv_heads = config["num_attention_heads"], config.get("num_key_value_heads", config["num_attention_heads"])
    print(f"\n| tensor | type | shape | relative error | nearest reference (line {TIGHT}) | order | int8 equal to quantize() "
          f"| rows past {ROW_LINE} (worst) |\n|---|---|---|---:|---:|---|---:|---|")
    worst, orders, rope_difference, bad_rows, row_detail, rounded_rows = 0.0, set(), None, {}, {}, {}
    near_worst, past_tight, rounded_detail, unread, widened = 0.0, {}, {}, {}, []
    wider_source = made_from_wider(infos, data, base, hf, arch)
    if wider_source:
        print("(a tensor it keeps whole is not the original's but rounds to it: made from weights wider than the "
              "bfloat16 the original is stored in, so the tensors are also read value by value, T307)")
    for name, info in infos.items():
        if name == "rope_freqs.weight":
            values, _ = tensor(info, data, base)
            # (T529: a Gemma 4's table is which pairs turn, not a scaling: each value against its own, for the norm of
            # a table of 1e30s would not see a pair of 1 made 2)
            factors = gemma4_rope_factors(config) if arch == "gemma4" else rope_factors(config, 2 * len(values))
            if values.shape != factors.shape:
                rope_difference = math.inf
            elif arch == "gemma4":
                rope_difference = float(np.max(np.abs(values.astype(np.float64) - factors) / factors))
            else:
                rope_difference = relative(values.astype(np.float64), factors)
            counted = rope_difference > 1e-5
            mismatched += counted
            against = (f"1 for the turned pairs of a proportion {config.get('rope_proportion')} of {config.get('global_head_dim')}, "
                       f"1e30 for the others" if arch == "gemma4" else f"rope_frequencies() of rope_scaling = {config.get('rope_scaling')}")
            print(f"| {name} | {TYPE_NAMES.get(info['type'])} | {info['shape']} | {rope_difference:.2e} against "
                  f"{against}{' **differs**' if counted else ''} | | | | |")
            continue
        target = original_name(name, arch, hf)
        if target is None:
            target = hugging_face_name(name, arch)
            print(f"| {name} | {TYPE_NAMES.get(info['type'])} | {info['shape']} | | | no {target} in safetensors | | |")
            mismatched += 1
            continue
        shape = tuple(hf.shape(target))
        by_row = name in BY_ROW
        rowwise = None
        # GPT-2's Conv1D matrices go whole, to be read turned (a square one has the same shape either way)
        conv1d = arch == "gpt2" and name.startswith("blk.") and name.endswith(".weight") and len(shape) == 2
        if math.prod(shape) > BLOCK and len(shape) > 1 and tuple(info["shape"]) == shape and not conv1d:
            # a large matrix (Qwen's embedding is 545 MB as float32) is compared a block of rows at a time: two
            # whole copies side by side are what took this machine down
            # (q and k of an 8B are 16.8M values: before T136's stage 2 they were compared here as Hugging Face holds
            # them, and a turned GGUF read as 1.4 off)
            head_rows = 0
            if name.endswith(("attn_q.weight", "attn_k.weight")):
                head_rows = shape[0] // (heads if "attn_q" in name else kv_heads)
            split_heads = heads if arch == "gptneox" and name.endswith("attn_qkv.weight") else 0
            error, near, wider, equal, rowwise, order = large(info, data, base, hf, target, shape, quantize, by_row, head_rows,
                                                       split_heads, value_heads(name, config) if arch == "qwen35" else None, wider_source)
            if order:
                orders.add(order)
        else:
            values, raw = tensor(info, data, base)
            original = hf.rows(target, 0, shape[0]).reshape(shape).astype(np.float32)
            original, order = as_llama_cpp_writes(target, original, arch)
            tile = value_heads(name, config) if arch == "qwen35" else None
            if tile and values.shape == original.shape:
                # T245: and the value heads tiled, where a key head has more than one. (T286.5: EITHER is said here
                # alone: large() above, which takes the matrices in blocks, has no such test, and a large tensor whose
                # value heads are all alike would be counted there as Hugging Face's order, as dt_bias was here)
                moved = tiled(original, *tile)
                way = EITHER if np.array_equal(moved, original) else \
                    TILED if relative(values, moved) < relative(values, original) else UNTILED
                order = f"{order}, {way}" if order else way
                orders.add(way)
                if way == TILED:
                    original = moved
            if name.endswith(("attn_q.weight", "attn_k.weight", "attn_q.bias", "attn_k.bias")):
                n = heads if "attn_q" in name else kv_heads
                as_is, turn = relative(values, original), relative(values, turned(original, n))
                order = "turned (llama2.c order)" if turn < as_is else "as Hugging Face"
                orders.add(order)
                if turn < as_is:
                    original = turned(original, n)
            if arch == "gptneox" and name.endswith(("attn_qkv.weight", "attn_qkv.bias")):
                # T136's third stage: llama.cpp splits query_key_value into all of q, k, then v
                as_is, moved = relative(values, original), relative(values, split(original, heads))
                order = "split (q, k, v)" if moved < as_is else "as Hugging Face"
                orders.add(order)
                if moved < as_is:
                    original = split(original, heads)
            if conv1d:
                # and GPT-2's Conv1D matrices, (in, out), it stores as every other model's, (out, in)
                transposed = np.ascontiguousarray(original.T)
                as_is = relative(values, original) if values.shape == original.shape else math.inf
                turn = relative(values, transposed) if values.shape == transposed.shape else math.inf
                order = "transposed (out, in)" if turn < as_is else "as Hugging Face (in, out)"
                orders.add(order)
                if turn < as_is:
                    original = transposed
            error = relative(values, original) if values.shape == original.shape else float("nan")
            near, wider = float("nan"), False
            if values.shape == original.shape:
                near = nearest(squares(values, original, raw))
                stored = hf.tensors[target]["dtype"]
                wider = wider_source and from_wider(near, outside_bfloat16(values, original, raw), stored)
            equal = ""
            if raw is not None and values.shape == original.shape:
                ours, _ = quantize(original.reshape(-1, original.shape[-1]))
                equal = f"{(ours.reshape(-1) == raw[0].reshape(-1)).mean() * 100:.2f}%"
            if by_row and values.shape == original.shape:
                rowwise = row_check(row_parts(values, original, raw is not None))
        wanted = reads_as(arch, name, conv1d)
        if wanted and order and order != wanted and (near <= TIGHT or wider):
            # the values are the original's, in an order the reader does not put back (reads_as): not a GGUF to take.
            # (Where they are not the original's in either order the order found means little, and the lines of the
            # values say it: past TIGHT)
            unread[name] = order
            mismatched += 1
            order += f" **the page's reader takes {wanted}**"
        worst = max(worst, error) if not math.isnan(error) else math.inf
        near_note = f"{near:.2e}"
        if wider:
            # T307: no value outside what wider weights give, of which the original is the bfloat16. The distance is
            # shown, and left out of the worst one (that line says how near the others are)
            widened.append(name)
            near_note += " (wider than its bfloat16 original)"
        else:
            near_worst = max(near_worst, near) if not math.isnan(near) else math.inf
        if not (near <= TIGHT or wider):
            past_tight[name] = near
            mismatched += 1
            near_note += " **past**"
        rows_note = ""
        if rowwise is not None:
            bad_rows[name] = rowwise[0]
            row_detail[name] = rowwise[3]
            rounded_rows[name] = rowwise[4]
            rounded_detail[name] = rowwise[5]
            mismatched += rowwise[0]
            rows_note = (f"{rowwise[0]} ({rowwise[1]:.4f} at row {rowwise[2]}){' **differs**' if rowwise[0] else ''}"
                         + (f"; {rowwise[4]} more only as Q8_0's float16 scale rounds them" if rowwise[4] else ""))
        if UNTILED in order:
            # T245: the page puts the value heads back from llama.cpp's order (as llama.cpp itself reads them): a file
            # that has them as Hugging Face does would be read with other heads, however near its values are
            mismatched += 1
            order += " **differs**"
        print(f"| {name} | {TYPE_NAMES.get(info['type'])} | {info['shape']} | {error:.5f} | {near_note} | {order} | {equal} | {rows_note} |")
    if any(rounded_detail.values()):
        # T145: what passes only against a Q8_0 of the original, to be read: an unused piece of a small norm, or not.
        # The pieces are the original's (what the page reads, T136's second stage), or else the GGUF's
        pieces = next(iter(originals.values()), None) or metadata.get("tokenizer.ggml.tokens", [])
        print("\n| tensor | row (id) | piece | error against the original | against the nearest Q8_0 | norm / median |"
              "\n|---|---:|---|---:|---:|---:|")
        for name, rows in rounded_detail.items():
            for detail in rows:
                detail.insert(1, pieces[detail[0]] if detail[0] < len(pieces) else None)  # [row, piece, ...]
                row, piece, against, near, norm = detail
                print(f"| {name} | {row} | {json.dumps(piece, ensure_ascii=False)} | {against:.4f} | {near:.4f} | {norm} |")
            if rounded_rows[name] > len(rows):
                print(f"| {name} | and {rounded_rows[name] - len(rows)} more | | | | |")
    ok = mismatched == 0 and worst < 0.02
    names = sorted(unread)
    unread_note = (f"; {len(names)} tensors are in an order the page's reader does not read ({', '.join(names[:3])}"
                   f"{', ...' if len(names) > 3 else ''})" if names else "")
    print(f"\nworst relative error {worst:.5f}; against the nearest reference {near_worst:.2e} ({len(past_tight)} "
          f"past {TIGHT}); q and k are stored {' and '.join(sorted(orders)) or '(none)'}; {mismatched} mismatches"
          + unread_note + (f"; {len(widened)} tensors are from wider weights than the original's bfloat16" if widened else ""))
    print(json.dumps({"worst": worst, "nearest": near_worst, "past_tight": past_tight, "mismatches": mismatched,
                      "rows": bad_rows, "bad_rows": row_detail, "rounded_rows": rounded_rows,
                      "rounded_detail": rounded_detail, "orders": sorted(orders), "unread_orders": unread, "wider_source": wider_source, "from_wider": len(widened),
                      "rope_freqs_diff": rope_difference, "vocab_diffs": vocab_diffs, "ok": ok}, ensure_ascii=False))
    return ok


def check_logits(a, b, text_file, count):
    from llm import Llama

    def load(out):
        return Llama(np.memmap(f"{out}.bin", dtype=np.uint8, mode="r"), Path(f"{out}.tokenizer.bin").read_bytes(),
                     kernels=None, **json.loads(Path(f"{out}.json").read_text()))

    # One model at a time: without the kernels an int8 model is widened to float32 (SmolLM2 135M: 540 MB each),
    # and two of them side by side took this 6.6 GB machine down twice. The logits of the first are kept
    # (count x vocab_size float32, 59 MB for SmolLM2) and the model is let go before the second is loaded.
    import gc

    def logits_of(out, tokens=None):
        llama = load(out)
        encoded = llama.tokenizer.encode(Path(text_file).read_text())[:count]
        if tokens is not None:
            assert encoded == tokens[1:], "the two tokenize differently"
        tokens = [llama.bos] + encoded
        rows = np.stack([np.asarray(llama.forward(tokens[pos], pos), dtype=np.float32) for pos in range(len(tokens) - 1)])
        del llama
        gc.collect()
        return tokens, rows

    tokens, first = logits_of(a)
    _, second = logits_of(b, tokens)
    largest, agree, nll = 0.0, 0, [0.0, 0.0]
    for pos in range(len(tokens) - 1):
        one, two = first[pos].astype(np.float64), second[pos].astype(np.float64)
        largest = max(largest, float(np.abs(one - two).max()))
        agree += int(one.argmax() == two.argmax())
        for i, logits in enumerate((one, two)):
            shifted = logits - logits.max()
            nll[i] -= shifted[tokens[pos + 1]] - math.log(np.exp(shifted).sum())
    n = len(tokens) - 1
    first_ppl, second_ppl = math.exp(nll[0] / n), math.exp(nll[1] / n)
    # The line T74 is held to (Fable, 2026-09-24): the two int8 differ only by the rounding of the scales
    # (float16 in Q8_0, float32 here), so they must agree on the most likely token 99 times in 100 and be within
    # 0.2% of perplexity. The float32 against int8 of the same model measures 96.3% and 0.6%: a mistake in the
    # reader (a wrong order, a wrong scale) lands far outside this. Only for a model as little bothered by int8: on
    # Pythia 70M and 160M and GPT-2 (int8 costs 1 to 3% there) two int8 of the same quality agree 94.5 to 98.6% of
    # the time and differ by up to 0.2% (T136's third stage, the review): read those against such a rounding again.
    ok = agree / n >= 0.99 and abs(second_ppl / first_ppl - 1) <= 0.002
    print(json.dumps({"a": Path(a).name, "b": Path(b).name, "tokens": n, "largest logit difference": largest,
                      "top-1 agreement": agree / n, "perplexity a": first_ppl, "perplexity b": second_ppl,
                      "within the line": ok}))
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "tensors":
        sys.exit(0 if check_tensors(sys.argv[2], Path(sys.argv[3]), "--original-vocabulary" in sys.argv[4:]) else 1)
    elif sys.argv[1] == "logits":
        sys.exit(0 if check_logits(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 300) else 1)
