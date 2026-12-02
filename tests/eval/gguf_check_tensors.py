# tests/eval/gguf_check_tensors.py (T760): tensor and logit verification split from tests/gguf_check.py.
# gguf_check.py
# The check T74 needs before a GGUF reader is written: a mistake there does not raise, it only makes the text
# worse (the way T72 broke), so what "right" means is fixed first, on a real model, and the reader is held to it.
#
# The GGUF reading here is a reference of its own, written from the format's description and kept apart from
# src/python/llama2_convert.py on purpose: the reader that goes into the page must not share code with what checks it.
#
#   python3 tests/eval/gguf_check.py tensors <model.gguf> <directory of the same model: config.json, model.safetensors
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
#   python3 tests/eval/gguf_check.py logits <out A> <out B> <text file> [tokens = 300]
#       Two converted checkpoints (the <out> of tests/eval/perplexity_prepare.py) on the same text: the largest logit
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
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree import python_folder

sys.path.insert(0, python_folder(HERE.parent.parent))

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


from gguf_check import (
    BLOCK,
    BY_ROW,
    GEMMA2_DEFAULTS,
    GEMMA3_DEFAULTS,
    LLAMA_DEFAULTS,
    ROW_LINE,
    TIGHT,
    compare_vocabulary,
    config_pairs,
    from_wider,
    gemma4_rope_factors,
    large,
    made_from_wider,
    nearest,
    original_name,
    original_vocabularies,
    outside_bfloat16,
    rope_factors,
    row_check,
    row_parts,
    squares,
)
from gguf_check_read import *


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


