# tests/reference/reference_27b_compare.py (T775): streaming and comparison helpers split from reference_27b.py.
# reference_27b.py
# T238: the engine's own NumPy forward pass (src/python/llm.py's Llama.forward, as it is) over Ternary Bonsai 2
# 27B, whose matrices widened to float32 are 107 GB: the GGUF is read by memory map and a matrix is widened a few
# hundred megabytes at a time, multiplied and let go. What is checked is the engine's computation on the real model:
# the hybrid attention, the rotated basis (T237), the order of the value heads in a GGUF (llama.cpp stores them
# another way where they outnumber the key heads) and how q, its gate and k are stored, against what Prism ML's fork
# of llama.cpp computes (tests/reference/reference_27b_fork.cpp wrote its ids and logits; tests/reference/reference_27b.sh runs both).
#
#   python tests/reference/reference_27b.py <the GGUF> <the directory with fork-<i>.ids, fork-<i>.logits, prompt-<i>.txt>
#
# One pass over the file serves every position of every text: a matrix is widened once and multiplied by all the
# vectors that wait for it (Conductor). The forward pass is the engine's, a position at a time, each in a thread of
# its own that stops where it multiplies by a matrix of the file; the threads run one after the other in the order of
# the positions, so a position finds the state and the keys the one before it left.
#
# The time (the estimate, before any run): one pass widens the 25.6 G weights a token multiplies by (all but the
# embedding) and multiplies them by C vectors, 25.6 G x C multiply-adds: about 25.6e9 / (1e8 values a second of
# NumPy's table look-ups) = 4 to 5 minutes of widening, and with C = 240 vectors 6.1e12 multiply-adds, 2 to 4
# minutes of BLAS on 4 cores. A token by itself would cost the same widening: 5 minutes a token.
# Measured (run 36913721685, Xeon 6973P-C, 4 logical cores): the pass over 256 positions of 11 runs took 257 s, 157 s
# of it widening 26.6 G weights (170 M a second) and 41 s multiplying (165 G multiply-adds a second).
#
# The fork multiplies a ternary matrix by an activation it first rounds to Q8_0 (blocks of 32, a float16 scale,
# int8 values: ggml's vec_dot type of PTQ1_0), and the two small BF16 matrices of a linear-attention layer by one
# rounded to bfloat16. So it is not a float32 reference, and float32 rounding is not the size of the difference: the
# rounding of the activations is (0.07 to 0.19 in a logit on the four texts; its own batch and token-at-a-time paths are
# that far from each other). The runs of this file with a rounding of their own measure it: "float32" (the engine as the page
# will run it without its own rounding of the activations), "as the fork rounds" (the same activations rounded the fork's way
# before every matrix), "as 7 bits round" (the page's int8 weights with relaxed SIMD: matmul_q8r) and "as 8 bits round" (its
# int8 weights without relaxed SIMD: Safari's; and, since T231, its ternary weights in every browser: the ternary kernels take
# the activations signed, in all 8 bits, so this is the run that stands for the 27B on the page), "bfloat16 gates" (float32
# but for the two small matrices).
# Against the fork as it is, the line is three times what that rounding moves the engine (T238). It cannot see an error
# that moves the logits by less, and a few errors of this kind do (one sign of 17408 values moves them by 0.11 to 0.43,
# one of 6144 by 0.16), so
# (T237's review) the fork is also run with float32 activations (tests/reference/reference_27b_patch.py, REPLAY of the tokens of
# the first run): then the engine is 0.003 to 0.008 from it, KL 5e-6 at most, and the line is 0.03 (TIGHT_LINE).
#
# Runs with the engine broken on purpose (the first text only; BREAKS has them, 25) show what the comparison catches: the
# value heads read in the GGUF's order, no signs, no rotation, the embedding's rows not turned back, q and k read as if no
# part of a head were stored in halves (T238's five), and weaker ones: a sign or a few, a block of signs, signs of another
# width, a normalization twice, one layer that reads the model's own basis, the gates that read the rotated one.
# SAVE_LOGITS=<a directory> writes the logits, and the keys and values of the layers that attend, of the runs that stand for
# the page (float32, as 7 bits round, as 8 bits round): the comparison of forward.js's own numbers with them needs no pass
# over the file again (T233; save_run() says the layout).
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree import python_folder

sys.path.insert(0, python_folder(HERE.parent))
sys.path.insert(0, str(HERE))
import gguf_check
import llm
from llama2_convert import gguf_rotated, transformed
from llm import Llama, rotate

PQ2_0, PTQ1_0 = 142, 143
CHUNK = 64 << 20  # the float32 values of a matrix widened at a time (256 MB)


# ------------------------------------------------------------------------------------------- PTQ1_0
# A block of 128 weights in 28 bytes (the fork's ggml/src/ggml-common.h, block_ptq1_0, and dequantize_row_ptq1_0 of
# ggml/src/ggml-quants.c at 88c4bc60; MIT, the rule and no line): qs[24], five ternary digits a byte, then qh[2],
# four a byte, then a float16 scale d. Digit n of a byte b is ((b * 3 ** n mod 256) * 3) >> 8 (0, 1, 2: -d, 0, +d).
# The weights are not in the order of the bytes: of qs's first 16 bytes the digits 0 are weights 0 to 15, the digits
# 1 weights 16 to 31, ... (80 weights), of its last 8 bytes the same (40 weights), of qh's two bytes the same (8).

from reference_27b import LAYERS, ROUNDINGS, Matrix, Rows, Small, Stored, broken_basis, grouped, rows_of


class Streamed(Llama):
    """The engine over a GGUF of a Qwen3.5 (Bonsai 2's Qwen3.8): Llama's own constructor and forward pass, with the
    tensors taken from the GGUF where the engine takes them from its checkpoint. rounding: what the activations are
    rounded to before a matrix (ROUNDINGS); broken: what to compute wrong (BREAKS)."""

    def __init__(self, source, conductor, rounding="float32", broken=""):
        self.source, self.conductor, self.rounding, self.broken = source, conductor, rounding, broken
        metadata, key = source.metadata, lambda name: source.metadata[f"qwen35.{name}"]
        heads, kv_heads, head = key("attention.head_count"), key("attention.head_count_kv"), key("attention.key_length")
        values = key("ssm.time_step_rank")
        linear = {"every": key("full_attention_interval"), "key_heads": key("ssm.group_count"), "value_heads": values,
                  "key_dim": key("ssm.state_size"), "value_dim": key("ssm.inner_size") // values, "conv": key("ssm.conv_kernel")}
        rotated = broken_basis(gguf_rotated(metadata, source.infos, linear["value_heads"] != linear["key_heads"]), broken)
        header = struct.pack("<7i", key("embedding_length"), key("feed_forward_length"), key("block_count"), heads, kv_heads,
                             -len(metadata["tokenizer.ggml.tokens"]), source.positions)
        # float16: the RoPE tables are the engine's own (rope_tables()), not a file's
        super().__init__(header, None, dtype="float16", arch="qwen35", linear=linear, head_dim=head,
                         rotary=key("rope.dimension_count"), rope_theta=float(key("rope.freq_base")),
                         rms_norm_eps=1e-5 if broken == "epsilon 1e-5" else float(f"{key('attention.layer_norm_rms_epsilon'):.6g}"),
                         rotated=rotated,
                         bos=metadata["tokenizer.ggml.bos_token_id"])

    def file_tensors(self, checkpoint, rows, dtype, shared_weights, external):
        """Llama.file_tensors() from a GGUF: the same attributes, the large matrices behind the conductor."""
        source, linear, broken = self.source, self.linear, self.broken
        heads, kv_heads, head, rot = self.n_heads, self.n_kv_heads, self.head_size, self.rotary
        key_heads, value_heads = linear["key_heads"], linear["value_heads"]
        keys = key_heads * linear["key_dim"]
        full = [l for l, (lines, _) in enumerate(self.slots) if not lines]
        lines = [l for l, (kind, _) in enumerate(self.slots) if kind]
        rounding, rounding_small = ROUNDINGS[self.rounding]
        turned_back = lambda x: llm.unrotate(x, self.rotated["signs"][x.size], self.rotated["block"])

        def prepare_for(name, layer):
            """What the matrix of this kind and layer is given of the vector it multiplies: the broken run's change of it
            (a matrix that reads the model's own basis is given the rotated vector turned back), then the rounding."""
            change = None
            if broken == "output normalized twice" and name == "attn_output":
                change = lambda x: x * np.float32(1.0 / math.sqrt(self.rotated["block"]))
            elif broken == "classifier in the model's own basis" and name == "output":
                change = turned_back
            elif broken in LAYERS and LAYERS[broken][0] == layer and name in LAYERS[broken][1]:
                change = turned_back
            if change is None:
                return rounding
            return change if rounding is None else (lambda x: rounding(change(x)))

        small = rounding_small or (lambda x: x)
        if broken == "gates rotated":
            after = small
            small = lambda x: after(llm.rotate(x, self.rotated["signs"][x.size], self.rotated["block"]))
        # the rows of the engine's matrices among the stored ones: q and its gate are one matrix (a head's q, then its
        # gate), and of the part of a head that RoPE turns the halves are stored one after the other (the converter's
        # "heads" transform says which stored row becomes which, here applied to the rows' numbers)
        turned = 0 if broken == "halves" else rot
        index = lambda rows, transform: transformed(np.arange(rows)[:, None], transform, head).reshape(-1)
        q_order, gate_order = index(2 * heads * head, ("heads", 2, 0, heads, turned)), index(2 * heads * head, ("heads", 2, 1, heads, 0))
        k_order = index(kv_heads * head, ("heads", 1, 0, kv_heads, turned))
        norm_order = index(head, ("heads", 1, 0, 1, turned))
        # the value heads: Hugging Face's order from the GGUF's
        same = broken == "tiled"
        head_order = np.arange(value_heads) if same else grouped(key_heads, value_heads)
        v_order = np.arange(value_heads * linear["value_dim"]) if same else grouped(key_heads, value_heads, linear["value_dim"])
        qkv_order = np.concatenate([np.arange(2 * keys), 2 * keys + v_order])

        def stack(name, layers, order=None):
            return [Matrix(self.conductor, source.stored(f"blk.{l}.{name}.weight"), order, prepare_for(name, l)) for l in layers]

        def vectors(name, layers, change=lambda v: v):
            return np.stack([change(source.small(f"blk.{l}.{name}")) for l in layers]).astype(np.float32)

        everything = range(self.n_layers)
        table = source.stored("token_embd.weight")
        self.token_embedding_table = Rows(table, None if broken != "embedding" else (
            lambda row: rotate(row, self.rotated["signs"][self.dim], self.rotated["block"])))
        # (llama.cpp wrote the norms with the 1 the model adds to them, and ssm_a as -exp(A_log): T236)
        self.rms_att_weight = vectors("attn_norm.weight", everything)
        self.wq, self.wg = stack("attn_q", full, q_order), stack("attn_q", full, gate_order)
        self.wk, self.wv, self.wo = stack("attn_k", full, k_order), stack("attn_v", full), stack("attn_output", full)
        self.q_norm = vectors("attn_q_norm.weight", full, lambda v: v[norm_order])
        self.k_norm = vectors("attn_k_norm.weight", full, lambda v: v[norm_order])
        self.bq = self.bk = self.bv = None
        self.wqkv, self.wz = stack("attn_qkv", lines, qkv_order), stack("attn_gate", lines, v_order)
        self.wb = Small(vectors("ssm_beta.weight", lines, lambda w: w[head_order]), small)
        self.wa = Small(vectors("ssm_alpha.weight", lines, lambda w: w[head_order]), small)
        # (channels, taps) in the file; the engine's rows are the taps
        self.conv = vectors("ssm_conv1d.weight", lines, lambda w: w[qkv_order].T)
        self.dt_bias = vectors("ssm_dt.bias", lines, lambda v: v[head_order])
        self.decay = vectors("ssm_a", lines, lambda v: v[head_order])
        self.delta_norm = vectors("ssm_norm.weight", lines)
        # the output matrix reads the heads in Hugging Face's order, as stored (prism.hadamard.gdn_v_grouped)
        self.wout = stack("ssm_out", lines)
        self.rms_ffn_weight = vectors("post_attention_norm.weight", everything)
        self.w1, self.w2, self.w3 = stack("ffn_gate", everything), stack("ffn_down", everything), stack("ffn_up", everything)
        self.rms_final_weight = source.small("output_norm.weight")
        self.wcls = Matrix(self.conductor, source.stored("output.weight"), None, prepare_for("output", 0))


class Source:
    """A GGUF by memory map: its metadata, its matrices as Stored, its small tensors as arrays."""

    def __init__(self, path, positions):
        _, self.metadata, self.infos, self.data, self.base = gguf_check.read_gguf(path)
        self.positions, self.matrices = positions, {}

    def stored(self, name):
        if name not in self.matrices:
            info = self.infos[name]
            rows, width = info["shape"]
            self.matrices[name] = Stored(name, rows, width, lambda first, last: rows_of(info, self.data, self.base, first, last))
        return self.matrices[name]

    def small(self, name):
        info = self.infos[name]
        return np.array(rows_of(info, self.data, self.base, 0, info["shape"][0]), dtype=np.float32)


# ------------------------------------------------------------------------------------------- the comparison
def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    top = x.max()
    return x - (top + np.log(np.exp(x - top).sum()))


def kl_of(ours, theirs):
    """KL(theirs || ours) in nats: how much the distribution the other's logits make is surprised by ours."""
    lt, lo = log_softmax(theirs), log_softmax(ours)
    return float((np.exp(lt) * (lt - lo)).sum())


class Distance:
    """How far a run's logits are from a reference's, over the positions both have: the largest difference of a logit
    (and where), the positions where the largest logit is the same (and, where it is not, how far apart the other's own
    first two are: gaps), the mean and the largest KL."""

    def __init__(self, ours, theirs):
        self.count = min(len(ours), len(theirs))
        self.worst, self.where, self.same, self.close, self.gaps, self.kls = 0.0, 0, 0, [], [], []
        for position in range(self.count):
            a, b = ours[position], theirs[position]
            difference = float(np.max(np.abs(a - b)))
            if difference > self.worst:
                self.worst, self.where = difference, position
            if int(np.argmax(a)) == int(np.argmax(b)):
                self.same += 1
            else:
                first, second = np.sort(b)[-1], np.sort(b)[-2]
                self.gaps.append(float(first - second))
                self.close.append(f"position {position}: its first two are {first - second:.4f} apart")
            self.kls.append(kl_of(a, b))

    @property
    def kl(self):
        return float(np.mean(self.kls)) if self.kls else 0.0

    @property
    def kl_worst(self):
        return float(np.max(self.kls)) if self.kls else 0.0


def compare(name, ours, theirs, wrote=None):
    """One line: the largest difference of the logits over the positions, the positions with the same largest logit,
    and, where that differs, by how much the other's own first two differ there; and the KL, mean and largest."""
    distance = Distance(ours, theirs)
    line = (f"reference: {name}: largest difference {distance.worst:.4f} (at position {distance.where}), the same largest "
            f"logit at {distance.same} of {distance.count} positions, KL {distance.kl:.2e} on average and {distance.kl_worst:.2e} at most")
    if distance.close:
        line += " (" + "; ".join(distance.close[:4]) + (" ..." if len(distance.close) > 4 else "") + ")"
    if wrote is not None:
        line += f", {wrote}"
    print(line, flush=True)
    return distance


def save_run(saved, index, name, model, rows):
    """What a run leaves for the comparison of the page's forward pass with it (T233), in <saved>/engine-<text>-<the
    run's name>.{logits,keys,values}, float32: the logits, a row for every position; and the keys and values of the
    layers that attend, in the layout of forward.js's keysAndValues(): [layers][positions][kv heads x head size]. A key
    or a value of a layer is a function of everything below it, so these hold forward.js to the run where the noise is
    float32's (the order of the sums) and not an activation's rounding step (the logits')."""
    stem = Path(saved) / f"engine-{index}-{name.replace(' ', '-')}"
    np.asarray(rows, dtype=np.float32).tofile(f"{stem}.logits")
    for kind, cache in (("keys", model.key_cache), ("values", model.value_cache)):
        np.ascontiguousarray(cache[:, :, :len(rows)].transpose(0, 2, 1, 3), dtype=np.float32).tofile(f"{stem}.{kind}")


def rows_of_file(path, vocab):
    return np.fromfile(path, dtype=np.float32).reshape(-1, vocab) if path.exists() else None


