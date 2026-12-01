export const NAN_MODELS = ["synthetic", "synthetic-qwen3", "synthetic-gpt2"];
export const NAN_CHOICES = { all: { models: "all", weights: true }, "made-up": { models: "made-up", weights: true }, small: { models: NAN_MODELS, weights: false },
  none: { models: [], weights: false } };
// T153: the made-up models of another form (see above). Three layers: a layer's vectors are read at l × their size,
// which a second layer alone would not tell from 0 + size
// T334.1: a Gemma 4's form (heads of 32, the wide ones' 64, one of keys and values: rows of whole groups of 32; dim 64, hidden 128)
export const GEMMA4 = { arch: "gemma4", head_dim: 32, wide: { layers: [2, 5], head_dim: 64 }, kv_shared: { layers: [4, 5], from: [3, 2] }, double: [4, 5], per_layer: 32 };
export const GEMMA4_LOCAL = { layers: [0, 1, 3], window: 64, rope_theta: 100 };
// T334.4 (T334.1's review): the E2B's form (google/gemma-4-E2B-it's config.json) with dim and hidden small: 35 layers,
// every fifth from the fifth (4, 9 ... 34) attending every position with heads of 512, a quarter of them turned, the
// others local in a window of 512 with heads of 256, one head of keys and values; the last 20 reading the keys and
// values of the last layer of their kind before them (13 or 14) and of an FFN twice as wide; an input of every layer of
// 256; a context of 4096. 4 heads where the E2B has 8: NumPy's answer (gpu-check makes four) of 560 tokens took 27 s
// natively with 4, of 600 tokens with 8 59 s (.tmp's run, a1-free), and Pyodide's is slower
export const E2B_WIDE = [4, 9, 14, 19, 24, 29, 34], E2B_SHARED = Array.from({ length: 20 }, (_, i) => 15 + i);
export const GEMMA4_E2B = { arch: "gemma4", head_dim: 256, wide: { layers: E2B_WIDE, head_dim: 512 },
  kv_shared: { layers: E2B_SHARED, from: E2B_SHARED.map((l) => (E2B_WIDE.includes(l) ? 14 : 13)) }, double: E2B_SHARED, per_layer: 256 };
export const E2B_LOCAL = { layers: Array.from({ length: 35 }, (_, l) => l).filter((l) => !E2B_WIDE.includes(l)), window: 512, rope_theta: 100 };
export const TERNARY = { dim: 128, hidden: 384, layers: 3, heads: 8, kv_heads: 4, qk_norm: true, head_dim: 32, dtype: "ternary" };
export const TERNARY_OPTIONS = { dtype: "ternary", qk_norm: true, head_dim: 32, rms_norm_eps: 0.5 };
// T634.3: the 1-bit Bonsai's form, a Qwen3 of binary weights (one bit a weight, every group of 128 the signs of its
// values times a scale), which the GPU takes as ternary's codes (spread as they go up: gpu/packings.ts) and multiplies by
// ternary's shaders
export const BINARY = { ...TERNARY, dtype: "binary" };
export const BINARY_OPTIONS = { ...TERNARY_OPTIONS, dtype: "binary" };
// T271.1: a rotated basis (T237) as the options carry one: its block, and the signs of each width a matrix reads as
// llm.sign_bits() writes them (a bit a value, 1 for -1, the first value the highest bit of the first byte, in
// hexadecimal), here drawn from a seed (a simple generator: what matters is that they are not all one sign)
export const signBits = (width: number, seed: number) => {
  let state = seed;
  return Array.from({ length: width / 8 }, () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return ((state >> 8) & 255).toString(16).padStart(2, "0");
  }).join("");
};
export const rotatedBasis = (block: number, widths: number[]) => ({ block, signs: Object.fromEntries(widths.map((width, i) => [String(width), signBits(width, 7 + i)])) });
// (TERNARY's widths: dim 128, the attention's output 8 heads of 32, the FFN's 384; blocks of 64, two to six a row)
export const ROTATED = rotatedBasis(64, [128, 256, 384]);
// (the untied one's: dim 256, the attention's output 256, the FFN's 1152; blocks of 128, nine of the FFN's)
export const ROTATED_UNTIED = rotatedBasis(128, [256, 1152]);
// (T271.1's review: blocks of 1024 as the 27B's, which the two above do not reach: a thread's second turn over a block's
// values and over its pairs, and 32 threads quantizing. dim 1024, the attention's output 8 heads of 128, the FFN's 2048)
export const ROTATED_1024 = rotatedBasis(1024, [1024, 2048]);
export const QWEN35_LINEAR = { every: 2, key_heads: 2, value_heads: 6, key_dim: 32, value_dim: 64, conv: 4 };
// (T574: the 27B's linear layers in its blocks of 1024: three value heads to a key head, of 128 each, so that z's gate
// is three blocks wide (the 27B's six), and the FFN two; dim 1024, the attention's output 8 heads of 128)
export const QWEN35_LINEAR_1024 = { every: 2, key_heads: 8, value_heads: 24, key_dim: 128, value_dim: 128, conv: 4 };
export const ROTATED_QWEN35_1024 = rotatedBasis(1024, [1024, 2048, 3072]);
// (T547.2.3: the matrices kept as Q4_K blocks; the others are int8)
export const Q4K_KINDS = { wq: "Q4_K", wk: "Q4_K", wo: "Q4_K", w1: "Q4_K", w2: "Q4_K", w3: "Q4_K" };
export const LFM2_Q4K_KINDS = { wq: "Q4_K", wk: "Q4_K", win: "Q4_K", wout: "Q4_K", w1: "Q4_K", w3: "Q4_K" };
// (T547.3.1: a stack's layers each of a packing of its own, as Saluki's are: int8 and Q4_K by layer, every matrix's
// layers of both, and in a layer q, k and v, gate and up of two packings)
export const Q4K_LAYERS = { wq: ["Q4_K", "int8", "Q4_K"], wk: ["int8", "Q4_K", "Q4_K"], wv: ["int8", "int8", "Q4_K"], wo: ["Q4_K", "Q4_K", "int8"],
  w1: ["int8", "Q4_K", "int8"], w2: ["Q4_K", "int8", "Q4_K"], w3: ["Q4_K", "Q4_K", "int8"] };
// (T547.3.2's review: whole stacks of two packings in a layer, apart where they differ: q and k apart with gate and up
// one; q and k one with v, gate and up apart)
export const Q4K_QK_APART = { wq: "Q4_K", wk: "int8", wv: "int8", wo: "Q4_K", w1: "Q4_K", w2: "Q4_K", w3: "Q4_K" };
export const Q4K_UP_APART = { wq: "Q4_K", wk: "Q4_K", wo: "Q4_K", w1: "Q4_K", w2: "Q4_K" };
// (T547.3.3: Q2_K's blocks, every matrix but v; and stacks of the three packings by layer, Saluki's way)
// (the review: v of Q2_K too, so that q, k and v are one matrix of blocks and a token's Q2_K text writes them turned)
export const Q2K_KINDS = { wq: "Q2_K", wk: "Q2_K", wv: "Q2_K", wo: "Q2_K", w1: "Q2_K", w2: "Q2_K", w3: "Q2_K" };
export const BLOCK_LAYERS = { wq: ["Q2_K", "Q4_K", "int8"], wk: ["Q4_K", "Q2_K", "Q2_K"], wv: ["int8", "Q2_K", "Q4_K"], wo: ["Q2_K", "int8", "Q4_K"],
  w1: ["Q4_K", "Q2_K", "int8"], w2: ["Q2_K", "Q2_K", "Q4_K"], w3: ["Q2_K", "int8", "Q2_K"] };
// (T547.3.4: the IQ2 types, which read the codebooks: q, k and v one of IQ2_XS, gate and up one of IQ2_S, o and down
// IQ2_XXS; and stacks of them by layer with the K types and int8)
export const IQ2_KINDS = { wq: "IQ2_XS", wk: "IQ2_XS", wv: "IQ2_XS", wo: "IQ2_XXS", w1: "IQ2_S", w2: "IQ2_XXS", w3: "IQ2_S" };
export const IQ2_LAYERS = { wq: ["IQ2_XXS", "Q4_K", "IQ2_S"], wk: ["IQ2_XS", "IQ2_XXS", "int8"], wv: ["IQ2_S", "Q2_K", "IQ2_XXS"], wo: ["IQ2_XXS", "IQ2_XS", "Q2_K"],
  w1: ["IQ2_S", "int8", "IQ2_XXS"], w2: ["IQ2_XXS", "IQ2_S", "IQ2_XS"], w3: ["IQ2_XS", "IQ2_XXS", "IQ2_S"] };
// (T547.3.5: the rest of Saluki's types: q, k and v one of IQ3_XXS, o IQ3_S, gate and up one of IQ4_XS, down IQ1_S; and
// stacks of all ten by layer with int8, as Saluki's stacks have them, IQ1_M among them)
export const IQ_REST_KINDS = { wq: "IQ3_XXS", wk: "IQ3_XXS", wv: "IQ3_XXS", wo: "IQ3_S", w1: "IQ4_XS", w2: "IQ1_S", w3: "IQ4_XS" };
export const SALUKI_LAYERS = { wq: ["IQ1_M", "IQ3_S", "Q2_K"], wk: ["IQ4_XS", "IQ1_S", "IQ3_XXS"], wv: ["IQ3_S", "Q4_K", "IQ2_S"], wo: ["IQ1_S", "IQ2_XS", "IQ1_M"],
  w1: ["IQ3_XXS", "IQ2_XXS", "IQ4_XS"], w2: ["IQ2_XXS", "IQ1_M", "IQ3_S"], w3: ["IQ2_S", "int8", "IQ1_S"] };
// (T547.3.6: and Saluki's tables, the embedding IQ1_M and the classifier apart IQ3_S, which a token's step reads)
export const SALUKI_TABLES = { ...SALUKI_LAYERS, token_embedding_table: "IQ1_M", wcls: "IQ3_S" };
// (T547.3.7: Saluki's form, small: a Qwen3.5 of four layers, linear and full in turn, every matrix's layers of types of
// their own (its linear-attention layers' q, k and v as one, z, and their output; its full-attention layers' q, gate, k,
// v and o), and its tables IQ1_M and IQ3_S: every row whole blocks of 256 (value heads of 8 × 64: z's 512 and its
// output's input)
export const SALUKI_LINEAR = { every: 2, key_heads: 2, value_heads: 8, key_dim: 64, value_dim: 64, conv: 4 };
export const SALUKI_KINDS = { wq: ["IQ2_XXS", "Q2_K"], wg: ["Q2_K", "IQ2_XXS"], wk: ["IQ3_S", "IQ4_XS"], wv: ["IQ3_XXS", "Q4_K"], wo: ["IQ3_S", "IQ1_M"],
  wqkv: ["IQ2_XS", "IQ1_S"], wz: ["IQ1_M", "Q2_K"], wout: ["IQ2_S", "IQ3_XXS"], w1: ["IQ2_XXS", "IQ1_S", "Q2_K", "IQ2_S"],
  w2: ["IQ2_XXS", "IQ3_S", "IQ1_M", "IQ4_XS"], w3: ["IQ2_S", "IQ2_XS", "IQ1_S", "IQ3_XXS"], token_embedding_table: "IQ1_M", wcls: "IQ3_S" };
// (the review: and an LFM2's, whose stacks of a kind's layers are by their places among that kind's: two attending
// layers' q and k, four convolution layers' matrices in and out)
export const LFM2_Q4K_LAYERS = { wq: ["int8", "Q4_K"], wk: ["Q4_K", "int8"], win: ["Q4_K", "int8", "int8", "Q4_K"], wout: ["int8", "Q4_K", "Q4_K", "int8"],
  w1: ["Q4_K", "int8", "Q4_K", "int8", "Q4_K", "int8"], w3: ["int8", "int8", "Q4_K", "Q4_K", "int8", "Q4_K"] };
// (a place's state: value heads × key dim × value dim floats)
export const QWEN35_STATE = 6 * 32 * 64 * 4;

// T775: second half of GPU check models split from tests/gpu-check/models.ts
export const SYNTHETIC_MORE = {
"synthetic-iq2": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: IQ2_KINDS, valued: true }, { kinds: IQ2_KINDS }],
  "synthetic-iq2-layers": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: IQ2_LAYERS, valued: true }, { kinds: IQ2_LAYERS }],
  "synthetic-iq-rest": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: IQ_REST_KINDS, valued: true }, { kinds: IQ_REST_KINDS }],
  "synthetic-saluki-layers": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: SALUKI_LAYERS, valued: true }, { kinds: SALUKI_LAYERS }],
  "synthetic-saluki-tables": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, vocab: -320, kinds: SALUKI_TABLES, valued: true }, { kinds: SALUKI_TABLES }],
  // (the review: a tied table of a K type, which binds nothing at 1; and an int8 embedding beside a classifier of Q2_K,
  // in pieces of a third of the table: a piece's rows from its first)
  // (calm, seed 1: of 0.3 N the tied table makes a model whose 8-bit inputs alone move NumPy's logits by a KL of 6e-2, the
  // CPU's as much, and the GPU's steps part from NumPy's float32 by up to 1.78 in log-probability (runs 40127394392 and
  // 40127682362, seeds 0 and 3); calm of seed 0, three of the min-p's set of NumPy's lie on its line (run 40128078000);
  // calm of seeds 1 and 2 and 0.3 N of seed 4 pass every check (run 40128329974))
  "synthetic-q4k-tied": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: { ...Q4K_KINDS, token_embedding_table: "Q4_K" }, valued: true, calm: true, seed: 1 },
    { kinds: { ...Q4K_KINDS, token_embedding_table: "Q4_K" } }],
  "synthetic-q4k-tables": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, vocab: -320, kinds: { ...Q4K_KINDS, token_embedding_table: "Q4_K", wcls: "Q4_K" }, valued: true },
    { kinds: { ...Q4K_KINDS, token_embedding_table: "Q4_K", wcls: "Q4_K" } }],
  "synthetic-q2k-classifier": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, vocab: -320, kinds: { ...Q2K_KINDS, wcls: "Q2_K" }, valued: true },
    { kinds: { ...Q2K_KINDS, wcls: "Q2_K" } }],
  "synthetic-saluki": [{ dim: 256, hidden: 768, layers: 4, heads: 8, kv_heads: 2, head_dim: 32, vocab: -320, arch: "qwen35", linear: SALUKI_LINEAR, kinds: SALUKI_KINDS, valued: true },
    { arch: "qwen35", head_dim: 32, rotary: 8, linear: SALUKI_LINEAR, kinds: SALUKI_KINDS }],
  "synthetic-q4k-qk-apart": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: Q4K_QK_APART, valued: true }, { kinds: Q4K_QK_APART }],
  "synthetic-q4k-up-apart": [{ dim: 256, hidden: 768, layers: 3, heads: 4, kv_heads: 2, kinds: Q4K_UP_APART, valued: true }, { kinds: Q4K_UP_APART }],
  "synthetic-lfm2-q4k-layers": [{ dim: 256, hidden: 768, layers: 6, heads: 4, kv_heads: 2, arch: "lfm2", convolution: { layers: "ccacac", taps: 3 }, kinds: LFM2_Q4K_LAYERS, valued: true },
    { arch: "lfm2", convolution: { layers: "ccacac", taps: 3 }, kinds: LFM2_Q4K_LAYERS }],
  "synthetic-lfm2-q4k": [{ dim: 256, hidden: 768, layers: 6, heads: 4, kv_heads: 2, arch: "lfm2", convolution: { layers: "ccacac", taps: 3 }, kinds: LFM2_Q4K_KINDS, valued: true },
    { arch: "lfm2", convolution: { layers: "ccacac", taps: 3 }, kinds: LFM2_Q4K_KINDS }],
  "synthetic-gpt2": [{ layers: 3, kv_heads: 4, arch: "gpt2", outliers: 8 }, { arch: "gpt2" }],
  "synthetic-neox": [{ layers: 3, kv_heads: 4, arch: "neox" }, { arch: "neox", rotary: 4, parallel_residual: true }],
  "synthetic-neox-256": [{ dim: 512, hidden: 1024, layers: 3, heads: 2, kv_heads: 2, arch: "neox" }, { arch: "neox", rotary: 64, parallel_residual: true }],
  // T226's review (calm: see above): a vector read from the wrong layer is far from NumPy's on the packed shaders too
  "synthetic-gpt2-calm": [{ layers: 3, kv_heads: 4, arch: "gpt2", outliers: 8, calm: true }, { arch: "gpt2" }],
  "synthetic-qwen-calm": [{ layers: 3, bias: true, qk_norm: true, head_dim: 32, calm: true }, { bias: true, qk_norm: true, head_dim: 32, rms_norm_eps: 0.5 }],
  // T155: [form, options, the run's: the GPU's pieces, a 64-bit memory]
  "synthetic-6bit": [{ dim: 128, hidden: 320, layers: 3, dtype: "int6" }, { dtype: "int6" }, { force: { pieceBytes: 20480 } }],
  "synthetic-wide": [{ dim: 128, hidden: 320, layers: 3 }, {}, { force: { pieceBytes: 20480 }, wide: true }],
  // T232: ternary weights, in Ternary Bonsai's form (see above)
  "synthetic-ternary": [{ ...TERNARY, outliers: 8 }, TERNARY_OPTIONS],
  "synthetic-ternary-calm": [{ ...TERNARY, calm: true }, TERNARY_OPTIONS],
  "synthetic-ternary-wide": [TERNARY, TERNARY_OPTIONS, { force: { pieceBytes: 8192 }, wide: true }],
  // the review of T232: what the three above cannot tell. Their dim is 128, one group of 128 a row, so the scale of the
  // wrong group of a row, or of a row's stride (n / 128 scales a row: 1 there), in the embedding's shaders and the outlier
  // columns' read the same scale as the right one (mutants of TERNARY_COLUMNS' `channel / 128u` and of the embedding's group
  // passed all three; only the real 1.7B on Dawn, by hand, would catch them); every model is tied, where the 8B's
  // embedding and classifier are two tables (a ternary one each, the embedding on EMBED_TERNARY); and no row is more
  // than 12 groups of the vector's 32, so a token's matrix loops once (32 groups a pass) where the real ones loop 2 to 6
  // times, and a scale indexed by the thread's own column and not by the pass's reads the same. Here: dim 256 (two groups
  // a row, as wo's 256), the classifier apart (vocab -320), eight outlier channels at 0, 37, ... 259 mod 256 (some in each
  // group), a hidden size of 1152 (w2's rows are 9 groups of 128, 36 of 32: a second pass of 4), and calm (T226's review),
  // so that the packed lines also show a layer's weights read from another layer
  "synthetic-ternary-untied": [{ ...TERNARY, dim: 256, hidden: 1152, vocab: -320, outliers: 8, spread: 37, calm: true }, TERNARY_OPTIONS],
  // T634.3: binary weights as the 1-bit Bonsai's (above): tied with outlier channels, and the review's untied form of
  // the ternary ones (two groups a row, a classifier and an embedding apart, a token's matrix looping twice), each also on
  // the GPU alone, whose checkpoint's bits go up as they come
  "synthetic-binary": [{ ...BINARY, outliers: 8 }, BINARY_OPTIONS],
  "synthetic-binary-untied": [{ ...BINARY, dim: 256, hidden: 1152, vocab: -320, outliers: 8, spread: 37, calm: true }, BINARY_OPTIONS],
  // T271.1: the same in a rotated basis, as Ternary Bonsai 2 27B's file is (T237): every matrix reads R of its input, which
  // the GPU turns as it quantizes it (ROTATE_QUANTIZE), and a token's embedded row is turned back (UNROTATE). No outlier
  // channels (the CPU uses none in a rotated basis). The first: several blocks to a row; the second: a classifier apart,
  // and an FFN of nine blocks
  "synthetic-ternary-rotated": [{ ...TERNARY, rotated: ROTATED }, { ...TERNARY_OPTIONS, rotated: ROTATED }],
  "synthetic-ternary-rotated-untied": [{ ...TERNARY, dim: 256, hidden: 1152, vocab: -320, spread: 37, calm: true, rotated: ROTATED_UNTIED },
    { ...TERNARY_OPTIONS, rotated: ROTATED_UNTIED }],
  "synthetic-ternary-rotated-1024": [{ ...TERNARY, dim: 1024, hidden: 2048, layers: 2, head_dim: 128, rotated: ROTATED_1024 },
    { ...TERNARY_OPTIONS, head_dim: 128, rotated: ROTATED_1024 }] 
};
