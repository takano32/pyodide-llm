// contracts/form.ts (T368.2): what a checkpoint's file cannot say of itself, its form. Types alone: nothing of this
// file is in what a browser gets (it is read with `import type`).
//
// The form is Python's (src/python/engine/layout.py's FORM, with each key's default there): the converter makes it
// (convert/plan.py's checkpoint_form()), a conversion's options and a kept model's manifest carry it, the worker takes it
// from the converter's sink.open() (worker/weights.ts) and hands it on by the same names to forward.ts's footprint()
// and to external_tensors(). tests/worker/worker-sink-check.ts holds these keys to FORM's and follows them to footprint().
//
// A key that is added here is added in layout.py's FORM first (AGENTS.md, 物を足す手順, "ファイルの形式を変える・行を足す").

/** Weight matrix storage dtype matching `engine/dtypes.py`'s `DTYPES`. */
export type Dtype = "float32" | "float16" | "int8" | "int6" | "ternary" | "binary";

/** Qwen3.5 linear-attention (Gated DeltaNet) layer parameters; every `every`-th layer uses full attention, all dims > 0. */
export type Linear = { every: number; key_heads: number; value_heads: number; key_dim: number; value_dim: number; conv: number; norm_gate?: "silu" | "sigmoid" };

/** LFM2 short-convolution layer specification: `layers` has one `"c"`/`"a"` char per layer and `taps >= 1`. */
export type Convolution = { layers: string; taps: number };

/** Walsh-Hadamard rotated basis metadata: transform `block` size (> 0) and per-width sign arrays. */
export type Rotated = { block: number; signs: Record<string, unknown> };

/** Sparse MoE configuration matching `layout.py`'s `MOE`: routed/shared expert counts, `top_k`, and routing options. */
export type Moe = {
  experts: number; top_k: number; shared: number; expert_dim: number; shared_dim: number; norm_topk: boolean;
  router?: "softmax" | "sigmoid"; routed_scaling_factor?: number; expert_norm?: boolean; dense_layers?: number[];
  router_bias?: boolean; expert_bias?: boolean; swiglu_limit?: number; swiglu_alpha?: number; shared_gate?: boolean;
  n_group?: number; topk_group?: number; selection_bias?: boolean;
};

/** DeepSeek Multi-Head Latent Attention (MLA) parameters matching `layout.py`'s `MLA`. */
export type Mla = {
  kv_lora_rank: number; qk_nope_head_dim: number; qk_rope_head_dim: number; v_head_dim: number;
  q_lora_rank?: number | null;
};

/** Qwen Sparse Attention block indexer parameters matching `layout.py`'s `SPARSE_ATTN`. */
export type SparseAttn = { index_heads: number; index_dim: number; block_size: number; top_blocks: number; weights?: boolean };

/** Multi-stream Gated Residual configuration (`streams` and low-rank `rank`) matching `layout.py`'s `GATED_RESIDUAL`. */
export type GatedResidual = { streams: number; rank: number; hyper_connections?: boolean };

/** On-demand OPFS N-gram per-layer embedding (PLE) table specification matching `layout.py`'s `NGRAM_PLE`. */
export type NgramPle = {
  n: number; buckets: number; dim: number; target_layer: number; quant: "int8" | "int4";
  weights?: boolean; layers?: number[]; conv_kernel?: number; embed_dim?: number; proj_dim?: number;
  heads_per_ngram?: number; head_vocab_sizes?: number[]; head_offsets?: number[]; layer_multipliers?: number[];
};

/** Supported model architecture identifier matching keys of `layout.py`'s `LAYOUTS`. */
export type Arch = "llama" | "gpt2" | "neox" | "qwen35" | "lfm2" | "gemma3" | "gemma4" | "spark" | "plamo3" | "gemma2" | "bitnet" | "phi3" | "stablelm" | "lfm3" | "gpt_oss" | "cohere" | "glm4" | "exaone4" | "olmo" | "olmo2" | "olmoe" | "cohere2" | "glm4_moe" | "exaone" | "deepseek_v2" | "deepseek_v3" | "llama4_text" | "rwkv7" | "internlm2" | "internlm3" | "falcon_h1" | "nemotron_h" | "jamba" | "bamba" | "granite_moe_hybrid" | "moonlight" | "kimi_vl" | "ernie4_5" | "ernie4_5_moe" | "seed_oss" | "hunyuan" | "minimax" | "gemma" | "falcon" | "starcoder2" | "baichuan" | "mpt" | "bloom" | "opt" | "arcee" | "apertus" | "dbrx" | "arctic" | "bailing_moe" | "codegen" | "cohere3" | "dots1" | "falcon_mamba" | "glm4_5" | "granite_hybrid" | "grok" | "kimi_k2" | "mamba" | "mamba2" | "persimmon" | "phi" | "phi2" | "plamo2" | "qwen3_next" | "recurrent_gemma" | "rwkv6" | "step3" | "xverse" | "zamba" | "zamba2" | "muse_glimmer";

/** Subset of `Form` carrying stateful-layer parameters (`linear`, `convolution`, and GGUF `tiled` head ordering). */
export type Stateful = Partial<Pick<Form, "linear" | "convolution" | "tiled">>;

/** Complete checkpoint form metadata mirroring `layout.py`'s `FORM`; `null` or `0` disables optional features. */
export type Form = {
  // Qwen2: q, k and v have a bias (and every matrix of a GPT-2)
  bias: boolean;
  arch: Arch;
  // Qwen3: a norm of every head of q and of k
  qk_norm: boolean;
  // the size of a head where it is not dim / heads (T124); 0 where it is
  head_dim: number;
  linear: Linear | null;
  rotated: Rotated | null;
  convolution: Convolution | null;
  // T359: the rows stored otherwise than the file's dtype stores a row of their role, each by its kind's name (a
  // dtype's, or T363 one of llama.cpp's blocks: engine/dtypes.py's KINDS), a stack's layers each by a list of them
  kinds: Record<string, string | string[]> | null;
  // T363: a linear-attention layer's output matrix has its columns in llama.cpp's order of the value heads (the same)
  tiled: boolean | null;
  // T331: the layers whose heads are of a size of their own (a Gemma 4's full-attention layers), and those whose FFN is
  // twice as wide: layout.py's wide_form() and double_form()
  wide: { layers: number[]; head_dim: number; kv_heads?: number; k_eq_v?: boolean } | null;
  double: number[] | null;
  // T330: the layers that read the keys and values of another, and which each reads: layout.py's shared_form()
  kv_shared: { layers: number[]; from: number[] } | null;
  // T329: the width of every layer's input of a table of its own (a Gemma 4's per-layer embedding); 0 where none
  per_layer: number;
  // T836.1: Sparse MoE form parameters; null for dense FFN models
  moe: Moe | null;
  // T3172: DeepSeek Multi-Head Latent Attention (MLA) parameters; null for standard GQA/MHA models
  mla: Mla | null;
  // T837.1.1: Qwen Sparse Attention block Indexer parameters; null for dense attention
  sparse_attn: SparseAttn | null;
  // T838.1: Gated Residuals multi-stream parameters; null for standard single residual stream
  gated_residual: GatedResidual | null;
  // T839.1: N-gram Embedding (PLE) parameters; null where none
  ngram_ple: NgramPle | null;
  // T3007.1: learned per-head attention sinks (f32 [n_heads] per attending layer)
  attn_sinks: boolean;
  // T3062: optional Post-Attention and Post-MLP RMSNorms (GLM-4)
  post_norm: boolean;
};

/** Model initialization/conversion options bag combining `Form` fields, optional `dtype`/`template`, and Python pass-through keys. */
export type Options = Partial<Form> & { dtype?: Dtype; template?: string } & Record<string, unknown>;
