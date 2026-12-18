// T775: second half of checks split from tests/contracts/plan-keys-check.ts
// plan-keys-check.ts (T357)
// The two plans that cross a line as plain objects, held to both of their ends: a key one side writes and the other
// never reads, or reads and is never written, is said. Nothing else holds them: a key that is not there is undefined
// without a word (`plan.rotary` spelled otherwise turns whole heads). T375.2: the tests that run forward.js alone are
// handed Python's own plan (tests/lib/plans.ts's planOf(), with a check's few settings over it: held to Python's keys
// here), and /benchmark/'s made-up model's, which scripts/python_facts.py writes at build time (T628.5; src/runtime/benchmark/madeup.ts,
// which runs without Pyodide), is held here to the plan Python makes for the same header, value by value.
//
//   1. Python -> forward.js: the plan Llama(backend=) hands start() (src/python/engine/external.py's ExternalForward), as
//      Python builds it for one made-up model of every layout and dtype (tests/lib/engine_plans.py, the native Python):
//      its keys, the names of its tensors, each tensor's keys, the names of its derived tables. Against what
//      src/runtime/forward.js and src/runtime/forward/*.js read, by their syntax trees: `plan.<key>` and what is taken out of
//      `plan`; the names handed to matrix() and floats() and read off `T` (plan.tensors); the properties read off a
//      tensor (`t.<key>`, `T.<name>.<key>`, `tensors[...]`).
//   2. forward.js -> the GPU's worker: the plan of { type: "start" } (src/runtime/forward/gpuside.js's literal) and of
//      { type: "open" } (src/runtime/forward/alone.js's gpuOnlyPlan()), with what they hold one level down where that is
//      written as a literal (tokens, words, vectors, tables; a vector is read by its name as a property or in a text). Against what src/runtime/gpu.js and src/runtime/gpu/*.js read of
//      `plan` and of anything's `.plan`. Both ends by their syntax trees: the worker runs only where there is a GPU.
//      (force and remembered come from the worker and the page, and matrices is keyed by the tensors' names: their
//      insides are not looked at.)
//
//   node tests/contracts/plan-keys-check.ts          (PYTHON=.venv/bin/python; a few seconds, no Pyodide, no kernels)
//
// What it does not see: a key read under a computed name (`plan[name]`), a plan passed on under another name than
// `plan`, and whether a value is what the reader takes it for. Exit 1 on a key with one end only.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { plans as plansFor } from "../lib/plans.ts";
import { runtimeUrl } from "../tree.ts";
import { contract, posted, told } from "./contracts.ts";
import { root, failed, ok, wrong, sorted, held, typedAs, treesOf, folder, walk, member, taken, literalKeys, functionNamed, returned } from "./plan-keys-shared.ts";

export async function runMore() {
{
  const LINEAR = { every: 4, key_heads: 2, value_heads: 4, key_dim: 64, value_dim: 128, conv: 4 };
  const BLOCKS = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS", "MXFP4"];
  const families = [
    { name: "llama", header: [256, 768, 4, 8, 8, -2048, 320], form: {}, more: { outliers: true, unturned: [1, 3] } },
    { name: "qwen2 and qwen3", header: [256, 768, 4, 4, 2, 2048, 320], form: { bias: true, qk_norm: true, head_dim: 128 }, more: {} },
    { name: "llama, rotated", header: [256, 768, 4, 8, 8, 2048, 320], form: { rotated: true }, more: {} },
    { name: "llama, moe", header: [256, 768, 4, 8, 8, -2048, 320], form: { moe: { experts: 4, top_k: 2, shared: 1, expert_dim: 128, shared_dim: 128, norm_topk: true, router_bias: true, expert_bias: true, shared_gate: true, swiglu_limit: 7.0 } }, more: {} },
    { name: "llama, attn_sinks", header: [256, 768, 4, 8, 8, -2048, 320], form: { attn_sinks: true }, more: {} },
    { name: "qwen4, hyper-connections", header: [256, 768, 4, 8, 8, -2048, 320], form: { moe: { experts: 4, top_k: 2, shared: 1, expert_dim: 128, shared_dim: 128, shared_gate: true }, gated_residual: { streams: 4, rank: 256, hyper_connections: true } }, more: {} },
    { name: "gpt2", header: [256, 1024, 3, 8, 8, 2048, 320], form: { arch: "gpt2" }, more: {} },
    { name: "neox", header: [256, 1024, 3, 8, 8, -2048, 320], form: { arch: "neox" }, more: { rotary: 8, parallel_residual: true } },
    { name: "qwen35", header: [256, 768, 8, 4, 2, 2048, 320], form: { arch: "qwen35", head_dim: 128, linear: LINEAR, rotated: true }, more: { rotary: 32 } },
    { name: "lfm2", header: [256, 768, 8, 8, 4, -2048, 320], form: { arch: "lfm2", convolution: { layers: "ccaccaca", taps: 3 } }, more: {} },
    { name: "gemma3", header: [256, 768, 6, 4, 1, 2048, 320], form: { arch: "gemma3", head_dim: 128 },
      more: { local: { layers: [0, 1, 2, 3, 4], window: 96, rope_theta: 10000 } } },
    // T331: a Gemma 4: heads of 128 in two of its layers (the full-attention ones), an FFN twice as wide in its last three
    // (T330.2: which read others' keys and values; T329.2: and an embedding of every layer of 128 values: ternary rows are whole groups of 128)
    { name: "gemma4", header: [256, 768, 6, 4, 1, 2048, 320], form: { arch: "gemma4", head_dim: 64, wide: { layers: [2, 5], head_dim: 128 }, double: [3, 4, 5],
      kv_shared: { layers: [4, 5], from: [3, 2] }, per_layer: 128 },
      more: { local: { layers: [0, 1, 3, 4], window: 96, rope_theta: 10000 }, rotary: 32, softcap: 30 } },
    // T332: Gemma 4 12B (gemma4_unified): 4 sliding KV heads, 1 wide KV head, k_eq_v on full-attention layers
    { name: "gemma4 unified", header: [256, 768, 6, 4, 4, 2048, 320], form: { arch: "gemma4", head_dim: 64, wide: { layers: [2, 5], head_dim: 128, kv_heads: 1, k_eq_v: true } },
      more: { local: { layers: [0, 1, 3, 4], window: 96, rope_theta: 10000 }, rotary: 32, softcap: 30 } },
    // T342: a Spark-X2.5: three local layers that turn their whole heads, one that turns a quarter of its own, a gate of
    // every head's output and the exact GELU
    { name: "spark", header: [256, 768, 4, 4, 2, 2048, 320], form: { arch: "spark", head_dim: 128 },
      more: { local: { layers: [0, 1, 2], window: 96, rope_theta: 10000 }, rotary: 32 } },
    // T649.2: a PLaMo 3: a Gemma 3's layers with a SiLU in the gate, one key head, yarn in the layers that attend all
    { name: "plamo3", header: [256, 768, 8, 4, 1, -2048, 320], form: { arch: "plamo3", head_dim: 128 },
      more: { local: { layers: [0, 1, 2, 3, 4, 5, 6], window: 96, rope_theta: 10000 },
        rope_scaling: { rope_type: "yarn", factor: 256, original_max_position_embeddings: 64, beta_fast: 32, beta_slow: 1, truncate: false } } },
    // T612: a Gemma 2: a Gemma 3 without the norms of the heads, one local layer of two, its scores and logits capped
    { name: "gemma2", header: [256, 768, 4, 4, 2, 2048, 320], form: { arch: "gemma2", head_dim: 128 },
      more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 }, softcap: 30, score_softcap: 50 } },
    // T283: a BitNet b1.58: a Llama's layers, a norm in front of wo and one in front of w2, the square of a ReLU
    { name: "bitnet", header: [256, 768, 4, 4, 2, 2048, 320], form: { arch: "bitnet", head_dim: 128 }, more: {} },
    // T258: a Phi-3: a Llama's layers whose RoPE turns the first values of each head (Phi-4 mini's three quarters)
    { name: "phi3", header: [256, 768, 4, 4, 2, 2048, 320], form: { arch: "phi3" }, more: { rotary: 48 } },
    { name: "stablelm", header: [256, 768, 4, 4, 4, 2048, 320], form: { arch: "stablelm", bias: true }, more: { rotary: 16 } },
    { name: "lfm3", header: [256, 768, 8, 8, 4, -2048, 320], form: { arch: "lfm3", convolution: { layers: "ccaccaca", taps: 3 } }, more: { local: { layers: [2, 5], window: 96, rope_theta: 10000 }, rotary: 16 } },
    { name: "gpt_oss", header: [256, 256, 4, 4, 2, -2048, 320], form: { arch: "gpt_oss", bias: true, head_dim: 64, attn_sinks: true, moe: { experts: 4, top_k: 2, shared: 0, expert_dim: 256, shared_dim: 0, norm_topk: true, router_bias: true, expert_bias: true, swiglu_limit: 7.0 } }, more: { local: { layers: [0, 2], window: 128, rope_theta: 150000 } } },
    // T363.5: a Qwen3.5 whose matrices are llama.cpp's blocks, a type for each layer of a stack (every type some
    // layer's), the embedding and the classifier each of one, and its output matrix in llama.cpp's order
    { name: "qwen35, of llama.cpp's blocks", header: [256, 768, 8, 4, 2, -2048, 320], more: { rotary: 32 },
      form: { arch: "qwen35", head_dim: 128, linear: LINEAR, tiled: true,
        kinds: { ...Object.fromEntries(Object.entries({ wq: 2, wg: 2, wk: 2, wv: 2, wo: 2, wqkv: 6, wz: 6, wout: 6, w1: 8, w2: 8, w3: 8 })
          .map(([stack, layers], at) => [stack, Array.from({ length: layers }, (_, l) => BLOCKS[(at + 3 * l) % BLOCKS.length])])), token_embedding_table: "IQ1_M", wcls: "IQ3_S" } } },
    { name: "qwen35, sparse indexer + ngram ple", header: [256, 768, 8, 4, 2, -2048, 320], more: { rotary: 32 },
      form: { arch: "qwen35", head_dim: 128, linear: { ...LINEAR, norm_gate: "sigmoid" },
        sparse_attn: { index_heads: 4, index_dim: 32, block_size: 4, top_blocks: 16, weights: true },
        ngram_ple: { n: 3, buckets: 32, dim: 256, embed_dim: 64, target_layer: 1, layers: [1], conv_kernel: 4, quant: "int8", weights: true } } },
    // T3089: remaining layouts from T3079/T3080/T3081 (all 53 LAYOUTS held to Python's plans)
    { name: "cohere", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "cohere" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 }, logit_scale: 0.0625 } },
    { name: "glm4", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "glm4" }, more: { rotary: 16 } },
    { name: "exaone4", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "exaone4" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 } } },
    { name: "olmo", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "olmo" }, more: { clip_qkv: 8.0 } },
    { name: "olmo2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "olmo2" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 } } },
    { name: "olmoe", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "olmoe" }, more: { clip_qkv: 8.0 } },
    { name: "cohere2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "cohere2" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 }, logit_scale: 0.0625 } },
    { name: "glm4_moe", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "glm4_moe" }, more: { rotary: 16 } },
    { name: "exaone", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "exaone" }, more: {} },
    { name: "deepseek_v2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "deepseek_v2" }, more: { rotary: 16 } },
    { name: "deepseek_v3", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "deepseek_v3" }, more: { rotary: 16 } },
    { name: "llama4_text", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "llama4_text" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 } } },
    { name: "rwkv7", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "rwkv7" }, more: {} },
    { name: "internlm2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "internlm2" }, more: {} },
    { name: "internlm3", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "internlm3" }, more: {} },
    { name: "falcon_h1", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "falcon_h1" }, more: {} },
    { name: "nemotron_h", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "nemotron_h" }, more: {} },
    { name: "jamba", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "jamba" }, more: {} },
    { name: "bamba", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "bamba" }, more: { rotary: 16 } },
    { name: "granite_moe_hybrid", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "granite_moe_hybrid" }, more: {} },
    { name: "moonlight", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "moonlight" }, more: { rotary: 16 } },
    { name: "kimi_vl", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "kimi_vl" }, more: { rotary: 16 } },
    { name: "ernie4_5", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "ernie4_5" }, more: {} },
    { name: "ernie4_5_moe", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "ernie4_5_moe" }, more: {} },
    { name: "seed_oss", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "seed_oss" }, more: {} },
    { name: "hunyuan", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "hunyuan" }, more: {} },
    { name: "minimax", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "minimax" }, more: { rotary: 16 } },
    { name: "gemma", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "gemma" }, more: {} },
    { name: "falcon", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "falcon" }, more: {} },
    { name: "starcoder2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "starcoder2" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 } } },
    { name: "baichuan", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "baichuan" }, more: {} },
    { name: "mpt", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "mpt" }, more: {} },
    { name: "bloom", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "bloom" }, more: {} },
    { name: "opt", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "opt" }, more: {} },
    { name: "arcee", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "arcee" }, more: {} },
    { name: "apertus", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "apertus" }, more: {} },
    { name: "dbrx", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "dbrx" }, more: {} },
    { name: "arctic", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "arctic" }, more: {} },
    // T3138/T3147: remaining 22 LAYOUTS so all 75 architectures are held to Python's plans
    { name: "bailing_moe", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "bailing_moe" }, more: {} },
    { name: "codegen", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "codegen" }, more: { rotary: 16 } },
    { name: "cohere3", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "cohere3" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 }, logit_scale: 0.0625 } },
    { name: "dots1", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "dots1" }, more: {} },
    { name: "falcon_mamba", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "falcon_mamba" }, more: {} },
    { name: "glm4_5", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "glm4_5" }, more: { rotary: 16 } },
    { name: "granite_hybrid", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "granite_hybrid" }, more: {} },
    { name: "grok", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "grok" }, more: {} },
    { name: "kimi_k2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "kimi_k2" }, more: { rotary: 16 } },
    { name: "mamba", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "mamba" }, more: {} },
    { name: "mamba2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "mamba2" }, more: {} },
    { name: "persimmon", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "persimmon" }, more: { rotary: 16 } },
    { name: "phi", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "phi" }, more: { rotary: 16 } },
    { name: "phi2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "phi2" }, more: { rotary: 16 } },
    { name: "plamo2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "plamo2" }, more: {} },
    { name: "qwen3_next", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "qwen3_next" }, more: { rotary: 16 } },
    { name: "recurrent_gemma", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "recurrent_gemma" }, more: { local: { layers: [0, 2], window: 96, rope_theta: 10000 }, rotary: 16 } },
    { name: "rwkv6", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "rwkv6" }, more: {} },
    { name: "step3", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "step3" }, more: {} },
    { name: "xverse", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "xverse" }, more: {} },
    { name: "zamba", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "zamba" }, more: {} },
    { name: "zamba2", header: [256, 768, 4, 8, 4, 2048, 320], form: { arch: "zamba2" }, more: {} },
  ];
  // (the facts of these families a second time, below: [RoPE turns its layers, LayerNorms, a gated FFN]; a family that
  // is added without a line here is held to Python's plan alone)
  const SECOND: Record<string, boolean[]> = { llama: [true, false, true], "qwen2 and qwen3": [true, false, true], "llama, rotated": [true, false, true], "llama, moe": [true, false, true], "llama, attn_sinks": [true, false, true], "qwen4, hyper-connections": [true, false, true], gpt2: [false, true, false],
    neox: [true, true, false], qwen35: [true, false, true], lfm2: [true, false, true], gemma3: [true, false, true], gemma4: [true, false, true],
    spark: [true, false, true], plamo3: [true, false, true], gemma2: [true, false, true], bitnet: [true, false, true], phi3: [true, false, true], stablelm: [true, true, true], lfm3: [true, false, true], gpt_oss: [true, false, true], "gemma4 unified": [true, false, true], "qwen35, of llama.cpp's blocks": [true, false, true], "qwen35, sparse indexer + ngram ple": [true, false, true] };
  const cases: any[] = families.flatMap((family) => ["float32", "float16", "int8", "int6", "ternary", "binary"].map((dtype) => ({ ...family, dtype })));
  const plans: any[] = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", [path.join(root, "tests/lib/engine_plans.py"), root],
    { input: JSON.stringify(cases), maxBuffer: 1 << 28, env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }).toString());
  assert.equal(plans.length, cases.length);

  // what Python writes: every model has the same keys (a key that only some had would be undefined for the others)
  const keys = new Set<string>(Object.keys(plans[0])), tensors = new Set<string>(), entryKeys = new Set<string>(), derived = new Set<string>(), partKeys = new Set<string>(), stored = new Set<string>();
  plans.forEach((plan: any, index: number) => {
    const which = `${cases[index].name}, ${cases[index].dtype}`;
    assert.deepEqual(sorted(Object.keys(plan)), sorted(keys), `the plan of ${which} has other keys than the plan of ${cases[0].name}, ${cases[0].dtype}`);
    for (const [name, entry] of Object.entries<any>(plan.tensors)) {
      tensors.add(name);
      Object.keys(entry).forEach((key) => entryKeys.add(key));
      // (T363.5: "layers" is the key of a stack with a kind for each layer alone, which says "layers" for its kind)
      assert.deepEqual(sorted(Object.keys(entry).filter((key) => key !== "layers")), sorted(Object.keys(Object.values<any>(plans[0].tensors)[0])), `the tensor ${name} of ${which} has other keys than the others`);
      assert.equal(entry.kind === "layers", "layers" in entry, `the tensor ${name} of ${which} says its layers where its kind is "layers", and only there`);
      for (const part of entry.layers ?? [entry]) stored.add(part.kind);
      stored.add(entry.kind);
      for (const part of entry.layers ?? []) Object.keys(part).forEach((key) => partKeys.add(key));
    }
    Object.keys(plan.derived).forEach((name) => derived.add(name.replace(/^signs\.\d+$/, "signs.<width>")));
  });
  ok(`Python's plan has the same ${keys.size} keys for ${plans.length} made-up models (${families.length} of the layouts' families in five dtypes), ${tensors.size} tensors among them`);

  // T334.3: a model on the GPU alone opens with every layer's places in its stacks of some layers (a Gemma 4's) said of
  // its form, before there is a plan (alone.ts's gpuOnlyPlan()), which the GPU's plan as it starts says of the plan's
  // layers (stackPlacesOf() of Python's layer_facts()): the two the same, and every stack's layers as many as its
  // tensor's
  {
    const { gpuOnlyPlan, stackPlacesOf } = await import(runtimeUrl("forward/aloneplan.ts"));
    let held = 0;
    plans.forEach((plan: any, index: number) => {
      const { name, header, form, dtype } = cases[index];
      if (!["int8", "ternary"].includes(dtype) || name.includes("blocks")) return;
      const opened = gpuOnlyPlan(header, plan.tensors, {}, undefined, form), places = stackPlacesOf(plan.layers, Boolean(form.per_layer));
      for (const [tensor, matrix] of Object.entries<any>(opened.matrices)) {
        assert.deepEqual(matrix.at, places[tensor], `${name}, ${dtype}: the GPU alone's places of ${tensor} are the plan's`);
        if (matrix.at) assert.equal(matrix.layers.length, Math.max(...matrix.at) + 1, `${name}, ${dtype}: ${tensor}'s layers are as many as its places say`);
        held += matrix.at ? 1 : 0;
      }
    });
    assert.ok(held >= 12, `the places of a Gemma 4's stacks are held (${held})`);
    ok(`a model on the GPU alone opens with its stacks' places of the form, the plan's to the layer (${held} stacks of some layers)`);
  }

  // T368.2: and the types say the same (src/runtime/contracts/plan.ts, which whatever is TypeScript reads the plan by; the
  // form's two kinds of layers are form.ts's): the keys, the tensors' names, a tensor's keys and the ways it is stored,
  // the derived tables, a layer's facts and its kinds, the widths
  {
    const typed = contract("plan.ts"), form = contract("form.ts");
    const each = (pick: (plan: any) => string[]) => new Set<string>(plans.flatMap(pick));
    const inside = (pick: (plan: any) => Record<string, unknown> | null | undefined) => each((plan) => Object.keys(pick(plan) ?? {}));
    typedAs("contracts/plan.ts's Plan, to Python's plan", typed.keysOf("Plan") as Set<string>, keys);
    typedAs("contracts/plan.ts's TensorName, to the tensors Python places", typed.literalsOf("TensorName") as Set<string>, tensors);
    typedAs("contracts/plan.ts's Tensor, to a tensor of Python's plan", typed.keysOf("Tensor") as Set<string>, entryKeys);
    typedAs("contracts/plan.ts's Stored, to the ways Python's tensors and their layers are stored", typed.literalsOf("Stored") as Set<string>, stored);
    typedAs("contracts/plan.ts's Part, to a layer of a stack of Python's plan", typed.keysOf("Part") as Set<string>, partKeys);
    typedAs("contracts/plan.ts's Derived, to the tables Python computes", typed.keysOf("Derived") as Set<string>, new Set([...derived].map((name) => name.replace("<width>", "<number>"))));
    typedAs("contracts/plan.ts's Layer, to a layer's facts", typed.keysOf("Layer") as Set<string>, each((plan) => plan.layers.flatMap(Object.keys)));
    typedAs("contracts/plan.ts's LayerKind, to the kinds of Python's layers", typed.literalsOf("LayerKind") as Set<string>, each((plan) => plan.layers.map((layer: any) => layer.kind)));
    typedAs("contracts/plan.ts's Widths, to the plan's widths", typed.keysOf("Widths") as Set<string>, inside((plan) => plan.widths));
    typedAs("contracts/plan.ts's LinearWidths, to the widths of a linear-attention layer", typed.keysOf("LinearWidths") as Set<string>, inside((plan) => plan.widths.linear));
    typedAs("contracts/form.ts's Linear, to the plan's linear", form.keysOf("Linear") as Set<string>, inside((plan) => plan.linear));
    typedAs("contracts/form.ts's Convolution, to the plan's convolution", form.keysOf("Convolution") as Set<string>, inside((plan) => plan.convolution));
    // T3148.1.1: hold contracts/plan.ts's Activation and contracts/form.ts's optional sub-forms to Python's layout_defs/layout_core
    const pyMeta: { activations: string[]; layoutActivations: string[]; moe: string[]; sparseAttn: string[]; gatedResidual: string[]; ngramPle: string[] } = JSON.parse(
      execFileSync(process.env.PYTHON ?? "python3", ["-c", `
import json, sys
sys.path.insert(0, sys.argv[1])
from engine.layout_defs import ACTIVATIONS
from engine.layouts import LAYOUTS
from engine.layout_core import moe_form, sparse_attn_form, gated_residual_form, ngram_ple_form
moe = moe_form({
    "experts": 8, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 64, "norm_topk": True,
    "router": "sigmoid", "routed_scaling_factor": 2.5, "expert_norm": True, "dense_layers": [0],
    "router_bias": True, "expert_bias": True, "swiglu_limit": 7.0, "swiglu_alpha": 1.702,
    "shared_gate": True, "n_group": 4, "topk_group": 2, "selection_bias": True,
})
sa = sparse_attn_form({"index_heads": 4, "index_dim": 32, "block_size": 4, "top_blocks": 16, "weights": True})
gr = gated_residual_form({"streams": 4, "rank": 128, "hyper_connections": True})
np_form = ngram_ple_form({
    "n": 3, "buckets": 32, "dim": 64, "target_layer": 1, "quant": "int8", "weights": True,
    "layers": [1], "conv_kernel": 4, "embed_dim": 32, "proj_dim": 32,
    "heads_per_ngram": 2, "head_vocab_sizes": [16, 16], "head_offsets": [0, 16], "layer_multipliers": [1],
})
print(json.dumps({
    "activations": list(ACTIVATIONS),
    "layoutActivations": sorted({lay.activation for lay in LAYOUTS.values()}),
    "moe": sorted(moe.keys()),
    "sparseAttn": sorted(sa.keys()),
    "gatedResidual": sorted(gr.keys()),
    "ngramPle": sorted(np_form.keys()),
}))
`, path.join(root, "src/python")], { env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }).toString(),
    );
    typedAs("contracts/plan.ts's Activation, to Python's layout_defs.ACTIVATIONS", typed.literalsOf("Activation") as Set<string>, new Set(pyMeta.activations));
    for (const act of pyMeta.layoutActivations) {
      assert.ok(pyMeta.activations.includes(act), `LAYOUTS uses activation ${act}, which is missing from layout_defs.ACTIVATIONS`);
    }
    typedAs("contracts/form.ts's Moe, to Python's layout_core.moe_form()", form.keysOf("Moe") as Set<string>, new Set(pyMeta.moe));
    typedAs("contracts/form.ts's SparseAttn, to Python's layout_core.sparse_attn_form()", form.keysOf("SparseAttn") as Set<string>, new Set(pyMeta.sparseAttn));
    typedAs("contracts/form.ts's GatedResidual, to Python's layout_core.gated_residual_form()", form.keysOf("GatedResidual") as Set<string>, new Set(pyMeta.gatedResidual));
    typedAs("contracts/form.ts's NgramPle, to Python's layout_core.ngram_ple_form()", form.keysOf("NgramPle") as Set<string>, new Set(pyMeta.ngramPle));
  }

  // what forward.js reads
  const trees = treesOf(folder("forward.js"));
  const readKeys = new Set<string>(), readTensors = new Set<string>(), readEntry = new Set<string>(), readDerived = new Set<string>();
  // (toJs: the PyProxy's own method, where the plan is Python's object still)
  const NOT_KEYS = new Set(["toJs"]);
  // an expression that is a tensor's entry: `t` (the name these files give one), `T.<name>`, `tensors.<name>`, `tensors[...]`
  // and the two names an entry is kept under where it is read (the embedding's and the classifier's tables)
  const isTable = (node: any) => node.type === "Identifier" && ["T", "tensors"].includes(node.name);
  const isEntry = (node: any) => (node.type === "Identifier" && ["t", "embedding", "classifier"].includes(node.name)) ||
    ((node.type === "MemberExpression" || node.type === "OptionalMemberExpression") && isTable(node.object));
  for (const { program } of trees) {
    walk(program, (node: any) => {
      if (member(node) && node.object.type === "Identifier" && node.object.name === "plan" && !NOT_KEYS.has(node.property.name)) readKeys.add(node.property.name);
      if (node.type === "VariableDeclarator" && node.id.type === "ObjectPattern" && node.init?.type === "Identifier" && node.init.name === "plan") taken(node.id).forEach((key: string) => readKeys.add(key));
      // (T568.4: and the numbers of the kinds that keep a state as a kind takes them out of the sizes, `{ numbers: { linear } }`:
      // sizes.ts's sizesOfPlan() hands the plan itself as the numbers)
      if (node.type === "ObjectProperty" && node.key?.name === "numbers" && node.value.type === "ObjectPattern") taken(node.value).forEach((key: string) => readKeys.add(key));
      // the tensors' names: matrix("wq"), floats("bq"), T.wo, tensors.wcls, and the lists a model on the GPU alone is cut by
      if (node.type === "CallExpression" && node.callee.type === "Identifier" && ["matrix", "floats"].includes(node.callee.name) && node.arguments[0]?.type === "StringLiteral") {
        readTensors.add(node.arguments[0].value);
        readDerived.add(node.arguments[0].value);
      }
      if (member(node) && isTable(node.object)) readTensors.add(node.property.name);
      if (node.type === "VariableDeclarator" && ["LAYER_MATRICES", "GPU_ALONE"].includes(node.id.name)) {
        walk(node.init, (inner: any) => { if (inner.type === "StringLiteral") readTensors.add(inner.value); });
      }
      if (member(node) && isEntry(node.object)) readEntry.add(node.property.name);
      if (node.type === "TemplateLiteral" && node.quasis[0].value.cooked === "signs.") readDerived.add("signs.<width>");
    });
  }
  // T375.2: forward.ts reads every layer's facts and the widths (T359.5's keys) and the two facts of the architecture
  // from the plan. The architecture's name is read by nothing of the engine from then on: it stays in the plan for a
  // person who looks at one
  const unread = { arch: "no engine reads an architecture's name (T375.2): its facts are layer_norm, gated_ffn, the layers' and the tensors'",
    unturned: "every layer's fact says whether RoPE turns it (rope), which the engine and the GPU's plan read (T334.2: the GPU's plan had the list for T255's turnedAt())" };
  held("the plan's keys, Python to forward.js", keys, readKeys, unread);
  // (a name forward.js asks for that no model of these has is a tensor of no architecture: floats() answers 0 for it)
  // (T261: and one it asks floats() for that is a derived table alone, as the local layers' RoPE tables are, is held
  // with the derived tables below)
  held("the tensors' names, Python to forward.js", tensors, new Set([...readTensors].filter((name) => tensors.has(name) || !derived.has(name))));
  // (what else is read off those names: a table kept under `embedding` is also the GPU's plan's, { rows, n, ... })
  const entryRead = new Set([...readEntry].filter((key) => entryKeys.has(key) || !["rows", "n", "packing", "at", "slice", "length"].includes(key)));
  held("a tensor's keys, Python to forward.js", entryKeys, entryRead);
  held("the derived tables' names, Python to forward.js", derived, new Set([...readDerived].filter((name) => derived.has(name) || !tensors.has(name))));

  // T359.5, T375.2, T375.5: the engine reads the layers' facts and the widths from the plan; what sizes a model before
  // there is a plan (footprint(), gpuBytes(), gpuOnlyUnfit(): the worker as a conversion begins, /benchmark/, the tools)
  // has only its header and its form, and works the same out there: which layer is of which kind and a kind's widths
  // by the kinds of forward/kinds.ts (layers(), widths()), and what the architecture's name says by its line of
  // forward/architectures.ts, a copy of Python's table (engine/layout.py's LAYOUTS) that a page reads before Pyodide
  // is there. Both are held to Python's plans here: sizes.ts's Sizes of the form is the Sizes of the plan, and the
  // table's line is what the plan's tensors, layers and facts say. PYTHON IS THE OWNER: where one of these fails, the
  // TypeScript side is put right (the kind's layers() or widths(), or the architecture's line).
  // And whether RoPE turns a layer, a second time: of the ones that attend, none of a model without RoPE's tables, and
  // not the ones left alone
  const { sizesOfForm, sizesOfPlan } = await import(runtimeUrl("forward/sizes.js"));
  const { ARCHITECTURES } = await import(runtimeUrl("forward/architectures.js"));
  const { LAYER_KINDS } = await import(runtimeUrl("forward/kinds.js"));
  const lines = new Set<string>();
  plans.forEach((plan: any, index: number) => {
    const { name, dtype, header, form } = cases[index], which = `${name}, ${dtype}`;
    const formed = sizesOfForm(header, form, LAYER_KINDS), planned = sizesOfPlan(plan);
    const fix = "Python's plan is the owner: put src/runtime/forward/ right";
    assert.equal(plan.layers.length, plan.n_layers, `${which}: a fact for every layer`);
    assert.deepEqual(formed.kinds, planned.kinds, `${which}: the kinds of the layers, as the kinds of forward/kinds.ts say of the form (layers()) and as the plan says (${fix})`);
    assert.deepEqual(formed.widths, planned.widths, `${which}: the widths, as worked out of the form (the kinds' widths(), sizes.ts) and as the plan says (${fix})`);
    assert.deepEqual({ ...formed, numbers: null }, { ...planned, numbers: null }, `${which}: what sizes the model, of the form and of the plan (${fix})`);
    for (const kind of Object.keys(LAYER_KINDS)) {
      assert.deepEqual(formed.numbers[kind] ?? null, planned.numbers[kind] ?? null, `${which}: the numbers of the layers of the kind ${kind}, under the kind's name in the form and in the plan`);
    }
    // T641.6: where the kinds that cache say their layers keep keys and values, of the form (footprint() counts the
    // cache by it), is where the engine holds their places, of the plan's facts (attention.ts's make(): the values of a
    // position's key, 0 for a layer that reads another's, and the window)
    for (const [kind, { cached }] of Object.entries<any>(LAYER_KINDS)) {
      if (!cached) continue;
      const facts = plan.layers.filter((layer: any) => layer.kind === kind);
      assert.deepEqual(cached(formed, { ...form, local: cases[index].more.local ?? null }, facts.map((_: any, at: number) => plan.layers.indexOf(facts[at]))),
        { widths: facts.map(({ head, kv_heads, kept }: { head: number; kv_heads: number; kept: number }) => (kept < 0 ? 0 : kv_heads * head)), windows: facts.map(({ window }: { window: number }) => window) },
        `${which}: the places in the cache of the layers of the kind ${kind}, as its cached() says of the form and as the plan's facts say (${fix})`);
    }
    // a layer's place is its place among the layers of its kind
    const places: Record<string, number> = {};
    // T375.5: the architecture's line of the copy, against what this plan says of each of its facts
    // (T261: the FFN's activation, and local layers, which the architecture's line says a model may have: every family
    // of this check whose architecture may have them has some)
    const said = { positions: "positions" in plan.tensors, gate: "wg" in plan.tensors || "head_gate" in plan.tensors, headGate: "head_gate" in plan.tensors, rope: plan.layers.some(({ rope }: { rope: boolean }) => rope),
      gatedFfn: plan.gated_ffn, layerNorm: plan.layer_norm, activation: plan.activation, local: plan.layers.some(({ local }: { local: boolean }) => local) };
    plan.layers.forEach((layer: any, l: number) => {
      assert.equal(layer.place, (places[layer.kind] = (places[layer.kind] ?? -1) + 1), `${which}: the place of layer ${l} among the layers of the kind ${layer.kind}`);
      assert.equal(layer.rope, layer.kind === "attention" && said.rope && !plan.unturned.includes(l), `${which}: whether RoPE turns layer ${l}`);
      // T261: a window and the local tables are a local layer's, both or neither in every model Python makes a plan
      // of, and only a layer that attends is one; the tables are there where a layer is turned by them
      assert.equal(layer.window > 0, layer.local, `${which}: layer ${l} has a window and the local layers' tables, or neither`);
      assert.ok(!layer.local || (layer.kind === "attention" && "local_cis_real" in plan.derived && "local_cis_imag" in plan.derived), `${which}: layer ${l} is a local one`);
    });
    assert.deepEqual(ARCHITECTURES[plan.arch], said, `${which}: src/runtime/forward/architectures.ts's line of ${JSON.stringify(plan.arch)} is not what Python's plan of that architecture says ` +
      "(a table of positions and a gate of the attention's output by the tensors, RoPE and local layers by the layers, gated_ffn, layer_norm, activation). engine/layout.py's LAYOUTS is the owner: put architectures.ts right");
    // (T375.2: the facts of the families here, a second time: a GPT-2 has no RoPE, and LayerNorms and GPT-2's FFN are a
    // GPT-2's and a GPT-NeoX's. T487: after architectures.ts's line, which says which side to put right, and saying it too)
    if (Object.hasOwn(SECOND, name)) assert.deepEqual([said.rope, plan.layer_norm, plan.gated_ffn], SECOND[name], `${which}: RoPE, the kind of the norms and of the FFN ` +
      "are not this check's second copy of them (SECOND). engine/layout.py's LAYOUTS is the owner: where it was changed on purpose, put SECOND right");
    // (and what footprint() makes of rope: a float32 file of a model with RoPE has the tables, and Python makes them otherwise;
    // T454: and of a float32 file too where the options say a scaling, over the file's, which are then read by nobody)
    const scaled = cases[index].more.rope_scaling !== undefined && cases[index].more.rope_scaling !== null;
    assert.equal("freq_cis_real" in plan.tensors, said.rope && dtype === "float32", `${which}: the RoPE tables are the file's`);
    assert.equal("freq_cis_real" in plan.derived, !(said.rope && dtype === "float32") || scaled, `${which}: the RoPE tables are Python's`);
    lines.add(plan.arch);
  });
  assert.deepEqual(sorted(lines), sorted(Object.keys(ARCHITECTURES)), "every line of forward/architectures.ts is held to a plan of Python's (a new architecture is a family of this check's too)");
  ok(`what sizes ${plans.length} models is the same of the form (sizes.ts, the kinds' layers() and widths()) as of Python's plan, and the ${lines.size} lines of forward/architectures.ts are what Python's plans say of each architecture`);

  // tests/lib/plans.ts's planOf(): the plan memory-check, gpu-alone-check and the net's calls hand createForward(). T375.2:
  // Python's own (forward_plan(), by the native Python) with a check's settings over it, so its keys are Python's
  const { plansOf, planOf, FORM } = plansFor(root);
  const [placed] = plansOf([{ header: cases[0].header, form: FORM, dtype: "int8" }]);
  held("the plan's keys, Python to tests/lib/plans.ts's planOf()", keys, new Set(Object.keys(planOf(placed))));

  // T375.2 (T482, T628.5): /benchmark/'s made-up model's plan, written by scripts/python_facts.py at build time (src/runtime/benchmark/madeup.ts: the CPU
  // section runs without Pyodide), against the plan Python makes for its header as an int8 Llama: every key, and every
  // value but what the section chooses for itself (kv_start), the bytes of the tables (their names are compared) and
  // the classifier under its second name (Python has the shared table under "wcls" too)
  {
    const { madeUpModel } = await import(runtimeUrl("benchmark/madeup.ts"));
    const made = madeUpModel();
    const [theirs] = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", [path.join(root, "tests/lib/engine_plans.py"), root],
      { input: JSON.stringify([{ header: made.header, dtype: "int8", form: {}, more: {} }]), maxBuffer: 1 << 28,
        env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }).toString());
    const { wcls, ...tensors } = theirs.tensors;
    assert.deepEqual(wcls, tensors.token_embedding_table, "Python's plan of a shared classifier has the embedding under both names");
    const ours: Record<string, unknown> = { ...made.plan, derived: Object.keys(made.plan.derived).sort(), kv_start: theirs.kv_start };
    const expected: Record<string, unknown> = { ...theirs, tensors, derived: Object.keys(theirs.derived).sort() };
    let differing = 0;
    for (const key of sorted(new Set([...Object.keys(ours), ...Object.keys(expected)]))) {
      if (JSON.stringify(ours[key]) !== JSON.stringify(expected[key])) {
        differing++;
        wrong(`benchmark/madeup.ts's plan, ${key}: ${JSON.stringify(ours[key])?.slice(0, 200)}, and Python's plan of the same header says ${JSON.stringify(expected[key])?.slice(0, 200)}`);
      }
    }
    if (!differing) ok(`benchmark/madeup.ts's plan is the plan Python makes for its header: ${Object.keys(expected).length} keys, ${Object.keys(tensors).length} tensors (but kv_start, the tables' bytes and "wcls")`);
  }
}

// ---- 2. forward.js -> the GPU's worker
{
  const writers = treesOf(folder("forward.js"));
  // the plan of { type: "start", memory, plan: { ... } }
  let start: any;
  for (const { program } of writers) {
    walk(program, (node: any) => {
      if (node.type !== "ObjectExpression") return;
      const property = (name: string) => node.properties.find((p: any) => p.type === "ObjectProperty" && p.key.name === name);
      if (property("type")?.value.value === "start" && property("plan")?.value.type === "ObjectExpression") {
        assert.ok(!start, "two messages of type \"start\" carry a plan");
        start = property("plan").value;
      }
    });
  }
  assert.ok(start, "no { type: \"start\", plan: { ... } } in the files of forward/: tests/contracts/plan-keys-check.ts reads the GPU's plan there");
  const open = returned(functionNamed(writers, "gpuOnlyPlan"));
  const startKeys = literalKeys(start);
  // (T568.4: and what it spreads of a name, `...numbers`: the keys of the literal that name starts from, the kinds' numbers
  // as `const numbers = gpuKinds.reduce<KindNumbers>(…, NO_KIND_NUMBERS)` has them, every one. T641.3: a name it starts
  // from is forward/kinds.ts's, made of the table: its keys as the module has them)
  for (const property of start.properties.filter((p: any) => p.type === "SpreadElement" && p.argument.type === "Identifier")) {
    let init: any;
    for (const { program } of writers) walk(program, (node: any) => { if (node.type === "VariableDeclarator" && node.id.name === property.argument.name) init = node.init; });
    assert.ok(init, `the GPU's plan spreads ${property.argument.name}, which tests/contracts/plan-keys-check.ts finds no declaration of`);
    const from = init.type === "CallExpression" ? init.arguments[init.arguments.length - 1] : init;
    if (from?.type === "Identifier") {
      const kinds = await import(runtimeUrl("forward/kinds.js"));
      assert.ok(kinds[from.name], `the GPU's plan spreads ${property.argument.name}, which starts from ${from.name}: no name of forward/kinds.ts`);
      Object.keys(kinds[from.name]).forEach((key) => startKeys.add(key));
    } else literalKeys(init.type === "CallExpression" ? init.arguments.findLast((argument: any) => argument.type === "ObjectExpression") : init, startKeys);
  }
  const written = new Set<string>([...startKeys, ...literalKeys(open)]);
  const inside: Record<string, Set<string>> = {
    tokens: literalKeys(returned(functionNamed(writers, "buildGpuTokensPlan"))),
    vectors: literalKeys(returned(functionNamed(writers, "gpuVectors"))),
    words: literalKeys(start.properties.find((p: any) => p.key?.name === "words").value),
    tables: new Set<string>(),
  };
  // (T568.4: and the vectors of the kinds' own, which gpuVectors() spreads: what each kind's gpu.vectors() returns,
  // forward/kinds.ts's, a method or an arrow of a literal)
  for (const { program } of writers) {
    walk(program, (node: any) => {
      const fn = node.type === "ObjectMethod" && node.key.name === "vectors" ? node : node.type === "ObjectProperty" && node.key?.name === "vectors" && node.value.type === "ArrowFunctionExpression" ? node.value : null;
      if (!fn) return;
      if (fn.body.type === "ObjectExpression") literalKeys(fn.body, inside.vectors);
      else walk(fn.body, (inner: any) => { if (inner.type === "ReturnStatement") literalKeys(inner.argument, inside.vectors); });
    });
  }
  // (gpuOnlyPlan()'s tables: `const tables = { classifier, embedding }`)
  walk(functionNamed(writers, "gpuOnlyPlan").body, (node: any) => { if (node.type === "VariableDeclarator" && node.id.name === "tables") literalKeys(node.init, inside.tables); });
  for (const [name, keys] of Object.entries(inside)) assert.ok(keys.size, `nothing found of what the GPU's plan holds in ${name}`);

  const readers = treesOf(folder("gpu.js"));
  const read = new Set<string>(), readInside: Record<string, Set<string>> = Object.fromEntries(Object.keys(inside).map((name) => [name, new Set<string>()]));
  // a plan: `plan`, or anything's `.plan` (m.plan, model.plan)
  const isPlan = (node: any) => (node.type === "Identifier" && node.name === "plan") || (member(node) && node.property.name === "plan");
  // one level down: `<plan>.tokens`, `<plan>.vectors`, ... (which of them, or undefined)
  const insideOf = (node: any): string | undefined => (member(node) && isPlan(node.object) && node.property.name in inside ? node.property.name : undefined);
  // (`plan.tables ?? plan.tokens`: either)
  const insidesOf = (node: any): string[] => {
    if (node.type === "LogicalExpression") return [...insidesOf(node.left), ...insidesOf(node.right)];
    const found = insideOf(node);
    return found ? [found] : [];
  };
  for (const { program } of readers) {
    // (T479: a name a file gives one level down, `planned = plan.tokens`, whose `planned.<key>` is a read of it too)
    const aliases = new Map<string, string[]>();
    walk(program, (node: any) => {
      if (node.type === "VariableDeclarator" && node.id.type === "Identifier" && node.init && insidesOf(node.init).length) aliases.set(node.id.name, insidesOf(node.init));
    });
    walk(program, (node: any) => {
      if (member(node) && isPlan(node.object)) read.add(node.property.name);
      const insideKey = member(node) ? insideOf(node.object) : undefined;
      if (insideKey) readInside[insideKey].add(node.property.name);
      if (member(node) && node.object.type === "Identifier" && aliases.has(node.object.name)) aliases.get(node.object.name)!.forEach((n: string) => readInside[n].add(node.property.name));
      // the vectors go up as a list (m.vectors, by the plan's own names) and are read back as `V.<name>`, `m.vectors.<name>`
      // or by a name in a text (added(to, "bq")): a property is a read, and so is a text that is one of the written names
      if (member(node) && ((node.object.type === "Identifier" && node.object.name === "V") || (member(node.object) && node.object.property.name === "vectors"))) readInside.vectors.add(node.property.name);
      if (node.type === "StringLiteral" && inside.vectors.has(node.value)) readInside.vectors.add(node.value);
      if (node.type === "VariableDeclarator" && node.id.type === "ObjectPattern" && node.init) {
        if (node.init.type === "Identifier" && aliases.has(node.init.name)) aliases.get(node.init.name)!.forEach((name: string) => taken(node.id).forEach((key: string) => readInside[name].add(key)));
        if (isPlan(node.init)) taken(node.id).forEach((key: string) => read.add(key));
        for (const name of insidesOf(node.init)) taken(node.id).forEach((key: string) => readInside[name].add(key));
      }
    });
  }
  held("the GPU's plan, forward.js to the GPU's worker", written, read);
  // (tables and tokens are read through one expression, `plan.tables ?? plan.tokens`: a key of either is a key of both to the reader)
  const tables = new Set<string>([...readInside.tables].filter((key) => inside.tables.has(key)));
  const tokens = new Set<string>([...readInside.tokens].filter((key) => inside.tokens.has(key) || !inside.tables.has(key)));
  held("the GPU's plan's tokens", inside.tokens, tokens);
  held("the GPU's plan's tables (a model on the GPU alone)", inside.tables, tables);
  held("the GPU's plan's words", inside.words, readInside.words);
  // (what is read off a vector itself, { at, size }, is no name of one)
  held("the GPU's plan's vectors", inside.vectors, new Set<string>([...readInside.vectors].filter((key) => !["at", "size"].includes(key))));

  // T368.2: and the types say the same (src/runtime/contracts/gpu/protocol.ts): the two plans, what they hold one level
  // down, and the messages either side posts, by their kinds and by the keys of each
  const typed = contract("gpu/protocol.ts");
  typedAs("contracts/gpu/protocol.ts's Started, to the plan of { type: \"start\" }", typed.keysOf("Started") as Set<string>, startKeys);
  typedAs("contracts/gpu/protocol.ts's Opened, to gpuOnlyPlan()'s plan", typed.keysOf("Opened") as Set<string>, literalKeys(open));
  for (const [name, type] of [["tokens", "Tokens"], ["vectors", "Vectors"], ["words", "Words"], ["tables", "Tables"]]) {
    typedAs(`contracts/gpu/protocol.ts's ${type}, to the GPU's plan's ${name}`, typed.keysOf(type) as Set<string>, inside[name]);
  }
  // (a message's keys that are not in its literal: where they come from)
  const messages = (what: string, type: string, writers: { file: string; program: any }[], to: string, receivers: { file: string; program: any }[], more: Record<string, Record<string, string>> = {}) => {
    const declared = typed.membersOf(type) as Map<string, Set<string>>, sent = posted(writers, to as any) as Map<string, { keys: Set<string> }>;
    typedAs(`contracts/gpu/protocol.ts's ${type}, to the kinds ${what} posts`, new Set(declared.keys()), new Set(sent.keys()));
    typedAs(`contracts/gpu/protocol.ts's ${type}, to the kinds the other side tells apart`, new Set(declared.keys()), told(receivers) as Set<string>);
    for (const [kind, keys] of declared) if (sent.has(kind)) typedAs(`contracts/gpu/protocol.ts's ${type}, the keys of "${kind}"`, keys, sent.get(kind)!.keys, more[kind]);
  };
  // (the model's worker opens the GPU's worker of a model on the GPU alone, with forward.js's plan: worker/alone.js)
  messages("forward.js (and worker/alone.js)", "ToGpu", [...writers, ...treesOf(["worker/alone.js"])], "worker", treesOf(["gpu.js", "gpu/dispatcher.js"]));
  messages("the GPU's worker", "FromGpu", readers, "owner", treesOf(["forward/gpuside.js"]),
    { ready: Object.fromEntries(["form", "attention", "forms", "remembered"].map((key) => [key, "gpu/forms.js's formsSaid(), spread in"])) });
}

console.log(failed ? `plan-keys-check: FAILED (${failed})` : "plan-keys-check: ok");
process.exit(failed ? 1 : 0);

}
