// src/runtime/native-llama.ts (T872.2.1, T883.2): Pure-TS Answering engine backed directly by forward.ts
// (WASM SIMD / WebGPU) and BpeTokenizer / ByteBpeTokenizer — zero Pyodide required for eligible checkpoints.
import { externalTensors } from "./checkpoint-dtype.ts";
import { BpeTokenizer } from "./tokenizer-bin.ts";
import { ByteBpeTokenizer, decodeUtf8Streaming, isSupportedByteBpePretokenizer } from "./tokenizer-bytebpe.ts";
import type { Dtype } from "./contracts/form.ts";
import type { Stats } from "./contracts/messages.ts";
import type { Derived, Layer, Plan } from "./contracts/plan.ts";
import type { Generator, Llama, Options } from "./contracts/python.ts";
import type { Engine, Outside } from "./forward.ts";

export type NativePlanOpts = {
  int8: boolean;
  relaxed: boolean;
  halfKv: boolean;
};

/** Whether a checkpoint with these options can run through the Pyodide-zero native Llama path. */
export function canBootNativeLlama(options?: Options): boolean {
  if (!options) return true;
  const arch = options.arch ?? "llama";
  if (arch !== "llama") return false;
  if (options.moe || options.sparse_attn || options.gated_residual || options.ngram_ple) return false;
  if (options.rotated || options.rope_scaling || options.unturned || options.linear || options.convolution) return false;
  const tokKind = options.tokenizer_kind;
  if (tokKind === undefined || tokKind === "bpe") return true;
  if (tokKind === "bytebpe") {
    if (options.pretokenizer !== undefined && !isSupportedByteBpePretokenizer(options.pretokenizer)) return false;
    if (options.replaced || options.stripped || options.breaks) return false;
    return true;
  }
  return false;
}

function buildRopeTables(seqLen: number, headSize: number, theta: number): { real: Uint8Array; imag: Uint8Array } {
  const half = Math.floor(headSize / 2);
  const realF = new Float32Array(seqLen * half);
  const imagF = new Float32Array(seqLen * half);
  for (let p = 0; p < seqLen; p++) {
    for (let i = 0; i < half; i++) {
      const freq = 1.0 / theta ** ((2 * i) / headSize);
      const angle = p * freq;
      realF[p * half + i] = Math.cos(angle);
      imagF[p * half + i] = Math.sin(angle);
    }
  }
  return {
    real: new Uint8Array(realF.buffer, realF.byteOffset, realF.byteLength),
    imag: new Uint8Array(imagF.buffer, imagF.byteOffset, imagF.byteLength),
  };
}

/** Build a forward.ts Plan in pure TypeScript for a standard Llama checkpoint. */
export function buildNativeLlamaPlan(
  header: readonly number[],
  dtype: Dtype,
  options: Options,
  runtimeOpts: NativePlanOpts,
): Plan {
  const [dim, hidden_dim, n_layers, n_heads, n_kv_heads, rawVocab, seq_len] = header.map((v) => Math.trunc(v));
  const vocab_size = Math.abs(rawVocab);
  const shared_classifier = rawVocab > 0;
  const head_size = (typeof options.head_dim === "number" && options.head_dim > 0) ? Math.trunc(options.head_dim) : Math.floor(dim / n_heads);
  const q_dim = n_heads * head_size;
  const kv_dim = n_kv_heads * head_size;
  const theta = typeof options.rope_theta === "number" && options.rope_theta > 0 ? options.rope_theta : 10000;
  const eps = typeof options.rms_norm_eps === "number" && options.rms_norm_eps > 0 ? options.rms_norm_eps : 1e-5;

  const tensors = externalTensors(header, dtype, options);
  const derived: Derived = {};
  if (dtype !== "float32") {
    const rope = buildRopeTables(seq_len, head_size, theta);
    derived.freq_cis_real = rope.real;
    derived.freq_cis_imag = rope.imag;
  }

  const layers: Layer[] = Array.from({ length: n_layers }, (_, i) => ({
    kind: "attention",
    place: i,
    rope: true,
    window: 0,
    local: false,
    head: head_size,
    kv_heads: n_kv_heads,
    rotary: head_size,
    wide: false,
    stack: i,
    double: false,
    ffn: i,
    kept: i,
    reads: i,
  }));

  return {
    arch: "llama",
    dim,
    hidden_dim,
    n_layers,
    n_heads,
    n_kv_heads,
    head_size,
    vocab_size,
    seq_len,
    rotary: head_size,
    parallel_residual: false,
    kv_start: Math.min(seq_len, 256),
    rms_norm_eps: eps,
    shared_classifier,
    int8: runtimeOpts.int8,
    relaxed: runtimeOpts.relaxed,
    tensors,
    derived,
    outliers: [],
    linear: null,
    unturned: [],
    convolution: null,
    rotated: 0,
    half_kv: runtimeOpts.halfKv,
    tiled: false,
    own_kinds: Boolean(options.kinds),
    layers,
    widths: { q: q_dim, kv: kv_dim, linear: null, rotated: [] },
    activation: "silu",
    layer_norm: false,
    gated_ffn: true,
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    moe: null,
    sparse_attn: null,
    gated_residual: null,
    ngram_ple: null,
  };
}

function argmax(logits: Float32Array): number {
  let best = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > bestVal) {
      bestVal = logits[i];
      best = i;
    }
  }
  return best;
}

function sampleLogits(logits: Float32Array, temperature: number, topp: number, topk: number, rand: () => number): number {
  if (temperature <= 0) return argmax(logits);
  const n = logits.length;
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / temperature;
    if (v > maxVal) maxVal = v;
  }
  const probs = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.exp(logits[i] / temperature - maxVal);
    probs[i] = p;
    sum += p;
  }
  if (!(sum > 0)) return argmax(logits);
  for (let i = 0; i < n; i++) probs[i] /= sum;

  const indices = Array.from({ length: n }, (_, i) => i);
  if (topk > 0 && topk < n) {
    indices.sort((a, b) => probs[b] - probs[a]);
    indices.length = topk;
  } else if (topp > 0 && topp < 1) {
    indices.sort((a, b) => probs[b] - probs[a]);
  }
  let cum = 0;
  const kept: number[] = [];
  for (const idx of indices) {
    kept.push(idx);
    cum += probs[idx];
    if (topp > 0 && topp < 1 && cum >= topp) break;
  }
  let target = rand() * cum;
  for (const idx of kept) {
    target -= probs[idx];
    if (target <= 0) return idx;
  }
  return kept[kept.length - 1] ?? 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Create a Pyodide-free Answering instance backed directly by forward.ts and BpeTokenizer / ByteBpeTokenizer. */
export function createNativeLlama(
  outside: Outside,
  header: readonly number[],
  dtype: Dtype,
  vocabulary: Uint8Array,
  options: Options,
  runtimeOpts: NativePlanOpts,
): Llama {
  const plan = buildNativeLlamaPlan(header, dtype, options, runtimeOpts);
  const engine: Engine = outside.start(plan);
  const byteBpe =
    options.tokenizer_kind === "bytebpe"
      ? new ByteBpeTokenizer(vocabulary, plan.vocab_size, {
          pretokenizer: isSupportedByteBpePretokenizer(options.pretokenizer) ? options.pretokenizer : "gpt2",
          ignoreMerges: Boolean(options.ignore_merges),
          nfc: Boolean(options.nfc),
          nfkc: Boolean(options.nfkc),
          lowercase: Boolean(options.lowercase),
        })
      : null;
  const spBpe = byteBpe ? null : new BpeTokenizer(vocabulary, plan.vocab_size);
  const encodeText = (text: string): number[] => (byteBpe ? byteBpe.encode(text) : spBpe ? spBpe.encode(text) : []);
  const bos = typeof options.bos === "number" ? Math.trunc(options.bos) : 1;
  const prependBos = options.bos !== null && options.add_bos !== false;
  const eos = typeof options.eos === "number" ? Math.trunc(options.eos) : 2;
  const stops = new Set<number>([eos]);
  if (Array.isArray(options.stop_tokens)) {
    for (const s of options.stop_tokens) {
      if (typeof s === "number") stops.add(Math.trunc(s));
    }
  }

  let lastStats: Stats = {
    tokens: 0,
    seconds: 0,
    tokens_per_second: 0,
    sampled: 0,
    prompt_tokens: 0,
    prompt_seconds: 0,
    prompt_tokens_per_second: 0,
    first_token_seconds: 0,
    thought: null,
    thought_cut: false,
  };

  function runGenerate(prompt: string, settingsObj: object): Generator<string> {
    const settings: Record<string, unknown> = Object.fromEntries(Object.entries(settingsObj));
    const steps = typeof settings.steps === "number" ? Math.max(0, Math.trunc(settings.steps)) : 64;
    const temperature = typeof settings.temperature === "number" ? settings.temperature : 0;
    const topp = typeof settings.topp === "number" ? settings.topp : 0.9;
    const topk = typeof settings.topk === "number" ? Math.trunc(settings.topk) : 0;
    const seed = typeof settings.seed === "number" ? Math.trunc(settings.seed) : 42;
    const rand = mulberry32(seed);

    const encodedPrompt = encodeText(prompt);
    const rawPromptIds = prependBos || encodedPrompt.length === 0 ? [bos, ...encodedPrompt] : encodedPrompt;
    const promptIds = rawPromptIds.slice(0, Math.max(1, plan.seq_len - 1));
    const maxSteps = Math.min(steps, Math.max(0, plan.seq_len - promptIds.length));

    const promptStarted = performance.now();
    if (promptIds.length > 1) {
      engine.forwardMany(promptIds.slice(0, -1), 0);
    }
    let pos = promptIds.length - 1;
    let current = promptIds[pos];
    let prev = current;
    let pendingUtf8: number[] = [];
    let generated = 0;
    let genStarted = 0;
    let finished = false;
    let promptSeconds = 0;

    const finish = () => {
      if (finished) return;
      finished = true;
      const genSeconds = genStarted > 0 ? Math.max(0, (performance.now() - genStarted) / 1000) : 0;
      lastStats = {
        tokens: generated,
        seconds: genSeconds,
        tokens_per_second: genSeconds > 0 ? generated / genSeconds : 0,
        sampled: generated,
        prompt_tokens: promptIds.length,
        prompt_seconds: promptSeconds,
        prompt_tokens_per_second: promptSeconds > 0 ? promptIds.length / promptSeconds : 0,
        first_token_seconds: promptSeconds,
        thought: null,
        thought_cut: false,
      };
    };

    return {
      next() {
        if (finished || generated >= maxSteps) {
          finish();
          return { done: true, value: "" };
        }
        engine.forward(current, pos, true);
        if (generated === 0) {
          promptSeconds = Math.max(0, (performance.now() - promptStarted) / 1000);
          genStarted = performance.now();
        }
        const logits = engine.logits();
        const nextId = sampleLogits(logits, temperature, topp, topk, rand);
        pos += 1;
        if (stops.has(nextId)) {
          finish();
          return { done: true, value: "" };
        }
        let piece = "";
        if (byteBpe) {
          const decoded = decodeUtf8Streaming(pendingUtf8, byteBpe.decodeBytes(nextId));
          piece = decoded.text;
          pendingUtf8 = decoded.pending;
        } else if (spBpe) {
          piece = spBpe.decodeText([nextId], prev === bos ? bos : -1);
        }
        prev = nextId;
        current = nextId;
        generated += 1;
        return { done: false, value: piece };
      },
      return() {
        finish();
        return { done: true, value: undefined };
      },
      destroy() {
        finish();
      },
    };
  }

  return {
    backend: engine.backend,
    seq_len: plan.seq_len,
    bos,
    tokenizer: {
      encode(text: string) {
        const ids = encodeText(text);
        return { toJs: () => ids, destroy() {} };
      },
    },
    generate: {
      callKwargs(prompt: string, settings: object) {
        return runGenerate(prompt, settings);
      },
    },
    stats: {
      toJs() {
        return lastStats;
      },
      destroy() {},
    },
    release() {
      return engine.release();
    },
    destroy() {},
  };
}
