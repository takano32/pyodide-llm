// src/runtime/native-llama.ts (T872.2.1, T883.2, T883.3): Pure-TS Answering engine backed directly by forward.ts
// (WASM SIMD / WebGPU) and BpeTokenizer / ByteBpeTokenizer — zero Pyodide required for eligible checkpoints.
// Supports Llama, Qwen2 (bias), Qwen3 (qk_norm/head_dim), Gemma 3 (local RoPE/GEGLU), Gemma 4 (wide/double/kv_shared/proportional RoPE),
// LFM2 (short convolution), and YaRN / Llama3 / Linear / LongRoPE scaling.
import { externalTensors } from "./checkpoint-dtype.ts";
import { BpeTokenizer } from "./tokenizer-bin.ts";
import { ByteBpeTokenizer, decodeUtf8Streaming, isSupportedByteBpePretokenizer } from "./tokenizer-bytebpe.ts";
import { UnigramTokenizer } from "./tokenizer-unigram.ts";
import type { Arch, Convolution, Dtype } from "./contracts/form.ts";
import type { Stats } from "./contracts/messages.ts";
import type { Activation, Derived, Layer, Plan } from "./contracts/plan.ts";
import type { Generator, Llama, Options } from "./contracts/python.ts";
import type { Engine, Outside } from "./forward.ts";

export type NativePlanOpts = {
  int8: boolean;
  relaxed: boolean;
  halfKv: boolean;
  read?: (offset: number, length: number) => Uint8Array;
};

type NativeArchMeta = {
  arch: Arch;
  activation: Activation;
  layerNorm: boolean;
  gatedFfn: boolean;
  valueNorm: boolean;
  yarnMagnitude: boolean;
  rope: "whole" | "proportional";
  local: boolean;
  unturned: boolean;
  wide: boolean;
  stateful: "convolution" | null;
};

const NATIVE_ARCHES: Record<string, NativeArchMeta> = {
  llama: {
    arch: "llama",
    activation: "silu",
    layerNorm: false,
    gatedFfn: true,
    valueNorm: false,
    yarnMagnitude: true,
    rope: "whole",
    local: false,
    unturned: true,
    wide: false,
    stateful: null,
  },
  gemma3: {
    arch: "gemma3",
    activation: "gelu",
    layerNorm: false,
    gatedFfn: true,
    valueNorm: false,
    yarnMagnitude: false,
    rope: "whole",
    local: true,
    unturned: false,
    wide: false,
    stateful: null,
  },
  gemma4: {
    arch: "gemma4",
    activation: "gelu",
    layerNorm: false,
    gatedFfn: true,
    valueNorm: true,
    yarnMagnitude: false,
    rope: "proportional",
    local: true,
    unturned: false,
    wide: true,
    stateful: null,
  },
  lfm2: {
    arch: "lfm2",
    activation: "silu",
    layerNorm: false,
    gatedFfn: true,
    valueNorm: false,
    yarnMagnitude: false,
    rope: "whole",
    local: false,
    unturned: false,
    wide: false,
    stateful: "convolution",
  },
};

const SUPPORTED_ROPE_SCALING = new Set<string>(["linear", "llama3", "yarn", "longrope"]);
const QUANTIZED_KINDS = new Set<string>(["int8", "int6", "ternary", "binary"]);
const NATIVE_KV_START = 256;
const NATIVE_OUTLIER_CHANNELS = 8;
const NATIVE_OUTLIER_RATIO = 4.0;

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function getScalingKind(scaling: unknown): string | null {
  if (!isRecord(scaling) || Object.keys(scaling).length === 0) return null;
  const raw = scaling.rope_type ?? scaling.type;
  return typeof raw === "string" ? raw : null;
}

/** Whether a checkpoint with these options can run through the Pyodide-zero native path. */
export function canBootNativeLlama(options?: Options): boolean {
  if (!options) return true;
  const archName = typeof options.arch === "string" ? options.arch : "llama";
  const meta = NATIVE_ARCHES[archName];
  if (!meta) return false;
  if (options.moe || options.sparse_attn || options.gated_residual || options.ngram_ple) return false;
  if (options.rotated || options.linear || options.per_layer) return false;
  if (meta.stateful === "convolution" && !isRecord(options.convolution)) return false;
  if (meta.stateful === null && options.convolution) return false;
  if (options.unturned && !meta.unturned) return false;
  if (options.local && !meta.local) return false;
  if (options.rope_scaling != null) {
    if (!isRecord(options.rope_scaling)) return false;
    const kind = getScalingKind(options.rope_scaling);
    if (kind !== null && !SUPPORTED_ROPE_SCALING.has(kind)) return false;
  }
  const tokKind = options.tokenizer_kind;
  if (tokKind === undefined || tokKind === "bpe") return true;
  if (tokKind === "unigram" || tokKind === "plamo") {
    if (options.replaced || options.stripped) return false;
    return true;
  }
  if (tokKind === "bytebpe") {
    if (options.pretokenizer !== undefined && !isSupportedByteBpePretokenizer(options.pretokenizer)) return false;
    if (options.replaced || options.stripped || options.breaks) return false;
    return true;
  }
  return false;
}

function ropeFrequencies(width: number, theta: number, scaling: Record<string, unknown> | null): Float64Array {
  const half = Math.floor(width / 2);
  const frequencies = new Float64Array(half);
  for (let i = 0; i < half; i++) {
    frequencies[i] = 1.0 / theta ** ((2 * i) / width);
  }
  const kind = getScalingKind(scaling);
  if (!scaling || kind === null) return frequencies;
  if (kind === "linear") {
    const factor = Number(scaling.factor);
    for (let i = 0; i < half; i++) frequencies[i] /= factor;
    return frequencies;
  }
  if (kind === "longrope") {
    const shortFactors = Array.isArray(scaling.short_factor) ? scaling.short_factor : [];
    for (let i = 0; i < half; i++) frequencies[i] /= Number(shortFactors[i] ?? 1);
    return frequencies;
  }
  if (kind === "yarn") {
    const original = Number(scaling.original_max_position_embeddings);
    const factor = Number(scaling.factor);
    const pair = (turns: number) => (width * Math.log(original / (turns * 2 * Math.PI))) / (2 * Math.log(theta));
    const betaFast = Number(scaling.beta_fast) || 32;
    const betaSlow = Number(scaling.beta_slow) || 1;
    let low = pair(betaFast);
    let high = pair(betaSlow);
    if (scaling.truncate !== false) {
      low = Math.floor(low);
      high = Math.ceil(high);
    }
    low = Math.max(low, 0);
    high = Math.min(high, width - 1);
    const span = high - low || 0.001;
    for (let i = 0; i < half; i++) {
      const slowed = Math.min(1, Math.max(0, (i - low) / span));
      frequencies[i] = frequencies[i] * (1 - slowed) + (frequencies[i] / factor) * slowed;
    }
    return frequencies;
  }
  if (kind === "llama3") {
    const factor = Number(scaling.factor);
    const lowFreq = Number(scaling.low_freq_factor);
    const highFreq = Number(scaling.high_freq_factor);
    const original = Number(scaling.original_max_position_embeddings);
    for (let i = 0; i < half; i++) {
      const f = frequencies[i];
      const wavelength = (2 * Math.PI) / f;
      if (wavelength < original / highFreq) {
        frequencies[i] = f;
      } else if (wavelength > original / lowFreq) {
        frequencies[i] = f / factor;
      } else {
        const smooth = (original / wavelength - lowFreq) / (highFreq - lowFreq);
        frequencies[i] = ((1 - smooth) * f) / factor + smooth * f;
      }
    }
    return frequencies;
  }
  return frequencies;
}

function ropeMagnitude(scaling: Record<string, unknown> | null): number {
  const kind = getScalingKind(scaling);
  if (!scaling || kind === null) return 1.0;
  if (kind === "longrope") return Number(scaling.attention_factor ?? 1.0);
  if (kind !== "yarn") return 1.0;
  if (scaling.attention_factor != null) return Number(scaling.attention_factor);
  const factor = Number(scaling.factor);
  const grown = (mscale: number) => (factor > 1 ? 0.1 * mscale * Math.log(factor) + 1.0 : 1.0);
  if (scaling.mscale && scaling.mscale_all_dim) {
    return grown(Number(scaling.mscale)) / grown(Number(scaling.mscale_all_dim));
  }
  return grown(1.0);
}

function toBytes(arr: Float32Array): Uint8Array {
  return new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
}

function buildRopeTables(
  meta: NativeArchMeta,
  seqLen: number,
  tableHeadSize: number,
  rotary: number,
  dtype: Dtype,
  theta: number,
  scaling: Record<string, unknown> | null,
): { real: Uint8Array; imag: Uint8Array } | null {
  if (dtype === "float32" && scaling === null) return null;
  const half = Math.floor(tableHeadSize / 2);
  const realF = new Float32Array(seqLen * half);
  const imagF = new Float32Array(seqLen * half);
  if (meta.rope === "proportional") {
    const rotHalf = Math.floor(rotary / 2);
    const freqs = ropeFrequencies(tableHeadSize, theta, scaling);
    for (let p = 0; p < seqLen; p++) {
      for (let i = 0; i < rotHalf; i++) {
        const angle = p * freqs[i];
        realF[p * half + i] = Math.cos(angle);
        imagF[p * half + i] = Math.sin(angle);
      }
    }
    return { real: toBytes(realF), imag: toBytes(imagF) };
  }
  const freqs = ropeFrequencies(tableHeadSize, theta, scaling);
  const magnitude = meta.yarnMagnitude ? ropeMagnitude(scaling) : 1.0;
  for (let p = 0; p < seqLen; p++) {
    for (let i = 0; i < half; i++) {
      const angle = p * freqs[i];
      realF[p * half + i] = Math.cos(angle) * magnitude;
      imagF[p * half + i] = Math.sin(angle) * magnitude;
    }
  }
  return { real: toBytes(realF), imag: toBytes(imagF) };
}

function buildLocalTables(seqLen: number, headSize: number, theta: number): { real: Uint8Array; imag: Uint8Array } {
  const half = Math.floor(headSize / 2);
  const freqs = ropeFrequencies(headSize, theta, null);
  const realF = new Float32Array(seqLen * half);
  const imagF = new Float32Array(seqLen * half);
  for (let p = 0; p < seqLen; p++) {
    for (let i = 0; i < half; i++) {
      const angle = p * freqs[i];
      realF[p * half + i] = Math.cos(angle);
      imagF[p * half + i] = Math.sin(angle);
    }
  }
  return { real: toBytes(realF), imag: toBytes(imagF) };
}

function parseIntList(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  return [...new Set(raw.map((v) => Math.trunc(Number(v))))].sort((a, b) => a - b);
}

function computeOutlierChannels(rawBytes: Uint8Array, dim: number): number[] {
  const count = Math.min(NATIVE_OUTLIER_CHANNELS, dim);
  if (count <= 0 || rawBytes.byteLength < dim * 4) return [];
  const aligned = new Uint8Array(dim * 4);
  aligned.set(rawBytes.subarray(0, dim * 4));
  const f32 = new Float32Array(aligned.buffer);
  const absVals = new Float32Array(dim);
  let maxVal = 0;
  for (let i = 0; i < dim; i++) {
    const v = Math.abs(f32[i]);
    absVals[i] = v;
    if (v > maxVal) maxVal = v;
  }
  const sortedVals = Array.from(absVals).sort((a, b) => a - b);
  const mid = Math.floor(dim / 2);
  const median = dim % 2 === 1 ? sortedVals[mid] : (sortedVals[mid - 1] + sortedVals[mid]) / 2;
  if (maxVal < NATIVE_OUTLIER_RATIO * median) return [];
  const indices = Array.from({ length: dim }, (_, i) => i);
  indices.sort((a, b) => absVals[b] - absVals[a] || a - b);
  return indices.slice(0, count).sort((a, b) => a - b);
}

function parseActivationMode(raw: unknown): "7" | "7-out" | "7-down" | "8" {
  if (raw === "7-out" || raw === "7-down" || raw === "8") return raw;
  return "7";
}

/** Build a forward.ts Plan in pure TypeScript matching Python engine/plan.py forward_plan(). */
export function buildNativeLlamaPlan(
  header: readonly number[],
  dtype: Dtype,
  options: Options,
  runtimeOpts: NativePlanOpts,
): Plan {
  const archName = typeof options.arch === "string" ? options.arch : "llama";
  const meta = NATIVE_ARCHES[archName] ?? NATIVE_ARCHES.llama;
  const [dim, hidden_dim, n_layers, n_heads, n_kv_heads, rawVocab, seq_len] = header.map((v) => Math.trunc(v));
  const vocab_size = Math.abs(rawVocab);
  const shared_classifier = rawVocab > 0;
  const head_size = (typeof options.head_dim === "number" && options.head_dim > 0) ? Math.trunc(options.head_dim) : Math.floor(dim / n_heads);
  const rotary = typeof options.rotary === "number" && options.rotary > 0 ? Math.trunc(options.rotary) : head_size;
  const theta = typeof options.rope_theta === "number" && options.rope_theta > 0 ? options.rope_theta : 10000;
  const eps = typeof options.rms_norm_eps === "number" && options.rms_norm_eps > 0 ? options.rms_norm_eps : 1e-5;
  const scaling = isRecord(options.rope_scaling) ? options.rope_scaling : null;

  const convolution: Convolution | null =
    meta.stateful === "convolution" && isRecord(options.convolution)
      ? { layers: String(options.convolution.layers), taps: Math.trunc(Number(options.convolution.taps)) }
      : null;

  const wideRaw = meta.wide && isRecord(options.wide) ? options.wide : null;
  const wideLayers = wideRaw ? parseIntList(wideRaw.layers) : [];
  const wideSet = new Set<number>(wideLayers);
  const wideHead = wideLayers.length > 0 && wideRaw ? Math.trunc(Number(wideRaw.head_dim)) : 0;
  const wideKvHeads = wideLayers.length > 0 && wideRaw && wideRaw.kv_heads != null ? Math.trunc(Number(wideRaw.kv_heads)) : n_kv_heads;

  const doubleLayers = meta.wide ? parseIntList(options.double) : [];
  const doubleSet = new Set<number>(doubleLayers);
  const singleLayers = Array.from({ length: n_layers }, (_, i) => i).filter((i) => !doubleSet.has(i));

  const sharedSources = new Map<number, number>();
  if (isRecord(options.kv_shared) && Array.isArray(options.kv_shared.layers) && Array.isArray(options.kv_shared.from)) {
    const len = Math.min(options.kv_shared.layers.length, options.kv_shared.from.length);
    for (let i = 0; i < len; i++) {
      sharedSources.set(Math.trunc(Number(options.kv_shared.layers[i])), Math.trunc(Number(options.kv_shared.from[i])));
    }
  }

  const localRaw = meta.local && isRecord(options.local) ? options.local : null;
  const localLayers = localRaw ? parseIntList(localRaw.layers) : [];
  const localSet = new Set<number>(localLayers);
  const localWindow = localLayers.length > 0 && localRaw ? Math.trunc(Number(localRaw.window)) : 0;
  const localTheta = localLayers.length > 0 && localRaw ? Number(localRaw.rope_theta) : 0;

  const unturned = meta.unturned ? parseIntList(options.unturned) : [];
  const unturnedSet = new Set<number>(unturned);

  const slots: Array<[boolean, number]> = [];
  let attPlace = 0;
  let statePlace = 0;
  for (let i = 0; i < n_layers; i++) {
    const isState = convolution !== null && convolution.layers[i] === "c";
    if (isState) {
      slots.push([true, statePlace++]);
    } else {
      slots.push([false, attPlace++]);
    }
  }

  const attending = slots.map(([st], i) => (st ? -1 : i)).filter((i) => i >= 0);
  const narrowLayers = attending.filter((i) => !wideSet.has(i));
  const narrowKept = narrowLayers.filter((i) => !sharedSources.has(i));
  const wideKept = wideLayers.filter((i) => !sharedSources.has(i));

  const tensors = externalTensors(header, dtype, options);
  const derived: Derived = {};
  const tableHeadSize = wideHead || head_size;
  const rope = buildRopeTables(meta, seq_len, tableHeadSize, rotary, dtype, theta, scaling);
  if (rope !== null) {
    derived.freq_cis_real = rope.real;
    derived.freq_cis_imag = rope.imag;
  }
  if (localLayers.length > 0) {
    const localRope = buildLocalTables(seq_len, head_size, localTheta);
    derived.local_cis_real = localRope.real;
    derived.local_cis_imag = localRope.imag;
  }

  const layers: Layer[] = slots.map(([state, place], layer) => {
    const isLocal = !state && localSet.has(layer);
    const isWide = wideSet.has(layer);
    const isDouble = doubleSet.has(layer);
    const head = isWide ? wideHead : head_size;
    const kv_heads = isWide ? wideKvHeads : n_kv_heads;
    const stack = isWide ? wideLayers.indexOf(layer) : narrowLayers.includes(layer) ? narrowLayers.indexOf(layer) : place;
    const ffn = isDouble ? doubleLayers.indexOf(layer) : singleLayers.indexOf(layer);
    const keptList = isWide ? wideKept : narrowKept;
    const kept = state ? place : keptList.indexOf(layer);
    const srcLayer = sharedSources.get(layer) ?? layer;
    const reads = state ? place : attending.indexOf(srcLayer);
    return {
      kind: state ? "convolution" : "attention",
      place,
      rope: !state && !unturnedSet.has(layer),
      window: isLocal ? localWindow : 0,
      local: isLocal,
      head,
      kv_heads,
      rotary: isLocal ? head : rotary,
      wide: isWide,
      stack,
      double: isDouble,
      ffn,
      kept,
      reads,
    };
  });

  const maxHead = Math.max(head_size, wideHead);
  const maxHidden = doubleLayers.length > 0 ? 2 * hidden_dim : hidden_dim;
  const qWidth = n_heads * maxHead;
  const kvWidth = wideLayers.length > 0 ? Math.max(n_kv_heads * head_size, wideKvHeads * wideHead) : n_kv_heads * head_size;
  const rotatedWidths = [...new Set([dim, qWidth, maxHidden])].sort((a, b) => a - b);

  let outliers: number[] = [];
  const wclsTensor = tensors.wcls;
  const rmsFinalTensor = tensors.rms_final_weight;
  if (runtimeOpts.int8 && runtimeOpts.read && wclsTensor && rmsFinalTensor && QUANTIZED_KINDS.has(wclsTensor.kind)) {
    outliers = computeOutlierChannels(runtimeOpts.read(rmsFinalTensor.offset, dim * 4), dim);
  }

  return {
    arch: meta.arch,
    dim,
    hidden_dim,
    n_layers,
    n_heads,
    n_kv_heads,
    head_size,
    vocab_size,
    seq_len,
    rotary,
    parallel_residual: Boolean(options.parallel_residual),
    kv_start: NATIVE_KV_START,
    rms_norm_eps: eps,
    shared_classifier,
    int8: runtimeOpts.int8,
    relaxed: runtimeOpts.relaxed,
    activations: parseActivationMode(options.activations),
    tensors,
    derived,
    outliers,
    linear: null,
    unturned,
    convolution,
    rotated: 0,
    half_kv: runtimeOpts.int8 && runtimeOpts.halfKv,
    tiled: Boolean(options.tiled),
    own_kinds: Boolean(options.kinds),
    layers,
    widths: { q: qWidth, kv: kvWidth, linear: null, rotated: rotatedWidths },
    activation: meta.activation,
    layer_norm: meta.layerNorm,
    gated_ffn: meta.gatedFfn,
    value_norm: meta.valueNorm,
    softcap: typeof options.softcap === "number" ? options.softcap : 0,
    score_softcap: typeof options.score_softcap === "number" ? options.score_softcap : 0,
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
  const plan = buildNativeLlamaPlan(header, dtype, options, {
    ...runtimeOpts,
    read: runtimeOpts.read ?? ((offset, length) => outside.read(offset, length)),
  });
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
  const unigramTok =
    !byteBpe && (options.tokenizer_kind === "unigram" || options.tokenizer_kind === "plamo")
      ? new UnigramTokenizer(vocabulary, plan.vocab_size, {
          kind: options.tokenizer_kind,
          nfkc: Boolean(options.nfkc),
          nfc: Boolean(options.nfc),
          collapse: Boolean(options.collapse),
          lowercase: Boolean(options.lowercase),
          prefixed:
            options.prefixed === "every" || options.prefixed === "wanting" || options.prefixed === "never"
              ? options.prefixed
              : false,
          spaced: Boolean(options.spaced),
          unknown: typeof options.unknown === "number" ? options.unknown : null,
        })
      : null;
  const spBpe = byteBpe || unigramTok ? null : new BpeTokenizer(vocabulary, plan.vocab_size);
  const encodeText = (text: string): number[] =>
    byteBpe ? byteBpe.encode(text) : unigramTok ? unigramTok.encode(text) : spBpe ? spBpe.encode(text) : [];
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
    const echo = settings.echo !== false;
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
    let echoed = !echo || prompt.length === 0;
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
        if (!echoed) {
          echoed = true;
          return { done: false, value: prompt };
        }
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
        } else if (unigramTok) {
          const decoded = decodeUtf8Streaming(pendingUtf8, unigramTok.decodeBytes(prev, nextId, bos));
          piece = decoded.text;
          pendingUtf8 = decoded.pending;
        } else if (spBpe) {
          const decoded = decodeUtf8Streaming(pendingUtf8, spBpe.decodeBytes(prev, nextId, bos));
          piece = decoded.text;
          pendingUtf8 = decoded.pending;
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
