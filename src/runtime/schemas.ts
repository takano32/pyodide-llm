// src/runtime/schemas.ts (T798.1, T968.2): Zero-dependency runtime validation schemas for external
// boundaries (OPFS/Cache manifests, partial conversion journals, Hugging Face config/tree metadata,
// URL generation settings, and localStorage remembered state).
// Kept outside src/runtime/contracts/ because contracts/ holds erased types alone (contracts-check.ts).

export interface Schema<T> {
  readonly parse: (value: unknown) => { readonly ok: true; readonly value: T } | { readonly ok: false };
}

export interface ObjectSchema<T, Entries extends Record<string, Schema<unknown>>> extends Schema<T> {
  readonly entries: Entries;
}

type InferOutput<S> = S extends Schema<infer T> ? T : never;

const ok = <T>(value: T): { readonly ok: true; readonly value: T } => ({ ok: true, value });
const fail: { readonly ok: false } = { ok: false };

function isTyped<T>(v: unknown): v is T {
  return v !== undefined;
}

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const str = (): Schema<string> => ({ parse: (v) => (typeof v === "string" ? ok(v) : fail) });
const num = (): Schema<number> => ({ parse: (v) => (typeof v === "number" && !Number.isNaN(v) ? ok(v) : fail) });
const bool = (): Schema<boolean> => ({ parse: (v) => (typeof v === "boolean" ? ok(v) : fail) });
const unk = (): Schema<unknown> => ({ parse: (v) => ok(v) });

function picklist<const T extends readonly string[]>(values: T): Schema<T[number]> {
  return {
    parse: (v) => {
      if (typeof v !== "string") return fail;
      for (const item of values) {
        if (item === v) return ok(item);
      }
      return fail;
    },
  };
}

function arrayOf<T>(item: Schema<T>): Schema<T[]> {
  return {
    parse: (v) => {
      if (!Array.isArray(v)) return fail;
      const out: T[] = [];
      for (const el of v) {
        const res = item.parse(el);
        if (!res.ok) return fail;
        out.push(res.value);
      }
      return ok(out);
    },
  };
}

function recordOf<T>(valSchema: Schema<T>): Schema<Record<string, T>> {
  return {
    parse: (v) => {
      if (!isRecord(v)) return fail;
      const out: Record<string, T> = {};
      for (const [k, raw] of Object.entries(v)) {
        const res = valSchema.parse(raw);
        if (!res.ok) return fail;
        out[k] = res.value;
      }
      return ok(out);
    },
  };
}

function union2<A, B>(a: Schema<A>, b: Schema<B>): Schema<A | B> {
  return {
    parse: (v) => {
      const ra = a.parse(v);
      return ra.ok ? ra : b.parse(v);
    },
  };
}

function nullable<T>(inner: Schema<T>): Schema<T | null> {
  return { parse: (v) => (v === null ? ok(null) : inner.parse(v)) };
}

interface OptionalSchema<T> extends Schema<T | undefined> {
  readonly __optional: true;
}

interface DefaultSchema<T> extends Schema<T> {
  readonly __default: true;
}

function opt<T>(schema: Schema<T>): OptionalSchema<T> {
  return {
    __optional: true,
    parse: (v) => (v === undefined ? ok(undefined) : schema.parse(v)),
  };
}

function withDefault<T>(schema: Schema<T>, defaultValue: T): DefaultSchema<T> {
  return {
    __default: true,
    parse: (v) => (v === undefined ? ok(defaultValue) : schema.parse(v)),
  };
}

type ObjectOut<Shape extends Record<string, Schema<unknown>>> = {
  [K in keyof Shape as Shape[K] extends OptionalSchema<unknown> ? never : K]: InferOutput<Shape[K]>;
} & {
  [K in keyof Shape as Shape[K] extends OptionalSchema<unknown> ? K : never]?: InferOutput<Shape[K]>;
};

function objectSchema<Shape extends Record<string, Schema<unknown>>>(
  shape: Shape,
  loose: boolean,
): ObjectSchema<ObjectOut<Shape>, Shape> {
  return {
    entries: shape,
    parse: (v) => {
      if (!isRecord(v)) return fail;
      const out: Record<string, unknown> = loose ? { ...v } : {};
      for (const [key, spec] of Object.entries(shape)) {
        const raw = v[key];
        const res = spec.parse(raw);
        if (!res.ok) return fail;
        if (res.value !== undefined) {
          out[key] = res.value;
        }
      }
      if (!isTyped<ObjectOut<Shape>>(out)) return fail;
      return ok(out);
    },
  };
}

const strictObj = <Shape extends Record<string, Schema<unknown>>>(shape: Shape) => objectSchema(shape, false);
const looseObj = <Shape extends Record<string, Schema<unknown>>>(shape: Shape) => objectSchema(shape, true);

const finiteIn = (low: number, high: number): Schema<number> => ({
  parse: (v) => (typeof v === "number" && Number.isFinite(v) && v >= low && v <= high ? ok(v) : fail),
});

const wholeIn = (low: number, high: number): Schema<number> => ({
  parse: (v) => (typeof v === "number" && Number.isFinite(v) && v >= low && v <= high ? ok(Math.round(v)) : fail),
});

const boundedStr = (minLen: number, maxLen: number): Schema<string> => ({
  parse: (v) => (typeof v === "string" && v.length >= minLen && v.length <= maxLen ? ok(v) : fail),
});

export const DtypeSchema = picklist(["float32", "float16", "int8", "int6", "ternary", "binary"] as const);

export const ArchSchema = picklist([
  "llama",
  "gpt2",
  "neox",
  "qwen35",
  "lfm2",
  "lfm3",
  "gemma3",
  "gemma4",
  "spark",
  "plamo3",
  "gemma2",
  "bitnet",
  "phi3",
  "stablelm",
  "gpt_oss",
  "glm4",
  "exaone4",
] as const);

const LinearSchema = strictObj({
  every: num(),
  key_heads: num(),
  value_heads: num(),
  key_dim: num(),
  value_dim: num(),
  conv: num(),
});

const ConvolutionSchema = strictObj({
  layers: str(),
  taps: num(),
});

const RotatedSchema = strictObj({
  block: num(),
  signs: recordOf(unk()),
});

const WideSchema = strictObj({
  layers: arrayOf(num()),
  head_dim: num(),
  kv_heads: opt(num()),
  k_eq_v: opt(bool()),
});

const KvSharedSchema = strictObj({
  layers: arrayOf(num()),
  from: arrayOf(num()),
});

export const OptionsSchema = looseObj({
  dtype: opt(DtypeSchema),
  template: opt(str()),
  bias: opt(bool()),
  arch: opt(ArchSchema),
  qk_norm: opt(bool()),
  head_dim: opt(num()),
  linear: opt(nullable(LinearSchema)),
  rotated: opt(nullable(RotatedSchema)),
  convolution: opt(nullable(ConvolutionSchema)),
  kinds: opt(nullable(recordOf(union2(str(), arrayOf(str()))))),
  tiled: opt(nullable(bool())),
  wide: opt(nullable(WideSchema)),
  double: opt(nullable(arrayOf(num()))),
  kv_shared: opt(nullable(KvSharedSchema)),
  per_layer: opt(num()),
  attn_sinks: opt(bool()),
  post_norm: opt(bool()),
});

export const KeptHeadSchema = strictObj({
  file: str(),
  bytes: num(),
  config: opt(recordOf(unk())),
});

/** OPFS and Cache API manifest.json boundary (kept/place.ts's Manifest). */
export const KeptManifestSchema = looseObj({
  id: str(),
  name: str(),
  repo: str(),
  revision: str(),
  bytes: num(),
  options: OptionsSchema,
  saved: withDefault(num(), 0),
  longest: opt(num()),
  head: opt(KeptHeadSchema),
  converter: opt(num()),
  parts: opt(num()),
});

/** OPFS partial conversion resume journal progress.json boundary (kept/place.ts's PartialProgress). */
export const PartialProgressSchema = strictObj({
  id: str(),
  name: str(),
  repo: str(),
  revision: str(),
  dtype: str(),
  converter: num(),
  max_seq_len: num(),
  step: num(),
  begin: num(),
  done: num(),
  total: num(),
  bytes: num(),
  saved: num(),
});

/** Hugging Face config.json metadata boundary. */
export const HfConfigSchema = looseObj({
  model_type: opt(str()),
  architectures: opt(arrayOf(str())),
  vocab_size: opt(num()),
  hidden_size: opt(num()),
  num_hidden_layers: opt(num()),
  num_attention_heads: opt(num()),
  num_key_value_heads: opt(num()),
  intermediate_size: opt(num()),
  max_position_embeddings: opt(num()),
  rms_norm_eps: opt(num()),
  rope_theta: opt(num()),
  bos_token_id: opt(nullable(union2(num(), arrayOf(num())))),
  eos_token_id: opt(nullable(union2(num(), arrayOf(num())))),
  tie_word_embeddings: opt(bool()),
  head_dim: opt(num()),
});

/** Hugging Face repository tree listing entry (/api/models/:repo/tree/:rev). */
export const HfRepoEntrySchema = looseObj({
  type: str(),
  path: str(),
  size: opt(num()),
});

export const HfRepoTreeSchema = arrayOf(HfRepoEntrySchema);

const mirostatModeSchema: Schema<number> = {
  parse: (v) => {
    const r = wholeIn(0, 2).parse(v);
    return r.ok && (r.value === 0 || r.value === 2) ? r : fail;
  },
};

/** URL parameter / generation settings boundary (contracts/messages.ts's Sampled). */
export const SampledSettingsSchema = strictObj({
  temperature: opt(finiteIn(0, 1.5)),
  topp: opt(finiteIn(0.05, 1)),
  steps: opt(wholeIn(0, 1 << 20)),
  repetition_penalty: opt(finiteIn(1, 2)),
  seed: opt(wholeIn(0, 0xffffffff)),
  top_k: opt(wholeIn(0, 1 << 20)),
  min_p: opt(finiteIn(0, 1)),
  presence_penalty: opt(finiteIn(0, 2)),
  thinking: opt(wholeIn(0, 1 << 20)),
  frequency_penalty: opt(finiteIn(0, 2)),
  mirostat_mode: opt(mirostatModeSchema),
  mirostat_tau: opt(finiteIn(0.1, 20)),
  mirostat_eta: opt(finiteIn(0.001, 1)),
  xtc_probability: opt(finiteIn(0, 1)),
  xtc_threshold: opt(finiteIn(0.001, 0.5)),
  stop: opt(arrayOf(boundedStr(1, 256))),
  logit_bias: opt(recordOf(finiteIn(-100, 100))),
});

/** localStorage remembered state schemas (src/page/remembered.ts). */
export const CpuSpeedSchema = strictObj({
  GBps: opt(num()),
  threads: opt(num()),
  promptGMACs: opt(num()),
  ternary: opt(
    strictObj({
      token: opt(num()),
      prompt: opt(num()),
    }),
  ),
});

export const UsageSchema = strictObj({
  prompt: num(),
  written: num(),
});

export const AloneSchema = strictObj({
  key: str(),
  cpu: CpuSpeedSchema,
});

export const GpuRememberedSchema = strictObj({
  key: opt(str()),
  matrices: opt(str()),
  attention: opt(str()),
  tokens: opt(str()),
  tokenAttention: opt(str()),
  alone: opt(AloneSchema),
});

export const RememberedModelSchema = strictObj({
  id: str(),
  kept: opt(bool()),
});

export type KeptManifestInput = InferOutput<typeof KeptManifestSchema>;
export type PartialProgressInput = InferOutput<typeof PartialProgressSchema>;
export type HfConfigInput = InferOutput<typeof HfConfigSchema>;
export type SampledSettingsInput = InferOutput<typeof SampledSettingsSchema>;

/** Safely validate an already-parsed unknown value against a schema; returns undefined on failure. */
export function parseValue<T>(schema: Schema<T>, value: unknown): T | undefined {
  const result = schema.parse(value);
  return result.ok ? result.value : undefined;
}

/** Safely JSON.parse and validate a string against a schema; returns undefined on invalid JSON or schema mismatch. */
export function parseJson<T>(schema: Schema<T>, text: string | null | undefined): T | undefined {
  if (!text) return undefined;
  try {
    return parseValue(schema, JSON.parse(text));
  } catch {
    return undefined;
  }
}
