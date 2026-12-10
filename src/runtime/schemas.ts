// src/runtime/schemas.ts (T798.1): Valibot runtime validation schemas for external boundaries
// (OPFS/Cache manifests, partial conversion journals, Hugging Face config/tree metadata,
// URL generation settings, and localStorage remembered state).
// Kept outside src/runtime/contracts/ because contracts/ holds erased types alone (contracts-check.ts).
import * as v from "valibot";

export const DtypeSchema = v.picklist(["float32", "float16", "int8", "int6", "ternary", "binary"]);

export const ArchSchema = v.picklist([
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
]);

const LinearSchema = v.object({
  every: v.number(),
  key_heads: v.number(),
  value_heads: v.number(),
  key_dim: v.number(),
  value_dim: v.number(),
  conv: v.number(),
});

const ConvolutionSchema = v.object({
  layers: v.string(),
  taps: v.number(),
});

const RotatedSchema = v.object({
  block: v.number(),
  signs: v.record(v.string(), v.unknown()),
});

const WideSchema = v.object({
  layers: v.array(v.number()),
  head_dim: v.number(),
  kv_heads: v.optional(v.number()),
  k_eq_v: v.optional(v.boolean()),
});

const KvSharedSchema = v.object({
  layers: v.array(v.number()),
  from: v.array(v.number()),
});

export const OptionsSchema = v.looseObject({
  dtype: v.optional(DtypeSchema),
  template: v.optional(v.string()),
  bias: v.optional(v.boolean()),
  arch: v.optional(ArchSchema),
  qk_norm: v.optional(v.boolean()),
  head_dim: v.optional(v.number()),
  linear: v.optional(v.nullable(LinearSchema)),
  rotated: v.optional(v.nullable(RotatedSchema)),
  convolution: v.optional(v.nullable(ConvolutionSchema)),
  kinds: v.optional(v.nullable(v.record(v.string(), v.union([v.string(), v.array(v.string())])))),
  tiled: v.optional(v.nullable(v.boolean())),
  wide: v.optional(v.nullable(WideSchema)),
  double: v.optional(v.nullable(v.array(v.number()))),
  kv_shared: v.optional(v.nullable(KvSharedSchema)),
  per_layer: v.optional(v.number()),
});

export const KeptHeadSchema = v.object({
  file: v.string(),
  bytes: v.number(),
  config: v.optional(v.record(v.string(), v.unknown())),
});

/** OPFS and Cache API manifest.json boundary (kept/place.ts's Manifest). */
export const KeptManifestSchema = v.looseObject({
  id: v.string(),
  name: v.string(),
  repo: v.string(),
  revision: v.string(),
  bytes: v.number(),
  options: OptionsSchema,
  saved: v.optional(v.number(), 0),
  longest: v.optional(v.number()),
  head: v.optional(KeptHeadSchema),
  converter: v.optional(v.number()),
  parts: v.optional(v.number()),
});

/** OPFS partial conversion resume journal progress.json boundary (kept/place.ts's PartialProgress). */
export const PartialProgressSchema = v.object({
  id: v.string(),
  name: v.string(),
  repo: v.string(),
  revision: v.string(),
  dtype: v.string(),
  converter: v.number(),
  max_seq_len: v.number(),
  step: v.number(),
  begin: v.number(),
  done: v.number(),
  total: v.number(),
  bytes: v.number(),
  saved: v.number(),
});

/** Hugging Face config.json metadata boundary. */
export const HfConfigSchema = v.looseObject({
  model_type: v.optional(v.string()),
  architectures: v.optional(v.array(v.string())),
  vocab_size: v.optional(v.number()),
  hidden_size: v.optional(v.number()),
  num_hidden_layers: v.optional(v.number()),
  num_attention_heads: v.optional(v.number()),
  num_key_value_heads: v.optional(v.number()),
  intermediate_size: v.optional(v.number()),
  max_position_embeddings: v.optional(v.number()),
  rms_norm_eps: v.optional(v.number()),
  rope_theta: v.optional(v.number()),
  bos_token_id: v.optional(v.nullable(v.union([v.number(), v.array(v.number())]))),
  eos_token_id: v.optional(v.nullable(v.union([v.number(), v.array(v.number())]))),
  tie_word_embeddings: v.optional(v.boolean()),
  head_dim: v.optional(v.number()),
});

/** Hugging Face repository tree listing entry (/api/models/:repo/tree/:rev). */
export const HfRepoEntrySchema = v.looseObject({
  type: v.string(),
  path: v.string(),
  size: v.optional(v.number()),
});

export const HfRepoTreeSchema = v.array(HfRepoEntrySchema);

const finiteIn = (low: number, high: number) => v.pipe(v.number(), v.finite(), v.minValue(low), v.maxValue(high));
const wholeIn = (low: number, high: number) => v.pipe(finiteIn(low, high), v.transform(Math.round));

/** URL parameter / generation settings boundary (contracts/messages.ts's Sampled). */
export const SampledSettingsSchema = v.object({
  temperature: v.optional(finiteIn(0, 1.5)),
  topp: v.optional(finiteIn(0.05, 1)),
  steps: v.optional(wholeIn(0, 1 << 20)),
  repetition_penalty: v.optional(finiteIn(1, 2)),
  seed: v.optional(wholeIn(0, 0xffffffff)),
  top_k: v.optional(wholeIn(0, 1 << 20)),
  min_p: v.optional(finiteIn(0, 1)),
  presence_penalty: v.optional(finiteIn(0, 2)),
  thinking: v.optional(wholeIn(0, 1 << 20)),
  frequency_penalty: v.optional(finiteIn(0, 2)),
  mirostat_mode: v.optional(v.pipe(wholeIn(0, 2), v.check((n) => n === 0 || n === 2))),
  mirostat_tau: v.optional(finiteIn(0.1, 20)),
  mirostat_eta: v.optional(finiteIn(0.001, 1)),
  xtc_probability: v.optional(finiteIn(0, 1)),
  xtc_threshold: v.optional(finiteIn(0.001, 0.5)),
  stop: v.optional(v.array(v.pipe(v.string(), v.minLength(1), v.maxLength(256)))),
  logit_bias: v.optional(v.record(v.string(), finiteIn(-100, 100))),
});

/** localStorage remembered state schemas (src/page/remembered.ts). */
export const CpuSpeedSchema = v.object({
  GBps: v.optional(v.number()),
  threads: v.optional(v.number()),
  promptGMACs: v.optional(v.number()),
  ternary: v.optional(
    v.object({
      token: v.optional(v.number()),
      prompt: v.optional(v.number()),
    }),
  ),
});

export const UsageSchema = v.object({
  prompt: v.number(),
  written: v.number(),
});

export const AloneSchema = v.object({
  key: v.string(),
  cpu: CpuSpeedSchema,
});

export const GpuRememberedSchema = v.object({
  key: v.optional(v.string()),
  matrices: v.optional(v.string()),
  attention: v.optional(v.string()),
  tokens: v.optional(v.string()),
  tokenAttention: v.optional(v.string()),
  alone: v.optional(AloneSchema),
});

export const RememberedModelSchema = v.object({
  id: v.string(),
  kept: v.optional(v.boolean()),
});

export type KeptManifestInput = v.InferOutput<typeof KeptManifestSchema>;
export type PartialProgressInput = v.InferOutput<typeof PartialProgressSchema>;
export type HfConfigInput = v.InferOutput<typeof HfConfigSchema>;
export type SampledSettingsInput = v.InferOutput<typeof SampledSettingsSchema>;

/** Safely validate an already-parsed unknown value against a Valibot schema; returns undefined on failure. */
export function parseValue<TSchema extends v.BaseSchema<unknown, unknown, v.BaseIssue<unknown>>>(
  schema: TSchema,
  value: unknown,
): v.InferOutput<TSchema> | undefined {
  const result = v.safeParse(schema, value);
  return result.success ? result.output : undefined;
}

/** Safely JSON.parse and validate a string against a Valibot schema; returns undefined on invalid JSON or schema mismatch. */
export function parseJson<TSchema extends v.BaseSchema<unknown, unknown, v.BaseIssue<unknown>>>(
  schema: TSchema,
  text: string | null | undefined,
): v.InferOutput<TSchema> | undefined {
  if (!text) return undefined;
  try {
    return parseValue(schema, JSON.parse(text));
  } catch {
    return undefined;
  }
}
