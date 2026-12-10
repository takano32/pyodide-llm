// src/page/fields.ts (T643.7, T959): the generation settings' tables, which settings.ts goes round: what the URL may
// set and within what, and the fields of the settings' sheet. Nothing of a page is read here, so Node imports it
// (tests/contracts/page-parts-check.ts). A setting the worker is sent is a key of Sampled
// (src/runtime/contracts/messages.ts): LIMITS holds every numeric key of it, or tsc says which is missing.
import type { Sampled } from "../runtime/contracts/messages.ts";
import type { Model } from "./model.ts";
import { SampledSettingsSchema, parseValue } from "../runtime/schemas.ts";

// the settings that have a range field in the sheet (index.html: an <input> of the id and an <output> of id + "-value")
type Fielded = "temperature" | "steps" | "topp" | "repetition_penalty" | "frequency_penalty" | "mirostat_tau";
type NumericSampled = Exclude<keyof Sampled, "stop" | "logit_bias">;
export type Settings = Sampled & Record<Fielded, number>;
// steps: 0 stands for as many tokens as the model's context holds, which is the default of every model
export const defaults = (current: Model): Settings => ({
  topp: 0.9,
  repetition_penalty: 1.0,
  frequency_penalty: 0,
  mirostat_tau: 5,
  ...current.generation,
});

// The URL may set each of them (T43, T959), so that a link reproduces an answer:
// ?temperature=0.7&seed=1234&steps=128&frequency_penalty=0.5&mirostat_mode=2&stop=END,###
export const LIMITS: Record<NumericSampled, { low: number; high: number; whole?: true }> = {
  temperature: { low: 0, high: 1.5 },
  topp: { low: 0.05, high: 1 },
  steps: { low: 0, high: 1 << 20, whole: true },
  repetition_penalty: { low: 1, high: 2 },
  seed: { low: 0, high: 0xffffffff, whole: true },
  top_k: { low: 0, high: 1 << 20, whole: true },
  min_p: { low: 0, high: 1 },
  presence_penalty: { low: 0, high: 2 },
  thinking: { low: 0, high: 1 << 20, whole: true },
  frequency_penalty: { low: 0, high: 2 },
  mirostat_mode: { low: 0, high: 2, whole: true },
  mirostat_tau: { low: 0.1, high: 20 },
  mirostat_eta: { low: 0.001, high: 1 },
  xtc_probability: { low: 0, high: 1 },
  xtc_threshold: { low: 0.001, high: 0.5 },
};
const NUMERIC_KEYS: readonly NumericSampled[] = [
  "temperature", "topp", "steps", "repetition_penalty", "seed", "top_k", "min_p", "presence_penalty", "thinking",
  "frequency_penalty", "mirostat_mode", "mirostat_tau", "mirostat_eta", "xtc_probability", "xtc_threshold",
];

/** Parse comma-separated stop strings, dropping empty items and capping count/length. */
export function parseStopStrings(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(",")) {
    const item = part.trim();
    if (!item || seen.has(item)) continue;
    seen.add(item);
    out.push(item.slice(0, 256));
    if (out.length >= 16) break;
  }
  return out;
}

/** What the link's parameters set of the settings. */
export function linkSettings(parameters: { get(name: keyof Sampled): string | null; getAll?: (name: keyof Sampled) => string[] }): Sampled {
  const linked: Sampled = {};
  for (const name of NUMERIC_KEYS) {
    const given = parameters.get(name);
    if (given === null) continue;
    const parsed = parseValue(SampledSettingsSchema.entries[name], Number(given));
    if (parsed !== undefined) linked[name] = parsed;
  }
  const rawStops = parameters.getAll ? parameters.getAll("stop") : (() => {
    const one = parameters.get("stop");
    return one === null ? [] : [one];
  })();
  if (rawStops.length > 0) {
    const stops = parseStopStrings(rawStops.join(","));
    if (stops.length > 0) linked.stop = stops;
  }
  return linked;
}

// The sheet's range fields: the element's id, the setting, and the words of its <output>. Steps are shown within the
// context (0, all of it, as its length), and a slider at the context's length is 0 again.
type Field = {
  id: string;
  key: Fielded;
  said: (value: number) => string;
  shown?: (value: number, longest: number) => number;
  taken?: (value: number, longest: number) => number;
};
export const FIELDS: readonly Field[] = [
  { id: "temperature", key: "temperature", said: (value) => (value ? value.toFixed(2) : "greedy") },
  {
    id: "steps",
    key: "steps",
    said: String,
    shown: (value, longest) => (value > 0 ? Math.min(value, longest) : longest),
    taken: (value, longest) => (value >= longest ? 0 : value),
  },
  { id: "topp", key: "topp", said: (value) => value.toFixed(2) },
  { id: "penalty", key: "repetition_penalty", said: (value) => value.toFixed(2) },
  { id: "frequency-penalty", key: "frequency_penalty", said: (value) => value.toFixed(2) },
  { id: "mirostat-tau", key: "mirostat_tau", said: (value) => value.toFixed(1) },
];

/** Whether the settings are other than the model's own ("all of the context" is the same setting whether it is
 * written as 0 or as the length of the context). */
export function changedFrom(settings: Settings, usual: Settings, longest: number): boolean {
  const whole = (count: number) => (count <= 0 || count >= longest ? 0 : count);
  const numericDiff = NUMERIC_KEYS.some((key) =>
    key === "steps" ? whole(settings.steps) !== whole(usual.steps) : settings[key] !== usual[key],
  );
  if (numericDiff) return true;
  const aStop = settings.stop ?? [];
  const bStop = usual.stop ?? [];
  return aStop.length !== bStop.length || aStop.some((v, i) => v !== bStop[i]);
}
