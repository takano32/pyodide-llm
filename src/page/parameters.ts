// src/page/parameters.ts (T643.9): the names of the model page's address, in one table, and the addresses the page
// writes with them. Nothing of a page is read here (no element, no address of its own: the caller hands it over), so
// Node imports it (tests/contracts/page-parts-check.ts). The names are what visitors' bookmarks, shared links and the README
// hold: none of them is renamed.
//
// The page reads its address through address.ts's `parameters`, which takes a name of this table and no other (tsc says
// a name that is not here); what it writes back is written here. The worker reads the address it is sent (search, of
// the load) with its own names (src/runtime/worker/runtime.ts, request.ts, pyodide.ts: ?gpuTest=, ?without=, ?pyodide=
// and the rest), which are the worker's and not this table's; /benchmark/ has its own (src/benchmark/).
import type { Sampled } from "../runtime/contracts/messages.ts";
import type { Model } from "./model.ts";
import { unlisted, unnamed } from "./repository.ts";

// What each name is for. "model": it names the model the page has (address.ts's named() reads them, addressOf()
// writes them, and only them, for the model chosen). "engine": how the model runs (settings.ts's switches and bits,
// which a reload keeps; remembered.ts's threads; T281, address.ts's weighed(): ?context=, the context a converted
// model is read at, over its entry's 4096, kept.ts's contextAsked()). "visit": what this visit does (measure once, the Service Worker of
// isolation.ts, which receiver.ts and remembered.ts hand ?coi= and ?offline=, the tests' GPU of draw.ts). T669,
// "translation": what a model that translates with PLaMo 3 Translate's request translates into (target.ts: ?target=
// a code of translating.ts's TARGETS, ?form= polite or plain), over what was chosen before. The
// generation settings are names too: the keys of Sampled, which fields.ts's LIMITS reads (one row each there).
export const NAMES = {
  model: "model", hf: "model", revision: "model", file: "model", checkpoint: "model", tokenizer: "model", template: "model", prompt: "model",
  without: "engine", kernel: "engine", bits: "engine", activations: "engine", cpuFfnLayers: "engine", specType: "engine", specNgramMatch: "engine", specNgramMin: "engine", specNgramMax: "engine", reasoning: "engine", reasoning_effort: "engine", threads: "engine", context: "engine", apiBase: "engine", apiModel: "engine",
  bench: "visit", coi: "visit", offline: "visit", gpuTest: "visit",
  target: "translation", form: "translation",
} as const;
/** a name the model page reads of its address */
export type Name = keyof typeof NAMES | keyof Sampled;

/** T3175.3: Parse ?cpuFfnLayers= URL parameter ("auto" or integer layer count 0..512). */
export function parseCpuFfnLayersParam(raw: string | null | undefined): "auto" | number | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim().toLowerCase();
  if (trimmed === "auto") return "auto";
  if (/^\d{1,3}$/.test(trimmed)) {
    const n = Number(trimmed);
    if (Number.isInteger(n) && n >= 0 && n <= 512) return n;
  }
  return undefined;
}

/** T3178.2: Supported draft-free n-gram speculative decoding modes (?specType=). */
export type SpecTypeMode = "ngram-map-k,ngram-mod" | "ngram-map-k" | "ngram-mod" | "dflash";

/** T3178.2: Parse ?specType= URL parameter ("ngram" alias -> "ngram-map-k,ngram-mod"). */
export function parseSpecTypeParam(raw: string | null | undefined): SpecTypeMode | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim().toLowerCase();
  if (trimmed === "ngram" || trimmed === "ngram-map-k,ngram-mod") return "ngram-map-k,ngram-mod";
  if (trimmed === "ngram-map-k") return "ngram-map-k";
  if (trimmed === "ngram-mod") return "ngram-mod";
  if (trimmed === "dflash") return "dflash";
  return undefined;
}

/** T3178.2: Parse bounded integer n-gram speculative parameter (?specNgramMatch/Min/Max=). */
export function parseSpecNgramIntParam(raw: string | null | undefined, minVal: number, maxVal: number): number | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim();
  if (!/^[0-9]+$/.test(trimmed)) return undefined;
  const n = Number(trimmed);
  if (!Number.isInteger(n) || n < minVal || n > maxVal) return undefined;
  return n;
}
/** what the page reads of an address: URLSearchParams is one, held to the names of the table */
export type Address = { get(name: Name): string | null };
const isNameKey = (key: string): key is keyof typeof NAMES => Object.hasOwn(NAMES, key);
/** the names that name a model, in the table's order */
export const MODEL_NAMES = Object.keys(NAMES).filter(isNameKey).filter((name) => NAMES[name] === "model");

/** The address with the names set to their values, or taken away (null), in the order they are given. */
export function addressWith(href: string, changes: { [name in Name]?: string | null }): string {
  const url = new URL(href);
  for (const [name, value] of Object.entries(changes)) {
    value === null || value === undefined ? url.searchParams.delete(name) : url.searchParams.set(name, value);
  }
  return url.href;
}

// The URL names the model the page has, however it was chosen (the list, the sheet, the folder), so that a reload
// (every switch of the panel reloads) or a shared link opens that model and no other (the review of T75 and T88:
// after ?hf=, choosing a model of the list and then a switch reloaded the Hugging Face model). A file of the disk
// has no address: its URL names nothing, and a reload opens the model remembered before it.
/** The address `href` with the names of a model (MODEL_NAMES) saying the one the page has now, and the rest as they were. */
export function addressOf(current: Model, href: string): string {
  const said: { [name in typeof MODEL_NAMES[number]]?: string } = {};
  const { url: address, template } = current;
  const named = unlisted(current);
  if (current.id !== "local") {
    said.model = current.id;
  } else if (named || address) {
    if (named) {
      said.hf = named.hf.repo;
      if (named.hf.revision !== "main") {
        said.revision = named.hf.revision;
      }
      // T505.3: and the file, where it is not the model.safetensors a repository is opened by: the one the visitor
      // named, or the GGUF that was the best there when the repository was looked at
      if (!unnamed(named)) {
        said.file = named.hf.weights;
      }
    } else if (address) {
      said.checkpoint = address.checkpoint;
      said.tokenizer = address.tokenizer;
    }
    for (const [name, value] of [["template", template], ["prompt", current.prompt]] as const) {
      if (value) {
        said[name] = value;
      }
    }
  }
  // (every name of a model taken away first, then the ones said set: the order a link was always written in)
  const cleared = addressWith(href, Object.fromEntries(MODEL_NAMES.map((name) => [name, null])));
  return addressWith(cleared, said);
}

export const SHARE_SUPPORTED_LOCALES = ["ja", "en"] as const;
export type ShareLocale = (typeof SHARE_SUPPORTED_LOCALES)[number];

export interface ShareableSettings {
  model?: string;
  locale?: ShareLocale;
  context?: number;
  bits?: 6 | 8;
  threads?: number;
  temperature?: number;
  topp?: number;
  steps?: number;
  seed?: number;
  reasoning?: boolean;
}

const SAFE_MODEL_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;
const SAFE_INT_RE = /^\d+$/;
const SAFE_FLOAT_RE = /^\d+(?:\.\d+)?$/;
const UNSAFE_SCHEME_RE = /(?:javascript|data|vbscript):/i;
const HTML_UNSAFE_RE = /[<>"'`]/;

export const SHARE_PARAM_BOUNDS = {
  context: { min: 128, max: 1_048_576 },
  threads: { min: 1, max: 128 },
  steps: { min: 0, max: 65_536 },
  seed: { min: 0, max: 2_147_483_647 },
  temperature: { min: 0, max: 2 },
  topp: { min: 0, max: 1 },
} as const;

function hasControlCharacters(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x1f || code === 0x7f) return true;
  }
  return false;
}

function hasUnsafeCharacters(value: string): boolean {
  return hasControlCharacters(value) || HTML_UNSAFE_RE.test(value) || UNSAFE_SCHEME_RE.test(value);
}

export function isSafeModelId(value: string): boolean {
  const trimmed = value.trim();
  if (!trimmed || trimmed.includes("..") || hasUnsafeCharacters(trimmed)) return false;
  return SAFE_MODEL_ID_RE.test(trimmed);
}

export function parseSafeLocale(value: string | null | undefined): ShareLocale | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (!trimmed || hasUnsafeCharacters(trimmed)) return undefined;
  const lower = trimmed.toLowerCase();
  if (/^ja(?:-[a-z0-9]{2,8})?$/.test(lower)) return "ja";
  if (/^en(?:-[a-z0-9]{2,8})?$/.test(lower)) return "en";
  return undefined;
}

function parseSafeBoundedInt(
  value: string | null | undefined,
  min: number,
  max: number,
): number | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (!trimmed || hasUnsafeCharacters(trimmed) || !SAFE_INT_RE.test(trimmed)) return undefined;
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) return undefined;
  return parsed;
}

function parseSafeBoundedFloat(
  value: string | null | undefined,
  min: number,
  max: number,
): number | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (!trimmed || hasUnsafeCharacters(trimmed) || !SAFE_FLOAT_RE.test(trimmed)) return undefined;
  const parsed = Number.parseFloat(trimmed);
  if (!Number.isFinite(parsed) || parsed < min || parsed > max) return undefined;
  return parsed;
}

function parseSafeBits(value: string | null | undefined): 6 | 8 | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  if (trimmed === "6") return 6;
  if (trimmed === "8") return 8;
  return undefined;
}

function parseSafeBooleanFlag(value: string | null | undefined): boolean | undefined {
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim().toLowerCase();
  if (trimmed === "1" || trimmed === "true") return true;
  if (trimmed === "0" || trimmed === "false") return false;
  return undefined;
}

function extractHashSearchParams(hash: string): URLSearchParams {
  if (!hash) return new URLSearchParams();
  let raw = hash.startsWith("#") ? hash.slice(1) : hash;
  if (raw.startsWith("?")) raw = raw.slice(1);
  if (!raw || !raw.includes("=")) return new URLSearchParams();
  return new URLSearchParams(raw);
}

export function sanitizeShareSettings(settings: ShareableSettings): ShareableSettings {
  const clean: ShareableSettings = {};
  if (typeof settings.model === "string" && isSafeModelId(settings.model)) {
    clean.model = settings.model.trim();
  }
  if (typeof settings.locale === "string") {
    const locale = parseSafeLocale(settings.locale);
    if (locale) clean.locale = locale;
  }
  if (
    typeof settings.context === "number" &&
    Number.isSafeInteger(settings.context) &&
    settings.context >= SHARE_PARAM_BOUNDS.context.min &&
    settings.context <= SHARE_PARAM_BOUNDS.context.max
  ) {
    clean.context = settings.context;
  }
  if (settings.bits === 6 || settings.bits === 8) {
    clean.bits = settings.bits;
  }
  if (
    typeof settings.threads === "number" &&
    Number.isSafeInteger(settings.threads) &&
    settings.threads >= SHARE_PARAM_BOUNDS.threads.min &&
    settings.threads <= SHARE_PARAM_BOUNDS.threads.max
  ) {
    clean.threads = settings.threads;
  }
  if (
    typeof settings.temperature === "number" &&
    Number.isFinite(settings.temperature) &&
    settings.temperature >= SHARE_PARAM_BOUNDS.temperature.min &&
    settings.temperature <= SHARE_PARAM_BOUNDS.temperature.max
  ) {
    clean.temperature = settings.temperature;
  }
  if (
    typeof settings.topp === "number" &&
    Number.isFinite(settings.topp) &&
    settings.topp >= SHARE_PARAM_BOUNDS.topp.min &&
    settings.topp <= SHARE_PARAM_BOUNDS.topp.max
  ) {
    clean.topp = settings.topp;
  }
  if (
    typeof settings.steps === "number" &&
    Number.isSafeInteger(settings.steps) &&
    settings.steps >= SHARE_PARAM_BOUNDS.steps.min &&
    settings.steps <= SHARE_PARAM_BOUNDS.steps.max
  ) {
    clean.steps = settings.steps;
  }
  if (
    typeof settings.seed === "number" &&
    Number.isSafeInteger(settings.seed) &&
    settings.seed >= SHARE_PARAM_BOUNDS.seed.min &&
    settings.seed <= SHARE_PARAM_BOUNDS.seed.max
  ) {
    clean.seed = settings.seed;
  }
  if (typeof settings.reasoning === "boolean") {
    clean.reasoning = settings.reasoning;
  }
  return clean;
}

export function assertValidShareSettings(settings: ShareableSettings): ShareableSettings {
  const clean = sanitizeShareSettings(settings);
  if (settings.model !== undefined && clean.model === undefined) {
    throw new Error("Invalid or unsafe model parameter");
  }
  if (settings.locale !== undefined && clean.locale === undefined) {
    throw new Error("Invalid or unsupported locale parameter");
  }
  if (settings.context !== undefined && clean.context === undefined) {
    throw new Error("Context length parameter out of range");
  }
  if (settings.bits !== undefined && clean.bits === undefined) {
    throw new Error("Quantization bits parameter must be 6 or 8");
  }
  if (settings.threads !== undefined && clean.threads === undefined) {
    throw new Error("Threads parameter out of range");
  }
  if (settings.temperature !== undefined && clean.temperature === undefined) {
    throw new Error("Temperature parameter out of range");
  }
  if (settings.topp !== undefined && clean.topp === undefined) {
    throw new Error("Top-p parameter out of range");
  }
  if (settings.steps !== undefined && clean.steps === undefined) {
    throw new Error("Steps parameter out of range");
  }
  if (settings.seed !== undefined && clean.seed === undefined) {
    throw new Error("Seed parameter out of range");
  }
  return clean;
}

export function parseShareParams(input: string | URL | URLSearchParams): ShareableSettings {
  let queryParams: URLSearchParams;
  let hashParams: URLSearchParams;
  if (input instanceof URLSearchParams) {
    queryParams = input;
    hashParams = new URLSearchParams();
  } else if (input instanceof URL) {
    queryParams = input.searchParams;
    hashParams = extractHashSearchParams(input.hash);
  } else {
    try {
      const parsed = new URL(input, "https://example.invalid");
      queryParams = parsed.searchParams;
      hashParams = extractHashSearchParams(parsed.hash);
    } catch {
      return {};
    }
  }

  const read = (key: string): string | null => queryParams.get(key) ?? hashParams.get(key);
  const rawModel = read("model");
  const parsed: ShareableSettings = {};

  if (typeof rawModel === "string" && isSafeModelId(rawModel)) {
    parsed.model = rawModel.trim();
  }
  const locale = parseSafeLocale(read("locale"));
  if (locale !== undefined) parsed.locale = locale;

  const context = parseSafeBoundedInt(
    read("context"),
    SHARE_PARAM_BOUNDS.context.min,
    SHARE_PARAM_BOUNDS.context.max,
  );
  if (context !== undefined) parsed.context = context;

  const bits = parseSafeBits(read("bits"));
  if (bits !== undefined) parsed.bits = bits;

  const threads = parseSafeBoundedInt(
    read("threads"),
    SHARE_PARAM_BOUNDS.threads.min,
    SHARE_PARAM_BOUNDS.threads.max,
  );
  if (threads !== undefined) parsed.threads = threads;

  const temperature = parseSafeBoundedFloat(
    read("temperature"),
    SHARE_PARAM_BOUNDS.temperature.min,
    SHARE_PARAM_BOUNDS.temperature.max,
  );
  if (temperature !== undefined) parsed.temperature = temperature;

  const topp = parseSafeBoundedFloat(
    read("topp"),
    SHARE_PARAM_BOUNDS.topp.min,
    SHARE_PARAM_BOUNDS.topp.max,
  );
  if (topp !== undefined) parsed.topp = topp;

  const steps = parseSafeBoundedInt(
    read("steps"),
    SHARE_PARAM_BOUNDS.steps.min,
    SHARE_PARAM_BOUNDS.steps.max,
  );
  if (steps !== undefined) parsed.steps = steps;

  const seed = parseSafeBoundedInt(
    read("seed"),
    SHARE_PARAM_BOUNDS.seed.min,
    SHARE_PARAM_BOUNDS.seed.max,
  );
  if (seed !== undefined) parsed.seed = seed;

  const reasoning = parseSafeBooleanFlag(read("reasoning"));
  if (reasoning !== undefined) parsed.reasoning = reasoning;

  return parsed;
}

const SHARE_PARAM_KEYS = [
  "model",
  "locale",
  "context",
  "bits",
  "threads",
  "temperature",
  "topp",
  "steps",
  "seed",
  "reasoning",
] as const;

export function serializeShareSettings(
  baseHref: string,
  settings: ShareableSettings,
  options?: { target?: "query" | "hash"; strict?: boolean },
): string {
  const clean = options?.strict
    ? assertValidShareSettings(settings)
    : sanitizeShareSettings(settings);
  const target = options?.target ?? "query";
  const dummyOrigin = "https://example.invalid";
  const isAbsolute = /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(baseHref);
  const url = new URL(baseHref, dummyOrigin);

  const entries: Array<[string, string | undefined]> = [
    ["model", clean.model],
    ["locale", clean.locale],
    ["context", clean.context !== undefined ? String(clean.context) : undefined],
    ["bits", clean.bits !== undefined ? String(clean.bits) : undefined],
    ["threads", clean.threads !== undefined ? String(clean.threads) : undefined],
    ["temperature", clean.temperature !== undefined ? String(clean.temperature) : undefined],
    ["topp", clean.topp !== undefined ? String(clean.topp) : undefined],
    ["steps", clean.steps !== undefined ? String(clean.steps) : undefined],
    ["seed", clean.seed !== undefined ? String(clean.seed) : undefined],
    ["reasoning", clean.reasoning !== undefined ? (clean.reasoning ? "1" : "0") : undefined],
  ];

  if (target === "hash") {
    const hashParams = extractHashSearchParams(url.hash);
    for (const key of SHARE_PARAM_KEYS) hashParams.delete(key);
    for (const [key, val] of entries) {
      if (val !== undefined) hashParams.set(key, val);
    }
    const serialized = hashParams.toString();
    url.hash = serialized ? `#${serialized}` : "";
  } else {
    for (const key of SHARE_PARAM_KEYS) url.searchParams.delete(key);
    for (const [key, val] of entries) {
      if (val !== undefined) url.searchParams.set(key, val);
    }
  }

  return isAbsolute ? url.href : `${url.pathname}${url.search}${url.hash}`;
}
