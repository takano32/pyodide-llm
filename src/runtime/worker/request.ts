// worker/request.ts (T378.3): what the page asked for with the load that is going on, and with the benchmark's rounds.
// This module alone sets these: the others say what happened (a load was asked for, the page path found a number of
// threads, a round began) and read the names.
// A module of worker.ts, which a bundler links (T367.3). It imports nothing (but types, which are no import once built).

import type { Asked, GpuAsked, ThreadsAsked } from "../contracts/messages.ts";

// what the page's own URL said to leave out (T52), as the first message says it: a load has these unless it is a round
// of the benchmark, which comes back to them (T77)
let pageSwitches: string[] | undefined;
const ACTIVATION_MODES = ["7", "7-out", "7-down", "8"] as const;
export type ActivationMode = (typeof ACTIVATION_MODES)[number];
let pageActivations: ActivationMode | undefined;
// Only what the engine has a fallback for. A name it does not know is refused there, and the page says so.
function switchesOf(search: string | undefined): string[] {
  const parameters = new URLSearchParams(typeof search === "string" ? search : "");
  const seen = new Set<string>();
  const names: string[] = [];
  for (const raw of (parameters.get("without") ?? "").split(",")) {
    const name = raw.trim();
    if (name && !seen.has(name)) {
      seen.add(name);
      names.push(name);
    }
  }
  if (parameters.get("kernel") === "off" && !seen.has("kernels")) {
    names.push("kernels");
  }
  return names;
}

// T93 stage 2: what the page asked about the number of threads ({ fixed, remembered, hint })
export let threadsRequest: ThreadsAsked | undefined;
// what the page kept of the GPU's shaders for the model asked for ({ remembered }), as threadsRequest
export let gpuRequest: GpuAsked | undefined;
/** T3175.3: Hybrid CPU FFN offload setting from ?cpuFfnLayers= ("auto" or explicit layer count). */
export let pageCpuFfnLayers: "auto" | number | undefined;
/** T3178.2: Draft-free n-gram speculative decoding config from ?specType= & ?specNgram*= */
export type WorkerSpecType = "ngram-map-k,ngram-mod" | "ngram-map-k" | "ngram-mod" | "dflash";
export let pageSpecType: WorkerSpecType | undefined;
export let pageSpecNgramMatch: number | undefined;
export let pageSpecNgramMin: number | undefined;
export let pageSpecNgramMax: number | undefined;

export function parseSpecType(raw: string | null | undefined): WorkerSpecType | undefined {
  if (!raw) return undefined;
  const t = raw.trim().toLowerCase();
  if (t === "ngram" || t === "ngram-map-k,ngram-mod") return "ngram-map-k,ngram-mod";
  if (t === "ngram-map-k") return "ngram-map-k";
  if (t === "ngram-mod") return "ngram-mod";
  if (t === "dflash") return "dflash";
  return undefined;
}

export function parseSpecNgramInt(raw: string | null | undefined, minVal: number, maxVal: number): number | undefined {
  if (!raw) return undefined;
  const t = raw.trim();
  if (!/^[0-9]+$/.test(t)) return undefined;
  const n = Number(t);
  return Number.isInteger(n) && n >= minVal && n <= maxVal ? n : undefined;
}

export function parseCpuFfnLayers(raw: string | null | undefined): "auto" | number | undefined {
  if (!raw) return undefined;
  const trimmed = raw.trim().toLowerCase();
  if (trimmed === "auto") return "auto";
  if (/^\d{1,3}$/.test(trimmed)) {
    const n = Number(trimmed);
    if (Number.isInteger(n) && n >= 0 && n <= 512) return n;
  }
  return undefined;
}
// the URL of the site's root, which the page hands with a load (T367.3): models/ is under it
export let root: string | undefined;
// T242: the switches of each load the page says will follow on the model of its init, or undefined (pool.ts's pooledWeights())
export let loadsAhead: string[][] | undefined;
// the benchmark's rounds are running (T45); see worker.ts's bench message
export let benching = false;
// the switches of the round that is going on, or undefined
let round: string[] | undefined;

/** An init or a load came: what it asks for besides the model. (The root stays where a load says none.) */
export function loadAsked(data: Asked): void {
  if (!data || typeof data !== "object") {
    throw new Error("loadAsked requires a request object");
  }
  if (pageSwitches === undefined) {
    const search = typeof data.search === "string" ? data.search : "";
    pageSwitches = switchesOf(search);
    const params = new URLSearchParams(search);
    const act = params.get("activations");
    const matchedAct = ACTIVATION_MODES.find((m) => m === act);
    if (matchedAct) pageActivations = matchedAct;
    pageCpuFfnLayers = parseCpuFfnLayers(params.get("cpuFfnLayers"));
    pageSpecType = parseSpecType(params.get("specType"));
    pageSpecNgramMatch = parseSpecNgramInt(params.get("specNgramMatch"), 1, 32);
    pageSpecNgramMin = parseSpecNgramInt(params.get("specNgramMin"), 1, 64);
    pageSpecNgramMax = parseSpecNgramInt(params.get("specNgramMax"), 1, 128);
  }
  threadsRequest = data.threads;
  gpuRequest = data.gpu;
  if (typeof data.root === "string" && data.root.length > 0) {
    root = data.root; // (T367.3: the site's root, where models/ is; the page knows it)
  }
  loadsAhead = Array.isArray(data.ahead)
    ? data.ahead
        .filter((entry) => Array.isArray(entry))
        .map((entry) => entry.filter((item): item is string => typeof item === "string"))
    : undefined; // (T242; a load of the model page says none)
}

/** T184: the page path found the number of threads: the rounds that follow load the model again on that count */
export function threadsFound(count: number): void {
  if (typeof count !== "number" || !Number.isInteger(count) || count < 1) {
    throw new Error(`threadsFound count must be a positive integer, got ${count}`);
  }
  threadsRequest = { ...threadsRequest, remembered: count };
}

export function roundsBegan(): void {
  benching = true;
}
/** A round of the benchmark loads the model with its own switches (T45) */
export function roundBegan(without: string[]): void {
  if (!Array.isArray(without)) {
    throw new Error("roundBegan requires a switches array");
  }
  const next: string[] = [];
  for (const name of without) {
    if (typeof name !== "string") {
      throw new Error(`roundBegan switch must be a string, got ${typeof name}`);
    }
    const trimmed = name.trim();
    if (trimmed) next.push(trimmed);
  }
  round = next;
}
// also when a round failed or a change of model cancelled it (the review of T76): the next model must not load with a
// round's switches off while the panel shows them on
export function roundsEnded(): void {
  round = undefined; // (the page's again, not a round's)
  benching = false;
}

/** The optimizations the load going on leaves out (T52): a round's own, else the page's (?without=relaxed,sampler,
 * and ?kernel=off as it always was) */
export const switchesNow = (): string[] => round ?? pageSwitches ?? [];

/** T292: the activation rounding mode asked by ?activations=, if any (overrides an entry's default). */
export const activationsNow = (): ActivationMode | undefined => pageActivations;
