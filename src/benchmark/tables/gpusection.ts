// The section "GPU": its Markdown from the steps the page asked of its worker, and its state (T643.11: from the
// page's part, src/benchmark/gpu.ts, which asks the steps and keeps them).
// (T353: a part of src/bench.ts, which is the window that exports every name of these)
import { number as fixed, yes } from "./cells.ts";
import { cpuBaseline } from "./cpu.ts";
import { BANDWIDTHS, bandwidthName, checkVerdict, matVecTable, tokenTable, layerTable } from "./gpu.ts";
import { matrixOf } from "../../runtime/benchmark/gpu/models.ts";
import { layerStepsTable } from "./layersteps.ts";
import { generateTable } from "./generate.ts";
import { overheadMarkdown, ceilingsMarkdown, promptMarkdown } from "./prompt.ts";
import { ternaryTable } from "./ternary.ts";
import { nanTable } from "./nan.ts";
import { REASONS } from "../../runtime/forward/reasons.ts";
import type { Step } from "./cells.ts";
import type { Result } from "./sections.ts";
import type { Bandwidth, BenchGpuResults, GpuInfo, GpuModel, ToBenchGpu, TokenFound, Verdicts } from "../../runtime/contracts/benchmark.ts";

// the round trips the bridge is timed over (the page's gpuBridge() asks them)
export const BRIDGE_ROUNDS = 2000;
// what the bridge found: its µs a round trip, or why there is none
export type Bridge = { error?: string; microseconds?: number };
// T643.12: the steps the section keeps, by the step's key (contracts/benchmark.ts's BenchGpuResults), each with the name
// the page shows as it runs. The steps asked once are kept in their place; bandwidth (once a shape) and token (once a
// model and a way) in lists, in the order asked. The bridge is the section's own (Bridge).
type Once = Exclude<keyof BenchGpuResults, "bandwidth" | "token" | "bridge">;
export type GpuSkipped = { reason: string; steps: string[] };
export type GpuFound = { [Key in Once]?: Step<BenchGpuResults[Key]> } & { bandwidth: Step<Bandwidth>[]; token: Step<TokenFound>[]; skipped?: GpuSkipped };
// a step's key (the bridge is asked on its own, by the page's gpuBridge())
export type GpuStepKey = Exclude<keyof BenchGpuResults, "bridge">;
// a step as the plan asks it: the name the page shows, and the message
export type GpuPlanned = { name: string; message: Exclude<ToBenchGpu, { step: "info" | "bridge" }> };

// T135's candidate for a token (T134): the next token chosen on the GPU (the fewer dispatches are T150's layer)
const GPU_WAYS: [string, { sample: boolean }][] = [["chosen on the GPU", { sample: true }]];
const PROMPT_COUNTS = [1, 16, 64];

/** T643.12: the steps the section asks after the adapter's, in order, from what the adapter said (packed: the packed
 * int8 dot; fallback: a fallback adapter) and the models asked for. The page counts them before it asks the first
 * (T192: counted by hand, the last two read "N / N"). T182: a fallback adapter (SwiftShader in CI: the CPU in a GPU's
 * place) checks the shaders against JavaScript and times nothing: its times are no GPU's, and they took about 4
 * minutes a browser (the owner, 2026-09-27: what CI needs to know is that the GPU's path works). The timings are for a
 * real GPU, on the owner's devices. */
export type GpuMode = "quick" | "standard" | "full";
export type GpuPlanOptions = { deviceMemory?: number | null };
// T907: iPhone Safari exposes maxBufferSize = 683 MiB and hides navigator.deviceMemory;
// full-model GPU allocation steps (~1.24 GB for Llama 3.2 1B) trigger WebKit Jetsam OOM tab reloads.
export const MOBILE_GUARD_MAX_BUFFER_BYTES = 1024 * 2 ** 20;
const QUICK_PROMPT_COUNTS = [16, 64];
const MOBILE_PROMPT_COUNTS = [16];

/** T907: Returns a human-readable skip reason when full-model GPU allocations (~1.24 GB for Llama 3.2 1B)
 * risk mobile Jetsam OOM reloads (low maxBufferSize < 1024 MiB, Safari/unknown deviceMemory without a
 * desktop-class buffer limit, or deviceMemory < 4 GB). Returns undefined when unrestricted. */
export function gpuMobileGuardReason(info: Pick<GpuInfo, "maxBufferSize">, options?: GpuPlanOptions): string | undefined {
  const maxBuffer = info.maxBufferSize;
  const lowBuffer = maxBuffer !== undefined && maxBuffer < MOBILE_GUARD_MAX_BUFFER_BYTES;
  const unknownMemory = options?.deviceMemory === null;
  const lowMemory = typeof options?.deviceMemory === "number" && options.deviceMemory < 4;
  if (lowBuffer && unknownMemory) {
    return `skipped full-model GPU allocations (~1.24 GB) to avoid mobile OOM (max buffer ${fixed(maxBuffer / 2 ** 20, 0)} MiB, device memory not disclosed)`;
  }
  if (lowBuffer) {
    return `skipped full-model GPU allocations (~1.24 GB) to avoid OOM (max buffer ${fixed(maxBuffer / 2 ** 20, 0)} MiB < 1024 MiB)`;
  }
  if (unknownMemory && maxBuffer === undefined) {
    return "skipped full-model GPU allocations (~1.24 GB) to avoid mobile OOM (device memory and max buffer size not disclosed)";
  }
  if (lowMemory) {
    return `skipped full-model GPU allocations (~1.24 GB) to avoid OOM (device memory ${options.deviceMemory} GB < 4 GB)`;
  }
  return undefined;
}

function isFullModelGpuStep({ message }: GpuPlanned): boolean {
  if (message.step === "generate") return true;
  return message.step === "token" && message.model !== "llm-jp-3 150M";
}

function fullGpuSteps(packed: boolean | undefined, models: GpuModel[], check: GpuPlanned, nan: GpuPlanned): GpuPlanned[] {
  return [check, nan,
    // the GPU section of T94's stage 0, step by step as /gpu-test/ ran it
    ...BANDWIDTHS.map(([model, matrix]): GpuPlanned => ({ name: bandwidthName(model, matrix), message: { step: "bandwidth", shape: matrixOf(model, matrix) } })),
    ...models.flatMap((model): GpuPlanned[] => [{ name: `a token of ${model}`, message: { step: "token", model, kind: "widen" } },
      ...(packed ? [{ name: `a token of ${model}, packed int8`, message: { step: "token", model, kind: "packed" } } satisfies GpuPlanned] : [])]),
    // T135's candidate on Llama 3.2 1B: the token chosen on the GPU
    ...GPU_WAYS.map(([label, how]): GpuPlanned => ({ name: `a token of Llama 3.2 1B, ${label}`, message: { step: "token", model: "Llama 3.2 1B", kind: "widen", ...how } })),
    // T150: a layer of a token as separate steps and fused into fewer dispatches
    { name: "a layer of a token", message: { step: "layer" } },
    // T202: where a layer's time goes, step by step
    { name: "the steps of a layer", message: { step: "layer steps" } },
    // T151: tokens generated on the GPU, each read back as it comes against several a submission read back once
    { name: "tokens generated on the GPU", message: { step: "generate" } },
    { name: "what a token costs besides the weights", message: { step: "overhead" } },
    // T168: the ceilings just before the prompt, so that both are measured as warm as each other
    { name: "the device's ceilings", message: { step: "ceilings" } },
    { name: "a prompt all at once", message: { step: "prompt", counts: PROMPT_COUNTS } },
    // T270: ternary weights beside int8's (after the ceilings, which its table holds its reads against)
    { name: "ternary weights", message: { step: "ternary" } }];
}

export function gpuPlan({ packed, fallback, maxBufferSize }: Pick<GpuInfo, "packed" | "fallback" | "maxBufferSize">, models: GpuModel[], modeOrFull: boolean | GpuMode = false, options?: GpuPlanOptions): GpuPlanned[] {
  const mode: GpuMode = typeof modeOrFull === "string" ? modeOrFull : modeOrFull ? "full" : "standard";
  const check: GpuPlanned = { name: "the shaders against JavaScript", message: { step: "check" } };
  // T263: a NaN and infinities through this device's arithmetic, stores and conversions to float16 (a dispatch or two:
  // on a fallback adapter too, which says what CI's software adapters do)
  const nan: GpuPlanned = { name: "NaN and infinities", message: { step: "nan" } };
  if (fallback) return [check, nan];
  // T900: lightweight mobile-safe quick mode — shader check + 1-layer decode + 16-token prefill only (~15 MB GPU RAM).
  if (mode === "quick") {
    return [check,
      { name: "a layer of a token", message: { step: "layer" } },
      { name: "a prompt all at once", message: { step: "prompt", counts: MOBILE_PROMPT_COUNTS } }];
  }
  // Standard default: correctness + NaN/Inf + layer decode + device ceilings + prompt prefill (16 & 64 tokens).
  // Check "GPU: full breakdown (slower)" (or ?gpuFull=1) for all micro-benchmarks (bandwidth, token, layer steps, generate, overhead, ternary).
  if (mode === "standard") {
    return [check, nan,
      { name: "a layer of a token", message: { step: "layer" } },
      { name: "the device's ceilings", message: { step: "ceilings" } },
      { name: "a prompt all at once", message: { step: "prompt", counts: QUICK_PROMPT_COUNTS } }];
  }
  const allSteps = fullGpuSteps(packed, models, check, nan);
  if (gpuMobileGuardReason({ maxBufferSize }, options)) return allSteps.filter((s) => !isFullModelGpuStep(s));
  return allSteps;
}

/** T907: Returns the steps excluded by the mobile memory guard in full mode and the skip reason, or undefined if none. */
export function gpuSkippedSteps({ packed, fallback, maxBufferSize }: Pick<GpuInfo, "packed" | "fallback" | "maxBufferSize">, models: GpuModel[], modeOrFull: boolean | GpuMode = false, options?: GpuPlanOptions): GpuSkipped | undefined {
  const mode: GpuMode = typeof modeOrFull === "string" ? modeOrFull : modeOrFull ? "full" : "standard";
  if (fallback || mode !== "full") return undefined;
  const reason = gpuMobileGuardReason({ maxBufferSize }, options);
  if (!reason) return undefined;
  const check: GpuPlanned = { name: "the shaders against JavaScript", message: { step: "check" } };
  const nan: GpuPlanned = { name: "NaN and infinities", message: { step: "nan" } };
  const steps = fullGpuSteps(packed, models, check, nan).filter(isFullModelGpuStep).map((s) => s.name);
  return steps.length ? { reason, steps } : undefined;
}

const KEEP_STEP: { [K in GpuStepKey]: (found: GpuFound, step: Step<BenchGpuResults[K]>) => void } = {
  info: (found, step) => { found.info = step; },
  check: (found, step) => { found.check = step; },
  nan: (found, step) => { found.nan = step; },
  bandwidth: (found, step) => { found.bandwidth.push(step); },
  token: (found, step) => { found.token.push(step); },
  layer: (found, step) => { found.layer = step; },
  "layer steps": (found, step) => { found["layer steps"] = step; },
  generate: (found, step) => { found.generate = step; },
  overhead: (found, step) => { found.overhead = step; },
  ceilings: (found, step) => { found.ceilings = step; },
  prompt: (found, step) => { found.prompt = step; },
  ternary: (found, step) => { found.ternary = step; },
};

/** found with a step kept under its key: bandwidth and token at the end of their lists, the others in their place */
export function gpuKept<K extends GpuStepKey>(found: GpuFound, key: K, step: Step<BenchGpuResults[K]>): void {
  KEEP_STEP[key](found, step);
}

/** Why the GPU section does not run here, from the adapter's step: no WebGPU or no adapter is "none" (not in this
 * browser), and a step that failed (a device refused, T301) is the section's failure; undefined where it runs. */
export function gpuNone(adapter: Step<GpuInfo>): Result<"gpu"> | undefined {
  const info = adapter.result;
  if (adapter.error) return { status: "error", markdown: adapter.error };
  if (info?.worker && info.adapter) return undefined;
  return { status: "none", markdown: info?.worker ? "navigator.gpu gave no adapter" : REASONS.noWebGpu };
}

/** The GPU section from its steps: WRONG where the check found a shader wrong, failed where the shaders could not be
 * checked (or a tiled one could not run, T146) or the device was lost (a lost device answers every later wait at
 * once, and the times after it are no GPU's: T134's review). cpu: the CPU section's result, which the tables hold the
 * GPU against (T157). */
export function gpuResult(found: GpuFound, bridge: Bridge, lost: string | undefined, cpu: Result<"cpu"> | undefined): Result<"gpu"> {
  const checked = found.check, check = checked?.result;
  const wrong = check && Object.values(check).some((v) => !v.ok && !v.error);
  const unchecked = checked?.error ?? (check && Object.values(check).find((v) => v.error))?.error;
  return { status: wrong ? "wrong" : unchecked || lost ? "error" : "ok", data: { found, bridge, lost }, ...gpuMarkdown(found, bridge, lost, cpu) };
}

/** The section's Markdown, and of its lines those that say what went wrong (T227: a lost device, shaders not checked,
 * the verdicts that are not ok). cpu: the CPU section's result (T157: the CPU beside the GPU is the CPU section's
 * forward pass, written again when the CPU section runs after this one). */
export function gpuMarkdown(found: GpuFound, bridge: Bridge, lost: string | undefined, cpu: Result<"cpu"> | undefined) {
  const lines: string[] = [], said: string[] = [];
  const r: GpuInfo = found.info?.result ?? { worker: false };
  lines.push(`**Adapter**: ${r.adapter}${r.fallback ? " (a fallback adapter: the CPU in a GPU's place, each measured once, its speed no GPU's)" : ""}; max binding ${fixed((r.maxStorageBufferBindingSize ?? 0) / 2 ** 20, 0)} MiB, ` +
    `max buffer ${fixed((r.maxBufferSize ?? 0) / 2 ** 20, 0)} MiB, workgroup memory ${fixed((r.maxComputeWorkgroupStorageSize ?? 0) / 1024, 0)} KiB, ${r.maxComputeInvocationsPerWorkgroup} threads a workgroup, ` +
    `packed int8 dot ${yes(r.packed)}, shader-f16 ${yes(r.features?.includes("shader-f16"))}, subgroups ${yes(r.features?.includes("subgroups"))}${r.subgroupSizes ? ` (${r.subgroupSizes[0] === r.subgroupSizes[1] ? r.subgroupSizes[0] : r.subgroupSizes.join(" to ")} wide)` : ""}`, "");
  if (lost) said.push(`**The device was lost** (${lost}): the times measured after it are not the GPU's.`);
  const check: Step<Verdicts> | undefined = found.check;
  if (check?.error) said.push(`**Shaders against JavaScript**: not checked (${check.error})`);
  lines.push(...said.flatMap((line) => [line, ""]));
  // every verdict of the check in one line (checkVerdict()); those not ok are the section's own warnings
  const verdicts = Object.entries(check?.result ?? {});
  if (found.skipped?.steps.length) {
    lines.push(`**Skipped (mobile memory guard)**: ${found.skipped.reason} (${found.skipped.steps.join(", ")})`, "");
  }
  if (check?.result) lines.push(`**Shaders against JavaScript**: ${verdicts.map(checkVerdict).join(", ")}`, "");
  said.push(...verdicts.filter(([, v]) => v.error || !v.ok).map(checkVerdict));
  const push = (block: string[]) => { if (block.length) lines.push("", ...block); };
  const nan = nanTable(found.nan);
  if (nan.length) lines.push(...nan);
  const ceilings = found.ceilings?.result;
  push(matVecTable(found.bandwidth, check?.result, ceilings, { lost }));
  const baseline = cpuBaseline(cpu);
  const gpu = { fallback: r.fallback, lost, check: check?.result };
  push(tokenTable(found.token, baseline, gpu));
  push(layerTable(found.layer, check?.result, ceilings, gpu));
  push(layerStepsTable(found["layer steps"], check?.result, ceilings, gpu));
  push(generateTable(found.generate, check?.result, gpu));
  if (found.overhead) push(overheadMarkdown(found.overhead));
  if (found.ceilings) push(ceilingsMarkdown(found.ceilings));
  if (found.prompt) push(promptMarkdown(found.prompt, check?.result, ceilings, baseline, gpu, cpu));
  if (found.ternary) push(ternaryTable(found.ternary, ceilings, gpu));
  lines.push("", `**Bridge** (Atomics.wait ↔ Atomics.waitAsync, ${BRIDGE_ROUNDS} round trips): ${bridge.error ?? `${fixed(bridge.microseconds)} µs each`}`);
  return { markdown: lines.join("\n"), said };
}
