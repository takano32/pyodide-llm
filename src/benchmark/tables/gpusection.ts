// "GPU" section planning, step retention, and Markdown assembly (T643.11, T900, T907, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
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
import type { Bridge, GpuFound, GpuSkipped, Result } from "./sections.ts";
export type { Bridge, GpuFound, GpuSkipped };
import type { BenchGpuResults, GpuInfo, GpuModel, ToBenchGpu, Verdicts } from "../../runtime/contracts/benchmark.ts";

const C = spec.constants, STEP = spec.copy.gpusection.step_names;
export const BRIDGE_ROUNDS = C.bridge_rounds;
export const MOBILE_GUARD_MAX_BUFFER_BYTES = C.mobile_guard_max_buffer_bytes;
export type GpuStepKey = Exclude<keyof BenchGpuResults, "bridge">;
export type GpuPlanned = { name: string; message: Exclude<ToBenchGpu, { step: "info" | "bridge" }> };
export type GpuMode = "quick" | "standard" | "full";
export type GpuPlanOptions = { deviceMemory?: number | null };

const GPU_WAYS: [string, { sample: boolean }][] = [["chosen on the GPU", { sample: true }]];

export function gpuMobileGuardReason(info: Pick<GpuInfo, "maxBufferSize">, options?: GpuPlanOptions): string | undefined {
  const maxBuffer = info.maxBufferSize;
  const lowBuffer = maxBuffer !== undefined && maxBuffer < MOBILE_GUARD_MAX_BUFFER_BYTES;
  const unknownMemory = options?.deviceMemory === null;
  const lowMemory = typeof options?.deviceMemory === "number" && options.deviceMemory < 4;
  if (lowBuffer && unknownMemory) return `skipped full-model GPU allocations (~1.24 GB) to avoid mobile OOM (max buffer ${fixed(maxBuffer / 2 ** 20, 0)} MiB, device memory not disclosed)`;
  if (lowBuffer) return `skipped full-model GPU allocations (~1.24 GB) to avoid OOM (max buffer ${fixed(maxBuffer / 2 ** 20, 0)} MiB < 1024 MiB)`;
  if (unknownMemory && maxBuffer === undefined) return "skipped full-model GPU allocations (~1.24 GB) to avoid mobile OOM (device memory and max buffer size not disclosed)";
  if (lowMemory) return `skipped full-model GPU allocations (~1.24 GB) to avoid OOM (device memory ${options.deviceMemory} GB < 4 GB)`;
  return undefined;
}

const isFullModelGpuStep = ({ message }: GpuPlanned): boolean =>
  message.step === "generate" || (message.step === "token" && message.model !== "llm-jp-3 150M");

function fullGpuSteps(packed: boolean | undefined, models: GpuModel[], check: GpuPlanned, nan: GpuPlanned): GpuPlanned[] {
  return [check, nan,
    ...BANDWIDTHS.map(([model, matrix]): GpuPlanned => ({ name: bandwidthName(model, matrix), message: { step: "bandwidth", shape: matrixOf(model, matrix) } })),
    ...models.flatMap((model): GpuPlanned[] => [{ name: `a token of ${model}`, message: { step: "token", model, kind: "widen" } },
      ...(packed ? [{ name: `a token of ${model}, packed int8`, message: { step: "token", model, kind: "packed" } } satisfies GpuPlanned] : [])]),
    ...GPU_WAYS.map(([label, how]): GpuPlanned => ({ name: `a token of Llama 3.2 1B, ${label}`, message: { step: "token", model: "Llama 3.2 1B", kind: "widen", ...how } })),
    { name: STEP.layer, message: { step: "layer" } },
    { name: STEP.layer_steps, message: { step: "layer steps" } },
    { name: STEP.generate, message: { step: "generate" } },
    { name: STEP.overhead, message: { step: "overhead" } },
    { name: STEP.ceilings, message: { step: "ceilings" } },
    { name: STEP.prompt, message: { step: "prompt", counts: [...C.prompt_counts] } },
    { name: STEP.ternary, message: { step: "ternary" } }];
}

export function gpuPlan({ packed, fallback, maxBufferSize }: Pick<GpuInfo, "packed" | "fallback" | "maxBufferSize">, models: GpuModel[], modeOrFull: boolean | GpuMode = false, options?: GpuPlanOptions): GpuPlanned[] {
  const mode: GpuMode = typeof modeOrFull === "string" ? modeOrFull : modeOrFull ? "full" : "standard";
  const check: GpuPlanned = { name: STEP.check, message: { step: "check" } };
  const nan: GpuPlanned = { name: STEP.nan, message: { step: "nan" } };
  if (fallback) return [check, nan];
  if (mode === "quick") return [check, { name: STEP.layer, message: { step: "layer" } }, { name: STEP.prompt, message: { step: "prompt", counts: [...C.mobile_prompt_counts] } }];
  if (mode === "standard") return [check, nan, { name: STEP.layer, message: { step: "layer" } }, { name: STEP.ceilings, message: { step: "ceilings" } }, { name: STEP.prompt, message: { step: "prompt", counts: [...C.quick_prompt_counts] } }];
  const allSteps = fullGpuSteps(packed, models, check, nan);
  return gpuMobileGuardReason({ maxBufferSize }, options) ? allSteps.filter((s) => !isFullModelGpuStep(s)) : allSteps;
}

export function gpuSkippedSteps({ packed, fallback, maxBufferSize }: Pick<GpuInfo, "packed" | "fallback" | "maxBufferSize">, models: GpuModel[], modeOrFull: boolean | GpuMode = false, options?: GpuPlanOptions): GpuSkipped | undefined {
  const mode: GpuMode = typeof modeOrFull === "string" ? modeOrFull : modeOrFull ? "full" : "standard";
  if (fallback || mode !== "full") return undefined;
  const reason = gpuMobileGuardReason({ maxBufferSize }, options);
  if (!reason) return undefined;
  const steps = fullGpuSteps(packed, models, { name: STEP.check, message: { step: "check" } }, { name: STEP.nan, message: { step: "nan" } }).filter(isFullModelGpuStep).map((s) => s.name);
  return steps.length ? { reason, steps } : undefined;
}

const KEEP_STEP: { [K in GpuStepKey]: (found: GpuFound, step: Step<BenchGpuResults[K]>) => void } = {
  info: (f, s) => { f.info = s; }, check: (f, s) => { f.check = s; }, nan: (f, s) => { f.nan = s; },
  bandwidth: (f, s) => { f.bandwidth.push(s); }, token: (f, s) => { f.token.push(s); },
  layer: (f, s) => { f.layer = s; }, "layer steps": (f, s) => { f["layer steps"] = s; },
  generate: (f, s) => { f.generate = s; }, overhead: (f, s) => { f.overhead = s; },
  ceilings: (f, s) => { f.ceilings = s; }, prompt: (f, s) => { f.prompt = s; }, ternary: (f, s) => { f.ternary = s; },
};

export function gpuKept<K extends GpuStepKey>(found: GpuFound, key: K, step: Step<BenchGpuResults[K]>): void {
  KEEP_STEP[key](found, step);
}

export function gpuNone(adapter: Step<GpuInfo>): Result<"gpu"> | undefined {
  const info = adapter.result;
  if (adapter.error) return { status: "error", markdown: adapter.error };
  if (info?.worker && info.adapter) return undefined;
  return { status: "none", markdown: info?.worker ? "navigator.gpu gave no adapter" : REASONS.noWebGpu };
}

export function gpuResult(found: GpuFound, bridge: Bridge, lost: string | undefined, cpu: Result<"cpu"> | undefined): Result<"gpu"> {
  const checked = found.check, check = checked?.result;
  const wrong = check && Object.values(check).some((v) => !v.ok && !v.error);
  const unchecked = checked?.error ?? (check && Object.values(check).find((v) => v.error))?.error;
  return { status: wrong ? "wrong" : unchecked || lost ? "error" : "ok", data: { found, bridge, lost }, ...gpuMarkdown(found, bridge, lost, cpu) };
}

export function gpuMarkdown(found: GpuFound, bridge: Bridge, lost: string | undefined, cpu: Result<"cpu"> | undefined) {
  const lines: string[] = [], said: string[] = [];
  const r: GpuInfo = found.info?.result ?? { worker: false };
  lines.push(`**Adapter**: ${r.adapter}${r.fallback ? " (a fallback adapter: the CPU in a GPU's place, each measured once, its speed no GPU's)" : ""}; max binding ${fixed((r.maxStorageBufferBindingSize ?? 0) / 2 ** 20, 0)} MiB, ` +
    `max buffer ${fixed((r.maxBufferSize ?? 0) / 2 ** 20, 0)} MiB, workgroup memory ${fixed((r.maxComputeWorkgroupStorageSize ?? 0) / 1024, 0)} KiB, ${r.maxComputeInvocationsPerWorkgroup} threads a workgroup, ` +
    `packed int8 dot ${yes(r.packed)}, shader-f16 ${yes(r.features?.includes("shader-f16"))}, subgroups ${yes(r.features?.includes("subgroups"))}${r.subgroupSizes ? ` (${r.subgroupSizes[0] === r.subgroupSizes[1] ? r.subgroupSizes[0] : r.subgroupSizes.join(" to ")} wide)` : ""}${r.timingSource ? `, timing ${r.timingSource}` : ""}`, "");
  if (lost) said.push(`**The device was lost** (${lost}): the times measured after it are not the GPU's.`);
  const check: Step<Verdicts> | undefined = found.check;
  if (check?.error) said.push(`**Shaders against JavaScript**: not checked (${check.error})`);
  lines.push(...said.flatMap((line) => [line, ""]));
  const verdicts = Object.entries(check?.result ?? {});
  if (found.skipped?.steps.length) lines.push(`**Skipped (mobile memory guard)**: ${found.skipped.reason} (${found.skipped.steps.join(", ")})`, "");
  if (check?.result) lines.push(`**Shaders against JavaScript**: ${verdicts.map(checkVerdict).join(", ")}`, "");
  said.push(...verdicts.filter(([, v]) => v.error || !v.ok).map(checkVerdict));
  const push = (block: string[]) => { if (block.length) lines.push("", ...block); };
  const nan = nanTable(found.nan);
  if (nan.length) lines.push(...nan);
  const ceilings = found.ceilings?.result, baseline = cpuBaseline(cpu), gpu = { fallback: r.fallback, lost, check: check?.result };
  push(matVecTable(found.bandwidth, check?.result, ceilings, { lost }));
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
