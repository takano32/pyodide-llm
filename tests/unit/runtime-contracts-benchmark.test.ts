import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type {
  Alive,
  Answer,
  Answered,
  Asked,
  Aside,
  BenchGpuResults,
  CpuCeiling,
  CpuFound,
  CpuRow,
  DeviceFound,
  Failed,
  GpuInfo,
  GpuModel,
  LayerFound,
  LineFetched,
  LineFound,
  LinePaced,
  Lost,
  MemoryGrown,
  NanFound,
  NextgenFound,
  NextgenKernel,
  NextgenRow,
  PipelineCompileStats,
  Said,
  Staged,
  StorageInfo,
  StorageRun,
  ToBenchGpu,
  ToMemory,
  ToNextgen,
  ToSections,
  ToStorage,
  ToWaiter,
  Verdict,
  Waited,
} from "../../src/runtime/contracts/benchmark.ts";
import { contract } from "../contracts/contracts.ts";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

type Classified<Result> =
  | { kind: "staged"; value: Staged }
  | { kind: "alive"; value: Alive }
  | { kind: "lost"; value: Lost }
  | { kind: "answered"; value: Answered<Result> }
  | { kind: "failed"; value: Failed };

/** Mirrors src/benchmark/section.ts's ask() discrimination over Said<Result>. */
function classifySaid<Result>(msg: Said<Result>): Classified<Result> {
  if (msg.lost !== undefined) return { kind: "lost", value: msg };
  if (msg.alive === true) return { kind: "alive", value: msg };
  if (msg.stage !== undefined) return { kind: "staged", value: msg };
  if (msg.error !== undefined) return { kind: "failed", value: msg };
  return { kind: "answered", value: msg };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Validates an untrusted message envelope against the Said<unknown> runtime protocol invariants. */
function validateEnvelope(raw: unknown): { ok: true; kind: "staged" | "alive" | "lost" | "answered" | "failed" } | { ok: false; reason: string } {
  if (!isRecord(raw)) return { ok: false, reason: "message must be a plain object" };

  const hasStage = raw.stage !== undefined;
  const hasAlive = raw.alive !== undefined;
  const hasLost = raw.lost !== undefined;
  const hasResult = raw.result !== undefined;
  const hasError = raw.error !== undefined;
  const tags = [hasStage, hasAlive, hasLost, hasResult, hasError].filter(Boolean).length;

  if (tags === 0) return { ok: false, reason: "message has no discriminating field" };
  if (tags > 1) return { ok: false, reason: "message has mutually exclusive fields set simultaneously" };

  if (hasStage) {
    if (typeof raw.stage !== "string") return { ok: false, reason: "stage must be a string" };
    if (raw.at !== undefined && (typeof raw.at !== "number" || !Number.isInteger(raw.at) || raw.at < 0)) {
      return { ok: false, reason: "at must be a non-negative integer" };
    }
    if (raw.of !== undefined && (typeof raw.of !== "number" || !Number.isInteger(raw.of) || raw.of < 0)) {
      return { ok: false, reason: "of must be a non-negative integer" };
    }
    if (raw.part !== undefined && (typeof raw.part !== "number" || !Number.isFinite(raw.part) || raw.part < 0 || raw.part > 1)) {
      return { ok: false, reason: "part must be a finite number in [0, 1]" };
    }
    return { ok: true, kind: "staged" };
  }
  if (hasAlive) {
    if (raw.alive !== true) return { ok: false, reason: "alive must be literal true" };
    return { ok: true, kind: "alive" };
  }
  if (hasLost) {
    if (typeof raw.lost !== "string" || !/^.+: .+$/.test(raw.lost)) {
      return { ok: false, reason: 'lost must match "<reason>: <message>"' };
    }
    return { ok: true, kind: "lost" };
  }
  if (hasError) {
    if (typeof raw.error !== "string") return { ok: false, reason: "error must be a string" };
    return { ok: true, kind: "failed" };
  }
  return { ok: true, kind: "answered" };
}

describe("contracts/benchmark.ts AST and schema invariants", () => {
  const benchmark = contract("benchmark.ts");

  it("parses as a types-only contract and maps every worker step 1-to-1 with its results", () => {
    expect(benchmark.names.length).toBeGreaterThan(40);

    const workerPairs: readonly [string, string][] = [
      ["ToSections", "SectionsResults"],
      ["ToStorage", "StorageResults"],
      ["ToMemory", "MemoryResults"],
      ["ToBenchGpu", "BenchGpuResults"],
      ["ToNextgen", "NextgenResults"],
    ];

    for (const [toType, resultsType] of workerPairs) {
      const requestSteps = [...benchmark.membersOf(toType, "step").keys()].sort();
      const resultKeys = [...benchmark.keysOf(resultsType)].sort();
      expect(requestSteps).toEqual(resultKeys);
    }

    const askedWorkers = [...benchmark.keysOf("Asked")].sort();
    expect(askedWorkers).toEqual([
      "benchmark/gpu.js",
      "benchmark/memory.js",
      "benchmark/nextgen.js",
      "benchmark/sections.js",
      "benchmark/storage.js",
    ]);
  });

  it("declares expected GpuModel and NextgenKernel literal unions", () => {
    expect([...benchmark.literalsOf("GpuModel")].sort()).toEqual(["Llama 3.2 1B", "Llama 3.2 3B", "llm-jp-3 150M"]);
    expect([...benchmark.literalsOf("NextgenKernel")].sort()).toEqual([
      "ergo-moe",
      "mxfp4",
      "sparse-attn",
      "vit",
    ]);
  });

  it("is imported strictly with `import type` across src/", () => {
    const srcRoot = path.join(REPO_ROOT, "src");
    const files: string[] = [];
    const walkDir = (dir: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) walkDir(full);
        else if (/\.(ts|js|mjs|astro)$/.test(entry.name)) files.push(full);
      }
    };
    walkDir(srcRoot);

    let importsChecked = 0;
    for (const file of files) {
      const text = fs.readFileSync(file, "utf8");
      for (const [line] of text.matchAll(/^.*\bfrom\s+["'][^"'\n]*contracts\/benchmark\.ts["'].*$/gm)) {
        expect(line).toMatch(/^\s*import type\b/);
        importsChecked++;
      }
    }
    expect(importsChecked).toBeGreaterThan(20);
  });
});

describe("contracts/benchmark.ts message discrimination and edge cases", () => {
  it("classifies all Aside and Answer variants including boundary falsy values", () => {
    const staged: Staged = { stage: "compiling", at: 1, of: 4, part: 0.25 };
    const emptyStage: Staged = { stage: "" };
    const alive: Alive = { alive: true };
    const lost: Lost = { lost: "destroyed: device lost" };
    const answeredZero: Answered<number> = { step: "info", result: 0 };
    const answeredFalse: Answered<boolean> = { result: false };
    const failed: Failed = { step: "layer", error: "OOM" };
    const failedEmpty: Failed = { error: "" };

    expect(classifySaid<number>(staged).kind).toBe("staged");
    expect(classifySaid<number>(emptyStage).kind).toBe("staged");
    expect(classifySaid<number>(alive).kind).toBe("alive");
    expect(classifySaid<number>(lost).kind).toBe("lost");

    const okZero = classifySaid<number>(answeredZero);
    expect(okZero.kind).toBe("answered");
    if (okZero.kind === "answered") expect(okZero.value.result).toBe(0);

    const okFalse = classifySaid<boolean>(answeredFalse);
    expect(okFalse.kind).toBe("answered");
    if (okFalse.kind === "answered") expect(okFalse.value.result).toBe(false);

    const err = classifySaid<number>(failed);
    expect(err.kind).toBe("failed");
    if (err.kind === "failed") expect(err.value.error).toBe("OOM");

    const errEmpty = classifySaid<number>(failedEmpty);
    expect(errEmpty.kind).toBe("failed");
    if (errEmpty.kind === "failed") expect(errEmpty.value.error).toBe("");

    const asides: Aside[] = [staged, alive, lost];
    expect(asides).toHaveLength(3);
  });

  it("rejects malformed or conflicting untrusted message envelopes", () => {
    expect(validateEnvelope(null)).toEqual({ ok: false, reason: "message must be a plain object" });
    expect(validateEnvelope("hello")).toEqual({ ok: false, reason: "message must be a plain object" });
    expect(validateEnvelope([])).toEqual({ ok: false, reason: "message must be a plain object" });
    expect(validateEnvelope({})).toEqual({ ok: false, reason: "message has no discriminating field" });
    expect(validateEnvelope({ result: 1, error: "boom" })).toEqual({
      ok: false,
      reason: "message has mutually exclusive fields set simultaneously",
    });
    expect(validateEnvelope({ alive: true, stage: "running" })).toEqual({
      ok: false,
      reason: "message has mutually exclusive fields set simultaneously",
    });
    expect(validateEnvelope({ alive: false })).toEqual({ ok: false, reason: "alive must be literal true" });
    expect(validateEnvelope({ lost: "missing-colon" })).toEqual({
      ok: false,
      reason: 'lost must match "<reason>: <message>"',
    });
    expect(validateEnvelope({ stage: "step", part: 1.5 })).toEqual({
      ok: false,
      reason: "part must be a finite number in [0, 1]",
    });
    expect(validateEnvelope({ stage: "step", at: -1 })).toEqual({
      ok: false,
      reason: "at must be a non-negative integer",
    });

    expect(validateEnvelope({ stage: "warmup", at: 0, of: 3, part: 0 })).toEqual({ ok: true, kind: "staged" });
    expect(validateEnvelope({ alive: true })).toEqual({ ok: true, kind: "alive" });
    expect(validateEnvelope({ lost: "unknown: reset" })).toEqual({ ok: true, kind: "lost" });
    expect(validateEnvelope({ result: { ok: true } })).toEqual({ ok: true, kind: "answered" });
    expect(validateEnvelope({ error: "adapter unavailable" })).toEqual({ ok: true, kind: "failed" });
  });
});

describe("contracts/benchmark.ts worker payload contracts", () => {
  it("supports sections, storage, memory, and waiter payloads including fallback branches", () => {
    const reqSections: ToSections[] = [
      { step: "device" },
      { step: "cpu", threads: [1, 4] },
      { step: "line", site: { url: "/a.bin", bytes: 1024, range: true }, hf: { url: "/b.bin", bytes: 2048, range: false } },
    ];
    expect(reqSections).toHaveLength(3);

    const device: DeviceFound = {
      crossOriginIsolated: true,
      sharedMemory: true,
      simd: true,
      relaxedSimd: false,
      memory64: false,
      webgpu: true,
      opfs: true,
      syncHandle: true,
      waitAsync: true,
      cores: 8,
      memoryGB: null,
    };
    const ceilingOk: CpuCeiling<"GBps"> = { GBps: 32.5, passes: 5, ratio: 1.02 };
    const ceilingErr: CpuCeiling<"GBps"> = { error: "aborted", cutShort: true };
    const ceilingNone: CpuCeiling<"GBps"> = { none: "no simd" };
    const rowNone: CpuRow = { asked: 4, threads: 1, none: "no shared memory" };
    const rowOk: CpuRow = { asked: 4, threads: 4, msPerToken: 12.4, GBps: 18.2, promptMsPerToken: 4.1, finite: true };
    const cpuNone: CpuFound = { none: "wasm unavailable" };
    const cpuOk: CpuFound = {
      backend: "wasm-simd",
      shared: true,
      megabytes: 64,
      tokenMegabytes: 32,
      layerWeights: 16,
      rows: [rowNone, rowOk],
      ceilings: { read: [{ threads: 4, ...ceilingOk }], dot: { GMACs: 12.1, passes: 3, ratio: 1.01 } },
    };
    const fetchedOk: LineFetched = { status: 200, headersMs: 10, firstByteMs: 15, bytes: 1024, MBps: 50 };
    const fetchedErr: LineFetched = { error: "offline" };
    const paced: LinePaced[] = [{ rate: 10, slower: true }, { rate: 5, ...fetchedOk }];
    const line: LineFound = { site: fetchedOk, hf: fetchedErr, paced };

    const storageReq: ToStorage[] = [{ step: "info" }, { step: "run", mib: 16 }];
    const storageInfo: StorageInfo = { opfs: true, syncHandle: false, estimate: "unavailable" };
    const storageRun: StorageRun = {
      mib: 16,
      pieces: 16,
      openSeconds: 0.01,
      secondHandle: "rejected",
      truncateSeconds: 0.002,
      sequential: { seconds: 0.1, flushSeconds: 0.02 },
      scattered: { seconds: 0.2, flushSeconds: 0.03 },
      scatteredFlushEach: { seconds: 0.4, flushSeconds: 0.1 },
      read: { seconds: 0.05, wrong: 0 },
      reopen: "ok",
    };

    const memReq: ToMemory = { step: "grow", to: 2048, limit: 4096 };
    const memRes: MemoryGrown = { held: 1024, maximum: null, refused: "RangeError" };

    const sab = new SharedArrayBuffer(16);
    const waiterReq: ToWaiter = { memory: sab, rounds: 10, timeoutMs: 500 };
    const waiterRes: Waited = { microseconds: 42.5, timedOut: false, completedRounds: 10 };

    expect(device.cores).toBe(8);
    expect([ceilingOk, ceilingErr, ceilingNone]).toHaveLength(3);
    expect(cpuNone.none).toBe("wasm unavailable");
    expect(cpuOk.rows).toHaveLength(2);
    expect(line.paced).toHaveLength(2);
    expect(storageReq).toHaveLength(2);
    expect(storageInfo.opfs).toBe(true);
    expect(storageRun.read.wrong).toBe(0);
    expect(memReq.to).toBe(2048);
    expect(memRes.refused).toBe("RangeError");
    expect(waiterReq.rounds).toBe(10);
    expect(waiterRes.completedRounds).toBe(10);
  });

  it("supports GPU and nextgen benchmark contracts including compileStats and error fallbacks", () => {
    const model: GpuModel = "Llama 3.2 1B";
    const gpuReq: ToBenchGpu = { step: "token", model, kind: "packed", sample: true };
    const gpuNoWebGpu: GpuInfo = { worker: false };
    const gpuFull: GpuInfo = {
      worker: true,
      adapter: "Apple M3",
      fallback: false,
      maxStorageBufferBindingSize: 134217728,
      maxBufferSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeInvocationsPerWorkgroup: 1024,
      subgroupSizes: [32, 32],
      features: ["shader-f16"],
      wgsl: ["packed_4x8_integer_dot_product"],
      packed: true,
    };
    const verdict: Verdict = { ok: true, worstRelative: 1e-4, tokens: 16, edge: 0 };
    const compileStats: PipelineCompileStats = { pipelineCount: 12, compileMs: 45.2, layoutHits: 9, layoutMisses: 3 };
    const layer: LayerFound = {
      model,
      pos: 128,
      layers: 16,
      copies: 2,
      GB: 1.2,
      rows: [{ form: "fused", check: "layer", base: "int8", fused: true, subgroups: true, msPerLayer: 0.45 }],
      compileStats,
    };
    const nan: NanFound = {
      cases: [
        { name: "qnan", kind: "float", got: 0x7fc00000, stored: Number.NaN },
        { name: "f16_inf", kind: "half", none: "no shader-f16" },
        { name: "flag_nan", kind: "flag", error: "device lost" },
      ],
    };

    const nextgenReq: ToNextgen = { step: "nextgen", rounds: 5 };
    const kernels: NextgenKernel[] = ["mxfp4", "ergo-moe", "sparse-attn", "vit"];
    const rows: NextgenRow[] = [
      { kernel: "mxfp4", label: "MXFP4 MatVec", shape: "1024x1024", cpuMs: 2.0, gpuMs: 0.4, speedup: 5.0 },
      { kernel: "ergo-moe", label: "Ergo MoE", shape: "6x2", cpuMs: 1.5, gpuNone: "no webgpu" },
      { kernel: "sparse-attn", label: "Sparse Attn", shape: "512", cpuError: "oom", gpuError: "timeout" },
    ];
    const nextgen: NextgenFound = { webgpu: true, adapter: "Apple M3", fallback: false, rows };

    const askedGpuAnswer: Answer<BenchGpuResults["layer"]> = { step: "layer", result: layer };
    const askedNextgenAnswer: Answer<Asked["benchmark/nextgen.js"]["results"]["nextgen"]> = {
      step: "nextgen",
      result: nextgen,
    };

    expect(gpuReq.model).toBe("Llama 3.2 1B");
    expect(gpuNoWebGpu.worker).toBe(false);
    expect(gpuFull.packed).toBe(true);
    expect(verdict.ok).toBe(true);
    expect(layer.compileStats?.pipelineCount).toBe(12);
    expect(nan.cases).toHaveLength(3);
    expect(nextgenReq.rounds).toBe(5);
    expect(kernels).toHaveLength(4);
    expect(askedGpuAnswer.result?.layers).toBe(16);
    expect(askedNextgenAnswer.result?.rows).toHaveLength(3);
  });
});
