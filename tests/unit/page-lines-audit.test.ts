// T2036: Audit & contract unit tests for src/page/lines.ts covering strict TypeScript
// compliance, pure/lazy-load boundary, mobile 375px text-safety, i18n localization,
// and functional coverage of all exported line formatters.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { loadLocaleCatalog } from "../../src/page/i18n.ts";
import {
  answerMeta,
  CUT_MARK,
  firstInferenceHintText,
  gpuLine,
  loadLines,
  onGpu,
  onGpuSampled,
  partLine,
  progressLine,
  readyStatus,
  seconds,
  translatedSaid,
} from "../../src/page/lines.ts";
import type { Done, Ready } from "../../src/runtime/contracts/messages.ts";
import { SLOWER } from "../../src/runtime/updated.ts";

const ROOT = process.cwd();
const LINES_PATH = path.resolve(ROOT, "src/page/lines.ts");
const SOURCE = fs.readFileSync(LINES_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function makeDone(overrides: Partial<Done> = {}): Done {
  return {
    type: "done",
    text: "hello",
    tokens: 30,
    prompt_tokens: 10,
    seconds: 2.5,
    first_token_seconds: 0.42,
    tokens_per_second: 8.0,
    prompt_tokens_per_second: 25.0,
    threads: 1,
    gpuTokens: 0,
    gpuSampled: 0,
    ...overrides,
  };
}

function makeReady(overrides: Partial<Ready> = {}): Ready {
  return {
    type: "ready",
    backend: "simd",
    threads: 4,
    pyodide: "0.29.0",
    fromCache: false,
    overlapped: false,
    notKept: "",
    seconds: { pyodide: 1.25, download: 12.34, construct: 0.56 },
    ...overrides,
  };
}

describe("src/page/lines.ts strict TypeScript, purity & lazy-load boundary (T2036)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, type casts, or non-null assertions", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
  });

  it("stays pure (zero DOM globals) and imports no heavy runtime/WASM/GPU/Pyodide modules", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/\b(document|window|navigator|HTMLElement|localStorage)\b/);

    const valueImports = Array.from(SOURCE.matchAll(/^import\s+(?!type\s).*?from\s+["']([^"']+)["'];/gm)).map(
      (m) => m[1],
    );
    expect(valueImports).toEqual(["../runtime/updated.ts", "./i18n.ts"]);
    for (const spec of valueImports) {
      expect(spec).not.toContain("gpu");
      expect(spec).not.toContain("pyodide");
      expect(spec).not.toContain("kernels");
    }
  });
});

describe("src/page/lines.ts formatting, i18n, and mobile/a11y text contracts (T2036)", () => {
  it("formats seconds with 2 decimals under 10s and 1 decimal at >= 10s", () => {
    expect(seconds(0)).toBe("0.00 s");
    expect(seconds(9.994)).toBe("9.99 s");
    expect(seconds(10)).toBe("10.0 s");
    expect(seconds(123.45)).toBe("123.5 s");
  });

  it("formats readyStatus across Native WASM, Pyodide, multi-thread, GPU test flag, and outdated notice", () => {
    expect(
      readyStatus({
        name: "Qwen",
        backend: "simd",
        threads: 1,
        gpuTest: false,
        outdated: false,
      }),
    ).toBe("Qwen · simd · Native WASM");

    const full = readyStatus({
      name: "Qwen",
      backend: "relaxed",
      threads: 4,
      pyodide: "0.29.0",
      gpuNote: "WebGPU",
      gpuTest: true,
      outdated: true,
    });
    expect(full).toBe(`Qwen · relaxed, 4 threads, WebGPU (gpuTest) · Pyodide 0.29.0 · ${SLOWER}`);
    expect(full).not.toMatch(/<[a-z]/i);
  });

  it("formats progressLine for local file conversion and network download with speed/conversion share", () => {
    expect(progressLine({ name: "Local.gguf", received: 0, total: 0, converted: 0.429 })).toBe(
      "Local.gguf: 42 % converted",
    );
    expect(progressLine({ name: "Model", received: 5_000_000, total: 20_000_000 })).toBe("Model: 5.0 / 20.0 MB");
    expect(
      progressLine({ name: "Model", received: 5_000_000, total: 20_000_000, perSecond: 2_500_000, converted: 0.25 }),
    ).toBe("Model: 5.0 / 20.0 MB · 2.5 MB/s · 25 % converted");
  });

  it("formats loadLines and gpuLine across Native WASM, HF cache, local file, and translation()", () => {
    expect(
      loadLines(
        makeReady({ pyodide: "", seconds: { pyodide: 0, download: 1.5, construct: 0.2 }, fromCache: true }),
        { hf: "org/repo", file: false, translation: true },
      ),
    ).toEqual(["Native WASM · from the cache of this browser 1.50 s", "translation() 0.20 s"]);

    expect(
      loadLines(makeReady({ overlapped: true, notKept: "private mode" }), {
        hf: "",
        file: true,
        translation: false,
      }),
    ).toEqual([
      "Pyodide 1.25 s · read 12.3 s (at the same time)",
      "not kept for the next visit: private mode",
      "Llama() 0.56 s",
    ]);

    expect(
      gpuLine({
        type: "gpu",
        seconds: 0.85,
        matrices: "DP4A",
        attention: "flash",
        remembered: true,
        tokens: "matvec",
      }),
    ).toBe("WebGPU 0.85 s · DP4A (remembered) · flash · a token by matvec");
  });

  it("formats onGpu, onGpuSampled, translation parts/cuts, and answerMeta with e2e-compatible tokens", () => {
    expect(onGpu(makeDone({ gpuTokens: 0, prompt_tokens: 10 }))).toBe("");
    expect(onGpu(makeDone({ gpuTokens: 6, prompt_tokens: 10 }))).toBe(" (6 on WebGPU)");
    expect(onGpu(makeDone({ gpuTokens: 10, prompt_tokens: 10 }))).toBe(" on WebGPU");

    expect(onGpuSampled(makeDone({ gpuSampled: 0, sampled: 20 }))).toBe("");
    expect(onGpuSampled(makeDone({ gpuSampled: 5, sampled: 20 }))).toBe(" (5 on WebGPU)");
    expect(onGpuSampled(makeDone({ gpuSampled: 20, sampled: 20 }))).toBe(" on WebGPU");

    expect(partLine(1, 3)).toBe("Translating part 2 of 3…");
    expect(CUT_MARK).toBe(" […]");
    expect(translatedSaid({ chunks: 1, retries: 0, cut: 0 })).toBe("");
    expect(translatedSaid({ chunks: 3, retries: 1, cut: 2 })).toBe(" · 3 parts · 1 part translated again · 2 sentences cut");

    const greedy = answerMeta(makeDone(), { temperature: 0, topP: 1, seed: 42 }, "ModelA");
    expect(greedy.summary).toBe("ModelA · 30 tokens · 8.0 tok/s · greedy");
    expect(greedy.breakdown[1]).toMatch(/^prompt 10 tokens/);
    expect(greedy.breakdown[2]).toMatch(/^generated 20 tokens/);
    expect(greedy.seed).toBeUndefined();

    const sampled = answerMeta(
      makeDone({ threads: 4, chunks: 2 }),
      { temperature: 0.7, topP: 0.9, seed: 99 },
      "ModelB",
    );
    expect(sampled.summary).toContain("4 threads");
    expect(sampled.summary).toContain("temp 0.7");
    expect(sampled.summary).toContain("2 parts");
    expect(sampled.seed).toBe(99);
  });

  it("localizes firstInferenceHintText for ja/en across WebGPU, parallel CPU, and single-thread fallback", async () => {
    await loadLocaleCatalog("ja");
    const jaGpu = firstInferenceHintText({ gpu: "WebGPU active", threads: 4 }, "ja");
    const enGpu = firstInferenceHintText({ gpu: "WebGPU active", threads: 4 }, "en");
    expect(jaGpu).not.toBe(enGpu);
    expect(jaGpu).not.toContain("\n");
    expect(enGpu).not.toContain("\n");

    // Disabled GPU note must fall back to CPU hint even if backend mentions gpu
    const enParallel = firstInferenceHintText({ gpu: "no WebGPU (fallback)", backend: "gpu", threads: 4 }, "en");
    expect(enParallel).toContain("4");
    expect(enParallel).not.toBe(enGpu);

    // Non-finite or <= 1 thread count falls back to single-thread CPU hint
    const enSingle = firstInferenceHintText({ threads: Number.NaN }, "en");
    expect(enSingle.length).toBeGreaterThan(0);
    expect(enSingle).not.toBe(enParallel);
  });
});
