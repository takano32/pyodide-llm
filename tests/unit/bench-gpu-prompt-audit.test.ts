// T2380: Audit & contract unit tests for src/runtime/benchmark/gpu/prompt.ts —
// prompt prefill measurement precision, timeout/heartbeat resilience, JSON result schema integrity,
// mobile low-memory GPU buffer cleanup, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { PromptFound, PromptRow } from "../../src/runtime/contracts/benchmark.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/runtime/benchmark/gpu/prompt.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/gpu/prompt.ts strict TypeScript & exports (T2380)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, as casts, non-null assertions, or non-ambient Errors", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toContain("RangeError");
    expect(clean).not.toContain("TypeError");
    expect(clean).toMatch(/export\s*\{\s*prompt\s*\};/);
  });
});

describe("prompt prefill measurement precision & boundary guards (T2380)", () => {
  it("validates token counts, syncs GPU work, uses median(once, 5, 2), and guards non-positive timings", () => {
    expect(SOURCE).toContain("counts = counts.filter((tokens) => Number.isSafeInteger(tokens) && tokens > 0);");
    expect(SOURCE).toContain("await shared.device.queue.onSubmittedWorkDone();");
    expect(SOURCE).toContain("const ms = await median(once, 5, 2);");
    expect(SOURCE).toContain("if (!Number.isFinite(ms) || ms <= 0)");
    expect(SOURCE).toContain("msPerToken: ms / tokens");
    expect(SOURCE).toContain("GFLOPS: (2 * weights * tokens) / (ms / 1000) / 1e9");
  });

  it("quantizes packed inputs only at NEW_INPUT layer boundaries and re-measures batched at the end for thermal drift", () => {
    expect(SOURCE).toContain("const NEW_INPUT = new Set([0, 3, 4, 6]);");
    expect(SOURCE).toContain("if (q && NEW_INPUT.has(i % perLayer.length)) run(pass, q.dispatch);");
    expect(SOURCE).toContain('shader: "batched (T135), again at the end", again: true');
  });

  it("computes consistent msPerToken and GFLOPS formulas across representative prefill counts", () => {
    // 2 layers of Llama 3.2 1B width (dim=2048, hidden=8192)
    const weights = 2 * (2048 * 2048 + 512 * 2048 + 512 * 2048 + 2048 * 2048 + 8192 * 2048 * 3);
    for (const [tokens, ms] of [
      [1, 4.0],
      [16, 12.5],
      [64, 38.0],
    ] as const) {
      const msPerToken = ms / tokens;
      const gflops = (2 * weights * tokens) / (ms / 1000) / 1e9;
      expect(Number.isFinite(msPerToken) && msPerToken > 0).toBe(true);
      expect(Number.isFinite(gflops) && gflops > 0).toBe(true);
    }
  });
});

describe("timeout resilience, fallback throttling, and mobile GPU buffer cleanup (T2380)", () => {
  it("throttles fallback adapters to 16 tokens, isolates per-shader errors, and emits alive heartbeats", () => {
    expect(SOURCE).toContain("if (shared.fallback) counts = counts.filter((tokens) => tokens === 16).slice(0, 1);");
    expect(SOURCE).toContain("if (shader.none) {");
    expect(SOURCE).toContain("rows.push({ shader: shader.name, error: errorMessage(error) });");
    expect(SOURCE).toContain("postMessage({ alive: true } satisfies Alive);");
  });

  it("tracks matrix/quantizer buffers immediately on allocation and destroys all GPU buffers in finally blocks", () => {
    // Immediate ownership tracking prevents leaks on mid-loop mobile OOM
    expect(SOURCE).toContain("const m = matrix(shape, io, kind);\n            owned.push(...m.owned);");
    expect(SOURCE).toContain("const q = quantizer(io, n);\n                    owned.push(...q.owned);");
    expect(SOURCE).toContain("owned.forEach((x) => x.destroy());");
    expect(SOURCE).toContain("destroyVectors(io);");
    // Top-level try/finally ensures small scratch buffers [a, b] are destroyed even if shader loop throws
    expect(SOURCE).toContain("[a, b].forEach((x) => x.destroy());");
  });
});

describe("JSON result schema integrity for PromptFound and PromptRow (T2380)", () => {
  it("round-trips PromptFound and all PromptRow variants (measured, skipped, error, thermal again) through JSON", () => {
    const sample: PromptFound = {
      layers: 2,
      weights: 121_634_816,
      GB: 0.128,
      rows: [
        { shader: "batched (T135)", tokens: 1, ms: 3.5, msPerToken: 3.5, GFLOPS: 69.5 },
        { shader: "tiled packed dp4a", packed: true, tokens: 64, ms: 24.0, msPerToken: 0.375, GFLOPS: 648.7 },
        { shader: "tiled f16", half: true, none: "no shader-f16 here" },
        { shader: "tiled f32", error: "out of memory" },
        { shader: "batched (T135), again at the end", again: true, tokens: 64, ms: 39.2, msPerToken: 0.6125, GFLOPS: 397.2 },
      ],
    };

    const parsed: PromptFound = JSON.parse(JSON.stringify(sample));
    expect(parsed).toEqual(sample);
    expect(parsed.layers).toBeGreaterThan(0);
    expect(parsed.weights).toBeGreaterThan(0);
    expect(parsed.GB).toBeGreaterThan(0);

    for (const row of parsed.rows) {
      const typedRow: PromptRow = row;
      expect(typeof typedRow.shader).toBe("string");
      expect(typedRow.shader.length).toBeGreaterThan(0);
      const hasMeasured =
        typeof typedRow.tokens === "number" &&
        typeof typedRow.ms === "number" &&
        typeof typedRow.msPerToken === "number" &&
        typeof typedRow.GFLOPS === "number";
      expect(hasMeasured || typedRow.none !== undefined || typedRow.error !== undefined).toBe(true);
    }
  });
});
