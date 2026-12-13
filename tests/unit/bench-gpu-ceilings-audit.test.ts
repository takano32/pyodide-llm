// T2367: Audit & contract unit tests for src/runtime/benchmark/gpu/ceilings.ts —
// measurement precision, timeout/heartbeat resilience, JSON result schema integrity,
// mobile GPU memory bounds, buffer cleanup, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { GpuCeiling, GpuCeilings, Overhead } from "../../src/runtime/contracts/benchmark.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/runtime/benchmark/gpu/ceilings.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/gpu/ceilings.ts strict TypeScript & exports (T2367)", () => {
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
    expect(clean).toMatch(/export\s*\{\s*overhead,\s*ceilings\s*\};/);
  });
});

describe("measurement precision & dead-loop protection contracts (T2367)", () => {
  it("warms up submissions, doubles loops to DISPATCH_MS with MOST_LOOPS cap, and pairs up to MOST_DISPATCHES", () => {
    expect(SOURCE).toContain("await submission(1);");
    expect(SOURCE).toContain("while ((await submission(8)) / 8 < DISPATCH_MS)");
    expect(SOURCE).toContain("if ((loops *= 2) > MOST_LOOPS) throw new Error(");
    expect(SOURCE).toContain("const r = await paired(submission, MOST_DISPATCHES, true);");
    expect(SOURCE).toContain("if (r.short) throw new Error(");
    expect(SOURCE).toContain("await shared.device.queue.onSubmittedWorkDone();");
    // Prefers steady shapes over unsteady ones when ranking FMA shapes
    expect(SOURCE).toContain("Number(Boolean(x.unsteady)) - Number(Boolean(y.unsteady)) || y.rate - x.rate");
  });

  it("uses median() across overhead probes (emptyDispatches, submitOnly, submitAndWait, readToken, readLogits)", () => {
    expect(SOURCE).toContain("emptyDispatches: await median(submit(dispatches, true))");
    expect(SOURCE).toContain("submitOnly: await median(submit(1, false))");
    expect(SOURCE).toContain("submitAndWait: await median(submit(1, true))");
    expect(SOURCE).toContain("readToken: await median(read(4))");
    expect(SOURCE).toContain("readLogits: await median(read(vocab * 4))");
  });
});

describe("timeout resilience, heartbeat, and mobile GPU memory bounds (T2367)", () => {
  it("isolates per-ceiling errors, emits alive heartbeats in finally, and gates optional features cleanly", () => {
    expect(SOURCE).toContain("found[name] = { error: errorMessage(error) };");
    expect(SOURCE).toContain("postMessage({ alive: true } satisfies Alive);");
    expect(SOURCE).toContain('shared.features.half ? null : "no shader-f16 here"');
    expect(SOURCE).toContain('shared.features.packed ? null : "no packed int8 dot here"');
  });

  it("clamps global sweep bytes to device limits, aligns globalThreads to workgroup size, and destroys GPU buffers", () => {
    expect(SOURCE).toContain(
      "const globalBytes = Math.min(GLOBAL_BYTES, shared.device.limits.maxStorageBufferBindingSize, shared.device.limits.maxBufferSize);",
    );
    expect(SOURCE).toContain(
      "const globalThreads = Math.floor(globalBytes / shared.WGSL.GLOBAL_PER_THREAD / shared.WGSL.CEILING_WORKGROUP) * shared.WGSL.CEILING_WORKGROUP;",
    );
    expect(SOURCE).toContain("scoped(async (owned) =>");
    expect(SOURCE).toContain("owned.push(out, plan);");
    expect(SOURCE).toContain("owned.push(...more);");
    expect(SOURCE).toContain("[logits, ...Object.values(targets)].forEach((x) => x.destroy());");

    // Verify mobile-clamped globalBytes math (e.g. 128 MiB mobile binding limit, 64B/thread, 256 threads/wg)
    const mobileLimit = 128 * 1024 * 1024;
    const globalPerThread = 64;
    const wg = 256;
    const alignedThreads = Math.floor(mobileLimit / globalPerThread / wg) * wg;
    expect(alignedThreads % wg).toBe(0);
    expect(alignedThreads * globalPerThread).toBeLessThanOrEqual(mobileLimit);
  });
});

describe("JSON result schema integrity for Overhead and GpuCeilings (T2367)", () => {
  it("round-trips Overhead and GpuCeilings shapes cleanly through JSON serialization", () => {
    const sampleOverhead: Overhead = {
      dispatches: 240,
      emptyDispatches: 1.8,
      submitOnly: 0.05,
      submitAndWait: 0.4,
      readToken: 0.25,
      readLogits: 1.9,
      vocab: 128256,
    };
    const sampleCeilings: GpuCeilings = {
      fallback: false,
      f32: { GFLOPS: 1450.2, shape: "4x4", shapes: [{ shape: "4x4", GFLOPS: 1450.2 }] },
      f16: { none: "no shader-f16 here" },
      dot4: { GOPS: 5200.0, loops: 64, dispatches: 16, ratio: 1.98 },
      shared: { GBps: 820.5, loops: 32, dispatches: 8, ratio: 2.01 },
      global: { MiB: 128, GBps: 195.4, loops: 4, dispatches: 16, ratio: 1.95 },
    };

    const parsedOverhead: Overhead = JSON.parse(JSON.stringify(sampleOverhead));
    const parsedCeilings: GpuCeilings = JSON.parse(JSON.stringify(sampleCeilings));
    expect(parsedOverhead).toEqual(sampleOverhead);
    expect(parsedCeilings).toEqual(sampleCeilings);

    const measuredKeys: Array<Exclude<keyof GpuCeilings, "fallback">> = ["f32", "f16", "dot4", "shared", "global"];
    for (const k of measuredKeys) {
      const entry: GpuCeiling = parsedCeilings[k];
      expect(
        entry.none !== undefined ||
          entry.error !== undefined ||
          entry.GFLOPS !== undefined ||
          entry.GOPS !== undefined ||
          entry.GBps !== undefined,
      ).toBe(true);
    }
  });
});
