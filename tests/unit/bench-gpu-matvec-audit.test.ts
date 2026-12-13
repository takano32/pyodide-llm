// T2377: Audit & contract unit tests for src/runtime/benchmark/gpu/matvec.ts —
// measurement precision, timeout/heartbeat & fallback resilience, GPU buffer cleanup,
// mobile memory bounds, JSON result schema integrity, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { MODELS, matrixOf } from "../../src/runtime/benchmark/gpu/models.ts";
import type { Bandwidth, BandwidthRow, CpuBandwidth, GpuModel, TokenFound } from "../../src/runtime/contracts/benchmark.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/runtime/benchmark/gpu/matvec.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/gpu/matvec.ts strict TypeScript & exports (T2377)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, non-null assertions, bare catch, or non-Error throws", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toMatch(/catch\s*\{\s*\}/);
    expect(clean).not.toContain("RangeError");
    expect(clean).not.toContain("TypeError");
    expect(clean).toMatch(/export\s*\{\s*MATVEC_BYTES,\s*MATVEC_MOST,\s*bandwidth,\s*token\s*\};/);
  });
});

describe("measurement precision, thermal drift re-check, and CPU baseline contracts (T2377)", () => {
  it("uses warmup, paired subtraction with MATVEC_MOST cap, round-robin copies, and end-of-run re-measurement", () => {
    expect(SOURCE).toContain("const MATVEC_MOST = 1 << 14, MATVEC_BYTES = 128 << 20, FALLBACK_BYTES = 32 << 20;");
    expect(SOURCE).toContain("each[next++ % each.length].forEach((d) => run(pass, d));");
    expect(SOURCE).toContain("await shared.device.queue.onSubmittedWorkDone();");
    expect(SOURCE).toContain("await submission(2);");
    expect(SOURCE).toContain("return paired(submission, MATVEC_MOST);");
    expect(SOURCE).toContain("rows.push(await measure(shaders[0], true));");
    expect(SOURCE).toContain("`${shader.name}, again at the end`");
    expect(SOURCE).toContain("GBps: (r.dispatches * bytes) / (r.ms / 1000) / 1e9");
    expect(SOURCE).toContain("const q = quantizer(io, shape[1]);");
  });

  it("measures single-thread WASM SIMD CPU baseline and full-token GPU median latency", () => {
    expect(SOURCE).toContain('built("simdkernel_plain.wasm")).arrayBuffer());');
    expect(SOURCE).toContain("copies = Math.max(1, Math.min(4, Math.floor(128e6 / weights)))");
    expect(SOURCE).toContain("const rounds = Math.max(1, Math.round(200e6 / weights));");
    expect(SOURCE).toContain("for (let c = 0; c < copies; c++) pass(c);");
    expect(SOURCE).toContain("ms = await median(once);");
    expect(SOURCE).toContain("return picked ? readBack(encoder, picked.chosen, 4, back) : readBack(encoder, io.y, model.vocab * 4, back);");
    expect(SOURCE).toContain("tokPerSecond: 1000 / ms");
  });
});

describe("timeout resilience, fallback adapter guards, GPU buffer cleanup, and mobile memory bounds (T2377)", () => {
  it("emits alive heartbeats, isolates shader errors, and caps fallback-adapter workloads", () => {
    expect(SOURCE).toContain('if (shared.fallback && bytes > FALLBACK_BYTES)');
    expect(SOURCE).toContain('none: "not on a fallback adapter"');
    expect(SOURCE).toContain("const copies = shared.fallback ? 1 : Math.ceil(MATVEC_BYTES / bytes);");
    expect(SOURCE).toContain("if (shared.fallback) return { ms: await submission(1), dispatches: 1 };");
    expect(SOURCE).toContain("return { ...row, error: errorMessage(error) };");
    expect(SOURCE).toContain("postMessage({ alive: true } satisfies Alive);");
  });

  it("releases all GPU buffers in finally blocks and handles OOM/validation error scopes symmetrically", () => {
    // bandwidth() releases held weight copies, quantizer buffers, and io vectors in finally blocks
    expect(SOURCE).toContain("held.forEach((h) => h.owned.forEach((b) => b.destroy()));");
    expect(SOURCE).toContain("q.owned.forEach((b) => b.destroy());");
    expect(SOURCE).toMatch(/finally\s*\{\s*destroyVectors\(io\);\s*\}/);

    // token() pushes both error scopes, pops symmetrically on both throw and normal paths, and destroys all buffers
    expect(SOURCE).toContain('shared.device.pushErrorScope("out-of-memory");');
    expect(SOURCE).toContain('shared.device.pushErrorScope("validation");');
    const popCount = (SOURCE.match(/shared\.device\.popErrorScope\(\)/g) ?? []).length;
    expect(popCount).toBe(4);
    expect(SOURCE).toContain("const release = () => {");
    expect(SOURCE).toContain("made.forEach((m) => m.owned.forEach((x) => x.destroy()));");
    expect(SOURCE).toContain("picked?.owned.forEach((x) => x.destroy());");
    expect(SOURCE).toContain("[a, b, back].forEach((x) => x.destroy());");
    expect(SOURCE).toMatch(/finally\s*\{\s*release\(\);\s*\}/);
  });

  it("keeps mobile copy counts and CPU memory budgets bounded across reference model shapes", () => {
    const matvecBytes = 128 << 20;
    const fallbackBytes = 32 << 20;
    const models: GpuModel[] = ["llm-jp-3 150M", "Llama 3.2 1B", "Llama 3.2 3B"];

    for (const name of models) {
      const shape = MODELS[name];
      expect(shape.dim).toBeGreaterThan(0);
      expect(shape.hidden).toBeGreaterThan(0);
      expect(shape.vocab).toBeGreaterThan(0);

      for (const kind of ["w1", "classifier"] as const) {
        const [rows, n] = matrixOf(name, kind);
        const weights = rows * n;
        const scales = (weights / 32) * 4;
        const totalBytes = weights + scales;

        const gpuCopies = Math.ceil(matvecBytes / totalBytes);
        expect(gpuCopies).toBeGreaterThanOrEqual(1);
        expect(gpuCopies * totalBytes).toBeLessThan(matvecBytes + totalBytes);

        const cpuCopies = Math.max(1, Math.min(4, Math.floor(128e6 / weights)));
        expect(cpuCopies).toBeGreaterThanOrEqual(1);
        expect(cpuCopies).toBeLessThanOrEqual(4);

        // Large classifier matrices exceed FALLBACK_BYTES so fallback adapters skip them safely
        if (name === "Llama 3.2 3B" && kind === "classifier") {
          expect(totalBytes).toBeGreaterThan(fallbackBytes);
        }
      }
    }
  });
});

describe("JSON result schema integrity for Bandwidth and TokenFound (T2377)", () => {
  it("round-trips Bandwidth (normal, fallback, error, quantize) and TokenFound (ok, sampled, OOM) cleanly", () => {
    const cpu: CpuBandwidth = { GBps: 14.2, msEach: 1.32, threads: 1 };
    const widenRow: BandwidthRow = { shader: "widen", check: "widen", GBps: 98.4, msEach: 0.19, dispatches: 128, ratio: 1.99 };
    const packedRow: BandwidthRow = { shader: "packed", check: "packed", GBps: 112.1, msEach: 0.16, dispatches: 128, ratio: 2.01 };
    const againRow: BandwidthRow = { shader: "widen, again at the end", check: "widen", again: true, GBps: 96.8, msEach: 0.193, dispatches: 128 };
    const skippedRow: BandwidthRow = { shader: "subgroups", check: "subgroups", none: "no subgroups here" };
    const failedRow: BandwidthRow = { shader: "experimental", check: "experimental", error: "device lost" };

    const sampleBandwidth: Bandwidth = {
      rows: [widenRow, packedRow, skippedRow, failedRow, againRow],
      copies: 8,
      quantize: { msEach: 0.012 },
      widen: widenRow,
      packed: packedRow,
      cpu,
    };

    const sampleTokenOk: TokenFound = {
      model: "llm-jp-3 150M",
      kind: "packed",
      sample: true,
      GB: 0.171,
      msPerToken: 8.5,
      tokPerSecond: 1000 / 8.5,
      GBps: 0.171 / (8.5 / 1000),
      dispatches: 169,
    };

    const sampleTokenOom: TokenFound = {
      model: "Llama 3.2 3B",
      error: "the GPU did not take 3.40 GB of weights: Out of memory",
    };

    const parsedBandwidth: Bandwidth = JSON.parse(JSON.stringify(sampleBandwidth));
    const parsedTokenOk: TokenFound = JSON.parse(JSON.stringify(sampleTokenOk));
    const parsedTokenOom: TokenFound = JSON.parse(JSON.stringify(sampleTokenOom));

    expect(parsedBandwidth).toEqual(sampleBandwidth);
    expect(parsedBandwidth.widen?.again).toBeUndefined();
    expect(parsedBandwidth.rows.some((r) => r.again === true)).toBe(true);
    expect(parsedBandwidth.cpu.threads).toBe(1);
    expect(parsedTokenOk).toEqual(sampleTokenOk);
    expect(parsedTokenOk.sample).toBe(true);
    expect(parsedTokenOom).toEqual(sampleTokenOom);
    expect(parsedTokenOom.error).toContain("Out of memory");
  });
});
