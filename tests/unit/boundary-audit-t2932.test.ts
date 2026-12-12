import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  collectEnvironmentDiagnostics,
  formatEnvironmentDiagnostics,
} from "../../src/page/diagnostics.ts";
import { CURRENT_MANIFEST_VERSION, planOpfsGcClient } from "../../src/page/opfs-repair.ts";
import { classifyError, recoveryActionsFor } from "../../src/page/recovery.ts";

describe("T2932: Python/TS boundary audit for diagnostics.ts / opfs-repair.ts / recovery.ts", () => {
  it("collects and formats environment diagnostics deterministically", async () => {
    const summary = await collectEnvironmentDiagnostics({
      userAgent: "TestAgent/1.0",
      crossOriginIsolated: true,
      sharedArrayBuffer: true,
      wasm64: true,
      relaxedSimd: true,
    });
    const text = formatEnvironmentDiagnostics(summary);
    expect(text).toContain("WebGPU");
    expect(summary.coi.crossOriginIsolated).toBe(true);
  });

  it("plans safe OPFS GC for broken vs healthy models and classifies errors in recovery.ts", () => {
    const plan = planOpfsGcClient({
      "healthy-m": {
        manifest: {
          version: CURRENT_MANIFEST_VERSION,
          chunks: 1,
          total_bytes: 512,
          files: ["weights.bin"],
          file_sizes: { "weights.bin": 512 },
        },
        files: { "weights.bin": 512 },
      },
      "broken-m": {
        manifest: null,
        files: { "partial.bin": 256 },
      },
    });
    expect(plan.healthyModels).toContain("healthy-m");
    expect(plan.brokenModels.map((b) => b.modelId)).toContain("broken-m");
    expect(plan.reclaimableBytes).toBe(256);

    expect(classifyError("WebGPU device lost")).toBe("webgpu-lost");
    expect(classifyError("QuotaExceededError")).toBe("storage");
    expect(classifyError("Out of memory", { memory: true })).toBe("oom");
    expect(recoveryActionsFor("WebGPU device lost").some((a) => a.kind === "fallback-cpu")).toBe(true);
  });

  it("verifies diagnostics.ts / opfs-repair.ts / recovery.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of [
      "src/page/diagnostics.ts",
      "src/page/opfs-repair.ts",
      "src/page/recovery.ts",
    ]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
