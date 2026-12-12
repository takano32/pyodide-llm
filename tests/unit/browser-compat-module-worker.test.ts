// tests/unit/browser-compat-module-worker.test.ts (T2788):
// Cross-browser compatibility tests for ES Module Web Worker instantiation & error capture.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WorkerCrashSupervisor } from "../../src/page/recovery.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function collectTsFiles(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectTsFiles(full, out);
    else if (entry.name.endsWith(".ts")) out.push(full);
  }
  return out;
}

describe("Cross-browser ES Module Web Worker startup & error capture (T2788)", () => {
  it("every new Worker() call in src/ uses { type: 'module' } and URL relative to import.meta.url", () => {
    const files = collectTsFiles(path.join(ROOT, "src"));
    const workerCalls: Array<{ file: string; line: string }> = [];
    for (const file of files) {
      const lines = fs.readFileSync(file, "utf8").split("\n");
      for (const line of lines) {
        if (line.includes("new Worker(") && !line.trim().startsWith("//")) {
          workerCalls.push({ file: path.relative(ROOT, file), line: line.trim() });
        }
      }
    }
    expect(workerCalls.length).toBeGreaterThanOrEqual(4);
    for (const call of workerCalls) {
      expect(call.line, `${call.file} missing { type: "module" }`).toContain('type: "module"');
      expect(call.line, `${call.file} should resolve worker via import.meta.url`).toContain("import.meta.url");
    }
  });

  it("receiver.ts and alone.ts attach error handlers to all spawned module workers", () => {
    const receiver = fs.readFileSync(path.join(ROOT, "src/page/receiver.ts"), "utf8");
    expect(receiver).toContain("worker.onerror =");
    expect(receiver).toContain("WorkerCrashSupervisor");

    const alone = fs.readFileSync(path.join(ROOT, "src/runtime/worker/alone.ts"), "utf8");
    expect(alone).toContain("worker.onerror =");
    expect(alone).toContain('worker.addEventListener("error"');
  });

  it("WorkerCrashSupervisor classifies worker startup & OOM crashes with actionable recovery", () => {
    const sup = new WorkerCrashSupervisor();
    sup.recordModelConfig({ modelId: "gemma-2b" });
    const oomPlan = sup.handleCrash("RangeError: WebAssembly.Memory(): could not allocate memory");
    expect(oomPlan.userNotice.length).toBeGreaterThan(0);
    expect(oomPlan.actions.length).toBeGreaterThan(0);

    const startupPlan = sup.handleCrash("Failed to start the worker: Script error.");
    expect(startupPlan.userNotice.length).toBeGreaterThan(0);
    expect(startupPlan.actions.length).toBeGreaterThan(0);
  });
});
