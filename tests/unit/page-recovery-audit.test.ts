// tests/unit/page-recovery-audit.test.ts (T2057):
// Audit & contract tests for src/page/recovery.ts covering strict TypeScript compliance,
// zero-import boundary, mobile 375px wrapping CSS, button a11y, error classification
// precedence, recovery action mapping, and WorkerCrashSupervisor bounded restart logic.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  classifyError,
  type ErrorKind,
  recoveryActionsFor,
  WORKER_AUTO_RESTART_MAX,
  WORKER_CRASH_WINDOW_MS,
  WorkerCrashSupervisor,
} from "../../src/page/recovery.ts";

const RECOVERY_SRC = readFileSync("src/page/recovery.ts", "utf-8");
const DRAW_SRC = readFileSync("src/page/draw.ts", "utf-8");
const DRAWER_CSS = readFileSync("src/styles/chat/drawer.css", "utf-8");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/page/recovery.ts (T2057 static audit)", () => {
  it("enforces strict TypeScript compliance and zero external imports", () => {
    const code = stripComments(RECOVERY_SRC);
    expect(code).not.toMatch(/\bany\b/);
    expect(RECOVERY_SRC).not.toContain("@ts-ignore");
    expect(RECOVERY_SRC).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Za-z_]/);
    // Pure logic module: zero static imports or DOM globals
    expect(code).not.toMatch(/^\s*import\s/m);
    expect(code).not.toMatch(/\bdocument\b|\bwindow\b/);
  });

  it("renders accessible native <button type='button'> controls with mobile 375px flex-wrap CSS", () => {
    expect(DRAW_SRC).toContain('import type { RecoveryAction, RecoveryActionKind } from "./recovery.ts";');
    expect(DRAW_SRC).toContain('const btn = document.createElement("button");');
    expect(DRAW_SRC).toContain('btn.type = "button";');
    expect(DRAW_SRC).toContain('btn.className = "recovery-btn";');
    expect(DRAW_SRC).toContain("btn.dataset.recoveryAction = action.kind;");
    expect(DRAW_SRC).toContain("btn.textContent = action.label;");

    expect(DRAWER_CSS).toContain(".error-actions { display: flex; flex-wrap: wrap;");
    expect(DRAWER_CSS).toContain(".recovery-btn {");
  });
});

describe("src/page/recovery.ts (T2057 classification, recovery actions, and crash supervisor)", () => {
  it("classifies oom, webgpu-lost, storage, network, and other errors with deterministic precedence", () => {
    const samples: readonly [string, { memory?: boolean } | undefined, ErrorKind][] = [
      ["Out-of-memory allocating KV cache", undefined, "oom"],
      ["WebAssembly.Memory.grow failed: wasm memory limit", undefined, "oom"],
      ["Generic failure with memory flag", { memory: true }, "oom"],
      ["WebGPU device lost during shader dispatch", undefined, "webgpu-lost"],
      ["GPU adapter refused a token", undefined, "webgpu-lost"],
      ["OPFS quota exceeded: not enough space", undefined, "storage"],
      ["Network fetch failed with HTTP 503", undefined, "network"],
      ["Request timed out (ERR_CONNECTION_RESET)", undefined, "network"],
      ["Unexpected tokenizer state", undefined, "other"],
    ];

    for (const [msg, opts, expected] of samples) {
      expect(classifyError(msg, opts), msg).toBe(expected);
    }

    // Precedence: oom > webgpu-lost > storage > network
    expect(classifyError("WebGPU device lost due to out of memory")).toBe("oom");
    expect(classifyError("WebGPU pipeline failed: OPFS storage error")).toBe("webgpu-lost");
    expect(classifyError("OPFS quota fetch timeout 503")).toBe("storage");
  });

  it("returns concise cause-specific recovery actions (<= 2 buttons) with non-empty labels", () => {
    const oom = recoveryActionsFor("WASM memory limit exceeded");
    expect(oom.map((a) => a.kind)).toEqual(["reload-6bit", "retry"]);

    const gpu = recoveryActionsFor("WebGPU device lost");
    expect(gpu.map((a) => a.kind)).toEqual(["fallback-cpu", "retry"]);

    const storage = recoveryActionsFor("OPFS quota exceeded");
    expect(storage.map((a) => a.kind)).toEqual(["clear-cache", "retry"]);

    const net = recoveryActionsFor("fetch 502 bad gateway");
    expect(net.map((a) => a.kind)).toEqual(["retry"]);

    const other = recoveryActionsFor("something unknown");
    expect(other.map((a) => a.kind)).toEqual(["retry"]);

    for (const list of [oom, gpu, storage, net, other]) {
      expect(list.length).toBeGreaterThanOrEqual(1);
      expect(list.length).toBeLessThanOrEqual(2);
      for (const action of list) {
        expect(action.label.trim().length).toBeGreaterThan(0);
      }
    }
  });

  it("bounds WorkerCrashSupervisor auto-restarts, suppresses restart on storage/webgpu-lost, and isolates config", () => {
    expect(WORKER_AUTO_RESTART_MAX).toBe(2);
    expect(WORKER_CRASH_WINDOW_MS).toBe(60_000);

    const sup = new WorkerCrashSupervisor();
    const cfg = { modelId: "qwen3-0.6b", bits: "q8", without: "gpu" };
    sup.recordModelConfig(cfg);
    cfg.modelId = "mutated-externally";
    expect(sup.getLastModelConfig()).toEqual({ modelId: "qwen3-0.6b", bits: "q8", without: "gpu" });

    // Crash 1 & 2 within 60s window auto-restart; crash 3 stops loop
    const p1 = sup.handleCrash("network timeout", { now: 1_000 });
    expect(p1.shouldAutoRestart).toBe(true);
    expect(p1.crashCount).toBe(1);
    expect(p1.restoreConfig?.modelId).toBe("qwen3-0.6b");

    const p2 = sup.handleCrash("network timeout", { now: 20_000 });
    expect(p2.shouldAutoRestart).toBe(true);
    expect(p2.crashCount).toBe(2);

    const p3 = sup.handleCrash("network timeout", { now: 30_000 });
    expect(p3.shouldAutoRestart).toBe(false);
    expect(p3.crashCount).toBe(3);
    expect(p3.userNotice).toContain("Select a recovery action");

    // Rolling window expiration allows auto-restart again after >60s
    const p4 = sup.handleCrash("network timeout", { now: 100_000 });
    expect(p4.shouldAutoRestart).toBe(true);
    expect(p4.crashCount).toBe(1);

    // markHealthy clears crash history
    sup.markHealthy();
    const p5 = sup.handleCrash("network timeout", { now: 100_500 });
    expect(p5.crashCount).toBe(1);

    // Storage and webgpu-lost never auto-restart even on first crash
    sup.markHealthy();
    const storagePlan = sup.handleCrash("OPFS quota exceeded", { now: 200_000 });
    expect(storagePlan.errorKind).toBe("storage");
    expect(storagePlan.shouldAutoRestart).toBe(false);
    expect(storagePlan.actions[0]?.kind).toBe("clear-cache");

    sup.markHealthy();
    const gpuPlan = sup.handleCrash("WebGPU device lost", { now: 200_100 });
    expect(gpuPlan.errorKind).toBe("webgpu-lost");
    expect(gpuPlan.shouldAutoRestart).toBe(false);
    expect(gpuPlan.actions[0]?.kind).toBe("fallback-cpu");
  });
});
