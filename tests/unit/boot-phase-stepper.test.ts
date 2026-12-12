// tests/unit/boot-phase-stepper.test.ts (T1347): Unit tests for Pyodide boot phase
// classification and skeleton stepper UI progression.
import { describe, expect, it } from "vitest";
import {
  buildBootPhaseSteps,
  inferBootPhase,
  renderBootPhaseStepperHtml,
} from "../../src/page/remaining.ts";

describe("Boot phase stepper & skeleton UI (T1347)", () => {
  it("classifies worker status lines into pyodide -> kernels -> model -> ready phases", () => {
    expect(inferBootPhase("Loading Pyodide 0.29...")).toBe("pyodide");
    expect(inferBootPhase("Compiling WASM SIMD kernels...")).toBe("kernels");
    expect(inferBootPhase("Validating WebGPU shaders...")).toBe("kernels");
    expect(inferBootPhase("Downloading model weights (42%)")).toBe("model");
    expect(inferBootPhase("Ready")).toBe("ready");
  });

  it("produces accurate done/active/pending step states in ja and en", () => {
    const atKernelsJa = buildBootPhaseSteps("kernels", "ja");
    expect(atKernelsJa).toEqual([
      { id: "pyodide", label: "Pyodide 取得", state: "done" },
      { id: "kernels", label: "カーネル読込", state: "active" },
      { id: "model", label: "モデル準備", state: "pending" },
    ]);

    const atReadyEn = buildBootPhaseSteps("ready", "en");
    expect(atReadyEn.every((s) => s.state === "done")).toBe(true);
    expect(atReadyEn.map((s) => s.label)).toEqual([
      "Fetch Pyodide",
      "Load Kernels",
      "Prepare Model",
    ]);
  });

  it("renders skeleton bar while loading and omits it once ready", () => {
    const loadingHtml = renderBootPhaseStepperHtml("pyodide", "ja");
    expect(loadingHtml).toContain("boot-skeleton-bar");
    expect(loadingHtml).toContain('data-phase="pyodide" data-state="active"');

    const readyHtml = renderBootPhaseStepperHtml("ready", "ja");
    expect(readyHtml).not.toContain("boot-skeleton-bar");
    expect(readyHtml).toContain('data-phase="model" data-state="done"');
  });
});
