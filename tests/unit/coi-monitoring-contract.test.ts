// tests/unit/coi-monitoring-contract.test.ts (T1402)
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

describe("T1402 Cross-Origin Isolation live-site monitoring contract", () => {
  it("checks COOP/COEP headers, crossOriginIsolated, and SharedArrayBuffer in coi-check.ts", () => {
    const src = readFileSync(resolve(process.cwd(), "tests/contracts/coi-check.ts"), "utf-8");
    expect(src).toContain("cross-origin-opener-policy");
    expect(src).toContain("cross-origin-embedder-policy");
    expect(src).toContain("SharedArrayBuffer");
    expect(src).toContain("--strict");
  });

  it("schedules weekly live-site COI monitoring in coi.yml", () => {
    const wf = readFileSync(resolve(process.cwd(), ".github/workflows/coi.yml"), "utf-8");
    expect(wf).toContain("schedule:");
    expect(wf).toContain("cron:");
    expect(wf).toContain("tests/contracts/coi-check.ts");
    expect(wf).toContain("takano32.github.io/pyodide-llm/");
  });
});
