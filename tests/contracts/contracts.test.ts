// T1387: Domain-split contract test registry & deduplication parity check.
// Individual suites run in parallel via Vitest worker files:
//   - contracts-core.test.ts
//   - contracts-gpu-kernels.test.ts
//   - contracts-ui-features.test.ts
import fs from "node:fs";
import { describe, expect, it } from "vitest";
import {
  CORE_CONTRACT_SCRIPTS,
  GPU_KERNEL_CONTRACT_SCRIPTS,
  UI_FEATURE_CONTRACT_SCRIPTS,
} from "./contract-runner.ts";

describe("domain-split contract registry parity (T1387)", () => {
  const all = [
    ...CORE_CONTRACT_SCRIPTS,
    ...GPU_KERNEL_CONTRACT_SCRIPTS,
    ...UI_FEATURE_CONTRACT_SCRIPTS,
  ];

  it("contains all 75 contract scripts with zero duplicates", () => {
    expect(all.length).toBe(75);
    expect(new Set(all).size).toBe(all.length);
  });

  it("references only existing script files", () => {
    for (const script of all) {
      expect(fs.existsSync(script), `missing script: ${script}`).toBe(true);
    }
  });
});
