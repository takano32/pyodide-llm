import os from "node:os";
import { configDefaults, defineConfig } from "vitest/config";

// T3135.3.1 / T3157.2.2: Files calling vi.mock() / vi.doMock() run in the `isolated`
// project (`isolate: true`) so module mocks never leak across files. All remaining
// tests under `tests/**/*.test.ts` reuse Node 26 worker threads (`isolate: false`),
// avoiding hundreds of redundant per-file worker startups.
const MOCK_ISOLATED_TESTS: string[] = [
  "tests/unit/bench-gpu-audit.test.ts",
  "tests/unit/bench-multimodal-e2e-audit.test.ts",
  "tests/unit/chat-streaming-t3020.test.ts",
  "tests/unit/intro-prompt-chips.test.ts",
  "tests/unit/mcp-status-indicator-t2858.test.ts",
  "tests/unit/model-picker-behavior-t3020.test.ts",
  "tests/unit/page-first-audit.test.ts",
  "tests/unit/page-opening-audit.test.ts",
  "tests/unit/page-target-audit.test.ts",
  "tests/unit/runtime-boot-telemetry.test.ts",
  "tests/unit/runtime-gpu-block-cache.test.ts",
  "tests/unit/runtime-gpu-convolution.test.ts",
  "tests/unit/runtime-gpu-start.test.ts",
  "tests/unit/runtime-worker-translate.test.ts",
];

export default defineConfig({
  test: {
    environment: "node",
    pool: "threads",
    testTimeout: 30_000,
    hookTimeout: 30_000,
    maxWorkers: Math.max(3, Math.min(6, os.availableParallelism())),
    maxConcurrency: 4,
    projects: [
      {
        extends: true,
        test: {
          name: "isolated",
          include: MOCK_ISOLATED_TESTS,
          isolate: true,
        },
      },
      {
        extends: true,
        test: {
          name: "shared",
          include: ["tests/**/*.test.ts"],
          exclude: [...configDefaults.exclude, ...MOCK_ISOLATED_TESTS],
          isolate: false,
        },
      },
    ],
  },
});
