import os from "node:os";
import { defineConfig } from "vitest/config";

// T3135.3.1: Files that use vi.mock() / vi.doMock() must run with isolate: true so
// module mocks never leak across test files. All other 620+ test files are pure/isolated
// and reuse worker threads (isolate: false), avoiding 630+ Node 26 worker startups (>600s).
const MOCK_ISOLATED_TESTS = [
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

const sharedConfig = {
  environment: "node" as const,
  pool: "threads" as const,
  testTimeout: 30_000,
  hookTimeout: 30_000,
};

export default defineConfig({
  test: {
    ...sharedConfig,
    maxWorkers: Math.max(3, Math.min(6, os.availableParallelism())),
    maxConcurrency: 4,
    projects: [
      {
        test: {
          ...sharedConfig,
          name: "isolated",
          include: MOCK_ISOLATED_TESTS,
          isolate: true,
        },
      },
      {
        test: {
          ...sharedConfig,
          name: "shared",
          include: ["tests/**/*.test.ts"],
          exclude: MOCK_ISOLATED_TESTS,
          isolate: false,
        },
      },
    ],
  },
});
