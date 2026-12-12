import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { deviceKeyOf } from "../../src/benchmark/tables/export.ts";
import {
  buildDecideWorkerRequest,
  formatBatchCsv,
  formatBatchJson,
  evaluateDecisionLocal,
  evaluateJsonlBatchClient,
} from "../../src/page/decide-runtime.ts";
import type { DecideRecord } from "../../src/page/decide-runtime.ts";

interface ProfileSpec {
  name: string;
  userAgent: string;
  viewport: { width: number; height: number };
  deviceMemory?: number;
  hardwareConcurrency: number;
  hasWebGpu: boolean;
  gpuAdapter?: string;
  expectedOsSlug: string;
  expectedBrowserSlug: string;
}

const PROFILES: readonly ProfileSpec[] = [
  {
    name: "iPhone SE",
    userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    viewport: { width: 375, height: 667 },
    hardwareConcurrency: 6,
    hasWebGpu: false,
    expectedOsSlug: "ios",
    expectedBrowserSlug: "safari",
  },
  {
    name: "Android 8GB",
    userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    viewport: { width: 412, height: 915 },
    deviceMemory: 8,
    hardwareConcurrency: 8,
    hasWebGpu: true,
    gpuAdapter: "Qualcomm Adreno (TM) 750",
    expectedOsSlug: "android",
    expectedBrowserSlug: "chrome",
  },
  {
    name: "Desktop NVIDIA",
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    viewport: { width: 1280, height: 800 },
    deviceMemory: 16,
    hardwareConcurrency: 16,
    hasWebGpu: true,
    gpuAdapter: "NVIDIA GeForce RTX 4070",
    expectedOsSlug: "windows",
    expectedBrowserSlug: "chrome",
  },
  {
    name: "Safari",
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
    viewport: { width: 1280, height: 800 },
    hardwareConcurrency: 8,
    hasWebGpu: true,
    gpuAdapter: "Apple M3",
    expectedOsSlug: "macos",
    expectedBrowserSlug: "safari",
  },
  {
    name: "Firefox",
    userAgent: "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
    viewport: { width: 1280, height: 800 },
    hardwareConcurrency: 8,
    hasWebGpu: false,
    expectedOsSlug: "linux",
    expectedBrowserSlug: "firefox",
  },
];

const SAMPLE_RECORD: DecideRecord = {
  state: { ticket: "Please approve refund immediately" },
  questions: [
    {
      name: "action",
      type: "choice",
      prompt: "Choose action",
      options: ["Approve refund", "Request details", "Escalate"],
    },
  ],
};

describe("T1456 /decide/ 5 major device profiles contract & evaluation", () => {
  it("classifies all 5 device profiles deterministically and runs single + batch evaluation", async () => {
    for (const profile of PROFILES) {
      const key = deviceKeyOf(
        {
          userAgent: profile.userAgent,
          threads: profile.hardwareConcurrency,
          memory: profile.deviceMemory ?? null,
        },
        profile.gpuAdapter ? { adapter: profile.gpuAdapter } : null,
      );
      expect(key).toContain(profile.expectedOsSlug);
      expect(key).toContain(profile.expectedBrowserSlug);

      const req = buildDecideWorkerRequest(`req-${profile.name}`, "tiny-lm", SAMPLE_RECORD, {
        headKind: "joint",
        temperature: 0.7,
        enforceSchema: true,
      });
      expect(req.type).toBe("decide");
      expect(req.enforceSchema).toBe(true);

      const single = evaluateDecisionLocal(SAMPLE_RECORD, { headKind: "joint", temperature: 0.7 });
      expect(single.questions).toHaveLength(1);
      expect(single.questions[0].topChoice).toBe("Approve refund");
      expect(single.confidence).toBeGreaterThan(0.3);

      const jsonl = [
        JSON.stringify({ state: "Approve refund now" }),
        "{broken-json",
        JSON.stringify({ state: "Request details about order" }),
      ].join("\n");
      const batch = await evaluateJsonlBatchClient(jsonl, {
        headKind: "joint",
        temperature: 0.7,
        defaultQuestions: SAMPLE_RECORD.questions,
      });
      expect(batch.totalLines).toBe(3);
      expect(batch.evaluatedCount).toBe(2);
      expect(batch.errorCount).toBe(1);
      expect(formatBatchCsv(batch)).toContain("Approve refund");
      expect(JSON.parse(formatBatchJson(batch)).evaluatedCount).toBe(2);
    }
  });

  it("wires Playwright E2E script tests/browser/decide-profiles-e2e.ts with all 5 profiles", () => {
    const e2eSrc = fs.readFileSync(path.resolve("tests/browser/decide-profiles-e2e.ts"), "utf8");
    for (const profile of PROFILES) {
      expect(e2eSrc).toContain(`name: "${profile.name}"`);
    }
    expect(e2eSrc).toContain("#decide-form");
    expect(e2eSrc).toContain("#decide-confidence");
    expect(e2eSrc).toContain("#export-csv");
    expect(e2eSrc).toContain("#export-json");
  });
});
