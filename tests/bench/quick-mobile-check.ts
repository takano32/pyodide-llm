// T1437: /benchmark/?run=quick low-RAM mobile profiles (iPhone SE / Android 8GB / Chromebook 4GB)
// completion, peak-memory budget, and JSON export contract verification.
import assert from "node:assert/strict";
import { gpuPlan, gpuSkippedSteps, quickThreadCounts, benchmarkJsonOf, deviceKeyOf } from "../../src/bench.ts";
import { madeUpModel } from "../../src/runtime/benchmark/madeup.ts";
import { runNextgenBenchmarks } from "../../src/runtime/benchmark/nextgen.ts";
import type { GpuModel } from "../../src/runtime/contracts/benchmark.ts";
import type { Environment } from "../../src/benchmark/tables/rounds.ts";
import type { Results } from "../../src/benchmark/tables/sections.ts";

const MODELS: GpuModel[] = ["llm-jp-3 150M", "Llama 3.2 1B"];
const HEAVY_STEPS = new Set(["bandwidth", "token", "generate", "overhead", "ceilings", "ternary", "layer steps"]);
// Conservative mobile quick-mode peak memory ceiling (made-up CPU model + ~15 MB quick GPU + ~4 MB nextgen)
const QUICK_PEAK_MB_LIMIT = 256;
const QUICK_GPU_ESTIMATE_MB = 15;
const QUICK_NEXTGEN_ESTIMATE_MB = 4;

type MobileProfile = {
  label: string;
  env: Environment;
  maxBufferSize: number;
  expectedKeyPrefix: string;
};

const PROFILES: MobileProfile[] = [
  {
    label: "iPhone SE (iOS Safari, 4GB RAM undisclosed)",
    env: {
      userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.4 Mobile/15E148 Safari/604.1",
      threads: 6,
      memory: null,
      isolated: true,
    },
    maxBufferSize: 683 * 2 ** 20,
    expectedKeyPrefix: "ios-safari-",
  },
  {
    label: "Android 8GB (Chrome Android)",
    env: {
      userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Mobile Safari/537.36",
      threads: 8,
      memory: 8,
      isolated: true,
    },
    maxBufferSize: 512 * 2 ** 20,
    expectedKeyPrefix: "android-chrome-",
  },
  {
    label: "Chromebook 4GB (ChromeOS)",
    env: {
      userAgent: "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
      threads: 4,
      memory: 4,
      isolated: true,
    },
    maxBufferSize: 256 * 2 ** 20,
    expectedKeyPrefix: "chromeos-chrome-",
  },
];

// 1. Peak memory estimate for quick mode (made-up CPU model + quick GPU + nextgen)
const cpuModelMb = madeUpModel().size / 1e6;
const estimatedQuickPeakMb = cpuModelMb + QUICK_GPU_ESTIMATE_MB + QUICK_NEXTGEN_ESTIMATE_MB;
assert.ok(
  estimatedQuickPeakMb < QUICK_PEAK_MB_LIMIT,
  `quick mode peak memory (${estimatedQuickPeakMb.toFixed(1)} MB) exceeded ${QUICK_PEAK_MB_LIMIT} MB limit`,
);

// 2. Run quick-mode nextgen benchmark (rounds=2) deterministically on CPU-only fallback
const nextgenFound = await runNextgenBenchmarks({ gpu: undefined, rounds: 2 });
assert.equal(nextgenFound.webgpu, false);
assert.equal(nextgenFound.rows.length, 4);
for (const row of nextgenFound.rows) {
  assert.ok(row.cpuMs !== undefined && Number.isFinite(row.cpuMs) && row.cpuMs >= 0, `invalid cpuMs for ${row.kernel}`);
}

// 3. Verify all 3 low-RAM mobile profiles
for (const profile of PROFILES) {
  const plan = gpuPlan(
    { packed: true, fallback: false, maxBufferSize: profile.maxBufferSize },
    MODELS,
    "quick",
    { deviceMemory: profile.env.memory },
  );
  assert.deepEqual(
    plan.map((s) => s.message.step),
    ["check", "layer", "prompt"],
    `${profile.label}: unexpected quick GPU plan`,
  );
  for (const step of plan) {
    assert.ok(!HEAVY_STEPS.has(step.message.step), `${profile.label}: heavy step ${step.message.step} in quick mode`);
  }
  assert.deepEqual(plan[2].message, { step: "prompt", counts: [16] });
  assert.equal(
    gpuSkippedSteps(
      { packed: true, fallback: false, maxBufferSize: profile.maxBufferSize },
      MODELS,
      "quick",
      { deviceMemory: profile.env.memory },
    ),
    undefined,
  );

  const threads = quickThreadCounts(profile.env.threads ?? 1);
  assert.ok(threads.length >= 1 && threads.length <= 2, `${profile.label}: quickThreadCounts too wide: ${threads}`);
  assert.equal(threads[0], 1);

  const results: Results = {
    nextgen: { state: "ok", markdown: "ok", data: nextgenFound },
  };
  const payload = benchmarkJsonOf({
    results,
    environment: profile.env,
    exportedAt: "2026-12-11T00:00:00.000Z",
  });
  const roundTrip = JSON.parse(JSON.stringify(payload)) as typeof payload;
  assert.equal(roundTrip.schemaVersion, 1);
  assert.ok(
    roundTrip.deviceKey.startsWith(profile.expectedKeyPrefix),
    `${profile.label}: expected deviceKey starting with ${profile.expectedKeyPrefix}, got ${roundTrip.deviceKey}`,
  );
  assert.equal(deviceKeyOf(profile.env), roundTrip.deviceKey);
  assert.equal(roundTrip.nextgen?.rows.length, 4);
}

console.log(`quick-mobile-check: ok (3 mobile profiles verified, est peak=${estimatedQuickPeakMb.toFixed(1)} MB < ${QUICK_PEAK_MB_LIMIT} MB)`);
