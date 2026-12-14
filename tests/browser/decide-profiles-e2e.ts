// tests/browser/decide-profiles-e2e.ts (T1456):
// Playwright E2E test verifying /decide/ across 5 major mocked device/browser profiles:
//   1. iPhone SE (375x667, iOS Safari, undisclosed memory, no WebGPU)
//   2. Android 8GB (412x915, Android Chrome, 8GB RAM, WebGPU)
//   3. Desktop NVIDIA (1280x800, Windows Chrome, 16GB RAM, NVIDIA WebGPU)
//   4. Safari (1280x800, macOS Safari, undisclosed memory, Apple WebGPU)
//   5. Firefox (1280x800, Linux Firefox, undisclosed memory, no WebGPU)
//
//   npm run build && node tests/browser/decide-profiles-e2e.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { closed, leave } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

export interface DecideDeviceProfile {
  name: string;
  userAgent: string;
  viewport: { width: number; height: number };
  deviceMemory?: number;
  hardwareConcurrency: number;
  hasWebGpu: boolean;
  gpuAdapter?: string;
}

export const DECIDE_DEVICE_PROFILES: readonly DecideDeviceProfile[] = [
  {
    name: "iPhone SE",
    userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    viewport: { width: 375, height: 667 },
    hardwareConcurrency: 6,
    hasWebGpu: false,
  },
  {
    name: "Android 8GB",
    userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    viewport: { width: 412, height: 915 },
    deviceMemory: 8,
    hardwareConcurrency: 8,
    hasWebGpu: true,
    gpuAdapter: "Qualcomm Adreno (TM) 750",
  },
  {
    name: "Desktop NVIDIA",
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    viewport: { width: 1280, height: 800 },
    deviceMemory: 16,
    hardwareConcurrency: 16,
    hasWebGpu: true,
    gpuAdapter: "NVIDIA GeForce RTX 4070",
  },
  {
    name: "Safari",
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
    viewport: { width: 1280, height: 800 },
    hardwareConcurrency: 8,
    hasWebGpu: true,
    gpuAdapter: "Apple M3",
  },
  {
    name: "Firefox",
    userAgent: "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
    viewport: { width: 1280, height: 800 },
    hardwareConcurrency: 8,
    hasWebGpu: false,
  },
];

const executablePath =
  process.env.CHROME_PATH ||
  (!fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

const site = await serving("dist");
const browser = await playwright.chromium.launch({ headless: true, executablePath });
let code = 0;

try {
  for (const profile of DECIDE_DEVICE_PROFILES) {
    const context = await browser.newContext({
      userAgent: profile.userAgent,
      viewport: profile.viewport,
    });
    const page = await context.newPage();
    const pageErrors: string[] = [];
    page.on("pageerror", (err) => pageErrors.push(err.message));

    await page.addInitScript(
      ({ deviceMemory, hardwareConcurrency, hasWebGpu, gpuAdapter }) => {
        Object.defineProperty(navigator, "hardwareConcurrency", {
          configurable: true,
          get: () => hardwareConcurrency,
        });
        Object.defineProperty(navigator, "deviceMemory", {
          configurable: true,
          get: () => deviceMemory,
        });
        Object.defineProperty(navigator, "gpu", {
          configurable: true,
          get: () =>
            hasWebGpu
              ? {
                  requestAdapter: async () => ({
                    info: { description: gpuAdapter ?? "Mock GPU", vendor: "mock" },
                    limits: { maxBufferSize: 1024 * 1024 * 1024 },
                  }),
                }
              : undefined,
        });
      },
      {
        deviceMemory: profile.deviceMemory,
        hardwareConcurrency: profile.hardwareConcurrency,
        hasWebGpu: profile.hasWebGpu,
        gpuAdapter: profile.gpuAdapter,
      },
    );

    await page.goto(`${site.url}decide/`, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#decide-form", { timeout: 15000 });

    // Check zero horizontal overflow at profile viewport
    const overflow = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
    }));
    assert.ok(
      overflow.scrollWidth <= overflow.clientWidth,
      `[${profile.name}] horizontal overflow: ${overflow.scrollWidth} > ${overflow.clientWidth}`,
    );

    // 1. Live single evaluation
    await page.fill("#state-input", '{"ticket": "Please approve refund immediately"}');
    await page.click("#evaluate");
    await page.waitForSelector("#decide-confidence", { timeout: 5000 });
    const confText = await page.textContent("#decide-confidence");
    const latText = await page.textContent("#decide-latency");
    assert.ok(confText?.includes("Confidence:"), `[${profile.name}] missing Confidence badge: ${confText}`);
    assert.ok(latText?.includes("Latency:"), `[${profile.name}] missing Latency badge: ${latText}`);

    // 2. JSONL batch evaluation with 1 malformed line + CSV/JSON export enabled
    const jsonlPayload = [
      JSON.stringify({ state: "Approve refund now" }),
      "{broken-json",
      JSON.stringify({ state: "Request order details" }),
    ].join("\n");
    await page.setInputFiles("#jsonl-file", {
      name: `${profile.name.toLowerCase().replace(/\s+/g, "-")}.jsonl`,
      mimeType: "application/x-ndjson",
      buffer: Buffer.from(jsonlPayload, "utf8"),
    });
    await page.waitForSelector("#jsonl-summary", { timeout: 5000 });
    const progressText = await page.textContent("#jsonl-progress");
    assert.ok(
      progressText?.includes("Evaluated 2 / 3"),
      `[${profile.name}] unexpected batch progress: ${progressText}`,
    );
    assert.equal(await page.isDisabled("#export-csv"), false, `[${profile.name}] CSV export remained disabled`);
    assert.equal(await page.isDisabled("#export-json"), false, `[${profile.name}] JSON export remained disabled`);
    assert.deepEqual(pageErrors, [], `[${profile.name}] uncaught page errors: ${pageErrors.join("; ")}`);

    await closed(() => context.close());
  }

  console.log(`decide-profiles-e2e: ok (${DECIDE_DEVICE_PROFILES.map((p) => p.name).join(", ")})`);
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(code);
