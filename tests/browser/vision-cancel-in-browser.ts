// tests/browser/vision-cancel-in-browser.ts (T892.2.2):
// Playwright E2E test verifying multimodal image attachment -> layer-by-layer vision encoding
// progress display -> mid-encode cancellation -> clean re-execution without UI breakage.
//
//   npm run build && node tests/browser/vision-cancel-in-browser.ts [chromium|firefox|webkit|chrome]
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave, scratch } from "../lib/leave.ts";

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as unknown as Record<string, playwright.BrowserType>)[channel ? "chromium" : engine];
const executablePath =
  process.env.CHROME_PATH ||
  (!channel && engine === "chromium" && !fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

// Minimal valid 1x1 RGBA PNG (67 bytes)
const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
  "base64",
);

function stubVisionWorker() {
  const Real = window.Worker;
  let runTimers: number[] = [];
  let stoppedCount = 0;
  let generateCount = 0;
  (window as unknown as { __visionStats: () => { stoppedCount: number; generateCount: number } }).__visionStats = () => ({
    stoppedCount,
    generateCount,
  });
  window.Worker = class extends EventTarget {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    constructor(url: string | URL, options?: WorkerOptions) {
      if (!/\/_astro\/worker\.[\w-]+\.js/.test(String(url))) return new Real(url, options) as unknown as Worker;
      super();
      this.onmessage = null;
    }
    tell(data: unknown) {
      this.onmessage?.({ data });
    }
    postMessage(message: { type: string; load?: number; image?: unknown }) {
      if (message.type === "init") {
        setTimeout(() => this.tell({
          type: "ready",
          load: message.load,
          backend: "stub-vision",
          seq_len: 4096,
          threads: 1,
          gpu: "vision ready",
          seconds: { pyodide: 0, download: 0, construct: 0 },
        }), 20);
      } else if (message.type === "generate") {
        generateCount += 1;
        const currentRun = generateCount;
        runTimers.forEach((id) => clearTimeout(id));
        runTimers = [];
        // Emit layer-by-layer vision encoding progress
        runTimers.push(window.setTimeout(() => this.tell({ type: "status", text: "Encoding image layer 1/4..." }), 25));
        runTimers.push(window.setTimeout(() => this.tell({ type: "status", text: "Encoding image layer 2/4..." }), 80));
        // Run 1 intentionally leaves enough time before completion for mid-encode stop; Run 2 completes
        if (currentRun >= 2) {
          runTimers.push(window.setTimeout(() => this.tell({ type: "status", text: "Encoding image layer 4/4..." }), 130));
          runTimers.push(window.setTimeout(() => this.tell({ type: "token", text: "Vision ok" }), 170));
          runTimers.push(window.setTimeout(() => this.tell({
            type: "done",
            tokens: 4,
            prompt_tokens: 2,
            seconds: 0.1,
            tokens_per_second: 20,
            threads: 1,
            gpu: "vision ready",
          }), 210));
        }
      } else if (message.type === "stop") {
        stoppedCount += 1;
        runTimers.forEach((id) => clearTimeout(id));
        runTimers = [];
        this.tell({
          type: "done",
          tokens: 0,
          prompt_tokens: 0,
          seconds: 0.05,
          tokens_per_second: 0,
          threads: 1,
          gpu: "vision ready",
        });
      }
    }
    terminate() {
      runTimers.forEach((id) => clearTimeout(id));
    }
  } as unknown as typeof Worker;
}

const site = await serving();
const browser = await kind.launchPersistentContext(scratch("vision-cancel-"), {
  headless: true,
  channel,
  executablePath,
  viewport: { width: 1280, height: 800 },
});

try {
  const page = browser.pages()[0] ?? await browser.newPage();
  const errors: string[] = [];
  page.on("pageerror", (e: Error) => errors.push(String(e)));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });

  await page.addInitScript(stubVisionWorker);
  // Use a catalog model that declares hf.mmproj so #vision is visible
  await page.goto(`${site.url}?model=hf-qwen3.5-0.8b&coi=off`);
  await page.waitForFunction(() => Boolean((window as unknown as { __ready?: unknown }).__ready), { timeout: 30000 });

  // Ensure #vision bar is visible and attach a PNG image
  await page.waitForSelector("#image-file", { state: "attached", timeout: 10000 });
  await page.setInputFiles("#image-file", {
    name: "sample.png",
    mimeType: "image/png",
    buffer: TINY_PNG,
  });
  const attachedName = await page.textContent("#image-name");
  assert.equal(attachedName, "sample.png", "image attachment name should be shown");

  // 1. Start generation and verify layer-by-layer encoding progress appears
  await page.fill("#prompt", "Describe this image");
  await page.click("#run");
  await page.waitForFunction(
    () => (document.getElementById("status-text")?.textContent ?? "").includes("Encoding image layer"),
    { timeout: 10000 },
  );

  // 2. Cancel mid-encode via #run (stop button while generating)
  await page.click("#run");
  await page.waitForFunction(() => {
    const stats = (window as unknown as { __visionStats: () => { stoppedCount: number } }).__visionStats();
    const btn = document.getElementById("run") as HTMLButtonElement | null;
    return stats.stoppedCount >= 1 && Boolean(btn && !btn.disabled);
  }, { timeout: 10000 });

  // 3. Re-run with the image still attached (or re-attached) and verify clean completion
  await page.click("#run");
  await page.waitForFunction(() => {
    const stats = (window as unknown as { __visionStats: () => { generateCount: number } }).__visionStats();
    const msgs = [...document.querySelectorAll(".message.model")];
    const last = msgs.at(-1);
    return stats.generateCount >= 2 && Boolean(last && (last.textContent ?? "").includes("Vision ok"));
  }, { timeout: 15000 });

  assert.deepEqual(errors, [], `unexpected browser errors: ${errors.join("; ")}`);
  console.log(`vision-cancel-in-browser: ok (${engine})`);
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(0);
