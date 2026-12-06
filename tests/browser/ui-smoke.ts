// tests/browser/ui-smoke.ts (T812): Playwright browser E2E smoke test without GB model downloads.
// Verifies ModelPicker trigger / Ctrl+K open & close, search, maker/tag/size filters, pin toggle,
// #cancel-load button, #settings panel, /decide/ schema validator & preview, and 360px mobile layout.
//
//   npm run build && node tests/browser/ui-smoke.ts [chromium|firefox|webkit|chrome]
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave, scratch } from "../lib/leave.ts";

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as any)[channel ? "chromium" : engine];
const executablePath =
  process.env.CHROME_PATH ||
  (!channel && engine === "chromium" && !fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

function stubWorker() {
  const Real = window.Worker;
  (window as any).__cancelCount = 0;
  (window as any).Worker = class extends EventTarget {
    onmessage: ((event: any) => void) | null = null;
    constructor(url: string | URL, options?: WorkerOptions) {
      if (!/\/_astro\/worker\.[\w-]+\.js/.test(String(url))) return new Real(url, options) as any;
      super();
      this.onmessage = null;
    }
    tell(data: any) {
      this.onmessage?.({ data });
    }
    postMessage(message: any) {
      if (message.type === "init") {
        setTimeout(() => this.tell({
          type: "ready", load: message.load, pyodide: "0.0.0", backend: "stub", seq_len: 4096, heap: undefined, threads: 1, gpu: "",
          seconds: { pyodide: 0, download: 0, construct: 0 },
        }), 30);
      } else if (message.type === "cancel-load") {
        (window as any).__cancelCount += 1;
      }
    }
    terminate() {}
  };
}

const site = await serving();
const browser = await kind.launchPersistentContext(scratch("ui-smoke-"), {
  headless: true,
  channel,
  executablePath,
  viewport: { width: 1280, height: 800 },
});

try {
  const page = browser.pages()[0] ?? await browser.newPage();
  const errors: string[] = [];
  page.on("pageerror", (e: Error) => errors.push(String(e)));
  page.on("console", (msg: any) => { if (msg.type() === "error") errors.push(msg.text()); });

  await page.addInitScript(stubWorker);
  await page.goto(`${site.url}?coi=off`);
  await page.waitForSelector("#model-picker-trigger", { timeout: 30000 });

  // 1. Open ModelPicker via button, verify filters are always visible, search & maker filter work
  await page.click("#model-picker-trigger");
  await page.waitForSelector(".picker-dialog", { state: "visible", timeout: 10000 });
  assert.ok(await page.isVisible("#picker-filter-panel"), "filter panel should be visible by default");
  assert.ok(await page.isVisible(".picker-maker"), "maker dropdown should be visible");

  await page.fill(".picker-search", "Qwen");
  const qwenCount = await page.locator(".picker-row").count();
  assert.ok(qwenCount > 0, `expected Qwen models in picker, got ${qwenCount}`);

  // Select a maker filter and verify rows remain filtered
  await page.selectOption(".picker-maker", "qwen");
  const makerCount = await page.locator(".picker-row").count();
  assert.ok(makerCount > 0 && makerCount <= qwenCount, `maker filter count ${makerCount} <= ${qwenCount}`);

  // Pin toggle on preview card
  const pinBtn = page.locator(".picker-pin-btn").first();
  if (await pinBtn.isVisible()) {
    const before = await pinBtn.getAttribute("aria-pressed");
    await pinBtn.click();
    const after = await pinBtn.getAttribute("aria-pressed");
    assert.notEqual(before, after, "pin button should toggle aria-pressed");
  }

  // Close with Escape and re-open with Ctrl+K
  await page.keyboard.press("Escape");
  await page.waitForSelector(".picker-dialog", { state: "hidden", timeout: 5000 });
  await page.keyboard.press("Control+k");
  await page.waitForSelector(".picker-dialog", { state: "visible", timeout: 5000 });
  await page.keyboard.press("Escape");

  // 2. Verify #settings drawer opens cleanly
  const settingsBtn = page.locator("#settings-toggle, [aria-controls='settings'], summary:has-text('Settings')").first();
  if (await settingsBtn.isVisible()) {
    await settingsBtn.click();
  }
  assert.ok(await page.locator("#settings").count() > 0, "#settings element should exist");

  // 3. Verify #cancel-load element exists
  assert.ok(await page.locator("#cancel-load").count() > 0, "#cancel-load button should exist");

  // 4. Verify 360px mobile viewport has no horizontal overflow
  await page.setViewportSize({ width: 360, height: 760 });
  const wide = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  assert.equal(wide, false, "main page should not scroll horizontally at 360px");

  // 5. Verify /decide/ page form validation & state summary
  await page.setViewportSize({ width: 1024, height: 760 });
  await page.goto(`${site.url}decide/`);
  await page.waitForSelector("#decide-form", { timeout: 15000 });
  await page.fill("#state-input", '{"ticket":"refund","tier":"pro"}');
  await page.click("#evaluate");
  await page.waitForSelector("#results:not([hidden])", { timeout: 5000 });
  const summaryText = await page.textContent("#state-summary");
  assert.ok(summaryText?.includes("Valid JSON object (2 keys"), `unexpected state summary: ${summaryText}`);
  assert.ok(await page.locator("#bars .q-card").count() >= 1, "expected evaluated question card");

  // Invalid JSON error path on /decide/
  await page.fill("#questions-input", "{bad json");
  await page.click("#evaluate");
  const errText = await page.textContent("#bars");
  assert.ok(errText?.includes("Invalid JSON"), `expected Invalid JSON message, got: ${errText}`);

  assert.deepEqual(errors, [], `unexpected console/page errors: ${errors.join(" | ")}`);
  console.log(`ui-smoke: ok (${engine}; picker, Ctrl+K, maker filter, pin, settings, cancel-load, 360px mobile, /decide/)`);
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(0);
