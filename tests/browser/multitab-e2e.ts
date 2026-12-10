// tests/browser/multitab-e2e.ts (T943.3.3): Playwright 2-page E2E test simulating cross-tab
// BroadcastChannel active-inference warning banner and safe unload-request handshake.
//
//   npm run build && node tests/browser/multitab-e2e.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave } from "../lib/leave.ts";

const executablePath =
  process.env.CHROME_PATH ||
  (!fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

const site = await serving("dist");
const browser = await playwright.chromium.launch({ headless: true, executablePath });
let code = 0;

try {
  const context = await browser.newContext();
  const pageA = await context.newPage();
  const pageB = await context.newPage();

  await pageA.goto(site.url);
  await pageB.goto(site.url);
  await pageA.waitForSelector("#multitab-banner", { state: "attached", timeout: 15000 });
  await pageB.waitForSelector("#multitab-banner", { state: "attached", timeout: 15000 });

  // Simulate Tab A broadcasting an active large-model inference lease
  await pageA.evaluate(() => {
    const ch = new BroadcastChannel("pyodide-llm:tabs");
    ch.addEventListener("message", (ev) => {
      const msg = ev.data;
      if (msg && msg.type === "unload-request" && msg.targetTabId === "e2e-tab-a") {
        ch.postMessage({
          type: "unload-ack",
          tabId: "e2e-tab-a",
          targetTabId: msg.tabId,
          requestId: msg.requestId,
          ok: true,
          ts: Date.now(),
        });
      }
    });
    ch.postMessage({
      type: "inference-active",
      tabId: "e2e-tab-a",
      modelId: "gemma-3-27b",
      ts: Date.now(),
    });
  });

  // Tab B should display the multi-tab warning banner and clear it after unload handshake
  await pageB.waitForSelector("#multitab-banner:not([hidden])", { timeout: 5000 });
  const bannerText = await pageB.textContent("#multitab-banner-text");
  assert.ok(bannerText?.includes("gemma-3-27b"), `unexpected banner text: ${bannerText}`);

  await pageB.click("#multitab-unload-btn");
  await pageB.waitForSelector("#multitab-banner[hidden]", { state: "attached", timeout: 5000 });
  console.log("multitab-e2e: ok");
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(code);
