// tests/browser/multitab-e2e.ts (T943.3.3, T3158.3.1): Playwright 2-page E2E test simulating cross-tab
// BroadcastChannel active-inference warning banner and safe unload-request handshake across
// Chromium, Firefox, and WebKit.
//
//   npm run build && node tests/browser/multitab-e2e.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import { launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const targets = parseBrowserTargets();
const site = await serving("dist");
let code = 0;

try {
  for (const target of targets) {
    const browser = await target.browserType.launch(launchOptionsFor(target));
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
      assert.ok(bannerText?.includes("gemma-3-27b"), `[${target.name}] unexpected banner text: ${bannerText}`);

      await pageB.click("#multitab-unload-btn");
      await pageB.waitForSelector("#multitab-banner[hidden]", { state: "attached", timeout: 5000 });
      console.log(`multitab-e2e [${target.name}]: ok`);
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await site.close();
}
await leave(code);
