// tests/browser/local-mirror-e2e.ts (T948.3.3, T3158.3.2): Playwright E2E test across Chromium,
// Firefox, and WebKit verifying ?hf_endpoint= custom mirror badge + reset button and local
// folder/file selection hooks.
//
//   npm run build && node tests/browser/local-mirror-e2e.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import { errorMessage, launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const targets = parseBrowserTargets();
const site = await serving("dist");
let code = 0;

try {
  for (const target of targets) {
    const browser = await target.browserType.launch(launchOptionsFor(target));
    try {
      const page = await browser.newPage();
      await page.goto(`${site.url}?hf_endpoint=${encodeURIComponent("https://hf-mirror.com")}`);

      // Custom HF mirror badge should appear for ?hf_endpoint=
      await page.waitForSelector("#hf-mirror-badge:not([hidden])", { timeout: 15000 });
      const badgeText = await page.textContent("#hf-mirror-badge");
      assert.ok(badgeText?.includes("hf-mirror.com"), `[${target.name}] unexpected mirror badge: ${badgeText}`);

      // Reset button clears mirror back to default huggingface.co
      await page.click("#hf-mirror-reset");
      await page.waitForSelector("#hf-mirror-badge[hidden]", { state: "attached", timeout: 5000 });

      // Local folder button and hidden webkitdirectory input are present
      await page.waitForSelector("#local-folder-btn", { state: "visible", timeout: 5000 });
      await page.waitForSelector("#local-folder-input", { state: "attached", timeout: 5000 });

      console.log(`local-mirror-e2e [${target.name}]: ok`);
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (error) {
  console.error(`local-mirror-e2e: FAILED - ${errorMessage(error)}`);
  code = 1;
} finally {
  await site.close();
}
await leave(code);
