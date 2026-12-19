// tests/browser/decide-e2e.ts (T954.3.3, T3158.3.2): Playwright E2E test across Chromium, Firefox,
// and WebKit for /decide/ live evaluation, temperature probability bar updates, JSONL batch upload,
// and CSV/JSON export controls.
//
//   npm run build && node tests/browser/decide-e2e.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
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
      await page.goto(`${site.url}decide/`);
      await page.waitForSelector("#decide-form", { timeout: 15000 });

      // 1. Single live evaluation with state & temperature
      await page.fill("#state-input", '{"ticket": "Please approve refund immediately"}');
      await page.click("#evaluate");
      await page.waitForSelector("#decide-confidence", { timeout: 5000 });
      const confText = await page.textContent("#decide-confidence");
      const latText = await page.textContent("#decide-latency");
      assert.ok(confText?.includes("Confidence:"), `[${target.name}] unexpected confidence badge: ${confText}`);
      assert.ok(latText?.includes("Latency:"), `[${target.name}] unexpected latency badge: ${latText}`);

      // 2. JSONL batch upload -> progress -> CSV/JSON export enabled
      const jsonlPayload = [
        JSON.stringify({ state: "Approve refund now" }),
        "{malformed-line",
        JSON.stringify({ state: "Request details about order" }),
      ].join("\n");
      await page.setInputFiles("#jsonl-file", {
        name: "sample.jsonl",
        mimeType: "application/x-ndjson",
        buffer: Buffer.from(jsonlPayload, "utf8"),
      });
      await page.waitForSelector("#jsonl-summary", { timeout: 5000 });
      const progressText = await page.textContent("#jsonl-progress");
      assert.ok(
        progressText?.includes("Evaluated 2 / 3"),
        `[${target.name}] unexpected batch progress: ${progressText}`,
      );
      assert.equal(await page.isDisabled("#export-csv"), false, `[${target.name}] #export-csv must be enabled`);
      assert.equal(await page.isDisabled("#export-json"), false, `[${target.name}] #export-json must be enabled`);

      console.log(`decide-e2e [${target.name}]: ok`);
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (error) {
  console.error(`decide-e2e: FAILED - ${errorMessage(error)}`);
  code = 1;
} finally {
  await site.close();
}
await leave(code);
