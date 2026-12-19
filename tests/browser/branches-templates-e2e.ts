// tests/browser/branches-templates-e2e.ts (T949.3.2, T949.3.3, T3158.3.2):
// Playwright E2E check across Chromium, Firefox, and WebKit for < 1/2 > branch navigation
// and system prompt template create/switch/delete.
//
//   node tests/browser/branches-templates-e2e.ts [url] [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import { errorMessage, launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave } from "../lib/leave.ts";

const rawArgs = process.argv.slice(2);
const url = rawArgs.find((arg) => arg.startsWith("http://") || arg.startsWith("https://")) ?? "http://127.0.0.1:8080/";
const targets = parseBrowserTargets(rawArgs.filter((arg) => arg !== url));
let code = 0;

try {
  for (const target of targets) {
    const browser = await target.browserType.launch(launchOptionsFor(target));
    try {
      const page = await browser.newPage();
      await page.goto(url, { waitUntil: "domcontentloaded" });

      // 1. Branch regenerate + < 1/2 > navigation
      await page.locator("#branch-regen-btn").click();
      assert.equal(await page.locator("#branch-counter").textContent(), "2 / 2", `[${target.name}] expected 2 / 2`);
      await page.locator("#branch-prev-btn").click();
      assert.equal(await page.locator("#branch-counter").textContent(), "1 / 2", `[${target.name}] expected 1 / 2`);
      await page.locator("#branch-next-btn").click();
      assert.equal(await page.locator("#branch-counter").textContent(), "2 / 2", `[${target.name}] expected 2 / 2`);

      // 2. Open settings and create/switch/delete system prompt template
      const settings = page.locator("#settings");
      if ((await settings.getAttribute("open")) === null) {
        await page.locator("#settings summary").click();
      }
      await page.locator("#system").fill("Answer in haiku.");
      await page.locator("#template-name").fill("Haiku Mode");
      await page.locator("#template-save").click();

      const selectedVal = await page.locator("#template-select").inputValue();
      assert.ok(
        selectedVal.startsWith("custom-"),
        `[${target.name}] Expected custom template selected, got ${selectedVal}`,
      );

      await page.locator("#template-delete").click();
      const afterDeleteOpts = await page.locator("#template-select option").allTextContents();
      assert.equal(
        afterDeleteOpts.includes("Haiku Mode"),
        false,
        `[${target.name}] Deleted template must be removed from #template-select`,
      );

      console.log(`branches-templates-e2e [${target.name}]: ok`);
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (error) {
  console.error(`branches-templates-e2e: FAILED - ${errorMessage(error)}`);
  code = 1;
}
await leave(code);
