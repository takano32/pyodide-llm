// tests/browser/i18n-shortcuts-e2e.ts (T927.3.3, T3158.3.2):
// Playwright E2E check across Chromium, Firefox, and WebKit for ja/en locale toggle reload
// persistence and keyboard shortcuts modal.
//
//   node tests/browser/i18n-shortcuts-e2e.ts [url] [--browser chromium|firefox|webkit|chrome|msedge|all]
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

      // Toggle language and verify persistence across reload
      const langBtn = page.locator("#lang-toggle");
      await langBtn.waitFor({ state: "visible" });
      const initialLang = await page.evaluate(() => document.documentElement.lang);
      await langBtn.click();
      const toggledLang = await page.evaluate(() => document.documentElement.lang);
      assert.notEqual(toggledLang, initialLang, `[${target.name}] Clicking #lang-toggle must switch document lang`);

      await page.reload({ waitUntil: "domcontentloaded" });
      await langBtn.waitFor({ state: "visible" });
      const reloadedLang = await page.evaluate(() => document.documentElement.lang);
      assert.equal(reloadedLang, toggledLang, `[${target.name}] Selected locale must persist after reload`);

      // Open shortcuts modal via '?' and close via Escape
      await page.locator("header").click();
      await page.keyboard.press("Shift+?");
      const modal = page.locator("#shortcuts-modal");
      await modal.waitFor({ state: "visible" });
      assert.equal(await modal.getAttribute("role"), "dialog", `[${target.name}] modal role must be dialog`);
      assert.equal(await modal.getAttribute("aria-modal"), "true", `[${target.name}] modal aria-modal must be true`);

      await page.keyboard.press("Escape");
      assert.equal(await modal.isHidden(), true, `[${target.name}] Escape must close #shortcuts-modal`);

      console.log(`i18n-shortcuts-e2e [${target.name}]: ok`);
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (error) {
  console.error(`i18n-shortcuts-e2e: FAILED - ${errorMessage(error)}`);
  code = 1;
}
await leave(code);
