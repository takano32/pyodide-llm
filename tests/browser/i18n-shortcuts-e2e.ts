// tests/browser/i18n-shortcuts-e2e.ts (T927.3.3):
// Playwright E2E check for ja/en locale toggle reload persistence and keyboard shortcuts modal.
import assert from "node:assert/strict";
import { chromium } from "playwright";

const url = process.argv[2] ?? "http://127.0.0.1:8080/";

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(url, { waitUntil: "domcontentloaded" });

  // Toggle language and verify persistence across reload
  const langBtn = page.locator("#lang-toggle");
  await langBtn.waitFor({ state: "visible" });
  const initialLang = await page.evaluate(() => document.documentElement.lang);
  await langBtn.click();
  const toggledLang = await page.evaluate(() => document.documentElement.lang);
  assert.notEqual(toggledLang, initialLang, "Clicking #lang-toggle must switch document lang");

  await page.reload({ waitUntil: "domcontentloaded" });
  await langBtn.waitFor({ state: "visible" });
  const reloadedLang = await page.evaluate(() => document.documentElement.lang);
  assert.equal(reloadedLang, toggledLang, "Selected locale must persist after reload");

  // Open shortcuts modal via '?' and close via Escape
  await page.locator("header").click();
  await page.keyboard.press("Shift+?");
  const modal = page.locator("#shortcuts-modal");
  await modal.waitFor({ state: "visible" });
  assert.equal(await modal.getAttribute("role"), "dialog");
  assert.equal(await modal.getAttribute("aria-modal"), "true");

  await page.keyboard.press("Escape");
  assert.equal(await modal.isHidden(), true, "Escape must close #shortcuts-modal");

  console.log("i18n-shortcuts-e2e: ok");
} finally {
  await browser.close();
}
