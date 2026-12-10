// tests/browser/branches-templates-e2e.ts (T949.3.2, T949.3.3):
// Playwright E2E check for < 1/2 > branch navigation and system prompt template create/switch/delete.
import assert from "node:assert/strict";
import { chromium } from "playwright";

const url = process.argv[2] ?? "http://127.0.0.1:8080/";

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(url, { waitUntil: "domcontentloaded" });

  // 1. Branch regenerate + < 1/2 > navigation
  await page.locator("#branch-regen-btn").click();
  assert.equal(await page.locator("#branch-counter").textContent(), "2 / 2");
  await page.locator("#branch-prev-btn").click();
  assert.equal(await page.locator("#branch-counter").textContent(), "1 / 2");
  await page.locator("#branch-next-btn").click();
  assert.equal(await page.locator("#branch-counter").textContent(), "2 / 2");

  // 2. Open settings and create/switch/delete system prompt template
  const settings = page.locator("#settings");
  if ((await settings.getAttribute("open")) === null) {
    await page.locator("#settings summary").click();
  }
  await page.locator("#system").fill("Answer in haiku.");
  await page.locator("#template-name").fill("Haiku Mode");
  await page.locator("#template-save").click();

  const selectedVal = await page.locator("#template-select").inputValue();
  assert.ok(selectedVal.startsWith("custom-"), `Expected custom template selected, got ${selectedVal}`);

  await page.locator("#template-delete").click();
  const afterDeleteOpts = await page.locator("#template-select option").allTextContents();
  assert.equal(afterDeleteOpts.includes("Haiku Mode"), false);

  console.log("branches-templates-e2e: ok");
} finally {
  await browser.close();
}
