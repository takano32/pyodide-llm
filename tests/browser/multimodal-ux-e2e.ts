// tests/browser/multimodal-ux-e2e.ts (T922.3.2, T922.3.3):
// Playwright E2E check for multi-image attachment, reorder, delete, and invalid file rejection/recovery.
import assert from "node:assert/strict";
import { chromium } from "playwright";

const url = process.argv[2] ?? "http://127.0.0.1:8080/";

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(url, { waitUntil: "domcontentloaded" });

  // Reveal the multimodal bar (simulating a vision model selection)
  await page.evaluate(() => {
    const bar = document.getElementById("vision");
    if (bar) bar.hidden = false;
  });

  // Minimal 1x1 PNG buffer
  const pngBytes = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    "base64",
  );

  // Attach 2 valid images via file input
  const input = page.locator("#image-file");
  await input.setInputFiles([
    { name: "alpha.png", mimeType: "image/png", buffer: pngBytes },
    { name: "beta.png", mimeType: "image/png", buffer: pngBytes },
  ]);

  await page.waitForSelector("#image-previews .image-thumb-card");
  assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 2);
  const budgetText = await page.locator("#image-budget").textContent();
  assert.ok(budgetText?.includes("vision tokens"), `Expected budget text, got: ${budgetText}`);

  // Reorder: move second image earlier
  await page.locator('#image-previews .image-thumb-card button[aria-label="Move beta.png earlier"]').click();
  const firstName = await page.locator("#image-previews .image-thumb-card .image-thumb-name").first().textContent();
  assert.equal(firstName, "beta.png");

  // Delete one image
  await page.locator('#image-previews .image-thumb-card button[aria-label="Remove beta.png"]').click();
  assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 1);

  // Attach unsupported format -> error alert shown, existing image preserved
  await input.setInputFiles([{ name: "bad.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") }]);
  const errText = await page.locator("#image-error").textContent();
  assert.ok(errText?.includes("Unsupported file format"), `Expected error text, got: ${errText}`);
  assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 1);

  // Clear all recovers cleanly
  await page.locator("#image-clear").click();
  assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 0);
  assert.equal(await page.locator("#image-error").isHidden(), true);

  console.log("multimodal-ux-e2e: ok");
} finally {
  await browser.close();
}
