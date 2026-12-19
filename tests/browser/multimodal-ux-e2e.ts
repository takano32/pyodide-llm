// tests/browser/multimodal-ux-e2e.ts (T922.3.2, T922.3.3, T3158.3.2):
// Playwright E2E check across Chromium, Firefox, and WebKit for multi-image attachment, reorder,
// delete, and invalid file rejection/recovery.
//
//   node tests/browser/multimodal-ux-e2e.ts [url] [--browser chromium|firefox|webkit|chrome|msedge|all]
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
      assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 2, `[${target.name}] expected 2 thumbs`);
      const budgetText = await page.locator("#image-budget").textContent();
      assert.ok(budgetText?.includes("vision tokens"), `[${target.name}] Expected budget text, got: ${budgetText}`);

      // Reorder: move second image earlier
      await page.locator('#image-previews .image-thumb-card button[aria-label="Move beta.png earlier"]').click();
      const firstName = await page.locator("#image-previews .image-thumb-card .image-thumb-name").first().textContent();
      assert.equal(firstName, "beta.png", `[${target.name}] Expected beta.png moved first`);

      // Delete one image
      await page.locator('#image-previews .image-thumb-card button[aria-label="Remove beta.png"]').click();
      assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 1, `[${target.name}] expected 1 thumb after delete`);

      // Attach unsupported format -> error alert shown, existing image preserved
      await input.setInputFiles([{ name: "bad.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") }]);
      const errText = await page.locator("#image-error").textContent();
      assert.ok(errText?.includes("Unsupported file format"), `[${target.name}] Expected error text, got: ${errText}`);
      assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 1, `[${target.name}] existing thumb must be preserved`);

      // Clear all recovers cleanly
      await page.locator("#image-clear").click();
      assert.equal(await page.locator("#image-previews .image-thumb-card").count(), 0, `[${target.name}] expected 0 thumbs after clear`);
      assert.equal(await page.locator("#image-error").isHidden(), true, `[${target.name}] #image-error must be hidden after clear`);

      console.log(`multimodal-ux-e2e [${target.name}]: ok`);
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (error) {
  console.error(`multimodal-ux-e2e: FAILED - ${errorMessage(error)}`);
  code = 1;
}
await leave(code);
