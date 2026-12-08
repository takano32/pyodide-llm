// tests/browser/native-zero-pyodide-in-browser.ts (T892.2.1):
// Playwright E2E test verifying that a site/URL checkpoint boots and runs inference
// end-to-end with Pyodide network URLs completely blocked (zero-Pyodide native path).
//
//   npm run build && node tests/browser/native-zero-pyodide-in-browser.ts [chromium|firefox|webkit|chrome]
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave, scratch } from "../lib/leave.ts";

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as unknown as Record<string, playwright.BrowserType>)[channel ? "chromium" : engine];
const executablePath =
  process.env.CHROME_PATH ||
  (!channel && engine === "chromium" && !fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

// Build a valid 748-byte float32 Llama checkpoint (dim=4, hidden=4, layers=1, heads=2, kv=2, vocab=6, seq=16)
const HEADER = [4, 4, 1, 2, 2, 6, 16];
const SIZE = 748;
const ckpt = new Uint8Array(SIZE);
new Int32Array(ckpt.buffer, 0, 7).set(HEADER);
const floats = new Float32Array(ckpt.buffer, 28);
for (let i = 0; i < floats.length; i++) floats[i] = ((i % 7) - 3) * 0.05;

// Matching 6-piece tokenizer.bin
const pieces: Array<[number, string]> = [[0, "<unk>"], [0, "<s>"], [0, "</s>"], [-1.0, " "], [-1.0, "a"], [-0.1, " a"]];
const enc = new TextEncoder();
const encoded = pieces.map(([s, t]) => [s, enc.encode(t)] as const);
const tokBin = new Uint8Array(4 + encoded.reduce((a, [, b]) => a + 8 + b.length, 0));
const view = new DataView(tokBin.buffer);
view.setInt32(0, 4, true);
let at = 4;
for (const [score, bytes] of encoded) {
  view.setFloat32(at, score, true);
  view.setInt32(at + 4, bytes.length, true);
  tokBin.set(bytes, at + 8);
  at += 8 + bytes.length;
}

const site = await serving();
const browser = await kind.launchPersistentContext(scratch("native-zero-pyodide-"), {
  headless: true,
  channel,
  executablePath,
  viewport: { width: 1280, height: 800 },
});

try {
  const blockedPyodide: string[] = [];
  await browser.route("**/*", async (route) => {
    const url = route.request().url();
    if (/cdn\.jsdelivr\.net|pyodide\.(?:js|mjs|asm)|\/pyodide\//i.test(url)) {
      blockedPyodide.push(url);
      await route.abort("blockedbyclient");
      return;
    }
    if (url === "https://mock.local/tiny.bin") {
      const rangeHeader = route.request().headers().range;
      const cors = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges",
        "Accept-Ranges": "bytes",
        "Content-Type": "application/octet-stream",
      };
      if (rangeHeader) {
        const m = /^bytes=(\d+)-(\d*)$/.exec(rangeHeader);
        if (m) {
          const start = Number(m[1]);
          const end = m[2] ? Math.min(Number(m[2]), SIZE - 1) : SIZE - 1;
          const slice = Buffer.from(ckpt.subarray(start, end + 1));
          await route.fulfill({
            status: 206,
            headers: {
              ...cors,
              "Content-Range": `bytes ${start}-${end}/${SIZE}`,
              "Content-Length": String(slice.length),
            },
            body: slice,
          });
          return;
        }
      }
      await route.fulfill({
        status: 200,
        headers: { ...cors, "Content-Length": String(SIZE) },
        body: Buffer.from(ckpt),
      });
      return;
    }
    if (url === "https://mock.local/tok.bin") {
      await route.fulfill({
        status: 200,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Content-Length": String(tokBin.length),
          "Content-Type": "application/octet-stream",
        },
        body: Buffer.from(tokBin),
      });
      return;
    }
    await route.continue();
  });

  const page = browser.pages()[0] ?? await browser.newPage();
  const errors: string[] = [];
  page.on("pageerror", (e: Error) => errors.push(String(e)));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });

  const target = `${site.url}?checkpoint=${encodeURIComponent("https://mock.local/tiny.bin")}&tokenizer=${encodeURIComponent("https://mock.local/tok.bin")}&prompt=a&steps=4&coi=off`;
  await page.goto(target);

  // Wait for native worker ready without Pyodide
  await page.waitForFunction(() => Boolean((window as unknown as { __ready?: unknown }).__ready), { timeout: 30000 });
  const ready = await page.evaluate(() => (window as unknown as { __ready?: { pyodide?: string; backend?: string; seq_len?: number } }).__ready);
  assert.ok(ready, "window.__ready must be populated");
  assert.equal(ready.pyodide, undefined, `expected Pyodide to be bypassed (undefined), got ${String(ready.pyodide)}`);
  assert.ok(ready.backend?.includes("SIMD kernels"), `expected native SIMD kernel backend, got ${String(ready.backend)}`);
  assert.equal(ready.seq_len, 16);

  // Submit prompt and verify tokens stream to completion
  await page.waitForSelector("#run:not([disabled])", { timeout: 10000 });
  await page.click("#run");
  await page.waitForSelector(".message.model", { timeout: 15000 });
  await page.waitForFunction(() => {
    const btn = document.getElementById("run") as HTMLButtonElement | null;
    const msg = document.querySelector(".message.model");
    return Boolean(btn && !btn.disabled && msg && (msg.textContent ?? "").trim().length > 0);
  }, { timeout: 20000 });

  const answerText = await page.textContent(".message.model");
  assert.ok((answerText ?? "").trim().length > 0, "expected streamed model response text");
  assert.deepEqual(errors, [], `unexpected browser errors: ${errors.join("; ")}`);
  console.log(`native-zero-pyodide-in-browser: ok (${engine}, backend=${ready.backend}, blockedPyodide=${blockedPyodide.length})`);
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(0);
