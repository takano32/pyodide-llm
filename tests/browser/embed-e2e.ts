// tests/browser/embed-e2e.ts (T950.3.1, T950.3.2, T950.3.3):
// Playwright E2E verifying <pyodide-llm-chat> Shadow DOM style isolation, reactive attributes,
// unauthorized origin postMessage rejection, and cross-origin iframe streaming + abort.
//
//   npm run build:embed && node tests/browser/embed-e2e.ts [chromium|firefox|webkit|chrome]
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as playwright from "playwright-core";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const BUNDLE_PATH = path.join(ROOT, "dist-embed", "pyodide-llm-chat.js");
assert.ok(fs.existsSync(BUNDLE_PATH), "dist-embed/pyodide-llm-chat.js missing; run npm run build:embed first");
const bundleJs = fs.readFileSync(BUNDLE_PATH, "utf8");

// Cross-origin frame server simulating the COI runtime iframe
const frameHtml = `<!doctype html><script>
    const PROTOCOL = "pyodide-llm-embed";
    const VERSION = 1;
    let activeTimer = null;
    window.addEventListener("message", (ev) => {
      const d = ev.data || {};
      if (d.protocol !== PROTOCOL || d.version !== VERSION) return;
      if (d.type === "prompt") {
        const chunks = ["Hello ", "from ", "cross-origin ", "iframe!"];
        let i = 0;
        const sendNext = () => {
          if (i >= chunks.length) {
            ev.source.postMessage({ protocol: PROTOCOL, version: VERSION, type: "done", id: d.id, text: chunks.join("") }, ev.origin);
            activeTimer = null;
            return;
          }
          ev.source.postMessage({ protocol: PROTOCOL, version: VERSION, type: "token", id: d.id, text: chunks[i++] }, ev.origin);
          activeTimer = setTimeout(sendNext, 25);
        };
        sendNext();
      } else if (d.type === "abort") {
        if (activeTimer) clearTimeout(activeTimer);
        activeTimer = null;
        ev.source.postMessage({ protocol: PROTOCOL, version: VERSION, type: "aborted", id: d.id }, ev.origin);
      }
    });
    window.parent.postMessage({ protocol: PROTOCOL, version: VERSION, type: "ready" }, "*");
  </script>`;
const frameSrv = await serving("dist-embed", () => ({ body: frameHtml, type: "text/html; charset=utf-8" }));
const frameOrigin = new URL(frameSrv.url).origin;

// Parent static site server on a different port (distinct origin!)
const hostHtml = `<!doctype html>
  <style>button { background: rgb(255, 0, 0) !important; font-size: 40px !important; }</style>
  <pyodide-llm-chat id="chat" model="tiny-lm" theme="light" max-tokens="128" src="${frameOrigin}/" allowed-origins="${frameOrigin}"></pyodide-llm-chat>
  <script type="module" src="/pyodide-llm-chat.js"></script>`;
const hostSrv = await serving("dist-embed", (name) =>
  name === "pyodide-llm-chat.js"
    ? { body: bundleJs, type: "text/javascript; charset=utf-8" }
    : { body: hostHtml, type: "text/html; charset=utf-8" },
);
const hostOrigin = new URL(hostSrv.url).origin;

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as Record<string, typeof playwright.chromium>)[channel ? "chromium" : engine];
const executablePath =
  process.env.CHROME_PATH ||
  (!channel && engine === "chromium" && !fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

let code = 0;
const browser = await kind.launchPersistentContext(scratch("embed-e2e-"), {
  headless: true,
  channel,
  executablePath,
  viewport: { width: 1024, height: 768 },
});

try {
  const page = browser.pages()[0] ?? (await browser.newPage());
  await page.goto(`${hostOrigin}/`, { waitUntil: "networkidle" });

  // T950.3.1: Shadow DOM style isolation & reactive attributes
  const isolation = await page.evaluate(() => {
    const el = document.getElementById("chat");
    const root = el?.shadowRoot;
    const btn = root?.querySelector("button");
    const badge = root?.querySelector(".model-badge");
    const beforeModel = badge?.textContent;
    el?.setAttribute("model", "qwen3-0.6b");
    el?.setAttribute("theme", "dark");
    return {
      hasShadow: Boolean(root),
      btnBg: btn ? getComputedStyle(btn).backgroundColor : "",
      beforeModel,
      afterModel: badge?.textContent,
      dataTheme: el?.getAttribute("data-theme"),
    };
  });
  assert.equal(isolation.hasShadow, true);
  assert.notEqual(isolation.btnBg, "rgb(255, 0, 0)", "host page CSS must not leak into Shadow DOM button");
  assert.equal(isolation.beforeModel, "tiny-lm");
  assert.equal(isolation.afterModel, "qwen3-0.6b");
  assert.equal(isolation.dataTheme, "dark");

  // T950.3.2: Unauthorized origin postMessage rejection
  const rejected = await page.evaluate(() => {
    const el = document.getElementById("chat");
    let detail: unknown = null;
    el?.addEventListener("bridge-rejected", (ev) => {
      detail = (ev as CustomEvent).detail;
    });
    window.dispatchEvent(
      new MessageEvent("message", {
        origin: "https://evil.example",
        data: { protocol: "pyodide-llm-embed", version: 1, type: "token", id: "req-1", text: "injected" },
      }),
    );
    return detail;
  });
  assert.deepEqual(rejected, { reason: "origin_not_allowed", origin: "https://evil.example" });

  // T950.3.3: Cross-origin iframe streaming & abort
  const streamed = await page.evaluate(async () => {
    const el = document.getElementById("chat") as HTMLElement & { sendPrompt(p: string): string; abort(): void };
    el.sendPrompt("Test streaming");
    await new Promise((r) => setTimeout(r, 250));
    const bubbles = Array.from(el.shadowRoot?.querySelectorAll(".msg.assistant") ?? []).map((n) => n.textContent);
    el.sendPrompt("Test abort");
    await new Promise((r) => setTimeout(r, 30));
    el.abort();
    await new Promise((r) => setTimeout(r, 80));
    const status = el.shadowRoot?.querySelector(".status")?.textContent;
    return { bubbles, status };
  });
  assert.equal(streamed.bubbles[0], "Hello from cross-origin iframe!");
  assert.equal(streamed.status, "Stopped");

  console.log(`embed-e2e: ok (${engine}, Shadow DOM isolation, reactive attrs, origin rejection, cross-origin streaming & abort)`);
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await hostSrv.close();
  await frameSrv.close();
}
await leave(code);
