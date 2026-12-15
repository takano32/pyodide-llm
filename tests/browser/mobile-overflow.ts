// tests/browser/mobile-overflow.ts (T952.3):
// Playwright E2E verifying zero horizontal overflow (scrollWidth <= clientWidth) and
// light/dark WCAG AA contrast across /, ModelPicker, /benchmark/, and /decide/ at 375px and 390px.
//
//   npm run build && node tests/browser/mobile-overflow.ts [chromium|firefox|webkit|chrome]
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave, scratch } from "../lib/leave.ts";

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as Record<string, typeof playwright.chromium>)[channel ? "chromium" : engine];
const executablePath =
  process.env.CHROME_PATH ||
  (!channel && engine === "chromium" && !fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

function stubWorker() {
  const Real = window.Worker;
  (window as unknown as Record<string, unknown>).Worker = class extends EventTarget {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    constructor(url: string | URL, options?: WorkerOptions) {
      if (!/\/_astro\/worker\.[\w-]+\.js/.test(String(url))) return new Real(url, options) as unknown as this;
      super();
      this.onmessage = null;
    }
    postMessage(message: { type?: string; load?: unknown }) {
      if (message.type === "init") {
        setTimeout(() => {
          this.onmessage?.({
            data: {
              type: "ready",
              load: message.load,
              pyodide: "0.0.0",
              backend: "stub",
              seq_len: 4096,
              heap: undefined,
              threads: 1,
              gpu: "",
              seconds: { pyodide: 0, download: 0, construct: 0 },
            },
          });
        }, 20);
      }
    }
    terminate() {}
  };
}

function parseRgb(rgb: string): [number, number, number] {
  const m = rgb.match(/rgba?\(\s*(\d+),\s*(\d+),\s*(\d+)/);
  assert.ok(m, `unexpected rgb string: ${rgb}`);
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

function contrast(fgRgb: string, bgRgb: string): number {
  const lum = ([r, g, b]: [number, number, number]) => {
    const lin = (c: number) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
    };
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  };
  const l1 = lum(parseRgb(fgRgb));
  const l2 = lum(parseRgb(bgRgb));
  const [hi, lo] = l1 >= l2 ? [l1, l2] : [l2, l1];
  return (hi + 0.05) / (lo + 0.05);
}

const VIEWPORTS = [
  { width: 375, height: 812 },
  { width: 390, height: 844 },
] as const;

const THEMES = ["light", "dark"] as const;

const site = await serving();
let code = 0;
const browser = await kind.launchPersistentContext(scratch("mobile-overflow-"), {
  headless: true,
  channel,
  executablePath,
  viewport: VIEWPORTS[0],
});

try {
  const page = browser.pages()[0] ?? (await browser.newPage());
  const errors: string[] = [];
  page.on("pageerror", (e: Error) => errors.push(String(e)));

  await page.addInitScript(stubWorker);
  // T2801: capture any Content-Security-Policy violations during browser navigation
  await page.addInitScript(() => {
    const bag: string[] = [];
    (globalThis as unknown as Record<string, unknown>).__cspViolations = bag;
    document.addEventListener("securitypolicyviolation", (ev) => {
      bag.push(`${ev.violatedDirective}:${ev.blockedURI}`);
    });
  });

  for (const colorScheme of THEMES) {
    await page.emulateMedia({ colorScheme });

    for (const vp of VIEWPORTS) {
      await page.setViewportSize(vp);

      // 1. Chat page (/) + ModelPicker modal
      await page.goto(`${site.url}?coi=off`, { waitUntil: "domcontentloaded" });
      await page.waitForSelector("#model-picker-trigger", { timeout: 30000 });

      const chatMetrics = await page.evaluate(() => {
        const doc = document.documentElement;
        const bodyStyle = getComputedStyle(document.body);
        const link = document.querySelector("a");
        return {
          scrollWidth: doc.scrollWidth,
          clientWidth: doc.clientWidth,
          bodyColor: bodyStyle.color,
          bodyBg: bodyStyle.backgroundColor,
          linkColor: link ? getComputedStyle(link).color : null,
        };
      });
      assert.ok(
        chatMetrics.scrollWidth <= chatMetrics.clientWidth,
        `[${colorScheme} ${vp.width}px] / overflow: scrollWidth=${chatMetrics.scrollWidth} > clientWidth=${chatMetrics.clientWidth}`,
      );
      const bodyRatio = contrast(chatMetrics.bodyColor, chatMetrics.bodyBg);
      assert.ok(bodyRatio >= 4.5, `[${colorScheme} ${vp.width}px] / body contrast ${bodyRatio.toFixed(2)}:1 < 4.5:1`);

      // T978.4.1: iPhone SE (375x667 idle & 375x300 keyboard-open) layout proportions
      if (vp.width === 375) {
        await page.setViewportSize({ width: 375, height: 667 });
        await page.waitForTimeout(50);
        const seIdle = await page.evaluate(() => {
          const header = document.querySelector("header")?.getBoundingClientRect();
          const chat = document.getElementById("chat")?.getBoundingClientRect();
          const footer = document.querySelector("footer")?.getBoundingClientRect();
          const doc = document.documentElement;
          return {
            scrollWidth: doc.scrollWidth,
            clientWidth: doc.clientWidth,
            headerHeight: header ? header.height : 999,
            chatHeight: chat ? chat.height : 0,
            footerHeight: footer ? footer.height : 999,
          };
        });
        assert.ok(
          seIdle.scrollWidth <= seIdle.clientWidth,
          `[${colorScheme} 375x667] overflow: scrollWidth=${seIdle.scrollWidth} > clientWidth=${seIdle.clientWidth}`,
        );
        assert.ok(
          seIdle.headerHeight <= 88,
          `[${colorScheme} 375x667] header too tall: ${seIdle.headerHeight.toFixed(1)}px > 88px`,
        );
        assert.ok(
          seIdle.footerHeight <= 110,
          `[${colorScheme} 375x667] idle footer too tall: ${seIdle.footerHeight.toFixed(1)}px > 110px`,
        );
        assert.ok(
          seIdle.chatHeight >= 667 * 0.6,
          `[${colorScheme} 375x667] #chat too small: ${seIdle.chatHeight.toFixed(1)}px < ${(667 * 0.6).toFixed(1)}px`,
        );

        // T980: verify MutationObserver on attachment bars does not spin an infinite microtask loop
        const idleCheck = await page.evaluate(
          () =>
            new Promise<{ rafCount: number; mutations: number }>((resolve) => {
              let mutations = 0;
              let rafCount = 0;
              const obs = new MutationObserver((records) => {
                mutations += records.length;
              });
              for (const id of ["rag-bar", "audio-attach-bar", "vision", "attach-open"]) {
                const el = document.getElementById(id);
                if (el) obs.observe(el, { attributes: true, childList: true, subtree: true });
              }
              const start = performance.now();
              const tick = () => {
                rafCount += 1;
                if (performance.now() - start >= 250) {
                  obs.disconnect();
                  resolve({ rafCount, mutations });
                  return;
                }
                requestAnimationFrame(tick);
              };
              requestAnimationFrame(tick);
            }),
        );
        assert.ok(
          idleCheck.rafCount >= 4,
          `[${colorScheme} 375x667] main thread unresponsive during idle check: rafCount=${idleCheck.rafCount}`,
        );
        assert.ok(
          idleCheck.mutations <= 5,
          `[${colorScheme} 375x667] runaway MutationObserver loop detected: mutations=${idleCheck.mutations}`,
        );

        // Keyboard-open viewport equivalent (375x300)
        await page.setViewportSize({ width: 375, height: 300 });
        await page.focus("#prompt");
        await page.waitForTimeout(50);
        const seKb = await page.evaluate(() => {
          const header = document.querySelector("header")?.getBoundingClientRect();
          const chat = document.getElementById("chat")?.getBoundingClientRect();
          const footer = document.querySelector("footer")?.getBoundingClientRect();
          const status = document.getElementById("status");
          const statusDisplay = status ? getComputedStyle(status).display : "none";
          return {
            headerTop: header ? header.top : -1,
            chatHeight: chat ? chat.height : 0,
            footerHeight: footer ? footer.height : 999,
            statusDisplay,
            hasKeyboardClass: document.body.classList.contains("keyboard-open"),
          };
        });
        assert.equal(seKb.hasKeyboardClass, true, `[${colorScheme} 375x300] body.keyboard-open must be active`);
        assert.ok(seKb.headerTop >= -0.5, `[${colorScheme} 375x300] header overlaps top status bar: top=${seKb.headerTop}`);
        assert.equal(seKb.statusDisplay, "none", `[${colorScheme} 375x300] #status must hide when keyboard is open`);
        assert.ok(
          seKb.footerHeight <= 80,
          `[${colorScheme} 375x300] keyboard-open footer too tall: ${seKb.footerHeight.toFixed(1)}px > 80px`,
        );
        assert.ok(
          seKb.chatHeight >= 140,
          `[${colorScheme} 375x300] keyboard-open #chat too small: ${seKb.chatHeight.toFixed(1)}px < 140px`,
        );

        await page.evaluate(() => {
          const el = document.getElementById("prompt");
          if (el instanceof HTMLElement) el.blur();
        });
        await page.setViewportSize(vp);
        await page.waitForTimeout(100);
      }

      // Open ModelPicker and verify no horizontal overflow and dialog fits viewport
      await page.click("#model-picker-trigger");
      await page.waitForSelector("#picker-dialog", { state: "visible", timeout: 10000 });
      const pickerMetrics = await page.evaluate(() => {
        const doc = document.documentElement;
        const dialog = document.querySelector("#picker-dialog");
        const rect = dialog ? dialog.getBoundingClientRect() : null;
        return {
          scrollWidth: doc.scrollWidth,
          clientWidth: doc.clientWidth,
          dialogRight: rect ? rect.right : 0,
          dialogLeft: rect ? rect.left : 0,
        };
      });
      assert.ok(
        pickerMetrics.scrollWidth <= pickerMetrics.clientWidth,
        `[${colorScheme} ${vp.width}px] ModelPicker overflow: scrollWidth=${pickerMetrics.scrollWidth} > clientWidth=${pickerMetrics.clientWidth}`,
      );
      assert.ok(
        pickerMetrics.dialogLeft >= -1 && pickerMetrics.dialogRight <= vp.width + 1,
        `[${colorScheme} ${vp.width}px] #picker-dialog out of bounds: left=${pickerMetrics.dialogLeft}, right=${pickerMetrics.dialogRight}`,
      );
      await page.keyboard.press("Escape");

      // 2. /benchmark/
      await page.goto(`${site.url}benchmark/?coi=off`, { waitUntil: "domcontentloaded" });
      await page.waitForSelector("main", { timeout: 15000 });
      const benchMetrics = await page.evaluate(() => {
        const doc = document.documentElement;
        const bodyStyle = getComputedStyle(document.body);
        const intro = document.querySelector(".intro");
        return {
          scrollWidth: doc.scrollWidth,
          clientWidth: doc.clientWidth,
          bodyColor: bodyStyle.color,
          bodyBg: bodyStyle.backgroundColor,
          introColor: intro ? getComputedStyle(intro).color : null,
        };
      });
      assert.ok(
        benchMetrics.scrollWidth <= benchMetrics.clientWidth,
        `[${colorScheme} ${vp.width}px] /benchmark/ overflow: scrollWidth=${benchMetrics.scrollWidth} > clientWidth=${benchMetrics.clientWidth}`,
      );
      if (benchMetrics.introColor) {
        const introRatio = contrast(benchMetrics.introColor, benchMetrics.bodyBg);
        assert.ok(introRatio >= 4.5, `[${colorScheme} ${vp.width}px] /benchmark/ .intro contrast ${introRatio.toFixed(2)}:1 < 4.5:1`);
      }

      // 3. /decide/
      await page.goto(`${site.url}decide/?coi=off`, { waitUntil: "domcontentloaded" });
      await page.waitForSelector("main", { timeout: 15000 });
      const decideMetrics = await page.evaluate(() => {
        const doc = document.documentElement;
        const bodyStyle = getComputedStyle(document.body);
        const intro = document.querySelector(".intro");
        return {
          scrollWidth: doc.scrollWidth,
          clientWidth: doc.clientWidth,
          bodyColor: bodyStyle.color,
          bodyBg: bodyStyle.backgroundColor,
          introColor: intro ? getComputedStyle(intro).color : null,
        };
      });
      assert.ok(
        decideMetrics.scrollWidth <= decideMetrics.clientWidth,
        `[${colorScheme} ${vp.width}px] /decide/ overflow: scrollWidth=${decideMetrics.scrollWidth} > clientWidth=${decideMetrics.clientWidth}`,
      );
      if (decideMetrics.introColor) {
        const introRatio = contrast(decideMetrics.introColor, decideMetrics.bodyBg);
        assert.ok(introRatio >= 4.5, `[${colorScheme} ${vp.width}px] /decide/ .intro contrast ${introRatio.toFixed(2)}:1 < 4.5:1`);
      }
    }
  }

  assert.deepEqual(errors, [], `unexpected page errors: ${errors.join("; ")}`);
  console.log(`mobile-overflow: ok (${engine}, viewports=375px/390px, themes=light/dark, pages=/, picker, /benchmark/, /decide/)`);
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(code);
