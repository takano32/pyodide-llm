// tests/browser/markdown-in-browser.ts (T554, T556, T810.2): how the built model page draws an answer, in a real
// browser, with a made-up model worker in place of the page's (no Pyodide, no model): verifies local-bundled marked +
// DOMPurify, thought fold, XSS sanitization, incremental block identity, KaTeX inline/display math, and Shiki syntax highlighting.
//
//   npm run build && node tests/browser/markdown-in-browser.ts [chromium|firefox|webkit|chrome]
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave, scratch } from "../lib/leave.ts";

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as any)[channel ? "chromium" : engine];
const executablePath =
  process.env.CHROME_PATH ||
  (!channel && engine === "chromium" && !fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

const THOUGHT = "Let me think about **this** <b>first</b>.\n";
const ANSWER =
  "# Heading\n\nSome **bold**, *italic*, inline math $x^2 + y^2 = z^2$, and `code`.\nA second line.\n\n" +
  "$$\\frac{1}{2} + \\frac{1}{2} = 1$$\n\n" +
  "- one\n- two\n\n" +
  "| a | b |\n|:-|-:|\n| 1 | 2 |\n\n" +
  "```js\nlet x = '<b>'; // a line far wider than a phone's screen, which scrolls in its block and never the page\n```\n\n" +
  "<img src=x onerror=\"window.__ran=1\"> [x](javascript:window.__ran=2) ![i](https://example.com/x.png) " +
  "<a href=\"https://example.com\">a</a> <script>window.__ran=3</script>\n\n> quoted\n\nThe end.";
const TEXT = `${THOUGHT}</think>\n\n${ANSWER}`;

/** Runs in the page before its scripts: the model's worker is a made-up one (other workers are as they were). */
function madeUpWorker(text: string) {
  const Real = window.Worker;
  (window as any).__draws = 0;
  (window as any).Worker = class extends EventTarget {
    onmessage: ((event: any) => void) | null = null;
    constructor(url: string | URL, options?: WorkerOptions) {
      if (!/\/_astro\/worker\.[\w-]+\.js/.test(String(url))) return new Real(url, options) as any;
      super();
      this.onmessage = null;
    }
    tell(data: any) {
      this.onmessage?.({ data });
    }
    postMessage(message: any) {
      if (message.type === "init" || message.type === "load") {
        setTimeout(() => this.tell({
          type: "ready", load: message.load, pyodide: "0.0.0", backend: "made up", seq_len: 4096, heap: undefined, threads: 1, gpu: "",
          seconds: { pyodide: 0, download: 0, construct: 0 }, template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n",
        }), 50);
      } else if (message.type === "generate") {
        const pieces = text.match(/[\s\S]{1,3}/g) ?? [];
        let i = 0;
        const next = () => {
          if (i === 6) {
            const fold = document.querySelector(".model .bubble > details.thought") as HTMLDetailsElement | null;
            (window as any).__thinking = fold ? { open: fold.open, line: fold.querySelector("summary")?.textContent } : null;
          }
          if (i === Math.floor(pieces.length / 2)) {
            const first = document.querySelector(".model .bubble .markdown > div") as HTMLElement | null;
            if (first) first.dataset.mark = "halfway";
          }
          if (i < pieces.length) {
            this.tell({ type: "token", text: pieces[i++] });
            setTimeout(next, 1);
          } else {
            this.tell({
              type: "done", threads: 1, gpuTokens: 0, gpuSampled: 0, gpu: undefined, tokens: pieces.length + 5, prompt_tokens: 5, sampled: pieces.length,
              tokens_per_second: 100, prompt_tokens_per_second: 100, first_token_seconds: 0.1, seconds: 1, thought: 7, thought_cut: false,
            });
          }
        };
        next();
      }
    }
    terminate() {}
  };
  new MutationObserver((records) => {
    if (records.some((record) => (record.target as Element).closest?.(".model .bubble") || record.target.parentElement?.closest(".model .bubble"))) {
      (window as any).__draws += 1;
    }
  }).observe(document, { subtree: true, childList: true, characterData: true });
}

const site = await serving();
const failures: string[] = [];

async function visit(query: string) {
  const browser = await kind.launchPersistentContext(scratch("markdown-"), {
    headless: true,
    channel,
    executablePath,
    viewport: { width: 360, height: 760 },
  });
  const page = browser.pages()[0] ?? await browser.newPage();
  const said: { type: string; text: string }[] = [];
  page.on("console", (message: any) => said.push({ type: message.type(), text: message.text() }));
  page.on("pageerror", (error: Error) => said.push({ type: "error", text: String(error) }));
  await page.addInitScript(madeUpWorker, TEXT);
  await page.goto(`${site.url}${query}`);
  for (;;) {
    try {
      await page.waitForFunction(() => !(document.getElementById("run") as HTMLButtonElement | null)?.disabled, null, { timeout: 60000 });
      break;
    } catch (error) {
      if (/context was destroyed|navigation/i.test(String(error))) continue;
      const status = await page.evaluate(() => document.getElementById("status-text")?.textContent).catch(() => "?");
      throw new Error(`${query}: the page did not come to ready (its status line: ${status}; its console: ${said.map((line) => line.text).join(" | ")})`);
    }
  }
  await page.fill("#prompt", "Say something");
  await page.click("#run");
  await page.waitForFunction(() => document.querySelector(".model .meta summary"), null, { timeout: 60000 });
  // Wait for lazy KaTeX & Shiki enhancements triggered on done
  await page.waitForFunction(() =>
    Boolean(document.querySelector(".model .bubble .katex")) && Boolean(document.querySelector(".model .bubble .shiki-block pre.shiki")),
    null,
    { timeout: 30000 },
  );
  const seen = await page.evaluate(() => {
    const bubble = [...document.querySelectorAll(".model .bubble")].pop()!;
    const all = [...bubble.querySelectorAll("*")];
    const details = bubble.querySelector(":scope > details.thought") as HTMLDetailsElement | null;
    const shikiSpan = bubble.querySelector(".shiki-block pre.shiki span[style]");
    return {
      text: bubble.textContent ?? "",
      thought: bubble.querySelector(":scope > details.thought > div")?.textContent ?? null,
      fold: details && { open: details.open, line: details.querySelector("summary")?.textContent ?? null },
      thinking: (window as any).__thinking ?? null,
      answer: bubble.querySelector(":scope > .answer")?.textContent ?? null,
      markdown: Boolean(bubble.querySelector(".markdown")),
      katexInline: bubble.querySelectorAll(".katex-inline .katex").length,
      katexBlock: bubble.querySelectorAll(".katex-block .katex-display").length,
      shikiBlocks: bubble.querySelectorAll(".shiki-block pre.shiki").length,
      shikiStyled: Boolean(shikiSpan?.getAttribute("style")?.includes("color:")),
      tags: [...new Set(all.map((element) => element.localName))].sort(),
      inChat: [...document.querySelectorAll(".message.model :is(a, img, script, iframe, input)")].length,
      ran: (window as any).__ran ?? null,
      halfway: Boolean(bubble.querySelector("[data-mark=halfway]")),
      draws: (window as any).__draws,
      wide: document.documentElement.scrollWidth > innerWidth,
    };
  });
  await closed(() => browser.close());
  return { seen, said };
}

const tokens = TEXT.match(/[\s\S]{1,3}/g)!.length;
const check = (what: string, fact: any, why: string) => { if (!fact) failures.push(`${what}: ${why}`); };

for (const [query, name] of [["", "the page (its service worker)"], ["?coi=off", "?coi=off"]]) {
  const { seen, said } = await visit(query);
  check(name, seen.markdown, "the answer is not drawn as Markdown");
  check(name, seen.thought === THOUGHT.trim(), `the thinking is not plain text as it was written: ${JSON.stringify(seen.thought)}`);
  check(name, seen.thinking?.open === true && seen.thinking.line === "Thinking…", `the fold while it thinks: ${JSON.stringify(seen.thinking)}`);
  check(name, seen.fold?.open === false && seen.fold.line === "Thought for 7 tokens", `the fold at the end: ${JSON.stringify(seen.fold)}`);
  for (const tag of ["h1", "p", "strong", "em", "code", "pre", "ul", "li", "table", "th", "td", "br"]) {
    check(name, seen.tags.includes(tag), `no ${tag} drawn (${seen.tags})`);
  }
  check(name, seen.katexInline >= 1, `no inline KaTeX rendered (${seen.katexInline})`);
  check(name, seen.katexBlock >= 1, `no display KaTeX rendered (${seen.katexBlock})`);
  check(name, seen.shikiBlocks >= 1 && seen.shikiStyled, `Shiki code highlighting not rendered (${seen.shikiBlocks}, styled=${seen.shikiStyled})`);
  check(name, seen.inChat === 0 && seen.ran === null, `a link, image, script or box in the chat (${seen.inChat}), or the model's script ran (${seen.ran})`);
  for (const text of ["<img src=x onerror=\"window.__ran=1\">", "[x](javascript:window.__ran=2)", "![i](https://example.com/x.png)", "<script>window.__ran=3</script>", "> quoted", "**this** <b>first</b>"]) {
    check(name, seen.text.includes(text), `not said as written: ${text}`);
  }
  check(name, !seen.wide, "the page scrolls sideways at 360 px");
  check(name, seen.halfway, "the first block drawn halfway is not the same element at the end");
  check(name, seen.draws < tokens / 2, `drawn ${seen.draws} times for ${tokens} tokens`);
  const errors = said.filter((line) => line.type === "error");
  check(name, errors.length === 0, `console errors: ${errors.map((line) => line.text).join(" | ")}`);
  check(name, !said.some((line) => /^markdown:/.test(line.text)), "it said the libraries did not come");
  console.log(`markdown-in-browser: ${engine}, ${name}: KaTeX(${seen.katexInline}+${seen.katexBlock}), Shiki(${seen.shikiBlocks}), ${seen.draws} draws for ${tokens} tokens`);
}

await site.close();
if (failures.length) {
  console.log(`FAILED\n${failures.map((failure) => `- ${failure}`).join("\n")}`);
  await leave(1);
}
console.log(`markdown-in-browser: ok (${engine})`);
await leave(0);
