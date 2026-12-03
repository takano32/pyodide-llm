// src/page/markdown-enhance.ts (T799.2): Lazy on-demand math (KaTeX) and syntax highlighting (Shiki).
// Neither library is loaded unless the rendered chat output actually contains math or fenced code.
import type { HighlighterCore } from "shiki/core";

const BLOCK_MATH_RE = /\$\$([\s\S]+?)\$\$/;
const INLINE_MATH_RE = /(^|[^\\$])\$([^\n$]+?)\$(?!\$)/;
const COMBINED_MATH_RE = /\$\$([\s\S]+?)\$\$|(?<![\\$])\$([^\n$]+?)\$(?!\$)/g;
const FENCED_CODE_RE = /```[a-zA-Z0-9_+-]*\n[\s\S]+?```/;

let highlighterPromise: Promise<HighlighterCore> | undefined;

async function getHighlighter(): Promise<HighlighterCore> {
  if (!highlighterPromise) {
    highlighterPromise = (async () => {
      const [{ createHighlighterCore }, { createJavaScriptRegexEngine }] = await Promise.all([
        import("shiki/core"),
        import("shiki/engine/javascript"),
      ]);
      return createHighlighterCore({
        themes: [],
        langs: [],
        engine: createJavaScriptRegexEngine(),
      });
    })().catch((error) => {
      highlighterPromise = undefined;
      throw error;
    });
  }
  return highlighterPromise;
}

export function hasMath(text: string): boolean {
  return BLOCK_MATH_RE.test(text) || INLINE_MATH_RE.test(text);
}

export function hasFencedCode(text: string): boolean {
  return FENCED_CODE_RE.test(text);
}

export async function renderMathToHtml(expr: string, displayMode: boolean): Promise<string> {
  const katex = await import("katex");
  return katex.default.renderToString(expr, { displayMode, throwOnError: false });
}

export async function highlightCodeToHtml(code: string, lang: string): Promise<string> {
  const highlighter = await getHighlighter();
  const normalized = lang.trim().toLowerCase();
  const safeLang = normalized && highlighter.getLoadedLanguages().includes(normalized) ? normalized : "text";
  return highlighter.codeToHtml(code, { lang: safeLang, theme: "none" });
}

export async function enhanceRenderedMarkdown(container: ParentNode, rawText: string): Promise<void> {
  if (hasMath(rawText)) {
    const katex = await import("katex");
    for (const el of container.querySelectorAll("p, li, td")) {
      const text = el.textContent ?? "";
      if (!hasMath(text)) continue;
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      const nodes: Text[] = [];
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (!(node instanceof Text)) continue;
        if (node.parentElement?.closest("code, pre, .katex, .katex-block, .katex-inline")) continue;
        nodes.push(node);
      }
      for (const textNode of nodes) {
        const value = textNode.data;
        COMBINED_MATH_RE.lastIndex = 0;
        let match = COMBINED_MATH_RE.exec(value);
        if (!match) continue;
        const fragment = document.createDocumentFragment();
        let lastIndex = 0;
        while (match) {
          if (match.index > lastIndex) fragment.append(document.createTextNode(value.slice(lastIndex, match.index)));
          const isBlock = match[1] !== undefined;
          const expr = (match[1] ?? match[2] ?? "").trim();
          const span = document.createElement("span");
          span.className = isBlock ? "katex-block" : "katex-inline";
          span.innerHTML = katex.default.renderToString(expr, { displayMode: isBlock, throwOnError: false });
          fragment.append(span);
          lastIndex = match.index + match[0].length;
          match = COMBINED_MATH_RE.exec(value);
        }
        if (lastIndex < value.length) fragment.append(document.createTextNode(value.slice(lastIndex)));
        textNode.replaceWith(fragment);
      }
    }
  }
  if (hasFencedCode(rawText)) {
    for (const codeEl of container.querySelectorAll("pre:not(.shiki):not([data-shiki-pending]) > code")) {
      const pre = codeEl.parentElement;
      if (!pre) continue;
      const cls = codeEl.className;
      const lang = /language-([a-zA-Z0-9_+-]+)/.exec(cls)?.[1] ?? "text";
      const text = codeEl.textContent ?? "";
      if (!text) continue;
      pre.dataset.shikiPending = "1";
      try {
        const html = await highlightCodeToHtml(text, lang);
        if (!pre.isConnected) continue;
        const wrap = document.createElement("div");
        wrap.className = "shiki-block";
        wrap.innerHTML = html;
        pre.replaceWith(wrap);
      } finally {
        delete pre.dataset.shikiPending;
      }
    }
  }
}
