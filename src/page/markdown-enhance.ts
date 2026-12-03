// src/page/markdown-enhance.ts (T799.2): Lazy on-demand math (KaTeX) and syntax highlighting (Shiki).
// Neither library is loaded unless the rendered chat output actually contains math or fenced code.

const BLOCK_MATH_RE = /\$\$([\s\S]+?)\$\$/;
const INLINE_MATH_RE = /(^|[^\\$])\$([^\n$]+?)\$(?!\$)/;
const FENCED_CODE_RE = /```[a-zA-Z0-9_+-]*\n[\s\S]+?```/;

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
  const { createHighlighterCore } = await import("shiki/core");
  const { createJavaScriptRegexEngine } = await import("shiki/engine/javascript");
  const highlighter = await createHighlighterCore({
    themes: [],
    langs: [],
    engine: createJavaScriptRegexEngine(),
  });
  try {
    return highlighter.codeToHtml(code, { lang: lang || "text", theme: "none" });
  } finally {
    highlighter.dispose();
  }
}

export async function enhanceRenderedMarkdown(container: ParentNode, rawText: string): Promise<void> {
  if (hasMath(rawText)) {
    const katex = await import("katex");
    for (const el of container.querySelectorAll("p, li, td")) {
      const text = el.textContent ?? "";
      if (!hasMath(text)) continue;
      const block = BLOCK_MATH_RE.exec(text);
      if (block) {
        const rendered = katex.default.renderToString(block[1].trim(), { displayMode: true, throwOnError: false });
        const span = document.createElement("span");
        span.className = "katex-block";
        span.innerHTML = rendered;
        el.replaceChildren(span);
      }
    }
  }
  if (hasFencedCode(rawText)) {
    for (const codeEl of container.querySelectorAll("pre:not(.shiki) > code")) {
      const cls = codeEl.className;
      const lang = /language-([a-zA-Z0-9_+-]+)/.exec(cls)?.[1] ?? "text";
      const text = codeEl.textContent ?? "";
      if (!text) continue;
      const html = await highlightCodeToHtml(text, lang);
      const wrap = document.createElement("div");
      wrap.className = "shiki-block";
      wrap.innerHTML = html;
      codeEl.parentElement?.replaceWith(wrap);
    }
  }
}
