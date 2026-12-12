// src/page/markdown-enhance.ts (T799.2, T810.1): Lazy on-demand math (KaTeX + CSS) and syntax highlighting (Shiki).
// Neither library nor any language grammar is loaded unless the rendered chat output actually contains math or fenced code.
import type { HighlighterCore } from "shiki/core";
import type { ShikiLangLoader, ShikiThemeLoader, ShikiThemeName } from "./shiki-langs.ts";

const ENHANCE_BLOCK_MATH_RE = /\$\$([\s\S]+?)\$\$/;
const ENHANCE_INLINE_MATH_RE = /(^|[^\\$])\$([^\n$]+?)\$(?!\$)/;
const COMBINED_MATH_RE = /\$\$([\s\S]+?)\$\$|(?<![\\$])\$([^\n$]+?)\$(?!\$)/g;
const ENHANCE_FENCED_CODE_RE = /```[a-zA-Z0-9_+-]*\n[\s\S]+?```/;

/** T1464: Safe KaTeX rendering bounds and DoS input limits. */
export const MAX_ENHANCE_EXPR_CHARS = 4096;
export const MAX_HIGHLIGHT_CODE_CHARS = 100_000;
const KATEX_SAFE_OPTIONS = {
  throwOnError: false,
  trust: false,
  strict: "ignore" as const,
  maxExpand: 200,
  maxSize: 50,
};

const LANG_ALIASES: Record<string, string> = {
  js: "javascript",
  mjs: "javascript",
  cjs: "javascript",
  ts: "typescript",
  mts: "typescript",
  py: "python",
  sh: "bash",
  shell: "bash",
  zsh: "bash",
  rs: "rust",
  yml: "yaml",
  md: "markdown",
};

type ShikiBundle = {
  highlighter: HighlighterCore;
  loaders: Record<string, ShikiLangLoader>;
  themeLoaders: Record<ShikiThemeName, ShikiThemeLoader>;
};

let katexCssPromise: Promise<unknown> | undefined;
let katexLoaded = false;
export const isKatexLoaded = (): boolean => katexLoaded;
let shikiPromise: Promise<ShikiBundle> | undefined;
const loadedLangs = new Set<string>();
const pendingLangs = new Map<string, Promise<void>>();
const loadedThemes = new Set<ShikiThemeName>();
const pendingThemes = new Map<ShikiThemeName, Promise<void>>();
export const getLoadedShikiLanguages = (): ReadonlySet<string> => loadedLangs;

function ensureKatexCss(): Promise<unknown> {
  if (typeof document === "undefined") return Promise.resolve();
  if (!katexCssPromise) {
    katexCssPromise = import("katex/dist/katex.min.css").catch((error) => {
      katexCssPromise = undefined;
      throw error;
    });
  }
  return katexCssPromise;
}

function preferredTheme(): "github-dark" | "github-light" {
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "github-dark" : "github-light";
  }
  return "github-light";
}

async function getShiki(): Promise<ShikiBundle> {
  if (!shikiPromise) {
    shikiPromise = (async () => {
      const [{ createHighlighterCore }, { createJavaScriptRegexEngine }, { SHIKI_THEME_LOADERS, SHIKI_LANG_LOADERS }] = await Promise.all([
        import("shiki/core"),
        import("shiki/engine/javascript"),
        import("./shiki-langs.ts"),
      ]);
      const highlighter = await createHighlighterCore({
        themes: [],
        langs: [],
        engine: createJavaScriptRegexEngine(),
      });
      return { highlighter, loaders: SHIKI_LANG_LOADERS, themeLoaders: SHIKI_THEME_LOADERS };
    })().catch((error) => {
      shikiPromise = undefined;
      throw error;
    });
  }
  return shikiPromise;
}

function canonicalLang(lang: string): string {
  const normalized = lang.trim().toLowerCase();
  return LANG_ALIASES[normalized] ?? normalized;
}

async function ensureTheme(bundle: ShikiBundle, theme: ShikiThemeName): Promise<ShikiThemeName> {
  if (loadedThemes.has(theme)) return theme;
  let pending = pendingThemes.get(theme);
  if (!pending) {
    pending = (async () => {
      const mod = await bundle.themeLoaders[theme]();
      await bundle.highlighter.loadTheme(mod.default);
      loadedThemes.add(theme);
    })().finally(() => {
      pendingThemes.delete(theme);
    });
    pendingThemes.set(theme, pending);
  }
  await pending;
  return theme;
}

async function ensureLanguage(bundle: ShikiBundle, lang: string): Promise<string> {
  const canonical = canonicalLang(lang);
  if (!canonical || !(canonical in bundle.loaders)) return "text";
  if (loadedLangs.has(canonical)) return canonical;
  let pending = pendingLangs.get(canonical);
  if (!pending) {
    pending = (async () => {
      const mod = await bundle.loaders[canonical]();
      await bundle.highlighter.loadLanguage(mod.default);
      loadedLangs.add(canonical);
    })().finally(() => {
      pendingLangs.delete(canonical);
    });
    pendingLangs.set(canonical, pending);
  }
  await pending;
  return canonical;
}

export function hasMath(text: string): boolean {
  return ENHANCE_BLOCK_MATH_RE.test(text) || ENHANCE_INLINE_MATH_RE.test(text);
}

export function hasFencedCode(text: string): boolean {
  return ENHANCE_FENCED_CODE_RE.test(text);
}

export async function renderMathToHtml(expr: string, displayMode: boolean): Promise<string> {
  const [katex] = await Promise.all([import("katex"), ensureKatexCss()]);
  katexLoaded = true;
  const bounded = expr.length > MAX_ENHANCE_EXPR_CHARS ? expr.slice(0, MAX_ENHANCE_EXPR_CHARS) : expr;
  return katex.default.renderToString(bounded, { ...KATEX_SAFE_OPTIONS, displayMode });
}

export async function highlightCodeToHtml(code: string, lang: string): Promise<string> {
  const bundle = await getShiki();
  const [safeLang, theme] = await Promise.all([
    ensureLanguage(bundle, lang),
    ensureTheme(bundle, preferredTheme()),
  ]);
  const bounded = code.length > MAX_HIGHLIGHT_CODE_CHARS ? code.slice(0, MAX_HIGHLIGHT_CODE_CHARS) : code;
  return bundle.highlighter.codeToHtml(bounded, { lang: safeLang, theme });
}

export async function enhanceRenderedMarkdown(container: ParentNode, rawText: string): Promise<void> {
  if (hasMath(rawText)) {
    const loaded = await Promise.all([import("katex"), ensureKatexCss()])
      .then(([mod]) => {
        katexLoaded = true;
        return mod;
      })
      .catch((error) => {
        console.warn(`katex chunk unavailable (${String(error)}): keeping raw math text`);
        return undefined;
      });
    if (loaded) for (const el of container.querySelectorAll("p, li, td, th, blockquote")) {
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
          const bounded = expr.length > MAX_ENHANCE_EXPR_CHARS ? expr.slice(0, MAX_ENHANCE_EXPR_CHARS) : expr;
          span.innerHTML = loaded.default.renderToString(bounded, { ...KATEX_SAFE_OPTIONS, displayMode: isBlock });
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
