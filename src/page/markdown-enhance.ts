// src/page/markdown-enhance.ts (T799.2, T810.1, T1475, T3163.2.1): Lazy on-demand math (KaTeX + CSS),
// syntax highlighting (Shiki), and safe SVG/Mermaid diagram preview with DOMPurify isolation.
// Neither library nor any language grammar is loaded unless the rendered chat output actually contains math or fenced code.
import type { ShikiThemeName } from "./shiki-langs.ts";
import type { DiagramPurifier, EnhanceMarkdownOptions, MermaidDiagramSummary, ShikiBundle } from "./markdown/enhance-types.ts";

export type { DiagramPurifier, EnhanceMarkdownOptions, MermaidDiagramSummary } from "./markdown/enhance-types.ts";

const ENHANCE_BLOCK_MATH_RE = /\$\$([\s\S]+?)\$\$/;
const ENHANCE_INLINE_MATH_RE = /(^|[^\\$])\$([^\n$]+?)\$(?!\$)/;
const COMBINED_MATH_RE = /\$\$([\s\S]+?)\$\$|(?<![\\$])\$([^\n$]+?)\$(?!\$)/g;
const ENHANCE_FENCED_CODE_RE = /```[a-zA-Z0-9_+-]*\n[\s\S]+?```/;

/** T1464/T1475: Safe KaTeX, Shiki, and SVG/Mermaid diagram bounds. */
export const MAX_ENHANCE_EXPR_CHARS = 4096;
export const MAX_HIGHLIGHT_CODE_CHARS = 100_000;
export const MAX_DIAGRAM_PREVIEW_CHARS = 65_536;
export const MAX_MERMAID_PREVIEW_LINES = 12;
const MAX_MERMAID_LINE_CHARS = 200;

const KATEX_SAFE_OPTIONS = { throwOnError: false, trust: false, strict: "ignore" as const, maxExpand: 200, maxSize: 50 };

const LANG_ALIASES: Record<string, string> = {
  js: "javascript", mjs: "javascript", cjs: "javascript", ts: "typescript", mts: "typescript",
  py: "python", sh: "bash", shell: "bash", zsh: "bash", rs: "rust", yml: "yaml", md: "markdown",
};

const SAFE_SVG_TAGS = [
  "svg", "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "tspan", "defs",
  "linearGradient", "radialGradient", "stop", "marker", "clipPath", "mask", "pattern", "title", "desc", "symbol",
] as const;
const SAFE_SVG_ATTRS = [
  "xmlns", "viewBox", "width", "height", "preserveAspectRatio", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy",
  "r", "rx", "ry", "d", "points", "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width",
  "stroke-linecap", "stroke-linejoin", "stroke-dasharray", "stroke-dashoffset", "stroke-opacity", "opacity",
  "transform", "text-anchor", "dominant-baseline", "font-size", "font-weight", "font-family", "dx", "dy",
  "offset", "stop-color", "stop-opacity", "id", "class", "role", "aria-label", "marker-end", "marker-start",
  "markerWidth", "markerHeight", "refX", "refY", "orient", "clip-path", "mask", "gradientUnits",
  "gradientTransform", "spreadMethod", "fx", "fy",
] as const;
const SAFE_SVG_TAG_MAP: Readonly<Record<string, string>> = Object.fromEntries(SAFE_SVG_TAGS.map((t) => [t.toLowerCase(), t]));
const SAFE_SVG_ATTR_MAP: Readonly<Record<string, string>> = Object.fromEntries(SAFE_SVG_ATTRS.map((a) => [a.toLowerCase(), a]));

const FORBIDDEN_SVG_BLOCKS = [
  "script", "foreignobject", "iframe", "object", "embed", "style", "template", "noscript", "audio", "video", "form",
] as const;
const FORBIDDEN_SVG_BLOCK_RES = FORBIDDEN_SVG_BLOCKS.map((tag) => new RegExp(`<${tag}\\b[^>]*>[\\s\\S]*?<\\/${tag}\\s*>`, "gi"));
const FORBIDDEN_SVG_VOID_RES = FORBIDDEN_SVG_BLOCKS.map((tag) => new RegExp(`<${tag}\\b[^>]*\\/?>`, "gi"));

const BASE_FORBID_TAGS = ["script", "style", "iframe", "object", "embed", "form", "input"];
const BASE_FORBID_ATTR = ["onerror", "onload", "onclick", "onmouseover", "onfocus", "onblur"];

/** T1475: Strict DOMPurify allowlist/denylist policy dedicated to isolated SVG previews. */
export const SVG_PREVIEW_PURIFY_CONFIG = {
  USE_PROFILES: { svg: true, svgFilters: false, html: false, mathMl: false },
  ALLOWED_TAGS: Object.values(SAFE_SVG_TAG_MAP),
  ALLOWED_ATTR: Object.values(SAFE_SVG_ATTR_MAP),
  FORBID_TAGS: [
    "script", "foreignObject", "iframe", "object", "embed", "style", "link", "meta", "base",
    "form", "input", "textarea", "button", "select", "template", "noscript", "audio", "video",
    "source", "a", "use", "image", "animate", "set", "animateMotion", "animateTransform",
  ],
  FORBID_ATTR: [
    "onerror", "onload", "onclick", "onfocus", "onmouseover", "onanimationstart", "ontoggle",
    "style", "href", "src", "srcdoc", "formaction", "xlink:href",
  ],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
};

const MERMAID_DIAGRAM_TYPES: ReadonlyArray<readonly [RegExp, string]> = [
  [/^flowchart\b/i, "flowchart"], [/^graph\b/i, "graph"], [/^sequencediagram\b/i, "sequenceDiagram"],
  [/^classdiagram(?:-v\d+)?\b/i, "classDiagram"], [/^statediagram(?:-v\d+)?\b/i, "stateDiagram"],
  [/^erdiagram\b/i, "erDiagram"], [/^gantt\b/i, "gantt"], [/^pie\b/i, "pie"], [/^mindmap\b/i, "mindmap"],
];

let katexCssPromise: Promise<unknown> | undefined;
let katexLoaded = false;
export const isKatexLoaded = (): boolean => katexLoaded;
let shikiPromise: Promise<ShikiBundle> | undefined;
let purifyPromise: Promise<DiagramPurifier | undefined> | undefined;
const loadedLangs = new Set<string>();
const pendingLangs = new Map<string, Promise<void>>();
const loadedThemes = new Set<ShikiThemeName>();
const pendingThemes = new Map<ShikiThemeName, Promise<void>>();
export const getLoadedShikiLanguages = (): ReadonlySet<string> => loadedLangs;

function ensureKatexCss(): Promise<unknown> {
  return typeof document === "undefined"
    ? Promise.resolve()
    : (katexCssPromise ??= import("katex/dist/katex.min.css").catch((error) => { katexCssPromise = undefined; throw error; }));
}

function getDomPurify(): Promise<DiagramPurifier | undefined> {
  if (typeof window === "undefined") return Promise.resolve(undefined);
  purifyPromise ??= import("dompurify")
    .then((mod) => (typeof mod.default?.sanitize === "function" ? mod.default : undefined))
    .catch((error) => {
      purifyPromise = undefined;
      console.warn(`dompurify chunk unavailable (${String(error)}): skipping SVG preview`);
      return undefined;
    });
  return purifyPromise;
}

const preferredTheme = (): "github-dark" | "github-light" =>
  typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "github-dark" : "github-light";

async function getShiki(): Promise<ShikiBundle> {
  if (!shikiPromise) {
    shikiPromise = (async () => {
      const [{ createHighlighterCore }, { createJavaScriptRegexEngine }, { SHIKI_THEME_LOADERS, SHIKI_LANG_LOADERS }] = await Promise.all([
        import("shiki/core"),
        import("shiki/engine/javascript"),
        import("./shiki-langs.ts"),
      ]);
      const highlighter = await createHighlighterCore({ themes: [], langs: [], engine: createJavaScriptRegexEngine() });
      return { highlighter, loaders: SHIKI_LANG_LOADERS, themeLoaders: SHIKI_THEME_LOADERS };
    })().catch((error) => { shikiPromise = undefined; throw error; });
  }
  return shikiPromise;
}

const canonicalLang = (lang: string): string => { const n = lang.trim().toLowerCase(); return LANG_ALIASES[n] ?? n; };

async function loadOnce<K>(key: K, loaded: Set<K>, pending: Map<K, Promise<void>>, loader: () => Promise<void>): Promise<void> {
  if (loaded.has(key)) return;
  let task = pending.get(key);
  if (!task) {
    task = loader().then(() => { loaded.add(key); }).finally(() => { pending.delete(key); });
    pending.set(key, task);
  }
  await task;
}

async function ensureTheme(bundle: ShikiBundle, theme: ShikiThemeName): Promise<ShikiThemeName> {
  await loadOnce(theme, loadedThemes, pendingThemes, async () => {
    await bundle.highlighter.loadTheme((await bundle.themeLoaders[theme]()).default);
  });
  return theme;
}

async function ensureLanguage(bundle: ShikiBundle, lang: string): Promise<string> {
  const canonical = canonicalLang(lang);
  if (!canonical || !(canonical in bundle.loaders)) return "text";
  await loadOnce(canonical, loadedLangs, pendingLangs, async () => {
    await bundle.highlighter.loadLanguage((await bundle.loaders[canonical]()).default);
  });
  return canonical;
}

export const hasMath = (text: string): boolean => ENHANCE_BLOCK_MATH_RE.test(text) || ENHANCE_INLINE_MATH_RE.test(text);
export const hasFencedCode = (text: string): boolean => ENHANCE_FENCED_CODE_RE.test(text);

const fromCodePointSafe = (n: number): string => (Number.isFinite(n) && n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : "");

function decodeBasicEntities(value: string): string {
  return value
    .replace(/&#x([0-9a-f]+);?/gi, (_, hex: string) => fromCodePointSafe(Number.parseInt(hex, 16)))
    .replace(/&#(\d+);?/g, (_, dec: string) => fromCodePointSafe(Number.parseInt(dec, 10)))
    .replace(/&colon;/gi, ":")
    .replace(/&tab;/gi, "\t")
    .replace(/&newline;/gi, "\n");
}

function isSafeSvgAttrValue(attrLower: string, value: string): boolean {
  const decoded = decodeBasicEntities(value);
  const compact = decoded.replace(/[\u0000-\u0020]+/g, "").toLowerCase();
  if (compact.includes("javascript:") || compact.includes("vbscript:") || compact.includes("data:") || compact.includes("expression(")) {
    return false;
  }
  if (attrLower === "xmlns") return value.trim() === "http://www.w3.org/2000/svg";
  for (const match of decoded.matchAll(/url\s*\(([^)]*)\)/gi)) {
    if (!(match[1] ?? "").trim().replace(/^["']|["']$/g, "").startsWith("#")) return false;
  }
  return true;
}

function sanitizeSvgAttributes(rawAttrs: string): string {
  if (!rawAttrs.trim()) return "";
  const attrRe = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  const parts: string[] = [];
  for (const match of rawAttrs.matchAll(attrRe)) {
    const lower = match[1]?.toLowerCase();
    if (!lower || lower.startsWith("on")) continue;
    const canonical = SAFE_SVG_ATTR_MAP[lower];
    const rawValue = match[2] ?? match[3] ?? match[4] ?? "";
    if (!canonical || !isSafeSvgAttrValue(lower, rawValue)) continue;
    parts.push(`${canonical}="${rawValue.replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}"`);
  }
  return parts.length > 0 ? ` ${parts.join(" ")}` : "";
}

/** T1475: Validate and sanitize raw `<svg>` markup with a strict element/attribute allowlist. */
export function extractSafeSvgPreview(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > MAX_DIAGRAM_PREVIEW_CHARS) return null;
  const openMatch = /<svg\b[^>]*>/i.exec(trimmed);
  const closeIndex = trimmed.toLowerCase().lastIndexOf("</svg>");
  if (!openMatch || closeIndex === -1 || closeIndex < openMatch.index) return null;

  let candidate = trimmed
    .slice(openMatch.index, closeIndex + "</svg>".length)
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<!\[CDATA\[[\s\S]*?\]\]>/gi, "")
    .replace(/<\?[\s\S]*?\?>/g, "")
    .replace(/<!DOCTYPE[\s\S]*?>/gi, "");

  let prev = "";
  while (candidate !== prev) {
    prev = candidate;
    for (const re of FORBIDDEN_SVG_BLOCK_RES) candidate = candidate.replace(re, "");
    for (const re of FORBIDDEN_SVG_VOID_RES) candidate = candidate.replace(re, "");
  }

  const sanitized = candidate.replace(
    /<(\/?)([a-zA-Z][a-zA-Z0-9:-]*)(\s[^>]*?)?(\s*\/?)>/g,
    (_full: string, closingSlash: string, rawTag: string, rawAttrs: string | undefined, selfClose: string) => {
      const canonicalTag = SAFE_SVG_TAG_MAP[rawTag.toLowerCase()];
      if (!canonicalTag) return "";
      if (closingSlash) return `</${canonicalTag}>`;
      const safeAttrs = sanitizeSvgAttributes(rawAttrs ?? "");
      return `<${canonicalTag}${safeAttrs}${selfClose.includes("/") ? " /" : ""}>`;
    },
  ).trim();

  if (!/^<svg(?:\s|>)/i.test(sanitized) || !/<\/svg>$/i.test(sanitized)) return null;
  if (/<\/?(?:script|foreignobject|iframe|object|embed|style)\b/i.test(sanitized)) return null;
  if (/\bon[a-z]+\s*=/i.test(sanitized) || /(?:javascript|vbscript|data):/i.test(sanitized)) return null;
  return sanitized;
}

/** T1475: Safely parse a Mermaid source block into its diagram type, line count, and bounded preview lines. */
export function summarizeMermaidDiagram(source: string): MermaidDiagramSummary {
  const bounded = source.length > MAX_DIAGRAM_PREVIEW_CHARS ? source.slice(0, MAX_DIAGRAM_PREVIEW_CHARS) : source;
  const nonEmptyLines = bounded.split(/\r?\n/).map((line) => line.trim()).filter((line) => line.length > 0);
  let diagramType = "diagram";
  for (const line of nonEmptyLines) {
    if (line.startsWith("%%")) continue;
    for (const [pattern, name] of MERMAID_DIAGRAM_TYPES) {
      if (pattern.test(line)) { diagramType = name; break; }
    }
    break;
  }
  const previewLines = nonEmptyLines
    .slice(0, MAX_MERMAID_PREVIEW_LINES)
    .map((line) => (line.length > MAX_MERMAID_LINE_CHARS ? `${line.slice(0, MAX_MERMAID_LINE_CHARS)}…` : line));
  return { diagramType, lineCount: nonEmptyLines.length, previewLines };
}

function attachCopySourceButton(source: string, signal?: AbortSignal): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "diagram-copy-btn";
  button.textContent = "Copy source";
  button.setAttribute("aria-label", "Copy source");

  let resetTimer: ReturnType<typeof setTimeout> | undefined;
  if (signal) {
    signal.addEventListener("abort", () => {
      if (resetTimer !== undefined) { clearTimeout(resetTimer); resetTimer = undefined; }
    }, { once: true });
  }

  button.addEventListener("click", () => {
    const clipboard = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
    if (!clipboard || typeof clipboard.writeText !== "function") return;
    void clipboard
      .writeText(source)
      .then(() => {
        button.textContent = "Copied";
        button.dataset.copied = "1";
        if (resetTimer !== undefined) clearTimeout(resetTimer);
        resetTimer = setTimeout(() => {
          button.textContent = "Copy source";
          delete button.dataset.copied;
          resetTimer = undefined;
        }, 1500);
      })
      .catch(() => {
        // Clipboard write rejected (permissions or insecure context); keep UI stable.
      });
  }, signal ? { signal } : undefined);
  return button;
}

function buildDiagramRegionShell(
  className: string, ariaLabel: string, titleText: string, source: string, bodyEl: HTMLElement, signal?: AbortSignal,
): HTMLDivElement {
  const region = document.createElement("div");
  region.className = `diagram-preview ${className}`;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", ariaLabel);
  const header = document.createElement("div");
  header.className = "diagram-preview-header";
  const title = document.createElement("span");
  title.className = "diagram-preview-title";
  title.textContent = titleText;
  header.append(title, attachCopySourceButton(source, signal));
  region.append(header, bodyEl);
  return region;
}

async function createDiagramPreviewRegion(kind: "svg" | "mermaid", source: string, options?: EnhanceMarkdownOptions): Promise<HTMLDivElement | null> {
  if (typeof document === "undefined") return null;
  if (kind === "svg") {
    const safeSvg = extractSafeSvgPreview(source);
    if (!safeSvg) return null;
    const purify = options?.purify ?? (await getDomPurify());
    if (!purify || typeof purify.sanitize !== "function") return null;
    const sanitizedFragment = purify.sanitize(safeSvg, { ...SVG_PREVIEW_PURIFY_CONFIG, RETURN_DOM_FRAGMENT: true });
    if (!sanitizedFragment || sanitizedFragment.childNodes.length === 0) return null;
    const body = document.createElement("div");
    body.className = "diagram-preview-body diagram-preview-svg";
    body.append(sanitizedFragment);
    return buildDiagramRegionShell("diagram-preview-svg-region", "SVG diagram preview", "SVG Preview", source, body, options?.signal);
  }

  const summary = summarizeMermaidDiagram(source);
  const body = document.createElement("pre");
  body.className = "diagram-preview-body diagram-preview-mermaid";
  const code = document.createElement("code");
  code.textContent = summary.previewLines.join("\n");
  body.append(code);
  const region = buildDiagramRegionShell(
    "diagram-preview-mermaid-region",
    `Mermaid ${summary.diagramType} preview`,
    `Mermaid · ${summary.diagramType} (${summary.lineCount} ${summary.lineCount === 1 ? "line" : "lines"})`,
    source, body, options?.signal,
  );
  region.dataset.diagramType = summary.diagramType;
  region.dataset.lineCount = String(summary.lineCount);
  return region;
}

export async function renderMathToHtml(expr: string, displayMode: boolean): Promise<string> {
  const [katex] = await Promise.all([import("katex"), ensureKatexCss()]);
  katexLoaded = true;
  const bounded = expr.length > MAX_ENHANCE_EXPR_CHARS ? expr.slice(0, MAX_ENHANCE_EXPR_CHARS) : expr;
  return katex.default.renderToString(bounded, { ...KATEX_SAFE_OPTIONS, displayMode });
}

export async function highlightCodeToHtml(code: string, lang: string): Promise<string> {
  const bundle = await getShiki();
  const [safeLang, theme] = await Promise.all([ensureLanguage(bundle, lang), ensureTheme(bundle, preferredTheme())]);
  const bounded = code.length > MAX_HIGHLIGHT_CODE_CHARS ? code.slice(0, MAX_HIGHLIGHT_CODE_CHARS) : code;
  return bundle.highlighter.codeToHtml(bounded, { lang: safeLang, theme });
}

export async function enhanceRenderedMarkdown(container: ParentNode, rawText: string, options?: EnhanceMarkdownOptions): Promise<void> {
  if (hasMath(rawText)) {
    const loaded = await Promise.all([import("katex"), ensureKatexCss()])
      .then(([mod]) => { katexLoaded = true; return mod; })
      .catch((error) => { console.warn(`katex chunk unavailable (${String(error)}): keeping raw math text`); return undefined; });
    const katexPurify = loaded ? (options?.purify ?? (await getDomPurify())) : undefined;
    if (loaded) for (const el of container.querySelectorAll("p, li, td, th, blockquote")) {
      if (!hasMath(el.textContent ?? "")) continue;
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      const nodes: Text[] = [];
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (node instanceof Text && !node.parentElement?.closest("code, pre, .katex, .katex-block, .katex-inline")) nodes.push(node);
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
          const katexHtml = loaded.default.renderToString(bounded, { ...KATEX_SAFE_OPTIONS, displayMode: isBlock });
          if (katexPurify) {
            span.replaceChildren(katexPurify.sanitize(katexHtml, {
              USE_PROFILES: { html: true, mathMl: true, svg: true, svgFilters: false },
              FORBID_TAGS: [...BASE_FORBID_TAGS, "foreignObject"],
              FORBID_ATTR: BASE_FORBID_ATTR,
              RETURN_DOM_FRAGMENT: true,
            }));
          } else {
            span.textContent = bounded;
          }
          fragment.append(span);
          lastIndex = match.index + match[0].length;
          match = COMBINED_MATH_RE.exec(value);
        }
        if (lastIndex < value.length) fragment.append(document.createTextNode(value.slice(lastIndex)));
        textNode.replaceWith(fragment);
      }
    }
  }
  const hasDiagramBlock = container.querySelector(
    "pre:not(.shiki):not([data-shiki-pending]) > code.language-svg, pre:not(.shiki):not([data-shiki-pending]) > code.language-mermaid",
  ) !== null;
  if (hasFencedCode(rawText) || hasDiagramBlock) {
    for (const codeEl of container.querySelectorAll("pre:not(.shiki):not([data-shiki-pending]) > code")) {
      const pre = codeEl.parentElement;
      if (!pre) continue;
      const lang = /language-([a-zA-Z0-9_+-]+)/.exec(codeEl.className)?.[1] ?? "text";
      const normalizedLang = lang.toLowerCase();
      const text = codeEl.textContent ?? "";
      if (!text) continue;
      pre.dataset.shikiPending = "1";
      try {
        const [html, preview, shikiPurify] = await Promise.all([
          highlightCodeToHtml(text, lang),
          normalizedLang === "svg" || normalizedLang === "mermaid"
            ? createDiagramPreviewRegion(normalizedLang, text, options)
            : Promise.resolve(null),
          options?.purify ? Promise.resolve(options.purify) : getDomPurify(),
        ]);
        if (!pre.isConnected) continue;
        const wrap = document.createElement("div");
        wrap.className = "shiki-block";
        if (shikiPurify) {
          wrap.replaceChildren(shikiPurify.sanitize(html, {
            USE_PROFILES: { html: true, svg: false, svgFilters: false, mathMl: false },
            FORBID_TAGS: BASE_FORBID_TAGS,
            FORBID_ATTR: BASE_FORBID_ATTR,
            RETURN_DOM_FRAGMENT: true,
          }));
        } else {
          const fallbackPre = document.createElement("pre"), fallbackCode = document.createElement("code");
          fallbackCode.textContent = text;
          fallbackPre.appendChild(fallbackCode);
          wrap.replaceChildren(fallbackPre);
        }
        if (preview) wrap.prepend(preview);
        pre.replaceWith(wrap);
      } finally {
        delete pre.dataset.shikiPending;
      }
    }
  }
}
