// src/page/markdown-enhance.ts (T799.2, T810.1, T1475): Lazy on-demand math (KaTeX + CSS),
// syntax highlighting (Shiki), and safe SVG/Mermaid diagram preview with DOMPurify isolation.
// Neither library nor any language grammar is loaded unless the rendered chat output actually contains math or fenced code.
import type DOMPurify from "dompurify";
import type { HighlighterCore } from "shiki/core";
import type { ShikiLangLoader, ShikiThemeLoader, ShikiThemeName } from "./shiki-langs.ts";

const ENHANCE_BLOCK_MATH_RE = /\$\$([\s\S]+?)\$\$/;
const ENHANCE_INLINE_MATH_RE = /(^|[^\\$])\$([^\n$]+?)\$(?!\$)/;
const COMBINED_MATH_RE = /\$\$([\s\S]+?)\$\$|(?<![\\$])\$([^\n$]+?)\$(?!\$)/g;
const ENHANCE_FENCED_CODE_RE = /```[a-zA-Z0-9_+-]*\n[\s\S]+?```/;

/** T1464: Safe KaTeX rendering bounds and DoS input limits. */
export const MAX_ENHANCE_EXPR_CHARS = 4096;
export const MAX_HIGHLIGHT_CODE_CHARS = 100_000;
/** T1475: Safe bounds for SVG and Mermaid diagram previews. */
export const MAX_DIAGRAM_PREVIEW_CHARS = 65_536;
export const MAX_MERMAID_PREVIEW_LINES = 12;
const MAX_MERMAID_LINE_CHARS = 200;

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

const SAFE_SVG_TAG_MAP: Readonly<Record<string, string>> = {
  svg: "svg",
  g: "g",
  path: "path",
  rect: "rect",
  circle: "circle",
  ellipse: "ellipse",
  line: "line",
  polyline: "polyline",
  polygon: "polygon",
  text: "text",
  tspan: "tspan",
  defs: "defs",
  lineargradient: "linearGradient",
  radialgradient: "radialGradient",
  stop: "stop",
  marker: "marker",
  clippath: "clipPath",
  mask: "mask",
  pattern: "pattern",
  title: "title",
  desc: "desc",
  symbol: "symbol",
};

const SAFE_SVG_ATTR_MAP: Readonly<Record<string, string>> = {
  xmlns: "xmlns",
  viewbox: "viewBox",
  width: "width",
  height: "height",
  preserveaspectratio: "preserveAspectRatio",
  x: "x",
  y: "y",
  x1: "x1",
  y1: "y1",
  x2: "x2",
  y2: "y2",
  cx: "cx",
  cy: "cy",
  r: "r",
  rx: "rx",
  ry: "ry",
  d: "d",
  points: "points",
  fill: "fill",
  "fill-opacity": "fill-opacity",
  "fill-rule": "fill-rule",
  stroke: "stroke",
  "stroke-width": "stroke-width",
  "stroke-linecap": "stroke-linecap",
  "stroke-linejoin": "stroke-linejoin",
  "stroke-dasharray": "stroke-dasharray",
  "stroke-dashoffset": "stroke-dashoffset",
  "stroke-opacity": "stroke-opacity",
  opacity: "opacity",
  transform: "transform",
  "text-anchor": "text-anchor",
  "dominant-baseline": "dominant-baseline",
  "font-size": "font-size",
  "font-weight": "font-weight",
  "font-family": "font-family",
  dx: "dx",
  dy: "dy",
  offset: "offset",
  "stop-color": "stop-color",
  "stop-opacity": "stop-opacity",
  id: "id",
  class: "class",
  role: "role",
  "aria-label": "aria-label",
  "marker-end": "marker-end",
  "marker-start": "marker-start",
  markerwidth: "markerWidth",
  markerheight: "markerHeight",
  refx: "refX",
  refy: "refY",
  orient: "orient",
  "clip-path": "clip-path",
  mask: "mask",
  gradientunits: "gradientUnits",
  gradienttransform: "gradientTransform",
  spreadmethod: "spreadMethod",
  fx: "fx",
  fy: "fy",
};

const FORBIDDEN_SVG_BLOCKS = [
  "script",
  "foreignobject",
  "iframe",
  "object",
  "embed",
  "style",
  "template",
  "noscript",
  "audio",
  "video",
  "form",
] as const;

const FORBIDDEN_SVG_BLOCK_RES = FORBIDDEN_SVG_BLOCKS.map(
  (tag) => new RegExp(`<${tag}\\b[^>]*>[\\s\\S]*?<\\/${tag}\\s*>`, "gi"),
);
const FORBIDDEN_SVG_VOID_RES = FORBIDDEN_SVG_BLOCKS.map(
  (tag) => new RegExp(`<${tag}\\b[^>]*\\/?>`, "gi"),
);

/** T1475: Strict DOMPurify allowlist/denylist policy dedicated to isolated SVG previews. */
export const SVG_PREVIEW_PURIFY_CONFIG = {
  USE_PROFILES: { svg: true, svgFilters: false, html: false, mathMl: false },
  ALLOWED_TAGS: Object.values(SAFE_SVG_TAG_MAP),
  ALLOWED_ATTR: Object.values(SAFE_SVG_ATTR_MAP),
  FORBID_TAGS: [
    "script",
    "foreignObject",
    "iframe",
    "object",
    "embed",
    "style",
    "link",
    "meta",
    "base",
    "form",
    "input",
    "textarea",
    "button",
    "select",
    "template",
    "noscript",
    "audio",
    "video",
    "source",
    "a",
    "use",
    "image",
    "animate",
    "set",
    "animateMotion",
    "animateTransform",
  ],
  FORBID_ATTR: [
    "onerror",
    "onload",
    "onclick",
    "onfocus",
    "onmouseover",
    "onanimationstart",
    "ontoggle",
    "style",
    "href",
    "src",
    "srcdoc",
    "formaction",
    "xlink:href",
  ],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
};

const MERMAID_DIAGRAM_TYPES: ReadonlyArray<readonly [RegExp, string]> = [
  [/^flowchart\b/i, "flowchart"],
  [/^graph\b/i, "graph"],
  [/^sequencediagram\b/i, "sequenceDiagram"],
  [/^classdiagram(?:-v\d+)?\b/i, "classDiagram"],
  [/^statediagram(?:-v\d+)?\b/i, "stateDiagram"],
  [/^erdiagram\b/i, "erDiagram"],
  [/^gantt\b/i, "gantt"],
  [/^pie\b/i, "pie"],
  [/^mindmap\b/i, "mindmap"],
];

export type MermaidDiagramSummary = {
  diagramType: string;
  lineCount: number;
  previewLines: string[];
};

export type DiagramPurifier = Pick<typeof DOMPurify, "sanitize">;

export type EnhanceMarkdownOptions = {
  signal?: AbortSignal;
  purify?: DiagramPurifier;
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
let purifyPromise: Promise<DiagramPurifier | undefined> | undefined;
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

function getDomPurify(): Promise<DiagramPurifier | undefined> {
  if (typeof window === "undefined") return Promise.resolve(undefined);
  if (!purifyPromise) {
    purifyPromise = import("dompurify")
      .then((mod) => (typeof mod.default?.sanitize === "function" ? mod.default : undefined))
      .catch((error) => {
        purifyPromise = undefined;
        console.warn(`dompurify chunk unavailable (${String(error)}): skipping SVG preview`);
        return undefined;
      });
  }
  return purifyPromise;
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

function decodeBasicEntities(value: string): string {
  return value
    .replace(/&#x([0-9a-f]+);?/gi, (_, hex: string) => {
      const code = Number.parseInt(hex, 16);
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
    })
    .replace(/&#(\d+);?/g, (_, dec: string) => {
      const code = Number.parseInt(dec, 10);
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
    })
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
  if (attrLower === "xmlns") {
    return value.trim() === "http://www.w3.org/2000/svg";
  }
  const urlMatches = decoded.matchAll(/url\s*\(([^)]*)\)/gi);
  for (const match of urlMatches) {
    const target = (match[1] ?? "").trim().replace(/^["']|["']$/g, "");
    if (!target.startsWith("#")) return false;
  }
  return true;
}

function escapeAttrValue(value: string): string {
  return value.replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function sanitizeSvgAttributes(rawAttrs: string): string {
  if (!rawAttrs.trim()) return "";
  const attrRe = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  const parts: string[] = [];
  for (const match of rawAttrs.matchAll(attrRe)) {
    const rawName = match[1];
    if (!rawName) continue;
    const lower = rawName.toLowerCase();
    if (lower.startsWith("on")) continue;
    const canonical = SAFE_SVG_ATTR_MAP[lower];
    if (!canonical) continue;
    const rawValue = match[2] ?? match[3] ?? match[4] ?? "";
    if (!isSafeSvgAttrValue(lower, rawValue)) continue;
    parts.push(`${canonical}="${escapeAttrValue(rawValue)}"`);
  }
  return parts.length > 0 ? ` ${parts.join(" ")}` : "";
}

/**
 * T1475: Validate and sanitize raw `<svg>` markup without executing HTML/JS.
 * Strips `<script>`, `on*` handlers, `javascript:` URLs, `<foreignObject>`, `<iframe>`, `<object>`, `<embed>`,
 * and enforces a strict SVG element/attribute allowlist. Returns safe `<svg ...>...</svg>` or `null`.
 */
export function extractSafeSvgPreview(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > MAX_DIAGRAM_PREVIEW_CHARS) return null;

  const openMatch = /<svg\b[^>]*>/i.exec(trimmed);
  const closeIndex = trimmed.toLowerCase().lastIndexOf("</svg>");
  if (!openMatch || closeIndex === -1 || closeIndex < openMatch.index) return null;

  let candidate = trimmed.slice(openMatch.index, closeIndex + "</svg>".length);

  // Strip comments, CDATA, processing instructions, and DOCTYPE declarations.
  candidate = candidate
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<!\[CDATA\[[\s\S]*?\]\]>/gi, "")
    .replace(/<\?[\s\S]*?\?>/g, "")
    .replace(/<!DOCTYPE[\s\S]*?>/gi, "");

  // Iteratively strip forbidden container/void tags to defeat nested-tag bypasses.
  let prev = "";
  while (candidate !== prev) {
    prev = candidate;
    for (const re of FORBIDDEN_SVG_BLOCK_RES) {
      candidate = candidate.replace(re, "");
    }
    for (const re of FORBIDDEN_SVG_VOID_RES) {
      candidate = candidate.replace(re, "");
    }
  }

  // Enforce strict SVG tag and attribute allowlist.
  const sanitized = candidate.replace(
    /<(\/?)([a-zA-Z][a-zA-Z0-9:-]*)(\s[^>]*?)?(\s*\/?)>/g,
    (_full: string, closingSlash: string, rawTag: string, rawAttrs: string | undefined, selfClose: string) => {
      const canonicalTag = SAFE_SVG_TAG_MAP[rawTag.toLowerCase()];
      if (!canonicalTag) return "";
      if (closingSlash) return `</${canonicalTag}>`;
      const safeAttrs = sanitizeSvgAttributes(rawAttrs ?? "");
      const slash = selfClose.includes("/") ? " /" : "";
      return `<${canonicalTag}${safeAttrs}${slash}>`;
    },
  ).trim();

  if (!/^<svg(?:\s|>)/i.test(sanitized) || !/<\/svg>$/i.test(sanitized)) return null;
  if (/<\/?(?:script|foreignobject|iframe|object|embed|style)\b/i.test(sanitized)) return null;
  if (/\bon[a-z]+\s*=/i.test(sanitized)) return null;
  if (/(?:javascript|vbscript|data):/i.test(sanitized)) return null;

  return sanitized;
}

/**
 * T1475: Safely parse a Mermaid source block into its diagram type, non-empty line count,
 * and bounded preview lines without executing HTML or JavaScript.
 */
export function summarizeMermaidDiagram(source: string): MermaidDiagramSummary {
  const bounded = source.length > MAX_DIAGRAM_PREVIEW_CHARS ? source.slice(0, MAX_DIAGRAM_PREVIEW_CHARS) : source;
  const nonEmptyLines = bounded
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  let diagramType = "diagram";
  for (const line of nonEmptyLines) {
    if (line.startsWith("%%")) continue;
    for (const [pattern, name] of MERMAID_DIAGRAM_TYPES) {
      if (pattern.test(line)) {
        diagramType = name;
        break;
      }
    }
    break;
  }

  const previewLines = nonEmptyLines
    .slice(0, MAX_MERMAID_PREVIEW_LINES)
    .map((line) => (line.length > MAX_MERMAID_LINE_CHARS ? `${line.slice(0, MAX_MERMAID_LINE_CHARS)}…` : line));

  return {
    diagramType,
    lineCount: nonEmptyLines.length,
    previewLines,
  };
}

function attachCopySourceButton(source: string, signal?: AbortSignal): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "diagram-copy-btn";
  button.textContent = "Copy source";
  button.setAttribute("aria-label", "Copy source");

  let resetTimer: ReturnType<typeof setTimeout> | undefined;
  if (signal) {
    signal.addEventListener(
      "abort",
      () => {
        if (resetTimer !== undefined) {
          clearTimeout(resetTimer);
          resetTimer = undefined;
        }
      },
      { once: true },
    );
  }

  button.addEventListener(
    "click",
    () => {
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
    },
    signal ? { signal } : undefined,
  );

  return button;
}

async function createDiagramPreviewRegion(
  kind: "svg" | "mermaid",
  source: string,
  options?: EnhanceMarkdownOptions,
): Promise<HTMLDivElement | null> {
  if (typeof document === "undefined") return null;

  if (kind === "svg") {
    const safeSvg = extractSafeSvgPreview(source);
    if (!safeSvg) return null;
    const purify = options?.purify ?? (await getDomPurify());
    if (!purify || typeof purify.sanitize !== "function") return null;

    const sanitizedFragment = purify.sanitize(safeSvg, {
      ...SVG_PREVIEW_PURIFY_CONFIG,
      RETURN_DOM_FRAGMENT: true,
    });
    if (!sanitizedFragment || sanitizedFragment.childNodes.length === 0) return null;

    const region = document.createElement("div");
    region.className = "diagram-preview diagram-preview-svg-region";
    region.setAttribute("role", "region");
    region.setAttribute("aria-label", "SVG diagram preview");

    const header = document.createElement("div");
    header.className = "diagram-preview-header";
    const title = document.createElement("span");
    title.className = "diagram-preview-title";
    title.textContent = "SVG Preview";
    header.append(title, attachCopySourceButton(source, options?.signal));

    const body = document.createElement("div");
    body.className = "diagram-preview-body diagram-preview-svg";
    body.append(sanitizedFragment);

    region.append(header, body);
    return region;
  }

  const summary = summarizeMermaidDiagram(source);
  const region = document.createElement("div");
  region.className = "diagram-preview diagram-preview-mermaid-region";
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", `Mermaid ${summary.diagramType} preview`);
  region.dataset.diagramType = summary.diagramType;
  region.dataset.lineCount = String(summary.lineCount);

  const header = document.createElement("div");
  header.className = "diagram-preview-header";
  const title = document.createElement("span");
  title.className = "diagram-preview-title";
  const lineUnit = summary.lineCount === 1 ? "line" : "lines";
  title.textContent = `Mermaid · ${summary.diagramType} (${summary.lineCount} ${lineUnit})`;
  header.append(title, attachCopySourceButton(source, options?.signal));

  const body = document.createElement("pre");
  body.className = "diagram-preview-body diagram-preview-mermaid";
  const code = document.createElement("code");
  code.textContent = summary.previewLines.join("\n");
  body.append(code);

  region.append(header, body);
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
  const [safeLang, theme] = await Promise.all([
    ensureLanguage(bundle, lang),
    ensureTheme(bundle, preferredTheme()),
  ]);
  const bounded = code.length > MAX_HIGHLIGHT_CODE_CHARS ? code.slice(0, MAX_HIGHLIGHT_CODE_CHARS) : code;
  return bundle.highlighter.codeToHtml(bounded, { lang: safeLang, theme });
}

export async function enhanceRenderedMarkdown(
  container: ParentNode,
  rawText: string,
  options?: EnhanceMarkdownOptions,
): Promise<void> {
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
  const hasDiagramBlock =
    container.querySelector(
      "pre:not(.shiki):not([data-shiki-pending]) > code.language-svg, pre:not(.shiki):not([data-shiki-pending]) > code.language-mermaid",
    ) !== null;
  if (hasFencedCode(rawText) || hasDiagramBlock) {
    for (const codeEl of container.querySelectorAll("pre:not(.shiki):not([data-shiki-pending]) > code")) {
      const pre = codeEl.parentElement;
      if (!pre) continue;
      const cls = codeEl.className;
      const lang = /language-([a-zA-Z0-9_+-]+)/.exec(cls)?.[1] ?? "text";
      const normalizedLang = lang.toLowerCase();
      const text = codeEl.textContent ?? "";
      if (!text) continue;
      pre.dataset.shikiPending = "1";
      try {
        const [html, preview] = await Promise.all([
          highlightCodeToHtml(text, lang),
          normalizedLang === "svg" || normalizedLang === "mermaid"
            ? createDiagramPreviewRegion(normalizedLang, text, options)
            : Promise.resolve(null),
        ]);
        if (!pre.isConnected) continue;
        const wrap = document.createElement("div");
        wrap.className = "shiki-block";
        wrap.innerHTML = html;
        if (preview) wrap.prepend(preview);
        pre.replaceWith(wrap);
      } finally {
        delete pre.dataset.shikiPending;
      }
    }
  }
}
