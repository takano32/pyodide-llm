// src/page/markdown.ts (T556, T799.1): Chat answer Markdown rendering powered by bundled latest
// `marked` and `dompurify`, loaded lazily via dynamic import() so initial page load stays lean
// and offline visits work without external CDN fetches.
import type { Marked } from "marked";
import type DOMPurify from "dompurify";

type Token = { type: string; raw: string; text?: string; checked?: boolean };
type Tokens = Token[] & { links?: unknown };
type MarkedModule = { Marked: typeof Marked };
type Purify = Pick<typeof DOMPurify, "sanitize">;

export type Markdown = { blocks(text: string): Tokens; html(block: Token, links: unknown): DocumentFragment };

const ELEMENTS = [
  "p", "br", "strong", "em", "h1", "h2", "h3", "h4", "h5", "h6",
  "ul", "ol", "li", "code", "pre", "table", "thead", "tbody", "tr", "th", "td",
];
const ATTRIBUTES = ["align", "start", "class"];

/** T1464: Strict DOMPurify allowlist/denylist policy shared by runtime and security tests. */
export const MARKDOWN_PURIFY_CONFIG = {
  ALLOWED_TAGS: ELEMENTS,
  ALLOWED_ATTR: ATTRIBUTES,
  FORBID_TAGS: [
    "svg", "math", "script", "style", "iframe", "object", "embed", "form", "input",
    "template", "noscript", "base", "meta", "link", "audio", "video", "source",
  ],
  FORBID_ATTR: [
    "onerror", "onload", "onclick", "onfocus", "onmouseover", "onanimationstart",
    "ontoggle", "style", "href", "src", "srcdoc", "formaction", "xlink:href",
  ],
  ALLOWED_URI_REGEXP: /^(?:https?:|mailto:)/i,
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
};

const escaped = (text: string) => text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

export function markedFor(marked: MarkedModule) {
  const reader = new marked.Marked({ gfm: true, breaks: true });
  const said = ({ raw }: Token) => escaped(raw);
  const saidAsBlock = ({ raw }: Token) => `<p>${escaped(raw.replace(/\n+$/, "")).replace(/\n/g, "<br>")}</p>\n`;
  reader.use({
    renderer: {
      html: said,
      link: said,
      image: said,
      del: said,
      blockquote: saidAsBlock,
      hr: saidAsBlock,
      checkbox: ({ checked }: Token) => (checked ? "[x] " : "[ ] "),
    },
  });
  return reader;
}

/**
 * T992: Wrap sanitized `<table>` elements in a horizontally scrollable `.md-table-wrap`
 * container after DOMPurify sanitization so `MARKDOWN_PURIFY_CONFIG` stays strict while
 * wide tables never overflow narrow mobile viewports.
 */
export function wrapResponsiveTables(fragment: DocumentFragment): DocumentFragment {
  if (typeof document === "undefined" || typeof fragment.querySelectorAll !== "function") {
    return fragment;
  }
  for (const table of fragment.querySelectorAll("table")) {
    if (table.parentElement?.classList.contains("md-table-wrap")) continue;
    const wrap = document.createElement("div");
    wrap.className = "md-table-wrap";
    wrap.tabIndex = 0;
    table.parentNode?.insertBefore(wrap, table);
    wrap.append(table);
  }
  return fragment;
}

export function markdownOf(marked: MarkedModule, purify: Purify): Markdown {
  const reader = markedFor(marked);
  return {
    blocks: (text) => reader.lexer(text),
    html: (block, links) =>
      wrapResponsiveTables(
        purify.sanitize(reader.parser(Object.assign([block], { links })), {
          ...MARKDOWN_PURIFY_CONFIG,
          RETURN_DOM_FRAGMENT: true,
        }),
      ),
  };
}

let librariesAsked: Promise<Markdown | undefined> | undefined;
export let markdownCame: Markdown | undefined;

export function markdownWanted() {
  librariesAsked ??= (async () => {
    try {
      const [marked, purify] = await Promise.all([import("marked"), import("dompurify")]);
      markdownCame = markdownOf(marked, purify.default);
    } catch (error) {
      console.warn(`markdown: failed to load marked/dompurify (${String(error)}): falling back to plain text`);
    }
    return markdownCame;
  })();
  return librariesAsked;
}

export function markdownBroke(error: unknown) {
  console.warn(`markdown: an answer could not be drawn (${String(error)}): falling back to plain text`);
  markdownCame = undefined;
}
