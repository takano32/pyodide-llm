// src/page/structured-doc.ts (T955.2): structured document drop-loading, auto format detection,
import { getDomElement } from "./dom-registry.ts";
// glossary CSV/TSV file loading, side-by-side source/translation preview, and format-preserving download.

export type StructuredFormat = "markdown" | "srt" | "vtt" | "json" | "po" | "text";

export interface DownloadSpec {
  filename: string;
  mime: string;
  content: string;
}

const EXT_TO_FORMAT: readonly [string, StructuredFormat][] = [
  [".md", "markdown"],
  [".markdown", "markdown"],
  [".mdx", "markdown"],
  [".srt", "srt"],
  [".vtt", "vtt"],
  [".json", "json"],
  [".po", "po"],
  [".pot", "po"],
  [".txt", "text"],
];

const FORMAT_LABELS: Readonly<Record<StructuredFormat, string>> = {
  markdown: "Markdown (.md)",
  srt: "SRT Subtitles (.srt)",
  vtt: "WebVTT (.vtt)",
  json: "JSON i18n (.json)",
  po: "Gettext PO (.po)",
  text: "Plain Text (.txt)",
};

const FORMAT_EXT: Readonly<Record<StructuredFormat, string>> = {
  markdown: ".md",
  srt: ".srt",
  vtt: ".vtt",
  json: ".json",
  po: ".po",
  text: ".txt",
};

const FORMAT_MIME: Readonly<Record<StructuredFormat, string>> = {
  markdown: "text/markdown;charset=utf-8",
  srt: "application/x-subrip;charset=utf-8",
  vtt: "text/vtt;charset=utf-8",
  json: "application/json;charset=utf-8",
  po: "text/x-gettext-translation;charset=utf-8",
  text: "text/plain;charset=utf-8",
};

const SRT_RE = /^\s*\d+\r?\n\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}/m;
const PO_RE = /^msgid\s+"/m;
const MD_RE = /(^---\r?\n|^```|^~~~|^#{1,6}\s+|\[[^\]]+\]\([^)]+\)|`[^`\n]+`)/m;

const GLOSSARY_HEADER_PAIRS = new Set([
  "source:target",
  "term:translation",
  "src:tgt",
  "en:ja",
  "ja:en",
  "original:translated",
  "原文:訳文",
  "用語:訳語",
]);

function escapeStructuredHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/** T955.2.1: detect structured document format from filename extension or content heuristics */
export function detectStructuredFormat(text: string, filename?: string): StructuredFormat {
  if (filename) {
    const lower = filename.trim().toLowerCase();
    for (const [ext, fmt] of EXT_TO_FORMAT) {
      if (lower.endsWith(ext)) return fmt;
    }
  }
  const stripped = text.replace(/^\ufeff/, "").trimStart();
  if (stripped.startsWith("WEBVTT")) return "vtt";
  if (SRT_RE.test(stripped)) return "srt";
  if (PO_RE.test(stripped) && stripped.includes('msgstr "')) return "po";
  if (
    (stripped.startsWith("{") && stripped.trimEnd().endsWith("}")) ||
    (stripped.startsWith("[") && stripped.trimEnd().endsWith("]"))
  ) {
    try {
      JSON.parse(stripped);
      return "json";
    } catch {
      // fall through to markdown/text
    }
  }
  if (MD_RE.test(stripped)) return "markdown";
  return "text";
}

export function formatBadgeLabel(fmt: StructuredFormat): string {
  return FORMAT_LABELS[fmt];
}

function splitCsvRow(line: string, delimiter: string): string[] {
  if (delimiter === "\t") return line.split("\t").map((cell) => cell.trim());
  const cells: string[] = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      cells.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

/** T955.2.2: parse a CSV/TSV/key=val glossary file into normalized "term = translation" lines */
export function parseGlossaryFile(text: string): string {
  const lines = text
    .replace(/^\ufeff/, "")
    .split(/\r\n|\r|\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith("#"));
  if (!lines.length) return "";

  const first = lines[0];
  const delimiter = first.includes("\t")
    ? "\t"
    : first.includes(",") && !first.includes("=") && !first.includes("→")
      ? ","
      : null;

  const out: string[] = [];
  lines.forEach((line, index) => {
    let src = "";
    let tgt = "";
    if (delimiter) {
      const cells = splitCsvRow(line, delimiter);
      if (cells.length >= 2) {
        src = cells[0];
        tgt = cells[1];
      }
    } else {
      const seps = ["\t", "=>", "→", "="];
      let at = -1;
      let width = 0;
      for (const sep of seps) {
        const found = line.indexOf(sep);
        if (found >= 0 && (at < 0 || found < at)) {
          at = found;
          width = sep.length;
        }
      }
      if (at >= 0) {
        src = line.slice(0, at).trim();
        tgt = line.slice(at + width).trim();
      }
    }
    if (!src || !tgt) return;
    if (index === 0 && GLOSSARY_HEADER_PAIRS.has(`${src.toLowerCase()}:${tgt.toLowerCase()}`)) return;
    out.push(`${src} = ${tgt}`);
  });
  return out.join("\n");
}

/** T955.2.3: build format-preserving download filename, MIME type, and payload */
export function buildDownloadSpec(
  originalFilename: string | null,
  fmt: StructuredFormat,
  translatedText: string,
  targetLang?: string,
): DownloadSpec {
  const ext = FORMAT_EXT[fmt];
  const suffix = targetLang && targetLang !== "auto" ? `.${targetLang.replace(/[^a-zA-Z0-9_-]/g, "")}` : ".translated";
  let filename = `document${suffix}${ext}`;
  if (originalFilename && originalFilename.trim()) {
    const clean = originalFilename.trim().replace(/^.*[/\\]/, "");
    const dot = clean.lastIndexOf(".");
    if (dot > 0) {
      filename = `${clean.slice(0, dot)}${suffix}${clean.slice(dot)}`;
    } else {
      filename = `${clean}${suffix}${ext}`;
    }
  }
  return {
    filename,
    mime: FORMAT_MIME[fmt],
    content: translatedText,
  };
}

/** T955.2.2: XSS-safe side-by-side comparison preview HTML for structured documents */
export function renderComparisonPreview(
  source: string,
  translated: string,
  fmt: StructuredFormat,
): string {
  const badge = escapeStructuredHtml(formatBadgeLabel(fmt));
  const srcHtml = escapeStructuredHtml(source);
  const tgtHtml = translated
    ? escapeStructuredHtml(translated)
    : '<span class="structured-empty">Translation will appear here after running.</span>';
  return [
    `<div class="structured-preview-head"><span class="structured-badge">${badge}</span></div>`,
    '<div class="structured-preview-grid">',
    `  <div class="structured-col"><h4>Original</h4><pre>${srcHtml}</pre></div>`,
    `  <div class="structured-col"><h4>Translated</h4><pre>${tgtHtml}</pre></div>`,
    "</div>",
  ].join("\n");
}

/** Mount structured document drop zone, glossary file import, preview, and download button */
export function mountStructuredDocUI(): void {
  const dropZone = getDomElement("structured-drop");
  const fileInput = getDomElement("structured-file");
  const formatEl = getDomElement("structured-format");
  const previewEl = getDomElement("structured-preview");
  const downloadBtn = getDomElement("structured-download");
  const glossaryFile = getDomElement("glossary-file");
  const glossaryArea = getDomElement("glossary");
  const promptEl = getDomElement("prompt");
  const targetEl = getDomElement("target");
  const messagesEl = getDomElement("messages");

  if (
    !dropZone ||
    !(fileInput instanceof HTMLInputElement) ||
    !formatEl ||
    !previewEl ||
    !(downloadBtn instanceof HTMLButtonElement) ||
    !(promptEl instanceof HTMLTextAreaElement)
  ) {
    return;
  }

  let currentFilename: string | null = null;
  let currentFormat: StructuredFormat = "text";
  let currentSource = "";
  let currentTranslated = "";

  const refreshPreview = () => {
    if (!currentSource) {
      previewEl.hidden = true;
      downloadBtn.hidden = true;
      return;
    }
    const head = document.createElement("div");
    head.className = "structured-preview-head";
    const badge = document.createElement("span");
    badge.className = "structured-badge";
    badge.textContent = formatBadgeLabel(currentFormat);
    head.appendChild(badge);

    const grid = document.createElement("div");
    grid.className = "structured-preview-grid";

    const srcCol = document.createElement("div");
    srcCol.className = "structured-col";
    const srcTitle = document.createElement("h4");
    srcTitle.textContent = "Original";
    const srcPre = document.createElement("pre");
    srcPre.textContent = currentSource;
    srcCol.append(srcTitle, srcPre);

    const tgtCol = document.createElement("div");
    tgtCol.className = "structured-col";
    const tgtTitle = document.createElement("h4");
    tgtTitle.textContent = "Translated";
    const tgtPre = document.createElement("pre");
    if (currentTranslated) {
      tgtPre.textContent = currentTranslated;
    } else {
      const emptySpan = document.createElement("span");
      emptySpan.className = "structured-empty";
      emptySpan.textContent = "Translation will appear here after running.";
      tgtPre.appendChild(emptySpan);
    }
    tgtCol.append(tgtTitle, tgtPre);

    grid.append(srcCol, tgtCol);
    previewEl.replaceChildren(head, grid);
    previewEl.hidden = false;
    downloadBtn.hidden = !currentTranslated;
    downloadBtn.disabled = !currentTranslated;
  };

  const loadStructuredFile = async (file: File) => {
    const text = await file.text();
    currentFilename = file.name;
    currentFormat = detectStructuredFormat(text, file.name);
    currentSource = text;
    currentTranslated = "";
    formatEl.textContent = `${file.name} · ${formatBadgeLabel(currentFormat)}`;
    formatEl.hidden = false;
    promptEl.value = text;
    promptEl.dispatchEvent(new Event("input", { bubbles: true }));
    refreshPreview();
  };

  fileInput.addEventListener("change", () => {
    const chosen = fileInput.files?.item(0);
    if (chosen) void loadStructuredFile(chosen);
  });

  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
  });
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
    const dropped = event.dataTransfer?.files.item(0);
    if (dropped) void loadStructuredFile(dropped);
  });

  if (glossaryFile instanceof HTMLInputElement && glossaryArea instanceof HTMLTextAreaElement) {
    glossaryFile.addEventListener("change", async () => {
      const chosen = glossaryFile.files?.item(0);
      if (!chosen) return;
      const parsed = parseGlossaryFile(await chosen.text());
      if (!parsed) return;
      const existing = glossaryArea.value.trim();
      glossaryArea.value = existing ? `${existing}\n${parsed}` : parsed;
      glossaryArea.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }

  if (messagesEl) {
    const observer = new MutationObserver(() => {
      if (!currentSource) return;
      const modelNodes = messagesEl.querySelectorAll(".model:not(.error)");
      const last = modelNodes.item(modelNodes.length - 1);
      const text = last?.textContent?.trim() ?? "";
      if (text && text !== currentTranslated) {
        currentTranslated = text;
        refreshPreview();
      }
    });
    observer.observe(messagesEl, { childList: true, subtree: true, characterData: true });
  }

  downloadBtn.addEventListener("click", () => {
    if (!currentTranslated) return;
    const lang = targetEl instanceof HTMLSelectElement ? targetEl.value : undefined;
    const spec = buildDownloadSpec(currentFilename, currentFormat, currentTranslated, lang);
    const blob = new Blob([spec.content], { type: spec.mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = spec.filename;
    anchor.click();
    URL.revokeObjectURL(url);
  });
}
