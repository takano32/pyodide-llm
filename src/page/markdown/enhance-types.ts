// src/page/markdown/enhance-types.ts (T799.2, T1475, T3163.2.1):
// Shared TypeScript interfaces for lazy KaTeX, Shiki, and SVG/Mermaid diagram enhancement.
import type DOMPurify from "dompurify";
import type { HighlighterCore } from "shiki/core";
import type { ShikiLangLoader, ShikiThemeLoader, ShikiThemeName } from "../shiki-langs.ts";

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

export type ShikiBundle = {
  highlighter: HighlighterCore;
  loaders: Record<string, ShikiLangLoader>;
  themeLoaders: Record<ShikiThemeName, ShikiThemeLoader>;
};
