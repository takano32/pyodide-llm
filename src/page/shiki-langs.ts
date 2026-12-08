// src/page/shiki-langs.ts (T810.1, T890.1.1): Lazy-loaded Shiki themes + per-language on-demand grammar loaders.
// Each language grammar is split into its own Vite chunk and fetched only when a code block uses that language.
import type { LanguageRegistration } from "shiki/core";
import { default as githubDark } from "@shikijs/themes/github-dark";
import { default as githubLight } from "@shikijs/themes/github-light";

export const SHIKI_THEMES = [githubLight, githubDark];

export type ShikiLangLoader = () => Promise<{ default: LanguageRegistration[] }>;

export const SHIKI_LANG_LOADERS: Record<string, ShikiLangLoader> = {
  bash: () => import("@shikijs/langs/bash"),
  c: () => import("@shikijs/langs/c"),
  css: () => import("@shikijs/langs/css"),
  diff: () => import("@shikijs/langs/diff"),
  go: () => import("@shikijs/langs/go"),
  html: () => import("@shikijs/langs/html"),
  javascript: () => import("@shikijs/langs/javascript"),
  json: () => import("@shikijs/langs/json"),
  markdown: () => import("@shikijs/langs/markdown"),
  python: () => import("@shikijs/langs/python"),
  rust: () => import("@shikijs/langs/rust"),
  sql: () => import("@shikijs/langs/sql"),
  typescript: () => import("@shikijs/langs/typescript"),
  wgsl: () => import("@shikijs/langs/wgsl"),
  yaml: () => import("@shikijs/langs/yaml"),
};
