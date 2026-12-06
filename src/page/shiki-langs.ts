// src/page/shiki-langs.ts (T810.1): Lazy-loaded Shiki language grammars & themes bundle.
// Imported dynamically by markdown-enhance.ts only when a rendered answer actually contains fenced code.
import type { LanguageRegistration } from "shiki/core";
import githubDark from "@shikijs/themes/github-dark";
import githubLight from "@shikijs/themes/github-light";
import bash from "@shikijs/langs/bash";
import c from "@shikijs/langs/c";
import css from "@shikijs/langs/css";
import diff from "@shikijs/langs/diff";
import go from "@shikijs/langs/go";
import html from "@shikijs/langs/html";
import javascript from "@shikijs/langs/javascript";
import json from "@shikijs/langs/json";
import markdown from "@shikijs/langs/markdown";
import python from "@shikijs/langs/python";
import rust from "@shikijs/langs/rust";
import sql from "@shikijs/langs/sql";
import typescript from "@shikijs/langs/typescript";
import wgsl from "@shikijs/langs/wgsl";
import yaml from "@shikijs/langs/yaml";

export const SHIKI_THEMES = [githubLight, githubDark];

export const SHIKI_LANGS: Record<string, LanguageRegistration[]> = {
  bash,
  c,
  css,
  diff,
  go,
  html,
  javascript,
  json,
  markdown,
  python,
  rust,
  sql,
  typescript,
  wgsl,
  yaml,
};
