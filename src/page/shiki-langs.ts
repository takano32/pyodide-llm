// src/page/shiki-langs.ts (T810.1): Lazy-loaded Shiki language grammars & themes bundle.
// Imported dynamically by markdown-enhance.ts only when a rendered answer actually contains fenced code.
import type { LanguageRegistration } from "shiki/core";
import { default as githubDark } from "@shikijs/themes/github-dark";
import { default as githubLight } from "@shikijs/themes/github-light";
import { default as bash } from "@shikijs/langs/bash";
import { default as c } from "@shikijs/langs/c";
import { default as css } from "@shikijs/langs/css";
import { default as diff } from "@shikijs/langs/diff";
import { default as go } from "@shikijs/langs/go";
import { default as html } from "@shikijs/langs/html";
import { default as javascript } from "@shikijs/langs/javascript";
import { default as json } from "@shikijs/langs/json";
import { default as markdown } from "@shikijs/langs/markdown";
import { default as python } from "@shikijs/langs/python";
import { default as rust } from "@shikijs/langs/rust";
import { default as sql } from "@shikijs/langs/sql";
import { default as typescript } from "@shikijs/langs/typescript";
import { default as wgsl } from "@shikijs/langs/wgsl";
import { default as yaml } from "@shikijs/langs/yaml";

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
