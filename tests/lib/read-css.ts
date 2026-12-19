import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const IMPORT_RE = /^@import\s+["']([^"']+)["']\s*;/gm;

/**
 * Production chat CSS entrypoints loaded by `src/page/main.ts`:
 * 1. `src/styles/chat-critical.css` (initial render-blocking paint bundle)
 * 2. `src/styles/chat/panels.css` (deferred bundle importing `overlays.css` and `drawer.css`)
 */
export const PRODUCTION_CHAT_CSS_ENTRIES: ReadonlyArray<string> = [
  "src/styles/chat-critical.css",
  "src/styles/chat/panels.css",
];

/**
 * Reads a CSS entry file and recursively inlines local relative CSS `@import`
 * partials so contract and unit tests inspect the full resolved stylesheet bundle
 * while source files remain modular.
 */
export function readCssBundle(relOrAbsPath: string, seen = new Set<string>()): string {
  const absPath = path.isAbsolute(relOrAbsPath)
    ? relOrAbsPath
    : path.resolve(REPO_ROOT, relOrAbsPath);
  if (seen.has(absPath)) return "";
  seen.add(absPath);
  const raw = fs.readFileSync(absPath, "utf8");
  const dir = path.dirname(absPath);
  return raw.replace(IMPORT_RE, (match, specifier: string) => {
    if (!specifier.startsWith(".")) return match;
    const childPath = path.resolve(dir, specifier);
    if (!fs.existsSync(childPath)) return match;
    return `/* @import ${specifier} */\n${readCssBundle(childPath, seen)}`;
  });
}

/**
 * Reads multiple CSS entrypoints in load order, deduplicating shared `@import`
 * partials across entries.
 */
export function readCssBundles(entries: ReadonlyArray<string>): string {
  const seen = new Set<string>();
  return entries.map((entry) => readCssBundle(entry, seen)).join("\n");
}

/**
 * Reads the full production chat CSS bundle (`chat-critical.css` + deferred
 * `chat/panels.css`, following all `@import` chains).
 */
export function readProductionChatCssBundle(): string {
  return readCssBundles(PRODUCTION_CHAT_CSS_ENTRIES);
}
