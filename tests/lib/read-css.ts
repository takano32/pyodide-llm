import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const IMPORT_RE = /^@import\s+["']([^"']+)["']\s*;/gm;

/**
 * Reads a CSS entry file and recursively inlines local relative `@import "./..."`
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
