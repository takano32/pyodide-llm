// tests/lib/built-guard.ts (T3144.2.2, T3148.3.1): Clear recovery guidance when src/runtime/built/
// has not yet been generated in a fresh checkout or git worktree.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const BUILT_RECOVERY_COMMANDS = [
  "python3 scripts/python_archive.py && python3 scripts/python_facts.py",
  "make models kernels",
] as const;

function normalizeTargetPath(targetPath: string | URL): string {
  return targetPath instanceof URL ? fileURLToPath(targetPath) : targetPath;
}

export function formatMissingBuiltMessage(targetPath: string): string {
  return [
    `Missing generated artifact: ${targetPath}`,
    "This git worktree or checkout does not yet have src/runtime/built/ generated.",
    "Run one of:",
    `  ${BUILT_RECOVERY_COMMANDS[0]}`,
    `  ${BUILT_RECOVERY_COMMANDS[1]}`,
  ].join("\n");
}

export function assertBuiltFileExists(targetPath: string | URL): void {
  const resolved = normalizeTargetPath(targetPath);
  if (!fs.existsSync(resolved)) {
    throw new Error(formatMissingBuiltMessage(path.relative(process.cwd(), resolved) || resolved));
  }
}

export function assertBuiltDirExists(dirPath: string | URL = path.resolve(process.cwd(), "src/runtime/built")): void {
  const resolved = normalizeTargetPath(dirPath);
  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isDirectory()) {
    throw new Error(formatMissingBuiltMessage(path.relative(process.cwd(), resolved) || resolved));
  }
}
