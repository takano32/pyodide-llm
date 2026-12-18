// tests/lib/built-guard.ts (T3144.2.2): Clear recovery guidance when src/runtime/built/
// has not yet been generated in a fresh checkout or git worktree.
import fs from "node:fs";
import path from "node:path";

export function formatMissingBuiltMessage(targetPath: string): string {
  return [
    `Missing generated artifact: ${targetPath}`,
    "This git worktree or checkout does not yet have src/runtime/built/ generated.",
    "Run one of:",
    "  python3 scripts/python_archive.py && python3 scripts/python_facts.py",
    "  make models kernels",
  ].join("\n");
}

export function assertBuiltFileExists(targetPath: string): void {
  if (!fs.existsSync(targetPath)) {
    throw new Error(formatMissingBuiltMessage(path.relative(process.cwd(), targetPath) || targetPath));
  }
}
