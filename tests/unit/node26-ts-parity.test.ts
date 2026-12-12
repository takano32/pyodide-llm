// tests/unit/node26-ts-parity.test.ts (T2672):
// Verify parity between Node.js 26+ native TypeScript execution (type-stripping) and `tsc -b`.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function walkTs(dir: string): string[] {
  const out: string[] = [];
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkTs(full));
    } else if (entry.isFile() && entry.name.endsWith(".ts") && !entry.name.endsWith(".d.ts")) {
      out.push(full);
    }
  }
  return out.sort();
}

describe("Node.js 26+ native TS vs tsc -b parity (T2672)", () => {
  it("tsconfig.base.json enforces erasableSyntaxOnly, verbatimModuleSyntax, isolatedModules, and allowImportingTsExtensions", () => {
    const cfg = JSON.parse(fs.readFileSync(path.join(ROOT, "tsconfig.base.json"), "utf8")) as {
      compilerOptions?: Record<string, unknown>;
    };
    const opts = cfg.compilerOptions ?? {};
    expect(opts.erasableSyntaxOnly).toBe(true);
    expect(opts.verbatimModuleSyntax).toBe(true);
    expect(opts.isolatedModules).toBe(true);
    expect(opts.allowImportingTsExtensions).toBe(true);
  });

  it("Node-executed TypeScript sources use explicit file extensions on all relative ESM imports", () => {
    const importRe = /(?:from|import)\s*\(?\s*["'](\.\.?\/[^"']+)["']/g;
    const missing: string[] = [];
    for (const relDir of ["scripts", "tests/checks", "tests/lib", "tests/contracts"]) {
      for (const file of walkTs(path.join(ROOT, relDir))) {
        const text = fs.readFileSync(file, "utf8");
        for (const match of text.matchAll(importRe)) {
          const spec = match[1].split(/[?#]/, 1)[0];
          if (!/\.[a-zA-Z0-9]+$/.test(spec)) {
            missing.push(`${path.relative(ROOT, file)} -> ${match[1]}`);
          }
        }
      }
    }
    expect(missing).toEqual([]);
  });

  it("Node runtime strips erasable TS syntax and rejects non-erasable enum syntax", () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "node26-ts-parity-"));
    try {
      const typesFile = path.join(tmp, "types.ts");
      const entryFile = path.join(tmp, "entry.ts");
      const enumFile = path.join(tmp, "bad-enum.ts");
      fs.writeFileSync(typesFile, "export interface Pair { readonly a: number; readonly b: number; }\n");
      fs.writeFileSync(
        entryFile,
        [
          'import type { Pair } from "./types.ts";',
          "const pair = { a: 2, b: 3 } satisfies Pair;",
          "const sum = (p: Pair): number => p.a + p.b;",
          "console.log(sum(pair));",
        ].join("\n"),
      );
      fs.writeFileSync(enumFile, "enum NonErasable { A = 1 }\nconsole.log(NonErasable.A);\n");

      const okRun = spawnSync(process.execPath, [entryFile], { encoding: "utf8", timeout: 10_000 });
      expect(okRun.status).toBe(0);
      expect(okRun.stdout.trim()).toBe("5");

      const badRun = spawnSync(process.execPath, [enumFile], { encoding: "utf8", timeout: 10_000 });
      expect(badRun.status).not.toBe(0);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});
