import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(import.meta.dirname, "../..");

function readJson(rel: string): Record<string, unknown> {
  return JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf8")) as Record<string, unknown>;
}

describe("T1426 tsconfig strictness contract", () => {
  it("enforces common strict options in tsconfig.base.json", () => {
    const base = readJson("tsconfig.base.json");
    const opts = base.compilerOptions as Record<string, unknown>;
    expect(opts.strict).toBe(true);
    expect(opts.noUnusedLocals).toBe(true);
    expect(opts.noFallthroughCasesInSwitch).toBe(true);
    expect(opts.noImplicitOverride).toBe(true);
    expect(opts.noUncheckedSideEffectImports).toBe(true);
    expect(opts.verbatimModuleSyntax).toBe(true);
    expect(opts.erasableSyntaxOnly).toBe(true);
  });

  it("all 4 tsconfig targets extend tsconfig.base.json and sw enables noUncheckedIndexedAccess", () => {
    for (const file of ["tsconfig.page.json", "tsconfig.worker.json", "tsconfig.sw.json", "tsconfig.tests.json"]) {
      const cfg = readJson(file);
      expect(cfg.extends).toBe("./tsconfig.base.json");
    }
    const sw = readJson("tsconfig.sw.json");
    const swOpts = sw.compilerOptions as Record<string, unknown>;
    expect(swOpts.noUncheckedIndexedAccess).toBe(true);
  });
});
