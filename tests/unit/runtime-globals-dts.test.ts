// tests/unit/runtime-globals-dts.test.ts (T1768): Structural, hygiene, and type-level contract tests for src/runtime/globals.d.ts.
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { parse } from "@babel/parser";
import { describe, expect, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "../..");
const GLOBALS_DTS_PATH = resolve(ROOT, "src/runtime/globals.d.ts");
const WORKER_TSCONFIG_PATH = resolve(ROOT, "tsconfig.worker.json");
const TSC_BIN = resolve(ROOT, "node_modules/.bin/tsc");

function runWorkerTscCheck(snippet: string): { status: number | null; output: string } {
  const dir = mkdtempSync(join(tmpdir(), "globals-dts-check-"));
  try {
    const snippetPath = join(dir, "check.ts");
    const tsconfigPath = join(dir, "tsconfig.json");
    writeFileSync(snippetPath, snippet, "utf8");
    writeFileSync(
      tsconfigPath,
      JSON.stringify({
        compilerOptions: {
          strict: true,
          noEmit: true,
          target: "ES2024",
          lib: ["ES2024", "WebWorker"],
          skipLibCheck: true,
        },
        files: [GLOBALS_DTS_PATH, snippetPath],
      }),
      "utf8",
    );
    const result = spawnSync(TSC_BIN, ["-p", tsconfigPath], { encoding: "utf8" });
    return {
      status: result.status,
      output: `${result.stdout ?? ""}${result.stderr ?? ""}`,
    };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

describe("src/runtime/globals.d.ts structural and hygiene contracts", () => {
  it("is a pure ambient declaration file with zero any, zero suppressions, and no module syntax", () => {
    const sourceText = readFileSync(GLOBALS_DTS_PATH, "utf8");
    expect(sourceText).not.toMatch(/@ts-(ignore|expect-error|nocheck)/);

    const ast = parse(sourceText, {
      sourceType: "module",
      plugins: ["typescript"],
    });

    // Must not contain top-level import/export declarations (otherwise ambient global merging breaks)
    const hasModuleSyntax = ast.program.body.some(
      (stmt) =>
        stmt.type === "ImportDeclaration" ||
        stmt.type === "ExportNamedDeclaration" ||
        stmt.type === "ExportDefaultDeclaration" ||
        stmt.type === "ExportAllDeclaration",
    );
    expect(hasModuleSyntax).toBe(false);

    // Every top-level statement must be a type/interface declaration (no executable runtime code)
    expect(ast.program.body.length).toBeGreaterThan(0);
    for (const stmt of ast.program.body) {
      expect(["TSInterfaceDeclaration", "TSTypeAliasDeclaration", "TSModuleDeclaration"]).toContain(stmt.type);
    }

    // Walk AST to ensure zero `any`, zero `as` casts, and zero `!` non-null assertions
    let anyCount = 0;
    let castCount = 0;
    let nonNullCount = 0;
    const visit = (value: unknown): void => {
      if (Array.isArray(value)) {
        for (const item of value) visit(item);
        return;
      }
      if (typeof value !== "object" || value === null) return;
      if ("type" in value && typeof value.type === "string") {
        if (value.type === "TSAnyKeyword") anyCount++;
        if (value.type === "TSAsExpression" || value.type === "TSTypeAssertion") castCount++;
        if (value.type === "TSNonNullExpression") nonNullCount++;
      }
      for (const [key, child] of Object.entries(value)) {
        if (key === "loc" || key === "start" || key === "end") continue;
        visit(child);
      }
    };
    visit(ast.program);

    expect(anyCount).toBe(0);
    expect(castCount).toBe(0);
    expect(nonNullCount).toBe(0);
  });

  it("declares WorkerNavigator.deviceMemory as readonly optional number", () => {
    const sourceText = readFileSync(GLOBALS_DTS_PATH, "utf8");
    const ast = parse(sourceText, {
      sourceType: "script",
      plugins: ["typescript"],
    });

    const workerNav = ast.program.body.find(
      (stmt) => stmt.type === "TSInterfaceDeclaration" && stmt.id.name === "WorkerNavigator",
    );
    expect(workerNav).toBeDefined();
    if (!workerNav || workerNav.type !== "TSInterfaceDeclaration") return;

    const deviceMemoryProp = workerNav.body.body.find(
      (member) =>
        member.type === "TSPropertySignature" &&
        member.key.type === "Identifier" &&
        member.key.name === "deviceMemory",
    );
    expect(deviceMemoryProp).toBeDefined();
    if (!deviceMemoryProp || deviceMemoryProp.type !== "TSPropertySignature") return;

    expect(deviceMemoryProp.readonly).toBe(true);
    expect(deviceMemoryProp.optional).toBe(true);
    expect(deviceMemoryProp.typeAnnotation?.typeAnnotation.type).toBe("TSNumberKeyword");
  });

  it("is covered by tsconfig.worker.json include glob", () => {
    const raw = JSON.parse(readFileSync(WORKER_TSCONFIG_PATH, "utf8"));
    expect(Array.isArray(raw.include)).toBe(true);
    expect(raw.include).toContain("src/runtime/**/*.ts");
  });
});

describe("src/runtime/globals.d.ts type-level ambient merging checks", () => {
  it("merges WorkerNavigator.deviceMemory as number | undefined under WebWorker lib", () => {
    const ok = runWorkerTscCheck(`
      const mem: number | undefined = navigator.deviceMemory;
      const fallback: number = mem ?? 4;
      void fallback;
    `);
    expect(ok.status).toBe(0);
    expect(ok.output.trim()).toBe("");
  });

  it("rejects mutation, unnarrowed non-optional assignment, and wrong-type assignment", () => {
    const mutate = runWorkerTscCheck(`
      navigator.deviceMemory = 8;
    `);
    expect(mutate.status).not.toBe(0);
    expect(mutate.output).toMatch(/read-only/i);

    const unnarrowed = runWorkerTscCheck(`
      const mem: number = navigator.deviceMemory;
      void mem;
    `);
    expect(unnarrowed.status).not.toBe(0);

    const wrongType = runWorkerTscCheck(`
      const mem: string | undefined = navigator.deviceMemory;
      void mem;
    `);
    expect(wrongType.status).not.toBe(0);
  });
});
