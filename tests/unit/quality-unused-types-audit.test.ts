import { readdirSync, readFileSync } from "node:fs";
import { relative, resolve } from "node:path";
import { parse } from "@babel/parser";
import { describe, expect, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "../..");
const SRC_DIR = resolve(ROOT, "src");

const SKIP_KEYS = new Set([
  "loc",
  "start",
  "end",
  "extra",
  "leadingComments",
  "trailingComments",
  "innerComments",
]);

interface UnusedDeclaration {
  file: string;
  kind: string;
  name: string;
}

interface EnumDeclarationHit {
  file: string;
  name: string;
  exported: boolean;
  isConst: boolean;
}

function walkTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "built") continue;
    const full = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkTsFiles(full));
    } else if ((entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) && !entry.name.endsWith(".d.ts")) {
      out.push(full);
    }
  }
  return out;
}

function collectIdentifiers(node: unknown, counts: Map<string, number>): void {
  if (node === null || typeof node !== "object") return;
  if (Array.isArray(node)) {
    for (const item of node) collectIdentifiers(item, counts);
    return;
  }
  const typeVal: unknown = Reflect.get(node, "type");
  const nameVal: unknown = Reflect.get(node, "name");
  if ((typeVal === "Identifier" || typeVal === "JSXIdentifier") && typeof nameVal === "string") {
    counts.set(nameVal, (counts.get(nameVal) ?? 0) + 1);
  }
  for (const key of Object.keys(node)) {
    if (SKIP_KEYS.has(key)) continue;
    collectIdentifiers(Reflect.get(node, key), counts);
  }
}

function auditSourceText(
  source: string,
  fileLabel: string,
  isTsx: boolean,
): {
  localCount: number;
  unused: UnusedDeclaration[];
  enums: EnumDeclarationHit[];
} {
  const ast = parse(source, {
    sourceType: "module",
    plugins: isTsx ? ["typescript", "jsx"] : ["typescript"],
  });

  const totalCounts = new Map<string, number>();
  collectIdentifiers(ast.program, totalCounts);

  const unused: UnusedDeclaration[] = [];
  const enums: EnumDeclarationHit[] = [];
  let localCount = 0;

  for (const stmt of ast.program.body) {
    if (stmt.type === "TSEnumDeclaration") {
      enums.push({
        file: fileLabel,
        name: stmt.id.name,
        exported: false,
        isConst: Boolean(stmt.const),
      });
    } else if (stmt.type === "ExportNamedDeclaration" && stmt.declaration?.type === "TSEnumDeclaration") {
      enums.push({
        file: fileLabel,
        name: stmt.declaration.id.name,
        exported: true,
        isConst: Boolean(stmt.declaration.const),
      });
    }

    if (
      (stmt.type === "TSTypeAliasDeclaration" ||
        stmt.type === "TSInterfaceDeclaration" ||
        stmt.type === "TSEnumDeclaration") &&
      !stmt.declare
    ) {
      localCount += 1;
      const selfCounts = new Map<string, number>();
      collectIdentifiers(stmt, selfCounts);
      const name = stmt.id.name;
      const externalRefs = (totalCounts.get(name) ?? 0) - (selfCounts.get(name) ?? 0);
      if (externalRefs <= 0) {
        unused.push({ file: fileLabel, kind: stmt.type, name });
      }
    }
  }

  return { localCount, unused, enums };
}

describe("src/ unused local type/interface/enum audit (T2195)", () => {
  it("verifies every non-exported type/interface/enum in src/ is referenced outside its own declaration", () => {
    const files = walkTsFiles(SRC_DIR).sort();
    expect(files.length).toBeGreaterThan(200);

    let totalLocal = 0;
    const allUnused: UnusedDeclaration[] = [];

    for (const file of files) {
      const rel = relative(ROOT, file);
      const raw = readFileSync(file, "utf8");
      const result = auditSourceText(raw, rel, file.endsWith(".tsx"));
      totalLocal += result.localCount;
      allUnused.push(...result.unused);
    }

    expect(totalLocal).toBeGreaterThan(100);
    expect(allUnused).toEqual([]);
  });

  it("verifies zero stray TypeScript enum declarations exist under src/", () => {
    const files = walkTsFiles(SRC_DIR).sort();
    const allEnums: EnumDeclarationHit[] = [];

    for (const file of files) {
      const rel = relative(ROOT, file);
      const raw = readFileSync(file, "utf8");
      const result = auditSourceText(raw, rel, file.endsWith(".tsx"));
      allEnums.push(...result.enums);
    }

    expect(allEnums).toEqual([]);
  });

  it("detects synthetic unused types, self-referential dead types, unused interfaces, and enum anti-patterns", () => {
    const sample = `
      type Used = { ok: boolean };
      type DeadAlias = string;
      type SelfOnlyTree = { children: SelfOnlyTree[] };
      interface DeadInterface { id: number }
      enum BadEnum { A = 1 }
      export enum ExportedBadEnum { B = 2 }
      export const value: Used = { ok: true };
    `;
    const result = auditSourceText(sample, "synthetic.ts", false);

    expect(result.unused.map((u) => u.name)).toEqual(["DeadAlias", "SelfOnlyTree", "DeadInterface", "BadEnum"]);
    expect(result.enums.map((e) => e.name)).toEqual(["BadEnum", "ExportedBadEnum"]);
  });
});
