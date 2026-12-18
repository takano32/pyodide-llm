// T3143.2.2: Automated TypeScript public-symbol, type-hygiene, AbortSignal & export-graph boundary audit
// across all modules in src/{runtime,models,page}/.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, normalize, relative, resolve } from "node:path";
import { parse } from "@babel/parser";
import { describe, expect, it } from "vitest";
import { ANY_MOST, CAST_MOST, SURE_MOST } from "../types.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const AUDIT_ROOTS = ["src/runtime", "src/models", "src/page"] as const;

const SKIP_KEYS = new Set([
  "loc",
  "start",
  "end",
  "extra",
  "leadingComments",
  "trailingComments",
  "innerComments",
]);

interface ExportRecord {
  file: string;
  name: string;
  kind: "function" | "class" | "value" | "type" | "reexport";
}

interface ModuleExports {
  file: string;
  names: Set<string>;
  starSources: string[];
  namedReexports: Array<{ source: string; local: string; exported: string; line: number }>;
  relativeImports: Array<{ source: string; local: string; line: number }>;
  duplicateExports: string[];
}

function walkTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "built") continue;
      out.push(...walkTsFiles(full));
    } else if (entry.name.endsWith(".ts") && !entry.name.endsWith(".d.ts")) {
      out.push(full);
    }
  }
  return out.sort();
}

const ALL_FILES = AUDIT_ROOTS.flatMap((rel) => walkTsFiles(resolve(ROOT, rel)));
const PARSED = ALL_FILES.map((fullPath) => {
  const relPath = relative(ROOT, fullPath).split("\\").join("/");
  const source = readFileSync(fullPath, "utf8");
  const ast = parse(source, { sourceType: "module", plugins: ["typescript"] });
  return { fullPath, relPath, source, ast };
});

function isObjectRecord(value: unknown): value is object {
  return value !== null && typeof value === "object";
}

function nodeType(node: unknown): string {
  if (!isObjectRecord(node)) return "";
  const t: unknown = Reflect.get(node, "type");
  return typeof t === "string" ? t : "";
}

function nodeLine(node: unknown): number {
  if (!isObjectRecord(node)) return 0;
  const loc: unknown = Reflect.get(node, "loc");
  if (!isObjectRecord(loc)) return 0;
  const start: unknown = Reflect.get(loc, "start");
  if (!isObjectRecord(start)) return 0;
  const line: unknown = Reflect.get(start, "line");
  return typeof line === "number" ? line : 0;
}

function identifierName(node: unknown): string | undefined {
  if (!isObjectRecord(node)) return undefined;
  const name: unknown = Reflect.get(node, "name");
  if (typeof name === "string") return name;
  const value: unknown = Reflect.get(node, "value");
  if (typeof value === "string") return value;
  return undefined;
}

function collectModuleExports(): { records: ExportRecord[]; byFile: Map<string, ModuleExports> } {
  const records: ExportRecord[] = [];
  const byFile = new Map<string, ModuleExports>();

  for (const { relPath, ast } of PARSED) {
    const names = new Set<string>();
    const starSources: string[] = [];
    const namedReexports: ModuleExports["namedReexports"] = [];
    const relativeImports: ModuleExports["relativeImports"] = [];
    const duplicateExports: string[] = [];

    const addName = (name: string, kind: ExportRecord["kind"]) => {
      if (names.has(name) && kind !== "type") {
        // Function overload signatures or merged type+value declarations share names legally;
        // only flag duplicate value-level exports when neither is a type declaration.
        duplicateExports.push(`${relPath}:${name}`);
      }
      names.add(name);
      records.push({ file: relPath, name, kind });
    };

    for (const stmt of ast.program.body) {
      if (stmt.type === "ImportDeclaration") {
        const src = stmt.source.value;
        if (src.startsWith(".")) {
          for (const spec of stmt.specifiers) {
            if (spec.type === "ImportSpecifier") {
              const imported = identifierName(spec.imported);
              if (imported) {
                relativeImports.push({ source: src, local: imported, line: nodeLine(spec) });
              }
            }
          }
        }
      } else if (stmt.type === "ExportNamedDeclaration") {
        if (stmt.source) {
          const src = stmt.source.value;
          for (const spec of stmt.specifiers) {
            if (spec.type === "ExportSpecifier") {
              const exported = identifierName(spec.exported);
              const local = identifierName(spec.local);
              if (exported && local) {
                addName(exported, "reexport");
                namedReexports.push({ source: src, local, exported, line: nodeLine(spec) });
              }
            } else if (spec.type === "ExportNamespaceSpecifier") {
              const exported = identifierName(spec.exported);
              if (exported) addName(exported, "reexport");
            }
          }
        } else if (stmt.declaration) {
          const decl = stmt.declaration;
          if (decl.type === "FunctionDeclaration" && decl.id) {
            addName(decl.id.name, "function");
          } else if (decl.type === "ClassDeclaration" && decl.id) {
            addName(decl.id.name, "class");
          } else if (decl.type === "VariableDeclaration") {
            for (const item of decl.declarations) {
              if (item.id.type === "Identifier") {
                const initType = item.init?.type;
                const isFn = initType === "ArrowFunctionExpression" || initType === "FunctionExpression";
                addName(item.id.name, isFn ? "function" : "value");
              }
            }
          } else if (
            decl.type === "TSTypeAliasDeclaration" ||
            decl.type === "TSInterfaceDeclaration" ||
            decl.type === "TSEnumDeclaration"
          ) {
            names.add(decl.id.name);
            records.push({ file: relPath, name: decl.id.name, kind: "type" });
          }
        } else {
          for (const spec of stmt.specifiers) {
            if (spec.type === "ExportSpecifier") {
              const exported = identifierName(spec.exported);
              if (exported) addName(exported, "value");
            }
          }
        }
      } else if (stmt.type === "ExportDefaultDeclaration") {
        addName("default", "value");
      } else if (stmt.type === "ExportAllDeclaration") {
        starSources.push(stmt.source.value);
      }
    }

    byFile.set(relPath, {
      file: relPath,
      names,
      starSources,
      namedReexports,
      relativeImports,
      duplicateExports,
    });
  }

  return { records, byFile };
}

function resolveAllExportedNames(
  relPath: string,
  byFile: Map<string, ModuleExports>,
  visited = new Set<string>(),
): Set<string> | undefined {
  const mod = byFile.get(relPath);
  if (!mod) return undefined;
  if (visited.has(relPath)) return new Set();
  visited.add(relPath);
  const all = new Set<string>(mod.names);
  for (const star of mod.starSources) {
    if (!star.startsWith(".")) continue;
    const targetRel = normalize(resolve(ROOT, dirname(relPath), star));
    const targetKey = relative(ROOT, targetRel).split("\\").join("/");
    const sub = resolveAllExportedNames(targetKey, byFile, visited);
    if (sub) {
      for (const n of sub) all.add(n);
    }
  }
  return all;
}

describe("T3143.2 TS public-symbol, type-hygiene & AbortSignal boundary audit", () => {
  const { records, byFile } = collectModuleExports();

  it("scans all exported functions and classes across src/{runtime,models,page}/ (~700+ symbols)", () => {
    const fnAndClass = records.filter((r) => r.kind === "function" || r.kind === "class");
    expect(ALL_FILES.length).toBeGreaterThanOrEqual(250);
    expect(fnAndClass.length).toBeGreaterThanOrEqual(700);
    for (const root of AUDIT_ROOTS) {
      const count = fnAndClass.filter((r) => r.file.startsWith(`${root}/`)).length;
      expect(count, `expected exported functions/classes under ${root}/`).toBeGreaterThan(0);
    }
  });

  it("enforces zero `any`, zero `@ts-ignore`/`@ts-expect-error`/`@ts-nocheck`, zero `!`, and zero `as T` casts", () => {
    expect(ANY_MOST).toBe(0);
    expect(SURE_MOST).toBe(0);
    expect(CAST_MOST).toBe(0);

    const anyHits: string[] = [];
    const directiveHits: string[] = [];
    const nonNullHits: string[] = [];
    const castHits: string[] = [];
    const doubleCastHits: string[] = [];

    for (const { relPath, source, ast } of PARSED) {
      const directives = source.match(/@ts-(expect-error|ignore|nocheck)\b/g);
      if (directives?.length) {
        directiveHits.push(`${relPath}: ${directives.join(", ")}`);
      }
      if (/\bas\s+unknown\s+as\b/.test(source)) {
        doubleCastHits.push(relPath);
      }

      const visit = (node: unknown) => {
        if (!isObjectRecord(node)) return;
        if (Array.isArray(node)) {
          for (const item of node) visit(item);
          return;
        }
        const t = nodeType(node);
        if (t === "TSAnyKeyword") {
          anyHits.push(`${relPath}:${nodeLine(node)}`);
        } else if (t === "TSNonNullExpression" || (t === "VariableDeclarator" && Boolean(Reflect.get(node, "definite")))) {
          nonNullHits.push(`${relPath}:${nodeLine(node)}`);
        } else if (t === "TSAsExpression") {
          const ann: unknown = Reflect.get(node, "typeAnnotation");
          const annType = nodeType(ann);
          const typeName = isObjectRecord(ann) ? Reflect.get(ann, "typeName") : undefined;
          const isConst = annType === "TSTypeReference" && identifierName(typeName) === "const";
          if (!isConst) {
            castHits.push(`${relPath}:${nodeLine(node)}`);
          }
        }
        for (const key of Object.keys(node)) {
          if (SKIP_KEYS.has(key)) continue;
          visit(Reflect.get(node, key));
        }
      };
      visit(ast.program);
    }

    expect(anyHits, "zero explicit `any` types").toEqual([]);
    expect(directiveHits, "zero @ts-ignore/@ts-expect-error/@ts-nocheck directives").toEqual([]);
    expect(nonNullHits, "zero non-null assertions (!)").toEqual([]);
    expect(castHits, "zero `as T` casts (excluding `as const`)").toEqual([]);
    expect(doubleCastHits, "zero `as unknown as` double casts").toEqual([]);
  });

  it("enforces clean error-handling and AbortSignal propagation contracts", () => {
    const rawThrows: string[] = [];
    const uncommentedEmptyCatches: string[] = [];
    const fetchMissingSignal: string[] = [];
    const fetchAbortSwallowed: string[] = [];
    let asyncSignalFunctions = 0;

    for (const { relPath, source, ast } of PARSED) {
      const visit = (node: unknown, ctx: { hasSignalParam: boolean; fnName: string }) => {
        if (!isObjectRecord(node)) return;
        if (Array.isArray(node)) {
          for (const item of node) visit(item, ctx);
          return;
        }
        const t = nodeType(node);

        if (t === "ThrowStatement") {
          const arg: unknown = Reflect.get(node, "argument");
          const argType = nodeType(arg);
          if (argType === "StringLiteral" || argType === "TemplateLiteral" || argType === "NumericLiteral") {
            rawThrows.push(`${relPath}:${nodeLine(node)}`);
          }
        }

        let nextCtx = ctx;
        if (t === "FunctionDeclaration" || t === "FunctionExpression" || t === "ArrowFunctionExpression") {
          const params: unknown = Reflect.get(node, "params");
          const hasSig =
            Array.isArray(params) &&
            params.some((p) => {
              if (!isObjectRecord(p)) return false;
              const start: unknown = Reflect.get(p, "start");
              const end: unknown = Reflect.get(p, "end");
              if (typeof start !== "number" || typeof end !== "number") return false;
              return /\bAbortSignal\b/.test(source.slice(start, end));
            });
          const isAsync = Boolean(Reflect.get(node, "async"));
          if (isAsync && hasSig) asyncSignalFunctions += 1;
          const id = Reflect.get(node, "id");
          nextCtx = { hasSignalParam: hasSig, fnName: identifierName(id) ?? ctx.fnName };
        }

        if (t === "CallExpression") {
          const callee: unknown = Reflect.get(node, "callee");
          if (nodeType(callee) === "Identifier" && identifierName(callee) === "fetch" && ctx.hasSignalParam) {
            const start: unknown = Reflect.get(node, "start");
            const end: unknown = Reflect.get(node, "end");
            if (typeof start === "number" && typeof end === "number") {
              const callText = source.slice(start, end);
              if (!/\bsignal\b/.test(callText)) {
                fetchMissingSignal.push(`${relPath}:${nodeLine(node)} (${ctx.fnName || "anonymous"})`);
              }
            }
          }
        }

        if (t === "TryStatement") {
          const block: unknown = Reflect.get(node, "block");
          const handler: unknown = Reflect.get(node, "handler");
          if (ctx.hasSignalParam && isObjectRecord(block) && isObjectRecord(handler)) {
            const bStart: unknown = Reflect.get(block, "start");
            const bEnd: unknown = Reflect.get(block, "end");
            const hBody: unknown = Reflect.get(handler, "body");
            if (typeof bStart === "number" && typeof bEnd === "number" && isObjectRecord(hBody)) {
              const tryText = source.slice(bStart, bEnd);
              const hStart: unknown = Reflect.get(hBody, "start");
              const hEnd: unknown = Reflect.get(hBody, "end");
              if (
                /\bfetch\s*\(/.test(tryText) &&
                /\bsignal\b/.test(tryText) &&
                typeof hStart === "number" &&
                typeof hEnd === "number"
              ) {
                const catchText = source.slice(hStart, hEnd);
                if (!/\bthrow\b|\babort|AbortError|failureOf/.test(catchText)) {
                  fetchAbortSwallowed.push(`${relPath}:${nodeLine(handler)}`);
                }
              }
            }
          }
        }

        if (t === "CatchClause") {
          const body: unknown = Reflect.get(node, "body");
          if (isObjectRecord(body)) {
            const stmts: unknown = Reflect.get(body, "body");
            const start: unknown = Reflect.get(body, "start");
            const end: unknown = Reflect.get(body, "end");
            if (Array.isArray(stmts) && stmts.length === 0 && typeof start === "number" && typeof end === "number") {
              const bodyText = source.slice(start, end);
              if (!/\/\/|\/\*/.test(bodyText)) {
                uncommentedEmptyCatches.push(`${relPath}:${nodeLine(node)}`);
              }
            }
          }
        }

        for (const key of Object.keys(node)) {
          if (SKIP_KEYS.has(key)) continue;
          visit(Reflect.get(node, key), nextCtx);
        }
      };

      visit(ast.program, { hasSignalParam: false, fnName: "" });
    }

    expect(asyncSignalFunctions).toBeGreaterThanOrEqual(20);
    expect(rawThrows, "all throw statements must throw Error objects, not raw primitives").toEqual([]);
    expect(uncommentedEmptyCatches, "empty catch blocks must include an explanatory comment").toEqual([]);
    expect(fetchMissingSignal, "fetch() inside AbortSignal-accepting functions must forward signal").toEqual([]);
    expect(fetchAbortSwallowed, "catch around fetch(..., { signal }) must not swallow AbortError").toEqual([]);
  });

  it("verifies zero broken re-exports, zero broken relative named imports, and zero duplicate exports", () => {
    const brokenReexports: string[] = [];
    const brokenImports: string[] = [];
    const duplicates: string[] = [];

    for (const mod of byFile.values()) {
      duplicates.push(...mod.duplicateExports);

      for (const star of mod.starSources) {
        if (!star.startsWith(".")) continue;
        const targetAbs = normalize(resolve(ROOT, dirname(mod.file), star));
        if (!existsSync(targetAbs)) {
          brokenReexports.push(`${mod.file} -> export * from "${star}" (file missing)`);
        }
      }

      for (const re of mod.namedReexports) {
        if (!re.source.startsWith(".")) continue;
        const targetAbs = normalize(resolve(ROOT, dirname(mod.file), re.source));
        if (!existsSync(targetAbs)) {
          brokenReexports.push(`${mod.file}:${re.line} -> "${re.source}" (file missing)`);
          continue;
        }
        const targetRel = relative(ROOT, targetAbs).split("\\").join("/");
        const targetExports = resolveAllExportedNames(targetRel, byFile);
        if (targetExports && !targetExports.has(re.local)) {
          brokenReexports.push(`${mod.file}:${re.line} -> "${re.source}" missing export "${re.local}"`);
        }
      }

      for (const imp of mod.relativeImports) {
        const targetAbs = normalize(resolve(ROOT, dirname(mod.file), imp.source));
        const targetRel = relative(ROOT, targetAbs).split("\\").join("/");
        if (targetRel.startsWith("src/runtime/built/")) continue;
        if (!existsSync(targetAbs)) {
          brokenImports.push(`${mod.file}:${imp.line} -> "${imp.source}" (file missing)`);
          continue;
        }
        const targetExports = resolveAllExportedNames(targetRel, byFile);
        if (targetExports && !targetExports.has(imp.local)) {
          brokenImports.push(`${mod.file}:${imp.line} -> "${imp.source}" missing export "${imp.local}"`);
        }
      }
    }

    expect(duplicates, "zero duplicate value exports within a module").toEqual([]);
    expect(brokenReexports, "zero broken relative re-exports").toEqual([]);
    expect(brokenImports, "zero broken relative named imports").toEqual([]);
  });
});
