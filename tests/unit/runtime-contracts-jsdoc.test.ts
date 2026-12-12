// tests/unit/runtime-contracts-jsdoc.test.ts (T1798): Verify every exported type/interface in src/runtime/contracts/ has JSDoc.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const CONTRACTS_ROOT = path.resolve(process.cwd(), "src/runtime/contracts");
const EXPORT_DECL = /^\s*export\s+(?:type|interface)\s+([A-Za-z0-9_]+)/;

function listTypeScriptFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...listTypeScriptFiles(full));
    } else if (entry.isFile() && entry.name.endsWith(".ts")) {
      out.push(full);
    }
  }
  return out.sort();
}

function findMissingJsDoc(source: string): string[] {
  const lines = source.split(/\r?\n/);
  const missing: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    const match = EXPORT_DECL.exec(lines[i]);
    if (!match) continue;
    const name = match[1];
    let j = i - 1;
    while (j >= 0 && lines[j].trim() === "") {
      j -= 1;
    }
    let hasJsDoc = false;
    if (j >= 0 && lines[j].trimEnd().endsWith("*/")) {
      let k = j;
      while (k >= 0 && !lines[k].includes("/*")) {
        k -= 1;
      }
      if (k >= 0) {
        const block = lines.slice(k, j + 1).join("\n").trim();
        if (block.startsWith("/**") && block.endsWith("*/")) {
          const body = block
            .slice(3, -2)
            .replace(/^\s*\*\s?/gm, "")
            .trim();
          hasJsDoc = body.length > 0;
        }
      }
    }
    if (!hasJsDoc) {
      missing.push(`${name} (line ${i + 1})`);
    }
  }
  return missing;
}

describe("src/runtime/contracts JSDoc contract coverage (T1798)", () => {
  it("finds all contract files recursively including gpu/protocol.ts", () => {
    const files = listTypeScriptFiles(CONTRACTS_ROOT).map((f) => path.relative(CONTRACTS_ROOT, f).replace(/\\/g, "/"));
    expect(files.length).toBeGreaterThanOrEqual(7);
    expect(files).toContain("gpu/protocol.ts");
    expect(files).toContain("messages.ts");
    expect(files).toContain("plan.ts");
    expect(files).toContain("form.ts");
  });

  it("ensures every exported type and interface under src/runtime/contracts/ has a non-empty JSDoc block", () => {
    const files = listTypeScriptFiles(CONTRACTS_ROOT);
    const violations: string[] = [];
    let totalChecked = 0;

    for (const file of files) {
      const text = fs.readFileSync(file, "utf8");
      const rel = path.relative(process.cwd(), file).replace(/\\/g, "/");
      const lines = text.split(/\r?\n/);
      for (const line of lines) {
        if (EXPORT_DECL.test(line)) totalChecked += 1;
      }
      for (const item of findMissingJsDoc(text)) {
        violations.push(`${rel}: ${item}`);
      }
    }

    expect(totalChecked).toBeGreaterThan(150);
    expect(violations).toEqual([]);
  });

  it("rejects undocumented exports, plain line comments, non-JSDoc block comments, and empty JSDoc", () => {
    const sample = [
      "// plain comment",
      "export type NoDoc = string;",
      "/* non-jsdoc block */",
      "export interface NonJsDoc { x: number }",
      "/**   */",
      "export type EmptyDoc = number;",
      "/** Valid contract description. */",
      "export type ValidDoc = boolean;",
      "/**",
      " * Multiline valid contract.",
      " */",
      "export interface ValidInterface { ok: boolean }",
    ].join("\n");

    expect(findMissingJsDoc(sample)).toEqual(["NoDoc (line 2)", "NonJsDoc (line 4)", "EmptyDoc (line 6)"]);
  });
});
