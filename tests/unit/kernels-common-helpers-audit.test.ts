// T1989: Audit & contract unit tests across all AssemblyScript kernel sources under kernels/
// verifying shared helper SSOT reuse, import/re-export integrity, zero conflicting duplicate
// constants, and entry-point isolation between plain and relaxed WASM modules.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const KERNELS_DIR = path.resolve(ROOT, "kernels");

function walkTsFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkTsFiles(full));
    } else if (entry.isFile() && entry.name.endsWith(".ts")) {
      results.push(full);
    }
  }
  return results.sort();
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function hasBalancedDelimiters(text: string): boolean {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of text) {
    if (ch === "(" || ch === "{" || ch === "[") stack.push(ch);
    else if (ch in pairs && stack.pop() !== pairs[ch]) return false;
  }
  return stack.length === 0;
}

function parseNamedList(raw: string): string[] {
  return raw
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => {
      const parts = item.split(/\s+as\s+/);
      return parts[0].trim();
    });
}

function collectDeclaredExports(clean: string): Set<string> {
  const names = new Set<string>();
  // Standard single declarations: export function/const/class/type/interface NAME
  for (const match of clean.matchAll(/\bexport\s+(?:function|const|class|type|interface)\s+([A-Za-z0-9_]+)/g)) {
    names.add(match[1]);
  }
  // Comma-separated export const lists (e.g. `export const A: i32 = 1, B: i32 = 2;`)
  for (const match of clean.matchAll(/\bexport\s+const\s+([^;]+);/g)) {
    for (const part of match[1].split(",")) {
      const idMatch = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?::|=)/.exec(part);
      if (idMatch) names.add(idMatch[1]);
    }
  }
  // Both local export blocks (`export { a, b };`) and re-exports (`export { a, b as c } from "..."`)
  for (const match of clean.matchAll(/\bexport\s+\{([^}]+)\}/g)) {
    for (const item of match[1].split(",")) {
      const trimmed = item.trim();
      if (!trimmed) continue;
      const parts = trimmed.split(/\s+as\s+/);
      names.add((parts[1] ?? parts[0]).trim());
    }
  }
  return names;
}

const ALL_KERNEL_FILES = walkTsFiles(KERNELS_DIR);
const CLEAN_BY_REL = new Map<string, string>(
  ALL_KERNEL_FILES.map((abs) => [
    path.relative(KERNELS_DIR, abs).replaceAll(path.sep, "/"),
    stripComments(fs.readFileSync(abs, "utf8")),
  ]),
);
const EXPORTS_BY_REL = new Map<string, Set<string>>(
  Array.from(CLEAN_BY_REL.entries(), ([rel, clean]) => [rel, collectDeclaredExports(clean)]),
);

describe("kernels/ shared helpers & SSOT inventory (T1989)", () => {
  it("contains all expected shared helper modules with balanced syntax", () => {
    expect(ALL_KERNEL_FILES.length).toBeGreaterThanOrEqual(30);
    for (const [rel, clean] of CLEAN_BY_REL) {
      expect(hasBalancedDelimiters(clean), `${rel} has balanced delimiters`).toBe(true);
    }

    const expectedSharedHelpers: Record<string, readonly string[]> = {
      "kernel/math.ts": ["GS", "hsum", "fexp", "vexp", "largest", "groupSums", "laneSum"],
      "kernel/halves.ts": ["half", "halves4", "halfOf", "f32ToF16", "to_f16", "from_f16", "finite_f16"],
      "signs.ts": ["Ternary", "Binary", "groupBytes", "rowBytes", "blockBytes", "codesOf"],
      "ternary.ts": ["codes", "fourSums"],
      "binary.ts": ["bitCodes"],
      "six.ts": ["sixTops", "sixFirst", "sixSecond"],
      "blocks/types.ts": ["sb_tables", "Q2_K", "Q4_K", "Q6_K", "IQ4_XS", "Relaxed", "Plain"],
      "wasm64.ts": ["WASM64", "MAXIMUM_PAGES"],
    };

    for (const [rel, symbols] of Object.entries(expectedSharedHelpers)) {
      const clean = CLEAN_BY_REL.get(rel);
      expect(clean, `${rel} must exist`).toBeDefined();
      if (!clean) continue;
      for (const sym of symbols) {
        if (rel === "wasm64.ts") {
          expect(clean, `${rel} defines ${sym}`).toMatch(new RegExp(`\\bconst\\s+${sym}\\b`));
        } else {
          expect(EXPORTS_BY_REL.get(rel)?.has(sym), `${rel} exports ${sym}`).toBe(true);
        }
      }
    }
  });

  it("verifies every relative import and re-export resolves to an existing module and exported symbol", () => {
    let checkedEdges = 0;
    for (const abs of ALL_KERNEL_FILES) {
      const rel = path.relative(KERNELS_DIR, abs).replaceAll(path.sep, "/");
      const clean = CLEAN_BY_REL.get(rel) ?? "";

      for (const match of clean.matchAll(/\b(?:import|export)\s+\{([^}]+)\}\s+from\s+"(\.[^"]+)"/g)) {
        const names = parseNamedList(match[1]);
        const spec = match[2];
        const targetAbs = path.resolve(path.dirname(abs), spec.endsWith(".ts") ? spec : `${spec}.ts`);
        const targetRel = path.relative(KERNELS_DIR, targetAbs).replaceAll(path.sep, "/");
        const targetExports = EXPORTS_BY_REL.get(targetRel);

        expect(targetExports, `${rel} imports missing file ${spec}`).toBeDefined();
        for (const name of names) {
          expect(targetExports?.has(name), `${rel} imports '${name}' which is not exported by ${targetRel}`).toBe(true);
          checkedEdges++;
        }
      }
    }
    expect(checkedEdges).toBeGreaterThan(50);
  });

  it("has zero duplicate or conflicting top-level UPPER_CASE constants across kernels/**/*.ts", () => {
    const seen = new Map<string, { rel: string; expr: string }[]>();

    for (const [rel, clean] of CLEAN_BY_REL) {
      for (const line of clean.split("\n")) {
        if (!/^(?:export\s+)?const\s+[A-Z]/.test(line)) continue;
        for (const match of line.matchAll(/\b([A-Z][A-Z0-9_]*)\s*(?::\s*[^=,;]+)?=\s*([^,;]+)/g)) {
          const name = match[1];
          const expr = match[2].trim();
          const list = seen.get(name) ?? [];
          list.push({ rel, expr });
          seen.set(name, list);
        }
      }
    }

    expect(seen.size).toBeGreaterThan(10);
    const duplicates = Array.from(seen.entries()).filter(([, defs]) => defs.length > 1);
    expect(duplicates, "duplicate top-level UPPER_CASE constants found").toEqual([]);
  });

  it("prevents re-implementing canonical kernel/math.ts and kernel/halves.ts helpers in other modules", () => {
    const canonicalMath = new Set(["hsum", "fexp", "vexp", "largest", "groupSums", "laneSum"]);
    const canonicalHalves = new Set(["half", "halves4", "halfOf", "f32ToF16"]);

    for (const [rel, clean] of CLEAN_BY_REL) {
      for (const match of clean.matchAll(/^(?:@inline\s+)?(?:export\s+)?function\s+([A-Za-z0-9_]+)\s*\(/gm)) {
        const fnName = match[1];
        if (canonicalMath.has(fnName)) {
          expect(rel, `${fnName} must only be defined in kernel/math.ts`).toBe("kernel/math.ts");
        }
        if (canonicalHalves.has(fnName)) {
          expect(rel, `${fnName} must only be defined in kernel/halves.ts`).toBe("kernel/halves.ts");
        }
      }
    }
  });
});

describe("kernels/ top-level WASM entry-point structure & plain/relaxed isolation (T1989)", () => {
  const entryPoints = [
    "kernel.ts",
    "kernel_relaxed.ts",
    "blocks.ts",
    "blocks_relaxed.ts",
    "ceilings.ts",
    "ceilings_relaxed.ts",
  ] as const;

  it("verifies all 6 WASM entry points have non-empty, non-colliding exports", () => {
    for (const rel of entryPoints) {
      const clean = CLEAN_BY_REL.get(rel);
      expect(clean, `${rel} must exist`).toBeDefined();
      if (!clean) continue;

      const exportedList: string[] = [];
      for (const match of clean.matchAll(/\bexport\s+\{([^}]+)\}\s+from\s+"[^"]+"/g)) {
        for (const item of match[1].split(",")) {
          const trimmed = item.trim();
          if (!trimmed) continue;
          const parts = trimmed.split(/\s+as\s+/);
          exportedList.push((parts[1] ?? parts[0]).trim());
        }
      }
      for (const match of clean.matchAll(/\bexport\s+function\s+([A-Za-z0-9_]+)/g)) {
        exportedList.push(match[1]);
      }

      expect(exportedList.length, `${rel} must export symbols`).toBeGreaterThan(0);
      expect(new Set(exportedList).size, `${rel} must have no duplicate export names`).toBe(exportedList.length);
    }
  });

  it("keeps plain entry points strictly isolated from relaxed-SIMD modules", () => {
    for (const rel of ["kernel.ts", "blocks.ts", "ceilings.ts"] as const) {
      const clean = CLEAN_BY_REL.get(rel) ?? "";
      expect(clean, `${rel} must not import relaxed/`).not.toMatch(/from\s+"[^"]*relaxed/);
      expect(clean, `${rel} must not use relaxed_ intrinsics`).not.toContain("relaxed_");
    }
  });
});
