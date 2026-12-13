// T1999: Documentation contract tests for docs/notes/adding/kernel.md verifying
// coverage of WASM64 (usize / 4 GiB), wasm-opt & binary size budgets, and
// Relaxed SIMD symmetric parity testing, plus path integrity for referenced repo files.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const DOC_PATH = path.resolve(ROOT, "docs/notes/adding/kernel.md");
const BUILD_PY_PATH = path.resolve(ROOT, "kernels/build.py");
const DOC = fs.readFileSync(DOC_PATH, "utf8");
const BUILD_PY = fs.readFileSync(BUILD_PY_PATH, "utf8");

describe("docs/notes/adding/kernel.md contract (T1999)", () => {
  it("preserves original kernel addition guide and adds required WASM64, wasm-opt, and Relaxed SIMD sections", () => {
    expect(DOC).toContain("# カーネル・仕事の種類を足す");
    expect(DOC).toContain("make kernels");
    expect(DOC).toContain("### WASM64");
    expect(DOC).toContain("### `wasm-opt`");
    expect(DOC).toContain("### Relaxed SIMD");
  });

  it("documents WASM64 memory64 / usize pointer safety and 4 GiB boundary rules", () => {
    expect(DOC).toContain("memory64");
    expect(DOC).toContain("usize");
    expect(DOC).toContain("4 GiB");
    expect(DOC).toContain("kernels/wasm64.ts");
    expect(DOC).toContain("BigInt");
    expect(DOC).toContain("MAXIMUM_PAGES = 262144");
  });

  it("documents wasm-opt flags and binary size budget verification matching kernels/build.py", () => {
    expect(DOC).toContain("wasm-opt");
    expect(DOC).toContain("--check-budget");
    expect(DOC).toContain("--benchmark-opt-levels");
    expect(DOC).toContain("KERNEL_BUDGETS");
    expect(DOC).toContain("TOTAL_RAW_BUDGET = 1,020,000 B");
    expect(DOC).toContain("TOTAL_GZIP_BUDGET = 230,000 B");
    expect(DOC).toContain("dylink.0");

    // Cross-check constants against kernels/build.py SSOT
    expect(BUILD_PY).toContain("TOTAL_RAW_BUDGET = 1_020_000");
    expect(BUILD_PY).toContain("TOTAL_GZIP_BUDGET = 230_000");
    expect(BUILD_PY).toContain("--check-budget");
    expect(BUILD_PY).toContain("--benchmark-opt-levels");
  });

  it("documents Relaxed SIMD isolation and symmetric parity testing procedures", () => {
    expect(DOC).toContain("relaxed_dot_i8x16_i7x16_add_s");
    expect(DOC).toContain("kernels/kernel_relaxed.ts");
    expect(DOC).toContain("kernels/blocks_relaxed.ts");
    expect(DOC).toContain("kernels/ceilings_relaxed.ts");
    expect(DOC).toContain("0..127");
    expect(DOC).toContain("tests/browser/kernels-in-browser.ts");
  });

  it("references existing repository paths", () => {
    const referencedPaths = [
      "kernels/build.py",
      "kernels/wasm64.ts",
      "kernels/kernel.ts",
      "kernels/kernel_relaxed.ts",
      "kernels/blocks.ts",
      "kernels/blocks_relaxed.ts",
      "kernels/ceilings.ts",
      "kernels/ceilings_relaxed.ts",
      "src/runtime/built",
      "src/python/engine/kernels.py",
      "tests/kernels/kernel_signatures.py",
      "tests/browser/kernels-in-browser.ts",
      "tests/unit/kernels-ceilings-relaxed.test.ts",
      "tests/unit/kernels-ternary.test.ts",
      "tests/unit/kernels-common-helpers-audit.test.ts",
    ] as const;

    for (const rel of referencedPaths) {
      expect(DOC, `doc should reference ${rel}`).toContain(rel);
      expect(fs.existsSync(path.resolve(ROOT, rel)), `referenced path ${rel} must exist`).toBe(true);
    }
  });
});
