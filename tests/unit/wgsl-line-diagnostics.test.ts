import { describe, expect, it } from "vitest";
import {
  annotateWgslLines,
  BLOCK_PACKINGS,
  extractWgslErrorContext,
  GROUP,
  isBlockPacking,
  parseWgslErrorLine,
  STEP,
} from "../../src/runtime/shaders/common.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

describe("WGSL line diagnostics (T1894)", () => {
  describe("annotateWgslLines", () => {
    it("annotates unlabeled WGSL with 1-based trailing comments preserving column offsets", () => {
      const src = "fn main() {\n  let x: u32 = 1u;\n}";
      const annotated = annotateWgslLines(src);
      expect(annotated).toBe(["fn main() { // L1", "  let x: u32 = 1u; // L2", "} // L3"].join("\n"));

      const origLines = src.split("\n");
      const outLines = annotated.split("\n");
      expect(outLines).toHaveLength(origLines.length);
      for (let i = 0; i < origLines.length; i++) {
        expect(outLines[i]?.startsWith(origLines[i] ?? "")).toBe(true);
      }
    });

    it("prepends a // @wgsl header and shifts 1-based line numbers when a label is provided", () => {
      const src = "const A: u32 = 4u;\nconst B: u32 = 8u;";
      const annotated = annotateWgslLines(src, "matmul_q4");
      expect(annotated).toBe(["// @wgsl matmul_q4", "const A: u32 = 4u; // L2", "const B: u32 = 8u; // L3"].join("\n"));
    });

    it("normalizes CRLF and lone CR line endings and annotates empty lines cleanly", () => {
      const src = "fn a() {}\r\n\r\nfn b() {}\rfn c() {}";
      const annotated = annotateWgslLines(src);
      expect(annotated).toBe(["fn a() {} // L1", "// L2", "fn b() {} // L3", "fn c() {} // L4"].join("\n"));
    });

    it("handles empty source with and without labels", () => {
      expect(annotateWgslLines("")).toBe("");
      expect(annotateWgslLines("", "   ")).toBe("");
      expect(annotateWgslLines("", "empty_shader")).toBe("// @wgsl empty_shader");
    });

    it("sanitizes newlines and surrounding whitespace in labels", () => {
      const annotated = annotateWgslLines("fn f() {}", "  my\nshader\r\nlabel  ");
      const lines = annotated.split("\n");
      expect(lines).toEqual(["// @wgsl my shader label", "fn f() {} // L2"]);
    });

    it("preserves exact line numbering on a real bundled WGSL module", () => {
      const annotated = annotateWgslLines(WGSL_MODULES.common, "common");
      const lines = annotated.split("\n");
      expect(lines[0]).toBe("// @wgsl common");
      for (let i = 1; i < lines.length; i++) {
        expect(lines[i]?.endsWith(`// L${i + 1}`)).toBe(true);
      }
    });
  });

  describe("extractWgslErrorContext", () => {
    const sample = ["line1", "line2", "line3", "line4", "line5", "line6"].join("\n");

    it("formats a context window with default radius=2 and highlights the target line", () => {
      const snippet = extractWgslErrorContext(sample, 4);
      expect(snippet).toBe(["  2 | line2", "  3 | line3", "> 4 | line4", "  5 | line5", "  6 | line6"].join("\n"));
    });

    it("respects custom radius including radius=0 and clamps at file boundaries", () => {
      expect(extractWgslErrorContext(sample, 1, 1)).toBe(["> 1 | line1", "  2 | line2"].join("\n"));
      expect(extractWgslErrorContext(sample, 6, 1)).toBe(["  5 | line5", "> 6 | line6"].join("\n"));
      expect(extractWgslErrorContext(sample, 3, 0)).toBe("> 3 | line3");
    });

    it("right-aligns multi-digit line numbers cleanly", () => {
      const tenLines = Array.from({ length: 12 }, (_, i) => `code_${i + 1}`).join("\n");
      const snippet = extractWgslErrorContext(tenLines, 10, 1);
      expect(snippet).toBe(["   9 | code_9", "> 10 | code_10", "  11 | code_11"].join("\n"));
    });

    it("clamps out-of-range, fractional, NaN, and negative inputs safely", () => {
      expect(extractWgslErrorContext(sample, 0, 0)).toBe("> 1 | line1");
      expect(extractWgslErrorContext(sample, -25, 0)).toBe("> 1 | line1");
      expect(extractWgslErrorContext(sample, 999, 0)).toBe("> 6 | line6");
      expect(extractWgslErrorContext(sample, Number.NaN, 0)).toBe("> 1 | line1");
      expect(extractWgslErrorContext(sample, Number.POSITIVE_INFINITY, 0)).toBe("> 1 | line1");
      expect(extractWgslErrorContext(sample, 3.9, 0)).toBe("> 3 | line3");
      expect(extractWgslErrorContext(sample, 3, -4)).toBe("> 3 | line3");
      expect(extractWgslErrorContext(sample, 3, Number.NaN)).toBe("> 3 | line3");
      expect(extractWgslErrorContext(sample, 3, Number.POSITIVE_INFINITY)).toBe("> 3 | line3");
    });

    it("returns an empty string for empty source and handles CRLF", () => {
      expect(extractWgslErrorContext("", 1)).toBe("");
      expect(extractWgslErrorContext("a\r\nb\r\nc", 2, 1)).toBe(["  1 | a", "> 2 | b", "  3 | c"].join("\n"));
    });
  });

  describe("parseWgslErrorLine", () => {
    it("extracts 1-based line numbers from Dawn and naga diagnostic formats", () => {
      expect(parseWgslErrorLine(":12:5 error: unresolved value 'x'")).toBe(12);
      expect(parseWgslErrorLine("┌─ wgsl:18:9")).toBe(18);
      expect(parseWgslErrorLine("shader.wgsl:15:3: invalid type")).toBe(15);
      expect(parseWgslErrorLine("WGSL compilation error at line 42: unexpected token")).toBe(42);
      expect(parseWgslErrorLine("Error on LINE 7")).toBe(7);
    });

    it("returns null for empty, missing, zero, or non-positive line numbers", () => {
      expect(parseWgslErrorLine("")).toBeNull();
      expect(parseWgslErrorLine("unknown shader compilation failure")).toBeNull();
      expect(parseWgslErrorLine(":0:5 error: invalid")).toBeNull();
      expect(parseWgslErrorLine("error at line 0")).toBeNull();
    });
  });

  describe("end-to-end diagnostic workflow & preserved exports", () => {
    it("pinpoints the exact annotated line from a simulated Dawn error message", () => {
      const annotated = annotateWgslLines(
        ["struct S {", "  a: u32,", "  b: f32,", "}", "fn broken() { let x = unknown_var; }"].join("\n"),
        "unit_test",
      );
      const line = parseWgslErrorLine(":6:23 error: unresolved value 'unknown_var'");
      expect(line).toBe(6);
      if (line === null) {
        throw new Error("Expected parsed line number");
      }
      const context = extractWgslErrorContext(annotated, line, 1);
      expect(context).toBe(["  5 | } // L5", "> 6 | fn broken() { let x = unknown_var; } // L6"].join("\n"));
    });

    it("preserves existing common.ts exports unchanged", () => {
      expect(GROUP).toBe(32);
      expect(BLOCK_PACKINGS).toContain("Q4_K");
      expect(isBlockPacking("Q4_K")).toBe(true);
      expect(isBlockPacking("int8")).toBe(false);
      expect(STEP).toContain("struct Step");
    });
  });
});
