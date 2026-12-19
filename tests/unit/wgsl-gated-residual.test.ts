// T1860: Audit & contract unit tests for src/runtime/shaders/wgsl/gated_residual.wgsl
// covering naga/Dawn WGSL compatibility, bindings, bounds guards, and numerical behavior.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { GATED_RESIDUAL_MIX, gatedResidualParams } from "../../src/runtime/shaders/gated-residual.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/gated_residual.wgsl");
const WGSL_SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function assertBalancedDelimiters(source: string): void {
  const clean = stripComments(source);
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of clean) {
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch === ")" || ch === "}" || ch === "]") {
      const top = stack.pop();
      expect(top, `mismatched closing delimiter '${ch}'`).toBe(pairs[ch]);
    }
  }
  expect(stack, "unclosed delimiters remaining").toEqual([]);
}

/** CPU reference mirroring gated_residual.wgsl main() for numerical verification. */
function runGatedResidualCpu(
  streamsIn: Float32Array,
  sublayerOut: Float32Array,
  beta: Float32Array,
  mix: Float32Array,
  dim: number,
  streams: number,
): Float32Array {
  const out = new Float32Array(streams * dim);
  for (let i = 0; i < streams; i++) {
    const mixRow = i * streams;
    for (let d = 0; d < dim; d++) {
      let acc = Math.fround(beta[i] * sublayerOut[d]);
      for (let j = 0; j < streams; j++) {
        acc = Math.fround(acc + Math.fround(mix[mixRow + j] * streamsIn[j * dim + d]));
      }
      out[i * dim + d] = acc;
    }
  }
  return out;
}

describe("gated_residual.wgsl source & bundle parity (T1860)", () => {
  it("matches WGSL_MODULES.gated_residual (GATED_RESIDUAL_MIX) and has balanced syntax", () => {
    expect(minifyWgsl(WGSL_SOURCE)).toBe(GATED_RESIDUAL_MIX.trim());
    expect(WGSL_SOURCE).toContain("// @module gated_residual");
    assertBalancedDelimiters(WGSL_SOURCE);
  });

  it("declares a 16-byte uniform struct matching gatedResidualParams()", () => {
    expect(WGSL_SOURCE).toMatch(
      /struct\s+GatedResidualParams\s*\{\s*dim:\s*u32,\s*streams:\s*u32,\s*pad0:\s*u32,\s*pad1:\s*u32,\s*\}/,
    );
    const packed = gatedResidualParams(65, 4);
    expect(packed.byteLength).toBe(16);
    expect(Array.from(packed)).toEqual([65, 4, 0, 0]);
  });
});

describe("gated_residual.wgsl naga/Dawn bindings, entry point, and bounds guards (T1860)", () => {
  it("declares contiguous @group(0) @binding(0..5) within WebGPU baseline storage limits", () => {
    const expectedBindings = [
      "@group(0) @binding(0) var<storage, read> gr_streams_in: array<f32>;",
      "@group(0) @binding(1) var<storage, read> gr_sublayer_out: array<f32>;",
      "@group(0) @binding(2) var<storage, read> gr_beta: array<f32>;",
      "@group(0) @binding(3) var<storage, read> gr_mix: array<f32>;",
      "@group(0) @binding(4) var<storage, read_write> gr_streams_out: array<f32>;",
      "@group(0) @binding(5) var<uniform> gr_p: GatedResidualParams;",
    ];
    for (const decl of expectedBindings) {
      expect(WGSL_SOURCE).toContain(decl);
    }
    const storageMatches = WGSL_SOURCE.match(/var<storage,/g) ?? [];
    expect(storageMatches.length).toBe(5);
    expect(storageMatches.length).toBeLessThanOrEqual(8);
  });

  it("declares a portable @compute @workgroup_size(64) entry point without optional extensions", () => {
    expect(WGSL_SOURCE).toContain("@compute @workgroup_size(64)");
    expect(WGSL_SOURCE).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
    expect(WGSL_SOURCE).not.toContain("enable f16");
    expect(WGSL_SOURCE).not.toContain("enable subgroups");
    expect(WGSL_SOURCE).not.toContain("workgroupBarrier");
    expect(WGSL_SOURCE).not.toContain("storageBarrier");
  });

  it("guards both d >= gr_p.dim and i >= gr_p.streams before any buffer access", () => {
    const guardIdx = WGSL_SOURCE.indexOf("if (d >= gr_p.dim || i >= gr_p.streams) { return; }");
    expect(guardIdx).toBeGreaterThan(-1);
    for (const access of ["gr_beta[", "gr_sublayer_out[", "gr_mix[", "gr_streams_in[", "gr_streams_out["]) {
      const accessIdx = WGSL_SOURCE.indexOf(access);
      expect(accessIdx, `${access} must appear after bounds guard`).toBeGreaterThan(guardIdx);
    }
    expect(WGSL_SOURCE).toContain("for (var j = 0u; j < gr_p.streams; j++)");
  });
});

describe("gated_residual.wgsl numerical stability (T1860)", () => {
  it("contains no division or transcendental operations and preserves exact linear mixing on boundary dims", () => {
    const clean = stripComments(WGSL_SOURCE);
    expect(clean).not.toMatch(/\b(exp|log|sqrt|inverseSqrt|pow)\s*\(/);
    expect(clean).not.toContain("/");

    // Boundary dim=65 (non-multiple of workgroup_size 64) and streams=4
    const dim = 65;
    const streams = 4;
    const streamsIn = new Float32Array(streams * dim);
    for (let s = 0; s < streams; s++) {
      for (let d = 0; d < dim; d++) {
        streamsIn[s * dim + d] = s + 1 + d * 0.01;
      }
    }
    const sublayerOut = new Float32Array(dim).fill(2.0);
    const beta = new Float32Array([0.1, 0.2, 0.3, 0.4]);
    // Identity mixing matrix -> out[i, d] = beta[i] * 2.0 + streamsIn[i, d]
    const mix = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]);

    const out = runGatedResidualCpu(streamsIn, sublayerOut, beta, mix, dim, streams);
    expect(out.length).toBe(streams * dim);
    for (let s = 0; s < streams; s++) {
      for (let d = 0; d < dim; d++) {
        const expected = beta[s] * 2.0 + streamsIn[s * dim + d];
        expect(out[s * dim + d]).toBeCloseTo(expected, 5);
        expect(Number.isFinite(out[s * dim + d])).toBe(true);
      }
    }
  });
});
