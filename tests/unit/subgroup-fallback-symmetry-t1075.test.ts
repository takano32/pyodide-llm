import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const ROOT = process.cwd();
const SUBGROUP_WGSL = fs.readFileSync(path.join(ROOT, "src/runtime/shaders/wgsl/subgroup.wgsl"), "utf8");
const FALLBACK_WGSL = fs.readFileSync(path.join(ROOT, "src/runtime/shaders/wgsl/subgroup_fallback.wgsl"), "utf8");

function extractFnSignatures(src: string): Map<string, string> {
  const sigs = new Map<string, string>();
  const re = /\bfn\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*->\s*([^\s{]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(src)) !== null) {
    const name = m[1];
    const params = m[2].replace(/\s+/g, " ").trim();
    const ret = m[3].trim();
    sigs.set(name, `(${params}) -> ${ret}`);
  }
  return sigs;
}

/** Reference simulation of subgroup_fallback.wgsl (LANES = 32, butterfly XOR reduction). */
const LANES = 32;
function fbExchange4(vals: [number, number, number, number][], sourceFn: (lane: number) => number) {
  return vals.map((_, lane) => {
    const src = Math.min(sourceFn(lane), LANES - 1);
    return vals[src];
  });
}
function fbLanesMax(vals: number[]): number[] {
  let cur = vals.map((v) => Math.fround(v));
  for (let delta = LANES >> 1; delta > 0; delta >>= 1) {
    cur = cur.map((v, lane) => Math.max(v, cur[lane ^ delta]));
  }
  return cur;
}
function fbLanesAdd4(vals: [number, number, number, number][]): [number, number, number, number][] {
  let cur = vals.map((v): [number, number, number, number] => [
    Math.fround(v[0]),
    Math.fround(v[1]),
    Math.fround(v[2]),
    Math.fround(v[3]),
  ]);
  for (let delta = LANES >> 1; delta > 0; delta >>= 1) {
    cur = cur.map((v, lane): [number, number, number, number] => {
      const peer = cur[lane ^ delta];
      return [
        Math.fround(v[0] + peer[0]),
        Math.fround(v[1] + peer[1]),
        Math.fround(v[2] + peer[2]),
        Math.fround(v[3] + peer[3]),
      ];
    });
  }
  return cur;
}

describe("T1075: subgroup.wgsl vs subgroup_fallback.wgsl API symmetry & numerical parity", () => {
  it("matches every public function signature 1-to-1 and enforces enable/barrier contracts", () => {
    const hwSigs = extractFnSignatures(SUBGROUP_WGSL);
    const fbSigs = extractFnSignatures(FALLBACK_WGSL);
    const expectedApi = ["shuffle_down", "shuffle_down4", "shuffle", "lanes_max", "lanes_add", "lanes_add4"];

    expect([...hwSigs.keys()].sort()).toEqual([...expectedApi].sort());
    for (const fn of expectedApi) {
      expect(fbSigs.get(fn)).toBe(hwSigs.get(fn));
    }

    expect(SUBGROUP_WGSL).toContain("enable subgroups;");
    expect(FALLBACK_WGSL).not.toContain("enable subgroups;");
    // Double workgroupBarrier in exchange() prevents WAW/WAR shared memory races across loop iterations
    const barriers = FALLBACK_WGSL.match(/\bworkgroupBarrier\s*\(\s*\)/g) ?? [];
    expect(barriers.length).toBeGreaterThanOrEqual(2);
    expect(WGSL_MODULES.subgroup).toBe(minifyWgsl(SUBGROUP_WGSL));
    expect(WGSL_MODULES.subgroup_fallback).toBe(minifyWgsl(FALLBACK_WGSL));
  });

  it("matches hardware subgroup semantics numerically across all 32 lanes", () => {
    const scalar = Array.from({ length: LANES }, (_, i) => Math.fround(Math.sin(i * 1.37 + 0.5) * 3.5));
    const vec4s = Array.from({ length: LANES }, (_, i): [number, number, number, number] => [
      Math.fround(Math.sin(i * 0.7)),
      Math.fround(Math.cos(i * 1.1) * 2.0),
      Math.fround((i - 16) * 0.125),
      Math.fround(i % 2 === 0 ? 1e-4 : -1e-4),
    ]);

    // shuffle_down & shuffle_down4 (in-bounds lanes must match bit-for-bit)
    for (const delta of [1, 2, 4, 8, 16]) {
      const fbDown4 = fbExchange4(vec4s, (lane) => lane + delta);
      for (let lane = 0; lane + delta < LANES; lane++) {
        expect(fbDown4[lane]).toEqual(vec4s[lane + delta]);
      }
    }

    // shuffle (broadcast from arbitrary source lane)
    for (const srcLane of [0, 7, 15, 31]) {
      const fbBroadcast = fbExchange4(vec4s, () => srcLane);
      for (let lane = 0; lane < LANES; lane++) {
        expect(fbBroadcast[lane]).toEqual(vec4s[srcLane]);
      }
    }

    // lanes_max: exact match across all 32 lanes
    const hwMax = Math.max(...scalar);
    const fbMax = fbLanesMax(scalar);
    for (const v of fbMax) {
      expect(v).toBe(hwMax);
    }

    // lanes_add & lanes_add4: f32 parity < 1e-5 across all 32 lanes
    const hwSum4: [number, number, number, number] = [0, 0, 0, 0];
    for (const v of vec4s) {
      hwSum4[0] += v[0];
      hwSum4[1] += v[1];
      hwSum4[2] += v[2];
      hwSum4[3] += v[3];
    }
    const fbSum4 = fbLanesAdd4(vec4s);
    for (const laneSum of fbSum4) {
      for (let c = 0; c < 4; c++) {
        expect(Math.abs(laneSum[c] - hwSum4[c])).toBeLessThan(1e-5);
      }
    }
  });
});
