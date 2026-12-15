import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  flashParams,
  flashShape,
  flashTile,
  promptAttentionOff,
  tokenAttentionOff,
} from "../../src/runtime/shaders/attention.ts";
import {
  flashVec,
  flashVecParams,
  flashVecReduce,
  flashVecShape,
} from "../../src/runtime/shaders/attentionvec.ts";
import { floatOfHalf } from "../../src/runtime/shaders/halves.ts";

type WasmExports = {
  memory: WebAssembly.Memory;
  flash_attn: (
    out: number, q: number, kc: number, vc: number, att: number,
    pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number,
  ) => void;
  flash_attn_f16: (
    out: number, q: number, kc: number, vc: number, att: number,
    pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number,
  ) => void;
  flash_attn_sinks: (
    out: number, q: number, kc: number, vc: number, att: number,
    pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number,
    cap: number, sinks: number,
  ) => void;
  flash_attn_f16_sinks: (
    out: number, q: number, kc: number, vc: number, att: number,
    pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number,
    cap: number, sinks: number,
  ) => void;
  to_f16: (out: number, x: number, n: number) => void;
};

function loadWasm(): WasmExports {
  const wasmPath = path.resolve(process.cwd(), "src/runtime/built/simdkernel_plain.wasm");
  const bytes = readFileSync(wasmPath);
  const memory = new WebAssembly.Memory({ initial: 16 });
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, { env: { memory } });
  return { ...(inst.exports as unknown as Omit<WasmExports, "memory">), memory };
}

function jsAttentionRef(
  q: Float32Array,
  kc: Float32Array,
  vc: Float32Array,
  pos: number,
  nh: number,
  nkv: number,
  hs: number,
  sinks: Float32Array | null,
  cap = 0,
): Float32Array {
  const count = pos + 1;
  const kvDim = nkv * hs;
  const kvMul = nh / nkv;
  const scale = 1 / Math.sqrt(hs);
  const out = new Float32Array(nh * hs);
  for (let h = 0; h < nh; h++) {
    const kvh = Math.floor(h / kvMul);
    const scores = new Float64Array(count);
    let maxScore = sinks ? sinks[h] : -Infinity;
    for (let t = 0; t < count; t++) {
      let dot = 0;
      for (let d = 0; d < hs; d++) {
        dot += q[h * hs + d] * kc[t * kvDim + kvh * hs + d];
      }
      let s = dot * scale;
      if (cap > 0) s = cap * Math.tanh(s / cap);
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }
    let sum = sinks ? Math.exp(sinks[h] - maxScore) : 0;
    for (let t = 0; t < count; t++) {
      scores[t] = Math.exp(scores[t] - maxScore);
      sum += scores[t];
    }
    for (let d = 0; d < hs; d++) {
      let acc = 0;
      for (let t = 0; t < count; t++) {
        acc += (scores[t] / sum) * vc[t * kvDim + kvh * hs + d];
      }
      out[h * hs + d] = acc;
    }
  }
  return out;
}

function seededValues(n: number, seed: number): Float32Array {
  let s = seed >>> 0;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = ((s / 0xffffffff) * 2 - 1) * 1.5;
  }
  return out;
}

describe("T3007.1 learned per-head attention sinks", () => {
  it("WASM flash_attn_sinks matches float64 reference (GQA, positive/negative sinks, softcap, window)", () => {
    const wasm = loadWasm();
    const F = new Float32Array(wasm.memory.buffer);
    const nh = 4;
    const nkv = 2;
    const hs = 16;
    const totalPositions = 11;
    const kvDim = nkv * hs;

    const q = seededValues(nh * hs, 101);
    const kc = seededValues(totalPositions * kvDim, 202);
    const vc = seededValues(totalPositions * kvDim, 303);

    const offQ = 1024;
    const offK = 4096;
    const offV = 16384;
    const offAtt = 32768;
    const offOut = 65536;
    const offOutPlain = 73728;
    const offSinks = 81920;

    F.set(q, offQ / 4);
    F.set(kc, offK / 4);
    F.set(vc, offV / 4);

    // 1. Standard mixed sinks
    const sinks = new Float32Array([2.5, -1.0, 0.0, 6.0]);
    F.set(sinks, offSinks / 4);
    wasm.flash_attn_sinks(offOut, offQ, offK, offV, offAtt, totalPositions - 1, nh, nkv, hs, 0, nh, 0, offSinks);
    const ref = jsAttentionRef(q, kc, vc, totalPositions - 1, nh, nkv, hs, sinks, 0);
    const got = F.slice(offOut / 4, offOut / 4 + nh * hs);
    for (let i = 0; i < ref.length; i++) {
      expect(got[i]).toBeCloseTo(ref[i], 4);
    }

    // 2. Very negative sinks match plain flash_attn
    const negSinks = new Float32Array([-1000, -1000, -1000, -1000]);
    F.set(negSinks, offSinks / 4);
    wasm.flash_attn_sinks(offOut, offQ, offK, offV, offAtt, totalPositions - 1, nh, nkv, hs, 0, nh, 0, offSinks);
    wasm.flash_attn(offOutPlain, offQ, offK, offV, offAtt, totalPositions - 1, nh, nkv, hs, 0, nh);
    for (let i = 0; i < nh * hs; i++) {
      expect(F[offOut / 4 + i]).toBeCloseTo(F[offOutPlain / 4 + i], 5);
    }

    // 3. Large positive sink shrinks that head's output toward 0 without NaN
    const bigSinks = new Float32Array([60.0, -1000.0, 60.0, -1000.0]);
    F.set(bigSinks, offSinks / 4);
    wasm.flash_attn_sinks(offOut, offQ, offK, offV, offAtt, totalPositions - 1, nh, nkv, hs, 0, nh, 0, offSinks);
    for (let d = 0; d < hs; d++) {
      expect(Math.abs(F[offOut / 4 + 0 * hs + d])).toBeLessThan(1e-6);
      expect(Math.abs(F[offOut / 4 + 2 * hs + d])).toBeLessThan(1e-6);
      expect(F[offOut / 4 + 1 * hs + d]).toBeCloseTo(F[offOutPlain / 4 + 1 * hs + d], 5);
      expect(F[offOut / 4 + 3 * hs + d]).toBeCloseTo(F[offOutPlain / 4 + 3 * hs + d], 5);
    }

    // 4. Sliding window slice + sinks + softcap
    const windowFrom = 6;
    const windowPos = totalPositions - 1 - windowFrom;
    F.set(sinks, offSinks / 4);
    wasm.flash_attn_sinks(
      offOut,
      offQ,
      offK + windowFrom * kvDim * 4,
      offV + windowFrom * kvDim * 4,
      offAtt,
      windowPos,
      nh,
      nkv,
      hs,
      0,
      nh,
      25.0,
      offSinks,
    );
    const refWin = jsAttentionRef(
      q,
      kc.subarray(windowFrom * kvDim),
      vc.subarray(windowFrom * kvDim),
      windowPos,
      nh,
      nkv,
      hs,
      sinks,
      25.0,
    );
    for (let i = 0; i < refWin.length; i++) {
      expect(F[offOut / 4 + i]).toBeCloseTo(refWin[i], 4);
    }
  });

  it("WASM flash_attn_f16_sinks matches float64 reference on f16-quantized KV cache", () => {
    const wasm = loadWasm();
    const F = new Float32Array(wasm.memory.buffer);
    const U16 = new Uint16Array(wasm.memory.buffer);
    const nh = 4;
    const nkv = 2;
    const hs = 16;
    const positions = 9;
    const kvDim = nkv * hs;

    const q = seededValues(nh * hs, 404);
    const kc = seededValues(positions * kvDim, 505);
    const vc = seededValues(positions * kvDim, 606);
    const sinks = new Float32Array([3.0, -2.0, 1.5, 50.0]);

    const offQ = 1024;
    const offKf32 = 4096;
    const offVf32 = 16384;
    const offKf16 = 32768;
    const offVf16 = 40960;
    const offAtt = 49152;
    const offOut = 65536;
    const offSinks = 81920;

    F.set(q, offQ / 4);
    F.set(kc, offKf32 / 4);
    F.set(vc, offVf32 / 4);
    F.set(sinks, offSinks / 4);
    wasm.to_f16(offKf16, offKf32, positions * kvDim);
    wasm.to_f16(offVf16, offVf32, positions * kvDim);

    wasm.flash_attn_f16_sinks(offOut, offQ, offKf16, offVf16, offAtt, positions - 1, nh, nkv, hs, 0, nh, 0, offSinks);

    // Widen f16 cache back for exact reference comparison
    const kWide = Float32Array.from(U16.slice(offKf16 / 2, offKf16 / 2 + positions * kvDim), floatOfHalf);
    const vWide = Float32Array.from(U16.slice(offVf16 / 2, offVf16 / 2 + positions * kvDim), floatOfHalf);
    const ref = jsAttentionRef(q, kWide, vWide, positions - 1, nh, nkv, hs, sinks, 0);
    for (let i = 0; i < ref.length; i++) {
      expect(F[offOut / 4 + i]).toBeCloseTo(ref[i], 4);
    }
    // Head 3 had sink=+50, so output ~ 0
    for (let d = 0; d < hs; d++) {
      expect(Math.abs(F[offOut / 4 + 3 * hs + d])).toBeLessThan(1e-6);
    }
  });

  it("WebGPU shaders & param packers emit sink bindings/offsets only when enabled", () => {
    const baseTile = flashShape({ headSize: 64, half: true, subgroups: false, memory: 16384, threads: 256 });
    const sinkTile = flashShape({ headSize: 64, half: true, subgroups: false, sinks: true, memory: 16384, threads: 256 });
    expect(flashTile(baseTile)).not.toContain("@binding(6)");
    expect(flashTile(sinkTile)).toContain("@binding(6) var<storage, read> sinks: array<f32>;");
    expect(flashTile(sinkTile)).toContain("sinks[params.sinkOffset + head_idx]");

    const baseVec = flashVecShape({ headSize: 64, subgroups: false, threads: 256 });
    const sinkVec = flashVecShape({ headSize: 64, subgroups: false, sinks: true, threads: 256 });
    expect(flashVec(baseVec)).not.toContain("@binding(7)");
    expect(flashVec(sinkVec)).toContain("@binding(7) var<storage, read> sinks: array<f32>;");
    expect(flashVecReduce(baseVec)).not.toContain("@binding(3)");
    expect(flashVecReduce(sinkVec)).toContain("@binding(3) var<storage, read> sinks: array<f32>;");
    expect(flashVecReduce(sinkVec)).toContain("sinks[params.sinkOffset + rid]");

    const fp = new Uint32Array(flashParams(8, 2, 64, 128, 30, 24).buffer);
    expect(fp[5]).toBe(24);
    const fvp = new Uint32Array(flashVecParams(sinkVec, 8, 2, 4, 128, 30, 32).buffer);
    expect(fvp[7]).toBe(32);
  });

  it("tokenAttentionOff and promptAttentionOff evaluate sinks accurately (large positive, very negative, window)", () => {
    const heads = 4;
    const kvHeads = 2;
    const size = 8;
    const positions = 6;
    const q = seededValues(heads * size, 707);
    const kvLen = positions * kvHeads * size;
    // Use exact representable f16 values (0x3c00 = 1.0, 0xbc00 = -1.0, 0x4000 = 2.0)
    const keys = new Uint16Array(kvLen).map((_, i) => (i % 2 === 0 ? 0x3c00 : 0xbc00));
    const values = new Uint16Array(kvLen).map((_, i) => (i % 3 === 0 ? 0x4000 : 0x3c00));
    const kWide = Float32Array.from(keys, floatOfHalf);
    const vWide = Float32Array.from(values, floatOfHalf);

    // Token reference with sinks and window=3
    const sinks = new Float32Array([50.0, -1000.0, 2.0, 0.5]);
    const winFrom = positions - 3;
    const expectedToken = jsAttentionRef(
      q,
      kWide.subarray(winFrom * kvHeads * size),
      vWide.subarray(winFrom * kvHeads * size),
      2,
      heads,
      kvHeads,
      size,
      sinks,
    );
    expect(tokenAttentionOff(expectedToken, { q, keys, values, sinks }, { heads, kvHeads, size, positions, window: 3 })).toBeLessThan(1e-6);

    // Prompt reference (2 tokens at pos=4,5 with window=3 and sinks)
    const tokens = 2;
    const pos = 4;
    const qPrompt = seededValues(tokens * heads * size, 808);
    const expectedPrompt = new Float32Array(tokens * heads * size);
    for (let t = 0; t < tokens; t++) {
      const seen = pos + t + 1;
      const from = Math.max(0, seen - 3);
      const slice = jsAttentionRef(
        qPrompt.subarray(t * heads * size, (t + 1) * heads * size),
        kWide.subarray(from * kvHeads * size),
        vWide.subarray(from * kvHeads * size),
        seen - 1 - from,
        heads,
        kvHeads,
        size,
        sinks,
      );
      expectedPrompt.set(slice, t * heads * size);
    }
    expect(
      promptAttentionOff(expectedPrompt, { q: qPrompt, keys, values, sinks }, { heads, kvHeads, size, tokens, pos, window: 3 }),
    ).toBeLessThan(1e-6);
  });
});
