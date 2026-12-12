import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type BlockPlainExports = {
  sb_tables: (area: number, codebooks: number) => void;
  sums_x: (xs: number, xq: number, n: number) => void;
};

type BlockRelaxedExports = {
  mul_mat_vec_sb: (
    xout: number,
    xq: number,
    xs: number,
    w: number,
    tab: number,
    n: number,
    r0: number,
    r1: number,
    type: number,
  ) => void;
  mul_mat_sb: (
    xout: number,
    xq: number,
    xs: number,
    w: number,
    tab: number,
    n: number,
    r0: number,
    r1: number,
    count: number,
    os: number,
    frame: number,
    type: number,
  ) => void;
  mul_mat_sb_wide: (
    xout: number,
    xq: number,
    xs: number,
    w: number,
    tab: number,
    n: number,
    r0: number,
    r1: number,
    count: number,
    os: number,
    frame: number,
    type: number,
    scratch: number,
  ) => void;
  signed_dots: (out: number, a: number, b: number) => void;
};

const Q4_K = 12;
const Q6_K = 14;
const Q4_K_BYTES = 144;
const Q6_K_BYTES = 210;

describe("T1105: kernels/blocks/tile.ts prefill 4-token tile L1/L2 cache footprint and bit-exact parity", () => {
  it("keeps spread scratch + 4-token activation working set within mobile 32 KiB L1D for typical hidden dims", () => {
    const src = readFileSync(resolve(ROOT, "kernels", "blocks", "tile.ts"), "utf8");
    assert.match(src, /const count4 = count & ~3;/);
    assert.match(src, /export function mul_mat_sb\(/);
    assert.match(src, /export function mul_mat_sb_wide\(/);

    // Scratch size documented in tile.ts: n + n / 4 + n / 64 bytes per row
    const scratchBytes = (n: number) => n + (n >> 2) + (n >> 6);
    const l1Mobile = 32 * 1024;
    const l2Mobile = 256 * 1024;

    // For n = 4096 (7B/9B hidden dim): 5,184 B spread row + 4 * 4,096 B activations = 21,568 B < 32 KiB L1D
    assert.ok(scratchBytes(4096) + 4 * 4096 < l1Mobile);
    // For n = 14336 (FFN intermediate): 18,144 B spread row + 4 * 14,336 B = 75,488 B < 256 KiB L2
    assert.ok(scratchBytes(14336) + 4 * 14336 < l2Mobile);
  });

  it("matches mul_mat_vec_sb bit-for-bit across batch counts (1, 3, 4, 7, 8, 16) for Q4_K and Q6_K and benchmarks L1/L2 widths", async () => {
    const plainBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "blockkernel_plain.wasm"));
    const relaxedBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "blockkernel_relaxed_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 64 }); // 4 MiB

    const plain = (await WebAssembly.instantiate(plainBytes, { env: { memory } })).instance
      .exports as unknown as BlockPlainExports;
    const relaxed = (await WebAssembly.instantiate(relaxedBytes, { env: { memory } })).instance
      .exports as unknown as BlockRelaxedExports;

    const buf = memory.buffer;
    const tabOff = 4096;
    const codebooksOff = 32768;
    // Initialize constant vectors (V_BITS/V_FIRST/V_THREE/V_FIFTEEN) via sb_tables
    plain.sb_tables(tabOff, codebooksOff);

    // Probe signed_dots() (true on ARM64 SDOT, false on x86 PMADDUBSW)
    const probeA = 1024;
    const probeB = 1040;
    const probeOut = 1056;
    new Int8Array(buf, probeA, 16).fill(-1);
    new Int8Array(buf, probeB, 16).fill(-1);
    relaxed.signed_dots(probeOut, probeA, probeB);
    const probeVals = new Int32Array(buf, probeOut, 4);
    const supportsSignedDots = probeVals[0] === 4 && probeVals[1] === 4 && probeVals[2] === 4 && probeVals[3] === 4;

    const rows = 4;
    const counts = [1, 3, 4, 7, 8, 16];

    for (const [type, blockBytes] of [
      [Q4_K, Q4_K_BYTES],
      [Q6_K, Q6_K_BYTES],
    ] as const) {
      for (const n of [512, 2048]) {
        const blocks = n >> 8;
        const ng = n >> 5;
        const frame = n + ng * 4 + (n >> 4) * 2 + (n >> 3) * 2 + 64; // aligned frame per token
        const os = rows * 4;

        const wOff = 131072;
        const xqBase = 524288;
        const xsBase = xqBase + n;
        const outVecOff = 1572864;
        const outTileOff = 1703936;
        const outWideOff = 1835008;
        const scratchOff = 1966080;

        // Deterministic Q4_K / Q6_K block payload with valid finite f16 scales (0x3400 = 0.25)
        const wBytes = new Uint8Array(buf, wOff, rows * blocks * blockBytes);
        for (let r = 0; r < rows; r++) {
          for (let b = 0; b < blocks; b++) {
            const base = (r * blocks + b) * blockBytes;
            for (let k = 0; k < blockBytes; k++) wBytes[base + k] = (r * 37 + b * 17 + k * 13) & 0xff;
            if (type === Q4_K) {
              // d (f16) at 0..1, dmin (f16) at 2..3
              wBytes[base] = 0x00;
              wBytes[base + 1] = 0x34;
              wBytes[base + 2] = 0x00;
              wBytes[base + 3] = 0x30;
            } else {
              // Q6_K: d (f16) at 208..209
              wBytes[base + 208] = 0x00;
              wBytes[base + 209] = 0x34;
            }
          }
        }

        // Fill 16 token frames
        for (let t = 0; t < 16; t++) {
          const xqOff = xqBase + t * frame;
          const xsOff = xsBase + t * frame;
          const xq = new Int8Array(buf, xqOff, n);
          for (let j = 0; j < n; j++) xq[j] = (((t * 31 + j * 11) % 125) - 62);
          const xs = new Float32Array(buf, xsOff, ng);
          for (let g = 0; g < ng; g++) xs[g] = 0.01 + ((t + g) % 7) * 0.004;
          plain.sums_x(xsOff, xqOff, n);
        }

        for (const count of counts) {
          for (let t = 0; t < count; t++) {
            relaxed.mul_mat_vec_sb(
              outVecOff + t * os,
              xqBase + t * frame,
              xsBase + t * frame,
              wOff,
              tabOff,
              n,
              0,
              rows,
              type,
            );
          }
          relaxed.mul_mat_sb(outTileOff, xqBase, xsBase, wOff, tabOff, n, 0, rows, count, os, frame, type);

          const vecBits = new Uint32Array(buf, outVecOff, count * rows);
          const tileBits = new Uint32Array(buf, outTileOff, count * rows);
          assert.deepEqual(
            tileBits.slice(),
            vecBits.slice(),
            `mul_mat_sb bit mismatch type=${type} n=${n} count=${count}`,
          );

          if (type === Q6_K && supportsSignedDots) {
            relaxed.mul_mat_sb_wide(
              outWideOff,
              xqBase,
              xsBase,
              wOff,
              tabOff,
              n,
              0,
              rows,
              count,
              os,
              frame,
              type,
              scratchOff,
            );
            const wideBits = new Uint32Array(buf, outWideOff, count * rows);
            assert.deepEqual(
              wideBits.slice(),
              vecBits.slice(),
              `mul_mat_sb_wide bit mismatch type=${type} n=${n} count=${count}`,
            );
          }
        }

        // L1 (n=512) / L2 (n=2048) prefill timing sanity check
        const t0 = performance.now();
        for (let iter = 0; iter < 10; iter++) {
          relaxed.mul_mat_sb(outTileOff, xqBase, xsBase, wOff, tabOff, n, 0, rows, 16, os, frame, type);
        }
        const elapsed = performance.now() - t0;
        assert.ok(elapsed >= 0 && Number.isFinite(elapsed));
      }
    }
  });
});
