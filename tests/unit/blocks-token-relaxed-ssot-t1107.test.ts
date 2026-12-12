import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type SbExports = {
  sb_tables?: (area: number, codebooks: number) => void;
  sums_x?: (xs: number, xq: number, n: number) => void;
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
};

const ALL_SUPERBLOCK_TYPES = [
  "IQ2_XXS",
  "IQ3_S",
  "IQ2_XS",
  "IQ2_S",
  "IQ3_XXS",
  "IQ1_M",
  "IQ1_S",
  "Q2_K",
  "IQ4_XS",
  "Q3_K",
  "Q4_K",
  "Q5_K",
  "Q6_K",
] as const;

describe("T1107: kernels/blocks/token.ts & token_relaxed.ts shared generic SSOT and plain/relaxed parity", () => {
  it("enforces token_relaxed.ts delegates strictly to rowsOf<Relaxed> and matches all 13 superblock types in token.ts & tile.ts", () => {
    const tokenSrc = readFileSync(resolve(ROOT, "kernels", "blocks", "token.ts"), "utf8");
    const relaxedSrc = readFileSync(resolve(ROOT, "kernels", "blocks", "token_relaxed.ts"), "utf8");
    const tileSrc = readFileSync(resolve(ROOT, "kernels", "blocks", "tile.ts"), "utf8");

    assert.match(relaxedSrc, /import \{ rowsOf, Relaxed \} from "\.\/token";/);
    assert.match(relaxedSrc, /rowsOf<Relaxed>\(xout, xq, xs, w, tab, n, r0, r1, type\);/);
    assert.doesNotMatch(relaxedSrc, /\bfor\s*\(/, "token_relaxed.ts must not duplicate loops from token.ts");

    for (const kind of ALL_SUPERBLOCK_TYPES) {
      assert.match(tokenSrc, new RegExp(`kind == ${kind}\\b`), `token.ts missing dispatch for ${kind}`);
      assert.match(tileSrc, new RegExp(`kind == ${kind}\\b`), `tile.ts missing dispatch for ${kind}`);
    }
  });

  it("produces bit-exact outputs between blockkernel_plain.wasm and blockkernel_relaxed_plain.wasm across K-quant superblocks", async () => {
    const plainBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "blockkernel_plain.wasm"));
    const relaxedBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "blockkernel_relaxed_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 16 });

    const plain = (await WebAssembly.instantiate(plainBytes, { env: { memory } })).instance
      .exports as unknown as SbExports;
    const relaxed = (await WebAssembly.instantiate(relaxedBytes, { env: { memory } })).instance
      .exports as unknown as SbExports;

    const buf = memory.buffer;
    const tabOff = 4096;
    const codebooksOff = 32768;
    plain.sb_tables?.(tabOff, codebooksOff);

    const n = 512;
    const blocks = n >> 8;
    const ng = n >> 5;
    const rows = 4;

    const xqOff = 65536;
    const xsOff = 81920;
    const wOff = 131072;
    const outPlainOff = 262144;
    const outRelaxedOff = 270336;

    const xq = new Int8Array(buf, xqOff, n);
    for (let j = 0; j < n; j++) xq[j] = ((j * 23 + 5) % 125) - 62;
    const xs = new Float32Array(buf, xsOff, ng);
    for (let g = 0; g < ng; g++) xs[g] = 0.015 + (g % 5) * 0.003;
    plain.sums_x?.(xsOff, xqOff, n);

    // [ggml type id, bytes per 256-weight block, f16 scale byte offsets]
    const specs: Array<[number, number, number[]]> = [
      [10, 84, [80, 82]], // Q2_K
      [11, 110, [108]], // Q3_K
      [12, 144, [0, 2]], // Q4_K
      [13, 176, [0, 2]], // Q5_K
      [14, 210, [208]], // Q6_K
      [23, 136, [0]], // IQ4_XS
    ];

    for (const [type, blockBytes, scaleOffsets] of specs) {
      const wBytes = new Uint8Array(buf, wOff, rows * blocks * blockBytes);
      for (let r = 0; r < rows; r++) {
        for (let b = 0; b < blocks; b++) {
          const base = (r * blocks + b) * blockBytes;
          for (let k = 0; k < blockBytes; k++) wBytes[base + k] = (r * 41 + b * 19 + k * 7) & 0xff;
          for (const sOff of scaleOffsets) {
            wBytes[base + sOff] = 0x00;
            wBytes[base + sOff + 1] = 0x34; // 0.25 in f16
          }
        }
      }

      plain.mul_mat_vec_sb(outPlainOff, xqOff, xsOff, wOff, tabOff, n, 0, rows, type);
      relaxed.mul_mat_vec_sb(outRelaxedOff, xqOff, xsOff, wOff, tabOff, n, 0, rows, type);

      const pBits = new Uint32Array(buf, outPlainOff, rows).slice();
      const rBits = new Uint32Array(buf, outRelaxedOff, rows).slice();
      assert.deepEqual(rBits, pBits, `plain vs relaxed mul_mat_vec_sb bit mismatch for type=${type}`);
    }
  });
});
