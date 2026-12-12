import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function computeLlama4Window(params: {
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  pos: number;
  chunkSize: number;
  isNope: boolean;
  floorScale: number;
  attnScale: number;
  kvCacheLen: number;
}): { startPos: number; safePos: number; temp: number; maxKvAccessEnd: number } {
  const safeKvHeads = Math.max(params.nKvHeads, 1);
  const kvStride = safeKvHeads * params.headDim;
  const maxKvSlots = Math.floor(params.kvCacheLen / kvStride);
  const safePos = maxKvSlots > 0 ? Math.min(params.pos, maxKvSlots - 1) : 0;

  let temp = 1.0;
  let startPos = 0;
  if (params.isNope) {
    const safeFloor = Math.max(params.floorScale, 1.0);
    const bucket = Math.floor((safePos + 1) / safeFloor);
    temp = Math.log(bucket + 1) * params.attnScale + 1;
    startPos = 0;
  } else {
    const safeChunk = Math.max(params.chunkSize, 1);
    startPos = Math.floor(safePos / safeChunk) * safeChunk;
  }

  const maxKvAccessEnd = (safePos * safeKvHeads + (safeKvHeads - 1)) * params.headDim + params.headDim;
  return { startPos, safePos, temp, maxKvAccessEnd };
}

describe("T1061 llama4_attn.wgsl long-context (4K-16K) boundary index safety", () => {
  it("contains explicit buffer arrayLength and zero-divisor guards in WGSL", () => {
    const wgsl = WGSL_MODULES.llama4_attn;
    expect(wgsl).toContain("max(params.n_kv_heads, 1u)");
    expect(wgsl).toContain("max(params.chunk_size, 1u)");
    expect(wgsl).toContain("max(params.floor_scale, 1.0)");
    expect(wgsl).toContain("arrayLength(&k_cache)");
    expect(wgsl).toContain("arrayLength(&v_cache)");
    expect(wgsl).toContain("arrayLength(&out_buf)");
  });

  it("keeps chunked RoPE and global NoPE indices in-bounds across 4K, 8K, and 16K contexts", () => {
    const nHeads = 32;
    const nKvHeads = 8;
    const headDim = 128;
    const maxSeq = 16384;
    const kvCacheLen = maxSeq * nKvHeads * headDim;
    const chunkSize = 8192;

    const checkpoints = [0, 4095, 4096, 8191, 8192, 12287, 16383];
    let prevTemp = 0;
    for (const pos of checkpoints) {
      const rope = computeLlama4Window({
        nHeads,
        nKvHeads,
        headDim,
        pos,
        chunkSize,
        isNope: false,
        floorScale: 8192,
        attnScale: 0.1,
        kvCacheLen,
      });
      expect(rope.startPos).toBe(pos < 8192 ? 0 : 8192);
      expect(rope.safePos).toBe(pos);
      expect(rope.maxKvAccessEnd).toBeLessThanOrEqual(kvCacheLen);
      expect(rope.maxKvAccessEnd).toBeLessThan(0xffffffff);

      const nope = computeLlama4Window({
        nHeads,
        nKvHeads,
        headDim,
        pos,
        chunkSize,
        isNope: true,
        floorScale: 8192,
        attnScale: 0.1,
        kvCacheLen,
      });
      expect(nope.startPos).toBe(0);
      expect(Number.isFinite(nope.temp)).toBe(true);
      expect(nope.temp).toBeGreaterThanOrEqual(prevTemp);
      prevTemp = nope.temp;
    }
  });

  it("clamps oversized pos and guards degenerate zero parameters without NaN/OOB", () => {
    const kvCacheLen = 4096 * 8 * 128;
    const clamped = computeLlama4Window({
      nHeads: 32,
      nKvHeads: 8,
      headDim: 128,
      pos: 16383,
      chunkSize: 0,
      isNope: false,
      floorScale: 0,
      attnScale: 0.1,
      kvCacheLen,
    });
    expect(clamped.safePos).toBe(4095);
    expect(clamped.startPos).toBe(4095);
    expect(clamped.maxKvAccessEnd).toBeLessThanOrEqual(kvCacheLen);

    const zeroFloor = computeLlama4Window({
      nHeads: 32,
      nKvHeads: 0,
      headDim: 128,
      pos: 8192,
      chunkSize: 8192,
      isNope: true,
      floorScale: 0,
      attnScale: 0.1,
      kvCacheLen: 16384 * 128,
    });
    expect(Number.isFinite(zeroFloor.temp)).toBe(true);
    expect(zeroFloor.maxKvAccessEnd).toBeLessThanOrEqual(16384 * 128);
  });
});
