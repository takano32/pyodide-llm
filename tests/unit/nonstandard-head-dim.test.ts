import { describe, expect, it } from "vitest";
import { flashShape } from "../../src/runtime/shaders/attention.ts";
import { flashVecShape } from "../../src/runtime/shaders/attentionvec.ts";

describe("T1188 non-standard head_dim GPU shape & explicit fallback", () => {
  it("auto-handles non-standard multiples of 4 (72, 112, 144, 320) in flashShape and flashVecShape", () => {
    for (const headSize of [72, 112, 144, 320]) {
      const tile = flashShape({
        headSize,
        half: true,
        subgroups: false,
        memory: 16384,
        threads: 256,
      });
      expect(tile.none).toBeUndefined();
      expect(tile.kvTile).toBeGreaterThanOrEqual(1);

      const vec = flashVecShape({
        headSize,
        subgroups: false,
        threads: 256,
      });
      expect(vec.none).toBeUndefined();
      expect(vec.dSplit).toBeGreaterThanOrEqual(1);
      expect(headSize % (vec.dSplit * 4)).toBe(0);
    }
  });

  it("explicitly falls back when head_dim is not a multiple of 4 (e.g. 70, 74, 110)", () => {
    for (const headSize of [70, 74, 110]) {
      const vec = flashVecShape({
        headSize,
        subgroups: false,
        threads: 256,
      });
      expect(vec.none).toBeDefined();
      expect(vec.none).toContain(String(headSize));
    }
  });

  it("explicitly falls back when oversized head_dim exceeds workgroup shared memory", () => {
    const tile = flashShape({
      headSize: 2048,
      half: false,
      subgroups: false,
      memory: 16384,
      threads: 256,
    });
    expect(tile.none).toBeDefined();
    expect(tile.none).toContain("workgroup");
  });
});
