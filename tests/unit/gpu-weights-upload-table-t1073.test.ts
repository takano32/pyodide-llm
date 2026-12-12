import { describe, expect, it } from "vitest";
import { PACKINGS } from "../../src/runtime/gpu/packings.ts";
import { PACKING_UPLOAD_TABLE, planPackingUploadSlice } from "../../src/runtime/gpu/weights.ts";
import type { GpuPacking } from "../../src/runtime/contracts/gpu/protocol.ts";

describe("T1073: table-driven quantization upload dispatch in gpu/weights.ts", () => {
  const allPackings = Object.keys(PACKINGS) as GpuPacking[];

  it("covers every GpuPacking in PACKINGS with matching ways, grid, and widener flags", () => {
    expect(Object.keys(PACKING_UPLOAD_TABLE).sort()).toEqual([...allPackings].sort());
    for (const packing of allPackings) {
      const held = PACKINGS[packing];
      const spec = PACKING_UPLOAD_TABLE[packing];
      expect(spec.packing).toBe(packing);
      expect(spec.valuesWay).toBe(held.up);
      expect(spec.scalesWay).toBe(held.scaleUp);
      expect(spec.hasSeparateScales).toBe(held.scale > 0);
      expect(spec.usesCodebookGrid).toBe(held.grid);
      expect(spec.needsWidener).toBe(held.up === "widen");
    }
  });

  it("computes exact stored vs GPU byte slices for native and superblock packings", () => {
    // int8: 256 cols, rows 4..12 (8 rows)
    const s8 = planPackingUploadSlice("int8", 256, 4, 8, 1000, 5000);
    expect(s8).toEqual({
      gpuValueBytes: 8 * 256,
      gpuScaleBytes: 8 * 8 * 4,
      storedValuesOffset: 1000 + 4 * 256,
      storedValuesBytes: 8 * 256,
      storedScalesOffset: 5000 + 4 * 8 * 4,
      storedScalesBytes: 8 * 8 * 4,
    });

    // int6: stored 3/4 bytes widened to int8 on GPU
    const s6 = planPackingUploadSlice("int6", 256, 4, 8, 1000, 5000);
    expect(s6.gpuValueBytes).toBe(8 * 256);
    expect(s6.storedValuesBytes).toBe(8 * 192);
    expect(s6.storedValuesOffset).toBe(1000 + 4 * 192);
    expect(PACKING_UPLOAD_TABLE.int6.needsWidener).toBe(true);

    // binary: stored n/8 bytes spread to ternary n/4 bytes on GPU, float16 scales widened to float32
    const sBin = planPackingUploadSlice("binary", 256, 4, 8, 1000, 5000);
    expect(sBin.gpuValueBytes).toBe(8 * 64);
    expect(sBin.storedValuesBytes).toBe(8 * 32);
    expect(sBin.gpuScaleBytes).toBe(8 * 2 * 4);
    expect(sBin.storedScalesBytes).toBe(8 * 2 * 2);
    expect(PACKING_UPLOAD_TABLE.binary.valuesWay).toBe("spread");
    expect(PACKING_UPLOAD_TABLE.binary.scalesWay).toBe("halves");

    // Q4_K: embedded scales (0 separate scale bytes)
    const sQ4 = planPackingUploadSlice("Q4_K", 256, 2, 4, 1000, 0);
    expect(sQ4.gpuValueBytes).toBe(4 * 144);
    expect(sQ4.storedValuesBytes).toBe(4 * 144);
    expect(sQ4.gpuScaleBytes).toBe(0);
    expect(sQ4.storedScalesBytes).toBe(0);
    expect(PACKING_UPLOAD_TABLE.Q4_K.hasSeparateScales).toBe(false);

    // IQ2_XXS: embedded scales + codebook grid
    expect(PACKING_UPLOAD_TABLE.IQ2_XXS.usesCodebookGrid).toBe(true);
    expect(PACKING_UPLOAD_TABLE.IQ2_XXS.hasSeparateScales).toBe(false);
  });
});
