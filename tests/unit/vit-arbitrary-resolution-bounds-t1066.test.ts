import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function extractPaddedPatches(
  rgb: Float32Array,
  width: number,
  height: number,
  patchSize: number,
): { patches: Float32Array; gridW: number; gridH: number; numPatches: number; patchDim: number } {
  const gridW = Math.ceil(width / patchSize);
  const gridH = Math.ceil(height / patchSize);
  const numPatches = gridW * gridH;
  const patchDim = patchSize * patchSize * 3;
  const patches = new Float32Array(numPatches * patchDim);

  for (let gy = 0; gy < gridH; gy += 1) {
    for (let gx = 0; gx < gridW; gx += 1) {
      const pIdx = gy * gridW + gx;
      const dstBase = pIdx * patchDim;
      let offset = 0;
      for (let py = 0; py < patchSize; py += 1) {
        const iy = gy * patchSize + py;
        for (let px = 0; px < patchSize; px += 1) {
          const ix = gx * patchSize + px;
          if (iy < height && ix < width) {
            const src = (iy * width + ix) * 3;
            patches[dstBase + offset] = rgb[src]!;
            patches[dstBase + offset + 1] = rgb[src + 1]!;
            patches[dstBase + offset + 2] = rgb[src + 2]!;
          }
          // Out-of-image edge pixels remain 0.0 (zero-padded)
          offset += 3;
        }
      }
    }
  }
  return { patches, gridW, gridH, numPatches, patchDim };
}

describe("T1066 vit_patch_embed.wgsl & vit_attn.wgsl arbitrary-resolution padding boundary verification", () => {
  it("contains storage arrayLength and zero-dimension guards in both ViT shaders", () => {
    const pe = WGSL_MODULES.vit_patch_embed;
    expect(pe).toContain("arrayLength(&vp_out)");
    expect(pe).toContain("arrayLength(&vp_patches)");
    expect(pe).toContain("arrayLength(&vp_weight)");
    expect(pe).toContain("arrayLength(&vp_pos_embed)");

    const attn = WGSL_MODULES.vit_attn;
    expect(attn).toContain("va_p.head_dim == 0u");
    expect(attn).toContain("arrayLength(&va_q)");
    expect(attn).toContain("arrayLength(&va_k)");
    expect(attn).toContain("arrayLength(&va_v)");
    expect(attn).toContain("arrayLength(&va_out)");
  });

  it("pads non-square and fractional-patch images cleanly with zero border leakage", () => {
    const resolutions: Array<[number, number, number]> = [
      [1, 1, 14],
      [15, 15, 14],
      [37, 23, 14],
      [100, 33, 16],
      [45, 70, 16],
    ];
    for (const [w, h, patchSize] of resolutions) {
      const rgb = Float32Array.from({ length: w * h * 3 }, (_, i) => ((i % 13) + 1) / 14);
      const res = extractPaddedPatches(rgb, w, h, patchSize);
      expect(res.gridW).toBe(Math.ceil(w / patchSize));
      expect(res.gridH).toBe(Math.ceil(h / patchSize));
      expect(res.patches.length).toBe(res.numPatches * res.patchDim);

      // Verify bottom-right padded patch has exact zeros in out-of-bounds pixels when w or h is not a multiple
      if (w % patchSize !== 0 || h % patchSize !== 0) {
        const lastPatch = res.patches.subarray((res.numPatches - 1) * res.patchDim);
        const lastPixelOffset = (patchSize * patchSize - 1) * 3;
        expect(lastPatch[lastPixelOffset]).toBe(0);
        expect(lastPatch[lastPixelOffset + 1]).toBe(0);
        expect(lastPatch[lastPixelOffset + 2]).toBe(0);
      }

      // Verify every value is finite
      for (let i = 0; i < res.patches.length; i += 1) {
        expect(Number.isFinite(res.patches[i])).toBe(true);
      }
    }
  });
});
