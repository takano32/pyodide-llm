import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { validateParallelResidualGpuTokens } from "../../src/runtime/gpu/tokenforms.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

describe("T1193: Parallel Residual GPU fused step ordering and safety guards", () => {
  it("allows sequential models and LayerNorm parallel-residual models without post-attention norm", () => {
    expect(() =>
      validateParallelResidualGpuTokens({ parallel: false, layerNorm: false, vectors: {} }),
    ).not.toThrow();
    expect(() =>
      validateParallelResidualGpuTokens({ parallel: false, layerNorm: false, vectors: { attentionPost: { at: 0, size: 64 } } }),
    ).not.toThrow();
    expect(() =>
      validateParallelResidualGpuTokens({ parallel: true, layerNorm: true, vectors: {} }),
    ).not.toThrow();
  });

  it("rejects RMSNorm parallel residual and post-attention-norm parallel residual on GPU tokens to prevent misordering or xb aliasing", () => {
    expect(() =>
      validateParallelResidualGpuTokens({ parallel: true, layerNorm: false, vectors: {} }),
    ).toThrow(/without LayerNorm/);
    expect(() =>
      validateParallelResidualGpuTokens({
        parallel: true,
        layerNorm: true,
        vectors: { attentionPost: { at: 128, size: 64 } },
      }),
    ).toThrow(/cannot share xb/);
  });

  it("enforces ffnNorm-before-o-projection ordering in GPU attention, block prefill, and token decode passes", () => {
    const gpuAttn = fs.readFileSync(path.join(ROOT, "src/runtime/gpu/attention.ts"), "utf8");
    const ffnNormIdx = gpuAttn.indexOf("...(plan.parallel ? ffnNorm : [])");
    const joiningOIdx = gpuAttn.indexOf("...joining(V.attentionPost, o,");
    expect(ffnNormIdx).toBeGreaterThan(0);
    expect(joiningOIdx).toBeGreaterThan(ffnNormIdx);

    const gpuBlock = fs.readFileSync(path.join(ROOT, "src/runtime/gpu/block.ts"), "utf8");
    expect(gpuBlock).toContain("const ffnInput = plan.parallel ? buffer(m, B * plan.dim * 4) : xb;");
    expect(gpuBlock).toContain("if (!plan.parallel) dispatch(pass, norm, layer.ffnNorm");

    const gpuTokenRun = fs.readFileSync(path.join(ROOT, "src/runtime/gpu/tokenrun.ts"), "utf8");
    expect(gpuTokenRun).toContain("...(plan.parallel ? [] : ffn.norm)");
  });
});
