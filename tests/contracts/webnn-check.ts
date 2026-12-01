import assert from "node:assert/strict";
import { hasWebNN, probeWebNN, webnnMatmul, type MLContextLike, type MLGraphBuilderLike, type MLGraphLike } from "../../src/runtime/webnn.ts";

assert.equal(hasWebNN({}), false);
assert.deepEqual(await probeWebNN({}), { available: false, devices: [] });

// Stand-in WebNN navigator + MLGraphBuilder computing real float32 matmul
const fakeNav = {
  ml: {
    async createContext(opts?: { deviceType?: string }): Promise<MLContextLike> {
      if (opts?.deviceType === "npu") throw new Error("no NPU");
      return {
        async compute(graph: MLGraphLike, inputs: Record<string, Float32Array>, outputs: Record<string, Float32Array>) {
          const { m, k, n } = graph as { m: number; k: number; n: number };
          const { a, b } = inputs;
          const { y } = outputs;
          for (let i = 0; i < m; i++) {
            for (let j = 0; j < n; j++) {
              let sum = 0;
              for (let p = 0; p < k; p++) sum += a[i * k + p] * b[p * n + j];
              y[i * n + j] = sum;
            }
          }
        },
      };
    },
  },
};

assert.equal(hasWebNN(fakeNav), true);
const probe = await probeWebNN(fakeNav);
assert.deepEqual(probe, { available: true, devices: ["gpu", "cpu"] });

class FakeBuilder implements MLGraphBuilderLike {
  shapes = new Map<string, number[]>();
  constructor(_ctx: MLContextLike) {}
  input(name: string, desc: { dataType: string; shape: number[] }) {
    this.shapes.set(name, desc.shape);
    return { shape: desc.shape, dataType: desc.dataType };
  }
  matmul(a: { shape?: number[] }, b: { shape?: number[] }) {
    return { shape: [a.shape![0], b.shape![1]], dataType: "float32" };
  }
  async build() {
    const aShape = this.shapes.get("a")!;
    const bShape = this.shapes.get("b")!;
    return { m: aShape[0], k: aShape[1], n: bShape[1] };
  }
}

const ctx = await fakeNav.ml.createContext({ deviceType: "gpu" });
const y = await webnnMatmul(ctx, FakeBuilder, new Float32Array([1, 2, 3, 4, 5, 6]), new Float32Array([7, 8, 9, 10, 11, 12]), 2, 3, 2);
assert.deepEqual([...y], [58, 64, 139, 154]);
console.log("webnn-check: ok");
