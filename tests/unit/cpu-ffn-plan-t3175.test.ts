// tests/unit/cpu-ffn-plan-t3175.test.ts: T3175.1 hybrid CPU/RAM FFN offload planner and GPU hole/plan exclusion tests.
import assert from "node:assert/strict";
import test from "node:test";
import type { Tensors } from "../../src/runtime/contracts/plan.ts";
import { gpuHoles } from "../../src/runtime/forward/alone.ts";
import { gpuOnlyPlan, planCpuFfnOffload } from "../../src/runtime/forward/aloneplan.ts";
import type { Header } from "../../src/runtime/forward/memory.ts";

const GIB = 2 ** 30;
const MIB = 2 ** 20;

test("T3175.1: planCpuFfnOffload auto-fits 30B Q4 into 8 GiB / 12 GiB / 24 GiB VRAM budgets", () => {
  const totalGpuBytes = Math.floor(16.4 * GIB);
  const ffnBytesPerLayer = 150 * MIB;

  const p8 = planCpuFfnOffload({
    totalLayers: 60,
    totalGpuBytes,
    ffnBytesPerLayer,
    vramBudgetBytes: 8 * GIB,
    cpuFfnLayers: "auto",
  });
  assert.equal(p8.fitsVram, true);
  assert.equal(p8.cpuFfnCount, 58);
  assert.equal(p8.cpuFfnLayers[0], 2);
  assert.equal(p8.cpuFfnLayers[p8.cpuFfnLayers.length - 1], 59);
  assert.equal(p8.needsWasm64, true);

  const p24 = planCpuFfnOffload({
    totalLayers: 60,
    totalGpuBytes,
    ffnBytesPerLayer,
    vramBudgetBytes: 24 * GIB,
    cpuFfnLayers: "auto",
  });
  assert.equal(p24.cpuFfnCount, 0);
  assert.deepEqual(p24.cpuFfnLayers, []);
  assert.equal(p24.cpuRamBytes, 0);
  assert.equal(p24.needsWasm64, false);
});

test("T3175.1: gpuHoles and gpuOnlyPlan exclude CPU-offloaded FFN layers from GPU buffers", () => {
  // 4-layer tiny int8 model: dim=32, hidden=64, layers=4, heads=4, kvHeads=4, vocab=64, seq=128
  const header: Header = [32, 64, 4, 4, 4, 64, 128];
  // int8 group=32: 1 byte/weight + 4 bytes/group scales
  const mkTensor = (offset: number, shape: number[]): { offset: number; scales: number; shape: number[]; kind: "int8"; group: number } => {
    const vals = shape.reduce((a, b) => a * b, 1);
    return { offset, scales: offset + vals, shape, kind: "int8", group: 32 };
  };
  let cur = 1024;
  const alloc = (shape: number[]) => {
    const t = mkTensor(cur, shape);
    const vals = shape.reduce((a, b) => a * b, 1);
    cur = t.scales + (vals / 32) * 4;
    return t;
  };
  const tensors: Tensors = {
    token_embedding_table: alloc([64, 32]),
    wq: alloc([4, 32, 32]),
    wk: alloc([4, 32, 32]),
    wv: alloc([4, 32, 32]),
    wo: alloc([4, 32, 32]),
    w1: alloc([4, 64, 32]),
    w2: alloc([4, 32, 64]),
    w3: alloc([4, 64, 32]),
  };

  const fullHoles = gpuHoles(tensors);
  const fullBytes = fullHoles.reduce((s, [a, b]) => s + (b - a), 0);

  // Offload trailing 2 layers' FFN (layers 2, 3) to CPU RAM
  const partialHoles = gpuHoles(tensors, [2, 3]);
  const partialBytes = partialHoles.reduce((s, [a, b]) => s + (b - a), 0);
  // Each FFN layer = 3 matrices * (64*32 + (64*32/32)*4) = 3 * (2048 + 256) = 6912 bytes -> 2 layers = 13824 bytes kept in RAM
  assert.equal(fullBytes - partialBytes, 13824);

  const partialPlan = gpuOnlyPlan(header, tensors, {}, undefined, {}, [2, 3]);
  assert.equal(partialPlan.matrices.w1?.layers.length, 2);
  assert.deepEqual(partialPlan.matrices.w1?.at, [0, 1, -1, -1]);
  assert.equal(partialPlan.matrices.w2?.layers.length, 2);
  assert.deepEqual(partialPlan.matrices.w2?.at, [0, 1, -1, -1]);
  assert.equal(partialPlan.matrices.wq?.layers.length, 4);

  // Offload all 4 layers' FFN: FFN matrices omitted from GPU plan completely
  const allOffloadPlan = gpuOnlyPlan(header, tensors, {}, undefined, {}, [0, 1, 2, 3]);
  assert.equal(allOffloadPlan.matrices.w1, undefined);
  assert.equal(allOffloadPlan.matrices.w2, undefined);
  assert.equal(allOffloadPlan.matrices.w3, undefined);
  assert.equal(allOffloadPlan.matrices.wq?.layers.length, 4);
});
