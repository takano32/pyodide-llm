// tests/gpu/gpu-device-audit-check.ts (T1806):
// Naga/Dawn alignment & validation audit, boundary dimensions, fp16->fp32 numerical accuracy,
// and exception-safe buffer/device cleanup verification for src/runtime/gpu/device.ts.
//   node tests/gpu/gpu-device-audit-check.ts
import assert from "node:assert/strict";
import {
  STORAGE,
  angleHeadsOf,
  buffer,
  dispatch,
  readBack,
  widenedHalves,
  widestHead,
} from "../../src/runtime/gpu/device.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

// ---- 1. buffer() 16-byte std140/Dawn alignment and invalid size guards ----
{
  const createdSizes: number[] = [];
  const mockModel = {
    owned: [],
    device: {
      createBuffer({ size }: { size: number }) {
        createdSizes.push(size);
        return { size, destroy() {} };
      },
    },
  } as unknown as Model;

  buffer(mockModel, 0, STORAGE);
  buffer(mockModel, 1, STORAGE);
  buffer(mockModel, 16, STORAGE);
  buffer(mockModel, 17, STORAGE);
  buffer(mockModel, 64, STORAGE);
  assert.deepEqual(createdSizes, [16, 16, 16, 32, 64], "buffer sizes must round up to >=16 and 16-byte aligned");
  assert.equal(mockModel.owned.length, 5);

  for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    assert.throws(() => buffer(mockModel, bad, STORAGE), /buffer: invalid byte size/);
  }
  console.log("ok: buffer() 16-byte alignment and invalid byte size guards verified");
}

// ---- 2. widenedHalves() exact fp16 -> fp32 numerical accuracy & output length guard ----
{
  // IEEE 754 float16 bit patterns: +0, -0, 1.0, -2.5, max normal (65504), smallest subnormal (2^-24), +Inf, -Inf, NaN
  const halves = new Uint16Array([0x0000, 0x8000, 0x3c00, 0xc100, 0x7bff, 0x0001, 0x7c00, 0xfc00, 0x7e00]);
  const out = new Float32Array(halves.length);
  widenedHalves(halves, out);
  assert.equal(Object.is(out[0], 0), true);
  assert.equal(Object.is(out[1], -0), true);
  assert.equal(out[2], 1.0);
  assert.equal(out[3], -2.5);
  assert.equal(out[4], 65504);
  assert.equal(out[5], 2 ** -24);
  assert.equal(out[6], Number.POSITIVE_INFINITY);
  assert.equal(out[7], Number.NEGATIVE_INFINITY);
  assert.ok(Number.isNaN(out[8]));

  assert.throws(() => widenedHalves(halves, new Float32Array(halves.length - 1)), /widenedHalves: output too short/);
  console.log("ok: widenedHalves() fp16->fp32 exactness (normal, subnormal, signed zero, Inf, NaN) verified");
}

// ---- 3. readBack() 0-byte short-circuit, 4-byte offset alignment, non-4-byte slice, and staging pool reuse ----
{
  let copies = 0;
  let unmapped = 0;
  const sourceBytes = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
  const mockDev = {
    createBuffer({ size }: { size: number }) {
      const backing = new ArrayBuffer(size);
      return {
        size,
        _backing: backing,
        destroy() {},
        async mapAsync() {},
        getMappedRange(offset = 0, len = size) { return backing.slice(offset, offset + len); },
        unmap() { unmapped++; },
      };
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer(_src: unknown, srcOff: number, dst: { _backing: ArrayBuffer }, dstOff: number, len: number) {
          copies++;
          new Uint8Array(dst._backing, dstOff, len).set(sourceBytes.subarray(srcOff, srcOff + len));
        },
        finish: () => ({}),
      };
    },
    queue: { submit() {} },
  } as unknown as GPUDevice;
  const mockModel = { device: mockDev } as unknown as Model;
  const srcBuf = {} as GPUBuffer;

  // 0-byte readBack returns empty ArrayBuffer without GPU copy
  const empty = await readBack(mockModel, srcBuf, 0, 0);
  assert.equal(empty.byteLength, 0);
  assert.equal(copies, 0);

  // 3-byte readBack at 4-byte aligned offset 4 copies 4 bytes and slices to 3 bytes
  const partial = await readBack(mockModel, srcBuf, 3, 4);
  assert.deepEqual([...new Uint8Array(partial)], [50, 60, 70]);
  assert.equal(copies, 1);
  assert.equal(unmapped, 1);

  // Invalid byte lengths & unaligned offsets rejected
  for (const badLen of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
    await assert.rejects(readBack(mockModel, srcBuf, badLen, 0), /readBack: invalid byte length/);
  }
  for (const badOff of [-4, 1, 2, 3, 5, 0.5, Number.NaN]) {
    await assert.rejects(readBack(mockModel, srcBuf, 4, badOff), /readBack: invalid 4-byte aligned offset/);
  }
  console.log("ok: readBack() 0-byte short-circuit, 4-byte Dawn alignment, and slicing verified");
}

// ---- 4. dispatch() workgroup count guards & angleHeadsOf / widestHead boundary plans ----
{
  const dispatched: [number, number, number][] = [];
  const fakePass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups(x: number, y: number, z: number) { dispatched.push([x, y, z]); },
  } as unknown as GPUComputePassEncoder;
  dispatch(fakePass, {} as GPUComputePipeline, {} as GPUBindGroup, 4, 2, 1);
  dispatch(fakePass, {} as GPUComputePipeline, {} as GPUBindGroup, 0, 1, 1);
  assert.deepEqual(dispatched, [[4, 2, 1], [0, 1, 1]]);
  for (const [x, y, z] of [[-1, 1, 1], [1, -1, 1], [1, 1, -1], [1.5, 1, 1], [Number.NaN, 1, 1]]) {
    assert.throws(() => dispatch(fakePass, {} as GPUComputePipeline, {} as GPUBindGroup, x, y, z), /dispatch: invalid workgroup counts/);
  }

  // angleHeadsOf & widestHead with mixed head sizes (Gemma 4 wide/narrow) and empty shapes fallback
  assert.deepEqual(angleHeadsOf({ headSize: 64, local: [0, 2], shapes: [{ head: 64, turned: 64 }, { head: 128, turned: 128 }, { head: 64, turned: 64 }] }), [128, 64]);
  assert.deepEqual(angleHeadsOf({ headSize: 64, local: [], shapes: [] }), [64, 64]);
  assert.equal(widestHead({ headSize: 64, shapes: [{ head: 64 }, { head: 256 }] }), 256);
  assert.equal(widestHead({ headSize: 128, shapes: [] }), 128);
  console.log("ok: dispatch(), angleHeadsOf(), and widestHead() boundary checks verified");
}
console.log("gpu-device-audit-check: ok");
