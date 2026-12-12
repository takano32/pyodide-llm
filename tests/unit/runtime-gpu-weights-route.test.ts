// tests/unit/runtime-gpu-weights-route.test.ts (T1826):
// WebGPU alignment, boundary, >2 GiB offset safety, error handling, and partial-buffer cleanup tests for gpu/weights-route.ts.
import { describe, expect, it } from "vitest";
import type { Model, Open } from "../../src/runtime/gpu/device.ts";
import { spreadBits } from "../../src/runtime/gpu/packings.ts";
import { clearPartial, type Route, routed, UPLOADS, unwritten, type Widen } from "../../src/runtime/gpu/weights-route.ts";

interface WriteRecord {
  buffer: GPUBuffer;
  bufferOffset: number;
  byteLength: number;
}

function isGpuBuffer(obj: Record<string, unknown>): obj is GPUBuffer {
  return typeof obj === "object" && obj !== null;
}

function isOpenModel(obj: Record<string, unknown>): obj is Open & Model {
  return typeof obj === "object" && obj !== null;
}

function makeMockBuffer(size: number, label = "buf"): { buffer: GPUBuffer; data: Uint8Array } {
  const data = new Uint8Array(size);
  const raw: Record<string, unknown> = {
    label,
    size,
    usage: 0,
    mapState: "unmapped",
    destroy() {},
  };
  if (!isGpuBuffer(raw)) throw new Error("invalid mock GPUBuffer");
  return { buffer: raw, data };
}

function makeMockModel(
  buffers: Map<GPUBuffer, Uint8Array>,
  routes: Route[] | null,
  options?: { failWrite?: boolean },
): { model: Open & Model; writes: WriteRecord[] } {
  const writes: WriteRecord[] = [];
  const partial = new Map<GPUBuffer, Map<number, { bytes: Uint8Array; there: number }>>();
  const writeBuffer = (
    target: GPUBuffer,
    bufferOffset: number,
    src: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void => {
    if (options?.failWrite) throw new Error("GPU device lost during writeBuffer");
    const view = ArrayBuffer.isView(src)
      ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength)
      : new Uint8Array(src);
    const start = dataOffset ?? 0;
    const len = size ?? view.byteLength - start;
    // WebGPU spec (Dawn / naga): bufferOffset and byte size must be 4-byte aligned
    expect(bufferOffset % 4).toBe(0);
    expect(len % 4).toBe(0);
    const dest = buffers.get(target);
    if (!dest) throw new Error("unknown mock GPUBuffer");
    dest.set(view.subarray(start, start + len), bufferOffset);
    writes.push({ buffer: target, bufferOffset, byteLength: len });
  };

  const raw: Record<string, unknown> = {
    device: { queue: { writeBuffer } },
    weights: { routes, partial },
  };
  if (!isOpenModel(raw)) throw new Error("invalid mock Open model");
  return { model: raw, writes };
}

describe("gpu/weights-route.ts (T1826)", () => {
  it("routes copy bytes across unaligned chunks with strict 4-byte WebGPU writeBuffer alignment", () => {
    const { buffer, data } = makeMockBuffer(32);
    const buffers = new Map<GPUBuffer, Uint8Array>([[buffer, data]]);
    const routes: Route[] = [[100, 112, buffer, 4, "copy"]];
    const { model, writes } = makeMockModel(buffers, routes);

    const payload = Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    // Feed in unaligned pieces: 1 byte, 5 bytes, 6 bytes
    routed(model, 100, payload.subarray(0, 1));
    expect(unwritten(model)).toBe(true);
    routed(model, 101, payload.subarray(1, 6));
    expect(unwritten(model)).toBe(true);
    routed(model, 106, payload.subarray(6, 12));
    expect(unwritten(model)).toBe(false);

    expect(Array.from(data.subarray(4, 16))).toEqual(Array.from(payload));
    expect(writes.length).toBeGreaterThan(0);
    for (const w of writes) {
      expect(w.bufferOffset % 4).toBe(0);
      expect(w.byteLength % 4).toBe(0);
    }
  });

  it("widens float16 halves across odd byte splits and >2 GiB checkpoint offsets without 32-bit overflow", () => {
    const { buffer, data } = makeMockBuffer(32);
    const buffers = new Map<GPUBuffer, Uint8Array>([[buffer, data]]);
    // Start > 2 GiB (0x90000000 = 2,415,919,104)
    const bigStart = 0x90000000;
    const routes: Route[] = [[bigStart, bigStart + 6, buffer, 8, "halves"]];
    const { model } = makeMockModel(buffers, routes);

    // Little-endian IEEE 754 float16: 1.0 (0x3c00), -2.0 (0xc000), 0.5 (0x3800)
    const f16Bytes = Uint8Array.from([0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38]);
    // Split mid-half: [0..1), [1..4), [4..6)
    routed(model, bigStart, f16Bytes.subarray(0, 1));
    expect(unwritten(model)).toBe(true);
    routed(model, bigStart + 1, f16Bytes.subarray(1, 4));
    expect(unwritten(model)).toBe(false);
    routed(model, bigStart + 4, f16Bytes.subarray(4, 6));
    expect(unwritten(model)).toBe(false);

    const outFloats = new Float32Array(data.buffer, 8, 3);
    expect(Array.from(outFloats)).toEqual([1.0, -2.0, 0.5]);

    // Misaligned target offset throws explicit Error
    const badRoutes: Route[] = [[0, 4, buffer, 2, "halves"]];
    const { model: badModel } = makeMockModel(buffers, badRoutes);
    expect(() => routed(badModel, 0, f16Bytes.subarray(0, 4))).toThrow(/4-byte aligned/);
  });

  it("spreads binary weights bit-identically across unaligned 16-byte group splits and >2 GiB offsets", () => {
    const { buffer: b1, data: d1 } = makeMockBuffer(64);
    const { buffer: b2, data: d2 } = makeMockBuffer(64);
    const buffers = new Map<GPUBuffer, Uint8Array>([
      [b1, d1],
      [b2, d2],
    ]);
    const bigStart = 0x80000010;
    const rawBits = Uint8Array.from(Array.from({ length: 32 }, (_, i) => (i * 37 + 11) & 0xff));

    // Whole aligned delivery
    const { model: wholeModel } = makeMockModel(buffers, [[bigStart, bigStart + 32, b1, 0, "spread"]]);
    routed(wholeModel, bigStart, rawBits);
    expect(unwritten(wholeModel)).toBe(false);

    // Split delivery across 16-byte group boundaries: 3 + 16 + 13 bytes
    const { model: splitModel } = makeMockModel(buffers, [[bigStart, bigStart + 32, b2, 0, "spread"]]);
    routed(splitModel, bigStart, rawBits.subarray(0, 3));
    expect(unwritten(splitModel)).toBe(true);
    routed(splitModel, bigStart + 3, rawBits.subarray(3, 19));
    expect(unwritten(splitModel)).toBe(true);
    routed(splitModel, bigStart + 19, rawBits.subarray(19, 32));
    expect(unwritten(splitModel)).toBe(false);

    const expected = spreadBits(rawBits);
    expect(Array.from(d1)).toEqual(Array.from(expected));
    expect(Array.from(d2)).toEqual(Array.from(expected));

    // Misaligned target offset throws explicit Error
    const { model: badModel } = makeMockModel(buffers, [[0, 16, b1, 2, "spread"]]);
    expect(() => routed(badModel, 0, rawBits.subarray(0, 16))).toThrow(/4-byte aligned/);
  });

  it("validates UPLOADS.widen, UPLOADS.halves, and routed boundary inputs", () => {
    const { buffer, data } = makeMockBuffer(32);
    const buffers = new Map<GPUBuffer, Uint8Array>([[buffer, data]]);
    const { model } = makeMockModel(buffers, [[0, 16, buffer, 0, "widen"]]);

    // int6 widen is rejected on direct GPU routing
    expect(() => routed(model, 0, new Uint8Array(16))).toThrow("int6 is not on the GPU alone");

    // UPLOADS.widen.into guards null widen and non-multiple-of-24 bytes
    const calls: { address: number; groups: number }[] = [];
    const fakeWiden: Widen = {
      into(_values, address, groups) {
        calls.push({ address, groups });
      },
      done() {},
    };
    expect(() => UPLOADS.widen.into(model, null, buffer, 0, 24)).toThrow(/widen helper is required/);
    expect(() => UPLOADS.widen.into(model, fakeWiden, buffer, 0, 25)).toThrow(/multiple of 24/);
    expect(() => UPLOADS.widen.into(model, fakeWiden, buffer, 0, -24)).toThrow(/non-negative safe integer/);
    UPLOADS.widen.into(model, fakeWiden, buffer, 128, 72);
    expect(calls).toEqual([{ address: 128, groups: 3 }]);

    // UPLOADS.halves.into rejects odd or negative byte counts
    expect(() => UPLOADS.halves.into(model, null, buffer, 0, 3)).toThrow(/must be even/);
    expect(() => UPLOADS.halves.into(model, null, buffer, 0, -2)).toThrow(/non-negative safe integer/);

    // routed rejects invalid offset and safely ignores empty bytes or null routes
    expect(() => routed(model, -1, new Uint8Array(4))).toThrow(/non-negative safe integer/);
    expect(() => routed(model, Number.NaN, new Uint8Array(4))).toThrow(/non-negative safe integer/);
    routed(model, 0, new Uint8Array(0));
    const { model: noRoutes } = makeMockModel(buffers, null);
    routed(noRoutes, 0, new Uint8Array(8));
  });

  it("cleans up partial map entries on writeBuffer failure and via clearPartial()", () => {
    const { buffer, data } = makeMockBuffer(16);
    const buffers = new Map<GPUBuffer, Uint8Array>([[buffer, data]]);

    // Failing writeBuffer on partialByte flush still removes the partial entry in finally
    const { model: failByteModel } = makeMockModel(buffers, [[0, 4, buffer, 0, "copy"]], { failWrite: true });
    routed(failByteModel, 0, Uint8Array.from([1, 2, 3]));
    expect(unwritten(failByteModel)).toBe(true);
    expect(() => routed(failByteModel, 3, Uint8Array.from([4]))).toThrow("GPU device lost during writeBuffer");
    expect(unwritten(failByteModel)).toBe(false);

    // Failing writeBuffer on partialHalf flush still removes the partial entry in finally
    const { model: failHalfModel } = makeMockModel(buffers, [[0, 2, buffer, 0, "halves"]], { failWrite: true });
    routed(failHalfModel, 0, Uint8Array.from([0x00]));
    expect(unwritten(failHalfModel)).toBe(true);
    expect(() => routed(failHalfModel, 1, Uint8Array.from([0x3c]))).toThrow("GPU device lost during writeBuffer");
    expect(unwritten(failHalfModel)).toBe(false);

    // clearPartial drops incomplete buffered bytes on abort
    const { model: abortModel } = makeMockModel(buffers, [[0, 4, buffer, 0, "copy"]]);
    routed(abortModel, 0, Uint8Array.from([1, 2]));
    expect(unwritten(abortModel)).toBe(true);
    clearPartial(abortModel);
    expect(unwritten(abortModel)).toBe(false);
  });
});
