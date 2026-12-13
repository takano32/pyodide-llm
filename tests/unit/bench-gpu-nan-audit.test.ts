import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { NAN_READINGS, nanBroken, nanClass } from "../../src/benchmark/tables/nan.ts";
import { load, shared } from "../../src/runtime/benchmark/gpu/device.ts";
import { nan } from "../../src/runtime/benchmark/gpu/nan.ts";

const ROOT = process.cwd();
const NAN_PATH = join(ROOT, "src/runtime/benchmark/gpu/nan.ts");

function stripCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``");
}

interface MockBufferRecord {
  size: number;
  usage: number;
  destroyed: boolean;
  data: Uint8Array;
}

interface MockDeviceOptions {
  half: boolean;
  failHalfPipeline?: Error;
  scopeError?: { message: string };
  fillOutput?: (index: number, half: boolean) => { bit: number; stored: number };
}

function createMockGpuEnvironment(options: MockDeviceOptions) {
  const buffers: MockBufferRecord[] = [];
  const writtenBuffers: Uint32Array[] = [];
  const scopeStack: string[] = [];
  let dispatchCount = 0;

  const makeBuffer = (desc: { size: number; usage: number }): GPUBuffer => {
    const rec: MockBufferRecord = {
      size: desc.size,
      usage: desc.usage,
      destroyed: false,
      data: new Uint8Array(desc.size),
    };
    buffers.push(rec);
    const buf = {
      size: desc.size,
      usage: desc.usage,
      mapState: "unmapped",
      destroy() {
        rec.destroyed = true;
      },
      async mapAsync() {},
      getMappedRange(offset = 0, size = rec.data.byteLength) {
        return rec.data.buffer.slice(offset, offset + size);
      },
      unmap() {},
      _rec: rec,
    };
    return Object.assign(Object.create(null), buf);
  };

  let currentHalf = false;
  let lastBitsRec: MockBufferRecord | undefined;
  let lastKeptRec: MockBufferRecord | undefined;

  const mockDevice = {
    features: new Set<string>(options.half ? ["shader-f16"] : []),
    limits: {
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxBufferSize: 256 * 1024 * 1024,
    },
    lost: new Promise(() => {}),
    pushErrorScope(filter: string) {
      scopeStack.push(filter);
    },
    async popErrorScope() {
      const filter = scopeStack.pop();
      if (filter === "validation" && options.scopeError) {
        return options.scopeError;
      }
      return null;
    },
    createBuffer(desc: { size: number; usage: number }) {
      return makeBuffer(desc);
    },
    createShaderModule(desc: { code: string }) {
      currentHalf = desc.code.includes("enable f16");
      return { code: desc.code };
    },
    createBindGroupLayout() {
      return {};
    },
    createPipelineLayout() {
      return {};
    },
    async createComputePipelineAsync() {
      if (currentHalf && options.failHalfPipeline) {
        throw options.failHalfPipeline;
      }
      return {
        getBindGroupLayout: () => ({}),
      };
    },
    createBindGroup(desc: { entries: Array<{ binding: number; resource: { buffer: { _rec: MockBufferRecord } } }> }) {
      const bitsEntry = desc.entries.find((e) => e.binding === 2);
      const keptEntry = desc.entries.find((e) => e.binding === 3);
      lastBitsRec = bitsEntry?.resource.buffer._rec;
      lastKeptRec = keptEntry?.resource.buffer._rec;
      return {};
    },
    createCommandEncoder() {
      const copies: Array<{ src: MockBufferRecord; dst: MockBufferRecord; size: number }> = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              dispatchCount++;
              if (lastBitsRec && lastKeptRec) {
                const count = lastBitsRec.size >>> 2;
                const bitsView = new Uint32Array(lastBitsRec.data.buffer);
                const keptView = new Uint32Array(lastKeptRec.data.buffer);
                for (let i = 0; i < count; i++) {
                  const vals = options.fillOutput
                    ? options.fillOutput(i, currentHalf)
                    : { bit: 0x7fc00000, stored: 0x7fc00000 };
                  bitsView[i] = vals.bit;
                  keptView[i] = vals.stored;
                }
              }
            },
            end() {},
          };
        },
        copyBufferToBuffer(
          src: { _rec: MockBufferRecord },
          _srcOff: number,
          dst: { _rec: MockBufferRecord },
          _dstOff: number,
          size: number,
        ) {
          copies.push({ src: src._rec, dst: dst._rec, size });
        },
        finish() {
          return { copies };
        },
      };
    },
    queue: {
      writeBuffer(dst: { _rec: MockBufferRecord }, offset: number, src: ArrayBufferView) {
        const bytes = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
        dst._rec.data.set(bytes, offset);
        if (src instanceof Uint32Array) {
          writtenBuffers.push(new Uint32Array(src));
        }
      },
      submit(cmds: Array<{ copies?: Array<{ src: MockBufferRecord; dst: MockBufferRecord; size: number }> }>) {
        for (const cmd of cmds) {
          for (const cp of cmd.copies ?? []) {
            cp.dst.data.set(cp.src.data.subarray(0, cp.size), 0);
          }
        }
      },
    },
  };

  return {
    mockDevice,
    buffers,
    writtenBuffers,
    getDispatchCount: () => dispatchCount,
  };
}

const savedDevice = shared.device;
const savedFeatures = shared.features;

afterEach(() => {
  shared.device = savedDevice;
  shared.features = savedFeatures;
});

describe("T2379: src/runtime/benchmark/gpu/nan.ts audit (precision, timeout, schema, mobile memory)", () => {
  it("satisfies strict runtime TypeScript rules and 1-to-1 NAN_CASES / NAN_READINGS parity", async () => {
    const src = readFileSync(NAN_PATH, "utf8");
    const codeOnly = stripCommentsAndStrings(src);

    // tests/types.ts runtime guardrails
    expect(codeOnly).not.toMatch(/\bany\b/);
    expect(src).not.toContain("@ts-ignore");
    expect(src).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+[A-Za-z_{[]/);
    expect(codeOnly).not.toMatch(/\b(RangeError|TypeError)\b/);

    // Scoped GPU buffer ownership and f16 skip guard
    expect(src).toContain("scoped(async (owned) =>");
    expect(src).toContain("owned.push(words, floats, bits, kept)");
    expect(src).toContain("if (half && !shared.features.half)");
    expect(src).toContain("0x7fc00000");

    await load();
    const caseNames = shared.WGSL.NAN_CASES.map((c) => c.name).sort();
    const readingNames = Object.keys(NAN_READINGS).sort();
    expect(caseNames).toEqual(readingNames);
  });

  it("skips shader-f16 gracefully on mobile devices, frees 100% of GPU buffers, and stays low-memory", async () => {
    await load();
    const env = createMockGpuEnvironment({ half: false });
    shared.device = Object.assign(Object.create(null), env.mockDevice);
    shared.features = { half: false, subgroups: false, shuffles: false, packed: false };

    const result = await nan();
    expect(result.cases).toHaveLength(shared.WGSL.NAN_CASES.length);
    expect(env.getDispatchCount()).toBe(1);

    // Every GPU buffer (storage + staging readBack) must be destroyed
    expect(env.buffers.length).toBeGreaterThanOrEqual(4);
    expect(env.buffers.every((b) => b.destroyed)).toBe(true);

    // Mobile low-memory footprint: total allocated GPU bytes stays well under 64 KiB
    const totalBytes = env.buffers.reduce((acc, b) => acc + b.size, 0);
    expect(totalBytes).toBeLessThan(64 * 1024);

    // f16 cases report `none: "no shader-f16 here"` without `got` or `error`
    const f16Count = shared.WGSL.NAN_CASES.filter((c) => Boolean(c.half)).length;
    const skipped = result.cases.filter((c) => c.none === "no shader-f16 here");
    expect(skipped).toHaveLength(f16Count);
    for (const row of skipped) {
      expect(row.got).toBeUndefined();
      expect(row.error).toBeUndefined();
    }

    // Verify NaN/Inf bit encoding in uploaded words/floats buffers (quiet NaN 0x7fc00000, +Inf 0x7f800000, -Inf 0xff800000)
    const uploadedWords = env.writtenBuffers[0];
    expect(uploadedWords).toBeDefined();
    if (uploadedWords) {
      expect(uploadedWords.includes(0x7fc00000)).toBe(true);
      expect(uploadedWords.includes(0x7f800000)).toBe(true);
      expect(uploadedWords.includes(0xff800000)).toBe(true);
    }
  });

  it("produces JSON-serializable NanFound schema across f32 & f16 dispatches with accurate stored fields", async () => {
    await load();
    const f32Cases = shared.WGSL.NAN_CASES.filter((c) => !c.half);
    const f16Cases = shared.WGSL.NAN_CASES.filter((c) => Boolean(c.half));
    const env = createMockGpuEnvironment({
      half: true,
      fillOutput: (idx, isHalf) => {
        const entry = (isHalf ? f16Cases : f32Cases)[idx];
        const bit = entry?.kind === "half" ? 0x7e00 : entry?.kind === "flag" ? 1 : 0x7fc00000;
        return { bit, stored: 0x7fc00000 };
      },
    });
    shared.device = Object.assign(Object.create(null), env.mockDevice);
    shared.features = { half: true, subgroups: false, shuffles: false, packed: false };

    const result = await nan();
    expect(env.getDispatchCount()).toBe(2);
    expect(env.buffers.every((b) => b.destroyed)).toBe(true);

    // JSON round-trip integrity (no NaN/Infinity values that JSON.stringify would turn into null)
    const roundTripped = JSON.parse(JSON.stringify(result));
    expect(roundTripped).toEqual(result);

    for (const row of result.cases) {
      expect(typeof row.name).toBe("string");
      expect(["float", "half", "flag"]).toContain(row.kind);
      expect(typeof row.got).toBe("number");
      expect(Number.isInteger(row.got)).toBe(true);
      if (row.kind === "float") {
        expect(typeof row.stored).toBe("number");
        expect(nanClass("float", row.got ?? 0)).toBe("NaN");
      } else {
        expect(row.stored).toBeUndefined();
      }
    }

    expect(Array.isArray(nanBroken(result))).toBe(true);
  });

  it("isolates f16 pipeline timeout/errors while preserving f32 results and freeing all buffers", async () => {
    await load();
    const env = createMockGpuEnvironment({
      half: true,
      failHalfPipeline: new Error("pipeline compile timed out"),
    });
    shared.device = Object.assign(Object.create(null), env.mockDevice);
    shared.features = { half: true, subgroups: false, shuffles: false, packed: false };

    const result = await nan();
    expect(result.cases).toHaveLength(shared.WGSL.NAN_CASES.length);
    // All allocated buffers including those created before the f16 failure must be destroyed
    expect(env.buffers.every((b) => b.destroyed)).toBe(true);

    const f32Expected = shared.WGSL.NAN_CASES.filter((c) => !c.half).length;
    const f16Expected = shared.WGSL.NAN_CASES.filter((c) => Boolean(c.half)).length;

    const succeeded = result.cases.filter((c) => c.got !== undefined && c.error === undefined);
    const failed = result.cases.filter((c) => c.error === "pipeline compile timed out");
    expect(succeeded).toHaveLength(f32Expected);
    expect(failed).toHaveLength(f16Expected);
  });

  it("captures GPU validation/OOM error-scope failures per pass without leaking buffers or throwing", async () => {
    await load();
    const env = createMockGpuEnvironment({
      half: false,
      scopeError: { message: "GPU validation failed: out of memory" },
    });
    shared.device = Object.assign(Object.create(null), env.mockDevice);
    shared.features = { half: false, subgroups: false, shuffles: false, packed: false };

    const result = await nan();
    expect(env.buffers.every((b) => b.destroyed)).toBe(true);

    const f32Expected = shared.WGSL.NAN_CASES.filter((c) => !c.half).length;
    const errored = result.cases.filter((c) => c.error === "GPU validation failed: out of memory");
    expect(errored).toHaveLength(f32Expected);
  });
});
