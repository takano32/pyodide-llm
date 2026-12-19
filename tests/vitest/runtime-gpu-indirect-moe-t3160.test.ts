import { describe, expect, it } from "vitest";
import {
  DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
  DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
  alignDynamicOffset,
  buildDynamicUniformSlab,
  canUseMoeIndirectDispatch,
  encodeMoePassesWithFallback,
  resolveMoeOffsetAlignments,
} from "../../src/runtime/gpu/moe.ts";
import {
  MOE_INDIRECT_DOWN_ACCUM_OFFSET,
  MOE_INDIRECT_GATE_UP_OFFSET,
} from "../../src/runtime/shaders/moe.ts";
import { dispatchTokenItem } from "../../src/runtime/gpu/tokenrun.ts";
import type { Pass } from "../../src/runtime/gpu/device.ts";

type RecordedCall = {
  kind: "pipeline" | "bind" | "direct" | "indirect";
  arg?: unknown;
  offsets?: number[];
  x?: number;
  y?: number;
  z?: number;
  indirectOffset?: number;
};

function makeStubObjects() {
  const pipeA: GPUComputePipeline = { label: "pipeA" } as unknown as GPUComputePipeline;
  const pipeB: GPUComputePipeline = { label: "pipeB" } as unknown as GPUComputePipeline;
  const pipeC: GPUComputePipeline = { label: "pipeC" } as unknown as GPUComputePipeline;
  const pipeArgs: GPUComputePipeline = { label: "pipeArgs" } as unknown as GPUComputePipeline;
  const groupA: GPUBindGroup = { label: "groupA" } as unknown as GPUBindGroup;
  const groupB: GPUBindGroup = { label: "groupB" } as unknown as GPUBindGroup;
  const groupC: GPUBindGroup = { label: "groupC" } as unknown as GPUBindGroup;
  const groupArgs: GPUBindGroup = { label: "groupArgs" } as unknown as GPUBindGroup;
  const indirectBuffer: GPUBuffer = { label: "indirect" } as unknown as GPUBuffer;
  return { pipeA, pipeB, pipeC, pipeArgs, groupA, groupB, groupC, groupArgs, indirectBuffer };
}

function makePassEncoder(withIndirect: boolean) {
  const calls: RecordedCall[] = [];
  const encoder = {
    setPipeline(pipeline: GPUComputePipeline) {
      calls.push({ kind: "pipeline", arg: pipeline });
    },
    setBindGroup(_index: number, group: GPUBindGroup, dynamicOffsets?: Iterable<number>) {
      calls.push({
        kind: "bind",
        arg: group,
        ...(dynamicOffsets ? { offsets: Array.from(dynamicOffsets) } : {}),
      });
    },
    dispatchWorkgroups(x: number, y = 1, z = 1) {
      calls.push({ kind: "direct", x, y, z });
    },
    ...(withIndirect
      ? {
          dispatchWorkgroupsIndirect(buf: GPUBuffer, offset: number) {
            calls.push({ kind: "indirect", arg: buf, indirectOffset: offset });
          },
        }
      : {}),
  };
  return { calls, encoder };
}

describe("T3160.1.2: Dynamic buffer offsets and indirect MoE dispatch with fallback", () => {
  it("resolves uniform and storage offset alignments defaulting to 256 B", () => {
    expect(resolveMoeOffsetAlignments()).toEqual({
      minUniformBufferOffsetAlignment: DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
      minStorageBufferOffsetAlignment: DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
    });
    expect(
      resolveMoeOffsetAlignments({
        limits: { minUniformBufferOffsetAlignment: 64, minStorageBufferOffsetAlignment: 128 },
      }),
    ).toEqual({
      minUniformBufferOffsetAlignment: 64,
      minStorageBufferOffsetAlignment: 128,
    });
    expect(alignDynamicOffset(48)).toBe(256);
    expect(alignDynamicOffset(257)).toBe(512);
    const slab = buildDynamicUniformSlab([new Uint8Array(48), new Uint8Array(32)]);
    expect(slab.stride).toBe(256);
    expect(slab.offsets).toEqual([0, 256]);
    expect(slab.data.byteLength).toBe(512);
  });

  it("uses dispatchWorkgroupsIndirect and dynamic offsets when supported", () => {
    const { pipeA, pipeB, pipeC, pipeArgs, groupA, groupB, groupC, groupArgs, indirectBuffer } = makeStubObjects();
    const { calls, encoder } = makePassEncoder(true);
    const routerPass: Pass = [pipeA, groupA, 1, 1];
    const indirectArgsPass: Pass = [pipeArgs, groupArgs, 1, 1];
    const gateUpPass: Pass = [pipeB, groupB, 2, 2];
    const downAccumPass: Pass = [pipeC, groupC, 4, 1];

    expect(canUseMoeIndirectDispatch(encoder, { enabled: true, hasIndirectBuffer: true, hasIndirectArgsPass: true })).toBe(true);
    const result = encodeMoePassesWithFallback(encoder as unknown as Parameters<typeof encodeMoePassesWithFallback>[0], {
      routerPass,
      indirectArgsPass,
      gateUpPass,
      downAccumPass,
      indirectBuffer,
      routerDynamicOffsets: [0],
      gateUpDynamicOffsets: [256],
      downAccumDynamicOffsets: [512],
    });
    expect(result).toEqual({ mode: "indirect", usedDynamicOffsets: true });
    const indirectCalls = calls.filter((c) => c.kind === "indirect");
    expect(indirectCalls).toHaveLength(2);
    expect(indirectCalls[0]?.indirectOffset).toBe(MOE_INDIRECT_GATE_UP_OFFSET);
    expect(indirectCalls[1]?.indirectOffset).toBe(MOE_INDIRECT_DOWN_ACCUM_OFFSET);
    const bindCalls = calls.filter((c) => c.kind === "bind");
    expect(bindCalls[0]?.offsets).toEqual([0]);
    expect(bindCalls[1]?.offsets).toBeUndefined();
    expect(bindCalls[2]?.offsets).toEqual([256]);
    expect(bindCalls[3]?.offsets).toEqual([512]);
  });

  it("falls back cleanly to direct dispatchWorkgroups when indirect is unsupported or disabled", () => {
    const { pipeA, pipeB, pipeC, pipeArgs, groupA, groupB, groupC, groupArgs, indirectBuffer } = makeStubObjects();
    const routerPass: Pass = [pipeA, groupA, 1, 1];
    const indirectArgsPass: Pass = [pipeArgs, groupArgs, 1, 1];
    const gateUpPass: Pass = [pipeB, groupB, 2, 2];
    const downAccumPass: Pass = [pipeC, groupC, 4, 1];

    const noIndirect = makePassEncoder(false);
    expect(canUseMoeIndirectDispatch(noIndirect.encoder)).toBe(false);
    const res1 = encodeMoePassesWithFallback(noIndirect.encoder as unknown as Parameters<typeof encodeMoePassesWithFallback>[0], {
      routerPass,
      indirectArgsPass,
      gateUpPass,
      downAccumPass,
      indirectBuffer,
      useDynamicOffsets: false,
      gateUpDynamicOffsets: [256],
    });
    expect(res1).toEqual({ mode: "direct", usedDynamicOffsets: false, fallbackReason: "indirect_unsupported" });
    expect(noIndirect.calls.filter((c) => c.kind === "direct")).toHaveLength(3);
    expect(noIndirect.calls.filter((c) => c.kind === "bind").every((c) => c.offsets === undefined)).toBe(true);

    const disabled = makePassEncoder(true);
    const res2 = encodeMoePassesWithFallback(disabled.encoder as unknown as Parameters<typeof encodeMoePassesWithFallback>[0], {
      routerPass,
      indirectArgsPass,
      gateUpPass,
      downAccumPass,
      indirectBuffer,
      preferIndirect: false,
      gateUpDynamicOffsets: [256],
    });
    expect(res2).toEqual({ mode: "direct", usedDynamicOffsets: true, fallbackReason: "indirect_disabled" });
    expect(disabled.calls.filter((c) => c.kind === "indirect")).toHaveLength(0);
    expect(disabled.calls.filter((c) => c.kind === "direct")).toHaveLength(3);
  });

  it("dispatchTokenItem handles tuple Pass, dynamic offsets, indirect dispatch, and fallback", () => {
    const { pipeA, groupA, indirectBuffer } = makeStubObjects();
    const withInd = makePassEncoder(true);
    expect(dispatchTokenItem(withInd.encoder as unknown as GPUComputePassEncoder, [pipeA, groupA, 3, 1])).toBe("direct");
    expect(
      dispatchTokenItem(withInd.encoder as unknown as GPUComputePassEncoder, {
        pipeline: pipeA,
        group: groupA,
        x: 3,
        y: 1,
        dynamicOffsets: [256],
      }),
    ).toBe("dynamic");
    expect(
      dispatchTokenItem(withInd.encoder as unknown as GPUComputePassEncoder, {
        pipeline: pipeA,
        group: groupA,
        x: 3,
        y: 1,
        dynamicOffsets: [512],
        indirectBuffer,
        indirectOffset: 16,
      }),
    ).toBe("indirect");

    const withoutInd = makePassEncoder(false);
    expect(
      dispatchTokenItem(withoutInd.encoder as unknown as GPUComputePassEncoder, {
        pipeline: pipeA,
        group: groupA,
        x: 3,
        y: 1,
        indirectBuffer,
        indirectOffset: 16,
      }),
    ).toBe("direct");
  });
});
