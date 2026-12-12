import { describe, expect, it } from "vitest";
import { GROUP, MADEUP_ARCH, SHAPE, madeUpModel, validateMadeUpModel } from "../../src/runtime/benchmark/madeup.ts";

describe("T1454 madeUpModel Python fact sync & structural invariants", () => {
  it("produces a valid model with zero structural invariant violations", () => {
    const model = madeUpModel();
    expect(validateMadeUpModel(model)).toEqual([]);
    expect(SHAPE.dim % SHAPE.heads).toBe(0);
    expect(SHAPE.heads % SHAPE.kvHeads).toBe(0);
    expect(GROUP).toBeGreaterThan(0);
    expect(typeof MADEUP_ARCH).toBe("string");
    expect(MADEUP_ARCH.length).toBeGreaterThan(0);
    expect(model.plan.kv_start).toBe(SHAPE.seqLen);
  });

  it("detects out-of-bounds tensor offsets and invalid headers", () => {
    const model = madeUpModel();
    const broken = {
      ...model,
      header: [0, 8192, 2, 32, 8, 32000, 64],
      size: 16,
    };
    const errors = validateMadeUpModel(broken);
    expect(errors.length).toBeGreaterThan(0);
    expect(errors.some((e) => e.includes("invalid header"))).toBe(true);
    expect(errors.some((e) => e.includes("out of checkpoint bounds"))).toBe(true);
  });
});
