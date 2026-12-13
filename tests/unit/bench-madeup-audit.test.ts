// tests/unit/bench-madeup-audit.test.ts (T2383): Audit & regression tests for src/runtime/benchmark/madeup.ts
import { describe, expect, it } from "vitest";
import {
  GROUP,
  MADEUP_ARCH,
  type Model,
  SHAPE,
  madeUpModel,
  validateMadeUpModel,
} from "../../src/runtime/benchmark/madeup.ts";

function withCorruptedFields(base: Model, patch: Record<string, unknown>): Model {
  const { derived } = base.plan;
  const cloned = JSON.parse(
    JSON.stringify({
      ...base,
      plan: { ...base.plan, derived: {} },
    }),
  );
  Object.assign(cloned, patch);
  if (!("plan" in patch)) {
    cloned.plan.derived = derived;
  }
  return cloned;
}

describe("T2383 madeUpModel determinism, isolation, and RoPE numerical accuracy", () => {
  it("generates bit-identical models across calls and isolates returned arrays from caller mutation", () => {
    const first = madeUpModel();
    const second = madeUpModel();

    expect(first.header).toEqual(second.header);
    expect(first.size).toBe(second.size);
    expect(first.plan.kv_start).toBe(second.plan.kv_start);
    expect(first.plan.derived.freq_cis_real).toEqual(second.plan.derived.freq_cis_real);
    expect(first.plan.derived.freq_cis_imag).toEqual(second.plan.derived.freq_cis_imag);

    const firstReal = first.plan.derived.freq_cis_real;
    expect(firstReal).toBeDefined();
    if (!firstReal) return;

    // Mutating returned header and RoPE buffers must not leak into subsequent calls
    const origHeader0 = first.header[0];
    const origByte0 = firstReal[0];
    first.header.splice(0, 1);
    firstReal[0] = ((origByte0 ?? 0) ^ 0xff) & 0xff;

    const third = madeUpModel();
    const thirdReal = third.plan.derived.freq_cis_real;
    expect(third.header[0]).toBe(origHeader0);
    expect(thirdReal?.[0]).toBe(origByte0);
  });

  it("decodes finite unit-circle RoPE tables matching seqLen * (headDim / 2) * 4 bytes", () => {
    const model = madeUpModel();
    const headDim = SHAPE.dim / SHAPE.heads;
    const expectedElements = SHAPE.seqLen * (headDim / 2);
    const expectedBytes = expectedElements * 4;

    const realBytes = model.plan.derived.freq_cis_real;
    const imagBytes = model.plan.derived.freq_cis_imag;
    expect(realBytes).toBeDefined();
    expect(imagBytes).toBeDefined();
    if (!realBytes || !imagBytes) return;

    expect(realBytes.byteLength).toBe(expectedBytes);
    expect(imagBytes.byteLength).toBe(expectedBytes);

    const real = new Float32Array(realBytes.buffer, realBytes.byteOffset, expectedElements);
    const imag = new Float32Array(imagBytes.buffer, imagBytes.byteOffset, expectedElements);
    for (let i = 0; i < expectedElements; i++) {
      const c = real[i] ?? Number.NaN;
      const s = imag[i] ?? Number.NaN;
      expect(Number.isFinite(c)).toBe(true);
      expect(Number.isFinite(s)).toBe(true);
      expect(Math.abs(c)).toBeLessThanOrEqual(1.0001);
      expect(Math.abs(s)).toBeLessThanOrEqual(1.0001);
      expect(c * c + s * s).toBeCloseTo(1.0, 4);
    }
  });
});

describe("T2383 mobile low-memory budget and JSON schema compatibility", () => {
  it("stays within mobile 256 MB quick-mode peak memory budget and allocates minimal metadata", () => {
    const model = madeUpModel();
    const cpuModelMb = model.size / 1e6;
    const quickGpuMb = 15;
    const quickNextgenMb = 4;

    expect(cpuModelMb).toBeGreaterThan(100);
    expect(cpuModelMb).toBeLessThan(230);
    expect(cpuModelMb + quickGpuMb + quickNextgenMb).toBeLessThan(256);

    const realBytes = model.plan.derived.freq_cis_real;
    const imagBytes = model.plan.derived.freq_cis_imag;
    expect(realBytes).toBeDefined();
    expect(imagBytes).toBeDefined();
    if (!realBytes || !imagBytes) return;

    // Derived RoPE buffers are compact (< 256 KB) for instant low-heap initialization
    const derivedBytes = realBytes.byteLength + imagBytes.byteLength;
    expect(derivedBytes).toBeGreaterThan(0);
    expect(derivedBytes).toBeLessThan(256 * 1024);
  });

  it("produces a JSON-serializable plan schema aligned with SHAPE, GROUP, and MADEUP_ARCH", () => {
    const model = madeUpModel();
    const { derived: _derived, ...serializablePlan } = model.plan;
    const roundTrip = JSON.parse(JSON.stringify(serializablePlan));

    expect(roundTrip.arch).toBe(MADEUP_ARCH);
    expect(roundTrip.kv_start).toBe(SHAPE.seqLen);
    expect(roundTrip.tensors.wq.group).toBe(GROUP);
    expect(Object.keys(model.plan.tensors).length).toBeGreaterThan(0);
    expect(model.header).toEqual([
      SHAPE.dim,
      SHAPE.hidden,
      SHAPE.layers,
      SHAPE.heads,
      SHAPE.kvHeads,
      SHAPE.vocab,
      SHAPE.seqLen,
    ]);
  });
});

describe("T2383 validateMadeUpModel boundary and corruption guards", () => {
  it("returns no errors for a clean model and flags every structural violation class", () => {
    const clean = madeUpModel();
    expect(validateMadeUpModel(clean)).toEqual([]);

    // 1. Non-divisible dim/heads and heads/kvHeads
    const badDiv = withCorruptedFields(clean, {
      header: [2049, SHAPE.hidden, SHAPE.layers, 32, 7, SHAPE.vocab, SHAPE.seqLen],
    });
    const divErrors = validateMadeUpModel(badDiv);
    expect(divErrors.some((e) => e.includes("not divisible by heads"))).toBe(true);
    expect(divErrors.some((e) => e.includes("not divisible by kvHeads"))).toBe(true);

    // 2. Non-integer header and invalid checkpoint size
    const badSize = withCorruptedFields(clean, {
      header: [2048.5, SHAPE.hidden, SHAPE.layers, SHAPE.heads, SHAPE.kvHeads, SHAPE.vocab, SHAPE.seqLen],
      size: 0,
    });
    const sizeErrors = validateMadeUpModel(badSize);
    expect(sizeErrors.some((e) => e.includes("invalid header"))).toBe(true);
    expect(sizeErrors.some((e) => e.includes("invalid checkpoint size"))).toBe(true);

    // 3. kv_start mismatch and RoPE table byteLength mismatch
    const badDerived: Model = {
      ...clean,
      plan: {
        ...clean.plan,
        kv_start: SHAPE.seqLen + 1,
        derived: {
          freq_cis_real: new Uint8Array(8),
          freq_cis_imag: new Uint8Array(4),
        },
      },
    };
    const derivedErrors = validateMadeUpModel(badDerived);
    expect(derivedErrors.some((e) => e.includes("kv_start"))).toBe(true);
    expect(derivedErrors.some((e) => e.includes("RoPE derived tables"))).toBe(true);

    // 4. Out-of-bounds tensor offset and scales offset
    const badTensors: Model = {
      ...clean,
      plan: {
        ...clean.plan,
        tensors: {
          ...clean.plan.tensors,
          wq: { ...clean.plan.tensors.wq, offset: -4, scales: clean.size },
        },
      },
    };
    const tensorErrors = validateMadeUpModel(badTensors);
    expect(tensorErrors.some((e) => e.includes("tensor wq out of checkpoint bounds"))).toBe(true);
    expect(tensorErrors.some((e) => e.includes("tensor wq scales out of checkpoint bounds"))).toBe(true);
  });
});
