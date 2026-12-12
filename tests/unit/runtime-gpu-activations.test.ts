import { describe, expect, it } from "vitest";
import { GATED, type Gated } from "../../src/runtime/forward/alone.ts";
import { gatedBy } from "../../src/runtime/gpu/activations.ts";

describe("gpu/activations", () => {
  it("resolves every supported GATED activation to its exact table entry without mutating the table", () => {
    const table: Record<Gated, string> = {
      silu: "swiglu_shader",
      gelu: "geglu_tanh_shader",
      gelu_erf: "geglu_erf_shader",
    };
    const snapshot = { ...table };

    for (const activation of GATED) {
      expect(gatedBy(table, activation)).toBe(table[activation]);
    }
    expect(table).toEqual(snapshot);
  });

  it("preserves falsy non-undefined values (0, false, empty string, null) without falling back to silu", () => {
    expect(gatedBy({ silu: 1, gelu: 0, gelu_erf: 2 }, "gelu")).toBe(0);
    expect(gatedBy({ silu: true, gelu: false, gelu_erf: true }, "gelu")).toBe(false);
    expect(gatedBy({ silu: "nonempty", gelu: "", gelu_erf: "erf" }, "gelu")).toBe("");
    expect(gatedBy<string | null>({ silu: "silu", gelu: null, gelu_erf: "erf" }, "gelu")).toBeNull();
  });

  it("refuses unsupported activations such as relu2 instead of falling back to silu", () => {
    const table: Record<Gated, string> = {
      silu: "swiglu",
      gelu: "geglu",
      gelu_erf: "geglu_erf",
    };
    expect(() => gatedBy(table, "relu2")).toThrow('The GPU has no gated FFN whose activation is "relu2".');
  });

  it("refuses an activation whose own property value is undefined rather than falling back to silu", () => {
    const table: Record<Gated, string | undefined> = {
      silu: "swiglu",
      gelu: undefined,
      gelu_erf: "geglu_erf",
    };
    expect(() => gatedBy(table, "gelu")).toThrow('The GPU has no gated FFN whose activation is "gelu".');
  });

  it("refuses non-enumerable own properties rather than falling back to silu", () => {
    const table: Record<Gated, string> = {
      silu: "swiglu",
      gelu: "geglu",
      gelu_erf: "geglu_erf",
    };
    Object.defineProperty(table, "gelu", {
      value: "hidden",
      enumerable: false,
      configurable: true,
    });
    expect(() => gatedBy(table, "gelu")).toThrow('The GPU has no gated FFN whose activation is "gelu".');
  });

  it("rejects inherited prototype keys and malformed runtime arguments with explicit Error", () => {
    const table: Record<Gated, string> = {
      silu: "swiglu",
      gelu: "geglu",
      gelu_erf: "geglu_erf",
    };

    for (const protoKey of ["toString", "constructor", "__proto__", ""]) {
      expect(() => Reflect.apply(gatedBy, undefined, [table, protoKey])).toThrow(
        `The GPU has no gated FFN whose activation is ${JSON.stringify(protoKey)}.`,
      );
    }

    expect(() => Reflect.apply(gatedBy, undefined, [null, "silu"])).toThrow("gatedBy requires an activation table object.");
    expect(() => Reflect.apply(gatedBy, undefined, [undefined, "silu"])).toThrow(
      "gatedBy requires an activation table object.",
    );
    expect(() => Reflect.apply(gatedBy, undefined, [table, undefined])).toThrow(
      "The GPU has no gated FFN whose activation is undefined.",
    );
  });
});
