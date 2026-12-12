import { describe, expect, it } from "vitest";
import {
  ARCHITECTURES,
  architectureOf,
  isKnownArchitecture,
  knownArchitectures,
  requireArchitecture,
} from "../../src/runtime/forward/architectures.ts";

describe("T1703: runtime/forward/architectures.ts guards, immutability, and contract", () => {
  it("resolves every known architecture identically across ARCHITECTURES, architectureOf, and requireArchitecture", () => {
    const names = knownArchitectures();
    expect(names.length).toBeGreaterThanOrEqual(10);
    expect(names).toContain("llama");
    expect(names).toContain("gpt2");
    expect(names).toContain("lfm3");
    expect(Object.isFrozen(names)).toBe(true);

    for (const name of names) {
      expect(isKnownArchitecture(name)).toBe(true);
      const fromHelper = architectureOf(name);
      const fromStrict = requireArchitecture(name);
      expect(fromHelper).toBe(fromStrict);
      expect(Object.isFrozen(fromHelper)).toBe(true);
      expect(typeof fromHelper.positions).toBe("boolean");
      expect(typeof fromHelper.gate).toBe("boolean");
      expect(typeof fromHelper.headGate).toBe("boolean");
      expect(typeof fromHelper.rope).toBe("boolean");
      expect(typeof fromHelper.gatedFfn).toBe("boolean");
      expect(typeof fromHelper.layerNorm).toBe("boolean");
      expect(typeof fromHelper.local).toBe("boolean");
      expect(typeof fromHelper.activation).toBe("string");
    }
  });

  it("falls back cleanly to llama for unknown, empty, whitespace, and Object.prototype keys", () => {
    const llama = ARCHITECTURES.llama;
    const unknownNames = [
      "",
      "   ",
      "LLAMA",
      "unknown-arch",
      "__proto__",
      "constructor",
      "toString",
      "valueOf",
      "hasOwnProperty",
    ];
    for (const name of unknownNames) {
      expect(isKnownArchitecture(name)).toBe(false);
      expect(architectureOf(name)).toBe(llama);
    }
  });

  it("throws descriptive Error in requireArchitecture for unknown or malformed inputs", () => {
    const badInputs: readonly unknown[] = [
      "",
      "   ",
      "nonexistent",
      "__proto__",
      "constructor",
      null,
      undefined,
      42,
      true,
      {},
      ["llama"],
    ];
    for (const bad of badInputs) {
      expect(isKnownArchitecture(bad)).toBe(false);
      expect(() => requireArchitecture(bad)).toThrowError(Error);
      expect(() => requireArchitecture(bad)).toThrowError(/Unknown architecture/);
    }
  });

  it("enforces immutability of ARCHITECTURES and its entries", () => {
    expect(Object.isFrozen(ARCHITECTURES)).toBe(true);
    expect(Object.isFrozen(ARCHITECTURES.llama)).toBe(true);
    expect(Object.isFrozen(ARCHITECTURES.gpt2)).toBe(true);
    expect(ARCHITECTURES.gpt2.positions).toBe(true);
    expect(ARCHITECTURES.gpt2.rope).toBe(false);
    expect(ARCHITECTURES.llama.rope).toBe(true);
    expect(ARCHITECTURES.llama.gatedFfn).toBe(true);
  });
});
