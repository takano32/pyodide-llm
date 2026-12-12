// T2624: unit tests for scripts/validate_wgsl.ts CLI argument parsing, determinism, and static validation.
import { describe, expect, it } from "vitest";
import { collectAllShaders, parseCliArgs, validateStatic } from "../../scripts/validate_wgsl.ts";

describe("scripts/validate_wgsl.ts (T2624)", () => {
  it("parses valid CLI flags and rejects unknown arguments", () => {
    expect(parseCliArgs([])).toEqual({ strictNaga: false, help: false, json: false });
    expect(parseCliArgs(["--strict-naga", "--json"])).toEqual({ strictNaga: true, help: false, json: true });
    expect(parseCliArgs(["-h"])).toEqual({ strictNaga: false, help: true, json: false });
    expect(() => parseCliArgs(["--unknown-flag"])).toThrow("unknown argument: --unknown-flag");
  });

  it("collects shaders deterministically across repeated invocations", () => {
    const first = collectAllShaders();
    const second = collectAllShaders();
    expect(first.length).toBeGreaterThan(300);
    expect(first.map((i) => `${i.kind}:${i.name}`)).toEqual(second.map((i) => `${i.kind}:${i.name}`));
  });

  it("catches unbalanced braces in static WGSL validation", () => {
    const errs = validateStatic({
      name: "broken_test",
      kind: "shader",
      code: "@compute @workgroup_size(64) fn main() { let x = 1u;",
    });
    expect(errs.length).toBeGreaterThan(0);
  });
});
