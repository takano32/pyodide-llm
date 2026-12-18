// T2624 / T3136.1.1: unit tests for scripts/validate_wgsl.py CLI argument parsing, determinism, and static validation.
import { spawnSync } from "node:child_process";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { collectAllShaders, validateStatic } from "../contracts/wgsl-validator-bridge.ts";

const SCRIPT_PATH = path.resolve(process.cwd(), "scripts/validate_wgsl.py");

describe("scripts/validate_wgsl.py (T2624)", () => {
  it("parses valid CLI flags and rejects unknown arguments", () => {
    const helpRes = spawnSync("python3", [SCRIPT_PATH, "-h"], { encoding: "utf8" });
    expect(helpRes.status).toBe(0);
    expect(helpRes.stdout).toContain("Usage: python3 scripts/validate_wgsl.py");

    const badRes = spawnSync("python3", [SCRIPT_PATH, "--unknown-flag"], { encoding: "utf8" });
    expect(badRes.status).toBe(2);
    expect(badRes.stderr).toContain("unknown argument: --unknown-flag");

    const jsonRes = spawnSync("python3", [SCRIPT_PATH, "--json"], { encoding: "utf8" });
    expect(jsonRes.status).toBe(0);
    const parsed = JSON.parse(jsonRes.stdout) as { ok: boolean; shaders: number; modules: number; errors: unknown[] };
    expect(parsed.ok).toBe(true);
    expect(parsed.shaders).toBeGreaterThan(300);
    expect(parsed.modules).toBeGreaterThan(20);
    expect(parsed.errors).toEqual([]);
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
