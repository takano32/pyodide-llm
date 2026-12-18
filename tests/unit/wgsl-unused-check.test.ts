import { describe, expect, it } from "vitest";
import { findUnusedWgslSymbols } from "../contracts/wgsl-validator-bridge.ts";

describe("findUnusedWgslSymbols", () => {
  it("flags unused helper functions while keeping referenced helpers and exempting entry points", () => {
    const wgsl = `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

fn used_helper(v: f32) -> f32 {
  return v * 2.0;
}

fn unused_helper(v: f32) -> f32 {
  return v + 1.0;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  dst[id.x] = used_helper(src[id.x]);
}

@vertex
fn vs_entry() -> @builtin(position) vec4<f32> {
  return vec4<f32>(0.0);
}

@fragment
fn fs_entry() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0);
}
`;
    const result = findUnusedWgslSymbols(wgsl);
    expect(result.unusedFunctions).toEqual(["unused_helper"]);
    expect(result.unusedBindings).toEqual([]);
  });

  it("exempts compute entry points regardless of @workgroup_size / @compute attribute ordering", () => {
    const wgsl = `
@workgroup_size(32)
@compute
fn kernel_entry() {}
`;
    expect(findUnusedWgslSymbols(wgsl)).toEqual({
      unusedFunctions: [],
      unusedBindings: [],
    });
  });

  it("detects unused @group/@binding declarations in both attribute orders and ignores member field collisions", () => {
    const wgsl = `
struct Params {
  unused_buf: u32,
  n: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> unused_buf: array<f32>;
@binding(2) @group(0) var<storage, read_write> out_buf: array<f32>;
@binding(3) @group(0) var<storage, read> unused_rev: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.n && id.x < params.unused_buf) {
    out_buf[id.x] = 1.0;
  }
}
`;
    const result = findUnusedWgslSymbols(wgsl);
    expect(result.unusedFunctions).toEqual([]);
    expect(result.unusedBindings).toEqual(["unused_buf", "unused_rev"]);
  });

  it("strips line and nested block comments so commented-out usages or declarations do not mislead analysis", () => {
    const wgsl = `
// @group(0) @binding(9) var<storage, read> commented_binding: array<f32>;
/*
  fn commented_fn() {}
  /* nested comment: unused_fn(1.0); dead_u.x; */
*/
@group(0) @binding(0) var<uniform> dead_u: vec4<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;

fn unused_fn(x: f32) -> f32 {
  return x;
}

@compute @workgroup_size(1)
fn main() {
  // unused_fn(dead_u.x);
  /* out_buf[0] = dead_u.y; */
  out_buf[0] = 0.0;
}
`;
    const result = findUnusedWgslSymbols(wgsl);
    expect(result.unusedFunctions).toEqual(["unused_fn"]);
    expect(result.unusedBindings).toEqual(["dead_u"]);
  });

  it("returns empty arrays for empty or comment-only WGSL input", () => {
    expect(findUnusedWgslSymbols("")).toEqual({ unusedFunctions: [], unusedBindings: [] });
    expect(findUnusedWgslSymbols("// only a comment\n/* block */")).toEqual({
      unusedFunctions: [],
      unusedBindings: [],
    });
  });
});
