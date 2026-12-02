// @module subgroup_fallback
// @wesl 0.1
// @exports LANES, lanes, lane, exchange, shuffle_down, shuffle_down4, shuffle, lanes_max, lanes_add4, lanes_add
// @source src/runtime/shaders/attentionvec.ts
//
// Workgroup-memory fallback for subgroup lane exchange and reductions when hardware subgroups are unavailable.

const LANES: u32 = 32u;
var<workgroup> lanes: array<vec4<f32>, LANES>;
var<private> lane: u32;

fn exchange(value: vec4<f32>, source: u32) -> vec4<f32> {
  lanes[lane] = value;
  workgroupBarrier();
  let got = lanes[min(source, LANES - 1u)];
  workgroupBarrier();
  return got;
}

fn shuffle_down(value: f32, delta: u32) -> f32 {
  return exchange(vec4<f32>(value), lane + delta).x;
}

fn shuffle_down4(value: vec4<f32>, delta: u32) -> vec4<f32> {
  return exchange(value, lane + delta);
}

fn shuffle(value: f32, source: u32) -> f32 {
  return exchange(vec4<f32>(value), source).x;
}

fn lanes_max(value: f32) -> f32 {
  var v = value;
  for (var delta = LANES / 2u; delta > 0u; delta >>= 1u) {
    v = max(v, exchange(vec4<f32>(v), lane ^ delta).x);
  }
  return v;
}

fn lanes_add4(value: vec4<f32>) -> vec4<f32> {
  var v = value;
  for (var delta = LANES / 2u; delta > 0u; delta >>= 1u) {
    v += exchange(v, lane ^ delta);
  }
  return v;
}

fn lanes_add(value: f32) -> f32 {
  return lanes_add4(vec4<f32>(value)).x;
}
