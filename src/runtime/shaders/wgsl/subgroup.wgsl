// @module subgroup
// @wesl 0.1
// @exports shuffle_down, shuffle_down4, shuffle, lanes_max, lanes_add, lanes_add4
// @source src/runtime/shaders/attentionvec.ts
//
// Hardware subgroup lane exchange and reduction helpers for flashVec and flashVecReduce.

enable subgroups;

fn shuffle_down(value: f32, delta: u32) -> f32 {
  return subgroupShuffleDown(value, delta);
}

fn shuffle_down4(value: vec4<f32>, delta: u32) -> vec4<f32> {
  return subgroupShuffleDown(value, delta);
}

fn shuffle(value: f32, source: u32) -> f32 {
  return subgroupShuffle(value, source);
}

fn lanes_max(value: f32) -> f32 {
  return subgroupMax(value);
}

fn lanes_add(value: f32) -> f32 {
  return subgroupAdd(value);
}

fn lanes_add4(value: vec4<f32>) -> vec4<f32> {
  return subgroupAdd(value);
}
