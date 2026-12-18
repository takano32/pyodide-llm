// @module moe_indirect_args
// T3139.3.1: Builds WebGPU dispatchWorkgroupsIndirect arguments for Sparse MoE gate/up and down+accum passes
// directly on the GPU from router topk_idx, eliminating CPU readback stalls.
// Output layout (8 u32 words = 32 bytes):
//   [0..2]: gate_up   indirect dispatch (x = ceil(expert_dim / 64), y = active_slots,  z = 1)
//   [3]:    pad0 (0)
//   [4..6]: down_accum indirect dispatch (x = ceil(dim / 64),       y = active_tokens, z = 1)
//   [7]:    active_slots count for diagnostics

struct MoeIndirectParams {
  tokens: u32,
  top_k: u32,
  experts: u32,
  expert_dim: u32,
  dim: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> mia_topk_idx: array<u32>;
@group(0) @binding(1) var<storage, read_write> mia_args: array<u32>;
@group(0) @binding(2) var<uniform> mia_p: MoeIndirectParams;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x != 0u || arrayLength(&mia_args) < 8u) {
    return;
  }
  let max_wg = 65535u;
  let total_slots = min(mia_p.tokens * mia_p.top_k, arrayLength(&mia_topk_idx));
  var active_slots = 0u;
  for (var s = 0u; s < total_slots; s++) {
    if (mia_topk_idx[s] < mia_p.experts) {
      active_slots += 1u;
    }
  }
  let gate_up_x = select(0u, min((mia_p.expert_dim + 63u) / 64u, max_wg), mia_p.expert_dim > 0u && active_slots > 0u);
  let gate_up_y = min(active_slots, max_wg);
  let down_x = select(0u, min((mia_p.dim + 63u) / 64u, max_wg), mia_p.dim > 0u && mia_p.tokens > 0u && active_slots > 0u);
  let down_y = select(0u, min(mia_p.tokens, max_wg), active_slots > 0u);

  mia_args[0] = gate_up_x;
  mia_args[1] = gate_up_y;
  mia_args[2] = select(0u, 1u, gate_up_x > 0u && gate_up_y > 0u);
  mia_args[3] = 0u;
  mia_args[4] = down_x;
  mia_args[5] = down_y;
  mia_args[6] = select(0u, 1u, down_x > 0u && down_y > 0u);
  mia_args[7] = active_slots;
}
