// tests/kernels/q5_k-tail-python-parity-check.ts (T1938):
// Verifies Q5_K (176-byte / 256-element GGUF superblocks) non-16/32-multiple row counts,
// arbitrary [r0, r1] canary guards, 1..3 blocks/row, multi-token non-4-multiple mul_mat_sb,
// WASM32 == WASM64 == Relaxed parity, sb_row dequant parity, and Python superblocks.py parity.
import { runSuperblockTailParity } from "./_superblock-tail-harness.ts";

const stats = await runSuperblockTailParity("Q5_K", 0x1938050b);
console.log(
  `q5_k-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed, mul_mat_sb & Python Q5_K superblocks.py parity: max_err=${stats.maxRefErr.toExponential(2)})`,
);
