// tests/kernels/iq1_s-tail-python-parity-check.ts (T1941):
// Verifies IQ1_S (50-byte / 256-element GGUF superblocks) non-16/32-multiple row counts,
// arbitrary [r0, r1] canary guards, 1..3 blocks/row, multi-token non-4-multiple mul_mat_sb,
// WASM32 == WASM64 == Relaxed parity, sb_row dequant parity, and Python superblocks.py parity.
import { runSuperblockTailParity } from "./_superblock-tail-harness.ts";

const stats = await runSuperblockTailParity("IQ1_S", 0x19410105);
console.log(
  `iq1_s-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed, mul_mat_sb & Python IQ1_S superblocks.py parity: max_err=${stats.maxRefErr.toExponential(2)})`,
);
