// tests/kernels/iq3_xxs-tail-python-parity-check.ts (T1943):
// Verifies IQ3_XXS (98-byte / 256-element GGUF superblocks) non-16/32-multiple row counts,
// arbitrary [r0, r1] canary guards, 1..3 blocks/row, multi-token non-4-multiple mul_mat_sb,
// WASM32 == WASM64 == Relaxed parity, sb_row dequant parity, and Python superblocks.py parity.
import { runSuperblockTailParity } from "./_superblock-tail-harness.ts";

const stats = await runSuperblockTailParity("IQ3_XXS", 0x19430305);
console.log(
  `iq3_xxs-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed, mul_mat_sb & Python IQ3_XXS superblocks.py parity: max_err=${stats.maxRefErr.toExponential(2)})`,
);
