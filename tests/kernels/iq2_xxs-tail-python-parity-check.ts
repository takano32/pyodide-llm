// tests/kernels/iq2_xxs-tail-python-parity-check.ts (T1942):
// Verifies IQ2_XXS (66-byte / 256-element GGUF superblocks) non-16/32-multiple row counts,
// arbitrary [r0, r1] canary guards, 1..3 blocks/row, multi-token non-4-multiple mul_mat_sb,
// WASM32 == WASM64 == Relaxed parity, sb_row dequant parity, and Python superblocks.py parity.
import { runSuperblockTailParity } from "./_superblock-tail-harness.ts";

const stats = await runSuperblockTailParity("IQ2_XXS", 0x19420205);
console.log(
  `iq2_xxs-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed, mul_mat_sb & Python IQ2_XXS superblocks.py parity: max_err=${stats.maxRefErr.toExponential(2)})`,
);
