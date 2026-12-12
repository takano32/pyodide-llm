// tests/kernels/q5_0-tail-python-parity-check.ts (T1937):
// Verifies Q5_0 (22-byte / 32-element GGUF blocks: f16 d, qh[4], qs[16]) non-16/32-multiple
// row/group tail handling, WASM32 == WASM64 == Relaxed parity, and Python readers.py parity.
import { runBlock32TailParity } from "./_block32-tail-harness.ts";

const stats = await runBlock32TailParity("Q5_0", 0x19370500);
console.log(
  `q5_0-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed & Python Q5_0 readers.py parity: f32=${stats.maxF32Err.toExponential(2)}, q8_f32=${stats.maxQFErr.toExponential(2)})`,
);
