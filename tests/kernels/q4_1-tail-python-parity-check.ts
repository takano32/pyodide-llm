// tests/kernels/q4_1-tail-python-parity-check.ts (T1935):
// Verifies Q4_1 (20-byte / 32-element GGUF blocks: f16 d, f16 m, qs[16]) non-16/32-multiple
// row/group tail handling, WASM32 == WASM64 == Relaxed parity, and Python readers.py parity.
import { runBlock32TailParity } from "./_block32-tail-harness.ts";

const stats = await runBlock32TailParity("Q4_1", 0x19350401);
console.log(
  `q4_1-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed & Python Q4_1 readers.py parity: f32=${stats.maxF32Err.toExponential(2)}, q8_f32=${stats.maxQFErr.toExponential(2)})`,
);
