// tests/kernels/q8_0-tail-python-parity-check.ts (T1940):
// Verifies Q8_0 (34-byte / 32-element GGUF blocks: f16 d, qs[32] int8) non-16/32-multiple
// row/group tail handling, WASM32 == WASM64 == Relaxed parity, direct widen_q8_0 WASM32/64 parity,
// and Python readers.py parity.
import { runBlock32TailParity } from "./_block32-tail-harness.ts";

const stats = await runBlock32TailParity("Q8_0", 0x19400800, true);
console.log(
  `q8_0-tail-python-parity-check: ok (${stats.cases} non-multiple cases, widen_q8_0 WASM32==WASM64, WASM32==WASM64==Relaxed & Python Q8_0 readers.py parity: f32=${stats.maxF32Err.toExponential(2)}, q8_f32=${stats.maxQFErr.toExponential(2)})`,
);
