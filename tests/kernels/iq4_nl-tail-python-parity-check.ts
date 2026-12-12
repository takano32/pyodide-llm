// tests/kernels/iq4_nl-tail-python-parity-check.ts (T1944):
// Verifies IQ4_NL (18-byte / 32-element GGUF blocks: f16 d, qs[16] kvalues_iq4nl LUT)
// non-16/32-multiple row/group tail handling, WASM32 == WASM64 == Relaxed parity,
// and Python readers.py parity.
import { runBlock32TailParity } from "./_block32-tail-harness.ts";

const stats = await runBlock32TailParity("IQ4_NL", 0x1944040e);
console.log(
  `iq4_nl-tail-python-parity-check: ok (${stats.cases} non-multiple cases, WASM32==WASM64==Relaxed & Python IQ4_NL readers.py parity: f32=${stats.maxF32Err.toExponential(2)}, q8_f32=${stats.maxQFErr.toExponential(2)})`,
);
