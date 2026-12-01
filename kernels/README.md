# SIMD Kernels

AssemblyScript numeric kernels compiled to WebAssembly (`make kernels`). Historical measurements, design notes, and the Pythia ladder benchmarks are archived in [docs/notes/archive/kernels-readme-2026-12-01.md](../docs/notes/archive/kernels-readme-2026-12-01.md) and [docs/notes/t644.9-kernels-measured-2026-09-19.md](../docs/notes/t644.9-kernels-measured-2026-09-19.md).

## Module Layout

| File | Role |
|---|---|
| `kernel.ts` / `kernel_relaxed.ts` | Export windows for standard SIMD and relaxed SIMD modules (export order is checked by `tests/runtime/forward-check.ts`) |
| `blocks.ts` / `blocks_relaxed.ts` | Export windows for llama.cpp super-block / IQ quantization kernels (`blocks/`) |
| `kernel/matmul.ts` | Standard SIMD matrix products (`matmul_f32`, `matmul_q8`, `matmul_q8f`, `matmul_q6`, `matmul_t2`, `matmul_b1`, `affine_q8`, `interleave`, `int8_sums`, `six_sums`, `add_columns`) |
| `kernel/quantize.ts` | Widening (`widen_bf16`, `widen_q8_0`, `widen_pq2_0`, `widen_ptq1_0`) and activation quantization (`quantize_x`, `quantize6_x`, `ternary_x`, `binary_x`) |
| `kernel/attention.ts` | `rope`, `attention`, `attention_f16`, `attention_capped`, `attention_f16_capped` |
| `kernel/activations.ts` | `rmsnorm`, `layernorm`, `gelu`, `swiglu`, `geglu`, `add_inplace`, `rotate`, `unrotate` |
| `kernel/stateful.ts` | Stateful layer ops: `gate`, `convolve`, `delta_rule` (Qwen3.5), `short_conv` (LFM2) |
| `kernel/sample.ts` | `argmax`, `penalize`, `sample` |
| `kernel/halves.ts` / `kernel/math.ts` | Shared `@inline` float16 and table-free math helpers (`fexp`, `vexp`, `hsum`, `laneSum`, `groupSums`) |
| `relaxed/{int8,six,signs,dots}.ts` | Relaxed SIMD products (`matmul_q8r*`, `matmul_q6r`, `matmul_t2r*`, `matmul_t2x`, `matmul_b1r*`) |
| `blocks/{types,row,token,token_relaxed,tile}.ts` | Generic super-block and IQ kernels parameterized by block type |
| `six.ts`, `ternary.ts`, `binary.ts`, `signs.ts`, `wasm64.ts` | Shared packing helpers and Memory64 address helpers |
| `build.py` | Compiles AssemblyScript modules and prepends `dylink.0` for Emscripten side-module loading (no Emscripten toolchain required) |

## Build & Verification

- Build all modules: `make kernels` (outputs to `src/runtime/built/`, never committed).
  - `simdkernel.so`: side module loaded by Python (`src/python/engine/kernels.py`) via `ctypes.CDLL` for sampling and conversion.
  - `simdkernel_*.wasm`, `simdkernel_relaxed_*.wasm`, `blockkernel_*.wasm`: plain modules compiled directly by `src/runtime/forward/`.
- Compare against a prior commit: `node tests/kernels-same.ts [--before <commit>]`.
- Browser engine verification (required when changing kernels): run `tests/kernels-in-browser.ts` via CI across Chromium, Firefox, and WebKit.
- Fallback toggle: `?kernel=off` forces NumPy; `?without=relaxed` disables relaxed SIMD.

## Invariants (Do Not Break)

- **No static data segments**: `simdkernel.so` has no relocations. Never use AssemblyScript std math tables (`Mathf.exp`), strings, or `assert` (`build.py` rejects modules containing a data segment). Use `fexp` in `kernel/math.ts`.
- **Keep passed array buffers alive in Python**: Kernels receive raw addresses; Python must retain references (`_kernel_buffers`, `KernelSampler.buffers`) to prevent GC-induced out-of-bounds writes.
- **Type parameters for constant branching**: AssemblyScript does not fold value arguments in `@inline` functions; pass packing/block variants as type parameters (`f<K>()` + `idof<K>()`).
- **No `*.so` name for relaxed modules**: Pyodide pre-loads every `.so` inside a wheel, which would fail on browsers without relaxed SIMD.
- **KV cache & scratch layout**: `attention` expects KV cache as `[seq][kv_heads * head_size]` per layer and a scratch buffer of `heads * (pos + 1)` floats.
- **Keep `src/runtime/jobs.ts` in sync**: Every new kernel export must be declared in its window (`kernel.ts` / `kernel_relaxed.ts` / `blocks*.ts`) and registered with pointer-argument metadata in `src/runtime/jobs.ts`.
