# SIMD Kernels

AssemblyScript numeric kernels compiled to WebAssembly (`make kernels` -> `src/runtime/built/`, never committed).

## Module Layout

| File | Role |
|---|---|
| `kernel.ts` / `kernel_relaxed.ts` | Export windows for standard and relaxed SIMD (`tests/runtime/forward-check.ts` checks exports) |
| `blocks.ts` / `blocks_relaxed.ts` | Export windows for llama.cpp super-block / IQ kernels (`blocks/`) |
| `kernel/matmul.ts` | Standard SIMD GEMV (`mul_mat_vec_*`, `affine_q8`, `interleave`, `int8_sums`, `six_sums`) |
| `kernel/quantize.ts` | Widening (`widen_*`) and activation quantization (`quantize_x`, `quantize6_x`, `ternary_x`, `binary_x`) |
| `kernel/attention.ts` | `rope`, `flash_attn`, `flash_attn_f16`, `flash_attn_capped`, `flash_attn_f16_capped` |
| `kernel/activations.ts` | `rms_norm`, `norm`, `gelu`, `swiglu`, `geglu`, `add`, `rotate`, `unrotate` |
| `kernel/stateful.ts` | Stateful layer ops (`gate`, `convolve`, `delta_rule`, `short_conv`) |
| `kernel/sample.ts` | `argmax`, `penalize`, `sample` |
| `kernel/halves.ts` / `kernel/math.ts` | Shared `@inline` float16 and table-free math helpers (`fexp`, `vexp`, `hsum`) |
| `relaxed/{int8,six,signs,dots}.ts` | Relaxed SIMD GEMV/GEMM overrides |
| `blocks/{types,row,token,token_relaxed,tile}.ts` | Generic super-block and IQ kernels parameterized by block type |
| `build.py` | Compiles AssemblyScript and prepends `dylink.0` for Emscripten side-module loading (no Emscripten needed) |

## Build & Invariants

- **Outputs**: `simdkernel.so` (Python `ctypes.CDLL` side module), `simdkernel_*.wasm`, `simdkernel_relaxed_*.wasm`, `blockkernel_*.wasm`.
- **No static data segments**: `simdkernel.so` has no relocations. Never use AssemblyScript std math tables (`Mathf.exp`), strings, or `assert` (`build.py` rejects data segments).
- **Keep buffers alive in Python**: Python must retain references (`_kernel_buffers`, `KernelSampler.buffers`) for raw pointers passed to kernels.
- **Type parameters for constant branching**: Pass packing/block variants as type parameters (`f<K>()` + `idof<K>()`).
- **No `*.so` name for relaxed modules**: Pyodide pre-loads `.so` files in wheels, which fails on browsers without relaxed SIMD.
- **Registry sync**: Declare every new export in its window and register its `usize` pointer indices in `src/runtime/jobs.ts`.
