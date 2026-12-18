# WebGPU Specification

Active WebGPU execution pipeline, memory-budget rules, shader dispatch constraints, subgroup/DP4A requirements, and verification strategy for `pyodide-llm`. For weight layouts see [../schema/packings.json](../schema/packings.json) and [quantization.md](quantization.md); for CPU baselines see [performance.md](performance.md).

## Supported Scope and Exclusions

### Supported Workload
- **Model families**: Llama, Qwen2 (biases), Qwen3 (per-head q/k RMSNorm), Qwen3.5 (Gated DeltaNet linear attention), Gemma 2 (`SOFTCAP` attention, sliding windows, GeGLU), Gemma 3/4 (sliding windows, GeGLU, per-layer inputs), Spark-X2.5 (per-head gates, exact GeGLU), LFM2 (short-conv), GPT-2, and GPT-NeoX (LayerNorm, GELU, biases, learned positions, partial RoPE, parallel residual), plus Sparse MoE (`gpu/moe.ts`), Sparse Attention, Gated Residuals, and Ergo Sigmoid MoE WGSL kernels.
- **Prompt prefill**: Batched blocks of up to **64 tokens**.
- **Decode**: Batched **4 tokens per submission** with on-GPU sampling (repetition penalty, softmax, pivot top-p, argmax/draw, next-token embedding); only sampled token IDs are read back to CPU.
- **Weight formats** (per [../schema/packings.json](../schema/packings.json)):
  - `int8`: native on GPU.
  - `int6`: widened to `int8` during upload (uses full `int8` GPU memory).
  - `ternary` (2-bit `PQ2_0`): native on GPU; requires WGSL `dot4I8Packed`.
  - `binary` (1-bit `Q1_0`): expanded to `ternary` codes on upload (~2× CPU bytes); requires `dot4I8Packed`.
  - GGUF super-blocks (`Q2_K`–`Q6_K`, `IQ1_*`–`IQ4_XS`): native DP4A shaders; require `dot4I8Packed`.

### Hard Exclusions (Stay on CPU)
- Browser lacks WebGPU in a Web Worker (e.g., Firefox).
- Adapter is a software/CPU fallback (SwiftShader, lavapipe) — rejected at runtime to avoid multi-minute shader compilation and poor throughput; used only in CI correctness tests.
- Page is not cross-origin isolated (no `SharedArrayBuffer` between workers).
- Model uses `float32` weights.
- Format requires DP4A (`gpu.dot = true`) on an adapter/browser without WGSL `dot4I8Packed`.
- Model uses linear-attention key heads wider than the GPU delta-rule shader supports.
- **Decode-only exclusions** (prompts may still run on GPU):
  - Matrix slice offsets do not satisfy the device's `minStorageBufferOffsetAlignment`.
  - Browser does not expose `navigator.deviceMemory` (Safari, Firefox): embeddings and classifier are uploaded only for small models fitting within the `adapter.limits.maxBufferSize` safety budget (65% total GPU footprint, 50% per-table single-buffer cap; see `src/python/engine/gpufit.py` and `src/runtime/forward/gpufit.ts`); larger models keep embeddings/classifier on CPU to prevent iOS Jetsam OOM.

## Execution Pipeline and Routing (`src/runtime/gpu.ts`, `src/runtime/forward.ts`)

1. **Non-blocking initialization**: The page becomes ready on CPU immediately while `src/runtime/gpu.ts` initializes asynchronously.
2. **Compile, self-check, and autotune**: Candidate shaders are compiled and verified against a JS reference on-device (catching subgroup lane ordering, float16 rounding, and driver bugs). Passing candidates are timed on layer 0 (and classifier for decode); the fastest is selected and cached per `(model, device)`. Decode attention shaders are re-verified (40–1,100 positions with a steep head) and re-timed (at 128 and 2,048 positions) on each start.
3. **Prompt routing**: GPU times 16- and 64-token blocks; CPU is timed on real prompts. A prompt block runs on GPU only when expected GPU time is **$< 0.95 \times$ CPU time** (short prompts stay on CPU to avoid fixed submission/readback latency).
4. **KV cache synchronization**: In dual-copy mode, GPU writes float16 KV cache back to CPU memory (widening to float32 when CPU uses float32 KV), allowing seamless CPU/GPU handoff at any position.
5. **Decode routing**: GPU runs decode only when **$> 5\%$ faster than CPU**. Llama layers fuse into 5 dispatches; Qwen2/Qwen3/GPT-2/GPT-NeoX insert small norm/bias/GELU/`TOKEN_ROPE` dispatches (7, 8, or 13 dispatches/layer).
6. **Periodic re-probe**: Every **8 answers**, the engine re-measures the non-selected path on part of a prompt and initial decode tokens to adapt to thermal throttling or recovery.
7. **Model switching**: Waits up to **5 seconds** for the GPU worker to release buffers and destroy its device before loading the next model so two models do not overlap in memory.

## Memory Budget and GPU-Only Mode

Because WASM linear memory cannot shrink, placement is decided **before** weights are loaded:

- **Dual-copy budget**: Keep both CPU and GPU copies if twice the weights fit in:
  - $\frac{1}{2} \times \text{navigator.deviceMemory}$, or
  - **6.5 GiB** when Chromium reports `navigator.deviceMemory === 8` (Chromium's cap).
  - Browsers omitting `deviceMemory` (Safari, Firefox) are treated as **4 GB**.
- **GPU-only mode**: When dual-copy does not fit, models with `gpu.alone = true` (`int8`, `ternary`, `binary`) on supported families load directly onto GPU (only norms/biases remain on CPU; GPU holds embeddings, classifier, and KV cache and returns only sampled token IDs).
  - Requires `navigator.deviceMemory` to be reported (capped at half of `deviceMemory` when `< 8`; uncapped when `8`).
  - `int6` and GGUF super-block formats do not use GPU-only mode.
  - **CPU fallback estimation**: Because CPU cannot be timed directly in GPU-only mode, CPU time is estimated from `/benchmark/` CPU measurements (bandwidth for decode, GOPS for prefill) weighted by recent prompt/decode token ratio. If estimated CPU time is **$< 0.95 \times$ GPU time** (or if GPU fails), the model reloads on CPU and caches that choice per `(model, device, browser version, shader version)`.
- **Large-matrix buffer splitting**: Matrices larger than `maxStorageBufferBindingSize` (including >4 GB models from `memory64`) are split into row chunks across bindings.

## Shader Constraints, Subgroups, and DP4A Rules

All shaders live under `src/runtime/shaders/` and are assembled by `src/runtime/shaders.ts`.

- **DP4A (`dot4I8Packed`)**: Primary high-throughput path on mobile/desktop GPUs for both prefill (64×64 tiles) and decode (small-M DP4A with quantized int8 activations). Required for `ternary`/`binary` (4 codes unpacked per byte into signed int8 words via add + xor per 16 weights) and all K-quant/IQ super-blocks.
- **Subgroup rules**:
  - Decode attention (`flash_attn_vec_split` + `flash_attn_vec_reduce`) splits sequence positions across at most `subgroupMinSize` workgroups per head and reduces partials in a second dispatch.
  - Every subgroup-accelerated shader must provide a non-subgroup fallback (32 workgroup lanes emulating a subgroup) for devices without subgroup support.
- **Outlier channels**: Ternary/binary classifier inputs with outlier norm weights execute two small float32 dispatches around the classifier matching the CPU outlier rule (see [quantization.md](quantization.md)).
- **Latency amortization**: Mobile GPUs incur multi-millisecond submission and readback fixed costs (~8–9 ms per wait/readback), while single-token decode memory reads approach hardware bandwidth ceilings. Batching 4 decode tokens per submission and 16–64 prompt tokens is required to beat multi-threaded CPU.
- **Determinism**: A fixed seed reproduces output on the same device and execution path, not across CPU vs. GPU (due to activation rounding differences) and may diverge on the periodic 8-answer re-probe.

### Active Shader Inventory (`src/runtime/shaders/`)

| Stage | Shader family / origin |
|---|---|
| Prompt matmul | Register tiles (32×32, 64×64 f16/f32; llama.cpp), vec4 tiles (TF.js), DP4A tiles (ONNX Runtime Web MatMulNBits) |
| Decode matmul | `mul_mat_vec` (llama.cpp), small-M DP4A + fused norm/quant (ONNX Runtime Web / vLLM pattern) |
| Attention | `flash_attn_tile` (prefill), `flash_attn_vec_split` + `flash_attn_vec_reduce` (decode, subgroup + 32-lane fallback) |
| Norms, bias, activations | `rms_norm_mul` (RMSNorm & Qwen3 per-head norm), fused LayerNorm (`row_norm`), `binary` ADD, `unary` GELU, `TOKEN_ROPE` |
| Weight unpacking | `unpack_pq2_0` signed DP4A (ternary/binary), 6-bit→int8 upload unpacker, native K-quant/IQ super-block DP4A decoders |
| Hybrid / MoE / Next-gen | `DELTA_NET` / `DELTA_CONV` (Qwen3.5), `SHORT_CONV` (LFM2), `ROTATE_QUANTIZE` / `UNROTATE` (rotated ternary), `MOE_ROUTER_TOPK` / `moeExpertGateUpShader` / `MOE_EXPERT_DOWN_ACCUM` (Sparse MoE), `SPARSE_ATTN`, `GATED_RESIDUAL`, `ERGO_*` |
| GPU sampling | Repetition penalty, two-stage softmax, pivot top-p without sort (MLC LLM), `argmax`/`cumsum`/`get_rows` (llama.cpp) |

## Verification and Benchmarking

- **Correctness (`node tests/gpu/gpu-check.ts`)**: Runs 150-token prefill + 8-token decode (including CPU/GPU handoff, stop token, and sampling) across all shader variants (with and without subgroups, ternary/outlier/64-bit split matrices) against NumPy on Chromium SwiftShader and Node Dawn/lavapipe. Includes deliberate-break fault-injection tests to verify on-device self-checks catch regressions.
- **Hardware profiling (`/benchmark/`)**: Measures device ceilings (f32/f16 GFLOPS, DP4A GOPS, workgroup/buffer bandwidth), per-shader prefill/decode throughput, per-layer breakdown, and GPU sampling latency on real hardware.

## Recent WebGPU Extensions (T3139)

- **Shader validation**: `python3 scripts/validate_wgsl.py` validates 410 generated WGSL shaders and 29 `.wgsl` modules (0 errors).
- **Expanded GPU eligibility (`gpufit.ts`)**: Stateful layers (Gated DeltaNet, Short Conv, Mamba-2, RWKV-7), `layer_norm` + `gated_ffn`, shared-expert MoE, Qwen4 `ngram_ple`, weighted `sparseAttn`, and `hyper_connections` execute on WebGPU.
- **Memory & profiling**: Block-32 Q4_0 KV cache (`kv_q4_0_quantize.wgsl` / `kv_q4_0_attn.wgsl`), Dynamic Buffer Offsets + `dispatchWorkgroupsIndirect` for MoE, native `timestamp-query` pass timing (`src/runtime/gpu/timing.ts`), and `subgroup_matrix` prototype (`src/runtime/shaders/subgroup-matrix.ts`).
