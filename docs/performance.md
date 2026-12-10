# Performance Specification

Active performance model, CPU/WASM SIMD kernel rules, KV cache policies, and benchmarking harnesses for `pyodide-llm`. For quantization math and layouts see [quantization.md](quantization.md); for GPU pipelines see [webgpu.md](webgpu.md).

## Bottleneck Model

- **Decode is memory-bandwidth bound**: Single-token generation reads every weight once (one multiply-add per weight byte for `int8`). Throughput scales linearly with effective memory bandwidth until saturated:
  $$\text{tok/s} \approx \frac{\text{effective\_bandwidth}}{\text{active\_weight\_bytes} + \text{kv\_bytes\_read}}$$
- **Operator share**: At short context, matrix products account for 88–92% of the forward pass; the vocabulary classifier alone accounts for 46–74% on small or wide-vocabulary models.
- **Context-length scaling**: Standard attention grows linearly with sequence position and can dominate long contexts (from ~2% at short context to >60% at 4,096 tokens). Hybrid linear-attention and convolution layers (Qwen3.5, LFM2.5, Bonsai 2 27B) hold fixed-size state and do not scale with position.
- **Python/JS boundary**: A Python-to-JS call costs ~1.3–1.7 µs. Outside `src/runtime/forward.ts`, overhead is dominated by sampling and cache cold-start after weight streaming.

## CPU / WASM SIMD Kernels

- **SIMD vs. NumPy**: Pyodide's NumPy is built without BLAS or SIMD and executes as scalar WASM. All production math runs in custom WASM SIMD kernels.
- **Relaxed SIMD**: Browsers with WASM relaxed SIMD (Chromium, Edge, Firefox) default to 7-bit activation `int8` dot products (~30% faster than plain 8-bit SIMD). Browsers without relaxed SIMD (Safari/WebKit) fall back to plain 8-bit SIMD.
- **Active kernel optimizations**:
  - **Prompt tiling**: `int8` prompt matmul uses 4-row × 4-token tiles across blocks of up to 16 tokens so each weight chunk is reused while cache-resident.
  - **Single group scale**: Single-token `int8` matmul applies one scale per group of 32 weights rather than scaling per sub-lane.
  - **Vectorized activations**: SwiGLU and GELU process 4 values per SIMD step.
  - **Compact weight kernels**: `int6` widens in 8 SIMD instructions; `ternary` (2-bit) and `binary` (1-bit) execute directly without widening to `int8`; GGUF K-quant and IQ super-blocks execute natively in SIMD.
  - **Memory vs. decode trade-off**: Keeping `PTQ1_0` (1.75-bit base-3) packed in memory is ~3× slower to decode than 2-bit `PQ2_0`, so `PTQ1_0` is unpacked to 2-bit `ternary` in memory.
  - **Accumulator width**: Keeping 32-bit partial sums is preferred over 16-bit partial sums because 16-bit accumulation regresses significantly on arm64 (mobile targets) despite helping on Zen 3/4.

## Threading and Work Distribution

- **Dynamic chunk scheduling**: Matrix rows are handed out in chunks taken dynamically by worker threads so slow cores (big.LITTLE / heterogeneous CPUs) do not stall faster cores.
- **Auto-tuned thread count**: The page probes thread counts per device because scaling stops once memory bandwidth saturates (typically 4 threads on mobile/4-vCPU hosts; 8 threads rarely beat 4 on phone-class memory buses).
- **Prefill batching**: Running prompts in blocks of up to 16 tokens multiplies multi-thread efficiency by converting bandwidth-bound reads into cache-resident compute.

## KV Cache Precision Policy

- **Float16 KV cache**: Halves KV memory footprint and read bandwidth with negligible perplexity impact, widened in 4 SIMD instructions.
- **CPU precision rule**:
  - **Grouped-query attention (GQA)** models keep **float32** KV cache even with threads, because each KV head is widened once per sharing query head, making float32 faster than float16 on multi-core CPUs.
  - **Exceptions (use float16 on CPU)**: GQA models where float32 KV would exceed 32-bit WASM memory, models that already require 64-bit WASM memory (`memory64`), and multi-head attention (MHA) models (one KV head per query head).
- **GPU precision rule**: WebGPU always stores KV cache in **float16** (widened back to float32 on sync when the CPU side uses float32).

## Memory, Browser, and Loading Constraints

- **32-bit vs. 64-bit WASM (`memory64`)**: Models exceeding the ~4 GiB 32-bit WASM heap require `memory64` (supported in Chromium and Firefox; unsupported in Safari/WebKit, which rejects >4 GiB checkpoints).
- **Firefox benchmarking caveat**: Playwright drives Firefox through the debugger, forcing the baseline WASM compiler (8–15× slower). Always benchmark Firefox outside Playwright (e.g., Selenium or a standard browser window).
- **Download and caching**:
  - Model downloads start in parallel before Pyodide finishes initializing.
  - On fast links, larger range-request chunks (16 MiB) outperform smaller chunks (4–8 MiB) on Hugging Face; multi-connection splitting helps hosted assets.
  - Converted checkpoints are cached in OPFS to avoid re-downloading and re-converting on repeat visits.
- **Tokenizer**:
  - BPE uses a priority heap ($O(n \log n)$ instead of $O(n^2)$) for long prompts.
  - SentencePiece normalization maps run in Python only for models that define one (~1 MiB extra Pyodide heap and minor encode latency); models without a map pay no overhead.

## Profiling and Tuning Controls

- **Runtime URL flags**:
  - `?kernel=off` — disable WASM SIMD kernels (NumPy baseline).
  - `?without=kernels,int8,relaxed,sampler` — selectively disable acceleration stages for ablation.
  - `?bits=6` / `?bits=8` — force weight bit-width override.
  - `?activations=7|7-out|7-down|8` — control activation quantization width (see [quantization.md](quantization.md)).
- **Harnesses**:
  - `node tests/bench/profile.ts` — per-operator forward-pass timing breakdown.
  - `node tests/bench/encode-bench.ts` — tokenizer encoding benchmark.
  - `/benchmark/` — in-browser CPU/GPU bandwidth, GOPS, and end-to-end model timing suite.

## Measured Device Comparison

Auto-generated from `docs/notes/benchmarks/*.json` via `python3 scripts/summarize_benchmarks.py --write` (see [docs/notes/benchmarks/README.md](notes/benchmarks/README.md)).

<!-- BENCHMARK_TABLE_START -->
| Date | Device | Mode | CPU Decode | CPU Prefill | GPU 1L Decode | GPU Prefill | Next-gen (GPU÷CPU) | Archive |
|---|---|---|---|---|---|---|---|---|
| 2026-12-10 | iPhone Safari 27.2 (iOS 18.7, Apple GPU) | `quick` | 125.9 tok/s / 26.5 GB/s | 2.45 ms/tok | 3.19 ms / 21.4 GB/s | 3.45 ms/tok | MXFP4 1.71×, MoE 1.30×, Sparse 0.10×, ViT 0.50× | [2026-12-10-ios-safari-apple-gpu-4c.json](notes/benchmarks/2026-12-10-ios-safari-apple-gpu-4c.json) |
| 2026-12-03 | iPhone Safari 27.2 (iOS 18.7, Apple GPU) | `all` | 80.8 tok/s / 17.0 GB/s | 6.00 ms/tok | 4.50 ms / 15.2 GB/s | 4.10 ms/tok | — | [2026-12-03-ios-safari-apple-gpu-4c.json](notes/benchmarks/2026-12-03-ios-safari-apple-gpu-4c.json) |
<!-- BENCHMARK_TABLE_END -->
