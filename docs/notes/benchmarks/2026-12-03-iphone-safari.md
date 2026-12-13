# Pyodide LLM benchmark — iPhone Safari (2026-12-03)

**llm-jp-3 150M** · 4 logical cores · Pyodide 314.0.8 · site aa53b74 · https://takano32.github.io/pyodide-llm/benchmark/

| what ran | tok/s | ready | backend |
|---|---|---|---|
| everything | 126.3 | 0.8 s | SIMD kernels, int8 |
| everything, before | 135.5 | 1.1 s | SIMD kernels, int8 |
| without the kernels | skipped |  | this browser does not say how much memory the device has, and this round widens every weight to float32 (four bytes a weight: about 1.2 GB in all with llm-jp-3 150M), which took an iPhone's tab down |
| everything, after | 137.6 | 0.7 s | SIMD kernels, int8 |

The last round ran the first one's switches again at 102% of the speed of the second.

<sub>Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Mobile/15E148 Safari/604.1</sub>

**The model page's path** (llm-jp-3 150M): 2 software threads, searched here (4 or 2: 2, 2 or 1: 2) · WebGPU ready in 11.6 s · matrices by TF.js tiles 32×32, vec4 · attention by llama.cpp flash attention tiles, f16 · prompts of 32 tokens and more on WebGPU, answers on WebGPU where it is faster than the CPU

| the page | as chosen | CPU only | GPU only | GPU ÷ CPU |
|---|---|---|---|---|
| a prompt of 64 tokens | 1105 tok/s (979–1121, unsteady), GPU | 386 tok/s (367–413, unsteady) | 931 tok/s (537–945, unsteady) | 2.4× |
| a prompt of 256 tokens | 1031 tok/s (1030–1032), GPU | 339 tok/s (338–343) | 981 tok/s (977–998) | 2.9× |
| writing 64 tokens | 164 tok/s (157–166, unsteady), CPU | 149 tok/s (145–151) | 60.0 tok/s (58.3–60.1) | 0.40× |

Writing on each number of software threads (CPU only): 1: 107 tok/s (106–123, unsteady) · 2 (the page's): 146 tok/s (140–146) · 4: 156 tok/s (151–160, unsteady)

## Warnings

- CPU: kernel: matmul_t2; weights: ternary; relaxed SIMD: no; tokens a pass: 1; ms a pass: failed: TypeError: plain.matmul_t2 is not a function. (In 'plain.matmul_t2(out, t2, t2 + n, ternary[c].w, ternary[c].s, n, 0, rows, 3)', 'plain.matmul_t2' is undefined) — fixed in T817 (`27cc6c47`)
- Model: what ran: without the kernels; tok/s: skipped; backend: this browser does not say how much memory the device has, and this round widens every weight to float32 (four bytes a weight: about 1.2 GB in all with llm-jp-3 150M), which took an iPhone's tab down
- Model: the page: a prompt of 64 tokens; as chosen: 1105 tok/s (979–1121, unsteady), GPU; CPU only: 386 tok/s (367–413, unsteady); GPU only: 931 tok/s (537–945, unsteady); GPU ÷ CPU: 2.4×
- Model: the page: writing 64 tokens; as chosen: 164 tok/s (157–166, unsteady), CPU; CPU only: 149 tok/s (145–151); GPU only: 60.0 tok/s (58.3–60.1); GPU ÷ CPU: 0.40×
- Model: Writing on each number of software threads (CPU only): 1: 107 tok/s (106–123, unsteady) · 2 (the page's): 146 tok/s (140–146) · 4: 156 tok/s (151–160, unsteady)

## This browser

| feature | here |
|---|---|
| logical cores | 4 |
| memory the browser says | not told |
| WebAssembly SIMD | yes |
| relaxed SIMD | none |
| 64-bit memory (models past 4 GB) | yes |
| cross-origin isolated (software threads) | yes |
| WebGPU in a worker | yes |
| private file system, writable in place | yes |
| storage the browser grants | 2.4 GB used of 41.2 GB |

## CPU

SIMD kernels, int8, 211 MB a token.

| software threads | ms a token | GB/s | tok/s | ms a token of a prompt, 16 at once | G MAC/s of the prompt |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.6 | 16.7 (72%) | 79.4 | 7.78 | 15.6 |
| 2 | 13.7 | 15.4 (58%) | 72.9 | 8.17 | 14.9 |
| 4 | 12.4 | 17.0 (60%) | 80.8 | 6.00 | 20.3 |

**Ceilings** (T163):

| loop | software threads | ceiling |
|---|---:|---:|
| reading alone | 1 | 23.1 GB/s |
| reading alone | 2 | 26.5 GB/s |
| reading alone | 4 | 28.5 GB/s |
| relaxed_dot with its two loads (int8) | 1 | not in this browser |
| relaxed_dot, registers only | 1 | not in this browser |
| f32 multiply + add, registers only | 1 | 16.6 G MAC/s |

**Kernels of ternary weights** (T270):

| kernel | weights | relaxed SIMD | tokens a pass | ms a pass | G weights/s | GB/s | × int8 |
|---|---|---|---:|---:|---:|---:|---:|
| matmul_q8r | int8 | yes | 1 | no relaxed SIMD in this browser | | | |
| matmul_t2r | ternary | yes | 1 | no relaxed SIMD in this browser | | | |
| matmul_q8 | int8 | no | 1 | 2.070 | 8.1 | 9.1 (39%) |  |
| matmul_t2 | ternary | no | 1 | failed: `plain.matmul_t2` undefined (fixed in T817) | | | |
| matmul_q8r_tile | int8 | yes | 16 | no relaxed SIMD in this browser | | | |
| matmul_t2r_tile | ternary | yes | 16 | no relaxed SIMD in this browser | | | |
| rotate, 5120 values in blocks of 1024 |  | no |  | 14.51 µs a call | | | |
| rotate, 17408 values in blocks of 1024 |  | no |  | 46.13 µs a call | | | |

## GPU

**Adapter**: apple · apple · apple · apple; max binding 683 MiB, max buffer 683 MiB, workgroup memory 32 KiB, 1024 threads a workgroup, packed int8 dot yes, shader-f16 yes, subgroups none

- **Shaders against JavaScript**: all ok (widen, packed, batched, llama.cpp mul_mat_vec/MMVQ, ORT MatMulNBits, ORT DP4A small M, llama.cpp tiles 32×32/64×64 f16, TF.js tiles 32×32 vec4, ORT DP4A 64×64, ternary forms, argmax, fused layers, flash_attn_vec, sampling, tokens on GPU)
- **NaN and infinities** (T263): all required bit-check invariants ok

**A layer of a token** (Llama 3.2 1B's width, at position 127, 68.4 MB of weights):

| a layer | dispatches | GPU ms | GB/s | its 16 layers, ms | faster than the separate steps |
|---|---:|---:|---:|---:|---:|
| llama.cpp, separate steps | 14 | 11.90 | 5.7 (18.3%) | 190.4 |  |
| llama.cpp, fused (T150) | 5 | 12.11 | 5.6 (18.0%) | 193.8 | 0.98× |
| llama.cpp, fused (T150), flash_attn_vec | 6 | 12.09 | 5.7 (18.0%) | 193.5 | 0.98× |
| DP4A, separate steps | 18 | 5.09 | 13.5 (42.9%) | 81.4 |  |
| DP4A, fused (T175), the norms apart | 11 | 4.77 | 14.3 (45.7%) | 76.4 | 1.1× |
| DP4A, fused (T175), the norms apart, flash_attn_vec | 12 | 4.57 | 15.0 (47.7%) | 73.2 | 1.1× |
| DP4A, fused (T175) | 9 | 4.92 | 13.9 (44.3%) | 78.7 | 1.0× |
| DP4A, fused (T175), flash_attn_vec | 10 | 4.50 | 15.2 (48.5%) | 72.0 | 1.1× |

**Architecture dispatch overhead** (T295, on DP4A, fused (T175)):

| architecture | dispatches | GPU ms | vs Llama | its 16 layers, ms |
|---|---:|---:|---:|---:|
| Llama | 9 | 4.24 | +0.00 ms | 67.9 |
| Qwen2 | 11 (+2) | 4.22 | -0.03 ms | 67.5 |
| Qwen3 | 12 (+3) | 4.17 | -0.08 ms | 66.6 |
| GPT-2 / NeoX | 17 (+8) | 3.45 | -0.79 ms | 55.2 |

**The device's ceilings**:

| ceiling | GPU |
|---|---:|
| f32 multiply-adds | 1070 GFLOPS (square) |
| f16 multiply-adds | 839 GFLOPS (square) |
| int8 dots (dot4I8Packed) | 62.0 GOPS |
| reading the workgroup's memory (16-byte reads) | 254 GB/s |
| reading a buffer (128 MiB) | 31.4 GB/s |

**A prompt** (2 layers of Llama 3.2 1B width, 0.14 GB, 122M weights):

| shader | tokens at once on the GPU | GPU ms | GPU ms a token | GFLOPS | of the ceiling | GPU ÷ CPU |
|---|---:|---:|---:|---:|---:|---:|
| batched (T135) | 16 | 65.6 | 4.10 | 59 | 6.6% of reading | 1.5× |
| batched (T135) | 64 | 276.3 | 4.32 | 56 | 5.3% of f32 | 1.4× |
| llama.cpp tiles 32×32, f16 | 16 | 430.2 | 26.89 | 9 | 1.0% of reading | 0.22× |
| llama.cpp tiles 32×32, f16 | 64 | 786.2 | 12.29 | 20 | 1.9% of f32 | 0.49× |
| llama.cpp tiles 64×64, f16 | 16 | 628.1 | 39.26 | 6 | 0.7% of reading | 0.15× |
| llama.cpp tiles 64×64, f16 | 64 | 659.1 | 10.30 | 24 | 2.2% of f32 | 0.58× |
| TF.js tiles 32×32, vec4 | 16 | 92.8 | 5.80 | 42 | 4.7% of reading | 1.0× |
| TF.js tiles 32×32, vec4 | 64 | 157.7 | 2.46 | 99 | 9.2% of f32 | 2.4× |
| ORT DP4A 64×64 | 16 | 232.5 | 14.53 | 17 | 27.0% of int8 dots | 0.41× |
| ORT DP4A 64×64 | 64 | 212.7 | 3.32 | 73 | 118.0% of int8 dots | 1.8× |
| batched (T135), again at the end | 64 | 256.1 | 4.00 | 61 | 5.7% of f32 | 1.5× |

**Fastest on the GPU**: at 16 tokens batched (T135), 4.10 ms/token (59 GFLOPS); at 64 tokens TF.js tiles 32×32 vec4, 2.46 ms/token (99 GFLOPS).
**Bridge** (`Atomics.wait` ↔ `Atomics.waitAsync`, 2000 round trips): 32.5 µs each.

## Storage

256 MiB in 32 pieces of 8 MiB; opening a file 0.3 ms; a second handle on it: refused (`InvalidStateError`); opened again after close: opened

| writes | s | of it flushing, s | MB/s | × a download of 8.3 MB/s |
|---|---:|---:|---:|---:|
| in order, one flush | 0.41 | 0.01 | 660 | 80× |
| far apart, one flush | 0.16 | 0.00 | 1710 | 206× |
| far apart, a flush and a record each piece | 0.17 | 0.09 | 1570 | 189× |
| read back in order, every piece right | 0.03 |  | 10568 | 1273× |

## Line

| fetched | size | first byte | speed |
|---|---:|---:|---:|
| this site: a part of the model | 8.4 MB | 629 ms | 7.3 MB/s |
| huggingface.co: a range of a model | 33.6 MB | 1214 ms | 3.1 MB/s |

---

> **鮮度照合メモ（T2916, 2026-12-14）**: 本ファイルは 2026-12-03（site `aa53b74`）時点の実測記録であり、全計測値を原文のまま保持している。本文中の `T817`（`27cc6c47`）修正コミット、ベンチマーク実装（`benchmark/index.html`・`src/benchmark/run.ts`・`src/benchmark/cpu.ts`・`src/benchmark/gpu.ts`・`src/benchmark/model.ts`・`src/benchmark/storage.ts`）、および関連ファイル（[2026-12-03-ios-safari-apple-gpu-4c.json](./2026-12-03-ios-safari-apple-gpu-4c.json)・後続計測 [2026-12-10-iphone-safari.md](./2026-12-10-iphone-safari.md)・一覧 [README.md](./README.md)）の整合を確認済み。
