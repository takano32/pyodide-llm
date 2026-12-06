# Architecture

System layout and runtime boundaries for Pyodide LLM. Contributor rules and pitfalls are in [AGENTS.md](../AGENTS.md) and [docs/agents/](agents/README.md).

## Component Map

| Layer | Paths | Role |
|---|---|---|
| Pages & UI | `index.html`, `benchmark/index.html`, `decide/index.html`, `src/page/`, `src/benchmark/` | Vite 8 MPA pages, Preact + `@preact/signals` state/components, URL-driven config, lazy `marked`/`DOMPurify`/`KaTeX`/`Shiki` |
| Model Catalog | `catalog/models.json`, `catalog/generated/{index,recipes}.json`, `src/models.ts`, `src/models/catalog.ts` | Declarative catalog split at build time into compact index + full recipes |
| SSOT Schema | `schema/{packings,families}.json`, `schema/generated/packings.{py,ts,as}` | Single source of truth for 17 packings and 25 model families across Python, TS, and AssemblyScript |
| Web Worker | `src/runtime/worker.ts`, `src/runtime/worker/`, `src/runtime/kept/`, `src/runtime/{jinja,native-core,pyodide-optional}.ts` | Streaming download, OPFS/Cache persistence, Valibot boundary validation, Pyodide-optional boot routing, lazy Pyodide converter |
| Forward Engine | `src/runtime/forward.ts`, `src/runtime/forward/`, `src/runtime/helper.ts`, `src/runtime/jobs.ts` | TS layer loop over dedicated `WebAssembly.Memory`, dynamic thread tuning, CPU/GPU routing |
| CPU Kernels | `kernels/`, `src/runtime/built/` | AssemblyScript WASM SIMD / relaxed SIMD / Memory64 kernels (`make kernels`) |
| GPU Worker | `src/runtime/gpu.ts`, `src/runtime/gpu/`, `src/runtime/shaders.ts`, `src/runtime/shaders/` | WebGPU worker, `.wgsl` modules bundled via `wgsl-bundle.ts`, per-device shader validation & timing |
| Python Core | `src/python/engine/`, `src/python/convert/`, `scripts/python_archive.py` | Reference engine, streaming HF/GGUF converter, packed into `engine.zip` & `converter.zip` |
| Service Worker | `public/coi.js` | COOP/COEP headers for `SharedArrayBuffer` and offline caching keyed by `_astro/<name>.<hash>.<ext>` |

## Build & Caching Invariants

- Vite 8 (`vite.config.ts`) outputs all hashed assets under `_astro/<name>.<hash>.<ext>` so `public/coi.js`'s `family()` evicts superseded versions cleanly.
- Worker bundles are **not minified** (`minify: false`) to preserve stack traces and license notices (`tests/checks/dist-check.ts`).
- Every runtime/worker dynamic import must be registered in `tests/contracts/updated-check.ts` (`LATER`).

## Memory, Threads & Model Families

- **Memory64 vs 6-bit**: Models exceeding 4 GiB use WebAssembly Memory64 (Chrome/Firefox) or fall back to 6-bit weights on 32-bit browsers (Safari). `footprint()` computes weights + KV cache + activations upfront; KV cache starts at 256 positions and doubles in place.
- **Memory Reuse**: One WebAssembly memory is reused across model switches (Chromium caps concurrent WASM memories per page). Previous GPU workers are released before loading the next model.
- **Hybrid / Stateful Architectures**: Qwen3.5 (Gated DeltaNet linear attention + full attention), LFM2/LFM2.5/LFM3 (short-conv + attention + per-head gates), SmolLM3 (selective no-RoPE layers via `unturned`), StableLM (LayerNorm + partial RoPE), Sparse MoE (Qwen3 MoE, Qwen3.5 MoE, Qwen4, Mixtral, Ergo with OPFS LRU expert paging in `forward/expert-cache.ts`), Qwen Sparse Attention (`sparse_attn`), Gated Residuals (`gated_residual`), N-gram PLE (`ngram_ple`), Ergo double-RMSNorm + per-dim residual gate, and non-generative decision heads (`forwardHidden()`, `schema_record.py`, `joint_head.py`, `pointer_head.py`).
- **Downloading & GGUF**: 203 of the 224 Hugging Face entries in the list are fetched as a GGUF (170 as Q8_0, plus ternary PQ2_0/PTQ1_0, 1-bit Q1_0, and 21 llama.cpp K/IQ block models), streamed in 8–16 MiB chunks and persisted in OPFS / Cache API.
- **Tokenizers**: llama2.c BPE, SentencePiece Unigram (with embedded normalizer map), byte-level BPE (`qwen.tiktoken`, GPT-2/SmolLM2/Qwen/Llama 3/Qwen3.5/MiniCPM5), and PLaMo tokenizer.
