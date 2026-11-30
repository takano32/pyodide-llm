# How it works

This page describes the parts of the site and how they talk to each other. The decisions behind them, with dates
and measurements, are in [AGENTS.md](../AGENTS.md) (in Japanese).

## The parts

```mermaid
flowchart TD
  page["the page: src/pages/index.astro"]
  worker["Web Worker: src/runtime/worker.ts<br/>resolves Pyodide, downloads and converts models, keeps them (src/runtime/kept.ts)"]
  engine["the engine: src/python/llm.py<br/>checkpoint, tokenizer, sampling, generate()"]
  convert["the converter: src/python/llama2_convert.py<br/>safetensors and GGUF to the llama2.c format, int8, 6 bits, ternary, 1 bit or llama.cpp's blocks"]
  forward["src/runtime/forward.js<br/>the forward pass, on its own WebAssembly memory"]
  kernels["kernels/: WebAssembly SIMD kernels"]
  helper["src/runtime/helper.ts: software threads"]
  gpu["src/runtime/gpu.js (a window over src/runtime/gpu/) and src/runtime/shaders.js (a window over src/runtime/shaders/): the GPU worker and its WGSL shaders"]
  page -- "the model, the prompt, the settings" --> worker
  worker -- "each piece of text" --> page
  worker --> engine
  worker --> convert
  engine -- "tensor positions; blocks of the prompt, a few tokens of the answer" --> forward
  forward --> kernels
  forward --> helper
  forward -- "blocks of the prompt, 4 tokens of the answer" --> gpu
```

| Part | What it does |
|---|---|
| `src/pages/index.astro` and `src/page/` | The chat page and the modules of its script. It draws what the worker reports; the URL holds the state (`?model=`, `?hf=`, `?bits=`, `?without=` and others). |
| `src/models.ts` | The model list: files, sizes, engine options, generation settings, chat templates. Its `DEFAULT_MODEL` is the model a first visit opens. |
| `src/runtime/worker.ts` and `src/runtime/worker/` | The worker's window (`init()`, `generate()`, the messages) and its parts: Pyodide's loading, where the weights go, the fetching of a model's parts (this site's and Hugging Face's), the conversion, and what `/benchmark/` times. It loads Pyodide and NumPy, downloads the model in parts while Pyodide loads, and runs `generate()`. |
| `src/python/llm.py` | The engine (with `layouts.py`, `speculative.py`, `moe.py`, `mmproj.py`/`video.py`, `image_gen.py`, `tts.py`, `schema_record.py`, `joint_head.py`, `pointer_head.py`). Reads llama2.c's legacy format (float32, float16, int8, 6 bits, ternary, binary: 1 bit as Q1_0 holds it; and rows in llama.cpp's blocks), the tokenizers (llama2.c's BPE, sentencepiece Unigram, byte-level BPE, PLaMo's), the architectures (Llama, Qwen, Qwen2 and Qwen3 as Llamas, Qwen3.5, LFM2, LFM3, Gemma 2, Gemma 3, Gemma 4, Spark-X2.5, PLaMo 3, BitNet, Phi-3, StableLM, GPT-2, GPT-NeoX), and samples. Without the kernels, NumPy does the arithmetic. |
| `src/python/llama2_convert.py` | Converts a Hugging Face model (or a GGUF: Q8_0, F16, BF16, the ternary PQ2_0 and PTQ1_0, the 1-bit Q1_0, and llama.cpp's K and i quantizations) as its file arrives, and writes it into the model's memory. The same code builds the site's models (`scripts/convert_hf.py`, `scripts/quantize.py`) and converts in the browser. It also reads a model's chat template (with Pyodide's jinja2, as transformers does). |
| `scripts/python_archive.py` | Packs the two at build time into `engine.zip` and `converter.zip`, which the worker fetches whole and unpacks in Pyodide: one request each (the converter's only when a model is first converted). The same sources give the same bytes. |
| `src/runtime/forward.js` and `src/runtime/forward/` | One token's forward pass, and a block of prompt tokens, in JavaScript. It calls the same kernels in the same order as the Python engine would, and chooses for each block and each few tokens whether the CPU or the GPU runs them. `forward.js` is the window; the engine (`engine.js`), its software threads (`threads.js`), its GPU side (`gpuside.js`), the choice between the two (`choice.js`) and the memory a model takes (`memory.js`, `alone.js`) are the modules of `forward/`. |
| `kernels/` | The SIMD kernels: int8 and float32 matrix products, activation quantization, RMSNorm, LayerNorm, RoPE, attention, SwiGLU, GELU, and the sampling (repetition penalty, softmax, top-p). |
| `src/runtime/helper.ts`, `src/runtime/jobs.ts` | Software threads, and the work they share. |
| `src/runtime/gpu.js`, `src/runtime/gpu/`, `src/runtime/shaders.js`, `src/runtime/shaders/` | The GPU worker and all WGSL shaders (`gpu.js` is the window the worker starts from, over the nine files of `gpu/`: the device, the weights, the forms checked and chosen, a prompt's block, a token's steps, the requests; the twelve files of `shaders/` hold the shaders by family and the sources' notices, and the worker's files import the ones they run from there; `shaders.js` is the window over all twelve, which the benchmark page's GPU worker and the tools read). |
| `public/coi.js` | The Service Worker: adds the headers for threads, keeps Pyodide and NumPy for offline use. |
| `src/runtime/built.js` and `src/runtime/built/` | What is built and not written: the kernels (`make kernels`) and the Python as two archives (`scripts/python_archive.py`), each named once in a table. |
| `src/runtime/benchmark/`, `src/pages/benchmark.astro`, `src/benchmark/`, `src/benchmark/tables/` | `/benchmark/`, the measurements of one device in one report: the sections' workers, the page and its script's modules, and the modules that write the tables and the report (`src/bench.ts` is their window). |

The build (Astro's, with Vite) links the files of `src/runtime/` into one file a worker, and names every file it
writes by a hash of its content (`_astro/worker.<hash>.js`, `_astro/simdkernel_plain.<hash>.wasm`): a page never runs a
worker of another deployment, and a file that did not change is not fetched again. Only the Service Worker and the
models stay in `public/`, served as they are. The workers are not minified, so a stack in a report names functions as
the sources do.

## Why the forward pass is in JavaScript

Until September 2026, Python ran the layers in order and called the kernels through `ctypes`, working in place on
NumPy memory. Two things moved the loop out of Python:

- Each `ctypes` call cost about 3 µs, and calls between layers added up (6% of a token of llm-jp-3-150m). Moving the
  loop of layers to JavaScript made int8 models 1.15 to 1.26 times faster.
- Pyodide does not expose its own `WebAssembly.Memory`, so JavaScript could not run the kernels on Python's
  memory. The weights now live in a separate WebAssembly memory that `forward.js` owns, and Python only tells it
  where each tensor is. A converted model is written straight into that memory.

Python still does everything around the arithmetic: reading and converting models, the tokenizer, the chat
template, the sampling (through a kernel), and the text that goes back to the page. NumPy remains the fallback
when the kernels cannot be loaded (`?without=kernels`), and the reference that the tests compare with.

## Threads

A page on GitHub Pages cannot send the headers (COOP and COEP) that allow `SharedArrayBuffer`. The Service Worker
(`public/coi.js`) adds them to every response, so after one reload the page is cross-origin isolated and can share
memory between workers. Where that fails, the page runs on one thread.

With shared memory, the forward pass is split among software threads: each matrix product is cut into chunks of
rows that the threads take in turn, and attention is split by head. The page searches for the fastest number of
threads on each device and writes its decision to the console (lines starting with `threads:`). The number is kept
for the next visit, one for each model and device, and checked against its neighbours again on the first answer of
every visit; a search that ran while the GPU was getting ready (its upload and its compiling use the CPU too) is
used, but not kept, and is run again once the GPU is ready.

## Memory

- WebAssembly has 32-bit addresses (4 GB). Where the browser has 64-bit memory (Chrome and Firefox), a model that
  does not fit runs on it, about 10% slower. Where it does not (Safari), the page stores the weights in 6 bits.
- What the forward pass needs besides the weights (the KV cache for the whole context, the activations) is
  computed from the header before the model is loaded (`footprint()` in `forward.js`). The cache starts at 256
  positions and doubles in place, moving each layer's block up into the room it adds, so that at most the whole
  context is held (before, the old blocks stayed next to the new ones while they were copied: 1.5 times the
  context at the last step). The same place decides the type of the KV cache: float32 on one thread; float16 with
  threads, except for a model with grouped-query attention, which keeps float32 unless that would push it out of
  32-bit memory or it needs 64-bit memory anyway (see [performance.md](performance.md#threads)). Where the page asks
  for a shared memory (for threads) and the browser refuses it, or the page is not cross-origin isolated, the model
  runs on one thread with float32, except where float16 keeps it within 32-bit memory and float32 would not, or
  float16 keeps it within a 64-bit memory's 16 GiB and float32 would not: there float16 is kept so that the model
  still reaches the end of its context. (A shared memory the browser grants at a lowered maximum that the model does
  not fit is made a memory that is not shared as well.)
- A Qwen3.5 (hybrid attention) keeps keys and values only for its full-attention layers, one layer in four. The
  others are Gated DeltaNet layers ("linear attention"), which keep a state whose size does not depend on the
  context: a 128 by 128 matrix for each of their heads, and the last four tokens' inputs of a short convolution.
  The matrices are held twice (a step reads one copy and writes the other, so that it can be repeated if a thread
  stops in the middle of it): 38 MB for Qwen3.5 0.8B. Such a model takes its tokens in order from position 0, and
  its layers run on the CPU only.
- An LFM3 (Liquid AI) combines LFM2's short-convolution layers with sliding-window and full attention layers,
  per-head sigmoid output gates (`head_gate`), sandwich RMSNorms after each operator and FFN, and proportional
  partial RoPE on full-attention layers.
- A StableLM uses LayerNorm, partial RoPE, and SwiGLU, with optional q/k/v biases and parallel residual.
- For non-generative typed-decision models, the engine also exposes an all-position final hidden-states path
  (`forwardHidden()` / `hidden_states()`) skipping the classifier matmul, alongside `engine/schema_record.py`
  (`encode_record` and option lexical rows), `engine/joint_head.py` (pure NumPy `JointSchemaHead`), and
  auxiliary `head.bin` storage in OPFS / Cache API (`worker/head.ts`).
- An LFM2 or LFM2.5 (Liquid AI) has convolution layers among its attention layers, in an order its `config.json`
  lists (10 of the 16 layers of LFM2.5 350M). A convolution layer multiplies two parts of a matrix's output with each
  other, runs a three-tap convolution along the tokens over each channel of the result, multiplies that by a third
  part, and applies a second matrix. It keeps no keys and values, only the last two tokens' values (8 KB a layer for
  the 350M; forward.js holds a third row for the token under way, 12 KB), so the memory after the weights is about
  half of what the same model would take with attention in every layer (148 MiB against 308 MiB for the 350M at
  4096 positions). The two matrices go to the threads like any
  other; the step between them is one small kernel on the coordinating thread, which alone touches the kept values,
  so a matrix product that has to be repeated reads what it read before. Such a model also takes its tokens in order
  from position 0, and runs on the CPU only (there is no shader for the convolution yet).
- A SmolLM3 is a Llama in which every fourth layer (3, 7, ... 35 of the 36 of the 3B) does not turn q and k by RoPE
  at all; its `config.json` lists which. The file is a Llama's byte for byte and the conversion's options name the
  layers (`unturned`), so a reader that ignored them would run it as a Llama and write worse text without an error.
  The CPU skips the rotation in those layers; the GPU shaders are the Llama's, given 0 as the number of values a head
  turns there (as GPT-2 has everywhere).
- The model's WebAssembly memory is reused when another model is chosen: Chromium would not create a third
  WebAssembly memory on one page. Before the next model loads, the page also waits (up to 5 seconds) for the GPU
  worker of the last one to let go of its buffers and its device.

## Downloading and converting

- The site's models are split into parts of 8 MiB and fetched over 8 connections while Pyodide loads.
- Hugging Face models are fetched in parts of 8 or 16 MiB over 6 connections, in the order of the file, and each
  tensor is converted when it arrives. The download is never held as a whole: the peak is about the converted
  model.
- 196 of the 217 Hugging Face entries in the list are fetched as a GGUF (170 as Q8_0, the Ternary Bonsai models as
  ternary files, the 1-bit Bonsai models as Q1_0, 19 in llama.cpp's blocks, Q4_K_M, Q2_K or IQ2), with the
  vocabulary and the configuration of the original repository: Q8_0 is about half the download and the same weights
  to within the rounding of the scales; the ternary, 1-bit and block files are kept as they are. Each GGUF was compared with its original tensor by tensor before it replaced it, one file at a time:
  two GGUFs from the same publisher can differ (Qwen's own GGUFs of Qwen3 0.6B and 1.7B did not match their
  originals, so those two come from another publisher).
- Converted models are kept in the browser (OPFS, or the Cache API), so the next visit fetches nothing.

## The GPU

Where the browser has WebGPU in a worker, `forward.js` starts a GPU worker for each model. It copies the int8
weights of the layers to the GPU (and the classifier and the embeddings, where the answer can run there too),
checks each shader against JavaScript on this device, and times them. Then the blocks of a prompt (up to 64
tokens) and the tokens of the answer (4 in one submission, each sampled on the GPU with the random number the CPU
drew for it) run on the GPU where that was measured faster than the CPU. The keys and values one side computes are
copied to the other, so either can go on from any position. See [webgpu.md](webgpu.md).

## The tokenizers

The engine reads four kinds of tokenizer: llama2.c's BPE, sentencepiece's Unigram, byte-level BPE (including `qwen.tiktoken` and GPT-2's
kind, with the pre-tokenizers of GPT-2, SmolLM2, Qwen, Llama 3, Qwen3.5 and MiniCPM5). They are compared with the real ones (Hugging
Face's `tokenizers` and `sentencepiece`) on every character (for sentencepiece, those of the Basic Multilingual
Plane) and on random texts. A sentencepiece model's normalizer is its own map, carried in the converted tokenizer,
and the added tokens of a `tokenizer.json` are read as one token wherever they are written, as the real ones do.
The few differences known today (the space before the first word that a few tokenizers leave out and the page
always writes, and special tokens typed in a prompt, which the page reads as text unless its chat format writes
them) are recorded in [docs/agents/findings.md](agents/findings.md). Their speed is in [performance.md](performance.md#the-tokenizer).
