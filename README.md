# Pyodide LLM

Browser-local LLM inference combining WebAssembly SIMD / WebGPU compute kernels with Python ([Pyodide](https://pyodide.org/)) and an optional Pyodide-zero TypeScript runtime. Nothing leaves the browser.

Live site: **https://takano32.github.io/pyodide-llm/** (benchmarks at `/benchmark/`, structured decisions at `/decide/`).

## Stack & Architecture

- **Frontend**: [Vite](https://vite.dev/) 8 MPA (`index.html`, `benchmark/index.html`, `decide/index.html`) + [Preact](https://preactjs.com/) + `@preact/signals`, local lazy `marked` + `DOMPurify` + on-demand `KaTeX`/`Shiki`.
- **Compute Core**: AssemblyScript WASM SIMD / relaxed SIMD / Memory64 kernels (`kernels/`), multi-threaded via `SharedArrayBuffer` (`public/coi.js` Service Worker), and WebGPU WGSL shaders (`src/runtime/shaders/`).
- **Catalog & Schema**: Declarative split model catalog (`catalog/models.json` -> `catalog/generated/{index,recipes}.json`) and 3-language SSOT (`schema/{packings,families}.json` -> Python / TS / AssemblyScript).
- **Workspaces**: `npm workspaces` + TS Project References (`packages/{contracts,kernels,models,runtime,python}`, `apps/web`).

See [docs/architecture.md](docs/architecture.md), [docs/quantization.md](docs/quantization.md), [docs/performance.md](docs/performance.md), and [docs/webgpu.md](docs/webgpu.md).

## Models

Three groups in the model list (`?model=<id>` opens directly; downloads > 500 MB ask first; converted models are cached in OPFS / Cache API):

- **Models of this site**: `tiny-lm`, `llm-jp-3-150m`, TinyStories (`260K`–`42M`).
- **Unquantized originals**: float16 / float32 baselines.
- **From Hugging Face, converted in this browser** (2146 entries, from 16 MB Pythia to 14B, 1–2 bit 27B–32B Dense, and 30B–35B MoE models). Fetched from huggingface.co (for 2115 of them a GGUF: Q8_0, ternary PQ2_0/PTQ1_0, 1-bit Q1_0, or llama.cpp K/IQ blocks), converted in-browser, and cached locally.

### Custom Models (`?hf=`, `?checkpoint=`, local files)

- `?hf=<owner>/<repo>` (optional `&revision=`, `&file=`, `&template=`): What it reads: the families Llama, Mistral, Granite, SmolLM3, Qwen, Qwen2, Qwen3, Qwen3 MoE, Ergo, Mixtral, Qwen3.5, Qwen3.5 MoE, Qwen4, LFM2, LFM3, Gemma 2, Gemma 3, Gemma 4, Spark-X2.5, PLaMo 3, BitNet, Phi-3, StableLM, GPT-2, GPT-NeoX, DeepSeek MLA, DeepSeek V3, Llama 4, RWKV-7, gpt-oss, Cohere, Cohere2, GLM-4, GLM-4 MoE, EXAONE, EXAONE 4, OLMo, OLMo 2, OLMoE, Moonlight, Kimi-VL, ERNIE 4.5, ERNIE 4.5 MoE, Seed-OSS, Hunyuan, MiniMax, Falcon-H1, Nemotron-H, Jamba, Bamba, Granite 4.0 Hybrid, InternLM2, InternLM3, Gemma, Falcon, StarCoder2, Baichuan, MPT, BLOOM, OPT, Arcee, Apertus, DBRX, Arctic, Mamba, Mamba-2, Falcon-Mamba, Zamba, Zamba2, RecurrentGemma, RWKV-6, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Llama 3.2 Vision, Pixtral, Mistral 3, SigLIP, SigLIP 2, DINOv2, BERT, Nomic-BERT, ModernBERT, RoBERTa, XLM-RoBERTa, DeBERTa-v2, BGE-M3, MPNet, DistilBERT, ALBERT, ELECTRA, T5, mT5, UMT5, ByT5, T5Gemma, BART, mBART, NLLB, M2M-100, Marian, Qwen3-Next, Kimi K2, GLM-4.5, Bailing MoE, Step-3, dots.llm1, Grok, Cohere3, Kokoro, Orpheus, Chatterbox, Bark, F5-TTS, Phi, Phi-2, PLaMo 2, XVERSE, Persimmon, CodeGen, Granite Hybrid, LLaVA, LLaVA-NeXT, InternVL, SmolVLM, Idefics3, PaliGemma, Gemma 3n, Aya Vision, Molmo, Florence-2, Janus, Chameleon, Emu3, Whisper, Wav2Vec2, HuBERT, Parakeet, Voxtral, Moshi, Qwen2.5-Omni, Qwen3-Omni, Yuan 2.0, TeleChat, MAP-Neo and Muse Glimmer (safetensors shards + `tokenizer.json`/`tokenizer.model`/`spiece.model`, or single `.gguf`).
- `?checkpoint=<url>&tokenizer=<url>`: llama2.c format over CORS range requests.
- Local folder/file drop: reads files in place without uploading.

## Python Package Quickstart (`pyodide_llm`)

Build or install the Pure Python Wheel (`numpy>=1.24` only) for CPython, Pyodide, or JupyterLite:

```bash
pip install .
# or build a .whl for micropip / JupyterLite:
pip wheel --no-build-isolation --no-deps . -w dist-wheel/
```

```python
import pyodide_llm

model = pyodide_llm.load("model.bin", "tokenizer.bin")
print(model.generate("Once upon a time", max_tokens=64))
```

See [docs/python-api.md](docs/python-api.md) for streaming (`stream()`), translation (`translate()`), structured JSON Schema decisions (`decide()`), and JupyterLite notebook examples.

### Unified CLI (`python -m pyodide_llm`)

Run chat, batch translation, checkpoint conversion, and structured evaluation directly from CPython (auto-detecting local `simdkernel.so` with pure-NumPy fallback):

```bash
python -m pyodide_llm chat -m model.bin -t tokenizer.bin -p "Hello"
printf "Hello\nWorld\n" | python -m pyodide_llm translate -m en-ja.bin --src-vocab spm.model --batch --json
python -m pyodide_llm convert -i ./hf-model -o ./out/model --dtype int8
cat cases.jsonl | python -m pyodide_llm eval -m model.bin -t tokenizer.bin -i - --json
```

See [docs/cli.md](docs/cli.md) for all subcommands, pipe usage, `--json` output, and exit codes.

## Development

Requirements: Node.js 26+ (`.nvmrc`) and Python 3 with NumPy.

```bash
make run           # build models + kernels and start Vite dev server (:8080)
make kernels       # compile WASM SIMD kernels into src/runtime/built/
npm run build      # Vite 8 MPA production build -> dist/
npm run types      # strict TypeScript checks + tsc -b
npm run lint       # Biome + ruff + pyright
npm run contracts  # workflows, docs, schema/codegen drift, WGSL validation, Vitest
python -m pytest tests -q --ignore=tests/browser
```

Documentation, changelog, and task ledger: [docs/](docs/README.md), [CHANGELOG.md](CHANGELOG.md), [AGENTS.md](AGENTS.md), [docs/agents/](docs/agents/README.md), [TASKS.md](TASKS.md).

## Kernel Naming (ggml-style)

| Operation | Plain (`simdkernel` / `blockkernel`) | Relaxed SIMD (`*_relaxed_*`) |
|---|---|---|
| Float32 GEMV | `mul_mat_vec_f32` | — |
| Int8 GEMV / GEMM | `mul_mat_vec_q8`, `mul_mat_vec_q8_f32` | `mul_mat_vec_q8`, `mul_mat_q8` |
| Int6 GEMV | `mul_mat_vec_q6` | `mul_mat_vec_q6` |
| Ternary GEMV / GEMM | `mul_mat_vec_t2` | `mul_mat_vec_t2`, `mul_mat_t2`, `mul_mat_vec_t2_i16`, `mul_mat_t2_i16` |
| 1-bit GEMV / GEMM | `mul_mat_vec_b1` | `mul_mat_vec_b1`, `mul_mat_b1` |
| GGUF super-blocks | `mul_mat_vec_sb` | `mul_mat_vec_sb`, `mul_mat_sb`, `mul_mat_sb_wide` |
| Norms / Residual / Attention | `rms_norm`, `norm`, `add`, `flash_attn`, `flash_attn_f16`, `flash_attn_capped`, `flash_attn_f16_capped` | — |

## License

[Mozilla Public License 2.0](LICENSE). Third-party notices are retained alongside their code (`src/python/llm.py`, `src/runtime/shaders/`).
