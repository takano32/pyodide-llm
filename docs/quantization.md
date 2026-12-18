# Quantization Specification

Active weight formats, super-block layouts, activation quantization rules, and conversion invariants for `pyodide-llm`. The machine-readable source of truth for all packing parameters is [../schema/packings.json](../schema/packings.json). For throughput trade-offs see [performance.md](performance.md); for GPU shader support see [webgpu.md](webgpu.md).

## Packing Layouts (`schema/packings.json`)

Constants: `superblock_weights = 256`, `codebook_bytes = 33808`, `block_tables_bytes = 34992`.

### Native Packings

| Name | Block size | Data B | Scale | Total B/block | Bits/weight | Activations (`takes`, `xs_bytes`) | GPU (`as` / `alone` / `dot`) |
|---|---:|---:|---|---:|---:|---|---|
| `int8` | 32 | 32 | float32 (4 B) | 36 | 9.0 | `biased`, 4 B | `int8` / yes / no |
| `int6` | 32 | 24 | float32 (4 B) | 28 | 7.0 | `biased`, 4 B | `int8` / no / no |
| `ternary` | 128 | 32 | float16 (2 B) | 34 | 2.125 | `interleaved`, 8 B | `ternary` / yes / yes |
| `binary` | 128 | 16 | float16 (2 B) | 18 | 1.125 | `interleaved`, 8 B | `ternary` / yes / yes |

### Native GGUF Super-Blocks

All GGUF K-quant and IQ super-blocks hold **256 weights** with embedded scales (`scale_bytes = 0`), take `summed` activations (`xs_bytes = 16`), run natively in WASM SIMD and WebGPU DP4A kernels without widening to `int8`, require DP4A (`gpu.dot = true`), and do not use GPU-only mode (`gpu.alone = false`).

| Name | `ggml_type` | Bytes/block | Bits/weight |
|---|---:|---:|---:|
| `Q2_K` | 10 | 84 | 2.625 |
| `Q3_K` | 11 | 110 | 3.4375 |
| `Q4_K` | 12 | 144 | 4.5 |
| `Q5_K` | 13 | 176 | 5.5 |
| `Q6_K` | 14 | 210 | 6.5625 |
| `IQ1_S` | 19 | 50 | 1.5625 |
| `IQ1_M` | 29 | 56 | 1.75 |
| `IQ2_XXS` | 16 | 66 | 2.0625 |
| `IQ2_XS` | 17 | 74 | 2.3125 |
| `IQ2_S` | 22 | 82 | 2.5625 |
| `IQ3_XXS` | 18 | 98 | 3.0625 |
| `IQ3_S` | 21 | 110 | 3.4375 |
| `IQ4_XS` | 23 | 136 | 4.25 |

## Native Weight Formats and Math

### `int8`
- **Quantization**: Symmetric per-group-of-32 scaling where $s = \max_i |w_i| / 127$ (float32) and $q_i = \text{round}(w_i / s) \in [-127, 127]$.
- **GGUF `Q8_0` ingest**: `Q8_0` (int8 + float16 scale per 32) converts to `int8` without loss.
- **Execution**: Multiplied directly as int8 without widening to float32.

### `int6`
- **Representation**: Each 6-bit weight is an `int8` whose lowest 2 bits are zero, paired with scale $s / 4$. Packing 32 values into 24 bytes yields 28 B/block (7/9 the size of `int8`).
- **Selection policy**: Used automatically only when `int8` does not fit (Safari without `memory64`, or low-memory devices). Because `int6` is ~0.4–0.6× the speed of `int8` and widens to `int8` on GPU upload, `memory64`-capable browsers stay on `int8`. Override manually with `?bits=6` or `?bits=8`.
- **Uniform 4-bit / 5-bit rejected**: Uniform 4-bit (+10% to +48% PPL) and 5-bit (up to +9.9% PPL) exceeded the quality budget; `int6` caps loss at ~1–3.4% and drops to ~1–1.7% on 1B+ models.

### `ternary` (2-bit, `PQ2_0` / `PTQ1_0`)
- **Representation**: Exact ternary weights $w \in \{-s, 0, +s\}$ per block of 128 with one float16 scale. Stored as 2-bit unsigned codes $c = w/s + 1 \in \{0, 1, 2\}$ (32 B data + 2 B scale = 34 B/block).
- **Strict ingest**: The converter refuses any weight not in $\{-s, 0, +s\}$ so non-ternary models cannot be misclassified. `PTQ1_0` (base-3, 5 weights/byte, 28 B/128) unpacks to the exact same bytes as `PQ2_0` at load time (prefer `PTQ1_0` for downloads to save ~18% transfer size).
- **Kernel math**: Activations are interleaved once per token to match the 4-way shift/mask lane layout of 64 weights. Because codes $c \ge 0$ are non-negative, activations retain full 8-bit precision; the $+1$ offset contribution ($s \sum x$) is subtracted once per token rather than per weight row.

### `binary` (1-bit, `Q1_0`)
- **Representation**: Exact binary weights $w \in \{-s, +s\}$ per block of 128 with one float16 scale (16 B data + 2 B scale = 18 B/block).
- **Execution**: Native CPU 1-bit kernel produces bit-identical logits to the ternary kernel while halving weight memory. On WebGPU, signs are expanded to ternary codes during buffer upload.

### OCP `MXFP4` (`ggml_type = 39`, ingest decoder)
- **Representation**: Microscaling 4-bit floating point (`E2M1` nibbles + 1-byte `E8M0` shared exponent per block of 32 weights = 17 B/block interleaved, or split `blocks`/`scales` tensors in safetensors).
- **Ingest**: Decoded via `src/python/convert/mxfp4.py` (`SOURCES["MXFP4"]`) for Amazon Ergo and MXFP4 GGUF/safetensors checkpoints.

## Activation Quantization and Outlier Protection

Activations entering each matrix product are quantized per group of 32.

- **Selectable modes** (settings panel or `?activations=`):
  - `7` (default with WASM relaxed SIMD): 7-bit activations everywhere (~30% faster on `int8`).
  - `7-out`: 8-bit on attention output projection (`wo`), 7-bit elsewhere.
  - `7-down`: 8-bit on MLP down projection (`w2`), 7-bit elsewhere.
  - `8` (default without relaxed SIMD, e.g., Safari/WebKit): 8-bit everywhere.
- **Classifier outlier extraction**: Before quantizing the classifier input, if
  $$\max(\text{norm\_weight}) \ge 4 \times \text{median}(\text{norm\_weight})$$
  (e.g., GPT-2 final LayerNorm), the 8 channels with the largest norm weights are extracted and multiplied in float32 separately so a single extreme channel does not zero out the other 31 values in its group of 32.

## Conversion and Numerical Invariants

- **GGUF validation (`tests/eval/gguf_check.py`)**: Every tensor row in an ingested GGUF must be within **0.05 relative error** of the original tensor, llama.cpp's `Q8_0` of the original, or `Q8_0` of the float16-rounded original. Validate per file, not per publisher (publishers can mix valid and degraded GGUFs across sizes).
- **Rotated-basis ternary models** (e.g., Ternary Bonsai 2 27B): Weights are stored in a rotated basis; the engine applies per-channel sign flips and a Walsh-Hadamard transform over blocks of 1,024 values to activations on the fly (inverting the rotation on weights would destroy ternarity).
- **Qwen3.5 GGUF quirks**:
  - `llama.cpp` bakes the $+1$ RMSNorm offset into stored norm weights and stores `A_log` as $-\exp(A_{\text{log}})$; the converter consumes both directly.
  - For models with 2 value heads per key head (4B/9B), `llama.cpp` orders value heads differently from Hugging Face across 8 tensors per linear-attention layer; the converter reorders them losslessly.
- **RMSNorm epsilon**: Always preserve the model's exact `rms_norm_eps`. Models with very small early-layer residual RMS (e.g., LFM2.5, RMS 0.006–0.03) shift logits severely if `1e-6` is substituted for `1e-5`.
- **First token / BOS**: Always use the model's real chat-template start token or declared BOS (e.g., `<|im_start|>` for Qwen3.5 rather than `<|endoftext|>`, explicit BOS for DeepSeek-R1 Distill Qwen). A mismatched first token severely degrades state-space / linear-attention models and amplifies quantization variance.
- **KV cache**: Float16 KV cache is perplexity-equivalent to float32 (see [performance.md](performance.md) for CPU/GPU selection rules).

## Verification Tools

- `node tests/eval/perplexity.ts` — perplexity comparison across activation/weight modes.
- `python3 tests/eval/gguf_check.py` — tensor-by-tensor GGUF fidelity check against safetensors originals.

## Extended Quantization & Mixed-Precision Profiles (T3137.2)

- **bitsandbytes 8-bit (`LLM.int8()`)**: Supported in `src/python/convert/quant_formats.py` (`dequantize_bnb_8bit`).
- **AWQ / GPTQ 2/3/4/8-bit**: Generalized pack/unpack/dequantization in `src/python/convert/awq_gptq.py` and `src/python/convert/readers.py`.
- **Automatic mixed-precision profiles**: Standardized in `src/python/convert/imatrix.py` (`balanced`, `quality`, `compact`, `uniform_int8`, `uniform_int6`) connecting `scripts/calc_imatrix.py` and `scripts/quantize.py`.
