# 全モデル族 対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision・Audio / Speculative / Branch）

`schema/families.json` と `src/python/convert/families/__init__.py` に登録されている **全 28 モデル族**（35 `model_type`・14 `arch` レイアウト。旧 18 族構成から拡張済み）について、主要 6 機能の対応状況を現行コードベースから照合して整理した技術リファレンス（T2967）。

## 凡例

- **○**: フル対応
- **△**: 条件付き・一部制限あり（注記参照）
- **—**: 非対応 / 該当なし（例: KV キャッシュ非使用の O(1) RNN）

## 1. 全 28 モデル族 機能マトリクス

| # | モデル族 | `arch` | CPU / WASM | WebGPU | Q8 KV (`Q8_0`) | Vision / Audio | Speculative | Branch（会話分岐） | 主な特徴・制約 |
|---:|---|---|---|---|---|---|---|---|---|
| 1 | **Llama** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | RoPE 可変（llama3/linear/yarn） |
| 2 | **Mistral** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | Safetensors 中心（`gguf: null`） |
| 3 | **Granite** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | RoPE 可変 |
| 4 | **SmolLM3** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | RoPE 可変 |
| 5 | **Qwen** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | RoPE 可変 |
| 6 | **Qwen2** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | RoPE 可変 |
| 7 | **Qwen3** | `llama` | ○ | ○ | ○ | ○（Vision: `qwen3vl_merger`） | ○ | ○（KV 巻戻し） | mmproj GGUF で画像入力対応 |
| 8 | **Qwen3 MoE** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | MoE（`src/runtime/gpu/moe.ts`） |
| 9 | **Ergo** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | `ergo_moe.wgsl` / `ergo_residual.wgsl` |
| 10 | **Mixtral** | `llama` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | MoE（`gguf: null`） |
| 11 | **Qwen3.5** | `qwen35` | ○ | △（トークン経路） | △（Attention 層のみ） | ○（Vision: `qwen35vl_merger`） | —（状態巻戻し不可） | △（UI ○ / 再 Prefill） | `stateful: linear`、`_WHOLE` 対応 |
| 12 | **Qwen3.5 MoE** | `qwen35` | ○ | △（トークン経路） | △（Attention 層のみ） | ○（Vision: `qwen35vl_merger`） | —（状態巻戻し不可） | △（UI ○ / 再 Prefill） | `stateful: linear` + MoE |
| 13 | **Qwen4** | `qwen35` | ○ | △（トークン経路） | △（Attention 層のみ） | ○（Vision: `qwen4vl_merger` / `qwen4exp_merger`） | —（状態巻戻し不可） | △（UI ○ / 再 Prefill） | `stateful: linear`、`_WHOLE` 対応 |
| 14 | **LFM2** | `lfm2` | ○ | △（トークン経路） | △（Attention 層のみ） | — | —（状態巻戻し不可） | △（UI ○ / 再 Prefill） | `stateful: convolution` |
| 15 | **LFM3** | `lfm3` | ○ | △（トークン経路） | △（Attention 層のみ） | — | —（状態巻戻し不可） | △（UI ○ / 再 Prefill） | `stateful: convolution` + Sliding Window |
| 16 | **Gemma 2** | `gemma2` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | Sliding Window + 大域層 |
| 17 | **Gemma 3** | `gemma3` | ○ | ○ | ○ | △（`_WHOLE` 言語部抽出） | ○ | ○（KV 巻戻し） | Sliding Window + RoPE 可変 |
| 18 | **Gemma 4** | `gemma4` | ○ | ○ | ○ | △（Audio Tower / `_WHOLE`） | ○ | ○（KV 巻戻し） | `engine/audio.py` で音声入力対応 |
| 19 | **Spark-X2.5** | `spark` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | Sliding Window + 層別 RoPE |
| 20 | **PLaMo 3** | `plamo3` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | Sliding Window + RoPE 可変 |
| 21 | **BitNet** | `bitnet` | ○ | △（ternary 経路） | ○ | — | ○ | ○（KV 巻戻し） | 1.58-bit (`i2_s`)、sub-norm 時は一部 CPU 併用 |
| 22 | **Phi-3** | `phi3` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | LongRoPE 対応（`gguf: null`） |
| 23 | **StableLM** | `stablelm` | ○ | △（`REASONS.pair`） | ○ | — | ○ | ○（KV 巻戻し） | `layer_norm` + `gated_ffn` 組合せで GPU ブロック経路制限 |
| 24 | **GPT-2** | `gpt2` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | 固定位置埋め込み（外挿不可） |
| 25 | **GPT-NeoX** | `neox` | ○ | ○ | ○ | — | ○ | ○（KV 巻戻し） | `layer_norm` + 部分 RoPE |
| 26 | **DeepSeek MLA** | `llama` | ○ | ○（専用 WGSL） | △（圧縮 Latent KV） | — | ○ | ○（KV 巻戻し） | `mla_attn.wgsl` / `engine/mla.py` |
| 27 | **Llama 4** | `llama` | ○ | △（専用 WGSL） | ○ | — | ○ | ○（KV 巻戻し） | iRoPE + Chunked Attention + Shared MoE（`llama4_attn.wgsl`） |
| 28 | **RWKV-7** | `llama` | ○ | —（CPU/WASM のみ） | —（KV 非使用） | — | —（状態巻戻し不可） | △（UI ○ / 再 Prefill） | O(1) 定数状態 RNN（`kv_cache_free`） |

> **補足（非 LLM 専用アーキテクチャ）**: 音声認識（ASR）用の **Whisper / Moonshine**（`src/python/engine/asr.py`・`src/python/convert/families/whisper.py`）および日英翻訳用の **Marian MT**（`src/python/engine/marian.py`）は独立した Encoder-Decoder 経路で動作するため上記 28 LLM 族の表とは別枠で管理される。

## 2. 各機能の詳細と正本ソース参照

| 機能 | 実装の要点 | 参照ファイル |
|---|---|---|
| **モデル族定義・レイアウト** | 全 28 族（35 `model_type`）と 14 `arch` の定義・制約 | `schema/families.json`, `src/python/convert/families/__init__.py`, `src/python/engine/layout.py`, `src/python/engine/layouts.py` |
| **CPU / WASM 推論** | Python/NumPy 正本エンジンと WASM SIMD128 ランタイム | `src/python/engine/model.py`, `src/python/engine/modelforward.py`, `src/python/engine/llama4.py`, `src/python/engine/mla.py`, `src/python/engine/rwkv7.py`, `src/runtime/forward/` |
| **WebGPU 推論** | デバイス適合判定（`gpufit`）、トークン/ブロック実行、専用 WGSL シェーダ（MoE・Stateful・MLA・Llama 4・Ternary） | `src/runtime/forward/gpufit.ts`, `src/runtime/gpu/block-layers.ts`, `src/runtime/gpu/tokenrun.ts`, `src/runtime/gpu/linear.ts`, `src/runtime/gpu/convolution.ts`, `src/runtime/gpu/moe.ts`, `src/runtime/shaders/wgsl/` |
| **Q8 KV キャッシュ (`Q8_0`)** | 32 要素ブロック対称量子化（1.0625 B/elem、FP16 比 46.875% 削減）。ハイブリッド族は Attention 層のみ適用、MLA は Latent 圧縮、RWKV-7 は非使用 | `src/python/engine/kv_q8.py`, `src/python/engine/kv_cache.py`, `src/runtime/shaders/kv-q8-0.ts`, `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` |
| **Vision / Audio マルチモーダル** | Vision は `mmproj` GGUF（`qwen3vl_merger`, `qwen35vl_merger`, `qwen4vl_merger`, `qwen4exp_merger`）＋ WebGPU ViT シェーダ。Audio は Gemma 4 Audio Tower 前処理（16 kHz PCM / STFT / log-Mel） | `src/python/engine/mmproj.py`, `src/python/engine/mmproj_vision.py`, `src/runtime/gpu/vision.ts`, `src/runtime/worker/vision.ts`, `src/runtime/shaders/wgsl/vit_attn.wgsl`, `src/python/engine/audio.py` |
| **Speculative Decoding** | Draft モデルが $k$ トークン提案し Target モデルがバッチ検証（Greedy / Stochastic Rejection Sampling）。同一トークナイザ＋`truncate_kv_cache()` による KV 巻戻しが前提のため、Stateful/RNN 族は非対応 | `src/python/engine/speculative.py`, `src/python/engine/kv_cache.py` |
| **Conversation Branching** | 会話ツリー UI（`< 1/2 >` 切替・編集再生成）は全 28 族で利用可能。Prefix KV 巻戻しによる高速分岐は純 KV キャッシュ族で有効、Stateful/RNN 族は分岐時に先頭から再 Prefill | `src/page/branches.ts`, `src/python/engine/branches.py`, `src/python/engine/kv_snapshot.py`, `src/runtime/worker/kv-snapshot.ts` |

## 3. 整合検証コマンド

```bash
PYTHONPATH=src:src/python pytest -q tests/unit/test_families.py
python3 scripts/gen_family_constraints.py --check
python3 scripts/gen_schema.py --check
python3 scripts/validate_wgsl.py
```
