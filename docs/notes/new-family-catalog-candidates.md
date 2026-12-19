# 新規対応ファミリー 代表モデル候補調査ノート（`catalog/models.json` 追加準備）

- **調査日**: 2026-12-18（T3113）
- **対象範囲**: `docs/notes/family-support-matrix.md` でサポート済みだが、現行 `catalog/models.json`（全 2,121 件）に実質未収録の 11 カテゴリ（Cohere / GLM-4 / EXAONE / OLMo / InternLM / Mamba・Hybrid / Encoder / Reranker / Seq2Seq / VLM / Audio）
- **検証方法**: Hugging Face Hub API（`/api/models/<repo>?blobs=true` および `/raw/<sha>/config.json`）に対してライブ照会を実施し、`gated` 状態・40 桁 commit SHA・ライセンス表記・`config.json` の `model_type` / `max_position_embeddings`・`tokenizer.json` 有無・単一ファイル GGUF / Safetensors の実バイト数を確認した。

---

## 1. 調査サマリーと追加優先度 Tier

現行 `catalog/models.json` は Llama / Qwen / Gemma / Mistral / LFM / Granite / Phi / StableLM / GPT-2 / GPT-NeoX / SmolLM / DeepSeek 等が中心であり、対象 11 カテゴリのネイティブアーキテクチャは未収録である（既存の `internlm` 1 件は Qwen ベース蒸留、`vl` 27 件は LFM2.5-VL / LFM3-VL）。

ブラウザ推論（ダウンロード容量・メモリ・単一ファイル完結性）とライセンス明確性の観点から、候補を 3 つの Tier に整理した。

| Tier | 位置づけ | 代表候補（すべて `gated: false` 確認済み） |
| --- | --- | --- |
| **Tier 1（即時追加候補）** | 小型〜中型（約 0.3 GB〜4.2 GB）・単一ファイル GGUF または単一 Safetensors・非ゲート・自己回帰テキスト生成として既存 UI / 変換経路に直結 | `LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF` (Q4_K_M 812 MB), `allenai/OLMo-2-0425-1B-Instruct-GGUF` (Q4_K_M 936 MB), `lmstudio-community/AMD-OLMo-1B-SFT-DPO-GGUF` (Q4_K_M 734 MB), `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` (Q4_K_M 315 MB), `tiiuae/Falcon-H1-1.5B-Instruct-GGUF` (Q4_K_M 945 MB), `ai21labs/AI21-Jamba-Reasoning-3B-GGUF` (Q4_K_M 1.93 GB), `zai-org/glm-edge-1.5b-chat-gguf` (Q4_K_M 980 MB), `internlm/internlm2_5-1_8b-chat-gguf` (FP16 3.78 GB / Q3_K_M 964 MB), `CohereLabs/tiny-aya-global-GGUF` (Q4_K_M 2.14 GB) |
| **Tier 2（中型・VLM・要調整候補）** | 4〜6 GB 級 GGUF（デスクトップ向け `needs` 指定）、または VLM で `hf.mmproj` 併用、あるいは `vocabulary` リポジトリがゲート付きのため GGUF 埋め込みトークナイザ確認が必要 | `bartowski/c4ai-command-r7b-12-2024-GGUF`, `bartowski/aya-expanse-8b-GGUF`, `unsloth/GLM-4-9B-0414-GGUF`, `allenai/OLMoE-1B-7B-0125-Instruct-GGUF`, `bartowski/internlm3-8b-instruct-GGUF`, `sillykiwi/Bamba-9B-v2-Q4_K_S-GGUF`, `ggml-org/SmolVLM2-256M-Video-Instruct-GGUF`, `ggml-org/SmolVLM-500M-Instruct-GGUF`, `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF`, `ggml-org/InternVL3-1B-Instruct-GGUF`, `abetlen/paligemma-3b-mix-224-gguf` |
| **Tier 3（非自己回帰・専用タスク候補）** | Encoder / Reranker / Seq2Seq / Audio（Whisper・Kokoro）。変換器は対応済みだが、チャット生成 UI 以外のタスク種別（埋め込み・リランク・翻訳・ASR/TTS）のカタログ表現整備と合わせて導入 | `BAAI/bge-small-en-v1.5`, `nomic-ai/nomic-embed-text-v1.5-GGUF`, `Alibaba-NLP/gte-modernbert-base`, `cstr/gte-modernbert-base-GGUF`, `ggml-org/bge-m3-Q8_0-GGUF`, `gpustack/bge-reranker-v2-m3-GGUF`, `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, `google/flan-t5-small`, `facebook/bart-base`, `openai/whisper-tiny`, `hexgrad/Kokoro-82M` |

---

## 2. ファミリー別 ライブ検証済み候補一覧

> サイズ表記はバイト実測値（SI 換算 MB / GB 併記）。`revision` は 2026-12-18 時点の 40 桁 commit SHA。

### 2.1 Cohere (`cohere` / `cohere2`)

- **ゲート状況の注意点**: Cohere 公式の Safetensors リポジトリ（`CohereLabs/c4ai-command-r7b-12-2024`, `CohereLabs/aya-expanse-8b`, `CohereLabs/tiny-aya-global`）はいずれも `gated: "auto"`。一方、公式 GGUF リポジトリ `CohereLabs/tiny-aya-global-GGUF` およびコミュニティ GGUF（`bartowski/*`）は `gated: false` で取得可能。
- GGUF 採用時は、元リポジトリが `gated: "auto"` であるため `hf.vocabulary` を外部参照せず GGUF 内蔵トークナイザを利用する構成の検証が必要。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `cohere2` | `CohereLabs/tiny-aya-global-GGUF` | `a602ea7eeec3a4ad6f77a1b8cf6a53512824922b` | *(GGUF)* | GGUF `tiny-aya-global-q4_k_m.gguf` | 2,143,977,056 (2.14 GB) | `cc-by-nc-4.0` | `false` | 公式非ゲート GGUF。ブラウザ向け最有力 |
| `cohere2` | `bartowski/c4ai-command-r7b-12-2024-GGUF` | `bfc7a934c45cb839d84c8ca01d87f1cfa51aaa3f` | *(GGUF)* | GGUF `c4ai-command-r7b-12-2024-Q4_K_M.gguf` | 5,057,009,792 (5.06 GB) | `cc-by-nc-4.0` | `false` | 7B 級。デスクトップ向け (`needs: 8`〜`16`) |
| `cohere` | `bartowski/aya-expanse-8b-GGUF` | `f9d62ed0c58e6f2ae17975df990b1b8a4013b596` | *(GGUF)* | GGUF `aya-expanse-8b-Q4_K_M.gguf` | 5,056,982,720 (5.06 GB) | `cc-by-nc-4.0` | `false` | `command-r` (`cohere`) 系多言語 8B |

### 2.2 GLM-4 (`glm4` / `chatglm`)

- `zai-org/GLM-4-9B-0414`（旧 `THUDM/GLM-4-9B-0414` と同一 SHA）は MIT ライセンス・`model_type: "glm4"` で明確。
- 小型ブラウザ向けには `zai-org/glm-edge-1.5b-chat`（単一 Safetensors 3.19 GB / `model_type: "glm"`）および公式 GGUF `zai-org/glm-edge-1.5b-chat-gguf`（Q4_K_M 980 MB）があるが、`config.json` の `model_type` が `"glm"` である点に留意（`FAMILIES` 側は `"glm4"` / `"chatglm"` 登録のため、Safetensors 直接変換時は `model_type` マッピング確認が必要）。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `glm4` | `unsloth/GLM-4-9B-0414-GGUF` | `40a17a0c8f24664ddd851dafd03935553c25a57e` | `glm4` | GGUF `GLM-4-9B-0414-Q4_K_M.gguf` | 6,166,574,944 (6.17 GB) | `mit` | `false` | `config.json` 同梱、`ctx=32768` |
| `glm4` | `bartowski/THUDM_GLM-4-9B-0414-GGUF` | `211924cd949e153b1017ed635e5b127d0b594e6f` | *(GGUF)* | GGUF `THUDM_GLM-4-9B-0414-Q4_K_M.gguf` | 6,166,574,464 (6.17 GB) | `mit` | `false` | `vocabulary`: `zai-org/GLM-4-9B-0414` (`645b8482...`) |
| `glm4` (edge) | `zai-org/glm-edge-1.5b-chat-gguf` | `5fee502f1f6312dde56281cc8c5c0db2254198a9` | *(GGUF)* | GGUF `ggml-model-Q4_K_M.gguf` | 980,470,144 (980 MB) | `glm-4` (`other`) | `false` | 公式 1.5B GGUF。`vocabulary`: `zai-org/glm-edge-1.5b-chat` (`7b201d3c...`, `ctx=8192`) |
| `chatglm` | `THUDM/chatglm3-6b` | `e9e0406d062cdb887444fe5bd546833920abd4ac` | `chatglm` | Safetensors 7分割 (12.49 GB) | 12,487,194,904 | *(要ライセンス確認)* | `false` | 7分割かつ `tokenizer.json` なしのため検証参照用 |

### 2.3 EXAONE (`exaone` / `exaone4`)

- LG AI Research 公式リポジトリから Safetensors と GGUF の両方が非ゲートで提供されており、サイズも 1.2B / 2.4B とブラウザ実行に極めて適している。ライセンスは `EXAONE AI Model License Agreement`（`cardData.license_name: "exaone"`、非商用研究ライセンス条項を `catalog.licenses` に明記）。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `exaone4` | `LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF` | `162446400ea4596377a3ce1d3ddffa32971af0a6` | *(GGUF)* | GGUF `EXAONE-4.0-1.2B-Q4_K_M.gguf` | 812,437,792 (812 MB) | EXAONE AI Model License (`exaone`) | `false` | 最有力。Q8_0 (1.36 GB) も利用可 |
| `exaone4` | `LGAI-EXAONE/EXAONE-4.0-1.2B` | `3abf2810673c7c0778df64a73c2d52eab32d91c4` | `exaone4` | Safetensors `model.safetensors` (単一) | 2,558,821,288 (2.56 GB) | EXAONE AI Model License (`exaone`) | `false` | `tokenizer.json` あり、`ctx=65536` |
| `exaone` | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct-GGUF` | `142acae803a41c206e8d0fa978c6102c748911bb` | *(GGUF)* | GGUF `EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf` | 1,644,918,272 (1.64 GB) | EXAONE AI Model License (`exaone`) | `false` | `vocabulary`: `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` (`ccce25bd...`, `ctx=32768`) |

### 2.4 OLMo (`olmo` / `olmo2` / `olmoe`)

- 全モデル Apache-2.0（ただし公式 GGUF リポジトリの README frontmatter に `license` キーが省略されている場合があるため、`catalog.licenses` には元モデル由来の `"Apache License 2.0"` を明示登録する）。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `olmo` | `lmstudio-community/AMD-OLMo-1B-SFT-DPO-GGUF` | `7dd3608af73d3a96c6a8efdcbcf2edd90f8f6450` | *(GGUF)* | GGUF `AMD-OLMo-1B-SFT-DPO-Q4_K_M.gguf` | 733,520,640 (734 MB) | `apache-2.0` | `false` | 元モデル `amd/AMD-OLMo-1B-SFT-DPO` (`cdb72aed...`, `mt=olmo`, `ctx=2048`) |
| `olmo` | `allenai/OLMo-1B-0724-hf` | `d7cbab742d80589e714b1a2d7f838dcd21cbe143` | `olmo` | Safetensors 2分割 (5.12 GB) | 5,119,161,128 | `apache-2.0` | `false` | `tokenizer.json` あり、`ctx=4096`（公式基準） |
| `olmo2` | `allenai/OLMo-2-0425-1B-Instruct-GGUF` | `62f8c199538474c3e33ed5d7e0580abd66686a27` | *(GGUF)* | GGUF `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf` | 935,515,296 (936 MB) | `apache-2.0` (元モデル継承) | `false` | 公式 GGUF。`vocabulary`: `allenai/OLMo-2-0425-1B-Instruct` |
| `olmo2` | `allenai/OLMo-2-0425-1B-Instruct` | `48d788eca847d4d7548f375ad03d3c9312f6139e` | `olmo2` | Safetensors `model.safetensors` (単一) | 2,969,854,224 (2.97 GB) | `apache-2.0` | `false` | 単一 Safetensors、`tokenizer.json` あり、`ctx=4096` |
| `olmoe` | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` | `2ac1d27317927518c9ef7bd99f91f3f1e4ee288d` | *(GGUF)* | GGUF `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` | 4,213,512,192 (4.21 GB) | `apache-2.0` (元モデル継承) | `false` | 公式 MoE GGUF。`vocabulary`: `allenai/OLMoE-1B-7B-0125-Instruct` (`b89a7c4b...`, `ctx=4096`) |

### 2.5 InternLM (`internlm2` / `internlm3`)

- **トークナイザの注意点**: `internlm/internlm2_5-1_8b-chat`・`internlm/internlm3-8b-instruct` ともに `tokenizer.json` を持たず SentencePiece `tokenizer.model` を採用している。カタログ登録時は GGUF 内蔵トークナイザ利用、または `options.tokenizer_kind: "unigram"` / `tokenizer.model` 対応確認が必要。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `internlm2` | `internlm/internlm2_5-1_8b-chat-gguf` | `916410ad25d03d5dee11b451fe2b6e0353913b64` | *(GGUF)* | GGUF `internlm2_5-1_8b-chat-q3_k_m.gguf` / `fp16.gguf` | 964,412,160 (964 MB) / 3,780,559,616 | `apache-2.0` | `false` | 元モデル `internlm/internlm2_5-1_8b-chat` (`57dcbc54...`, `mt=internlm2`, `ctx=32768`) |
| `internlm3` | `bartowski/internlm3-8b-instruct-GGUF` | `1961b10a2ace612961ce0a150a44a8b93b907b3e` | *(GGUF)* | GGUF `internlm3-8b-instruct-Q4_K_M.gguf` | 5,358,624,320 (5.36 GB) | `apache-2.0` | `false` | 元モデル `internlm/internlm3-8b-instruct` (`28c99415...`, `mt=internlm3`, `ctx=32768`) |

### 2.6 Mamba / Hybrid (`mamba` / `mamba2` / `falcon_h1` / `jamba` / `bamba` / `recurrent_gemma`)

- `falcon_h1`（0.5B / 1.5B）と `jamba`（3B）は公式から非ゲート GGUF・Safetensors の双方が提供されており導入しやすい。
- `recurrent_gemma` の公式 `google/recurrentgemma-2b-it` は `gated: "manual"`。コミュニティミラー `alpindale/recurrentgemma-9b-it`（`gated: false`, `mt=recurrent_gemma`）は 4 分割 19.26 GB のためブラウザ直接利用には過大であり、小型非ゲート GGUF は現時点で未確認。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `mamba` | `state-spaces/mamba-130m-hf` | `1e76775f628fbf1350fbe4dbb3d971ba64af25a1` | `mamba` | Safetensors `model.safetensors` (単一) | 516,567,560 (517 MB) | Apache-2.0 *(README 要明記; cardData 未設定)* | `false` | 超軽量単一 Safetensors、`tokenizer.json` あり |
| `mamba2` | `AntonV/mamba2-130m-hf` | `05e8773fc4ac1cd067e8a18a5c45372ce5178405` | `mamba2` | Safetensors `model.safetensors` (単一) | 515,981,536 (516 MB) | `mit` | `false` | 単一 Safetensors、`tokenizer.json` あり |
| `mamba2` | `rpatel622/mamba2-130m-hf-Q8_0-GGUF` | `0daf70963405439f2102f6fefe92d7584e2c76eb` | *(GGUF)* | GGUF `mamba2-130m-hf-q8_0.gguf` | 180,669,152 (181 MB) | `apache-2.0` | `false` | 超軽量単一 GGUF |
| `falcon_h1` | `tiiuae/Falcon-H1-0.5B-Instruct-GGUF` | `9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2` | *(GGUF)* | GGUF `Falcon-H1-0.5B-Instruct-Q4_K_M.gguf` | 314,806,560 (315 MB) | Falcon LLM License (`falcon-llm-license`) | `false` | 公式 GGUF。元 `tiiuae/Falcon-H1-0.5B-Instruct` (`8f2587ca...`, `mt=falcon_h1`, `ctx=16384`, 単一 Safetensors 1.04 GB) |
| `falcon_h1` | `tiiuae/Falcon-H1-1.5B-Instruct-GGUF` | `0d3a6cfe25fb4eeab0153fb8623aac5b69d6bd0a` | *(GGUF)* | GGUF `Falcon-H1-1.5B-Instruct-Q4_K_M.gguf` | 944,786,656 (945 MB) | Falcon LLM License (`falcon-llm-license`) | `false` | 公式 GGUF。元 `tiiuae/Falcon-H1-1.5B-Instruct` (`80ebc50d...`, `mt=falcon_h1`, `ctx=131072`) |
| `jamba` | `ai21labs/AI21-Jamba-Reasoning-3B-GGUF` | `462e08a43c3c32f6b8b85f79ff0796e484d7b65a` | *(GGUF)* | GGUF `jamba-reasoning-3b-Q4_K_M.gguf` | 1,932,698,048 (1.93 GB) | `apache-2.0` | `false` | 公式 GGUF。元 `ai21labs/AI21-Jamba-Reasoning-3B` (`75243704...`, `mt=jamba`, `ctx=262144`) |
| `jamba` | `ai21labs/Jamba-tiny-dev` | `ed303361004ac875426a61675edecf8e9d976882` | `jamba` | Safetensors `model.safetensors` (単一) | 637,428,728 (637 MB) | `apache-2.0` | `false` | 単一 Safetensors 検証用スモークモデル |
| `bamba` | `sillykiwi/Bamba-9B-v2-Q4_K_S-GGUF` | `26c8af3d2f8a9129bfaa345d6ec21f69a138f8f9` | *(GGUF)* | GGUF `bamba-9b-v2-q4_k_s.gguf` | 5,681,577,760 (5.68 GB) | `apache-2.0` | `false` | 元 `ibm-ai-platform/Bamba-9B-v2` (`b42852dc...`, `mt=bamba`, `ctx=262144`, 単一 Safetensors 19.56 GB) |
| `recurrent_gemma` | `alpindale/recurrentgemma-9b-it` | `8c3f3a14885ff701a1dc3179e58b7afb13b5cf10` | `recurrent_gemma` | Safetensors 4分割 (19.26 GB) | 19,257,191,752 | `gemma` | `false` | 公式 2B (`google/recurrentgemma-2b-it`) は `gated: manual`。小型非ゲート GGUF 未発見のため保留 |

### 2.7 Encoder (`bert` / `nomic_bert` / `modernbert` / `bge_m3`)

- いずれも非常に軽量（21 MB〜635 MB）かつ permissive ライセンス（MIT / Apache-2.0）でブラウザ適性が極めて高い。
- `BAAI/bge-m3` 本体は `pytorch_model.bin` のみで Safetensors を持たない（`model_type: "xlm-roberta"`）ため、単一ファイル配布には `ggml-org/bge-m3-Q8_0-GGUF` または `gpustack/bge-m3-GGUF` が適している。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `bert` | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `bert` | Safetensors `model.safetensors` (単一) | 133,466,304 (133 MB) | `mit` | `false` | `tokenizer.json` あり、`ctx=512` |
| `bert` | `CompendiumLabs/bge-small-en-v1.5-gguf` | `d32f8c040ea3b516330eeb75b72bcc2d3a780ab7` | *(GGUF)* | GGUF `bge-small-en-v1.5-q8_0.gguf` | 36,806,944 (36.8 MB) | `mit` | `false` | Q4_K_M は 24.8 MB |
| `bert` | `google-bert/bert-base-uncased` | `86b5e0934494bd15c9632b12f734a8a67f723594` | `bert` | Safetensors `model.safetensors` (単一) | 440,449,768 (440 MB) | `apache-2.0` | `false` | 標準 BERT 基準、`ctx=512` |
| `nomic_bert` | `nomic-ai/nomic-embed-text-v1.5-GGUF` | `0188c9bf409793f810680a5a431e7b899c46104c` | *(GGUF)* | GGUF `nomic-embed-text-v1.5.Q8_0.gguf` | 146,146,432 (146 MB) | `apache-2.0` | `false` | Q4_K_M は 84.1 MB。元 `nomic-ai/nomic-embed-text-v1.5` (`e9b67630...`, `mt=nomic_bert`, `ctx=2048`, 547 MB) |
| `modernbert` | `Alibaba-NLP/gte-modernbert-base` | `e7f32e3c00f91d699e8c43b53106206bcc72bb22` | `modernbert` | Safetensors `model.safetensors` (単一) | 298,041,568 (298 MB) | `apache-2.0` | `false` | `answerdotai/ModernBERT-base` (`8949b909...`, 599 MB) より軽量、`ctx=8192` |
| `modernbert` | `cstr/gte-modernbert-base-GGUF` | `3ab6878f7bdf655265a49adb56f48f73d3c640a9` | *(GGUF)* | GGUF `gte-modernbert-base-q8_0.gguf` | 159,660,096 (160 MB) | `apache-2.0` | `false` | 単一 GGUF |
| `bge_m3` | `ggml-org/bge-m3-Q8_0-GGUF` | `9eba04c5d75ba5a1595e45de734d36bef4e5cb98` | *(GGUF)* | GGUF `bge-m3-q8_0.gguf` | 634,553,760 (635 MB) | `mit` | `false` | 公式 ggml-org 変換。`gpustack/bge-m3-GGUF` (`2d48f173...`) は Q4_K_M (438 MB) も提供 |

### 2.8 Reranker (`xlm_roberta` / `deberta_v2`)

- `config.json` 上の `model_type` はハイフン区切り（`"xlm-roberta"`, `"deberta-v2"`）である点に注意（`FAMILIES` キーはアンダースコア `"xlm_roberta"`, `"deberta_v2"`）。
- `microsoft/deberta-v3-small` は `pytorch_model.bin` のみで Safetensors / `tokenizer.json` を持たないため、Safetensors + `tokenizer.json` 完備の `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` を代表候補とした。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `xlm_roberta` | `gpustack/bge-reranker-v2-m3-GGUF` | `3093af03b1a635e67b084b1d8c03c5f5e020fd05` | *(GGUF)* | GGUF `bge-reranker-v2-m3-Q4_K_M.gguf` / `Q8_0.gguf` | 438,376,864 (438 MB) / 635,676,416 | `apache-2.0` | `false` | 元 `BAAI/bge-reranker-v2-m3` (`953dc6f6...`, `mt=xlm-roberta`, `ctx=8194`, 2.27 GB) |
| `xlm_roberta` | `BAAI/bge-reranker-base` | `2cfc18c9415c912f9d8155881c133215df768a70` | `xlm-roberta` | Safetensors `model.safetensors` (単一) | 1,112,206,140 (1.11 GB) | `mit` | `false` | `tokenizer.json` あり、`ctx=514` |
| `deberta_v2` | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` | `deberta-v2` | Safetensors `model.safetensors` (単一) | 557,652,046 (558 MB) | `mit` | `false` | 多言語 NLI/ゼロショット分類、`tokenizer.json` あり、`ctx=512` |

### 2.9 Seq2Seq (`t5` / `flan-t5` / `bart` / `nllb`)

- `google/flan-t5-small`・`google/flan-t5-base`・`facebook/bart-base` は単一 Safetensors + `tokenizer.json` 完備・Apache-2.0 で即座に利用可能。
- `facebook/nllb-200-distilled-600M` は `model_type: "m2m_100"` かつ `pytorch_model.bin`（2.46 GB）のみで `.safetensors` を含まないため、Safetensors 変換版または `pytorch_model.bin` ローダ整備が前提となる。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `t5` (`flan-t5`) | `google/flan-t5-small` | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` | `t5` | Safetensors `model.safetensors` (単一) | 307,867,048 (308 MB) | `apache-2.0` | `false` | `tokenizer.json` あり、`ctx=512`。`flan-t5-base` (`7bcac572...`, 990 MB) も可 |
| `t5` | `google-t5/t5-small` | `df1b051c49625cf57a3d0d8d3863ed4d13564fe4` | `t5` | Safetensors `model.safetensors` (単一) | 242,043,056 (242 MB) | `apache-2.0` | `false` | 最小 T5 基準 |
| `bart` | `facebook/bart-base` | `aadd2ab0ae0c8268c7c9693540e9904811f36177` | `bart` | Safetensors `model.safetensors` (単一) | 557,709,915 (558 MB) | `apache-2.0` | `false` | `tokenizer.json` あり、`ctx=1024`。要約向け `facebook/bart-large-cnn` (`37f520fa...`, MIT, 1.63 GB) も可 |
| `nllb` (`m2m_100`) | `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` | `m2m_100` | PyTorch `pytorch_model.bin` (単一) | 2,460,457,927 (2.46 GB) | `cc-by-nc-4.0` | `false` | `.safetensors` なし（要変換または別ミラー）。`tokenizer.json` あり、`ctx=1024` |

### 2.10 VLM (`smolvlm` / `paligemma` / `qwen2_5_vl` / `internvl`)

- VLM の GGUF 候補はいずれも本体 GGUF + `mmproj-*.gguf` のペアで配布されており、`catalog/schema.json` の `hf.mmproj` 構造（`repo`, `revision`, `file`, `bytes`）にそのまま適合する。
- `HuggingFaceTB/SmolVLM-256M-Instruct` / `500M` は `model_type: "idefics3"` であるのに対し、`HuggingFaceTB/SmolVLM2-256M-Video-Instruct` は `model_type: "smolvlm"` となっている。
- `OpenGVLab/InternVL3-1B` の `config.json` は `model_type: "internvl_chat"`（`FAMILIES` キーは `internvl`）。
- `google/paligemma-3b-pt-224` / `paligemma2-3b-pt-224` は `gated: "manual"`。非ゲート GGUF として `abetlen/paligemma-3b-mix-224-gguf`（Gemma Terms of Use）を確認済み。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `smolvlm` | `ggml-org/SmolVLM2-256M-Video-Instruct-GGUF` | `a48f519adb9e5a5f262e3a5004fb9a88fcfca54e` | *(GGUF)* | `SmolVLM2-256M-Video-Instruct-Q4_K_M.gguf` + `mmproj-...-Q8_0.gguf` | 131,234,304 + 103,771,616 (計 235 MB) | `apache-2.0` | `false` | 元 `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` (`9cda5c16...`, `mt=smolvlm`, `ctx=8192`) |
| `idefics3` / `smolvlm` | `ggml-org/SmolVLM-500M-Instruct-GGUF` | `72e986006ef53e37cdd3f6d4241c90b0f01df376` | *(GGUF)* | `SmolVLM-500M-Instruct-Q8_0.gguf` + `mmproj-...-Q8_0.gguf` | 436,806,912 + 108,783,360 (計 546 MB) | `apache-2.0` | `false` | 元 `HuggingFaceTB/SmolVLM-500M-Instruct` (`753c1752...`, `mt=idefics3`, `ctx=8192`) |
| `paligemma` | `abetlen/paligemma-3b-mix-224-gguf` | `a55f28754dfb6cc3919649ec7bbf3ea6a9c71819` | *(GGUF)* | `paligemma-3b-mix-224-text-model-q4_k_m.gguf` + `mmproj-f16.gguf` | 1,632,334,752 + 860,945,152 (計 2.49 GB) | Gemma Terms of Use (`gemma`) | `false` | 公式 Safetensors は `gated: manual` のため非ゲート GGUF を採用 |
| `qwen2_5_vl` | `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF` | `5037fcf163dd95d1e41d1974465f0898ed108ca2` | *(GGUF)* | `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` + `mmproj-...-Q8_0.gguf` | 1,929,901,056 + 844,757,728 (計 2.77 GB) | Qwen Research License *(※)* | `false` | ※GGUF リポのタグは `apache-2.0` だが元モデル `Qwen/Qwen2.5-VL-3B-Instruct` (`66285546...`) は `qwen-research`。商用利用重視なら Apache-2.0 の `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` (`508edd0a...`, Q4_K_M 4.68 GB + mmproj 853 MB) を採用 |
| `internvl` | `ggml-org/InternVL3-1B-Instruct-GGUF` | `c622c04f3b46dc8ef733ca64ffb25a800c4041cc` | *(GGUF)* | `InternVL3-1B-Instruct-Q8_0.gguf` + `mmproj-...-Q8_0.gguf` | 675,206,560 + 332,567,840 (計 1.01 GB) | `apache-2.0` | `false` | 元 `OpenGVLab/InternVL3-1B` (`4415a3b8...`, `mt=internvl_chat`, 単一 Safetensors 1.88 GB) |

### 2.11 Audio (`whisper` / `kokoro`)

- `openai/whisper-tiny` / `whisper-base` は単一 Safetensors + `tokenizer.json` 完備・Apache-2.0 で極めて扱いやすい。
- `hexgrad/Kokoro-82M` は `.pth`（327 MB）配布であり、Safetensors / GGUF を持たない（ONNX 版 `onnx-community/Kokoro-82M-v1.0-ONNX` は `model_type: "style_text_to_speech_2"`）。

| 対象 family | Repo ID | Revision (40桁 SHA) | `model_type` | 形式・代表ファイル | サイズ (bytes) | License | Gated | 備考 |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `whisper` | `openai/whisper-tiny` | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | `whisper` | Safetensors `model.safetensors` (単一) | 151,061,672 (151 MB) | `apache-2.0` | `false` | `tokenizer.json` あり。`openai/whisper-base` (`e37978b9...`, 290 MB) も同様 |
| `kokoro` | `hexgrad/Kokoro-82M` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | *(独自 config)* | PyTorch `kokoro-v1_0.pth` (単一) | 327,212,226 (327 MB) | `apache-2.0` | `false` | `.safetensors` / `.gguf` なし（`.pth` または ONNX 版のみ） |

---

## 3. ゲート付き・到達不可・除外リポジトリ記録

ライブ照会で確認した非採用・要警戒リポジトリを以下に記録する。

| Repo ID | 状態 | 理由・代替方針 |
| --- | --- | --- |
| `CohereLabs/c4ai-command-r7b-12-2024`, `CohereLabs/aya-expanse-8b`, `CohereLabs/tiny-aya-global` | `gated: "auto"` | 公式 Safetensors はゲート付き。非ゲート GGUF（`CohereLabs/tiny-aya-global-GGUF`, `bartowski/*`）を利用 |
| `google/recurrentgemma-2b-it` | `gated: "manual"` | 公式 2B は手動承認ゲート。小型非ゲート GGUF 未確認のため保留 |
| `google/paligemma-3b-pt-224`, `google/paligemma2-3b-pt-224` | `gated: "manual"` | 公式 Safetensors は手動承認ゲート。代替として `abetlen/paligemma-3b-mix-224-gguf` を記録 |
| `bartowski/allenai_OLMo-2-0425-1B-Instruct-GGUF`, `bartowski/OLMoE-1B-7B-0125-Instruct-GGUF`, `bartowski/ibm-ai-platform_Bamba-9B-v2-GGUF`, `anton-l/mamba2-130m-hf` | HTTP `401` | 存在しないか非公開。それぞれ `allenai/*-GGUF`, `sillykiwi/Bamba-9B-v2-Q4_K_S-GGUF`, `AntonV/mamba2-130m-hf` へ代替 |
| `irafm-llm/Recurrent-Gemma-2-2b` | `model_type: "huginn_raven"` | 名前に反して `recurrent_gemma` ではないため除外 |
| `Pro-Balak/paligemma2-3b-pt-224-gguf` | `gguf=0` | 実ファイルが空のため除外 |

---

## 4. `catalog/models.json` 追加時のスキーマ・検証チェックリスト

実際に候補を `catalog/models.json` へ追加する際は、`catalog/schema.json`・`scripts/verify_catalog.py`・`tests/unit/test_format_check.py` の全契約を満たす必要がある。

1. **`licenses` マップの網羅性 (`scripts/verify_catalog.py`)**:
   - エントリ内で参照するすべてのリポジトリ（`original`, `hf.repo`, `hf.vocabulary.repo`, `hf.mmproj.repo`）を `catalog/models.json` トップレベルの `licenses` に登録すること（空文字・`"TBD"`・`"unknown"` 等のプレースホルダ禁止）。
   - GGUF ミラーリポジトリの README にライセンス記載が欠落している場合（例: `allenai/OLMo-2-0425-1B-Instruct-GGUF`）や上流と異なるタグが付いている場合（例: `Qwen2.5-VL-3B-Instruct` の `qwen-research`）は、上流モデルの正式ライセンスを採用する。
2. **40 桁 commit SHA のピン留め (`PINNED_REV_RE`)**:
   - `hf.revision`, `hf.vocabulary.revision`, `hf.mmproj.revision` は必ず 40 桁小文字 hex SHA を指定する（`"main"` は不可）。
3. **必須フィールド (`SharedEntry` + `RemoteEntry`)**:
   - `id`, `group` (`"hf"` または `"original"`), `name`, `note`, `japanese`, `hf` (`repo`, `revision`, `weights`), `download` (正確な正整数バイト数), `options`, `generation` (`steps`, `temperature`), `prompt`, `placeholder`, `family`, `architecture`, `params_b`, `context_length`（`>= 128`）。
4. **`format_check.py` / `test_format_check.py` 整合性**:
   - 新規エントリはデフォルトで `ids_match` の厳格一致（BOS 重複・余分な先頭トークン不可）対象となる。チャットテンプレート付きモデルを追加する場合は `template` と `options.bos` / `options.stop_tokens` を実トークナイザ出力と一致させること。
5. **生成ファイル同期と検証コマンド**:
   - `catalog/models.json` を編集した際は `catalog/generated/recipes.json`（および関連ビルド生成物）を同期し、以下をすべて通過させること:
     - `python3 scripts/verify_catalog.py`
     - `pytest tests/unit/test_verify_catalog.py tests/unit/test_format_check.py -q`

### 4.1 追加用エントリ雛形（例: `exaone4` 単一 GGUF）

```json
{
  "group": "hf",
  "id": "hf-exaone-4.0-1.2b-q4",
  "name": "LG AI EXAONE 4.0 1.2B (Q4_K_M)",
  "note": "answers instructions · English / 한국어 · 4-bit weights · fetches 812 MB (GGUF)",
  "japanese": false,
  "original": "LGAI-EXAONE/EXAONE-4.0-1.2B",
  "hf": {
    "repo": "LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF",
    "revision": "162446400ea4596377a3ce1d3ddffa32971af0a6",
    "weights": "EXAONE-4.0-1.2B-Q4_K_M.gguf",
    "vocabulary": {
      "repo": "LGAI-EXAONE/EXAONE-4.0-1.2B",
      "revision": "3abf2810673c7c0778df64a73c2d52eab32d91c4",
      "tokenizer": "tokenizer.json"
    }
  },
  "download": 812437792,
  "conversion": {
    "dtype": "int8",
    "blocks": true
  },
  "options": {},
  "generation": {
    "steps": 0,
    "temperature": 0.6,
    "topp": 0.95
  },
  "prompt": "Explain what WebAssembly is in two sentences.",
  "placeholder": "Ask a question or give an instruction",
  "family": "exaone",
  "architecture": "exaone4",
  "params_b": 1.2,
  "context_length": 65536
}
```

*(併せて `catalog.licenses` に `"LGAI-EXAONE/EXAONE-4.0-1.2B"` および `"LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF": "EXAONE AI Model License Agreement"` を追加する。)*
---

## 5. `catalog/models.json` 追加実績（T3156.2.2）

- **実施日**: 2026-12-19（T3156.2.2）
- **総モデル数**: `2,121` → `2,154`（+33 件、新規アーキテクチャ 29 種を追加）
- **Tier 別追加一覧**:
  - **Tier 1（12 件）**: `hf-exaone-4.0-1.2b-q4` (`exaone4`), `hf-exaone-3.5-2.4b-instruct-q4` (`exaone`), `hf-olmo-2-0425-1b-instruct-q4` (`olmo2`), `hf-amd-olmo-1b-sft-dpo-q4` (`olmo`), `hf-falcon-h1-0.5b-instruct-q4` (`falcon_h1`), `hf-falcon-h1-1.5b-instruct-q4` (`falcon_h1`), `hf-ai21-jamba-reasoning-3b-q4` (`jamba`), `hf-glm-edge-1.5b-chat-q4` (`glm4`), `hf-internlm2.5-1.8b-chat-q3` (`internlm2`), `hf-tiny-aya-global-q4` (`cohere2`), `hf-mamba-130m` (`mamba`), `hf-mamba2-130m-q8` (`mamba2`)
  - **Tier 2（11 件）**: `hf-command-r7b-12-2024-q4` (`cohere2`), `hf-aya-expanse-8b-q4` (`cohere`), `hf-glm-4-9b-0414-q4` (`glm4`), `hf-olmoe-1b-7b-0125-instruct-q4` (`olmoe`), `hf-internlm3-8b-instruct-q4` (`internlm3`), `hf-bamba-9b-v2-q4ks` (`bamba`), `hf-smolvlm2-256m-video-instruct-q4` (`smolvlm`, `vision`), `hf-smolvlm-500m-instruct-q8` (`idefics3`, `vision`), `hf-qwen2.5-vl-3b-instruct-q4` (`qwen2_5_vl`, `vision`), `hf-internvl3-1b-instruct-q8` (`internvl`, `vision`), `hf-paligemma-3b-mix-224-q4` (`paligemma`, `vision`)
  - **Tier 3（10 件）**: `hf-bge-small-en-v1.5` (`bert`, `embedding`), `hf-nomic-embed-text-v1.5-q8` (`nomic_bert`, `embedding`), `hf-gte-modernbert-base` (`modernbert`, `embedding`), `hf-gte-modernbert-base-q8` (`modernbert`, `embedding`), `hf-bge-m3-q8` (`bge_m3`, `embedding`), `hf-bge-reranker-v2-m3-q4` (`xlm_roberta`, `reranking`), `hf-mdeberta-v3-base-mnli-xnli` (`deberta_v2`, `reranking`), `hf-flan-t5-small` (`t5`, `seq2seq`), `hf-bart-base` (`bart`, `seq2seq`), `hf-whisper-tiny` (`whisper`, `audio`)
- **見送り（現行単一 GGUF / Safetensors 変換経路対象外または保留）**: `THUDM/chatglm3-6b`（7 分割・`tokenizer.json` なし）、`alpindale/recurrentgemma-9b-it`（4 分割 19.26 GB）、`facebook/nllb-200-distilled-600M`（`pytorch_model.bin` のみ）、`hexgrad/Kokoro-82M`（`.pth` のみ）。
