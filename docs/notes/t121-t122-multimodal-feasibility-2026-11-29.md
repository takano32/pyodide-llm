# T121・T122: 自己回帰型画像生成・言語モデル型 TTS の実現可能性判定（2026-11-29）

## T121: 自己回帰型画像生成（`deepseek-ai/Janus-Pro-1B`・LlamaGen）

### 実物の仕様確認（Hugging Face `config.json`・モデルカード）
- **`deepseek-ai/Janus-Pro-1B`**（ライセンス: **MIT**、ゲートなし）
  - 言語背骨（`language_config`）: `model_type: "llama"`、24 層、`hidden_size: 2048`、`intermediate_size: 5632`、`num_attention_heads: 16`、`num_key_value_heads: 16`、`vocab_size: 102400`、`max_position_embeddings: 16384`。
  - **既存の `llama` レイアウト（標準 1 次元 RoPE）がそのまま使える**（2 次元 RoPE は不要）。
  - 生成用画像語彙・デコーダ（`gen_vision_config`）: `VQ-16`（`image_token_size: 16384`、`n_embed: 8`、24×24 = 576 トークンで 384×384 画像を生成）。
- **LlamaGen**（クラス条件 1000 クラス、256×256 = 16×16 = 256 トークン、最小 B は 111M）は公開サイトでの自由文生成リスクを避けたい場合の安全な選択肢。

### 足りない部品と実装見通し
1. **補助重みの取得・OPFS 保存**: **T321 で共通部品を実装済み**（`kept/opfs.ts` の `head.bin` / `manifest.head`、`worker/head.ts` の `fetchHead()`）。VQ-16 デコーダと生成用ヘッドの保存にそのまま流用できる。
2. **CFG（Classifier-Free Guidance）**: 条件あり・なしの 2 系列を同じ重み読み出しで回して `logits = uncond + scale * (cond - uncond)` を計算する。既存のバッチ forward で対応可能（重み帯域 1 回分）。
3. **VQ-16 デコーダの Conv2D**: 384×384 出力の代表層（128×128・256→256・3×3）は約 9.66 G MACs。手元の BLAS 付き NumPy（im2col GEMM、32×32 スケール計測 0.604 G MACs = 6.6 ms / 92.1 G MAC/s）は高速だが、**Pyodide の NumPy は BLAS なし**のため、実用速度（1〜2 秒以内）にするには WASM SIMD のブロック GEMM（im2col + sgemm）または WebGPU Conv2D カーネルが要る。
4. **ページ描画**: Worker から RGBA `Uint8Array` を送って `<canvas>` に描くだけ（小規模）。

### 判定と持ち主の確認事項
- **判定: 技術的に実現可能**（言語背骨は既存 `llama` で無改造対応、補助ファイル保存は T321 済み、残る中核は CFG バッチ実行と WASM SIMD / WebGPU の Conv2D デコーダ）。
- **持ち主の確認事項**: 公開サイトに自由文からの画像生成（`Janus-Pro-1B`、MIT）を載せるか、クラス指定のみの LlamaGen に留めるか。

---

## T122: 言語モデル型 TTS（`OuteAI/OuteTTS-0.2-500M`・`OuteAI/Llama-OuteTTS-1.0-1B`）

### 実物の仕様確認（Hugging Face `config.json`・モデルカード）
- **`OuteAI/OuteTTS-0.2-500M`**（ライセンス: **`cc-by-nc-4.0`**、非商用）
  - 背骨: `model_type: "qwen2"`、24 層、`hidden_size: 896`、`intermediate_size: 4864`、`num_attention_heads: 14`、`num_key_value_heads: 2`、`vocab_size: 157696`。
- **`OuteAI/Llama-OuteTTS-1.0-1B`**（ライセンス: **`cc-by-nc-sa-4.0`**、非商用）
  - 背骨: `model_type: "llama"`、16 層、`hidden_size: 2048`、`intermediate_size: 8192`、`num_attention_heads: 32`、`num_key_value_heads: 8`、`vocab_size: 134400`。
- どちらも **既存の `qwen2` / `llama` エンジンにそのまま載る**（トークン生成側は変更不要）。

### 足りない部品と実装見通し
1. **音声コーデックデコーダ（WavTokenizer / DAC の Conv1D + ISTFT）**:
   - ISTFT（`np.fft.irfft`）は Pyodide の NumPy に標準搭載。
   - Conv1D の代表層（音声 1 秒 ≒ 1200 フレーム、512→256、K=7）は約 1.10 G MACs（BLAS 付き NumPy で 10.2 ms / 107.7 G MAC/s）。T121 の Conv2D に比べて演算量が約 1/10 と軽く、短い発話なら NumPy でも現実的で、T121 と共通の WASM SIMD GEMM があれば十分実時間以下になる。
2. **音声再生**: Worker から float32 波形を送り Web Audio API（`AudioBufferSourceNode`）で再生（小規模）。
3. **ライセンス・日本語対応の注意点**:
   - OuteTTS 系はいずれも **CC-BY-NC（非商用）** のため、公開一覧に載せる場合は方針確認が要る。
   - 文字列を直接入れる型は C 製の読み辞書（espeak-ng / OpenJTalk）が不要な反面、日本語の漢字読み精度はモデルの学習データに依存する。

### 判定と持ち主の確認事項
- **判定: 技術的に実現可能**（背骨は既存 `qwen2`/`llama` でそのまま動作、Conv1D デコーダは T121 より約 10 倍軽量で `np.fft.irfft` も利用可能）。
- **持ち主の確認事項**: 非商用ライセンス（`cc-by-nc-4.0`）の OuteTTS 系を一覧に載せるか、Apache-2.0 / MIT の日本語対応コーデック LM を探すか。
