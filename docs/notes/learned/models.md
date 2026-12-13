# モデル追加・保守チートシート

新しいモデル・家族を追加・デバッグする際に踏まないための要点のみ。

## 共通ルール・落とし穴

- **突き合わせ＋生成目視の両方が必須**: 数値比較を通っても、古い GGUF 並び・BOS 誤り・greedy の `<unk>` 反復で実出力が壊れることがある。
- **元モデルはカードの `base_model` で確認**: GGUF リポジトリ名だけで判断しない。
- **BOS の効きはモデル単位で異なる**: 同じ系列でもサイズ・後訓練で向きが逆転する（例: LINE 1.7B は `</s>`、3.6B は `<s>`）。素の文の perplexity だけで決めず、手書き回答での perplexity も見る。自分の greedy 出力で測るとその文脈が必ず有利になるため使わない。
- **サンプリング設定**: カード記載値を鵜呑みにせず、同一シード・同一長で書かせて目視確認する。思考モデルの思考完了率は生成長に依存するため比較時は長さとシードを揃える。
- **eps と倍率の感度**: LFM2・Gemma 3・Spark は RMSNorm の `eps`（`1e-6` vs `1e-5`）に極めて敏感。倍率の小さな誤りは greedy / 最尤一致では隠れ、logits 比較でしか見えない。
- **名前と `tests/eval/format_check.py`**: 項目名に `(thinking)` を入れると `tests/eval/format_check.py` が `enable_thinking` を渡す。`transformers` の `generate()` は `pad_token_id == bos_token_id` のとき `attention_mask` 未指定だと BOS をマスクする。
- **大型モデルの検証**: Node の `fs.readFileSync` は 2 GiB 上限（`.buffer` も小ファイルで余分な長さを持つため `byteOffset`/`byteLength` で切る）。10 GB 超は 1 プロセスで 2 回ロードすると OOM するため `tests/eval/perplexity.ts --rows` で行ごとにプロセス分離する。

## 家族別の重要ポイント

- **BOS＝書式先頭トークンの家族**: Qwen3 8B 系・Hermes 3・SmolLM2 Instruct・Qwen3.5・Granite・SmolLM3・Spark・llm-jp-4 8B は BOS を書式の先頭トークン（`<|im_start|>`・`<|start|>` 等）に置き、書式はその次から書く。BOS 未記載の Qwen3 派生は項目 `options` で明示する。
- **Qwen3.5（Gated DeltaNet 混合）**: `every` 層ごとに全位置 attention、残りは linear 層（文脈非依存状態、位置 0 で初期化）。`wb`/`wa` の小行列は int8 ファイルでも float32。GGUF では `norm` が +1 済み（`ssm_norm` 除く）、`ssm_a` は `-exp(A_log)`、値 head > 鍵 head のモデルは `untiled()` で並び戻す。`transformers` はデルタ則を常に float32 計算。
- **Ternary / 1-bit Bonsai**: PQ2_0（142）・PTQ1_0（143）は `ternary`、Q1_0 は `binary` で保持。コンテキスト 4096 では yarn より素の RoPE の方が perplexity が良いため一覧（`catalog/models.json`）は `rope_scaling: {}`。27B は 64-bit メモリ必須（binary でも 4.18 GiB）。
- **LFM2 / LFM2.5**: 畳み込み層と attention 層の混合。FFN 幅は config 値ではなく `lfm2_config()` の 2/3 切り上げ調整値。`conv_bias=true` は拒否。位置 0 の活性値量子化の影響が大きいため CPU は位置 0 非丸め（`matmul_q8f`）。
- **Gemma 2 / 3 / 4**:
  - **Gemma 2**: `score_softcap`（50）・`softcap`（30）・1 つおき局所層。`query_pre_attn_scalar` は `scale()` で q に畳む（`transformers` 比較時は `attn_implementation="eager"` 必須）。
  - **Gemma 3**: 6 層中 5 層が局所（窓 512、RoPE base `1e4`）、norm は `1+w`、埋め込みに `√dim`（変換器で畳む）。config 形式が 3 通り（`gemma3_config()`）。4B 以上は画像付き全体モデル（`GEMMA3_WHOLE`、`text_config` 参照、全位置層は linear ×8 縮め）。窓誤差 ±1 は 512 位置超の文でしか顕在化しない。
  - **Gemma 4（E2B / E4B）**: 広い全位置 head（512）・proportional RoPE・重みなし V norm・`layer_scale`・KV 共有・層別埋め込み（`ROWS`）。E2B の層別埋め込み表（2.6 GB）はメモリに載せず OPFS 保存から読むため 32-bit に収まる。`FORM` 鍵名は `Dims` 属性や `footprint()` の `options` 鍵と衝突させない。
- **Spark-X2.5 / X2.6**: 4 層中 3 層が窓 512、残りは head 先頭 1/4 回転（`PARTLY`）、`head_gate`、**erf 版 GELU**（`gelu_erf`、tanh 版と最大 `4.7e-4` 差）。ページでは `head_gate` 展開を後ろの head から行う（前からだと上書き）。
- **PLaMo 3**: `gemma3` ベースで `SILU`＋全位置層 yarn。config は平らな鍵から読む（`plamo3_config()`）。norm は `c+w`（前/head/最終=1、attn 後=1/5、FFN 後=5^-1.5）。GGUF の `attn_qkv`/`ffn_up` は HF 並びのまま。PLaMo Community License 第 4 条により、名前に `PLaMo`、note/About に `Built with PLaMo`、ライセンス全文リンクが必須（`tests/contracts/models-check.ts` が検査）。
- **SmolLM3 / Granite 4.2 / MiniCPM5**:
  - SmolLM3: `no_rope_layers` で RoPE なしの層を指定。作り物テストは最終層を非 RoPE にしないとバグを見逃す。
  - Granite 4.2: `attention_multiplier × √head` を q に畳む。他の multiplier が 1 以外のモデル（3.x / 4.1）は拒否。
  - MiniCPM5: 2 段前分割（数字 3 桁区切り → Llama 3 型）。
- **Underdog Saluki 27B（llama.cpp 塊保持）**: 10 種の K/i 量子化混在を塊のまま保持（`blocks: true`）。素の `llama.cpp` は Q8_K 丸めで logits が動くため、精密比較は活性値非丸め `llama.cpp` / NumPy を参照とする。
- **12B 級**: int8 で約 13.2〜13.8 GB、文脈 4096 の `footprint()` が約 15.5 GiB（16 GiB 上限ぎりぎり）。`transformers` の float32（49 GB）は CI ランナーに載らない。
- **Sparse MoE（Qwen3 MoE / Qwen3.5 MoE / Qwen4 / Mixtral）**: ルータ＋ Top-K エキスパート構成。30B–35B 級は全エキスパートを WASM メモリに常駐させず `src/runtime/forward/expert-cache.ts` の OPFS LRU キャッシュで常駐メモリを上限内に収める（`moeOffloadResidentBytes()`）。Qwen4 の MTP テンソルは `is_mtp_tensor()` で安全スキップし ViT 射影は `src/python/engine/mmproj.py` の `SUPPORTED_PROJECTORS` で対応。
- **Amazon Ergo（`ergo`）**: 4 層ごと全位置 NoPE＋局所窓 512、Sigmoid ルータ＋選択専用バイアス＋`routed_scaling_factor`＋エキスパート別 RMSNorm＋先頭 Dense 層（`dense_layers`）、二重 RMSNorm＋FP32 次元別残差ゲート。重み入力は OCP `MXFP4`（ggml type 39、17 B/32 要素、`src/python/convert/mxfp4.py`）で復号。

## 量子化比較（1B〜3B 帯: int8 / int6 / Q4_K / Q6_K）

1B〜3B パラメータ帯での量子化形式選定の基準表（重みサイズは各形式の理論ビット幅 `bpw` から算出、PPL 劣化率と最大 logits 誤差は `python3 scripts/quantize.py --bench-ppl --bench-formats int8,int6,q4_k,q6_k --json` の決定論的合成ベンチ基準値）。

| 形式 | 実効 bpw | 1B 重み目安 | 2B 重み目安 | 3B 重み目安 | 合成 PPL 変化率（許容上限） | 最大 logits 誤差 | 相対デコード帯域効率 | 推奨用途 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `int8` | ~8.13 | ~0.95 GiB | ~1.89 GiB | ~2.84 GiB | -0.22%（±1.0%） | 0.077 | 1.00×（基準） | 基準精度・1B 以下やメモリ余裕時 |
| `int6` | ~6.03 | ~0.70 GiB | ~1.40 GiB | ~2.11 GiB | +0.17%（±2.0%） | 0.299 | ~1.35× | 1B〜3B の品質重視バランス（4-bit で崩れる日本語・コード系） |
| `Q6_K` | 6.56 | ~0.76 GiB | ~1.53 GiB | ~2.29 GiB | -1.21%（±2.0%） | 0.322 | ~1.24× | GGUF 原典保持・高出力層精度が必要なモデル |
| `Q4_K` | 4.50 | ~0.52 GiB | ~1.05 GiB | ~1.57 GiB | -3.95%（±10.0%） | 0.854 | ~1.81× | モバイル/32-bit WASM 省メモリ優先・3B 級の高速デコード |

- **選定指針**: 1B〜3B 帯でメモリ制約が厳しい端末（モバイル・32-bit WASM 2 GiB 枠）は **`Q4_K`**（`int8` 比で約 45% 削減・帯域比最大 ~1.8×）を優先し、日本語やコード生成で `Q4_K` の出力劣化が顕在化するモデルでは **`int6`**（`int8` 比で約 26% 削減・PPL 変化 +0.17%・最大 logits 誤差 0.299 で `Q4_K` の約 1/3）を選択する。
- **再計測コマンド**: `python3 scripts/quantize.py --bench-ppl --bench-formats int8,int6,q4_k,q6_k --json`

## マルチトークン予測（MTP）ヘッド対応の拡張設計メモ（T1187）

DeepSeek-V3 / Qwen4 系で普及する Multi-Token Prediction（MTP）モジュールを、既存の speculative decoding 基盤（`src/python/engine/speculative.py`）へ最小差分で接続するための Python 優先設計方針。

### 1. 既存 speculative 基盤との接続ポイント

- **現行構造**: `SpeculativeDecoder` は独立した `draft` / `target` の 2 モデルを保持し、検証時に `_verify_batch()`（`target.forward_many_logits()`）と `_rewind_if_supported()`（`truncate_kv_cache()`）を呼ぶ。
- **MTP との差分**: MTP は別モデルを持たず、本体モデルの最終層隠れ状態 $h_t$ と直前トークン埋め込み $e_{t+1}$ を `eh_proj`（`[dim, 2*dim]`）で結合し、軽量な 1〜$D$ 段の MTP ブロック＋共有 `wcls` で $k$ 個先のドラフトトークンを提案する。
- **拡張インターフェース**: `src/python/engine/speculative.py` のドラフト生成部を `DraftProposer` プロトコル（`propose(hidden, last_token, pos, k) -> list[int]`）へ分離し、既存 2 モデル方式（`ModelDraftProposer`）と単一モデル MTP 方式（`MtpDraftProposer`）を同一の検証・採択・統計（`SpeculativeStats`）ループで扱う。

### 2. 変換器・`FORM`・チェックポイント配置契約

- **変換器の現状と拡張**: `src/python/convert/families/qwen4.py` の `is_mtp_tensor()` は現行で `mtp.*` テンソルを安全スキップしている。MTP 有効化時はオプトイン（例: `--include-mtp`、既定オフで既存モデルサイズを維持）とし、`enorm` / `hnorm` / `eh_proj` と各 MTP ブロックの重みを末尾へ出力する。
- **`FORM` スキーマ**: `mtp: {depth: int, shared_embed: bool, shared_head: bool}`（`depth=0` は無効）を追加する。`Dims` 属性および `footprint()` の `options` 鍵と衝突しない名前空間を維持する。
- **`src/python/engine/layout.py` の `Row` 契約**: MTP テンソル群（`mtp_enorm` / `mtp_hnorm` / `mtp_eh_proj` / `mtp_wq` 等）は必ず本体 `wcls` の後ろに末尾追加する。これにより `depth=0` の既存チェックポイントのバイト配置と完全後方互換を保つ。

### 3. 推論・KV ロールバック・メモリ予算の境界条件

- **隠れ状態の受け渡し**: `Llama.forward()` / `forward_many_logits()` に最終層隠れ状態キャッシュ（`last_hidden` または `return_hidden=True`）を設け、MTP ヘッドが `token_embedding_table` と `wcls` をゼロコピー共有する。
- **KV / 再帰状態の巻き戻し**: ドラフト棄却時は本体 KV と MTP ブロック KV を同一 `pos` へ巻き戻す。`non_rewindable_reason()` が非 `None` のハイブリッド層（`qwen35` / `lfm2`）では `Llama.snapshot_state()` / `restore_state()` によるスナップショット復元を前提とし、未対応環境では自動で通常デコードへフォールバックする。
- **メモリ見積もり（`footprint()`）**: 埋め込み表と `wcls` を共有するため、MTP 1 段あたりの追加常駐メモリは「本体 1 層分 + `eh_proj`（`2 * dim^2`）+ MTP 1 層分の KV」のみで済み、独立ドラフトモデル常駐より 32-bit WASM 枠に収めやすい。

### 4. 段階的実装ロードマップ

1. **Phase 1（Python 参照実装）**: `src/python/engine/speculative.py` に `MtpDraftProposer` を追加し、極小合成モデルで greedy / stochastic 検証が単独デコードと一致することを単体テストで固定する。
2. **Phase 2（変換・レイアウト対応）**: `src/python/convert/` と `src/python/engine/layout.py` に `FORM["mtp"]` および末尾 `Row` 配置を追加し、`footprint()` 計算へ反映する。
3. **Phase 3（Wasm/WebGPU 接続）**: `src/runtime/forward.ts` の `forwardManyLogits` と連携させ、バッチ検証と MTP 1 段ディスパッチを GPU/SIMD 上で実行する。

## 最新世代アーキテクチャ実装ノウハウ: Llama 4・RWKV-7・DeepSeek MLA・Gemma 4（T1195）

最新世代の 4 アーキテクチャについて、変換器・エンジン・ランタイム間でハマりやすい設計契約と検証ポイントをまとめる。

### 1. Llama 4（`llama4_text`）
- **参照実装**: `src/python/convert/families/llama4.py`・`schema/families.json`・`tests/unit/test_llama4.py`
- **iRoPE と Chunked Attention**: RoPE 適用層と NoPE（位置回転なし）層が混在し、局所層では固定チャンク幅（`attention_chunk_size`）内でアテンションを閉じる。長文推論時の温度スケーリング（Attention Temperature Tuning）は NoPE 層にのみ掛かるため、層の種別フラグと `unturned` 配列のズレを必ずテストで固定する。
- **Shared + Routed MoE の命名揺れ**: Hugging Face チェックポイント間で `feed_forward.experts` / `feed_forward.router` / `mlp.experts` の階層が異なる。`_llama4_split_prefix()` で先頭層のテンソル名から分岐し、GGUF 側は `LLAMA4_GGUF_LAYER` で標準 FFN 鍵を `GGUF_MOE_LAYER` に差し替える。

### 2. RWKV-7（`rwkv7` / Goose）
- **参照実装**: `src/python/convert/families/rwkv7.py`・`src/python/engine/rwkv7.py`・`tests/unit/test_rwkv7.py`
- **O(1) 定数メモリ契約**: Attention KV キャッシュを持たず `kv_cache_bytes == 0` が不変条件。`src/runtime/forward/memory.ts` の `hybridKvMemoryBytes()` および `src/page/context-meter.ts` では `attendingLayers === 0` として扱い、長文コンテキストでも KV 枯渇警告を出さない。
- **状態リセットと再現性**: 再帰状態（WKV 行列状態・token shift バッファ）は `Rwkv7State.reset()` / `Llama.reset_state()` で完全にゼロ初期化しないとセッション間で出力が汚染される。状態スナップショット／復元（`snapshot()` / `restore()`）時は深いコピーを必須とする。

### 3. DeepSeek MLA（`deepseek_v2` / V2・V3・R1）
- **参照実装**: `src/python/convert/families/deepseek_mla.py`・`src/python/engine/mla.py`・`tests/unit/test_mla.py`
- **低ランク潜在 KV キャッシュ**: `kv_lora_rank` 次元の圧縮潜在ベクトル $c_t^{KV}$ と decoupled RoPE キー（`qk_rope_head_dim`）のみを保持し、標準 MHA 比で KV メモリを数分の 1 に抑える。
- **Decoupled RoPE と Weight Absorption**: `qk_nope_head_dim` と `qk_rope_head_dim` を明確に分離して RoPE を後者だけに適用する。推論時は $W_{UK}$ を $Q$ 投影側へ吸収（Weight Absorption）しても数値誤差が `1e-4` 以内に収まることを float64 参照実装で担保する。

### 4. Gemma 4（`gemma4_text` / `gemma4` / `gemma4_unified`）
- **参照実装**: `src/python/convert/families/gemma4.py`・`src/python/engine/modelforward.py`・`tests/unit/test_gemma4.py`・`tests/unit/test_scaling_consistency_audit_t1194.py`
- **スケーリング折畳みの二重適用防止**: 埋め込みの $\sqrt{d}$ 倍は `token_embedding_table` へ変換時に折り込み、`shared=True`（weight tying）時のみ `rms_final_weight` を $1/\sqrt{d}$ 倍して出力ロジットで相殺する。`q_norm` には $\sqrt{\text{head\_dim}}$ を折り込み、`layer_scale` は推論の層末尾（`x = x * self.layer_scale[l]`）で 1 回だけ掛ける。
- **異種ヘッド幅・KV 共有層・PLE**: 局所層と大域層で `head_dim` が異なる（`_wide` スタック）ため、WebGPU 側（`src/runtime/forward/gpufit.ts`）では全層の `layerShapes` に対して `head % 4 === 0` を検査する。KV 共有層（`num_kv_shared_layers`）は `kept == -1` として独自 KV を確保せず指定層の KV を参照する。Per-Layer Embeddings（PLE）は `per_layer_table`（$\sqrt{P/2}$）・`per_layer_projection`（$1/\sqrt{d}$）・`per_layer_norm`（$\sqrt{0.5}$）の 3 係数を変換時に分離折畳みして $\varepsilon$ スケールを保つ。
