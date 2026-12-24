# Inkling-2-Mini (`inkling2_loop`) アーキテクチャ設計メモ（T3179.1）

対象モデル: `thinkingmachines/Inkling-2-Mini`（Apache-2.0・26.4B total / 3.4B active / 5.4B effective active）および GGUF 配布（`unsloth/Inkling-2-Mini-GGUF` `Mainline_Support`・`AtomicChat/Inkling-2-Mini-GGUF`）。
根拠実装: `ggml-org/llama.cpp` `src/models/inkling2.cpp`・`src/models/inkling2-loop.cpp` および `thinkingmachines/Inkling-2-Mini/config.json`。

## 1. GGUF レイアウトとメタデータキー

`Inkling-2-Mini` には 2 つの GGUF レイアウトが存在するため、変換・読込時は **Mainline レイアウト**を正本とする。

- **Mainline レイアウト**: `general.architecture = "inkling2_loop"`、`block_count = 24`（物理層数）、`loop.start = 6`・`loop.end = 18`・`loop.count = 3`・`loop.gate_rank = 64`・`loop.varying = false`。
- **旧 Unsloth レイアウト（`Old_Support`）**: `general.architecture = "inkling2"`、`block_count = 48`（論理層数で記述されるが物理テンソルは `blk.0..23` のみ）。

主要 GGUF メタデータキー（prefix = `inkling2_loop` または `inkling2`）:

| キー | 値（Inkling-2-Mini） | 用途 |
| --- | --- | --- |
| `embedding_length` | `2304` | `n_embd` |
| `block_count` | `24` | 物理層数 `n_phys` |
| `loop.start` / `loop.end` / `loop.count` / `loop.gate_rank` | `6` / `18` / `3` / `64` | 中間 12 層を 3 パス実行（論理 48 層スロット） |
| `attention.head_count` / `head_count_kv` / `key_length` | `24` / `8` / `128` | GQA 24Q / 8KV・`head_dim = 128`（RoPE なし） |
| `attention.sliding_window` | `1024` | ローカル層ウィンドウ幅 |
| `attention.sliding_window_pattern` | 24 要素 bool 配列 | 20 層が SWA（0..4, 6..10, 12..16, 18..22）、4 層がフル Attention（5, 11, 17, 23） |
| `attention.relative_length` / `relative_extent` / `relative_clip` | `16` / `1024` / `8.0` | 相対位置バイアス `Rcur` 次元・最大距離・L2 クリップ |
| `attention.qk_clip` | `22.627417` | Q / K のヘッド単位 L2 ノルム上限 |
| `attention.log_scale_floor` / `log_scale_alpha` | `8192` / `0.1` | フル Attention 層の位置対数スケーリング $\tau = 1 + \alpha \ln(\max(1, (pos + 1) / \text{floor}))$ |
| `shortconv.l_cache` | `4` | 因果ショート畳み込みカーネル長 `n_conv`（キャッシュは直近 `n_conv - 1 = 3` トークン） |
| `attn_res.block_size` | `6` | Attention Residuals のブロック境界（6 層ごとにストリームを `blocks` へ積む） |
| `expert_count` / `expert_used_count` / `expert_feed_forward_length` | `128` / `8` / `1152` | Sparse MoE（共有エキスパートなし・sigmoid ルータ + bias + `route_scale = 8.0`） |
| `activation.situ_beta` / `activation.situ_linear_beta` | `4.0` / `25.0` | SiTU 活性ソフトキャップ（`mlp_gate_softcap` / `mlp_up_softcap`） |
| `final_logit_softcapping` | `30.0` | 出力ロジット `cap * tanh(x / cap)` |
| `vocab_size` / `vocab_size_unpadded` | `201024` / `200058` | 埋め込み・lm_head はパディング済み、出力ロジットは先頭 `200058` を切り出す |

## 2. 物理層と論理キャッシュスロット（48 スロット）

- 物理重みは `n_phys = 24` 層（`blk.0..23`）のみ保持する。
- KV キャッシュとショート畳み込み状態（`recr`）は **論理スロット単位（`n_slot = n_phys + (n_passes - 1) * (core_end - core_start) = 24 + 2 * 12 = 48` スロット）** で独立に確保する。
- 実行順とキャッシュスロット `il` の対応:
  1. Prelude: `ip = 0..5` → `il = ip`（重み共有なし・ループ制御なし）
  2. Core Pass 0: `ip = 6..17` → `il = ip`（初回パス・ループ制御なし）
  3. Core Pass 1: `ip = 6..17` → `il = 24 + (ip - 6)`（`24..35`、Pass 0 の `bank` からメッセージ生成＋`control` ゲート適用）
  4. Core Pass 2: `ip = 6..17` → `il = 36 + (ip - 6)`（`36..47`、Pass 1 の `bank` からメッセージ生成＋`control` ゲート適用）
  5. Epilogue: `ip = 18..23` → `il = ip`（ループ制御なし）
- フル Attention 層は物理 4 層（`5, 11, 17, 23`）のうちループ内の `11, 17` が 3 パス走るため、48 スロット中 **8 スロットがフル Attention、40 スロットが SWA-1024** となり、長文時の KV キャッシュ消費が従来の同規模モデルより大幅に小さい。

## 3. 各演算の厳密仕様

1. **埋め込み**: テキストトークン時は `tok_embd` 参照後に `RMSNorm(x, tok_norm, eps)` を適用。
2. **Attention Residuals (`mix`)**: 過去のブロック出力群 `blocks` と現在状態 `cur` をそれぞれ `RMSNorm(..., 1e-6)` して積み、学習済みクエリ `attn_res_query`（SWA 層は 1 本、フル層は Q/K/V 用に 3 本）・`ffn_res_query`・`output_res_query` と内積を取り、`softmax(scores / sqrt(n_embd))` で加重和を取る。
3. **ループ制御 (`control`, Pass >= 1 のコア層のみ)**:
   - 前パスの `bank`（`prelude_blocks` 以降のブロック群と前パス出力）に対し `loop.msg_query`（4 本: Q/K/V/FFN）で `mix` してメッセージを作る。
   - `gate = W_down @ concat(RMSNorm(cur, 1e-6), RMSNorm(msg, 1e-6))`（低ランク `gate_rank = 64`）
   - `gain = tanh(W_gain @ gate)`、`forget = tanh(W_forget @ gate)`
   - 出力: `(1 - forget) * cur + gain * msg`
4. **因果ショート畳み込み (`convolve`)**:
   - 各スロットの `recr` 状態に K (`n_kv_dim`)・V (`n_kv_dim`)・Attn 出力 (`n_embd`)・FFN 出力 (`n_embd`) の計 4 系統（直近 `n_conv - 1 = 3` ステップ）を保持する。
   - 静的カーネル `weight`（`[n_conv, channels]`）との因果畳み込みに加え、フル Attention 層の K/V のみ入力依存タップ `dynamic`（`[n_conv, n_head_kv]`）を加算し、残差加算後に $1 / \sqrt{((2 \text{ if dynamic else } 1) \cdot n_{\text{conv}} + 1)}$ でスケールする。
5. **Attention（RoPE なし・相対位置バイアス + Per-Query Sink）**:
   - `Q = clip(W_q x, attn_q_clip, f_qk_clip)`、`K = clip(conv(W_k x), None, f_qk_clip)`、`V = RMSNorm_no_gamma(conv(W_v x), eps)`、`R = clip(W_rel x, attn_rel_clip, f_rel_clip)`。
   - フル層では `Q *= tau`、`R *= tau`。
   - 相対距離 $d = pos_q - pos_k$（範囲外はパディング 0）に対するバイアス `bias[d] = (attn_rel_bias[d] · R) - sink_logit` を加算し、分母に `exp(0) = 1` のゼロシンク項を含めて softmax する（`exp(s - t) / (1 + sum(exp(s - t)))`）。
   - 出力に `sigmoid(W_gate x)` を乗算し、`W_o` → `attn_post_conv` を通す。
6. **Sparse MoE（SiTU 活性）**:
   - ルータ `scores = sigmoid(W_gate_inp @ x)` に `ffn_exp_probs_b` を加算して top-8 選択、正規化後に `route_scale = 8.0` を乗算。
   - 各エキスパートの `gate_up` を分割し、ソフトキャップ付き SiTU（`gate_cap = 4.0`, `up_cap = 25.0`）を適用して `down_proj` → `ffn_post_conv` → 残差加算。
7. **最終出力**: `mix(blocks, cur, output_res_query)` → `output_norm` → `lm_head` → `final_logit_softcapping (30.0)` → 先頭 `200058` 語彙を切り出す。

## 4. `pyodide-llm` 実装計画

- **T3179.2**: `src/python/engine/inkling2_loop.py` に上記全演算の純粋 NumPy リファレンス実装と GGUF メタデータ／テンソル名マッピングを実装し、ユニットテストで単体・マルチステップ（prefill vs decode 一致）を検証する。
- **T3179.3**: WebGPU / WASM ホットパスへのループスロット対応と、`unsloth/Inkling-2-Mini-GGUF`（`Mainline_Support`）および `AtomicChat/Inkling-2-Mini-GGUF` のカタログ登録を行う。
