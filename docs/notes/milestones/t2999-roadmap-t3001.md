# 次期ロードマップ（T3001+）設計メモ（T2999）

T1501〜T2999 で確立した安定品質ベースライン（宣言的カタログ SSOT・28 ファミリー変換器・17 パッキング・WebGPU/WASM 並列推論・Python 3.14+ 事前互換検証）を前提に、T3001 以降の次期フェーズで取り組む優先候補を 3 軸で整理する。

参照ベースライン:
- 3 層境界台帳: `docs/notes/python-ts-boundary.md`（全 735 ファイル / 148,753 行の分類済み台帳）
- 現行 WGSL シェーダ群: `src/runtime/shaders/`（`shader-f16`・`subgroups`・DP4A・FlashAttention・KV Q8_0・MXFP4・MoE・Sparse Attention・ViT）
- 現行 Python エンジン / 変換ファミリー: `src/python/engine/`・`src/python/convert/families/`

---

## 1. 次世代 WebGPU 拡張（性能・メモリ効率の次段階）

現行の `src/runtime/gpu/device.ts` は `shader-f16` と `subgroups` を要求し、`dp4a.wgsl`・`subgroup.wgsl`・`mla_attn_subgroup.wgsl` とワークグループメモリへのフォールバック（`subgroup_fallback.wgsl`）を備えている。T3001+ では以下を段階導入する。

| 候補領域 | 対象モジュール | 期待効果 | 採用条件・フォールバック方針 |
| --- | --- | --- | --- |
| **Cooperative Matrices (`subgroup_matrix`)** | `src/runtime/shaders/prompttiles.ts`, `moe.ts`, `matvec.ts` | Prefill GEMM と MoE バッチ行列積の大幅高速化（Apple Silicon / Vulkan / D3D12 Tensor Core 活用） | W3C 仕様安定化・ブラウザ既定有効化後に `requiredFeatures` へ追加。非対応環境は現行 `prompttiles.ts` / DP4A 経路へ自動フォールバック |
| **Fused f16 / int4 / MXFP4 計算 & Q4 KV キャッシュ** | `src/runtime/shaders/kv-q8-0.ts`, `mxfp4.ts`, `superblocks.ts`, `src/python/engine/kv_q8.py` | 長コンテキスト時の KV VRAM 消費を Q8_0 比で約半減し、4-bit 重み展開と積和演算の帯域ボトルネックを削減 | 現行 `kv-q8-0.ts` と同一精度検証（perplexity / max-abs-diff）を通過すること。f16 丸め誤差の大きいドライバは f32 累積を維持 |
| **Dynamic Buffer Offsets & Indirect Dispatch** | `src/runtime/gpu/tokenrun.ts`, `src/runtime/shaders/moe.ts`, `src/python/engine/gpu_tape.py` | レイヤー単位の `GPUBindGroup` 再生成・JS コマンドエンコード負荷を削減し、MoE の活性エキスパートのみを `dispatchWorkgroupsIndirect` で起動 | 既存の `gpu_tape.py` 計画出力へオフセット表を組み込み、非対応または小規模モデルでは静的バインド経路を維持 |
| **`timestamp-query` ネイティブ計測統合** | `src/runtime/gpu/timing.ts`, `src/runtime/benchmark/` | レイヤー別・カーネル別の GPU 実行時間をマイクロ秒粒度で取得し、ボトルネック自動診断を精緻化 | 非対応ブラウザでは現行の交互ウィンドウ計測（T1069）へフォールバック |
| **WASM FP16 (`f16x8`) 追跡（T104 再評価）** | `kernels/`, `kernels/build.py` | CPU 推論時の活性値帯域と f16 原本推論の省メモリ化 | 主要ブラウザ既定有効化を条件に `T104` の保留を解除 |

---

## 2. 新モデルアーキテクチャ対応候補

現行 28 ファミリー（`llama`, `llama4`, `gemma2/3/4`, `qwen1/35/4`, `deepseek_mla`, `phi3`, `plamo3`, `rwkv7`, `lfm2/3`, `moe`, `bitnet`, `spark`, `whisper` 等）を基盤に、次期モデル潮流へ備える。

1. **大規模疎 MoE + MLA の OPFS ストリーミングオフロード**:
   - `src/runtime/forward/memory.ts` の `moeOffloadResidentBytes` と `src/python/engine/expert_index.py` を拡張し、常駐共有エキスパート + オンデマンド活性エキスパート先読み（prefetch）で 30B〜100B 級疎 MoE のブラウザ動作を検証する。
2. **ハイブリッド線形アテンション / SSM 統一ランタイム**:
   - Mamba-2・Gated DeltaNet・RWKV-7+・LFM3 系の再帰状態更新を `src/runtime/shaders/stateful.ts` と `src/python/engine/rwkv7.py` / `src/python/convert/families/lfm3.py` で共通抽象化し、固定メモリ O(1) 長文脈推論を拡大する。
3. **マルチモーダル / オムニモーダル拡張（音声・動画・文書 OCR）**:
   - `mmproj_vision.py` / `vit.ts` / `whisper.py` / `video.py` を統合し、ネイティブ音声入出力・動画フレーム時間プーリング・高解像度動的タイリング（AnyRes）を `mmproj_budget.py` のメモリ予算管理下へ収める。
4. **サブ 4-bit マイクロスケール量子化と imatrix 混合精度**:
   - `mxfp4.ts`・`bitnet.py`・`scripts/calc_imatrix.py` を連携させ、NVFP4 / MXFP4 / 1.58-bit BitNet およびレイヤー重要度に応じた自動混合量子化（Attention/出力層は高精度・FFN は低ビット）を標準化する。
5. **自己投機デコーディング（EAGLE / Medusa 型マルチトークンヘッド）**:
   - 既存の `src/python/engine/speculative.py`・`joint_head.py` を拡張し、別ドラフトモデル不要の軽量マルチトークン予測で 1 トークンあたりのメモリ帯域効率を引き上げる。

---

## 3. Python 正本化（TS → Python 移行）残存候補

`docs/notes/python-ts-boundary.md` の 3 層モデル（「計算ホットパスと極薄ブラウザ接着のみ TS/AS/WGSL、それ以外は Python 正本」）に基づき、T3001+ で段階移行する優先キューを以下とする。

| 優先度 | 対象領域 | 規模目安 | 移行先・ゴール |
| --- | --- | --- | --- |
| **P1（最優先）** | 非同期 UI パネル制御・整形（`src/page/history.ts`, `rag-panel.ts`, `presets.ts`, `openai-client.ts`, `support-report.ts`, `structured-doc.ts`, `branches.ts`, `decide-runtime.ts`, `asr-panel.ts`） | 11 ファイル / 約 3.6k 行 | DOM 操作のみ TS に残し、状態遷移・検索/整形・エクスポート・診断集計を `src/python/engine/`（`ui.zip`）へ集約 |
| **P1（最優先）** | ベンチマーク表定義・集計（`src/benchmark/tables/*`） | 22 ファイル / 約 2.2k 行 | ビルド時 Python 静的 JSON 生成 + `benchmark.zip` オンデマンド集計へ統一 |
| **P2（高）** | Worker RPC 調整・OPFS ストレージ計画（`src/runtime/worker/*`, `src/runtime/kept/*`） | 21 ファイル / 約 5.2k 行 | OPFS/`fetch` I/O 接着のみ TS 残留。キャッシュ容量計画・分割ロード順序・リトライ判定を `engine.zip` / `converter.zip` へ移行 |
| **P2（高）** | ベンチマーク実行計画・数値検算（`src/runtime/benchmark/*`） | 13 ファイル / 約 3.2k 行 | セクション計画・float64 検算・異常値判定を `benchmark.zip` へ集約（GPU/WASM 計測呼び出しのみ TS） |
| **P3（中）** | ロード時メモリ/GPU 配置計画（`src/runtime/forward/*` の `memory.ts`, `gpuside.ts`, `alone.ts`, `gpufit.ts`, `mla.ts` 等） | 22 ファイル / 約 5.0k 行 | ロード時 1 回限りのメモリ試算・レイヤー配置・フォールバック理由を Python で計画 JSON 化し、TS 実行器へ渡す |
| **P3（中）** | ビルド・検証スクリプト残存 TS 撤去（`scripts/validate_wgsl.ts`, `scripts/export_catalog.ts`, `scripts/update_catalog_entry.ts`） | 3 ファイル / 約 1.5k 行 | Python 版との重複解消および `scripts/` の Python 単一正本化を完了 |
| **P4（維持）** | WebGPU API 薄接着・WASM SIMD・Preact DOM（`src/runtime/gpu/*`, `kernels/`, `src/page/components/`） | Layer 3 残留 | 速度・ブラウザ API 境界として TS/AS/WGSL を維持しつつ、純粋なレイアウト計算・ディスパッチテープ生成のみ Python へ寄せる |

---

## 4. T3001+ 実行フェーズ案とゲート基準

1. **Wave A（T3001〜T3050）— Python 正本化 P1/P2 & スクリプト統一**:
   - `scripts/` 残存 TS 3 本の Python 統一、`src/benchmark/tables/*` 静的 JSON 化、非同期 UI パネル（`ui.zip`）の状態ロジック移行。
   - ゲート: `npm run preflight`・`npm run check`・`pytest` 全グリーン、バンドルサイズ削減と Pyodide 起動遅延の非劣化確認。
2. **Wave B（T3051〜T3100）— 次世代 WebGPU 拡張 & KV 4-bit 化**:
   - Dynamic offsets / Indirect dispatch、`timestamp-query` 計測統合、Q4 KV キャッシュ、Cooperative Matrix プロトタイプ（フィーチャーゲート付き）。
   - ゲート: `node scripts/validate_wgsl.ts --strict-naga` 0 スキップ、Chromium / Firefox / WebKit フォールバック契約通過。
3. **Wave C（T3101〜T3150）— 新アーキテクチャ & Python 3.14+ 移行準備**:
   - MoE OPFS ストリーミング先読み、ハイブリッド SSM 統一ランタイム、マルチトークン自己投機デコーディング、および Python 3.14+（PEP 649 / PEP 765、`T2986` 監査維持）での CI 継続検証。
