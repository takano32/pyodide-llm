# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T810.1 [最優先][UI] `markdown-enhance.ts` の KaTeX CSS 読込・インライン数式・Shiki 言語/テーマ実装と描画間引き — 未着手
- [ ] T810.2 [最優先][テスト] `tests/browser/markdown-in-browser.ts` のローカルバンドル対応と KaTeX/Shiki 検証 — 未着手
- [ ] T811.1 [高][UI] `src/styles/picker.css` のダークモード変数整合とモバイル幅調整 — 未着手
- [ ] T811.2 [高][UI] `ModelPicker.tsx` のフォーカス復帰・OS 別ショートカット表示・`select.disabled` Signals 同期 — 未着手
- [ ] T812 [高][テスト] `ModelPicker`・`#cancel-load`・`/decide/`・`#settings` のブラウザ E2E スモーク追加 — 未着手
- [ ] T813.1 [中][UI] `/decide/`（`src/page/decide.tsx`）の Worker `evaluate_decision` 接続または位置づけ明確化 — 未着手
- [ ] T836 [高][エンジン][アーキテクチャ] Sparse MoE 基盤（ルーター・Top-K 選択・共有エキスパート）の実装 — 未着手
- [ ] T837 [高][エンジン][アーキテクチャ] Qwen Sparse Attention（ブロック Indexer 付きスパースアテンション）の実装 — 未着手
- [ ] T838 [高][エンジン][アーキテクチャ] Gated Residuals（4 ストリーム・rank-256 残差ミックス）の実装 — 未着手
- [ ] T839 [高][エンジン][アーキテクチャ] N-gram Embedding（PLE / 20B 級ルックアップテーブル）の OPFS オンデマンド参照実装 — 未着手
- [ ] T840 [高][メモリ][OPFS] 16 GiB Wasm メモリ上限を超える大型 MoE エキスパートの OPFS ストリーミング／LRU キャッシュ — 未着手
- [ ] T841 [高][変換][量子化] Qwen4（`qwen4exp`）GGUF コンバータ・分割 GGUF 取得・`reasoning_effort` 対応 — 未着手
- [ ] T842 [中][カタログ] 既存エンジン対応済み 20B〜32B 級 Dense 低ビットモデルのカタログ拡充 — 未着手
- [ ] T843 [中][カタログ] MoE 基盤対応モデル（Qwen3-30B-A3B / Qwen3.5 MoE / gpt-oss-20b / Qwen4-35B-A3B 等）のカタログ追加と精度検証 — 未着手
- [ ] T844 [中][マルチモーダル] Qwen4-35B-A3B ビジョンエンコーダ（ViT / `mmproj`）対応 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T810.1 [最優先][UI] `markdown-enhance.ts` の KaTeX CSS 読込・インライン数式・Shiki 言語/テーマ実装と描画間引き — 状態: **未着手**
- 中身: `katex/dist/katex.min.css` の遅延読込、インライン `$...$` 数式対応、Shiki の主要言語/テーマ読込を実装し、`src/page/draw.ts` で生成中トークン毎ではなく間引きまたは `done` 時に `enhanceRenderedMarkdown()` を実行する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T810.2 [最優先][テスト] `tests/browser/markdown-in-browser.ts` のローカルバンドル対応と KaTeX/Shiki 検証 — 状態: **未着手**
- 依存: T810.1 完了後。
- 中身: 旧 jsDelivr（`/+esm$`）待機を削除してローカルバンドル版 `marked` / `DOMPurify` に合わせ、KaTeX 数式と Shiki コードブロック描画をブラウザで検証する。
- 検証: `node tests/browser/markdown-in-browser.ts`・`npm run contracts`。

### T811.1 [高][UI] `src/styles/picker.css` のダークモード変数整合とモバイル幅調整 — 状態: **未着手**
- 中身: `--border` / `--surface` を `chat.css` の `--line` / `--panel` / `--bg` へ統一し、ダークモード時の互換性バッジ色・`.error .bubble`・`.signal-telemetry`・`decide.css` のコントラストと狭幅レイアウトを整える。
- 検証: `npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T811.2 [高][UI] `ModelPicker.tsx` のフォーカス復帰・OS 別ショートカット表示・`select.disabled` Signals 同期 — 状態: **未着手**
- 中身: モーダルのフォーカストラップと閉じた後の `#model-picker-trigger` 復帰、OS/タッチ端末に応じた `Ctrl+K` / `⌘K` 表示、`Enter` 選択、`select.disabled` の Signal 同期を実装する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T812 [高][テスト] `ModelPicker`・`#cancel-load`・`/decide/`・`#settings` のブラウザ E2E スモーク追加 — 状態: **未着手**
- 依存: T811.1・T811.2 完了後。
- 中身: GB 級 DL なしで `#model-picker-trigger` / `Ctrl+K` 開閉・検索・フィルタ・ピン留め・`#cancel-load`・`/decide/` フォーム検証・スマホ幅レイアウトを検証する Playwright スモークを追加する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`。

### T813.1 [中][UI] `/decide/`（`src/page/decide.tsx`）の Worker `evaluate_decision` 接続または位置づけ明確化 — 状態: **未着手**
- 中身: 現状の均等確率（`1 / options.length`）プレースホルダを Worker の `engine.decide` 実評価へ接続するか、スキーマ検証プレビュー用途として `stateText` と UI 表示を整理する。
- 検証: `npm run types`・`npm run lint`・`npm run build && node tests/checks/dist-check.ts`。

### T836 [高][エンジン][アーキテクチャ] Sparse MoE 基盤（ルーター・Top-K 選択・共有エキスパート）の実装 — 状態: **未着手**
- 中身: GGUF / safetensors の MoE ルーター重み・エキスパート重み変換と低ビットブロック保持（`src/python/convert/`）、`layout.py`・`plan.ts` 拡張、CPU Wasm SIMD（`src/runtime/forward/`）および WebGPU（`src/runtime/gpu/`）での Top-K エキスパート選択・重み付き合成・共有エキスパート加算を実装する。Qwen3-30B-A3B・Qwen3.5 MoE・gpt-oss-20b・Qwen4-35B-A3B の共通土台。
- 検証: 擬似小規模 MoE モデルでの NumPy 突合テスト・`npm run types`・`npm run lint`・`npm run contracts`。

### T837 [高][エンジン][アーキテクチャ] Qwen Sparse Attention（ブロック Indexer 付きスパースアテンション）の実装 — 状態: **未着手**
- 依存: T836 と並行可。
- 中身: 4-token ブロック Indexer（MQA 4 Q / 1 shared K・head dim 128・top-512 ブロック選択）と、選択ブロックのみを評価する Sparse Attention パス（Python 参照実装・CPU Wasm SIMD・WebGPU）およびブロック単位の KV キャッシュ管理を実装する。
- 検証: 擬似小規模モデルでの NumPy 突合テスト・`npm run types`・`npm run lint`・`npm run contracts`。

### T838 [高][エンジン][アーキテクチャ] Gated Residuals（4 ストリーム・rank-256 残差ミックス）の実装 — 状態: **未着手**
- 依存: T836 と並行可。
- 中身: 単一残差ストリームを拡張し、各サブレイヤー前後で 4 ストリームを rank-256 ゲート混合する残差パス（Python 参照実装・`forward/` CPU・`gpu/` WebGPU・トークンフレームと `footprint()` 計算）を実装する。
- 検証: 擬似小規模モデルでの NumPy 突合テスト・`tests/runtime/frame-check.ts`・`npm run types`・`npm run contracts`。

### T839 [高][エンジン][アーキテクチャ] N-gram Embedding（PLE / 20B 級ルックアップテーブル）の OPFS オンデマンド参照実装 — 状態: **未着手**
- 中身: 既存の Gemma 4 向け `tableInFile`（`direct.rows`）を拡張し、N-gram ハッシュ／ルックアップと Q4/Q8 量子化 PLE テーブル（11〜22 GB 規模）を 16 GiB Wasm メモリ外の OPFS ファイルから都度読み出して対象層へ加算するパスと変換・保持パイプラインを実装する。
- 検証: 擬似小規模 PLE テーブルの OPFS 読込・NumPy 突合テスト・`npm run types`・`npm run contracts`。

### T840 [高][メモリ][OPFS] 16 GiB Wasm メモリ上限を超える大型 MoE エキスパートの OPFS ストリーミング／LRU キャッシュ — 状態: **未着手**
- 依存: T836 完了後。
- 中身: Chrome/Firefox の Memory64 上限（16 GiB）を超える大型 MoE モデル向けに、非アクティブなエキスパート重みを OPFS ファイルに置き、アクティブになった Top-K エキスパートのみをオンデマンド読込＋LRU キャッシュする仕組みと、メモリ試算・デバイス互換性判定（`memory.ts`・`picker-meta.ts`）の更新を実装する。
- 検証: `tests/runtime/` メモリ・キャッシュ単体テスト・`npm run types`・`npm run contracts`。

### T841 [高][変換][量子化] Qwen4（`qwen4exp`）GGUF コンバータ・分割 GGUF 取得・`reasoning_effort` 対応 — 状態: **未着手**
- 依存: T836・T837・T838・T839 完了後。
- 中身: `src/python/convert/` への `qwen4exp` ファミリー追加、分割 GGUF シャードの自動連結取得、MTP テンソルの安全なスキップ（または任意読込）、`reasoning_effort`（`off`/`low`/`high`/`xhigh`）と `preserve_thinking` のテンプレート／UI 制御を実装する。
- 検証: `pytest -q tests/unit/`・`npm run types`・`npm run lint`・`npm run contracts`。

### T842 [中][カタログ] 既存エンジン対応済み 20B〜32B 級 Dense 低ビットモデルのカタログ拡充 — 状態: **未着手**
- 中身: 既存の `conversion.blocks`（`IQ2_XXS`〜`Q4_K`）および 1-bit / ternary 基盤で即動作する 20B〜32B 級 Dense モデル群を選定・検証して `catalog/models.json` へ追加し、`picker-meta` とカタログ検証テストを更新する。
- 検証: `npm run codegen:check`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T843 [中][カタログ] MoE 基盤対応モデル（Qwen3-30B-A3B / Qwen3.5 MoE / gpt-oss-20b / Qwen4-35B-A3B 等）のカタログ追加と精度検証 — 状態: **未着手**
- 依存: T836・T840・T841 完了後。
- 中身: MoE 基盤上で動作する 20B〜35B 級モデル群を変換・精度検証（NumPy / llama.cpp 突合）し、カタログ登録・互換性表示・スモークテストを整備する。
- 検証: `npm run codegen:check`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T844 [中][マルチモーダル] Qwen4-35B-A3B ビジョンエンコーダ（ViT / `mmproj`）対応 — 状態: **未着手**
- 依存: T841 完了後。
- 中身: Qwen4-35B-A3B のネイティブ画像入力用 `mmproj`（約 890 MB）を既存 `src/runtime/worker/vision.ts` パイプラインへ統合し、テキスト＋画像入力での推論を検証する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
