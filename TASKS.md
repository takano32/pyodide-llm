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
  - [ ] T836.1 [高][エンジン] MoE フォーム・契約・レイアウト・メモリ見積もり定義 — 未着手
  - [ ] T836.2 [高][変換][エンジン] MoE の Python コンバータと NumPy 参照推論実装 — 未着手
    - [ ] T836.2.1 [高][変換] GGUF / safetensors の MoE ルーター・エキスパート重み変換と低ビットブロック保持 — 未着手
    - [ ] T836.2.2 [高][エンジン] NumPy 参照エンジンでの Top-K ルーティング・正規化・共有エキスパート加算 — 未着手
  - [ ] T836.3 [高][エンジン][CPU] `forward/` CPU Wasm SIMD での Sparse MoE 推論実装 — 未着手
    - [ ] T836.3.1 [高][エンジン][CPU] ルーター行列積・softmax / Top-K 選択・重み付き合成の CPU 実装 — 未着手
    - [ ] T836.3.2 [高][エンジン][CPU] アクティブエキスパート行列積・共有エキスパート加算と NumPy 突合テスト — 未着手
  - [ ] T836.4 [高][エンジン][GPU] `gpu/`・`shaders/` WebGPU での Sparse MoE シェーダ・ディスパッチ実装 — 未着手
    - [ ] T836.4.1 [高][エンジン][GPU] ルーター評価・Top-K 選択・選択エキスパート行列積 WGSL シェーダ実装 — 未着手
    - [ ] T836.4.2 [高][エンジン][GPU] `gpu/` ワーカーへの MoE バッファ配置・ディスパッチ統合と検証 — 未着手
- [ ] T837 [高][エンジン][アーキテクチャ] Qwen Sparse Attention（ブロック Indexer 付きスパースアテンション）の実装 — 未着手
  - [ ] T837.1 [高][エンジン] ブロック Indexer・Sparse Attention の契約定義と NumPy 参照実装 — 未着手
    - [ ] T837.1.1 [高][エンジン] ブロック Indexer・Sparse Attention の契約・レイアウト定義 — 未着手
    - [ ] T837.1.2 [高][エンジン] 4-token ブロック Indexer と Sparse Attention の NumPy 参照実装・単体テスト — 未着手
  - [ ] T837.2 [高][エンジン][CPU] `forward/` CPU でのブロック Indexer・Sparse Attention 実装 — 未着手
    - [ ] T837.2.1 [高][エンジン][CPU] 4-token ブロック Indexer スコア計算と top-K ブロック選択の CPU 実装 — 未着手
    - [ ] T837.2.2 [高][エンジン][CPU] 選択ブロック KV 参照 Sparse Attention の CPU 実装と NumPy 突合テスト — 未着手
  - [ ] T837.3 [高][エンジン][GPU] `gpu/`・`shaders/` WebGPU での Indexer・Sparse Attention 実装 — 未着手
    - [ ] T837.3.1 [高][エンジン][GPU] Indexer スコアリング・ブロック選択 WGSL シェーダ実装 — 未着手
    - [ ] T837.3.2 [高][エンジン][GPU] 選択ブロック Flash Attention WGSL シェーダ・ディスパッチ統合と検証 — 未着手
- [ ] T838 [高][エンジン][アーキテクチャ] Gated Residuals（4 ストリーム・rank-256 残差ミックス）の実装 — 未着手
  - [ ] T838.1 [高][エンジン] 4 ストリーム残差のフレーム定義・`footprint()` 拡張と NumPy 参照実装 — 未着手
  - [ ] T838.2 [高][エンジン] CPU (`forward/`)・WebGPU (`gpu/`) の Gated Residuals 実装 — 未着手
    - [ ] T838.2.1 [高][エンジン][CPU] `forward/` CPU の 4 ストリーム rank-256 ゲート混合実装と NumPy 突合テスト — 未着手
    - [ ] T838.2.2 [高][エンジン][GPU] `gpu/`・`shaders/` WebGPU の Gated Residuals シェーダ・ディスパッチ実装 — 未着手
- [ ] T839 [高][エンジン][アーキテクチャ] N-gram Embedding（PLE / 20B 級ルックアップテーブル）の OPFS オンデマンド参照実装 — 未着手
  - [ ] T839.1 [高][変換][OPFS] N-gram ルックアップ定義と Q4/Q8 PLE テーブルの変換・OPFS 保存実装 — 未着手
  - [ ] T839.2 [高][エンジン][OPFS] `tableInFile` 拡張による PLE オンデマンド読込と対象層加算の実装 — 未着手
    - [ ] T839.2.1 [高][エンジン][OPFS] `tableInFile`（`direct.rows`）拡張による N-gram 行オンデマンド読込・逆量子化 — 未着手
    - [ ] T839.2.2 [高][エンジン] CPU / WebGPU の対象層（layer 2 等）への PLE 加算パス実装と NumPy 突合テスト — 未着手
- [ ] T840 [高][メモリ][OPFS] 16 GiB Wasm メモリ上限を超える大型 MoE エキスパートの OPFS ストリーミング／LRU キャッシュ — 未着手
  - [ ] T840.1 [高][メモリ][OPFS] エキスパート単位の OPFS 配置・SyncAccessHandle 読込・LRU キャッシュ実装 — 未着手
    - [ ] T840.1.1 [高][変換][OPFS] 変換時のエキスパート単位アライメント配置とオフセット索引テーブル生成 — 未着手
    - [ ] T840.1.2 [高][メモリ][OPFS] `SyncAccessHandle` オンデマンド読込と固定容量メモリ内 LRU キャッシュ実装 — 未着手
  - [ ] T840.2 [高][メモリ][UI] OPFS オフロード込みのメモリ見積もりとデバイス互換性判定更新 — 未着手
- [ ] T841 [高][変換][量子化] Qwen4（`qwen4exp`）GGUF コンバータ・分割 GGUF 取得・`reasoning_effort` 対応 — 未着手
  - [ ] T841.1 [高][変換] `qwen4exp` ファミリー追加と MTP テンソルのスキップ／任意読込 — 未着手
  - [ ] T841.2 [高][Worker] 分割 GGUF シャード（`00001-of-0000N` 等）の自動連結取得対応 — 未着手
  - [ ] T841.3 [中][UI][テンプレート] `reasoning_effort`・`preserve_thinking` のテンプレートと設定 UI 対応 — 未着手
    - [ ] T841.3.1 [中][テンプレート] `reasoning_effort`・`preserve_thinking` のチャットテンプレート展開対応 — 未着手
    - [ ] T841.3.2 [中][UI] `#settings` UI・URL パラメータ・`composer.ts` からの推論強度切替対応 — 未着手
- [ ] T842 [中][カタログ] 既存エンジン対応済み 20B〜32B 級 Dense 低ビットモデルのカタログ拡充 — 未着手
  - [ ] T842.1 [中][カタログ] 20B〜32B 級 Dense 低ビット候補モデルの選定と変換・推論検証 — 未着手
  - [ ] T842.2 [中][カタログ] `catalog/models.json` 追加・`picker-meta` 更新とコントラクト検証 — 未着手
- [ ] T843 [中][カタログ] MoE 基盤対応モデル（Qwen3-30B-A3B / Qwen3.5 MoE / gpt-oss-20b / Qwen4-35B-A3B 等）のカタログ追加と精度検証 — 未着手
  - [ ] T843.1 [中][カタログ] 汎用 Sparse MoE モデル群（Qwen3-30B-A3B / Qwen3.5 MoE / gpt-oss-20b 等）の検証とカタログ登録 — 未着手
    - [ ] T843.1.1 [中][カタログ] Qwen3-30B-A3B / Qwen3.5 MoE 系の変換・精度突合とカタログ追加 — 未着手
    - [ ] T843.1.2 [中][カタログ] gpt-oss-20b 等その他 MoE モデルの変換・精度突合とカタログ追加 — 未着手
  - [ ] T843.2 [中][カタログ] Qwen4-35B-A3B の変換・精度／メモリ検証とカタログ登録 — 未着手
- [ ] T844 [中][マルチモーダル] Qwen4-35B-A3B ビジョンエンコーダ（ViT / `mmproj`）対応 — 未着手
  - [ ] T844.1 [中][マルチモーダル] Qwen4 ViT (`mmproj`) の `worker/vision.ts` 統合 — 未着手
  - [ ] T844.2 [中][マルチモーダル] Qwen4 テキスト＋画像入力の推論検証とテスト追加 — 未着手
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
- 中身: Qwen3-30B-A3B・Qwen3.5 MoE・gpt-oss-20b・Qwen4-35B-A3B の共通土台として Sparse MoE をエンジン全体へ組み込む。

#### T836.1 [高][エンジン] MoE フォーム・契約・レイアウト・メモリ見積もり定義 — 状態: **未着手**
- 中身: `contracts/form.ts`・`contracts/plan.ts`・`src/python/engine/layout.py`・`src/runtime/forward/sizes.ts`・`memory.ts`（`footprint()`）にルーター重み・エキスパート数・Top-K・共有エキスパート・低ビットブロック配置の定義を追加する。
- 検証: `python3 scripts/gen_schema.py --check`・`npm run types`・`npm run contracts`。

#### T836.2 [高][変換][エンジン] MoE の Python コンバータと NumPy 参照推論実装 — 状態: **未着手**
- 依存: T836.1 完了後。

##### T836.2.1 [高][変換] GGUF / safetensors の MoE ルーター・エキスパート重み変換と低ビットブロック保持 — 状態: **未着手**
- 中身: `src/python/convert/` でルーター重み・ルーテッドエキスパート・共有エキスパートを変換し、`conversion.blocks` による低ビットブロック直保持に対応する。
- 検証: `pytest -q tests/unit/`・`ruff`・`pyright`。

##### T836.2.2 [高][エンジン] NumPy 参照エンジンでの Top-K ルーティング・正規化・共有エキスパート加算 — 状態: **未着手**
- 依存: T836.2.1 完了後。
- 中身: Python NumPy エンジンにルーター評価・softmax / Top-K 正規化・選択エキスパート合成・共有エキスパート加算を追加し、擬似小規模 MoE モデルの単体テストを作成する。
- 検証: `pytest -q tests/unit/`・`pyright`。

#### T836.3 [高][エンジン][CPU] `forward/` CPU Wasm SIMD での Sparse MoE 推論実装 — 状態: **未着手**
- 依存: T836.2 完了後。

##### T836.3.1 [高][エンジン][CPU] ルーター行列積・softmax / Top-K 選択・重み付き合成の CPU 実装 — 状態: **未着手**
- 中身: 単トークンおよびプロンプトバッチの両経路でルーター出力から Top-K エキスパート ID と正規化重みを算出する処理を追加する。
- 検証: `npm run types`・`npm run contracts`。

##### T836.3.2 [高][エンジン][CPU] アクティブエキスパート行列積・共有エキスパート加算と NumPy 突合テスト — 状態: **未着手**
- 依存: T836.3.1 完了後。
- 中身: 選択された Top-K エキスパートのみの行列積（int8 / llama.cpp ブロック / ternary 対応）と共有エキスパート加算を実装し、擬似小規模 MoE モデルで NumPy と出力を突合検証する。
- 検証: 擬似 MoE NumPy 突合テスト・`npm run types`・`npm run contracts`。

#### T836.4 [高][エンジン][GPU] `gpu/`・`shaders/` WebGPU での Sparse MoE シェーダ・ディスパッチ実装 — 状態: **未着手**
- 依存: T836.3 完了後。

##### T836.4.1 [高][エンジン][GPU] ルーター評価・Top-K 選択・選択エキスパート行列積 WGSL シェーダ実装 — 状態: **未着手**
- 中身: `src/runtime/shaders/` に MoE ルーター・Top-K・エキスパート行列積・重み付き加算の WGSL シェーダを追加し、静的検証を通す。
- 検証: `node scripts/validate_wgsl.ts`・`npm run contracts`。

##### T836.4.2 [高][エンジン][GPU] `gpu/` ワーカーへの MoE バッファ配置・ディスパッチ統合と検証 — 状態: **未着手**
- 依存: T836.4.1 完了後。
- 中身: `src/runtime/gpu/` に MoE 重みバッファ・バインドグループ・ディスパッチを組み込み、`tests/gpu/` で CPU 結果と突合検証する。
- 検証: `tests/gpu/` 検証・`npm run types`・`npm run contracts`。

### T837 [高][エンジン][アーキテクチャ] Qwen Sparse Attention（ブロック Indexer 付きスパースアテンション）の実装 — 状態: **未着手**
- 中身: 4-token ブロック Indexer（MQA 4 Q / 1 shared K・head dim 128・top-512 ブロック選択）を用いたスパースアテンションを実装する。

#### T837.1 [高][エンジン] ブロック Indexer・Sparse Attention の契約定義と NumPy 参照実装 — 状態: **未着手**

##### T837.1.1 [高][エンジン] ブロック Indexer・Sparse Attention の契約・レイアウト定義 — 状態: **未着手**
- 中身: Indexer のヘッド数・次元・ブロックサイズ・top-K 予算を `contracts/form.ts`・`plan.ts`・`layout.py`・`sizes.ts`・`footprint()` へ定義する。
- 検証: `python3 scripts/gen_schema.py --check`・`npm run types`・`npm run contracts`。

##### T837.1.2 [高][エンジン] 4-token ブロック Indexer と Sparse Attention の NumPy 参照実装・単体テスト — 状態: **未着手**
- 依存: T837.1.1 完了後。
- 中身: MQA 4 Q / 1 shared K のブロック Indexer スコア計算・top-512 ブロック選択・Sparse Attention の NumPy 参照実装と擬似モデルテストを追加する。
- 検証: `pytest -q tests/unit/`・`pyright`。

#### T837.2 [高][エンジン][CPU] `forward/` CPU でのブロック Indexer・Sparse Attention 実装 — 状態: **未着手**
- 依存: T837.1 完了後。

##### T837.2.1 [高][エンジン][CPU] 4-token ブロック Indexer スコア計算と top-K ブロック選択の CPU 実装 — 状態: **未着手**
- 中身: ブロック単位の K 集約と Indexer クエリの内積・top-K ブロック索引選択を `src/runtime/forward/` に実装する。
- 検証: `npm run types`・`npm run contracts`。

##### T837.2.2 [高][エンジン][CPU] 選択ブロック KV 参照 Sparse Attention の CPU 実装と NumPy 突合テスト — 状態: **未着手**
- 依存: T837.2.1 完了後。
- 中身: 選択されたブロックの KV のみを参照するアテンション計算を実装し、擬似小規模モデルで NumPy と出力を突合検証する。
- 検証: 擬似モデル NumPy 突合テスト・`npm run types`・`npm run contracts`。

#### T837.3 [高][エンジン][GPU] `gpu/`・`shaders/` WebGPU での Indexer・Sparse Attention 実装 — 状態: **未着手**
- 依存: T837.2 完了後。

##### T837.3.1 [高][エンジン][GPU] Indexer スコアリング・ブロック選択 WGSL シェーダ実装 — 状態: **未着手**
- 中身: Indexer のブロックスコア計算と top-K 選択を行う WGSL シェーダを実装する。
- 検証: `node scripts/validate_wgsl.ts`・`npm run contracts`。

##### T837.3.2 [高][エンジン][GPU] 選択ブロック Flash Attention WGSL シェーダ・ディスパッチ統合と検証 — 状態: **未着手**
- 依存: T837.3.1 完了後。
- 中身: 選択ブロックのみを走査する Flash Attention シェーダを `src/runtime/gpu/` に統合し、`tests/gpu/` で検証する。
- 検証: `tests/gpu/` 検証・`node scripts/validate_wgsl.ts`・`npm run contracts`。

### T838 [高][エンジン][アーキテクチャ] Gated Residuals（4 ストリーム・rank-256 残差ミックス）の実装 — 状態: **未着手**
- 中身: 各サブレイヤー前後で 4 ストリームを rank-256 ゲート混合する残差パスを実装する。

#### T838.1 [高][エンジン] 4 ストリーム残差のフレーム定義・`footprint()` 拡張と NumPy 参照実装 — 状態: **未着手**
- 中身: `form.ts` / `plan.ts` / `layout.py` / `memory.ts` にマルチストリーム残差のバッファ定義とメモリ見積もりを追加し、Python NumPy 参照実装を整備する。
- 検証: `pytest -q tests/unit/`・`tests/runtime/frame-check.ts`・`npm run types`。

#### T838.2 [高][エンジン] CPU (`forward/`)・WebGPU (`gpu/`) の Gated Residuals 実装 — 状態: **未着手**
- 依存: T838.1 完了後。

##### T838.2.1 [高][エンジン][CPU] `forward/` CPU の 4 ストリーム rank-256 ゲート混合実装と NumPy 突合テスト — 状態: **未着手**
- 中身: CPU エンジンのサブレイヤー前後へ 4 ストリーム残差ゲート混合を組み込み、擬似小規模モデルで NumPy と突合検証する。
- 検証: 擬似モデル NumPy 突合テスト・`tests/runtime/frame-check.ts`・`npm run types`。

##### T838.2.2 [高][エンジン][GPU] `gpu/`・`shaders/` WebGPU の Gated Residuals シェーダ・ディスパッチ実装 — 状態: **未着手**
- 依存: T838.2.1 完了後。
- 中身: 4 ストリーム残差混合の WGSL シェーダと GPU ワーカーディスパッチを実装し、`tests/gpu/` で検証する。
- 検証: `node scripts/validate_wgsl.ts`・`tests/gpu/` 検証・`npm run contracts`。

### T839 [高][エンジン][アーキテクチャ] N-gram Embedding（PLE / 20B 級ルックアップテーブル）の OPFS オンデマンド参照実装 — 状態: **未着手**
- 中身: 20B 級の N-gram Embedding（PLE）を 16 GiB Wasm メモリ外の OPFS ファイルへ逃がし、トークンごとにオンデマンド参照する。

#### T839.1 [高][変換][OPFS] N-gram ルックアップ定義と Q4/Q8 PLE テーブルの変換・OPFS 保存実装 — 状態: **未着手**
- 中身: N-gram ハッシュ／インデックス仕様の定義、GGUF からの PLE テンソル抽出（Q4/Q8 量子化保持）、および OPFS ファイルへのストリーム書き出しを実装する。
- 検証: `pytest -q tests/unit/`・`npm run types`・`npm run contracts`。

#### T839.2 [高][エンジン][OPFS] `tableInFile` 拡張による PLE オンデマンド読込と対象層加算の実装 — 状態: **未着手**
- 依存: T839.1 完了後。

##### T839.2.1 [高][エンジン][OPFS] `tableInFile`（`direct.rows`）拡張による N-gram 行オンデマンド読込・逆量子化 — 状態: **未着手**
- 中身: 既存 Gemma 4 向け `tableInFile` を拡張し、トークン列の N-gram インデックスから OPFS の該当行を都度読み出して逆量子化する処理を追加する。
- 検証: 擬似小規模 PLE テーブルの読込テスト・`npm run types`。

##### T839.2.2 [高][エンジン] CPU / WebGPU の対象層（layer 2 等）への PLE 加算パス実装と NumPy 突合テスト — 状態: **未着手**
- 依存: T839.2.1 完了後。
- 中身: 読み出した PLE ベクトルを CPU / WebGPU の指定層へ加算するパスを実装し、NumPy 参照実装と突合検証する。
- 検証: 擬似 PLE モデル NumPy 突合テスト・`npm run contracts`。

### T840 [高][メモリ][OPFS] 16 GiB Wasm メモリ上限を超える大型 MoE エキスパートの OPFS ストリーミング／LRU キャッシュ — 状態: **未着手**
- 依存: T836 完了後。
- 中身: Memory64 上限（16 GiB）を超える大型 MoE モデルをブラウザで動かすため、非アクティブエキスパートを OPFS へ逃がす。

#### T840.1 [高][メモリ][OPFS] エキスパート単位の OPFS 配置・SyncAccessHandle 読込・LRU キャッシュ実装 — 状態: **未着手**
- 依存: T836.3 完了後。

##### T840.1.1 [高][変換][OPFS] 変換時のエキスパート単位アライメント配置とオフセット索引テーブル生成 — 状態: **未着手**
- 中身: 各層・各エキスパートの重みを OPFS ファイル上へブロック境界で整列配置し、ランダムリード用のオフセット索引を生成・保存する。
- 検証: `pytest -q tests/unit/`・`npm run types`。

##### T840.1.2 [高][メモリ][OPFS] `SyncAccessHandle` オンデマンド読込と固定容量メモリ内 LRU キャッシュ実装 — 状態: **未着手**
- 依存: T840.1.1 完了後。
- 中身: アクティブになった Top-K エキスパートのみを `SyncAccessHandle` で読み込み、固定上限バッファ内で LRU 置換するキャッシュと単体テストを実装する。
- 検証: `tests/runtime/` 単体テスト・`npm run types`・`npm run contracts`。

#### T840.2 [高][メモリ][UI] OPFS オフロード込みのメモリ見積もりとデバイス互換性判定更新 — 状態: **未着手**
- 依存: T840.1 完了後。
- 中身: `src/runtime/forward/memory.ts` と `src/models/picker-meta.ts` で OPFS オフロード前提の常駐メモリ試算と互換性バッジ表示（RAM 要件・OPFS 容量要件）を更新する。
- 検証: `tests/contracts/picker-meta-check.ts`・`npm run types`・`npm run contracts`。

### T841 [高][変換][量子化] Qwen4（`qwen4exp`）GGUF コンバータ・分割 GGUF 取得・`reasoning_effort` 対応 — 状態: **未着手**
- 依存: T836・T837・T838・T839 完了後。
- 中身: Qwen4-35B-A3B 固有の変換・取得・推論設定周りを整備する。

#### T841.1 [高][変換] `qwen4exp` ファミリー追加と MTP テンソルのスキップ／任意読込 — 状態: **未着手**
- 中身: `src/python/convert/` に `qwen4exp` ファミリーを追加し、Multi-Token Prediction（MTP）テンソルを通常ロード時に安全スキップする処理と単位テストを実装する。
- 検証: `pytest -q tests/unit/`・`ruff`・`pyright`。

#### T841.2 [高][Worker] 分割 GGUF シャード（`00001-of-0000N` 等）の自動連結取得対応 — 状態: **未着手**
- 中身: `src/runtime/worker/sources.ts`・`conduct.ts`・`repository.ts` を拡張し、大型モデルの分割 GGUF ファイルを連結ストリームとして透過取得・変換できるようにする。
- 検証: `tests/worker/` ユニットテスト・`npm run types`・`npm run contracts`。

#### T841.3 [中][UI][テンプレート] `reasoning_effort`・`preserve_thinking` のテンプレートと設定 UI 対応 — 状態: **未着手**

##### T841.3.1 [中][テンプレート] `reasoning_effort`・`preserve_thinking` のチャットテンプレート展開対応 — 状態: **未着手**
- 中身: `worker/template.ts` と Jinja 展開で `reasoning_effort`（`off`/`low`/`high`/`xhigh`）と `preserve_thinking` を渡せるようにし、テストを追加する。
- 検証: `tests/contracts/jinja-check.ts`・`npm run types`。

##### T841.3.2 [中][UI] `#settings` UI・URL パラメータ・`composer.ts` からの推論強度切替対応 — 状態: **未着手**
- 依存: T841.3.1 完了後。
- 中身: 対応モデル選択時に `#settings` で `reasoning_effort` を切り替えられるコントロールと URL パラメータ同期を追加する。
- 検証: `npm run types`・`npm run lint`・`npm run build && node tests/checks/dist-check.ts`。

### T842 [中][カタログ] 既存エンジン対応済み 20B〜32B 級 Dense 低ビットモデルのカタログ拡充 — 状態: **未着手**
- 中身: 既存の `conversion.blocks`（`IQ2_XXS`〜`Q4_K`）および 1-bit / ternary 基盤で即動作する 20B〜32B 級 Dense モデルを増やす。

#### T842.1 [中][カタログ] 20B〜32B 級 Dense 低ビット候補モデルの選定と変換・推論検証 — 状態: **未着手**
- 中身: Gemma 3/4 27B・Qwen3/3.5 14B〜32B 等の低ビット GGUF / 1-bit・ternary 候補をリストアップし、メモリ収容性（16 GiB 以内）と変換・出力精度を検証する。
- 検証: `scripts/verify_catalog.ts`・推論スモーク。

#### T842.2 [中][カタログ] `catalog/models.json` 追加・`picker-meta` 更新とコントラクト検証 — 状態: **未着手**
- 依存: T842.1 完了後。
- 中身: 検証済みモデルを `catalog/models.json` へ登録し、分割カタログ再生成・制作元／ファミリー分類更新・全コントラクト検証を行う。
- 検証: `npm run codegen:check`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T843 [中][カタログ] MoE 基盤対応モデル（Qwen3-30B-A3B / Qwen3.5 MoE / gpt-oss-20b / Qwen4-35B-A3B 等）のカタログ追加と精度検証 — 状態: **未着手**
- 依存: T836・T840・T841 完了後。
- 中身: MoE 基盤および Qwen4 拡張の完了後に実モデルをカタログへ追加する。

#### T843.1 [中][カタログ] 汎用 Sparse MoE モデル群（Qwen3-30B-A3B / Qwen3.5 MoE / gpt-oss-20b 等）の検証とカタログ登録 — 状態: **未着手**
- 依存: T836・T840 完了後。

##### T843.1.1 [中][カタログ] Qwen3-30B-A3B / Qwen3.5 MoE 系の変換・精度突合とカタログ追加 — 状態: **未着手**
- 中身: Qwen3-30B-A3B / Qwen3.5 MoE の低ビット GGUF 変換・NumPy / llama.cpp 精度突合・メモリ実測を行い、`catalog/models.json` へ登録する。
- 検証: `npm run codegen:check`・`npm run contracts`。

##### T843.1.2 [中][カタログ] gpt-oss-20b 等その他 MoE モデルの変換・精度突合とカタログ追加 — 状態: **未着手**
- 中身: gpt-oss-20b 等の MoE モデルを変換・精度突合・メモリ実測して `catalog/models.json` へ登録し、ビルド検証を通す。
- 検証: `npm run codegen:check`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

#### T843.2 [中][カタログ] Qwen4-35B-A3B の変換・精度／メモリ検証とカタログ登録 — 状態: **未着手**
- 依存: T840・T841 完了後。
- 中身: Qwen4-35B-A3B（低ビット GGUF＋OPFS オフロード構成）の変換・精度突合・デスクトップ Chrome/Firefox での動作検証を行い、カタログ登録する。
- 検証: `npm run codegen:check`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T844 [中][マルチモーダル] Qwen4-35B-A3B ビジョンエンコーダ（ViT / `mmproj`）対応 — 状態: **未着手**
- 依存: T841 完了後。
- 中身: Qwen4-35B-A3B のネイティブ画像入力用 `mmproj`（約 890 MB）を既存ビジョンパイプラインへ統合する。

#### T844.1 [中][マルチモーダル] Qwen4 ViT (`mmproj`) の `worker/vision.ts` 統合 — 状態: **未着手**
- 依存: T841.1 完了後。
- 中身: Qwen4 向け `mmproj` の取得・キャッシュ・画像エンコード処理を `src/runtime/worker/vision.ts` とコンバータへ組み込む。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`。

#### T844.2 [中][マルチモーダル] Qwen4 テキスト＋画像入力の推論検証とテスト追加 — 状態: **未着手**
- 依存: T844.1・T843.2 完了後。
- 中身: テキスト＋画像プロンプトでの推論出力検証とコントラクトテストを追加する。
- 検証: `npm run types`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
