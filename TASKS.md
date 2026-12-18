# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) と [CHANGELOG.md](CHANGELOG.md) にある。


<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T978 [最優先][UI][モバイル] iPhone SE（375×667pt）等の狭小モバイル画面向けチャット UI 抜本刷新 — 進行中
  - [ ] T978.1 [最優先][UI] モバイルヘッダーの 1〜2 段圧縮と重複コントロール整理 — 完了
    - [ ] T978.1.1 [最優先][UI] 狭小幅（`<= 640px`）で `.github-corner` リボンと `.badge`（`experiment`）を非表示化し `header` 右端の 60px 余白を解消（GitHub 導線は intro・設定内に維持） — 完了
    - [ ] T978.1.2 [最優先][UI] 重複しているローカル読込（`<label class="open">`）と `<button id="local-folder-btn">Folder</button>` を整理し、言語切替（`#locale-toggle`）とともに単独行折り返しを起こさないコンパクト配置またはメニュー内へ統合 — 完了
    - [ ] T978.1.3 [最優先][UI] モデル選択 `<select id="model">`・履歴ボタン（`#history-toggle`）・補助メニューを 1〜2 段（合計高さ `<= 84px`）に収めるレスポンシブ CSS を `src/styles/chat.css` に実装 — 完了
  - [ ] T978.2 [最優先][UI] フッター常時占有の解消（統合 `+` 添付ドロワー・ステータス 1 行化・文脈表示） — 完了
    - [ ] T978.2.1 [最優先][UI] `#status` を狭小幅で 1 行省略表示（`text-overflow: ellipsis`・ヘッダーと重複するモデル名接頭辞を省略・タップで `#load-stats` 詳細展開）にし、トークン数表示をインライン圧縮 — 完了
    - [ ] T978.2.2 [最優先][UI] 常時露出している `#rag-bar`（`Attach docs`・`Hybrid (BM25+Vector)`）・`#audio-attach-bar`（`Attach audio` / `Record`）・`#vision`（画像/動画添付）を入力欄左の統合 `+` ボタン（モバイルはボトムシート/ポップオーバー）へ格納し、添付がある時だけ最小チップ行を表示 — 完了
    - [ ] T978.2.3 [最優先][UI] `#branch-bar`（`Edit & branch` / `Regenerate` / `< 1 / 1 >`）の常時固定を廃止し、応答がある時のみ文脈表示（分岐が `1 / 1` の時は前後ボタンを非表示、狭小幅ではコンパクト化） — 完了
    - [ ] T978.2.4 [最優先][UI] `#context-meter` を狭小幅では極細プログレスバー（2〜3px）またはステータス詳細内へ統合し、常時 1 行消費を解消 — 完了
  - [ ] T978.3 [高][UI] コンポーザー整列修正・音声 UI 重複解消・iOS Safari ビューポート対応 — 完了
    - [ ] T978.3.1 [高][UI] `#composer` 内の `#settings-open`・`+` 添付ボタン・`#prompt`・`#voice-mic`・`#run` を 1 本のベースラインに整列し、マイクボタンによる左余白ズレと音声添付/録音 UI との重複を解消 — 完了
    - [ ] T978.3.2 [高][UI] `100dvh`・`visualViewport`・`env(safe-area-inset-top)` / `env(safe-area-inset-bottom)` に対応し、iOS Safari のアドレスバー伸縮やキーボード展開時に iOS ステータスバーと UI が重ならないよう制御 — 完了
    - [ ] T978.3.3 [最優先][UI] キーボード展開時（`visualViewport.height < 420px` または `#prompt` フォーカス時）の超コンパクトモードを実装し、フッターの `#status`・補助バーを自動退避してコンポーザーのみ（`<= 72px`）とし直近の会話ログを視界内に維持 — 完了
    - [ ] T978.3.4 [高][UI] 全ボタンの最小タップ領域（36〜44px）・`aria-label`・ボトムシート開閉時のフォーカス管理のアクセシビリティ整合を確認 — 完了
  - [ ] T978.4 [高][テスト][実機] iPhone SE（375×667）レイアウト回帰ゲート追加と実機検証 — 進行中
    - [ ] T978.4.1 [高][テスト] `tests/contracts/styles-responsive-check.ts` と `tests/browser/mobile-overflow.ts` に iPhone SE 通常時（`375×667`: 横溢れ 0・`#chat >= 60%`・`header <= 88px`・アイドル時 `footer <= 110px`）およびキーボード展開相当（`375×300`: ステータスバー重なり 0・`#chat >= 140px`・`footer <= 80px`）の自動回帰アサーションを追加 — 完了
    - [ ] T978.4.2 [高][テスト] 既存 UI 契約テスト群（`page-modules-check`・`page-parts-check`・`ui-a11y-check`・`rag-panel-check`・`branches-check`・`audio-input-check`・`voice-check`）の互換性維持と全通過を確認 — 完了
    - [ ] T978.4.3 [高][実機] iPhone SE 実機 Safari で会話表示・入力・添付メニュー・設定シート・ソフトウェアキーボード展開時の操作性を再確認 — 未着手
- [ ] T942 [最優先][実機][検証] ターゲット全実機マトリクス検証・最終通過確認（旧 `T979`・`T2994` 統合） — 未着手
  - [ ] T942.1 [最優先][実機] モバイル実機検証（Android Xiaomi 13T Pro Chrome・iPhone SE Safari） — 未着手
    - [ ] T942.1.1 [最優先][実機] Xiaomi 13T Pro Chrome で `T978` モバイル UI・`MutationObserver` 動作・`?run=standard`/`?run=quick` 実測および 2B/3B（6.5 GiB 閾値）メモリ境界を検証（旧 `T979`） — 未着手
    - [ ] T942.1.2 [最優先][実機] iPhone SE Safari で狭小幅 UI・キーボード展開・Web Inspector ログ・メモリ挙動を検証 — 未着手
  - [ ] T942.2 [高][実機] デスクトップ・Chromebook 実機検証（Windows・macOS・ARM Chromebook） — 未着手
    - [ ] T942.2.1 [高][実機] Windows NVIDIA Chrome（7B〜27B・Direct3D f16 丸め・`timestamp-query`）および Firefox/Edge（Wasm64・`Atomics.wait`・OPFS）を検証 — 未着手
    - [ ] T942.2.2 [高][実機] macOS Safari（4 GiB 超 Wasm64・WebGPU）および ARM Chromebook（`deviceMemory=4`・int6 自動選択・GPU 単独配置）を検証 — 未着手
  - [ ] T942.3 [高][終盤] 全実機最終通過認定・計測アーカイブ・回帰テスト還元（旧 `T2994`） — 未着手
    - [ ] T942.3.1 [高][修正] 全実機で検出された端末固有不具合の原因特定と最小修正・契約/ブラウザ E2E ゲートへの還元 — 未着手
    - [ ] T942.3.2 [中][記録] 全実機の計測 JSON・互換差を `docs/notes/benchmarks/` および `docs/notes/owner-devices.md` へアーカイブ — 未着手
- [ ] T104 [低][性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
  - [ ] T104.1 [低][調査] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のブラウザ実装状況（Chrome / Firefox / Safari 既定有効化）定期追跡 — 保留
    - [ ] T104.1.1 [低][調査] WebAssembly Relaxed/FP16 (`f16x8`) 提案の標準化ステータスと主要 3 エンジン実装状況確認 — 保留
    - [ ] T104.1.2 [低][設計] 再開条件を満たした際の活性値帯域・float16 原本での理論ゲイン再見積もり — 保留
  - [ ] T104.2 [低][WASM] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のプロトタイプカーネル設計と数値誤差境界定義 — 保留
    - [ ] T104.2.1 [低][WASM] `kernels/` 向け `f16x8` ドット積・フォールバック分岐インターフェース設計 — 保留
    - [ ] T104.2.2 [低][精度] f16 活性丸めによるパープレキシティ・最大誤差許容基準の策定 — 保留
  - [ ] T104.3 [低][検証] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 の実機ベンチマーク評価と採用可否判定 — 保留
    - [ ] T104.3.1 [低][ベンチマーク] ARM64 / x86_64 実機での f32 vs f16 活性スループット比較計測 — 保留
    - [ ] T104.3.2 [低][記録] 計測結果の `docs/notes/learned/cpu-kernels.md` 記録と本採用/継続保留判定 — 保留
- [ ] T3144 [中][SDK][運用] Pure-Python SDK（`pyodide_llm`）・CI 全 15 ワークフロー・Docker・本番実測整備 — 進行中
  - [ ] T3144.1 [中][SDK] `src/pyodide_llm/` 全 11 ファイルの API 拡充と配布・Python 3.14+ CI 化 — 完了
    - [ ] T3144.1.1 [中][SDK] `src/pyodide_llm/{api,cli,mcp}.py` への `embed`/`rerank`/`seq2seq` 公開 API 追加と全 11 モジュール契約監査 — 完了
    - [ ] T3144.1.2 [低][配布] `pyodide-llm` wheel ビルド・CLI/MCP スモーク検証の CI 化および Python 3.14+ 継続互換ゲート拡張 — 完了
  - [ ] T3144.2 [高][CI] 全 15 `.github/workflows/*.yml`・Docker・worktree DX・本番サイト実測認定 — 進行中
    - [ ] T3144.2.1 [中][CI] `.github/workflows/*.yml` 全 15 本の最小権限・`concurrency`・タイムアウト・キャッシュ効率最適化 — 完了
    - [ ] T3144.2.2 [低][運用] `Dockerfile`（`T940`）ビルド再現性・COOP/COEP ヘルスチェック検証および worktree `src/runtime/built/` 案内改善（`T3131` 残） — 完了
    - [ ] T3144.2.3 [高][公開] `T2998` ライブサイト本番最終実測認定（合成監視・3 OS × 5 ブラウザ COI・Lighthouse・Core Web Vitals） — 未着手
- [ ] T3154 [最優先][CI][運用] 履歴分析由来の CI 再発防止（事前一括ゲート強化・境界台帳自動同期・高頻度変更点の回帰保護） — 未着手
  - [ ] T3154.1 [最優先][CI] `scripts/preflight_check.py` への高速一括事前ゲート統合 — 未着手
    - [ ] T3154.1.1 [最優先][CI] `preflight_check.py` へ `test_python_ts_boundary.py`・`test_python_ts_boundary_audit_t2697.py`・`task-ledger-check.ts`・`silent-check.ts` を組み込み、push 前の単一コマンドで検出可能にする — 未着手
    - [ ] T3154.1.2 [高][テスト] `preflight_check.py` の異常系（未登録 TS・規約違反コミット件名・サイレント catch）を検証する単体テストを追加する — 未着手
  - [ ] T3154.2 [高][自動化] `docs/notes/python-ts-boundary.md` 行数・サマリ自動同期スクリプト整備 — 未着手
    - [ ] T3154.2.1 [高][スクリプト] `scripts/sync_python_ts_boundary.py`（`--write` / `--check`）を実装し、全 TS/TSX の行数と層別サマリ・合計行の機械同期を可能にする — 未着手
    - [ ] T3154.2.2 [中][ドキュメント] `docs/notes/README.md` 等の説明文に含まれるファミリー数・モデル数などの鮮度ズレを `docs-check.ts` で検知できるよう拡張する — 未着手
- [ ] T3155 [最優先][Python][サイズ] Python アーカイブ予算逼迫解消（`ui.zip` 96%・`engine.zip`/`core.zip` 95% の圧縮と再分割） — 未着手
  - [ ] T3155.1 [最優先][ビルド] `scripts/python_archive.py` へのビルド時 AST docstring 除去オプション導入 — 未着手
    - [ ] T3155.1.1 [最優先][ビルド] ZIP 生成時に AST ベースで docstring（現在 7.1〜10.8% 占有）を安全除去する処理を追加し、全アーカイブのバイト削減量と `pytest` 機能非劣化を検証する — 未着手
    - [ ] T3155.1.2 [高][テスト] docstring 除去後の全 ZIP で `pyodide` / Python インポート・ヘルプ出力・CLI/MCP 契約が壊れないことを回帰テストで保証する — 未着手
  - [ ] T3155.2 [高][構成] `ui.zip`・`core.zip` のモジュール再分割とオンデマンド読み込み最適化 — 未着手
    - [ ] T3155.2.1 [高][構成] `ui.zip` と `core.zip` の高サイズモジュール上位群を棚卸しし、初期起動不要な解析・エクスポート系をオンデマンドチャンクへ分離する — 未着手
    - [ ] T3155.2.2 [中][予算] 圧縮・再分割後の実測値に基づき `python_archive.py` の予算閾値と余裕率（15% 以上）を契約テストへ固定する — 未着手
- [ ] T3156 [高][Python][UI] 残存 Layer 2 大型 UI パネル制御ロジックの Python（`ui.zip`）正本化 — 未着手
  - [ ] T3156.1 [高][Python] `src/page/json-schema-ui.ts`・`support-report.ts` の純粋ロジック Python 移行 — 未着手
    - [ ] T3156.1.1 [高][Python] `json-schema-ui.ts`（1,332 行）のスキーマ検証・テンプレート整形・エラー整形を `src/python/engine/` へ移行し、TS 側は DOM バインディングのみへ縮退する — 未着手
    - [ ] T3156.1.2 [高][Python] `support-report.ts`（769 行）の診断サマリ集計・匿名化・レポート整形を Python へ移行し、既存契約テスト全通過を確認する — 未着手
  - [ ] T3156.2 [高][Python] `src/page/rag-panel.ts`・`history.ts` の状態遷移・検索整形 Python 移行 — 未着手
    - [ ] T3156.2.1 [高][Python] `rag-panel.ts`（983 行）の文書チャンク計画・検索結果ランキング整形を Python 正本へ集約する — 未着手
    - [ ] T3156.2.2 [中][Python] `history.ts`（869 行）の会話エクスポート・フィルタ・検索インデックス整形を Python へ集約し、フロントバンドル削減と境界台帳更新を完了する — 未着手
- [ ] T3157 [高][Python][整理] `src/benchmark/tables/*`（22 ファイル 2,207 行）の静的 JSON 統一と `vitest.config.ts` 整理対象ゼロ化 — 未着手
  - [ ] T3157.1 [高][Python] `src/benchmark/tables/*` 22 ファイルのビルド時 Python 静的 JSON 生成化 — 未着手
    - [ ] T3157.1.1 [高][Python] `gpu.ts`・`gpusection.ts`・`cpu.ts`・`layersteps.ts`・`rounds.ts` 等の表定義を Python スクリプト生成の静的 JSON + `benchmark.zip` 集計へ置換する — 未着手
    - [ ] T3157.1.2 [中][テスト] `/benchmark/` 描画・表契約テスト・`codegen:check` の全通過と境界台帳更新を確認する — 未着手
  - [ ] T3157.2 [中][整理] 境界台帳の `整理対象 (T977.2)`（`vitest.config.ts`）棚卸しとゼロ化 — 未着手
    - [ ] T3157.2.1 [中][整理] `vitest.config.ts`（56 行）のプロジェクト構成・除外設定を現行テスト構成に合わせて整理し、境界台帳の分類を確定して `整理対象` を 0 件化する — 未着手
- [ ] T3158 [中][WebGPU][性能] 次世代 WebGPU 最適化（Q4 KV キャッシュ・Dynamic Offsets / Indirect Dispatch・`timestamp-query`） — 未着手
  - [ ] T3158.1 [中][WebGPU] Q4 KV キャッシュの実装と精度・VRAM 検証 — 未着手
    - [ ] T3158.1.1 [中][WebGPU] `src/python/engine/kv_q4.py` と WGSL シェーダを実装し、Q8_0 比約半減の VRAM 使用量と perplexity / max-abs-diff 許容範囲を検証する — 未着手
  - [ ] T3158.2 [中][WebGPU] Dynamic Buffer Offsets・MoE `dispatchWorkgroupsIndirect` 導入 — 未着手
    - [ ] T3158.2.1 [中][WebGPU] `gpu_tape.py`・`tokenrun.ts`・`moe.ts` へ動的オフセット表と活性エキスパート限定 Indirect Dispatch を組み込み、非対応環境フォールバック契約を検証する — 未着手
  - [ ] T3158.3 [低][ベンチマーク] `timestamp-query` ネイティブ GPU 計測統合 — 未着手
    - [ ] T3158.3.1 [低][ベンチマーク] `src/runtime/gpu/timing.ts` と `/benchmark/` で `timestamp-query` 対応環境でのレイヤー別マイクロ秒計測と非対応環境フォールバックを統合する — 未着手
- [ ] T3159 [中][推論][省メモリ] 大型疎 MoE OPFS 先読み・ハイブリッド SSM 統一・自己投機マルチトークン基盤 — 未着手
  - [ ] T3159.1 [中][省メモリ] `memory.ts` / `opfs.ts` 計画ロジック Python 化と MoE OPFS 先読み — 未着手
    - [ ] T3159.1.1 [中][省メモリ] `src/runtime/forward/memory.ts`・`src/runtime/kept/opfs.ts` のキャッシュ容量・ロード順序計画を Python へ集約し、MoE 活性エキスパート先読み（prefetch）のシミュレーション検証を追加する — 未着手
  - [ ] T3159.2 [中][推論] ハイブリッド SSM / 線形アテンション状態更新の共通抽象化 — 未着手
    - [ ] T3159.2.1 [中][推論] Mamba-2・RWKV-7・LFM3 の O(1) 再帰状態更新インタフェースを `stateful.ts` と Python エンジン側で共通化し、長文脈パリティテストを拡充する — 未着手
  - [ ] T3159.3 [低][実験] 自己投機（マルチトークンヘッド）単体評価基盤 — 未着手
    - [ ] T3159.3.1 [低][実験] `src/python/engine/speculative.py`・`joint_head.py` を用いた別ドラフト不要のマルチトークン予測ベンチマークと受理率・帯域効率評価を追加する — 未着手
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」→「終盤（Python 正本化・TS 縮退・最終整理）」の順で進める。

### T978 [最優先][UI][モバイル] iPhone SE（375×667pt）等の狭小モバイル画面向けチャット UI 抜本刷新 — 状態: **進行中**
- 背景: iPhone SE（375×667pt・Safari 下部バー表示時）の実機確認では、通常時でも 3 段ヘッダー（重複フォルダボタン・単独行折り返し言語切替・GitHub リボン）と常時展開された多段フッター（3 行ステータス文・`#branch-bar`・`#rag-bar` 2 行・`#context-meter`・`#audio-attach-bar`・マイク配置がズレた `#composer`）が画面高の約 80% を占有し会話領域（`<main id="chat">`）が 2 行分しか見えない。さらにソフトウェアキーボード展開時（有効高 約 290〜310px）はフッター単体で画面全体を埋め尽くし、会話領域が完全に消滅（0px）した上で `#status` テキストが iOS ステータスバー（電波・時刻・電池）と重なって判読不能になる。通常時・キーボード展開時の双方で会話領域を確保するプログレッシブ・ディスクロージャー設計へ刷新する。

#### T978.1 [最優先][UI] モバイルヘッダーの 1〜2 段圧縮と重複コントロール整理 — 状態: **完了**
##### T978.1.1 [最優先][UI] 狭小幅（`<= 640px`）で `.github-corner` リボンと `.badge`（`experiment`）を非表示化し `header` 右端の 60px 余白を解消（GitHub 導線は intro・設定内に維持） — 状態: **完了**
##### T978.1.2 [最優先][UI] 重複しているローカル読込（`<label class="open">`）と `<button id="local-folder-btn">Folder</button>` を整理し、言語切替（`#locale-toggle`）とともに単独行折り返しを起こさないコンパクト配置またはメニュー内へ統合 — 状態: **完了**
##### T978.1.3 [最優先][UI] モデル選択 `<select id="model">`・履歴ボタン（`#history-toggle`）・補助メニューを 1〜2 段（合計高さ `<= 84px`）に収めるレスポンシブ CSS を `src/styles/chat.css` に実装 — 状態: **完了**

#### T978.2 [最優先][UI] フッター常時占有の解消（統合 `+` 添付ドロワー・ステータス 1 行化・文脈表示） — 状態: **完了**
##### T978.2.1 [最優先][UI] `#status` を狭小幅で 1 行省略表示（`text-overflow: ellipsis`・ヘッダーと重複するモデル名接頭辞を省略・タップで `#load-stats` 詳細展開）にし、トークン数表示をインライン圧縮 — 状態: **完了**
##### T978.2.2 [最優先][UI] 常時露出している `#rag-bar`（`Attach docs`・`Hybrid (BM25+Vector)`）・`#audio-attach-bar`（`Attach audio` / `Record`）・`#vision`（画像/動画添付）を入力欄左の統合 `+` ボタン（モバイルはボトムシート/ポップオーバー）へ格納し、添付がある時だけ最小チップ行を表示 — 状態: **完了**
##### T978.2.3 [最優先][UI] `#branch-bar`（`Edit & branch` / `Regenerate` / `< 1 / 1 >`）の常時固定を廃止し、応答がある時のみ文脈表示（分岐が `1 / 1` の時は前後ボタンを非表示、狭小幅ではコンパクト化） — 状態: **完了**
##### T978.2.4 [最優先][UI] `#context-meter` を狭小幅では極細プログレスバー（2〜3px）またはステータス詳細内へ統合し、常時 1 行消費を解消 — 状態: **完了**

#### T978.3 [高][UI] コンポーザー整列修正・音声 UI 重複解消・iOS Safari ビューポート対応 — 状態: **完了**
##### T978.3.1 [高][UI] `#composer` 内の `#settings-open`・`+` 添付ボタン・`#prompt`・`#voice-mic`・`#run` を 1 本のベースラインに整列し、マイクボタンによる左余白ズレと音声添付/録音 UI との重複を解消 — 状態: **完了**
##### T978.3.2 [高][UI] `100dvh`・`visualViewport`・`env(safe-area-inset-top)` / `env(safe-area-inset-bottom)` に対応し、iOS Safari のアドレスバー伸縮やキーボード展開時に iOS ステータスバーと UI が重ならないよう制御 — 状態: **完了**
##### T978.3.3 [最優先][UI] キーボード展開時（`visualViewport.height < 420px` または `#prompt` フォーカス時）の超コンパクトモードを実装し、フッターの `#status`・補助バーを自動退避してコンポーザーのみ（`<= 72px`）とし直近の会話ログを視界内に維持 — 状態: **完了**
##### T978.3.4 [高][UI] 全ボタンの最小タップ領域（36〜44px）・`aria-label`・ボトムシート開閉時のフォーカス管理のアクセシビリティ整合を確認 — 状態: **完了**

#### T978.4 [高][テスト][実機] iPhone SE（375×667）レイアウト回帰ゲート追加と実機検証 — 状態: **進行中**
##### T978.4.1 [高][テスト] `tests/contracts/styles-responsive-check.ts` と `tests/browser/mobile-overflow.ts` に iPhone SE 通常時（`375×667`: 横溢れ 0・`#chat >= 60%`・`header <= 88px`・アイドル時 `footer <= 110px`）およびキーボード展開相当（`375×300`: ステータスバー重なり 0・`#chat >= 140px`・`footer <= 80px`）の自動回帰アサーションを追加 — 状態: **完了**
##### T978.4.2 [高][テスト] 既存 UI 契約テスト群（`page-modules-check`・`page-parts-check`・`ui-a11y-check`・`rag-panel-check`・`branches-check`・`audio-input-check`・`voice-check`）の互換性維持と全通過を確認 — 状態: **完了**
##### T978.4.3 [高][実機] iPhone SE 実機 Safari で会話表示・入力・添付メニュー・設定シート・ソフトウェアキーボード展開時の操作性を再確認 — 状態: **未着手**

### T942 [最優先][実機][検証] ターゲット全実機マトリクス検証・最終通過確認（旧 `T979`・`T2994` 統合） — 状態: **未着手**
- 概要: モバイル（Android Xiaomi 13T Pro・iPhone SE Safari）・デスクトップ（Windows NVIDIA Chrome/Firefox/Edge・macOS Safari）・ARM Chromebook の実機動作・メモリ・速度検証と最終通過確認を一元管理する。

#### T942.1 [最優先][実機] モバイル実機検証（Android Xiaomi 13T Pro Chrome・iPhone SE Safari） — 状態: **未着手**
##### T942.1.1 [最優先][実機] Xiaomi 13T Pro Chrome で `T978` モバイル UI・`MutationObserver` 動作・`?run=standard`/`?run=quick` 実測および 2B/3B（6.5 GiB 閾値）メモリ境界を検証（旧 `T979`） — 状態: **未着手**
##### T942.1.2 [最優先][実機] iPhone SE Safari で狭小幅 UI・キーボード展開・Web Inspector ログ・メモリ挙動を検証 — 状態: **未着手**

#### T942.2 [高][実機] デスクトップ・Chromebook 実機検証（Windows・macOS・ARM Chromebook） — 状態: **未着手**
##### T942.2.1 [高][実機] Windows NVIDIA Chrome（7B〜27B・Direct3D f16 丸め・`timestamp-query`）および Firefox/Edge（Wasm64・`Atomics.wait`・OPFS）を検証 — 状態: **未着手**
##### T942.2.2 [高][実機] macOS Safari（4 GiB 超 Wasm64・WebGPU）および ARM Chromebook（`deviceMemory=4`・int6 自動選択・GPU 単独配置）を検証 — 状態: **未着手**

#### T942.3 [高][終盤] 全実機最終通過認定・計測アーカイブ・回帰テスト還元（旧 `T2994`） — 状態: **未着手**
##### T942.3.1 [高][修正] 全実機で検出された端末固有不具合の原因特定と最小修正・契約/ブラウザ E2E ゲートへの還元 — 状態: **未着手**
##### T942.3.2 [中][記録] 全実機の計測 JSON・互換差を `docs/notes/benchmarks/` および `docs/notes/owner-devices.md` へアーカイブ — 状態: **未着手**

### T104 [低][性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。

#### T104.1 [低][調査] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のブラウザ実装状況（Chrome / Firefox / Safari 既定有効化）定期追跡 — 状態: **保留**
##### T104.1.1 [低][調査] WebAssembly Relaxed/FP16 (`f16x8`) 提案の標準化ステータスと主要 3 エンジン実装状況確認 — 状態: **保留**
##### T104.1.2 [低][設計] 再開条件を満たした際の活性値帯域・float16 原本での理論ゲイン再見積もり — 状態: **保留**

#### T104.2 [低][WASM] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のプロトタイプカーネル設計と数値誤差境界定義 — 状態: **保留**
##### T104.2.1 [低][WASM] `kernels/` 向け `f16x8` ドット積・フォールバック分岐インターフェース設計 — 状態: **保留**
##### T104.2.2 [低][精度] f16 活性丸めによるパープレキシティ・最大誤差許容基準の策定 — 状態: **保留**

#### T104.3 [低][検証] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 の実機ベンチマーク評価と採用可否判定 — 状態: **保留**
##### T104.3.1 [低][ベンチマーク] ARM64 / x86_64 実機での f32 vs f16 活性スループット比較計測 — 状態: **保留**
##### T104.3.2 [低][記録] 計測結果の `docs/notes/learned/cpu-kernels.md` 記録と本採用/継続保留判定 — 状態: **保留**

### T3144 [中][SDK][運用] Pure-Python SDK（`pyodide_llm`）・CI 全 15 ワークフロー・Docker・本番実測整備 — 状態: **進行中**
- 概要: 外部配布される `pyodide_llm` SDK 全 11 ファイルの API 拡充と CI 化・全 15 ワークフロー最適化・Docker 検証・ライブ本番サイト実測認定を行う

#### T3144.1 [中][SDK] `src/pyodide_llm/` 全 11 ファイルの API 拡充と配布・Python 3.14+ CI 化 — 状態: **完了**

##### T3144.1.1 [中][SDK] `src/pyodide_llm/{api,cli,mcp}.py` への `embed`/`rerank`/`seq2seq` 公開 API 追加と全 11 モジュール契約監査 — 状態: **完了**
- 背景: SDK 側で非チャット系 3 機能が未公開であり全 11 モジュールの型・オフラインエラー案内も点検が必要である
- 作業: 3 機能の公開インタフェースとテストを追加し全 11 ファイルの公開シグネチャ・`pyright` strict 適合を確認する
- 完了条件: `src/pyodide_llm/` 全 11 ファイルが `ruff`・`pyright`・`pytest` をエラー 0 件で通過すること

##### T3144.1.2 [低][配布] `pyodide-llm` wheel ビルド・CLI/MCP スモーク検証の CI 化および Python 3.14+ 継続互換ゲート拡張 — 状態: **完了**
- 背景: PyPI 配布 wheel の自動スモーク検証と Python 3.14+（PEP 649/765）新規 152 ファミリー互換検証が未組込である
- 作業: wheel ビルド・インストール・CLI/MCP スモークと Python 3.14+ 互換チェックを CI へ組み込む
- 完了条件: wheel スモークと Python 3.14+ 互換テストが CI でグリーン通過すること

#### T3144.2 [高][CI] 全 15 `.github/workflows/*.yml`・Docker・worktree DX・本番サイト実測認定 — 状態: **進行中**

##### T3144.2.1 [中][CI] `.github/workflows/*.yml` 全 15 本の最小権限・`concurrency`・タイムアウト・キャッシュ効率最適化 — 状態: **完了**
- 背景: 全 15 ワークフローの権限最小化・重複ジョブキャンセル・依存バージョン最新表記・キャッシュ効率を揃える必要がある
- 作業: 全 15 YAML を監査・最適化し `workflows-check.ts` と構文検証を通す
- 完了条件: `workflows-check.ts` がエラー 0 件で通過し全 15 ワークフローが規約適合すること

##### T3144.2.2 [低][運用] `Dockerfile`（`T940`）ビルド再現性・COOP/COEP ヘルスチェック検証および worktree `src/runtime/built/` 案内改善（`T3131` 残） — 状態: **完了**
- 背景: Docker 配信の自動検証手順と worktree 初回実行時の未生成エラー案内が不足している
- 作業: Docker ビルド＋COOP/COEP ヘルスチェック手順を整備し `src/runtime/built/` 未生成時の復旧コマンド案内を追加する
- 完了条件: Docker ヘルスチェック手順と worktree エラー案内テストが通過すること

##### T3144.2.3 [高][公開] `T2998` ライブサイト本番最終実測認定（合成監視・3 OS × 5 ブラウザ COI・Lighthouse・Core Web Vitals） — 状態: **未着手**
- 背景: 本番 GitHub Pages の COI ヘッダ・オフライン動作・Lighthouse / Core Web Vitals の最終認定記録が必要である
- 作業: ライブ本番サイトに対して合成監視・クロスブラウザ COI・Lighthouse 実測を実施し結果を `docs/notes/milestones/` へ記録する
- 完了条件: 全実測項目が合格基準を満たし認定レポートが保存されていること

### T3154 [最優先][CI][運用] 履歴分析由来の CI 再発防止（事前一括ゲート強化・境界台帳自動同期・高頻度変更点の回帰保護） — 状態: **未着手**
- 背景: 累計 6,518 コミット・3,126 タスクの履歴圧縮分析（[history-compression-t3154.md](docs/notes/milestones/history-compression-t3154.md)）から、直近 CI 失敗の主因が境界台帳未登録・コミット接頭辞漏れ・サイレント例外の事前検出漏れと、高頻度変更ファイル群の同期ドリフトにあると判明した。

#### T3154.1 [最優先][CI] `scripts/preflight_check.py` への高速一括事前ゲート統合 — 状態: **未着手**
##### T3154.1.1 [最優先][CI] `preflight_check.py` へ `test_python_ts_boundary.py`・`test_python_ts_boundary_audit_t2697.py`・`task-ledger-check.ts`・`silent-check.ts` を組み込み、push 前の単一コマンドで検出可能にする — 状態: **未着手**
##### T3154.1.2 [高][テスト] `preflight_check.py` の異常系（未登録 TS・規約違反コミット件名・サイレント catch）を検証する単体テストを追加する — 状態: **未着手**

#### T3154.2 [高][自動化] `docs/notes/python-ts-boundary.md` 行数・サマリ自動同期スクリプト整備 — 状態: **未着手**
##### T3154.2.1 [高][スクリプト] `scripts/sync_python_ts_boundary.py`（`--write` / `--check`）を実装し、全 TS/TSX の行数と層別サマリ・合計行の機械同期を可能にする — 状態: **未着手**
##### T3154.2.2 [中][ドキュメント] `docs/notes/README.md` 等の説明文に含まれるファミリー数・モデル数などの鮮度ズレを `docs-check.ts` で検知できるよう拡張する — 状態: **未着手**

### T3155 [最優先][Python][サイズ] Python アーカイブ予算逼迫解消（`ui.zip` 96%・`engine.zip`/`core.zip` 95% の圧縮と再分割） — 状態: **未着手**
- 背景: `scripts/python_archive.py --audit` 実測で `ui.zip`（69,147 / 72,000 B・残 2.85 KB）・`engine.zip`（570,463 / 600,000 B）・`core.zip`（475,067 / 500,000 B）・`converter.zip`（399,053 / 430,000 B）がいずれも 92〜96% に達しており、後続の Layer 2 Python 移行を進めるための容量余力確保が最優先課題となっている。

#### T3155.1 [最優先][ビルド] `scripts/python_archive.py` へのビルド時 AST docstring 除去オプション導入 — 状態: **未着手**
##### T3155.1.1 [最優先][ビルド] ZIP 生成時に AST ベースで docstring（現在 7.1〜10.8% 占有）を安全除去する処理を追加し、全アーカイブのバイト削減量と `pytest` 機能非劣化を検証する — 状態: **未着手**
##### T3155.1.2 [高][テスト] docstring 除去後の全 ZIP で `pyodide` / Python インポート・ヘルプ出力・CLI/MCP 契約が壊れないことを回帰テストで保証する — 状態: **未着手**

#### T3155.2 [高][構成] `ui.zip`・`core.zip` のモジュール再分割とオンデマンド読み込み最適化 — 状態: **未着手**
##### T3155.2.1 [高][構成] `ui.zip` と `core.zip` の高サイズモジュール上位群を棚卸しし、初期起動不要な解析・エクスポート系をオンデマンドチャンクへ分離する — 状態: **未着手**
##### T3155.2.2 [中][予算] 圧縮・再分割後の実測値に基づき `python_archive.py` の予算閾値と余裕率（15% 以上）を契約テストへ固定する — 状態: **未着手**

### T3156 [高][Python][UI] 残存 Layer 2 大型 UI パネル制御ロジックの Python（`ui.zip`）正本化 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` 上に残る Layer 2 TS（109 ファイル / 34,092 行）のうち、上位を占める非同期 UI パネル群（`json-schema-ui.ts` 1,332 行・`rag-panel.ts` 983 行・`history.ts` 869 行・`support-report.ts` 769 行）は DOM 接着以外を Python 正本へ寄せられる高 ROI 領域である（`T3155` 完了後に着手）。

#### T3156.1 [高][Python] `src/page/json-schema-ui.ts`・`support-report.ts` の純粋ロジック Python 移行 — 状態: **未着手**
##### T3156.1.1 [高][Python] `json-schema-ui.ts`（1,332 行）のスキーマ検証・テンプレート整形・エラー整形を `src/python/engine/` へ移行し、TS 側は DOM バインディングのみへ縮退する — 状態: **未着手**
##### T3156.1.2 [高][Python] `support-report.ts`（769 行）の診断サマリ集計・匿名化・レポート整形を Python へ移行し、既存契約テスト全通過を確認する — 状態: **未着手**

#### T3156.2 [高][Python] `src/page/rag-panel.ts`・`history.ts` の状態遷移・検索整形 Python 移行 — 状態: **未着手**
##### T3156.2.1 [高][Python] `rag-panel.ts`（983 行）の文書チャンク計画・検索結果ランキング整形を Python 正本へ集約する — 状態: **未着手**
##### T3156.2.2 [中][Python] `history.ts`（869 行）の会話エクスポート・フィルタ・検索インデックス整形を Python へ集約し、フロントバンドル削減と境界台帳更新を完了する — 状態: **未着手**

### T3157 [高][Python][整理] `src/benchmark/tables/*`（22 ファイル 2,207 行）の静的 JSON 統一と `vitest.config.ts` 整理対象ゼロ化 — 状態: **未着手**
- 背景: 境界台帳に残る `Layer 1+2`（22 ファイル / 2,207 行）と唯一の `整理対象 (T977.2)`（`vitest.config.ts` 56 行）を完了し、ベンチマーク定義の Python 単一正本化と整理対象 0 件を達成する。

#### T3157.1 [高][Python] `src/benchmark/tables/*` 22 ファイルのビルド時 Python 静的 JSON 生成化 — 状態: **未着手**
##### T3157.1.1 [高][Python] `gpu.ts`・`gpusection.ts`・`cpu.ts`・`layersteps.ts`・`rounds.ts` 等の表定義を Python スクリプト生成の静的 JSON + `benchmark.zip` 集計へ置換する — 状態: **未着手**
##### T3157.1.2 [中][テスト] `/benchmark/` 描画・表契約テスト・`codegen:check` の全通過と境界台帳更新を確認する — 状態: **未着手**

#### T3157.2 [中][整理] 境界台帳の `整理対象 (T977.2)`（`vitest.config.ts`）棚卸しとゼロ化 — 状態: **未着手**
##### T3157.2.1 [中][整理] `vitest.config.ts`（56 行）のプロジェクト構成・除外設定を現行テスト構成に合わせて整理し、境界台帳の分類を確定して `整理対象` を 0 件化する — 状態: **未着手**

### T3158 [中][WebGPU][性能] 次世代 WebGPU 最適化（Q4 KV キャッシュ・Dynamic Offsets / Indirect Dispatch・`timestamp-query`） — 状態: **未着手**
- 背景: `T2999` ロードマップと `T3139` の成果を踏まえ、`wont-do.md` の見送り項目を避けつつ長文脈 VRAM 削減・MoE ディスパッチ効率化・マイクロ秒計測の 3 軸を段階導入する。

#### T3158.1 [中][WebGPU] Q4 KV キャッシュの実装と精度・VRAM 検証 — 状態: **未着手**
##### T3158.1.1 [中][WebGPU] `src/python/engine/kv_q4.py` と WGSL シェーダを実装し、Q8_0 比約半減の VRAM 使用量と perplexity / max-abs-diff 許容範囲を検証する — 状態: **未着手**

#### T3158.2 [中][WebGPU] Dynamic Buffer Offsets・MoE `dispatchWorkgroupsIndirect` 導入 — 状態: **未着手**
##### T3158.2.1 [中][WebGPU] `gpu_tape.py`・`tokenrun.ts`・`moe.ts` へ動的オフセット表と活性エキスパート限定 Indirect Dispatch を組み込み、非対応環境フォールバック契約を検証する — 状態: **未着手**

#### T3158.3 [低][ベンチマーク] `timestamp-query` ネイティブ GPU 計測統合 — 状態: **未着手**
##### T3158.3.1 [低][ベンチマーク] `src/runtime/gpu/timing.ts` と `/benchmark/` で `timestamp-query` 対応環境でのレイヤー別マイクロ秒計測と非対応環境フォールバックを統合する — 状態: **未着手**

### T3159 [中][推論][省メモリ] 大型疎 MoE OPFS 先読み・ハイブリッド SSM 統一・自己投機マルチトークン基盤 — 状態: **未着手**
- 背景: 30B〜100B 級疎 MoE とハイブリッド線形アテンション（Mamba-2 / RWKV-7 / LFM3）のブラウザ実用性を高めるため、`memory.ts`（942 行）・`opfs.ts`（906 行）の計画ロジック Python 化と状態層共通化・自己投機基盤を整備する。

#### T3159.1 [中][省メモリ] `memory.ts` / `opfs.ts` 計画ロジック Python 化と MoE OPFS 先読み — 状態: **未着手**
##### T3159.1.1 [中][省メモリ] `src/runtime/forward/memory.ts`・`src/runtime/kept/opfs.ts` のキャッシュ容量・ロード順序計画を Python へ集約し、MoE 活性エキスパート先読み（prefetch）のシミュレーション検証を追加する — 状態: **未着手**

#### T3159.2 [中][推論] ハイブリッド SSM / 線形アテンション状態更新の共通抽象化 — 状態: **未着手**
##### T3159.2.1 [中][推論] Mamba-2・RWKV-7・LFM3 の O(1) 再帰状態更新インタフェースを `stateful.ts` と Python エンジン側で共通化し、長文脈パリティテストを拡充する — 状態: **未着手**

#### T3159.3 [低][実験] 自己投機（マルチトークンヘッド）単体評価基盤 — 状態: **未着手**
##### T3159.3.1 [低][実験] `src/python/engine/speculative.py`・`joint_head.py` を用いた別ドラフト不要のマルチトークン予測ベンチマークと受理率・帯域効率評価を追加する — 状態: **未着手**
