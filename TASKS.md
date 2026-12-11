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
- [ ] T942 [高][実機][検証] ターゲット全実機マトリクス検証（Android Xiaomi 13T Pro・Windows NVIDIA・Firefox/Edge・macOS Safari・ARM Chromebook） — 未着手
  - [ ] T942.1 [高][実機] Android（Xiaomi 13T Pro / Chrome）最優先ターゲットの最新実測と `deviceMemory=8` 境界検証 — 未着手
    - [ ] T942.1.1 [高][実機] `?run=standard`・`?run=quick` を Xiaomi 13T Pro Chrome で実行し USB `chrome://inspect` ログと計測 JSON を採取 — 未着手
    - [ ] T942.1.2 [高][実機] 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の実機メモリ挙動を確認 — 未着手
    - [ ] T942.1.3 [高][記録] 実測結果を `docs/notes/benchmarks/` へアーカイブし `docs/notes/owner-devices.md` を更新 — 未着手
  - [ ] T942.2 [中][実機] デスクトップ環境（Windows NVIDIA Chrome・Firefox・Edge）の大型モデル＆クロスブラウザ検証 — 未着手
    - [ ] T942.2.1 [中][実機] Windows NVIDIA Chrome で 7B〜27B 動作・Direct3D f32→f16 0 方向丸め検算・`timestamp-query` 65.5 µs 計測を確認 — 未着手
    - [ ] T942.2.2 [中][実機] Windows Firefox / Edge で 64-bit WASM・`Atomics.wait` 同期・OPFS 独立保存の回帰を検証 — 未着手
    - [ ] T942.2.3 [中][記録] デスクトップ 3 ブラウザの計測 JSON と互換差を `docs/notes/benchmarks/` へ保存 — 未着手
  - [ ] T942.3 [中][実機] macOS Safari（64-bit WASM）・ARM Chromebook（`deviceMemory=4`）の実機検証 — 未着手
    - [ ] T942.3.1 [中][実機] macOS Safari で 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM・WebGPU 挙動を確認 — 未着手
    - [ ] T942.3.2 [中][実機] ARM Chromebook（`deviceMemory=4`）で int6 自動選択・GPU 単独配置を検証 — 未着手
    - [ ] T942.3.3 [中][記録] macOS Safari・ARM Chromebook 実測 JSON を `docs/notes/benchmarks/` へアーカイブ — 未着手
- [ ] T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 進行中
  - [ ] T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 完了
    - [ ] T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T972.2` 連携）で整理 — 完了
    - [ ] T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 完了
    - [ ] T951.1.3 [低][WebGPU] 個別シェーダのバインドグループ番号整合と `layout: "auto"` 残存箇所の棚卸しを完了 — 完了
  - [ ] T951.2 [低][WebGPU] `createComputePipelineAsync` 並列コンパイルと初期化時間計測 — 完了
    - [ ] T951.2.1 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキュー（同時実行数上限付き）を実装 — 完了
    - [ ] T951.2.2 [低][WebGPU] コンパイル失敗時の部分エラー報告と CPU フォールバック整合を実装 — 完了
    - [ ] T951.2.3 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 完了
  - [ ] T951.3 [低][CI][実機] パイプライン共有の数値一致とコールドスタート短縮実測 — 進行中
    - [ ] T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 未着手
    - [ ] T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 完了
    - [ ] T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 未着手
- [ ] T979 [最優先][UI][Android] Android Chrome（Xiaomi 13T Pro）での `T978` モバイル UI・`MutationObserver` 修正後の実機動作・メモリ・フレームレート検証 — 未着手
- [ ] T980 [最優先][UI][テスト] モバイル UI の `MutationObserver` 発火回数上限・無限再入防止を Playwright ブラウザ E2E で自動検証するゲート追加 — 未着手
- [ ] T981 [高][UI][モバイル] `#attach-sheet` ポップオーバーの画面端クランプ・Android Chrome ソフトキーボード開閉時の再配置ロジック強化 — 未着手
- [ ] T982 [高][UI][モバイル] Popover API 未対応ブラウザ向け `#attach-sheet` フォールバック表示・Escape キー閉鎖・外側タップ閉鎖の保証 — 未着手
- [ ] T983 [高][UI][モバイル] Android Chrome の `interactive-widget=resizes-content` メタ指定と `visualViewport` 同期の競合検証・最適化 — 未着手
- [ ] T984 [高][UI][モバイル] iOS Safari・Android Chrome での日本語 IME 変換中（`isComposing` / `keyCode === 229`）Enter 誤送信防止の完全テスト化 — 未着手
- [ ] T985 [高][UI][モバイル] 狭小画面（320px〜375px）横向き（ランドスケープ `667×375`）表示時のヘッダー・フッター圧縮レイアウト最適化 — 未着手
- [ ] T986 [高][UI][モバイル] モバイル版 `#settings` シートおよび `#history-drawer` の背面スクロールロック（`overscroll-behavior: contain`）とスワイプ閉じ対応 — 未着手
- [ ] T987 [中][UI][CSS] 976 行に肥大化した `src/styles/chat.css` をベース・ヘッダー・チャット本文・コンポーザー・モバイル・ドロワー単位へモジュール分割 — 未着手
- [ ] T988 [中][UI][モバイル] Android Chrome での `input[type=file]` 起動後に `#attach-sheet` フォーカス復帰がソフトキーボードを誤起動しないよう制御 — 未着手
- [ ] T989 [中][UI][モバイル] 狭小幅で 1 行省略表示された `#status` をタップした際の `#load-stats` 詳細ポップオーバーのアクセシブル展開と外側タップ閉鎖 — 未着手
- [ ] T990 [中][UI][モバイル] モバイルでの長文コードブロック横スクロールとコピー操作ボタンの常時視認性（`position: sticky`）確保 — 未着手
- [ ] T991 [中][UI][モバイル] モバイルでの KaTeX ディスプレイ数式（`.katex-display`）の横溢れ防止とスムーズ横スクロール対応 — 未着手
- [ ] T992 [中][UI][モバイル] モバイルでの Markdown テーブルのレスポンシブ横スクロールラッパー自動付与とセル折り返し調整 — 未着手
- [ ] T993 [中][UI][モバイル] ストリーミング生成中の自動追従スクロール（auto-scroll）とユーザー手動上スクロール時の追従一時停止・最下部ジャンプボタン追加 — 未着手
- [ ] T994 [中][UI][モバイル] 生成中の「停止」ボタンと送信ボタンの誤タップ防止・触覚フィードバック代替（押下アニメーション・明確な状態色切替） — 未着手
- [ ] T995 [中][UI][モバイル] モバイル添付チップ行（`#rag-bar` / `#audio-attach-bar` / `#vision`）の横並びスクロール・個別削除ボタンの 36px タップ領域保証 — 未着手
- [ ] T996 [中][UI][モバイル] `#branch-bar` の狭小画面コンパクト表示時のタッチ操作性確認とスワイプ/タップでのブランチ切替 UX 改善 — 未着手
- [ ] T997 [中][UI][モバイル] モバイルでのモデルピッカー（`ModelPicker.tsx`）のフィルタチップ横スクロール化と 1 画面表示件数の最適化 — 未着手
- [ ] T998 [中][UI][モバイル] モバイル端末の画面回転（縦↔横）時の `#chat` スクロール位置保持と `--app-height` 再計算のデバウンス安定化 — 未着手
- [ ] T999 [中][UI][モバイル] ノッチ・Dynamic Island・ホームインジケータ端末での `env(safe-area-inset-left/right)` 横向き対応 — 未着手
- [ ] T1000 [中][UI][モバイル] モバイルでのテキスト選択・コピー時の長押しメニューとカスタムタッチハンドラの競合解消 — 未着手
- [ ] T1001 [中][UI][モバイル] ダークモード・ライトモード自動追従（`prefers-color-scheme`）と手動テーマ切替時の `meta[name=theme-color]` 動的更新 — 未着手
- [ ] T1002 [中][UI][モバイル] モバイルでのローカルフォルダ読み込み不可環境（`showDirectoryPicker` 非対応）時の UI 非表示・代替案内メッセージ整備 — 未着手
- [ ] T1003 [中][UI][モバイル] モバイル回線（`navigator.connection.saveData` / `effectiveType`）検知時の大容量モデルダウンロード前警告ダイアログ追加 — 未着手
- [ ] T1004 [中][UI][モバイル] モバイルでのバックグラウンドタブ復帰時（`visibilitychange`）の WebGPU デバイス・Worker 生存確認と自動復帰 UI — 未着手
- [ ] T1005 [低][UI][モバイル] モバイルでの音声入力（`#voice-mic`）録音中インジケータのパルス表示と無音自動停止カウントダウン表示 — 未着手
- [ ] T1006 [低][UI][モバイル] 狭小画面でのトースト通知（エラー・保存完了・オフライン切替）のコンポーザー上端基準配置と自動消去 — 未着手
- [ ] T1007 [低][UI][テスト] Playwright `mobile-overflow.ts` に Android Chrome 相当ビューポート（`360×800`, `412×915`, `390×844`）の自動回帰ケース追加 — 未着手
- [ ] T1008 [低][UI][モバイル] 狭小画面での「比較モード（`src/page/compare.ts`）」縦積みタブ切替レイアウト対応 — 未着手
- [ ] T1009 [低][UI][モバイル] モバイルでの `/benchmark/` ページ結果テーブル横スクロールと KPI カード縦積みレイアウト整備 — 未着手
- [ ] T1010 [低][UI][モバイル] モバイルでの `/decide/` ページ判定カード・フォームの狭小画面レイアウトとタップ領域最適化 — 未着手
- [ ] T1011 [最優先][性能][バンドル] `main.js` gzip サイズを 65.24 kB から予算上限 45 kB 以下へ削減し `tests/checks/bundle-budget-check.ts` を復活させる — 未着手
- [ ] T1012 [最優先][性能][CI] `tests/checks/bundle-budget-check.ts` を `tests/suite/light.sh` の必須ゲートへ復帰させバンドル肥大化の再発を防止 — 未着手
- [ ] T1013 [高][性能][バンドル] 372 kB（gzip 75 kB）に膨らんだ `i18n` バンドルをロケール別動的 import（`ja.json` / `en.json` 等）へ分割 — 未着手
- [ ] T1014 [高][性能][バンドル] 初期表示に不要な `checkpoint-transfer.ts`（581 行）・`opfs-repair.ts`・`compare.ts`・`lora.ts` をボタン押下時の動的 `import()` へ移行 — 未着手
- [ ] T1015 [高][性能][バンドル] `src/page/image.ts`（666 行）・`asr-panel.ts`・`audio.ts`・`rag-panel.ts`・`code-interpreter.ts` のオンデマンド遅延ロード化 — 未着手
- [ ] T1016 [高][性能][バンドル] `src/page/diagnostics.ts`・`embed-bridge.ts`・`openai-client.ts` を機能利用時のみ遅延読み込みするよう分離 — 未着手
- [ ] T1017 [高][性能][バンドル] `ModelPicker.tsx` および `src/models/picker-meta.ts`（565 行）をモデル選択モーダル初回オープン時に遅延ロード — 未着手
- [ ] T1018 [高][性能][バンドル] `HistoryDrawer.tsx` および `src/page/history.ts` の履歴パネル初回オープン時遅延ロード化 — 未着手
- [ ] T1019 [高][性能][バンドル] `dist/index.html`（120 kB / gzip 18.77 kB）のインライン静的カタログ・プリレンダ要素の肥大化要因を分析しスリム化 — 未着手
- [ ] T1020 [中][性能][バンドル] KaTeX フォント群（`.ttf` / `.woff` / `.woff2` 計 60 ファイル超）の不要な `.ttf`・旧 `.woff` 配信除外（`.woff2` のみバンドル） — 未着手
- [ ] T1021 [中][性能][バンドル] Shiki 言語グラマーチャンク（`shiki-typescript` 181 kB 等）のコードブロック出現言語のみ遅延ロード確認とチャンク粒度最適化 — 未着手
- [ ] T1022 [中][性能][バンドル] `src/styles/chat.css` と `src/styles/picker/*.css` の初期必須 CSS とモーダル用遅延 CSS の分離 — 未着手
- [ ] T1023 [中][性能][Python] `engine.zip`（325 kB）および `converter.zip`（188 kB）の圧縮率・不要 docstring/テストコード混入チェックとサイズ予算ゲート追加 — 未着手
- [ ] T1024 [中][性能][バンドル] `dist/_astro/core.*.js`（112 kB）の内訳を Rollup/Vite visualizer で解析し、初期チャンクとワーカーチャンクの共通依存を最適化 — 未着手
- [ ] T1025 [中][性能][バンドル] `dist/_astro/gpu.*.js`（408 kB）と `shaders.*.js`（286 kB）のモデル族別・機能別遅延分割（Vision/MoE/MLA/RWKV シェーダ分離） — 未着手
- [ ] T1026 [中][性能][バンドル] Vite 8 ビルド出力の `modulepreload` リンク監査を `dist-check.ts` に強化し、遅延チャンクの誤プリロードを即座に検出 — 未着手
- [ ] T1027 [中][性能][起動] Pyodide ランタイム初回ロードの `preconnect` / `dns-prefetch` ヒント最適化と起動フェーズ別タイミング計測（TTFB/WASM/Pyodide/Model） — 未着手
- [ ] T1028 [中][性能][起動] モデル一覧メタデータ `catalog/generated/index.json` のキャッシュヘッダ・ETag 活用と初回レンダリング非ブロッキング化 — 未着手
- [ ] T1029 [中][性能][起動] Web Worker 起動と Pyodide 初期化の並列プリウォーム（アイドル時先読みオプション）のメモリ影響検証 — 未着手
- [ ] T1030 [中][性能][バンドル] ビルド成果物 `dist/` のチャンク別 raw/gzip サイズ推移を JSON 記録し PR/CI サマリに差分表示する仕組み追加 — 未着手
- [ ] T1031 [低][性能][バンドル] 未使用 CSS セレクタ・重複カスタムプロパティ（`src/styles/tokens.css` vs 各 CSS）の棚卸しと削減 — 未着手
- [ ] T1032 [低][性能][バンドル] SVG アイコンのインライン重複定義を共通シンボルまたは最小パスへ統一し HTML/JS サイズ削減 — 未着手
- [ ] T1033 [低][性能][バンドル] `dist/_astro/forward.*.js`（268 kB）内のデバッグ/ベンチマーク専用ヘルパを本番チャット経路から分離 — 未着手
- [ ] T1034 [低][性能][バンドル] `marked` + `DOMPurify` の初回メッセージ送信時遅延ロード化（初期ウェルカム画面は静的 HTML のみ） — 未着手
- [ ] T1035 [低][性能][バンドル] `vite.embed.config.ts` ビルド成果物のサイズ予算とツリーシェイキング検証テスト追加 — 未着手
- [ ] T1036 [低][性能][起動] 初回モデル選択時のチェックポイント分割パーツ（8 MiB チャンク）並列ダウンロード同時接続数のネットワーク別チューニング — 未着手
- [ ] T1037 [低][性能][起動] モデルチャンクのストリーミング復号・変換パイプラインによるピークメモリ削減と初回ロード時間短縮 — 未着手
- [ ] T1038 [低][性能][バンドル] `dist-check.ts` に総デプロイ容量（`public/models` 除くアセット合計）の上限チェックを追加 — 未着手
- [ ] T1039 [低][性能][起動] Lighthouse / Web Vitals（LCP・INP・CLS）計測スクリプトをローカルおよび CI プレビュー環境で実行可能にする — 未着手
- [ ] T1040 [低][性能][バンドル] `src/models/licenses.ts`（59 コミットの高頻度変更ファイル）を静的 JSON 化し初期バンドルから分離 — 未着手
- [ ] T1041 [低][性能][バンドル] 翻訳モデル関連 JS グルー（`src/page/translation*`）を翻訳 UI 選択時のみ動的 import するよう分離 — 未着手
- [ ] T1042 [低][性能][起動] `font-display: swap` とシステムフォントフォールバック調整による初回テキスト描画遅延の解消 — 未着手
- [ ] T1043 [低][性能][バンドル] WASM カーネルのバリアント選択（`plain` / `shared` / `relaxed` / `64`）で不要バリアントがプリフェッチされないことをネットワークテストで検証 — 未着手
- [ ] T1044 [低][性能][起動] Service Worker なしのブラウザ HTTP キャッシュ戦略（ファイル名ハッシュ付き `_astro/*` の長期キャッシュ活用）をドキュメント化・検証 — 未着手
- [ ] T1045 [低][性能][バンドル] Python 側生成物 `src/runtime/built/facts/*.ts` の重複データ構造を圧縮し JS バンドル寄与を削減 — 未着手
- [ ] T1046 [最優先][WebGPU][WGSL] `src/runtime/gpu/vision.ts` と `src/runtime/benchmark/gpu/` に残存する 8 箇所の `layout: "auto"` を明示的 `GPUPipelineLayout` 共有へ統一 — 未着手
- [ ] T1047 [最優先][WebGPU][WGSL] `scripts/validate_wgsl.ts` に WGSL 言語拡張 `requires` 構文（`subgroup_id`, `packed_4x8_integer_dot_product` 等）の静的バリデーションを追加 — 未着手
- [ ] T1048 [最優先][WebGPU][CI] `tests/contracts/validate-wgsl-check.ts` に `ptr<storage, ...>` 関数引数禁止（`kv_q8_0_attn.wgsl` 回帰）の静的ルールとテストを追加 — 未着手
- [ ] T1049 [高][WebGPU][WGSL] `src/runtime/shaders/superblocks.ts`（578 行）のインライン WGSL 文字列を `src/runtime/shaders/wgsl/` モジュールへ抽出整理 — 未着手
- [ ] T1050 [高][WebGPU][WGSL] `src/runtime/shaders/steps.ts`（557 行）の共通演算シェーダを `.wgsl` プリミティブ合成へ移行し重複コード削減 — 未着手
- [ ] T1051 [高][WebGPU][WGSL] `src/runtime/shaders/sample.ts`（551 行）の GPU サンプリングシェーダ群を `.wgsl` モジュール化および数値境界テスト強化 — 未着手
- [ ] T1052 [高][WebGPU][安定性] Android Chrome（Arm Mali / Adreno）での `GPUDevice.lost` 発生時における推論途中からの CPU 自動フォールバックと UI 状態復旧 — 未着手
- [ ] T1053 [高][WebGPU][安定性] `device.pushErrorScope("validation")` / `"out-of-memory"` のパイプライン生成・初回ディスパッチ時の網羅的捕捉と診断メッセージ化 — 未着手
- [ ] T1054 [高][WebGPU][精度] Direct3D / Metal / Vulkan 各バックエンドでの `f16` オーバーフロー（> 65504）対策クランプの全アテンション・RMSNorm シェーダ横断監査 — 未着手
- [ ] T1055 [高][WebGPU][性能] WebGPU バッファプール（`src/runtime/gpu/`）の再利用ヒット率計測と一時ステージングバッファ確保回数の削減 — 未着手
- [ ] T1056 [高][WebGPU][性能] `src/runtime/gpu/block.ts`（683 行）の責務分割（ブロック重みアップロード・ディスパッチ・フォーム選択の分離） — 未着手
- [ ] T1057 [高][WebGPU][性能] `src/runtime/gpu/vision.ts`（680 行）の ViT パッチ埋め込み・アテンション・プロジェクタ実行のモジュール分割とメモリ解放徹底 — 未着手
- [ ] T1058 [高][WebGPU][テスト] Dawn CI（`.github/workflows/gpu-prompt.yml`）での全 21 `.wgsl` モジュール実コンパイル・スモークディスパッチ検証追加 — 未着手
- [ ] T1059 [高][WebGPU][WGSL] `kv_q8_0_attn.wgsl` のオンライン Softmax 数値精度を FP32 リファレンスと全ヘッドサイズ（64/128/256）で比較する Dawn テスト追加 — 未着手
- [ ] T1060 [中][WebGPU][WGSL] `mla_attn.wgsl`（DeepSeek MLA）のサブグループ最適化版と非サブグループ版の数値一致・帯域効率比較検証 — 未着手
- [ ] T1061 [中][WebGPU][WGSL] `llama4_attn.wgsl`（iRoPE / Chunked Attention）の長文コンテキスト（4K〜16K）での境界インデックス安全性検証 — 未着手
- [ ] T1062 [中][WebGPU][WGSL] `sparse_attn.wgsl` のスパースマスク生成とワークグループ境界条件（ヘッド数・シーケンス長非倍数）のエッジケース検証 — 未着手
- [ ] T1063 [中][WebGPU][WGSL] `moe.wgsl` / `ergo_moe.wgsl` のエキスパートルーティング Top-K 同点時（タイブレーク）の CPU/GPU 決定論的一致保証 — 未着手
- [ ] T1064 [中][WebGPU][WGSL] `mxfp4.wgsl` / `mxfp4_matmul.wgsl` の E2M1 ブロック復号テーブル定数とサブノーマル値の CPU/GPU 誤差監査 — 未着手
- [ ] T1065 [中][WebGPU][WGSL] `gated_residual.wgsl` / `ergo_residual.wgsl` のインプレース残差加算におけるバリア同期と数値安定性テスト追加 — 未着手
- [ ] T1066 [中][WebGPU][WGSL] `vit_patch_embed.wgsl` / `vit_attn.wgsl` の任意解像度画像（非正方形・パッチ端数）パディング処理の境界検証 — 未着手
- [ ] T1067 [中][WebGPU][性能] WebGPU `maxStorageBufferBindingSize` / `maxBufferSize` 上限超過モデルでの自動シャード分割アップロードのテスト拡充 — 未着手
- [ ] T1068 [中][WebGPU][性能] `createBindGroup` キャッシュのキー設計見直しと推論ループ内での不要なバインドグループ再生成のゼロ化 — 未着手
- [ ] T1069 [中][WebGPU][性能] WebGPU `timestamp-query` 非対応端末向けの `onSubmittedWorkDone` ベース粗粒度プロファイラの精度改善 — 未着手
- [ ] T1070 [中][WebGPU][性能] WebGPU デバイスキー（`src/runtime/shaders/key.ts`）のキャッシュ衝突・機能フラグ組合せ（f16/shuffles/subgroups/packed）全 16 通りの網羅検証強化 — 未着手
- [ ] T1071 [中][WebGPU][保守] `src/runtime/gpu/device.ts`（51 コミット）の初期化・能力判定・エラー処理ロジックを純粋関数と WebGPU 呼び出しへ分離 — 未着手
- [ ] T1072 [中][WebGPU][保守] `src/runtime/gpu/tokens.ts`（54 コミット）および `tokenforms.ts`（50 コミット）のフォーム選択テーブルを Python 事実表と完全同期 — 未着手
- [ ] T1073 [中][WebGPU][保守] `src/runtime/gpu/weights.ts`（51 コミット）の量子化形式別アップロード処理をテーブル駆動化し分岐の肥大化を抑制 — 未着手
- [ ] T1074 [中][WebGPU][WGSL] WGSL シェーダのワークグループサイズ（`@workgroup_size`）が端末の `maxComputeWorkgroupSizeX` / `maxComputeInvocationsPerWorkgroup` を超えないことの事前検証強化 — 未着手
- [ ] T1075 [中][WebGPU][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` と `subgroup_fallback.wgsl` の API 対称性と数値一致テスト追加 — 未着手
- [ ] T1076 [低][WebGPU][WGSL] `scripts/build_wgsl.ts`（TS 重複版）を廃止し `scripts/build_wgsl.py`（Python 正本）へ一本化 — 未着手
- [ ] T1077 [低][WebGPU][WGSL] WGSL シェーダ内のワークグループ共有メモリ使用量（bytes）を静的算出し端末上限（16 KiB / 32 KiB）超過を CI で検出するチェッカ追加 — 未着手
- [ ] T1078 [低][WebGPU][安定性] WebGPU `adapter.info`（vendor / architecture / driver）取得失敗時の安全なフォールバックと匿名診断レポート整形 — 未着手
- [ ] T1079 [低][WebGPU][安定性] 複数モデル連続切替時の旧 `GPUBuffer` / `GPUComputePipeline` 参照解放と VRAM リーク回帰テスト追加 — 未着手
- [ ] T1080 [低][WebGPU][性能] WebGPU パイプライン並列コンパイル（`T951.2`）の同時実行数上限を端末 CPU コア数・メモリに応じて自動調整 — 未着手
- [ ] T1081 [低][WebGPU][精度] `rmsNorm` / `layerNorm` の epsilon 値（1e-5 / 1e-6）と f16 入力時の FP32 累算維持を全シェーダで自動検査 — 未着手
- [ ] T1082 [低][WebGPU][精度] RoPE 周波数計算（`rope.wgsl`）の大型 `pos`（32K〜128K）における `f32` 三角関数位相精度低下の評価と対策検討 — 未着手
- [ ] T1083 [低][WebGPU][テスト] SwiftShader / llvmpipe 等のソフトウェア WebGPU アダプタ検出時の自動 CPU 優先切替テスト強化 — 未着手
- [ ] T1084 [低][WebGPU][WGSL] `naga-cli` バージョン更新時に新規警告・エラーが発生した際の CI 診断出力を簡潔な表形式サマリへ整形 — 未着手
- [ ] T1085 [低][WebGPU][ドキュメント] `docs/webgpu.md`（40 コミット）の現行パイプライン共有・WGSL モジュール構成・`naga` 検証手順への最新化 — 未着手
- [ ] T1086 [高][WASM][性能] `kernels/build.py --check-budget` の 21 バイナリ総サイズ（現在 881 KB / 上限 1,146 KB）の個別カーネル予算表を導入し回帰監視強化 — 未着手
- [ ] T1087 [高][WASM][安定性] WASM64（memory64）パスでの 4 GiB 境界（`0x1_0000_0000` 跨ぎ）ポインタ演算・オーバーフロー回帰テスト拡充 — 未着手
- [ ] T1088 [高][WASM][精度] SIMD 標準版（`plain`）と Relaxed SIMD 版（`relaxed`）の全量子化ドット積カーネル（int8/int6/Q4_K/Q6_K/ternary/MXFP4）誤差上限テスト統一 — 未着手
- [ ] T1089 [高][WASM][安定性] `SharedArrayBuffer` 並列ワーカー（`shared` / `shared64`）での `Atomics.wait` / `Atomics.notify` タイムアウト・デッドロック復旧テスト強化 — 未着手
- [ ] T1090 [高][WASM][性能] `kernels/kernel.ts`（56 コミット）の公開エクスポート一覧と `src/runtime/forward/` 側呼び出し署名の自動一致検査をビルド時ゲート化 — 未着手
- [ ] T1091 [高][WASM][精度] アテンション・Softmax カーネル（`kernels/kernel/attention.ts`）の極端ロジット（±1e4, `-Infinity`, 全マスク）入力時の NaN 防止テスト拡充 — 未着手
- [ ] T1092 [高][WASM][精度] `kernels/kernel/stateful.ts`（RWKV-7 WKV / Gated DeltaNet / Conv1d）の長時間シーケンス（2048 ステップ）における状態発散・ドリフト検証 — 未着手
- [ ] T1093 [中][WASM][性能] `kernels/blocks/mxfp4.ts` の Relaxed SIMD 最適化パス追加と既存スカラー/基本 SIMD 版との速度・精度比較 — 未着手
- [ ] T1094 [中][WASM][性能] `kernels/ternary.ts`（BitNet / Ternary-Bonsai）の 2-bit パック復号と `i8x16.swizzle` 最適化のベンチマーク検証 — 未着手
- [ ] T1095 [中][WASM][性能] `kernels/binary.ts`（Bonsai 1-bit）のビットポップカウント / XNOR-popcnt 相当ループアンロール最適化 — 未着手
- [ ] T1096 [中][WASM][性能] `kernels/six.ts` / `kernels/relaxed/six.ts`（int6）のアンパック演算命令数削減とキャッシュライン整合性確認 — 未着手
- [ ] T1097 [中][WASM][性能] `kernels/kernel/activations.ts` の SiLU / GELU (erf & tanh 近似) / ReLU² の SIMD 多項式近似精度と速度のバランス再点検 — 未着手
- [ ] T1098 [中][WASM][性能] `kernels/kernel/quantize.ts` の動的活性値量子化（f32 → int8 / Q8_0）の SIMD 最大絶対値探索高速化 — 未着手
- [ ] T1099 [中][WASM][性能] `kernels/kernel/halves.ts` の f16↔f32 変換におけるサブノーマル・NaN・Inf 変換の IEEE 754 準拠テスト拡充 — 未着手
- [ ] T1100 [中][WASM][性能] `kernels/kernel/sample.ts` の CPU サンプリング（top-k / top-p / min-p / mirostat）と Python `sampler.py` の同一シード完全一致テスト — 未着手
- [ ] T1101 [中][WASM][ビルド] `kernels/build.py` の `wasm-opt` 最適化フラグ（`-O3` vs `-Oz`）別バイナリサイズ・実行速度トレードオフ自動計測モード追加 — 未着手
- [ ] T1102 [中][WASM][ビルド] ネイティブ共有ライブラリ `simdkernel.so`（ローカル Python テスト高速化用）の aarch64 / x86_64 双方でのビルド再現性検証 — 未着手
- [ ] T1103 [中][WASM][安定性] WASM メモリ拡張（`memory.grow`）失敗時の OOM 捕捉と安全なスレッド数縮小・エラー通知パス整備 — 未着手
- [ ] T1104 [中][WASM][安定性] WASM カーネルの 16 バイトアライメント違反（非 16 倍数次元モデル）に対する安全な端数処理スカラーフォールバック網羅テスト — 未着手
- [ ] T1105 [中][WASM][性能] `kernels/blocks/tile.ts` のプロンプト事前充填（prefill）タイルサイズ自動選択のキャッシュサイズ別（L1/L2）ベンチマーク — 未着手
- [ ] T1106 [中][WASM][性能] `kernels/ceilings.ts` / `ceilings_relaxed.ts` のメモリ帯域・FMA 理論上限計測の異常値（タイマー粗粒度環境）耐性強化 — 未着手
- [ ] T1107 [中][WASM][保守] `kernels/blocks/token.ts` と `token_relaxed.ts` の共通ループ構造を整理し修正漏れを防止 — 未着手
- [ ] T1108 [中][WASM][保守] `kernels/kernel/nextgen.ts` の新アーキテクチャ向け演算（MLA/iRoPE/Gated Residual）の単体ベンチ・精度回帰テスト追加 — 未着手
- [ ] T1109 [低][WASM][テスト] WASM バイナリ内の予期せぬインポート（`env.abort` 等の AssemblyScript ランタイム肥大化）を検査する静的チェック追加 — 未着手
- [ ] T1110 [低][WASM][テスト] Node.js 上での WASM64 バイナリ直接ロード・全エクスポート関数スモークテスト拡充 — 未着手
- [ ] T1111 [低][WASM][性能] `kernels/kernel/matmul.ts` の出力次元がスレッド数より小さい小行列（MoE ルーター等）でのスレッド起動オーバーヘッド回避 — 未着手
- [ ] T1112 [低][WASM][性能] `kernels/kernel/math.ts` の高速 `expf` / `tanhf` 近似関数の最大 ULP 誤差と単調性（monotonicity）自動テスト追加 — 未着手
- [ ] T1113 [低][WASM][性能] WASM SIMD カーネルのデノーマル数（subnormal float）処理による x86 性能劣化有無のベンチマーク確認 — 未着手
- [ ] T1114 [低][WASM][保守] `kernels/README.md`（59 コミット）のカーネル一覧・サイズ予算・ビルド手順を現行 21 バイナリ構成へ同期 — 未着手
- [ ] T1115 [低][WASM][テスト] 全 WASM バイナリの SHA-256 決定論的ビルド検証（同一ソースから 2 回ビルドしてバイト一致）を CI に追加 — 未着手
- [ ] T1116 [低][WASM][安定性] Safari WebKit での 64-bit WASM メモリ上限挙動（`T506` 関連）の安全ガード上限値を実測値に基づき見直し — 未着手
- [ ] T1117 [低][WASM][性能] KV キャッシュ Q8_0 量子化・復号の CPU WASM SIMD 実装追加と WebGPU 版（`kv_q8_0_attn.wgsl`）との出力一致検証 — 未着手
- [ ] T1118 [低][WASM][性能] WASM スレッドプール起動時のワーカー数決定ロジック（`hardwareConcurrency` とモバイル高効率コア構成）の検証 — 未着手
- [ ] T1119 [低][WASM][テスト] `tests/kernels/` 配下の全テスト実行時間短縮と並列実行化 — 未着手
- [ ] T1120 [低][WASM][ドキュメント] `docs/notes/learned/cpu-kernels.md` に `T947` `wasm-opt` 予算と RWKV-7/MXFP4 カーネル知見を追記 — 未着手
- [ ] T1121 [最優先][CI][量子化] 実行履歴が 0 件の `Quantization Quality Regression`（`.github/workflows/quant-quality.yml`）を初回実行・検証し定期監視を有効化 — 未着手
- [ ] T1122 [高][Python][変換] `src/python/convert/gguf.py`（523 行）のヘッダ解析・メタデータ検証・テンソルマッピングを責務別サブモジュールへ分割 — 未着手
- [ ] T1123 [高][Python][変換] GGUF 変換時の破損ファイル・切り詰め（truncated）・未知量子化タイプに対する明確な例外メッセージと事前サイズ整合検証強化 — 未着手
- [ ] T1124 [高][Python][量子化] IQ1_S / IQ2_XXS / IQ3_XXS / IQ4_NL / IQ4_XS（`grids.py` / `grids_iq1s.py`）のデクォンタイズ出力を `llama.cpp` 参照値と全グリッド境界で照合 — 未着手
- [ ] T1125 [高][Python][量子化] AWQ / GPTQ（`src/python/convert/awq_gptq.py`）の group_size（32/64/128）・`desc_act=True`（act-order）モデルの変換精度とテスト拡充 — 未着手
- [ ] T1126 [高][Python][量子化] FP8（E4M3FN / E5M2、`src/python/convert/fp8.py`）のブロック単位スケール（128×128 DeepSeek 形式等）とテンソル単位スケールの網羅テスト — 未着手
- [ ] T1127 [高][Python][量子化] MXFP4（`src/python/convert/mxfp4.py`）の E8M0 共有指数と E2M1 量子化におけるクリッピング・ゼロブロック処理の境界検証 — 未着手
- [ ] T1128 [高][Python][変換] `src/python/convert/stream.py` の大容量 Safetensors マルチシャード逐次読み込み時のピークメモリ使用量テストと上限監視 — 未着手
- [ ] T1129 [高][Python][取得] `src/python/convert/hf_mirror.py` および `src/page/hf-mirror.ts` の HF レート制限（429）・一時障害（502/503）・ミラー切替リトライの統合テスト — 未着手
- [ ] T1130 [高][Python][カタログ] 237 エントリに達した `catalog/models.json` のスキーマ検証（`catalog/schema.json`）に `family` / `arch` / 必須ライセンス・量子化サイズ整合チェックを強化 — 未着手
- [ ] T1131 [中][Python][量子化] Importance Matrix（`src/python/convert/imatrix.py` / `scripts/calc_imatrix.py`）の日本語・コード混在キャリブレーションデータセット評価 — 未着手
- [ ] T1132 [中][Python][変換] LoRA アダプタ（`src/python/convert/lora.py`）の Safetensors / GGUF LoRA 双方でのランク不一致・alpha スケーリング・ベース重みマージ精度検証 — 未着手
- [ ] T1133 [中][Python][変換] MLX 量子化モデル（`src/python/convert/mlx.py`）の 4-bit / 8-bit / `group_size` バリエーション変換テストとカタログ導線整備 — 未着手
- [ ] T1134 [中][Python][変換] `src/python/convert/superblocks.py` の Q4_K / Q5_K / Q6_K / Q8_K パック・アンパック可逆性およびブロック境界パディング検証 — 未着手
- [ ] T1135 [中][Python][変換] `src/python/convert/checkpoint.py` のバイナリヘッダバージョン（`version.py`）後方互換テスト（旧バージョンチェックポイント読込保証） — 未着手
- [ ] T1136 [中][Python][変換] `src/python/convert/readers.py` の HTTP Range リクエスト非対応サーバ・CORS エラー時の明確な診断メッセージと代替案内 — 未着手
- [ ] T1137 [中][Python][変換] `src/python/convert/config.py` の Hugging Face `config.json` 異常値・欠損フィールド（`rope_theta`, `head_dim`, `rms_norm_eps`）補完ルール網羅テスト — 未着手
- [ ] T1138 [中][Python][変換] `src/python/convert/plan.py` の変換前メモリ・ストレージ見積もり精度と実出力バイト数の誤差 5% 以内検証 — 未着手
- [ ] T1139 [中][Python][変換] `src/python/convert/local.py` のローカルディレクトリ・ドラッグ＆ドロップ読込時のシャード欠落・index.json 不整合検知強化 — 未着手
- [ ] T1140 [中][Python][取得] `scripts/check_hf_links.ts`（TS 重複版）を廃止し `scripts/check_hf_links.py`（Python 正本）へ統合、`.github/workflows/catalog-links.yml` を一本化 — 未着手
- [ ] T1141 [中][Python][カタログ] `scripts/build_catalog_split.ts` と `scripts/verify_catalog.ts` を廃止し Python 版（`.py`）へ完全一本化 — 未着手
- [ ] T1142 [中][Python][カタログ] カタログ内のリダイレクト・リネーム・gated 化（認証必須化）された HF リポジトリを自動検知し警告する検査を `catalog-links.yml` へ追加 — 未着手
- [ ] T1143 [中][Python][変換] `src/python/convert/conduct.py` / `conduct_sources.py` の進捗コールバック頻度制御（過密 `postMessage` による UI ブロック防止） — 未着手
- [ ] T1144 [中][Python][変換] `src/python/convert/vocabulary.py` の巨大語彙（150K〜256K: Qwen / Gemma 3-4）の埋め込みテーブル量子化・メモリ効率最適化 — 未着手
- [ ] T1145 [中][Python][変換] 変換途中の中断（AbortSignal / キャンセルボタン）時に部分書き出し OPFS 一時ファイルを確実に掃除するトランザクション化 — 未着手
- [ ] T1146 [中][Python][量子化] `scripts/quantize.py` の int8 / int6 / Q4_K / Q6_K 出力に対する自動パープレキシティ（PPL）劣化チェックの軽量ベンチモード追加 — 未着手
- [ ] T1147 [低][Python][変換] Safetensors ヘッダ JSON が異常に大きい（悪意ある・破損した）ファイルに対する上限サイズ防御チェック追加 — 未着手
- [ ] T1148 [低][Python][変換] GGUF 変換時の `general.architecture` エイリアス（微調整派生名）マッピング表の拡張とドキュメント化 — 未着手
- [ ] T1149 [低][Python][変換] tied embeddings（`tie_word_embeddings=true`）と untied embeddings の全モデル族横断変換テスト追加 — 未着手
- [ ] T1150 [低][Python][変換] `scripts/convert_hf.py` CLI のドライラン（`--dry-run`）出力に推定変換時間・出力サイズ・選択量子化形式を JSON 出力するオプション追加 — 未着手
- [ ] T1151 [低][Python][変換] Hugging Face プライベート/Gated モデル向けトークン入力（メモリ保持のみ・永続化しない）のセキュリティ境界テスト強化 — 未着手
- [ ] T1152 [低][Python][量子化] int6 量子化と Q4_K 量子化の 1B〜3B モデル帯における速度・メモリ・PPL の最新比較表を `docs/notes/learned/models.md` へ反映 — 未着手
- [ ] T1153 [低][Python][変換] 変換出力チェックポイントの SHA-256 マニフェスト自動生成・検証オプションによるダウンロード破損検知強化 — 未着手
- [ ] T1154 [低][Python][変換] バイナリ変換（Bonsai 1-bit）および 3 値変換（BitNet 1.58-bit）の重み分布統計（0/-1/+1 比率）診断ログ出力追加 — 未着手
- [ ] T1155 [低][Python][変換] 複数モデルの連続変換バッチ実行（`Makefile`）の並列度調整と失敗時クリーンアップ改善 — 未着手
- [ ] T1156 [低][Python][カタログ] カタログ内の各モデルに対して推奨端末クラス（iPhone SE / Android 8GB / Desktop GPU）メタタグを付与しピッカー表示を改善 — 未着手
- [ ] T1157 [低][Python][カタログ] `scripts/update_catalog_entry.ts` の Python 移植検討・カタログ更新ワークフローの自動化整備 — 未着手
- [ ] T1158 [低][Python][変換] GGUF 内埋め込み `tokenizer.chat_template` と外部 `tokenizer_config.json` の優先順位・フォールバック検証テスト拡充 — 未着手
- [ ] T1159 [低][Python][変換] `docs/notes/learned/hf-and-conversion.md` に FP8 / MXFP4 / AWQ / GPTQ / MLX 変換の落とし穴を追記 — 未着手
- [ ] T1160 [低][Python][変換] `tests/scripts/abba-convert.sh` 等の変換回帰スクリプトの実行時間短縮と並列化 — 未着手
- [ ] T1161 [高][アーキテクチャ][検証] Llama 4（`llama4.py` / `T960`）の iRoPE・Chunked Attention・Shared+Routed MoE における CPU vs WebGPU 数値一致テスト拡充 — 未着手
- [ ] T1162 [高][アーキテクチャ][検証] RWKV-7 Goose（`rwkv7.py` / `T961`）の O(1) 定数メモリ状態更新における複数ターン会話・ブランチ巻き戻し時の状態スナップショット検証 — 未着手
- [ ] T1163 [高][アーキテクチャ][検証] DeepSeek MLA（`deepseek_mla.py` / `mla.py`）の圧縮 KV 潜在表現キャッシュとスライディング/長文コンテキスト時のメモリ効率・数値一致検証 — 未着手
- [ ] T1164 [高][アーキテクチャ][検証] Gemma 4（`gemma4.py`）の PLE（Per-Layer Embeddings）・スライディングウィンドウ・ソフトキャッピングの全組合せリファレンス検証強化 — 未着手
- [ ] T1165 [高][アーキテクチャ][検証] Qwen 3.5 / Qwen 4（`qwen35.py` / `qwen4.py`）の Gated DeltaNet / ハイブリッド層と標準アテンション混在構成でのブランチ・状態復元検証 — 未着手
- [ ] T1166 [高][アーキテクチャ][検証] LFM2 / LFM3（`lfm2.py` / `lfm3.py`）の ShortConv 状態とアテンション KV の同期管理・長文生成安定性テスト追加 — 未着手
- [ ] T1167 [高][アーキテクチャ][検証] PLaMo 3（`plamo3.py`）と日本語特化トークナイザ・長文日本語プロンプトでの数値一致および生成品質回帰テスト強化 — 未着手
- [ ] T1168 [中][アーキテクチャ][検証] MoE 共通基盤（`families/moe.py` / `engine/moe.py` / `expert_index.py`）のトップ K エキスパート選択・重み正規化（softmax 前後）バリエーション網羅テスト — 未着手
- [ ] T1169 [中][アーキテクチャ][検証] Ergo（`families/ergo.py` / `ergo_ops.py`）の残差・MoE 演算における Python 正本・WASM SIMD・WGSL 3 経路完全一致テスト — 未着手
- [ ] T1170 [中][アーキテクチャ][検証] BitNet / Ternary-Bonsai（`bitnet.py`）の SubLN（`attn_sub_norm` / `ffn_sub_norm`）と ReLU² 活性化の CPU/GPU 境界検証 — 未着手
- [ ] T1171 [中][アーキテクチャ][検証] Spark（`spark.py`）の `reference_spark.py` ドライテストに極短プロンプト（1 トークン）・長プロンプト境界ケースを追加 — 未着手
- [ ] T1172 [中][アーキテクチャ][検証] Gemma 2 / Gemma 3（`gemma2.py` / `gemma3.py`）の交互ローカル/グローバルアテンション・クエリ正規化・ロジットソフトキャッピングの GPU 検証強化 — 未着手
- [ ] T1173 [中][アーキテクチャ][検証] Phi-3 / Phi-4（`phi3.py`）の SuRoPE（LongRoPE）スケーリング因子切替（short vs long factor）境界コンテキスト長テスト追加 — 未着手
- [ ] T1174 [中][アーキテクチャ][検証] Qwen 1（`qwen1.py`）・GPT-2（`gpt2.py`）・StableLM（`stablelm.py`）のレガシー族（LayerNorm / バイアス付き QKV / NTK-RoPE）の最小回帰テスト維持 — 未着手
- [ ] T1175 [中][アーキテクチャ][設計] `src/python/convert/families/family.py` のモデル族登録インターフェースに必須能力宣言（supports_kv_q8, supports_branch_state, supports_speculative 等）を追加 — 未着手
- [ ] T1176 [中][アーキテクチャ][推論] Speculative Decoding（`engine/speculative.py`）のドラフトモデル不一致（語彙サイズ・BOS/EOS 差）時の安全な自動無効化と診断表示 — 未着手
- [ ] T1177 [中][アーキテクチャ][推論] Speculative Decoding の受理率（acceptance rate）低下時の動的ドラフト長（K）調整ロジックとベンチマーク検証 — 未着手
- [ ] T1178 [中][アーキテクチャ][推論] `ngram_ple.py`（N-gram / PLE キャッシュ）のヒット率計測とメモリ上限超過時の LRU 退避テスト追加 — 未着手
- [ ] T1179 [中][アーキテクチャ][推論] `pointer_head.py` / `joint_head.py` / `pfml.py` の単体テストカバレッジ拡充と数値境界検証 — 未着手
- [ ] T1180 [中][アーキテクチャ][推論] Sliding Window Attention のリングバッファ折り返し（`pos >= sliding_window`）時の CPU/WebGPU 出力完全一致テスト — 未着手
- [ ] T1181 [中][アーキテクチャ][推論] RoPE スケーリング全方式（linear / dynamic / yarn / llama3 / longrope / irope）の Python/WASM/WGSL 3 経路一致テストマトリクス構築 — 未着手
- [ ] T1182 [中][アーキテクチャ][推論] GQA / MQA（`n_kv_heads = 1` や `n_heads / n_kv_heads = 8` 等の極端比率）におけるアテンションカーネル境界テスト拡充 — 未着手
- [ ] T1183 [中][アーキテクチャ][推論] QK-Norm（Query/Key RMSNorm）採用モデル群（Qwen3 / Gemma3 / Llama4 等）の正規化位置・epsilon 適用順序の統一テスト — 未着手
- [ ] T1184 [中][アーキテクチャ][推論] Sink Tokens（Attention Sink）やコンテキスト自動圧縮（`context_window.py`）発動時のシステムプロンプト保持保証テスト — 未着手
- [ ] T1185 [低][アーキテクチャ][検証] 全 18 モデル族に対する「極小ダミー重み生成 → 変換 → 推論 → 状態リセット → 再推論」の一貫性スモークマトリクス追加 — 未着手
- [ ] T1186 [低][アーキテクチャ][検証] MoE モデルのエキスパートオンデマンドロード（`expert_index.py`）における OPFS ランダムアクセス遅延とキャッシュヒット率計測 — 未着手
- [ ] T1187 [低][アーキテクチャ][検証] マルチトークン予測（MTP）ヘッド対応に向けたアーキテクチャ拡張ポイントの設計メモ作成 — 未着手
- [ ] T1188 [低][アーキテクチャ][検証] 非標準 `head_dim`（64/80/96/128/192/256 以外の値）に対する CPU/GPU カーネルの自動対応または明示的フォールバック検証 — 未着手
- [ ] T1189 [低][アーキテクチャ][検証] バイアス付き線形層（`q_bias` / `k_bias` / `v_bias` / `o_bias`）の有無混在モデルでの融合カーネル（fused QKV）正当性検証 — 未着手
- [ ] T1190 [低][アーキテクチャ][検証] ハイブリッドモデル（Attention + RNN/SSM/Conv）における KV キャッシュ使用量表示（`#context-meter`）の正確なメモリ計算対応 — 未着手
- [ ] T1191 [低][アーキテクチャ][検証] モデル族別の既知制約（最大コンテキスト・対応バックエンド・推奨量子化）を `docs/notes/adding/family.md` とコード事実表から自動生成 — 未着手
- [ ] T1192 [低][アーキテクチャ][検証] 1-bit / 1.58-bit / 2-bit 超低ビットモデルでの温度・繰り返しペナルティ推奨プリセット（`presets.py`）の品質評価 — 未着手
- [ ] T1193 [低][アーキテクチャ][検証] 並列アテンション＋FFN（Parallel Residual: GPT-J / StableLM / Gemma 派生）構成の GPU 融合ステップ検証 — 未着手
- [ ] T1194 [低][アーキテクチャ][検証] 埋め込みスケーリング（`sqrt(d_model)`）や残差スケーリング係数を持つモデル族（Gemma / PLaMo / BitNet）の変換・推論一貫性監査 — 未着手
- [ ] T1195 [低][アーキテクチャ][ドキュメント] `docs/notes/learned/models.md` に Llama 4・RWKV-7・DeepSeek MLA・Gemma 4 の実装ノウハウを追記 — 未着手
- [ ] T1196 [最優先][Python][保守] 1,089 行の最大 Python ファイル `src/python/engine/structured_doc.py` をパーサ・スキーマ検証・出力整形へ責務分割 — 未着手
- [ ] T1197 [高][Python][保守] 972 行の `src/python/engine/grammar.py` を GBNF 字句/構文解析・JSON Schema コンパイラ・トークンマスク評価へ分割 — 未着手
- [ ] T1198 [高][Python][保守] 913 行の `src/python/engine/sampler.py` をロジットプロセッサ（ペナルティ/バイアス）・確率分布変換・サンプリング戦略へ分割 — 未着手
- [ ] T1199 [高][Python][保守] 695 行の `src/python/engine/mcp_server.py` と 643 行の `src/python/engine/tools.py` のプロトコル処理とツール実装を分離 — 未着手
- [ ] T1200 [高][Python][保守] 569 行の `src/python/engine/kv_cache.py` を FP32/FP16 密キャッシュ・Q8_0 量子化キャッシュ・スライディング/分岐管理へ分割 — 未着手
- [ ] T1201 [高][Python][保守] 550 行の `src/python/engine/model.py`（48 コミット）と 548 行の `layout.py`・525 行の `layers.py` の循環参照回避と責務整理 — 未着手
- [ ] T1202 [高][Python][FFI] `src/python/engine/ffi_bridge.py` 経由の全 JS↔Python 境界で `PyProxy.destroy()` 漏れゼロを検証するストレステスト（1000 連続呼び出し）追加 — 未着手
- [ ] T1203 [高][Python][FFI] Pyodide 内の NumPy 配列から JS `Float32Array` / `Uint8Array` へのゼロコピービュー取得時における WASM メモリ再配置（`memory.grow`）後ダングリング対策監査 — 未着手
- [ ] T1204 [高][Python][品質] Python 3.12 / 3.13 / 3.14 マルチバージョン互換性（`pyright` strict + `ruff` + `pytest`）の自動テスト検証強化 — 未着手
- [ ] T1205 [高][Python][品質] `src/python/engine/` 全 86 モジュールの単体テストカバレッジ棚卸しとカバレッジ 50% 未満モジュールの優先引き上げ — 未着手
- [ ] T1206 [中][Python][保守] 570 行の `src/python/engine/decide.py` の端末判定ルールを表形式データと評価エンジンへ分離 — 未着手
- [ ] T1207 [中][Python][保守] 569 行の `src/python/engine/tool_calling.py` のモデル族別ツール呼び出しパーサ（Llama / Qwen / Gemma / Hermes 等）をプラグイン登録化 — 未着手
- [ ] T1208 [中][Python][性能] Pyodide 起動時の 5 分割 ZIP（`engine.zip` 等）展開・`sys.path` 登録・遅延 `import` 時間プロファイルと不要トップレベル import 削減 — 未着手
- [ ] T1209 [中][Python][品質] `src/python/engine/worker_rpc.py` と `worker_state.py` のメッセージ型定義を `scripts/gen_schema.py` から TS 型へ自動生成・同期 — 未着手
- [ ] T1210 [中][Python][品質] `src/python/engine/gpu_plan.py` / `gpu_tape.py` / `gpu_layouts.py` / `gpu_shaders.py` の統合契約テスト拡充 — 未着手
- [ ] T1211 [中][Python][品質] `src/python/engine/forward_plan.py` / `plan.py` / `arch_setup.py` の重複計画ロジック棚卸しと整理 — 未着手
- [ ] T1212 [中][Python][品質] `src/python/engine/generation.py` のストップシーケンス検出（マルチトークン跨ぎ・UTF-8 部分バイト境界）エッジケーステスト拡充 — 未着手
- [ ] T1213 [中][Python][品質] `src/python/engine/repetition.py`（繰り返しペナルティ・frequency/presence penalty・no_repeat_ngram）の計算量 O(N) 化と長文性能検証 — 未着手
- [ ] T1214 [中][Python][品質] `src/python/engine/branches.py` の会話木構造（深分岐・削除・マージ・JSON シリアライズ往復）の不変条件テスト拡充 — 未着手
- [ ] T1215 [中][Python][品質] `src/python/engine/history.py` の会話履歴検索・タグ付け・エクスポート/インポート（JSON/Markdown）の破損データ耐性テスト — 未着手
- [ ] T1216 [中][Python][品質] `src/python/engine/presets.py` のタスク別プリセット（会話・コード・翻訳・要約・創作）のパラメータ妥当性自動検証 — 未着手
- [ ] T1217 [中][Python][品質] `src/python/engine/diagnostics.py` / `support_report.py` の診断出力に対する個人情報・API キー・ローカルパス自動マスク検証テスト — 未着手
- [ ] T1218 [中][Python][品質] `src/python/engine/tensors.py` / `dtypes.py` / `packing.py` の境界値（サイズ 0・1 要素・非アライン）変換テスト拡充 — 未着手
- [ ] T1219 [中][Python][品質] `src/python/engine/gpufit.py` のデバイス別 VRAM/RAM 収容判定（2B 2 重配置 vs 3B+ GPU 単独 6.5 GiB 閾値）の全端末プロファイル回帰テスト — 未着手
- [ ] T1220 [中][Python][品質] `src/python/engine/thermal.py` のモバイル長時間推論時サーマルスロットリング検知（tok/s 急落検知）とクールダウン休止制御のテスト拡充 — 未着手
- [ ] T1221 [低][Python][品質] `scripts/gen_schema.py`（616 行）のコード生成出力に対する決定論性（ソート順・改行固定）および差分チェックの厳格化 — 未着手
- [ ] T1222 [低][Python][品質] `scripts/python_facts.py` の生成対象 `src/runtime/built/facts/*.ts` の未使用エクスポート棚卸しと削減 — 未着手
- [ ] T1223 [低][Python][品質] `src/python/engine/proxy.py` と `external.py` のエラー伝播（Python 例外 → JS 構造化エラー）統一とスタックトレース可読化 — 未着手
- [ ] T1224 [低][Python][品質] 全 Python ソースの `ruff` ルール拡張（`B` bugbear / `UP` pyupgrade / `SIM` simplify 等）の段階的導入検討 — 未着手
- [ ] T1225 [低][Python][品質] `src/python/engine/openai_compat.py` の OpenAI Chat Completions API 互換フォーマット（SSE ストリーミング・usage・tool_calls）準拠テスト拡充 — 未着手
- [ ] T1226 [低][Python][品質] `src/python/engine/embed_protocol.py` の埋め込み iframe / Web Component 間メッセージ契約スキーマ検証強化 — 未着手
- [ ] T1227 [低][Python][品質] `src/python/engine/ui_panels.py` の状態遷移ロジックと TS 側 DOM 反映の結合契約テスト追加 — 未着手
- [ ] T1228 [低][Python][性能] Python 側 `tokenizer.py` の大量トークン一括エンコード・デコード時のメモリコピー回数削減 — 未着手
- [ ] T1229 [低][Python][品質] `src/python/engine/compare.py` の複数モデル同時比較における公平な乱数シード固定・統計指標（TTFT・tok/s・総時間）算出テスト — 未着手
- [ ] T1230 [低][Python][品質] `src/python/engine/schema_record.py` の JSON Schema バリデーションエラー位置情報（JSONPath）表示改善 — 未着手
- [ ] T1231 [高][マルチモーダル][Vision] 666 行に肥大化した `src/page/image.ts` を画像リサイズ/EXIF 回転補正・動画フレーム抽出・UI プレビューへ分割 — 未着手
- [ ] T1232 [高][マルチモーダル][Vision] iPhone / Android 撮影写真（HEIC / 超高解像度 12MP〜50MP / EXIF 回転付き）のデコード・ダウンサンプリング時のメモリピーク抑制とフォールバック検証 — 未着手
- [ ] T1233 [高][マルチモーダル][Vision] `src/python/engine/mmproj_budget.py` の画像タイル数・解像度予算計算とモバイル RAM 上限（`deviceMemory=4/8`）連動検証 — 未着手
- [ ] T1234 [高][マルチモーダル][Vision] `src/python/engine/mmproj.py` / `mmproj_vision.py` の非対応モデル選択時における画像添付無効化・明確なガイダンス表示テスト — 未着手
- [ ] T1235 [高][マルチモーダル][Audio] `src/page/audio.ts` のマイク録音（`MediaRecorder`）における Safari（`audio/mp4`）vs Chrome/Android（`audio/webm;codecs=opus`）MIME 交渉と 16kHz PCM デコード検証 — 未着手
- [ ] T1236 [高][マルチモーダル][Audio] マイク権限拒否・デバイス未接続・バックグラウンド移行時の録音自動停止と `MediaStreamTrack.stop()` 確実解放テスト — 未着手
- [ ] T1237 [高][マルチモーダル][ASR] Whisper / Moonshine オフライン ASR（`src/python/engine/asr.py` / `T958`）の無音・雑音・30 秒超長尺音声チャンク分割時のハルシネーション抑制検証 — 未着手
- [ ] T1238 [中][マルチモーダル][ASR] ASR 出力の SRT / VTT 字幕タイムスタンプ単調増加・重複防止・特殊文字エスケープ検証テスト拡充 — 未着手
- [ ] T1239 [中][マルチモーダル][ASR] `src/page/asr-panel.ts` の文字起こし結果からチャット入力欄へのハンドオフ（`T955` 連携）のモバイル狭小画面操作性検証 — 未着手
- [ ] T1240 [中][マルチモーダル][TTS] `src/python/engine/tts.py` の日本語・英語混在テキスト読み上げ前処理（URL・コードブロック・Markdown 記号の読み飛ばし）改善とテスト — 未着手
- [ ] T1241 [中][マルチモーダル][TTS] ストリーミング生成中の文単位逐次 TTS キュー再生と「停止」押下時の即時音声キャンセル保証 — 未着手
- [ ] T1242 [中][マルチモーダル][Video] `src/python/engine/video.py` の動画キーフレーム抽出におけるフレーム数上限・長時間動画（> 10 分）の高速シーク・タイムアウト防御 — 未着手
- [ ] T1243 [中][マルチモーダル][Vision] Vision エンコーダ（ViT）推論の CPU vs WebGPU（`vit_attn.wgsl` / `vit_patch_embed.wgsl`）数値一致テスト追加 — 未着手
- [ ] T1244 [中][マルチモーダル][Vision] クリップボードからの画像ペースト（`Ctrl+V` / モバイル貼り付け）およびドラッグ＆ドロップの複数画像処理テスト拡充 — 未着手
- [ ] T1245 [中][マルチモーダル][Vision] 透過 PNG / WebP / アニメーション GIF 添付時の白背景合成・先頭フレーム抽出の安全な変換処理検証 — 未着手
- [ ] T1246 [中][マルチモーダル][Audio] `src/python/engine/audio.py` のメルスペクトログラム算出（FFT 窓関数・リサンプリング）を NumPy/Python 参照値と精度比較テスト — 未着手
- [ ] T1247 [中][マルチモーダル][Audio] 30 秒上限を超える音声ファイル添付時のトリミングまたは分割処理ガイダンスとエラーハンドリング整備 — 未着手
- [ ] T1248 [中][マルチモーダル][ImageGen] `src/python/engine/image_gen.py` の生成進捗通知・キャンセル・出力解像度上限ガードの単体テスト追加 — 未着手
- [ ] T1249 [中][マルチモーダル][Vision] マルチモーダル会話のブランチ切替・履歴保存時における添付画像サムネイル圧縮保存と OPFS 容量管理 — 未着手
- [ ] T1250 [中][マルチモーダル][Audio] Web Speech API 音声入力（`#voice-mic`）非対応ブラウザ（Firefox 等）でのオフライン ASR（Whisper/Moonshine）自動切替導線整備 — 未着手
- [ ] T1251 [低][マルチモーダル][Vision] OCR ユースケース（文書・レシート・コード画面）向けの高解像度タイル優先プリセット追加検討 — 未着手
- [ ] T1252 [低][マルチモーダル][Audio] 音声添付プレビュープレイヤーの波形/シークバー最小タップ領域とキーボード操作（Space 再生/一時停止）対応 — 未着手
- [ ] T1253 [低][マルチモーダル][Vision] カメラ直接起動（`capture="environment"`）オプションのモバイル添付シート統合検討 — 未着手
- [ ] T1254 [低][マルチモーダル][ASR] Whisper ファミリー変換（`src/python/convert/families/whisper.py`）の multilingual / `.en` / turbo モデル変換回帰テスト拡充 — 未着手
- [ ] T1255 [低][マルチモーダル][Vision] 画像添付時の `alt` テキスト・ファイル名表示と削除後の `URL.createObjectURL` 確実 `revokeObjectURL` リーク防止チェック — 未着手
- [ ] T1256 [低][マルチモーダル][Video] WebM / MP4 コーデック非対応動画ファイル読込時の明確なエラーメッセージ表示テスト — 未着手
- [ ] T1257 [低][マルチモーダル][Audio] 録音中の自動ゲイン/ノイズ抑制設定（`echoCancellation` / `noiseSuppression`）の切替と ASR 精度影響評価 — 未着手
- [ ] T1258 [低][マルチモーダル][Vision] PDF 添付時のページ画像化（Vision 入力）とテキスト抽出（RAG 入力）の自動判別・選択 UI 改善 — 未着手
- [ ] T1259 [低][マルチモーダル][TTS] TTS 話速・声質設定の永続化（設定シート連携）と端末再訪時の復元テスト — 未着手
- [ ] T1260 [低][マルチモーダル][テスト] マルチモーダル全経路（画像・音声・動画・ASR）のモックメディアを使った高速結合テストスイート整備 — 未着手
- [ ] T1261 [最優先][セキュリティ][Python] Python コード実行サンドボックス（`tools.py` / `code-interpreter.ts`）の `SIGALRM` 競合修正（`b32a629d`）を踏まえたタイムアウト・無限ループ・メモリ上限・ファイルアクセス隔離テスト強化 — 未着手
- [ ] T1262 [高][RAG][Python] `src/python/engine/rag_hybrid.py` の BM25 + ベクトル検索 RRF（Reciprocal Rank Fusion）重み・日本語形態素/N-gram 分割精度のベンチマークとテスト拡充 — 未着手
- [ ] T1263 [高][RAG][Python] `src/python/engine/document_chunker.py` のコードファイル（Python/TS/Rust/Markdown 見出し）構造認識チャンキングとオーバーラップ境界テスト — 未着手
- [ ] T1264 [高][RAG][Python] `src/python/engine/rag.py` の大量ドキュメント添付（100 ファイル・数 MB 超）時のインデックス構築メモリ上限と逐次進捗キャンセル対応 — 未着手
- [ ] T1265 [高][RAG][UI] RAG 引用（`#rag-citations`）クリック時の元チャンク本文・ファイル名・行番号プレビュー表示とモバイル狭小画面対応 — 未着手
- [ ] T1266 [高][構造化出力][Python] `src/python/engine/grammar.py` の JSON Schema 制約（`anyOf` / `oneOf` / `$ref` 再帰定義 / `minLength` / `pattern`）カバレッジ拡充と不正スキーマ防御 — 未着手
- [ ] T1267 [高][構造化出力][性能] GBNF / JSON Schema トークンマスク生成の 150K〜256K 語彙モデル（Qwen3 / Gemma3-4）における 1 トークンあたり評価レイテンシ最適化 — 未着手
- [ ] T1268 [高][ツール][Python] `src/python/engine/tool_calling.py` のマルチターンツール実行ループにおける無限呼び出し防止（最大ステップ数・同一引数ループ検知） — 未着手
- [ ] T1269 [高][MCP][セキュリティ] `src/python/engine/mcp_client.py` / `mcp_server.py` の外部 MCP サーバ接続時の CORS / タイムアウト / 応答サイズ上限 / ツール実行前確認 UI のテスト強化 — 未着手
- [ ] T1270 [中][RAG][Python] `src/python/engine/embeddings.py` の埋め込みキャッシュ（同一ドキュメント再添付時のハッシュ再利用）と OPFS 永続化検証 — 未着手
- [ ] T1271 [中][RAG][Python] `src/python/engine/document.py` の PDF / DOCX / CSV / JSON / HTML テキスト抽出における文字化け（Shift_JIS / EUC-JP / BOM 付き UTF-8）耐性テスト — 未着手
- [ ] T1272 [中][RAG][UI] `src/page/rag-panel.ts` の検索モード切替（Hybrid / BM25 / Vector）と添付シート内ミラー `<select id="attach-rag-mode">` の双方向同期回帰テスト — 未着手
- [ ] T1273 [中][構造化出力][Python] `src/python/engine/structured_doc.py` の出力修復（途中打ち切り JSON の安全な閉じ括弧補完・部分結果返却）テスト拡充 — 未着手
- [ ] T1274 [中][コード実行][UI] `src/page/code-interpreter.ts` の実行結果（標準出力・エラー・Matplotlib 画像/表）の XSS 無害化（DOMPurify）と長大出力折りたたみ表示 — 未着手
- [ ] T1275 [中][ツール][Python] ツール呼び出し引数の JSON パース失敗時（シングルクォート・末尾カンマ・マークダウンフェンス混入）の寛容リペアと再試行テスト — 未着手
- [ ] T1276 [中][RAG][Python] RAG コンテキスト注入時のトークン予算自動配分（`context_window.py` 連携）と長文チャンクの優先度順トリミング検証 — 未着手
- [ ] T1277 [中][RAG][テスト] 検索品質回帰ミニベンチ（日英 20 クエリ・Recall@5 / MRR 計測）を Python 単体テストスイートに追加 — 未着手
- [ ] T1278 [中][MCP][Python] MCP プロトコルバージョンネゴシエーション・リソース購読・プロンプトテンプレート機能の互換テスト拡充 — 未着手
- [ ] T1279 [中][構造化出力][テスト] 主要モデル族（Llama / Qwen / Gemma）のチャットテンプレート適用下で JSON Schema 制約が特殊トークン（`<|eot_id|>` 等）と衝突しないことの検証 — 未着手
- [ ] T1280 [中][コード実行][Python] コード実行サンドボックスでのパッケージ import 制限・ネットワーク遮断・仮想ファイルシステム読み書き境界テスト — 未着手
- [ ] T1281 [低][RAG][UI] 添付ドキュメント一覧での個別チャンク数・トークン数プレビューと一括クリアボタンの操作性確認 — 未着手
- [ ] T1282 [低][構造化出力][UI] 設定パネルでの JSON Schema プリセット選択（表抽出・分類・要約 JSON）と構文エラー即時ハイライト — 未着手
- [ ] T1283 [低][ツール][Python] 内蔵ツール一覧（計算・日時・Python 実行・ドキュメント検索等）のオン/オフ個別トグルとシステムプロンプト自動反映 — 未着手
- [ ] T1284 [低][RAG][Python] 重複ドキュメント・ほぼ同一チャンク（高コサイン類似度）の自動重複排除（MMR: Maximal Marginal Relevance）評価 — 未着手
- [ ] T1285 [低][MCP][ドキュメント] ブラウザ内 Pyodide LLM とローカル MCP サーバを連携させる設定手順・セキュリティ注意点を `docs/` に整備 — 未着手
- [ ] T1286 [低][コード実行][UI] コードブロック上の「Python で実行」ボタンのモバイル表示対応と実行中スピナー・キャンセル操作整備 — 未着手
- [ ] T1287 [低][RAG][Python] URL/テキスト直接貼り付けによる簡易ナレッジソース追加とオフライン再検索テスト — 未着手
- [ ] T1288 [低][構造化出力][Python] CSV / TSV / YAML 向け軽量文法プリセットの `grammar.py` 追加と出力パース検証 — 未着手
- [ ] T1289 [低][ツール][テスト] ツール呼び出し失敗時のエラーフィードバックをモデルへ返して自己修正させる 2 ターン結合テスト追加 — 未着手
- [ ] T1290 [低][RAG][性能] 大規模ドキュメント検索時の Web Worker 非同期実行維持（メインスレッド 0ms ブロック）計測テスト — 未着手
- [ ] T1291 [最優先][ストレージ][安定性] `src/runtime/kept/opfs.ts`（530 行）の OPFS クォータ超過（`QuotaExceededError`）発生時の安全なロールバック・古いモデル LRU 提案・部分ファイル自動削除 — 未着手
- [ ] T1292 [高][ストレージ][安定性] `src/page/multitab-locks.ts` / `multitab-sync.ts`（`T943`）の Web Locks API 未対応・プライベートブラウジング環境での安全なフォールバックとテスト強化 — 未着手
- [ ] T1293 [高][ストレージ][安定性] `src/page/opfs-repair.ts` および `src/python/engine/cache_health.py` の破損チェックポイント自動検出・修復・孤児一時ファイル掃除の結合テスト拡充 — 未着手
- [ ] T1294 [高][ストレージ][保守] 581 行に肥大化した `src/page/checkpoint-transfer.ts` をエクスポート・インポート・チャンク検証・進捗 UI へモジュール分割 — 未着手
- [ ] T1295 [高][ストレージ][互換性] Firefox / Safari / Chrome 間の OPFS `createSyncAccessHandle` 排他ロック競合とワーカー終了時 `close()` 確実実行の監査 — 未着手
- [ ] T1296 [高][ストレージ][性能] 大容量モデル（4 GiB 超）の OPFS 分割書き出し・レジューム（中断位置からの再開ダウンロード）のバイト整合検証テスト — 未着手
- [ ] T1297 [中][ストレージ][UI] OPFS 使用量・モデル別占有サイズ・残り推定クォータ（`navigator.storage.estimate()`）のモバイル向けコンパクト管理パネル改善 — 未着手
- [ ] T1298 [中][ストレージ][Python] `src/python/engine/storage_plan.py` の `navigator.storage.persist()` 永続化リクエスト結果に応じた evicted 警告と再取得計画検証 — 未着手
- [ ] T1299 [中][ストレージ][マルチタブ] 複数タブ同時オープン時にタブ A でモデル削除・設定変更した際のタブ B への `BroadcastChannel` 状態同期と UI 即時反映テスト — 未着手
- [ ] T1300 [中][ストレージ][マルチタブ] マルチタブで大型モデル同時推論を試みた際の Web Locks 待機状態表示・強制切替ダイアログの UX と E2E 検証 — 未着手
- [ ] T1301 [中][ストレージ][転送] チェックポイントのエクスポート/インポート（端末間移行）におけるストリーミング読み書きによる 2 GiB 超ファイル対応とメモリ上限テスト — 未着手
- [ ] T1302 [中][ストレージ][安定性] IndexedDB（履歴・設定）と OPFS（モデル重み）の不整合状態からの起動時自動整合回復テスト — 未着手
- [ ] T1303 [中][ストレージ][安定性] Safari 7 日間未訪問ストレージ自動削除（ITP）への対策案内とキャッシュ再構築フローのスムーズ化 — 未着手
- [ ] T1304 [中][ストレージ][セキュリティ] OPFS ファイル名・モデル ID のサニタイズ（パストラバーサル `../`・制御文字・長大名拒否）セキュリティ単体テスト追加 — 未着手
- [ ] T1305 [中][ストレージ][性能] OPFS からのモデル重み読み込み時のチャンクサイズ（4 MiB / 8 MiB / 16 MiB）別スループット計測と最適値検証 — 未着手
- [ ] T1306 [中][ストレージ][保守] `src/runtime/kept/opfs.ts` 内のサイレント `catch` 箇所を棚卸しし、構造化エラーコード付きログへ置き換え — 未着手
- [ ] T1307 [低][ストレージ][UI] ダウンロード中モデルの進捗バーに転送速度（MB/s）・残り時間（ETA）・キャンセルボタンを表示 — 未着手
- [ ] T1308 [低][ストレージ][テスト] モック OPFS 実装を用いた破損ファイル・権限エラー・クォータ満杯の異常系ユニットテスト群を `tests/runtime/` に追加 — 未着手
- [ ] T1309 [低][ストレージ][安定性] チェックポイントのメタデータヘッダと実ファイルサイズの高速起動時検証（フルハッシュ回避しつつ切り詰め検知） — 未着手
- [ ] T1310 [低][ストレージ][マルチタブ] タブクラッシュ・強制リロード時に Web Lock が確実に自動解放されることのブラウザ E2E 検証 — 未着手
- [ ] T1311 [低][ストレージ][UI] オフライン状態（`navigator.onLine === false` / `OfflineBanner.tsx`）時のキャッシュ済みモデルのみフィルタ表示切替 — 未着手
- [ ] T1312 [低][ストレージ][Python] `src/python/engine/multitab.py` の調停プロトコル状態機械に対する網羅的単体テスト拡充 — 未着手
- [ ] T1313 [低][ストレージ][性能] モデルキャッシュ一覧取得時のディレクトリ走査コスト削減（軽量マニフェストキャッシュ併用） — 未着手
- [ ] T1314 [低][ストレージ][転送] ローカルフォルダ読込（`src/page/folder.ts` / `local-loader.ts`）時の権限失効再要求ハンドリング改善 — 未着手
- [ ] T1315 [低][ストレージ][安定性] ブラウザのシークレット/プライベートウィンドウ判定とストレージ非永続警告バナーの簡潔表示 — 未着手
- [ ] T1316 [低][ストレージ][保守] `src/page/persistence.ts` と `src/page/remembered.ts` の設定キー命名規約統一と旧キーマイグレーションテスト — 未着手
- [ ] T1317 [低][ストレージ][テスト] 履歴エクスポート JSON のスキーマ検証とインポート時重複マージテスト追加 — 未着手
- [ ] T1318 [低][ストレージ][UI] キャッシュ一括削除（全モデル / 一時ファイルのみ）の確認ダイアログと削除後クォータ即時再表示 — 未着手
- [ ] T1319 [低][ストレージ][安定性] OPFS 未対応の旧ブラウザ環境でのインメモリフォールバック動作とモデルサイズ上限警告の確認 — 未着手
- [ ] T1320 [低][ストレージ][ドキュメント] OPFS・マルチタブ排他・キャッシュ修復のアーキテクチャ図と障害復旧手順を `docs/architecture.md` へ反映 — 未着手
- [ ] T1321 [最優先][ランタイム][保守] 86 コミット・583 行の最頻変更ファイル `src/runtime/forward/engine.ts` のライフサイクル・状態遷移・推論ループを明確に責務分離 — 未着手
- [ ] T1322 [最優先][ランタイム][保守] 68 コミット・596 行の `src/runtime/forward/gpuside.ts` と 57 コミットの `alone.ts` の重複制御ロジック整理と共通契約抽出 — 未着手
- [ ] T1323 [高][ランタイム][安定性] Worker 予期せぬ終了（`worker.onerror` / OOM kill）検知時の自動再起動・直前モデル設定復元・ユーザー通知リカバリ（`src/page/recovery.ts` 連携）強化 — 未着手
- [ ] T1324 [高][ランタイム][安定性] `src/runtime/worker/weights.ts`（55 コミット）と `runtime.ts`（44 コミット）の初期化競合（`T883` 同種レース）に対する並行ステートマシンテスト拡充 — 未着手
- [ ] T1325 [高][ランタイム][メモリ] `src/runtime/forward/memory.ts`（41 コミット・522 行）のメモリ確保計画と解放シーケンスのリーク検査（連続モデル切替 10 回）テスト追加 — 未着手
- [ ] T1326 [高][ランタイム][保守] 45 コミット・531 行の `src/runtime/jobs.ts` のジョブ種別登録を宣言的テーブル化し新規ジョブ追加漏れ（`7019c48c` 同種ミス）を型レベルで防止 — 未着手
- [ ] T1327 [高][ランタイム][保守] 48 コミットの `src/page/receiver.ts` の Worker イベントハンドラをドメイン別ディスパッチャへ整理し未処理メッセージ検知を追加 — 未着手
- [ ] T1328 [高][ランタイム][性能] WebGPU 推論失敗時（非対応演算・シェーダコンパイル失敗・VRAM 不足）の CPU WASM シームレスフォールバックと理由表示の統合 E2E テスト — 未着手
- [ ] T1329 [高][ランタイム][メモリ] Android 8GB RAM（Xiaomi 13T Pro）での 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の自動境界テストとメモリ計測ログ強化 — 未着手
- [ ] T1330 [中][ランタイム][安定性] `src/runtime/worker/convert.ts`（46 コミット）の変換キャンセル・タイムアウト・エラー復帰時のメモリ解放テスト拡充 — 未着手
- [ ] T1331 [中][ランタイム][プロトコル] `src/runtime/contracts/gpu/protocol.ts`（38 コミット）のメッセージバージョン管理と Transferable（`ArrayBuffer`）所有権移転検証 — 未着手
- [ ] T1332 [中][ランタイム][安定性] COOP/COEP（Cross-Origin Isolation、`src/page/isolation.ts`）無効環境でのシングルスレッド WASM 自動フォールバックと速度影響ガイダンス検証 — 未着手
- [ ] T1333 [中][ランタイム][性能] トークン生成ストリーミングのメインスレッド描画バッチング（`requestAnimationFrame` 毎 1 回 DOM 更新）による高 tok/s 時の CPU 負荷低減 — 未着手
- [ ] T1334 [中][ランタイム][性能] プロンプト前処理（トークン化＋プリフィル）中の進捗バー（処理済みトークン / 総トークン）表示と途中キャンセル即応性検証 — 未着手
- [ ] T1335 [中][ランタイム][サーマル] `thermal.py` 検知によるサーマルスロットリング発生時の UI 控えめ通知とバックグラウンド一時停止オプション整備 — 未着手
- [ ] T1336 [中][ランタイム][安定性] `AbortController` による生成中断がプリフィル中・デコード中・GPU 同期待ち中の全フェーズで 200ms 以内に完了することを検証 — 未着手
- [ ] T1337 [中][ランタイム][保守] `src/runtime/forward.ts`（41 コミット）のエクスポート整理と内部実装の隠蔽強化 — 未着手
- [ ] T1338 [中][ランタイム][メモリ] ブラウザ `performance.measureUserAgentSpecificMemory()`（対応環境）を用いた推論前後ヒープ計測の診断レポート統合 — 未着手
- [ ] T1339 [中][ランタイム][安定性] Worker 起動時のスクリプト読込失敗（オフライン・CDN 障害・CSP 違反）に対する明確なフォールバックエラー画面整備 — 未着手
- [ ] T1340 [中][ランタイム][テスト] `tests/worker/worker-modules-check.ts` に全 Worker 状態遷移（idle→loading→ready→generating→aborted→error→recovered）の網羅検証を追加 — 未着手
- [ ] T1341 [低][ランタイム][性能] モデル切替時に同一トークナイザ・同一バックエンドを再利用できる場合の Pyodide/WASM 再初期化スキップ確認 — 未着手
- [ ] T1342 [低][ランタイム][安定性] 端末スリープ・ネットワーク復帰（`online` イベント）時のダウンロード自動再開検討 — 未着手
- [ ] T1343 [低][ランタイム][性能] GPU 単独配置モード時の CPU 側一時バッファ最小化とピーク RAM 削減効果計測 — 未着手
- [ ] T1344 [低][ランタイム][保守] Worker プール（`src/runtime/worker/pool.ts`）のワーカー生成失敗時リトライ・段階的スレッド数縮退テスト追加 — 未着手
- [ ] T1345 [低][ランタイム][観測性] 各推論ターンの TTFT・プリフィル tok/s・デコード tok/s・ピークメモリ・使用カーネルを構造化 JSON で診断履歴へ記録 — 未着手
- [ ] T1346 [低][ランタイム][安定性] `window.addEventListener("unhandledrejection")` の捕捉とユーザー向け復旧案内トースト整備 — 未着手
- [ ] T1347 [低][ランタイム][性能] Pyodide ロード中のスケルトン UI / フェーズ別ステータス表示（Pyodide 取得 → カーネル読込 → モデル準備）の改善 — 未着手
- [ ] T1348 [低][ランタイム][テスト] 仮想低メモリ環境（`deviceMemory=2/4/8` モック）でのモデル選択・配置自動判定の網羅テスト追加 — 未着手
- [ ] T1349 [低][ランタイム][安定性] ページ離脱時（`pagehide`）の Worker・GPU リソース・OPFS ハンドル確実クリーンアップ検証 — 未着手
- [ ] T1350 [低][ランタイム][ドキュメント] Worker 状態遷移・メモリ配置・フォールバック優先順の最新仕様を `docs/architecture.md` へ反映 — 未着手
- [ ] T1351 [高][翻訳][Python] Firefox Translations Marian 翻訳（`marian.py` / `translation.py` / `translating.py`）の英日・日英長文段落における文分割（`sentence_stream.py`）精度と改行・記号保持テスト拡充 — 未着手
- [ ] T1352 [高][翻訳][性能] 翻訳モデル（en-ja-3.0 / ja-en-3.0 / ja-en-3.1）のショートリスト（shortlist）適用有無による語彙射影速度・BLEU/出力品質回帰テスト追加 — 未着手
- [ ] T1353 [高][トークナイザ][Python] `src/python/convert/tokenizer.py` / `tokenizer_sp.py` / `gguf_tokenizer.py` の BPE / Unigram / WordPiece における特殊トークン分割防止（`added_tokens`）網羅テスト — 未着手
- [ ] T1354 [高][トークナイザ][Python] マルチバイト UTF-8 文字（日本語漢字・絵文字・結合文字・4 バイト文字）が複数バイトフォールバックトークンに跨る際のストリーミングデコード文字化け（`U+FFFD`）ゼロ保証テスト — 未着手
- [ ] T1355 [高][テンプレート][Python] `src/python/convert/template.py` の Jinja2 チャットテンプレート描画における主要 15 モデル族（Llama3/4, Qwen2.5/3/3.5, Gemma2/3/4, Phi3/4, Mistral, DeepSeek, LFM, PLaMo 等）のスナップショット回帰テスト拡充 — 未着手
- [ ] T1356 [中][テンプレート][セキュリティ] 悪意ある・無限ループを含むモデル同梱 `chat_template` Jinja2 文字列に対するサンドボックス実行・ループ回数上限防御テスト — 未着手
- [ ] T1357 [中][トークナイザ][Python] `src/python/engine/pretokenize.py` のプリトークン化正規表現（GPT-4 / Llama3 / Qwen2 / Gemma 正規表現）の Python `regex` 実行性能と ReDoS 耐性検証 — 未着手
- [ ] T1358 [中][トークナイザ][検証] `tests/runtime/tokenizer_json_check.py` の対象モデル族拡充と Hugging Face `tokenizers` 参照出力との 100% トークン ID 一致検証 — 未着手
- [ ] T1359 [中][翻訳][UI] 翻訳モードでの原文/訳文のリアルタイム逐次ストリーミング表示とワンタップコピー・言語反転（英↔日）UI のモバイル対応確認 — 未着手
- [ ] T1360 [中][翻訳][検証] `scripts/fetch_translations.py` のモデルチェックサム（SHA-256）検証・ミラー/リトライ処理・オフラインキャッシュ整合テスト拡充 — 未着手
- [ ] T1361 [中][トークナイザ][Python] SentencePiece Unigram トークナイザの Viterbi 最適分割と空白プレフィックス（`▁`）処理のエッジケーステスト拡充 — 未着手
- [ ] T1362 [中][トークナイザ][Python] 大規模語彙（256K）トークナイザの起動時ロード時間とメモリ使用量プロファイル・遅延初期化最適化 — 未着手
- [ ] T1363 [中][テンプレート][Python] Thinking / Reasoning モデル（Qwen3 `<think>`, DeepSeek `<think>`, Gemma 思考タグ）の思考ブロック分離パースと UI 折りたたみ表示の契約テスト強化 — 未着手
- [ ] T1364 [中][翻訳][Python] 翻訳エンジンでのコードブロック・URL・数式・Markdown 構文を保護したまま本文だけ翻訳するプリ/ポストフィルタ検討 — 未着手
- [ ] T1365 [中][トークナイザ][Python] チャットテンプレート内の `add_generation_prompt=True` と複数 EOS トークン（`eos_token_id` がリストのモデル）の停止判定網羅テスト — 未着手
- [ ] T1366 [中][翻訳][性能] Marian エンコーダ・デコーダのビームサーチ（beam=1 vs beam=4）速度・品質比較とモバイル既定値検証 — 未着手
- [ ] T1367 [中][トークナイザ][Python] Tiktoken 互換・Byte-level BPE・NFKC 正規化あり/なしのトークナイザ変換テストケース拡充 — 未着手
- [ ] T1368 [中][翻訳][安定性] 翻訳入力が空文字・記号のみ・超長文（50,000 文字超）の際のメモリ上限・分割バッチ処理とエラーハンドリング検証 — 未着手
- [ ] T1369 [低][翻訳][Python] Firefox Translations の追加言語ペア（中・韓・独・仏等）への拡張容易性評価と `fetch_translations.py` 設計整理 — 未着手
- [ ] T1370 [低][トークナイザ][テスト] ランダム Unicode ファジング（絵文字・RTL・サロゲート・結合文字）によるエンコード→デコード可逆性テスト追加 — 未着手
- [ ] T1371 [低][テンプレート][Python] カスタムシステムプロンプト空指定時・非対応モデル（システムロールなし Gemma 等）での安全なフォールバック合成テスト — 未着手
- [ ] T1372 [低][翻訳][UI] チャット画面での外部英語ドキュメント/応答に対するワンクリック日英翻訳連携の操作性確認 — 未着手
- [ ] T1373 [低][トークナイザ][Python] トークン数事前見積もり（`#context-meter` 入力中リアルタイム計測）のデバウンス最適化と長文入力時カクつき防止 — 未着手
- [ ] T1374 [低][テンプレート][Python] マルチモーダル（画像/音声/動画）プレースホルダを含むチャットテンプレートのモデル族別（Gemma3/4, Qwen2.5-VL, Llama4）整合テスト — 未着手
- [ ] T1375 [低][翻訳][テスト] 翻訳モデルと通常 LLM モデルを連続切替した際のメモリ解放・状態独立性結合テスト — 未着手
- [ ] T1376 [低][トークナイザ][ドキュメント] `docs/notes/learned/tokenizers.md` に最新モデル族（Gemma 4 / Llama 4 / Qwen 3.5 / PLaMo 3）のトークナイザ注意点を追記 — 未着手
- [ ] T1377 [低][テンプレート][UI] デバッグ・診断モードでの「実際にモデルへ渡された展開済みプロンプト文字列」プレビュー表示機能追加 — 未着手
- [ ] T1378 [低][トークナイザ][Python] 語彙デコード時の制御文字（` ` 等）サニタイズとログ出力安全性確認 — 未着手
- [ ] T1379 [低][翻訳][性能] 翻訳用 SentencePiece モデルのキャッシュ再利用と初回翻訳開始時間短縮 — 未着手
- [ ] T1380 [低][トークナイザ][保守] `src/python/convert/tokenizer.py` と `src/python/engine/tokenizer.py` の重複ロジック棚卸しと共通化 — 未着手
- [ ] T1381 [最優先][CI][検証] デプロイ済み最新サイトに対して `Browsers`（`.github/workflows/browsers.yml`）5 OS マトリクスを実行し `T978` モバイル UI・`mobile-overflow.ts` の全ブラウザ通過を確認 — 未着手
- [ ] T1382 [最優先][CI][品質] `tests/contracts/task-ledger-check.ts` の直近 20 コミット `T<num>` プレフィックス検査を `tests/suite/light.sh` のローカル・CI 事前チェックとして明確化し違反コミット混入を防止 — 未着手
- [ ] T1383 [高][CI][性能] `deploy.yml` と `tests.yml` の `models-v3-` キャッシュヒット時の実行時間（目標 < 4 分）とコールドキャッシュ時時間を計測・監視 — 未着手
- [ ] T1384 [高][CI][安定性] `tests.yml` の `naga-cli` ビルドキャッシュ（`.tmp/naga`）導入またはバイナリキャッシュ化で毎回の `rustup update` + `cargo install` 時間短縮 — 未着手
- [ ] T1385 [高][CI][カバレッジ] `scripts/coverage_report.py` の Python カバレッジラチェット下限を段階的に引き上げ（現状基準 +5% 目標）テストの薄い領域を底上げ — 未着手
- [ ] T1386 [高][CI][テスト] 144 コミットの最多変更テストファイル `tests/suite.sh` のパート分割・並列実行度最適化による CI 総所要時間短縮 — 未着手
- [ ] T1387 [高][CI][テスト] 66 コミットの `tests/contracts/contracts.test.ts` をドメイン別ファイルへ分割し障害箇所の局所化と並列化を実現 — 未着手
- [ ] T1388 [高][CI][安定性] 全 15 ワークフロー（`bench.yml`, `browsers.yml`, `catalog-links.yml`, `coi.yml`, `deploy.yml`, `draft.yml`, `fetch.yml`, `gguf.yml`, `gpu-prompt.yml`, `models.yml`, `preview.yml`, `quant-quality.yml`, `slow.yml`, `tests.yml`, `threads.yml`）の権限最小化・タイムアウト明示・リトライ統一監査 — 未着手
- [ ] T1389 [高][CI][安定性] GitHub Pages デプロイリトライ（`T652` の `again` ジョブ）およびデプロイ後のライブ HTTP 200・最新バンドルハッシュ自動スモーク検証ステップ追加 — 未着手
- [ ] T1390 [中][CI][テスト] Playwright ブラウザテスト（`tests/browser/`）のフレーク率計測と失敗時トレース・スクリーンショット・コンソールログ自動アーティファクト保存 — 未着手
- [ ] T1391 [中][CI][テスト] `tests/checks/workflows-check.ts` と `scripts/ci/check_workflows.py` の重複検証ロジックを整理し Python 正本へ統合 — 未着手
- [ ] T1392 [中][CI][テスト] `tests.yml` の夜間フルスイート（`full=true`, `updated=true`）実行結果の連続成功確認と所要時間プロファイル記録 — 未着手
- [ ] T1393 [中][CI][安定性] Hugging Face 依存ワークフロー（`fetch.yml`, `gguf.yml`, `models.yml`, `catalog-links.yml`）の 429/503 指数バックオフ統一とミラーフォールバック検証 — 未着手
- [ ] T1394 [中][CI][テスト] ARM64 ランナー（`ubuntu-24.04-arm`）での `tests.yml` 実行テストと x86_64 との数値一致・速度比較確認 — 未着手
- [ ] T1395 [中][CI][テスト] Node.js / Python / Pyodide / Playwright の最新バージョン追従時に破壊的変更を早期検知する週次カナリア確認手順整備 — 未着手
- [ ] T1396 [中][CI][テスト] `tests/gpu/gpu-check.ts` および `tests/gpu-check/` 配下の GPU テスト群における SwiftShader / Dawn 間の挙動差整理 — 未着手
- [ ] T1397 [中][CI][テスト] `tests/page/page-27b.ts` 等の大型モデルページテストのメモリ使用量監視とタイムアウト調整 — 未着手
- [ ] T1398 [中][CI][テスト] `tests/runtime/thread-search-check.ts` のスレッド数探索ロジックに対するモック時間注入による決定論的テスト化 — 未着手
- [ ] T1399 [中][CI][テスト] Python ユニットテスト（`tests/unit/`）の実行時間上位 10 テストを特定し、不要なモデル生成・ディスク I/O を高速化 — 未着手
- [ ] T1400 [中][CI][セキュリティ] 依存パッケージの脆弱性・サプライチェーン監査（`npm audit` / `pip-audit` 相当の非ブロッキング週次レポート）ワークフロー検討 — 未着手
- [ ] T1401 [低][CI][テスト] `preview.yml`（プレビュースクリーンショット生成）にモバイル `375×667` / `375×300` と Android `412×915` のビジュアル回帰スナップショットを追加 — 未着手
- [ ] T1402 [低][CI][テスト] `coi.yml`（Cross-Origin Isolation 検証）で COOP/COEP ヘッダおよび `SharedArrayBuffer` 有効性のライブサイト監視を維持・拡充 — 未着手
- [ ] T1403 [低][CI][テスト] `slow.yml`・`threads.yml`・`draft.yml` の実行結果を Markdown サマリ表で比較しやすい形式へ統一 — 未着手
- [ ] T1404 [低][CI][ツール] `tests/checks/ci.ts` のワークフロー起動・ログ取得・失敗要約 CLI のエラーハンドリング改善 — 未着手
- [ ] T1405 [低][CI][テスト] `tests/unit/test_docs_links.py` にアンカー（`#heading`）実在チェックと外部リンク形式チェックを追加 — 未着手
- [ ] T1406 [低][CI][テスト] `tests/unit/test_python_ts_boundary.py` のエラーメッセージに分類追加すべきファイルパスと推奨 Layer 候補を出力 — 未着手
- [ ] T1407 [低][CI][性能] `docs/notes/ci-optimization-t918.md` に `models-v3-` キャッシュと `naga` 最適化の実測結果を追記 — 未着手
- [ ] T1408 [低][CI][テスト] ローカル環境向けワンコマンド事前検証スクリプト（`types` + `silent-check` + `workflows-check` + `ledger` + `validate_wgsl` + `build` + `dist-check`）整備 — 未着手
- [ ] T1409 [低][CI][テスト] `tests/smoke.ts` のテスト対象に最新の量子化・モデル形式（Q4_K / ternary / binary / RWKV-7 ダミー）を軽量追加 — 未着手
- [ ] T1410 [低][CI][安定性] CI キャッシュ総容量（GitHub Actions 10 GiB 上限）の圧迫防止のため旧 `models-v1-` / `models-v2-` キャッシュ自動掃除手順を確認 — 未着手
- [ ] T1411 [高][品質][型安全] `npm run types` の `CAST_MOST = 59` キャスト数を段階的に削減し型ガード関数へ置換（目標 40 以下） — 未着手
- [ ] T1412 [高][品質][型安全] `npm run types` の非 null アサーション（`!`）47 箇所を棚卸しし、DOM 要素や配列アクセスでの実行時 `TypeError` リスクを解消（目標 25 以下） — 未着手
- [ ] T1413 [高][品質][例外] `tests/checks/silent-check.ts` の `SILENT` 許容表に登録されている 45 ファイル 106 箇所のサイレント `catch` を監査し、不要な握りつぶしを構造化警告（`told(error)`）へ移行 — 未着手
- [ ] T1414 [高][Python優先][整理] `scripts/` に残存する Python/TS 重複スクリプト群（`build_wgsl.{py,ts}`, `build_catalog_split.{py,ts}`, `check_hf_links.{py,ts}`, `verify_catalog.{py,ts}`）の完全一本化完了と TS 側削除 — 未着手
- [ ] T1415 [高][Python優先][境界] `docs/notes/python-ts-boundary.md` の Layer 2（将来 Python 化候補）TS ファイル群を再棚卸しし、非ホットパス制御ロジックの Python 移行優先順を更新 — 未着手
- [ ] T1416 [中][品質][静的解析] Biome 設定（フォーマット・リントルール）の厳格化と未使用エクスポート・デッドコード自動検出の導入 — 未着手
- [ ] T1417 [中][品質][型安全] `src/runtime/contracts/` 配下の全 Worker/GPU/Page 間契約型にランタイム不変条件テストを追加 — 未着手
- [ ] T1418 [中][品質][例外] `src/runtime/failure.ts` のエラー分類体系（ネットワーク / OPFS / WebGPU / WASM / OOM / ユーザー中断 / 変換エラー）の網羅性確認と i18n 対応 — 未着手
- [ ] T1419 [中][品質][Python] `pyright` strict モードにおける `type: ignore` コメントの全数棚卸しと削減 — 未着手
- [ ] T1420 [中][品質][保守] `src/page/dom.ts` の型安全要素ルックアップヘルパを拡張し、ID タイポをビルド・契約テストで即座に検出する仕組み強化 — 未着手
- [ ] T1421 [中][品質][保守] `src/page/main.ts` と `src/page/first.ts` / `opening.ts` の初期化順序依存を整理し、初期化失敗時の部分表示耐性を高める — 未着手
- [ ] T1422 [中][品質][保守] `src/page/fields.ts` / `parameters.ts` / `lines.ts` / `list.ts` の小さな DOM グルー群の責務境界整理とテスト補完 — 未着手
- [ ] T1423 [中][品質][保守] `src/page/choose.ts` / `choosing.ts` / `model.ts` / `picker-state.ts` のモデル選択状態管理を単一ソース（Preact Signals 等）へ整理 — 未着手
- [ ] T1424 [中][品質][保守] `src/page/remaining.ts` / `heard.ts` / `answer.ts` / `draw.ts` の応答描画パイプラインのデータフロー整理 — 未着手
- [ ] T1425 [中][品質][保守] `src/page/repository.ts` / `address.ts` の URL パラメータ（`?model=`, `?run=`, `?prompt=` 等）パース・バリデーションとセキュリティ監査 — 未着手
- [ ] T1426 [低][品質][型安全] `tsconfig.*.json` 4 設定（`page`, `worker`, `sw`, `tests`）の共通厳格オプション（`noUncheckedIndexedAccess` 等）の段階的有効化検討 — 未着手
- [ ] T1427 [低][品質][テスト] `tests/types.ts` のアンビエント名リスト（現在 58 個）の定期棚卸しと不要エントリ削除 — 未着手
- [ ] T1428 [低][品質][保守] 循環依存チェック（`T967`）を TypeScript モジュール群（`src/page/`, `src/runtime/`）にも横展開 — 未着手
- [ ] T1429 [低][品質][保守] イベントリスナー登録（`addEventListener`）に対する `AbortController` / `cleanup` 管理とリーク監査 — 未着手
- [ ] T1430 [低][品質][保守] `window.setTimeout` / `setInterval` のタイマー管理棚卸しとキャンセル漏れチェック — 未着手
- [ ] T1431 [低][品質][Python] `src/python/` 全体の公開 API（`__all__`）整理と内部プライベート関数命名の一貫性向上 — 未着手
- [ ] T1432 [低][品質][保守] CSS カスタムプロパティ（`src/styles/tokens.css`）の未定義参照・スペルミスを検出する静的チェッカ追加 — 未着手
- [ ] T1433 [低][品質][保守] HTML `id` 属性と JS/CSS 参照の相互整合チェック（`page-parts-check` 拡張）で孤児 ID や参照切れを検出 — 未着手
- [ ] T1434 [低][品質][保守] `package.json` の devDependencies 棚卸しと未使用パッケージ削除（常に最新非固定方針維持） — 未着手
- [ ] T1435 [低][品質][ドキュメント] コーディング規約・境界ルール・検証ゲート一覧を `AGENTS.md` と `docs/agents/` 間で重複なく最新同期 — 未着手
- [ ] T1436 [高][ベンチマーク][保守] 607 行の `src/runtime/benchmark/sections.ts` と 595 行の `nextgen.ts` をセクション定義・実行ランナー・結果整形へ分割 — 未着手
- [ ] T1437 [高][ベンチマーク][品質] `/benchmark/?run=quick` の低 RAM モバイル端末（iPhone SE / Android 8GB / Chromebook 4GB）における完走率・ピークメモリ検証 — 未着手
- [ ] T1438 [高][ベンチマーク][Python] `scripts/summarize_benchmarks.py` および `scripts/build_benchmark_tables.py` に Android Xiaomi 13T Pro・Windows・macOS 実測 JSON の自動比較表生成を追加 — 未着手
- [ ] T1439 [高][診断][UI] `src/page/diagnostics.ts` の診断パネルに「WebGPU 機能一覧・WASM64/Relaxed SIMD 判定・OPFS 容量・COI 状態・直近エラー履歴」のワンクリックコピー機能強化 — 未着手
- [ ] T1440 [中][判定][/decide/] `src/page/decide.tsx` / `decide-runtime.ts` の端末能力自動判定ページにモバイル向け推奨モデル・量子化・推定速度表示の精度検証を追加 — 未着手
- [ ] T1441 [中][ベンチマーク][GPU] `src/runtime/benchmark/gpu/` 配下（`ceilings.ts`, `generate.ts`, `layer.ts`, `matvec.ts`, `prompt.ts`, `ternary.ts`, `nan.ts`）の計測結果 JSON スキーマ統一と契約テスト — 未着手
- [ ] T1442 [中][ベンチマーク][精度] `src/runtime/benchmark/gpu/check.ts` / `layercheck.ts` / `generatecheck.ts` の最大絶対誤差・相対誤差・コサイン類似度しきい値の一元管理 — 未着手
- [ ] T1443 [中][ベンチマーク][UI] `/benchmark/` ページでの計測途中キャンセル・セクション単位の再実行・結果 JSON ダウンロード/クリップボードコピー改善 — 未着手
- [ ] T1444 [中][ベンチマーク][性能] 計測ノイズ（初回 JIT ウォームアップ・バックグラウンド GC）を排除するためのウォームアップ反復回数と中央値/IQR 統計出力の標準化 — 未着手
- [ ] T1445 [中][ベンチマーク][メモリ] `src/runtime/benchmark/memory.ts` と `storage.ts` の計測項目に OPFS 読込速度（MB/s）・モデル切替コールドスタート時間（ms）を追加 — 未着手
- [ ] T1446 [中][ベンチマーク][Python] `src/python/engine/benchmark_check.py` / `benchmark_report.py` の回帰判定（前回比 -10% 以上の速度劣化警告）ロジック拡充 — 未着手
- [ ] T1447 [中][ベンチマーク][可視化] `/benchmark/` ページに CPU vs WebGPU / 量子化形式別の速度・メモリ棒グラフ（軽量インライン SVG）表示を追加 — 未着手
- [ ] T1448 [中][判定][/decide/] `/decide/` から推奨モデルを選択してメインチャット画面へ直接遷移（`?model=...`）するディープリンク導線整備 — 未着手
- [ ] T1449 [中][観測性][UI] チャット画面 `#load-stats` 詳細パネルに TTFT・prefill tok/s・decode tok/s・使用バックエンド（CPU SIMD / WebGPU subgroups/dp4a）・推定メモリを表示 — 未着手
- [ ] T1450 [中][ベンチマーク][CI] `.github/workflows/bench.yml` の結果を時系列比較しやすい形式へアーカイブし速度推移を追跡可能にする — 未着手
- [ ] T1451 [低][ベンチマーク][テスト] `tests/bench/profile-convert.ts` / `six-bench.ts` / `ternary-bench.ts` / `tile-bench.ts` の引数インターフェースと JSON 出力形式統一 — 未着手
- [ ] T1452 [低][ベンチマーク][GPU] WebGPU パイプラインコンパイル時間（`T951.2.3`）を `/benchmark/?run=quick` サマリへ常時出力しモバイルコールドスタートを追跡 — 未着手
- [ ] T1453 [低][診断][Python] `src/python/engine/support_report.py` にブラウザ UA・GPU アダプタ・直近 10 件の内部イベントタイムライン出力を追加 — 未着手
- [ ] T1454 [低][ベンチマーク][保守] `src/runtime/benchmark/madeup.ts` のダミーモデル生成を `src/python/engine/` 側の事実表と同期し構成ドリフトを防止 — 未着手
- [ ] T1455 [低][ベンチマーク][保守] `src/runtime/benchmark/reader.ts` / `waiter.ts` のタイムアウト・進捗レポート処理の単体テスト追加 — 未着手
- [ ] T1456 [低][判定][テスト] `/decide/` ページの主要端末プロファイル（iPhone SE / Android 8GB / Desktop NVIDIA / Safari / Firefox）モック E2E テスト追加 — 未着手
- [ ] T1457 [低][観測性][UI] 初回推論完了時に「この端末では WebGPU が有効です / CPU 並列で動作中です」の簡潔な 1 行ヒント表示 — 未着手
- [ ] T1458 [低][ベンチマーク][ドキュメント] `docs/notes/benchmarks/README.md` に Android / Windows / macOS 実機計測手順と提出 JSON フォーマット仕様を整備 — 未着手
- [ ] T1459 [低][ベンチマーク][検証] ベンチマーク実行中のバッテリー/サーマル低下による後半スコア劣化を検知するドリフト警告指標を追加 — 未着手
- [ ] T1460 [低][観測性][テスト] 診断レポート出力が 100% オフライン（外部送信ゼロ）で完結することのプライバシー契約テスト追加 — 未着手
- [ ] T1461 [高][a11y][UI] WCAG 2.1 AA 準拠監査（コントラスト比・フォーカスリング視認性・キーボードのみで全操作完結）をライト/ダーク両テーマとモバイル/デスクトップ双方で実施・自動テスト強化 — 未着手
- [ ] T1462 [高][a11y][UI] ストリーミング応答領域（`#chat`）とステータス領域（`#status`）の `aria-live="polite"` / `aria-busy` 制御最適化（スクリーンリーダー読み上げ過密防止） — 未着手
- [ ] T1463 [高][i18n][UI] `src/page/i18n.ts` の全 UI 文言（`T978` 添付シート・モバイルラベル・エラーメッセージ含む）の日英翻訳キー 100% カバレッジ自動検査テスト追加 — 未着手
- [ ] T1464 [高][セキュリティ][Markdown] `src/page/markdown.ts` / `markdown-enhance.ts` の DOMPurify 設定と KaTeX / Shiki レンダリング出力に対する XSS ペイロード回帰テスト拡充 — 未着手
- [ ] T1465 [中][UX][Markdown] ストリーミング中の未閉鎖コードフェンス（```` ``` ````）や未閉鎖数式（`$$`）のちらつき・レイアウト跳ね抑制と完了時ハイライト適用最適化 — 未着手
- [ ] T1466 [中][UX][履歴] `HistoryDrawer.tsx` の会話履歴全文検索・ピン留め・タイトル自動生成/手動編集・一括削除機能の操作性検証とテスト拡充 — 未着手
- [ ] T1467 [中][UX][ブランチ] `src/page/branches.ts` の会話ツリー分岐構造（Edit & branch / Regenerate）の可視化改善と分岐削除・ブランチ名メモ機能検討 — 未着手
- [ ] T1468 [中][UX][ピッカー] `ModelPicker.tsx` / `ModelCard.tsx` / `ModelDetails.tsx` / `ModelPickerFilters.tsx` の検索応答性向上（237 モデル即時フィルタ）とキーボード上下選択対応 — 未着手
- [ ] T1469 [中][UX][設定] 設定パネル（`src/page/settings.ts`）のパラメータ変更時（temperature / top-p / max_tokens / system prompt）の即時バリデーションと「既定に戻す」ボタン整備 — 未着手
- [ ] T1470 [中][UX][Markdown] チャット応答の「Markdown としてコピー」「プレーンテキストとしてコピー」「会話全体を Markdown エクスポート」機能の単体・E2E 検証 — 未着手
- [ ] T1471 [中][a11y][UI] モーダル・ボトムシート（`#settings`, `#attach-sheet`, `ModelPicker`, `HistoryDrawer`）展開時のフォーカストラップと `Escape` 閉鎖・元トリガーへのフォーカス復帰統一テスト — 未着手
- [ ] T1472 [中][a11y][UI] `prefers-reduced-motion: reduce` 設定時に全アニメーション・ローディングパルス・スムーススクロールを抑制する CSS ルール監査 — 未着手
- [ ] T1473 [中][i18n][UI] 数値・日時・バイトサイズ（`MiB` / `GiB`）・トークン速度のロケール別フォーマット（`Intl.NumberFormat`）統一 — 未着手
- [ ] T1474 [低][UX][ショートカット] デスクトップ向けキーボードショートカット一覧ヘルプ（`?` または設定内）整備（新規チャット・履歴開閉・モデル選択・生成停止・直前メッセージ再編集） — 未着手
- [ ] T1475 [低][UX][Markdown] Mermaid 図・SVG ブロックの安全なプレビュー（DOMPurify 隔離下での簡易表示またはコードコピー導線）検討 — 未着手
- [ ] T1476 [低][UX][ピッカー] 最近使ったモデル・お気に入りモデルのピッカー最上部ピン留め機能と永続化テスト — 未着手
- [ ] T1477 [低][a11y][UI] 高コントラストモード（`forced-colors: active`）でのボタン境界・選択状態・プログレスバー視認性検証 — 未着手
- [ ] T1478 [低][UX][ウェルカム] 初回訪問時の空チャット画面（`.intro`）にモデル別サンプルプロンプトチップ（1 タップ入力）を配置し初回体験を改善 — 未着手
- [ ] T1479 [低][i18n][保守] 未使用の翻訳キーを自動検出するスクリプトを CI 契約テストへ追加 — 未着手
- [ ] T1480 [低][UX][印刷] 会話ログの印刷用スタイルシート（`@media print`）整備（ヘッダー/コンポーザー非表示・コード折り返し） — 未着手
- [ ] T1481 [高][CLI][Python] 637 行に肥大化した `src/pyodide_llm/cli.py` をサブコマンド別（`run` / `convert` / `serve` / `bench` / `catalog`）モジュールへ分割し CLI 結合テスト拡充 — 未着手
- [ ] T1482 [高][埋め込み][セキュリティ] `src/page/embed-element.ts` / `embed-bridge.ts` の `<pyodide-llm>` Web Component・iframe `postMessage` におけるオリジン検証（`event.origin`）と CSP 互換性テスト強化 — 未着手
- [ ] T1483 [中][外部連携][API] `src/page/openai-client.ts` の外部 OpenAI 互換エンドポイント（Ollama / llama.cpp server / vLLM）接続時の CORS・タイムアウト・ストリーミング中断エラー処理検証 — 未着手
- [ ] T1484 [中][埋め込み][テスト] `vite.embed.config.ts` ビルド成果物の実ブラウザ埋め込みスモークテスト（Shadow DOM スタイル隔離・イベント送受信）を CI に追加 — 未着手
- [ ] T1485 [中][CLI][Python] `pyproject.toml` のホイールビルド・インストール（Python 3.12〜3.14）とエントリポイント `pyodide-llm --help` / `--version` 検証を `tests.yml` で継続保証 — 未着手
- [ ] T1486 [中][ライセンス][コンプライアンス] 59 コミットの `src/models/licenses.ts` と `catalog/models.json`・`translations/LICENSE.txt`・`tiny-lm.LICENSE.txt` のライセンス表記完全一致自動監査強化 — 未着手
- [ ] T1487 [中][埋め込み][ドキュメント] 埋め込み Web Component（`<pyodide-llm>`）の属性一覧・イベント仕様・最小 HTML サンプル・CSP 設定例をドキュメント化 — 未着手
- [ ] T1488 [低][CLI][Python] `scripts/serve_dist.py` の COOP/COEP ヘッダ付与・MIME タイプ（`.wasm`, `.wgsl`, `.zip`）・ポート競合時自動フォールバックテスト追加 — 未着手
- [ ] T1489 [低][外部連携][API] OpenAI 互換モード時の API キー非永続（セッションメモリ限定）オプションとクリア操作のセキュリティテスト — 未着手
- [ ] T1490 [低][埋め込み][性能] 埋め込みコンポーネントの遅延ブート（`IntersectionObserver` で画面内に入った時のみ Worker/Pyodide 初期化）オプション検討 — 未着手
- [ ] T1491 [低][CLI][Python] CLI からのモデル一覧検索・ローカル GGUF クイック推論・JSON 出力モードの使い勝手改善 — 未着手
- [ ] T1492 [低][ライセンス][自動化] 新規モデルをカタログへ追加する際にライセンス種別・帰属テキスト未記入をブロックする `verify_catalog.py` ゲート強化 — 未着手
- [ ] T1493 [中][ドキュメント][保守] 48 コミットの `docs/architecture.md` と 86 コミットの `README.md` を現行構成（5 分割 Python ZIP・21 `.wgsl`・21 WASM・237 カタログ・モバイル UI）へ全面最新化 — 未着手
- [ ] T1494 [中][ドキュメント][保守] `docs/notes/adding/*.md`（全 15 ガイド: architecture, dtype, family, kernel, shaders, sampling 等）のコードパス参照実在チェックを `test_docs_links.py` へ追加 — 未着手
- [ ] T1495 [中][ドキュメント][自動化] `scripts/gen_changelog.py` の変更履歴自動生成にカテゴリ別サマリ統計・破壊的変更ハイライト・月次マイルストーン索引を追加 — 未着手
- [ ] T1496 [中][開発体験][分析] 全コミット履歴のファイル変更頻度・障害再発箇所・テスト失敗傾向を定期集計してホットスポットレポートを出力する Python 分析スクリプト作成 — 未着手
- [ ] T1497 [低][ドキュメント][開発環境] `docs/notes/dev-setup.md` に最新 Node 26・Python 3.12〜3.14・`naga-cli 31.0.1`・Playwright セットアップ手順を反映 — 未着手
- [ ] T1498 [低][ドキュメント][実機] `docs/notes/owner-devices.md` に Android Xiaomi 13T Pro・iPhone SE・Windows・macOS・Chromebook の最新動作確認マトリクスと既知制限を同期 — 未着手
- [ ] T1499 [終盤][品質][統合検証] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench` 等）の一斉グリーン確認と残存課題棚卸し — 未着手
- [ ] T1500 [終盤][マイルストーン][総合監査] T1500 マイルストーン総合監査（Python 優先境界・バンドル 45kB 予算・WGSL `naga` ゼロエラー・WASM64 予算・モバイル iOS/Android 実機 UX・全 CI 成功の最終認定と次期ロードマップ策定） — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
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

### T942 [高][実機][検証] ターゲット全実機マトリクス検証（Android Xiaomi 13T Pro・Windows NVIDIA・Firefox/Edge・macOS Safari・ARM Chromebook） — 状態: **未着手**
- 背景: `docs/notes/owner-devices.md` のターゲット 6 端末のうち最新実機確認を終えたのは iPhone Safari（`T876`）のみ。最優先ターゲットの Android（Xiaomi 13T Pro）を含む残 5 環境の最新実測と固有制約の回帰確認を計画的に進める。

#### T942.1 [高][実機] Android（Xiaomi 13T Pro / Chrome）最優先ターゲットの最新実測と `deviceMemory=8` 境界検証 — 状態: **未着手**
##### T942.1.1 [高][実機] `?run=standard`・`?run=quick` を Xiaomi 13T Pro Chrome で実行し USB `chrome://inspect` ログと計測 JSON を採取 — 状態: **未着手**
##### T942.1.2 [高][実機] 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の実機メモリ挙動を確認 — 状態: **未着手**
##### T942.1.3 [高][記録] 実測結果を `docs/notes/benchmarks/` へアーカイブし `docs/notes/owner-devices.md` を更新 — 状態: **未着手**

#### T942.2 [中][実機] デスクトップ環境（Windows NVIDIA Chrome・Firefox・Edge）の大型モデル＆クロスブラウザ検証 — 状態: **未着手**
##### T942.2.1 [中][実機] Windows NVIDIA Chrome で 7B〜27B 動作・Direct3D f32→f16 0 方向丸め検算・`timestamp-query` 65.5 µs 計測を確認 — 状態: **未着手**
##### T942.2.2 [中][実機] Windows Firefox / Edge で 64-bit WASM・`Atomics.wait` 同期・OPFS 独立保存の回帰を検証 — 状態: **未着手**
##### T942.2.3 [中][記録] デスクトップ 3 ブラウザの計測 JSON と互換差を `docs/notes/benchmarks/` へ保存 — 状態: **未着手**

#### T942.3 [中][実機] macOS Safari（64-bit WASM）・ARM Chromebook（`deviceMemory=4`）の実機検証 — 状態: **未着手**
##### T942.3.1 [中][実機] macOS Safari で 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM・WebGPU 挙動を確認 — 状態: **未着手**
##### T942.3.2 [中][実機] ARM Chromebook（`deviceMemory=4`）で int6 自動選択・GPU 単独配置を検証 — 状態: **未着手**
##### T942.3.3 [中][記録] macOS Safari・ARM Chromebook 実測 JSON を `docs/notes/benchmarks/` へアーカイブ — 状態: **未着手**

### T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 状態: **進行中**
- 背景: 現行の WebGPU パイプライン生成は個別に `layout: "auto"` を用いており、`createPipelineLayout` の共有や `createComputePipelineAsync` の並列化による初回モデル起動・シェーダコンパイル時間短縮の余地がある。

#### T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 状態: **完了**
##### T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T972.2` 連携）で整理 — 状態: **完了**
##### T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 状態: **完了**
##### T951.1.3 [低][WebGPU] 個別シェーダのバインドグループ番号整合と `layout: "auto"` 残存箇所の棚卸しを完了 — 状態: **完了**

#### T951.2 [低][WebGPU] `createComputePipelineAsync` 並列コンパイルと初期化時間計測 — 状態: **完了**
##### T951.2.1 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキュー（同時実行数上限付き）を実装 — 状態: **完了**
##### T951.2.2 [低][WebGPU] コンパイル失敗時の部分エラー報告と CPU フォールバック整合を実装 — 状態: **完了**
##### T951.2.3 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 状態: **完了**

#### T951.3 [低][CI][実機] パイプライン共有の数値一致とコールドスタート短縮実測 — 状態: **進行中**
##### T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 状態: **未着手**
##### T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 状態: **完了**
##### T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 状態: **未着手**

### T979 [最優先][UI][Android] Android Chrome（Xiaomi 13T Pro）での `T978` モバイル UI・`MutationObserver` 修正後の実機動作・メモリ・フレームレート検証 — 状態: **未着手**
- 背景: `dbe7c86b` で `src/page/mobile-ui.ts` の無限ループを解消したが、Xiaomi 13T Pro 実機 Chrome でのタップ応答・スクロール・WebGPU 推論並行動作の最終確認が未実施。

### T980 [最優先][UI][テスト] モバイル UI の `MutationObserver` 発火回数上限・無限再入防止を Playwright ブラウザ E2E で自動検証するゲート追加 — 状態: **未着手**
- 背景: `dbe7c86b` の Android フリーズは静的テストをすり抜けた。`tests/browser/mobile-overflow.ts` にメインスレッド静止確認（`requestAnimationFrame` 間隔と DOM 変更回数上限）を追加する。

### T981 [高][UI][モバイル] `#attach-sheet` ポップオーバーの画面端クランプ・Android Chrome ソフトキーボード開閉時の再配置ロジック強化 — 状態: **未着手**
- 背景: `src/page/mobile-ui.ts` の `beforetoggle` は `rect.left` をそのまま設定しており、横幅狭小端末や RTL・横向き表示で右端見切れが起き得る。

### T982 [高][UI][モバイル] Popover API 未対応ブラウザ向け `#attach-sheet` フォールバック表示・Escape キー閉鎖・外側タップ閉鎖の保証 — 状態: **未着手**
- 背景: 古い Safari / WebView では `showPopover` / `:popover-open` が未実装または部分対応のため、`data-open` ベースの代替開閉パスと契約テストを整備する。

### T983 [高][UI][モバイル] Android Chrome の `interactive-widget=resizes-content` メタ指定と `visualViewport` 同期の競合検証・最適化 — 状態: **未着手**
- 背景: Android Chrome と iOS Safari でソフトキーボード表示時の `100dvh` と `visualViewport.height` の挙動差があり、二重縮小やフッター浮きを防ぐ検証が必要。

### T984 [高][UI][モバイル] iOS Safari・Android Chrome での日本語 IME 変換中（`isComposing` / `keyCode === 229`）Enter 誤送信防止の完全テスト化 — 状態: **未着手**
- 背景: `src/page/composer.ts` の IME 確定時送信誤爆を防ぐ単体・ブラウザテストを追加し、モバイル日本語入力の UX 回帰を防ぐ。

### T985 [高][UI][モバイル] 狭小画面（320px〜375px）横向き（ランドスケープ `667×375`）表示時のヘッダー・フッター圧縮レイアウト最適化 — 状態: **未着手**
- 背景: `T978` は縦向き `375×667` / `375×300` を検証済みだが、横向き表示時の `body.keyboard-open` 誤判定とチャット領域圧迫を解消する。

### T986 [高][UI][モバイル] モバイル版 `#settings` シートおよび `#history-drawer` の背面スクロールロック（`overscroll-behavior: contain`）とスワイプ閉じ対応 — 状態: **未着手**
- 背景: iOS Safari / Android Chrome でドロワー展開中に背面の `#chat` がスクロールしてしまうラバーバンド現象を防ぐ。

### T987 [中][UI][CSS] 976 行に肥大化した `src/styles/chat.css` をベース・ヘッダー・チャット本文・コンポーザー・モバイル・ドロワー単位へモジュール分割 — 状態: **未着手**
- 背景: `src/styles/chat.css` はリポジトリ内 2 番目の巨大ファイル（976 行）で変更衝突が頻発している。Vite CSS import で責務分割し保守性を高める。

### T988 [中][UI][モバイル] Android Chrome での `input[type=file]` 起動後に `#attach-sheet` フォーカス復帰がソフトキーボードを誤起動しないよう制御 — 状態: **未着手**
- 背景: `src/page/mobile-ui.ts` の `toggle` イベントで閉鎖時に `trigger.focus()` しているが、ファイル選択キャンセル時のスクロール跳ね・フォーカス挙動を検証する。

### T989 [中][UI][モバイル] 狭小幅で 1 行省略表示された `#status` をタップした際の `#load-stats` 詳細ポップオーバーのアクセシブル展開と外側タップ閉鎖 — 状態: **未着手**
- 背景: `T978.2.1` で `#status` を 1 行化したが、ロード進捗・トークン速度・バックエンド詳細をモバイルで素早く確認できるトグル導線を磨く。

### T990 [中][UI][モバイル] モバイルでの長文コードブロック横スクロールとコピー操作ボタンの常時視認性（`position: sticky`）確保 — 状態: **未着手**
- 背景: 375px 幅ではコードブロック内のコピーボタンが横スクロールで見切れるため、右端固定と最小 36px タップ領域を保証する。

### T991 [中][UI][モバイル] モバイルでの KaTeX ディスプレイ数式（`.katex-display`）の横溢れ防止とスムーズ横スクロール対応 — 状態: **未着手**
- 背景: 長い数式が `#chat` 全体の横幅を押し広げ `scrollWidth > clientWidth` になるのを防ぐ CSS 制約とテストを追加する。

### T992 [中][UI][モバイル] モバイルでの Markdown テーブルのレスポンシブ横スクロールラッパー自動付与とセル折り返し調整 — 状態: **未着手**
- 背景: 幅広テーブルが狭小画面のバブル枠を突き破るのを防ぎ、`src/page/markdown.ts` でスクロール可能コンテナを標準付与する。

### T993 [中][UI][モバイル] ストリーミング生成中の自動追従スクロール（auto-scroll）とユーザー手動上スクロール時の追従一時停止・最下部ジャンプボタン追加 — 状態: **未着手**
- 背景: モバイルの狭い表示領域で出力読み返し中に強制最下部スクロールされるストレスを解消する。

### T994 [中][UI][モバイル] 生成中の「停止」ボタンと送信ボタンの誤タップ防止・触覚フィードバック代替（押下アニメーション・明確な状態色切替） — 状態: **未着手**
- 背景: `#run` ボタンが送信と停止を兼ねるため、狭小画面での誤タップ防止と状態遷移の明瞭化を行う。

### T995 [中][UI][モバイル] モバイル添付チップ行（`#rag-bar` / `#audio-attach-bar` / `#vision`）の横並びスクロール・個別削除ボタンの 36px タップ領域保証 — 状態: **未着手**
- 背景: 複数ドキュメント・音声・画像を同時添付した際にチップ行が縦に積み上がってチャット領域を圧迫するのを防ぐ。

### T996 [中][UI][モバイル] `#branch-bar` の狭小画面コンパクト表示時のタッチ操作性確認とスワイプ/タップでのブランチ切替 UX 改善 — 状態: **未着手**
- 背景: 複数ブランチ存在時に `< 1 / 3 >` ボタンが狭く誤押ししやすいため、タップ領域と視覚的フィードバックを整える。

### T997 [中][UI][モバイル] モバイルでのモデルピッカー（`ModelPicker.tsx`）のフィルタチップ横スクロール化と 1 画面表示件数の最適化 — 状態: **未着手**
- 背景: `src/styles/picker/` のフィルタ群が狭小画面で縦に長く折り返されモデル一覧に到達しにくい問題を解消する。

### T998 [中][UI][モバイル] モバイル端末の画面回転（縦↔横）時の `#chat` スクロール位置保持と `--app-height` 再計算のデバウンス安定化 — 状態: **未着手**
- 背景: 画面回転直後に `visualViewport` が複数回発火してレイアウトがちらつくのを抑える。

### T999 [中][UI][モバイル] ノッチ・Dynamic Island・ホームインジケータ端末での `env(safe-area-inset-left/right)` 横向き対応 — 状態: **未着手**
- 背景: `T978.3.2` で上下セーフエリアに対応したが、横向き時の左右セーフエリア余白が未反映。

### T1000 [中][UI][モバイル] モバイルでのテキスト選択・コピー時の長押しメニューとカスタムタッチハンドラの競合解消 — 状態: **未着手**
- 背景: チャット応答の一部を長押し選択したい際に意図しないスクロールやボタンフォーカスが割り込まないことを確認する。

### T1001 [中][UI][モバイル] ダークモード・ライトモード自動追従（`prefers-color-scheme`）と手動テーマ切替時の `meta[name=theme-color]` 動的更新 — 状態: **未着手**
- 背景: iOS Safari / Android Chrome のアドレスバー色がコンテンツテーマと調和するよう `theme-color` を同期する。

### T1002 [中][UI][モバイル] モバイルでのローカルフォルダ読み込み不可環境（`showDirectoryPicker` 非対応）時の UI 非表示・代替案内メッセージ整備 — 状態: **未着手**
- 背景: Android Chrome や iOS Safari では File System Access API のディレクトリ選択が非対応のため、混乱を招くボタンを適切に隠し代替導線を示す。

### T1003 [中][UI][モバイル] モバイル回線（`navigator.connection.saveData` / `effectiveType`）検知時の大容量モデルダウンロード前警告ダイアログ追加 — 状態: **未着手**
- 背景: 数百 MiB〜数 GiB のモデルをモバイル回線で誤って取得する事故を防ぐため、確認ステップを設ける。

### T1004 [中][UI][モバイル] モバイルでのバックグラウンドタブ復帰時（`visibilitychange`）の WebGPU デバイス・Worker 生存確認と自動復帰 UI — 状態: **未着手**
- 背景: Android/iOS はバックグラウンド化で GPU コンテキストや Worker を破棄することがあるため、復帰時の安全な状態復旧を実装する。

### T1005 [低][UI][モバイル] モバイルでの音声入力（`#voice-mic`）録音中インジケータのパルス表示と無音自動停止カウントダウン表示 — 状態: **未着手**
- 背景: マイク権限許可後・録音中の状態を狭小コンポーザー内で一目で把握できるようにする。

### T1006 [低][UI][モバイル] 狭小画面でのトースト通知（エラー・保存完了・オフライン切替）のコンポーザー上端基準配置と自動消去 — 状態: **未着手**
- 背景: 通知バーがコンポーザーやヘッダーに重ならない位置設計を統一する。

### T1007 [低][UI][テスト] Playwright `mobile-overflow.ts` に Android Chrome 相当ビューポート（`360×800`, `412×915`, `390×844`）の自動回帰ケース追加 — 状態: **未着手**
- 背景: iPhone SE（`375×667`）に加えて主要 Android 端末解像度でも横溢れ・領域比率を CI で継続検証する。

### T1008 [低][UI][モバイル] 狭小画面での「比較モード（`src/page/compare.ts`）」縦積みタブ切替レイアウト対応 — 状態: **未着手**
- 背景: 2 モデル並列比較表示が 375px 幅で 2 カラム潰れになるため、モバイルではスワイプ/タブ切替表示に切り替える。

### T1009 [低][UI][モバイル] モバイルでの `/benchmark/` ページ結果テーブル横スクロールと KPI カード縦積みレイアウト整備 — 状態: **未着手**
- 背景: `src/styles/benchmark.css` を狭小画面対応し、スマホ実機でベンチマーク結果を読みやすくする。

### T1010 [低][UI][モバイル] モバイルでの `/decide/` ページ判定カード・フォームの狭小画面レイアウトとタップ領域最適化 — 状態: **未着手**
- 背景: `src/styles/decide.css` のモバイル表示を点検し、横溢れと文字潰れを解消する。

### T1011 [最優先][性能][バンドル] `main.js` gzip サイズを 65.24 kB から予算上限 45 kB 以下へ削減し `tests/checks/bundle-budget-check.ts` を復活させる — 状態: **未着手**
- 背景: 現在 `main.js` が 65.24 kB gzip で `bundle-budget-check.ts` の 45 kB 上限を超過しており、`light` スイートから外れている。遅延 import で予算内へ戻す。

### T1012 [最優先][性能][CI] `tests/checks/bundle-budget-check.ts` を `tests/suite/light.sh` の必須ゲートへ復帰させバンドル肥大化の再発を防止 — 状態: **未着手**
- 背景: `T1011` で予算内に収めた後、デプロイ前テストで常時チャンクサイズを監視する。

### T1013 [高][性能][バンドル] 372 kB（gzip 75 kB）に膨らんだ `i18n` バンドルをロケール別動的 import（`ja.json` / `en.json` 等）へ分割 — 状態: **未着手**
- 背景: ビルド成果物で `dist/_astro/i18n.*.js` が全 JS 最大（372.46 kB）となっている。初回は選択中ロケールのみ読み込む構造に変更する。

### T1014 [高][性能][バンドル] 初期表示に不要な `checkpoint-transfer.ts`（581 行）・`opfs-repair.ts`・`compare.ts`・`lora.ts` をボタン押下時の動的 `import()` へ移行 — 状態: **未着手**
- 背景: 初回ページロードで一切使われない管理系モジュールが `main.js` に静的に取り込まれている。

### T1015 [高][性能][バンドル] `src/page/image.ts`（666 行）・`asr-panel.ts`・`audio.ts`・`rag-panel.ts`・`code-interpreter.ts` のオンデマンド遅延ロード化 — 状態: **未着手**
- 背景: 添付メニューや対応モデル選択時のみ読み込むことで初期 JS 解析時間とモバイルメモリ消費を削減する。

### T1016 [高][性能][バンドル] `src/page/diagnostics.ts`・`embed-bridge.ts`・`openai-client.ts` を機能利用時のみ遅延読み込みするよう分離 — 状態: **未着手**
- 背景: 通常チャット利用者の初期ロードから診断・外部連携コードを除外する。

### T1017 [高][性能][バンドル] `ModelPicker.tsx` および `src/models/picker-meta.ts`（565 行）をモデル選択モーダル初回オープン時に遅延ロード — 状態: **未着手**
- 背景: 初回表示はデフォルトモデルのセレクトのみで完結するため、ピッカー UI 一式を非同期チャンク化する。

### T1018 [高][性能][バンドル] `HistoryDrawer.tsx` および `src/page/history.ts` の履歴パネル初回オープン時遅延ロード化 — 状態: **未着手**
- 背景: 履歴ボタンを押すまで履歴描画・検索コードを初期チャンクから分離する。

### T1019 [高][性能][バンドル] `dist/index.html`（120 kB / gzip 18.77 kB）のインライン静的カタログ・プリレンダ要素の肥大化要因を分析しスリム化 — 状態: **未着手**
- 背景: `index.html` が 120 kB に達しておりモバイル Slow 4G での FCP に影響する。初期必須 DOM と遅延ハイドレーション要素を整理する。

### T1020 [中][性能][バンドル] KaTeX フォント群（`.ttf` / `.woff` / `.woff2` 計 60 ファイル超）の不要な `.ttf`・旧 `.woff` 配信除外（`.woff2` のみバンドル） — 状態: **未着手**
- 背景: 全モダンブラウザが `.woff2` 対応のため、重複フォント資産を Vite アセットフィルタで除外しデプロイサイズを大幅削減する。

### T1021 [中][性能][バンドル] Shiki 言語グラマーチャンク（`shiki-typescript` 181 kB 等）のコードブロック出現言語のみ遅延ロード確認とチャンク粒度最適化 — 状態: **未着手**
- 背景: `dist/_astro/shiki-*.js` のプリロード漏れがないか検証し、初回ロード非混入を保証する。

### T1022 [中][性能][バンドル] `src/styles/chat.css` と `src/styles/picker/*.css` の初期必須 CSS とモーダル用遅延 CSS の分離 — 状態: **未着手**
- 背景: `main.css`（46.75 kB）からピッカー・設定・診断・比較モード用 CSS を分離しクリティカル CSS を軽量化する。

### T1023 [中][性能][Python] `engine.zip`（325 kB）および `converter.zip`（188 kB）の圧縮率・不要 docstring/テストコード混入チェックとサイズ予算ゲート追加 — 状態: **未着手**
- 背景: `T967` の 5 分割 ZIP アーカイブに対し各 ZIP のバイト上限チェックを `scripts/python_archive.py` と CI に組み込む。

### T1024 [中][性能][バンドル] `dist/_astro/core.*.js`（112 kB）の内訳を Rollup/Vite visualizer で解析し、初期チャンクとワーカーチャンクの共通依存を最適化 — 状態: **未着手**
- 背景: 不要な共通化による過剰読み込みを解消し、ページ側と Worker 側の境界を明瞭にする。

### T1025 [中][性能][バンドル] `dist/_astro/gpu.*.js`（408 kB）と `shaders.*.js`（286 kB）のモデル族別・機能別遅延分割（Vision/MoE/MLA/RWKV シェーダ分離） — 状態: **未着手**
- 背景: 通常 Llama/Qwen モデル実行時に Vision ViT や MLA・RWKV 用シェーダコードを読み込まないようにする。

### T1026 [中][性能][バンドル] Vite 8 ビルド出力の `modulepreload` リンク監査を `dist-check.ts` に強化し、遅延チャンクの誤プリロードを即座に検出 — 状態: **未着手**
- 背景: `FORBIDDEN_INITIAL` リストを最新チャンク名に合わせて更新し回帰を自動検知する。

### T1027 [中][性能][起動] Pyodide ランタイム初回ロードの `preconnect` / `dns-prefetch` ヒント最適化と起動フェーズ別タイミング計測（TTFB/WASM/Pyodide/Model） — 状態: **未着手**
- 背景: 初回アクセスから最初のトークン生成までのボトルネックを可視化し短縮ターゲットを特定する。

### T1028 [中][性能][起動] モデル一覧メタデータ `catalog/generated/index.json` のキャッシュヘッダ・ETag 活用と初回レンダリング非ブロッキング化 — 状態: **未着手**
- 背景: カタログ JSON の取得・パースが初回ペイントをブロックしないことを保証する。

### T1029 [中][性能][起動] Web Worker 起動と Pyodide 初期化の並列プリウォーム（アイドル時先読みオプション）のメモリ影響検証 — 状態: **未着手**
- 背景: 低 RAM 端末（`deviceMemory <= 4`）では先読みを抑制し、高 RAM 端末のみ起動短縮を図る。

### T1030 [中][性能][バンドル] ビルド成果物 `dist/` のチャンク別 raw/gzip サイズ推移を JSON 記録し PR/CI サマリに差分表示する仕組み追加 — 状態: **未着手**
- 背景: 意図しないバンドル増加をコミット時点で即座に気づけるようにする。

### T1031 [低][性能][バンドル] 未使用 CSS セレクタ・重複カスタムプロパティ（`src/styles/tokens.css` vs 各 CSS）の棚卸しと削減 — 状態: **未着手**
- 背景: 長期の UI 改修で残存した未使用クラス・旧セレクタを削除し CSS パースコストを下げる。

### T1032 [低][性能][バンドル] SVG アイコンのインライン重複定義を共通シンボルまたは最小パスへ統一し HTML/JS サイズ削減 — 状態: **未着手**
- 背景: `index.html` と各 TSX コンポーネントに散在するインライン SVG を整理する。

### T1033 [低][性能][バンドル] `dist/_astro/forward.*.js`（268 kB）内のデバッグ/ベンチマーク専用ヘルパを本番チャット経路から分離 — 状態: **未着手**
- 背景: 本番チャットページで不要なベンチマーク用コードが `forward.js` に残っていないか点検・分離する。

### T1034 [低][性能][バンドル] `marked` + `DOMPurify` の初回メッセージ送信時遅延ロード化（初期ウェルカム画面は静的 HTML のみ） — 状態: **未着手**
- 背景: 会話開始前の初期画面描画から Markdown パーサを完全に切り離す。

### T1035 [低][性能][バンドル] `vite.embed.config.ts` ビルド成果物のサイズ予算とツリーシェイキング検証テスト追加 — 状態: **未着手**
- 背景: 埋め込み用バンドルが本体ページの不要モジュールを巻き込んでいないか自動検査する。

### T1036 [低][性能][起動] 初回モデル選択時のチェックポイント分割パーツ（8 MiB チャンク）並列ダウンロード同時接続数のネットワーク別チューニング — 状態: **未着手**
- 背景: HTTP/2 多重化環境とモバイル回線での最適な同時フェッチ数を検証する。

### T1037 [低][性能][起動] モデルチャンクのストリーミング復号・変換パイプラインによるピークメモリ削減と初回ロード時間短縮 — 状態: **未着手**
- 背景: 全パーツ受信完了を待たずに逐次処理できる箇所を洗い出しメモリピークを抑える。

### T1038 [低][性能][バンドル] `dist-check.ts` に総デプロイ容量（`public/models` 除くアセット合計）の上限チェックを追加 — 状態: **未着手**
- 背景: フォント・WASM・ZIP を含めたサイト総容量の無制限な肥大化を防ぐ。

### T1039 [低][性能][起動] Lighthouse / Web Vitals（LCP・INP・CLS）計測スクリプトをローカルおよび CI プレビュー環境で実行可能にする — 状態: **未着手**
- 背景: モバイル UI 変更後の CLS（レイアウトシフト）= 0 と INP 悪化防止を定量監視する。

### T1040 [低][性能][バンドル] `src/models/licenses.ts`（59 コミットの高頻度変更ファイル）を静的 JSON 化し初期バンドルから分離 — 状態: **未着手**
- 背景: ライセンス一覧は設定/モデル詳細閲覧時のみ参照されるため、初期 JS から外してオンデマンド取得にする。

### T1041 [低][性能][バンドル] 翻訳モデル関連 JS グルー（`src/page/translation*`）を翻訳 UI 選択時のみ動的 import するよう分離 — 状態: **未着手**
- 背景: チャット専用利用時の初期読み込みから翻訳 UI コードを除外する。

### T1042 [低][性能][起動] `font-display: swap` とシステムフォントフォールバック調整による初回テキスト描画遅延の解消 — 状態: **未着手**
- 背景: Web フォント待ちによる FOIT を完全に排除する。

### T1043 [低][性能][バンドル] WASM カーネルのバリアント選択（`plain` / `shared` / `relaxed` / `64`）で不要バリアントがプリフェッチされないことをネットワークテストで検証 — 状態: **未着手**
- 背景: 端末に合致する 1 バリアントのみがダウンロードされることを保証する。

### T1044 [低][性能][起動] Service Worker なしのブラウザ HTTP キャッシュ戦略（ファイル名ハッシュ付き `_astro/*` の長期キャッシュ活用）をドキュメント化・検証 — 状態: **未着手**
- 背景: `wont-do.md` の T50 方針に沿い、Service Worker に頼らず安全に高速再訪を実現するキャッシュ設計を確認する。

### T1045 [低][性能][バンドル] Python 側生成物 `src/runtime/built/facts/*.ts` の重複データ構造を圧縮し JS バンドル寄与を削減 — 状態: **未着手**
- 背景: 10 個の facts モジュールに重複出力される定数・テーブルを見直しサイズを縮める。

### T1046 [最優先][WebGPU][WGSL] `src/runtime/gpu/vision.ts` と `src/runtime/benchmark/gpu/` に残存する 8 箇所の `layout: "auto"` を明示的 `GPUPipelineLayout` 共有へ統一 — 状態: **未着手**
- 背景: 棚卸しで 6 ファイル 8 箇所に `layout: "auto"` が残存していることが判明。`T951` の共通レイアウト方針を全経路へ貫徹する。

### T1047 [最優先][WebGPU][WGSL] `scripts/validate_wgsl.ts` に WGSL 言語拡張 `requires` 構文（`subgroup_id`, `packed_4x8_integer_dot_product` 等）の静的バリデーションを追加 — 状態: **未着手**
- 背景: `881cddf8` で `naga` 側の `requires subgroup_id;` 回避を入れたが、静的バリデータ側でも `requires` の位置・拡張名妥当性を検査する。

### T1048 [最優先][WebGPU][CI] `tests/contracts/validate-wgsl-check.ts` に `ptr<storage, ...>` 関数引数禁止（`kv_q8_0_attn.wgsl` 回帰）の静的ルールとテストを追加 — 状態: **未着手**
- 背景: `naga` 未導入のローカル環境でもストレージポインタ引数違反を即座に検出できるようにする。

### T1049 [高][WebGPU][WGSL] `src/runtime/shaders/superblocks.ts`（578 行）のインライン WGSL 文字列を `src/runtime/shaders/wgsl/` モジュールへ抽出整理 — 状態: **未着手**
- 背景: 巨大なテンプレートリテラル管理を脱却し、`.wgsl` ファイルとして `naga`・構文ハイライト・差分レビューを容易にする。

### T1050 [高][WebGPU][WGSL] `src/runtime/shaders/steps.ts`（557 行）の共通演算シェーダを `.wgsl` プリミティブ合成へ移行し重複コード削減 — 状態: **未着手**
- 背景: 層間ステップ演算の類似 WGSL 断片を共通化し保守コストを下げる。

### T1051 [高][WebGPU][WGSL] `src/runtime/shaders/sample.ts`（551 行）の GPU サンプリングシェーダ群を `.wgsl` モジュール化および数値境界テスト強化 — 状態: **未着手**
- 背景: top-k / top-p / temperature / repetition penalty の GPU 実装の保守性と再現性を高める。

### T1052 [高][WebGPU][安定性] Android Chrome（Arm Mali / Adreno）での `GPUDevice.lost` 発生時における推論途中からの CPU 自動フォールバックと UI 状態復旧 — 状態: **未着手**
- 背景: モバイル GPU のドライバタイムアウト（TDR）やバックグラウンド復帰によるデバイスロスト時に無応答にならないよう保証する。

### T1053 [高][WebGPU][安定性] `device.pushErrorScope("validation")` / `"out-of-memory"` のパイプライン生成・初回ディスパッチ時の網羅的捕捉と診断メッセージ化 — 状態: **未着手**
- 背景: WebGPU バリデーションエラーや VRAM 不足を黙殺せず、原因シェーダ名と対処法をユーザー・ログへ提示する。

### T1054 [高][WebGPU][精度] Direct3D / Metal / Vulkan 各バックエンドでの `f16` オーバーフロー（> 65504）対策クランプの全アテンション・RMSNorm シェーダ横断監査 — 状態: **未着手**
- 背景: 過去履歴で頻発した Gemma / Qwen 系の f16 NaN 発散を全シェーダで予防的に監査・テスト化する。

### T1055 [高][WebGPU][性能] WebGPU バッファプール（`src/runtime/gpu/`）の再利用ヒット率計測と一時ステージングバッファ確保回数の削減 — 状態: **未着手**
- 背景: トークン生成毎の `createBuffer` / `destroy` オーバーヘッドを可視化しゼロアロケーションへ近づける。

### T1056 [高][WebGPU][性能] `src/runtime/gpu/block.ts`（683 行）の責務分割（ブロック重みアップロード・ディスパッチ・フォーム選択の分離） — 状態: **未着手**
- 背景: 44 コミット・683 行の高変更集中ファイルを分割し変更リスクを下げる。

### T1057 [高][WebGPU][性能] `src/runtime/gpu/vision.ts`（680 行）の ViT パッチ埋め込み・アテンション・プロジェクタ実行のモジュール分割とメモリ解放徹底 — 状態: **未着手**
- 背景: 画像推論後の GPU バッファ解放漏れを防ぎ、連続マルチモーダル対話での VRAM 圧迫を解消する。

### T1058 [高][WebGPU][テスト] Dawn CI（`.github/workflows/gpu-prompt.yml`）での全 21 `.wgsl` モジュール実コンパイル・スモークディスパッチ検証追加 — 状態: **未着手**
- 背景: 静的 `naga` 検証に加え、実 Dawn/Tint コンパイラでの通過を全 `.wgsl` モジュールに対して保証する。

### T1059 [高][WebGPU][WGSL] `kv_q8_0_attn.wgsl` のオンライン Softmax 数値精度を FP32 リファレンスと全ヘッドサイズ（64/128/256）で比較する Dawn テスト追加 — 状態: **未着手**
- 背景: `881cddf8` で修正した `kv_q8_0_attn.wgsl` の実 GPU 数値一致を自動テストで担保する。

### T1060 [中][WebGPU][WGSL] `mla_attn.wgsl`（DeepSeek MLA）のサブグループ最適化版と非サブグループ版の数値一致・帯域効率比較検証 — 状態: **未着手**
- 背景: Safari（`subgroups: none`）と Chrome（`subgroups` 有効）の双方で MLA が安定動作することを検証する。

### T1061 [中][WebGPU][WGSL] `llama4_attn.wgsl`（iRoPE / Chunked Attention）の長文コンテキスト（4K〜16K）での境界インデックス安全性検証 — 状態: **未着手**
- 背景: チャンク境界を跨ぐ位置でのオフバイワンや範囲外アクセスをテストで完全に防ぐ。

### T1062 [中][WebGPU][WGSL] `sparse_attn.wgsl` のスパースマスク生成とワークグループ境界条件（ヘッド数・シーケンス長非倍数）のエッジケース検証 — 状態: **未着手**
- 背景: 任意プロンプト長で未初期化メモリ参照が起きないことを境界テストで保証する。

### T1063 [中][WebGPU][WGSL] `moe.wgsl` / `ergo_moe.wgsl` のエキスパートルーティング Top-K 同点時（タイブレーク）の CPU/GPU 決定論的一致保証 — 状態: **未着手**
- 背景: 同一スコア発生時に CPU と WebGPU で別エキスパートが選ばれるドリフトを解消する。

### T1064 [中][WebGPU][WGSL] `mxfp4.wgsl` / `mxfp4_matmul.wgsl` の E2M1 ブロック復号テーブル定数とサブノーマル値の CPU/GPU 誤差監査 — 状態: **未着手**
- 背景: MXFP4 量子化モデルの出力一致精度を数値契約テストで担保する。

### T1065 [中][WebGPU][WGSL] `gated_residual.wgsl` / `ergo_residual.wgsl` のインプレース残差加算におけるバリア同期と数値安定性テスト追加 — 状態: **未着手**
- 背景: 新世代アーキテクチャ向け残差シェーダの回帰を防ぐ。

### T1066 [中][WebGPU][WGSL] `vit_patch_embed.wgsl` / `vit_attn.wgsl` の任意解像度画像（非正方形・パッチ端数）パディング処理の境界検証 — 状態: **未着手**
- 背景: モバイル撮影写真（4:3 / 16:9 / 縦長）での異常出力や範囲外読み出しを防ぐ。

### T1067 [中][WebGPU][性能] WebGPU `maxStorageBufferBindingSize` / `maxBufferSize` 上限超過モデルでの自動シャード分割アップロードのテスト拡充 — 状態: **未着手**
- 背景: Android や統合 GPU で上限が 128 MiB〜256 MiB に制限される端末での大型重みロード安定性を高める。

### T1068 [中][WebGPU][性能] `createBindGroup` キャッシュのキー設計見直しと推論ループ内での不要なバインドグループ再生成のゼロ化 — 状態: **未着手**
- 背景: 毎ステップの JS→WebGPU オブジェクト生成を抑え GC 停止時間を短縮する。

### T1069 [中][WebGPU][性能] WebGPU `timestamp-query` 非対応端末向けの `onSubmittedWorkDone` ベース粗粒度プロファイラの精度改善 — 状態: **未着手**
- 背景: Safari や Android Chrome の一部でタイムスタンプクエリが使えない場合でも層別ボトルネックを把握可能にする。

### T1070 [中][WebGPU][性能] WebGPU デバイスキー（`src/runtime/shaders/key.ts`）のキャッシュ衝突・機能フラグ組合せ（f16/shuffles/subgroups/packed）全 16 通りの網羅検証強化 — 状態: **未着手**
- 背景: 新機能フラグ追加時に端末キャッシュ鍵が衝突しない契約を強化する。

### T1071 [中][WebGPU][保守] `src/runtime/gpu/device.ts`（51 コミット）の初期化・能力判定・エラー処理ロジックを純粋関数と WebGPU 呼び出しへ分離 — 状態: **未着手**
- 背景: 高頻度変更ファイルのテスト容易性と可読性を高める。

### T1072 [中][WebGPU][保守] `src/runtime/gpu/tokens.ts`（54 コミット）および `tokenforms.ts`（50 コミット）のフォーム選択テーブルを Python 事実表と完全同期 — 状態: **未着手**
- 背景: TS 側の手書き分岐を減らし Python 正本との乖離を防ぐ。

### T1073 [中][WebGPU][保守] `src/runtime/gpu/weights.ts`（51 コミット）の量子化形式別アップロード処理をテーブル駆動化し分岐の肥大化を抑制 — 状態: **未着手**
- 背景: 新規量子化形式追加時の修正箇所を最小化する。

### T1074 [中][WebGPU][WGSL] WGSL シェーダのワークグループサイズ（`@workgroup_size`）が端末の `maxComputeWorkgroupSizeX` / `maxComputeInvocationsPerWorkgroup` を超えないことの事前検証強化 — 状態: **未着手**
- 背景: 低スペックモバイル GPU（上限 256 等）でのパイプライン生成失敗を未然に防ぐ。

### T1075 [中][WebGPU][WGSL] `src/runtime/shaders/wgsl/subgroup.wgsl` と `subgroup_fallback.wgsl` の API 対称性と数値一致テスト追加 — 状態: **未着手**
- 背景: サブグループ有無による出力差異を自動テストで検知する。

### T1076 [低][WebGPU][WGSL] `scripts/build_wgsl.ts`（TS 重複版）を廃止し `scripts/build_wgsl.py`（Python 正本）へ一本化 — 状態: **未着手**
- 背景: Python 優先方針に基づき、二重管理されている WGSL バンドラを Python 版へ統一する。

### T1077 [低][WebGPU][WGSL] WGSL シェーダ内のワークグループ共有メモリ使用量（bytes）を静的算出し端末上限（16 KiB / 32 KiB）超過を CI で検出するチェッカ追加 — 状態: **未着手**
- 背景: モバイル GPU の狭い共有メモリ上限（16 KiB）超過をビルド時に検出する。

### T1078 [低][WebGPU][安定性] WebGPU `adapter.info`（vendor / architecture / driver）取得失敗時の安全なフォールバックと匿名診断レポート整形 — 状態: **未着手**
- 背景: プライバシー保護で `adapter.info` が空になるブラウザでも端末判定が壊れないようにする。

### T1079 [低][WebGPU][安定性] 複数モデル連続切替時の旧 `GPUBuffer` / `GPUComputePipeline` 参照解放と VRAM リーク回帰テスト追加 — 状態: **未着手**
- 背景: モデルを何度も切り替えた際の OOM クラッシュを防ぐ。

### T1080 [低][WebGPU][性能] WebGPU パイプライン並列コンパイル（`T951.2`）の同時実行数上限を端末 CPU コア数・メモリに応じて自動調整 — 状態: **未着手**
- 背景: 低メモリ端末での同時コンパイルによる一時メモリスパイクを抑える。

### T1081 [低][WebGPU][精度] `rmsNorm` / `layerNorm` の epsilon 値（1e-5 / 1e-6）と f16 入力時の FP32 累算維持を全シェーダで自動検査 — 状態: **未着手**
- 背景: 正規化層の精度劣化による出力崩壊を防ぐ。

### T1082 [低][WebGPU][精度] RoPE 周波数計算（`rope.wgsl`）の大型 `pos`（32K〜128K）における `f32` 三角関数位相精度低下の評価と対策検討 — 状態: **未着手**
- 背景: 長文生成後半での繰り返し崩壊を未然に評価する。

### T1083 [低][WebGPU][テスト] SwiftShader / llvmpipe 等のソフトウェア WebGPU アダプタ検出時の自動 CPU 優先切替テスト強化 — 状態: **未着手**
- 背景: `isFallbackAdapter` 環境で遅いソフトウェア WebGPU が誤選択されないことを保証する。

### T1084 [低][WebGPU][WGSL] `naga-cli` バージョン更新時に新規警告・エラーが発生した際の CI 診断出力を簡潔な表形式サマリへ整形 — 状態: **未着手**
- 背景: 355 シェーダの検証ログが長大化した際も原因シェーダを即座に特定できるようにする。

### T1085 [低][WebGPU][ドキュメント] `docs/webgpu.md`（40 コミット）の現行パイプライン共有・WGSL モジュール構成・`naga` 検証手順への最新化 — 状態: **未着手**
- 背景: 最新の `T951` / `881cddf8` の仕様をドキュメントへ反映し乖離をなくす。

### T1086 [高][WASM][性能] `kernels/build.py --check-budget` の 21 バイナリ総サイズ（現在 881 KB / 上限 1,146 KB）の個別カーネル予算表を導入し回帰監視強化 — 状態: **未着手**
- 背景: `T947` で総量予算は入ったが、個別カーネルの急膨張を早期検知できるようバイナリ別しきい値を設ける。

### T1087 [高][WASM][安定性] WASM64（memory64）パスでの 4 GiB 境界（`0x1_0000_0000` 跨ぎ）ポインタ演算・オーバーフロー回帰テスト拡充 — 状態: **未着手**
- 背景: 32-bit 暗黙切り詰めバグは 4 GiB 超モデル実行時のみ顕在化するため、`tests/kernels/wasm64-regression-check.ts` に境界アドレス検証を追加する。

### T1088 [高][WASM][精度] SIMD 標準版（`plain`）と Relaxed SIMD 版（`relaxed`）の全量子化ドット積カーネル（int8/int6/Q4_K/Q6_K/ternary/MXFP4）誤差上限テスト統一 — 状態: **未着手**
- 背景: WebKit（Relaxed SIMD 非対応）と Chrome/Firefox（対応）の間で出力品質差が広がらないことを定量保証する。

### T1089 [高][WASM][安定性] `SharedArrayBuffer` 並列ワーカー（`shared` / `shared64`）での `Atomics.wait` / `Atomics.notify` タイムアウト・デッドロック復旧テスト強化 — 状態: **未着手**
- 背景: ワーカー異常終了時にメインスレッドや他ワーカーが永久待機しないことを保証する。

### T1090 [高][WASM][性能] `kernels/kernel.ts`（56 コミット）の公開エクスポート一覧と `src/runtime/forward/` 側呼び出し署名の自動一致検査をビルド時ゲート化 — 状態: **未着手**
- 背景: WASM エクスポート名や引数型の不一致による実行時 `LinkError` / `TypeError` をビルド段階で確実に防ぐ。

### T1091 [高][WASM][精度] アテンション・Softmax カーネル（`kernels/kernel/attention.ts`）の極端ロジット（±1e4, `-Infinity`, 全マスク）入力時の NaN 防止テスト拡充 — 状態: **未着手**
- 背景: エッジケース入力での数値崩壊を防ぐ契約テストを拡充する。

### T1092 [高][WASM][精度] `kernels/kernel/stateful.ts`（RWKV-7 WKV / Gated DeltaNet / Conv1d）の長時間シーケンス（2048 ステップ）における状態発散・ドリフト検証 — 状態: **未着手**
- 背景: 定数メモリ RNN/ハイブリッド層での累積数値誤差を Python リファレンスと比較検証する。

### T1093 [中][WASM][性能] `kernels/blocks/mxfp4.ts` の Relaxed SIMD 最適化パス追加と既存スカラー/基本 SIMD 版との速度・精度比較 — 状態: **未着手**
- 背景: MXFP4 CPU 推論の帯域・演算効率を改善する。

### T1094 [中][WASM][性能] `kernels/ternary.ts`（BitNet / Ternary-Bonsai）の 2-bit パック復号と `i8x16.swizzle` 最適化のベンチマーク検証 — 状態: **未着手**
- 背景: 3 値量子化モデルの CPU デコード速度を引き上げる。

### T1095 [中][WASM][性能] `kernels/binary.ts`（Bonsai 1-bit）のビットポップカウント / XNOR-popcnt 相当ループアンロール最適化 — 状態: **未着手**
- 背景: 1.7B バイナリ量子化モデルのモバイル CPU 推論速度を向上させる。

### T1096 [中][WASM][性能] `kernels/six.ts` / `kernels/relaxed/six.ts`（int6）のアンパック演算命令数削減とキャッシュライン整合性確認 — 状態: **未着手**
- 背景: `deviceMemory=4` 端末向け主力量子化である int6 の CPU 推論効率を高める。

### T1097 [中][WASM][性能] `kernels/kernel/activations.ts` の SiLU / GELU (erf & tanh 近似) / ReLU² の SIMD 多項式近似精度と速度のバランス再点検 — 状態: **未着手**
- 背景: 活性化関数の近似誤差が深層モデル（27B 級）で蓄積しないことを検証する。

### T1098 [中][WASM][性能] `kernels/kernel/quantize.ts` の動的活性値量子化（f32 → int8 / Q8_0）の SIMD 最大絶対値探索高速化 — 状態: **未着手**
- 背景: 毎トークン実行される活性量子化のオーバーヘッドを削減する。

### T1099 [中][WASM][性能] `kernels/kernel/halves.ts` の f16↔f32 変換におけるサブノーマル・NaN・Inf 変換の IEEE 754 準拠テスト拡充 — 状態: **未着手**
- 背景: 変換エッジケースでのビット化けを防ぐ。

### T1100 [中][WASM][性能] `kernels/kernel/sample.ts` の CPU サンプリング（top-k / top-p / min-p / mirostat）と Python `sampler.py` の同一シード完全一致テスト — 状態: **未着手**
- 背景: CPU 高速パスと Python 正本サンプラの挙動差をゼロに保つ。

### T1101 [中][WASM][ビルド] `kernels/build.py` の `wasm-opt` 最適化フラグ（`-O3` vs `-Oz`）別バイナリサイズ・実行速度トレードオフ自動計測モード追加 — 状態: **未着手**
- 背景: サイズ予算と推論速度の最適点を継続的に測定できるようにする。

### T1102 [中][WASM][ビルド] ネイティブ共有ライブラリ `simdkernel.so`（ローカル Python テスト高速化用）の aarch64 / x86_64 双方でのビルド再現性検証 — 状態: **未着手**
- 背景: 開発機（Arch aarch64）と CI（Ubuntu x86_64）の双方で同一結果になることを保証する。

### T1103 [中][WASM][安定性] WASM メモリ拡張（`memory.grow`）失敗時の OOM 捕捉と安全なスレッド数縮小・エラー通知パス整備 — 状態: **未着手**
- 背景: メモリ逼迫時の無言クラッシュを回避し原因を明確に伝える。

### T1104 [中][WASM][安定性] WASM カーネルの 16 バイトアライメント違反（非 16 倍数次元モデル）に対する安全な端数処理スカラーフォールバック網羅テスト — 状態: **未着手**
- 背景: 特殊な語彙サイズ・隠れ次元を持つ新規モデルでのメモリ破壊を防ぐ。

### T1105 [中][WASM][性能] `kernels/blocks/tile.ts` のプロンプト事前充填（prefill）タイルサイズ自動選択のキャッシュサイズ別（L1/L2）ベンチマーク — 状態: **未着手**
- 背景: モバイル ARM（小さな L1/L2）とデスクトップ x86 で最適なタイルサイズを検証する。

### T1106 [中][WASM][性能] `kernels/ceilings.ts` / `ceilings_relaxed.ts` のメモリ帯域・FMA 理論上限計測の異常値（タイマー粗粒度環境）耐性強化 — 状態: **未着手**
- 背景: COOP/COEP 無効やタイマー丸め環境でも安定した計測値を返すようにする。

### T1107 [中][WASM][保守] `kernels/blocks/token.ts` と `token_relaxed.ts` の共通ループ構造を整理し修正漏れを防止 — 状態: **未着手**
- 背景: 片方だけ修正されて標準版と Relaxed 版の挙動が乖離する事故を防ぐ。

### T1108 [中][WASM][保守] `kernels/kernel/nextgen.ts` の新アーキテクチャ向け演算（MLA/iRoPE/Gated Residual）の単体ベンチ・精度回帰テスト追加 — 状態: **未着手**
- 背景: 次世代モデル演算の CPU パス品質を継続保証する。

### T1109 [低][WASM][テスト] WASM バイナリ内の予期せぬインポート（`env.abort` 等の AssemblyScript ランタイム肥大化）を検査する静的チェック追加 — 状態: **未着手**
- 背景: 不要なランタイム関数混入によるサイズ増加とブラウザ初期化エラーを防ぐ。

### T1110 [低][WASM][テスト] Node.js 上での WASM64 バイナリ直接ロード・全エクスポート関数スモークテスト拡充 — 状態: **未着手**
- 背景: ブラウザ起動なしで WASM64 の基本動作を高速検証できるようにする。

### T1111 [低][WASM][性能] `kernels/kernel/matmul.ts` の出力次元がスレッド数より小さい小行列（MoE ルーター等）でのスレッド起動オーバーヘッド回避 — 状態: **未着手**
- 背景: 極小行列積でマルチスレッド同期コストが逆転しないしきい値を最適化・検証する。

### T1112 [低][WASM][性能] `kernels/kernel/math.ts` の高速 `expf` / `tanhf` 近似関数の最大 ULP 誤差と単調性（monotonicity）自動テスト追加 — 状態: **未着手**
- 背景: Softmax の順位逆転やオーバーフローを防ぐ。

### T1113 [低][WASM][性能] WASM SIMD カーネルのデノーマル数（subnormal float）処理による x86 性能劣化有無のベンチマーク確認 — 状態: **未着手**
- 背景: 推論途中に極小値が混入した際の突発的な速度低下を監視する。

### T1114 [低][WASM][保守] `kernels/README.md`（59 コミット）のカーネル一覧・サイズ予算・ビルド手順を現行 21 バイナリ構成へ同期 — 状態: **未着手**
- 背景: ドキュメントと実バイナリ構成のズレを解消する。

### T1115 [低][WASM][テスト] 全 WASM バイナリの SHA-256 決定論的ビルド検証（同一ソースから 2 回ビルドしてバイト一致）を CI に追加 — 状態: **未着手**
- 背景: ビルド再現性とキャッシュ鍵の信頼性を保証する。

### T1116 [低][WASM][安定性] Safari WebKit での 64-bit WASM メモリ上限挙動（`T506` 関連）の安全ガード上限値を実測値に基づき見直し — 状態: **未着手**
- 背景: 強制終了（`shrinkOrDie`）手前でユーザーへ明確な警告を出せる安全マージンを設定する。

### T1117 [低][WASM][性能] KV キャッシュ Q8_0 量子化・復号の CPU WASM SIMD 実装追加と WebGPU 版（`kv_q8_0_attn.wgsl`）との出力一致検証 — 状態: **未着手**
- 背景: CPU 単独動作時にも長文コンテキストの省メモリ KV キャッシュを活用可能にする。

### T1118 [低][WASM][性能] WASM スレッドプール起動時のワーカー数決定ロジック（`hardwareConcurrency` とモバイル高効率コア構成）の検証 — 状態: **未着手**
- 背景: big.LITTLE 構成の Android / Apple Silicon で全コア使用が逆効果にならない上限値を評価する。

### T1119 [低][WASM][テスト] `tests/kernels/` 配下の全テスト実行時間短縮と並列実行化 — 状態: **未着手**
- 背景: ローカル開発サイクルでのカーネル変更検証を高速化する。

### T1120 [低][WASM][ドキュメント] `docs/notes/learned/cpu-kernels.md` に `T947` `wasm-opt` 予算と RWKV-7/MXFP4 カーネル知見を追記 — 状態: **未着手**
- 背景: 過去の知見ノートを最新のカーネル構成へアップデートする。

### T1121 [最優先][CI][量子化] 実行履歴が 0 件の `Quantization Quality Regression`（`.github/workflows/quant-quality.yml`）を初回実行・検証し定期監視を有効化 — 状態: **未着手**
- 背景: 全 16 ワークフロー中唯一実行履歴がゼロのまま放置されている。`T923` で導入した量子化品質回帰ベンチを実走させ安定化させる。

### T1122 [高][Python][変換] `src/python/convert/gguf.py`（523 行）のヘッダ解析・メタデータ検証・テンソルマッピングを責務別サブモジュールへ分割 — 状態: **未着手**
- 背景: GGUF 対応拡張に伴い肥大化した単一ファイルを整理し、新アーキテクチャ追加時の影響範囲を局所化する。

### T1123 [高][Python][変換] GGUF 変換時の破損ファイル・切り詰め（truncated）・未知量子化タイプに対する明確な例外メッセージと事前サイズ整合検証強化 — 状態: **未着手**
- 背景: ネットワーク中断やローカル破損 GGUF 読込時に不可解な `struct.error` ではなく原因と復旧手順を提示する。

### T1124 [高][Python][量子化] IQ1_S / IQ2_XXS / IQ3_XXS / IQ4_NL / IQ4_XS（`grids.py` / `grids_iq1s.py`）のデクォンタイズ出力を `llama.cpp` 参照値と全グリッド境界で照合 — 状態: **未着手**
- 背景: 超低ビット量子化のテーブル 1 ビットずれは深刻な出力崩壊を招くため、Python ユニットテストで全グリッドを網羅検証する。

### T1125 [高][Python][量子化] AWQ / GPTQ（`src/python/convert/awq_gptq.py`）の group_size（32/64/128）・`desc_act=True`（act-order）モデルの変換精度とテスト拡充 — 状態: **未着手**
- 背景: Hugging Face 上の主流 4-bit 配布形式での変換失敗ケースを減らす。

### T1126 [高][Python][量子化] FP8（E4M3FN / E5M2、`src/python/convert/fp8.py`）のブロック単位スケール（128×128 DeepSeek 形式等）とテンソル単位スケールの網羅テスト — 状態: **未着手**
- 背景: 最新モデルで増えている FP8 原本からの直接変換精度を保証する。

### T1127 [高][Python][量子化] MXFP4（`src/python/convert/mxfp4.py`）の E8M0 共有指数と E2M1 量子化におけるクリッピング・ゼロブロック処理の境界検証 — 状態: **未着手**
- 背景: OCP MX 仕様との完全整合をユニットテストで固定する。

### T1128 [高][Python][変換] `src/python/convert/stream.py` の大容量 Safetensors マルチシャード逐次読み込み時のピークメモリ使用量テストと上限監視 — 状態: **未着手**
- 背景: ブラウザ内 Pyodide で 7B〜27B 級を変換する際の OOM を防ぐため、シャード解放タイミングを厳格検証する。

### T1129 [高][Python][取得] `src/python/convert/hf_mirror.py` および `src/page/hf-mirror.ts` の HF レート制限（429）・一時障害（502/503）・ミラー切替リトライの統合テスト — 状態: **未着手**
- 背景: 過去履歴（`T496` 等）で繰り返し問題化した Hub タイムアウト・429 への耐性をテストで固める。

### T1130 [高][Python][カタログ] 237 エントリに達した `catalog/models.json` のスキーマ検証（`catalog/schema.json`）に `family` / `arch` / 必須ライセンス・量子化サイズ整合チェックを強化 — 状態: **未着手**
- 背景: カタログ棚卸しで `family`/`arch` フィールド未統一が判明。検索・フィルタ精度向上のためメタデータ整合性を引き上げる。

### T1131 [中][Python][量子化] Importance Matrix（`src/python/convert/imatrix.py` / `scripts/calc_imatrix.py`）の日本語・コード混在キャリブレーションデータセット評価 — 状態: **未着手**
- 背景: 英語偏重の imatrix による日本語モデル劣化を防ぎ、多言語品質を改善する。

### T1132 [中][Python][変換] LoRA アダプタ（`src/python/convert/lora.py`）の Safetensors / GGUF LoRA 双方でのランク不一致・alpha スケーリング・ベース重みマージ精度検証 — 状態: **未着手**
- 背景: ユーザー持込 LoRA の適用エラーやスケール誤りを防ぐ。

### T1133 [中][Python][変換] MLX 量子化モデル（`src/python/convert/mlx.py`）の 4-bit / 8-bit / `group_size` バリエーション変換テストとカタログ導線整備 — 状態: **未着手**
- 背景: Apple MLX コミュニティ配布モデルのブラウザ変換互換性を高める。

### T1134 [中][Python][変換] `src/python/convert/superblocks.py` の Q4_K / Q5_K / Q6_K / Q8_K パック・アンパック可逆性およびブロック境界パディング検証 — 状態: **未着手**
- 背景: 非 256 倍数次元を持つモデルでのスーパーブロック端数バグを防ぐ。

### T1135 [中][Python][変換] `src/python/convert/checkpoint.py` のバイナリヘッダバージョン（`version.py`）後方互換テスト（旧バージョンチェックポイント読込保証） — 状態: **未着手**
- 背景: OPFS に保存済みの過去変換モデルがバージョンアップで読めなくなる事故を防ぐ。

### T1136 [中][Python][変換] `src/python/convert/readers.py` の HTTP Range リクエスト非対応サーバ・CORS エラー時の明確な診断メッセージと代替案内 — 状態: **未着手**
- 背景: カスタム URL やプロキシ環境での取得失敗原因を即座に特定できるようにする。

### T1137 [中][Python][変換] `src/python/convert/config.py` の Hugging Face `config.json` 異常値・欠損フィールド（`rope_theta`, `head_dim`, `rms_norm_eps`）補完ルール網羅テスト — 状態: **未着手**
- 背景: 派生微調整モデルで一部キーが欠落した `config.json` でも安全に変換できるようにする。

### T1138 [中][Python][変換] `src/python/convert/plan.py` の変換前メモリ・ストレージ見積もり精度と実出力バイト数の誤差 5% 以内検証 — 状態: **未着手**
- 背景: 変換開始前の容量チェックが実態と乖離して途中で OPFS 容量不足になるのを防ぐ。

### T1139 [中][Python][変換] `src/python/convert/local.py` のローカルディレクトリ・ドラッグ＆ドロップ読込時のシャード欠落・index.json 不整合検知強化 — 状態: **未着手**
- 背景: ユーザーが一部ファイルのみ選択した際に不足ファイル名を明示する。

### T1140 [中][Python][取得] `scripts/check_hf_links.ts`（TS 重複版）を廃止し `scripts/check_hf_links.py`（Python 正本）へ統合、`.github/workflows/catalog-links.yml` を一本化 — 状態: **未着手**
- 背景: Python 優先方針に沿いリンクチェッカの二重実装を解消する。

### T1141 [中][Python][カタログ] `scripts/build_catalog_split.ts` と `scripts/verify_catalog.ts` を廃止し Python 版（`.py`）へ完全一本化 — 状態: **未着手**
- 背景: カタログ生成・検証の二重管理を解消しドリフトを根絶する。

### T1142 [中][Python][カタログ] カタログ内のリダイレクト・リネーム・gated 化（認証必須化）された HF リポジトリを自動検知し警告する検査を `catalog-links.yml` へ追加 — 状態: **未着手**
- 背景: 外部リポジトリの公開状態変更によるリンク切れを早期発見する。

### T1143 [中][Python][変換] `src/python/convert/conduct.py` / `conduct_sources.py` の進捗コールバック頻度制御（過密 `postMessage` による UI ブロック防止） — 状態: **未着手**
- 背景: 変換中の進捗通知がメインスレッドを圧迫しないよう間引き（throttle）と契約テストを入れる。

### T1144 [中][Python][変換] `src/python/convert/vocabulary.py` の巨大語彙（150K〜256K: Qwen / Gemma 3-4）の埋め込みテーブル量子化・メモリ効率最適化 — 状態: **未着手**
- 背景: 語彙埋め込みが全体メモリの大部分を占める小型高語彙モデルの負荷を下げる。

### T1145 [中][Python][変換] 変換途中の中断（AbortSignal / キャンセルボタン）時に部分書き出し OPFS 一時ファイルを確実に掃除するトランザクション化 — 状態: **未着手**
- 背景: 変換キャンセル後にゴミファイルが OPFS 容量を食い潰す問題を防ぐ。

### T1146 [中][Python][量子化] `scripts/quantize.py` の int8 / int6 / Q4_K / Q6_K 出力に対する自動パープレキシティ（PPL）劣化チェックの軽量ベンチモード追加 — 状態: **未着手**
- 背景: 量子化アルゴリズム改修時の品質劣化をローカルでも数秒で検証できるようにする。

### T1147 [低][Python][変換] Safetensors ヘッダ JSON が異常に大きい（悪意ある・破損した）ファイルに対する上限サイズ防御チェック追加 — 状態: **未着手**
- 背景: 不正ファイル読込による Pyodide メモリ枯渇を防ぐ。

### T1148 [低][Python][変換] GGUF 変換時の `general.architecture` エイリアス（微調整派生名）マッピング表の拡張とドキュメント化 — 状態: **未着手**
- 背景: コミュニティ製 GGUF の非標準アーキテクチャ名にも柔軟に対応できるようにする。

### T1149 [低][Python][変換] tied embeddings（`tie_word_embeddings=true`）と untied embeddings の全モデル族横断変換テスト追加 — 状態: **未着手**
- 背景: `lm_head.weight` 省略時の重み共有ミスによる無意味出力を全族で防ぐ。

### T1150 [低][Python][変換] `scripts/convert_hf.py` CLI のドライラン（`--dry-run`）出力に推定変換時間・出力サイズ・選択量子化形式を JSON 出力するオプション追加 — 状態: **未着手**
- 背景: CI やカタログ追加時の事前検証を自動化しやすくする。

### T1151 [低][Python][変換] Hugging Face プライベート/Gated モデル向けトークン入力（メモリ保持のみ・永続化しない）のセキュリティ境界テスト強化 — 状態: **未着手**
- 背景: トークンが localStorage / URL / 診断ログへ一切漏洩しないことを自動テストで保証する。

### T1152 [低][Python][量子化] int6 量子化と Q4_K 量子化の 1B〜3B モデル帯における速度・メモリ・PPL の最新比較表を `docs/notes/learned/models.md` へ反映 — 状態: **未着手**
- 背景: 量子化選択基準の根拠データを最新状態に保つ。

### T1153 [低][Python][変換] 変換出力チェックポイントの SHA-256 マニフェスト自動生成・検証オプションによるダウンロード破損検知強化 — 状態: **未着手**
- 背景: 8 MiB 分割パーツのいずれかが破損・キャッシュ不整合を起こした際に即座に再取得できるようにする。

### T1154 [低][Python][変換] バイナリ変換（Bonsai 1-bit）および 3 値変換（BitNet 1.58-bit）の重み分布統計（0/-1/+1 比率）診断ログ出力追加 — 状態: **未着手**
- 背景: 異常な重みスケールや変換ミスを変換直後に発見できるようにする。

### T1155 [低][Python][変換] 複数モデルの連続変換バッチ実行（`Makefile`）の並列度調整と失敗時クリーンアップ改善 — 状態: **未着手**
- 背景: `make models` の再実行耐性とビルド時間短縮を図る。

### T1156 [低][Python][カタログ] カタログ内の各モデルに対して推奨端末クラス（iPhone SE / Android 8GB / Desktop GPU）メタタグを付与しピッカー表示を改善 — 状態: **未着手**
- 背景: ユーザーが自分の端末で快適に動くモデルを迷わず選べるようにする。

### T1157 [低][Python][カタログ] `scripts/update_catalog_entry.ts` の Python 移植検討・カタログ更新ワークフローの自動化整備 — 状態: **未着手**
- 背景: モデル追加時の手作業ミスを減らし Python 正本化を進める。

### T1158 [低][Python][変換] GGUF 内埋め込み `tokenizer.chat_template` と外部 `tokenizer_config.json` の優先順位・フォールバック検証テスト拡充 — 状態: **未着手**
- 背景: GGUF 単独読込時のチャットテンプレート適用漏れを防ぐ。

### T1159 [低][Python][変換] `docs/notes/learned/hf-and-conversion.md` に FP8 / MXFP4 / AWQ / GPTQ / MLX 変換の落とし穴を追記 — 状態: **未着手**
- 背景: 最近の変換系拡張の知見をチートシートへ集約する。

### T1160 [低][Python][変換] `tests/scripts/abba-convert.sh` 等の変換回帰スクリプトの実行時間短縮と並列化 — 状態: **未着手**
- 背景: 変換系変更時のローカル検証負荷を下げる。

### T1161 [高][アーキテクチャ][検証] Llama 4（`llama4.py` / `T960`）の iRoPE・Chunked Attention・Shared+Routed MoE における CPU vs WebGPU 数値一致テスト拡充 — 状態: **未着手**
- 背景: `f18b404e` で導入した Llama 4 経路の CPU/GPU 出力誤差上限を `reference_dry`・Dawn 双方で保証する。

### T1162 [高][アーキテクチャ][検証] RWKV-7 Goose（`rwkv7.py` / `T961`）の O(1) 定数メモリ状態更新における複数ターン会話・ブランチ巻き戻し時の状態スナップショット検証 — 状態: **未着手**
- 背景: KV キャッシュと異なり RNN 状態を持つ RWKV-7 で「Edit & branch」や「Regenerate」が正しく状態を復元できるか検証・修正する。

### T1163 [高][アーキテクチャ][検証] DeepSeek MLA（`deepseek_mla.py` / `mla.py`）の圧縮 KV 潜在表現キャッシュとスライディング/長文コンテキスト時のメモリ効率・数値一致検証 — 状態: **未着手**
- 背景: MLA 特有の潜在次元射影における CPU/GPU 差とメモリ削減効果を定量検証する。

### T1164 [高][アーキテクチャ][検証] Gemma 4（`gemma4.py`）の PLE（Per-Layer Embeddings）・スライディングウィンドウ・ソフトキャッピングの全組合せリファレンス検証強化 — 状態: **未着手**
- 背景: Gemma 4 固有パラメータ群の組み合わせ漏れによる回帰を防ぐ。

### T1165 [高][アーキテクチャ][検証] Qwen 3.5 / Qwen 4（`qwen35.py` / `qwen4.py`）の Gated DeltaNet / ハイブリッド層と標準アテンション混在構成でのブランチ・状態復元検証 — 状態: **未着手**
- 背景: ハイブリッド RNN+Attention 構成での会話分岐・再生成時の状態整合性を保証する。

### T1166 [高][アーキテクチャ][検証] LFM2 / LFM3（`lfm2.py` / `lfm3.py`）の ShortConv 状態とアテンション KV の同期管理・長文生成安定性テスト追加 — 状態: **未着手**
- 背景: Conv1d 状態リングバッファの境界条件とリセット処理のバグを防ぐ。

### T1167 [高][アーキテクチャ][検証] PLaMo 3（`plamo3.py`）と日本語特化トークナイザ・長文日本語プロンプトでの数値一致および生成品質回帰テスト強化 — 状態: **未着手**
- 背景: 日本語モデル固有のマルチバイト境界・アテンション設定の回帰を監視する。

### T1168 [中][アーキテクチャ][検証] MoE 共通基盤（`families/moe.py` / `engine/moe.py` / `expert_index.py`）のトップ K エキスパート選択・重み正規化（softmax 前後）バリエーション網羅テスト — 状態: **未着手**
- 背景: モデル族ごとに異なる MoE 正規化順序（Mixtral / Qwen / DeepSeek / Llama 4）の取り違えを防ぐ。

### T1169 [中][アーキテクチャ][検証] Ergo（`families/ergo.py` / `ergo_ops.py`）の残差・MoE 演算における Python 正本・WASM SIMD・WGSL 3 経路完全一致テスト — 状態: **未着手**
- 背景: 3 つの実行経路間でのサイレントな数値乖離を防ぐ。

### T1170 [中][アーキテクチャ][検証] BitNet / Ternary-Bonsai（`bitnet.py`）の SubLN（`attn_sub_norm` / `ffn_sub_norm`）と ReLU² 活性化の CPU/GPU 境界検証 — 状態: **未着手**
- 背景: 3 値モデル特有の正規化位置ミスを防ぐ。

### T1171 [中][アーキテクチャ][検証] Spark（`spark.py`）の `reference_spark.py` ドライテストに極短プロンプト（1 トークン）・長プロンプト境界ケースを追加 — 状態: **未着手**
- 背景: エッジ長のプロンプトでのインデックス異常を防ぐ。

### T1172 [中][アーキテクチャ][検証] Gemma 2 / Gemma 3（`gemma2.py` / `gemma3.py`）の交互ローカル/グローバルアテンション・クエリ正規化・ロジットソフトキャッピングの GPU 検証強化 — 状態: **未着手**
- 背景: `7019c48c` で修正した Gemma 2 GPU チェックと同種の回帰を全 Gemma 世代で防止する。

### T1173 [中][アーキテクチャ][検証] Phi-3 / Phi-4（`phi3.py`）の SuRoPE（LongRoPE）スケーリング因子切替（short vs long factor）境界コンテキスト長テスト追加 — 状態: **未着手**
- 背景: コンテキスト長が `original_max_position_embeddings` を跨ぐ瞬間の位相飛びを検証する。

### T1174 [中][アーキテクチャ][検証] Qwen 1（`qwen1.py`）・GPT-2（`gpt2.py`）・StableLM（`stablelm.py`）のレガシー族（LayerNorm / バイアス付き QKV / NTK-RoPE）の最小回帰テスト維持 — 状態: **未着手**
- 背景: 新機能追加時に旧世代モデル族が壊れないことを軽量ドライテストで保証する。

### T1175 [中][アーキテクチャ][設計] `src/python/convert/families/family.py` のモデル族登録インターフェースに必須能力宣言（supports_kv_q8, supports_branch_state, supports_speculative 等）を追加 — 状態: **未着手**
- 背景: 新アーキテクチャ追加時の機能対応表をコードから自動導出できるようにする。

### T1176 [中][アーキテクチャ][推論] Speculative Decoding（`engine/speculative.py`）のドラフトモデル不一致（語彙サイズ・BOS/EOS 差）時の安全な自動無効化と診断表示 — 状態: **未着手**
- 背景: 誤ったドラフト組合せで無意味トークンやクラッシュが起きるのを防ぐ。

### T1177 [中][アーキテクチャ][推論] Speculative Decoding の受理率（acceptance rate）低下時の動的ドラフト長（K）調整ロジックとベンチマーク検証 — 状態: **未着手**
- 背景: 難タスクでドラフト外れが続く場合に通常デコードより遅くなる逆転現象を防ぐ。

### T1178 [中][アーキテクチャ][推論] `ngram_ple.py`（N-gram / PLE キャッシュ）のヒット率計測とメモリ上限超過時の LRU 退避テスト追加 — 状態: **未着手**
- 背景: 長時間セッションでのキャッシュ肥大化を防ぐ。

### T1179 [中][アーキテクチャ][推論] `pointer_head.py` / `joint_head.py` / `pfml.py` の単体テストカバレッジ拡充と数値境界検証 — 状態: **未着手**
- 背景: 特殊ヘッド群の回帰耐性を高める。

### T1180 [中][アーキテクチャ][推論] Sliding Window Attention のリングバッファ折り返し（`pos >= sliding_window`）時の CPU/WebGPU 出力完全一致テスト — 状態: **未着手**
- 背景: ウィンドウ長超過後にのみ発症するリングインデックスバグを自動検知する。

### T1181 [中][アーキテクチャ][推論] RoPE スケーリング全方式（linear / dynamic / yarn / llama3 / longrope / irope）の Python/WASM/WGSL 3 経路一致テストマトリクス構築 — 状態: **未着手**
- 背景: RoPE 実装差による長文劣化を一括検証できるテスト表を作る。

### T1182 [中][アーキテクチャ][推論] GQA / MQA（`n_kv_heads = 1` や `n_heads / n_kv_heads = 8` 等の極端比率）におけるアテンションカーネル境界テスト拡充 — 状態: **未着手**
- 背景: 極端な GQA 比率の新モデルでのヘッドマッピング誤りを防ぐ。

### T1183 [中][アーキテクチャ][推論] QK-Norm（Query/Key RMSNorm）採用モデル群（Qwen3 / Gemma3 / Llama4 等）の正規化位置・epsilon 適用順序の統一テスト — 状態: **未着手**
- 背景: RoPE 適用前後の QK-Norm 順序ミスを防ぐ。

### T1184 [中][アーキテクチャ][推論] Sink Tokens（Attention Sink）やコンテキスト自動圧縮（`context_window.py`）発動時のシステムプロンプト保持保証テスト — 状態: **未着手**
- 背景: 長文対話でコンテキスト上限に達した際にシステム指示が欠落して人格・書式が崩れるのを防ぐ。

### T1185 [低][アーキテクチャ][検証] 全 18 モデル族に対する「極小ダミー重み生成 → 変換 → 推論 → 状態リセット → 再推論」の一貫性スモークマトリクス追加 — 状態: **未着手**
- 背景: 外部モデルダウンロードなしで全モデル族のエンドツーエンド健全性を数秒で検証する。

### T1186 [低][アーキテクチャ][検証] MoE モデルのエキスパートオンデマンドロード（`expert_index.py`）における OPFS ランダムアクセス遅延とキャッシュヒット率計測 — 状態: **未着手**
- 背景: 大型 MoE モデルを限られた RAM で動かす際のボトルネックを定量化する。

### T1187 [低][アーキテクチャ][検証] マルチトークン予測（MTP）ヘッド対応に向けたアーキテクチャ拡張ポイントの設計メモ作成 — 状態: **未着手**
- 背景: DeepSeek / 次世代モデルで普及する MTP を既存 speculative 基盤へ接続する方針を整理する。

### T1188 [低][アーキテクチャ][検証] 非標準 `head_dim`（64/80/96/128/192/256 以外の値）に対する CPU/GPU カーネルの自動対応または明示的フォールバック検証 — 状態: **未着手**
- 背景: 一部モデル（例: `head_dim=72` や `112`）での暗黙メモリ破壊を防ぐ。

### T1189 [低][アーキテクチャ][検証] バイアス付き線形層（`q_bias` / `k_bias` / `v_bias` / `o_bias`）の有無混在モデルでの融合カーネル（fused QKV）正当性検証 — 状態: **未着手**
- 背景: バイアス加算漏れによる精度劣化を防ぐ。

### T1190 [低][アーキテクチャ][検証] ハイブリッドモデル（Attention + RNN/SSM/Conv）における KV キャッシュ使用量表示（`#context-meter`）の正確なメモリ計算対応 — 状態: **未着手**
- 背景: 定数メモリ層を通常 KV と誤算して残りコンテキスト表示が歪むのを修正する。

### T1191 [低][アーキテクチャ][検証] モデル族別の既知制約（最大コンテキスト・対応バックエンド・推奨量子化）を `docs/notes/adding/family.md` とコード事実表から自動生成 — 状態: **未着手**
- 背景: ドキュメントと実装の乖離をなくす。

### T1192 [低][アーキテクチャ][検証] 1-bit / 1.58-bit / 2-bit 超低ビットモデルでの温度・繰り返しペナルティ推奨プリセット（`presets.py`）の品質評価 — 状態: **未着手**
- 背景: 超低ビット特有のループ発散を抑える既定サンプラ設定を検証する。

### T1193 [低][アーキテクチャ][検証] 並列アテンション＋FFN（Parallel Residual: GPT-J / StableLM / Gemma 派生）構成の GPU 融合ステップ検証 — 状態: **未着手**
- 背景: 並列残差層の計算順序ミスを防ぐ。

### T1194 [低][アーキテクチャ][検証] 埋め込みスケーリング（`sqrt(d_model)`）や残差スケーリング係数を持つモデル族（Gemma / PLaMo / BitNet）の変換・推論一貫性監査 — 状態: **未着手**
- 背景: スケーリング二重適用や適用漏れを防ぐ。

### T1195 [低][アーキテクチャ][ドキュメント] `docs/notes/learned/models.md` に Llama 4・RWKV-7・DeepSeek MLA・Gemma 4 の実装ノウハウを追記 — 状態: **未着手**
- 背景: 最新世代アーキテクチャの知見をチーム・エージェント向けに定着させる。

### T1196 [最優先][Python][保守] 1,089 行の最大 Python ファイル `src/python/engine/structured_doc.py` をパーサ・スキーマ検証・出力整形へ責務分割 — 状態: **未着手**
- 背景: リポジトリ内最大のソースファイル（1,089 行）であり変更影響が広すぎる。機能単位へ分割し単体テストを充実させる。

### T1197 [高][Python][保守] 972 行の `src/python/engine/grammar.py` を GBNF 字句/構文解析・JSON Schema コンパイラ・トークンマスク評価へ分割 — 状態: **未着手**
- 背景: 構造化出力の中核モジュールを整理し、複雑な JSON Schema でのバグ調査を容易にする。

### T1198 [高][Python][保守] 913 行の `src/python/engine/sampler.py` をロジットプロセッサ（ペナルティ/バイアス）・確率分布変換・サンプリング戦略へ分割 — 状態: **未着手**
- 背景: サンプラ拡張時の見通しを改善し、各プロセッサを独立テスト可能にする。

### T1199 [高][Python][保守] 695 行の `src/python/engine/mcp_server.py` と 643 行の `src/python/engine/tools.py` のプロトコル処理とツール実装を分離 — 状態: **未着手**
- 背景: MCP プロトコル仕様更新と個別ツール追加を独立して保守できるようにする。

### T1200 [高][Python][保守] 569 行の `src/python/engine/kv_cache.py` を FP32/FP16 密キャッシュ・Q8_0 量子化キャッシュ・スライディング/分岐管理へ分割 — 状態: **未着手**
- 背景: KV キャッシュの多様化に伴う条件分岐の複雑さを低減する。

### T1201 [高][Python][保守] 550 行の `src/python/engine/model.py`（48 コミット）と 548 行の `layout.py`・525 行の `layers.py` の循環参照回避と責務整理 — 状態: **未着手**
- 背景: 高変更集中コアファイルをスリム化し、`T967` 循環インポートゲートとの親和性を高める。

### T1202 [高][Python][FFI] `src/python/engine/ffi_bridge.py` 経由の全 JS↔Python 境界で `PyProxy.destroy()` 漏れゼロを検証するストレステスト（1000 連続呼び出し）追加 — 状態: **未着手**
- 背景: `6d1d25c8` のゼロコピー FFI / PyProxy リークガードを長時間チャット・連続生成シナリオでも検証する。

### T1203 [高][Python][FFI] Pyodide 内の NumPy 配列から JS `Float32Array` / `Uint8Array` へのゼロコピービュー取得時における WASM メモリ再配置（`memory.grow`）後ダングリング対策監査 — 状態: **未着手**
- 背景: WASM ヒープ拡張後にキャッシュ済み TypedArray ビューが detached になる罠を全 FFI 境界で点検する。

### T1204 [高][Python][品質] Python 3.12 / 3.13 / 3.14 マルチバージョン互換性（`pyright` strict + `ruff` + `pytest`）の自動テスト検証強化 — 状態: **未着手**
- 背景: `81f9da54`・`f61099d5` で遭遇した Python 3.14 / NumPy 2.5 互換問題を継続的に予防する。

### T1205 [高][Python][品質] `src/python/engine/` 全 86 モジュールの単体テストカバレッジ棚卸しとカバレッジ 50% 未満モジュールの優先引き上げ — 状態: **未着手**
- 背景: テストの薄いモジュールを特定し、`T946` カバレッジラチェットを段階的に引き上げる。

### T1206 [中][Python][保守] 570 行の `src/python/engine/decide.py` の端末判定ルールを表形式データと評価エンジンへ分離 — 状態: **未着手**
- 背景: 新端末・新ブラウザ追加時に条件分岐ネストが増えない構造へ改善する。

### T1207 [中][Python][保守] 569 行の `src/python/engine/tool_calling.py` のモデル族別ツール呼び出しパーサ（Llama / Qwen / Gemma / Hermes 等）をプラグイン登録化 — 状態: **未着手**
- 背景: 新モデル族のツール呼び出し書式追加を 1 ファイル・1 登録で完結させる。

### T1208 [中][Python][性能] Pyodide 起動時の 5 分割 ZIP（`engine.zip` 等）展開・`sys.path` 登録・遅延 `import` 時間プロファイルと不要トップレベル import 削減 — 状態: **未着手**
- 背景: 使わないサブシステム（ASR/MCP/翻訳等）のモジュールが起動時に import されていないことを検証する。

### T1209 [中][Python][品質] `src/python/engine/worker_rpc.py` と `worker_state.py` のメッセージ型定義を `scripts/gen_schema.py` から TS 型へ自動生成・同期 — 状態: **未着手**
- 背景: Worker RPC メッセージの Python/TS 間の型ズレを構造的に排除する。

### T1210 [中][Python][品質] `src/python/engine/gpu_plan.py` / `gpu_tape.py` / `gpu_layouts.py` / `gpu_shaders.py` の統合契約テスト拡充 — 状態: **未着手**
- 背景: Python 正本が生成する GPU 実行計画・レイアウト表の整合性を単体テストで厳密検証する。

### T1211 [中][Python][品質] `src/python/engine/forward_plan.py` / `plan.py` / `arch_setup.py` の重複計画ロジック棚卸しと整理 — 状態: **未着手**
- 背景: 計画生成の責務重複を解消し、新層追加時の修正漏れを防ぐ。

### T1212 [中][Python][品質] `src/python/engine/generation.py` のストップシーケンス検出（マルチトークン跨ぎ・UTF-8 部分バイト境界）エッジケーステスト拡充 — 状態: **未着手**
- 背景: ストップ文字列がトークン境界を跨いだ際に出力が途中切れ・漏れを起こすバグを防ぐ。

### T1213 [中][Python][品質] `src/python/engine/repetition.py`（繰り返しペナルティ・frequency/presence penalty・no_repeat_ngram）の計算量 O(N) 化と長文性能検証 — 状態: **未着手**
- 背景: 長文生成後半で繰り返しペナルティ計算がボトルネックにならないことを保証する。

### T1214 [中][Python][品質] `src/python/engine/branches.py` の会話木構造（深分岐・削除・マージ・JSON シリアライズ往復）の不変条件テスト拡充 — 状態: **未着手**
- 背景: ブランチ切替・再生成を繰り返した際の親ノード参照切れや孤児ノード発生を防ぐ。

### T1215 [中][Python][品質] `src/python/engine/history.py` の会話履歴検索・タグ付け・エクスポート/インポート（JSON/Markdown）の破損データ耐性テスト — 状態: **未着手**
- 背景: 旧形式や不完全な履歴データ読込でも UI がクラッシュしないことを保証する。

### T1216 [中][Python][品質] `src/python/engine/presets.py` のタスク別プリセット（会話・コード・翻訳・要約・創作）のパラメータ妥当性自動検証 — 状態: **未着手**
- 背景: 範囲外の temperature や top_p が混入しないことを契約テストで担保する。

### T1217 [中][Python][品質] `src/python/engine/diagnostics.py` / `support_report.py` の診断出力に対する個人情報・API キー・ローカルパス自動マスク検証テスト — 状態: **未着手**
- 背景: ユーザーがサポート報告を共有する際に機密情報が誤送信されないようにする。

### T1218 [中][Python][品質] `src/python/engine/tensors.py` / `dtypes.py` / `packing.py` の境界値（サイズ 0・1 要素・非アライン）変換テスト拡充 — 状態: **未着手**
- 背景: テンソル操作ユーティリティの堅牢性を高める。

### T1219 [中][Python][品質] `src/python/engine/gpufit.py` のデバイス別 VRAM/RAM 収容判定（2B 2 重配置 vs 3B+ GPU 単独 6.5 GiB 閾値）の全端末プロファイル回帰テスト — 状態: **未着手**
- 背景: Xiaomi 13T Pro・iPhone SE・Chromebook 4GB・Desktop GPU すべての判定結果を表テストで固定する。

### T1220 [中][Python][品質] `src/python/engine/thermal.py` のモバイル長時間推論時サーマルスロットリング検知（tok/s 急落検知）とクールダウン休止制御のテスト拡充 — 状態: **未着手**
- 背景: スマホ筐体発熱による OS 強制終了を防ぐ制御ロジックを検証する。

### T1221 [低][Python][品質] `scripts/gen_schema.py`（616 行）のコード生成出力に対する決定論性（ソート順・改行固定）および差分チェックの厳格化 — 状態: **未着手**
- 背景: 実行環境差異による不要な生成ファイル差分を防ぐ。

### T1222 [低][Python][品質] `scripts/python_facts.py` の生成対象 `src/runtime/built/facts/*.ts` の未使用エクスポート棚卸しと削減 — 状態: **未着手**
- 背景: 使われなくなった事実表エントリを整理し生成物サイズを抑える。

### T1223 [低][Python][品質] `src/python/engine/proxy.py` と `external.py` のエラー伝播（Python 例外 → JS 構造化エラー）統一とスタックトレース可読化 — 状態: **未着手**
- 背景: Pyodide 越しの例外が原因不明の `PythonError` にならず、ユーザーにも開発者にも分かりやすく伝わるようにする。

### T1224 [低][Python][品質] 全 Python ソースの `ruff` ルール拡張（`B` bugbear / `UP` pyupgrade / `SIM` simplify 等）の段階的導入検討 — 状態: **未着手**
- 背景: 静的解析でバグの温床を自動検出する範囲を広げる。

### T1225 [低][Python][品質] `src/python/engine/openai_compat.py` の OpenAI Chat Completions API 互換フォーマット（SSE ストリーミング・usage・tool_calls）準拠テスト拡充 — 状態: **未着手**
- 背景: 外部クライアント連携時のプロトコル不整合を防ぐ。

### T1226 [低][Python][品質] `src/python/engine/embed_protocol.py` の埋め込み iframe / Web Component 間メッセージ契約スキーマ検証強化 — 状態: **未着手**
- 背景: 不正メッセージやバージョン不一致による例外を防ぐ。

### T1227 [低][Python][品質] `src/python/engine/ui_panels.py` の状態遷移ロジックと TS 側 DOM 反映の結合契約テスト追加 — 状態: **未着手**
- 背景: Python 正本で計算する UI パネル状態と実 DOM のズレを検知する。

### T1228 [低][Python][性能] Python 側 `tokenizer.py` の大量トークン一括エンコード・デコード時のメモリコピー回数削減 — 状態: **未着手**
- 背景: 長文 RAG コンテキスト投入時の前処理レイテンシを短縮する。

### T1229 [低][Python][品質] `src/python/engine/compare.py` の複数モデル同時比較における公平な乱数シード固定・統計指標（TTFT・tok/s・総時間）算出テスト — 状態: **未着手**
- 背景: 比較モードの結果再現性と指標精度を保証する。

### T1230 [低][Python][品質] `src/python/engine/schema_record.py` の JSON Schema バリデーションエラー位置情報（JSONPath）表示改善 — 状態: **未着手**
- 背景: スキーマ違反時の原因箇所を即座に把握できるようにする。

### T1231 [高][マルチモーダル][Vision] 666 行に肥大化した `src/page/image.ts` を画像リサイズ/EXIF 回転補正・動画フレーム抽出・UI プレビューへ分割 — 状態: **未着手**
- 背景: モバイル撮影画像の処理と UI 制御が混在する巨大ファイルを分離し保守性を高める。

### T1232 [高][マルチモーダル][Vision] iPhone / Android 撮影写真（HEIC / 超高解像度 12MP〜50MP / EXIF 回転付き）のデコード・ダウンサンプリング時のメモリピーク抑制とフォールバック検証 — 状態: **未着手**
- 背景: スマホの 50MP 写真を直接 Canvas 展開するとモバイルタブが OOM クラッシュするため、`createImageBitmap` リサイズと上限ガードを徹底する。

### T1233 [高][マルチモーダル][Vision] `src/python/engine/mmproj_budget.py` の画像タイル数・解像度予算計算とモバイル RAM 上限（`deviceMemory=4/8`）連動検証 — 状態: **未着手**
- 背景: 複数画像同時添付時のトークン爆発・OOM を未然に防ぐ。

### T1234 [高][マルチモーダル][Vision] `src/python/engine/mmproj.py` / `mmproj_vision.py` の非対応モデル選択時における画像添付無効化・明確なガイダンス表示テスト — 状態: **未着手**
- 背景: テキスト専用モデルに画像を渡した際のサイレント無視やクラッシュを防ぐ。

### T1235 [高][マルチモーダル][Audio] `src/page/audio.ts` のマイク録音（`MediaRecorder`）における Safari（`audio/mp4`）vs Chrome/Android（`audio/webm;codecs=opus`）MIME 交渉と 16kHz PCM デコード検証 — 状態: **未着手**
- 背景: ブラウザごとの録音フォーマット差異で音声入力が失敗する問題を防ぐ。

### T1236 [高][マルチモーダル][Audio] マイク権限拒否・デバイス未接続・バックグラウンド移行時の録音自動停止と `MediaStreamTrack.stop()` 確実解放テスト — 状態: **未着手**
- 背景: 録音終了後もブラウザタブにマイク使用中インジケータが残り続けるリークを防ぐ。

### T1237 [高][マルチモーダル][ASR] Whisper / Moonshine オフライン ASR（`src/python/engine/asr.py` / `T958`）の無音・雑音・30 秒超長尺音声チャンク分割時のハルシネーション抑制検証 — 状態: **未着手**
- 背景: 無音区間で同じフレーズを無限反復する Whisper 特有の現象を抑制・テストする。

### T1238 [中][マルチモーダル][ASR] ASR 出力の SRT / VTT 字幕タイムスタンプ単調増加・重複防止・特殊文字エスケープ検証テスト拡充 — 状態: **未着手**
- 背景: 生成字幕ファイルを外部プレイヤーで読み込んだ際のパースエラーを防ぐ。

### T1239 [中][マルチモーダル][ASR] `src/page/asr-panel.ts` の文字起こし結果からチャット入力欄へのハンドオフ（`T955` 連携）のモバイル狭小画面操作性検証 — 状態: **未着手**
- 背景: スマホでの音声→文字起こし→LLM 質問の一連フローを滑らかにする。

### T1240 [中][マルチモーダル][TTS] `src/python/engine/tts.py` の日本語・英語混在テキスト読み上げ前処理（URL・コードブロック・Markdown 記号の読み飛ばし）改善とテスト — 状態: **未着手**
- 背景: チャット応答を音声読み上げした際に記号や URL をそのまま読み上げて聞きづらくなる問題を解消する。

### T1241 [中][マルチモーダル][TTS] ストリーミング生成中の文単位逐次 TTS キュー再生と「停止」押下時の即時音声キャンセル保証 — 状態: **未着手**
- 背景: 応答停止後も読み上げ音声が鳴り続ける UX 不具合を防ぐ。

### T1242 [中][マルチモーダル][Video] `src/python/engine/video.py` の動画キーフレーム抽出におけるフレーム数上限・長時間動画（> 10 分）の高速シーク・タイムアウト防御 — 状態: **未着手**
- 背景: 長尺動画添付時のブラウザフリーズを防ぐ。

### T1243 [中][マルチモーダル][Vision] Vision エンコーダ（ViT）推論の CPU vs WebGPU（`vit_attn.wgsl` / `vit_patch_embed.wgsl`）数値一致テスト追加 — 状態: **未着手**
- 背景: 画像特徴量抽出のバックエンド間誤差による回答品質低下を防ぐ。

### T1244 [中][マルチモーダル][Vision] クリップボードからの画像ペースト（`Ctrl+V` / モバイル貼り付け）およびドラッグ＆ドロップの複数画像処理テスト拡充 — 状態: **未着手**
- 背景: スクリーンショット貼り付けによる即時質問フローの信頼性を高める。

### T1245 [中][マルチモーダル][Vision] 透過 PNG / WebP / アニメーション GIF 添付時の白背景合成・先頭フレーム抽出の安全な変換処理検証 — 状態: **未着手**
- 背景: 透過チャネルによる黒潰れや異常ピクセル値を防ぐ。

### T1246 [中][マルチモーダル][Audio] `src/python/engine/audio.py` のメルスペクトログラム算出（FFT 窓関数・リサンプリング）を NumPy/Python 参照値と精度比較テスト — 状態: **未着手**
- 背景: 音声前処理の数値精度を固定し ASR 誤認識を防ぐ。

### T1247 [中][マルチモーダル][Audio] 30 秒上限を超える音声ファイル添付時のトリミングまたは分割処理ガイダンスとエラーハンドリング整備 — 状態: **未着手**
- 背景: 上限超過時に無言で失敗せずユーザーへ分かりやすく案内する。

### T1248 [中][マルチモーダル][ImageGen] `src/python/engine/image_gen.py` の生成進捗通知・キャンセル・出力解像度上限ガードの単体テスト追加 — 状態: **未着手**
- 背景: 画像生成系機能のリソース消費と中断安全性を担保する。

### T1249 [中][マルチモーダル][Vision] マルチモーダル会話のブランチ切替・履歴保存時における添付画像サムネイル圧縮保存と OPFS 容量管理 — 状態: **未着手**
- 背景: 履歴に原寸画像を保存してストレージが圧迫される問題を防ぐ。

### T1250 [中][マルチモーダル][Audio] Web Speech API 音声入力（`#voice-mic`）非対応ブラウザ（Firefox 等）でのオフライン ASR（Whisper/Moonshine）自動切替導線整備 — 状態: **未着手**
- 背景: ブラウザ依存の音声認識が使えない環境でもシームレスに音声入力できるようにする。

### T1251 [低][マルチモーダル][Vision] OCR ユースケース（文書・レシート・コード画面）向けの高解像度タイル優先プリセット追加検討 — 状態: **未着手**
- 背景: 文字認識精度を上げるための解像度配分オプションを整える。

### T1252 [低][マルチモーダル][Audio] 音声添付プレビュープレイヤーの波形/シークバー最小タップ領域とキーボード操作（Space 再生/一時停止）対応 — 状態: **未着手**
- 背景: アクセシビリティ基準を満たす音声プレビュー UI を整える。

### T1253 [低][マルチモーダル][Vision] カメラ直接起動（`capture="environment"`）オプションのモバイル添付シート統合検討 — 状態: **未着手**
- 背景: スマホで目の前の資料を撮影してそのまま質問する動線を短縮する。

### T1254 [低][マルチモーダル][ASR] Whisper ファミリー変換（`src/python/convert/families/whisper.py`）の multilingual / `.en` / turbo モデル変換回帰テスト拡充 — 状態: **未着手**
- 背景: Whisper バリアント別のトークン・メルフィルタ数（80 vs 128）の違いを網羅検証する。

### T1255 [低][マルチモーダル][Vision] 画像添付時の `alt` テキスト・ファイル名表示と削除後の `URL.createObjectURL` 確実 `revokeObjectURL` リーク防止チェック — 状態: **未着手**
- 背景: Blob URL 解放漏れによる長期利用時のメモリリークを防ぐ。

### T1256 [低][マルチモーダル][Video] WebM / MP4 コーデック非対応動画ファイル読込時の明確なエラーメッセージ表示テスト — 状態: **未着手**
- 背景: ブラウザがデコードできないコンテナ形式を分かりやすく通知する。

### T1257 [低][マルチモーダル][Audio] 録音中の自動ゲイン/ノイズ抑制設定（`echoCancellation` / `noiseSuppression`）の切替と ASR 精度影響評価 — 状態: **未着手**
- 背景: 騒音環境下での音声認識率を改善する。

### T1258 [低][マルチモーダル][Vision] PDF 添付時のページ画像化（Vision 入力）とテキスト抽出（RAG 入力）の自動判別・選択 UI 改善 — 状態: **未着手**
- 背景: スキャン PDF をテキスト抽出して空になるケースを分かりやすく救済する。

### T1259 [低][マルチモーダル][TTS] TTS 話速・声質設定の永続化（設定シート連携）と端末再訪時の復元テスト — 状態: **未着手**
- 背景: 読み上げ設定がリロードでリセットされないようにする。

### T1260 [低][マルチモーダル][テスト] マルチモーダル全経路（画像・音声・動画・ASR）のモックメディアを使った高速結合テストスイート整備 — 状態: **未着手**
- 背景: 実マイク・実カメラなしでも CI で全マルチモーダル UI/Worker 連携を継続検証する。

### T1261 [最優先][セキュリティ][Python] Python コード実行サンドボックス（`tools.py` / `code-interpreter.ts`）の `SIGALRM` 競合修正（`b32a629d`）を踏まえたタイムアウト・無限ループ・メモリ上限・ファイルアクセス隔離テスト強化 — 状態: **未着手**
- 背景: ユーザー生成コードのブラウザ内 Pyodide 実行でタイムアウト後処理レースや無限再帰・ヒープ枯渇が起きないことを厳密テストで保証する。

### T1262 [高][RAG][Python] `src/python/engine/rag_hybrid.py` の BM25 + ベクトル検索 RRF（Reciprocal Rank Fusion）重み・日本語形態素/N-gram 分割精度のベンチマークとテスト拡充 — 状態: **未着手**
- 背景: 英語スペース区切り前提の BM25 だと日本語ドキュメント検索再現率が落ちるため、日本語 CJK バイグラム/文字 N-gram 処理精度を検証する。

### T1263 [高][RAG][Python] `src/python/engine/document_chunker.py` のコードファイル（Python/TS/Rust/Markdown 見出し）構造認識チャンキングとオーバーラップ境界テスト — 状態: **未着手**
- 背景: 関数定義やコードブロックの途中で不自然に分割されて RAG 回答精度が下がるのを防ぐ。

### T1264 [高][RAG][Python] `src/python/engine/rag.py` の大量ドキュメント添付（100 ファイル・数 MB 超）時のインデックス構築メモリ上限と逐次進捗キャンセル対応 — 状態: **未着手**
- 背景: 大きなソースツリー添付時のブラウザ固まり・OOM を防ぐ。

### T1265 [高][RAG][UI] RAG 引用（`#rag-citations`）クリック時の元チャンク本文・ファイル名・行番号プレビュー表示とモバイル狭小画面対応 — 状態: **未着手**
- 背景: 引用元をユーザーが即座に検証できる UX を狭小画面でも崩さず提供する。

### T1266 [高][構造化出力][Python] `src/python/engine/grammar.py` の JSON Schema 制約（`anyOf` / `oneOf` / `$ref` 再帰定義 / `minLength` / `pattern`）カバレッジ拡充と不正スキーマ防御 — 状態: **未着手**
- 背景: 再帰 `$ref` や複雑な正規表現による状態爆発・ハングを防ぐ上限ガードを追加する。

### T1267 [高][構造化出力][性能] GBNF / JSON Schema トークンマスク生成の 150K〜256K 語彙モデル（Qwen3 / Gemma3-4）における 1 トークンあたり評価レイテンシ最適化 — 状態: **未着手**
- 背景: 巨大語彙モデルで毎ステップ全語彙スキャンすると生成速度が激減するため、キャッシュ・プレフィックス木最適化を検証する。

### T1268 [高][ツール][Python] `src/python/engine/tool_calling.py` のマルチターンツール実行ループにおける無限呼び出し防止（最大ステップ数・同一引数ループ検知） — 状態: **未着手**
- 背景: 小型モデルが同じツールを延々呼び続けるループを安全に打ち切る制御をテスト化する。

### T1269 [高][MCP][セキュリティ] `src/python/engine/mcp_client.py` / `mcp_server.py` の外部 MCP サーバ接続時の CORS / タイムアウト / 応答サイズ上限 / ツール実行前確認 UI のテスト強化 — 状態: **未着手**
- 背景: 悪意あるまたは応答遅延する外部 MCP サーバによるハング・不正操作を防ぐ。

### T1270 [中][RAG][Python] `src/python/engine/embeddings.py` の埋め込みキャッシュ（同一ドキュメント再添付時のハッシュ再利用）と OPFS 永続化検証 — 状態: **未着手**
- 背景: 同じ資料を再質問するたびに埋め込みを再計算する無駄を省く。

### T1271 [中][RAG][Python] `src/python/engine/document.py` の PDF / DOCX / CSV / JSON / HTML テキスト抽出における文字化け（Shift_JIS / EUC-JP / BOM 付き UTF-8）耐性テスト — 状態: **未着手**
- 背景: 日本語レガシー文字コードの添付ファイルで例外が出ないようにする。

### T1272 [中][RAG][UI] `src/page/rag-panel.ts` の検索モード切替（Hybrid / BM25 / Vector）と添付シート内ミラー `<select id="attach-rag-mode">` の双方向同期回帰テスト — 状態: **未着手**
- 背景: `T978.2.2` で導入したミラー選択 UI の同期ズレを防ぐ。

### T1273 [中][構造化出力][Python] `src/python/engine/structured_doc.py` の出力修復（途中打ち切り JSON の安全な閉じ括弧補完・部分結果返却）テスト拡充 — 状態: **未着手**
- 背景: `max_tokens` 到達で JSON が途中で切れた際の graceful 処理を保証する。

### T1274 [中][コード実行][UI] `src/page/code-interpreter.ts` の実行結果（標準出力・エラー・Matplotlib 画像/表）の XSS 無害化（DOMPurify）と長大出力折りたたみ表示 — 状態: **未着手**
- 背景: モデル生成コードの出力による DOM 崩れ・スクリプト注入を防ぐ。

### T1275 [中][ツール][Python] ツール呼び出し引数の JSON パース失敗時（シングルクォート・末尾カンマ・マークダウンフェンス混入）の寛容リペアと再試行テスト — 状態: **未着手**
- 背景: 小型量子化モデルが出しがちな微細な JSON 構文崩れを救済する。

### T1276 [中][RAG][Python] RAG コンテキスト注入時のトークン予算自動配分（`context_window.py` 連携）と長文チャンクの優先度順トリミング検証 — 状態: **未着手**
- 背景: RAG チャンクがプロンプト上限を押し出して回答余白がゼロになるのを防ぐ。

### T1277 [中][RAG][テスト] 検索品質回帰ミニベンチ（日英 20 クエリ・Recall@5 / MRR 計測）を Python 単体テストスイートに追加 — 状態: **未着手**
- 背景: チャンキングや BM25 調整で検索精度が劣化していないか定量確認できるようにする。

### T1278 [中][MCP][Python] MCP プロトコルバージョンネゴシエーション・リソース購読・プロンプトテンプレート機能の互換テスト拡充 — 状態: **未着手**
- 背景: MCP 仕様の更新に追従しつつ既存クライアントとの互換を保つ。

### T1279 [中][構造化出力][テスト] 主要モデル族（Llama / Qwen / Gemma）のチャットテンプレート適用下で JSON Schema 制約が特殊トークン（`<|eot_id|>` 等）と衝突しないことの検証 — 状態: **未着手**
- 背景: 終了トークンがマスクされて生成が止まらなくなる不具合を防ぐ。

### T1280 [中][コード実行][Python] コード実行サンドボックスでのパッケージ import 制限・ネットワーク遮断・仮想ファイルシステム読み書き境界テスト — 状態: **未着手**
- 背景: サンドボックス脱出や意図しない外部通信が起きないことを検証する。

### T1281 [低][RAG][UI] 添付ドキュメント一覧での個別チャンク数・トークン数プレビューと一括クリアボタンの操作性確認 — 状態: **未着手**
- 背景: どの資料がどれだけコンテキストを消費しているか一目で分かるようにする。

### T1282 [低][構造化出力][UI] 設定パネルでの JSON Schema プリセット選択（表抽出・分類・要約 JSON）と構文エラー即時ハイライト — 状態: **未着手**
- 背景: 手書き JSON Schema の入力ミスを送信前に防ぐ。

### T1283 [低][ツール][Python] 内蔵ツール一覧（計算・日時・Python 実行・ドキュメント検索等）のオン/オフ個別トグルとシステムプロンプト自動反映 — 状態: **未着手**
- 背景: 不要なツール定義によるプロンプトトークン消費を抑える。

### T1284 [低][RAG][Python] 重複ドキュメント・ほぼ同一チャンク（高コサイン類似度）の自動重複排除（MMR: Maximal Marginal Relevance）評価 — 状態: **未着手**
- 背景: 似通った断片ばかり上位を占めて多様性が落ちるのを改善する。

### T1285 [低][MCP][ドキュメント] ブラウザ内 Pyodide LLM とローカル MCP サーバを連携させる設定手順・セキュリティ注意点を `docs/` に整備 — 状態: **未着手**
- 背景: 利用者が安全に MCP 連携を構築できるガイドを提供する。

### T1286 [低][コード実行][UI] コードブロック上の「Python で実行」ボタンのモバイル表示対応と実行中スピナー・キャンセル操作整備 — 状態: **未着手**
- 背景: 生成コードのワンタップ検証をスマホでも快適に行えるようにする。

### T1287 [低][RAG][Python] URL/テキスト直接貼り付けによる簡易ナレッジソース追加とオフライン再検索テスト — 状態: **未着手**
- 背景: ファイル保存の手間なくクリップボードテキストを RAG ソースにできるようにする。

### T1288 [低][構造化出力][Python] CSV / TSV / YAML 向け軽量文法プリセットの `grammar.py` 追加と出力パース検証 — 状態: **未着手**
- 背景: JSON 以外の構造化形式ニーズにも対応する。

### T1289 [低][ツール][テスト] ツール呼び出し失敗時のエラーフィードバックをモデルへ返して自己修正させる 2 ターン結合テスト追加 — 状態: **未着手**
- 背景: エラー結果を受け取ったモデルが適切に再試行できるフローを保証する。

### T1290 [低][RAG][性能] 大規模ドキュメント検索時の Web Worker 非同期実行維持（メインスレッド 0ms ブロック）計測テスト — 状態: **未着手**
- 背景: 検索処理が UI 応答性を阻害しないことを継続確認する。

### T1291 [最優先][ストレージ][安定性] `src/runtime/kept/opfs.ts`（530 行）の OPFS クォータ超過（`QuotaExceededError`）発生時の安全なロールバック・古いモデル LRU 提案・部分ファイル自動削除 — 状態: **未着手**
- 背景: モバイル端末は OPFS クォータが厳しく、容量枯渇時の途中破損ファイル残留が最も多い障害原因の一つ。

### T1292 [高][ストレージ][安定性] `src/page/multitab-locks.ts` / `multitab-sync.ts`（`T943`）の Web Locks API 未対応・プライベートブラウジング環境での安全なフォールバックとテスト強化 — 状態: **未着手**
- 背景: Safari プライベートモード等で `navigator.locks` や OPFS が制限された際の無言エラーを防ぐ。

### T1293 [高][ストレージ][安定性] `src/page/opfs-repair.ts` および `src/python/engine/cache_health.py` の破損チェックポイント自動検出・修復・孤児一時ファイル掃除の結合テスト拡充 — 状態: **未着手**
- 背景: ダウンロード中断やブラウザ強制終了後に残る壊れた OPFS エントリを自動復旧できるようにする。

### T1294 [高][ストレージ][保守] 581 行に肥大化した `src/page/checkpoint-transfer.ts` をエクスポート・インポート・チャンク検証・進捗 UI へモジュール分割 — 状態: **未着手**
- 背景: 大容量チェックポイントの入出力処理を分割しテスト容易性を高める。

### T1295 [高][ストレージ][互換性] Firefox / Safari / Chrome 間の OPFS `createSyncAccessHandle` 排他ロック競合とワーカー終了時 `close()` 確実実行の監査 — 状態: **未着手**
- 背景: Safari/Firefox は同期アクセスハンドル未クローズで再オープン不能になるため、全経路で `try/finally` クローズを保証する。

### T1296 [高][ストレージ][性能] 大容量モデル（4 GiB 超）の OPFS 分割書き出し・レジューム（中断位置からの再開ダウンロード）のバイト整合検証テスト — 状態: **未着手**
- 背景: 不安定なモバイル回線で途中切断しても最初からやり直さずに済むレジューム信頼性を高める。

### T1297 [中][ストレージ][UI] OPFS 使用量・モデル別占有サイズ・残り推定クォータ（`navigator.storage.estimate()`）のモバイル向けコンパクト管理パネル改善 — 状態: **未着手**
- 背景: スマホの容量を圧迫しているモデルを即座に確認・削除できるようにする。

### T1298 [中][ストレージ][Python] `src/python/engine/storage_plan.py` の `navigator.storage.persist()` 永続化リクエスト結果に応じた evicted 警告と再取得計画検証 — 状態: **未着手**
- 背景: OS によるキャッシュ自動退避が起き得る環境をユーザーへ分かりやすく伝える。

### T1299 [中][ストレージ][マルチタブ] 複数タブ同時オープン時にタブ A でモデル削除・設定変更した際のタブ B への `BroadcastChannel` 状態同期と UI 即時反映テスト — 状態: **未着手**
- 背景: 他タブで削除されたモデルを古いタブが参照してエラーになるレースを防ぐ。

### T1300 [中][ストレージ][マルチタブ] マルチタブで大型モデル同時推論を試みた際の Web Locks 待機状態表示・強制切替ダイアログの UX と E2E 検証 — 状態: **未着手**
- 背景: `T943` の OOM 競合防止がユーザーにとって「固まった」と誤解されない明確な状態表示を整える。

### T1301 [中][ストレージ][転送] チェックポイントのエクスポート/インポート（端末間移行）におけるストリーミング読み書きによる 2 GiB 超ファイル対応とメモリ上限テスト — 状態: **未着手**
- 背景: ファイル全体を一度に RAM へ読み込まずに転送できることを保証する。

### T1302 [中][ストレージ][安定性] IndexedDB（履歴・設定）と OPFS（モデル重み）の不整合状態からの起動時自動整合回復テスト — 状態: **未着手**
- 背景: 片方のストレージだけユーザー操作でクリアされた場合でも正常起動できるようにする。

### T1303 [中][ストレージ][安定性] Safari 7 日間未訪問ストレージ自動削除（ITP）への対策案内とキャッシュ再構築フローのスムーズ化 — 状態: **未着手**
- 背景: iOS Safari でモデルキャッシュが消えた際も 1 タップで再取得できる体験を整える。

### T1304 [中][ストレージ][セキュリティ] OPFS ファイル名・モデル ID のサニタイズ（パストラバーサル `../`・制御文字・長大名拒否）セキュリティ単体テスト追加 — 状態: **未着手**
- 背景: 不正なモデル ID やローカルファイル名による OPFS パス異常を防ぐ。

### T1305 [中][ストレージ][性能] OPFS からのモデル重み読み込み時のチャンクサイズ（4 MiB / 8 MiB / 16 MiB）別スループット計測と最適値検証 — 状態: **未着手**
- 背景: モデル切替時のロード時間（cold/warm start）を短縮する。

### T1306 [中][ストレージ][保守] `src/runtime/kept/opfs.ts` 内のサイレント `catch` 箇所を棚卸しし、構造化エラーコード付きログへ置き換え — 状態: **未着手**
- 背景: ストレージ障害の原因追跡を容易にする。

### T1307 [低][ストレージ][UI] ダウンロード中モデルの進捗バーに転送速度（MB/s）・残り時間（ETA）・キャンセルボタンを表示 — 状態: **未着手**
- 背景: 大容量モデル取得中の体感待ち時間を改善する。

### T1308 [低][ストレージ][テスト] モック OPFS 実装を用いた破損ファイル・権限エラー・クォータ満杯の異常系ユニットテスト群を `tests/runtime/` に追加 — 状態: **未着手**
- 背景: 実ブラウザのクォータ枯渇を再現せずに異常系を CI で高速テストできるようにする。

### T1309 [低][ストレージ][安定性] チェックポイントのメタデータヘッダと実ファイルサイズの高速起動時検証（フルハッシュ回避しつつ切り詰め検知） — 状態: **未着手**
- 背景: 起動速度を落とさずに不完全ファイルを確実に弾く。

### T1310 [低][ストレージ][マルチタブ] タブクラッシュ・強制リロード時に Web Lock が確実に自動解放されることのブラウザ E2E 検証 — 状態: **未着手**
- 背景: 死んだタブがロックを握り続ける事故がないことを確認する。

### T1311 [低][ストレージ][UI] オフライン状態（`navigator.onLine === false` / `OfflineBanner.tsx`）時のキャッシュ済みモデルのみフィルタ表示切替 — 状態: **未着手**
- 背景: 機内モード・オフライン環境で実行可能なモデルだけを即座に選べるようにする。

### T1312 [低][ストレージ][Python] `src/python/engine/multitab.py` の調停プロトコル状態機械に対する網羅的単体テスト拡充 — 状態: **未着手**
- 背景: タブ間メッセージ順序逆転や重複受信時の冪等性を保証する。

### T1313 [低][ストレージ][性能] モデルキャッシュ一覧取得時のディレクトリ走査コスト削減（軽量マニフェストキャッシュ併用） — 状態: **未着手**
- 背景: 多数のモデルを保存した端末での起動遅延を抑える。

### T1314 [低][ストレージ][転送] ローカルフォルダ読込（`src/page/folder.ts` / `local-loader.ts`）時の権限失効再要求ハンドリング改善 — 状態: **未着手**
- 背景: ページ再読込後に FileSystemDirectoryHandle の権限が切れた際の再許可フローを整える。

### T1315 [低][ストレージ][安定性] ブラウザのシークレット/プライベートウィンドウ判定とストレージ非永続警告バナーの簡潔表示 — 状態: **未着手**
- 背景: 保存されない環境であることを事前通知する。

### T1316 [低][ストレージ][保守] `src/page/persistence.ts` と `src/page/remembered.ts` の設定キー命名規約統一と旧キーマイグレーションテスト — 状態: **未着手**
- 背景: localStorage キーの散乱と旧設定の読み落としを防ぐ。

### T1317 [低][ストレージ][テスト] 履歴エクスポート JSON のスキーマ検証とインポート時重複マージテスト追加 — 状態: **未着手**
- 背景: バックアップ復元時の履歴重複や破損を防ぐ。

### T1318 [低][ストレージ][UI] キャッシュ一括削除（全モデル / 一時ファイルのみ）の確認ダイアログと削除後クォータ即時再表示 — 状態: **未着手**
- 背景: トラブルシュート時のクリーンアップを 1 操作で行えるようにする。

### T1319 [低][ストレージ][安定性] OPFS 未対応の旧ブラウザ環境でのインメモリフォールバック動作とモデルサイズ上限警告の確認 — 状態: **未着手**
- 背景: OPFS がない環境でも小型モデルがクラッシュせず動作することを保証する。

### T1320 [低][ストレージ][ドキュメント] OPFS・マルチタブ排他・キャッシュ修復のアーキテクチャ図と障害復旧手順を `docs/architecture.md` へ反映 — 状態: **未着手**
- 背景: ストレージ層の設計と運用知見を最新化する。

### T1321 [最優先][ランタイム][保守] 86 コミット・583 行の最頻変更ファイル `src/runtime/forward/engine.ts` のライフサイクル・状態遷移・推論ループを明確に責務分離 — 状態: **未着手**
- 背景: リポジトリ中コードファイル最多変更（86 コミット）のボトルネック。責務を分離し変更衝突と回帰リスクを根本低減する。

### T1322 [最優先][ランタイム][保守] 68 コミット・596 行の `src/runtime/forward/gpuside.ts` と 57 コミットの `alone.ts` の重複制御ロジック整理と共通契約抽出 — 状態: **未着手**
- 背景: GPU 側実行と単独実行の微妙な差異がバグの温床になっているため共通インターフェースを整理する。

### T1323 [高][ランタイム][安定性] Worker 予期せぬ終了（`worker.onerror` / OOM kill）検知時の自動再起動・直前モデル設定復元・ユーザー通知リカバリ（`src/page/recovery.ts` 連携）強化 — 状態: **未着手**
- 背景: モバイルブラウザによる Worker 強制終了後に UI が永久ローディング状態になるのを完全に防ぐ。

### T1324 [高][ランタイム][安定性] `src/runtime/worker/weights.ts`（55 コミット）と `runtime.ts`（44 コミット）の初期化競合（`T883` 同種レース）に対する並行ステートマシンテスト拡充 — 状態: **未着手**
- 背景: 高速連打によるモデル切替・キャンセル・再送信時のレースコンディションを自動テストで封じ込める。

### T1325 [高][ランタイム][メモリ] `src/runtime/forward/memory.ts`（41 コミット・522 行）のメモリ確保計画と解放シーケンスのリーク検査（連続モデル切替 10 回）テスト追加 — 状態: **未着手**
- 背景: WASM ヒープ・SharedArrayBuffer・GPU バッファの解放順序ミスによる累積メモリ増加を防ぐ。

### T1326 [高][ランタイム][保守] 45 コミット・531 行の `src/runtime/jobs.ts` のジョブ種別登録を宣言的テーブル化し新規ジョブ追加漏れ（`7019c48c` 同種ミス）を型レベルで防止 — 状態: **未着手**
- 背景: `7019c48c` で `q8_0_kv` / `rwkv7_wkv` の登録漏れが CI 失敗を招いた。網羅性チェック（`satisfies` / exhaustive switch）で再発を構造的に防ぐ。

### T1327 [高][ランタイム][保守] 48 コミットの `src/page/receiver.ts` の Worker イベントハンドラをドメイン別ディスパッチャへ整理し未処理メッセージ検知を追加 — 状態: **未着手**
- 背景: メッセージ種別増加に伴う巨大 switch 文の肥大化とハンドラ漏れを防ぐ。

### T1328 [高][ランタイム][性能] WebGPU 推論失敗時（非対応演算・シェーダコンパイル失敗・VRAM 不足）の CPU WASM シームレスフォールバックと理由表示の統合 E2E テスト — 状態: **未着手**
- 背景: どんな GPU 環境でも必ず応答が返る堅牢性をエンドツーエンドで保証する。

### T1329 [高][ランタイム][メモリ] Android 8GB RAM（Xiaomi 13T Pro）での 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の自動境界テストとメモリ計測ログ強化 — 状態: **未着手**
- 背景: 最優先ターゲット実機での OOM 防止ロジックを定量監視する。

### T1330 [中][ランタイム][安定性] `src/runtime/worker/convert.ts`（46 コミット）の変換キャンセル・タイムアウト・エラー復帰時のメモリ解放テスト拡充 — 状態: **未着手**
- 背景: 変換中断後に次モデルのロードが失敗する状態汚染を防ぐ。

### T1331 [中][ランタイム][プロトコル] `src/runtime/contracts/gpu/protocol.ts`（38 コミット）のメッセージバージョン管理と Transferable（`ArrayBuffer`）所有権移転検証 — 状態: **未着手**
- 背景: 意図しない大容量コピー発生や detached buffer 再利用エラーを契約テストで防ぐ。

### T1332 [中][ランタイム][安定性] COOP/COEP（Cross-Origin Isolation、`src/page/isolation.ts`）無効環境でのシングルスレッド WASM 自動フォールバックと速度影響ガイダンス検証 — 状態: **未着手**
- 背景: iframe 埋め込みやプロキシ経由で `crossOriginIsolated === false` になっても確実に動作することを保証する。

### T1333 [中][ランタイム][性能] トークン生成ストリーミングのメインスレッド描画バッチング（`requestAnimationFrame` 毎 1 回 DOM 更新）による高 tok/s 時の CPU 負荷低減 — 状態: **未着手**
- 背景: 100+ tok/s が出る小型モデルやデスクトップ GPU で 1 トークン毎の DOM 再レイアウトによるカクつきを防ぐ。

### T1334 [中][ランタイム][性能] プロンプト前処理（トークン化＋プリフィル）中の進捗バー（処理済みトークン / 総トークン）表示と途中キャンセル即応性検証 — 状態: **未着手**
- 背景: 長文プロンプト投入時に「固まったのか処理中なのか分からない」状態をなくす。

### T1335 [中][ランタイム][サーマル] `thermal.py` 検知によるサーマルスロットリング発生時の UI 控えめ通知とバックグラウンド一時停止オプション整備 — 状態: **未着手**
- 背景: モバイル長文生成時の発熱トラブルをユーザーに可視化する。

### T1336 [中][ランタイム][安定性] `AbortController` による生成中断がプリフィル中・デコード中・GPU 同期待ち中の全フェーズで 200ms 以内に完了することを検証 — 状態: **未着手**
- 背景: 停止ボタンを押しても止まらないストレスを排除する。

### T1337 [中][ランタイム][保守] `src/runtime/forward.ts`（41 コミット）のエクスポート整理と内部実装の隠蔽強化 — 状態: **未着手**
- 背景: 循環依存や内部 API 直接参照を防ぐ。

### T1338 [中][ランタイム][メモリ] ブラウザ `performance.measureUserAgentSpecificMemory()`（対応環境）を用いた推論前後ヒープ計測の診断レポート統合 — 状態: **未着手**
- 背景: 実測メモリ使用量を診断・ベンチマークへ自動記録できるようにする。

### T1339 [中][ランタイム][安定性] Worker 起動時のスクリプト読込失敗（オフライン・CDN 障害・CSP 違反）に対する明確なフォールバックエラー画面整備 — 状態: **未着手**
- 背景: Pyodide CDN 遮断時等に無反応にならず原因を明示する。

### T1340 [中][ランタイム][テスト] `tests/worker/worker-modules-check.ts` に全 Worker 状態遷移（idle→loading→ready→generating→aborted→error→recovered）の網羅検証を追加 — 状態: **未着手**
- 背景: 状態遷移バグをユニット段階で完全に潰す。

### T1341 [低][ランタイム][性能] モデル切替時に同一トークナイザ・同一バックエンドを再利用できる場合の Pyodide/WASM 再初期化スキップ確認 — 状態: **未着手**
- 背景: モデル比較時の切替レイテンシを短縮する。

### T1342 [低][ランタイム][安定性] 端末スリープ・ネットワーク復帰（`online` イベント）時のダウンロード自動再開検討 — 状態: **未着手**
- 背景: モバイルでの通信瞬断耐性を高める。

### T1343 [低][ランタイム][性能] GPU 単独配置モード時の CPU 側一時バッファ最小化とピーク RAM 削減効果計測 — 状態: **未着手**
- 背景: 3B〜7B モデルのモバイル動作限界を押し広げる。

### T1344 [低][ランタイム][保守] Worker プール（`src/runtime/worker/pool.ts`）のワーカー生成失敗時リトライ・段階的スレッド数縮退テスト追加 — 状態: **未着手**
- 背景: メモリ上限で 8 ワーカー作れない端末でも 4→2→1 へ安全に縮退して起動できるようにする。

### T1345 [低][ランタイム][観測性] 各推論ターンの TTFT・プリフィル tok/s・デコード tok/s・ピークメモリ・使用カーネルを構造化 JSON で診断履歴へ記録 — 状態: **未着手**
- 背景: 実機トラブル報告時の原因特定を迅速化する。

### T1346 [低][ランタイム][安定性] `window.addEventListener("unhandledrejection")` の捕捉とユーザー向け復旧案内トースト整備 — 状態: **未着手**
- 背景: 予期せぬ非同期例外をコンソールに埋もれさせず安全にリカバリする。

### T1347 [低][ランタイム][性能] Pyodide ロード中のスケルトン UI / フェーズ別ステータス表示（Pyodide 取得 → カーネル読込 → モデル準備）の改善 — 状態: **未着手**
- 背景: 初回起動の体感待機時間を改善する。

### T1348 [低][ランタイム][テスト] 仮想低メモリ環境（`deviceMemory=2/4/8` モック）でのモデル選択・配置自動判定の網羅テスト追加 — 状態: **未着手**
- 背景: 低 RAM 端末向けの安全ブレーキが常に機能することを保証する。

### T1349 [低][ランタイム][安定性] ページ離脱時（`pagehide`）の Worker・GPU リソース・OPFS ハンドル確実クリーンアップ検証 — 状態: **未着手**
- 背景: リロード連打時のリソース枯渇を防ぐ。

### T1350 [低][ランタイム][ドキュメント] Worker 状態遷移・メモリ配置・フォールバック優先順の最新仕様を `docs/architecture.md` へ反映 — 状態: **未着手**
- 背景: 開発者・エージェントが全体像を正確に把握できるようにする。

### T1351 [高][翻訳][Python] Firefox Translations Marian 翻訳（`marian.py` / `translation.py` / `translating.py`）の英日・日英長文段落における文分割（`sentence_stream.py`）精度と改行・記号保持テスト拡充 — 状態: **未着手**
- 背景: 略語（Dr., Mr., e.g., U.S.）や小数点・URL・箇条書きで誤分割されて翻訳品質が崩れるケースを防ぐ。

### T1352 [高][翻訳][性能] 翻訳モデル（en-ja-3.0 / ja-en-3.0 / ja-en-3.1）のショートリスト（shortlist）適用有無による語彙射影速度・BLEU/出力品質回帰テスト追加 — 状態: **未着手**
- 背景: ショートリストのロードミスやインデックスずれによる誤訳・速度劣化を自動検知する。

### T1353 [高][トークナイザ][Python] `src/python/convert/tokenizer.py` / `tokenizer_sp.py` / `gguf_tokenizer.py` の BPE / Unigram / WordPiece における特殊トークン分割防止（`added_tokens`）網羅テスト — 状態: **未着手**
- 背景: 特殊トークンが通常サブワードへ分解されるとチャットテンプレートやツール呼び出しが完全に破綻するため、全方式で保護を検証する。

### T1354 [高][トークナイザ][Python] マルチバイト UTF-8 文字（日本語漢字・絵文字・結合文字・4 バイト文字）が複数バイトフォールバックトークンに跨る際のストリーミングデコード文字化け（`U+FFFD`）ゼロ保証テスト — 状態: **未着手**
- 背景: 過去履歴でも頻発するストリーミング途中の文字化けを全トークナイザ実装で回帰テスト化する。

### T1355 [高][テンプレート][Python] `src/python/convert/template.py` の Jinja2 チャットテンプレート描画における主要 15 モデル族（Llama3/4, Qwen2.5/3/3.5, Gemma2/3/4, Phi3/4, Mistral, DeepSeek, LFM, PLaMo 等）のスナップショット回帰テスト拡充 — 状態: **未着手**
- 背景: システムプロンプト・複数ターン・ツール呼び出し・画像プレースホルダの各パターンで描画崩れを検出する。

### T1356 [中][テンプレート][セキュリティ] 悪意ある・無限ループを含むモデル同梱 `chat_template` Jinja2 文字列に対するサンドボックス実行・ループ回数上限防御テスト — 状態: **未着手**
- 背景: 信頼できないコミュニティ GGUF のテンプレート実行によるハング・任意コード実行を防ぐ。

### T1357 [中][トークナイザ][Python] `src/python/engine/pretokenize.py` のプリトークン化正規表現（GPT-4 / Llama3 / Qwen2 / Gemma 正規表現）の Python `regex` 実行性能と ReDoS 耐性検証 — 状態: **未着手**
- 背景: 極端な繰り返し記号入力でトークナイザが指数時間ハングする ReDoS を防ぐ。

### T1358 [中][トークナイザ][検証] `tests/runtime/tokenizer_json_check.py` の対象モデル族拡充と Hugging Face `tokenizers` 参照出力との 100% トークン ID 一致検証 — 状態: **未着手**
- 背景: 日本語・コード・絵文字・空白連続を含むコーパスで完全一致を保証する。

### T1359 [中][翻訳][UI] 翻訳モードでの原文/訳文のリアルタイム逐次ストリーミング表示とワンタップコピー・言語反転（英↔日）UI のモバイル対応確認 — 状態: **未着手**
- 背景: 狭小画面での翻訳操作性をチャット画面と同等水準に引き上げる。

### T1360 [中][翻訳][検証] `scripts/fetch_translations.py` のモデルチェックサム（SHA-256）検証・ミラー/リトライ処理・オフラインキャッシュ整合テスト拡充 — 状態: **未着手**
- 背景: Firefox Translations モデル取得時の破損や CI 一時障害耐性を高める。

### T1361 [中][トークナイザ][Python] SentencePiece Unigram トークナイザの Viterbi 最適分割と空白プレフィックス（`▁`）処理のエッジケーステスト拡充 — 状態: **未着手**
- 背景: 先頭空白・連続空白・タブ・改行での微妙なトークン差を検証する。

### T1362 [中][トークナイザ][Python] 大規模語彙（256K）トークナイザの起動時ロード時間とメモリ使用量プロファイル・遅延初期化最適化 — 状態: **未着手**
- 背景: Gemma 3/4 等の巨大トークナイザ読み込みがモバイル起動時間と RAM を圧迫するのを軽減する。

### T1363 [中][テンプレート][Python] Thinking / Reasoning モデル（Qwen3 `<think>`, DeepSeek `<think>`, Gemma 思考タグ）の思考ブロック分離パースと UI 折りたたみ表示の契約テスト強化 — 状態: **未着手**
- 背景: 閉じタグ欠落や途中停止時でも思考ブロックと回答本文が崩れないようにする。

### T1364 [中][翻訳][Python] 翻訳エンジンでのコードブロック・URL・数式・Markdown 構文を保護したまま本文だけ翻訳するプリ/ポストフィルタ検討 — 状態: **未着手**
- 背景: 技術文書翻訳時にコードやリンクが壊されるのを防ぐ。

### T1365 [中][トークナイザ][Python] チャットテンプレート内の `add_generation_prompt=True` と複数 EOS トークン（`eos_token_id` がリストのモデル）の停止判定網羅テスト — 状態: **未着手**
- 背景: Llama 3 / Gemma 等の複数 EOS モデルで生成が止まらない不具合を防ぐ。

### T1366 [中][翻訳][性能] Marian エンコーダ・デコーダのビームサーチ（beam=1 vs beam=4）速度・品質比較とモバイル既定値検証 — 状態: **未着手**
- 背景: モバイルでの実用速度と翻訳精度のバランスを確認する。

### T1367 [中][トークナイザ][Python] Tiktoken 互換・Byte-level BPE・NFKC 正規化あり/なしのトークナイザ変換テストケース拡充 — 状態: **未着手**
- 背景: 全角英数・半角カナ・合成濁点を含む日本語入力での予期せぬ正規化差を検証する。

### T1368 [中][翻訳][安定性] 翻訳入力が空文字・記号のみ・超長文（50,000 文字超）の際のメモリ上限・分割バッチ処理とエラーハンドリング検証 — 状態: **未着手**
- 背景: 極端な入力による翻訳ワーカーのハング・OOM を防ぐ。

### T1369 [低][翻訳][Python] Firefox Translations の追加言語ペア（中・韓・独・仏等）への拡張容易性評価と `fetch_translations.py` 設計整理 — 状態: **未着手**
- 背景: 将来の多言語展開に備え言語ペア定義をデータ駆動に保つ。

### T1370 [低][トークナイザ][テスト] ランダム Unicode ファジング（絵文字・RTL・サロゲート・結合文字）によるエンコード→デコード可逆性テスト追加 — 状態: **未着手**
- 背景: 想定外の文字コード入力で例外が起きないことをファズテストで保証する。

### T1371 [低][テンプレート][Python] カスタムシステムプロンプト空指定時・非対応モデル（システムロールなし Gemma 等）での安全なフォールバック合成テスト — 状態: **未着手**
- 背景: システムロール非対応テンプレートで `TemplateError` が起きるのを防ぐ。

### T1372 [低][翻訳][UI] チャット画面での外部英語ドキュメント/応答に対するワンクリック日英翻訳連携の操作性確認 — 状態: **未着手**
- 背景: LLM チャットとオフライン翻訳の連携体験を磨く。

### T1373 [低][トークナイザ][Python] トークン数事前見積もり（`#context-meter` 入力中リアルタイム計測）のデバウンス最適化と長文入力時カクつき防止 — 状態: **未着手**
- 背景: 数千文字を貼り付けた際に入力欄が重くならないようにする。

### T1374 [低][テンプレート][Python] マルチモーダル（画像/音声/動画）プレースホルダを含むチャットテンプレートのモデル族別（Gemma3/4, Qwen2.5-VL, Llama4）整合テスト — 状態: **未着手**
- 背景: 画像トークン挿入位置のずれによる認識劣化を防ぐ。

### T1375 [低][翻訳][テスト] 翻訳モデルと通常 LLM モデルを連続切替した際のメモリ解放・状態独立性結合テスト — 状態: **未着手**
- 背景: 翻訳後にチャットへ戻った際の残存状態バグを防ぐ。

### T1376 [低][トークナイザ][ドキュメント] `docs/notes/learned/tokenizers.md` に最新モデル族（Gemma 4 / Llama 4 / Qwen 3.5 / PLaMo 3）のトークナイザ注意点を追記 — 状態: **未着手**
- 背景: トークナイザ知見ノートを最新状態に維持する。

### T1377 [低][テンプレート][UI] デバッグ・診断モードでの「実際にモデルへ渡された展開済みプロンプト文字列」プレビュー表示機能追加 — 状態: **未着手**
- 背景: テンプレート不具合や RAG 注入結果の調査を容易にする。

### T1378 [低][トークナイザ][Python] 語彙デコード時の制御文字（` ` 等）サニタイズとログ出力安全性確認 — 状態: **未着手**
- 背景: 制御文字出力によるターミナル・DOM 表示崩れを防ぐ。

### T1379 [低][翻訳][性能] 翻訳用 SentencePiece モデルのキャッシュ再利用と初回翻訳開始時間短縮 — 状態: **未着手**
- 背景: 2 回目以降の翻訳リクエストのレイテンシを最小化する。

### T1380 [低][トークナイザ][保守] `src/python/convert/tokenizer.py` と `src/python/engine/tokenizer.py` の重複ロジック棚卸しと共通化 — 状態: **未着手**
- 背景: 変換時と推論時でトークナイザ処理が乖離するリスクを低減する。

### T1381 [最優先][CI][検証] デプロイ済み最新サイトに対して `Browsers`（`.github/workflows/browsers.yml`）5 OS マトリクスを実行し `T978` モバイル UI・`mobile-overflow.ts` の全ブラウザ通過を確認 — 状態: **未着手**
- 背景: 前回実行は `a9305943` 時点であり、`T978` および `dbe7c86b` 反映後の Chromium / Firefox / WebKit / Chrome / Edge 横断確認を行う。

### T1382 [最優先][CI][品質] `tests/contracts/task-ledger-check.ts` の直近 20 コミット `T<num>` プレフィックス検査を `tests/suite/light.sh` のローカル・CI 事前チェックとして明確化し違反コミット混入を防止 — 状態: **未着手**
- 背景: `CI:` のようなプレフィックスなしコミットが後から `task-ledger-check.ts` を落とすリスクを事前に防ぐ。

### T1383 [高][CI][性能] `deploy.yml` と `tests.yml` の `models-v3-` キャッシュヒット時の実行時間（目標 < 4 分）とコールドキャッシュ時時間を計測・監視 — 状態: **未着手**
- 背景: モデルキャッシュ漏れによる 15 分超ビルドの再発を防ぎ、キャッシュヒット率をサマリ出力する。

### T1384 [高][CI][安定性] `tests.yml` の `naga-cli` ビルドキャッシュ（`.tmp/naga`）導入またはバイナリキャッシュ化で毎回の `rustup update` + `cargo install` 時間短縮 — 状態: **未着手**
- 背景: 毎回のビルドコストと crates.io ネットワーク障害リスクを低減する。

### T1385 [高][CI][カバレッジ] `scripts/coverage_report.py` の Python カバレッジラチェット下限を段階的に引き上げ（現状基準 +5% 目標）テストの薄い領域を底上げ — 状態: **未着手**
- 背景: `T946` のラチェット基盤を活用し、継続的にテスト品質を高める。

### T1386 [高][CI][テスト] 144 コミットの最多変更テストファイル `tests/suite.sh` のパート分割・並列実行度最適化による CI 総所要時間短縮 — 状態: **未着手**
- 背景: テスト実行の待ち時間を減らし開発イテレーションを加速する。

### T1387 [高][CI][テスト] 66 コミットの `tests/contracts/contracts.test.ts` をドメイン別ファイルへ分割し障害箇所の局所化と並列化を実現 — 状態: **未着手**
- 背景: 単一の巨大契約テストファイルの変更衝突とデバッグ難度を下げる。

### T1388 [高][CI][安定性] 全 15 ワークフロー（`bench.yml`, `browsers.yml`, `catalog-links.yml`, `coi.yml`, `deploy.yml`, `draft.yml`, `fetch.yml`, `gguf.yml`, `gpu-prompt.yml`, `models.yml`, `preview.yml`, `quant-quality.yml`, `slow.yml`, `tests.yml`, `threads.yml`）の権限最小化・タイムアウト明示・リトライ統一監査 — 状態: **未着手**
- 背景: ハングしたジョブが 6 時間走り続ける事故や過剰権限を防ぐ。

### T1389 [高][CI][安定性] GitHub Pages デプロイリトライ（`T652` の `again` ジョブ）およびデプロイ後のライブ HTTP 200・最新バンドルハッシュ自動スモーク検証ステップ追加 — 状態: **未着手**
- 背景: デプロイ成功後に CDN キャッシュや古いバンドルが残っていないことを CI 内で自動検証する。

### T1390 [中][CI][テスト] Playwright ブラウザテスト（`tests/browser/`）のフレーク率計測と失敗時トレース・スクリーンショット・コンソールログ自動アーティファクト保存 — 状態: **未着手**
- 背景: CI 上でのみ再現するブラウザテスト失敗の原因調査時間を大幅短縮する。

### T1391 [中][CI][テスト] `tests/checks/workflows-check.ts` と `scripts/ci/check_workflows.py` の重複検証ロジックを整理し Python 正本へ統合 — 状態: **未着手**
- 背景: ワークフロー検査ツールの二重管理を解消する。

### T1392 [中][CI][テスト] `tests.yml` の夜間フルスイート（`full=true`, `updated=true`）実行結果の連続成功確認と所要時間プロファイル記録 — 状態: **未着手**
- 背景: light スイートだけでなく full スイートの健全性を継続担保する。

### T1393 [中][CI][安定性] Hugging Face 依存ワークフロー（`fetch.yml`, `gguf.yml`, `models.yml`, `catalog-links.yml`）の 429/503 指数バックオフ統一とミラーフォールバック検証 — 状態: **未着手**
- 背景: 外部サービス一時障害による夜間 CI の偽陽性失敗を減らす。

### T1394 [中][CI][テスト] ARM64 ランナー（`ubuntu-24.04-arm`）での `tests.yml` 実行テストと x86_64 との数値一致・速度比較確認 — 状態: **未着手**
- 背景: ARM 環境（開発機・スマホ・Mac・Chromebook）特有の SIMD/浮動小数点差異を CI で定期検証する。

### T1395 [中][CI][テスト] Node.js / Python / Pyodide / Playwright の最新バージョン追従時に破壊的変更を早期検知する週次カナリア確認手順整備 — 状態: **未着手**
- 背景: バージョン非固定方針（常に最新利用）における突然の CI 破損を早期発見する。

### T1396 [中][CI][テスト] `tests/gpu/gpu-check.ts` および `tests/gpu-check/` 配下の GPU テスト群における SwiftShader / Dawn 間の挙動差整理 — 状態: **未着手**
- 背景: 環境差による flaky テスト（`c4ba70e7` 同種）の再発を防ぐ。

### T1397 [中][CI][テスト] `tests/page/page-27b.ts` 等の大型モデルページテストのメモリ使用量監視とタイムアウト調整 — 状態: **未着手**
- 背景: CI ランナー RAM 上限での OOM kill を未然に防ぐ。

### T1398 [中][CI][テスト] `tests/runtime/thread-search-check.ts` のスレッド数探索ロジックに対するモック時間注入による決定論的テスト化 — 状態: **未着手**
- 背景: 共有仮想マシンの CPU 負荷変動でテスト結果が揺れないようにする。

### T1399 [中][CI][テスト] Python ユニットテスト（`tests/unit/`）の実行時間上位 10 テストを特定し、不要なモデル生成・ディスク I/O を高速化 — 状態: **未着手**
- 背景: ローカル開発時の `pytest` フィードバックループを短縮する。

### T1400 [中][CI][セキュリティ] 依存パッケージの脆弱性・サプライチェーン監査（`npm audit` / `pip-audit` 相当の非ブロッキング週次レポート）ワークフロー検討 — 状態: **未着手**
- 背景: 最新依存を維持しつつ既知脆弱性を早期把握できるようにする。

### T1401 [低][CI][テスト] `preview.yml`（プレビュースクリーンショット生成）にモバイル `375×667` / `375×300` と Android `412×915` のビジュアル回帰スナップショットを追加 — 状態: **未着手**
- 背景: UI 変更による視覚的な崩れを画像レベルで一目で確認できるようにする。

### T1402 [低][CI][テスト] `coi.yml`（Cross-Origin Isolation 検証）で COOP/COEP ヘッダおよび `SharedArrayBuffer` 有効性のライブサイト監視を維持・拡充 — 状態: **未着手**
- 背景: GitHub Pages 設定や COI サービスワーカー変更時の退行を検知する。

### T1403 [低][CI][テスト] `slow.yml`・`threads.yml`・`draft.yml` の実行結果を Markdown サマリ表で比較しやすい形式へ統一 — 状態: **未着手**
- 背景: 複数ワークフローの結果横断レビューを効率化する。

### T1404 [低][CI][ツール] `tests/checks/ci.ts` のワークフロー起動・ログ取得・失敗要約 CLI のエラーハンドリング改善 — 状態: **未着手**
- 背景: エージェント・開発者が CI 失敗を 1 コマンドで診断できるようにする。

### T1405 [低][CI][テスト] `tests/unit/test_docs_links.py` にアンカー（`#heading`）実在チェックと外部リンク形式チェックを追加 — 状態: **未着手**
- 背景: ドキュメント内リンク切れを完全に防止する。

### T1406 [低][CI][テスト] `tests/unit/test_python_ts_boundary.py` のエラーメッセージに分類追加すべきファイルパスと推奨 Layer 候補を出力 — 状態: **未着手**
- 背景: `cf86cc64` のように新規 TS ファイル追加時の分類漏れ対応を即座に行えるようにする。

### T1407 [低][CI][性能] `docs/notes/ci-optimization-t918.md` に `models-v3-` キャッシュと `naga` 最適化の実測結果を追記 — 状態: **未着手**
- 背景: CI 最適化の履歴と効果を記録し次の改善判断に活かす。

### T1408 [低][CI][テスト] ローカル環境向けワンコマンド事前検証スクリプト（`types` + `silent-check` + `workflows-check` + `ledger` + `validate_wgsl` + `build` + `dist-check`）整備 — 状態: **未着手**
- 背景: プッシュ前のローカル検証漏れをゼロにする。

### T1409 [低][CI][テスト] `tests/smoke.ts` のテスト対象に最新の量子化・モデル形式（Q4_K / ternary / binary / RWKV-7 ダミー）を軽量追加 — 状態: **未着手**
- 背景: スモークテストの検出力を現行機能セットに合わせる。

### T1410 [低][CI][安定性] CI キャッシュ総容量（GitHub Actions 10 GiB 上限）の圧迫防止のため旧 `models-v1-` / `models-v2-` キャッシュ自動掃除手順を確認 — 状態: **未着手**
- 背景: 古いキャッシュが残って最新キャッシュが追い出される（eviction）問題を防ぐ。

### T1411 [高][品質][型安全] `npm run types` の `CAST_MOST = 59` キャスト数を段階的に削減し型ガード関数へ置換（目標 40 以下） — 状態: **未着手**
- 背景: 現在 281 TS ファイルに 59 箇所の `as T` キャストが残存している。安全でない型アサーションを型述語へ置き換える。

### T1412 [高][品質][型安全] `npm run types` の非 null アサーション（`!`）47 箇所を棚卸しし、DOM 要素や配列アクセスでの実行時 `TypeError` リスクを解消（目標 25 以下） — 状態: **未着手**
- 背景: 存在仮定が崩れた際に無防備にクラッシュする `!` を明示的チェックへ置き換える。

### T1413 [高][品質][例外] `tests/checks/silent-check.ts` の `SILENT` 許容表に登録されている 45 ファイル 106 箇所のサイレント `catch` を監査し、不要な握りつぶしを構造化警告（`told(error)`）へ移行 — 状態: **未着手**
- 背景: 106 箇所のサイレント `catch` は実機での原因不明トラブルを隠蔽するリスクが高い。本当に無視すべき箇所のみへ絞り込む。

### T1414 [高][Python優先][整理] `scripts/` に残存する Python/TS 重複スクリプト群（`build_wgsl.{py,ts}`, `build_catalog_split.{py,ts}`, `check_hf_links.{py,ts}`, `verify_catalog.{py,ts}`）の完全一本化完了と TS 側削除 — 状態: **未着手**
- 背景: Python 優先方針に基づきツール群を Python 1 本に集約し、二重保守と仕様乖離を根絶する。

### T1415 [高][Python優先][境界] `docs/notes/python-ts-boundary.md` の Layer 2（将来 Python 化候補）TS ファイル群を再棚卸しし、非ホットパス制御ロジックの Python 移行優先順を更新 — 状態: **未着手**
- 背景: UI/Worker の判断ロジックが TS 側に肥大化しないよう定期的に境界を引き締める。

### T1416 [中][品質][静的解析] Biome 設定（フォーマット・リントルール）の厳格化と未使用エクスポート・デッドコード自動検出の導入 — 状態: **未着手**
- 背景: 長期開発で残った到達不能コードや未使用関数を機械的に清掃する。

### T1417 [中][品質][型安全] `src/runtime/contracts/` 配下の全 Worker/GPU/Page 間契約型にランタイム不変条件テストを追加 — 状態: **未着手**
- 背景: コンパイル時型と実行時ペイロードのズレを防ぐ。

### T1418 [中][品質][例外] `src/runtime/failure.ts` のエラー分類体系（ネットワーク / OPFS / WebGPU / WASM / OOM / ユーザー中断 / 変換エラー）の網羅性確認と i18n 対応 — 状態: **未着手**
- 背景: すべての失敗ケースで一貫した日英エラーメッセージと復旧アクションを提示できるようにする。

### T1419 [中][品質][Python] `pyright` strict モードにおける `type: ignore` コメントの全数棚卸しと削減 — 状態: **未着手**
- 背景: Python 側の型チェック抜け穴を最小限に保つ。

### T1420 [中][品質][保守] `src/page/dom.ts` の型安全要素ルックアップヘルパを拡張し、ID タイポをビルド・契約テストで即座に検出する仕組み強化 — 状態: **未着手**
- 背景: `document.getElementById` の文字列直書きによるサイレント null バグを防ぐ。

### T1421 [中][品質][保守] `src/page/main.ts` と `src/page/first.ts` / `opening.ts` の初期化順序依存を整理し、初期化失敗時の部分表示耐性を高める — 状態: **未着手**
- 背景: 一部機能の初期化エラーがページ全体の動作を巻き込んで停止させないようにする。

### T1422 [中][品質][保守] `src/page/fields.ts` / `parameters.ts` / `lines.ts` / `list.ts` の小さな DOM グルー群の責務境界整理とテスト補完 — 状態: **未着手**
- 背景: 散在する細粒ページモジュールの見通しを改善する。

### T1423 [中][品質][保守] `src/page/choose.ts` / `choosing.ts` / `model.ts` / `picker-state.ts` のモデル選択状態管理を単一ソース（Preact Signals 等）へ整理 — 状態: **未着手**
- 背景: モデル選択状態の多重保持による表示不整合を防ぐ。

### T1424 [中][品質][保守] `src/page/remaining.ts` / `heard.ts` / `answer.ts` / `draw.ts` の応答描画パイプラインのデータフロー整理 — 状態: **未着手**
- 背景: ストリーミング描画時の DOM 更新競合をなくす。

### T1425 [中][品質][保守] `src/page/repository.ts` / `address.ts` の URL パラメータ（`?model=`, `?run=`, `?prompt=` 等）パース・バリデーションとセキュリティ監査 — 状態: **未着手**
- 背景: URL クエリ経由の不正パラメータ注入や XSS を防ぐ。

### T1426 [低][品質][型安全] `tsconfig.*.json` 4 設定（`page`, `worker`, `sw`, `tests`）の共通厳格オプション（`noUncheckedIndexedAccess` 等）の段階的有効化検討 — 状態: **未着手**
- 背景: 配列・マップの未定義アクセスバグをコンパイル時に捕捉する。

### T1427 [低][品質][テスト] `tests/types.ts` のアンビエント名リスト（現在 58 個）の定期棚卸しと不要エントリ削除 — 状態: **未着手**
- 背景: ランタイムが不要なグローバル API へ依存していないことを厳密に保つ。

### T1428 [低][品質][保守] 循環依存チェック（`T967`）を TypeScript モジュール群（`src/page/`, `src/runtime/`）にも横展開 — 状態: **未着手**
- 背景: Python だけでなく TS 側の循環インポートによる初期化順バグも防ぐ。

### T1429 [低][品質][保守] イベントリスナー登録（`addEventListener`）に対する `AbortController` / `cleanup` 管理とリーク監査 — 状態: **未着手**
- 背景: モーダル開閉や再マウント時のリスナー重複登録を防ぐ。

### T1430 [低][品質][保守] `window.setTimeout` / `setInterval` のタイマー管理棚卸しとキャンセル漏れチェック — 状態: **未着手**
- 背景: 画面遷移・中断後の遅延コールバック誤発火を防ぐ。

### T1431 [低][品質][Python] `src/python/` 全体の公開 API（`__all__`）整理と内部プライベート関数命名の一貫性向上 — 状態: **未着手**
- 背景: モジュール間結合度を下げリファクタリング耐性を高める。

### T1432 [低][品質][保守] CSS カスタムプロパティ（`src/styles/tokens.css`）の未定義参照・スペルミスを検出する静的チェッカ追加 — 状態: **未着手**
- 背景: `var(--typo)` によるサイレントなスタイル崩れを自動検出する。

### T1433 [低][品質][保守] HTML `id` 属性と JS/CSS 参照の相互整合チェック（`page-parts-check` 拡張）で孤児 ID や参照切れを検出 — 状態: **未着手**
- 背景: `index.html` 改修時の取り残し要素・参照切れをゼロにする。

### T1434 [低][品質][保守] `package.json` の devDependencies 棚卸しと未使用パッケージ削除（常に最新非固定方針維持） — 状態: **未着手**
- 背景: `npm ci` の速度向上と依存攻撃面縮小を図る。

### T1435 [低][品質][ドキュメント] コーディング規約・境界ルール・検証ゲート一覧を `AGENTS.md` と `docs/agents/` 間で重複なく最新同期 — 状態: **未着手**
- 背景: 指示ドキュメント肥大化（`AGENTS.md` 1,108 コミット）を抑えつつ最新ルールを正確に維持する。

### T1436 [高][ベンチマーク][保守] 607 行の `src/runtime/benchmark/sections.ts` と 595 行の `nextgen.ts` をセクション定義・実行ランナー・結果整形へ分割 — 状態: **未着手**
- 背景: 肥大化したベンチマーク定義ファイルを分割し新計測項目の追加を容易にする。

### T1437 [高][ベンチマーク][品質] `/benchmark/?run=quick` の低 RAM モバイル端末（iPhone SE / Android 8GB / Chromebook 4GB）における完走率・ピークメモリ検証 — 状態: **未着手**
- 背景: 軽量ベンチモードがモバイル実機で OOM せず確実に JSON を出力できることを保証する。

### T1438 [高][ベンチマーク][Python] `scripts/summarize_benchmarks.py` および `scripts/build_benchmark_tables.py` に Android Xiaomi 13T Pro・Windows・macOS 実測 JSON の自動比較表生成を追加 — 状態: **未着手**
- 背景: 複数実機アーカイブ（`docs/notes/benchmarks/`）を横断比較する表を自動生成できるようにする。

### T1439 [高][診断][UI] `src/page/diagnostics.ts` の診断パネルに「WebGPU 機能一覧・WASM64/Relaxed SIMD 判定・OPFS 容量・COI 状態・直近エラー履歴」のワンクリックコピー機能強化 — 状態: **未着手**
- 背景: 実機不具合（Android/iOS）報告時に必要な環境情報を 1 タップで取得できるようにする。

### T1440 [中][判定][/decide/] `src/page/decide.tsx` / `decide-runtime.ts` の端末能力自動判定ページにモバイル向け推奨モデル・量子化・推定速度表示の精度検証を追加 — 状態: **未着手**
- 背景: 訪問者が `/decide/` を開くだけで自分の端末に最適なモデル設定を即把握できるようにする。

### T1441 [中][ベンチマーク][GPU] `src/runtime/benchmark/gpu/` 配下（`ceilings.ts`, `generate.ts`, `layer.ts`, `matvec.ts`, `prompt.ts`, `ternary.ts`, `nan.ts`）の計測結果 JSON スキーマ統一と契約テスト — 状態: **未着手**
- 背景: ベンチマーク JSON 形式の揺れによる集計スクリプト破損を防ぐ。

### T1442 [中][ベンチマーク][精度] `src/runtime/benchmark/gpu/check.ts` / `layercheck.ts` / `generatecheck.ts` の最大絶対誤差・相対誤差・コサイン類似度しきい値の一元管理 — 状態: **未着手**
- 背景: 精度検証基準がファイルごとに散在するのを防ぎ透明性を高める。

### T1443 [中][ベンチマーク][UI] `/benchmark/` ページでの計測途中キャンセル・セクション単位の再実行・結果 JSON ダウンロード/クリップボードコピー改善 — 状態: **未着手**
- 背景: スマホ実機での長尺ベンチ実行・結果回収（`T942`）の作業効率を大幅に上げる。

### T1444 [中][ベンチマーク][性能] 計測ノイズ（初回 JIT ウォームアップ・バックグラウンド GC）を排除するためのウォームアップ反復回数と中央値/IQR 統計出力の標準化 — 状態: **未着手**
- 背景: 共有ランナーやモバイル実機での計測再現性を高める。

### T1445 [中][ベンチマーク][メモリ] `src/runtime/benchmark/memory.ts` と `storage.ts` の計測項目に OPFS 読込速度（MB/s）・モデル切替コールドスタート時間（ms）を追加 — 状態: **未着手**
- 背景: 推論速度だけでなく体感待ち時間の主要因であるロード時間を継続計測する。

### T1446 [中][ベンチマーク][Python] `src/python/engine/benchmark_check.py` / `benchmark_report.py` の回帰判定（前回比 -10% 以上の速度劣化警告）ロジック拡充 — 状態: **未着手**
- 背景: 性能リグレッションを自動検知できるようにする。

### T1447 [中][ベンチマーク][可視化] `/benchmark/` ページに CPU vs WebGPU / 量子化形式別の速度・メモリ棒グラフ（軽量インライン SVG）表示を追加 — 状態: **未着手**
- 背景: 数値テーブルだけでなく視覚的に性能差を把握できるようにする。

### T1448 [中][判定][/decide/] `/decide/` から推奨モデルを選択してメインチャット画面へ直接遷移（`?model=...`）するディープリンク導線整備 — 状態: **未着手**
- 背景: 診断から実際のチャット利用までを 1 クリックで繋ぐ。

### T1449 [中][観測性][UI] チャット画面 `#load-stats` 詳細パネルに TTFT・prefill tok/s・decode tok/s・使用バックエンド（CPU SIMD / WebGPU subgroups/dp4a）・推定メモリを表示 — 状態: **未着手**
- 背景: 技術系ユーザーが実行プロファイルをリアルタイムで確認できるようにする。

### T1450 [中][ベンチマーク][CI] `.github/workflows/bench.yml` の結果を時系列比較しやすい形式へアーカイブし速度推移を追跡可能にする — 状態: **未着手**
- 背景: 長期的な性能向上・退行トレンドを可視化する。

### T1451 [低][ベンチマーク][テスト] `tests/bench/profile-convert.ts` / `six-bench.ts` / `ternary-bench.ts` / `tile-bench.ts` の引数インターフェースと JSON 出力形式統一 — 状態: **未着手**
- 背景: ベンチマークスクリプト間の使い勝手を統一する。

### T1452 [低][ベンチマーク][GPU] WebGPU パイプラインコンパイル時間（`T951.2.3`）を `/benchmark/?run=quick` サマリへ常時出力しモバイルコールドスタートを追跡 — 状態: **未着手**
- 背景: 初回起動最適化の効果を継続測定する。

### T1453 [低][診断][Python] `src/python/engine/support_report.py` にブラウザ UA・GPU アダプタ・直近 10 件の内部イベントタイムライン出力を追加 — 状態: **未着手**
- 背景: バグ報告時の再現情報不足を解消する。

### T1454 [低][ベンチマーク][保守] `src/runtime/benchmark/madeup.ts` のダミーモデル生成を `src/python/engine/` 側の事実表と同期し構成ドリフトを防止 — 状態: **未着手**
- 背景: 新モデル族追加時にベンチ用ダミー生成が追従するようにする。

### T1455 [低][ベンチマーク][保守] `src/runtime/benchmark/reader.ts` / `waiter.ts` のタイムアウト・進捗レポート処理の単体テスト追加 — 状態: **未着手**
- 背景: ベンチマーク実行基盤自体のハングを防ぐ。

### T1456 [低][判定][テスト] `/decide/` ページの主要端末プロファイル（iPhone SE / Android 8GB / Desktop NVIDIA / Safari / Firefox）モック E2E テスト追加 — 状態: **未着手**
- 背景: 判定ページのリグレッションを自動検出する。

### T1457 [低][観測性][UI] 初回推論完了時に「この端末では WebGPU が有効です / CPU 並列で動作中です」の簡潔な 1 行ヒント表示 — 状態: **未着手**
- 背景: 利用者が現在の実行モードを直感的に理解できるようにする。

### T1458 [低][ベンチマーク][ドキュメント] `docs/notes/benchmarks/README.md` に Android / Windows / macOS 実機計測手順と提出 JSON フォーマット仕様を整備 — 状態: **未着手**
- 背景: 実機計測（`T942`）の記録手順を標準化する。

### T1459 [低][ベンチマーク][検証] ベンチマーク実行中のバッテリー/サーマル低下による後半スコア劣化を検知するドリフト警告指標を追加 — 状態: **未着手**
- 背景: 実測データの信頼性を高める。

### T1460 [低][観測性][テスト] 診断レポート出力が 100% オフライン（外部送信ゼロ）で完結することのプライバシー契約テスト追加 — 状態: **未着手**
- 背景: 完全ローカル実行というプロジェクトの信頼基盤をテストで保証する。

### T1461 [高][a11y][UI] WCAG 2.1 AA 準拠監査（コントラスト比・フォーカスリング視認性・キーボードのみで全操作完結）をライト/ダーク両テーマとモバイル/デスクトップ双方で実施・自動テスト強化 — 状態: **未着手**
- 背景: `ui-a11y-check` を拡張し、全ボタン・ドロワー・ポップオーバー・モデルピッカーのキーボード導線を保証する。

### T1462 [高][a11y][UI] ストリーミング応答領域（`#chat`）とステータス領域（`#status`）の `aria-live="polite"` / `aria-busy` 制御最適化（スクリーンリーダー読み上げ過密防止） — 状態: **未着手**
- 背景: 1 トークンごとに読み上げが中断されないよう完了時・フェーズ切替時の適切なライブリージョン更新を行う。

### T1463 [高][i18n][UI] `src/page/i18n.ts` の全 UI 文言（`T978` 添付シート・モバイルラベル・エラーメッセージ含む）の日英翻訳キー 100% カバレッジ自動検査テスト追加 — 状態: **未着手**
- 背景: 日本語 UI 切替時に英語ハードコード文字列（例: `Attach documents`, `Document search mode`）が混在するのを防ぐ。

### T1464 [高][セキュリティ][Markdown] `src/page/markdown.ts` / `markdown-enhance.ts` の DOMPurify 設定と KaTeX / Shiki レンダリング出力に対する XSS ペイロード回帰テスト拡充 — 状態: **未着手**
- 背景: モデル出力に悪意ある HTML / SVG / `javascript:` URL が含まれても完全に無害化されることを保証する。

### T1465 [中][UX][Markdown] ストリーミング中の未閉鎖コードフェンス（```` ``` ````）や未閉鎖数式（`$$`）のちらつき・レイアウト跳ね抑制と完了時ハイライト適用最適化 — 状態: **未着手**
- 背景: 生成途中のコードブロックが毎トークン再描画でガタつくのを防ぐ。

### T1466 [中][UX][履歴] `HistoryDrawer.tsx` の会話履歴全文検索・ピン留め・タイトル自動生成/手動編集・一括削除機能の操作性検証とテスト拡充 — 状態: **未着手**
- 背景: 履歴が増えても過去の会話へ素早くアクセスできるようにする。

### T1467 [中][UX][ブランチ] `src/page/branches.ts` の会話ツリー分岐構造（Edit & branch / Regenerate）の可視化改善と分岐削除・ブランチ名メモ機能検討 — 状態: **未着手**
- 背景: 複数回答を比較した際にどの分岐がどのプロンプトだったか把握しやすくする。

### T1468 [中][UX][ピッカー] `ModelPicker.tsx` / `ModelCard.tsx` / `ModelDetails.tsx` / `ModelPickerFilters.tsx` の検索応答性向上（237 モデル即時フィルタ）とキーボード上下選択対応 — 状態: **未着手**
- 背景: 大量モデルの中から目的のモデルをストレスなく絞り込めるようにする。

### T1469 [中][UX][設定] 設定パネル（`src/page/settings.ts`）のパラメータ変更時（temperature / top-p / max_tokens / system prompt）の即時バリデーションと「既定に戻す」ボタン整備 — 状態: **未着手**
- 背景: 極端な設定値による生成異常を防ぎ、ワンタップで安全設定へ戻せるようにする。

### T1470 [中][UX][Markdown] チャット応答の「Markdown としてコピー」「プレーンテキストとしてコピー」「会話全体を Markdown エクスポート」機能の単体・E2E 検証 — 状態: **未着手**
- 背景: 生成結果の二次利用ワークフローを確実にする。

### T1471 [中][a11y][UI] モーダル・ボトムシート（`#settings`, `#attach-sheet`, `ModelPicker`, `HistoryDrawer`）展開時のフォーカストラップと `Escape` 閉鎖・元トリガーへのフォーカス復帰統一テスト — 状態: **未着手**
- 背景: 全オーバーレイ UI のキーボード操作挙動を統一する。

### T1472 [中][a11y][UI] `prefers-reduced-motion: reduce` 設定時に全アニメーション・ローディングパルス・スムーススクロールを抑制する CSS ルール監査 — 状態: **未着手**
- 背景: 視覚過敏・モーション酔い配慮を全スタイルへ徹底する。

### T1473 [中][i18n][UI] 数値・日時・バイトサイズ（`MiB` / `GiB`）・トークン速度のロケール別フォーマット（`Intl.NumberFormat`）統一 — 状態: **未着手**
- 背景: 日英切替時の表記揺れを解消する。

### T1474 [低][UX][ショートカット] デスクトップ向けキーボードショートカット一覧ヘルプ（`?` または設定内）整備（新規チャット・履歴開閉・モデル選択・生成停止・直前メッセージ再編集） — 状態: **未着手**
- 背景: パワーユーザーの操作効率を高める。

### T1475 [低][UX][Markdown] Mermaid 図・SVG ブロックの安全なプレビュー（DOMPurify 隔離下での簡易表示またはコードコピー導線）検討 — 状態: **未着手**
- 背景: 技術解説出力の視認性を高める。

### T1476 [低][UX][ピッカー] 最近使ったモデル・お気に入りモデルのピッカー最上部ピン留め機能と永続化テスト — 状態: **未着手**
- 背景: 237 モデルの中から常用モデルへ即アクセスできるようにする。

### T1477 [低][a11y][UI] 高コントラストモード（`forced-colors: active`）でのボタン境界・選択状態・プログレスバー視認性検証 — 状態: **未着手**
- 背景: Windows ハイコントラスト環境でも操作不能にならないようにする。

### T1478 [低][UX][ウェルカム] 初回訪問時の空チャット画面（`.intro`）にモデル別サンプルプロンプトチップ（1 タップ入力）を配置し初回体験を改善 — 状態: **未着手**
- 背景: モバイル狭小画面でも邪魔にならない最小構成で即試せる導線を提供する。

### T1479 [低][i18n][保守] 未使用の翻訳キーを自動検出するスクリプトを CI 契約テストへ追加 — 状態: **未着手**
- 背景: `i18n` 辞書の肥大化（現在 372 kB）を継続的に抑止する。

### T1480 [低][UX][印刷] 会話ログの印刷用スタイルシート（`@media print`）整備（ヘッダー/コンポーザー非表示・コード折り返し） — 状態: **未着手**
- 背景: 会話記録を PDF 保存・印刷した際のレイアウト崩れを防ぐ。

### T1481 [高][CLI][Python] 637 行に肥大化した `src/pyodide_llm/cli.py` をサブコマンド別（`run` / `convert` / `serve` / `bench` / `catalog`）モジュールへ分割し CLI 結合テスト拡充 — 状態: **未着手**
- 背景: CLI エントリポイントの保守性とエラーメッセージ品質を高める。

### T1482 [高][埋め込み][セキュリティ] `src/page/embed-element.ts` / `embed-bridge.ts` の `<pyodide-llm>` Web Component・iframe `postMessage` におけるオリジン検証（`event.origin`）と CSP 互換性テスト強化 — 状態: **未着手**
- 背景: 外部サイト埋め込み時のクロスオリジン通信セキュリティを厳密に保証する。

### T1483 [中][外部連携][API] `src/page/openai-client.ts` の外部 OpenAI 互換エンドポイント（Ollama / llama.cpp server / vLLM）接続時の CORS・タイムアウト・ストリーミング中断エラー処理検証 — 状態: **未着手**
- 背景: ローカル推論と外部互換 API 切替時の UX を安定化する。

### T1484 [中][埋め込み][テスト] `vite.embed.config.ts` ビルド成果物の実ブラウザ埋め込みスモークテスト（Shadow DOM スタイル隔離・イベント送受信）を CI に追加 — 状態: **未着手**
- 背景: 本体ページ改修による埋め込みウィジェット破損を自動検知する。

### T1485 [中][CLI][Python] `pyproject.toml` のホイールビルド・インストール（Python 3.12〜3.14）とエントリポイント `pyodide-llm --help` / `--version` 検証を `tests.yml` で継続保証 — 状態: **未着手**
- 背景: `f61099d5` のような wheel ビルド環境差異による破損を防ぐ。

### T1486 [中][ライセンス][コンプライアンス] 59 コミットの `src/models/licenses.ts` と `catalog/models.json`・`translations/LICENSE.txt`・`tiny-lm.LICENSE.txt` のライセンス表記完全一致自動監査強化 — 状態: **未着手**
- 背景: 全配布モデルおよび外部参照モデルのライセンス帰属漏れゼロを機械的に担保する。

### T1487 [中][埋め込み][ドキュメント] 埋め込み Web Component（`<pyodide-llm>`）の属性一覧・イベント仕様・最小 HTML サンプル・CSP 設定例をドキュメント化 — 状態: **未着手**
- 背景: 外部プロジェクトからの組み込みハードルを下げる。

### T1488 [低][CLI][Python] `scripts/serve_dist.py` の COOP/COEP ヘッダ付与・MIME タイプ（`.wasm`, `.wgsl`, `.zip`）・ポート競合時自動フォールバックテスト追加 — 状態: **未着手**
- 背景: ローカルプレビューサーバの信頼性を高める。

### T1489 [低][外部連携][API] OpenAI 互換モード時の API キー非永続（セッションメモリ限定）オプションとクリア操作のセキュリティテスト — 状態: **未着手**
- 背景: 共有端末でのキー残留を防ぐ。

### T1490 [低][埋め込み][性能] 埋め込みコンポーネントの遅延ブート（`IntersectionObserver` で画面内に入った時のみ Worker/Pyodide 初期化）オプション検討 — 状態: **未着手**
- 背景: 記事埋め込み時の親ページ初期表示負荷をゼロに抑える。

### T1491 [低][CLI][Python] CLI からのモデル一覧検索・ローカル GGUF クイック推論・JSON 出力モードの使い勝手改善 — 状態: **未着手**
- 背景: 開発・検証ツールとしての CLI 価値を高める。

### T1492 [低][ライセンス][自動化] 新規モデルをカタログへ追加する際にライセンス種別・帰属テキスト未記入をブロックする `verify_catalog.py` ゲート強化 — 状態: **未着手**
- 背景: ライセンス記載漏れをコミット前に確実に防ぐ。

### T1493 [中][ドキュメント][保守] 48 コミットの `docs/architecture.md` と 86 コミットの `README.md` を現行構成（5 分割 Python ZIP・21 `.wgsl`・21 WASM・237 カタログ・モバイル UI）へ全面最新化 — 状態: **未着手**
- 背景: ドキュメントと実装の鮮度ギャップを解消する。

### T1494 [中][ドキュメント][保守] `docs/notes/adding/*.md`（全 15 ガイド: architecture, dtype, family, kernel, shaders, sampling 等）のコードパス参照実在チェックを `test_docs_links.py` へ追加 — 状態: **未着手**
- 背景: リファクタリングで移動・削除されたファイルパスがガイド内に残らないようにする。

### T1495 [中][ドキュメント][自動化] `scripts/gen_changelog.py` の変更履歴自動生成にカテゴリ別サマリ統計・破壊的変更ハイライト・月次マイルストーン索引を追加 — 状態: **未着手**
- 背景: 5,200 コミット・1,000+ タスク規模の履歴を人間にもエージェントにも追いやすくする。

### T1496 [中][開発体験][分析] 全コミット履歴のファイル変更頻度・障害再発箇所・テスト失敗傾向を定期集計してホットスポットレポートを出力する Python 分析スクリプト作成 — 状態: **未着手**
- 背景: 今回の全履歴分析手法を再現可能なツールとしてリポジトリに残し、将来の技術的負債発見を自動化する。

### T1497 [低][ドキュメント][開発環境] `docs/notes/dev-setup.md` に最新 Node 26・Python 3.12〜3.14・`naga-cli 31.0.1`・Playwright セットアップ手順を反映 — 状態: **未着手**
- 背景: 新規環境立ち上げ時のハマりどころをなくす。

### T1498 [低][ドキュメント][実機] `docs/notes/owner-devices.md` に Android Xiaomi 13T Pro・iPhone SE・Windows・macOS・Chromebook の最新動作確認マトリクスと既知制限を同期 — 状態: **未着手**
- 背景: ターゲット実機の現状を一元管理する。

### T1499 [終盤][品質][統合検証] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench` 等）の一斉グリーン確認と残存課題棚卸し — 状態: **未着手**
- 背景: T1500 マイルストーン到達前に全 CI・全契約テスト・全サイズ予算の完全整合を検証する。

### T1500 [終盤][マイルストーン][総合監査] T1500 マイルストーン総合監査（Python 優先境界・バンドル 45kB 予算・WGSL `naga` ゼロエラー・WASM64 予算・モバイル iOS/Android 実機 UX・全 CI 成功の最終認定と次期ロードマップ策定） — 状態: **未着手**
- 背景: 全 5,200+ コミットの蓄積と T979〜T1499 の完遂を総括し、次期フェーズ（T1501+）に向けた品質ベースラインを確定する。

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
