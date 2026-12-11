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
- [ ] T1378 [低][トークナイザ][Python] 語彙デコード時の制御文字（`\x00` 等）サニタイズとログ出力安全性確認 — 未着手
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
- [ ] T1501 [低][Python][変換] `src/python/convert/__init__.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1502 [中][Python][変換] `src/python/convert/awq_gptq.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1503 [低][Python][変換] `src/python/convert/beginning.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1504 [低][Python][変換] `src/python/convert/checkpoint.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1505 [中][Python][変換] `src/python/convert/conduct.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1506 [低][Python][変換] `src/python/convert/conduct_sources.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1507 [低][Python][変換] `src/python/convert/config.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1508 [中][Python][変換] `src/python/convert/conversion.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1509 [中][Python][変換] `src/python/convert/families/__init__.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1510 [低][Python][変換] `src/python/convert/families/bitnet.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1511 [低][Python][変換] `src/python/convert/families/deepseek_mla.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1512 [低][Python][変換] `src/python/convert/families/ergo.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1513 [低][Python][変換] `src/python/convert/families/family.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1514 [低][Python][変換] `src/python/convert/families/gemma2.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1515 [低][Python][変換] `src/python/convert/families/gemma3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1516 [中][Python][変換] `src/python/convert/families/gemma4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1517 [低][Python][変換] `src/python/convert/families/gpt2.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1518 [低][Python][変換] `src/python/convert/families/lfm2.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1519 [低][Python][変換] `src/python/convert/families/lfm3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1520 [中][Python][変換] `src/python/convert/families/llama.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1521 [中][Python][変換] `src/python/convert/families/llama4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1522 [低][Python][変換] `src/python/convert/families/local.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1523 [中][Python][変換] `src/python/convert/families/moe.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1524 [低][Python][変換] `src/python/convert/families/phi3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1525 [低][Python][変換] `src/python/convert/families/plamo3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1526 [低][Python][変換] `src/python/convert/families/qwen1.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1527 [低][Python][変換] `src/python/convert/families/qwen35.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1528 [低][Python][変換] `src/python/convert/families/qwen4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1529 [低][Python][変換] `src/python/convert/families/rwkv7.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1530 [低][Python][変換] `src/python/convert/families/spark.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1531 [低][Python][変換] `src/python/convert/families/stablelm.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1532 [中][Python][変換] `src/python/convert/families/whisper.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1533 [低][Python][変換] `src/python/convert/fp8.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1534 [高][Python][変換] `src/python/convert/gguf.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1535 [低][Python][変換] `src/python/convert/gguf_tokenizer.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1536 [中][Python][変換] `src/python/convert/grids.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1537 [低][Python][変換] `src/python/convert/grids_iq1s.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1538 [低][Python][変換] `src/python/convert/hf_mirror.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1539 [中][Python][変換] `src/python/convert/imatrix.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1540 [中][Python][変換] `src/python/convert/lora.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1541 [低][Python][変換] `src/python/convert/mlx.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1542 [低][Python][変換] `src/python/convert/mxfp4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1543 [中][Python][変換] `src/python/convert/plan.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1544 [中][Python][変換] `src/python/convert/readers.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1545 [中][Python][変換] `src/python/convert/sources.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1546 [中][Python][変換] `src/python/convert/stream.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1547 [中][Python][変換] `src/python/convert/superblocks.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1548 [中][Python][変換] `src/python/convert/template.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1549 [中][Python][変換] `src/python/convert/tokenizer.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1550 [低][Python][変換] `src/python/convert/tokenizer_sp.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1551 [低][Python][変換] `src/python/convert/version.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1552 [中][Python][変換] `src/python/convert/vocabulary.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 未着手
- [ ] T1553 [高][Python][量子化] Q2_K 量子化デコードのスーパーブロック境界・最小スケールゼロ除算防御テスト追加 — 未着手
- [ ] T1554 [高][Python][量子化] Q3_K 量子化ブロックの符号ビット展開・高ビットマスク整合の Python リファレンス照合テスト — 未着手
- [ ] T1555 [高][Python][量子化] Q4_0 / Q4_1 ブロック量子化における最小値オフセット（`min`）と IEEE f16 スケール精度検証 — 未着手
- [ ] T1556 [高][Python][量子化] Q5_0 / Q5_1 ブロック量子化の 5 ビット目パック復元と非 32 倍数長パディング検証 — 未着手
- [ ] T1557 [高][Python][量子化] Q5_K 量子化の 6-bit スケール展開と `llama.cpp` 出力誤差 1e-4 以内検証 — 未着手
- [ ] T1558 [高][Python][量子化] Q8_0 / Q8_1 ブロック量子化の対称/非対称丸めと最大値クリッピング検証 — 未着手
- [ ] T1559 [高][Python][量子化] IQ2_XS / IQ2_S コードブック索引展開の境界チェックと参照テーブル一致検証 — 未着手
- [ ] T1560 [高][Python][量子化] IQ3_S 量子化の符号グリッド・スーパーブロック複合スケール整合検証 — 未着手
- [ ] T1561 [中][Python][変換] Safetensors `BF16` テンソル読込時のサブノーマル・NaN 検出と f32/f16 変換精度検証 — 未着手
- [ ] T1562 [中][Python][変換] Safetensors `F8_E4M3` / `F8_E5M2` テンソル直接ストリーミング変換のピークメモリ計測 — 未着手
- [ ] T1563 [中][Python][変換] Safetensors シャード名連番欠損（`00002-of-00005` 欠落等）時の早期エラー通知テスト — 未着手
- [ ] T1564 [中][Python][変換] GGUF v2 / v3 ヘッダアライメント（`general.alignment` 32/64/128 バイト）可変対応テスト — 未着手
- [ ] T1565 [中][Python][変換] GGUF マルチパート分割ファイル（`-00001-of-00003.gguf`）の連続ストリーム結合変換検証 — 未着手
- [ ] T1566 [中][Python][変換] GGUF メタデータ配列長・文字列長の上限防御（破損メタデータによるメモリ爆発防止） — 未着手
- [ ] T1567 [中][Python][変換] HF `generation_config.json` の `eos_token_id`（単一 int / int リスト）変換反映テスト — 未着手
- [ ] T1568 [中][Python][変換] HF `tokenizer_config.json` の `add_bos_token` / `add_eos_token` メタデータ保存整合テスト — 未着手
- [ ] T1569 [中][Python][変換] 変換時のテンソル転置・重み結合（fused QKV / gate+up）における形状不変条件チェック強化 — 未着手
- [ ] T1570 [中][Python][変換] 変換出力チェックポイントのヘッダ CRC32 / 整合性マジック番号検証テスト追加 — 未着手
- [ ] T1571 [中][Python][変換] LoRA マージ対象モジュール名エイリアス（`q_proj`/`c_attn`/`wqkv` 等）網羅マッピングテスト — 未着手
- [ ] T1572 [中][Python][変換] LoRA 複数アダプタ重み付き合成（weighted merge）の数値精度と線形結合検証 — 未着手
- [ ] T1573 [中][Python][変換] AWQ `qweight` / `qzeros` / `scales` の 4-bit ビット順序（GEMM vs GEMV 形式）判別テスト — 未着手
- [ ] T1574 [中][Python][変換] GPTQ `g_idx`（act-order 順列）適用時の高速再配置とメモリ消費上限テスト — 未着手
- [ ] T1575 [中][Python][変換] MLX `weights.safetensors.index.json` マルチシャード読込と `quantization.bits` 判定検証 — 未着手
- [ ] T1576 [中][Python][変換] BitNet 1.58-bit パック済み重み（`weight_scale` 付き）の直接変換と再量子化回避検証 — 未着手
- [ ] T1577 [中][Python][変換] Bonsai 1-bit バイナリ重み変換時の行スケール（per-row scale）数値精度検証 — 未着手
- [ ] T1578 [中][Python][変換] MoE エキスパート重みの 3D テンソル形式（`experts.gate_up_proj`）と個別 2D 形式の双方変換対応テスト — 未着手
- [ ] T1579 [中][Python][変換] Vision プロジェクタ（`mmproj`）GGUF 単独変換と本体 LLM との隠れ次元一致事前検証 — 未着手
- [ ] T1580 [中][Python][変換] Whisper / Moonshine エンコーダ・デコーダ重み変換時の位置埋め込み形状境界テスト — 未着手
- [ ] T1581 [中][Python][変換] Marian 翻訳モデル（`.npz` / `.bin` + `.spm` + shortlist）変換の決定論的バイト再現テスト — 未着手
- [ ] T1582 [中][Python][取得] HF リポジトリの LFS ポインタファイル誤取得（テキスト 130B）検知と自動リダイレクト追跡テスト — 未着手
- [ ] T1583 [中][Python][取得] HTTP `Content-Length` 欠落（chunked transfer）レスポンス時の進捗計算・バッファ拡張安全性検証 — 未着手
- [ ] T1584 [中][Python][取得] リダイレクトループ・301/302/307 連鎖時の最大ホップ数上限と認証ヘッダ非転送セキュリティ検証 — 未着手
- [ ] T1585 [低][Python][変換] 変換プロファイル（テンソル別変換時間・読込時間・量子化時間）の JSON サマリ出力オプション追加 — 未着手
- [ ] T1586 [低][Python][変換] 未知の `architectures` 文字列に対する近似ファミリー推定と明示的警告メッセージ整備 — 未着手
- [ ] T1587 [低][Python][変換] 極小モデル（語彙 256・層数 1・次元 32）変換の高速テストフィクスチャ統一化 — 未着手
- [ ] T1588 [低][Python][変換] 巨大モデル（70B 級メタデータ）のドライラン変換計画（`plan.py`）計算精度・オーバーフロー検証 — 未着手
- [ ] T1589 [低][Python][変換] 変換時の浮動小数点丸めモード（round-to-nearest-even）の Python/NumPy バージョン間一貫性確認 — 未着手
- [ ] T1590 [低][Python][変換] 量子化ブロックのゼロ分散（全要素 0）テンソル入力時のゼロ除算・NaN 防止網羅テスト — 未着手
- [ ] T1591 [低][Python][変換] 変換一時ファイル名の衝突防止（並列変換・同リポジトリ別量子化同時保存対応） — 未着手
- [ ] T1592 [低][Python][変換] カスタムチャットテンプレートファイル手動上書きオプションの変換・推論連携テスト — 未着手
- [ ] T1593 [低][Python][変換] SentencePiece `.model` 内の `byte_fallback` フラグ有無によるエンコード挙動差異テスト — 未着手
- [ ] T1594 [低][Python][変換] トークナイザ `vocab_size` と埋め込み行列行数不一致（パディング行あり）の安全な処理検証 — 未着手
- [ ] T1595 [低][Python][変換] GGUF `tokenizer.ggml.scores` / `token_type` 欠損時のデフォルト補完テスト — 未着手
- [ ] T1596 [低][Python][変換] 変換完了後の自動クイック自己診断（1 トークン forward で NaN/Inf なし確認）オプション検討 — 未着手
- [ ] T1597 [低][Python][変換] 旧形式チェックポイントからのマイグレーション案内・自動再変換トリガーの UX 検証 — 未着手
- [ ] T1598 [低][Python][変換] Importance Matrix（imatrix）ファイルの GGUF 形式・テキスト形式双方のパーサ境界テスト — 未着手
- [ ] T1599 [低][Python][変換] 変換進捗の推定残り時間（ETA）指数移動平均スムージングによる表示ブレ抑制 — 未着手
- [ ] T1600 [低][Python][変換] `src/python/convert/` 全体の循環インポートゼロと公開 API 境界チェックの強化 — 未着手
- [ ] T1601 [低][Python][エンジン] `src/python/engine/__init__.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1602 [低][Python][エンジン] `src/python/engine/arch_setup.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1603 [中][Python][エンジン] `src/python/engine/asr.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1604 [中][Python][エンジン] `src/python/engine/audio.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1605 [低][Python][エンジン] `src/python/engine/benchmark_check.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1606 [低][Python][エンジン] `src/python/engine/benchmark_report.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1607 [中][Python][エンジン] `src/python/engine/branches.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1608 [低][Python][エンジン] `src/python/engine/cache_health.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1609 [中][Python][エンジン] `src/python/engine/checkpoint.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1610 [低][Python][エンジン] `src/python/engine/compare.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1611 [中][Python][エンジン] `src/python/engine/context_window.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1612 [高][Python][エンジン] `src/python/engine/decide.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1613 [中][Python][エンジン] `src/python/engine/diagnostics.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1614 [中][Python][エンジン] `src/python/engine/document.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1615 [中][Python][エンジン] `src/python/engine/document_chunker.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1616 [中][Python][エンジン] `src/python/engine/dtypes.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1617 [低][Python][エンジン] `src/python/engine/embed_protocol.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1618 [低][Python][エンジン] `src/python/engine/embeddings.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1619 [低][Python][エンジン] `src/python/engine/ergo_ops.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1620 [低][Python][エンジン] `src/python/engine/expert_index.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1621 [低][Python][エンジン] `src/python/engine/external.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1622 [低][Python][エンジン] `src/python/engine/ffi_bridge.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1623 [低][Python][エンジン] `src/python/engine/forward_plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1624 [低][Python][エンジン] `src/python/engine/gated_residual.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1625 [中][Python][エンジン] `src/python/engine/generation.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1626 [低][Python][エンジン] `src/python/engine/gpu_layouts.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1627 [低][Python][エンジン] `src/python/engine/gpu_plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1628 [低][Python][エンジン] `src/python/engine/gpu_shaders.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1629 [低][Python][エンジン] `src/python/engine/gpu_tape.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1630 [低][Python][エンジン] `src/python/engine/gpufit.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1631 [高][Python][エンジン] `src/python/engine/grammar.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1632 [中][Python][エンジン] `src/python/engine/history.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1633 [低][Python][エンジン] `src/python/engine/image_gen.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1634 [中][Python][エンジン] `src/python/engine/joint_head.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1635 [中][Python][エンジン] `src/python/engine/kernels.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1636 [高][Python][エンジン] `src/python/engine/kv_cache.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1637 [高][Python][エンジン] `src/python/engine/layers.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1638 [高][Python][エンジン] `src/python/engine/layout.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1639 [中][Python][エンジン] `src/python/engine/layout_defs.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1640 [中][Python][エンジン] `src/python/engine/layouts.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1641 [低][Python][エンジン] `src/python/engine/llama4.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1642 [中][Python][エンジン] `src/python/engine/marian.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1643 [中][Python][エンジン] `src/python/engine/mcp_client.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1644 [高][Python][エンジン] `src/python/engine/mcp_server.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1645 [低][Python][エンジン] `src/python/engine/mla.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1646 [中][Python][エンジン] `src/python/engine/mmproj.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1647 [低][Python][エンジン] `src/python/engine/mmproj_budget.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1648 [中][Python][エンジン] `src/python/engine/mmproj_vision.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1649 [高][Python][エンジン] `src/python/engine/model.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1650 [中][Python][エンジン] `src/python/engine/modelforward.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1651 [低][Python][エンジン] `src/python/engine/modelsetup.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1652 [低][Python][エンジン] `src/python/engine/moe.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1653 [低][Python][エンジン] `src/python/engine/multitab.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1654 [低][Python][エンジン] `src/python/engine/ngram_ple.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1655 [中][Python][エンジン] `src/python/engine/openai_compat.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1656 [低][Python][エンジン] `src/python/engine/packing.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1657 [低][Python][エンジン] `src/python/engine/pfml.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1658 [中][Python][エンジン] `src/python/engine/plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1659 [中][Python][エンジン] `src/python/engine/pointer_head.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1660 [中][Python][エンジン] `src/python/engine/presets.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1661 [中][Python][エンジン] `src/python/engine/pretokenize.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1662 [低][Python][エンジン] `src/python/engine/proxy.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1663 [中][Python][エンジン] `src/python/engine/rag.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1664 [中][Python][エンジン] `src/python/engine/rag_hybrid.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1665 [低][Python][エンジン] `src/python/engine/repetition.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1666 [中][Python][エンジン] `src/python/engine/rwkv7.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1667 [高][Python][エンジン] `src/python/engine/sampler.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1668 [低][Python][エンジン] `src/python/engine/schema_record.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1669 [低][Python][エンジン] `src/python/engine/sentence_stream.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1670 [低][Python][エンジン] `src/python/engine/sparse_attn.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1671 [中][Python][エンジン] `src/python/engine/speculative.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1672 [低][Python][エンジン] `src/python/engine/storage_plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1673 [高][Python][エンジン] `src/python/engine/structured_doc.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1674 [低][Python][エンジン] `src/python/engine/support_report.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1675 [中][Python][エンジン] `src/python/engine/tensors.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1676 [低][Python][エンジン] `src/python/engine/thermal.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1677 [中][Python][エンジン] `src/python/engine/tokenizer.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1678 [高][Python][エンジン] `src/python/engine/tool_calling.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1679 [高][Python][エンジン] `src/python/engine/tools.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1680 [低][Python][エンジン] `src/python/engine/translating.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1681 [中][Python][エンジン] `src/python/engine/translation.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1682 [中][Python][エンジン] `src/python/engine/tts.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1683 [低][Python][エンジン] `src/python/engine/ui_panels.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1684 [低][Python][エンジン] `src/python/engine/video.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1685 [低][Python][エンジン] `src/python/engine/worker_rpc.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1686 [低][Python][エンジン] `src/python/engine/worker_state.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1687 [低][Python][エンジン] `src/pyodide_llm/__init__.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1688 [低][Python][エンジン] `src/pyodide_llm/__main__.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1689 [中][Python][エンジン] `src/pyodide_llm/api.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1690 [高][Python][エンジン] `src/pyodide_llm/cli.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1691 [低][Python][エンジン] `src/pyodide_llm/mcp.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 未着手
- [ ] T1692 [高][Python][FFI] Pyodide 5 分割 ZIP（`engine.zip` 等）のオンデマンド遅延展開における欠損モジュールエラー回復テスト — 未着手
- [ ] T1693 [高][Python][FFI] JS↔Python 間の大容量バイナリ転送（`memoryview` / `to_js`）での不要コピー発生ゼロ検証 — 未着手
- [ ] T1694 [高][Python][エンジン] Python 側生成ループでのキャンセル割り込み（`KeyboardInterrupt` / 協調フラグ）即応性テスト — 未着手
- [ ] T1695 [中][Python][エンジン] 複数ターン会話でのシステムプロンプト変更・温度変更・モデル切替時の KV キャッシュ無効化整合テスト — 未着手
- [ ] T1696 [中][Python][エンジン] 乱数シード固定時の完全決定論的出力（CPU Python / WASM SIMD / WebGPU）クロス環境再現テスト — 未着手
- [ ] T1697 [中][Python][エンジン] Logit Bias・Ban Tokens・Min-P・Typical-P・Dry Penalty 併用時のロジット順序・NaN 防止テスト — 未着手
- [ ] T1698 [中][Python][エンジン] Python ユニットテスト実行時の警告（`DeprecationWarning` / `RuntimeWarning`）ゼロ化キャンペーン — 未着手
- [ ] T1699 [低][Python][エンジン] Pyodide 仮想ファイルシステム（MEMFS）一時領域の推論終了後クリーンアップ検証 — 未着手
- [ ] T1700 [低][Python][CLI] `pyodide-llm` CLI の終了コード規約（成功 0 / 引数不正 2 / 推論エラー 1）と JSON 標準出力整合テスト — 未着手
- [ ] T1701 [高][ランタイム][保守] `src/runtime/forward/alone.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1702 [低][ランタイム][保守] `src/runtime/forward/aloneplan.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1703 [低][ランタイム][保守] `src/runtime/forward/architectures.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1704 [中][ランタイム][保守] `src/runtime/forward/attention.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1705 [低][ランタイム][保守] `src/runtime/forward/backend.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1706 [低][ランタイム][保守] `src/runtime/forward/blocks.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1707 [低][ランタイム][保守] `src/runtime/forward/cache.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1708 [低][ランタイム][保守] `src/runtime/forward/choice.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1709 [低][ランタイム][保守] `src/runtime/forward/control.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1710 [低][ランタイム][保守] `src/runtime/forward/convolution.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1711 [低][ランタイム][保守] `src/runtime/forward/engine-types.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1712 [高][ランタイム][保守] `src/runtime/forward/engine.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1713 [中][ランタイム][保守] `src/runtime/forward/engineloop.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1714 [低][ランタイム][保守] `src/runtime/forward/ergo.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1715 [中][ランタイム][保守] `src/runtime/forward/expert-cache.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1716 [中][ランタイム][保守] `src/runtime/forward/ffn.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1717 [低][ランタイム][保守] `src/runtime/forward/gated-residual.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1718 [低][ランタイム][保守] `src/runtime/forward/gpu-recovery.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1719 [中][ランタイム][保守] `src/runtime/forward/gpufit.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1720 [高][ランタイム][保守] `src/runtime/forward/gpuside.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1721 [低][ランタイム][保守] `src/runtime/forward/gpusidehelpers.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1722 [中][ランタイム][保守] `src/runtime/forward/kinds.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1723 [低][ランタイム][保守] `src/runtime/forward/linear.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1724 [中][ランタイム][保守] `src/runtime/forward/llama4.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1725 [高][ランタイム][保守] `src/runtime/forward/memory.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1726 [中][ランタイム][保守] `src/runtime/forward/mla.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1727 [低][ランタイム][保守] `src/runtime/forward/ngram-ple.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1728 [低][ランタイム][保守] `src/runtime/forward/pairs.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1729 [低][ランタイム][保守] `src/runtime/forward/paths.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1730 [低][ランタイム][保守] `src/runtime/forward/perlayer.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1731 [中][ランタイム][保守] `src/runtime/forward/reasons.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1732 [中][ランタイム][保守] `src/runtime/forward/rwkv7.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1733 [低][ランタイム][保守] `src/runtime/forward/sizes.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1734 [中][ランタイム][保守] `src/runtime/forward/sparse-attn.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1735 [低][ランタイム][保守] `src/runtime/forward/staging.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1736 [中][ランタイム][保守] `src/runtime/forward/tensors.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1737 [中][ランタイム][保守] `src/runtime/forward/threads.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1738 [中][ランタイム][保守] `src/runtime/worker/alone.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1739 [低][ランタイム][保守] `src/runtime/worker/clock.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1740 [中][ランタイム][保守] `src/runtime/worker/conduct.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1741 [高][ランタイム][保守] `src/runtime/worker/convert.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1742 [低][ランタイム][保守] `src/runtime/worker/extensions.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1743 [低][ランタイム][保守] `src/runtime/worker/head.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1744 [中][ランタイム][保守] `src/runtime/worker/kv-snapshot.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1745 [中][ランタイム][保守] `src/runtime/worker/load.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1746 [中][ランタイム][保守] `src/runtime/worker/loaded.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1747 [低][ランタイム][保守] `src/runtime/worker/outdated.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1748 [低][ランタイム][保守] `src/runtime/worker/pool.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1749 [中][ランタイム][保守] `src/runtime/worker/pyodide.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1750 [低][ランタイム][保守] `src/runtime/worker/ranges.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1751 [低][ランタイム][保守] `src/runtime/worker/request.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1752 [高][ランタイム][保守] `src/runtime/worker/runtime.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1753 [中][ランタイム][保守] `src/runtime/worker/sources.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1754 [中][ランタイム][保守] `src/runtime/worker/timing.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1755 [低][ランタイム][保守] `src/runtime/worker/translate.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1756 [中][ランタイム][保守] `src/runtime/worker/vision.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1757 [高][ランタイム][保守] `src/runtime/worker/weights.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1758 [低][ランタイム][保守] `src/runtime/built.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1759 [低][ランタイム][保守] `src/runtime/contracts/benchmark.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1760 [低][ランタイム][保守] `src/runtime/contracts/conduct.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1761 [中][ランタイム][保守] `src/runtime/contracts/form.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1762 [中][ランタイム][保守] `src/runtime/contracts/gpu/protocol.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1763 [中][ランタイム][保守] `src/runtime/contracts/messages.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1764 [中][ランタイム][保守] `src/runtime/contracts/plan.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1765 [中][ランタイム][保守] `src/runtime/contracts/python.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1766 [低][ランタイム][保守] `src/runtime/failure.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1767 [高][ランタイム][保守] `src/runtime/forward.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1768 [低][ランタイム][保守] `src/runtime/globals.d.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1769 [低][ランタイム][保守] `src/runtime/gpu.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1770 [低][ランタイム][保守] `src/runtime/helper.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1771 [高][ランタイム][保守] `src/runtime/jobs.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1772 [低][ランタイム][保守] `src/runtime/jspi.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1773 [低][ランタイム][保守] `src/runtime/kept/cache.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1774 [高][ランタイム][保守] `src/runtime/kept/opfs.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1775 [低][ランタイム][保守] `src/runtime/kept/place.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1776 [中][ランタイム][保守] `src/runtime/kept.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1777 [中][ランタイム][保守] `src/runtime/schemas.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1778 [高][ランタイム][保守] `src/runtime/shaders.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1779 [低][ランタイム][保守] `src/runtime/updated.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1780 [中][ランタイム][保守] `src/runtime/worker.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 未着手
- [ ] T1781 [高][ランタイム][並行] Worker への連続 `run` / `abort` / `load` メッセージ高速連打（100回）に対するレースフリー順序保証テスト — 未着手
- [ ] T1782 [高][ランタイム][メモリ] 32-bit WASM ヒープ上限（2 GiB / 4 GiB）近傍での事前メモリ収容チェックと安全エラーメッセージ検証 — 未着手
- [ ] T1783 [高][ランタイム][メモリ] 64-bit WASM（memory64）利用時の OS 物理メモリ圧迫検知とモデルサイズ安全警告しきい値検証 — 未着手
- [ ] T1784 [高][ランタイム][安定性] Pyodide ロード中のネットワーク切断・CDN 503 発生時の指数バックオフリトライと明確なエラー表示 — 未着手
- [ ] T1785 [中][ランタイム][性能] Worker 間 `postMessage` のシリアライズコスト計測と不要な巨大オブジェクト複製削減 — 未着手
- [ ] T1786 [中][ランタイム][安定性] スレッドワーカー生成時の `Blob` / `module` URL 解放（`revokeObjectURL`）リーク検査 — 未着手
- [ ] T1787 [中][ランタイム][安定性] ブラウザの省電力モード / バックグラウンドタブスロットリング時のタイマー遅延耐性検証 — 未着手
- [ ] T1788 [中][ランタイム][プロトコル] ページ↔Worker 間のメッセージシーケンス番号付与による古いキャンセル済み応答の確実な破棄 — 未着手
- [ ] T1789 [中][ランタイム][メモリ] `SharedArrayBuffer` 未対応環境でのコピー最小化 Transferable 転送パス性能検証 — 未着手
- [ ] T1790 [中][ランタイム][テスト] 仮想 `Worker` モックによる `src/runtime/worker/` 全メッセージハンドラの網羅ユニットテスト追加 — 未着手
- [ ] T1791 [中][ランタイム][安定性] モデル切替時の旧モデル重み解放と新モデル確保の直列化（一時 2 倍メモリ消費の回避）検証 — 未着手
- [ ] T1792 [中][ランタイム][性能] WASM インスタンスキャッシュ（`WebAssembly.Module` 再利用）によるワーカー再起動時間短縮確認 — 未着手
- [ ] T1793 [中][ランタイム][安定性] 未ハンドル Promise 拒否を Worker 側 `self.onunhandledrejection` で捕捉しメインスレッドへ構造化通知 — 未着手
- [ ] T1794 [低][ランタイム][観測性] Worker 起動・Pyodide 初期化・カーネル読込・モデル準備の各フェーズ所要時間テレメトリ（ローカルのみ）整形 — 未着手
- [ ] T1795 [低][ランタイム][メモリ] KV キャッシュ最大長自動キャップ（利用可能メモリに応じた `max_seq_len` 自動制限）の境界テスト — 未着手
- [ ] T1796 [低][ランタイム][安定性] ブラウザ拡張機能による `fetch` / `WebAssembly` フック干渉時の安全なエラー診断メッセージ整備 — 未着手
- [ ] T1797 [低][ランタイム][性能] 小モデル（stories260K / stories15M）実行時のスレッド数自動制限（過剰スレッドによる逆転防止）確認 — 未着手
- [ ] T1798 [低][ランタイム][保守] `src/runtime/contracts/` の全インターフェースに JSDoc 契約仕様と不変条件コメントを整備 — 未着手
- [ ] T1799 [低][ランタイム][安定性] OPFS 書き込みロック待機タイムアウト時のキャンセル可能 UI とリトライ導線検証 — 未着手
- [ ] T1800 [低][ランタイム][テスト] 低速 CPU / 擬似遅延環境での Worker ハートビート・応答タイムアウト誤検知防止テスト — 未着手
- [ ] T1801 [低][WebGPU][検証] `src/runtime/gpu/activations.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1802 [中][WebGPU][検証] `src/runtime/gpu/attention.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1803 [低][WebGPU][検証] `src/runtime/gpu/block-cache.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1804 [高][WebGPU][検証] `src/runtime/gpu/block.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1805 [低][WebGPU][検証] `src/runtime/gpu/convolution.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1806 [高][WebGPU][検証] `src/runtime/gpu/device.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1807 [低][WebGPU][検証] `src/runtime/gpu/extensions-chunk.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1808 [中][WebGPU][検証] `src/runtime/gpu/extensions.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1809 [中][WebGPU][検証] `src/runtime/gpu/forms.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1810 [中][WebGPU][検証] `src/runtime/gpu/kinds.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1811 [低][WebGPU][検証] `src/runtime/gpu/lazy-extensions.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1812 [中][WebGPU][検証] `src/runtime/gpu/linear.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1813 [低][WebGPU][検証] `src/runtime/gpu/moe.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1814 [低][WebGPU][検証] `src/runtime/gpu/mxfp4.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1815 [中][WebGPU][検証] `src/runtime/gpu/packings.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1816 [中][WebGPU][検証] `src/runtime/gpu/pipeline-cache.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1817 [中][WebGPU][検証] `src/runtime/gpu/reference.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1818 [中][WebGPU][検証] `src/runtime/gpu/requests.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1819 [低][WebGPU][検証] `src/runtime/gpu/start.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1820 [低][WebGPU][検証] `src/runtime/gpu/timing.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1821 [中][WebGPU][検証] `src/runtime/gpu/tokenattention.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1822 [高][WebGPU][検証] `src/runtime/gpu/tokenforms.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1823 [中][WebGPU][検証] `src/runtime/gpu/tokenrun.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1824 [高][WebGPU][検証] `src/runtime/gpu/tokens.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1825 [高][WebGPU][検証] `src/runtime/gpu/vision.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1826 [低][WebGPU][検証] `src/runtime/gpu/weights-route.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1827 [高][WebGPU][検証] `src/runtime/gpu/weights.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1828 [中][WebGPU][検証] `src/runtime/shaders/attention.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1829 [中][WebGPU][検証] `src/runtime/shaders/attentionvec.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1830 [中][WebGPU][検証] `src/runtime/shaders/bench.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1831 [中][WebGPU][検証] `src/runtime/shaders/common.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1832 [中][WebGPU][検証] `src/runtime/shaders/engine.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1833 [中][WebGPU][検証] `src/runtime/shaders/fused.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1834 [中][WebGPU][検証] `src/runtime/shaders/fuseddp4a.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1835 [低][WebGPU][検証] `src/runtime/shaders/gated-residual.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1836 [低][WebGPU][検証] `src/runtime/shaders/halves.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1837 [低][WebGPU][検証] `src/runtime/shaders/key.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1838 [低][WebGPU][検証] `src/runtime/shaders/kv-q8-0.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1839 [高][WebGPU][検証] `src/runtime/shaders/matvec.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1840 [低][WebGPU][検証] `src/runtime/shaders/mlx4.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1841 [低][WebGPU][検証] `src/runtime/shaders/moe.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1842 [低][WebGPU][検証] `src/runtime/shaders/mxfp4.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1843 [中][WebGPU][検証] `src/runtime/shaders/prompt.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1844 [中][WebGPU][検証] `src/runtime/shaders/prompttiles.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1845 [低][WebGPU][検証] `src/runtime/shaders/rotate.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1846 [中][WebGPU][検証] `src/runtime/shaders/run.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1847 [高][WebGPU][検証] `src/runtime/shaders/sample.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1848 [低][WebGPU][検証] `src/runtime/shaders/sparse-attn.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1849 [中][WebGPU][検証] `src/runtime/shaders/stages.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1850 [中][WebGPU][検証] `src/runtime/shaders/stateful.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1851 [高][WebGPU][検証] `src/runtime/shaders/steps.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1852 [高][WebGPU][検証] `src/runtime/shaders/superblocks.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1853 [低][WebGPU][検証] `src/runtime/shaders/vit.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1854 [低][WGSL][検証] `src/runtime/shaders/wgsl/activations.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1855 [低][WGSL][検証] `src/runtime/shaders/wgsl/common.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1856 [低][WGSL][検証] `src/runtime/shaders/wgsl/dequant.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1857 [低][WGSL][検証] `src/runtime/shaders/wgsl/dp4a.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1858 [低][WGSL][検証] `src/runtime/shaders/wgsl/ergo_moe.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1859 [低][WGSL][検証] `src/runtime/shaders/wgsl/ergo_residual.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1860 [低][WGSL][検証] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1861 [低][WGSL][検証] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1862 [低][WGSL][検証] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1863 [低][WGSL][検証] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1864 [低][WGSL][検証] `src/runtime/shaders/wgsl/moe.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1865 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1866 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1867 [低][WGSL][検証] `src/runtime/shaders/wgsl/quantize.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1868 [低][WGSL][検証] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1869 [低][WGSL][検証] `src/runtime/shaders/wgsl/rope.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1870 [低][WGSL][検証] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1871 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1872 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1873 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1874 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1875 [低][WebGPU][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 未着手
- [ ] T1876 [高][WebGPU][WGSL] 全 `.wgsl` モジュールに対する uniform 構造体 16 バイトアライメント（std140 準拠）自動静的検査追加 — 未着手
- [ ] T1877 [高][WebGPU][WGSL] 全生成シェーダのストレージバッファ読み書きエイリアシング（同一バッファの `read` + `read_write` 同時バインド）禁止自動検査 — 未着手
- [ ] T1878 [高][WebGPU][安定性] Apple GPU（Metal / Safari）特有の 32-bit 整数乗算・ワークグループサイズ上限（256/512）適合監査 — 未着手
- [ ] T1879 [高][WebGPU][安定性] Android Arm Mali GPU（Xiaomi 13T Pro）での `subgroups` / `f16` / `dp4a` 機能組合せ全パス数値一致検証 — 未着手
- [ ] T1880 [高][WebGPU][安定性] Android Qualcomm Adreno GPU でのシェーダコンパイル時間スパイク・バッファオフセット 256B 整列遵守監査 — 未着手
- [ ] T1881 [高][WebGPU][安定性] Windows Direct3D 12（FXC/DXC）における f32→f16 ゼロ方向丸め差とループ展開タイムアウト対策監査 — 未着手
- [ ] T1882 [高][WebGPU][安定性] Linux Vulkan（Mesa RADV / ANV / NVIDIA）での `timestamp-query`・サブグループサイズ可変（32 vs 64）耐性検証 — 未着手
- [ ] T1883 [中][WebGPU][性能] GPU 推論時の `commandEncoder` 1 ステップあたりの submit 回数・パス結合率の自動計測と回帰テスト — 未着手
- [ ] T1884 [中][WebGPU][性能] ステージングバッファ（`MAP_READ`）のダブルバッファリングによる GPU→CPU 読み戻し待機レイテンシ削減検討 — 未着手
- [ ] T1885 [中][WebGPU][WGSL] WGSL 内の `workgroupBarrier()` が非一様制御フロー（uniformity violation）に置かれないことの `naga` 厳格検査確認 — 未着手
- [ ] T1886 [中][WebGPU][WGSL] WGSL 配列インデックス境界チェック（`arrayLength` 比較）の全カーネル横断監査 — 未着手
- [ ] T1887 [中][WebGPU][WGSL] `subgroupShuffle` / `subgroupAdd` / `subgroupMax` 使用箇所の非アクティブレーン（マスク）処理正当性検証 — 未着手
- [ ] T1888 [中][WebGPU][精度] GPU 側 Softmax / RoPE / RMSNorm における `0.0 / 0.0`・`-inf - (-inf)` NaN 発生経路の網羅テスト — 未着手
- [ ] T1889 [中][WebGPU][性能] KV キャッシュ GPU バッファの段階的拡張（初期小容量 → 必要時倍増コピー）による短文チャット時 VRAM 節約検討 — 未着手
- [ ] T1890 [中][WebGPU][性能] WebGPU パイプラインキャッシュ（同一デバイス鍵内での `GPUComputePipeline` 再利用）のヒット率計測 — 未着手
- [ ] T1891 [中][WebGPU][安定性] `navigator.gpu.requestAdapter()` が null または低電力アダプタのみ返す環境での安全な判定・案内テスト — 未着手
- [ ] T1892 [中][WebGPU][安定性] 高負荷 GPU ディスパッチ分割（モバイル watchdog タイムアウト 2 秒回避のためのバッチ上限）検証 — 未着手
- [ ] T1893 [中][WebGPU][テスト] モック `GPUDevice`（`tests/fakes/gpu-model.ts`）にバインドグループ整合・バッファサイズ超過・解放後利用検出を追加 — 未着手
- [ ] T1894 [低][WebGPU][WGSL] WGSL コード生成時のインデント・行番号コメント付与による `naga`/Dawn エラー行特定の迅速化 — 未着手
- [ ] T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘルパ関数・未使用バインディング宣言を自動検出する静的チェック追加 — 未着手
- [ ] T1896 [低][WebGPU][性能] GPU 側トークンサンプリング（argmax / top-k）有効時の 4B 読み戻し vs 全語彙 logits 読み戻しの速度差定量化 — 未着手
- [ ] T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェーダ全種（int8 / int6 / Q4_K / Q6_K / ternary / binary / MXFP4）の単体数値一致表自動生成 — 未着手
- [ ] T1898 [低][WebGPU][安定性] WebGPU `device.destroy()` 呼び出し後の遅延コールバック・保留中 `mapAsync` の安全なキャンセル処理検証 — 未着手
- [ ] T1899 [低][WebGPU][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の差分サイズ監視とビルド時自動チェックの高速化 — 未着手
- [ ] T1900 [低][WebGPU][ドキュメント] `docs/notes/adding/shaders.md` に `naga` 検証・`GPUPipelineLayout` 共有・ストレージポインタ禁止規約を追記 — 未着手
- [ ] T1901 [低][WASM][カーネル] `kernels/binary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1902 [低][WASM][カーネル] `kernels/blocks/mxfp4.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1903 [低][WASM][カーネル] `kernels/blocks/row.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1904 [中][WASM][カーネル] `kernels/blocks/tile.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1905 [低][WASM][カーネル] `kernels/blocks/token.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1906 [低][WASM][カーネル] `kernels/blocks/token_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1907 [中][WASM][カーネル] `kernels/blocks/types.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1908 [低][WASM][カーネル] `kernels/blocks.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1909 [低][WASM][カーネル] `kernels/blocks_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1910 [中][WASM][カーネル] `kernels/build.py` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1911 [低][WASM][カーネル] `kernels/ceilings.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1912 [低][WASM][カーネル] `kernels/ceilings_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1913 [中][WASM][カーネル] `kernels/kernel/activations.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1914 [中][WASM][カーネル] `kernels/kernel/attention.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1915 [低][WASM][カーネル] `kernels/kernel/halves.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1916 [低][WASM][カーネル] `kernels/kernel/math.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1917 [中][WASM][カーネル] `kernels/kernel/matmul.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1918 [低][WASM][カーネル] `kernels/kernel/nextgen.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1919 [中][WASM][カーネル] `kernels/kernel/quantize.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1920 [中][WASM][カーネル] `kernels/kernel/sample.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1921 [中][WASM][カーネル] `kernels/kernel/stateful.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1922 [高][WASM][カーネル] `kernels/kernel.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1923 [中][WASM][カーネル] `kernels/kernel_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1924 [低][WASM][カーネル] `kernels/relaxed/dots.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1925 [低][WASM][カーネル] `kernels/relaxed/int8.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1926 [低][WASM][カーネル] `kernels/relaxed/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1927 [低][WASM][カーネル] `kernels/relaxed/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1928 [低][WASM][カーネル] `kernels/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1929 [低][WASM][カーネル] `kernels/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1930 [低][WASM][カーネル] `kernels/ternary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1931 [低][WASM][カーネル] `kernels/wasm64.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 未着手
- [ ] T1932 [高][WASM][精度] WASM SIMD 量子化行列積（int8 対称）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1933 [高][WASM][精度] WASM SIMD 量子化行列積（int6 パック）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1934 [高][WASM][精度] WASM SIMD 量子化行列積（Q4_0）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1935 [高][WASM][精度] WASM SIMD 量子化行列積（Q4_1）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1936 [高][WASM][精度] WASM SIMD 量子化行列積（Q4_K）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1937 [高][WASM][精度] WASM SIMD 量子化行列積（Q5_0）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1938 [高][WASM][精度] WASM SIMD 量子化行列積（Q5_K）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1939 [高][WASM][精度] WASM SIMD 量子化行列積（Q6_K）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1940 [高][WASM][精度] WASM SIMD 量子化行列積（Q8_0）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1941 [高][WASM][精度] WASM SIMD 量子化行列積（IQ1_S）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1942 [高][WASM][精度] WASM SIMD 量子化行列積（IQ2_XXS）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1943 [高][WASM][精度] WASM SIMD 量子化行列積（IQ3_XXS）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1944 [高][WASM][精度] WASM SIMD 量子化行列積（IQ4_NL）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1945 [高][WASM][精度] WASM SIMD 量子化行列積（IQ4_XS）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1946 [高][WASM][精度] WASM SIMD 量子化行列積（Ternary 1.58-bit）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1947 [高][WASM][精度] WASM SIMD 量子化行列積（Binary 1-bit）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1948 [高][WASM][精度] WASM SIMD 量子化行列積（MXFP4 E2M1）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1949 [高][WASM][精度] WASM SIMD 量子化行列積（FP16 原本）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 未着手
- [ ] T1950 [中][WASM][性能] WASM Relaxed SIMD（`i8x16.relaxed_laneselect`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1951 [中][WASM][性能] WASM Relaxed SIMD（`f32x4.relaxed_madd`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1952 [中][WASM][性能] WASM Relaxed SIMD（`i32x4.relaxed_dot_i8x16_i7x16_add`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1953 [中][WASM][性能] WASM Relaxed SIMD（`i16x8.relaxed_q15mulr_s`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1954 [中][WASM][性能] WASM Relaxed SIMD（`f32x4.relaxed_min/max`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1955 [中][WASM][性能] WASM Relaxed SIMD（`i8x16.relaxed_swizzle`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1956 [中][WASM][性能] WASM Relaxed SIMD（`f32x4.relaxed_trunc`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1957 [中][WASM][性能] WASM Relaxed SIMD（`i32x4.relaxed_trunc_f32x4_s`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 未着手
- [ ] T1958 [高][WASM][WASM64] WASM64 `i64` ポインタ演算での `u32` 暗黙切り詰め（`>> 0` / `i32` キャスト）を静的検出するリントチェック追加 — 未着手
- [ ] T1959 [高][WASM][WASM64] WASM64 `simdkernel_shared64.wasm` と `blockkernel_shared64.wasm` のマルチスレッド 5 GiB 仮想オフセット境界テスト — 未着手
- [ ] T1960 [高][WASM][安定性] WASM スレッドワーカーの `Atomics.waitAsync` 非対応環境での安全なフォールバック同期検証 — 未着手
- [ ] T1961 [中][WASM][性能] WASM 線形メモリの L1 キャッシュブロッキング（MR×NR レジスタタイリング）最適化の ARM64/x86_64 比較検証 — 未着手
- [ ] T1962 [中][WASM][性能] WASM KV キャッシュ追記（K/V append + RoPE 適用）の融合カーネル化によるメモリアクセス削減検証 — 未着手
- [ ] T1963 [中][WASM][性能] WASM GQA アテンションにおける KV ヘッド再利用（複数 Q ヘッドの同時計算）によるメモリ帯域削減検証 — 未着手
- [ ] T1964 [中][WASM][性能] WASM SwiGLU / GeGLU ゲート積＋活性化の 1 パス融合カーネル精度・速度ベンチマーク — 未着手
- [ ] T1965 [中][WASM][性能] WASM RMSNorm + 量子化（f32→int8）融合カーネルによる活性量子化オーバーヘッド削減検討 — 未着手
- [ ] T1966 [中][WASM][性能] WASM Embedding ルックアップの int8 / Q4_K / f16 直接デコード高速化 — 未着手
- [ ] T1967 [中][WASM][性能] WASM LM Head 語彙射影（150K〜256K 語彙）のマルチスレッド行分割バランス最適化 — 未着手
- [ ] T1968 [中][WASM][精度] WASM Softmax オンライン 2-pass vs 3-pass の最大誤差と 16K 長文での数値安定性比較 — 未着手
- [ ] T1969 [中][WASM][精度] WASM LayerNorm（GPT-2 / StableLM 系）の平均・分散計算における Welford / 2-pass 数値安定性検証 — 未着手
- [ ] T1970 [中][WASM][精度] WASM Conv1d（LFM2 / Qwen3.5）の状態シフト・パディング境界テスト拡充 — 未着手
- [ ] T1971 [中][WASM][精度] WASM Gated DeltaNet 状態行列更新の数値発散防止と Python 参照一致テスト — 未着手
- [ ] T1972 [中][WASM][精度] WASM RWKV-7 WKV 状態更新の減衰係数極端値（0 / 1 近傍）における精度・NaN 防止テスト — 未着手
- [ ] T1973 [中][WASM][精度] WASM MoE ルーター Softmax + Top-K 選択のタイブレーク順序と重み再正規化検証 — 未着手
- [ ] T1974 [中][WASM][精度] WASM MLA（Multi-head Latent Attention）低ランク射影のワークバッファ境界検証 — 未着手
- [ ] T1975 [中][WASM][精度] WASM iRoPE / Chunked Attention のチャンク境界マスクと位置オフセット検証 — 未着手
- [ ] T1976 [中][WASM][ビルド] AssemblyScript コンパイラ最新化時の生成バイナリサイズ・速度・出力一致自動検証手順整備 — 未着手
- [ ] T1977 [中][WASM][ビルド] `wasm-opt` パス（`--enable-simd`, `--enable-relaxed-simd`, `--enable-memory64`, `--enable-threads`）の機能フラグ整合チェック強化 — 未着手
- [ ] T1978 [中][WASM][ビルド] WASM バイナリのカスタムセクション（name / sourceMappingURL）本番除去確認によるサイズ削減 — 未着手
- [ ] T1979 [中][WASM][テスト] WASM カーネル全エクスポートに対するゼロ長（`n=0`）・1 要素（`n=1`）入力クラッシュ防止ファズテスト — 未着手
- [ ] T1980 [中][WASM][テスト] WASM カーネルの入力バッファと出力バッファが重複（in-place）する呼び出しの安全性監査 — 未着手
- [ ] T1981 [低][WASM][性能] WASM カーネル内での 64-bit 整数除算・剰余のシフト/ビットマスク置換によるループ高速化棚卸し — 未着手
- [ ] T1982 [低][WASM][性能] WASM `memory.copy` / `memory.fill` バルクメモリ命令の有効化確認とクリア処理高速化 — 未着手
- [ ] T1983 [低][WASM][性能] WASM SIMD ロード/ストアのアライメントヒント明示化による ARM NEON / x86 AVX 翻訳効率向上検証 — 未着手
- [ ] T1984 [低][WASM][テスト] Chrome V8 / Firefox SpiderMonkey / Safari JSC の 3 エンジン間での WASM SIMD 演算結果ビット一致度計測 — 未着手
- [ ] T1985 [低][WASM][テスト] ネイティブ `simdkernel.so` と WASM `simdkernel_plain.wasm` の全関数出力一致回帰テスト — 未着手
- [ ] T1986 [低][WASM][メモリ] WASM スクラッチパッド（一時領域）のオフセット重なり検出アサーション（デバッグビルド用）追加 — 未着手
- [ ] T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバッファ（TLS 相当）のキャッシュライン偽共有（64B パディング）対策検証 — 未着手
- [ ] T1988 [低][WASM][性能] WASM `ceilings` 計測の L1/L2/L3/DRAM 階層別帯域カーブ出力追加 — 未着手
- [ ] T1989 [低][WASM][保守] AssemblyScript ソースの共通型・定数ヘッダ整理と重複ヘルパ削減 — 未着手
- [ ] T1990 [低][WASM][テスト] WASM カーネル単体ベンチマークの回帰しきい値（前回比 -15% 警告）設定 — 未着手
- [ ] T1991 [低][WASM][安定性] WASM `WebAssembly.instantiateStreaming` 失敗時（MIME タイプ不備サーバ）の `ArrayBuffer` フォールバック検証 — 未着手
- [ ] T1992 [低][WASM][性能] WASM 量子化デコードテーブル（ルックアップ表）の静的データ領域配置最適化とキャッシュ局所性確認 — 未着手
- [ ] T1993 [低][WASM][精度] WASM サンプリングの極小温度（`temperature = 1e-6`）時のオーバーフロー回避（greedy 切替）検証 — 未着手
- [ ] T1994 [低][WASM][精度] WASM サンプリングの全トークン `-Infinity` マスク（文法制約矛盾）時の安全フォールバック検証 — 未着手
- [ ] T1995 [低][WASM][性能] WASM プロンプト事前充填のバッチサイズ（16 / 32 / 64）別 ARM64・x86_64 速度プロファイル更新 — 未着手
- [ ] T1996 [低][WASM][ビルド] `kernels/build.py` の並列ビルド対応によるローカル全 21 バイナリ再生成時間短縮 — 未着手
- [ ] T1997 [低][WASM][テスト] WASM メモリ確保失敗時の JS 側クリーンアップと再試行可能性（別小型モデルへの切替）テスト — 未着手
- [ ] T1998 [低][WASM][保守] `tests/kernels/` と `tests/kernels-browser/` の重複テストケース整理と網羅表作成 — 未着手
- [ ] T1999 [低][WASM][ドキュメント] `docs/notes/adding/kernel.md` に WASM64・`wasm-opt` 予算・Relaxed SIMD 対称テスト手順を追記 — 未着手
- [ ] T2000 [低][WASM][検証] 全 21 WASM バイナリの `wasm-validate`（wabt / wasm-tools）完全準拠チェックを CI に追加 — 未着手
- [ ] T2001 [中][UI][保守] `src/page/address.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2002 [低][UI][保守] `src/page/answer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2003 [低][UI][保守] `src/page/asr-panel.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2004 [中][UI][保守] `src/page/audio.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2005 [中][UI][保守] `src/page/branches.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2006 [高][UI][保守] `src/page/checkpoint-transfer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2007 [中][UI][保守] `src/page/choose.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2008 [低][UI][保守] `src/page/choosing.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2009 [低][UI][保守] `src/page/code-interpreter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2010 [低][UI][保守] `src/page/compare.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2011 [中][UI][保守] `src/page/components/HistoryDrawer.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2012 [低][UI][保守] `src/page/components/ModelCard.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2013 [低][UI][保守] `src/page/components/ModelDetails.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2014 [高][UI][保守] `src/page/components/ModelPicker.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2015 [中][UI][保守] `src/page/components/ModelPickerFilters.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2016 [低][UI][保守] `src/page/components/OfflineBanner.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2017 [低][UI][保守] `src/page/components/StatusIndicator.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2018 [中][UI][保守] `src/page/composer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2019 [低][UI][保守] `src/page/context-meter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2020 [中][UI][保守] `src/page/decide-runtime.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2021 [低][UI][保守] `src/page/decide.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2022 [低][UI][保守] `src/page/diagnostics.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2023 [低][UI][保守] `src/page/dom.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2024 [中][UI][保守] `src/page/draw.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2025 [中][UI][保守] `src/page/embed-bridge.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2026 [中][UI][保守] `src/page/embed-element.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2027 [低][UI][保守] `src/page/fields.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2028 [低][UI][保守] `src/page/first.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2029 [中][UI][保守] `src/page/folder.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2030 [低][UI][保守] `src/page/heard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2031 [低][UI][保守] `src/page/hf-mirror.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2032 [中][UI][保守] `src/page/history.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2033 [中][UI][保守] `src/page/i18n.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2034 [高][UI][保守] `src/page/image.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2035 [低][UI][保守] `src/page/isolation.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2036 [低][UI][保守] `src/page/lines.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2037 [中][UI][保守] `src/page/list.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2038 [低][UI][保守] `src/page/local-loader.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2039 [低][UI][保守] `src/page/lora.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2040 [中][UI][保守] `src/page/main.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2041 [低][UI][保守] `src/page/markdown-enhance.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2042 [低][UI][保守] `src/page/markdown.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2043 [中][UI][保守] `src/page/mobile-ui.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2044 [中][UI][保守] `src/page/model.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2045 [低][UI][保守] `src/page/multitab-locks.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2046 [中][UI][保守] `src/page/multitab-sync.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2047 [低][UI][保守] `src/page/offline.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2048 [中][UI][保守] `src/page/openai-client.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2049 [低][UI][保守] `src/page/opening.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2050 [中][UI][保守] `src/page/opfs-repair.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2051 [低][UI][保守] `src/page/parameters.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2052 [低][UI][保守] `src/page/persistence.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2053 [低][UI][保守] `src/page/picker-state.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2054 [中][UI][保守] `src/page/presets.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2055 [中][UI][保守] `src/page/rag-panel.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2056 [高][UI][保守] `src/page/receiver.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2057 [低][UI][保守] `src/page/recovery.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2058 [低][UI][保守] `src/page/remaining.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2059 [中][UI][保守] `src/page/remembered.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2060 [中][UI][保守] `src/page/repository.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2061 [中][UI][保守] `src/page/settings.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2062 [低][UI][保守] `src/page/shiki-langs.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2063 [低][UI][保守] `src/page/shortcuts.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2064 [低][UI][保守] `src/page/store.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2065 [中][UI][保守] `src/page/structured-doc.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2066 [中][UI][保守] `src/page/support-report.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2067 [低][UI][保守] `src/page/target.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2068 [低][UI][保守] `src/page/thermal-badge.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2069 [低][UI][保守] `src/page/thought.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2070 [低][UI][保守] `src/page/tool-card.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2071 [低][UI][保守] `src/page/translating.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2072 [中][UI][保守] `src/page/voice.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2073 [低][UI][保守] `src/page/wake-guard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2074 [中][カタログ][保守] `src/models/builders.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2075 [低][カタログ][保守] `src/models/catalog.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2076 [低][カタログ][保守] `src/models/filled.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2077 [中][カタログ][保守] `src/models/formats.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2078 [高][カタログ][保守] `src/models/licenses.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2079 [低][カタログ][保守] `src/models/listed.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2080 [中][カタログ][保守] `src/models/memory.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2081 [高][カタログ][保守] `src/models/picker-meta.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2082 [低][カタログ][保守] `src/models/sampling.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2083 [低][CSS][保守] `src/styles/benchmark.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2084 [高][CSS][保守] `src/styles/chat.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2085 [低][CSS][保守] `src/styles/decide.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2086 [中][CSS][保守] `src/styles/picker/cards.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2087 [低][CSS][保守] `src/styles/picker/detail.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2088 [中][CSS][保守] `src/styles/picker/filters.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2089 [中][CSS][保守] `src/styles/picker/modal.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2090 [低][CSS][保守] `src/styles/picker.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2091 [低][CSS][保守] `src/styles/tokens.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 未着手
- [ ] T2092 [高][UI][モバイル] iPhone SE / Android 狭小幅での長文ユーザー入力（10行超ペースト）時における `#prompt` 最大高さキャップと内部スクロール検証 — 未着手
- [ ] T2093 [高][UI][モバイル] コンポーザー送信後のテキストエリア高さ自動リセットとモバイルキーボード維持/収納挙動の最適化 — 未着手
- [ ] T2094 [高][UI][バンドル] 初期ロード時のクリティカルパス JS/CSS 合計を Slow 4G（1.6 Mbps / 150ms RTT）で TTI < 2.0s に収める計測ゲート追加 — 未着手
- [ ] T2095 [中][UI][UX] 空の送信・空白のみ送信のガードと Shift+Enter 改行 / Cmd+Enter 送信のデスクトップ・モバイル挙動統一テスト — 未着手
- [ ] T2096 [中][UI][UX] モデルダウンロード・ロード中に別モデルへ切り替えた際の旧プログレスバー即時破棄と新ロードクリーン開始テスト — 未着手
- [ ] T2097 [中][UI][UX] チャット応答のコードブロック言語ラベル表示・行番号トグル・長い 1 行の折り返し切替オプション検討 — 未着手
- [ ] T2098 [中][UI][a11y] 全アイコン専用ボタン（設定・添付・マイク・送信・履歴・閉じる）の `aria-label` とツールチップの日英整合監査 — 未着手
- [ ] T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮小（システム文字サイズ 200% ズーム）時のレイアウト破綻ゼロ検証 — 未着手
- [ ] T2100 [低][UI][テスト] 全 UI コンポーネント（Preact TSX 7 ファイル）の単体レンダリング・イベント契約テスト拡充 — 未着手
- [ ] T2101 [中][品質][例外] `src/benchmark/isolation.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2102 [中][品質][例外] `src/benchmark/memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2103 [中][品質][例外] `src/benchmark/model.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2104 [中][品質][例外] `src/benchmark/page-memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2105 [中][品質][例外] `src/benchmark/run.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2106 [中][品質][例外] `src/benchmark/wake.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2107 [中][品質][例外] `src/page/draw.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2108 [中][品質][例外] `src/page/embed-bridge.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2109 [中][品質][例外] `src/page/hf-mirror.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2110 [中][品質][例外] `src/page/i18n.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2111 [中][品質][例外] `src/page/image.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2112 [中][品質][例外] `src/page/isolation.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2113 [中][品質][例外] `src/page/list.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2114 [中][品質][例外] `src/page/main.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2115 [中][品質][例外] `src/page/multitab-sync.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2116 [中][品質][例外] `src/page/presets.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2117 [中][品質][例外] `src/page/remembered.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2118 [中][品質][例外] `src/page/structured-doc.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2119 [中][品質][例外] `src/page/support-report.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2120 [中][品質][例外] `src/page/tool-card.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2121 [中][品質][例外] `src/page/voice.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2122 [中][品質][例外] `src/page/wake-guard.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2123 [中][品質][例外] `src/runtime/benchmark/gpu/device.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2124 [中][品質][例外] `src/runtime/benchmark/memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2125 [中][品質][例外] `src/runtime/benchmark/sections.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2126 [中][品質][例外] `src/runtime/benchmark/storage.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2127 [中][品質][例外] `src/runtime/failure.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2128 [中][品質][例外] `src/runtime/forward.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2129 [中][品質][例外] `src/runtime/forward/memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2130 [中][品質][例外] `src/runtime/forward/threads.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2131 [中][品質][例外] `src/runtime/gpu/pipeline-cache.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2132 [中][品質][例外] `src/runtime/kept/cache.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2133 [中][品質][例外] `src/runtime/kept/opfs.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2134 [中][品質][例外] `src/runtime/schemas.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2135 [中][品質][例外] `src/runtime/updated.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2136 [中][品質][例外] `src/runtime/worker.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2137 [中][品質][例外] `src/runtime/worker/alone.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2138 [中][品質][例外] `src/runtime/worker/conduct.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2139 [中][品質][例外] `src/runtime/worker/convert.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2140 [中][品質][例外] `src/runtime/worker/kv-snapshot.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2141 [中][品質][例外] `src/runtime/worker/load.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2142 [中][品質][例外] `src/runtime/worker/pool.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2143 [中][品質][例外] `src/runtime/worker/pyodide.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2144 [中][品質][例外] `src/runtime/worker/ranges.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2145 [中][品質][例外] `src/runtime/worker/runtime.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2146 [中][品質][例外] `src/runtime/worker/sources.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2147 [中][品質][例外] `src/runtime/worker/translate.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2148 [中][品質][例外] `src/runtime/worker/vision.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 未着手
- [ ] T2149 [高][品質][型安全] `src/runtime/forward/engine.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2150 [高][品質][型安全] `src/runtime/forward/gpuside.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2151 [高][品質][型安全] `src/runtime/forward/alone.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2152 [高][品質][型安全] `src/runtime/forward/memory.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2153 [高][品質][型安全] `src/runtime/gpu/device.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2154 [高][品質][型安全] `src/runtime/gpu/block.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2155 [高][品質][型安全] `src/runtime/gpu/weights.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2156 [高][品質][型安全] `src/runtime/gpu/tokens.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2157 [高][品質][型安全] `src/runtime/gpu/tokenforms.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2158 [高][品質][型安全] `src/runtime/gpu/vision.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2159 [高][品質][型安全] `src/runtime/worker/runtime.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2160 [高][品質][型安全] `src/runtime/worker/weights.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2161 [高][品質][型安全] `src/runtime/worker/convert.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2162 [高][品質][型安全] `src/runtime/jobs.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2163 [高][品質][型安全] `src/runtime/kept/opfs.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2164 [高][品質][型安全] `src/runtime/shaders.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2165 [高][品質][型安全] `src/runtime/shaders/steps.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2166 [高][品質][型安全] `src/runtime/shaders/sample.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2167 [高][品質][型安全] `src/runtime/shaders/superblocks.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2168 [高][品質][型安全] `src/runtime/benchmark/sections.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2169 [高][品質][型安全] `src/runtime/benchmark/nextgen.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2170 [高][品質][型安全] `src/runtime/benchmark/gpu/device.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2171 [高][品質][型安全] `src/page/main.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2172 [高][品質][型安全] `src/page/receiver.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2173 [高][品質][型安全] `src/page/image.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2174 [高][品質][型安全] `src/page/checkpoint-transfer.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2175 [高][品質][型安全] `src/page/settings.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2176 [高][品質][型安全] `src/page/mobile-ui.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2177 [高][品質][型安全] `src/page/rag-panel.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2178 [高][品質][型安全] `src/page/audio.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2179 [高][品質][型安全] `src/page/branches.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2180 [高][品質][型安全] `src/page/history.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2181 [高][品質][型安全] `src/page/compare.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2182 [高][品質][型安全] `src/page/code-interpreter.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2183 [高][品質][型安全] `src/page/decide.tsx` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2184 [高][品質][型安全] `src/page/embed-bridge.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2185 [高][品質][型安全] `src/page/openai-client.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2186 [高][品質][型安全] `src/page/opfs-repair.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2187 [高][品質][型安全] `src/page/local-loader.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2188 [高][品質][型安全] `src/models/picker-meta.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 未着手
- [ ] T2189 [中][品質][型安全] `tests/types.ts` の `CAST_MOST` しきい値を 59 → 45 → 30 へ段階ラチェット引き下げ — 未着手
- [ ] T2190 [中][品質][型安全] `tests/types.ts` の非 null アサーション `!` 上限ラチェット（現在 47）を新設し段階削減 — 未着手
- [ ] T2191 [中][品質][型安全] `src/runtime/contracts/` の全 Discriminated Union に対する `assertNever` 網羅性チェック導入 — 未着手
- [ ] T2192 [中][品質][型安全] `JSON.parse` 呼び出し全箇所の戻り値を `unknown` として受け構造検証するガード徹底 — 未着手
- [ ] T2193 [中][品質][静的解析] Python 側 `src/python/` の全関数における戻り値型・引数型注釈率 100% 達成と `pyright` strict 強化 — 未着手
- [ ] T2194 [中][品質][静的解析] `tests/checks/silent-check.ts` の許容件数上限ラチェット導入（106 件からの段階削減） — 未着手
- [ ] T2195 [低][品質][保守] 未使用の型定義・インターフェース・enum メンバーの自動検出と清掃 — 未着手
- [ ] T2196 [低][品質][保守] エラーコード定数表（`src/runtime/failure.ts`）と Python 側エラー種別の 1 対 1 対応テスト — 未着手
- [ ] T2197 [低][品質][保守] 浮動小数点比較での厳密等号（`===`）と `Number.isFinite` 欠落箇所の静的監査 — 未着手
- [ ] T2198 [低][品質][保守] `Object.fromEntries` / 動的キーアクセスに対するプロトタイプ汚染防御（`Object.hasOwn` / `Map` 化）監査 — 未着手
- [ ] T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化によるホットパスでの再生成排除監査 — 未着手
- [ ] T2200 [低][品質][保守] 全 `console.log` / `console.debug` 本番残存箇所の監査と診断ログレベル統一 — 未着手
- [ ] T2201 [中][履歴回収][検証] 過去タスク `T101`（[性能] Memory64 で 4GB を超えるモデルを載せる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2202 [中][履歴回収][検証] 過去タスク `T106`（[追加] Llama 3 系に対応する）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2203 [中][履歴回収][検証] 過去タスク `T111`（[運用] Pyodide と NumPy を Service Worker で保持して、2 回目以降とオフラインを…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2204 [中][履歴回収][検証] 過去タスク `T113`（[運用] iOS Safari では Service Worker（隔離）の下で Pyodide の NumPy …）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2205 [中][履歴回収][検証] 過去タスク `T115`（[性能] 32 ビットのメモリに残すか、使い回すかを、forward が実際に置くものから決める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2206 [中][履歴回収][検証] 過去タスク `T116`（[運用] 保存した変換の鍵に、ビット数と変換器の版を入れる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2207 [中][履歴回収][検証] 過去タスク `T117`（[運用] Service Worker の写しの 3 つの直し）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2208 [中][履歴回収][検証] 過去タスク `T118`（[運用] Pyodide の読み込みの期限を「進まない時間」で決める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2209 [中][履歴回収][検証] 過去タスク `T119`（[描画] レビューで出た画面の小さな直し）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2210 [中][履歴回収][検証] 過去タスク `T124`（[追加] qwen3 を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2211 [中][履歴回収][検証] 過去タスク `T125`（[追加] mistral を llama の別名として読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2212 [中][履歴回収][検証] 過去タスク `T127`（[追加] chat_template.jinja を読む、と selectattr）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2213 [中][履歴回収][検証] 過去タスク `T129`（[運用][変換] 取得と読み込みの境界の残り（2026-09-26 の Opus xhigh のレビューから））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2214 [中][履歴回収][検証] 過去タスク `T130`（[性能][CPU] 共有のメモリを断られたときも、KV が文脈の終わりまで入るようにする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2215 [中][履歴回収][検証] 過去タスク `T132`（[追加] 大きいモデル（3B 級と 7〜8B）を一覧に足す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2216 [中][履歴回収][検証] 過去タスク `T133`（[性能] 自動のビット数: 64 ビットのメモリのあるブラウザでは int8 のまま）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2217 [中][履歴回収][検証] 過去タスク `T134`（[計測][計測実行] 総合的なベンチマーク: CPU の計測と GPU の計測を 1 つに）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2218 [中][履歴回収][検証] 過去タスク `T136`（[性能][変換] Hugging Face などからの取得を速くする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2219 [中][履歴回収][検証] 過去タスク `T138`（[追加] 書式を本物に寄せる残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2220 [中][履歴回収][検証] 過去タスク `T143`（[追加][変換] `?hf=` の書式の特殊トークンと BOS を変換器で合わせる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2221 [中][履歴回収][検証] 過去タスク `T144`（[運用] T124・T138 のレビューの残り（試験・道具・エラーの文））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2222 [中][履歴回収][検証] 過去タスク `T152`（[性能][WebGPU] 生成を GPU に置く（端末で測って選ぶ））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2223 [中][履歴回収][検証] 過去タスク `T164`（[計測][計測実行] Python の側の費用と、本物の logits の sample）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2224 [中][履歴回収][検証] 過去タスク `T187`（[試験][WebGPU] gpu-check の logits と DP4A の線を、CPU の誤差でなく自分の目盛りで）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2225 [中][履歴回収][検証] 過去タスク `T210`（[性能][WebGPU] GPU だけのモデルの CPU の側を減らす）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2226 [中][履歴回収][検証] 過去タスク `T212`（[試験][変換] Qwen3 の safetensors の道の固定値を残す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2227 [中][履歴回収][検証] 過去タスク `T215`（[バグ][解析分割] SmolLM2 の語彙に無い 1 バイトの語片で encode が KeyError）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2228 [中][履歴回収][検証] 過去タスク `T216`（[バグ][解析分割] sentencepiece の正規化の残り 3 つ）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2229 [中][履歴回収][検証] 過去タスク `T217`（[運用][WebGPU] レビューを付けずに入れた WebGPU の変更をまとめて見る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2230 [中][履歴回収][検証] 過去タスク `T219`（[バグ][WebGPU] GPU の生成で有限でない logits を見つける）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2231 [中][履歴回収][検証] 過去タスク `T225`（[バグ][WebGPU] NVIDIA（Turing）で `/benchmark/` の層の検査が全部 WRONG）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2232 [中][履歴回収][検証] 過去タスク `T230`（[追加][Bonsai] 3 値の重み（PTQ1_0・PQ2_0）を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2233 [中][履歴回収][検証] 過去タスク `T234`（[文書][Bonsai] Bonsai 2 の結果を docs と gist に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2234 [中][履歴回収][検証] 過去タスク `T235`（[追加][Bonsai] Ternary-Bonsai-1.7B を一覧に（PQ2_0 を int8 に広げる読み…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2235 [中][履歴回収][検証] 過去タスク `T243`（[バグ][CPU] CPU の float16 の読みが NaN を有限の数にする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2236 [中][履歴回収][検証] 過去タスク `T244`（[バグ][CPU] float16 のキャッシュは、CPU が自分で書いた NaN を ±65536 と読み戻す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2237 [中][履歴回収][検証] 過去タスク `T247`（[追加][モデル] Qwen3.5 のほかの大きさを一覧に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2238 [中][履歴回収][検証] 過去タスク `T249`（[追加][モデル] 日本語の軽いモデルと中くらいのモデルを一覧に（rinna GPT-2 xsmall・mediu…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2239 [中][履歴回収][検証] 過去タスク `T264`（[バグ][変換] 変換器が BOS を決定（`?hf=` の Qwen3 8B 系も `<|im_start|>`…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2240 [中][履歴回収][検証] 過去タスク `T268`（[バグ][遠隔試験] `preview.yml` の「Offline (T111)」が WebKit で落ちる不具…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2241 [中][履歴回収][検証] 過去タスク `T271`（[性能][Bonsai][WebGPU] 27B を GPU に載せる（T232 の段 2・Qwen3.5/Del…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2242 [中][履歴回収][検証] 過去タスク `T279`（[調査][Bonsai] Ternary Bonsai 1.7B をスマホで検証（484 MB））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2243 [中][履歴回収][検証] 過去タスク `T286`（[追加][Bonsai] 1-bit Bonsai 一族（1.7B・4B・8B・27B）を追加）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2244 [中][履歴回収][検証] 過去タスク `T291`（[追加][モデル] Qwen3.5 考える形項目の存続判断）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2245 [中][履歴回収][検証] 過去タスク `T296`（[性能][WebGPU] 1 トークン attention の選択形を記憶）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2246 [中][履歴回収][検証] 過去タスク `T299`（[バグ][変換] `convert()` 早期失敗時の OPFS 残存確認と `partialByte`/`par…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2247 [中][履歴回収][検証] 過去タスク `T301`（[描画][計測実行] /benchmark/ の Warnings の文面と残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2248 [中][履歴回収][検証] 過去タスク `T305`（[追加][解析分割] BOS もダミーの空白も置かないモデル（h2o-danube3 など））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2249 [中][履歴回収][検証] 過去タスク `T306`（[追加][変換] 古い並びの GPT-NeoX の GGUF を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2250 [中][履歴回収][検証] 過去タスク `T307`（[運用][変換] `gguf_check.py` に「原本は GGUF の bfloat16」の参照）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2251 [中][履歴回収][検証] 過去タスク `T308`（[整理][変換] 特殊トークンの後の空白を、変換器が normalizer から決める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2252 [中][履歴回収][検証] 過去タスク `T309`（[文書][変換] ページの「開けるモデル」の文と README に、足した形を書く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2253 [中][履歴回収][検証] 過去タスク `T329`（[追加][Gemma4] 層ごとの埋め込み（per-layer input））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2254 [中][履歴回収][検証] 過去タスク `T330`（[追加][Gemma4] KV の共有（後ろの層が前の層の K と V を使う））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2255 [中][履歴回収][検証] 過去タスク `T331`（[追加][Gemma4] 層の残り（v_norm・layer_scale・倍幅 FFN・広 head・propor…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2256 [中][履歴回収][検証] 過去タスク `T334`（[性能][Gemma4][WebGPU] Gemma 4 を GPU に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2257 [中][履歴回収][検証] 過去タスク `T336`（[追加][Neohorse][MLX] NeoHorse-Jev-4B（判断のモデル））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2258 [中][履歴回収][検証] 過去タスク `T345`（[バグ][遠隔試験] SmolLM2 135M Instruct の固定値が今の項目と合わない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2259 [中][履歴回収][検証] 過去タスク `T357`（[整理][遠隔試験] 試験基盤の共通化と道具の分割（網・作り物・GPU/参照/偽物/取得））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2260 [中][履歴回収][検証] 過去タスク `T359`（[整理][変換] 変換器・エンジンのアーキテクチャ分岐を 1 つの表に（Strategy / Registry））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2261 [中][履歴回収][検証] 過去タスク `T362`（[追加][Saluki][変換] K 量子化と i 量子化の読み手（10 種類 → float32））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2262 [中][履歴回収][検証] 過去タスク `T363`（[追加][Saluki][CPU] 詰め方のまま持つ dtype と、そこから掛けるカーネル）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2263 [中][履歴回収][検証] 過去タスク `T364`（[追加][Saluki] 一覧に入れて、参照と本番で確かめる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2264 [中][履歴回収][検証] 過去タスク `T366`（[整理][WebGPU] 端末の鍵を、関数の文でなく出来上がる WGSL の文から作る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2265 [中][履歴回収][検証] 過去タスク `T368`（[整理][その他] `.ts` にする（1 ファイルずつ））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2266 [中][履歴回収][検証] 過去タスク `T369`（[運用][変換] `CONVERTER` を上げる回: 待っている変換器の直しをまとめて）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2267 [中][履歴回収][検証] 過去タスク `T375`（[整理][その他] 抽象化（TypeScript の側）: エンジンのアーキテクチャごとの分岐を 1 つの表に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2268 [中][履歴回収][検証] 過去タスク `T378`（[整理][その他] 状態に持ち主を: 共有の入れ物をなくす）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2269 [中][履歴回収][検証] 過去タスク `T379`（[整理][WebGPU] シェーダの目録を 1 つに（端末の鍵・Worker・網が同じ一覧を読む））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2270 [中][履歴回収][検証] 過去タスク `T382`（[整理][WebGPU] GPU だけに置けない理由の文が事実と合わない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2271 [中][履歴回収][検証] 過去タスク `T394`（[速度][CPU] カーネルの標本抽出: 罰を 2 つ使うと直近の語の輪を毎ステップ 2 回写す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2272 [中][履歴回収][検証] 過去タスク `T395`（[バグ][CPU] 温度・top-p・繰り返しの罰の値を検査していない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2273 [中][履歴回収][検証] 過去タスク `T398`（[速度][CPU] GPU がステップを取らない間も、1 トークンごとに `tokenBlock` を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2274 [中][履歴回収][検証] 過去タスク `T400`（[バグ][変換] トークナイザの言うことで、変換器がまだ読んでいないもの）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2275 [中][履歴回収][検証] 過去タスク `T401`（[試験][変換] 変換の始まりを見る試験と道具が足りない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2276 [中][履歴回収][検証] 過去タスク `T403`（[バグ][変換] 変換が途中で失敗すると、保存用に開いた OPFS のハンドルが閉じられない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2277 [中][履歴回収][検証] 過去タスク `T407`（[整理][変換] `convert()` の後始末で `steps.return()` が投げると、後ろの `de…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2278 [中][履歴回収][検証] 過去タスク `T409`（[計測][遠隔試験] `tests/abba-convert.sh` の「± 標準誤差」は run の中のもので、…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2279 [中][履歴回収][検証] 過去タスク `T415`（[試験][変換] 段取りの試験に期限が無い）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2280 [中][履歴回収][検証] 過去タスク `T416`（[整理][文書] フォルダのボタンの説明（`src/pages/index.astro` の `title`）に候…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2281 [中][履歴回収][検証] 過去タスク `T419`（[整理][変換] 頭と一緒に届いた分でまだ使っていないもの・数えていないもの）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2282 [中][履歴回収][検証] 過去タスク `T42`（ブラウザの中で Hugging Face 形式を変換して動かす）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2283 [中][履歴回収][検証] 過去タスク `T422`（[整理][遠隔試験] `tests/conducting.mjs` の `converted()` がジェネレータ…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2284 [中][履歴回収][検証] 過去タスク `T423`（[整理][遠隔試験] `page_27b.py --broken tiled` と `reference_qwen…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2285 [中][履歴回収][検証] 過去タスク `T425`（[整理][遠隔試験] `tests/ci.mjs run A + B` は `--ref` を 1 つしか取らない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2286 [中][履歴回収][検証] 過去タスク `T427`（[整理][変換] フォルダの「ファイルが無い」の文をフォルダの言葉に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2287 [中][履歴回収][検証] 過去タスク `T433`（[整理][その他] 開発中の `npm run dev` は zip を始めに 1 回しか作らない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2288 [中][履歴回収][検証] 過去タスク `T439`（[整理][その他] 更新の後、古いページのモデルが黙って遅い道で動き続ける）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2289 [中][履歴回収][検証] 過去タスク `T441`（[整理][遠隔試験] Firefox のオフラインの試験が何も見ていない見込み、と `updated-in-bro…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2290 [中][履歴回収][検証] 過去タスク `T442`（[整理][その他] T367.4 の小さな気づき）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2291 [中][履歴回収][検証] 過去タスク `T446`（[バグ][計測実行] `/benchmark/` の Storage の節が Windows の Playwrig…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2292 [中][履歴回収][検証] 過去タスク `T447`（[整理][遠隔試験] `compare-engines` の側の偏りと、束ねた `helper` の速さの前後）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2293 [中][履歴回収][検証] 過去タスク `T449`（[整理][その他] T367.6 の気づき（`coi.js` の名残りと、見る CI の無さ））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2294 [中][履歴回収][検証] 過去タスク `T452`（[バグ][遠隔試験] `tests/page_ternary.sh` が項目の options なしで測る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2295 [中][履歴回収][検証] 過去タスク `T453`（[バグ][遠隔試験] `tests/write.mjs` が dtype に依らず「int8 N GB」と書く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2296 [中][履歴回収][検証] 過去タスク `T454`（[整理][CPU] float32 の `Llama` は `rope_scaling` を黙って読まない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2297 [中][履歴回収][検証] 過去タスク `T455`（[整理][WebGPU] GPU の側に時計が 2 つある）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2298 [中][履歴回収][検証] 過去タスク `T456`（[整理][WebGPU] `cpuStepEnded()` は始まりの無い終わりも時間を書く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2299 [中][履歴回収][検証] 過去タスク `T458`（[整理][遠隔試験] エンジンが GPU の側に言い忘れる壊し方は全部の組でしか落ちない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2300 [中][履歴回収][検証] 過去タスク `T461`（[バグ][その他] 組み立ての途中で投げた `Llama` が forward.js のエンジンを手放さない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2301 [中][履歴回収][検証] 過去タスク `T474`（[整理][遠隔試験] 境目の型の残り: 読み手が読めない形の一覧、試験の計画、`index.astro` の `i…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2302 [中][履歴回収][検証] 過去タスク `T476`（[整理][その他] worker の `!` 106 個: 当てにしている状態を引数で受ける）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2303 [中][履歴回収][検証] 過去タスク `T477`（[整理][その他] forward の型の残り: `gpuStatus` の null、カーネルの署名、`!` 1…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2304 [中][履歴回収][検証] 過去タスク `T478`（[整理][WebGPU] シェーダの型の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2305 [中][履歴回収][検証] 過去タスク `T479`（[整理][WebGPU] GPU の Worker の型の残り: 嘘を言う型 2 つ、`!` 153 個）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2306 [中][履歴回収][検証] 過去タスク `T481`（[整理][遠隔試験] 構文木の比べを `tests/` に: 束の比べが通す違いを見る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2307 [中][履歴回収][検証] 過去タスク `T487`（[整理][その他] T375.5 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2308 [中][履歴回収][検証] 過去タスク `T488`（[整理][WebGPU] T379 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2309 [中][履歴回収][検証] 過去タスク `T489`（[整理][その他] T380.1 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2310 [中][履歴回収][検証] 過去タスク `T491`（[整理][WebGPU] T380.3 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2311 [中][履歴回収][検証] 過去タスク `T499`（[整理][WebGPU] T391.4 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2312 [中][履歴回収][検証] 過去タスク `T501`（[整理][変換] GGUF の読めない型の断り文を一覧非表示に簡素化）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2313 [中][履歴回収][検証] 過去タスク `T502`（[整理][その他] T363（Saluki エンジン）以降の残課題整理）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2314 [中][履歴回収][検証] 過去タスク `T503`（[整理][Saluki] 塊のモデルの文面整理と SIMD 非対応時の拒否実装）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2315 [中][履歴回収][検証] 過去タスク `T504`（[調査][変換] llama.cpp との機能差調査と取り込み方針決定）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2316 [中][履歴回収][検証] 過去タスク `T505`（[追加][変換] GGUF を URL とフォルダからそのまま開く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2317 [中][履歴回収][検証] 過去タスク `T508`（[整理][変換] T505.3（GGUF 入口）以降の残課題と文面反映）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2318 [中][履歴回収][検証] 過去タスク `T509`（[整理][解析分割] T257（トークナイザ変換）以降の残課題修正）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2319 [中][履歴回収][検証] 過去タスク `T510`（[整理][Gemma4] T261.1・T261.2 の残り（窓 KV リング化・計画検査・文面））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2320 [中][履歴回収][検証] 過去タスク `T513`（[性能][モデル] スマホ向け量子化組み合わせの比較調査と既定 int8 維持決定）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2321 [中][履歴回収][検証] 過去タスク `T517`（[追加][モデル] LINE（LY）日本語モデル 3 種の一覧追加）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2322 [中][履歴回収][検証] 過去タスク `T518`（[整理][Gemma4] T331.2・T330.2 残課題（共有層の窓一致検査））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2323 [中][履歴回収][検証] 過去タスク `T519`（[調査][変換] wllama の設計調査と同一 GGUF 速度比較）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2324 [中][履歴回収][検証] 過去タスク `T521`（[整理][Gemma4] T329.2.2 レビュー残課題（表スキップ試験・警告文・`holding()` 修正））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2325 [中][履歴回収][検証] 過去タスク `T525`（[整理][Gemma4] OPFS 不可訪問での Gemma 4 メモリ警告サイズ補正）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2326 [中][履歴回収][検証] 過去タスク `T530`（[試験][CPU] `geglu_erf` 両経路同時ずれの smoke 検出力確認）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2327 [中][履歴回収][検証] 過去タスク `T531`（[調査][その他] ssig33 氏フォークからの取り込み候補調査）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2328 [中][履歴回収][検証] 過去タスク `T532`（[追加][変換] yarn RoPE 残り設定鍵の読込対応）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2329 [中][履歴回収][検証] 過去タスク `T538`（[性能][その他] 遅い回線でのモデル取得バイトによる Pyodide 生存判定検証（不採用））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2330 [中][履歴回収][検証] 過去タスク `T554`（[性能][その他] 回答テキスト描画のバッチ化（8 トークン / 32 ms））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2331 [中][履歴回収][検証] 過去タスク `T557`（[描画][その他] モデル取得・変換中の Screen Wake Lock 保持）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2332 [中][履歴回収][検証] 過去タスク `T561`（[整理][CPU] CPU カーネルの top-k・nucleus 同点順を添字昇順へ安定化）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2333 [中][履歴回収][検証] 過去タスク `T564`（[運用][遠隔試験] `gpu-prompt.yml` への Dawn 単独実行入力 `engines=dawn` 追加）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2334 [中][履歴回収][検証] 過去タスク `T565`（[設計][Bonsai][WebGPU] 27B linear 層状態（144 MiB）の 128 MiB 束縛上限対応）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2335 [中][履歴回収][検証] 過去タスク `T609`（[追加][モデル] Fugaku-LLM 13B と weblab-10b（取り込み元の問題））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2336 [中][履歴回収][検証] 過去タスク `T620`（[性能][CPU] プロンプトの仕事の切り方: int6 の 1 行のバイト数と `quad`）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2337 [中][履歴回収][検証] 過去タスク `T621`（[整理][CPU] 仕事を位置の並びでなく `WORK` の記録の関数で組む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2338 [中][履歴回収][検証] 過去タスク `T622`（[試験][CPU] `footprint()` の枠を数十バイトで見る試験と、壊し方の道具の段）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2339 [中][履歴回収][検証] 過去タスク `T626`（[整理][WebGPU] GPU だけのモデルが開いている間の計画の型）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2340 [中][履歴回収][検証] 過去タスク `T635`（[バグ][解析分割] 「▁」をどこにも足さない tokenizer.json で、エンジンが最初の文にダミーの空白…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2341 [中][履歴回収][検証] 過去タスク `T638`（[調査][その他] リファクタリングの前のレビュー: 本線のコードを領域ごとに Fable max で）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2342 [中][履歴回収][検証] 過去タスク `T655`（[改善][モデル] モデルが自分で開く複数トークンの考えの印を追う（PLaMo 3 の考える形の上限））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2343 [中][履歴回収][検証] 過去タスク `T661`（[整理][CPU] `?threads=N` に N 本届かなかったときに言う）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2344 [中][履歴回収][検証] 過去タスク `T673`（[性能][Gemma4][CPU] プロンプトの CPU の道も、自分の鍵と値を持つ最後の層で止める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2345 [中][履歴回収][検証] 過去タスク `T674`（[試験][WebGPU] gpu-check の層ごとの線の土台を、1 つの標本でなく揺れを含む値に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2346 [中][履歴回収][検証] 過去タスク `T675`（[試験][Gemma4] 網の `calls` に、鍵と値を共有する層のある Gemma 4 を足す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2347 [中][履歴回収][検証] 過去タスク `T677`（[運用][遠隔試験] デプロイの Pages の段の「Fetching artifact metadata fai…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2348 [中][履歴回収][検証] 過去タスク `T678`（[試験][解析分割] Pyodide の Python の Unicode が 16.0.0 から動いたら毎晩で言う）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2349 [中][履歴回収][検証] 過去タスク `T692`（[バグ][その他] Pyodide の段の中の回線の失敗（import の TypeError）もフォールバックに入れる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2350 [中][履歴回収][検証] 過去タスク `T696`（[描画][モデル] 翻訳の用語集が長いときの控えめな警告）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2351 [中][履歴回収][検証] 過去タスク `T719`（[運用] `src/python/` の `pyright` 抑止ルール段階有効化と型注釈整備）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2352 [中][履歴回収][検証] 過去タスク `T75`（[描画] 最適化のスイッチを画面から切り替えられるようにする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2353 [中][履歴回収][検証] 過去タスク `T809`（[文書][整理] 全ドキュメントの今後の作業向け蒸留）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2354 [中][履歴回収][検証] 過去タスク `T81`（[追加] 足せるモデルを調べ直して、一覧に足す（調査と追加））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2355 [中][履歴回収][検証] 過去タスク `T815`（[UI][ModelPicker] モデル選択 UI の視認性復旧・コマンドパレット標準化・3周並列洗練）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2356 [中][履歴回収][検証] 過去タスク `T88`（[描画] 任意の Hugging Face のリポジトリを画面から開けるようにする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2357 [中][履歴回収][検証] 過去タスク `T887`（[中][WebGPU][マルチモーダル] `worker/vision.ts` の ViT エンコード WebGP…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2358 [中][履歴回収][検証] 過去タスク `T888`（[中][脱Pyodide][変換] ブラウザ内 GGUF / safetensors コンバータ（`convert…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2359 [中][履歴回収][検証] 過去タスク `T898`（[最優先][CI] 全 14 GitHub Actions ワークフローの完全グリーン化と CI 回帰修正）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2360 [中][履歴回収][検証] 過去タスク `T911`（[中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2361 [中][履歴回収][検証] 過去タスク `T913`（[中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `val…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2362 [中][履歴回収][検証] 過去タスク `T920`（[低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBuffer…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2363 [中][履歴回収][検証] 過去タスク `T93`（[性能] `SharedArrayBuffer` を使えるようにして、複数コアで計算する）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2364 [中][履歴回収][検証] 過去タスク `T96`（[運用] `?bench=1` が CI で失敗し続ける原因を調べる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2365 [中][履歴回収][検証] 過去タスク `T97`（[運用] Windows の Firefox の「Error in input stream」を調べる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2366 [中][履歴回収][検証] 過去タスク `T98`（[性能] int4 の重みで、読む量と取得を半分にする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 未着手
- [ ] T2367 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/ceilings.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2368 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/check.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2369 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/device.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2370 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/generate.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2371 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/generatecheck.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2372 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/halves.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2373 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/layer.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2374 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/layercheck.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2375 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/layerparts-types.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2376 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/layerparts.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2377 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/matvec.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2378 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/models.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2379 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/nan.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2380 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/prompt.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2381 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/ternary.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2382 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2383 [低][ベンチマーク][保守] `src/runtime/benchmark/madeup.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2384 [低][ベンチマーク][保守] `src/runtime/benchmark/memory.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2385 [高][ベンチマーク][保守] `src/runtime/benchmark/nextgen.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2386 [低][ベンチマーク][保守] `src/runtime/benchmark/reader.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2387 [高][ベンチマーク][保守] `src/runtime/benchmark/sections.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2388 [低][ベンチマーク][保守] `src/runtime/benchmark/storage.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2389 [低][ベンチマーク][保守] `src/runtime/benchmark/waiter.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 未着手
- [ ] T2390 [中][ベンチマーク][自動化] 全アーカイブ済み実測 JSON（`docs/notes/benchmarks/*.json`）のスキーマ検証を `pytest` / CI へ追加 — 未着手
- [ ] T2391 [中][ベンチマーク][比較] iPhone Safari（Apple GPU 4c）2026-12-03 vs 2026-12-10 以降の性能推移グラフ自動生成スクリプト整備 — 未着手
- [ ] T2392 [中][ベンチマーク][検証] ベンチマーク実行中の WebGPU バッファ未解放リーク検査（セクション前後 VRAM/メモリ差分確認） — 未着手
- [ ] T2393 [中][ベンチマーク][検証] CPU スレッド数別（1 / 2 / 4 / 8）スケーリング効率の自動計測と飽和点レポート出力 — 未着手
- [ ] T2394 [中][ベンチマーク][検証] プリフィル長別（32 / 128 / 512 / 2048 トークン）CPU vs WebGPU クロスオーバー点自動計測 — 未着手
- [ ] T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有用 Markdown 表ワンクリックコピー機能追加 — 未着手
- [ ] T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / int8 / int6 / Q6_K / Q4_K / ternary / binary）の 1.5B〜3B 帯速度・メモリ・品質 3 軸比較更新 — 未着手
- [ ] T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳（HTML / JS / Pyodide / WASM / Model / Shader compile）のウォーターフォール計測追加 — 未着手
- [ ] T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャンク結合速度・キャッシュヒット時起動速度の継続ベンチ項目追加 — 未着手
- [ ] T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像エンコード + LLM プリフィル + デコード）のエンドツーエンドレイテンシ計測追加 — 未着手
- [ ] T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め込み + ハイブリッド検索 + 生成）のエンドツーエンドレイテンシ計測追加 — 未着手
- [ ] T2401 [低][カタログ][検証] カタログモデル `tiny-lm`（SB Intuitions tiny-lm 29M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2402 [低][カタログ][検証] カタログモデル `firefox-en-ja`（Mozilla Firefox Translations English → Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2403 [低][カタログ][検証] カタログモデル `firefox-ja-en-android`（Mozilla Firefox Translations Japanese → English (Android)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2404 [低][カタログ][検証] カタログモデル `firefox-ja-en`（Mozilla Firefox Translations Japanese → English (desktop)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2405 [低][カタログ][検証] カタログモデル `llm-jp-3-150m`（llm-jp-3 150M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2406 [低][カタログ][検証] カタログモデル `stories260K`（Andrej Karpathy TinyStories 260K）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2407 [低][カタログ][検証] カタログモデル `stories3_5M`（Ellis Hoag TinyStories 3.5M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2408 [低][カタログ][検証] カタログモデル `stories15M`（Andrej Karpathy TinyStories 15M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2409 [低][カタログ][検証] カタログモデル `stories42M`（Andrej Karpathy TinyStories 42M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2410 [低][カタログ][検証] カタログモデル `tiny-lm-f16`（SB Intuitions tiny-lm 29M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2411 [低][カタログ][検証] カタログモデル `llm-jp-3-150m-f16`（llm-jp-3 150M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2412 [低][カタログ][検証] カタログモデル `stories15M-f32`（Andrej Karpathy TinyStories 15M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2413 [低][カタログ][検証] カタログモデル `stories42M-f32`（Andrej Karpathy TinyStories 42M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2414 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-xsmall`（rinna japanese-gpt2 xsmall）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2415 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-small`（rinna japanese-gpt2 small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2416 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-150m-instruct3`（llm-jp-3 150M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2417 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-small`（rinna japanese-gpt-neox small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2418 [低][カタログ][検証] カタログモデル `hf-lfm2.5-230m`（Liquid AI LFM2.5 230M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2419 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m-q4`（Shisa V2.1c LFM2 350M (4-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2420 [低][カタログ][検証] カタログモデル `hf-gemma-3-270m`（Google Gemma 3 270M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2421 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-medium`（rinna japanese-gpt2 medium）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2422 [低][カタログ][検証] カタログモデル `hf-lfm2.5-350m`（Liquid AI LFM2.5 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2423 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-japanese`（Liquid AI LFM2 350M ENJP-MT (English → Japanese)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2424 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-english`（Liquid AI LFM2 350M ENJP-MT (Japanese → English)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2425 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m`（Shisa V2.1c LFM2 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2426 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-1.7b`（Prism ML Ternary Bonsai 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2427 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m`（llm-jp-3 440M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2428 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m-instruct3`（llm-jp-3 440M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2429 [低][カタログ][検証] カタログモデル `hf-qwen2.5-0.5b-instruct`（Alibaba Qwen2.5 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2430 [低][カタログ][検証] カタログモデル `hf-bonsai-4b`（Prism ML Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2431 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b-q2`（PFN PLaMo 3 Translate 0.8B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2432 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b-thinking`（Alibaba Qwen3 0.6B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2433 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b`（Alibaba Qwen3 0.6B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2434 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b`（PFN PLaMo 3 Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2435 [低][カタログ][検証] カタログモデル `hf-lfm2-700m`（Liquid AI LFM2 700M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2436 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-thinking`（Alibaba Qwen3.5 0.8B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2437 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b`（Alibaba Qwen3.5 0.8B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2438 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2439 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2440 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b`（SB Intuitions sarashina2.2 0.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2441 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b-instruct`（SB Intuitions sarashina2.2 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2442 [低][カタログ][検証] カタログモデル `hf-cat-translate-0.8b`（CyberAgent CAT-Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2443 [低][カタログ][検証] カタログモデル `hf-plamo-3-610m-fin-instruct`（PFN PLaMo 3 610M Fin Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2444 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-980m-instruct3`（llm-jp-3 980M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2445 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-4b`（Prism ML Ternary Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2446 [低][カタログ][検証] カタログモデル `hf-gemma-3-1b`（Google Gemma 3 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2447 [低][カタログ][検証] カタログモデル `hf-bonsai-8b`（Prism ML Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2448 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-instruct`（Liquid AI LFM2.5 1.2B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2449 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-jp`（Liquid AI LFM2.5 1.2B JP）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2450 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-lfm2-1.2b`（Shisa V2.1 LFM2 1.2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2451 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-1b`（rinna japanese-gpt 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2452 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b-instruct`（SB Intuitions sarashina2.2 1B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2453 [低][カタログ][検証] カタログモデル `hf-cat-translate-1.4b`（CyberAgent CAT-Translate 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2454 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b`（SB Intuitions sarashina2.2 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2455 [低][カタログ][検証] カタログモデル `hf-sarashina2.1-1b`（SB Intuitions sarashina2.1 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2456 [低][カタログ][検証] カタログモデル `hf-gpt-neox-japanese-1.4b`（Stockmark gpt-neox-japanese 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2457 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b-instruct`（Sakana AI TinySwallow 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2458 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini`（RakutenAI 2.0 mini）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2459 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini-instruct`（RakutenAI 2.0 mini instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2460 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b`（Sakana AI TinySwallow 1.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2461 [低][カタログ][検証] カタログモデル `hf-qwen2.5-1.5b-instruct`（Alibaba Qwen2.5 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2462 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b-q2`（PFN PLaMo 3 Translate 2B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2463 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b`（LINE japanese-large-lm 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2464 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b-instruction-sft`（LINE japanese-large-lm 1.7B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2465 [低][カタログ][検証] カタログモデル `hf-eurollm-1.7b-instruct`（EuroLLM 1.7B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2466 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b-thinking`（Alibaba Qwen3 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2467 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b`（Alibaba Qwen3 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2468 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b-thinking`（Spark-X2.5 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2469 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b`（Spark-X2.5 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2470 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b-thinking`（Spark-X2.6 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2471 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b`（Spark-X2.6 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2472 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b-multilingual`（Lightblue DeepSeek-R1 Distill Qwen 1.5B Multilingual）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2473 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-1.8b-instruct3`（llm-jp-3 1.8B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2474 [低][カタログ][検証] カタログモデル `hf-llm-jp-3.1-1.8b-instruct4`（llm-jp-3.1 1.8B instruct4）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2475 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b-thinking`（Alibaba Qwen3.5 2B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2476 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b`（Alibaba Qwen3.5 2B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2477 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-8b`（Prism ML Ternary Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2478 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b`（PFN PLaMo 3 Translate 2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2479 [低][カタログ][検証] カタログモデル `hf-gemma-4-e2b`（Google Gemma 4 E2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2480 [低][カタログ][検証] カタログモデル `hf-plamo-3-nict-2b-base`（PFN PLaMo 3 NICT 2B base）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2481 [低][カタログ][検証] カタログモデル `hf-gemma-2-2b-jpn`（Google Gemma 2 2B JPN）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2482 [低][カタログ][検証] カタログモデル `hf-lfm2.5-2.6b`（Liquid AI LFM2.5 2.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2483 [低][カタログ][検証] カタログモデル `hf-qwen2.5-3b-instruct`（Alibaba Qwen2.5 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2484 [低][カタログ][検証] カタログモデル `hf-smollm3-3b-thinking`（Hugging Face SmolLM3 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2485 [低][カタログ][検証] カタログモデル `hf-smollm3-3b`（Hugging Face SmolLM3 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2486 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-llama3.2-3b`（Llama 3.2 Shisa V2.1 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2487 [低][カタログ][検証] カタログモデル `hf-ezo-llama-3.2-3b-instruct-dpoe`（AXCXEPT EZO Llama 3.2 3B Instruct dpoE）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2488 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b`（SB Intuitions sarashina2.2 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2489 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b-instruct`（SB Intuitions sarashina2.2 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2490 [低][カタログ][検証] カタログモデル `hf-cat-translate-3.3b`（CyberAgent CAT-Translate 3.3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2491 [低][カタログ][検証] カタログモデル `hf-bonsai-27b-thinking`（Prism ML Bonsai 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2492 [低][カタログ][検証] カタログモデル `hf-bonsai-27b`（Prism ML Bonsai 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2493 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b`（LINE japanese-large-lm 3.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2494 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b-instruction-sft`（LINE japanese-large-lm 3.6B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2495 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-3.6b-instruction-ppo`（rinna japanese-gpt-neox 3.6B instruction-ppo）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2496 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b-thinking`（IBM Granite 4.2 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2497 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b`（IBM Granite 4.2 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2498 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct3`（llm-jp-3 3.7B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2499 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-common`（AXCXEPT llm-jp-3 3.7B instruct EZO Common）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2500 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-humanities`（AXCXEPT llm-jp-3 3.7B instruct EZO Humanities）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2501 [低][カタログ][検証] カタログモデル `hf-phi-4-mini-instruct`（Microsoft Phi-4 mini Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2502 [低][カタログ][検証] カタログモデル `hf-gemma-3-4b`（Google Gemma 3 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2503 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking`（Alibaba Qwen3 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2504 [低][カタログ][検証] カタログモデル `hf-qwen3-4b`（Alibaba Qwen3 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2505 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-instruct-2507`（Alibaba Qwen3 4B Instruct 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2506 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking-2507`（Alibaba Qwen3 4B Thinking 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2507 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-thinking`（Spark-X2.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2508 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b`（Spark-X2.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2509 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b-thinking`（Spark-X2.6 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2510 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b`（Spark-X2.6 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2511 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-japanese`（Atemoya Spark-X2.5 4B Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2512 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b-thinking`（Alibaba Qwen3.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2513 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b`（Alibaba Qwen3.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2514 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b-thinking`（TokenRhythm NeoHorse-1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2515 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b`（TokenRhythm NeoHorse-1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2516 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b-thinking`（Shanghai AI Lab Agents-A1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2517 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b`（Shanghai AI Lab Agents-A1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2518 [低][カタログ][検証] カタログモデル `hf-gemma-4-e4b`（Google Gemma 4 E4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2519 [低][カタログ][検証] カタログモデル `hf-llm-jp-4.1-8b-thinking`（llm-jp-4.1 8B thinking）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2520 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-8b`（PFN PLaMo 3 Translate 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2521 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b-thinking`（Prism ML Ternary Bonsai 2 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2522 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b`（Prism ML Ternary Bonsai 2 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2523 [低][カタログ][検証] カタログモデル `hf-youri-7b-chat`（rinna youri 7B chat）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 未着手
- [ ] T2524 [低][カタログ][検証] カタログモデル `hf-elyza-japanese-llama-2-7b-instruct` / `hf-elyza-japanese-llama-2-7b-fast-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2525 [低][カタログ][検証] カタログモデル `hf-calm2-7b-chat` / `hf-underdog-saluki-27b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2526 [低][カタログ][検証] カタログモデル `hf-underdog-saluki-27b` / `hf-evollm-jp-a-v1-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2527 [低][カタログ][検証] カタログモデル `hf-evollm-jp-v1-7b` / `hf-arrowpro-7b-kujira` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2528 [低][カタログ][検証] カタログモデル `hf-vecteus-v1` / `hf-umievo-gleipnir-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2529 [低][カタログ][検証] カタログモデル `hf-japanese-stablelm-instruct-gamma-7b` / `hf-japanese-stablelm-base-gamma-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2530 [低][カタログ][検証] カタログモデル `hf-sarashina2-7b` / `hf-llm-jp-3-7.2b-instruct3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2531 [低][カタログ][検証] カタログモデル `hf-oumuamua-7b-instruct-v2` / `hf-swallow-ms-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2532 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b-chat` / `hf-rakutenai-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2533 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b` / `hf-cat-translate-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2534 [低][カタログ][検証] カタログモデル `hf-tanuki-8b-dpo-v1.0` / `hf-qwen2.5-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2535 [低][カタログ][検証] カタログモデル `hf-elyza-shortcut-1.0-qwen-7b` / `hf-deepseek-r1-qwen-7b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2536 [低][カタログ][検証] カタログモデル `hf-abeja-qwen2.5-7b-japanese` / `hf-llama-3-youko-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2537 [低][カタログ][検証] カタログモデル `hf-llama-3-youko-8b` / `hf-arrowcanaria-llama-8b-rl` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2538 [低][カタログ][検証] カタログモデル `hf-llama-3-karamaru-v1` / `hf-llama-3.1-swallow-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2539 [低][カタログ][検証] カタログモデル `hf-llama-3-elyza-jp-8b` / `hf-plamo-3-nict-8b-base` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2540 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-qwen3-8b` / `hf-qwen3-ezo-8b-beta-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2541 [低][カタログ][検証] カタログモデル `hf-qwen3-ezo-8b-beta` / `hf-qwen3-8b-rp-v0.1` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2542 [低][カタログ][検証] カタログモデル `hf-cat-thinking-8b` / `hf-qwen3-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2543 [低][カタログ][検証] カタログモデル `hf-qwen3-8b` / `hf-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2544 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b` / `hf-qwen3-swallow-8b-sft-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2545 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-sft` / `hf-qwen3-swallow-8b-cpt-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2546 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-cpt` / `hf-medical-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2547 [低][カタログ][検証] カタログモデル `hf-medical-qwen3-swallow-8b` / `hf-qwen3.5-27b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2548 [低][カタログ][検証] カタログモデル `hf-lumi-v2-llm-jp-4-8b` / `hf-llm-jp-4-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2549 [低][カタログ][検証] カタログモデル `hf-llm-jp-4-8b-thinking` / `hf-granite-4.2-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2550 [低][カタログ][検証] カタログモデル `hf-granite-4.2-8b` / `hf-qwen3.5-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2551 [低][カタログ][検証] カタログモデル `hf-qwen3.5-9b` / `hf-neohorse-1-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2552 [低][カタログ][検証] カタログモデル `hf-neohorse-1-9b` / `hf-llm-jp-3.1-13b-instruct4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2553 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-unphi4-14b` / `hf-deepseek-r1-qwen-14b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2554 [低][カタログ][検証] カタログモデル `hf-abeja-qwen3-14b-agentic-thinking` / `hf-abeja-qwen3-14b-agentic` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2555 [低][カタログ][検証] カタログモデル `hf-qwen3-14b-thinking` / `hf-qwen3-14b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2556 [低][カタログ][検証] カタログモデル `hf-gemma-3-27b-q2` / `hf-qwen3.5-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2557 [低][カタログ][検証] カタログモデル `hf-qwen3-30b-a3b-q2` / `hf-qwen4-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2558 [低][カタログ][検証] カタログモデル `hf-gemma-3-12b` / `hf-qwen3-32b-q2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2559 [低][カタログ][検証] カタログモデル `hf-mistral-nemo-japanese-instruct-2408` / `hf-shisa-v2-mistral-nemo-12b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2560 [低][カタログ][検証] カタログモデル `hf-pythia-14m` / `hf-pythia-70m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2561 [低][カタログ][検証] カタログモデル `hf-distilgpt2` / `hf-gpt2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2562 [低][カタログ][検証] カタログモデル `hf-smollm2-135m-instruct` / `hf-smollm2-135m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2563 [低][カタログ][検証] カタログモデル `hf-pythia-160m` / `hf-bonsai-1.7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2564 [低][カタログ][検証] カタログモデル `hf-gpt2-medium` / `hf-smollm2-360m-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2565 [低][カタログ][検証] カタログモデル `hf-smollm2-360m` / `hf-pythia-410m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2566 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-0.5b-instruct` / `hf-gpt2-large` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2567 [低][カタログ][検証] カタログモデル `hf-bitnet-b1.58-2b-4t` / `hf-pythia-1b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2568 [低][カタログ][検証] カタログモデル `hf-tinyllama-1.1b-chat` / `hf-minicpm5-1b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2569 [低][カタログ][検証] カタログモデル `hf-minicpm5-1b` / `hf-llama-3.2-1b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2570 [低][カタログ][検証] カタログモデル `hf-pythia-1.4b` / `hf-qwen2.5-coder-1.5b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2571 [低][カタログ][検証] カタログモデル `hf-gpt2-xl` / `hf-smollm2-1.7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2572 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b` / `hf-minicpm5-2b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2573 [低][カタログ][検証] カタログモデル `hf-minicpm5-2b` / `hf-pythia-2.8b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2574 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-3b-instruct` / `hf-llama-3.2-3b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2575 [低][カタログ][検証] カタログモデル `hf-hermes-3-llama-3.2-3b` / `hf-phi-3-mini-4k-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2576 [低][カタログ][検証] カタログモデル `hf-pythia-6.9b` / `hf-mistral-7b-instruct-v0.2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2577 [低][カタログ][検証] カタログモデル `hf-zephyr-7b-beta` / `hf-mistral-7b-instruct-v0.3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2578 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-7b-instruct` / `hf-deepseek-r1-qwen-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2579 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-llama-8b` / `hf-llama-3.1-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2580 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-0528-qwen3-8b` / `hf-gpt-oss-20b-q4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 未着手
- [ ] T2581 [高][カタログ][Python] 237 モデル全件の `family` / `architecture` / `params_b` / `context_length` 構造化フィールド完備とスキーマ必須化 — 未着手
- [ ] T2582 [高][カタログ][Python] カタログ内重複モデル・非推奨旧リビジョン・リンク切れエントリの棚卸しとアーカイブ整理ルール策定 — 未着手
- [ ] T2583 [中][カタログ][UI] モデルピッカーでのタスク別タグ（日本語特化・コード・推論/Thinking・Vision・音声・翻訳・超軽量）フィルタ精度検証 — 未着手
- [ ] T2584 [中][カタログ][Python] カタログ生成物 `catalog/generated/index.json` と `recipes.json` の差分ドリフト検知テスト強化 — 未着手
- [ ] T2585 [中][カタログ][検証] 各モデルエントリの `bytes` 値と実ダウンロード合計サイズ（8 MiB 分割パーツ合計）の誤差 ±5% 以内自動チェック — 未着手
- [ ] T2586 [中][カタログ][検証] 日本語モデル（`japanese: true`）全件の日本語プロンプト応答スモークおよび既定テンプレート妥当性点検 — 未着手
- [ ] T2587 [中][カタログ][検証] Vision 対応モデル全件の `mmproj` URL・解像度プリセット・トークン予算設定の整合チェック — 未着手
- [ ] T2588 [中][カタログ][検証] Reasoning / Thinking モデル全件の思考タグ定義と既定 `max_tokens`（思考切れ防止）妥当性チェック — 未着手
- [ ] T2589 [中][カタログ][検証] 超小型モデル（< 500 MB）群の iPhone SE / モバイル回線即時体験向けおすすめセット選定と順序最適化 — 未着手
- [ ] T2590 [中][カタログ][検証] 大型モデル（7B〜27B）群の必要 VRAM/RAM・WASM64 必須フラグ・警告メッセージ表示整合チェック — 未着手
- [ ] T2591 [中][カタログ][自動化] HF リポジトリ更新（新量子化版・Gated 化・削除）を週次検知し修正案 JSON を出力する Python レポート整備 — 未着手
- [ ] T2592 [低][カタログ][UI] モデル詳細カード（`ModelDetails.tsx`）でのライセンス全文リンク・パラメータ数・量子化ビット幅・対応機能バッジ表示整理 — 未着手
- [ ] T2593 [低][カタログ][Python] カスタムモデル URL 登録（ユーザー任意 HF / GGUF 追加）のバリデーション・ローカル保存・削除フロー検証 — 未着手
- [ ] T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード時）の取得速度・応答品質・モバイル安全性の定期見直し基準策定 — 未着手
- [ ] T2595 [低][カタログ][性能] `catalog/generated/index.json` のキー短縮・不要フィールド分離による転送サイズ 30% 削減検討 — 未着手
- [ ] T2596 [低][カタログ][検証] モデル別既定 `prompt` / `placeholder` の日英ローカライズ整合性と自然さ点検 — 未着手
- [ ] T2597 [低][カタログ][検証] Speculative Decoding 推奨ドラフトペア定義の語彙一致・トークナイザ互換自動検証 — 未着手
- [ ] T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apache-2.0 / MIT / Gemma / Llama Community 等）のバッジ分類正確性監査 — 未着手
- [ ] T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレート・自動検証チェックリスト（変換・PPL・ライセンス・サイズ）整備 — 未着手
- [ ] T2600 [低][カタログ][ドキュメント] `docs/notes/adding/models-list.md` を最新の `catalog/schema.json` と Python 検証ツール手順へ同期 — 未着手
- [ ] T2601 [低][ツール][スクリプト] `scripts/build_benchmark_tables.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2602 [中][ツール][スクリプト] `scripts/build_catalog_split.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2603 [中][ツール][スクリプト] `scripts/build_catalog_split.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2604 [低][ツール][スクリプト] `scripts/build_models_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2605 [低][ツール][スクリプト] `scripts/build_ui_static.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2606 [低][ツール][スクリプト] `scripts/build_wgsl.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2607 [低][ツール][スクリプト] `scripts/build_wgsl.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2608 [低][ツール][スクリプト] `scripts/calc_imatrix.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2609 [低][ツール][スクリプト] `scripts/check_hf_links.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2610 [中][ツール][スクリプト] `scripts/check_hf_links.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2611 [低][ツール][スクリプト] `scripts/ci/check_workflows.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2612 [低][ツール][スクリプト] `scripts/convert_hf.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2613 [低][ツール][スクリプト] `scripts/coverage_report.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2614 [低][ツール][スクリプト] `scripts/export_catalog.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2615 [低][ツール][スクリプト] `scripts/fetch_translations.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2616 [中][ツール][スクリプト] `scripts/gen_changelog.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2617 [高][ツール][スクリプト] `scripts/gen_schema.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2618 [低][ツール][スクリプト] `scripts/python_archive.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2619 [低][ツール][スクリプト] `scripts/python_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2620 [低][ツール][スクリプト] `scripts/quantize.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2621 [低][ツール][スクリプト] `scripts/serve_dist.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2622 [中][ツール][スクリプト] `scripts/summarize_benchmarks.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2623 [低][ツール][スクリプト] `scripts/update_catalog_entry.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2624 [高][ツール][スクリプト] `scripts/validate_wgsl.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2625 [低][ツール][スクリプト] `scripts/verify_catalog.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2626 [中][ツール][スクリプト] `scripts/verify_catalog.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 未着手
- [ ] T2627 [中][CI][ワークフロー] `.github/workflows/bench.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2628 [高][CI][ワークフロー] `.github/workflows/browsers.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2629 [低][CI][ワークフロー] `.github/workflows/catalog-links.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2630 [低][CI][ワークフロー] `.github/workflows/coi.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2631 [高][CI][ワークフロー] `.github/workflows/deploy.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2632 [低][CI][ワークフロー] `.github/workflows/draft.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2633 [低][CI][ワークフロー] `.github/workflows/fetch.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2634 [中][CI][ワークフロー] `.github/workflows/gguf.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2635 [高][CI][ワークフロー] `.github/workflows/gpu-prompt.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2636 [中][CI][ワークフロー] `.github/workflows/models.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2637 [中][CI][ワークフロー] `.github/workflows/preview.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2638 [低][CI][ワークフロー] `.github/workflows/quant-quality.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2639 [低][CI][ワークフロー] `.github/workflows/slow.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2640 [高][CI][ワークフロー] `.github/workflows/tests.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2641 [低][CI][ワークフロー] `.github/workflows/threads.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 未着手
- [ ] T2642 [高][CI][テスト] `tests/unit` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2643 [高][CI][テスト] `tests/contracts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2644 [高][CI][テスト] `tests/runtime` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2645 [高][CI][テスト] `tests/lib` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2646 [高][CI][テスト] `tests/bench` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2647 [高][CI][テスト] `tests/reference` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2648 [高][CI][テスト] `tests/gpu` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2649 [高][CI][テスト] `tests/kernels` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2650 [高][CI][テスト] `tests/browser` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2651 [高][CI][テスト] `tests/checks` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2652 [高][CI][テスト] `tests/worker` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2653 [高][CI][テスト] `tests/eval` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2654 [高][CI][テスト] `tests/make` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2655 [高][CI][テスト] `tests/page` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2656 [高][CI][テスト] `tests/gpu-check` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2657 [高][CI][テスト] `tests/fakes` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2658 [高][CI][テスト] `tests/unchanged` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2659 [高][CI][テスト] `tests/scripts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2660 [高][CI][テスト] `tests/suite` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2661 [高][CI][テスト] `tests/gpu-part` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2662 [高][CI][テスト] `tests/gpu-worker-parts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2663 [高][CI][テスト] `tests/page-parts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2664 [高][CI][テスト] `tests/smoke` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2665 [高][CI][テスト] `tests/gpu-default` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2666 [高][CI][テスト] `tests/kernels-browser` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2667 [高][CI][テスト] `tests/worker-sink` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2668 [高][CI][テスト] `tests/e2e` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2669 [高][CI][テスト] `tests/reference_standin` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 未着手
- [ ] T2670 [高][CI][整理] `tests/.tmp/serving check 試験 *` 等の残存一時ディレクトリを `.gitignore` とクリーンアップスクリプトで確実に除外・清掃 — 未着手
- [ ] T2671 [高][CI][品質] CI 全ワークフローの失敗ログを 1 コマンドで収集・分類する診断ヘルパの Python 整備 — 未着手
- [ ] T2672 [高][CI][テスト] Node.js 26+ ネイティブ TypeScript 実行と `tsc -b` の挙動差（ESM import 拡張子・型消去）検証強化 — 未着手
- [ ] T2673 [中][CI][性能] `deploy.yml` の `pip install` 依存パッケージキャッシュ（`actions/cache` for pip）導入によるセットアップ時間短縮 — 未着手
- [ ] T2674 [中][CI][性能] `deploy.yml` の `npm ci` キャッシュ（`setup-node cache: npm`）ヒット率確認と高速化 — 未着手
- [ ] T2675 [中][CI][性能] `tests.yml` の `pytest` 並列実行（`pytest-xdist` またはテスト分割）による実行時間短縮評価 — 未着手
- [ ] T2676 [中][CI][安定性] GitHub Actions の `concurrency` グループ設計見直し（同一 PR/ブランチの古い実行キャンセル・`main` デプロイは非キャンセル保護） — 未着手
- [ ] T2677 [中][CI][品質] 全テストスクリプトの終了コード・`set -euo pipefail` 遵守チェックを `workflows-check` へ追加 — 未着手
- [ ] T2678 [中][CI][品質] テストフィクスチャのハードコードポート番号衝突防止（OS エフェメラルポート `0` 割当統一） — 未着手
- [ ] T2679 [中][CI][テスト] Playwright ブラウザテストでの `console.error` / `pageerror` ゼロアサーション全ファイル徹底 — 未着手
- [ ] T2680 [中][CI][テスト] Playwright ブラウザテストでの未解決ネットワーク 404 / 500 レスポンスゼロアサーション全ファイル徹底 — 未着手
- [ ] T2681 [中][CI][テスト] `tests/eval/` 配下の評価テスト（生成品質・パープレキシティ・タスク正答率）のベースライン記録と回帰しきい値設定 — 未着手
- [ ] T2682 [中][CI][テスト] `tests/reference/` の PyTorch なしドライ検証（`reference_dry`）実行時間（現在 67s）の並列化による 20s 以内短縮 — 未着手
- [ ] T2683 [中][CI][テスト] カバレッジレポート（`scripts/coverage_report.py`）のモジュール別差分を GitHub Actions Step Summary に表出力 — 未着手
- [ ] T2684 [中][CI][セキュリティ] GitHub Actions 内のサードパーティ Action 参照監査と `GITHUB_TOKEN` 最小権限維持チェック — 未着手
- [ ] T2685 [低][CI][ツール] `Makefile` ターゲット一覧と依存関係グラフの健全性検証（`make -n` ドライランテスト） — 未着手
- [ ] T2686 [低][CI][テスト] ロケール依存（`LC_ALL=C` vs `ja_JP.UTF-8`）・タイムゾーン依存（`UTC` vs `Asia/Tokyo`）テストの網羅確認 — 未着手
- [ ] T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-8 BOM 混入禁止・実行権限ビット検査の軽量リント追加 — 未着手
- [ ] T2688 [低][CI][テスト] `tests/make/` 配下のビルド・生成物テストのキャッシュ汚染耐性確認 — 未着手
- [ ] T2689 [低][CI][テスト] 夜間スケジュール実行（`cron`）の時刻分散と GitHub Actions 混雑回避再点検 — 未着手
- [ ] T2690 [低][CI][テスト] CI アーティファクト保持期間（7日/30日）の最適化によるストレージ使用量抑制 — 未着手
- [ ] T2691 [低][CI][テスト] テスト内の一時ファイル生成がすべて `os.tmpdir()` / `tmp_path` を使いリポジトリ内を汚さないことの自動検査 — 未着手
- [ ] T2692 [低][CI][テスト] `tests/contracts/` のテスト命名・タグ規約統一と実行時間上位ファイルの最適化 — 未着手
- [ ] T2693 [低][CI][テスト] `tests/runtime/` 59 本のテストのカバレッジ重複整理と不足パス補完 — 未着手
- [ ] T2694 [低][CI][テスト] `tests/browser/` 27 本のテストに対する Chromium / Firefox / WebKit 3 エンジン対応マトリクス表整備 — 未着手
- [ ] T2695 [低][CI][テスト] GitHub Pages デプロイ後のライブサイト外形監視（主要 3 ページ `/`, `/benchmark/`, `/decide/` + 主要アセット HTTP 200）自動化 — 未着手
- [ ] T2696 [低][CI][ドキュメント] CI ワークフロー一覧・トリガー条件・失敗時対応プレイブックを `docs/notes/` に整理 — 未着手
- [ ] T2697 [低][CI][テスト] `tests/unit/test_python_ts_boundary.py` のファイル数集計と除外ルール妥当性の定期監査 — 未着手
- [ ] T2698 [低][CI][テスト] `scripts/gen_changelog.py` の大規模タスク数（1500〜3000 件）処理性能と出力可読性検証 — 未着手
- [ ] T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルスチェック自動サマリ生成スクリプト整備 — 未着手
- [ ] T2700 [低][CI][テスト] テストカバレッジと実行時間のバランス指標（テスト効率スコア）計測導入 — 未着手
- [ ] T2701 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 初回訪問〜モデルロード〜日本語チャット完走 E2E — 未着手
- [ ] T2702 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): WebGPU（Arm Mali）推論と CPU 8スレッド推論の出力一致検証 — 未着手
- [ ] T2703 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 2B 2重配置 vs 3B+ GPU 単独配置（6.5 GiB 閾値）の実測検証 — 未着手
- [ ] T2704 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): Gboard 日本語フリック入力・IME 確定時の誤送信ゼロ検証 — 未着手
- [ ] T2705 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): ソフトキーボード展開・収納時の `visualViewport` とチャット領域視認性検証 — 未着手
- [ ] T2706 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 統合 `+` 添付シートからの写真・音声・ドキュメント添付動作検証 — 未着手
- [ ] T2707 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): カメラ写真（12MP+）添付時のダウンサンプリングと VRAM/RAM ピーク検証 — 未着手
- [ ] T2708 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): バックグラウンドタブ 5 分放置後の復帰・WebGPU デバイス復旧検証 — 未着手
- [ ] T2709 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 画面回転（縦↔横）および分割画面（Split Screen）表示レイアウト検証 — 未着手
- [ ] T2710 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 長文生成（1000 トークン連続）時のサーマルスロットリング挙動検証 — 未着手
- [ ] T2711 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): OPFS 大容量モデル保存・削除・クォータ表示・修復機能検証 — 未着手
- [ ] T2712 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 複数タブ同時オープン時の Web Locks 排他・BroadcastChannel 同期検証 — 未着手
- [ ] T2713 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): オフライン（機内モード）時のキャッシュ済みモデル起動・推論完走検証 — 未着手
- [ ] T2714 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): Firefox Translations 英日・日英オフライン翻訳の実機速度・品質検証 — 未着手
- [ ] T2715 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): Whisper/Moonshine マイク録音→文字起こし→チャット送信フロー検証 — 未着手
- [ ] T2716 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): `/benchmark/?run=quick` および `?run=standard` の完走と JSON アーカイブ — 未着手
- [ ] T2717 [中][実機][iOS] iPhone SE Safari (375×667pt): 初回訪問時のヘッダー <= 88px・フッター <= 110px・チャット >= 60% 実機計測 — 未着手
- [ ] T2718 [中][実機][iOS] iPhone SE Safari (375×667pt): 日本語ソフトウェアキーボード展開時のステータスバー重なりゼロ実機確認 — 未着手
- [ ] T2719 [中][実機][iOS] iPhone SE Safari (375×667pt): Popover API / `#attach-sheet` 開閉・外側タップ閉鎖・フォーカス復帰実機確認 — 未着手
- [ ] T2720 [中][実機][iOS] iPhone SE Safari (375×667pt): iOS Safari 下部アドレスバー伸縮と `100dvh` / `safe-area-inset-bottom` 追従確認 — 未着手
- [ ] T2721 [中][実機][iOS] iPhone SE Safari (375×667pt): Apple GPU WebGPU（`subgroups: none`）と 4 スレッド CPU ハイブリッド推論確認 — 未着手
- [ ] T2722 [中][実機][iOS] iPhone SE Safari (375×667pt): iOS Safari `MediaRecorder`（`audio/mp4`）録音と音声添付プレビュー動作確認 — 未着手
- [ ] T2723 [中][実機][iOS] iPhone SE Safari (375×667pt): iPhone 写真ライブラリ（HEIC / Live Photo）選択時の画像デコード動作確認 — 未着手
- [ ] T2724 [中][実機][iOS] iPhone SE Safari (375×667pt): 低電力モード有効時の推論速度・フレームレート・メモリ安定性確認 — 未着手
- [ ] T2725 [中][実機][iOS] iPhone SE Safari (375×667pt): 設定シート・履歴ドロワー・モデルピッカー展開時の背面スクロールロック確認 — 未着手
- [ ] T2726 [中][実機][iOS] iPhone SE Safari (375×667pt): iOS Safari プライベートブラウジング時の OPFS/Web Locks フォールバック確認 — 未着手
- [ ] T2727 [中][実機][iOS] iPhone SE Safari (375×667pt): 長文コードブロック・KaTeX 数式・Markdown テーブルの横溢れゼロ実機確認 — 未着手
- [ ] T2728 [中][実機][iOS] iPhone SE Safari (375×667pt): ブランチ切替・再生成・コピー操作の 36px 以上タップ領域操作性確認 — 未着手
- [ ] T2729 [中][実機][iOS] iPhone SE Safari (375×667pt): `/benchmark/?run=quick` 実測と既存 2026-12-10 計測との差分比較記録 — 未着手
- [ ] T2730 [中][実機][iOS] iPhone SE Safari (375×667pt): メモリ上限手前での大型モデル選択時警告と安全な拒否動作実機確認 — 未着手
- [ ] T2731 [中][実機][Windows] Windows NVIDIA Chrome / Edge: 7B〜27B 級大型モデル（Qwen3.5 / Saluki 27B / Gemma 4）の WebGPU 完走検証 — 未着手
- [ ] T2732 [中][実機][Windows] Windows NVIDIA Chrome / Edge: Direct3D 12 f32→f16 0方向丸め精度と CPU 参照値誤差上限検証 — 未着手
- [ ] T2733 [中][実機][Windows] Windows NVIDIA Chrome / Edge: `timestamp-query` 65.5 µs 粒度プロファイルと層別ボトルネック記録 — 未着手
- [ ] T2734 [中][実機][Windows] Windows NVIDIA Chrome / Edge: Edge での 64-bit WASM・OPFS 独立保存・COOP/COEP 動作回帰検証 — 未着手
- [ ] T2735 [中][実機][Windows] Windows NVIDIA Chrome / Edge: マルチモニタ・DPI スケーリング（125%/150%/200%）時の UI レイアウト検証 — 未着手
- [ ] T2736 [中][実機][Windows] Windows NVIDIA Chrome / Edge: キーボードショートカット全操作・高コントラストモード視認性検証 — 未着手
- [ ] T2737 [中][実機][Windows] Windows NVIDIA Chrome / Edge: 大容量 GGUF（10 GiB+）ローカルフォルダ読込・変換・推論完走検証 — 未着手
- [ ] T2738 [中][実機][Windows] Windows NVIDIA Chrome / Edge: GPU ドライバ TDR 回避・長時間生成（4K コンテキスト）安定性検証 — 未着手
- [ ] T2739 [中][実機][Windows] Windows NVIDIA Chrome / Edge: RAG 大量ソースコード添付（50+ ファイル）時のハイブリッド検索速度検証 — 未着手
- [ ] T2740 [中][実機][Windows] Windows NVIDIA Chrome / Edge: OpenAI 互換クライアント接続・ローカル MCP サーバ連携 E2E 検証 — 未着手
- [ ] T2741 [中][実機][Firefox] Desktop Firefox (Linux / Windows): 64-bit WASM（memory64）+ `SharedArrayBuffer` + `Atomics.wait` 並列推論検証 — 未着手
- [ ] T2742 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Firefox WebGPU（wgpu/naga バックエンド）での全シェーダコンパイル通過検証 — 未着手
- [ ] T2743 [中][実機][Firefox] Desktop Firefox (Linux / Windows): OPFS `createSyncAccessHandle` 排他制御とワーカー終了時クローズ整合検証 — 未着手
- [ ] T2744 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Web Speech API 非対応環境でのオフライン ASR 代替導線動作確認 — 未着手
- [ ] T2745 [中][実機][Firefox] Desktop Firefox (Linux / Windows): PDF / 音声 / 画像添付・履歴エクスポート・チェックポイント転送 E2E 検証 — 未着手
- [ ] T2746 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Firefox 厳格トラッキング防止（ETP）有効時の CDN / HF 取得動作確認 — 未着手
- [ ] T2747 [中][実機][Firefox] Desktop Firefox (Linux / Windows): 日本語 IME（Mozc / MS-IME）変換確定時 Enter 誤送信防止確認 — 未着手
- [ ] T2748 [中][実機][Firefox] Desktop Firefox (Linux / Windows): ダーク/ライトテーマ・`forced-colors`・ズーム 200% 表示崩れゼロ確認 — 未着手
- [ ] T2749 [中][実機][Firefox] Desktop Firefox (Linux / Windows): マルチタブ排他ロックとタブ強制閉鎖時のロック解放確認 — 未着手
- [ ] T2750 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Firefox Translations 内蔵モデルとの速度・品質ベンチ比較記録 — 未着手
- [ ] T2751 [中][実機][macOS] macOS Safari / Apple Silicon: 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM + WebGPU 完走検証 — 未着手
- [ ] T2752 [中][実機][macOS] macOS Safari / Apple Silicon: Metal バックエンド WebGPU での f16 / パイプライン共有コールドスタート短縮計測 — 未着手
- [ ] T2753 [中][実機][macOS] macOS Safari / Apple Silicon: Safari `MemoryPressureHandler`（`T506`）上限手前の安全警告しきい値検証 — 未着手
- [ ] T2754 [中][実機][macOS] macOS Safari / Apple Silicon: VoiceOver スクリーンリーダーでのチャット操作・ライブリージョン読み上げ確認 — 未着手
- [ ] T2755 [中][実機][macOS] macOS Safari / Apple Silicon: macOS Safari での OPFS 永続性・7 日間 ITP 対策リカバリ確認 — 未着手
- [ ] T2756 [中][実機][macOS] macOS Safari / Apple Silicon: トラックパッド横スワイプによる意図しない履歴戻り誤発火防止確認 — 未着手
- [ ] T2757 [中][実機][macOS] macOS Safari / Apple Silicon: Retina ディスプレイでの SVG / KaTeX / コードハイライト描画品質確認 — 未着手
- [ ] T2758 [中][実機][macOS] macOS Safari / Apple Silicon: ローカルディレクトリ読込非対応時の代替ファイル選択導線確認 — 未着手
- [ ] T2759 [中][実機][macOS] macOS Safari / Apple Silicon: 埋め込み `<pyodide-llm>` コンポーネントの Safari Shadow DOM 隔離確認 — 未着手
- [ ] T2760 [中][実機][macOS] macOS Safari / Apple Silicon: `/decide/` 判定ページの Apple Silicon 推奨モデル精度確認 — 未着手
- [ ] T2761 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): `deviceMemory=4` 検知による int6 自動選択と GPU 単独配置遷移確認 — 未着手
- [ ] T2762 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 1B〜2B モデルの CPU Relaxed SIMD 並列推論とメモリピーク <= 2.5 GiB 確認 — 未着手
- [ ] T2763 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 3B+ モデル選択時のメモリ警告・安全なフォールバック動作検証 — 未着手
- [ ] T2764 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): タッチ画面＋物理キーボード併用時の `keyboard-open` 誤発動防止確認 — 未着手
- [ ] T2765 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 狭い eMMC ストレージ環境での OPFS クォータ警告とキャッシュ掃除確認 — 未着手
- [ ] T2766 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): オフライン学習・翻訳ユースケースでの 30 分連続利用安定性確認 — 未着手
- [ ] T2767 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 低帯域 Wi-Fi 環境での 8 MiB 分割レジュームダウンロード動作確認 — 未着手
- [ ] T2768 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): `/benchmark/?run=quick` 実測 JSON 採取と `docs/notes/benchmarks/` 記録 — 未着手
- [ ] T2769 [高][互換][ブラウザ] クロスブラウザ互換テスト: Popover API (`popover="auto"` / `:popover-open` / `beforetoggle` / `toggle`) — 未着手
- [ ] T2770 [高][互換][ブラウザ] クロスブラウザ互換テスト: CSS `100dvh`・`svh`・`lvh` と `visualViewport` 同期 — 未着手
- [ ] T2771 [高][互換][ブラウザ] クロスブラウザ互換テスト: CSS `env(safe-area-inset-*)` と `viewport-fit=cover` — 未着手
- [ ] T2772 [高][互換][ブラウザ] クロスブラウザ互換テスト: `focus({ preventScroll: true })` によるスクロール跳ね抑制 — 未着手
- [ ] T2773 [高][互換][ブラウザ] クロスブラウザ互換テスト: `MutationObserver` マイクロタスク負荷と無限ループ防止 — 未着手
- [ ] T2774 [高][互換][ブラウザ] クロスブラウザ互換テスト: OPFS `navigator.storage.getDirectory()` と `createSyncAccessHandle()` — 未着手
- [ ] T2775 [高][互換][ブラウザ] クロスブラウザ互換テスト: Web Locks API `navigator.locks.request()` 排他とタイムアウト — 未着手
- [ ] T2776 [高][互換][ブラウザ] クロスブラウザ互換テスト: `BroadcastChannel` マルチタブ状態同期とメッセージ順序 — 未着手
- [ ] T2777 [高][互換][ブラウザ] クロスブラウザ互換テスト: `SharedArrayBuffer` と `Atomics.wait` / `Atomics.notify` — 未着手
- [ ] T2778 [高][互換][ブラウザ] クロスブラウザ互換テスト: WASM64 (`memory64`) バイナリロードと 4 GiB 境界アクセス — 未着手
- [ ] T2779 [高][互換][ブラウザ] クロスブラウザ互換テスト: WASM Relaxed SIMD 機能検出と標準 SIMD フォールバック — 未着手
- [ ] T2780 [高][互換][ブラウザ] クロスブラウザ互換テスト: WebGPU `shader-f16` / `subgroups` / `packed_4x8_integer_dot_product` 検出 — 未着手
- [ ] T2781 [高][互換][ブラウザ] クロスブラウザ互換テスト: WebGPU `createComputePipelineAsync` 並列コンパイルとエラー捕捉 — 未着手
- [ ] T2782 [高][互換][ブラウザ] クロスブラウザ互換テスト: WebGPU `device.lost` リカバリと CPU 自動フォールバック — 未着手
- [ ] T2783 [高][互換][ブラウザ] クロスブラウザ互換テスト: `MediaRecorder` 音声録音 MIME 交渉と `AudioContext.decodeAudioData` — 未着手
- [ ] T2784 [高][互換][ブラウザ] クロスブラウザ互換テスト: `createImageBitmap` による高解像度画像リサイズと EXIF 回転保持 — 未着手
- [ ] T2785 [高][互換][ブラウザ] クロスブラウザ互換テスト: クリップボード `navigator.clipboard.writeText` / 画像 `paste` イベント — 未着手
- [ ] T2786 [高][互換][ブラウザ] クロスブラウザ互換テスト: File System Access API (`showOpenFilePicker` / `showDirectoryPicker`) フォールバック — 未着手
- [ ] T2787 [高][互換][ブラウザ] クロスブラウザ互換テスト: `Intl.Segmenter` 日本語文・単語境界分割の互換フォールバック — 未着手
- [ ] T2788 [高][互換][ブラウザ] クロスブラウザ互換テスト: ES Module Web Worker (`new Worker(url, { type: 'module' })`) 起動とエラー捕捉 — 未着手
- [ ] T2789 [高][互換][ブラウザ] クロスブラウザ互換テスト: `AbortController` / `AbortSignal.timeout()` のネットワーク・推論中断 — 未着手
- [ ] T2790 [高][互換][ブラウザ] クロスブラウザ互換テスト: CSS `:has()` / `@layer` / コンテナクエリ（`@container`）互換確認 — 未着手
- [ ] T2791 [高][互換][ブラウザ] クロスブラウザ互換テスト: Shadow DOM 埋め込み時の CSS 変数継承とフォント適用 — 未着手
- [ ] T2792 [高][互換][ブラウザ] クロスブラウザ互換テスト: `performance.now()` 精度（COI 有効/無効時の丸め粒度差）耐性 — 未着手
- [ ] T2793 [高][互換][ブラウザ] クロスブラウザ互換テスト: `TextDecoder('utf-8', { stream: true })` マルチバイト分割復号 — 未着手
- [ ] T2794 [高][互換][ブラウザ] クロスブラウザ互換テスト: IndexedDB バージョンアップグレード・トランザクション中断耐性 — 未着手
- [ ] T2795 [高][互換][ブラウザ] クロスブラウザ互換テスト: `navigator.storage.estimate()` / `persist()` の非対応ブラウザフォールバック — 未着手
- [ ] T2796 [高][互換][ブラウザ] クロスブラウザ互換テスト: URL `searchParams` の日本語・長大クエリエンコード/デコード往復 — 未着手
- [ ] T2797 [高][互換][ブラウザ] クロスブラウザ互換テスト: `ResizeObserver` ループ警告（ResizeObserver loop completed）抑止確認 — 未着手
- [ ] T2798 [高][互換][ブラウザ] クロスブラウザ互換テスト: タッチイベントとポインタイベント（`pointerdown` / `click`）の二重発火防止 — 未着手
- [ ] T2799 [高][互換][ブラウザ] クロスブラウザ互換テスト: `prefers-color-scheme`・`prefers-reduced-motion`・`forced-colors` メディアクエリ — 未着手
- [ ] T2800 [高][互換][ブラウザ] クロスブラウザ互換テスト: `pagehide` / `visibilitychange` でのリソース解放と状態永続化 — 未着手
- [ ] T2801 [最優先][セキュリティ] 厳格な Content-Security-Policy（CSP: `script-src`, `worker-src`, `connect-src`, `object-src 'none'`）下での全機能動作検証と違反レポートゼロ確認 — 未着手
- [ ] T2802 [高][セキュリティ] Markdown + KaTeX + Shiki + DOMPurify 描画経路への OWASP XSS ペイロード 50 パターン自動回帰テスト追加 — 未着手
- [ ] T2803 [高][セキュリティ] Python サンドボックス（`tools.py`）での危険モジュール（`os`, `subprocess`, `socket`, `ctypes`, `importlib`）遮断・エスケープ試行テスト拡充 — 未着手
- [ ] T2804 [高][セキュリティ] 外部 URL / HF リポジトリ入力に対する SSRF 的挙動・`file://` / `javascript:` / `data:` スキーム拒否バリデーション強化 — 未着手
- [ ] T2805 [高][セキュリティ] 完全ローカル推論保証（モデル・会話履歴・添付資料が推論中に一切外部送信されないことのネットワーク監視 E2E テスト） — 未着手
- [ ] T2806 [高][セキュリティ] HF アクセストークン・OpenAI API キー・MCP 認証情報の `localStorage` / `sessionStorage` / URL / 診断ログ非漏洩監査 — 未着手
- [ ] T2807 [高][セキュリティ] 埋め込み `<pyodide-llm>` / `embed-bridge.ts` の `postMessage` スキーマ検証・オリジン許可リスト・レート制限テスト — 未着手
- [ ] T2808 [中][セキュリティ] RAG 添付ドキュメント内のプロンプトインジェクション文字列をシステム指示から分離するデリミタ・エスケープ設計検証 — 未着手
- [ ] T2809 [中][セキュリティ] ZIP / TAR / 破損画像 / 破損 PDF（Zip Bomb / Decompression Bomb）添付時の展開サイズ上限ガード検証 — 未着手
- [ ] T2810 [中][セキュリティ] Jinja2 チャットテンプレートサンドボックスでの属性アクセス（`__class__`, `__subclasses__`, `__globals__`）遮断テスト — 未着手
- [ ] T2811 [中][セキュリティ] ローカル保存済み履歴 JSON インポート時のプロトタイプ汚染・巨大ネスト JSON によるスタックオーバーフロー防御 — 未着手
- [ ] T2812 [中][セキュリティ] OPFS / IndexedDB データ完全消去（「全データリセット」）後に残存キャッシュ・履歴・設定がゼロであることの検証 — 未着手
- [ ] T2813 [中][セキュリティ] サブオリジン・iframe `sandbox` 属性下での安全なエラー表示と権限不足フォールバック検証 — 未着手
- [ ] T2814 [中][セキュリティ] 診断レポート（`support_report.py`）のユーザー名・ホスト名・ファイルパス・プロンプト本文自動マスキング網羅テスト — 未着手
- [ ] T2815 [中][セキュリティ] 依存 CDN（Pyodide / HF）障害や改ざんリスクに対するチェックサム・SRI 検証可能範囲の調査と設計記録 — 未着手
- [ ] T2816 [中][RAG] RAG ハイブリッド検索での英語・日本語・ソースコード混在文書スコア正規化（min-max vs z-score vs RRF）比較テスト — 未着手
- [ ] T2817 [中][RAG] RAG チャンクサイズ（256/512/1024 トークン）とオーバーラップ比率の回答品質・速度トレードオフ評価 — 未着手
- [ ] T2818 [中][RAG] RAG 引用番号（`[1]`, `[2]`）と実チャンク配列の 1 対 1 整合・存在しない番号参照時の安全表示テスト — 未着手
- [ ] T2819 [中][RAG] Markdown 表・見出し階層（H1〜H3）をメタデータとして各チャンクに引き継ぐコンテキスト強化テスト — 未着手
- [ ] T2820 [中][RAG] 同一ファイル名で内容が異なる複数ドキュメント添付時の内部 ID 衝突防止テスト — 未着手
- [ ] T2821 [中][RAG] 空白・バイナリ・暗号化 PDF 添付時の明確なエラー表示とインデックス非汚染テスト — 未着手
- [ ] T2822 [中][RAG] RAG 有効状態でのブランチ切替・再生成時の検索結果スナップショット再現性テスト — 未着手
- [ ] T2823 [低][RAG] RAG インデックスのインクリメンタル追加・個別ファイル削除時の再構築コスト最小化 — 未着手
- [ ] T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決・キーワード抽出）の小型モデル向け軽量実装評価 — 未着手
- [ ] T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未満）時のフォールバックプロンプト（資料外であることを明示）検証 — 未着手
- [ ] T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チャンク先頭へ自動付与する表形式チャンカーテスト — 未着手
- [ ] T2827 [低][RAG] JSON / YAML 設定ファイル添付時のパス階層（`a.b.c`）保持チャンキングテスト — 未着手
- [ ] T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボリック索引ブースト評価 — 未着手
- [ ] T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）時の自動再インデックスと通知テスト — 未着手
- [ ] T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操作・一括削除・サイズ合計表示の a11y 検証 — 未着手
- [ ] T2831 [中][構造化出力] JSON Schema `enum` / `const` / `integer` / `number`（負数・指数表記）制約の厳密準拠テスト — 未着手
- [ ] T2832 [中][構造化出力] JSON Schema `minItems` / `maxItems` / `uniqueItems` 配列制約の検証テスト拡充 — 未着手
- [ ] T2833 [中][構造化出力] JSON Schema `required` / `additionalProperties: false` による余分キー抑止テスト — 未着手
- [ ] T2834 [中][構造化出力] JSON Schema 文字列内エスケープ（`"`, `\`, `\n`, `\uXXXX`, 日本語 UTF-8）の文法受理テスト — 未着手
- [ ] T2835 [中][構造化出力] GBNF 文法エラー時の行番号・列番号付き分かりやすい構文エラー表示テスト — 未着手
- [ ] T2836 [中][構造化出力] 文法制約有効時の Speculative Decoding 整合（ドラフトトークンの文法検証・棄却）テスト — 未着手
- [ ] T2837 [中][構造化出力] Thinking モデル（`<think>...</think>`）＋ JSON Schema 制約併用時の思考部分自由生成→回答部分厳格制約テスト — 未着手
- [ ] T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰り返し JSON 生成時のコンパイル時間ゼロ化検証 — 未着手
- [ ] T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）での再帰制限・スタック安全ガードテスト — 未着手
- [ ] T2840 [低][構造化出力] TypeScript 型定義またはサンプル JSON からの簡易 JSON Schema 自動推定ヘルパ検討 — 未着手
- [ ] T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・JSON/CSV ワンクリックダウンロード UI 検討 — 未着手
- [ ] T2842 [低][構造化出力] 正規表現 `pattern` 制約の文字クラス（Unicode プロパティ・日本語範囲）対応境界テスト — 未着手
- [ ] T2843 [低][構造化出力] JSON Schema `date` / `date-time` / `email` / `uri` フォーマットプリセットの文法テスト — 未着手
- [ ] T2844 [低][構造化出力] ストリーミング中の部分 JSON ライブバリデーションと完了時 100% 適合バッジ表示 — 未着手
- [ ] T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL / NDJSON）文法モードのテスト追加 — 未着手
- [ ] T2846 [中][ツール] 並列ツール呼び出し（1 ターンで複数 `tool_calls` 出力）のパース・順次実行・結果マージテスト — 未着手
- [ ] T2847 [中][ツール] ツール実行タイムアウト時のモデルへの構造化タイムアウト結果返却と会話継続テスト — 未着手
- [ ] T2848 [中][ツール] ツール実行結果が巨大（100 KB 超）な場合のトークン予算内自動トランケート＋省略注記テスト — 未着手
- [ ] T2849 [中][ツール] ツールスキーマの省略可能パラメータ（default 値・null 許容）補完テスト — 未着手
- [ ] T2850 [中][MCP] MCP SSE / Streamable HTTP トランスポート再接続・ハートビート・セッション終了クリーンアップテスト — 未着手
- [ ] T2851 [中][MCP] MCP サーバから取得したツール定義の名称衝突（内蔵ツールと同名）解決ルールテスト — 未着手
- [ ] T2852 [中][MCP] MCP ツール実行前のユーザー承認ダイアログ（引数プレビュー・拒否時フィードバック）UI テスト — 未着手
- [ ] T2853 [中][コード実行] Python サンドボックスの `matplotlib` 非対話バックエンド（Agg）PNG 生成とメモリ解放テスト — 未着手
- [ ] T2854 [中][コード実行] Python サンドボックスの `stdout` / `stderr` 出力バイト上限（例: 64 KB）打ち切りテスト — 未着手
- [ ] T2855 [中][コード実行] Python サンドボックスの実行時間計測・キャンセルボタン即時停止テスト — 未着手
- [ ] T2856 [低][ツール] 内蔵計算ツール（高精度 `Decimal` / 数式評価）のゼロ除算・巨大指数（`10**10**10`）防御テスト — 未着手
- [ ] T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイムゾーン反映とテスト用固定時刻注入対応 — 未着手
- [ ] T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（接続中/切断/エラー）の設定パネル表示整備 — 未着手
- [ ] T2859 [低][コード実行] サンドボックス内で添付 CSV / JSON ファイルを読み取り専用マウントしてデータ分析できる連携検証 — 未着手
- [ ] T2860 [低][コード実行] サンドボックスリセット（「Python 状態を初期化」）ボタンと変数クリア確認テスト — 未着手
- [ ] T2861 [中][マルチモーダル] 複数画像（2〜4 枚）同時添付時のプロンプトトークン配置順とモデル別比較応答テスト — 未着手
- [ ] T2862 [中][マルチモーダル] 極端なアスペクト比画像（パノラマ 10:1 / 縦長スクリーンショット 1:10）の安全なタイル分割・リサイズ検証 — 未着手
- [ ] T2863 [中][マルチモーダル] モノクロ・グレースケール・CMYK・16-bit PNG 画像の RGB 3 チャネル正規化変換テスト — 未着手
- [ ] T2864 [中][マルチモーダル] 音声ファイル（WAV 8kHz/44.1kHz/48kHz・ステレオ/モノラル・MP3・OGG・M4A）の 16kHz モノラル変換精度テスト — 未着手
- [ ] T2865 [中][マルチモーダル] ASR 言語自動検出（日英切替）と手動言語指定オーバーライドの結合テスト — 未着手
- [ ] T2866 [中][マルチモーダル] ASR タイムスタンプ付き文字起こし結果のクリック位置からの音声頭出し再生 UI 検討 — 未着手
- [ ] T2867 [中][マルチモーダル] 動画添付時の音声トラック（ASR）＋キーフレーム（Vision）複合抽出パイプラインのメモリ上限検証 — 未着手
- [ ] T2868 [中][マルチモーダル] Vision 非対応モデルへ切替時に添付済み画像がある場合の明確な警告・退避 UX テスト — 未着手
- [ ] T2869 [中][翻訳] 翻訳モデルの句読点正規化（全角/半角・引用符・括弧対応）と数値・単位保持テスト — 未着手
- [ ] T2870 [中][翻訳] 翻訳履歴の軽量ローカル保存と直近翻訳ペアのワンタップ再呼出検討 — 未着手
- [ ] T2871 [中][翻訳] 長文翻訳時の段落単位並列/逐次ストリーミングと途中キャンセル即応テスト — 未着手
- [ ] T2872 [中][翻訳] 日英翻訳モデル `ja-en-3.0` vs `ja-en-3.1` の品質・速度比較ベンチと既定選択基準記録 — 未着手
- [ ] T2873 [中][UX] 会話履歴のエクスポート形式（Markdown / JSON / Plain Text）それぞれの整形品質と文字コード（UTF-8）テスト — 未着手
- [ ] T2874 [中][UX] メッセージ単位の「編集して再送信」「ここから分岐」「コピー」「削除」操作の状態整合テスト — 未着手
- [ ] T2875 [中][UX] システムプロンプトプリセットのカスタム保存・編集・削除とローカル永続化テスト — 未着手
- [ ] T2876 [中][UX] コンテキスト使用率（`#context-meter`）80% / 95% / 100% 到達時の段階的視覚警告と自動圧縮案内テスト — 未着手
- [ ] T2877 [中][UX] 初回モデルダウンロード失敗時の「再試行」「ミラー切替」「別モデル選択」ワンタップ復旧 UI テスト — 未着手
- [ ] T2878 [中][UX] 生成速度表示（tok/s）の極短応答（1〜3 トークン）時におけるゼロ除算・異常値表示防止テスト — 未着手
- [ ] T2879 [中][UX] チャット入力欄ドラフト（未送信テキスト）の誤リロード時一時保持と送信後クリア検討 — 未着手
- [ ] T2880 [中][UX] 設定変更（量子化・バックエンド優先・スレッド数）反映タイミングの明示（即時反映 vs 再ロード必要） — 未着手
- [ ] T2881 [低][マルチモーダル] 画像添付時の推定トークン消費量事前表示（`#context-meter` 反映） — 未着手
- [ ] T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（無音・マイクミュート検知） — 未着手
- [ ] T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィラー除去ポストプロセスオプション評価 — 未着手
- [ ] T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出されたキーフレーム一覧確認）UI 検討 — 未着手
- [ ] T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段落ハイライト表示検討 — 未着手
- [ ] T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャット出力内の英文を部分選択して翻訳）検討 — 未着手
- [ ] T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対応バッジのモデルピッカー明示 — 未着手
- [ ] T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ要約・ローカル軽量処理）の品質調整 — 未着手
- [ ] T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小文字・全角/半角ゆらぎ吸収 — 未着手
- [ ] T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間・tok/s・トークン数並列サマリ表示 — 未着手
- [ ] T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブロック・引用・ミュート文字の WCAG AA 余裕確保） — 未着手
- [ ] T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォーカスリング視認性点検 — 未着手
- [ ] T2893 [低][UX] チャット空状態からの「サンプル質問 1 タップ実行」の日英コンテンツ拡充 — 未着手
- [ ] T2894 [低][UX] エラーバナーからの「診断情報をコピーして Issue 作成」導線整備 — 未着手
- [ ] T2895 [低][UX] キーボードフォーカス移動順序（`tabindex` 監査）の全画面通しチェック — 未着手
- [ ] T2896 [低][UX] URL ハッシュ/クエリによる設定共有リンク（`?model=...&locale=ja`）の安全バリデーションと往復テスト — 未着手
- [ ] T2897 [低][UX] モバイル PWA 風ホーム画面追加時（`display: standalone`）のセーフエリア・戻る操作互換確認 — 未着手
- [ ] T2898 [低][UX] 長文チャット（100 ターン超）時の DOM ノード数増加によるスクロール性能劣化計測と仮想化/折りたたみ検討 — 未着手
- [ ] T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデル名メタ行の狭小幅折り返し最適化 — 未着手
- [ ] T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一（150ms〜200ms ease-out）と reduced-motion 遵守 — 未着手
- [ ] T2901 [低][ドキュメント][鮮度] `docs/notes/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2902 [低][ドキュメント][鮮度] `docs/notes/adding/architecture.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2903 [低][ドキュメント][鮮度] `docs/notes/adding/dtype.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2904 [低][ドキュメント][鮮度] `docs/notes/adding/failures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2905 [低][ドキュメント][鮮度] `docs/notes/adding/family.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2906 [低][ドキュメント][鮮度] `docs/notes/adding/file-format.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2907 [低][ドキュメント][鮮度] `docs/notes/adding/gguf-sources-tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2908 [低][ドキュメント][鮮度] `docs/notes/adding/kernel.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2909 [低][ドキュメント][鮮度] `docs/notes/adding/layer-kind.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2910 [低][ドキュメント][鮮度] `docs/notes/adding/messages-plan-keys.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2911 [低][ドキュメント][鮮度] `docs/notes/adding/models-list.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2912 [低][ドキュメント][鮮度] `docs/notes/adding/runtime-python-page-parts.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2913 [低][ドキュメント][鮮度] `docs/notes/adding/sampling.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2914 [低][ドキュメント][鮮度] `docs/notes/adding/shaders.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2915 [低][ドキュメント][鮮度] `docs/notes/adding/test-fixtures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2916 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2917 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2918 [低][ドキュメント][鮮度] `docs/notes/benchmarks/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2919 [低][ドキュメント][鮮度] `docs/notes/ci-optimization-t918.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2920 [低][ドキュメント][鮮度] `docs/notes/dev-setup.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2921 [低][ドキュメント][鮮度] `docs/notes/learned/cpu-kernels.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2922 [低][ドキュメント][鮮度] `docs/notes/learned/hf-and-conversion.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2923 [低][ドキュメント][鮮度] `docs/notes/learned/models.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2924 [低][ドキュメント][鮮度] `docs/notes/learned/tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2925 [低][ドキュメント][鮮度] `docs/notes/learned/webgpu.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2926 [低][ドキュメント][鮮度] `docs/notes/owner-devices.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2927 [低][ドキュメント][鮮度] `docs/notes/python-ts-boundary.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
- [ ] T2928 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/choose.ts / choosing.ts / picker-state.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2929 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/parameters.ts / presets.ts / fields.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2930 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/branches.ts / history.ts / compare.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2931 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/rag-panel.ts / asr-panel.ts / code-interpreter.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2932 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/diagnostics.ts / opfs-repair.ts / recovery.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2933 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/checkpoint-transfer.ts / local-loader.ts / folder.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2934 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/multitab-locks.ts / multitab-sync.ts / offline.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2935 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/decide.tsx / decide-runtime.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2936 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/embed-bridge.ts / embed-element.ts / openai-client.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2937 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/models/picker-meta.ts / licenses.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2938 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/forward/engine.ts / gpuside.ts / alone.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2939 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/gpu/device.ts / block.ts / weights.ts / vision.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2940 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/worker/runtime.ts / weights.ts / convert.ts / pool.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2941 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/kept/opfs.ts / contracts/` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2942 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/benchmark/sections.ts / nextgen.ts / gpu/` の責務配置と不要 TS ロジックの Python 移行可否精査 — 未着手
- [ ] T2943 [中][保守][整理] テスト資産リファクタリング: `モデル変換・GGUF テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2944 [中][保守][整理] テスト資産リファクタリング: `量子化・スーパーブロックテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2945 [中][保守][整理] テスト資産リファクタリング: `トークナイザ・テンプレートテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2946 [中][保守][整理] テスト資産リファクタリング: `サンプラ・文法制約テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2947 [中][保守][整理] テスト資産リファクタリング: `RAG・ハイブリッド検索テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2948 [中][保守][整理] テスト資産リファクタリング: `ツール呼び出し・MCP・サンドボックステスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2949 [中][保守][整理] テスト資産リファクタリング: `マルチモーダル（Vision/Audio/ASR/TTS/Video）テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2950 [中][保守][整理] テスト資産リファクタリング: `翻訳（Marian）テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2951 [中][保守][整理] テスト資産リファクタリング: `WebGPU・WGSL・Dawn テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2952 [中][保守][整理] テスト資産リファクタリング: `WASM SIMD・Relaxed・WASM64 テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2953 [中][保守][整理] テスト資産リファクタリング: `Worker・OPFS・マルチタブテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2954 [中][保守][整理] テスト資産リファクタリング: `UI・モバイル・a11y・i18n ブラウザテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2955 [中][保守][整理] テスト資産リファクタリング: `ベンチマーク・`/decide/` テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2956 [中][保守][整理] テスト資産リファクタリング: `埋め込み・CLI・ライセンス・ドキュメントテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 未着手
- [ ] T2957 [中][保守][指標] 品質ダッシュボード指標自動算出: Python 単体テストカバレッジ推移（モジュール別・全体） — 未着手
- [ ] T2958 [中][保守][指標] 品質ダッシュボード指標自動算出: TS `as T` キャスト数・`!` 非 null 数・`SILENT` 例外数推移 — 未着手
- [ ] T2959 [中][保守][指標] 品質ダッシュボード指標自動算出: Vite 本番バンドルサイズ（`main.js` / `i18n.js` / `core.js` / `gpu.js` / `index.html`）推移 — 未着手
- [ ] T2960 [中][保守][指標] 品質ダッシュボード指標自動算出: WASM 21 バイナリ総サイズおよび個別サイズ予算消化率 — 未着手
- [ ] T2961 [中][保守][指標] 品質ダッシュボード指標自動算出: Python 5 分割 ZIP アーカイブサイズ推移 — 未着手
- [ ] T2962 [中][保守][指標] 品質ダッシュボード指標自動算出: WGSL 355+ 生成シェーダ・21+ `.wgsl` モジュールの `naga` 通過率（100% 維持） — 未着手
- [ ] T2963 [中][保守][指標] 品質ダッシュボード指標自動算出: カタログ 237+ モデルのリンク生存率・メタデータ完備率 — 未着手
- [ ] T2964 [中][保守][指標] 品質ダッシュボード指標自動算出: 全 16 GitHub Actions ワークフロー成功率・平均所要時間推移 — 未着手
- [ ] T2965 [中][保守][指標] 品質ダッシュボード指標自動算出: ターゲット 6 実機環境（Android / iPhone / Windows / Linux / macOS / Chromebook）の tok/s・コールドスタート推移 — 未着手
- [ ] T2966 [中][保守][指標] 品質ダッシュボード指標自動算出: 変更集中ホットスポット TOP 20 ファイルのチャーン抑制効果 — 未着手
- [ ] T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 18 モデル族の対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision / Speculative / Branch）一覧表 — 未着手
- [ ] T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化形式選択ガイド（f16 / int8 / int6 / Q6_K / Q4_K / IQ / ternary / binary / MXFP4） — 未着手
- [ ] T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイル最適化設計ガイド（iPhone SE 375px・Android 8GB・サーマル・OPFS クォータ） — 未着手
- [ ] T2970 [低][ドキュメント][整備] ドキュメント充実化: WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異） — 未着手
- [ ] T2971 [低][ドキュメント][整備] ドキュメント充実化: WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表 — 未着手
- [ ] T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集 — 未着手
- [ ] T2973 [低][ドキュメント][整備] ドキュメント充実化: オフライン翻訳・音声入出力・ASR 活用ガイド — 未着手
- [ ] T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限） — 未着手
- [ ] T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト戦略ガイド（light / full / browser / gpu-prompt / quant-quality の使い分け） — 未着手
- [ ] T2976 [低][ドキュメント][整備] ドキュメント充実化: コントリビューション・タスク台帳運用クイックリファレンス — 未着手
- [ ] T2977 [中][WebGPU][性能] WebGPU パイプラインコンパイル結果のセッション内キャッシュ再利用と再モデル選択時ウォームスタート検証 — 未着手
- [ ] T2978 [中][Python][ビルド] Pyodide 配布ホイール・純 Python 依存パッケージのインポート整合と Python 3.14 互換性継続検証 — 未着手
- [ ] T2979 [中][メモリ][長文] 32K〜64K 長文コンテキスト投入時の KV キャッシュ（FP16 vs Q8_0）ピークメモリ比較と上限ガードテスト — 未着手
- [ ] T2980 [中][a11y][E2E] マウス不使用・キーボード操作のみ（Tab / Enter / Escape / 矢印）でのモデル選択→添付→送信→停止→履歴切替フル E2E 検証 — 未着手
- [ ] T2981 [中][UI][モバイル] タブレット・折りたたみ端末（768px / 600px 中間幅・分割画面）での 2 ペイン／1 ペイン切替ブレークポイント最適化 — 未着手
- [ ] T2982 [中][音声][精度] 44.1 kHz / 48 kHz 録音デバイスの 16 kHz リサンプリングにおける位相・長尺ドリフト検証テスト — 未着手
- [ ] T2983 [中][変換][GGUF] 非標準トークナイザ埋め込み GGUF（BPE マージ欠損・カスタム語彙）の安全なフォールバックと警告テスト — 未着手
- [ ] T2984 [中][ストレージ][並行] OPFS 同時書き込み・読み込み競合（モデル保存中に別タブから一覧参照）のストレステスト追加 — 未着手
- [ ] T2985 [中][ビルド][再現性] Vite 8 本番ビルドの連続 2 回実行におけるチャンクハッシュ完全一致（決定論的ビルド）検証 — 未着手
- [ ] T2986 [低][Python][将来] Python 3.14+ での並列実行・型システム拡張（PEP 649 遅延評価アノテーション等）への互換性事前評価 — 未着手
- [ ] T2987 [高][終盤][統合] T1501〜T2990 完了後の全バンドル予算（`main.js <= 45 kB gzip`・WASM 予算・Python ZIP 予算）一斉達成検証 — 未着手
- [ ] T2988 [高][終盤][統合] 全 Python モジュール（140+）の `pyright` strict・`ruff`・カバレッジ目標・循環インポートゼロ一斉達成検証 — 未着手
- [ ] T2989 [高][終盤][統合] 全 TypeScript モジュール（280+）の `tsc -b`・`0 any`・低キャスト/低 `!`・最小 `SILENT` 例外一斉達成検証 — 未着手
- [ ] T2990 [高][終盤][統合] 全 WGSL シェーダ・全 21 WASM カーネルの `naga`・Dawn・Node WASM64・Python 参照数値一致一斉達成検証 — 未着手
- [ ] T2991 [高][終盤][統合] 全 237+ カタログモデルのスキーマ・リンク・ライセンス・端末収容判定一斉グリーン確認 — 未着手
- [ ] T2992 [高][終盤][統合] 全マルチモーダル（Vision / Audio / ASR / TTS / Video）・RAG・翻訳・構造化出力・MCP・コード実行の総合 E2E 通し確認 — 未着手
- [ ] T2993 [高][終盤][統合] 全セキュリティ・プライバシー（CSP / XSS / サンドボックス / オフライン非送信 / トークン非永続）総合監査 — 未着手
- [ ] T2994 [高][終盤][実機] Android Xiaomi 13T Pro・iPhone SE Safari・Windows NVIDIA・Firefox・Edge・macOS Safari・ARM Chromebook 全実機最終通過確認 — 未着手
- [ ] T2995 [高][終盤][CI] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench`, `preview` 等）完全グリーン認定 — 未着手
- [ ] T2996 [終盤][マイルストーン] T2500→T3000 期の全アーカイブタスク（`docs/tasks/`）と `CHANGELOG.md`・`TASKS.md` 台帳完全整合チェック — 未着手
- [ ] T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在までの技術的負債解消レポート・性能改善総括の作成 — 未着手
- [ ] T2998 [終盤][マイルストーン] ライブサイト（`https://takano32.github.io/pyodide-llm/`）の本番配信・Lighthouse・Web Vitals・COI 最終実測認定 — 未着手
- [ ] T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）に向けた次世代 WebGPU 拡張・新モデルアーキテクチャ・Python 正本化候補の整理 — 未着手
- [ ] T3000 [終盤][マイルストーン][総合監査] T3000 マイルストーン最終総合認定（全履歴分析・全モジュール網羅・全 CI グリーン・全実機 UX・完全ローカル安全性の統合完了宣言） — 未着手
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

### T1378 [低][トークナイザ][Python] 語彙デコード時の制御文字（`\x00` 等）サニタイズとログ出力安全性確認 — 状態: **未着手**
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

### T1501 [低][Python][変換] `src/python/convert/__init__.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/__init__.py`（1行・履歴4コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1502 [中][Python][変換] `src/python/convert/awq_gptq.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/awq_gptq.py`（213行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1503 [低][Python][変換] `src/python/convert/beginning.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/beginning.py`（154行・履歴4コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1504 [低][Python][変換] `src/python/convert/checkpoint.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/checkpoint.py`（105行・履歴13コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1505 [中][Python][変換] `src/python/convert/conduct.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/conduct.py`（352行・履歴28コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1506 [低][Python][変換] `src/python/convert/conduct_sources.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/conduct_sources.py`（146行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1507 [低][Python][変換] `src/python/convert/config.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/config.py`（137行・履歴13コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1508 [中][Python][変換] `src/python/convert/conversion.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/conversion.py`（149行・履歴26コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1509 [中][Python][変換] `src/python/convert/families/__init__.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/__init__.py`（79行・履歴25コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1510 [低][Python][変換] `src/python/convert/families/bitnet.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/bitnet.py`（53行・履歴3コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1511 [低][Python][変換] `src/python/convert/families/deepseek_mla.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/deepseek_mla.py`（181行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1512 [低][Python][変換] `src/python/convert/families/ergo.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/ergo.py`（64行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1513 [低][Python][変換] `src/python/convert/families/family.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/family.py`（153行・履歴14コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1514 [低][Python][変換] `src/python/convert/families/gemma2.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/gemma2.py`（126行・履歴3コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1515 [低][Python][変換] `src/python/convert/families/gemma3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/gemma3.py`（191行・履歴9コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1516 [中][Python][変換] `src/python/convert/families/gemma4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/gemma4.py`（441行・履歴16コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1517 [低][Python][変換] `src/python/convert/families/gpt2.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/gpt2.py`（149行・履歴6コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1518 [低][Python][変換] `src/python/convert/families/lfm2.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/lfm2.py`（120行・履歴5コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1519 [低][Python][変換] `src/python/convert/families/lfm3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/lfm3.py`（120行・履歴3コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1520 [中][Python][変換] `src/python/convert/families/llama.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/llama.py`（246行・履歴9コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1521 [中][Python][変換] `src/python/convert/families/llama4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/llama4.py`（453行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1522 [低][Python][変換] `src/python/convert/families/local.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/local.py`（73行・履歴3コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1523 [中][Python][変換] `src/python/convert/families/moe.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/moe.py`（242行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1524 [低][Python][変換] `src/python/convert/families/phi3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/phi3.py`（97行・履歴3コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1525 [低][Python][変換] `src/python/convert/families/plamo3.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/plamo3.py`（131行・履歴2コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1526 [低][Python][変換] `src/python/convert/families/qwen1.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/qwen1.py`（80行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1527 [低][Python][変換] `src/python/convert/families/qwen35.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/qwen35.py`（193行・履歴7コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1528 [低][Python][変換] `src/python/convert/families/qwen4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/qwen4.py`（59行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1529 [低][Python][変換] `src/python/convert/families/rwkv7.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/rwkv7.py`（182行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1530 [低][Python][変換] `src/python/convert/families/spark.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/spark.py`（117行・履歴7コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1531 [低][Python][変換] `src/python/convert/families/stablelm.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/stablelm.py`（78行・履歴2コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1532 [中][Python][変換] `src/python/convert/families/whisper.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/families/whisper.py`（215行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1533 [低][Python][変換] `src/python/convert/fp8.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/fp8.py`（164行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1534 [高][Python][変換] `src/python/convert/gguf.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/gguf.py`（523行・履歴27コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1535 [低][Python][変換] `src/python/convert/gguf_tokenizer.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/gguf_tokenizer.py`（107行・履歴2コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1536 [中][Python][変換] `src/python/convert/grids.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/grids.py`（239行・履歴6コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1537 [低][Python][変換] `src/python/convert/grids_iq1s.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/grids_iq1s.py`（151行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1538 [低][Python][変換] `src/python/convert/hf_mirror.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/hf_mirror.py`（73行・履歴2コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1539 [中][Python][変換] `src/python/convert/imatrix.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/imatrix.py`（431行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1540 [中][Python][変換] `src/python/convert/lora.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/lora.py`（211行・履歴2コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1541 [低][Python][変換] `src/python/convert/mlx.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/mlx.py`（188行・履歴6コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1542 [低][Python][変換] `src/python/convert/mxfp4.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/mxfp4.py`（95行・履歴2コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1543 [中][Python][変換] `src/python/convert/plan.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/plan.py`（282行・履歴20コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1544 [中][Python][変換] `src/python/convert/readers.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/readers.py`（347行・履歴17コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1545 [中][Python][変換] `src/python/convert/sources.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/sources.py`（209行・履歴8コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1546 [中][Python][変換] `src/python/convert/stream.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/stream.py`（473行・履歴22コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1547 [中][Python][変換] `src/python/convert/superblocks.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/superblocks.py`（476行・履歴10コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1548 [中][Python][変換] `src/python/convert/template.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/template.py`（241行・履歴9コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1549 [中][Python][変換] `src/python/convert/tokenizer.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/tokenizer.py`（426行・履歴22コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1550 [低][Python][変換] `src/python/convert/tokenizer_sp.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/tokenizer_sp.py`（106行・履歴1コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1551 [低][Python][変換] `src/python/convert/version.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/version.py`（32行・履歴8コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1552 [中][Python][変換] `src/python/convert/vocabulary.py` の境界値・異常入力・破損データ耐性単体テスト拡充と型注釈厳格化 — 状態: **未着手**
- 背景: `src/python/convert/vocabulary.py`（220行・履歴10コミット）に対し 空入力・欠損キー・極端サイズ・不正バイト列での明示的例外と Python 3.12〜3.14 `pyright` strict 整合を検証する。

### T1553 [高][Python][量子化] Q2_K 量子化デコードのスーパーブロック境界・最小スケールゼロ除算防御テスト追加 — 状態: **未着手**
- 背景: 超低ビット K-quant での NaN 混入を防ぐ。

### T1554 [高][Python][量子化] Q3_K 量子化ブロックの符号ビット展開・高ビットマスク整合の Python リファレンス照合テスト — 状態: **未着手**
- 背景: ビットパック 1 ビットずれによる出力崩壊を防止する。

### T1555 [高][Python][量子化] Q4_0 / Q4_1 ブロック量子化における最小値オフセット（`min`）と IEEE f16 スケール精度検証 — 状態: **未着手**
- 背景: 旧世代 GGUF 互換性を維持する。

### T1556 [高][Python][量子化] Q5_0 / Q5_1 ブロック量子化の 5 ビット目パック復元と非 32 倍数長パディング検証 — 状態: **未着手**
- 背景: 端数次元テンソルでの読み出しずれを防ぐ。

### T1557 [高][Python][量子化] Q5_K 量子化の 6-bit スケール展開と `llama.cpp` 出力誤差 1e-4 以内検証 — 状態: **未着手**
- 背景: 主要 5-bit 配布モデル品質を保証する。

### T1558 [高][Python][量子化] Q8_0 / Q8_1 ブロック量子化の対称/非対称丸めと最大値クリッピング検証 — 状態: **未着手**
- 背景: 高ビット量子化の基準精度を固定する。

### T1559 [高][Python][量子化] IQ2_XS / IQ2_S コードブック索引展開の境界チェックと参照テーブル一致検証 — 状態: **未着手**
- 背景: 2-bit 重要度量子化のテーブル破損を防ぐ。

### T1560 [高][Python][量子化] IQ3_S 量子化の符号グリッド・スーパーブロック複合スケール整合検証 — 状態: **未着手**
- 背景: 3-bit 重要度量子化モデル変換の精度を守る。

### T1561 [中][Python][変換] Safetensors `BF16` テンソル読込時のサブノーマル・NaN 検出と f32/f16 変換精度検証 — 状態: **未着手**
- 背景: BF16 配布の最新 HF モデル変換での異常値混入を防ぐ。

### T1562 [中][Python][変換] Safetensors `F8_E4M3` / `F8_E5M2` テンソル直接ストリーミング変換のピークメモリ計測 — 状態: **未着手**
- 背景: 大型 FP8 モデル変換時の Pyodide RAM 上限超過を防ぐ。

### T1563 [中][Python][変換] Safetensors シャード名連番欠損（`00002-of-00005` 欠落等）時の早期エラー通知テスト — 状態: **未着手**
- 背景: 不完全ダウンロードを変換開始前に確実に弾く。

### T1564 [中][Python][変換] GGUF v2 / v3 ヘッダアライメント（`general.alignment` 32/64/128 バイト）可変対応テスト — 状態: **未着手**
- 背景: 非標準アライメントで生成された GGUF での読み込みずれを防ぐ。

### T1565 [中][Python][変換] GGUF マルチパート分割ファイル（`-00001-of-00003.gguf`）の連続ストリーム結合変換検証 — 状態: **未着手**
- 背景: 7B〜27B 級の分割 GGUF 変換の安定性を高める。

### T1566 [中][Python][変換] GGUF メタデータ配列長・文字列長の上限防御（破損メタデータによるメモリ爆発防止） — 状態: **未着手**
- 背景: 不正 GGUF ヘッダによるブラウザタブ OOM を防ぐ。

### T1567 [中][Python][変換] HF `generation_config.json` の `eos_token_id`（単一 int / int リスト）変換反映テスト — 状態: **未着手**
- 背景: 生成終了条件の取りこぼしを防ぐ。

### T1568 [中][Python][変換] HF `tokenizer_config.json` の `add_bos_token` / `add_eos_token` メタデータ保存整合テスト — 状態: **未着手**
- 背景: モデル別トークン設定の欠落を防ぐ。

### T1569 [中][Python][変換] 変換時のテンソル転置・重み結合（fused QKV / gate+up）における形状不変条件チェック強化 — 状態: **未着手**
- 背景: 形状誤りによるサイレントなゴミ出力を防ぐ。

### T1570 [中][Python][変換] 変換出力チェックポイントのヘッダ CRC32 / 整合性マジック番号検証テスト追加 — 状態: **未着手**
- 背景: 一部破損ファイルの誤ロードを防ぐ。

### T1571 [中][Python][変換] LoRA マージ対象モジュール名エイリアス（`q_proj`/`c_attn`/`wqkv` 等）網羅マッピングテスト — 状態: **未着手**
- 背景: 異なる命名規約の LoRA アダプタ適用率を高める。

### T1572 [中][Python][変換] LoRA 複数アダプタ重み付き合成（weighted merge）の数値精度と線形結合検証 — 状態: **未着手**
- 背景: 複数 LoRA 同時適用時のスケール崩れを防ぐ。

### T1573 [中][Python][変換] AWQ `qweight` / `qzeros` / `scales` の 4-bit ビット順序（GEMM vs GEMV 形式）判別テスト — 状態: **未着手**
- 背景: 形式取り違えによる完全な出力崩壊を防ぐ。

### T1574 [中][Python][変換] GPTQ `g_idx`（act-order 順列）適用時の高速再配置とメモリ消費上限テスト — 状態: **未着手**
- 背景: act-order 有効 GPTQ モデルの変換失敗を防ぐ。

### T1575 [中][Python][変換] MLX `weights.safetensors.index.json` マルチシャード読込と `quantization.bits` 判定検証 — 状態: **未着手**
- 背景: 大型 MLX 配布モデルの変換安定性を高める。

### T1576 [中][Python][変換] BitNet 1.58-bit パック済み重み（`weight_scale` 付き）の直接変換と再量子化回避検証 — 状態: **未着手**
- 背景: 既に 3 値化されたモデルの劣化なし変換を保証する。

### T1577 [中][Python][変換] Bonsai 1-bit バイナリ重み変換時の行スケール（per-row scale）数値精度検証 — 状態: **未着手**
- 背景: 1-bit 推論品質の要であるスケール係数の誤差を抑える。

### T1578 [中][Python][変換] MoE エキスパート重みの 3D テンソル形式（`experts.gate_up_proj`）と個別 2D 形式の双方変換対応テスト — 状態: **未着手**
- 背景: HF 最新実装の統合 3D MoE 重み形式へ確実に追従する。

### T1579 [中][Python][変換] Vision プロジェクタ（`mmproj`）GGUF 単独変換と本体 LLM との隠れ次元一致事前検証 — 状態: **未着手**
- 背景: 不整合な `mmproj` 組合せを変換時に検出する。

### T1580 [中][Python][変換] Whisper / Moonshine エンコーダ・デコーダ重み変換時の位置埋め込み形状境界テスト — 状態: **未着手**
- 背景: 音声モデル変換の回帰を防ぐ。

### T1581 [中][Python][変換] Marian 翻訳モデル（`.npz` / `.bin` + `.spm` + shortlist）変換の決定論的バイト再現テスト — 状態: **未着手**
- 背景: 翻訳モデル再ビルド時の不要差分を防ぐ。

### T1582 [中][Python][取得] HF リポジトリの LFS ポインタファイル誤取得（テキスト 130B）検知と自動リダイレクト追跡テスト — 状態: **未着手**
- 背景: LFS ポインタを重みと誤認する事故を防ぐ。

### T1583 [中][Python][取得] HTTP `Content-Length` 欠落（chunked transfer）レスポンス時の進捗計算・バッファ拡張安全性検証 — 状態: **未着手**
- 背景: プロキシ経由配信での進捗 NaN・ゼロ除算を防ぐ。

### T1584 [中][Python][取得] リダイレクトループ・301/302/307 連鎖時の最大ホップ数上限と認証ヘッダ非転送セキュリティ検証 — 状態: **未着手**
- 背景: HF トークンが別ドメインへ漏洩しないことを保証する。

### T1585 [低][Python][変換] 変換プロファイル（テンソル別変換時間・読込時間・量子化時間）の JSON サマリ出力オプション追加 — 状態: **未着手**
- 背景: 変換ボトルネックを可視化する。

### T1586 [低][Python][変換] 未知の `architectures` 文字列に対する近似ファミリー推定と明示的警告メッセージ整備 — 状態: **未着手**
- 背景: 新規派生モデルへの親切なエラー案内を提供する。

### T1587 [低][Python][変換] 極小モデル（語彙 256・層数 1・次元 32）変換の高速テストフィクスチャ統一化 — 状態: **未着手**
- 背景: 変換系ユニットテストの実行速度を高める。

### T1588 [低][Python][変換] 巨大モデル（70B 級メタデータ）のドライラン変換計画（`plan.py`）計算精度・オーバーフロー検証 — 状態: **未着手**
- 背景: 32-bit 整数オーバーフローによるバイト数誤算を防ぐ。

### T1589 [低][Python][変換] 変換時の浮動小数点丸めモード（round-to-nearest-even）の Python/NumPy バージョン間一貫性確認 — 状態: **未着手**
- 背景: NumPy 更新時の微細差分を監視する。

### T1590 [低][Python][変換] 量子化ブロックのゼロ分散（全要素 0）テンソル入力時のゼロ除算・NaN 防止網羅テスト — 状態: **未着手**
- 背景: 一部未使用エキスパートやゼロバイアスでの異常を防ぐ。

### T1591 [低][Python][変換] 変換一時ファイル名の衝突防止（並列変換・同リポジトリ別量子化同時保存対応） — 状態: **未着手**
- 背景: 別量子化バリアント同時保持時の上書き事故を防ぐ。

### T1592 [低][Python][変換] カスタムチャットテンプレートファイル手動上書きオプションの変換・推論連携テスト — 状態: **未着手**
- 背景: 壊れた同梱テンプレートをユーザー側で差し替え可能にする。

### T1593 [低][Python][変換] SentencePiece `.model` 内の `byte_fallback` フラグ有無によるエンコード挙動差異テスト — 状態: **未着手**
- 背景: 絵文字・未知文字が `<unk>` に潰れないことを検証する。

### T1594 [低][Python][変換] トークナイザ `vocab_size` と埋め込み行列行数不一致（パディング行あり）の安全な処理検証 — 状態: **未着手**
- 背景: Llama 3 / Qwen で見られる語彙パディングの扱いを固定する。

### T1595 [低][Python][変換] GGUF `tokenizer.ggml.scores` / `token_type` 欠損時のデフォルト補完テスト — 状態: **未着手**
- 背景: 簡易変換 GGUF でもトークナイザが破綻しないようにする。

### T1596 [低][Python][変換] 変換完了後の自動クイック自己診断（1 トークン forward で NaN/Inf なし確認）オプション検討 — 状態: **未着手**
- 背景: 破損チェックポイントを保存前に検出できるようにする。

### T1597 [低][Python][変換] 旧形式チェックポイントからのマイグレーション案内・自動再変換トリガーの UX 検証 — 状態: **未着手**
- 背景: 形式更新時のユーザー負担を最小化する。

### T1598 [低][Python][変換] Importance Matrix（imatrix）ファイルの GGUF 形式・テキスト形式双方のパーサ境界テスト — 状態: **未着手**
- 背景: 外部公開 imatrix の取り込み互換性を広げる。

### T1599 [低][Python][変換] 変換進捗の推定残り時間（ETA）指数移動平均スムージングによる表示ブレ抑制 — 状態: **未着手**
- 背景: モバイル画面での進捗表示を見やすくする。

### T1600 [低][Python][変換] `src/python/convert/` 全体の循環インポートゼロと公開 API 境界チェックの強化 — 状態: **未着手**
- 背景: 変換パッケージの保守性を長期維持する。

### T1601 [低][Python][エンジン] `src/python/engine/__init__.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/__init__.py`（1行・履歴5コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1602 [低][Python][エンジン] `src/python/engine/arch_setup.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/arch_setup.py`（185行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1603 [中][Python][エンジン] `src/python/engine/asr.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/asr.py`（420行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1604 [中][Python][エンジン] `src/python/engine/audio.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/audio.py`（357行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1605 [低][Python][エンジン] `src/python/engine/benchmark_check.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/benchmark_check.py`（116行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1606 [低][Python][エンジン] `src/python/engine/benchmark_report.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/benchmark_report.py`（61行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1607 [中][Python][エンジン] `src/python/engine/branches.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/branches.py`（334行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1608 [低][Python][エンジン] `src/python/engine/cache_health.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/cache_health.py`（198行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1609 [中][Python][エンジン] `src/python/engine/checkpoint.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/checkpoint.py`（207行・履歴13コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1610 [低][Python][エンジン] `src/python/engine/compare.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/compare.py`（195行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1611 [中][Python][エンジン] `src/python/engine/context_window.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/context_window.py`（220行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1612 [高][Python][エンジン] `src/python/engine/decide.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/decide.py`（570行・履歴5コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1613 [中][Python][エンジン] `src/python/engine/diagnostics.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/diagnostics.py`（236行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1614 [中][Python][エンジン] `src/python/engine/document.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/document.py`（336行・履歴16コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1615 [中][Python][エンジン] `src/python/engine/document_chunker.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/document_chunker.py`（331行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1616 [中][Python][エンジン] `src/python/engine/dtypes.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/dtypes.py`（198行・履歴16コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1617 [低][Python][エンジン] `src/python/engine/embed_protocol.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/embed_protocol.py`（101行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1618 [低][Python][エンジン] `src/python/engine/embeddings.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/embeddings.py`（164行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1619 [低][Python][エンジン] `src/python/engine/ergo_ops.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/ergo_ops.py`（146行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1620 [低][Python][エンジン] `src/python/engine/expert_index.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/expert_index.py`（178行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1621 [低][Python][エンジン] `src/python/engine/external.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/external.py`（142行・履歴10コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1622 [低][Python][エンジン] `src/python/engine/ffi_bridge.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/ffi_bridge.py`（97行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1623 [低][Python][エンジン] `src/python/engine/forward_plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/forward_plan.py`（167行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1624 [低][Python][エンジン] `src/python/engine/gated_residual.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/gated_residual.py`（50行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1625 [中][Python][エンジン] `src/python/engine/generation.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/generation.py`（398行・履歴26コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1626 [低][Python][エンジン] `src/python/engine/gpu_layouts.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/gpu_layouts.py`（169行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1627 [低][Python][エンジン] `src/python/engine/gpu_plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/gpu_plan.py`（99行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1628 [低][Python][エンジン] `src/python/engine/gpu_shaders.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/gpu_shaders.py`（71行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1629 [低][Python][エンジン] `src/python/engine/gpu_tape.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/gpu_tape.py`（100行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1630 [低][Python][エンジン] `src/python/engine/gpufit.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/gpufit.py`（70行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1631 [高][Python][エンジン] `src/python/engine/grammar.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/grammar.py`（972行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1632 [中][Python][エンジン] `src/python/engine/history.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/history.py`（264行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1633 [低][Python][エンジン] `src/python/engine/image_gen.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/image_gen.py`（146行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1634 [中][Python][エンジン] `src/python/engine/joint_head.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/joint_head.py`（242行・履歴3コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1635 [中][Python][エンジン] `src/python/engine/kernels.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/kernels.py`（141行・履歴16コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1636 [高][Python][エンジン] `src/python/engine/kv_cache.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/kv_cache.py`（569行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1637 [高][Python][エンジン] `src/python/engine/layers.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/layers.py`（525行・履歴16コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1638 [高][Python][エンジン] `src/python/engine/layout.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/layout.py`（548行・履歴37コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1639 [中][Python][エンジン] `src/python/engine/layout_defs.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/layout_defs.py`（358行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1640 [中][Python][エンジン] `src/python/engine/layouts.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/layouts.py`（224行・履歴12コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1641 [低][Python][エンジン] `src/python/engine/llama4.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/llama4.py`（184行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1642 [中][Python][エンジン] `src/python/engine/marian.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/marian.py`（241行・履歴3コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1643 [中][Python][エンジン] `src/python/engine/mcp_client.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/mcp_client.py`（450行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1644 [高][Python][エンジン] `src/python/engine/mcp_server.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/mcp_server.py`（695行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1645 [低][Python][エンジン] `src/python/engine/mla.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/mla.py`（193行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1646 [中][Python][エンジン] `src/python/engine/mmproj.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/mmproj.py`（340行・履歴14コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1647 [低][Python][エンジン] `src/python/engine/mmproj_budget.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/mmproj_budget.py`（153行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1648 [中][Python][エンジン] `src/python/engine/mmproj_vision.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/mmproj_vision.py`（287行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1649 [高][Python][エンジン] `src/python/engine/model.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/model.py`（550行・履歴48コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1650 [中][Python][エンジン] `src/python/engine/modelforward.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/modelforward.py`（307行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1651 [低][Python][エンジン] `src/python/engine/modelsetup.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/modelsetup.py`（132行・履歴3コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1652 [低][Python][エンジン] `src/python/engine/moe.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/moe.py`（171行・履歴6コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1653 [低][Python][エンジン] `src/python/engine/multitab.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/multitab.py`（185行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1654 [低][Python][エンジン] `src/python/engine/ngram_ple.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/ngram_ple.py`（95行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1655 [中][Python][エンジン] `src/python/engine/openai_compat.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/openai_compat.py`（351行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1656 [低][Python][エンジン] `src/python/engine/packing.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/packing.py`（177行・履歴7コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1657 [低][Python][エンジン] `src/python/engine/pfml.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/pfml.py`（124行・履歴7コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1658 [中][Python][エンジン] `src/python/engine/plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/plan.py`（241行・履歴24コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1659 [中][Python][エンジン] `src/python/engine/pointer_head.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/pointer_head.py`（208行・履歴3コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1660 [中][Python][エンジン] `src/python/engine/presets.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/presets.py`（208行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1661 [中][Python][エンジン] `src/python/engine/pretokenize.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/pretokenize.py`（496行・履歴6コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1662 [低][Python][エンジン] `src/python/engine/proxy.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/proxy.py`（11行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1663 [中][Python][エンジン] `src/python/engine/rag.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/rag.py`（313行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1664 [中][Python][エンジン] `src/python/engine/rag_hybrid.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/rag_hybrid.py`（321行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1665 [低][Python][エンジン] `src/python/engine/repetition.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/repetition.py`（80行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1666 [中][Python][エンジン] `src/python/engine/rwkv7.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/rwkv7.py`（286行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1667 [高][Python][エンジン] `src/python/engine/sampler.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/sampler.py`（913行・履歴14コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1668 [低][Python][エンジン] `src/python/engine/schema_record.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/schema_record.py`（173行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1669 [低][Python][エンジン] `src/python/engine/sentence_stream.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/sentence_stream.py`（190行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1670 [低][Python][エンジン] `src/python/engine/sparse_attn.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/sparse_attn.py`（108行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1671 [中][Python][エンジン] `src/python/engine/speculative.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/speculative.py`（259行・履歴5コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1672 [低][Python][エンジン] `src/python/engine/storage_plan.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/storage_plan.py`（123行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1673 [高][Python][エンジン] `src/python/engine/structured_doc.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/structured_doc.py`（1089行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1674 [低][Python][エンジン] `src/python/engine/support_report.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/support_report.py`（175行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1675 [中][Python][エンジン] `src/python/engine/tensors.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/tensors.py`（132行・履歴15コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1676 [低][Python][エンジン] `src/python/engine/thermal.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/thermal.py`（150行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1677 [中][Python][エンジン] `src/python/engine/tokenizer.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/tokenizer.py`（468行・履歴33コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1678 [高][Python][エンジン] `src/python/engine/tool_calling.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/tool_calling.py`（569行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1679 [高][Python][エンジン] `src/python/engine/tools.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/tools.py`（643行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1680 [低][Python][エンジン] `src/python/engine/translating.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/translating.py`（150行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1681 [中][Python][エンジン] `src/python/engine/translation.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/translation.py`（354行・履歴6コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1682 [中][Python][エンジン] `src/python/engine/tts.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/tts.py`（245行・履歴4コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1683 [低][Python][エンジン] `src/python/engine/ui_panels.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/ui_panels.py`（102行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1684 [低][Python][エンジン] `src/python/engine/video.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/video.py`（72行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1685 [低][Python][エンジン] `src/python/engine/worker_rpc.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/worker_rpc.py`（72行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1686 [低][Python][エンジン] `src/python/engine/worker_state.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/python/engine/worker_state.py`（107行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1687 [低][Python][エンジン] `src/pyodide_llm/__init__.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/pyodide_llm/__init__.py`（39行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1688 [低][Python][エンジン] `src/pyodide_llm/__main__.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/pyodide_llm/__main__.py`（9行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1689 [中][Python][エンジン] `src/pyodide_llm/api.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/pyodide_llm/api.py`（314行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1690 [高][Python][エンジン] `src/pyodide_llm/cli.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/pyodide_llm/cli.py`（637行・履歴2コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1691 [低][Python][エンジン] `src/pyodide_llm/mcp.py` の単体テストカバレッジ拡充・異常系ガードおよびメモリ境界検証 — 状態: **未着手**
- 背景: `src/pyodide_llm/mcp.py`（82行・履歴1コミット）のエッジケース分岐・型整合・Pyodide 実行時のメモリ解放を単体テストで固定する。

### T1692 [高][Python][FFI] Pyodide 5 分割 ZIP（`engine.zip` 等）のオンデマンド遅延展開における欠損モジュールエラー回復テスト — 状態: **未着手**
- 背景: 必要な機能 ZIP のみ読み込む構成の障害耐性を保証する。

### T1693 [高][Python][FFI] JS↔Python 間の大容量バイナリ転送（`memoryview` / `to_js`）での不要コピー発生ゼロ検証 — 状態: **未着手**
- 背景: モバイル RAM 圧迫の原因となる隠れコピーを検出する。

### T1694 [高][Python][エンジン] Python 側生成ループでのキャンセル割り込み（`KeyboardInterrupt` / 協調フラグ）即応性テスト — 状態: **未着手**
- 背景: 停止操作後に Python ループが残存実行しないことを保証する。

### T1695 [中][Python][エンジン] 複数ターン会話でのシステムプロンプト変更・温度変更・モデル切替時の KV キャッシュ無効化整合テスト — 状態: **未着手**
- 背景: 設定変更前の古い KV が誤再利用されるバグを防ぐ。

### T1696 [中][Python][エンジン] 乱数シード固定時の完全決定論的出力（CPU Python / WASM SIMD / WebGPU）クロス環境再現テスト — 状態: **未着手**
- 背景: デバッグ・ベンチマークの再現性を担保する。

### T1697 [中][Python][エンジン] Logit Bias・Ban Tokens・Min-P・Typical-P・Dry Penalty 併用時のロジット順序・NaN 防止テスト — 状態: **未着手**
- 背景: 複数サンプラ同時有効化時の数値異常を防ぐ。

### T1698 [中][Python][エンジン] Python ユニットテスト実行時の警告（`DeprecationWarning` / `RuntimeWarning`）ゼロ化キャンペーン — 状態: **未着手**
- 背景: 将来の Python / NumPy 更新で破壊的エラーになる予兆を早期に潰す。

### T1699 [低][Python][エンジン] Pyodide 仮想ファイルシステム（MEMFS）一時領域の推論終了後クリーンアップ検証 — 状態: **未着手**
- 背景: 長時間利用で MEMFS が肥大化するリークを防ぐ。

### T1700 [低][Python][CLI] `pyodide-llm` CLI の終了コード規約（成功 0 / 引数不正 2 / 推論エラー 1）と JSON 標準出力整合テスト — 状態: **未着手**
- 背景: スクリプト・CI からの機械的な呼び出し信頼性を高める。

### T1701 [高][ランタイム][保守] `src/runtime/forward/alone.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/alone.ts`（388行・履歴57コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1702 [低][ランタイム][保守] `src/runtime/forward/aloneplan.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/aloneplan.ts`（152行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1703 [低][ランタイム][保守] `src/runtime/forward/architectures.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/architectures.ts`（32行・履歴14コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1704 [中][ランタイム][保守] `src/runtime/forward/attention.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/attention.ts`（251行・履歴24コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1705 [低][ランタイム][保守] `src/runtime/forward/backend.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/backend.ts`（143行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1706 [低][ランタイム][保守] `src/runtime/forward/blocks.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/blocks.ts`（42行・履歴3コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1707 [低][ランタイム][保守] `src/runtime/forward/cache.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/cache.ts`（169行・履歴10コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1708 [低][ランタイム][保守] `src/runtime/forward/choice.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/choice.ts`（142行・履歴10コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1709 [低][ランタイム][保守] `src/runtime/forward/control.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/control.ts`（42行・履歴7コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1710 [低][ランタイム][保守] `src/runtime/forward/convolution.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/convolution.ts`（64行・履歴8コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1711 [低][ランタイム][保守] `src/runtime/forward/engine-types.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/engine-types.ts`（102行・履歴5コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1712 [高][ランタイム][保守] `src/runtime/forward/engine.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/engine.ts`（583行・履歴86コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1713 [中][ランタイム][保守] `src/runtime/forward/engineloop.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/engineloop.ts`（307行・履歴7コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1714 [低][ランタイム][保守] `src/runtime/forward/ergo.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/ergo.ts`（179行・履歴3コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1715 [中][ランタイム][保守] `src/runtime/forward/expert-cache.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/expert-cache.ts`（233行・履歴4コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1716 [中][ランタイム][保守] `src/runtime/forward/ffn.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/ffn.ts`（241行・履歴14コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1717 [低][ランタイム][保守] `src/runtime/forward/gated-residual.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/gated-residual.ts`（111行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1718 [低][ランタイム][保守] `src/runtime/forward/gpu-recovery.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/gpu-recovery.ts`（74行・履歴1コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1719 [中][ランタイム][保守] `src/runtime/forward/gpufit.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/gpufit.ts`（312行・履歴24コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1720 [高][ランタイム][保守] `src/runtime/forward/gpuside.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/gpuside.ts`（596行・履歴68コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1721 [低][ランタイム][保守] `src/runtime/forward/gpusidehelpers.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/gpusidehelpers.ts`（115行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1722 [中][ランタイム][保守] `src/runtime/forward/kinds.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/kinds.ts`（127行・履歴16コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1723 [低][ランタイム][保守] `src/runtime/forward/linear.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/linear.ts`（185行・履歴13コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1724 [中][ランタイム][保守] `src/runtime/forward/llama4.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/llama4.ts`（354行・履歴1コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1725 [高][ランタイム][保守] `src/runtime/forward/memory.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/memory.ts`（522行・履歴41コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1726 [中][ランタイム][保守] `src/runtime/forward/mla.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/mla.ts`（247行・履歴1コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1727 [低][ランタイム][保守] `src/runtime/forward/ngram-ple.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/ngram-ple.ts`（126行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1728 [低][ランタイム][保守] `src/runtime/forward/pairs.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/pairs.ts`（71行・履歴4コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1729 [低][ランタイム][保守] `src/runtime/forward/paths.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/paths.ts`（85行・履歴11コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1730 [低][ランタイム][保守] `src/runtime/forward/perlayer.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/perlayer.ts`（97行・履歴9コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1731 [中][ランタイム][保守] `src/runtime/forward/reasons.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/reasons.ts`（87行・履歴25コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1732 [中][ランタイム][保守] `src/runtime/forward/rwkv7.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/rwkv7.ts`（391行・履歴1コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1733 [低][ランタイム][保守] `src/runtime/forward/sizes.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/sizes.ts`（61行・履歴11コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1734 [中][ランタイム][保守] `src/runtime/forward/sparse-attn.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/sparse-attn.ts`（216行・履歴3コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1735 [低][ランタイム][保守] `src/runtime/forward/staging.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/staging.ts`（61行・履歴4コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1736 [中][ランタイム][保守] `src/runtime/forward/tensors.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/tensors.ts`（220行・履歴11コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1737 [中][ランタイム][保守] `src/runtime/forward/threads.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward/threads.ts`（375行・履歴19コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1738 [中][ランタイム][保守] `src/runtime/worker/alone.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/alone.ts`（302行・履歴14コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1739 [低][ランタイム][保守] `src/runtime/worker/clock.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/clock.ts`（35行・履歴7コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1740 [中][ランタイム][保守] `src/runtime/worker/conduct.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/conduct.ts`（200行・履歴12コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1741 [高][ランタイム][保守] `src/runtime/worker/convert.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/convert.ts`（432行・履歴46コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1742 [低][ランタイム][保守] `src/runtime/worker/extensions.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/extensions.ts`（159行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1743 [低][ランタイム][保守] `src/runtime/worker/head.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/head.ts`（46行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1744 [中][ランタイム][保守] `src/runtime/worker/kv-snapshot.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/kv-snapshot.ts`（359行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1745 [中][ランタイム][保守] `src/runtime/worker/load.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/load.ts`（195行・履歴37コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1746 [中][ランタイム][保守] `src/runtime/worker/loaded.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/loaded.ts`（51行・履歴16コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1747 [低][ランタイム][保守] `src/runtime/worker/outdated.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/outdated.ts`（42行・履歴9コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1748 [低][ランタイム][保守] `src/runtime/worker/pool.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/pool.ts`（128行・履歴8コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1749 [中][ランタイム][保守] `src/runtime/worker/pyodide.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/pyodide.ts`（281行・履歴20コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1750 [低][ランタイム][保守] `src/runtime/worker/ranges.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/ranges.ts`（198行・履歴11コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1751 [低][ランタイム][保守] `src/runtime/worker/request.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/request.ts`（74行・履歴8コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1752 [高][ランタイム][保守] `src/runtime/worker/runtime.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/runtime.ts`（250行・履歴44コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1753 [中][ランタイム][保守] `src/runtime/worker/sources.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/sources.ts`（342行・履歴18コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1754 [中][ランタイム][保守] `src/runtime/worker/timing.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/timing.ts`（150行・履歴15コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1755 [低][ランタイム][保守] `src/runtime/worker/translate.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/translate.ts`（101行・履歴4コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1756 [中][ランタイム][保守] `src/runtime/worker/vision.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/vision.ts`（498行・履歴8コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1757 [高][ランタイム][保守] `src/runtime/worker/weights.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker/weights.ts`（379行・履歴55コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1758 [低][ランタイム][保守] `src/runtime/built.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/built.ts`（54行・履歴8コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1759 [低][ランタイム][保守] `src/runtime/contracts/benchmark.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/benchmark.ts`（193行・履歴12コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1760 [低][ランタイム][保守] `src/runtime/contracts/conduct.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/conduct.ts`（45行・履歴6コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1761 [中][ランタイム][保守] `src/runtime/contracts/form.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/form.ts`（81行・履歴30コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1762 [中][ランタイム][保守] `src/runtime/contracts/gpu/protocol.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/gpu/protocol.ts`（246行・履歴38コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1763 [中][ランタイム][保守] `src/runtime/contracts/messages.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/messages.ts`（281行・履歴33コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1764 [中][ランタイム][保守] `src/runtime/contracts/plan.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/plan.ts`（153行・履歴27コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1765 [中][ランタイム][保守] `src/runtime/contracts/python.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/contracts/python.ts`（142行・履歴25コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1766 [低][ランタイム][保守] `src/runtime/failure.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/failure.ts`（121行・履歴7コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1767 [高][ランタイム][保守] `src/runtime/forward.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/forward.ts`（141行・履歴41コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1768 [低][ランタイム][保守] `src/runtime/globals.d.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/globals.d.ts`（8行・履歴3コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1769 [低][ランタイム][保守] `src/runtime/gpu.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/gpu.ts`（84行・履歴10コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1770 [低][ランタイム][保守] `src/runtime/helper.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/helper.ts`（53行・履歴9コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1771 [高][ランタイム][保守] `src/runtime/jobs.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/jobs.ts`（531行・履歴45コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1772 [低][ランタイム][保守] `src/runtime/jspi.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/jspi.ts`（45行・履歴2コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1773 [低][ランタイム][保守] `src/runtime/kept/cache.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/kept/cache.ts`（85行・履歴6コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1774 [高][ランタイム][保守] `src/runtime/kept/opfs.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/kept/opfs.ts`（530行・履歴13コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1775 [低][ランタイム][保守] `src/runtime/kept/place.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/kept/place.ts`（51行・履歴4コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1776 [中][ランタイム][保守] `src/runtime/kept.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/kept.ts`（200行・履歴28コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1777 [中][ランタイム][保守] `src/runtime/schemas.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/schemas.ts`（370行・履歴3コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1778 [高][ランタイム][保守] `src/runtime/shaders.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/shaders.ts`（73行・履歴52コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1779 [低][ランタイム][保守] `src/runtime/updated.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/updated.ts`（89行・履歴7コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1780 [中][ランタイム][保守] `src/runtime/worker.ts` の契約テスト強化・リソース解放保証および異常系フォールバック検証 — 状態: **未着手**
- 背景: `src/runtime/worker.ts`（288行・履歴33コミット）の状態遷移・メモリ解放・エラー伝播を検証し高変更領域の回帰を防ぐ。

### T1781 [高][ランタイム][並行] Worker への連続 `run` / `abort` / `load` メッセージ高速連打（100回）に対するレースフリー順序保証テスト — 状態: **未着手**
- 背景: ユーザー連打時の状態破綻を完全に防ぐ。

### T1782 [高][ランタイム][メモリ] 32-bit WASM ヒープ上限（2 GiB / 4 GiB）近傍での事前メモリ収容チェックと安全エラーメッセージ検証 — 状態: **未着手**
- 背景: 上限直前での突発的ブラウザタブ落ちを回避する。

### T1783 [高][ランタイム][メモリ] 64-bit WASM（memory64）利用時の OS 物理メモリ圧迫検知とモデルサイズ安全警告しきい値検証 — 状態: **未着手**
- 背景: 4 GiB 超モデルを低 RAM 端末で誤実行する事故を防ぐ。

### T1784 [高][ランタイム][安定性] Pyodide ロード中のネットワーク切断・CDN 503 発生時の指数バックオフリトライと明確なエラー表示 — 状態: **未着手**
- 背景: 一時的ネットワーク不調で真っ白なまま固まる不具合を防ぐ。

### T1785 [中][ランタイム][性能] Worker 間 `postMessage` のシリアライズコスト計測と不要な巨大オブジェクト複製削減 — 状態: **未着手**
- 背景: 推論ループの JS オーバーヘッドを削る。

### T1786 [中][ランタイム][安定性] スレッドワーカー生成時の `Blob` / `module` URL 解放（`revokeObjectURL`）リーク検査 — 状態: **未着手**
- 背景: ワーカー再起動時のリークを防ぐ。

### T1787 [中][ランタイム][安定性] ブラウザの省電力モード / バックグラウンドタブスロットリング時のタイマー遅延耐性検証 — 状態: **未着手**
- 背景: タブ切替時にタイムアウト誤判定が起きないようにする。

### T1788 [中][ランタイム][プロトコル] ページ↔Worker 間のメッセージシーケンス番号付与による古いキャンセル済み応答の確実な破棄 — 状態: **未着手**
- 背景: 前ターンの遅延トークンが次ターンへ混入するバグを防ぐ。

### T1789 [中][ランタイム][メモリ] `SharedArrayBuffer` 未対応環境でのコピー最小化 Transferable 転送パス性能検証 — 状態: **未着手**
- 背景: COI 無効環境での速度低下を最小限に抑える。

### T1790 [中][ランタイム][テスト] 仮想 `Worker` モックによる `src/runtime/worker/` 全メッセージハンドラの網羅ユニットテスト追加 — 状態: **未着手**
- 背景: ブラウザ起動なしで Worker ロジックを高速検証する。

### T1791 [中][ランタイム][安定性] モデル切替時の旧モデル重み解放と新モデル確保の直列化（一時 2 倍メモリ消費の回避）検証 — 状態: **未着手**
- 背景: 連続モデル切替時のピーク RAM 倍増による OOM を防ぐ。

### T1792 [中][ランタイム][性能] WASM インスタンスキャッシュ（`WebAssembly.Module` 再利用）によるワーカー再起動時間短縮確認 — 状態: **未着手**
- 背景: 同一カーネルの再コンパイルコストを省く。

### T1793 [中][ランタイム][安定性] 未ハンドル Promise 拒否を Worker 側 `self.onunhandledrejection` で捕捉しメインスレッドへ構造化通知 — 状態: **未着手**
- 背景: Worker 内部例外が黙殺されるのを防ぐ。

### T1794 [低][ランタイム][観測性] Worker 起動・Pyodide 初期化・カーネル読込・モデル準備の各フェーズ所要時間テレメトリ（ローカルのみ）整形 — 状態: **未着手**
- 背景: 起動最適化の定量計測基盤を整える。

### T1795 [低][ランタイム][メモリ] KV キャッシュ最大長自動キャップ（利用可能メモリに応じた `max_seq_len` 自動制限）の境界テスト — 状態: **未着手**
- 背景: 長文会話後半での突然の OOM を防ぐ。

### T1796 [低][ランタイム][安定性] ブラウザ拡張機能による `fetch` / `WebAssembly` フック干渉時の安全なエラー診断メッセージ整備 — 状態: **未着手**
- 背景: ユーザー環境起因の失敗を切り分けやすくする。

### T1797 [低][ランタイム][性能] 小モデル（stories260K / stories15M）実行時のスレッド数自動制限（過剰スレッドによる逆転防止）確認 — 状態: **未着手**
- 背景: 極小モデルでの並列同期ロスを回避する。

### T1798 [低][ランタイム][保守] `src/runtime/contracts/` の全インターフェースに JSDoc 契約仕様と不変条件コメントを整備 — 状態: **未着手**
- 背景: 境界仕様の可読性を高める。

### T1799 [低][ランタイム][安定性] OPFS 書き込みロック待機タイムアウト時のキャンセル可能 UI とリトライ導線検証 — 状態: **未着手**
- 背景: 別タブがハングした際に道連れにならないようにする。

### T1800 [低][ランタイム][テスト] 低速 CPU / 擬似遅延環境での Worker ハートビート・応答タイムアウト誤検知防止テスト — 状態: **未着手**
- 背景: 旧型スマホで誤ってタイムアウト扱いされないことを保証する。

### T1801 [低][WebGPU][検証] `src/runtime/gpu/activations.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/activations.ts`（12行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1802 [中][WebGPU][検証] `src/runtime/gpu/attention.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/attention.ts`（255行・履歴21コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1803 [低][WebGPU][検証] `src/runtime/gpu/block-cache.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/block-cache.ts`（127行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1804 [高][WebGPU][検証] `src/runtime/gpu/block.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/block.ts`（683行・履歴44コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1805 [低][WebGPU][検証] `src/runtime/gpu/convolution.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/convolution.ts`（86行・履歴8コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1806 [高][WebGPU][検証] `src/runtime/gpu/device.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/device.ts`（363行・履歴51コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1807 [低][WebGPU][検証] `src/runtime/gpu/extensions-chunk.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/extensions-chunk.ts`（40行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1808 [中][WebGPU][検証] `src/runtime/gpu/extensions.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/extensions.ts`（351行・履歴5コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1809 [中][WebGPU][検証] `src/runtime/gpu/forms.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/forms.ts`（338行・履歴37コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1810 [中][WebGPU][検証] `src/runtime/gpu/kinds.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/kinds.ts`（147行・履歴19コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1811 [低][WebGPU][検証] `src/runtime/gpu/lazy-extensions.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/lazy-extensions.ts`（37行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1812 [中][WebGPU][検証] `src/runtime/gpu/linear.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/linear.ts`（200行・履歴13コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1813 [低][WebGPU][検証] `src/runtime/gpu/moe.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/moe.ts`（111行・履歴4コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1814 [低][WebGPU][検証] `src/runtime/gpu/mxfp4.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/mxfp4.ts`（66行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1815 [中][WebGPU][検証] `src/runtime/gpu/packings.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/packings.ts`（83行・履歴18コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1816 [中][WebGPU][検証] `src/runtime/gpu/pipeline-cache.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/pipeline-cache.ts`（247行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1817 [中][WebGPU][検証] `src/runtime/gpu/reference.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/reference.ts`（245行・履歴7コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1818 [中][WebGPU][検証] `src/runtime/gpu/requests.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/requests.ts`（119行・履歴17コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1819 [低][WebGPU][検証] `src/runtime/gpu/start.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/start.ts`（147行・履歴13コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1820 [低][WebGPU][検証] `src/runtime/gpu/timing.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/timing.ts`（64行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1821 [中][WebGPU][検証] `src/runtime/gpu/tokenattention.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/tokenattention.ts`（231行・履歴22コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1822 [高][WebGPU][検証] `src/runtime/gpu/tokenforms.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/tokenforms.ts`（394行・履歴50コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1823 [中][WebGPU][検証] `src/runtime/gpu/tokenrun.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/tokenrun.ts`（324行・履歴5コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1824 [高][WebGPU][検証] `src/runtime/gpu/tokens.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/tokens.ts`（340行・履歴54コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1825 [高][WebGPU][検証] `src/runtime/gpu/vision.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/vision.ts`（680行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1826 [低][WebGPU][検証] `src/runtime/gpu/weights-route.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/weights-route.ts`（116行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1827 [高][WebGPU][検証] `src/runtime/gpu/weights.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/gpu/weights.ts`（496行・履歴51コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1828 [中][WebGPU][検証] `src/runtime/shaders/attention.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/attention.ts`（432行・履歴14コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1829 [中][WebGPU][検証] `src/runtime/shaders/attentionvec.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/attentionvec.ts`（438行・履歴3コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1830 [中][WebGPU][検証] `src/runtime/shaders/bench.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/bench.ts`（342行・履歴9コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1831 [中][WebGPU][検証] `src/runtime/shaders/common.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/common.ts`（27行・履歴15コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1832 [中][WebGPU][検証] `src/runtime/shaders/engine.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/engine.ts`（78行・履歴28コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1833 [中][WebGPU][検証] `src/runtime/shaders/fused.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/fused.ts`（383行・履歴36コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1834 [中][WebGPU][検証] `src/runtime/shaders/fuseddp4a.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/fuseddp4a.ts`（314行・履歴4コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1835 [低][WebGPU][検証] `src/runtime/shaders/gated-residual.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/gated-residual.ts`（19行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1836 [低][WebGPU][検証] `src/runtime/shaders/halves.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/halves.ts`（50行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1837 [低][WebGPU][検証] `src/runtime/shaders/key.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/key.ts`（75行・履歴14コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1838 [低][WebGPU][検証] `src/runtime/shaders/kv-q8-0.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/kv-q8-0.ts`（165行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1839 [高][WebGPU][検証] `src/runtime/shaders/matvec.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/matvec.ts`（512行・履歴12コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1840 [低][WebGPU][検証] `src/runtime/shaders/mlx4.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/mlx4.ts`（88行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1841 [低][WebGPU][検証] `src/runtime/shaders/moe.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/moe.ts`（163行・履歴3コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1842 [低][WebGPU][検証] `src/runtime/shaders/mxfp4.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/mxfp4.ts`（91行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1843 [中][WebGPU][検証] `src/runtime/shaders/prompt.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/prompt.ts`（384行・履歴32コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1844 [中][WebGPU][検証] `src/runtime/shaders/prompttiles.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/prompttiles.ts`（383行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1845 [低][WebGPU][検証] `src/runtime/shaders/rotate.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/rotate.ts`（123行・履歴4コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1846 [中][WebGPU][検証] `src/runtime/shaders/run.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/run.ts`（362行・履歴22コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1847 [高][WebGPU][検証] `src/runtime/shaders/sample.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/sample.ts`（551行・履歴7コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1848 [低][WebGPU][検証] `src/runtime/shaders/sparse-attn.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/sparse-attn.ts`（71行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1849 [中][WebGPU][検証] `src/runtime/shaders/stages.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/stages.ts`（423行・履歴8コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1850 [中][WebGPU][検証] `src/runtime/shaders/stateful.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/stateful.ts`（302行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1851 [高][WebGPU][検証] `src/runtime/shaders/steps.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/steps.ts`（557行・履歴23コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1852 [高][WebGPU][検証] `src/runtime/shaders/superblocks.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/superblocks.ts`（578行・履歴10コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1853 [低][WebGPU][検証] `src/runtime/shaders/vit.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/vit.ts`（81行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1854 [低][WGSL][検証] `src/runtime/shaders/wgsl/activations.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/activations.wgsl`（40行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1855 [低][WGSL][検証] `src/runtime/shaders/wgsl/common.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/common.wgsl`（32行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1856 [低][WGSL][検証] `src/runtime/shaders/wgsl/dequant.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/dequant.wgsl`（29行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1857 [低][WGSL][検証] `src/runtime/shaders/wgsl/dp4a.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/dp4a.wgsl`（42行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1858 [低][WGSL][検証] `src/runtime/shaders/wgsl/ergo_moe.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/ergo_moe.wgsl`（77行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1859 [低][WGSL][検証] `src/runtime/shaders/wgsl/ergo_residual.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/ergo_residual.wgsl`（42行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1860 [低][WGSL][検証] `src/runtime/shaders/wgsl/gated_residual.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/gated_residual.wgsl`（29行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1861 [低][WGSL][検証] `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl`（98行・履歴2コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1862 [低][WGSL][検証] `src/runtime/shaders/wgsl/llama4_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/llama4_attn.wgsl`（81行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1863 [低][WGSL][検証] `src/runtime/shaders/wgsl/mla_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/mla_attn.wgsl`（64行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1864 [低][WGSL][検証] `src/runtime/shaders/wgsl/moe.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/moe.wgsl`（83行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1865 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/mxfp4.wgsl`（61行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1866 [低][WGSL][検証] `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/mxfp4_matmul.wgsl`（64行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1867 [低][WGSL][検証] `src/runtime/shaders/wgsl/quantize.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/quantize.wgsl`（23行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1868 [低][WGSL][検証] `src/runtime/shaders/wgsl/rmsnorm.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/rmsnorm.wgsl`（23行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1869 [低][WGSL][検証] `src/runtime/shaders/wgsl/rope.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/rope.wgsl`（14行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1870 [低][WGSL][検証] `src/runtime/shaders/wgsl/sparse_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/sparse_attn.wgsl`（32行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1871 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/subgroup.wgsl`（32行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1872 [低][WGSL][検証] `src/runtime/shaders/wgsl/subgroup_fallback.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/subgroup_fallback.wgsl`（50行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1873 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_attn.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/vit_attn.wgsl`（47行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1874 [低][WGSL][検証] `src/runtime/shaders/wgsl/vit_patch_embed.wgsl` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl/vit_patch_embed.wgsl`（34行・履歴1コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1875 [低][WebGPU][検証] `src/runtime/shaders/wgsl-bundle.ts` の `naga`・Dawn 互換性監査および境界次元・数値精度・バッファ解放テスト強化 — 状態: **未着手**
- 背景: `src/runtime/shaders/wgsl-bundle.ts`（25行・履歴12コミット）について 端数次元・f16 上限・バインドレイアウト整合・エラー処理を検証する。

### T1876 [高][WebGPU][WGSL] 全 `.wgsl` モジュールに対する uniform 構造体 16 バイトアライメント（std140 準拠）自動静的検査追加 — 状態: **未着手**
- 背景: uniform パディングずれによる GPU 誤読込をビルド時に検出する。

### T1877 [高][WebGPU][WGSL] 全生成シェーダのストレージバッファ読み書きエイリアシング（同一バッファの `read` + `read_write` 同時バインド）禁止自動検査 — 状態: **未着手**
- 背景: WebGPU バリデーションエラーの典型原因を事前遮断する。

### T1878 [高][WebGPU][安定性] Apple GPU（Metal / Safari）特有の 32-bit 整数乗算・ワークグループサイズ上限（256/512）適合監査 — 状態: **未着手**
- 背景: iPhone / macOS Safari でのパイプライン失敗を防ぐ。

### T1879 [高][WebGPU][安定性] Android Arm Mali GPU（Xiaomi 13T Pro）での `subgroups` / `f16` / `dp4a` 機能組合せ全パス数値一致検証 — 状態: **未着手**
- 背景: 最優先 Android ターゲットでの GPU 出力崩れを防ぐ。

### T1880 [高][WebGPU][安定性] Android Qualcomm Adreno GPU でのシェーダコンパイル時間スパイク・バッファオフセット 256B 整列遵守監査 — 状態: **未着手**
- 背景: 主要 Android GPU 群での互換性を広げる。

### T1881 [高][WebGPU][安定性] Windows Direct3D 12（FXC/DXC）における f32→f16 ゼロ方向丸め差とループ展開タイムアウト対策監査 — 状態: **未着手**
- 背景: Windows Chrome/Edge でのシェーダコンパイル遅延・誤差を防ぐ。

### T1882 [高][WebGPU][安定性] Linux Vulkan（Mesa RADV / ANV / NVIDIA）での `timestamp-query`・サブグループサイズ可変（32 vs 64）耐性検証 — 状態: **未着手**
- 背景: AMD Wave64 環境でのサブグループ前提バグを防ぐ。

### T1883 [中][WebGPU][性能] GPU 推論時の `commandEncoder` 1 ステップあたりの submit 回数・パス結合率の自動計測と回帰テスト — 状態: **未着手**
- 背景: 不要なレンダー/コンピュートパス分割によるオーバーヘッドを監視する。

### T1884 [中][WebGPU][性能] ステージングバッファ（`MAP_READ`）のダブルバッファリングによる GPU→CPU 読み戻し待機レイテンシ削減検討 — 状態: **未着手**
- 背景: ログ・サンプリング読み戻しのストールを減らす。

### T1885 [中][WebGPU][WGSL] WGSL 内の `workgroupBarrier()` が非一様制御フロー（uniformity violation）に置かれないことの `naga` 厳格検査確認 — 状態: **未着手**
- 背景: Dawn/Tint が厳格に拒否する uniformity 違反をゼロに保つ。

### T1886 [中][WebGPU][WGSL] WGSL 配列インデックス境界チェック（`arrayLength` 比較）の全カーネル横断監査 — 状態: **未着手**
- 背景: GPU ドライバ依存の Out-of-bounds 異常値・ハングを防ぐ。

### T1887 [中][WebGPU][WGSL] `subgroupShuffle` / `subgroupAdd` / `subgroupMax` 使用箇所の非アクティブレーン（マスク）処理正当性検証 — 状態: **未着手**
- 背景: ワークグループ端数レーンでのゴミ値混入を防ぐ。

### T1888 [中][WebGPU][精度] GPU 側 Softmax / RoPE / RMSNorm における `0.0 / 0.0`・`-inf - (-inf)` NaN 発生経路の網羅テスト — 状態: **未着手**
- 背景: 特殊マスクやパディングトークンでの NaN 伝播を防ぐ。

### T1889 [中][WebGPU][性能] KV キャッシュ GPU バッファの段階的拡張（初期小容量 → 必要時倍増コピー）による短文チャット時 VRAM 節約検討 — 状態: **未着手**
- 背景: 最初から最大コンテキスト分を確保してモバイル VRAM を圧迫するのを避ける。

### T1890 [中][WebGPU][性能] WebGPU パイプラインキャッシュ（同一デバイス鍵内での `GPUComputePipeline` 再利用）のヒット率計測 — 状態: **未着手**
- 背景: モデル再ロード時のコンパイル待ちを削減する。

### T1891 [中][WebGPU][安定性] `navigator.gpu.requestAdapter()` が null または低電力アダプタのみ返す環境での安全な判定・案内テスト — 状態: **未着手**
- 背景: GPU 非搭載・無効化環境でのスムーズな CPU 移行を保証する。

### T1892 [中][WebGPU][安定性] 高負荷 GPU ディスパッチ分割（モバイル watchdog タイムアウト 2 秒回避のためのバッチ上限）検証 — 状態: **未着手**
- 背景: 長文プロンプト prefill 時のモバイル GPU リセットを防ぐ。

### T1893 [中][WebGPU][テスト] モック `GPUDevice`（`tests/fakes/gpu-model.ts`）にバインドグループ整合・バッファサイズ超過・解放後利用検出を追加 — 状態: **未着手**
- 背景: 実 GPU なしの高速テストで WebGPU 契約違反を検出する。

### T1894 [低][WebGPU][WGSL] WGSL コード生成時のインデント・行番号コメント付与による `naga`/Dawn エラー行特定の迅速化 — 状態: **未着手**
- 背景: 生成シェーダのデバッグ効率を上げる。

### T1895 [低][WebGPU][WGSL] 未使用の WGSL ヘルパ関数・未使用バインディング宣言を自動検出する静的チェック追加 — 状態: **未着手**
- 背景: シェーダコンパイル時間とバイナリサイズを削減する。

### T1896 [低][WebGPU][性能] GPU 側トークンサンプリング（argmax / top-k）有効時の 4B 読み戻し vs 全語彙 logits 読み戻しの速度差定量化 — 状態: **未着手**
- 背景: 高語彙モデルでの PCIe/メモリ帯域ボトルネックを可視化する。

### T1897 [低][WebGPU][精度] 量子化重みデクォンタイズシェーダ全種（int8 / int6 / Q4_K / Q6_K / ternary / binary / MXFP4）の単体数値一致表自動生成 — 状態: **未着手**
- 背景: 全量子化形式の GPU 精度を一望できるようにする。

### T1898 [低][WebGPU][安定性] WebGPU `device.destroy()` 呼び出し後の遅延コールバック・保留中 `mapAsync` の安全なキャンセル処理検証 — 状態: **未着手**
- 背景: 画面離脱・モデル切替時の `AbortError` 未捕捉を防ぐ。

### T1899 [低][WebGPU][WGSL] `src/runtime/shaders/wgsl-bundle.ts` の差分サイズ監視とビルド時自動チェックの高速化 — 状態: **未着手**
- 背景: WGSL モジュール増加に伴うビルド負荷を抑える。

### T1900 [低][WebGPU][ドキュメント] `docs/notes/adding/shaders.md` に `naga` 検証・`GPUPipelineLayout` 共有・ストレージポインタ禁止規約を追記 — 状態: **未着手**
- 背景: 今後のシェーダ追加で同じミスを繰り返さないようにする。

### T1901 [低][WASM][カーネル] `kernels/binary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/binary.ts`（22行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1902 [低][WASM][カーネル] `kernels/blocks/mxfp4.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/mxfp4.ts`（77行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1903 [低][WASM][カーネル] `kernels/blocks/row.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/row.ts`（77行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1904 [中][WASM][カーネル] `kernels/blocks/tile.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/tile.ts`（260行・履歴11コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1905 [低][WASM][カーネル] `kernels/blocks/token.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/token.ts`（177行・履歴8コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1906 [低][WASM][カーネル] `kernels/blocks/token_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/token_relaxed.ts`（8行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1907 [中][WASM][カーネル] `kernels/blocks/types.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks/types.ts`（378行・履歴10コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1908 [低][WASM][カーネル] `kernels/blocks.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks.ts`（14行・履歴6コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1909 [低][WASM][カーネル] `kernels/blocks_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/blocks_relaxed.ts`（7行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1910 [中][WASM][カーネル] `kernels/build.py` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/build.py`（288行・履歴16コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1911 [低][WASM][カーネル] `kernels/ceilings.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/ceilings.ts`（50行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1912 [低][WASM][カーネル] `kernels/ceilings_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/ceilings_relaxed.ts`（52行・履歴5コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1913 [中][WASM][カーネル] `kernels/kernel/activations.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/activations.ts`（221行・履歴9コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1914 [中][WASM][カーネル] `kernels/kernel/attention.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/attention.ts`（359行・履歴6コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1915 [低][WASM][カーネル] `kernels/kernel/halves.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/halves.ts`（124行・履歴9コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1916 [低][WASM][カーネル] `kernels/kernel/math.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/math.ts`（91行・履歴6コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1917 [中][WASM][カーネル] `kernels/kernel/matmul.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/matmul.ts`（354行・履歴18コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1918 [低][WASM][カーネル] `kernels/kernel/nextgen.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/nextgen.ts`（130行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1919 [中][WASM][カーネル] `kernels/kernel/quantize.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/quantize.ts`（260行・履歴7コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1920 [中][WASM][カーネル] `kernels/kernel/sample.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/sample.ts`（337行・履歴8コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1921 [中][WASM][カーネル] `kernels/kernel/stateful.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel/stateful.ts`（229行・履歴8コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1922 [高][WASM][カーネル] `kernels/kernel.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel.ts`（47行・履歴56コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1923 [中][WASM][カーネル] `kernels/kernel_relaxed.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/kernel_relaxed.ts`（20行・履歴21コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1924 [低][WASM][カーネル] `kernels/relaxed/dots.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/dots.ts`（11行・履歴3コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1925 [低][WASM][カーネル] `kernels/relaxed/int8.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/int8.ts`（166行・履歴3コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1926 [低][WASM][カーネル] `kernels/relaxed/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/signs.ts`（172行・履歴3コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1927 [低][WASM][カーネル] `kernels/relaxed/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/relaxed/six.ts`（39行・履歴2コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1928 [低][WASM][カーネル] `kernels/signs.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/signs.ts`（40行・履歴2コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1929 [低][WASM][カーネル] `kernels/six.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/six.ts`（31行・履歴8コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1930 [低][WASM][カーネル] `kernels/ternary.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/ternary.ts`（43行・履歴12コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1931 [低][WASM][カーネル] `kernels/wasm64.ts` の SIMD / Relaxed / WASM64 境界テスト・アライメント検証およびコードサイズ最適化 — 状態: **未着手**
- 背景: `kernels/wasm64.ts`（29行・履歴1コミット）について 非倍数次元・極端入力・サイズ予算・Python 参照値との誤差上限を検証する。

### T1932 [高][WASM][精度] WASM SIMD 量子化行列積（int8 対称）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: int8 対称 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1933 [高][WASM][精度] WASM SIMD 量子化行列積（int6 パック）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: int6 パック カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1934 [高][WASM][精度] WASM SIMD 量子化行列積（Q4_0）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q4_0 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1935 [高][WASM][精度] WASM SIMD 量子化行列積（Q4_1）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q4_1 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1936 [高][WASM][精度] WASM SIMD 量子化行列積（Q4_K）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q4_K カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1937 [高][WASM][精度] WASM SIMD 量子化行列積（Q5_0）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q5_0 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1938 [高][WASM][精度] WASM SIMD 量子化行列積（Q5_K）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q5_K カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1939 [高][WASM][精度] WASM SIMD 量子化行列積（Q6_K）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q6_K カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1940 [高][WASM][精度] WASM SIMD 量子化行列積（Q8_0）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Q8_0 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1941 [高][WASM][精度] WASM SIMD 量子化行列積（IQ1_S）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: IQ1_S カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1942 [高][WASM][精度] WASM SIMD 量子化行列積（IQ2_XXS）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: IQ2_XXS カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1943 [高][WASM][精度] WASM SIMD 量子化行列積（IQ3_XXS）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: IQ3_XXS カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1944 [高][WASM][精度] WASM SIMD 量子化行列積（IQ4_NL）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: IQ4_NL カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1945 [高][WASM][精度] WASM SIMD 量子化行列積（IQ4_XS）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: IQ4_XS カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1946 [高][WASM][精度] WASM SIMD 量子化行列積（Ternary 1.58-bit）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Ternary 1.58-bit カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1947 [高][WASM][精度] WASM SIMD 量子化行列積（Binary 1-bit）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: Binary 1-bit カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1948 [高][WASM][精度] WASM SIMD 量子化行列積（MXFP4 E2M1）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: MXFP4 E2M1 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1949 [高][WASM][精度] WASM SIMD 量子化行列積（FP16 原本）の非 16/32 倍数行・列サイズにおける端数処理と Python 参照完全一致テスト — 状態: **未着手**
- 背景: FP16 原本 カーネルの端数ループでのオフバイワンや未初期化メモリ読込を防止する。

### T1950 [中][WASM][性能] WASM Relaxed SIMD（`i8x16.relaxed_laneselect`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `i8x16.relaxed_laneselect` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1951 [中][WASM][性能] WASM Relaxed SIMD（`f32x4.relaxed_madd`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `f32x4.relaxed_madd` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1952 [中][WASM][性能] WASM Relaxed SIMD（`i32x4.relaxed_dot_i8x16_i7x16_add`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `i32x4.relaxed_dot_i8x16_i7x16_add` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1953 [中][WASM][性能] WASM Relaxed SIMD（`i16x8.relaxed_q15mulr_s`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `i16x8.relaxed_q15mulr_s` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1954 [中][WASM][性能] WASM Relaxed SIMD（`f32x4.relaxed_min/max`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `f32x4.relaxed_min/max` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1955 [中][WASM][性能] WASM Relaxed SIMD（`i8x16.relaxed_swizzle`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `i8x16.relaxed_swizzle` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1956 [中][WASM][性能] WASM Relaxed SIMD（`f32x4.relaxed_trunc`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `f32x4.relaxed_trunc` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1957 [中][WASM][性能] WASM Relaxed SIMD（`i32x4.relaxed_trunc_f32x4_s`）命令と標準 SIMD フォールバックの速度比・最大誤差計測ベンチマーク追加 — 状態: **未着手**
- 背景: `i32x4.relaxed_trunc_f32x4_s` の Relaxed SIMD 有無によるブラウザ間性能・精度差を定量化する。

### T1958 [高][WASM][WASM64] WASM64 `i64` ポインタ演算での `u32` 暗黙切り詰め（`>> 0` / `i32` キャスト）を静的検出するリントチェック追加 — 状態: **未着手**
- 背景: 4 GiB 超モデルでのみ発生する破壊的バグをコンパイル前に検出する。

### T1959 [高][WASM][WASM64] WASM64 `simdkernel_shared64.wasm` と `blockkernel_shared64.wasm` のマルチスレッド 5 GiB 仮想オフセット境界テスト — 状態: **未着手**
- 背景: 大型モデルでの並列アクセス安全性を保証する。

### T1960 [高][WASM][安定性] WASM スレッドワーカーの `Atomics.waitAsync` 非対応環境での安全なフォールバック同期検証 — 状態: **未着手**
- 背景: ブラウザ差異による同期ハングを防ぐ。

### T1961 [中][WASM][性能] WASM 線形メモリの L1 キャッシュブロッキング（MR×NR レジスタタイリング）最適化の ARM64/x86_64 比較検証 — 状態: **未着手**
- 背景: CPU prefill スループットを引き上げる。

### T1962 [中][WASM][性能] WASM KV キャッシュ追記（K/V append + RoPE 適用）の融合カーネル化によるメモリアクセス削減検証 — 状態: **未着手**
- 背景: デコード時の細粒カーネル呼び出し回数を減らす。

### T1963 [中][WASM][性能] WASM GQA アテンションにおける KV ヘッド再利用（複数 Q ヘッドの同時計算）によるメモリ帯域削減検証 — 状態: **未着手**
- 背景: GQA モデルの CPU デコード速度を改善する。

### T1964 [中][WASM][性能] WASM SwiGLU / GeGLU ゲート積＋活性化の 1 パス融合カーネル精度・速度ベンチマーク — 状態: **未着手**
- 背景: FFN 中間バッファの往復帯域を削減する。

### T1965 [中][WASM][性能] WASM RMSNorm + 量子化（f32→int8）融合カーネルによる活性量子化オーバーヘッド削減検討 — 状態: **未着手**
- 背景: 毎層の正規化＋量子化を 1 パスに統合する。

### T1966 [中][WASM][性能] WASM Embedding ルックアップの int8 / Q4_K / f16 直接デコード高速化 — 状態: **未着手**
- 背景: 巨大語彙モデルでの埋め込み取得コストを下げる。

### T1967 [中][WASM][性能] WASM LM Head 語彙射影（150K〜256K 語彙）のマルチスレッド行分割バランス最適化 — 状態: **未着手**
- 背景: 最終層射影の負荷偏りをなくす。

### T1968 [中][WASM][精度] WASM Softmax オンライン 2-pass vs 3-pass の最大誤差と 16K 長文での数値安定性比較 — 状態: **未着手**
- 背景: 長文アテンションでのアンダーフロー/オーバーフローを防ぐ。

### T1969 [中][WASM][精度] WASM LayerNorm（GPT-2 / StableLM 系）の平均・分散計算における Welford / 2-pass 数値安定性検証 — 状態: **未着手**
- 背景: 大きなバイアス値を持つ層での桁落ちを防ぐ。

### T1970 [中][WASM][精度] WASM Conv1d（LFM2 / Qwen3.5）の状態シフト・パディング境界テスト拡充 — 状態: **未着手**
- 背景: 畳み込み状態更新のオフバイワンを防ぐ。

### T1971 [中][WASM][精度] WASM Gated DeltaNet 状態行列更新の数値発散防止と Python 参照一致テスト — 状態: **未着手**
- 背景: ハイブリッドモデル長文生成の安定性を保証する。

### T1972 [中][WASM][精度] WASM RWKV-7 WKV 状態更新の減衰係数極端値（0 / 1 近傍）における精度・NaN 防止テスト — 状態: **未着手**
- 背景: 定数メモリ RNN の長期安定性を担保する。

### T1973 [中][WASM][精度] WASM MoE ルーター Softmax + Top-K 選択のタイブレーク順序と重み再正規化検証 — 状態: **未着手**
- 背景: CPU/GPU 間のエキスパート選択一致を保証する。

### T1974 [中][WASM][精度] WASM MLA（Multi-head Latent Attention）低ランク射影のワークバッファ境界検証 — 状態: **未着手**
- 背景: DeepSeek 系モデルの CPU 動作信頼性を高める。

### T1975 [中][WASM][精度] WASM iRoPE / Chunked Attention のチャンク境界マスクと位置オフセット検証 — 状態: **未着手**
- 背景: Llama 4 CPU 推論の正確性を担保する。

### T1976 [中][WASM][ビルド] AssemblyScript コンパイラ最新化時の生成バイナリサイズ・速度・出力一致自動検証手順整備 — 状態: **未着手**
- 背景: 依存非固定方針のもとでコンパイラ更新回帰を即検知する。

### T1977 [中][WASM][ビルド] `wasm-opt` パス（`--enable-simd`, `--enable-relaxed-simd`, `--enable-memory64`, `--enable-threads`）の機能フラグ整合チェック強化 — 状態: **未着手**
- 背景: フラグ欠落によるブラウザ読込失敗を防ぐ。

### T1978 [中][WASM][ビルド] WASM バイナリのカスタムセクション（name / sourceMappingURL）本番除去確認によるサイズ削減 — 状態: **未着手**
- 背景: 不要デバッグ情報の本番混入を防ぐ。

### T1979 [中][WASM][テスト] WASM カーネル全エクスポートに対するゼロ長（`n=0`）・1 要素（`n=1`）入力クラッシュ防止ファズテスト — 状態: **未着手**
- 背景: 極小入力での無限ループや負のカウンタ暴走を防ぐ。

### T1980 [中][WASM][テスト] WASM カーネルの入力バッファと出力バッファが重複（in-place）する呼び出しの安全性監査 — 状態: **未着手**
- 背景: エイリアシングによる破壊的上書きを防ぐ。

### T1981 [低][WASM][性能] WASM カーネル内での 64-bit 整数除算・剰余のシフト/ビットマスク置換によるループ高速化棚卸し — 状態: **未着手**
- 背景: ホットループ内の重い除算命令を排除する。

### T1982 [低][WASM][性能] WASM `memory.copy` / `memory.fill` バルクメモリ命令の有効化確認とクリア処理高速化 — 状態: **未着手**
- 背景: KV キャッシュやワーク領域初期化を高速化する。

### T1983 [低][WASM][性能] WASM SIMD ロード/ストアのアライメントヒント明示化による ARM NEON / x86 AVX 翻訳効率向上検証 — 状態: **未着手**
- 背景: ブラウザ JIT（V8 TurboFan / SpiderMonkey / JavaScriptCore）の生成コード品質を高める。

### T1984 [低][WASM][テスト] Chrome V8 / Firefox SpiderMonkey / Safari JSC の 3 エンジン間での WASM SIMD 演算結果ビット一致度計測 — 状態: **未着手**
- 背景: エンジン差による微細ドリフトを把握する。

### T1985 [低][WASM][テスト] ネイティブ `simdkernel.so` と WASM `simdkernel_plain.wasm` の全関数出力一致回帰テスト — 状態: **未着手**
- 背景: ローカル Python 高速テストとブラウザ本番 WASM の乖離を防ぐ。

### T1986 [低][WASM][メモリ] WASM スクラッチパッド（一時領域）のオフセット重なり検出アサーション（デバッグビルド用）追加 — 状態: **未着手**
- 背景: メモリレイアウト計算ミスを即座に検出できるようにする。

### T1987 [低][WASM][メモリ] WASM スレッド毎ローカルバッファ（TLS 相当）のキャッシュライン偽共有（64B パディング）対策検証 — 状態: **未着手**
- 背景: マルチスレッド推論でのスケーラビリティ低下を防ぐ。

### T1988 [低][WASM][性能] WASM `ceilings` 計測の L1/L2/L3/DRAM 階層別帯域カーブ出力追加 — 状態: **未着手**
- 背景: 端末のキャッシュ階層特性を `/benchmark/` で可視化する。

### T1989 [低][WASM][保守] AssemblyScript ソースの共通型・定数ヘッダ整理と重複ヘルパ削減 — 状態: **未着手**
- 背景: 31 カーネルファイルの保守性を高める。

### T1990 [低][WASM][テスト] WASM カーネル単体ベンチマークの回帰しきい値（前回比 -15% 警告）設定 — 状態: **未着手**
- 背景: 無意識の速度劣化をローカル・CI で検知する。

### T1991 [低][WASM][安定性] WASM `WebAssembly.instantiateStreaming` 失敗時（MIME タイプ不備サーバ）の `ArrayBuffer` フォールバック検証 — 状態: **未着手**
- 背景: ローカル簡易 HTTP サーバ等でも確実に起動できるようにする。

### T1992 [低][WASM][性能] WASM 量子化デコードテーブル（ルックアップ表）の静的データ領域配置最適化とキャッシュ局所性確認 — 状態: **未着手**
- 背景: IQ 系テーブル参照のキャッシュミスを減らす。

### T1993 [低][WASM][精度] WASM サンプリングの極小温度（`temperature = 1e-6`）時のオーバーフロー回避（greedy 切替）検証 — 状態: **未着手**
- 背景: 極低温設定での NaN 出力を防ぐ。

### T1994 [低][WASM][精度] WASM サンプリングの全トークン `-Infinity` マスク（文法制約矛盾）時の安全フォールバック検証 — 状態: **未着手**
- 背景: 異常制約下でも無限ループやクラッシュを起こさないようにする。

### T1995 [低][WASM][性能] WASM プロンプト事前充填のバッチサイズ（16 / 32 / 64）別 ARM64・x86_64 速度プロファイル更新 — 状態: **未着手**
- 背景: 最適ブロックサイズ設定の根拠を最新化する。

### T1996 [低][WASM][ビルド] `kernels/build.py` の並列ビルド対応によるローカル全 21 バイナリ再生成時間短縮 — 状態: **未着手**
- 背景: カーネル開発時のビルド待ち時間を削る。

### T1997 [低][WASM][テスト] WASM メモリ確保失敗時の JS 側クリーンアップと再試行可能性（別小型モデルへの切替）テスト — 状態: **未着手**
- 背景: 1 度の OOM 後にタブ全体が壊れないことを保証する。

### T1998 [低][WASM][保守] `tests/kernels/` と `tests/kernels-browser/` の重複テストケース整理と網羅表作成 — 状態: **未着手**
- 背景: テスト保守コストを下げる。

### T1999 [低][WASM][ドキュメント] `docs/notes/adding/kernel.md` に WASM64・`wasm-opt` 予算・Relaxed SIMD 対称テスト手順を追記 — 状態: **未着手**
- 背景: 新カーネル追加ガイドを最新化する。

### T2000 [低][WASM][検証] 全 21 WASM バイナリの `wasm-validate`（wabt / wasm-tools）完全準拠チェックを CI に追加 — 状態: **未着手**
- 背景: 仕様違反バイナリの生成を確実に防ぐ。

### T2001 [中][UI][保守] `src/page/address.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/address.ts`（63行・履歴16コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2002 [低][UI][保守] `src/page/answer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/answer.ts`（60行・履歴11コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2003 [低][UI][保守] `src/page/asr-panel.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/asr-panel.ts`（198行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2004 [中][UI][保守] `src/page/audio.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/audio.ts`（334行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2005 [中][UI][保守] `src/page/branches.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/branches.ts`（325行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2006 [高][UI][保守] `src/page/checkpoint-transfer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/checkpoint-transfer.ts`（581行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2007 [中][UI][保守] `src/page/choose.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/choose.ts`（225行・履歴36コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2008 [低][UI][保守] `src/page/choosing.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/choosing.ts`（47行・履歴6コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2009 [低][UI][保守] `src/page/code-interpreter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/code-interpreter.ts`（157行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2010 [低][UI][保守] `src/page/compare.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/compare.ts`（198行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2011 [中][UI][保守] `src/page/components/HistoryDrawer.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/HistoryDrawer.tsx`（266行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2012 [低][UI][保守] `src/page/components/ModelCard.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/ModelCard.tsx`（176行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2013 [低][UI][保守] `src/page/components/ModelDetails.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/ModelDetails.tsx`（144行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2014 [高][UI][保守] `src/page/components/ModelPicker.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/ModelPicker.tsx`（508行・履歴15コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2015 [中][UI][保守] `src/page/components/ModelPickerFilters.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/ModelPickerFilters.tsx`（264行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2016 [低][UI][保守] `src/page/components/OfflineBanner.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/OfflineBanner.tsx`（54行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2017 [低][UI][保守] `src/page/components/StatusIndicator.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/components/StatusIndicator.tsx`（20行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2018 [中][UI][保守] `src/page/composer.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/composer.ts`（100行・履歴22コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2019 [低][UI][保守] `src/page/context-meter.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/context-meter.ts`（80行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2020 [中][UI][保守] `src/page/decide-runtime.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/decide-runtime.ts`（315行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2021 [低][UI][保守] `src/page/decide.tsx` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/decide.tsx`（0行・履歴7コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2022 [低][UI][保守] `src/page/diagnostics.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/diagnostics.ts`（154行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2023 [低][UI][保守] `src/page/dom.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/dom.ts`（30行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2024 [中][UI][保守] `src/page/draw.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/draw.ts`（271行・履歴26コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2025 [中][UI][保守] `src/page/embed-bridge.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/embed-bridge.ts`（314行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2026 [中][UI][保守] `src/page/embed-element.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/embed-element.ts`（371行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2027 [低][UI][保守] `src/page/fields.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/fields.ts`（115行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2028 [低][UI][保守] `src/page/first.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/first.ts`（27行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2029 [中][UI][保守] `src/page/folder.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/folder.ts`（75行・履歴16コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2030 [低][UI][保守] `src/page/heard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/heard.ts`（14行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2031 [低][UI][保守] `src/page/hf-mirror.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/hf-mirror.ts`（172行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2032 [中][UI][保守] `src/page/history.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/history.ts`（496行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2033 [中][UI][保守] `src/page/i18n.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/i18n.ts`（219行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2034 [高][UI][保守] `src/page/image.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/image.ts`（666行・履歴4コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2035 [低][UI][保守] `src/page/isolation.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/isolation.ts`（102行・履歴11コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2036 [低][UI][保守] `src/page/lines.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/lines.ts`（91行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2037 [中][UI][保守] `src/page/list.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/list.ts`（217行・履歴31コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2038 [低][UI][保守] `src/page/local-loader.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/local-loader.ts`（178行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2039 [低][UI][保守] `src/page/lora.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/lora.ts`（147行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2040 [中][UI][保守] `src/page/main.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/main.ts`（67行・履歴22コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2041 [低][UI][保守] `src/page/markdown-enhance.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/markdown-enhance.ts`（178行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2042 [低][UI][保守] `src/page/markdown.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/markdown.ts`（76行・履歴8コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2043 [中][UI][保守] `src/page/mobile-ui.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/mobile-ui.ts`（248行・履歴4コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2044 [中][UI][保守] `src/page/model.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/model.ts`（113行・履歴18コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2045 [低][UI][保守] `src/page/multitab-locks.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/multitab-locks.ts`（164行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2046 [中][UI][保守] `src/page/multitab-sync.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/multitab-sync.ts`（280行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2047 [低][UI][保守] `src/page/offline.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/offline.ts`（63行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2048 [中][UI][保守] `src/page/openai-client.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/openai-client.ts`（423行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2049 [低][UI][保守] `src/page/opening.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/opening.ts`（10行・履歴6コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2050 [中][UI][保守] `src/page/opfs-repair.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/opfs-repair.ts`（283行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2051 [低][UI][保守] `src/page/parameters.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/parameters.ts`（80行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2052 [低][UI][保守] `src/page/persistence.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/persistence.ts`（111行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2053 [低][UI][保守] `src/page/picker-state.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/picker-state.ts`（86行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2054 [中][UI][保守] `src/page/presets.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/presets.ts`（426行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2055 [中][UI][保守] `src/page/rag-panel.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/rag-panel.ts`（379行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2056 [高][UI][保守] `src/page/receiver.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/receiver.ts`（302行・履歴48コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2057 [低][UI][保守] `src/page/recovery.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/recovery.ts`（47行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2058 [低][UI][保守] `src/page/remaining.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/remaining.ts`（42行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2059 [中][UI][保守] `src/page/remembered.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/remembered.ts`（110行・履歴16コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2060 [中][UI][保守] `src/page/repository.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/repository.ts`（240行・履歴20コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2061 [中][UI][保守] `src/page/settings.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/settings.ts`（166行・履歴20コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2062 [低][UI][保守] `src/page/shiki-langs.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/shiki-langs.ts`（27行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2063 [低][UI][保守] `src/page/shortcuts.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/shortcuts.ts`（196行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2064 [低][UI][保守] `src/page/store.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/store.ts`（9行・履歴5コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2065 [中][UI][保守] `src/page/structured-doc.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/structured-doc.ts`（341行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2066 [中][UI][保守] `src/page/support-report.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/support-report.ts`（342行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2067 [低][UI][保守] `src/page/target.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/target.ts`（55行・履歴4コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2068 [低][UI][保守] `src/page/thermal-badge.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/thermal-badge.ts`（34行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2069 [低][UI][保守] `src/page/thought.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/thought.ts`（54行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2070 [低][UI][保守] `src/page/tool-card.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/tool-card.ts`（75行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2071 [低][UI][保守] `src/page/translating.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/translating.ts`（94行・履歴9コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2072 [中][UI][保守] `src/page/voice.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/voice.ts`（355行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2073 [低][UI][保守] `src/page/wake-guard.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/page/wake-guard.ts`（134行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2074 [中][カタログ][保守] `src/models/builders.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/builders.ts`（369行・履歴29コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2075 [低][カタログ][保守] `src/models/catalog.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/catalog.ts`（65行・履歴2コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2076 [低][カタログ][保守] `src/models/filled.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/filled.ts`（35行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2077 [中][カタログ][保守] `src/models/formats.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/formats.ts`（347行・履歴30コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2078 [高][カタログ][保守] `src/models/licenses.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/licenses.ts`（6行・履歴59コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2079 [低][カタログ][保守] `src/models/listed.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/listed.ts`（50行・履歴6コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2080 [中][カタログ][保守] `src/models/memory.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/memory.ts`（152行・履歴16コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2081 [高][カタログ][保守] `src/models/picker-meta.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/picker-meta.ts`（565行・履歴10コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2082 [低][カタログ][保守] `src/models/sampling.ts` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/models/sampling.ts`（51行・履歴8コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2083 [低][CSS][保守] `src/styles/benchmark.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/benchmark.css`（68行・履歴3コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2084 [高][CSS][保守] `src/styles/chat.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/chat.css`（976行・履歴23コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2085 [低][CSS][保守] `src/styles/decide.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/decide.css`（52行・履歴4コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2086 [中][CSS][保守] `src/styles/picker/cards.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker/cards.css`（206行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2087 [低][CSS][保守] `src/styles/picker/detail.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker/detail.css`（171行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2088 [中][CSS][保守] `src/styles/picker/filters.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker/filters.css`（277行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2089 [中][CSS][保守] `src/styles/picker/modal.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker/modal.css`（257行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2090 [低][CSS][保守] `src/styles/picker.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/picker.css`（6行・履歴12コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2091 [低][CSS][保守] `src/styles/tokens.css` のモバイル狭小幅互換・遅延ロード境界・契約テストおよび i18n/a11y 監査 — 状態: **未着手**
- 背景: `src/styles/tokens.css`（39行・履歴1コミット）について 375px 幅レイアウト・初期バンドル影響・アクセシビリティ・日英翻訳漏れを点検する。

### T2092 [高][UI][モバイル] iPhone SE / Android 狭小幅での長文ユーザー入力（10行超ペースト）時における `#prompt` 最大高さキャップと内部スクロール検証 — 状態: **未着手**
- 背景: 長文貼り付けでコンポーザーが画面全体を覆う不具合を防ぐ。

### T2093 [高][UI][モバイル] コンポーザー送信後のテキストエリア高さ自動リセットとモバイルキーボード維持/収納挙動の最適化 — 状態: **未着手**
- 背景: 連続チャット時の入力テンポを改善する。

### T2094 [高][UI][バンドル] 初期ロード時のクリティカルパス JS/CSS 合計を Slow 4G（1.6 Mbps / 150ms RTT）で TTI < 2.0s に収める計測ゲート追加 — 状態: **未着手**
- 背景: モバイル回線での初回表示体感を数値で守る。

### T2095 [中][UI][UX] 空の送信・空白のみ送信のガードと Shift+Enter 改行 / Cmd+Enter 送信のデスクトップ・モバイル挙動統一テスト — 状態: **未着手**
- 背景: 誤送信や意図しない改行動作を防ぐ。

### T2096 [中][UI][UX] モデルダウンロード・ロード中に別モデルへ切り替えた際の旧プログレスバー即時破棄と新ロードクリーン開始テスト — 状態: **未着手**
- 背景: ロード中切替による進捗表示混線を防ぐ。

### T2097 [中][UI][UX] チャット応答のコードブロック言語ラベル表示・行番号トグル・長い 1 行の折り返し切替オプション検討 — 状態: **未着手**
- 背景: コード閲覧体験を高める。

### T2098 [中][UI][a11y] 全アイコン専用ボタン（設定・添付・マイク・送信・履歴・閉じる）の `aria-label` とツールチップの日英整合監査 — 状態: **未着手**
- 背景: アイコンの意味が視覚・支援技術双方で確実に伝わるようにする。

### T2099 [低][UI][UX] チャット画面のフォントサイズ拡大/縮小（システム文字サイズ 200% ズーム）時のレイアウト破綻ゼロ検証 — 状態: **未着手**
- 背景: WCAG テキストリサイズ基準を満たす。

### T2100 [低][UI][テスト] 全 UI コンポーネント（Preact TSX 7 ファイル）の単体レンダリング・イベント契約テスト拡充 — 状態: **未着手**
- 背景: TSX 改修時の DOM 退行を高速検知する。

### T2101 [中][品質][例外] `src/benchmark/isolation.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/benchmark/isolation.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2102 [中][品質][例外] `src/benchmark/memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/benchmark/memory.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2103 [中][品質][例外] `src/benchmark/model.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/benchmark/model.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2104 [中][品質][例外] `src/benchmark/page-memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/benchmark/page-memory.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2105 [中][品質][例外] `src/benchmark/run.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/benchmark/run.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2106 [中][品質][例外] `src/benchmark/wake.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/benchmark/wake.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2107 [中][品質][例外] `src/page/draw.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/draw.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2108 [中][品質][例外] `src/page/embed-bridge.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/embed-bridge.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2109 [中][品質][例外] `src/page/hf-mirror.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/hf-mirror.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2110 [中][品質][例外] `src/page/i18n.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/i18n.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2111 [中][品質][例外] `src/page/image.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/image.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2112 [中][品質][例外] `src/page/isolation.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/isolation.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2113 [中][品質][例外] `src/page/list.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/list.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2114 [中][品質][例外] `src/page/main.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/main.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2115 [中][品質][例外] `src/page/multitab-sync.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/multitab-sync.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2116 [中][品質][例外] `src/page/presets.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/presets.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2117 [中][品質][例外] `src/page/remembered.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/remembered.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2118 [中][品質][例外] `src/page/structured-doc.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/structured-doc.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2119 [中][品質][例外] `src/page/support-report.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/support-report.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2120 [中][品質][例外] `src/page/tool-card.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/tool-card.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2121 [中][品質][例外] `src/page/voice.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/voice.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2122 [中][品質][例外] `src/page/wake-guard.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/page/wake-guard.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2123 [中][品質][例外] `src/runtime/benchmark/gpu/device.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/benchmark/gpu/device.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2124 [中][品質][例外] `src/runtime/benchmark/memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/benchmark/memory.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2125 [中][品質][例外] `src/runtime/benchmark/sections.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/benchmark/sections.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2126 [中][品質][例外] `src/runtime/benchmark/storage.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/benchmark/storage.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2127 [中][品質][例外] `src/runtime/failure.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/failure.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2128 [中][品質][例外] `src/runtime/forward.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/forward.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2129 [中][品質][例外] `src/runtime/forward/memory.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/forward/memory.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2130 [中][品質][例外] `src/runtime/forward/threads.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/forward/threads.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2131 [中][品質][例外] `src/runtime/gpu/pipeline-cache.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/gpu/pipeline-cache.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2132 [中][品質][例外] `src/runtime/kept/cache.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/kept/cache.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2133 [中][品質][例外] `src/runtime/kept/opfs.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/kept/opfs.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2134 [中][品質][例外] `src/runtime/schemas.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/schemas.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2135 [中][品質][例外] `src/runtime/updated.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/updated.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2136 [中][品質][例外] `src/runtime/worker.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2137 [中][品質][例外] `src/runtime/worker/alone.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/alone.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2138 [中][品質][例外] `src/runtime/worker/conduct.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/conduct.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2139 [中][品質][例外] `src/runtime/worker/convert.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/convert.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2140 [中][品質][例外] `src/runtime/worker/kv-snapshot.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/kv-snapshot.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2141 [中][品質][例外] `src/runtime/worker/load.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/load.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2142 [中][品質][例外] `src/runtime/worker/pool.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/pool.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2143 [中][品質][例外] `src/runtime/worker/pyodide.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/pyodide.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2144 [中][品質][例外] `src/runtime/worker/ranges.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/ranges.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2145 [中][品質][例外] `src/runtime/worker/runtime.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/runtime.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2146 [中][品質][例外] `src/runtime/worker/sources.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/sources.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2147 [中][品質][例外] `src/runtime/worker/translate.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/translate.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2148 [中][品質][例外] `src/runtime/worker/vision.ts` の `SILENT` 許容例外ブロック棚卸しと構造化警告（`told(error)`）または明示的エラーハンドリングへの移行 — 状態: **未着手**
- 背景: `tests/checks/silent-check.ts` に登録された `src/runtime/worker/vision.ts` の握りつぶし例外を監査し、障害原因の隠蔽を減らす。

### T2149 [高][品質][型安全] `src/runtime/forward/engine.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/forward/engine.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2150 [高][品質][型安全] `src/runtime/forward/gpuside.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/forward/gpuside.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2151 [高][品質][型安全] `src/runtime/forward/alone.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/forward/alone.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2152 [高][品質][型安全] `src/runtime/forward/memory.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/forward/memory.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2153 [高][品質][型安全] `src/runtime/gpu/device.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/gpu/device.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2154 [高][品質][型安全] `src/runtime/gpu/block.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/gpu/block.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2155 [高][品質][型安全] `src/runtime/gpu/weights.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/gpu/weights.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2156 [高][品質][型安全] `src/runtime/gpu/tokens.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/gpu/tokens.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2157 [高][品質][型安全] `src/runtime/gpu/tokenforms.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/gpu/tokenforms.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2158 [高][品質][型安全] `src/runtime/gpu/vision.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/gpu/vision.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2159 [高][品質][型安全] `src/runtime/worker/runtime.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/worker/runtime.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2160 [高][品質][型安全] `src/runtime/worker/weights.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/worker/weights.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2161 [高][品質][型安全] `src/runtime/worker/convert.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/worker/convert.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2162 [高][品質][型安全] `src/runtime/jobs.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/jobs.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2163 [高][品質][型安全] `src/runtime/kept/opfs.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/kept/opfs.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2164 [高][品質][型安全] `src/runtime/shaders.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/shaders.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2165 [高][品質][型安全] `src/runtime/shaders/steps.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/shaders/steps.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2166 [高][品質][型安全] `src/runtime/shaders/sample.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/shaders/sample.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2167 [高][品質][型安全] `src/runtime/shaders/superblocks.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/shaders/superblocks.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2168 [高][品質][型安全] `src/runtime/benchmark/sections.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/benchmark/sections.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2169 [高][品質][型安全] `src/runtime/benchmark/nextgen.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/benchmark/nextgen.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2170 [高][品質][型安全] `src/runtime/benchmark/gpu/device.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/device.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2171 [高][品質][型安全] `src/page/main.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/main.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2172 [高][品質][型安全] `src/page/receiver.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/receiver.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2173 [高][品質][型安全] `src/page/image.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/image.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2174 [高][品質][型安全] `src/page/checkpoint-transfer.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/checkpoint-transfer.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2175 [高][品質][型安全] `src/page/settings.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/settings.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2176 [高][品質][型安全] `src/page/mobile-ui.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/mobile-ui.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2177 [高][品質][型安全] `src/page/rag-panel.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/rag-panel.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2178 [高][品質][型安全] `src/page/audio.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/audio.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2179 [高][品質][型安全] `src/page/branches.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/branches.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2180 [高][品質][型安全] `src/page/history.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/history.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2181 [高][品質][型安全] `src/page/compare.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/compare.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2182 [高][品質][型安全] `src/page/code-interpreter.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/code-interpreter.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2183 [高][品質][型安全] `src/page/decide.tsx` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/decide.tsx` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2184 [高][品質][型安全] `src/page/embed-bridge.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/embed-bridge.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2185 [高][品質][型安全] `src/page/openai-client.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/openai-client.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2186 [高][品質][型安全] `src/page/opfs-repair.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/opfs-repair.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2187 [高][品質][型安全] `src/page/local-loader.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/page/local-loader.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2188 [高][品質][型安全] `src/models/picker-meta.ts` 配下の `as T` キャストと `!` 非 null アサーションを型ガード・明示的検証へ置換 — 状態: **未着手**
- 背景: `src/models/picker-meta.ts` の安全でない型アサーションを削減し、`npm run types` の `CAST_MOST` 上限を段階的に引き下げる。

### T2189 [中][品質][型安全] `tests/types.ts` の `CAST_MOST` しきい値を 59 → 45 → 30 へ段階ラチェット引き下げ — 状態: **未着手**
- 背景: 一度削減したキャストが再増加しないよう CI で固定する。

### T2190 [中][品質][型安全] `tests/types.ts` の非 null アサーション `!` 上限ラチェット（現在 47）を新設し段階削減 — 状態: **未着手**
- 背景: 実行時 null 参照例外の温床を減らす。

### T2191 [中][品質][型安全] `src/runtime/contracts/` の全 Discriminated Union に対する `assertNever` 網羅性チェック導入 — 状態: **未着手**
- 背景: 新規メッセージ・ジョブ種別追加時の分岐漏れをコンパイルエラー化する。

### T2192 [中][品質][型安全] `JSON.parse` 呼び出し全箇所の戻り値を `unknown` として受け構造検証するガード徹底 — 状態: **未着手**
- 背景: 破損ストレージや外部応答での予期せぬ型崩れを防ぐ。

### T2193 [中][品質][静的解析] Python 側 `src/python/` の全関数における戻り値型・引数型注釈率 100% 達成と `pyright` strict 強化 — 状態: **未着手**
- 背景: Python 正本コードの型安全性をさらに引き上げる。

### T2194 [中][品質][静的解析] `tests/checks/silent-check.ts` の許容件数上限ラチェット導入（106 件からの段階削減） — 状態: **未着手**
- 背景: サイレント例外の再増殖を機械的に防ぐ。

### T2195 [低][品質][保守] 未使用の型定義・インターフェース・enum メンバーの自動検出と清掃 — 状態: **未着手**
- 背景: コードベースのノイズを減らす。

### T2196 [低][品質][保守] エラーコード定数表（`src/runtime/failure.ts`）と Python 側エラー種別の 1 対 1 対応テスト — 状態: **未着手**
- 背景: Python/TS 間のエラー分類ドリフトを防ぐ。

### T2197 [低][品質][保守] 浮動小数点比較での厳密等号（`===`）と `Number.isFinite` 欠落箇所の静的監査 — 状態: **未着手**
- 背景: NaN 伝播を見逃す比較バグを防ぐ。

### T2198 [低][品質][保守] `Object.fromEntries` / 動的キーアクセスに対するプロトタイプ汚染防御（`Object.hasOwn` / `Map` 化）監査 — 状態: **未着手**
- 背景: 外部 JSON / モデルメタデータ読込時の安全性を高める。

### T2199 [低][品質][保守] 正規表現のリテラル・事前コンパイル化によるホットパスでの再生成排除監査 — 状態: **未着手**
- 背景: ストリーミング処理中の不要 GC を抑える。

### T2200 [低][品質][保守] 全 `console.log` / `console.debug` 本番残存箇所の監査と診断ログレベル統一 — 状態: **未着手**
- 背景: 本番コンソールノイズを抑え重要警告を見やすくする。

### T2201 [中][履歴回収][検証] 過去タスク `T101`（[性能] Memory64 で 4GB を超えるモデルを載せる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T101.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2202 [中][履歴回収][検証] 過去タスク `T106`（[追加] Llama 3 系に対応する）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T106.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2203 [中][履歴回収][検証] 過去タスク `T111`（[運用] Pyodide と NumPy を Service Worker で保持して、2 回目以降とオフラインを…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T111.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2204 [中][履歴回収][検証] 過去タスク `T113`（[運用] iOS Safari では Service Worker（隔離）の下で Pyodide の NumPy …）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T113.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2205 [中][履歴回収][検証] 過去タスク `T115`（[性能] 32 ビットのメモリに残すか、使い回すかを、forward が実際に置くものから決める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T115.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2206 [中][履歴回収][検証] 過去タスク `T116`（[運用] 保存した変換の鍵に、ビット数と変換器の版を入れる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T116.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2207 [中][履歴回収][検証] 過去タスク `T117`（[運用] Service Worker の写しの 3 つの直し）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T117.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2208 [中][履歴回収][検証] 過去タスク `T118`（[運用] Pyodide の読み込みの期限を「進まない時間」で決める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T118.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2209 [中][履歴回収][検証] 過去タスク `T119`（[描画] レビューで出た画面の小さな直し）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T119.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2210 [中][履歴回収][検証] 過去タスク `T124`（[追加] qwen3 を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T124.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2211 [中][履歴回収][検証] 過去タスク `T125`（[追加] mistral を llama の別名として読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T125.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2212 [中][履歴回収][検証] 過去タスク `T127`（[追加] chat_template.jinja を読む、と selectattr）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T127.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2213 [中][履歴回収][検証] 過去タスク `T129`（[運用][変換] 取得と読み込みの境界の残り（2026-09-26 の Opus xhigh のレビューから））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T129.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2214 [中][履歴回収][検証] 過去タスク `T130`（[性能][CPU] 共有のメモリを断られたときも、KV が文脈の終わりまで入るようにする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T130.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2215 [中][履歴回収][検証] 過去タスク `T132`（[追加] 大きいモデル（3B 級と 7〜8B）を一覧に足す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T132.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2216 [中][履歴回収][検証] 過去タスク `T133`（[性能] 自動のビット数: 64 ビットのメモリのあるブラウザでは int8 のまま）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T133.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2217 [中][履歴回収][検証] 過去タスク `T134`（[計測][計測実行] 総合的なベンチマーク: CPU の計測と GPU の計測を 1 つに）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T134.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2218 [中][履歴回収][検証] 過去タスク `T136`（[性能][変換] Hugging Face などからの取得を速くする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T136.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2219 [中][履歴回収][検証] 過去タスク `T138`（[追加] 書式を本物に寄せる残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T138.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2220 [中][履歴回収][検証] 過去タスク `T143`（[追加][変換] `?hf=` の書式の特殊トークンと BOS を変換器で合わせる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T143.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2221 [中][履歴回収][検証] 過去タスク `T144`（[運用] T124・T138 のレビューの残り（試験・道具・エラーの文））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T144.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2222 [中][履歴回収][検証] 過去タスク `T152`（[性能][WebGPU] 生成を GPU に置く（端末で測って選ぶ））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T152.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2223 [中][履歴回収][検証] 過去タスク `T164`（[計測][計測実行] Python の側の費用と、本物の logits の sample）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T164.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2224 [中][履歴回収][検証] 過去タスク `T187`（[試験][WebGPU] gpu-check の logits と DP4A の線を、CPU の誤差でなく自分の目盛りで）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T187.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2225 [中][履歴回収][検証] 過去タスク `T210`（[性能][WebGPU] GPU だけのモデルの CPU の側を減らす）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T210.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2226 [中][履歴回収][検証] 過去タスク `T212`（[試験][変換] Qwen3 の safetensors の道の固定値を残す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T212.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2227 [中][履歴回収][検証] 過去タスク `T215`（[バグ][解析分割] SmolLM2 の語彙に無い 1 バイトの語片で encode が KeyError）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T215.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2228 [中][履歴回収][検証] 過去タスク `T216`（[バグ][解析分割] sentencepiece の正規化の残り 3 つ）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T216.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2229 [中][履歴回収][検証] 過去タスク `T217`（[運用][WebGPU] レビューを付けずに入れた WebGPU の変更をまとめて見る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T217.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2230 [中][履歴回収][検証] 過去タスク `T219`（[バグ][WebGPU] GPU の生成で有限でない logits を見つける）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T219.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2231 [中][履歴回収][検証] 過去タスク `T225`（[バグ][WebGPU] NVIDIA（Turing）で `/benchmark/` の層の検査が全部 WRONG）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T225.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2232 [中][履歴回収][検証] 過去タスク `T230`（[追加][Bonsai] 3 値の重み（PTQ1_0・PQ2_0）を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T230.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2233 [中][履歴回収][検証] 過去タスク `T234`（[文書][Bonsai] Bonsai 2 の結果を docs と gist に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T234.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2234 [中][履歴回収][検証] 過去タスク `T235`（[追加][Bonsai] Ternary-Bonsai-1.7B を一覧に（PQ2_0 を int8 に広げる読み…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T235.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2235 [中][履歴回収][検証] 過去タスク `T243`（[バグ][CPU] CPU の float16 の読みが NaN を有限の数にする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T243.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2236 [中][履歴回収][検証] 過去タスク `T244`（[バグ][CPU] float16 のキャッシュは、CPU が自分で書いた NaN を ±65536 と読み戻す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T244.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2237 [中][履歴回収][検証] 過去タスク `T247`（[追加][モデル] Qwen3.5 のほかの大きさを一覧に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T247.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2238 [中][履歴回収][検証] 過去タスク `T249`（[追加][モデル] 日本語の軽いモデルと中くらいのモデルを一覧に（rinna GPT-2 xsmall・mediu…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T249.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2239 [中][履歴回収][検証] 過去タスク `T264`（[バグ][変換] 変換器が BOS を決定（`?hf=` の Qwen3 8B 系も `<|im_start|>`…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T264.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2240 [中][履歴回収][検証] 過去タスク `T268`（[バグ][遠隔試験] `preview.yml` の「Offline (T111)」が WebKit で落ちる不具…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T268.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2241 [中][履歴回収][検証] 過去タスク `T271`（[性能][Bonsai][WebGPU] 27B を GPU に載せる（T232 の段 2・Qwen3.5/Del…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T271.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2242 [中][履歴回収][検証] 過去タスク `T279`（[調査][Bonsai] Ternary Bonsai 1.7B をスマホで検証（484 MB））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T279.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2243 [中][履歴回収][検証] 過去タスク `T286`（[追加][Bonsai] 1-bit Bonsai 一族（1.7B・4B・8B・27B）を追加）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T286.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2244 [中][履歴回収][検証] 過去タスク `T291`（[追加][モデル] Qwen3.5 考える形項目の存続判断）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T291.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2245 [中][履歴回収][検証] 過去タスク `T296`（[性能][WebGPU] 1 トークン attention の選択形を記憶）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T296.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2246 [中][履歴回収][検証] 過去タスク `T299`（[バグ][変換] `convert()` 早期失敗時の OPFS 残存確認と `partialByte`/`par…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T299.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2247 [中][履歴回収][検証] 過去タスク `T301`（[描画][計測実行] /benchmark/ の Warnings の文面と残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T301.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2248 [中][履歴回収][検証] 過去タスク `T305`（[追加][解析分割] BOS もダミーの空白も置かないモデル（h2o-danube3 など））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T305.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2249 [中][履歴回収][検証] 過去タスク `T306`（[追加][変換] 古い並びの GPT-NeoX の GGUF を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T306.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2250 [中][履歴回収][検証] 過去タスク `T307`（[運用][変換] `gguf_check.py` に「原本は GGUF の bfloat16」の参照）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T307.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2251 [中][履歴回収][検証] 過去タスク `T308`（[整理][変換] 特殊トークンの後の空白を、変換器が normalizer から決める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T308.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2252 [中][履歴回収][検証] 過去タスク `T309`（[文書][変換] ページの「開けるモデル」の文と README に、足した形を書く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T309.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2253 [中][履歴回収][検証] 過去タスク `T329`（[追加][Gemma4] 層ごとの埋め込み（per-layer input））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T329.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2254 [中][履歴回収][検証] 過去タスク `T330`（[追加][Gemma4] KV の共有（後ろの層が前の層の K と V を使う））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T330.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2255 [中][履歴回収][検証] 過去タスク `T331`（[追加][Gemma4] 層の残り（v_norm・layer_scale・倍幅 FFN・広 head・propor…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T331.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2256 [中][履歴回収][検証] 過去タスク `T334`（[性能][Gemma4][WebGPU] Gemma 4 を GPU に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T334.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2257 [中][履歴回収][検証] 過去タスク `T336`（[追加][Neohorse][MLX] NeoHorse-Jev-4B（判断のモデル））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T336.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2258 [中][履歴回収][検証] 過去タスク `T345`（[バグ][遠隔試験] SmolLM2 135M Instruct の固定値が今の項目と合わない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T345.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2259 [中][履歴回収][検証] 過去タスク `T357`（[整理][遠隔試験] 試験基盤の共通化と道具の分割（網・作り物・GPU/参照/偽物/取得））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T357.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2260 [中][履歴回収][検証] 過去タスク `T359`（[整理][変換] 変換器・エンジンのアーキテクチャ分岐を 1 つの表に（Strategy / Registry））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T359.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2261 [中][履歴回収][検証] 過去タスク `T362`（[追加][Saluki][変換] K 量子化と i 量子化の読み手（10 種類 → float32））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T362.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2262 [中][履歴回収][検証] 過去タスク `T363`（[追加][Saluki][CPU] 詰め方のまま持つ dtype と、そこから掛けるカーネル）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T363.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2263 [中][履歴回収][検証] 過去タスク `T364`（[追加][Saluki] 一覧に入れて、参照と本番で確かめる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T364.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2264 [中][履歴回収][検証] 過去タスク `T366`（[整理][WebGPU] 端末の鍵を、関数の文でなく出来上がる WGSL の文から作る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T366.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2265 [中][履歴回収][検証] 過去タスク `T368`（[整理][その他] `.ts` にする（1 ファイルずつ））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T368.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2266 [中][履歴回収][検証] 過去タスク `T369`（[運用][変換] `CONVERTER` を上げる回: 待っている変換器の直しをまとめて）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T369.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2267 [中][履歴回収][検証] 過去タスク `T375`（[整理][その他] 抽象化（TypeScript の側）: エンジンのアーキテクチャごとの分岐を 1 つの表に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T375.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2268 [中][履歴回収][検証] 過去タスク `T378`（[整理][その他] 状態に持ち主を: 共有の入れ物をなくす）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T378.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2269 [中][履歴回収][検証] 過去タスク `T379`（[整理][WebGPU] シェーダの目録を 1 つに（端末の鍵・Worker・網が同じ一覧を読む））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T379.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2270 [中][履歴回収][検証] 過去タスク `T382`（[整理][WebGPU] GPU だけに置けない理由の文が事実と合わない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T382.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2271 [中][履歴回収][検証] 過去タスク `T394`（[速度][CPU] カーネルの標本抽出: 罰を 2 つ使うと直近の語の輪を毎ステップ 2 回写す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T394.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2272 [中][履歴回収][検証] 過去タスク `T395`（[バグ][CPU] 温度・top-p・繰り返しの罰の値を検査していない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T395.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2273 [中][履歴回収][検証] 過去タスク `T398`（[速度][CPU] GPU がステップを取らない間も、1 トークンごとに `tokenBlock` を読む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T398.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2274 [中][履歴回収][検証] 過去タスク `T400`（[バグ][変換] トークナイザの言うことで、変換器がまだ読んでいないもの）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T400.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2275 [中][履歴回収][検証] 過去タスク `T401`（[試験][変換] 変換の始まりを見る試験と道具が足りない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T401.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2276 [中][履歴回収][検証] 過去タスク `T403`（[バグ][変換] 変換が途中で失敗すると、保存用に開いた OPFS のハンドルが閉じられない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T403.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2277 [中][履歴回収][検証] 過去タスク `T407`（[整理][変換] `convert()` の後始末で `steps.return()` が投げると、後ろの `de…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T407.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2278 [中][履歴回収][検証] 過去タスク `T409`（[計測][遠隔試験] `tests/abba-convert.sh` の「± 標準誤差」は run の中のもので、…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T409.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2279 [中][履歴回収][検証] 過去タスク `T415`（[試験][変換] 段取りの試験に期限が無い）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T415.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2280 [中][履歴回収][検証] 過去タスク `T416`（[整理][文書] フォルダのボタンの説明（`src/pages/index.astro` の `title`）に候…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T416.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2281 [中][履歴回収][検証] 過去タスク `T419`（[整理][変換] 頭と一緒に届いた分でまだ使っていないもの・数えていないもの）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T419.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2282 [中][履歴回収][検証] 過去タスク `T42`（ブラウザの中で Hugging Face 形式を変換して動かす）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T42.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2283 [中][履歴回収][検証] 過去タスク `T422`（[整理][遠隔試験] `tests/conducting.mjs` の `converted()` がジェネレータ…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T422.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2284 [中][履歴回収][検証] 過去タスク `T423`（[整理][遠隔試験] `page_27b.py --broken tiled` と `reference_qwen…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T423.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2285 [中][履歴回収][検証] 過去タスク `T425`（[整理][遠隔試験] `tests/ci.mjs run A + B` は `--ref` を 1 つしか取らない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T425.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2286 [中][履歴回収][検証] 過去タスク `T427`（[整理][変換] フォルダの「ファイルが無い」の文をフォルダの言葉に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T427.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2287 [中][履歴回収][検証] 過去タスク `T433`（[整理][その他] 開発中の `npm run dev` は zip を始めに 1 回しか作らない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T433.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2288 [中][履歴回収][検証] 過去タスク `T439`（[整理][その他] 更新の後、古いページのモデルが黙って遅い道で動き続ける）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T439.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2289 [中][履歴回収][検証] 過去タスク `T441`（[整理][遠隔試験] Firefox のオフラインの試験が何も見ていない見込み、と `updated-in-bro…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T441.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2290 [中][履歴回収][検証] 過去タスク `T442`（[整理][その他] T367.4 の小さな気づき）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T442.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2291 [中][履歴回収][検証] 過去タスク `T446`（[バグ][計測実行] `/benchmark/` の Storage の節が Windows の Playwrig…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T446.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2292 [中][履歴回収][検証] 過去タスク `T447`（[整理][遠隔試験] `compare-engines` の側の偏りと、束ねた `helper` の速さの前後）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T447.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2293 [中][履歴回収][検証] 過去タスク `T449`（[整理][その他] T367.6 の気づき（`coi.js` の名残りと、見る CI の無さ））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T449.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2294 [中][履歴回収][検証] 過去タスク `T452`（[バグ][遠隔試験] `tests/page_ternary.sh` が項目の options なしで測る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T452.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2295 [中][履歴回収][検証] 過去タスク `T453`（[バグ][遠隔試験] `tests/write.mjs` が dtype に依らず「int8 N GB」と書く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T453.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2296 [中][履歴回収][検証] 過去タスク `T454`（[整理][CPU] float32 の `Llama` は `rope_scaling` を黙って読まない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T454.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2297 [中][履歴回収][検証] 過去タスク `T455`（[整理][WebGPU] GPU の側に時計が 2 つある）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T455.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2298 [中][履歴回収][検証] 過去タスク `T456`（[整理][WebGPU] `cpuStepEnded()` は始まりの無い終わりも時間を書く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T456.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2299 [中][履歴回収][検証] 過去タスク `T458`（[整理][遠隔試験] エンジンが GPU の側に言い忘れる壊し方は全部の組でしか落ちない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T458.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2300 [中][履歴回収][検証] 過去タスク `T461`（[バグ][その他] 組み立ての途中で投げた `Llama` が forward.js のエンジンを手放さない）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T461.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2301 [中][履歴回収][検証] 過去タスク `T474`（[整理][遠隔試験] 境目の型の残り: 読み手が読めない形の一覧、試験の計画、`index.astro` の `i…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T474.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2302 [中][履歴回収][検証] 過去タスク `T476`（[整理][その他] worker の `!` 106 個: 当てにしている状態を引数で受ける）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T476.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2303 [中][履歴回収][検証] 過去タスク `T477`（[整理][その他] forward の型の残り: `gpuStatus` の null、カーネルの署名、`!` 1…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T477.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2304 [中][履歴回収][検証] 過去タスク `T478`（[整理][WebGPU] シェーダの型の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T478.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2305 [中][履歴回収][検証] 過去タスク `T479`（[整理][WebGPU] GPU の Worker の型の残り: 嘘を言う型 2 つ、`!` 153 個）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T479.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2306 [中][履歴回収][検証] 過去タスク `T481`（[整理][遠隔試験] 構文木の比べを `tests/` に: 束の比べが通す違いを見る）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T481.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2307 [中][履歴回収][検証] 過去タスク `T487`（[整理][その他] T375.5 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T487.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2308 [中][履歴回収][検証] 過去タスク `T488`（[整理][WebGPU] T379 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T488.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2309 [中][履歴回収][検証] 過去タスク `T489`（[整理][その他] T380.1 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T489.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2310 [中][履歴回収][検証] 過去タスク `T491`（[整理][WebGPU] T380.3 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T491.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2311 [中][履歴回収][検証] 過去タスク `T499`（[整理][WebGPU] T391.4 の後の残り）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T499.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2312 [中][履歴回収][検証] 過去タスク `T501`（[整理][変換] GGUF の読めない型の断り文を一覧非表示に簡素化）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T501.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2313 [中][履歴回収][検証] 過去タスク `T502`（[整理][その他] T363（Saluki エンジン）以降の残課題整理）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T502.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2314 [中][履歴回収][検証] 過去タスク `T503`（[整理][Saluki] 塊のモデルの文面整理と SIMD 非対応時の拒否実装）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T503.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2315 [中][履歴回収][検証] 過去タスク `T504`（[調査][変換] llama.cpp との機能差調査と取り込み方針決定）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T504.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2316 [中][履歴回収][検証] 過去タスク `T505`（[追加][変換] GGUF を URL とフォルダからそのまま開く）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T505.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2317 [中][履歴回収][検証] 過去タスク `T508`（[整理][変換] T505.3（GGUF 入口）以降の残課題と文面反映）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T508.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2318 [中][履歴回収][検証] 過去タスク `T509`（[整理][解析分割] T257（トークナイザ変換）以降の残課題修正）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T509.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2319 [中][履歴回収][検証] 過去タスク `T510`（[整理][Gemma4] T261.1・T261.2 の残り（窓 KV リング化・計画検査・文面））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T510.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2320 [中][履歴回収][検証] 過去タスク `T513`（[性能][モデル] スマホ向け量子化組み合わせの比較調査と既定 int8 維持決定）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T513.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2321 [中][履歴回収][検証] 過去タスク `T517`（[追加][モデル] LINE（LY）日本語モデル 3 種の一覧追加）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T517.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2322 [中][履歴回収][検証] 過去タスク `T518`（[整理][Gemma4] T331.2・T330.2 残課題（共有層の窓一致検査））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T518.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2323 [中][履歴回収][検証] 過去タスク `T519`（[調査][変換] wllama の設計調査と同一 GGUF 速度比較）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T519.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2324 [中][履歴回収][検証] 過去タスク `T521`（[整理][Gemma4] T329.2.2 レビュー残課題（表スキップ試験・警告文・`holding()` 修正））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T521.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2325 [中][履歴回収][検証] 過去タスク `T525`（[整理][Gemma4] OPFS 不可訪問での Gemma 4 メモリ警告サイズ補正）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T525.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2326 [中][履歴回収][検証] 過去タスク `T530`（[試験][CPU] `geglu_erf` 両経路同時ずれの smoke 検出力確認）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T530.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2327 [中][履歴回収][検証] 過去タスク `T531`（[調査][その他] ssig33 氏フォークからの取り込み候補調査）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T531.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2328 [中][履歴回収][検証] 過去タスク `T532`（[追加][変換] yarn RoPE 残り設定鍵の読込対応）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T532.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2329 [中][履歴回収][検証] 過去タスク `T538`（[性能][その他] 遅い回線でのモデル取得バイトによる Pyodide 生存判定検証（不採用））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T538.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2330 [中][履歴回収][検証] 過去タスク `T554`（[性能][その他] 回答テキスト描画のバッチ化（8 トークン / 32 ms））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T554.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2331 [中][履歴回収][検証] 過去タスク `T557`（[描画][その他] モデル取得・変換中の Screen Wake Lock 保持）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T557.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2332 [中][履歴回収][検証] 過去タスク `T561`（[整理][CPU] CPU カーネルの top-k・nucleus 同点順を添字昇順へ安定化）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T561.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2333 [中][履歴回収][検証] 過去タスク `T564`（[運用][遠隔試験] `gpu-prompt.yml` への Dawn 単独実行入力 `engines=dawn` 追加）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T564.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2334 [中][履歴回収][検証] 過去タスク `T565`（[設計][Bonsai][WebGPU] 27B linear 層状態（144 MiB）の 128 MiB 束縛上限対応）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T565.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2335 [中][履歴回収][検証] 過去タスク `T609`（[追加][モデル] Fugaku-LLM 13B と weblab-10b（取り込み元の問題））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T609.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2336 [中][履歴回収][検証] 過去タスク `T620`（[性能][CPU] プロンプトの仕事の切り方: int6 の 1 行のバイト数と `quad`）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T620.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2337 [中][履歴回収][検証] 過去タスク `T621`（[整理][CPU] 仕事を位置の並びでなく `WORK` の記録の関数で組む）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T621.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2338 [中][履歴回収][検証] 過去タスク `T622`（[試験][CPU] `footprint()` の枠を数十バイトで見る試験と、壊し方の道具の段）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T622.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2339 [中][履歴回収][検証] 過去タスク `T626`（[整理][WebGPU] GPU だけのモデルが開いている間の計画の型）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T626.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2340 [中][履歴回収][検証] 過去タスク `T635`（[バグ][解析分割] 「▁」をどこにも足さない tokenizer.json で、エンジンが最初の文にダミーの空白…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T635.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2341 [中][履歴回収][検証] 過去タスク `T638`（[調査][その他] リファクタリングの前のレビュー: 本線のコードを領域ごとに Fable max で）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T638.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2342 [中][履歴回収][検証] 過去タスク `T655`（[改善][モデル] モデルが自分で開く複数トークンの考えの印を追う（PLaMo 3 の考える形の上限））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T655.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2343 [中][履歴回収][検証] 過去タスク `T661`（[整理][CPU] `?threads=N` に N 本届かなかったときに言う）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T661.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2344 [中][履歴回収][検証] 過去タスク `T673`（[性能][Gemma4][CPU] プロンプトの CPU の道も、自分の鍵と値を持つ最後の層で止める）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T673.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2345 [中][履歴回収][検証] 過去タスク `T674`（[試験][WebGPU] gpu-check の層ごとの線の土台を、1 つの標本でなく揺れを含む値に）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T674.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2346 [中][履歴回収][検証] 過去タスク `T675`（[試験][Gemma4] 網の `calls` に、鍵と値を共有する層のある Gemma 4 を足す）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T675.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2347 [中][履歴回収][検証] 過去タスク `T677`（[運用][遠隔試験] デプロイの Pages の段の「Fetching artifact metadata fai…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T677.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2348 [中][履歴回収][検証] 過去タスク `T678`（[試験][解析分割] Pyodide の Python の Unicode が 16.0.0 から動いたら毎晩で言う）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T678.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2349 [中][履歴回収][検証] 過去タスク `T692`（[バグ][その他] Pyodide の段の中の回線の失敗（import の TypeError）もフォールバックに入れる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T692.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2350 [中][履歴回収][検証] 過去タスク `T696`（[描画][モデル] 翻訳の用語集が長いときの控えめな警告）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T696.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2351 [中][履歴回収][検証] 過去タスク `T719`（[運用] `src/python/` の `pyright` 抑止ルール段階有効化と型注釈整備）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T719.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2352 [中][履歴回収][検証] 過去タスク `T75`（[描画] 最適化のスイッチを画面から切り替えられるようにする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T75.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2353 [中][履歴回収][検証] 過去タスク `T809`（[文書][整理] 全ドキュメントの今後の作業向け蒸留）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T809.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2354 [中][履歴回収][検証] 過去タスク `T81`（[追加] 足せるモデルを調べ直して、一覧に足す（調査と追加））の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T81.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2355 [中][履歴回収][検証] 過去タスク `T815`（[UI][ModelPicker] モデル選択 UI の視認性復旧・コマンドパレット標準化・3周並列洗練）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T815.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2356 [中][履歴回収][検証] 過去タスク `T88`（[描画] 任意の Hugging Face のリポジトリを画面から開けるようにする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T88.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2357 [中][履歴回収][検証] 過去タスク `T887`（[中][WebGPU][マルチモーダル] `worker/vision.ts` の ViT エンコード WebGP…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T887.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2358 [中][履歴回収][検証] 過去タスク `T888`（[中][脱Pyodide][変換] ブラウザ内 GGUF / safetensors コンバータ（`convert…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T888.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2359 [中][履歴回収][検証] 過去タスク `T898`（[最優先][CI] 全 14 GitHub Actions ワークフローの完全グリーン化と CI 回帰修正）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T898.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2360 [中][履歴回収][検証] 過去タスク `T911`（[中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T911.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2361 [中][履歴回収][検証] 過去タスク `T913`（[中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `val…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T913.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2362 [中][履歴回収][検証] 過去タスク `T920`（[低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBuffer…）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T920.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2363 [中][履歴回収][検証] 過去タスク `T93`（[性能] `SharedArrayBuffer` を使えるようにして、複数コアで計算する）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T93.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2364 [中][履歴回収][検証] 過去タスク `T96`（[運用] `?bench=1` が CI で失敗し続ける原因を調べる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T96.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2365 [中][履歴回収][検証] 過去タスク `T97`（[運用] Windows の Firefox の「Error in input stream」を調べる）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T97.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2366 [中][履歴回収][検証] 過去タスク `T98`（[性能] int4 の重みで、読む量と取得を半分にする）の残課題・暫定対応・未検証エッジケースの棚卸しと回帰テスト固定 — 状態: **未着手**
- 背景: `docs/tasks/T98.md` に記載された今後の課題・暫定対応・制約事項を現行コードと照合し、解消済みなら記録・未解消なら回帰テストまたは修正へ繋ぐ。

### T2367 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/ceilings.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/ceilings.ts`（108行・履歴9コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2368 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/check.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/check.ts`（236行・履歴11コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2369 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/device.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/device.ts`（492行・履歴17コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2370 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/generate.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/generate.ts`（422行・履歴12コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2371 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/generatecheck.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/generatecheck.ts`（487行・履歴15コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2372 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/halves.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/halves.ts`（87行・履歴8コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2373 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/layer.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/layer.ts`（418行・履歴16コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2374 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/layercheck.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/layercheck.ts`（375行・履歴14コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2375 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/layerparts-types.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/layerparts-types.ts`（88行・履歴3コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2376 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/layerparts.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/layerparts.ts`（430行・履歴14コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2377 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/matvec.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/matvec.ts`（196行・履歴10コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2378 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/models.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/models.ts`（20行・履歴2コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2379 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/nan.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/nan.ts`（52行・履歴3コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2380 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu/prompt.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/prompt.ts`（87行・履歴7コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2381 [中][ベンチマーク][保守] `src/runtime/benchmark/gpu/ternary.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu/ternary.ts`（325行・履歴7コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2382 [低][ベンチマーク][保守] `src/runtime/benchmark/gpu.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/gpu.ts`（133行・履歴12コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2383 [低][ベンチマーク][保守] `src/runtime/benchmark/madeup.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/madeup.ts`（33行・履歴12コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2384 [低][ベンチマーク][保守] `src/runtime/benchmark/memory.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/memory.ts`（61行・履歴7コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2385 [高][ベンチマーク][保守] `src/runtime/benchmark/nextgen.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/nextgen.ts`（595行・履歴2コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2386 [低][ベンチマーク][保守] `src/runtime/benchmark/reader.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/reader.ts`（26行・履歴4コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2387 [高][ベンチマーク][保守] `src/runtime/benchmark/sections.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/sections.ts`（607行・履歴21コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2388 [低][ベンチマーク][保守] `src/runtime/benchmark/storage.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/storage.ts`（179行・履歴8コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2389 [低][ベンチマーク][保守] `src/runtime/benchmark/waiter.ts` の計測精度・タイムアウト耐性・JSON スキーマ整合およびモバイル省メモリ実行検証 — 状態: **未着手**
- 背景: `src/runtime/benchmark/waiter.ts`（15行・履歴4コミット）の計測再現性と低 RAM 端末完走性を保証する。

### T2390 [中][ベンチマーク][自動化] 全アーカイブ済み実測 JSON（`docs/notes/benchmarks/*.json`）のスキーマ検証を `pytest` / CI へ追加 — 状態: **未着手**
- 背景: 手作業保存や形式変更による集計崩れを防ぐ。

### T2391 [中][ベンチマーク][比較] iPhone Safari（Apple GPU 4c）2026-12-03 vs 2026-12-10 以降の性能推移グラフ自動生成スクリプト整備 — 状態: **未着手**
- 背景: 最適化施策の累積効果を定量可視化する。

### T2392 [中][ベンチマーク][検証] ベンチマーク実行中の WebGPU バッファ未解放リーク検査（セクション前後 VRAM/メモリ差分確認） — 状態: **未着手**
- 背景: 連続ベンチ実行中の OOM クラッシュを防ぐ。

### T2393 [中][ベンチマーク][検証] CPU スレッド数別（1 / 2 / 4 / 8）スケーリング効率の自動計測と飽和点レポート出力 — 状態: **未着手**
- 背景: 端末別の最適スレッド数決定ロジックを裏付ける。

### T2394 [中][ベンチマーク][検証] プリフィル長別（32 / 128 / 512 / 2048 トークン）CPU vs WebGPU クロスオーバー点自動計測 — 状態: **未着手**
- 背景: ハイブリッド配置の切替しきい値精度を検証する。

### T2395 [低][ベンチマーク][UI] ベンチマーク完了時の結果共有用 Markdown 表ワンクリックコピー機能追加 — 状態: **未着手**
- 背景: Issue や `docs/notes/benchmarks/` への記録作業を短縮する。

### T2396 [低][ベンチマーク][検証] 量子化形式別（f16 / int8 / int6 / Q6_K / Q4_K / ternary / binary）の 1.5B〜3B 帯速度・メモリ・品質 3 軸比較更新 — 状態: **未着手**
- 背景: 推奨量子化ポリシーの根拠を最新化する。

### T2397 [低][ベンチマーク][検証] 初回起動コールドスタート内訳（HTML / JS / Pyodide / WASM / Model / Shader compile）のウォーターフォール計測追加 — 状態: **未着手**
- 背景: 体感待ち時間の最大要因を継続特定する。

### T2398 [低][ベンチマーク][検証] OPFS 読み書き速度・チャンク結合速度・キャッシュヒット時起動速度の継続ベンチ項目追加 — 状態: **未着手**
- 背景: ストレージ起因の遅延を可視化する。

### T2399 [低][ベンチマーク][検証] マルチモーダル（ViT 画像エンコード + LLM プリフィル + デコード）のエンドツーエンドレイテンシ計測追加 — 状態: **未着手**
- 背景: 画像質問の体感速度を定量管理する。

### T2400 [低][ベンチマーク][検証] RAG（チャンク化 + 埋め込み + ハイブリッド検索 + 生成）のエンドツーエンドレイテンシ計測追加 — 状態: **未着手**
- 背景: ドキュメント質問のボトルネックを可視化する。

### T2401 [低][カタログ][検証] カタログモデル `tiny-lm`（SB Intuitions tiny-lm 29M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `tiny-lm` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2402 [低][カタログ][検証] カタログモデル `firefox-en-ja`（Mozilla Firefox Translations English → Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `firefox-en-ja` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2403 [低][カタログ][検証] カタログモデル `firefox-ja-en-android`（Mozilla Firefox Translations Japanese → English (Android)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `firefox-ja-en-android` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2404 [低][カタログ][検証] カタログモデル `firefox-ja-en`（Mozilla Firefox Translations Japanese → English (desktop)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `firefox-ja-en` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2405 [低][カタログ][検証] カタログモデル `llm-jp-3-150m`（llm-jp-3 150M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `llm-jp-3-150m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2406 [低][カタログ][検証] カタログモデル `stories260K`（Andrej Karpathy TinyStories 260K）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories260K` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2407 [低][カタログ][検証] カタログモデル `stories3_5M`（Ellis Hoag TinyStories 3.5M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories3_5M` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2408 [低][カタログ][検証] カタログモデル `stories15M`（Andrej Karpathy TinyStories 15M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories15M` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2409 [低][カタログ][検証] カタログモデル `stories42M`（Andrej Karpathy TinyStories 42M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories42M` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2410 [低][カタログ][検証] カタログモデル `tiny-lm-f16`（SB Intuitions tiny-lm 29M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `tiny-lm-f16` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2411 [低][カタログ][検証] カタログモデル `llm-jp-3-150m-f16`（llm-jp-3 150M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `llm-jp-3-150m-f16` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2412 [低][カタログ][検証] カタログモデル `stories15M-f32`（Andrej Karpathy TinyStories 15M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories15M-f32` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2413 [低][カタログ][検証] カタログモデル `stories42M-f32`（Andrej Karpathy TinyStories 42M (original)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `stories42M-f32` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2414 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-xsmall`（rinna japanese-gpt2 xsmall）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt2-xsmall` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2415 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-small`（rinna japanese-gpt2 small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt2-small` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2416 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-150m-instruct3`（llm-jp-3 150M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-150m-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2417 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-small`（rinna japanese-gpt-neox small）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt-neox-small` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2418 [低][カタログ][検証] カタログモデル `hf-lfm2.5-230m`（Liquid AI LFM2.5 230M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-230m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2419 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m-q4`（Shisa V2.1c LFM2 350M (4-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1c-lfm2-350m-q4` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2420 [低][カタログ][検証] カタログモデル `hf-gemma-3-270m`（Google Gemma 3 270M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-3-270m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2421 [低][カタログ][検証] カタログモデル `hf-japanese-gpt2-medium`（rinna japanese-gpt2 medium）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt2-medium` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2422 [低][カタログ][検証] カタログモデル `hf-lfm2.5-350m`（Liquid AI LFM2.5 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-350m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2423 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-japanese`（Liquid AI LFM2 350M ENJP-MT (English → Japanese)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2-350m-enjp-mt-to-japanese` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2424 [低][カタログ][検証] カタログモデル `hf-lfm2-350m-enjp-mt-to-english`（Liquid AI LFM2 350M ENJP-MT (Japanese → English)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2-350m-enjp-mt-to-english` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2425 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1c-lfm2-350m`（Shisa V2.1c LFM2 350M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1c-lfm2-350m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2426 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-1.7b`（Prism ML Ternary Bonsai 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2427 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m`（llm-jp-3 440M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-440m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2428 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-440m-instruct3`（llm-jp-3 440M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-440m-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2429 [低][カタログ][検証] カタログモデル `hf-qwen2.5-0.5b-instruct`（Alibaba Qwen2.5 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen2.5-0.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2430 [低][カタログ][検証] カタログモデル `hf-bonsai-4b`（Prism ML Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2431 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b-q2`（PFN PLaMo 3 Translate 0.8B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-0.8b-q2` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2432 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b-thinking`（Alibaba Qwen3 0.6B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-0.6b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2433 [低][カタログ][検証] カタログモデル `hf-qwen3-0.6b`（Alibaba Qwen3 0.6B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-0.6b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2434 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-0.8b`（PFN PLaMo 3 Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-0.8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2435 [低][カタログ][検証] カタログモデル `hf-lfm2-700m`（Liquid AI LFM2 700M）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2-700m` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2436 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-thinking`（Alibaba Qwen3.5 0.8B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2437 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b`（Alibaba Qwen3.5 0.8B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2438 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2439 [低][カタログ][検証] カタログモデル `hf-qwen3.5-0.8b-japanese-sft-v2.5`（Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-0.8b-japanese-sft-v2.5` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2440 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b`（SB Intuitions sarashina2.2 0.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-0.5b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2441 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-0.5b-instruct`（SB Intuitions sarashina2.2 0.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-0.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2442 [低][カタログ][検証] カタログモデル `hf-cat-translate-0.8b`（CyberAgent CAT-Translate 0.8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-cat-translate-0.8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2443 [低][カタログ][検証] カタログモデル `hf-plamo-3-610m-fin-instruct`（PFN PLaMo 3 610M Fin Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-610m-fin-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2444 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-980m-instruct3`（llm-jp-3 980M instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-980m-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2445 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-4b`（Prism ML Ternary Bonsai 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2446 [低][カタログ][検証] カタログモデル `hf-gemma-3-1b`（Google Gemma 3 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-3-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2447 [低][カタログ][検証] カタログモデル `hf-bonsai-8b`（Prism ML Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2448 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-instruct`（Liquid AI LFM2.5 1.2B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-1.2b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2449 [低][カタログ][検証] カタログモデル `hf-lfm2.5-1.2b-jp`（Liquid AI LFM2.5 1.2B JP）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-1.2b-jp` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2450 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-lfm2-1.2b`（Shisa V2.1 LFM2 1.2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1-lfm2-1.2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2451 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-1b`（rinna japanese-gpt 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2452 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b-instruct`（SB Intuitions sarashina2.2 1B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-1b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2453 [低][カタログ][検証] カタログモデル `hf-cat-translate-1.4b`（CyberAgent CAT-Translate 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-cat-translate-1.4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2454 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-1b`（SB Intuitions sarashina2.2 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2455 [低][カタログ][検証] カタログモデル `hf-sarashina2.1-1b`（SB Intuitions sarashina2.1 1B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.1-1b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2456 [低][カタログ][検証] カタログモデル `hf-gpt-neox-japanese-1.4b`（Stockmark gpt-neox-japanese 1.4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gpt-neox-japanese-1.4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2457 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b-instruct`（Sakana AI TinySwallow 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-tinyswallow-1.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2458 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini`（RakutenAI 2.0 mini）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-rakutenai-2.0-mini` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2459 [低][カタログ][検証] カタログモデル `hf-rakutenai-2.0-mini-instruct`（RakutenAI 2.0 mini instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-rakutenai-2.0-mini-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2460 [低][カタログ][検証] カタログモデル `hf-tinyswallow-1.5b`（Sakana AI TinySwallow 1.5B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-tinyswallow-1.5b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2461 [低][カタログ][検証] カタログモデル `hf-qwen2.5-1.5b-instruct`（Alibaba Qwen2.5 1.5B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen2.5-1.5b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2462 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b-q2`（PFN PLaMo 3 Translate 2B (2-bit)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-2b-q2` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2463 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b`（LINE japanese-large-lm 1.7B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2464 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-1.7b-instruction-sft`（LINE japanese-large-lm 1.7B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-1.7b-instruction-sft` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2465 [低][カタログ][検証] カタログモデル `hf-eurollm-1.7b-instruct`（EuroLLM 1.7B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-eurollm-1.7b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2466 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b-thinking`（Alibaba Qwen3 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-1.7b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2467 [低][カタログ][検証] カタログモデル `hf-qwen3-1.7b`（Alibaba Qwen3 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2468 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b-thinking`（Spark-X2.5 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-1.7b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2469 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-1.7b`（Spark-X2.5 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2470 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b-thinking`（Spark-X2.6 1.7B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-1.7b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2471 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-1.7b`（Spark-X2.6 1.7B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-1.7b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2472 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b-multilingual`（Lightblue DeepSeek-R1 Distill Qwen 1.5B Multilingual）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-deepseek-r1-qwen-1.5b-multilingual` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2473 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-1.8b-instruct3`（llm-jp-3 1.8B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-1.8b-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2474 [低][カタログ][検証] カタログモデル `hf-llm-jp-3.1-1.8b-instruct4`（llm-jp-3.1 1.8B instruct4）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3.1-1.8b-instruct4` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2475 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b-thinking`（Alibaba Qwen3.5 2B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-2b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2476 [低][カタログ][検証] カタログモデル `hf-qwen3.5-2b`（Alibaba Qwen3.5 2B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2477 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-8b`（Prism ML Ternary Bonsai 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2478 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-2b`（PFN PLaMo 3 Translate 2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2479 [低][カタログ][検証] カタログモデル `hf-gemma-4-e2b`（Google Gemma 4 E2B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-4-e2b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2480 [低][カタログ][検証] カタログモデル `hf-plamo-3-nict-2b-base`（PFN PLaMo 3 NICT 2B base）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-nict-2b-base` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2481 [低][カタログ][検証] カタログモデル `hf-gemma-2-2b-jpn`（Google Gemma 2 2B JPN）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-2-2b-jpn` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2482 [低][カタログ][検証] カタログモデル `hf-lfm2.5-2.6b`（Liquid AI LFM2.5 2.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-lfm2.5-2.6b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2483 [低][カタログ][検証] カタログモデル `hf-qwen2.5-3b-instruct`（Alibaba Qwen2.5 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen2.5-3b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2484 [低][カタログ][検証] カタログモデル `hf-smollm3-3b-thinking`（Hugging Face SmolLM3 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-smollm3-3b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2485 [低][カタログ][検証] カタログモデル `hf-smollm3-3b`（Hugging Face SmolLM3 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-smollm3-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2486 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-llama3.2-3b`（Llama 3.2 Shisa V2.1 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-shisa-v2.1-llama3.2-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2487 [低][カタログ][検証] カタログモデル `hf-ezo-llama-3.2-3b-instruct-dpoe`（AXCXEPT EZO Llama 3.2 3B Instruct dpoE）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ezo-llama-3.2-3b-instruct-dpoe` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2488 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b`（SB Intuitions sarashina2.2 3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2489 [低][カタログ][検証] カタログモデル `hf-sarashina2.2-3b-instruct`（SB Intuitions sarashina2.2 3B Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-sarashina2.2-3b-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2490 [低][カタログ][検証] カタログモデル `hf-cat-translate-3.3b`（CyberAgent CAT-Translate 3.3B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-cat-translate-3.3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2491 [低][カタログ][検証] カタログモデル `hf-bonsai-27b-thinking`（Prism ML Bonsai 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-27b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2492 [低][カタログ][検証] カタログモデル `hf-bonsai-27b`（Prism ML Bonsai 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-bonsai-27b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2493 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b`（LINE japanese-large-lm 3.6B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-3.6b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2494 [低][カタログ][検証] カタログモデル `hf-japanese-large-lm-3.6b-instruction-sft`（LINE japanese-large-lm 3.6B instruction-sft）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-large-lm-3.6b-instruction-sft` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2495 [低][カタログ][検証] カタログモデル `hf-japanese-gpt-neox-3.6b-instruction-ppo`（rinna japanese-gpt-neox 3.6B instruction-ppo）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-japanese-gpt-neox-3.6b-instruction-ppo` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2496 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b-thinking`（IBM Granite 4.2 3B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-granite-4.2-3b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2497 [低][カタログ][検証] カタログモデル `hf-granite-4.2-3b`（IBM Granite 4.2 3B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-granite-4.2-3b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2498 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct3`（llm-jp-3 3.7B instruct3）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-3.7b-instruct3` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2499 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-common`（AXCXEPT llm-jp-3 3.7B instruct EZO Common）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-3.7b-instruct-ezo-common` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2500 [低][カタログ][検証] カタログモデル `hf-llm-jp-3-3.7b-instruct-ezo-humanities`（AXCXEPT llm-jp-3 3.7B instruct EZO Humanities）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-3-3.7b-instruct-ezo-humanities` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2501 [低][カタログ][検証] カタログモデル `hf-phi-4-mini-instruct`（Microsoft Phi-4 mini Instruct）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-phi-4-mini-instruct` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2502 [低][カタログ][検証] カタログモデル `hf-gemma-3-4b`（Google Gemma 3 4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-3-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2503 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking`（Alibaba Qwen3 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2504 [低][カタログ][検証] カタログモデル `hf-qwen3-4b`（Alibaba Qwen3 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2505 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-instruct-2507`（Alibaba Qwen3 4B Instruct 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b-instruct-2507` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2506 [低][カタログ][検証] カタログモデル `hf-qwen3-4b-thinking-2507`（Alibaba Qwen3 4B Thinking 2507）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3-4b-thinking-2507` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2507 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-thinking`（Spark-X2.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2508 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b`（Spark-X2.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2509 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b-thinking`（Spark-X2.6 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2510 [低][カタログ][検証] カタログモデル `hf-spark-x2.6-4b`（Spark-X2.6 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.6-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2511 [低][カタログ][検証] カタログモデル `hf-spark-x2.5-4b-japanese`（Atemoya Spark-X2.5 4B Japanese）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-spark-x2.5-4b-japanese` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2512 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b-thinking`（Alibaba Qwen3.5 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2513 [低][カタログ][検証] カタログモデル `hf-qwen3.5-4b`（Alibaba Qwen3.5 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-qwen3.5-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2514 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b-thinking`（TokenRhythm NeoHorse-1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-neohorse-1-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2515 [低][カタログ][検証] カタログモデル `hf-neohorse-1-4b`（TokenRhythm NeoHorse-1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-neohorse-1-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2516 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b-thinking`（Shanghai AI Lab Agents-A1 4B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-agents-a1-4b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2517 [低][カタログ][検証] カタログモデル `hf-agents-a1-4b`（Shanghai AI Lab Agents-A1 4B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-agents-a1-4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2518 [低][カタログ][検証] カタログモデル `hf-gemma-4-e4b`（Google Gemma 4 E4B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-gemma-4-e4b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2519 [低][カタログ][検証] カタログモデル `hf-llm-jp-4.1-8b-thinking`（llm-jp-4.1 8B thinking）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-llm-jp-4.1-8b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2520 [低][カタログ][検証] カタログモデル `hf-plamo-3-translate-8b`（PFN PLaMo 3 Translate 8B）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-plamo-3-translate-8b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2521 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b-thinking`（Prism ML Ternary Bonsai 2 27B (thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-2-27b-thinking` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2522 [低][カタログ][検証] カタログモデル `hf-ternary-bonsai-2-27b`（Prism ML Ternary Bonsai 2 27B (no thinking)）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-ternary-bonsai-2-27b` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2523 [低][カタログ][検証] カタログモデル `hf-youri-7b-chat`（rinna youri 7B chat）の取得 URL・ライセンス・メタデータ・トークナイザ・端末収容判定の整合検証 — 状態: **未着手**
- 背景: `catalog/models.json` 登録モデル `hf-youri-7b-chat` のリンク生存・推定バイト数・推奨端末分類・テンプレート設定の乖離がないことを検証する。

### T2524 [低][カタログ][検証] カタログモデル `hf-elyza-japanese-llama-2-7b-instruct` / `hf-elyza-japanese-llama-2-7b-fast-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2525 [低][カタログ][検証] カタログモデル `hf-calm2-7b-chat` / `hf-underdog-saluki-27b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2526 [低][カタログ][検証] カタログモデル `hf-underdog-saluki-27b` / `hf-evollm-jp-a-v1-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2527 [低][カタログ][検証] カタログモデル `hf-evollm-jp-v1-7b` / `hf-arrowpro-7b-kujira` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2528 [低][カタログ][検証] カタログモデル `hf-vecteus-v1` / `hf-umievo-gleipnir-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2529 [低][カタログ][検証] カタログモデル `hf-japanese-stablelm-instruct-gamma-7b` / `hf-japanese-stablelm-base-gamma-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2530 [低][カタログ][検証] カタログモデル `hf-sarashina2-7b` / `hf-llm-jp-3-7.2b-instruct3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2531 [低][カタログ][検証] カタログモデル `hf-oumuamua-7b-instruct-v2` / `hf-swallow-ms-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2532 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b-chat` / `hf-rakutenai-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2533 [低][カタログ][検証] カタログモデル `hf-rakutenai-7b` / `hf-cat-translate-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2534 [低][カタログ][検証] カタログモデル `hf-tanuki-8b-dpo-v1.0` / `hf-qwen2.5-7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2535 [低][カタログ][検証] カタログモデル `hf-elyza-shortcut-1.0-qwen-7b` / `hf-deepseek-r1-qwen-7b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2536 [低][カタログ][検証] カタログモデル `hf-abeja-qwen2.5-7b-japanese` / `hf-llama-3-youko-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2537 [低][カタログ][検証] カタログモデル `hf-llama-3-youko-8b` / `hf-arrowcanaria-llama-8b-rl` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2538 [低][カタログ][検証] カタログモデル `hf-llama-3-karamaru-v1` / `hf-llama-3.1-swallow-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2539 [低][カタログ][検証] カタログモデル `hf-llama-3-elyza-jp-8b` / `hf-plamo-3-nict-8b-base` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2540 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-qwen3-8b` / `hf-qwen3-ezo-8b-beta-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2541 [低][カタログ][検証] カタログモデル `hf-qwen3-ezo-8b-beta` / `hf-qwen3-8b-rp-v0.1` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2542 [低][カタログ][検証] カタログモデル `hf-cat-thinking-8b` / `hf-qwen3-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2543 [低][カタログ][検証] カタログモデル `hf-qwen3-8b` / `hf-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2544 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b` / `hf-qwen3-swallow-8b-sft-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2545 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-sft` / `hf-qwen3-swallow-8b-cpt-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2546 [低][カタログ][検証] カタログモデル `hf-qwen3-swallow-8b-cpt` / `hf-medical-qwen3-swallow-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2547 [低][カタログ][検証] カタログモデル `hf-medical-qwen3-swallow-8b` / `hf-qwen3.5-27b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2548 [低][カタログ][検証] カタログモデル `hf-lumi-v2-llm-jp-4-8b` / `hf-llm-jp-4-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2549 [低][カタログ][検証] カタログモデル `hf-llm-jp-4-8b-thinking` / `hf-granite-4.2-8b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2550 [低][カタログ][検証] カタログモデル `hf-granite-4.2-8b` / `hf-qwen3.5-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2551 [低][カタログ][検証] カタログモデル `hf-qwen3.5-9b` / `hf-neohorse-1-9b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2552 [低][カタログ][検証] カタログモデル `hf-neohorse-1-9b` / `hf-llm-jp-3.1-13b-instruct4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2553 [低][カタログ][検証] カタログモデル `hf-shisa-v2.1-unphi4-14b` / `hf-deepseek-r1-qwen-14b-japanese` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2554 [低][カタログ][検証] カタログモデル `hf-abeja-qwen3-14b-agentic-thinking` / `hf-abeja-qwen3-14b-agentic` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2555 [低][カタログ][検証] カタログモデル `hf-qwen3-14b-thinking` / `hf-qwen3-14b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2556 [低][カタログ][検証] カタログモデル `hf-gemma-3-27b-q2` / `hf-qwen3.5-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2557 [低][カタログ][検証] カタログモデル `hf-qwen3-30b-a3b-q2` / `hf-qwen4-35b-a3b-iq2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2558 [低][カタログ][検証] カタログモデル `hf-gemma-3-12b` / `hf-qwen3-32b-q2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2559 [低][カタログ][検証] カタログモデル `hf-mistral-nemo-japanese-instruct-2408` / `hf-shisa-v2-mistral-nemo-12b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2560 [低][カタログ][検証] カタログモデル `hf-pythia-14m` / `hf-pythia-70m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2561 [低][カタログ][検証] カタログモデル `hf-distilgpt2` / `hf-gpt2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2562 [低][カタログ][検証] カタログモデル `hf-smollm2-135m-instruct` / `hf-smollm2-135m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2563 [低][カタログ][検証] カタログモデル `hf-pythia-160m` / `hf-bonsai-1.7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2564 [低][カタログ][検証] カタログモデル `hf-gpt2-medium` / `hf-smollm2-360m-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2565 [低][カタログ][検証] カタログモデル `hf-smollm2-360m` / `hf-pythia-410m` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2566 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-0.5b-instruct` / `hf-gpt2-large` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2567 [低][カタログ][検証] カタログモデル `hf-bitnet-b1.58-2b-4t` / `hf-pythia-1b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2568 [低][カタログ][検証] カタログモデル `hf-tinyllama-1.1b-chat` / `hf-minicpm5-1b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2569 [低][カタログ][検証] カタログモデル `hf-minicpm5-1b` / `hf-llama-3.2-1b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2570 [低][カタログ][検証] カタログモデル `hf-pythia-1.4b` / `hf-qwen2.5-coder-1.5b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2571 [低][カタログ][検証] カタログモデル `hf-gpt2-xl` / `hf-smollm2-1.7b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2572 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-qwen-1.5b` / `hf-minicpm5-2b-thinking` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2573 [低][カタログ][検証] カタログモデル `hf-minicpm5-2b` / `hf-pythia-2.8b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2574 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-3b-instruct` / `hf-llama-3.2-3b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2575 [低][カタログ][検証] カタログモデル `hf-hermes-3-llama-3.2-3b` / `hf-phi-3-mini-4k-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2576 [低][カタログ][検証] カタログモデル `hf-pythia-6.9b` / `hf-mistral-7b-instruct-v0.2` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2577 [低][カタログ][検証] カタログモデル `hf-zephyr-7b-beta` / `hf-mistral-7b-instruct-v0.3` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2578 [低][カタログ][検証] カタログモデル `hf-qwen2.5-coder-7b-instruct` / `hf-deepseek-r1-qwen-7b` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2579 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-llama-8b` / `hf-llama-3.1-8b-instruct` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2580 [低][カタログ][検証] カタログモデル `hf-deepseek-r1-0528-qwen3-8b` / `hf-gpt-oss-20b-q4` のリンク生存・量子化サイズ・ライセンス・テンプレート整合一括検証 — 状態: **未着手**
- 背景: `catalog/models.json` の該当エントリ群についてスキーマ整合・推奨量子化・取得ソース健全性を検証する。

### T2581 [高][カタログ][Python] 237 モデル全件の `family` / `architecture` / `params_b` / `context_length` 構造化フィールド完備とスキーマ必須化 — 状態: **未着手**
- 背景: フィルタ・検索・端末判定の精度を飛躍的に高める。

### T2582 [高][カタログ][Python] カタログ内重複モデル・非推奨旧リビジョン・リンク切れエントリの棚卸しとアーカイブ整理ルール策定 — 状態: **未着手**
- 背景: 237 件規模のカタログ品質を維持する。

### T2583 [中][カタログ][UI] モデルピッカーでのタスク別タグ（日本語特化・コード・推論/Thinking・Vision・音声・翻訳・超軽量）フィルタ精度検証 — 状態: **未着手**
- 背景: 目的別モデル探索を数秒で完了できるようにする。

### T2584 [中][カタログ][Python] カタログ生成物 `catalog/generated/index.json` と `recipes.json` の差分ドリフト検知テスト強化 — 状態: **未着手**
- 背景: 手編集ミスによる生成物不整合を防ぐ。

### T2585 [中][カタログ][検証] 各モデルエントリの `bytes` 値と実ダウンロード合計サイズ（8 MiB 分割パーツ合計）の誤差 ±5% 以内自動チェック — 状態: **未着手**
- 背景: ストレージ不足判定やダウンロード進捗の正確性を保つ。

### T2586 [中][カタログ][検証] 日本語モデル（`japanese: true`）全件の日本語プロンプト応答スモークおよび既定テンプレート妥当性点検 — 状態: **未着手**
- 背景: 日本語利用者の体験品質を担保する。

### T2587 [中][カタログ][検証] Vision 対応モデル全件の `mmproj` URL・解像度プリセット・トークン予算設定の整合チェック — 状態: **未着手**
- 背景: マルチモーダル設定漏れを防ぐ。

### T2588 [中][カタログ][検証] Reasoning / Thinking モデル全件の思考タグ定義と既定 `max_tokens`（思考切れ防止）妥当性チェック — 状態: **未着手**
- 背景: 思考途中で打ち切られる UX 不具合を防ぐ。

### T2589 [中][カタログ][検証] 超小型モデル（< 500 MB）群の iPhone SE / モバイル回線即時体験向けおすすめセット選定と順序最適化 — 状態: **未着手**
- 背景: 初回訪問者が最も成功体験を得やすい順序に整える。

### T2590 [中][カタログ][検証] 大型モデル（7B〜27B）群の必要 VRAM/RAM・WASM64 必須フラグ・警告メッセージ表示整合チェック — 状態: **未着手**
- 背景: 非対応端末での無駄な大容量ダウンロードを防ぐ。

### T2591 [中][カタログ][自動化] HF リポジトリ更新（新量子化版・Gated 化・削除）を週次検知し修正案 JSON を出力する Python レポート整備 — 状態: **未着手**
- 背景: 外部リンク保守の自動化率を上げる。

### T2592 [低][カタログ][UI] モデル詳細カード（`ModelDetails.tsx`）でのライセンス全文リンク・パラメータ数・量子化ビット幅・対応機能バッジ表示整理 — 状態: **未着手**
- 背景: 透明性と選択しやすさを高める。

### T2593 [低][カタログ][Python] カスタムモデル URL 登録（ユーザー任意 HF / GGUF 追加）のバリデーション・ローカル保存・削除フロー検証 — 状態: **未着手**
- 背景: カタログ外モデルの試験導入を安全にする。

### T2594 [低][カタログ][検証] デフォルト選択モデル（初回ロード時）の取得速度・応答品質・モバイル安全性の定期見直し基準策定 — 状態: **未着手**
- 背景: 最も多くの訪問者が触れる既定モデルの品質を保つ。

### T2595 [低][カタログ][性能] `catalog/generated/index.json` のキー短縮・不要フィールド分離による転送サイズ 30% 削減検討 — 状態: **未着手**
- 背景: 初期ロード高速化へ寄与する。

### T2596 [低][カタログ][検証] モデル別既定 `prompt` / `placeholder` の日英ローカライズ整合性と自然さ点検 — 状態: **未着手**
- 背景: UI 言語に応じた違和感のない初期表示を保つ。

### T2597 [低][カタログ][検証] Speculative Decoding 推奨ドラフトペア定義の語彙一致・トークナイザ互換自動検証 — 状態: **未着手**
- 背景: ドラフト組合せ不整合による失敗を防ぐ。

### T2598 [低][カタログ][検証] 商用利用可否・再配布条件（Apache-2.0 / MIT / Gemma / Llama Community 等）のバッジ分類正確性監査 — 状態: **未着手**
- 背景: ライセンス誤表示リスクを排除する。

### T2599 [低][カタログ][自動化] 新規モデル追加 PR テンプレート・自動検証チェックリスト（変換・PPL・ライセンス・サイズ）整備 — 状態: **未着手**
- 背景: カタログ拡張時の品質を一定に保つ。

### T2600 [低][カタログ][ドキュメント] `docs/notes/adding/models-list.md` を最新の `catalog/schema.json` と Python 検証ツール手順へ同期 — 状態: **未着手**
- 背景: カタログ保守ドキュメントの陳腐化を防ぐ。

### T2601 [低][ツール][スクリプト] `scripts/build_benchmark_tables.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_benchmark_tables.py`（27行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2602 [中][ツール][スクリプト] `scripts/build_catalog_split.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_catalog_split.py`（209行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2603 [中][ツール][スクリプト] `scripts/build_catalog_split.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_catalog_split.ts`（254行・履歴2コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2604 [低][ツール][スクリプト] `scripts/build_models_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_models_facts.py`（57行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2605 [低][ツール][スクリプト] `scripts/build_ui_static.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_ui_static.py`（57行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2606 [低][ツール][スクリプト] `scripts/build_wgsl.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_wgsl.py`（86行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2607 [低][ツール][スクリプト] `scripts/build_wgsl.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/build_wgsl.ts`（71行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2608 [低][ツール][スクリプト] `scripts/calc_imatrix.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/calc_imatrix.py`（155行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2609 [低][ツール][スクリプト] `scripts/check_hf_links.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/check_hf_links.py`（83行・履歴2コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2610 [中][ツール][スクリプト] `scripts/check_hf_links.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/check_hf_links.ts`（228行・履歴3コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2611 [低][ツール][スクリプト] `scripts/ci/check_workflows.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/ci/check_workflows.py`（33行・履歴2コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2612 [低][ツール][スクリプト] `scripts/convert_hf.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/convert_hf.py`（149行・履歴4コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2613 [低][ツール][スクリプト] `scripts/coverage_report.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/coverage_report.py`（100行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2614 [低][ツール][スクリプト] `scripts/export_catalog.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/export_catalog.ts`（73行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2615 [低][ツール][スクリプト] `scripts/fetch_translations.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/fetch_translations.py`（130行・履歴4コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2616 [中][ツール][スクリプト] `scripts/gen_changelog.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/gen_changelog.py`（286行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2617 [高][ツール][スクリプト] `scripts/gen_schema.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/gen_schema.py`（616行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2618 [低][ツール][スクリプト] `scripts/python_archive.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/python_archive.py`（130行・履歴3コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2619 [低][ツール][スクリプト] `scripts/python_facts.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/python_facts.py`（157行・履歴7コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2620 [低][ツール][スクリプト] `scripts/quantize.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/quantize.py`（148行・履歴7コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2621 [低][ツール][スクリプト] `scripts/serve_dist.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/serve_dist.py`（172行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2622 [中][ツール][スクリプト] `scripts/summarize_benchmarks.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/summarize_benchmarks.py`（349行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2623 [低][ツール][スクリプト] `scripts/update_catalog_entry.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/update_catalog_entry.ts`（180行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2624 [高][ツール][スクリプト] `scripts/validate_wgsl.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/validate_wgsl.ts`（518行・履歴5コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2625 [低][ツール][スクリプト] `scripts/verify_catalog.py` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/verify_catalog.py`（49行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2626 [中][ツール][スクリプト] `scripts/verify_catalog.ts` の CLI 引数検証・エラーハンドリング・決定論的出力および単体テスト整備 — 状態: **未着手**
- 背景: `scripts/verify_catalog.ts`（276行・履歴1コミット）の異常終了時挙動・再実行冪等性・Python 優先整合を検証する。

### T2627 [中][CI][ワークフロー] `.github/workflows/bench.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/bench.yml`（192行・履歴19コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2628 [高][CI][ワークフロー] `.github/workflows/browsers.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/browsers.yml`（405行・履歴55コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2629 [低][CI][ワークフロー] `.github/workflows/catalog-links.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/catalog-links.yml`（86行・履歴3コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2630 [低][CI][ワークフロー] `.github/workflows/coi.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/coi.yml`（51行・履歴8コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2631 [高][CI][ワークフロー] `.github/workflows/deploy.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/deploy.yml`（186行・履歴50コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2632 [低][CI][ワークフロー] `.github/workflows/draft.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/draft.yml`（61行・履歴13コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2633 [低][CI][ワークフロー] `.github/workflows/fetch.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/fetch.yml`（90行・履歴11コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2634 [中][CI][ワークフロー] `.github/workflows/gguf.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/gguf.yml`（188行・履歴22コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2635 [高][CI][ワークフロー] `.github/workflows/gpu-prompt.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/gpu-prompt.yml`（316行・履歴40コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2636 [中][CI][ワークフロー] `.github/workflows/models.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/models.yml`（154行・履歴27コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2637 [中][CI][ワークフロー] `.github/workflows/preview.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/preview.yml`（151行・履歴22コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2638 [低][CI][ワークフロー] `.github/workflows/quant-quality.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/quant-quality.yml`（36行・履歴1コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2639 [低][CI][ワークフロー] `.github/workflows/slow.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/slow.yml`（61行・履歴10コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2640 [高][CI][ワークフロー] `.github/workflows/tests.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/tests.yml`（244行・履歴40コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2641 [低][CI][ワークフロー] `.github/workflows/threads.yml` のタイムアウト・キャッシュ効率・失敗時アノテーション・権限最小化および再実行耐性監査 — 状態: **未着手**
- 背景: `.github/workflows/threads.yml`（56行・履歴12コミット）の安定運用・実行時間短縮・偽陽性失敗ゼロ化を図る。

### T2642 [高][CI][テスト] `tests/unit` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/unit` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2643 [高][CI][テスト] `tests/contracts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/contracts` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2644 [高][CI][テスト] `tests/runtime` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/runtime` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2645 [高][CI][テスト] `tests/lib` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/lib` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2646 [高][CI][テスト] `tests/bench` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/bench` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2647 [高][CI][テスト] `tests/reference` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/reference` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2648 [高][CI][テスト] `tests/gpu` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/gpu` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2649 [高][CI][テスト] `tests/kernels` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/kernels` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2650 [高][CI][テスト] `tests/browser` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/browser` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2651 [高][CI][テスト] `tests/checks` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/checks` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2652 [高][CI][テスト] `tests/worker` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/worker` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2653 [高][CI][テスト] `tests/eval` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/eval` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2654 [高][CI][テスト] `tests/make` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/make` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2655 [高][CI][テスト] `tests/page` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/page` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2656 [高][CI][テスト] `tests/gpu-check` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/gpu-check` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2657 [高][CI][テスト] `tests/fakes` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/fakes` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2658 [高][CI][テスト] `tests/unchanged` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/unchanged` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2659 [高][CI][テスト] `tests/scripts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/scripts` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2660 [高][CI][テスト] `tests/suite` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/suite` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2661 [高][CI][テスト] `tests/gpu-part` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/gpu-part` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2662 [高][CI][テスト] `tests/gpu-worker-parts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/gpu-worker-parts` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2663 [高][CI][テスト] `tests/page-parts` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/page-parts` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2664 [高][CI][テスト] `tests/smoke` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/smoke` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2665 [高][CI][テスト] `tests/gpu-default` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/gpu-default` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2666 [高][CI][テスト] `tests/kernels-browser` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/kernels-browser` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2667 [高][CI][テスト] `tests/worker-sink` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/worker-sink` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2668 [高][CI][テスト] `tests/e2e` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/e2e` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2669 [高][CI][テスト] `tests/reference_standin` 配下のテスト群の実行時間計測・フレーク監査および `tests/suite.sh` 組み込み整合検証 — 状態: **未着手**
- 背景: `tests/reference_standin` のテストカバレッジ・実行コスト・決定論性を点検し CI 品質を高める。

### T2670 [高][CI][整理] `tests/.tmp/serving check 試験 *` 等の残存一時ディレクトリを `.gitignore` とクリーンアップスクリプトで確実に除外・清掃 — 状態: **未着手**
- 背景: テスト実行後のゴミディレクトリが作業ツリーや探索結果を汚染するのを防ぐ。

### T2671 [高][CI][品質] CI 全ワークフローの失敗ログを 1 コマンドで収集・分類する診断ヘルパの Python 整備 — 状態: **未着手**
- 背景: CI 障害対応の初動時間を短縮する。

### T2672 [高][CI][テスト] Node.js 26+ ネイティブ TypeScript 実行と `tsc -b` の挙動差（ESM import 拡張子・型消去）検証強化 — 状態: **未着手**
- 背景: Node 最新版追従時の実行時構文エラーを防ぐ。

### T2673 [中][CI][性能] `deploy.yml` の `pip install` 依存パッケージキャッシュ（`actions/cache` for pip）導入によるセットアップ時間短縮 — 状態: **未着手**
- 背景: 毎回 30〜60 秒かかる Python 依存導入を高速化する。

### T2674 [中][CI][性能] `deploy.yml` の `npm ci` キャッシュ（`setup-node cache: npm`）ヒット率確認と高速化 — 状態: **未着手**
- 背景: Node 依存セットアップ時間を削減する。

### T2675 [中][CI][性能] `tests.yml` の `pytest` 並列実行（`pytest-xdist` またはテスト分割）による実行時間短縮評価 — 状態: **未着手**
- 背景: 184 本のユニットテスト実行時間を圧縮する。

### T2676 [中][CI][安定性] GitHub Actions の `concurrency` グループ設計見直し（同一 PR/ブランチの古い実行キャンセル・`main` デプロイは非キャンセル保護） — 状態: **未着手**
- 背景: デプロイ途中キャンセルによる半端な状態を確実に防ぐ。

### T2677 [中][CI][品質] 全テストスクリプトの終了コード・`set -euo pipefail` 遵守チェックを `workflows-check` へ追加 — 状態: **未着手**
- 背景: パイプ途中失敗を見逃す偽グリーンを防ぐ。

### T2678 [中][CI][品質] テストフィクスチャのハードコードポート番号衝突防止（OS エフェメラルポート `0` 割当統一） — 状態: **未着手**
- 背景: 並列テスト実行時の `EADDRINUSE` フレークを根絶する。

### T2679 [中][CI][テスト] Playwright ブラウザテストでの `console.error` / `pageerror` ゼロアサーション全ファイル徹底 — 状態: **未着手**
- 背景: 画面上は動いて見えても裏で例外が出ている退行を確実に捕まえる。

### T2680 [中][CI][テスト] Playwright ブラウザテストでの未解決ネットワーク 404 / 500 レスポンスゼロアサーション全ファイル徹底 — 状態: **未着手**
- 背景: 欠損アセットやリンク切れを E2E で自動検出する。

### T2681 [中][CI][テスト] `tests/eval/` 配下の評価テスト（生成品質・パープレキシティ・タスク正答率）のベースライン記録と回帰しきい値設定 — 状態: **未着手**
- 背景: 数値一致だけでなく生成品質そのものの劣化を監視する。

### T2682 [中][CI][テスト] `tests/reference/` の PyTorch なしドライ検証（`reference_dry`）実行時間（現在 67s）の並列化による 20s 以内短縮 — 状態: **未着手**
- 背景: light スイートのボトルネックを削る。

### T2683 [中][CI][テスト] カバレッジレポート（`scripts/coverage_report.py`）のモジュール別差分を GitHub Actions Step Summary に表出力 — 状態: **未着手**
- 背景: どのモジュールのテストが増減したか一目で分かるようにする。

### T2684 [中][CI][セキュリティ] GitHub Actions 内のサードパーティ Action 参照監査と `GITHUB_TOKEN` 最小権限維持チェック — 状態: **未着手**
- 背景: CI サプライチェーン安全性を高める。

### T2685 [低][CI][ツール] `Makefile` ターゲット一覧と依存関係グラフの健全性検証（`make -n` ドライランテスト） — 状態: **未着手**
- 背景: Makefile 編集ミスによるビルド破損を防ぐ。

### T2686 [低][CI][テスト] ロケール依存（`LC_ALL=C` vs `ja_JP.UTF-8`）・タイムゾーン依存（`UTC` vs `Asia/Tokyo`）テストの網羅確認 — 状態: **未着手**
- 背景: 開発機と CI のロケール差によるテスト失敗を防ぐ。

### T2687 [低][CI][テスト] 改行コード（LF 統一）・UTF-8 BOM 混入禁止・実行権限ビット検査の軽量リント追加 — 状態: **未着手**
- 背景: Windows 環境混入時のスクリプト破損を防ぐ。

### T2688 [低][CI][テスト] `tests/make/` 配下のビルド・生成物テストのキャッシュ汚染耐性確認 — 状態: **未着手**
- 背景: 前回ビルド残骸に依存する隠れ結合を防ぐ。

### T2689 [低][CI][テスト] 夜間スケジュール実行（`cron`）の時刻分散と GitHub Actions 混雑回避再点検 — 状態: **未着手**
- 背景: 夜間ジョブのキュー滞留を減らす。

### T2690 [低][CI][テスト] CI アーティファクト保持期間（7日/30日）の最適化によるストレージ使用量抑制 — 状態: **未着手**
- 背景: 不要な長期アーティファクト蓄積を防ぐ。

### T2691 [低][CI][テスト] テスト内の一時ファイル生成がすべて `os.tmpdir()` / `tmp_path` を使いリポジトリ内を汚さないことの自動検査 — 状態: **未着手**
- 背景: 作業ツリー汚染を完全に防ぐ。

### T2692 [低][CI][テスト] `tests/contracts/` のテスト命名・タグ規約統一と実行時間上位ファイルの最適化 — 状態: **未着手**
- 背景: 86 本の契約テストの見通しと速度を改善する。

### T2693 [低][CI][テスト] `tests/runtime/` 59 本のテストのカバレッジ重複整理と不足パス補完 — 状態: **未着手**
- 背景: ランタイムテストの効率と検出力を両立する。

### T2694 [低][CI][テスト] `tests/browser/` 27 本のテストに対する Chromium / Firefox / WebKit 3 エンジン対応マトリクス表整備 — 状態: **未着手**
- 背景: どのテストがどのエンジンでスキップされているか可視化する。

### T2695 [低][CI][テスト] GitHub Pages デプロイ後のライブサイト外形監視（主要 3 ページ `/`, `/benchmark/`, `/decide/` + 主要アセット HTTP 200）自動化 — 状態: **未着手**
- 背景: デプロイ直後の配信障害を即時検知する。

### T2696 [低][CI][ドキュメント] CI ワークフロー一覧・トリガー条件・失敗時対応プレイブックを `docs/notes/` に整理 — 状態: **未着手**
- 背景: 運用・保守性を高める。

### T2697 [低][CI][テスト] `tests/unit/test_python_ts_boundary.py` のファイル数集計と除外ルール妥当性の定期監査 — 状態: **未着手**
- 背景: 境界ゲートの形骸化を防ぐ。

### T2698 [低][CI][テスト] `scripts/gen_changelog.py` の大規模タスク数（1500〜3000 件）処理性能と出力可読性検証 — 状態: **未着手**
- 背景: タスク増加後も高速に動作し続けることを保証する。

### T2699 [低][CI][テスト] 全 16 ワークフローの月次ヘルスチェック自動サマリ生成スクリプト整備 — 状態: **未着手**
- 背景: CI 全体の健全性を俯瞰できるようにする。

### T2700 [低][CI][テスト] テストカバレッジと実行時間のバランス指標（テスト効率スコア）計測導入 — 状態: **未着手**
- 背景: 肥大化を防ぎつつ高品質を維持する。

### T2701 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 初回訪問〜モデルロード〜日本語チャット完走 E2E — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「初回訪問〜モデルロード〜日本語チャット完走 E2E」を検証・記録する。

### T2702 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): WebGPU（Arm Mali）推論と CPU 8スレッド推論の出力一致検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「WebGPU（Arm Mali）推論と CPU 8スレッド推論の出力一致検証」を検証・記録する。

### T2703 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 2B 2重配置 vs 3B+ GPU 単独配置（6.5 GiB 閾値）の実測検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「2B 2重配置 vs 3B+ GPU 単独配置（6.5 GiB 閾値）の実測検証」を検証・記録する。

### T2704 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): Gboard 日本語フリック入力・IME 確定時の誤送信ゼロ検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「Gboard 日本語フリック入力・IME 確定時の誤送信ゼロ検証」を検証・記録する。

### T2705 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): ソフトキーボード展開・収納時の `visualViewport` とチャット領域視認性検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「ソフトキーボード展開・収納時の `visualViewport` とチャット領域視認性検証」を検証・記録する。

### T2706 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 統合 `+` 添付シートからの写真・音声・ドキュメント添付動作検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「統合 `+` 添付シートからの写真・音声・ドキュメント添付動作検証」を検証・記録する。

### T2707 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): カメラ写真（12MP+）添付時のダウンサンプリングと VRAM/RAM ピーク検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「カメラ写真（12MP+）添付時のダウンサンプリングと VRAM/RAM ピーク検証」を検証・記録する。

### T2708 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): バックグラウンドタブ 5 分放置後の復帰・WebGPU デバイス復旧検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「バックグラウンドタブ 5 分放置後の復帰・WebGPU デバイス復旧検証」を検証・記録する。

### T2709 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 画面回転（縦↔横）および分割画面（Split Screen）表示レイアウト検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「画面回転（縦↔横）および分割画面（Split Screen）表示レイアウト検証」を検証・記録する。

### T2710 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 長文生成（1000 トークン連続）時のサーマルスロットリング挙動検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「長文生成（1000 トークン連続）時のサーマルスロットリング挙動検証」を検証・記録する。

### T2711 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): OPFS 大容量モデル保存・削除・クォータ表示・修復機能検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「OPFS 大容量モデル保存・削除・クォータ表示・修復機能検証」を検証・記録する。

### T2712 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): 複数タブ同時オープン時の Web Locks 排他・BroadcastChannel 同期検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「複数タブ同時オープン時の Web Locks 排他・BroadcastChannel 同期検証」を検証・記録する。

### T2713 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): オフライン（機内モード）時のキャッシュ済みモデル起動・推論完走検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「オフライン（機内モード）時のキャッシュ済みモデル起動・推論完走検証」を検証・記録する。

### T2714 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): Firefox Translations 英日・日英オフライン翻訳の実機速度・品質検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「Firefox Translations 英日・日英オフライン翻訳の実機速度・品質検証」を検証・記録する。

### T2715 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): Whisper/Moonshine マイク録音→文字起こし→チャット送信フロー検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「Whisper/Moonshine マイク録音→文字起こし→チャット送信フロー検証」を検証・記録する。

### T2716 [中][実機][Android] Android Chrome (Xiaomi 13T Pro): `/benchmark/?run=quick` および `?run=standard` の完走と JSON アーカイブ — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Android Chrome (Xiaomi 13T Pro) での「`/benchmark/?run=quick` および `?run=standard` の完走と JSON アーカイブ」を検証・記録する。

### T2717 [中][実機][iOS] iPhone SE Safari (375×667pt): 初回訪問時のヘッダー <= 88px・フッター <= 110px・チャット >= 60% 実機計測 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「初回訪問時のヘッダー <= 88px・フッター <= 110px・チャット >= 60% 実機計測」を検証・記録する。

### T2718 [中][実機][iOS] iPhone SE Safari (375×667pt): 日本語ソフトウェアキーボード展開時のステータスバー重なりゼロ実機確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「日本語ソフトウェアキーボード展開時のステータスバー重なりゼロ実機確認」を検証・記録する。

### T2719 [中][実機][iOS] iPhone SE Safari (375×667pt): Popover API / `#attach-sheet` 開閉・外側タップ閉鎖・フォーカス復帰実機確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「Popover API / `#attach-sheet` 開閉・外側タップ閉鎖・フォーカス復帰実機確認」を検証・記録する。

### T2720 [中][実機][iOS] iPhone SE Safari (375×667pt): iOS Safari 下部アドレスバー伸縮と `100dvh` / `safe-area-inset-bottom` 追従確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「iOS Safari 下部アドレスバー伸縮と `100dvh` / `safe-area-inset-bottom` 追従確認」を検証・記録する。

### T2721 [中][実機][iOS] iPhone SE Safari (375×667pt): Apple GPU WebGPU（`subgroups: none`）と 4 スレッド CPU ハイブリッド推論確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「Apple GPU WebGPU（`subgroups: none`）と 4 スレッド CPU ハイブリッド推論確認」を検証・記録する。

### T2722 [中][実機][iOS] iPhone SE Safari (375×667pt): iOS Safari `MediaRecorder`（`audio/mp4`）録音と音声添付プレビュー動作確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「iOS Safari `MediaRecorder`（`audio/mp4`）録音と音声添付プレビュー動作確認」を検証・記録する。

### T2723 [中][実機][iOS] iPhone SE Safari (375×667pt): iPhone 写真ライブラリ（HEIC / Live Photo）選択時の画像デコード動作確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「iPhone 写真ライブラリ（HEIC / Live Photo）選択時の画像デコード動作確認」を検証・記録する。

### T2724 [中][実機][iOS] iPhone SE Safari (375×667pt): 低電力モード有効時の推論速度・フレームレート・メモリ安定性確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「低電力モード有効時の推論速度・フレームレート・メモリ安定性確認」を検証・記録する。

### T2725 [中][実機][iOS] iPhone SE Safari (375×667pt): 設定シート・履歴ドロワー・モデルピッカー展開時の背面スクロールロック確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「設定シート・履歴ドロワー・モデルピッカー展開時の背面スクロールロック確認」を検証・記録する。

### T2726 [中][実機][iOS] iPhone SE Safari (375×667pt): iOS Safari プライベートブラウジング時の OPFS/Web Locks フォールバック確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「iOS Safari プライベートブラウジング時の OPFS/Web Locks フォールバック確認」を検証・記録する。

### T2727 [中][実機][iOS] iPhone SE Safari (375×667pt): 長文コードブロック・KaTeX 数式・Markdown テーブルの横溢れゼロ実機確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「長文コードブロック・KaTeX 数式・Markdown テーブルの横溢れゼロ実機確認」を検証・記録する。

### T2728 [中][実機][iOS] iPhone SE Safari (375×667pt): ブランチ切替・再生成・コピー操作の 36px 以上タップ領域操作性確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「ブランチ切替・再生成・コピー操作の 36px 以上タップ領域操作性確認」を検証・記録する。

### T2729 [中][実機][iOS] iPhone SE Safari (375×667pt): `/benchmark/?run=quick` 実測と既存 2026-12-10 計測との差分比較記録 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「`/benchmark/?run=quick` 実測と既存 2026-12-10 計測との差分比較記録」を検証・記録する。

### T2730 [中][実機][iOS] iPhone SE Safari (375×667pt): メモリ上限手前での大型モデル選択時警告と安全な拒否動作実機確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき iPhone SE Safari (375×667pt) での「メモリ上限手前での大型モデル選択時警告と安全な拒否動作実機確認」を検証・記録する。

### T2731 [中][実機][Windows] Windows NVIDIA Chrome / Edge: 7B〜27B 級大型モデル（Qwen3.5 / Saluki 27B / Gemma 4）の WebGPU 完走検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「7B〜27B 級大型モデル（Qwen3.5 / Saluki 27B / Gemma 4）の WebGPU 完走検証」を検証・記録する。

### T2732 [中][実機][Windows] Windows NVIDIA Chrome / Edge: Direct3D 12 f32→f16 0方向丸め精度と CPU 参照値誤差上限検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「Direct3D 12 f32→f16 0方向丸め精度と CPU 参照値誤差上限検証」を検証・記録する。

### T2733 [中][実機][Windows] Windows NVIDIA Chrome / Edge: `timestamp-query` 65.5 µs 粒度プロファイルと層別ボトルネック記録 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「`timestamp-query` 65.5 µs 粒度プロファイルと層別ボトルネック記録」を検証・記録する。

### T2734 [中][実機][Windows] Windows NVIDIA Chrome / Edge: Edge での 64-bit WASM・OPFS 独立保存・COOP/COEP 動作回帰検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「Edge での 64-bit WASM・OPFS 独立保存・COOP/COEP 動作回帰検証」を検証・記録する。

### T2735 [中][実機][Windows] Windows NVIDIA Chrome / Edge: マルチモニタ・DPI スケーリング（125%/150%/200%）時の UI レイアウト検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「マルチモニタ・DPI スケーリング（125%/150%/200%）時の UI レイアウト検証」を検証・記録する。

### T2736 [中][実機][Windows] Windows NVIDIA Chrome / Edge: キーボードショートカット全操作・高コントラストモード視認性検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「キーボードショートカット全操作・高コントラストモード視認性検証」を検証・記録する。

### T2737 [中][実機][Windows] Windows NVIDIA Chrome / Edge: 大容量 GGUF（10 GiB+）ローカルフォルダ読込・変換・推論完走検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「大容量 GGUF（10 GiB+）ローカルフォルダ読込・変換・推論完走検証」を検証・記録する。

### T2738 [中][実機][Windows] Windows NVIDIA Chrome / Edge: GPU ドライバ TDR 回避・長時間生成（4K コンテキスト）安定性検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「GPU ドライバ TDR 回避・長時間生成（4K コンテキスト）安定性検証」を検証・記録する。

### T2739 [中][実機][Windows] Windows NVIDIA Chrome / Edge: RAG 大量ソースコード添付（50+ ファイル）時のハイブリッド検索速度検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「RAG 大量ソースコード添付（50+ ファイル）時のハイブリッド検索速度検証」を検証・記録する。

### T2740 [中][実機][Windows] Windows NVIDIA Chrome / Edge: OpenAI 互換クライアント接続・ローカル MCP サーバ連携 E2E 検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Windows NVIDIA Chrome / Edge での「OpenAI 互換クライアント接続・ローカル MCP サーバ連携 E2E 検証」を検証・記録する。

### T2741 [中][実機][Firefox] Desktop Firefox (Linux / Windows): 64-bit WASM（memory64）+ `SharedArrayBuffer` + `Atomics.wait` 並列推論検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「64-bit WASM（memory64）+ `SharedArrayBuffer` + `Atomics.wait` 並列推論検証」を検証・記録する。

### T2742 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Firefox WebGPU（wgpu/naga バックエンド）での全シェーダコンパイル通過検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「Firefox WebGPU（wgpu/naga バックエンド）での全シェーダコンパイル通過検証」を検証・記録する。

### T2743 [中][実機][Firefox] Desktop Firefox (Linux / Windows): OPFS `createSyncAccessHandle` 排他制御とワーカー終了時クローズ整合検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「OPFS `createSyncAccessHandle` 排他制御とワーカー終了時クローズ整合検証」を検証・記録する。

### T2744 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Web Speech API 非対応環境でのオフライン ASR 代替導線動作確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「Web Speech API 非対応環境でのオフライン ASR 代替導線動作確認」を検証・記録する。

### T2745 [中][実機][Firefox] Desktop Firefox (Linux / Windows): PDF / 音声 / 画像添付・履歴エクスポート・チェックポイント転送 E2E 検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「PDF / 音声 / 画像添付・履歴エクスポート・チェックポイント転送 E2E 検証」を検証・記録する。

### T2746 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Firefox 厳格トラッキング防止（ETP）有効時の CDN / HF 取得動作確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「Firefox 厳格トラッキング防止（ETP）有効時の CDN / HF 取得動作確認」を検証・記録する。

### T2747 [中][実機][Firefox] Desktop Firefox (Linux / Windows): 日本語 IME（Mozc / MS-IME）変換確定時 Enter 誤送信防止確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「日本語 IME（Mozc / MS-IME）変換確定時 Enter 誤送信防止確認」を検証・記録する。

### T2748 [中][実機][Firefox] Desktop Firefox (Linux / Windows): ダーク/ライトテーマ・`forced-colors`・ズーム 200% 表示崩れゼロ確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「ダーク/ライトテーマ・`forced-colors`・ズーム 200% 表示崩れゼロ確認」を検証・記録する。

### T2749 [中][実機][Firefox] Desktop Firefox (Linux / Windows): マルチタブ排他ロックとタブ強制閉鎖時のロック解放確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「マルチタブ排他ロックとタブ強制閉鎖時のロック解放確認」を検証・記録する。

### T2750 [中][実機][Firefox] Desktop Firefox (Linux / Windows): Firefox Translations 内蔵モデルとの速度・品質ベンチ比較記録 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき Desktop Firefox (Linux / Windows) での「Firefox Translations 内蔵モデルとの速度・品質ベンチ比較記録」を検証・記録する。

### T2751 [中][実機][macOS] macOS Safari / Apple Silicon: 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM + WebGPU 完走検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM + WebGPU 完走検証」を検証・記録する。

### T2752 [中][実機][macOS] macOS Safari / Apple Silicon: Metal バックエンド WebGPU での f16 / パイプライン共有コールドスタート短縮計測 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「Metal バックエンド WebGPU での f16 / パイプライン共有コールドスタート短縮計測」を検証・記録する。

### T2753 [中][実機][macOS] macOS Safari / Apple Silicon: Safari `MemoryPressureHandler`（`T506`）上限手前の安全警告しきい値検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「Safari `MemoryPressureHandler`（`T506`）上限手前の安全警告しきい値検証」を検証・記録する。

### T2754 [中][実機][macOS] macOS Safari / Apple Silicon: VoiceOver スクリーンリーダーでのチャット操作・ライブリージョン読み上げ確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「VoiceOver スクリーンリーダーでのチャット操作・ライブリージョン読み上げ確認」を検証・記録する。

### T2755 [中][実機][macOS] macOS Safari / Apple Silicon: macOS Safari での OPFS 永続性・7 日間 ITP 対策リカバリ確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「macOS Safari での OPFS 永続性・7 日間 ITP 対策リカバリ確認」を検証・記録する。

### T2756 [中][実機][macOS] macOS Safari / Apple Silicon: トラックパッド横スワイプによる意図しない履歴戻り誤発火防止確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「トラックパッド横スワイプによる意図しない履歴戻り誤発火防止確認」を検証・記録する。

### T2757 [中][実機][macOS] macOS Safari / Apple Silicon: Retina ディスプレイでの SVG / KaTeX / コードハイライト描画品質確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「Retina ディスプレイでの SVG / KaTeX / コードハイライト描画品質確認」を検証・記録する。

### T2758 [中][実機][macOS] macOS Safari / Apple Silicon: ローカルディレクトリ読込非対応時の代替ファイル選択導線確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「ローカルディレクトリ読込非対応時の代替ファイル選択導線確認」を検証・記録する。

### T2759 [中][実機][macOS] macOS Safari / Apple Silicon: 埋め込み `<pyodide-llm>` コンポーネントの Safari Shadow DOM 隔離確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「埋め込み `<pyodide-llm>` コンポーネントの Safari Shadow DOM 隔離確認」を検証・記録する。

### T2760 [中][実機][macOS] macOS Safari / Apple Silicon: `/decide/` 判定ページの Apple Silicon 推奨モデル精度確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき macOS Safari / Apple Silicon での「`/decide/` 判定ページの Apple Silicon 推奨モデル精度確認」を検証・記録する。

### T2761 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): `deviceMemory=4` 検知による int6 自動選択と GPU 単独配置遷移確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「`deviceMemory=4` 検知による int6 自動選択と GPU 単独配置遷移確認」を検証・記録する。

### T2762 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 1B〜2B モデルの CPU Relaxed SIMD 並列推論とメモリピーク <= 2.5 GiB 確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「1B〜2B モデルの CPU Relaxed SIMD 並列推論とメモリピーク <= 2.5 GiB 確認」を検証・記録する。

### T2763 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 3B+ モデル選択時のメモリ警告・安全なフォールバック動作検証 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「3B+ モデル選択時のメモリ警告・安全なフォールバック動作検証」を検証・記録する。

### T2764 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): タッチ画面＋物理キーボード併用時の `keyboard-open` 誤発動防止確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「タッチ画面＋物理キーボード併用時の `keyboard-open` 誤発動防止確認」を検証・記録する。

### T2765 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 狭い eMMC ストレージ環境での OPFS クォータ警告とキャッシュ掃除確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「狭い eMMC ストレージ環境での OPFS クォータ警告とキャッシュ掃除確認」を検証・記録する。

### T2766 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): オフライン学習・翻訳ユースケースでの 30 分連続利用安定性確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「オフライン学習・翻訳ユースケースでの 30 分連続利用安定性確認」を検証・記録する。

### T2767 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): 低帯域 Wi-Fi 環境での 8 MiB 分割レジュームダウンロード動作確認 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「低帯域 Wi-Fi 環境での 8 MiB 分割レジュームダウンロード動作確認」を検証・記録する。

### T2768 [中][実機][Chromebook] ARM Chromebook (deviceMemory=4): `/benchmark/?run=quick` 実測 JSON 採取と `docs/notes/benchmarks/` 記録 — 状態: **未着手**
- 背景: ターゲット実機マトリクス（`docs/notes/owner-devices.md`）に基づき ARM Chromebook (deviceMemory=4) での「`/benchmark/?run=quick` 実測 JSON 採取と `docs/notes/benchmarks/` 記録」を検証・記録する。

### T2769 [高][互換][ブラウザ] クロスブラウザ互換テスト: Popover API (`popover="auto"` / `:popover-open` / `beforetoggle` / `toggle`) — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「Popover API (`popover="auto"` / `:popover-open` / `beforetoggle` / `toggle`)」の挙動差がないことを自動検証する。

### T2770 [高][互換][ブラウザ] クロスブラウザ互換テスト: CSS `100dvh`・`svh`・`lvh` と `visualViewport` 同期 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「CSS `100dvh`・`svh`・`lvh` と `visualViewport` 同期」の挙動差がないことを自動検証する。

### T2771 [高][互換][ブラウザ] クロスブラウザ互換テスト: CSS `env(safe-area-inset-*)` と `viewport-fit=cover` — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「CSS `env(safe-area-inset-*)` と `viewport-fit=cover`」の挙動差がないことを自動検証する。

### T2772 [高][互換][ブラウザ] クロスブラウザ互換テスト: `focus({ preventScroll: true })` によるスクロール跳ね抑制 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`focus({ preventScroll: true })` によるスクロール跳ね抑制」の挙動差がないことを自動検証する。

### T2773 [高][互換][ブラウザ] クロスブラウザ互換テスト: `MutationObserver` マイクロタスク負荷と無限ループ防止 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`MutationObserver` マイクロタスク負荷と無限ループ防止」の挙動差がないことを自動検証する。

### T2774 [高][互換][ブラウザ] クロスブラウザ互換テスト: OPFS `navigator.storage.getDirectory()` と `createSyncAccessHandle()` — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「OPFS `navigator.storage.getDirectory()` と `createSyncAccessHandle()`」の挙動差がないことを自動検証する。

### T2775 [高][互換][ブラウザ] クロスブラウザ互換テスト: Web Locks API `navigator.locks.request()` 排他とタイムアウト — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「Web Locks API `navigator.locks.request()` 排他とタイムアウト」の挙動差がないことを自動検証する。

### T2776 [高][互換][ブラウザ] クロスブラウザ互換テスト: `BroadcastChannel` マルチタブ状態同期とメッセージ順序 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`BroadcastChannel` マルチタブ状態同期とメッセージ順序」の挙動差がないことを自動検証する。

### T2777 [高][互換][ブラウザ] クロスブラウザ互換テスト: `SharedArrayBuffer` と `Atomics.wait` / `Atomics.notify` — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`SharedArrayBuffer` と `Atomics.wait` / `Atomics.notify`」の挙動差がないことを自動検証する。

### T2778 [高][互換][ブラウザ] クロスブラウザ互換テスト: WASM64 (`memory64`) バイナリロードと 4 GiB 境界アクセス — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「WASM64 (`memory64`) バイナリロードと 4 GiB 境界アクセス」の挙動差がないことを自動検証する。

### T2779 [高][互換][ブラウザ] クロスブラウザ互換テスト: WASM Relaxed SIMD 機能検出と標準 SIMD フォールバック — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「WASM Relaxed SIMD 機能検出と標準 SIMD フォールバック」の挙動差がないことを自動検証する。

### T2780 [高][互換][ブラウザ] クロスブラウザ互換テスト: WebGPU `shader-f16` / `subgroups` / `packed_4x8_integer_dot_product` 検出 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「WebGPU `shader-f16` / `subgroups` / `packed_4x8_integer_dot_product` 検出」の挙動差がないことを自動検証する。

### T2781 [高][互換][ブラウザ] クロスブラウザ互換テスト: WebGPU `createComputePipelineAsync` 並列コンパイルとエラー捕捉 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「WebGPU `createComputePipelineAsync` 並列コンパイルとエラー捕捉」の挙動差がないことを自動検証する。

### T2782 [高][互換][ブラウザ] クロスブラウザ互換テスト: WebGPU `device.lost` リカバリと CPU 自動フォールバック — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「WebGPU `device.lost` リカバリと CPU 自動フォールバック」の挙動差がないことを自動検証する。

### T2783 [高][互換][ブラウザ] クロスブラウザ互換テスト: `MediaRecorder` 音声録音 MIME 交渉と `AudioContext.decodeAudioData` — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`MediaRecorder` 音声録音 MIME 交渉と `AudioContext.decodeAudioData`」の挙動差がないことを自動検証する。

### T2784 [高][互換][ブラウザ] クロスブラウザ互換テスト: `createImageBitmap` による高解像度画像リサイズと EXIF 回転保持 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`createImageBitmap` による高解像度画像リサイズと EXIF 回転保持」の挙動差がないことを自動検証する。

### T2785 [高][互換][ブラウザ] クロスブラウザ互換テスト: クリップボード `navigator.clipboard.writeText` / 画像 `paste` イベント — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「クリップボード `navigator.clipboard.writeText` / 画像 `paste` イベント」の挙動差がないことを自動検証する。

### T2786 [高][互換][ブラウザ] クロスブラウザ互換テスト: File System Access API (`showOpenFilePicker` / `showDirectoryPicker`) フォールバック — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「File System Access API (`showOpenFilePicker` / `showDirectoryPicker`) フォールバック」の挙動差がないことを自動検証する。

### T2787 [高][互換][ブラウザ] クロスブラウザ互換テスト: `Intl.Segmenter` 日本語文・単語境界分割の互換フォールバック — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`Intl.Segmenter` 日本語文・単語境界分割の互換フォールバック」の挙動差がないことを自動検証する。

### T2788 [高][互換][ブラウザ] クロスブラウザ互換テスト: ES Module Web Worker (`new Worker(url, { type: 'module' })`) 起動とエラー捕捉 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「ES Module Web Worker (`new Worker(url, { type: 'module' })`) 起動とエラー捕捉」の挙動差がないことを自動検証する。

### T2789 [高][互換][ブラウザ] クロスブラウザ互換テスト: `AbortController` / `AbortSignal.timeout()` のネットワーク・推論中断 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`AbortController` / `AbortSignal.timeout()` のネットワーク・推論中断」の挙動差がないことを自動検証する。

### T2790 [高][互換][ブラウザ] クロスブラウザ互換テスト: CSS `:has()` / `@layer` / コンテナクエリ（`@container`）互換確認 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「CSS `:has()` / `@layer` / コンテナクエリ（`@container`）互換確認」の挙動差がないことを自動検証する。

### T2791 [高][互換][ブラウザ] クロスブラウザ互換テスト: Shadow DOM 埋め込み時の CSS 変数継承とフォント適用 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「Shadow DOM 埋め込み時の CSS 変数継承とフォント適用」の挙動差がないことを自動検証する。

### T2792 [高][互換][ブラウザ] クロスブラウザ互換テスト: `performance.now()` 精度（COI 有効/無効時の丸め粒度差）耐性 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`performance.now()` 精度（COI 有効/無効時の丸め粒度差）耐性」の挙動差がないことを自動検証する。

### T2793 [高][互換][ブラウザ] クロスブラウザ互換テスト: `TextDecoder('utf-8', { stream: true })` マルチバイト分割復号 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`TextDecoder('utf-8', { stream: true })` マルチバイト分割復号」の挙動差がないことを自動検証する。

### T2794 [高][互換][ブラウザ] クロスブラウザ互換テスト: IndexedDB バージョンアップグレード・トランザクション中断耐性 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「IndexedDB バージョンアップグレード・トランザクション中断耐性」の挙動差がないことを自動検証する。

### T2795 [高][互換][ブラウザ] クロスブラウザ互換テスト: `navigator.storage.estimate()` / `persist()` の非対応ブラウザフォールバック — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`navigator.storage.estimate()` / `persist()` の非対応ブラウザフォールバック」の挙動差がないことを自動検証する。

### T2796 [高][互換][ブラウザ] クロスブラウザ互換テスト: URL `searchParams` の日本語・長大クエリエンコード/デコード往復 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「URL `searchParams` の日本語・長大クエリエンコード/デコード往復」の挙動差がないことを自動検証する。

### T2797 [高][互換][ブラウザ] クロスブラウザ互換テスト: `ResizeObserver` ループ警告（ResizeObserver loop completed）抑止確認 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`ResizeObserver` ループ警告（ResizeObserver loop completed）抑止確認」の挙動差がないことを自動検証する。

### T2798 [高][互換][ブラウザ] クロスブラウザ互換テスト: タッチイベントとポインタイベント（`pointerdown` / `click`）の二重発火防止 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「タッチイベントとポインタイベント（`pointerdown` / `click`）の二重発火防止」の挙動差がないことを自動検証する。

### T2799 [高][互換][ブラウザ] クロスブラウザ互換テスト: `prefers-color-scheme`・`prefers-reduced-motion`・`forced-colors` メディアクエリ — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`prefers-color-scheme`・`prefers-reduced-motion`・`forced-colors` メディアクエリ」の挙動差がないことを自動検証する。

### T2800 [高][互換][ブラウザ] クロスブラウザ互換テスト: `pagehide` / `visibilitychange` でのリソース解放と状態永続化 — 状態: **未着手**
- 背景: Chromium / Firefox / WebKit 3 エンジン間で「`pagehide` / `visibilitychange` でのリソース解放と状態永続化」の挙動差がないことを自動検証する。

### T2801 [最優先][セキュリティ] 厳格な Content-Security-Policy（CSP: `script-src`, `worker-src`, `connect-src`, `object-src 'none'`）下での全機能動作検証と違反レポートゼロ確認 — 状態: **未着手**
- 背景: XSS 攻撃面を最小化しつつ Pyodide WASM 実行と完全両立させる。

### T2802 [高][セキュリティ] Markdown + KaTeX + Shiki + DOMPurify 描画経路への OWASP XSS ペイロード 50 パターン自動回帰テスト追加 — 状態: **未着手**
- 背景: 悪意あるプロンプト注入やモデル出力による任意 JS 実行を完全に封じる。

### T2803 [高][セキュリティ] Python サンドボックス（`tools.py`）での危険モジュール（`os`, `subprocess`, `socket`, `ctypes`, `importlib`）遮断・エスケープ試行テスト拡充 — 状態: **未着手**
- 背景: 生成コード実行時のブラウザ環境保護を徹底する。

### T2804 [高][セキュリティ] 外部 URL / HF リポジトリ入力に対する SSRF 的挙動・`file://` / `javascript:` / `data:` スキーム拒否バリデーション強化 — 状態: **未着手**
- 背景: 不正スキーム読込による予期せぬ動作を防ぐ。

### T2805 [高][セキュリティ] 完全ローカル推論保証（モデル・会話履歴・添付資料が推論中に一切外部送信されないことのネットワーク監視 E2E テスト） — 状態: **未着手**
- 背景: プライバシー重視ユーザーへの最も重要な約束を CI で継続証明する。

### T2806 [高][セキュリティ] HF アクセストークン・OpenAI API キー・MCP 認証情報の `localStorage` / `sessionStorage` / URL / 診断ログ非漏洩監査 — 状態: **未着手**
- 背景: 認証情報の誤永続化・誤共有を防ぐ。

### T2807 [高][セキュリティ] 埋め込み `<pyodide-llm>` / `embed-bridge.ts` の `postMessage` スキーマ検証・オリジン許可リスト・レート制限テスト — 状態: **未着手**
- 背景: クロスオリジン埋め込み悪用を防ぐ。

### T2808 [中][セキュリティ] RAG 添付ドキュメント内のプロンプトインジェクション文字列をシステム指示から分離するデリミタ・エスケープ設計検証 — 状態: **未着手**
- 背景: 外部文書読込時の間接プロンプトインジェクション耐性を高める。

### T2809 [中][セキュリティ] ZIP / TAR / 破損画像 / 破損 PDF（Zip Bomb / Decompression Bomb）添付時の展開サイズ上限ガード検証 — 状態: **未着手**
- 背景: 数 KB の圧縮爆弾でブラウザ RAM が枯渇する攻撃を防ぐ。

### T2810 [中][セキュリティ] Jinja2 チャットテンプレートサンドボックスでの属性アクセス（`__class__`, `__subclasses__`, `__globals__`）遮断テスト — 状態: **未着手**
- 背景: 不正 GGUF テンプレートによる SSTI を完全に防ぐ。

### T2811 [中][セキュリティ] ローカル保存済み履歴 JSON インポート時のプロトタイプ汚染・巨大ネスト JSON によるスタックオーバーフロー防御 — 状態: **未着手**
- 背景: 外部共有履歴ファイルの安全な取り込みを保証する。

### T2812 [中][セキュリティ] OPFS / IndexedDB データ完全消去（「全データリセット」）後に残存キャッシュ・履歴・設定がゼロであることの検証 — 状態: **未着手**
- 背景: 共有端末利用後の確実なデータ消去を保証する。

### T2813 [中][セキュリティ] サブオリジン・iframe `sandbox` 属性下での安全なエラー表示と権限不足フォールバック検証 — 状態: **未着手**
- 背景: 制限付き埋め込み環境でのクラッシュを防ぐ。

### T2814 [中][セキュリティ] 診断レポート（`support_report.py`）のユーザー名・ホスト名・ファイルパス・プロンプト本文自動マスキング網羅テスト — 状態: **未着手**
- 背景: バグ報告時の意図しない情報流出を防ぐ。

### T2815 [中][セキュリティ] 依存 CDN（Pyodide / HF）障害や改ざんリスクに対するチェックサム・SRI 検証可能範囲の調査と設計記録 — 状態: **未着手**
- 背景: 外部アセット読込の信頼性を評価する。

### T2816 [中][RAG] RAG ハイブリッド検索での英語・日本語・ソースコード混在文書スコア正規化（min-max vs z-score vs RRF）比較テスト — 状態: **未着手**
- 背景: 言語混在資料での検索偏りを改善する。

### T2817 [中][RAG] RAG チャンクサイズ（256/512/1024 トークン）とオーバーラップ比率の回答品質・速度トレードオフ評価 — 状態: **未着手**
- 背景: 既定チャンキング設定の妥当性を裏付ける。

### T2818 [中][RAG] RAG 引用番号（`[1]`, `[2]`）と実チャンク配列の 1 対 1 整合・存在しない番号参照時の安全表示テスト — 状態: **未着手**
- 背景: モデルの幻覚引用番号クリックで例外が出ないようにする。

### T2819 [中][RAG] Markdown 表・見出し階層（H1〜H3）をメタデータとして各チャンクに引き継ぐコンテキスト強化テスト — 状態: **未着手**
- 背景: 表やセクション途中の断片でも文脈を失わずに検索できるようにする。

### T2820 [中][RAG] 同一ファイル名で内容が異なる複数ドキュメント添付時の内部 ID 衝突防止テスト — 状態: **未着手**
- 背景: 同名ファイル上書きによる誤引用を防ぐ。

### T2821 [中][RAG] 空白・バイナリ・暗号化 PDF 添付時の明確なエラー表示とインデックス非汚染テスト — 状態: **未着手**
- 背景: 読めないファイル混入で他文書の検索まで壊れるのを防ぐ。

### T2822 [中][RAG] RAG 有効状態でのブランチ切替・再生成時の検索結果スナップショット再現性テスト — 状態: **未着手**
- 背景: 再生成時に意図せず検索前提が変わる混乱を防ぐ。

### T2823 [低][RAG] RAG インデックスのインクリメンタル追加・個別ファイル削除時の再構築コスト最小化 — 状態: **未着手**
- 背景: 1 ファイル追加ごとに全ファイル再埋め込みする無駄を省く。

### T2824 [低][RAG] RAG クエリ拡張（会話履歴の代名詞解決・キーワード抽出）の小型モデル向け軽量実装評価 — 状態: **未着手**
- 背景: 「それについて詳しく」等のフォローアップ質問検索精度を高める。

### T2825 [低][RAG] RAG 検索結果 0 件（関連度しきい値未満）時のフォールバックプロンプト（資料外であることを明示）検証 — 状態: **未着手**
- 背景: 無関係チャンク注入による誤回答を防ぐ。

### T2826 [低][RAG] CSV / TSV 添付時のヘッダ行を各チャンク先頭へ自動付与する表形式チャンカーテスト — 状態: **未着手**
- 背景: 表の後半行でも列名を失わずに回答できるようにする。

### T2827 [低][RAG] JSON / YAML 設定ファイル添付時のパス階層（`a.b.c`）保持チャンキングテスト — 状態: **未着手**
- 背景: 設定ファイル質問の正確性を上げる。

### T2828 [低][RAG] ソースコード添付時の関数名・クラス名シンボリック索引ブースト評価 — 状態: **未着手**
- 背景: 関数名検索の再現率を高める。

### T2829 [低][RAG] RAG 埋め込み次元不一致（モデル切替後）時の自動再インデックスと通知テスト — 状態: **未着手**
- 背景: 別埋め込み空間のベクトル比較エラーを防ぐ。

### T2830 [低][RAG] RAG 添付ドキュメント一覧のキーボード操作・一括削除・サイズ合計表示の a11y 検証 — 状態: **未着手**
- 背景: 支援技術での RAG 操作性を確保する。

### T2831 [中][構造化出力] JSON Schema `enum` / `const` / `integer` / `number`（負数・指数表記）制約の厳密準拠テスト — 状態: **未着手**
- 背景: 数値・列挙型出力のフォーマット崩れを防ぐ。

### T2832 [中][構造化出力] JSON Schema `minItems` / `maxItems` / `uniqueItems` 配列制約の検証テスト拡充 — 状態: **未着手**
- 背景: 件数指定リスト生成の精度を高める。

### T2833 [中][構造化出力] JSON Schema `required` / `additionalProperties: false` による余分キー抑止テスト — 状態: **未着手**
- 背景: 厳格な API 出力契約を満たす。

### T2834 [中][構造化出力] JSON Schema 文字列内エスケープ（`"`, `\`, `\n`, `\uXXXX`, 日本語 UTF-8）の文法受理テスト — 状態: **未着手**
- 背景: 日本語や改行を含む JSON 生成での詰まりを防ぐ。

### T2835 [中][構造化出力] GBNF 文法エラー時の行番号・列番号付き分かりやすい構文エラー表示テスト — 状態: **未着手**
- 背景: カスタム文法作成時のデバッグを容易にする。

### T2836 [中][構造化出力] 文法制約有効時の Speculative Decoding 整合（ドラフトトークンの文法検証・棄却）テスト — 状態: **未着手**
- 背景: 高速化機能と構造化出力の併用安全性を保証する。

### T2837 [中][構造化出力] Thinking モデル（`<think>...</think>`）＋ JSON Schema 制約併用時の思考部分自由生成→回答部分厳格制約テスト — 状態: **未着手**
- 背景: 推論モデルで構造化出力が破綻しないようにする。

### T2838 [低][構造化出力] 文法オートマトン状態キャッシュによる繰り返し JSON 生成時のコンパイル時間ゼロ化検証 — 状態: **未着手**
- 背景: バッチ構造化抽出を高速化する。

### T2839 [低][構造化出力] 深いネスト JSON（深さ 8 以上）での再帰制限・スタック安全ガードテスト — 状態: **未着手**
- 背景: 極端なスキーマでのスタック溢れを防ぐ。

### T2840 [低][構造化出力] TypeScript 型定義またはサンプル JSON からの簡易 JSON Schema 自動推定ヘルパ検討 — 状態: **未着手**
- 背景: ユーザーの構造化出力設定負担を下げる。

### T2841 [低][構造化出力] 構造化出力結果のテーブルプレビュー・JSON/CSV ワンクリックダウンロード UI 検討 — 状態: **未着手**
- 背景: 抽出データの二次利用をスムーズにする。

### T2842 [低][構造化出力] 正規表現 `pattern` 制約の文字クラス（Unicode プロパティ・日本語範囲）対応境界テスト — 状態: **未着手**
- 背景: 日本語パターン制約での予期せぬ失敗を防ぐ。

### T2843 [低][構造化出力] JSON Schema `date` / `date-time` / `email` / `uri` フォーマットプリセットの文法テスト — 状態: **未着手**
- 背景: 頻出フォーマットの品質を保証する。

### T2844 [低][構造化出力] ストリーミング中の部分 JSON ライブバリデーションと完了時 100% 適合バッジ表示 — 状態: **未着手**
- 背景: 出力の妥当性を視覚的に伝える。

### T2845 [低][構造化出力] 複数オブジェクト連続出力（JSONL / NDJSON）文法モードのテスト追加 — 状態: **未着手**
- 背景: 大量レコード抽出ニーズに対応する。

### T2846 [中][ツール] 並列ツール呼び出し（1 ターンで複数 `tool_calls` 出力）のパース・順次実行・結果マージテスト — 状態: **未着手**
- 背景: 複数ツール同時要求モデルへの対応を堅牢化する。

### T2847 [中][ツール] ツール実行タイムアウト時のモデルへの構造化タイムアウト結果返却と会話継続テスト — 状態: **未着手**
- 背景: 1 つのツール遅延で会話全体が壊れないようにする。

### T2848 [中][ツール] ツール実行結果が巨大（100 KB 超）な場合のトークン予算内自動トランケート＋省略注記テスト — 状態: **未着手**
- 背景: 巨大なツール出力がコンテキストを破壊するのを防ぐ。

### T2849 [中][ツール] ツールスキーマの省略可能パラメータ（default 値・null 許容）補完テスト — 状態: **未着手**
- 背景: モデルの引数省略による実行エラーを減らす。

### T2850 [中][MCP] MCP SSE / Streamable HTTP トランスポート再接続・ハートビート・セッション終了クリーンアップテスト — 状態: **未着手**
- 背景: 不安定なローカル接続でも MCP 連携を安定維持する。

### T2851 [中][MCP] MCP サーバから取得したツール定義の名称衝突（内蔵ツールと同名）解決ルールテスト — 状態: **未着手**
- 背景: ツール名重複による誤ディスパッチを防ぐ。

### T2852 [中][MCP] MCP ツール実行前のユーザー承認ダイアログ（引数プレビュー・拒否時フィードバック）UI テスト — 状態: **未着手**
- 背景: 外部副作用を持つツールの安全制御を保証する。

### T2853 [中][コード実行] Python サンドボックスの `matplotlib` 非対話バックエンド（Agg）PNG 生成とメモリ解放テスト — 状態: **未着手**
- 背景: グラフ生成の連続実行でメモリリークしないことを保証する。

### T2854 [中][コード実行] Python サンドボックスの `stdout` / `stderr` 出力バイト上限（例: 64 KB）打ち切りテスト — 状態: **未着手**
- 背景: `while True: print('x')` による UI フリーズを防ぐ。

### T2855 [中][コード実行] Python サンドボックスの実行時間計測・キャンセルボタン即時停止テスト — 状態: **未着手**
- 背景: 長時間計算をユーザーが自在に止められるようにする。

### T2856 [低][ツール] 内蔵計算ツール（高精度 `Decimal` / 数式評価）のゼロ除算・巨大指数（`10**10**10`）防御テスト — 状態: **未着手**
- 背景: DoS 的計算入力を防ぐ。

### T2857 [低][ツール] 内蔵日時ツールにおけるユーザーローカルタイムゾーン反映とテスト用固定時刻注入対応 — 状態: **未着手**
- 背景: 環境非依存の決定論的テストを実現する。

### T2858 [低][MCP] MCP サーバ接続ステータスインジケータ（接続中/切断/エラー）の設定パネル表示整備 — 状態: **未着手**
- 背景: 接続状態を一目で確認できるようにする。

### T2859 [低][コード実行] サンドボックス内で添付 CSV / JSON ファイルを読み取り専用マウントしてデータ分析できる連携検証 — 状態: **未着手**
- 背景: ローカルデータ分析ユースケースを安全に強化する。

### T2860 [低][コード実行] サンドボックスリセット（「Python 状態を初期化」）ボタンと変数クリア確認テスト — 状態: **未着手**
- 背景: セッション汚染をワンタップで解消できるようにする。

### T2861 [中][マルチモーダル] 複数画像（2〜4 枚）同時添付時のプロンプトトークン配置順とモデル別比較応答テスト — 状態: **未着手**
- 背景: 複数画像比較質問の精度を守る。

### T2862 [中][マルチモーダル] 極端なアスペクト比画像（パノラマ 10:1 / 縦長スクリーンショット 1:10）の安全なタイル分割・リサイズ検証 — 状態: **未着手**
- 背景: スマホの縦長スクショ添付時のクラッシュ・文字潰れを防ぐ。

### T2863 [中][マルチモーダル] モノクロ・グレースケール・CMYK・16-bit PNG 画像の RGB 3 チャネル正規化変換テスト — 状態: **未着手**
- 背景: 特殊色空間画像での異常ピクセルを防ぐ。

### T2864 [中][マルチモーダル] 音声ファイル（WAV 8kHz/44.1kHz/48kHz・ステレオ/モノラル・MP3・OGG・M4A）の 16kHz モノラル変換精度テスト — 状態: **未着手**
- 背景: 多様な録音ソースでの ASR 認識率を安定させる。

### T2865 [中][マルチモーダル] ASR 言語自動検出（日英切替）と手動言語指定オーバーライドの結合テスト — 状態: **未着手**
- 背景: 誤検出時にユーザーが即座に言語固定できるようにする。

### T2866 [中][マルチモーダル] ASR タイムスタンプ付き文字起こし結果のクリック位置からの音声頭出し再生 UI 検討 — 状態: **未着手**
- 背景: 音声確認体験を高める。

### T2867 [中][マルチモーダル] 動画添付時の音声トラック（ASR）＋キーフレーム（Vision）複合抽出パイプラインのメモリ上限検証 — 状態: **未着手**
- 背景: 動画質問時のモバイル OOM を防ぐ。

### T2868 [中][マルチモーダル] Vision 非対応モデルへ切替時に添付済み画像がある場合の明確な警告・退避 UX テスト — 状態: **未着手**
- 背景: サイレント無視によるユーザー混乱を防ぐ。

### T2869 [中][翻訳] 翻訳モデルの句読点正規化（全角/半角・引用符・括弧対応）と数値・単位保持テスト — 状態: **未着手**
- 背景: 技術・ビジネス文書の誤訳を減らす。

### T2870 [中][翻訳] 翻訳履歴の軽量ローカル保存と直近翻訳ペアのワンタップ再呼出検討 — 状態: **未着手**
- 背景: 反復翻訳作業の効率を上げる。

### T2871 [中][翻訳] 長文翻訳時の段落単位並列/逐次ストリーミングと途中キャンセル即応テスト — 状態: **未着手**
- 背景: 長い記事翻訳の待ち時間体感を改善する。

### T2872 [中][翻訳] 日英翻訳モデル `ja-en-3.0` vs `ja-en-3.1` の品質・速度比較ベンチと既定選択基準記録 — 状態: **未着手**
- 背景: 最新モデル選択の妥当性を裏付ける。

### T2873 [中][UX] 会話履歴のエクスポート形式（Markdown / JSON / Plain Text）それぞれの整形品質と文字コード（UTF-8）テスト — 状態: **未着手**
- 背景: エクスポート結果の再利用性を高める。

### T2874 [中][UX] メッセージ単位の「編集して再送信」「ここから分岐」「コピー」「削除」操作の状態整合テスト — 状態: **未着手**
- 背景: 会話編集操作のバグを防ぐ。

### T2875 [中][UX] システムプロンプトプリセットのカスタム保存・編集・削除とローカル永続化テスト — 状態: **未着手**
- 背景: 用途別プロンプトの使い回しを快適にする。

### T2876 [中][UX] コンテキスト使用率（`#context-meter`）80% / 95% / 100% 到達時の段階的視覚警告と自動圧縮案内テスト — 状態: **未着手**
- 背景: 上限超過で突然回答が途切れる驚きを防ぐ。

### T2877 [中][UX] 初回モデルダウンロード失敗時の「再試行」「ミラー切替」「別モデル選択」ワンタップ復旧 UI テスト — 状態: **未着手**
- 背景: 失敗からの離脱率を下げる。

### T2878 [中][UX] 生成速度表示（tok/s）の極短応答（1〜3 トークン）時におけるゼロ除算・異常値表示防止テスト — 状態: **未着手**
- 背景: `Infinity tok/s` 等の表示崩れを防ぐ。

### T2879 [中][UX] チャット入力欄ドラフト（未送信テキスト）の誤リロード時一時保持と送信後クリア検討 — 状態: **未着手**
- 背景: モバイルでの意図しないタブ再読込による入力消失を防ぐ。

### T2880 [中][UX] 設定変更（量子化・バックエンド優先・スレッド数）反映タイミングの明示（即時反映 vs 再ロード必要） — 状態: **未着手**
- 背景: 設定が効いていないように見える誤解を防ぐ。

### T2881 [低][マルチモーダル] 画像添付時の推定トークン消費量事前表示（`#context-meter` 反映） — 状態: **未着手**
- 背景: コンテキスト圧迫を送信前に把握できるようにする。

### T2882 [低][マルチモーダル] 音声録音時の簡易レベルメータ表示（無音・マイクミュート検知） — 状態: **未着手**
- 背景: マイクが無音のまま録音してしまう失敗を防ぐ。

### T2883 [低][マルチモーダル] ASR 出力の句読点自動補完・フィラー除去ポストプロセスオプション評価 — 状態: **未着手**
- 背景: 文字起こしの読みやすさを高める。

### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出されたキーフレーム一覧確認）UI 検討 — 状態: **未着手**
- 背景: モデルが見ているフレームをユーザーが確認できるようにする。

### T2885 [低][マルチモーダル] TTS 読み上げ中の現在読み上げ段落ハイライト表示検討 — 状態: **未着手**
- 背景: 長文読み上げ時の追従性を高める。

### T2886 [低][翻訳] 選択テキストの部分翻訳ショートカット（チャット出力内の英文を部分選択して翻訳）検討 — 状態: **未着手**
- 背景: 英語モデル応答の読解を助ける。

### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対応バッジのモデルピッカー明示 — 状態: **未着手**
- 背景: 翻訳機能の発見性を高める。

### T2888 [低][UX] 会話タイトル自動生成（先頭ユーザーメッセージ要約・ローカル軽量処理）の品質調整 — 状態: **未着手**
- 背景: 履歴一覧の見分けやすさを上げる。

### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小文字・全角/半角ゆらぎ吸収 — 状態: **未着手**
- 背景: 日本語履歴検索の使い勝手を改善する。

### T2890 [低][UX] 比較モード（2 モデル並列出力）での生成時間・tok/s・トークン数並列サマリ表示 — 状態: **未着手**
- 背景: モデル比較判断を直感的にする。

### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブロック・引用・ミュート文字の WCAG AA 余裕確保） — 状態: **未着手**
- 背景: 暗い場所でのスマホ閲覧疲労を減らす。

### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォーカスリング視認性点検 — 状態: **未着手**
- 背景: 明るい屋外でのスマホ視認性を高める。

### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タップ実行」の日英コンテンツ拡充 — 状態: **未着手**
- 背景: 初回体験の分かりやすさを高める。

### T2894 [低][UX] エラーバナーからの「診断情報をコピーして Issue 作成」導線整備 — 状態: **未着手**
- 背景: ユーザーからのバグ報告品質を高める。

### T2895 [低][UX] キーボードフォーカス移動順序（`tabindex` 監査）の全画面通しチェック — 状態: **未着手**
- 背景: キーボード操作時の飛び・迷子を防ぐ。

### T2896 [低][UX] URL ハッシュ/クエリによる設定共有リンク（`?model=...&locale=ja`）の安全バリデーションと往復テスト — 状態: **未着手**
- 背景: 特定モデルへの直リンク共有を確実にする。

### T2897 [低][UX] モバイル PWA 風ホーム画面追加時（`display: standalone`）のセーフエリア・戻る操作互換確認 — 状態: **未着手**
- 背景: Service Worker なしでもホーム画面起動が崩れないようにする。

### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM ノード数増加によるスクロール性能劣化計測と仮想化/折りたたみ検討 — 状態: **未着手**
- 背景: 長期セッションでのモバイル動作軽快さを維持する。

### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデル名メタ行の狭小幅折り返し最適化 — 状態: **未着手**
- 背景: 情報密度と読みやすさを両立する。

### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一（150ms〜200ms ease-out）と reduced-motion 遵守 — 状態: **未着手**
- 背景: UI 全体の操作感に統一感を出す。

### T2901 [低][ドキュメント][鮮度] `docs/notes/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/README.md`（25行・履歴7コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2902 [低][ドキュメント][鮮度] `docs/notes/adding/architecture.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/architecture.md`（13行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2903 [低][ドキュメント][鮮度] `docs/notes/adding/dtype.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/dtype.md`（17行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2904 [低][ドキュメント][鮮度] `docs/notes/adding/failures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/failures.md`（13行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2905 [低][ドキュメント][鮮度] `docs/notes/adding/family.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/family.md`（53行・履歴10コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2906 [低][ドキュメント][鮮度] `docs/notes/adding/file-format.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/file-format.md`（16行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2907 [低][ドキュメント][鮮度] `docs/notes/adding/gguf-sources-tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/gguf-sources-tokenizers.md`（16行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2908 [低][ドキュメント][鮮度] `docs/notes/adding/kernel.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/kernel.md`（15行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2909 [低][ドキュメント][鮮度] `docs/notes/adding/layer-kind.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/layer-kind.md`（16行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2910 [低][ドキュメント][鮮度] `docs/notes/adding/messages-plan-keys.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/messages-plan-keys.md`（13行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2911 [低][ドキュメント][鮮度] `docs/notes/adding/models-list.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/models-list.md`（25行・履歴11コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2912 [低][ドキュメント][鮮度] `docs/notes/adding/runtime-python-page-parts.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/runtime-python-page-parts.md`（12行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2913 [低][ドキュメント][鮮度] `docs/notes/adding/sampling.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/sampling.md`（13行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2914 [低][ドキュメント][鮮度] `docs/notes/adding/shaders.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/shaders.md`（16行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2915 [低][ドキュメント][鮮度] `docs/notes/adding/test-fixtures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/test-fixtures.md`（15行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2916 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/benchmarks/2026-12-03-iphone-safari.md`（156行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2917 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/benchmarks/2026-12-10-iphone-safari.md`（72行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2918 [低][ドキュメント][鮮度] `docs/notes/benchmarks/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/benchmarks/README.md`（17行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2919 [低][ドキュメント][鮮度] `docs/notes/ci-optimization-t918.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/ci-optimization-t918.md`（28行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2920 [低][ドキュメント][鮮度] `docs/notes/dev-setup.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/dev-setup.md`（92行・履歴18コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2921 [低][ドキュメント][鮮度] `docs/notes/learned/cpu-kernels.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/cpu-kernels.md`（25行・履歴6コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2922 [低][ドキュメント][鮮度] `docs/notes/learned/hf-and-conversion.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/hf-and-conversion.md`（24行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2923 [低][ドキュメント][鮮度] `docs/notes/learned/models.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/models.md`（34行・履歴6コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2924 [低][ドキュメント][鮮度] `docs/notes/learned/tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/tokenizers.md`（27行・履歴8コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2925 [低][ドキュメント][鮮度] `docs/notes/learned/webgpu.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/webgpu.md`（38行・履歴11コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2926 [低][ドキュメント][鮮度] `docs/notes/owner-devices.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/owner-devices.md`（39行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2927 [低][ドキュメント][鮮度] `docs/notes/python-ts-boundary.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md`（753行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

### T2928 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/choose.ts / choosing.ts / picker-state.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/choose.ts / choosing.ts / picker-state.ts` に非ホットパスロジックが滞留していないか精査する。

### T2929 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/parameters.ts / presets.ts / fields.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/parameters.ts / presets.ts / fields.ts` に非ホットパスロジックが滞留していないか精査する。

### T2930 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/branches.ts / history.ts / compare.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/branches.ts / history.ts / compare.ts` に非ホットパスロジックが滞留していないか精査する。

### T2931 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/rag-panel.ts / asr-panel.ts / code-interpreter.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/rag-panel.ts / asr-panel.ts / code-interpreter.ts` に非ホットパスロジックが滞留していないか精査する。

### T2932 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/diagnostics.ts / opfs-repair.ts / recovery.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/diagnostics.ts / opfs-repair.ts / recovery.ts` に非ホットパスロジックが滞留していないか精査する。

### T2933 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/checkpoint-transfer.ts / local-loader.ts / folder.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/checkpoint-transfer.ts / local-loader.ts / folder.ts` に非ホットパスロジックが滞留していないか精査する。

### T2934 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/multitab-locks.ts / multitab-sync.ts / offline.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/multitab-locks.ts / multitab-sync.ts / offline.ts` に非ホットパスロジックが滞留していないか精査する。

### T2935 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/decide.tsx / decide-runtime.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/decide.tsx / decide-runtime.ts` に非ホットパスロジックが滞留していないか精査する。

### T2936 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/page/embed-bridge.ts / embed-element.ts / openai-client.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/page/embed-bridge.ts / embed-element.ts / openai-client.ts` に非ホットパスロジックが滞留していないか精査する。

### T2937 [高][Python優先][境界] Python/TS 境界監査（Layer 2）: `src/models/picker-meta.ts / licenses.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/models/picker-meta.ts / licenses.ts` に非ホットパスロジックが滞留していないか精査する。

### T2938 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/forward/engine.ts / gpuside.ts / alone.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/runtime/forward/engine.ts / gpuside.ts / alone.ts` に非ホットパスロジックが滞留していないか精査する。

### T2939 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/gpu/device.ts / block.ts / weights.ts / vision.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/runtime/gpu/device.ts / block.ts / weights.ts / vision.ts` に非ホットパスロジックが滞留していないか精査する。

### T2940 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/worker/runtime.ts / weights.ts / convert.ts / pool.ts` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/runtime/worker/runtime.ts / weights.ts / convert.ts / pool.ts` に非ホットパスロジックが滞留していないか精査する。

### T2941 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/kept/opfs.ts / contracts/` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/runtime/kept/opfs.ts / contracts/` に非ホットパスロジックが滞留していないか精査する。

### T2942 [高][Python優先][境界] Python/TS 境界監査（Layer 3）: `src/runtime/benchmark/sections.ts / nextgen.ts / gpu/` の責務配置と不要 TS ロジックの Python 移行可否精査 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md` の方針に従い、`src/runtime/benchmark/sections.ts / nextgen.ts / gpu/` に非ホットパスロジックが滞留していないか精査する。

### T2943 [中][保守][整理] テスト資産リファクタリング: `モデル変換・GGUF テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `モデル変換・GGUF テスト群` の保守性と実行速度を引き上げる。

### T2944 [中][保守][整理] テスト資産リファクタリング: `量子化・スーパーブロックテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `量子化・スーパーブロックテスト群` の保守性と実行速度を引き上げる。

### T2945 [中][保守][整理] テスト資産リファクタリング: `トークナイザ・テンプレートテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `トークナイザ・テンプレートテスト群` の保守性と実行速度を引き上げる。

### T2946 [中][保守][整理] テスト資産リファクタリング: `サンプラ・文法制約テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `サンプラ・文法制約テスト群` の保守性と実行速度を引き上げる。

### T2947 [中][保守][整理] テスト資産リファクタリング: `RAG・ハイブリッド検索テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `RAG・ハイブリッド検索テスト群` の保守性と実行速度を引き上げる。

### T2948 [中][保守][整理] テスト資産リファクタリング: `ツール呼び出し・MCP・サンドボックステスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `ツール呼び出し・MCP・サンドボックステスト群` の保守性と実行速度を引き上げる。

### T2949 [中][保守][整理] テスト資産リファクタリング: `マルチモーダル（Vision/Audio/ASR/TTS/Video）テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `マルチモーダル（Vision/Audio/ASR/TTS/Video）テスト群` の保守性と実行速度を引き上げる。

### T2950 [中][保守][整理] テスト資産リファクタリング: `翻訳（Marian）テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `翻訳（Marian）テスト群` の保守性と実行速度を引き上げる。

### T2951 [中][保守][整理] テスト資産リファクタリング: `WebGPU・WGSL・Dawn テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `WebGPU・WGSL・Dawn テスト群` の保守性と実行速度を引き上げる。

### T2952 [中][保守][整理] テスト資産リファクタリング: `WASM SIMD・Relaxed・WASM64 テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `WASM SIMD・Relaxed・WASM64 テスト群` の保守性と実行速度を引き上げる。

### T2953 [中][保守][整理] テスト資産リファクタリング: `Worker・OPFS・マルチタブテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `Worker・OPFS・マルチタブテスト群` の保守性と実行速度を引き上げる。

### T2954 [中][保守][整理] テスト資産リファクタリング: `UI・モバイル・a11y・i18n ブラウザテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `UI・モバイル・a11y・i18n ブラウザテスト群` の保守性と実行速度を引き上げる。

### T2955 [中][保守][整理] テスト資産リファクタリング: `ベンチマーク・`/decide/` テスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `ベンチマーク・`/decide/` テスト群` の保守性と実行速度を引き上げる。

### T2956 [中][保守][整理] テスト資産リファクタリング: `埋め込み・CLI・ライセンス・ドキュメントテスト群` の重複ヘルパ統合・高速化・フレーク要因排除 — 状態: **未着手**
- 背景: 600+ ファイル規模になったテスト群のうち `埋め込み・CLI・ライセンス・ドキュメントテスト群` の保守性と実行速度を引き上げる。

### T2957 [中][保守][指標] 品質ダッシュボード指標自動算出: Python 単体テストカバレッジ推移（モジュール別・全体） — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「Python 単体テストカバレッジ推移（モジュール別・全体）」を定期集計・比較可能にする。

### T2958 [中][保守][指標] 品質ダッシュボード指標自動算出: TS `as T` キャスト数・`!` 非 null 数・`SILENT` 例外数推移 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「TS `as T` キャスト数・`!` 非 null 数・`SILENT` 例外数推移」を定期集計・比較可能にする。

### T2959 [中][保守][指標] 品質ダッシュボード指標自動算出: Vite 本番バンドルサイズ（`main.js` / `i18n.js` / `core.js` / `gpu.js` / `index.html`）推移 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「Vite 本番バンドルサイズ（`main.js` / `i18n.js` / `core.js` / `gpu.js` / `index.html`）推移」を定期集計・比較可能にする。

### T2960 [中][保守][指標] 品質ダッシュボード指標自動算出: WASM 21 バイナリ総サイズおよび個別サイズ予算消化率 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「WASM 21 バイナリ総サイズおよび個別サイズ予算消化率」を定期集計・比較可能にする。

### T2961 [中][保守][指標] 品質ダッシュボード指標自動算出: Python 5 分割 ZIP アーカイブサイズ推移 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「Python 5 分割 ZIP アーカイブサイズ推移」を定期集計・比較可能にする。

### T2962 [中][保守][指標] 品質ダッシュボード指標自動算出: WGSL 355+ 生成シェーダ・21+ `.wgsl` モジュールの `naga` 通過率（100% 維持） — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「WGSL 355+ 生成シェーダ・21+ `.wgsl` モジュールの `naga` 通過率（100% 維持）」を定期集計・比較可能にする。

### T2963 [中][保守][指標] 品質ダッシュボード指標自動算出: カタログ 237+ モデルのリンク生存率・メタデータ完備率 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「カタログ 237+ モデルのリンク生存率・メタデータ完備率」を定期集計・比較可能にする。

### T2964 [中][保守][指標] 品質ダッシュボード指標自動算出: 全 16 GitHub Actions ワークフロー成功率・平均所要時間推移 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「全 16 GitHub Actions ワークフロー成功率・平均所要時間推移」を定期集計・比較可能にする。

### T2965 [中][保守][指標] 品質ダッシュボード指標自動算出: ターゲット 6 実機環境（Android / iPhone / Windows / Linux / macOS / Chromebook）の tok/s・コールドスタート推移 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「ターゲット 6 実機環境（Android / iPhone / Windows / Linux / macOS / Chromebook）の tok/s・コールドスタート推移」を定期集計・比較可能にする。

### T2966 [中][保守][指標] 品質ダッシュボード指標自動算出: 変更集中ホットスポット TOP 20 ファイルのチャーン抑制効果 — 状態: **未着手**
- 背景: 継続的な品質劣化防止のため「変更集中ホットスポット TOP 20 ファイルのチャーン抑制効果」を定期集計・比較可能にする。

### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 18 モデル族の対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision / Speculative / Branch）一覧表 — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「全 18 モデル族の対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision / Speculative / Branch）一覧表」を整備する。

### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化形式選択ガイド（f16 / int8 / int6 / Q6_K / Q4_K / IQ / ternary / binary / MXFP4） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「量子化形式選択ガイド（f16 / int8 / int6 / Q6_K / Q4_K / IQ / ternary / binary / MXFP4）」を整備する。

### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイル最適化設計ガイド（iPhone SE 375px・Android 8GB・サーマル・OPFS クォータ） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「モバイル最適化設計ガイド（iPhone SE 375px・Android 8GB・サーマル・OPFS クォータ）」を整備する。

### T2970 [低][ドキュメント][整備] ドキュメント充実化: WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異）」を整備する。

### T2971 [低][ドキュメント][整備] ドキュメント充実化: WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表 — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表」を整備する。

### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集 — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集」を整備する。

### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフライン翻訳・音声入出力・ASR 活用ガイド — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「オフライン翻訳・音声入出力・ASR 活用ガイド」を整備する。

### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限）」を整備する。

### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト戦略ガイド（light / full / browser / gpu-prompt / quant-quality の使い分け） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「テスト戦略ガイド（light / full / browser / gpu-prompt / quant-quality の使い分け）」を整備する。

### T2976 [低][ドキュメント][整備] ドキュメント充実化: コントリビューション・タスク台帳運用クイックリファレンス — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「コントリビューション・タスク台帳運用クイックリファレンス」を整備する。

### T2977 [中][WebGPU][性能] WebGPU パイプラインコンパイル結果のセッション内キャッシュ再利用と再モデル選択時ウォームスタート検証 — 状態: **未着手**
- 背景: 同一アーキテクチャ別量子化モデル切替時のシェーダ再コンパイルを削減する。

### T2978 [中][Python][ビルド] Pyodide 配布ホイール・純 Python 依存パッケージのインポート整合と Python 3.14 互換性継続検証 — 状態: **未着手**
- 背景: 最新 Python 環境でのホイール導入失敗を未然に防ぐ。

### T2979 [中][メモリ][長文] 32K〜64K 長文コンテキスト投入時の KV キャッシュ（FP16 vs Q8_0）ピークメモリ比較と上限ガードテスト — 状態: **未着手**
- 背景: 長文コンテキスト利用時の突然の OOM クラッシュを防ぐ。

### T2980 [中][a11y][E2E] マウス不使用・キーボード操作のみ（Tab / Enter / Escape / 矢印）でのモデル選択→添付→送信→停止→履歴切替フル E2E 検証 — 状態: **未着手**
- 背景: 完全キーボードアクセシビリティをブラウザ E2E で保証する。

### T2981 [中][UI][モバイル] タブレット・折りたたみ端末（768px / 600px 中間幅・分割画面）での 2 ペイン／1 ペイン切替ブレークポイント最適化 — 状態: **未着手**
- 背景: スマホとデスクトップの中間幅でのレイアウト崩れを防ぐ。

### T2982 [中][音声][精度] 44.1 kHz / 48 kHz 録音デバイスの 16 kHz リサンプリングにおける位相・長尺ドリフト検証テスト — 状態: **未着手**
- 背景: 端末マイクのサンプルレート差による ASR タイムスタンプずれを防ぐ。

### T2983 [中][変換][GGUF] 非標準トークナイザ埋め込み GGUF（BPE マージ欠損・カスタム語彙）の安全なフォールバックと警告テスト — 状態: **未着手**
- 背景: 特殊なコミュニティ GGUF 読込時の原因特定を容易にする。

### T2984 [中][ストレージ][並行] OPFS 同時書き込み・読み込み競合（モデル保存中に別タブから一覧参照）のストレステスト追加 — 状態: **未着手**
- 背景: マルチタブ利用時のストレージ破損・ロック失敗を防ぐ。

### T2985 [中][ビルド][再現性] Vite 8 本番ビルドの連続 2 回実行におけるチャンクハッシュ完全一致（決定論的ビルド）検証 — 状態: **未着手**
- 背景: 不要なキャッシュ無効化や CDN 差分膨張を防ぐ。

### T2986 [低][Python][将来] Python 3.14+ での並列実行・型システム拡張（PEP 649 遅延評価アノテーション等）への互換性事前評価 — 状態: **未着手**
- 背景: 将来の Python バージョンアップに備え破壊的変更を先取り確認する。

### T2987 [高][終盤][統合] T1501〜T2990 完了後の全バンドル予算（`main.js <= 45 kB gzip`・WASM 予算・Python ZIP 予算）一斉達成検証 — 状態: **未着手**
- 背景: すべてのサイズ予算ゲートが本番ビルドで緑であることを最終確認する。

### T2988 [高][終盤][統合] 全 Python モジュール（140+）の `pyright` strict・`ruff`・カバレッジ目標・循環インポートゼロ一斉達成検証 — 状態: **未着手**
- 背景: Python 正本基盤の完全性を確認する。

### T2989 [高][終盤][統合] 全 TypeScript モジュール（280+）の `tsc -b`・`0 any`・低キャスト/低 `!`・最小 `SILENT` 例外一斉達成検証 — 状態: **未着手**
- 背景: TS 側グルー層の堅牢性を確認する。

### T2990 [高][終盤][統合] 全 WGSL シェーダ・全 21 WASM カーネルの `naga`・Dawn・Node WASM64・Python 参照数値一致一斉達成検証 — 状態: **未着手**
- 背景: 計算カーネル層の数値完全性を確認する。

### T2991 [高][終盤][統合] 全 237+ カタログモデルのスキーマ・リンク・ライセンス・端末収容判定一斉グリーン確認 — 状態: **未着手**
- 背景: モデルカタログの完全整合を確認する。

### T2992 [高][終盤][統合] 全マルチモーダル（Vision / Audio / ASR / TTS / Video）・RAG・翻訳・構造化出力・MCP・コード実行の総合 E2E 通し確認 — 状態: **未着手**
- 背景: 全応用機能の結合健全性を確認する。

### T2993 [高][終盤][統合] 全セキュリティ・プライバシー（CSP / XSS / サンドボックス / オフライン非送信 / トークン非永続）総合監査 — 状態: **未着手**
- 背景: 安全な一般公開品質を認定する。

### T2994 [高][終盤][実機] Android Xiaomi 13T Pro・iPhone SE Safari・Windows NVIDIA・Firefox・Edge・macOS Safari・ARM Chromebook 全実機最終通過確認 — 状態: **未着手**
- 背景: 全ターゲット実機での実用動作を最終確認する。

### T2995 [高][終盤][CI] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench`, `preview` 等）完全グリーン認定 — 状態: **未着手**
- 背景: CI パイプライン全体の無欠陥動作を認定する。

### T2996 [終盤][マイルストーン] T2500→T3000 期の全アーカイブタスク（`docs/tasks/`）と `CHANGELOG.md`・`TASKS.md` 台帳完全整合チェック — 状態: **未着手**
- 背景: 台帳と変更履歴の完全一致を確認する。

### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在までの技術的負債解消レポート・性能改善総括の作成 — 状態: **未着手**
- 背景: プロジェクト全体の進化を定量記録する。

### T2998 [終盤][マイルストーン] ライブサイト（`https://takano32.github.io/pyodide-llm/`）の本番配信・Lighthouse・Web Vitals・COI 最終実測認定 — 状態: **未着手**
- 背景: 公開サイトの品質基準達成を確認する。

### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）に向けた次世代 WebGPU 拡張・新モデルアーキテクチャ・Python 正本化候補の整理 — 状態: **未着手**
- 背景: 継続的進化の次フェーズを設計する。

### T3000 [終盤][マイルストーン][総合監査] T3000 マイルストーン最終総合認定（全履歴分析・全モジュール網羅・全 CI グリーン・全実機 UX・完全ローカル安全性の統合完了宣言） — 状態: **未着手**
- 背景: T1501〜T2999 の全達成結果を総括し、プロジェクトの新たな安定品質ベースラインを確定する。

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
