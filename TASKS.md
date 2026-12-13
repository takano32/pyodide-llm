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
- [ ] T979 [最優先][UI][Android] Android Chrome（Xiaomi 13T Pro）での `T978` モバイル UI・`MutationObserver` 修正後の実機動作・メモリ・フレームレート検証 — 未着手
  - [ ] T979.1 [最優先][UI] `T978` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T979.1.1 [最優先][モバイル] `T978` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T979.1.2 [最優先][a11y] `T978` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T979.2 [最優先][UI] `T978` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T979.2.1 [最優先][実装] `T978` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T979.2.2 [最優先][i18n] `T978` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T979.3 [高][検証] `T978` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T979.3.1 [高][テスト] `T978` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T979.3.2 [高][ブラウザ] `T978` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T1381 [最優先][CI][検証] デプロイ済み最新サイトに対して `Browsers`（`.github/workflows/browsers.yml`）5 OS マトリクスを実行し `T978` モバイル UI・`mobile-overflow.ts` の全ブラウザ通過を確認 — 未着手
  - [ ] T1381.1 [最優先][CI] `Browsers` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T1381.1.1 [最優先][分析] `Browsers` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T1381.1.2 [最優先][設計] `Browsers` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T1381.2 [最優先][実装] `Browsers` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T1381.2.1 [最優先][実装] `Browsers` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T1381.2.2 [最優先][検証] `Browsers` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T1381.3 [高][CI] `Browsers` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T1381.3.1 [高][CI] `Browsers` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T1381.3.2 [高][記録] `Browsers` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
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
- [ ] T2994 [高][終盤][実機] Android Xiaomi 13T Pro・iPhone SE Safari・Windows NVIDIA・Firefox・Edge・macOS Safari・ARM Chromebook 全実機最終通過確認 — 未着手
  - [ ] T2994.1 [高][準備] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の検証手順・テストケース・計測条件確定 — 未着手
    - [ ] T2994.1.1 [高][設計] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の再現手順・合格基準（速度・メモリ・エラー0・表示崩れ0）定義 — 未着手
    - [ ] T2994.1.2 [高][環境] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の対象端末/ブラウザ版・デバッグ接続（`chrome://inspect` / Web Inspector）準備 — 未着手
  - [ ] T2994.2 [高][検証] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測実行・ログ/JSON 採取・不具合切り分け — 未着手
    - [ ] T2994.2.1 [高][実機] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の通し実行およびコンソール/メモリ/フレームレート/計測 JSON 採取 — 未着手
    - [ ] T2994.2.2 [高][修正] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で検出された端末固有不具合の原因特定と最小修正適用 — 未着手
  - [ ] T2994.3 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の結果アーカイブと自動回帰ゲート反映 — 未着手
    - [ ] T2994.3.1 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測結果を `docs/notes/benchmarks/` および `docs/notes/owner-devices.md` へ反映 — 未着手
    - [ ] T2994.3.2 [中][テスト] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で得た境界条件を契約テスト・ブラウザ E2E へ還元 — 未着手
- [ ] T2995 [高][終盤][CI] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench`, `preview` 等）完全グリーン認定 — 未着手
  - [ ] T2995.1 [高][CI] `deploy` の現行実行ログ・所要時間・失敗要因監査 — 未着手
    - [ ] T2995.1.1 [高][分析] `deploy` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 未着手
    - [ ] T2995.1.2 [高][設計] `deploy` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 未着手
  - [ ] T2995.2 [高][実装] `deploy` のワークフロー／スクリプト改修とローカル再現確認 — 未着手
    - [ ] T2995.2.1 [高][実装] `deploy` の定義更新・エラーハンドリング強化・不要重複コード削除 — 未着手
    - [ ] T2995.2.2 [高][検証] `deploy` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 未着手
  - [ ] T2995.3 [中][CI] `deploy` の GitHub Actions 実走グリーン確認と運用記録 — 未着手
    - [ ] T2995.3.1 [中][CI] `deploy` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 未着手
    - [ ] T2995.3.2 [中][記録] `deploy` の変更点と運用手順を関連ドキュメントへ反映 — 未着手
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
    - [ ] T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 完了
    - [ ] T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 完了
    - [ ] T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 完了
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

### T979 [最優先][UI][Android] Android Chrome（Xiaomi 13T Pro）での `T978` モバイル UI・`MutationObserver` 修正後の実機動作・メモリ・フレームレート検証 — 状態: **未着手**
- 背景: `dbe7c86b` で `src/page/mobile-ui.ts` の無限ループを解消したが、Xiaomi 13T Pro 実機 Chrome でのタップ応答・スクロール・WebGPU 推論並行動作の最終確認が未実施。

#### T979.1 [最優先][UI] `T978` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T979.1.1 [最優先][モバイル] `T978` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T979.1.2 [最優先][a11y] `T978` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T979.2 [最優先][UI] `T978` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T979.2.1 [最優先][実装] `T978` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T979.2.2 [最優先][i18n] `T978` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T979.3 [高][検証] `T978` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T979.3.1 [高][テスト] `T978` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T979.3.2 [高][ブラウザ] `T978` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T1381 [最優先][CI][検証] デプロイ済み最新サイトに対して `Browsers`（`.github/workflows/browsers.yml`）5 OS マトリクスを実行し `T978` モバイル UI・`mobile-overflow.ts` の全ブラウザ通過を確認 — 状態: **未着手**
- 背景: 前回実行は `a9305943` 時点であり、`T978` および `dbe7c86b` 反映後の Chromium / Firefox / WebKit / Chrome / Edge 横断確認を行う。

#### T1381.1 [最優先][CI] `Browsers` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T1381.1.1 [最優先][分析] `Browsers` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T1381.1.2 [最優先][設計] `Browsers` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T1381.2 [最優先][実装] `Browsers` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T1381.2.1 [最優先][実装] `Browsers` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T1381.2.2 [最優先][検証] `Browsers` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T1381.3 [高][CI] `Browsers` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T1381.3.1 [高][CI] `Browsers` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T1381.3.2 [高][記録] `Browsers` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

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

### T2994 [高][終盤][実機] Android Xiaomi 13T Pro・iPhone SE Safari・Windows NVIDIA・Firefox・Edge・macOS Safari・ARM Chromebook 全実機最終通過確認 — 状態: **未着手**
- 背景: 全ターゲット実機での実用動作を最終確認する。

#### T2994.1 [高][準備] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の検証手順・テストケース・計測条件確定 — 状態: **未着手**
##### T2994.1.1 [高][設計] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の再現手順・合格基準（速度・メモリ・エラー0・表示崩れ0）定義 — 状態: **未着手**
##### T2994.1.2 [高][環境] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の対象端末/ブラウザ版・デバッグ接続（`chrome://inspect` / Web Inspector）準備 — 状態: **未着手**

#### T2994.2 [高][検証] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測実行・ログ/JSON 採取・不具合切り分け — 状態: **未着手**
##### T2994.2.1 [高][実機] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の通し実行およびコンソール/メモリ/フレームレート/計測 JSON 採取 — 状態: **未着手**
##### T2994.2.2 [高][修正] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で検出された端末固有不具合の原因特定と最小修正適用 — 状態: **未着手**

#### T2994.3 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の結果アーカイブと自動回帰ゲート反映 — 状態: **未着手**
##### T2994.3.1 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測結果を `docs/notes/benchmarks/` および `docs/notes/owner-devices.md` へ反映 — 状態: **未着手**
##### T2994.3.2 [中][テスト] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で得た境界条件を契約テスト・ブラウザ E2E へ還元 — 状態: **未着手**

### T2995 [高][終盤][CI] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench`, `preview` 等）完全グリーン認定 — 状態: **未着手**
- 背景: CI パイプライン全体の無欠陥動作を認定する。

#### T2995.1 [高][CI] `deploy` の現行実行ログ・所要時間・失敗要因監査 — 状態: **未着手**
##### T2995.1.1 [高][分析] `deploy` のキャッシュヒット率・タイムアウト・フレーク発生箇所・権限設定点検 — 状態: **未着手**
##### T2995.1.2 [高][設計] `deploy` の Python 優先一本化・リトライ/並列化・失敗アノテーション改善案設計 — 状態: **未着手**

#### T2995.2 [高][実装] `deploy` のワークフロー／スクリプト改修とローカル再現確認 — 状態: **未着手**
##### T2995.2.1 [高][実装] `deploy` の定義更新・エラーハンドリング強化・不要重複コード削除 — 状態: **未着手**
##### T2995.2.2 [高][検証] `deploy` の `workflows-check` / `check_workflows.py` / ローカルドライラン通過確認 — 状態: **未着手**

#### T2995.3 [中][CI] `deploy` の GitHub Actions 実走グリーン確認と運用記録 — 状態: **未着手**
##### T2995.3.1 [中][CI] `deploy` の実 CI 実行での全ステップ成功および所要時間短縮効果確認 — 状態: **未着手**
##### T2995.3.2 [中][記録] `deploy` の変更点と運用手順を関連ドキュメントへ反映 — 状態: **未着手**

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
##### T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 状態: **完了**
##### T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 状態: **完了**
##### T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 状態: **完了**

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

## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
