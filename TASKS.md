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
- [ ] T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出されたキーフレーム一覧確認）UI 検討 — 未着手
  - [ ] T2884.1 [低][マルチモーダル] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2884.1.1 [低][分析] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2884.1.2 [低][設計] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2884.2 [低][マルチモーダル] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2884.2.1 [低][実装] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2884.2.2 [低][整合] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2884.3 [低][検証] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2884.3.1 [低][テスト] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2884.3.2 [低][CI] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対応バッジのモデルピッカー明示 — 未着手
  - [ ] T2887.1 [低][翻訳] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2887.1.1 [低][分析] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2887.1.2 [低][設計] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2887.2 [低][翻訳] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2887.2.1 [低][実装] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2887.2.2 [低][整合] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2887.3 [低][検証] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2887.3.1 [低][テスト] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2887.3.2 [低][CI] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小文字・全角/半角ゆらぎ吸収 — 未着手
  - [ ] T2889.1 [低][UI] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2889.1.1 [低][モバイル] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2889.1.2 [低][a11y] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2889.2 [低][UI] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2889.2.1 [低][実装] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2889.2.2 [低][i18n] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2889.3 [低][検証] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2889.3.1 [低][テスト] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2889.3.2 [低][ブラウザ] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブロック・引用・ミュート文字の WCAG AA 余裕確保） — 未着手
  - [ ] T2891.1 [低][UI] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2891.1.1 [低][モバイル] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2891.1.2 [低][a11y] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2891.2 [低][UI] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2891.2.1 [低][実装] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2891.2.2 [低][i18n] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2891.3 [低][検証] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2891.3.1 [低][テスト] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2891.3.2 [低][ブラウザ] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォーカスリング視認性点検 — 未着手
  - [ ] T2892.1 [低][UI] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2892.1.1 [低][モバイル] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2892.1.2 [低][a11y] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2892.2 [低][UI] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2892.2.1 [低][実装] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2892.2.2 [低][i18n] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2892.3 [低][検証] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2892.3.1 [低][テスト] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2892.3.2 [低][ブラウザ] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2893 [低][UX] チャット空状態からの「サンプル質問 1 タップ実行」の日英コンテンツ拡充 — 未着手
  - [ ] T2893.1 [低][UI] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2893.1.1 [低][モバイル] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2893.1.2 [低][a11y] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2893.2 [低][UI] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2893.2.1 [低][実装] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2893.2.2 [低][i18n] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2893.3 [低][検証] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2893.3.1 [低][テスト] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2893.3.2 [低][ブラウザ] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2894 [低][UX] エラーバナーからの「診断情報をコピーして Issue 作成」導線整備 — 未着手
  - [ ] T2894.1 [低][UI] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2894.1.1 [低][モバイル] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2894.1.2 [低][a11y] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2894.2 [低][UI] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2894.2.1 [低][実装] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2894.2.2 [低][i18n] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2894.3 [低][検証] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2894.3.1 [低][テスト] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2894.3.2 [低][ブラウザ] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2895 [低][UX] キーボードフォーカス移動順序（`tabindex` 監査）の全画面通しチェック — 未着手
  - [ ] T2895.1 [低][UI] `tabindex` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2895.1.1 [低][モバイル] `tabindex` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2895.1.2 [低][a11y] `tabindex` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2895.2 [低][UI] `tabindex` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2895.2.1 [低][実装] `tabindex` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2895.2.2 [低][i18n] `tabindex` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2895.3 [低][検証] `tabindex` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2895.3.1 [低][テスト] `tabindex` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2895.3.2 [低][ブラウザ] `tabindex` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2896 [低][UX] URL ハッシュ/クエリによる設定共有リンク（`?model=...&locale=ja`）の安全バリデーションと往復テスト — 未着手
  - [ ] T2896.1 [低][UI] `?model=...&locale=ja` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2896.1.1 [低][モバイル] `?model=...&locale=ja` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2896.1.2 [低][a11y] `?model=...&locale=ja` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2896.2 [低][UI] `?model=...&locale=ja` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2896.2.1 [低][実装] `?model=...&locale=ja` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2896.2.2 [低][i18n] `?model=...&locale=ja` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2896.3 [低][検証] `?model=...&locale=ja` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2896.3.1 [低][テスト] `?model=...&locale=ja` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2896.3.2 [低][ブラウザ] `?model=...&locale=ja` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2897 [低][UX] モバイル PWA 風ホーム画面追加時（`display: standalone`）のセーフエリア・戻る操作互換確認 — 未着手
  - [ ] T2897.1 [低][UI] `display: standalone` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2897.1.1 [低][モバイル] `display: standalone` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2897.1.2 [低][a11y] `display: standalone` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2897.2 [低][UI] `display: standalone` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2897.2.1 [低][実装] `display: standalone` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2897.2.2 [低][i18n] `display: standalone` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2897.3 [低][検証] `display: standalone` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2897.3.1 [低][テスト] `display: standalone` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2897.3.2 [低][ブラウザ] `display: standalone` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2898 [低][UX] 長文チャット（100 ターン超）時の DOM ノード数増加によるスクロール性能劣化計測と仮想化/折りたたみ検討 — 未着手
  - [ ] T2898.1 [低][UI] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2898.1.1 [低][モバイル] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2898.1.2 [低][a11y] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2898.2 [低][UI] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2898.2.1 [低][実装] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2898.2.2 [低][i18n] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2898.3 [低][検証] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2898.3.1 [低][テスト] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2898.3.2 [低][ブラウザ] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデル名メタ行の狭小幅折り返し最適化 — 未着手
  - [ ] T2899.1 [低][UI] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2899.1.1 [低][モバイル] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2899.1.2 [低][a11y] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2899.2 [低][UI] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2899.2.1 [低][実装] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2899.2.2 [低][i18n] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2899.3 [低][検証] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2899.3.1 [低][テスト] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2899.3.2 [低][ブラウザ] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一（150ms〜200ms ease-out）と reduced-motion 遵守 — 未着手
  - [ ] T2900.1 [低][UI] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T2900.1.1 [低][モバイル] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T2900.1.2 [低][a11y] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T2900.2 [低][UI] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T2900.2.1 [低][実装] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T2900.2.2 [低][i18n] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T2900.3 [低][検証] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T2900.3.1 [低][テスト] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T2900.3.2 [低][ブラウザ] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T2901 [低][ドキュメント][鮮度] `docs/notes/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2901.1 [低][調査] `docs/notes/README.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2901.1.1 [低][分析] `docs/notes/README.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2901.1.2 [低][分類] `docs/notes/README.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2901.2 [低][更新] `docs/notes/README.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2901.2.1 [低][実装] `docs/notes/README.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2901.2.2 [低][整合] `docs/notes/README.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2901.3 [低][検証] `docs/notes/README.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2901.3.1 [低][テスト] `docs/notes/README.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2901.3.2 [低][完了] `docs/notes/README.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2902 [低][ドキュメント][鮮度] `docs/notes/adding/architecture.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2902.1 [低][調査] `docs/notes/adding/architecture.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2902.1.1 [低][分析] `docs/notes/adding/architecture.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2902.1.2 [低][分類] `docs/notes/adding/architecture.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2902.2 [低][更新] `docs/notes/adding/architecture.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2902.2.1 [低][実装] `docs/notes/adding/architecture.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2902.2.2 [低][整合] `docs/notes/adding/architecture.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2902.3 [低][検証] `docs/notes/adding/architecture.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2902.3.1 [低][テスト] `docs/notes/adding/architecture.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2902.3.2 [低][完了] `docs/notes/adding/architecture.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2903 [低][ドキュメント][鮮度] `docs/notes/adding/dtype.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2903.1 [低][調査] `docs/notes/adding/dtype.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2903.1.1 [低][分析] `docs/notes/adding/dtype.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2903.1.2 [低][分類] `docs/notes/adding/dtype.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2903.2 [低][更新] `docs/notes/adding/dtype.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2903.2.1 [低][実装] `docs/notes/adding/dtype.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2903.2.2 [低][整合] `docs/notes/adding/dtype.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2903.3 [低][検証] `docs/notes/adding/dtype.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2903.3.1 [低][テスト] `docs/notes/adding/dtype.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2903.3.2 [低][完了] `docs/notes/adding/dtype.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2904 [低][ドキュメント][鮮度] `docs/notes/adding/failures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2904.1 [低][調査] `docs/notes/adding/failures.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2904.1.1 [低][分析] `docs/notes/adding/failures.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2904.1.2 [低][分類] `docs/notes/adding/failures.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2904.2 [低][更新] `docs/notes/adding/failures.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2904.2.1 [低][実装] `docs/notes/adding/failures.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2904.2.2 [低][整合] `docs/notes/adding/failures.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2904.3 [低][検証] `docs/notes/adding/failures.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2904.3.1 [低][テスト] `docs/notes/adding/failures.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2904.3.2 [低][完了] `docs/notes/adding/failures.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2905 [低][ドキュメント][鮮度] `docs/notes/adding/family.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2905.1 [低][調査] `docs/notes/adding/family.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2905.1.1 [低][分析] `docs/notes/adding/family.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2905.1.2 [低][分類] `docs/notes/adding/family.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2905.2 [低][更新] `docs/notes/adding/family.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2905.2.1 [低][実装] `docs/notes/adding/family.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2905.2.2 [低][整合] `docs/notes/adding/family.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2905.3 [低][検証] `docs/notes/adding/family.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2905.3.1 [低][テスト] `docs/notes/adding/family.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2905.3.2 [低][完了] `docs/notes/adding/family.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2906 [低][ドキュメント][鮮度] `docs/notes/adding/file-format.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2906.1 [低][調査] `docs/notes/adding/file-format.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2906.1.1 [低][分析] `docs/notes/adding/file-format.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2906.1.2 [低][分類] `docs/notes/adding/file-format.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2906.2 [低][更新] `docs/notes/adding/file-format.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2906.2.1 [低][実装] `docs/notes/adding/file-format.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2906.2.2 [低][整合] `docs/notes/adding/file-format.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2906.3 [低][検証] `docs/notes/adding/file-format.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2906.3.1 [低][テスト] `docs/notes/adding/file-format.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2906.3.2 [低][完了] `docs/notes/adding/file-format.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2907 [低][ドキュメント][鮮度] `docs/notes/adding/gguf-sources-tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2907.1 [低][調査] `docs/notes/adding/gguf-sources-tokenizers.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2907.1.1 [低][分析] `docs/notes/adding/gguf-sources-tokenizers.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2907.1.2 [低][分類] `docs/notes/adding/gguf-sources-tokenizers.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2907.2 [低][更新] `docs/notes/adding/gguf-sources-tokenizers.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2907.2.1 [低][実装] `docs/notes/adding/gguf-sources-tokenizers.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2907.2.2 [低][整合] `docs/notes/adding/gguf-sources-tokenizers.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2907.3 [低][検証] `docs/notes/adding/gguf-sources-tokenizers.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2907.3.1 [低][テスト] `docs/notes/adding/gguf-sources-tokenizers.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2907.3.2 [低][完了] `docs/notes/adding/gguf-sources-tokenizers.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2908 [低][ドキュメント][鮮度] `docs/notes/adding/kernel.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2908.1 [低][調査] `docs/notes/adding/kernel.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2908.1.1 [低][分析] `docs/notes/adding/kernel.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2908.1.2 [低][分類] `docs/notes/adding/kernel.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2908.2 [低][更新] `docs/notes/adding/kernel.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2908.2.1 [低][実装] `docs/notes/adding/kernel.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2908.2.2 [低][整合] `docs/notes/adding/kernel.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2908.3 [低][検証] `docs/notes/adding/kernel.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2908.3.1 [低][テスト] `docs/notes/adding/kernel.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2908.3.2 [低][完了] `docs/notes/adding/kernel.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2909 [低][ドキュメント][鮮度] `docs/notes/adding/layer-kind.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2909.1 [低][調査] `docs/notes/adding/layer-kind.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2909.1.1 [低][分析] `docs/notes/adding/layer-kind.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2909.1.2 [低][分類] `docs/notes/adding/layer-kind.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2909.2 [低][更新] `docs/notes/adding/layer-kind.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2909.2.1 [低][実装] `docs/notes/adding/layer-kind.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2909.2.2 [低][整合] `docs/notes/adding/layer-kind.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2909.3 [低][検証] `docs/notes/adding/layer-kind.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2909.3.1 [低][テスト] `docs/notes/adding/layer-kind.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2909.3.2 [低][完了] `docs/notes/adding/layer-kind.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2910 [低][ドキュメント][鮮度] `docs/notes/adding/messages-plan-keys.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2910.1 [低][調査] `docs/notes/adding/messages-plan-keys.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2910.1.1 [低][分析] `docs/notes/adding/messages-plan-keys.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2910.1.2 [低][分類] `docs/notes/adding/messages-plan-keys.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2910.2 [低][更新] `docs/notes/adding/messages-plan-keys.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2910.2.1 [低][実装] `docs/notes/adding/messages-plan-keys.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2910.2.2 [低][整合] `docs/notes/adding/messages-plan-keys.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2910.3 [低][検証] `docs/notes/adding/messages-plan-keys.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2910.3.1 [低][テスト] `docs/notes/adding/messages-plan-keys.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2910.3.2 [低][完了] `docs/notes/adding/messages-plan-keys.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2911 [低][ドキュメント][鮮度] `docs/notes/adding/models-list.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2911.1 [低][調査] `docs/notes/adding/models-list.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2911.1.1 [低][分析] `docs/notes/adding/models-list.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2911.1.2 [低][分類] `docs/notes/adding/models-list.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2911.2 [低][更新] `docs/notes/adding/models-list.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2911.2.1 [低][実装] `docs/notes/adding/models-list.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2911.2.2 [低][整合] `docs/notes/adding/models-list.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2911.3 [低][検証] `docs/notes/adding/models-list.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2911.3.1 [低][テスト] `docs/notes/adding/models-list.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2911.3.2 [低][完了] `docs/notes/adding/models-list.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2912 [低][ドキュメント][鮮度] `docs/notes/adding/runtime-python-page-parts.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2912.1 [低][調査] `docs/notes/adding/runtime-python-page-parts.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2912.1.1 [低][分析] `docs/notes/adding/runtime-python-page-parts.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2912.1.2 [低][分類] `docs/notes/adding/runtime-python-page-parts.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2912.2 [低][更新] `docs/notes/adding/runtime-python-page-parts.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2912.2.1 [低][実装] `docs/notes/adding/runtime-python-page-parts.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2912.2.2 [低][整合] `docs/notes/adding/runtime-python-page-parts.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2912.3 [低][検証] `docs/notes/adding/runtime-python-page-parts.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2912.3.1 [低][テスト] `docs/notes/adding/runtime-python-page-parts.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2912.3.2 [低][完了] `docs/notes/adding/runtime-python-page-parts.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2913 [低][ドキュメント][鮮度] `docs/notes/adding/sampling.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2913.1 [低][調査] `docs/notes/adding/sampling.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2913.1.1 [低][分析] `docs/notes/adding/sampling.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2913.1.2 [低][分類] `docs/notes/adding/sampling.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2913.2 [低][更新] `docs/notes/adding/sampling.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2913.2.1 [低][実装] `docs/notes/adding/sampling.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2913.2.2 [低][整合] `docs/notes/adding/sampling.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2913.3 [低][検証] `docs/notes/adding/sampling.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2913.3.1 [低][テスト] `docs/notes/adding/sampling.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2913.3.2 [低][完了] `docs/notes/adding/sampling.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2914 [低][ドキュメント][鮮度] `docs/notes/adding/shaders.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2914.1 [低][調査] `docs/notes/adding/shaders.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2914.1.1 [低][分析] `docs/notes/adding/shaders.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2914.1.2 [低][分類] `docs/notes/adding/shaders.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2914.2 [低][更新] `docs/notes/adding/shaders.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2914.2.1 [低][実装] `docs/notes/adding/shaders.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2914.2.2 [低][整合] `docs/notes/adding/shaders.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2914.3 [低][検証] `docs/notes/adding/shaders.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2914.3.1 [低][テスト] `docs/notes/adding/shaders.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2914.3.2 [低][完了] `docs/notes/adding/shaders.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2915 [低][ドキュメント][鮮度] `docs/notes/adding/test-fixtures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2915.1 [低][調査] `docs/notes/adding/test-fixtures.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2915.1.1 [低][分析] `docs/notes/adding/test-fixtures.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2915.1.2 [低][分類] `docs/notes/adding/test-fixtures.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2915.2 [低][更新] `docs/notes/adding/test-fixtures.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2915.2.1 [低][実装] `docs/notes/adding/test-fixtures.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2915.2.2 [低][整合] `docs/notes/adding/test-fixtures.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2915.3 [低][検証] `docs/notes/adding/test-fixtures.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2915.3.1 [低][テスト] `docs/notes/adding/test-fixtures.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2915.3.2 [低][完了] `docs/notes/adding/test-fixtures.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2916 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2916.1 [低][調査] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2916.1.1 [低][分析] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2916.1.2 [低][分類] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2916.2 [低][更新] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2916.2.1 [低][実装] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2916.2.2 [低][整合] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2916.3 [低][検証] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2916.3.1 [低][テスト] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2916.3.2 [低][完了] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2917 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2917.1 [低][調査] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2917.1.1 [低][分析] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2917.1.2 [低][分類] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2917.2 [低][更新] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2917.2.1 [低][実装] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2917.2.2 [低][整合] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2917.3 [低][検証] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2917.3.1 [低][テスト] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2917.3.2 [低][完了] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2918 [低][ドキュメント][鮮度] `docs/notes/benchmarks/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2918.1 [低][調査] `docs/notes/benchmarks/README.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2918.1.1 [低][分析] `docs/notes/benchmarks/README.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2918.1.2 [低][分類] `docs/notes/benchmarks/README.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2918.2 [低][更新] `docs/notes/benchmarks/README.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2918.2.1 [低][実装] `docs/notes/benchmarks/README.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2918.2.2 [低][整合] `docs/notes/benchmarks/README.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2918.3 [低][検証] `docs/notes/benchmarks/README.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2918.3.1 [低][テスト] `docs/notes/benchmarks/README.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2918.3.2 [低][完了] `docs/notes/benchmarks/README.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2919 [低][ドキュメント][鮮度] `docs/notes/ci-optimization-t918.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2919.1 [低][調査] `docs/notes/ci-optimization-t918.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2919.1.1 [低][分析] `docs/notes/ci-optimization-t918.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2919.1.2 [低][分類] `docs/notes/ci-optimization-t918.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2919.2 [低][更新] `docs/notes/ci-optimization-t918.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2919.2.1 [低][実装] `docs/notes/ci-optimization-t918.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2919.2.2 [低][整合] `docs/notes/ci-optimization-t918.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2919.3 [低][検証] `docs/notes/ci-optimization-t918.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2919.3.1 [低][テスト] `docs/notes/ci-optimization-t918.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2919.3.2 [低][完了] `docs/notes/ci-optimization-t918.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2920 [低][ドキュメント][鮮度] `docs/notes/dev-setup.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2920.1 [低][調査] `docs/notes/dev-setup.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2920.1.1 [低][分析] `docs/notes/dev-setup.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2920.1.2 [低][分類] `docs/notes/dev-setup.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2920.2 [低][更新] `docs/notes/dev-setup.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2920.2.1 [低][実装] `docs/notes/dev-setup.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2920.2.2 [低][整合] `docs/notes/dev-setup.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2920.3 [低][検証] `docs/notes/dev-setup.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2920.3.1 [低][テスト] `docs/notes/dev-setup.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2920.3.2 [低][完了] `docs/notes/dev-setup.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2921 [低][ドキュメント][鮮度] `docs/notes/learned/cpu-kernels.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2921.1 [低][調査] `docs/notes/learned/cpu-kernels.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2921.1.1 [低][分析] `docs/notes/learned/cpu-kernels.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2921.1.2 [低][分類] `docs/notes/learned/cpu-kernels.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2921.2 [低][更新] `docs/notes/learned/cpu-kernels.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2921.2.1 [低][実装] `docs/notes/learned/cpu-kernels.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2921.2.2 [低][整合] `docs/notes/learned/cpu-kernels.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2921.3 [低][検証] `docs/notes/learned/cpu-kernels.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2921.3.1 [低][テスト] `docs/notes/learned/cpu-kernels.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2921.3.2 [低][完了] `docs/notes/learned/cpu-kernels.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2922 [低][ドキュメント][鮮度] `docs/notes/learned/hf-and-conversion.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2922.1 [低][調査] `docs/notes/learned/hf-and-conversion.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2922.1.1 [低][分析] `docs/notes/learned/hf-and-conversion.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2922.1.2 [低][分類] `docs/notes/learned/hf-and-conversion.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2922.2 [低][更新] `docs/notes/learned/hf-and-conversion.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2922.2.1 [低][実装] `docs/notes/learned/hf-and-conversion.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2922.2.2 [低][整合] `docs/notes/learned/hf-and-conversion.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2922.3 [低][検証] `docs/notes/learned/hf-and-conversion.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2922.3.1 [低][テスト] `docs/notes/learned/hf-and-conversion.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2922.3.2 [低][完了] `docs/notes/learned/hf-and-conversion.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2923 [低][ドキュメント][鮮度] `docs/notes/learned/models.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2923.1 [低][調査] `docs/notes/learned/models.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2923.1.1 [低][分析] `docs/notes/learned/models.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2923.1.2 [低][分類] `docs/notes/learned/models.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2923.2 [低][更新] `docs/notes/learned/models.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2923.2.1 [低][実装] `docs/notes/learned/models.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2923.2.2 [低][整合] `docs/notes/learned/models.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2923.3 [低][検証] `docs/notes/learned/models.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2923.3.1 [低][テスト] `docs/notes/learned/models.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2923.3.2 [低][完了] `docs/notes/learned/models.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2924 [低][ドキュメント][鮮度] `docs/notes/learned/tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2924.1 [低][調査] `docs/notes/learned/tokenizers.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2924.1.1 [低][分析] `docs/notes/learned/tokenizers.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2924.1.2 [低][分類] `docs/notes/learned/tokenizers.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2924.2 [低][更新] `docs/notes/learned/tokenizers.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2924.2.1 [低][実装] `docs/notes/learned/tokenizers.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2924.2.2 [低][整合] `docs/notes/learned/tokenizers.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2924.3 [低][検証] `docs/notes/learned/tokenizers.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2924.3.1 [低][テスト] `docs/notes/learned/tokenizers.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2924.3.2 [低][完了] `docs/notes/learned/tokenizers.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2925 [低][ドキュメント][鮮度] `docs/notes/learned/webgpu.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2925.1 [低][調査] `docs/notes/learned/webgpu.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2925.1.1 [低][分析] `docs/notes/learned/webgpu.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2925.1.2 [低][分類] `docs/notes/learned/webgpu.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2925.2 [低][更新] `docs/notes/learned/webgpu.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2925.2.1 [低][実装] `docs/notes/learned/webgpu.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2925.2.2 [低][整合] `docs/notes/learned/webgpu.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2925.3 [低][検証] `docs/notes/learned/webgpu.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2925.3.1 [低][テスト] `docs/notes/learned/webgpu.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2925.3.2 [低][完了] `docs/notes/learned/webgpu.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2926 [低][ドキュメント][鮮度] `docs/notes/owner-devices.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2926.1 [低][調査] `docs/notes/owner-devices.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2926.1.1 [低][分析] `docs/notes/owner-devices.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2926.1.2 [低][分類] `docs/notes/owner-devices.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2926.2 [低][更新] `docs/notes/owner-devices.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2926.2.1 [低][実装] `docs/notes/owner-devices.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2926.2.2 [低][整合] `docs/notes/owner-devices.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2926.3 [低][検証] `docs/notes/owner-devices.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2926.3.1 [低][テスト] `docs/notes/owner-devices.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2926.3.2 [低][完了] `docs/notes/owner-devices.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2927 [低][ドキュメント][鮮度] `docs/notes/python-ts-boundary.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 未着手
  - [ ] T2927.1 [低][調査] `docs/notes/python-ts-boundary.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2927.1.1 [低][分析] `docs/notes/python-ts-boundary.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2927.1.2 [低][分類] `docs/notes/python-ts-boundary.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2927.2 [低][更新] `docs/notes/python-ts-boundary.md` のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2927.2.1 [低][実装] `docs/notes/python-ts-boundary.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2927.2.2 [低][整合] `docs/notes/python-ts-boundary.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2927.3 [低][検証] `docs/notes/python-ts-boundary.md` のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2927.3.1 [低][テスト] `docs/notes/python-ts-boundary.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2927.3.2 [低][完了] `docs/notes/python-ts-boundary.md` の完了記録と回帰防止状態確認 — 未着手
- [ ] T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 18 モデル族の対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision / Speculative / Branch）一覧表 — 未着手
  - [ ] T2967.1 [低][調査] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2967.1.1 [低][分析] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2967.1.2 [低][分類] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2967.2 [低][更新] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2967.2.1 [低][実装] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2967.2.2 [低][整合] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2967.3 [低][検証] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2967.3.1 [低][テスト] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2967.3.2 [低][完了] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化形式選択ガイド（f16 / int8 / int6 / Q6_K / Q4_K / IQ / ternary / binary / MXFP4） — 未着手
  - [ ] T2968.1 [低][調査] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2968.1.1 [低][分析] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2968.1.2 [低][分類] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2968.2 [低][更新] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2968.2.1 [低][実装] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2968.2.2 [低][整合] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2968.3 [低][検証] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2968.3.1 [低][テスト] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2968.3.2 [低][完了] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイル最適化設計ガイド（iPhone SE 375px・Android 8GB・サーマル・OPFS クォータ） — 未着手
  - [ ] T2969.1 [低][調査] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2969.1.1 [低][分析] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2969.1.2 [低][分類] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2969.2 [低][更新] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2969.2.1 [低][実装] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2969.2.2 [低][整合] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2969.3 [低][検証] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2969.3.1 [低][テスト] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2969.3.2 [低][完了] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2970 [低][ドキュメント][整備] ドキュメント充実化: WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異） — 未着手
  - [ ] T2970.1 [低][調査] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2970.1.1 [低][分析] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2970.1.2 [低][分類] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2970.2 [低][更新] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2970.2.1 [低][実装] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2970.2.2 [低][整合] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2970.3 [低][検証] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2970.3.1 [低][テスト] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2970.3.2 [低][完了] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2971 [低][ドキュメント][整備] ドキュメント充実化: WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表 — 未着手
  - [ ] T2971.1 [低][調査] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2971.1.1 [低][分析] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2971.1.2 [低][分類] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2971.2 [低][更新] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2971.2.1 [低][実装] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2971.2.2 [低][整合] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2971.3 [低][検証] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2971.3.1 [低][テスト] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2971.3.2 [低][完了] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集 — 未着手
  - [ ] T2972.1 [低][調査] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2972.1.1 [低][分析] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2972.1.2 [低][分類] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2972.2 [低][更新] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2972.2.1 [低][実装] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2972.2.2 [低][整合] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2972.3 [低][検証] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2972.3.1 [低][テスト] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2972.3.2 [低][完了] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2973 [低][ドキュメント][整備] ドキュメント充実化: オフライン翻訳・音声入出力・ASR 活用ガイド — 未着手
  - [ ] T2973.1 [低][調査] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2973.1.1 [低][分析] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2973.1.2 [低][分類] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2973.2 [低][更新] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2973.2.1 [低][実装] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2973.2.2 [低][整合] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2973.3 [低][検証] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2973.3.1 [低][テスト] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2973.3.2 [低][完了] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限） — 未着手
  - [ ] T2974.1 [低][調査] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2974.1.1 [低][分析] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2974.1.2 [低][分類] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2974.2 [低][更新] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2974.2.1 [低][実装] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2974.2.2 [低][整合] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2974.3 [低][検証] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2974.3.1 [低][テスト] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2974.3.2 [低][完了] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト戦略ガイド（light / full / browser / gpu-prompt / quant-quality の使い分け） — 未着手
  - [ ] T2975.1 [低][調査] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2975.1.1 [低][分析] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2975.1.2 [低][分類] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2975.2 [低][更新] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2975.2.1 [低][実装] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2975.2.2 [低][整合] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2975.3 [低][検証] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2975.3.1 [低][テスト] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2975.3.2 [低][完了] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2976 [低][ドキュメント][整備] ドキュメント充実化: コントリビューション・タスク台帳運用クイックリファレンス — 未着手
  - [ ] T2976.1 [低][調査] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 未着手
    - [ ] T2976.1.1 [低][分析] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 未着手
    - [ ] T2976.1.2 [低][分類] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 未着手
  - [ ] T2976.2 [低][更新] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 のドキュメント最新化または残課題のコード修正 — 未着手
    - [ ] T2976.2.1 [低][実装] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 未着手
    - [ ] T2976.2.2 [低][整合] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 未着手
  - [ ] T2976.3 [低][検証] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 のリンク・台帳・テスト自動ゲート通過確認 — 未着手
    - [ ] T2976.3.1 [低][テスト] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 未着手
    - [ ] T2976.3.2 [低][完了] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の完了記録と回帰防止状態確認 — 未着手
- [ ] T2986 [低][Python][将来] Python 3.14+ での並列実行・型システム拡張（PEP 649 遅延評価アノテーション等）への互換性事前評価 — 未着手
  - [ ] T2986.1 [低][Python] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の現状分析・境界条件洗い出しと設計 — 未着手
    - [ ] T2986.1.1 [低][分析] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 未着手
    - [ ] T2986.1.2 [低][設計] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 未着手
  - [ ] T2986.2 [低][Python] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の実装改修・エラー耐性およびリソース管理強化 — 未着手
    - [ ] T2986.2.1 [低][実装] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 未着手
    - [ ] T2986.2.2 [低][整合] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 未着手
  - [ ] T2986.3 [低][検証] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の単体・結合回帰テスト追加と CI 通過確認 — 未着手
    - [ ] T2986.3.1 [低][テスト] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 未着手
    - [ ] T2986.3.2 [低][CI] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 未着手
- [ ] T1499 [終盤][品質][統合検証] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench` 等）の一斉グリーン確認と残存課題棚卸し — 未着手
  - [ ] T1499.1 [終盤][監査] `deploy` の該当箇所全数抽出とリスク分類 — 未着手
    - [ ] T1499.1.1 [終盤][分析] `deploy` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 未着手
    - [ ] T1499.1.2 [終盤][設計] `deploy` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 未着手
  - [ ] T1499.2 [終盤][実装] `deploy` のリファクタリング適用とラチェット更新 — 未着手
    - [ ] T1499.2.1 [終盤][実装] `deploy` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 未着手
    - [ ] T1499.2.2 [終盤][ゲート] `deploy` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 未着手
  - [ ] T1499.3 [終盤][検証] `deploy` の全型チェック・契約テスト・ビルド通過確認 — 未着手
    - [ ] T1499.3.1 [終盤][テスト] `deploy` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 未着手
    - [ ] T1499.3.2 [終盤][ビルド] `deploy` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 未着手
- [ ] T1500 [終盤][マイルストーン][総合監査] T1500 マイルストーン総合監査（Python 優先境界・バンドル 45kB 予算・WGSL `naga` ゼロエラー・WASM64 予算・モバイル iOS/Android 実機 UX・全 CI 成功の最終認定と次期ロードマップ策定） — 未着手
  - [ ] T1500.1 [終盤][監査] `naga` の達成基準チェックリスト策定と現状メトリクス集計 — 未着手
    - [ ] T1500.1.1 [終盤][指標] `naga` の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 未着手
    - [ ] T1500.1.2 [終盤][分析] `naga` の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 未着手
  - [ ] T1500.2 [終盤][解消] `naga` の最終ブロッカー修正と全自動ゲート完全グリーン化 — 未着手
    - [ ] T1500.2.1 [終盤][修正] `naga` で検出された最終ギャップの修正および再検証 — 未着手
    - [ ] T1500.2.2 [終盤][CI] `naga` の全アクティブ GitHub Actions ワークフロー成功確認 — 未着手
  - [ ] T1500.3 [終盤][認定] `naga` の総合レポート記録と次期ベースライン確定 — 未着手
    - [ ] T1500.3.1 [終盤][記録] `naga` の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 未着手
    - [ ] T1500.3.2 [終盤][完了] `naga` の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 未着手
- [ ] T2996 [終盤][マイルストーン] T2500→T3000 期の全アーカイブタスク（`docs/tasks/`）と `CHANGELOG.md`・`TASKS.md` 台帳完全整合チェック — 未着手
  - [ ] T2996.1 [終盤][監査] `docs/tasks/` の達成基準チェックリスト策定と現状メトリクス集計 — 未着手
    - [ ] T2996.1.1 [終盤][指標] `docs/tasks/` の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 未着手
    - [ ] T2996.1.2 [終盤][分析] `docs/tasks/` の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 未着手
  - [ ] T2996.2 [終盤][解消] `docs/tasks/` の最終ブロッカー修正と全自動ゲート完全グリーン化 — 未着手
    - [ ] T2996.2.1 [終盤][修正] `docs/tasks/` で検出された最終ギャップの修正および再検証 — 未着手
    - [ ] T2996.2.2 [終盤][CI] `docs/tasks/` の全アクティブ GitHub Actions ワークフロー成功確認 — 未着手
  - [ ] T2996.3 [終盤][認定] `docs/tasks/` の総合レポート記録と次期ベースライン確定 — 未着手
    - [ ] T2996.3.1 [終盤][記録] `docs/tasks/` の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 未着手
    - [ ] T2996.3.2 [終盤][完了] `docs/tasks/` の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 未着手
- [ ] T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在までの技術的負債解消レポート・性能改善総括の作成 — 未着手
  - [ ] T2997.1 [終盤][監査] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の達成基準チェックリスト策定と現状メトリクス集計 — 未着手
    - [ ] T2997.1.1 [終盤][指標] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 未着手
    - [ ] T2997.1.2 [終盤][分析] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 未着手
  - [ ] T2997.2 [終盤][解消] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の最終ブロッカー修正と全自動ゲート完全グリーン化 — 未着手
    - [ ] T2997.2.1 [終盤][修正] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 で検出された最終ギャップの修正および再検証 — 未着手
    - [ ] T2997.2.2 [終盤][CI] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の全アクティブ GitHub Actions ワークフロー成功確認 — 未着手
  - [ ] T2997.3 [終盤][認定] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の総合レポート記録と次期ベースライン確定 — 未着手
    - [ ] T2997.3.1 [終盤][記録] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 未着手
    - [ ] T2997.3.2 [終盤][完了] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 未着手
- [ ] T2998 [終盤][マイルストーン] ライブサイト（`https://takano32.github.io/pyodide-llm/`）の本番配信・Lighthouse・Web Vitals・COI 最終実測認定 — 未着手
  - [ ] T2998.1 [終盤][監査] `https://takano32.github.io/pyodide-llm/` の達成基準チェックリスト策定と現状メトリクス集計 — 未着手
    - [ ] T2998.1.1 [終盤][指標] `https://takano32.github.io/pyodide-llm/` の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 未着手
    - [ ] T2998.1.2 [終盤][分析] `https://takano32.github.io/pyodide-llm/` の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 未着手
  - [ ] T2998.2 [終盤][解消] `https://takano32.github.io/pyodide-llm/` の最終ブロッカー修正と全自動ゲート完全グリーン化 — 未着手
    - [ ] T2998.2.1 [終盤][修正] `https://takano32.github.io/pyodide-llm/` で検出された最終ギャップの修正および再検証 — 未着手
    - [ ] T2998.2.2 [終盤][CI] `https://takano32.github.io/pyodide-llm/` の全アクティブ GitHub Actions ワークフロー成功確認 — 未着手
  - [ ] T2998.3 [終盤][認定] `https://takano32.github.io/pyodide-llm/` の総合レポート記録と次期ベースライン確定 — 未着手
    - [ ] T2998.3.1 [終盤][記録] `https://takano32.github.io/pyodide-llm/` の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 未着手
    - [ ] T2998.3.2 [終盤][完了] `https://takano32.github.io/pyodide-llm/` の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 未着手
- [ ] T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）に向けた次世代 WebGPU 拡張・新モデルアーキテクチャ・Python 正本化候補の整理 — 未着手
  - [ ] T2999.1 [終盤][監査] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の達成基準チェックリスト策定と現状メトリクス集計 — 未着手
    - [ ] T2999.1.1 [終盤][指標] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 未着手
    - [ ] T2999.1.2 [終盤][分析] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 未着手
  - [ ] T2999.2 [終盤][解消] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の最終ブロッカー修正と全自動ゲート完全グリーン化 — 未着手
    - [ ] T2999.2.1 [終盤][修正] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 で検出された最終ギャップの修正および再検証 — 未着手
    - [ ] T2999.2.2 [終盤][CI] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の全アクティブ GitHub Actions ワークフロー成功確認 — 未着手
  - [ ] T2999.3 [終盤][認定] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の総合レポート記録と次期ベースライン確定 — 未着手
    - [ ] T2999.3.1 [終盤][記録] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 未着手
    - [ ] T2999.3.2 [終盤][完了] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 未着手
- [ ] T3000 [終盤][マイルストーン][総合監査] T3000 マイルストーン最終総合認定（全履歴分析・全モジュール網羅・全 CI グリーン・全実機 UX・完全ローカル安全性の統合完了宣言） — 未着手
  - [ ] T3000.1 [終盤][監査] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の達成基準チェックリスト策定と現状メトリクス集計 — 未着手
    - [ ] T3000.1.1 [終盤][指標] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 未着手
    - [ ] T3000.1.2 [終盤][分析] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 未着手
  - [ ] T3000.2 [終盤][解消] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の最終ブロッカー修正と全自動ゲート完全グリーン化 — 未着手
    - [ ] T3000.2.1 [終盤][修正] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 で検出された最終ギャップの修正および再検証 — 未着手
    - [ ] T3000.2.2 [終盤][CI] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の全アクティブ GitHub Actions ワークフロー成功確認 — 未着手
  - [ ] T3000.3 [終盤][認定] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の総合レポート記録と次期ベースライン確定 — 未着手
    - [ ] T3000.3.1 [終盤][記録] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 未着手
    - [ ] T3000.3.2 [終盤][完了] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 未着手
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

### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出されたキーフレーム一覧確認）UI 検討 — 状態: **未着手**
- 背景: モデルが見ているフレームをユーザーが確認できるようにする。

#### T2884.1 [低][マルチモーダル] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2884.1.1 [低][分析] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2884.1.2 [低][設計] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2884.2 [低][マルチモーダル] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2884.2.1 [低][実装] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2884.2.2 [低][整合] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2884.3 [低][検証] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2884.3.1 [低][テスト] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2884.3.2 [低][CI] 「### T2884 [低][マルチモーダル] 動画サムネイルストリップ表示（抽出…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対応バッジのモデルピッカー明示 — 状態: **未着手**
- 背景: 翻訳機能の発見性を高める。

#### T2887.1 [低][翻訳] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2887.1.1 [低][分析] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2887.1.2 [低][設計] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2887.2 [低][翻訳] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2887.2.1 [低][実装] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2887.2.2 [低][整合] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2887.3 [低][検証] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2887.3.1 [低][テスト] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2887.3.2 [低][CI] 「### T2887 [低][翻訳] 翻訳モデルのダウンロードサイズ・オフライン対…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小文字・全角/半角ゆらぎ吸収 — 状態: **未着手**
- 背景: 日本語履歴検索の使い勝手を改善する。

#### T2889.1 [低][UI] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2889.1.1 [低][モバイル] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2889.1.2 [低][a11y] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2889.2 [低][UI] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2889.2.1 [低][実装] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2889.2.2 [低][i18n] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2889.3 [低][検証] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2889.3.1 [低][テスト] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2889.3.2 [低][ブラウザ] 「### T2889 [低][UX] 履歴検索時のハイライト表示と日本語大文字/小…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブロック・引用・ミュート文字の WCAG AA 余裕確保） — 状態: **未着手**
- 背景: 暗い場所でのスマホ閲覧疲労を減らす。

#### T2891.1 [低][UI] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2891.1.1 [低][モバイル] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2891.1.2 [低][a11y] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2891.2 [低][UI] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2891.2.1 [低][実装] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2891.2.2 [低][i18n] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2891.3 [低][検証] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2891.3.1 [低][テスト] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2891.3.2 [低][ブラウザ] 「### T2891 [低][UX] ダークテーマの色コントラスト微調整（コードブ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォーカスリング視認性点検 — 状態: **未着手**
- 背景: 明るい屋外でのスマホ視認性を高める。

#### T2892.1 [低][UI] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2892.1.1 [低][モバイル] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2892.1.2 [低][a11y] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2892.2 [低][UI] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2892.2.1 [低][実装] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2892.2.2 [低][i18n] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2892.3 [低][検証] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2892.3.1 [低][テスト] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2892.3.2 [低][ブラウザ] 「### T2892 [低][UX] ライトテーマでのボーダー・ボタンホバー・フォ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タップ実行」の日英コンテンツ拡充 — 状態: **未着手**
- 背景: 初回体験の分かりやすさを高める。

#### T2893.1 [低][UI] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2893.1.1 [低][モバイル] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2893.1.2 [低][a11y] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2893.2 [低][UI] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2893.2.1 [低][実装] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2893.2.2 [低][i18n] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2893.3 [低][検証] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2893.3.1 [低][テスト] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2893.3.2 [低][ブラウザ] 「### T2893 [低][UX] チャット空状態からの「サンプル質問 1 タッ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2894 [低][UX] エラーバナーからの「診断情報をコピーして Issue 作成」導線整備 — 状態: **未着手**
- 背景: ユーザーからのバグ報告品質を高める。

#### T2894.1 [低][UI] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2894.1.1 [低][モバイル] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2894.1.2 [低][a11y] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2894.2 [低][UI] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2894.2.1 [低][実装] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2894.2.2 [低][i18n] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2894.3 [低][検証] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2894.3.1 [低][テスト] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2894.3.2 [低][ブラウザ] 「### T2894 [低][UX] エラーバナーからの「診断情報をコピーして I…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2895 [低][UX] キーボードフォーカス移動順序（`tabindex` 監査）の全画面通しチェック — 状態: **未着手**
- 背景: キーボード操作時の飛び・迷子を防ぐ。

#### T2895.1 [低][UI] `tabindex` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2895.1.1 [低][モバイル] `tabindex` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2895.1.2 [低][a11y] `tabindex` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2895.2 [低][UI] `tabindex` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2895.2.1 [低][実装] `tabindex` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2895.2.2 [低][i18n] `tabindex` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2895.3 [低][検証] `tabindex` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2895.3.1 [低][テスト] `tabindex` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2895.3.2 [低][ブラウザ] `tabindex` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2896 [低][UX] URL ハッシュ/クエリによる設定共有リンク（`?model=...&locale=ja`）の安全バリデーションと往復テスト — 状態: **未着手**
- 背景: 特定モデルへの直リンク共有を確実にする。

#### T2896.1 [低][UI] `?model=...&locale=ja` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2896.1.1 [低][モバイル] `?model=...&locale=ja` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2896.1.2 [低][a11y] `?model=...&locale=ja` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2896.2 [低][UI] `?model=...&locale=ja` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2896.2.1 [低][実装] `?model=...&locale=ja` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2896.2.2 [低][i18n] `?model=...&locale=ja` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2896.3 [低][検証] `?model=...&locale=ja` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2896.3.1 [低][テスト] `?model=...&locale=ja` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2896.3.2 [低][ブラウザ] `?model=...&locale=ja` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2897 [低][UX] モバイル PWA 風ホーム画面追加時（`display: standalone`）のセーフエリア・戻る操作互換確認 — 状態: **未着手**
- 背景: Service Worker なしでもホーム画面起動が崩れないようにする。

#### T2897.1 [低][UI] `display: standalone` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2897.1.1 [低][モバイル] `display: standalone` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2897.1.2 [低][a11y] `display: standalone` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2897.2 [低][UI] `display: standalone` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2897.2.1 [低][実装] `display: standalone` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2897.2.2 [低][i18n] `display: standalone` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2897.3 [低][検証] `display: standalone` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2897.3.1 [低][テスト] `display: standalone` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2897.3.2 [低][ブラウザ] `display: standalone` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM ノード数増加によるスクロール性能劣化計測と仮想化/折りたたみ検討 — 状態: **未着手**
- 背景: 長期セッションでのモバイル動作軽快さを維持する。

#### T2898.1 [低][UI] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2898.1.1 [低][モバイル] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2898.1.2 [低][a11y] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2898.2 [低][UI] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2898.2.1 [低][実装] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2898.2.2 [低][i18n] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2898.3 [低][検証] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2898.3.1 [低][テスト] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2898.3.2 [低][ブラウザ] 「### T2898 [低][UX] 長文チャット（100 ターン超）時の DOM…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデル名メタ行の狭小幅折り返し最適化 — 状態: **未着手**
- 背景: 情報密度と読みやすさを両立する。

#### T2899.1 [低][UI] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2899.1.1 [低][モバイル] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2899.1.2 [低][a11y] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2899.2 [低][UI] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2899.2.1 [低][実装] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2899.2.2 [低][i18n] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2899.3 [低][検証] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2899.3.1 [低][テスト] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2899.3.2 [低][ブラウザ] 「### T2899 [低][UX] チャット応答末尾のトークン数・生成時間・モデ…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一（150ms〜200ms ease-out）と reduced-motion 遵守 — 状態: **未着手**
- 背景: UI 全体の操作感に統一感を出す。

#### T2900.1 [低][UI] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T2900.1.1 [低][モバイル] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T2900.1.2 [低][a11y] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T2900.2 [低][UI] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T2900.2.1 [低][実装] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T2900.2.2 [低][i18n] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T2900.3 [低][検証] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T2900.3.1 [低][テスト] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T2900.3.2 [低][ブラウザ] 「### T2900 [低][UX] 全モーダル・ドロワーのアニメーション時間統一…」 の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T2901 [低][ドキュメント][鮮度] `docs/notes/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/README.md`（25行・履歴7コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2901.1 [低][調査] `docs/notes/README.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2901.1.1 [低][分析] `docs/notes/README.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2901.1.2 [低][分類] `docs/notes/README.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2901.2 [低][更新] `docs/notes/README.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2901.2.1 [低][実装] `docs/notes/README.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2901.2.2 [低][整合] `docs/notes/README.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2901.3 [低][検証] `docs/notes/README.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2901.3.1 [低][テスト] `docs/notes/README.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2901.3.2 [低][完了] `docs/notes/README.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2902 [低][ドキュメント][鮮度] `docs/notes/adding/architecture.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/architecture.md`（13行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2902.1 [低][調査] `docs/notes/adding/architecture.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2902.1.1 [低][分析] `docs/notes/adding/architecture.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2902.1.2 [低][分類] `docs/notes/adding/architecture.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2902.2 [低][更新] `docs/notes/adding/architecture.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2902.2.1 [低][実装] `docs/notes/adding/architecture.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2902.2.2 [低][整合] `docs/notes/adding/architecture.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2902.3 [低][検証] `docs/notes/adding/architecture.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2902.3.1 [低][テスト] `docs/notes/adding/architecture.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2902.3.2 [低][完了] `docs/notes/adding/architecture.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2903 [低][ドキュメント][鮮度] `docs/notes/adding/dtype.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/dtype.md`（17行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2903.1 [低][調査] `docs/notes/adding/dtype.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2903.1.1 [低][分析] `docs/notes/adding/dtype.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2903.1.2 [低][分類] `docs/notes/adding/dtype.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2903.2 [低][更新] `docs/notes/adding/dtype.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2903.2.1 [低][実装] `docs/notes/adding/dtype.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2903.2.2 [低][整合] `docs/notes/adding/dtype.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2903.3 [低][検証] `docs/notes/adding/dtype.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2903.3.1 [低][テスト] `docs/notes/adding/dtype.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2903.3.2 [低][完了] `docs/notes/adding/dtype.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2904 [低][ドキュメント][鮮度] `docs/notes/adding/failures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/failures.md`（13行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2904.1 [低][調査] `docs/notes/adding/failures.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2904.1.1 [低][分析] `docs/notes/adding/failures.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2904.1.2 [低][分類] `docs/notes/adding/failures.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2904.2 [低][更新] `docs/notes/adding/failures.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2904.2.1 [低][実装] `docs/notes/adding/failures.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2904.2.2 [低][整合] `docs/notes/adding/failures.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2904.3 [低][検証] `docs/notes/adding/failures.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2904.3.1 [低][テスト] `docs/notes/adding/failures.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2904.3.2 [低][完了] `docs/notes/adding/failures.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2905 [低][ドキュメント][鮮度] `docs/notes/adding/family.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/family.md`（53行・履歴10コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2905.1 [低][調査] `docs/notes/adding/family.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2905.1.1 [低][分析] `docs/notes/adding/family.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2905.1.2 [低][分類] `docs/notes/adding/family.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2905.2 [低][更新] `docs/notes/adding/family.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2905.2.1 [低][実装] `docs/notes/adding/family.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2905.2.2 [低][整合] `docs/notes/adding/family.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2905.3 [低][検証] `docs/notes/adding/family.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2905.3.1 [低][テスト] `docs/notes/adding/family.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2905.3.2 [低][完了] `docs/notes/adding/family.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2906 [低][ドキュメント][鮮度] `docs/notes/adding/file-format.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/file-format.md`（16行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2906.1 [低][調査] `docs/notes/adding/file-format.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2906.1.1 [低][分析] `docs/notes/adding/file-format.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2906.1.2 [低][分類] `docs/notes/adding/file-format.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2906.2 [低][更新] `docs/notes/adding/file-format.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2906.2.1 [低][実装] `docs/notes/adding/file-format.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2906.2.2 [低][整合] `docs/notes/adding/file-format.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2906.3 [低][検証] `docs/notes/adding/file-format.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2906.3.1 [低][テスト] `docs/notes/adding/file-format.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2906.3.2 [低][完了] `docs/notes/adding/file-format.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2907 [低][ドキュメント][鮮度] `docs/notes/adding/gguf-sources-tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/gguf-sources-tokenizers.md`（16行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2907.1 [低][調査] `docs/notes/adding/gguf-sources-tokenizers.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2907.1.1 [低][分析] `docs/notes/adding/gguf-sources-tokenizers.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2907.1.2 [低][分類] `docs/notes/adding/gguf-sources-tokenizers.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2907.2 [低][更新] `docs/notes/adding/gguf-sources-tokenizers.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2907.2.1 [低][実装] `docs/notes/adding/gguf-sources-tokenizers.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2907.2.2 [低][整合] `docs/notes/adding/gguf-sources-tokenizers.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2907.3 [低][検証] `docs/notes/adding/gguf-sources-tokenizers.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2907.3.1 [低][テスト] `docs/notes/adding/gguf-sources-tokenizers.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2907.3.2 [低][完了] `docs/notes/adding/gguf-sources-tokenizers.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2908 [低][ドキュメント][鮮度] `docs/notes/adding/kernel.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/kernel.md`（15行・履歴3コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2908.1 [低][調査] `docs/notes/adding/kernel.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2908.1.1 [低][分析] `docs/notes/adding/kernel.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2908.1.2 [低][分類] `docs/notes/adding/kernel.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2908.2 [低][更新] `docs/notes/adding/kernel.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2908.2.1 [低][実装] `docs/notes/adding/kernel.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2908.2.2 [低][整合] `docs/notes/adding/kernel.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2908.3 [低][検証] `docs/notes/adding/kernel.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2908.3.1 [低][テスト] `docs/notes/adding/kernel.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2908.3.2 [低][完了] `docs/notes/adding/kernel.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2909 [低][ドキュメント][鮮度] `docs/notes/adding/layer-kind.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/layer-kind.md`（16行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2909.1 [低][調査] `docs/notes/adding/layer-kind.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2909.1.1 [低][分析] `docs/notes/adding/layer-kind.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2909.1.2 [低][分類] `docs/notes/adding/layer-kind.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2909.2 [低][更新] `docs/notes/adding/layer-kind.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2909.2.1 [低][実装] `docs/notes/adding/layer-kind.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2909.2.2 [低][整合] `docs/notes/adding/layer-kind.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2909.3 [低][検証] `docs/notes/adding/layer-kind.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2909.3.1 [低][テスト] `docs/notes/adding/layer-kind.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2909.3.2 [低][完了] `docs/notes/adding/layer-kind.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2910 [低][ドキュメント][鮮度] `docs/notes/adding/messages-plan-keys.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/messages-plan-keys.md`（13行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2910.1 [低][調査] `docs/notes/adding/messages-plan-keys.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2910.1.1 [低][分析] `docs/notes/adding/messages-plan-keys.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2910.1.2 [低][分類] `docs/notes/adding/messages-plan-keys.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2910.2 [低][更新] `docs/notes/adding/messages-plan-keys.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2910.2.1 [低][実装] `docs/notes/adding/messages-plan-keys.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2910.2.2 [低][整合] `docs/notes/adding/messages-plan-keys.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2910.3 [低][検証] `docs/notes/adding/messages-plan-keys.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2910.3.1 [低][テスト] `docs/notes/adding/messages-plan-keys.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2910.3.2 [低][完了] `docs/notes/adding/messages-plan-keys.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2911 [低][ドキュメント][鮮度] `docs/notes/adding/models-list.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/models-list.md`（25行・履歴11コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2911.1 [低][調査] `docs/notes/adding/models-list.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2911.1.1 [低][分析] `docs/notes/adding/models-list.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2911.1.2 [低][分類] `docs/notes/adding/models-list.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2911.2 [低][更新] `docs/notes/adding/models-list.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2911.2.1 [低][実装] `docs/notes/adding/models-list.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2911.2.2 [低][整合] `docs/notes/adding/models-list.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2911.3 [低][検証] `docs/notes/adding/models-list.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2911.3.1 [低][テスト] `docs/notes/adding/models-list.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2911.3.2 [低][完了] `docs/notes/adding/models-list.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2912 [低][ドキュメント][鮮度] `docs/notes/adding/runtime-python-page-parts.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/runtime-python-page-parts.md`（12行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2912.1 [低][調査] `docs/notes/adding/runtime-python-page-parts.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2912.1.1 [低][分析] `docs/notes/adding/runtime-python-page-parts.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2912.1.2 [低][分類] `docs/notes/adding/runtime-python-page-parts.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2912.2 [低][更新] `docs/notes/adding/runtime-python-page-parts.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2912.2.1 [低][実装] `docs/notes/adding/runtime-python-page-parts.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2912.2.2 [低][整合] `docs/notes/adding/runtime-python-page-parts.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2912.3 [低][検証] `docs/notes/adding/runtime-python-page-parts.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2912.3.1 [低][テスト] `docs/notes/adding/runtime-python-page-parts.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2912.3.2 [低][完了] `docs/notes/adding/runtime-python-page-parts.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2913 [低][ドキュメント][鮮度] `docs/notes/adding/sampling.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/sampling.md`（13行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2913.1 [低][調査] `docs/notes/adding/sampling.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2913.1.1 [低][分析] `docs/notes/adding/sampling.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2913.1.2 [低][分類] `docs/notes/adding/sampling.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2913.2 [低][更新] `docs/notes/adding/sampling.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2913.2.1 [低][実装] `docs/notes/adding/sampling.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2913.2.2 [低][整合] `docs/notes/adding/sampling.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2913.3 [低][検証] `docs/notes/adding/sampling.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2913.3.1 [低][テスト] `docs/notes/adding/sampling.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2913.3.2 [低][完了] `docs/notes/adding/sampling.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2914 [低][ドキュメント][鮮度] `docs/notes/adding/shaders.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/shaders.md`（16行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2914.1 [低][調査] `docs/notes/adding/shaders.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2914.1.1 [低][分析] `docs/notes/adding/shaders.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2914.1.2 [低][分類] `docs/notes/adding/shaders.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2914.2 [低][更新] `docs/notes/adding/shaders.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2914.2.1 [低][実装] `docs/notes/adding/shaders.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2914.2.2 [低][整合] `docs/notes/adding/shaders.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2914.3 [低][検証] `docs/notes/adding/shaders.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2914.3.1 [低][テスト] `docs/notes/adding/shaders.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2914.3.2 [低][完了] `docs/notes/adding/shaders.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2915 [低][ドキュメント][鮮度] `docs/notes/adding/test-fixtures.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/adding/test-fixtures.md`（15行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2915.1 [低][調査] `docs/notes/adding/test-fixtures.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2915.1.1 [低][分析] `docs/notes/adding/test-fixtures.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2915.1.2 [低][分類] `docs/notes/adding/test-fixtures.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2915.2 [低][更新] `docs/notes/adding/test-fixtures.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2915.2.1 [低][実装] `docs/notes/adding/test-fixtures.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2915.2.2 [低][整合] `docs/notes/adding/test-fixtures.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2915.3 [低][検証] `docs/notes/adding/test-fixtures.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2915.3.1 [低][テスト] `docs/notes/adding/test-fixtures.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2915.3.2 [低][完了] `docs/notes/adding/test-fixtures.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2916 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/benchmarks/2026-12-03-iphone-safari.md`（156行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2916.1 [低][調査] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2916.1.1 [低][分析] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2916.1.2 [低][分類] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2916.2 [低][更新] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2916.2.1 [低][実装] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2916.2.2 [低][整合] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2916.3 [低][検証] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2916.3.1 [低][テスト] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2916.3.2 [低][完了] `docs/notes/benchmarks/2026-12-03-iphone-safari.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2917 [低][ドキュメント][鮮度] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/benchmarks/2026-12-10-iphone-safari.md`（72行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2917.1 [低][調査] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2917.1.1 [低][分析] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2917.1.2 [低][分類] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2917.2 [低][更新] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2917.2.1 [低][実装] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2917.2.2 [低][整合] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2917.3 [低][検証] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2917.3.1 [低][テスト] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2917.3.2 [低][完了] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2918 [低][ドキュメント][鮮度] `docs/notes/benchmarks/README.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/benchmarks/README.md`（17行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2918.1 [低][調査] `docs/notes/benchmarks/README.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2918.1.1 [低][分析] `docs/notes/benchmarks/README.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2918.1.2 [低][分類] `docs/notes/benchmarks/README.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2918.2 [低][更新] `docs/notes/benchmarks/README.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2918.2.1 [低][実装] `docs/notes/benchmarks/README.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2918.2.2 [低][整合] `docs/notes/benchmarks/README.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2918.3 [低][検証] `docs/notes/benchmarks/README.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2918.3.1 [低][テスト] `docs/notes/benchmarks/README.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2918.3.2 [低][完了] `docs/notes/benchmarks/README.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2919 [低][ドキュメント][鮮度] `docs/notes/ci-optimization-t918.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/ci-optimization-t918.md`（28行・履歴1コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2919.1 [低][調査] `docs/notes/ci-optimization-t918.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2919.1.1 [低][分析] `docs/notes/ci-optimization-t918.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2919.1.2 [低][分類] `docs/notes/ci-optimization-t918.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2919.2 [低][更新] `docs/notes/ci-optimization-t918.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2919.2.1 [低][実装] `docs/notes/ci-optimization-t918.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2919.2.2 [低][整合] `docs/notes/ci-optimization-t918.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2919.3 [低][検証] `docs/notes/ci-optimization-t918.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2919.3.1 [低][テスト] `docs/notes/ci-optimization-t918.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2919.3.2 [低][完了] `docs/notes/ci-optimization-t918.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2920 [低][ドキュメント][鮮度] `docs/notes/dev-setup.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/dev-setup.md`（92行・履歴18コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2920.1 [低][調査] `docs/notes/dev-setup.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2920.1.1 [低][分析] `docs/notes/dev-setup.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2920.1.2 [低][分類] `docs/notes/dev-setup.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2920.2 [低][更新] `docs/notes/dev-setup.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2920.2.1 [低][実装] `docs/notes/dev-setup.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2920.2.2 [低][整合] `docs/notes/dev-setup.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2920.3 [低][検証] `docs/notes/dev-setup.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2920.3.1 [低][テスト] `docs/notes/dev-setup.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2920.3.2 [低][完了] `docs/notes/dev-setup.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2921 [低][ドキュメント][鮮度] `docs/notes/learned/cpu-kernels.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/cpu-kernels.md`（25行・履歴6コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2921.1 [低][調査] `docs/notes/learned/cpu-kernels.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2921.1.1 [低][分析] `docs/notes/learned/cpu-kernels.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2921.1.2 [低][分類] `docs/notes/learned/cpu-kernels.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2921.2 [低][更新] `docs/notes/learned/cpu-kernels.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2921.2.1 [低][実装] `docs/notes/learned/cpu-kernels.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2921.2.2 [低][整合] `docs/notes/learned/cpu-kernels.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2921.3 [低][検証] `docs/notes/learned/cpu-kernels.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2921.3.1 [低][テスト] `docs/notes/learned/cpu-kernels.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2921.3.2 [低][完了] `docs/notes/learned/cpu-kernels.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2922 [低][ドキュメント][鮮度] `docs/notes/learned/hf-and-conversion.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/hf-and-conversion.md`（24行・履歴4コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2922.1 [低][調査] `docs/notes/learned/hf-and-conversion.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2922.1.1 [低][分析] `docs/notes/learned/hf-and-conversion.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2922.1.2 [低][分類] `docs/notes/learned/hf-and-conversion.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2922.2 [低][更新] `docs/notes/learned/hf-and-conversion.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2922.2.1 [低][実装] `docs/notes/learned/hf-and-conversion.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2922.2.2 [低][整合] `docs/notes/learned/hf-and-conversion.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2922.3 [低][検証] `docs/notes/learned/hf-and-conversion.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2922.3.1 [低][テスト] `docs/notes/learned/hf-and-conversion.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2922.3.2 [低][完了] `docs/notes/learned/hf-and-conversion.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2923 [低][ドキュメント][鮮度] `docs/notes/learned/models.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/models.md`（34行・履歴6コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2923.1 [低][調査] `docs/notes/learned/models.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2923.1.1 [低][分析] `docs/notes/learned/models.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2923.1.2 [低][分類] `docs/notes/learned/models.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2923.2 [低][更新] `docs/notes/learned/models.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2923.2.1 [低][実装] `docs/notes/learned/models.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2923.2.2 [低][整合] `docs/notes/learned/models.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2923.3 [低][検証] `docs/notes/learned/models.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2923.3.1 [低][テスト] `docs/notes/learned/models.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2923.3.2 [低][完了] `docs/notes/learned/models.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2924 [低][ドキュメント][鮮度] `docs/notes/learned/tokenizers.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/tokenizers.md`（27行・履歴8コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2924.1 [低][調査] `docs/notes/learned/tokenizers.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2924.1.1 [低][分析] `docs/notes/learned/tokenizers.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2924.1.2 [低][分類] `docs/notes/learned/tokenizers.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2924.2 [低][更新] `docs/notes/learned/tokenizers.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2924.2.1 [低][実装] `docs/notes/learned/tokenizers.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2924.2.2 [低][整合] `docs/notes/learned/tokenizers.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2924.3 [低][検証] `docs/notes/learned/tokenizers.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2924.3.1 [低][テスト] `docs/notes/learned/tokenizers.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2924.3.2 [低][完了] `docs/notes/learned/tokenizers.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2925 [低][ドキュメント][鮮度] `docs/notes/learned/webgpu.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/learned/webgpu.md`（38行・履歴11コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2925.1 [低][調査] `docs/notes/learned/webgpu.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2925.1.1 [低][分析] `docs/notes/learned/webgpu.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2925.1.2 [低][分類] `docs/notes/learned/webgpu.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2925.2 [低][更新] `docs/notes/learned/webgpu.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2925.2.1 [低][実装] `docs/notes/learned/webgpu.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2925.2.2 [低][整合] `docs/notes/learned/webgpu.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2925.3 [低][検証] `docs/notes/learned/webgpu.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2925.3.1 [低][テスト] `docs/notes/learned/webgpu.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2925.3.2 [低][完了] `docs/notes/learned/webgpu.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2926 [低][ドキュメント][鮮度] `docs/notes/owner-devices.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/owner-devices.md`（39行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2926.1 [低][調査] `docs/notes/owner-devices.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2926.1.1 [低][分析] `docs/notes/owner-devices.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2926.1.2 [低][分類] `docs/notes/owner-devices.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2926.2 [低][更新] `docs/notes/owner-devices.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2926.2.1 [低][実装] `docs/notes/owner-devices.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2926.2.2 [低][整合] `docs/notes/owner-devices.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2926.3 [低][検証] `docs/notes/owner-devices.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2926.3.1 [低][テスト] `docs/notes/owner-devices.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2926.3.2 [低][完了] `docs/notes/owner-devices.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2927 [低][ドキュメント][鮮度] `docs/notes/python-ts-boundary.md` の現行コードベース・ファイルパス・コマンド手順との照合および最新化 — 状態: **未着手**
- 背景: `docs/notes/python-ts-boundary.md`（753行・履歴2コミット）内のコード参照・数値・手順が最新 `main` と一致しているか検証し更新する。

#### T2927.1 [低][調査] `docs/notes/python-ts-boundary.md` の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2927.1.1 [低][分析] `docs/notes/python-ts-boundary.md` に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2927.1.2 [低][分類] `docs/notes/python-ts-boundary.md` の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2927.2 [低][更新] `docs/notes/python-ts-boundary.md` のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2927.2.1 [低][実装] `docs/notes/python-ts-boundary.md` の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2927.2.2 [低][整合] `docs/notes/python-ts-boundary.md` の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2927.3 [低][検証] `docs/notes/python-ts-boundary.md` のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2927.3.1 [低][テスト] `docs/notes/python-ts-boundary.md` の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2927.3.2 [低][完了] `docs/notes/python-ts-boundary.md` の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 18 モデル族の対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision / Speculative / Branch）一覧表 — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「全 18 モデル族の対応機能マトリクス（CPU / WebGPU / Q8 KV / Vision / Speculative / Branch）一覧表」を整備する。

#### T2967.1 [低][調査] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2967.1.1 [低][分析] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2967.1.2 [低][分類] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2967.2 [低][更新] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2967.2.1 [低][実装] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2967.2.2 [低][整合] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2967.3 [低][検証] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2967.3.1 [低][テスト] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2967.3.2 [低][完了] 「### T2967 [低][ドキュメント][整備] ドキュメント充実化: 全 1…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化形式選択ガイド（f16 / int8 / int6 / Q6_K / Q4_K / IQ / ternary / binary / MXFP4） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「量子化形式選択ガイド（f16 / int8 / int6 / Q6_K / Q4_K / IQ / ternary / binary / MXFP4）」を整備する。

#### T2968.1 [低][調査] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2968.1.1 [低][分析] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2968.1.2 [低][分類] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2968.2 [低][更新] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2968.2.1 [低][実装] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2968.2.2 [低][整合] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2968.3 [低][検証] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2968.3.1 [低][テスト] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2968.3.2 [低][完了] 「### T2968 [低][ドキュメント][整備] ドキュメント充実化: 量子化…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイル最適化設計ガイド（iPhone SE 375px・Android 8GB・サーマル・OPFS クォータ） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「モバイル最適化設計ガイド（iPhone SE 375px・Android 8GB・サーマル・OPFS クォータ）」を整備する。

#### T2969.1 [低][調査] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2969.1.1 [低][分析] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2969.1.2 [低][分類] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2969.2 [低][更新] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2969.2.1 [低][実装] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2969.2.2 [低][整合] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2969.3 [低][検証] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2969.3.1 [低][テスト] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2969.3.2 [低][完了] 「### T2969 [低][ドキュメント][整備] ドキュメント充実化: モバイ…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2970 [低][ドキュメント][整備] ドキュメント充実化: WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異）」を整備する。

#### T2970.1 [低][調査] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2970.1.1 [低][分析] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2970.1.2 [低][分類] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2970.2 [低][更新] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2970.2.1 [低][実装] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2970.2.2 [低][整合] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2970.3 [低][検証] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2970.3.1 [低][テスト] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2970.3.2 [低][完了] 「### T2970 [低][ドキュメント][整備] ドキュメント充実化: Web…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2971 [低][ドキュメント][整備] ドキュメント充実化: WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表 — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「WASM64・Relaxed SIMD・COOP/COEP ブラウザ互換早見表」を整備する。

#### T2971.1 [低][調査] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2971.1.1 [低][分析] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2971.1.2 [低][分類] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2971.2 [低][更新] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2971.2.1 [低][実装] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2971.2.2 [低][整合] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2971.3 [低][検証] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2971.3.1 [低][テスト] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2971.3.2 [低][完了] 「### T2971 [低][ドキュメント][整備] ドキュメント充実化: WAS…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集 — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集」を整備する。

#### T2972.1 [低][調査] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2972.1.1 [低][分析] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2972.1.2 [低][分類] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2972.2 [低][更新] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2972.2.1 [低][実装] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2972.2.2 [低][整合] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2972.3 [低][検証] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2972.3.1 [低][テスト] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2972.3.2 [低][完了] 「### T2972 [低][ドキュメント][整備] ドキュメント充実化: RAG…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフライン翻訳・音声入出力・ASR 活用ガイド — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「オフライン翻訳・音声入出力・ASR 活用ガイド」を整備する。

#### T2973.1 [低][調査] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2973.1.1 [低][分析] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2973.1.2 [低][分類] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2973.2 [低][更新] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2973.2.1 [低][実装] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2973.2.2 [低][整合] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2973.3 [低][検証] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2973.3.1 [低][テスト] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2973.3.2 [低][完了] 「### T2973 [低][ドキュメント][整備] ドキュメント充実化: オフラ…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限）」を整備する。

#### T2974.1 [低][調査] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2974.1.1 [低][分析] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2974.1.2 [低][分類] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2974.2 [低][更新] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2974.2.1 [低][実装] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2974.2.2 [低][整合] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2974.3 [低][検証] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2974.3.1 [低][テスト] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2974.3.2 [低][完了] 「### T2974 [低][ドキュメント][整備] ドキュメント充実化: セキュ…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト戦略ガイド（light / full / browser / gpu-prompt / quant-quality の使い分け） — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「テスト戦略ガイド（light / full / browser / gpu-prompt / quant-quality の使い分け）」を整備する。

#### T2975.1 [低][調査] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2975.1.1 [低][分析] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2975.1.2 [低][分類] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2975.2 [低][更新] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2975.2.1 [低][実装] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2975.2.2 [低][整合] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2975.3 [低][検証] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2975.3.1 [低][テスト] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2975.3.2 [低][完了] 「### T2975 [低][ドキュメント][整備] ドキュメント充実化: テスト…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2976 [低][ドキュメント][整備] ドキュメント充実化: コントリビューション・タスク台帳運用クイックリファレンス — 状態: **未着手**
- 背景: 開発者・コントリビュータ・AI エージェントのオンボーディングを加速するため「コントリビューション・タスク台帳運用クイックリファレンス」を整備する。

#### T2976.1 [低][調査] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の現行コード・テスト・アーカイブ履歴との差分照合 — 状態: **未着手**
##### T2976.1.1 [低][分析] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 に記載されたパス・数値・残課題・暫定対応の実態確認 — 状態: **未着手**
##### T2976.1.2 [低][分類] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の解消済み項目・要修正項目・回帰テスト化対象の切り分け — 状態: **未着手**

#### T2976.2 [低][更新] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 のドキュメント最新化または残課題のコード修正 — 状態: **未着手**
##### T2976.2.1 [低][実装] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の実態に合わせた更新・不足テストまたは最小修正の適用 — 状態: **未着手**
##### T2976.2.2 [低][整合] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の関連ドキュメント・`TASKS.md`・`docs/tasks/` 相互リンク整合確認 — 状態: **未着手**

#### T2976.3 [低][検証] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 のリンク・台帳・テスト自動ゲート通過確認 — 状態: **未着手**
##### T2976.3.1 [低][テスト] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の `test_docs_links.py`・`ledger.py --check`・`gen_changelog.py --check` 通過確認 — 状態: **未着手**
##### T2976.3.2 [低][完了] 「### T2976 [低][ドキュメント][整備] ドキュメント充実化: コント…」 の完了記録と回帰防止状態確認 — 状態: **未着手**

### T2986 [低][Python][将来] Python 3.14+ での並列実行・型システム拡張（PEP 649 遅延評価アノテーション等）への互換性事前評価 — 状態: **未着手**
- 背景: 将来の Python バージョンアップに備え破壊的変更を先取り確認する。

#### T2986.1 [低][Python] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の現状分析・境界条件洗い出しと設計 — 状態: **未着手**
##### T2986.1.1 [低][分析] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の現行実装・変更履歴上の障害要因・異常系および境界値の特定 — 状態: **未着手**
##### T2986.1.2 [低][設計] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の Python 優先境界に沿った修正方針・数値/メモリ/型契約の定義 — 状態: **未着手**

#### T2986.2 [低][Python] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の実装改修・エラー耐性およびリソース管理強化 — 状態: **未着手**
##### T2986.2.1 [低][実装] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の本体ロジック改修・明示的エラー処理・メモリ/リソース解放の実装 — 状態: **未着手**
##### T2986.2.2 [低][整合] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の関連モジュール（Python/TS 契約・事実表・UI 連携）との整合確認 — 状態: **未着手**

#### T2986.3 [低][検証] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の単体・結合回帰テスト追加と CI 通過確認 — 状態: **未着手**
##### T2986.3.1 [低][テスト] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の境界値・異常系・決定論的再現テスト追加および `pytest`/`npm run types` 通過確認 — 状態: **未着手**
##### T2986.3.2 [低][CI] 「### T2986 [低][Python][将来] Python 3.14+ で…」 の本番ビルド・`dist-check`・関連スイート通過確認 — 状態: **未着手**

### T1499 [終盤][品質][統合検証] 全 16 GitHub Actions ワークフロー（`deploy`, `tests (full+updated)`, `browsers`, `gpu-prompt`, `quant-quality`, `catalog-links`, `coi`, `bench` 等）の一斉グリーン確認と残存課題棚卸し — 状態: **未着手**
- 背景: T1500 マイルストーン到達前に全 CI・全契約テスト・全サイズ予算の完全整合を検証する。

#### T1499.1 [終盤][監査] `deploy` の該当箇所全数抽出とリスク分類 — 状態: **未着手**
##### T1499.1.1 [終盤][分析] `deploy` の `as T` / `!` / `SILENT` catch / 静的解析警告の発生箇所と影響範囲特定 — 状態: **未着手**
##### T1499.1.2 [終盤][設計] `deploy` の型ガード関数・構造化エラー（`told(error)`）・安全な境界チェック設計 — 状態: **未着手**

#### T1499.2 [終盤][実装] `deploy` のリファクタリング適用とラチェット更新 — 状態: **未着手**
##### T1499.2.1 [終盤][実装] `deploy` の unsafe キャスト・サイレント例外の置換および単体テスト補完 — 状態: **未着手**
##### T1499.2.2 [終盤][ゲート] `deploy` の `tests/types.ts` / `silent-check.ts` 上限ラチェット引き下げ — 状態: **未着手**

#### T1499.3 [終盤][検証] `deploy` の全型チェック・契約テスト・ビルド通過確認 — 状態: **未着手**
##### T1499.3.1 [終盤][テスト] `deploy` の `npm run types`・`silent-check.ts`・`pyright`・`ruff` 通過確認 — 状態: **未着手**
##### T1499.3.2 [終盤][ビルド] `deploy` の `npm run build`・`dist-check.ts` 回帰ゼロ確認 — 状態: **未着手**

### T1500 [終盤][マイルストーン][総合監査] T1500 マイルストーン総合監査（Python 優先境界・バンドル 45kB 予算・WGSL `naga` ゼロエラー・WASM64 予算・モバイル iOS/Android 実機 UX・全 CI 成功の最終認定と次期ロードマップ策定） — 状態: **未着手**
- 背景: 全 5,200+ コミットの蓄積と T979〜T1499 の完遂を総括し、次期フェーズ（T1501+）に向けた品質ベースラインを確定する。

#### T1500.1 [終盤][監査] `naga` の達成基準チェックリスト策定と現状メトリクス集計 — 状態: **未着手**
##### T1500.1.1 [終盤][指標] `naga` の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 状態: **未着手**
##### T1500.1.2 [終盤][分析] `naga` の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 状態: **未着手**

#### T1500.2 [終盤][解消] `naga` の最終ブロッカー修正と全自動ゲート完全グリーン化 — 状態: **未着手**
##### T1500.2.1 [終盤][修正] `naga` で検出された最終ギャップの修正および再検証 — 状態: **未着手**
##### T1500.2.2 [終盤][CI] `naga` の全アクティブ GitHub Actions ワークフロー成功確認 — 状態: **未着手**

#### T1500.3 [終盤][認定] `naga` の総合レポート記録と次期ベースライン確定 — 状態: **未着手**
##### T1500.3.1 [終盤][記録] `naga` の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 状態: **未着手**
##### T1500.3.2 [終盤][完了] `naga` の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 状態: **未着手**

### T2996 [終盤][マイルストーン] T2500→T3000 期の全アーカイブタスク（`docs/tasks/`）と `CHANGELOG.md`・`TASKS.md` 台帳完全整合チェック — 状態: **未着手**
- 背景: 台帳と変更履歴の完全一致を確認する。

#### T2996.1 [終盤][監査] `docs/tasks/` の達成基準チェックリスト策定と現状メトリクス集計 — 状態: **未着手**
##### T2996.1.1 [終盤][指標] `docs/tasks/` の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 状態: **未着手**
##### T2996.1.2 [終盤][分析] `docs/tasks/` の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 状態: **未着手**

#### T2996.2 [終盤][解消] `docs/tasks/` の最終ブロッカー修正と全自動ゲート完全グリーン化 — 状態: **未着手**
##### T2996.2.1 [終盤][修正] `docs/tasks/` で検出された最終ギャップの修正および再検証 — 状態: **未着手**
##### T2996.2.2 [終盤][CI] `docs/tasks/` の全アクティブ GitHub Actions ワークフロー成功確認 — 状態: **未着手**

#### T2996.3 [終盤][認定] `docs/tasks/` の総合レポート記録と次期ベースライン確定 — 状態: **未着手**
##### T2996.3.1 [終盤][記録] `docs/tasks/` の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 状態: **未着手**
##### T2996.3.2 [終盤][完了] `docs/tasks/` の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 状態: **未着手**

### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在までの技術的負債解消レポート・性能改善総括の作成 — 状態: **未着手**
- 背景: プロジェクト全体の進化を定量記録する。

#### T2997.1 [終盤][監査] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の達成基準チェックリスト策定と現状メトリクス集計 — 状態: **未着手**
##### T2997.1.1 [終盤][指標] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 状態: **未着手**
##### T2997.1.2 [終盤][分析] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 状態: **未着手**

#### T2997.2 [終盤][解消] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の最終ブロッカー修正と全自動ゲート完全グリーン化 — 状態: **未着手**
##### T2997.2.1 [終盤][修正] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 で検出された最終ギャップの修正および再検証 — 状態: **未着手**
##### T2997.2.2 [終盤][CI] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の全アクティブ GitHub Actions ワークフロー成功確認 — 状態: **未着手**

#### T2997.3 [終盤][認定] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の総合レポート記録と次期ベースライン確定 — 状態: **未着手**
##### T2997.3.1 [終盤][記録] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 状態: **未着手**
##### T2997.3.2 [終盤][完了] 「### T2997 [終盤][マイルストーン] 全 5,200+ コミット〜現在…」 の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 状態: **未着手**

### T2998 [終盤][マイルストーン] ライブサイト（`https://takano32.github.io/pyodide-llm/`）の本番配信・Lighthouse・Web Vitals・COI 最終実測認定 — 状態: **未着手**
- 背景: 公開サイトの品質基準達成を確認する。

#### T2998.1 [終盤][監査] `https://takano32.github.io/pyodide-llm/` の達成基準チェックリスト策定と現状メトリクス集計 — 状態: **未着手**
##### T2998.1.1 [終盤][指標] `https://takano32.github.io/pyodide-llm/` の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 状態: **未着手**
##### T2998.1.2 [終盤][分析] `https://takano32.github.io/pyodide-llm/` の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 状態: **未着手**

#### T2998.2 [終盤][解消] `https://takano32.github.io/pyodide-llm/` の最終ブロッカー修正と全自動ゲート完全グリーン化 — 状態: **未着手**
##### T2998.2.1 [終盤][修正] `https://takano32.github.io/pyodide-llm/` で検出された最終ギャップの修正および再検証 — 状態: **未着手**
##### T2998.2.2 [終盤][CI] `https://takano32.github.io/pyodide-llm/` の全アクティブ GitHub Actions ワークフロー成功確認 — 状態: **未着手**

#### T2998.3 [終盤][認定] `https://takano32.github.io/pyodide-llm/` の総合レポート記録と次期ベースライン確定 — 状態: **未着手**
##### T2998.3.1 [終盤][記録] `https://takano32.github.io/pyodide-llm/` の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 状態: **未着手**
##### T2998.3.2 [終盤][完了] `https://takano32.github.io/pyodide-llm/` の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 状態: **未着手**

### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）に向けた次世代 WebGPU 拡張・新モデルアーキテクチャ・Python 正本化候補の整理 — 状態: **未着手**
- 背景: 継続的進化の次フェーズを設計する。

#### T2999.1 [終盤][監査] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の達成基準チェックリスト策定と現状メトリクス集計 — 状態: **未着手**
##### T2999.1.1 [終盤][指標] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 状態: **未着手**
##### T2999.1.2 [終盤][分析] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 状態: **未着手**

#### T2999.2 [終盤][解消] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の最終ブロッカー修正と全自動ゲート完全グリーン化 — 状態: **未着手**
##### T2999.2.1 [終盤][修正] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 で検出された最終ギャップの修正および再検証 — 状態: **未着手**
##### T2999.2.2 [終盤][CI] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の全アクティブ GitHub Actions ワークフロー成功確認 — 状態: **未着手**

#### T2999.3 [終盤][認定] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の総合レポート記録と次期ベースライン確定 — 状態: **未着手**
##### T2999.3.1 [終盤][記録] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 状態: **未着手**
##### T2999.3.2 [終盤][完了] 「### T2999 [終盤][マイルストーン] 次期ロードマップ（T3001+）…」 の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 状態: **未着手**

### T3000 [終盤][マイルストーン][総合監査] T3000 マイルストーン最終総合認定（全履歴分析・全モジュール網羅・全 CI グリーン・全実機 UX・完全ローカル安全性の統合完了宣言） — 状態: **未着手**
- 背景: T1501〜T2999 の全達成結果を総括し、プロジェクトの新たな安定品質ベースラインを確定する。

#### T3000.1 [終盤][監査] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の達成基準チェックリスト策定と現状メトリクス集計 — 状態: **未着手**
##### T3000.1.1 [終盤][指標] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の全テスト・カバレッジ・バンドル/WASM/ZIP 予算・CI 結果の一括収集 — 状態: **未着手**
##### T3000.1.2 [終盤][分析] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の未達項目・ブロッカー・残存リスクの優先度別一覧化 — 状態: **未着手**

#### T3000.2 [終盤][解消] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の最終ブロッカー修正と全自動ゲート完全グリーン化 — 状態: **未着手**
##### T3000.2.1 [終盤][修正] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 で検出された最終ギャップの修正および再検証 — 状態: **未着手**
##### T3000.2.2 [終盤][CI] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の全アクティブ GitHub Actions ワークフロー成功確認 — 状態: **未着手**

#### T3000.3 [終盤][認定] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の総合レポート記録と次期ベースライン確定 — 状態: **未着手**
##### T3000.3.1 [終盤][記録] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の総括レポート・ライブサイト検証結果をドキュメントへ記録 — 状態: **未着手**
##### T3000.3.2 [終盤][完了] 「### T3000 [終盤][マイルストーン][総合監査] T3000 マイルス…」 の台帳アーカイブ（`ledger.py split`）と `CHANGELOG.md` 同期確認 — 状態: **未着手**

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
